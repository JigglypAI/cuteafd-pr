"""CPU contract check for register_device_dmabuf CUDA driver context binding and restoration."""
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "native/shared/src/cuteafd_native.cc"


def test_register_device_dmabuf_driver_context_lifecycle(tmp_path):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    native = NATIVE.read_text()
    marker_start = "#if CUTEAFD_NATIVE_ENABLE_RDMA && CUTEAFD_NATIVE_ENABLE_CUDA\nnamespace {\n// Registers device memory with the NIC"
    marker_end = "\n}  // namespace cuteafd\n#endif"
    start = native.index(marker_start)
    end = native.index(marker_end, start) + len(marker_end)
    dmabuf_block = native[start:end]

    source = tmp_path / "dmabuf_context_contract.cc"
    source.write_text(r'''
#include "cuteafd_native.h"

#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#define CUTEAFD_NATIVE_ENABLE_RDMA 1
#define CUTEAFD_NATIVE_ENABLE_CUDA 1

using CUresult = int;
using CUdevice = int;
using CUdeviceptr = uintptr_t;
using CUcontext = void*;
using CUpointer_attribute = int;
using CUmemRangeHandleType = int;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr CUresult CUDA_ERROR_INVALID_VALUE = 1;
constexpr CUresult CUDA_ERROR_INVALID_CONTEXT = 201;
constexpr CUresult CUDA_ERROR_NOT_SUPPORTED = 801;

constexpr CUpointer_attribute CU_POINTER_ATTRIBUTE_CONTEXT = 1;
constexpr CUpointer_attribute CU_POINTER_ATTRIBUTE_MEMORY_TYPE = 2;
constexpr CUpointer_attribute CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL = 9;
constexpr unsigned int CU_MEMORYTYPE_HOST = 1;
constexpr unsigned int CU_MEMORYTYPE_DEVICE = 2;
constexpr CUmemRangeHandleType CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD = 1;

struct ibv_pd { int id; };
struct ibv_mr { int id; };

static thread_local std::string g_last_error;
static cuteafd_status_t ok() { g_last_error.clear(); return CUTEAFD_STATUS_OK; }
static cuteafd_status_t fail(cuteafd_status_t status, const std::string& message) {
  g_last_error = message;
  return status;
}

// Mock CUDA driver + ibverbs state.
static std::vector<CUcontext> g_ctx_stack;
static std::vector<std::string> g_events;
static int g_primary_refcount[4] = {0, 0, 0, 0};
static CUcontext g_primary_ctx[4] = {
    reinterpret_cast<CUcontext>(0x1000),
    reinterpret_cast<CUcontext>(0x2000),
    reinterpret_cast<CUcontext>(0x3000),
    reinterpret_cast<CUcontext>(0x4000),
};
static CUcontext g_foreign_ctx = reinterpret_cast<CUcontext>(0x9000);

static unsigned int g_ptr_mem_type = CU_MEMORYTYPE_DEVICE;
static int g_ptr_ordinal = 0;
static CUcontext g_ptr_ctx = nullptr;
static CUresult g_ptr_mem_type_status = CUDA_SUCCESS;
static CUresult g_ptr_ordinal_status = CUDA_SUCCESS;
static CUresult g_ptr_ctx_status = CUDA_SUCCESS;
static CUresult g_push_status = CUDA_SUCCESS;
static CUresult g_addr_range_status = CUDA_SUCCESS;
static CUresult g_handle_status = CUDA_SUCCESS;
static CUdeviceptr g_alloc_base = 0x100000;
static size_t g_alloc_size = 0x200000;
static bool g_reg_mr_fail = false;
static int g_closed_fds = 0;
static int g_push_calls = 0;
static int g_pop_calls = 0;
static ibv_mr g_fake_mr{42};

static long mock_sysconf(int) { return 4096; }
static int mock_close(int fd) {
  assert(fd == 77);
  ++g_closed_fds;
  return 0;
}
#define _SC_PAGESIZE 30
#define sysconf mock_sysconf
#define close mock_close

static CUcontext current_ctx() {
  return g_ctx_stack.empty() ? nullptr : g_ctx_stack.back();
}

static CUresult cuPointerGetAttribute(void* data, CUpointer_attribute attr, CUdeviceptr) {
  if (attr == CU_POINTER_ATTRIBUTE_MEMORY_TYPE) {
    if (g_ptr_mem_type_status != CUDA_SUCCESS) return g_ptr_mem_type_status;
    *static_cast<unsigned int*>(data) = g_ptr_mem_type;
    return CUDA_SUCCESS;
  }
  if (attr == CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL) {
    if (g_ptr_ordinal_status != CUDA_SUCCESS) return g_ptr_ordinal_status;
    *static_cast<int*>(data) = g_ptr_ordinal;
    return CUDA_SUCCESS;
  }
  if (attr == CU_POINTER_ATTRIBUTE_CONTEXT) {
    if (g_ptr_ctx_status != CUDA_SUCCESS) return g_ptr_ctx_status;
    *static_cast<CUcontext*>(data) = g_ptr_ctx;
    return CUDA_SUCCESS;
  }
  return CUDA_ERROR_INVALID_VALUE;
}

static CUresult cuDeviceGet(CUdevice* dev, int ordinal) {
  if (ordinal < 0 || ordinal >= 4) return CUDA_ERROR_INVALID_VALUE;
  *dev = ordinal;
  return CUDA_SUCCESS;
}

static CUresult cuDevicePrimaryCtxRetain(CUcontext* pctx, CUdevice dev) {
  assert(dev >= 0 && dev < 4);
  ++g_primary_refcount[dev];
  g_events.push_back("retain:" + std::to_string(dev));
  *pctx = g_primary_ctx[dev];
  return CUDA_SUCCESS;
}

static CUresult cuDevicePrimaryCtxRelease(CUdevice dev) {
  assert(dev >= 0 && dev < 4);
  assert(g_primary_refcount[dev] > 0);
  --g_primary_refcount[dev];
  g_events.push_back("release:" + std::to_string(dev));
  return CUDA_SUCCESS;
}

static CUresult cuCtxGetCurrent(CUcontext* pctx) {
  *pctx = current_ctx();
  return CUDA_SUCCESS;
}

static CUresult cuCtxPushCurrent(CUcontext ctx) {
  ++g_push_calls;
  if (g_push_status != CUDA_SUCCESS) return g_push_status;
  assert(ctx != nullptr);
  g_ctx_stack.push_back(ctx);
  g_events.push_back("push");
  return CUDA_SUCCESS;
}

static CUresult cuCtxPopCurrent(CUcontext* pctx) {
  ++g_pop_calls;
  assert(!g_ctx_stack.empty());
  *pctx = g_ctx_stack.back();
  g_ctx_stack.pop_back();
  g_events.push_back("pop");
  return CUDA_SUCCESS;
}

static CUresult cuMemGetAddressRange(CUdeviceptr* base, size_t* size, CUdeviceptr) {
  if (current_ctx() == nullptr) return CUDA_ERROR_INVALID_CONTEXT;
  if (g_addr_range_status != CUDA_SUCCESS) return g_addr_range_status;
  *base = g_alloc_base;
  *size = g_alloc_size;
  return CUDA_SUCCESS;
}

static CUresult cuMemGetHandleForAddressRange(void* handle, CUdeviceptr, size_t,
                                              CUmemRangeHandleType, unsigned long long) {
  if (current_ctx() == nullptr) return CUDA_ERROR_INVALID_CONTEXT;
  if (g_handle_status != CUDA_SUCCESS) return g_handle_status;
  *static_cast<int*>(handle) = 77;
  return CUDA_SUCCESS;
}

static CUresult cuGetErrorName(CUresult res, const char** out) {
  *out = (res == CUDA_ERROR_NOT_SUPPORTED) ? "CUDA_ERROR_NOT_SUPPORTED" : "CUDA_ERROR_MOCK";
  return CUDA_SUCCESS;
}

static ibv_mr* ibv_reg_dmabuf_mr(ibv_pd*, uint64_t, size_t, uint64_t, int fd, int) {
  assert(fd == 77);
  if (g_reg_mr_fail) {
    errno = ENOSYS;
    return nullptr;
  }
  return &g_fake_mr;
}

// Runtime APIs must not be called by register_device_dmabuf: fail compilation if referenced.
#define cudaGetDevice DO_NOT_USE_cudaGetDevice_IN_DMABUF_EXPORT
#define cudaSetDevice DO_NOT_USE_cudaSetDevice_IN_DMABUF_EXPORT

''' + dmabuf_block + r'''

static void reset_mock() {
  g_ctx_stack.clear();
  g_events.clear();
  for (int& ref : g_primary_refcount) ref = 0;
  g_ptr_mem_type = CU_MEMORYTYPE_DEVICE;
  g_ptr_ordinal = 0;
  g_ptr_ctx = g_primary_ctx[0];
  g_ptr_mem_type_status = CUDA_SUCCESS;
  g_ptr_ordinal_status = CUDA_SUCCESS;
  g_ptr_ctx_status = CUDA_SUCCESS;
  g_push_status = CUDA_SUCCESS;
  g_addr_range_status = CUDA_SUCCESS;
  g_handle_status = CUDA_SUCCESS;
  g_alloc_base = 0x100000;
  g_alloc_size = 0x200000;
  g_reg_mr_fail = false;
  g_closed_fds = 0;
  g_push_calls = 0;
  g_pop_calls = 0;
  g_last_error.clear();
}

int main() {
  ibv_pd pd{1};
  ibv_mr* mr = nullptr;
  void* ptr = reinterpret_cast<void*>(0x100000);

  // 1. Fresh thread (empty context stack) + device 0 cudaMalloc pointer (#878 exact case).
  reset_mock();
  assert(cuteafd::register_device_dmabuf_shared(&pd, ptr, 4096, 1, &mr) == CUTEAFD_STATUS_OK);
  assert(mr == &g_fake_mr && g_closed_fds == 1);
  assert(g_ctx_stack.empty() && g_push_calls == 1 && g_pop_calls == 1);
  assert(g_primary_refcount[0] == 0);

  // 2. VMM pointer (CU_POINTER_ATTRIBUTE_CONTEXT fails) on fresh thread:
  //    retains primary ctx, pushes, exports, pops, THEN releases (strict LIFO).
  reset_mock();
  g_ptr_ctx_status = CUDA_ERROR_INVALID_VALUE;
  mr = nullptr;
  assert(cuteafd::register_device_dmabuf_shared(&pd, ptr, 4096, 1, &mr) == CUTEAFD_STATUS_OK);
  assert(mr == &g_fake_mr && g_ctx_stack.empty() && g_primary_refcount[0] == 0);
  assert((g_events == std::vector<std::string>{"retain:0", "push", "pop", "release:0"}));

  // 3. VMM pointer when primary context is ALREADY current: retain + release, zero push/pop.
  reset_mock();
  g_ctx_stack.push_back(g_primary_ctx[0]);
  g_ptr_ctx = nullptr;
  assert(cuteafd::register_device_dmabuf_shared(&pd, ptr, 4096, 1, &mr) == CUTEAFD_STATUS_OK);
  assert(g_ctx_stack.size() == 1 && g_ctx_stack.back() == g_primary_ctx[0]);
  assert(g_push_calls == 0 && g_pop_calls == 0 && g_primary_refcount[0] == 0);
  assert((g_events == std::vector<std::string>{"retain:0", "release:0"}));

  // 4. Cross-device active context (dev 1 active, registering dev 0 buffer) restores dev 1.
  reset_mock();
  g_ctx_stack.push_back(g_primary_ctx[1]);
  assert(cuteafd::register_device_dmabuf_shared(&pd, ptr, 4096, 1, &mr) == CUTEAFD_STATUS_OK);
  assert(g_ctx_stack.size() == 1 && g_ctx_stack.back() == g_primary_ctx[1]);
  assert(g_push_calls == 1 && g_pop_calls == 1);

  // 5. Non-primary CUcontext allocation registered from a fresh thread uses its owning context.
  reset_mock();
  g_ptr_ctx = g_foreign_ctx;
  assert(cuteafd::register_device_dmabuf_shared(&pd, ptr, 4096, 1, &mr) == CUTEAFD_STATUS_OK);
  assert(g_ctx_stack.empty() && g_push_calls == 1 && g_pop_calls == 1);
  assert(g_primary_refcount[0] == 0);

  // 6. Already-current owning context skips push/pop completely.
  reset_mock();
  g_ctx_stack.push_back(g_primary_ctx[0]);
  assert(cuteafd::register_device_dmabuf_shared(&pd, ptr, 4096, 1, &mr) == CUTEAFD_STATUS_OK);
  assert(g_ctx_stack.size() == 1 && g_ctx_stack.back() == g_primary_ctx[0]);
  assert(g_push_calls == 0 && g_pop_calls == 0);

  // 7. Error in cuCtxPushCurrent after VMM primary-ctx retain releases primary refcount cleanly.
  reset_mock();
  g_ptr_ctx_status = CUDA_ERROR_INVALID_VALUE;
  g_push_status = CUDA_ERROR_INVALID_CONTEXT;
  assert(cuteafd::register_device_dmabuf_shared(&pd, ptr, 4096, 1, &mr) == CUTEAFD_STATUS_CUDA_UNAVAILABLE);
  assert(g_ctx_stack.empty() && g_primary_refcount[0] == 0 && g_pop_calls == 0);
  assert((g_events == std::vector<std::string>{"retain:0", "release:0"}));

  // 8. Error in cuMemGetHandleForAddressRange preserves error message with ordinal AND pops/releases.
  reset_mock();
  g_ptr_ordinal = 2;
  g_ptr_ctx = nullptr;
  g_handle_status = CUDA_ERROR_NOT_SUPPORTED;
  g_ctx_stack.push_back(g_primary_ctx[1]);
  assert(cuteafd::register_device_dmabuf_shared(&pd, ptr, 4096, 1, &mr) == CUTEAFD_STATUS_RDMA_UNAVAILABLE);
  assert(g_last_error.find("device=2") != std::string::npos);
  assert(g_last_error.find("CUDA_ERROR_NOT_SUPPORTED") != std::string::npos);
  assert(g_ctx_stack.size() == 1 && g_ctx_stack.back() == g_primary_ctx[1]);
  assert(g_primary_refcount[2] == 0);

  // 9. Misaligned range error preserves message and restores empty stack on fresh thread.
  reset_mock();
  void* misaligned = reinterpret_cast<void*>(0x100010);
  assert(cuteafd::register_device_dmabuf_shared(&pd, misaligned, 4096, 1, &mr) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(g_last_error.find("not host-page aligned") != std::string::npos);
  assert(g_ctx_stack.empty() && g_push_calls == 1 && g_pop_calls == 1);

  // 10. Host pinned memory (MEMORY_TYPE == HOST, even if DEVICE_ORDINAL == 0) rejected early.
  reset_mock();
  g_ptr_mem_type = CU_MEMORYTYPE_HOST;
  g_ptr_ordinal = 0;
  assert(cuteafd::register_device_dmabuf_shared(&pd, ptr, 4096, 1, &mr) == CUTEAFD_STATUS_INVALID_ARGUMENT);
  assert(g_last_error == "GPU landing range is not device memory");
  assert(g_ctx_stack.empty() && g_push_calls == 0 && g_primary_refcount[0] == 0);

  return 0;
}
''')
    binary = tmp_path / "dmabuf_context_contract"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-UNDEBUG",
            f"-I{ROOT / 'native/shared/include'}",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
