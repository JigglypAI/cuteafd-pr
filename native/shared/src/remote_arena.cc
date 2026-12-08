#include "cuteafd_native.h"
#include "memory_failure.h"
#include "rdma_traffic_class.h"
#include "remote_arena_logic.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <shared_mutex>
#include <string>
#include <vector>

#if CUTEAFD_NATIVE_ENABLE_RDMA
#include <infiniband/verbs.h>
#endif

extern "C" void cuteafd_set_last_error_message(const char* message);

#if CUTEAFD_NATIVE_ENABLE_RDMA && CUTEAFD_NATIVE_ENABLE_CUDA
namespace cuteafd {
cuteafd_status_t register_device_dmabuf_shared(ibv_pd* pd, void* ptr, size_t bytes, int access,
                                               ibv_mr** out);
}  // namespace cuteafd
#endif

namespace {

cuteafd_status_t ok() {
  cuteafd_set_last_error_message("");
  return CUTEAFD_STATUS_OK;
}

cuteafd_status_t fail(cuteafd_status_t status, const std::string& message) {
  cuteafd_set_last_error_message(message.c_str());
  return status;
}

#if CUTEAFD_NATIVE_ENABLE_RDMA

ibv_device* find_device_by_name(ibv_device** devices, int count, const char* name) {
  for (int i = 0; devices != nullptr && name != nullptr && i < count; ++i) {
    const char* candidate = ibv_get_device_name(devices[i]);
    if (candidate != nullptr && std::strcmp(candidate, name) == 0) {
      return devices[i];
    }
  }
  return nullptr;
}

ibv_mr* checked_reg_mr(ibv_pd* pd, void* ptr, size_t bytes, int access, bool iova_zero,
                       const char* file, int line) {
  ibv_mr* mr = iova_zero ? ibv_reg_mr_iova(pd, ptr, bytes, 0, access)
                         : ibv_reg_mr(pd, ptr, bytes, access);
  if (mr == nullptr) {
    const int saved_errno = errno;
    cuteafd_checked_memory_call(iova_zero ? "ibv_reg_mr_iova" : "ibv_reg_mr", "libc",
                                saved_errno, bytes, 1, reinterpret_cast<uintptr_t>(ptr), file,
                                line);
    errno = saved_errno;
  }
  return mr;
}

int translate_host_access(uint32_t access) {
  int flags = 0;
  if ((access & CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE) != 0) {
    flags |= IBV_ACCESS_LOCAL_WRITE;
  }
  if ((access & CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ) != 0) {
    flags |= IBV_ACCESS_REMOTE_READ;
  }
  if ((access & CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE) != 0) {
    flags |= IBV_ACCESS_REMOTE_WRITE;
  }
  return flags;
}

uint32_t next_initial_psn() {
  static std::atomic<uint32_t> counter{0x0013579bu};
  return (counter.fetch_add(1u, std::memory_order_relaxed) * 2654435761u) & 0x00ffffffu;
}

bool gid_is_zero(const ibv_gid& gid) {
  for (size_t i = 0; i < sizeof(gid.raw); ++i) {
    if (gid.raw[i] != 0) return false;
  }
  return true;
}

struct RemoteArenaRegion {
  ibv_mr* mr = nullptr;
  uint64_t sge_base = 0;
  uint64_t bytes = 0;
  bool local_write = false;
  bool relaxed_read_source = false;
  bool live = false;
};

struct CuteafdRemoteArenaCtx {
  ibv_context* context = nullptr;
  ibv_pd* pd = nullptr;
  uint32_t port = 0;
  uint32_t gid_index = 0;
  ibv_device_attr device_attr = {};
  ibv_port_attr port_attr = {};
  ibv_gid local_gid = {};
  std::atomic<uint32_t> active_sets{0};
  std::shared_mutex regions_mu;
  std::vector<RemoteArenaRegion> regions;
};

struct RemoteArenaQpSlot {
  ibv_qp* qp = nullptr;
  uint32_t local_psn = 0;
  bool connected = false;
  bool errored = false;
  bool marker_posted = false;
  std::mutex mu;
};

struct CuteafdRemoteArenaSet {
  CuteafdRemoteArenaCtx* ctx = nullptr;
  uint32_t role = 0;
  uint32_t window = 0;
  uint32_t sq_wr = 0;
  ibv_cq* cq = nullptr;
  std::mutex cq_mu;
  std::vector<std::unique_ptr<RemoteArenaQpSlot>> qps;
};

constexpr size_t kMaxRemoteArenaRegions = 4096;

cuteafd_status_t insert_region(
    CuteafdRemoteArenaCtx* ctx, const RemoteArenaRegion& entry, uint32_t* out_region) {
  std::unique_lock<std::shared_mutex> lock(ctx->regions_mu);
  for (size_t i = 0; i < ctx->regions.size(); ++i) {
    if (!ctx->regions[i].live) {
      ctx->regions[i] = entry;
      *out_region = static_cast<uint32_t>(i);
      return ok();
    }
  }
  if (ctx->regions.size() >= kMaxRemoteArenaRegions) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena context reached maximum registered region count");
  }
  ctx->regions.push_back(entry);
  *out_region = static_cast<uint32_t>(ctx->regions.size() - 1);
  return ok();
}

#endif  // CUTEAFD_NATIVE_ENABLE_RDMA

}  // namespace

extern "C" cuteafd_status_t cuteafd_remote_arena_dmabuf_interior(
    uintptr_t raw_ptr, size_t raw_bytes, size_t logical_bytes, size_t page_bytes,
    uintptr_t* out_ptr, size_t* out_bytes) {
  if (!cuteafd::remote_arena_compute_dmabuf_interior(
          raw_ptr, raw_bytes, logical_bytes, page_bytes, out_ptr, out_bytes)) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "dma-buf interior alignment failed: buffer must be nonzero with sufficient page slack");
  }
  return ok();
}

extern "C" cuteafd_status_t cuteafd_remote_arena_open(
    const char* dev, uint32_t port, uint32_t gid_index,
    cuteafd_remote_arena_caps_t* out_caps, void** out_ctx) {
  if (dev == nullptr || dev[0] == '\0' || port == 0 || port > 255 ||
      out_caps == nullptr || out_ctx == nullptr) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena open requires non-empty device name, valid port, and non-null outputs");
  }
  std::memset(out_caps, 0, sizeof(*out_caps));
  *out_ctx = nullptr;
#if CUTEAFD_NATIVE_ENABLE_RDMA
  int device_count = 0;
  ibv_device** devices = ibv_get_device_list(&device_count);
  if (devices == nullptr) {
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                std::string("ibv_get_device_list failed: ") + std::strerror(errno));
  }
  ibv_device* device = find_device_by_name(devices, device_count, dev);
  if (device == nullptr) {
    ibv_free_device_list(devices);
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                std::string("RemoteArena RDMA device not found: ") + dev);
  }
  ibv_context* context = ibv_open_device(device);
  ibv_free_device_list(devices);
  if (context == nullptr) {
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                std::string("ibv_open_device failed for ") + dev + ": " + std::strerror(errno));
  }

  auto ctx = std::unique_ptr<CuteafdRemoteArenaCtx>(new (std::nothrow) CuteafdRemoteArenaCtx());
  if (!ctx) {
    ibv_close_device(context);
    return fail(CUTEAFD_STATUS_ALLOCATION_FAILED, "allocating RemoteArena context failed");
  }
  ctx->context = context;
  ctx->port = port;
  ctx->gid_index = gid_index;

  auto cleanup_ctx = [&]() {
    if (ctx->pd != nullptr) {
      ibv_dealloc_pd(ctx->pd);
      ctx->pd = nullptr;
    }
    if (ctx->context != nullptr) {
      ibv_close_device(ctx->context);
      ctx->context = nullptr;
    }
  };

  if (ibv_query_device(ctx->context, &ctx->device_attr) != 0) {
    cleanup_ctx();
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                std::string("ibv_query_device failed: ") + std::strerror(errno));
  }
  if (port > static_cast<uint32_t>(ctx->device_attr.phys_port_cnt)) {
    cleanup_ctx();
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena port exceeds HCA phys_port_cnt");
  }
  if (ibv_query_port(ctx->context, static_cast<uint8_t>(port), &ctx->port_attr) != 0) {
    cleanup_ctx();
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                std::string("ibv_query_port failed: ") + std::strerror(errno));
  }
  if (ctx->port_attr.state != IBV_PORT_ACTIVE) {
    cleanup_ctx();
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE, "RemoteArena RDMA port is not ACTIVE");
  }
  if (!cuteafd::remote_arena_valid_mtu(static_cast<uint32_t>(ctx->port_attr.active_mtu))) {
    cleanup_ctx();
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE, "RemoteArena RDMA port reported invalid active MTU");
  }
  if (ctx->port_attr.max_msg_sz == 0) {
    cleanup_ctx();
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE, "RemoteArena RDMA port reported zero max_msg_sz");
  }
  if (gid_index >= static_cast<uint32_t>(ctx->port_attr.gid_tbl_len)) {
    cleanup_ctx();
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena gid_index exceeds port gid_tbl_len");
  }
  if (ctx->port_attr.link_layer == IBV_LINK_LAYER_ETHERNET) {
    ibv_gid_entry gid_entry = {};
    const int rc = ibv_query_gid_ex(ctx->context, port, gid_index, &gid_entry, 0);
    if (rc != 0) {
      cleanup_ctx();
      return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                  std::string("ibv_query_gid_ex failed for RoCE GID: ") + std::strerror(rc));
    }
    if (gid_entry.gid_type != IBV_GID_TYPE_ROCE_V2 || gid_is_zero(gid_entry.gid)) {
      cleanup_ctx();
      return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                  "RemoteArena selected GID is not an active RoCEv2 GID");
    }
    ctx->local_gid = gid_entry.gid;
  } else {
    if (ibv_query_gid(ctx->context, static_cast<uint8_t>(port), static_cast<int>(gid_index),
                      &ctx->local_gid) != 0) {
      cleanup_ctx();
      return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                  std::string("ibv_query_gid failed: ") + std::strerror(errno));
    }
  }

  ctx->pd = ibv_alloc_pd(ctx->context);
  if (ctx->pd == nullptr) {
    cleanup_ctx();
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                std::string("ibv_alloc_pd failed: ") + std::strerror(errno));
  }

  out_caps->max_qp_rd_atom = ctx->device_attr.max_qp_rd_atom > 0
                                 ? static_cast<uint32_t>(ctx->device_attr.max_qp_rd_atom)
                                 : 0u;
  out_caps->max_qp_init_rd_atom = ctx->device_attr.max_qp_init_rd_atom > 0
                                      ? static_cast<uint32_t>(ctx->device_attr.max_qp_init_rd_atom)
                                      : 0u;
  out_caps->max_qp_wr =
      ctx->device_attr.max_qp_wr > 0 ? static_cast<uint32_t>(ctx->device_attr.max_qp_wr) : 0u;
  out_caps->max_cqe =
      ctx->device_attr.max_cqe > 0 ? static_cast<uint32_t>(ctx->device_attr.max_cqe) : 0u;
  out_caps->active_mtu = static_cast<uint32_t>(ctx->port_attr.active_mtu);
  out_caps->max_msg_sz = ctx->port_attr.max_msg_sz;
  out_caps->max_mr_size = ctx->device_attr.max_mr_size;

  *out_ctx = ctx.release();
  return ok();
#else
  (void)gid_index;
  return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
              "RemoteArena requires CUTEAFD_ENABLE_RDMA=ON");
#endif
}

extern "C" cuteafd_status_t cuteafd_remote_arena_register_host(
    void* raw_ctx, void* ptr, size_t bytes, uint32_t access, int iova_zero,
    uint32_t* region, uint32_t* lkey, uint32_t* rkey) {
  if (raw_ctx == nullptr || ptr == nullptr || bytes == 0 || region == nullptr ||
      lkey == nullptr || rkey == nullptr) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena register_host requires non-null context, buffer, nonzero bytes, and outputs");
  }
  if (!cuteafd::remote_arena_valid_host_access(access)) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena host MR access flags are invalid (REMOTE_WRITE requires LOCAL_WRITE)");
  }
#if CUTEAFD_NATIVE_ENABLE_RDMA
  auto* ctx = static_cast<CuteafdRemoteArenaCtx*>(raw_ctx);
  if (static_cast<uint64_t>(bytes) > ctx->device_attr.max_mr_size) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena host MR size exceeds HCA max_mr_size");
  }
  const int ibv_access = translate_host_access(access);
  const bool zero_iova = (iova_zero != 0);
  ibv_mr* mr = checked_reg_mr(ctx->pd, ptr, bytes, ibv_access, zero_iova, __FILE__, __LINE__);
  if (mr == nullptr) {
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                std::string(zero_iova ? "ibv_reg_mr_iova" : "ibv_reg_mr") +
                    " failed for RemoteArena host region: " + std::strerror(errno));
  }
  RemoteArenaRegion entry = {};
  entry.mr = mr;
  entry.sge_base = zero_iova ? 0u : static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
  entry.bytes = static_cast<uint64_t>(bytes);
  entry.local_write = (access & CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE) != 0;
  entry.relaxed_read_source = false;
  entry.live = true;
  const cuteafd_status_t inserted = insert_region(ctx, entry, region);
  if (inserted != CUTEAFD_STATUS_OK) {
    ibv_dereg_mr(mr);
    return inserted;
  }
  *lkey = mr->lkey;
  *rkey = mr->rkey;
  return ok();
#else
  (void)iova_zero;
  return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
              "RemoteArena host registration requires CUTEAFD_ENABLE_RDMA=ON");
#endif
}

extern "C" cuteafd_status_t cuteafd_remote_arena_register_device(
    void* raw_ctx, void* dev_ptr, size_t bytes, int relaxed_read_source,
    uint32_t* region, uint32_t* lkey) {
  if (raw_ctx == nullptr || dev_ptr == nullptr || bytes == 0 ||
      region == nullptr || lkey == nullptr) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena register_device requires non-null context, device pointer, nonzero bytes, and outputs");
  }
#if CUTEAFD_NATIVE_ENABLE_RDMA && CUTEAFD_NATIVE_ENABLE_CUDA
  auto* ctx = static_cast<CuteafdRemoteArenaCtx*>(raw_ctx);
  if (static_cast<uint64_t>(bytes) > ctx->device_attr.max_mr_size) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena device MR size exceeds HCA max_mr_size");
  }
  // RO=0 (strict ordering) is used for RDMA_READ landing into GPU VRAM.
  // RO=1 (relaxed_read_source != 0) is restricted in post() to RDMA_WRITE source reads only.
  int access = IBV_ACCESS_LOCAL_WRITE;
  if (relaxed_read_source != 0) {
    access |= IBV_ACCESS_RELAXED_ORDERING;
  }
  ibv_mr* mr = nullptr;
  const cuteafd_status_t reg_status =
      cuteafd::register_device_dmabuf_shared(ctx->pd, dev_ptr, bytes, access, &mr);
  if (reg_status != CUTEAFD_STATUS_OK) {
    return reg_status;
  }
  RemoteArenaRegion entry = {};
  entry.mr = mr;
  entry.sge_base = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dev_ptr));
  entry.bytes = static_cast<uint64_t>(bytes);
  entry.local_write = (relaxed_read_source == 0);
  entry.relaxed_read_source = (relaxed_read_source != 0);
  entry.live = true;
  const cuteafd_status_t inserted = insert_region(ctx, entry, region);
  if (inserted != CUTEAFD_STATUS_OK) {
    ibv_dereg_mr(mr);
    return inserted;
  }
  *lkey = mr->lkey;
  return ok();
#else
  (void)relaxed_read_source;
  return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
              "RemoteArena device dma-buf registration requires CUTEAFD_ENABLE_RDMA=ON and CUDA");
#endif
}

extern "C" cuteafd_status_t cuteafd_remote_arena_deregister(void* raw_ctx, uint32_t region) {
  if (raw_ctx == nullptr) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena context handle is null");
  }
#if CUTEAFD_NATIVE_ENABLE_RDMA
  auto* ctx = static_cast<CuteafdRemoteArenaCtx*>(raw_ctx);
  std::unique_lock<std::shared_mutex> lock(ctx->regions_mu);
  if (region >= ctx->regions.size() || !ctx->regions[region].live ||
      ctx->regions[region].mr == nullptr) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena region handle is not registered");
  }
  const int rc = ibv_dereg_mr(ctx->regions[region].mr);
  if (rc != 0) {
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                std::string("ibv_dereg_mr failed for RemoteArena region: ") + std::strerror(rc));
  }
  ctx->regions[region] = RemoteArenaRegion{};
  return ok();
#else
  (void)region;
  return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
              "RemoteArena deregister requires CUTEAFD_ENABLE_RDMA=ON");
#endif
}

extern "C" cuteafd_status_t cuteafd_remote_arena_create_set(
    void* raw_ctx, uint32_t role, uint32_t qps, uint32_t window,
    void** out_set, cuteafd_remote_arena_qp_t* out_qps) {
  if (raw_ctx == nullptr || out_set == nullptr || out_qps == nullptr) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena create_set requires non-null context and output buffers");
  }
  *out_set = nullptr;
  if (!cuteafd::remote_arena_valid_role(role)) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena role must be INITIATOR or RESPONDER");
  }
  if (qps == 0 || qps > CUTEAFD_REMOTE_ARENA_MAX_QPS_PER_SET) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena QP count out of range (1..16)");
  }
  if (role == CUTEAFD_REMOTE_ARENA_ROLE_INITIATOR && window == 0) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena initiator QP set requires nonzero window");
  }
  if (window == std::numeric_limits<uint32_t>::max()) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena window overflow");
  }
#if CUTEAFD_NATIVE_ENABLE_RDMA
  auto* ctx = static_cast<CuteafdRemoteArenaCtx*>(raw_ctx);
  // RFC §1: SQ is sized window + 1 to reserve room for the signaled 0-byte drain marker.
  const uint32_t sq_wr = window + 1u;
  const uint32_t local_cap = role == CUTEAFD_REMOTE_ARENA_ROLE_RESPONDER
                                 ? static_cast<uint32_t>(std::max(0, ctx->device_attr.max_qp_rd_atom))
                                 : static_cast<uint32_t>(std::max(0, ctx->device_attr.max_qp_init_rd_atom));
  if (local_cap == 0) {
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE, "RemoteArena HCA reports zero RDMA read capability");
  }
  if (ctx->device_attr.max_qp_wr <= 0 || sq_wr > static_cast<uint32_t>(ctx->device_attr.max_qp_wr)) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena SQ depth (window + 1) exceeds HCA max_qp_wr");
  }
  const uint64_t cq_entries_u64 = static_cast<uint64_t>(sq_wr) * static_cast<uint64_t>(qps);
  if (ctx->device_attr.max_cqe <= 0 ||
      cq_entries_u64 > static_cast<uint64_t>(ctx->device_attr.max_cqe) ||
      cq_entries_u64 > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena CQ depth ((window + 1) * qps) exceeds HCA max_cqe");
  }

  auto set = std::unique_ptr<CuteafdRemoteArenaSet>(new (std::nothrow) CuteafdRemoteArenaSet());
  if (!set) {
    return fail(CUTEAFD_STATUS_ALLOCATION_FAILED, "allocating RemoteArena QP set failed");
  }
  set->ctx = ctx;
  set->role = role;
  set->window = window;
  set->sq_wr = sq_wr;
  set->cq = ibv_create_cq(ctx->context, static_cast<int>(cq_entries_u64), nullptr, nullptr, 0);
  if (set->cq == nullptr) {
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                std::string("ibv_create_cq failed for RemoteArena set: ") + std::strerror(errno));
  }

  auto rollback = [&]() {
    for (auto& slot : set->qps) {
      if (slot && slot->qp != nullptr) {
        ibv_destroy_qp(slot->qp);
        slot->qp = nullptr;
      }
    }
    if (set->cq != nullptr) {
      ibv_destroy_cq(set->cq);
      set->cq = nullptr;
    }
  };

  set->qps.reserve(qps);
  for (uint32_t i = 0; i < qps; ++i) {
    auto slot = std::unique_ptr<RemoteArenaQpSlot>(new (std::nothrow) RemoteArenaQpSlot());
    if (!slot) {
      rollback();
      return fail(CUTEAFD_STATUS_ALLOCATION_FAILED, "allocating RemoteArena QP slot failed");
    }
    ibv_qp_init_attr init_attr = {};
    init_attr.qp_type = IBV_QPT_RC;
    init_attr.send_cq = set->cq;
    init_attr.recv_cq = set->cq;
    init_attr.sq_sig_all = 0;
    init_attr.cap.max_send_wr = sq_wr;
    // Arena QPs never post receives; keep max_recv_wr=1 for universal mlx5/provider acceptance.
    init_attr.cap.max_recv_wr = 1;
    init_attr.cap.max_send_sge = 1;
    init_attr.cap.max_recv_sge = 1;
    slot->qp = ibv_create_qp(ctx->pd, &init_attr);
    if (slot->qp == nullptr) {
      rollback();
      return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                  std::string("ibv_create_qp failed for RemoteArena set: ") + std::strerror(errno));
    }
    if (init_attr.cap.max_send_wr < sq_wr) {
      ibv_destroy_qp(slot->qp);
      rollback();
      return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                  "provider reduced RemoteArena QP max_send_wr below window + 1");
    }

    ibv_qp_attr attr = {};
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = static_cast<uint8_t>(ctx->port);
    attr.qp_access_flags = role == CUTEAFD_REMOTE_ARENA_ROLE_RESPONDER
                               ? (IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE)
                               : 0;
    const int flags = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
    const int rc = ibv_modify_qp(slot->qp, &attr, flags);
    if (rc != 0) {
      ibv_destroy_qp(slot->qp);
      rollback();
      return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                  std::string("ibv_modify_qp INIT failed for RemoteArena QP: ") + std::strerror(rc));
    }

    slot->local_psn = next_initial_psn();
    std::memset(&out_qps[i], 0, sizeof(out_qps[i]));
    out_qps[i].qpn = slot->qp->qp_num;
    out_qps[i].psn = slot->local_psn;
    out_qps[i].mtu = static_cast<uint32_t>(ctx->port_attr.active_mtu);
    out_qps[i].cap = local_cap;
    std::memcpy(out_qps[i].gid, ctx->local_gid.raw, sizeof(out_qps[i].gid));
    out_qps[i].lid = ctx->port_attr.lid;
    out_qps[i].reserved = 0;
    set->qps.push_back(std::move(slot));
  }

  ctx->active_sets.fetch_add(1u, std::memory_order_acq_rel);
  *out_set = set.release();
  return ok();
#else
  return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
              "RemoteArena create_set requires CUTEAFD_ENABLE_RDMA=ON");
#endif
}

extern "C" cuteafd_status_t cuteafd_remote_arena_connect(
    void* raw_set, uint32_t qp_idx, const cuteafd_remote_arena_qp_t* peer, uint32_t depth) {
  if (raw_set == nullptr || peer == nullptr) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena connect requires non-null set and peer descriptor");
  }
  if (peer->qpn == 0 || peer->qpn > 0x00ffffffu || peer->psn > 0x00ffffffu) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena peer QPN/PSN out of 24-bit range");
  }
  if (!cuteafd::remote_arena_valid_mtu(peer->mtu)) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena peer MTU is invalid");
  }
#if CUTEAFD_NATIVE_ENABLE_RDMA
  auto* set = static_cast<CuteafdRemoteArenaSet*>(raw_set);
  if (qp_idx >= set->qps.size() || !set->qps[qp_idx] || set->qps[qp_idx]->qp == nullptr) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena QP index out of range");
  }
  auto* ctx = set->ctx;
  const uint32_t local_cap =
      set->role == CUTEAFD_REMOTE_ARENA_ROLE_RESPONDER
          ? static_cast<uint32_t>(std::max(0, ctx->device_attr.max_qp_rd_atom))
          : static_cast<uint32_t>(std::max(0, ctx->device_attr.max_qp_init_rd_atom));
  if (!cuteafd::remote_arena_valid_depth(set->role, local_cap, peer->cap, depth, set->window)) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena negotiated read depth exceeds local/peer cap, 255, or initiator window");
  }

  RemoteArenaQpSlot& slot = *set->qps[qp_idx];
  std::lock_guard<std::mutex> lock(slot.mu);
  if (slot.connected || slot.errored) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena QP is already connected or errored");
  }

  const bool is_ethernet = (ctx->port_attr.link_layer == IBV_LINK_LAYER_ETHERNET);
  uint16_t dlid = 0;
  if (!cuteafd::remote_arena_resolve_dlid(is_ethernet, peer->lid, ctx->port_attr.lid, &dlid)) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena InfiniBand RTR requires nonzero peer or local LID");
  }

  const ibv_mtu path_mtu = static_cast<ibv_mtu>(
      cuteafd::remote_arena_path_mtu(static_cast<uint32_t>(ctx->port_attr.active_mtu), peer->mtu));

  ibv_qp_attr rtr = {};
  rtr.qp_state = IBV_QPS_RTR;
  rtr.path_mtu = path_mtu;
  rtr.dest_qp_num = peer->qpn;
  rtr.rq_psn = peer->psn & 0x00ffffffu;
  rtr.max_dest_rd_atomic =
      set->role == CUTEAFD_REMOTE_ARENA_ROLE_RESPONDER ? static_cast<uint8_t>(depth) : 0u;
  rtr.min_rnr_timer = 12;
  rtr.ah_attr.dlid = dlid;
  rtr.ah_attr.port_num = static_cast<uint8_t>(ctx->port);
  rtr.ah_attr.sl = 0;
  rtr.ah_attr.src_path_bits = 0;
  if (is_ethernet) {
    ibv_gid peer_gid = {};
    std::memcpy(peer_gid.raw, peer->gid, sizeof(peer_gid.raw));
    if (gid_is_zero(peer_gid)) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena RoCE RTR requires nonzero peer GID");
    }
    rtr.ah_attr.is_global = 1;
    rtr.ah_attr.grh.dgid = peer_gid;
    rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(ctx->gid_index);
    rtr.ah_attr.grh.hop_limit = 1;
    rtr.ah_attr.grh.traffic_class = cuteafd::kRdmaTrafficClass;
    rtr.ah_attr.sl = cuteafd::kRdmaTrafficClass >> 5;
    rtr.ah_attr.grh.flow_label = 0;
  }
  const int rtr_flags = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;

  ibv_qp_attr rts = {};
  rts.qp_state = IBV_QPS_RTS;
  rts.timeout = 14;
  rts.retry_cnt = 7;
  // RFC N2: Arena QPs post no receives, so rnr_retry = 0.
  rts.rnr_retry = 0;
  rts.sq_psn = slot.local_psn & 0x00ffffffu;
  rts.max_rd_atomic =
      set->role == CUTEAFD_REMOTE_ARENA_ROLE_INITIATOR ? static_cast<uint8_t>(depth) : 0u;
  const int rts_flags = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                        IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;

  const cuteafd_status_t status = cuteafd::remote_arena_connect_qp_sequence(
      slot.connected, slot.errored,
      [&]() -> cuteafd_status_t {
        const int rc = ibv_modify_qp(slot.qp, &rtr, rtr_flags);
        if (rc != 0) {
          return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                      std::string("ibv_modify_qp RTR failed for RemoteArena QP: ") +
                          std::strerror(rc));
        }
        return CUTEAFD_STATUS_OK;
      },
      [&]() -> cuteafd_status_t {
        const int rc = ibv_modify_qp(slot.qp, &rts, rts_flags);
        if (rc != 0) {
          return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                      std::string("ibv_modify_qp RTS failed for RemoteArena QP: ") +
                          std::strerror(rc));
        }
        return CUTEAFD_STATUS_OK;
      },
      [&]() -> cuteafd_status_t {
        // RFC §1 & Appendix A: verify negotiated path MTU, read depth, and SQ capacity via
        // ibv_query_qp.
        ibv_qp_attr actual = {};
        ibv_qp_init_attr actual_init = {};
        const int query_mask = IBV_QP_STATE | IBV_QP_PATH_MTU | IBV_QP_CAP |
                               IBV_QP_MAX_QP_RD_ATOMIC | IBV_QP_MAX_DEST_RD_ATOMIC;
        const int rc = ibv_query_qp(slot.qp, &actual, query_mask, &actual_init);
        if (rc != 0) {
          return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                      std::string("ibv_query_qp verification failed: ") + std::strerror(rc));
        }
        const uint32_t actual_depth = set->role == CUTEAFD_REMOTE_ARENA_ROLE_RESPONDER
                                          ? static_cast<uint32_t>(actual.max_dest_rd_atomic)
                                          : static_cast<uint32_t>(actual.max_rd_atomic);
        if (actual.qp_state != IBV_QPS_RTS || actual.path_mtu != path_mtu ||
            actual_depth != depth || actual_init.cap.max_send_wr < set->sq_wr) {
          return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                      "provider altered negotiated RemoteArena QP state, path MTU, "
                      "read depth, or SQ cap");
        }
        return CUTEAFD_STATUS_OK;
      },
      [&]() {
        // Best-effort transition to ERR so a half-connected QP cannot continue accepting peer traffic.
        ibv_qp_attr err_attr = {};
        err_attr.qp_state = IBV_QPS_ERR;
        (void)ibv_modify_qp(slot.qp, &err_attr, IBV_QP_STATE);
      });
  if (status != CUTEAFD_STATUS_OK) {
    return status;
  }
  return ok();
#else
  (void)qp_idx;
  (void)depth;
  return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
              "RemoteArena connect requires CUTEAFD_ENABLE_RDMA=ON");
#endif
}

extern "C" cuteafd_status_t cuteafd_remote_arena_post(
    void* raw_set, uint32_t qp_idx, uint32_t opcode,
    const cuteafd_remote_arena_op_t* ops, uint32_t n, uint32_t* posted) {
  if (posted != nullptr) {
    *posted = 0;
  }
  if (raw_set == nullptr || ops == nullptr || posted == nullptr) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena post requires non-null set, ops, and posted output");
  }
  if (!cuteafd::remote_arena_valid_opcode(opcode)) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena post requires a single opcode (READ or WRITE)");
  }
  if (n == 0 || n > CUTEAFD_REMOTE_ARENA_MAX_CHAIN) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena post chain length must be in 1..16");
  }
#if CUTEAFD_NATIVE_ENABLE_RDMA
  auto* set = static_cast<CuteafdRemoteArenaSet*>(raw_set);
  if (set->role != CUTEAFD_REMOTE_ARENA_ROLE_INITIATOR) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena responder QP set cannot post RDMA operations");
  }
  if (qp_idx >= set->qps.size() || !set->qps[qp_idx] || set->qps[qp_idx]->qp == nullptr) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena QP index out of range");
  }

  RemoteArenaQpSlot& slot = *set->qps[qp_idx];
  std::lock_guard<std::mutex> qp_lock(slot.mu);
  if (!slot.connected || slot.errored) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena QP is not connected or has entered ERR state");
  }

  auto* ctx = set->ctx;
  std::shared_lock<std::shared_mutex> reg_lock(ctx->regions_mu);
  ibv_sge sges[CUTEAFD_REMOTE_ARENA_MAX_CHAIN] = {};
  ibv_send_wr wrs[CUTEAFD_REMOTE_ARENA_MAX_CHAIN] = {};
  const bool is_write = (opcode == CUTEAFD_REMOTE_ARENA_OP_WRITE);

  for (uint32_t i = 0; i < n; ++i) {
    const cuteafd_remote_arena_op_t& op = ops[i];
    if (op.bytes == 0 || op.bytes > ctx->port_attr.max_msg_sz) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                  "RemoteArena op byte length is zero or exceeds port max_msg_sz");
    }
    if (op.remote_offset > std::numeric_limits<uint64_t>::max() - op.bytes) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena op remote_offset overflows u64");
    }
    if (op.local_region >= ctx->regions.size() || !ctx->regions[op.local_region].live ||
        ctx->regions[op.local_region].mr == nullptr) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                  "RemoteArena op references unregistered local_region");
    }
    const RemoteArenaRegion& reg = ctx->regions[op.local_region];
    if (op.local_offset > reg.bytes || static_cast<uint64_t>(op.bytes) > reg.bytes - op.local_offset) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                  "RemoteArena op local slice exceeds registered region bounds");
    }
    if (reg.sge_base > std::numeric_limits<uint64_t>::max() - op.local_offset) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena op local SGE address overflow");
    }
    if (!is_write && (reg.relaxed_read_source || !reg.local_write)) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                  "RemoteArena RDMA_READ landing requires a strict LOCAL_WRITE region");
    }

    sges[i].addr = reg.sge_base + op.local_offset;
    sges[i].length = op.bytes;
    sges[i].lkey = reg.mr->lkey;

    wrs[i].wr_id = op.wr_id;
    wrs[i].sg_list = &sges[i];
    wrs[i].num_sge = 1;
    wrs[i].opcode = is_write ? IBV_WR_RDMA_WRITE : IBV_WR_RDMA_READ;
    wrs[i].wr.rdma.remote_addr = op.remote_offset;
    wrs[i].wr.rdma.rkey = op.rkey;
    // RFC §1: every READ is signaled; a WRITE chain signals only its tail.
    if (!is_write || i + 1u == n) {
      wrs[i].send_flags = IBV_SEND_SIGNALED;
    }
    if (i + 1u < n) {
      wrs[i].next = &wrs[i + 1u];
    }
  }

  ibv_send_wr* bad_wr = nullptr;
  const int rc = ibv_post_send(slot.qp, wrs, &bad_wr);
  if (rc != 0) {
    const uint32_t prefix = cuteafd::remote_arena_partial_post_count(wrs, n, bad_wr);
    *posted = prefix;
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                "ibv_post_send failed for RemoteArena chain (posted=" + std::to_string(prefix) +
                    "/" + std::to_string(n) + "): " + std::strerror(rc));
  }
  *posted = n;
  return ok();
#else
  (void)qp_idx;
  return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
              "RemoteArena post requires CUTEAFD_ENABLE_RDMA=ON");
#endif
}

extern "C" cuteafd_status_t cuteafd_remote_arena_poll(
    void* raw_set, cuteafd_remote_arena_wc_t* out, uint32_t max, uint32_t* n_out) {
  if (n_out != nullptr) {
    *n_out = 0;
  }
  if (raw_set == nullptr || out == nullptr || n_out == nullptr || max == 0) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena poll requires non-null set, output buffer, count pointer, and max > 0");
  }
#if CUTEAFD_NATIVE_ENABLE_RDMA
  auto* set = static_cast<CuteafdRemoteArenaSet*>(raw_set);
  const uint32_t batch = std::min<uint32_t>(max, CUTEAFD_REMOTE_ARENA_MAX_POLL);
  ibv_wc wcs[CUTEAFD_REMOTE_ARENA_MAX_POLL] = {};
  int polled = 0;
  {
    std::lock_guard<std::mutex> cq_lock(set->cq_mu);
    if (set->cq == nullptr) {
      return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                  "RemoteArena CQ has already been destroyed");
    }
    polled = ibv_poll_cq(set->cq, static_cast<int>(batch), wcs);
  }
  if (polled < 0) {
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE, "ibv_poll_cq failed for RemoteArena set");
  }
  for (int i = 0; i < polled; ++i) {
    const ibv_wc& wc = wcs[i];
    out[i].wr_id = wc.wr_id;
    out[i].status = static_cast<uint32_t>(wc.status);
    out[i].qp_num = wc.qp_num;
    out[i].vendor_err = wc.vendor_err;
    // RFC B3: wc.opcode is undefined when wc.status != IBV_WC_SUCCESS; never inspect it on error.
    if (wc.status == IBV_WC_SUCCESS) {
      if (wc.opcode == IBV_WC_RDMA_READ) {
        out[i].opcode = CUTEAFD_REMOTE_ARENA_OP_READ;
      } else if (wc.opcode == IBV_WC_RDMA_WRITE) {
        out[i].opcode = CUTEAFD_REMOTE_ARENA_OP_WRITE;
      } else {
        out[i].opcode = CUTEAFD_REMOTE_ARENA_OP_UNKNOWN;
      }
    } else {
      out[i].opcode = CUTEAFD_REMOTE_ARENA_OP_UNKNOWN;
    }
  }
  *n_out = static_cast<uint32_t>(polled);
  return ok();
#else
  return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
              "RemoteArena poll requires CUTEAFD_ENABLE_RDMA=ON");
#endif
}

extern "C" cuteafd_status_t cuteafd_remote_arena_drain_qp(
    void* raw_set, uint32_t qp_idx, uint64_t marker_wr_id) {
  if (raw_set == nullptr) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena set handle is null");
  }
#if CUTEAFD_NATIVE_ENABLE_RDMA
  auto* set = static_cast<CuteafdRemoteArenaSet*>(raw_set);
  if (qp_idx >= set->qps.size() || !set->qps[qp_idx] || set->qps[qp_idx]->qp == nullptr) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT, "RemoteArena QP index out of range");
  }
  RemoteArenaQpSlot& slot = *set->qps[qp_idx];
  std::lock_guard<std::mutex> lock(slot.mu);
  if (slot.marker_posted) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "RemoteArena drain marker already posted for this QP");
  }

  // RFC §1 & B3 (ib_drain_sq): transition QP to ERR, then post a signaled 0-byte marker.
  ibv_qp_attr err_attr = {};
  err_attr.qp_state = IBV_QPS_ERR;
  const int mod_rc = ibv_modify_qp(slot.qp, &err_attr, IBV_QP_STATE);
  if (mod_rc != 0) {
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                std::string("ibv_modify_qp ERR failed during RemoteArena drain: ") +
                    std::strerror(mod_rc));
  }
  slot.errored = true;

  ibv_send_wr marker = {};
  marker.wr_id = marker_wr_id;
  marker.sg_list = nullptr;
  marker.num_sge = 0;
  marker.opcode = IBV_WR_RDMA_WRITE;
  marker.send_flags = IBV_SEND_SIGNALED;
  ibv_send_wr* bad_wr = nullptr;
  const int post_rc = ibv_post_send(slot.qp, &marker, &bad_wr);
  if (post_rc != 0) {
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                std::string("ibv_post_send 0-byte drain marker failed: ") + std::strerror(post_rc));
  }
  slot.marker_posted = true;
  return ok();
#else
  (void)qp_idx;
  (void)marker_wr_id;
  return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
              "RemoteArena drain_qp requires CUTEAFD_ENABLE_RDMA=ON");
#endif
}

extern "C" cuteafd_status_t cuteafd_remote_arena_destroy_set(void* raw_set) {
  if (raw_set == nullptr) {
    return ok();
  }
#if CUTEAFD_NATIVE_ENABLE_RDMA
  auto* set = static_cast<CuteafdRemoteArenaSet*>(raw_set);
  // Destroy every QP before destroying the CQ; retain all MRs on ctx (and retain
  // the set itself if any ibv_destroy_qp/ibv_destroy_cq fails so nothing frees
  // under live DMA). Zero heap allocations here; already-destroyed QPs are nulled
  // in place so retrying destroy_set on a half-destroyed set never double-frees.
  if (set->qps.size() > CUTEAFD_REMOTE_ARENA_MAX_QPS_PER_SET) {
    return fail(CUTEAFD_STATUS_INTERNAL_ERROR,
                "RemoteArena destroy_set: QP count exceeds fixed teardown array; retaining set");
  }
  ibv_qp* qp_ptrs[CUTEAFD_REMOTE_ARENA_MAX_QPS_PER_SET] = {};
  const size_t qp_count = set->qps.size();
  for (size_t i = 0; i < qp_count; ++i) {
    if (set->qps[i]) {
      std::lock_guard<std::mutex> qp_lock(set->qps[i]->mu);
      set->qps[i]->connected = false;
      set->qps[i]->errored = true;
      qp_ptrs[i] = set->qps[i]->qp;
    }
  }
  struct QpSlice {
    ibv_qp** ptr;
    size_t len;
    ibv_qp** begin() { return ptr; }
    ibv_qp** end() { return ptr + len; }
  } slice{qp_ptrs, qp_count};
  void* cq_ptr = nullptr;
  {
    std::lock_guard<std::mutex> cq_lock(set->cq_mu);
    cq_ptr = set->cq;
  }
  const bool destroyed = cuteafd::remote_arena_destroy_qps_then_cq(
      slice, cq_ptr,
      [](ibv_qp* qp) { return ibv_destroy_qp(qp); },
      [](void* cq) { return ibv_destroy_cq(static_cast<ibv_cq*>(cq)); });
  for (size_t i = 0; i < qp_count; ++i) {
    if (set->qps[i]) {
      std::lock_guard<std::mutex> qp_lock(set->qps[i]->mu);
      set->qps[i]->qp = qp_ptrs[i];
    }
  }
  {
    std::lock_guard<std::mutex> cq_lock(set->cq_mu);
    set->cq = static_cast<ibv_cq*>(cq_ptr);
  }
  if (!destroyed) {
    return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                "RemoteArena destroy_set failed; QPs/CQ/MRs retained to preserve DMA safety");
  }
  set->ctx->active_sets.fetch_sub(1u, std::memory_order_acq_rel);
  delete set;
  return ok();
#else
  return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
              "RemoteArena destroy_set requires CUTEAFD_ENABLE_RDMA=ON");
#endif
}

extern "C" cuteafd_status_t cuteafd_remote_arena_close(void* raw_ctx) {
  if (raw_ctx == nullptr) {
    return ok();
  }
#if CUTEAFD_NATIVE_ENABLE_RDMA
  auto* ctx = static_cast<CuteafdRemoteArenaCtx*>(raw_ctx);
  if (ctx->active_sets.load(std::memory_order_acquire) != 0) {
    return fail(CUTEAFD_STATUS_INVALID_ARGUMENT,
                "cannot close RemoteArena context while QP sets remain live");
  }
  {
    std::unique_lock<std::shared_mutex> lock(ctx->regions_mu);
    for (auto& reg : ctx->regions) {
      if (reg.live && reg.mr != nullptr) {
        const int rc = ibv_dereg_mr(reg.mr);
        if (rc != 0) {
          return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                      std::string("ibv_dereg_mr failed during RemoteArena close: ") +
                          std::strerror(rc));
        }
        reg = RemoteArenaRegion{};
      }
    }
  }
  if (ctx->pd != nullptr) {
    const int rc = ibv_dealloc_pd(ctx->pd);
    if (rc != 0) {
      return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                  std::string("ibv_dealloc_pd failed during RemoteArena close: ") +
                      std::strerror(rc));
    }
    ctx->pd = nullptr;
  }
  if (ctx->context != nullptr) {
    const int rc = ibv_close_device(ctx->context);
    if (rc != 0) {
      return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
                  std::string("ibv_close_device failed during RemoteArena close: ") +
                      std::strerror(rc));
    }
    ctx->context = nullptr;
  }
  delete ctx;
  return ok();
#else
  return fail(CUTEAFD_STATUS_RDMA_UNAVAILABLE,
              "RemoteArena close requires CUTEAFD_ENABLE_RDMA=ON");
#endif
}
