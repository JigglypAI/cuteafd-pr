// Test-only CUDA entry points. The Python driver supplies the frozen K1
// fixture inputs and compares actual record bytes and BF16 load results.
#include "../shared/cuda/draft_kv.cuh"
#include <cuda_runtime.h>

namespace {
using namespace cuteafd::draft_kv;

template <int dim, int bits>
__global__ void pack(const __nv_bfloat16* input, uint8_t* records, int heads) {
  const int head = blockIdx.x, row = blockIdx.y;
  const auto* src = input + (uint64_t(row) * heads + head) * dim;
  float values[dim / 32];
#pragma unroll
  for (int j = 0; j < dim / 32; ++j)
    values[j] = __bfloat162float(src[threadIdx.x + 32 * j]);
  store_int<dim, bits>(records, row, head, heads, values);
}

template <int dim, int bits>
__global__ void unpack(const uint8_t* records, __nv_bfloat16* output, int heads) {
  const int head = blockIdx.x, row = blockIdx.y;
  auto* dst = reinterpret_cast<uint4*>(output + (uint64_t(row) * heads + head) * dim);
  for (int i = threadIdx.x; i < dim / 8; i += blockDim.x)
    dst[i] = load8_int<dim, bits>(records, row, head, heads, i * 8);
}

template <int dim, int bits>
int run(int rows, int heads, const void* src, void* dst, bool write, cudaStream_t stream) {
  const dim3 grid(heads, rows);
  if (write)
    pack<dim, bits><<<grid, 32, 0, stream>>>(static_cast<const __nv_bfloat16*>(src),
                                            static_cast<uint8_t*>(dst), heads);
  else
    unpack<dim, bits><<<grid, 32, 0, stream>>>(static_cast<const uint8_t*>(src),
                                              static_cast<__nv_bfloat16*>(dst), heads);
  return cudaGetLastError();
}

template <int dim, int bits>
void layout(int heads, uint64_t* out) {
  using L = IntPlane<dim, bits>;
  out[0] = L::head_payload_bytes;
  out[1] = L::groups;
  out[2] = L::head_zp_bytes;
  out[3] = L::scales_offset(heads);
  out[4] = L::zps_offset(heads);
  out[5] = L::unaligned_bytes(heads);
  out[6] = int_plane_bytes<dim, bits>(heads);
}

template <int dim>
int dispatch(int bits, int rows, int heads, const void* src, void* dst,
             bool write, cudaStream_t stream, uint64_t* geometry) {
  if (bits == 4) {
    if (geometry) { layout<dim, 4>(heads, geometry); return 0; }
    return run<dim, 4>(rows, heads, src, dst, write, stream);
  }
  if (bits == 8) {
    if (geometry) { layout<dim, 8>(heads, geometry); return 0; }
    return run<dim, 8>(rows, heads, src, dst, write, stream);
  }
  return cudaErrorInvalidValue;
}
// Exercise the production unpacker against frozen records in CPU-only build gates.
template <int dim>
void unpack_i8_host(uint64_t first_row, int rows, int heads, const uint8_t* records, uint8_t* output) {
  for (int row = 0; row < rows; ++row)
    for (int head = 0; head < heads; ++head)
      for (int d = 0; d < dim; d += 8) {
        const auto values = load8_int<dim, 8>(records, first_row + row, head, heads, d);
        const uint64_t at = ((uint64_t(row) * heads + head) * dim + d) * sizeof(__nv_bfloat16);
        memcpy(output + at, &values, sizeof(values));
      }
}
}  // namespace

extern "C" int draft_int_kv_test(int dim, int bits, int rows, int heads,
                                 const void* src, void* dst, int write,
                                 cudaStream_t stream, uint64_t* geometry) {
  switch (dim) {
    case 64: return dispatch<64>(bits, rows, heads, src, dst, write, stream, geometry);
    case 128: return dispatch<128>(bits, rows, heads, src, dst, write, stream, geometry);
    case 192: return dispatch<192>(bits, rows, heads, src, dst, write, stream, geometry);
    case 256: return dispatch<256>(bits, rows, heads, src, dst, write, stream, geometry);
    default: return cudaErrorInvalidValue;
  }
}

extern "C" int draft_i8_unpack_host(int dim, uint64_t first_row, int rows, int heads, const uint8_t* records, uint8_t* output) {
  switch (dim) {
    case 64: unpack_i8_host<64>(first_row, rows, heads, records, output); return 0;
    case 128: unpack_i8_host<128>(first_row, rows, heads, records, output); return 0;
    default: return cudaErrorInvalidValue;
  }
}
