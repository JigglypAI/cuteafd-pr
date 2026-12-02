#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using B = __nv_bfloat16;
constexpr int Width = 512;
constexpr int Threads = Width / 2;

// Each thread owns an interleaved pair, including the 32 rotary pairs at the tail.
__global__ void draft_kv(const B* projection, const B* weight, const int32_t* positions,
                         const float* phase, int phase_rows, B* out) {
    const uint64_t row = blockIdx.x;
    const int thread = threadIdx.x;
    const int col = 2 * thread;
    const uint64_t offset = row * Width + col;
    const int position = positions[row];
    if (position < 0 || position >= phase_rows) {
        out[offset] = __float2bfloat16_rn(0.f);
        out[offset + 1] = __float2bfloat16_rn(0.f);
        return;
    }
    const float a = __bfloat162float(projection[offset]);
    const float b = __bfloat162float(projection[offset + 1]);
    __shared__ float squares[Threads];
    squares[thread] = fmaf(a, a, b * b);
    __syncthreads();
    for (int stride = Threads / 2; stride > 0; stride /= 2) {
        if (thread < stride) squares[thread] += squares[thread + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(squares[0] / Width + 1e-6f);
    float x = (a * inv) * __bfloat162float(weight[col]);
    float y = (b * inv) * __bfloat162float(weight[col + 1]);
    if (thread >= Threads - 32) {
        const float* p = phase + uint64_t(position) * 64 + (thread - (Threads - 32));
        const float cos_v = p[0], sin_v = p[32];
        const float rotated_x = fmaf(x, cos_v, -(y * sin_v));
        y = fmaf(y, cos_v, x * sin_v);
        x = rotated_x;
    }
    out[offset] = __float2bfloat16_rn(x);
    out[offset + 1] = __float2bfloat16_rn(y);
}
}

extern "C" int32_t cuteafd_ernie55_draft_kv(const B* projection, const B* weight,
        const int32_t* positions, const float* phase, B* out, int rows, int phase_rows, void* stream) {
    if (!projection || !weight || !positions || !phase || !out ||
        uintptr_t(projection) % alignof(B) || uintptr_t(weight) % alignof(B) || uintptr_t(out) % alignof(B) ||
        uintptr_t(positions) % alignof(int32_t) || uintptr_t(phase) % alignof(float) ||
        rows < 1 || rows > 4096 || phase_rows < 1 || phase_rows > 1048576) return cudaErrorInvalidValue;
    draft_kv<<<rows, Threads, 0, static_cast<cudaStream_t>(stream)>>>(
        projection, weight, positions, phase, phase_rows, out);
    return cudaGetLastError();
}

namespace {
constexpr int MarkovRank = 256;
constexpr int Vocabulary = 201216;

// Source is a bounded window of whole checkpoint rows. Every word lands in
// its final [vocabulary, rank] arena view without widening or a device copy.
__global__ void transpose_markov(const uint16_t* src, uint16_t* dst, int first, int rows) {
    __shared__ uint16_t tile[32][33];
    const int base_vocab = blockIdx.x * 32;
    const int base_rank = blockIdx.y * 32;
    for (int y = threadIdx.y; y < 32; y += blockDim.y) {
        if (base_rank + y < rows)
            tile[y][threadIdx.x] = src[uint64_t(base_rank + y) * Vocabulary + base_vocab + threadIdx.x];
    }
    __syncthreads();
    if (base_rank + threadIdx.x < rows) {
        for (int y = threadIdx.y; y < 32; y += blockDim.y)
            dst[uint64_t(base_vocab + y) * MarkovRank + first + base_rank + threadIdx.x] = tile[threadIdx.x][y];
    }
}
static_assert(Vocabulary % 32 == 0);
}

extern "C" int32_t cuteafd_ernie55_markov_transpose(const uint16_t* src, uint16_t* dst,
        int first, int rows, void* stream) {
    if (!src || !dst || uintptr_t(src) % 2 || uintptr_t(dst) % 2 ||
        first < 0 || first >= MarkovRank || rows < 1 || rows > MarkovRank - first) return cudaErrorInvalidValue;
    transpose_markov<<<dim3(Vocabulary / 32, (rows + 31) / 32), dim3(32, 8), 0,
        static_cast<cudaStream_t>(stream)>>>(src, dst, first, rows);
    return cudaGetLastError();
}
