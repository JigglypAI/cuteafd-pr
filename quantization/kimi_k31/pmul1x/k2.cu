// Standalone single-device expert projection pilot. Tiles are in (input, output)
// tile-grid order. su/sv are the signed, expanded EXLR8 side vectors in fp32.
#include <cuda_runtime.h>
#include <cstddef>
#include "k2.h"

namespace {
template<bool Input>
__global__ void transform(const float* x, const float* scales, float* y, int width) {
    __shared__ float v[128];
    const int i = threadIdx.x;
    const size_t channel = static_cast<size_t>(blockIdx.x) * 128 + i;
    const size_t off = static_cast<size_t>(blockIdx.y) * width + channel;
    v[i] = Input ? x[off] * scales[channel] : x[off];
    for (int bit = 1; bit < 128; bit <<= 1) {
        __syncthreads();
        const float lo = v[i & ~bit], hi = v[i | bit];
        __syncthreads();
        v[i] = (i & bit) ? lo - hi : lo + hi;
    }
    const float h = v[i] * 0.08838834764831844f; // 1/sqrt(128)
    y[off] = Input ? h : h * scales[channel];
}

__global__ void multiply(const float* x, const uint32_t* tiles, float* result,
                         int inputs, int outputs) {
    __shared__ float partial[8][16];
    const unsigned pair = threadIdx.x;
    const unsigned row = pmul1x::input_row(pair);
    const unsigned col = pmul1x::output_col(pair);
    const float* v = x + static_cast<size_t>(blockIdx.y) * inputs + row;
    const size_t stride = static_cast<size_t>(outputs / 16) * 16;
    const uint32_t* tile = tiles + blockIdx.x * 16;
    float sum = 0;
    for (int k = 0; k < inputs; k += 16) {
        const auto w = pmul1x::decode(tile + (k / 16) * stride, pair);
        sum = fmaf(v[k], static_cast<float>(w.even), sum);
        sum = fmaf(v[k + 1], static_cast<float>(w.odd), sum);
    }
    partial[row / 2][col] = sum;
    __syncthreads();
    if (pair < 16) {
        float total = 0;
        for (unsigned i = 0; i < 8; ++i) total += partial[i][pair];
        result[static_cast<size_t>(blockIdx.y) * outputs + blockIdx.x * 16 + pair]
            = total * pmul1x::scale;
    }
}
}  // namespace

// Scratch: rows*(inputs+outputs) fp32 on device. All buffers must be distinct.
// No internal allocation or synchronization. Return CUDA status on launch failure.
extern "C" int pmul1x_k2_project(const float* x, const uint32_t* tiles,
                                 const float* su, const float* sv, float* scratch,
                                 float* output, int rows, int inputs, int outputs,
                                 cudaStream_t stream) {
    if (!x || !tiles || !su || !sv || !scratch || !output || rows <= 0 || rows > 65535 ||
        inputs <= 0 || outputs <= 0 || inputs % 128 || outputs % 128)
        return cudaErrorInvalidValue;
    float* intermediate = scratch + static_cast<size_t>(rows) * inputs;
    transform<true><<<dim3(inputs / 128, rows), 128, 0, stream>>>(x, su, scratch, inputs);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    multiply<<<dim3(outputs / 16, rows), 128, 0, stream>>>(scratch, tiles, intermediate, inputs, outputs);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    transform<false><<<dim3(outputs / 128, rows), 128, 0, stream>>>(intermediate, sv, output, outputs);
    return cudaGetLastError();
}

namespace {
// Sylvester H128: 32-element warp butterfly, then fold the four warp segments.
// Exactly 128 threads participate, though a CTA may own additional warps.
__device__ void rotate128(float* shared, unsigned i, float value) {
    if (i < 128) {
        #pragma unroll
        for (unsigned bit = 1; bit < 32; bit *= 2) {
            const float peer = __shfl_xor_sync(0xffffffff, value, bit);
            value = (i & bit) ? peer - value : value + peer;
        }
        shared[i] = value;
    }
    __syncthreads();
    if (i < 32) {
        const float a = shared[i], b = shared[i + 32], c = shared[i + 64], d = shared[i + 96];
        constexpr float norm = 0.08838834764831844f;
        shared[i] = ((a + b) + (c + d)) * norm;
        shared[i + 32] = ((a - b) + (c - d)) * norm;
        shared[i + 64] = ((a + b) - (c + d)) * norm;
        shared[i + 96] = ((a - b) - (c - d)) * norm;
    }
    __syncthreads();
}

__device__ __forceinline__ pmul1x::Pair dot_hash(unsigned state) {
    const unsigned a = state * 0x13755ec1u, b = state * 0xf8d9b559u;
    const int even = __dp4a(__byte_perm(a, b, 0x7610), 0x01010101u, 0u);
    const int odd = __dp4a(__byte_perm(a, b, 0x5432), 0x01010101u, 0u);
    return {even - 510, odd - 510};
}

// (128 input, 16 output) per CTA. Each warp decodes one 64-byte K2 tile.
// Every lane consumes four consecutive pair symbols (16 bits) and uses the
// preceding 16 bits as history for its first pair, wrapping inside the tile.
__global__ void split_dot(const float* x, const uint32_t* codes, const float* su,
                          float* partial, int k, int n) {
    __shared__ float rotated[128];
    __shared__ float dot[8][16];
    const unsigned i = threadIdx.x, lane = i % 32, warp = i / 32;
    const size_t source = static_cast<size_t>(blockIdx.z) * k + blockIdx.y * 128;
    const float value = i < 128 ? x[source + i] * su[blockIdx.y * 128 + i] : 0.f;
    rotate128(rotated, i, value);

    const size_t tile = static_cast<size_t>(blockIdx.y * 8 + warp) * (n / 16) + blockIdx.x;
    const auto* packed = codes + tile * 16;
    const unsigned word = packed[lane / 2], prev = packed[(lane / 2 + 15) % 16];
    const unsigned bits = (lane & 1) ? word : ((prev << 16) | (word >> 16));
    const unsigned r = warp * 16 + 2 * (lane % 4);
    float sums[2] = {};
    #pragma unroll
    for (unsigned q = 0; q < 4; ++q) {
        const auto w = dot_hash((bits >> (12 - 4 * q)) & 0xfffffu);
        const unsigned a = r + 8 * (q & 1);
        sums[q / 2] = fmaf(rotated[a], static_cast<float>(w.even), sums[q / 2]);
        sums[q / 2] = fmaf(rotated[a + 1], static_cast<float>(w.odd), sums[q / 2]);
    }
    #pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        float v = sums[j];
        v += __shfl_xor_sync(0xffffffff, v, 1);
        v += __shfl_xor_sync(0xffffffff, v, 2);
        if (lane % 4 == 0) dot[warp][lane / 4 + 8 * j] = v;
    }
    __syncthreads();
    if (i < 16) {
        float sum = 0.f;
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) sum += dot[j][i];
        partial[(static_cast<size_t>(blockIdx.z) * gridDim.y + blockIdx.y) * n + blockIdx.x * 16 + i] = sum;
    }
}

__global__ void finish_split(const float* partial, const float* sv, float* y, int chunks, int n) {
    __shared__ float out[128];
    const unsigned i = threadIdx.x, col = blockIdx.x * 128 + i;
    const size_t off = static_cast<size_t>(blockIdx.y) * chunks * n + col;
    float value = 0.f;
    for (int j = 0; j < chunks; ++j) value += partial[off + static_cast<size_t>(j) * n];
    rotate128(out, i, value * pmul1x::scale);
    y[static_cast<size_t>(blockIdx.y) * n + col] = out[i] * sv[col];
}
}  // namespace

extern "C" int pmul1x_k2_project_split(const float* x, const uint32_t* tiles, const float* su,
                                       const float* sv, float* scratch, float* output,
                                       size_t scratch_elements, int rows, int k, int n,
                                       cudaStream_t stream) {
    if (!x || !tiles || !su || !sv || !scratch || !output || rows <= 0 || rows > 65535 ||
        k <= 0 || n <= 0 || k % 128 || n % 128 || k / 128 > 65535)
        return cudaErrorInvalidValue;
    const unsigned chunks = k / 128;
    if (static_cast<size_t>(rows) * chunks * n > scratch_elements) return cudaErrorInvalidValue;
    split_dot<<<dim3(n / 16, chunks, rows), 256, 0, stream>>>(x, tiles, su, scratch, k, n);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    finish_split<<<dim3(n / 128, rows), 128, 0, stream>>>(scratch, sv, output, chunks, n);
    return cudaGetLastError();
}

#include <cuda_fp16.h>

namespace {
__device__ unsigned halves(float a, float b) {
    const __half2_raw pair = __floats2half2_rn(a, b);
    return static_cast<unsigned>(pair.x) | (static_cast<unsigned>(pair.y) << 16);
}

// W^T is the row-major A operand. The stream's first/second pair values
// already form the two adjacent K values required per A register.
__device__ void mma(const unsigned (&a)[4], unsigned b0, unsigned b1, float (&d)[4]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[2]), "r"(a[1]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void split_mma(const float* x, const uint32_t* codes, const float* su,
                          float* partial, int rows, int k, int n) {
    __shared__ __align__(4) __half hi[8][128], lo[8][128];
    __shared__ int exponent[8];
    __shared__ float dot[8][8][16];
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const unsigned token = blockIdx.z * 8 + warp;
    const unsigned base = blockIdx.y * 128;
    float v[4];
    #pragma unroll
    for (unsigned segment = 0; segment < 4; ++segment) {
        const unsigned pos = base + 32 * segment + lane;
        float z = token < rows ? x[static_cast<size_t>(token) * k + pos] * su[pos] : 0.f;
        #pragma unroll
        for (unsigned bit = 1; bit < 32; bit *= 2) {
            const float peer = __shfl_xor_sync(0xffffffff, z, bit);
            z = lane & bit ? peer - z : z + peer;
        }
        v[segment] = z;
    }
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
    // Scale a row block by a power of two before splitting it into high/low
    // F16 components. This spans the FP32 exponent range of the activations.
    float max_value = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (unsigned delta = 16; delta; delta /= 2)
        max_value = fmaxf(max_value, __shfl_xor_sync(0xffffffff, max_value, delta));
    int exp;
    frexpf(max_value, &exp);
    exp -= 14;
    if (lane == 0) exponent[warp] = exp;
    #pragma unroll
    for (unsigned segment = 0; segment < 4; ++segment) {
        const float scaled = ldexpf(v[segment], -exp);
        const auto high = __float2half_rn(scaled);
        hi[warp][32 * segment + lane] = high;
        lo[warp][32 * segment + lane] = __float2half_rn(scaled - __half2float(high));
    }
    __syncthreads();

    const size_t tile = static_cast<size_t>(blockIdx.y * 8 + warp) * (n / 16) + blockIdx.x;
    const auto* packed = codes + tile * 16;
    const unsigned word = packed[lane / 2], prev = packed[(lane / 2 + 15) % 16];
    const unsigned bits = (lane & 1) ? word : ((prev << 16) | (word >> 16));
    unsigned weights[4];
    #pragma unroll
    for (unsigned q = 0; q < 4; ++q) {
        const auto w = dot_hash((bits >> (12 - 4 * q)) & 0xfffffu);
        weights[q] = halves(w.even, w.odd);
    }
    const unsigned row = lane / 4, offset = 16 * warp + 2 * (lane % 4);
    const auto* bh = reinterpret_cast<const unsigned*>(hi[row] + offset);
    const auto* bl = reinterpret_cast<const unsigned*>(lo[row] + offset);
    float high[4] = {}, low[4] = {};
    mma(weights, bh[0], bh[4], high);
    mma(weights, bl[0], bl[4], low);
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned r = 2 * (lane % 4) + (i & 1), col = lane / 4 + 8 * (i / 2);
        dot[warp][r][col] = high[i] + low[i];
    }
    __syncthreads();
    if (tid < 128) {
        const unsigned r = tid / 16, col = tid % 16, output_row = blockIdx.z * 8 + r;
        if (output_row >= rows) return;
        float sum = 0.f;
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) sum += dot[j][r][col];
        constexpr float norm = 0.08838834764831844f;
        partial[(static_cast<size_t>(output_row) * gridDim.y + blockIdx.y) * n + blockIdx.x * 16 + col]
            = ldexpf(sum * norm, exponent[r]);
    }
}
}

extern "C" int pmul1x_k2_project_mma(const float* x, const uint32_t* tiles, const float* su,
                                     const float* sv, float* scratch, float* output,
                                     size_t scratch_elements, int rows, int k, int n,
                                     cudaStream_t stream) {
    if (!x || !tiles || !su || !sv || !scratch || !output || rows <= 0 || rows > 65535 ||
        k <= 0 || n <= 0 || k % 128 || n % 128 || k / 128 > 65535)
        return cudaErrorInvalidValue;
    const unsigned chunks = k / 128;
    if (static_cast<size_t>(rows) * chunks * n > scratch_elements) return cudaErrorInvalidValue;
    split_mma<<<dim3(n / 16, chunks, (rows + 7) / 8), 256, 0, stream>>>(x, tiles, su, scratch, rows, k, n);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    finish_split<<<dim3(n / 128, rows), 128, 0, stream>>>(scratch, sv, output, chunks, n);
    return cudaGetLastError();
}
