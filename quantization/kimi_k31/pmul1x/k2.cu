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
