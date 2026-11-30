// Single selected routed expert. The routing layer gathers rows and combines
// weighted contributions. This ABI consumes and returns rows in route order.
#include "expert.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

extern "C" int pmul1x_k2_project_mma(const float*, const uint32_t*, const float*, const float*,
                                    float*, float*, size_t, int, int, int, cudaStream_t);

namespace {
__global__ void situ(float* gate, const float* up, size_t count, float beta, float linear_beta) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float g = gate[i];
    const float sigmoid = 1.f / (1.f + expf(-g));
    gate[i] = (beta * tanhf(g / beta) * sigmoid) * (linear_beta * tanhf(up[i] / linear_beta));
}
}

extern "C" int pmul1x_k2_expert_workspace(int rows, int hidden, int intermediate, size_t* elements) {
    if (!elements || rows <= 0 || rows > 65535 || hidden <= 0 || intermediate <= 0 ||
        hidden % 128 || intermediate % 128 || hidden / 128 > 65535 || intermediate / 128 > 65535)
        return cudaErrorInvalidValue;
    const size_t activations = static_cast<size_t>(rows) * intermediate;
    if ((activations + 255) / 256 > 0x7fffffff) return cudaErrorInvalidValue;
    *elements = activations * (2 + hidden / 128);
    return cudaSuccess;
}

// desc is a host array in w1 (gate), w3 (up), w2 (down) order. Each pointer
// inside desc is on the device. Input/output and scratch are disjoint. The
// kernel neither allocates nor synchronizes, and accepts nondefault streams.
extern "C" int pmul1x_k2_expert(const float* x, const PmulK2Projection* desc,
                                float* scratch, size_t scratch_elements, float* y,
                                int rows, int hidden, int intermediate, float beta,
                                float linear_beta, cudaStream_t stream) {
    size_t required;
    if (pmul1x_k2_expert_workspace(rows, hidden, intermediate, &required) != cudaSuccess ||
        !x || !desc || !scratch || !y || scratch_elements < required ||
        !std::isfinite(beta) || !std::isfinite(linear_beta) || beta <= 0 || linear_beta <= 0)
        return cudaErrorInvalidValue;
    for (int p = 0; p < 3; ++p) {
        if (!desc[p].tiles || !desc[p].su || !desc[p].sv) return cudaErrorInvalidValue;
    }
    const size_t activations = static_cast<size_t>(rows) * intermediate;
    const size_t partials = activations * (hidden / 128);
    const size_t blocks = (activations + 255) / 256;
    float* gate = scratch;
    float* up = gate + activations;
    float* partial = up + activations;
    auto project = [&](int proj, const float* input, float* output, int k, int n) {
        const auto& w = desc[proj];
        return pmul1x_k2_project_mma(input, w.tiles, w.su, w.sv, partial, output,
                                    partials, rows, k, n, stream);
    };
    int status = project(0, x, gate, hidden, intermediate);
    if (status != cudaSuccess) return status;
    status = project(1, x, up, hidden, intermediate);
    if (status != cudaSuccess) return status;
    situ<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(gate, up, activations, beta, linear_beta);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    return project(2, gate, y, intermediate, hidden);
}
