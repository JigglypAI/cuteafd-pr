// Standalone packed Kimi expert ABI. There is no device allocation or sync.
#pragma once

#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PmulK2Projection {
    const uint32_t* tiles;  // Grid [input/16, output/16, 16] in packed EXLR8 K2 order.
    const float* su;        // Signed input/output sides expanded from stored binary16.
    const float* sv;
} PmulK2Projection;

// Returns a CUDA status, writing the required number of device FP32 elements.
int pmul1x_k2_expert_workspace(int rows, int hidden, int intermediate, size_t* elements);

// Inputs, outputs and scratch are disjoint device buffers. Desc is a host array
// in W1 (gate), W3 (up), W2 (down) order. x and y are [rows,hidden] FP32 in
// route order. The caller applies routing weights during the external reduction.
int pmul1x_k2_expert(const float* x, const PmulK2Projection desc[3], float* scratch,
                     size_t scratch_elements, float* y, int rows, int hidden, int intermediate,
                     float beta, float linear_beta, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
