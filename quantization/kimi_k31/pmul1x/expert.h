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
// This arithmetic witness retains FP32 after SiTU. Serving rounds the activation
// to BF16 before W2, which requires its own precision and quality check.
//
// Each pointer must satisfy its declared scalar alignment (4 bytes for device
// buffers). desc must be valid through this call only. All referenced device
// buffers must remain valid until the stream finishes, even on an error.
// An error after a partial launch may leave scratch and y partly written.
// Consecutive calls on one stream can reuse scratch in stream order. Distinct
// concurrently executing streams require separate scratch and output buffers.
int pmul1x_k2_expert(const float* x, const PmulK2Projection desc[3], float* scratch,
                     size_t scratch_elements, float* y, int rows, int hidden, int intermediate,
                     float beta, float linear_beta, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
