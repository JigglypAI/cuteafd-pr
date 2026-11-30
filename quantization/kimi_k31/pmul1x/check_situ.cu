// Test driver for the same SiTU kernel compiled into the expert library.
// Build this translation unit in place of expert.cu when running the math gate.
#include "expert.cu"

extern "C" int pmul1x_check_situ(float* gate, const float* up, int count, float beta,
                                  float linear_beta, cudaStream_t stream) {
    if (!gate || !up || count <= 0 || count > 256) return cudaErrorInvalidValue;
    situ<<<1,256,0,stream>>>(gate,up,count,beta,linear_beta);
    return cudaGetLastError();
}
