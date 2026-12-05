#pragma once
#include <stdint.h>
#define CUTEAFD_V41_DSPARK_KV_ROW_BYTES 528
#define CUTEAFD_V41_DSPARK_BF16_ROW_BYTES 1024
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
  uint64_t position;
  uint32_t source_row, token_count, slot, reserved;
} cuteafd_v41_kv_write_t;
/* Input is normalized, RoPE-applied BF16 [source_rows,512]; output is the
 * packed ring [slots,128,528]: 512 E4M3 bytes then 16 E8M0 K32 scales.
 * Attention reconstructs the reference BF16 values in shared memory.
 * Exactly CUTEAFD_V41_MAX_REQUESTS device descriptors; token_count=0 disables a descriptor.
 * Active descriptors must have distinct slots, valid source spans, and no
 * position+token_count overflow. Invalid device descriptors do not write.
 * Source, descriptors and ring are disjoint and live through completion.
 * Returns raw CUDA status. No allocation or synchronization. */
int32_t cuteafd_v41_dspark_cache_write_fp8(const uint16_t* source,
    const cuteafd_v41_kv_write_t* writes, uint8_t* ring,
    int32_t source_rows, int32_t slots, void* stream);
/* ERNIE uses exactly slots device descriptors, indexed by physical state
 * slot. All other source/ring and lifetime requirements are identical. */
int32_t cuteafd_ernie55_dspark_cache_write_fp8(const uint16_t* source,
    const cuteafd_v41_kv_write_t* writes, uint8_t* ring,
    int32_t source_rows, int32_t slots, void* stream);
/* ERNIE sized descriptor bank, native 512 BF16 words per retained row. */
int32_t cuteafd_ernie55_dspark_cache_write_bf16_v1(const uint16_t* source,
    const cuteafd_v41_kv_write_t* writes, uint8_t* ring,
    int32_t source_rows, int32_t slots, void* stream);
#ifdef __cplusplus
}
#endif
