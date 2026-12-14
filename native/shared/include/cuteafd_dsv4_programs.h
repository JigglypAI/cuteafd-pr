#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Maximum buffer size (including NUL terminator) for cuteafd_dsv4_program_info_t::name. */
#define CUTEAFD_DSV4_PROGRAM_NAME_MAX 128

/* DeepSeek V4 coordinator programs exported from b12x.integration.cuteafd
 * (python/tools/aot/export_b12x_dsv4_aot.py). Each program takes its documented
 * pointers, then its scalars, then a stream; dsv4_programs.json in the image
 * carries the pointer names, shapes and scratch sizes. */
typedef struct {
  char name[CUTEAFD_DSV4_PROGRAM_NAME_MAX];
  uint32_t pointers;
  uint32_t scalars;
  /* One character per scalar: 'i' int32, 'l' int64, 'f' float32. */
  char scalar_kinds[16];
} cuteafd_dsv4_program_info_t;

/* A fused diagnostic's spin-barrier CTA group cannot be resident on this card.
 * This is an engine contract error, not a CUDA runtime status. */
#define CUTEAFD_DSV4_ERROR_INSUFFICIENT_RESIDENT_SMS (-12001)

/* Explicit per-handle dispatch table exported by libcuteafd_kernels.so
 * (loaded via dlopen with RTLD_NOW | RTLD_LOCAL; individual AOT stubs are
 * hidden). No build/commit handshake exists between libcuteafd_native.so and
 * libcuteafd_kernels.so: a missing kernel fails closed by name. */
#define CUTEAFD_KERNELS_ABI_VERSION 1u

typedef uint32_t (*cuteafd_kernels_program_count_fn)(void);
typedef int32_t (*cuteafd_kernels_program_info_fn)(uint32_t index, cuteafd_dsv4_program_info_t* out);
/* Loads the program's kernels on the current device; idempotent per device. */
typedef int32_t (*cuteafd_kernels_program_load_fn)(uint32_t index);
/* Scalars travel as 64-bit slots: integers by value, float32 as its bits in
 * the low word. Returns the program's status. */
typedef int32_t (*cuteafd_kernels_program_launch_fn)(uint32_t index, void* const* pointers,
    const uint64_t* scalars, void* stream);

typedef struct {
  uint32_t abi_version;
  uint32_t struct_size;
  cuteafd_kernels_program_count_fn program_count;
  cuteafd_kernels_program_info_fn program_info;
  cuteafd_kernels_program_load_fn program_load;
  cuteafd_kernels_program_launch_fn program_launch;
} cuteafd_kernels_api_t;

int32_t cuteafd_kernels_api(cuteafd_kernels_api_t* out);
uint32_t cuteafd_kernels_program_count(void);
int32_t cuteafd_kernels_program_info(uint32_t index, cuteafd_dsv4_program_info_t* out);
int32_t cuteafd_kernels_program_load(uint32_t index);
int32_t cuteafd_kernels_program_launch(uint32_t index, void* const* pointers,
    const uint64_t* scalars, void* stream);

#ifdef __cplusplus
}
#endif
