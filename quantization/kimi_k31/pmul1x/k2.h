// K2 subset of kindlingai/exlr8 FORMAT.md (v4, 94f7b9e).
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define PMUL_INLINE __host__ __device__ inline
#else
#define PMUL_INLINE inline
#endif

namespace pmul1x {
struct Pair {
    int even;
    int odd;
};

PMUL_INLINE int byte_sum16(uint32_t x) {
    return static_cast<int>((x & 255u) + ((x >> 8) & 255u));
}

PMUL_INLINE Pair centered(uint32_t state) {
    const uint32_t a = state * 0x13755ec1u;
    const uint32_t b = state * 0xf8d9b559u;
    return {byte_sum16(a) + byte_sum16(b >> 16) - 510,
            byte_sum16(b) + byte_sum16(a >> 16) - 510};
}

// K2 stores a ring of 16 little-endian u32s, consumed MSB first.
// The last nibble of each 20-bit window is the pair's new symbol.
PMUL_INLINE Pair decode(const uint32_t* tile, unsigned pair) {
    const unsigned word = pair >> 3;
    const unsigned shift = 4 * (7 - (pair & 7));
    uint32_t window = tile[word] >> shift;
    if (shift > 12) window |= tile[(word + 15) & 15] << (32 - shift);
    return centered(window & 0xfffffu);
}

PMUL_INLINE unsigned input_row(unsigned pair) {
    return 2 * ((pair / 4) % 4) + 8 * (pair & 1);
}

PMUL_INLINE unsigned output_col(unsigned pair) {
    return pair / 16 + 8 * ((pair >> 1) & 1);
}

constexpr float scale = 0.00676727294921875f;  // binary16 0x1eee
}  // namespace pmul1x

#undef PMUL_INLINE
