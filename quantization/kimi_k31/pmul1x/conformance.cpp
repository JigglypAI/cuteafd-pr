// Host-only verification entry points for the same decode used by the GPU.
#include "k2.h"
#include <cstddef>

extern "C" void pmul1x_centered_table(int16_t* out) {
    for (unsigned state = 0; state < (1u << 20); ++state) {
        const auto weights = pmul1x::centered(state);
        out[2 * state] = static_cast<int16_t>(weights.even);
        out[2 * state + 1] = static_cast<int16_t>(weights.odd);
    }
}

extern "C" void pmul1x_decode_tiles(const uint32_t* tiles, size_t count, float* out) {
    for (size_t tile = 0; tile < count; ++tile) {
        for (unsigned pair = 0; pair < 128; ++pair) {
            const auto weights = pmul1x::decode(tiles + tile * 16, pair);
            const auto index = tile * 256 + pmul1x::input_row(pair) * 16 + pmul1x::output_col(pair);
            out[index] = weights.even * pmul1x::scale;
            out[index + 16] = weights.odd * pmul1x::scale;
        }
    }
}
