#pragma once

// W6d: the one tileable detail texture running water is shaded with. Built on
// the CPU from fixed seeds (no asset file, the same texels on every machine).
//
//   r  foam height, equalised: the share of texels above 1 - c is c, so a
//      foam energy is a coverage. High values form a lace with round holes.
//   g  fine bubbles, for the brightness inside the foam
//   ba surface slope of small ripples, 0.5 = level, kWaterDetailSlopeScale at 1
//
// Mips are included: far water averages instead of shimmering.

#include <cstdint>
#include <vector>

namespace Water {

inline constexpr uint32_t kWaterDetailRes = 512u;      // power of two
inline constexpr uint32_t kWaterDetailMips = 10u;
inline constexpr float kWaterDetailSlopeScale = 4.0f;  // stored slopes have rms 1

struct WaterDetailTexture {
    std::vector<uint8_t> texels;            // RGBA8, every mip, largest first
    uint32_t mipOffset[kWaterDetailMips]{}; // bytes
};
WaterDetailTexture buildWaterDetailTexture();

} // namespace Water
