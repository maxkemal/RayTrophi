#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace Backend {

// The existing 32-bit raster_post field has room for two bounded values.
// Old executables send only the tap count and therefore protect no foreground.
inline std::uint32_t packRasterPostDofLimits(std::uint32_t taps, float near_sharp_m) {
    const auto millimetres =
        static_cast<std::uint32_t>(std::lround(std::clamp(near_sharp_m, 0.f, 0.5f) * 1000.f));
    return (millimetres << 16u) | (std::min)(taps, 65535u);
}

} // namespace Backend
