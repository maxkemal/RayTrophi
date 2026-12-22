#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace PlantVertexTint {

// Matches plant_vertex_tint.glsl. Card and ribbon words never enter this path.
inline bool tagged(uint32_t word) {
    return (word & 0xe0000000u) == 0x20000000u;
}

inline uint32_t material(uint32_t word) {
    return tagged(word) ? word & 0xffffu : word;
}

inline uint32_t channel(float value, uint32_t scale) {
    if (!std::isfinite(value)) {
        return scale;
    }
    const float root = std::sqrt(std::clamp(value, 0.0f, 4.0f));
    return (std::min)(2u * scale - 1u, static_cast<uint32_t>(root * scale + 0.5f));
}

inline uint32_t pack(uint32_t id, float red, float green, float blue) {
    const uint32_t rgb = channel(red, 8) | (channel(green, 16) << 4) | (channel(blue, 8) << 9);
    return 0x20000000u | (rgb << 16) | id;
}

inline uint32_t interpolate(uint32_t a, uint32_t b, double t) {
    if (a == b || !tagged(a) || !tagged(b) || material(a) != material(b)) {
        return a;
    }
    // Interpolate the decoded linear multipliers, never the packed bit pattern.
    const auto blend = [=](unsigned shift, unsigned scale) {
        const unsigned mask = 2 * scale - 1;
        const double x = double((a >> shift) & mask) / scale;
        const double y = double((b >> shift) & mask) / scale;
        return static_cast<float>(x * x * (1 - t) + y * y * t);
    };
    return pack(material(a), blend(16, 8), blend(20, 16), blend(25, 8));
}

} // namespace PlantVertexTint
