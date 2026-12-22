#pragma once

#include <algorithm>
#include <cstdint>

// Mesh Paint and replayable atlas paint use the same normalized radius,
// subpixel compensation and RGBA8 channel rounding.
namespace Paint::BrushMath {
inline float computeBrushWeightNormalized(float dist_norm, float radius_px, float falloff) {
    if (radius_px <= 0.0f) {
        return 0.0f;
    }
    if (radius_px <= 1.0f) {
        const float scale = radius_px / (radius_px + 0.75f);
        return std::clamp(1.0f - dist_norm * scale, 0.0f, 1.0f);
    }
    const float normalized = std::clamp(dist_norm, 0.0f, 1.0f);
    const float inner = std::clamp(1.0f - falloff, 0.0f, 1.0f);
    if (normalized <= inner) {
        return 1.0f;
    }
    const float t = std::clamp((normalized - inner) / std::max(0.001f, 1.0f - inner), 0.0f, 1.0f);
    return 1.0f - (t * t * (3.0f - 2.0f * t));
}

inline void blendPixelChannel(uint8_t& dst, uint8_t target, float alpha) {
    const float current = static_cast<float>(dst);
    const float blended = current + (static_cast<float>(target) - current) * std::clamp(alpha, 0.0f, 1.0f);
    dst = static_cast<uint8_t>(std::clamp(blended, 0.0f, 255.0f));
}
} // namespace Paint::BrushMath
