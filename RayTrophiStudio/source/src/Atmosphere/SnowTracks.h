#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace atmosphere::surface {

// Four world-anchored 5 cm samples per near cell. Negative relief compresses
// powder, positive relief is the small lip displaced by the sole.
struct SnowTracks {
    std::array<float, 4> relief{};

    void stamp(float x, float z, float fx, float fz) {
        for (int k = 0; k < 4; ++k) {
            const float u = x + ((k & 1) ? 0.025f : -0.025f);
            const float v = z + ((k & 2) ? 0.025f : -0.025f);
            const float along = u * fx + v * fz;
            const float across = u * fz - v * fx;
            const float toe = (along - 0.060f) / 0.104f;
            const float heel = (along + 0.091f) / 0.065f;
            const float side = across / 0.071f;
            const float r = (std::min)(toe * toe + side * side,
                                       heel * heel + 1.35f * side * side);
            if (r < 1.0f) {
                const float depth = -0.8f * std::clamp((1.0f - r) * 2.4f, 0.f, 1.f);
                relief[k] = (std::min)(relief[k], depth);
            } else if (r < 2.65f && relief[k] >= 0.f) {
                const float lip = 0.2f * (1.f - std::abs(r - 1.825f) / 0.825f);
                relief[k] = (std::max)(relief[k], lip);
            }
        }
    }

    void fill(float amount) {
        for (float& value : relief) {
            value -= std::clamp(value, -amount, amount);
        }
    }

    std::uint16_t encode() const {
        unsigned result = 0;
        for (int k = 0; k < 4; ++k) {
            const float scaled = std::clamp(12.f + relief[k] * 15.f, 0.f, 15.f);
            result |= unsigned(scaled + 0.5f) << (4 * k);
        }
        return static_cast<std::uint16_t>(result);
    }

    void decode(unsigned word) {
        for (int k = 0; k < 4; ++k) {
            relief[k] = (float((word >> (4 * k)) & 15u) - 12.f) / 15.f;
        }
    }
};

} // namespace atmosphere::surface
