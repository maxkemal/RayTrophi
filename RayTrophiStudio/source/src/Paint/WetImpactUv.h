#pragma once

#include "Vec2.h"

#include <array>
#include <cmath>

namespace Paint::WetImpactUv {

// Preserve edges at 1.0. Wrapping individual vertices would stretch a short
// edge across the entire atlas. Charts crossing a tile boundary need a new UV.
inline void moveToPage(std::array<Vec2, 3>& uv) {
    const float u = std::floor((uv[0].u + uv[1].u + uv[2].u) / 3.f);
    const float v = std::floor((uv[0].v + uv[1].v + uv[2].v) / 3.f);
    for (auto& point : uv) {
        point.u -= u;
        point.v -= v;
    }
}

} // namespace Paint::WetImpactUv
