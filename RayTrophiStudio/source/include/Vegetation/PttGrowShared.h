#pragma once
// Helpers shared by the growth and mesh stages.
// Ported from ProcThreeTree src/grow.js, commit 3f0e5cf63ac037567bad71b8d886efa21f92c377
// (MIT, Copyright (c) 2026 SamG-Coder and contributors). Texts: assets/licenses/procthreetree.

#include "Vegetation/PttMath.h"

namespace Vegetation::Ptt {

inline constexpr Vec3 kUp{0.0, 1.0, 0.0};

inline Vec3 radial(double a) { return {std::cos(a), 0.0, std::sin(a)}; }

// Uniform in the sample index, not in arc length.
inline Vec3 samplePath(const Vec3* points, int count, double t) {
    const double x = t * (count - 1);
    const int i = (std::min)(count - 2, static_cast<int>(std::floor(x)));
    return Vec3(points[i]).lerp(points[i + 1], x - i);
}

inline int scaledSides(int sides, double ringRes) {
    return (std::max)(3, static_cast<int>(jsRound(sides * ringRes)));
}

inline double taperRadius(double base, double t, int level, double tip) {
    const double collar = level && level < 3 ? 1.0 + 0.28 * std::exp(-t * 15.0) : 1.0;
    const double tipFloor = clamp(tip, 0.0, 1.0);
    return base * collar * (tipFloor + (1.0 - tipFloor) * std::pow(1.0 - t, level ? 0.86 : 0.76));
}

// Largest child radius whose first ring still fits inside the parent.
inline double childOriginCap(double parentRadius) { return (parentRadius * 0.9) / 1.28; }

} // namespace Vegetation::Ptt
