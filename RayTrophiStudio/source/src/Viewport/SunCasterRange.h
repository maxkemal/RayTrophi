#pragma once

#include "Vec3.h"

#include <algorithm>
#include <cstdlib>

namespace Backend::SunCasterRange {

// Extrude a sun tile toward the sun (every cascade since 2026-12-15). Keep its XY texel density
// and the receiver-side clipping plane unchanged. Bucket the reach so
// small camera translations don't continuously resize the projection.
inline float reach(float radius, bool extrude, const Vec3& center, const Vec3& sun,
                   const Vec3& lo, const Vec3& hi) {
    const float local = 2.0f * radius;
    if (!extrude || !(local > 0.0f)) {
        return local;
    }
    const Vec3 extreme(sun.x >= 0.0f ? hi.x : lo.x,
                       sun.y >= 0.0f ? hi.y : lo.y,
                       sun.z >= 0.0f ? hi.z : lo.z);
    const float projection = Vec3::dot(extreme - center, sun);
    if (projection <= local) {
        return local;
    }
    static const bool enabled = [] {
        const char* value = std::getenv("RT_SHADOW_DISTANT_CASTERS");
        return !value || value[0] != '0';
    }();
    if (!enabled) {
        return local;
    }
    float extent = local;
    while (extent < projection + 0.1f && extent < 1024.0f) {
        extent *= 2.0f;
    }
    return std::max(local, std::min(extent, 1024.0f));
}

} // namespace Backend::SunCasterRange
