#pragma once

#include <cmath>

namespace ScatterLod {

// The binding loop already knows the source key. Pass the local half extents
// through the existing binding, without a reverse lookup for every owner.
template<class BoundsMap>
void readHalfExtent(const BoundsMap& boxes, const typename BoundsMap::key_type& key,
                    float (&half)[4]) {
    half[0] = half[1] = half[2] = half[3] = 0.0f;
    const auto it = boxes.find(key);
    if (it == boxes.end() || !it->second.is_valid()) {
        return;
    }
    const auto extent = it->second.max - it->second.min;
    if (!std::isfinite(extent.x) || !std::isfinite(extent.y) || !std::isfinite(extent.z)) {
        return;
    }
    half[0] = extent.x * 0.5f;
    half[1] = extent.y * 0.5f;
    half[2] = extent.z * 0.5f;
    // Only the automatic policy enables the projected fit in raster_cull.
}

inline float enableAutoFit(float (&half)[4]) {
    const float radius = std::sqrt(half[0] * half[0] + half[1] * half[1] + half[2] * half[2]);
    if (!(radius > 0.0f) || !std::isfinite(radius)) {
        return 0.0f;
    }
    half[3] = 1.0f;
    return radius;
}

} // namespace ScatterLod
