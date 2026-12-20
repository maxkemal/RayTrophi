#pragma once

#include "RigidBodySystem.h"

namespace RayTrophiSim {

// Only small, pre-cut pieces. Keep large fractured platforms walkable.
inline bool smallFracturePiece(const RigidBodyObject& body) {
    const auto& half = body.rest_half_extents;
    constexpr float max_half_extent = 0.225f;
    return body.enabled && body.rest_captured && body.getBreakable() &&
           body.fracture && !body.fracture->fracture_group.empty() &&
           half.x > 0.f && half.y > 0.f && half.z > 0.f &&
           half.x <= max_half_extent && half.y <= max_half_extent &&
           half.z <= max_half_extent;
}

} // namespace RayTrophiSim
