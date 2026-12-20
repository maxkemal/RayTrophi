#pragma once

#include "Fluid/MatterGrainColliderBvh.h"

namespace RayTrophiSim::Fluid {

// Internal BLAS builder. Shell connectivity belongs to the whole reference
// scene and is assigned in source order after all object ranges are known.
bool buildGrainObjectTree(const std::vector<SurfaceMeshTriangle>& triangles,
    MatterGrainColliderBvh& result, std::string& error);
std::vector<uint32_t> grainReferenceShells(const std::vector<SurfaceMeshTriangle>& triangles);
void assignGrainShells(MatterGrainColliderBvh& tree, uint32_t first,
    const std::vector<uint32_t>& shells);

} // namespace RayTrophiSim::Fluid
