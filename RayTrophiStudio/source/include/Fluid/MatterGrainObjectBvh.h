#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace RayTrophiSim {
class SimulationComputeContext;
struct SurfaceMeshTriangle;

namespace Fluid {
struct MatterGrainGpuRuntime;
struct MatterGrainMotion;
struct MatterGrainStepReport;

std::size_t grainInstanceBytes(std::size_t faces, const MatterGrainMotion* motion);

bool updateGrainObjects(SimulationComputeContext& compute, MatterGrainGpuRuntime& runtime,
    const std::vector<SurfaceMeshTriangle>& triangles, const MatterGrainMotion& motion,
    float dt, float positionTolerance, MatterGrainStepReport& report, std::string& error);

} // namespace Fluid
} // namespace RayTrophiSim
