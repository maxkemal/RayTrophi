#pragma once

#include "Water/WaterTypes.h"
#include "Water/WaterWorld.h"
#include "Vec3.h"

#include <cstdint>

namespace Water {

// Layout-safe collision and optics query service over WaterWorld.
// Phase 1 evaluates an analytical multi-band wave & spline baseline on the CPU;
// Phase 2/5 will plug GPU cascade readbacks behind this exact signature.
struct WaterQueryOptions {
    uint64_t expectedLayoutVersion = 0; // 0 skips layout-mismatch check.
    bool includeWaves = true;
    bool respectClipVolumes = true;
};

WaterQuerySample queryWaterAt(const WaterWorld& world,
                              const Vec3& worldPos,
                              const WaterQueryOptions& options = {});

// Convenience helper for buoyancy / character submersion checks.
float sampleWaterHeightAt(const WaterWorld& world,
                          float worldX,
                          float worldZ,
                          bool* outFound = nullptr);

} // namespace Water
