#pragma once

#include "Water/WaterTypes.h"
#include "Water/WaterWorld.h"
#include "Vec3.h"

#include <cstdint>
#include <vector>

namespace Water {

// Layout-safe collision and optics query service over WaterWorld.
// Waves (W1): the long and mid bands of the body's wave set - the same h0
// modes the GPU FFT animates, summed on the CPU with the horizontal
// displacement inverted (WaterWaveSet.h). No GPU readback, no frame of lag.
// Call on the thread that edits the world; see WaterWaveSet.h.
struct WaterQueryOptions {
    uint64_t expectedLayoutVersion = 0; // 0 skips layout-mismatch check.
    bool includeWaves = true;
    bool respectClipVolumes = true;
};

WaterQuerySample queryWaterAt(const WaterWorld& world,
                              const Vec3& worldPos,
                              const WaterQueryOptions& options = {});

// Many points against one wave-set snapshot (buoyancy hulls, agents).
void queryWaterBatch(const WaterWorld& world,
                     const std::vector<Vec3>& worldPositions,
                     std::vector<WaterQuerySample>& out,
                     const WaterQueryOptions& options = {});

// Convenience helper for buoyancy / character submersion checks.
float sampleWaterHeightAt(const WaterWorld& world,
                          float worldX,
                          float worldZ,
                          bool* outFound = nullptr);

} // namespace Water
