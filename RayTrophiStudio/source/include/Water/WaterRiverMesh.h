#pragma once

#include "Water/WaterRiverCurve.h"
#include "Water/WaterTypes.h"
#include "Vec3.h"

#include <cstdint>
#include <vector>

namespace Water {

// 64-byte river ribbon vertex consumed by water_river.vert/frag.
struct alignas(16) WaterRiverVertex {
    float posX = 0.0f;
    float posY = 0.0f;
    float posZ = 0.0f;
    float alongMeters = 0.0f;

    float flowDirX = 1.0f;
    float flowDirY = 0.0f;
    float flowDirZ = 0.0f;
    float crossUV = 0.5f; // 0 = left bank, 0.5 = centerline, 1 = right bank

    float depth = 1.0f;
    float speed = 1.0f;
    float foamPotential = 0.0f;
    float waterfallFactor = 0.0f;

    float widthMeters = 1.0f;
    float along01 = 0.0f;  // along / river length: u of the baked flow field (W6a)
    float fallSeconds = 0.0f;   // W6b: since the lip of the last fall (RiverRing)
    float fallenMeters = 0.0f;
};
static_assert(sizeof(WaterRiverVertex) == 64, "water_river.vert vertex layout");

struct WaterRiverMeshData {
    std::vector<WaterRiverVertex> vertices;
    std::vector<uint32_t> indices;
    float totalLengthMeters = 0.0f;
    bool valid() const { return !vertices.empty() && !indices.empty(); }
};

struct WaterRiverMeshOptions {
    // 0 = by width (a quad about kRiverRingSpacingMeters across, 4..32): the
    // vertex shader raises the water in front of rocks and carries wakes.
    uint32_t widthSegments = 0;
    float bankSkirtDropMeters = 0.12f; // slight edge burial prevents bank light leaks
};

// Watertight indexed ribbon over the rings of the river's curve, with
// hydrology attributes. Falls: the ribbon is the main sheet, WaterFalls.h adds the rest.
WaterRiverMeshData buildRiverRibbonMesh(const RiverCurve& curve,
                                        const WaterRiverMeshOptions& options = {});

} // namespace Water
