#pragma once

#include "Water/WaterTypes.h"
#include "Vec3.h"

#include <cstdint>
#include <vector>

namespace Water {

// 48-byte, 16-byte aligned river ribbon vertex consumed by water_river.vert/frag.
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
};

// Automatically detected base of a waterfall for plunge-pool foam rings & VFX mist.
struct WaterPlungePool {
    Vec3 position = Vec3(0.0f);
    float radiusMeters = 3.0f;
    float intensity = 1.0f;
};

struct WaterRiverMeshData {
    std::vector<WaterRiverVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<WaterPlungePool> plungePools;
    float totalLengthMeters = 0.0f;
    bool valid() const { return !vertices.empty() && !indices.empty(); }
};

struct WaterRiverMeshOptions {
    uint32_t subdivisionsPerSegment = 12;
    uint32_t widthSegments = 4;
    float bankSkirtDropMeters = 0.12f; // slight edge burial prevents bank light leaks
};

// Generates a smooth, watertight indexed ribbon mesh with hydrology attributes,
// waterfall curtain flags, and plunge-pool markers from a River WaterBody.
WaterRiverMeshData buildRiverRibbonMesh(const WaterBody& riverBody,
                                        const WaterRiverMeshOptions& options = {});

} // namespace Water
