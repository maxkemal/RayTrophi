#pragma once

#include "Water/WaterGpuAbi.h"
#include "Water/WaterTypes.h"
#include "Water/WaterWorld.h"
#include "Vec3.h"

#include <cstdint>
#include <vector>

namespace Water {

struct WaterClipmapVertex {
    float x = 0.0f;
    float z = 0.0f;
    float ringIndex = 0.0f;
    float morphFactor = 0.0f;
};

struct WaterClipmapMesh {
    std::vector<WaterClipmapVertex> vertices;
    std::vector<uint32_t> indices;
    int ringCount = 0;
    int ringResolution = 0;
};

struct WaterCascadeFrame {
    uint32_t activeSliceCount = 0;
    uint32_t culledSliceCount = 0;
    uint32_t packedBodyCount = 0;
    double timeSeconds = 0.0;
    std::vector<GpuWaterCascadeSlice> slices;
    std::vector<GpuWaterBodyParams> bodies;
};

// Manages camera-centered snapped LOD cascade slices, AABB overlap culling
// (skipping compute dispatch on empty slices), GPU body packing, and clipmap
// ring geometry generation. Platform-independent (Studio + Player + Android).
class WaterCascadeManager {
public:
    WaterCascadeManager() = default;

    // Evaluates all cascade slices centered around cameraPos and packs active
    // WaterBody records into 16-byte aligned GPU structs.
    WaterCascadeFrame buildFrame(const WaterWorld& world, const Vec3& cameraPos) const;

    // Generates a camera-centered geometric clipmap grid (center patch +
    // concentric LOD rings) with vertex morph factors for seam-free blending.
    static WaterClipmapMesh buildClipmapMesh(int ringCount, int ringResolution, float baseHalfExtent);

    // Helper: returns the world span (meters) of cascade slice index i.
    static float sliceSpanMeters(const WaterCascadeConfig& config, int sliceIndex);
};

} // namespace Water
