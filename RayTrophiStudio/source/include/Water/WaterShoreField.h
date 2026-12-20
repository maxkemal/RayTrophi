#pragma once

#include <cstdint>
#include <vector>

namespace Water {

// Baked terrain-to-water shoreline field (platform-independent).
// Drives directional wave refraction, shoaling/breaking waves, swash runup,
// and automatic shoreline wetness without per-pixel RT probes.
struct ShoreFieldDesc {
    uint32_t width = 0;
    uint32_t height = 0;
    float worldOriginX = 0.0f;
    float worldOriginZ = 0.0f;
    float worldSizeX = 100.0f;
    float worldSizeZ = 100.0f;
    float waterElevation = 0.0f;
    float waveRunupMeters = 0.35f;
    float wetBandHeightMeters = 0.55f;
    float maxDistanceMeters = 40.0f;
};

struct ShoreFieldSample {
    float depth = 0.0f;          // >= 0 in water (meters)
    float signedDistance = 0.0f; // < 0 in water, > 0 on land (meters)
    float shoreNormalX = 0.0f;   // points toward deeper water
    float shoreNormalZ = 0.0f;
    float wetness = 0.0f;        // 0 = dry, 1 = saturated
};

struct ShoreFieldData {
    ShoreFieldDesc desc;
    std::vector<float> depth;
    std::vector<float> signedDistance;
    std::vector<float> shoreNormalX;
    std::vector<float> shoreNormalZ;
    std::vector<float> wetness;

    // Interleaved RGBA32F (r=depth, g=signedDistance, b=normalX, a=normalZ)
    // ready for direct GPU upload into Depth/ShoreSDF textures.
    std::vector<float> packRgba32f() const;

    ShoreFieldSample sampleWorld(float worldX, float worldZ) const;
    bool valid() const;
};

// Computes exact depth, chamfer-approximated Euclidean Shore SDF,
// shore normal vectors, and shoreline wetness from a row-major terrain heightmap.
ShoreFieldData buildShoreFieldFromHeightmap(const float* terrainHeights,
                                            const ShoreFieldDesc& desc);

} // namespace Water
