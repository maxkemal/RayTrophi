#pragma once

#include <cstdint>
#include <vector>

namespace Backend {

// Per-light raster shadow atlas summary for a single rendered frame.
struct RasterShadowLightStats {
    uint32_t gpuLightIndex = 0;
    uint32_t lightType = 0; // 0=Point, 1=Directional, 2=Area, 3=Spot
    uint32_t faces = 0;
    uint32_t dirtyFaces = 0;
    uint32_t cachedFaces = 0;
    uint32_t drawCalls = 0;
    uint64_t triangles = 0;
    float farZ = 0.0f;
    bool culledByCamera = false;
    // LightInfluence (LightInfluence.h): effective range (0 = unbounded),
    // confinement box, and whether a visible pixel was inside the influence
    // recently. skippedIrrelevant: the faces kept last frame's depth because
    // no visible pixel needed this light.
    float influenceRange = 0.0f;
    bool influenceBox = false;
    bool relevant = true;
    bool skippedIrrelevant = false;
};

// Frame-wide raster shadow atlas instrumentation summary.
struct RasterShadowFrameStats {
    uint32_t totalViews = 0;
    uint32_t dirtyViews = 0;
    uint32_t cachedViews = 0;
    uint32_t totalDrawCalls = 0;
    uint64_t totalTriangles = 0;
    uint32_t culledLights = 0;
    uint32_t irrelevantLights = 0; // shadowed lights skipped by the relevance mask
    std::vector<RasterShadowLightStats> lights;
};

} // namespace Backend
