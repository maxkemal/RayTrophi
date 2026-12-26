#pragma once

#include "Water/WaterQuery.h"
#include "Water/WaterTypes.h"
#include "Water/WaterWorld.h"
#include "Vec3.h"

#include <cstdint>

namespace Water {

// Push constants for water_underwater.comp (96 bytes, 16-byte aligned).
struct alignas(16) GpuWaterUnderwaterPush {
    float screenSizeInvSize[4] = {1920.0f, 1080.0f, 1.0f / 1920.0f, 1.0f / 1080.0f};
    float depthNearFarTimeSub[4] = {0.1f, 1000.0f, 0.0f, 0.0f}; // z = time, w = submergedFactor
    float absorptionDensity[4] = {0.32f, 0.09f, 0.04f, 0.08f};  // rgb = absorption, w = fogDensity
    float scatteringGodRay[4] = {0.03f, 0.14f, 0.20f, 0.4f};    // rgb = scattering, w = godRayIntensity
    float surface[4] = {}; // x = mean level, y = wave height at camera
    float meniscusParams[4] = {0.5f, 0.025f, 0.5f, 0.0f};       // x = waterLineUV, y = thickness, z = causticProj, w = active
};

struct UnderwaterCameraState {
    bool isSubmerged = false;
    bool isIntersectingMeniscus = false;
    bool justEnteredWater = false;
    bool justExitedWater = false; // Hook to trigger VulkanLensWeather droplet burst.
    bool clippedOut = false;

    uint64_t bodyId = 0;
    float waterHeight = 0.0f;
    float meanHeight = 0.0f;
    float submersionDepth = 0.0f;
    float submergedFactor = 0.0f;  // 0 = dry, 1 = fully submerged
    float meniscusLineUV = 0.5f;   // 0..1 screen Y split when intersecting surface
    float audioLowPassHz = 20000.0f;

    WaterUnderwaterDesc optics;
};

// Evaluates camera submersion, near-plane meniscus split, exit lens-droplet
// hook, and underwater audio low-pass cutoff frequency.
UnderwaterCameraState evaluateUnderwaterCameraState(const WaterWorld& world,
                                                    const Vec3& cameraPos,
                                                    float nearPlaneMeters,
                                                    bool wasSubmerged);

// Packs camera state and viewport settings into GPU push constants.
GpuWaterUnderwaterPush packUnderwaterPushConstants(const UnderwaterCameraState& state,
                                                   float screenWidth,
                                                   float screenHeight,
                                                   float nearPlane,
                                                   float farPlane,
                                                   double timeSeconds);

} // namespace Water
