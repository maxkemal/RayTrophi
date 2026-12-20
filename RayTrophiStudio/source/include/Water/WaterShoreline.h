#pragma once

#include "Water/WaterTypes.h"
#include "Vec3.h"

#include <cstdint>

namespace Water {

// Automatic shoreline wetness response above the water + wave runup line.
struct ShorelineWetnessSample {
    float wetness = 0.0f;         // 0 = dry, 1 = fully saturated
    float albedoDarkening = 1.0f; // multiplier for wet rock/sand albedo
    float roughnessScale = 1.0f;  // multiplier for wet surface roughness
};

// Dual-phase flow-map sampling parameters (Vlachos 2010).
struct DualPhaseFlowSample {
    float phase0 = 0.0f;
    float phase1 = 0.0f;
    float blend = 0.0f;
    Vec3 flowDirection = Vec3(1.0f, 0.0f, 0.0f);
    float speed = 0.0f;
    float slope = 0.0f;
    bool isWaterfall = false;
    float waterfallFactor = 0.0f;
    float foamIntensity = 0.0f;
    float mistIntensity = 0.0f;
};

// Push constants for water_swe_step.comp (32 bytes, 16-byte aligned).
struct alignas(16) GpuWaterSwePush {
    uint32_t resolution = 256;
    float cellSizeMeters = 0.25f;
    float deltaTime = 0.016f;
    float gravity = 9.81f;
    float damping = 0.992f;
    float waveSpeedClamp = 6.0f;
    float minActiveDepth = 0.001f;
    float pad0 = 0.0f;
};

// Push constants for water_foam_update.comp (32 bytes, 16-byte aligned).
struct alignas(16) GpuWaterFoamPush {
    uint32_t resolution = 256;
    float cellSizeMeters = 0.25f;
    float deltaTime = 0.016f;
    float decayRate = 0.45f;
    float shoreFoamDistance = 2.0f;
    float shoreFoamIntensity = 0.65f;
    float swashPhase = 0.0f;
    float rapidSpeedThreshold = 2.2f;
};

// Computes automatic terrain/rock wetness band above the current water level.
ShorelineWetnessSample evaluateShorelineWetness(float waterElevation,
                                                float waveRunupMeters,
                                                float surfaceY,
                                                float wetBandHeightMeters = 0.45f);

// Computes dual-phase flow UV offsets, slope, and waterfall/mist transition along a river segment.
DualPhaseFlowSample evaluateRiverFlowAndWaterfall(const WaterRiverPoint& a,
                                                  const WaterRiverPoint& b,
                                                  float t,
                                                  double timeSeconds,
                                                  float waterfallThresholdSlope = 0.65f,
                                                  float flowCycleSeconds = 2.0f);

} // namespace Water
