#pragma once

#include "Water/WaterTypes.h"
#include "Vec3.h"

#include <cstdint>

namespace Water {

// W4a-3 wet sand: CPU mirror of water_shore_field.glsl waterShoreWetness
// (the shaders are the authority; keep the two in step). Inputs are a shore
// field sample at the point, the body's surf (ShoreWaveParams: Hb, T, run-up
// R, water time / T) and the point's height above still water.
struct ShoreSurfInput {
    bool valid = false;        // inside a bound shore field
    float depth = 0.0f;        // still-water depth, 0 on land
    float sdf = 0.0f;          // distance to the waterline, < 0 over water
    float breakerHeight = 0.0f;
    float period = 0.0f;
    float runup = 0.0f;
    float phase = 0.0f;        // water time / T
};
struct ShoreWetnessSample {
    float moisture = 0.0f;     // 0 dry .. 1 saturated
    float film = 0.0f;         // 1 while a water sheet still covers the grains
    float swashLevel = 0.0f;   // swash level above still water right now (m)
    float reach = 0.0f;        // crest level the largest wave reaches here (m)
    float secondsDry = -1.0f;  // since the newest wave left the point; -1 none / covered
};
ShoreWetnessSample evaluateShoreWetness(const ShoreSurfInput& in, float x, float z,
                                        float heightAboveWater, float footprintMeters);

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

// Computes dual-phase flow UV offsets, slope, and waterfall/mist transition along a river segment.
DualPhaseFlowSample evaluateRiverFlowAndWaterfall(const WaterRiverPoint& a,
                                                  const WaterRiverPoint& b,
                                                  float t,
                                                  double timeSeconds,
                                                  float waterfallThresholdSlope = 0.65f,
                                                  float flowCycleSeconds = 2.0f);

} // namespace Water
