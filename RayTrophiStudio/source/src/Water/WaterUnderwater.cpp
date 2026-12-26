#include "Water/WaterUnderwater.h"

#include <algorithm>
#include <cmath>

namespace Water {

UnderwaterCameraState evaluateUnderwaterCameraState(const WaterWorld& world,
                                                    const Vec3& cameraPos,
                                                    float nearPlaneMeters,
                                                    bool wasSubmerged) {
    UnderwaterCameraState state;
    const WaterQuerySample sample = queryWaterAt(world, cameraPos);

    if (sample.clipped) {
        state.clippedOut = true;
        state.justExitedWater = wasSubmerged;
        return state;
    }

    if (!sample.valid) {
        state.justExitedWater = wasSubmerged;
        return state;
    }

    const WaterBody* body = world.findBody(sample.bodyId);
    if (!body || !body->underwater.enabled) {
        state.justExitedWater = wasSubmerged;
        return state;
    }

    state.bodyId = sample.bodyId;
    state.waterHeight = sample.height;
    state.meanHeight = sample.surfaceElevation;
    state.optics = body->underwater;

    const float halfBand = (std::max)(nearPlaneMeters, body->underwater.meniscusThickness);
    const float signedDist = cameraPos.y - sample.height;

    state.isSubmerged = (signedDist < 0.0f);
    state.isIntersectingMeniscus = (std::abs(signedDist) <= halfBand);
    state.submersionDepth = (std::max)(0.0f, -signedDist);
    state.submergedFactor = std::clamp(0.5f - signedDist / (2.0f * halfBand), 0.0f, 1.0f);
    state.meniscusLineUV = std::clamp(0.5f + signedDist / (2.0f * halfBand), 0.0f, 1.0f);

    state.justEnteredWater = (!wasSubmerged && state.isSubmerged);
    state.justExitedWater = (wasSubmerged && !state.isSubmerged);

    // Smoothly transition audio low-pass filter from 20 kHz dry air to murky underwater cutoff.
    const float targetHz = std::clamp(body->underwater.audioLowPassHz, 120.0f, 20000.0f);
    state.audioLowPassHz = 20000.0f + (targetHz - 20000.0f) * state.submergedFactor;
    return state;
}

GpuWaterUnderwaterPush packUnderwaterPushConstants(const UnderwaterCameraState& state,
                                                   float screenWidth,
                                                   float screenHeight,
                                                   float nearPlane,
                                                   float farPlane,
                                                   double timeSeconds) {
    GpuWaterUnderwaterPush pc;
    const float w = (std::max)(screenWidth, 1.0f);
    const float h = (std::max)(screenHeight, 1.0f);
    pc.screenSizeInvSize[0] = w;
    pc.screenSizeInvSize[1] = h;
    pc.screenSizeInvSize[2] = 1.0f / w;
    pc.screenSizeInvSize[3] = 1.0f / h;

    // Wrap time to keep float precision crisp in long sessions.
    const float wrappedTime = static_cast<float>(std::fmod(timeSeconds, 3600.0));
    pc.depthNearFarTimeSub[0] = (std::max)(nearPlane, 0.01f);
    pc.depthNearFarTimeSub[1] = (std::max)(farPlane, pc.depthNearFarTimeSub[0] + 1.0f);
    pc.depthNearFarTimeSub[2] = wrappedTime;
    pc.depthNearFarTimeSub[3] = state.submergedFactor;

    pc.absorptionDensity[0] = state.optics.fogAbsorptionRgb.x;
    pc.absorptionDensity[1] = state.optics.fogAbsorptionRgb.y;
    pc.absorptionDensity[2] = state.optics.fogAbsorptionRgb.z;
    pc.absorptionDensity[3] = state.optics.fogDensity;

    pc.scatteringGodRay[0] = state.optics.fogScatteringRgb.x;
    pc.scatteringGodRay[1] = state.optics.fogScatteringRgb.y;
    pc.scatteringGodRay[2] = state.optics.fogScatteringRgb.z;
    pc.scatteringGodRay[3] = state.optics.godRayIntensity;

    pc.meniscusParams[0] = state.meniscusLineUV;
    pc.meniscusParams[1] = state.optics.meniscusThickness;
    pc.meniscusParams[2] = state.optics.causticProjection;
    pc.meniscusParams[3] = state.isIntersectingMeniscus ? 1.0f : 0.0f;
    pc.surface[0] = state.meanHeight;
    pc.surface[1] = state.waterHeight;
    return pc;
}

} // namespace Water
