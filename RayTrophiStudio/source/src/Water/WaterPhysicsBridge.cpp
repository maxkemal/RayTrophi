#include "Water/WaterPhysicsBridge.h"
#include "Water/WaterInteractionQueue.h"

#include <algorithm>
#include <cmath>

namespace Water {

namespace {

float vecLen(const Vec3& v) {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

Vec3 vecCross(const Vec3& a, const Vec3& b) {
    return Vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

Vec3 clampMagnitude(const Vec3& v, float maxMag) {
    const float len = vecLen(v);
    if (len <= maxMag || len < 1e-6f) {
        return v;
    }
    const float s = maxMag / len;
    return Vec3(v.x * s, v.y * s, v.z * s);
}

} // namespace

WaterBuoyancyResult evaluateBodyBuoyancy(const WaterWorld& world,
                                         const Vec3& bodyCenterOfMass,
                                         const std::vector<WaterBuoyancyPoint>& points,
                                         const WaterBuoyancyParams& params) {
    WaterBuoyancyResult result;
    result.nextSubmergedStates.resize(points.size(), false);
    if (points.empty()) {
        return result;
    }

    WaterQueryOptions qOpts;
    qOpts.expectedLayoutVersion = params.expectedLayoutVersion;
    qOpts.includeWaves = true;
    qOpts.respectClipVolumes = true;

    const float rho = (std::max)(params.fluidDensity, 1.0f);
    const float g = (std::max)(params.gravity, 0.0f);
    const float maxF = (std::max)(params.maxForcePerPoint, 1.0f);

    float totalSubmerged = 0.0f;
    int submergedCount = 0;
    Vec3 flowSum(0.0f);

    for (size_t i = 0; i < points.size(); ++i) {
        const WaterBuoyancyPoint& pt = points[i];
        const WaterQuerySample sample = queryWaterAt(world, pt.worldPos, qOpts);

        if (sample.layoutMismatch) {
            result.layoutMismatch = true;
            return result;
        }
        if (!sample.valid || sample.clipped) {
            continue;
        }

        result.valid = true;
        const float radius = (std::max)(pt.sampleRadius, 0.05f);
        const float depthBelowSurface = sample.height - pt.worldPos.y;

        // Smooth submersion fraction across [height + radius .. height - radius].
        const float subFrac = std::clamp((depthBelowSurface + radius) / (2.0f * radius), 0.0f, 1.0f);
        const bool isSubmerged = (subFrac > 0.0f);
        result.nextSubmergedStates[i] = isSubmerged;

        if (!isSubmerged) {
            continue;
        }

        result.anySubmerged = true;
        totalSubmerged += subFrac;
        ++submergedCount;
        flowSum = Vec3(flowSum.x + sample.flowVelocity.x,
                       flowSum.y + sample.flowVelocity.y,
                       flowSum.z + sample.flowVelocity.z);

        // 1. Archimedean upward buoyancy force: F = rho * g * V_submerged
        const float buoyForceY = rho * g * (std::max)(pt.displacedVolume, 0.0f) * subFrac;

        // 2. Relative-velocity drag (couples river currents to rigid bodies!)
        const Vec3 relVel(
            sample.flowVelocity.x - pt.pointVelocity.x,
            sample.flowVelocity.y - pt.pointVelocity.y,
            sample.flowVelocity.z - pt.pointVelocity.z
        );
        const float relSpeed = vecLen(relVel);
        const float dragMag = subFrac * (std::max)(pt.dragArea, 0.0f) * rho * 0.001f *
                              (params.linearDragCoeff + params.quadraticDragCoeff * relSpeed);
        const Vec3 dragForce(relVel.x * dragMag, relVel.y * dragMag, relVel.z * dragMag);

        const Vec3 ptForce = clampMagnitude(
            Vec3(dragForce.x, buoyForceY + dragForce.y, dragForce.z), maxF);

        result.totalForce = Vec3(
            result.totalForce.x + ptForce.x,
            result.totalForce.y + ptForce.y,
            result.totalForce.z + ptForce.z
        );

        const Vec3 lever(
            pt.worldPos.x - bodyCenterOfMass.x,
            pt.worldPos.y - bodyCenterOfMass.y,
            pt.worldPos.z - bodyCenterOfMass.z
        );
        const Vec3 tau = vecCross(lever, ptForce);
        result.totalTorque = Vec3(
            result.totalTorque.x + tau.x,
            result.totalTorque.y + tau.y,
            result.totalTorque.z + tau.z
        );

        // 3. Emit dynamic wake impulse for moving objects near the surface.
        if (subFrac > 0.05f && subFrac < 0.95f) {
            const float speed = vecLen(pt.pointVelocity);
            if (speed > 0.25f) {
                WaterWakeImpulse impulse;
                impulse.worldPos = Vec3(pt.worldPos.x, sample.height, pt.worldPos.z);
                impulse.radiusMeters = radius * 1.4f;
                impulse.strength = std::clamp(-pt.pointVelocity.y * 0.08f + speed * 0.03f,
                                              -1.0f, 1.0f);
                result.wakeImpulses.push_back(impulse);
            }
        }

        // 4. Emit splash event on high-speed dry -> submerged transition.
        if (!pt.wasSubmerged && pt.pointVelocity.y < -params.splashSpeedThreshold) {
            const float impactSpeed = -pt.pointVelocity.y;
            WaterSplashEvent ev;
            ev.worldPos = Vec3(pt.worldPos.x, sample.height, pt.worldPos.z);
            ev.impactSpeed = impactSpeed;
            ev.intensity = std::clamp(
                (impactSpeed - params.splashSpeedThreshold) / 6.0f + 0.25f, 0.2f, 1.0f);
            ev.bodyId = sample.bodyId;
            result.splashEvents.push_back(ev);
        }
    }

    result.submergedFraction = totalSubmerged / static_cast<float>(points.size());
    if (submergedCount > 0) {
        const float invCount = 1.0f / static_cast<float>(submergedCount);
        result.averageFlowVelocity = Vec3(
            flowSum.x * invCount, flowSum.y * invCount, flowSum.z * invCount);
    }

    return result;
}

void publishBuoyancyEvents(const WaterBuoyancyResult& result) {
    if (!result.valid) {
        return;
    }
    WaterInteractionQueue& queue = WaterInteractionQueue::global();
    for (const WaterWakeImpulse& impulse : result.wakeImpulses) {
        queue.pushWakeImpulse(impulse);
    }
    for (const WaterSplashEvent& ev : result.splashEvents) {
        queue.pushSplashEvent(ev);
    }
}

} // namespace Water
