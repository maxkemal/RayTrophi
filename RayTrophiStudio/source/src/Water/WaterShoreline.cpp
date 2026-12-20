#include "Water/WaterShoreline.h"

#include <algorithm>
#include <cmath>

namespace Water {

namespace {

float smoothstep01(float edge0, float edge1, float x) {
    const float denom = edge1 - edge0;
    if (std::abs(denom) < 1e-6f) {
        return (x >= edge1) ? 1.0f : 0.0f;
    }
    const float t = std::clamp((x - edge0) / denom, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

} // namespace

ShorelineWetnessSample evaluateShorelineWetness(float waterElevation,
                                                float waveRunupMeters,
                                                float surfaceY,
                                                float wetBandHeightMeters) {
    ShorelineWetnessSample out;
    const float band = (std::max)(wetBandHeightMeters, 0.01f);
    const float runup = (std::max)(waveRunupMeters, 0.0f);
    const float wetTop = waterElevation + runup + band;

    if (surfaceY >= wetTop) {
        return out;
    }
    if (surfaceY <= waterElevation + runup) {
        out.wetness = 1.0f;
    } else {
        const float u = (surfaceY - (waterElevation + runup)) / band;
        out.wetness = 1.0f - smoothstep01(0.0f, 1.0f, u);
    }

    // Wet dielectric darkening + capillary smoothing (sand/rock becomes darker & shinier).
    out.albedoDarkening = 1.0f - out.wetness * 0.42f;
    out.roughnessScale = 1.0f - out.wetness * 0.72f;
    return out;
}

DualPhaseFlowSample evaluateRiverFlowAndWaterfall(const WaterRiverPoint& a,
                                                  const WaterRiverPoint& b,
                                                  float t,
                                                  double timeSeconds,
                                                  float waterfallThresholdSlope,
                                                  float flowCycleSeconds) {
    DualPhaseFlowSample out;
    const float ct = std::clamp(t, 0.0f, 1.0f);
    const float cycle = (std::max)(flowCycleSeconds, 0.1f);

    const double phaseBase = timeSeconds / static_cast<double>(cycle);
    out.phase0 = static_cast<float>(phaseBase - std::floor(phaseBase));
    const double phaseShifted = phaseBase + 0.5;
    out.phase1 = static_cast<float>(phaseShifted - std::floor(phaseShifted));
    out.blend = std::abs(0.5f - out.phase0) * 2.0f;

    const float dx = b.position.x - a.position.x;
    const float dy = b.position.y - a.position.y;
    const float dz = b.position.z - a.position.z;
    const float horizLen = std::sqrt(dx * dx + dz * dz);
    const float totalLen = std::sqrt(dx * dx + dy * dy + dz * dz);

    if (totalLen > 1e-5f) {
        out.flowDirection = Vec3(dx / totalLen, dy / totalLen, dz / totalLen);
    }

    out.speed = (std::max)(0.0f, a.flowSpeed + (b.flowSpeed - a.flowSpeed) * ct);

    // Downhill slope magnitude = drop / horizontal run.
    const float drop = (std::max)(0.0f, -dy);
    out.slope = (horizLen > 1e-4f) ? (drop / horizLen) : (drop > 1e-4f ? 10.0f : 0.0f);

    const float threshold = (std::max)(waterfallThresholdSlope, 0.05f);
    out.waterfallFactor = smoothstep01(threshold * 0.7f, threshold * 1.25f, out.slope);
    out.isWaterfall = (out.slope >= threshold);

    const float baseFoam = a.foamPotential + (b.foamPotential - a.foamPotential) * ct;
    const float rapidFoam = smoothstep01(0.45f, 1.1f, a.froude + (b.froude - a.froude) * ct);
    out.foamIntensity = std::clamp(
        (std::max)((std::max)(baseFoam, rapidFoam * 0.85f), out.waterfallFactor),
        0.0f, 1.0f);
    out.mistIntensity = out.waterfallFactor * std::clamp(out.speed * 0.25f, 0.15f, 1.0f);
    return out;
}

} // namespace Water
