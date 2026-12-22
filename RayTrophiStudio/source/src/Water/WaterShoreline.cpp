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

// ── W4a-3 wet sand: mirror of water_shore_field.glsl ──────────────────────
namespace {

float glslFract(float v) { return v - std::floor(v); }

float surfHash(float n) {
    return glslFract(std::sin(n * 127.1f + 311.7f) * 43758.5453f);
}

float surfCount(const ShoreSurfInput& in, float x, float z) {
    const float T = (std::max)(in.period, 2.0f);
    const float c = std::sqrt(9.81f * (std::max)(in.breakerHeight / 0.78f, 0.3f));
    const float scatter = 0.35f * (std::sin(x * 0.021f + z * 0.013f) +
                                   std::sin(x * -0.008f + z * 0.017f + 1.7f));
    return in.phase - in.sdf / (c * T) + scatter;
}

float surfWaveAmp(float idx) {
    const float group = 0.5f + 0.5f * std::sin(idx * 0.9f + 1.3f);
    const float t = 0.6f * group + 0.4f * surfHash(idx);
    return 0.5f + 0.5f * t;
}

float surfReach(const ShoreSurfInput& in) {
    const float hb = (std::max)(in.breakerHeight / 0.78f, 0.3f);
    const float offshore = 1.0f - smoothstep01(0.5f * hb, 1.5f * hb, in.depth);
    const float reach = std::clamp(20.0f * in.runup, 5.0f, 40.0f);
    const float inland = 1.0f - smoothstep01(0.7f * reach, reach, in.sdf);
    return in.runup * offshore * inland;
}

float surfShape(float ph) {
    if (ph < 0.25f) {
        return smoothstep01(0.0f, 0.25f, ph);
    }
    return std::pow(std::clamp(1.0f - (ph - 0.25f) / 0.75f, 0.0f, 1.0f), 1.6f);
}

constexpr int kWetLookback = 8;
constexpr float kWetFilmSeconds = 3.0f;
constexpr float kWetDrySeconds = 45.0f;
constexpr float kWetDamp = 0.55f;

} // namespace

ShoreWetnessSample evaluateShoreWetness(const ShoreSurfInput& in, float x, float z,
                                        float height, float footprint) {
    ShoreWetnessSample w;
    if (!in.valid || !(in.period > 0.0f) || !(in.runup > 0.0f)) {
        return w;
    }
    const float L = surfReach(in);
    w.reach = L;
    const float p = surfCount(in, x, z);
    const float base = std::floor(p);
    const float ph = p - base;
    w.swashLevel = L * surfWaveAmp(base) * surfShape(ph);
    if (height <= 0.0f && in.sdf <= 0.0f) {
        w.moisture = 1.0f;
        w.film = 1.0f;
        return w;
    }
    const float edge = (std::max)(0.02f, footprint);
    if (L <= 1e-3f || height > L + edge + 0.25f + 0.1f * in.runup) {
        return w;
    }
    const float damp = kWetDamp * (1.0f - smoothstep01(0.0f, 0.15f + 0.1f * in.runup, height - L));
    const float T = (std::max)(in.period, 2.0f);
    float fresh = 0.0f;
    float film = 0.0f;
    for (int k = 0; k < kWetLookback; ++k) {
        const float top = L * surfWaveAmp(base - static_cast<float>(k));
        const float over = top - height;
        if (over <= -edge) {
            continue;
        }
        const float reached = smoothstep01(-edge, edge, over);
        const float r = std::clamp(height / (std::max)(top, 1e-4f), 0.0f, 1.0f);
        const float phIn = 0.25f * (0.5f - std::sin(std::asin(1.0f - 2.0f * r) / 3.0f));
        const float phOut = 0.25f + 0.75f * (1.0f - std::pow(r, 1.0f / 1.6f));
        if (k == 0 && ph < phIn) {
            continue;
        }
        if (k == 0 && ph < phOut) {
            fresh = reached;
            film = reached;
            break;
        }
        const float dry = (ph + static_cast<float>(k) - phOut) * T;
        w.secondsDry = dry;
        fresh = reached * std::exp(-dry / kWetDrySeconds);
        film = reached * std::exp(-dry / kWetFilmSeconds);
        break;
    }
    const float wet = fresh > 1e-4f ? kWetDamp + (1.0f - kWetDamp) * fresh : 0.0f;
    w.moisture = (std::max)(damp, wet);
    w.film = film;
    return w;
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
