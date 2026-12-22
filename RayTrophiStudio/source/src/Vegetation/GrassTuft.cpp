#include "Vegetation/GrassTuft.h"
#include "PlantBloom.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace Vegetation {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

// Pure, stateless SplitMix64 mixing so each (seed, bladeIndex, channel) is fully independent
// of execution order and thread count.
uint64_t splitMix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

float unitFloat(uint64_t seed, uint32_t bladeIndex, uint32_t channel) {
    const uint64_t h = splitMix64(
        seed ^ (static_cast<uint64_t>(bladeIndex) * 0x9e3779b185ebca87ULL) ^
        (static_cast<uint64_t>(channel) * 0xc2b2ae3d27d4eb4fULL));
    // 24 bits of mantissa precision in [0, 1).
    return static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
}

float signedFloat(uint64_t seed, uint32_t bladeIndex, uint32_t channel) {
    return unitFloat(seed, bladeIndex, channel) * 2.0f - 1.0f;
}

bool isFiniteColor(const std::array<float, 3>& c) {
    for (float v : c) {
        if (!std::isfinite(v) || v < 0.0f) {
            return false;
        }
    }
    return true;
}

void pushVec3(std::vector<float>& out, float x, float y, float z) {
    out.push_back(x);
    out.push_back(y);
    out.push_back(z);
}

void normalizeOrUp(float& x, float& y, float& z) {
    const float lenSq = x * x + y * y + z * z;
    if (lenSq > 1.0e-12f) {
        const float inv = 1.0f / std::sqrt(lenSq);
        x *= inv;
        y *= inv;
        z *= inv;
    } else {
        x = 0.0f;
        y = 1.0f;
        z = 0.0f;
    }
}

std::string checkRange(const char* name, float value, float lo, float hi) {
    if (!std::isfinite(value)) {
        return std::string(name) + ": value must be finite";
    }
    if (value < lo || value > hi) {
        return std::string(name) + ": value out of range";
    }
    return {};
}

void emitBlade(const GrassTuftParams& params, uint32_t bladeIndex, uint32_t segments, Part& part) {
    const uint64_t seed = params.seed;

    // Root placement inside disk with mild center bias so the tuft reads as a single clump.
    const float radial = std::sqrt(unitFloat(seed, bladeIndex, 0u)) * params.clumpRadius;
    const float clumpAngle = unitFloat(seed, bladeIndex, 1u) * kTwoPi;
    const float rootX = std::cos(clumpAngle) * radial;
    const float rootZ = std::sin(clumpAngle) * radial;

    // Per-blade orientation and shape.
    const float yaw = unitFloat(seed, bladeIndex, 2u) * kTwoPi;
    const float dirX = std::cos(yaw);
    const float dirZ = std::sin(yaw);
    const float sideX = -dirZ;
    const float sideZ = dirX;

    const float hVar = 1.0f + signedFloat(seed, bladeIndex, 3u) * params.heightVariation;
    const float height = std::max(GrassTuftLimits::kMinHeight * 0.5f, params.bladeHeight * hVar);

    const float wVar = 1.0f + signedFloat(seed, bladeIndex, 4u) * params.widthVariation;
    const float baseWidth = std::max(GrassTuftLimits::kMinWidth * 0.5f, params.bladeWidth * wVar);

    const float bVar = 1.0f + signedFloat(seed, bladeIndex, 5u) * params.bendVariation;
    const float bendAmount = std::max(0.0f, params.bend * bVar);

    const float radialBias = params.clumpRadius > 1.0e-5f ? (radial / params.clumpRadius) : 0.0f;
    const float tiltAngle = std::max(
        0.0f,
        params.tilt * (0.45f + 0.55f * radialBias) +
            signedFloat(seed, bladeIndex, 6u) * params.tiltSpread);

    const float sinTilt = std::sin(tiltAngle);
    const float cosTilt = std::cos(tiltAngle);

    // Subtle per-blade brightness shift keeps neighbouring blades readable.
    const float tintShift = 0.88f + 0.24f * unitFloat(seed, bladeIndex, 7u);

    const uint32_t baseVertex = static_cast<uint32_t>(part.position.size() / 3u);

    // Emit pairs of vertices for rows 0 .. segments - 1, then a single tip vertex.
    for (uint32_t row = 0; row < segments; ++row) {
        const float t = static_cast<float>(row) / static_cast<float>(segments);
        const float reach = height * (t * sinTilt + 0.5f * bendAmount * t * t);
        const float py = height * (t * cosTilt - 0.12f * bendAmount * t * t * t);
        const float cx = rootX + dirX * reach;
        const float cz = rootZ + dirZ * reach;

        // Tangent along blade centerline in the (dir, +Y) plane.
        const float dReach = height * (sinTilt + bendAmount * t);
        const float dY = height * (cosTilt - 0.36f * bendAmount * t * t);
        // Normal perpendicular to both side and tangent: (side x tangent).
        float nx = -dY * dirX;
        float ny = dReach;
        float nz = -dY * dirZ;
        normalizeOrUp(nx, ny, nz);

        // Smooth taper from base width to tip.
        const float taperProfile = 1.0f - params.taper * std::pow(t, 1.35f);
        const float halfW = 0.5f * baseWidth * std::max(0.02f, taperProfile);

        // Root-to-tip linear colour gradient with mild ambient darkening at base.
        const float shade = (0.55f + 0.45f * t) * tintShift;
        const float cr = (params.rootColor[0] + (params.tipColor[0] - params.rootColor[0]) * t) * shade;
        const float cg = (params.rootColor[1] + (params.tipColor[1] - params.rootColor[1]) * t) * shade;
        const float cb = (params.rootColor[2] + (params.tipColor[2] - params.rootColor[2]) * t) * shade;

        // Upstream / glTF UV convention: v grows downward (1 at root, 0 at tip).
        const float v = 1.0f - t;

        // Left vertex.
        pushVec3(part.position, cx - sideX * halfW, py, cz - sideZ * halfW);
        pushVec3(part.normal, nx, ny, nz);
        pushVec3(part.color, cr, cg, cb);
        part.uv.push_back(0.0f);
        part.uv.push_back(v);

        // Right vertex.
        pushVec3(part.position, cx + sideX * halfW, py, cz + sideZ * halfW);
        pushVec3(part.normal, nx, ny, nz);
        pushVec3(part.color, cr, cg, cb);
        part.uv.push_back(1.0f);
        part.uv.push_back(v);
    }

    // Single tip vertex at t = 1.0.
    {
        const float tipReach = height * (sinTilt + 0.5f * bendAmount);
        const float tipY = height * (cosTilt - 0.12f * bendAmount);
        const float tipX = rootX + dirX * tipReach;
        const float tipZ = rootZ + dirZ * tipReach;

        const float dReach = height * (sinTilt + bendAmount);
        const float dY = height * (cosTilt - 0.36f * bendAmount);
        float nx = -dY * dirX;
        float ny = dReach;
        float nz = -dY * dirZ;
        normalizeOrUp(nx, ny, nz);

        pushVec3(part.position, tipX, tipY, tipZ);
        pushVec3(part.normal, nx, ny, nz);
        pushVec3(
            part.color,
            params.tipColor[0] * tintShift,
            params.tipColor[1] * tintShift,
            params.tipColor[2] * tintShift);
        part.uv.push_back(0.5f);
        part.uv.push_back(0.0f);
    }

    // Connect quad strips for rows 0 .. segments - 2.
    for (uint32_t row = 0; row + 1u < segments; ++row) {
        const uint32_t bl = baseVertex + row * 2u;
        const uint32_t br = bl + 1u;
        const uint32_t tl = bl + 2u;
        const uint32_t tr = bl + 3u;
        part.indices.push_back(bl);
        part.indices.push_back(br);
        part.indices.push_back(tr);
        part.indices.push_back(bl);
        part.indices.push_back(tr);
        part.indices.push_back(tl);
    }

    // Connect final triangle to tip vertex.
    const uint32_t lastL = baseVertex + (segments - 1u) * 2u;
    const uint32_t lastR = lastL + 1u;
    const uint32_t tip = lastL + 2u;
    part.indices.push_back(lastL);
    part.indices.push_back(lastR);
    part.indices.push_back(tip);
}

struct Plume {
    uint32_t stems;
    float length;
    float width;
    float arc;
    float spread;
};

// Reuse the actual terminal point of a blade as the base of its inflorescence.
// The spine and seed sprays share a centreline at both mesh qualities.
void emitPlume(Part& part, const GrassTuftParams& p, const Plume& shape, uint32_t id) {
    const bool low = p.detail == GrassTuftDetail::Low;
    const size_t offset = part.position.size() - 3;
    const float x = part.position[offset];
    const float y = part.position[offset + 1];
    const float z = part.position[offset + 2];
    const float yaw = kTwoPi * unitFloat(p.seed, id, 2);
    const float scale = p.bladeHeight * (0.86f + 0.28f * unitFloat(p.seed, id, 20));
    const float len = shape.length * scale;
    const float width = shape.width * scale;
    const float arc = shape.arc * (0.75f + 0.5f * unitFloat(p.seed, id, 21));
    const float phase = kTwoPi * unitFloat(p.seed, id, 22);
    const auto ribbon = [&](float t0, float t1, float angle, float radius,
                            float spread, int rows, float shade) {
        const float dx = std::cos(angle);
        const float dz = std::sin(angle);
        for (int j = 0; j <= rows; ++j) {
            const float q = float(j) / rows;
            const float t = t0 + q * (t1 - t0);
            const float bend = len * arc * t * t;
            const float cx = x + bend * std::cos(yaw) + dx * spread * q;
            const float cz = z + bend * std::sin(yaw) + dz * spread * q;
            const float cy = y + len * (t - 0.28f * arc * t * t);
            const float w = radius * (0.09f + 0.91f * std::sin(kPi * q));
            const auto index = static_cast<uint32_t>(part.position.size() / 3);
            const float brightness = shade * (0.79f + 0.21f * t);
            float nx = -dx;
            float nz = -dz;
            const float slope = 2.f * arc * t;
            float ny = (slope * std::cos(angle - yaw) + spread / (len * (t1 - t0))) /
                       (1.f - 0.28f * slope);
            normalizeOrUp(nx, ny, nz);
            for (int sign : {-1, 1}) {
                pushVec3(part.position, cx - sign * dz * w, cy, cz + sign * dx * w);
                pushVec3(part.normal, nx, ny, nz);
                pushVec3(part.color, p.tipColor[0] * brightness, p.tipColor[1] * brightness,
                         p.tipColor[2] * brightness);
                part.uv.push_back(sign > 0 ? 1.f : 0.f);
                part.uv.push_back(1.f - q);
            }
            if (j) {
                part.indices.insert(part.indices.end(),
                    {index - 2, index - 1, index + 1, index - 2, index + 1, index});
            }
        }
    };
    for (int i = 0; i < 2; ++i) {
        ribbon(0, 1, phase + i * kPi * 0.5f, width * (low ? 0.62f : 0.36f),
               0, low ? 4 : 8, 1.f);
    }
    const int sprays = low ? 4 : 14;
    for (int j = 0; j < sprays; ++j) {
        const float t = j * 0.81f / sprays;
        const float fan = width * shape.spread * (1.f - t) *
                          (0.82f + 0.35f * unitFloat(p.seed, id, 30 + j));
        ribbon(t, t + 0.32f * (1.f - 0.59f * t), phase + j * 2.4f,
               width * (low ? 0.37f : 0.23f), fan, low ? 2 : 3,
               0.79f + 0.38f * unitFloat(p.seed, id, 50 + j));
    }
}

} // namespace

GrassTuftParams grassTuftFlatLawnPreset(uint64_t seed) {
    GrassTuftParams p;
    p.seed = seed;
    p.bladeCount = 28;
    p.clumpRadius = 0.06f;
    p.bladeHeight = 0.09f;
    p.heightVariation = 0.22f;
    p.bladeWidth = 0.011f;
    p.widthVariation = 0.18f;
    p.bend = 0.22f;
    p.bendVariation = 0.25f;
    p.tilt = 0.26f;
    p.tiltSpread = 0.18f;
    p.taper = 0.80f;
    p.rootColor = {0.060f, 0.130f, 0.030f};
    p.tipColor = {0.195f, 0.360f, 0.080f};
    p.detail = GrassTuftDetail::Low;
    return p;
}

GrassTuftParams grassTuftShortMeadowPreset(uint64_t seed) {
    GrassTuftParams p;
    p.seed = seed;
    p.bladeCount = 40;
    p.clumpRadius = 0.09f;
    p.bladeHeight = 0.26f;
    p.heightVariation = 0.28f;
    p.bladeWidth = 0.013f;
    p.widthVariation = 0.22f;
    p.bend = 0.42f;
    p.bendVariation = 0.35f;
    p.tilt = 0.24f;
    p.tiltSpread = 0.20f;
    p.taper = 0.90f;
    p.rootColor = {0.055f, 0.110f, 0.030f};
    p.tipColor = {0.250f, 0.395f, 0.105f};
    p.detail = GrassTuftDetail::High;
    return p;
}

GrassTuftParams grassTuftSparseTallPreset(uint64_t seed) {
    GrassTuftParams p;
    p.seed = seed;
    p.bladeCount = 18;
    p.clumpRadius = 0.12f;
    p.bladeHeight = 0.68f;
    p.heightVariation = 0.32f;
    p.bladeWidth = 0.018f;
    p.widthVariation = 0.25f;
    p.bend = 0.68f;
    p.bendVariation = 0.32f;
    p.tilt = 0.20f;
    p.tiltSpread = 0.22f;
    p.taper = 0.96f;
    p.rootColor = {0.065f, 0.105f, 0.030f};
    p.tipColor = {0.310f, 0.380f, 0.120f};
    p.detail = GrassTuftDetail::High;
    return p;
}

std::string validateGrassTuftParams(const GrassTuftParams& params) {
    if (params.bladeCount < GrassTuftLimits::kMinBlades ||
        params.bladeCount > GrassTuftLimits::kMaxBlades) {
        return "bladeCount: value out of range";
    }
    std::string err;
    if (!(err = checkRange(
              "clumpRadius",
              params.clumpRadius,
              GrassTuftLimits::kMinClumpRadius,
              GrassTuftLimits::kMaxClumpRadius)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "bladeHeight",
              params.bladeHeight,
              GrassTuftLimits::kMinHeight,
              GrassTuftLimits::kMaxHeight)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "heightVariation",
              params.heightVariation,
              0.0f,
              GrassTuftLimits::kMaxHeightVariation)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "bladeWidth",
              params.bladeWidth,
              GrassTuftLimits::kMinWidth,
              GrassTuftLimits::kMaxWidth)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "widthVariation",
              params.widthVariation,
              0.0f,
              GrassTuftLimits::kMaxWidthVariation)).empty()) {
        return err;
    }
    if (!(err = checkRange("bend", params.bend, 0.0f, GrassTuftLimits::kMaxBend)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "bendVariation",
              params.bendVariation,
              0.0f,
              GrassTuftLimits::kMaxBendVariation)).empty()) {
        return err;
    }
    if (!(err = checkRange("tilt", params.tilt, 0.0f, GrassTuftLimits::kMaxTilt)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "tiltSpread",
              params.tiltSpread,
              0.0f,
              GrassTuftLimits::kMaxTiltSpread)).empty()) {
        return err;
    }
    if (!(err = checkRange("taper", params.taper, 0.0f, 1.0f)).empty()) {
        return err;
    }
    if (!isFiniteColor(params.rootColor)) {
        return "rootColor: channels must be finite and >= 0";
    }
    if (!isFiniteColor(params.tipColor)) {
        return "tipColor: channels must be finite and >= 0";
    }
    if (params.detail != GrassTuftDetail::Low && params.detail != GrassTuftDetail::High) {
        return "detail: unsupported value";
    }
    return {};
}

static BuildResult generateTuft(const GrassTuftParams& params, const Plume* plume) {
    BuildResult result;
    result.generatorVersion = plume ? kPlumeVersion : kGrassTuftGeneratorVersion;

    const std::string error = validateGrassTuftParams(params);
    if (!error.empty()) {
        result.error = error;
        return result;
    }

    const uint32_t segments = params.detail == GrassTuftDetail::Low ? 2u : 5u;
    const size_t vertsPerBlade = static_cast<size_t>(segments) * 2u + 1u;
    const size_t trisPerBlade = static_cast<size_t>(segments) * 2u - 1u;

    Part part;
    part.slot = Slot::Leaf;
    part.position.reserve(static_cast<size_t>(params.bladeCount) * vertsPerBlade * 3u);
    part.normal.reserve(static_cast<size_t>(params.bladeCount) * vertsPerBlade * 3u);
    part.color.reserve(static_cast<size_t>(params.bladeCount) * vertsPerBlade * 3u);
    part.uv.reserve(static_cast<size_t>(params.bladeCount) * vertsPerBlade * 2u);
    part.indices.reserve(static_cast<size_t>(params.bladeCount) * trisPerBlade * 3u);

    auto stalk = params;
    stalk.tilt *= 0.62f;
    stalk.tiltSpread *= 0.65f;
    stalk.bend *= 0.46f;
    stalk.heightVariation *= 0.58f;
    stalk.bladeHeight *= 1.11f;
    const uint32_t heads = plume ? (std::min)(plume->stems, (params.bladeCount + 3) / 4) : 0;
    for (uint32_t i = 0; i < params.bladeCount; ++i) {
        if (i < heads) {
            emitBlade(stalk, i, segments, part);
            emitPlume(part, params, *plume, i);
        } else {
            emitBlade(params, i, segments, part);
        }
    }

    result.leaves = params.bladeCount + heads;
    result.parts.push_back(std::move(part));
    return result;
}

BuildResult buildGrassTuft(const GrassTuftParams& p) {
    return generateTuft(p, nullptr);
}

BuildResult buildFountainGrass(const GrassTuftParams& p) {
    constexpr Plume shape{23, 0.25f, 0.024f, 0.79f, 0.78f};
    return generateTuft(p, &shape);
}

BuildResult buildSilverGrass(const GrassTuftParams& p) {
    constexpr Plume shape{16, 0.29f, 0.021f, 0.55f, 2.3f};
    return generateTuft(p, &shape);
}

BuildResult buildMuhly(const GrassTuftParams& p) {
    constexpr Plume shape{40, 0.32f, 0.009f, 0.45f, 5.6f};
    return generateTuft(p, &shape);
}

BuildResult buildReed(const GrassTuftParams& p) {
    constexpr Plume shape{12, 0.19f, 0.022f, 0.63f, 1.56f};
    return generateTuft(p, &shape);
}

BuildResult buildPampas(const GrassTuftParams& p) {
    constexpr Plume shape{14, 0.36f, 0.038f, 0.37f, 1.33f};
    return generateTuft(p, &shape);
}

} // namespace Vegetation
