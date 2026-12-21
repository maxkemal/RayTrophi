#include "Vegetation/FernGenerator.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace Vegetation {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

Vec3f add(const Vec3f& a, const Vec3f& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3f sub(const Vec3f& a, const Vec3f& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3f mul(const Vec3f& a, float s) {
    return {a.x * s, a.y * s, a.z * s};
}

Vec3f cross(const Vec3f& a, const Vec3f& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

Vec3f normalizeOr(const Vec3f& v, const Vec3f& fallback) {
    const float lenSq = v.x * v.x + v.y * v.y + v.z * v.z;
    if (lenSq > 1.0e-12f) {
        const float inv = 1.0f / std::sqrt(lenSq);
        return {v.x * inv, v.y * inv, v.z * inv};
    }
    return fallback;
}

uint64_t splitMix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

float unitFloat(uint64_t seed, uint32_t a, uint32_t b, uint32_t channel) {
    const uint64_t h = splitMix64(
        seed ^ (static_cast<uint64_t>(a) * 0x9e3779b185ebca87ULL) ^
        (static_cast<uint64_t>(b) * 0xc2b2ae3d27d4eb4fULL) ^
        (static_cast<uint64_t>(channel) * 0x165667b19e3779f9ULL));
    return static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
}

float signedFloat(uint64_t seed, uint32_t a, uint32_t b, uint32_t channel) {
    return unitFloat(seed, a, b, channel) * 2.0f - 1.0f;
}

bool isFiniteColor(const std::array<float, 3>& c) {
    for (float v : c) {
        if (!std::isfinite(v) || v < 0.0f) {
            return false;
        }
    }
    return true;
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

void pushVec3(std::vector<float>& out, const Vec3f& v) {
    out.push_back(v.x);
    out.push_back(v.y);
    out.push_back(v.z);
}

void makeBasis(const Vec3f& tangent, Vec3f& side, Vec3f& up) {
    const Vec3f ref = std::fabs(tangent.y) > 0.92f ? Vec3f{1.0f, 0.0f, 0.0f} : Vec3f{0.0f, 1.0f, 0.0f};
    side = normalizeOr(cross(tangent, ref), {1.0f, 0.0f, 0.0f});
    up = normalizeOr(cross(side, tangent), {0.0f, 1.0f, 0.0f});
}

void emitLeaflet(const Vec3f& root,
                 const Vec3f& dir,
                 const Vec3f& side,
                 const Vec3f& normal,
                 float length,
                 float width,
                 const std::array<float, 3>& baseColor,
                 const std::array<float, 3>& tipColor,
                 float tAlong,
                 float tint,
                 Part& leaf) {
    const float halfW = 0.5f * width;
    const Vec3f p0 = sub(root, mul(side, halfW * 0.55f));
    const Vec3f p1 = add(root, mul(side, halfW * 0.55f));
    const Vec3f mid = add(root, mul(dir, length * 0.52f));
    const Vec3f p2 = sub(mid, mul(side, halfW));
    const Vec3f p3 = add(mid, mul(side, halfW));
    const Vec3f tip = add(root, mul(dir, length));

    const float shade = (0.58f + 0.42f * tAlong) * tint;
    const Vec3f cBase{
        (baseColor[0] + (tipColor[0] - baseColor[0]) * (tAlong * 0.65f)) * shade,
        (baseColor[1] + (tipColor[1] - baseColor[1]) * (tAlong * 0.65f)) * shade,
        (baseColor[2] + (tipColor[2] - baseColor[2]) * (tAlong * 0.65f)) * shade,
    };
    const Vec3f cTip{
        (baseColor[0] + (tipColor[0] - baseColor[0]) * std::min(1.0f, tAlong * 0.65f + 0.35f)) * shade * 1.06f,
        (baseColor[1] + (tipColor[1] - baseColor[1]) * std::min(1.0f, tAlong * 0.65f + 0.35f)) * shade * 1.06f,
        (baseColor[2] + (tipColor[2] - baseColor[2]) * std::min(1.0f, tAlong * 0.65f + 0.35f)) * shade * 1.06f,
    };

    const uint32_t v0 = static_cast<uint32_t>(leaf.position.size() / 3u);
    pushVec3(leaf.position, p0); pushVec3(leaf.normal, normal); pushVec3(leaf.color, cBase);
    leaf.uv.push_back(0.2f); leaf.uv.push_back(1.0f);
    pushVec3(leaf.position, p1); pushVec3(leaf.normal, normal); pushVec3(leaf.color, cBase);
    leaf.uv.push_back(0.8f); leaf.uv.push_back(1.0f);
    pushVec3(leaf.position, p2); pushVec3(leaf.normal, normal); pushVec3(leaf.color, cBase);
    leaf.uv.push_back(0.0f); leaf.uv.push_back(0.5f);
    pushVec3(leaf.position, p3); pushVec3(leaf.normal, normal); pushVec3(leaf.color, cBase);
    leaf.uv.push_back(1.0f); leaf.uv.push_back(0.5f);
    pushVec3(leaf.position, tip); pushVec3(leaf.normal, normal); pushVec3(leaf.color, cTip);
    leaf.uv.push_back(0.5f); leaf.uv.push_back(0.0f);

    leaf.indices.push_back(v0 + 0u); leaf.indices.push_back(v0 + 1u); leaf.indices.push_back(v0 + 3u);
    leaf.indices.push_back(v0 + 0u); leaf.indices.push_back(v0 + 3u); leaf.indices.push_back(v0 + 2u);
    leaf.indices.push_back(v0 + 2u); leaf.indices.push_back(v0 + 3u); leaf.indices.push_back(v0 + 4u);
}

} // namespace

FernParams fernSwordPreset(uint64_t seed) {
    FernParams p;
    p.seed = seed;
    p.frondCount = 13;
    p.pinnaePairs = 18;
    p.clumpRadius = 0.045f;
    p.frondLength = 0.78f;
    p.lengthVariation = 0.20f;
    p.frondWidth = 0.16f;
    p.pitch = 0.82f;
    p.arch = 0.72f;
    p.stemRadius = 0.0045f;
    p.leafletTilt = 0.20f;
    p.stemColor = {0.055f, 0.140f, 0.028f};
    p.baseColor = {0.038f, 0.130f, 0.024f};
    p.tipColor = {0.145f, 0.300f, 0.055f};
    p.detail = FernDetail::High;
    return p;
}

FernParams fernLadyPreset(uint64_t seed) {
    FernParams p;
    p.seed = seed;
    p.frondCount = 10;
    p.pinnaePairs = 14;
    p.clumpRadius = 0.05f;
    p.frondLength = 0.92f;
    p.lengthVariation = 0.24f;
    p.frondWidth = 0.28f;
    p.pitch = 0.74f;
    p.arch = 0.98f;
    p.stemRadius = 0.0048f;
    p.leafletTilt = 0.26f;
    p.stemColor = {0.068f, 0.165f, 0.035f};
    p.baseColor = {0.058f, 0.168f, 0.035f};
    p.tipColor = {0.220f, 0.385f, 0.082f};
    p.detail = FernDetail::High;
    return p;
}

FernParams fernMaidenhairPreset(uint64_t seed) {
    FernParams p;
    p.seed = seed;
    p.frondCount = 15;
    p.pinnaePairs = 10;
    p.clumpRadius = 0.06f;
    p.frondLength = 0.44f;
    p.lengthVariation = 0.28f;
    p.frondWidth = 0.22f;
    p.pitch = 0.68f;
    p.arch = 1.05f;
    p.stemRadius = 0.0022f;
    p.leafletTilt = 0.14f;
    p.stemColor = {0.030f, 0.024f, 0.022f};
    p.baseColor = {0.062f, 0.175f, 0.044f};
    p.tipColor = {0.230f, 0.395f, 0.105f};
    p.detail = FernDetail::High;
    return p;
}

std::string validateFernParams(const FernParams& params) {
    if (params.frondCount < FernLimits::kMinFronds || params.frondCount > FernLimits::kMaxFronds) {
        return "frondCount: value out of range";
    }
    if (params.pinnaePairs < FernLimits::kMinPinnaePairs ||
        params.pinnaePairs > FernLimits::kMaxPinnaePairs) {
        return "pinnaePairs: value out of range";
    }
    std::string err;
    if (!(err = checkRange("clumpRadius", params.clumpRadius, 0.0f, FernLimits::kMaxClumpRadius)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "frondLength", params.frondLength, FernLimits::kMinFrondLength, FernLimits::kMaxFrondLength)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "lengthVariation", params.lengthVariation, 0.0f, FernLimits::kMaxLengthVariation)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "frondWidth", params.frondWidth, FernLimits::kMinFrondWidth, FernLimits::kMaxFrondWidth)).empty()) {
        return err;
    }
    if (!(err = checkRange("pitch", params.pitch, FernLimits::kMinPitch, FernLimits::kMaxPitch)).empty()) {
        return err;
    }
    if (!(err = checkRange("arch", params.arch, 0.0f, FernLimits::kMaxArch)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "stemRadius", params.stemRadius, FernLimits::kMinStemRadius, FernLimits::kMaxStemRadius)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "leafletTilt", params.leafletTilt, FernLimits::kMinLeafletTilt, FernLimits::kMaxLeafletTilt)).empty()) {
        return err;
    }
    if (!isFiniteColor(params.stemColor)) return "stemColor: channels must be finite and >= 0";
    if (!isFiniteColor(params.baseColor)) return "baseColor: channels must be finite and >= 0";
    if (!isFiniteColor(params.tipColor)) return "tipColor: channels must be finite and >= 0";
    if (params.detail != FernDetail::Low && params.detail != FernDetail::High) {
        return "detail: unsupported value";
    }
    return {};
}

BuildResult buildFern(const FernParams& params) {
    BuildResult result;
    result.generatorVersion = kFernGeneratorVersion;

    const std::string error = validateFernParams(params);
    if (!error.empty()) {
        result.error = error;
        return result;
    }

    const uint32_t stemSegs = params.detail == FernDetail::Low ? 4u : 7u;
    const uint32_t stemSides = params.detail == FernDetail::Low ? 3u : 4u;
    const uint32_t pairs =
        params.detail == FernDetail::Low ? std::max(2u, params.pinnaePairs / 2u) : params.pinnaePairs;

    Part bark;
    bark.slot = Slot::Bark;
    Part leaf;
    leaf.slot = Slot::Leaf;
    uint32_t leafCounter = 0u;
    std::vector<Vec3f> spine;

    for (uint32_t f = 0; f < params.frondCount; ++f) {
        const float radial = std::sqrt(unitFloat(params.seed, f, 0u, 0u)) * params.clumpRadius;
        const float yaw =
            (static_cast<float>(f) / static_cast<float>(params.frondCount)) * kTwoPi +
            signedFloat(params.seed, f, 0u, 1u) * 0.30f;
        const float dirX = std::cos(yaw);
        const float dirZ = std::sin(yaw);
        const Vec3f outward{dirX, 0.0f, dirZ};
        const Vec3f flank{-dirZ, 0.0f, dirX};

        const float length =
            params.frondLength * (1.0f + signedFloat(params.seed, f, 0u, 2u) * params.lengthVariation);
        const float pitch = std::clamp(
            params.pitch + signedFloat(params.seed, f, 0u, 3u) * 0.16f,
            FernLimits::kMinPitch, FernLimits::kMaxPitch);
        const float arch = std::max(0.0f, params.arch * (0.82f + 0.36f * unitFloat(params.seed, f, 0u, 4u)));
        const float tint = 0.88f + 0.24f * unitFloat(params.seed, f, 0u, 5u);

        spine.clear();
        spine.reserve(stemSegs + 1u);
        float px = dirX * radial;
        float py = 0.0f;
        float pz = dirZ * radial;
        spine.push_back({px, py, pz});
        const float stepLen = length / static_cast<float>(stemSegs);
        for (uint32_t row = 1; row <= stemSegs; ++row) {
            const float t = static_cast<float>(row) / static_cast<float>(stemSegs);
            const float angle = pitch - arch * t * t * 0.95f;
            px += dirX * std::cos(angle) * stepLen;
            py = std::max(0.0f, py + std::sin(angle) * stepLen);
            pz += dirZ * std::cos(angle) * stepLen;
            spine.push_back({px, py, pz});
        }

        const uint32_t baseVertex = static_cast<uint32_t>(bark.position.size() / 3u);
        const uint32_t stride = stemSides + 1u;
        for (uint32_t row = 0; row <= stemSegs; ++row) {
            const float t = static_cast<float>(row) / static_cast<float>(stemSegs);
            const Vec3f prev = row > 0u ? spine[row - 1u] : spine[row];
            const Vec3f next = row < stemSegs ? spine[row + 1u] : spine[row];
            const Vec3f tangent = normalizeOr(sub(next, prev), {0.0f, 1.0f, 0.0f});
            Vec3f side{}, up{};
            makeBasis(tangent, side, up);
            const float r = params.stemRadius * (1.0f - 0.72f * t);
            const float shade = 0.65f + 0.35f * t;

            for (uint32_t col = 0; col <= stemSides; ++col) {
                const float u = static_cast<float>(col) / static_cast<float>(stemSides);
                const float ca = std::cos(u * kTwoPi);
                const float sa = std::sin(u * kTwoPi);
                const Vec3f normal = add(mul(side, ca), mul(up, sa));
                pushVec3(bark.position, add(spine[row], mul(normal, r)));
                pushVec3(bark.normal, normal);
                pushVec3(bark.color, {
                    params.stemColor[0] * shade,
                    params.stemColor[1] * shade,
                    params.stemColor[2] * shade,
                });
                bark.uv.push_back(u);
                bark.uv.push_back(1.0f - t);
            }
        }
        for (uint32_t row = 0; row < stemSegs; ++row) {
            for (uint32_t col = 0; col < stemSides; ++col) {
                const uint32_t a = baseVertex + row * stride + col;
                const uint32_t b = a + 1u;
                const uint32_t c = a + stride;
                const uint32_t d = c + 1u;
                bark.indices.push_back(a); bark.indices.push_back(b); bark.indices.push_back(d);
                bark.indices.push_back(a); bark.indices.push_back(d); bark.indices.push_back(c);
            }
        }

        // Paired pinnae along the upper 82% of the frond.
        for (uint32_t p = 0; p < pairs; ++p) {
            const float t = 0.16f + 0.82f * (static_cast<float>(p) + 0.5f) / static_cast<float>(pairs);
            const float fIdx = t * static_cast<float>(stemSegs);
            const uint32_t k = std::min(stemSegs - 1u, static_cast<uint32_t>(std::floor(fIdx)));
            const float frac = fIdx - static_cast<float>(k);
            const Vec3f center = add(spine[k], mul(sub(spine[k + 1u], spine[k]), frac));
            const Vec3f tangent = normalizeOr(sub(spine[k + 1u], spine[k]), outward);
            const Vec3f frondUp = normalizeOr(cross(flank, tangent), {0.0f, 1.0f, 0.0f});

            const float envelope = std::sin(std::pow(t, 0.72f) * kPi);
            const float pinnaLen = std::max(0.012f, params.frondWidth * 0.5f * envelope);
            const float pinnaW = std::max(0.008f, (length / static_cast<float>(pairs)) * 0.92f);

            for (int sideSign : {-1, 1}) {
                const Vec3f pinnaDir = normalizeOr(
                    add(add(mul(flank, static_cast<float>(sideSign)), mul(tangent, 0.28f)),
                        mul(frondUp, params.leafletTilt)),
                    flank);
                const Vec3f pinnaSide = normalizeOr(cross(pinnaDir, frondUp), tangent);
                const Vec3f pinnaNorm = normalizeOr(cross(pinnaSide, pinnaDir), frondUp);
                emitLeaflet(center, pinnaDir, pinnaSide, pinnaNorm, pinnaLen, pinnaW,
                            params.baseColor, params.tipColor, t, tint, leaf);
                ++leafCounter;
            }
        }
    }

    result.leaves = leafCounter;
    result.parts.push_back(std::move(bark));
    result.parts.push_back(std::move(leaf));
    return result;
}

} // namespace Vegetation
