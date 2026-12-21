#include "Vegetation/ShrubGenerator.h"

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

void emitTube(const Vec3f& start,
              const Vec3f& dir,
              float length,
              float r0,
              float r1,
              float droop,
              uint32_t segments,
              uint32_t sides,
              const std::array<float, 3>& barkColor,
              Part& bark,
              std::vector<Vec3f>& spineOut) {
    spineOut.clear();
    spineOut.reserve(segments + 1u);
    const uint32_t baseVertex = static_cast<uint32_t>(bark.position.size() / 3u);
    const uint32_t stride = sides + 1u;

    for (uint32_t row = 0; row <= segments; ++row) {
        const float t = static_cast<float>(row) / static_cast<float>(segments);
        Vec3f center = add(start, mul(dir, length * t));
        center.y = std::max(0.0f, center.y - droop * length * t * t * 0.45f);
        spineOut.push_back(center);
    }

    for (uint32_t row = 0; row <= segments; ++row) {
        const float t = static_cast<float>(row) / static_cast<float>(segments);
        const Vec3f prev = row > 0u ? spineOut[row - 1u] : spineOut[row];
        const Vec3f next = row < segments ? spineOut[row + 1u] : spineOut[row];
        const Vec3f tangent = normalizeOr(sub(next, prev), {0.0f, 1.0f, 0.0f});
        Vec3f side{}, up{};
        makeBasis(tangent, side, up);

        const float radius = r0 + (r1 - r0) * t;
        const float shade = 0.65f + 0.35f * t;

        for (uint32_t col = 0; col <= sides; ++col) {
            const float u = static_cast<float>(col) / static_cast<float>(sides);
            const float angle = u * kTwoPi;
            const float ca = std::cos(angle);
            const float sa = std::sin(angle);
            const Vec3f normal = add(mul(side, ca), mul(up, sa));
            const Vec3f pos = add(spineOut[row], mul(normal, radius));

            pushVec3(bark.position, pos);
            pushVec3(bark.normal, normal);
            pushVec3(bark.color, {
                barkColor[0] * shade,
                barkColor[1] * shade,
                barkColor[2] * shade,
            });
            bark.uv.push_back(u);
            bark.uv.push_back(1.0f - t);
        }
    }

    for (uint32_t row = 0; row < segments; ++row) {
        for (uint32_t col = 0; col < sides; ++col) {
            const uint32_t a = baseVertex + row * stride + col;
            const uint32_t b = a + 1u;
            const uint32_t c = a + stride;
            const uint32_t d = c + 1u;
            bark.indices.push_back(a);
            bark.indices.push_back(b);
            bark.indices.push_back(d);
            bark.indices.push_back(a);
            bark.indices.push_back(d);
            bark.indices.push_back(c);
        }
    }
}

void emitLeafCard(const ShrubParams& params,
                  const Vec3f& base,
                  const Vec3f& forward,
                  const Vec3f& side,
                  float size,
                  float heightRatio,
                  float tintShift,
                  Part& leaf) {
    const float halfW = 0.5f * size * params.leafAspect;
    const Vec3f normal = normalizeOr(cross(side, forward), {0.0f, 1.0f, 0.0f});
    const float shade = (0.58f + 0.42f * std::clamp(heightRatio, 0.0f, 1.0f)) * tintShift;
    const float cr = (params.leafColor[0] + (params.tipColor[0] - params.leafColor[0]) * heightRatio) * shade;
    const float cg = (params.leafColor[1] + (params.tipColor[1] - params.leafColor[1]) * heightRatio) * shade;
    const float cb = (params.leafColor[2] + (params.tipColor[2] - params.leafColor[2]) * heightRatio) * shade;

    const Vec3f p0 = sub(base, mul(side, halfW));
    const Vec3f p1 = add(base, mul(side, halfW));
    const Vec3f tipCenter = add(base, mul(forward, size));
    const Vec3f p2 = add(tipCenter, mul(side, halfW));
    const Vec3f p3 = sub(tipCenter, mul(side, halfW));

    const uint32_t v0 = static_cast<uint32_t>(leaf.position.size() / 3u);
    pushVec3(leaf.position, p0);
    pushVec3(leaf.position, p1);
    pushVec3(leaf.position, p2);
    pushVec3(leaf.position, p3);
    for (int i = 0; i < 4; ++i) {
        pushVec3(leaf.normal, normal);
        pushVec3(leaf.color, {cr, cg, cb});
    }
    // Upstream / glTF UV direction: v grows downward (1 at root -> 0 at tip).
    leaf.uv.push_back(0.0f); leaf.uv.push_back(1.0f);
    leaf.uv.push_back(1.0f); leaf.uv.push_back(1.0f);
    leaf.uv.push_back(1.0f); leaf.uv.push_back(0.0f);
    leaf.uv.push_back(0.0f); leaf.uv.push_back(0.0f);

    leaf.indices.push_back(v0 + 0u);
    leaf.indices.push_back(v0 + 1u);
    leaf.indices.push_back(v0 + 2u);
    leaf.indices.push_back(v0 + 0u);
    leaf.indices.push_back(v0 + 2u);
    leaf.indices.push_back(v0 + 3u);
}

void scatterLeavesAlongSpine(const ShrubParams& params,
                             uint32_t stemIdx,
                             uint32_t branchIdx,
                             const std::vector<Vec3f>& spine,
                             uint32_t cardCount,
                             Part& leaf,
                             uint32_t& leafCounter) {
    if (spine.size() < 2u || cardCount == 0u) {
        return;
    }
    const uint32_t lastSeg = static_cast<uint32_t>(spine.size() - 1u);
    for (uint32_t i = 0; i < cardCount; ++i) {
        const uint32_t key = branchIdx * 1024u + i;
        const float t = 0.25f + 0.75f * (static_cast<float>(i) + unitFloat(params.seed, stemIdx, key, 10u)) /
                                    static_cast<float>(cardCount);
        const float s = std::clamp(t, 0.0f, 1.0f) * static_cast<float>(lastSeg);
        const uint32_t k = std::min(lastSeg - 1u, static_cast<uint32_t>(std::floor(s)));
        const float frac = s - static_cast<float>(k);
        const Vec3f pos = add(spine[k], mul(sub(spine[k + 1u], spine[k]), frac));

        const float yaw = unitFloat(params.seed, stemIdx, key, 11u) * kTwoPi;
        const float pitch = 0.15f + 0.95f * unitFloat(params.seed, stemIdx, key, 12u) - params.droop * 0.25f;
        const Vec3f fwd = normalizeOr(
            {std::cos(yaw) * std::cos(pitch), std::sin(pitch), std::sin(yaw) * std::cos(pitch)},
            {0.0f, 1.0f, 0.0f});
        const float roll = signedFloat(params.seed, stemIdx, key, 13u) * 0.6f;
        Vec3f side{}, up{};
        makeBasis(fwd, side, up);
        const Vec3f rolledSide = normalizeOr(add(mul(side, std::cos(roll)), mul(up, std::sin(roll))), side);

        const float size = params.leafSize * (0.78f + 0.44f * unitFloat(params.seed, stemIdx, key, 14u));
        const float tint = 0.86f + 0.28f * unitFloat(params.seed, stemIdx, key, 15u);
        const float heightRatio = std::clamp(pos.y / std::max(0.05f, params.height), 0.0f, 1.0f);
        emitLeafCard(params, pos, fwd, rolledSide, size, heightRatio, tint, leaf);
        ++leafCounter;
    }
}

} // namespace

ShrubParams shrubCompactBoxwoodPreset(uint64_t seed) {
    ShrubParams p;
    p.seed = seed;
    p.stemCount = 12;
    p.branchesPerStem = 3;
    p.height = 0.95f;
    p.spread = 0.65f;
    p.baseRadius = 0.05f;
    p.stemRadius = 0.018f;
    p.droop = 0.15f;
    p.irregularity = 0.28f;
    p.leafDensity = 1.6f;
    p.leafSize = 0.085f;
    p.leafAspect = 0.72f;
    p.barkColor = {0.135f, 0.100f, 0.068f};
    p.leafColor = {0.048f, 0.145f, 0.038f};
    p.tipColor = {0.145f, 0.285f, 0.068f};
    p.detail = ShrubDetail::High;
    return p;
}

ShrubParams shrubSpreadingJuniperPreset(uint64_t seed) {
    ShrubParams p;
    p.seed = seed;
    p.stemCount = 10;
    p.branchesPerStem = 4;
    p.height = 0.45f;
    p.spread = 1.15f;
    p.baseRadius = 0.06f;
    p.stemRadius = 0.020f;
    p.droop = 0.48f;
    p.irregularity = 0.42f;
    p.leafDensity = 1.35f;
    p.leafSize = 0.095f;
    p.leafAspect = 0.55f;
    p.barkColor = {0.145f, 0.092f, 0.058f};
    p.leafColor = {0.052f, 0.130f, 0.062f};
    p.tipColor = {0.155f, 0.255f, 0.110f};
    p.detail = ShrubDetail::High;
    return p;
}

ShrubParams shrubWildRosePreset(uint64_t seed) {
    ShrubParams p;
    p.seed = seed;
    p.stemCount = 8;
    p.branchesPerStem = 3;
    p.height = 1.45f;
    p.spread = 1.05f;
    p.baseRadius = 0.07f;
    p.stemRadius = 0.016f;
    p.droop = 0.55f;
    p.irregularity = 0.55f;
    p.leafDensity = 1.0f;
    p.leafSize = 0.105f;
    p.leafAspect = 0.68f;
    p.barkColor = {0.150f, 0.098f, 0.055f};
    p.leafColor = {0.078f, 0.175f, 0.044f};
    p.tipColor = {0.235f, 0.365f, 0.092f};
    p.detail = ShrubDetail::High;
    return p;
}

ShrubParams shrubTallPrivetPreset(uint64_t seed) {
    ShrubParams p;
    p.seed = seed;
    p.stemCount = 14;
    p.branchesPerStem = 4;
    p.height = 2.15f;
    p.spread = 0.78f;
    p.baseRadius = 0.08f;
    p.stemRadius = 0.028f;
    p.droop = 0.18f;
    p.irregularity = 0.32f;
    p.leafDensity = 1.3f;
    p.leafSize = 0.10f;
    p.leafAspect = 0.60f;
    p.barkColor = {0.125f, 0.092f, 0.062f};
    p.leafColor = {0.062f, 0.155f, 0.040f};
    p.tipColor = {0.195f, 0.320f, 0.078f};
    p.detail = ShrubDetail::High;
    return p;
}

std::string validateShrubParams(const ShrubParams& params) {
    if (params.stemCount < ShrubLimits::kMinStems || params.stemCount > ShrubLimits::kMaxStems) {
        return "stemCount: value out of range";
    }
    if (params.branchesPerStem > ShrubLimits::kMaxBranchesPerStem) {
        return "branchesPerStem: value out of range";
    }
    std::string err;
    if (!(err = checkRange("height", params.height, ShrubLimits::kMinHeight, ShrubLimits::kMaxHeight)).empty()) {
        return err;
    }
    if (!(err = checkRange("spread", params.spread, ShrubLimits::kMinSpread, ShrubLimits::kMaxSpread)).empty()) {
        return err;
    }
    if (!(err = checkRange("baseRadius", params.baseRadius, 0.0f, ShrubLimits::kMaxBaseRadius)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "stemRadius", params.stemRadius, ShrubLimits::kMinStemRadius, ShrubLimits::kMaxStemRadius)).empty()) {
        return err;
    }
    if (!(err = checkRange("droop", params.droop, 0.0f, ShrubLimits::kMaxDroop)).empty()) {
        return err;
    }
    if (!(err = checkRange("irregularity", params.irregularity, 0.0f, 1.0f)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "leafDensity", params.leafDensity, ShrubLimits::kMinLeafDensity, ShrubLimits::kMaxLeafDensity)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "leafSize", params.leafSize, ShrubLimits::kMinLeafSize, ShrubLimits::kMaxLeafSize)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "leafAspect", params.leafAspect, ShrubLimits::kMinLeafAspect, ShrubLimits::kMaxLeafAspect)).empty()) {
        return err;
    }
    if (!isFiniteColor(params.barkColor)) {
        return "barkColor: channels must be finite and >= 0";
    }
    if (!isFiniteColor(params.leafColor)) {
        return "leafColor: channels must be finite and >= 0";
    }
    if (!isFiniteColor(params.tipColor)) {
        return "tipColor: channels must be finite and >= 0";
    }
    if (params.detail != ShrubDetail::Low && params.detail != ShrubDetail::High) {
        return "detail: unsupported value";
    }
    return {};
}

BuildResult buildShrub(const ShrubParams& params) {
    BuildResult result;
    result.generatorVersion = kShrubGeneratorVersion;

    const std::string error = validateShrubParams(params);
    if (!error.empty()) {
        result.error = error;
        return result;
    }

    const uint32_t stemSegs = params.detail == ShrubDetail::Low ? 2u : 4u;
    const uint32_t stemSides = params.detail == ShrubDetail::Low ? 4u : 6u;
    const uint32_t branchSegs = params.detail == ShrubDetail::Low ? 1u : 2u;
    const uint32_t branchSides = params.detail == ShrubDetail::Low ? 3u : 4u;
    const float detailLeafScale = params.detail == ShrubDetail::Low ? 0.55f : 1.0f;
    const uint32_t stemLeaves = std::max(
        1u, static_cast<uint32_t>(std::lround(7.0f * params.leafDensity * detailLeafScale)));
    const uint32_t branchLeaves = std::max(
        1u, static_cast<uint32_t>(std::lround(6.0f * params.leafDensity * detailLeafScale)));

    Part bark;
    bark.slot = Slot::Bark;
    Part leaf;
    leaf.slot = Slot::Leaf;
    std::vector<Vec3f> stemSpine;
    std::vector<Vec3f> branchSpine;
    uint32_t leafCounter = 0u;

    for (uint32_t s = 0; s < params.stemCount; ++s) {
        const float radial = std::sqrt(unitFloat(params.seed, s, 0u, 0u)) * params.baseRadius;
        const float baseAngle =
            (static_cast<float>(s) / static_cast<float>(params.stemCount)) * kTwoPi +
            signedFloat(params.seed, s, 0u, 1u) * params.irregularity * 0.45f;
        const Vec3f root{std::cos(baseAngle) * radial, 0.0f, std::sin(baseAngle) * radial};

        const float leanSpread =
            params.spread * (0.45f + 0.55f * unitFloat(params.seed, s, 0u, 2u));
        const float stemHeight =
            params.height * (0.72f + 0.28f * unitFloat(params.seed, s, 0u, 3u) *
                                         (0.6f + 0.4f * params.irregularity));
        const Vec3f dir = normalizeOr(
            {std::cos(baseAngle) * leanSpread, stemHeight, std::sin(baseAngle) * leanSpread},
            {0.0f, 1.0f, 0.0f});
        const float length = std::sqrt(leanSpread * leanSpread + stemHeight * stemHeight);

        emitTube(root, dir, length, params.stemRadius, params.stemRadius * 0.34f,
                 params.droop, stemSegs, stemSides, params.barkColor, bark, stemSpine);
        scatterLeavesAlongSpine(params, s, 0u, stemSpine, stemLeaves, leaf, leafCounter);

        for (uint32_t b = 0; b < params.branchesPerStem; ++b) {
            const float attach =
                0.30f + 0.58f * unitFloat(params.seed, s, b + 1u, 4u);
            const float fIdx = attach * static_cast<float>(stemSpine.size() - 1u);
            const uint32_t k = std::min(
                static_cast<uint32_t>(stemSpine.size() - 2u),
                static_cast<uint32_t>(std::floor(fIdx)));
            const float frac = fIdx - static_cast<float>(k);
            const Vec3f forkPos = add(stemSpine[k], mul(sub(stemSpine[k + 1u], stemSpine[k]), frac));

            const float branchYaw = baseAngle + signedFloat(params.seed, s, b + 1u, 5u) * 1.15f;
            const float branchPitch = 0.28f + 0.55f * unitFloat(params.seed, s, b + 1u, 6u);
            const Vec3f branchDir = normalizeOr(
                {std::cos(branchYaw) * std::cos(branchPitch),
                 std::sin(branchPitch),
                 std::sin(branchYaw) * std::cos(branchPitch)},
                dir);
            const float branchLen = length * (0.28f + 0.26f * unitFloat(params.seed, s, b + 1u, 7u));
            const float rBase = params.stemRadius * 0.48f;

            emitTube(forkPos, branchDir, branchLen, rBase, rBase * 0.30f,
                     params.droop * 0.65f, branchSegs, branchSides, params.barkColor,
                     bark, branchSpine);
            scatterLeavesAlongSpine(params, s, b + 1u, branchSpine, branchLeaves, leaf, leafCounter);
        }
    }

    result.leaves = leafCounter;
    result.parts.push_back(std::move(bark));
    result.parts.push_back(std::move(leaf));
    return result;
}

} // namespace Vegetation
