#include "Vegetation/FlowerGenerator.h"
#include "PlantBloom.h"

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

void emitStem(const Vec3f& root,
              const Vec3f& leanDir,
              float height,
              float leanAmount,
              float radius,
              uint32_t segments,
              uint32_t sides,
              const std::array<float, 3>& stemColor,
              Part& bark,
              Vec3f& tipOut,
              Vec3f& tipTangentOut) {
    std::vector<Vec3f> spine;
    spine.reserve(segments + 1u);
    for (uint32_t row = 0; row <= segments; ++row) {
        const float t = static_cast<float>(row) / static_cast<float>(segments);
        const float bend = leanAmount * height * t * t * 0.5f;
        spine.push_back({root.x + leanDir.x * bend, height * t, root.z + leanDir.z * bend});
    }

    const uint32_t baseVertex = static_cast<uint32_t>(bark.position.size() / 3u);
    const uint32_t stride = sides + 1u;

    for (uint32_t row = 0; row <= segments; ++row) {
        const float t = static_cast<float>(row) / static_cast<float>(segments);
        const Vec3f prev = row > 0u ? spine[row - 1u] : spine[row];
        const Vec3f next = row < segments ? spine[row + 1u] : spine[row];
        const Vec3f tangent = normalizeOr(sub(next, prev), {0.0f, 1.0f, 0.0f});
        Vec3f side{}, up{};
        makeBasis(tangent, side, up);

        const float r = radius * (1.0f - 0.35f * t);
        const float shade = 0.68f + 0.32f * t;

        for (uint32_t col = 0; col <= sides; ++col) {
            const float u = static_cast<float>(col) / static_cast<float>(sides);
            const float angle = u * kTwoPi;
            const Vec3f normal = add(mul(side, std::cos(angle)), mul(up, std::sin(angle)));
            const Vec3f pos = add(spine[row], mul(normal, r));

            pushVec3(bark.position, pos);
            pushVec3(bark.normal, normal);
            pushVec3(bark.color, {stemColor[0] * shade, stemColor[1] * shade, stemColor[2] * shade});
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

    tipOut = spine.back();
    tipTangentOut = normalizeOr(sub(spine.back(), spine[spine.size() - 2u]), {0.0f, 1.0f, 0.0f});
}

#include "PlantBloomGeometry.inl"

// Use the actual stem polyline for attachments at both detail levels.
uint32_t lavenderSpike(const FlowerParams& p, uint32_t stem, Vec3f root, Vec3f lean,
                       float height, float tilt, uint32_t segments, float phase, Part& leaf) {
    const bool low = p.detail == FlowerDetail::Low;
    const auto anchor = [&](float t) {
        const float a = std::floor(t * segments) / segments;
        const float b = a + 1.f / segments;
        const float bend = (a * a + (t - a) * (a + b)) * tilt * height * 0.5f;
        return add(add(root, mul(lean, bend)), {0, height * t, 0});
    };
    const int blades = low ? 6 : 11;
    for (int i = 0; i < blades; ++i) {
        const float t = (i + 0.5f) / blades;
        const float angle = phase + 2.4f * i;
        const auto dir = normalizeOr({std::cos(angle), 0.5f + t, std::sin(angle)}, {0, 1, 0});
        bloomLeaf(leaf, anchor(0.04f + 0.49f * t), dir, p.leafLength * (0.85f - 0.51f * t),
                  p.leafWidth * (low ? 1.1f : 0.73f), p.leafColor, 0.74f + 0.36f * t, false, low);
    }
    const int levels = low ? 4 : 6;
    const int ring = (std::max)(3, int(p.petalsPerHead) / (low ? 3 : 2));
    const float spike = std::clamp(p.headRadius * 4.2f / height, 0.12f, 0.38f);
    const float radius = (std::min)(height * 0.06f, p.headRadius * 0.48f);
    for (int i = 0; i < levels; ++i) {
        const float t = float(i) / (levels - 1);
        const auto base = anchor(1.f - spike * (1.f - t));
        for (int j = 0; j < ring; ++j) {
            const float angle = phase + 1.13f * i + kTwoPi * j / ring;
            const auto axis = normalizeOr({std::cos(angle), 0.65f + t + p.petalCup,
                                            std::sin(angle)}, {0, 1, 0});
            const float tint = 0.84f + 0.43f * unitFloat(p.seed, stem, i * ring + j, 19);
            const float width = (std::min)(p.petalWidth, radius) * (low ? 1.13f : 0.83f);
            floret(leaf, base, axis, radius * (1.38f - 0.45f * t), width * (1 - 0.3f * t),
                   p.petalColor, tint, low);
        }
    }
    const auto axis = normalizeOr(add(mul(lean, tilt), {0, 1, 0}), {0, 1, 0});
    floret(leaf, anchor(1.f), axis, radius, (std::min)(radius, p.centerRadius),
           p.centerColor, 1.1f, low);
    return blades + levels * ring + 1;
}

void emitPetal(const Vec3f& center,
               const Vec3f& radial,
               const Vec3f& tangent,
               const Vec3f& headUp,
               float length,
               float width,
               float cup,
               uint32_t segs,
               const std::array<float, 3>& color,
               float tint,
               Part& leaf) {
    const uint32_t v0 = static_cast<uint32_t>(leaf.position.size() / 3u);
    for (uint32_t row = 0; row < segs; ++row) {
        const float t = static_cast<float>(row) / static_cast<float>(segs);
        const float widthScale = std::sin(t * kPi * 0.85f + 0.15f);
        const float halfW = 0.5f * width * std::max(0.22f, widthScale);
        const float lift = cup * length * (t * t);
        const Vec3f mid = add(add(center, mul(radial, length * t)), mul(headUp, lift));
        const Vec3f normal = normalizeOr(sub(headUp, mul(radial, cup * t * 1.4f)), headUp);
        const float shade = (0.76f + 0.24f * t) * tint;
        const Vec3f c{color[0] * shade, color[1] * shade, color[2] * shade};

        pushVec3(leaf.position, sub(mid, mul(tangent, halfW)));
        pushVec3(leaf.normal, normal);
        pushVec3(leaf.color, c);
        leaf.uv.push_back(0.0f); leaf.uv.push_back(1.0f - t);

        pushVec3(leaf.position, add(mid, mul(tangent, halfW)));
        pushVec3(leaf.normal, normal);
        pushVec3(leaf.color, c);
        leaf.uv.push_back(1.0f); leaf.uv.push_back(1.0f - t);
    }

    const Vec3f tip = add(add(center, mul(radial, length)), mul(headUp, cup * length));
    const Vec3f tipNormal = normalizeOr(sub(headUp, mul(radial, cup * 1.4f)), headUp);
    pushVec3(leaf.position, tip);
    pushVec3(leaf.normal, tipNormal);
    pushVec3(leaf.color, {color[0] * tint, color[1] * tint, color[2] * tint});
    leaf.uv.push_back(0.5f); leaf.uv.push_back(0.0f);

    for (uint32_t row = 0; row + 1u < segs; ++row) {
        const uint32_t bl = v0 + row * 2u;
        const uint32_t br = bl + 1u;
        const uint32_t tl = bl + 2u;
        const uint32_t tr = bl + 3u;
        leaf.indices.push_back(bl);
        leaf.indices.push_back(br);
        leaf.indices.push_back(tr);
        leaf.indices.push_back(bl);
        leaf.indices.push_back(tr);
        leaf.indices.push_back(tl);
    }
    const uint32_t lastL = v0 + (segs - 1u) * 2u;
    leaf.indices.push_back(lastL);
    leaf.indices.push_back(lastL + 1u);
    leaf.indices.push_back(lastL + 2u);
}

// A poppy has broad, rippled petals that overlap. Daisy rays are narrower
// with rounded, slightly notched ends. Sample the same surface at both LODs.
void gardenPetal(Part& leaf, const FlowerParams& p, bool poppy, Vec3f base,
                 Vec3f radial, Vec3f tangent, Vec3f normal, float length, float width,
                 float tint, float phase) {
    const bool low = p.detail == FlowerDetail::Low;
    const uint32_t rows = low ? 3 : 6;
    const uint32_t cols = low ? 2 : poppy ? 6 : 4;
    const float span = poppy ? 0.65f * width + 0.87f * length * std::sin(kPi / p.petalsPerHead)
                             : 0.57f * width;
    for (uint32_t i = 0; i <= rows; ++i) {
        const float t = float(i) / rows;
        const float fullness = poppy ? 0.14f + 0.86f * std::sin(2.05f * t)
                                     : 0.36f + 0.64f * std::sin(2.37f * t);
        for (uint32_t j = 0; j <= cols; ++j) {
            const float u = 2.f * j / cols - 1.f;
            const float rim = poppy ? 0.04f * std::cos(9.f * u + phase)
                                    : -0.05f * std::cos(5.f * u);
            const float reach = length * t * (1.f + t * t * (rim - 0.14f * u * u));
            const float wave = poppy ? 0.066f * std::sin(8.f * u + phase) : 0.012f;
            const float lift = length * t * (p.petalCup * t + wave * t + 0.09f * u * u);
            auto pos = add(base, mul(radial, reach));
            pos = add(pos, mul(tangent, span * fullness * u));
            pos = add(pos, mul(normal, lift));
            auto n = sub(normal, mul(radial, 2.f * t * (p.petalCup + wave)));
            n = normalizeOr(sub(n, mul(tangent, u * 0.32f)), normal);
            const float shade = (poppy ? 0.21f + 0.81f * std::sqrt(t) : 0.8f + 0.2f * t) * tint;
            const auto d = bloomVertex(leaf, pos, n, p.petalColor, shade, 0.5f + 0.5f * u, 1 - t);
            if (i && j) {
                const auto a = d - cols - 2;
                leaf.indices.insert(leaf.indices.end(), {a, d - 1, d, a, d, a + 1});
            }
        }
    }
}

void emitCenterDisc(const Vec3f& center,
                    const Vec3f& side,
                    const Vec3f& up,
                    const Vec3f& headNormal,
                    float radius,
                    uint32_t slices,
                    const std::array<float, 3>& color,
                    Part& leaf) {
    const uint32_t cIdx = static_cast<uint32_t>(leaf.position.size() / 3u);
    const Vec3f apex = add(center, mul(headNormal, radius * 0.42f));
    pushVec3(leaf.position, apex);
    pushVec3(leaf.normal, headNormal);
    pushVec3(leaf.color, {color[0] * 1.05f, color[1] * 1.05f, color[2] * 1.05f});
    leaf.uv.push_back(0.5f); leaf.uv.push_back(0.5f);

    for (uint32_t i = 0; i < slices; ++i) {
        const float angle = (static_cast<float>(i) / static_cast<float>(slices)) * kTwoPi;
        const Vec3f dir = add(mul(side, std::cos(angle)), mul(up, std::sin(angle)));
        const Vec3f pos = add(center, mul(dir, radius));
        const Vec3f norm = normalizeOr(add(headNormal, mul(dir, 0.35f)), headNormal);
        pushVec3(leaf.position, pos);
        pushVec3(leaf.normal, norm);
        pushVec3(leaf.color, {color[0] * 0.85f, color[1] * 0.85f, color[2] * 0.85f});
        leaf.uv.push_back(0.5f + 0.5f * std::cos(angle));
        leaf.uv.push_back(0.5f + 0.5f * std::sin(angle));
    }
    for (uint32_t i = 0; i < slices; ++i) {
        const uint32_t next = (i + 1u) % slices;
        leaf.indices.push_back(cIdx);
        leaf.indices.push_back(cIdx + 1u + i);
        leaf.indices.push_back(cIdx + 1u + next);
    }
}

void emitBasalLeaf(const FlowerParams& params, uint32_t index, Part& leaf) {
    const float radial = std::sqrt(unitFloat(params.seed, index, 900u, 0u)) * params.clumpRadius * 0.85f;
    const float angle =
        (static_cast<float>(index) / static_cast<float>(std::max(1u, params.basalLeafCount))) * kTwoPi +
        signedFloat(params.seed, index, 900u, 1u) * 0.35f;
    const Vec3f root{std::cos(angle) * radial, 0.0f, std::sin(angle) * radial};
    const Vec3f dir{std::cos(angle), 0.0f, std::sin(angle)};
    const Vec3f side{-dir.z, 0.0f, dir.x};
    const float length = params.leafLength * (0.78f + 0.44f * unitFloat(params.seed, index, 900u, 2u));
    const float width = params.leafWidth * (0.80f + 0.40f * unitFloat(params.seed, index, 900u, 3u));
    const float arch = 0.35f + 0.35f * unitFloat(params.seed, index, 900u, 4u);
    const float tint = 0.88f + 0.24f * unitFloat(params.seed, index, 900u, 5u);
    const uint32_t segs = params.detail == FlowerDetail::Low ? 2u : 3u;

    const uint32_t v0 = static_cast<uint32_t>(leaf.position.size() / 3u);
    for (uint32_t row = 0; row < segs; ++row) {
        const float t = static_cast<float>(row) / static_cast<float>(segs);
        const float halfW = 0.5f * width * (1.0f - 0.55f * t * t);
        const float py = std::max(0.0f, length * (arch * t - 0.22f * t * t));
        const Vec3f mid = {root.x + dir.x * length * t, py, root.z + dir.z * length * t};
        const Vec3f normal = normalizeOr({-dir.x * 0.25f, 1.0f, -dir.z * 0.25f}, {0.0f, 1.0f, 0.0f});
        const float shade = (0.60f + 0.40f * t) * tint;
        const Vec3f c{params.leafColor[0] * shade, params.leafColor[1] * shade, params.leafColor[2] * shade};

        pushVec3(leaf.position, sub(mid, mul(side, halfW)));
        pushVec3(leaf.normal, normal);
        pushVec3(leaf.color, c);
        leaf.uv.push_back(0.0f); leaf.uv.push_back(1.0f - t);

        pushVec3(leaf.position, add(mid, mul(side, halfW)));
        pushVec3(leaf.normal, normal);
        pushVec3(leaf.color, c);
        leaf.uv.push_back(1.0f); leaf.uv.push_back(1.0f - t);
    }

    const float tipY = std::max(0.0f, length * (arch - 0.22f));
    pushVec3(leaf.position, {root.x + dir.x * length, tipY, root.z + dir.z * length});
    pushVec3(leaf.normal, normalizeOr({-dir.x * 0.2f, 1.0f, -dir.z * 0.2f}, {0.0f, 1.0f, 0.0f}));
    pushVec3(leaf.color, {params.leafColor[0] * tint, params.leafColor[1] * tint, params.leafColor[2] * tint});
    leaf.uv.push_back(0.5f); leaf.uv.push_back(0.0f);

    for (uint32_t row = 0; row + 1u < segs; ++row) {
        const uint32_t bl = v0 + row * 2u;
        const uint32_t br = bl + 1u;
        const uint32_t tl = bl + 2u;
        const uint32_t tr = bl + 3u;
        leaf.indices.push_back(bl);
        leaf.indices.push_back(br);
        leaf.indices.push_back(tr);
        leaf.indices.push_back(bl);
        leaf.indices.push_back(tr);
        leaf.indices.push_back(tl);
    }
    const uint32_t lastL = v0 + (segs - 1u) * 2u;
    leaf.indices.push_back(lastL);
    leaf.indices.push_back(lastL + 1u);
    leaf.indices.push_back(lastL + 2u);
}

} // namespace

FlowerParams flowerDaisyPreset(uint64_t seed) {
    FlowerParams p;
    p.seed = seed;
    p.stemCount = 6;
    p.petalsPerHead = 12;
    p.basalLeafCount = 8;
    p.clumpRadius = 0.09f;
    p.stemHeight = 0.34f;
    p.heightVariation = 0.24f;
    p.stemRadius = 0.0045f;
    p.lean = 0.22f;
    p.headRadius = 0.048f;
    p.petalWidth = 0.014f;
    p.petalCup = 0.14f;
    p.centerRadius = 0.015f;
    p.leafLength = 0.14f;
    p.leafWidth = 0.026f;
    p.stemColor = {0.075f, 0.190f, 0.042f};
    p.leafColor = {0.062f, 0.165f, 0.038f};
    p.petalColor = {0.860f, 0.850f, 0.800f};
    p.centerColor = {0.820f, 0.560f, 0.045f};
    p.detail = FlowerDetail::High;
    return p;
}

FlowerParams flowerPoppyPreset(uint64_t seed) {
    FlowerParams p;
    p.seed = seed;
    p.stemCount = 4;
    p.petalsPerHead = 6;
    p.basalLeafCount = 6;
    p.clumpRadius = 0.08f;
    p.stemHeight = 0.48f;
    p.heightVariation = 0.22f;
    p.stemRadius = 0.006f;
    p.lean = 0.18f;
    p.headRadius = 0.072f;
    p.petalWidth = 0.052f;
    p.petalCup = 0.52f;
    p.centerRadius = 0.018f;
    p.leafLength = 0.18f;
    p.leafWidth = 0.034f;
    p.stemColor = {0.065f, 0.160f, 0.036f};
    p.leafColor = {0.055f, 0.140f, 0.034f};
    p.petalColor = {0.720f, 0.045f, 0.028f};
    p.centerColor = {0.040f, 0.030f, 0.025f};
    p.detail = FlowerDetail::High;
    return p;
}

FlowerParams flowerLavenderPreset(uint64_t seed) {
    FlowerParams p;
    p.seed = seed;
    p.stemCount = 12;
    p.petalsPerHead = 8;
    p.basalLeafCount = 12;
    p.clumpRadius = 0.11f;
    p.stemHeight = 0.56f;
    p.heightVariation = 0.20f;
    p.stemRadius = 0.0038f;
    p.lean = 0.30f;
    p.headRadius = 0.032f;
    p.petalWidth = 0.012f;
    p.petalCup = 0.35f;
    p.centerRadius = 0.008f;
    p.leafLength = 0.16f;
    p.leafWidth = 0.014f;
    p.stemColor = {0.095f, 0.150f, 0.075f};
    p.leafColor = {0.105f, 0.155f, 0.095f};
    p.petalColor = {0.265f, 0.115f, 0.520f};
    p.centerColor = {0.180f, 0.075f, 0.340f};
    p.detail = FlowerDetail::High;
    return p;
}

FlowerParams flowerButtercupPreset(uint64_t seed) {
    FlowerParams p;
    p.seed = seed;
    p.stemCount = 8;
    p.petalsPerHead = 5;
    p.basalLeafCount = 8;
    p.clumpRadius = 0.10f;
    p.stemHeight = 0.24f;
    p.heightVariation = 0.28f;
    p.stemRadius = 0.004f;
    p.lean = 0.25f;
    p.headRadius = 0.036f;
    p.petalWidth = 0.024f;
    p.petalCup = 0.42f;
    p.centerRadius = 0.010f;
    p.leafLength = 0.11f;
    p.leafWidth = 0.026f;
    p.stemColor = {0.068f, 0.175f, 0.038f};
    p.leafColor = {0.058f, 0.150f, 0.035f};
    p.petalColor = {0.860f, 0.620f, 0.028f};
    p.centerColor = {0.620f, 0.380f, 0.018f};
    p.detail = FlowerDetail::High;
    return p;
}

std::string validateFlowerParams(const FlowerParams& params) {
    if (params.stemCount < FlowerLimits::kMinStems || params.stemCount > FlowerLimits::kMaxStems) {
        return "stemCount: value out of range";
    }
    if (params.petalsPerHead < FlowerLimits::kMinPetals ||
        params.petalsPerHead > FlowerLimits::kMaxPetals) {
        return "petalsPerHead: value out of range";
    }
    if (params.basalLeafCount > FlowerLimits::kMaxBasalLeaves) {
        return "basalLeafCount: value out of range";
    }
    std::string err;
    if (!(err = checkRange("clumpRadius", params.clumpRadius, 0.0f, FlowerLimits::kMaxClumpRadius)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "stemHeight", params.stemHeight, FlowerLimits::kMinStemHeight, FlowerLimits::kMaxStemHeight)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "heightVariation", params.heightVariation, 0.0f, FlowerLimits::kMaxHeightVariation)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "stemRadius", params.stemRadius, FlowerLimits::kMinStemRadius, FlowerLimits::kMaxStemRadius)).empty()) {
        return err;
    }
    if (!(err = checkRange("lean", params.lean, 0.0f, FlowerLimits::kMaxLean)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "headRadius", params.headRadius, FlowerLimits::kMinHeadRadius, FlowerLimits::kMaxHeadRadius)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "petalWidth", params.petalWidth, FlowerLimits::kMinPetalWidth, FlowerLimits::kMaxPetalWidth)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "petalCup", params.petalCup, FlowerLimits::kMinPetalCup, FlowerLimits::kMaxPetalCup)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "centerRadius", params.centerRadius, FlowerLimits::kMinCenterRadius, FlowerLimits::kMaxCenterRadius)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "leafLength", params.leafLength, FlowerLimits::kMinLeafLength, FlowerLimits::kMaxLeafLength)).empty()) {
        return err;
    }
    if (!(err = checkRange(
              "leafWidth", params.leafWidth, FlowerLimits::kMinLeafWidth, FlowerLimits::kMaxLeafWidth)).empty()) {
        return err;
    }
    if (!isFiniteColor(params.stemColor)) return "stemColor: channels must be finite and >= 0";
    if (!isFiniteColor(params.leafColor)) return "leafColor: channels must be finite and >= 0";
    if (!isFiniteColor(params.petalColor)) return "petalColor: channels must be finite and >= 0";
    if (!isFiniteColor(params.centerColor)) return "centerColor: channels must be finite and >= 0";
    if (params.detail != FlowerDetail::Low && params.detail != FlowerDetail::High) {
        return "detail: unsupported value";
    }
    return {};
}

enum class FlowerForm { Generic, Lavender, Poppy, Daisy };

static BuildResult generateFlower(const FlowerParams& params, FlowerForm form) {
    BuildResult result;
    const bool lavender = form == FlowerForm::Lavender;
    const bool poppy = form == FlowerForm::Poppy;
    const bool garden = poppy || form == FlowerForm::Daisy;
    result.generatorVersion = lavender ? kLavenderVersion : poppy ? kPoppyVersion :
                              garden ? kDaisyVersion : kFlowerGeneratorVersion;

    const std::string error = validateFlowerParams(params);
    if (!error.empty()) {
        result.error = error;
        return result;
    }

    const uint32_t stemSegs = params.detail == FlowerDetail::Low ? 2u : 4u;
    const uint32_t stemSides = params.detail == FlowerDetail::Low ? 3u : 5u;
    const uint32_t petalSegs = params.detail == FlowerDetail::Low ? 2u : 3u;
    const uint32_t discSlices = params.detail == FlowerDetail::Low ? 5u : 8u;

    Part bark;
    bark.slot = Slot::Bark;
    Part leaf;
    leaf.slot = Slot::Leaf;

    for (uint32_t i = 0; i < params.basalLeafCount; ++i) {
        emitBasalLeaf(params, i, leaf);
    }

    uint32_t organs = params.basalLeafCount;
    for (uint32_t s = 0; s < params.stemCount; ++s) {
        const float radial = std::sqrt(unitFloat(params.seed, s, 0u, 0u)) * params.clumpRadius;
        const float angle =
            (static_cast<float>(s) / static_cast<float>(params.stemCount)) * kTwoPi +
            signedFloat(params.seed, s, 0u, 1u) * 0.45f;
        const Vec3f root{std::cos(angle) * radial, 0.0f, std::sin(angle) * radial};
        const Vec3f leanDir{std::cos(angle), 0.0f, std::sin(angle)};
        const float height =
            params.stemHeight * (1.0f + signedFloat(params.seed, s, 0u, 2u) * params.heightVariation);
        const float leanAmount = params.lean * (0.55f + 0.75f * unitFloat(params.seed, s, 0u, 3u));

        Vec3f tip{}, headNormal{};
        emitStem(root, leanDir, height, leanAmount, params.stemRadius,
                 stemSegs, stemSides, params.stemColor, bark, tip, headNormal);

        if (garden) {
            const float tilt = signedFloat(params.seed, s, 0, 41) * (poppy ? 0.54f : 0.32f);
            headNormal = normalizeOr(add(headNormal, mul(leanDir, tilt)), headNormal);
            const bool low = params.detail == FlowerDetail::Low;
            for (int i = 0; i < (low ? 2 : 4); ++i) {
                const float t = 0.25f + i * (low ? 0.25f : 0.125f);
                const float a = angle + 2.4f * i;
                const auto dir = normalizeOr({std::cos(a), 0.54f, std::sin(a)}, leanDir);
                const float u = std::floor(t * stemSegs) / stemSegs;
                const float bend = u * u + (t - u) * (2 * u + 1.f / stemSegs);
                auto pos = add(root, mul(leanDir, height * leanAmount * bend * 0.5f));
                pos.y = height * t;
                bloomLeaf(leaf, pos, dir, params.leafLength * (0.8f - t * 0.67f),
                          params.leafWidth * 0.67f, params.leafColor, 0.9f, false, low);
                ++organs;
            }
        }
        Vec3f side{}, up{};
        makeBasis(headNormal, side, up);
        const float headScale = 0.85f + 0.30f * unitFloat(params.seed, s, 0u, 4u);
        const float centerR = params.centerRadius * headScale;
        const float petalLen = std::max(0.006f, params.headRadius * headScale - centerR * 0.4f);
        const float petalW = params.petalWidth * headScale;
        const float phase = unitFloat(params.seed, s, 0u, 5u) * kTwoPi;

        if (lavender) {
            organs += lavenderSpike(params, s, root, leanDir, height, leanAmount, stemSegs,
                                    phase, leaf);
            continue;
        }
        organs += params.petalsPerHead;
        const float centerShade = poppy ? 0.16f : 1.f;
        auto centerColor = params.centerColor;
        for (auto& channel : centerColor) {
            channel *= centerShade;
        }
        emitCenterDisc(tip, side, up, headNormal, centerR, discSlices, centerColor, leaf);
        if (garden && params.detail == FlowerDetail::High) {
            const int grains = poppy ? 16 : 28;
            for (int j = 0; j < grains; ++j) {
                const float a = phase + j * 2.399963f;
                const float r = poppy ? 0.79f : 0.83f * std::sqrt((j + 0.5f) / grains);
                const auto dir = add(mul(side, std::cos(a)), mul(up, std::sin(a)));
                const auto base = add(tip, mul(dir, centerR * r));
                const float h = centerR * (0.59f - 0.4f * r + (poppy ? 0.22f : 0.f));
                floret(leaf, base, headNormal, h, centerR * (poppy ? 0.075f : 0.14f),
                       centerColor, 0.74f + 0.47f * unitFloat(params.seed, s, j, 42), true);
                ++organs;
            }
        }

        for (uint32_t p = 0; p < params.petalsPerHead; ++p) {
            const float pa = phase + (static_cast<float>(p) / static_cast<float>(params.petalsPerHead)) * kTwoPi;
            const Vec3f radialDir = add(mul(side, std::cos(pa)), mul(up, std::sin(pa)));
            const Vec3f tangDir = normalizeOr(cross(headNormal, radialDir), side);
            const Vec3f petalBase = add(tip, mul(radialDir, centerR * 0.65f));
            const float tint = 0.90f + 0.20f * unitFloat(params.seed, s, p + 1u, 6u);
            if (garden) {
                gardenPetal(leaf, params, poppy, petalBase, radialDir, tangDir, headNormal,
                            petalLen * (0.95f + 0.1f * unitFloat(params.seed, s, p, 43)),
                            petalW, tint, pa);
                continue;
            }
            emitPetal(petalBase, radialDir, tangDir, headNormal, petalLen, petalW,
                      params.petalCup, petalSegs, params.petalColor, tint, leaf);
        }
    }

    result.leaves = organs;
    result.parts.push_back(std::move(bark));
    result.parts.push_back(std::move(leaf));
    return result;
}

BuildResult buildFlower(const FlowerParams& params) {
    return generateFlower(params, FlowerForm::Generic);
}

BuildResult buildLavender(const FlowerParams& params) {
    return generateFlower(params, FlowerForm::Lavender);
}

BuildResult buildPoppy(const FlowerParams& params) {
    return generateFlower(params, FlowerForm::Poppy);
}

BuildResult buildDaisy(const FlowerParams& params) {
    return generateFlower(params, FlowerForm::Daisy);
}

} // namespace Vegetation
