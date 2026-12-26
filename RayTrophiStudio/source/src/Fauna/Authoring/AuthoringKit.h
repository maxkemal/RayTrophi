#pragma once

#include "Fauna/CreatureRecipe.h"
#include <algorithm>
#include <cmath>

namespace Fauna::Authoring::Kit {

struct Point {
    float x, y, z;
    Point operator+(Point b) const { return {x + b.x, y + b.y, z + b.z}; }
    Point operator-(Point b) const { return {x - b.x, y - b.y, z - b.z}; }
    Point operator*(float s) const { return {x * s, y * s, z * s}; }
    void store(float* dst) const {
        dst[0] = x;
        dst[1] = y;
        dst[2] = z;
    }
};

inline float dot(Point a, Point b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Point cross(Point a, Point b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline Point unit(Point v) {
    const float length = std::sqrt(dot(v, v));
    return length > 0 ? v * (1.f / length) : Point{};
}

// Pole is a direction. Unreachable targets leave the previous solution intact.
inline bool solveLeg(Point hip, Point foot, Point pole, float upper, float lower, Point& knee) {
    const Point delta = foot - hip;
    const float d = std::sqrt(dot(delta, delta));
    if (!(upper > 0 && lower > 0 && d > 0 && d <= upper + lower &&
          d >= std::abs(upper - lower))) {
        return false;
    }
    const Point axis = unit(delta);
    const Point bend = unit(cross(cross(axis, pole), axis));
    const float along = (upper * upper - lower * lower + d * d) / (2 * d);
    const float height = std::sqrt((std::max)(0.f, upper * upper - along * along));
    if (height > 0 && dot(bend, bend) < 0.5f) {
        return false;
    }
    knee = hip + axis * along + bend * height;
    return true;
}

inline uint16_t joint(CreatureSource& dst, std::string name, int parent, Point local,
                      std::string role = {}) {
    auto& j = dst.joints.emplace_back();
    j.name = std::move(name);
    j.parent = parent;
    j.role = std::move(role);
    local.store(j.position);
    return static_cast<uint16_t>(dst.joints.size() - 1);
}

inline JointPose rest(const Joint& j) {
    JointPose p;
    std::copy_n(j.position, 3, p.position);
    std::copy_n(j.rotation, 4, p.rotation);
    return p;
}

inline uint32_t vertex(Level& level, Point p, Point normal, float u, float v, uint16_t bone) {
    auto& vert = level.vertices.emplace_back();
    p.store(vert.position);
    unit(normal).store(vert.normal);
    vert.uv[0] = u;
    vert.uv[1] = v;
    vert.joint[0] = bone;
    vert.weight[0] = 1;
    return static_cast<uint32_t>(level.vertices.size() - 1);
}

inline void triangle(Level& level, uint32_t material, uint32_t a, uint32_t b, uint32_t c) {
    if (level.slices.empty() || level.slices.back().material != material) {
        level.slices.push_back({static_cast<uint32_t>(level.indices.size()), 0, material});
    }
    level.indices.insert(level.indices.end(), {a, b, c});
    level.slices.back().count += 3;
}

// Latitude rings, duplicated UV seam, one triangle per sector at either pole.
inline void ellipsoid(Level& level, uint32_t material, uint16_t bone, Point centre,
                      Point radius, unsigned sectors, unsigned bands) {
    if (sectors < 3 || bands < 2 || !(radius.x > 0 && radius.y > 0 && radius.z > 0)) {
        return;
    }
    constexpr float pi = 3.14159265358979323846f;
    const auto base = static_cast<uint32_t>(level.vertices.size());
    for (unsigned y = 0; y <= bands; ++y) {
        const float v = float(y) / bands;
        const float r = y == 0 || y == bands ? 0.f : std::sin(pi * v);
        for (unsigned x = 0; x <= sectors; ++x) {
            const float u = float(x) / sectors;
            const float angle = x == sectors ? 0.f : 2 * pi * u;
            const Point q{r * std::cos(angle), std::cos(pi * v), r * std::sin(angle)};
            vertex(level, centre + Point{q.x * radius.x, q.y * radius.y, q.z * radius.z},
                   {q.x / radius.x, q.y / radius.y, q.z / radius.z}, u, v, bone);
            if (x && y) {
                const auto d = base + y * (sectors + 1) + x;
                const auto b = d - sectors - 1;
                if (y > 1) {
                    triangle(level, material, b - 1, b, d - 1);
                }
                if (y < bands) {
                    triangle(level, material, b, d, d - 1);
                }
            }
        }
    }
}

struct Volume {
    Point a, b; // coincident endpoints give an ellipsoid
    Point radii;
    uint16_t joint;
};

struct BodySettings {
    float blend = 0.02f; // smooth union in metres
    uint32_t material = 0;
    std::array<unsigned, 3> budgets{12000, 3500, 900};
};

// Appends one closed, weighted surface per level. Atomic on validation failure.
bool bodySurface(CreatureSource& dst, std::span<const Volume> volumes,
                 const BodySettings& settings, std::string& error);

struct LegCycle {
    Point rest;
    float phase = 0; // cycles, [0,1)
    float stance = 0.6f;
    float lift = 0.04f;
};

struct Step {
    Point foot;
    bool planted;
};

// Constant ground velocity through stance. Cubic return matches velocity at both contacts.
constexpr bool step(const LegCycle& leg, float phase, float stride, Step& result) {
    if (!(phase >= 0 && phase <= 1 && leg.phase >= 0 && leg.phase < 1 &&
          leg.stance > 0 && leg.stance < 1 && leg.lift >= 0 && stride > 0)) {
        return false;
    }
    float t = phase + leg.phase;
    if (t >= 1) {
        t -= 1;
    }
    result = {leg.rest, t < leg.stance};
    result.foot.z += stride * (leg.stance * 0.5f - t);
    if (!result.planted) {
        const float f = (t - leg.stance) / (1 - leg.stance);
        result.foot.z += stride * f * f * (3 - 2 * f);
        result.foot.y += leg.lift * 16 * f * f * (1 - f) * (1 - f);
    }
    return true;
}

constexpr bool gait(std::span<const LegCycle> legs, float phase, float stride,
                 std::span<Step> feet) {
    if (legs.empty() || feet.size() != legs.size()) {
        return false;
    }
    for (size_t i = 0; i < legs.size(); ++i) {
        if (!step(legs[i], phase, stride, feet[i])) {
            return false;
        }
    }
    return true;
}

inline float spineWave(float phase, float along, float cycles, float amplitude) {
    return amplitude * std::sin(6.28318530718f * (phase - along * cycles));
}

} // namespace Fauna::Authoring::Kit
