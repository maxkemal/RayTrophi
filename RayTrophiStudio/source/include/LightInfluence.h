#pragma once

// Realtime light influence bound: where a light can contribute at all.
//
// The raster viewport (and the Player) used to evaluate every scene light for
// every pixel with a 1/d^falloff attenuation that never reaches zero, and to
// draw point-light shadow faces out to the far corner of the scene. A room
// light 60 m behind a wall therefore cost shading, shadow lookups and a full
// shadow redraw every frame (measured on Son Sinyal Exterior 2026-12-13:
// interior lights ~6 ms of main_pass, their shadow faces ~7 ms of the atlas).
//
// A light's influence is   sphere(position, range)  intersected with an
// optional world-space confinement box. Outside it the light contributes
// exactly zero: the shader windows the falloff to zero at the range
// (Karis 2013, (1 - (d/r)^4)^2) and rejects points outside the box.
//
// ★ The same bound drives three consumers and must stay ONE definition:
//   1. material_preview_frag / sdf_surface / volume (via the GPU entry below),
//   2. shadow views: far plane and caster rejection (MaterialPreviewShadow.cpp),
//   3. the visible-relevance mask the fragment shader writes back
//      (BodyCapsuleShadows.cpp), which skips shadow redraws of lights no
//      visible pixel is inside.
// The path tracer does not use it.

#include "AABB.h"
#include "Light.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace LightInfluence {

// Irradiance (intensity units, before exposure) below which the automatic
// range ends. 0.01 is ~1% of what a unit-intensity light gives at 1 m and
// ~0.06% of the Son Sinyal sun (17).
inline constexpr float kAutoRangeIrradiance = 0.01f;
inline constexpr float kMinRange = 0.05f;
inline constexpr float kMaxRange = 2000.0f;

struct Bound {
    bool bounded = false;   // false: directional or no falloff -> everywhere
    Vec3 center;
    float range = 0.0f;     // metres; valid when bounded
    bool hasBox = false;
    Vec3 boxMin, boxMax;
};

inline float maxComponent(const Vec3& v) {
    return (std::max)(v.x, (std::max)(v.y, v.z));
}

// GPU falloff exponent, exactly as packed by setLights (area_v.w = 2 - falloff,
// clamped to [0,2]) and read by evalSceneLight.
inline float falloffExponent(const Light& light) {
    return std::clamp(light.distance_falloff, 0.0f, 2.0f);
}

// Automatic range: distance at which color * intensity / d^falloff drops to
// kAutoRangeIrradiance. 0 = unbounded.
inline float automaticRange(const Light& light) {
    if (light.type() == LightType::Directional) return 0.0f;
    const float exponent = falloffExponent(light);
    if (exponent < 0.05f) return 0.0f; // (almost) no falloff: reaches everywhere
    float energy = (std::max)(light.intensity, 0.0f) * (std::max)(maxComponent(light.color), 0.0f);
    if (!(energy > 0.0f)) return kMinRange;
    const float range = std::pow(energy / kAutoRangeIrradiance, 1.0f / exponent);
    return std::clamp(range, kMinRange, kMaxRange);
}

// Range actually used: explicit influence_range when > 0, else automatic.
// 0 = unbounded.
inline float effectiveRange(const Light& light) {
    if (light.type() == LightType::Directional) return 0.0f;
    if (light.influence_range > 0.0f)
        return std::clamp(light.influence_range, kMinRange, kMaxRange);
    return automaticRange(light);
}

inline bool boxValid(const Light& light) {
    return light.influence_box_enabled &&
           light.influence_box_max.x > light.influence_box_min.x &&
           light.influence_box_max.y > light.influence_box_min.y &&
           light.influence_box_max.z > light.influence_box_min.z;
}

inline Bound bound(const Light& light) {
    Bound b;
    if (light.type() == LightType::Directional) return b;
    b.center = light.position;
    b.range = effectiveRange(light);
    b.bounded = b.range > 0.0f;
    if (boxValid(light)) {
        b.hasBox = true;
        b.bounded = true;
        b.boxMin = light.influence_box_min;
        b.boxMax = light.influence_box_max;
    }
    return b;
}

// World AABB that contains the whole influence (sphere AABB clipped to the
// box). Valid only when b.bounded. An empty clip (light outside its own box
// and the sphere missing it) yields an inverted box: overlaps() rejects all.
inline AABB worldBox(const Bound& b) {
    Vec3 lo(-1e30f, -1e30f, -1e30f), hi(1e30f, 1e30f, 1e30f);
    if (b.range > 0.0f) {
        lo = b.center - Vec3(b.range);
        hi = b.center + Vec3(b.range);
    }
    if (b.hasBox) {
        lo = Vec3((std::max)(lo.x, b.boxMin.x), (std::max)(lo.y, b.boxMin.y), (std::max)(lo.z, b.boxMin.z));
        hi = Vec3((std::min)(hi.x, b.boxMax.x), (std::min)(hi.y, b.boxMax.y), (std::min)(hi.z, b.boxMax.z));
    }
    return AABB(lo, hi);
}

// Conservative: may keep a box the sphere misses, never drops one it touches.
// A caster outside the confinement box cannot shadow a receiver inside it:
// the segment between the light and a lit point stays inside a convex box
// that holds both (the light is meant to be inside its box).
inline bool overlaps(const AABB& influence, const AABB& box) {
    return box.min.x <= influence.max.x && box.max.x >= influence.min.x &&
           box.min.y <= influence.max.y && box.max.y >= influence.min.y &&
           box.min.z <= influence.max.z && box.max.z >= influence.min.z;
}

// Distance from the light to the farthest point of its influence; used as the
// shadow far plane. 0 = unbounded.
inline float farDistance(const Bound& b) {
    if (!b.bounded) return 0.0f;
    float farthest = b.range > 0.0f ? b.range : 1e30f;
    if (b.hasBox) {
        const AABB w = worldBox(b);
        const float dx = (std::max)(std::abs(b.center.x - w.min.x), std::abs(b.center.x - w.max.x));
        const float dy = (std::max)(std::abs(b.center.y - w.min.y), std::abs(b.center.y - w.max.y));
        const float dz = (std::max)(std::abs(b.center.z - w.min.z), std::abs(b.center.z - w.max.z));
        farthest = (std::min)(farthest, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    return farthest >= 1e29f ? 0.0f : farthest;
}

// GPU entry, one per uploaded scene light, in the scene globals SSBO tail
// (BodyCapsuleShadows.h: kPreviewLightInfluenceOffset). GLSL reads 3 vec4:
//   sphere = (center.xyz, range)   range <= 0 -> unbounded
//   boxMin = (min.xyz, enabled)    enabled > 0.5 -> confine to box
//   boxMax = (max.xyz, 0)
struct GpuEntry {
    float sphere[4];
    float boxMin[4];
    float boxMax[4];
};
static_assert(sizeof(GpuEntry) == 48, "LightInfluence GPU ABI (3 vec4)");

inline GpuEntry pack(const Light& light) {
    const Bound b = bound(light);
    GpuEntry e{};
    e.sphere[0] = b.center.x; e.sphere[1] = b.center.y; e.sphere[2] = b.center.z;
    e.sphere[3] = b.range;
    if (b.hasBox) {
        e.boxMin[0] = b.boxMin.x; e.boxMin[1] = b.boxMin.y; e.boxMin[2] = b.boxMin.z;
        e.boxMin[3] = 1.0f;
        e.boxMax[0] = b.boxMax.x; e.boxMax[1] = b.boxMax.y; e.boxMax[2] = b.boxMax.z;
    }
    return e;
}

} // namespace LightInfluence
