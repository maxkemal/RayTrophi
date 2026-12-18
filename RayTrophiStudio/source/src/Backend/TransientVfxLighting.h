#pragma once

#include "Backend/TransientVfxRaster.h"
#include "AreaLight.h"
#include "LightInfluence.h"
#include "SpotLight.h"
#include <array>
#include <cmath>
#include <cstring>

namespace Backend::TransientVfxRaster {

// Three words per light fit in the existing point push constants. Position is
// relative to the clip, so moving far from the world origin preserves precision.
struct GrainLamp {
    uint32_t direction{};
    uint32_t cone{};
    uint32_t colorDistance{};
    float score{};
    float softness{};
    bool casts{};
};

inline uint32_t grainByte(float value) {
    return uint32_t(std::clamp(value, 0.f, 1.f) * 255.f + .5f);
}

inline GrainLamp grainLamp(Vec3 direction, Vec3 color, float distance, float score,
                           bool casts, float softness = 0.f, uint32_t cone = 0) {
    GrainLamp lamp;
    lamp.score = score;
    lamp.casts = casts;
    lamp.softness = softness;
    lamp.cone = cone;
    for (int k = 0; k < 3; ++k) {
        const auto component = std::clamp(direction[k], -1.f, 1.f);
        lamp.direction |= uint32_t((component + 1.f) * 511.f + .5f) << (10 * k);
        lamp.colorDistance |= grainByte(color[k]) << (8 * k);
    }
    if (distance > 0.f) {
        const float code = std::log2(distance) * 12.f + 109.f;
        lamp.colorDistance |= uint32_t(std::clamp(code + .5f, 1.f, 255.f)) << 24;
    }
    return lamp;
}

using GrainLights = std::array<GrainLamp, 2>;

inline GrainLights selectGrainLights(const DrawInstance& draw,
                                     const std::vector<std::shared_ptr<Light>>& lights) {
    GrainLights result{};
    const Vec3 center(draw.center[0], draw.center[1], draw.center[2]);
    const auto& d = draw.lightDirection;
    const Vec3 sky(d[0], d[1], d[2]);
    if (!draw.automaticLight) {
        result[0] = grainLamp(sky, Vec3(1.f), 0.f, 1.f, sky.y > 0.f);
        return result;
    }

    GrainLamp directional{};
    for (const auto& ptr : lights) {
        if (!ptr || !ptr->visible || !(ptr->intensity > 0.f)) {
            continue;
        }
        const auto& light = *ptr;
        const float peak = LightInfluence::maxComponent(light.color);
        if (!(peak > 0.f) || !std::isfinite(peak)) {
            continue;
        }
        const Vec3 tint = light.color / peak;
        float energy = peak * (std::min)(light.intensity, 1.e6f);
        if (!std::isfinite(energy)) {
            continue;
        }
        if (light.type() == LightType::Directional) {
            if (energy > directional.score && light.direction.length_squared() > 1.e-8f) {
                directional = grainLamp(-light.direction.normalize(), tint * (energy / (1.f + energy)),
                                        0.f, energy, light.cast_shadows);
            }
            continue;
        }
        const auto bound = LightInfluence::bound(light);
        if (bound.hasBox && (center.x < bound.boxMin.x || center.x > bound.boxMax.x ||
                             center.y < bound.boxMin.y || center.y > bound.boxMax.y ||
                             center.z < bound.boxMin.z || center.z > bound.boxMax.z)) {
            continue;
        }
        const Vec3 delta = light.position - center;
        const float distance = delta.length();
        if (!std::isfinite(distance) || (bound.range > 0.f && distance >= bound.range)) {
            continue;
        }
        const Vec3 axis = distance > .001f ? delta / distance : Vec3(0.f, 1.f, 0.f);
        if (bound.range > 0.f) {
            const float t = distance / bound.range;
            const float window = 1.f - t * t * t * t;
            energy *= window * window;
        }
        energy /= std::pow((std::max)(.1f, distance), LightInfluence::falloffExponent(light));
        float softness = 0.f;
        uint32_t cone = 0;
        float weight = 1.f;
        if (light.type() == LightType::Spot) {
            const auto* spot = dynamic_cast<const SpotLight*>(&light);
            if (!spot || light.direction.length_squared() < 1.e-8f) {
                continue;
            }
            const auto forward = light.direction.normalize();
            const float angle = spot->getAngleDegrees() * .01745329252f;
            const float outer = std::cos(angle);
            const float cosine = Vec3::dot(-axis, forward);
            const float margin = draw.radius / (std::max)(distance, .01f);
            if (cosine + margin <= outer) {
                continue;
            }
            weight = std::clamp((cosine - outer + margin) / (margin + .05f), .01f, 1.f);
            cone = (std::max)(1u, grainByte(angle / 3.14159265f)) << 24;
            for (int k = 0; k < 3; ++k) {
                cone |= grainByte(.5f + .5f * forward[k]) << (8 * k);
            }
        } else if (light.type() == LightType::Area) {
            const auto* area = dynamic_cast<const AreaLight*>(&light);
            if (!area) {
                continue;
            }
            const Vec3 normal = Vec3::cross(area->getU(), area->getV());
            const float surface = area->getWidth() * area->getHeight();
            energy *= (std::max)(0.f, Vec3::dot(-axis, normal)) * surface;
            softness = std::clamp(std::sqrt(surface) / (distance + .1f), .15f, 1.f);
        }
        const float score = energy * weight;
        if (!(score > .001f) || !std::isfinite(score) || score <= result[1].score) {
            continue;
        }
        auto lamp = grainLamp(axis, tint * (energy / (1.f + energy)),
                              (std::max)(distance, .002f), score, light.cast_shadows,
                              softness, cone);
        if (score > result[0].score) {
            result[1] = result[0];
            result[0] = lamp;
        } else {
            result[1] = lamp;
        }
    }
    if (!result[0].score) {
        if (directional.score) {
            result[0] = directional;
        } else if (sky.y > 0.f) {
            result[0] = grainLamp(sky, Vec3(1.f), 0.f, 1.f, true);
        } else {
            // No emitter. Use a faint downward contact without direct illumination.
            result[0] = grainLamp(Vec3(0.f, 1.f, 0.f), Vec3(0.f), 0.f, .12f, true);
        }
    }
    if (draw.quality != "high") {
        result[1] = {};
    }
    return result;
}

} // namespace Backend::TransientVfxRaster
