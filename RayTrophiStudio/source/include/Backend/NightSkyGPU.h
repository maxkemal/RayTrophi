#pragma once
// Night block of the sky shaders (NightSkyData in shaders/night_sky.glsl).
// Vulkan RT reads it at the end of VkWorldDataExtended, the RayFusion sky pass
// from the part of its push constants it does not use otherwise.
#include "Atmosphere/NightSky.h"
#include "World.h"
#include <algorithm>
#include <cmath>

namespace Backend {

struct NightSkyGPU {
    float moon[4];   // direction, angular radius (0 = day: shaders skip the night)
    float disc[4];   // full-lit disc radiance, glow strength relative to the sun
    float sun[4];    // true sun direction, weight of the sun corona
    float stars[4];  // direction of right ascension 0, star flux scale
    float pole[4];   // celestial north pole, Milky Way radiance scale
};
static_assert(sizeof(NightSkyGPU) == 80);

// Night of this world: disabled outside the physical sky.
inline atmosphere::NightState resolveNight(const WorldData& world, const atmosphere::NightInputs& inputs) {
    if (world.mode != WORLD_MODE_NISHITA) return {};
    const auto& s = world.nishita.sun_direction;
    return atmosphere::evaluateNight(inputs, Vec3(s.x, s.y, s.z));
}

// Irradiance of the unfaded sun, which every night brightness is scaled from.
inline float nightReference(const WorldData& world, const atmosphere::NightInputs& inputs) {
    return inputs.sun_reference > 0.0f ? inputs.sun_reference : (std::max)(world.nishita.sun_intensity, 0.0f);
}

inline NightSkyGPU makeNightSkyGPU(const WorldData& world, const atmosphere::NightState& n,
                                   const atmosphere::NightInputs& inputs) {
    NightSkyGPU g{};
    if (!(n.night > 0.0f)) return g;
    const auto put = [](float* o, const Vec3& v, float w) { o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = w; };
    const float reference = nightReference(world, inputs);
    // Radiance 1.2 at a sun of 10: bright, with the maria still visible. The
    // physical disc would be about 3000 and only a source of noise.
    const float disc = 0.12f * reference * n.moon_disc;
    put(g.moon, n.moon, (std::max)(n.moon_radius, 1.0e-4f));
    put(g.disc, Vec3(1.0f, 0.97f, 0.91f) * disc, n.moon_sky);
    put(g.sun, n.sun, world.nishita.sun_intensity > 0.0f ? 1.0f - n.night : 0.0f);
    // A magnitude 0 star peaks at 0.6 when a pixel is one milliradian.
    // Moonlight drowns the faint band, more than the added sky light alone does.
    const float moonlit = (std::min)(n.moon_sky / atmosphere::kFullMoonFraction, 1.0f) *
                          (std::clamp)(n.moon.y * 5.0f, 0.0f, 1.0f);
    put(g.stars, n.equinox, 1.85e-6f * 0.1f * reference * n.stars * (1.0f - 0.4f * moonlit));
    const auto& set = inputs.settings;
    const float band = set.star_intensity > 0.0f ? n.stars / set.star_intensity : 0.0f;
    put(g.pole, n.pole, 0.0028f * 0.1f * reference * band * set.milky_way * (1.0f - 0.85f * moonlit));
    return g;
}

} // namespace Backend
