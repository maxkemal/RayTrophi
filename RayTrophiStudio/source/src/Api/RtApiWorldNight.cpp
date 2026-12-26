#include "Api/RtApiWorldNight.h"
#include "RtApiInternal.h"
#include "../Core/NightSkySync.h"
#include "../LiveWorld/Calendar.h"
#include "Light.h"
#include "ProjectManager.h"
#include "Renderer.h"
#include "World.h"
#include "globals.h"

namespace rtapi {
using Json = nlohmann::json;

namespace {
Json vec(const Vec3& v) { return Json::array({v.x, v.y, v.z}); }

// Position in scene.lights of the light the renderers hand over at night
// (the rule of VulkanBackendAdapter::celestialLightIndex), or -1.
int boundLight(const Vec3& sun) {
    const auto& lights = g_ctx->scene.lights;
    for (size_t i = 0; i < lights.size(); ++i) {
        const auto& l = lights[i];
        if (l && l->visible && l->type() == LightType::Directional &&
            atmosphere::followsSun(l->direction, sun)) {
            return static_cast<int>(i);
        }
    }
    return -1;
}
} // namespace

Result worldNightGet(Json& out) {
    if (!g_ctx) return notBound();
    World& world = g_ctx->renderer.world;
    AppRuntime::publishNightSky(world);
    const auto in = atmosphere::publishedNight();
    const bool physical = world.getMode() == WORLD_MODE_NISHITA;
    const auto& s = world.getNishitaParams().sun_direction;
    const auto n = atmosphere::evaluateNight(in, Vec3(s.x, s.y, s.z));
    out = Json::object();
    atmosphere::nightToJson(in.settings, out);
    out.erase("moon_epoch_days");
    out["moon_age_days"] = n.moon_age_days; // now, not at the epoch
    out["physical_sky"] = physical;
    out["sun_direction"] = vec(n.sun);
    out["sun_elevation"] = n.sun_elevation;
    out["moon_direction"] = vec(n.moon);
    out["moon_elevation"] = n.moon_elevation;
    out["elongation"] = n.elongation;
    out["phase_angle"] = n.phase_angle;
    out["illuminated_fraction"] = n.illuminated;
    out["night_factor"] = physical ? n.night : 0.0f;
    out["star_visibility"] = physical ? n.stars : 0.0f;
    out["celestial_pole"] = vec(n.pole);
    // Fraction of the authored sun light; the direction is toward the light.
    out["active_light"] = physical ? atmosphere::celestialLightName(n.active) : "sun";
    out["light_strength"] = physical ? n.light_strength : 1.0f;
    out["light_direction"] = vec(physical ? n.light_direction : n.sun);
    // -1: no visible directional light follows the sky's sun, so the moon has
    // no light to work with (world.ensure_sun_light adds one).
    out["scene_light"] = boundLight(n.sun);
    return Result::success();
}

Result worldNightSet(const Json& patch, Json& out) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!patch.is_object()) return Result::fail("world.night: expected object");
    if (patch.contains("moon_epoch_days")) return Result::fail("moon_epoch_days: unknown field");
    World& world = g_ctx->renderer.world;
    auto next = world.getNight();
    std::string error;
    if (!atmosphere::nightFromJson(patch, next, error)) return Result::fail(error);
    // The age given is the age now.
    if (patch.contains("moon_age_days")) next.moon_epoch_days = LiveWorld::calendarDate();
    world.setNight(next);
    AppRuntime::publishNightSky(world);
    g_world_dirty = true;
    g_viewport_world_dirty = true;
    ProjectManager::getInstance().markModified();
    return worldNightGet(out);
}
} // namespace rtapi
