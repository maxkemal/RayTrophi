#include "Core/PlayerAtmosphere.h"
#include "../LiveWorld/Calendar.h"
#ifndef RT_PLAYER
#include "../Atmosphere/StudioAtmosphere.h"
#include "Game/GameRuntime.h"
#include <atomic>
extern std::atomic<std::uint64_t> g_scene_geometry_generation;
#endif
#include "Atmosphere/LensWeatherService.h"
#include "Atmosphere/WeatherSurfaceField.h"
#include "Core/RuntimeProjectHost.h"
#include "AssetRegistry.h"
#include "Audio/AudioService.h"
#include "Camera.h"
#include "Core/RuntimeFrameStep.h"
#include "Renderer.h"
#include "Light.h"
#include "UIContext.h"
#include "scene_data.h"
#include "World.h"
#include "Atmosphere/AtmosphereClouds.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>

extern bool g_lights_dirty;
extern bool g_world_dirty;
extern bool g_viewport_world_dirty;

namespace AppRuntime {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;
constexpr float rad = 0.017453292519943295f;

struct Snapshot {
    NishitaSkyParams sky{};
    atmosphere::ClimateState climate{};
    atmosphere::CloudState clouds{};
    WeatherParams weather{};
    Vec3 direction = Vec3(0, -1, 0);
    float light = 0;
};

struct Settings {
    std::string quality = "scene";
    std::string effective = "scene";
    int windHz = 0; // no rate limit
    double hour = 12;
    double dayMinutes = 60;
    bool cycle = false;
    bool solarPath = false;
    float noonAzimuth = 180;
    float peak = 65;
    float daylight = 1;
    bool autoSurface = false;
    double elapsed = 0;
    Json timeline = Json::array();
};

struct Checkpoint {
    Snapshot world;
    Settings settings;
    Json thunder;
};

struct Session {
    UIContext* owner = nullptr;
    std::string project;
    std::optional<fs::file_time_type> opened;
    Snapshot authored;
    Checkpoint initial;
    std::optional<Checkpoint> undo;
    Json lensUndo;
    std::uint64_t lensCamera = 0;
    std::uint32_t lensRevision = 0;
    Settings current;
    double pending = 0;
    double windPending = 0;
    std::string warning;
};

Session session; // Operator commands and runtime ticks run on the Player main thread.

void require(bool ok, const std::string& error) {
    if (!ok) {
        throw std::invalid_argument(error);
    }
}

float wrap(float value) {
    return std::fmod(std::fmod(value, 360.0f) + 360.0f, 360.0f);
}

Snapshot capture(UIContext& ctx) {
    const auto& world = ctx.renderer.world;
    Snapshot result;
    result.sky = world.getNishitaParams();
    result.climate = world.getClimate();
    result.clouds = world.getClouds();
    result.weather = world.getWeatherParams();
    for (const auto& light : ctx.scene.lights) {
        if (light && light->type() == LightType::Directional) {
            result.direction = light->direction;
            result.light = light->intensity;
            break;
        }
    }
    return result;
}

void publish(UIContext& ctx, const Snapshot& next, bool sky, bool sun, bool climate,
             bool clouds, bool surface) {
    auto& world = ctx.renderer.world;
    std::string error;
    if (climate && !atmosphere::validateClimate(next.climate, &error)) {
        throw std::invalid_argument(error);
    }
    if (clouds && !atmosphere::validateClouds(next.clouds, &error)) {
        throw std::invalid_argument(error);
    }
    if (climate) {
        world.setClimate(next.climate);
    }
    if (clouds) {
        world.setClouds(next.clouds);
    }
    if (surface) {
        world.setWeatherParams(next.weather);
    }
    if (sky) {
        world.setNishitaParams(next.sky);
    }
    if (sun) {
        for (auto& light : ctx.scene.lights) {
            if (light && light->type() == LightType::Directional) {
                light->direction = next.direction;
                light->intensity = next.light;
                g_lights_dirty = true;
                break;
            }
        }
    }
    if (sky || climate || surface || clouds) {
        g_world_dirty = true;
        g_viewport_world_dirty = true;
    }
}

void solar(Snapshot& next, float elevation, float azimuth, float intensity) {
    auto& sky = next.sky;
    sky.sun_elevation = elevation;
    sky.sun_azimuth = wrap(azimuth);
    sky.sun_intensity = intensity;
    const float e = elevation * rad;
    const float a = azimuth * rad;
    sky.sun_direction.x = std::cos(e) * std::sin(a);
    sky.sun_direction.y = std::sin(e);
    sky.sun_direction.z = std::cos(e) * std::cos(a);
    next.direction = Vec3(-sky.sun_direction.x, -sky.sun_direction.y, -sky.sun_direction.z);
    next.light = intensity;
}

void solarClock(Snapshot& next, const Settings& s) {
    if (LiveWorld::calendarView().drive) { // the calendar owns the sun's direction
        next.light = next.sky.sun_intensity = s.daylight;
        atmosphere::publishNightSunReference(0.0f);
        return;
    }
    // Artistic solar path, local noon at 12:00. Fade the direct light at twilight.
    const float angle = (static_cast<float>(s.hour) - 12.0f) * 15.0f;
    const float elevation = s.peak * std::cos(angle * rad);
    const float t = std::clamp((elevation + 2.0f) / 7.0f, 0.0f, 1.0f);
    solar(next, elevation, s.noonAzimuth + angle, s.daylight * t * t * (3 - 2 * t));
    // This fade leaves 0 at night; the moon is scaled from the full sun.
    atmosphere::publishNightSunReference(s.daylight);
}

void anchorClock(Settings& s, const NishitaSkyParams& sky) {
    s.peak = (std::max)(65.0f, std::abs(sky.sun_elevation));
    const float angle = std::acos(std::clamp(sky.sun_elevation / s.peak, -1.f, 1.f)) / rad;
    s.hour = std::fmod(12.0 + angle / 15.0, 24.0);
    s.noonAzimuth = wrap(sky.sun_azimuth - angle);
    s.daylight = sky.sun_intensity;
}

std::string resolved(const std::string& quality) {
    if (quality != "auto") {
        return quality;
    }
    if (isLowPowerGpuDetected() || currentQualityTier() == RuntimeQualityTier::MobileLowPower) {
        return "low";
    }
    return currentQualityTier() == RuntimeQualityTier::DesktopHigh ? "high" : "medium";
}

void qualityPreset(Snapshot& next, Settings& s, const std::string& choice) {
    s.quality = choice;
    auto& c = next.clouds;
    const std::string q = resolved(choice);
    s.effective = q;
    if (q == "scene") {
        c.quality = session.authored.clouds.quality;
        c.precipitation.near_enabled = session.authored.clouds.precipitation.near_enabled;
        s.windHz = 0;
        return;
    }
    if (q == "custom") {
        c.quality.realtime_steps = std::clamp(c.quality.realtime_steps, 16, 128);
        return;
    }
    require(q == "low" || q == "medium" || q == "high" || q == "ultra",
            "quality must be scene, auto, low, medium, high, ultra or custom");
    const bool low = q == "low";
    const bool medium = q == "medium";
    const bool ultra = q == "ultra";
    c.quality.realtime_steps = low ? 16 : medium ? 24 : ultra ? 64 : 32;
    c.quality.realtime_resolution_divisor = low ? 8 : medium ? 6 : ultra ? 2 : 4;
    c.quality.realtime_interleave = low ? 4 : medium ? 3 : ultra ? 1 : 2;
    c.quality.rt_steps = low ? 16 : medium ? 32 : ultra ? 96 : 48;
    c.quality.rt_max_bounces = low || medium ? 1 : ultra ? 3 : 2;
    c.precipitation.near_enabled = !low && session.authored.clouds.precipitation.near_enabled;
    s.windHz = low ? 10 : medium ? 20 : ultra ? 0 : 30;
}

struct Range {
    const char* name;
    float minimum;
    float maximum;
    bool integer = false;
    bool animatable = false;
};

constexpr Range ranges[] = {
    {"steps", 16, 128, true}, {"divisor", 1, 8, true}, {"interleave", 1, 4, true},
    {"wind_hz", 0, 120, true}, {"rt_steps", 16, 1024, true}, {"rt_bounces", 1, 1024, true},
    {"hour", 0, 24}, {"day_minutes", 1, 1440}, {"sun_elevation", -90, 90},
    {"sun_azimuth", 0, 360}, {"sun_intensity", 0, 1000}, {"noon_azimuth", 0, 360},
    {"peak", 1, 90}, {"wind_angle", 0, 360}, {"amount", 0, 1},
    {"coverage", 0, 1, false, true}, {"rain_mm_h", 0, 200, false, true},
    {"wind_mps", 0, 60, false, true}, {"lightning_per_minute", 0, 60, false, true},
    {"temperature_c", -60, 60, false, true}, {"fog_density", 0, 0.1f, false, true},
    {"cloud_base_m", -500, 20000}, {"cloud_thickness_m", 10, 15000},
    {"cloud_type", 0, 1}, {"low_base_m", -500, 20000}, {"low_thickness_m", 10, 15000},
    {"low_coverage", 0, 1}, {"valley_fog", 0, 1}, {"valley_lift", 0, 1},
    {"valley_strength", 0, 10}, {"storm_x", -1000000, 1000000},
    {"storm_z", -1000000, 1000000}, {"storm_radius_m", 200, 30000},
    {"storm_intensity", 0, 1}, {"storm_rain", 0, 1}, {"lightning_intensity", 0, 10000},
    {"ground_fraction", 0, 1}, {"thunder_gain", 0, 4}
};

void checkField(const std::string& key, const Json& value, bool animation) {
    for (const auto& range : ranges) {
        if (key == range.name && (!animation || range.animatable)) {
            require(value.is_number() && (!range.integer || value.is_number_integer()),
                    key + (range.integer ? " requires an integer" : " requires a number"));
            const double n = value.get<double>();
            require(std::isfinite(n) && n >= range.minimum && n <= range.maximum,
                    key + " must be in " + std::to_string(range.minimum) + ".." +
                    std::to_string(range.maximum));
            return;
        }
    }
    if (!animation && (key == "cycle" || key == "auto_surface" || key == "near_rain" ||
        key == "low_enabled" || key == "valley_enabled" || key == "storm_enabled" ||
        key == "storm_column" || key == "storm_preset" || key == "thunder_enabled")) {
        require(value.is_boolean(), key + " requires a boolean");
        return;
    }
    if (!animation && (key == "form" || key == "surface" || key == "quality")) {
        require(value.is_string(), key + " requires a name");
        return;
    }
    throw std::invalid_argument("Unknown atmosphere field: " + key);
}

Json status(const Snapshot& w, const Settings& s) {
    const auto& c = w.clouds;
    const auto& storms = c.storms;
    const auto& fog = c.local_weather;
    const auto* cell = storms.cells.empty() ? nullptr : &storms.cells.front();
    const auto& centre = cell ? cell->position_m : storms.center_m;
    const auto& weather = w.weather;
    const auto& dir = w.climate.wind_direction;
    const int kind = weather.enabled ? weather.type : WEATHER_NONE;
    return {
        {"quality", s.quality}, {"resolved", s.effective}, {"wind_hz", s.windHz},
        {"steps", c.quality.realtime_steps}, {"divisor", c.quality.realtime_resolution_divisor},
        {"interleave", c.quality.realtime_interleave}, {"near_rain", c.precipitation.near_enabled},
        {"rt_steps", c.quality.rt_steps}, {"rt_bounces", c.quality.rt_max_bounces},
        {"hour", s.hour}, {"cycle", s.cycle}, {"day_minutes", s.dayMinutes},
        {"peak", s.peak}, {"noon_azimuth", s.noonAzimuth},
        {"sun_elevation", w.sky.sun_elevation}, {"sun_azimuth", wrap(w.sky.sun_azimuth)},
        {"sun_intensity", s.daylight}, {"direct_intensity", w.sky.sun_intensity},
        {"wind_mps", w.climate.wind_speed_mps},
        {"wind_angle", wrap(std::atan2(dir.x, dir.z) / rad)},
        {"temperature_c", w.climate.surface_temperature_k - 273.15f},
        {"coverage", c.layers[0].enabled ? c.layers[0].coverage : 0.f},
        {"cloud_base_m", c.layers[0].base_altitude_m},
        {"cloud_thickness_m", c.layers[0].thickness_m}, {"cloud_type", c.layers[0].type},
        {"low_enabled", c.layers[1].enabled}, {"low_base_m", c.layers[1].base_altitude_m},
        {"low_thickness_m", c.layers[1].thickness_m}, {"low_coverage", c.layers[1].coverage},
        {"valley_enabled", fog.fog_enabled}, {"valley_fog", fog.valley_fog},
        {"valley_lift", fog.valley_fog_lift}, {"valley_strength", fog.fog_strength},
        {"storm_enabled", storms.enabled}, {"storm_column", storms.column},
        {"storm_x", centre.x}, {"storm_z", centre.z},
        {"storm_radius_m", cell ? cell->radius_m : storms.cell_radius_m},
        {"storm_intensity", cell ? cell->intensity : storms.intensity},
        {"storm_rain", storms.stratiform_rain},
        {"lightning_intensity", c.lightning.intensity},
        {"ground_fraction", c.lightning.ground_strike_fraction},
        {"rain_mm_h", c.precipitation.rate_mm_h},
        {"form", atmosphere::precipFormName(c.precipitation.form)},
        {"lightning_per_minute", c.lightning.enabled ? c.lightning.rate_per_minute : 0.f},
        {"fog_density", w.sky.fog_enabled ? w.sky.fog_density : 0.f},
        {"surface", kind == WEATHER_RAIN ? "wet" : kind == WEATHER_SNOW ? "snow" :
                    kind == WEATHER_DUST ? "dust" : "none"},
        {"amount", kind == WEATHER_RAIN ? weather.surface_wetness_output :
                   kind == WEATHER_NONE ? 0.f : weather.surface_accumulation_output},
        {"auto_surface", s.autoSurface}, {"shelter_material_id", c.shelter_material_id},
        {"elapsed_s", s.elapsed}, {"timeline", s.timeline}
    };
}

void validateTimeline(const Json& frames) {
    require(frames.is_array() && frames.size() <= 128, "timeline needs 0..128 keyframes");
    double previous = 0;
    for (const auto& frame : frames) {
        require(frame.is_object() && frame.size() > 1 && frame.contains("at_s") &&
                frame["at_s"].is_number(), "Each keyframe needs at_s and a weather value");
        const double at = frame["at_s"].get<double>();
        require(at > previous && at <= 86400, "Keyframe times must increase in (0, 86400]");
        previous = at;
        for (auto it = frame.begin(); it != frame.end(); ++it) {
            if (it.key() != "at_s") {
                checkField(it.key(), it.value(), true);
            }
        }
    }
}

void setCover(WeatherParams& w, int kind, float amount) {
    if (kind == WEATHER_SNOW) {
        // A light deposit settles first. Smooth out the substrate as snow deepens.
        w.surface_settling_output = amount * 0.35f;
        w.surface_height_output = amount * amount * 0.45f;
    } else if (w.type == WEATHER_SNOW) {
        w.surface_settling_output = 0.0f;
        w.surface_height_output = 0.0f;
    }
    w.enabled = kind != WEATHER_NONE;
    w.type = kind;
    w.surface_response_enabled = w.enabled;
    w.surface_wetness_output = kind == WEATHER_RAIN ? amount : 0;
    w.surface_accumulation_output = kind == WEATHER_SNOW || kind == WEATHER_DUST ? amount : 0;
}

Json thunderConfig(UIContext& ctx) {
    if (!ctx.scene.audio) {
        return Json::object();
    }
    return ctx.scene.audio->snapshot().value("thunder", Json::object());
}

void setThunder(UIContext& ctx, const Json& patch) {
    require(bool(ctx.scene.audio), "No audio service for this scene");
    auto config = thunderConfig(ctx);
    const bool enabled = patch.value("thunder_enabled", config.value("enabled", false));
    if (enabled && (config.at("near_assets").empty() || config.at("far_assets").empty())) {
        const auto root = audio::pathUtf8(AssetRegistry::resolveDefaultRoot());
        config = ctx.scene.audio->invoke("thunder_setup", {{"assets_root", root}});
    }
    const float gain = patch.value("thunder_gain", config.value("gain", 1.f));
    if (enabled != config.value("enabled", false) || gain != config.value("gain", 1.f)) {
        ctx.scene.audio->invoke("thunder_update",
            {{"config", {{"enabled", enabled}, {"gain", gain}}}});
    }
}

bool editClouds(UIContext& ctx, atmosphere::CloudState& c, const Json& patch) {
    const auto has = [&](const char* key) { return patch.contains(key); };
    const bool preset = patch.value("storm_preset", false);
    auto& main = c.layers[0];
    auto& low = c.layers[1];
    const bool layers = has("cloud_base_m") || has("cloud_thickness_m") ||
        has("cloud_type") || has("low_enabled") || has("low_coverage") ||
        has("low_base_m") || has("low_thickness_m");
    if (layers || preset) {
        c.derive_from_climate = false;
        main.base_altitude_m = patch.value("cloud_base_m", main.base_altitude_m);
        main.thickness_m = patch.value("cloud_thickness_m", main.thickness_m);
        main.type = patch.value("cloud_type", preset ? 1.f : main.type);
        if (preset && !has("coverage")) {
            main.enabled = true;
            main.coverage = (std::max)(main.coverage, .72f);
        }
        // An unused slot often contains a duplicate of the main layer.
        // Fit it below the deck only when the caller supplied no geometry.
        if (!low.enabled && patch.value("low_enabled", false) &&
            !has("low_base_m") && !has("low_thickness_m") &&
            low.base_altitude_m + low.thickness_m > main.base_altitude_m) {
            const float room = main.base_altitude_m + 500.f;
            require(room >= 10.f, "Raise the main cloud base to make room for a low layer");
            low.thickness_m = (std::min)(room, 220.f);
            low.base_altitude_m = (std::max)(-500.f,
                (std::min)(250.f, main.base_altitude_m - low.thickness_m));
            low.type = .1f;
        }
        low.enabled = patch.value("low_enabled", low.enabled);
        low.coverage = patch.value("low_coverage", low.coverage);
        low.base_altitude_m = patch.value("low_base_m", low.base_altitude_m);
        low.thickness_m = patch.value("low_thickness_m", low.thickness_m);
    }
    const bool valley = has("valley_enabled") || has("valley_fog") ||
        has("valley_lift") || has("valley_strength");
    if (valley) {
        auto& fog = c.local_weather;
        fog.fog_manual = true;
        fog.fog_enabled = patch.value("valley_enabled", fog.fog_enabled);
        fog.valley_fog = patch.value("valley_fog", fog.valley_fog);
        fog.valley_fog_lift = patch.value("valley_lift", fog.valley_fog_lift);
        fog.fog_strength = patch.value("valley_strength", fog.fog_strength);
    }
    const bool cellEdit = has("storm_x") || has("storm_z") ||
        has("storm_radius_m") || has("storm_intensity");
    const bool storm = preset || cellEdit || has("storm_enabled") || has("storm_column") ||
        has("storm_rain");
    if (storm) {
        auto& s = c.storms;
        s.derive_from_climate = false;
        s.enabled = patch.value("storm_enabled", preset || s.enabled);
        s.column = patch.value("storm_column", preset || s.column);
        // The preset cell stands 1.8 km ahead. Without rain between the cells the
        // player stays dry and the precipitation rate appears to do nothing.
        s.stratiform_rain = patch.value("storm_rain",
            preset ? (std::max)(0.6f, s.stratiform_rain) : s.stratiform_rain);
        if (s.cells.empty() && (s.enabled || cellEdit)) {
            auto& first = s.cells.emplace_back();
            first.position_m = s.center_m;
            first.radius_m = s.cell_radius_m;
            first.intensity = s.intensity;
        }
        if (!s.cells.empty() && (preset || cellEdit)) {
            auto& first = s.cells.front();
            if (preset) {
                require(bool(ctx.scene.camera), "A storm preview needs an active camera");
                const auto& camera = *ctx.scene.camera;
                const Vec3 d = camera.lookat - camera.lookfrom;
                const float length = std::hypot(d.x, d.z);
                first.position_m.x = camera.lookfrom.x + (length > .001f ? 1800 * d.x / length : 0);
                first.position_m.z = camera.lookfrom.z + (length > .001f ? 1800 * d.z / length : -1800);
                first.lifetime_s = 0;
                first.intensity = 1;
                first.radius_m = 1600;
                c.lightning.derive_rate_from_climate = false;
                c.lightning.enabled = true;
                c.lightning.rate_per_minute = 12;
            }
            first.position_m.x = patch.value("storm_x", first.position_m.x);
            first.position_m.z = patch.value("storm_z", first.position_m.z);
            first.intensity = patch.value("storm_intensity", first.intensity);
            first.radius_m = patch.value("storm_radius_m", first.radius_m);
        }
    }
    auto& light = c.lightning;
    light.intensity = patch.value("lightning_intensity",
        preset ? (std::max)(16.f, light.intensity) : light.intensity);
    light.ground_strike_fraction = patch.value("ground_fraction", light.ground_strike_fraction);
    return layers || valley || storm || has("lightning_intensity") || has("ground_fraction");
}

void applyAtmosphere(UIContext& ctx, const Json& patch, bool fromClock = false,
                     const Json* profile = nullptr) {
    require(patch.is_object(), "Atmosphere settings must be an object");
    for (auto it = patch.begin(); it != patch.end(); ++it) {
        if (it.key() == "timeline") {
            validateTimeline(it.value());
        } else {
            checkField(it.key(), it.value(), false);
        }
    }
    auto next = capture(ctx);
    Settings s = session.current;
    auto& c = next.clouds;
    if (profile) {
        require(profile->at("version") == 1 && profile->at("clouds").is_object() &&
                profile->at("climate").is_object(), "Unsupported atmosphere profile");
        const auto quality = c.quality;
        const auto shelter = c.shelter_material_id;
        const bool drops = c.precipitation.near_enabled;
        std::string error;
        if (!atmosphere::cloudsFromJson(profile->at("clouds"), c, &error) ||
            !atmosphere::climateFromJson(profile->at("climate"), next.climate, &error)) {
            throw std::invalid_argument(error);
        }
        c.quality = quality;
        c.shelter_material_id = shelter;
        c.precipitation.near_enabled = drops;
        s.timeline = Json::array();
        s.elapsed = 0;
    }
    const auto has = [&](const char* key) { return patch.contains(key); };
    const bool custom = has("steps") || has("divisor") || has("interleave") ||
                        has("near_rain") || has("wind_hz") || has("rt_steps") || has("rt_bounces");
    if (has("quality")) {
        qualityPreset(next, s, patch.at("quality").get<std::string>());
    }
    if (custom) {
        s.quality = "custom";
        s.effective = "custom";
        auto& q = c.quality;
        q.realtime_steps = patch.value("steps", std::clamp(q.realtime_steps, 16, 128));
        q.realtime_resolution_divisor = patch.value("divisor", q.realtime_resolution_divisor);
        q.realtime_interleave = patch.value("interleave", q.realtime_interleave);
        q.rt_steps = patch.value("rt_steps", q.rt_steps);
        q.rt_max_bounces = patch.value("rt_bounces", q.rt_max_bounces);
        s.windHz = patch.value("wind_hz", s.windHz);
        c.precipitation.near_enabled = patch.value("near_rain", c.precipitation.near_enabled);
    }

    const bool direct = has("sun_elevation") || has("sun_azimuth");
    const bool clock = has("hour") || has("peak") || has("noon_azimuth") ||
                       patch.value("cycle", false);
    const bool sun = direct || clock || has("sun_intensity");
    require(!sun || ctx.renderer.world.getMode() == WORLD_MODE_NISHITA,
            "Sun control requires a Nishita sky");
    require(!(direct && clock), "Choose manual sun angles or clock controls in one patch");
    s.dayMinutes = patch.value("day_minutes", s.dayMinutes);
    s.cycle = patch.value("cycle", s.cycle);
    s.daylight = patch.value("sun_intensity", s.daylight);
    if (direct) {
        atmosphere::publishNightSunReference(0.0f);
        solar(next, patch.value("sun_elevation", next.sky.sun_elevation),
              patch.value("sun_azimuth", next.sky.sun_azimuth), s.daylight);
        anchorClock(s, next.sky);
        s.solarPath = false;
        s.cycle = false;
    } else if (clock || (has("sun_intensity") && s.cycle)) {
        s.solarPath = true;
        s.hour = std::fmod(patch.value("hour", s.hour), 24.0);
        s.peak = patch.value("peak", s.peak);
        s.noonAzimuth = patch.value("noon_azimuth", s.noonAzimuth);
        solarClock(next, s);
    } else if (has("sun_intensity")) {
        solar(next, next.sky.sun_elevation, next.sky.sun_azimuth, s.daylight);
    }
    if (has("fog_density")) {
        next.sky.fog_density = patch.at("fog_density").get<float>();
        next.sky.fog_enabled = next.sky.fog_density > 0;
    }
    const bool climate = profile || has("temperature_c") || has("wind_mps") || has("wind_angle");
    if (has("temperature_c")) {
        next.climate.surface_temperature_k = patch.at("temperature_c").get<float>() + 273.15f;
    }
    if (has("wind_angle")) {
        const float a = patch.at("wind_angle").get<float>() * rad;
        next.climate.wind_direction = Vec3(std::sin(a), 0, std::cos(a));
    }
    next.climate.wind_speed_mps = patch.value("wind_mps", next.climate.wind_speed_mps);
    const bool precipitation = has("coverage") || has("rain_mm_h") || has("form");
    if (precipitation) {
        c.derive_from_climate = false;
        if (has("coverage")) {
            c.layers[0].coverage = patch.at("coverage").get<float>();
            c.layers[0].enabled = c.layers[0].coverage > 0;
        }
        if (has("rain_mm_h")) {
            c.precipitation.rate_mm_h = patch.at("rain_mm_h").get<float>();
            c.precipitation.ground_fraction = 1;
            if (c.precipitation.rate_mm_h > 0 && !has("coverage") && !c.layers[0].enabled) {
                c.layers[0].enabled = true;
                c.layers[0].coverage = (std::max)(0.45f, c.layers[0].coverage);
            }
        }
        if (has("form")) {
            const auto form = patch.at("form").get<std::string>();
            c.precipitation.form = atmosphere::precipFormFromName(form);
            require(c.precipitation.form >= 0, "Unknown precipitation form: " + form);
        }
    }
    const bool cloudEdit = !fromClock && editClouds(ctx, c, patch);
    if (has("lightning_per_minute")) {
        c.lightning.derive_rate_from_climate = false;
        c.lightning.rate_per_minute = patch.at("lightning_per_minute").get<float>();
        c.lightning.enabled = c.lightning.rate_per_minute > 0;
    }

    const bool surface = has("amount") || has("surface");
    s.autoSurface = patch.value("auto_surface", surface && !fromClock ? false : s.autoSurface);
    if (surface) {
        auto& w = next.weather;
        int kind = w.enabled ? w.type : WEATHER_NONE;
        if (has("surface")) {
            const auto name = patch.at("surface").get<std::string>();
            require(name == "none" || name == "wet" || name == "snow" || name == "dust",
                    "surface must be none, wet, snow or dust");
            kind = name == "wet" ? WEATHER_RAIN : name == "snow" ? WEATHER_SNOW :
                   name == "dust" ? WEATHER_DUST : WEATHER_NONE;
        }
        const float previous = w.type == WEATHER_RAIN ? w.surface_wetness_output :
                                                       w.surface_accumulation_output;
        setCover(w, kind, patch.value("amount", previous));
    }
    if (has("timeline")) {
        s.elapsed = 0;
        s.timeline = patch["timeline"];
    } else if (!fromClock && (climate || precipitation || cloudEdit || has("lightning_per_minute") ||
                              has("fog_density"))) {
        s.timeline = Json::array();
        s.elapsed = 0;
    }
    const bool clouds = profile || custom || has("quality") || precipitation || cloudEdit ||
        has("lightning_per_minute");
    if ((has("thunder_enabled") || has("thunder_gain")) && (!profile || ctx.scene.audio)) {
        std::string error;
        if ((clouds && !atmosphere::validateClouds(c, &error)) ||
            (climate && !atmosphere::validateClimate(next.climate, &error))) {
            throw std::invalid_argument(error);
        }
        setThunder(ctx, patch);
    }
    publish(ctx, next, sun || has("fog_density"), sun, climate, clouds, surface);
    session.current = std::move(s);
}

Json preferenceFrom(const Snapshot& w, const Settings& s) {
    Json result = {{"quality", s.quality}};
    if (s.quality == "custom") {
        const auto current = status(w, s);
        for (const char* key : {"steps", "divisor", "interleave", "wind_hz", "near_rain",
                                "rt_steps", "rt_bounces"}) {
            result[key] = current.at(key);
        }
    }
    return result;
}

Json makeProfile(UIContext& ctx) {
    auto w = capture(ctx);
    const auto& s = session.current;
    const auto current = status(w, s);
    Json profile = {{"version", 1}};
    atmosphere::climateToJson(w.climate, profile["climate"]);
    atmosphere::cloudsToJson(w.clouds, profile["clouds"]);
    auto& clouds = profile["clouds"];
    clouds.erase("quality");
    clouds.erase("shelter_material_id");
    clouds["precipitation"].erase("near_enabled");
    auto& values = profile["settings"];
    for (const auto* key : {"fog_density", "surface", "amount", "auto_surface"}) {
        values[key] = current.at(key);
    }
    if (ctx.renderer.world.getMode() == WORLD_MODE_NISHITA) {
        values["cycle"] = s.cycle;
        values["day_minutes"] = s.dayMinutes;
        values["sun_intensity"] = s.daylight;
        if (s.solarPath || s.cycle) {
            values["hour"] = s.hour;
            values["peak"] = s.peak;
            values["noon_azimuth"] = s.noonAzimuth;
        } else {
            values["sun_elevation"] = w.sky.sun_elevation;
            values["sun_azimuth"] = wrap(w.sky.sun_azimuth);
        }
    }
    const auto audio = thunderConfig(ctx);
    if (!audio.empty()) {
        values["thunder_enabled"] = audio.at("enabled");
        values["thunder_gain"] = audio.at("gain");
    }
    for (auto it = values.begin(); it != values.end(); ++it) {
        checkField(it.key(), it.value(), false);
    }
    return profile;
}

std::string profileName(const Json& request) {
    const auto name = request.value("name", std::string());
    require(!name.empty() && name.size() <= 96 && name.front() != ' ' && name.back() != ' ' &&
            name != "." && name != ".." && name.find("##") == std::string::npos &&
            name.find_first_of("/\\") == std::string::npos &&
            std::none_of(name.begin(), name.end(), [](unsigned char ch) {
                return ch < 32 || ch == 127;
            }), "Use 1..96 bytes without outer spaces, path separators or ##");
    return name;
}

void writeProject(UIContext& ctx, const Json& request) {
    require(request.value("confirm", false) && request.value("project", std::string()) ==
            ctx.active_model_path && session.project == ctx.active_model_path,
            "Confirm the currently open project");
    const auto path = projectPathFromUtf8(session.project);
    require((path.extension() == ".rtp" || path.extension() == ".RTP") &&
            fs::is_regular_file(path) && !fs::is_symlink(path), "Open a writable RTP project");
    const auto unchanged = [&] {
        require(session.opened && fs::last_write_time(path) == *session.opened,
                "Project changed on disk. Save a profile and reopen the project first.");
    };
    unchanged();
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "Could not read the open RTP");
    auto root = Json::parse(input);
    input.close();
    require(root.contains("format_version") && root.at("world").is_object(),
            "Expected an RTP with a world section");
    auto& world = root["world"];
    auto& atmo = world["atmosphere"];
    require(atmo.is_null() || atmo.is_object(), "Invalid RTP atmosphere section");
    if (atmo.contains("playback") && !atmo.at("playback").is_null()) {
        require(request.value("replace_playback", false),
                "Confirm replacing the existing atmosphere playback");
    }
    auto profile = makeProfile(ctx);
    auto playback = profile.at("settings");
    // Keep the destination's quality, local shelter slot and precipitation quality.
    // The native fields also give Studio the same sky when it opens this RTP.
    auto& clouds = atmo["clouds"];
    if (clouds.is_null()) {
        clouds = Json::object();
    }
    require(clouds.is_object(), "Invalid RTP cloud section");
    clouds.merge_patch(profile.at("clouds"));
    atmo["climate"].merge_patch(profile.at("climate"));
    atmosphere::CloudState checkedClouds;
    atmosphere::ClimateState checkedClimate;
    std::string error;
    if (!atmosphere::cloudsFromJson(clouds, checkedClouds, &error) ||
        !atmosphere::climateFromJson(atmo.at("climate"), checkedClimate, &error)) {
        throw std::invalid_argument(error);
    }
    const auto& sky = ctx.renderer.world.getNishitaParams();
    auto& n = world["nishita"];
    if (ctx.renderer.world.getMode() == WORLD_MODE_NISHITA) {
        n["sun_elevation"] = sky.sun_elevation;
        n["sun_azimuth"] = sky.sun_azimuth;
        n["sun_intensity"] = sky.sun_intensity;
    }
    n["fog_enabled"] = sky.fog_enabled;
    n["fog_density"] = sky.fog_density;
    atmo["playback"] = playback;
    auto staging = path;
    staging += ".atmosphere.tmp";
    // A sibling directory reserves the staging path across Player processes.
    require(fs::create_directory(staging), "Another save is pending. Check the .atmosphere.tmp folder");
    const auto temp = staging / "project";
    const auto cleanup = [&] {
        std::error_code ignored;
        fs::remove(temp, ignored);
        fs::remove(staging, ignored);
    };
    try {
        std::ofstream stream(temp, std::ios::binary);
        stream << root.dump() << '\n';
        stream.close();
        require(bool(stream), "Could not finish writing atmosphere settings");
        unchanged();
        fs::rename(temp, path);
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
    std::error_code ec;
    session.opened = fs::last_write_time(path, ec);
    ctx.renderer.world.atmosphere_playback = std::move(playback);
    session.initial = {capture(ctx), session.current, thunderConfig(ctx)};
    session.initial.settings.timeline = Json::array();
    session.initial.settings.elapsed = 0;
}

void restore(UIContext& ctx, const Checkpoint& checkpoint) {
    if (!checkpoint.thunder.empty() && ctx.scene.audio && thunderConfig(ctx) != checkpoint.thunder) {
        ctx.scene.audio->invoke("thunder_update", {{"config", checkpoint.thunder}});
    }
    publish(ctx, checkpoint.world, true, true, true, true, true);
    session.current = checkpoint.settings;
    atmosphere::publishNightSunReference(
        checkpoint.settings.solarPath && checkpoint.world.sky.sun_intensity < checkpoint.settings.daylight
            ? checkpoint.settings.daylight : 0.0f);
    session.pending = 0;
    session.windPending = 0;
}
} // namespace

void openPlayerAtmosphere(UIContext& ctx, const Json& preference) {
    atmosphere::surface::reset();
    session = Session{};
    atmosphere::publishNightSunReference(0.0f);
    session.owner = &ctx;
    session.project = ctx.active_model_path;
    std::error_code ec;
    const auto stamp = fs::last_write_time(projectPathFromUtf8(session.project), ec);
    if (!ec) {
        session.opened = stamp;
    }
    session.authored = capture(ctx);
    anchorClock(session.current, session.authored.sky);
    const auto& playback = ctx.renderer.world.atmosphere_playback;
    if (!playback.is_null()) {
        try {
            auto visual = playback;
            Json sound = Json::object();
            if (visual.is_object()) {
                for (const auto* key : {"thunder_enabled", "thunder_gain"}) {
                    if (visual.contains(key)) {
                        sound[key] = visual.at(key);
                        visual.erase(key);
                    }
                }
            }
            applyAtmosphere(ctx, visual);
            // A device without the sound pack still gets the saved weather.
            if (!sound.empty()) {
                applyAtmosphere(ctx, sound);
            }
        } catch (const std::exception& error) {
            session.warning = std::string("RTP atmosphere playback: ") + error.what();
        }
    }
    session.initial = {capture(ctx), session.current, thunderConfig(ctx)};
    auto device = preference;
    if (device.is_object()) {
        device.erase("profiles");
    }
    if (device.is_object() && !device.empty()) {
        try {
            for (auto it = device.begin(); it != device.end(); ++it) {
                const auto& key = it.key();
                require(key == "quality" || key == "steps" || key == "divisor" ||
                        key == "interleave" || key == "wind_hz" || key == "near_rain" ||
                        key == "rt_steps" || key == "rt_bounces", "Invalid atmosphere preference");
            }
            applyAtmosphere(ctx, device);
        } catch (const std::exception& error) {
            session.warning += std::string(" Player quality: ") + error.what();
        }
    }
}

bool stepPlayerWind(float dt) {
    const int hz = session.current.windHz;
    if (hz == 0) {
        return true;
    }
    session.windPending += std::clamp(dt, 0.f, .25f);
    const double period = 1.0 / hz;
    if (session.windPending + 1.e-8 < period) {
        return false;
    }
    session.windPending = std::fmod((std::max)(0.0, session.windPending - period), period);
    return true;
}

void tickPlayerAtmosphere(UIContext& ctx, float dt) {
    auto& s = session.current;
    if (session.owner != &ctx || !(dt > 0)) {
        return;
    }
    if (s.quality == "auto" && s.effective != resolved(s.quality)) {
        auto next = capture(ctx);
        qualityPreset(next, s, "auto");
        publish(ctx, next, false, false, false, true, false);
    }
    if (ctx.scene.camera) {
        const auto& eye = ctx.scene.camera->lookfrom;
        atmosphere::surface::step(ctx.renderer.world, eye.x, eye.z, dt, s.autoSurface,
                                  s.effective == "low", ctx.scene.world);
    }
    if (!s.cycle && !s.autoSurface && s.timeline.empty()) {
        return;
    }
    session.pending += (std::min)(dt, .25f);
    const auto& q = s.effective;
    const double period = q == "low" ? .5 : q == "ultra" ? .1 : .25;
    if (session.pending < period) {
        return;
    }
    const double delta = session.pending;
    session.pending = 0;
    try {
        Json patch = Json::object();
        if (s.cycle) {
            patch["hour"] = std::fmod(s.hour + delta * 24.0 / (60.0 * s.dayMinutes), 24.0);
        }
        if (!s.timeline.empty()) {
            // Interpolate from the last published value for the remaining duration.
            // Carry any time past a key into the next interval.
            const auto current = status(capture(ctx), s);
            const double end = s.elapsed + delta;
            for (const auto& frame : s.timeline) {
                const double at = frame.at("at_s").get<double>();
                if (at <= s.elapsed) {
                    continue;
                }
                const double blend = (std::min)(1.0, (end - s.elapsed) / (at - s.elapsed));
                for (auto it = frame.begin(); it != frame.end(); ++it) {
                    if (it.key() == "at_s") {
                        continue;
                    }
                    const double before = patch.value(it.key(), current.at(it.key()).get<double>());
                    patch[it.key()] = before + (it.value().get<double>() - before) * blend;
                }
                s.elapsed = (std::min)(end, at);
                if (at >= end) {
                    break;
                }
            }
            if (end >= s.timeline.back().at("at_s").get<double>()) {
                s.timeline = Json::array();
            }
        }
        if (s.autoSurface) {
            const auto& world = ctx.renderer.world;
            const auto& c = world.getClouds();
            const auto w = world.getWeatherParams();
            const float rate = c.layers[0].enabled && c.layers[0].coverage > 0 ?
                c.precipitation.rate_mm_h * c.precipitation.ground_fraction : 0;
            const float temp = world.sampleClimate(Vec3(0, 0, 0)).temperature_k - 273.15f;
            const float old = !w.enabled ? 0.f : w.type == WEATHER_RAIN ?
                              w.surface_wetness_output : w.surface_accumulation_output;
            // Keep the snow signal through the shader's 0..2 C thaw interval.
            // Warm falling snow can still settle on higher, colder terrain.
            const bool snow = rate > 0 ? c.precipitation.snow :
                w.type == WEATHER_SNOW && temp < 2.0f;
            const float dry = snow ? .0003f + (std::max)(0.f, temp) * .001f :
                .002f + (std::max)(0.f, temp) * .00012f;
            const float change = rate > 0 ? (std::min)(rate / 240.f, .08f) : -dry;
            const float amount = std::clamp(old + static_cast<float>(delta) * change, 0.f, 1.f);
            if (amount != old || (old > 0 && (snow ? WEATHER_SNOW : WEATHER_RAIN) != w.type)) {
                patch["surface"] = amount == 0 ? "none" : snow ? "snow" : "wet";
                patch["amount"] = amount;
            }
        }
        if (!patch.empty()) {
            applyAtmosphere(ctx, patch, true);
        }
    } catch (const std::exception& error) {
        session.warning = error.what();
        s.cycle = false;
        s.autoSurface = false;
        s.timeline = Json::array();
    }
}

Json atmospherePresetPatch(const std::string& name, bool nishita) {
    Json p = Json::object();
    if (name == "clear") {
        p = {{"coverage", 0.14}, {"cloud_thickness_m", 900.0}, {"wind_mps", 3.5},
             {"rain_mm_h", 0.0}, {"valley_fog", 0.05}, {"valley_enabled", true},
             {"storm_enabled", false}, {"lightning_per_minute", 0.0},
             {"fog_density", 0.0002}, {"surface", "none"}, {"amount", 0.0}};
        if (nishita) p["hour"] = 11.0;
    } else if (name == "golden_hour") {
        p = {{"coverage", 0.34}, {"cloud_thickness_m", 1300.0}, {"wind_mps", 4.5},
             {"rain_mm_h", 0.0}, {"valley_fog", 0.22}, {"valley_enabled", true},
             {"storm_enabled", false}, {"lightning_per_minute", 0.0},
             {"fog_density", 0.0006}, {"surface", "none"}, {"amount", 0.0}};
        if (nishita) p["hour"] = 17.6;
    } else if (name == "scattered") {
        p = {{"coverage", 0.46}, {"cloud_thickness_m", 1800.0}, {"wind_mps", 7.0},
             {"rain_mm_h", 0.0}, {"valley_fog", 0.12}, {"valley_enabled", true},
             {"storm_enabled", false}, {"lightning_per_minute", 0.0},
             {"fog_density", 0.0004}};
        if (nishita) p["hour"] = 13.5;
    } else if (name == "misty_valley") {
        p = {{"coverage", 0.58}, {"cloud_thickness_m", 1600.0}, {"wind_mps", 2.5},
             {"rain_mm_h", 0.0}, {"valley_fog", 0.78}, {"valley_enabled", true},
             {"storm_enabled", false}, {"lightning_per_minute", 0.0},
             {"fog_density", 0.0022}};
        if (nishita) p["hour"] = 7.4;
    } else if (name == "overcast") {
        p = {{"coverage", 0.86}, {"cloud_thickness_m", 2800.0}, {"wind_mps", 9.0},
             {"rain_mm_h", 0.0}, {"valley_fog", 0.30}, {"valley_enabled", true},
             {"storm_enabled", false}, {"lightning_per_minute", 0.0},
             {"fog_density", 0.0010}};
        if (nishita) p["hour"] = 12.5;
    } else if (name == "rainy") {
        p = {{"coverage", 0.90}, {"cloud_thickness_m", 3800.0}, {"wind_mps", 13.0},
             {"rain_mm_h", 18.0}, {"form", "rain"}, {"valley_fog", 0.42},
             {"valley_enabled", true}, {"storm_enabled", false},
             {"lightning_per_minute", 0.0}, {"fog_density", 0.0016},
             {"surface", "wet"}, {"amount", 0.65}};
        if (nishita) p["hour"] = 14.5;
    } else if (name == "snow") {
        p = {{"coverage", 0.92}, {"cloud_thickness_m", 2400.0}, {"wind_mps", 4.0},
             {"temperature_c", -6.0}, {"rain_mm_h", 8.0}, {"form", "snow"},
             {"valley_fog", 0.30}, {"valley_enabled", true}, {"storm_enabled", false},
             {"lightning_per_minute", 0.0}, {"fog_density", 0.0012},
             {"surface", "snow"}, {"amount", 0.40}, {"auto_surface", true}};
        if (nishita) {
            p["hour"] = 11.0;
        }
    } else if (name == "storm") {
        // A low base keeps the shafts under their cell: from a 4 km base this
        // wind carries the rain about 3 km away from it.
        p = {{"coverage", 0.96}, {"cloud_base_m", 1200.0}, {"cloud_thickness_m", 6200.0},
             {"low_enabled", false}, {"wind_mps", 24.0},
             {"rain_mm_h", 48.0}, {"form", "rain"}, {"valley_fog", 0.50},
             {"valley_enabled", true}, {"storm_enabled", true}, {"storm_preset", true},
             {"storm_intensity", 0.90}, {"lightning_per_minute", 14.0},
             {"thunder_enabled", true}, {"fog_density", 0.0020},
             {"surface", "wet"}, {"amount", 0.85}};
        if (nishita) p["hour"] = 16.0;
    } else if (name == "clear_night") {
        p = {{"coverage", 0.18}, {"cloud_thickness_m", 1000.0}, {"wind_mps", 3.0},
             {"rain_mm_h", 0.0}, {"valley_fog", 0.18}, {"valley_enabled", true},
             {"storm_enabled", false}, {"lightning_per_minute", 0.0},
             {"fog_density", 0.0005}};
        if (nishita) p["hour"] = 22.8;
    }
    return p;
}

Json playerAtmosphereCommand(UIContext& ctx, const std::string& operation, const Json& patch,
                             Json& preference, const std::function<void()>& save) {
    require(session.owner == &ctx, "Initialize atmosphere before editing");
#ifdef RT_PLAYER
    require(!ctx.active_model_path.empty(), "Open a project before editing atmosphere");
#endif
    require(patch.is_object(), "Atmosphere config must be an object");
    if (operation.rfind("atmosphere.field_", 0) == 0) {
        return atmosphere::surface::command(operation, patch);
    }
    const auto camera = ctx.scene.camera;
    const auto canUndoLens = [&]() {
        return camera && !session.lensUndo.is_null() &&
            session.lensCamera == camera->lens_weather.identity &&
            session.lensRevision == camera->lens_weather.history_revision;
    };
    const bool editLens = operation == "atmosphere.lens_set";
    const bool clearLens = operation == "atmosphere.lens_clear";
    const bool undoLens = operation == "atmosphere.lens_undo";
    const bool load = operation == "atmosphere.profile_load";
    const bool preset = operation == "atmosphere.preset";
    const bool store = operation == "atmosphere.profile_save";
    const bool remove = operation == "atmosphere.profile_delete";
    const bool project = operation == "atmosphere.project_save";
    if (operation != "atmosphere.apply" && !editLens) {
        for (auto it = patch.begin(); it != patch.end(); ++it) {
            const auto& key = it.key();
            require(((load || store || remove || preset) && key == "name") ||
                    (store && key == "overwrite" && it->is_boolean()) ||
                    (project && (key == "project" || ((key == "confirm" ||
                        key == "replace_playback") && it->is_boolean()))),
                    "Unexpected atmosphere option: " + key);
        }
    }
    if (editLens || clearLens || undoLens) {
        require(camera != nullptr, "No active camera");
        if (clearLens) {
            atmosphere::resetLensWeather(ctx, *camera);
        } else if (undoLens) {
            require(canUndoLens(), "No lens edit to undo for this camera");
            atmosphere::setLensWeather(ctx, *camera, session.lensUndo);
            session.lensUndo = nullptr;
        } else {
            require(!patch.empty(), "Provide at least one lens setting");
            const auto before = atmosphere::lensWeatherJson(camera->lens_weather);
            if (atmosphere::setLensWeather(ctx, *camera, patch) != before) {
                session.lensUndo = before;
                session.lensCamera = camera->lens_weather.identity;
                session.lensRevision = camera->lens_weather.history_revision;
            }
        }
    } else if (project) {
        writeProject(ctx, patch);
    } else if (operation == "atmosphere.apply" || operation == "atmosphere.reset" || load || preset) {
        const Checkpoint before{capture(ctx), session.current, thunderConfig(ctx)};
        if (operation == "atmosphere.reset") {
            restore(ctx, session.initial);
        } else if (preset) {
            const auto name = patch.value("name", std::string{});
            const auto preset_patch = atmospherePresetPatch(
                name, ctx.renderer.world.getMode() == WORLD_MODE_NISHITA);
            require(!preset_patch.empty(), "Unknown atmosphere preset: " + name);
            applyAtmosphere(ctx, preset_patch);
        } else if (load) {
            const auto name = profileName(patch);
            require(preference.contains("profiles") && preference.at("profiles").contains(name),
                    "Unknown atmosphere profile");
            const auto& item = preference.at("profiles").at(name);
            auto settings = item.at("settings");
            if (ctx.renderer.world.getMode() != WORLD_MODE_NISHITA) {
                for (const auto* key : {"hour", "peak", "noon_azimuth", "cycle", "day_minutes",
                                        "sun_elevation", "sun_azimuth", "sun_intensity"}) {
                    settings.erase(key);
                }
            }
            applyAtmosphere(ctx, settings, false, &item);
        } else {
            require(!patch.empty(), "Provide at least one atmosphere setting");
            applyAtmosphere(ctx, patch);
        }
        session.undo = before;
        session.warning.clear();
    } else if (operation == "atmosphere.undo") {
        require(session.undo.has_value(), "There is no atmosphere edit to undo");
        restore(ctx, *session.undo);
        session.undo.reset();
    } else if (store || remove || operation == "atmosphere.save") {
        auto previous = preference;
        try {
            if (store || remove) {
                const auto name = profileName(patch);
                auto& profiles = preference["profiles"];
                if (profiles.is_null()) {
                    profiles = Json::object();
                }
                require(profiles.is_object(), "Invalid saved atmosphere profiles");
                if (remove) {
                    require(profiles.erase(name) == 1, "Unknown atmosphere profile");
                } else {
                    require(!profiles.contains(name) || patch.value("overwrite", false),
                            "That name exists. Confirm overwrite or choose another name.");
                    profiles[name] = makeProfile(ctx);
                }
            } else {
                preference = preferenceFrom(capture(ctx), session.current);
                if (previous.contains("profiles")) {
                    preference["profiles"] = previous.at("profiles");
                }
            }
            save();
        } catch (...) {
            preference = std::move(previous);
            throw;
        }
    } else {
        require(operation == "atmosphere.status" || operation == "atmosphere.profile_list",
                "Unknown atmosphere operation");
    }
    auto out = status(capture(ctx), session.current);
    out["project"] = ctx.active_model_path;
    out["surface_field"] = atmosphere::surface::status();
    if (camera) {
        out["lens_weather"] = atmosphere::lensWeatherJson(camera->lens_weather);
        out["lens_camera"] = camera->lens_weather.identity;
        out["can_undo_lens"] = canUndoLens();
        out["lens_orthographic"] = camera->orthographic;
    }
    out["ground_temperature_c"] =
        ctx.renderer.world.sampleClimate(Vec3(0, 0, 0)).temperature_k - 273.15f;
    out["has_playback"] = !ctx.renderer.world.atmosphere_playback.is_null();
    out["profiles"] = Json::array();
    if (preference.contains("profiles") && preference.at("profiles").is_object()) {
        const auto& profiles = preference.at("profiles");
        for (auto it = profiles.begin(); it != profiles.end(); ++it) {
            out["profiles"].push_back(it.key());
        }
    }
    const auto thunder = thunderConfig(ctx);
    out["thunder_available"] = bool(ctx.scene.audio);
    const auto& clouds = ctx.renderer.world.getClouds();
    bool host = false;
    for (int i = 0; i < atmosphere::kMaxCloudLayers; ++i) {
        const auto& layer = clouds.layers[i];
        const auto material = atmosphere::layerMaterial(clouds, i);
        if (layer.enabled && layer.extinction_per_m > 0 && material.density_multiplier > 0 &&
            material.scattering_coefficient + material.absorption_coefficient > 0) {
            host = true;
            break;
        }
    }
    out["lightning_layer"] = host;
    if (ctx.scene.camera) {
        const auto& camera = *ctx.scene.camera;
        const Vec3 direction = camera.lookat - camera.lookfrom;
        out["observer_xz"] = {camera.lookfrom.x, camera.lookfrom.z};
        out["forward_xz"] = {direction.x, direction.z};
    }
    out["thunder_enabled"] = thunder.value("enabled", false);
    out["thunder_gain"] = thunder.value("gain", 1.f);
    out["nishita"] = ctx.renderer.world.getMode() == WORLD_MODE_NISHITA;
    out["can_undo"] = session.undo.has_value();
    out["presets"] = {"clear", "golden_hour", "scattered", "misty_valley",
                      "overcast", "rainy", "snow", "storm", "clear_night"};
    out["warning"] = session.warning;
    out["saved_quality"] = preference.contains("quality") && preference["quality"].is_string()
        ? preference["quality"].get<std::string>() : "scene";
    return out;
}
#ifndef RT_PLAYER
#include "../Atmosphere/StudioAtmosphere.inl"
#endif
} // namespace AppRuntime
