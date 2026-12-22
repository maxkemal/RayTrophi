/*
* Material, world, terrain and water keys on scene.timeline.
*
* These keys could only be authored from their panels, so playback of them could
* not be tested from outside. This file writes the same Keyframe fields the
* panels write and TimelineWidget::applyKeyframesAtPlayhead reads; it owns no
* state. STUDIO ONLY: the Player has neither the timeline panel nor the V3 water
* manager.
*/
#include "Api/RtApiAnimation.h"
#include "Api/RtApiScene.h"

#include "RtApiInternal.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "Atmosphere/AtmosphereClimate.h"
#include "Atmosphere/AtmosphereClouds.h"
#include "KeyframeSystem.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "ProjectManager.h"
#include "Renderer.h"
#include "TerrainManager.h"
#include "Water/WaterWorld.h"
#include "WaterSystem.h"
#include "json.hpp"

namespace rtapi {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kDegPerRad = 180.0f / 3.14159265f;   // the constant WaterManager uses
const char* const kWorldTrack = "World";

enum class KeyKind { Material, World, Terrain, Water };

struct KindName { KeyKind kind; const char* name; };
constexpr KindName kKinds[] = {
    {KeyKind::Material, "material"}, {KeyKind::World, "world"},
    {KeyKind::Terrain, "terrain"},   {KeyKind::Water, "water"}};

const char* kindName(KeyKind kind) {
    for (const KindName& k : kKinds) if (k.kind == kind) return k.name;
    return "";
}

Result parseKind(const std::string& name, KeyKind& out) {
    for (const KindName& k : kKinds) {
        if (name == k.name) { out = k.kind; return Result::success(); }
    }
    return Result::fail("unknown key kind '" + name + "' (expected material|world|terrain|water)");
}

bool& kindFlag(Keyframe& key, KeyKind kind) {
    switch (kind) {
        case KeyKind::Material: return key.has_material;
        case KeyKind::World:    return key.has_world;
        case KeyKind::Terrain:  return key.has_terrain;
        case KeyKind::Water:    return key.has_water;
    }
    return key.has_material;
}

bool hasKind(const Keyframe& key, KeyKind kind) { return kindFlag(const_cast<Keyframe&>(key), kind); }

bool hasAnyKind(const Keyframe& k) {
    return k.has_transform || k.has_material || k.has_light || k.has_camera || k.has_world ||
           k.has_terrain || k.has_water || k.has_emitter || k.has_anim_graph || k.has_spline;
}

// ── Property tables ─────────────────────────────────────────────────────
struct MaterialField {
    const char* name;
    int channel;            // first CURVE_MAT_* channel
    int components;
    float min, max;
    bool played;            // applyKeyframesAtPlayhead writes it to the live material
};
const MaterialField kMaterialFields[] = {
    {"base_color",        CURVE_MAT_ALBEDO_R,          3, 0.0f, kInf, true},
    {"opacity",           CURVE_MAT_OPACITY,           1, 0.0f, 1.0f, true},
    {"roughness",         CURVE_MAT_ROUGHNESS,         1, 0.0f, 1.0f, true},
    {"metallic",          CURVE_MAT_METALLIC,          1, 0.0f, 1.0f, true},
    {"transmission",      CURVE_MAT_TRANSMISSION,      1, 0.0f, 1.0f, true},
    {"ior",               CURVE_MAT_IOR,               1, 1.0f, 10.0f, true},
    {"emission",          CURVE_MAT_EMISSION_R,        3, 0.0f, kInf, true},
    // Stored in the key, but playback leaves the live material's value alone.
    {"clearcoat",         CURVE_MAT_CLEARCOAT,         1, 0.0f, 1.0f, false},
    {"normal_strength",   CURVE_MAT_NORMAL_STRENGTH,   1, 0.0f, kInf, false},
    {"emission_strength", CURVE_MAT_EMISSION_STRENGTH, 1, 0.0f, kInf, false},
};

struct WorldField {
    const char* name;
    const char* group;      // properties sharing one key flag
    bool WorldKeyframe::*flag;
    float WorldKeyframe::*number;
    int WorldKeyframe::*integer;
    Vec3 WorldKeyframe::*vector;
    float min, max;
};
#define RT_WF(name, group, flag, lo, hi) {#name, group, &WorldKeyframe::flag, &WorldKeyframe::name, nullptr, nullptr, lo, hi}
#define RT_WI(name, group, flag, lo, hi) {#name, group, &WorldKeyframe::flag, nullptr, &WorldKeyframe::name, nullptr, lo, hi}
#define RT_WV(name, group, flag, lo, hi) {#name, group, &WorldKeyframe::flag, nullptr, nullptr, &WorldKeyframe::name, lo, hi}
const WorldField kWorldFields[] = {
    RT_WV(background_color, "background_color", has_background_color, 0.0f, kInf),
    RT_WF(background_strength, "background_strength", has_background_strength, 0.0f, kInf),
    RT_WF(hdri_rotation, "hdri_rotation", has_hdri_rotation, -kInf, kInf),
    RT_WF(sun_elevation, "sun_elevation", has_sun_elevation, -90.0f, 90.0f),
    RT_WF(sun_azimuth, "sun_azimuth", has_sun_azimuth, -kInf, kInf),
    RT_WF(sun_intensity, "sun_intensity", has_sun_intensity, 0.0f, kInf),
    RT_WF(sun_size, "sun_size", has_sun_size, 0.0f, kInf),
    RT_WF(atmosphere_intensity, "atmosphere_intensity", has_atmosphere_intensity, 0.0f, kInf),
    RT_WF(air_density, "air_density", has_air_density, 0.0f, kInf),
    RT_WF(dust_density, "dust_density", has_dust_density, 0.0f, kInf),
    RT_WF(ozone_density, "ozone_density", has_ozone_density, 0.0f, kInf),
    RT_WF(ozone_absorption_scale, "ozone_absorption_scale", has_ozone_absorption_scale, 0.0f, kInf),
    RT_WF(altitude, "altitude", has_altitude, -kInf, kInf),
    RT_WF(mie_anisotropy, "mie_anisotropy", has_mie_anisotropy, -0.999f, 0.999f),
    RT_WI(fog_enabled, "fog", has_fog, 0.0f, 1.0f),
    RT_WF(fog_density, "fog_params", has_fog_params, 0.0f, kInf),
    RT_WF(fog_height, "fog_params", has_fog_params, -kInf, kInf),
    RT_WF(fog_falloff, "fog_params", has_fog_params, 0.0f, kInf),
    RT_WF(fog_distance, "fog_params", has_fog_params, 0.0f, kInf),
    RT_WV(fog_albedo, "fog_params", has_fog_params, 0.0f, 1.0f),
    RT_WF(fog_anisotropy, "fog_params", has_fog_params, -0.95f, 0.95f),
    RT_WI(godrays_enabled, "godrays", has_godrays, 0.0f, 1.0f),
    RT_WF(godrays_intensity, "godrays_params", has_godrays_params, 0.0f, kInf),
    RT_WF(godrays_density, "godrays_params", has_godrays_params, 0.0f, kInf),
    RT_WI(godrays_samples, "godrays_params", has_godrays_params, 1.0f, 1024.0f),
    RT_WI(multi_scatter_enabled, "multi_scatter", has_multi_scatter, 0.0f, 1.0f),
    RT_WF(multi_scatter_factor, "multi_scatter", has_multi_scatter, 0.0f, kInf),
    RT_WI(aerial_perspective, "aerial_perspective", has_aerial_perspective, 0.0f, 1.0f),
    RT_WI(env_overlay_enabled, "overlay", has_overlay, 0.0f, 1.0f),
    RT_WF(env_overlay_intensity, "overlay_params", has_overlay_params, 0.0f, kInf),
    RT_WF(env_overlay_rotation, "overlay_params", has_overlay_params, -kInf, kInf),
    RT_WI(env_overlay_blend_mode, "overlay_params", has_overlay_params, 0.0f, 3.0f),
    RT_WI(weather_enabled, "weather", has_weather_params, 0.0f, 1.0f),
    RT_WI(weather_type, "weather", has_weather_params, 0.0f, 3.0f),
    RT_WF(weather_intensity, "weather", has_weather_params, 0.0f, 1.0f),
    RT_WF(weather_density, "weather", has_weather_params, 0.0f, 1.0f),
    RT_WF(weather_precipitation_scale, "weather", has_weather_params, 0.0f, kInf),
    RT_WF(weather_surface_wetness, "weather", has_weather_params, 0.0f, kInf),
    RT_WF(weather_surface_accumulation, "weather", has_weather_params, 0.0f, kInf),
    RT_WF(weather_surface_settling, "weather", has_weather_params, 0.0f, kInf),
    RT_WF(weather_surface_height, "weather", has_weather_params, 0.0f, kInf),
    RT_WI(weather_surface_response_enabled, "weather", has_weather_params, 0.0f, 1.0f),
    // Ranges of the climate block: atmosphere::validateClimate.
    RT_WF(climate_temperature_k, "climate", has_climate, -kInf, kInf),
    RT_WF(climate_lapse_rate_k_per_m, "climate", has_climate, -kInf, kInf),
    RT_WF(climate_relative_humidity, "climate", has_climate, -kInf, kInf),
    RT_WF(climate_pressure_pa, "climate", has_climate, -kInf, kInf),
    RT_WV(climate_wind_direction, "climate", has_climate, -kInf, kInf),
    RT_WF(climate_wind_speed_mps, "climate", has_climate, -kInf, kInf),
};
#undef RT_WF
#undef RT_WI
#undef RT_WV
const char* const kCloudsGroup = "clouds";   // keyed as one state, no single values

struct WaterField {
    const char* name;
    bool WaterKeyframe::*flag;
    float WaterKeyframe::*number;
    float min, max;
};
#define RT_WATER(name, lo, hi) {#name, &WaterKeyframe::has_##name, &WaterKeyframe::name, lo, hi}
const WaterField kWaterFields[] = {
    RT_WATER(wave_height, 0.0f, kInf),
    RT_WATER(wave_scale, 0.001f, kInf),
    RT_WATER(wind_direction, -kInf, kInf),
    RT_WATER(choppiness, 0.0f, kInf),
    RT_WATER(geo_speed, 0.0f, kInf),
    RT_WATER(alignment, 0.0f, 1.0f),
    RT_WATER(damping, 0.0f, 1.0f),
    RT_WATER(swell_amplitude, 0.0f, kInf),
    RT_WATER(sharpening, 0.0f, 1.0f),
    RT_WATER(detail_strength, 0.0f, kInf),
    RT_WATER(fft_wind_speed, 0.0f, kInf),
    RT_WATER(fft_wind_direction, -kInf, kInf),
    RT_WATER(fft_amplitude, 0.0f, kInf),
    RT_WATER(fft_choppiness, 0.0f, kInf),
    RT_WATER(fft_time_scale, 0.0f, kInf),
    RT_WATER(fft_ocean_size, 0.001f, kInf),
};
#undef RT_WATER

// ── Helpers ─────────────────────────────────────────────────────────────
Result unknownProperty(KeyKind kind, const std::string& name) {
    return Result::fail(std::string("unknown ") + kindName(kind) + " key property '" + name +
                        "'; anim.list_keyable lists them");
}

Result checkValue(const PropertyKeyValue& v, int components, float lo, float hi, bool integer) {
    if (static_cast<int>(v.value.size()) != components)
        return Result::fail(v.property + " expects " + (components == 3 ? "three numbers" : "one number"));
    for (float x : v.value) {
        if (!std::isfinite(x)) return Result::fail(v.property + " must be finite");
        if (x < lo || x > hi)
            return Result::fail(v.property + " is out of range [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
        if (integer && x != std::floor(x)) return Result::fail(v.property + " must be a whole number");
    }
    return Result::success();
}

WaterSurface* findV3Surface(const std::string& key) {
    auto& manager = WaterManager::getInstance();
    if (key.empty()) return nullptr;
    if (WaterSurface* named = manager.getWaterSurfaceByNodeName(key)) return named;
    for (auto& surface : manager.getWaterSurfaces()) {
        const std::string id = std::to_string(surface.id);
        if (key == id || key == "Water_" + id) return &surface;
    }
    return nullptr;
}

// Lists and removals also work on a track whose object is gone.
std::string trackName(KeyKind kind, const std::string& target) {
    if (kind == KeyKind::World) return kWorldTrack;
    if (kind == KeyKind::Water) {
        if (const WaterSurface* surface = findV3Surface(target)) return "Water_" + std::to_string(surface->id);
    }
    return target;
}

const Keyframe* keyAt(const std::string& track, int frame) {
    const auto& tracks = g_ctx->scene.timeline.tracks;
    const auto it = tracks.find(track);
    return it == tracks.end() ? nullptr : it->second.getKeyframeAt(frame);
}

// The timeline applies ONLY terrain data on a track whose first key has terrain
// data, so mixing the two would leave the other keys silently unplayed.
Result checkTerrainSharing(const std::string& track, KeyKind kind) {
    const auto& tracks = g_ctx->scene.timeline.tracks;
    const auto it = tracks.find(track);
    if (it == tracks.end()) return Result::success();
    for (const Keyframe& key : it->second.keyframes) {
        const bool clash = kind == KeyKind::Terrain
            ? (key.has_transform || key.has_material || key.has_light || key.has_camera || key.has_world)
            : key.has_terrain;
        if (clash)
            return Result::fail("track '" + track + "' would mix terrain keys with other keys; "
                                "the timeline plays only the terrain part of such a track");
    }
    return Result::success();
}

// ── Material ────────────────────────────────────────────────────────────
Result findKeyMaterial(const PropertyKeyRequest& request, uint16_t& out_id, PrincipledBSDF*& out) {
    if (!objectExists(request.target)) return Result::fail("object not found: " + request.target);
    const std::vector<uint16_t> ids = objectMaterialIds(*g_ctx, request.target);
    if (ids.empty()) return Result::fail("object has no material: " + request.target);
    auto& manager = MaterialManager::getInstance();
    out_id = ids.front();
    if (!request.material.empty()) {
        out_id = manager.getMaterialID(request.material);
        if (std::find(ids.begin(), ids.end(), out_id) == ids.end())
            return Result::fail("material '" + request.material + "' is not on object " + request.target);
    }
    out = dynamic_cast<PrincipledBSDF*>(manager.getMaterial(out_id));
    if (!out) return Result::fail("material keys need a Principled BSDF material: " + manager.getMaterialName(out_id));
    // Playback skips a material without its GPU record.
    if (!out->gpuMaterial)
        return Result::fail("material has no GPU record yet: " + manager.getMaterialName(out_id));
    return Result::success();
}

// Read from the BSDF, not from GpuMaterial: playback writes these values back to
// the BSDF, and GpuMaterial::emission already includes the emission strength.
void captureMaterial(const PrincipledBSDF& m, MaterialKeyframe& key) {
    key = MaterialKeyframe(*m.gpuMaterial);
    key.albedo = m.albedoProperty.color;
    key.opacity = m.opacityProperty.alpha;
    key.roughness = m.getScalarRoughness();
    key.metallic = m.getScalarMetallic();
    key.transmission = m.transmission;
    key.ior = m.ior;
    key.emission = m.emissionProperty.color;
    key.clearcoat = m.getClearcoat();
    key.normal_strength = m.get_normal_strength();
    key.emission_strength = m.emissionProperty.intensity;
}

const MaterialField* findMaterialField(const std::string& name) {
    for (const MaterialField& f : kMaterialFields) if (name == f.name) return &f;
    return nullptr;
}

Result fillMaterialKey(const PropertyKeyRequest& request, const Keyframe* existing, Keyframe& key) {
    uint16_t id = 0;
    PrincipledBSDF* material = nullptr;
    if (Result r = findKeyMaterial(request, id, material); !r) return r;

    // One track blends its keys channel by channel without looking at the material id.
    const auto& tracks = g_ctx->scene.timeline.tracks;
    if (const auto it = tracks.find(request.target); it != tracks.end()) {
        for (const Keyframe& other : it->second.keyframes) {
            if (other.has_material && other.material.material_id != id)
                return Result::fail("object '" + request.target + "' already has keys for material '" +
                                    MaterialManager::getInstance().getMaterialName(other.material.material_id) +
                                    "'; one object can animate one material");
        }
    }

    MaterialKeyframe live;
    captureMaterial(*material, live);
    // Playback writes every channel, so a key always holds all of them; an unkeyed
    // one would be reset to the MaterialKeyframe default.
    if (existing && existing->has_material) key.material = existing->material;
    else key.material = live;
    for (int ch = 0; ch < CURVE_MAT_CHANNEL_COUNT; ++ch) {
        if (!key.material.channelKeyed(ch)) key.material.setChannelValue(ch, live.channelValue(ch));
        key.material.setChannelKeyed(ch, true);
    }
    const bool everything = request.properties.empty() && request.values.empty();
    for (const MaterialField& f : kMaterialFields) {
        if (!everything && std::find(request.properties.begin(), request.properties.end(), f.name) == request.properties.end())
            continue;
        for (int c = 0; c < f.components; ++c)
            key.material.setChannelValue(f.channel + c, live.channelValue(f.channel + c));
    }
    for (const std::string& name : request.properties)
        if (!findMaterialField(name)) return unknownProperty(KeyKind::Material, name);
    for (const PropertyKeyValue& v : request.values) {
        const MaterialField* f = findMaterialField(v.property);
        if (!f) return unknownProperty(KeyKind::Material, v.property);
        if (!f->played)
            return Result::fail(v.property + " cannot take a value: the key stores it but playback does not apply it");
        if (Result r = checkValue(v, f->components, f->min, f->max, false); !r) return r;
        for (int c = 0; c < f->components; ++c) key.material.setChannelValue(f->channel + c, v.value[c]);
    }
    key.material.refreshCompoundFlags();
    key.material.material_id = id;
    key.has_material = true;
    return Result::success();
}

// ── World ───────────────────────────────────────────────────────────────
WorldKeyframe captureWorld() {
    const World& world = g_ctx->renderer.world;
    const NishitaSkyParams sky = world.getNishitaParams();
    const AtmosphereAdvanced advanced = world.getAdvancedParams();
    const WeatherParams weather = world.getWeatherParams();
    const atmosphere::ClimateState& climate = world.getClimate();   // authority, not the packet
    WorldKeyframe k;
    k.background_color = world.getColor();
    k.background_strength = world.getColorIntensity();
    k.hdri_rotation = world.getHDRIRotation();
    k.sun_elevation = sky.sun_elevation;
    k.sun_azimuth = sky.sun_azimuth;
    k.sun_intensity = sky.sun_intensity;
    k.sun_size = sky.sun_size;
    k.atmosphere_intensity = sky.atmosphere_intensity;
    k.air_density = sky.air_density;
    k.dust_density = sky.dust_density;
    k.ozone_density = sky.ozone_density;
    k.ozone_absorption_scale = sky.ozone_absorption_scale;
    k.altitude = sky.altitude;
    k.mie_anisotropy = sky.mie_anisotropy;
    k.fog_enabled = sky.fog_enabled;
    k.fog_density = sky.fog_density;
    k.fog_height = sky.fog_height;
    k.fog_falloff = sky.fog_falloff;
    k.fog_distance = sky.fog_distance;
    k.fog_albedo = Vec3(sky.fog_albedo.x, sky.fog_albedo.y, sky.fog_albedo.z);
    k.fog_anisotropy = sky.fog_anisotropy;
    k.godrays_enabled = sky.godrays_enabled;
    k.godrays_intensity = sky.godrays_intensity;
    k.godrays_density = sky.godrays_density;
    k.godrays_samples = sky.godrays_samples;
    k.multi_scatter_enabled = advanced.multi_scatter_enabled;
    k.multi_scatter_factor = advanced.multi_scatter_factor;
    k.aerial_perspective = advanced.aerial_perspective;
    k.env_overlay_enabled = advanced.env_overlay_enabled;
    k.env_overlay_intensity = advanced.env_overlay_intensity;
    k.env_overlay_rotation = advanced.env_overlay_rotation;
    k.env_overlay_blend_mode = advanced.env_overlay_blend_mode;
    k.weather_enabled = weather.enabled;
    k.weather_type = weather.type;
    k.weather_intensity = weather.intensity;
    k.weather_density = weather.density;
    k.weather_precipitation_scale = weather.precipitation_scale;
    k.weather_surface_wetness = weather.surface_wetness_output;
    k.weather_surface_accumulation = weather.surface_accumulation_output;
    k.weather_surface_settling = weather.surface_settling_output;
    k.weather_surface_height = weather.surface_height_output;
    k.weather_surface_response_enabled = weather.surface_response_enabled;
    k.climate_temperature_k = climate.surface_temperature_k;
    k.climate_lapse_rate_k_per_m = climate.lapse_rate_k_per_m;
    k.climate_relative_humidity = climate.surface_relative_humidity;
    k.climate_pressure_pa = climate.surface_pressure_pa;
    k.climate_wind_direction = climate.wind_direction;
    k.climate_wind_speed_mps = climate.wind_speed_mps;
    k.clouds = world.getClouds();
    return k;
}

// Copies the live values of every property matching `name` (property or group)
// and marks them keyed. The whole key flag is copied, never half a group.
bool keyWorldGroup(const std::string& name, const WorldKeyframe& live, WorldKeyframe& key) {
    if (name == kCloudsGroup) {
        key.clouds = live.clouds;
        key.has_clouds = true;
        return true;
    }
    bool WorldKeyframe::*flag = nullptr;
    for (const WorldField& f : kWorldFields) if (name == f.name || name == f.group) { flag = f.flag; break; }
    if (!flag) return false;
    for (const WorldField& f : kWorldFields) {
        if (f.flag != flag) continue;
        if (f.number) key.*f.number = live.*f.number;
        if (f.integer) key.*f.integer = live.*f.integer;
        if (f.vector) key.*f.vector = live.*f.vector;
    }
    key.*flag = true;
    return true;
}

bool worldHasAny(const WorldKeyframe& w) {
    if (w.has_clouds) return true;
    for (const WorldField& f : kWorldFields) if (w.*f.flag) return true;
    return false;
}

Result fillWorldKey(const PropertyKeyRequest& request, const Keyframe* existing, Keyframe& key) {
    if (request.properties.empty() && request.values.empty())
        return Result::fail("a world key must name its properties; anim.list_keyable lists them");
    const WorldKeyframe live = captureWorld();
    key.world = existing && existing->has_world ? existing->world : WorldKeyframe{};
    for (const std::string& name : request.properties)
        if (!keyWorldGroup(name, live, key.world)) return unknownProperty(KeyKind::World, name);
    for (const PropertyKeyValue& v : request.values) {
        const WorldField* field = nullptr;
        for (const WorldField& f : kWorldFields) if (v.property == f.name) { field = &f; break; }
        if (!field) {
            if (v.property == kCloudsGroup)
                return Result::fail("clouds cannot take a value: set them with world.set_clouds, then key 'clouds'");
            return unknownProperty(KeyKind::World, v.property);
        }
        if (Result r = checkValue(v, field->vector ? 3 : 1, field->min, field->max, field->integer != nullptr); !r) return r;
        if (!(key.world.*field->flag)) keyWorldGroup(field->group, live, key.world);
        if (field->number) key.world.*field->number = v.value[0];
        if (field->integer) key.world.*field->integer = static_cast<int>(v.value[0]);
        if (field->vector) key.world.*field->vector = Vec3(v.value[0], v.value[1], v.value[2]);
    }
    // Playback only logs a rejected climate, so refuse it here.
    if (key.world.has_climate) {
        const WorldKeyframe& w = key.world;
        const atmosphere::ClimateState climate = atmosphere::climateFromKeyed(
            g_ctx->renderer.world.getClimate(), w.climate_temperature_k, w.climate_lapse_rate_k_per_m,
            w.climate_relative_humidity, w.climate_pressure_pa, w.climate_wind_direction, w.climate_wind_speed_mps);
        std::string error;
        if (!atmosphere::validateClimate(climate, &error)) return Result::fail("invalid climate key: " + error);
    }
    key.has_world = true;
    return Result::success();
}

// ── Terrain ─────────────────────────────────────────────────────────────
Result fillTerrainKey(const PropertyKeyRequest& request, Keyframe& key) {
    if (!request.properties.empty() || !request.values.empty())
        return Result::fail("a terrain key is the whole height field; it takes no properties or values");
    TerrainObject* terrain = TerrainManager::getInstance().getTerrainByName(request.target);
    if (!terrain || request.target.empty()) return Result::fail("terrain not found: " + request.target);
    if (terrain->heightmap.data.empty()) return Result::fail("terrain has no height field: " + request.target);
    ObjectAnimationTrack captured;
    TerrainManager::getInstance().captureKeyframeToTrack(terrain, captured, request.frame);
    if (captured.keyframes.empty()) return Result::fail("terrain key could not be captured: " + request.target);
    key.terrain = std::move(captured.keyframes.front().terrain);
    key.has_terrain = true;
    return Result::success();
}

// ── Water (V3 surfaces) ─────────────────────────────────────────────────
WaterKeyframe captureWater(const WaterSurface& surface) {
    const WaterWaveParams& p = surface.params;
    WaterKeyframe k;
    k.water_surface_id = surface.id;
    k.wave_height = p.geo_wave_height;
    k.wave_scale = p.geo_wave_scale;
    k.wind_direction = p.geo_swell_direction;
    k.choppiness = p.geo_wave_choppiness;
    k.geo_speed = p.geo_wave_speed;
    k.alignment = p.geo_alignment;
    k.damping = p.geo_damping;
    k.swell_amplitude = p.geo_swell_amplitude;
    k.sharpening = p.geo_sharpening;
    k.detail_strength = p.geo_detail_strength;
    k.fft_wind_speed = p.fft_wind_speed;
    k.fft_wind_direction = p.fft_wind_direction * kDegPerRad;   // keys store degrees
    k.fft_amplitude = p.fft_amplitude;
    k.fft_choppiness = p.fft_choppiness;
    k.fft_time_scale = p.fft_time_scale;
    k.fft_ocean_size = p.fft_ocean_size;
    return k;
}

const WaterField* findWaterField(const std::string& name) {
    for (const WaterField& f : kWaterFields) if (name == f.name) return &f;
    return nullptr;
}

bool waterHasAny(const WaterKeyframe& w) {
    for (const WaterField& f : kWaterFields) if (w.*f.flag) return true;
    return false;
}

Result fillWaterKey(const PropertyKeyRequest& request, const Keyframe* existing, Keyframe& key) {
    const WaterSurface* surface = findV3Surface(request.target);
    if (!surface) {
        if (Water::WaterWorld::global().findBodyByName(request.target))
            return Result::fail("'" + request.target + "' is a Water V4 body; timeline water keys drive V3 surfaces only");
        return Result::fail("water surface not found: " + request.target);
    }
    const WaterKeyframe live = captureWater(*surface);
    if (existing && existing->has_water) key.water = existing->water;
    key.water.water_surface_id = surface->id;
    const bool everything = request.properties.empty() && request.values.empty();
    for (const WaterField& f : kWaterFields) {
        // Same rule as WaterManager::captureKeyframeToTrack: FFT only where it runs.
        const bool fft = std::string(f.name).rfind("fft_", 0) == 0;
        const bool wanted = everything ? (!fft || surface->params.use_fft_ocean)
            : std::find(request.properties.begin(), request.properties.end(), f.name) != request.properties.end();
        if (!wanted) continue;
        key.water.*f.number = live.*f.number;
        key.water.*f.flag = true;
    }
    for (const std::string& name : request.properties)
        if (!findWaterField(name)) return unknownProperty(KeyKind::Water, name);
    for (const PropertyKeyValue& v : request.values) {
        const WaterField* f = findWaterField(v.property);
        if (!f) return unknownProperty(KeyKind::Water, v.property);
        if (Result r = checkValue(v, 1, f->min, f->max, false); !r) return r;
        key.water.*f->number = v.value[0];
        key.water.*f->flag = true;
    }
    key.has_water = true;
    return Result::success();
}

// ── Reporting ───────────────────────────────────────────────────────────
PropertyKeyInfo describeKey(KeyKind kind, const std::string& track, const Keyframe& key) {
    PropertyKeyInfo info;
    info.kind = kindName(kind);
    info.track = track;
    info.frame = key.frame;
    switch (kind) {
        case KeyKind::Material:
            info.material = MaterialManager::getInstance().getMaterialName(key.material.material_id);
            for (const MaterialField& f : kMaterialFields) {
                PropertyKeyValue v{f.name, {}};
                bool keyed = false;
                for (int c = 0; c < f.components; ++c) {
                    keyed = keyed || key.material.channelKeyed(f.channel + c);
                    v.value.push_back(key.material.channelValue(f.channel + c));
                }
                if (keyed) info.values.push_back(std::move(v));
            }
            break;
        case KeyKind::World:
            for (const WorldField& f : kWorldFields) {
                if (!(key.world.*f.flag)) continue;
                PropertyKeyValue v{f.name, {}};
                if (f.number) v.value = {key.world.*f.number};
                if (f.integer) v.value = {static_cast<float>(key.world.*f.integer)};
                if (f.vector) {
                    const Vec3& c = key.world.*f.vector;
                    v.value = {static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.z)};
                }
                info.values.push_back(std::move(v));
            }
            if (key.world.has_clouds) {
                nlohmann::json clouds;
                atmosphere::cloudsToJson(key.world.clouds, clouds);
                info.clouds_json = clouds.dump();
            }
            break;
        case KeyKind::Terrain: {
            const TerrainKeyframe& t = key.terrain;
            info.width = t.width;
            info.height = t.height;
            info.bytes = t.heightData.size() * sizeof(float) + t.hardnessData.size() * sizeof(float) + t.splatData.size();
            if (!t.heightData.empty()) {
                const auto range = std::minmax_element(t.heightData.begin(), t.heightData.end());
                double sum = 0.0;
                for (float h : t.heightData) sum += h;
                info.height_min = *range.first;
                info.height_max = *range.second;
                info.height_mean = static_cast<float>(sum / static_cast<double>(t.heightData.size()));
            }
            break;
        }
        case KeyKind::Water:
            for (const WaterField& f : kWaterFields)
                if (key.water.*f.flag) info.values.push_back({f.name, {key.water.*f.number}});
            break;
    }
    return info;
}

void timelineChanged() {
    g_ctx->start_render = true;
    ProjectManager::getInstance().markModified();
}

} // namespace

Result listKeyable(std::vector<KeyableInfo>& out) {
    if (!g_ctx) return notBound();
    out.clear();

    KeyableInfo material{"material", {}, {}};
    material.targets = listObjects();
    for (const MaterialField& f : kMaterialFields)
        material.properties.push_back({f.name, f.name, f.components, f.played});
    out.push_back(std::move(material));

    KeyableInfo world{"world", {kWorldTrack}, {}};
    for (const WorldField& f : kWorldFields)
        world.properties.push_back({f.name, f.group, f.vector ? 3 : 1, true});
    world.properties.push_back({kCloudsGroup, kCloudsGroup, 1, false});
    out.push_back(std::move(world));

    KeyableInfo terrain{"terrain", {}, {}};
    for (const auto& t : TerrainManager::getInstance().getTerrains())
        if (!t.name.empty()) terrain.targets.push_back(t.name);
    out.push_back(std::move(terrain));

    KeyableInfo water{"water", {}, {}};
    for (const auto& surface : WaterManager::getInstance().getWaterSurfaces())
        water.targets.push_back(surface.name.empty() ? std::to_string(surface.id) : surface.name);
    for (const WaterField& f : kWaterFields) water.properties.push_back({f.name, f.name, 1, true});
    out.push_back(std::move(water));
    return Result::success();
}

Result insertPropertyKey(const PropertyKeyRequest& request, PropertyKeyInfo& out) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (request.frame < 0) return Result::fail("frame must be non-negative");
    KeyKind kind;
    if (Result r = parseKind(request.kind, kind); !r) return r;
    if (!request.material.empty() && kind != KeyKind::Material)
        return Result::fail("'material' belongs to kind material only");

    const std::string track = trackName(kind, request.target);
    const Keyframe* existing = keyAt(track, request.frame);
    Keyframe key(request.frame);
    Result filled = Result::success();
    switch (kind) {
        case KeyKind::Material: filled = fillMaterialKey(request, existing, key); break;
        case KeyKind::World:    filled = fillWorldKey(request, existing, key); break;
        case KeyKind::Terrain:  filled = fillTerrainKey(request, key); break;
        case KeyKind::Water:    filled = fillWaterKey(request, existing, key); break;
    }
    if (!filled) return filled;
    if (Result r = checkTerrainSharing(track, kind); !r) return r;

    // Merges with a key already at this frame: only the given kind is replaced.
    g_ctx->scene.timeline.insertKeyframe(track, key);
    g_ctx->scene.timeline.tracks[track].object_name = track;
    out = describeKey(kind, track, key);
    timelineChanged();
    return Result::success();
}

Result removePropertyKey(const PropertyKeyRequest& request, bool& out_remaining) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    KeyKind kind;
    if (Result r = parseKind(request.kind, kind); !r) return r;
    if (!request.properties.empty() && (kind == KeyKind::Material || kind == KeyKind::Terrain))
        return Result::fail(std::string("a ") + kindName(kind) + " key can only be removed whole");

    const std::string track = trackName(kind, request.target);
    auto& tracks = g_ctx->scene.timeline.tracks;
    const auto it = tracks.find(track);
    Keyframe* key = it == tracks.end() ? nullptr : it->second.getKeyframeAt(request.frame);
    if (!key || !hasKind(*key, kind))
        return Result::fail(std::string("no ") + kindName(kind) + " key on '" + track + "' at frame " + std::to_string(request.frame));

    out_remaining = false;
    if (!request.properties.empty()) {
        // Edited on copies so an unknown name changes nothing.
        WorldKeyframe world = key->world;
        WaterKeyframe water = key->water;
        for (const std::string& name : request.properties) {
            bool known = false;
            if (kind == KeyKind::World) {
                if (name == kCloudsGroup) { world.has_clouds = false; known = true; }
                for (const WorldField& f : kWorldFields)
                    if (name == f.name || name == f.group) { world.*f.flag = false; known = true; }
            } else if (const WaterField* f = findWaterField(name)) {
                water.*f->flag = false;
                known = true;
            }
            if (!known) return unknownProperty(kind, name);
        }
        key->world = world;
        key->water = water;
        out_remaining = kind == KeyKind::World ? worldHasAny(world) : waterHasAny(water);
    }
    if (!out_remaining) {
        kindFlag(*key, kind) = false;
        if (kind == KeyKind::Terrain) key->terrain = TerrainKeyframe{};   // free the height field
        if (!hasAnyKind(*key)) it->second.removeKeyframe(request.frame);
    }
    if (it->second.keyframes.empty()) tracks.erase(it);
    else it->second.refreshAutoTangents();
    timelineChanged();
    return Result::success();
}

Result listPropertyKeys(const std::string& kind_name, const std::string& target,
                        std::vector<PropertyKeyInfo>& out) {
    if (!g_ctx) return notBound();
    out.clear();
    KeyKind kind;
    if (Result r = parseKind(kind_name, kind); !r) return r;
    const std::string only = target.empty() ? std::string() : trackName(kind, target);
    for (const auto& [name, track] : g_ctx->scene.timeline.tracks) {
        if (!only.empty() && name != only) continue;
        for (const Keyframe& key : track.keyframes)
            if (hasKind(key, kind)) out.push_back(describeKey(kind, name, key));
    }
    return Result::success();
}

} // namespace rtapi
