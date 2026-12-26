#include "Game/GameNpcPerception.h"

#include "Atmosphere/AtmosphereClimate.h"
#include "Atmosphere/AtmosphereLocalWeather.h"
#include "Game/GameNpc.h"
#include "Light.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "../Fauna/FaunaAlerts.h"
#include "../Fauna/FaunaSceneFeed.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace Game {
namespace {

constexpr float kShelterRayHeight = 12.0f;
constexpr double kShelterCachePeriodS = 0.5;
constexpr double kHearingEventCooldownS = 0.75;
constexpr double kSoundRetentionS = 0.35;
constexpr size_t kMaxPendingSounds = 64;

struct ShelterCacheEntry {
    double last_check_s = -1e9;
    Vec3 last_pos{0.0f, 0.0f, 0.0f};
    bool sheltered = false;
};

struct AtmosCacheEntry {
    double last_eval_s = -1e9;
    Vec3 last_pos{0.0f, 0.0f, 0.0f};
    NpcAtmosphereState state;
};

std::mutex g_perception_mutex;
std::unordered_map<std::string, ShelterCacheEntry> g_shelter_cache;
std::unordered_map<std::string, AtmosCacheEntry> g_atmos_cache;
std::unordered_map<std::string, NpcHearingRuntime> g_hearing_cache;
std::vector<NpcSoundStimulus> g_pending_sounds;
std::unordered_map<std::string, double> last_alert_time;

bool checkSheltered(SceneData& scene,
                    const std::string& entity_id,
                    const Vec3& pos,
                    double current_time_s) {
    {
        std::lock_guard<std::mutex> lock(g_perception_mutex);
        auto it = g_shelter_cache.find(entity_id);
        if (it != g_shelter_cache.end()) {
            const float moved = (pos - it->second.last_pos).length();
            if ((current_time_s - it->second.last_check_s) < kShelterCachePeriodS &&
                moved < 1.0f) {
                return it->second.sheltered;
            }
        }
    }

    bool sheltered = false;
    auto* world = scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;
    if (world) {
        RayTrophiSim::JoltIntegration::JoltBodyHandle selfHandle{};
        for (const auto& body : scene.rigid_bodies) {
            if (body.created && body.source_name == entity_id) {
                selfHandle = body.handle;
                break;
            }
        }
        RayTrophiSim::JoltIntegration::RaycastHit hit;
        const Vec3 origin = pos + Vec3(0.0f, 1.5f, 0.0f);
        const Vec3 up(0.0f, 1.0f, 0.0f);
        if (world->raycastIgnoring(origin, up, kShelterRayHeight, selfHandle, hit)) {
            sheltered = true;
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_perception_mutex);
        ShelterCacheEntry& entry = g_shelter_cache[entity_id];
        entry.last_check_s = current_time_s;
        entry.last_pos = pos;
        entry.sheltered = sheltered;
    }
    return sheltered;
}

bool isSoundOccluded(SceneData& scene,
                     const std::string& entity_id,
                     const Vec3& from,
                     const Vec3& to) {
    auto* world = scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;
    if (!world) {
        return false;
    }
    const Vec3 delta = to - from;
    const float dist = delta.length();
    if (dist <= 0.35f) {
        return false;
    }

    RayTrophiSim::JoltIntegration::JoltBodyHandle selfHandle{};
    for (const auto& body : scene.rigid_bodies) {
        if (body.created && body.source_name == entity_id) {
            selfHandle = body.handle;
            break;
        }
    }

    RayTrophiSim::JoltIntegration::RaycastHit hit;
    const Vec3 dir = delta * (1.0f / dist);
    if (!world->raycastIgnoring(from, dir, dist - 0.15f, selfHandle, hit)) {
        return false;
    }
    return true;
}

} // namespace

bool isWorldPointSheltered(SceneData& scene, const Vec3& pos) {
    auto* world = scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;
    if (!world) {
        return false;
    }
    RayTrophiSim::JoltIntegration::RaycastHit hit;
    return world->raycast(pos + Vec3(0.0f, 1.5f, 0.0f), Vec3(0.0f, 1.0f, 0.0f),
                          kShelterRayHeight, hit);
}

NpcAtmosphereState evaluateNpcAtmosphere(SceneData& scene,
                                         const std::string& entity_id,
                                         const Vec3& pos,
                                         double current_time_s,
                                         bool atmosphere_enabled) {
    NpcAtmosphereState state;
    if (!atmosphere_enabled) {
        std::lock_guard<std::mutex> lock(g_perception_mutex);
        auto& entry = g_atmos_cache[entity_id];
        entry.last_eval_s = current_time_s;
        entry.last_pos = pos;
        entry.state = state;
        return state;
    }

    // Throttle full atmosphere + local light evaluation to ~2 Hz per NPC (unless moved > 2 m)
    // so 60 Hz Full-tier ticks do not burn CPU re-evaluating slowly changing weather/lights.
    {
        std::lock_guard<std::mutex> lock(g_perception_mutex);
        const auto it = g_atmos_cache.find(entity_id);
        if (it != g_atmos_cache.end() &&
            (current_time_s - it->second.last_eval_s) < kShelterCachePeriodS &&
            (pos - it->second.last_pos).length_squared() < 4.0f) {
            return it->second.state;
        }
    }

    state.sheltered = checkSheltered(scene, entity_id, pos, current_time_s);

    const auto ambSnap = atmosphere::ambientSnapshot();
    const auto derived = atmosphere::deriveWeather(ambSnap.climate, ambSnap.altitude_offset_m);
    const auto sample = atmosphere::sampleAmbient(pos);

    state.precip_mm_h = (std::max)(0.0f, derived.precipitation_mm_h);
    state.snow = derived.snow;
    state.storm_intensity = std::clamp(derived.storm_intensity, 0.0f, 1.0f);
    state.temperature_c = sample.temperature_k - atmosphere::kKelvinOffset;
    state.wind_mps = sample.wind_mps.length();
    state.hail = (!state.snow) &&
                 (state.storm_intensity >= 0.45f) &&
                 (state.precip_mm_h >= 6.0f) &&
                 (ambSnap.climate.instability >= 0.60f) &&
                 (state.temperature_c <= 14.0f);

    const auto fogMap = atmosphere::localFogMapSnapshot();
    if (fogMap) {
        state.night_factor = std::clamp(fogMap->drivers.night, 0.0f, 1.0f);
        if (fogMap->active) {
            atmosphere::LocalFogTexel texel;
            if (fogMap->sample(pos.x, pos.z, texel)) {
                state.fog_extinction = (std::max)(
                    0.0f, atmosphere::localFogExtinctionAt(texel, pos.y + 1.4f));
            }
        }
    }

    // Local illumination: combines sky daylight (1 - night_factor) with nearby active lights
    // so lit rooms and streetlamps behave as bright while unlit night/interiors are dark.
    float local_light = 0.0f;
    for (const auto& light : scene.lights) {
        if (!light || light->intensity <= 0.05f || light->type() == LightType::Directional) {
            continue;
        }
        const float dist_sq = (light->position - (pos + Vec3(0.0f, 1.2f, 0.0f))).length_squared();
        const float range = light->influence_range > 0.5f ? light->influence_range : 14.0f;
        if (dist_sq >= range * range) {
            continue;
        }
        const float falloff = 1.0f - std::sqrt(dist_sq) / range;
        const float contrib = std::clamp(falloff * falloff * (light->intensity / 10.0f), 0.0f, 0.85f);
        local_light = (std::max)(local_light, contrib);
    }
    const float sky_light = state.sheltered
        ? (1.0f - state.night_factor) * 0.45f
        : (1.0f - state.night_factor);
    state.daylight = std::clamp((std::max)(sky_light, local_light), 0.0f, 1.0f);

    // Effective optical extinction (1/m): local fog + outdoor precipitation.
    float precipExt = 0.0f;
    if (!state.sheltered) {
        const float rateCoeff = state.snow ? 0.0045f : (state.hail ? 0.0038f : 0.0020f);
        precipExt = state.precip_mm_h * rateCoeff + state.storm_intensity * 0.015f;
    }
    const float totalExt = state.fog_extinction + precipExt;

    // Beer-Lambert transmittance over a 15m reference sight distance, plus darkness darkening.
    float visScale = std::exp(-totalExt * 15.0f);
    const float darkness = 1.0f - state.daylight;
    if (darkness > 0.05f) {
        visScale *= (1.0f - 0.38f * darkness);
    }
    state.sight_scale = std::clamp(visScale, 0.22f, 1.0f);

    // Shelter urgency (0..1) from rain, storm, snow, hail, freezing cold, or extreme heat.
    const float rain_drive = std::clamp((state.precip_mm_h - 1.5f) / 14.0f, 0.0f, 1.0f);
    const float storm_drive = std::clamp((state.storm_intensity - 0.2f) / 0.6f, 0.0f, 1.0f);
    const float wind_drive = std::clamp((state.wind_mps - 9.0f) / 16.0f, 0.0f, 1.0f);
    const float hail_drive = state.hail ? 1.0f : 0.0f;
    const float cold_drive = std::clamp((2.0f - state.temperature_c) / 14.0f, 0.0f, 0.85f);
    const float heat_drive = (state.daylight > 0.5f)
        ? std::clamp((state.temperature_c - 32.0f) / 12.0f, 0.0f, 0.75f)
        : 0.0f;
    state.shelter_urgency = std::clamp(
        (std::max)({rain_drive, storm_drive, wind_drive * 0.85f, hail_drive, cold_drive, heat_drive}),
        0.0f, 1.0f);

    // Behavioral regime & patrol dwell multiplier.
    if (state.hail) {
        state.weather_behavior = state.sheltered ? "hail_cover" : "seek_shelter";
        state.dwell_scale = state.sheltered ? 4.2f : 0.2f;
    } else if (state.storm_intensity >= 0.45f || wind_drive >= 0.65f) {
        state.weather_behavior = state.sheltered ? "storm_cover" : "seek_shelter";
        state.dwell_scale = state.sheltered ? 3.5f : 0.25f;
    } else if (state.snow && state.precip_mm_h >= 1.5f) {
        state.weather_behavior = state.sheltered ? "shelter_hold" : "seek_shelter";
        state.dwell_scale = state.sheltered ? 2.8f : 0.45f;
    } else if (rain_drive >= 0.25f) {
        state.weather_behavior = state.sheltered ? "shelter_hold" : "seek_shelter";
        state.dwell_scale = state.sheltered ? (2.0f + 1.8f * rain_drive) : 0.35f;
    } else if (cold_drive >= 0.35f) {
        state.weather_behavior = state.sheltered ? "cold_huddle" : "seek_shelter";
        state.dwell_scale = state.sheltered ? 2.4f : 0.55f;
    } else if (heat_drive >= 0.35f) {
        state.weather_behavior = state.sheltered ? "heat_shade" : "seek_shelter";
        state.dwell_scale = state.sheltered ? 2.0f : 0.55f;
    } else if (state.daylight < 0.35f) {
        state.weather_behavior = "cautious_dark";
        state.dwell_scale = 1.55f;
    } else {
        state.weather_behavior = "normal";
        state.dwell_scale = 1.0f;
    }

    // Outdoor wind, precipitation, hail, temperature, and darkness modulate speed & steadiness.
    const float dark_speed_scale = (state.daylight < 0.35f) ? 0.85f : 1.0f;
    const float cold_speed_penalty = 0.12f * cold_drive;
    if (!state.sheltered) {
        const float windExcess = (std::max)(0.0f, state.wind_mps - 6.0f);
        const float windNorm = std::clamp(windExcess / 24.0f, 0.0f, 1.0f);
        const float precipNorm = std::clamp(state.precip_mm_h / 25.0f, 0.0f, 1.0f);
        const float snowPenalty = state.snow ? 0.12f * precipNorm : 0.0f;
        const float hailPenalty = state.hail ? 0.15f : 0.0f;
        // Hurry slightly when seeking shelter from heavy rain/hail, unless deep snow/gale slows us.
        const float hurryBoost = (state.weather_behavior == "seek_shelter" && !state.snow) ? 1.12f : 1.0f;

        state.speed_scale = std::clamp(
            (1.0f - 0.18f * windNorm - 0.10f * precipNorm - snowPenalty - hailPenalty - cold_speed_penalty) *
                dark_speed_scale * hurryBoost,
            0.60f, 1.15f);
        state.spread_add_deg = std::clamp(
            2.8f * windNorm + 1.5f * precipNorm + (state.hail ? 1.2f : 0.0f) +
                (1.0f - state.sight_scale) * 1.2f,
            0.0f, 5.0f);
        state.aim_time_scale = std::clamp(
            1.0f + 0.25f * windNorm + 0.20f * (1.0f - state.sight_scale),
            1.0f, 1.50f);
    } else {
        state.speed_scale = std::clamp((1.0f - 0.05f * cold_drive) * dark_speed_scale, 0.78f, 1.0f);
        state.spread_add_deg = (1.0f - state.sight_scale) * 0.8f;
        state.aim_time_scale = 1.0f + 0.12f * (1.0f - state.sight_scale);
    }

    // Ambient weather noise floor masks quiet sounds (dampened indoors).
    const float rawNoise = std::clamp(
        std::clamp(state.wind_mps / 25.0f, 0.0f, 1.0f) * 0.45f +
        std::clamp(state.precip_mm_h / 20.0f, 0.0f, 1.0f) * 0.40f +
        std::clamp(derived.storm_intensity, 0.0f, 1.0f) * 0.35f,
        0.0f, 1.0f);
    state.ambient_noise = state.sheltered ? (rawNoise * 0.40f) : rawNoise;

    {
        std::lock_guard<std::mutex> lock(g_perception_mutex);
        auto& entry = g_atmos_cache[entity_id];
        entry.last_eval_s = current_time_s;
        entry.last_pos = pos;
        entry.state = state;
    }
    return state;
}

NpcAtmosphereState cachedNpcAtmosphere(const std::string& entity_id) {
    std::lock_guard<std::mutex> lock(g_perception_mutex);
    const auto it = g_atmos_cache.find(entity_id);
    return it != g_atmos_cache.end() ? it->second.state : NpcAtmosphereState{};
}

void observeNpcSoundEvent(const Event& event) {
    NpcSoundStimulus stim;
    stim.position = Vec3(event.position[0], event.position[1], event.position[2]);
    stim.time_s = event.time_s;
    stim.source_entity = event.target;

    if (event.type == "character.fire") {
        stim.radius_m = 60.0f;
        stim.loudness = 1.0f;
        stim.category = "gunshot";
        stim.source_entity = event.target.empty() ? "player" : event.target;
    } else if (event.type == "npc.fired") {
        stim.radius_m = 52.0f;
        stim.loudness = 0.95f;
        stim.category = "gunshot";
    } else if (event.type == "fracture.broken") {
        stim.radius_m = 20.0f;
        stim.loudness = 0.85f;
        stim.category = "impact";
    } else if (event.type == "physics.impact") {
        const float mag = std::fabs(event.value);
        if (mag < 0.8f) {
            return;
        }
        stim.radius_m = std::clamp(4.0f + mag * 1.5f, 4.0f, 18.0f);
        stim.loudness = std::clamp(0.25f + mag * 0.08f, 0.25f, 0.90f);
        stim.category = "impact";
    } else if (event.type == "character.footstep") {
        stim.radius_m = 8.5f;
        stim.loudness = 0.45f;
        stim.category = "footstep";
        stim.source_entity = event.target.empty() ? "player" : event.target;
    } else if (event.type == "door.opened" || event.type == "door.closed") {
        stim.radius_m = 9.0f;
        stim.loudness = 0.45f;
        stim.category = "door";
    } else {
        return;
    }

    emitNpcSound(stim);
}

void emitNpcSound(const NpcSoundStimulus& sound) {
    if (sound.radius_m <= 0.1f || sound.loudness <= 0.0f) {
        return;
    }
    if (!std::isfinite(sound.position.x) ||
        !std::isfinite(sound.position.y) ||
        !std::isfinite(sound.position.z)) {
        return;
    }
    if (sound.category == "gunshot") {
        Fauna::alertFauna(sound.position, sound.radius_m, Fauna::AlertSource::Gunshot, 3.0);
    }
    std::lock_guard<std::mutex> lock(g_perception_mutex);
    if (g_pending_sounds.size() >= kMaxPendingSounds) {
        g_pending_sounds.erase(g_pending_sounds.begin());
    }
    g_pending_sounds.push_back(sound);
}

void propagateNpcAlert(const std::string& source_entity,
                       const Vec3& alert_pos,
                       float radius_m,
                       double current_time_s) {
    if (radius_m <= 0.1f) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_perception_mutex);
        const auto it = last_alert_time.find(source_entity);
        if (it != last_alert_time.end() && (current_time_s - it->second) < 1.5) {
            return;
        }
        last_alert_time[source_entity] = current_time_s;
    }
    NpcSoundStimulus stim;
    stim.position = alert_pos;
    stim.radius_m = std::clamp(radius_m, 1.0f, 120.0f);
    stim.loudness = 0.95f;
    stim.source_entity = source_entity;
    stim.category = "alert";
    stim.time_s = current_time_s;
    emitNpcSound(stim);
}

bool emitNpcSoundFromJson(const nlohmann::json& config,
                          double current_time_s,
                          nlohmann::json& output,
                          std::string& error) {
    error.clear();
    if (!config.is_object()) {
        error = "emit_sound requires a JSON object";
        return false;
    }
    if (!config.contains("position") || !config["position"].is_array() ||
        config["position"].size() != 3 || !config["position"][0].is_number() ||
        !config["position"][1].is_number() || !config["position"][2].is_number()) {
        error = "emit_sound requires numeric position [x,y,z]";
        return false;
    }
    NpcSoundStimulus stim;
    stim.position = Vec3(
        config["position"][0].get<float>(),
        config["position"][1].get<float>(),
        config["position"][2].get<float>());
    if (!std::isfinite(stim.position.x) ||
        !std::isfinite(stim.position.y) ||
        !std::isfinite(stim.position.z)) {
        error = "emit_sound position must be finite";
        return false;
    }
    stim.radius_m = std::clamp(config.value("radius", 15.0f), 0.1f, 200.0f);
    stim.loudness = std::clamp(config.value("loudness", 0.8f), 0.01f, 1.0f);
    if (config.contains("source") && config["source"].is_string()) {
        stim.source_entity = config["source"].get<std::string>();
    }
    if (config.contains("category") && config["category"].is_string()) {
        stim.category = config["category"].get<std::string>();
    }
    stim.time_s = current_time_s;
    emitNpcSound(stim);
    output = nlohmann::json{
        {"ok", true},
        {"position", {stim.position.x, stim.position.y, stim.position.z}},
        {"radius", stim.radius_m},
        {"loudness", stim.loudness},
        {"source", stim.source_entity},
        {"category", stim.category}
    };
    return true;
}

bool processNpcHearing(SceneData& scene,
                       const std::string& entity_id,
                       NpcAgentComponent& npc,
                       const Vec3& pos,
                       const NpcAtmosphereState& atmos,
                       double current_time_s,
                       std::vector<Event>& emitted) {
    if (!npc.hearing_enabled || npc.hearing_range <= 0.1f || npc.role == "idle" ||
        npc.role == "friend") {
        return false;
    }

    std::vector<NpcSoundStimulus> sounds;
    double lastHeard = -1e9;
    {
        std::lock_guard<std::mutex> lock(g_perception_mutex);
        if (g_pending_sounds.empty()) {
            return false;
        }
        sounds = g_pending_sounds;
        if (const auto it = g_hearing_cache.find(entity_id); it != g_hearing_cache.end()) {
            lastHeard = it->second.last_heard_time_s;
        }
    }

    if ((current_time_s - lastHeard) < kHearingEventCooldownS) {
        return false;
    }

    const Vec3 earPos = pos + Vec3(0.0f, 1.5f, 0.0f);
    float bestLevel = 0.0f;
    const NpcSoundStimulus* bestStim = nullptr;

    for (const auto& s : sounds) {
        if (!s.source_entity.empty() && s.source_entity == entity_id) {
            continue;
        }
        const float effectiveRadius = (std::min)(s.radius_m, npc.hearing_range);
        if (effectiveRadius <= 0.1f) {
            continue;
        }
        const float dist = (s.position - earPos).length();
        if (dist > effectiveRadius) {
            continue;
        }
        const float att = std::clamp(1.0f - (dist / effectiveRadius), 0.0f, 1.0f);
        float level = s.loudness * att;
        if (level < npc.hearing_threshold) {
            continue;
        }

        if (isSoundOccluded(scene, entity_id, s.position + Vec3(0.0f, 0.5f, 0.0f), earPos)) {
            level *= 0.55f;
        }
        const bool loud_impulse = (s.category == "gunshot" || s.category == "alert");
        level -= atmos.ambient_noise * (loud_impulse ? 0.08f : 0.45f);
        if (level >= npc.hearing_threshold && level > bestLevel) {
            bestLevel = level;
            bestStim = &s;
        }
    }

    if (!bestStim) {
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(g_perception_mutex);
        NpcHearingRuntime& rt = g_hearing_cache[entity_id];
        rt.last_heard_time_s = current_time_s;
        rt.last_heard_pos = bestStim->position;
        rt.last_heard_type = bestStim->category;
        rt.last_heard_level = bestLevel;
    }

    if (!npc.on_hear_event.empty()) {
        Event ev;
        ev.type = npc.on_hear_event;
        ev.target = entity_id;
        ev.other = bestStim->source_entity.empty() ? bestStim->category : bestStim->source_entity;
        ev.position[0] = bestStim->position.x;
        ev.position[1] = bestStim->position.y;
        ev.position[2] = bestStim->position.z;
        ev.value = bestLevel;
        ev.time_s = current_time_s;
        emitted.push_back(std::move(ev));
    }

    const bool high_threat =
        bestStim->category == "gunshot" || bestStim->category == "alert" ||
        bestStim->category == "impact";
    if (high_threat && npc.alert_duration_s > 0.0f) {
        npc.alert_until_s = current_time_s + static_cast<double>(npc.alert_duration_s);
        npc.alert_pos = bestStim->position;
        npc.has_alert_pos = true;
    }

    // The decision layer owns goals and arbitrates commands, sight and sound.
    return true;
}

void pruneNpcSounds(double current_time_s) {
    std::lock_guard<std::mutex> lock(g_perception_mutex);
    g_pending_sounds.erase(
        std::remove_if(g_pending_sounds.begin(), g_pending_sounds.end(),
                       [&](const NpcSoundStimulus& s) {
                           return s.time_s <= 0.0 ||
                                  (current_time_s - s.time_s) >= kSoundRetentionS;
                       }),
        g_pending_sounds.end());
}

NpcHearingRuntime cachedNpcHearing(const std::string& entity_id) {
    std::lock_guard<std::mutex> lock(g_perception_mutex);
    const auto it = g_hearing_cache.find(entity_id);
    return it != g_hearing_cache.end() ? it->second : NpcHearingRuntime{};
}

void resetNpcPerception() {
    std::lock_guard<std::mutex> lock(g_perception_mutex);
    g_shelter_cache.clear();
    g_atmos_cache.clear();
    g_hearing_cache.clear();
    g_pending_sounds.clear();
    last_alert_time.clear();
}

} // namespace Game
