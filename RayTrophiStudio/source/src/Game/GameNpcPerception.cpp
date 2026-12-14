#include "Game/GameNpcPerception.h"

#include "Atmosphere/AtmosphereClimate.h"
#include "Atmosphere/AtmosphereLocalWeather.h"
#include "Game/GameNpc.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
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

std::mutex g_perception_mutex;
std::unordered_map<std::string, ShelterCacheEntry> g_shelter_cache;
std::unordered_map<std::string, NpcAtmosphereState> g_atmos_cache;
std::unordered_map<std::string, NpcHearingRuntime> g_hearing_cache;
std::vector<NpcSoundStimulus> g_pending_sounds;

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

NpcAtmosphereState evaluateNpcAtmosphere(SceneData& scene,
                                         const std::string& entity_id,
                                         const Vec3& pos,
                                         double current_time_s,
                                         bool atmosphere_enabled) {
    NpcAtmosphereState state;
    if (!atmosphere_enabled) {
        std::lock_guard<std::mutex> lock(g_perception_mutex);
        g_atmos_cache[entity_id] = state;
        return state;
    }

    state.sheltered = checkSheltered(scene, entity_id, pos, current_time_s);

    const auto ambSnap = atmosphere::ambientSnapshot();
    const auto derived = atmosphere::deriveWeather(ambSnap.climate, ambSnap.altitude_offset_m);
    const auto sample = atmosphere::sampleAmbient(pos);

    state.precip_mm_h = (std::max)(0.0f, derived.precipitation_mm_h);
    state.snow = derived.snow;
    state.wind_mps = sample.wind_mps.length();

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

    // Effective optical extinction (1/m): local fog + outdoor precipitation.
    float precipExt = 0.0f;
    if (!state.sheltered) {
        const float rateCoeff = state.snow ? 0.0045f : 0.0020f;
        precipExt = state.precip_mm_h * rateCoeff +
                    std::clamp(derived.storm_intensity, 0.0f, 1.0f) * 0.015f;
    }
    const float totalExt = state.fog_extinction + precipExt;

    // Beer-Lambert transmittance over a 15m reference sight distance, plus night darkening.
    float visScale = std::exp(-totalExt * 15.0f);
    if (!state.sheltered && state.night_factor > 0.01f) {
        visScale *= (1.0f - 0.30f * state.night_factor);
    }
    state.sight_scale = std::clamp(visScale, 0.25f, 1.0f);

    // Outdoor wind and heavy precipitation modulate movement speed and weapon steadiness.
    if (!state.sheltered) {
        const float windExcess = (std::max)(0.0f, state.wind_mps - 6.0f);
        const float windNorm = std::clamp(windExcess / 24.0f, 0.0f, 1.0f);
        const float precipNorm = std::clamp(state.precip_mm_h / 25.0f, 0.0f, 1.0f);
        const float snowPenalty = state.snow ? 0.12f * precipNorm : 0.0f;

        state.speed_scale = std::clamp(
            1.0f - 0.18f * windNorm - 0.10f * precipNorm - snowPenalty, 0.65f, 1.0f);
        state.spread_add_deg = std::clamp(
            2.8f * windNorm + 1.5f * precipNorm + (1.0f - state.sight_scale) * 1.2f,
            0.0f, 4.5f);
        state.aim_time_scale = std::clamp(
            1.0f + 0.25f * windNorm + 0.20f * (1.0f - state.sight_scale),
            1.0f, 1.45f);
    } else {
        state.speed_scale = 1.0f;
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
        g_atmos_cache[entity_id] = state;
    }
    return state;
}

NpcAtmosphereState cachedNpcAtmosphere(const std::string& entity_id) {
    std::lock_guard<std::mutex> lock(g_perception_mutex);
    const auto it = g_atmos_cache.find(entity_id);
    return it != g_atmos_cache.end() ? it->second : NpcAtmosphereState{};
}

void observeNpcSoundEvent(const Event& event) {
    NpcSoundStimulus stim;
    stim.position = Vec3(event.position[0], event.position[1], event.position[2]);
    stim.time_s = event.time_s;
    stim.source_entity = event.target;

    if (event.type == "character.fire") {
        stim.radius_m = 28.0f;
        stim.loudness = 1.0f;
        stim.category = "gunshot";
        stim.source_entity = event.target.empty() ? "player" : event.target;
    } else if (event.type == "npc.fired") {
        stim.radius_m = 26.0f;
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
    std::lock_guard<std::mutex> lock(g_perception_mutex);
    if (g_pending_sounds.size() >= kMaxPendingSounds) {
        g_pending_sounds.erase(g_pending_sounds.begin());
    }
    g_pending_sounds.push_back(sound);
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
    if (!npc.hearing_enabled || npc.hearing_range <= 0.1f || npc.role == "idle") {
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
            level *= 0.35f;
        }
        level -= atmos.ambient_noise * 0.45f;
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

    if (npc.investigate_sounds && !npc.has_target_sight) {
        npc.move_goal = bestStim->position;
        npc.has_move_goal = true;
        npc.state = "move_to";
        npc.current_path.clear();
        npc.path_index = 0;
        npc.next_repath_time_s = 0.0;
    }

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
}

} // namespace Game
