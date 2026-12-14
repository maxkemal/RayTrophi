#pragma once

#include "Game/GameEvents.h"
#include "Vec3.h"
#include "json.hpp"

#include <string>
#include <vector>

struct SceneData;

namespace Game {

struct NpcAgentComponent;

struct NpcAtmosphereState {
    bool sheltered = false;
    float fog_extinction = 0.0f;
    float precip_mm_h = 0.0f;
    bool snow = false;
    float wind_mps = 0.0f;
    float night_factor = 0.0f;
    float sight_scale = 1.0f;
    float speed_scale = 1.0f;
    float spread_add_deg = 0.0f;
    float aim_time_scale = 1.0f;
    float ambient_noise = 0.0f;
};

struct NpcSoundStimulus {
    Vec3 position{0.0f, 0.0f, 0.0f};
    float radius_m = 10.0f;
    float loudness = 0.5f;
    std::string source_entity;
    std::string category = "generic";
    double time_s = 0.0;
};

struct NpcHearingRuntime {
    double last_heard_time_s = -1e9;
    Vec3 last_heard_pos{0.0f, 0.0f, 0.0f};
    std::string last_heard_type;
    float last_heard_level = 0.0f;
};

NpcAtmosphereState evaluateNpcAtmosphere(SceneData& scene,
                                         const std::string& entity_id,
                                         const Vec3& pos,
                                         double current_time_s,
                                         bool atmosphere_enabled);

NpcAtmosphereState cachedNpcAtmosphere(const std::string& entity_id);

void observeNpcSoundEvent(const Event& event);
void emitNpcSound(const NpcSoundStimulus& sound);
bool emitNpcSoundFromJson(const nlohmann::json& config,
                          double current_time_s,
                          nlohmann::json& output,
                          std::string& error);

bool processNpcHearing(SceneData& scene,
                       const std::string& entity_id,
                       NpcAgentComponent& npc,
                       const Vec3& pos,
                       const NpcAtmosphereState& atmos,
                       double current_time_s,
                       std::vector<Event>& emitted);

void pruneNpcSounds(double current_time_s);
NpcHearingRuntime cachedNpcHearing(const std::string& entity_id);
void resetNpcPerception();

} // namespace Game
