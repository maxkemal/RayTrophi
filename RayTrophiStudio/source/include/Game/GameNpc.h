#pragma once

#include "Game/GameEvents.h"
#include "Vec3.h"
#include "json.hpp"

#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

struct SceneData;

namespace Game {

struct EntityRecord;

struct NpcAgentComponent {
    bool enabled = false;
    std::string role = "patrol"; // idle, patrol, guard, chase, flee
    float move_speed = 3.5f;
    float turn_speed_deg = 360.0f;
    float sight_range = 14.0f;
    float sight_fov_deg = 110.0f;
    float stop_distance = 1.5f;
    float lose_target_s = 4.0f;
    std::string target_entity = "player";
    std::vector<Vec3> waypoints;
    bool loop_patrol = true;
    std::string on_spot_event = "npc.spotted";
    std::string on_lose_event = "npc.lost_target";
    std::string on_reach_event = "npc.reached";
    // Optional weapon (null = unarmed). Normalized by Game::normalizeNpcWeaponJson; the
    // combat module (GameCombat.h) fires it. Authored.
    nlohmann::json weapon;

    // Runtime-only state (not saved to authored JSON)
    float stride_distance_m = 0.f;
    std::string state = "idle";
    int waypoint_index = 0;
    bool has_target_sight = false;
    double last_seen_time_s = -1e9;
    Vec3 move_goal{0.0f, 0.0f, 0.0f};
    bool has_move_goal = false;
    std::vector<Vec3> current_path;
    std::size_t path_index = 0;
    double next_repath_time_s = 0.0;
};

bool parseNpcAgentJson(const std::string& entity_id,
                       const nlohmann::json& spec,
                       NpcAgentComponent& out,
                       std::string& error);
nlohmann::json serializeNpcAgentJson(const NpcAgentComponent& npc, bool include_runtime);

void tickNpcAgents(SceneData& scene,
                   std::map<std::string, EntityRecord, std::less<>>& entities,
                   double dt,
                   double current_time_s,
                   const Vec3* player_feet,
                   std::vector<Event>& emitted);

nlohmann::json npcStatusJson(std::string_view entity_filter = {});
// World feet position (mesh foot centre) and yaw (rad, forward = (sin, 0, cos)) of an
// entity's mesh. False when the entity has no mesh transform.
bool npcWorldPose(SceneData& scene, const std::string& entity_id, Vec3& feet, float& yaw);
bool setNpcGoal(const std::string& entity_id, const Vec3& goal, std::string& error);
bool clearNpcGoal(const std::string& entity_id, std::string& error);
bool setNpcState(const std::string& entity_id, const std::string& state, std::string& error);
bool setNpcWaypoints(const std::string& entity_id,
                     const std::vector<Vec3>& waypoints,
                     bool loop_patrol,
                     std::string& error);

} // namespace Game
