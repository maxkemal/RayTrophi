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
    std::string role = "patrol"; // idle, patrol, guard, chase, flee, friend
    float move_speed = 3.5f;
    float turn_speed_deg = 360.0f;
    float sight_range = 14.0f;
    float sight_fov_deg = 110.0f;
    float stop_distance = 1.5f;
    // Movement capsule used to keep the agent out of walls/props. 0 = derive from the
    // mesh rest pose (radius = smaller horizontal half extent, height = mesh height).
    float agent_radius = 0.0f;
    float agent_height = 0.0f;
    float lose_target_s = 4.0f;
    std::string target_entity = "player";
    std::vector<Vec3> waypoints;
    bool loop_patrol = true;
    std::string on_spot_event = "npc.spotted";
    std::string on_lose_event = "npc.lost_target";
    std::string on_reach_event = "npc.reached";
    std::string on_hear_event = "npc.heard";
    // Atmosphere & 3D sound perception (authored, optional; defaults keep full capability on).
    bool atmosphere_enabled = true;
    bool hearing_enabled = true;
    float hearing_range = 24.0f;
    float hearing_threshold = 0.18f;
    bool investigate_sounds = true;
    float alert_duration_s = 10.0f;
    float alert_share_radius = 18.0f;
    // Tactical combat behaviors (hit reaction, melee, backpedal, strafe/crouch).
    bool tactics_enabled = true;
    float melee_range = 2.0f;
    float melee_damage = 18.0f;
    float backpedal_distance = 3.5f;
    float death_wall_clearance = 1.25f;
    // Optional persistent PhysicalAnimation profile (auto-configured on load/first tick).
    nlohmann::json physical_animation;
    // Optional weapon (null = unarmed). Normalized by Game::normalizeNpcWeaponJson; the
    // combat module (GameCombat.h) fires it. Authored.
    nlohmann::json weapon;
    // Optional skeletal presentation (authored). `character` names an imported animated
    // character (anim.characters) whose clips the agent plays; the agent's own mesh is the
    // one it moves. `animations` maps a pose to {clip, blend_s, loop[, hold_s]}; poses: idle,
    // patrol, chase, flee, move_to, aim, fire, dead. Normalized by parseNpcAgentJson
    // (normalizeNpcAnimationsJson); pose selection and playback live in GameNpc.cpp.
    std::string character;
    nlohmann::json animations;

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
    double alert_until_s = -1e9;
    Vec3 alert_pos{0.0f, 0.0f, 0.0f};
    bool has_alert_pos = false;
    // npc.talk: until then the agent stands, faces its target and plays talk_pose.
    double talk_until_s = -1e9;
    std::string talk_pose = "talk";

    // Roles that follow their waypoints. A friend does so until it notices its target.
    bool walksRoute() const {
        return (role == "patrol" || role == "friend") && !waypoints.empty();
    }
};

bool parseNpcAgentJson(const std::string& entity_id,
                       const nlohmann::json& spec,
                       NpcAgentComponent& out,
                       std::string& error);
nlohmann::json serializeNpcAgentJson(const NpcAgentComponent& npc, bool include_runtime);
// Validates an npc_agent `animations` object and writes the normalized form to `out`.
// Shared by the component parser and the Entity Inspector. False + stable error code.
bool normalizeNpcAnimationsJson(const std::string& entity_id,
                                const nlohmann::json& spec,
                                nlohmann::json& out,
                                std::string& error);
// The poses an npc_agent `animations` object may name, in inspector order.
const std::vector<std::string>& npcAnimationPoses();

void tickNpcAgents(SceneData& scene,
                   std::map<std::string, EntityRecord, std::less<>>& entities,
                   double dt,
                   double current_time_s,
                   const Vec3* player_feet,
                   std::vector<Event>& emitted);
void resetNpcRuntimeState();

nlohmann::json npcStatusJson(std::string_view entity_filter = {});
// World feet position (mesh foot centre) and yaw (rad, forward = (sin, 0, cos)) of an
// entity's mesh. False when the entity has no mesh transform.
bool npcWorldPose(SceneData& scene, const std::string& entity_id, Vec3& feet, float& yaw);
bool setNpcGoal(const std::string& entity_id, const Vec3& goal, std::string& error);
// Stand, face the target entity and play `pose` ("talk" or "point") for `seconds`.
// A pending move goal resumes afterwards. 0 seconds ends the talk.
bool setNpcTalk(const std::string& entity_id, float seconds, const std::string& pose,
                std::string& error);
bool clearNpcGoal(const std::string& entity_id, std::string& error);
bool setNpcState(const std::string& entity_id, const std::string& state, std::string& error);
bool setNpcWaypoints(const std::string& entity_id,
                     const std::vector<Vec3>& waypoints,
                     bool loop_patrol,
                     std::string& error);

} // namespace Game
