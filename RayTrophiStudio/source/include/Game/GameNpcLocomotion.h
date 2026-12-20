#pragma once

#include "Vec3.h"
#include "json.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct SceneData;
class TriangleMesh;

namespace Game {

struct NpcAgentComponent;
struct NpcAtmosphereState;

enum class NpcSimTier : std::uint8_t {
    Full = 0,
    Reduced = 1,
    Sleep = 2
};

const char* npcSimTierName(NpcSimTier tier);

struct NpcSimLodConfig {
    bool enabled = true;
    float full_radius_m = 36.0f;
    float reduced_radius_m = 85.0f;
    float hysteresis_m = 4.0f;
    float reduced_hz = 10.0f;
    float min_walk_speed_mps = 0.22f;
    float min_walk_speed_ratio = 0.16f;
    float stuck_window_s = 0.65f;
    float stuck_min_progress_m = 0.25f;
    bool whisker_avoidance = true;
    bool regional_fine_nav = true;
    bool weather_duty_enabled = true;
    float patrol_dwell_s = 2.0f;
};

struct NpcDutyDecision {
    bool hold_dwell = false;
    float scan_yaw_rad = 0.0f;
};

struct NpcTierDecision {
    NpcSimTier tier = NpcSimTier::Full;
    bool should_tick = true;
    bool just_woke = false;
    float eff_dt = 0.0f;
    double sleep_elapsed_s = 0.0;
    float player_dist_m = 0.0f;
};

struct NpcMoveResult {
    bool moved = false;
    bool used_avoidance = false;
    bool blocked = false;
    float actual_displacement_m = 0.0f;
    Vec3 move_dir{0.0f, 0.0f, 0.0f};
};

struct NpcProgressReport {
    bool is_moving_anim = false;
    bool is_stuck = false;
    bool request_repath = false;
    bool request_fine_nav = false;
    bool skip_waypoint = false;
    bool abandon_goal = false;
    float smoothed_speed_mps = 0.0f;
    int stuck_count = 0;
};

struct NpcCachedGeometry {
    std::vector<TriangleMesh*> meshes;
    Vec3 local_foot{0.0f, 0.0f, 0.0f};
    float footprint_radius = 0.0f;
    float mesh_height = 0.0f;
};

const NpcSimLodConfig& npcSimLodConfig();
bool configureNpcSimLod(const nlohmann::json& spec,
                        nlohmann::json& output,
                        std::string& error);
nlohmann::json npcSimLodStatusJson();

// Resolves and caches mesh list, local foot center, footprint radius and height
// per entity so tickNpcAgents avoids O(N_objects) + vertex scans every frame.
const NpcCachedGeometry& resolveCachedNpcGeometry(SceneData& scene,
                                                  const std::string& entity_id,
                                                  const std::string& character_id);

// Evaluates the 3-tier significance level (Full / Reduced / Sleep) with hysteresis
// and per-entity staggered reduced-rate scheduling.
NpcTierDecision evaluateNpcSimTier(const std::string& entity_id,
                                   const NpcAgentComponent& npc,
                                   const Vec3& npc_pos,
                                   const Vec3* player_feet,
                                   bool force_full,
                                   double dt,
                                   double current_time_s);

// Analytically advances a waking Sleep-tier NPC along its patrol polyline or
// move_to goal by `elapsed_s`, snapping height onto NavGrid / surface.
bool fastForwardSleepingNpc(const SceneData& scene,
                            NpcAgentComponent& npc,
                            double elapsed_s,
                            float effective_move_speed,
                            Vec3& in_out_pos,
                            float& in_out_yaw);

// Tier-aware movement with reactive whisker obstacle avoidance:
// - Full: Jolt capsule sweep -> meaningful tangent slide -> +-30/60/90 deg whiskers
//   with short detour commitment to prevent oscillation.
// - Reduced: coarse NavGrid surface proxy (no per-tick Jolt capsule casts).
bool recoverNpcStart(SceneData& scene, const std::string& id, const std::string& character,
                     float radius, float height, Vec3& feet);

NpcMoveResult moveNpcWithAvoidance(SceneData& scene,
                                   const std::string& entity_id,
                                   const std::string& character_id,
                                   NpcSimTier tier,
                                   Vec3& in_out_pos,
                                   const Vec3& desired_dir,
                                   float step_dist,
                                   float eff_dt,
                                   double current_time_s,
                                   float body_radius,
                                   float body_height);

// Updates smoothed speed, real-speed animation gate, and stuck/oscillation detection.
NpcProgressReport updateNpcLocomotionProgress(const std::string& entity_id,
                                              const NpcAgentComponent& npc,
                                              const Vec3& prev_pos,
                                              const Vec3& new_pos,
                                              const Vec3& goal_pos,
                                              bool wants_move,
                                              bool move_blocked,
                                              float effective_move_speed,
                                              float eff_dt,
                                              double current_time_s);

// Evaluates calm patrol waypoint dwell, look-around scanning, and weather/shelter
// waypoint redirection (rain, storm, snow, hail, temperature, day/night).
NpcDutyDecision evaluateNpcPatrolDuty(SceneData& scene,
                                      const std::string& entity_id,
                                      NpcAgentComponent& npc,
                                      const NpcAtmosphereState& atmos,
                                      const Vec3& pos,
                                      float current_yaw,
                                      bool combat_or_alert,
                                      double current_time_s);

// Starts a weather-scaled dwell pause when a patrol waypoint is reached.
void onNpcReachedPatrolWaypoint(const std::string& entity_id,
                                const NpcAtmosphereState& atmos,
                                float current_yaw,
                                double current_time_s);

// Marks an NPC as stationary (idle / holding position / dead) so smoothed speed
// decays cleanly and stuck timers reset.
void recordNpcStationary(const std::string& entity_id,
                         const Vec3& pos,
                         double current_time_s);

// Returns true when tickNpcAnimations should evaluate this NPC on the current frame.
// Full: every tick. Reduced: on reduced tick frames. Sleep: skipped (zero cost).
bool shouldUpdateNpcAnimation(const std::string& entity_id, double current_time_s);

// Per-entity diagnostic JSON included under `agents[id].locomotion` in npcStatusJson.
nlohmann::json npcLocomotionStatusJson(const std::string& entity_id);

void recordNpcFootContact(const std::string& entity_id, const Vec3& feet,
                          float direction_x, float direction_z);
void resetNpcLocomotionRuntime();

} // namespace Game
