#include "Game/GameNpcLocomotion.h"

#include "Animation/BoneAttachment.h"
#include "Animation/PhysicalAnimation.h"
#include "Game/GameNavigation.h"
#include "Game/GameNpc.h"
#include "Game/GameNpcPerception.h"
#include "Game/SurfaceQuery.h"
#include "Matrix4x4.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace Game {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kAgentStepClearance = 0.10f;
constexpr float kAgentSkin = 0.02f;
constexpr float kMinTangentRatio = 0.35f;
constexpr double kAvoidMinHoldS = 0.45;
constexpr double kAvoidCommitDurationS = 1.10;
constexpr double kAnimDropGraceS = 0.18;
constexpr double kGoalProgressWindowS = 1.60;
constexpr float kGoalProgressMinDeltaM = 0.30f;
constexpr double kMaxSleepCatchupS = 600.0;

struct SelfColliderCache {
    size_t world_objects_count = 0;
    size_t rigid_bodies_count = 0;
    size_t attachments_count = 0;
    std::unordered_set<std::string> self_names;
    std::vector<RayTrophiSim::JoltIntegration::JoltBodyHandle> ignore_handles;
    bool valid = false;
};

struct GeometryCacheEntry {
    size_t world_objects_count = 0;
    size_t imports_count = 0;
    std::string character_id;
    NpcCachedGeometry geo;
    bool valid = false;
};

struct NpcLocomotionRuntime {
    NpcSimTier tier = NpcSimTier::Full;
    double last_sim_time_s = -1e9;
    double next_reduced_time_s = -1e9;
    double sleep_enter_time_s = -1e9;
    double anim_dirty_time_s = -1e9;
    float last_player_dist_m = 0.0f;
    float phase_offset_01 = 0.0f;

    float smoothed_speed_mps = 0.0f;
    bool is_moving_anim = false;
    bool is_stuck = false;
    int stuck_count = 0;
    double stuck_timer_s = 0.0;
    double low_speed_timer_s = 0.0;
    Vec3 progress_anchor{0.0f, 0.0f, 0.0f};
    bool has_progress_anchor = false;
    Vec3 tracked_goal{0.0f, 0.0f, 0.0f};
    bool has_tracked_goal = false;
    float best_goal_dist_m = 1e9f;
    double goal_progress_timer_s = 0.0;
    double next_fine_nav_time_s = -1e9;

    int avoid_side = 1; // +1 or -1 preferred whisker turn side
    Vec3 avoid_dir{0.0f, 0.0f, 0.0f};
    double avoid_min_until_s = -1e9;
    double avoid_commit_until_s = -1e9;
    Vec3 smooth_heading{0.0f, 0.0f, 0.0f};
    bool has_smooth_heading = false;
    double blocked_streak_s = 0.0;

    // Patrol dwell & weather shelter duty state.
    double dwell_until_s = -1e9;
    double dwell_start_s = -1e9;
    float dwell_base_yaw = 0.0f;
    size_t cached_wp_count = 0;
    std::vector<bool> wp_sheltered;
    double next_shelter_redirect_s = -1e9;

    SelfColliderCache collider_cache;
};

NpcSimLodConfig& mutableConfig() {
    static NpcSimLodConfig cfg;
    return cfg;
}

std::unordered_map<std::string, NpcLocomotionRuntime>& runtimeMap() {
    static std::unordered_map<std::string, NpcLocomotionRuntime> map;
    return map;
}

std::unordered_map<std::string, GeometryCacheEntry>& geometryCacheMap() {
    static std::unordered_map<std::string, GeometryCacheEntry> map;
    return map;
}

float hashPhase01(const std::string& key) {
    std::uint32_t h = 2166136261u;
    for (unsigned char c : key) {
        h ^= static_cast<std::uint32_t>(c);
        h *= 16777619u;
    }
    return static_cast<float>(h & 0xFFFFu) / 65536.0f;
}

Vec3 rotateYawXZ(const Vec3& dir, float angle_rad) {
    const float c = std::cos(angle_rad);
    const float s = std::sin(angle_rad);
    return Vec3(dir.x * c + dir.z * s, 0.0f, -dir.x * s + dir.z * c);
}

bool computeCombinedLocalBounds(const std::vector<TriangleMesh*>& meshes,
                                Vec3& out_lo,
                                Vec3& out_hi) {
    bool initialized = false;
    Vec3 lo(0.0f, 0.0f, 0.0f);
    Vec3 hi(0.0f, 0.0f, 0.0f);
    for (const TriangleMesh* mesh : meshes) {
        if (!mesh || !mesh->geometry) {
            continue;
        }
        const size_t n = mesh->geometry->get_positions_orig_count();
        const Vec3* pts = mesh->geometry->get_positions_orig();
        if (n == 0 || !pts) {
            continue;
        }
        for (size_t i = 0; i < n; ++i) {
            if (!initialized) {
                lo = pts[i];
                hi = pts[i];
                initialized = true;
            } else {
                lo.x = (std::min)(lo.x, pts[i].x);
                lo.y = (std::min)(lo.y, pts[i].y);
                lo.z = (std::min)(lo.z, pts[i].z);
                hi.x = (std::max)(hi.x, pts[i].x);
                hi.y = (std::max)(hi.y, pts[i].y);
                hi.z = (std::max)(hi.z, pts[i].z);
            }
        }
    }
    if (!initialized) {
        return false;
    }
    out_lo = lo;
    out_hi = hi;
    return true;
}

void ensureSelfColliderCache(SceneData& scene,
                             const std::string& entity_id,
                             const std::string& character_id,
                             SelfColliderCache& cache) {
    const auto attachments = character_id.empty()
        ? std::vector<BoneAttachment::Entry>{}
        : BoneAttachment::list(character_id);
    if (cache.valid &&
        cache.world_objects_count == scene.world.objects.size() &&
        cache.rigid_bodies_count == scene.rigid_bodies.size() &&
        cache.attachments_count == attachments.size()) {
        return;
    }

    cache.self_names.clear();
    cache.ignore_handles.clear();
    cache.self_names.insert(entity_id);
    if (!character_id.empty()) {
        for (const auto& ctx : scene.importedModelContexts) {
            if (ctx.importName == character_id) {
                for (const auto& m : ctx.members) {
                    if (auto mesh = std::dynamic_pointer_cast<TriangleMesh>(m)) {
                        if (!mesh->nodeName.empty()) {
                            cache.self_names.insert(mesh->nodeName);
                        }
                    }
                }
            }
        }
        const std::string prefix = character_id + "_";
        for (const auto& obj : scene.world.objects) {
            if (auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
                if (!mesh->nodeName.empty() && mesh->nodeName.rfind(prefix, 0) == 0) {
                    cache.self_names.insert(mesh->nodeName);
                }
            }
        }
        for (const auto& att : attachments) {
            if (!att.object_name.empty()) {
                cache.self_names.insert(att.object_name);
            }
        }
    }
    for (const auto& body : scene.rigid_bodies) {
        if (body.created && cache.self_names.count(body.source_name) > 0) {
            cache.ignore_handles.push_back(body.handle);
        }
    }
    cache.world_objects_count = scene.world.objects.size();
    cache.rigid_bodies_count = scene.rigid_bodies.size();
    cache.attachments_count = attachments.size();
    cache.valid = true;
}

float snapGroundHeight(const SceneData& scene, float x, float z, float fallback_y) {
    float y = fallback_y;
    if (navigation().isBaked() && navigation().sampleHeight(x, z, y)) {
        return y;
    }
    const auto sample = querySurface(scene, x, z);
    if (sample.valid) {
        return sample.height;
    }
    return fallback_y;
}

bool joltSegmentBlocked(SceneData& scene,
                        RayTrophiSim::JoltIntegration::JoltWorld* world,
                        const SelfColliderCache& cache,
                        const Vec3& origin,
                        const Vec3& dir,
                        float dist) {
    if (!world || dist <= 1e-4f) {
        return false;
    }
    RayTrophiSim::JoltIntegration::JoltBodyHandle skip =
        cache.ignore_handles.empty()
            ? RayTrophiSim::JoltIntegration::kInvalidBody
            : cache.ignore_handles.front();
    RayTrophiSim::JoltIntegration::RaycastHit hit;
    const bool hit_any = (skip != RayTrophiSim::JoltIntegration::kInvalidBody)
        ? world->raycastIgnoring(origin, dir, dist, skip, hit)
        : world->raycast(origin, dir, dist, hit);
    if (!hit_any) {
        return false;
    }
    if (cache.self_names.count(scene.rigid_body_system->sourceNameForHandle(hit.body)) > 0) {
        return false;
    }
    return true;
}

void snapInteriorFloor(SceneData& scene,
                       RayTrophiSim::JoltIntegration::JoltWorld* world,
                       const SelfColliderCache& cache,
                       Vec3& pos) {
    // Prefer the live Jolt floor collider over the coarse NavGrid so interior NPCs
    // never snap down to buried outdoor terrain beneath a building floor.
    if (world) {
        RayTrophiSim::JoltIntegration::JoltBodyHandle skip =
            cache.ignore_handles.empty()
                ? RayTrophiSim::JoltIntegration::kInvalidBody
                : cache.ignore_handles.front();
        const Vec3 origin(pos.x, pos.y + 0.65f, pos.z);
        RayTrophiSim::JoltIntegration::RaycastHit hit;
        const bool hit_any = (skip != RayTrophiSim::JoltIntegration::kInvalidBody)
            ? world->raycastIgnoring(origin, Vec3(0.0f, -1.0f, 0.0f), 1.50f, skip, hit)
            : world->raycast(origin, Vec3(0.0f, -1.0f, 0.0f), 1.50f, hit);
        if (hit_any && hit.normal.y >= 0.65f &&
            cache.self_names.count(scene.rigid_body_system->sourceNameForHandle(hit.body)) == 0) {
            if (std::abs(hit.point.y - pos.y) <= 0.65f) {
                pos.y = hit.point.y;
                return;
            }
        }
    }
    float nav_y = pos.y;
    if (navigation().isBaked() && navigation().sampleHeight(pos.x, pos.z, nav_y)) {
        if (std::abs(nav_y - pos.y) <= 0.6f) {
            pos.y = nav_y;
        }
    }
}

} // namespace

const char* npcSimTierName(NpcSimTier tier) {
    switch (tier) {
        case NpcSimTier::Full:
            return "full";
        case NpcSimTier::Reduced:
            return "reduced";
        case NpcSimTier::Sleep:
            return "sleep";
    }
    return "full";
}

const NpcSimLodConfig& npcSimLodConfig() {
    return mutableConfig();
}

bool configureNpcSimLod(const nlohmann::json& spec,
                        nlohmann::json& output,
                        std::string& error) {
    if (!spec.is_object()) {
        error = "sim_lod_config_must_be_object";
        return false;
    }
    NpcSimLodConfig cfg = mutableConfig();
    if (spec.contains("enabled") && spec["enabled"].is_boolean()) {
        cfg.enabled = spec["enabled"].get<bool>();
    }
    if (spec.contains("full_radius_m") && spec["full_radius_m"].is_number()) {
        cfg.full_radius_m = std::clamp(spec["full_radius_m"].get<float>(), 4.0f, 200.0f);
    }
    if (spec.contains("reduced_radius_m") && spec["reduced_radius_m"].is_number()) {
        cfg.reduced_radius_m = std::clamp(spec["reduced_radius_m"].get<float>(),
                                          cfg.full_radius_m + 4.0f, 400.0f);
    }
    if (cfg.reduced_radius_m < cfg.full_radius_m + 4.0f) {
        cfg.reduced_radius_m = cfg.full_radius_m + 4.0f;
    }
    if (spec.contains("hysteresis_m") && spec["hysteresis_m"].is_number()) {
        cfg.hysteresis_m = std::clamp(spec["hysteresis_m"].get<float>(), 0.0f, 25.0f);
    }
    if (spec.contains("reduced_hz") && spec["reduced_hz"].is_number()) {
        cfg.reduced_hz = std::clamp(spec["reduced_hz"].get<float>(), 1.0f, 30.0f);
    }
    if (spec.contains("min_walk_speed_mps") && spec["min_walk_speed_mps"].is_number()) {
        cfg.min_walk_speed_mps = std::clamp(spec["min_walk_speed_mps"].get<float>(), 0.02f, 2.0f);
    }
    if (spec.contains("min_walk_speed_ratio") && spec["min_walk_speed_ratio"].is_number()) {
        cfg.min_walk_speed_ratio = std::clamp(spec["min_walk_speed_ratio"].get<float>(), 0.02f, 0.8f);
    }
    if (spec.contains("stuck_window_s") && spec["stuck_window_s"].is_number()) {
        cfg.stuck_window_s = std::clamp(spec["stuck_window_s"].get<float>(), 0.2f, 5.0f);
    }
    if (spec.contains("stuck_min_progress_m") && spec["stuck_min_progress_m"].is_number()) {
        cfg.stuck_min_progress_m = std::clamp(spec["stuck_min_progress_m"].get<float>(), 0.05f, 2.0f);
    }
    if (spec.contains("whisker_avoidance") && spec["whisker_avoidance"].is_boolean()) {
        cfg.whisker_avoidance = spec["whisker_avoidance"].get<bool>();
    }
    if (spec.contains("regional_fine_nav") && spec["regional_fine_nav"].is_boolean()) {
        cfg.regional_fine_nav = spec["regional_fine_nav"].get<bool>();
    }
    if (spec.contains("weather_duty_enabled") && spec["weather_duty_enabled"].is_boolean()) {
        cfg.weather_duty_enabled = spec["weather_duty_enabled"].get<bool>();
    }
    if (spec.contains("patrol_dwell_s") && spec["patrol_dwell_s"].is_number()) {
        cfg.patrol_dwell_s = std::clamp(spec["patrol_dwell_s"].get<float>(), 0.0f, 15.0f);
    }
    mutableConfig() = cfg;
    output = npcSimLodStatusJson();
    return true;
}

nlohmann::json npcSimLodStatusJson() {
    const auto& cfg = mutableConfig();
    int full_count = 0;
    int reduced_count = 0;
    int sleep_count = 0;
    int stuck_count = 0;
    for (const auto& kv : runtimeMap()) {
        switch (kv.second.tier) {
            case NpcSimTier::Full:
                ++full_count;
                break;
            case NpcSimTier::Reduced:
                ++reduced_count;
                break;
            case NpcSimTier::Sleep:
                ++sleep_count;
                break;
        }
        if (kv.second.is_stuck) {
            ++stuck_count;
        }
    }
    return nlohmann::json{
        {"enabled", cfg.enabled},
        {"full_radius_m", cfg.full_radius_m},
        {"reduced_radius_m", cfg.reduced_radius_m},
        {"hysteresis_m", cfg.hysteresis_m},
        {"reduced_hz", cfg.reduced_hz},
        {"min_walk_speed_mps", cfg.min_walk_speed_mps},
        {"min_walk_speed_ratio", cfg.min_walk_speed_ratio},
        {"stuck_window_s", cfg.stuck_window_s},
        {"stuck_min_progress_m", cfg.stuck_min_progress_m},
        {"whisker_avoidance", cfg.whisker_avoidance},
        {"regional_fine_nav", cfg.regional_fine_nav},
        {"weather_duty_enabled", cfg.weather_duty_enabled},
        {"patrol_dwell_s", cfg.patrol_dwell_s},
        {"tier_counts", {
            {"full", full_count},
            {"reduced", reduced_count},
            {"sleep", sleep_count}
        }},
        {"stuck_agents", stuck_count}
    };
}

const NpcCachedGeometry& resolveCachedNpcGeometry(SceneData& scene,
                                                  const std::string& entity_id,
                                                  const std::string& character_id) {
    auto& entry = geometryCacheMap()[entity_id];
    const size_t obj_count = scene.world.objects.size();
    const size_t imp_count = scene.importedModelContexts.size();
    if (entry.valid &&
        entry.world_objects_count == obj_count &&
        entry.imports_count == imp_count &&
        entry.character_id == character_id &&
        !entry.geo.meshes.empty()) {
        return entry.geo;
    }

    entry.geo.meshes.clear();
    std::unordered_set<const TriangleMesh*> seen;
    auto addMesh = [&](TriangleMesh* m) {
        if (m && m->transform && seen.insert(m).second) {
            entry.geo.meshes.push_back(m);
        }
    };

    addMesh(scene.getFlatNodeMesh(entity_id));
    for (const auto& obj : scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj);
        if (mesh && mesh->nodeName == entity_id) {
            addMesh(mesh.get());
        }
    }
    if (!character_id.empty()) {
        const std::string prefix = character_id + "_";
        for (const auto& ctx : scene.importedModelContexts) {
            if (ctx.importName != character_id) {
                continue;
            }
            for (const auto& member : ctx.members) {
                auto mesh = std::dynamic_pointer_cast<TriangleMesh>(member);
                if (mesh && mesh->hasSkinWeights()) {
                    addMesh(mesh.get());
                }
            }
            break;
        }
        for (const auto& obj : scene.world.objects) {
            auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj);
            if (mesh && mesh->hasSkinWeights() &&
                (mesh->nodeName == character_id ||
                 mesh->nodeName.rfind(prefix, 0) == 0)) {
                addMesh(mesh.get());
            }
        }
    }

    Vec3 lo(0.0f, 0.0f, 0.0f);
    Vec3 hi(0.0f, 0.0f, 0.0f);
    if (!entry.geo.meshes.empty() && computeCombinedLocalBounds(entry.geo.meshes, lo, hi)) {
        entry.geo.local_foot = Vec3((lo.x + hi.x) * 0.5f, lo.y, (lo.z + hi.z) * 0.5f);
        const Matrix4x4 final_mat = entry.geo.meshes[0]->transform->getFinal();
        const float sx = Vec3(final_mat.m[0][0], final_mat.m[1][0], final_mat.m[2][0]).length();
        const float sy = Vec3(final_mat.m[0][1], final_mat.m[1][1], final_mat.m[2][1]).length();
        const float sz = Vec3(final_mat.m[0][2], final_mat.m[1][2], final_mat.m[2][2]).length();
        entry.geo.footprint_radius = (std::min)((hi.x - lo.x) * 0.5f * sx,
                                                (hi.z - lo.z) * 0.5f * sz);
        entry.geo.mesh_height = (hi.y - lo.y) * sy;
    } else {
        entry.geo.local_foot = Vec3(0.0f, 0.0f, 0.0f);
        entry.geo.footprint_radius = 0.0f;
        entry.geo.mesh_height = 0.0f;
    }

    entry.world_objects_count = obj_count;
    entry.imports_count = imp_count;
    entry.character_id = character_id;
    entry.valid = true;
    return entry.geo;
}

NpcTierDecision evaluateNpcSimTier(const std::string& entity_id,
                                   const NpcAgentComponent& npc,
                                   const Vec3& npc_pos,
                                   const Vec3* player_feet,
                                   bool force_full,
                                   double dt,
                                   double current_time_s) {
    NpcTierDecision decision;
    const auto& cfg = mutableConfig();
    auto& rt = runtimeMap()[entity_id];
    if (rt.last_sim_time_s < -1e8) {
        rt.phase_offset_01 = hashPhase01(entity_id);
        rt.last_sim_time_s = current_time_s;
        rt.anim_dirty_time_s = current_time_s;
    }

    float dist = 0.0f;
    if (player_feet) {
        dist = std::hypot(player_feet->x - npc_pos.x, player_feet->z - npc_pos.z);
    }
    rt.last_player_dist_m = dist;
    decision.player_dist_m = dist;

    const bool alerted = current_time_s < npc.alert_until_s;
    const bool combat_active = npc.has_target_sight || alerted || npc.state == "chase" ||
                               npc.state == "flee";

    NpcSimTier target_tier = NpcSimTier::Full;
    if (cfg.enabled && player_feet && !force_full) {
        const float full_exit = cfg.full_radius_m + cfg.hysteresis_m;
        const float red_exit = cfg.reduced_radius_m + cfg.hysteresis_m;
        if (combat_active) {
            // Active combat or alert stays Full within reduced radius, Reduced beyond.
            target_tier = (dist <= red_exit) ? NpcSimTier::Full : NpcSimTier::Reduced;
        } else {
            switch (rt.tier) {
                case NpcSimTier::Full:
                    if (dist > red_exit) {
                        target_tier = NpcSimTier::Sleep;
                    } else if (dist > full_exit) {
                        target_tier = NpcSimTier::Reduced;
                    } else {
                        target_tier = NpcSimTier::Full;
                    }
                    break;
                case NpcSimTier::Reduced:
                    if (dist <= cfg.full_radius_m) {
                        target_tier = NpcSimTier::Full;
                    } else if (dist > red_exit) {
                        target_tier = NpcSimTier::Sleep;
                    } else {
                        target_tier = NpcSimTier::Reduced;
                    }
                    break;
                case NpcSimTier::Sleep:
                    if (dist <= cfg.full_radius_m) {
                        target_tier = NpcSimTier::Full;
                    } else if (dist <= cfg.reduced_radius_m) {
                        target_tier = NpcSimTier::Reduced;
                    } else {
                        target_tier = NpcSimTier::Sleep;
                    }
                    break;
            }
        }
    }

    const NpcSimTier prev_tier = rt.tier;
    rt.tier = target_tier;
    decision.tier = target_tier;

    if (target_tier == NpcSimTier::Sleep) {
        if (prev_tier != NpcSimTier::Sleep) {
            rt.sleep_enter_time_s = current_time_s;
            rt.smoothed_speed_mps = 0.0f;
            rt.is_moving_anim = false;
            rt.is_stuck = false;
            rt.stuck_timer_s = 0.0;
        }
        decision.should_tick = false;
        decision.eff_dt = 0.0f;
        return decision;
    }

    if (prev_tier == NpcSimTier::Sleep && rt.sleep_enter_time_s > -1e8) {
        decision.just_woke = true;
        decision.sleep_elapsed_s =
            std::clamp(current_time_s - rt.sleep_enter_time_s, 0.0, kMaxSleepCatchupS);
        rt.sleep_enter_time_s = -1e9;
        rt.last_sim_time_s = current_time_s;
        rt.next_reduced_time_s = current_time_s;
        rt.anim_dirty_time_s = current_time_s;
        decision.should_tick = true;
        decision.eff_dt = static_cast<float>(dt);
        return decision;
    }

    if (target_tier == NpcSimTier::Reduced) {
        const double period = 1.0 / static_cast<double>((std::max)(1.0f, cfg.reduced_hz));
        if (prev_tier != NpcSimTier::Reduced) {
            rt.next_reduced_time_s = current_time_s + period * static_cast<double>(rt.phase_offset_01);
            rt.last_sim_time_s = current_time_s;
        }
        if (current_time_s < rt.next_reduced_time_s) {
            decision.should_tick = false;
            decision.eff_dt = 0.0f;
            return decision;
        }
        const double elapsed = std::clamp(current_time_s - rt.last_sim_time_s, dt, 0.5);
        rt.last_sim_time_s = current_time_s;
        rt.next_reduced_time_s = current_time_s + period;
        rt.anim_dirty_time_s = current_time_s;
        decision.should_tick = true;
        decision.eff_dt = static_cast<float>(elapsed);
        return decision;
    }

    // Full tier: run every tick.
    rt.last_sim_time_s = current_time_s;
    rt.anim_dirty_time_s = current_time_s;
    decision.should_tick = true;
    decision.eff_dt = static_cast<float>(dt);
    return decision;
}

bool fastForwardSleepingNpc(const SceneData& scene,
                            NpcAgentComponent& npc,
                            double elapsed_s,
                            float effective_move_speed,
                            Vec3& in_out_pos,
                            float& in_out_yaw) {
    if (elapsed_s <= 0.25 || effective_move_speed <= 0.05f) {
        return false;
    }
    float budget = static_cast<float>(elapsed_s) * effective_move_speed;
    if (budget <= 0.05f) {
        return false;
    }

    if (npc.has_move_goal && npc.state == "move_to") {
        const float dx = npc.move_goal.x - in_out_pos.x;
        const float dz = npc.move_goal.z - in_out_pos.z;
        const float dist = std::hypot(dx, dz);
        if (dist <= 0.45f) {
            return false;
        }
        const float step = (std::min)(dist, budget);
        const float nx = in_out_pos.x + (dx / dist) * step;
        const float nz = in_out_pos.z + (dz / dist) * step;
        const float ny = snapGroundHeight(scene, nx, nz, in_out_pos.y);
        in_out_pos = Vec3(nx, ny, nz);
        in_out_yaw = std::atan2(dx, dz);
        if (step >= dist - 0.45f) {
            npc.has_move_goal = false;
            npc.state = (npc.role == "patrol" && !npc.waypoints.empty()) ? "patrol" : "idle";
        }
        npc.current_path.clear();
        npc.path_index = 0;
        return true;
    }

    if (npc.role != "patrol" || npc.state != "patrol" || npc.waypoints.size() < 2) {
        return false;
    }

    const int n = static_cast<int>(npc.waypoints.size());
    int wp_idx = std::clamp(npc.waypoint_index, 0, n - 1);

    // For looped patrols, reduce budget modulo total perimeter so long sleep durations
    // remain O(N_waypoints) instead of looping hundreds of times.
    if (npc.loop_patrol) {
        float perimeter = 0.0f;
        for (int i = 0; i < n; ++i) {
            const Vec3& a = npc.waypoints[static_cast<size_t>(i)];
            const Vec3& b = npc.waypoints[static_cast<size_t>((i + 1) % n)];
            perimeter += std::hypot(b.x - a.x, b.z - a.z);
        }
        if (perimeter > 0.25f) {
            budget = std::fmod(budget, perimeter);
        }
    }

    Vec3 cur = in_out_pos;
    float heading_yaw = in_out_yaw;
    bool moved = false;
    const int max_hops = n + 2;
    for (int hop = 0; hop < max_hops && budget > 0.05f; ++hop) {
        const Vec3& target = npc.waypoints[static_cast<size_t>(wp_idx)];
        const float dx = target.x - cur.x;
        const float dz = target.z - cur.z;
        const float seg_len = std::hypot(dx, dz);
        if (seg_len > 1e-3f) {
            heading_yaw = std::atan2(dx, dz);
        }
        if (budget < seg_len) {
            const float t = budget / seg_len;
            cur.x += dx * t;
            cur.z += dz * t;
            moved = true;
            break;
        }
        cur.x = target.x;
        cur.z = target.z;
        budget -= seg_len;
        moved = true;
        if (wp_idx + 1 < n) {
            ++wp_idx;
        } else if (npc.loop_patrol) {
            wp_idx = 0;
        } else {
            npc.state = "idle";
            break;
        }
    }

    if (!moved) {
        return false;
    }

    cur.y = snapGroundHeight(scene, cur.x, cur.z, in_out_pos.y);
    in_out_pos = cur;
    in_out_yaw = heading_yaw;
    npc.waypoint_index = wp_idx;
    npc.current_path.clear();
    npc.path_index = 0;
    return true;
}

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
                                   float body_height) {
    NpcMoveResult result;
    const float dir_len = std::hypot(desired_dir.x, desired_dir.z);
    if (dir_len < 1e-5f || step_dist <= 1e-5f) {
        return result;
    }
    const Vec3 unit_dir(desired_dir.x / dir_len, 0.0f, desired_dir.z / dir_len);
    const Vec3 start_pos = in_out_pos;
    auto& rt = runtimeMap()[entity_id];
    const auto& cfg = mutableConfig();

    // Reduced tier: coarse proxy collision via NavGrid O(1) lookup, plus a single cheap
    // Jolt horizontal wall raycast when NavGrid is coarse or the cell is unwalkable
    // (prevents indoor NPCs from walking into thin interior walls or sinking into floors).
    auto* world = scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;
    if (tier == NpcSimTier::Reduced) {
        const bool need_jolt_guard =
            world && (!navigation().isBaked() || navigation().cellSize() > 0.35f ||
                      !navigation().isWalkable(start_pos.x, start_pos.z));
        if (need_jolt_guard) {
            ensureSelfColliderCache(scene, entity_id, character_id, rt.collider_cache);
        }
        auto tryReducedDir = [&](const Vec3& d_xz, Vec3& out_pos) -> bool {
            Vec3 cand = start_pos;
            const float tx = start_pos.x + d_xz.x * step_dist;
            const float tz = start_pos.z + d_xz.z * step_dist;
            if (!navigation().tryMoveAlongSurface(cand, tx, tz)) {
                return false;
            }
            if (need_jolt_guard) {
                const float probe = step_dist + (std::max)(0.30f, body_radius) + 0.15f;
                const Vec3 chest(start_pos.x, start_pos.y + 0.95f, start_pos.z);
                if (joltSegmentBlocked(scene, world, rt.collider_cache, chest, d_xz, probe)) {
                    return false;
                }
                snapInteriorFloor(scene, world, rt.collider_cache, cand);
            }
            out_pos = cand;
            return true;
        };

        Vec3 cand = start_pos;
        if (tryReducedDir(unit_dir, cand)) {
            in_out_pos = cand;
            result.moved = true;
            result.actual_displacement_m = std::hypot(cand.x - start_pos.x, cand.z - start_pos.z);
            result.move_dir = unit_dir;
            return result;
        }
        // Try angled coarse proxy detour (±45 deg).
        const float angles[2] = {rt.avoid_side * (kPi * 0.25f), -rt.avoid_side * (kPi * 0.25f)};
        for (float ang : angles) {
            const Vec3 alt_dir = rotateYawXZ(unit_dir, ang);
            Vec3 alt = start_pos;
            if (tryReducedDir(alt_dir, alt)) {
                in_out_pos = alt;
                result.moved = true;
                result.used_avoidance = true;
                result.actual_displacement_m = std::hypot(alt.x - start_pos.x, alt.z - start_pos.z);
                result.move_dir = alt_dir;
                return result;
            }
        }
        result.blocked = true;
        return result;
    }

    // Full tier: Jolt capsule sweep with cached self-collider handles.
    const float capsule_height = body_height - kAgentStepClearance;
    if (!world || body_radius <= 1e-4f || capsule_height <= 1e-3f) {
        Vec3 next = start_pos;
        if (!navigation().tryMoveAlongSurface(
                next, start_pos.x + unit_dir.x * step_dist, start_pos.z + unit_dir.z * step_dist)) {
            result.blocked = true;
            return result;
        }
        in_out_pos = next;
        result.moved = true;
        result.actual_displacement_m = std::hypot(next.x - start_pos.x, next.z - start_pos.z);
        result.move_dir = unit_dir;
        return result;
    }

    ensureSelfColliderCache(scene, entity_id, character_id, rt.collider_cache);
    const float radius = (std::min)(body_radius, 0.5f * capsule_height);
    std::vector<RayTrophiSim::JoltIntegration::RaycastHit> hits;

    auto capsuleClear = [&](const Vec3& from,
                            const Vec3& dir_xz,
                            float sweep_dist,
                            Vec3& block_normal) -> bool {
        if (sweep_dist < 1e-5f) {
            return true;
        }
        const Vec3 center(from.x, from.y + kAgentStepClearance + 0.5f * capsule_height, from.z);
        world->capsuleCastAll(center, radius, capsule_height, dir_xz,
                              sweep_dist + kAgentSkin, rt.collider_cache.ignore_handles, hits);
        for (const auto& h : hits) {
            if (rt.collider_cache.self_names.count(
                    scene.rigid_body_system->sourceNameForHandle(h.body)) > 0) {
                continue;
            }
            Vec3 n(h.normal.x, 0.0f, h.normal.z);
            const float nl = n.length();
            n = nl > 1e-4f ? n / nl : Vec3(0.0f);
            if (h.distance <= 1e-4f) {
                if (nl > 1e-4f && dir_xz.dot(n) < -0.05f) {
                    block_normal = n;
                    return false;
                }
                continue;
            }
            block_normal = n;
            return false;
        }
        return true;
    };

    auto tryStepDir = [&](const Vec3& dir_xz, float dist, float probe_dist,
                          Vec3& out_pos, Vec3& block_normal) -> bool {
        Vec3 cand = start_pos;
        if (!navigation().tryMoveAlongSurface(
                cand, start_pos.x + dir_xz.x * dist, start_pos.z + dir_xz.z * dist)) {
            block_normal = Vec3(-dir_xz.x, 0.0f, -dir_xz.z);
            return false;
        }
        if (!capsuleClear(start_pos, dir_xz, probe_dist, block_normal)) {
            return false;
        }
        snapInteriorFloor(scene, world, rt.collider_cache, cand);
        out_pos = cand;
        return true;
    };

    auto smoothHeading = [&](const Vec3& raw_dir) -> Vec3 {
        if (!rt.has_smooth_heading) {
            rt.smooth_heading = raw_dir;
            rt.has_smooth_heading = true;
            return raw_dir;
        }
        const float blend = std::clamp(eff_dt * 6.5f, 0.08f, 0.45f);
        Vec3 mixed(rt.smooth_heading.x + (raw_dir.x - rt.smooth_heading.x) * blend,
                   0.0f,
                   rt.smooth_heading.z + (raw_dir.z - rt.smooth_heading.z) * blend);
        const float ml = std::hypot(mixed.x, mixed.z);
        if (ml > 1e-4f) {
            rt.smooth_heading = Vec3(mixed.x / ml, 0.0f, mixed.z / ml);
        } else {
            rt.smooth_heading = raw_dir;
        }
        return rt.smooth_heading;
    };

    // If an active detour commitment is running, hold it for at least kAvoidMinHoldS
    // before checking whether the direct path has cleanly reopened (stops boundary ping-pong).
    Vec3 block_normal(0.0f, 0.0f, 0.0f);
    Vec3 next_pos = start_pos;
    if (cfg.whisker_avoidance && current_time_s < rt.avoid_commit_until_s) {
        if (current_time_s >= rt.avoid_min_until_s) {
            const float reopen_probe = (std::max)(step_dist * 3.0f, radius * 2.4f);
            Vec3 direct_norm(0.0f);
            if (tryStepDir(unit_dir, step_dist, reopen_probe, next_pos, direct_norm)) {
                rt.avoid_commit_until_s = -1e9;
                rt.avoid_min_until_s = -1e9;
                in_out_pos = next_pos;
                result.moved = true;
                result.actual_displacement_m = std::hypot(next_pos.x - start_pos.x,
                                                          next_pos.z - start_pos.z);
                result.move_dir = smoothHeading(unit_dir);
                return result;
            }
        }
        // Keep following committed detour direction if still clear.
        Vec3 commit_norm(0.0f);
        if (tryStepDir(rt.avoid_dir, step_dist, step_dist, next_pos, commit_norm)) {
            in_out_pos = next_pos;
            result.moved = true;
            result.used_avoidance = true;
            result.actual_displacement_m = std::hypot(next_pos.x - start_pos.x,
                                                      next_pos.z - start_pos.z);
            result.move_dir = smoothHeading(rt.avoid_dir);
            return result;
        }
        rt.avoid_commit_until_s = -1e9;
        rt.avoid_min_until_s = -1e9;
    }

    // 1. Fast path: try direct desired step (zero extra whisker cost when unobstructed).
    if (tryStepDir(unit_dir, step_dist, step_dist, next_pos, block_normal)) {
        in_out_pos = next_pos;
        result.moved = true;
        result.actual_displacement_m = std::hypot(next_pos.x - start_pos.x,
                                                  next_pos.z - start_pos.z);
        result.move_dir = smoothHeading(unit_dir);
        return result;
    }

    // 2. Meaningful tangent slide (rejects millimeter-scale grinding against flat walls).
    if (block_normal.length() > 1e-4f) {
        const Vec3 delta = unit_dir * step_dist;
        const Vec3 tangent = delta - block_normal * delta.dot(block_normal);
        const float tangent_len = std::hypot(tangent.x, tangent.z);
        if (tangent_len >= step_dist * kMinTangentRatio) {
            const Vec3 t_dir(tangent.x / tangent_len, 0.0f, tangent.z / tangent_len);
            Vec3 slid_norm(0.0f);
            if (tryStepDir(t_dir, tangent_len, tangent_len, next_pos, slid_norm)) {
                in_out_pos = next_pos;
                result.moved = true;
                result.actual_displacement_m = std::hypot(next_pos.x - start_pos.x,
                                                          next_pos.z - start_pos.z);
                result.move_dir = smoothHeading(t_dir);
                return result;
            }
        }
    }

    // 3. Reactive local obstacle avoidance (whisker +-30/60/90 deg capsule probes).
    if (cfg.whisker_avoidance) {
        static constexpr float kWhiskerDegs[3] = {30.0f, 60.0f, 90.0f};
        const float lookahead = (std::max)(step_dist * 2.5f, radius * 1.8f);
        const int first_side = (rt.avoid_side >= 0) ? 1 : -1;
        const int sides[2] = {first_side, -first_side};
        for (float deg : kWhiskerDegs) {
            const float rad = deg * (kPi / 180.0f);
            for (int side : sides) {
                const Vec3 probe_dir = rotateYawXZ(unit_dir, static_cast<float>(side) * rad);
                Vec3 probe_norm(0.0f);
                if (tryStepDir(probe_dir, step_dist, lookahead, next_pos, probe_norm)) {
                    rt.avoid_side = side;
                    rt.avoid_dir = probe_dir;
                    rt.avoid_min_until_s = current_time_s + kAvoidMinHoldS;
                    rt.avoid_commit_until_s = current_time_s + kAvoidCommitDurationS;
                    in_out_pos = next_pos;
                    result.moved = true;
                    result.used_avoidance = true;
                    result.actual_displacement_m = std::hypot(next_pos.x - start_pos.x,
                                                              next_pos.z - start_pos.z);
                    result.move_dir = smoothHeading(probe_dir);
                    return result;
                }
            }
        }
    }

    PhysicalAnimation::blocked(character_id, unit_dir.x * step_dist, unit_dir.z * step_dist, eff_dt);
    result.blocked = true;
    return result;
}

NpcProgressReport updateNpcLocomotionProgress(const std::string& entity_id,
                                              const NpcAgentComponent& npc,
                                              const Vec3& prev_pos,
                                              const Vec3& new_pos,
                                              const Vec3& goal_pos,
                                              bool wants_move,
                                              bool move_blocked,
                                              float effective_move_speed,
                                              float eff_dt,
                                              double current_time_s) {
    NpcProgressReport report;
    auto& rt = runtimeMap()[entity_id];
    const auto& cfg = mutableConfig();

    const float disp = std::hypot(new_pos.x - prev_pos.x, new_pos.z - prev_pos.z);
    const float inst_speed = (eff_dt > 1e-4f) ? (disp / eff_dt) : 0.0f;
    const float alpha = std::clamp(eff_dt * 8.0f, 0.15f, 1.0f);
    rt.smoothed_speed_mps = rt.smoothed_speed_mps * (1.0f - alpha) + inst_speed * alpha;

    const float enter_thresh = (std::max)(cfg.min_walk_speed_mps,
                                          effective_move_speed * cfg.min_walk_speed_ratio);
    const float exit_thresh = enter_thresh * 0.65f;

    if (move_blocked) {
        rt.blocked_streak_s += static_cast<double>(eff_dt);
    } else {
        rt.blocked_streak_s = 0.0;
    }

    if (!wants_move) {
        rt.is_moving_anim = false;
    } else if (rt.blocked_streak_s >= kAnimDropGraceS) {
        rt.is_moving_anim = false;
    } else if (rt.is_moving_anim) {
        rt.is_moving_anim = (rt.smoothed_speed_mps >= exit_thresh);
    } else {
        rt.is_moving_anim = !move_blocked &&
                            (rt.smoothed_speed_mps >= enter_thresh) &&
                            (inst_speed >= enter_thresh * 0.75f);
    }

    if (!wants_move) {
        rt.stuck_timer_s = 0.0;
        rt.low_speed_timer_s = 0.0;
        rt.goal_progress_timer_s = 0.0;
        rt.has_tracked_goal = false;
        rt.is_stuck = false;
        rt.has_progress_anchor = false;
        report.is_moving_anim = false;
        report.smoothed_speed_mps = rt.smoothed_speed_mps;
        report.stuck_count = rt.stuck_count;
        return report;
    }

    const float dist_to_goal = std::hypot(goal_pos.x - new_pos.x, goal_pos.z - new_pos.z);
    if (!rt.has_tracked_goal ||
        std::hypot(goal_pos.x - rt.tracked_goal.x, goal_pos.z - rt.tracked_goal.z) > 0.5f) {
        rt.tracked_goal = goal_pos;
        rt.has_tracked_goal = true;
        rt.best_goal_dist_m = dist_to_goal;
        rt.goal_progress_timer_s = 0.0;
    } else if (dist_to_goal < rt.best_goal_dist_m - kGoalProgressMinDeltaM) {
        rt.best_goal_dist_m = dist_to_goal;
        rt.goal_progress_timer_s = 0.0;
        rt.is_stuck = false;
        rt.stuck_count = 0;
    } else {
        rt.goal_progress_timer_s += static_cast<double>(eff_dt);
    }

    if (!rt.has_progress_anchor) {
        rt.progress_anchor = new_pos;
        rt.has_progress_anchor = true;
        rt.stuck_timer_s = 0.0;
        rt.low_speed_timer_s = 0.0;
    }

    const float net_progress = std::hypot(new_pos.x - rt.progress_anchor.x,
                                          new_pos.z - rt.progress_anchor.z);
    if (net_progress >= cfg.stuck_min_progress_m) {
        rt.progress_anchor = new_pos;
        rt.stuck_timer_s = 0.0;
        rt.low_speed_timer_s = 0.0;
    } else {
        rt.stuck_timer_s += static_cast<double>(eff_dt);
        if (rt.smoothed_speed_mps < enter_thresh || move_blocked) {
            rt.low_speed_timer_s += static_cast<double>(eff_dt);
        } else {
            rt.low_speed_timer_s = (std::max)(0.0, rt.low_speed_timer_s - static_cast<double>(eff_dt));
        }
    }

    const bool window_failed = rt.stuck_timer_s >= static_cast<double>(cfg.stuck_window_s);
    const bool stalled = rt.low_speed_timer_s >= static_cast<double>(cfg.stuck_window_s) * 0.75;
    // Catches back-and-forth oscillation around an obstacle/pole sitting on the goal
    // even when instantaneous walking speed is high.
    const bool orbiting_goal = rt.goal_progress_timer_s >= kGoalProgressWindowS;
    if (window_failed || stalled || orbiting_goal) {
        rt.is_stuck = true;
        if (window_failed || stalled) {
            rt.is_moving_anim = false;
        }
        ++rt.stuck_count;
        rt.stuck_timer_s = 0.0;
        rt.low_speed_timer_s = 0.0;
        rt.goal_progress_timer_s = 0.0;
        rt.progress_anchor = new_pos;
        rt.avoid_side = -rt.avoid_side;
        rt.avoid_commit_until_s = -1e9;
        rt.avoid_min_until_s = -1e9;
        report.request_repath = true;

        if (cfg.regional_fine_nav && current_time_s >= rt.next_fine_nav_time_s) {
            report.request_fine_nav = true;
            rt.next_fine_nav_time_s = current_time_s + 1.5;
        }
        const bool waypoint_occupied = (npc.state == "patrol" && dist_to_goal <= 2.4f && orbiting_goal);
        if (npc.state == "patrol" && (waypoint_occupied || rt.stuck_count >= 2)) {
            report.skip_waypoint = true;
            rt.stuck_count = 0;
            rt.has_tracked_goal = false;
        } else if (npc.state == "move_to" && rt.stuck_count >= 3) {
            report.abandon_goal = true;
            rt.stuck_count = 0;
            rt.has_tracked_goal = false;
        }
    }

    report.is_moving_anim = rt.is_moving_anim;
    report.is_stuck = rt.is_stuck;
    report.smoothed_speed_mps = rt.smoothed_speed_mps;
    report.stuck_count = rt.stuck_count;
    return report;
}

NpcDutyDecision evaluateNpcPatrolDuty(SceneData& scene,
                                      const std::string& entity_id,
                                      NpcAgentComponent& npc,
                                      const NpcAtmosphereState& atmos,
                                      const Vec3& pos,
                                      float current_yaw,
                                      bool combat_or_alert,
                                      double current_time_s) {
    NpcDutyDecision out;
    out.scan_yaw_rad = current_yaw;
    auto& rt = runtimeMap()[entity_id];
    const auto& cfg = mutableConfig();

    if (combat_or_alert || npc.state != "patrol" || npc.has_move_goal) {
        rt.dwell_until_s = -1e9;
        return out;
    }

    // Active dwell & look-around scan at patrol waypoint or shelter.
    if (current_time_s < rt.dwell_until_s) {
        out.hold_dwell = true;
        const double elapsed = (std::max)(0.0, current_time_s - rt.dwell_start_s);
        // Gentle slow head/body scan (±24 deg) while holding post.
        const float scan_amp = (atmos.daylight < 0.35f) ? 0.50f : 0.40f;
        const float scan_freq = (atmos.daylight < 0.35f) ? 0.75f : 1.05f;
        out.scan_yaw_rad = rt.dwell_base_yaw +
                           std::sin(static_cast<float>(elapsed) * scan_freq) * scan_amp;
        return out;
    }

    // When weather urgency is high and the guard is exposed, prefer the nearest
    // sheltered patrol waypoint (cached overhead cover test).
    if (cfg.weather_duty_enabled && atmos.shelter_urgency >= 0.45f && !atmos.sheltered &&
        npc.waypoints.size() >= 2 && current_time_s >= rt.next_shelter_redirect_s) {
        if (rt.cached_wp_count != npc.waypoints.size()) {
            rt.wp_sheltered.assign(npc.waypoints.size(), false);
            for (size_t i = 0; i < npc.waypoints.size(); ++i) {
                rt.wp_sheltered[i] = isWorldPointSheltered(scene, npc.waypoints[i]);
            }
            rt.cached_wp_count = npc.waypoints.size();
        }
        int best_idx = -1;
        float best_dist_sq = 1e30f;
        for (size_t i = 0; i < npc.waypoints.size(); ++i) {
            if (!rt.wp_sheltered[i]) {
                continue;
            }
            const float dx = npc.waypoints[i].x - pos.x;
            const float dz = npc.waypoints[i].z - pos.z;
            const float dsq = dx * dx + dz * dz;
            if (dsq < best_dist_sq) {
                best_dist_sq = dsq;
                best_idx = static_cast<int>(i);
            }
        }
        if (best_idx >= 0 && best_idx != npc.waypoint_index) {
            npc.waypoint_index = best_idx;
            npc.current_path.clear();
            npc.path_index = 0;
        }
        rt.next_shelter_redirect_s = current_time_s + 4.0;
    }

    return out;
}

void onNpcReachedPatrolWaypoint(const std::string& entity_id,
                                const NpcAtmosphereState& atmos,
                                float current_yaw,
                                double current_time_s) {
    const auto& cfg = mutableConfig();
    if (cfg.patrol_dwell_s <= 0.05f) {
        return;
    }
    auto& rt = runtimeMap()[entity_id];
    const float scale = cfg.weather_duty_enabled ? atmos.dwell_scale : 1.0f;
    const double duration = std::clamp(static_cast<double>(cfg.patrol_dwell_s * scale), 0.0, 14.0);
    if (duration <= 0.05) {
        rt.dwell_until_s = -1e9;
        return;
    }
    rt.dwell_start_s = current_time_s;
    rt.dwell_until_s = current_time_s + duration;
    rt.dwell_base_yaw = current_yaw;
}

void recordNpcStationary(const std::string& entity_id,
                         const Vec3& pos,
                         double /*current_time_s*/) {
    auto& rt = runtimeMap()[entity_id];
    rt.smoothed_speed_mps *= 0.25f;
    if (rt.smoothed_speed_mps < 0.01f) {
        rt.smoothed_speed_mps = 0.0f;
    }
    rt.is_moving_anim = false;
    rt.is_stuck = false;
    rt.stuck_timer_s = 0.0;
    rt.low_speed_timer_s = 0.0;
    rt.goal_progress_timer_s = 0.0;
    rt.has_tracked_goal = false;
    rt.blocked_streak_s = 0.0;
    rt.has_smooth_heading = false;
    rt.progress_anchor = pos;
    rt.has_progress_anchor = true;
}

bool shouldUpdateNpcAnimation(const std::string& entity_id, double current_time_s) {
    const auto it = runtimeMap().find(entity_id);
    if (it == runtimeMap().end()) {
        return true;
    }
    const auto& rt = it->second;
    if (rt.tier == NpcSimTier::Sleep) {
        return false;
    }
    if (rt.tier == NpcSimTier::Reduced) {
        return std::abs(current_time_s - rt.anim_dirty_time_s) < 1e-4;
    }
    return true;
}

nlohmann::json npcLocomotionStatusJson(const std::string& entity_id) {
    const auto it = runtimeMap().find(entity_id);
    if (it == runtimeMap().end()) {
        return nlohmann::json{
            {"tier", "full"},
            {"speed_mps", 0.0f},
            {"moving", false},
            {"stuck", false},
            {"stuck_count", 0},
            {"player_dist_m", 0.0f}
        };
    }
    const auto& rt = it->second;
    return nlohmann::json{
        {"tier", npcSimTierName(rt.tier)},
        {"speed_mps", rt.smoothed_speed_mps},
        {"moving", rt.is_moving_anim},
        {"stuck", rt.is_stuck},
        {"stuck_count", rt.stuck_count},
        {"avoid_side", rt.avoid_side},
        {"player_dist_m", rt.last_player_dist_m}
    };
}

void resetNpcLocomotionRuntime() {
    runtimeMap().clear();
    geometryCacheMap().clear();
}

} // namespace Game
