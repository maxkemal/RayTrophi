#include "Game/GameNpc.h"

#include "Game/GameCombat.h"
#include "Game/GameComponents.h"
#include "Api/RtApiAnimation.h"
#include "Game/GameNavigation.h"
#include "Game/GameRl.h"
#include "Matrix4x4.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>

namespace Game {
namespace {

#include <set>
#include <unordered_set>
constexpr float kPi = 3.14159265358979323846f;
constexpr size_t kMaxNpcWaypoints = 64;

bool parseVec3Field(const nlohmann::json& j, Vec3& out) {
    if (!j.is_array() || j.size() != 3 || !j[0].is_number() || !j[1].is_number() ||
        !j[2].is_number()) {
        return false;
    }
    const float x = j[0].get<float>();
    const float y = j[1].get<float>();
    const float z = j[2].get<float>();
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        return false;
    }
    out = Vec3(x, y, z);
    return true;
}

nlohmann::json vec3ToJson(const Vec3& v) {
    return nlohmann::json::array({v.x, v.y, v.z});
}

bool validNpcRole(const std::string& role) {
    return role == "idle" || role == "patrol" || role == "guard" ||
           role == "chase" || role == "flee";
}

bool validNpcState(const std::string& state) {
    return state == "idle" || state == "patrol" || state == "chase" ||
           state == "flee" || state == "move_to";
}

Vec3 computeLocalFootCenter(const TriangleMesh& mesh) {
    if (!mesh.geometry) {
        return Vec3(0.0f, 0.0f, 0.0f);
    }
    const size_t n = mesh.geometry->get_positions_orig_count();
    const Vec3* pts = mesh.geometry->get_positions_orig();
    if (n == 0 || !pts) {
        return Vec3(0.0f, 0.0f, 0.0f);
    }
    Vec3 lo = pts[0];
    Vec3 hi = pts[0];
    for (size_t i = 1; i < n; ++i) {
        lo.x = (std::min)(lo.x, pts[i].x);
        lo.y = (std::min)(lo.y, pts[i].y);
        lo.z = (std::min)(lo.z, pts[i].z);
        hi.x = (std::max)(hi.x, pts[i].x);
        hi.y = (std::max)(hi.y, pts[i].y);
        hi.z = (std::max)(hi.z, pts[i].z);
    }
    return Vec3((lo.x + hi.x) * 0.5f, lo.y, (lo.z + hi.z) * 0.5f);
}

void setWorldPositionAndYaw(Transform& transform,
                            const Vec3& local_foot,
                            const Vec3& world_pos,
                            float yaw_rad) {
    Matrix4x4 final_mat = transform.current * transform.base;
    const float sx = Vec3(final_mat.m[0][0], final_mat.m[1][0], final_mat.m[2][0]).length();
    const float sy = Vec3(final_mat.m[0][1], final_mat.m[1][1], final_mat.m[2][1]).length();
    const float sz = Vec3(final_mat.m[0][2], final_mat.m[1][2], final_mat.m[2][2]).length();
    const float safe_sx = sx > 1e-5f ? sx : 1.0f;
    const float safe_sy = sy > 1e-5f ? sy : 1.0f;
    const float safe_sz = sz > 1e-5f ? sz : 1.0f;

    const float c = std::cos(yaw_rad);
    const float s = std::sin(yaw_rad);

    Matrix4x4 rot_scale = Matrix4x4::identity();
    rot_scale.m[0][0] = c * safe_sx;
    rot_scale.m[2][0] = -s * safe_sx;
    rot_scale.m[1][1] = safe_sy;
    rot_scale.m[0][2] = s * safe_sz;
    rot_scale.m[2][2] = c * safe_sz;

    const Vec3 offset = rot_scale.transform_vector(local_foot);
    rot_scale.m[0][3] = world_pos.x - offset.x;
    rot_scale.m[1][3] = world_pos.y - offset.y;
    rot_scale.m[2][3] = world_pos.z - offset.z;
    transform.setCurrent(rot_scale * transform.base.inverse());
}

float extractYawRad(const Matrix4x4& mat) {
    return std::atan2(mat.m[0][2], mat.m[2][2]);
}

float wrapAngle(float a) {
    while (a > kPi) {
        a -= 2.0f * kPi;
    }
    while (a < -kPi) {
        a += 2.0f * kPi;
    }
    return a;
}

bool hasLineOfSight(SceneData& scene,
                    const std::string& self_id,
                    const std::string& target_id,
                    const Vec3& eye,
                    const Vec3& target_pos) {
    if (!scene.rigid_body_system || !scene.rigid_body_system->sharedWorld()) {
        return true;
    }
    Vec3 delta = target_pos - eye;
    const float dist = delta.length();
    if (dist < 1e-3f) {
        return true;
    }
    Vec3 dir = delta / dist;
    RayTrophiSim::JoltIntegration::RaycastHit hit;
    if (!scene.rigid_body_system->sharedWorld()->raycast(
            eye + dir * 0.35f, dir, (std::max)(0.1f, dist - 0.5f), hit)) {
        return true;
    }
    const std::string hit_name = scene.rigid_body_system->sourceNameForHandle(hit.body);
    return hit_name == self_id || (!target_id.empty() && hit_name == target_id);
}

} // namespace

bool parseNpcAgentJson(const std::string& entity_id,
                       const nlohmann::json& spec,
                       NpcAgentComponent& out,
                       std::string& error) {
    if (!spec.is_object()) {
        error = "npc_agent_must_be_object: " + entity_id;
        return false;
    }
    NpcAgentComponent npc;
    npc.enabled = spec.value("enabled", true);
    if (spec.contains("role") && spec["role"].is_string()) {
        const std::string r = spec["role"].get<std::string>();
        if (!validNpcRole(r)) {
            error = "invalid_npc_role: " + r;
            return false;
        }
        npc.role = r;
    }
    if (spec.contains("move_speed") && spec["move_speed"].is_number()) {
        npc.move_speed = std::clamp(spec["move_speed"].get<float>(), 0.0f, 30.0f);
    }
    if (spec.contains("turn_speed_deg") && spec["turn_speed_deg"].is_number()) {
        npc.turn_speed_deg = std::clamp(spec["turn_speed_deg"].get<float>(), 10.0f, 1440.0f);
    }
    if (spec.contains("sight_range") && spec["sight_range"].is_number()) {
        npc.sight_range = std::clamp(spec["sight_range"].get<float>(), 0.0f, 200.0f);
    }
    if (spec.contains("sight_fov_deg") && spec["sight_fov_deg"].is_number()) {
        npc.sight_fov_deg = std::clamp(spec["sight_fov_deg"].get<float>(), 10.0f, 360.0f);
    }
    if (spec.contains("stop_distance") && spec["stop_distance"].is_number()) {
        npc.stop_distance = std::clamp(spec["stop_distance"].get<float>(), 0.2f, 20.0f);
    }
    if (spec.contains("lose_target_s") && spec["lose_target_s"].is_number()) {
        npc.lose_target_s = std::clamp(spec["lose_target_s"].get<float>(), 0.2f, 60.0f);
    }
    if (spec.contains("target_entity") && spec["target_entity"].is_string()) {
        npc.target_entity = spec["target_entity"].get<std::string>();
    }
    if (spec.contains("loop_patrol") && spec["loop_patrol"].is_boolean()) {
        npc.loop_patrol = spec["loop_patrol"].get<bool>();
    }
    if (spec.contains("on_spot_event") && spec["on_spot_event"].is_string()) {
        npc.on_spot_event = spec["on_spot_event"].get<std::string>();
    }
    if (spec.contains("on_lose_event") && spec["on_lose_event"].is_string()) {
        npc.on_lose_event = spec["on_lose_event"].get<std::string>();
    }
    if (spec.contains("on_reach_event") && spec["on_reach_event"].is_string()) {
        npc.on_reach_event = spec["on_reach_event"].get<std::string>();
    }
    if (spec.contains("weapon") && !spec["weapon"].is_null()) {
        if (!normalizeNpcWeaponJson(entity_id, spec["weapon"], npc.weapon, error)) {
            return false;
        }
    }
    if (spec.contains("waypoints")) {
        if (!spec["waypoints"].is_array() || spec["waypoints"].size() > kMaxNpcWaypoints) {
            error = "invalid_npc_waypoints: " + entity_id;
            return false;
        }
        for (const auto& pt : spec["waypoints"]) {
            Vec3 v;
            if (!parseVec3Field(pt, v)) {
                error = "invalid_npc_waypoint_vec3: " + entity_id;
                return false;
            }
            npc.waypoints.push_back(v);
        }
    }
    npc.state = (npc.role == "patrol" && !npc.waypoints.empty()) ? "patrol" : "idle";
    out = std::move(npc);
    return true;
}

nlohmann::json serializeNpcAgentJson(const NpcAgentComponent& npc, bool include_runtime) {
    nlohmann::json j = nlohmann::json::object();
    j["enabled"] = true;
    j["role"] = npc.role;
    j["move_speed"] = npc.move_speed;
    j["turn_speed_deg"] = npc.turn_speed_deg;
    j["sight_range"] = npc.sight_range;
    j["sight_fov_deg"] = npc.sight_fov_deg;
    j["stop_distance"] = npc.stop_distance;
    j["lose_target_s"] = npc.lose_target_s;
    j["target_entity"] = npc.target_entity;
    nlohmann::json wps = nlohmann::json::array();
    for (const auto& pt : npc.waypoints) {
        wps.push_back(vec3ToJson(pt));
    }
    j["waypoints"] = std::move(wps);
    j["loop_patrol"] = npc.loop_patrol;
    j["on_spot_event"] = npc.on_spot_event;
    j["on_lose_event"] = npc.on_lose_event;
    j["on_reach_event"] = npc.on_reach_event;
    if (!npc.weapon.is_null()) {
        j["weapon"] = npc.weapon;
    }
    if (include_runtime) {
        j["state"] = npc.state;
        j["waypoint_index"] = npc.waypoint_index;
        j["has_target_sight"] = npc.has_target_sight;
        j["has_move_goal"] = npc.has_move_goal;
        if (npc.has_move_goal) {
            j["move_goal"] = vec3ToJson(npc.move_goal);
        }
        j["path_length"] = npc.current_path.size();
    }
    return j;
}

void tickNpcAgents(SceneData& scene,
                   std::map<std::string, EntityRecord, std::less<>>& entities,
                   double dt,
                   double current_time_s,
                   const Vec3* player_feet,
                   std::vector<Event>& emitted) {
    if (dt <= 0.0) {
        return;
    }
    const float fdt = static_cast<float>(dt);

    // Auto-bake NavGrid once on first NPC tick (e.g. when a saved .rtp opens in RayTrophiPlayer).
    static size_t s_last_auto_bake_obj_count = 0;
    if (!navigation().isBaked() && !entities.empty() && !scene.world.objects.empty() &&
        scene.world.objects.size() != s_last_auto_bake_obj_count) {
        bool any_npc = false;
        for (const auto& kv : entities) {
            if (kv.second.npc_agent.enabled) {
                any_npc = true;
                break;
            }
        }
        if (any_npc) {
            s_last_auto_bake_obj_count = scene.world.objects.size();
            NavGridConfig auto_cfg;
            std::string auto_err;
            (void)navigation().bake(scene, auto_cfg, auto_err);
        }
    }

    for (auto& kv : entities) {
        auto& rec = kv.second;
        auto& npc = rec.npc_agent;
        if (!npc.enabled || (rec.health.enabled && rec.health.dead)) {
            continue; // a dead NPC neither perceives nor moves until it is respawned
        }
        auto* mesh = scene.getFlatNodeMesh(rec.entity_id);
        if (!mesh || !mesh->transform) {
            continue;
        }

        const Matrix4x4 final_mat = mesh->transform->getFinal();
        const Vec3 local_foot = computeLocalFootCenter(*mesh);
        Vec3 pos = final_mat.transform_point(local_foot);
        const auto stepOrigin = pos;
        const auto emitStep = [&]() {
            const float travel = std::hypot(pos.x - stepOrigin.x, pos.z - stepOrigin.z);
            if (travel <= 1.e-4f || travel > 2.5f) {
                return;
            }
            constexpr float stride = 0.65f;
            npc.stride_distance_m += travel;
            if (npc.stride_distance_m < stride) {
                return;
            }
            npc.stride_distance_m = std::fmod(npc.stride_distance_m, stride);
            Event stepEvent;
            stepEvent.type = "npc.footstep";
            stepEvent.target = rec.entity_id;
            stepEvent.time_s = current_time_s;
            stepEvent.position[0] = pos.x;
            stepEvent.position[1] = pos.y;
            stepEvent.position[2] = pos.z;
            stepEvent.value = travel / fdt;
            emitted.push_back(std::move(stepEvent));
        };
        float yaw = extractYawRad(final_mat);
        Vec3 forward(std::sin(yaw), 0.0f, std::cos(yaw));

        // 1. Resolve target position & perception.
        bool has_target_pos = false;
        Vec3 target_pos(0.0f, 0.0f, 0.0f);
        if (npc.target_entity == "player" || npc.target_entity.empty()) {
            if (player_feet) {
                target_pos = *player_feet;
                has_target_pos = true;
            }
        } else if (const auto* target_mesh = scene.getFlatNodeMesh(npc.target_entity)) {
            if (target_mesh->transform) {
                const Matrix4x4 tm = target_mesh->transform->getFinal();
                target_pos = Vec3(tm.m[0][3], tm.m[1][3], tm.m[2][3]);
                has_target_pos = true;
            }
        }

        bool sees_target = false;
        float target_dist = 0.0f;
        if (has_target_pos && npc.sight_range > 0.0f && npc.role != "idle") {
            Vec3 to_target = target_pos - pos;
            Vec3 flat_to(to_target.x, 0.0f, to_target.z);
            target_dist = flat_to.length();
            if (target_dist <= npc.sight_range) {
                bool in_fov = true;
                if (target_dist > 1e-3f && npc.sight_fov_deg < 359.0f) {
                    Vec3 dir = flat_to / target_dist;
                    const float cos_half = std::cos((npc.sight_fov_deg * 0.5f) * (kPi / 180.0f));
                    in_fov = (forward.x * dir.x + forward.z * dir.z) >= cos_half;
                }
                if (in_fov) {
                    sees_target = hasLineOfSight(
                        scene,
                        rec.entity_id,
                        npc.target_entity,
                        pos + Vec3(0.0f, 1.2f, 0.0f),
                        target_pos + Vec3(0.0f, 1.0f, 0.0f)
                    );
                }
            }
        }

        if (sees_target) {
            if (!npc.has_target_sight && !npc.on_spot_event.empty()) {
                Event ev;
                ev.type = npc.on_spot_event;
                ev.target = rec.entity_id;
                ev.other = npc.target_entity;
                ev.value = static_cast<double>(target_dist);
                ev.time_s = current_time_s;
                emitted.push_back(std::move(ev));
            }
            npc.has_target_sight = true;
            npc.last_seen_time_s = current_time_s;
            if (npc.role == "flee") {
                npc.state = "flee";
            } else if (npc.role == "chase" || npc.role == "guard" || npc.role == "patrol") {
                npc.state = "chase";
            }
        } else if (npc.has_target_sight &&
                   (current_time_s - npc.last_seen_time_s) >= static_cast<double>(npc.lose_target_s)) {
            npc.has_target_sight = false;
            if (!npc.on_lose_event.empty()) {
                Event ev;
                ev.type = npc.on_lose_event;
                ev.target = rec.entity_id;
                ev.other = npc.target_entity;
                ev.time_s = current_time_s;
                emitted.push_back(std::move(ev));
            }
            if (!npc.has_move_goal) {
                npc.state = (npc.role == "patrol" && !npc.waypoints.empty()) ? "patrol" : "idle";
            }
        }

        // 2. Determine active goal position.
        bool want_move = false;
        Vec3 goal = pos;
        if (npc.has_move_goal) {
            npc.state = "move_to";
            goal = npc.move_goal;
            want_move = true;
        } else if (npc.state == "chase" && has_target_pos) {
            goal = target_pos;
            want_move = (target_dist > npc.stop_distance);
        } else if (npc.state == "flee" && has_target_pos) {
            Vec3 away = pos - target_pos;
            away.y = 0.0f;
            const float len = away.length();
            if (len > 1e-3f) {
                goal = pos + (away / len) * 6.0f;
            } else {
                goal = pos + Vec3(6.0f, 0.0f, 0.0f);
            }
            want_move = true;
        } else if (npc.role == "patrol" && !npc.waypoints.empty()) {
            npc.state = "patrol";
            if (npc.waypoint_index < 0 ||
                npc.waypoint_index >= static_cast<int>(npc.waypoints.size())) {
                npc.waypoint_index = 0;
            }
            goal = npc.waypoints[static_cast<size_t>(npc.waypoint_index)];
            want_move = true;
        }

        if (!want_move || npc.move_speed <= 0.0f) {
            continue;
        }

        // 2b. Live PolicyBrain override when a trained MLP policy is attached to this NPC.
        float policy_move = 0.0f;
        float policy_turn = 0.0f;
        if (rl().evaluateAttachedPolicy(scene, rec.entity_id, goal, player_feet, policy_move, policy_turn)) {
            const float turn_rad = npc.turn_speed_deg * (kPi / 180.0f) * fdt;
            yaw = wrapAngle(yaw + policy_turn * turn_rad);
            const Vec3 pdir(std::sin(yaw), 0.0f, std::cos(yaw));
            const float nx = pos.x + pdir.x * (policy_move * npc.move_speed * fdt);
            const float nz = pos.z + pdir.z * (policy_move * npc.move_speed * fdt);
            navigation().tryMoveAlongSurface(pos, nx, nz);
            setWorldPositionAndYaw(*mesh->transform, local_foot, pos, yaw);
            g_gpu_refit_pending = true;
            continue;
        }

        // 3. Pathfinding (NavGrid when baked, else direct steering).
        Vec3 steer_target = goal;
        if (navigation().isBaked()) {
            if (npc.current_path.empty() || current_time_s >= npc.next_repath_time_s) {
                std::vector<Vec3> path;
                std::string path_err;
                if (navigation().findPath(pos, goal, path, path_err) && !path.empty()) {
                    const bool currently_walkable = navigation().isWalkable(pos.x, pos.z);
                    npc.current_path = std::move(path);
                    npc.path_index = (currently_walkable && npc.current_path.size() > 1) ? 1 : 0;
                } else {
                    npc.current_path.clear();
                    npc.path_index = 0;
                }
                npc.next_repath_time_s = current_time_s + 0.4;
            }
            if (npc.path_index < npc.current_path.size()) {
                steer_target = npc.current_path[npc.path_index];
                const Vec3 d = steer_target - pos;
                if (std::hypot(d.x, d.z) <= 0.45f && npc.path_index + 1 < npc.current_path.size()) {
                    ++npc.path_index;
                    steer_target = npc.current_path[npc.path_index];
                }
            }
        }

        Vec3 delta(steer_target.x - pos.x, 0.0f, steer_target.z - pos.z);
        const float dist_to_steer = delta.length();
        const float dist_to_goal = std::hypot(goal.x - pos.x, goal.z - pos.z);
        const float arrival = (npc.state == "chase") ? npc.stop_distance : 0.45f;

        if (dist_to_goal <= arrival) {
            npc.current_path.clear();
            npc.path_index = 0;
            if (npc.has_move_goal) {
                npc.has_move_goal = false;
                npc.state = (npc.role == "patrol" && !npc.waypoints.empty()) ? "patrol" : "idle";
                if (!npc.on_reach_event.empty()) {
                    Event ev;
                    ev.type = npc.on_reach_event;
                    ev.target = rec.entity_id;
                    ev.time_s = current_time_s;
                    emitted.push_back(std::move(ev));
                }
            } else if (npc.state == "patrol" && !npc.waypoints.empty()) {
                if (npc.waypoint_index + 1 < static_cast<int>(npc.waypoints.size())) {
                    ++npc.waypoint_index;
                } else if (npc.loop_patrol) {
                    npc.waypoint_index = 0;
                } else {
                    npc.state = "idle";
                }
                if (!npc.on_reach_event.empty()) {
                    Event ev;
                    ev.type = npc.on_reach_event;
                    ev.target = rec.entity_id;
                    ev.value = static_cast<double>(npc.waypoint_index);
                    ev.time_s = current_time_s;
                    emitted.push_back(std::move(ev));
                }
            }
            continue;
        }

        if (dist_to_steer > 1e-4f) {
            const Vec3 dir = delta / dist_to_steer;
            const float step = (std::min)(dist_to_steer, npc.move_speed * fdt);
            const float cand_x = pos.x + dir.x * step;
            const float cand_z = pos.z + dir.z * step;
            if (!navigation().tryMoveAlongSurface(pos, cand_x, cand_z)) {
                npc.current_path.clear();
                npc.path_index = 0;
                npc.next_repath_time_s = 0.0;
            }
            const float desired_yaw = std::atan2(dir.x, dir.z);
            emitStep();
            const float diff = wrapAngle(desired_yaw - yaw);
            const float max_turn = npc.turn_speed_deg * (kPi / 180.0f) * fdt;
            yaw += std::clamp(diff, -max_turn, max_turn);

            setWorldPositionAndYaw(*mesh->transform, local_foot, pos, yaw);
            g_gpu_refit_pending = true;
        }
    }
}

bool npcWorldPose(SceneData& scene, const std::string& entity_id, Vec3& feet, float& yaw) {
    const auto* mesh = scene.getFlatNodeMesh(entity_id);
    if (!mesh || !mesh->transform) {
        return false;
    }
    const Matrix4x4 final_mat = mesh->transform->getFinal();
    feet = final_mat.transform_point(computeLocalFootCenter(*mesh));
    yaw = extractYawRad(final_mat);
    return true;
}

nlohmann::json npcStatusJson(std::string_view entity_filter) {
    nlohmann::json agents = nlohmann::json::object();
    const auto snap = components().snapshot(entity_filter);
    if (snap.is_object() && snap.contains("entities") && snap["entities"].is_object()) {
        for (auto it = snap["entities"].begin(); it != snap["entities"].end(); ++it) {
            if (it.value().is_object() && it.value().contains("npc_agent")) {
                agents[it.key()] = it.value()["npc_agent"];
            }
        }
    }
    return nlohmann::json{
        {"count", agents.size()},
        {"nav_baked", navigation().isBaked()},
        {"agents", std::move(agents)}
    };
}

bool setNpcGoal(const std::string& entity_id, const Vec3& goal, std::string& error) {
    auto* rec = components().findMutable(entity_id);
    if (!rec || !rec->npc_agent.enabled) {
        error = "npc_agent_not_found: " + entity_id;
        return false;
    }
    rec->npc_agent.move_goal = goal;
    rec->npc_agent.has_move_goal = true;
    rec->npc_agent.state = "move_to";
    rec->npc_agent.current_path.clear();
    rec->npc_agent.path_index = 0;
    rec->npc_agent.next_repath_time_s = 0.0;
    return true;
}

bool clearNpcGoal(const std::string& entity_id, std::string& error) {
    auto* rec = components().findMutable(entity_id);
    if (!rec || !rec->npc_agent.enabled) {
        error = "npc_agent_not_found: " + entity_id;
        return false;
    }
    rec->npc_agent.has_move_goal = false;
    rec->npc_agent.current_path.clear();
    rec->npc_agent.path_index = 0;
    rec->npc_agent.state = (rec->npc_agent.role == "patrol" && !rec->npc_agent.waypoints.empty())
                               ? "patrol"
                               : "idle";
    return true;
}

bool setNpcState(const std::string& entity_id, const std::string& state, std::string& error) {
    if (!validNpcState(state)) {
        error = "invalid_npc_state: " + state;
        return false;
    }
    auto* rec = components().findMutable(entity_id);
    if (!rec || !rec->npc_agent.enabled) {
        error = "npc_agent_not_found: " + entity_id;
        return false;
    }
    rec->npc_agent.state = state;
    if (state != "move_to") {
        rec->npc_agent.has_move_goal = false;
    }
    rec->npc_agent.current_path.clear();
    rec->npc_agent.path_index = 0;
    return true;
}

bool setNpcWaypoints(const std::string& entity_id,
                     const std::vector<Vec3>& waypoints,
                     bool loop_patrol,
                     std::string& error) {
    if (waypoints.size() > kMaxNpcWaypoints) {
        error = "too_many_waypoints";
        return false;
    }
    auto* rec = components().findMutable(entity_id);
    if (!rec || !rec->npc_agent.enabled) {
        error = "npc_agent_not_found: " + entity_id;
        return false;
    }
    rec->npc_agent.waypoints = waypoints;
    rec->npc_agent.loop_patrol = loop_patrol;
    rec->npc_agent.waypoint_index = 0;
    rec->npc_agent.current_path.clear();
    rec->npc_agent.path_index = 0;
    return true;
}

} // namespace Game
