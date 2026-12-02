#include "Game/GameRl.h"

#include "Game/GameComponents.h"
#include "Game/GameNavigation.h"
#include "Matrix4x4.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>

namespace Game {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int kMaxPolicyLayers = 8;
constexpr int kMaxLayerWidth = 256;

bool parseVec3(const nlohmann::json& arr, Vec3& out) {
    if (!arr.is_array() || arr.size() != 3 || !arr[0].is_number() ||
        !arr[1].is_number() || !arr[2].is_number()) {
        return false;
    }
    const float x = arr[0].get<float>();
    const float y = arr[1].get<float>();
    const float z = arr[2].get<float>();
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        return false;
    }
    out = Vec3(x, y, z);
    return true;
}

float extractYawRad(const Matrix4x4& mat) {
    return std::atan2(mat.m[0][2], mat.m[2][2]);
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

void setWorldPosAndYaw(Transform& transform,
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

    Matrix4x4 desired = Matrix4x4::identity();
    desired.m[0][0] = c * safe_sx;
    desired.m[2][0] = -s * safe_sx;
    desired.m[1][1] = safe_sy;
    desired.m[0][2] = s * safe_sz;
    desired.m[2][2] = c * safe_sz;
    const Vec3 offset = desired.transform_vector(local_foot);
    desired.m[0][3] = world_pos.x - offset.x;
    desired.m[1][3] = world_pos.y - offset.y;
    desired.m[2][3] = world_pos.z - offset.z;
    transform.setCurrent(desired * transform.base.inverse());
}

float castObstacleRay(SceneData& scene,
                      const std::string& self_id,
                      const Vec3& origin,
                      const Vec3& dir,
                      float max_range) {
    if (scene.rigid_body_system && scene.rigid_body_system->sharedWorld()) {
        RayTrophiSim::JoltIntegration::RaycastHit hit;
        if (scene.rigid_body_system->sharedWorld()->raycast(
                origin + Vec3(0.0f, 0.9f, 0.0f) + dir * 0.45f,
                dir,
                max_range,
                hit)) {
            const std::string hit_name = scene.rigid_body_system->sourceNameForHandle(hit.body);
            if (hit_name != self_id) {
                return std::clamp(hit.distance / max_range, 0.0f, 1.0f);
            }
        }
    }
    if (navigation().isBaked()) {
        for (float d = 0.5f; d <= max_range; d += 0.5f) {
            const float px = origin.x + dir.x * d;
            const float pz = origin.z + dir.z * d;
            if (!navigation().isWalkable(px, pz)) {
                return std::clamp(d / max_range, 0.0f, 1.0f);
            }
        }
    }
    return 1.0f;
}

std::string findFirstNpcEntity() {
    const auto snap = components().snapshot();
    if (snap.is_object() && snap.contains("entities") && snap["entities"].is_object()) {
        for (auto it = snap["entities"].begin(); it != snap["entities"].end(); ++it) {
            if (it.value().is_object() && it.value().contains("npc_agent")) {
                return it.key();
            }
        }
    }
    return {};
}

} // namespace

bool PolicyNetwork::loadFromJson(const nlohmann::json& j, std::string& error) {
    if (!j.is_object() || !j.contains("layers") || !j["layers"].is_array()) {
        error = "policy_json_requires_layers_array";
        return false;
    }
    const auto& layers_json = j["layers"];
    if (layers_json.empty() || static_cast<int>(layers_json.size()) > kMaxPolicyLayers) {
        error = "policy_layer_count_out_of_range";
        return false;
    }

    std::vector<Layer> parsed;
    parsed.reserve(layers_json.size());
    int expected_in = kRlObsDim;

    for (size_t li = 0; li < layers_json.size(); ++li) {
        const auto& lj = layers_json[li];
        if (!lj.is_object() || !lj.contains("weights") || !lj["weights"].is_array() ||
            !lj.contains("bias") || !lj["bias"].is_array()) {
            error = "policy_layer_missing_weights_or_bias";
            return false;
        }
        const auto& wj = lj["weights"];
        const auto& bj = lj["bias"];
        const int out_dim = static_cast<int>(wj.size());
        if (out_dim <= 0 || out_dim > kMaxLayerWidth || static_cast<int>(bj.size()) != out_dim) {
            error = "policy_layer_dimension_mismatch";
            return false;
        }
        Layer layer;
        layer.in_dim = expected_in;
        layer.out_dim = out_dim;
        layer.activation = lj.value("activation", std::string("tanh"));
        layer.weights.reserve(static_cast<size_t>(out_dim) * static_cast<size_t>(expected_in));
        layer.bias.reserve(static_cast<size_t>(out_dim));

        for (int o = 0; o < out_dim; ++o) {
            if (!bj[o].is_number()) {
                error = "policy_bias_not_number";
                return false;
            }
            const float bv = bj[o].get<float>();
            if (!std::isfinite(bv)) {
                error = "policy_bias_non_finite";
                return false;
            }
            layer.bias.push_back(bv);

            const auto& row = wj[o];
            if (!row.is_array() || static_cast<int>(row.size()) != expected_in) {
                error = "policy_weight_row_dimension_mismatch";
                return false;
            }
            for (int i = 0; i < expected_in; ++i) {
                if (!row[i].is_number()) {
                    error = "policy_weight_not_number";
                    return false;
                }
                const float wv = row[i].get<float>();
                if (!std::isfinite(wv)) {
                    error = "policy_weight_non_finite";
                    return false;
                }
                layer.weights.push_back(wv);
            }
        }
        expected_in = out_dim;
        parsed.push_back(std::move(layer));
    }

    if (expected_in != kRlActDim) {
        error = "policy_output_dim_must_be_2";
        return false;
    }

    layers_ = std::move(parsed);
    return true;
}

bool PolicyNetwork::evaluate(const std::vector<float>& obs, std::vector<float>& out_actions) const {
    if (layers_.empty() || static_cast<int>(obs.size()) != kRlObsDim) {
        return false;
    }
    std::vector<float> cur = obs;
    std::vector<float> next;
    for (const auto& layer : layers_) {
        next.assign(static_cast<size_t>(layer.out_dim), 0.0f);
        for (int o = 0; o < layer.out_dim; ++o) {
            float sum = layer.bias[static_cast<size_t>(o)];
            const size_t row_off = static_cast<size_t>(o) * static_cast<size_t>(layer.in_dim);
            for (int i = 0; i < layer.in_dim; ++i) {
                sum += layer.weights[row_off + static_cast<size_t>(i)] * cur[static_cast<size_t>(i)];
            }
            if (layer.activation == "relu") {
                sum = sum > 0.0f ? sum : 0.0f;
            } else if (layer.activation == "tanh") {
                sum = std::tanh(sum);
            }
            next[static_cast<size_t>(o)] = sum;
        }
        cur.swap(next);
    }
    out_actions.resize(kRlActDim, 0.0f);
    for (int i = 0; i < kRlActDim; ++i) {
        out_actions[static_cast<size_t>(i)] = std::clamp(cur[static_cast<size_t>(i)], -1.0f, 1.0f);
    }
    return true;
}

nlohmann::json PolicyNetwork::summaryJson() const {
    nlohmann::json dims = nlohmann::json::array();
    if (!layers_.empty()) {
        dims.push_back(layers_.front().in_dim);
        for (const auto& l : layers_) {
            dims.push_back(l.out_dim);
        }
    }
    return nlohmann::json{{"layers", layers_.size()}, {"dims", std::move(dims)}};
}

std::vector<float> computeNpcObservation(SceneData& scene,
                                         const std::string& entity_id,
                                         const Vec3& goal,
                                         const Vec3* player_feet) {
    (void)player_feet;
    std::vector<float> obs(kRlObsDim, 0.0f);
    const auto* mesh = scene.getFlatNodeMesh(entity_id);
    if (!mesh || !mesh->transform) {
        return obs;
    }
    const Matrix4x4 mat = mesh->transform->getFinal();
    const Vec3 pos = mat.transform_point(computeLocalFootCenter(*mesh));
    const float yaw = extractYawRad(mat);
    const Vec3 forward(std::sin(yaw), 0.0f, std::cos(yaw));
    const Vec3 right(std::cos(yaw), 0.0f, -std::sin(yaw));

    Vec3 to_goal(goal.x - pos.x, 0.0f, goal.z - pos.z);
    const float dist = to_goal.length();
    if (dist > 1e-4f) {
        const Vec3 gdir = to_goal / dist;
        obs[0] = gdir.x * right.x + gdir.z * right.z;
        obs[1] = gdir.x * forward.x + gdir.z * forward.z;
    }
    obs[2] = std::clamp(dist / 30.0f, 0.0f, 1.0f);

    float move_speed = 3.5f;
    if (const auto* rec = components().find(entity_id)) {
        obs[3] = rec->npc_agent.has_target_sight ? 1.0f : 0.0f;
        move_speed = rec->npc_agent.move_speed;
    }

    static constexpr std::array<float, 5> kRayAnglesDeg{{-60.0f, -30.0f, 0.0f, 30.0f, 60.0f}};
    for (size_t i = 0; i < kRayAnglesDeg.size(); ++i) {
        const float a = yaw + kRayAnglesDeg[i] * (kPi / 180.0f);
        const Vec3 dir(std::sin(a), 0.0f, std::cos(a));
        obs[4 + i] = castObstacleRay(scene, entity_id, pos, dir, 10.0f);
    }

    obs[9] = std::clamp(move_speed / 10.0f, 0.0f, 1.0f);
    obs[10] = std::sin(yaw);
    obs[11] = std::cos(yaw);
    return obs;
}

bool RlManager::attachPolicy(const std::string& entity_id,
                             const nlohmann::json& policy_json,
                             std::string& error) {
    if (entity_id.empty()) {
        error = "entity_id_required";
        return false;
    }
    PolicyNetwork net;
    if (!net.loadFromJson(policy_json, error)) {
        return false;
    }
    policies_[entity_id] = std::move(net);
    return true;
}

bool RlManager::detachPolicy(const std::string& entity_id) {
    return policies_.erase(entity_id) > 0;
}

bool RlManager::hasPolicy(const std::string& entity_id) const {
    return policies_.find(entity_id) != policies_.end();
}

bool RlManager::evaluateAttachedPolicy(SceneData& scene,
                                       const std::string& entity_id,
                                       const Vec3& goal,
                                       const Vec3* player_feet,
                                       float& out_move,
                                       float& out_turn) const {
    const auto it = policies_.find(entity_id);
    if (it == policies_.end()) {
        return false;
    }
    const auto obs = computeNpcObservation(scene, entity_id, goal, player_feet);
    std::vector<float> act;
    if (!it->second.evaluate(obs, act) || act.size() < 2) {
        return false;
    }
    out_move = act[0];
    out_turn = act[1];
    return true;
}

bool RlManager::resetEpisode(SceneData& scene,
                             const nlohmann::json& cfg,
                             nlohmann::json& out,
                             std::string& error) {
    std::string entity = (cfg.contains("entity") && cfg["entity"].is_string())
                             ? cfg["entity"].get<std::string>()
                             : findFirstNpcEntity();
    if (entity.empty()) {
        error = "no_npc_entity_available_for_rl";
        return false;
    }
    auto* mesh = scene.getFlatNodeMesh(entity);
    if (!mesh || !mesh->transform) {
        error = "rl_entity_mesh_not_found: " + entity;
        return false;
    }

    const Matrix4x4 cur_mat = mesh->transform->getFinal();
    const Vec3 local_foot = computeLocalFootCenter(*mesh);
    Vec3 spawn = cur_mat.transform_point(local_foot);
    if (cfg.contains("spawn")) {
        parseVec3(cfg["spawn"], spawn);
    } else if (cfg.value("random_spawn", false) && navigation().isBaked()) {
        const auto st = navigation().statusJson();
        const float min_x = st["bounds_min"][0].get<float>() + 2.0f;
        const float max_x = st["bounds_max"][0].get<float>() - 2.0f;
        const float min_z = st["bounds_min"][2].get<float>() + 2.0f;
        const float max_z = st["bounds_max"][2].get<float>() - 2.0f;
        std::mt19937 rng(cfg.value("seed", 42u));
        for (int tries = 0; tries < 40; ++tries) {
            const float rx = min_x + (max_x - min_x) * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
            const float rz = min_z + (max_z - min_z) * (static_cast<float>(rng() & 0xFFFFu) / 65535.0f);
            float ry = 0.0f;
            if (navigation().sampleHeight(rx, rz, ry)) {
                spawn = Vec3(rx, ry, rz);
                break;
            }
        }
    }

    Vec3 goal(0.0f, 0.0f, 0.0f);
    if (cfg.contains("goal")) {
        parseVec3(cfg["goal"], goal);
    }

    float ground_y = spawn.y;
    if (navigation().sampleHeight(spawn.x, spawn.z, ground_y)) {
        spawn.y = ground_y;
    }
    setWorldPosAndYaw(*mesh->transform, local_foot, spawn, 0.0f);
    g_gpu_refit_pending = true;

    episode_.entity = entity;
    episode_.spawn = spawn;
    episode_.goal = goal;
    episode_.goal_radius = std::clamp(cfg.value("goal_radius", 1.5f), 0.3f, 10.0f);
    episode_.max_steps = std::clamp(cfg.value("max_steps", 300), 10, 5000);
    episode_.step_count = 0;
    episode_.prev_dist = std::hypot(goal.x - spawn.x, goal.z - spawn.z);
    episode_.total_reward = 0.0;
    episode_.active = true;
    episode_.done = false;
    episode_.success = false;

    const auto obs = computeNpcObservation(scene, entity, goal, nullptr);
    out = nlohmann::json{
        {"entity", entity},
        {"observation", obs},
        {"spawn", {spawn.x, spawn.y, spawn.z}},
        {"goal", {goal.x, goal.y, goal.z}},
        {"distance_to_goal", episode_.prev_dist},
        {"step_count", 0},
        {"done", false}
    };
    return true;
}

bool RlManager::stepEpisode(SceneData& scene,
                            const nlohmann::json& cfg,
                            nlohmann::json& out,
                            std::string& error) {
    if (!episode_.active || episode_.entity.empty()) {
        error = "rl_episode_not_reset";
        return false;
    }
    auto* mesh = scene.getFlatNodeMesh(episode_.entity);
    if (!mesh || !mesh->transform) {
        error = "rl_entity_mesh_not_found: " + episode_.entity;
        return false;
    }

    float move_cmd = 0.0f;
    float turn_cmd = 0.0f;
    if (cfg.contains("action") && cfg["action"].is_array() && cfg["action"].size() >= 2 &&
        cfg["action"][0].is_number() && cfg["action"][1].is_number()) {
        move_cmd = std::clamp(cfg["action"][0].get<float>(), -1.0f, 1.0f);
        turn_cmd = std::clamp(cfg["action"][1].get<float>(), -1.0f, 1.0f);
    }

    const int substeps = std::clamp(cfg.value("substeps", 4), 1, 60);
    const float dt = std::clamp(cfg.value("dt", 1.0f / 60.0f), 0.002f, 0.1f);

    float move_speed = 3.5f;
    float turn_speed_rad = 180.0f * (kPi / 180.0f);
    if (const auto* rec = components().find(episode_.entity)) {
        move_speed = (std::max)(0.5f, rec->npc_agent.move_speed);
        turn_speed_rad = (std::max)(30.0f, rec->npc_agent.turn_speed_deg) * (kPi / 180.0f);
    }

    const Matrix4x4 mat = mesh->transform->getFinal();
    const Vec3 local_foot = computeLocalFootCenter(*mesh);
    Vec3 pos = mat.transform_point(local_foot);
    float yaw = extractYawRad(mat);
    bool collided = false;

    for (int s = 0; s < substeps; ++s) {
        yaw += turn_cmd * turn_speed_rad * dt;
        const Vec3 dir(std::sin(yaw), 0.0f, std::cos(yaw));
        const float cand_x = pos.x + dir.x * (move_cmd * move_speed * dt);
        const float cand_z = pos.z + dir.z * (move_cmd * move_speed * dt);
        if (!navigation().isBaked() || navigation().isWalkable(cand_x, cand_z)) {
            pos.x = cand_x;
            pos.z = cand_z;
            float gy = pos.y;
            if (navigation().sampleHeight(pos.x, pos.z, gy)) {
                pos.y = gy;
            }
        } else {
            collided = true;
        }
    }

    setWorldPosAndYaw(*mesh->transform, local_foot, pos, yaw);
    g_gpu_refit_pending = true;

    ++episode_.step_count;
    const float new_dist = std::hypot(episode_.goal.x - pos.x, episode_.goal.z - pos.z);
    float reward = (episode_.prev_dist - new_dist) * 1.5f - 0.01f;
    if (collided) {
        reward -= 0.05f;
    }

    bool terminated = false;
    bool truncated = false;
    if (new_dist <= episode_.goal_radius) {
        reward += 10.0f;
        terminated = true;
        episode_.success = true;
    } else if (episode_.step_count >= episode_.max_steps) {
        truncated = true;
    }

    episode_.prev_dist = new_dist;
    episode_.total_reward += static_cast<double>(reward);
    episode_.done = terminated || truncated;

    const auto obs = computeNpcObservation(scene, episode_.entity, episode_.goal, nullptr);
    out = nlohmann::json{
        {"entity", episode_.entity},
        {"observation", obs},
        {"reward", reward},
        {"terminated", terminated},
        {"truncated", truncated},
        {"done", episode_.done},
        {"success", episode_.success},
        {"total_reward", episode_.total_reward},
        {"step_count", episode_.step_count},
        {"distance_to_goal", new_dist},
        {"collided", collided}
    };
    return true;
}

bool RlManager::observeEpisode(SceneData& scene,
                               const nlohmann::json& cfg,
                               nlohmann::json& out,
                               std::string& error) {
    const std::string entity = (cfg.contains("entity") && cfg["entity"].is_string())
                                   ? cfg["entity"].get<std::string>()
                                   : episode_.entity;
    if (entity.empty()) {
        error = "rl_entity_not_specified";
        return false;
    }
    Vec3 goal = episode_.goal;
    if (cfg.contains("goal")) {
        parseVec3(cfg["goal"], goal);
    }
    const auto obs = computeNpcObservation(scene, entity, goal, nullptr);
    out = nlohmann::json{
        {"entity", entity},
        {"observation", obs},
        {"goal", {goal.x, goal.y, goal.z}},
        {"has_policy", hasPolicy(entity)}
    };
    return true;
}

nlohmann::json RlManager::statusJson() const {
    nlohmann::json attached = nlohmann::json::object();
    for (const auto& kv : policies_) {
        attached[kv.first] = kv.second.summaryJson();
    }
    return nlohmann::json{
        {"active", episode_.active},
        {"entity", episode_.entity},
        {"step_count", episode_.step_count},
        {"max_steps", episode_.max_steps},
        {"total_reward", episode_.total_reward},
        {"done", episode_.done},
        {"success", episode_.success},
        {"goal", {episode_.goal.x, episode_.goal.y, episode_.goal.z}},
        {"attached_policies", std::move(attached)}
    };
}

RlManager& rl() {
    static RlManager instance;
    return instance;
}

} // namespace Game
