#pragma once

#include "Vec3.h"
#include "json.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct SceneData;

namespace Game {

constexpr int kRlObsDim = 12;
constexpr int kRlActDim = 2;

class PolicyNetwork {
public:
    bool loadFromJson(const nlohmann::json& j, std::string& error);
    bool evaluate(const std::vector<float>& obs, std::vector<float>& out_actions) const;
    bool loaded() const { return !layers_.empty(); }
    nlohmann::json summaryJson() const;

private:
    struct Layer {
        int in_dim = 0;
        int out_dim = 0;
        std::string activation = "tanh";
        std::vector<float> weights; // row-major [out_dim * in_dim]
        std::vector<float> bias;    // [out_dim]
    };
    std::vector<Layer> layers_;
};

std::vector<float> computeNpcObservation(SceneData& scene,
                                         const std::string& entity_id,
                                         const Vec3& goal,
                                         const Vec3* player_feet);

class RlManager {
public:
    bool attachPolicy(const std::string& entity_id,
                      const nlohmann::json& policy_json,
                      std::string& error);
    bool detachPolicy(const std::string& entity_id);
    bool hasPolicy(const std::string& entity_id) const;
    bool evaluateAttachedPolicy(SceneData& scene,
                                const std::string& entity_id,
                                const Vec3& goal,
                                const Vec3* player_feet,
                                float& out_move,
                                float& out_turn) const;

    bool resetEpisode(SceneData& scene,
                      const nlohmann::json& cfg,
                      nlohmann::json& out,
                      std::string& error);
    bool stepEpisode(SceneData& scene,
                     const nlohmann::json& cfg,
                     nlohmann::json& out,
                     std::string& error);
    bool observeEpisode(SceneData& scene,
                        const nlohmann::json& cfg,
                        nlohmann::json& out,
                        std::string& error);
    nlohmann::json statusJson() const;

private:
    struct EpisodeState {
        std::string entity;
        Vec3 spawn{0.0f, 0.0f, 0.0f};
        Vec3 goal{0.0f, 0.0f, 0.0f};
        float goal_radius = 1.5f;
        int max_steps = 300;
        int step_count = 0;
        float prev_dist = 0.0f;
        double total_reward = 0.0;
        bool active = false;
        bool done = false;
        bool success = false;
    };

    EpisodeState episode_{};
    std::unordered_map<std::string, PolicyNetwork> policies_;
};

RlManager& rl();

} // namespace Game
