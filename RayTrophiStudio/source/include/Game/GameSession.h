#pragma once
#include "Game/GameRules.h"
#include "Input/BodyPoseRuntime.h"
#include <map>
#include <set>

class Vec3;

namespace Game {
// Authored play session: attract -> playing -> finale -> resetting -> attract.
// Playing ends when duration_seconds elapses or, with an optional `goal`
// {metric, at_least}, when that module metric (ModuleHooks::sample_metrics)
// first reaches the value; the crossing posts "goal.reached" (target = metric).
class Session {
  public:
    bool command(const std::string &operation, const nlohmann::json &config, nlohmann::json &output,
                 std::string &error);
    void tick(double dt, const std::map<int, Input::BodyPerson> &persons,
              const std::map<std::string, double, std::less<>> &metrics, std::vector<RuleAction> &actions,
              const Vec3* player_feet = nullptr);
    nlohmann::json snapshot() const;
    void actionResult(bool ok, const std::string &error);
    void clear();
    bool hasMatchingCue(const Event& event, const void* context, CueReady ready) const {
        return configured_ && rules_.hasMatchingCue(event, state_, time_, context, ready);
    }
    bool configured() const {
        return configured_;
    }

  private:
    nlohmann::json config_;
    Rules rules_;
    bool configured_ = false;
    std::string state_ = "attract";
    double time_ = 0.0;
    double state_time_ = 0.0;
    std::map<std::string, double> metrics_; // last sampled module metrics
    bool goalReached() const;
    std::uint64_t sessions_ = 0;
    std::uint64_t action_ok_ = 0;
    std::uint64_t action_failed_ = 0;
    std::size_t person_count_ = 0;
    std::map<std::string, std::uint64_t> events_;
    std::map<std::string, std::set<int>> zones_;
    std::set<std::string> player_zones_;
    std::string last_error_;
    std::vector<Event> local_events_;
    void transition(const std::string &state);
};
Session &session();
} // namespace Game
