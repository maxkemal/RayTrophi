#pragma once

#include "Game/GameEvents.h"
#include "Game/GameRules.h"
#include "json.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Game {

struct ConditionNode {
    enum class Kind {
        Always,
        All,
        Any,
        Not,
        EventMatch,
        VarCompare,
        HasTag,
        InZone,
        StateMatch
    };

    Kind kind = Kind::Always;
    std::vector<ConditionNode> children;

    // EventMatch
    std::string event_type;
    std::string target;
    std::string other;     // exact name of the other party (Event::other)
    std::string other_tag; // tag the other party must carry (Tags component)
    bool has_min_value = false;
    double min_value = 0.0;
    bool has_max_value = false;
    double max_value = 0.0;

    // VarCompare
    std::string scope = "scene";
    std::string var_name;
    std::string op = "=="; // ==, !=, <, <=, >, >=
    nlohmann::json compare_value;

    // HasTag / InZone / StateMatch
    std::string entity;
    std::string tag;
    std::string zone;
    std::string state;
};

struct DelayedActionStep {
    nlohmann::json action;
    double delay_ms = 0.0;
};

struct RuleV2 {
    std::string id;
    bool enabled = true;
    std::string state;
    double cooldown_s = 0.0;
    int max_triggers = 0; // 0 = unlimited
    ConditionNode when;
    std::vector<DelayedActionStep> actions;

    // Runtime tracking
    double last_triggered_s = -1e9;
    int trigger_count = 0;
    // Always-on diagnostics: last time an event matching this rule's event
    // condition was turned away, and why (see PlaytestTrace::recordRejected).
    std::string last_rejected_reason;
    int rejected_count = 0;
};

struct PendingDelayedAction {
    double execute_at_s = 0.0;
    RuleAction command;
};

class RulesV2 {
public:
    bool configure(const nlohmann::json &rules_json, std::string &error);
    void clear();
    void resetRuntime();
    bool empty() const { return rules_.empty() && pending_.empty(); }
    size_t ruleCount() const { return rules_.size(); }
    size_t pendingCount() const { return pending_.size(); }

    void evaluate(const Event &event, const std::string &state, double time_s,
                  std::vector<RuleAction> &output);
    void tickDelayed(double time_s, std::vector<RuleAction> &output);

    nlohmann::json snapshot() const;
    nlohmann::json toAuthoredJson() const;

private:
    std::vector<RuleV2> rules_;
    std::vector<PendingDelayedAction> pending_;
    nlohmann::json authored_ = nlohmann::json::array();

    static bool parseCondition(const nlohmann::json &j, ConditionNode &out, int depth,
                               std::string &error);
    static bool evaluateCondition(const ConditionNode &node, const Event &event,
                                  const std::string &state);
    // Short description of the first failing leaf of a condition that evaluated false.
    static std::string explainFailure(const ConditionNode &node, const Event &event,
                                      const std::string &state);
    // True when the tree holds an event condition naming this event's type.
    static bool eventTypeMatches(const ConditionNode &node, const Event &event);
};

RulesV2 &rulesV2();

} // namespace Game
