#include "Game/GameRulesV2.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameFlow.h"
#include "Game/GameModule.h"

#include <algorithm>
#include <cmath>

namespace Game {
namespace {

constexpr size_t kMaxRulesV2 = 1024;
constexpr size_t kMaxActionsPerRule = 32;
constexpr size_t kMaxPendingActions = 1024;
constexpr size_t kMaxOutputActions = 256;
constexpr int kMaxConditionDepth = 16;

bool compareBlackboardValue(const BlackboardValue &lhs, const std::string &op,
                            const nlohmann::json &rhs_json) {
    double ld = 0.0;
    if (Blackboard::asDouble(lhs, ld) && rhs_json.is_number()) {
        const double rd = rhs_json.get<double>();
        if (op == "==") {
            return std::abs(ld - rd) <= 1e-6;
        }
        if (op == "!=") {
            return std::abs(ld - rd) > 1e-6;
        }
        if (op == "<") {
            return ld < rd;
        }
        if (op == "<=") {
            return ld <= rd;
        }
        if (op == ">") {
            return ld > rd;
        }
        if (op == ">=") {
            return ld >= rd;
        }
        return false;
    }

    if (rhs_json.is_boolean()) {
        const bool lb = Blackboard::asBool(lhs);
        const bool rb = rhs_json.get<bool>();
        if (op == "==") {
            return lb == rb;
        }
        if (op == "!=") {
            return lb != rb;
        }
        return false;
    }

    if (rhs_json.is_string()) {
        const std::string ls = Blackboard::asString(lhs);
        const std::string &rs = rhs_json.get_ref<const std::string &>();
        if (op == "==") {
            return ls == rs;
        }
        if (op == "!=") {
            return ls != rs;
        }
        return false;
    }

    return false;
}

} // namespace

bool RulesV2::parseCondition(const nlohmann::json &j, ConditionNode &out, int depth,
                             std::string &error) {
    if (depth > kMaxConditionDepth) {
        error = "rules_v2_condition_depth_exceeded";
        return false;
    }
    if (!j.is_object() || !j.contains("type") || !j["type"].is_string()) {
        error = "rules_v2_condition_requires_type";
        return false;
    }
    const std::string &type = j["type"].get_ref<const std::string &>();
    out = ConditionNode{};

    if (type == "always") {
        out.kind = ConditionNode::Kind::Always;
        return true;
    }
    if (type == "all" || type == "any") {
        out.kind = (type == "all") ? ConditionNode::Kind::All : ConditionNode::Kind::Any;
        if (!j.contains("conditions") || !j["conditions"].is_array() || j["conditions"].empty()) {
            error = "rules_v2_composite_requires_conditions";
            return false;
        }
        for (const auto &child_json : j["conditions"]) {
            ConditionNode child;
            if (!parseCondition(child_json, child, depth + 1, error)) {
                return false;
            }
            out.children.push_back(std::move(child));
        }
        return true;
    }
    if (type == "not") {
        out.kind = ConditionNode::Kind::Not;
        if (!j.contains("condition") || !j["condition"].is_object()) {
            error = "rules_v2_not_requires_condition";
            return false;
        }
        ConditionNode child;
        if (!parseCondition(j["condition"], child, depth + 1, error)) {
            return false;
        }
        out.children.push_back(std::move(child));
        return true;
    }
    if (type == "event") {
        out.kind = ConditionNode::Kind::EventMatch;
        if (!j.contains("event") || !j["event"].is_string()) {
            error = "rules_v2_event_condition_requires_event_name";
            return false;
        }
        out.event_type = j["event"].get<std::string>();
        if (!registry().hasEventType(out.event_type)) {
            error = "rules_v2_unknown_event_type: " + out.event_type;
            return false;
        }
        if (j.contains("target")) {
            if (!j["target"].is_string()) {
                error = "rules_v2_event_target_must_be_string";
                return false;
            }
            out.target = j["target"].get<std::string>();
        }
        if (j.contains("other")) {
            if (!j["other"].is_string()) {
                error = "rules_v2_event_other_must_be_string";
                return false;
            }
            out.other = j["other"].get<std::string>();
        }
        if (j.contains("other_tag")) {
            if (!j["other_tag"].is_string()) {
                error = "rules_v2_event_other_tag_must_be_string";
                return false;
            }
            out.other_tag = j["other_tag"].get<std::string>();
        }
        if (j.contains("min_value")) {
            if (!j["min_value"].is_number()) {
                error = "rules_v2_event_min_value_must_be_number";
                return false;
            }
            out.has_min_value = true;
            out.min_value = j["min_value"].get<double>();
        }
        if (j.contains("max_value")) {
            if (!j["max_value"].is_number()) {
                error = "rules_v2_event_max_value_must_be_number";
                return false;
            }
            out.has_max_value = true;
            out.max_value = j["max_value"].get<double>();
        }
        return true;
    }
    if (type == "var") {
        out.kind = ConditionNode::Kind::VarCompare;
        out.scope = j.value("scope", std::string("scene"));
        if (!Blackboard::isValidScope(out.scope)) {
            error = "rules_v2_invalid_var_scope: " + out.scope;
            return false;
        }
        if (!j.contains("name") || !j["name"].is_string() ||
            !Blackboard::isValidName(j["name"].get_ref<const std::string &>())) {
            error = "rules_v2_invalid_var_name";
            return false;
        }
        out.var_name = j["name"].get<std::string>();
        out.op = j.value("op", std::string("=="));
        if (out.op != "==" && out.op != "!=" && out.op != "<" && out.op != "<=" && out.op != ">" &&
            out.op != ">=") {
            error = "rules_v2_invalid_var_op: " + out.op;
            return false;
        }
        if (!j.contains("value")) {
            error = "rules_v2_var_condition_requires_value";
            return false;
        }
        out.compare_value = j["value"];
        return true;
    }
    if (type == "has_tag") {
        out.kind = ConditionNode::Kind::HasTag;
        if (!j.contains("entity") || !j["entity"].is_string() || !j.contains("tag") ||
            !j["tag"].is_string()) {
            error = "rules_v2_has_tag_requires_entity_and_tag";
            return false;
        }
        out.entity = j["entity"].get<std::string>();
        out.tag = j["tag"].get<std::string>();
        return true;
    }
    if (type == "in_zone") {
        out.kind = ConditionNode::Kind::InZone;
        if (!j.contains("zone") || !j["zone"].is_string()) {
            error = "rules_v2_in_zone_requires_zone";
            return false;
        }
        out.zone = j["zone"].get<std::string>();
        return true;
    }
    if (type == "state") {
        out.kind = ConditionNode::Kind::StateMatch;
        if (!j.contains("state") || !j["state"].is_string()) {
            error = "rules_v2_state_requires_state";
            return false;
        }
        out.state = j["state"].get<std::string>();
        return true;
    }

    error = "rules_v2_unknown_condition_type: " + type;
    return false;
}

bool RulesV2::evaluateCondition(const ConditionNode &node, const Event &event,
                                const std::string &state) {
    switch (node.kind) {
    case ConditionNode::Kind::Always:
        return true;
    case ConditionNode::Kind::All:
        for (const auto &child : node.children) {
            if (!evaluateCondition(child, event, state)) {
                return false;
            }
        }
        return true;
    case ConditionNode::Kind::Any:
        for (const auto &child : node.children) {
            if (evaluateCondition(child, event, state)) {
                return true;
            }
        }
        return false;
    case ConditionNode::Kind::Not:
        return !node.children.empty() && !evaluateCondition(node.children[0], event, state);
    case ConditionNode::Kind::EventMatch:
        if (event.type != node.event_type) {
            return false;
        }
        if (!node.target.empty() && event.target != node.target) {
            return false;
        }
        if (!node.other.empty() && event.other != node.other) {
            return false;
        }
        if (!node.other_tag.empty() &&
            (event.other.empty() || !components().hasTag(event.other, node.other_tag))) {
            return false;
        }
        if (node.has_min_value && static_cast<double>(event.value) < node.min_value) {
            return false;
        }
        if (node.has_max_value && static_cast<double>(event.value) > node.max_value) {
            return false;
        }
        return true;
    case ConditionNode::Kind::VarCompare: {
        const auto val = blackboard().get(node.scope, node.var_name);
        if (!val) {
            return false;
        }
        return compareBlackboardValue(*val, node.op, node.compare_value);
    }
    case ConditionNode::Kind::HasTag: {
        const std::string &entity = (node.entity == "$target")  ? event.target
                                    : (node.entity == "$other") ? event.other
                                                                : node.entity;
        return components().hasTag(entity, node.tag);
    }
    case ConditionNode::Kind::InZone:
        return components().isPlayerInZone(node.zone);
    case ConditionNode::Kind::StateMatch:
        return state == node.state;
    }
    return false;
}

bool RulesV2::eventTypeMatches(const ConditionNode &node, const Event &event) {
    switch (node.kind) {
    case ConditionNode::Kind::EventMatch:
        return node.event_type == event.type;
    case ConditionNode::Kind::All:
    case ConditionNode::Kind::Any:
        for (const auto &child : node.children) {
            if (eventTypeMatches(child, event)) {
                return true;
            }
        }
        return false;
    default:
        return false; // Not-wrapped events are not "the" trigger
    }
}

std::string RulesV2::explainFailure(const ConditionNode &node, const Event &event,
                                    const std::string &state) {
    switch (node.kind) {
    case ConditionNode::Kind::Always:
        return "always";
    case ConditionNode::Kind::All:
        for (const auto &child : node.children) {
            if (!evaluateCondition(child, event, state)) {
                return "all>" + explainFailure(child, event, state);
            }
        }
        return "all";
    case ConditionNode::Kind::Any: {
        // Prefer the branch that names this event: it is the one the author meant.
        for (const auto &child : node.children) {
            if (eventTypeMatches(child, event)) {
                return "any>" + explainFailure(child, event, state);
            }
        }
        return "any(" + std::to_string(node.children.size()) + " branches all false)";
    }
    case ConditionNode::Kind::Not:
        return "not(condition is true)";
    case ConditionNode::Kind::EventMatch:
        if (event.type != node.event_type) return "event:type(" + node.event_type + ")";
        if (!node.target.empty() && event.target != node.target)
            return "event:target(want " + node.target + ", got " + event.target + ")";
        if (!node.other.empty() && event.other != node.other)
            return "event:other(want " + node.other + ", got " + event.other + ")";
        if (!node.other_tag.empty()) return "event:other_tag(" + node.other_tag + ")";
        if (node.has_min_value && static_cast<double>(event.value) < node.min_value)
            return "event:min_value(" + std::to_string(event.value) + " < " +
                   std::to_string(node.min_value) + ")";
        if (node.has_max_value && static_cast<double>(event.value) > node.max_value)
            return "event:max_value(" + std::to_string(event.value) + " > " +
                   std::to_string(node.max_value) + ")";
        return "event";
    case ConditionNode::Kind::VarCompare: {
        const auto val = blackboard().get(node.scope, node.var_name);
        std::string text = "var:" + node.scope + ":" + node.var_name + " " + node.op + " " +
                           node.compare_value.dump();
        if (!val) {
            text += " (unset)";
        } else {
            text += " (actual " + Blackboard::asString(*val) + ")";
        }
        return text;
    }
    case ConditionNode::Kind::HasTag:
        return "has_tag:" + node.entity + ":" + node.tag;
    case ConditionNode::Kind::InZone:
        return "in_zone:" + node.zone;
    case ConditionNode::Kind::StateMatch:
        return "state:" + node.state + " (current " + state + ")";
    }
    return "unknown";
}

bool RulesV2::configure(const nlohmann::json &rules_json, std::string &error) {
    if (rules_json.is_null()) {
        clear();
        return true;
    }
    if (!rules_json.is_array() || rules_json.size() > kMaxRulesV2) {
        error = "rules_v2_must_be_array_up_to_" + std::to_string(kMaxRulesV2);
        return false;
    }
    std::vector<RuleV2> staged;
    staged.reserve(rules_json.size());

    for (size_t i = 0; i < rules_json.size(); ++i) {
        const auto &item = rules_json[i];
        if (!item.is_object()) {
            error = "rules_v2_entry_must_be_object";
            return false;
        }
        RuleV2 rule;
        rule.id = item.value("id", std::string("rule_") + std::to_string(i));
        rule.enabled = item.value("enabled", true);
        rule.state = item.value("state", std::string());
        if (item.contains("cooldown_s")) {
            if (!item["cooldown_s"].is_number() || item["cooldown_s"].get<double>() < 0.0) {
                error = "rules_v2_invalid_cooldown: " + rule.id;
                return false;
            }
            rule.cooldown_s = item["cooldown_s"].get<double>();
        }
        if (item.contains("max_triggers")) {
            if (!item["max_triggers"].is_number_integer() || item["max_triggers"].get<int>() < 0) {
                error = "rules_v2_invalid_max_triggers: " + rule.id;
                return false;
            }
            rule.max_triggers = item["max_triggers"].get<int>();
        }

        if (!item.contains("when") || !item["when"].is_object()) {
            error = "rules_v2_requires_when_condition: " + rule.id;
            return false;
        }
        if (!parseCondition(item["when"], rule.when, 0, error)) {
            error += ": " + rule.id;
            return false;
        }

        if (!item.contains("actions") || !item["actions"].is_array() || item["actions"].empty() ||
            item["actions"].size() > kMaxActionsPerRule) {
            error = "rules_v2_requires_actions_array: " + rule.id;
            return false;
        }
        for (const auto &raw_step : item["actions"]) {
            if (!raw_step.is_object()) {
                error = "rules_v2_action_must_be_object: " + rule.id;
                return false;
            }
            DelayedActionStep step;
            nlohmann::json action_copy = raw_step;
            if (action_copy.contains("delay_ms")) {
                if (!action_copy["delay_ms"].is_number() ||
                    action_copy["delay_ms"].get<double>() < 0.0 ||
                    action_copy["delay_ms"].get<double>() > 600000.0) {
                    error = "rules_v2_invalid_delay_ms: " + rule.id;
                    return false;
                }
                step.delay_ms = action_copy["delay_ms"].get<double>();
                action_copy.erase("delay_ms");
            }
            if (!action_copy.contains("type") || !action_copy["type"].is_string()) {
                error = "rules_v2_action_requires_type: " + rule.id;
                return false;
            }
            const auto &action_type = action_copy["type"].get_ref<const std::string &>();
            const ActionSpec *spec = registry().findAction(action_type);
            if (!spec) {
                error = "rules_v2_unregistered_action: " + action_type + ": " + rule.id;
                return false;
            }
            if (!spec->validate(action_copy, error)) {
                error += ": " + rule.id;
                return false;
            }
            step.action = std::move(action_copy);
            rule.actions.push_back(std::move(step));
        }
        staged.push_back(std::move(rule));
    }

    rules_ = std::move(staged);
    pending_.clear();
    authored_ = rules_json;
    return true;
}

void RulesV2::clear() {
    rules_.clear();
    pending_.clear();
    authored_ = nlohmann::json::array();
}

void RulesV2::resetRuntime() {
    for (auto &rule : rules_) {
        rule.last_triggered_s = -1e9;
        rule.trigger_count = 0;
        rule.last_rejected_reason.clear();
        rule.rejected_count = 0;
    }
    pending_.clear();
}

void RulesV2::evaluate(const Event &event, const std::string &state, double time_s,
                       std::vector<RuleAction> &output) {
    const bool tracing = trace().active();
    for (auto &rule : rules_) {
        // A rule is "rejected" only when the event named by its event condition
        // arrived; otherwise every other event would flood the diagnostics.
        const auto reject = [&](const char *reason) {
            if (!eventTypeMatches(rule.when, event)) {
                return;
            }
            rule.last_rejected_reason = reason;
            ++rule.rejected_count;
            if (tracing) {
                trace().recordRejected(rule.id, reason);
            }
        };
        if (!rule.enabled) {
            reject("disabled");
            continue;
        }
        if (!rule.state.empty() && rule.state != state) {
            if (tracing && eventTypeMatches(rule.when, event)) {
                const std::string why = "state_mismatch:" + state;
                rule.last_rejected_reason = why;
                ++rule.rejected_count;
                trace().recordRejected(rule.id, why);
            }
            continue;
        }
        if (rule.max_triggers > 0 && rule.trigger_count >= rule.max_triggers) {
            reject("once_used");
            continue;
        }
        if (rule.cooldown_s > 0.0 && (time_s - rule.last_triggered_s) < rule.cooldown_s) {
            reject("cooldown");
            continue;
        }
        if (!evaluateCondition(rule.when, event, state)) {
            if (eventTypeMatches(rule.when, event)) {
                std::string why = "condition_failed";
                if (tracing) {
                    why += ":" + explainFailure(rule.when, event, state);
                }
                rule.last_rejected_reason = why;
                ++rule.rejected_count;
                if (tracing) {
                    trace().recordRejected(rule.id, why);
                }
            }
            continue;
        }
        rule.last_triggered_s = time_s;
        ++rule.trigger_count;
        trace().recordRule(rule.id);

        for (const auto &step : rule.actions) {
            if (event.legacy_audio_played && step.action.value("type", std::string()) == "audio.cue") {
                continue;
            }
            if (step.delay_ms > 0.0) {
                if (pending_.size() < kMaxPendingActions) {
                    PendingDelayedAction delayed;
                    delayed.execute_at_s = time_s + step.delay_ms * 0.001;
                    delayed.command = RuleAction{step.action, event};
                    pending_.push_back(std::move(delayed));
                }
            } else if (output.size() < kMaxOutputActions) {
                output.push_back(RuleAction{step.action, event});
            }
        }
    }
}

void RulesV2::tickDelayed(double time_s, std::vector<RuleAction> &output) {
    if (pending_.empty()) {
        return;
    }
    for (auto it = pending_.begin(); it != pending_.end();) {
        if (time_s >= it->execute_at_s) {
            if (output.size() < kMaxOutputActions) {
                output.push_back(std::move(it->command));
            }
            it = pending_.erase(it);
        } else {
            ++it;
        }
    }
}

nlohmann::json RulesV2::snapshot() const {
    nlohmann::json out = nlohmann::json::object();
    nlohmann::json list = nlohmann::json::array();
    for (const auto &rule : rules_) {
        nlohmann::json item = nlohmann::json::object();
        item["id"] = rule.id;
        item["enabled"] = rule.enabled;
        item["state"] = rule.state;
        item["cooldown_s"] = rule.cooldown_s;
        item["max_triggers"] = rule.max_triggers;
        item["trigger_count"] = rule.trigger_count;
        item["rejected_count"] = rule.rejected_count;
        item["last_rejected_reason"] = rule.last_rejected_reason;
        item["action_count"] = rule.actions.size();
        list.push_back(std::move(item));
    }
    out["rules"] = std::move(list);
    out["authored"] = authored_;
    out["count"] = rules_.size();
    out["pending_delayed"] = pending_.size();
    return out;
}

nlohmann::json RulesV2::toAuthoredJson() const {
    return authored_;
}

RulesV2 &rulesV2() {
    static RulesV2 instance;
    return instance;
}

} // namespace Game
