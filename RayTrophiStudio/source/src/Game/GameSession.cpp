#include "Game/GameSession.h"
#include "Animation/PhysicalAnimation.h"
#include "Game/GameModule.h"
#include "Game/GameNpcPerception.h"
#include "Game/GameNpcTactics.h"
#include "Vec3.h"
#include <algorithm>
#include <cmath>

namespace Game {
namespace {
bool bounded(const nlohmann::json &value, double low, double high) {
    return value.is_number() && std::isfinite(value.get<double>()) && value.get<double>() >= low &&
           value.get<double>() <= high;
}

bool containsPoint(const nlohmann::json& zone, const double* point) {
    for (int axis = 0; axis < 3; ++axis) {
        if (!std::isfinite(point[axis]) || point[axis] < zone["min"][axis].get<double>() ||
            point[axis] > zone["max"][axis].get<double>()) {
            return false;
        }
    }
    return true;
}
} // namespace

Session &session() {
    static Session value;
    return value;
}

void Session::clear() {
    *this = Session{};
}

void Session::transition(const std::string &state) {
    state_ = state;
    state_time_ = 0.0;
    Event event;
    event.type = "session.state";
    event.target = state;
    event.time_s = time_;
    local_events_.push_back(std::move(event));
}

bool Session::command(const std::string &operation, const nlohmann::json &input,
                      nlohmann::json &output, std::string &error) {
    if (operation == "configure") {
        if (!input.is_object()) {
            error = "session_config_requires_object";
            return false;
        }
        auto candidate = input;
        const std::set<std::string> keys = {
            "duration_seconds", "finale_seconds", "reset_seconds", "goal",
            "auto_start",       "rules",          "zones",         "contact_targets"};
        for (const auto &item : candidate.items()) {
            if (!keys.count(item.key())) {
                error = "unknown_session_config_field: " + item.key();
                return false;
            }
        }
        const std::map<std::string, double> defaults = {{"duration_seconds", 180},
                                                        {"finale_seconds", 8},
                                                        {"reset_seconds", 3}};
        for (const auto &entry : defaults) {
            if (!candidate.contains(entry.first)) {
                candidate[entry.first] = entry.second;
            }
            if (!bounded(candidate[entry.first], 0.25, 3600)) {
                error = "invalid_session_" + entry.first;
                return false;
            }
        }
        // Optional metric goal: {"metric": "<module metric>", "at_least": number}.
        // null / absent = the session ends on duration only.
        if (!candidate.contains("goal")) {
            candidate["goal"] = nullptr;
        }
        if (!candidate["goal"].is_null()) {
            auto &goal = candidate["goal"];
            if (!goal.is_object() || !goal.contains("metric") || !goal["metric"].is_string() ||
                goal["metric"].get<std::string>().empty() ||
                goal["metric"].get<std::string>().size() > 64 || !goal.contains("at_least") ||
                !bounded(goal["at_least"], -1e9, 1e9)) {
                error = "session_goal_requires_metric_name_and_finite_at_least";
                return false;
            }
            for (const auto &item : goal.items()) {
                if (item.key() != "metric" && item.key() != "at_least") {
                    error = "unknown_session_goal_field: " + item.key();
                    return false;
                }
            }
        }
        if (!candidate.contains("auto_start")) {
            candidate["auto_start"] = false;
        }
        if (!candidate["auto_start"].is_boolean()) {
            error = "session_auto_start_requires_boolean";
            return false;
        }
        if (!candidate.contains("rules")) {
            candidate["rules"] = nlohmann::json::array();
        }
        if (!candidate.contains("zones")) {
            candidate["zones"] = nlohmann::json::array();
        }
        if (!candidate.contains("contact_targets")) {
            candidate["contact_targets"] = nlohmann::json::array();
        }
        if (!candidate["contact_targets"].is_array() || candidate["contact_targets"].size() > 64) {
            error = "contact_targets_require_array_max_64";
            return false;
        }
        for (const auto &target : candidate["contact_targets"]) {
            if (!target.is_string() || target.get<std::string>().empty()) {
                error = "contact_target_requires_name";
                return false;
            }
        }
        Rules new_rules;
        if (!new_rules.configure(candidate["rules"], error)) {
            return false;
        }
        if (!candidate["zones"].is_array() || candidate["zones"].size() > 32) {
            error = "zones_require_array_max_32";
            return false;
        }
        std::set<std::string> names;
        for (const auto &zone : candidate["zones"]) {
            if (!zone.is_object() || !zone.contains("name") || !zone["name"].is_string() ||
                zone["name"].get<std::string>().empty() ||
                !names.insert(zone["name"].get<std::string>()).second) {
                error = "zone_requires_unique_name";
                return false;
            }
            if (zone.contains("source") &&
                (zone["source"] != "tracked" && zone["source"] != "player")) {
                error = "zone_source_must_be_tracked_or_player";
                return false;
            }
            for (const char *key : {"min", "max"}) {
                if (!zone.contains(key) || !zone[key].is_array() || zone[key].size() != 3) {
                    error = "zone_requires_min_max_vec3";
                    return false;
                }
                for (const auto &component : zone[key]) {
                    if (!bounded(component, -10000, 10000)) {
                        error = "invalid_zone_coordinate";
                        return false;
                    }
                }
            }
            for (int axis = 0; axis < 3; ++axis) {
                if (zone["min"][axis].get<double>() >= zone["max"][axis].get<double>()) {
                    error = "zone_min_must_be_less_than_max";
                    return false;
                }
            }
        }
        clear();
        config_ = std::move(candidate);
        rules_ = std::move(new_rules);
        configured_ = true;
    } else if (operation == "start") {
        if (!configured_ || state_ != "attract") {
            error = "session_start_requires_configured_attract";
            return false;
        }
        last_error_.clear();
        rules_.resetHistory();
        transition("playing");
    } else if (operation == "stop") {
        if (!configured_) {
            error = "session_not_configured";
            return false;
        }
        transition("resetting");
    } else if (operation == "reset") {
        if (!configured_) {
            error = "session_not_configured";
            return false;
        }
        transition("resetting");
    } else if (operation != "status") {
        error = "unknown_session_operation";
        return false;
    }
    output = snapshot();
    return true;
}

bool Session::goalReached() const {
    if (!configured_ || !config_.is_object()) {
        return false;
    }
    const auto goal = config_.find("goal");
    if (goal == config_.end() || !goal->is_object()) {
        return false;
    }
    const auto found = metrics_.find(goal->at("metric").get<std::string>());
    return found != metrics_.end() && found->second >= goal->at("at_least").get<double>();
}

void Session::tick(double dt, const std::map<int, Input::BodyPerson> &persons,
                   const std::map<std::string, double, std::less<>> &metrics, std::vector<RuleAction> &actions,
                   const Vec3* player_feet) {
    if (!configured_ || !std::isfinite(dt) || dt < 0) {
        return;
    }
    dt = std::min(dt, 0.25);
    person_count_ = persons.size();
    time_ += dt;
    state_time_ += dt;
    const bool goal_was_reached = goalReached();
    for (const auto &metric : metrics) {
        // A missing / non-finite sample keeps the previous value (not a measured zero).
        if (std::isfinite(metric.second)) {
            metrics_[metric.first] = metric.second;
        }
    }
    if (state_ == "attract" && config_["auto_start"].get<bool>() && !persons.empty()) {
        rules_.resetHistory();
        transition("playing");
    }
    const bool goal_reached = goalReached();
    if (state_ == "playing" && state_time_ >= config_["duration_seconds"].get<double>()) {
        Event timer;
        timer.type = "timer";
        timer.target = "playing";
        timer.time_s = time_;
        local_events_.push_back(timer);
    }
    if (state_ == "playing" && !goal_was_reached && goal_reached) {
        const auto &metric = config_["goal"]["metric"].get_ref<const std::string &>();
        Event event;
        event.type = "goal.reached";
        event.target = metric;
        event.value = static_cast<float>(metrics_.at(metric));
        event.time_s = time_;
        local_events_.push_back(event);
    }
    // Evaluate the events in the state that generated them, then advance the
    // state machine below: a goal-crossing rule action still belongs to play.
    for (const auto &zone : config_["zones"]) {
        const auto& name = zone["name"].get_ref<const std::string&>();
        if (zone.contains("source") && zone["source"] == "player") {
            if (player_feet) {
                const double point[] = {player_feet->x, player_feet->y, player_feet->z};
                const bool inside = containsPoint(zone, point);
                const bool was_inside = player_zones_.count(name) != 0;
                if (inside != was_inside) {
                    if (inside) {
                        player_zones_.insert(name);
                    } else {
                        player_zones_.erase(name);
                    }
                    Event event;
                    event.type = inside ? "zone.enter" : "zone.exit";
                    event.target = name;
                    event.time_s = time_;
                    event.position[0] = player_feet->x;
                    event.position[1] = player_feet->y;
                    event.position[2] = player_feet->z;
                    local_events_.push_back(std::move(event));
                }
            } else {
                player_zones_.erase(name);
            }
            continue;
        }
        std::set<int> inside;
        for (const auto &person : persons) {
            const auto &pelvis = person.second.joints.at("pelvis");
            const double point[] = {pelvis[0], pelvis[1], pelvis[2]};
            if (person.second.confidence >= 0.5 && pelvis[3] >= 0.5 &&
                containsPoint(zone, point)) {
                inside.insert(person.first);
            }
        }
        const auto post = [&](const char *type, int id) {
            Event event;
            event.type = type;
            event.target = name;
            event.person = id;
            event.time_s = time_;
            if (persons.count(id)) {
                const auto &point = persons.at(id).joints.at("pelvis");
                for (int axis = 0; axis < 3; ++axis) {
                    event.position[axis] = static_cast<float>(point[axis]);
                }
            }
            local_events_.push_back(event);
        };
        for (int id : inside) {
            if (!zones_[name].count(id)) {
                post("zone.enter", id);
            }
        }
        for (int id : zones_[name]) {
            if (!inside.count(id)) {
                post("zone.exit", id);
            }
        }
        zones_[name] = std::move(inside);
    }
    std::vector<Event> events;
    drainEvents(events);
    events.insert(events.end(), local_events_.begin(), local_events_.end());
    local_events_.clear();
    for (auto &event : events) {
        if (event.time_s <= 0.0) {
            event.time_s = time_;
        }
        PhysicalAnimation::observe(event);
        observeNpcSoundEvent(event);
        observeNpcTacticsEvent(event);
        ++events_[event.type];
        for (const auto &hooks : registry().hooks()) {
            if (hooks.on_event) {
                hooks.on_event(event, actions);
            }
        }
        rules_.evaluate(event, state_, time_, actions);
    }
    if (state_ == "playing" &&
        (state_time_ >= config_["duration_seconds"].get<double>() || goal_reached)) {
        transition("finale");
    } else if (state_ == "finale" && state_time_ >= config_["finale_seconds"].get<double>()) {
        transition("resetting");
    } else if (state_ == "resetting" && state_time_ >= config_["reset_seconds"].get<double>()) {
        ++sessions_;
        transition("attract");
    }
}

void Session::actionResult(bool ok, const std::string &error) {
    if (ok) {
        ++action_ok_;
    } else {
        ++action_failed_;
        last_error_ = error;
    }
}

nlohmann::json Session::snapshot() const {
    return {{"configured", configured_},
            {"state", state_},
            {"time_s", time_},
            {"state_time_s", state_time_},
            {"metrics", metrics_},
            {"goal_reached", goalReached()},
            {"completed_sessions", sessions_},
            {"actions_ok", action_ok_},
            {"person_count", person_count_},
            {"actions_failed", action_failed_},
            {"last_error", last_error_},
            {"events", events_},
            {"rules", rules_.snapshot()},
            {"config", config_},
            {"posted_events", postedEvents()},
            {"dropped_events", droppedEvents()}};
}
} // namespace Game
