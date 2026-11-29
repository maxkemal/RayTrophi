#pragma once

#include "Game/GameEvents.h"
#include "Vec3.h"
#include "json.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace Game {

using BlackboardValue = std::variant<std::int64_t, double, bool, std::string, Vec3>;

struct BlackboardTimer {
    std::string id;
    double remaining_s = 0.0;
    double interval_s = 0.0;
    bool repeat = false;
    std::string event_type = "timer.fired";
    std::string target;
    bool active = true;
};

class Blackboard {
public:
    static bool isValidScope(std::string_view scope);
    static bool isValidName(std::string_view name);
    static bool valueFromJson(const nlohmann::json &j, BlackboardValue &out, std::string &error);
    static nlohmann::json valueToJson(const BlackboardValue &value);

    static bool asDouble(const BlackboardValue &value, double &out);
    static bool asBool(const BlackboardValue &value);
    static std::string asString(const BlackboardValue &value);

    bool set(std::string_view scope, std::string_view name, BlackboardValue value,
             std::string &error);
    bool setJson(std::string_view scope, std::string_view name, const nlohmann::json &value,
                 std::string &error);
    bool add(std::string_view scope, std::string_view name, double delta, std::string &error);
    bool toggle(std::string_view scope, std::string_view name, std::string &error);
    bool remove(std::string_view scope, std::string_view name);

    std::optional<BlackboardValue> get(std::string_view scope, std::string_view name) const;
    bool has(std::string_view scope, std::string_view name) const;

    void clearScope(std::string_view scope);
    void clearSceneAndEntities();
    void clearAll();

    bool startTimer(const std::string &id, double duration_s, bool repeat,
                    const std::string &event_type, const std::string &target, std::string &error);
    bool stopTimer(std::string_view id);
    void clearTimers();
    bool hasActiveTimers() const;
    void tickTimers(double dt, double current_time_s, std::vector<Event> &emitted);

    bool configureFromJson(const nlohmann::json &spec, std::string &error);
    nlohmann::json snapshot(std::string_view scope_filter = {}) const;

    // Resolves "{var}" (defaults to scene scope, falls back to persistent) or "{scope:var}".
    void formatTemplate(std::string_view tmpl, std::string &out) const;

private:
    using ScopeMap = std::map<std::string, BlackboardValue, std::less<>>;
    std::map<std::string, ScopeMap, std::less<>> scopes_;
    std::map<std::string, BlackboardTimer, std::less<>> timers_;
};

Blackboard &blackboard();

} // namespace Game
