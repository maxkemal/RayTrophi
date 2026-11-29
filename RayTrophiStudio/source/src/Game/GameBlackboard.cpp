#include "Game/GameBlackboard.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace Game {
namespace {

constexpr size_t kMaxScopeLen = 128;
constexpr size_t kMaxNameLen = 128;
constexpr size_t kMaxVariablesTotal = 2048;
constexpr size_t kMaxTimers = 128;

} // namespace

bool Blackboard::isValidScope(std::string_view scope) {
    if (scope.empty() || scope.size() > kMaxScopeLen) {
        return false;
    }
    if (scope == "persistent" || scope == "scene") {
        return true;
    }
    constexpr std::string_view kEntityPrefix = "entity:";
    if (scope.size() > kEntityPrefix.size() &&
        scope.substr(0, kEntityPrefix.size()) == kEntityPrefix) {
        return true;
    }
    return false;
}

bool Blackboard::isValidName(std::string_view name) {
    if (name.empty() || name.size() > kMaxNameLen) {
        return false;
    }
    for (char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

bool Blackboard::valueFromJson(const nlohmann::json &j, BlackboardValue &out, std::string &error) {
    if (j.is_boolean()) {
        out = j.get<bool>();
        return true;
    }
    if (j.is_number_integer()) {
        out = j.get<std::int64_t>();
        return true;
    }
    if (j.is_number_unsigned()) {
        const auto u = j.get<std::uint64_t>();
        if (u <= static_cast<std::uint64_t>(INT64_MAX)) {
            out = static_cast<std::int64_t>(u);
        } else {
            out = static_cast<double>(u);
        }
        return true;
    }
    if (j.is_number_float()) {
        const double v = j.get<double>();
        if (!std::isfinite(v)) {
            error = "blackboard_non_finite_number";
            return false;
        }
        out = v;
        return true;
    }
    if (j.is_string()) {
        out = j.get<std::string>();
        return true;
    }
    if (j.is_array() && j.size() == 3 && j[0].is_number() && j[1].is_number() && j[2].is_number()) {
        const float x = j[0].get<float>();
        const float y = j[1].get<float>();
        const float z = j[2].get<float>();
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
            error = "blackboard_non_finite_vec3";
            return false;
        }
        out = Vec3(x, y, z);
        return true;
    }
    error = "blackboard_unsupported_value_type";
    return false;
}

nlohmann::json Blackboard::valueToJson(const BlackboardValue &value) {
    if (const auto *i = std::get_if<std::int64_t>(&value)) {
        return *i;
    }
    if (const auto *d = std::get_if<double>(&value)) {
        return *d;
    }
    if (const auto *b = std::get_if<bool>(&value)) {
        return *b;
    }
    if (const auto *s = std::get_if<std::string>(&value)) {
        return *s;
    }
    if (const auto *v = std::get_if<Vec3>(&value)) {
        nlohmann::json arr = nlohmann::json::array();
        arr.push_back(v->x);
        arr.push_back(v->y);
        arr.push_back(v->z);
        return arr;
    }
    return nullptr;
}

bool Blackboard::asDouble(const BlackboardValue &value, double &out) {
    if (const auto *i = std::get_if<std::int64_t>(&value)) {
        out = static_cast<double>(*i);
        return true;
    }
    if (const auto *d = std::get_if<double>(&value)) {
        out = *d;
        return true;
    }
    if (const auto *b = std::get_if<bool>(&value)) {
        out = *b ? 1.0 : 0.0;
        return true;
    }
    return false;
}

bool Blackboard::asBool(const BlackboardValue &value) {
    if (const auto *b = std::get_if<bool>(&value)) {
        return *b;
    }
    if (const auto *i = std::get_if<std::int64_t>(&value)) {
        return *i != 0;
    }
    if (const auto *d = std::get_if<double>(&value)) {
        return std::abs(*d) > 1e-12;
    }
    if (const auto *s = std::get_if<std::string>(&value)) {
        return !s->empty() && *s != "false" && *s != "0";
    }
    if (const auto *v = std::get_if<Vec3>(&value)) {
        return v->length_squared() > 1e-12f;
    }
    return false;
}

std::string Blackboard::asString(const BlackboardValue &value) {
    if (const auto *s = std::get_if<std::string>(&value)) {
        return *s;
    }
    if (const auto *i = std::get_if<std::int64_t>(&value)) {
        return std::to_string(*i);
    }
    if (const auto *b = std::get_if<bool>(&value)) {
        return *b ? "true" : "false";
    }
    if (const auto *d = std::get_if<double>(&value)) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.4g", *d);
        return std::string(buf);
    }
    if (const auto *v = std::get_if<Vec3>(&value)) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "[%.2f, %.2f, %.2f]", v->x, v->y, v->z);
        return std::string(buf);
    }
    return {};
}

bool Blackboard::set(std::string_view scope, std::string_view name, BlackboardValue value,
                     std::string &error) {
    if (!isValidScope(scope)) {
        error = "invalid_blackboard_scope: " + std::string(scope);
        return false;
    }
    if (!isValidName(name)) {
        error = "invalid_blackboard_variable_name: " + std::string(name);
        return false;
    }
    size_t total = 0;
    for (const auto &entry : scopes_) {
        total += entry.second.size();
    }
    auto &scope_map = scopes_[std::string(scope)];
    const auto it = scope_map.find(name);
    if (it == scope_map.end() && total >= kMaxVariablesTotal) {
        error = "blackboard_variable_limit_exceeded";
        return false;
    }
    if (it != scope_map.end()) {
        it->second = std::move(value);
    } else {
        scope_map.emplace(std::string(name), std::move(value));
    }
    return true;
}

bool Blackboard::setJson(std::string_view scope, std::string_view name, const nlohmann::json &value,
                         std::string &error) {
    BlackboardValue parsed;
    if (!valueFromJson(value, parsed, error)) {
        return false;
    }
    return set(scope, name, std::move(parsed), error);
}

bool Blackboard::add(std::string_view scope, std::string_view name, double delta,
                     std::string &error) {
    if (!std::isfinite(delta)) {
        error = "blackboard_non_finite_delta";
        return false;
    }
    const auto existing = get(scope, name);
    if (!existing) {
        const double rounded = std::round(delta);
        if (std::abs(delta - rounded) < 1e-9 && std::abs(rounded) < 9e15) {
            return set(scope, name, static_cast<std::int64_t>(rounded), error);
        }
        return set(scope, name, delta, error);
    }
    if (const auto *i = std::get_if<std::int64_t>(&*existing)) {
        const double rounded = std::round(delta);
        if (std::abs(delta - rounded) < 1e-9 && std::abs(rounded) < 9e15) {
            return set(scope, name, *i + static_cast<std::int64_t>(rounded), error);
        }
        return set(scope, name, static_cast<double>(*i) + delta, error);
    }
    double current = 0.0;
    if (!asDouble(*existing, current)) {
        error = "blackboard_variable_not_numeric: " + std::string(name);
        return false;
    }
    return set(scope, name, current + delta, error);
}

bool Blackboard::toggle(std::string_view scope, std::string_view name, std::string &error) {
    const auto existing = get(scope, name);
    const bool next = existing ? !asBool(*existing) : true;
    return set(scope, name, next, error);
}

bool Blackboard::remove(std::string_view scope, std::string_view name) {
    const auto scope_it = scopes_.find(scope);
    if (scope_it == scopes_.end()) {
        return false;
    }
    const auto var_it = scope_it->second.find(name);
    if (var_it == scope_it->second.end()) {
        return false;
    }
    scope_it->second.erase(var_it);
    if (scope_it->second.empty()) {
        scopes_.erase(scope_it);
    }
    return true;
}

std::optional<BlackboardValue> Blackboard::get(std::string_view scope,
                                               std::string_view name) const {
    const auto scope_it = scopes_.find(scope);
    if (scope_it == scopes_.end()) {
        return std::nullopt;
    }
    const auto var_it = scope_it->second.find(name);
    if (var_it == scope_it->second.end()) {
        return std::nullopt;
    }
    return var_it->second;
}

bool Blackboard::has(std::string_view scope, std::string_view name) const {
    const auto scope_it = scopes_.find(scope);
    if (scope_it == scopes_.end()) {
        return false;
    }
    return scope_it->second.find(name) != scope_it->second.end();
}

void Blackboard::clearScope(std::string_view scope) {
    const auto it = scopes_.find(scope);
    if (it != scopes_.end()) {
        scopes_.erase(it);
    }
}

void Blackboard::clearSceneAndEntities() {
    for (auto it = scopes_.begin(); it != scopes_.end();) {
        if (it->first == "persistent") {
            ++it;
        } else {
            it = scopes_.erase(it);
        }
    }
    timers_.clear();
}

void Blackboard::clearAll() {
    scopes_.clear();
    timers_.clear();
}

bool Blackboard::startTimer(const std::string &id, double duration_s, bool repeat,
                            const std::string &event_type, const std::string &target,
                            std::string &error) {
    if (!isValidName(id)) {
        error = "invalid_timer_id: " + id;
        return false;
    }
    if (!std::isfinite(duration_s) || duration_s <= 0.0 || duration_s > 86400.0) {
        error = "invalid_timer_duration";
        return false;
    }
    if (timers_.find(id) == timers_.end() && timers_.size() >= kMaxTimers) {
        error = "blackboard_timer_limit_exceeded";
        return false;
    }
    BlackboardTimer entry;
    entry.id = id;
    entry.remaining_s = duration_s;
    entry.interval_s = duration_s;
    entry.repeat = repeat;
    entry.event_type = event_type.empty() ? "timer.fired" : event_type;
    entry.target = target.empty() ? id : target;
    entry.active = true;
    timers_[id] = std::move(entry);
    return true;
}

bool Blackboard::stopTimer(std::string_view id) {
    const auto it = timers_.find(id);
    if (it == timers_.end()) {
        return false;
    }
    timers_.erase(it);
    return true;
}

void Blackboard::clearTimers() {
    timers_.clear();
}

bool Blackboard::hasActiveTimers() const {
    return !timers_.empty();
}

void Blackboard::tickTimers(double dt, double current_time_s, std::vector<Event> &emitted) {
    if (timers_.empty() || !std::isfinite(dt) || dt <= 0.0) {
        return;
    }
    const double step = (std::min)(dt, 0.25);
    for (auto it = timers_.begin(); it != timers_.end();) {
        auto &timer = it->second;
        if (!timer.active) {
            it = timers_.erase(it);
            continue;
        }
        timer.remaining_s -= step;
        if (timer.remaining_s <= 0.0) {
            Event ev;
            ev.type = timer.event_type;
            ev.target = timer.target;
            ev.time_s = current_time_s;
            ev.value = static_cast<float>(timer.interval_s);
            emitted.push_back(std::move(ev));
            if (timer.repeat && timer.interval_s > 0.0) {
                timer.remaining_s = timer.interval_s;
                ++it;
            } else {
                it = timers_.erase(it);
            }
        } else {
            ++it;
        }
    }
}

bool Blackboard::configureFromJson(const nlohmann::json &spec, std::string &error) {
    if (spec.is_null()) {
        return true;
    }
    if (!spec.is_object()) {
        error = "variables_must_be_object";
        return false;
    }
    // Supports either {"scene": {"score": 0}, "persistent": {...}} or flat {"score": 0}
    // (flat keys default to "scene" scope).
    std::map<std::string, ScopeMap, std::less<>> staged;
    for (auto it = spec.begin(); it != spec.end(); ++it) {
        if (isValidScope(it.key()) && it.value().is_object()) {
            auto &scope_map = staged[it.key()];
            for (auto vit = it.value().begin(); vit != it.value().end(); ++vit) {
                if (!isValidName(vit.key())) {
                    error = "invalid_blackboard_variable_name: " + vit.key();
                    return false;
                }
                BlackboardValue parsed;
                if (!valueFromJson(vit.value(), parsed, error)) {
                    return false;
                }
                scope_map[vit.key()] = std::move(parsed);
            }
        } else {
            if (!isValidName(it.key())) {
                error = "invalid_blackboard_variable_name: " + it.key();
                return false;
            }
            BlackboardValue parsed;
            if (!valueFromJson(it.value(), parsed, error)) {
                return false;
            }
            staged["scene"][it.key()] = std::move(parsed);
        }
    }
    for (auto &scope_entry : staged) {
        for (auto &var_entry : scope_entry.second) {
            if (!set(scope_entry.first, var_entry.first, std::move(var_entry.second), error)) {
                return false;
            }
        }
    }
    return true;
}

nlohmann::json Blackboard::snapshot(std::string_view scope_filter) const {
    nlohmann::json out = nlohmann::json::object();
    nlohmann::json scopes_json = nlohmann::json::object();
    for (const auto &scope_entry : scopes_) {
        if (!scope_filter.empty() && scope_entry.first != scope_filter) {
            continue;
        }
        nlohmann::json vars = nlohmann::json::object();
        for (const auto &var_entry : scope_entry.second) {
            vars[var_entry.first] = valueToJson(var_entry.second);
        }
        scopes_json[scope_entry.first] = std::move(vars);
    }
    out["scopes"] = std::move(scopes_json);

    nlohmann::json timers_json = nlohmann::json::array();
    for (const auto &entry : timers_) {
        nlohmann::json item = nlohmann::json::object();
        item["id"] = entry.second.id;
        item["remaining_s"] = entry.second.remaining_s;
        item["interval_s"] = entry.second.interval_s;
        item["repeat"] = entry.second.repeat;
        item["event_type"] = entry.second.event_type;
        item["target"] = entry.second.target;
        timers_json.push_back(std::move(item));
    }
    out["timers"] = std::move(timers_json);
    return out;
}

void Blackboard::formatTemplate(std::string_view tmpl, std::string &out) const {
    out.clear();
    out.reserve(tmpl.size() + 16);
    size_t pos = 0;
    while (pos < tmpl.size()) {
        const size_t open = tmpl.find('{', pos);
        if (open == std::string_view::npos) {
            out.append(tmpl.substr(pos));
            break;
        }
        out.append(tmpl.substr(pos, open - pos));
        const size_t close = tmpl.find('}', open + 1);
        if (close == std::string_view::npos) {
            out.append(tmpl.substr(open));
            break;
        }
        const std::string_view token = tmpl.substr(open + 1, close - open - 1);
        std::optional<BlackboardValue> val;
        const size_t colon = token.find(':');
        if (colon != std::string_view::npos) {
            // Support "entity:foo:bar" by splitting on the last colon for entity scope.
            const size_t split = token.rfind(':');
            const std::string_view scope = token.substr(0, split);
            const std::string_view name = token.substr(split + 1);
            val = get(scope, name);
        } else {
            val = get("scene", token);
            if (!val) {
                val = get("persistent", token);
            }
        }
        if (val) {
            out.append(asString(*val));
        } else {
            out.push_back('{');
            out.append(token);
            out.push_back('}');
        }
        pos = close + 1;
    }
}

Blackboard &blackboard() {
    static Blackboard instance;
    return instance;
}

} // namespace Game
