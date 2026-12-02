#pragma once

#include "Game/GameEvents.h"
#include "json.hpp"

#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace Game {

struct ScriptValue {
    enum class Kind { Nil, Bool, Number, String };
    Kind kind = Kind::Nil;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;

    static ScriptValue nil() { return ScriptValue{}; }
    static ScriptValue boolean(bool b) {
        ScriptValue v;
        v.kind = Kind::Bool;
        v.bool_val = b;
        return v;
    }
    static ScriptValue number(double n) {
        ScriptValue v;
        v.kind = Kind::Number;
        v.num_val = n;
        return v;
    }
    static ScriptValue string(std::string s) {
        ScriptValue v;
        v.kind = Kind::String;
        v.str_val = std::move(s);
        return v;
    }

    bool truthy() const {
        if (kind == Kind::Nil) return false;
        if (kind == Kind::Bool) return bool_val;
        return true;
    }
    std::string toString() const;
    double toNumber() const;
    nlohmann::json toJson() const;
    static ScriptValue fromJson(const nlohmann::json& j);
};

class ScriptRuntime {
public:
    ScriptRuntime();
    ~ScriptRuntime();

    bool loadSource(const std::string& source, std::string& error);
    bool runSnippet(const std::string& source, std::string& out_result, std::string& error);
    void tick(double dt, double time_s, std::vector<Event>& emitted);
    void onEvent(const Event& ev, std::vector<Event>& emitted);

    void setEnabled(bool enabled) { enabled_ = enabled; }
    bool enabled() const { return enabled_; }
    bool hasActiveScript() const;
    void clear();
    nlohmann::json statusJson() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool enabled_ = true;
    std::string source_;
    std::string last_error_;
    std::deque<std::string> log_;
};

ScriptRuntime& script();

} // namespace Game
