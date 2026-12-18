#pragma once

#include "Game/GameModule.h"
#include "Game/GameComponents.h"
#include <algorithm>
#include <cmath>

namespace Game::Breath {
using Json = nlohmann::json;

struct Profile {
    bool enabled = false;
    bool vapor = true;
    float idle = 4.25f;
    float walk = 3.25f;
    float run = 1.9f;
    float gain = .55f;
    float depth = .85f;
    float recovery = 8.f;
    float cold = 5.f;

    Json json() const {
        return {{"enabled", enabled}, {"vapor", vapor}, {"idle_s", idle},
                {"walk_s", walk}, {"run_s", run}, {"gain", gain}, {"depth", depth},
                {"recovery_s", recovery}, {"cold_c", cold}};
    }

    bool patch(const Json& input, std::string& error) {
        if (!input.is_object()) {
            error = "Breathing settings must be an object";
            return false;
        }
        const auto keys = json();
        for (auto it = input.begin(); it != input.end(); ++it) {
            if (!keys.contains(it.key())) {
                error = "Unknown breathing setting " + it.key();
                return false;
            }
            if (keys.at(it.key()).is_boolean() ? !it->is_boolean() : !it->is_number()) {
                error = "Invalid type for breathing setting " + it.key();
                return false;
            }
        }
        enabled = input.value("enabled", enabled);
        vapor = input.value("vapor", vapor);
        const auto read = [&](const char* key, float& v, float lo, float hi) {
            v = input.value(key, v);
            if (std::isfinite(v) && v >= lo && v <= hi) {
                return true;
            }
            error = std::string(key) + " must be in [" + std::to_string(lo) +
                ", " + std::to_string(hi) + "]";
            return false;
        };
        if (!read("idle_s", idle, 1.2f, 12.f) || !read("walk_s", walk, 1.2f, 12.f) ||
            !read("run_s", run, 1.2f, 12.f) || !read("gain", gain, 0.f, 1.f) ||
            !read("depth", depth, .2f, 1.5f) || !read("recovery_s", recovery, 1.f, 30.f) ||
            !read("cold_c", cold, -30.f, 20.f)) {
            return false;
        }
        if (idle < walk || walk < run) {
            error = "Set resting interval >= walking interval >= running interval";
            return false;
        }
        return true;
    }

    struct Sample {
        float interval, depth, gain, pitch;
    };

    Sample sample(float effort, float chill) const {
        const float seconds = effort <= .4f
            ? idle + (walk - idle) * (effort / .4f)
            : walk + (run - walk) * ((effort - .4f) / .6f);
        const float interval = (std::max)(1.2f, seconds - .45f * chill);
        const float pace = std::clamp((1.f / interval - .2f) * 2.f, 0.f, 1.f);
        const float volume = (std::min)(1.f, depth * (.33f + .67f * effort));
        return {interval, volume, gain * (.22f + 1.05f * volume) * (.8f + .5f * pace),
                .98f + .24f * pace - .12f * volume};
    }
};

inline Profile saved;
inline bool configured = false;

inline Profile effective() {
    if (configured) {
        return saved;
    }
    Profile legacy;
    legacy.enabled = components().hasTag("player", "breathing");
    return legacy;
}

inline void bind(ModuleHooks& hooks) {
    hooks.design_save = [](const std::string&, const std::string&) -> Json {
        return configured ? Json{{"breathing", saved.json()}} : Json(nullptr);
    };
    hooks.design_reset = [](bool) {
        saved = {};
        configured = false;
    };
    hooks.design_apply = [](SceneData&, const Json& design, const auto& note) {
        saved = {};
        configured = design.contains("breathing");
        std::string error;
        if (configured && !saved.patch(design.at("breathing"), error)) {
            saved = {};
            note("breathing: " + error);
        }
    };
}
} // namespace Game::Breath
