#pragma once

#include "Core/PlayerSceneLoad.h"
#include "globals.h"

#include <chrono>
#include <string>

namespace AppRuntime {

// Main thread only. Stop after the first successful scene presentation.
// Scene checkpoints nest inside open_project and the wait for the first frame.
class PlayerStartupTiming {
    using Clock = std::chrono::steady_clock;
    Clock::time_point start_ = Clock::now();
    Clock::time_point last_ = start_;
    bool active_ = true;
    bool firstRender_ = true;

public:
    bool active() const {
        return active_;
    }

    void mark(const char* phase) {
        if (!active_) {
            return;
        }
        const auto now = Clock::now();
        using Ms = std::chrono::duration<double, std::milli>;
        SCENE_LOG_INFO(std::string("[PlayerTiming] ") + phase +
                       " step_ms=" + std::to_string(Ms(now - last_).count()) +
                       " total_ms=" + std::to_string(Ms(now - start_).count()));
        last_ = now;
    }

    void beginRender() {
        if (active_ && firstRender_) {
            mark("wait_for_render");
        }
    }

    void endRender() {
        if (active_ && firstRender_) {
            firstRender_ = false;
            mark("first_render_call");
        }
    }

    void finish(const char* phase) {
        mark(phase);
        active_ = false;
        const auto report = playerSceneLoad().status();
        for (const auto& stage : report.at("stages")) {
            SCENE_LOG_INFO(std::string("[PlayerTiming] nested ") + stage.dump());
        }
        SCENE_LOG_INFO(std::string("[PlayerTiming] scene_ms=") +
                       report.at("elapsed_ms").dump());
    }
};

} // namespace AppRuntime
