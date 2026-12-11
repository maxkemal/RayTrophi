#pragma once

// Engine-generic camera shake (first-person plan F4). Header-only on purpose: Studio and
// the generated Player project both see it without a project-file change.
//
// Producers: the core rule action "camera.shake" and IPC game.camera_shake. Consumer: the
// camera owner (the character controller) samples it once per rendered frame and adds the
// offset on top of its steady pose. Nothing here knows a game, an event name or a camera.
//
// Each shake decays as (1 - t/duration)^2. The motion is a fixed sum of sines per axis with
// a per-shake phase seed, so a shake is deterministic for a given seed and frame times.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

#include "json.hpp"

namespace Game::CameraShake {

struct Params {
    float amplitude_m = 0.04f;   // peak position offset (camera right/up)
    float angle_deg = 1.2f;      // peak yaw/pitch, roll is half of it
    float duration_s = 0.35f;
    float frequency_hz = 16.0f;
};

// Camera-local offset: right/up/forward in metres, yaw/pitch/roll in radians.
struct Offset {
    float right = 0.f, up = 0.f, forward = 0.f;
    float yaw = 0.f, pitch = 0.f, roll = 0.f;
    bool active = false;
};

inline constexpr size_t kMaxShakes = 8;

namespace detail {
struct Instance {
    Params params;
    float time = 0.f;
    float seed = 0.f;
};
struct State {
    std::mutex mutex;
    std::vector<Instance> shakes;
    uint32_t triggered = 0;
    uint32_t serial = 0;
    Offset last;
};
inline State& state() {
    static State s;
    return s;
}
inline float wave(float t, float hz, float seed, float k) {
    constexpr float kTau = 6.28318530718f;
    // Two incommensurate sines: reads as noise, stays smooth.
    return 0.6f * std::sin(kTau * hz * t + seed * k) +
           0.4f * std::sin(kTau * hz * 1.71f * t + seed * (k + 2.3f));
}
} // namespace detail

inline bool validParams(const Params& p) {
    const auto finite = [](float v) { return std::isfinite(v); };
    return finite(p.amplitude_m) && finite(p.angle_deg) && finite(p.duration_s) &&
           finite(p.frequency_hz) && p.amplitude_m >= 0.f && p.amplitude_m <= 2.f &&
           p.angle_deg >= 0.f && p.angle_deg <= 30.f && p.duration_s > 0.f &&
           p.duration_s <= 10.f && p.frequency_hz > 0.f && p.frequency_hz <= 60.f;
}

// Adds a shake. When kMaxShakes are running the one closest to its end is replaced.
inline bool trigger(const Params& p) {
    if (!validParams(p) || (p.amplitude_m <= 0.f && p.angle_deg <= 0.f)) {
        return false;
    }
    auto& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    detail::Instance instance{p, 0.f, 1.f + 0.6180339887f * static_cast<float>(++s.serial)};
    if (s.shakes.size() >= kMaxShakes) {
        auto oldest = std::max_element(s.shakes.begin(), s.shakes.end(),
                                       [](const auto& a, const auto& b) {
                                           return a.time / a.params.duration_s <
                                                  b.time / b.params.duration_s;
                                       });
        *oldest = instance;
    } else {
        s.shakes.push_back(instance);
    }
    ++s.triggered;
    return true;
}

inline void clear() {
    auto& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.shakes.clear();
    s.last = {};
}

// Advances every shake by dt and returns the summed offset. Call once per rendered frame
// from the single camera owner; finished shakes are dropped.
inline Offset sample(float dt) {
    auto& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    Offset out;
    if (s.shakes.empty()) {
        s.last = out;
        return out;
    }
    constexpr float kDegToRad = 0.0174532925f;
    for (auto& shake : s.shakes) {
        shake.time += std::isfinite(dt) ? (std::max)(dt, 0.f) : 0.f;
        const float x = std::clamp(1.f - shake.time / shake.params.duration_s, 0.f, 1.f);
        const float envelope = x * x;
        if (envelope <= 0.f) {
            continue;
        }
        const float t = shake.time, hz = shake.params.frequency_hz, seed = shake.seed;
        const float a = shake.params.amplitude_m * envelope;
        const float r = shake.params.angle_deg * kDegToRad * envelope;
        out.right += a * detail::wave(t, hz, seed, 1.0f);
        out.up += a * detail::wave(t, hz, seed, 2.7f);
        out.yaw += r * detail::wave(t, hz, seed, 4.1f);
        out.pitch += r * detail::wave(t, hz, seed, 5.9f);
        out.roll += 0.5f * r * detail::wave(t, hz, seed, 7.3f);
        out.active = true;
    }
    s.shakes.erase(std::remove_if(s.shakes.begin(), s.shakes.end(),
                                  [](const auto& shake) {
                                      return shake.time >= shake.params.duration_s;
                                  }),
                   s.shakes.end());
    s.last = out;
    return out;
}

inline nlohmann::json status() {
    auto& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    nlohmann::json running = nlohmann::json::array();
    for (const auto& shake : s.shakes) {
        running.push_back({{"amplitude_m", shake.params.amplitude_m},
                           {"angle_deg", shake.params.angle_deg},
                           {"duration_s", shake.params.duration_s},
                           {"frequency_hz", shake.params.frequency_hz},
                           {"elapsed_s", shake.time}});
    }
    return {{"active", s.last.active || !s.shakes.empty()},
            {"running", running},
            {"triggered_total", s.triggered},
            {"last_offset",
             {{"right", s.last.right}, {"up", s.last.up}, {"forward", s.last.forward},
              {"yaw", s.last.yaw}, {"pitch", s.last.pitch}, {"roll", s.last.roll}}}};
}

} // namespace Game::CameraShake
