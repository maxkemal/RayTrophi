#pragma once

#include "Atmosphere/AtmosphereClimate.h"
#include "BreathingProfile.h"
#include "Camera.h"
#include "Core/PlayerCharacterController.h"
#include "Game/GameComponents.h"
#include "Game/GameEvents.h"

#include <algorithm>
#include <cmath>

namespace Game {

// Simulation-time only. An enabled player emits one event per exhale, shared by
// authored audio and optional cold-weather effects. No wall-clock catch-up.
struct PlayerBreathing {
    Vec3 previous{0.f};
    bool active = false;
    bool cold = false;
    float effort = 0.f;
    float speed = 0.f;
    float depth = 0.f;
    float gain = 0.f;
    const char* motion = "idle";
    float temperature = 15.f;
    float interval = 4.f;
    double phase = 0.55;
    double nextSample = 0.;
    unsigned count = 0;

    void tick(const Camera* camera, const Vec3* feet, double dt, double now,
              std::vector<Event>& events) {
        const auto* player = components().find("player");
        const auto profile = Breath::effective();
        if (!camera || !feet || !profile.enabled ||
            (player && player->health.enabled && player->health.dead)) {
            if (active) {
                *this = {};
            }
            return;
        }
        if (dt <= 0.) {
            return;
        }
        const auto& controller = AppRuntime::characterController();
        if (!active) {
            previous = *feet;
            active = true;
        }
        const float walk = (std::max)(.1f, controller.config().move_speed);
        const float run = (std::max)(walk, controller.config().run_speed);
        const float distance = std::hypot(feet->x - previous.x, feet->z - previous.z);
        previous = *feet;
        const float measured = static_cast<float>(distance / dt);
        const float actual = measured <= run * 2.5f ? measured : 0.f;
        speed += (actual - speed) * static_cast<float>(1. - std::exp(-dt / .15));
        const float sprint = run > walk + .05f
            ? std::clamp((speed - walk) / (run - walk), 0.f, 1.f) : 0.f;
        float load = speed < .08f ? 0.f : .4f * (std::min)(1.f, speed / walk) + .6f * sprint;
        motion = load == 0.f ? (effort > .08f ? "recovering" : "idle")
                              : (sprint > .15f ? "running" : "walking");
        if (player) {
            const auto stamina = player->resources.find("stamina");
            if (stamina != player->resources.end() && stamina->second.max > 0.f) {
                const float fraction = stamina->second.current / stamina->second.max;
                load = (std::max)(load, std::clamp(1.f - fraction, 0.f, 1.f));
            }
        }
        const double tau = load > effort ? 2.2 : profile.recovery;
        effort += (load - effort) * static_cast<float>(1. - std::exp(-dt / tau));
        if (now >= nextSample) {
            const auto sample = atmosphere::sampleAmbient(*feet);
            temperature = sample.temperature_k - atmosphere::kKelvinOffset;
            if (!std::isfinite(temperature)) {
                temperature = 15.f;
            }
            cold = temperature < profile.cold + (cold ? 2.f : 0.f);
            nextSample = now + .5;
        }
        const float chill = std::clamp((8.f - temperature) / 25.f, 0.f, 1.f);
        const auto response = profile.sample(effort, chill);
        interval = response.interval;
        depth = response.depth;
        gain = response.gain;
        phase += dt / interval;
        if (phase < 1.) {
            return;
        }
        phase -= 1.;
        const Vec3 look = camera->lookat - camera->lookfrom;
        const Vec3 forward = look.length_squared() > 1.e-6f
            ? look.normalize() : Vec3(0.f, 0.f, -1.f);
        const Vec3 side = forward.cross(camera->vup);
        const Vec3 right = side.length_squared() > 1.e-6f
            ? side.normalize() : Vec3(1.f, 0.f, 0.f);
        const Vec3 up = right.cross(forward).normalize();
        const Vec3 eye = controller.firstPerson()
            ? camera->lookfrom : *feet + Vec3(0.f, controller.currentCapsuleHeight() - .12f, 0.f);
        // Eye-relative face anchor. Only the emission point follows head pitch and roll.
        const bool nose = depth < .52f;
        const Vec3 puff = eye + forward * .054f - up * (nose ? .049f : .077f);
        const Vec3 direction = (forward - up * (nose ? .12f : .045f)).normalize();
        Event event;
        event.type = "character.breath";
        event.target = "player";
        event.other = cold ? "cold" : "warm";
        event.value = effort;
        event.time_s = now;
        event.normal[0] = direction.x;
        event.normal[1] = direction.y;
        event.normal[2] = direction.z;
        event.position[0] = puff.x;
        event.position[1] = puff.y;
        event.position[2] = puff.z;
        events.push_back(std::move(event));
        ++count;
    }

    nlohmann::json status() const {
        return {{"active", active}, {"temperature_c", temperature}, {"cold", cold},
                {"motion", motion}, {"speed_mps", speed}, {"depth", depth}, {"gain_scale", gain},
                {"effort", effort}, {"interval_s", interval}, {"exhales", count}};
    }
};

} // namespace Game
