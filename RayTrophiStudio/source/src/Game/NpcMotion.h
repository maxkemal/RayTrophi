#pragma once

#include "Vec3.h"
#include <algorithm>
#include <cmath>
#include <string>

namespace Game {

// Presentation and translation share the same stance clock. An interrupted
// descent settles before the feet can start moving in a standing clip.
struct NpcMotion {
    double lowUntil = 0;
    double standUntil = 0;
    double changedAt = -100;
    double lastStep = -100;
    float speed = 0.f;
    float appliedRate = 1.f;
    float lastBlend = 0.f;
    Vec3 velocity{0.f};

    bool updateStance(bool requested, bool wasLow, bool prone, double now) {
        if (requested && !wasLow && now >= standUntil) {
            lowUntil = now + (prone ? 1.35 : 0.85);
            return true;
        }
        if (wasLow && (requested || now < lowUntil)) {
            return true;
        }
        if (wasLow) {
            standUntil = now + (prone ? 0.90 : 0.52);
        }
        return false;
    }

    static bool transition(const std::string& pose) {
        return pose == "prone_enter" || pose == "prone_exit";
    }

    static int stance(const std::string& pose) {
        if (pose == "prone" || pose == "prone_fire") {
            return 2;
        }
        return pose == "crouch" || pose == "crouch_fire" ? 1 : 0;
    }

    static bool walking(const std::string& pose) {
        return pose == "patrol" || pose == "move_to" || pose == "chase" ||
               pose == "flee" || pose == "aim_walk" || pose == "strafe" ||
               pose == "backpedal";
    }

    static float blend(const std::string& from, const std::string& to, float authored) {
        if (from.empty() || to == "dead" || to == "hit" || to == "melee") {
            return authored;
        }
        if (transition(to)) {
            return (std::min)(authored, 0.20f);
        }
        if (transition(from)) {
            return (std::min)(authored, 0.15f);
        }
        const int a = stance(from);
        const int b = stance(to);
        if (a != b) {
            return (std::max)(authored, (a == 2 || b == 2) ? 0.90f : 0.52f);
        }
        return (std::max)(authored, walking(from) || walking(to) ? 0.32f : 0.22f);
    }

    float cadence(const std::string& pose) const {
        if (!walking(pose)) {
            return 1.f;
        }
        const float stride = pose == "strafe" ? 1.25f : (pose == "backpedal" ? 1.2f : 1.75f);
        return std::clamp(speed / stride, 0.65f, 1.38f);
    }

    // Lateral clips have no root translation. Bound displacement and ramp
    // through zero on reversals instead of switching sides at full velocity.
    Vec3 lateral(const Vec3& desired, float targetSpeed, float dt, double now) {
        if (now - lastStep > (std::max)(0.15, 1.5 * dt)) {
            velocity = Vec3(0.f);
        }
        lastStep = now;
        const Vec3 target = desired * (std::min)(targetSpeed, 1.5f);
        const Vec3 change = target - velocity;
        const float delta = change.length();
        const float maxDelta = 5.f * (std::min)(dt, 0.12f);
        velocity = delta > maxDelta && delta > 1.e-5f
            ? velocity + change * (maxDelta / delta) : target;
        return velocity;
    }
};

} // namespace Game
