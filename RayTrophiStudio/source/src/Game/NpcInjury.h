#pragma once

#include "Game/GameComponents.h"
#include "Api/RtApiAnimation.h"
#include <algorithm>
#include <cmath>

namespace Game {

struct NpcDeath {
    std::string pose;
    bool frozen = false;

    void update(bool dead, const NpcAgentComponent& npc, const std::string& previous,
                bool low, bool prone, bool moving) {
        if (!dead) {
            if (frozen) {
                (void)rtapi::setAnimPaused(npc.character, false);
            }
            frozen = false;
            pose.clear();
            return;
        }
        if (!pose.empty()) {
            return;
        }
        if ((low && prone) || previous == "prone_exit" || previous == "prone" ||
            previous == "prone_fire") {
            pose = npc.animations.contains("dead_prone") ? "dead_prone" : "prone";
        } else if (low || previous == "crouch" || previous == "crouch_fire") {
            pose = npc.animations.contains("dead_crouch") ? "dead_crouch" : "crouch";
        } else {
            pose = moving && npc.animations.contains("dead_moving") ? "dead_moving" : "dead";
        }
    }

    void freezeFallback(const NpcAgentComponent& npc, bool owns) {
        if (owns && !frozen && (pose == "prone" || pose == "crouch")) {
            frozen = rtapi::setAnimPaused(npc.character, true).ok;
        }
    }
};

struct NpcInjury {
    float previous = 1.f;
    double until = 0;
    Vec3 destination{0.f};
    bool limping = false;
    bool retreating = false;

    void update(EntityRecord& rec, const Vec3& feet, const Vec3* threat, float yaw,
                double now, bool manualGoal) {
        auto& npc = rec.npc_agent;
        const auto& hp = rec.health;
        const bool enabled = hp.enabled && hp.max > 0.f && !hp.dead &&
            std::find(rec.tags.begin(), rec.tags.end(), "npc_injury:retreat") != rec.tags.end();
        const float ratio = enabled ? hp.current / hp.max : 1.f;
        const bool hurt = ratio < previous;
        previous = ratio;
        limping = ratio <= .70f;
        if (!limping || manualGoal || npc.move_speed <= 0.f) {
            until = 0;
        } else if (hurt) {
            // Remember the contact point. Hidden targets cannot steer a retreat.
            Vec3 away = threat ? feet - *threat : Vec3(0.f);
            away.y = 0.f;
            const float len = away.length();
            away = len > .01f ? away / len : Vec3(-std::sin(yaw), 0.f, -std::cos(yaw));
            destination = feet + away * 5.f;
            until = now + 6.0;
            npc.current_path.clear();
            npc.path_index = 0;
        }
        const bool active = now < until &&
            std::hypot(feet.x - destination.x, feet.z - destination.z) > .65f;
        if (!active && retreating) {
            until = 0;
            npc.current_path.clear();
            npc.path_index = 0;
            if (npc.state == "flee" && npc.role != "flee") {
                npc.state = npc.role == "patrol" ? "patrol" : "idle";
            }
        }
        retreating = active;
        if (active) {
            npc.state = "flee";
        }
    }
};

} // namespace Game
