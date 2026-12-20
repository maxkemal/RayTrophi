#pragma once

#include "Game/GameNavigation.h"
#include "Game/GameNpcTactics.h"
#include "NpcCrowd.h"
#include "../Physics/Jolt/JoltWorld.h"
#include <cmath>

namespace Game {

// Short local reaction to a game damage event. Never replaces a waypoint,
// creates a group assignment or reads the position of an unseen character.
struct NpcSafety {
    double until = -1;
    double moveUntil = -1;
    bool selected = false;
    bool moving = false;
    bool sheltered = false;
    Vec3 destination{0.f};
    Vec3 observation{0.f};
    bool observed = false;

    const char* state(double now) const {
        if (now >= until) {
            return "none";
        }
        if (!selected) {
            return "react";
        }
        if (moving) {
            return "avoid";
        }
        return sheltered ? "sheltered" : "low";
    }

    bool update(RayTrophiSim::JoltIntegration::JoltWorld* world, const Vec3& feet,
                const Vec3& other, bool visible, bool mobile, bool commanded,
                double now, NpcTacticalDecision& out) {
        if (commanded) {
            until = -1;
            return false;
        }
        if (out.pose_override == "hit") {
            if (now >= until) {
                selected = moving = sheltered = observed = false;
            }
            if (visible) {
                observed = true;
                observation = other;
            }
            until = now + 3.4;
            return false;
        }
        if (now >= until || out.pose_override == "melee") {
            return false;
        }
        using namespace RayTrophiSim::JoltIntegration;
        auto behindScenery = [&](const Vec3& p) {
            if (!world || !observed) {
                return false;
            }
            const Vec3 origin = p + Vec3(0.f, 0.7f, 0.f);
            const Vec3 delta = observation + Vec3(0.f, 1.f, 0.f) - origin;
            const float distance = delta.length();
            if (distance < 1.f) {
                return false;
            }
            const Vec3 dir = delta / distance;
            RaycastHit hit;
            return world->raycast(origin + dir * 0.45f, dir, distance - 0.75f, hit) &&
                   world->getBodyMotionType(hit.body) == JoltMotionType::Static;
        };
        if (!selected) {
            selected = true;
            sheltered = behindScenery(feet);
            if (!sheltered && mobile && observed && world && navigation().isBaked()) {
                Vec3 delta = observation - feet;
                delta.y = 0.f;
                const float length = delta.length();
                if (length > 0.1f) {
                    const Vec3 side(delta.z / length, 0.f, -delta.x / length);
                    for (float offset : {0.95f, -0.95f, 1.65f, -1.65f}) {
                        Vec3 p = feet;
                        if (!navigation().tryMoveAlongSurface(
                                p, feet.x + side.x * offset, feet.z + side.z * offset) ||
                            !navigation().isWalkable(p.x, p.z) ||
                            !npcCrowd().permits(p, nullptr, true)) {
                            continue;
                        }
                        const bool blockedView = behindScenery(p);
                        if (!moving || blockedView) {
                            destination = p;
                            moving = true;
                            moveUntil = now + 1.45;
                        }
                        if (blockedView) {
                            break;
                        }
                    }
                }
            }
        }
        out = {};
        out.active = true;
        out.face_target = visible;
        Vec3 step = destination - feet;
        step.y = 0.f;
        if (moving && (now >= moveUntil || step.length() < 0.25f || !mobile)) {
            moving = false;
            sheltered = behindScenery(feet);
        }
        if (moving) {
            out.override_move = true;
            out.desired_move_dir = step / step.length();
            out.speed_scale = 0.85f;
            out.pose_override = "strafe";
        } else {
            out.hold_position = true;
            out.pose_override = "crouch";
        }
        return true;
    }
};

} // namespace Game
