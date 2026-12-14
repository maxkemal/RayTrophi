#include "PhysicalPose.h"
#include "Quaternion.h"
#include "RigidBodySystem.h"
#include "scene_data.h"
#include "../Physics/Jolt/JoltWorld.h"

#include <algorithm>
#include <cmath>

namespace PhysicalAnimation {
namespace {
using namespace RayTrophiSim::JoltIntegration;

Matrix4x4 alignAt(const Vec3& center, const Vec3& from, const Vec3& to) {
    return Matrix4x4::translation(center) *
           Quaternion::rotationBetween(from, to).toMatrix() *
           Matrix4x4::translation(-center);
}

// Solve two rigid segments in their animated bend plane. The knee correction
// is expressed before the hip correction because publish composes top-down.
void solve(const Leg& leg, const Pose& pose, Pose& corrections) {
    if (std::abs(leg.lift) < .0005f) {
        return;
    }
    const Vec3 hip = origin(pose.at(leg.hip));
    const Vec3 knee = origin(pose.at(leg.knee));
    const Vec3 foot = origin(pose.at(leg.foot));
    const float a = (knee - hip).length();
    const float b = (foot - knee).length();
    const Vec3 reach = foot + Vec3(0.f, leg.lift, 0.f) - hip;
    if (a < .001f || b < .001f || reach.length() < .001f) {
        return;
    }
    const Vec3 axis = reach.normalize();
    Vec3 bend = knee - hip - axis * Vec3::dot(knee - hip, axis);
    if (bend.length_squared() < 1e-8f) {
        const Vec3 forward = pose.at(leg.hip).transform_vector(Vec3(0.f, 0.f, 1.f));
        bend = forward - axis * Vec3::dot(forward, axis);
        if (bend.length_squared() < 1e-8f) {
            return;
        }
    }
    const float d = std::clamp(reach.length(), std::abs(a - b) + .0001f, a + b - .0001f);
    const float along = (a * a - b * b + d * d) / (2.f * d);
    const float side = std::sqrt((std::max)(0.f, a * a - along * along));
    const Vec3 nextKnee = hip + axis * along + bend.normalize() * side;
    const Vec3 nextFoot = hip + axis * d;
    const Matrix4x4 thigh = alignAt(hip, knee - hip, nextKnee - hip);
    const Vec3 target = thigh.inverse().transform_point(nextFoot);
    const Matrix4x4 shin = alignAt(knee, foot - knee, target - knee);
    corrections[leg.hip] = thigh;
    corrections[leg.knee] = shin;
    // Preserve the clip's ankle orientation through the leg correction.
    const Matrix4x4 undo = (thigh * shin).inverse();
    corrections[leg.foot] = Matrix4x4::translation(foot - undo.transform_point(foot)) * undo;
}

} // namespace

void bendForSupport(const Leg& leg, const Pose& pose, float lift, Pose& corrections) {
    Leg target = leg;
    target.lift = lift;
    solve(target, pose, corrections);
}

void balance(SceneData& scene, Actor& actor, const Pose& pose, Pose& corrections, float dt) {
    auto& legs = actor.profile.legs;
    for (const auto& leg : legs) {
        if (!pose.count(leg.hip) || !pose.count(leg.knee) || !pose.count(leg.foot)) {
            actor.diagnostic = "leg_not_evaluated";
            return;
        }
    }
    auto* system = scene.rigid_body_system.get();
    auto* world = system ? system->sharedWorld() : nullptr;
    if (!world || !world->isInitialized()) {
        actor.diagnostic = "ground_query_unavailable";
        return;
    }
    JoltBodyHandle self = kInvalidBody;
    system->findBodyHandle(actor.profile.target, self);
    const Vec3 hips = (origin(pose.at(legs[0].hip)) + origin(pose.at(legs[1].hip))) * .5f;
    const Vec3 travel = hips - actor.previousRoot;
    const bool continuous = actor.tracked && travel.length() < .75f && dt > 1e-5f;
    Vec3 speed = continuous ? travel / dt : Vec3(0.f);
    speed.y = 0.f;
    Vec3 obstacle = actor.obstruction;
    int supported = 0;
    int movingLeg = 0;
    float fastest = 0.f;
    for (int i = 0; i < 2; ++i) {
        auto& leg = legs[i];
        const Vec3 foot = origin(pose.at(leg.foot));
        if (dt > 0.f) {
            RaycastHit ground;
            const Vec3 start = foot + Vec3(0.f, .24f, 0.f);
            const bool surface = world->raycastIgnoring(start, Vec3(0.f, -1.f, 0.f),
                .48f + actor.profile.sole, self, ground) && ground.normal.y > .55f;
            const float gap = surface ? foot.y - ground.point.y - actor.profile.sole : 1.f;
            leg.supported = surface && gap < .055f && gap > -.20f;
            float lift = leg.supported ? std::clamp(-gap, -.045f, .18f) : 0.f;
            Vec3 stride = foot - leg.previous;
            stride.y = 0.f;
            const float distance = stride.length();
            if (continuous && leg.tracked && distance > .001f && distance < .5f) {
                const float velocity = distance / dt;
                if (velocity > fastest) {
                    fastest = velocity;
                    movingLeg = i;
                }
                RaycastHit wall;
                if (velocity > .45f && world->raycastIgnoring(leg.previous, stride,
                        distance + .045f, self, wall) && std::abs(wall.normal.y) < .55f) {
                    lift = .14f;
                    if (leg.supported && actor.cooldown <= 0.f && speed.length() > .3f) {
                        obstacle = speed;
                    }
                }
            }
            leg.lift += (lift - leg.lift) * (1.f - std::exp(-25.f * dt));
            leg.previous = foot;
            leg.tracked = true;
        }
        supported += leg.supported ? 1 : 0;
        solve(leg, pose, corrections);
    }
    if (dt <= 0.f) {
        return;
    }
    actor.sinceBlocked += dt;
    actor.cooldown = (std::max)(0.f, actor.cooldown - dt);
    actor.stumble = (std::max)(0.f, actor.stumble - dt);
    actor.unsupported = supported || !continuous ? 0.f : actor.unsupported + dt;
    actor.previousRoot = hips;
    actor.tracked = true;
    actor.obstruction = Vec3(0.f);

    // Approximate the support area as a capsule between planted ankles.
    // A single planted foot collapses the segment to a disc.
    Vec3 base = legs[0].supported ? legs[0].previous : legs[1].previous;
    Vec3 span = supported == 2 ? legs[1].previous - base : Vec3(0.f);
    Vec3 predicted = hips + obstacle * .12f - base;
    predicted.y = 0.f;
    span.y = 0.f;
    if (span.length_squared() > 1e-6f) {
        predicted -= span * std::clamp(Vec3::dot(predicted, span) / span.length_squared(),
                                        0.f, 1.f);
    }
    actor.balanceMargin = supported ? .12f - predicted.length() : -.12f;

    // A navigation rejection alone is not a contact. The NPC callback runs
    // only on a solid overlap. Require actual motion for loss of support.
    const bool lost = actor.unsupported > .18f && speed.length() > .5f;
    if (lost && obstacle.length() < .3f) {
        obstacle = speed;
    }
    if (actor.cooldown > 0.f || obstacle.length() < .3f || actor.pending.size() >= 16) {
        return;
    }
    Contact hit;
    hit.bone = legs[movingLeg].hip;
    hit.direction = obstacle.normalize();
    hit.strength = std::clamp(obstacle.length() / actor.profile.fallSpeed, .2f, 1.f);
    hit.fall = !actor.profile.links.empty() &&
               (lost || (actor.balanceMargin < 0.f && obstacle.length() >= actor.profile.fallSpeed));
    actor.pending.push_back(hit);
    actor.stumble = .36f;
    actor.cooldown = .85f;
}

} // namespace PhysicalAnimation
