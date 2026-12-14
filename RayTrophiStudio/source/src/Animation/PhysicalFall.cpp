#include "PhysicalPose.h"
#include "Quaternion.h"
#include "RigidBodySystem.h"
#include "scene_data.h"
#include "../Physics/Jolt/JoltWorld.h"

#include <algorithm>
#include <cmath>

namespace PhysicalAnimation {
using namespace RayTrophiSim::JoltIntegration;

struct Segment {
    JoltBodyHandle body = kInvalidBody;
    JoltConstraintHandle motor = kInvalidConstraint;
    Matrix4x4 initial;
    Matrix4x4 bodyToJoint;
    int parent = -1;
};

struct Fall {
    JoltWorld world;
    std::vector<Segment> segments;
    float elapsed = 0.f;
    float recovery = 0.f;
    float remainder = 0.f;
    bool driving = false;
    bool bracing = false;
};

namespace {
constexpr float step = 1.f / 120.f;
constexpr float rad = .01745329252f;

Matrix4x4 rigid(const Matrix4x4& m) {
    const Vec3 x = m.transform_vector(Vec3(1.f, 0.f, 0.f)).normalize();
    const Vec3 z = Vec3::cross(x, m.transform_vector(Vec3(0.f, 1.f, 0.f))).normalize();
    const Vec3 y = Vec3::cross(z, x);
    const Vec3 p = origin(m);
    return Matrix4x4(x.x, y.x, z.x, p.x,
                     x.y, y.y, z.y, p.y,
                     x.z, y.z, z.z, p.z,
                     0.f, 0.f, 0.f, 1.f);
}

Vec3 bounded(const Vec3& v, float maximum) {
    return v.length() > maximum ? v.normalize() * maximum : v;
}

// Drive only hinges with a useful projection onto the fall direction.
// The local hinge and its limit stay authored; the motor never teleports a hand.
bool brace(Fall& fall, const Profile& profile, const Pose& pose, Vec3 direction) {
    direction.y = 0.f;
    if (direction.length_squared() < 1e-6f) {
        return false;
    }
    direction = direction.normalize();
    bool active = false;
    for (const auto& arm : profile.arms) {
        const Vec3 shoulder = origin(pose.at(arm.shoulder));
        const Vec3 hand = origin(pose.at(arm.hand));
        const Vec3 outward = shoulder - origin(pose.at(profile.links.front().bone));
        Vec3 side = outward - direction * Vec3::dot(outward, direction);
        side.y = 0.f;
        const Vec3 target = direction * .8f + bounded(side, .25f) + Vec3(0.f, -.6f, 0.f);
        for (size_t i = 1; i < profile.links.size(); ++i) {
            const auto& link = profile.links[i];
            if (link.bone != arm.shoulder && link.bone != arm.elbow) {
                continue;
            }
            const auto& seg = fall.segments[i];
            const auto& parent = fall.segments[seg.parent];
            const Vec3 axis = parent.initial.transform_vector(link.axis).normalize();
            const Vec3 lever = hand - origin(seg.initial);
            const Vec3 from = lever - axis * Vec3::dot(lever, axis);
            const Vec3 to = target - axis * Vec3::dot(target, axis);
            if (from.length_squared() < 1e-6f || to.length_squared() < 1e-6f) {
                continue;
            }
            const float angle = std::atan2(Vec3::dot(axis, Vec3::cross(from, to)),
                                           Vec3::dot(from, to));
            const float limit = link.limit * rad;
            const float share = link.bone == arm.shoulder ? .8f : .35f;
            const float goal = std::clamp(angle * share, -limit, limit);
            if (std::abs(goal) > .01f &&
                fall.world.setConstraintMotor(seg.motor, JoltMotorMode::Position, goal)) {
                active = true;
            }
        }
    }
    return active;
}

void stopMotors(Fall& fall) {
    for (size_t i = 1; i < fall.segments.size(); ++i) {
        fall.world.setConstraintMotor(fall.segments[i].motor, JoltMotorMode::Off, 0.f);
    }
    fall.driving = false;
    fall.bracing = false;
}

// This isolated rig has no contact with the actor's own kinematic proxy.
// The floor is explicitly authored in metres. No scene bodies are duplicated.
bool start(Actor& actor, const Pose& pose, const Contact& hit, float dt) {
    auto fall = std::make_shared<Fall>();
    JoltWorld::Config config;
    config.num_threads = 0;
    config.max_bodies = 64;
    config.max_body_pairs = 256;
    config.max_contact_constraints = 256;
    if (!fall->world.init(config)) {
        return false;
    }
    const auto& links = actor.profile.links;
    const Vec3 root = origin(pose.at(links.front().bone));
    JoltBodyDesc floor;
    floor.dynamic = false;
    floor.motion_type = JoltMotionType::Static;
    floor.half_extents = Vec3(64.f, .25f, 64.f);
    floor.transform = Matrix4x4::translation(root.x, actor.profile.ground - .25f, root.z);
    if (fall->world.createBody(floor) == kInvalidBody) {
        return false;
    }
    std::unordered_map<std::string, int> indices;
    for (const auto& link : links) {
        Segment segment;
        segment.initial = rigid(pose.at(link.bone));
        const Vec3 center = origin(segment.initial);
        JoltBodyDesc body;
        body.shape = JoltShapeType::Sphere;
        body.radius = link.radius;
        body.mass = link.mass;
        // A root pivot can be on the sole plane. Offset the sphere, keeping
        // the authored joint fixed when handing the pose to physics.
        const float lift = (std::max)(0.f, actor.profile.ground + link.radius - center.y);
        if (!finite(center) || lift > link.radius + .1f) {
            return false;
        }
        body.transform = Matrix4x4::translation(0.f, lift, 0.f) * segment.initial;
        segment.bodyToJoint = body.transform.inverse() * segment.initial;
        body.restitution = .02f;
        body.angular_damping = .65f;
        const auto prior = actor.previous.find(link.bone);
        if (prior != actor.previous.end() && dt > 1e-5f) {
            const Matrix4x4 previous = rigid(prior->second);
            const Vec3 travel = center - origin(previous);
            if (travel.length() < .75f) {
                body.initial_linear_velocity = bounded(travel / dt, 6.f);
                const Quaternion dq = Quaternion::fromMatrix(segment.initial * previous.inverse());
                const Vec3 spin(dq.x, dq.y, dq.z);
                body.initial_angular_velocity = bounded(spin * ((dq.w < 0.f ? -2.f : 2.f) / dt),
                                                        12.f);
            }
        }
        if (link.bone == actor.lastBone || indices.empty()) {
            body.initial_linear_velocity += hit.direction * (hit.strength * 1.6f);
        }
        segment.body = fall->world.createBody(body);
        if (segment.body == kInvalidBody) {
            return false;
        }
        if (!link.parent.empty()) {
            segment.parent = indices.at(link.parent);
            const auto& parent = fall->segments[segment.parent];
            JoltConstraintDesc joint;
            joint.type = JoltConstraintType::Hinge;
            joint.body_a = parent.body;
            joint.body_b = segment.body;
            joint.anchor = center;
            joint.axis = parent.initial.transform_vector(link.axis);
            joint.limits_enabled = true;
            joint.limit_max = link.limit * rad;
            joint.limit_min = -joint.limit_max;
            joint.motor_max_force = link.mass * 12.f;
            segment.motor = fall->world.createConstraint(joint);
            if (segment.motor == kInvalidConstraint) {
                return false;
            }
        }
        indices[link.bone] = static_cast<int>(fall->segments.size());
        fall->segments.push_back(segment);
    }
    fall->bracing = brace(*fall, actor.profile, pose, hit.direction);
    for (auto& leg : actor.profile.legs) {
        leg.tracked = false;
        leg.supported = false;
        leg.lift = 0.f;
    }
    actor.fall = std::move(fall);
    actor.springs.clear();
    actor.peak = 0.f;
    actor.phase = "falling";
    return true;
}

// The private floor is a solver boundary, never proof of scene support.
bool canStand(SceneData& scene, Actor& actor, const Pose& pose) {
    auto& profile = actor.profile;
    for (auto& leg : profile.legs) {
        leg.supported = false;
    }
    auto* system = scene.rigid_body_system.get();
    auto* world = system ? system->sharedWorld() : nullptr;
    if (!world || !world->isInitialized()) {
        actor.diagnostic = "ground_query_unavailable";
        return false;
    }
    JoltBodyHandle self = kInvalidBody;
    system->findBodyHandle(profile.target, self);
    const auto supported = [&](const Vec3& point, float floorY) {
        RaycastHit hit;
        const Vec3 start(point.x, floorY + .22f, point.z);
        return world->raycastIgnoring(start, Vec3(0.f, -1.f, 0.f), .32f, self, hit) &&
               hit.normal.y > .55f && std::abs(hit.point.y - floorY) <= .09f;
    };
    const Vec3 root = origin(pose.at(profile.links.front().bone));
    bool feet = profile.legs.empty();
    for (auto& leg : profile.legs) {
        const auto foot = pose.find(leg.foot);
        if (foot == pose.end()) {
            actor.diagnostic = "leg_not_evaluated";
            return false;
        }
        const Vec3 ankle = origin(foot->second);
        leg.supported = supported(ankle, ankle.y - profile.sole);
        feet = feet || leg.supported;
    }
    if (!feet || !supported(root, profile.ground)) {
        for (auto& leg : profile.legs) {
            leg.supported = false;
        }
        actor.diagnostic = "recovery_no_support";
        return false;
    }
    actor.diagnostic = "recovery_blocked";
    std::vector<JoltBodyHandle> hits;
    for (const auto& link : profile.links) {
        const Vec3 center = origin(pose.at(link.bone));
        if (center.y <= profile.ground + link.radius) {
            continue;
        }
        hits.clear();
        world->overlapSphere(center, link.radius * .9f, hits);
        for (const auto body : hits) {
            if (body != self && system->sourceNameForHandle(body) != profile.target) {
                return false;
            }
        }
    }
    return true;
}

void drive(Fall& fall, const Profile& profile, const Pose& pose) {
    for (size_t i = 1; i < fall.segments.size(); ++i) {
        const auto& segment = fall.segments[i];
        const auto& link = profile.links[i];
        const Matrix4x4 relative = rigid(pose.at(link.parent)).inverse() *
                                   rigid(pose.at(link.bone));
        const Matrix4x4 initial = fall.segments[segment.parent].initial.inverse() *
                                  segment.initial;
        const Quaternion q = Quaternion::fromMatrix(relative * initial.inverse());
        const float twist = Vec3::dot(Vec3(q.x, q.y, q.z), link.axis);
        const float angle = 2.f * std::atan2(q.w < 0.f ? -twist : twist, std::abs(q.w));
        const float limit = link.limit * rad;
        fall.world.setConstraintMotor(segment.motor, JoltMotorMode::Position,
                                      std::clamp(angle, -limit, limit));
    }
}

// Correct only the vertical error introduced by the rising pelvis. Convert
// the world-space IK deltas back into the pre-parent space used by publish().
void plantFeet(const Profile& profile, const Pose& pose, const Pose& cumulative,
               float weight, Pose& corrections) {
    for (const auto& leg : profile.legs) {
        if (!leg.supported || !cumulative.count(leg.hip) || !cumulative.count(leg.knee) ||
            !cumulative.count(leg.foot)) {
            continue;
        }
        Pose current;
        for (const auto* name : {&leg.hip, &leg.knee, &leg.foot}) {
            current.emplace(*name, cumulative.at(*name) * pose.at(*name));
        }
        const float y = origin(current.at(leg.foot)).y;
        const float lift = (profile.ground + profile.sole - y) * weight;
        Pose adjustment;
        bendForSupport(leg, current, lift, adjustment);
        for (const auto& [name, delta] : adjustment) {
            const auto& total = cumulative.at(name);
            corrections.at(name) = corrections.at(name) * total.inverse() * delta * total;
        }
    }
}

void writePose(const Actor& actor, const Pose& pose, Pose& corrections) {
    const auto& fall = *actor.fall;
    const float t = std::clamp(fall.recovery / .8f, 0.f, 1.f);
    const float blend = t * t * (3.f - 2.f * t);
    std::vector<Matrix4x4> accumulated;
    accumulated.reserve(fall.segments.size());
    Pose cumulative;
    const bool adjustFeet = t > 0.f && !actor.profile.legs.empty();
    corrections.clear();
    for (size_t i = 0; i < fall.segments.size(); ++i) {
        const auto& segment = fall.segments[i];
        const auto& name = actor.profile.links[i].bone;
        const Matrix4x4 current = rigid(pose.at(name));
        const Matrix4x4 physical = fall.world.getBodyTransform(segment.body) * segment.bodyToJoint;
        const Matrix4x4 inherited = segment.parent < 0 ? Matrix4x4::identity()
                                                      : accumulated[segment.parent];
        const Matrix4x4 relative = inherited.inverse() * physical * current.inverse();
        // Blend local rotations around the animated pivot. Only the root translates.
        const Vec3 pivot = origin(current);
        // Bring the torso upright before completing the pelvis lift.
        const bool biped = !actor.profile.legs.empty();
        const float rise = biped ? blend * blend : blend;
        const Vec3 offset = segment.parent < 0 ? (origin(physical) - pivot) * (1.f - rise)
                                               : Vec3(0.f);
        Quaternion q = Quaternion::fromMatrix(relative);
        q.normalize();
        q = Quaternion::slerp(q, Quaternion(), blend);
        q.normalize();
        const Matrix4x4 delta = Matrix4x4::translation(pivot + offset) *
                                q.toMatrix() * Matrix4x4::translation(-pivot);
        corrections[name] = delta;
        accumulated.push_back(inherited * delta);
        if (adjustFeet) {
            cumulative.emplace(name, accumulated.back());
        }
    }
    if (adjustFeet) {
        const float weight = std::clamp(t * 3.f, 0.f, 1.f);
        plantFeet(actor.profile, pose, cumulative, weight * weight * (3.f - 2.f * weight),
                  corrections);
    }
}
} // namespace

void simulateFall(SceneData& scene, Actor& actor, const Pose& pose, Pose& corrections, float dt) {
    for (const auto& link : actor.profile.links) {
        const auto evaluated = pose.find(link.bone);
        if (evaluated == pose.end() || !finite(origin(evaluated->second)) ||
            !std::isfinite(evaluated->second.determinant()) ||
            std::abs(evaluated->second.determinant()) < 1e-12f) {
            actor.diagnostic = "fall_bone_not_evaluated";
            actor.fall.reset();
            actor.phase.clear();
            return;
        }
    }
    if (!actor.fall && dt > 0.f) {
        for (const auto& hit : actor.pending) {
            if (hit.fall) {
                if (!start(actor, pose, hit, dt)) {
                    actor.diagnostic = "fall_setup_failed";
                }
                break;
            }
        }
        actor.previous.clear();
        for (const auto& link : actor.profile.links) {
            actor.previous.emplace(link.bone, pose.at(link.bone));
        }
    }
    if (!actor.fall) {
        return;
    }
    auto& fall = *actor.fall;
    if (fall.bracing && fall.elapsed >= .38f) {
        stopMotors(fall);
    }
    actor.bracing = fall.bracing;
    if (dt > 0.f) {
        bool grounded = false;
        for (size_t i = 0; i < fall.segments.size(); ++i) {
            const Vec3 center = fall.world.getBodyPosition(fall.segments[i].body);
            const float bottom = center.y - actor.profile.links[i].radius;
            if (bottom <= actor.profile.ground + .025f) {
                grounded = true;
                break;
            }
        }
        if (fall.elapsed > 6.f && !grounded && fall.recovery == 0.f) {
            // Bad ground elevation or a body that left the local floor.
            actor.diagnostic = "fall_ground_unreachable";
            actor.phase = "ragdoll";
            writePose(actor, pose, corrections);
            return;
        }
        if (fall.elapsed >= 1.2f && (grounded || fall.recovery > 0.f)) {
            if (canStand(scene, actor, pose)) {
                actor.phase = "recovering";
                actor.diagnostic.clear();
                drive(fall, actor.profile, pose);
                fall.driving = true;
            } else {
                actor.phase = "ragdoll";
                if (fall.driving) {
                    stopMotors(fall);
                }
            }
        } else if (grounded && fall.elapsed >= .25f) {
            actor.phase = "ragdoll";
        }
        fall.remainder += (std::min)(dt, .1f);
        while (fall.remainder >= step) {
            fall.world.update(step);
            fall.remainder -= step;
            fall.elapsed += step;
            if (fall.driving) {
                fall.recovery += step;
            } else if (fall.recovery > 0.f) {
                fall.recovery = (std::max)(0.f, fall.recovery - step * 2.f);
            }
        }
        if (fall.recovery >= .8f) {
            actor.phase.clear();
            actor.fall.reset();
            actor.tracked = false;
            actor.unsupported = 0.f;
            actor.balanceMargin = 0.f;
            actor.stumble = 0.f;
            actor.cooldown = .85f;
            actor.previous.clear();
            corrections.clear();
            return;
        }
    }
    writePose(actor, pose, corrections);
}

} // namespace PhysicalAnimation
