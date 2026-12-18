#pragma once

#include "Matrix4x4.h"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

class AnimationController;
class TriangleMesh;
struct SceneData;

namespace PhysicalAnimation {

using Pose = std::unordered_map<std::string, Matrix4x4>;

struct Spring {
    Vec3 angle{0.f};
    Vec3 speed{0.f};
};

struct Contact {
    Vec3 point{0.f};
    Vec3 direction{0.f};
    float strength = 0.f;
    std::string bone;
    bool fall = false;
};

struct Leg {
    std::string hip;
    std::string knee;
    std::string foot;
    Vec3 previous{0.f};
    bool tracked = false;
    bool supported = false;
    float lift = 0.f;
};

struct Arm {
    std::string shoulder;
    std::string elbow;
    std::string hand;
};

struct Link {
    std::string bone;
    std::string parent;
    Vec3 axis{1.f, 0.f, 0.f};
    float mass = 1.f;
    float radius = .06f;
    float limit = 60.f;
};

struct Fall;

struct Profile {
    std::string target;
    float limit = 18.f;
    float frequency = 3.5f;
    float propagation = .35f;
    float eventStrength = .45f;
    std::vector<Leg> legs;
    std::vector<Arm> arms;
    std::vector<Link> links;
    float sole = .08f;
    float ground = 0.f;
    float fallSpeed = 2.8f;
};

struct Actor {
    std::weak_ptr<AnimationController> owner;
    std::weak_ptr<TriangleMesh> targetMesh;
    uint64_t revision = 0;
    Profile profile;
    std::unordered_map<std::string, Spring> springs;
    std::vector<Contact> pending;
    std::string lastBone;
    std::string lastRegion;
    std::string diagnostic;
    float peak = 0.f;
    float recovery = 0.f; // 0 = steady, 1 = freshly staggered (stiffness softens then recovers)
    bool enabled = true;
    bool applied = false;
    bool defeated = false;
    bool bracing = false;
    float stumble = 0.f;
    float cooldown = 0.f;
    std::shared_ptr<Fall> fall;
    std::string phase;
    Pose previous;
    Vec3 previousRoot{0.f};
    bool tracked = false;
    float unsupported = 0.f;
    Vec3 obstruction{0.f};
    float sinceBlocked = 1.f;
    float lastTimeline = -1.f;
    float heldSeconds = 0.f;
    float balanceMargin = 0.f;
};

void balance(SceneData& scene, Actor& actor, const Pose& pose, Pose& corrections, float dt);
void bendForSupport(const Leg& leg, const Pose& pose, float lift, Pose& corrections);
void simulateFall(SceneData& scene, Actor& actor, const Pose& pose, Pose& corrections, float dt);

Matrix4x4 around(const Vec3& pivot, const Vec3& axis, float radians);
Vec3 origin(const Matrix4x4& transform);
bool finite(const Vec3& v);
bool advance(Spring& spring, float hz, float limit, float dt);

} // namespace PhysicalAnimation
