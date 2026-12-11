#pragma once

// Mirrors Input::BodyProxyRig capsules into ANY JoltWorld as kinematic bodies, so a
// tracked person pushes dynamic bodies with the real motion of their limbs. The world is
// the caller's choice (a game module's private world today, the shared v2 world later);
// what a contact means is the caller's choice too — this layer only reports it.
//
// Rules (docs/dev/PLAYER_BODY_PROXY.md):
//  - never teleports: each step moves toward the tracked capsule with MoveKinematic, and
//    every end point is speed-capped (a tracking jump must not fling what it touches);
//  - a bone whose joints lose confidence is removed, not frozen;
//  - a bone that (re)appears inside a dynamic body starts as a sensor and turns solid
//    once it no longer overlaps one, so nothing is flung out;
//  - "sensor bones" never push; their contacts are still reported (with closing speed).
// Kinematic-vs-kinematic and kinematic-vs-static pairs do not collide in Jolt, so people
// do not push each other and a held (kinematic) object is not knocked away.

#include "JoltWorld.h"
#include "Input/BodyProxy.h"

#include <cstdint>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace RayTrophiSim {
namespace JoltIntegration {

struct BodyProxyContact {
    int person = -1;
    Input::BodyBone bone = Input::BodyBone::Torso;
    JoltBodyHandle other = kInvalidBody;
    Vec3 point = Vec3(0.0f);
    Vec3 normal = Vec3(0.0f);   // from the proxy toward the other body
    float closing_speed = 0.0f; // m/s, > 0 = approaching
    bool is_new = false;
    bool sensor = false;        // the proxy bone was a sensor (did not push)
    bool push_started = false;  // first qualifying solid contact in this episode
};

class BodyProxyJoltMirror {
  public:
    explicit BodyProxyJoltMirror(JoltWorld &world) : world_(world) {}
    ~BodyProxyJoltMirror() { clear(); }
    BodyProxyJoltMirror(const BodyProxyJoltMirror &) = delete;
    BodyProxyJoltMirror &operator=(const BodyProxyJoltMirror &) = delete;

    // Bones that never push (bit = Input::bodyBoneBit). Changing it rebuilds the bodies.
    void setSensorBones(std::uint32_t mask);
    std::uint32_t sensorBones() const { return sensor_bones_; }

    // Call once per physics step, BEFORE world.update(step).
    void sync(const Input::BodyProxyRig &rig, float step);
    // Call AFTER world.update + drainContactEvents: moves every event that involves a
    // proxy body out of `events` into `out` (proxy-vs-proxy events are dropped). Contacts
    // of bones that are still settling are dropped too.
    void takeContacts(std::vector<ContactEvent> &events, std::vector<BodyProxyContact> &out);
    bool owns(JoltBodyHandle handle) const { return owners_.count(handle) != 0; }
    void clear();

    std::size_t bodyCount() const { return owners_.size(); }
    std::uint64_t created = 0;
    std::uint64_t settled = 0;    // sensor -> solid transitions after a (re)appearance
    std::uint64_t capped_steps = 0; // end-point moves limited by max_speed_m_s
    std::uint64_t restarts = 0;     // tracking jumps that re-seeded a person's bones

  private:
    struct Bone {
        JoltBodyHandle handle = kInvalidBody;
        float radius = 0.0f;
        float half_height = 0.0f; // 0 => sphere
        bool settling = false;
        Vec3 a = Vec3(0.0f), b = Vec3(0.0f); // where the body is (capped toward the rig)
    };
    struct Person {
        std::array<Bone, Input::kBodyBoneCount> bones{};
        bool seen = false;
        std::uint64_t epoch = 0;
    };
    struct Owner {
        int person = -1;
        Input::BodyBone bone = Input::BodyBone::Torso;
    };

    void removeBone(Bone &bone);
    void createBone(int person, Input::BodyBone id, Bone &bone, bool sensor, bool settling);
    bool overlapsDynamic(const Bone &bone) const;

    JoltWorld &world_;
    std::uint32_t sensor_bones_ = 0;
    std::map<int, Person> persons_;
    std::unordered_map<JoltBodyHandle, Owner> owners_;
    std::unordered_set<std::uint64_t> previous_push_pairs_;
    std::unordered_set<std::uint64_t> current_push_pairs_;
    mutable std::vector<JoltBodyHandle> overlap_scratch_;
};

} // namespace JoltIntegration
} // namespace RayTrophiSim
