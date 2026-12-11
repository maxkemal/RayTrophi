#include "BodyProxyJoltMirror.h"

#include <algorithm>
#include <cmath>

namespace RayTrophiSim {
namespace JoltIntegration {
namespace {

constexpr float kShapeTolerance = 0.25f;   // relative size change that rebuilds a shape

// Rotation taking +Y to `axis` (capsule long axis), as columns of a rot+trans matrix.
Matrix4x4 capsulePose(const Vec3 &a, const Vec3 &b) {
    Matrix4x4 m = Matrix4x4::identity();
    const Vec3 centre = (a + b) * 0.5f;
    Vec3 y = b - a;
    const float length = y.length();
    if (length > 1e-5f) {
        y = y * (1.0f / length);
        const Vec3 helper = std::fabs(y.x) < 0.9f ? Vec3(1.0f, 0.0f, 0.0f) : Vec3(0.0f, 0.0f, 1.0f);
        const Vec3 x = Vec3::cross(y, helper).normalize();
        const Vec3 z = Vec3::cross(x, y);
        for (int row = 0; row < 3; ++row) {
            m.m[row][0] = x[row];
            m.m[row][1] = y[row];
            m.m[row][2] = z[row];
        }
    }
    for (int row = 0; row < 3; ++row) {
        m.m[row][3] = centre[row];
    }
    return m;
}

Vec3 stepToward(const Vec3 &from, const Vec3 &to, float max_move, bool &capped) {
    const Vec3 delta = to - from;
    const float length = delta.length();
    if (length > max_move && length > 0.0f) {
        capped = true;
        return from + delta * (max_move / length);
    }
    return to;
}

bool sizeChanged(float current, float wanted) {
    const float base = std::max(current, 1e-3f);
    return std::fabs(wanted - current) > kShapeTolerance * base;
}

} // namespace

void BodyProxyJoltMirror::setSensorBones(std::uint32_t mask) {
    if (mask == sensor_bones_) {
        return;
    }
    sensor_bones_ = mask;
    clear(); // next sync recreates every bone with its new kind
}

void BodyProxyJoltMirror::removeBone(Bone &bone) {
    if (bone.handle != kInvalidBody) {
        owners_.erase(bone.handle);
        world_.removeBody(bone.handle);
    }
    bone.handle = kInvalidBody;
}

void BodyProxyJoltMirror::clear() {
    for (auto &entry : persons_) {
        for (auto &bone : entry.second.bones) {
            removeBone(bone);
        }
    }
    persons_.clear();
    owners_.clear();
    previous_push_pairs_.clear();
    current_push_pairs_.clear();
}

void BodyProxyJoltMirror::createBone(int person, Input::BodyBone id, Bone &bone, bool sensor,
                                     bool settling) {
    removeBone(bone);
    JoltBodyDesc desc;
    desc.shape = bone.half_height > 1e-4f ? JoltShapeType::Capsule : JoltShapeType::Sphere;
    desc.radius = bone.radius;
    desc.half_height = std::max(bone.half_height, 1e-4f);
    desc.motion_type = JoltMotionType::Kinematic;
    desc.dynamic = false;
    desc.is_sensor = sensor || settling;
    desc.transform = capsulePose(bone.a, bone.b);
    desc.friction = 0.3f;
    desc.restitution = 0.1f;
    desc.sleep_enabled = false;
    bone.handle = world_.createBody(desc);
    // Sensors settle too: a sensor forearm born inside a balloon reported a 4 m/s "hit"
    // while chasing its first target and popped it (2026-12-01).
    bone.settling = settling;
    if (bone.handle != kInvalidBody) {
        owners_[bone.handle] = Owner{person, id};
        ++created;
    }
}

bool BodyProxyJoltMirror::overlapsDynamic(const Bone &bone) const {
    auto &scratch = overlap_scratch_;
    for (const float t : {0.0f, 0.5f, 1.0f}) {
        const Vec3 point = bone.a + (bone.b - bone.a) * t;
        world_.overlapSphere(point, bone.radius, scratch, false);
        for (const JoltBodyHandle handle : scratch) {
            if (!owners_.count(handle) &&
                world_.getBodyMotionType(handle) == JoltMotionType::Dynamic) {
                return true;
            }
        }
    }
    return false;
}

void BodyProxyJoltMirror::sync(const Input::BodyProxyRig &rig, float step) {
    if (!(step > 0.0f)) {
        return;
    }
    const auto &people = rig.persons();
    for (auto it = persons_.begin(); it != persons_.end();) {
        if (!people.count(it->first)) {
            for (auto &bone : it->second.bones) {
                removeBone(bone);
            }
            it = persons_.erase(it);
        } else {
            ++it;
        }
    }
    const float max_move = rig.config().max_speed_m_s * step;
    for (const auto &entry : people) {
        Person &person = persons_[entry.first];
        if (person.seen && person.epoch != entry.second.epoch) {
            // Tracking jumped: re-seed every bone at the new place (settling), never drag
            // capsules through the room to catch up.
            for (auto &bone : person.bones) {
                removeBone(bone);
            }
            ++restarts;
        }
        person.seen = true;
        person.epoch = entry.second.epoch;
        for (std::size_t i = 0; i < Input::kBodyBoneCount; ++i) {
            const auto id = static_cast<Input::BodyBone>(i);
            const auto &capsule = entry.second.bones[i];
            Bone &bone = person.bones[i];
            if (!capsule.active || !(capsule.radius > 0.0f)) {
                removeBone(bone);
                continue;
            }
            const bool sensor = (sensor_bones_ & Input::bodyBoneBit(id)) != 0;
            const float half = 0.5f * (capsule.b - capsule.a).length();
            if (bone.handle == kInvalidBody) {
                bone.a = capsule.a;
                bone.b = capsule.b;
                bone.radius = capsule.radius;
                bone.half_height = half;
                createBone(entry.first, id, bone, sensor, true);
                continue;
            }
            bool capped = false;
            bone.a = stepToward(bone.a, capsule.a, max_move, capped);
            bone.b = stepToward(bone.b, capsule.b, max_move, capped);
            if (capped) {
                ++capped_steps;
            }
            const float current_half = 0.5f * (bone.b - bone.a).length();
            if (bone.settling) {
                if (!overlapsDynamic(bone)) {
                    bone.half_height = current_half;
                    bone.radius = capsule.radius;
                    createBone(entry.first, id, bone, sensor, false);
                    ++settled;
                    continue;
                }
            } else if (sizeChanged(bone.radius, capsule.radius) ||
                       (bone.half_height > 1e-4f && sizeChanged(bone.half_height, current_half))) {
                // A shape cannot be resized in place; a rebuilt bone settles again.
                bone.radius = capsule.radius;
                bone.half_height = current_half;
                createBone(entry.first, id, bone, sensor, true);
                continue;
            }
            world_.moveKinematic(bone.handle, capsulePose(bone.a, bone.b), step);
        }
    }
}

void BodyProxyJoltMirror::takeContacts(std::vector<ContactEvent> &events,
                                       std::vector<BodyProxyContact> &out) {
    current_push_pairs_.clear();
    auto keep = events.begin();
    for (auto it = events.begin(); it != events.end(); ++it) {
        const auto a = owners_.find(it->body_a);
        const auto b = owners_.find(it->body_b);
        if (a == owners_.end() && b == owners_.end()) {
            *keep++ = *it;
            continue;
        }
        if (a != owners_.end() && b != owners_.end()) {
            continue;
        }
        const bool proxy_is_a = a != owners_.end();
        const Owner &owner = proxy_is_a ? a->second : b->second;
        const auto bone_it = persons_.find(owner.person);
        if (bone_it == persons_.end() ||
            bone_it->second.bones[static_cast<std::size_t>(owner.bone)].settling) {
            continue;
        }
        BodyProxyContact contact;
        contact.person = owner.person;
        contact.bone = owner.bone;
        contact.other = proxy_is_a ? it->body_b : it->body_a;
        contact.point = it->point;
        contact.normal = proxy_is_a ? it->normal : -it->normal;
        contact.closing_speed = it->closing_speed;
        contact.is_new = it->is_new;
        contact.sensor = it->is_sensor;
        if (!contact.sensor) {
            // OnContactAdded can be filtered out before a solid contact qualifies.
            const JoltBodyHandle proxy = proxy_is_a ? it->body_a : it->body_b;
            const auto pair = (static_cast<std::uint64_t>(proxy) << 32) | contact.other;
            contact.push_started = current_push_pairs_.insert(pair).second &&
                                   !previous_push_pairs_.contains(pair);
        }
        out.push_back(contact);
    }
    previous_push_pairs_.swap(current_push_pairs_);
    events.erase(keep, events.end());
}

} // namespace JoltIntegration
} // namespace RayTrophiSim
