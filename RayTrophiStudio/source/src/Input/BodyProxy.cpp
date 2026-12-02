#include "Input/BodyProxy.h"

#include <algorithm>
#include <cmath>
#include <set>

namespace Input {
namespace {

struct BoneSpec {
    BodyBone bone;
    const char *name;
    int joint_a;          // index into kBodyJoints
    int joint_b;          // same as joint_a for a sphere
    float radius_per_m;   // radius as a fraction of the person's height
};

int jointIndex(const char *name) {
    for (std::size_t i = 0; i < kBodyJoints.size(); ++i) {
        if (std::string(kBodyJoints[i]) == name) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

const std::array<BoneSpec, kBodyBoneCount> &boneSpecs() {
    // Radii are fractions of the head->ankle height (a 1.3 m child: head 0.10 m,
    // forearm 0.04 m). The torso radius is widened from the shoulder span below.
    static const std::array<BoneSpec, kBodyBoneCount> specs = {{
        {BodyBone::Head, "head", jointIndex("head"), jointIndex("head"), 0.075f},
        {BodyBone::Torso, "torso", jointIndex("neck"), jointIndex("pelvis"), 0.09f},
        {BodyBone::LeftUpperArm, "l_upper_arm", jointIndex("l_shoulder"), jointIndex("l_elbow"), 0.035f},
        {BodyBone::LeftForearm, "l_forearm", jointIndex("l_elbow"), jointIndex("l_wrist"), 0.03f},
        {BodyBone::RightUpperArm, "r_upper_arm", jointIndex("r_shoulder"), jointIndex("r_elbow"), 0.035f},
        {BodyBone::RightForearm, "r_forearm", jointIndex("r_elbow"), jointIndex("r_wrist"), 0.03f},
        {BodyBone::LeftThigh, "l_thigh", jointIndex("l_hip"), jointIndex("l_knee"), 0.05f},
        {BodyBone::LeftShin, "l_shin", jointIndex("l_knee"), jointIndex("l_ankle"), 0.04f},
        {BodyBone::RightThigh, "r_thigh", jointIndex("r_hip"), jointIndex("r_knee"), 0.05f},
        {BodyBone::RightShin, "r_shin", jointIndex("r_knee"), jointIndex("r_ankle"), 0.04f},
    }};
    return specs;
}

Vec3 toVec3(const std::array<double, 4> &joint) {
    return Vec3(static_cast<float>(joint[0]), static_cast<float>(joint[1]),
                static_cast<float>(joint[2]));
}

// Camera-depth axis of the calibrated room in scene space (horizontal). Sign is
// irrelevant: it only splits a displacement into depth and lateral parts.
Vec3 depthAxis() {
    const auto area = bodyPlayArea();
    if (!area.valid) {
        return Vec3(0.0f, 0.0f, 1.0f);
    }
    const float yaw = area.yaw_degrees * 3.14159265f / 180.0f;
    return Vec3(std::sin(yaw), 0.0f, std::cos(yaw));
}

float blend(double dt, float tau) {
    return tau <= 0.0f ? 1.0f : static_cast<float>(1.0 - std::exp(-dt / tau));
}

Vec3 capLength(const Vec3 &v, float max_length) {
    const float length = v.length();
    return length > max_length && length > 0.0f ? v * (max_length / length) : v;
}

nlohmann::json vecJson(const Vec3 &v) {
    return nlohmann::json::array({v.x, v.y, v.z});
}

bool readNumber(const nlohmann::json &input, const char *key, float lo, float hi, float &out,
                std::string &error) {
    if (!input.contains(key)) {
        return true;
    }
    const auto &value = input[key];
    if (!value.is_number() || !std::isfinite(value.get<double>()) ||
        value.get<double>() < lo || value.get<double>() > hi) {
        error = std::string(key) + " must be a number in " + std::to_string(lo) + ".." +
                std::to_string(hi);
        return false;
    }
    out = value.get<float>();
    return true;
}

} // namespace

const char *bodyBoneName(BodyBone bone) {
    const auto index = static_cast<std::size_t>(bone);
    return index < kBodyBoneCount ? boneSpecs()[index].name : "unknown";
}

bool parseBodyBone(const std::string &name, BodyBone &bone) {
    for (const auto &spec : boneSpecs()) {
        if (name == spec.name) {
            bone = spec.bone;
            return true;
        }
    }
    return false;
}

bool parseBodyBoneMask(const nlohmann::json &value, std::uint32_t &mask, std::string &error) {
    if (!value.is_array() || value.size() > kBodyBoneCount) {
        error = "bones must be an array of bone names";
        return false;
    }
    std::uint32_t result = 0;
    for (const auto &entry : value) {
        BodyBone bone{};
        if (!entry.is_string() || !parseBodyBone(entry.get<std::string>(), bone)) {
            error = "unknown body bone (head, torso, l_upper_arm, l_forearm, r_upper_arm, "
                    "r_forearm, l_thigh, l_shin, r_thigh, r_shin)";
            return false;
        }
        result |= bodyBoneBit(bone);
    }
    mask = result;
    return true;
}

nlohmann::json bodyBoneMaskJson(std::uint32_t mask) {
    auto names = nlohmann::json::array();
    for (const auto &spec : boneSpecs()) {
        if (mask & bodyBoneBit(spec.bone)) {
            names.push_back(spec.name);
        }
    }
    return names;
}

void BodyProxyRig::clear() {
    persons_.clear();
    tracks_.clear();
    seen_packet_ = false;
}

void BodyProxyRig::refresh(const BodyPoseRuntime &poses) {
    if (seen_packet_ && poses.packetCount() == last_packet_) {
        return;
    }
    seen_packet_ = true;
    last_packet_ = poses.packetCount();
    ++refreshes_;
    const auto people = poses.persons();
    for (auto it = persons_.begin(); it != persons_.end();) {
        if (!people.count(it->first)) {
            tracks_.erase(it->first);
            it = persons_.erase(it);
        } else {
            ++it;
        }
    }
    const Vec3 depth = depthAxis();
    const auto &specs = boneSpecs();
    for (const auto &entry : people) {
        const BodyPerson &person = entry.second;
        const auto received = poses.receivedAt(person.id);
        Track &track = tracks_[person.id];
        if (track.valid && received == track.received) {
            continue; // retained pose, not a new observation
        }
        const double dt = track.valid
            ? std::chrono::duration<double>(received - track.received).count()
            : 0.0;
        // A whole-skeleton jump (monocular floor point; measured 0.5-1 m per frame on a
        // phone camera) is a tracking error, not motion: restart at the new place instead of
        // smoothing a fake 10 m/s sweep through the scene, and stay unsteady for a moment.
        const int pelvis = jointIndex("pelvis");
        const bool jumped = track.valid &&
            (toVec3(person.joints.at("pelvis")) - track.joints[pelvis]).length() >
                config_.jump_reset_m;
        const bool restart = !track.valid || dt <= 0.0 || dt > 0.5 || jumped;
        for (std::size_t j = 0; j < kBodyJoints.size(); ++j) {
            const Vec3 raw = toVec3(person.joints.at(kBodyJoints[j]));
            if (restart) {
                track.joints[j] = raw;
                continue;
            }
            const Vec3 delta = raw - track.joints[j];
            const Vec3 along = depth * Vec3::dot(delta, depth);
            track.joints[j] = track.joints[j] +
                (delta - along) * blend(dt, config_.lateral_smoothing_s) +
                along * blend(dt, config_.depth_smoothing_s);
        }
        track.received = received;
        track.valid = true;

        BodyProxyPerson &proxy = persons_[person.id];
        proxy.id = person.id;
        ++proxy.samples;
        if (jumped) {
            ++proxy.jumps;
            ++proxy.epoch;
        }
        proxy.steady_samples = restart ? 0 : proxy.steady_samples + 1;
        proxy.steady = proxy.steady_samples >= kSteadySamples;
        const auto &J = track.joints;
        const auto at = [&](const char *name) { return J[jointIndex(name)]; };
        const float ankle_y = std::min(at("l_ankle").y, at("r_ankle").y);
        // Ankles sit ~0.07 m above the floor and the head joint is the face, not the crown.
        proxy.height = std::clamp(at("head").y - ankle_y + 0.17f, 0.8f, 2.1f);
        const bool person_ok = person.confidence >= config_.min_confidence;
        const float scale = proxy.height * config_.radius_scale;
        const float shoulder_span = (at("l_shoulder") - at("r_shoulder")).length();
        const float hip_span = (at("l_hip") - at("r_hip")).length();
        for (const auto &spec : specs) {
            BodyProxyCapsule &capsule = proxy.bones[static_cast<std::size_t>(spec.bone)];
            const Vec3 old_centre = (capsule.a + capsule.b) * 0.5f;
            const Vec3 old_tip = capsule.b;
            const bool had = capsule.active;
            capsule.a = J[spec.joint_a];
            capsule.b = J[spec.joint_b];
            capsule.radius = spec.radius_per_m * scale;
            if (spec.bone == BodyBone::Torso) {
                capsule.radius = std::clamp(0.4f * std::max(shoulder_span, hip_span),
                                            0.06f * scale, 0.14f * scale);
            }
            if (spec.bone == BodyBone::LeftForearm || spec.bone == BodyBone::RightForearm) {
                const Vec3 along = capsule.b - capsule.a;
                const float length = along.length();
                if (length > 1e-4f) {
                    capsule.b = capsule.b +
                        along * (config_.hand_extension_m * (proxy.height / 1.3f) / length);
                }
            }
            const double conf_a = person.joints.at(kBodyJoints[spec.joint_a])[3];
            const double conf_b = person.joints.at(kBodyJoints[spec.joint_b])[3];
            capsule.active = person_ok && conf_a >= config_.min_confidence &&
                             conf_b >= config_.min_confidence;
            const Vec3 centre = (capsule.a + capsule.b) * 0.5f;
            const bool moving = !restart && had && dt > 1e-4;
            capsule.velocity = moving
                ? capLength((centre - old_centre) * static_cast<float>(1.0 / dt),
                            config_.max_speed_m_s)
                : Vec3(0.0f);
            // Distal end (the hand for a forearm): what a swipe pops with.
            const Vec3 tip_now = moving
                ? capLength((capsule.b - old_tip) * static_cast<float>(1.0 / dt),
                            config_.max_speed_m_s)
                : Vec3(0.0f);
            const float tip_blend = moving ? blend(dt, 0.08f) : 1.0f;
            capsule.tip_velocity = capsule.tip_velocity + (tip_now - capsule.tip_velocity) * tip_blend;
        }
    }
}

bool BodyProxyRig::setConfig(const nlohmann::json &input, std::string &error) {
    if (!input.is_object()) {
        error = "body proxy config must be an object";
        return false;
    }
    static const std::set<std::string> keys = {"min_confidence",   "lateral_smoothing_s",
                                               "jump_reset_m",
                                               "depth_smoothing_s", "max_speed_m_s",
                                               "radius_scale",      "hand_extension_m",
                                               "card_ambient_tint"};
    for (auto it = input.begin(); it != input.end(); ++it) {
        if (!keys.count(it.key())) {
            error = "unknown body proxy field: " + it.key();
            return false;
        }
    }
    BodyProxyConfig next = config_;
    if (!readNumber(input, "min_confidence", 0.0f, 1.0f, next.min_confidence, error) ||
        !readNumber(input, "lateral_smoothing_s", 0.0f, 1.0f, next.lateral_smoothing_s, error) ||
        !readNumber(input, "depth_smoothing_s", 0.0f, 1.0f, next.depth_smoothing_s, error) ||
        !readNumber(input, "max_speed_m_s", 0.5f, 20.0f, next.max_speed_m_s, error) ||
        !readNumber(input, "radius_scale", 0.3f, 3.0f, next.radius_scale, error) ||
        !readNumber(input, "hand_extension_m", 0.0f, 0.3f, next.hand_extension_m, error) ||
        !readNumber(input, "card_ambient_tint", 0.0f, 1.0f, next.card_ambient_tint, error) ||
        !readNumber(input, "jump_reset_m", 0.2f, 5.0f, next.jump_reset_m, error)) {
        return false;
    }
    config_ = next;
    return true;
}

nlohmann::json BodyProxyRig::configJson() const {
    return {{"min_confidence", config_.min_confidence},
            {"lateral_smoothing_s", config_.lateral_smoothing_s},
            {"depth_smoothing_s", config_.depth_smoothing_s},
            {"max_speed_m_s", config_.max_speed_m_s},
            {"radius_scale", config_.radius_scale},
            {"hand_extension_m", config_.hand_extension_m},
            {"card_ambient_tint", config_.card_ambient_tint},
            {"jump_reset_m", config_.jump_reset_m}};
}

nlohmann::json BodyProxyRig::snapshot() const {
    auto people = nlohmann::json::array();
    for (const auto &entry : persons_) {
        const auto &person = entry.second;
        auto bones = nlohmann::json::array();
        for (std::size_t i = 0; i < kBodyBoneCount; ++i) {
            const auto &capsule = person.bones[i];
            bones.push_back({{"bone", bodyBoneName(static_cast<BodyBone>(i))},
                             {"a", vecJson(capsule.a)},
                             {"b", vecJson(capsule.b)},
                             {"radius", capsule.radius},
                             {"velocity", vecJson(capsule.velocity)},
                             {"tip_velocity", vecJson(capsule.tip_velocity)},
                             {"active", capsule.active}});
        }
        people.push_back({{"id", person.id},
                          {"height", person.height},
                          {"samples", person.samples},
                          {"steady", person.steady},
                          {"jumps", person.jumps},
                          {"bones", bones}});
    }
    return {{"config", configJson()}, {"persons", people}, {"refreshes", refreshes_}};
}

BodyProxyRig &bodyProxies() {
    static BodyProxyRig rig;
    return rig;
}

} // namespace Input
