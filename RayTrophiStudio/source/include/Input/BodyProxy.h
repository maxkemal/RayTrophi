#pragma once

// Body proxy: an invisible capsule body per tracked person, derived from the body pose
// stream (Input::bodyPoses()). Pure data — it knows neither physics nor rendering nor any
// game. Physics worlds mirror it (Physics/Jolt/BodyProxyJoltMirror.h), the renderer can
// use it as analytic shadow occluders, games decide what a contact means.
//
// Positions are scene metres (same space as BodyPoseRuntime). The camera-depth axis of
// the calibrated room is the noisiest one, so it is smoothed harder than the lateral ones.

#include "Input/BodyPoseRuntime.h"
#include "Vec3.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>

namespace Input {

enum class BodyBone : std::uint8_t {
    Head,
    Torso,
    LeftUpperArm,
    LeftForearm,
    RightUpperArm,
    RightForearm,
    LeftThigh,
    LeftShin,
    RightThigh,
    RightShin,
    Count
};
inline constexpr std::size_t kBodyBoneCount = static_cast<std::size_t>(BodyBone::Count);

const char *bodyBoneName(BodyBone bone);
bool parseBodyBone(const std::string &name, BodyBone &bone);
inline std::uint32_t bodyBoneBit(BodyBone bone) {
    return 1u << static_cast<std::uint32_t>(bone);
}
// Bit mask of bones from a JSON array of bone names ("l_forearm", ...). False + error on
// an unknown name or a non-array.
bool parseBodyBoneMask(const nlohmann::json &value, std::uint32_t &mask, std::string &error);
nlohmann::json bodyBoneMaskJson(std::uint32_t mask);

struct BodyProxyCapsule {
    Vec3 a = Vec3(0.0f);        // segment end points; a == b for the head sphere
    Vec3 b = Vec3(0.0f);
    float radius = 0.0f;        // metres
    Vec3 velocity = Vec3(0.0f); // filtered centre velocity (m/s), capped at max_speed_m_s
    Vec3 tip_velocity = Vec3(0.0f); // end point b (hand for a forearm), smoothed ~0.08 s
    bool active = false;        // both joints confident in the latest sample
};

// Fresh samples after a (re)start before a person counts as steady.
inline constexpr std::uint32_t kSteadySamples = 4;

struct BodyProxyPerson {
    int id = 0;
    std::uint64_t samples = 0; // fresh pose samples folded into this proxy
    float height = 0.0f;       // head -> ankle estimate (m), drives the radii
    // Tracking quality. A pelvis jump > jump_reset_m in one sample restarts the proxy at
    // the new place (epoch++); steady = kSteadySamples smooth samples since a restart.
    // Consumers must not turn an unsteady person's motion into gameplay (a pop).
    std::uint64_t epoch = 0;
    std::uint64_t jumps = 0;
    std::uint32_t steady_samples = 0;
    bool steady = false;
    std::array<BodyProxyCapsule, kBodyBoneCount> bones{};
};

struct BodyProxyConfig {
    float min_confidence = 0.5f;      // per joint and per person
    // 2026-12-01 phone camera: a still wrist wandered 30 cm laterally, 58 cm in depth.
    float lateral_smoothing_s = 0.06f;
    float depth_smoothing_s = 0.20f;  // along the room's camera-depth axis
    float jump_reset_m = 0.5f;        // pelvis move in ONE sample that counts as a glitch
    float max_speed_m_s = 4.0f;       // proxy surfaces never move faster (tracking jumps)
    float radius_scale = 1.0f;
    float hand_extension_m = 0.08f;   // forearm reaches past the wrist (pose has no hand tip)
    // Player camera card: share of the scene's ambient hue at the chest (RayFusion probe
    // field) multiplied into the unlit card (Viewport/PlayerDepthCard.h). 0 = untouched.
    float card_ambient_tint = 0.6f;
};

class BodyProxyRig {
  public:
    // Idempotent: folds in new pose samples only when the pose stream advanced, so every
    // consumer (physics, renderer, IPC) may call it without a tick owner.
    void refresh(const BodyPoseRuntime &poses);
    void clear();
    const std::map<int, BodyProxyPerson> &persons() const {
        return persons_;
    }
    const BodyProxyConfig &config() const {
        return config_;
    }
    // Partial update: only the given fields change. Atomic: nothing changes on error.
    bool setConfig(const nlohmann::json &input, std::string &error);
    nlohmann::json configJson() const;
    nlohmann::json snapshot() const;

  private:
    struct Track {
        std::array<Vec3, kBodyJoints.size()> joints{};
        BodyPoseRuntime::Clock::time_point received{};
        bool valid = false;
    };
    BodyProxyConfig config_;
    std::map<int, BodyProxyPerson> persons_;
    std::map<int, Track> tracks_;
    std::uint64_t last_packet_ = 0;
    bool seen_packet_ = false;
    std::uint64_t refreshes_ = 0;
};

BodyProxyRig &bodyProxies();

} // namespace Input
