#pragma once

// Animated first-person view-model (G5). Engine-level and game-agnostic: maps the generic
// view-model states (idle, walk, draw, fire, reload, aim_in, aim_out, aim_idle) to clip names of an
// imported character's own AnimationController and plays them. JSON:
// first_person.view_model.{character, animations}. Plan: docs/dev/FIRST_PERSON_CONTROLLER.md §14.

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include "json.hpp"

struct SceneData;

namespace AppRuntime {

enum class ViewModelAnimState : std::uint8_t {
    Idle, Walk, Draw, Fire, Reload, AimIn, AimOut, AimIdle
};
inline constexpr std::array<const char*, 8> viewModelAnimStateNames{
    "idle", "walk", "draw", "fire", "reload", "aim_in", "aim_out", "aim_idle"};

struct ViewModelAnimClip {
    std::string clip;        // exact clip name on the character's animator; empty = not authored
    float speed = 1.f;       // playback speed multiplier (the controller speed is per character)
    float blend_s = 0.1f;    // crossfade into this clip
};

struct ViewModelAnimConfig {
    std::string character;   // imported character (context) that owns the animator; "" = view_model.object
    std::array<ViewModelAnimClip, viewModelAnimStateNames.size()> clips;
    bool any() const {
        for (const auto& c : clips) {
            if (!c.clip.empty()) return true;
        }
        return false;
    }
};

class ViewModelAnimator {
public:
    // Resolves the character, validates the clips and starts draw (one-shot) then idle.
    // Problems are kept in status().error; nothing throws.
    void prepare(SceneData& scene, const ViewModelAnimConfig& config, const std::string& object);
    void reset();   // restores the clip loop flags this animator changed
    // One-shot request (fire / reload / aim_in / aim_out). Returns false when not active
    // or the state is not authored or a higher priority one-shot is running.
    bool trigger(ViewModelAnimState state);
    // speed_mps = horizontal speed; walk applies while grounded and moving (hysteresis inside).
    void tick(float dt, float speed_mps, bool grounded, bool aiming);
    nlohmann::json status() const;
    bool active() const { return active_; }
    bool idlePose() const {
        return active_ && (state_ == ViewModelAnimState::Idle ||
                           state_ == ViewModelAnimState::AimIdle);
    }

private:
    struct Restore { std::string clip; bool loop = true; };
    ViewModelAnimConfig config_;
    SceneData* scene_ = nullptr;
    std::string character_;
    bool active_ = false;
    std::string error_;
    ViewModelAnimState state_ = ViewModelAnimState::Idle;
    std::string clip_;               // last clip this animator started
    bool one_shot_ = false;
    std::uint8_t valid_mask_ = 0;     // bit per state: authored and present on the animator
    float age_ = 0.f;                // s since the current clip was started
    float expected_s_ = 0.f;         // duration / speed of the running one-shot
    float blend_s_ = 0.f;
    bool moving_ = false;
    std::vector<Restore> restore_;
    std::uint64_t plays_ = 0;

    bool start(ViewModelAnimState state, bool one_shot);
    ViewModelAnimState baseState(bool aiming) const;
    bool authored(ViewModelAnimState s) const;
};

} // namespace AppRuntime
