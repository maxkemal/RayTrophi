#include "Core/ViewModelAnimator.h"

#include "Api/RtApiAnimation.h"
#include "AnimationController.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>

namespace AppRuntime {
namespace {

using json = nlohmann::json;

constexpr int kLayer = 0;

SceneData::ImportedModelContext* findContext(SceneData* scene, const std::string& name) {
    if (!scene) {
        return nullptr;
    }
    for (auto& ctx : scene->importedModelContexts) {
        if (ctx.importName == name) {
            return &ctx;
        }
    }
    return nullptr;
}

int priority(ViewModelAnimState s) {
    switch (s) {
    case ViewModelAnimState::Reload: return 4;
    case ViewModelAnimState::Fire: return 3;
    case ViewModelAnimState::Draw: return 2;
    case ViewModelAnimState::AimIn:
    case ViewModelAnimState::AimOut: return 1;
    default: return 0;
    }
}

bool oneShotState(ViewModelAnimState s) {
    return s != ViewModelAnimState::Idle && s != ViewModelAnimState::Walk &&
           s != ViewModelAnimState::AimIdle;
}

} // namespace

bool ViewModelAnimator::authored(ViewModelAnimState s) const {
    return (valid_mask_ & (1u << static_cast<unsigned>(s))) != 0;
}

ViewModelAnimState ViewModelAnimator::baseState(bool aiming) const {
    if (moving_ && authored(ViewModelAnimState::Walk)) {
        return ViewModelAnimState::Walk;
    }
    if (aiming && authored(ViewModelAnimState::AimIdle)) {
        return ViewModelAnimState::AimIdle;
    }
    return ViewModelAnimState::Idle;
}

void ViewModelAnimator::prepare(SceneData& scene, const ViewModelAnimConfig& config,
                                const std::string& object) {
    reset();
    config_ = config;
    scene_ = &scene;
    character_ = config.character.empty() ? object : config.character;
    error_.clear();
    if (!config.any()) {
        return;
    }
    auto* ctx = findContext(scene_, character_);
    if (!ctx) {
        error_ = "view_model.character not found among imported characters: " + character_;
        return;
    }
    if (!ctx->animator) {
        error_ = "character has no animation controller: " + character_;
        return;
    }
    std::string missing;
    for (size_t i = 0; i < config.clips.size(); ++i) {
        const auto& entry = config.clips[i];
        if (entry.clip.empty()) {
            continue;
        }
        if (ctx->animator->getClip(entry.clip)) {
            valid_mask_ |= static_cast<std::uint8_t>(1u << i);
        } else {
            missing += std::string(missing.empty() ? "" : "; ") + viewModelAnimStateNames[i] +
                       "='" + entry.clip + "'";
        }
    }
    if (!missing.empty()) {
        error_ = "clip not found on " + character_ + ": " + missing;
    }
    active_ = valid_mask_ != 0;
    if (!active_) {
        return;
    }
    moving_ = false;
    if (authored(ViewModelAnimState::Draw)) {
        start(ViewModelAnimState::Draw, true);
    } else {
        start(ViewModelAnimState::Idle, false);
    }
}

void ViewModelAnimator::reset() {
    if (auto* ctx = findContext(scene_, character_); ctx && ctx->animator) {
        for (const auto& saved : restore_) {
            if (AnimationClip* clip = ctx->animator->getClip(saved.clip)) {
                clip->loop = saved.loop;
            }
        }
        if (active_) {
            ctx->animator->setSpeed(1.f, kLayer);
        }
    }
    restore_.clear();
    active_ = false;
    one_shot_ = false;
    valid_mask_ = 0;
    clip_.clear();
    age_ = expected_s_ = blend_s_ = 0.f;
    moving_ = false;
    plays_ = 0;
    state_ = ViewModelAnimState::Idle;
}

bool ViewModelAnimator::start(ViewModelAnimState state, bool one_shot) {
    state_ = state;
    one_shot_ = false;
    if (!authored(state)) {
        return false;
    }
    auto* ctx = findContext(scene_, character_);
    if (!ctx || !ctx->animator) {
        error_ = "view-model character vanished: " + character_;
        return false;
    }
    const ViewModelAnimClip& entry = config_.clips[static_cast<size_t>(state)];
    AnimationClip* clip = ctx->animator->getClip(entry.clip);
    if (!clip) {
        error_ = "clip not found on " + character_ + ": " + entry.clip;
        return false;
    }
    const bool known = std::any_of(restore_.begin(), restore_.end(),
                                   [&](const Restore& r) { return r.clip == entry.clip; });
    if (!known) {
        restore_.push_back({entry.clip, clip->loop});
    }
    clip->loop = !one_shot;
    // Restarting the clip that is already current must not crossfade into itself.
    const float blend = ctx->animator->getCurrentClipName(kLayer) == entry.clip ? 0.f
                                                                                 : entry.blend_s;
    const rtapi::Result played = rtapi::playAnimClip(character_, entry.clip, blend, kLayer);
    if (!played.ok) {
        error_ = played.error;
        return false;
    }
    ctx->animator->setSpeed(entry.speed, kLayer);
    // A missing clip is a configuration error found by prepare(): it stays reported until the
    // next prepare (reconfigure / Playtest restart). Only transient play errors clear here.
    if (error_.rfind("clip not found on ", 0) != 0) {
        error_.clear();
    }
    clip_ = entry.clip;
    one_shot_ = one_shot;
    age_ = 0.f;
    blend_s_ = blend;
    expected_s_ = entry.speed > 0.f ? clip->getDurationInSeconds() / entry.speed : 0.f;
    ++plays_;
    return true;
}

bool ViewModelAnimator::trigger(ViewModelAnimState state) {
    if (!active_ || !oneShotState(state) || !authored(state)) {
        return false;
    }
    if (one_shot_ && priority(state_) > priority(state)) {
        return false;
    }
    return start(state, true);
}

void ViewModelAnimator::tick(float dt, float speed_mps, bool grounded, bool aiming) {
    if (!active_) {
        return;
    }
    moving_ = grounded && speed_mps > (moving_ ? 0.2f : 0.5f);
    age_ += dt;
    if (one_shot_) {
        auto* ctx = findContext(scene_, character_);
        if (!ctx || !ctx->animator) {
            return;
        }
        const auto& animator = *ctx->animator;
        bool finished = age_ >= expected_s_ + blend_s_ + 0.25f;   // guard: the animator never ended it
        if (!finished && age_ > blend_s_ + 0.02f && !animator.isBlending(kLayer) &&
            animator.getCurrentClipName(kLayer) == clip_) {
            const AnimationClip* clip = ctx->animator->getClip(clip_);
            finished = clip && animator.getCurrentTime(kLayer) >=
                                   clip->getDurationInSeconds() - 1.0e-3f;
        }
        if (finished) {
            start(baseState(aiming), false);
        }
        return;
    }
    const ViewModelAnimState wanted = baseState(aiming);
    if (wanted != state_) {
        start(wanted, false);
    }
}

json ViewModelAnimator::status() const {
    json out{{"active", active_}, {"character", character_},
             {"state", viewModelAnimStateNames[static_cast<size_t>(state_)]},
             {"clip", clip_}, {"time_s", 0.f}, {"duration_s", 0.f},
             {"one_shot", one_shot_}, {"plays", plays_}, {"error", error_}};
    auto* ctx = findContext(scene_, character_);
    if (active_ && ctx && ctx->animator) {
        const auto& layers = ctx->animator->getLayers();
        if (!layers.empty()) {
            const auto& blend = layers[kLayer].blendState;
            const bool toward_b = blend.isBlending() && blend.clipB;
            const AnimationClip* clip = toward_b ? blend.clipB : blend.clipA;
            out["time_s"] = toward_b ? blend.timeB : blend.timeA;
            out["duration_s"] = clip ? clip->getDurationInSeconds() : 0.f;
            out["clip"] = clip ? clip->name : std::string();
            out["blending"] = toward_b;
        }
    }
    return out;
}

} // namespace AppRuntime
