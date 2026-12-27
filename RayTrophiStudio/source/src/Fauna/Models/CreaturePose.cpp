#include "Fauna/CreatureModel.h"
#include "Fauna/AnimalWorld.h"
#include "Fauna/BirdWorld.h"
#include "Fauna/FishWorld.h"
#include "../Render/CreatureInstances.h"

#include <algorithm>
#include <cmath>

namespace Fauna {
namespace {
constexpr float transition = 0.3f;

Clip requested(const CreatureMotion& m) {
    using Render::CreatureKind;
    switch (m.kind) {
    case CreatureKind::Animal:
        switch (m.animal) {
        case AnimalAct::Sleep:
        case AnimalAct::Rest:
            return m.speedMps > 0.3f ? Clip::Walk : Clip::Rest;
        case AnimalAct::Graze:
        case AnimalAct::Drink:
            return Clip::Graze;
        case AnimalAct::Alert:
            return Clip::Alert;
        case AnimalAct::Trot:
        case AnimalAct::Flee:
            return m.speedMps > 0.01f ? Clip::Run : Clip::Alert;
        case AnimalAct::Walk:
            if (m.speedMps <= 0.01f && m.travelledM == 0) return Clip::Idle;
            return m.speedMps > 2.5f ? Clip::Run : Clip::Walk;
        default:
            return Clip::Count;
        }
    case CreatureKind::Bird:
        if (m.birdAction == BirdAction::Alert) return Clip::Alert;
        if (m.birdAction == BirdAction::Rest) return Clip::Rest;
        if (m.birdAction == BirdAction::Escape) return Clip::Run;
        if (m.birdAction == BirdAction::Touchdown) return Clip::Idle;
        switch (m.bird) {
        case BirdState::Perched:
            return Clip::Idle;
        case BirdState::GroundFeed:
            return m.speedMps > 0.1f ? Clip::Walk : Clip::Graze;
        case BirdState::Glide:
            return Clip::Glide;
        case BirdState::Takeoff:
        case BirdState::Landing:
        case BirdState::FlockFlight:
            return Clip::Fly;
        default:
            return Clip::Count;
        }
    case CreatureKind::Insect:
        return m.insect < Clip::Count ? m.insect : Clip::Count;
    case CreatureKind::Fish:
        if (m.fish == FishState::Rest) return Clip::Rest;
        if (m.fish == FishState::School || m.fish == FishState::Flee) return Clip::Swim;
        break;
    }
    return Clip::Count;
}

float wrap(float phase) {
    return phase - std::floor(phase);
}

float advance(const ClipRange& clip, float phase, const CreatureMotion& motion) {
    if ((motion.kind == Render::CreatureKind::Insect || motion.kind == Render::CreatureKind::Bird) &&
        clip.resolved == Clip::Fly) {
        return wrap(motion.wingCycles);
    }
    const bool gait = clip.resolved == Clip::Walk || clip.resolved == Clip::Run;
    const float stride = motion.strideM > 0 ? motion.strideM : clip.strideM;
    return wrap(phase + (gait ? motion.travelledM / stride : motion.dt / clip.seconds));
}

FramePair pairAt(const ClipRange& clip, float phase) {
    const float frame = phase * clip.frames;
    const auto i = (std::min)(static_cast<uint32_t>(frame), clip.frames - 1);
    const auto j = i + 1 == clip.frames ? 0 : i + 1;
    return {clip.firstFrame + i, clip.firstFrame + j, frame - i};
}

FramePair pairClamp(const ClipRange& clip, float u) {
    const float clamped = std::clamp(u, 0.f, 1.f);
    const float frame = clamped * static_cast<float>(clip.frames - 1);
    const auto i = (std::min)(static_cast<uint32_t>(frame), clip.frames - 1);
    const auto j = (std::min)(i + 1, clip.frames - 1);
    return {clip.firstFrame + i, clip.firstFrame + j, frame - static_cast<float>(i)};
}
} // namespace

bool selectPose(const CreatureModel& model, const CreatureMotion& motion,
                PoseCursor& cursor, PoseSelection& pose) noexcept {
    if (motion.birdPoseDriven && motion.kind == Render::CreatureKind::Bird) {
        const auto& flyClip = model.clips[size_t(Clip::Fly)];
        const auto& glideClip = model.clips[size_t(Clip::Glide)];
        const auto& approachClip = model.clips[size_t(Clip::Alert)];
        const auto& restClip = model.clips[size_t(Clip::Rest)];
        if (flyClip.frames > 0 && glideClip.frames == flyClip.frames &&
            approachClip.frames == flyClip.frames && restClip.frames >= 2 &&
            std::isfinite(motion.wingCycles) && std::isfinite(motion.flapPower) &&
            std::isfinite(motion.wingFold)) {
            const float phase = wrap(motion.wingCycles);
            const float flap = std::clamp(motion.flapPower, 0.f, 1.f);
            const float fold = std::clamp(motion.wingFold, 0.f, 1.f);
            const float legs = std::clamp(motion.legsDown, 0.f, 1.f);
            if (fold <= 0.001f && legs <= 0.001f) {
                pose.from = pairAt(glideClip, phase);
                pose.to = pairAt(flyClip, phase);
                pose.blend = flap;
            } else if (fold <= 0.001f) {
                // Keep the wing beat while the legs come down; dropping it would snap the wings.
                const uint32_t nearest = static_cast<uint32_t>(
                    std::lround(phase * static_cast<float>(flyClip.frames))) % flyClip.frames;
                pose.from = {glideClip.firstFrame + nearest, flyClip.firstFrame + nearest, flap};
                pose.to = pairAt(approachClip, phase);
                pose.blend = legs;
            } else if (fold < 0.25f) {
                const uint32_t nearest = static_cast<uint32_t>(
                    std::lround(phase * static_cast<float>(flyClip.frames))) % flyClip.frames;
                const auto baseClipFirst = legs > 0.5f
                    ? approachClip.firstFrame : glideClip.firstFrame;
                pose.from = {baseClipFirst + nearest, flyClip.firstFrame + nearest, flap};
                pose.to = pairClamp(restClip, fold);
                pose.blend = fold / 0.25f;
            } else {
                const FramePair restPair = pairClamp(restClip, fold);
                pose.from = restPair;
                pose.to = restPair;
                pose.blend = 0.f;
            }
            cursor.from = Clip::Fly;
            cursor.to = Clip::Fly;
            cursor.phase = phase;
            cursor.elapsed = transition;
            return true;
        }
    }
    const Clip want = requested(motion);
    if (want == Clip::Count || !std::isfinite(motion.speedMps) ||
        !std::isfinite(motion.travelledM) || motion.travelledM < 0 ||
        !std::isfinite(motion.dt) || motion.dt < 0) {
        return false;
    }
    const auto& target = model.clips[size_t(want)];
    if (!target.frames || target.resolved >= Clip::Count) return false;
    const Clip next = target.resolved;
    auto c = cursor;
    if (c.to == Clip::Count) {
        if (!std::isfinite(motion.initialPhase)) return false;
        c.to = c.from = next;
        c.phase = wrap(motion.initialPhase);
        c.elapsed = transition;
    } else if (next != c.to && c.elapsed >= transition) {
        c.from = c.to;
        c.fromPhase = c.phase;
        c.to = next;
        c.elapsed = 0;
    } else if (next != c.to && next == c.from) {
        // Reversing an unfinished fade preserves both weights and both clocks.
        std::swap(c.from, c.to);
        std::swap(c.fromPhase, c.phase);
        c.elapsed = transition - c.elapsed;
    }
    // A third request waits for the current blend, so an intermediate pose never pops.
    const auto& to = model.clips[size_t(c.to)];
    const auto& from = model.clips[size_t(c.from)];
    c.phase = advance(to, c.phase, motion);
    c.elapsed = (std::min)(transition, c.elapsed + motion.dt);
    c.fromPhase = c.elapsed < transition ? advance(from, c.fromPhase, motion) : c.phase;
    if (!std::isfinite(c.phase) || !std::isfinite(c.fromPhase)) return false;
    pose.to = pairAt(to, c.phase);
    pose.from = c.elapsed < transition ? pairAt(from, c.fromPhase) : pose.to;
    const float t = c.elapsed / transition;
    pose.blend = t * t * (3.f - 2.f * t);
    cursor = c;
    return true;
}
} // namespace Fauna
