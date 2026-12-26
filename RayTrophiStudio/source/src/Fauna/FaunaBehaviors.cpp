#include "FaunaBehaviors.h"

#include <algorithm>
#include <cmath>

namespace Fauna::Behaviors {
namespace {

constexpr float kTwoPi = 6.28318530718f;

// Quantize to canonical 60 Hz tick so 30 FPS and 120 FPS produce bit-identical results.
double canonicalTime(double clockSeconds) {
    if (!std::isfinite(clockSeconds) || clockSeconds < 0.0) {
        return -1.0;
    }
    return std::floor(clockSeconds / kBehaviorStepS + 1e-9) * kBehaviorStepS;
}

float yawFromXZ(float dx, float dz) {
    return std::atan2(dx, dz);
}

} // namespace

bool sightBlocked(const AnimalInput& input, const Vec3& from, const Vec3& to) {
    for (const auto& box : input.obstacles) {
        float enter = 0.0f;
        float leave = 1.0f;
        auto overlaps = [&](float origin, float end, float low, float high) {
            const float delta = end - origin;
            if (std::abs(delta) < 1e-6f) {
                return origin >= low && origin <= high;
            }
            const float a = (low - origin) / delta;
            const float b = (high - origin) / delta;
            enter = std::max(enter, std::min(a, b));
            leave = std::min(leave, std::max(a, b));
            return enter <= leave;
        };
        if (overlaps(from.x, to.x, box.low.x, box.high.x) &&
            overlaps(from.y, to.y, box.low.y, box.high.y) &&
            overlaps(from.z, to.z, box.low.z, box.high.z)) {
            return true;
        }
    }
    return input.occluded && input.occluded(from, to, input.sight_scene);
}

const AnimalStimulus* perceive(const AnimalInput& input, const Vec3& position,
                               double seconds, AnimalDecision& decision) {
    const AnimalStimulus* best = nullptr;
    for (const auto& cue : input.stimuli) {
        if (cue.kind == Cue::None || seconds + 1e-9 < cue.start_s ||
            seconds + 1e-9 >= cue.start_s + cue.duration_s) {
            continue;
        }
        const float reach = cue.kind == Cue::Sound ? 40.f : cue.kind == Cue::Food ? 15.f : 25.f;
        if (cue.intensity <= 0 || (cue.at - position).length() > reach * cue.intensity) {
            if (!best && !decision.blocked_by_los) {
                decision.reason = DecisionReason::OutOfRange;
                decision.stimulus = cue.kind;
            }
            continue;
        }
        if (cue.kind == Cue::Threat && sightBlocked(input, position, cue.at)) {
            decision.blocked_by_los = true;
            if (!best) {
                decision.reason = DecisionReason::Occluded;
                decision.stimulus = cue.kind;
            }
            continue;
        }
        if (!best || cue.kind > best->kind ||
            (cue.kind == best->kind && cue.intensity > best->intensity)) {
            best = &cue;
        }
    }
    if (best) {
        decision.stimulus = best->kind;
        decision.reason = best->kind == Cue::Threat ? DecisionReason::Seen :
                          best->kind == Cue::Sound ? DecisionReason::Heard : DecisionReason::Food;
    }
    return best;
}

bool evaluateAntTrail(const LiveWorld::EntityKey& key, uint64_t seed, double clockSeconds,
                      std::span<const Vec3> trailWaypoints, const TrunkTarget* trunk,
                      SurfaceSample& out) {
    const double t = canonicalTime(clockSeconds);
    if (t < 0.0 || trailWaypoints.size() < 2) {
        return false;
    }
    const float speed = 0.16f + 0.10f * LiveWorld::random01(seed, key, 1u);
    const float phaseOffset = LiveWorld::random01(seed, key, 2u);

    float totalLen = 0.0f;
    for (size_t i = 0; i + 1 < trailWaypoints.size(); ++i) {
        totalLen += (trailWaypoints[i + 1] - trailWaypoints[i]).length();
    }
    if (!(totalLen > 1e-4f)) {
        return false;
    }

    const float trunkClimbLen = (trunk && trunk->heightM > 0.2f && trunk->radiusM > 0.02f)
                                    ? (trunk->heightM * 0.5f)
                                    : 0.0f;
    const float cycleLen = totalLen + trunkClimbLen;
    const float dist = std::fmod(float(t) * speed + phaseOffset * cycleLen, cycleLen);

    if (dist <= totalLen) {
        float acc = 0.0f;
        for (size_t i = 0; i + 1 < trailWaypoints.size(); ++i) {
            const Vec3 seg = trailWaypoints[i + 1] - trailWaypoints[i];
            const float segLen = seg.length();
            if (acc + segLen >= dist || i + 2 == trailWaypoints.size()) {
                const float u = (segLen > 1e-6f) ? std::clamp((dist - acc) / segLen, 0.0f, 1.0f) : 0.0f;
                out.position = trailWaypoints[i] + seg * u;
                out.up = Vec3(0.0f, 1.0f, 0.0f);
                out.yaw = yawFromXZ(seg.x, seg.z);
                out.speedMps = speed;
                out.active = false;
                return true;
            }
            acc += segLen;
        }
    }

    // Climb vertically up the tree trunk bark.
    const float climbY = dist - totalLen;
    const float angle = LiveWorld::random01(seed, key, 3u) * kTwoPi;
    const float nx = std::cos(angle);
    const float nz = std::sin(angle);
    out.position = Vec3(trunk->base.x + nx * trunk->radiusM,
                        trunk->base.y + climbY,
                        trunk->base.z + nz * trunk->radiusM);
    out.up = Vec3(nx, 0.0f, nz);
    out.yaw = angle;
    out.speedMps = speed * 0.75f;
    out.active = true;
    return true;
}

bool evaluateSpiderAmbush(const LiveWorld::EntityKey& key, uint64_t seed, double clockSeconds,
                          const Vec3& home, float patrolRadiusM, const Vec3* preyPos,
                          SurfaceSample& out) {
    const double t = canonicalTime(clockSeconds);
    if (t < 0.0 || !(patrolRadiusM > 0.05f)) {
        return false;
    }
    const float period = 8.0f + 4.0f * LiveWorld::random01(seed, key, 10u);
    const float phase = std::fmod(float(t) / period + LiveWorld::random01(seed, key, 11u), 1.0f);
    const float ang = phase * kTwoPi;
    const float rad = patrolRadiusM * (0.35f + 0.65f * std::abs(std::sin(ang * 1.5f)));
    Vec3 pos(home.x + std::cos(ang) * rad, home.y, home.z + std::sin(ang) * rad);
    float yaw = yawFromXZ(-std::sin(ang), std::cos(ang));
    float speed = 0.22f;
    bool ambushing = false;

    if (preyPos) {
        const Vec3 toPrey = *preyPos - pos;
        const float d = std::sqrt(toPrey.x * toPrey.x + toPrey.z * toPrey.z);
        if (d < patrolRadiusM * 1.2f && d > 1e-4f) {
            ambushing = true;
            yaw = yawFromXZ(toPrey.x, toPrey.z);
            const float lunge = std::clamp(1.0f - d / (patrolRadiusM * 1.2f), 0.0f, 0.75f);
            pos.x += toPrey.x * lunge * 0.5f;
            pos.z += toPrey.z * lunge * 0.5f;
            speed = 0.42f;
        }
    }
    out = {pos, Vec3(0.0f, 1.0f, 0.0f), yaw, speed, ambushing};
    return true;
}

bool stepClimb(ClimbState& state, std::span<const TrunkTarget> trunks, const Vec3& position,
               float ground, bool threatened, float dt, SurfaceSample& out) {
    if (state.cooldown > 0) {
        state.cooldown = std::max(0.f, state.cooldown - dt);
        return false;
    }
    const TrunkTarget* tree = nullptr;
    float nearest = threatened ? 6.f : 3.f;
    for (const auto& trunk : trunks) {
        if (!(trunk.radiusM > 0.04f && trunk.heightM > 0.5f && trunk.axis.y > 0.9f)) {
            continue;
        }
        if (state.height > 0) {
            if (state.base == trunk.base) {
                tree = &trunk;
                break;
            }
            continue;
        }
        const Vec3 delta = position - trunk.base;
        const float distance = std::hypot(delta.x, delta.z);
        if (distance < nearest && std::abs(trunk.base.y - ground) < 0.25f) {
            nearest = distance;
            tree = &trunk;
        }
    }
    if (!tree) {
        if (state.height <= 0) {
            return false;
        }
        // A felled or hidden tree releases its occupant without a discontinuous drop.
        out = {};
        out.position = position;
        out.position.y = std::max(ground, position.y - 3.2f * dt);
        state.height = out.position.y - ground;
        if (state.height <= 0) {
            state = {};
        }
        return true;
    }

    const float speed = threatened ? 3.2f : 1.15f;
    const float limit = dt * speed;
    if (state.height <= 0) {
        state.base = tree->base;
        state.angle = std::atan2(position.x - tree->base.x, position.z - tree->base.z);
    }
    const Vec3 radial(std::sin(state.angle), 0, std::cos(state.angle));
    const Vec3 foot = tree->base + radial * (tree->radiusM + 0.04f);
    if (state.height <= 0) {
        const Vec3 delta(foot.x - position.x, 0, foot.z - position.z);
        const float distance = delta.length();
        if (distance > 0.001f) {
            out = {};
            out.position = position + delta * std::min(1.f, limit / distance);
            out.yaw = std::atan2(delta.x, delta.z);
            return true;
        }
    }

    const float top = std::min(4.f, tree->heightM);
    state.height = std::clamp(state.height + (state.descending ? -limit : limit), 0.f, top);
    const Vec3 target = foot + tree->axis * state.height;
    const Vec3 delta = target - position;
    const float distance = delta.length();
    out.position = position + delta * std::min(1.f, limit / std::max(distance, 1e-6f));
    out.active = state.height > 0;
    // A small vertical component keeps the renderer's cross(up, heading) well conditioned.
    out.up = out.active ? radial * 0.9987492f + Vec3(0, 0.05f, 0) : Vec3(0, 1, 0);
    out.yaw = state.angle + (state.descending ? 0.f : kTwoPi * 0.5f);
    if (state.height >= top) {
        state.descending = true;
    } else if (!out.active) {
        state = {};
        state.cooldown = 4.f;
    }
    return true;
}

bool evaluateSquirrelClimb(const LiveWorld::EntityKey& key, uint64_t seed, double clockSeconds,
                           const TrunkTarget& trunk, bool threatened, SurfaceSample& out) {
    const double t = canonicalTime(clockSeconds);
    if (t < 0.0 || !(trunk.radiusM > 0.04f) || !(trunk.heightM > 0.5f)) {
        return false;
    }
    const float speed = threatened ? 3.2f : 1.15f;
    const float p0 = LiveWorld::random01(seed, key, 30u);
    const float uRaw = std::fmod(float(t) * speed / trunk.heightM + p0, 2.0f);
    const float u = threatened ? std::clamp(0.45f + 0.55f * (uRaw > 1.0f ? 2.0f - uRaw : uRaw), 0.0f, 1.0f)
                               : (uRaw > 1.0f ? 2.0f - uRaw : uRaw);
    const float angle = u * kTwoPi * 1.5f + p0 * kTwoPi;
    const float nx = std::cos(angle);
    const float nz = std::sin(angle);
    out.position = Vec3(trunk.base.x + nx * (trunk.radiusM + 0.04f),
                        trunk.base.y + u * trunk.heightM,
                        trunk.base.z + nz * (trunk.radiusM + 0.04f));
    out.up = Vec3(nx, 0.0f, nz);
    out.yaw = angle;
    out.speedMps = speed;
    out.active = u > 0.05f;
    return true;
}

} // namespace Fauna::Behaviors
