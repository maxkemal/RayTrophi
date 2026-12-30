#include "SecondaryMotion.h"
#include "Animation/RigBodyMotion.h"
#include "AnimationController.h"
#include <cmath>

namespace PhysicalAnimation::Secondary {
namespace {
struct Link {
    std::string bone;
    float omega, damping, gain, limit;
    Vec3 previous{0.f}, velocity{0.f}, angle{0.f}, speed{0.f};
    int samples = 0;
};
struct State {
    std::weak_ptr<AnimationController> owner;
    uint64_t revision = 0;
    bool enabled = true;
    bool applied = false;
    std::vector<Link> links;
};
// Accessed under the PhysicalAnimation lock. A new animator invalidates old state.
std::unordered_map<std::string, State> states;

State& stateFor(const Model& model) {
    auto& state = states[model.importName];
    if (state.owner.lock() == model.animator && state.revision == model.rigRevision) return state;
    state = {};
    state.owner = model.animator;
    state.revision = model.rigRevision;
    for (const auto& doc : RigAuthoring::characterRigDefinitions()) {
        if (doc["id"] != model.rigTemplateId || !doc.contains("secondary") ||
            !doc["secondary"].is_array()) continue;
        for (const auto& row : doc["secondary"]) {
            if (!row.is_object() || !row.contains("role") || !row["role"].is_string()) continue;
            const auto role = row["role"].get<std::string>();
            if (role.empty()) continue;
            auto field = [&](const char* key, float fallback) {
                return row.contains(key) && row[key].is_number() ? row[key].get<float>() : fallback;
            };
            const float hz = field("hz", 5.f);
            const float damping = field("damping", .7f);
            const float gain = field("gain", .5f);
            const float limit = field("limit", 9.f);
            if (!(hz >= .5f && hz <= 20 && damping > 0 && damping < 1 &&
                  gain >= 0 && gain <= 10 && limit > 0 && limit <= 45)) continue;
            for (const auto& joint : model.rigAnatomy.roles) {
                if (role.back() == '.' ? joint.role.rfind(role, 0) != 0 : joint.role != role) continue;
                state.links.push_back({joint.bone, hz * 6.2831853f, damping, gain,
                                       limit * .01745329252f});
            }
        }
        break;
    }
    return state;
}

// Exact damped response for constant acceleration over the measured interval.
void advance(Link& link, const Vec3& anchor, float dt,bool authored=false) {
    const Vec3 step = anchor - link.previous;
    link.previous = anchor;
    if (!link.samples || (!authored&&dt > .1f) || step.length() > .6f) {
        link.samples = 1;
        if(!authored)link.angle = link.speed = Vec3(0.f);
        link.velocity = Vec3(0.f);
        return;
    }
    const Vec3 velocity = step / dt;
    const Vec3 acceleration = (velocity - link.velocity) / dt;
    link.velocity = velocity;
    if (link.samples == 1) {
        link.samples = 2;
        return;
    }
    const float w = link.omega;
    const float decay = w * link.damping;
    const float freq = std::sqrt(w * w - decay * decay);
    const float c = std::cos(freq * dt);
    const float s = std::sin(freq * dt) / freq;
    const float e = std::exp(-decay * dt);
    const Vec3 target = Vec3::cross(acceleration, Vec3(0.f, 1.f, 0.f)) * (link.gain / (w * w));
    const Vec3 x = link.angle - target;
    link.angle = target + (x * c + (link.speed + x * decay) * s) * e;
    link.speed = (link.speed * c - (link.speed * decay + x * (w * w)) * s) * e;
    const float angle = link.angle.length();
    if (angle > link.limit) {
        link.angle = link.angle * (link.limit / angle);
        link.speed = Vec3(0.f);
    }
}
}

bool evaluate(const Model& model, const Matrix4x4& world, float dt, Pose& corrections,const SecondaryPlaybackClock* clock) {
    if (!model.animator || model.rigTemplateId.empty() || model.rigJointGlobals.empty()) return false;
    auto& state = stateFor(model);
    const bool wasApplied = state.applied;
    state.applied = false;
    if (!state.enabled) return wasApplied;
    const bool running = (clock||!model.animator->isPaused()) && std::isfinite(dt) && dt > 1.e-6f;
    for (auto& link : state.links) {
        const auto joint = model.rigJointGlobals.find(link.bone);
        if (joint == model.rigJointGlobals.end()) continue;
        const Vec3 p = world.transform_point(origin(joint->second));
        if (!finite(p)) continue;
        if(clock&&clock->rebase){link.previous=p;link.velocity=Vec3(0.f);link.samples=1;}
        else if (running) advance(link, p, dt,clock!=nullptr);
        const float angle = link.angle.length();
        if (angle > 1.e-6f) {
            corrections.emplace(link.bone, around(p, link.angle / angle, angle));
            state.applied = true;
        }
    }
    return (running && state.applied) || wasApplied != state.applied;
}

bool configure(const Model& model, const nlohmann::json& params, nlohmann::json& output,
               std::string& error) {
    if (!model.animator || (params.contains("enabled") && !params["enabled"].is_boolean())) {
        error = "invalid_secondary_settings";
        return false;
    }
    auto& state = stateFor(model);
    if (state.links.empty()) {
        error = "secondary_profile_missing";
        return false;
    }
    if (params.contains("enabled")) {
        state.enabled = params["enabled"].get<bool>();
        for (auto& link : state.links) link.samples = 0;
    }
    output = {{"enabled", state.enabled}, {"links", state.links.size()}};
    return true;
}

void release(const std::string& name) {
    states.erase(name);
}

void clear() {
    states.clear();
}
}
