#include "Animation/PhysicalAnimation.h"
#include "PhysicalPose.h"
#include "SecondaryMotion.h"
#include "SecondaryPlaybackClock.h"
#include "FleshSwing.h"
#include "CinematicAnatomyRuntime.h"
#include "FaceMotionInternal.h"
#include "Animation/RigPoseView.h"
#include "AnimationController.h"
#include "Game/GameEvents.h"
#include "Input/ExternalBodyRig.h"
#include "scene_data.h"
#include "TriangleMesh.h"
#include "Transform.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <initializer_list>
#include <mutex>
#include <limits>
#include <string_view>
#include <unordered_set>

namespace PhysicalAnimation {
namespace {
using Json = nlohmann::json;
using Model = SceneData::ImportedModelContext;
constexpr size_t maxContacts = 16;
#ifdef __ANDROID__
constexpr int maxFalls = 1;
#else
constexpr int maxFalls = 2;
#endif
constexpr float radians = .01745329252f;
std::mutex guard;
std::unordered_map<std::string, Actor> actors;
struct AuthoringClockEntry {std::weak_ptr<AnimationController> owner;std::string clip;AuthoredFrameClock clock;bool editing=false;};
std::unordered_map<std::string,AuthoringClockEntry> authoredClocks;


bool number(const Json& j, float& out, float low, float high) {
    if (!j.is_number()) {
        return false;
    }
    const double v = j.get<double>();
    if (!std::isfinite(v) || v < low || v > high) {
        return false;
    }
    out = static_cast<float>(v);
    return true;
}

bool vector3(const Json& j, Vec3& out) {
    return j.is_array() && j.size() == 3 &&
           number(j[0], out.x, -1e6f, 1e6f) && number(j[1], out.y, -1e6f, 1e6f) &&
           number(j[2], out.z, -1e6f, 1e6f);
}

bool fields(const Json& j, std::initializer_list<std::string_view> allowed) {
    if (!j.is_object()) {
        return false;
    }
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (std::find(allowed.begin(), allowed.end(), it.key()) == allowed.end()) {
            return false;
        }
    }
    return true;
}

bool name(const Json& j, const char* key, std::string& out) {
    if (!j.contains(key) || !j.at(key).is_string()) {
        return false;
    }
    out = j.at(key).get<std::string>();
    return !out.empty();
}

bool option(const Json& j, const char* key, float& out, float low, float high) {
    return !j.contains(key) || number(j.at(key), out, low, high);
}

const Model::SkeletonNode* node(const Model& model, const std::string& bone) {
    for (const auto& entry : model.skeletonNodes) {
        if (entry.name == bone && entry.boneIndex >= 0 && entry.weightedBone) {
            return &entry;
        }
    }
    return nullptr;
}

bool profile(const Json& j, const Model& model, Profile& p) {
    if (!fields(j, {"character", "target", "max_deg", "frequency_hz", "propagation",
                    "event_strength", "legs", "arms", "sole_m", "links", "ground_y", "fall_speed"}) ||
        (j.contains("target") && !name(j, "target", p.target)) ||
        !option(j, "max_deg", p.limit, 1.f, 60.f) ||
        !option(j, "frequency_hz", p.frequency, .5f, 15.f) ||
        !option(j, "propagation", p.propagation, 0.f, .8f) ||
        !option(j, "event_strength", p.eventStrength, 0.f, 1.f) ||
        !option(j, "sole_m", p.sole, 0.f, .5f) ||
        !option(j, "ground_y", p.ground, -1e5f, 1e5f) ||
        !option(j, "fall_speed", p.fallSpeed, .5f, 20.f)) {
        return false;
    }
    if (j.contains("legs")) {
        const auto& legs = j.at("legs");
        if (!legs.is_array() || legs.size() != 2) {
            return false;
        }
        std::unordered_set<std::string> used;
        for (const auto& entry : legs) {
            Leg leg;
            if (!fields(entry, {"hip", "knee", "foot"}) ||
                !name(entry, "hip", leg.hip) || !name(entry, "knee", leg.knee) ||
                !name(entry, "foot", leg.foot) || !node(model, leg.hip) ||
                !node(model, leg.knee) || !node(model, leg.foot) ||
                node(model, leg.foot)->parentName != leg.knee ||
                node(model, leg.knee)->parentName != leg.hip ||
                !used.insert(leg.hip).second || !used.insert(leg.knee).second ||
                !used.insert(leg.foot).second) {
                return false;
            }
            p.legs.push_back(leg);
        }
    }
    if (j.contains("links")) {
        const auto& links = j.at("links");
        if (!links.is_array() || links.size() < 2 || links.size() > 32 ||
            !j.contains("ground_y")) {
            return false;
        }
        std::unordered_set<std::string> used;
        for (const auto& entry : links) {
            Link link;
            if (!fields(entry, {"bone", "axis", "mass", "radius", "limit_deg"}) ||
                !name(entry, "bone", link.bone) || !node(model, link.bone) ||
                !option(entry, "mass", link.mass, .05f, 100.f) ||
                !option(entry, "radius", link.radius, .01f, .5f) ||
                !option(entry, "limit_deg", link.limit, 1.f, 150.f)) {
                return false;
            }
            if (p.links.empty() && entry.contains("axis")) {
                return false;
            }
            if (!p.links.empty()) {
                link.parent = node(model, link.bone)->parentName;
                if (!used.count(link.parent) || !entry.contains("axis") ||
                    !vector3(entry.at("axis"), link.axis) || link.axis.length() < 1e-5f) {
                    return false;
                }
                link.axis = link.axis.normalize();
            }
            if (!used.insert(link.bone).second) {
                return false;
            }
            p.links.push_back(link);
        }
    }
    if (j.contains("arms")) {
        const auto& arms = j.at("arms");
        if (!arms.is_array() || arms.empty() || arms.size() > 2) {
            return false;
        }
        std::unordered_set<std::string> available;
        for (const auto& link : p.links) {
            if (!link.parent.empty()) {
                available.insert(link.bone);
            }
        }
        for (const auto& leg : p.legs) {
            available.erase(leg.hip);
            available.erase(leg.knee);
            available.erase(leg.foot);
        }
        for (const auto& entry : arms) {
            Arm arm;
            if (!fields(entry, {"shoulder", "elbow", "hand"}) ||
                !name(entry, "shoulder", arm.shoulder) ||
                !name(entry, "elbow", arm.elbow) || !name(entry, "hand", arm.hand) ||
                !available.erase(arm.shoulder) || !available.erase(arm.elbow) ||
                !available.erase(arm.hand) || node(model, arm.elbow)->parentName != arm.shoulder ||
                node(model, arm.hand)->parentName != arm.elbow) {
                return false;
            }
            p.arms.push_back(arm);
        }
    }
    return true;
}

bool impact(const Json& j, const Model& model, Contact& c) {
    if (!fields(j, {"character", "bone", "point", "direction", "strength", "fall"}) ||
        !j.contains("direction") || !vector3(j.at("direction"), c.direction) ||
        c.direction.length() < 1e-5f || !j.contains("strength") ||
        !number(j.at("strength"), c.strength, 0.f, 1.f) || c.strength <= 0.f ||
        j.contains("bone") == j.contains("point") ||
        (j.contains("fall") && !j.at("fall").is_boolean())) {
        return false;
    }
    c.direction = c.direction.normalize();
    c.fall = j.value("fall", false);
    if (j.contains("bone")) {
        return name(j, "bone", c.bone) && node(model, c.bone);
    }
    return vector3(j.at("point"), c.point);
}

bool matches(const Model& model, const Actor& actor) {
    return model.animator && actor.owner.lock() == model.animator &&
           actor.revision == model.rigRevision;
}

Matrix4x4 placement(const SceneData& scene, const Model& model, const Actor& actor);

Json status(const SceneData& scene, const Model& model, const Actor* actor) {
    const bool active = actor && actor->enabled;
    std::string state = "balanced";
    if (active) {
        if (!actor->phase.empty()) {
            state = actor->phase;
        } else if (actor->stumble > 0.f) {
            state = "stumbling";
        } else if (!actor->springs.empty() || !actor->pending.empty()) {
            state = "reacting";
        }
    }
    Json result = {{"character", model.importName}, {"configured", active}, {"state", state},
            {"peak_deg", active ? actor->peak : 0.f},
            {"recovery", active ? actor->recovery : 0.f},
            {"last_bone", active ? actor->lastBone : ""},
            {"last_region", active ? actor->lastRegion : ""},
            {"diagnostic", active ? actor->diagnostic : ""},
            {"balance_margin_m", active ? actor->balanceMargin : 0.f},
            {"pending", active ? actor->pending.size() : 0},
            {"bracing", active && actor->bracing},
            {"defeated", active && actor->defeated},
            {"supports", active ? std::count_if(actor->profile.legs.begin(),
                actor->profile.legs.end(), [](const Leg& leg) { return leg.supported; }) : 0}};
    if (active && !actor->lastBone.empty()) {
        const auto it = model.rigJointGlobals.find(actor->lastBone);
        if (it != model.rigJointGlobals.end()) {
            const Vec3 point = origin(placement(scene, model, *actor) * it->second);
            result["joint_position"] = {point.x, point.y, point.z};
        }
    }
    return result;
}

// Mesh placement stays outside the skin palette. The per-model inverse converts
// raw animation globals to mesh local space before the actor transform.
Matrix4x4 placement(const SceneData& scene, const Model& model, const Actor& actor) {
    Matrix4x4 world = model.authoringOwned ? model.rigSceneTransform : Matrix4x4::identity();
    if (const auto target = actor.targetMesh.lock(); target && target->transform) {
        world = target->transform->getFinal();
    } else {
        for (const auto& member : model.members) {
            auto mesh = std::dynamic_pointer_cast<TriangleMesh>(member);
            if (mesh && mesh->transform && mesh->hasSkinWeights()) {
                world = mesh->transform->getFinal();
                break;
            }
        }
    }
    const auto& bones = scene.boneData;
    const auto found = bones.perModelInverses.find(model.importName);
    return world * (found == bones.perModelInverses.end()
                        ? bones.globalInverseTransform : found->second);
}

std::string closest(const Model& model, const Pose& pose, const Vec3& point) {
    float best = 1e30f;
    std::string result;
    for (const auto& joint : model.skeletonNodes) {
        const auto it = pose.find(joint.name);
        if (it == pose.end() || !joint.weightedBone) {
            continue;
        }
        const Vec3 start = origin(it->second);
        float distance = (point - start).length_squared();
        for (int child : joint.children) {
            const auto end = pose.find(model.skeletonNodes[child].name);
            if (end == pose.end()) {
                continue;
            }
            const Vec3 edge = origin(end->second) - start;
            if (edge.length_squared() > 1e-9f) {
                const float u = std::clamp(Vec3::dot(point - start, edge) /
                                           edge.length_squared(), 0.f, 1.f);
                distance = (std::min)(distance, (point - start - edge * u).length_squared());
            }
        }
        if (distance < best || (distance == best && joint.name < result)) {
            best = distance;
            result = joint.name;
        }
    }
    return result;
}

// General anatomical region classification and hit-reaction gain from standard bone names.
std::string boneRegionName(const std::string& bone_name) {
    std::string lower;
    lower.reserve(bone_name.size());
    for (unsigned char c : bone_name) {
        lower.push_back(static_cast<char>(std::tolower(c)));
    }
    if (lower.find("head") != std::string::npos || lower.find("neck") != std::string::npos) {
        return "head";
    }
    if (lower.find("shoulder") != std::string::npos || lower.find("arm") != std::string::npos ||
        lower.find("hand") != std::string::npos || lower.find("clavicle") != std::string::npos) {
        return "arm";
    }
    if (lower.find("thigh") != std::string::npos || lower.find("leg") != std::string::npos ||
        lower.find("calf") != std::string::npos || lower.find("shin") != std::string::npos ||
        lower.find("foot") != std::string::npos || lower.find("toe") != std::string::npos) {
        return "leg";
    }
    return "torso";
}

float boneRegionGain(const std::string& bone_name) {
    const std::string region = boneRegionName(bone_name);
    if (region == "head") {
        return 1.45f;
    }
    if (region == "arm") {
        return 1.25f;
    }
    if (region == "leg") {
        return 1.15f;
    }
    return 1.10f;
}

void excite(const Model& model, Actor& actor, const Pose& pose, const Contact& hit) {
    std::string bone = hit.bone.empty() ? closest(model, pose, hit.point) : hit.bone;
    if (!pose.count(bone)) {
        actor.diagnostic = "bone_not_evaluated";
        return;
    }
    actor.lastBone = bone;
    actor.lastRegion = boneRegionName(bone);
    actor.recovery = (std::min)(1.f, actor.recovery + hit.strength * 0.75f);
    const Vec3 pivot = origin(pose.at(bone));
    const Vec3 point = hit.bone.empty() ? hit.point : pivot;
    const auto& p = actor.profile;
    float kick = hit.strength * boneRegionGain(bone) * p.limit * 2.71828183f * 6.283185307f * p.frequency;
    for (int depth = 0; depth < 4 && kick > 0.f; ++depth) {
        const auto* joint = node(model, bone);
        if (!joint || !pose.count(bone)) {
            break;
        }
        const Vec3 center = origin(pose.at(bone));
        Vec3 arm = point - center;
        if (arm.length_squared() < 0.0064f && pose.count(joint->parentName)) {
            const Vec3 seg = center - origin(pose.at(joint->parentName));
            if (seg.length_squared() > 1e-8f) {
                arm = seg.normalize() * 0.08f;
            }
        }
        Vec3 axis = Vec3::cross(arm, hit.direction);
        if (axis.length_squared() < 1e-8f) {
            const Vec3 ref = std::abs(hit.direction.y) < .95f
                ? Vec3(0.f, 1.f, 0.f) : Vec3(1.f, 0.f, 0.f);
            axis = Vec3::cross(ref, hit.direction);
        }
        actor.springs[bone].speed += axis.normalize() * kick;
        bone = joint->parentName;
        kick *= p.propagation;
    }
}

void publish(Model& model, const BoneData& bones, const Matrix4x4& world,
             const Pose& corrections, std::vector<Matrix4x4>& palette) {
    const Matrix4x4 inverse = world.inverse();
    const auto found = bones.perModelInverses.find(model.importName);
    const Matrix4x4& local = found == bones.perModelInverses.end()
        ? bones.globalInverseTransform : found->second;
    auto visit = [&](auto&& self, int index, Matrix4x4 inherited, bool changed) -> void {
        const auto& joint = model.skeletonNodes[index];
        const auto delta = corrections.find(joint.name);
        if (delta != corrections.end()) {
            inherited = inherited * delta->second;
            changed = true;
        }
        auto raw = model.rigJointGlobals.find(joint.name);
        if (changed && raw != model.rigJointGlobals.end()) {
            raw->second = inverse * inherited * world * raw->second;
            // Only overwrite slots in the evaluated subtree. An unrelated
            // missing Ozz track must not invalidate the whole publication.
            if (joint.boneIndex >= 0 && static_cast<size_t>(joint.boneIndex) < palette.size()) {
                const auto bind = bones.boneOffsetMatrices.find(joint.name);
                if (bind != bones.boneOffsetMatrices.end()) {
                    palette[joint.boneIndex] = local * raw->second * bind->second;
                } else if (!joint.weightedBone) {
                    palette[joint.boneIndex] = local * raw->second;
                }
            }
        }
        for (int child : joint.children) {
            self(self, child, inherited, changed);
        }
    };
    for (int root : model.skeletonRootNodes) {
        visit(visit, root, Matrix4x4::identity(), false);
    }
}
} // namespace

bool command(SceneData& scene, const std::string& op, const Json& params, Json& output,
             std::string& error) {
    std::lock_guard<std::mutex> lock(guard);
    error.clear();
    auto fail = [&](const char* why) {
        error = why;
        return false;
    };
    std::string character;
    if (!params.is_object() || !name(params, "character", character)) {
        return fail("physical_character_required");
    }
    for (auto& model : scene.importedModelContexts) {
        if (model.importName != character) {
            continue;
        }
        if (op == "secondary") {
            // Optional independent skin sway; original rigid-link secondary controls unchanged.
            if (params.contains("swing"))
                return FleshSwing::configure(scene, model, params["swing"], output, error);
            return Secondary::configure(model, params, output, error);
        }
        auto it = actors.find(character);
        Actor* actor = it != actors.end() && matches(model, it->second) ? &it->second : nullptr;
        if (op == "configure") {
            if (!model.animator || model.skeletonNodes.empty() || !model.weightedBoneCount) {
                return fail("physical_requires_skinned_character");
            }
            if (Input::externalBodyRigOwns(scene, character) ||
                RigAuthoring::isRestPoseView(scene, character) ||
                (scene.rigView.pose.active && scene.rigView.pose.character == character)) {
                return fail("physical_pose_owned");
            }
            Actor next;
            next.owner = model.animator;
            next.revision = model.rigRevision;
            next.profile.target = character;
            if (!profile(params, model, next.profile)) {
                return fail("invalid_physical_profile");
            }
            // Renamed flat meshes may no longer carry the import prefix after RTP reload.
            for (const auto& item : scene.world.objects) {
                auto mesh = std::dynamic_pointer_cast<TriangleMesh>(item);
                if (mesh && mesh->nodeName == next.profile.target && mesh->hasSkinWeights()) {
                    next.targetMesh = mesh;
                    break;
                }
            }
            next.applied = actor && actor->applied;
            next.defeated = actor && actor->defeated;
            actor = &(actors[character] = std::move(next));
        } else if (op == "impact") {
            if (!actor || !actor->enabled) {
                return fail("physical_not_configured");
            }
            Contact hit;
            if (!impact(params, model, hit)) {
                return fail("invalid_physical_impact");
            }
            if (hit.fall && actor->profile.links.empty()) {
                return fail("physical_links_required");
            }
            if (actor->pending.size() >= maxContacts || actor->fall || actor->defeated) {
                return fail("physical_busy");
            }
            actor->pending.push_back(hit);
        } else if (op == "status" || op == "reset") {
            if (!fields(params, {"character"})) {
                return fail("invalid_physical_parameters");
            }
            if (op == "reset" && actor) {
                actor->enabled = false;
                actor->fall.reset();
            }
        } else {
            return fail("unknown_physical_operation");
        }
        output = status(scene, model, actor);
        return true;
    }
    return fail("unknown_character");
}

void observe(const Game::Event& event) {
    const bool is_hit = (event.type == "character.hit" || event.type == "npc.hit" ||
                         event.type == "entity.damaged");
    const bool is_phys = (event.type == "physics.impact");
    if (!is_hit && !is_phys) {
        return;
    }
    std::lock_guard<std::mutex> lock(guard);
    for (auto& entry : actors) {
        auto& actor = entry.second;
        const auto& p = actor.profile;
        const bool primary = event.target == p.target;
        if (!actor.enabled || actor.owner.expired() || actor.fall || actor.defeated ||
            actor.pending.size() >= maxContacts || p.eventStrength <= 0.f ||
            (!primary && (!is_phys || event.other != p.target))) {
            continue;
        }
        Contact hit;
        hit.point = Vec3(event.position[0], event.position[1], event.position[2]);
        hit.direction = Vec3(event.normal[0], event.normal[1], event.normal[2]);
        if (!finite(hit.point)) {
            continue;
        }
        if (!finite(hit.direction) || hit.direction.length() < 1e-5f) {
            if (event.type == "character.hit" || is_phys) {
                continue;
            }
            // npc.hit / entity.damaged may carry a zero normal; fall back to backward impulse.
            hit.direction = Vec3(0.f, 0.f, -1.f);
        } else {
            hit.direction = hit.direction.normalize() * (primary ? -1.f : 1.f);
        }
        hit.strength = p.eventStrength;
        if (is_phys) {
            if (!std::isfinite(event.value) || event.value <= 0.f) {
                continue;
            }
            hit.strength *= (std::min)(event.value / 10.f, 1.f);
        } else if (event.type == "entity.damaged" && std::isfinite(event.value) && event.value > 0.f) {
            hit.strength *= std::clamp(event.value / 15.f, 0.45f, 1.6f);
        }
        actor.pending.push_back(hit);
    }
}

std::string classifyHitRegion(const SceneData& scene,
                              const std::string& target_entity,
                              const Vec3& world_point,
                              std::string* out_bone) {
    if (target_entity.empty() || !finite(world_point)) {
        return {};
    }
    std::lock_guard<std::mutex> lock(guard);
    // 1. Check registered PhysicalAnimation actors matching this target entity.
    for (const auto& [char_name, actor] : actors) {
        if (actor.profile.target != target_entity) {
            continue;
        }
        for (const auto& model : scene.importedModelContexts) {
            if (model.importName != char_name || model.rigJointGlobals.empty()) {
                continue;
            }
            const Matrix4x4 world = placement(scene, model, actor);
            Pose pose;
            for (const auto& item : model.rigJointGlobals) {
                pose.emplace(item.first, world * item.second);
            }
            const std::string bone = closest(model, pose, world_point);
            if (!bone.empty()) {
                if (out_bone) {
                    *out_bone = bone;
                }
                return boneRegionName(bone);
            }
        }
    }
    // 2. Fallback: find any skinned ImportedModelContext whose member mesh matches target_entity.
    for (const auto& model : scene.importedModelContexts) {
        if (model.rigJointGlobals.empty()) {
            continue;
        }
        Matrix4x4 world = Matrix4x4::identity();
        bool matched = false;
        for (const auto& member : model.members) {
            if (auto mesh = std::dynamic_pointer_cast<TriangleMesh>(member)) {
                if (mesh->nodeName == target_entity) {
                    if (mesh->transform) {
                        world = mesh->transform->getFinal();
                    }
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) {
            continue;
        }
        Pose pose;
        for (const auto& item : model.rigJointGlobals) {
            pose.emplace(item.first, world * item.second);
        }
        const std::string bone = closest(model, pose, world_point);
        if (!bone.empty()) {
            if (out_bone) {
                *out_bone = bone;
            }
            return boneRegionName(bone);
        }
    }
    return {};
}

void setDefeated(const std::string& character, bool defeated) {
    std::lock_guard<std::mutex> lock(guard);
    const auto it = actors.find(character);
    if (it == actors.end() || it->second.defeated == defeated) {
        return;
    }
    auto& actor = it->second;
    // Keep the binding for respawn, but discard all simulation history.
    Actor next;
    next.owner = actor.owner;
    next.targetMesh = actor.targetMesh;
    next.revision = actor.revision;
    next.enabled = actor.enabled;
    next.applied = actor.applied;
    next.defeated = defeated;
    next.profile = std::move(actor.profile);
    for (auto& leg : next.profile.legs) {
        leg.tracked = false;
        leg.supported = false;
        leg.lift = 0.f;
    }
    actor = std::move(next);
}

float graphTime(const std::string& character, float timelineSeconds, float dt) {
    std::lock_guard<std::mutex> lock(guard);
    const auto it = actors.find(character);
    if (it == actors.end() || !it->second.enabled || timelineSeconds < 0.f) {
        return timelineSeconds;
    }
    auto& actor = it->second;
    const float elapsed = timelineSeconds - actor.lastTimeline;
    if (actor.lastTimeline < 0.f || elapsed < 0.f || std::abs(elapsed - dt) > .001f) {
        // Explicit timeline seeks are absolute, not delayed by a previous fall.
        actor.heldSeconds = 0.f;
    } else if (actor.fall) {
        actor.heldSeconds += elapsed;
    }
    actor.lastTimeline = timelineSeconds;
    return (std::max)(0.f, timelineSeconds - actor.heldSeconds);
}

bool holdsMovement(const std::string& character) {
    std::lock_guard<std::mutex> lock(guard);
    const auto found = actors.find(character);
    return found != actors.end() && found->second.enabled && found->second.fall &&
           !found->second.owner.expired();
}

void blocked(const std::string& character, float dx, float dz, float dt) {
    if (character.empty() || dt <= 1e-5f) {
        return;
    }
    std::lock_guard<std::mutex> lock(guard);
    const auto found = actors.find(character);
    if (found == actors.end() || !found->second.enabled) {
        return;
    }
    Actor& actor = found->second;
    if (actor.sinceBlocked > .2f && actor.cooldown <= 0.f) {
        actor.obstruction = Vec3(dx, 0.f, dz) / dt;
    }
    actor.sinceBlocked = 0.f;
}

void clear() {
    std::lock_guard<std::mutex> lock(guard);
    actors.clear();
    authoredClocks.clear();
    Secondary::clear();
    FleshSwing::clear();
    CinematicAnatomy::clear();
    Face::clear();
}

void release(const std::string& character) {
    std::lock_guard<std::mutex> lock(guard);
    actors.erase(character);
    authoredClocks.erase(character);
    Secondary::release(character);
    FleshSwing::release(character);
}

bool faceActive(const std::string& character) { return Face::active(character); }
bool anyFaceActive() { return Face::anyActive(); }
bool faceNeedsEvaluation(int frame) { return Face::needsEvaluation(frame); }

bool facePoseChanged(const SceneData& scene, size_t index, const std::vector<Matrix4x4>& palette,bool includeSecondary) {
    const bool face = Face::poseChanged(scene.importedModelContexts[index], palette,
                                       scene.timeline.current_frame);
    if(!includeSecondary)return face; // Rest does not evaluate the secondary shape layers.
    std::lock_guard<std::mutex> lock(guard);
    return face || FleshSwing::changed(scene.importedModelContexts[index].importName) ||
           CinematicAnatomy::Runtime::changed(scene.importedModelContexts[index]);
}

namespace {
// A character with no evaluated clip has no joint globals; the face then sits on bind.
void ensureBindGlobals(Model& model) {
    if (!model.rigJointGlobals.empty()) return;
    for (const auto& node : model.skeletonNodes)
        model.rigJointGlobals.emplace(node.name, node.globalBindTransform);
}
} // namespace

void applyFace(SceneData& scene, size_t index, float dt, std::vector<Matrix4x4>& palette) {
    std::lock_guard<std::mutex> lock(guard);
    auto& model = scene.importedModelContexts[index];
    if (model.rigTemplateId.empty() || !Face::active(model.importName)) return;
    ensureBindGlobals(model);
    static const Actor defaultPlacement;
    const Matrix4x4 world = placement(scene, model, defaultPlacement);
    const float determinant = world.determinant();
    if (!std::isfinite(determinant) || std::abs(determinant) < 1e-12f) return;
    Pose corrections;
    Face::evaluate(model, world, dt, corrections);
    if (!corrections.empty()) publish(model, scene.boneData, world, corrections, palette);
}

bool applySecondary(SceneData& scene, size_t index, float dt, std::vector<Matrix4x4>& palette) {
    std::lock_guard<std::mutex> lock(guard);
    auto& model = scene.importedModelContexts[index];
    if (model.rigTemplateId.empty()) return false;
    if (Face::active(model.importName) || CinematicAnatomy::Runtime::active(model)) ensureBindGlobals(model);
    if (model.rigJointGlobals.empty()) return false;
    static const Actor defaultPlacement;
    const Matrix4x4 world = placement(scene, model, defaultPlacement);
    const float determinant = world.determinant();
    if (!std::isfinite(determinant) || std::abs(determinant) < 1e-12f) return false;
    Pose corrections;
    const bool faceChanged = Face::evaluate(model, world, dt, corrections);
    const bool changed = Secondary::evaluate(model, world, dt, corrections) || faceChanged;
    if (!corrections.empty()) publish(model, scene.boneData, world, corrections, palette);
    const bool fleshChanged = FleshSwing::evaluate(model, world, dt, palette);
    const bool cinematicChanged = CinematicAnatomy::Runtime::evaluate(model, world, dt, palette);
    return changed || fleshChanged || cinematicChanged;
}

void suspendAuthoringSecondary(const std::string& character) {
    std::lock_guard<std::mutex> lock(guard);
    // History anchor only: never release the configured swing/face/rigid states.
    authoredClocks.erase(character);
}

bool applyAuthoringSecondary(SceneData& scene,size_t index,std::vector<Matrix4x4>& palette,
                            const std::string& clip,float fps,double durationSeconds,
                            bool timelinePlaying,bool editing) {
    std::lock_guard<std::mutex> lock(guard);
    auto& model=scene.importedModelContexts[index];
    if(model.rigTemplateId.empty()||model.rigJointGlobals.empty())return false;
    auto& entry=authoredClocks[model.importName];
    const bool newOwner=entry.owner.lock()!=model.animator;
    if(newOwner){entry={};entry.owner=model.animator;}
    const bool changedClip=newOwner||entry.clip!=clip||entry.editing!=editing;
    entry.clip=clip;entry.editing=editing;
    const bool valid=std::isfinite(fps)&&fps>0.f&&std::isfinite(durationSeconds)&&durationSeconds>0.;
    const int end=valid?static_cast<int>(std::min(std::floor(durationSeconds*fps),double(std::numeric_limits<int>::max()))):0;
    const int frame=valid?std::clamp(scene.timeline.current_frame,0,end):0;
    const float phase=valid?std::clamp(float(double(frame)/fps/durationSeconds),0.f,1.f):0.f;
    // The selected authoring pose samples timeline frames even though the
    // AnimationController was paused on entering Pose mode. Do not unpause it.
    // A large seek or backwards/loop jump rebases only derivative history.
    const auto clock=entry.clock.sample(frame,fps,timelinePlaying&&!editing&&valid&&!clip.empty(),changedClip,clip,phase);
    static const Actor defaultPlacement;
    const Matrix4x4 world=placement(scene,model,defaultPlacement);
    const float determinant=world.determinant();
    if(!std::isfinite(determinant)||std::abs(determinant)<1e-12f)return false;
    Pose corrections,links;
    const bool faceWasActive=Face::active(model.importName);
    Face::evaluate(model,world,clock.dt,corrections,true);
    // In Pose edit, the authored bone transforms remain the editor authority;
    // keep the secondary link integrator/history without adding its rotation.
    Secondary::evaluate(model,world,clock.dt,links,&clock);
    if(!editing)for(const auto& [bone,delta]:links)corrections.emplace(bone,delta);
    if(!corrections.empty())publish(model,scene.boneData,world,corrections,palette);
    const bool faceChanged=faceWasActive&&Face::poseChanged(model,palette,scene.timeline.current_frame);
    const bool fleshChanged=FleshSwing::evaluate(model,world,clock.dt,palette,&clock);
    const bool cinematicChanged=CinematicAnatomy::Runtime::evaluate(model,world,clock.dt,palette,&clock);
    const bool correctiveChanged=DNA::driveCorrectives(scene,index,palette);
    return faceChanged||fleshChanged||cinematicChanged||correctiveChanged;
}

bool apply(SceneData& scene, size_t index, float dt, std::vector<Matrix4x4>& palette) {
    std::lock_guard<std::mutex> lock(guard);
    auto& model = scene.importedModelContexts[index];
    const auto found = actors.find(model.importName);
    if (found == actors.end()) {
        return false;
    }
    Actor& actor = found->second;
    const bool wasApplied = actor.applied;
    if (!actor.enabled || !matches(model, actor)) {
        actors.erase(found);
        return wasApplied;
    }
    if (actor.defeated) {
        actor.applied = false;
        return wasApplied;
    }
    if (model.rigJointGlobals.empty()) {
        actor.diagnostic = "waiting_for_pose";
        actor.fall.reset();
        actor.phase.clear();
        actor.applied = false;
        actor.previous.clear();
        return wasApplied;
    }
    if (!std::isfinite(dt) || dt < 0.f || model.animator->isPaused()) {
        dt = 0.f;
    }
    actor.diagnostic.clear();
    actor.bracing = false;
    if (dt > 0.f && actor.profile.legs.empty()) {
        actor.sinceBlocked += dt;
        actor.cooldown = (std::max)(0.f, actor.cooldown - dt);
        actor.stumble = (std::max)(0.f, actor.stumble - dt);
        const float speed = actor.obstruction.length();
        if (speed > .3f && !actor.profile.links.empty() && actor.pending.size() < maxContacts) {
            Contact hit;
            hit.bone = actor.profile.links.front().bone;
            hit.direction = actor.obstruction.normalize();
            hit.strength = (std::min)(speed / actor.profile.fallSpeed, 1.f);
            hit.fall = speed >= actor.profile.fallSpeed;
            actor.pending.push_back(hit);
            actor.stumble = .36f;
            actor.cooldown = .85f;
        }
        actor.obstruction = Vec3(0.f);
    }
    if (actor.pending.empty() && actor.springs.empty() && actor.profile.legs.empty() &&
        actor.profile.links.empty()) {
        actor.applied = false;
        return wasApplied;
    }
    const Matrix4x4 world = placement(scene, model, actor);
    const float determinant = world.determinant();
    if (!std::isfinite(determinant) || std::abs(determinant) < 1e-12f) {
        actor.diagnostic = "invalid_actor_transform";
        actor.fall.reset();
        actor.phase.clear();
        actor.applied = false;
        return wasApplied;
    }
    Pose pose;
    for (const auto& item : model.rigJointGlobals) {
        pose.emplace(item.first, world * item.second);
    }
    Pose corrections;
    if (!actor.fall && !actor.profile.legs.empty()) {
        balance(scene, actor, pose, corrections, dt);
    }
    if (dt > 0.f) {
        if (std::any_of(actor.pending.begin(), actor.pending.end(),
                        [](const Contact& hit) { return hit.fall; })) {
            const auto count = std::count_if(actors.begin(), actors.end(), [](const auto& item) {
                return !item.second.owner.expired() && item.second.fall;
            });
            if (count >= maxFalls) {
                for (auto& hit : actor.pending) {
                    hit.fall = false;
                }
                actor.diagnostic = "fall_budget_exhausted";
            }
        }
        for (const auto& hit : actor.pending) {
            excite(model, actor, pose, hit);
        }
    }
    if (dt > 0.f) {
        actor.recovery = (std::max)(0.f, actor.recovery - dt / 0.65f);
    }
    const float effectiveFreq = actor.profile.frequency * (1.f - 0.35f * actor.recovery);
    actor.peak = 0.f;
    for (auto it = actor.springs.begin(); it != actor.springs.end();) {
        auto& spring = it->second;
        if (!pose.count(it->first) ||
            !advance(spring, effectiveFreq, actor.profile.limit, dt)) {
            it = actor.springs.erase(it);
            continue;
        }
        const float angle = spring.angle.length();
        actor.peak = (std::max)(actor.peak, angle);
        if (angle > 1e-6f) {
            auto& delta = corrections[it->first];
            delta = delta * around(origin(pose.at(it->first)), spring.angle / angle,
                                   angle * radians);
        }
        ++it;
    }
    if (!actor.profile.links.empty()) {
        simulateFall(scene, actor, pose, corrections, dt);
    }
    if (dt > 0.f) {
        actor.pending.clear();
    }
    actor.applied = !corrections.empty();
    if (actor.applied) {
        publish(model, scene.boneData, world, corrections, palette);
    }
    return (actor.applied && dt > 0.f) || wasApplied != actor.applied;
}

} // namespace PhysicalAnimation
