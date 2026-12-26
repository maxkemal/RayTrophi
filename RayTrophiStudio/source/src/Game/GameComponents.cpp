#include "Game/GameComponents.h"
#include "Game/NpcGroupTags.h"
#include "Game/GameRuntime.h"
#include "Matrix4x4.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <set>

namespace Game {
namespace {
// Place an object's WORLD origin at `world`, keeping its world rotation/scale.
// Transform::final = current * base, so writing the translation column of
// `current` only equals the world position when `base` has no translation
// (imported/authored objects usually do). Solve current = F' * inverse(base).
inline void setWorldTranslation(Transform &transform, const Vec3 &world) {
    Matrix4x4 desired = transform.current * transform.base;
    desired.m[0][3] = world.x;
    desired.m[1][3] = world.y;
    desired.m[2][3] = world.z;
    transform.setCurrent(desired * transform.base.inverse());
}
} // namespace
namespace {

constexpr size_t kMaxEntities = 512;
constexpr size_t kMaxTagsPerEntity = 32;
constexpr size_t kMaxResourcesPerEntity = 32;
constexpr float kResourceLimit = 1.0e9f;

bool validResourceName(std::string_view name) {
    if (name.empty() || name.size() > 48) {
        return false;
    }
    for (const char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_';
        if (!ok) {
            return false;
        }
    }
    // Suffix "_max" is the binding for a resource's maximum.
    return !(name.size() > 4 && name.substr(name.size() - 4) == "_max");
}

float clampResource(const ResourceValue &r, float value) {
    value = (std::max)(0.0f, value);
    return r.max > 0.0f ? (std::min)(value, r.max) : value;
}

Event resourceEvent(const char *type, const std::string &entity, std::string_view resource,
                    float value) {
    Event ev;
    ev.type = type;
    ev.target = entity;
    ev.other = std::string(resource);
    ev.value = value;
    return ev;
}

// Emits depleted/filled when a change crosses an edge.
void emitResourceEdges(const std::string &entity, std::string_view resource, float before,
                       const ResourceValue &r, std::vector<Event> &emitted) {
    if (before > 0.0f && r.current <= 0.0f) {
        emitted.push_back(resourceEvent("resource.depleted", entity, resource, 0.0f));
    }
    if (r.max > 0.0f && before < r.max && r.current >= r.max) {
        emitted.push_back(resourceEvent("resource.filled", entity, resource, r.current));
    }
}
constexpr size_t kMaxMoverTargets = 64;

bool parseVec3(const nlohmann::json &j, Vec3 &out) {
    if (!j.is_array() || j.size() != 3 || !j[0].is_number() || !j[1].is_number() ||
        !j[2].is_number()) {
        return false;
    }
    const float x = j[0].get<float>();
    const float y = j[1].get<float>();
    const float z = j[2].get<float>();
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        return false;
    }
    out = Vec3(x, y, z);
    return true;
}

nlohmann::json vec3ToJson(const Vec3 &v) {
    nlohmann::json arr = nlohmann::json::array();
    arr.push_back(v.x);
    arr.push_back(v.y);
    arr.push_back(v.z);
    return arr;
}

bool computeFlatMeshCenter(const TriangleMesh *mesh, Vec3 &out_world_center,
                           Vec3 *out_world_half_extent = nullptr) {
    if (!mesh || !mesh->transform) {
        return false;
    }
    const Matrix4x4 world = mesh->transform->getFinal();
    if (mesh->geometry) {
        const auto *verts = mesh->geometry->get_positions_orig();
        const size_t count = mesh->geometry->get_positions_orig_count();
        if (verts && count > 0) {
            Vec3 lo = verts[0];
            Vec3 hi = lo;
            for (size_t i = 1; i < count; ++i) {
                lo.x = (std::min)(lo.x, verts[i].x);
                lo.y = (std::min)(lo.y, verts[i].y);
                lo.z = (std::min)(lo.z, verts[i].z);
                hi.x = (std::max)(hi.x, verts[i].x);
                hi.y = (std::max)(hi.y, verts[i].y);
                hi.z = (std::max)(hi.z, verts[i].z);
            }
            out_world_center = world.transform_point((lo + hi) * 0.5f);
            if (out_world_half_extent) {
                Vec3 half(0.0f);
                for (int corner = 0; corner < 4; ++corner) { // the other four mirror these
                    const Vec3 p(corner & 1 ? hi.x : lo.x, corner & 2 ? hi.y : lo.y, hi.z);
                    const Vec3 d = world.transform_point(p) - out_world_center;
                    half.x = (std::max)(half.x, std::abs(d.x));
                    half.y = (std::max)(half.y, std::abs(d.y));
                    half.z = (std::max)(half.z, std::abs(d.z));
                }
                *out_world_half_extent = half;
            }
            return true;
        }
    }
    out_world_center = world.transform_point(Vec3(0.0f, 0.0f, 0.0f));
    return true;
}

bool containsPointVolume(const TriggerVolumeComponent &vol, const Vec3 &origin, const Vec3 &point) {
    const Vec3 rel = point - origin;
    if (vol.shape == "sphere") {
        return rel.length_squared() <= vol.radius * vol.radius;
    }
    if (vol.shape == "capsule") {
        const float clamped_y = std::clamp(rel.y, -vol.half_height, vol.half_height);
        const float dy = rel.y - clamped_y;
        const float d2 = rel.x * rel.x + dy * dy + rel.z * rel.z;
        return d2 <= vol.radius * vol.radius;
    }
    // Default: axis-aligned box
    return std::abs(rel.x) <= vol.half_extents.x && std::abs(rel.y) <= vol.half_extents.y &&
           std::abs(rel.z) <= vol.half_extents.z;
}

// Physics-body occupancy of a trigger volume. Approximate on purpose: the broad query is a
// bounding sphere around the volume, and each candidate is then accepted when its world AABB
// overlaps the volume's AABB. A rotated box or a capsule can therefore report a body whose
// AABB touches the volume's AABB corner without the shapes actually touching.
void detectBodiesInVolume(SceneData &scene, EntityRecord &rec, const Vec3 &origin,
                          double current_time_s, std::vector<Event> &emitted,
                          const std::function<bool(const std::string &)> &passes_filter) {
    auto &tv = rec.trigger_volume;
    std::set<std::string> now_inside;
    std::map<std::string, Vec3> positions;

    auto *system = scene.rigid_body_system.get();
    auto *world = (system && tv.detect_bodies) ? system->sharedWorld() : nullptr;
    if (world && world->isInitialized()) {
        Vec3 half(tv.radius, tv.radius, tv.radius);
        float bound = tv.radius;
        if (tv.shape == "box") {
            half = tv.half_extents;
            bound = half.length();
        } else if (tv.shape == "capsule") {
            half = Vec3(tv.radius, tv.half_height + tv.radius, tv.radius);
            bound = tv.half_height + tv.radius;
        }
        std::vector<RayTrophiSim::JoltIntegration::JoltBodyHandle> handles;
        world->overlapSphere(origin, bound, handles, false);
        for (const auto handle : handles) {
            const std::string name = system->sourceNameForHandle(handle);
            if (name.empty() || name == rec.entity_id) {
                continue;
            }
            Vec3 body_min, body_max;
            if (!world->getBodyWorldBounds(handle, body_min, body_max)) {
                continue;
            }
            const bool overlaps = body_min.x <= origin.x + half.x && body_max.x >= origin.x - half.x &&
                                  body_min.y <= origin.y + half.y && body_max.y >= origin.y - half.y &&
                                  body_min.z <= origin.z + half.z && body_max.z >= origin.z - half.z;
            if (!overlaps || (passes_filter && !passes_filter(name))) {
                continue;
            }
            now_inside.insert(name);
            positions[name] = (body_min + body_max) * 0.5f;
        }
    }

    auto emit = [&](const std::string &type, const std::string &body, const Vec3 &at, float value) {
        if (type.empty()) {
            return;
        }
        Event ev;
        ev.type = type;
        ev.target = rec.entity_id;
        ev.other = body;
        ev.time_s = current_time_s;
        ev.position[0] = at.x;
        ev.position[1] = at.y;
        ev.position[2] = at.z;
        ev.value = value;
        emitted.push_back(std::move(ev));
    };
    for (const auto &name : now_inside) {
        if (!tv.bodies_inside.count(name)) {
            emit(tv.on_enter_event, name, positions[name], 1.0f);
        }
    }
    for (const auto &name : tv.bodies_inside) {
        if (!now_inside.count(name)) {
            emit(tv.on_exit_event, name, origin, 0.0f);
        }
    }
    tv.bodies_inside = std::move(now_inside);
}

} // namespace

bool EntityComponentRegistry::parseEntitySpec(const std::string &entity_id,
                                              const nlohmann::json &spec, EntityRecord &out,
                                              std::string &error) {
    if (entity_id.empty() || entity_id.size() > 128) {
        error = "invalid_entity_id";
        return false;
    }
    if (!spec.is_object()) {
        error = "entity_components_must_be_object: " + entity_id;
        return false;
    }
    EntityRecord rec;
    rec.entity_id = entity_id;

    for (auto it = spec.begin(); it != spec.end(); ++it) {
        const std::string &key = it.key();
        const auto &val = it.value();

        if (key == "interactable") {
            if (!val.is_object()) {
                error = "interactable_must_be_object: " + entity_id;
                return false;
            }
            rec.interactable.enabled = val.value("enabled", true);
            if (val.contains("radius")) {
                if (!val["radius"].is_number() || val["radius"].get<float>() <= 0.0f) {
                    error = "invalid_interactable_radius: " + entity_id;
                    return false;
                }
                rec.interactable.radius = val["radius"].get<float>();
            }
            if (val.contains("cone_deg")) {
                if (!val["cone_deg"].is_number() || val["cone_deg"].get<float>() <= 0.0f ||
                    val["cone_deg"].get<float>() > 180.0f) {
                    error = "invalid_interactable_cone_deg: " + entity_id;
                    return false;
                }
                rec.interactable.cone_deg = val["cone_deg"].get<float>();
            }
            if (val.contains("prompt")) {
                if (!val["prompt"].is_string()) {
                    error = "invalid_interactable_prompt: " + entity_id;
                    return false;
                }
                rec.interactable.prompt = val["prompt"].get<std::string>();
            }
            if (val.contains("cooldown_s")) {
                if (!val["cooldown_s"].is_number() || val["cooldown_s"].get<double>() < 0.0) {
                    error = "invalid_interactable_cooldown: " + entity_id;
                    return false;
                }
                rec.interactable.cooldown_s = val["cooldown_s"].get<double>();
            }
            if (val.contains("event_name")) {
                if (!val["event_name"].is_string() || val["event_name"].get<std::string>().empty()) {
                    error = "invalid_interactable_event_name: " + entity_id;
                    return false;
                }
                rec.interactable.event_name = val["event_name"].get<std::string>();
            }
            if (val.contains("payload")) {
                rec.interactable.payload = val["payload"];
            }
            if (val.contains("reach_animation")) {
                if (!val["reach_animation"].is_boolean()) {
                    error = "invalid_interactable_reach_animation: " + entity_id;
                    return false;
                }
                rec.interactable.reach_animation = val["reach_animation"].get<bool>();
            }
        } else if (key == "trigger_volume") {
            if (!val.is_object()) {
                error = "trigger_volume_must_be_object: " + entity_id;
                return false;
            }
            rec.trigger_volume.enabled = val.value("enabled", true);
            rec.trigger_volume.shape = val.value("shape", std::string("box"));
            if (rec.trigger_volume.shape != "box" && rec.trigger_volume.shape != "sphere" &&
                rec.trigger_volume.shape != "capsule") {
                error = "invalid_trigger_volume_shape: " + rec.trigger_volume.shape;
                return false;
            }
            if (val.contains("center") && !parseVec3(val["center"], rec.trigger_volume.center)) {
                error = "invalid_trigger_volume_center: " + entity_id;
                return false;
            }
            if (val.contains("half_extents") &&
                !parseVec3(val["half_extents"], rec.trigger_volume.half_extents)) {
                error = "invalid_trigger_volume_half_extents: " + entity_id;
                return false;
            }
            if (val.contains("radius")) {
                if (!val["radius"].is_number() || val["radius"].get<float>() <= 0.0f) {
                    error = "invalid_trigger_volume_radius: " + entity_id;
                    return false;
                }
                rec.trigger_volume.radius = val["radius"].get<float>();
            }
            if (val.contains("half_height")) {
                if (!val["half_height"].is_number() || val["half_height"].get<float>() < 0.0f) {
                    error = "invalid_trigger_volume_half_height: " + entity_id;
                    return false;
                }
                rec.trigger_volume.half_height = val["half_height"].get<float>();
            }
            rec.trigger_volume.local_to_entity = val.value("local_to_entity", true);
            if (val.contains("filter_tags")) {
                if (!val["filter_tags"].is_array()) {
                    error = "invalid_trigger_volume_filter_tags: " + entity_id;
                    return false;
                }
                for (const auto &tag : val["filter_tags"]) {
                    if (!tag.is_string() || tag.get<std::string>().empty()) {
                        error = "invalid_trigger_volume_tag: " + entity_id;
                        return false;
                    }
                    rec.trigger_volume.filter_tags.push_back(tag.get<std::string>());
                }
            }
            if (val.contains("detect_bodies")) {
                if (!val["detect_bodies"].is_boolean()) {
                    error = "invalid_trigger_volume_detect_bodies: " + entity_id;
                    return false;
                }
                rec.trigger_volume.detect_bodies = val["detect_bodies"].get<bool>();
            }
            if (val.contains("on_enter_event") && val["on_enter_event"].is_string()) {
                rec.trigger_volume.on_enter_event = val["on_enter_event"].get<std::string>();
            }
            if (val.contains("on_exit_event") && val["on_exit_event"].is_string()) {
                rec.trigger_volume.on_exit_event = val["on_exit_event"].get<std::string>();
            }
            if (val.contains("press_offset") &&
                !parseVec3(val["press_offset"], rec.trigger_volume.press_offset)) {
                error = "invalid_trigger_volume_press_offset: " + entity_id;
                return false;
            }
            if (val.contains("press_time_s")) {
                if (!val["press_time_s"].is_number() || !std::isfinite(val["press_time_s"].get<float>()) ||
                    val["press_time_s"].get<float>() < 0.0f) {
                    error = "invalid_trigger_volume_press_time: " + entity_id;
                    return false;
                }
                rec.trigger_volume.press_time_s = val["press_time_s"].get<float>();
            }
        } else if (key == "mover") {
            if (!val.is_object()) {
                error = "mover_must_be_object: " + entity_id;
                return false;
            }
            rec.mover.enabled = val.value("enabled", true);
            if (val.contains("targets")) {
                if (!val["targets"].is_array() || val["targets"].size() > kMaxMoverTargets) {
                    error = "invalid_mover_targets: " + entity_id;
                    return false;
                }
                for (const auto &pt : val["targets"]) {
                    Vec3 v;
                    if (!parseVec3(pt, v)) {
                        error = "invalid_mover_target_point: " + entity_id;
                        return false;
                    }
                    rec.mover.targets.push_back(v);
                }
            }
            if (val.contains("duration_s")) {
                if (!val["duration_s"].is_number() || val["duration_s"].get<float>() <= 0.0f) {
                    error = "invalid_mover_duration: " + entity_id;
                    return false;
                }
                rec.mover.duration_s = val["duration_s"].get<float>();
            }
            rec.mover.loop = val.value("loop", false);
            rec.mover.ping_pong = val.value("ping_pong", true);
            rec.mover.active = val.value("active", true);
        } else if (key == "health") {
            if (!val.is_object()) {
                error = "health_must_be_object: " + entity_id;
                return false;
            }
            rec.health.enabled = val.value("enabled", true);
            if (val.contains("max")) {
                if (!val["max"].is_number() || val["max"].get<float>() <= 0.0f) {
                    error = "invalid_health_max: " + entity_id;
                    return false;
                }
                rec.health.max = val["max"].get<float>();
            }
            if (val.contains("current")) {
                if (!val["current"].is_number()) {
                    error = "invalid_health_current: " + entity_id;
                    return false;
                }
                rec.health.current = std::clamp(val["current"].get<float>(), 0.0f, rec.health.max);
            } else {
                rec.health.current = rec.health.max;
            }
            if (val.contains("invulnerable_s")) {
                if (!val["invulnerable_s"].is_number() || val["invulnerable_s"].get<float>() < 0.0f) {
                    error = "invalid_health_invulnerable_s: " + entity_id;
                    return false;
                }
                rec.health.invulnerable_s = val["invulnerable_s"].get<float>();
            }
            if (val.contains("on_damage_event") && val["on_damage_event"].is_string()) {
                rec.health.on_damage_event = val["on_damage_event"].get<std::string>();
            }
            if (val.contains("on_death_event") && val["on_death_event"].is_string()) {
                rec.health.on_death_event = val["on_death_event"].get<std::string>();
            }
            rec.health.dead = rec.health.current <= 0.0f;
        } else if (key == "resources") {
            if (!val.is_object() || val.size() > kMaxResourcesPerEntity) {
                error = "invalid_resources: " + entity_id;
                return false;
            }
            for (auto res = val.begin(); res != val.end(); ++res) {
                const std::string &name = res.key();
                if (!validResourceName(name)) {
                    error = "invalid_resource_name: " + entity_id + "." + name;
                    return false;
                }
                const auto &r = res.value();
                if (!r.is_object()) {
                    error = "resource_must_be_object: " + entity_id + "." + name;
                    return false;
                }
                ResourceValue value;
                const auto number = [&](const char *field, float minimum, float &out) {
                    const auto found = r.find(field);
                    if (found == r.end()) {
                        return true;
                    }
                    if (!found->is_number() || !std::isfinite(found->get<double>()) ||
                        found->get<double>() < minimum ||
                        std::fabs(found->get<double>()) > kResourceLimit) {
                        error = std::string("invalid_resource_") + field + ": " + entity_id +
                                "." + name;
                        return false;
                    }
                    out = found->get<float>();
                    return true;
                };
                for (auto field = r.begin(); field != r.end(); ++field) {
                    if (field.key() != "current" && field.key() != "max" &&
                        field.key() != "regen_per_s") {
                        error = "unknown_resource_field: " + entity_id + "." + name + "." +
                                field.key();
                        return false;
                    }
                }
                if (!number("max", 0.0f, value.max) ||
                    !number("current", 0.0f, value.start) ||
                    !number("regen_per_s", -kResourceLimit, value.regen_per_s)) {
                    return false;
                }
                if (!r.contains("current")) {
                    value.start = value.max;
                }
                value.start = clampResource(value, value.start);
                value.current = value.start;
                rec.resources[name] = std::move(value);
            }
        } else if (key == "tags") {
            if (!val.is_array() || val.size() > kMaxTagsPerEntity) {
                error = "invalid_entity_tags: " + entity_id;
                return false;
            }
            for (const auto &tag : val) {
                if (!tag.is_string() || tag.get<std::string>().empty()) {
                    error = "invalid_entity_tag_entry: " + entity_id;
                    return false;
                }
                const std::string t = tag.get<std::string>();
                if (std::find(rec.tags.begin(), rec.tags.end(), t) == rec.tags.end()) {
                    rec.tags.push_back(t);
                }
            }
        } else if (key == "npc_agent") {
            if (!parseNpcAgentJson(entity_id, val, rec.npc_agent, error)) {
                return false;
            }
        } else {
            error = "unknown_component_type: " + key;
            return false;
        }
    }

    NpcGroupTags groupTags;
    if (!parseNpcGroupTags(rec.tags, groupTags)) {
        error = "invalid_npc_group_tags: " + entity_id;
        return false;
    }
    out = std::move(rec);
    return true;
}

nlohmann::json EntityComponentRegistry::serializeEntity(const EntityRecord &rec,
                                                        bool include_runtime) {
    nlohmann::json obj = nlohmann::json::object();
    if (rec.interactable.enabled) {
        nlohmann::json j = nlohmann::json::object();
        j["enabled"] = true;
        j["radius"] = rec.interactable.radius;
        j["cone_deg"] = rec.interactable.cone_deg;
        j["prompt"] = rec.interactable.prompt;
        j["cooldown_s"] = rec.interactable.cooldown_s;
        j["event_name"] = rec.interactable.event_name;
        j["payload"] = rec.interactable.payload;
        j["reach_animation"] = rec.interactable.reach_animation;
        obj["interactable"] = std::move(j);
    }
    if (rec.trigger_volume.enabled) {
        nlohmann::json j = nlohmann::json::object();
        j["enabled"] = true;
        j["shape"] = rec.trigger_volume.shape;
        j["center"] = vec3ToJson(rec.trigger_volume.center);
        j["half_extents"] = vec3ToJson(rec.trigger_volume.half_extents);
        j["radius"] = rec.trigger_volume.radius;
        j["half_height"] = rec.trigger_volume.half_height;
        j["local_to_entity"] = rec.trigger_volume.local_to_entity;
        j["filter_tags"] = rec.trigger_volume.filter_tags;
        j["detect_bodies"] = rec.trigger_volume.detect_bodies;
        j["on_enter_event"] = rec.trigger_volume.on_enter_event;
        j["on_exit_event"] = rec.trigger_volume.on_exit_event;
        j["press_offset"] = vec3ToJson(rec.trigger_volume.press_offset);
        j["press_time_s"] = rec.trigger_volume.press_time_s;
        if (include_runtime) {
            j["player_inside"] = rec.trigger_volume.player_inside;
            j["press_amount"] = rec.trigger_volume.press_amount;
        }
        obj["trigger_volume"] = std::move(j);
    }
    if (rec.mover.enabled) {
        nlohmann::json j = nlohmann::json::object();
        j["enabled"] = true;
        nlohmann::json pts = nlohmann::json::array();
        for (const auto &pt : rec.mover.targets) {
            pts.push_back(vec3ToJson(pt));
        }
        j["targets"] = std::move(pts);
        j["duration_s"] = rec.mover.duration_s;
        j["loop"] = rec.mover.loop;
        j["ping_pong"] = rec.mover.ping_pong;
        j["active"] = rec.mover.active;
        if (include_runtime) {
            j["segment_index"] = rec.mover.segment_index;
            j["elapsed_s"] = rec.mover.elapsed_s;
        }
        obj["mover"] = std::move(j);
    }
    if (rec.health.enabled) {
        nlohmann::json j = nlohmann::json::object();
        j["enabled"] = true;
        j["current"] = rec.health.current;
        j["max"] = rec.health.max;
        j["invulnerable_s"] = rec.health.invulnerable_s;
        j["on_damage_event"] = rec.health.on_damage_event;
        j["on_death_event"] = rec.health.on_death_event;
        if (include_runtime) {
            j["dead"] = rec.health.dead;
        }
        obj["health"] = std::move(j);
    }
    if (!rec.resources.empty()) {
        nlohmann::json res = nlohmann::json::object();
        for (const auto &[name, r] : rec.resources) {
            nlohmann::json j{{"current", include_runtime ? r.current : r.start}, {"max", r.max}};
            if (r.regen_per_s != 0.0f) {
                j["regen_per_s"] = r.regen_per_s;
            }
            if (include_runtime) {
                j["start"] = r.start;
                if (r.transfer_remaining_s > 0.0f) {
                    j["transfer"] = {{"from", r.transfer_from},
                                     {"remaining_s", r.transfer_remaining_s}};
                }
            }
            res[name] = std::move(j);
        }
        obj["resources"] = std::move(res);
    }
    if (rec.npc_agent.enabled) {
        obj["npc_agent"] = serializeNpcAgentJson(rec.npc_agent, include_runtime);
    }
    if (!rec.tags.empty()) {
        obj["tags"] = rec.tags;
    }
    return obj;
}

void EntityComponentRegistry::rebuildInteractableIndex() {
    interactable_index_.clear();
    for (const auto &entry : entities_) {
        if (entry.second.interactable.enabled) {
            interactable_index_.push_back(entry.first);
        }
    }
    ++revision_;
}

bool EntityComponentRegistry::configureFromJson(const nlohmann::json &spec, std::string &error) {
    if (spec.is_null()) {
        clear();
        return true;
    }
    if (!spec.is_object()) {
        error = "components_must_be_object_keyed_by_entity";
        return false;
    }
    if (spec.size() > kMaxEntities) {
        error = "components_entity_limit_exceeded";
        return false;
    }
    std::map<std::string, EntityRecord, std::less<>> staged;
    for (auto it = spec.begin(); it != spec.end(); ++it) {
        EntityRecord rec;
        if (!parseEntitySpec(it.key(), it.value(), rec, error)) {
            return false;
        }
        staged.emplace(it.key(), std::move(rec));
    }
    entities_ = std::move(staged);
    rebuildInteractableIndex();
    return true;
}

bool EntityComponentRegistry::setEntity(const std::string &entity_id, const nlohmann::json &spec,
                                        std::string &error) {
    if (entities_.find(entity_id) == entities_.end() && entities_.size() >= kMaxEntities) {
        error = "components_entity_limit_exceeded";
        return false;
    }
    EntityRecord rec;
    if (!parseEntitySpec(entity_id, spec, rec, error)) {
        return false;
    }
    entities_[entity_id] = std::move(rec);
    rebuildInteractableIndex();
    return true;
}

bool EntityComponentRegistry::removeEntity(std::string_view entity_id) {
    const auto it = entities_.find(entity_id);
    if (it == entities_.end()) {
        return false;
    }
    entities_.erase(it);
    rebuildInteractableIndex();
    return true;
}

void EntityComponentRegistry::clear() {
    entities_.clear();
    interactable_index_.clear();
    ++revision_;
}

bool EntityComponentRegistry::empty() const {
    return entities_.empty();
}

const EntityRecord *EntityComponentRegistry::find(std::string_view entity_id) const {
    const auto it = entities_.find(entity_id);
    return it == entities_.end() ? nullptr : &it->second;
}

EntityRecord *EntityComponentRegistry::findMutable(std::string_view entity_id) {
    const auto it = entities_.find(entity_id);
    return it == entities_.end() ? nullptr : &it->second;
}

bool EntityComponentRegistry::hasTag(std::string_view entity_id, std::string_view tag) const {
    const auto *rec = find(entity_id);
    if (!rec) {
        return false;
    }
    return std::find(rec->tags.begin(), rec->tags.end(), tag) != rec->tags.end();
}

bool EntityComponentRegistry::addTag(const std::string &entity_id, const std::string &tag,
                                     std::string &error) {
    if (entity_id.empty() || tag.empty()) {
        error = "invalid_entity_or_tag";
        return false;
    }
    const auto* current = find(entity_id);
    auto tags = current ? current->tags : std::vector<std::string>{};
    if (std::find(tags.begin(), tags.end(), tag) == tags.end()) {
        tags.push_back(tag);
    }
    NpcGroupTags parsed;
    if (!parseNpcGroupTags(tags, parsed)) {
        error = "invalid_npc_group_tags: " + entity_id;
        return false;
    }
    auto &rec = entities_[entity_id];
    if (rec.entity_id.empty()) {
        // A tag can create the entity: per-tick readers key their id caches
        // on revision(), so a new id must bump it like setEntity does.
        rec.entity_id = entity_id;
        ++revision_;
    }
    if (std::find(rec.tags.begin(), rec.tags.end(), tag) != rec.tags.end()) {
        return true;
    }
    if (rec.tags.size() >= kMaxTagsPerEntity) {
        error = "entity_tag_limit_exceeded";
        return false;
    }
    rec.tags.push_back(tag);
    return true;
}

bool EntityComponentRegistry::removeTag(std::string_view entity_id, std::string_view tag) {
    auto *rec = findMutable(entity_id);
    if (!rec) {
        return false;
    }
    const auto it = std::find(rec->tags.begin(), rec->tags.end(), tag);
    if (it == rec->tags.end()) {
        return false;
    }
    rec->tags.erase(it);
    return true;
}

bool EntityComponentRegistry::isPlayerInZone(std::string_view entity_id) const {
    const auto *rec = find(entity_id);
    return rec && rec->trigger_volume.enabled && rec->trigger_volume.player_inside;
}

bool EntityComponentRegistry::applyDamage(const std::string &entity_id, float amount,
                                          double current_time_s, std::vector<Event> &emitted,
                                          std::string &error) {
    if (!std::isfinite(amount) || amount < 0.0f) {
        error = "invalid_damage_amount";
        return false;
    }
    auto *rec = findMutable(entity_id);
    if (!rec || !rec->health.enabled) {
        error = "entity_has_no_health_component: " + entity_id;
        return false;
    }
    if (rec->health.dead) {
        return true;
    }
    if (current_time_s < rec->health.invulnerable_until_s) {
        return true;
    }
    rec->health.current = (std::max)(0.0f, rec->health.current - amount);
    if (rec->health.invulnerable_s > 0.0f) {
        rec->health.invulnerable_until_s = current_time_s + rec->health.invulnerable_s;
    }
    if (!rec->health.on_damage_event.empty()) {
        Event ev;
        ev.type = rec->health.on_damage_event;
        ev.target = entity_id;
        ev.value = amount;
        ev.time_s = current_time_s;
        emitted.push_back(std::move(ev));
    }
    if (rec->health.current <= 0.0f && !rec->health.dead) {
        rec->health.dead = true;
        if (!rec->health.on_death_event.empty()) {
            Event ev;
            ev.type = rec->health.on_death_event;
            ev.target = entity_id;
            ev.value = 0.0f;
            ev.time_s = current_time_s;
            emitted.push_back(std::move(ev));
        }
    }
    return true;
}

bool EntityComponentRegistry::heal(const std::string &entity_id, float amount, std::string &error) {
    if (!std::isfinite(amount) || amount < 0.0f) {
        error = "invalid_heal_amount";
        return false;
    }
    auto *rec = findMutable(entity_id);
    if (!rec || !rec->health.enabled) {
        error = "entity_has_no_health_component: " + entity_id;
        return false;
    }
    rec->health.current = (std::min)(rec->health.max, rec->health.current + amount);
    if (rec->health.current > 0.0f) {
        rec->health.dead = false;
    }
    return true;
}

namespace {
ResourceValue *findResource(EntityComponentRegistry &registry, const std::string &entity_id,
                            std::string_view resource, std::string &error) {
    auto *rec = registry.findMutable(entity_id);
    if (!rec) {
        error = "unknown_entity: " + entity_id;
        return nullptr;
    }
    const auto it = rec->resources.find(resource);
    if (it == rec->resources.end()) {
        error = "entity_has_no_resource: " + entity_id + "." + std::string(resource);
        return nullptr;
    }
    return &it->second;
}
} // namespace

bool EntityComponentRegistry::resourceAdd(const std::string &entity_id, std::string_view resource,
                                          float delta, std::vector<Event> &emitted,
                                          std::string &error) {
    if (!std::isfinite(delta) || std::fabs(delta) > kResourceLimit) {
        error = "invalid_resource_delta";
        return false;
    }
    auto *r = findResource(*this, entity_id, resource, error);
    if (!r) {
        return false;
    }
    const float before = r->current;
    r->current = clampResource(*r, r->current + delta);
    emitResourceEdges(entity_id, resource, before, *r, emitted);
    return true;
}

bool EntityComponentRegistry::resourceSet(const std::string &entity_id, std::string_view resource,
                                          const float *value, const float *max,
                                          std::vector<Event> &emitted, std::string &error) {
    const auto bad = [](const float *v) {
        return v && (!std::isfinite(*v) || *v < 0.0f || *v > kResourceLimit);
    };
    if (bad(value) || bad(max) || (!value && !max)) {
        error = "resource_set_requires_value_or_max";
        return false;
    }
    auto *r = findResource(*this, entity_id, resource, error);
    if (!r) {
        return false;
    }
    const float before = r->current;
    if (max) {
        r->max = *max;
    }
    r->current = clampResource(*r, value ? *value : r->current);
    emitResourceEdges(entity_id, resource, before, *r, emitted);
    return true;
}

bool EntityComponentRegistry::resourceConsume(const std::string &entity_id,
                                              std::string_view resource, float amount,
                                              std::vector<Event> &emitted, std::string &error) {
    if (!std::isfinite(amount) || amount < 0.0f || amount > kResourceLimit) {
        error = "invalid_resource_amount";
        return false;
    }
    auto *r = findResource(*this, entity_id, resource, error);
    if (!r) {
        return false;
    }
    if (r->transfer_remaining_s > 0.0f || r->current + 1e-6f < amount) {
        return false;
    }
    const float before = r->current;
    r->current = clampResource(*r, r->current - amount);
    emitResourceEdges(entity_id, resource, before, *r, emitted);
    return true;
}

namespace {
float transferable(const ResourceValue &from, const ResourceValue &to, float amount) {
    float room = to.max > 0.0f ? (std::max)(0.0f, to.max - to.current) : from.current;
    if (amount >= 0.0f) {
        room = (std::min)(room, amount);
    }
    return (std::min)(room, from.current);
}
} // namespace

bool EntityComponentRegistry::resourceTransfer(const std::string &entity_id,
                                               std::string_view from, std::string_view to,
                                               float amount, float duration_s,
                                               std::vector<Event> &emitted,
                                               std::string &error) {
    if (!std::isfinite(duration_s) || duration_s < 0.0f || duration_s > 600.0f ||
        !std::isfinite(amount) || amount > kResourceLimit || from == to) {
        error = "invalid_resource_transfer";
        return false;
    }
    auto *source = findResource(*this, entity_id, from, error);
    auto *target = source ? findResource(*this, entity_id, to, error) : nullptr;
    if (!target) {
        return false;
    }
    if (target->transfer_remaining_s > 0.0f ||
        transferable(*source, *target, amount < 0.0f ? -1.0f : amount) <= 0.0f) {
        emitted.push_back(resourceEvent("resource.transfer_refused", entity_id, to, 0.0f));
        return true; // a refusal is game state, not a broken rule
    }
    target->transfer_from = std::string(from);
    target->transfer_amount = amount < 0.0f ? -1.0f : amount;
    if (duration_s <= 0.0f) {
        target->transfer_remaining_s = 0.0f;
        const float moved = transferable(*source, *target, target->transfer_amount);
        const float source_before = source->current;
        const float target_before = target->current;
        source->current = clampResource(*source, source->current - moved);
        target->current = clampResource(*target, target->current + moved);
        emitResourceEdges(entity_id, from, source_before, *source, emitted);
        emitResourceEdges(entity_id, to, target_before, *target, emitted);
        emitted.push_back(resourceEvent("resource.transfer_done", entity_id, to, moved));
        target->transfer_from.clear();
        return true;
    }
    target->transfer_remaining_s = duration_s;
    emitted.push_back(resourceEvent("resource.transfer_started", entity_id, to, duration_s));
    return true;
}

std::optional<double> EntityComponentRegistry::readValue(std::string_view entity_id,
                                                         std::string_view field) const {
    const auto *rec = find(entity_id);
    if (!rec) {
        return std::nullopt;
    }
    if (rec->health.enabled) {
        if (field == "health") {
            return rec->health.current;
        }
        if (field == "health_max" || field == "health.max") {
            return rec->health.max;
        }
        if (field == "dead" || field == "health.dead") {
            return rec->health.dead ? 1.0 : 0.0;
        }
    }
    std::string_view name = field;
    std::string_view sub;
    if (const auto dot = field.find('.'); dot != std::string_view::npos) {
        name = field.substr(0, dot);
        sub = field.substr(dot + 1);
    } else if (field.size() > 4 && field.substr(field.size() - 4) == "_max") {
        name = field.substr(0, field.size() - 4);
        sub = "max";
    }
    const auto it = rec->resources.find(name);
    if (it == rec->resources.end()) {
        return std::nullopt;
    }
    const ResourceValue &r = it->second;
    if (sub.empty() || sub == "current") {
        return r.current;
    }
    if (sub == "max") {
        return r.max;
    }
    if (sub == "start") {
        return r.start;
    }
    if (sub == "transferring") {
        return r.transfer_remaining_s > 0.0f ? 1.0 : 0.0;
    }
    if (sub == "transfer_remaining_s") {
        return r.transfer_remaining_s;
    }
    if (sub == "full") {
        return r.max > 0.0f && r.current >= r.max ? 1.0 : 0.0;
    }
    if (sub == "empty") {
        return r.current <= 0.0f ? 1.0 : 0.0;
    }
    return std::nullopt;
}

void EntityComponentRegistry::tick(SceneData &scene, double dt, double current_time_s,
                                   const Vec3 *player_feet, std::vector<Event> &emitted) {
    if (entities_.empty() || !std::isfinite(dt) || dt < 0.0) {
        return;
    }
    const float fdt = static_cast<float>((std::min)(dt, 0.25));

    for (auto &entry : entities_) {
        auto &rec = entry.second;

        // 0. Resources: regeneration, then timed transfers (a reload completes here).
        for (auto &[name, r] : rec.resources) {
            if (r.regen_per_s != 0.0f && r.transfer_remaining_s <= 0.0f) {
                const float before = r.current;
                r.current = clampResource(r, r.current + r.regen_per_s * fdt);
                emitResourceEdges(rec.entity_id.empty() ? entry.first : rec.entity_id, name,
                                  before, r, emitted);
            }
            if (r.transfer_remaining_s > 0.0f) {
                r.transfer_remaining_s = (std::max)(0.0f, r.transfer_remaining_s - fdt);
                if (r.transfer_remaining_s <= 0.0f) {
                    const std::string &id = entry.first;
                    float moved = 0.0f;
                    const auto source = rec.resources.find(r.transfer_from);
                    if (source != rec.resources.end()) {
                        moved = transferable(source->second, r, r.transfer_amount);
                        const float source_before = source->second.current;
                        const float target_before = r.current;
                        source->second.current =
                            clampResource(source->second, source->second.current - moved);
                        r.current = clampResource(r, r.current + moved);
                        emitResourceEdges(id, r.transfer_from, source_before, source->second,
                                          emitted);
                        emitResourceEdges(id, name, target_before, r, emitted);
                    }
                    r.transfer_from.clear();
                    Event done = resourceEvent("resource.transfer_done", id, name, moved);
                    done.time_s = current_time_s;
                    emitted.push_back(std::move(done));
                }
            }
        }

        // 1. Kinematic Mover on flat TriangleMesh
        if (rec.mover.enabled && rec.mover.active && rec.mover.targets.size() >= 2 &&
            rec.mover.duration_s > 0.0f) {
            if (const auto *mesh = scene.getFlatNodeMesh(rec.entity_id);
                mesh && mesh->transform) {
                const int max_seg = static_cast<int>(rec.mover.targets.size()) - 1;
                rec.mover.elapsed_s += fdt;
                while (rec.mover.elapsed_s >= rec.mover.duration_s && rec.mover.active) {
                    rec.mover.elapsed_s -= rec.mover.duration_s;
                    const int next_seg = rec.mover.segment_index + rec.mover.direction;
                    if (next_seg >= 0 && next_seg < max_seg) {
                        rec.mover.segment_index = next_seg;
                    } else if (rec.mover.ping_pong) {
                        rec.mover.direction = -rec.mover.direction;
                        rec.mover.segment_index = std::clamp(rec.mover.segment_index, 0, max_seg - 1);
                    } else if (rec.mover.loop) {
                        rec.mover.segment_index = 0;
                    } else {
                        rec.mover.elapsed_s = rec.mover.duration_s;
                        rec.mover.active = false;
                    }
                }
                const float t = std::clamp(rec.mover.elapsed_s / rec.mover.duration_s, 0.0f, 1.0f);
                const int idx_a = rec.mover.direction > 0 ? rec.mover.segment_index
                                                          : rec.mover.segment_index + 1;
                const int idx_b = rec.mover.direction > 0 ? rec.mover.segment_index + 1
                                                          : rec.mover.segment_index;
                const Vec3 pos =
                    rec.mover.targets[static_cast<size_t>(idx_a)] * (1.0f - t) +
                    rec.mover.targets[static_cast<size_t>(idx_b)] * t;
                // Mover targets are WORLD points (the Paths overlay draws them so).
                setWorldTranslation(*mesh->transform, pos);
                g_gpu_refit_pending = true;
            }
        }

        // 2. TriggerVolume against player feet
        if (rec.trigger_volume.enabled) {
            bool inside = false;
            Vec3 volume_origin = rec.trigger_volume.center;
            if (rec.trigger_volume.local_to_entity) {
                if (const auto *mesh = scene.getFlatNodeMesh(rec.entity_id);
                    mesh && mesh->transform) {
                    volume_origin =
                        mesh->transform->getFinal().transform_point(rec.trigger_volume.center);
                }
            }
            if (player_feet) {
                inside = containsPointVolume(rec.trigger_volume, volume_origin, *player_feet);
            }
            if (inside != rec.trigger_volume.player_inside) {
                rec.trigger_volume.player_inside = inside;
                const std::string &ev_type = inside ? rec.trigger_volume.on_enter_event
                                                    : rec.trigger_volume.on_exit_event;
                if (!ev_type.empty()) {
                    Event ev;
                    ev.type = ev_type;
                    ev.target = rec.entity_id;
                    ev.time_s = current_time_s;
                    if (player_feet) {
                        ev.position[0] = player_feet->x;
                        ev.position[1] = player_feet->y;
                        ev.position[2] = player_feet->z;
                    }
                    ev.value = inside ? 1.0f : 0.0f;
                    emitted.push_back(std::move(ev));
                }
            }

            // 2b. Physics bodies entering/leaving the same volume (opt-in, authored).
            if (rec.trigger_volume.detect_bodies || !rec.trigger_volume.bodies_inside.empty()) {
                detectBodiesInVolume(
                    scene, rec, volume_origin, current_time_s, emitted,
                    [this, &rec](const std::string &body) {
                        if (rec.trigger_volume.filter_tags.empty()) {
                            return true;
                        }
                        for (const auto &tag : rec.trigger_volume.filter_tags) {
                            if (hasTag(body, tag)) {
                                return true;
                            }
                        }
                        return false;
                    });
            }

            // 3. Press feedback (generic): ease the entity translation toward base + offset.
            auto &tv = rec.trigger_volume;
            const bool has_press = std::fabs(tv.press_offset.x) + std::fabs(tv.press_offset.y) +
                                       std::fabs(tv.press_offset.z) > 0.0f;
            if (has_press && (tv.player_inside || tv.press_amount > 0.0f)) {
                if (const auto *mesh = scene.getFlatNodeMesh(rec.entity_id);
                    mesh && mesh->transform) {
                    const float target = tv.player_inside ? 1.0f : 0.0f;
                    if (tv.press_time_s <= 0.0f) {
                        tv.press_amount = target;
                    } else {
                        const float step = fdt / tv.press_time_s;
                        tv.press_amount = target > tv.press_amount
                                              ? (std::min)(target, tv.press_amount + step)
                                              : (std::max)(target, tv.press_amount - step);
                    }
                    Matrix4x4 mat = mesh->transform->current;
                    if (!tv.press_base_valid) {
                        tv.press_base = Vec3(mat.m[0][3], mat.m[1][3], mat.m[2][3]);
                        tv.press_base_valid = true;
                    }
                    const float a = tv.press_amount;
                    const float e = a * a * (3.0f - 2.0f * a); // smoothstep
                    const Vec3 pos = tv.press_base + tv.press_offset * e;
                    mat.m[0][3] = pos.x;
                    mat.m[1][3] = pos.y;
                    mat.m[2][3] = pos.z;
                    mesh->transform->setCurrent(mat);
                    g_gpu_refit_pending = true;
                    if (tv.press_amount <= 0.0f) {
                        tv.press_base_valid = false; // base restored exactly (e == 0)
                    }
                }
            }
        }
    }
    tickNpcAgents(scene, entities_, dt, current_time_s, player_feet, emitted);
}

namespace {
bool hasMoverPath(SceneData &scene, const EntityRecord &record) {
    if (!record.mover.enabled || record.mover.targets.size() < 2) {
        return false;
    }
    const auto *mesh = scene.getFlatNodeMesh(record.entity_id);
    return mesh && mesh->transform;
}
}

const MoverComponent *EntityComponentRegistry::findMoverPath(
    SceneData &scene, std::string_view entity_id) const {
    const auto *record = find(entity_id);
    return record && hasMoverPath(scene, *record) ? &record->mover : nullptr;
}

void EntityComponentRegistry::visitMoverPaths(
    SceneData &scene, const std::function<void(const EntityRecord &)> &visit) const {
    for (const auto &entry : entities_) {
        if (hasMoverPath(scene, entry.second)) {
            visit(entry.second);
        }
    }
}

void EntityComponentRegistry::visitNpcAgents(
    const std::function<void(const EntityRecord &)> &visit) const {
    for (const auto &entry : entities_) {
        if (entry.second.npc_agent.enabled) {
            visit(entry.second);
        }
    }
}

void EntityComponentRegistry::visitInteractables(
    SceneData &scene, const std::function<void(const InteractionCandidate &)> &visit) {
    for (size_t i = 0; i < interactable_index_.size(); ++i) {
        const auto it = entities_.find(interactable_index_[i]);
        if (it == entities_.end() || !it->second.interactable.enabled) {
            continue;
        }
        const auto *mesh = scene.getFlatNodeMesh(it->first);
        if (!mesh || !mesh->visible || !mesh->transform) {
            continue;
        }
        Vec3 center;
        InteractionCandidate cand;
        if (!computeFlatMeshCenter(mesh, center, &cand.half_extent)) {
            continue;
        }
        cand.index = static_cast<int>(i);
        cand.position = center;
        cand.radius = 0.0f;
        cand.revision = revision_;
        visit(cand);
    }
}

bool EntityComponentRegistry::activateInteractable(SceneData &scene,
                                                   const InteractionTarget &target,
                                                   double current_time_s) {
    if (target.index < 0 || target.revision != revision_ ||
        static_cast<size_t>(target.index) >= interactable_index_.size()) {
        return false;
    }
    const std::string &entity_id = interactable_index_[static_cast<size_t>(target.index)];
    auto *rec = findMutable(entity_id);
    if (!rec || !rec->interactable.enabled) {
        return false;
    }
    const auto *mesh = scene.getFlatNodeMesh(entity_id);
    if (!mesh || !mesh->visible) {
        return false;
    }
    if (current_time_s - rec->interactable.last_used_s < rec->interactable.cooldown_s) {
        return false;
    }
    rec->interactable.last_used_s = current_time_s;

    Event ev;
    ev.type = rec->interactable.event_name.empty() ? "interaction.use"
                                                   : rec->interactable.event_name;
    ev.target = entity_id;
    ev.position[0] = target.position.x;
    ev.position[1] = target.position.y;
    ev.position[2] = target.position.z;
    ev.value = 1.0f;
    ev.time_s = current_time_s;
    postEvent(std::move(ev));
    return true;
}

nlohmann::json EntityComponentRegistry::snapshot(std::string_view entity_filter) const {
    nlohmann::json out = nlohmann::json::object();
    nlohmann::json ents = nlohmann::json::object();
    for (const auto &entry : entities_) {
        if (!entity_filter.empty() && entry.first != entity_filter) {
            continue;
        }
        ents[entry.first] = serializeEntity(entry.second, true);
    }
    out["entities"] = std::move(ents);
    out["count"] = entities_.size();
    out["revision"] = revision_;
    return out;
}

nlohmann::json EntityComponentRegistry::toAuthoredJson() const {
    nlohmann::json ents = nlohmann::json::object();
    for (const auto &entry : entities_) {
        ents[entry.first] = serializeEntity(entry.second, false);
    }
    return ents;
}

EntityComponentRegistry &components() {
    static EntityComponentRegistry instance;
    return instance;
}

} // namespace Game
