// game.core world actions: entity spawn/despawn, animation graph parameters,
// audio signals, simulation forces/particles, climate and constraint motors.
//
// Every action here is a thin adapter over an existing rtapi / service call.
// No game concept lives in this file; it belongs to the engine core module
// ("game.core") and is registered from registerCoreGameModule().
//
// Threading: rule actions run on the main thread inside the frame step, the
// same place the other game.core actions touch the scene.
//
// msf.ignite (rtapi::msfIgnite) and weather.trigger_lightning
// (rtapi::triggerLightning) are one-shot services over the MSF thermal sources
// and the cloud lightning producer.
//
// scene.load / game.save / game.load go through Game/GameFlow.h: scene.load only
// records a request that the host loop consumes on a later frame (a rule must
// never destroy the scene it is running on).

#include "Game/GameModule.h"
#include "CameraSpot.h"
#include "Game/GameFlow.h"
#include "Game/GameNpc.h"
#include "Game/GameRules.h"
#include "Api/RtApiPhysics.h"
#include "Api/RtApiScatter.h"
#include "Api/RtApiFluid.h"
#include "Api/RtApiParticle.h"
#include "Api/RtApiWorld.h"
#include "Api/RtApiWorldEntities.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiAnimation.h"
#include "Api/SimOutcomeApi.h"
#include "Api/SimRuntimeApi.h"
#include "Api/RtApiBlueprint.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "RigidBodySystem.h"
#include "Audio/AudioService.h"
#include "scene_data.h"
#include "globals.h"
#include "LiveWorld/SceneSpawns.h"
#include "NpcBlast.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

namespace Game {

namespace {

bool nonEmptyString(const nlohmann::json &action, const char *key) {
    return action.contains(key) && action[key].is_string() &&
           !action[key].get_ref<const std::string &>().empty();
}

Vec3 toVec3(const nlohmann::json &v) {
    return Vec3(v[0].get<float>(), v[1].get<float>(), v[2].get<float>());
}

bool optionalScalar(const nlohmann::json &action, const char *key, double lo, double hi) {
    return !action.contains(key) || jsonScalar(action[key], lo, hi);
}

bool optionalVector(const nlohmann::json &action, const char *key) {
    return !action.contains(key) || jsonVector(action[key], 3, -1e7, 1e7);
}

bool vectorOrEventReference(const nlohmann::json &action, const char *key,
                            const char *reference) {
    if (!action.contains(key)) {
        return false;
    }
    const auto &value = action[key];
    return jsonVector(value, 3, -1e7, 1e7) ||
           (value.is_string() && value.get_ref<const std::string &>() == reference);
}

// "$target" resolves to the event's target, same convention as the other
// entity actions in game.core.
std::string resolveEntityName(const ActionContext &context, const std::string &raw) {
    return raw == "$target" ? context.command.event.target
           : raw == "$other" ? context.command.event.other
                             : raw;
}

// Runtime entity ledger: rules run inside a playtest session on the AUTHORED
// scene, so spawn/despawn must be undone when the session stops instead of
// leaving runtime debris (or a deleted authored object) in the user's project.
struct RuntimeEntityLedger {
    std::vector<std::string> spawned;          // created by entity.spawn
    struct Hidden { std::string name; bool was_visible; bool had_body; bool body_enabled; };
    std::vector<Hidden> despawned;             // hidden by entity.despawn
    bool fracture_broken = false;              // physics.break shattered a group
};

RuntimeEntityLedger &entityLedger() {
    static RuntimeEntityLedger ledger;
    return ledger;
}

RayTrophiSim::RigidBodyObject *findRigidObject(SceneData &scene, const std::string &name) {
    for (auto &rb : scene.rigid_bodies) {
        if (rb.source_name == name) return &rb;
    }
    return nullptr;
}

// The fracture group `name` belongs to: `name` is a shard (rigid body of a breakable
// group) or already the group name. Empty when it is neither.
std::string fractureGroupOf(const SceneData &scene, const std::string &name) {
    for (const auto &rb : scene.rigid_bodies) {
        if (rb.getBreakable() && rb.source_name == name) return rb.getFractureGroup();
    }
    for (const auto &rb : scene.rigid_bodies) {
        if (rb.getBreakable() && rb.getFractureGroup() == name) return name;
    }
    return {};
}

} // namespace

void restoreRuntimeEntities(SceneData &scene) {
    auto &ledger = entityLedger();
#ifndef RT_PLAYER
    for (auto it = ledger.spawned.rbegin(); it != ledger.spawned.rend(); ++it) {
        rtapi::deleteObject(*it); // already gone (despawned+deleted elsewhere) => ignored
    }
#endif
    for (auto it = ledger.despawned.rbegin(); it != ledger.despawned.rend(); ++it) {
        if (auto *mesh = scene.getFlatNodeMesh(it->name)) {
            mesh->visible = it->was_visible;
        }
        if (it->had_body) {
            if (auto *rb = findRigidObject(scene, it->name)) rb->enabled = it->body_enabled;
        }
    }
    if (ledger.fracture_broken) {
        // Shards that flew apart during play: bake the rest pose back, then make every
        // breakable group intact (static) again - the same pair the timeline rewind uses.
        if (scene.rigid_body_system) scene.rigid_body_system->resetRuntime(true);
        scene.resetFractureToIntact();
    }
    if (!ledger.spawned.empty() || !ledger.despawned.empty() || ledger.fracture_broken) {
        g_gpu_refit_pending = true;
    }
    ledger = RuntimeEntityLedger{};
}

void registerCoreWorldActions(const char *module, std::vector<ActionSpec> &actions) {
    const std::string kModule = module;

    actions.push_back({
        "npc.talk", kModule,
        [](nlohmann::json& a, std::string& error) {
            if (!jsonOnlyKeys(a, {"type", "target", "seconds", "pose"}, error)) {
                return false;
            }
            if (!nonEmptyString(a, "target") || !optionalScalar(a, "seconds", 0., 600.) ||
                (a.contains("pose") && a["pose"] != "talk" && a["pose"] != "point")) {
                error = "invalid_npc_talk";
                return false;
            }
            return true;
        },
        [](ActionContext& context, std::string& error) {
            const auto& a = context.command.action;
            return setNpcTalk(resolveEntityName(context, a["target"].get<std::string>()),
                              a.value("seconds", 4.f), a.value("pose", std::string("talk")), error);
        }});
    actions.push_back({
        "npc.move_to", kModule,
        [](nlohmann::json& a, std::string& error) {
            if (!jsonOnlyKeys(a, {"type", "target", "position"}, error)) {
                return false;
            }
            if (!nonEmptyString(a, "target") ||
                !vectorOrEventReference(a, "position", "$position")) {
                error = "invalid_npc_move_to";
                return false;
            }
            return true;
        },
        [](ActionContext& context, std::string& error) {
            const auto& a = context.command.action;
            const auto& at = context.command.event.position;
            return setNpcGoal(resolveEntityName(context, a["target"].get<std::string>()),
                              a["position"].is_string() ? Vec3(at[0], at[1], at[2])
                                                        : toVec3(a["position"]), error);
        }});
    actions.push_back({
        "npc.blast", kModule,
        [](nlohmann::json& a, std::string& error) {
            if (!jsonOnlyKeys(a, {"type", "position", "radius", "damage", "speed",
                                  "ignite_radius"}, error)) {
                return false;
            }
            if (!vectorOrEventReference(a, "position", "$position") ||
                !a.contains("radius") || !jsonScalar(a["radius"], .05, 250.) ||
                !a.contains("damage") || !jsonScalar(a["damage"], 0., 1.e6) ||
                !a.contains("speed") || !jsonScalar(a["speed"], 0., 20.) ||
                !optionalScalar(a, "ignite_radius", 0., a["radius"].get<double>())) {
                error = "invalid_npc_blast";
                return false;
            }
            return true;
        },
        [](ActionContext& context, std::string& error) {
            const auto& a = context.command.action;
            const auto& source = context.command.event;
            const Vec3 origin = a["position"].is_string()
                ? Vec3(source.position[0], source.position[1], source.position[2])
                : toVec3(a["position"]);
            if (!std::isfinite(origin.length_squared())) {
                error = "invalid_npc_blast_origin";
                return false;
            }
            const float radius = a["radius"].get<float>();
            const float ignite = a.value("ignite_radius", 0.f);
            components().visitNpcAgents([&](const EntityRecord& rec) {
                if (!rec.health.enabled || rec.health.dead ||
                    source.time_s < rec.health.invulnerable_until_s) {
                    return;
                }
                const auto& id = rec.entity_id;
                const auto& geo = resolveCachedNpcGeometry(context.scene, id,
                                                           rec.npc_agent.character);
                if (geo.meshes.empty()) {
                    return;
                }
                const auto matrix = geo.meshes.front()->transform->getFinal();
                const Vec3 feet = matrix.transform_point(geo.local_foot);
                const float height = rec.npc_agent.agent_height > 0.f
                    ? rec.npc_agent.agent_height : geo.mesh_height;
                const Vec3 chest = feet + Vec3(0.f, height * .62f, 0.f);
                const Vec3 delta = chest - origin;
                const float distance = delta.length();
                if (!(distance < radius)) {
                    return;
                }
                const float strength = 1.f - distance / radius;
                const float speed = strength * a["speed"].get<float>();
                const float damage = strength * a["damage"].get<float>();
                const float horizontal = std::hypot(delta.x, delta.z);
                const Vec3 dir = horizontal > .001f
                    ? Vec3(delta.x, 0.f, delta.z) / horizontal : Vec3(0.f, 0.f, 1.f);
                if (speed > .15f) {
                    auto& flight = NpcBlast::flights[id];
                    flight.velocity = dir * speed;
                    flight.velocity.y = (std::min)(3.6f, speed * .43f);
                    flight.elapsed = 0.f;
                }
                std::vector<Event> events;
                if (damage > 0.f) {
                    std::string ignored;
                    components().applyDamage(id, damage, source.time_s, events, ignored);
                }
                if (distance < ignite) {
                    Event fire;
                    fire.type = "npc.ignited";
                    fire.target = id;
                    fire.time_s = source.time_s;
                    fire.value = strength;
                    events.push_back(std::move(fire));
                }
                for (auto& event : events) {
                    event.position[0] = chest.x;
                    event.position[1] = chest.y;
                    event.position[2] = chest.z;
                    event.normal[0] = -dir.x;
                    event.normal[1] = 0.f;
                    event.normal[2] = -dir.z;
                    postEvent(std::move(event));
                }
            });
            return true;
        }});

    actions.push_back({
        "light.camera_spot", kModule,
        [](nlohmann::json& action, std::string& error) {
            if (!jsonOnlyKeys(action, {"type", "light", "mode", "offset", "focus_m",
                                       "intensity"}, error)) {
                return false;
            }
            if (!nonEmptyString(action, "light") || !nonEmptyString(action, "mode") ||
                (action["mode"] != "toggle" && action["mode"] != "on" &&
                 action["mode"] != "off") ||
                (action.contains("offset") && !jsonVector(action["offset"], 3, -0.5, 0.5)) ||
                !optionalScalar(action, "focus_m", 1.0, 100.0) ||
                !optionalScalar(action, "intensity", 0.01, 1.e6)) {
                error = "invalid_camera_spot";
                return false;
            }
            return true;
        },
        [](ActionContext& context, std::string& error) {
            const auto& action = context.command.action;
            const Vec3 offset = action.contains("offset") ? toVec3(action["offset"]) : Vec3(0.0f);
            return CameraSpot::apply(context.scene, action.at("light").get<std::string>(),
                                     action.at("mode").get<std::string>(), offset,
                                     action.value("focus_m", 5.0f),
                                     action.value("intensity", 24.0f), error);
        }});

    // ---- entity.spawn -------------------------------------------------------
    // `source` copies a scene object through world.spawn, in Studio and in the Player. `prefab`
    // instantiates a library prefab, in Studio only. Prefab mesh names are fixed by the prefab
    // document, so `name` and `position` are forwarded as prefab PARAMETERS
    // (name, position_x/y/z): a prefab that does not declare them rejects the
    // call with an "unknown argument" error instead of silently ignoring it.
    actions.push_back(
        {"entity.spawn", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (action.contains("source")) {
                 if (!jsonOnlyKeys(action, {"type", "source", "position", "rotation_deg", "scale",
                                            "collision", "rigid_body"}, error)) {
                     return false;
                 }
                 if (!nonEmptyString(action, "source") || !action.contains("position") ||
                     !optionalVector(action, "position") || !optionalVector(action, "rotation_deg") ||
                     !optionalVector(action, "scale")) {
                     error = "entity_spawn_requires_source_and_position";
                     return false;
                 }
                 for (const char *flag : {"collision", "rigid_body"}) {
                     if (action.contains(flag) && !action[flag].is_boolean()) {
                         error = std::string("entity_spawn_must_be_boolean: ") + flag;
                         return false;
                     }
                 }
                 return true;
             }
             if (!jsonOnlyKeys(action, {"type", "prefab", "name", "position", "params"}, error)) {
                 return false;
             }
             if (!nonEmptyString(action, "prefab")) {
                 error = "entity_spawn_requires_prefab";
                 return false;
             }
             if (action.contains("name") && !action["name"].is_string()) {
                 error = "entity_spawn_invalid_name";
                 return false;
             }
             if (!optionalVector(action, "position")) {
                 error = "entity_spawn_invalid_position";
                 return false;
             }
             if (action.contains("params")) {
                 if (!action["params"].is_object()) {
                     error = "entity_spawn_params_must_be_object";
                     return false;
                 }
                 for (const auto &item : action["params"].items()) {
                     if (item.value().is_structured() || item.value().is_null()) {
                         error = "entity_spawn_params_must_be_scalar: " + item.key();
                         return false;
                     }
                 }
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             if (context.command.action.contains("source")) {
                 nlohmann::json item = context.command.action;
                 item.erase("type");
                 item["at"] = item["position"];
                 item.erase("position");
                 nlohmann::json output;
                 // The playtest snapshot removes these objects when the session stops.
                 const auto result = rtapi::worldSpawn(
                     {{"items", nlohmann::json::array({std::move(item)})}}, output);
                 if (!result.ok) error = result.error;
                 return result.ok;
             }
#ifdef RT_PLAYER
             error = "entity.spawn unavailable in Player (prefab library is Studio authoring)";
             return false;
#else
             const auto &a = context.command.action;
             nlohmann::json arguments =
                 a.contains("params") ? a["params"] : nlohmann::json::object();
             if (a.contains("name")) {
                 arguments["name"] = a["name"];
             }
             if (a.contains("position")) {
                 arguments["position_x"] = a["position"][0];
                 arguments["position_y"] = a["position"][1];
                 arguments["position_z"] = a["position"][2];
             }
             nlohmann::json output;
             const auto result = rtapi::instantiatePrefab(nlohmann::json(nullptr), a["prefab"],
                                                          arguments, output);
             if (!result.ok) {
                 error = result.error;
                 return false;
             }
             if (output.contains("created") && output["created"].is_array()) {
                 for (const auto &created : output["created"]) {
                     if (created.is_string()) {
                         entityLedger().spawned.push_back(created.get<std::string>());
                     }
                 }
             }
             return true;
#endif
         }});

    // ---- entity.despawn -----------------------------------------------------
    actions.push_back(
        {"entity.despawn", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "entity"}, error)) {
                 return false;
             }
             if (!nonEmptyString(action, "entity")) {
                 error = "entity_despawn_requires_entity";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const std::string name = resolveEntityName(
                 context, context.command.action["entity"].get<std::string>());
             if (const auto *born = LiveWorld::sceneSpawns().registry().findNode(name)) {
                 const LiveWorld::SpawnHandle handle = born->handle;
                 LiveWorld::despawnFromScene(context.scene, {&handle, 1});
                 return true;
             }
             // Session-scoped: hide the object and take its rigid body out of the
             // world; restoreRuntimeEntities() brings both back when the playtest
             // stops. Deleting would destroy authored content (and an undo entry
             // per despawn would flood the history).
             auto *mesh = context.scene.getFlatNodeMesh(name);
             if (!mesh) {
                 error = "entity_not_found: " + name;
                 return false;
             }
             RuntimeEntityLedger::Hidden record{name, mesh->visible, false, false};
             if (auto *rb = findRigidObject(context.scene, name)) {
                 record.had_body = true;
                 record.body_enabled = rb->enabled;
                 if (context.scene.rigid_body_system) {
                     context.scene.rigid_body_system->destroyBodyForNode(name);
                 }
                 rb->enabled = false;
             }
             mesh->visible = false;
             g_gpu_refit_pending = true;
             entityLedger().despawned.push_back(std::move(record));
             return true;
         }});

    // ---- physics.break ------------------------------------------------------
    // Shatters a PRE-CUT fracture group (rigid shards made by physics.fracture_object +
    // physics.make_fracture_group, saved with the project). `entity` may be any shard
    // (e.g. "$target" of a hit) or the group name; shards fly outward from `position`
    // (default: the group's centre) at `speed` m/s, or at impulse/mass for `impulse`
    // (N*s). require_group false skips entities that are not fracture members instead
    // of failing the rule (a shot hits walls and glass alike).
    actions.push_back(
        {"physics.break", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "entity", "group", "position", "speed", "impulse",
                                        "require_group"},
                               error)) {
                 return false;
             }
             const bool has_entity = action.contains("entity");
             const bool has_group = action.contains("group");
             if (has_entity == has_group ||
                 !nonEmptyString(action, has_entity ? "entity" : "group")) {
                 error = "physics_break_requires_entity_or_group";
                 return false;
             }
             if (action.contains("position") &&
                 !vectorOrEventReference(action, "position", "$position")) {
                 error = "physics_break_invalid_position";
                 return false;
             }
             if (action.contains("speed") && action.contains("impulse")) {
                 error = "physics_break_speed_xor_impulse";
                 return false;
             }
             if (!optionalScalar(action, "speed", 0.0, 1e4) ||
                 !optionalScalar(action, "impulse", 0.0, 1e6)) {
                 error = "physics_break_invalid_speed_or_impulse";
                 return false;
             }
             if (action.contains("require_group") && !action["require_group"].is_boolean()) {
                 error = "physics_break_invalid_require_group";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const Event &event = context.command.event;
             SceneData &scene = context.scene;
             const std::string subject = resolveEntityName(
                 context, a.contains("entity") ? a["entity"].get<std::string>()
                                               : a["group"].get<std::string>());
             const std::string group = fractureGroupOf(scene, subject);
             if (group.empty()) {
                 if (!a.value("require_group", true)) return true;
                 error = "fracture_group_not_found: " + subject;
                 return false;
             }
             Vec3 centroid(0.0f);
             int intact = 0;
             for (const auto &rb : scene.rigid_bodies) {
                 if (rb.getBreakable() && !rb.broken && rb.getFractureGroup() == group) {
                     centroid += scene.nodeWorldCenter(rb.source_name);
                     ++intact;
                 }
             }
             if (intact == 0) return true; // already broken: breaking again is a no-op
             centroid = centroid * (1.0f / static_cast<float>(intact));
             Vec3 point = centroid;
             if (a.contains("position")) {
                 point = a["position"].is_string()
                             ? Vec3(event.position[0], event.position[1], event.position[2])
                             : toVec3(a["position"]);
             }
             float speed = a.value("speed", 6.0f);
             if (a.contains("impulse")) {
                 const float mass = scene.fractureGroupMass(group);
                 speed = a["impulse"].get<float>() / (mass > 0.0f ? mass : 1.0f);
             }
             scene.breakFractureGroup(group, point, Vec3(0.0f), speed);
             entityLedger().fracture_broken = true;
             Event broken;
             broken.type = "fracture.broken";
             broken.target = group;
             broken.position[0] = point.x;
             broken.position[1] = point.y;
             broken.position[2] = point.z;
             broken.value = speed;
             broken.time_s = event.time_s;
             postEvent(std::move(broken));
             return true;
         }});

    // ---- anim.set_param / anim.trigger -------------------------------------
    actions.push_back(
        {"anim.set_param", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "character", "name", "value"}, error)) {
                 return false;
             }
             if (!nonEmptyString(action, "character") || !nonEmptyString(action, "name")) {
                 error = "anim_set_param_requires_character_and_name";
                 return false;
             }
             if (!action.contains("value") ||
                 !(action["value"].is_boolean() || jsonScalar(action["value"], -1e9, 1e9))) {
                 error = "anim_set_param_value_must_be_number_or_bool";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const std::string character =
                 resolveEntityName(context, a["character"].get<std::string>());
             const std::string &name = a["name"].get_ref<const std::string &>();
             const auto result = a["value"].is_boolean()
                 ? rtapi::setAnimGraphBool(character, name, a["value"].get<bool>())
                 : rtapi::setAnimGraphFloat(character, name, a["value"].get<float>());
             if (!result.ok) {
                 error = result.error;
                 return false;
             }
             return true;
         }});

    actions.push_back(
        {"anim.trigger", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "character", "name"}, error)) {
                 return false;
             }
             if (!nonEmptyString(action, "character") || !nonEmptyString(action, "name")) {
                 error = "anim_trigger_requires_character_and_name";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const auto result = rtapi::triggerAnimGraphParam(
                 resolveEntityName(context, a["character"].get<std::string>()),
                 a["name"].get<std::string>());
             if (!result.ok) {
                 error = result.error;
                 return false;
             }
             return true;
         }});

    // ---- audio.signal -------------------------------------------------------
    // Publishes a continuous-control signal to the audio reaction layer
    // (AudioService "signal_set"), which drives reactions whose driver is
    // "signal" with the same key.
    actions.push_back(
        {"audio.signal", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "key", "value", "ttl_seconds", "position"},
                               error)) {
                 return false;
             }
             if (!nonEmptyString(action, "key") ||
                 action["key"].get_ref<const std::string &>().size() > 256) {
                 error = "audio_signal_requires_key";
                 return false;
             }
             if (!action.contains("value") || !jsonScalar(action["value"], 0, 1e9)) {
                 error = "audio_signal_requires_value";
                 return false;
             }
             if (!optionalScalar(action, "ttl_seconds", 0, 3600) ||
                 !optionalVector(action, "position")) {
                 error = "audio_signal_invalid_ttl_or_position";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             try {
                 if (!context.scene.audio) {
                     error = "audio_service_unavailable";
                     return false;
                 }
                 nlohmann::json params = {{"key", a["key"]}, {"value", a["value"]}};
                 if (a.contains("ttl_seconds")) {
                     params["ttl_seconds"] = a["ttl_seconds"];
                 }
                 if (a.contains("position")) {
                     params["position"] = a["position"];
                 }
                 const auto result = context.scene.audio->invoke("signal_set", params);
                 if (result.contains("__error") || result.contains("error")) {
                     error = result.dump();
                     return false;
                 }
                 return true;
             } catch (const std::exception &exception) {
                 error = exception.what();
                 return false;
             }
         }});

    // ---- sim.set_force_field -----------------------------------------------
    actions.push_back(
        {"sim.set_force_field", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "field", "enabled", "strength", "position",
                                        "direction", "falloff_radius", "inner_radius"},
                               error)) {
                 return false;
             }
             if (!nonEmptyString(action, "field")) {
                 error = "sim_set_force_field_requires_field";
                 return false;
             }
             if (action.contains("enabled") && !action["enabled"].is_boolean()) {
                 error = "sim_set_force_field_invalid_enabled";
                 return false;
             }
             if (!optionalScalar(action, "strength", -1e6, 1e6) ||
                 !optionalScalar(action, "falloff_radius", 0, 1e6) ||
                 !optionalScalar(action, "inner_radius", 0, 1e6) ||
                 !optionalVector(action, "position") || !optionalVector(action, "direction")) {
                 error = "sim_set_force_field_invalid_value";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             const std::string id = a["field"].get<std::string>();
             rtapi::ForceFieldInfo info;
             auto result = rtapi::getForceField(id, info);
             if (!result.ok) {
                 error = result.error;
                 return false;
             }
             if (a.contains("enabled")) info.enabled = a["enabled"].get<bool>();
             if (a.contains("strength")) info.strength = a["strength"].get<float>();
             if (a.contains("falloff_radius")) info.falloff_radius = a["falloff_radius"].get<float>();
             if (a.contains("inner_radius")) info.inner_radius = a["inner_radius"].get<float>();
             if (a.contains("position")) info.position = toVec3(a["position"]);
             if (a.contains("direction")) info.direction = toVec3(a["direction"]);
             result = rtapi::updateForceField(id, info);
             if (!result.ok) {
                 error = result.error;
                 return false;
             }
             return true;
         }});

    // ---- sim.domain_wake / sim.domain_sleep ---------------------------------
    // Domain scheduler requests (Physics/SimDomainScheduler.h), by domain name.
    for (const char *type : {"sim.domain_wake", "sim.domain_sleep"}) {
        const bool wake = std::string(type) == "sim.domain_wake";
        actions.push_back(
            {type, kModule,
             [](nlohmann::json &action, std::string &error) {
                 if (!jsonOnlyKeys(action, {"type", "domain"}, error)) {
                     return false;
                 }
                 if (!nonEmptyString(action, "domain")) {
                     error = "sim_domain_request_requires_domain";
                     return false;
                 }
                 return true;
             },
             [wake](ActionContext &context, std::string &error) {
                 const std::string domain = context.command.action["domain"].get<std::string>();
                 nlohmann::json ignored;
                 return wake ? rtapi::simDomainWake(domain, ignored, error)
                             : rtapi::simDomainSleep(domain, ignored, error);
             }});
    }

    // ---- sim.domain_commit_outcome ------------------------------------------
    // Bake a simulation domain's live state into a static TriangleMesh and
    // optionally retire the domain (G4).
    actions.push_back(
        {"sim.domain_commit_outcome", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "domain", "object_name", "replace_existing",
                                        "retire_domain", "clear_particles"},
                               error)) {
                 return false;
             }
             if (!nonEmptyString(action, "domain")) {
                 error = "sim_domain_commit_outcome_requires_domain";
                 return false;
             }
             for (const char *flag : {"replace_existing", "retire_domain", "clear_particles"}) {
                 if (action.contains(flag) && !action[flag].is_boolean()) {
                     error = std::string("sim_domain_commit_outcome_") + flag + "_must_be_bool";
                     return false;
                 }
             }
             if (action.contains("object_name") && !action["object_name"].is_string()) {
                 error = "sim_domain_commit_outcome_object_name_must_be_string";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             nlohmann::json req = {{"domain", context.command.action["domain"]}};
             for (const char *k : {"object_name", "replace_existing", "retire_domain",
                                   "clear_particles"}) {
                 if (context.command.action.contains(k)) {
                     req[k] = context.command.action[k];
                 }
             }
             nlohmann::json ignored;
             return rtapi::simDomainCommitOutcome(req, ignored, error);
         }});

    // ---- sim.emit_burst -----------------------------------------------------
    // Injects `count` particles through rtapi::spawnParticle (the emitters'
    // own burst_count is one-shot and must not be re-armed from outside).
    actions.push_back(
        {"sim.emit_burst", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "system", "position", "direction", "count",
                                        "speed", "spread", "lifetime_s", "mass", "size",
                                        "normal_offset"},
                               error)) {
                 return false;
             }
             if (!vectorOrEventReference(action, "position", "$position")) {
                 error = "sim_emit_burst_requires_position";
                 return false;
             }
             if (action.contains("system") && !action["system"].is_string()) {
                 error = "sim_emit_burst_invalid_system";
                 return false;
             }
             if ((action.contains("direction") &&
                  !vectorOrEventReference(action, "direction", "$normal")) ||
                 (action.contains("normal_offset") &&
                  (!jsonScalar(action["normal_offset"], 0.0, 10.0) ||
                   !action["position"].is_string() ||
                   action["position"].get_ref<const std::string &>() != "$position")) ||
                 !optionalScalar(action, "count", 1, 512) ||
                 !optionalScalar(action, "speed", 0, 1e4) ||
                 !optionalScalar(action, "spread", 0, 10) ||
                 !optionalScalar(action, "lifetime_s", 0.01, 3600) ||
                 !optionalScalar(action, "mass", 1e-6, 1e6) ||
                 !optionalScalar(action, "size", 1e-4, 100)) {
                 error = "sim_emit_burst_invalid_value";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             rtapi::ParticleSystemRef system;
             if (a.contains("system")) {
                 system.index_or_name = a["system"].get<std::string>();
             }
             Vec3 origin;
             if (a["position"].is_string()) {
                 origin = Vec3(context.command.event.position[0],
                               context.command.event.position[1],
                               context.command.event.position[2]);
                 if (a.contains("normal_offset")) {
                     const Vec3 normal(context.command.event.normal[0],
                                       context.command.event.normal[1],
                                       context.command.event.normal[2]);
                     const float normal_length = normal.length();
                     if (!(normal_length > 1e-6f)) {
                         error = "sim_emit_burst_zero_event_normal";
                         return false;
                     }
                     origin += normal * (a["normal_offset"].get<float>() / normal_length);
                 }
             } else {
                 origin = toVec3(a["position"]);
             }
             float dx = 0.0f, dy = 1.0f, dz = 0.0f;
             if (a.contains("direction")) {
                 if (a["direction"].is_string()) {
                     dx = context.command.event.normal[0];
                     dy = context.command.event.normal[1];
                     dz = context.command.event.normal[2];
                 } else {
                     dx = a["direction"][0].get<float>();
                     dy = a["direction"][1].get<float>();
                     dz = a["direction"][2].get<float>();
                 }
             }
             const float length = std::sqrt(dx * dx + dy * dy + dz * dz);
             if (!(length > 1e-6f)) {
                 error = "sim_emit_burst_zero_direction";
                 return false;
             }
             dx /= length; dy /= length; dz /= length;
             const int count = a.contains("count") ? static_cast<int>(a["count"].get<double>()) : 16;
             const float speed = a.value("speed", 2.0f);
             const float spread = a.value("spread", 0.35f);
             const float lifetime = a.value("lifetime_s", 4.0f);
             const float mass = a.value("mass", 1.0f);
             const float size = a.value("size", 0.05f);
             std::mt19937 rng(static_cast<std::uint32_t>(count * 2654435761u));
             std::uniform_real_distribution<float> jitter(-1.0f, 1.0f);
             for (int i = 0; i < count; ++i) {
                 float vx = dx + jitter(rng) * spread;
                 float vy = dy + jitter(rng) * spread;
                 float vz = dz + jitter(rng) * spread;
                 const float vl = std::sqrt(vx * vx + vy * vy + vz * vz);
                 if (vl > 1e-6f) {
                     vx /= vl; vy /= vl; vz /= vl;
                 }
                 int index = -1;
                 const auto result = rtapi::spawnParticle(
                     origin, Vec3(vx * speed, vy * speed, vz * speed), lifetime, mass, size,
                     index, system);
                 if (!result.ok) {
                     error = result.error;
                     return false;
                 }
             }
             return true;
         }});

    // ---- weather.set_climate ------------------------------------------------
    actions.push_back(
        {"weather.set_climate", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "surface_temperature_k", "lapse_rate_k_per_m",
                                        "surface_relative_humidity", "surface_pressure_pa",
                                        "wind_direction", "wind_speed_mps", "instability"},
                               error)) {
                 return false;
             }
             if (action.size() <= 1) {
                 error = "weather_set_climate_requires_a_field";
                 return false;
             }
             if (!optionalScalar(action, "surface_temperature_k", 150, 400) ||
                 !optionalScalar(action, "lapse_rate_k_per_m", -0.1, 0.1) ||
                 !optionalScalar(action, "surface_relative_humidity", 0, 1) ||
                 !optionalScalar(action, "surface_pressure_pa", 1000, 200000) ||
                 !optionalScalar(action, "wind_speed_mps", 0, 200) ||
                 !optionalScalar(action, "instability", 0, 1) ||
                 !optionalVector(action, "wind_direction")) {
                 error = "weather_set_climate_invalid_value";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             float temperature = 0, lapse = 0, humidity = 0, pressure = 0, wind_speed = 0,
                   instability = 0;
             Vec3 wind_direction;
             rtapi::WorldClimateUpdate update;
             if (a.contains("surface_temperature_k")) {
                 temperature = a["surface_temperature_k"].get<float>();
                 update.surface_temperature_k = &temperature;
             }
             if (a.contains("lapse_rate_k_per_m")) {
                 lapse = a["lapse_rate_k_per_m"].get<float>();
                 update.lapse_rate_k_per_m = &lapse;
             }
             if (a.contains("surface_relative_humidity")) {
                 humidity = a["surface_relative_humidity"].get<float>();
                 update.surface_relative_humidity = &humidity;
             }
             if (a.contains("surface_pressure_pa")) {
                 pressure = a["surface_pressure_pa"].get<float>();
                 update.surface_pressure_pa = &pressure;
             }
             if (a.contains("wind_direction")) {
                 wind_direction = toVec3(a["wind_direction"]);
                 update.wind_direction = &wind_direction;
             }
             if (a.contains("wind_speed_mps")) {
                 wind_speed = a["wind_speed_mps"].get<float>();
                 update.wind_speed_mps = &wind_speed;
             }
             if (a.contains("instability")) {
                 instability = a["instability"].get<float>();
                 update.instability = &instability;
             }
             const auto result = rtapi::updateWorldClimate(update);
             if (!result.ok) {
                 error = result.error;
                 return false;
             }
             return true;
         }});

    // ---- msf.ignite ----------------------------------------------------------
    // One-shot ignition: a short Thermal pulse on the surfaces near `position`
    // (radius required: ignition is a coverage condition) or on the whole
    // object named by `entity`.
    actions.push_back(
        {"msf.ignite", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "position", "entity", "radius", "delta_kelvin",
                                        "duration_s"},
                               error)) {
                 return false;
             }
             const bool hasPosition = action.contains("position");
             const bool hasEntity = action.contains("entity");
             if (hasPosition == hasEntity) {
                 error = "msf_ignite_requires_exactly_one_of_position_or_entity";
                 return false;
             }
             if (hasEntity && !nonEmptyString(action, "entity")) {
                 error = "msf_ignite_invalid_entity";
                 return false;
             }
             if (hasPosition && !optionalVector(action, "position")) {
                 error = "msf_ignite_invalid_position";
                 return false;
             }
             if (!optionalScalar(action, "radius", 0, 1e4) ||
                 !optionalScalar(action, "delta_kelvin", 1, 5000) ||
                 !optionalScalar(action, "duration_s", 0.01, 600)) {
                 error = "msf_ignite_invalid_value";
                 return false;
             }
             if (hasPosition && !(action.contains("radius") && action["radius"].is_number() &&
                                  action["radius"].get<double>() > 0.0)) {
                 error = "msf_ignite_position_requires_positive_radius";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             rtapi::MsfIgniteRequest request;
             if (a.contains("position")) {
                 request.has_position = true;
                 request.position = toVec3(a["position"]);
             }
             if (a.contains("entity")) request.entity = a["entity"].get<std::string>();
             if (a.contains("radius")) request.radius = a["radius"].get<float>();
             if (a.contains("delta_kelvin")) request.delta_kelvin = a["delta_kelvin"].get<float>();
             if (a.contains("duration_s")) request.duration_s = a["duration_s"].get<float>();
             rtapi::MsfIgniteInfo info;
             const auto result = rtapi::msfIgnite(request, info);
             if (!result.ok) {
                 error = result.error;
                 return false;
             }
             return true;
         }});

    // ---- weather.trigger_lightning ------------------------------------------
    // One flash at the current cloud time. `position` aims a ground strike
    // (x, z used); `intensity` multiplies lightning.intensity.
    actions.push_back(
        {"weather.trigger_lightning", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "position", "intensity"}, error)) {
                 return false;
             }
             if (!optionalVector(action, "position") ||
                 !optionalScalar(action, "intensity", 0.001, 1000)) {
                 error = "weather_trigger_lightning_invalid_value";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             rtapi::LightningStrikeRequest request;
             if (a.contains("position")) {
                 request.has_position = true;
                 request.position = toVec3(a["position"]);
             }
             if (a.contains("intensity")) request.intensity = a["intensity"].get<float>();
             rtapi::LightningStrikeInfo info;
             const auto result = rtapi::triggerLightning(request, info);
             if (!result.ok) {
                 error = result.error;
                 return false;
             }
             return true;
         }});

    // ---- physics.set_constraint_motor --------------------------------------
    // Depends on RigidBodySystem::setConstraintMotor(id, mode, target, error),
    // being added by another agent; this file compiles once it exists.
    actions.push_back(
        {"physics.set_constraint_motor", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "constraint", "mode", "target"}, error)) {
                 return false;
             }
             if (!nonEmptyString(action, "constraint")) {
                 error = "constraint_motor_requires_constraint";
                 return false;
             }
             if (!action.contains("mode") || !action["mode"].is_string()) {
                 error = "constraint_motor_requires_mode";
                 return false;
             }
             const std::string &mode = action["mode"].get_ref<const std::string &>();
             if (mode != "off" && mode != "velocity" && mode != "position") {
                 error = "constraint_motor_invalid_mode: " + mode;
                 return false;
             }
             if (mode != "off" &&
                 (!action.contains("target") || !jsonScalar(action["target"], -1e6, 1e6))) {
                 error = "constraint_motor_requires_target";
                 return false;
             }
             if (mode == "off" && !optionalScalar(action, "target", -1e6, 1e6)) {
                 error = "constraint_motor_invalid_target";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             if (!context.scene.rigid_body_system) {
                 error = "rigid_body_system_unavailable";
                 return false;
             }
             using Mode = RayTrophiSim::JoltIntegration::JoltMotorMode;
             const std::string &mode_name = a["mode"].get_ref<const std::string &>();
             const Mode mode = mode_name == "velocity"   ? Mode::Velocity
                               : mode_name == "position" ? Mode::Position
                                                         : Mode::Off;
             const float target = a.contains("target") ? a["target"].get<float>() : 0.0f;
             return context.scene.rigid_body_system->setConstraintMotor(
                 a["constraint"].get<std::string>(), mode, target, error);
         }});

    // ---- scene.load ---------------------------------------------------------
    // Level transition. Records a request; the Player loads it on a later frame
    // and keeps the Blackboard persistent scope. Studio only reports it.
    actions.push_back(
        {"scene.load", kModule,
         [](nlohmann::json &action, std::string &error) {
             if (!jsonOnlyKeys(action, {"type", "path", "spawn"}, error)) {
                 return false;
             }
             if (!nonEmptyString(action, "path")) {
                 error = "scene_load_requires_path";
                 return false;
             }
             if (action.contains("spawn") && !action["spawn"].is_null() &&
                 !jsonVector(action["spawn"], 3, -1e7, 1e7)) {
                 error = "scene_load_invalid_spawn";
                 return false;
             }
             return true;
         },
         [](ActionContext &context, std::string &error) {
             const auto &a = context.command.action;
             nlohmann::json output;
             return requestSceneLoad(a["path"].get<std::string>(),
                                     a.contains("spawn") ? a["spawn"] : nlohmann::json(),
                                     output, error);
         }});

    // ---- game.save / game.load ---------------------------------------------
    // Progress slots (Blackboard persistent scope + scene path), separate from
    // the project file.
    for (const char *type : {"game.save", "game.load"}) {
        const bool saving = std::string(type) == "game.save";
        actions.push_back(
            {type, kModule,
             [saving](nlohmann::json &action, std::string &error) {
                 if (!jsonOnlyKeys(action, {"type", "slot"}, error)) {
                     return false;
                 }
                 if (!nonEmptyString(action, "slot") ||
                     !validSlotName(action["slot"].get<std::string>())) {
                     error = saving ? "game_save_invalid_slot" : "game_load_invalid_slot";
                     return false;
                 }
                 return true;
             },
             [saving](ActionContext &context, std::string &error) {
                 nlohmann::json output;
                 const std::string slot = context.command.action["slot"].get<std::string>();
                 return saving ? saveProgress(slot, output, error)
                               : loadProgress(slot, output, error);
             }});
    }
}

} // namespace Game
