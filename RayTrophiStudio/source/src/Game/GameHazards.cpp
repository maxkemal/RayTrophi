// Hazard zones (module "game.hazards"). See Game/GameHazards.h.

#include "Game/GameHazards.h"

#include "AABB.h"
#include "Core/PlayerCharacterController.h"
#include "Game/GameComponents.h"
#include "Game/GameEvents.h"
#include "Game/GameModule.h"
#include "Game/GameNpc.h"
#include "Game/GameRules.h"
#include "Game/GameRuntime.h"
#include "Matrix4x4.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "Vec3.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace Game {

// Defined in GameRuntime.cpp; declared here so GameHazards does not depend on GameCombat.h.
double runtimeClockSeconds();

namespace {

constexpr const char *kModule = "game.hazards";
constexpr std::size_t kMaxHazards = 256;

// The Player never sets playtest().active: it is always a live game. Studio is live only
// during a playtest.
bool liveSession() {
#ifdef RT_PLAYER
    return true;
#else
    return playtestActive();
#endif
}

struct Occupant {
    float elapsed_s = 0.0f;
    Vec3 last_position{0.0f};
};

struct HazardZone {
    std::string id;
    std::string shape = "box"; // "box" | "sphere" | "object"
    std::string object;
    Vec3 center{0.0f};
    bool has_center = false;
    Vec3 half_extents{1.0f, 1.0f, 1.0f};
    bool has_half_extents = false;
    float radius = 1.0f;
    float damage_per_second = 10.0f;
    float tick_interval_s = 0.5f;
    bool enabled = true;
    bool authored_enabled = true;
    bool pre_playtest_enabled = true;
    bool has_pre_playtest_enabled = false;
    std::string affects = "player"; // "player" | "npc" | "all"
    std::string tag_filter;
    std::map<std::string, Occupant> occupants;
    std::uint64_t ticks_applied = 0;
    double damage_dealt = 0.0;
};

struct State {
    std::vector<HazardZone> zones;
};

State &state() {
    static State value;
    return value;
}

HazardZone *findZone(const std::string &id) {
    for (auto &zone : state().zones) {
        if (zone.id == id) {
            return &zone;
        }
    }
    return nullptr;
}

nlohmann::json vec3Json(const Vec3 &v) {
    return nlohmann::json::array({v.x, v.y, v.z});
}

Vec3 readVec3(const nlohmann::json &arr) {
    return Vec3(arr[0].get<float>(), arr[1].get<float>(), arr[2].get<float>());
}

bool validHazardKey(const std::string &key) {
    return key == "id" || key == "shape" || key == "object" || key == "center" ||
           key == "half_extents" || key == "radius" || key == "damage_per_second" ||
           key == "tick_interval_s" || key == "enabled" || key == "affects" ||
           key == "tag_filter";
}

bool parseHazardEntry(const nlohmann::json &entry, std::size_t index, HazardZone &out,
                      std::string &error) {
    const std::string prefix = "hazards[" + std::to_string(index) + "]";
    if (!entry.is_object()) {
        error = prefix + " must be an object";
        return false;
    }
    for (auto it = entry.begin(); it != entry.end(); ++it) {
        if (!validHazardKey(it.key())) {
            error = prefix + ": unknown field '" + it.key() + "'";
            return false;
        }
    }
    if (!entry.contains("id") || !entry["id"].is_string()) {
        error = prefix + ": id must be a non-empty string";
        return false;
    }
    out.id = entry["id"].get<std::string>();
    if (out.id.empty() || out.id.size() > 128) {
        error = prefix + ": id must be 1..128 characters";
        return false;
    }
    if (entry.contains("shape")) {
        if (!entry["shape"].is_string()) {
            error = prefix + ": shape must be a string";
            return false;
        }
        out.shape = entry["shape"].get<std::string>();
        if (out.shape != "box" && out.shape != "sphere" && out.shape != "object") {
            error = prefix + ": shape must be box, sphere or object";
            return false;
        }
    }
    if (entry.contains("object")) {
        if (!entry["object"].is_string()) {
            error = prefix + ": object must be a string";
            return false;
        }
        out.object = entry["object"].get<std::string>();
        if (out.shape == "object" && out.object.empty()) {
            error = prefix + ": object shape requires non-empty object";
            return false;
        }
    } else if (out.shape == "object") {
        error = prefix + ": object shape requires object";
        return false;
    }
    if (entry.contains("center")) {
        if (!jsonVector(entry["center"], 3, -1e6, 1e6)) {
            error = prefix + ": center must be [x, y, z]";
            return false;
        }
        out.center = readVec3(entry["center"]);
        out.has_center = true;
    }
    if (entry.contains("half_extents")) {
        const double min_extent = out.shape == "object" ? 0.0 : 1e-4;
        if (!jsonVector(entry["half_extents"], 3, min_extent, 1e6)) {
            error = prefix + ": half_extents components must be positive";
            return false;
        }
        out.half_extents = readVec3(entry["half_extents"]);
        out.has_half_extents = true;
    } else if (out.shape == "object") {
        out.half_extents = Vec3(0.0f);
    }
    if (entry.contains("radius")) {
        if (!jsonScalar(entry["radius"], 1e-4, 1e6)) {
            error = prefix + ": radius must be > 0";
            return false;
        }
        out.radius = entry["radius"].get<float>();
    }
    if (entry.contains("damage_per_second")) {
        if (!jsonScalar(entry["damage_per_second"], 0.0, 1e6)) {
            error = prefix + ": damage_per_second must be >= 0";
            return false;
        }
        out.damage_per_second = entry["damage_per_second"].get<float>();
    }
    if (entry.contains("tick_interval_s")) {
        if (!jsonScalar(entry["tick_interval_s"], 0.05, 60.0)) {
            error = prefix + ": tick_interval_s must be in [0.05, 60.0]";
            return false;
        }
        out.tick_interval_s = entry["tick_interval_s"].get<float>();
    }
    if (entry.contains("enabled")) {
        if (!entry["enabled"].is_boolean()) {
            error = prefix + ": enabled must be a boolean";
            return false;
        }
        out.enabled = entry["enabled"].get<bool>();
    }
    out.authored_enabled = out.enabled;
    if (entry.contains("affects")) {
        if (!entry["affects"].is_string()) {
            error = prefix + ": affects must be a string";
            return false;
        }
        out.affects = entry["affects"].get<std::string>();
        if (out.affects != "player" && out.affects != "npc" && out.affects != "all") {
            error = prefix + ": affects must be player, npc or all";
            return false;
        }
    }
    if (entry.contains("tag_filter")) {
        if (!entry["tag_filter"].is_string()) {
            error = prefix + ": tag_filter must be a string";
            return false;
        }
        out.tag_filter = entry["tag_filter"].get<std::string>();
    }
    return true;
}

bool parseHazardsArray(const nlohmann::json &value, std::vector<HazardZone> &out,
                       std::string &error) {
    out.clear();
    if (value.is_null()) {
        return true;
    }
    if (!value.is_array() || value.size() > kMaxHazards) {
        error = "hazards must be an array of at most 256 entries";
        return false;
    }
    std::set<std::string> seen_ids;
    for (std::size_t i = 0; i < value.size(); ++i) {
        HazardZone zone;
        if (!parseHazardEntry(value[i], i, zone, error)) {
            return false;
        }
        if (!seen_ids.insert(zone.id).second) {
            error = "duplicate hazard id: " + zone.id;
            return false;
        }
        out.push_back(std::move(zone));
    }
    return true;
}

nlohmann::json serializeAuthoredZone(const HazardZone &zone) {
    nlohmann::json j{
        {"id", zone.id},
        {"shape", zone.shape},
        {"damage_per_second", zone.damage_per_second},
        {"tick_interval_s", zone.tick_interval_s},
        {"enabled", zone.authored_enabled},
        {"affects", zone.affects},
    };
    if (!zone.object.empty()) {
        j["object"] = zone.object;
    }
    if (zone.shape != "object" || zone.has_center) {
        j["center"] = vec3Json(zone.center);
    }
    if (zone.shape == "box" || (zone.shape == "object" && zone.has_half_extents)) {
        j["half_extents"] = vec3Json(zone.half_extents);
    }
    if (zone.shape == "sphere") {
        j["radius"] = zone.radius;
    }
    if (!zone.tag_filter.empty()) {
        j["tag_filter"] = zone.tag_filter;
    }
    return j;
}

void postHazardEvent(const char *type, const std::string &entity_id, const std::string &zone_id,
                     const Vec3 &pos, float value, double time_s) {
    Event ev;
    ev.type = type;
    ev.target = entity_id;
    ev.other = zone_id;
    ev.position[0] = pos.x;
    ev.position[1] = pos.y;
    ev.position[2] = pos.z;
    ev.value = value;
    ev.time_s = time_s;
    postEvent(std::move(ev));
}

bool containsPoint(SceneData &scene, const HazardZone &zone, const Vec3 &point) {
    if (zone.shape == "object") {
        const auto *mesh = scene.getFlatNodeMesh(zone.object);
        if (!mesh) {
            return false;
        }
        AABB box;
        if (!mesh->bounding_box(0.0f, 0.0f, box)) {
            return false;
        }
        const Vec3 lo = box.min + zone.center - zone.half_extents;
        const Vec3 hi = box.max + zone.center + zone.half_extents;
        return point.x >= lo.x && point.x <= hi.x &&
               point.y >= lo.y && point.y <= hi.y &&
               point.z >= lo.z && point.z <= hi.z;
    }
    Vec3 origin = zone.center;
    if (!zone.object.empty()) {
        const auto *mesh = scene.getFlatNodeMesh(zone.object);
        if (!mesh || !mesh->transform) {
            return false;
        }
        origin = mesh->transform->getFinal().transform_point(zone.center);
    }
    const Vec3 rel = point - origin;
    if (zone.shape == "sphere") {
        return rel.length_squared() <= zone.radius * zone.radius;
    }
    return std::abs(rel.x) <= zone.half_extents.x &&
           std::abs(rel.y) <= zone.half_extents.y &&
           std::abs(rel.z) <= zone.half_extents.z;
}

bool entityWorldCenter(const TriangleMesh &mesh, Vec3 &out_center) {
    if (!mesh.transform) {
        return false;
    }
    AABB box;
    if (mesh.bounding_box(0.0f, 0.0f, box)) {
        out_center = (box.min + box.max) * 0.5f;
        return true;
    }
    out_center = mesh.transform->getFinal().transform_point(Vec3(0.0f));
    return true;
}

void clearOccupantsWithExit(HazardZone &zone, double now) {
    for (const auto &kv : zone.occupants) {
        postHazardEvent("hazard.exit", kv.first, zone.id, kv.second.last_position, 0.0f, now);
    }
    zone.occupants.clear();
}

void tickHazards(SceneData &scene, float dt) {
    if (!liveSession() || !std::isfinite(dt) || dt <= 0.0f) {
        return;
    }
    State &s = state();
    if (s.zones.empty()) {
        return;
    }
    const float step = (std::min)(dt, 0.25f);
    const double now = runtimeClockSeconds();

    bool need_entities = false;
    for (const auto &zone : s.zones) {
        if (zone.enabled && (zone.affects == "npc" || zone.affects == "all")) {
            need_entities = true;
            break;
        }
    }
    // Only the entity ids are needed (each record is read through find()).
    // components().snapshot() serialized every entity with its runtime state
    // every tick; the id list only changes with the registry revision.
    static std::uint64_t ids_revision = ~0ull;
    static std::vector<std::string> entity_ids;
    if (need_entities && ids_revision != components().revision()) {
        ids_revision = components().revision();
        entity_ids.clear();
        const nlohmann::json snap = components().snapshot();
        const auto entities = snap.find("entities");
        if (entities != snap.end() && entities->is_object()) {
            for (auto it = entities->begin(); it != entities->end(); ++it) {
                entity_ids.push_back(it.key());
            }
        }
    }

    for (auto &zone : s.zones) {
        if (!zone.enabled) {
            if (!zone.occupants.empty()) {
                clearOccupantsWithExit(zone, now);
            }
            continue;
        }

        std::map<std::string, Vec3> inside_now;

        if (zone.affects == "player" || zone.affects == "all") {
            const auto &controller = AppRuntime::characterController();
            if (controller.ready()) {
                const auto *player_rec = components().find("player");
                const bool player_dead =
                    player_rec && player_rec->health.enabled && player_rec->health.dead;
                if (!player_dead) {
                    const Vec3 feet = controller.position();
                    const float height = controller.currentCapsuleHeight();
                    const Vec3 center = feet + Vec3(0.0f, height * 0.5f, 0.0f);
                    if (containsPoint(scene, zone, feet) || containsPoint(scene, zone, center)) {
                        inside_now.emplace("player", feet);
                    }
                }
            }
        }

        if (zone.affects == "npc" || zone.affects == "all") {
            for (const std::string &entity_id : entity_ids) {
                if (entity_id == "player") {
                    continue;
                }
                const auto *rec = components().find(entity_id);
                if (!rec || (rec->health.enabled && rec->health.dead)) {
                    continue;
                }
                if (!zone.tag_filter.empty() && !components().hasTag(entity_id, zone.tag_filter)) {
                    continue;
                }
                const auto *mesh = scene.getFlatNodeMesh(entity_id);
                if (!mesh || !mesh->transform) {
                    continue;
                }
                Vec3 center(0.0f);
                if (!entityWorldCenter(*mesh, center)) {
                    continue;
                }
                bool hit = containsPoint(scene, zone, center);
                if (!hit) {
                    Vec3 feet(0.0f);
                    float yaw = 0.0f;
                    if (npcWorldPose(scene, entity_id, feet, yaw)) {
                        hit = containsPoint(scene, zone, feet);
                    }
                }
                if (hit) {
                    inside_now.emplace(entity_id, center);
                }
            }
        }

        for (auto it = zone.occupants.begin(); it != zone.occupants.end();) {
            if (inside_now.find(it->first) == inside_now.end()) {
                postHazardEvent("hazard.exit", it->first, zone.id, it->second.last_position, 0.0f,
                                now);
                it = zone.occupants.erase(it);
            } else {
                ++it;
            }
        }

        for (const auto &kv : inside_now) {
            const std::string &entity_id = kv.first;
            const Vec3 &pos = kv.second;
            auto occ_it = zone.occupants.find(entity_id);
            if (occ_it == zone.occupants.end()) {
                occ_it = zone.occupants.emplace(entity_id, Occupant{0.0f, pos}).first;
                postHazardEvent("hazard.enter", entity_id, zone.id, pos, zone.damage_per_second,
                                now);
            } else {
                occ_it->second.last_position = pos;
            }

            occ_it->second.elapsed_s += step;
            bool died = false;
            while (occ_it->second.elapsed_s >= zone.tick_interval_s) {
                occ_it->second.elapsed_s -= zone.tick_interval_s;
                const float dmg = zone.damage_per_second * zone.tick_interval_s;
                if (dmg > 0.0f) {
                    const auto *rec = components().find(entity_id);
                    if (rec && rec->health.enabled && !rec->health.dead) {
                        std::vector<Event> emitted;
                        std::string err;
                        if (components().applyDamage(entity_id, dmg, now, emitted, err)) {
                            for (auto &ev : emitted) {
                                if (ev.other.empty()) {
                                    ev.other = zone.id;
                                }
                                ev.position[0] = pos.x;
                                ev.position[1] = pos.y;
                                ev.position[2] = pos.z;
                                postEvent(std::move(ev));
                            }
                            zone.damage_dealt += static_cast<double>(dmg);
                        }
                    }
                    postHazardEvent("hazard.tick", entity_id, zone.id, pos, dmg, now);
                    ++zone.ticks_applied;
                    const auto *after_rec = components().find(entity_id);
                    if (after_rec && after_rec->health.enabled && after_rec->health.dead) {
                        died = true;
                        break;
                    }
                }
            }
            if (died) {
                postHazardEvent("hazard.exit", entity_id, zone.id, pos, 0.0f, now);
                zone.occupants.erase(occ_it);
            }
        }
    }
}

bool validateZoneAction(nlohmann::json &action, std::string &error) {
    if (!jsonOnlyKeys(action, {"type", "id", "zone"}, error)) {
        return false;
    }
    const bool has_id = action.contains("id");
    const bool has_zone = action.contains("zone");
    if (has_id && has_zone) {
        error = "hazard_action_id_xor_zone";
        return false;
    }
    const char *key = has_zone ? "zone" : "id";
    if (!action.contains(key) || !action[key].is_string() ||
        action[key].get_ref<const std::string &>().empty()) {
        error = "hazard_action_requires_id";
        return false;
    }
    return true;
}

std::string resolveZoneId(const ActionContext &context) {
    const auto &a = context.command.action;
    std::string id = a.contains("zone") ? a["zone"].get<std::string>()
                                        : a["id"].get<std::string>();
    if (id == "$target") {
        id = context.command.event.target;
    } else if (id == "$other") {
        id = context.command.event.other;
    }
    return id;
}

} // namespace

nlohmann::json hazardsStatus() {
    const State &s = state();
    nlohmann::json zones = nlohmann::json::array();
    for (const auto &zone : s.zones) {
        nlohmann::json occupants = nlohmann::json::array();
        for (const auto &kv : zone.occupants) {
            occupants.push_back({{"entity", kv.first}, {"elapsed_s", kv.second.elapsed_s}});
        }
        zones.push_back({
            {"id", zone.id},
            {"shape", zone.shape},
            {"object", zone.object},
            {"center", vec3Json(zone.center)},
            {"half_extents", vec3Json(zone.half_extents)},
            {"radius", zone.radius},
            {"damage_per_second", zone.damage_per_second},
            {"tick_interval_s", zone.tick_interval_s},
            {"enabled", zone.enabled},
            {"affects", zone.affects},
            {"tag_filter", zone.tag_filter},
            {"occupants", std::move(occupants)},
            {"occupant_count", zone.occupants.size()},
            {"ticks_applied", zone.ticks_applied},
            {"damage_dealt", zone.damage_dealt},
        });
    }
    return {
        {"count", s.zones.size()},
        {"session_active", liveSession()},
        {"zones", std::move(zones)},
    };
}

bool hazardSetEnabled(const std::string &id, bool enabled, std::string &error) {
    HazardZone *zone = findZone(id);
    if (!zone) {
        error = "unknown_hazard_zone: " + id;
        return false;
    }
    zone->enabled = enabled;
    if (!liveSession()) {
        zone->authored_enabled = enabled;
    }
    if (!enabled && !zone->occupants.empty()) {
        clearOccupantsWithExit(*zone, runtimeClockSeconds());
    }
    return true;
}

nlohmann::json hazardsAuthored() {
    nlohmann::json arr = nlohmann::json::array();
    for (const auto &zone : state().zones) {
        arr.push_back(serializeAuthoredZone(zone));
    }
    return arr;
}

bool setHazardsAuthored(const nlohmann::json &zones, std::string &error) {
    std::vector<HazardZone> staged;
    if (!parseHazardsArray(zones, staged, error)) {
        return false;
    }
    state().zones = std::move(staged);
    return true;
}

void hazardsReset() {
    for (auto &zone : state().zones) {
        zone.enabled = zone.authored_enabled;
        zone.occupants.clear();
        zone.ticks_applied = 0;
        zone.damage_dealt = 0.0;
    }
}

void registerHazardsGameModule(ModuleRegistry &registry) {
    std::string error;
    for (const char *type : {"hazard.enter", "hazard.exit", "hazard.tick"}) {
        if (!registry.registerEventType(type, kModule, error)) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
        }
    }

    ActionSpec enable_spec;
    enable_spec.type = "hazard.enable";
    enable_spec.module = kModule;
    enable_spec.validate = validateZoneAction;
    enable_spec.execute = [](ActionContext &context, std::string &err) {
        return hazardSetEnabled(resolveZoneId(context), true, err);
    };

    ActionSpec disable_spec;
    disable_spec.type = "hazard.disable";
    disable_spec.module = kModule;
    disable_spec.validate = validateZoneAction;
    disable_spec.execute = [](ActionContext &context, std::string &err) {
        return hazardSetEnabled(resolveZoneId(context), false, err);
    };

    ActionSpec toggle_spec;
    toggle_spec.type = "hazard.toggle";
    toggle_spec.module = kModule;
    toggle_spec.validate = validateZoneAction;
    toggle_spec.execute = [](ActionContext &context, std::string &err) {
        const std::string id = resolveZoneId(context);
        HazardZone *zone = findZone(id);
        if (!zone) {
            err = "unknown_hazard_zone: " + id;
            return false;
        }
        return hazardSetEnabled(id, !zone->enabled, err);
    };

    for (ActionSpec *spec : {&enable_spec, &disable_spec, &toggle_spec}) {
        if (!registry.registerAction(std::move(*spec), error)) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
        }
    }

    ModuleHooks hooks;
    hooks.module = kModule;
    hooks.display_name = "Hazards";
    hooks.description =
        "Authored hazard zones emitting enter/tick/exit events and periodic damage.";
    hooks.auto_enable_design_keys = {"hazards"};
    hooks.optional = false;
    hooks.before_project_open = [] { state() = State{}; };
    hooks.live_tick = [](SceneData &scene, float dt) { tickHazards(scene, dt); };
    hooks.design_save = [](const std::string &, const std::string &) -> nlohmann::json {
        const State &s = state();
        if (s.zones.empty()) {
            return nlohmann::json();
        }
        nlohmann::json arr = nlohmann::json::array();
        for (const auto &zone : s.zones) {
            arr.push_back(serializeAuthoredZone(zone));
        }
        return nlohmann::json{{"hazards", std::move(arr)}};
    };
    hooks.design_apply = [](SceneData &, const nlohmann::json &design,
                            const std::function<void(const std::string &)> &note) {
        const auto it = design.find("hazards");
        if (it == design.end() || it->is_null()) {
            state() = State{};
            return;
        }
        std::vector<HazardZone> staged;
        std::string parse_error;
        if (!parseHazardsArray(*it, staged, parse_error)) {
            state() = State{};
            note("hazards: " + parse_error);
            return;
        }
        state().zones = std::move(staged);
    };
    hooks.design_reset = [](bool) { state() = State{}; };
    hooks.playtest_start = [](SceneData &) {
        for (auto &zone : state().zones) {
            zone.pre_playtest_enabled = zone.enabled;
            zone.has_pre_playtest_enabled = true;
            zone.occupants.clear();
            zone.ticks_applied = 0;
            zone.damage_dealt = 0.0;
        }
    };
    hooks.playtest_stop = [](SceneData &) {
        for (auto &zone : state().zones) {
            if (zone.has_pre_playtest_enabled) {
                zone.enabled = zone.pre_playtest_enabled;
                zone.has_pre_playtest_enabled = false;
            }
            zone.occupants.clear();
            zone.ticks_applied = 0;
            zone.damage_dealt = 0.0;
        }
    };
    hooks.playtest_status = [](SceneData &) { return hazardsStatus(); };
    if (!registry.registerHooks(std::move(hooks), error)) {
        SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
    }
}

} // namespace Game
