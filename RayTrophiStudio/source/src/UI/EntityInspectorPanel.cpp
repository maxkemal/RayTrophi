#include "UI/EntityInspectorPanel.h"

#include "Api/RtApiAnimation.h"
#include "Api/RtApiCore.h"
#include "Api/RtApiGame.h"
#include "Game/GameModule.h"
#include "Game/GameNpc.h"
#include "Game/NpcGroupTags.h"
#include "Game/GameRuntime.h"
#include "Matrix4x4.h"
#include "SceneSelection.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "UI/AuthoringKit.h"
#include "UIContext.h"
#include "Vec3.h"
#include "imgui.h"
#include "json.hpp"
#include "scene_data.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace EntityInspectorPanel {
namespace {

using Json = nlohmann::json;

constexpr size_t kMaxTagsPerEntity = 32;
constexpr size_t kMaxMoverTargets = 64;

struct WorkspaceMode {
    const char* label;
    const char* id;
};

constexpr std::array<WorkspaceMode, 5> kModes{{
    {"Scene & World", "scene_world"},
    {"Terrain & Environment", "terrain_environment"},
    {"Lookdev / Hair / Paint", "lookdev_hair_paint"},
    {"Simulation & Physics", "sim_physics"},
    {"Gameplay & UI", "gameplay_ui"},
}};

constexpr std::array<const char*, 3> kTriggerShapes{{
    "box",
    "sphere",
    "capsule",
}};

struct InteractableDraft {
    bool present = false;
    float radius = 2.5f;
    float cone_deg = 60.0f;
    std::string prompt;
    float cooldown_s = 0.25f;
    std::string event_name = "interaction.use";
    Json payload = Json::object();
    bool reach_animation = false;
};

struct TriggerVolumeDraft {
    bool present = false;
    int shape_index = 0;
    float center[3] = {0.0f, 0.0f, 0.0f};
    float half_extents[3] = {1.0f, 1.0f, 1.0f};
    float radius = 1.0f;
    float half_height = 1.0f;
    bool local_to_entity = true;
    std::string filter_tags_csv;
    bool detect_bodies = false;
    std::string on_enter_event = "zone.enter";
    std::string on_exit_event = "zone.exit";
    float press_offset[3] = {0.0f, 0.0f, 0.0f};
    float press_time_s = 0.1f;
};

struct MoverDraft {
    bool present = false;
    std::vector<std::array<float, 3>> targets;
    float duration_s = 2.0f;
    bool loop = false;
    bool ping_pong = true;
    bool active = true;
};

struct HealthDraft {
    bool present = false;
    float current = 100.0f;
    float max = 100.0f;
    float invulnerable_s = 0.0f;
    std::string on_damage_event = "entity.damaged";
    std::string on_death_event = "entity.died";
};

// Mirrors the core resource parser rules (Game/GameComponents.cpp validResourceName).
constexpr size_t kMaxResourceRows = 32;
constexpr float kResourceUiLimit = 1.0e9f;

struct ResourceRowDraft {
    std::string name;
    float current = 100.0f;
    float max = 100.0f; // 0 = unbounded
    float regen_per_s = 0.0f;
};

struct ResourcesDraft {
    bool present = false;
    std::vector<ResourceRowDraft> rows;
};

bool validResourceNameUi(const std::string& name) {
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
    return !(name.size() > 4 && name.compare(name.size() - 4, 4, "_max") == 0);
}

struct TagsDraft {
    bool present = false;
    std::vector<std::string> items;
    std::string new_tag;
};

constexpr std::array<const char*, 6> kNpcRoles{{
    "idle",
    "patrol",
    "guard",
    "friend",
    "chase",
    "flee",
}};

struct NpcAgentDraft {
    bool present = false;
    int role_index = 1;
    float move_speed = 3.5f;
    float turn_speed_deg = 360.0f;
    float sight_range = 14.0f;
    float sight_fov_deg = 110.0f;
    float stop_distance = 1.5f;
    float agent_radius = 0.0f;
    float agent_height = 0.0f;
    float lose_target_s = 4.0f;
    std::string target_entity = "player";
    std::vector<std::array<float, 3>> waypoints;
    bool loop_patrol = true;
    std::string on_spot_event = "npc.spotted";
    std::string on_lose_event = "npc.lost_target";
    std::string on_reach_event = "npc.reached";
    // Skeletal presentation: character + one clip per pose (Game::npcAnimationPoses order).
    std::string character;
    std::vector<std::string> pose_clips = std::vector<std::string>(8);
    Game::NpcGroupTags group_tags;
    bool group_tags_dirty = false;
};

struct EntityDraft {
    std::string project;
    std::string entity;
    std::string error;
    Json baseline = Json::object();
    InteractableDraft interactable;
    TriggerVolumeDraft trigger_volume;
    MoverDraft mover;
    HealthDraft health;
    ResourcesDraft resources;
    bool resources_pinned = false;
    NpcAgentDraft npc_agent;
    TagsDraft tags;
    bool tags_pinned = false;
    bool pending_drag = false;
    std::string raw_text = "{}";
    bool raw_dirty = false;
};

ImVec4 withAlpha(const ImVec4& c, float alpha) {
    return ImVec4(c.x, c.y, c.z, std::clamp(alpha, 0.0f, 1.0f));
}

int resizeStringCallback(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* str = static_cast<std::string*>(data->UserData);
        str->resize(static_cast<size_t>(data->BufTextLen));
        data->Buf = str->data();
    }
    return 0;
}

std::string trimWhitespace(const std::string& input) {
    size_t start = 0;
    while (start < input.size() && std::isspace(static_cast<unsigned char>(input[start]))) {
        ++start;
    }
    size_t end = input.size();
    while (end > start && std::isspace(static_cast<unsigned char>(input[end - 1]))) {
        --end;
    }
    return input.substr(start, end - start);
}

std::string joinCsv(const std::vector<std::string>& values) {
    std::string out;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += values[i];
    }
    return out;
}

std::vector<std::string> splitCsv(const std::string& csv) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= csv.size()) {
        const size_t comma = csv.find(',', pos);
        const std::string token = trimWhitespace(
            comma == std::string::npos ? csv.substr(pos) : csv.substr(pos, comma - pos)
        );
        if (!token.empty()) {
            out.push_back(token);
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return out;
}

void readVec3Json(const Json& obj, const char* key, float out[3], const float fallback[3]) {
    out[0] = fallback[0];
    out[1] = fallback[1];
    out[2] = fallback[2];
    if (!obj.contains(key)) {
        return;
    }
    const auto& arr = obj[key];
    if (arr.is_array() && arr.size() == 3 &&
        arr[0].is_number() && arr[1].is_number() && arr[2].is_number()) {
        out[0] = arr[0].get<float>();
        out[1] = arr[1].get<float>();
        out[2] = arr[2].get<float>();
    }
}

Json vec3ToJson(const float v[3]) {
    Json arr = Json::array();
    arr.push_back(v[0]);
    arr.push_back(v[1]);
    arr.push_back(v[2]);
    return arr;
}

int shapeIndexFromString(const std::string& shape) {
    for (size_t i = 0; i < kTriggerShapes.size(); ++i) {
        if (shape == kTriggerShapes[i]) {
            return static_cast<int>(i);
        }
    }
    return 0;
}

std::array<float, 3> entityWorldPosition(const TriangleMesh* mesh,
                                         const std::array<float, 3>& fallback) {
    if (mesh && mesh->transform) {
        const Vec3 pos = mesh->transform->getFinal().transform_point(Vec3(0.0f, 0.0f, 0.0f));
        if (std::isfinite(pos.x) && std::isfinite(pos.y) && std::isfinite(pos.z)) {
            return {pos.x, pos.y, pos.z};
        }
    }
    return fallback;
}

const std::vector<std::string>& registeredEvents() {
    static std::vector<std::string> cached;
    if (cached.empty()) {
        const Json desc = Game::registry().describe();
        if (desc.contains("events") && desc["events"].is_array()) {
            for (const auto& entry : desc["events"]) {
                if (entry.is_object() && entry.contains("type") && entry["type"].is_string()) {
                    cached.push_back(entry["type"].get<std::string>());
                }
            }
        }
    }
    return cached;
}

void loadDraftFromJson(EntityDraft& d, const Json& c) {
    d.baseline = c.is_object() ? c : Json::object();
    d.raw_text = d.baseline.dump(2);
    d.raw_dirty = false;

    d.interactable = InteractableDraft{};
    if (d.baseline.contains("interactable") && d.baseline["interactable"].is_object()) {
        const auto& it = d.baseline["interactable"];
        if (it.value("enabled", true)) {
            d.interactable.present = true;
            d.interactable.radius = it.value("radius", 2.5f);
            d.interactable.cone_deg = it.value("cone_deg", 60.0f);
            d.interactable.prompt = it.value("prompt", std::string());
            d.interactable.cooldown_s = static_cast<float>(it.value("cooldown_s", 0.25));
            d.interactable.event_name = it.value("event_name", std::string("interaction.use"));
            d.interactable.payload = it.contains("payload") ? it["payload"] : Json::object();
            d.interactable.reach_animation = it.value("reach_animation", false);
        }
    }

    d.trigger_volume = TriggerVolumeDraft{};
    if (d.baseline.contains("trigger_volume") && d.baseline["trigger_volume"].is_object()) {
        const auto& tv = d.baseline["trigger_volume"];
        if (tv.value("enabled", true)) {
            constexpr float kZero[3] = {0.0f, 0.0f, 0.0f};
            constexpr float kOne[3] = {1.0f, 1.0f, 1.0f};
            d.trigger_volume.present = true;
            d.trigger_volume.shape_index = shapeIndexFromString(
                tv.value("shape", std::string("box"))
            );
            readVec3Json(tv, "center", d.trigger_volume.center, kZero);
            readVec3Json(tv, "half_extents", d.trigger_volume.half_extents, kOne);
            d.trigger_volume.radius = tv.value("radius", 1.0f);
            d.trigger_volume.half_height = tv.value("half_height", 1.0f);
            d.trigger_volume.local_to_entity = tv.value("local_to_entity", true);
            d.trigger_volume.detect_bodies = tv.value("detect_bodies", false);
            d.trigger_volume.on_enter_event = tv.contains("on_enter_event")
                && tv["on_enter_event"].is_string()
                ? tv["on_enter_event"].get<std::string>()
                : std::string("zone.enter");
            d.trigger_volume.on_exit_event = tv.contains("on_exit_event")
                && tv["on_exit_event"].is_string()
                ? tv["on_exit_event"].get<std::string>()
                : std::string("zone.exit");
            readVec3Json(tv, "press_offset", d.trigger_volume.press_offset, kZero);
            d.trigger_volume.press_time_s = tv.value("press_time_s", 0.1f);

            std::vector<std::string> filterTags;
            if (tv.contains("filter_tags") && tv["filter_tags"].is_array()) {
                for (const auto& tag : tv["filter_tags"]) {
                    if (tag.is_string() && !tag.get<std::string>().empty()) {
                        filterTags.push_back(tag.get<std::string>());
                    }
                }
            }
            d.trigger_volume.filter_tags_csv = joinCsv(filterTags);
        }
    }

    d.mover = MoverDraft{};
    if (d.baseline.contains("mover") && d.baseline["mover"].is_object()) {
        const auto& mv = d.baseline["mover"];
        if (mv.value("enabled", true)) {
            d.mover.present = true;
            if (mv.contains("targets") && mv["targets"].is_array()) {
                for (const auto& pt : mv["targets"]) {
                    if (pt.is_array() && pt.size() == 3 &&
                        pt[0].is_number() && pt[1].is_number() && pt[2].is_number()) {
                        d.mover.targets.push_back({
                            pt[0].get<float>(),
                            pt[1].get<float>(),
                            pt[2].get<float>()
                        });
                    }
                }
            }
            d.mover.duration_s = mv.value("duration_s", 2.0f);
            d.mover.loop = mv.value("loop", false);
            d.mover.ping_pong = mv.value("ping_pong", true);
            d.mover.active = mv.value("active", true);
        }
    }

    d.health = HealthDraft{};
    if (d.baseline.contains("health") && d.baseline["health"].is_object()) {
        const auto& hl = d.baseline["health"];
        if (hl.value("enabled", true)) {
            d.health.present = true;
            d.health.max = hl.value("max", 100.0f);
            d.health.current = hl.contains("current")
                ? std::clamp(hl.value("current", d.health.max), 0.0f, d.health.max)
                : d.health.max;
            d.health.invulnerable_s = hl.value("invulnerable_s", 0.0f);
            d.health.on_damage_event = hl.contains("on_damage_event")
                && hl["on_damage_event"].is_string()
                ? hl["on_damage_event"].get<std::string>()
                : std::string("entity.damaged");
            d.health.on_death_event = hl.contains("on_death_event")
                && hl["on_death_event"].is_string()
                ? hl["on_death_event"].get<std::string>()
                : std::string("entity.died");
        }
    }

    d.resources.rows.clear();
    if (d.baseline.contains("resources") && d.baseline["resources"].is_object()) {
        for (auto it = d.baseline["resources"].begin(); it != d.baseline["resources"].end(); ++it) {
            if (!it.value().is_object()) {
                continue;
            }
            ResourceRowDraft row;
            row.name = it.key();
            row.max = it.value().value("max", 0.0f);
            row.current = it.value().contains("current")
                ? it.value().value("current", row.max)
                : row.max;
            row.regen_per_s = it.value().value("regen_per_s", 0.0f);
            d.resources.rows.push_back(std::move(row));
        }
    }
    d.resources.present = !d.resources.rows.empty() || d.resources_pinned;

    d.tags.items.clear();
    if (d.baseline.contains("tags") && d.baseline["tags"].is_array()) {
        for (const auto& tag : d.baseline["tags"]) {
            if (tag.is_string() && !tag.get<std::string>().empty()) {
                d.tags.items.push_back(tag.get<std::string>());
            }
        }
    }
    d.npc_agent = NpcAgentDraft{};
    if (d.baseline.contains("npc_agent") && d.baseline["npc_agent"].is_object()) {
        const Json& n = d.baseline["npc_agent"];
        d.npc_agent.present = n.value("enabled", true);
        const std::string role = n.value("role", std::string("patrol"));
        for (size_t i = 0; i < kNpcRoles.size(); ++i) {
            if (role == kNpcRoles[i]) {
                d.npc_agent.role_index = static_cast<int>(i);
                break;
            }
        }
        d.npc_agent.move_speed = n.value("move_speed", 3.5f);
        d.npc_agent.turn_speed_deg = n.value("turn_speed_deg", 360.0f);
        d.npc_agent.sight_range = n.value("sight_range", 14.0f);
        d.npc_agent.sight_fov_deg = n.value("sight_fov_deg", 110.0f);
        d.npc_agent.stop_distance = n.value("stop_distance", 1.5f);
        d.npc_agent.agent_radius = n.value("agent_radius", 0.0f);
        d.npc_agent.agent_height = n.value("agent_height", 0.0f);
        d.npc_agent.lose_target_s = n.value("lose_target_s", 4.0f);
        d.npc_agent.target_entity = n.value("target_entity", std::string("player"));
        d.npc_agent.loop_patrol = n.value("loop_patrol", true);
        d.npc_agent.on_spot_event = n.value("on_spot_event", std::string("npc.spotted"));
        d.npc_agent.on_lose_event = n.value("on_lose_event", std::string("npc.lost_target"));
        d.npc_agent.on_reach_event = n.value("on_reach_event", std::string("npc.reached"));
        d.npc_agent.character = n.contains("character") && n["character"].is_string()
                                    ? n["character"].get<std::string>()
                                    : std::string();
        const auto& poses = Game::npcAnimationPoses();
        d.npc_agent.pose_clips.assign(poses.size(), std::string());
        if (n.contains("animations") && n["animations"].is_object()) {
            for (size_t i = 0; i < poses.size(); ++i) {
                const auto entry = n["animations"].find(poses[i]);
                if (entry != n["animations"].end() && entry->is_object()) {
                    d.npc_agent.pose_clips[i] = entry->value("clip", std::string());
                }
            }
        }
        if (n.contains("waypoints") && n["waypoints"].is_array()) {
            for (const auto& pt : n["waypoints"]) {
                if (pt.is_array() && pt.size() == 3 && pt[0].is_number() &&
                    pt[1].is_number() && pt[2].is_number()) {
                    d.npc_agent.waypoints.push_back(
                        {pt[0].get<float>(), pt[1].get<float>(), pt[2].get<float>()}
                    );
                }
            }
        }
    }

    d.tags.present = !d.tags.items.empty() || d.tags_pinned;
    d.npc_agent.group_tags = Game::readNpcGroupTags(d.tags.items);
    d.npc_agent.group_tags_dirty = false;
}

Json buildJsonFromDraft(const EntityDraft& d) {
    Json obj = Json::object();

    if (d.interactable.present) {
        Json j = Json::object();
        j["enabled"] = true;
        j["radius"] = d.interactable.radius;
        j["cone_deg"] = d.interactable.cone_deg;
        j["prompt"] = d.interactable.prompt;
        j["cooldown_s"] = static_cast<double>(d.interactable.cooldown_s);
        j["event_name"] = d.interactable.event_name.empty()
            ? std::string("interaction.use")
            : d.interactable.event_name;
        j["payload"] = d.interactable.payload.is_null()
            ? Json::object()
            : d.interactable.payload;
        j["reach_animation"] = d.interactable.reach_animation;
        obj["interactable"] = std::move(j);
    }

    if (d.trigger_volume.present) {
        Json j = Json::object();
        j["enabled"] = true;
        const int shapeIdx = std::clamp(
            d.trigger_volume.shape_index,
            0,
            static_cast<int>(kTriggerShapes.size()) - 1
        );
        j["shape"] = kTriggerShapes[static_cast<size_t>(shapeIdx)];
        j["center"] = vec3ToJson(d.trigger_volume.center);
        j["half_extents"] = vec3ToJson(d.trigger_volume.half_extents);
        j["radius"] = d.trigger_volume.radius;
        j["half_height"] = d.trigger_volume.half_height;
        j["local_to_entity"] = d.trigger_volume.local_to_entity;
        j["filter_tags"] = splitCsv(d.trigger_volume.filter_tags_csv);
        j["detect_bodies"] = d.trigger_volume.detect_bodies;
        j["on_enter_event"] = d.trigger_volume.on_enter_event;
        j["on_exit_event"] = d.trigger_volume.on_exit_event;
        j["press_offset"] = vec3ToJson(d.trigger_volume.press_offset);
        j["press_time_s"] = d.trigger_volume.press_time_s;
        obj["trigger_volume"] = std::move(j);
    }

    if (d.mover.present) {
        Json j = Json::object();
        j["enabled"] = true;
        Json pts = Json::array();
        for (const auto& pt : d.mover.targets) {
            pts.push_back(vec3ToJson(pt.data()));
        }
        j["targets"] = std::move(pts);
        j["duration_s"] = d.mover.duration_s;
        j["loop"] = d.mover.loop;
        j["ping_pong"] = d.mover.ping_pong;
        j["active"] = d.mover.active;
        obj["mover"] = std::move(j);
    }

    if (d.health.present) {
        Json j = Json::object();
        j["enabled"] = true;
        j["current"] = std::clamp(d.health.current, 0.0f, d.health.max);
        j["max"] = d.health.max;
        j["invulnerable_s"] = d.health.invulnerable_s;
        j["on_damage_event"] = d.health.on_damage_event;
        j["on_death_event"] = d.health.on_death_event;
        obj["health"] = std::move(j);
    }

    if (d.resources.present && !d.resources.rows.empty()) {
        // Invalid / duplicate rows are never written; the card shows why.
        Json res = Json::object();
        for (const auto& row : d.resources.rows) {
            if (!validResourceNameUi(row.name) || res.contains(row.name)) {
                continue;
            }
            const float mx = std::clamp(row.max, 0.0f, kResourceUiLimit);
            float cur = std::clamp(row.current, 0.0f, kResourceUiLimit);
            if (mx > 0.0f) {
                cur = (std::min)(cur, mx);
            }
            Json j = Json::object();
            j["current"] = cur;
            j["max"] = mx;
            if (row.regen_per_s != 0.0f) {
                j["regen_per_s"] = std::clamp(row.regen_per_s, -kResourceUiLimit, kResourceUiLimit);
            }
            res[row.name] = std::move(j);
        }
        if (!res.empty()) {
            obj["resources"] = std::move(res);
        }
    }

    if (d.npc_agent.present) {
        // Start from the stored component: fields this card does not edit (weapon, and
        // any later addition) must survive an Apply instead of being silently dropped.
        Json j = d.baseline.contains("npc_agent") && d.baseline["npc_agent"].is_object()
                     ? d.baseline["npc_agent"]
                     : Json::object();
        for (const char* runtime_key : {"state", "waypoint_index", "has_target_sight",
                                        "has_move_goal", "move_goal", "path_length",
                                        "animation"}) {
            j.erase(runtime_key);
        }
        j["enabled"] = true;
        const int ridx = std::clamp(
            d.npc_agent.role_index, 0, static_cast<int>(kNpcRoles.size()) - 1
        );
        j["role"] = kNpcRoles[static_cast<size_t>(ridx)];
        j["move_speed"] = d.npc_agent.move_speed;
        j["turn_speed_deg"] = d.npc_agent.turn_speed_deg;
        j["sight_range"] = d.npc_agent.sight_range;
        j["sight_fov_deg"] = d.npc_agent.sight_fov_deg;
        j["stop_distance"] = d.npc_agent.stop_distance;
        j["agent_radius"] = d.npc_agent.agent_radius;
        j["agent_height"] = d.npc_agent.agent_height;
        j["lose_target_s"] = d.npc_agent.lose_target_s;
        j["target_entity"] = d.npc_agent.target_entity;
        Json wps = Json::array();
        for (const auto& pt : d.npc_agent.waypoints) {
            wps.push_back(vec3ToJson(pt.data()));
        }
        j["waypoints"] = std::move(wps);
        j["loop_patrol"] = d.npc_agent.loop_patrol;
        j["on_spot_event"] = d.npc_agent.on_spot_event;
        j["on_lose_event"] = d.npc_agent.on_lose_event;
        j["on_reach_event"] = d.npc_agent.on_reach_event;
        if (d.npc_agent.character.empty()) {
            j.erase("character");
        } else {
            j["character"] = d.npc_agent.character;
        }
        const Json previous = j.contains("animations") && j["animations"].is_object()
                                  ? j["animations"]
                                  : Json::object();
        Json animations = Json::object();
        const auto& poses = Game::npcAnimationPoses();
        for (size_t i = 0; i < poses.size() && i < d.npc_agent.pose_clips.size(); ++i) {
            if (d.npc_agent.pose_clips[i].empty()) {
                continue;
            }
            // Keep the authored blend/hold of a pose whose clip is only being changed.
            Json entry = previous.contains(poses[i]) && previous[poses[i]].is_object()
                             ? previous[poses[i]]
                             : Json::object();
            entry["clip"] = d.npc_agent.pose_clips[i];
            animations[poses[i]] = std::move(entry);
        }
        if (animations.empty()) {
            j.erase("animations");
        } else {
            j["animations"] = std::move(animations);
        }
        obj["npc_agent"] = std::move(j);
    }

    if (d.tags.present || d.npc_agent.present) {
        const auto tags = d.npc_agent.group_tags_dirty
                              ? Game::writeNpcGroupTags(d.tags.items, d.npc_agent.group_tags)
                              : d.tags.items;
        if (!tags.empty()) {
            obj["tags"] = tags;
        } else {
            obj.erase("tags");
        }
    }

    return obj;
}

bool commitDraft(EntityDraft& d, const std::string& entityName) {
    const Json payload = buildJsonFromDraft(d);
    if (payload == d.baseline) {
        d.error.clear();
        return true;
    }

    Json updated;
    const auto result = rtapi::gameComponentsCommand(
        "authored.patch",
        {{"entities", {{entityName, payload}}}},
        updated
    );
    if (!result.ok) {
        d.error = result.error;
        return false;
    }

    d.error.clear();
    const Json entitiesObj = updated.contains("entities") && updated["entities"].is_object()
        ? updated["entities"]
        : Json::object();
    loadDraftFromJson(d, entitiesObj.value(entityName, Json::object()));
    return true;
}

void initDefaultInteractable(EntityDraft& d) {
    d.interactable = InteractableDraft{};
    d.interactable.present = true;
    d.interactable.prompt = "Interact";
}

void initDefaultTriggerVolume(EntityDraft& d) {
    d.trigger_volume = TriggerVolumeDraft{};
    d.trigger_volume.present = true;
}

void initDefaultMover(EntityDraft& d, const TriangleMesh* mesh) {
    d.mover = MoverDraft{};
    d.mover.present = true;
    const std::array<float, 3> origin = entityWorldPosition(mesh, {0.0f, 0.0f, 0.0f});
    const std::array<float, 3> second = {origin[0], origin[1] + 1.0f, origin[2]};
    d.mover.targets.push_back(origin);
    d.mover.targets.push_back(second);
}

void initDefaultHealth(EntityDraft& d) {
    d.health = HealthDraft{};
    d.health.present = true;
}

void initDefaultResources(EntityDraft& d) {
    d.resources = ResourcesDraft{};
    d.resources.present = true;
    d.resources_pinned = true;
    ResourceRowDraft row;
    row.name = "energy";
    d.resources.rows.push_back(std::move(row));
}

void initDefaultTags(EntityDraft& d) {
    d.tags.items = {"tagged"};
    d.tags.new_tag.clear();
    d.tags.present = true;
    d.tags_pinned = true;
}

void initDefaultNpcAgent(EntityDraft& d, const TriangleMesh* mesh) {
    d.npc_agent = NpcAgentDraft{};
    d.npc_agent.present = true;
    if (mesh && mesh->transform) {
        const Matrix4x4 m = mesh->transform->getFinal();
        const float x = m.m[0][3];
        const float y = m.m[1][3];
        const float z = m.m[2][3];
        d.npc_agent.waypoints = {{x, y, z}, {x + 4.0f, y, z}};
    }
}

bool drawRemoveComponentButton(const char* id, const UI::Authoring::ThemeTokens& t) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const char* label = "Remove Component";
    const float btnW = ImGui::CalcTextSize(label).x + style.FramePadding.x * 2.2f;
    const float avail = ImGui::GetContentRegionAvail().x;
    if (avail > btnW) {
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (avail - btnW));
    }

    ImGui::PushID(id);
    ImGui::PushStyleColor(ImGuiCol_Button, withAlpha(t.error, 0.14f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, withAlpha(t.error, 0.28f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, withAlpha(t.error, 0.42f));
    ImGui::PushStyleColor(ImGuiCol_Text, t.text);
    const bool clicked = ImGui::Button(label, ImVec2((std::min)(avail, btnW), t.row_height));
    ImGui::PopStyleColor(4);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("Remove this component from the entity.");
    }
    ImGui::PopID();
    return clicked;
}

void drawNpcAgentCard(EntityDraft& d,
                      const TriangleMesh* mesh,
                      const std::vector<std::string>& events,
                      const UI::Authoring::ThemeTokens& t,
                      bool& commitNow) {
    UI::Authoring::CardOptions opts;
    opts.badge = kNpcRoles[std::clamp(d.npc_agent.role_index, 0, static_cast<int>(kNpcRoles.size()) - 1)];
    opts.badge_color = t.accent;
    opts.tooltip = "Autonomous NPC agent with perception, NavGrid pathing, and patrol/chase/flee FSM.";
    if (!UI::Authoring::beginCard("card_npc_agent", "NPC Agent", opts)) {
        return;
    }
    auto track = [&](bool changed) {
        if (changed) {
            d.pending_drag = true;
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            commitNow = true;
        }
    };

    if (UI::Authoring::comboRow("npc_role", "Role", &d.npc_agent.role_index,
                                kNpcRoles.data(), static_cast<int>(kNpcRoles.size()))) {
        commitNow = true;
    }
    track(UI::Authoring::floatRow("npc_spd", "Move Speed", &d.npc_agent.move_speed, 0.1f, 0.0f, 30.0f, "%.1f",
                                  UI::Authoring::FieldMeta{nullptr, "m/s"}));
    track(UI::Authoring::floatRow("npc_sight", "Sight Range", &d.npc_agent.sight_range, 0.25f, 0.0f, 200.0f, "%.1f",
                                  UI::Authoring::FieldMeta{nullptr, "m"}));
    track(UI::Authoring::floatRow("npc_fov", "Sight FOV", &d.npc_agent.sight_fov_deg, 1.0f, 10.0f, 360.0f, "%.0f",
                                  UI::Authoring::FieldMeta{nullptr, "deg"}));
    track(UI::Authoring::floatRow("npc_stop", "Stop Distance", &d.npc_agent.stop_distance, 0.1f, 0.2f, 20.0f, "%.1f",
                                  UI::Authoring::FieldMeta{nullptr, "m"}));
    track(UI::Authoring::floatRow("npc_agent_r", "Body Radius (0 = auto)", &d.npc_agent.agent_radius, 0.01f, 0.0f, 4.0f, "%.2f",
                                  UI::Authoring::FieldMeta{"Movement capsule radius; 0 derives it from the mesh", "m"}));
    track(UI::Authoring::floatRow("npc_agent_h", "Body Height (0 = auto)", &d.npc_agent.agent_height, 0.01f, 0.0f, 8.0f, "%.2f",
                                  UI::Authoring::FieldMeta{"Movement capsule height; 0 uses the mesh height", "m"}));
    if (UI::Authoring::textRow("npc_target", "Target Entity", d.npc_agent.target_entity, "player")) {
        commitNow = true;
    }
    if (UI::Authoring::checkboxRow("npc_loop", "Loop Patrol", &d.npc_agent.loop_patrol)) {
        commitNow = true;
    }

    if (UI::Authoring::beginAdvanced("npc_team_adv", "Team & Assignment")) {
        if (UI::Authoring::textRow("npc_group", "Group", d.npc_agent.group_tags.group,
                                  "npc_group name (empty = none)")) {
            d.npc_agent.group_tags_dirty = true;
            commitNow = true;
        }
        if (UI::Authoring::intRow("npc_rank", "Rank (-1 = auto)", &d.npc_agent.group_tags.rank,
                                  -1, 99)) {
            d.npc_agent.group_tags_dirty = true;
            commitNow = true;
        }
        if (UI::Authoring::checkboxRow("npc_leader", "Leader", &d.npc_agent.group_tags.leader)) {
            d.npc_agent.group_tags_dirty = true;
            commitNow = true;
        }
        constexpr const char* kNpcDuties[] = {"auto", "patrol", "scout", "post"};
        int dutyIndex = 0;
        for (int i = 0; i < 4; ++i) {
            if (d.npc_agent.group_tags.duty == kNpcDuties[i]) {
                dutyIndex = i;
                break;
            }
        }
        if (UI::Authoring::comboRow("npc_duty", "Duty", &dutyIndex, kNpcDuties, 4)) {
            d.npc_agent.group_tags.duty = kNpcDuties[dutyIndex];
            d.npc_agent.group_tags_dirty = true;
            commitNow = true;
        }
        ImGui::TextDisabled("Uses npc_group/npc_rank/npc_leader/npc_duty tags; other tags stay intact.");
        UI::Authoring::endAdvanced();
    }

    ImGui::Spacing();
    ImGui::TextColored(t.text_muted, "Patrol Waypoints (%zu)", d.npc_agent.waypoints.size());
    ImGui::SameLine();
    if (ImGui::SmallButton("+ Current Pos") && d.npc_agent.waypoints.size() < kMaxMoverTargets) {
        std::array<float, 3> pt{0.0f, 0.0f, 0.0f};
        if (mesh && mesh->transform) {
            const Matrix4x4 m = mesh->transform->getFinal();
            pt = {m.m[0][3], m.m[1][3], m.m[2][3]};
        }
        d.npc_agent.waypoints.push_back(pt);
        commitNow = true;
    }
    if (!d.npc_agent.waypoints.empty()) {
        ImGui::SameLine();
        if (ImGui::SmallButton("Clear##npc_wp_clr")) {
            d.npc_agent.waypoints.clear();
            commitNow = true;
        }
        int removeWpIdx = -1;
        for (size_t i = 0; i < d.npc_agent.waypoints.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            char wpLbl[16];
            std::snprintf(wpLbl, sizeof(wpLbl), "#%zu", i + 1);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(t.text_muted, "%s", wpLbl);
            ImGui::SameLine();
            ImGui::SetNextItemWidth((std::max)(t.font_size * 8.0f, ImGui::GetContentRegionAvail().x - t.row_height * 1.4f));
            track(ImGui::DragFloat3("##wp_xyz", d.npc_agent.waypoints[i].data(), 0.25f, -500.0f, 500.0f, "%.1f"));
            ImGui::SameLine();
            if (ImGui::SmallButton("x##rm_wp")) {
                removeWpIdx = static_cast<int>(i);
            }
            ImGui::PopID();
        }
        if (removeWpIdx >= 0) {
            d.npc_agent.waypoints.erase(d.npc_agent.waypoints.begin() + removeWpIdx);
            commitNow = true;
        }
    }

    if (UI::Authoring::beginAdvanced("npc_events_adv", "Events & Tuning")) {
        if (UI::Authoring::referencePickerRow("npc_ev_spot", "On Spot", d.npc_agent.on_spot_event, events)) {
            commitNow = true;
        }
        if (UI::Authoring::referencePickerRow("npc_ev_lose", "On Lose Target", d.npc_agent.on_lose_event, events)) {
            commitNow = true;
        }
        if (UI::Authoring::referencePickerRow("npc_ev_reach", "On Reach", d.npc_agent.on_reach_event, events)) {
            commitNow = true;
        }
        UI::Authoring::endAdvanced();
    }

    if (UI::Authoring::beginAdvanced("npc_anim_adv", "Skeletal Animation")) {
        std::vector<std::string> characters;
        for (const auto& info : rtapi::listAnimCharacters()) {
            characters.push_back(info.name);
        }
        if (UI::Authoring::referencePickerRow("npc_anim_char", "Character", d.npc_agent.character,
                                              characters)) {
            commitNow = true;
        }
        std::vector<std::string> clips;
        if (!d.npc_agent.character.empty()) {
            std::vector<rtapi::AnimClipInfo> infos;
            if (rtapi::listAnimClips(d.npc_agent.character, infos).ok) {
                for (const auto& info : infos) {
                    clips.push_back(info.name);
                }
            }
        }
        const auto& poses = Game::npcAnimationPoses();
        d.npc_agent.pose_clips.resize(poses.size());
        for (size_t i = 0; i < poses.size(); ++i) {
            const std::string id = "npc_anim_" + poses[i];
            if (UI::Authoring::referencePickerRow(id.c_str(), poses[i].c_str(),
                                                  d.npc_agent.pose_clips[i], clips)) {
                commitNow = true;
            }
        }
        UI::Authoring::endAdvanced();
    }

    ImGui::Spacing();
    if (drawRemoveComponentButton("rm_npc_agent", t)) {
        d.npc_agent.present = false;
        commitNow = true;
    }
    UI::Authoring::endCard();
}

void drawInteractableCard(EntityDraft& d,
                          const std::vector<std::string>& events,
                          const UI::Authoring::ThemeTokens& t,
                          bool& commitNow) {
    UI::Authoring::CardOptions opts;
    opts.badge = "Reach";
    opts.badge_color = t.accent;
    opts.tooltip = "Allows the player to focus and trigger this entity within reach.";

    if (!UI::Authoring::beginCard("card_interactable", "Interactable", opts)) {
        return;
    }

    auto trackContinuous = [&](bool changed) {
        if (changed) {
            d.pending_drag = true;
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            commitNow = true;
        }
    };

    trackContinuous(UI::Authoring::floatRow(
        "radius",
        "Radius",
        &d.interactable.radius,
        0.05f,
        0.05f,
        100.0f,
        "%.2f",
        {"Maximum interaction reach distance.", "m"}
    ));
    trackContinuous(UI::Authoring::floatRow(
        "cone_deg",
        "Cone Angle",
        &d.interactable.cone_deg,
        1.0f,
        1.0f,
        180.0f,
        "%.1f",
        {"Maximum angle from view direction to target.", "deg"}
    ));
    trackContinuous(UI::Authoring::textRow(
        "prompt",
        "Prompt",
        d.interactable.prompt,
        "e.g. Press E to inspect",
        {"HUD prompt text displayed when targeted."}
    ));
    if (UI::Authoring::referencePickerRow(
            "event_name",
            "Event Name",
            d.interactable.event_name,
            events,
            "interaction.use",
            {"Registered gameplay event emitted when activated."}
        )) {
        if (d.interactable.event_name.empty()) {
            d.interactable.event_name = "interaction.use";
        }
        commitNow = true;
    }

    if (UI::Authoring::beginAdvanced("interactable_adv", "Advanced")) {
        trackContinuous(UI::Authoring::floatRow(
            "cooldown_s",
            "Cooldown",
            &d.interactable.cooldown_s,
            0.05f,
            0.0f,
            60.0f,
            "%.2f",
            {"Minimum delay between repeated activations.", "s"}
        ));
        if (UI::Authoring::checkboxRow(
                "reach_animation",
                "Reach Animation",
                &d.interactable.reach_animation,
                {"Play the actor's reach clip before activating."}
            )) {
            commitNow = true;
        }
        UI::Authoring::endAdvanced();
    }

    ImGui::Spacing();
    if (drawRemoveComponentButton("rm_interactable", t)) {
        d.interactable.present = false;
        commitNow = true;
    }

    UI::Authoring::endCard();
}

void drawTriggerVolumeCard(EntityDraft& d,
                           const std::vector<std::string>& events,
                           const UI::Authoring::ThemeTokens& t,
                           bool& commitNow) {
    const int shapeIdx = std::clamp(
        d.trigger_volume.shape_index,
        0,
        static_cast<int>(kTriggerShapes.size()) - 1
    );
    UI::Authoring::CardOptions opts;
    opts.badge = kTriggerShapes[static_cast<size_t>(shapeIdx)];
    opts.badge_color = t.warning;
    opts.tooltip = "Emits enter/exit events when the player or physics bodies overlap.";

    if (!UI::Authoring::beginCard("card_trigger_volume", "Trigger Volume", opts)) {
        return;
    }

    auto trackContinuous = [&](bool changed) {
        if (changed) {
            d.pending_drag = true;
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            commitNow = true;
        }
    };

    if (UI::Authoring::segmentedRow(
            "shape",
            "Shape",
            &d.trigger_volume.shape_index,
            kTriggerShapes.data(),
            static_cast<int>(kTriggerShapes.size()),
            {"Trigger volume geometry primitive."}
        )) {
        commitNow = true;
    }

    if (UI::Authoring::vec3Row(
            "center",
            "Center",
            d.trigger_volume.center,
            0.05f,
            "%.2f",
            {"Volume origin offset (local if Local to Entity is enabled).", "m"}
        )) {
        d.pending_drag = true;
    }

    if (d.trigger_volume.shape_index == 0) {
        if (UI::Authoring::vec3Row(
                "half_extents",
                "Half Extents",
                d.trigger_volume.half_extents,
                0.05f,
                "%.2f",
                {"Half-dimensions of the box volume along X, Y, Z.", "m"}
            )) {
            d.pending_drag = true;
        }
    } else if (d.trigger_volume.shape_index == 1) {
        trackContinuous(UI::Authoring::floatRow(
            "radius",
            "Radius",
            &d.trigger_volume.radius,
            0.05f,
            0.05f,
            200.0f,
            "%.2f",
            {"Sphere trigger radius.", "m"}
        ));
    } else {
        trackContinuous(UI::Authoring::floatRow(
            "radius",
            "Radius",
            &d.trigger_volume.radius,
            0.05f,
            0.05f,
            200.0f,
            "%.2f",
            {"Capsule radius.", "m"}
        ));
        trackContinuous(UI::Authoring::floatRow(
            "half_height",
            "Half Height",
            &d.trigger_volume.half_height,
            0.05f,
            0.0f,
            200.0f,
            "%.2f",
            {"Half-height of the capsule cylindrical section.", "m"}
        ));
    }

    if (UI::Authoring::checkboxRow(
            "detect_bodies",
            "Detect Bodies",
            &d.trigger_volume.detect_bodies,
            {"Also detect rigid physics bodies entering or exiting this volume."}
        )) {
        commitNow = true;
    }

    if (UI::Authoring::referencePickerRow(
            "on_enter_event",
            "On Enter Event",
            d.trigger_volume.on_enter_event,
            events,
            "None",
            {"Event emitted when entering the trigger volume."}
        )) {
        commitNow = true;
    }

    if (UI::Authoring::referencePickerRow(
            "on_exit_event",
            "On Exit Event",
            d.trigger_volume.on_exit_event,
            events,
            "None",
            {"Event emitted when exiting the trigger volume."}
        )) {
        commitNow = true;
    }

    if (UI::Authoring::beginAdvanced("trigger_volume_adv", "Advanced")) {
        if (UI::Authoring::checkboxRow(
                "local_to_entity",
                "Local to Entity",
                &d.trigger_volume.local_to_entity,
                {"Transform center relative to the entity's world matrix."}
            )) {
            commitNow = true;
        }
        if (UI::Authoring::vec3Row(
                "press_offset",
                "Press Offset",
                d.trigger_volume.press_offset,
                0.01f,
                "%.3f",
                {"Translation offset eased while the player is inside.", "m"}
            )) {
            d.pending_drag = true;
        }
        trackContinuous(UI::Authoring::floatRow(
            "press_time_s",
            "Press Time",
            &d.trigger_volume.press_time_s,
            0.02f,
            0.0f,
            10.0f,
            "%.2f",
            {"Ease time for press feedback.", "s"}
        ));
        trackContinuous(UI::Authoring::textRow(
            "filter_tags",
            "Filter Tags",
            d.trigger_volume.filter_tags_csv,
            "tag1, tag2",
            {"Comma-separated tags required on rigid bodies (empty allows all)."}
        ));
        UI::Authoring::endAdvanced();
    }

    ImGui::Spacing();
    if (drawRemoveComponentButton("rm_trigger_volume", t)) {
        d.trigger_volume.present = false;
        commitNow = true;
    }

    UI::Authoring::endCard();
}

void drawMoverCard(EntityDraft& d,
                   const TriangleMesh* mesh,
                   const UI::Authoring::ThemeTokens& t,
                   bool& commitNow) {
    char badgeBuf[32];
    std::snprintf(badgeBuf, sizeof(badgeBuf), "%zu pts", d.mover.targets.size());

    UI::Authoring::CardOptions opts;
    opts.badge = badgeBuf;
    opts.badge_color = t.success;
    opts.tooltip = "Moves the entity smoothly along world-space waypoints.";

    if (!UI::Authoring::beginCard("card_mover", "Mover", opts)) {
        return;
    }

    if (UI::Authoring::floatRow(
            "duration_s",
            "Duration",
            &d.mover.duration_s,
            0.05f,
            0.05f,
            300.0f,
            "%.2f",
            {"Travel time per segment between consecutive waypoints.", "s"}
        )) {
        d.pending_drag = true;
    }
    if (ImGui::IsItemDeactivatedAfterEdit()) {
        commitNow = true;
    }

    if (UI::Authoring::checkboxRow(
            "loop",
            "Loop",
            &d.mover.loop,
            {"Wrap back to waypoint 0 after the final segment."}
        )) {
        commitNow = true;
    }
    if (UI::Authoring::checkboxRow(
            "ping_pong",
            "Ping-Pong",
            &d.mover.ping_pong,
            {"Reverse travel direction at path endpoints."}
        )) {
        commitNow = true;
    }
    if (UI::Authoring::checkboxRow(
            "active",
            "Active",
            &d.mover.active,
            {"Enable kinematic movement during simulation."}
        )) {
        commitNow = true;
    }

    ImGui::Spacing();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(
        t.text_muted,
        "Waypoints (%zu / %zu)",
        d.mover.targets.size(),
        kMaxMoverTargets
    );

    const ImGuiStyle& style = ImGui::GetStyle();
    const char* addWpLabel = "+ Add Waypoint";
    const float addWpW = ImGui::CalcTextSize(addWpLabel).x + style.FramePadding.x * 2.0f;
    const float avail = ImGui::GetContentRegionAvail().x;
    if (avail > addWpW + t.font_size * 8.0f) {
        ImGui::SameLine();
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + (ImGui::GetContentRegionAvail().x - addWpW));
    }

    const bool atWaypointLimit = d.mover.targets.size() >= kMaxMoverTargets;
    ImGui::BeginDisabled(atWaypointLimit);
    ImGui::PushStyleColor(ImGuiCol_Button, withAlpha(t.accent, 0.16f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, withAlpha(t.accent, 0.28f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, withAlpha(t.accent, 0.40f));
    if (ImGui::Button(addWpLabel, ImVec2((std::min)(avail, addWpW), t.row_height))) {
        d.mover.targets.push_back(entityWorldPosition(mesh, {0.0f, 1.0f, 0.0f}));
        commitNow = true;
    }
    ImGui::PopStyleColor(3);
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip(
            atWaypointLimit
                ? "Maximum waypoint count reached."
                : "Append a waypoint initialized to the entity's current world position."
        );
    }

    if (d.mover.targets.size() < 2) {
        UI::Authoring::validationBanner(
            UI::Authoring::Severity::Info,
            "Add at least 2 waypoints for the mover path to animate."
        );
    }

    int removeIdx = -1;
    for (size_t i = 0; i < d.mover.targets.size(); ++i) {
        char wpId[32];
        char wpLabel[32];
        std::snprintf(wpId, sizeof(wpId), "wp_%zu", i);
        std::snprintf(wpLabel, sizeof(wpLabel), "Point %zu", i + 1);
        bool removeClicked = false;
        if (UI::Authoring::vec3Row(
                wpId,
                wpLabel,
                d.mover.targets[i].data(),
                0.05f,
                "%.2f",
                {"World-space waypoint coordinates.", "m"},
                "x",
                &removeClicked
            )) {
            d.pending_drag = true;
        }
        if (removeClicked) {
            removeIdx = static_cast<int>(i);
        }
    }
    if (removeIdx >= 0) {
        d.mover.targets.erase(d.mover.targets.begin() + removeIdx);
        d.pending_drag = false;
        commitNow = true;
    }

    ImGui::Spacing();
    if (drawRemoveComponentButton("rm_mover", t)) {
        d.mover.present = false;
        commitNow = true;
    }

    UI::Authoring::endCard();
}

void drawHealthCard(EntityDraft& d,
                    const std::vector<std::string>& events,
                    const UI::Authoring::ThemeTokens& t,
                    bool& commitNow) {
    char badgeBuf[48];
    std::snprintf(badgeBuf, sizeof(badgeBuf), "%.0f / %.0f", d.health.current, d.health.max);

    UI::Authoring::CardOptions opts;
    opts.badge = badgeBuf;
    opts.badge_color = t.error;
    opts.tooltip = "Tracks hit points, post-hit invulnerability, and damage/death events.";

    if (!UI::Authoring::beginCard("card_health", "Health", opts)) {
        return;
    }

    auto trackContinuous = [&](bool changed) {
        if (changed) {
            d.pending_drag = true;
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            commitNow = true;
        }
    };

    trackContinuous(UI::Authoring::floatRow(
        "current",
        "Current",
        &d.health.current,
        1.0f,
        0.0f,
        (std::max)(1.0f, d.health.max),
        "%.1f",
        {"Current health points (clamped to Max)."}
    ));
    trackContinuous(UI::Authoring::floatRow(
        "max",
        "Max",
        &d.health.max,
        1.0f,
        1.0f,
        100000.0f,
        "%.1f",
        {"Maximum health points (must be greater than 0)."}
    ));
    trackContinuous(UI::Authoring::floatRow(
        "invulnerable_s",
        "Invulnerable",
        &d.health.invulnerable_s,
        0.05f,
        0.0f,
        60.0f,
        "%.2f",
        {"Invulnerability duration after taking damage.", "s"}
    ));

    if (UI::Authoring::beginAdvanced("health_adv", "Advanced")) {
        if (UI::Authoring::referencePickerRow(
                "on_damage_event",
                "On Damage Event",
                d.health.on_damage_event,
                events,
                "None",
                {"Event emitted whenever damage is applied."}
            )) {
            commitNow = true;
        }
        if (UI::Authoring::referencePickerRow(
                "on_death_event",
                "On Death Event",
                d.health.on_death_event,
                events,
                "None",
                {"Event emitted when health reaches zero."}
            )) {
            commitNow = true;
        }
        UI::Authoring::endAdvanced();
    }

    ImGui::Spacing();
    if (drawRemoveComponentButton("rm_health", t)) {
        d.health.present = false;
        commitNow = true;
    }

    UI::Authoring::endCard();
}

void drawResourcesCard(EntityDraft& d, const UI::Authoring::ThemeTokens& t, bool& commitNow) {
    char badgeBuf[32];
    std::snprintf(badgeBuf, sizeof(badgeBuf), "%zu", d.resources.rows.size());

    UI::Authoring::CardOptions opts;
    opts.badge = badgeBuf;
    opts.badge_color = t.accent;
    opts.tooltip = "Named numeric pools (ammo, energy, stamina...) driven by rule actions "
                   "resource.add / resource.set / resource.transfer and HUD bindings.";

    if (!UI::Authoring::beginCard("card_resources", "Resources", opts)) {
        return;
    }

    auto trackContinuous = [&](bool changed) {
        if (changed) {
            d.pending_drag = true;
        }
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            commitNow = true;
        }
    };

    int removeIdx = -1;
    for (size_t i = 0; i < d.resources.rows.size(); ++i) {
        ResourceRowDraft& row = d.resources.rows[i];
        ImGui::PushID(static_cast<int>(i));

        trackContinuous(UI::Authoring::textRow(
            "name", "Name", row.name, "resource_name",
            {"Letters, digits and '_' only; must not end in '_max'."}
        ));

        const char* problem = nullptr;
        if (!validResourceNameUi(row.name)) {
            problem = "Invalid name (use [A-Za-z0-9_], up to 48 chars, not ending in '_max'). Row is not saved.";
        } else {
            for (size_t k = 0; k < d.resources.rows.size(); ++k) {
                if (k != i && d.resources.rows[k].name == row.name) {
                    problem = "Duplicate resource name. Row is not saved.";
                    break;
                }
            }
        }
        if (problem) {
            ImGui::TextColored(t.error, "%s", problem);
        }

        trackContinuous(UI::Authoring::floatRow(
            "current", "Current", &row.current, 1.0f, 0.0f, kResourceUiLimit, "%.1f",
            {"Starting value (clamped to Max when Max > 0)."}
        ));
        trackContinuous(UI::Authoring::floatRow(
            "max", "Max", &row.max, 1.0f, 0.0f, kResourceUiLimit, "%.1f",
            {"Upper bound. 0 means unbounded."}
        ));
        trackContinuous(UI::Authoring::floatRow(
            "regen", "Regen", &row.regen_per_s, 0.1f, -kResourceUiLimit, kResourceUiLimit, "%.2f",
            {"Change per second (negative drains).", "/s"}
        ));

        if (ImGui::Button("Remove Row##rm_resource_row")) {
            removeIdx = static_cast<int>(i);
        }
        ImGui::Separator();
        ImGui::PopID();
    }

    if (removeIdx >= 0) {
        d.resources.rows.erase(d.resources.rows.begin() + removeIdx);
        commitNow = true;
    }

    ImGui::BeginDisabled(d.resources.rows.size() >= kMaxResourceRows);
    if (ImGui::Button("+ Add Resource##add_resource", ImVec2(-1.0f, t.row_height))) {
        ResourceRowDraft row;
        std::string base = "resource";
        int n = static_cast<int>(d.resources.rows.size()) + 1;
        std::string candidate = base + std::to_string(n);
        auto taken = [&](const std::string& s) {
            for (const auto& r : d.resources.rows) {
                if (r.name == s) {
                    return true;
                }
            }
            return false;
        };
        while (taken(candidate)) {
            candidate = base + std::to_string(++n);
        }
        row.name = candidate;
        d.resources.rows.push_back(std::move(row));
        commitNow = true;
    }
    ImGui::EndDisabled();

    ImGui::Spacing();
    if (drawRemoveComponentButton("rm_resources", t)) {
        d.resources.rows.clear();
        d.resources.present = false;
        d.resources_pinned = false;
        commitNow = true;
    }

    UI::Authoring::endCard();
}

void drawTagsCard(EntityDraft& d, const UI::Authoring::ThemeTokens& t, bool& commitNow) {
    char badgeBuf[32];
    std::snprintf(badgeBuf, sizeof(badgeBuf), "%zu", d.tags.items.size());

    UI::Authoring::CardOptions opts;
    opts.badge = badgeBuf;
    opts.badge_color = t.accent;
    opts.tooltip = "Labels queried by trigger volume filters and gameplay rules.";

    if (!UI::Authoring::beginCard("card_tags", "Tags", opts)) {
        return;
    }

    const ImGuiStyle& style = ImGui::GetStyle();
    const float avail = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    const float gap = style.ItemSpacing.x;
    const float chipGap = (std::max)(2.0f, gap * 0.4f);
    const float chipH = ImGui::CalcTextSize("Ag").y + t.font_size * 0.32f;

    int removeTagIdx = -1;
    float lineUsed = 0.0f;
    for (size_t i = 0; i < d.tags.items.size(); ++i) {
        const std::string& tag = d.tags.items[i];
        const float chipW = ImGui::CalcTextSize(tag.c_str()).x + t.font_size * 0.96f;
        const float pairW = chipW + chipGap + chipH;

        if (i > 0 && (lineUsed + gap + pairW) <= avail) {
            ImGui::SameLine(0.0f, gap);
            lineUsed += gap + pairW;
        } else {
            lineUsed = pairW;
        }

        ImGui::PushID(static_cast<int>(i));
        UI::Authoring::chip(tag.c_str(), t.accent);
        ImGui::SameLine(0.0f, chipGap);
        ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_FrameBg));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, withAlpha(t.error, 0.30f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, withAlpha(t.error, 0.45f));
        if (ImGui::Button("x##rm_tag", ImVec2(chipH, chipH))) {
            removeTagIdx = static_cast<int>(i);
        }
        ImGui::PopStyleColor(3);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
            ImGui::SetTooltip("Remove tag '%s'", tag.c_str());
        }
        ImGui::PopID();
    }

    if (removeTagIdx >= 0) {
        d.tags.items.erase(d.tags.items.begin() + removeTagIdx);
        d.npc_agent.group_tags = Game::readNpcGroupTags(d.tags.items);
        d.npc_agent.group_tags_dirty = false;
        d.tags_pinned = true;
        commitNow = true;
    }

    if (d.tags.items.empty()) {
        ImGui::TextColored(t.text_muted, "No tags assigned yet.");
    }

    ImGui::Spacing();
    const bool atTagLimit = d.tags.items.size() >= kMaxTagsPerEntity;
    const float addBtnW = ImGui::CalcTextSize("Add").x + style.FramePadding.x * 2.2f;
    const float inputW = (std::max)(t.font_size * 4.0f, avail - addBtnW - gap);

    ImGui::BeginDisabled(atTagLimit);
    ImGui::SetNextItemWidth(inputW);
    const bool enterPressed = ImGui::InputTextWithHint(
        "##add_tag_input",
        "Add tag...",
        d.tags.new_tag.data(),
        d.tags.new_tag.capacity() + 1,
        ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_EnterReturnsTrue,
        resizeStringCallback,
        &d.tags.new_tag
    );
    ImGui::SameLine(0.0f, gap);
    const bool addClicked = ImGui::Button("Add##add_tag_btn", ImVec2(addBtnW, t.row_height));
    ImGui::EndDisabled();

    if ((enterPressed || addClicked) && !atTagLimit) {
        const std::string trimmed = trimWhitespace(d.tags.new_tag);
        if (!trimmed.empty()) {
            const bool duplicate = std::find(
                d.tags.items.begin(),
                d.tags.items.end(),
                trimmed
            ) != d.tags.items.end();
            if (!duplicate) {
                d.tags.items.push_back(trimmed);
                d.npc_agent.group_tags = Game::readNpcGroupTags(d.tags.items);
                d.npc_agent.group_tags_dirty = false;
                commitNow = true;
            }
            d.tags.new_tag.clear();
        }
    }

    ImGui::Spacing();
    if (drawRemoveComponentButton("rm_tags", t)) {
        d.tags.items.clear();
        d.npc_agent.group_tags = {};
        d.npc_agent.group_tags_dirty = false;
        d.tags.new_tag.clear();
        d.tags.present = false;
        d.tags_pinned = false;
        commitNow = true;
    }

    UI::Authoring::endCard();
}

} // namespace

void draw() {
    static EntityDraft draft;
    static std::string workspaceError;
    static int workspaceModeIndex = 4;
    static std::string entityOverride;
    static std::string pickerProject;

    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();

    std::array<const char*, kModes.size()> modeLabels{};
    for (size_t i = 0; i < kModes.size(); ++i) {
        modeLabels[i] = kModes[i].label;
    }

    if (UI::Authoring::comboRow(
            "inspector_workspace",
            "Workspace",
            &workspaceModeIndex,
            modeLabels.data(),
            static_cast<int>(modeLabels.size()),
            {"Switch the active Studio inspector workspace tab."}
        )) {
        Json status;
        const auto result = rtapi::gameInspectorWorkspace(
            kModes[static_cast<size_t>(workspaceModeIndex)].id,
            status
        );
        workspaceError = result.ok ? std::string{} : result.error;
    }
    if (!workspaceError.empty()) {
        UI::Authoring::validationBanner(
            UI::Authoring::Severity::Error,
            workspaceError.c_str()
        );
    }

    ImGui::Spacing();

    const auto* context = rtapi::boundContext();
    if (!context) {
        return;
    }

    Json status;
    const auto read = rtapi::gameComponentsCommand("authored.status", Json::object(), status);
    if (!read.ok) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, read.error.c_str());
        return;
    }

    const Json entitiesObj = status.contains("entities") && status["entities"].is_object()
        ? status["entities"]
        : Json::object();
    if (pickerProject != context->active_model_path || !entitiesObj.contains(entityOverride)) {
        pickerProject = context->active_model_path;
        entityOverride.clear();
    }

    if (!entitiesObj.empty()) {
        ImGui::TextUnformatted("Gameplay entity");
        ImGui::SetNextItemWidth(-1.0f);
        const char* label = entityOverride.empty() ? "Scene selection" : entityOverride.c_str();
        if (ImGui::BeginCombo("##component_entity", label, ImGuiComboFlags_HeightRegular)) {
            if (ImGui::Selectable("Scene selection", entityOverride.empty())) {
                entityOverride.clear();
            }
            if (entityOverride.empty()) {
                ImGui::SetItemDefaultFocus();
            }
            for (auto entity = entitiesObj.begin(); entity != entitiesObj.end(); ++entity) {
                const bool selected = entityOverride == entity.key();
                if (ImGui::Selectable(entity.key().c_str(), selected)) {
                    entityOverride = entity.key();
                }
                if (selected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
    }

    const auto& selection = context->selection.selected;
    const bool hasMesh = context->selection.hasSelection() && selection.mesh_object;
    const std::string name = entityOverride.empty() && hasMesh ? selection.name : entityOverride;
    if (name.empty()) {
        draft.entity.clear();
        draft.error.clear();
        draft.pending_drag = false;
        draft.tags_pinned = false;
        UI::Authoring::validationBanner(UI::Authoring::Severity::Info,
            "Choose an authored entity or select a mesh in the scene.");
        return;
    }
    const TriangleMesh* selectedMesh = hasMesh && selection.name == name
        ? selection.mesh_object.get()
        : context->scene.getFlatNodeMesh(name);
    const Json components = entitiesObj.value(name, Json::object());

    const bool selectionChanged =
        (draft.project != context->active_model_path || draft.entity != name);
    if (selectionChanged) {
        draft.project = context->active_model_path;
        draft.entity = name;
        draft.error.clear();
        draft.pending_drag = false;
        draft.tags_pinned = false;
        draft.resources_pinned = false;
        draft.tags.new_tag.clear();
        loadDraftFromJson(draft, components);
    } else if (!draft.pending_drag && draft.error.empty() && draft.baseline != components) {
        loadDraftFromJson(draft, components);
    }

    const size_t componentCount =
        static_cast<size_t>(draft.interactable.present) +
        static_cast<size_t>(draft.trigger_volume.present) +
        static_cast<size_t>(draft.mover.present) +
        static_cast<size_t>(draft.health.present) +
        static_cast<size_t>(draft.resources.present) +
        static_cast<size_t>(draft.npc_agent.present) +
        static_cast<size_t>(draft.tags.present);

    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text, "%s", name.c_str());
    ImGui::SameLine();
    char countBuf[32];
    std::snprintf(
        countBuf,
        sizeof(countBuf),
        "%zu %s",
        componentCount,
        componentCount == 1 ? "component" : "components"
    );
    UI::Authoring::chip(countBuf, componentCount > 0 ? t.accent : t.text_muted);

    const bool playtest = Game::playtestActive();
    if (playtest) {
        ImGui::Spacing();
        UI::Authoring::validationBanner(
            UI::Authoring::Severity::Info,
            "Stop Playtest to edit authored components."
        );
    }

    if (!draft.error.empty()) {
        ImGui::Spacing();
        if (UI::Authoring::validationBanner(
                UI::Authoring::Severity::Error,
                draft.error.c_str(),
                "Revert"
            )) {
            draft.error.clear();
            draft.pending_drag = false;
            draft.tags_pinned = false;
            draft.resources_pinned = false;
            loadDraftFromJson(draft, components);
        }
    }

    ImGui::Spacing();
    ImGui::BeginDisabled(playtest);

    bool commitNow = false;
    const std::vector<std::string>& events = registeredEvents();

    if (componentCount == 0) {
        const std::vector<UI::Authoring::QuickRecipe> recipes = {
            {"Make Interactable", "Add an Interactable component for player reach interaction."},
            {"Add Trigger Volume", "Add a TriggerVolume to detect player or physics overlap."},
            {"Add Moving Platform", "Add a Mover component with two initial world waypoints."},
        };
        const int recipeIdx = UI::Authoring::emptyStateRecipes(
            "No Gameplay Components",
            "Start with a quick recipe or use [+ Add Component] below:",
            recipes
        );
        if (recipeIdx == 0) {
            initDefaultInteractable(draft);
            commitNow = true;
        } else if (recipeIdx == 1) {
            initDefaultTriggerVolume(draft);
            commitNow = true;
        } else if (recipeIdx == 2) {
            initDefaultMover(draft, selectedMesh);
            commitNow = true;
        }
        ImGui::Spacing();
    } else {
        if (draft.interactable.present) {
            drawInteractableCard(draft, events, t, commitNow);
        }
        if (draft.trigger_volume.present) {
            drawTriggerVolumeCard(draft, events, t, commitNow);
        }
        if (draft.mover.present) {
            drawMoverCard(draft, selectedMesh, t, commitNow);
        }
        if (draft.health.present) {
            drawHealthCard(draft, events, t, commitNow);
        }
        if (draft.resources.present) {
            drawResourcesCard(draft, t, commitNow);
        }
        if (draft.npc_agent.present) {
            drawNpcAgentCard(draft, selectedMesh, events, t, commitNow);
        }
        if (draft.tags.present) {
            drawTagsCard(draft, t, commitNow);
        }
    }

    const bool allPresent =
        draft.interactable.present &&
        draft.trigger_volume.present &&
        draft.mover.present &&
        draft.health.present &&
        draft.resources.present &&
        draft.npc_agent.present &&
        draft.tags.present;

    ImGui::BeginDisabled(allPresent);
    ImGui::PushStyleColor(ImGuiCol_Button, withAlpha(t.accent, 0.20f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, withAlpha(t.accent, 0.32f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, withAlpha(t.accent, 0.44f));
    ImGui::PushStyleColor(ImGuiCol_Text, t.text);
    const float addBtnW = (std::max)(1.0f, ImGui::GetContentRegionAvail().x);
    if (ImGui::Button("+ Add Component", ImVec2(addBtnW, t.row_height * 1.15f))) {
        ImGui::OpenPopup("##add_component_popup");
    }
    ImGui::PopStyleColor(4);
    ImGui::EndDisabled();
    if (allPresent && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) {
        ImGui::SetTooltip("All available gameplay components are already attached.");
    }

    if (ImGui::BeginPopup("##add_component_popup")) {
        if (!draft.interactable.present && ImGui::Selectable("Interactable")) {
            initDefaultInteractable(draft);
            commitNow = true;
        }
        if (!draft.trigger_volume.present && ImGui::Selectable("TriggerVolume")) {
            initDefaultTriggerVolume(draft);
            commitNow = true;
        }
        if (!draft.mover.present && ImGui::Selectable("Mover")) {
            initDefaultMover(draft, selectedMesh);
            commitNow = true;
        }
        if (!draft.npc_agent.present && ImGui::Selectable("NPC Agent")) {
            initDefaultNpcAgent(draft, selectedMesh);
            commitNow = true;
        }
        if (!draft.health.present && ImGui::Selectable("Health")) {
            initDefaultHealth(draft);
            commitNow = true;
        }
        if (!draft.resources.present && ImGui::Selectable("Resources")) {
            initDefaultResources(draft);
            commitNow = true;
        }
        if (!draft.tags.present && ImGui::Selectable("Tags")) {
            initDefaultTags(draft);
            commitNow = true;
        }
        ImGui::EndPopup();
    }

    if (draft.pending_drag && !ImGui::IsAnyItemActive()) {
        commitNow = true;
    }
    if (commitNow) {
        draft.pending_drag = false;
        commitDraft(draft, name);
    }

    ImGui::Spacing();
    if (UI::Authoring::beginAdvanced("raw_json", "Advanced: Raw Component JSON")) {
        if (draft.raw_text.empty()) {
            draft.raw_text = "{}";
        }
        const float editorH = (std::max)(120.0f, t.font_size * 9.5f);
        if (ImGui::InputTextMultiline(
                "##raw_components_json",
                draft.raw_text.data(),
                draft.raw_text.capacity() + 1,
                ImVec2(-1.0f, editorH),
                ImGuiInputTextFlags_CallbackResize,
                resizeStringCallback,
                &draft.raw_text
            )) {
            draft.raw_dirty = true;
        }

        const ImGuiStyle& style = ImGui::GetStyle();
        const float applyW = ImGui::CalcTextSize("Apply JSON").x + style.FramePadding.x * 2.2f;
        const float resetW = ImGui::CalcTextSize("Reset").x + style.FramePadding.x * 2.2f;

        ImGui::BeginDisabled(!draft.raw_dirty);
        if (ImGui::Button("Apply JSON", ImVec2(applyW, t.row_height))) {
            const Json parsed = Json::parse(draft.raw_text, nullptr, false);
            if (!parsed.is_object()) {
                draft.error = "Components must be a JSON object.";
            } else if (draft.baseline != components) {
                draft.error = "The authored components changed. Revert to reload.";
            } else {
                Json updated;
                const auto result = rtapi::gameComponentsCommand(
                    "authored.patch",
                    {{"entities", {{name, parsed}}}},
                    updated
                );
                if (!result.ok) {
                    draft.error = result.error;
                } else {
                    draft.error.clear();
                    draft.tags_pinned = false;
                    const Json nextEntities =
                        updated.contains("entities") && updated["entities"].is_object()
                        ? updated["entities"]
                        : Json::object();
                    loadDraftFromJson(draft, nextEntities.value(name, Json::object()));
                }
            }
        }
        ImGui::EndDisabled();

        ImGui::SameLine();
        if (ImGui::Button("Reset##raw_json_reset", ImVec2(resetW, t.row_height))) {
            draft.error.clear();
            loadDraftFromJson(draft, components);
        }

        UI::Authoring::endAdvanced();
    }

    ImGui::EndDisabled();
}

} // namespace EntityInspectorPanel
