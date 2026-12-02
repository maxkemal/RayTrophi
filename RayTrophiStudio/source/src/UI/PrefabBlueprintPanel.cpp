#include "UI/PrefabBlueprintPanel.h"

#include "Api/RtApi.h"
#include "Api/RtApiBlueprint.h"
#include "Api/RtApiGame.h"
#include "Game/GameNavigation.h"
#include "Game/GameRl.h"
#include "Game/GameRuntime.h"
#include "UI/AuthoringKit.h"
#include "imgui.h"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <string>
#include <vector>

namespace PrefabBlueprintPanel {
namespace {

using json = nlohmann::json;

struct PanelState {
    bool prefabs_loaded = false;
    std::vector<std::string> prefab_ids;
    std::string search;
    std::string status_message;
    bool status_is_error = false;
    std::string blueprint_text;
    int map_preset = 0;
    int map_seed = 42;
    float map_width = 36.0f;
    float map_depth = 36.0f;
    int map_density = 10;
    int map_npc_count = 2;
    bool map_auto_bake_nav = true;
    std::string map_prefix = "map";
    std::string rl_entity = "map_npc_1";
    float rl_goal_x = 0.0f;
    float rl_goal_z = 0.0f;
    int rl_max_steps = 200;
};

PanelState g_state;

bool matchesFilter(const std::string& value, const std::string& query) {
    if (query.empty()) {
        return true;
    }
    auto it = std::search(
        value.begin(), value.end(),
        query.begin(), query.end(),
        [](char a, char b) {
            return std::tolower(static_cast<unsigned char>(a)) ==
                   std::tolower(static_cast<unsigned char>(b));
        }
    );
    return it != value.end();
}

int resizeStdStringCallback(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* str = static_cast<std::string*>(data->UserData);
        str->resize(static_cast<std::size_t>(data->BufTextLen));
        data->Buf = str->data();
    }
    return 0;
}

void refreshPrefabs() {
    g_state.prefabs_loaded = true;
    g_state.prefab_ids.clear();
    json output;
    const auto res = rtapi::listPrefabs(output);
    if (!res.ok) {
        g_state.status_is_error = true;
        g_state.status_message = res.error;
        return;
    }
    if (output.is_object() && output.contains("prefabs") && output["prefabs"].is_array()) {
        for (const auto& item : output["prefabs"]) {
            if (item.is_string()) {
                g_state.prefab_ids.push_back(item.get<std::string>());
            } else if (item.is_object() && item.contains("id") && item["id"].is_string()) {
                g_state.prefab_ids.push_back(item["id"].get<std::string>());
            }
        }
    } else if (output.is_array()) {
        for (const auto& item : output) {
            if (item.is_string()) {
                g_state.prefab_ids.push_back(item.get<std::string>());
            } else if (item.is_object() && item.contains("id") && item["id"].is_string()) {
                g_state.prefab_ids.push_back(item["id"].get<std::string>());
            }
        }
    }
}

void spawnPrefabById(const std::string& id) {
    json output;
    const auto res = rtapi::instantiatePrefab(
        json(nullptr), json(id), json::object(), output
    );
    if (!res.ok) {
        g_state.status_is_error = true;
        g_state.status_message = res.error;
    } else {
        g_state.status_is_error = false;
        g_state.status_message = "Spawned prefab: " + id;
    }
}

} // namespace

void draw() {
    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();
    const bool editing = !Game::playtestActive();

    if (!g_state.prefabs_loaded) {
        refreshPrefabs();
    }

    if (!editing) {
        UI::Authoring::validationBanner(
            UI::Authoring::Severity::Info,
            "Playtest active — stop Playtest to spawn prefabs or apply blueprints."
        );
    }

    if (!g_state.status_message.empty()) {
        UI::Authoring::validationBanner(
            g_state.status_is_error ? UI::Authoring::Severity::Error
                                    : UI::Authoring::Severity::Success,
            g_state.status_message.c_str()
        );
    }

    // ── Procedural Map & Navigation Card ──
    {
        static const char* kMapPresets[] = {"arena", "dungeon", "village", "obstacle_course"};
        static const char* kMapPresetLabels[] = {"Arena", "Dungeon", "Village", "Obstacle Course"};
        const json navStatus = Game::navigation().statusJson();
        const bool navBaked = navStatus.value("baked", false);
        const int walkableCells = navStatus.value("walkable_cells", 0);
        char navBadge[48];
        if (navBaked) {
            std::snprintf(navBadge, sizeof(navBadge), "NavGrid: %d cells", walkableCells);
        } else {
            std::snprintf(navBadge, sizeof(navBadge), "NavGrid: Not baked");
        }
        UI::Authoring::CardOptions mapOpts;
        mapOpts.badge = navBadge;
        mapOpts.badge_color = navBaked ? t.success : t.text_muted;
        mapOpts.default_open = true;

        if (UI::Authoring::beginCard("proc_map_nav", "Procedural Map & Navigation", mapOpts)) {
            UI::Authoring::comboRow("map_preset", "Preset", &g_state.map_preset, kMapPresetLabels, 4);
            UI::Authoring::intRow("map_seed", "Seed", &g_state.map_seed, 0, 999999);
            UI::Authoring::floatRow("map_w", "Width", &g_state.map_width, 1.0f, 12.0f, 160.0f, "%.0f",
                                    UI::Authoring::FieldMeta{nullptr, "m"});
            UI::Authoring::floatRow("map_d", "Depth", &g_state.map_depth, 1.0f, 12.0f, 160.0f, "%.0f",
                                    UI::Authoring::FieldMeta{nullptr, "m"});
            UI::Authoring::intRow("map_density", "Density", &g_state.map_density, 2, 40);
            UI::Authoring::intRow("map_npcs", "Patrol NPCs", &g_state.map_npc_count, 0, 12);
            UI::Authoring::textRow("map_prefix", "Prefix", g_state.map_prefix, "map");
            UI::Authoring::checkboxRow("map_bake", "Auto-Bake NavGrid", &g_state.map_auto_bake_nav);

            ImGui::Spacing();
            ImGui::BeginDisabled(!editing);
            if (ImGui::Button("Generate Map")) {
                json cfg = {
                    {"preset", kMapPresets[std::clamp(g_state.map_preset, 0, 3)]},
                    {"seed", g_state.map_seed},
                    {"width", g_state.map_width},
                    {"depth", g_state.map_depth},
                    {"density", g_state.map_density},
                    {"npc_count", g_state.map_npc_count},
                    {"prefix", g_state.map_prefix},
                    {"apply", true},
                    {"bake_nav", g_state.map_auto_bake_nav}
                };
                json out;
                const auto res = rtapi::generateMap(cfg, out);
                g_state.status_is_error = !res.ok;
                if (res.ok) {
                    const int mcnt = out.contains("metadata") ? out["metadata"].value("mesh_count", 0) : 0;
                    const int ncnt = out.contains("metadata") ? out["metadata"].value("npc_count", 0) : 0;
                    g_state.status_message = "Generated " + std::string(kMapPresets[g_state.map_preset]) +
                                             " map (" + std::to_string(mcnt) + " meshes, " +
                                             std::to_string(ncnt) + " NPCs).";
                } else {
                    g_state.status_message = res.error;
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("Random Seed")) {
                g_state.map_seed = (g_state.map_seed * 1664525 + 1013904223) & 0x000FFFFF;
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            if (ImGui::Button("Bake NavGrid")) {
                json out;
                const auto res = rtapi::gameNavigationCommand("bake", json::object(), out);
                g_state.status_is_error = !res.ok;
                if (res.ok) {
                    g_state.status_message = "Baked NavGrid (" +
                                             std::to_string(out.value("walkable_cells", 0)) +
                                             " walkable cells).";
                } else {
                    g_state.status_message = res.error;
                }
            }
            UI::Authoring::endCard();
        }
        ImGui::Spacing();
    }

    // ── NPC Training & PolicyBrain (RL) Card ──
    {
        const json rlStatus = Game::rl().statusJson();
        const int rlStep = rlStatus.value("step_count", 0);
        const double rlReward = rlStatus.value("total_reward", 0.0);
        const size_t policyCount = rlStatus.contains("attached_policies") &&
                                           rlStatus["attached_policies"].is_object()
                                       ? rlStatus["attached_policies"].size()
                                       : 0;
        char rlBadge[64];
        std::snprintf(rlBadge, sizeof(rlBadge), "Step %d | R %.1f | %zu Brain",
                      rlStep, rlReward, policyCount);
        UI::Authoring::CardOptions rlOpts;
        rlOpts.badge = rlBadge;
        rlOpts.badge_color = policyCount > 0 ? t.success : t.text_muted;
        rlOpts.default_open = false;

        if (UI::Authoring::beginCard("npc_rl_training", "NPC Training & PolicyBrain (RL)", rlOpts)) {
            UI::Authoring::textRow("rl_entity", "NPC Entity", g_state.rl_entity, "map_npc_1");
            UI::Authoring::floatRow("rl_gx", "Goal X", &g_state.rl_goal_x, 0.5f, -160.0f, 160.0f, "%.1f",
                                    UI::Authoring::FieldMeta{nullptr, "m"});
            UI::Authoring::floatRow("rl_gz", "Goal Z", &g_state.rl_goal_z, 0.5f, -160.0f, 160.0f, "%.1f",
                                    UI::Authoring::FieldMeta{nullptr, "m"});
            UI::Authoring::intRow("rl_steps", "Max Steps", &g_state.rl_max_steps, 10, 5000);

            ImGui::Spacing();
            if (ImGui::Button("Reset Episode")) {
                json out;
                const auto res = rtapi::gameRlCommand(
                    "reset",
                    json{{"entity", g_state.rl_entity},
                         {"goal", {g_state.rl_goal_x, 0.0f, g_state.rl_goal_z}},
                         {"max_steps", g_state.rl_max_steps}},
                    out
                );
                g_state.status_is_error = !res.ok;
                g_state.status_message = res.ok
                                             ? ("RL episode reset for " + out.value("entity", g_state.rl_entity))
                                             : res.error;
            }
            ImGui::SameLine();
            if (ImGui::Button("Step Forward")) {
                json out;
                const auto res = rtapi::gameRlCommand(
                    "step",
                    json{{"action", {1.0f, 0.0f}}, {"substeps", 6}},
                    out
                );
                g_state.status_is_error = !res.ok;
                if (res.ok) {
                    char msg[128];
                    std::snprintf(msg, sizeof(msg), "RL step %d: reward=%.2f dist=%.2fm",
                                  out.value("step_count", 0),
                                  out.value("reward", 0.0),
                                  out.value("distance_to_goal", 0.0));
                    g_state.status_message = msg;
                } else {
                    g_state.status_message = res.error;
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("Attach Demo Policy")) {
                // Reactive 12 -> 2 goal-seeking + obstacle-avoiding PolicyBrain.
                json demoPolicy = {
                    {"layers", json::array({
                        json{
                            {"activation", "tanh"},
                            {"weights", json::array({
                                json::array({0.0, 1.4, 0.2, 0.0, 0.0, 0.3, 0.8, 0.3, 0.0, 0.0, 0.0, 0.0}),
                                json::array({1.8, 0.0, 0.0, 0.0, -0.6, -0.4, 0.0, 0.4, 0.6, 0.0, 0.0, 0.0})
                            })},
                            {"bias", json::array({0.35, 0.0})}
                        }
                    })}
                };
                json out;
                const auto res = rtapi::gameRlCommand(
                    "attach_policy",
                    json{{"entity", g_state.rl_entity}, {"policy", demoPolicy}},
                    out
                );
                g_state.status_is_error = !res.ok;
                g_state.status_message = res.ok
                                             ? ("Attached reactive Demo PolicyBrain to " + g_state.rl_entity)
                                             : res.error;
            }
            ImGui::SameLine();
            if (ImGui::Button("Detach Policy")) {
                json out;
                const auto res = rtapi::gameRlCommand(
                    "detach_policy",
                    json{{"entity", g_state.rl_entity}},
                    out
                );
                g_state.status_is_error = !res.ok;
                g_state.status_message = res.ok
                                             ? ("Detached PolicyBrain from " + g_state.rl_entity)
                                             : res.error;
            }
            UI::Authoring::endCard();
        }
        ImGui::Spacing();
    }

    // ── Prefab Library Card ──
    char badge[32];
    std::snprintf(badge, sizeof(badge), "%zu prefabs", g_state.prefab_ids.size());
    UI::Authoring::CardOptions prefOpts;
    prefOpts.badge = badge;
    prefOpts.badge_color = g_state.prefab_ids.empty() ? t.text_muted : t.accent;
    prefOpts.default_open = true;

    if (UI::Authoring::beginCard("prefab_lib", "Prefab Library (assets/prefabs)", prefOpts)) {
        char searchBuf[128] = {};
        std::snprintf(searchBuf, sizeof(searchBuf), "%s", g_state.search.c_str());
        ImGui::SetNextItemWidth((std::min)(ImGui::GetContentRegionAvail().x * 0.65f, t.font_size * 18.0f));
        if (ImGui::InputTextWithHint("##prefab_search", "Filter prefabs...", searchBuf, sizeof(searchBuf))) {
            g_state.search = searchBuf;
        }
        ImGui::SameLine();
        if (ImGui::Button("Refresh")) {
            refreshPrefabs();
        }
        ImGui::Spacing();

        if (g_state.prefab_ids.empty()) {
            UI::Authoring::validationBanner(
                UI::Authoring::Severity::Info,
                "No .rtprefab.json files found in assets/prefabs/."
            );
        } else {
            const int cols = (std::max)(
                1, static_cast<int>(ImGui::GetContentRegionAvail().x / (t.font_size * 15.0f))
            );
            if (ImGui::BeginTable("##prefab_grid", cols, ImGuiTableFlags_SizingStretchSame)) {
                for (const auto& id : g_state.prefab_ids) {
                    if (!matchesFilter(id, g_state.search)) {
                        continue;
                    }
                    ImGui::TableNextColumn();
                    ImGui::PushID(id.c_str());
                    ImGui::BeginGroup();
                    ImGui::TextUnformatted(id.c_str());
                    ImGui::BeginDisabled(!editing);
                    if (ImGui::SmallButton("+ Spawn")) {
                        spawnPrefabById(id);
                    }
                    ImGui::EndDisabled();
                    ImGui::EndGroup();
                    ImGui::PopID();
                }
                ImGui::EndTable();
            }
        }
        UI::Authoring::endCard();
    }

    ImGui::Spacing();

    // ── WorldBlueprint v1 Card ──
    UI::Authoring::CardOptions bpOpts;
    bpOpts.badge = "JSON / YAML";
    bpOpts.badge_color = t.text_muted;
    bpOpts.default_open = false;

    if (UI::Authoring::beginCard("world_blueprint", "WorldBlueprint v1", bpOpts)) {
        if (ImGui::Button("Export Current Scene")) {
            json exported;
            const auto res = rtapi::exportBlueprint(json::array(), exported);
            if (!res.ok) {
                g_state.status_is_error = true;
                g_state.status_message = res.error;
            } else {
                g_state.blueprint_text = exported.dump(2);
                g_state.status_is_error = false;
                g_state.status_message = "Exported current scene to WorldBlueprint JSON.";
            }
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(g_state.blueprint_text.empty());
        if (ImGui::Button("Copy")) {
            ImGui::SetClipboardText(g_state.blueprint_text.c_str());
            g_state.status_is_error = false;
            g_state.status_message = "Copied WorldBlueprint to clipboard.";
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(!editing);
        if (ImGui::Button("Apply Blueprint")) {
            json doc = json::parse(g_state.blueprint_text, nullptr, false);
            if (doc.is_discarded()) {
                json yamlDoc;
                const auto yres = rtapi::blueprintFromYaml(g_state.blueprint_text, yamlDoc);
                if (!yres.ok) {
                    g_state.status_is_error = true;
                    g_state.status_message = "Parse error (JSON/YAML): " + yres.error;
                } else {
                    doc = std::move(yamlDoc);
                }
            }
            if (doc.is_object()) {
                json out;
                const auto ares = rtapi::applyBlueprint(doc, out);
                g_state.status_is_error = !ares.ok;
                g_state.status_message = ares.ok ? "Applied WorldBlueprint to scene." : ares.error;
            } else if (!doc.is_discarded()) {
                g_state.status_is_error = true;
                g_state.status_message = "Blueprint root must be a JSON or YAML object.";
            }
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Clear")) {
            g_state.blueprint_text.clear();
        }
        ImGui::EndDisabled();

        ImGui::Spacing();
        const float boxH = (std::max)(t.font_size * 8.0f, ImGui::GetContentRegionAvail().y - t.font_size);
        ImGui::InputTextMultiline(
            "##bp_doc",
            g_state.blueprint_text.data(),
            g_state.blueprint_text.capacity() + 1,
            ImVec2(-1.0f, boxH),
            ImGuiInputTextFlags_CallbackResize,
            resizeStdStringCallback,
            &g_state.blueprint_text
        );
        UI::Authoring::endCard();
    }
}

} // namespace PrefabBlueprintPanel
