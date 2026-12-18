#include "UI/IntentPaletteUI.h"

#include "Api/RtApiCore.h"
#include "Api/RtApiRender.h"
#include "Api/RtApiBlueprint.h"
#include "Api/RtApiGame.h"
#include "Api/RtApiObserve.h"
#include "Api/RtApiPresentationTier.h"
#include "Game/GameRuntime.h"
#include "SceneSelection.h"
#include "UI/AuthoringKit.h"
#include "UIContext.h"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace IntentPaletteUI {
namespace {

using json = nlohmann::json;

struct PaletteItem {
    std::string label;
    std::string category;
    std::function<rtapi::Result(std::string& infoOut)> run;
    bool keep_open = false;
};

bool containsInsensitive(const std::string& text, const char* query) {
    if (query == nullptr || query[0] == '\0') {
        return true;
    }
    const std::string q(query);
    auto it = std::search(
        text.begin(), text.end(),
        q.begin(), q.end(),
        [](char a, char b) {
            return std::tolower(static_cast<unsigned char>(a)) ==
                   std::tolower(static_cast<unsigned char>(b));
        }
    );
    return it != text.end();
}

std::vector<std::string> fetchPrefabIds() {
    std::vector<std::string> ids;
    json out;
    if (!rtapi::listPrefabs(out).ok) {
        return ids;
    }
    const json* arr = nullptr;
    if (out.is_object() && out.contains("prefabs") && out["prefabs"].is_array()) {
        arr = &out["prefabs"];
    } else if (out.is_array()) {
        arr = &out;
    }
    if (!arr) {
        return ids;
    }
    for (const auto& entry : *arr) {
        if (entry.is_string()) {
            ids.push_back(entry.get<std::string>());
        } else if (entry.is_object() && entry.contains("id") && entry["id"].is_string()) {
            ids.push_back(entry["id"].get<std::string>());
        }
    }
    return ids;
}

std::vector<PaletteItem> buildCommands(const std::vector<std::string>& prefabIds) {
    std::vector<PaletteItem> items;
    items.push_back({"Undo last scene edit", "Edit", [](std::string&) { return rtapi::undo(); }});
    items.push_back({"Redo scene edit", "Edit", [](std::string&) { return rtapi::redo(); }});

    const bool playing = Game::playtestActive();
    items.push_back({
        playing ? "Stop Playtest" : "Start Playtest",
        "Playtest",
        [playing](std::string&) {
            json out;
            return rtapi::gamePlaytest(playing ? "stop" : "start", out);
        }
    });
    if (playing) {
        const bool paused = Game::playtest().paused;
        items.push_back({
            paused ? "Resume Playtest" : "Pause Playtest",
            "Playtest",
            [paused](std::string&) {
                json out;
                return rtapi::gamePlaytest(paused ? "resume" : "pause", out);
            }
        });
        items.push_back({
            "Restart Playtest",
            "Playtest",
            [](std::string&) {
                json out;
                return rtapi::gamePlaytest("restart", out);
            }
        });
    }

    items.push_back({"Request render", "Viewport", [](std::string&) { return rtapi::requestRender(); }});
    items.push_back({"Reset render accumulation", "Viewport", [](std::string&) { return rtapi::resetAccumulation(); }});

    const std::pair<const char*, const char*> tiers[] = {
        {"Render Tier: Automatic", "automatic"},
        {"Render Tier: Fast Raster (0-AS)", "fast_raster"},
        {"Render Tier: Hybrid RT + FSR", "hybrid_rayfusion_rt"},
        {"Render Tier: Full Vulkan RT + SVGF", "full_vulkan_rt"},
    };
    for (const auto& [label, id] : tiers) {
        items.push_back({
            label,
            "Render",
            [tierId = std::string(id)](std::string&) {
                json out;
                return rtapi::setPresentationTier(tierId, out);
            }
        });
    }

    const std::pair<const char*, const char*> modes[] = {
        {"Workspace: Scene & World", "scene_world"},
        {"Workspace: Terrain & Environment", "terrain_environment"},
        {"Workspace: Lookdev / Hair / Paint", "lookdev_hair_paint"},
        {"Workspace: Simulation & Physics", "sim_physics"},
        {"Workspace: Gameplay & UI", "gameplay_ui"},
    };
    for (const auto& [label, id] : modes) {
        items.push_back({
            label,
            "Workspace",
            [modeId = std::string(id)](std::string&) {
                json out;
                return rtapi::gameInspectorWorkspace(modeId, out);
            }
        });
    }

    items.push_back({
        "Verify Scene Invariants (observe.check_invariants)",
        "Verify",
        [](std::string& infoOut) {
            json out;
            const auto res = rtapi::observeCheckInvariants(json::object(), out);
            if (res.ok && out.is_object()) {
                const bool ok = out.value("ok", false);
                const int violations = out.value("violation_count", 0);
                infoOut = ok ? "Scene invariants passed (0 violations)."
                             : ("Scene invariants found " + std::to_string(violations) + " violation(s).");
            }
            return res;
        },
        true
    });

    items.push_back({
        "Create Playable Demo Scene (Map + NPCs + NavGrid + Rules)",
        "MapGen",
        [](std::string& infoOut) {
            json out;
            const auto res = rtapi::generateMap(
                json{{"preset", "arena"}, {"seed", 42}, {"npc_count", 3},
                     {"apply", true}, {"bake_nav", true}, {"playable_demo", true}},
                out
            );
            if (res.ok) {
                json dbgOut;
                rtapi::gameDebugOverlay(json{{"paths", true}}, dbgOut);
                infoOut = "Playable Demo Scene ready with 3D Nav/NPC overlay!";
            }
            return res;
        },
        true
    });
    items.push_back({
        "Generate Arena Map (blueprint.generate_map)",
        "MapGen",
        [](std::string& infoOut) {
            json out;
            const auto res = rtapi::generateMap(
                json{{"preset", "arena"}, {"seed", 42}, {"apply", true}, {"bake_nav", true}},
                out
            );
            if (res.ok && out.contains("metadata")) {
                infoOut = "Generated Arena map (" +
                          std::to_string(out["metadata"].value("mesh_count", 0)) + " meshes).";
            }
            return res;
        },
        true
    });
    items.push_back({
        "Generate Dungeon Map (blueprint.generate_map)",
        "MapGen",
        [](std::string& infoOut) {
            json out;
            const auto res = rtapi::generateMap(
                json{{"preset", "dungeon"}, {"seed", 101}, {"apply", true}, {"bake_nav", true}},
                out
            );
            if (res.ok && out.contains("metadata")) {
                infoOut = "Generated Dungeon map (" +
                          std::to_string(out["metadata"].value("mesh_count", 0)) + " meshes).";
            }
            return res;
        },
        true
    });
    items.push_back({
        "Bake Navigation Grid (game.navigation)",
        "Nav",
        [](std::string& infoOut) {
            json out;
            const auto res = rtapi::gameNavigationCommand("bake", json::object(), out);
            if (res.ok && out.is_object()) {
                infoOut = "Baked NavGrid (" + std::to_string(out.value("walkable_cells", 0)) +
                          " walkable cells).";
            }
            return res;
        },
        true
    });
    items.push_back({
        "RL: Reset NPC Episode (game.rl)",
        "RL",
        [](std::string& infoOut) {
            json out;
            const auto res = rtapi::gameRlCommand("reset", json::object(), out);
            if (res.ok && out.is_object()) {
                infoOut = "RL episode reset for " + out.value("entity", std::string("npc"));
            }
            return res;
        },
        true
    });
    items.push_back({
        "RL: Step NPC Episode (game.rl)",
        "RL",
        [](std::string& infoOut) {
            json out;
            const auto res = rtapi::gameRlCommand(
                "step", json{{"action", {1.0f, 0.0f}}, {"substeps", 6}}, out
            );
            if (res.ok && out.is_object()) {
                infoOut = "RL step " + std::to_string(out.value("step_count", 0)) +
                          " (dist=" + std::to_string(out.value("distance_to_goal", 0.0)) + ")";
            }
            return res;
        },
        true
    });
    items.push_back({
        "Build Game: Preflight Windows Profile",
        "Build",
        [](std::string& infoOut) {
            json out;
            const auto res = rtapi::gameBuildPackage(json{{"operation", "preflight"}}, out);
            if (res.ok) {
                infoOut = "Preflight started. See the Windows Build Profile for results.";
            }
            return res;
        },
        true
    });
    items.push_back({
        "Build Game: Build Windows ZIP",
        "Build",
        [](std::string& infoOut) {
            json out;
            const auto res = rtapi::gameBuildPackage(
                json{{"operation", "build"}, {"zip", true}}, out);
            if (res.ok) {
                infoOut = "Packaging started. See the Windows Build Profile for results.";
            }
            return res;
        },
        true
    });

    for (const auto& id : prefabIds) {
        items.push_back({
            "Spawn Prefab: " + id,
            "Prefab",
            [id](std::string&) {
                json out;
                return rtapi::instantiatePrefab(json(nullptr), json(id), json::object(), out);
            }
        });
    }

    return items;
}

} // namespace

void draw() {
    static bool open = false;
    static bool focus_filter = false;
    static char filter[160] = {};
    static int selected_index = 0;
    static std::string status_text;
    static bool status_is_error = false;
    static std::vector<std::string> cached_prefabs;

    ImGuiIO& io = ImGui::GetIO();
    if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_K)) {
        open = true;
        focus_filter = true;
        filter[0] = '\0';
        selected_index = 0;
        status_text.clear();
        status_is_error = false;
        cached_prefabs = fetchPrefabIds();
    }
    if (!open) {
        return;
    }

    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();
    ImGui::SetNextWindowSize(ImVec2(t.font_size * 34.0f, t.font_size * 26.0f),
                             ImGuiCond_FirstUseEver);
    if (focus_filter) {
        ImGui::SetNextWindowFocus();
    }
    if (!ImGui::Begin("Command & Intent Palette##intent_palette", &open,
                      ImGuiWindowFlags_NoCollapse)) {
        ImGui::End();
        return;
    }

    ImGui::SetNextItemWidth(-1.0f);
    if (focus_filter) {
        ImGui::SetKeyboardFocusHere();
        focus_filter = false;
    }
    ImGui::InputTextWithHint(
        "##intent_filter",
        "Search commands, workspaces, render tiers, prefabs... (Ctrl+K)",
        filter, sizeof(filter)
    );

    UIContext* context = rtapi::boundContext();
    ImGui::Spacing();
    if (context != nullptr && context->selection.hasSelection()) {
        const std::string tag = "@" + context->selection.selected.name;
        UI::Authoring::chip(tag.c_str(), t.accent);
        ImGui::SameLine();
        char posBuf[96];
        std::snprintf(posBuf, sizeof(posBuf), "(%.2f, %.2f, %.2f)",
                      context->selection.selected.position.x,
                      context->selection.selected.position.y,
                      context->selection.selected.position.z);
        ImGui::TextColored(t.text_muted, "%s", posBuf);
    } else {
        UI::Authoring::chip("No selection", t.text_muted);
    }

    if (!status_text.empty()) {
        UI::Authoring::validationBanner(
            status_is_error ? UI::Authoring::Severity::Error : UI::Authoring::Severity::Success,
            status_text.c_str()
        );
    }

    ImGui::Separator();

    const std::vector<PaletteItem> allItems = buildCommands(cached_prefabs);
    std::vector<const PaletteItem*> visible;
    visible.reserve(allItems.size());
    for (const auto& item : allItems) {
        if (containsInsensitive(item.label, filter) ||
            containsInsensitive(item.category, filter)) {
            visible.push_back(&item);
        }
    }

    const int visibleCount = static_cast<int>(visible.size());
    if (visibleCount > 0) {
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) {
            selected_index = (selected_index + 1) % visibleCount;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) {
            selected_index = (selected_index + visibleCount - 1) % visibleCount;
        }
        selected_index = std::clamp(selected_index, 0, visibleCount - 1);
    }

    const bool focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
    const PaletteItem* picked = nullptr;

    if (ImGui::BeginChild("##intent_list", ImVec2(0.0f, 0.0f), false)) {
        for (int i = 0; i < visibleCount; ++i) {
            const PaletteItem& item = *visible[static_cast<std::size_t>(i)];
            const bool isSel = (i == selected_index);
            ImGui::PushID(i);
            if (ImGui::Selectable(item.label.c_str(), isSel)) {
                selected_index = i;
                picked = &item;
            }
            ImGui::SameLine();
            const float catW = ImGui::CalcTextSize(item.category.c_str()).x + t.font_size;
            const float rightX = ImGui::GetWindowContentRegionMax().x - catW;
            if (rightX > ImGui::GetCursorPosX()) {
                ImGui::SetCursorPosX(rightX);
            }
            ImGui::TextColored(t.text_muted, "%s", item.category.c_str());
            ImGui::PopID();
        }
        if (visibleCount == 0) {
            ImGui::TextColored(t.text_muted, "No matching commands or prefabs.");
        }
    }
    ImGui::EndChild();

    if (focused && visibleCount > 0 && ImGui::IsKeyPressed(ImGuiKey_Enter)) {
        picked = visible[static_cast<std::size_t>(selected_index)];
    }
    if (picked) {
        std::string infoOut;
        const auto result = picked->run(infoOut);
        if (!result.ok) {
            status_is_error = true;
            status_text = result.error;
        } else {
            status_is_error = false;
            status_text = infoOut;
            if (!picked->keep_open) {
                open = false;
            }
        }
    }
    if (focused && ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        open = false;
    }

    ImGui::End();
}

} // namespace IntentPaletteUI
