#include "UI/MapNpcAuthoringPanel.h"

#include "Api/RtApiProject.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiBlueprint.h"
#include "Api/RtApiGame.h"
#include "Core/RuntimeProjectHost.h"
#include "Game/GameNavigation.h"
#include "Game/GameNpc.h"
#include "Game/GameRl.h"
#include "Game/GameRuntime.h"
#include "Game/GameScript.h"
#include "ProjectManager.h"
#include "UI/AndroidReleasePanel.h"
#include "UI/AuthoringKit.h"
#include "UI/GameIdentityUI.h"
#include "imgui.h"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace MapNpcAuthoringPanel {
namespace {

using json = nlohmann::json;

struct PanelState {
    // Map generator
    int map_preset = 0;
    int map_seed = 42;
    float map_width = 36.0f;
    float map_depth = 36.0f;
    int map_density = 10;
    int map_npc_count = 3;
    bool map_auto_bake_nav = true;
    bool map_conform_terrain = true;
    std::string map_prefix = "map";

    // NavGrid settings
    float nav_cell_size = 0.25f;
    float nav_agent_radius = 0.45f;
    float nav_max_step = 0.6f;
    float nav_max_slope = 45.0f;

    // NPC Roster / RL
    std::string selected_npc = "map_npc_1";
    float goal_x = 0.0f;
    float goal_z = 0.0f;
    int rl_max_steps = 60;
    int rl_train_episodes = 15;

    std::string status_message;
    bool status_is_error = false;

    // Lua-style Gameplay Script editor
    std::string script_source =
        "-- Runs in Studio Playtest, Windows Player & Android Player\n"
        "function on_event(event, target, value)\n"
        "  if event == \"npc.spotted\" then\n"
        "    set_var(\"alerts\", get_var(\"alerts\") + 1)\n"
        "    toast(\"Alert #\" .. get_var(\"alerts\") .. \" from \" .. target, 2.5)\n"
        "    log(\"Spotted by \" .. target)\n"
        "  elseif event == \"game.win\" then\n"
        "    toast(\"Mission Complete!\", 3.5)\n"
        "  end\n"
        "end\n";

    std::string script_project;
    std::string script_baseline;
    std::string build_project;
    json build_baseline;
    std::string build_title;
    std::string build_version;
    std::vector<std::string> build_scenes;
    bool build_draft_changed = false;
};

PanelState g_state;

json buildReactiveDemoPolicy() {
    return json{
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
}

json mutatePolicy(const json& base, float sigma, std::mt19937& rng) {
    std::normal_distribution<float> noise(0.0f, sigma);
    json out = base;
    for (auto& layer : out["layers"]) {
        for (auto& row : layer["weights"]) {
            for (auto& v : row) {
                v = v.get<float>() + noise(rng);
            }
        }
        for (auto& b : layer["bias"]) {
            b = b.get<float>() + noise(rng);
        }
    }
    return out;
}

bool evaluatePolicyLocal(const json& policy, const std::vector<float>& obs, float& out_move, float& out_turn) {
    Game::PolicyNetwork net;
    std::string err;
    if (!net.loadFromJson(policy, err)) {
        return false;
    }
    std::vector<float> act;
    if (!net.evaluate(obs, act) || act.size() < 2) {
        return false;
    }
    out_move = act[0];
    out_turn = act[1];
    return true;
}

double rolloutPolicyInStudio(const std::string& entity,
                             const json& policy,
                             float goal_x,
                             float goal_z,
                             int max_steps,
                             std::string& error) {
    json resetOut;
    const auto rres = rtapi::gameRlCommand(
        "reset",
        json{{"entity", entity}, {"goal", {goal_x, 0.0f, goal_z}}, {"max_steps", max_steps}},
        resetOut
    );
    if (!rres.ok) {
        error = rres.error;
        return -1e9;
    }
    std::vector<float> obs;
    if (resetOut.contains("observation") && resetOut["observation"].is_array()) {
        for (const auto& v : resetOut["observation"]) {
            obs.push_back(v.is_number() ? v.get<float>() : 0.0f);
        }
    }
    double total_r = 0.0;
    for (int s = 0; s < max_steps; ++s) {
        float mv = 0.0f;
        float tn = 0.0f;
        if (!evaluatePolicyLocal(policy, obs, mv, tn)) {
            break;
        }
        json stepOut;
        const auto sres = rtapi::gameRlCommand(
            "step",
            json{{"action", {mv, tn}}, {"substeps", 6}},
            stepOut
        );
        if (!sres.ok) {
            error = sres.error;
            break;
        }
        total_r += stepOut.value("reward", 0.0);
        obs.clear();
        if (stepOut.contains("observation") && stepOut["observation"].is_array()) {
            for (const auto& v : stepOut["observation"]) {
                obs.push_back(v.is_number() ? v.get<float>() : 0.0f);
            }
        }
        if (stepOut.value("done", false)) {
            break;
        }
    }
    return total_r;
}

void drawMapAndNavTab(const UI::Authoring::ThemeTokens& t, bool editing) {
    static const char* kMapPresets[] = {"arena", "dungeon", "village", "obstacle_course"};
    static const char* kMapPresetLabels[] = {"Arena", "Dungeon", "Village", "Obstacle Course"};

    UI::Authoring::CardOptions mapOpts;
    mapOpts.badge = kMapPresetLabels[std::clamp(g_state.map_preset, 0, 3)];
    mapOpts.badge_color = t.accent;
    mapOpts.default_open = true;

    if (UI::Authoring::beginCard("map_gen_card", "Procedural Map Generator", mapOpts)) {
        UI::Authoring::comboRow("mg_preset", "Preset", &g_state.map_preset, kMapPresetLabels, 4);
        UI::Authoring::intRow("mg_seed", "Seed", &g_state.map_seed, 0, 999999);
        UI::Authoring::floatRow("mg_w", "Width", &g_state.map_width, 1.0f, 12.0f, 160.0f, "%.0f",
                                UI::Authoring::FieldMeta{nullptr, "m"});
        UI::Authoring::floatRow("mg_d", "Depth", &g_state.map_depth, 1.0f, 12.0f, 160.0f, "%.0f",
                                UI::Authoring::FieldMeta{nullptr, "m"});
        UI::Authoring::intRow("mg_density", "Density", &g_state.map_density, 2, 40);
        UI::Authoring::intRow("mg_npcs", "Patrol NPCs", &g_state.map_npc_count, 0, 12);
        UI::Authoring::textRow("mg_prefix", "Name Prefix", g_state.map_prefix, "map");
        UI::Authoring::checkboxRow("mg_bake", "Auto-Bake NavGrid", &g_state.map_auto_bake_nav);
        UI::Authoring::checkboxRow("mg_terrain", "Conform to Terrain (Open World)", &g_state.map_conform_terrain);

        ImGui::Spacing();
        ImGui::BeginDisabled(!editing);
        if (ImGui::Button("Create Playable Demo Scene")) {
            json cfg = {
                {"preset", kMapPresets[std::clamp(g_state.map_preset, 0, 3)]},
                {"seed", g_state.map_seed},
                {"width", g_state.map_width},
                {"depth", g_state.map_depth},
                {"density", g_state.map_density},
                {"npc_count", (std::max)(2, g_state.map_npc_count)},
                {"prefix", g_state.map_prefix},
                {"apply", true},
                {"bake_nav", true},
                {"conform_to_terrain", g_state.map_conform_terrain},
                {"playable_demo", true}
            };
            json out;
            const auto res = rtapi::generateMap(cfg, out);
            g_state.status_is_error = !res.ok;
            if (res.ok) {
                json dbgOut;
                rtapi::gameDebugOverlay(json{{"paths", true}}, dbgOut);
                g_state.status_message = "Playable Demo Scene ready! Nav/NPC 3D overlay enabled — press Play.";
            } else {
                g_state.status_message = res.error;
            }
        }
        ImGui::SameLine();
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
                {"bake_nav", g_state.map_auto_bake_nav},
                {"conform_to_terrain", g_state.map_conform_terrain}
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
        UI::Authoring::endCard();
    }

    ImGui::Spacing();

    const json navStatus = Game::navigation().statusJson();
    const bool navBaked = navStatus.value("baked", false);
    const int walkable = navStatus.value("walkable_cells", 0);
    const int blocked = navStatus.value("blocked_cells", 0);
    const int gw = navStatus.value("width", 0);
    const int gd = navStatus.value("depth", 0);

    char navBadge[64];
    if (navBaked) {
        std::snprintf(navBadge, sizeof(navBadge), "%dx%d | %d walkable", gw, gd, walkable);
    } else {
        std::snprintf(navBadge, sizeof(navBadge), "Not baked");
    }
    UI::Authoring::CardOptions navOpts;
    navOpts.badge = navBadge;
    navOpts.badge_color = navBaked ? t.success : t.text_muted;
    navOpts.default_open = true;

    if (UI::Authoring::beginCard("nav_grid_card", "Navigation Grid (Terrain + Meshes)", navOpts)) {
        UI::Authoring::floatRow("nav_cell", "Cell Size", &g_state.nav_cell_size, 0.05f, 0.25f, 8.0f, "%.2f",
                                UI::Authoring::FieldMeta{nullptr, "m"});
        UI::Authoring::floatRow("nav_rad", "Agent Radius", &g_state.nav_agent_radius, 0.05f, 0.1f, 4.0f, "%.2f",
                                UI::Authoring::FieldMeta{nullptr, "m"});
        UI::Authoring::floatRow("nav_step", "Max Step Height", &g_state.nav_max_step, 0.05f, 0.1f, 3.0f, "%.2f",
                                UI::Authoring::FieldMeta{nullptr, "m"});
        UI::Authoring::floatRow("nav_slope", "Max Slope", &g_state.nav_max_slope, 1.0f, 5.0f, 85.0f, "%.0f",
                                UI::Authoring::FieldMeta{nullptr, "deg"});

        ImGui::Spacing();
        if (ImGui::Button("Bake NavGrid")) {
            json out;
            const auto res = rtapi::gameNavigationCommand(
                "bake",
                json{{"cell_size", g_state.nav_cell_size},
                     {"agent_radius", g_state.nav_agent_radius},
                     {"max_step_height", g_state.nav_max_step},
                     {"max_slope_deg", g_state.nav_max_slope}},
                out
            );
            g_state.status_is_error = !res.ok;
            g_state.status_message = res.ok
                                         ? ("Baked NavGrid (" + std::to_string(out.value("walkable_cells", 0)) +
                                            " walkable, " + std::to_string(out.value("blocked_cells", 0)) + " blocked).")
                                         : res.error;
        }
        ImGui::SameLine();
        if (ImGui::Button("Clear NavGrid")) {
            json out;
            rtapi::gameNavigationCommand("clear", json::object(), out);
            g_state.status_is_error = false;
            g_state.status_message = "Cleared NavGrid.";
        }
        ImGui::SameLine();
        const bool pathsOn = rtapi::gameDebugOverlaySettings().paths;
        if (ImGui::Button(pathsOn ? "Hide 3D Nav/NPC Overlay" : "Show 3D Nav/NPC Overlay")) {
            json dbgOut;
            rtapi::gameDebugOverlay(json{{"paths", !pathsOn}}, dbgOut);
        }
        if (navBaked) {
            ImGui::SameLine();
            char blkBuf[32];
            std::snprintf(blkBuf, sizeof(blkBuf), "%d blocked", blocked);
            UI::Authoring::chip(blkBuf, t.text_muted);
        }
        UI::Authoring::endCard();
    }
}

void drawNpcRosterTab(const UI::Authoring::ThemeTokens& t) {
    const json npcStatus = Game::npcStatusJson();
    const json rlStatus = Game::rl().statusJson();
    const json attached = rlStatus.value("attached_policies", json::object());
    const json agents = npcStatus.value("agents", json::object());

    if (!agents.is_object() || agents.empty()) {
        UI::Authoring::validationBanner(
            UI::Authoring::Severity::Info,
            "No NPC agents in scene yet. Generate a map or add 'NPC Agent' in Game Inspector."
        );
        return;
    }

    if (ImGui::BeginTable("##npc_roster_tbl", 5,
                          ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Entity");
        ImGui::TableSetupColumn("Role");
        ImGui::TableSetupColumn("State");
        ImGui::TableSetupColumn("Brain");
        ImGui::TableSetupColumn("Actions");
        ImGui::TableHeadersRow();

        for (auto it = agents.begin(); it != agents.end(); ++it) {
            const std::string& name = it.key();
            const json& ag = it.value();
            const bool hasBrain = attached.is_object() && attached.contains(name);

            ImGui::TableNextRow();
            ImGui::PushID(name.c_str());

            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(name.c_str());

            ImGui::TableSetColumnIndex(1);
            ImGui::TextUnformatted(ag.value("role", std::string("patrol")).c_str());
            json team = json::object();
            if (ag.contains("decision") && ag["decision"].is_object()) {
                const json candidate = ag["decision"].value("team", json::object());
                if (candidate.is_object()) {
                    team = candidate;
                }
            }
            const std::string group = team.value("group", std::string());
            if (!group.empty()) {
                ImGui::TextDisabled("%s%s%s", group.c_str(),
                                    team.value("leader", std::string()).empty() ? "" : " | ",
                                    team.value("leader", std::string()).c_str());
            }
            const std::string duty = team.value("duty", std::string());
            if (!duty.empty() && duty != "auto") {
                ImGui::TextDisabled("duty: %s", duty.c_str());
            }

            ImGui::TableSetColumnIndex(2);
            UI::Authoring::chip(ag.value("state", std::string("idle")).c_str(), t.accent);

            ImGui::TableSetColumnIndex(3);
            UI::Authoring::chip(hasBrain ? "PolicyBrain" : "FSM", hasBrain ? t.success : t.text_muted);

            ImGui::TableSetColumnIndex(4);
            if (ImGui::SmallButton("Select")) {
                g_state.selected_npc = name;
                rtapi::selectObject(name);
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("Go Goal")) {
                json out;
                const auto res = rtapi::gameNpcCommand(
                    "set_goal",
                    json{{"entity", name}, {"goal", {g_state.goal_x, 0.0f, g_state.goal_z}}},
                    out
                );
                g_state.status_is_error = !res.ok;
                g_state.status_message = res.ok ? ("Sent " + name + " to goal.") : res.error;
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }

    ImGui::Spacing();
    UI::Authoring::floatRow("roster_gx", "Target Goal X", &g_state.goal_x, 0.5f, -160.0f, 160.0f, "%.1f",
                            UI::Authoring::FieldMeta{nullptr, "m"});
    UI::Authoring::floatRow("roster_gz", "Target Goal Z", &g_state.goal_z, 0.5f, -160.0f, 160.0f, "%.1f",
                            UI::Authoring::FieldMeta{nullptr, "m"});
}

void drawRlTrainingTab(const UI::Authoring::ThemeTokens& t) {
    const json npcStatus = Game::npcStatusJson();
    const json agents = npcStatus.value("agents", json::object());
    std::vector<std::string> npcNames;
    if (agents.is_object()) {
        for (auto it = agents.begin(); it != agents.end(); ++it) {
            npcNames.push_back(it.key());
        }
    }
    if (!npcNames.empty() &&
        std::find(npcNames.begin(), npcNames.end(), g_state.selected_npc) == npcNames.end()) {
        g_state.selected_npc = npcNames.front();
    }

    const json rlStatus = Game::rl().statusJson();
    const int stepCount = rlStatus.value("step_count", 0);
    const double totalReward = rlStatus.value("total_reward", 0.0);
    const bool hasPolicy = Game::rl().hasPolicy(g_state.selected_npc);

    char badge[64];
    std::snprintf(badge, sizeof(badge), "Step %d | R %.2f | %s",
                  stepCount, totalReward, hasPolicy ? "Brain ON" : "Brain OFF");
    UI::Authoring::CardOptions rlOpts;
    rlOpts.badge = badge;
    rlOpts.badge_color = hasPolicy ? t.success : t.text_muted;
    rlOpts.default_open = true;

    if (UI::Authoring::beginCard("rl_train_card", "In-Studio RL Training & PolicyBrain", rlOpts)) {
        UI::Authoring::referencePickerRow("rl_npc_pick", "NPC Entity", g_state.selected_npc, npcNames);
        UI::Authoring::floatRow("rl_gx", "Goal X", &g_state.goal_x, 0.5f, -160.0f, 160.0f, "%.1f",
                                UI::Authoring::FieldMeta{nullptr, "m"});
        UI::Authoring::floatRow("rl_gz", "Goal Z", &g_state.goal_z, 0.5f, -160.0f, 160.0f, "%.1f",
                                UI::Authoring::FieldMeta{nullptr, "m"});
        UI::Authoring::intRow("rl_steps", "Max Steps / Ep", &g_state.rl_max_steps, 10, 500);
        UI::Authoring::intRow("rl_eps", "Quick Train Episodes", &g_state.rl_train_episodes, 3, 40);

        ImGui::Spacing();
        if (ImGui::Button("Quick Train (In-Studio)")) {
            std::mt19937 rng(42);
            json best = buildReactiveDemoPolicy();
            std::string err;
            double bestR = rolloutPolicyInStudio(
                g_state.selected_npc, best, g_state.goal_x, g_state.goal_z, g_state.rl_max_steps, err
            );
            float sigma = 0.22f;
            for (int ep = 0; ep < g_state.rl_train_episodes && err.empty(); ++ep) {
                json cand = mutatePolicy(best, sigma, rng);
                const double r = rolloutPolicyInStudio(
                    g_state.selected_npc, cand, g_state.goal_x, g_state.goal_z, g_state.rl_max_steps, err
                );
                if (r > bestR) {
                    best = std::move(cand);
                    bestR = r;
                }
                sigma = (std::max)(0.05f, sigma * 0.94f);
            }
            if (!err.empty()) {
                g_state.status_is_error = true;
                g_state.status_message = err;
            } else {
                json attachOut;
                const auto ares = rtapi::gameRlCommand(
                    "attach_policy",
                    json{{"entity", g_state.selected_npc}, {"policy", best}},
                    attachOut
                );
                g_state.status_is_error = !ares.ok;
                if (ares.ok) {
                    char msg[160];
                    std::snprintf(msg, sizeof(msg),
                                  "Trained & attached PolicyBrain to '%s' (%d ep, best reward=%.2f).",
                                  g_state.selected_npc.c_str(), g_state.rl_train_episodes, bestR);
                    g_state.status_message = msg;
                } else {
                    g_state.status_message = ares.error;
                }
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset")) {
            json out;
            const auto res = rtapi::gameRlCommand(
                "reset",
                json{{"entity", g_state.selected_npc},
                     {"goal", {g_state.goal_x, 0.0f, g_state.goal_z}},
                     {"max_steps", g_state.rl_max_steps}},
                out
            );
            g_state.status_is_error = !res.ok;
            g_state.status_message = res.ok ? "Reset RL episode." : res.error;
        }
        ImGui::SameLine();
        if (ImGui::Button("Step")) {
            json out;
            const auto res = rtapi::gameRlCommand(
                "step", json{{"action", {1.0f, 0.0f}}, {"substeps", 6}}, out
            );
            g_state.status_is_error = !res.ok;
            g_state.status_message = res.ok ? "Stepped RL episode." : res.error;
        }
        ImGui::SameLine();
        if (ImGui::Button("Attach Demo")) {
            json out;
            const auto res = rtapi::gameRlCommand(
                "attach_policy",
                json{{"entity", g_state.selected_npc}, {"policy", buildReactiveDemoPolicy()}},
                out
            );
            g_state.status_is_error = !res.ok;
            g_state.status_message = res.ok ? ("Attached Demo PolicyBrain to " + g_state.selected_npc) : res.error;
        }
        ImGui::SameLine();
        if (ImGui::Button("Detach")) {
            json out;
            rtapi::gameRlCommand("detach_policy", json{{"entity", g_state.selected_npc}}, out);
            g_state.status_is_error = false;
            g_state.status_message = "Detached PolicyBrain from " + g_state.selected_npc;
        }
        UI::Authoring::endCard();
    }
}

int resizeScriptStringCb(ImGuiInputTextCallbackData* data) {
    if (data->EventFlag == ImGuiInputTextFlags_CallbackResize) {
        auto* str = static_cast<std::string*>(data->UserData);
        str->resize(static_cast<std::size_t>(data->BufTextLen));
        data->Buf = str->data();
    }
    return 0;
}

void drawGameplayScriptTab(const UI::Authoring::ThemeTokens& t) {
    json st;
    const auto status = rtapi::gameScriptCommand("status", json::object(), st);
    if (!status.ok) {
        ImGui::TextWrapped("%s", status.error.c_str());
        return;
    }
    const auto project = ProjectManager::getInstance().getCurrentFilePath();
    const auto source = st.value("source", std::string());
    if (project != g_state.script_project ||
        (source != g_state.script_baseline && g_state.script_source == g_state.script_baseline)) {
        g_state.script_project = project;
        g_state.script_baseline = source;
        g_state.script_source = source;
    }
    const bool loaded = st.value("loaded", false);
    bool enabled = st.value("enabled", true);
    const bool hasTick = st.value("has_on_tick", false);
    const bool hasEvent = st.value("has_on_event", false);

    UI::Authoring::CardOptions opts;
    opts.badge = loaded ? "Loaded" : "Empty";
    opts.badge_color = loaded ? t.success : t.text_muted;
    opts.default_open = true;

    if (UI::Authoring::beginCard("lua_script_card", "Runtime Gameplay Script (Lua-style)", opts)) {
        if (ImGui::Checkbox("Enabled##script_en", &enabled)) {
            json out;
            const auto result = rtapi::gameScriptCommand("set_enabled", {{"enabled", enabled}}, out);
            g_state.status_is_error = !result.ok;
            g_state.status_message = result.ok ? "Save the project to keep this setting."
                                               : result.error;
        }
        ImGui::SameLine();
        UI::Authoring::chip(hasEvent ? "on_event: YES" : "on_event: -", hasEvent ? t.accent : t.text_muted);
        ImGui::SameLine();
        UI::Authoring::chip(hasTick ? "on_tick: YES" : "on_tick: -", hasTick ? t.accent : t.text_muted);

        ImGui::Spacing();
        if (ImGui::SmallButton("Template: Stealth Alert")) {
            g_state.script_source =
                "function on_event(event, target, value)\n"
                "  if event == \"npc.spotted\" then\n"
                "    set_var(\"alerts\", get_var(\"alerts\") + 1)\n"
                "    toast(\"Alert #\" .. get_var(\"alerts\") .. \" from \" .. target, 2.5)\n"
                "    npc_set_state(target, \"chase\")\n"
                "  elseif event == \"game.win\" then\n"
                "    toast(\"Victory! Alerts: \" .. get_var(\"alerts\"), 3.5)\n"
                "  end\n"
                "end\n";
        }
        ImGui::SameLine();
        if (ImGui::SmallButton("Template: Patrol Commander")) {
            g_state.script_source =
                "local timer = 0\n"
                "function on_tick(dt)\n"
                "  timer = timer + dt\n"
                "  if timer >= 8 then\n"
                "    timer = 0\n"
                "    npc_set_goal(\"map_npc_1\", 0, 0, 0)\n"
                "    log(\"Commanded map_npc_1 to center\")\n"
                "  end\n"
                "end\n";
        }

        ImGui::Spacing();
        if (ImGui::Button("Apply Script")) {
            json out;
            const auto res = rtapi::gameScriptCommand("load", json{{"source", g_state.script_source}}, out);
            g_state.status_is_error = !res.ok;
            g_state.status_message = res.ok ? "Script applied. Save the project to keep it."
                                            : res.error;
            if (res.ok) {
                g_state.script_baseline = g_state.script_source;
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Revert Draft")) {
            g_state.script_baseline = source;
            g_state.script_source = source;
        }

        ImGui::Spacing();
        const float edH = (std::max)(t.font_size * 8.0f, ImGui::GetContentRegionAvail().y * 0.62f);
        ImGui::InputTextMultiline(
            "##lua_script_editor",
            g_state.script_source.data(),
            g_state.script_source.capacity() + 1,
            ImVec2(-1.0f, edH),
            ImGuiInputTextFlags_CallbackResize | ImGuiInputTextFlags_AllowTabInput,
            resizeScriptStringCb,
            &g_state.script_source
        );

        if (st.contains("log") && st["log"].is_array() && !st["log"].empty()) {
            ImGui::Spacing();
            ImGui::TextColored(t.text_muted, "Script Log:");
            for (const auto& line : st["log"]) {
                if (line.is_string()) {
                    ImGui::TextUnformatted(line.get_ref<const std::string&>().c_str());
                }
            }
        }
        UI::Authoring::endCard();
    }
}

void drawBuildGameTab(const UI::Authoring::ThemeTokens& t) {
    GameIdentityUI::draw();
    auto &state = g_state;
    auto &projects = ProjectManager::getInstance();
    const auto project = projects.getCurrentFilePath();
    json report;
    const auto status = rtapi::gameBuildPackage({{"operation", "status"}}, report);
    if (!status.ok) {
        ImGui::TextWrapped("%s", status.error.c_str());
        return;
    }
    const auto profile = report.value("profile", json());
    const auto reset_draft = [&] {
        state.build_baseline = profile;
        state.build_title = profile.is_null() ? projects.getProjectName()
                                              : profile["title"].get<std::string>();
        state.build_version = profile.is_null() ? "1.0.0" : profile["version"].get<std::string>();
        state.build_scenes.clear();
        if (!profile.is_null()) {
            state.build_scenes = profile["scenes"].get<std::vector<std::string>>();
        } else if (!project.empty()) {
            state.build_scenes.push_back(AppRuntime::projectPathToUtf8(
                AppRuntime::projectPathFromUtf8(project).filename()));
        }
        state.build_draft_changed = false;
    };
    if (project != state.build_project ||
        (profile != state.build_baseline && !state.build_draft_changed) ||
        state.build_version.empty() && !state.build_draft_changed) {
        state.build_project = project;
        reset_draft();
    }

    UI::Authoring::CardOptions opts;
    opts.default_open = true;
    if (!UI::Authoring::beginCard("build_game_card", "Windows Build Profile", opts)) {
        return;
    }
    state.build_draft_changed |= UI::Authoring::textRow(
        "bg_name", "Game Title", state.build_title, "My Game");
    state.build_draft_changed |= UI::Authoring::textRow(
        "bg_version", "Version", state.build_version, "1.0.0");
    ImGui::TextWrapped("Paths are relative to this project's folder. The first scene opens in Player.");
    size_t remove = state.build_scenes.size();
    size_t startup = state.build_scenes.size();
    for (size_t index = 0; index < state.build_scenes.size(); ++index) {
        ImGui::PushID(static_cast<int>(index));
        state.build_draft_changed |= UI::Authoring::textRow(
            "scene", index == 0 ? "Startup Scene" : "Scene", state.build_scenes[index], "level.rtp");
        if (index != 0 && ImGui::SmallButton("Set as Startup")) {
            startup = index;
        }
        if (index != 0) {
            ImGui::SameLine();
        }
        if (ImGui::SmallButton("Remove Scene")) {
            remove = index;
        }
        ImGui::PopID();
    }
    if (remove < state.build_scenes.size()) {
        state.build_scenes.erase(state.build_scenes.begin() + remove);
        state.build_draft_changed = true;
    } else if (startup < state.build_scenes.size()) {
        std::rotate(state.build_scenes.begin(), state.build_scenes.begin() + startup,
                    state.build_scenes.begin() + startup + 1);
        state.build_draft_changed = true;
    }
    if (state.build_scenes.size() < 64 && ImGui::Button("Add Scene")) {
        state.build_scenes.emplace_back();
        state.build_draft_changed = true;
    }
    const bool conflict = profile != state.build_baseline;
    if (conflict) {
        ImGui::TextWrapped("The committed profile changed. Revert the draft to reload it.");
    }
    ImGui::BeginDisabled(conflict || (!profile.is_null() && !state.build_draft_changed));
    if (ImGui::Button("Apply Profile")) {
        json result_data;
        const auto result = rtapi::gameBuildPackage(
            {{"operation", "configure"}, {"profile", {
                {"title", state.build_title}, {"version", state.build_version},
                {"scenes", state.build_scenes}}}}, result_data);
        state.status_is_error = !result.ok;
        state.status_message = result.ok ? "Profile applied. Save the project before building."
                                          : result.error;
        if (result.ok) {
            state.build_baseline = result_data["profile"];
            state.build_scenes = state.build_baseline["scenes"].get<std::vector<std::string>>();
            state.build_draft_changed = false;
        }
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Revert Draft")) {
        reset_draft();
    }

    ImGui::BeginDisabled(project.empty() || state.build_draft_changed);
    if (ImGui::Button("Save Project")) {
        const auto result = rtapi::saveProject();
        state.status_is_error = !result.ok;
        state.status_message = result.ok ? "Project saved." : result.error;
    }
    ImGui::EndDisabled();

    const auto job_state = report.value("state", std::string());
    const auto run = [&](const char *operation, bool zip = false) {
        json result_data;
        const auto result = rtapi::gameBuildPackage(
            {{"operation", operation}, {"zip", zip}}, result_data);
        state.status_is_error = !result.ok;
        state.status_message = result.ok
            ? result_data.value("state", std::string()) == "player_started"
                ? "Player started with the startup scene."
                : "Package job started."
            : result.error;
    };
    ImGui::BeginDisabled(project.empty() || profile.is_null() || state.build_draft_changed ||
                         projects.hasUnsavedChanges() || job_state == "running");
    if (ImGui::Button("Preflight")) {
        run("preflight");
    }
    ImGui::SameLine();
    if (ImGui::Button("Test in Player")) {
        run("test");
    }
    ImGui::SameLine();
    if (ImGui::Button("Build ZIP")) {
        run("build", true);
    }
    ImGui::EndDisabled();

    if (job_state == "running") {
        ImGui::TextUnformatted("Package job running...");
    } else if (job_state == "succeeded") {
        if (report.value("preflight_only", false)) {
            ImGui::TextUnformatted("Scene preflight passed.");
        } else {
            const auto destination = report.value("zip_path", std::string());
            ImGui::TextWrapped("Package ready: %s", destination.c_str());
        }
    } else if (job_state == "failed") {
        ImGui::TextColored(t.error, "Package job failed. See output below.");
    }
    const auto log = report.value("log", std::string());
    if (!log.empty() && ImGui::TreeNode("Packager Output")) {
        ImGui::TextWrapped("%s", log.c_str());
        ImGui::TreePop();
    }
    UI::Authoring::endCard();
}

} // namespace

void draw() {
    const UI::Authoring::ThemeTokens t = UI::Authoring::tokens();
    const bool editing = !Game::playtestActive();

    if (!g_state.status_message.empty()) {
        UI::Authoring::validationBanner(
            g_state.status_is_error ? UI::Authoring::Severity::Error
                                    : UI::Authoring::Severity::Success,
            g_state.status_message.c_str()
        );
    }

    if (ImGui::BeginTabBar("##map_npc_ai_tabs")) {
        if (ImGui::BeginTabItem("Map & NavGrid")) {
            drawMapAndNavTab(t, editing);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("NPC Roster")) {
            drawNpcRosterTab(t);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("RL Training & PolicyBrain")) {
            drawRlTrainingTab(t);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Gameplay Script (Lua)")) {
            drawGameplayScriptTab(t);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Build Game")) {
            drawBuildGameTab(t);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Android Release")) {
            AndroidReleasePanel::draw();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
}

} // namespace MapNpcAuthoringPanel
