#include "UI/GameStateUI.h"

#include "Api/RtApiGameState.h"
#include "Game/GameRuntime.h"
#include "Game/GameStateMachine.h"
#include "UI/AuthoringKit.h"
#include "imgui.h"
#include "json.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

namespace GameStateUI {
namespace {

using json = nlohmann::json;

struct StateRow {
    std::string name;
    bool allow_pause = false;
    bool freeze = false;
};

struct Draft {
    bool enabled = false;
    std::vector<StateRow> states;
    std::string initial = "playing";
    bool pause_freezes = true;
    bool pause_on_escape = true;
    int restart = 0; // 0 reload_scene, 1 reset_modules
};

struct State {
    Draft draft;
    json seen_authored;
    bool loaded = false;
    bool dirty = false;
    std::string error;
    std::string message;
    std::string new_state;
    std::string reason = "";
};

State &state() {
    static State value;
    return value;
}

const char *kRestartLabels[] = {"Reload scene", "Reset modules"};

Draft defaultDraft() {
    Draft d;
    d.enabled = true;
    for (const char *name : {"title", "playing", "paused", "won", "lost"}) {
        StateRow row;
        row.name = name;
        row.allow_pause = std::string(name) == "playing";
        row.freeze = std::string(name) == "paused";
        d.states.push_back(std::move(row));
    }
    return d;
}

Draft draftFromAuthored(const json &authored) {
    Draft d;
    if (!authored.is_object() || authored.empty()) {
        return d;
    }
    d.enabled = true;
    const auto names = [&](const char *key) {
        std::vector<std::string> out;
        const auto it = authored.find(key);
        if (it != authored.end() && it->is_array()) {
            for (const auto &item : *it) {
                if (item.is_string()) {
                    out.push_back(item.get<std::string>());
                }
            }
        }
        return out;
    };
    const auto allow = names("allow_pause_in");
    const auto freeze = names("freeze_in");
    for (const auto &name : names("states")) {
        StateRow row;
        row.name = name;
        row.allow_pause = std::find(allow.begin(), allow.end(), name) != allow.end();
        row.freeze = std::find(freeze.begin(), freeze.end(), name) != freeze.end();
        d.states.push_back(std::move(row));
    }
    if (const auto it = authored.find("initial"); it != authored.end() && it->is_string()) {
        d.initial = it->get<std::string>();
    }
    if (const auto it = authored.find("pause_freezes_simulation");
        it != authored.end() && it->is_boolean()) {
        d.pause_freezes = it->get<bool>();
    }
    if (const auto it = authored.find("pause_on_escape");
        it != authored.end() && it->is_boolean()) {
        d.pause_on_escape = it->get<bool>();
    }
    if (const auto it = authored.find("restart"); it != authored.end() && it->is_string()) {
        d.restart = it->get<std::string>() == "reset_modules" ? 1 : 0;
    }
    return d;
}

json draftToJson(const Draft &d) {
    if (!d.enabled) {
        return {{"game_state", nullptr}};
    }
    json states = json::array();
    json allow = json::array();
    json freeze = json::array();
    for (const auto &row : d.states) {
        states.push_back(row.name);
        if (row.allow_pause) {
            allow.push_back(row.name);
        }
        if (row.freeze) {
            freeze.push_back(row.name);
        }
    }
    return {{"game_state",
             {{"initial", d.initial},
              {"states", std::move(states)},
              {"pause_freezes_simulation", d.pause_freezes},
              {"restart", d.restart == 1 ? "reset_modules" : "reload_scene"},
              {"allow_pause_in", std::move(allow)},
              {"freeze_in", std::move(freeze)},
              {"pause_on_escape", d.pause_on_escape}}}};
}

void syncFromAuthored(State &s) {
    const json &authored = Game::gameStateAuthored();
    if (s.loaded && !s.dirty && authored == s.seen_authored) {
        return;
    }
    if (s.dirty && authored == s.seen_authored) {
        return; // the author is editing; the document did not change underneath
    }
    s.seen_authored = authored;
    s.draft = draftFromAuthored(authored);
    s.dirty = false;
    s.loaded = true;
}

bool inputText(const char *label, std::string &text) {
    char buffer[96] = {};
    std::snprintf(buffer, sizeof(buffer), "%s", text.c_str());
    if (ImGui::InputText(label, buffer, sizeof(buffer))) {
        text = buffer;
        return true;
    }
    return false;
}

void runOperation(State &s, const char *operation, const json &config = json::object()) {
    json output;
    const auto result = rtapi::gameStateCommand(operation, config, output);
    s.error = result.ok ? std::string() : result.error;
    s.message.clear();
}

void drawLiveStatus(State &s) {
    const json status = Game::gameStateStatus();
    ImGui::SeparatorText("Live");
    if (!status.value("configured", false)) {
        ImGui::TextDisabled("No game_state section is applied.");
        return;
    }
    ImGui::Text("State: %s   (previous: %s)", status.value("current", std::string()).c_str(),
                status.value("previous", std::string()).c_str());
    ImGui::Text("Time in state: %.1f s   Frozen: %s", status.value("time_in_state_s", 0.0),
                status.value("frozen", false) ? "yes" : "no");
    const std::string lose_reason = status.value("lose_reason", std::string());
    if (!lose_reason.empty()) {
        ImGui::Text("Lose reason: %s", lose_reason.c_str());
    }
    const bool paused = status.value("current", std::string()) == "paused";
    ImGui::BeginDisabled(paused || !status.value("can_pause", false));
    if (ImGui::Button("Pause")) {
        runOperation(s, "pause");
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!paused);
    if (ImGui::Button("Resume")) {
        runOperation(s, "resume");
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Win")) {
        runOperation(s, "win");
    }
    ImGui::SameLine();
    if (ImGui::Button("Lose")) {
        runOperation(s, "lose", {{"reason", "panel"}});
    }
    ImGui::SameLine();
    if (ImGui::Button("Restart")) {
        runOperation(s, "restart");
    }
}

} // namespace

void draw() {
    State &s = state();
    syncFromAuthored(s);
    const bool playtest = Game::playtestActive();

    UI::Authoring::CardOptions options;
    char badge[24] = {};
    if (s.draft.enabled) {
        std::snprintf(badge, sizeof(badge), "%zu", s.draft.states.size());
        options.badge = badge;
    }
    options.default_open = s.draft.enabled;
    options.tooltip = "Menu / playing / paused / won / lost state machine with pause and "
                      "restart. Inert when disabled. Saved with the project.";
    if (!UI::Authoring::beginCard("game_state", "Game State", options)) {
        return;
    }

    if (playtest) {
        ImGui::TextDisabled("Stop Playtest to edit the state machine.");
    }
    ImGui::BeginDisabled(playtest);

    if (ImGui::Checkbox("Enable game state machine", &s.draft.enabled)) {
        if (s.draft.enabled && s.draft.states.empty()) {
            s.draft = defaultDraft();
        }
        s.dirty = true;
    }
    if (s.draft.enabled) {
        if (ImGui::BeginCombo("Initial state", s.draft.initial.c_str())) {
            for (const auto &row : s.draft.states) {
                if (ImGui::Selectable(row.name.c_str(), row.name == s.draft.initial)) {
                    s.draft.initial = row.name;
                    s.dirty = true;
                }
            }
            ImGui::EndCombo();
        }
        s.dirty |= ImGui::Checkbox("Pause freezes simulation", &s.draft.pause_freezes);
        s.dirty |= ImGui::Checkbox("Esc toggles pause (Player)", &s.draft.pause_on_escape);
        if (ImGui::BeginCombo("Restart", kRestartLabels[s.draft.restart])) {
            for (int i = 0; i < 2; ++i) {
                if (ImGui::Selectable(kRestartLabels[i], i == s.draft.restart)) {
                    s.draft.restart = i;
                    s.dirty = true;
                }
            }
            ImGui::EndCombo();
        }

        ImGui::SeparatorText("States");
        for (std::size_t i = 0; i < s.draft.states.size();) {
            auto &row = s.draft.states[i];
            ImGui::PushID(static_cast<int>(i));
            ImGui::TextUnformatted(row.name.c_str());
            ImGui::SameLine(140.0f);
            s.dirty |= ImGui::Checkbox("Can pause here", &row.allow_pause);
            ImGui::SameLine();
            s.dirty |= ImGui::Checkbox("Freezes", &row.freeze);
            ImGui::SameLine();
            bool remove = false;
            if (ImGui::SmallButton("Remove")) {
                remove = true;
            }
            ImGui::PopID();
            if (remove && s.draft.states.size() > 1) {
                if (row.name == s.draft.initial) {
                    s.draft.initial = s.draft.states[i == 0 ? 1 : 0].name;
                }
                s.draft.states.erase(s.draft.states.begin() + static_cast<std::ptrdiff_t>(i));
                s.dirty = true;
            } else {
                ++i;
            }
        }
        inputText("##new_game_state", s.new_state);
        ImGui::SameLine();
        if (ImGui::Button("Add state") && !s.new_state.empty()) {
            const bool exists = std::any_of(s.draft.states.begin(), s.draft.states.end(),
                                            [&](const StateRow &r) { return r.name == s.new_state; });
            if (!exists) {
                StateRow row;
                row.name = s.new_state;
                s.draft.states.push_back(std::move(row));
                s.new_state.clear();
                s.dirty = true;
            }
        }
    }

    if (s.dirty) {
        ImGui::Spacing();
        if (ImGui::Button("Apply game state")) {
            json output;
            const auto result = rtapi::gameStateCommand("configure", draftToJson(s.draft), output);
            s.error = result.ok ? std::string() : result.error;
            s.message = result.ok ? "Game state applied." : std::string();
            if (result.ok) {
                s.dirty = false;
                s.loaded = false; // rebuild from the authored document next frame
            }
        }
        ImGui::SameLine();
        if (ImGui::Button("Revert")) {
            s.dirty = false;
            s.loaded = false;
            s.error.clear();
            s.message.clear();
        }
    }
    ImGui::EndDisabled();

    if (!s.error.empty()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, s.error.c_str());
    } else if (!s.message.empty()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Success, s.message.c_str());
    }

    if (playtest) {
        drawLiveStatus(s);
    }
    UI::Authoring::endCard();
}

} // namespace GameStateUI
