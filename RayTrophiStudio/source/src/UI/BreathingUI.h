#pragma once

#include "../Game/BreathingProfile.h"
#include "Api/RtApiGame.h"
#include "Game/GameRuntime.h"
#include "UI/AuthoringKit.h"
#include "imgui.h"

namespace GameDesignUI {
inline void drawBreathing(const std::string& project) {
    using namespace UI::Authoring;
    using Game::Breath::Json;
    using Game::Breath::Profile;
    static Profile draft;
    static Json previous;
    static std::string path, error;
    static int pace = 0;
    const auto current = Game::Breath::effective();
    CardOptions opts;
    opts.badge = current.enabled ? "On" : "Off";
    opts.default_open = false;
    opts.tooltip = "Player breathing, exertion, recovery and cold air condensation";
    if (!beginCard("player_breathing", "Player Breathing", opts)) {
        return;
    }
    const auto saved = current.json();
    if (path != project || previous != saved) {
        draft = current;
        previous = saved;
        path = project;
        error.clear();
    }
    const bool live = Game::playtestActive();
    ImGui::BeginDisabled(live);
    checkboxRow("enabled", "Enable breathing", &draft.enabled);
    if (draft.enabled) {
        ImGui::TextWrapped("Seconds between breaths at each pace in mild air.");
        floatRow("idle_s", "Rest", &draft.idle, .05f, 1.2f, 12.f, "%.2f", {.unit = "s"});
        floatRow("walk_s", "Walk", &draft.walk, .05f, 1.2f, 12.f, "%.2f", {.unit = "s"});
        floatRow("run_s", "Run", &draft.run, .05f, 1.2f, 12.f, "%.2f", {.unit = "s"});
        floatRow("recovery_s", "Recovery", &draft.recovery, .1f, 1.f, 30.f, "%.1f",
                 {.tooltip = "Time for about 63% of excess effort to fade", .unit = "s"});
        sliderFloatRow("gain", "Sound level", &draft.gain, 0.f, 1.f);
        sliderFloatRow("depth", "Depth", &draft.depth, .2f, 1.5f);
        checkboxRow("vapor", "Cold breath", &draft.vapor);
        if (draft.vapor) {
            floatRow("cold_c", "Below", &draft.cold, .25f, -30.f, 20.f, "%.1f",
                     {.tooltip = "Clears two degrees above this threshold", .unit = "C"});
        }
    }
    const auto fields = draft.json();
    Profile validated;
    std::string issue;
    const bool valid = validated.patch(fields, issue);
    if (!valid) {
        validationBanner(Severity::Error, issue.c_str());
    }
    if (draft.enabled && valid) {
        const char* names[] = {"Rest", "Walk", "Run"};
        comboRow("pace", "Preview pace", &pace, names, 3);
        const float effort = pace == 0 ? 0.f : pace == 1 ? .4f : 1.f;
        const auto mix = draft.sample(effort, 0.f);
        ImGui::TextWrapped("%.1f breaths/min   Depth %.2f   Gain x%.2f",
                           60.f / mix.interval, mix.depth, mix.gain);
        if (ImGui::Button("Preview breath")) {
            Json out;
            const auto result = rtapi::gameSessionCommand("breathing.preview",
                {{"profile", fields}, {"effort", effort}}, out);
            error = result.ok ? "" : result.error;
        }
        ImGui::TextWrapped("Apply adds missing sound and vapor rules. Enable the player "
                           "controller to hear them in Playtest.");
    }
    ImGui::BeginDisabled(!valid);
    if (ImGui::Button("Apply breathing")) {
        Json out;
        const auto result = rtapi::gameSessionCommand("breathing.configure", fields, out);
        error = result.ok ? "" : result.error;
    }
    ImGui::EndDisabled();
    if (ImGui::Button("Revert draft")) {
        draft = current;
        error.clear();
    }
    if (ImGui::GetContentRegionAvail().x > 220.f) {
        ImGui::SameLine();
    }
    if (ImGui::Button("Defaults")) {
        const bool enabled = draft.enabled;
        draft = {};
        draft.enabled = enabled;
        error.clear();
    }
    ImGui::EndDisabled();
    if (!error.empty()) {
        validationBanner(Severity::Error, error.c_str());
    }
    if (live) {
        Json out;
        if (rtapi::gameSessionCommand("status", Json::object(), out).ok &&
            out.contains("breathing")) {
            const auto& state = out.at("breathing");
            ImGui::TextWrapped("Live %s   %.2f s   Depth %.2f   Gain x%.2f",
                state.value("motion", std::string()).c_str(), state.value("interval_s", 0.f),
                state.value("depth", 0.f), state.value("gain_scale", 0.f));
        }
        ImGui::TextWrapped("Stop Playtest to edit breathing.");
    }
    endCard();
}
} // namespace GameDesignUI
