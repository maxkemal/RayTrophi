#include "UI/GameIdentityUI.h"

#include "Api/RtApiCore.h"
#include "Core/RuntimeProjectHost.h"
#include "Game/GameIdentity.h"
#include "UI/AuthoringKit.h"
#include "UIContext.h"
#include "imgui.h"
#include "json.hpp"

#include <algorithm>
#include <cstddef>
#include <string>

namespace GameIdentityUI {
namespace {

using json = nlohmann::json;

struct State {
    std::string project;
    json saved;
    json draft;
    std::string error;
    std::string message;
    bool dirty = false;
    bool stale = false;
};

State &state() {
    static State value;
    return value;
}

void loadStatus(State &s) {
    json output;
    const auto result = rtapi::gameIdentityCommand("status", json::object(), output);
    if (!result.ok) {
        s.error = result.error;
        return;
    }
    auto *context = rtapi::boundContext();
    const std::string project = context ? context->active_model_path : std::string();
    if (s.project == project && s.dirty) {
        s.stale = s.saved != output.value("identity", json(nullptr));
        return;
    }
    if (s.draft.is_null() || s.project != project ||
        s.saved != output.value("identity", json(nullptr))) {
        s.project = project;
        s.saved = output.value("identity", json(nullptr));
        s.draft = s.saved;
        if (s.draft.is_null()) {
            s.draft = json{{"game_id", ""}, {"scenes", json::array()}};
        }
        s.dirty = false;
        s.stale = false;
        s.error.clear();
        s.message.clear();
    }
}

void drawSceneRow(State &s, std::size_t index) {
    auto &scene = s.draft["scenes"][index];
    ImGui::PushID(static_cast<int>(index));
    std::string id = scene.value("id", std::string());
    if (UI::Authoring::textRow("scene_id", "Scene ID", id, "e.g. main")) {
        scene["id"] = id;
        s.dirty = true;
    }
    std::string path = scene.value("path", std::string());
    if (UI::Authoring::textRow("scene_path", "RTP path", path, "scenes/main.rtp")) {
        scene["path"] = path;
        s.dirty = true;
    }
    if (ImGui::SmallButton("Remove scene")) {
        s.draft["scenes"].erase(s.draft["scenes"].begin() + static_cast<std::ptrdiff_t>(index));
        s.dirty = true;
    }
    ImGui::PopID();
}

} // namespace

void draw() {
    State &s = state();
    loadStatus(s);

    UI::Authoring::CardOptions options;
    options.default_open = s.draft.is_object() && !s.draft.value("game_id", std::string()).empty();
    options.tooltip = "Stable game identity and startup scene catalog saved in the RTP project.";
    if (!UI::Authoring::beginCard("game_identity", "Game Identity & Startup Scenes", options)) {
        return;
    }

    ImGui::TextWrapped("Use lowercase IDs with up to 64 characters. Scene paths are relative "
                       "to the owner RTP. Put that RTP first in the build profile.");
    if (!s.error.empty()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, s.error.c_str());
    }
    if (!s.message.empty()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Success, s.message.c_str());
    }

    std::string game_id = s.draft.value("game_id", std::string());
    if (UI::Authoring::textRow("game_id", "Game ID", game_id, "com.example.my-game")) {
        s.draft["game_id"] = game_id;
        s.dirty = true;
    }
    ImGui::SeparatorText("Startup scene catalog");
    if (!s.draft.contains("scenes") || !s.draft["scenes"].is_array()) {
        s.draft["scenes"] = json::array();
    }
    for (std::size_t i = 0; i < s.draft["scenes"].size(); ++i) {
        drawSceneRow(s, i);
        if (i + 1 < s.draft["scenes"].size()) {
            ImGui::Separator();
        }
    }
    if (ImGui::Button("Add scene")) {
        s.draft["scenes"].push_back({{"id", "scene"}, {"path", ""}});
        s.dirty = true;
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(s.project.empty() || !s.draft["scenes"].empty());
    if (ImGui::Button("Use this RTP")) {
        const auto path = AppRuntime::projectPathFromUtf8(s.project).filename();
        s.draft["scenes"].push_back({{"id", "start"},
                                      {"path", AppRuntime::projectPathToUtf8(path)}});
        s.dirty = true;
    }
    ImGui::EndDisabled();

    if (s.dirty) {
        if (s.stale) {
            UI::Authoring::validationBanner(UI::Authoring::Severity::Warning,
                "The saved identity changed. Cancel to reload it.");
        }
        ImGui::Spacing();
        if (ImGui::Button("Validate")) {
            json output;
            const auto result = rtapi::gameIdentityCommand(
                "validate", {{"identity", s.draft}}, output);
            s.error = result.ok ? std::string() : result.error;
            s.message = result.ok ? "Game identity is valid." : "";
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(s.stale);
        if (ImGui::Button("Apply identity")) {
            json output;
            const auto result = rtapi::gameIdentityCommand(
                "configure", {{"identity", s.draft}}, output);
            s.error = result.ok ? std::string() : result.error;
            s.message = result.ok ? "Identity applied. Save the owner RTP." : "";
            if (result.ok) {
                s.saved = output.value("identity", s.draft);
                s.draft = s.saved;
                s.dirty = false;
            }
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (ImGui::Button("Cancel")) {
            s.draft = s.saved;
            if (s.draft.is_null()) {
                s.draft = json{{"game_id", ""}, {"scenes", json::array()}};
            }
            s.dirty = false;
            s.error.clear();
            s.message.clear();
        }
    } else if (s.draft.value("game_id", std::string()).empty()) {
        ImGui::TextWrapped("Add an identity to share progress across the game's scenes.");
    }
    UI::Authoring::endCard();
}

} // namespace GameIdentityUI
