#include "UI/EntityInspectorPanel.h"
#include "Api/RtApi.h"
#include "Api/RtApiGame.h"
#include "Game/GameRuntime.h"
#include "SceneSelection.h"
#include "UIContext.h"
#include "imgui.h"

#include <algorithm>
#include <array>
#include <string>

namespace EntityInspectorPanel {
namespace {
using Json = nlohmann::json;
struct Draft {
    std::string project, entity, error;
    Json baseline;
    std::array<char, 32768> text{};
    bool editable = false;
};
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

void loadDraft(Draft& d, const Json& c) {
    d.baseline = c;
    const auto s = c.dump(2);
    d.editable = s.size() < d.text.size();
    d.text.fill(0);
    if (d.editable)
        std::copy(s.begin(), s.end(), d.text.begin());
}
}

void draw() {
    static Draft draft;
    static std::string workspaceError;
    if (ImGui::BeginCombo("Inspector workspace", "Choose tools")) {
        for (const auto& mode : kModes) {
            if (ImGui::Selectable(mode.label)) {
                Json status;
                const auto result = rtapi::gameInspectorWorkspace(mode.id, status);
                workspaceError = result.ok ? std::string{} : result.error;
            }
        }
        ImGui::EndCombo();
    }
    if (!workspaceError.empty()) {
        ImGui::TextWrapped("%s", workspaceError.c_str());
    }
    const auto* context = rtapi::boundContext();
    if (!context || !context->selection.hasSelection() ||
        !context->selection.selected.mesh_object) {
        ImGui::TextDisabled("Select a mesh entity.");
        draft.entity.clear();
        return;
    }
    const auto& name = context->selection.selected.name;
    Json status;
    const auto read = rtapi::gameComponentsCommand("authored.status", Json::object(), status);
    if (!read.ok) {
        ImGui::TextWrapped("%s", read.error.c_str());
        return;
    }
    const Json components = status["entities"].value(name, Json::object());
    if (draft.project != context->active_model_path || draft.entity != name) {
        draft.project = context->active_model_path;
        draft.entity = name;
        draft.error.clear();
        loadDraft(draft, components);
    }
    ImGui::TextUnformatted(name.c_str());
    ImGui::Separator();
    ImGui::Text("Authored components (%zu keys)", components.is_object() ? components.size() : 0u);
    if (!draft.error.empty())
        ImGui::TextWrapped("%s", draft.error.c_str());
    if (!draft.editable) {
        ImGui::TextDisabled("This component document exceeds the inspector's text capacity.");
        return;
    }
    ImGui::InputTextMultiline("##components", draft.text.data(), draft.text.size(), ImVec2(-1.0f, 160.0f));
    ImGui::BeginDisabled(Game::playtestActive());
    if (ImGui::Button("Apply Components")) {
        const auto parsed = Json::parse(draft.text.data(), nullptr, false);
        if (!parsed.is_object()) {
            draft.error = "Components must be a JSON object.";
        } else if (draft.baseline != components) {
            draft.error = "The authored components changed. Reload the draft.";
        } else {
            Json updated;
            const auto result = rtapi::gameComponentsCommand(
                "authored.patch", {{"entities", {{name, parsed}}}}, updated);
            draft.error = result.ok ? std::string{} : result.error;
            if (result.ok)
                loadDraft(draft, updated["entities"].value(name, Json::object()));
        }
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Reload")) {
        draft.error.clear();
        loadDraft(draft, components);
    }
}
}
