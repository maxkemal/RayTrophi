#include "UI/InputMapPanel.h"

#include "Api/RtApiInputMap.h"
#include "Core/PlayerInputBindings.h"
#include "Game/GameRuntime.h"
#include "ProjectManager.h"
#include "UI/AuthoringKit.h"
#include "imgui.h"
#include <algorithm>

namespace InputMapPanel {
namespace {

using json = nlohmann::json;

struct Draft {
    std::string project;
    json baseline;
    json actions;
    std::string error;
    bool changed = false;
};
Draft draft;

json defaultBinding(int kind) {
    switch (kind) {
    case 1:
        return {{"device", "gamepad"}, {"button", "a"}};
    case 2:
        return {{"device", "gamepad_axis"}, {"axis", "leftx"},
                {"direction", 1}, {"threshold", 0.5}};
    case 3:
        return {{"device", "touch"}, {"rect", {0.7, 0.7, 0.2, 0.2}}};
    default:
        return {{"device", "keyboard"}, {"key", "Space"}};
    }
}

bool drawControlCombo(const char *id, int kind, std::string &current) {
    bool changed = false;
    ImGui::SetNextItemWidth(-1.f);
    if (!ImGui::BeginCombo(id, current.c_str())) {
        return false;
    }
    const int max_value = kind == 0 ? static_cast<int>(SDL_NUM_SCANCODES)
        : (kind == 1 ? static_cast<int>(SDL_CONTROLLER_BUTTON_MAX)
                     : static_cast<int>(SDL_CONTROLLER_AXIS_MAX));
    for (int value = 0; value < max_value; ++value) {
        const char *name = nullptr;
        if (kind == 0) {
            const auto scancode = static_cast<SDL_Scancode>(value);
            if (AppRuntime::isPlayerInputScancode(scancode)) {
                name = SDL_GetScancodeName(scancode);
            }
        } else if (kind == 1) {
            name = SDL_GameControllerGetStringForButton(static_cast<SDL_GameControllerButton>(value));
        } else {
            name = SDL_GameControllerGetStringForAxis(static_cast<SDL_GameControllerAxis>(value));
        }
        if (name && ImGui::Selectable(name, current == name)) {
            current = name;
            changed = true;
        }
    }
    ImGui::EndCombo();
    return changed;
}

void drawTouch(json &binding) {
    auto rect = binding["rect"].get<std::array<float, 4>>();
    ImGui::TextUnformatted("Left, Top, Width, Height (0–1)");
    ImGui::SetNextItemWidth(-1.f);
    bool changed = ImGui::DragFloat4("##rect", rect.data(), 0.005f, 0.f, 1.f, "%.3f");
    const ImVec2 size{(std::max)(32.f, (std::min)(ImGui::GetContentRegionAvail().x, 360.f)),
                      ImGui::GetTextLineHeight() * 6.f};
    ImGui::InvisibleButton("##touch_preview", size);
    if (ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left) &&
        rect[2] >= 0.f && rect[2] <= 1.f && rect[3] >= 0.f && rect[3] <= 1.f) {
        const auto delta = ImGui::GetIO().MouseDelta;
        rect[0] = std::clamp(rect[0] + delta.x / size.x, 0.f, 1.f - rect[2]);
        rect[1] = std::clamp(rect[1] + delta.y / size.y, 0.f, 1.f - rect[3]);
        changed = true;
    }
    const auto origin = ImGui::GetItemRectMin();
    auto *draw_list = ImGui::GetWindowDrawList();
    draw_list->PushClipRect(origin, {origin.x + size.x, origin.y + size.y}, true);
    draw_list->AddRectFilled(origin, {origin.x + size.x, origin.y + size.y},
                             ImGui::GetColorU32(ImGuiCol_FrameBg));
    draw_list->AddRectFilled({origin.x + rect[0] * size.x, origin.y + rect[1] * size.y},
        {origin.x + (rect[0] + rect[2]) * size.x, origin.y + (rect[1] + rect[3]) * size.y},
        ImGui::GetColorU32(ImGuiCol_ButtonActive));
    draw_list->PopClipRect();
    if (changed) {
        binding["rect"] = rect;
        draft.changed = true;
    }
}

void drawBinding(json &binding) {
    const auto device = binding["device"].get<std::string>();
    int kind = device == "keyboard" ? 0 : device == "gamepad" ? 1 :
               device == "gamepad_axis" ? 2 : 3;
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::Combo("##device", &kind, "Keyboard key\0Gamepad button\0Gamepad axis\0Touch area\0")) {
        binding = defaultBinding(kind);
        draft.changed = true;
    }
    if (kind == 3) {
        drawTouch(binding);
        return;
    }
    const char *key = kind == 0 ? "key" : kind == 1 ? "button" : "axis";
    auto control = binding[key].get<std::string>();
    if (drawControlCombo("##control", kind, control)) {
        binding[key] = control;
        draft.changed = true;
    }
    if (kind == 2) {
        int side = binding["direction"] == -1 ? 1 : 0;
        const char *sides[] = {"Positive", "Negative"};
        if (UI::Authoring::comboRow("side", "Direction", &side, sides, 2)) {
            binding["direction"] = side == 0 ? 1 : -1;
            draft.changed = true;
        }
        float threshold = binding["threshold"].get<float>();
        if (UI::Authoring::floatRow("threshold", "Threshold", &threshold, 0.01f, 0.15f, 0.95f)) {
            binding["threshold"] = static_cast<double>(threshold);
            draft.changed = true;
        }
    }
}

} // namespace

void draw() {
    json status;
    const auto result = rtapi::gameInputMap("status", json::object(), status);
    if (!result.ok) {
        ImGui::TextWrapped("%s", result.error.c_str());
        return;
    }
    const auto committed = status["actions"];
    const auto project = ProjectManager::getInstance().getCurrentFilePath();
    const auto reset = [&] { draft = {project, committed, committed, "", false}; };
    if (project != draft.project || (!draft.changed && committed != draft.baseline)) {
        reset();
    }
    ImGui::TextWrapped("Rules and scripts receive input.pressed and input.released with the action ID.");
    if (Game::playtestActive()) {
        const auto active = status["active"].dump();
        ImGui::TextWrapped("Held: %s", active.c_str());
    }
    ImGui::BeginDisabled(Game::playtestActive());
    const bool conflict = committed != draft.baseline;
    if (conflict) {
        ImGui::TextWrapped("The committed map changed. Revert the draft to reload it.");
    }
    const auto before_edit = draft.actions;
    if (draft.actions.size() < 64 && ImGui::Button("Add Action")) {
        size_t id = draft.actions.size() + 1;
        const auto exists = [&](const std::string &name) {
            return std::any_of(draft.actions.begin(), draft.actions.end(),
                [&name](const json &action) { return action["id"] == name; });
        };
        while (exists("action_" + std::to_string(id))) {
            ++id;
        }
        draft.actions.push_back({{"id", "action_" + std::to_string(id)}, {"bindings", json::array()}});
    }
    for (size_t index = 0; index < draft.actions.size();) {
        ImGui::PushID(static_cast<int>(index));
        auto &action = draft.actions[index];
        auto action_id = action["id"].get<std::string>();
        if (ImGui::CollapsingHeader((action_id + "###action").c_str(), ImGuiTreeNodeFlags_DefaultOpen)) {
            if (UI::Authoring::textRow("name", "Action ID", action_id, "interact")) {
                action["id"] = action_id;
            }
            if (ImGui::SmallButton("Remove Action")) {
                draft.actions.erase(index);
                ImGui::PopID();
                continue;
            }
            auto &bindings = action["bindings"];
            if (bindings.size() < 8 && ImGui::SmallButton("Add Binding")) {
                bindings.push_back(defaultBinding(0));
            }
            for (size_t bind = 0; bind < bindings.size();) {
                ImGui::PushID(static_cast<int>(bind));
                ImGui::Separator();
                drawBinding(bindings[bind]);
                const bool remove = ImGui::SmallButton("Remove Binding");
                ImGui::PopID();
                if (remove) {
                    bindings.erase(bind);
                } else {
                    ++bind;
                }
            }
        }
        ImGui::PopID();
        ++index;
    }
    if (before_edit != draft.actions) {
        draft.changed = draft.actions != draft.baseline;
        json validated;
        const auto checked = rtapi::gameInputMap("validate", {{"actions", draft.actions}}, validated);
        draft.error = checked.ok ? "" : checked.error;
    }
    if (!draft.error.empty()) {
        UI::Authoring::validationBanner(UI::Authoring::Severity::Error, draft.error.c_str());
    }
    ImGui::BeginDisabled(conflict || !draft.changed || !draft.error.empty());
    if (ImGui::Button("Apply Input Map")) {
        json saved;
        const auto committed_result =
            rtapi::gameInputMap("configure", {{"actions", draft.actions}}, saved);
        if (committed_result.ok) {
            draft = {project, saved["actions"], saved["actions"], "", false};
        } else {
            draft.error = committed_result.error;
        }
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Revert Draft")) {
        reset();
    }
    ImGui::TextWrapped("Save the project to keep applied changes.");
    ImGui::EndDisabled();
}

} // namespace InputMapPanel
