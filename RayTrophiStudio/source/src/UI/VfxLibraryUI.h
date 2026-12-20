#pragma once

#include "json.hpp"
#include "Game/GameRuntime.h"
#include "imgui.h"
#include <algorithm>
#include <string>
#include <vector>
#include <utility>

namespace VfxLibraryUI {
void browse();

// A viewport actor can hand its linked preset to the Composer without making
// the library card selection part of the editing state.
inline bool requestComposer = false;
inline bool requestCurves = false;
inline std::string composerActor;
inline std::string composerPreset;
// Select the newly committed preset when the library next opens.
inline nlohmann::json capturedCardPreview;
inline void notifyCaptureSucceeded(const nlohmann::json& result) {
    capturedCardPreview = result;
}

inline void editActor(std::string id, std::string preset, bool curves = false) {
    requestCurves = curves;
    composerActor = std::move(id);
    composerPreset = std::move(preset);
    requestComposer = true;
}

struct Selection {
    std::string project;
    std::string name;
    nlohmann::json preset;
};
inline Selection pending;

template<class Draft>
void receive(const std::string& project, std::vector<Draft>& drafts, int& index,
             bool& dirty, std::string& error) {
    if (pending.name.empty()) {
        return;
    }
    Selection request = std::move(pending);
    pending = {};
    if (project != request.project || Game::playtestActive()) {
        error = "Open the library again after switching projects or stopping Playtest.";
        return;
    }
    error.clear();
    const auto find = [&](const std::string& name) {
        return std::find_if(drafts.begin(), drafts.end(),
                            [&](const Draft& draft) { return draft.name == name; });
    };
    if (request.preset.is_null()) {
        const auto it = find(request.name);
        if (it == drafts.end()) {
            error = "Preset renamed or removed in the draft. Apply or discard your edits.";
            return;
        }
        index = static_cast<int>(it - drafts.begin());
    } else {
        if (drafts.size() >= 64) {
            error = "Project limit reached (64 presets). Free a slot before adding a copy.";
            return;
        }
        std::string name = request.name;
        for (int suffix = 2; find(name) != drafts.end(); ++suffix) {
            name = request.name + "_" + std::to_string(suffix);
        }
        Draft draft;
        draft.name = name;
        draft.description = request.preset.at("description").get<std::string>();
        for (const auto& action : request.preset.at("actions")) {
            draft.actions.push_back(action.dump(2));
        }
        index = static_cast<int>(drafts.size());
        drafts.push_back(std::move(draft));
        dirty = true;
    }
    ImGui::SetScrollY(0.f);
}

inline void beside(const char* label) {
    const auto& style = ImGui::GetStyle();
    const float end = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    const float needed = ImGui::CalcTextSize(label).x + style.FramePadding.x * 2.f;
    if (end - ImGui::GetItemRectMax().x >= style.ItemSpacing.x + needed) {
        ImGui::SameLine();
    }
}

struct DraftCommands {
    bool apply = false;
    bool discard = false;
};

inline DraftCommands toolbar(bool inspector, bool dirty, const std::string& error,
                             bool stale, bool incomplete) {
    if (stale) {
        ImGui::TextWrapped("Project presets changed. Copy your edits, then discard to reload.");
    } else if (incomplete) {
        ImGui::TextWrapped("Add a layer or remove the empty preset before saving.");
    }
    DraftCommands commands;
    if (ImGui::Button("Browse VFX Library")) {
        browse();
    }
    if (inspector) {
        if (dirty) {
            ImGui::BeginDisabled(stale || incomplete);
            commands.apply = ImGui::Button("Save all presets");
            ImGui::EndDisabled();
            beside("Cancel all");
            commands.discard = ImGui::Button("Cancel all");
            ImGui::SetItemTooltip("Discard all pending changes in the Effects editor");
        }
        if (!error.empty()) {
            ImGui::TextWrapped("%s", error.c_str());
        }
    }
    return commands;
}
} // namespace VfxLibraryUI

namespace GameDesignUI {
void drawVfxInspector();
}
