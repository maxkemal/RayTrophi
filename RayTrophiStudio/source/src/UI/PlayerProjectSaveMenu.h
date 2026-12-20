#pragma once

#include "Api/RtApiProject.h"
#include "scene_ui.h"
#include "globals.h"
#include "imgui.h"
#include <SDL.h>

namespace PlayerProjectSaveMenu {

inline void report(SceneUI& ui, const rtapi::Result& result) {
    if (result) {
        ui.addViewportMessage("Windows Player copy saved.", 6.f, ImVec4(0.3f, 1.f, 0.4f, 1.f));
    } else {
        SCENE_LOG_WARN("[PlayerPackage] " + result.error);
        ui.addViewportMessage(result.error, 8.f, ImVec4(1.f, 0.4f, 0.3f, 1.f));
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Save for Player",
                                 result.error.c_str(), SDL_GetKeyboardFocus());
    }
}

inline void poll(SceneUI& ui) {
    if (const auto result = rtapi::pollPlayerProjectSave()) {
        report(ui, *result);
    }
}

inline void draw(SceneUI& ui) {
    if (rtapi::playerProjectSaveRunning()) {
        ImGui::TextDisabled("Saving Windows Player copy...");
        return;
    }
    if (ImGui::MenuItem("Save for Player...", nullptr, false, ui.bg_save_state != 1)) {
        const auto path = SceneUI::saveFileDialogW(
            L"Windows Player Project (.rtp)\0*.rtp\0", L"rtp");
        if (!path.empty()) {
            const auto result = rtapi::beginPlayerProjectSave(path);
            if (!result) {
                report(ui, result);
            } else {
                ui.addViewportMessage("Saving Windows Player copy...", 3.f);
            }
        }
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Create or update a Windows Player RTP from the saved project.\n"
                          "Uses baked DDS textures and keeps required source images.");
    }
}

} // namespace PlayerProjectSaveMenu
