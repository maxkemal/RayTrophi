#pragma once

#include "imgui.h"
#include "imgui_internal.h"
#include <algorithm>

namespace QuickPanel {
struct State {
    bool open = false;
    bool pinned = false;
    bool focus = false;
    ImVec2 size{};

    void close() {
        open = false;
        focus = false;
        ImGui::SetWindowFocus(nullptr);
    }

    void toggle() {
        if (open) {
            close();
        } else {
            open = true;
            focus = true;
        }
    }

    void draw(const char* name, ImGuiID dock, ImVec2 origin, ImVec2 bounds,
              bool busy, void (*contents)()) {
        if (!open) {
            return;
        }
        const auto& io = ImGui::GetIO();
        if (!pinned && !busy && !io.WantTextInput && !ImGui::IsAnyItemActive() &&
            !ImGui::IsDragDropActive() && !ImGui::IsPopupOpen(nullptr,
                ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel) &&
            ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            close();
            return;
        }
        const float em = ImGui::GetFontSize();
        const bool docked = pinned && dock && ImGui::DockBuilderGetNode(dock);
        if (docked) {
            ImGui::SetNextWindowDockID(dock, ImGuiCond_Always);
        } else {
            if (bounds.x < 6 * em || bounds.y < 6 * em) {
                return;
            }
            const ImVec2 limit(bounds.x - em, bounds.y - em);
            ImGui::SetNextWindowDockID(0, ImGuiCond_Always);
            ImGui::SetNextWindowPos({origin.x + bounds.x - .5f * em, origin.y + .5f * em},
                                    ImGuiCond_Always, {1.f, 0.f});
            ImGui::SetNextWindowSize(size.x ? size : ImVec2(21 * em, 29 * em),
                                     ImGuiCond_Appearing);
            ImGui::SetNextWindowSizeConstraints({(std::min)(limit.x, 13 * em),
                                                 (std::min)(limit.y, 7 * em)}, limit);
        }
        if (focus && !busy && !io.WantTextInput) {
            ImGui::SetNextWindowFocus();
        }
        focus = false;
        if (ImGui::Begin(name, &open, ImGuiWindowFlags_NoCollapse |
                         ImGuiWindowFlags_NoFocusOnAppearing)) {
            if (!ImGui::IsWindowDocked()) {
                size = ImGui::GetWindowSize();
            }
            if (ImGui::Checkbox("Pin", &pinned)) {
                focus = true;
            }
            ImGui::SetItemTooltip("Keep this panel open as selection changes.");
            ImGui::SameLine();
            if (ImGui::SmallButton("Close")) {
                open = false;
            }
            contents();
        }
        ImGui::End();
        if (!open) {
            close();
        }
    }
};
} // namespace QuickPanel
