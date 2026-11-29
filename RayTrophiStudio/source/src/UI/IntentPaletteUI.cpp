#include "UI/IntentPaletteUI.h"

#include "Api/RtApi.h"
#include "SceneSelection.h"
#include "UIContext.h"

#include <imgui.h>

#include <array>
#include <cctype>
#include <string>

namespace IntentPaletteUI {
namespace {

struct PaletteCommand {
    const char* label;
    const char* hint;
    rtapi::Result (*run)();
};

rtapi::Result runUndo() { return rtapi::undo(); }
rtapi::Result runRedo() { return rtapi::redo(); }
rtapi::Result runRequestRender() { return rtapi::requestRender(); }
rtapi::Result runResetAccumulation() { return rtapi::resetAccumulation(); }

constexpr std::array<PaletteCommand, 4> kCommands = {{
    {"Undo last scene edit", "Edit history", &runUndo},
    {"Redo scene edit", "Edit history", &runRedo},
    {"Request render", "Viewport", &runRequestRender},
    {"Reset render accumulation", "Viewport", &runResetAccumulation},
}};

bool containsInsensitive(const char* text, const char* query) {
    if (query == nullptr || query[0] == '\0') return true;
    if (text == nullptr) return false;

    for (const char* start = text; *start != '\0'; ++start) {
        const char* a = start;
        const char* b = query;
        while (*a != '\0' && *b != '\0' &&
               std::tolower(static_cast<unsigned char>(*a)) ==
                   std::tolower(static_cast<unsigned char>(*b))) {
            ++a;
            ++b;
        }
        if (*b == '\0') return true;
    }
    return false;
}

}  // namespace

void draw() {
    static bool open = false;
    static bool focus_filter = false;
    static char filter[160] = {};
    static int selected_index = 0;
    static std::string error;

    ImGuiIO& io = ImGui::GetIO();
    if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_K)) {
        open = true;
        focus_filter = true;
        filter[0] = '\0';
        selected_index = 0;
        error.clear();
    }
    if (!open) return;

    ImGui::SetNextWindowSize(ImVec2(520.0f, 420.0f), ImGuiCond_FirstUseEver);
    if (focus_filter) {
        ImGui::SetNextWindowFocus();
    }
    if (!ImGui::Begin("Intent Palette##intent_palette", &open,
                      ImGuiWindowFlags_NoCollapse)) {
        ImGui::End();
        return;
    }

    ImGui::SetNextItemWidth(-1.0f);
    if (focus_filter) {
        ImGui::SetKeyboardFocusHere();
        focus_filter = false;
    }
    ImGui::InputTextWithHint("##intent_filter", "Search commands (Ctrl+K)", filter,
                             sizeof(filter));

    UIContext* context = rtapi::boundContext();
    ImGui::Separator();
    ImGui::TextDisabled("Selected scene context");
    if (context != nullptr && context->selection.hasSelection()) {
        ImGui::Text("%s", context->selection.selected.name.c_str());
        ImGui::TextDisabled("Type: %d  Position: %.3f, %.3f, %.3f",
                            static_cast<int>(context->selection.selected.type),
                            context->selection.selected.position.x,
                            context->selection.selected.position.y,
                            context->selection.selected.position.z);
    } else {
        ImGui::TextDisabled(context == nullptr ? "No bound scene context" : "Nothing selected");
    }

    ImGui::Separator();
    std::array<const PaletteCommand*, kCommands.size()> visible_commands{};
    int visible_count = 0;
    for (const PaletteCommand& command : kCommands) {
        if (!containsInsensitive(command.label, filter) &&
            !containsInsensitive(command.hint, filter)) {
            continue;
        }
        visible_commands[visible_count++] = &command;
    }
    if (visible_count > 0) {
        if (ImGui::IsKeyPressed(ImGuiKey_DownArrow)) {
            selected_index = (selected_index + 1) % visible_count;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_UpArrow)) {
            selected_index = (selected_index + visible_count - 1) % visible_count;
        }
        selected_index = (selected_index < visible_count) ? selected_index : 0;
    }

    const bool focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
    const PaletteCommand* picked = nullptr;
    for (int visible_index = 0; visible_index < visible_count; ++visible_index) {
        const PaletteCommand& command = *visible_commands[visible_index];

        const bool is_selected = visible_index == selected_index;
        ImGui::PushID(command.label);
        if (ImGui::Selectable(command.label, is_selected)) {
            selected_index = visible_index;
            picked = &command;
        }
        ImGui::SameLine();
        ImGui::TextDisabled("%s", command.hint);
        ImGui::PopID();
    }

    if (visible_count == 0) ImGui::TextDisabled("No matching local commands.");
    if (focused && visible_count > 0 && ImGui::IsKeyPressed(ImGuiKey_Enter)) {
        picked = visible_commands[selected_index];
    }
    if (picked) {
        const auto result = picked->run();
        error = result.ok ? std::string{} : result.error;
        open = !result.ok;
    }
    if (!error.empty()) {
        ImGui::TextWrapped("%s", error.c_str());
    }
    if (focused && ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        open = false;
    }
    ImGui::End();
}

}  // namespace IntentPaletteUI
