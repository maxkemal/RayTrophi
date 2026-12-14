#include "UI/ObjectRenamePopup.h"

#include "Api/RtApiScene.h"
#include "Core/SceneObjectRename.h"
#include "SceneSelection.h"
#include "UIContext.h"
#include "imgui.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <vector>

namespace UI {
namespace ObjectRenamePopup {
namespace {

constexpr const char *kSinglePopupId = "Rename Object##RtObjectRenamePopup";
constexpr const char *kBatchPopupId = "Batch Rename Objects##RtBatchRenamePopup";

struct SingleState {
    bool open_requested = false;
    bool focus_input = false;
    std::string target_name;
    std::array<char, 256> buffer{};
    std::string submit_error;
};

struct BatchState {
    bool open_requested = false;
    std::vector<std::string> targets;
    std::array<char, 128> find_buf{};
    std::array<char, 128> replace_buf{};
    std::array<char, 64> prefix_buf{};
    std::array<char, 64> suffix_buf{};
    bool decode_unicode = true;
    bool add_numbering = false;
    int number_start = 1;
    std::string submit_error;
};

SingleState &singleState() {
    static SingleState instance;
    return instance;
}

BatchState &batchState() {
    static BatchState instance;
    return instance;
}

void drawSingle(const UIContext &ctx) {
    SingleState &s = singleState();
    if (s.open_requested) {
        ImGui::OpenPopup(kSinglePopupId);
        s.open_requested = false;
    }

    ImGui::SetNextWindowSizeConstraints(ImVec2(380.0f, 0.0f), ImVec2(580.0f, 320.0f));
    bool modal_open = true;
    if (!ImGui::BeginPopupModal(kSinglePopupId, &modal_open, ImGuiWindowFlags_AlwaysAutoResize)) {
        return;
    }

    ImGui::TextDisabled("Current name: %s", s.target_name.c_str());
    const std::string decoded = Core::decodeJsonUnicodeEscapes(s.target_name);
    if (decoded != s.target_name) {
        ImGui::SameLine();
        if (ImGui::SmallButton("Fix \\uXXXX")) {
            s.buffer.fill('\0');
            const size_t n = std::min(decoded.size(), s.buffer.size() - 1);
            std::memcpy(s.buffer.data(), decoded.data(), n);
        }
    }
    ImGui::Spacing();

    if (s.focus_input) {
        ImGui::SetKeyboardFocusHere();
        s.focus_input = false;
    }

    ImGui::SetNextItemWidth(-1.0f);
    const ImGuiInputTextFlags flags =
        ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll;
    const bool submitted_enter =
        ImGui::InputText("##NewObjectName", s.buffer.data(), s.buffer.size(), flags);

    std::string trimmed;
    std::string validation_error;
    const bool valid = Core::validateObjectRename(
        ctx.scene, s.target_name, std::string(s.buffer.data()), trimmed, validation_error);

    ImGui::Spacing();
    if (!s.submit_error.empty()) {
        ImGui::TextColored(ImVec4(1.0f, 0.42f, 0.38f, 1.0f), "%s", s.submit_error.c_str());
    } else if (!valid) {
        ImGui::TextColored(ImVec4(1.0f, 0.42f, 0.38f, 1.0f), "%s", validation_error.c_str());
    } else if (trimmed == s.target_name) {
        ImGui::TextDisabled("Enter a new name (Undo/Redo supported).");
    } else {
        ImGui::TextColored(ImVec4(0.45f, 0.90f, 0.58f, 1.0f), "Ready to rename to \"%s\".",
                           trimmed.c_str());
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    const bool can_confirm = valid && !trimmed.empty();
    ImGui::BeginDisabled(!can_confirm);
    const bool clicked_rename = ImGui::Button("Rename", ImVec2(110.0f, 0.0f));
    ImGui::EndDisabled();

    ImGui::SameLine();
    const bool cancelled =
        ImGui::Button("Cancel", ImVec2(96.0f, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape, false);

    if ((submitted_enter || clicked_rename) && can_confirm) {
        std::string applied_name;
        const rtapi::Result result = rtapi::renameObject(s.target_name, trimmed, applied_name);
        if (result.ok) {
            s.submit_error.clear();
            ImGui::CloseCurrentPopup();
        } else {
            s.submit_error = result.error;
        }
    } else if (cancelled) {
        s.submit_error.clear();
        ImGui::CloseCurrentPopup();
    }

    ImGui::EndPopup();
}

void drawBatch(const UIContext &ctx) {
    BatchState &b = batchState();
    if (b.open_requested) {
        ImGui::OpenPopup(kBatchPopupId);
        b.open_requested = false;
    }

    ImGui::SetNextWindowSizeConstraints(ImVec2(440.0f, 0.0f), ImVec2(660.0f, 520.0f));
    bool modal_open = true;
    if (!ImGui::BeginPopupModal(kBatchPopupId, &modal_open, ImGuiWindowFlags_AlwaysAutoResize)) {
        return;
    }

    ImGui::TextDisabled("Targets: %d object(s) (single Undo/Redo step)",
                        static_cast<int>(b.targets.size()));
    ImGui::Spacing();

    ImGui::InputText("Find", b.find_buf.data(), b.find_buf.size());
    ImGui::InputText("Replace", b.replace_buf.data(), b.replace_buf.size());
    ImGui::InputText("Prefix", b.prefix_buf.data(), b.prefix_buf.size());
    ImGui::InputText("Suffix", b.suffix_buf.data(), b.suffix_buf.size());
    ImGui::Checkbox("Decode \\uXXXX Unicode escapes", &b.decode_unicode);
    ImGui::SameLine();
    ImGui::Checkbox("Numbering", &b.add_numbering);
    if (b.add_numbering) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(72.0f);
        ImGui::InputInt("Start", &b.number_start);
        if (b.number_start < 0) {
            b.number_start = 0;
        }
    }

    Core::BatchRenameOptions opts;
    opts.find_text = b.find_buf.data();
    opts.replace_text = b.replace_buf.data();
    opts.prefix = b.prefix_buf.data();
    opts.suffix = b.suffix_buf.data();
    opts.decode_unicode_escapes = b.decode_unicode;
    opts.add_numbering = b.add_numbering;
    opts.number_start = b.number_start;

    std::vector<Core::BatchRenamePair> preview;
    std::string preview_error;
    const bool valid =
        Core::previewBatchRename(ctx.scene, b.targets, opts, preview, preview_error);

    ImGui::Spacing();
    ImGui::Separator();
    if (!b.submit_error.empty()) {
        ImGui::TextColored(ImVec4(1.0f, 0.42f, 0.38f, 1.0f), "%s", b.submit_error.c_str());
    } else if (!valid) {
        ImGui::TextColored(ImVec4(1.0f, 0.42f, 0.38f, 1.0f), "%s", preview_error.c_str());
    } else if (preview.empty()) {
        ImGui::TextDisabled("No names will change with current rules.");
    } else {
        ImGui::TextColored(ImVec4(0.45f, 0.90f, 0.58f, 1.0f), "Preview (%d change(s)):",
                           static_cast<int>(preview.size()));
        if (ImGui::BeginChild("##BatchRenamePreview", ImVec2(0.0f, 130.0f), true)) {
            for (const auto &pair : preview) {
                ImGui::TextDisabled("%s", pair.old_name.c_str());
                ImGui::SameLine();
                ImGui::TextUnformatted("->");
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(0.55f, 0.92f, 1.0f, 1.0f), "%s", pair.new_name.c_str());
            }
        }
        ImGui::EndChild();
    }

    ImGui::Spacing();
    const bool can_apply = valid && !preview.empty();
    ImGui::BeginDisabled(!can_apply);
    const bool clicked_apply = ImGui::Button("Apply Batch Rename", ImVec2(165.0f, 0.0f));
    ImGui::EndDisabled();
    ImGui::SameLine();
    const bool cancelled =
        ImGui::Button("Cancel", ImVec2(96.0f, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape, false);

    if (clicked_apply && can_apply) {
        std::vector<Core::BatchRenamePair> applied;
        const rtapi::Result result = rtapi::batchRenameObjects(b.targets, opts, applied);
        if (result.ok) {
            b.submit_error.clear();
            ImGui::CloseCurrentPopup();
        } else {
            b.submit_error = result.error;
        }
    } else if (cancelled) {
        b.submit_error.clear();
        ImGui::CloseCurrentPopup();
    }

    ImGui::EndPopup();
}

} // namespace

void open(const std::string &object_name) {
    if (object_name.empty()) {
        return;
    }
    SingleState &s = singleState();
    s.target_name = object_name;
    s.buffer.fill('\0');
    const size_t copy_len = std::min(object_name.size(), s.buffer.size() - 1);
    std::memcpy(s.buffer.data(), object_name.data(), copy_len);
    s.submit_error.clear();
    s.open_requested = true;
    s.focus_input = true;
}

void openBatch(const std::vector<std::string> &object_names) {
    if (object_names.empty()) {
        return;
    }
    BatchState &b = batchState();
    b.targets = object_names;
    b.find_buf.fill('\0');
    b.replace_buf.fill('\0');
    b.prefix_buf.fill('\0');
    b.suffix_buf.fill('\0');
    b.decode_unicode = true;
    b.add_numbering = false;
    b.number_start = 1;
    b.submit_error.clear();
    b.open_requested = true;
}

void handleHotkey(const UIContext &ctx) {
    const ImGuiIO &io = ImGui::GetIO();
    if (io.WantTextInput || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId)) {
        return;
    }
    if (!ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows)) {
        return;
    }
    if (!ImGui::IsKeyPressed(ImGuiKey_F2, false) || !ctx.selection.hasSelection()) {
        return;
    }

    std::vector<std::string> selected_objects;
    for (const auto &item : ctx.selection.multi_selection) {
        if (item.type == SelectableType::Object && !item.name.empty()) {
            selected_objects.push_back(item.name);
        }
    }
    if (selected_objects.size() > 1) {
        openBatch(selected_objects);
    } else if (ctx.selection.selected.type == SelectableType::Object &&
               !ctx.selection.selected.name.empty()) {
        open(ctx.selection.selected.name);
    }
}

void draw(const UIContext &ctx) {
    drawSingle(ctx);
    drawBatch(ctx);
}

} // namespace ObjectRenamePopup
} // namespace UI
