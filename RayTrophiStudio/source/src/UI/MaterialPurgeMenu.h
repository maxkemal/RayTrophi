#pragma once
#include "Api/RtApiMaterial.h"
#include "imgui.h"

namespace MaterialPurgeMenu {
inline bool requested = false;
inline nlohmann::json report;
inline std::string error;

inline void item() {
    if (ImGui::MenuItem("Purge unused materials...")) {
        requested = true;
    }
}

inline void dialog() {
    constexpr auto title = "Unused materials";
    if (requested) {
        requested = false;
        report.clear();
        error = rtapi::purgeUnusedMaterials(true, report).error;
        ImGui::OpenPopup(title);
    }
    const auto screen = ImGui::GetIO().DisplaySize;
    const float em = ImGui::GetFontSize();
    ImGui::SetNextWindowSize(ImVec2(std::min(screen.x * .9f, em * 36),
                                   std::min(screen.y * .9f, em * 23)), ImGuiCond_Appearing);
    if (!ImGui::BeginPopupModal(title, nullptr)) {
        return;
    }
    if (error.empty()) {
        ImGui::TextWrapped("Permanently remove %d unused materials? Shared GPU bytes "
                           "may appear on multiple rows. This cannot be undone.",
                           int(report["materials"].size()));
        if (ImGui::BeginChild("Candidates", ImVec2(0, -ImGui::GetFrameHeightWithSpacing()*1.3f))) {
            for (const auto& row : report["materials"]) {
                ImGui::TextWrapped("%s  (%.2f MiB)",
                    row.at("name").get_ref<const std::string&>().c_str(),
                    row.at("gpu_bytes").get<double>() / 1048576.);
            }
        }
        ImGui::EndChild();
    } else {
        ImGui::TextWrapped("%s", error.c_str());
    }
    if (ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
        ImGui::CloseCurrentPopup();
    }
    ImGui::SetItemDefaultFocus();
    if (error.empty() && !report["materials"].empty()) {
        ImGui::SameLine();
        if (ImGui::Button("Purge")) {
            nlohmann::json result;
            error = rtapi::purgeUnusedMaterials(false, result, &report).error;
            if (error.empty()) {
                ImGui::CloseCurrentPopup();
            }
        }
    }
    ImGui::EndPopup();
}
} // namespace MaterialPurgeMenu
