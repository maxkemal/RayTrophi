#include "UI/AiActionCardUI.h"

#include "Api/RtApiBatchV2.h"
#include "Api/RtApiObserve.h"
#include "imgui.h"
#include "Api/RtApiCore.h"

namespace AiActionCardUI {

void draw() {
    static std::string shownTransaction;
    static std::string error;
    static nlohmann::json verification;

    const auto& turn = rtapi::latestAiTurn();
    if (!rtapi::canUndoAiTurn(turn.transaction_id)) {
        shownTransaction.clear();
        error.clear();
        verification.clear();
        ImGui::TextDisabled("No AI turn at the top of the undo history.");
        return;
    }
    if (shownTransaction != turn.transaction_id) {
        shownTransaction = turn.transaction_id;
        error.clear();
        verification.clear();
    }

    ImGui::TextWrapped("%s", turn.summary.at("title").get_ref<const std::string&>().c_str());
    const auto& counts = turn.summary.at("calls_by_method");
    for (auto it = counts.begin(); it != counts.end(); ++it) {
        ImGui::BulletText("%s (%d)", it.key().c_str(), it.value().get<int>());
    }

    if (ImGui::Button("Test & Verify")) {
        verification.clear();
        const auto status = rtapi::observeCheckInvariants(nlohmann::json::object(), verification);
        error = status.ok ? std::string{} : status.error;
    }
    ImGui::SameLine();
    if (ImGui::Button("Undo AI Turn")) {
        const auto status = rtapi::undoTransaction(turn.transaction_id);
        if (status.ok) {
            return;
        }
        error = status.error;
    }
    if (!error.empty()) {
        ImGui::TextWrapped("%s", error.c_str());
    }
    if (!verification.is_object()) {
        return;
    }
    const bool passed = verification.at("ok").get<bool>();
    const ImVec4 color = passed ? ImVec4(0.4f, 0.8f, 0.5f, 1.0f)
                               : ImVec4(1.0f, 0.65f, 0.3f, 1.0f);
    ImGui::TextColored(color, "Last scene check: %s (%d findings)",
                       passed ? "Passed" : "Findings",
                       verification.at("violation_count").get<int>());
    for (const auto& finding : verification.at("violations")) {
        ImGui::TextWrapped("%s [%s] %s", finding.at("entity").get_ref<const std::string&>().c_str(),
                           finding.at("check").get_ref<const std::string&>().c_str(),
                           finding.at("detail").get_ref<const std::string&>().c_str());
    }
}

}
