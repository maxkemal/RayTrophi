#include "UI/MeshBooleanUI.h"

#include "Api/RtApiMeshBoolean.h"
#include "imgui.h"
#include "scene_ui.h"
#include "ui_modern.h"

#include <algorithm>

namespace MeshEditUI {
namespace {

struct Form {
    std::string target;
    std::string cutter;
    int operation = 1;
    int after = 0;
    std::string message;
    bool failed = false;
};

constexpr const char* kOperations[] = {"union", "difference", "intersection"};
constexpr const char* kAfter[] = {"hide", "keep", "delete"};

Form form;
std::string suggested_target, suggested_cutter;

} // namespace

void suggestCutter(const std::string& target, const std::string& cutter) {
    suggested_target = target;
    suggested_cutter = cutter;
}

void drawMeshBoolean(UIContext& ctx, const std::string& target) {
    if (form.target != target) {
        form.target = target;
        form.cutter.clear();
        form.message.clear();
    }
    if (!UIWidgets::BeginSection("Boolean", ImVec4(0.72f, 0.84f, 1.0f, 1.0f), false)) return;
    ImGui::PushID("MeshBoolean");

    if (const std::string problem = rtapi::meshBooleanTargetProblem(target); !problem.empty()) {
        ImGui::TextWrapped("This object %s.", problem.c_str());
        ImGui::PopID();
        UIWidgets::EndSection();
        return;
    }

    ImGui::Combo("Operation", &form.operation, "Union\0Difference\0Intersection\0");
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Union joins both objects.\nDifference removes the cutter's shape from this object.\nIntersection keeps only the overlap.");

    // A second selected object is the obvious cutter until another one is chosen.
    std::string cutter = form.cutter;
    if (cutter.empty())
        for (const SelectableItem& item : ctx.selection.multi_selection)
            if (item.type == SelectableType::Object && item.object && item.object->getNodeName() != target) {
                cutter = item.object->getNodeName();
                break;
            }
    if (cutter.empty() && suggested_target == target) {
        const auto names = rtapi::meshBooleanCutters(target);
        if (std::find(names.begin(), names.end(), suggested_cutter) != names.end()) cutter = suggested_cutter;
    }
    if (ImGui::BeginCombo("Cutter", cutter.empty() ? "Choose an object" : cutter.c_str())) {
        for (const std::string& name : rtapi::meshBooleanCutters(target)) {
            const bool selected = name == cutter;
            if (ImGui::Selectable(name.c_str(), selected)) form.cutter = cutter = name;
            if (selected) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Select it together with this object, or choose it here.");
    ImGui::Combo("Cutter After", &form.after, "Hide\0Keep\0Delete\0");

    if (UIWidgets::PrimaryButton("Apply Boolean", ImVec2(UIWidgets::GetInspectorActionWidth(), 0), !cutter.empty())) {
        rtapi::MeshBooleanRequest request;
        request.target = target;
        request.cutter = cutter;
        request.operation = kOperations[std::clamp(form.operation, 0, 2)];
        request.cutter_after = kAfter[std::clamp(form.after, 0, 2)];
        rtapi::MeshBooleanInfo info;
        const rtapi::Result result = rtapi::meshBoolean(request, info);
        form.failed = !result.ok;
        if (result.ok) {
            form.message = std::to_string(info.triangles) + " triangles";
            for (const std::string& warning : info.warnings) form.message += "\n" + warning;
            form.cutter.clear();
            suggested_target.clear();
        } else {
            form.message = result.error;
        }
    }
    if (!form.message.empty()) {
        if (form.failed) ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.6f, 0.6f, 1.0f));
        ImGui::TextWrapped("%s", form.message.c_str());
        if (form.failed) ImGui::PopStyleColor();
    }
    ImGui::TextDisabled("Both objects must be closed.");

    ImGui::PopID();
    UIWidgets::EndSection();
}

} // namespace MeshEditUI
