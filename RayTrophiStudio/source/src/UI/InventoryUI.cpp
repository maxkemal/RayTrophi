#include "UI/InventoryUI.h"
#include "Api/RtApiInventory.h"
#include "imgui.h"
#include <cstdio>

namespace AppRuntime {
void drawInventoryUI() {
    using Json = nlohmann::json;
    static char item[128] = {};
    static char target[128] = {};
    static int count = 1;
    static std::string error;
    ImGui::PushID("inventory");
    static char handle[128] = {};
    static float position[3] = {};
    ImGui::TextWrapped("Item ID");
    ImGui::SetNextItemWidth(-1);
    ImGui::InputText("##item", item, sizeof(item));
    ImGui::InputInt("Count", &count);
    ImGui::TextWrapped("Transfer to");
    ImGui::SetNextItemWidth(-1);
    ImGui::InputText("##target", target, sizeof(target));
    ImGui::TextWrapped("Spawn handle");
    ImGui::SetNextItemWidth(-1);
    ImGui::InputText("##handle", handle, sizeof(handle));
    ImGui::TextWrapped("Drop position (XYZ)");
    ImGui::SetNextItemWidth(-1);
    ImGui::InputFloat3("##position", position);
    auto apply = [&](const char *op) {
        Json result;
        Json request{{"op", op}, {"item", item}, {"count", count}};
        if (request["op"] == "transfer") request["to"] = target;
        if (request["op"] == "pickup") request["handle"] = handle;
        if (request["op"] == "drop") request["at"] = position;
        auto status = rtapi::inventory(request, result);
        error = status.error;
        if (status && result.contains("handle"))
            std::snprintf(handle, sizeof(handle), "%s", result.at("handle").get<std::string>().c_str());
    };
    ImGui::BeginDisabled(!*item || count < 1);
    if (ImGui::Button("Add"))
        apply("add");
    ImGui::SameLine();
    if (ImGui::Button("Remove"))
        apply("remove");
    if (ImGui::Button("Drop")) apply("drop");
    ImGui::SameLine();
    ImGui::BeginDisabled(!*handle);
    if (ImGui::Button("Pick up")) apply("pickup");
    ImGui::EndDisabled();
    ImGui::BeginDisabled(!*target);
    if (ImGui::Button("Transfer"))
        apply("transfer");
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    if (ImGui::Button("Clear input")) {
        handle[0] = item[0] = target[0] = 0;
        position[0] = position[1] = position[2] = 0;
        count = 1;
        error.clear();
    }
    if (!error.empty())
        ImGui::TextWrapped("%s", error.c_str());
    Json status;
    if (rtapi::inventory({{"op", "status"}}, status)) {
        ImGui::Text("Slots %d / %d", int(status.at("items").size()),
                    status.value("capacity_slots", 0));
        for (const auto &row : status.at("items")) {
            ImGui::TextWrapped("%s x%d", row.value("id", "?").c_str(), row.value("count", 0));
        }
    }
    ImGui::PopID();
}
} // namespace AppRuntime
