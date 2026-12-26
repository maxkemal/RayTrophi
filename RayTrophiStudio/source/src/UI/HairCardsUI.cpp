#include "HairCardsUI.h"

#include "Api/RtApiHairCards.h"
#include "Api/RtApiMeshTools.h"
#include "imgui.h"

#include <vector>

namespace AppRuntime {
void drawHairCardsUI() {
    if (!ImGui::CollapsingHeader("Game Hair Cards")) return;
    std::vector<rtapi::HairGroomInfo> grooms;
    if (const auto r = rtapi::listHairGrooms(grooms); !r.ok || grooms.empty()) {
        ImGui::TextWrapped("Create a groom first. It is baked into a light textured mesh for games.");
        return;
    }
    ImGui::PushID("hair_cards");
    static rtapi::HairCardsRequest request; // inputs of the next bake only
    static std::string message;
    const rtapi::HairGroomInfo* chosen = nullptr;
    for (const auto& g : grooms) if (g.name == request.groom) chosen = &g;
    if (!chosen) {
        chosen = &grooms.front();
        request.groom = chosen->name;
    }
    if (ImGui::BeginCombo("Groom", chosen->name.c_str())) {
        for (const auto& g : grooms) {
            if (ImGui::Selectable(g.name.c_str(), g.name == request.groom)) request.groom = g.name;
        }
        ImGui::EndCombo();
    }
    ImGui::SliderInt("Cards (count)", &request.cards, 20, 5000, "%d", ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderInt("Bends per card", &request.segments, 1, 16, "%d", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Width (x)", &request.width_scale, 0.25f, 4.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Strand contrast", &request.variation, 0.f, 1.f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderInt("Strand pictures", &request.tiles, 1, 16, "%d", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderInt("Picture width (px)", &request.tile_width, 16, 256, "%d", ImGuiSliderFlags_AlwaysClamp);
    ImGui::Checkbox("Hide the strands", &request.hide_groom);
    ImGui::Text("%d triangles", request.cards * request.segments * 2);
    if (ImGui::Button("Bake Cards", ImVec2(-1, 0))) {
        nlohmann::json out;
        const auto r = rtapi::bakeHairCards(request, out);
        message = r.ok ? "Added " + out.at("object").get<std::string>() + ", " +
                             std::to_string(out.at("triangles").get<size_t>()) + " triangles instead of " +
                             std::to_string(out.at("strand_segments").get<size_t>()) + " strand segments"
                       : r.error;
        if (r.ok && out.contains("warnings")) {
            for (const auto& w : out["warnings"]) message += "\n" + w.get<std::string>();
        }
    }
    if (!message.empty()) ImGui::TextWrapped("%s", message.c_str());
    ImGui::PopID();
}
} // namespace AppRuntime
