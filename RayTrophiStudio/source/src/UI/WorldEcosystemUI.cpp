#include "Api/RtApiEcosystem.h"
#include "imgui.h"
#include <array>
#include <algorithm>
#include "Vegetation/FloweringState.h"

namespace AppRuntime {
namespace {
using Json=nlohmann::json;
using Point=std::array<float,3>;

// Plan view of the 100 m square around the camera. The selected world
// coordinate stays fixed when the viewer moves.
bool pickPoint(const Point& centre,Point& at) {
    ImGui::TextWrapped("Pick a point · 100 × 100 m · +Z up");
    float size=std::clamp(ImGui::GetContentRegionAvail().x,1.f,160.f);
    auto pos=ImGui::GetCursorScreenPos();
    bool picked=ImGui::Button("##probe",{size,size});
    auto* draw=ImGui::GetWindowDrawList();
    for (int i=1;i<4;++i) {
        float d=size*i/4;
        auto colour=ImGui::GetColorU32(i==2?ImGuiCol_TextDisabled:ImGuiCol_Border);
        draw->AddLine({pos.x+d,pos.y},{pos.x+d,pos.y+size},colour);
        draw->AddLine({pos.x,pos.y+d},{pos.x+size,pos.y+d},colour);
    }
    if (picked) {
        auto mouse=ImGui::GetMousePos();
        at=centre;
        if (ImGui::IsItemHovered()) {
            at[0]+=100*((mouse.x-pos.x)/size-.5f);
            at[2]-=100*((mouse.y-pos.y)/size-.5f);
        }
    }
    float x=(at[0]-centre[0])/100+.5f,z=.5f-(at[2]-centre[2])/100;
    if (x>=0 && x<=1 && z>=0 && z<=1)
        draw->AddCircleFilled({pos.x+x*size,pos.y+z*size},4,ImGui::GetColorU32(ImGuiCol_Text));
    return picked;
}

void explainTable(const Json& reply) {
    if (!ImGui::BeginTable("##habitat",3,ImGuiTableFlags_RowBg|ImGuiTableFlags_Resizable|ImGuiTableFlags_ScrollY,
                           {std::max(1.f,ImGui::GetContentRegionAvail().x-ImGui::GetStyle().ScrollbarSize),ImGui::GetTextLineHeightWithSpacing()*6})) return;
    ImGui::TableSetupColumn("Species");
    ImGui::TableSetupColumn("%");
    ImGui::TableSetupColumn("Factor");
    ImGui::TableHeadersRow();
    auto row=[](const char* name,const Json& value,const Json& why){
        ImGui::TableNextColumn();
        ImGui::TextWrapped("%s",name);
        ImGui::TableNextColumn();
        if (value.is_number()) ImGui::Text("%.0f",100*value.get<double>());
        else ImGui::TextUnformatted("?");
        ImGui::TableNextColumn();
        ImGui::TextWrapped("%s",why.get_ref<const std::string&>().c_str());
    };
    row(reply.at("species").get_ref<const std::string&>().c_str(),reply.at("reason")=="unknown"?
        Json(nullptr):reply.at("multiplier"),reply.at("reason"));
    for (const char* key:{"insects","animals"})
        for (const auto& r:reply.at(key))
            row(r.at("id").get_ref<const std::string&>().c_str(),r.at("total"),r.at("reason"));
    ImGui::EndTable();
}
}
// Host supplies the selected group and a world-space probe. Only the profile
// selection belongs to the UI. Return the displayed proposal for inspection.
void drawWorldEcosystemUI(int group,const std::array<float,3>& centre,int& profile,
                          nlohmann::json& displayed) {
    constexpr const char* ids[]={"grass","oak","pine"};
    constexpr const char* labels[]={"Grass","Oak","Pine"};
    if (profile<0 || profile>=3) profile=0;
    ImGui::PushID("ecosystem");
    // Reserve room for the vertical scrollbar before expanding the result table.
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX()+std::max(1.f,ImGui::GetContentRegionAvail().x-ImGui::GetStyle().ScrollbarSize));
    for (int i=0;i<3;++i) ImGui::RadioButton(labels[i],&profile,i);
    bool selected=displayed.is_object() && displayed.contains("animals") && displayed.contains("at");
    Point at=selected ? displayed.at("at").get<Point>() : centre;
    bool clicked=pickPoint(centre,at);
    if (selected && ImGui::Button("Follow camera")) { selected=false; at=centre; }
    ImGui::TextWrapped("Group %d   (%.1f, %.1f, %.1f)",group,at[0],at[1],at[2]);
    nlohmann::json request={{"group_id",group},{"at",at},{"species",ids[profile]}};
    auto result=rtapi::Result::success();
    if (!selected && !clicked) result=rtapi::ecosystemPreview(request,displayed);
    else if (clicked || displayed.at("group_id")!=group || displayed.at("species")!=ids[profile] ||
             ImGui::Button("Refresh"))
        result=rtapi::ecosystemWhy(request,displayed);
    if (!result.ok) {
        displayed=nullptr;
        ImGui::TextWrapped("%s",result.error.c_str());
        ImGui::PopTextWrapPos();
        ImGui::PopID();
        return;
    }
    const int before=displayed.at("target_count").get<int>();
    const int after=displayed.at("proposed_count").get<int>();
    ImGui::TextWrapped("Next fill: %d → %d",before,after);
    ImGui::TextWrapped("Density × %.3f",displayed.at("multiplier").get<double>());
    ImGui::TextWrapped("Why absent here?");
    if (displayed.contains("animals")) explainTable(displayed);
    constexpr const char* keys[]={"temperature","moisture","slope","elevation"};
    constexpr const char* titles[]={"Temperature","Moisture","Slope","Elevation"};
    const auto& factors=displayed.at("factors");
    const bool expanded=!displayed.contains("animals") || ImGui::TreeNode("Plant details");
    if (expanded) {
        for (int i=0;i<4;++i) {
            if (!factors.contains(keys[i])) ImGui::TextWrapped("%s unknown",titles[i]);
            else ImGui::TextWrapped("%s %.2f%s",titles[i],factors.at(keys[i]).get<double>(),
                      displayed.at("reason")==keys[i] ? " (limiting)" : "");
        }
        if (displayed.contains("animals")) ImGui::TreePop();
    }
    ImGui::TextUnformatted("Existing plants and masks are preserved. Ctrl+Z to undo.");
    ImGui::BeginDisabled(before==after);
    if (ImGui::Button("Apply target")) {
        Json fresh;
        auto applied=rtapi::ecosystemPreview(request,fresh);
        if (applied.ok && fresh.at("target_count")==before && fresh.at("proposed_count")==after)
            applied=rtapi::ecosystemApply(request,fresh);
        else if (applied.ok) ImGui::TextWrapped("Proposal changed. Check the new target.");
        if (!applied.ok) ImGui::TextWrapped("%s",applied.error.c_str());
        else if (displayed.contains("animals")) rtapi::ecosystemWhy(request,displayed);
    }
    ImGui::EndDisabled();
    if (ImGui::TreeNode("Season")) {
        for (const auto& source:Vegetation::floweringState().sources())
            ImGui::TextWrapped("%s · flowers %.0f%% · leaves %.0f%%",source.species.c_str(),
                               source.values.flower*100,source.values.leaf*100);
        ImGui::TreePop();
    }
    ImGui::PopTextWrapPos();
    ImGui::PopID();
}
} // namespace AppRuntime
