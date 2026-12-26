#include "WorldTimeUI.h"
#include "Api/RtApiWorldTime.h"
#include "imgui.h"

namespace AppRuntime {
// Replaces the inline drawCalendar in scene_ui_world.cpp.
void drawWorldTimeUI() {
    using Json=nlohmann::json;
    Json now;
    if (auto r=rtapi::worldTimeGet(now); !r) {ImGui::TextWrapped("%s",r.error.c_str());return;}
    ImGui::PushID("calendar");
    Json patch = Json::object();
    bool regrowth = now.value("regrowth", false);
    if (ImGui::Checkbox("Seasonal regrowth", &regrowth)) {
        patch["regrowth"] = regrowth;
    }
    bool drive=now.at("drive_sun").get<bool>();

    if (ImGui::Checkbox("Drive sun",&drive)) patch["drive_sun"]=drive;
    auto input=[&](const char* key,const char* label){
        ImGui::TextWrapped("%s",label);
        ImGui::SetNextItemWidth(-1);
        double v=now.at(key).get<double>();
        ImGui::PushID(key);
        if (ImGui::InputDouble("##value",&v,0,0,"%.6g")) patch[key]=v;
        ImGui::PopID();
    };
    int day=now.at("day_of_year").get<int>();
    ImGui::TextWrapped("Day of year (1 to 365)");
    ImGui::SetNextItemWidth(-1);
    if (ImGui::SliderInt("##day",&day,1,365,"%d",ImGuiSliderFlags_AlwaysClamp))
        patch["day_of_year"]=day;
    ImGui::BeginDisabled(!drive);
    input("hour","Hour (0 to <24)");
    ImGui::EndDisabled();
    input("latitude","Latitude (degrees)");
    input("rate","World seconds per second");
    if (now.at("sunrise").is_number() && now.at("sunset").is_number())
        ImGui::TextWrapped("Sunrise %.2f h, sunset %.2f h",now.at("sunrise").get<double>(),now.at("sunset").get<double>());
    else ImGui::TextWrapped("No sunrise or sunset today.");
    if (!patch.empty()) {
        Json reply;
        if (auto r=rtapi::worldTimeSet(patch,reply); !r) ImGui::TextWrapped("%s",r.error.c_str());
    }
    ImGui::PopID();
}
} // namespace AppRuntime
