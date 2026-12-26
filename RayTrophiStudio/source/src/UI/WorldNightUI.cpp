#include "WorldNightUI.h"
#include "Api/RtApiWorldNight.h"
#include "Atmosphere/NightSky.h"
#include "imgui.h"

namespace AppRuntime {
void drawWorldNightUI() {
    using Json = nlohmann::json;
    Json now;
    if (auto r = rtapi::worldNightGet(now); !r) { ImGui::TextWrapped("%s", r.error.c_str()); return; }
    ImGui::PushID("night");
    Json patch = Json::object();
    bool enabled = now.at("enabled").get<bool>();
    if (ImGui::Checkbox("Moon and stars", &enabled)) patch["enabled"] = enabled;
    ImGui::BeginDisabled(!enabled);
    auto slider = [&](const char* key, const char* label, float lo, float hi, const char* format) {
        float v = now.at(key).get<float>();
        ImGui::TextWrapped("%s", label);
        ImGui::PushID(key);
        ImGui::SetNextItemWidth(-1);
        if (ImGui::SliderFloat("##value", &v, lo, hi, format, ImGuiSliderFlags_AlwaysClamp)) {
            patch[key] = v;
        }
        ImGui::PopID();
    };
    slider("moon_age_days", "Moon age (days)", 0.0f, 29.5f, "%.1f");
    ImGui::TextWrapped("0 new moon, 14.8 full. %.0f%% lit, %.0f degrees above the horizon.",
                       100.0 * now.at("illuminated_fraction").get<double>(), now.at("moon_elevation").get<double>());
    slider("night_brightness", "Night brightness", 0.0f, 10.0f, "%.2f");
    slider("moon_intensity", "Moonlight", 0.0f, 10.0f, "%.2f");
    slider("moon_size", "Moon size", 0.2f, 10.0f, "%.2f");
    slider("star_intensity", "Stars", 0.0f, 10.0f, "%.2f");
    slider("milky_way", "Milky Way", 0.0f, 10.0f, "%.2f");
    ImGui::EndDisabled();
    if (enabled) {
        ImGui::TextWrapped("Scene lit by: %s (%.4f of the sun)", now.at("active_light").get<std::string>().c_str(),
                           now.at("light_strength").get<double>());
        if (now.at("scene_light").get<int>() < 0)
            ImGui::TextWrapped("No directional light follows the sky sun, so the moon lights only the air.");
    }
    if (!patch.empty()) {
        Json reply;
        if (auto r = rtapi::worldNightSet(patch, reply); !r) ImGui::TextWrapped("%s", r.error.c_str());
    }
    ImGui::PopID();
}
} // namespace AppRuntime
