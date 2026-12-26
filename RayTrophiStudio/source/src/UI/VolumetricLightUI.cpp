#include "VolumetricLightUI.h"
#include "Api/RtApiVolumetricLight.h"
#include "imgui.h"

namespace AppRuntime {
void drawVolumetricLightUI() {
    using Json = nlohmann::json;
    Json now;
    if (auto r = rtapi::worldLightVolumeGet(now); !r) { ImGui::TextWrapped("%s", r.error.c_str()); return; }
    ImGui::PushID("light_volume");
    Json patch = Json::object();
    bool enabled = now.at("enabled").get<bool>();
    if (ImGui::Checkbox("Light Volume (viewport and game)", &enabled)) patch["enabled"] = enabled;
    ImGui::BeginDisabled(!enabled);
    auto slider = [&](const char* key, const char* label, float lo, float hi, const char* format,
                      ImGuiSliderFlags flags = 0) {
        float v = now.at(key).get<float>();
        if (ImGui::SliderFloat(label, &v, lo, hi, format, flags | ImGuiSliderFlags_AlwaysClamp)) patch[key] = v;
    };
    slider("dust_density", "Dust density (1/m)", 0.0f, 0.1f, "%.4f", ImGuiSliderFlags_Logarithmic);
    slider("dust_gain", "Dust light", 0.0f, 10.0f, "%.2f");
    slider("dust_height_m", "Dust top (m)", -500.0f, 3000.0f, "%.1f");
    slider("dust_falloff", "Thinning above (1/m)", 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_Logarithmic);
    slider("dust_anisotropy", "Forward scattering", -0.95f, 0.95f, "%.2f");
    slider("patchiness", "Patchiness", 0.0f, 1.0f, "%.2f");
    slider("patch_size_m", "Patch size (m)", 0.5f, 200.0f, "%.1f");
    ImGui::EndDisabled();
    if (now.at("drawn").get<bool>()) {
        ImGui::TextWrapped("Lights the height fog and the dust through %d shadow cascades. Shafts reach %.0f m.",
                           now.at("cascades").get<int>(), now.at("shadow_distance_m").get<double>());
    } else {
        ImGui::TextWrapped("Not drawn: %s", now.at("reason").get<std::string>().c_str());
    }
    if (!patch.empty()) {
        Json reply;
        if (auto r = rtapi::worldLightVolumeSet(patch, reply); !r) ImGui::TextWrapped("%s", r.error.c_str());
    }
    ImGui::PopID();
}
} // namespace AppRuntime
