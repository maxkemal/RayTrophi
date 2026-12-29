#include "Api/RtApiResult.h"
#include "Api/RtApiRestirGi.h"
#include "imgui.h"

namespace rtapi {

void drawRestirGiControls() {
    static std::string error;
    auto apply = [&](const Result& result) {
        error = result.ok ? std::string() : result.error;
    };

    auto settings = restirGiSettings();
    bool enabled = settings.enabled;
    if (ImGui::Checkbox("ReSTIR GI (Moving Diffuse Reuse)", &enabled)) {
        apply(setRestirGi(enabled));
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Reuse diffuse second-bounce GI samples temporally and spatially "
                          "before SVGF while moving (Vulkan Full RT). Off by default; saved "
                          "with the project. Requires SVGF enabled.");
    }
    if (!error.empty()) {
        ImGui::TextWrapped("%s", error.c_str());
    }
    if (!settings.enabled) {
        return;
    }

    if (ImGui::SliderInt("ReSTIR Temporal M Max", &settings.temporal_m_max, 1, 20)) {
        apply(setRestirGi({}, settings.temporal_m_max));
    }
    if (ImGui::SliderInt("ReSTIR Spatial Samples", &settings.spatial_samples, 0, 3)) {
        apply(setRestirGi({}, {}, settings.spatial_samples));
    }
    bool visibilityRay = settings.visibility_ray;
    if (ImGui::Checkbox("ReSTIR Visibility Ray", &visibilityRay)) {
        apply(setRestirGi({}, {}, {}, visibilityRay));
    }

    const auto stats = restirGiStats(false);
    if (stats.gpu_timing_available) {
        ImGui::Text("ReSTIR GI: %.2f ms (T %.2f / S %.2f), accept %.1f%%",
                    stats.total_ms,
                    stats.temporal_ms,
                    stats.spatial_ms,
                    stats.accept_rate * 100.0);
    } else if (!stats.reason.empty()) {
        ImGui::TextWrapped("ReSTIR GI: %s", stats.reason.c_str());
    }
}

} // namespace rtapi
