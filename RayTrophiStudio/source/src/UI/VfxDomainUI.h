#pragma once

#include "Api/RtApiGameEffects.h"
#include "imgui.h"
#include <algorithm>

namespace VfxDomainUI {
void tick();

inline void inspector(const std::string& domain) {
    using Json = nlohmann::json;
    static int frames = 32, fps = 30;
    static bool loop = false;
    static char name[57]{};
    static std::string error, previous;
    if (previous != domain) {
        previous = domain;
        name[0] = 0;
        error.clear();
    }
    Json status;
    if (!rtapi::gameEffectsCommand("capture.status", Json::object(), status).ok) {
        return;
    }
    ImGui::PushID("DomainVfx");
    const bool busy = status.value("state", "") == "recording";
    const bool failed = status.value("state", "") == "failed";
    if (busy) {
        ImGui::TextWrapped("Recording %s", status.value("domain", "").c_str());
        ImGui::TextWrapped("Clip budget up to %.1f MiB",
                           status.value("max_clip_bytes", 0.0) / 1048576.);
        ImGui::ProgressBar(float(status.at("frame").get<int>()) / status.at("frames").get<int>());
        if (ImGui::Button("Cancel capture")) {
            rtapi::gameEffectsCommand("capture.cancel", Json::object(), status);
        }
    } else {
        if (ImGui::Button(failed ? "Retry Create VFX" : "Create VFX", ImVec2(-1, 0))) {
            const Json config = {{"domain", domain}, {"name", name}, {"frames", frames},
                                 {"fps", fps}, {"loop", loop}};
            const auto result = rtapi::gameEffectsCommand("capture.start", config, status);
            error = result.ok ? "" : result.error;
        }
        ImGui::TextWrapped("Recorded visuals only / %.2f s / PC", float(frames) / fps);
        if (ImGui::TreeNode("Capture settings")) {
            ImGui::TextWrapped("Starts from authored seeds and sources. Uses fixed scene poses.");
            ImGui::SetNextItemWidth(-1);
            ImGui::InputTextWithHint("##Name", "Automatic name", name, sizeof(name));
            ImGui::SetNextItemWidth((std::max)(40.f, ImGui::GetContentRegionAvail().x -
                                               ImGui::CalcTextSize("Frames   ").x));
            ImGui::SliderInt("Frames", &frames, 3, 80, "%d", ImGuiSliderFlags_AlwaysClamp);
            ImGui::SetNextItemWidth((std::max)(40.f, ImGui::GetContentRegionAvail().x -
                                               ImGui::CalcTextSize("Frames   ").x));
            ImGui::SliderInt("FPS", &fps, 10, 60, "%d", ImGuiSliderFlags_AlwaysClamp);
            ImGui::Checkbox("Loop clip", &loop);
            ImGui::TreePop();
        }
        if (!error.empty() || status.value("state", "") == "failed") {
            ImGui::TextWrapped("%s", error.empty() ? status.value("error", "").c_str() :
                                                   error.c_str());
        } else if (status.value("state", "") == "complete") {
            ImGui::TextWrapped("Project / %s", status.value("id", "").c_str());
        }
    }
    ImGui::PopID();
}
} // namespace VfxDomainUI
