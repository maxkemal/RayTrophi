#include "UI/PlayTransportBar.h"

#include "Api/RtApi.h"
#include "Api/RtApiGame.h"
#include "Api/RtApiPresentationTier.h"
#include "Core/PlayerThirdPersonController.h"
#include "Game/GameRuntime.h"
#include "globals.h"
#include "imgui.h"

#include <string>

namespace PlayTransportBar {
namespace {
void transportButton(const char* label, const char* operation, std::string& error) {
    if (!ImGui::Button(label)) {
        return;
    }
    nlohmann::json status;
    const auto result = rtapi::gamePlaytest(operation, status);
    error = result.ok ? std::string{} : result.error;
    if (!result.ok) {
        SCENE_LOG_WARN("[Playtest] " + result.error);
    }
}

void drawRenderTier(std::string& lastError) {
    if (!ImGui::BeginMenu("Render Tier")) {
        return;
    }
    struct Tier {
        const char* value;
        const char* label;
    };
    constexpr Tier tiers[] = {
        {"automatic", "Automatic"},
        {"fast_raster", "Fast Raster"},
        {"hybrid_rayfusion_rt", "Hybrid RT"},
        {"full_vulkan_rt", "Full RT"},
    };
    nlohmann::json status;
    const auto read = rtapi::getPresentationStatus(status);
    if (read.ok) {
        const std::string requested = status.value("requested_tier", std::string{});
        for (const auto& tier : tiers) {
            if (ImGui::MenuItem(tier.label, nullptr, requested == tier.value)) {
                const auto result = rtapi::setPresentationTier(tier.value, status);
                lastError = result.ok ? std::string{} : result.error;
            }
        }
        const std::string fallback = status.value("fallback_reason", std::string{});
        if (!fallback.empty()) {
            ImGui::Separator();
            ImGui::TextDisabled("%s", fallback.c_str());
        }
    } else {
        ImGui::TextDisabled("%s", read.error.c_str());
    }
    if (!lastError.empty()) {
        ImGui::TextUnformatted(lastError.c_str());
    }
    ImGui::EndMenu();
}
}

void draw() {
    static std::string lastError;
    static std::string tierError;
    const auto& state = Game::playtest();
    const bool active = state.active;
    transportButton(active ? "Stop Playtest###playtest_transport"
                           : "Playtest###playtest_transport",
                    active ? "stop" : "start", lastError);
    if (ImGui::IsItemHovered()) {
        if (!lastError.empty()) {
            ImGui::SetTooltip("%s", lastError.c_str());
        } else {
            ImGui::SetTooltip("%s", active ? "Stop the Studio playtest"
                                           : "Run the current scene in Studio");
        }
    }
    if (state.active && ImGui::BeginMenu("Transport")) {
        transportButton(state.paused ? "Resume" : "Pause",
                        state.paused ? "resume" : "pause", lastError);
        ImGui::SameLine();
        ImGui::BeginDisabled(!state.paused || state.step_pending);
        transportButton("Step", "step", lastError);
        ImGui::EndDisabled();
        if (AppRuntime::thirdPersonController().ready()) {
            transportButton(state.ejected ? "Possess" : "Eject",
                            state.ejected ? "possess" : "eject", lastError);
        }
        if (!lastError.empty()) {
            ImGui::TextWrapped("%s", lastError.c_str());
        }
        ImGui::EndMenu();
    }
    drawRenderTier(tierError);
}
}
