#include "UI/PlayTransportBar.h"

#include "Api/RtApiGame.h"
#include "Api/RtApiPresentationTier.h"
#include "Core/PlayerCharacterController.h"
#include "Game/GameRuntime.h"
#include "UI/GameInputRecordUI.h"
#include "globals.h"
#include "imgui.h"
#include "ui_modern.h"

#include <string>

namespace PlayTransportBar {
namespace {

bool transportButton(const char* label, const char* operation, const ImVec4* tint,
                     std::string& error) {
    if (tint) {
        ImVec4 hovered = *tint;
        hovered.w = 0.36f;
        ImVec4 active = *tint;
        active.w = 0.50f;
        ImVec4 idle = *tint;
        idle.w = 0.22f;
        ImGui::PushStyleColor(ImGuiCol_Button, idle);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hovered);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, active);
    }
    const bool clicked = ImGui::Button(label);
    if (tint) {
        ImGui::PopStyleColor(3);
    }
    if (!clicked) {
        return false;
    }
    nlohmann::json status;
    const auto result = rtapi::gamePlaytest(operation, status);
    error = result.ok ? std::string{} : result.error;
    if (!result.ok) {
        SCENE_LOG_WARN("[Playtest] " + result.error);
    }
    return true;
}

const char* shortTierLabel(const std::string& tier) {
    if (tier == "fast_raster") {
        return "Fast Raster";
    }
    if (tier == "hybrid_rayfusion_rt") {
        return "Hybrid RT";
    }
    if (tier == "full_vulkan_rt") {
        return "Full RT";
    }
    return "Auto RT";
}

void drawRenderTier(std::string& lastError) {
    struct Tier {
        const char* value;
        const char* label;
        const char* description;
    };
    constexpr Tier tiers[] = {
        {"automatic", "Automatic", "Selects the highest supported hardware tier"},
        {"fast_raster", "Fast Raster", "Zero-AS RayFusion + TAA (PC / iGPU / Android)"},
        {"hybrid_rayfusion_rt", "Hybrid RT", "RayQuery shadows/GI + FSR 3.1"},
        {"full_vulkan_rt", "Full RT", "Path-Traced Vulkan RT + SVGF + FSR 3.1"},
    };

    nlohmann::json status;
    const auto read = rtapi::getPresentationStatus(status);
    std::string activeTier = "automatic";
    std::string requestedTier = "automatic";
    if (read.ok) {
        activeTier = status.value("active_tier", status.value("requested_tier", std::string{}));
        requestedTier = status.value("requested_tier", std::string{});
    }

    const auto& colors = ThemeManager::instance().current().colors;
    ImVec4 badgeColor = colors.accent;
    if (activeTier == "fast_raster") {
        badgeColor = colors.success;
    } else if (activeTier == "full_vulkan_rt") {
        badgeColor = colors.primary;
    }

    const std::string menuLabel = std::string("Tier: ") + shortTierLabel(activeTier)
        + "###render_tier_menu";
    ImGui::PushStyleColor(ImGuiCol_Text, badgeColor);
    const bool open = ImGui::BeginMenu(menuLabel.c_str());
    ImGui::PopStyleColor();
    if (!open) {
        return;
    }

    if (read.ok) {
        const bool hasHwRt = status.value("hardware_rt", false);
        const bool hasRayQuery = status.value("ray_query", false);
        for (const auto& tier : tiers) {
            const bool supported =
                (std::string(tier.value) == "hybrid_rayfusion_rt") ? (hasHwRt && hasRayQuery)
                : (std::string(tier.value) == "full_vulkan_rt") ? hasHwRt
                : true;
            const std::string itemLabel = supported
                ? std::string(tier.label)
                : (std::string(tier.label) + " (Unsupported)");
            if (ImGui::MenuItem(itemLabel.c_str(), nullptr, requestedTier == tier.value, supported)) {
                const auto result = rtapi::setPresentationTier(tier.value, status);
                lastError = result.ok ? std::string{} : result.error;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("%s", supported
                    ? tier.description
                    : "Requires a graphics card with hardware Ray Tracing support.");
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
        ImGui::TextColored(colors.error, "%s", lastError.c_str());
    }
    ImGui::EndMenu();
}

void drawViewportGizmosMenu() {
    const auto settings = rtapi::gameDebugOverlaySettings();
    const bool anyActive =
        settings.colliders || settings.triggers || settings.paths || settings.domains;
    const auto& colors = ThemeManager::instance().current().colors;
    if (anyActive) {
        ImGui::PushStyleColor(ImGuiCol_Text, colors.accent);
    }
    const bool open = ImGui::BeginMenu("Gizmos###playtest_gizmos_menu");
    if (anyActive) {
        ImGui::PopStyleColor();
    }
    if (!open) {
        return;
    }

    nlohmann::json current;
    if (rtapi::gameDebugOverlay(nlohmann::json::object(), current).ok) {
        const auto toggleItem = [&](const char* label, const char* key, const char* tip) {
            bool enabled = current.value(key, false);
            if (ImGui::MenuItem(label, nullptr, &enabled)) {
                nlohmann::json updated;
                rtapi::gameDebugOverlay({{key, enabled}}, updated);
            }
            if (tip && ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", tip);
            }
        };
        toggleItem("Jolt Colliders", "colliders", "Live Jolt collision shape wireframes");
        toggleItem("Trigger Volumes", "triggers", "TriggerVolume sensor bounds");
        toggleItem("Nav / Mover Paths", "paths", "Mover waypoints and travel direction");
        toggleItem("Sim Domains", "domains", "Unified Fluid / Gas / Matter grid bounds");
    }
    ImGui::EndMenu();
}

} // namespace

void draw() {
    static std::string lastError;
    static std::string tierError;

    const auto& colors = ThemeManager::instance().current().colors;
    const auto& state = Game::playtest();
    const bool active = state.active;

    const ImVec4 playTint = active ? colors.error : colors.success;
    transportButton(active ? "Stop###playtest_transport" : "Play###playtest_transport",
                    active ? "stop" : "start", &playTint, lastError);
    if (ImGui::IsItemHovered()) {
        if (!lastError.empty()) {
            ImGui::SetTooltip("%s", lastError.c_str());
        } else {
            ImGui::SetTooltip("%s", active
                ? "Stop Studio Playtest and restore pre-play scene"
                : "Start live Playtest in Studio");
        }
    }

    if (active) {
        const ImVec4* pauseTint = state.paused ? &colors.warning : nullptr;
        transportButton(state.paused ? "Resume###playtest_pause" : "Pause###playtest_pause",
                        state.paused ? "resume" : "pause", pauseTint, lastError);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("%s", state.paused ? "Resume simulation" : "Pause simulation");
        }

        ImGui::BeginDisabled(!state.paused || state.step_pending);
        transportButton("Step###playtest_step", "step", nullptr, lastError);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("Advance exactly one 1/60s simulation step (while paused)");
        }
        ImGui::EndDisabled();

        transportButton("Restart###playtest_restart", "restart", &colors.accent, lastError);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Restart Playtest from the initial snapshot without leaving Play mode");
        }

        if (AppRuntime::characterController().ready()) {
            const ImVec4* ejectTint = state.ejected ? &colors.accent : nullptr;
            transportButton(state.ejected ? "Possess###playtest_eject" : "Eject###playtest_eject",
                            state.ejected ? "possess" : "eject", ejectTint, lastError);
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", state.ejected
                    ? "Return control to the player character"
                    : "Detach editor camera to inspect the live scene");
            }
        }
    }

    drawRenderTier(tierError);
    drawViewportGizmosMenu();
    if (active) {
        GameInputRecordUI::drawMenu();
    }
}

} // namespace PlayTransportBar
