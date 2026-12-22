#pragma once

#include "Api/RtApiViewport.h"
#include "Api/RtApiRender.h"
#include "Api/RtApiPresentationTier.h"
#include "Api/RtApiUpscale.h"
#include "imgui.h"

#include <chrono>
#include <string>

namespace AppRuntime {

inline void drawPlayerRenderHud(bool hasFrame, int viewportWidth, int viewportHeight) {
    using Clock = std::chrono::steady_clock;
    struct Snapshot {
        Clock::time_point nextRead{};
        std::string path;
        std::string aa;
        uint32_t inputWidth = 0;
        uint32_t inputHeight = 0;
        uint32_t outputWidth = 0;
        uint32_t outputHeight = 0;
    };
    static Snapshot snapshot;
    // A cold RT start can precede the first published swapchain image.
    static nlohmann::json presentation;
    static bool validPresentation = false;
    static rtapi::RtPipelineStatusInfo build;
    static bool requestedRt = false;
    const auto now = Clock::now();
    const bool refresh = now >= snapshot.nextRead;
    if (refresh) {
        snapshot = {};
        snapshot.nextRead = now + std::chrono::milliseconds(250);
        validPresentation = rtapi::getPresentationStatus(presentation).ok;
        requestedRt = validPresentation &&
            presentation.value("requested_tier", "") == "full_vulkan_rt";
        if (requestedRt) build = rtapi::rtPipelineStatus();
    }
    if (requestedRt && build.state == "compiling") {
        const int seconds = static_cast<int>(build.compile_seconds);
        ImGui::TextWrapped(build.awaiting_install
            ? "Ray tracing shaders compiled (%d:%02d), switching to Full Vulkan RT..."
            : "Compiling ray tracing shaders (first use after a shader update)... %d:%02d",
            seconds / 60, seconds % 60);
        return;
    }
    if (requestedRt && build.state == "failed")
        ImGui::TextWrapped("Ray tracing shader build failed: %s", build.error.c_str());
    if (!hasFrame) return;
    if (refresh) {
        if (validPresentation) {
            const bool fullRt = presentation.value("direct_rt_presenting", false);
            const bool hybrid = presentation.value("active_tier", "") == "hybrid_rayfusion_rt";
            snapshot.path = fullRt ? "Full Vulkan RT" :
                hybrid ? "RayFusion raster + RT" : "Raster";
            const auto upscale = rtapi::upscaleStats(false);
            if (upscale.active && upscale.dispatches > 0 && upscale.render_w > 0 &&
                upscale.render_h > 0 && upscale.display_w > 0 && upscale.display_h > 0) {
                switch (upscale.dispatched_quality) {
                case VulkanRT::UpscaleQuality::NativeAA: snapshot.aa = "FSR Native AA"; break;
                case VulkanRT::UpscaleQuality::Quality: snapshot.aa = "FSR Quality"; break;
                case VulkanRT::UpscaleQuality::Balanced: snapshot.aa = "FSR Balanced"; break;
                case VulkanRT::UpscaleQuality::Performance: snapshot.aa = "FSR Performance"; break;
                case VulkanRT::UpscaleQuality::UltraPerformance:
                    snapshot.aa = "FSR Ultra Performance";
                    break;
                }
                snapshot.inputWidth = upscale.render_w;
                snapshot.inputHeight = upscale.render_h;
                snapshot.outputWidth = upscale.display_w;
                snapshot.outputHeight = upscale.display_h;
            } else if (viewportWidth > 0 && viewportHeight > 0) {
                snapshot.aa = fullRt ? "Native (FSR inactive)" : "AA off";
                if (fullRt && upscale.bridge_active) {
                    snapshot.aa = "Native (FSR history fade)";
                }
                if (!fullRt) {
                    const auto taa = rtapi::viewportTaa();
                    if (taa.supported && taa.enabled && taa.inactive_reason.empty()) {
                        snapshot.aa = "Raster TAA";
                    }
                }
                snapshot.inputWidth = snapshot.outputWidth = static_cast<uint32_t>(viewportWidth);
                snapshot.inputHeight = snapshot.outputHeight = static_cast<uint32_t>(viewportHeight);
            }
        }
    }
    if (snapshot.path.empty()) {
        return;
    }
    ImGui::TextWrapped("Path: %s", snapshot.path.c_str());
    if (snapshot.inputWidth > 0) {
        ImGui::TextWrapped("AA: %s", snapshot.aa.c_str());
        ImGui::TextWrapped("Internal %u x %u -> AA %u x %u",
            snapshot.inputWidth, snapshot.inputHeight, snapshot.outputWidth, snapshot.outputHeight);
    }
}

} // namespace AppRuntime
