#include "Api/RtApiRender.h"
#include "RtApiInternal.h"
#include "scene_ui.h"
#include "Backend/VulkanBackend.h"
#include "globals.h"
#include "ProjectManager.h"

#include <cmath>
#include <memory>
#include "Api/RtApiRealtimeDenoiser.h"

extern std::unique_ptr<Backend::IBackend> g_backend;

namespace rtapi {
VulkanRT::RealtimeDenoiserSettings realtimeDenoiserSettings() {
    return g_ctx ? g_ctx->render_settings.realtime_denoiser :
        VulkanRT::RealtimeDenoiserSettings{};
}

Result setRealtimeDenoiser(const std::optional<std::string>& mode,
    std::optional<int> atrous_iterations, std::optional<int> history_max,
    std::optional<float> firefly_clip, std::optional<float> still_noise,
    std::optional<bool> debug_history, std::optional<bool> scene_motion) {
    if (!g_ctx) {
        return notBound();
    }
    const auto previous = realtimeDenoiserSettings();
    auto next = previous;
    if (mode) {
        if (*mode != "off" && *mode != "svgf") {
            return Result::fail("mode must be 'off' or 'svgf'");
        }
        next.enabled = *mode == "svgf";
    }
    if (atrous_iterations) {
        next.atrous_iterations = *atrous_iterations;
    }
    if (history_max) {
        next.history_max = *history_max;
    }
    if (firefly_clip) {
        next.firefly_clip = *firefly_clip;
    }
    if (still_noise) {
        next.still_noise = *still_noise;
    }
    if (debug_history) {
        next.debug_history = *debug_history;
    }
    if (scene_motion) {
        next.scene_motion = *scene_motion;
    }
    if (next.atrous_iterations < 1 || next.atrous_iterations > 5) {
        return Result::fail("atrous_iterations must be in [1, 5]");
    }
    if (next.history_max < 1 || next.history_max > 64) {
        return Result::fail("history_max must be in [1, 64]");
    }
    if (!std::isfinite(next.firefly_clip) ||
        next.firefly_clip < 0.1f || next.firefly_clip > 10.0f) {
        return Result::fail("firefly_clip must be finite and in [0.1, 10]");
    }
    if (!std::isfinite(next.still_noise) || next.still_noise < 0.0f ||
        next.still_noise > 0.5f) {
        return Result::fail("still_noise must be finite and in [0, 0.5] (0 = off)");
    }
    if (next.enabled && !g_ctx->render_settings.motion_aov_enabled) {
        return Result::fail("SVGF requires render.set_motion enabled=true");
    }
    // Commit only after validation. The project persists authored settings;
    // diagnostic views and runtime history remain session state.
    g_ctx->render_settings.realtime_denoiser = next;
    if (next.enabled != previous.enabled ||
        next.atrous_iterations != previous.atrous_iterations ||
        next.history_max != previous.history_max ||
        next.firefly_clip != previous.firefly_clip ||
        next.still_noise != previous.still_noise ||
        next.scene_motion != previous.scene_motion) {
        ProjectManager::getInstance().markModified();
    }
    if (auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get())) {
        vk->requestPresentRefresh();
    }
#ifdef RT_PLAYER
    if (auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(g_ctx->backend_ptr);
        vk && vk->directRtPresenting() && next.enabled != previous.enabled) {
        // A settled frame's HDR accumulation is raw. Trace again so enabling
        // SVGF publishes through the denoiser instead of tonemapping raw HDR.
        vk->resetAccumulation();
    }
#endif
    g_ctx->start_render = true;
    return Result::success();
}

VulkanRT::RealtimeDenoiserStats realtimeDenoiserStats(bool synchronize) {
#ifdef RT_PLAYER
    if (auto* vk = g_ctx ? dynamic_cast<Backend::VulkanBackendAdapter*>(g_ctx->backend_ptr) : nullptr;
        vk && vk->directRtPresenting()) {
        return vk->realtimeDenoiserStats(synchronize);
    }
#endif
    if (auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get())) {
        return vk->realtimeDenoiserStats(synchronize);
    }
    VulkanRT::RealtimeDenoiserStats result;
    result.reason = "Vulkan render backend required";
    return result;
}

void updateRealtimeDenoiserPolicy(bool cameraMoving, bool finalRender) {
    auto settings = realtimeDenoiserSettings();
    if (finalRender) {
        settings.enabled = false;
    }
    if (auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get())) {
        const bool wasMoving = vk->realtimeDenoiserStats(false).moving;
        vk->configureRealtimeDenoiser(settings, cameraMoving);
        if (g_ctx && vk->configureUpscale(g_ctx->render_settings.upscale,
                vk->realtimeDenoiserStats(false).moving,
                ui.viewport_settings.shading_mode == 2 && !finalRender)) {
            g_ctx->start_render = true;
        }
        if (wasMoving && !vk->realtimeDenoiserStats(false).moving && settings.enabled) {
            vk->requestPresentRefresh();
            if (g_ctx) {
                g_ctx->start_render = true;
            }
        }
    }
}

bool realtimeDenoiserOwnsViewport(Backend::IBackend* backend) {
    auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(backend);
    return vk && vk->realtimeDenoiserOwnsViewport();
}
} // namespace rtapi
