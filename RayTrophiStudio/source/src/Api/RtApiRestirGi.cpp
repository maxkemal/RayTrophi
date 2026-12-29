#include "Api/RtApiRestirGi.h"
#include "Api/RtApiRealtimeDenoiser.h"
#include "Backend/VulkanRestirGi.h"
#include "Backend/VulkanBackend.h"
#include "ProjectManager.h"
#include "RtApiInternal.h"
#include "globals.h"

#include <memory>
#include <mutex>

extern std::unique_ptr<Backend::IBackend> g_backend;

namespace rtapi {
namespace {

std::mutex g_settingsMutex;
VulkanRT::RestirGiSettings g_settings;

} // namespace

VulkanRT::RestirGiSettings restirGiSettings() {
    std::lock_guard<std::mutex> lock(g_settingsMutex);
    return g_settings;
}

void applyRestirGiSettings(const VulkanRT::RestirGiSettings& settings) {
    std::lock_guard<std::mutex> lock(g_settingsMutex);
    g_settings = settings;
}

Result setRestirGi(std::optional<bool> enabled,
                   std::optional<int> temporal_m_max,
                   std::optional<int> spatial_samples,
                   std::optional<bool> visibility_ray) {
    if (!g_ctx) {
        return notBound();
    }
    const auto previous = restirGiSettings();
    auto next = previous;
    if (enabled) {
        next.enabled = *enabled;
    }
    if (temporal_m_max) {
        next.temporal_m_max = *temporal_m_max;
    }
    if (spatial_samples) {
        next.spatial_samples = *spatial_samples;
    }
    if (visibility_ray) {
        next.visibility_ray = *visibility_ray;
    }
    if (next.temporal_m_max < 1 || next.temporal_m_max > 20) {
        return Result::fail("temporal_m_max must be in [1, 20]");
    }
    if (next.spatial_samples < 0 || next.spatial_samples > 3) {
        return Result::fail("spatial_samples must be in [0, 3]");
    }
    if (next.enabled && !g_ctx->render_settings.realtime_denoiser.enabled) {
        return Result::fail("ReSTIR GI requires SVGF (render.set_realtime_denoiser mode='svgf')");
    }

    applyRestirGiSettings(next);
    if (next.enabled != previous.enabled ||
        next.temporal_m_max != previous.temporal_m_max ||
        next.spatial_samples != previous.spatial_samples ||
        next.visibility_ray != previous.visibility_ray) {
        ProjectManager::getInstance().markModified();
    }
    if (auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get())) {
        vk->requestPresentRefresh();
    }
    g_ctx->start_render = true;
    return Result::success();
}

VulkanRT::RestirGiStats restirGiStats(bool synchronize) {
    auto stats = VulkanRT::VulkanRestirGi::queryActiveStats(synchronize);
    const auto settings = restirGiSettings();
    if (!settings.enabled && !stats.active) {
        stats.reason = "disabled";
    }
    return stats;
}

} // namespace rtapi
