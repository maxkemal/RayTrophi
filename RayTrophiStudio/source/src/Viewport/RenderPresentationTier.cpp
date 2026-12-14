#include "Viewport/RenderPresentationTier.h"
#include "Api/RtApiViewport.h"
#include "Api/RtApiPresentationTier.h"
#include "Backend/VulkanBackend.h"
#include "Backend/VulkanViewportBackend.h"
#include "Viewport/SkinnedAsScheduler.h"

#include <cmath>
#include <functional>
#include <mutex>
#include <string>

namespace Backend {

bool VulkanBackendAdapter::allowsPresentationRayFusionAS() const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    const bool hardwareRt = m_device && m_device->hasHardwareRT();
    const bool rayQuery = m_device && m_device->getCapabilities().supportsRayQuery;
    return resolvePresentationTier(m_presentationTier, hardwareRt, rayQuery).active !=
           RenderPresentationTier::FastRaster;
}

void VulkanBackendAdapter::setPresentationTier(RenderPresentationTier tier) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (m_presentationTier == tier && m_directRtFailure.empty()) {
        return;
    }
    m_directRtFailure.clear();
    if (tier != RenderPresentationTier::FullVulkanRT) {
        retireDirectRtImage();
    }
    const bool wasFastRaster = m_presentationTier == RenderPresentationTier::FastRaster;
    const bool isFastRaster = tier == RenderPresentationTier::FastRaster;
    if (isFastRaster && !wasFastRaster) {
        m_savedPresentationRtShadow = rtShadowAllowed();
    }
    m_presentationTier = tier;
    if (isFastRaster) {
        setRtShadow(false);
    } else if (wasFastRaster) {
        setRtShadow(m_savedPresentationRtShadow);
    }
    m_interactiveViewport.dirty = true;
    requestPresentRefresh();
}

nlohmann::json VulkanBackendAdapter::presentationStatus() const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    const bool hardwareRt = m_device && m_device->hasHardwareRT();
    const bool rayQuery = m_device && m_device->getCapabilities().supportsRayQuery;
    auto decision = resolvePresentationTier(m_presentationTier, hardwareRt, rayQuery);
    std::string reason = decision.fallbackReason;
    if (m_presentationTier == RenderPresentationTier::FullVulkanRT) {
        if (m_directRtPresenting) {
            decision.active = RenderPresentationTier::FullVulkanRT;
            reason.clear();
        } else if (!m_directRtFailure.empty()) {
            reason = m_directRtFailure;
        } else if (wantsDirectRtPresentation()) {
            reason = "waiting for the first directly presented RT frame";
        } else if (hardwareRt) {
            reason = "direct presentation requires a Vulkan 1.3 KHR Windows Player swapchain";
        }
    }
    RayFusionSceneASStatus as{};
    getRayFusionSceneASStatus(as);
    VulkanRT::UpscaleStats rasterFsr;
    if (const auto* viewport = dynamic_cast<const VulkanViewportBackend*>(this)) {
        rasterFsr = viewport->rasterFsrStatus();
    }
    // Skinned refit priority. The deferred_* counters are cumulative slot-frames
    // (a stale slot skipped on one frame counts once); compare deltas. They do
    // not fall on an AS rebuild, only when the scene AS is destroyed/yielded.
    const SkinnedAsPolicy skinPolicy = skinnedAsPolicy();
    SkinnedAsTotals skinTotals{};
    SkinnedAsPlanStats skinLast{};
    if (const SkinnedAsScheduler* scheduler = rayFusionSkinnedAsScheduler(m_rayFusionSceneAS.get())) {
        skinTotals = scheduler->totals();
        skinLast = scheduler->lastPlan();
    }
    return {
        {"requested_tier", std::string(presentationTierName(m_presentationTier))},
        {"active_tier", std::string(presentationTierName(decision.active))},
        {"hardware_rt", hardwareRt},
        {"ray_query", rayQuery},
        {"fallback_reason", reason},
        {"direct_rt_presenting", m_directRtPresenting},
        {"direct_rt_frames", m_directRtFrames},
        {"direct_rt_readbacks", m_directRtReadbacks},
        {"direct_rt_svgf", m_directRtPresenting && m_svgfThisFrame},
        {"direct_rt_billboard_draws", m_directRtPresenting ? m_directRtBillboardDraws : 0u},
        {"direct_rt_fsr", m_directRtPresenting && m_upscale.active()},
        {"raster_fsr_active", rasterFsr.active && !m_directRtPresenting},
        {"raster_fsr_scale", rasterFsr.effective_scale},
        {"raster_fsr_dispatches", rasterFsr.dispatches},
        {"raster_fsr_reason", !rasterFsr.available && rasterFsr.reason != "not initialized"
            ? rasterFsr.reason : rasterFsr.inactive_reason},
        {"rayfusion_scene_as", !m_directRtPresenting && allowsPresentationRayFusionAS() && as.ready},
        {"rayfusion_scene_as_resident_bytes", as.as_bytes},
        {"tlas_recorded_refreshes", as.tlas_recorded_refreshes},
        {"skin_refits", as.skin_refits},
        {"skin_refit_ms", as.last_skin_refit_ms},
        {"tlas_sync_rebuilds", as.tlas_sync_rebuilds},
        {"skinned_refits_pending", rayFusionSkinnedRefitsPending()},
        {"skin_min_screen_px", skinPolicy.minScreenPx},
        {"skin_max_defer_frames", skinPolicy.maxDeferFrames},
        {"skin_refit_plans", skinTotals.plans},
        {"skin_refits_planned", skinTotals.planned},
        {"skin_refits_overdue", skinTotals.overdue},
        {"skin_refits_deferred_offscreen", skinTotals.deferredOffscreen},
        {"skin_refits_deferred_small", skinTotals.deferredSmall},
        {"skin_refits_deferred_budget", skinTotals.deferredBudget},
        {"skin_refit_max_staleness_frames", skinLast.maxStalenessFrames},
        {"skin_refit_peak_staleness_frames", skinTotals.peakStalenessFrames},
        {"raster_skinned_motion_variant", m_rasterSkinnedMotionVariant},
    };
}

} // namespace Backend

namespace rtapi {

void forEachViewportBackend(const std::function<void(Backend::IBackend&)>& fn);

Result getPresentationStatus(nlohmann::json& output) {
    bool found = false;
    forEachViewportBackend([&](Backend::IBackend& backend) {
        if (!found) {
            if (auto* vulkan = dynamic_cast<Backend::VulkanBackendAdapter*>(&backend)) {
                output = vulkan->presentationStatus();
                found = true;
            }
        }
    });
    return found ? Result::success() : Result::fail("no Vulkan viewport backend");
}

Result setPresentationTier(const std::string& name, nlohmann::json& output) {
    using Backend::RenderPresentationTier;
    RenderPresentationTier tier;
    if (name == "automatic") {
        tier = RenderPresentationTier::Automatic;
    } else if (name == "fast_raster") {
        tier = RenderPresentationTier::FastRaster;
    } else if (name == "hybrid_rayfusion_rt") {
        tier = RenderPresentationTier::HybridRayFusionRT;
    } else if (name == "full_vulkan_rt") {
        tier = RenderPresentationTier::FullVulkanRT;
    } else {
        return Result::fail("unknown render presentation tier");
    }
    forEachViewportBackend([&](Backend::IBackend& backend) {
        if (auto* vulkan = dynamic_cast<Backend::VulkanBackendAdapter*>(&backend)) {
            vulkan->setPresentationTier(tier);
        }
    });
    return getPresentationStatus(output);
}

Result setSkinnedAsPolicy(std::optional<double> minScreenPx,
                          std::optional<int64_t> maxDeferFrames,
                          nlohmann::json& output) {
    if (!minScreenPx && !maxDeferFrames) {
        return Result::fail("give min_screen_px and/or max_defer_frames");
    }
    Backend::SkinnedAsPolicy policy = Backend::skinnedAsPolicy();
    if (minScreenPx) {
        if (!std::isfinite(*minScreenPx) || *minScreenPx < 0.0 || *minScreenPx > 4096.0) {
            return Result::fail("min_screen_px must be in [0, 4096]");
        }
        policy.minScreenPx = static_cast<float>(*minScreenPx);
    }
    if (maxDeferFrames) {
        if (*maxDeferFrames < 0 ||
            *maxDeferFrames > int64_t(Backend::SkinnedAsPolicy::kMaxDeferFramesLimit)) {
            return Result::fail("max_defer_frames must be in [0, " +
                std::to_string(Backend::SkinnedAsPolicy::kMaxDeferFramesLimit) + "]");
        }
        policy.maxDeferFrames = static_cast<uint32_t>(*maxDeferFrames);
    }
    // Read by the scheduler on its next budgeted plan; no backend state to poke.
    Backend::setSkinnedAsPolicy(policy);
    return getPresentationStatus(output);
}

} // namespace rtapi
