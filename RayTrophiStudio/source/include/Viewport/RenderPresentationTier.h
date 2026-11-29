#pragma once

#include <string_view>

namespace Backend {

enum class RenderPresentationTier {
    Automatic,
    FastRaster,
    HybridRayFusionRT,
    FullVulkanRT,
};

struct RenderPresentationDecision {
    RenderPresentationTier active;
    const char* fallbackReason;
};

inline std::string_view presentationTierName(RenderPresentationTier tier) {
    switch (tier) {
    case RenderPresentationTier::Automatic: return "automatic";
    case RenderPresentationTier::FastRaster: return "fast_raster";
    case RenderPresentationTier::HybridRayFusionRT: return "hybrid_rayfusion_rt";
    case RenderPresentationTier::FullVulkanRT: return "full_vulkan_rt";
    }
    return "automatic";
}

inline RenderPresentationDecision resolvePresentationTier(RenderPresentationTier requested,
                                                          bool hardwareRt, bool rayQuery) {
    if (requested == RenderPresentationTier::Automatic ||
        requested == RenderPresentationTier::FastRaster) {
        return {requested, ""};
    }
    if (!hardwareRt || !rayQuery) {
        return {RenderPresentationTier::FastRaster,
                "hybrid presentation requires hardware RT and ray query"};
    }
    if (requested == RenderPresentationTier::FullVulkanRT) {
        return {RenderPresentationTier::HybridRayFusionRT,
                "full RT does not own the interactive presentation target"};
    }
    return {RenderPresentationTier::HybridRayFusionRT, ""};
}

} // namespace Backend
