#pragma once

// ===========================================================================
// LowPowerGpuPolicy: Lightweight compatibility gate for legacy/low-power
// integrated GPUs (e.g. 3-CU iGPUs with maxPushConstantsSize <= 128 where
// volumetric clouds + aerial froxel + weather rebuilds trigger TDR /
// VK_ERROR_DEVICE_LOST) plus small-scene Hi-Z auto-skip threshold.
//
// Platform-independent (Windows PC + Android); zero overhead on discrete GPUs.
// ===========================================================================

#include "Core/RuntimeFrameStep.h"

#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace Backend {

enum class LowPowerCompatMode : uint32_t {
    Auto  = 0u,
    Off   = 1u,
    Force = 2u
};

struct LowPowerCompatStatus {
    std::string mode                  = "auto";
    bool        low_power_gpu         = false;
    uint32_t    max_push_constants    = 0u;
    bool        compat_active         = false;
    uint32_t    hiz_min_instances     = 2048u;
    bool        hiz_skipped_last_frame = false;
};

class LowPowerGpuPolicy final {
public:
    static LowPowerGpuPolicy& instance() {
        static LowPowerGpuPolicy inst;
        return inst;
    }

    void noteDeviceLimits(uint32_t maxPushConstantsBytes) {
        maxPushConstants_.store(maxPushConstantsBytes, std::memory_order_relaxed);
    }

    void setMode(LowPowerCompatMode mode) {
        mode_.store(static_cast<uint32_t>(mode), std::memory_order_relaxed);
    }

    LowPowerCompatMode mode() const {
        return static_cast<LowPowerCompatMode>(mode_.load(std::memory_order_relaxed));
    }

    void setHiZMinInstances(uint32_t minInstances) {
        hizMinInstances_.store(minInstances, std::memory_order_relaxed);
    }

    uint32_t hizMinInstances() const {
        return hizMinInstances_.load(std::memory_order_relaxed);
    }

    void noteHiZSkipped(bool skipped) {
        hizSkippedLastFrame_.store(skipped, std::memory_order_relaxed);
    }

    // Returns true when heavy volumetric/weather passes (cloud_raster,
    // aerial_froxel, lens_water, Hi-Z) should be bypassed to prevent
    // TDR / VK_ERROR_DEVICE_LOST on legacy low-power integrated GPUs.
    bool isCompatActive() const {
        const auto m = mode();
        if (m == LowPowerCompatMode::Off) return false;
        if (m == LowPowerCompatMode::Force) return true;
        if (envForced()) return true;
        if (!AppRuntime::isLowPowerGpuDetected()) return false;
        const uint32_t pushBytes = maxPushConstants_.load(std::memory_order_relaxed);
        // Legacy iGPUs (e.g. AMD Radeon R5 GCN2/3) report maxPushConstantsSize == 128.
        return pushBytes > 0u && pushBytes <= 128u;
    }

    // Auto-skips the 10-mip Hi-Z pyramid on small/indoor scenes where
    // occlusion culling cannot amortize its compute + barrier overhead.
    bool shouldBuildHiZ(size_t rasterInstanceCount, uint32_t megaBufferMeshlets) const {
        if (isCompatActive()) return false;
        if (megaBufferMeshlets > 0u) return true;
        const uint32_t minInst = hizMinInstances_.load(std::memory_order_relaxed);
        return rasterInstanceCount >= static_cast<size_t>(minInst);
    }

    LowPowerCompatStatus status() const {
        LowPowerCompatStatus s;
        s.mode                   = modeName(mode());
        s.low_power_gpu          = AppRuntime::isLowPowerGpuDetected();
        s.max_push_constants     = maxPushConstants_.load(std::memory_order_relaxed);
        s.compat_active          = isCompatActive();
        s.hiz_min_instances      = hizMinInstances_.load(std::memory_order_relaxed);
        s.hiz_skipped_last_frame = hizSkippedLastFrame_.load(std::memory_order_relaxed);
        return s;
    }

    static LowPowerCompatMode parseMode(const std::string& name, bool* ok = nullptr) {
        std::string lower = name;
        for (char& c : lower) {
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (ok) *ok = true;
        if (lower == "auto") return LowPowerCompatMode::Auto;
        if (lower == "off" || lower == "false" || lower == "0") return LowPowerCompatMode::Off;
        if (lower == "force" || lower == "on" || lower == "true" || lower == "1") {
            return LowPowerCompatMode::Force;
        }
        if (ok) *ok = false;
        return LowPowerCompatMode::Auto;
    }

    static std::string modeName(LowPowerCompatMode m) {
        switch (m) {
        case LowPowerCompatMode::Off:   return "off";
        case LowPowerCompatMode::Force: return "force";
        case LowPowerCompatMode::Auto:
        default:                        return "auto";
        }
    }

private:
    static bool envForced() {
        static const bool s_forced = []() {
            const char* v = std::getenv("RAYTROPHI_LOW_POWER_COMPAT");
            return v && v[0] == '1';
        }();
        return s_forced;
    }

    std::atomic<uint32_t> mode_{static_cast<uint32_t>(LowPowerCompatMode::Auto)};
    std::atomic<uint32_t> maxPushConstants_{0u};
    std::atomic<uint32_t> hizMinInstances_{2048u};
    std::atomic<bool>     hizSkippedLastFrame_{false};
};

} // namespace Backend
