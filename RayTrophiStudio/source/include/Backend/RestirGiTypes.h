#pragma once

#include <cstdint>
#include <string>

namespace VulkanRT {

// Project preference for ReSTIR GI (realtime full-RT diffuse indirect reuse).
// Off by default so existing scenes and final renders remain bit-for-bit unchanged.
struct RestirGiSettings {
    bool enabled = false;
    int temporal_m_max = 20;
    int spatial_samples = 3;
    bool visibility_ray = true;
};

struct RestirGiStats {
    bool available = false;
    bool active = false;
    bool gpu_timing_available = false;
    uint64_t dispatches = 0;
    uint64_t resets = 0;
    uint64_t epoch = 0;
    int sample = 0;
    double temporal_ms = 0.0;
    double spatial_ms = 0.0;
    double total_ms = 0.0;
    double accept_rate = 0.0;
    uint64_t rejected_samples = 0;
    uint64_t vram_bytes = 0;
    std::string reason = "disabled";
};

} // namespace VulkanRT
