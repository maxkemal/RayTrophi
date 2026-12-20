#pragma once
#include <cstdint>
#include <string>

namespace Streaming::Pages {
struct Config {
    bool enabled = false;
    uint32_t pageKiB = 64, vramMiB = 64, ramMiB = 32, reads = 4, uploads = 4;
};

struct Telemetry {
    uint64_t generation = 0, assets = 0, resident = 0, pinned = 0;
    uint64_t requests = 0, hits = 0, evictions = 0, pending = 0, failures = 0;
    uint64_t uploadedBytes = 0, ramBytes = 0, vramBytes = 0, fallbacks = 0;
    // Draw counters accumulate only the main camera pass since the last binding rebuild.
    uint64_t triangles = 0, original = 0, overflows = 0, culled = 0, missing = 0;
    uint64_t peakRamBytes = 0, reloads = 0, readBytes = 0, pendingEvictions = 0;
    uint64_t asBytes = 0, scratchBytes = 0, peakTrackedBytes = 0, ioLatencyUs = 0;
    uint64_t shadowRequests = 0, poolOverflows = 0, usedSlots = 0, capacitySlots = 0;
    // Visible selected nodes by root depth, excluding fallback.
    uint64_t level0 = 0, level1 = 0, level2Plus = 0;
    std::string reason;
};

void refreshSceneIndex();
Config config();
void applied(const Config& settings);
void publish(const Telemetry& telemetry);
} // namespace Streaming::Pages
