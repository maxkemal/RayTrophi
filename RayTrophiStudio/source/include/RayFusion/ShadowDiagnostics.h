#pragma once

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace Backend { class IBackend; }

namespace RayFusion {
// A per-backend last-frame snapshot for the two scene_as bindings. No GPU
// readback and no additional virtual methods on the common backend interface.
struct ShadowDiagnostics {
    uint32_t windInstances = 0;
    uint32_t reducedInstances = 0;
    uint64_t privateBytes = 0;
    uint64_t trianglesSaved = 0;
    uint64_t groupWidth = 0;
    uint64_t extraInstances = 0;
    uint64_t groupedInstances = 0;
    uint64_t groupBoxPairs = 0;
    uint64_t groupBoxOverlaps = 0;
    uint64_t blasBytes = 0;
    uint64_t blasBuilds = 0;
    uint64_t blasFailures = 0;
    uint64_t groupPublications = 0;
    uint64_t groupPending = 0;
    uint64_t transferMode = 0;
    uint64_t planReservedBytes = 0;
    // Per-frame selection accounting. sourceInstances is the full scene count;
    // selectedInstances is the active TLAS count (shared when no private TLAS
    // exists). Excluded is source + extra - selected. fallbackInstances
    // is the subset retained without the shadow-volume test.
    uint64_t sourceInstances = 0;
    uint64_t selectedInstances = 0;
    uint64_t excludedInstances = 0;
    uint64_t fallbackInstances = 0;
    float receiverRadius = 0;
    uint64_t shadowReceiverRegions = 0;
    uint64_t shadowReceiverSamples = 0;
    uint64_t shadowOverflowSamples = 0;
    uint64_t tlasPatchedInstances = 0;
    uint64_t tlasReusedInstances = 0;
    uint64_t scatterBandTrianglesSkipped = 0;
    uint64_t scatterBandsSkipped = 0;
    uint64_t scatterLod1Instances = 0;
    uint64_t scatterLod2Instances = 0;
};

class ShadowSnapshots {
    std::mutex mutex_;
    std::unordered_map<const Backend::IBackend*, ShadowDiagnostics> entries_;
public:
    static ShadowSnapshots& instance() {
        static ShadowSnapshots snapshots;
        return snapshots;
    }

    void publish(const Backend::IBackend* owner, const ShadowDiagnostics& data) {
        std::lock_guard<std::mutex> guard(mutex_);
        entries_[owner] = data;
    }

    void clear(const Backend::IBackend* owner) {
        std::lock_guard<std::mutex> guard(mutex_);
        entries_.erase(owner);
    }

    ShadowDiagnostics read(const Backend::IBackend* owner) {
        std::lock_guard<std::mutex> guard(mutex_);
        const auto it = entries_.find(owner);
        return it == entries_.end() ? ShadowDiagnostics{} : it->second;
    }
};
} // namespace RayFusion
