#pragma once

// Thread-safe configuration and counters. The simulation thread owns the
// actual pages and chooses victims in ImpactResidencySchedule.h.

#include <cstddef>
#include <cstdint>
#include <string>

namespace Paint {

struct ImpactPaintPoolStats {
#ifdef __ANDROID__
    uint32_t capacity = 24;
    uint32_t budget_mb = 64;
#else
    uint32_t capacity = 128;
    uint32_t budget_mb = 384;
#endif
    uint32_t registered_slots = 0;
    uint32_t frozen_slots = 0;
    uint32_t pending_hits = 0;
    uint64_t restored_count = 0;
    uint64_t deferred_count = 0;
    uint32_t active_slots      = 0u;
    uint32_t pinned_slots      = 0u;
    uint64_t recycled_count    = 0u;
    uint64_t total_hits        = 0u;
    float    estimated_vram_mb = 0.0f;
    bool     lru_recycle       = true;
};

class ImpactPaintPool final {
public:
    static ImpactPaintPool& instance();

    void configure(uint32_t capacity, bool lruRecycle, uint32_t budgetMb = 0);
    void reportResidency(uint32_t active, uint32_t frozen, uint32_t pending,
                         uint64_t bytes, uint64_t restored, uint64_t deferred);
    void clear();

    void setRegistered(uint32_t count);
    void noteHit();
    void noteRecycled();

    uint32_t capacity() const;
    ImpactPaintPoolStats stats() const;

private:
    ImpactPaintPool() = default;
    ImpactPaintPoolStats residency_;
    uint32_t capacity_ = ImpactPaintPoolStats{}.capacity;
    uint64_t recycledCount_ = 0u;
    uint64_t totalHits_ = 0u;
    bool     lruRecycle_ = true;
};

} // namespace Paint
