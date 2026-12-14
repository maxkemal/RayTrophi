#pragma once

// ===========================================================================
// ImpactPaintPool: Fixed-VRAM LRU recycling pool for SurfaceImpactPaint
// (docs/dev/MESHLET_STREAMING_ROADMAP.md, Faz 4A).
//
// Prevents hard failure at kMaxSurfaces by tracking slot recency and
// recycling the least-recently-used unpinned impact surface when full.
// ===========================================================================

#include <cstddef>
#include <cstdint>
#include <string>

namespace Paint {

struct ImpactPaintPoolStats {
    uint32_t capacity          = 40u;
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

    void configure(uint32_t capacity, bool lruRecycle);
    void clear();

    void registerSlot(const std::string& object,
                      int materialId,
                      int resolution,
                      bool hasRoughnessOrNormal,
                      bool pinned = false);
    void touchSlot(const std::string& object, int materialId);
    void removeSlot(const std::string& object, int materialId);

    // If at capacity and LRU recycling is enabled, selects the least-recently-used
    // unpinned slot and outputs its (object, materialId). Returns false if no
    // victim is available (all slots pinned or recycling disabled).
    bool pickEvictionVictim(std::string& outObject, int& outMaterialId);
    void noteRecycled();

    uint32_t capacity() const;
    ImpactPaintPoolStats stats() const;

private:
    ImpactPaintPool() = default;
    struct Entry {
        std::string object;
        int         materialId = 0;
        uint64_t    estimatedBytes = 0;
        uint64_t    lastTouchSeq = 0;
        bool        pinned = false;
    };
    uint64_t nextSeq_ = 1u;
    uint32_t capacity_ = 40u;
    uint64_t recycledCount_ = 0u;
    uint64_t totalHits_ = 0u;
    bool     lruRecycle_ = true;
    struct Impl;
    // Small flat vector kept inside .cpp via private helper methods.
};

} // namespace Paint
