#pragma once

#include <atomic>
#include <cstdint>

namespace Backend::RayFusionScatter {
// Shared by raster writers and RT readers. The adapter lock joins parallel
// transform jobs before consumption. Other adapters can only force a cache miss.
inline std::atomic<uint64_t> placements{1};
inline std::atomic<uint64_t> windTables{1};

inline void invalidate() {
    placements.fetch_add(1, std::memory_order_relaxed);
}

template<class Instance>
inline void changed(const Instance& ri) {
    if (ri.scatterGroupId >= 0 && !ri.simPoolSlot) {
        invalidate();
    }
}
} // namespace Backend::RayFusionScatter
