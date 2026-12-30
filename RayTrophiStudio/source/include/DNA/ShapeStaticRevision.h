#pragma once
#include <atomic>
#include <cstdint>
namespace DNA {
// Weight animations never increment this. Replacing/removing immutable
// runtime shape bases invalidates their cached GPU static records.
inline std::atomic<uint64_t> shapeStaticRevision{1};
inline void markShapeStaticChanged() noexcept {
    shapeStaticRevision.fetch_add(1,std::memory_order_release);
}
inline uint64_t readShapeStaticRevision() noexcept {
    return shapeStaticRevision.load(std::memory_order_acquire);
}
}
