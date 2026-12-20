#include "Paint/ImpactPaintPool.h"

#include <algorithm>
#include <mutex>

namespace Paint {

namespace {

std::mutex& poolMutex() {
    static std::mutex m;
    return m;
}

} // namespace

ImpactPaintPool& ImpactPaintPool::instance() {
    static ImpactPaintPool inst;
    return inst;
}

void ImpactPaintPool::configure(uint32_t capacity, bool lruRecycle, uint32_t budgetMb) {
    std::lock_guard<std::mutex> lock(poolMutex());
    capacity_ = (std::max)(8u, (std::min)(128u, capacity));
    lruRecycle_ = lruRecycle;
    if (budgetMb) {
        residency_.budget_mb = std::clamp(budgetMb, 32u, 2048u);
    }
}

void ImpactPaintPool::clear() {
    std::lock_guard<std::mutex> lock(poolMutex());
    const auto budget = residency_.budget_mb;
    residency_ = {};
    residency_.budget_mb = budget;
    recycledCount_ = 0u;
    totalHits_ = 0u;
}

void ImpactPaintPool::setRegistered(uint32_t count) {
    std::lock_guard<std::mutex> lock(poolMutex());
    residency_.registered_slots = count;
}

void ImpactPaintPool::noteHit() {
    std::lock_guard<std::mutex> lock(poolMutex());
    ++totalHits_;
}

void ImpactPaintPool::noteRecycled() {
    std::lock_guard<std::mutex> lock(poolMutex());
    ++recycledCount_;
}

uint32_t ImpactPaintPool::capacity() const {
    std::lock_guard<std::mutex> lock(poolMutex());
    return capacity_;
}

void ImpactPaintPool::reportResidency(uint32_t active, uint32_t frozen, uint32_t pending,
                                      uint64_t bytes, uint64_t restored, uint64_t deferred) {
    std::lock_guard<std::mutex> lock(poolMutex());
    residency_.active_slots = active;
    residency_.frozen_slots = frozen;
    residency_.pending_hits = pending;
    residency_.estimated_vram_mb = static_cast<float>(bytes) / (1024.f * 1024.f);
    residency_.restored_count = restored;
    residency_.deferred_count = deferred;
}

ImpactPaintPoolStats ImpactPaintPool::stats() const {
    std::lock_guard<std::mutex> lock(poolMutex());
    ImpactPaintPoolStats s = residency_;
    s.capacity = capacity_;
    s.lru_recycle = lruRecycle_;
    s.recycled_count = recycledCount_;
    s.total_hits = totalHits_;
    return s;
}

} // namespace Paint
