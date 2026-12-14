#include "Paint/ImpactPaintPool.h"

#include <algorithm>
#include <mutex>
#include <vector>

namespace Paint {

namespace {

struct PoolEntry {
    std::string object;
    int         materialId = 0;
    uint64_t    estimatedBytes = 0;
    uint64_t    lastTouchSeq = 0;
    bool        pinned = false;
};

std::mutex& poolMutex() {
    static std::mutex m;
    return m;
}

std::vector<PoolEntry>& poolEntries() {
    static std::vector<PoolEntry> entries;
    return entries;
}

uint64_t estimateSurfaceBytes(int resolution, bool hasRoughnessOrNormal) {
    const uint64_t px = static_cast<uint64_t>((std::max)(64, resolution));
    // Base color RGBA8 + compute wet state buffer; optional roughness + normal/height.
    const uint64_t channels = hasRoughnessOrNormal ? 4ull : 2ull;
    return px * px * 4ull * channels;
}

} // namespace

ImpactPaintPool& ImpactPaintPool::instance() {
    static ImpactPaintPool inst;
    return inst;
}

void ImpactPaintPool::configure(uint32_t capacity, bool lruRecycle) {
    std::lock_guard<std::mutex> lock(poolMutex());
    capacity_ = (std::max)(8u, (std::min)(128u, capacity));
    lruRecycle_ = lruRecycle;
}

void ImpactPaintPool::clear() {
    std::lock_guard<std::mutex> lock(poolMutex());
    poolEntries().clear();
    nextSeq_ = 1u;
    recycledCount_ = 0u;
    totalHits_ = 0u;
}

void ImpactPaintPool::registerSlot(const std::string& object,
                                   int materialId,
                                   int resolution,
                                   bool hasRoughnessOrNormal,
                                   bool pinned) {
    std::lock_guard<std::mutex> lock(poolMutex());
    auto& entries = poolEntries();
    for (auto& e : entries) {
        if (e.object == object && e.materialId == materialId) {
            e.lastTouchSeq = nextSeq_++;
            e.estimatedBytes = estimateSurfaceBytes(resolution, hasRoughnessOrNormal);
            e.pinned = e.pinned || pinned;
            return;
        }
    }
    PoolEntry entry;
    entry.object = object;
    entry.materialId = materialId;
    entry.estimatedBytes = estimateSurfaceBytes(resolution, hasRoughnessOrNormal);
    entry.lastTouchSeq = nextSeq_++;
    entry.pinned = pinned;
    entries.push_back(std::move(entry));
}

void ImpactPaintPool::touchSlot(const std::string& object, int materialId) {
    std::lock_guard<std::mutex> lock(poolMutex());
    ++totalHits_;
    for (auto& e : poolEntries()) {
        if (e.object == object && e.materialId == materialId) {
            e.lastTouchSeq = nextSeq_++;
            return;
        }
    }
}

void ImpactPaintPool::removeSlot(const std::string& object, int materialId) {
    std::lock_guard<std::mutex> lock(poolMutex());
    auto& entries = poolEntries();
    entries.erase(
        std::remove_if(entries.begin(), entries.end(), [&](const PoolEntry& e) {
            return e.object == object && e.materialId == materialId;
        }),
        entries.end());
}

bool ImpactPaintPool::pickEvictionVictim(std::string& outObject, int& outMaterialId) {
    std::lock_guard<std::mutex> lock(poolMutex());
    if (!lruRecycle_) return false;
    auto& entries = poolEntries();
    const PoolEntry* victim = nullptr;
    for (const auto& e : entries) {
        if (e.pinned) continue;
        if (!victim || e.lastTouchSeq < victim->lastTouchSeq) {
            victim = &e;
        }
    }
    if (!victim) return false;
    outObject = victim->object;
    outMaterialId = victim->materialId;
    return true;
}

void ImpactPaintPool::noteRecycled() {
    std::lock_guard<std::mutex> lock(poolMutex());
    ++recycledCount_;
}

uint32_t ImpactPaintPool::capacity() const {
    std::lock_guard<std::mutex> lock(poolMutex());
    return capacity_;
}

ImpactPaintPoolStats ImpactPaintPool::stats() const {
    std::lock_guard<std::mutex> lock(poolMutex());
    ImpactPaintPoolStats s;
    s.capacity = capacity_;
    s.lru_recycle = lruRecycle_;
    s.recycled_count = recycledCount_;
    s.total_hits = totalHits_;
    uint64_t totalBytes = 0u;
    for (const auto& e : poolEntries()) {
        ++s.active_slots;
        if (e.pinned) ++s.pinned_slots;
        totalBytes += e.estimatedBytes;
    }
    s.estimated_vram_mb = static_cast<float>(totalBytes) / (1024.0f * 1024.0f);
    return s;
}

} // namespace Paint
