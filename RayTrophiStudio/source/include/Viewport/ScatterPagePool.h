#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace Streaming::Pages {

struct Manifest;

struct BudgetCaps {
    uint64_t ramBytes;
    uint64_t vramBytes;
    bool enabled;
};

// Remaining headroom after ResidencyManager's estimated cell footprint.
// Call on the render thread to enable the compact per-cell priority cache.
BudgetCaps budgetCaps();
// Register once per arena, release after all readers have retired.
void accountArena(uint64_t ram, uint64_t vram, bool acquire);
uint32_t cellPriority(float x, float z);

struct Stats {
    uint64_t generation = 0;
    uint64_t ramBytes = 0;
    uint64_t peakRamBytes = 0;
    uint64_t requests = 0;
    uint64_t hits = 0;
    uint64_t reads = 0;
    uint64_t uploads = 0;
    uint64_t reloads = 0;
    uint64_t evictions = 0;
    uint64_t failures = 0;
    uint64_t overflows = 0;
    uint64_t pendingEvictions = 0;
    uint64_t uploadedBytes = 0;
    uint64_t readBytes = 0;
    uint64_t readLatencyUs = 0;
    uint32_t capacity = 0;
    uint32_t usedSlots = 0;
    uint32_t rootSlots = 0;
    uint32_t residentGroups = 0;
    uint32_t pendingGroups = 0;
};

// Render-thread owner. Only disk IO runs on the worker. The caller resets
// after draining or replacing the previous GPU backing store. Register all
// prototypes before requesting fine pages. Slots are 64 or 128 KiB each.
class Pool final {
public:
    using Upload = std::function<bool(uint32_t, const std::vector<uint32_t>&)>;

    Pool();
    ~Pool();
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    void reset(uint32_t pageBytes, uint32_t capacity, uint64_t ramBytes);
    bool add(std::shared_ptr<const Manifest> asset);

    // Call retire only on fence completion. Use distinct frame slots [0,31]
    // for independent readers. Higher priorities win, roots always come first.
    void retire(uint32_t frameSlot);
    void request(uint64_t key, uint32_t group, uint32_t priority);

    // Quotas are in whole groups. Upload returns true when the complete run
    // is ready for publication. False leaves the group unavailable.
    void pump(uint32_t maxReads, uint32_t maxUploads, const Upload& upload);

    // Registers a reader until retire(). Querying the table is independent
    // of submitting feedback and does not refresh LRU demand.
    uint32_t lookup(uint64_t key, uint32_t group, uint32_t frameSlot);
    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace Streaming::Pages
