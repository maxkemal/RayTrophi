#include "Core/ResidencyManager.h"
#include "Scene/SpatialChunkIndex.h"
#include "Viewport/ScatterPagePool.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace Streaming {

namespace Pages {
namespace {

// updateCamera and GPU feedback run on the same render thread. Cache only
// compact cell keys, never duplicate mesh streams. Configuration or scene
// changes on another thread invalidate hints before the next lookup.
struct CellHints {
    uint64_t serial = 0;
    float inverseSize = 0;
    bool active = false;
    std::unordered_map<uint64_t, size_t> index;
    std::vector<uint32_t> scores;

    void prepare(uint64_t revision, const SpatialChunkIndex& grid) {
        if (serial == revision) {
            return;
        }
        inverseSize = 1.f / grid.cellSize();
        index.clear();
        index.reserve(grid.cellCount());
        scores.resize(grid.cellCount());
        for (size_t i = 0; i < grid.cellCount(); ++i) {
            index.emplace(packCellKey(grid.cells()[i].key), i);
        }
        serial = revision;
    }

    void set(size_t i, ResidencyTier tier, float weight) {
        if (tier == ResidencyTier::Unloaded) {
            scores[i] = 0;
            return;
        }
        const float bounded = (std::min)(1.5f, (std::max)(0.f, weight));
        const uint32_t base = tier == ResidencyTier::Fine ? 32768u : 1u;
        scores[i] = base + static_cast<uint32_t>(bounded * 21844.f);
    }
};

thread_local CellHints hints;
std::atomic<uint64_t> revision{1};
std::atomic<uint64_t> estimatedCells{0};
std::atomic<uint64_t> reservedRam{0}, reservedVram{0};

void invalidateHints() {
    estimatedCells.store(0, std::memory_order_release);
    revision.fetch_add(1, std::memory_order_release);
}

} // namespace

void accountArena(uint64_t ram, uint64_t vram, bool acquire) {
    if (acquire) {
        reservedRam.fetch_add(ram,std::memory_order_relaxed);
        reservedVram.fetch_add(vram,std::memory_order_relaxed);
    } else {
        reservedRam.fetch_sub(ram,std::memory_order_relaxed);
        reservedVram.fetch_sub(vram,std::memory_order_relaxed);
    }
}

BudgetCaps budgetCaps() {
    hints.active = true;
    const auto cfg = ResidencyManager::instance().config();
    const auto cells = estimatedCells.load(std::memory_order_acquire);
    const auto available = [cells](uint32_t mb) -> uint64_t {
        const uint64_t bytes = uint64_t(mb) << 20;
        return cells < bytes ? bytes - cells : 0;
    };
    const auto left = [](uint64_t cap, uint64_t used) { return used < cap ? cap-used : uint64_t(0); };
    return {left(available(cfg.ram_budget_mb),reservedRam.load()),
            left(available(cfg.vram_budget_mb),reservedVram.load()),cfg.enabled};
}

uint32_t cellPriority(float x, float z) {
    if (!hints.active || hints.serial != revision.load(std::memory_order_acquire)) {
        return 0;
    }
    const float cx = std::floor(x * hints.inverseSize);
    const float cz = std::floor(z * hints.inverseSize);
    constexpr float bound = 2147483648.f;
    if (!(cx >= -bound && cx < bound && cz >= -bound && cz < bound)) {
        return 0;
    }
    const auto key = packCellKey({static_cast<int32_t>(cx), static_cast<int32_t>(cz)});
    const auto found = hints.index.find(key);
    return found == hints.index.end() ? 0u : hints.scores[found->second];
}

} // namespace Pages

struct ResidencyManager::Impl {
    mutable std::mutex mutex;
    ResidencyConfig config;
    SpatialChunkIndex index;
    std::uint64_t indexGeneration = 0;
    std::uint64_t lastFrame = 0;
    std::uint64_t lruEvictionsTotal = 0;

    struct CellState {
        ResidencyTier tier = ResidencyTier::Unloaded;
        std::uint64_t lastTouchedFrame = 0;
        float lastPriority = 0.0f;
    };
    std::vector<CellState> states;
};

ResidencyManager& ResidencyManager::instance() {
    static ResidencyManager mgr;
    return mgr;
}

ResidencyManager::ResidencyManager() : impl_(std::make_unique<Impl>()) {}
ResidencyManager::~ResidencyManager() = default;

void ResidencyManager::configure(const ResidencyConfig& cfg) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    ResidencyConfig c = cfg;
    c.cell_size_m = (std::max)(8.0f, (std::min)(1024.0f, c.cell_size_m));
    c.fine_radius_m = (std::max)(10.0f, (std::min)(5000.0f, c.fine_radius_m));
    c.coarse_radius_m = (std::max)(c.fine_radius_m, (std::min)(10000.0f, c.coarse_radius_m));
    c.evict_radius_m = (std::max)(c.coarse_radius_m, (std::min)(20000.0f, c.evict_radius_m));
    c.forward_bias_m = (std::max)(0.0f, (std::min)(500.0f, c.forward_bias_m));
    c.vram_budget_mb = (std::max)(64u, (std::min)(65536u, c.vram_budget_mb));
    c.ram_budget_mb = (std::max)(128u, (std::min)(131072u, c.ram_budget_mb));
    const bool cellSizeChanged = std::abs(c.cell_size_m - impl_->config.cell_size_m) > 1e-3f;
    if (c.enabled != impl_->config.enabled || cellSizeChanged) {
        Pages::invalidateHints();
    }
    impl_->config = c;
    if (cellSizeChanged) {
        // Force index rebuild on next update.
        impl_->indexGeneration = 0;
    }
}

ResidencyConfig ResidencyManager::config() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->config;
}

std::uint64_t ResidencyManager::indexedGeneration() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->indexGeneration;
}

void ResidencyManager::clear() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Pages::invalidateHints();
    impl_->index.clear();
    impl_->states.clear();
    impl_->indexGeneration = 0;
}

void ResidencyManager::rebuildIndex(const SceneData& scene, std::uint64_t geometryGeneration) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Pages::invalidateHints();
    impl_->index.rebuild(scene, impl_->config.cell_size_m);
    impl_->states.assign(impl_->index.cellCount(), Impl::CellState{});
    impl_->indexGeneration = geometryGeneration ? geometryGeneration : 1ull;
}

void ResidencyManager::updateCamera(float camX, float camY, float camZ,
                                    float fwdX, float fwdY, float fwdZ,
                                    std::uint64_t frameIndex) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->lastFrame = frameIndex;
    const auto& cells = impl_->index.cells();
    if (cells.empty()) return;
    if (impl_->states.size() != cells.size()) {
        impl_->states.assign(cells.size(), Impl::CellState{});
    }

    const ResidencyConfig& cfg = impl_->config;
    if (!cfg.enabled) {
        for (auto& st : impl_->states) {
            st.tier = ResidencyTier::Fine;
            st.lastTouchedFrame = frameIndex;
        }
        return;
    }

    const float fwdLen = std::sqrt(fwdX * fwdX + fwdY * fwdY + fwdZ * fwdZ);
    const float fx = fwdLen > 1e-5f ? (fwdX / fwdLen) : 0.0f;
    const float fz = fwdLen > 1e-5f ? (fwdZ / fwdLen) : 1.0f;

    auto* hints = Pages::hints.active && impl_->indexGeneration ? &Pages::hints : nullptr;
    if (hints) {
        hints->prepare(Pages::revision.load(std::memory_order_acquire), impl_->index);
    }

    // 1. Evaluate desired residency per cell:
    //    - Coarse: 360-degree distance ring (never misses 180-deg turns or shadows)
    //    - Fine: distance biased along camera forward vector
    //    - Pressure-driven policy: NEVER evict or demote already-resident cells
    //      just because the camera moved away if RAM/VRAM budget has headroom.
    //      Keep them warm in cache to avoid redundant disk I/O and PCIe uploads.
    std::uint64_t residentBytes = 0;
    std::vector<float> cellDist(cells.size(), 0.0f);
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const CellRecord& c = cells[i];
        auto& st = impl_->states[i];

        const float dx = c.center[0] - camX;
        const float dy = c.center[1] - camY;
        const float dz = c.center[2] - camZ;
        const float dist = (std::max)(0.0f, std::sqrt(dx * dx + dy * dy + dz * dz) - c.radius);
        cellDist[i] = dist;

        // Forward-biased center for fine detail streaming.
        const float fineCx = camX + fx * cfg.forward_bias_m;
        const float fineCz = camZ + fz * cfg.forward_bias_m;
        const float fdx = c.center[0] - fineCx;
        const float fdz = c.center[2] - fineCz;
        const float fineDist =
            (std::max)(0.0f, std::sqrt(fdx * fdx + dy * dy + fdz * fdz) - c.radius);

        const float dotFwd = (dx * fx + dz * fz) / (dist + c.radius + 1.0f);
        st.lastPriority = (1.0f / (fineDist + 1.0f)) * (dotFwd > 0.0f ? (1.0f + 0.5f * dotFwd) : 0.5f);

        if (fineDist <= cfg.fine_radius_m) {
            st.tier = ResidencyTier::Fine;
            st.lastTouchedFrame = frameIndex;
        } else if (dist <= cfg.coarse_radius_m) {
            if (st.tier == ResidencyTier::Unloaded) {
                st.tier = ResidencyTier::Coarse;
            }
            st.lastTouchedFrame = frameIndex;
        }

        if (hints) {
            hints->set(i, st.tier, st.lastPriority);
        }
        if (st.tier == ResidencyTier::Fine) {
            residentBytes += c.estimatedFineBytes;
        } else if (st.tier == ResidencyTier::Coarse) {
            residentBytes += c.estimatedCoarseBytes;
        }
    }

    // 2. Pressure-driven VRAM/RAM budget enforcement with hysteresis (100% -> 80%):
    //    Only demote/evict when resident usage exceeds the high watermark,
    //    trimming down to the 80% low watermark. Out-of-ring cells are reclaimed
    //    first, then oldest LRU / lowest priority.
    const auto remaining = [](uint32_t mb, uint64_t reserved) {
        const uint64_t bytes = uint64_t(mb)<<20;
        return reserved < bytes ? bytes-reserved : uint64_t(0);
    };
    uint64_t highWatermark = remaining(cfg.vram_budget_mb,Pages::reservedVram.load());
    if (const auto staging = Pages::reservedRam.load())
        highWatermark = (std::min)(highWatermark,remaining(cfg.ram_budget_mb,staging));
    const std::uint64_t lowWatermark = (highWatermark * 4ull) / 5ull;
    if (residentBytes > highWatermark) {
        std::vector<std::size_t> order(cells.size());
        for (std::size_t i = 0; i < cells.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            const int ringA = cellDist[a] > cfg.evict_radius_m ? 0
                : (cellDist[a] > cfg.coarse_radius_m ? 1 : 2);
            const int ringB = cellDist[b] > cfg.evict_radius_m ? 0
                : (cellDist[b] > cfg.coarse_radius_m ? 1 : 2);
            if (ringA != ringB) return ringA < ringB;
            const auto& sa = impl_->states[a];
            const auto& sb = impl_->states[b];
            if (sa.lastTouchedFrame != sb.lastTouchedFrame)
                return sa.lastTouchedFrame < sb.lastTouchedFrame;
            return sa.lastPriority < sb.lastPriority;
        });

        for (std::size_t idx : order) {
            if (residentBytes <= lowWatermark) break;
            auto& st = impl_->states[idx];
            if (st.tier == ResidencyTier::Fine) {
                const std::uint64_t saved = cells[idx].estimatedFineBytes > cells[idx].estimatedCoarseBytes
                    ? (cells[idx].estimatedFineBytes - cells[idx].estimatedCoarseBytes)
                    : 0ull;
                st.tier = ResidencyTier::Coarse;
                if (hints) {
                    hints->set(idx, st.tier, st.lastPriority);
                }
                residentBytes = residentBytes > saved ? (residentBytes - saved) : 0ull;
                ++impl_->lruEvictionsTotal;
            }
        }
        for (std::size_t idx : order) {
            if (residentBytes <= lowWatermark) break;
            auto& st = impl_->states[idx];
            if (st.tier == ResidencyTier::Coarse) {
                const std::uint64_t saved = cells[idx].estimatedCoarseBytes;
                st.tier = ResidencyTier::Unloaded;
                if (hints) {
                    hints->set(idx, st.tier, st.lastPriority);
                }
                residentBytes = residentBytes > saved ? (residentBytes - saved) : 0ull;
                ++impl_->lruEvictionsTotal;
            }
        }
    }
    Pages::estimatedCells.store(residentBytes, std::memory_order_release);
}

ResidencyStatus ResidencyManager::status() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    ResidencyStatus out;
    out.enabled = impl_->config.enabled;
    out.index_generation = impl_->indexGeneration;
    out.last_update_frame = impl_->lastFrame;
    out.lru_evictions_total = impl_->lruEvictionsTotal;
    out.config = impl_->config;

    const auto& cells = impl_->index.cells();
    out.total_cells = static_cast<std::uint32_t>(cells.size());
    std::uint64_t vramBytes = 0;
    std::uint64_t ramBytes = 0;
    for (std::size_t i = 0; i < cells.size(); ++i) {
        const CellRecord& c = cells[i];
        out.total_mesh_objects += c.meshObjectCount;
        out.total_scatter_instances += c.scatterInstanceCount;
        const ResidencyTier t = (i < impl_->states.size())
            ? impl_->states[i].tier
            : ResidencyTier::Unloaded;
        if (t == ResidencyTier::Fine) {
            ++out.fine_cells;
            vramBytes += c.estimatedFineBytes;
            ramBytes += c.estimatedFineBytes;
        } else if (t == ResidencyTier::Coarse) {
            ++out.coarse_cells;
            vramBytes += c.estimatedCoarseBytes;
            ramBytes += c.estimatedCoarseBytes;
        } else {
            ++out.unloaded_cells;
        }
    }
    constexpr float kInvMb = 1.0f / (1024.0f * 1024.0f);
    out.estimated_vram_mb = static_cast<float>(vramBytes) * kInvMb;
    out.estimated_ram_mb = static_cast<float>(ramBytes) * kInvMb;
    return out;
}

} // namespace Streaming

#include "../Viewport/ScatterPagePool.inl"
