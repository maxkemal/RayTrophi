#pragma once

// ===========================================================================
// ResidencyManager: two-tier dynamic scene streaming & RAM/VRAM LRU budget
// controller (docs/dev/MESHLET_STREAMING_ROADMAP.md, Faz 2A).
//
// Two-tier policy:
//   * Coarse residency (360-degree near ring, independent of frustum/occlusion):
//     guarantees zero pop-in on fast 180-degree turns and accurate shadows,
//     RayFusion reflections, and physics colliders.
//   * Fine residency (high-detail LOD0/meshlet pages & high texture mips):
//     prioritized by distance + camera forward direction; demoted first by LRU
//     when VRAM or RAM budgets are exceeded.
//
// DLL-ready PImpl boundary; thread-safe for IPC/Python queries.
// ===========================================================================

#include <cstdint>
#include <memory>

struct SceneData;

namespace Streaming {

enum class ResidencyTier : std::uint8_t {
    Unloaded = 0,
    Coarse   = 1,
    Fine     = 2,
};

struct ResidencyConfig {
    bool          enabled         = true;
    float         cell_size_m     = 64.0f;
    float         fine_radius_m   = 120.0f;
    float         coarse_radius_m = 260.0f;
    float         evict_radius_m  = 450.0f;
    float         forward_bias_m  = 40.0f;
    std::uint32_t vram_budget_mb  = 1024u;
    std::uint32_t ram_budget_mb   = 2048u;
};

struct ResidencyStatus {
    bool            enabled             = true;
    std::uint64_t   index_generation    = 0;
    std::uint64_t   last_update_frame   = 0;
    std::uint32_t   total_cells         = 0;
    std::uint32_t   fine_cells          = 0;
    std::uint32_t   coarse_cells        = 0;
    std::uint32_t   unloaded_cells      = 0;
    std::uint32_t   total_mesh_objects  = 0;
    std::uint32_t   total_scatter_instances = 0;
    std::uint64_t   lru_evictions_total = 0;
    float           estimated_vram_mb   = 0.0f;
    float           estimated_ram_mb    = 0.0f;
    ResidencyConfig config;
};

class ResidencyManager final {
public:
    static ResidencyManager& instance();

    ResidencyManager();
    ~ResidencyManager();
    ResidencyManager(const ResidencyManager&) = delete;
    ResidencyManager& operator=(const ResidencyManager&) = delete;

    void configure(const ResidencyConfig& cfg);
    ResidencyConfig config() const;

    // Rebuilds the spatial cell index from canonical flat scene geometry.
    void rebuildIndex(const SceneData& scene, std::uint64_t geometryGeneration);
    std::uint64_t indexedGeneration() const;

    // Evaluates per-cell Coarse/Fine/Unloaded residency and applies LRU budget
    // eviction for the current camera pose.
    void updateCamera(float camX, float camY, float camZ,
                      float fwdX, float fwdY, float fwdZ,
                      std::uint64_t frameIndex);

    ResidencyStatus status() const;
    void clear();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace Streaming
