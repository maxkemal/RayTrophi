#pragma once

// ===========================================================================
// SpatialChunkIndex: 64 m world-space cell partition for dynamic scene
// streaming & residency management (docs/dev/MESHLET_STREAMING_ROADMAP.md,
// Faz 2A).
//
// Reads canonical flat TriangleMesh geometry and non-transient InstanceGroup
// instances directly (never legacy per-face Triangle facades).
// ===========================================================================

#include <cstdint>
#include <unordered_map>
#include <vector>

struct SceneData;

namespace Streaming {

struct CellKey {
    std::int32_t cx = 0;
    std::int32_t cz = 0;

    bool operator==(const CellKey& o) const {
        return cx == o.cx && cz == o.cz;
    }
};

inline std::uint64_t packCellKey(CellKey k) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.cx)) << 32u) |
           static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.cz));
}

struct CellRecord {
    CellKey key{};
    float minBounds[3] = {0.0f, 0.0f, 0.0f};
    float maxBounds[3] = {0.0f, 0.0f, 0.0f};
    float center[3] = {0.0f, 0.0f, 0.0f};
    float radius = 0.0f;
    std::uint32_t meshObjectCount = 0;
    std::uint32_t scatterInstanceCount = 0;
    std::uint64_t triangleCount = 0;
    std::uint64_t estimatedFineBytes = 0;
    std::uint64_t estimatedCoarseBytes = 0;
};

class SpatialChunkIndex final {
public:
    void rebuild(const SceneData& scene, float cellSizeM = 64.0f);
    void clear();

    float cellSize() const { return cellSizeM_; }
    const std::vector<CellRecord>& cells() const { return cells_; }
    std::size_t cellCount() const { return cells_.size(); }
    std::uint64_t totalFineBytes() const { return totalFineBytes_; }
    std::uint64_t totalCoarseBytes() const { return totalCoarseBytes_; }

private:
    float cellSizeM_ = 64.0f;
    std::vector<CellRecord> cells_;
    std::uint64_t totalFineBytes_ = 0;
    std::uint64_t totalCoarseBytes_ = 0;
};

} // namespace Streaming
