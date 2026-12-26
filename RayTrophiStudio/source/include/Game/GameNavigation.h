#pragma once

#include "Vec3.h"
#include "json.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct SceneData;

namespace Game {

struct NavGridConfig {
    Vec3 bounds_min{0.0f, 0.0f, 0.0f};
    Vec3 bounds_max{0.0f, 0.0f, 0.0f};
    float cell_size = 0.25f;  // true clearance dilation = ceil(agent_radius / cell_size) cells
    float agent_radius = 0.45f;
    float agent_height = 1.8f;
    float max_step_height = 0.6f;
    float max_slope_deg = 45.0f;
    std::vector<std::string> ignore_entities;
};

class NavigationGrid {
public:
    bool bake(const SceneData& scene, const NavGridConfig& cfg, std::string& error);
    bool findPath(const Vec3& start,
                  const Vec3& goal,
                  std::vector<Vec3>& out_path,
                  std::string& error) const;
    // On-demand fine (0.25 m) local sub-grid pathfinder for tight obstacles/doorways
    // when the global NavGrid cell_size is coarse. Tiles are LRU-cached by region.
    // Called once per agent tick: allows one new fine tile bake.
    void beginAgentTick() { fine_bake_allowed_ = true; }
    bool findLocalFinePath(const SceneData& scene,
                           const Vec3& start,
                           const Vec3& goal,
                           std::vector<Vec3>& out_path,
                           std::string& error);
    bool sampleHeight(float x, float z, float& out_y) const;
    bool tryMoveAlongSurface(Vec3& position, float next_x, float next_z) const;
    bool isWalkable(float x, float z) const;
    bool isBaked() const { return baked_; }
    float cellSize() const { return config_.cell_size; }
    std::uint64_t revision() const { return revision_; }
    void visitCells(
        const std::function<void(const Vec3& center, float cell_size, bool walkable, std::uint8_t cost)>& visit,
        int max_samples = 1600
    ) const;
    nlohmann::json statusJson() const;
    void clear();

private:
    struct Cell {
        float height = 0.0f;
        bool walkable = false;
        std::uint8_t cost = 1;
    };

    bool inBounds(int cx, int cz) const {
        return cx >= 0 && cz >= 0 && cx < width_ && cz < depth_;
    }
    int cellIndex(int cx, int cz) const { return cz * width_ + cx; }
    bool worldToCell(float x, float z, int& cx, int& cz) const;
    Vec3 cellToWorld(int cx, int cz) const;
    bool findNearestWalkable(int cx, int cz, int max_radius, int& out_cx, int& out_cz) const;
    bool canStep(int x0, int z0, int x1, int z1) const;
    bool hasLineOfSight(int x0, int z0, int x1, int z1) const;

    bool baked_ = false;
    std::uint64_t revision_ = 0;
    int width_ = 0;
    int depth_ = 0;
    int walkable_count_ = 0;
    int blocked_count_ = 0;
    NavGridConfig config_{};
    std::vector<Cell> cells_;

    // Reusable A* scratch buffers (generation-stamped to avoid per-query allocations).
    mutable std::uint32_t astar_gen_ = 0;
    mutable std::vector<std::uint32_t> astar_seen_;
    mutable std::vector<std::uint32_t> astar_closed_;
    mutable std::vector<float> astar_g_;
    mutable std::vector<int> astar_came_from_;

    struct RegionalTile {
        std::int64_t key = 0;
        std::uint64_t last_use = 0;
        std::unique_ptr<NavigationGrid> grid;
    };
    std::uint64_t regional_use_clock_ = 0;
    bool fine_bake_allowed_ = true;
    std::vector<RegionalTile> regional_tiles_;
};

NavigationGrid& navigation();

} // namespace Game
