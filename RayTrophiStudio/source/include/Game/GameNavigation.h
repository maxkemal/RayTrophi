#pragma once

#include "Vec3.h"
#include "json.hpp"

#include <cstdint>
#include <functional>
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
    bool sampleHeight(float x, float z, float& out_y) const;
    bool tryMoveAlongSurface(Vec3& position, float next_x, float next_z) const;
    bool isWalkable(float x, float z) const;
    bool isBaked() const { return baked_; }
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
};

NavigationGrid& navigation();

} // namespace Game
