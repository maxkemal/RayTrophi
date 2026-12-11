#include "Game/GameNavigation.h"

#include "Game/GameComponents.h"
#include "Game/SurfaceQuery.h"
#include "Matrix4x4.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <unordered_set>

namespace Game {
namespace {

constexpr int kMaxGridDim = 256;
constexpr float kPi = 3.14159265358979323846f;

struct MeshAabb {
    std::string name;
    Vec3 min_pt{0.0f, 0.0f, 0.0f};
    Vec3 max_pt{0.0f, 0.0f, 0.0f};
};

bool computeMeshWorldAabb(const TriangleMesh& mesh, Vec3& out_min, Vec3& out_max) {
    if (!mesh.geometry) {
        return false;
    }
    const size_t count = mesh.geometry->get_positions_orig_count();
    const Vec3* positions = mesh.geometry->get_positions_orig();
    if (count == 0 || !positions) {
        return false;
    }
    const Matrix4x4 world = mesh.transform ? mesh.transform->getFinal() : Matrix4x4::identity();
    Vec3 lo(std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max());
    Vec3 hi(-std::numeric_limits<float>::max(),
            -std::numeric_limits<float>::max(),
            -std::numeric_limits<float>::max());
    for (size_t i = 0; i < count; ++i) {
        const Vec3 p = world.transform_point(positions[i]);
        lo.x = (std::min)(lo.x, p.x);
        lo.y = (std::min)(lo.y, p.y);
        lo.z = (std::min)(lo.z, p.z);
        hi.x = (std::max)(hi.x, p.x);
        hi.y = (std::max)(hi.y, p.y);
        hi.z = (std::max)(hi.z, p.z);
    }
    if (!std::isfinite(lo.x) || !std::isfinite(hi.x)) {
        return false;
    }
    out_min = lo;
    out_max = hi;
    return true;
}

} // namespace

void NavigationGrid::clear() {
    baked_ = false;
    width_ = 0;
    depth_ = 0;
    walkable_count_ = 0;
    blocked_count_ = 0;
    cells_.clear();
    ++revision_;
}

bool NavigationGrid::worldToCell(float x, float z, int& cx, int& cz) const {
    if (!baked_ || width_ <= 0 || depth_ <= 0 || config_.cell_size <= 0.0f) {
        return false;
    }
    cx = static_cast<int>(std::floor((x - config_.bounds_min.x) / config_.cell_size));
    cz = static_cast<int>(std::floor((z - config_.bounds_min.z) / config_.cell_size));
    return inBounds(cx, cz);
}

Vec3 NavigationGrid::cellToWorld(int cx, int cz) const {
    const float wx = config_.bounds_min.x + (static_cast<float>(cx) + 0.5f) * config_.cell_size;
    const float wz = config_.bounds_min.z + (static_cast<float>(cz) + 0.5f) * config_.cell_size;
    const float wy = inBounds(cx, cz) ? cells_[cellIndex(cx, cz)].height : config_.bounds_min.y;
    return Vec3(wx, wy, wz);
}

bool NavigationGrid::bake(const SceneData& scene, const NavGridConfig& cfg, std::string& error) {
    NavGridConfig resolved = cfg;
    resolved.cell_size = std::clamp(resolved.cell_size, 0.25f, 8.0f);
    resolved.agent_radius = std::clamp(resolved.agent_radius, 0.1f, 4.0f);
    resolved.agent_height = std::clamp(resolved.agent_height, 0.4f, 6.0f);
    resolved.max_step_height = std::clamp(resolved.max_step_height, 0.1f, 3.0f);
    resolved.max_slope_deg = std::clamp(resolved.max_slope_deg, 5.0f, 85.0f);

    std::unordered_set<std::string> ignored(
        resolved.ignore_entities.begin(), resolved.ignore_entities.end()
    );

    std::vector<MeshAabb> meshes;
    meshes.reserve(scene.world.objects.size());

    Vec3 auto_min(std::numeric_limits<float>::max(),
                  std::numeric_limits<float>::max(),
                  std::numeric_limits<float>::max());
    Vec3 auto_max(-std::numeric_limits<float>::max(),
                  -std::numeric_limits<float>::max(),
                  -std::numeric_limits<float>::max());

    for (const auto& obj : scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj);
        if (!mesh || mesh->nodeName.empty()) {
            continue;
        }
        if (ignored.count(mesh->nodeName) > 0) {
            continue;
        }
        if (const auto* rec = Game::components().find(mesh->nodeName)) {
            if (rec->trigger_volume.enabled || rec->npc_agent.enabled) {
                continue;
            }
        }
        Vec3 lo, hi;
        if (!computeMeshWorldAabb(*mesh, lo, hi)) {
            continue;
        }
        meshes.push_back(MeshAabb{mesh->nodeName, lo, hi});
        auto_min.x = (std::min)(auto_min.x, lo.x);
        auto_min.y = (std::min)(auto_min.y, lo.y);
        auto_min.z = (std::min)(auto_min.z, lo.z);
        auto_max.x = (std::max)(auto_max.x, hi.x);
        auto_max.y = (std::max)(auto_max.y, hi.y);
        auto_max.z = (std::max)(auto_max.z, hi.z);
    }

    const bool has_terrain = querySurface(scene, 0.0f, 0.0f).valid;
    const bool auto_bounds = (resolved.bounds_max.x <= resolved.bounds_min.x) ||
                             (resolved.bounds_max.z <= resolved.bounds_min.z);
    if (auto_bounds) {
        if (meshes.empty() && !has_terrain) {
            error = "no_geometry_for_navgrid";
            return false;
        }
        if (meshes.empty()) {
            resolved.bounds_min = Vec3(-64.0f, -10.0f, -64.0f);
            resolved.bounds_max = Vec3(64.0f, 50.0f, 64.0f);
        } else {
            resolved.bounds_min = Vec3(auto_min.x - 1.0f, auto_min.y - 1.0f, auto_min.z - 1.0f);
            resolved.bounds_max = Vec3(auto_max.x + 1.0f, auto_max.y + 1.0f, auto_max.z + 1.0f);
        }
    }

    const float span_x = (std::max)(1.0f, resolved.bounds_max.x - resolved.bounds_min.x);
    const float span_z = (std::max)(1.0f, resolved.bounds_max.z - resolved.bounds_min.z);
    const float max_span = (std::max)(span_x, span_z);
    if (max_span / resolved.cell_size > static_cast<float>(kMaxGridDim)) {
        resolved.cell_size = max_span / static_cast<float>(kMaxGridDim);
    }

    const int w = std::clamp(static_cast<int>(std::ceil(span_x / resolved.cell_size)), 1, kMaxGridDim);
    const int d = std::clamp(static_cast<int>(std::ceil(span_z / resolved.cell_size)), 1, kMaxGridDim);

    std::vector<Cell> grid(static_cast<size_t>(w) * static_cast<size_t>(d));
    const float min_normal_y = std::cos(resolved.max_slope_deg * (kPi / 180.0f));
    const float ray_top = resolved.bounds_max.y + 5.0f;
    const float ray_dist = (resolved.bounds_max.y - resolved.bounds_min.y) + 12.0f;

    RayTrophiSim::JoltIntegration::JoltWorld* jolt =
        scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;

    for (int cz = 0; cz < d; ++cz) {
        const float wz = resolved.bounds_min.z + (static_cast<float>(cz) + 0.5f) * resolved.cell_size;
        for (int cx = 0; cx < w; ++cx) {
            const float wx = resolved.bounds_min.x + (static_cast<float>(cx) + 0.5f) * resolved.cell_size;
            Cell& cell = grid[static_cast<size_t>(cz) * static_cast<size_t>(w) + static_cast<size_t>(cx)];

            bool got_surface = false;
            float surface_y = resolved.bounds_min.y;
            std::uint8_t surface_cost = 1;

            if (has_terrain) {
                const auto sample = querySurface(scene, wx, wz);
                if (sample.valid) {
                    const bool is_water = (sample.material_tag == "water") || (sample.flow > 0.35f);
                    const float step = (std::min)(0.5f, resolved.cell_size * 0.5f);
                    const float hx = querySurface(scene, wx + step, wz).height;
                    const float hz = querySurface(scene, wx, wz + step).height;
                    Vec3 n(sample.height - hx, step, sample.height - hz);
                    const float nlen = n.length();
                    const float ny = nlen > 1e-5f ? (n.y / nlen) : 1.0f;
                    if (!is_water && ny >= min_normal_y) {
                        bool blocked_by_mesh = false;
                        for (const auto& m : meshes) {
                            if (wx < m.min_pt.x || wx > m.max_pt.x || wz < m.min_pt.z || wz > m.max_pt.z) {
                                continue;
                            }
                            if (m.max_pt.y > sample.height + resolved.max_step_height &&
                                m.min_pt.y < sample.height + resolved.agent_height) {
                                blocked_by_mesh = true;
                                break;
                            }
                        }
                        if (!blocked_by_mesh) {
                            got_surface = true;
                            surface_y = sample.height;
                            if (sample.material_tag == "mud" || sample.material_tag == "snow" ||
                                sample.material_tag == "ice") {
                                surface_cost = 2;
                            }
                        }
                    }
                }
            }

            if (!got_surface && jolt) {
                RayTrophiSim::JoltIntegration::RaycastHit hit;
                if (jolt->raycast(Vec3(wx, ray_top, wz), Vec3(0.0f, -1.0f, 0.0f), ray_dist, hit)) {
                    const std::string hit_name = scene.rigid_body_system->sourceNameForHandle(hit.body);
                    if (ignored.count(hit_name) == 0 && hit.normal.y >= min_normal_y) {
                        got_surface = true;
                        surface_y = hit.point.y;
                    }
                }
            }

            if (!got_surface) {
                // Fallback to flat TriangleMesh AABB surface + obstacle check (works in Edit mode).
                float best_floor_y = -std::numeric_limits<float>::max();
                bool has_floor = false;
                for (const auto& m : meshes) {
                    if (wx < m.min_pt.x || wx > m.max_pt.x || wz < m.min_pt.z || wz > m.max_pt.z) {
                        continue;
                    }
                    const float height_span = m.max_pt.y - m.min_pt.y;
                    if (height_span <= resolved.max_step_height + 0.5f) {
                        if (!has_floor || m.max_pt.y > best_floor_y) {
                            best_floor_y = m.max_pt.y;
                            has_floor = true;
                        }
                    }
                }
                if (has_floor) {
                    bool blocked_by_obstacle = false;
                    for (const auto& m : meshes) {
                        if (wx < m.min_pt.x || wx > m.max_pt.x || wz < m.min_pt.z || wz > m.max_pt.z) {
                            continue;
                        }
                        if (m.max_pt.y > best_floor_y + resolved.max_step_height &&
                            m.min_pt.y < best_floor_y + resolved.agent_height) {
                            blocked_by_obstacle = true;
                            break;
                        }
                    }
                    if (!blocked_by_obstacle) {
                        got_surface = true;
                        surface_y = best_floor_y;
                    }
                }
            }

            cell.height = surface_y;
            cell.walkable = got_surface;
            cell.cost = surface_cost;
        }
    }

    // Dilate obstacles by agent_radius so NPC meshes never clip obstacle corners.
    const int dilate = (resolved.agent_radius >= 0.4f)
                           ? (std::max)(1, static_cast<int>(std::floor(resolved.agent_radius / resolved.cell_size + 0.5f)))
                           : 0;
    if (dilate > 0) {
        std::vector<Cell> dilated = grid;
        for (int cz = 0; cz < d; ++cz) {
            for (int cx = 0; cx < w; ++cx) {
                if (!grid[static_cast<size_t>(cz) * w + cx].walkable) {
                    for (int dz = -dilate; dz <= dilate; ++dz) {
                        for (int dx = -dilate; dx <= dilate; ++dx) {
                            const int nx = cx + dx;
                            const int nz = cz + dz;
                            if (nx >= 0 && nz >= 0 && nx < w && nz < d) {
                                dilated[static_cast<size_t>(nz) * w + nx].walkable = false;
                            }
                        }
                    }
                }
            }
        }
        grid.swap(dilated);
    }

    int walkable = 0;
    int blocked = 0;
    for (const auto& c : grid) {
        if (c.walkable) {
            ++walkable;
        } else {
            ++blocked;
        }
    }

    config_ = std::move(resolved);
    width_ = w;
    depth_ = d;
    walkable_count_ = walkable;
    blocked_count_ = blocked;
    cells_ = std::move(grid);
    baked_ = true;
    ++revision_;
    return true;
}

bool NavigationGrid::findNearestWalkable(int cx, int cz, int max_radius, int& out_cx, int& out_cz) const {
    if (inBounds(cx, cz) && cells_[cellIndex(cx, cz)].walkable) {
        out_cx = cx;
        out_cz = cz;
        return true;
    }
    for (int r = 1; r <= max_radius; ++r) {
        int best_dist_sq = std::numeric_limits<int>::max();
        bool found = false;
        for (int dz = -r; dz <= r; ++dz) {
            for (int dx = -r; dx <= r; ++dx) {
                if (std::abs(dx) != r && std::abs(dz) != r) {
                    continue;
                }
                const int nx = cx + dx;
                const int nz = cz + dz;
                if (!inBounds(nx, nz) || !cells_[cellIndex(nx, nz)].walkable) {
                    continue;
                }
                const int dsq = dx * dx + dz * dz;
                if (dsq < best_dist_sq) {
                    best_dist_sq = dsq;
                    out_cx = nx;
                    out_cz = nz;
                    found = true;
                }
            }
        }
        if (found) {
            return true;
        }
    }
    return false;
}

bool NavigationGrid::canStep(int x0, int z0, int x1, int z1) const {
    if (!inBounds(x0, z0) || !inBounds(x1, z1)) {
        return false;
    }
    const Cell& c0 = cells_[cellIndex(x0, z0)];
    const Cell& c1 = cells_[cellIndex(x1, z1)];
    if (!c0.walkable || !c1.walkable) {
        return false;
    }
    if (std::abs(c1.height - c0.height) > config_.max_step_height) {
        return false;
    }
    if (x0 != x1 && z0 != z1) {
        // Prevent diagonal corner cutting.
        if (!cells_[cellIndex(x1, z0)].walkable || !cells_[cellIndex(x0, z1)].walkable) {
            return false;
        }
    }
    return true;
}

bool NavigationGrid::hasLineOfSight(int x0, int z0, int x1, int z1) const {
    int dx = std::abs(x1 - x0);
    int dz = std::abs(z1 - z0);
    int sx = x0 < x1 ? 1 : -1;
    int sz = z0 < z1 ? 1 : -1;
    int err = dx - dz;
    int cx = x0;
    int cz = z0;
    while (cx != x1 || cz != z1) {
        const int e2 = err * 2;
        int nx = cx;
        int nz = cz;
        if (e2 > -dz) {
            err -= dz;
            nx += sx;
        }
        if (e2 < dx) {
            err += dx;
            nz += sz;
        }
        if (!canStep(cx, cz, nx, nz)) {
            return false;
        }
        cx = nx;
        cz = nz;
    }
    return true;
}

bool NavigationGrid::findPath(const Vec3& start,
                              const Vec3& goal,
                              std::vector<Vec3>& out_path,
                              std::string& error) const {
    out_path.clear();
    if (!baked_ || width_ <= 0 || depth_ <= 0) {
        error = "navgrid_not_baked";
        return false;
    }
    int scx = static_cast<int>(std::floor((start.x - config_.bounds_min.x) / config_.cell_size));
    int scz = static_cast<int>(std::floor((start.z - config_.bounds_min.z) / config_.cell_size));
    int gcx = static_cast<int>(std::floor((goal.x - config_.bounds_min.x) / config_.cell_size));
    int gcz = static_cast<int>(std::floor((goal.z - config_.bounds_min.z) / config_.cell_size));
    scx = std::clamp(scx, 0, width_ - 1);
    scz = std::clamp(scz, 0, depth_ - 1);
    gcx = std::clamp(gcx, 0, width_ - 1);
    gcz = std::clamp(gcz, 0, depth_ - 1);

    int start_x = 0;
    int start_z = 0;
    int goal_x = 0;
    int goal_z = 0;
    if (!findNearestWalkable(scx, scz, 4, start_x, start_z)) {
        error = "start_not_walkable";
        return false;
    }
    if (!findNearestWalkable(gcx, gcz, 4, goal_x, goal_z)) {
        error = "goal_not_walkable";
        return false;
    }

    const int start_idx = cellIndex(start_x, start_z);
    const int goal_idx = cellIndex(goal_x, goal_z);
    if (start_idx == goal_idx) {
        out_path.push_back(cellToWorld(goal_x, goal_z));
        return true;
    }

    const int total = width_ * depth_;
    std::vector<float> g_score(static_cast<size_t>(total), std::numeric_limits<float>::infinity());
    std::vector<int> came_from(static_cast<size_t>(total), -1);
    std::vector<std::uint8_t> closed(static_cast<size_t>(total), 0);

    struct OpenNode {
        float f = 0.0f;
        int idx = 0;
        bool operator>(const OpenNode& other) const { return f > other.f; }
    };
    std::priority_queue<OpenNode, std::vector<OpenNode>, std::greater<OpenNode>> open;

    auto heuristic = [](int ax, int az, int bx, int bz) -> float {
        const float dx = static_cast<float>(std::abs(ax - bx));
        const float dz = static_cast<float>(std::abs(az - bz));
        const float mn = (std::min)(dx, dz);
        const float mx = (std::max)(dx, dz);
        return mx + 0.41421356f * mn;
    };

    g_score[start_idx] = 0.0f;
    open.push(OpenNode{heuristic(start_x, start_z, goal_x, goal_z), start_idx});

    static constexpr int kDx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static constexpr int kDz[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    static constexpr float kStepCost[8] = {
        1.0f, 1.0f, 1.0f, 1.0f, 1.41421356f, 1.41421356f, 1.41421356f, 1.41421356f
    };

    bool reached = false;
    while (!open.empty()) {
        const OpenNode cur = open.top();
        open.pop();
        if (closed[cur.idx]) {
            continue;
        }
        closed[cur.idx] = 1;
        if (cur.idx == goal_idx) {
            reached = true;
            break;
        }
        const int cx = cur.idx % width_;
        const int cz = cur.idx / width_;
        for (int dir = 0; dir < 8; ++dir) {
            const int nx = cx + kDx[dir];
            const int nz = cz + kDz[dir];
            if (!canStep(cx, cz, nx, nz)) {
                continue;
            }
            const int nidx = cellIndex(nx, nz);
            if (closed[nidx]) {
                continue;
            }
            const float tentative = g_score[cur.idx] + kStepCost[dir] * static_cast<float>(cells_[nidx].cost);
            if (tentative < g_score[nidx]) {
                came_from[nidx] = cur.idx;
                g_score[nidx] = tentative;
                open.push(OpenNode{tentative + heuristic(nx, nz, goal_x, goal_z), nidx});
            }
        }
    }

    if (!reached) {
        error = "path_not_found";
        return false;
    }

    std::vector<std::pair<int, int>> raw_cells;
    for (int idx = goal_idx; idx >= 0; idx = came_from[idx]) {
        raw_cells.emplace_back(idx % width_, idx / width_);
        if (idx == start_idx) {
            break;
        }
    }
    std::reverse(raw_cells.begin(), raw_cells.end());

    // String-pulling path smoother.
    std::vector<std::pair<int, int>> smoothed;
    smoothed.push_back(raw_cells.front());
    size_t anchor = 0;
    while (anchor + 1 < raw_cells.size()) {
        size_t next = raw_cells.size() - 1;
        while (next > anchor + 1 &&
               !hasLineOfSight(raw_cells[anchor].first,
                               raw_cells[anchor].second,
                               raw_cells[next].first,
                               raw_cells[next].second)) {
            --next;
        }
        smoothed.push_back(raw_cells[next]);
        anchor = next;
    }

    out_path.reserve(smoothed.size());
    for (const auto& cell : smoothed) {
        out_path.push_back(cellToWorld(cell.first, cell.second));
    }
    return true;
}

bool NavigationGrid::sampleHeight(float x, float z, float& out_y) const {
    int cx = 0;
    int cz = 0;
    if (!worldToCell(x, z, cx, cz)) {
        return false;
    }
    const Cell& c = cells_[cellIndex(cx, cz)];
    if (!c.walkable) {
        return false;
    }
    out_y = c.height;
    return true;
}

bool NavigationGrid::tryMoveAlongSurface(Vec3& position, float next_x, float next_z) const {
    float next_y = position.y;
    if (baked_) {
        if (sampleHeight(next_x, next_z, next_y)) {
            // The movement step must respect the same height limit as the path search.
            if (std::abs(next_y - position.y) > config_.max_step_height) {
                return false;
            }
        } else if (isWalkable(position.x, position.z)) {
            return false;
        }
    }
    position = Vec3(next_x, next_y, next_z);
    return true;
}

bool NavigationGrid::isWalkable(float x, float z) const {
    int cx = 0;
    int cz = 0;
    if (!worldToCell(x, z, cx, cz)) {
        return false;
    }
    return cells_[cellIndex(cx, cz)].walkable;
}

void NavigationGrid::visitCells(
    const std::function<void(const Vec3& center, float cell_size, bool walkable, std::uint8_t cost)>& visit,
    int max_samples) const {
    if (!baked_ || !visit || width_ <= 0 || depth_ <= 0) {
        return;
    }
    const int total = width_ * depth_;
    const int cap = (std::max)(64, max_samples);
    int stride = 1;
    while ((width_ / stride) * (depth_ / stride) > cap) {
        ++stride;
    }
    for (int cz = 0; cz < depth_; cz += stride) {
        for (int cx = 0; cx < width_; cx += stride) {
            const Cell& c = cells_[cellIndex(cx, cz)];
            visit(cellToWorld(cx, cz), config_.cell_size * static_cast<float>(stride), c.walkable, c.cost);
        }
    }
}

nlohmann::json NavigationGrid::statusJson() const {
    return nlohmann::json{
        {"baked", baked_},
        {"revision", revision_},
        {"width", width_},
        {"depth", depth_},
        {"cell_size", config_.cell_size},
        {"walkable_cells", walkable_count_},
        {"blocked_cells", blocked_count_},
        {"bounds_min", {config_.bounds_min.x, config_.bounds_min.y, config_.bounds_min.z}},
        {"bounds_max", {config_.bounds_max.x, config_.bounds_max.y, config_.bounds_max.z}}
    };
}

NavigationGrid& navigation() {
    static NavigationGrid instance;
    return instance;
}

} // namespace Game
