#include "Game/GameNavigation.h"

#include "Game/GameComponents.h"
#include "Game/SurfaceQuery.h"
#include "Matrix4x4.h"
#include "RigidBodySystem.h"
#include "../Physics/Jolt/JoltWorld.h"
#include "../Physics/Jolt/FractureFooting.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace Game {
namespace {

constexpr int kMaxGridDim = 256;
constexpr float kPi = 3.14159265358979323846f;

// Meshes wider than this (metres, in x or z) are treated as possibly hollow
// shells (room, merged walls) in the Edit-mode fallback: their whole AABB is
// not an obstacle, only their triangles are.
constexpr float kLargeMeshExtent = 3.0f;

struct MeshAabb {
    std::string name;
    Vec3 min_pt{0.0f, 0.0f, 0.0f};
    Vec3 max_pt{0.0f, 0.0f, 0.0f};
    const TriangleMesh* mesh = nullptr;
    bool large = false;
    // Lazy per-grid-cell triangle buckets for large meshes (fallback only).
    bool buckets_built = false;
    std::vector<std::vector<std::uint32_t>> buckets;
    std::vector<float> tri_min_y;
    std::vector<float> tri_max_y;
};

// Buckets every triangle of a large mesh into the grid cells its xz AABB
// (grown by `grow`) touches. Triangles are read through geometry->indices.
void buildTriangleBuckets(MeshAabb& m, const Vec3& grid_min, float cell_size, int w, int d, float grow) {
    m.buckets_built = true;
    m.buckets.assign(static_cast<size_t>(w) * static_cast<size_t>(d), {});
    if (!m.mesh || !m.mesh->geometry) {
        return;
    }
    const auto& geo = *m.mesh->geometry;
    const size_t vcount = geo.get_positions_orig_count();
    const Vec3* pos = geo.get_positions_orig();
    if (!pos || vcount == 0) {
        return;
    }
    const bool indexed = !geo.indices.empty();
    const size_t tri_count = indexed ? geo.indices.size() / 3 : vcount / 3;
    const Matrix4x4 world = m.mesh->transform ? m.mesh->transform->getFinal() : Matrix4x4::identity();
    m.tri_min_y.assign(tri_count, 0.0f);
    m.tri_max_y.assign(tri_count, 0.0f);
    for (size_t f = 0; f < tri_count; ++f) {
        Vec3 p[3];
        bool ok = true;
        for (int k = 0; k < 3; ++k) {
            const size_t vi = indexed ? static_cast<size_t>(geo.indices[3 * f + k]) : 3 * f + static_cast<size_t>(k);
            if (vi >= vcount) {
                ok = false;
                break;
            }
            p[k] = world.transform_point(pos[vi]);
        }
        if (!ok) {
            m.tri_min_y[f] = 1.0e30f;
            m.tri_max_y[f] = -1.0e30f;
            continue;
        }
        const float lx = (std::min)({p[0].x, p[1].x, p[2].x}) - grow;
        const float hx = (std::max)({p[0].x, p[1].x, p[2].x}) + grow;
        const float lz = (std::min)({p[0].z, p[1].z, p[2].z}) - grow;
        const float hz = (std::max)({p[0].z, p[1].z, p[2].z}) + grow;
        m.tri_min_y[f] = (std::min)({p[0].y, p[1].y, p[2].y});
        m.tri_max_y[f] = (std::max)({p[0].y, p[1].y, p[2].y});
        const int x0 = std::clamp(static_cast<int>(std::floor((lx - grid_min.x) / cell_size)), 0, w - 1);
        const int x1 = std::clamp(static_cast<int>(std::floor((hx - grid_min.x) / cell_size)), 0, w - 1);
        const int z0 = std::clamp(static_cast<int>(std::floor((lz - grid_min.z) / cell_size)), 0, d - 1);
        const int z1 = std::clamp(static_cast<int>(std::floor((hz - grid_min.z) / cell_size)), 0, d - 1);
        for (int z = z0; z <= z1; ++z) {
            for (int x = x0; x <= x1; ++x) {
                m.buckets[static_cast<size_t>(z) * static_cast<size_t>(w) + static_cast<size_t>(x)].push_back(
                    static_cast<std::uint32_t>(f));
            }
        }
    }
}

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
    regional_tiles_.clear();
    astar_gen_ = 0;
    astar_seen_.clear();
    astar_closed_.clear();
    astar_g_.clear();
    astar_came_from_.clear();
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
    // Bake the permanent floor. Live capsule casts still see intact bodies.
    for (const auto& body : scene.rigid_bodies) {
        if (RayTrophiSim::smallFracturePiece(body) && !body.source_name.empty()) {
            ignored.insert(body.source_name);
        }
    }

    const bool auto_bounds = (resolved.bounds_max.x <= resolved.bounds_min.x) ||
                             (resolved.bounds_max.z <= resolved.bounds_min.z);
    RayTrophiSim::JoltIntegration::JoltWorld* jolt =
        scene.rigid_body_system ? scene.rigid_body_system->sharedWorld() : nullptr;

    std::vector<MeshAabb> meshes;
    if (auto_bounds || !jolt) {
        meshes.reserve(scene.world.objects.size());
    }

    Vec3 auto_min(std::numeric_limits<float>::max(),
                  std::numeric_limits<float>::max(),
                  std::numeric_limits<float>::max());
    Vec3 auto_max(-std::numeric_limits<float>::max(),
                  -std::numeric_limits<float>::max(),
                  -std::numeric_limits<float>::max());
    // Track playable-scale bounds separately so huge backdrop meshes (mountains/vistas > 250 m)
    // do not inflate the 256x256 NavGrid cell size to multi-meter blocks.
    constexpr float kMaxPlayableMeshExtent = 250.0f;
    Vec3 play_min(std::numeric_limits<float>::max(),
                  std::numeric_limits<float>::max(),
                  std::numeric_limits<float>::max());
    Vec3 play_max(-std::numeric_limits<float>::max(),
                  -std::numeric_limits<float>::max(),
                  -std::numeric_limits<float>::max());
    bool has_play_bounds = false;

    if (auto_bounds || !jolt) {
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
            MeshAabb entry;
            entry.name = mesh->nodeName;
            entry.min_pt = lo;
            entry.max_pt = hi;
            entry.mesh = mesh.get();
            entry.large = (hi.x - lo.x) > kLargeMeshExtent || (hi.z - lo.z) > kLargeMeshExtent;
            meshes.push_back(std::move(entry));
            auto_min.x = (std::min)(auto_min.x, lo.x);
            auto_min.y = (std::min)(auto_min.y, lo.y);
            auto_min.z = (std::min)(auto_min.z, lo.z);
            auto_max.x = (std::max)(auto_max.x, hi.x);
            auto_max.y = (std::max)(auto_max.y, hi.y);
            auto_max.z = (std::max)(auto_max.z, hi.z);
            if ((hi.x - lo.x) <= kMaxPlayableMeshExtent &&
                (hi.z - lo.z) <= kMaxPlayableMeshExtent) {
                play_min.x = (std::min)(play_min.x, lo.x);
                play_min.y = (std::min)(play_min.y, lo.y);
                play_min.z = (std::min)(play_min.z, lo.z);
                play_max.x = (std::max)(play_max.x, hi.x);
                play_max.y = (std::max)(play_max.y, hi.y);
                play_max.z = (std::max)(play_max.z, hi.z);
                has_play_bounds = true;
            }
        }
    }

    // Ensure all active NPC waypoints are included in the playable bounds.
    Vec3 npc_min = Vec3(std::numeric_limits<float>::max(), 0.0f, std::numeric_limits<float>::max());
    Vec3 npc_max = npc_min * -1.0f;
    if (auto_bounds) {
        Game::components().visitNpcAgents([&](const Game::EntityRecord& rec) {
            if (!rec.npc_agent.enabled) {
                return;
            }
            for (const auto& wp : rec.npc_agent.waypoints) {
                npc_min.x = (std::min)(npc_min.x, wp.x - 12.0f);
                npc_min.z = (std::min)(npc_min.z, wp.z - 12.0f);
                npc_max.x = (std::max)(npc_max.x, wp.x + 12.0f);
                npc_max.z = (std::max)(npc_max.z, wp.z + 12.0f);
                play_min.x = (std::min)(play_min.x, wp.x - 12.0f);
                play_min.y = (std::min)(play_min.y, wp.y - 4.0f);
                play_min.z = (std::min)(play_min.z, wp.z - 12.0f);
                play_max.x = (std::max)(play_max.x, wp.x + 12.0f);
                play_max.y = (std::max)(play_max.y, wp.y + 8.0f);
                play_max.z = (std::max)(play_max.z, wp.z + 12.0f);
                has_play_bounds = true;
            }
        });
    }

    const bool has_terrain = querySurface(scene, 0.0f, 0.0f).valid;
    if (auto_bounds) {
        if (meshes.empty() && !has_terrain) {
            error = "no_geometry_for_navgrid";
            return false;
        }
        if (meshes.empty()) {
            resolved.bounds_min = Vec3(-64.0f, -10.0f, -64.0f);
            resolved.bounds_max = Vec3(64.0f, 50.0f, 64.0f);
        } else {
            const Vec3& bmin = has_play_bounds ? play_min : auto_min;
            const Vec3& bmax = has_play_bounds ? play_max : auto_max;
            resolved.bounds_min = Vec3(bmin.x - 1.0f, bmin.y - 1.0f, bmin.z - 1.0f);
            resolved.bounds_max = Vec3(bmax.x + 1.0f, bmax.y + 1.0f, bmax.z + 1.0f);
        }
        // Props scattered over an open world stretch the cells until a person no
        // longer fits between two of them. Keep the grid around the authored
        // routes instead, still wide enough to leave them.
        constexpr float kMaxWalkableCell = 4.0f;
        const float open_span = (std::max)(resolved.bounds_max.x - resolved.bounds_min.x,
                                           resolved.bounds_max.z - resolved.bounds_min.z);
        const float npc_span = (std::max)(npc_max.x - npc_min.x, npc_max.z - npc_min.z);
        if (open_span > kMaxWalkableCell * kMaxGridDim && npc_max.x > npc_min.x &&
            npc_span < open_span) {
            const float half = 0.5f * (std::max)(npc_span, static_cast<float>(kMaxGridDim));
            const float cx = 0.5f * (npc_min.x + npc_max.x);
            const float cz = 0.5f * (npc_min.z + npc_max.z);
            resolved.bounds_min.x = cx - half;
            resolved.bounds_max.x = cx + half;
            resolved.bounds_min.z = cz - half;
            resolved.bounds_max.z = cz + half;
        }
    }

    const float span_x = (std::max)(1.0f, resolved.bounds_max.x - resolved.bounds_min.x);
    const float span_z = (std::max)(1.0f, resolved.bounds_max.z - resolved.bounds_min.z);
    const float max_span = (std::max)(span_x, span_z);
    if (max_span / resolved.cell_size > static_cast<float>(kMaxGridDim)) {
        const float requested = resolved.cell_size;
        resolved.cell_size = max_span / static_cast<float>(kMaxGridDim);
        SCENE_LOG_WARN("[NavGrid] cell_size grown from " + std::to_string(requested) + " to " +
                       std::to_string(resolved.cell_size) + " m (span " + std::to_string(max_span) +
                       " m exceeds " + std::to_string(kMaxGridDim) + " cells)");
    }

    const int w = std::clamp(static_cast<int>(std::ceil(span_x / resolved.cell_size)), 1, kMaxGridDim);
    const int d = std::clamp(static_cast<int>(std::ceil(span_z / resolved.cell_size)), 1, kMaxGridDim);

    std::vector<Cell> grid(static_cast<size_t>(w) * static_cast<size_t>(d));
    const float min_normal_y = std::cos(resolved.max_slope_deg * (kPi / 180.0f));
    const float ray_top = resolved.bounds_max.y + 5.0f;
    const float ray_dist = (resolved.bounds_max.y - resolved.bounds_min.y) + 12.0f;
    const float ray_bottom = ray_top - ray_dist;

    // Body handle -> "ignored for navigation" (ignore list, NPC and trigger entities).
    // Untracked bodies (empty source name) are real static colliders and DO block.
    std::unordered_map<std::uint32_t, bool> body_ignored_cache;
    auto bodyIgnored = [&](std::uint32_t handle) -> bool {
        const auto it = body_ignored_cache.find(handle);
        if (it != body_ignored_cache.end()) {
            return it->second;
        }
        bool skip = false;
        const std::string name = scene.rigid_body_system->sourceNameForHandle(handle);
        if (!name.empty()) {
            if (ignored.count(name) > 0) {
                skip = true;
            } else if (const auto* rec = Game::components().find(name)) {
                skip = rec->trigger_volume.enabled || rec->npc_agent.enabled;
            }
        }
        body_ignored_cache.emplace(handle, skip);
        return skip;
    };

    // Collider-geometry headroom test: sphere probes tiling the agent body band
    // [surface + step, surface + agent_height] at the cell centre. Sensors are
    // excluded by overlapSphere itself.
    std::vector<std::uint32_t> overlap_buf;
    const float band_extent = resolved.agent_height - resolved.max_step_height;
    const float probe_r_wanted = (std::max)(resolved.cell_size * 0.5f, 0.12f);
    const int probe_count = (std::max)(1, static_cast<int>(std::ceil(band_extent / (2.0f * probe_r_wanted))));
    const float probe_r = band_extent / (2.0f * static_cast<float>(probe_count));
    auto joltBandClear = [&](float wx, float wz, float floor_y) -> bool {
        const float lo = floor_y + resolved.max_step_height;
        for (int i = 0; i < probe_count; ++i) {
            const float cy = lo + probe_r * (2.0f * static_cast<float>(i) + 1.0f);
            jolt->overlapSphere(Vec3(wx, cy, wz), probe_r, overlap_buf, false);
            for (const std::uint32_t h : overlap_buf) {
                if (!bodyIgnored(h)) {
                    return false;
                }
            }
        }
        return true;
    };

    // Walks a column downward with repeated raycasts and collects every
    // upward-facing, non-ignored surface height (descending order).
    std::vector<float> candidates;
    std::vector<RayTrophiSim::JoltIntegration::JoltBodyHandle> skipped;
    auto collectColumn = [&](float wx, float wz, bool& saw_any_hit) {
        candidates.clear();
        saw_any_hit = false;
        float oy = ray_top;
        float leap = 0.02f;
        // ★ An ignored body (NPC, trigger) must be TRANSPARENT to the column walk,
        // not stepped into. Stepping inside it made every following ray start
        // inside a solid and leap down; an NPC whose box sits 2 cm into the floor
        // carried the leap past the floor top, the floor was never recorded and the
        // cell around every NPC baked blocked (Son Sinyal: a 2 x 2 m hole in the
        // grid that followed the sentry).
        // Keep every ignored piece in this column so adjacent shards cannot
        // alternate as the closest hit and hide the ground underneath.
        skipped.clear();
        for (int it = 0; it < 64 && oy > ray_bottom + 1.0e-3f; ++it) {
            RayTrophiSim::JoltIntegration::RaycastHit hit;
            const Vec3 origin(wx, oy, wz);
            const bool any = jolt->raycastIgnoring(
                origin, Vec3(0.0f, -1.0f, 0.0f), oy - ray_bottom,
                RayTrophiSim::JoltIntegration::kInvalidBody, hit, false, &skipped);
            if (!any) {
                break;
            }
            if (bodyIgnored(hit.body)) {
                skipped.push_back(hit.body);
                continue;
            }
            if (hit.distance < 1.0e-4f && it > 0) {
                // Started inside a body (solid convex): leap further down.
                oy -= leap;
                leap = (std::min)(leap * 2.0f, 0.64f);
                continue;
            }
            saw_any_hit = true;
            leap = 0.02f;
            if (hit.normal.y >= min_normal_y) {
                candidates.push_back(hit.point.y);
            }
            oy = hit.point.y - leap;
        }
    };

    // Edit-mode fallback: mesh AABB obstacle test. Large (possibly hollow)
    // meshes are tested by their triangles instead of their whole AABB.
    auto meshBlocks = [&](float wx, float wz, int cx, int cz, float floor_y) -> bool {
        const float band_lo = floor_y + resolved.max_step_height;
        const float band_hi = floor_y + resolved.agent_height;
        for (auto& m : meshes) {
            if (wx < m.min_pt.x || wx > m.max_pt.x || wz < m.min_pt.z || wz > m.max_pt.z) {
                continue;
            }
            if (!(m.max_pt.y > band_lo && m.min_pt.y < band_hi)) {
                continue;
            }
            if (!m.large) {
                return true;
            }
            if (!m.buckets_built) {
                buildTriangleBuckets(m, resolved.bounds_min, resolved.cell_size, w, d, resolved.agent_radius);
            }
            const auto& bucket = m.buckets[static_cast<size_t>(cz) * static_cast<size_t>(w) + static_cast<size_t>(cx)];
            for (const std::uint32_t f : bucket) {
                if (m.tri_max_y[f] > band_lo && m.tri_min_y[f] < band_hi) {
                    return true;
                }
            }
        }
        return false;
    };

    for (int cz = 0; cz < d; ++cz) {
        const float wz = resolved.bounds_min.z + (static_cast<float>(cz) + 0.5f) * resolved.cell_size;
        for (int cx = 0; cx < w; ++cx) {
            const float wx = resolved.bounds_min.x + (static_cast<float>(cx) + 0.5f) * resolved.cell_size;
            Cell& cell = grid[static_cast<size_t>(cz) * static_cast<size_t>(w) + static_cast<size_t>(cx)];

            bool got_surface = false;
            bool decided = false; // terrain owns this column (walkable or blocked by an obstacle)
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
                        decided = true;
                        const bool clear = jolt ? joltBandClear(wx, wz, sample.height)
                                                : !meshBlocks(wx, wz, cx, cz, sample.height);
                        if (clear) {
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

            bool jolt_saw_hit = false;
            if (!decided && jolt) {
                collectColumn(wx, wz, jolt_saw_hit);
                // Lowest upward-facing surface with headroom. After a failed
                // candidate, only a surface a full two agent heights higher is
                // considered (separate storey); closer ones are tops of the
                // very obstacle that blocked the floor (crates, cupboards).
                float failed_y = std::numeric_limits<float>::lowest();
                for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
                    const float y = *it;
                    if (y < failed_y + 2.0f * resolved.agent_height) {
                        continue;
                    }
                    if (joltBandClear(wx, wz, y)) {
                        got_surface = true;
                        surface_y = y;
                        break;
                    }
                    failed_y = y;
                }
            }

            // Mesh-AABB path: Edit mode (no Jolt world) or a column with no
            // collider at all (visual-only meshes).
            if (!decided && !got_surface && (!jolt || !jolt_saw_hit)) {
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
                if (has_floor && !meshBlocks(wx, wz, cx, cz, best_floor_y)) {
                    got_surface = true;
                    surface_y = best_floor_y;
                }
            }

            cell.height = surface_y;
            cell.walkable = got_surface;
            cell.cost = surface_cost;
        }
    }

    // Dilate obstacles by the true agent clearance: ceil(radius / cell) cells.
    const int dilate = (std::max)(0, static_cast<int>(std::ceil(resolved.agent_radius / resolved.cell_size - 1.0e-4f)));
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
    regional_tiles_.clear();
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

    const size_t total = static_cast<size_t>(width_) * static_cast<size_t>(depth_);
    if (astar_seen_.size() != total) {
        astar_seen_.assign(total, 0);
        astar_closed_.assign(total, 0);
        astar_g_.assign(total, 0.0f);
        astar_came_from_.assign(total, -1);
        astar_gen_ = 0;
    }
    ++astar_gen_;
    if (astar_gen_ == 0) {
        std::fill(astar_seen_.begin(), astar_seen_.end(), 0);
        std::fill(astar_closed_.begin(), astar_closed_.end(), 0);
        astar_gen_ = 1;
    }
    const std::uint32_t gen = astar_gen_;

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

    astar_seen_[start_idx] = gen;
    astar_g_[start_idx] = 0.0f;
    astar_came_from_[start_idx] = -1;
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
        if (astar_closed_[cur.idx] == gen) {
            continue;
        }
        astar_closed_[cur.idx] = gen;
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
            if (astar_closed_[nidx] == gen) {
                continue;
            }
            const float tentative =
                astar_g_[cur.idx] + kStepCost[dir] * static_cast<float>(cells_[nidx].cost);
            if (astar_seen_[nidx] != gen || tentative < astar_g_[nidx]) {
                astar_seen_[nidx] = gen;
                astar_came_from_[nidx] = cur.idx;
                astar_g_[nidx] = tentative;
                open.push(OpenNode{tentative + heuristic(nx, nz, goal_x, goal_z), nidx});
            }
        }
    }

    if (!reached) {
        error = "path_not_found";
        return false;
    }

    std::vector<std::pair<int, int>> raw_cells;
    for (int idx = goal_idx; idx >= 0; idx = astar_came_from_[idx]) {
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

bool NavigationGrid::findLocalFinePath(const SceneData& scene,
                                       const Vec3& start,
                                       const Vec3& goal,
                                       std::vector<Vec3>& out_path,
                                       std::string& error) {
    out_path.clear();
    // Quantize the tile center to an 8 m grid and bake a 16 m x 16 m fine sub-grid (0.25 m cells = 64x64).
    constexpr float kTileQuantize = 8.0f;
    constexpr float kTileHalfSpan = 8.0f;
    constexpr float kFineCellSize = 0.25f;
    constexpr size_t kMaxRegionalTiles = 32;

    const float dx = goal.x - start.x;
    const float dz = goal.z - start.z;
    const float dist = std::hypot(dx, dz);
    // Clamp local target into the fine tile if the final goal is far away.
    Vec3 local_goal = goal;
    if (dist > kTileHalfSpan - 1.0f && dist > 1e-3f) {
        const float clamped = kTileHalfSpan - 1.0f;
        local_goal = Vec3(start.x + (dx / dist) * clamped, goal.y, start.z + (dz / dist) * clamped);
    }

    const float mid_x = 0.5f * (start.x + local_goal.x);
    const float mid_z = 0.5f * (start.z + local_goal.z);
    const std::int32_t qx = static_cast<std::int32_t>(std::floor(mid_x / kTileQuantize));
    const std::int32_t qz = static_cast<std::int32_t>(std::floor(mid_z / kTileQuantize));
    const std::int64_t key =
        (static_cast<std::int64_t>(qx) << 32) | (static_cast<std::uint32_t>(qz));

    ++regional_use_clock_;
    NavigationGrid* tile_grid = nullptr;
    for (auto& tile : regional_tiles_) {
        if (tile.key == key && tile.grid && tile.grid->isBaked()) {
            tile.last_use = regional_use_clock_;
            tile_grid = tile.grid.get();
            break;
        }
    }

    if (!tile_grid) {
        // One synchronous tile bake per agent tick across all NPCs; the rest ask again.
        if (!fine_bake_allowed_) {
            error = "fine nav tile bake deferred to keep frame time bounded";
            return false;
        }
        fine_bake_allowed_ = false;
        const float cx = (static_cast<float>(qx) + 0.5f) * kTileQuantize;
        const float cz = (static_cast<float>(qz) + 0.5f) * kTileQuantize;
        const float base_y = (std::min)(start.y, local_goal.y);
        const float top_y = (std::max)(start.y, local_goal.y);

        NavGridConfig fine_cfg = config_;
        fine_cfg.cell_size = kFineCellSize;
        fine_cfg.bounds_min = Vec3(cx - kTileHalfSpan, base_y - 3.0f, cz - kTileHalfSpan);
        fine_cfg.bounds_max = Vec3(cx + kTileHalfSpan, top_y + 5.0f, cz + kTileHalfSpan);

        auto fresh = std::make_unique<NavigationGrid>();
        std::string bake_err;
        if (!fresh->bake(scene, fine_cfg, bake_err)) {
            error = bake_err;
            return false;
        }
        if (regional_tiles_.size() >= kMaxRegionalTiles) {
            auto lru = std::min_element(
                regional_tiles_.begin(),
                regional_tiles_.end(),
                [](const RegionalTile& a, const RegionalTile& b) {
                    return a.last_use < b.last_use;
                });
            lru->key = key;
            lru->last_use = regional_use_clock_;
            lru->grid = std::move(fresh);
            tile_grid = lru->grid.get();
        } else {
            RegionalTile entry;
            entry.key = key;
            entry.last_use = regional_use_clock_;
            entry.grid = std::move(fresh);
            tile_grid = entry.grid.get();
            regional_tiles_.push_back(std::move(entry));
        }
    }

    return tile_grid->findPath(start, local_goal, out_path, error);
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
        {"regional_tiles", regional_tiles_.size()},
        {"bounds_min", {config_.bounds_min.x, config_.bounds_min.y, config_.bounds_min.z}},
        {"bounds_max", {config_.bounds_max.x, config_.bounds_max.y, config_.bounds_max.z}}
    };
}

NavigationGrid& navigation() {
    static NavigationGrid instance;
    return instance;
}

} // namespace Game
