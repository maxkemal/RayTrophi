#include "Water/WaterRiverFlowBake.h"

#include "InstanceManager.h"
#include "Water/WaterWorld.h"
#include "WaterSceneGround.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

namespace Water {

using namespace ground;

namespace {

constexpr double kQuietSeconds = 0.35;
constexpr double kCheckIntervalSeconds = 0.25;
// Bed deeper than this under the surface is as good as none.
constexpr float kDeepestMeters = 40.0f;
// An open mesh (a scanned rock without a bottom, a bank slab) counts as a wall
// only when its surface is this close above the water: a canopy is not a rock.
constexpr float kOpenMeshBandMeters = 6.0f;

RiverFlowGridOptions gridOptions(const WaterWorld& world) {
    RiverFlowGridOptions o;
    switch (world.cascadeConfig().qualityTier) {
        case WaterQualityTier::CinematicRT:
            o.targetCellMeters = 0.18f; o.maxRows = 4096; o.maxCols = 96; break;
        case WaterQualityTier::GameRaster:
            break;
        case WaterQualityTier::Mobile:
            o.targetCellMeters = 0.6f; o.maxRows = 1024; o.maxCols = 32; o.minCols = 16; break;
    }
    return o;
}

// The river's nodes bucketed by XZ, so a triangle finds the ones under it
// although the grid bends with the river.
struct NodeBuckets {
    float minX = 0.0f, minZ = 0.0f, maxX = 0.0f, maxZ = 0.0f, minY = 0.0f, maxY = 0.0f;
    float cell = 1.0f;
    int nx = 1, nz = 1;
    std::vector<uint32_t> start, node;
    std::vector<float> x, y, z;

    explicit NodeBuckets(const RiverFlowGrid& g) {
        const size_t n = g.count();
        x.resize(n); y.resize(n); z.resize(n);
        minX = minZ = minY = std::numeric_limits<float>::max();
        maxX = maxZ = maxY = -minX;
        for (uint32_t r = 0; r < g.rows; ++r) {
            for (uint32_t c = 0; c < g.cols; ++c) {
                const size_t i = g.index(r, c);
                const Vec3 p = g.position(r, c);
                // Off the round numbers modelled edges like: a node exactly on
                // a shared edge would be counted by both triangles.
                x[i] = p.x + 0.00137f; y[i] = p.y; z[i] = p.z + 0.00093f;
                minX = (std::min)(minX, x[i]); maxX = (std::max)(maxX, x[i]);
                minZ = (std::min)(minZ, z[i]); maxZ = (std::max)(maxZ, z[i]);
                minY = (std::min)(minY, y[i]); maxY = (std::max)(maxY, y[i]);
            }
        }
        cell = (std::max)(1.0f, (std::max)(maxX - minX, maxZ - minZ) / 1024.0f);
        nx = static_cast<int>((maxX - minX) / cell) + 1;
        nz = static_cast<int>((maxZ - minZ) / cell) + 1;
        std::vector<uint32_t> bucket(n);
        start.assign(static_cast<size_t>(nx) * nz + 1u, 0u);
        for (size_t i = 0; i < n; ++i) {
            bucket[i] = static_cast<uint32_t>(static_cast<int>((z[i] - minZ) / cell) * nx +
                                              static_cast<int>((x[i] - minX) / cell));
            ++start[bucket[i] + 1u];
        }
        for (size_t b = 1; b < start.size(); ++b) start[b] += start[b - 1u];
        std::vector<uint32_t> cursor(start.begin(), start.end() - 1);
        node.resize(n);
        for (size_t i = 0; i < n; ++i) node[cursor[bucket[i]]++] = static_cast<uint32_t>(i);
    }

    bool overlaps(float loX, float hiX, float loZ, float hiZ) const {
        return hiX >= minX && loX <= maxX && hiZ >= minZ && loZ <= maxZ;
    }

    template <typename Fn>
    void forEachUnder(const Vec3* p, Fn&& fn) const {
        const float loX = (std::min)({p[0].x, p[1].x, p[2].x}), hiX = (std::max)({p[0].x, p[1].x, p[2].x});
        const float loZ = (std::min)({p[0].z, p[1].z, p[2].z}), hiZ = (std::max)({p[0].z, p[1].z, p[2].z});
        if (!overlaps(loX, hiX, loZ, hiZ)) return;
        const float e1x = p[1].x - p[0].x, e1z = p[1].z - p[0].z;
        const float e2x = p[2].x - p[0].x, e2z = p[2].z - p[0].z;
        const float area = e1x * e2z - e2x * e1z;
        if (std::fabs(area) < 1e-12f) return;
        const float inv = 1.0f / area;
        const int bx0 = std::clamp(static_cast<int>((loX - minX) / cell), 0, nx - 1);
        const int bx1 = std::clamp(static_cast<int>((hiX - minX) / cell), 0, nx - 1);
        const int bz0 = std::clamp(static_cast<int>((loZ - minZ) / cell), 0, nz - 1);
        const int bz1 = std::clamp(static_cast<int>((hiZ - minZ) / cell), 0, nz - 1);
        for (int bz = bz0; bz <= bz1; ++bz) {
            for (int bx = bx0; bx <= bx1; ++bx) {
                const size_t b = static_cast<size_t>(bz) * nx + bx;
                for (uint32_t k = start[b]; k < start[b + 1u]; ++k) {
                    const uint32_t i = node[k];
                    const float px = x[i] - p[0].x, pz = z[i] - p[0].z;
                    const float b1 = (px * e2z - e2x * pz) * inv;
                    const float b2 = (e1x * pz - px * e1z) * inv;
                    if (b1 < 0.0f || b2 < 0.0f || b1 + b2 > 1.0f) continue;
                    fn(i, p[0].y + b1 * (p[1].y - p[0].y) + b2 * (p[2].y - p[0].y));
                }
            }
        }
    }
};

// One closed or open object at a time: a node is inside it at the water plane
// when an odd number of its surfaces lie above (a bridge deck has two, a rock
// standing in the bed one).
class GroundReader {
public:
    GroundReader(const NodeBuckets& nodes, RiverGround& out)
        : nodes_(nodes), out_(out), above_(nodes.x.size(), 0), below_(nodes.x.size(), 0),
          nearest_(nodes.x.size(), 0.0f) {}

    void begin() { touched_.clear(); minY_ = std::numeric_limits<float>::max(); }
    void vertexY(float y) { minY_ = (std::min)(minY_, y); }
    void triangle(const Vec3* p) {
        nodes_.forEachUnder(p, [&](uint32_t i, float y) {
            if (!above_[i] && !below_[i]) {
                touched_.push_back(i);
                nearest_[i] = std::numeric_limits<float>::max();
            }
            const float water = nodes_.y[i];
            if (y > water) {
                if (above_[i] < 255) ++above_[i];
                nearest_[i] = (std::min)(nearest_[i], y);
            } else {
                below_[i] = 1;
                if (y > water - kDeepestMeters) out_.bed[i] = (std::max)(out_.bed[i], y);
            }
        });
    }
    void end() {
        for (uint32_t i : touched_) {
            const bool odd = (above_[i] & 1u) != 0u;
            const float water = nodes_.y[i];
            const bool open = minY_ < water && nearest_[i] < water + kOpenMeshBandMeters;
            if (odd && (below_[i] || open)) out_.solid[i] = 1;
            above_[i] = below_[i] = 0;
        }
    }

private:
    const NodeBuckets& nodes_;
    RiverGround& out_;
    std::vector<uint8_t> above_, below_;
    std::vector<float> nearest_;
    std::vector<uint32_t> touched_;
    float minY_ = 0.0f;
};

// Scattered objects that stand still: rocks. Foliage (wind), particle bridges
// and point spheres are not ground.
bool isGroundGroup(const InstanceGroup& g) {
    return !g.transient && !g.point_sphere_mode && !g.wind_settings.enabled && !g.instances.empty();
}

template <typename Fn>
void forEachSourceTriangle(const ScatterSource& src, const Matrix4x4& toWorld, std::vector<Vec3>& scratch, Fn&& fn) {
    for (const auto& mesh : src.flat_meshes) {
        if (!mesh || !mesh->geometry) continue;
        const auto& geo = *mesh->geometry;
        const Vec3* pos = geo.get_positions_orig();
        const size_t vcount = geo.get_positions_orig_count();
        if (!pos || vcount == 0) continue;
        const Matrix4x4 m = mesh->transform ? toWorld * mesh->transform->getFinal() : toWorld;
        scratch.resize(vcount);
        for (size_t v = 0; v < vcount; ++v) scratch[v] = m.transform_point(pos[v]);
        const bool indexed = !geo.indices.empty();
        const size_t tris = (indexed ? geo.indices.size() : vcount) / 3u;
        for (size_t f = 0; f < tris; ++f) {
            Vec3 p[3];
            bool ok = true;
            for (size_t k = 0; k < 3u; ++k) {
                const size_t vi = indexed ? static_cast<size_t>(geo.indices[3u * f + k]) : 3u * f + k;
                if (vi >= vcount) { ok = false; break; }
                p[k] = scratch[vi];
            }
            if (ok) fn(p);
        }
    }
}

std::shared_ptr<const RiverFlowField> bakeOne(const SceneData& scene, const RiverCurve& curve,
                                              const RiverFlowGridOptions& options,
                                              const RiverFlowField* previous) {
    const auto t0 = std::chrono::steady_clock::now();
    const RiverFlowGrid grid = makeRiverFlowGrid(curve, options);
    if (grid.count() == 0) return nullptr;
    RiverGround ground;
    ground.bed.assign(grid.count(), kRiverNoGround);
    ground.solid.assign(grid.count(), 0);
    const NodeBuckets nodes(grid);
    RiverFlowStats read;

    const std::vector<TerrainSampler> terrains = staticTerrains(scene);
    for (const TerrainSampler& t : terrains) {
        bool any = false;
        for (size_t i = 0; i < nodes.x.size(); ++i) {
            float y = 0.0f;
            if (!t.height(nodes.x[i], nodes.z[i], y)) continue;
            any = true;
            if (y > nodes.y[i]) {
                ground.solid[i] = 1;
            } else if (y > nodes.y[i] - kDeepestMeters) {
                ground.bed[i] = (std::max)(ground.bed[i], y);
            }
        }
        read.terrainsRead += any ? 1u : 0u;
    }

    GroundReader reader(nodes, ground);
    std::vector<Vec3> scratch;
    const float yLo = nodes.minY - kDeepestMeters, yHi = std::numeric_limits<float>::max();
    forEachStaticMesh(scene, nullptr, [&](const TriangleMesh& mesh) {
        if (isTerrainMesh(terrains, mesh)) return;
        reader.begin();
        bool any = false;
        forEachWorldTriangle(mesh, yLo, yHi, scratch, [&](const Vec3* p) {
            if (!any) {
                any = true;
                for (const Vec3& v : scratch) reader.vertexY(v.y);
            }
            reader.triangle(p);
        });
        reader.end();
        read.meshesRead += any ? 1u : 0u;
    });
    for (const InstanceGroup& group : InstanceManager::getInstance().getGroups()) {
        if (!isGroundGroup(group)) continue;
        for (const InstanceTransform& inst : group.instances) {
            if (inst.source_index < 0 || static_cast<size_t>(inst.source_index) >= group.sources.size()) continue;
            const ScatterSource& src = group.sources[static_cast<size_t>(inst.source_index)];
            if (!src.has_local_bbox) continue;
            // Cheap reject: a sphere around the source box at the instance.
            const Vec3 e = src.local_bbox.max - src.local_bbox.min;
            const float s = (std::max)({std::fabs(inst.scale.x), std::fabs(inst.scale.y), std::fabs(inst.scale.z)});
            const float rad = std::sqrt(e.x * e.x + e.y * e.y + e.z * e.z) * s;
            if (!nodes.overlaps(inst.position.x - rad, inst.position.x + rad, inst.position.z - rad, inst.position.z + rad) ||
                inst.position.y + rad < nodes.minY || inst.position.y - rad > nodes.maxY) {
                continue;
            }
            const Matrix4x4 toWorld = inst.toMatrix() * Matrix4x4::translation(-src.mesh_center);
            reader.begin();
            forEachSourceTriangle(src, toWorld, scratch, [&](const Vec3* p) {
                for (int k = 0; k < 3; ++k) reader.vertexY(p[k].y);
                reader.triangle(p);
            });
            reader.end();
            ++read.instancesRead;
        }
    }

    const uint64_t groundHash = riverGroundHash(grid, ground);
    if (previous && previous->valid() && previous->curveHash == curve.hash && previous->groundHash == groundHash) {
        return nullptr; // nothing that matters to this river moved
    }
    auto field = std::make_shared<RiverFlowField>(solveRiverFlow(curve, grid, ground));
    field->stats.meshesRead = read.meshesRead;
    field->stats.instancesRead = read.instancesRead;
    field->stats.terrainsRead = read.terrainsRead;
    if (field->stats.groundNodes == 0 && field->stats.solidNodes == 0 && field->stats.lastIssue.empty()) {
        field->stats.lastIssue = "no static ground under this river: authored depth used";
    }
    field->stats.milliseconds = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    if (field->stats.milliseconds > 250.0) {
        std::fprintf(stderr, "[Water] river flow bake took %.0f ms (%ux%u nodes, %u sweeps)\n",
                     field->stats.milliseconds, field->stats.rows, field->stats.cols, field->stats.sweeps);
    }
    return field;
}

} // namespace

uint32_t bakeRiverFlowFromScene(const SceneData& scene, bool force) {
    const WaterWorld& world = WaterWorld::global();
    const std::shared_ptr<const RiverCurveTable> curves = acquireRiverCurves(world);
    const RiverFlowGridOptions options = gridOptions(world);
    RiverFlowRegistry& reg = RiverFlowRegistry::global();
    std::vector<uint64_t> alive;
    uint32_t ready = 0;
    for (const auto& curve : curves->curves) {
        alive.push_back(curve->bodyId);
        const std::shared_ptr<const RiverFlowField> old = reg.find(curve->bodyId);
        if (auto fresh = bakeOne(scene, *curve, options, force ? nullptr : old.get())) {
            reg.publish(std::move(fresh));
        }
        ready += reg.findFor(*curve) ? 1u : 0u;
    }
    reg.retain(alive);
    return ready;
}

void serviceRiverFlowBake(const SceneData& scene, double nowSeconds, bool sceneLoading) {
    static uint64_t lastKey = 0;
    static bool haveKey = false;
    static double pendingSince = -1.0;
    static double lastCheck = -1e30;
    if (sceneLoading) return;
    const WaterWorld& world = WaterWorld::global();
    if (nowSeconds - lastCheck >= kCheckIntervalSeconds) {
        lastCheck = nowSeconds;
        const std::shared_ptr<const RiverCurveTable> curves = acquireRiverCurves(world);
        if (curves->curves.empty()) {
            RiverFlowRegistry::global().retain({});
            haveKey = false;
            pendingSince = -1.0;
            return;
        }
        uint64_t key = mix64(staticGroundKey(scene), static_cast<uint64_t>(world.cascadeConfig().qualityTier));
        for (const auto& c : curves->curves) {
            key = mix64(key, c->bodyId);
            key = mix64(key, c->hash);
        }
        for (const InstanceGroup& g : InstanceManager::getInstance().getGroups()) {
            if (!isGroundGroup(g)) continue;
            key = mix64(key, static_cast<uint64_t>(static_cast<uint32_t>(g.id)));
            key = mix64(key, g.transform_revision);
            key = mix64(key, g.instances.size());
        }
        if (!haveKey || key != lastKey) {
            haveKey = true;
            lastKey = key;
            pendingSince = nowSeconds;
        }
    }
    if (pendingSince >= 0.0 && nowSeconds - pendingSince >= kQuietSeconds) {
        pendingSince = -1.0;
        bakeRiverFlowFromScene(scene, false);
    }
}

} // namespace Water
