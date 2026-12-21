#include "Water/WaterShoreBake.h"

#include "Game/GameComponents.h"
#include "Matrix4x4.h"
#include "RigidBodySystem.h"
#include "TerrainManager.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "Water/WaterInteractionQueue.h"
#include "Water/WaterShoreField.h"
#include "Water/WaterSpectrum.h"
#include "Water/WaterTypes.h"
#include "Water/WaterWorld.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace Water {

namespace {

// Surface points up to kShoreBandAboveMeters above the still water are the
// ground (a rock breaking the surface, the beach the swash climbs). Higher
// ones (a cliff top, a bridge deck) mark "land at least that high" only where
// nothing lower lies under them - a deck over a sea bed stays water.
constexpr float kBandAboveMeters = kShoreBandAboveMeters;
// Sea bed deeper than this is "deep": no shoaling, no foam, not worth scanning.
constexpr float kDeepestMeters = 40.0f;
// Grid limits. 1024^2 nodes = 0.25 m cells over a 256 m shore, 4 m over 4 km.
constexpr uint32_t kMaxNodes = 1024u;
constexpr float kMinCellMeters = 0.25f;
constexpr float kMaxSpanMeters = 4096.0f;
// Distance range of the SDF (and the margin around the shoreline for an ocean).
constexpr float kMaxDistanceMeters = 40.0f;
// Quiet period before a changed scene is re-baked.
constexpr double kQuietSeconds = 0.35;
constexpr double kCheckIntervalSeconds = 0.25;

std::mutex g_statsMutex;
WaterShoreBakeStats g_stats;
std::atomic<bool> g_forceRequested{false};

const WaterBody* primaryShoreBody(const WaterWorld& world) {
    for (const WaterBody& b : world.bodies()) {
        if (b.enabled && (b.kind == WaterBodyKind::Ocean || b.kind == WaterBodyKind::Lake)) {
            return &b;
        }
    }
    return nullptr;
}

bool bodyIsFinite(const WaterBody& b) {
    return b.kind == WaterBodyKind::Lake && !b.isInfinite;
}

uint64_t mix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

uint64_t floatBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Names of meshes that move on their own: dynamic / kinematic rigid bodies.
std::unordered_set<std::string> movingSources(const SceneData& scene) {
    std::unordered_set<std::string> out;
    for (const auto& rb : scene.rigid_bodies) {
        if (!rb.enabled || rb.source_name.empty()) continue;
        if (rb.dynamic || rb.motion_type != RayTrophiSim::RigidBodyMotionType::Static) {
            out.insert(rb.source_name);
        }
    }
    return out;
}

// The static meshes the bake reads (same filter for the change key, so a
// falling crate neither bakes into the shore nor re-bakes it every frame).
template <typename Fn>
void forEachShoreMesh(const SceneData& scene, uint32_t* skipped, Fn&& fn) {
    const std::unordered_set<std::string> moving = movingSources(scene);
    for (const auto& obj : scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj);
        if (!mesh || !mesh->geometry) continue;
        bool skip = !mesh->visible;
        if (!skip && !mesh->nodeName.empty()) {
            if (moving.count(mesh->nodeName) > 0) {
                skip = true;
            } else if (const auto* rec = Game::components().find(mesh->nodeName)) {
                skip = rec->trigger_volume.enabled || rec->npc_agent.enabled;
            }
        }
        if (skip) {
            if (skipped) ++*skipped;
            continue;
        }
        fn(*mesh);
    }
}

// A terrain is read from its HEIGHTMAP, not its triangles: the mesh of a
// 1k terrain is ~2M triangles (460 ms measured in a test scene, 2026-12-21),
// the heightmap answers one node with one bilinear lookup.
struct TerrainSampler {
    const Heightmap* hm = nullptr;
    const TriangleMesh* mesh = nullptr;
    Matrix4x4 fwd = Matrix4x4::identity();
    Matrix4x4 inv = Matrix4x4::identity();

    // World Y at world (x, z); false outside this terrain.
    bool height(float x, float z, float& outY) const {
        const Vec4 l = inv.multiplyVector(Vec4(x, 0.0f, z, 1.0f));
        if (l.x < 0.0f || l.z < 0.0f || l.x > hm->scale_xz || l.z > hm->scale_xz) return false;
        const float gx = l.x / hm->scale_xz * static_cast<float>(hm->width - 1);
        const float gz = l.z / hm->scale_xz * static_cast<float>(hm->height - 1);
        const int x0 = (std::min)(static_cast<int>(gx), hm->width - 1);
        const int z0 = (std::min)(static_cast<int>(gz), hm->height - 1);
        const int x1 = (std::min)(x0 + 1, hm->width - 1);
        const int z1 = (std::min)(z0 + 1, hm->height - 1);
        const float fx = gx - static_cast<float>(x0), fz = gz - static_cast<float>(z0);
        const float* d = hm->data.data();
        const float h0 = d[z0 * hm->width + x0] * (1.0f - fx) + d[z0 * hm->width + x1] * fx;
        const float h1 = d[z1 * hm->width + x0] * (1.0f - fx) + d[z1 * hm->width + x1] * fx;
        const float ly = (h0 * (1.0f - fz) + h1 * fz) * hm->scale_y;
        outY = fwd.multiplyVector(Vec4(l.x, ly, l.z, 1.0f)).y;
        return true;
    }
    // World position of heightmap cell (i, j).
    Vec3 cellWorld(int i, int j) const {
        const float lx = static_cast<float>(i) / static_cast<float>(hm->width - 1) * hm->scale_xz;
        const float lz = static_cast<float>(j) / static_cast<float>(hm->height - 1) * hm->scale_xz;
        const float ly = hm->data[static_cast<size_t>(j) * hm->width + i] * hm->scale_y;
        const Vec4 w = fwd.multiplyVector(Vec4(lx, ly, lz, 1.0f));
        return Vec3(w.x, w.y, w.z);
    }
};

// Terrains whose mesh is in the scene and passes the shore filter.
std::vector<TerrainSampler> shoreTerrains(const SceneData& scene) {
    std::vector<TerrainSampler> out;
    std::unordered_set<const TriangleMesh*> inScene;
    forEachShoreMesh(scene, nullptr, [&](const TriangleMesh& mesh) { inScene.insert(&mesh); });
    for (TerrainObject& t : TerrainManager::getInstance().getTerrains()) {
        if (!t.flatMesh || inScene.count(t.flatMesh.get()) == 0) continue;
        const Heightmap& hm = t.heightmap;
        if (hm.width < 2 || hm.height < 2 ||
            hm.data.size() < static_cast<size_t>(hm.width) * static_cast<size_t>(hm.height)) {
            continue;
        }
        TerrainSampler ts;
        ts.hm = &hm;
        ts.mesh = t.flatMesh.get();
        if (t.transform) {
            ts.fwd = t.transform->getFinal();
            ts.inv = ts.fwd.inverse();
        }
        out.push_back(ts);
    }
    return out;
}

bool isTerrainMesh(const std::vector<TerrainSampler>& terrains, const TriangleMesh& mesh) {
    for (const TerrainSampler& t : terrains) {
        if (t.mesh == &mesh) return true;
    }
    return false;
}

// World-space triangles of a mesh, skipping the mesh entirely when its world
// Y range misses [yLo, yHi]. Vertices are transformed ONCE per mesh (an
// indexed terrain shares each vertex between ~6 triangles).
template <typename Fn>
void forEachWorldTriangle(const TriangleMesh& mesh, float yLo, float yHi,
                          std::vector<Vec3>& scratch, Fn&& fn) {
    const auto& geo = *mesh.geometry;
    const size_t vcount = geo.get_positions_orig_count();
    const Vec3* pos = geo.get_positions_orig();
    if (!pos || vcount == 0) return;
    const Matrix4x4 world = mesh.transform ? mesh.transform->getFinal() : Matrix4x4::identity();
    scratch.resize(vcount);
    float lo = std::numeric_limits<float>::max(), hi = -lo;
    for (size_t v = 0; v < vcount; ++v) {
        scratch[v] = world.transform_point(pos[v]);
        lo = (std::min)(lo, scratch[v].y);
        hi = (std::max)(hi, scratch[v].y);
    }
    if (hi < yLo || lo > yHi) return;
    // Triangles are ALWAYS read through indices (sequential meshes carry
    // indices[i] == i); a mesh without them is sequential triples.
    const bool indexed = !geo.indices.empty();
    const size_t triCount = indexed ? geo.indices.size() / 3 : vcount / 3;
    for (size_t f = 0; f < triCount; ++f) {
        Vec3 p[3];
        bool ok = true;
        for (int k = 0; k < 3; ++k) {
            const size_t vi = indexed ? static_cast<size_t>(geo.indices[3 * f + k]) : 3 * f + static_cast<size_t>(k);
            if (vi >= vcount) { ok = false; break; }
            p[k] = scratch[vi];
        }
        if (ok) fn(p);
    }
}

// Segment where the triangle crosses the plane y = level (false if it does not).
bool planeCrossing(const Vec3* p, float level, Vec3& a, Vec3& b) {
    Vec3 pts[3];
    int n = 0;
    for (int e = 0; e < 3 && n < 3; ++e) {
        const Vec3& u = p[e];
        const Vec3& v = p[(e + 1) % 3];
        const float du = u.y - level;
        const float dv = v.y - level;
        if ((du <= 0.0f && dv > 0.0f) || (du > 0.0f && dv <= 0.0f)) {
            const float t = du / (du - dv);
            pts[n++] = Vec3(u.x + (v.x - u.x) * t, level, u.z + (v.z - u.z) * t);
        }
    }
    if (n < 2) return false;
    a = pts[0];
    b = pts[1];
    return true;
}

void publishStats(const WaterShoreBakeStats& st) {
    std::lock_guard<std::mutex> lock(g_statsMutex);
    g_stats = st;
}

} // namespace

bool bakeShoreFieldFromScene(const SceneData& scene) {
    const auto t0 = std::chrono::steady_clock::now();
    WaterShoreBakeStats st;
    {
        std::lock_guard<std::mutex> lock(g_statsMutex);
        st.bakes = g_stats.bakes;
    }
    ++st.bakes;
    WaterInteractionQueue& iq = WaterInteractionQueue::global();
    auto finish = [&](bool hasField) {
        st.hasField = hasField;
        st.fieldVersion = iq.shoreFieldVersion();
        st.milliseconds = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        publishStats(st);
        return hasField;
    };

    const WaterWorld& world = WaterWorld::global();
    const WaterBody* body = primaryShoreBody(world);
    if (!body) {
        iq.clearShoreField();
        st.lastIssue = "no enabled ocean or lake";
        return finish(false);
    }
    st.bodyId = body->id;
    const float waterY = body->elevation;
    st.waterElevation = waterY;
    const float bandTop = waterY + kBandAboveMeters;
    const float deepest = waterY - (std::max)(kDeepestMeters, body->defaultDepth);
    const bool finite = bodyIsFinite(*body);
    const std::vector<TerrainSampler> terrains = shoreTerrains(scene);
    st.terrainsSampled = static_cast<uint32_t>(terrains.size());

    // ── Pass 1: region. A finite lake bakes its own box; an ocean bakes around
    //    wherever geometry crosses its plane (plus the SDF range).
    float minX = std::numeric_limits<float>::max(), minZ = minX;
    float maxX = -std::numeric_limits<float>::max(), maxZ = maxX;
    if (finite) {
        minX = body->boundsMin.x; minZ = body->boundsMin.z;
        maxX = body->boundsMax.x; maxZ = body->boundsMax.z;
    } else {
        bool any = false;
        // Terrains: every heightmap edge whose ends straddle the water plane.
        for (const TerrainSampler& t : terrains) {
            const Heightmap& hm = *t.hm;
            for (int j = 0; j < hm.height; ++j) {
                for (int i = 0; i < hm.width; ++i) {
                    const Vec3 a = t.cellWorld(i, j);
                    const bool aWet = a.y <= waterY;
                    bool crosses = false;
                    if (i + 1 < hm.width) crosses |= (t.cellWorld(i + 1, j).y <= waterY) != aWet;
                    if (!crosses && j + 1 < hm.height) crosses |= (t.cellWorld(i, j + 1).y <= waterY) != aWet;
                    if (!crosses) continue;
                    any = true;
                    minX = (std::min)(minX, a.x); maxX = (std::max)(maxX, a.x);
                    minZ = (std::min)(minZ, a.z); maxZ = (std::max)(maxZ, a.z);
                }
            }
        }
        std::vector<Vec3> scratch;
        forEachShoreMesh(scene, nullptr, [&](const TriangleMesh& mesh) {
            if (isTerrainMesh(terrains, mesh)) return;
            forEachWorldTriangle(mesh, waterY, waterY, scratch, [&](const Vec3* p) {
                Vec3 a, b;
                if (!planeCrossing(p, waterY, a, b)) return;
                any = true;
                minX = (std::min)({minX, a.x, b.x}); maxX = (std::max)({maxX, a.x, b.x});
                minZ = (std::min)({minZ, a.z, b.z}); maxZ = (std::max)({maxZ, a.z, b.z});
            });
        });
        if (!any) {
            iq.clearShoreField();
            st.lastIssue = "no static geometry crosses the water plane (open sea, no shore)";
            return finish(false);
        }
        minX -= kMaxDistanceMeters; minZ -= kMaxDistanceMeters;
        maxX += kMaxDistanceMeters; maxZ += kMaxDistanceMeters;
    }
    float spanX = maxX - minX;
    float spanZ = maxZ - minZ;
    if (!(spanX > 0.0f) || !(spanZ > 0.0f)) {
        iq.clearShoreField();
        st.lastIssue = "empty bake region";
        return finish(false);
    }
    if (spanX > kMaxSpanMeters || spanZ > kMaxSpanMeters) {
        // Keep the centre; the far shoreline gets no field (reported).
        st.regionClamped = true;
        const float cx = 0.5f * (minX + maxX), cz = 0.5f * (minZ + maxZ);
        spanX = (std::min)(spanX, kMaxSpanMeters);
        spanZ = (std::min)(spanZ, kMaxSpanMeters);
        minX = cx - 0.5f * spanX; minZ = cz - 0.5f * spanZ;
    }
    const float cell = (std::max)(kMinCellMeters,
                                  (std::max)(spanX, spanZ) / static_cast<float>(kMaxNodes - 1u));
    const uint32_t w = (std::min)(kMaxNodes, static_cast<uint32_t>(std::ceil(spanX / cell)) + 1u);
    const uint32_t h = (std::min)(kMaxNodes, static_cast<uint32_t>(std::ceil(spanZ / cell)) + 1u);
    const size_t count = static_cast<size_t>(w) * h;
    st.width = w; st.height = h; st.cellMeters = cell;
    st.originX = minX; st.originZ = minZ;
    st.sizeX = static_cast<float>(w - 1u) * cell;
    st.sizeZ = static_cast<float>(h - 1u) * cell;

    // ── Pass 2: ground heights and the water-plane contour.
    const float kNoGround = -std::numeric_limits<float>::max();
    std::vector<float> ground(count, kNoGround);
    std::vector<uint8_t> contour(count, 0);
    // A surface above the band covers this node (cliff top, deck).
    std::vector<uint8_t> above(count, 0);
    const float invCell = 1.0f / cell;
    auto nodeRange = [&](float lo, float hi, float origin, uint32_t n, int& i0, int& i1) {
        i0 = (std::max)(0, static_cast<int>(std::ceil((lo - origin) * invCell)));
        i1 = (std::min)(static_cast<int>(n) - 1, static_cast<int>(std::floor((hi - origin) * invCell)));
    };
    auto markNode = [&](float x, float z) {
        const int ix = static_cast<int>(std::lround((x - minX) * invCell));
        const int iz = static_cast<int>(std::lround((z - minZ) * invCell));
        if (ix < 0 || iz < 0 || ix >= static_cast<int>(w) || iz >= static_cast<int>(h)) return;
        contour[static_cast<size_t>(iz) * w + static_cast<size_t>(ix)] = 1;
    };
    const float regionMaxX = minX + st.sizeX, regionMaxZ = minZ + st.sizeZ;

    std::vector<Vec3> worldVerts;
    // Terrains: one bilinear heightmap read per node.
    for (uint32_t iz = 0; iz < h && !terrains.empty(); ++iz) {
        const float z = minZ + static_cast<float>(iz) * cell;
        for (uint32_t ix = 0; ix < w; ++ix) {
            const float x = minX + static_cast<float>(ix) * cell;
            const size_t i = static_cast<size_t>(iz) * w + ix;
            for (const TerrainSampler& t : terrains) {
                float y;
                if (!t.height(x, z, y)) continue;
                if (y > bandTop) {
                    above[i] = 1;
                } else {
                    ground[i] = (std::max)(ground[i], y);
                }
            }
        }
    }
    forEachShoreMesh(scene, &st.meshesSkipped, [&](const TriangleMesh& mesh) {
        if (isTerrainMesh(terrains, mesh)) return;
        ++st.meshesScanned;
        forEachWorldTriangle(mesh, deepest, bandTop, worldVerts, [&](const Vec3* p) {
            const float loY = (std::min)({p[0].y, p[1].y, p[2].y});
            const float hiY = (std::max)({p[0].y, p[1].y, p[2].y});
            if (loY > bandTop || hiY < deepest) return;
            const float loX = (std::min)({p[0].x, p[1].x, p[2].x});
            const float hiX = (std::max)({p[0].x, p[1].x, p[2].x});
            const float loZ = (std::min)({p[0].z, p[1].z, p[2].z});
            const float hiZ = (std::max)({p[0].z, p[1].z, p[2].z});
            if (hiX < minX || loX > regionMaxX || hiZ < minZ || loZ > regionMaxZ) return;
            ++st.trianglesUsed;

            // Contour: the plane segment, sampled at half a cell.
            Vec3 a, b;
            if (planeCrossing(p, waterY, a, b)) {
                ++st.contourSegments;
                const float dx = b.x - a.x, dz = b.z - a.z;
                const float len = std::sqrt(dx * dx + dz * dz);
                const int steps = (std::max)(1, static_cast<int>(std::ceil(len * invCell * 2.0f)));
                for (int k = 0; k <= steps; ++k) {
                    const float t = static_cast<float>(k) / static_cast<float>(steps);
                    markNode(a.x + dx * t, a.z + dz * t);
                }
            }

            // Ground: barycentric height at every node centre the XZ
            // projection covers (vertical faces cover none: the contour has them).
            const float e1x = p[1].x - p[0].x, e1z = p[1].z - p[0].z;
            const float e2x = p[2].x - p[0].x, e2z = p[2].z - p[0].z;
            const float area = e1x * e2z - e2x * e1z;
            if (std::fabs(area) < 1e-10f) return;
            const float invArea = 1.0f / area;
            const float eps = -1e-5f;
            int x0, x1, z0, z1;
            nodeRange(loX, hiX, minX, w, x0, x1);
            nodeRange(loZ, hiZ, minZ, h, z0, z1);
            for (int iz = z0; iz <= z1; ++iz) {
                const float pz = minZ + static_cast<float>(iz) * cell - p[0].z;
                for (int ix = x0; ix <= x1; ++ix) {
                    const float px = minX + static_cast<float>(ix) * cell - p[0].x;
                    const float b1 = (px * e2z - e2x * pz) * invArea;
                    const float b2 = (e1x * pz - px * e1z) * invArea;
                    const float b0 = 1.0f - b1 - b2;
                    if (b0 < eps || b1 < eps || b2 < eps) continue;
                    const float y = b0 * p[0].y + b1 * p[1].y + b2 * p[2].y;
                    if (y > bandTop) {
                        above[static_cast<size_t>(iz) * w + static_cast<size_t>(ix)] = 1;
                        continue;
                    }
                    float& g = ground[static_cast<size_t>(iz) * w + static_cast<size_t>(ix)];
                    g = (std::max)(g, y);
                }
            }
        });
    });

    // ── Heights for the field builder: land above the water, bed below it.
    std::vector<float> heights(count);
    const float openBed = waterY - (std::max)(body->defaultDepth, 0.5f);
    for (uint32_t iz = 0; iz < h; ++iz) {
        const float z = minZ + static_cast<float>(iz) * cell;
        for (uint32_t ix = 0; ix < w; ++ix) {
            const size_t i = static_cast<size_t>(iz) * w + ix;
            const float x = minX + static_cast<float>(ix) * cell;
            const bool outsideLake = finite &&
                (x < body->boundsMin.x || x > body->boundsMax.x ||
                 z < body->boundsMin.z || z > body->boundsMax.z);
            const float g = ground[i];
            // Above the band with nothing lower under it: land "at least bandTop".
            const bool tall = above[i] != 0 && g == kNoGround;
            const bool land = outsideLake || contour[i] != 0 || g > waterY || tall;
            if (land) {
                heights[i] = tall ? bandTop : (std::max)(g, waterY + 0.05f);
                ++st.landNodes;
            } else {
                heights[i] = (g == kNoGround) ? openBed : g;
                ++st.waterNodes;
            }
        }
    }
    if (st.landNodes == 0) {
        iq.clearShoreField();
        st.lastIssue = "no land inside the bake region";
        return finish(false);
    }

    ShoreFieldDesc desc;
    desc.width = w;
    desc.height = h;
    desc.worldOriginX = minX;
    desc.worldOriginZ = minZ;
    desc.worldSizeX = st.sizeX;
    desc.worldSizeZ = st.sizeZ;
    desc.waterElevation = waterY;
    desc.maxDistanceMeters = kMaxDistanceMeters;
    ShoreFieldData field = buildShoreFieldFromHeightmap(heights.data(), desc);
    if (!field.valid()) {
        iq.clearShoreField();
        st.lastIssue = "field builder rejected the grid";
        return finish(false);
    }
    // ★ Signed depth: on land, minus the ground height above the still water
    //   (the builder writes 0). The swash needs it: the water climbs the sand
    //   only where the run-up is higher than the ground (water_shore_field.glsl).
    for (size_t i = 0; i < count; ++i) {
        if (heights[i] > waterY) {
            field.depth[i] = waterY - heights[i];
        }
    }
    iq.setShoreField(std::move(field));
    const bool ok = finish(true);
    if (st.milliseconds > 250.0) {
        std::fprintf(stderr, "[Water] shore bake took %.0f ms (%llu triangles, %ux%u)\n",
                     st.milliseconds, static_cast<unsigned long long>(st.trianglesUsed), w, h);
    }
    return ok;
}

void requestShoreBake() {
    g_forceRequested.store(true);
}

void serviceShoreBake(const SceneData& scene, double nowSeconds, bool sceneLoading, bool force) {
    static uint64_t lastKey = 0;
    static bool haveKey = false;
    static double pendingSince = -1.0;
    static double lastCheck = -1e30;
    if (sceneLoading) return;
    force = force || g_forceRequested.exchange(false);

    const WaterWorld& world = WaterWorld::global();
    const WaterBody* body = primaryShoreBody(world);
    if (!body) {
        // Nothing to shore: drop a field left from a deleted body, once.
        if (WaterInteractionQueue::global().shoreFieldStatus().hasField) {
            bakeShoreFieldFromScene(scene);
        }
        haveKey = false;
        return;
    }

    if (force || nowSeconds - lastCheck >= kCheckIntervalSeconds) {
        lastCheck = nowSeconds;
        // What the bake reads: the static meshes' geometry and placement and
        // the body's plane/extent - not its waves or colours.
        uint64_t key = mix64(0x51u, g_scene_geometry_generation.load());
        key = mix64(key, body->id);
        key = mix64(key, floatBits(body->elevation));
        key = mix64(key, floatBits(body->defaultDepth));
        key = mix64(key, bodyIsFinite(*body) ? 1u : 0u);
        if (bodyIsFinite(*body)) {
            key = mix64(key, floatBits(body->boundsMin.x)); key = mix64(key, floatBits(body->boundsMin.z));
            key = mix64(key, floatBits(body->boundsMax.x)); key = mix64(key, floatBits(body->boundsMax.z));
        }
        // Sculpting edits a heightmap in place: no geometry generation, no
        // transform change. Hash a sparse grid of it (every 8th cell both ways:
        // a brush wider than ~4 cells always touches a sample).
        for (const TerrainSampler& t : shoreTerrains(scene)) {
            const Heightmap& hm = *t.hm;
            key = mix64(key, static_cast<uint64_t>(hm.width) * 65537u + static_cast<uint64_t>(hm.height));
            key = mix64(key, floatBits(hm.scale_y));
            key = mix64(key, floatBits(hm.scale_xz));
            for (int j = 0; j < hm.height; j += 8) {
                for (int i = 0; i < hm.width; i += 8) {
                    key = mix64(key, floatBits(hm.data[static_cast<size_t>(j) * hm.width + i]));
                }
            }
        }
        forEachShoreMesh(scene, nullptr, [&](const TriangleMesh& mesh) {
            key = mix64(key, reinterpret_cast<uintptr_t>(&mesh));
            if (mesh.transform) {
                const Matrix4x4& m = mesh.transform->getFinal();
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c) key = mix64(key, floatBits(m.m[r][c]));
            }
        });
        if (!haveKey || key != lastKey) {
            haveKey = true;
            lastKey = key;
            pendingSince = nowSeconds;
        }
    }
    if (force || (pendingSince >= 0.0 && nowSeconds - pendingSince >= kQuietSeconds)) {
        pendingSince = -1.0;
        bakeShoreFieldFromScene(scene);
    }
}

ShoreWaveParams shoreWaveParams(const WaterBody& body, const WaterSpectrumStats& stats,
                                double waterTimeSeconds) {
    ShoreWaveParams p;
    const double hs = (std::max)(stats.hm0Spectrum, 0.0);  // heightScale applied
    if (!(hs > 1e-4)) {
        return p;
    }
    // Wind sea and swell energies (swell given before heightScale).
    const double swell = (std::max)(static_cast<double>(body.waves.swellHm0Meters), 0.0) *
                         (std::max)(stats.heightScale, 0.0);
    const double eSwell = (std::min)(swell * swell, hs * hs);
    const double eWind = hs * hs - eSwell;
    const double tWind = stats.peakPeriodSeconds > 0.0 ? stats.peakPeriodSeconds : 6.0;
    const double tSwell = (std::max)(static_cast<double>(body.waves.swellPeriodSeconds), 1.0);
    const double period = (eWind * tWind + eSwell * tSwell) / (eWind + eSwell);
    const float shoal = (std::max)(body.waves.shoalingStrength, 0.0f);
    p.breakerHeight = static_cast<float>(hs) * (0.5f + 0.5f * shoal);
    p.period = static_cast<float>((std::max)(period, 2.0));
    p.runup = (std::min)((std::max)(body.waves.swashStrength, 0.0f) * p.breakerHeight,
                         kShoreRunupCapMeters);
    const double phase = waterTimeSeconds * static_cast<double>(body.waves.timeScale) /
                         static_cast<double>(p.period);
    p.phase = static_cast<float>(std::fmod(phase, 4096.0));
    if (p.phase < 0.0f) p.phase += 4096.0f;
    return p;
}

WaterShoreBakeStats shoreBakeStats() {
    std::lock_guard<std::mutex> lock(g_statsMutex);
    return g_stats;
}

} // namespace Water
