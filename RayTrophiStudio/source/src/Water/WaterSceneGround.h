#pragma once

// PRIVATE to src/Water: how the water bakes (shore field, river flow) read the
// static scene. One definition of "static mesh", "terrain" and "the scene
// changed", so the two bakes cannot disagree about what is ground.

#include "Game/GameComponents.h"
#include "Matrix4x4.h"
#include "RigidBodySystem.h"
#include "TerrainManager.h"
#include "Transform.h"
#include "TriangleMesh.h"
#include "WaterSystem.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace Water {
namespace ground {

inline uint64_t mix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

inline uint64_t floatBits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Names of meshes that move on their own: dynamic / kinematic rigid bodies.
inline std::unordered_set<std::string> movingSources(const SceneData& scene) {
    std::unordered_set<std::string> out;
    for (const auto& rb : scene.rigid_bodies) {
        if (!rb.enabled || rb.source_name.empty()) continue;
        if (rb.dynamic || rb.motion_type != RayTrophiSim::RigidBodyMotionType::Static) {
            out.insert(rb.source_name);
        }
    }
    return out;
}

// Meshes the legacy water system draws or simulates on: they lie ON the water,
// so a bake that read them would call the river itself its bed.
inline std::unordered_set<const TriangleMesh*> legacyWaterMeshes() {
    std::unordered_set<const TriangleMesh*> out;
    for (const WaterSurface& w : WaterManager::getInstance().getWaterSurfaces()) {
        if (w.flatMesh) out.insert(w.flatMesh.get());
    }
    return out;
}

// The static meshes a water bake reads (same filter for the change key, so a
// falling crate neither bakes into the ground nor re-bakes it every frame).
template <typename Fn>
void forEachStaticMesh(const SceneData& scene, uint32_t* skipped, Fn&& fn) {
    const std::unordered_set<std::string> moving = movingSources(scene);
    const std::unordered_set<const TriangleMesh*> water = legacyWaterMeshes();
    for (const auto& obj : scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj);
        if (!mesh || !mesh->geometry) continue;
        bool skip = !mesh->visible || water.count(mesh.get()) > 0;
        if (!skip && !mesh->nodeName.empty()) {
            if (moving.count(mesh->nodeName) > 0) {
                skip = true;
            } else if (const auto* rec = Game::components().find(mesh->nodeName)) {
                skip = rec->trigger_volume.enabled || rec->npc_agent.enabled || rec->mover.enabled;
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
inline std::vector<TerrainSampler> staticTerrains(const SceneData& scene) {
    std::vector<TerrainSampler> out;
    std::unordered_set<const TriangleMesh*> inScene;
    forEachStaticMesh(scene, nullptr, [&](const TriangleMesh& mesh) { inScene.insert(&mesh); });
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

inline bool isTerrainMesh(const std::vector<TerrainSampler>& terrains, const TriangleMesh& mesh) {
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

// What every water bake depends on besides its own bodies: the static meshes'
// placement, the geometry generation and the terrain heights.
inline uint64_t staticGroundKey(const SceneData& scene) {
    uint64_t key = mix64(0x7u, g_scene_geometry_generation.load());
    // Sculpting edits a heightmap in place: no geometry generation, no
    // transform change. Hash a sparse grid of it (every 8th cell both ways:
    // a brush wider than ~4 cells always touches a sample).
    for (const TerrainSampler& t : staticTerrains(scene)) {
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
    forEachStaticMesh(scene, nullptr, [&](const TriangleMesh& mesh) {
        key = mix64(key, reinterpret_cast<uintptr_t>(&mesh));
        if (mesh.transform) {
            const Matrix4x4& m = mesh.transform->getFinal();
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) key = mix64(key, floatBits(m.m[r][c]));
        }
    });
    return key;
}

} // namespace ground
} // namespace Water
