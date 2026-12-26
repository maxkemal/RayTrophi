#pragma once

#include "LiveWorld/SpawnChanges.h"
#include "LiveWorld/SpawnRegistry.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

class Hittable;
class Matrix4x4;
class TriangleMesh;
struct SceneData;
namespace DNA {
class GeometryDetail;
}

// Puts spawned objects into the CPU scene and takes them out again, in Studio and in the Player.
// Package W1, owner: Claude. Main thread only.
//
// - Spawned meshes are `transient`: no save, no undo entry, no place in the outliner.
// - Each copy owns its geometry. A flat mesh carries its world positions (P) beside the local
//   ones, so copies at two places cannot share it on the CPU. The GPU copy can (package W2).
// - A removed mesh leaves the scene at once but stays in memory until releaseRetired(): code that
//   runs in the same frame may still hold a plain pointer to it.
// - The viewport learns about both from changes() (AppRuntime::applySpawnChanges).
namespace LiveWorld {

using SceneObjects = std::vector<std::shared_ptr<Hittable>>;

class SceneSpawns {
  public:
    struct Hooks {
        std::function<bool(const std::string&)> source_hidden; // the user deleted this source
        std::function<void(const std::vector<std::string>&)> removed; // drop caches by name
        std::function<void()> changed;                                // once per call that did work
        // Restore only the private clone. True means it cannot share the posed GPU mesh.
        std::function<bool(const TriangleMesh&, DNA::GeometryDetail&, Matrix4x4&)> restore;
        // Register contact before publishing any birth. rollback removes only this node.
        std::function<bool(const SpawnRecord&, const SpawnBirth&)> attach;
        std::function<void(const std::string&)> rollback;
        std::function<uint64_t()> generation;                         // scene geometry generation
    };

    // All or nothing: on false the scene is as before and `error` names the request.
    // `at`, rotation and scale place the source's origin; rotation and scale come on top of the
    // source's own, so {0, 0, 0} and {1, 1, 1} look like the source.
    bool spawn(SceneObjects& objects, std::span<const SpawnRequest> requests,
               std::vector<SpawnHandle>& handles, std::string& error, const Hooks& hooks = {});

    // The same for geometry made by the caller (local positions in P). request.source only names it.
    bool spawnGeometry(SceneObjects& objects, const SpawnRequest& request,
                       std::shared_ptr<DNA::GeometryDetail> geometry, SpawnHandle& handle,
                       std::string& error, const Hooks& hooks = {});

    // Counts what was removed; old handles are skipped.
    size_t despawn(SceneObjects& objects, std::span<const SpawnHandle> handles,
                   const Hooks& hooks = {});

    // Frees meshes that were removed before the scene reached `generation`. The CPU ray structure
    // and the ray tracers own what they trace, so once per frame is late enough.
    size_t releaseRetired(uint64_t generation);
    size_t retired() const { return retired_.size(); }

    bool owns(const std::string& node) const { return nodes_.count(node) != 0; }
    SpawnChanges& changes() { return changes_; }

    // The scene is being emptied: forget everything without touching it.
    void sceneCleared();

    const SpawnRegistry& registry() const { return registry_; }

  private:
    struct Retired {
        std::shared_ptr<Hittable> mesh;
        uint64_t generation = 0;
    };
    SpawnRegistry registry_;
    std::vector<Retired> retired_;
    SpawnChanges changes_;
    std::unordered_set<std::string> nodes_; // names of the living

    void report(std::vector<SpawnBirth> births, const std::vector<std::string>& gone,
                const Hooks& hooks);
};

SceneSpawns& sceneSpawns();

// The engine's scene, with every cache and rebuild request taken care of.
bool spawnInScene(SceneData& scene, std::span<const SpawnRequest> requests,
                  std::vector<SpawnHandle>& handles, std::string& error);
bool spawnGeometryInScene(SceneData& scene, const SpawnRequest& request,
                          std::shared_ptr<DNA::GeometryDetail> geometry, SpawnHandle& handle,
                          std::string& error);
size_t despawnFromScene(SceneData& scene, std::span<const SpawnHandle> handles);
// Undoes the births since SpawnRegistry::mark(). Playback calls it when it stops or restarts.
size_t despawnSince(SceneData& scene, uint64_t mark);

// Births and removals make the CPU ray structure (picking, focus) old. Its rebuild covers the
// whole scene, so the frame loop takes this request at its own pace.
bool rayStructureStale();
void clearRayStructureStale();

} // namespace LiveWorld
