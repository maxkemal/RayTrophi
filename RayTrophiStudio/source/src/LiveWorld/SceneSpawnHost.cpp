// The engine side of LiveWorld/SceneSpawns.h: which caches a removed object leaves behind and
// which rebuilds a changed scene asks for. The viewport and the ray tracer are not among them: they
// apply the births and removals themselves (AppRuntime::applySpawnChanges, applyRtSpawnChanges).
#include "LiveWorld/SceneSpawns.h"

#include "SpawnBodies.h"
#include "globals.h"
#include "scene_data.h"

#include <atomic>

namespace LiveWorld {
namespace {

bool ray_structure_stale = false;

void detachBody(SceneData& scene, const std::string& node) {
    auto& bodies = scene.rigid_bodies;
    const auto it = std::find_if(bodies.begin(), bodies.end(),
        [&](const auto& body) { return body.source_name == node; });
    if (it == bodies.end()) return;
    if (scene.rigid_body_system) scene.rigid_body_system->destroyBodyForNode(node);
    scene.removeRigidBodyProxyColliders(node);
    bodies.erase(it);
    if (scene.rigid_body_system) scene.rigid_body_system->setBodies(&bodies);
    scene.forgetBodyMeshCaches(node);
    scene.invalidateSurfaceMeshCache(node);
}

bool attachBody(SceneData& scene, const SpawnRecord& item, const SpawnBirth& birth) {
    using namespace RayTrophiSim;
    JoltIntegration::JoltBodyDesc shape;
    if (!spawnShape(birth, item.request.rigid_body, shape)) return false;
    scene.ensureRigidBodySystem();
    auto& system = scene.rigid_body_system;
    if (!system || !system->ensureSharedWorld()) return false;
    auto* world = system->sharedWorld();
    if (!world) return false;
    RigidBodyObject rb;
    rb.source_name = rb.name = birth.node;
    rb.dynamic = shape.dynamic;
    rb.motion_type = rb.dynamic ? RigidBodyMotionType::Dynamic : RigidBodyMotionType::Static;
    rb.shape = RigidBodyShape::Mesh;
    rb.initial_pivot = birth.meshes.front()->transform->getPivotMatrix();
    rb.handle = world->createBody(shape);
    if (rb.handle == JoltIntegration::kInvalidBody) return false;
    rb.initial_body_xf = world->getBodyTransform(rb.handle);
    rb.created = rb.rest_captured = true;
    scene.rigid_bodies.push_back(std::move(rb));
    system->setBodies(&scene.rigid_bodies);
    return true;
}

SceneSpawns::Hooks hooksFor(SceneData& scene) {
    SceneSpawns::Hooks hooks;
    hooks.attach = [&scene](const SpawnRecord& item, const SpawnBirth& birth) {
        return attachBody(scene, item, birth);
    };
    hooks.rollback = [&scene](const std::string& node) { detachBody(scene, node); };
    hooks.restore = [&scene](const TriangleMesh& mesh, DNA::GeometryDetail& clone,
                             Matrix4x4& matrix) {
        const auto rest = scene.rigid_transform_rest_cache_.find(mesh.nodeName);
        const bool moved = rest != scene.rigid_transform_rest_cache_.end();
        if (moved) matrix = rest->second;
        const auto it = scene.rigid_bake_cache_.find(mesh.nodeName);
        if (it == scene.rigid_bake_cache_.end() || it->second.flat_mesh != &mesh) return moved;
        return copyRest(clone, it->second.flat_rest_pos, it->second.flat_rest_nrm) || moved;
    };
    hooks.source_hidden = [&scene](const std::string& name) {
        return scene.isEditorPendingDeleteObjectName(name);
    };
    hooks.removed = [&scene](const std::vector<std::string>& nodes) {
        for (const std::string& node : nodes) {
            detachBody(scene, node);
            // These hold plain mesh pointers or world triangles by name.
            scene.forgetBodyMeshCaches(node);
            scene.invalidateSurfaceMeshCache(node);
            scene.removeParticleBindingsForObjectName(node);
        }
    };
    hooks.changed = [] {
        g_scene_geometry_generation.fetch_add(1, std::memory_order_release);
        ray_structure_stale = true;
    };
    hooks.generation = [] { return g_scene_geometry_generation.load(std::memory_order_acquire); };
    return hooks;
}

} // namespace

bool rayStructureStale() { return ray_structure_stale; }
void clearRayStructureStale() { ray_structure_stale = false; }

bool spawnInScene(SceneData& scene, std::span<const SpawnRequest> requests,
                  std::vector<SpawnHandle>& handles, std::string& error) {
    return sceneSpawns().spawn(scene.world.objects, requests, handles, error, hooksFor(scene));
}

bool spawnGeometryInScene(SceneData& scene, const SpawnRequest& request,
                          std::shared_ptr<DNA::GeometryDetail> geometry, SpawnHandle& handle,
                          std::string& error) {
    return sceneSpawns().spawnGeometry(scene.world.objects, request, std::move(geometry), handle,
                                       error, hooksFor(scene));
}

size_t despawnFromScene(SceneData& scene, std::span<const SpawnHandle> handles) {
    return sceneSpawns().despawn(scene.world.objects, handles, hooksFor(scene));
}

size_t despawnSince(SceneData& scene, uint64_t mark) {
    return despawnFromScene(scene, sceneSpawns().registry().since(mark));
}

} // namespace LiveWorld
