#include "MeshEdit/FlatMeshGeometryCommand.h"

#include "Backend/MeshTopologyEdits.h"

#include "Triangle.h"
#include "TriangleMesh.h"
#include "globals.h"
#include "scene_ui.h"

#include <utility>

namespace {
#ifndef RT_PLAYER
// True when the renderers can swap this one mesh. Others keep the full scene rebuild.
bool canSwapOnGpu(const SceneData& scene, const TriangleMesh& mesh) {
    if (mesh.nodeName.empty() || mesh.hasSkinWeights()) return false;
    int named = 0;
    for (const auto& object : scene.world.objects)
        if (object && object->isTriangleMesh() && static_cast<const TriangleMesh&>(*object).nodeName == mesh.nodeName) ++named;
    return named == 1;
}
#endif
} // namespace

FlatMeshGeometryCommand::FlatMeshGeometryCommand(
    std::string object_name,
    std::shared_ptr<DNA::GeometryDetail> before,
    std::shared_ptr<DNA::GeometryDetail> after,
    std::string description)
    : object_name_(std::move(object_name)), before_(std::move(before)),
      after_(std::move(after)), description_(std::move(description)) {}

void FlatMeshGeometryCommand::apply(
    UIContext& ctx, const std::shared_ptr<DNA::GeometryDetail>& geometry) {
    if (!geometry) return;
    for (const auto& object : ctx.scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (!mesh || mesh->nodeName != object_name_ || !mesh->geometry) continue;
        *mesh->geometry = *geometry;
        // A modeling cage that views this mesh lists its old triangles; a modifier added later
        // would read past the new ones. The panel builds a fresh cage when it needs one.
        if (const auto cage = ctx.scene.base_mesh_cache.find(object_name_);
            cage != ctx.scene.base_mesh_cache.end() && !cage->second.empty() && cage->second.front() &&
            cage->second.front()->parentMesh == mesh && cage->second.size() != mesh->num_triangles())
            ctx.scene.base_mesh_cache.erase(cage);
        // The selection remembers which face was clicked; that face may be gone.
        const auto keepSelectionValid = [&](SelectableItem& item) {
            if (item.object && item.object->parentMesh == mesh && item.object->faceIndex >= mesh->num_triangles())
                item.object = std::make_shared<Triangle>(mesh, 0u);
            if (item.mesh_object == mesh && item.mesh_face_index >= mesh->num_triangles()) item.mesh_face_index = 0;
        };
        keepSelectionValid(ctx.selection.selected);
        for (SelectableItem& item : ctx.selection.multi_selection) keepSelectionValid(item);
        // Geometry undo/redo must invalidate the UI/edit topology cache as well
        // as the renderer; otherwise bevel undo can keep the post-bevel cage.
        ctx.scene.requestUiMeshCacheRebuild();
#ifndef RT_PLAYER
        const bool raster = g_viewport_raster_rebuild_pending, vulkan = g_vulkan_rebuild_pending;
        const uint64_t from = g_scene_geometry_generation.load(std::memory_order_acquire);
        scheduleSceneMutationRebuilds(ctx, true);
        // Only this object changed: Main.cpp swaps it on the GPU. A rebuild that something else
        // asked for stays asked for.
        if (canSwapOnGpu(ctx.scene, *mesh)) {
            const uint64_t to = g_scene_geometry_generation.load(std::memory_order_acquire);
            Backend::MeshTopologyEdits::record(object_name_, from, to);
            if (g_vulkan_rebuild_pending) { // only set when the renderer is Vulkan
                Backend::MeshTopologyEdits::rt.insert(object_name_);
                deferRenderMeshEdit(object_name_, from, to);
            }
            g_viewport_raster_rebuild_pending = raster;
            g_vulkan_rebuild_pending = vulkan;
        }
#else
        scheduleSceneMutationRebuilds(ctx, true);
#endif
        return;
    }
}

void FlatMeshGeometryCommand::execute(UIContext& ctx) {
    apply(ctx, after_);
}

void FlatMeshGeometryCommand::undo(UIContext& ctx) {
    apply(ctx, before_);
}

size_t FlatMeshGeometryCommand::getTriangleCount() const {
    const size_t before = before_ ? before_->indices.size() / 3 : 0;
    const size_t after = after_ ? after_->indices.size() / 3 : 0;
    return before + after;
}
