// ===============================================================================
// SCENE UI - SELECTION & INTERACTION
// ===============================================================================
// This file handles Mouse picking, Marquee selection, and Delete operations.
// ===============================================================================

#include "scene_ui.h"
#include "CharacterStudioView.h"
#include "UI/AudioUI.h"
#ifndef RT_PLAYER
#include "Vegetation/VegetationScene.h"
#endif
#include "renderer.h"
#include "OptixWrapper.h"
#include "ColorProcessingParams.h"
#include "SceneSelection.h"
#include "Animation/DeferredCpuSkinning.h"
#include "MeshEdit/ProfileSplineOverlay.h"
#include "MeshEdit/SplineObject.h"
#include "MeshEdit/SplineObjectLifecycle.h"
#include "UI/ParticleEmitterGizmo.h"
#include "globals.h"
#include "Backend/VulkanBackend.h"
#include "Backend/OptixBackend.h"
#include "Backend/IViewportBackend.h"
#include "HittableInstance.h"
#include "TriangleMesh.h"  // Flat/proxy: direct-mesh selection dereferences HitRecord.tri_mesh
#include "Api/RtApiScene.h"
#include "Core/SceneOutlinerState.h"
#include "Api/RtApiPaintWet.h"
#include "Game/GameRuntime.h"
#include <algorithm>
#include "InstanceManager.h"
#include "imgui.h"
#include "ImGuizmo.h"
#include "scene_data.h"
#include <unordered_set>
#include <unordered_map>
#include <ProjectManager.h>
#include "WaterSystem.h"
#include "TerrainManager.h"

#include <algorithm>
#include <cstring>
#include <functional>
#include <future>
#include <thread>

extern std::unique_ptr<Backend::IViewportBackend> g_viewport_backend;
extern std::unique_ptr<Backend::IBackend> g_backend;
bool g_timeline_selection_sync_pending = false;

namespace {
bool projectSelectionPointToScreen(const Camera& cam, const ImVec2& displaySize, const Vec3& point, ImVec2& out, bool isOrtho) {
    if (displaySize.x <= 1.0f || displaySize.y <= 1.0f) {
        return false;
    }

    const Vec3 cam_forward = (cam.lookat - cam.lookfrom).normalize();
    const Vec3 cam_right = cam_forward.cross(cam.vup).normalize();
    const Vec3 cam_up = cam_right.cross(cam_forward).normalize();
    const Vec3 to_point = point - cam.lookfrom;
    const float depth = to_point.dot(cam_forward);
    if (!isOrtho && depth <= 0.01f) {
        return false;
    }

    const float aspect = cam.aspect_ratio;
    const float tan_half_fov = tanf(cam.vfov * 3.14159265359f / 180.0f * 0.5f);
    if (fabsf(aspect) <= 1e-6f || fabsf(tan_half_fov) <= 1e-6f) {
        return false;
    }

    const float local_x = to_point.dot(cam_right);
    const float local_y = to_point.dot(cam_up);

    float half_h, half_w;
    if (isOrtho) {
        half_h = cam.ortho_height * 0.5f;
        half_w = half_h * aspect;
    } else {
        half_h = depth * tan_half_fov;
        half_w = half_h * aspect;
    }

    if (fabsf(half_w) <= 1e-6f || fabsf(half_h) <= 1e-6f) {
        return false;
    }

    out.x = ((local_x / half_w) * 0.5f + 0.5f) * displaySize.x;
    out.y = (0.5f - (local_y / half_h) * 0.5f) * displaySize.y;
    return true;
}

bool projectAABBToScreen(const Camera& cam, const ImVec2& displaySize, const Vec3& bb_min, const Vec3& bb_max, const Matrix4x4& transform, bool has_transform, bool isOrtho, float& out_min_x, float& out_min_y, float& out_max_x, float& out_max_y) {
    Vec3 world_corners[8];
    Vec3 local_corners[8] = {
        Vec3(bb_min.x, bb_min.y, bb_min.z), Vec3(bb_max.x, bb_min.y, bb_min.z),
        Vec3(bb_min.x, bb_max.y, bb_min.z), Vec3(bb_max.x, bb_max.y, bb_min.z),
        Vec3(bb_min.x, bb_min.y, bb_max.z), Vec3(bb_max.x, bb_min.y, bb_max.z),
        Vec3(bb_min.x, bb_max.y, bb_max.z), Vec3(bb_max.x, bb_max.y, bb_max.z)
    };

    if (has_transform) {
        for (int i = 0; i < 8; ++i) {
            world_corners[i] = transform.transform_point(local_corners[i]);
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            world_corners[i] = local_corners[i];
        }
    }

    const Vec3 cam_forward = (cam.lookat - cam.lookfrom).normalize();
    float depths[8];
    int behind_count = 0;
    for (int i = 0; i < 8; ++i) {
        depths[i] = (world_corners[i] - cam.lookfrom).dot(cam_forward);
        if (depths[i] <= 0.01f) {
            behind_count++;
        }
    }

    if (behind_count == 8 && !isOrtho) {
        return false;
    }

    float min_x = 1e10f, min_y = 1e10f;
    float max_x = -1e10f, max_y = -1e10f;
    bool has_point = false;

    auto updateBounds = [&](const ImVec2& sp) {
        if (sp.x > -9999.0f && sp.y > -9999.0f) {
            has_point = true;
            min_x = fminf(min_x, sp.x);
            min_y = fminf(min_y, sp.y);
            max_x = fmaxf(max_x, sp.x);
            max_y = fmaxf(max_y, sp.y);
        }
    };

    // Project corners in front of near plane
    for (int i = 0; i < 8; ++i) {
        if (isOrtho || depths[i] > 0.01f) {
            ImVec2 sp;
            if (projectSelectionPointToScreen(cam, displaySize, world_corners[i], sp, isOrtho)) {
                updateBounds(sp);
            }
        }
    }

    // Clip edges against near plane (depth = 0.01f) for perspective projection
    if (!isOrtho && behind_count > 0 && behind_count < 8) {
        const int edges[12][2] = {
            {0, 1}, {2, 3}, {4, 5}, {6, 7}, // X
            {0, 2}, {1, 3}, {4, 6}, {5, 7}, // Y
            {0, 4}, {1, 5}, {2, 6}, {3, 7}  // Z
        };
        for (int i = 0; i < 12; ++i) {
            int idx0 = edges[i][0];
            int idx1 = edges[i][1];
            float d0 = depths[idx0];
            float d1 = depths[idx1];
            if ((d0 > 0.01f) != (d1 > 0.01f)) {
                float t = (0.01f - d0) / (d1 - d0);
                Vec3 p_intersect = world_corners[idx0] + t * (world_corners[idx1] - world_corners[idx0]);
                ImVec2 sp;
                if (projectSelectionPointToScreen(cam, displaySize, p_intersect, sp, isOrtho)) {
                    updateBounds(sp);
                }
            }
        }
    }

    if (!has_point) {
        return false;
    }

    out_min_x = min_x;
    out_min_y = min_y;
    out_max_x = max_x;
    out_max_y = max_y;
    return true;
}

bool useInteractiveViewportSelectionFallback(const UIContext& ctx, const SceneUI& ui) {
    const bool hasInteractiveViewportBackend =
        (dynamic_cast<Backend::IViewportBackend*>(ctx.backend_ptr) != nullptr) ||
        (g_viewport_backend != nullptr);
    return hasInteractiveViewportBackend && ui.viewport_settings.shading_mode != 2;
}

bool selectionNodeMatches(const std::string& candidate, const std::string& target) {
    if (candidate.empty() || target.empty()) return false;
    return candidate == target || candidate.rfind(target + "_mat_", 0) == 0;
}

Backend::IBackend* getSelectionRenderBackend(UIContext& ctx) {
    if (g_backend) {
        return g_backend.get();
    }
    if (ctx.backend_ptr && dynamic_cast<Backend::IViewportBackend*>(ctx.backend_ptr) == nullptr) {
        return ctx.backend_ptr;
    }
    return nullptr;
}

Backend::IViewportBackend* getSelectionViewportBackend(UIContext& ctx) {
    if (g_viewport_backend) {
        return g_viewport_backend.get();
    }
    return dynamic_cast<Backend::IViewportBackend*>(ctx.backend_ptr);
}

void rebuildInteractiveViewportAfterTopologyChange(UIContext& ctx) {
    if (Backend::IViewportBackend* viewportBackend = getSelectionViewportBackend(ctx)) {
        viewportBackend->buildRasterGeometry(ctx.scene.world.objects);
        viewportBackend->resetAccumulation();
    }
}

void setSelectionObjectVisibility(UIContext& ctx, const std::string& nodeName, bool visible) {
    if (nodeName.empty()) return;
    if (ctx.scene.isEditorPendingDeleteObjectName(nodeName)) {
        visible = false;
    }

    if (Backend::IViewportBackend* viewportBackend = getSelectionViewportBackend(ctx)) {
        viewportBackend->setVisibilityByNodeName(nodeName, visible);
    }

    if (Backend::IBackend* renderBackend = getSelectionRenderBackend(ctx)) {
        if (renderBackend != getSelectionViewportBackend(ctx)) {
            renderBackend->setVisibilityByNodeName(nodeName, visible);
        }
    }
}

void setSelectionSceneNodeLocalVisibility(UIContext& ctx, const std::string& nodeName, bool visible) {
    if (nodeName.empty()) return;
    if (ctx.scene.isEditorPendingDeleteObjectName(nodeName)) {
        visible = false;
    }

    for (const auto& world_obj : ctx.scene.world.objects) {
        if (!world_obj) continue;

        if (auto tri = std::dynamic_pointer_cast<Triangle>(world_obj)) {
            if (selectionNodeMatches(tri->getNodeName(), nodeName)) {
                tri->visible = visible;
            }
            continue;
        }

        if (auto inst = std::dynamic_pointer_cast<HittableInstance>(world_obj)) {
            if (selectionNodeMatches(inst->node_name, nodeName)) {
                inst->visible = visible;
            }
            continue;
        }

        // Flat (direct SoA) node: no per-face facade, so the node name lives on the
        // TriangleMesh itself — without this branch a flat object's own `visible` field never
        // got updated by this scan (only the throwaway rep-facade UI handle did, elsewhere).
        if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(world_obj)) {
            if (selectionNodeMatches(tm->nodeName, nodeName)) {
                tm->visible = visible;
            }
        }
    }
}

bool selectionHasGpuRenderBackend(UIContext& ctx) {
    Backend::IBackend* renderBackend = getSelectionRenderBackend(ctx);
    if (!renderBackend) return false;
    // Don't treat viewport-only backends as GPU selection targets
    if (dynamic_cast<Backend::IViewportBackend*>(renderBackend) != nullptr) return false;

    // If Vulkan backend is present but ray-tracing pipeline / TLAS isn't ready,
    // fall back to CPU selection (we only want GPU selection when path-tracing is available).
    if (auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(renderBackend)) {
        auto* dev = vk->getVulkanDevice();
        if (!dev) return false;
        if (!dev->isRTReady() || !dev->hasTLAS()) return false;
        return true;
    }

    if (dynamic_cast<Backend::OptixBackend*>(renderBackend) != nullptr) return true;

    return false;
}

void syncSelectionSceneState(UIContext& ctx, bool syncLights, bool syncCamera) {
    Backend::IBackend* renderBackend = getSelectionRenderBackend(ctx);
    Backend::IViewportBackend* viewportBackend = getSelectionViewportBackend(ctx);

    if (syncLights) {
        if (renderBackend) {
            renderBackend->setLights(ctx.scene.lights);
            renderBackend->resetAccumulation();
        }
        if (viewportBackend && viewportBackend != renderBackend) {
            viewportBackend->setLights(ctx.scene.lights);
            viewportBackend->resetAccumulation();
        }
    }

    if (syncCamera && ctx.scene.camera) {
        if (renderBackend) {
            renderBackend->syncCamera(*ctx.scene.camera);
            renderBackend->resetAccumulation();
        }
        if (viewportBackend && viewportBackend != renderBackend) {
            viewportBackend->syncCamera(*ctx.scene.camera);
            viewportBackend->resetAccumulation();
        }
    }
}

}



void SceneUI::handleMarqueeSelection(UIContext& ctx) {
    if (CharacterStudio::isolated()) return;
    if(ctx.scene.rigView.edit_mode)return;
    ImGuiIO& io = ImGui::GetIO();

    // Profile spline authoring owns right-drag selection for its control cage.
    // Do not let the mesh marquee consume the gesture before the spline
    // overlay sees it.
    if (ctx.selection.selected.spline_object &&
        ctx.selection.selected.spline_object->edit_mode) {
        return;
    }

    // Only handle when not interacting with UI windows and not using gizmo
    if (io.WantCaptureMouse || ImGuizmo::IsOver() || ImGuizmo::IsUsing()) {
        return;
    }

    const bool edit_mode_active = mesh_overlay_settings.enabled &&
                                  mesh_overlay_settings.edit_mode &&
                                  ctx.selection.mesh_element_mode != MeshElementSelectMode::Object;

    // Start selection on right mouse button down (allowing modifiers for add/remove)
    bool start_select = ImGui::IsMouseClicked(ImGuiMouseButton_Right);

    if (start_select && !is_marquee_selecting && !is_lasso_selecting) {
        if (mesh_overlay_settings.selection_tool == 0) { // Box Select
            is_marquee_selecting = true;
            marquee_start = io.MousePos;
            marquee_end = io.MousePos;
        } else if (mesh_overlay_settings.selection_tool == 1) { // Lasso Select
            is_lasso_selecting = true;
            lasso_points.clear();
            lasso_points.push_back(io.MousePos);
        }
    }

    // Update selection shape while dragging
    if (is_marquee_selecting && ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
        marquee_end = io.MousePos;
    }
    if (is_lasso_selecting && ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
        ImVec2 currentPos = io.MousePos;
        if (lasso_points.empty()) {
            lasso_points.push_back(currentPos);
        } else {
            ImVec2 lastPos = lasso_points.back();
            float dx = currentPos.x - lastPos.x;
            float dy = currentPos.y - lastPos.y;
            float distSq = dx * dx + dy * dy;
            if (distSq > 25.0f) { // 5 pixels min distance
                lasso_points.push_back(currentPos);
            }
        }
    }

    // Complete selection on mouse release
    if (is_marquee_selecting && ImGui::IsMouseReleased(ImGuiMouseButton_Right)) {
        is_marquee_selecting = false;

        float x1 = fminf(marquee_start.x, marquee_end.x);
        float y1 = fminf(marquee_start.y, marquee_end.y);
        float x2 = fmaxf(marquee_start.x, marquee_end.x);
        float y2 = fmaxf(marquee_start.y, marquee_end.y);

        if ((x2 - x1) >= 5 || (y2 - y1) >= 5) {
            if (edit_mode_active) {
                performMeshElementMarqueeSelection(ctx, x1, y1, x2, y2);
            } else {
                performObjectMarqueeSelection(ctx, x1, y1, x2, y2);
            }
        }
    }
    if (is_lasso_selecting && ImGui::IsMouseReleased(ImGuiMouseButton_Right)) {
        is_lasso_selecting = false;
        if (lasso_points.size() >= 3) {
            if (edit_mode_active) {
                performMeshElementLassoSelection(ctx, lasso_points);
            } else {
                performObjectLassoSelection(ctx, lasso_points);
            }
        }
        lasso_points.clear();
    }

    // Draw selection guides
    if (is_marquee_selecting) {
        drawMarqueeRect();
    }
    if (is_lasso_selecting) {
        drawLassoOutline();
    }
}

void SceneUI::handleDeleteShortcut(UIContext& ctx)
{
    if (!ImGui::IsKeyPressed(ImGuiKey_Delete) &&
        !ImGui::IsKeyPressed(ImGuiKey_X)) return;

    // Use the optimized multi-selection capable triggerDelete
    if (ctx.selection.hasSelection()) {
        triggerDelete(ctx);
    }
}

void SceneUI::handleMouseSelection(UIContext& ctx) {
    if(ctx.scene.rigView.edit_mode)return;
    // Only select if not interacting with UI or Gizmo
    if (ImGui::IsMouseClicked(0)) {
        bool capture = ImGui::GetIO().WantCaptureMouse;
        bool gizmo_over = ImGuizmo::IsOver();
        if (gizmo_over && !ctx.selection.hasSelection()) {
            gizmo_over = false;
        }
        
        //// Detailed logging for diagnostics
        //SCENE_LOG_INFO("Viewport click. Cache: " + std::string(mesh_cache_valid ? "OK" : "NO") +
        //               ", ObjCount: " + std::to_string(ctx.scene.world.objects.size()) +
        //               ", TriToIdx: " + std::to_string(tri_to_index.size()) +
        //               ", Capture=" + std::to_string(capture) +
        //               ", GizmoOver=" + std::to_string(gizmo_over) +
        //               ", HUD=" + std::to_string(hud_captured_mouse) +
        //               ", Dragging=" + std::to_string(is_dragging) +
        //               ", BVH=" + std::string(ctx.scene.bvh ? "yes" : "no"));
                       
        // Spline sources are mesh-free and must be offered the click before
        // the generic ImGui capture guard. The viewport itself is an ImGui
        // window, so WantCaptureMouse is normally true while the cursor is
        // over the valid authoring surface.
        if (MeshEdit::pickProfileSpline(ctx)) {
            return;
        }

        if (!is_dragging) {
            // Ignore click if over UI elements (Window/Panel), Gizmo, or HUD overlay
            if (capture || gizmo_over || hud_captured_mouse) {
                // Reset HUD flag for next frame
                hud_captured_mouse = false;
                return;
            }
        }

        // Studio play test: viewport pointer input is routed through
        // Game::routeStudioPlaytestInput -> module hooks (route_input / flush_input).
        // Nothing is selected while the game runs.
        if (Game::playtestActive() && !Game::playtest().ejected) {
            return;
        }

        // ===========================================================================
        // SELECTION CACHE SYNC (Now centralized in update(), but kept here as safety)
        // ===========================================================================
        if (!mesh_cache_valid) {
            rebuildMeshCache(ctx.scene.world.objects);
        }

        // ===========================================================================
        // CPU VERTEX SYNC FOR PICKING: Triangle::hit() uses vertices[i].position
        // which must be in world space. In Solid/Matcap viewport the Vulkan raster
        // backend uploads getOriginalVertexPosition() + GPU transform, so CPU .position
        // may never have been synced from the TransformHandle. This causes complete
        // selection failure: the ray is in world space but triangles are tested at
        // their local-space positions.
        //
        // Sync when:
        //  - g_bvh_rebuild_pending (transforms changed via gizmo/animation/load)
        //  - !picking_vertices_synced (first click after scene load / cache clear)
        //
        // CRITICAL: Runs in ALL viewport modes (Solid, Matcap, Rendered).
        // ===========================================================================
        extern bool g_bvh_rebuild_pending;
        const bool interactive_selection_fallback = useInteractiveViewportSelectionFallback(ctx, *this);

        // Process lazy sync queue first (objects moved with gizmo).
        ensureCPUSyncForPicking(ctx);

        const bool pending_timeline_selection_sync = g_timeline_selection_sync_pending;

        if (g_bvh_rebuild_pending || !picking_vertices_synced || pending_timeline_selection_sync) {
            int synced_objects = 0;
            if (mesh_cache_valid) {
                // First-click vertex sync used to walk every triangle of every
                // node single-threaded with a per-triangle matrix fetch + 4x4
                // inverse — seconds of stall on dense scenes. Restructured:
                //  - instance sync stays sequential (clones can share source
                //    triangle arrays — not thread-safe),
                //  - per node the final/normal matrices are computed ONCE on
                //    this thread (Transform::getFinal() lazily writes its
                //    cache, so workers must never touch the handle),
                //  - the flat triangle work list is then chunked across
                //    threads with updateTransformedVerticesWith (pure
                //    per-triangle writes, no shared state).
                //  - skinned nodes are EXCLUDED here: their world positions
                //    come from apply_skinning below, and rigid-transforming
                //    them first would just be overwritten (or worse, clobber
                //    a still-valid skinned pose when the skin pass skips).
                for (auto& [obj_name, tris] : mesh_cache) {
                    if (tris.empty()) continue;
                    if (!tris[0].second->getTransformPtr()) continue;

                    // Skinning already owns GeometryDetail::P/N. Rigidly copying
                    // P_orig through the object transform here destroys the live
                    // animated pose immediately before the CPU pick ray. The later
                    // skin pass may legitimately skip on an unchanged pose hash, so
                    // this overwrite must never happen for either facade or flat rigs.
                    if (tris[0].second->hasAnySkinWeights()) continue;
                    
                    // Compare against last synced transform to avoid redundant calculations
                    Transform* t_ptr = tris[0].second->getTransformPtr();
                    Matrix4x4 current_xform = t_ptr->getFinal();
                    auto cache_it = last_synced_transforms.find(obj_name);
                    if (cache_it != last_synced_transforms.end()) {
                        if (cache_it->second == current_xform) {
                            continue; // Skip entire mesh if transform hasn't changed
                        }
                    }
                    
                    // Sync instance's transform first if it is a HittableInstance
                    const int object_index = tris[0].first;
                    if (object_index >= 0 && static_cast<size_t>(object_index) < ctx.scene.world.objects.size()) {
                        if (auto inst = std::dynamic_pointer_cast<HittableInstance>(ctx.scene.world.objects[object_index])) {
                            inst->syncTransformFromSourceTriangles();
                        }
                    }

                    if (tris[0].second->parentMesh && tris[0].second->parentMesh->geometry) {
                        TriangleMesh* pm = tris[0].second->parentMesh.get();
                        size_t vCount = pm->geometry->get_vertex_count();
                        
                        const Vec3* origP = pm->geometry->get_positions_orig();
                        if (!origP) {
                            tris[0].second->getOriginalVertexPosition(0);
                            origP = pm->geometry->get_positions_orig();
                        }
                        const Vec3* origN = pm->geometry->get_normals_orig();
                        if (!origN) {
                            tris[0].second->getOriginalVertexNormal(0);
                            origN = pm->geometry->get_normals_orig();
                        }
                        
                        Vec3* positions = pm->geometry->get_attribute_data_mut<Vec3>("P");
                        Vec3* normals = pm->geometry->get_attribute_data_mut<Vec3>("N");
                        
                        if (origP && origN && positions && normals) {
                            Matrix4x4 normal_xform = t_ptr->getNormalTransform();
                            #pragma omp parallel for num_threads(get_omp_threads_limit()) schedule(static)
                            for (int v = 0; v < (int)vCount; ++v) {
                                positions[v] = current_xform.transform_point(origP[v]);
                                normals[v] = normal_xform.transform_vector(origN[v]).normalize();
                            }
                            
                            for (auto& pair : tris) {
                                pair.second->vertexPositionsDirty = true;
                            }
                        }
                    } else {
                        // Fallback for standalone/legacy triangles
                        const bool skinned_bucket = tris[0].second->hasAnySkinWeights();
                        for (auto& pair : tris) {
                            if (skinned_bucket && pair.second->hasSkinData()) continue;
                            pair.second->updateTransformedVertices();
                        }
                    }
                    
                    last_synced_transforms[obj_name] = current_xform;
                    ++synced_objects;
                }
            } else {
                // Skip foliage tail: InstanceManager always appends at end
                size_t foliage_count = InstanceManager::getInstance().getTotalInstanceCount();
                size_t selectable_count = (foliage_count <= ctx.scene.world.objects.size())
                                              ? (ctx.scene.world.objects.size() - foliage_count)
                                              : ctx.scene.world.objects.size();
                std::unordered_set<const std::vector<std::shared_ptr<Triangle>>*> processed_sources;
                for (size_t si = 0; si < selectable_count; ++si) {
                    const auto& obj = ctx.scene.world.objects[si];
                    if (!obj) continue;
                    auto tri = std::dynamic_pointer_cast<Triangle>(obj);
                    if (tri && tri->getTransformPtr()) {
                        tri->updateTransformedVertices();
                        ++synced_objects;
                        continue;
                    }
                    auto inst = std::dynamic_pointer_cast<HittableInstance>(obj);
                    if (inst && inst->syncTransformFromSourceTriangles()) {
                        ++synced_objects;
                        continue;
                    }
                    if (inst && inst->source_triangles) {
                        if (processed_sources.insert(inst->source_triangles.get()).second) {
                            for (auto& srcTri : *inst->source_triangles) {
                                if (srcTri && srcTri->getTransformPtr()) {
                                    srcTri->updateTransformedVertices();
                                }
                            }
                        }
                        ++synced_objects;
                    }
                }
            }
            picking_vertices_synced = true;
            g_timeline_selection_sync_pending = false;
            // Don't clear g_bvh_rebuild_pending here. Main.cpp's async BVH builder
            // needs it to reconstruct the acceleration structure with updated positions.
            // We only sync vertices for the linear scan / hit tests on this click.
        }

        // ===========================================================================
        // SKINNED MESH FIX: When using GPU rendering with animations,
        // CPU vertices may be out of sync. Force a sync for picking accuracy.
        // Re-skin ONLY when the pose (or a skinned node's root transform)
        // actually changed since the last click-sync — repeated clicks on a
        // paused scene used to re-skin the entire cast every time. The old
        // loop also RTTI-cast every world object including the 2M+ foliage
        // tail; the selection cache buckets already exclude foliage.
        // ===========================================================================
        if (!ctx.scene.animationDataList.empty() &&
            !ctx.renderer.finalBoneMatrices.empty() && mesh_cache_valid) {
            uint64_t skin_hash = 1469598103934665603ull;
            auto mixSkin = [&](uint64_t v) { skin_hash ^= v; skin_hash *= 1099511628211ull; };
            auto mixSkinF = [&](float f) { uint32_t b; std::memcpy(&b, &f, 4); mixSkin(b); };
            const auto& pick_bones = ctx.renderer.finalBoneMatrices;
            mixSkin(pick_bones.size());
            {
                const size_t step = (pick_bones.size() > 16) ? (pick_bones.size() / 16) : 1;
                for (size_t bi = 0; bi < pick_bones.size(); bi += step) {
                    const float* mm = &pick_bones[bi].m[0][0];
                    mixSkinF(mm[3]); mixSkinF(mm[7]); mixSkinF(mm[11]); mixSkinF(mm[0]);
                }
            }

            std::vector<Triangle*> legacy_skin_work;
            std::vector<TriangleMesh*> flat_skin_work;
            std::unordered_set<TriangleMesh*> queued_flat_meshes;
            for (auto& [obj_name, tris] : mesh_cache) {
                if (tris.empty() || !tris[0].second->hasAnySkinWeights()) continue;
                // Root transform joins the hash (apply_skinning output depends
                // on it) and the handle's lazy matrix cache is warmed HERE so
                // the parallel workers below never write to it.
                Matrix4x4 m = tris[0].second->getTransformMatrix();
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 4; ++c) mixSkinF(m.m[r][c]);

                // A direct flat mesh must remain in LOCAL skinned space;
                // TriangleMesh::hit() applies its Transform exactly once. Calling
                // the representative facade's legacy apply_skinning() would bake
                // the root transform into P and make CPU picking double-transform it.
                bool hasDirectFlatMesh = false;
                for (const auto& pair : tris) {
                    const int objectIndex = pair.first;
                    if (objectIndex < 0 ||
                        static_cast<size_t>(objectIndex) >= ctx.scene.world.objects.size()) continue;
                    auto flatMesh = std::dynamic_pointer_cast<TriangleMesh>(
                        ctx.scene.world.objects[static_cast<size_t>(objectIndex)]);
                    if (!flatMesh || !flatMesh->hasSkinWeights()) continue;
                    hasDirectFlatMesh = true;
                    if (queued_flat_meshes.insert(flatMesh.get()).second) {
                        flat_skin_work.push_back(flatMesh.get());
                    }
                }
                if (hasDirectFlatMesh) {
                    continue;
                }

                for (auto& pair : tris) {
                    if (pair.second && pair.second->hasSkinData()) {
                        legacy_skin_work.push_back(pair.second.get());
                    }
                }
            }

            static uint64_t s_last_pick_skin_hash = 0;
            if ((!legacy_skin_work.empty() || !flat_skin_work.empty()) &&
                skin_hash != s_last_pick_skin_hash) {
                for (TriangleMesh* mesh : flat_skin_work) {
                    if (mesh) mesh->applySkinning(pick_bones);
                }

                auto runSkinRange = [&](size_t s, size_t e) {
                    for (size_t i = s; i < e; ++i) {
                        legacy_skin_work[i]->apply_skinning(pick_bones);
                    }
                };
                const size_t kParallelSkinThreshold = 8192;
                unsigned skinThreads = std::thread::hardware_concurrency();
                if (skinThreads == 0) skinThreads = 4;
                if (legacy_skin_work.size() < kParallelSkinThreshold || skinThreads < 2) {
                    runSkinRange(0, legacy_skin_work.size());
                } else {
                    const size_t chunk = (legacy_skin_work.size() + skinThreads - 1) / skinThreads;
                    std::vector<std::future<void>> futures;
                    futures.reserve(skinThreads);
                    for (unsigned t = 0; t < skinThreads; ++t) {
                        const size_t s = t * chunk;
                        const size_t e = (std::min)(s + chunk, legacy_skin_work.size());
                        if (s >= e) break;
                        futures.push_back(std::async(std::launch::async, runSkinRange, s, e));
                    }
                    for (auto& f : futures) f.get();
                }
                s_last_pick_skin_hash = skin_hash;
                SCENE_LOG_INFO("Synced skinned mesh vertices for viewport selection (" +
                               std::to_string(flat_skin_work.size()) + " flat meshes, " +
                               std::to_string(legacy_skin_work.size()) + " legacy tris)");
            }
        }




        // Check if Ctrl is held for multi-selection
        bool ctrl_held = ImGui::GetIO().KeyCtrl;

        // --- RayFusion AS Warmup (seçim hassasiyeti için) ---
        // Seçim CPU BVH uzerinden yapilir. CPU BVH Vulkan RT'nin updateGeometry()
        // gecisindan besleniyor. Dogrudan RayFusion'da AS hic kurulmadi ise BVH
        // eskimis transform'larla calisir → kucuk objeler kayar.
        // ensureRayFusionSceneAS() imza eslesmesini kontrol eder; maliyetsiz.
        {
            auto tryWarmupAS = [](Backend::IBackend* b) {
                if (!b) return;
                if (auto* vba = dynamic_cast<Backend::VulkanBackendAdapter*>(b))
                    vba->ensureRayFusionSceneAS();
            };
            // Only the backend that serves the viewport. RayFusion builds its
            // TLAS into the DEVICE's single TLAS slot; on the render backend
            // that slot is the path tracer's. Warming ctx.backend_ptr rebuilt
            // it whenever the instance signature changed (e.g. a particle pool
            // growing), and on the frame of a switch to Rendered that swapped
            // the path tracer's TLAS out from under in-flight traces: the
            // device loss seen as "TDR on switching to RT while the sim runs".
            tryWarmupAS(g_viewport_backend.get());
        }

        int x, y;
        SDL_GetMouseState(&x, &y);

        float win_w = ImGui::GetIO().DisplaySize.x;
        float win_h = ImGui::GetIO().DisplaySize.y;

        float u = (float)x / win_w;
        float v = (float)y / win_h;
        v = 1.0f - v;


        if (ctx.scene.camera) {

            // Raster draws a deterministic pinhole/ortho projection. Do not
            // let render-only lens distortion or a random aperture sample move
            // the selection ray away from the visible pixel.
            Ray r = interactive_selection_fallback
                ? ctx.scene.camera->get_viewport_ray(u, v)
                : ctx.scene.camera->get_ray(u, v);

            if (CharacterStudio::pick(ctx, r)) return;
            const bool edit_mode_locked =
                mesh_overlay_settings.enabled &&
                mesh_overlay_settings.edit_mode &&
                ctx.selection.mesh_element_mode != MeshElementSelectMode::Object &&
                !active_mesh_edit_object_name.empty();

            const bool sculpt_mode_locked =
                sculpt_mode_state.enabled &&
                mesh_workspace_mode == MeshWorkspaceMode::Sculpt &&
                mesh_overlay_settings.edit_mode &&
                (terrain_sculpt_proxy_active || !sculpt_mode_state.active_target_name.empty());

            if (edit_mode_locked) {
                if (ImGuizmo::IsOver() || ImGuizmo::IsUsing()) {
                    return;
                }

                handleMeshElementSelection(ctx, ImVec2(static_cast<float>(x), static_cast<float>(y)));
                return;
            }

            if (sculpt_mode_locked) {
                if (ImGuizmo::IsOver() || ImGuizmo::IsUsing()) {
                    return;
                }
                return;
            }

            // Check light icons in screen space. A fixed world-space sphere used
            // to grow to a very large pixel footprint as the camera approached,
            // stealing clicks from small nearby objects. Match the visible point
            // light ring instead and let depth resolve genuine overlaps below.
            std::shared_ptr<Light> closest_light = nullptr;
            float closest_t = 1e9f;
            float closest_light_screen_distance = 1e9f;
            int closest_light_index = -1;
            constexpr float light_pick_radius_pixels = 12.0f;

            for (size_t i = 0; i < ctx.scene.lights.size(); ++i) {
                auto& light = ctx.scene.lights[i];
                if (!light || !light->visible) continue;

                ImVec2 light_screen;
                const bool is_ortho = ctx.scene.camera->orthographic &&
                                      viewport_settings.shading_mode != 2;
                if (!projectSelectionPointToScreen(
                        *ctx.scene.camera, ImVec2(win_w, win_h), light->position,
                        light_screen, is_ortho)) {
                    continue;
                }

                const float dx = static_cast<float>(x) - light_screen.x;
                const float dy = static_cast<float>(y) - light_screen.y;
                const float screen_distance = std::sqrt(dx * dx + dy * dy);
                if (screen_distance > light_pick_radius_pixels) continue;

                const float direction_length_sq = r.direction.dot(r.direction);
                if (direction_length_sq <= 1e-8f) continue;
                const float candidate_t =
                    (light->position - r.origin).dot(r.direction) /
                    direction_length_sq;
                if (candidate_t <= 0.001f) continue;

                if (screen_distance < closest_light_screen_distance ||
                    (std::abs(screen_distance - closest_light_screen_distance) < 0.01f &&
                     candidate_t < closest_t)) {
                    closest_light_screen_distance = screen_distance;
                    closest_t = candidate_t;
                    closest_light = light;
                    closest_light_index = static_cast<int>(i);
                }
            }

            // Check for Camera Selection (non-active cameras only)
            std::shared_ptr<Camera> closest_camera = nullptr;
            float closest_camera_t = closest_t;  // Must be closer than light

            for (size_t i = 0; i < ctx.scene.cameras.size(); ++i) {
                auto& cam = ctx.scene.cameras[i];
                if (!cam || cam == ctx.scene.camera) continue;

                Vec3 oc = r.origin - cam->lookfrom;
                float radius = 0.6f;
                float a = r.direction.dot(r.direction);
                float half_b = oc.dot(r.direction);
                float c = oc.dot(oc) - radius * radius;
                float discriminant = half_b * half_b - a * c;

                if (discriminant > 0) {
                    float root = sqrt(discriminant);
                    float temp = (-half_b - root) / a;
                    if (temp < closest_camera_t && temp > 0.001f) {
                        closest_camera_t = temp;
                        closest_camera = cam;
                    }
                }
            }

            // Check for Force Field Selection (Bounding Sphere Intersection for icons)
            std::shared_ptr<Physics::ForceField> closest_force_field = nullptr;
            float closest_force_field_t = closest_camera_t; // Must be closer than lights/cameras

            for (size_t i = 0; i < ctx.scene.force_field_manager.force_fields.size(); ++i) {
                auto& field = ctx.scene.force_field_manager.force_fields[i];
                if (!field || !field->visible) continue;

                Vec3 oc = r.origin - field->position;
                float radius = 0.4f; // Interface icon size
                float a = r.direction.dot(r.direction);
                float half_b = oc.dot(r.direction);
                float c = oc.dot(oc) - radius * radius;
                float discriminant = half_b * half_b - a * c;

                if (discriminant > 0) {
                    float root = sqrt(discriminant);
                    float temp = (-half_b - root) / a;
                    if (temp < closest_force_field_t && temp > 0.001f) {
                        closest_force_field_t = temp;
                        closest_force_field = field;
                    }
                }
            }

            int closest_domain_system_index = -1;
            int closest_domain_index = -1;
            float closest_domain_t = closest_force_field_t;
            int closest_emitter_system_index = -1;
            int closest_emitter_index = -1;
            float closest_emitter_t = closest_force_field_t;
            Vec3 closest_emitter_position(0.0f);

            for (int system_i = 0;
                 system_i < static_cast<int>(ctx.scene.particle_systems.size());
                 ++system_i) {
                auto& system = ctx.scene.particle_systems[
                    static_cast<std::size_t>(system_i)];
                if (!system.visible || !system.runtime) continue;
                auto& emitters = system.runtime->emitters();
                for (int emitter_i = 0;
                     emitter_i < static_cast<int>(emitters.size());
                     ++emitter_i) {
                    const auto& emitter =
                        emitters[static_cast<std::size_t>(emitter_i)];
                    if (emitter.source_mode !=
                            RayTrophiSim::ParticleEmitterSourceMode::Point) {
                        continue;
                    }
                    const RayTrophiSim::ParticleEmitterFrame emitter_frame =
                        system.runtime->resolveParticleEmitterFrame(
                            emitter, timeline.getCurrentFrame());
                    if (emitter_frame.parent_missing) continue;
                    const auto geometry =
                        ParticleEmitterGizmo::makeDirectionalEmitterGeometry(
                            emitter_frame.position,
                            emitter_frame.direction,
                            emitter.speed,
                            emitter.spread);
                    float candidate = 0.0f;
                    const float birth_size = RayTrophiSim::sampleParticleAppearanceLut(
                        system.runtime->appearanceLutRow(emitter.appearance_profile_id),
                        0.0f).size;
                    const float pick_padding = std::max(0.08f, birth_size * 2.0f);
                    if (ParticleEmitterGizmo::intersectDirectionalEmitter(
                            r.origin, r.direction, geometry, pick_padding,
                            candidate) &&
                        candidate < closest_emitter_t) {
                        closest_emitter_t = candidate;
                        closest_emitter_system_index = system_i;
                        closest_emitter_index = emitter_i;
                        closest_emitter_position = emitter_frame.position;
                    }
                }
            }

            auto isNearProjectedDomainEdge = [&](const Vec3& in_min, const Vec3& in_max) -> bool {
                const Vec3 mn = Vec3::min(in_min, in_max);
                const Vec3 mx = Vec3::max(in_min, in_max);
                const Vec3 corners[8] = {
                    Vec3(mn.x, mn.y, mn.z), Vec3(mx.x, mn.y, mn.z),
                    Vec3(mx.x, mx.y, mn.z), Vec3(mn.x, mx.y, mn.z),
                    Vec3(mn.x, mn.y, mx.z), Vec3(mx.x, mn.y, mx.z),
                    Vec3(mx.x, mx.y, mx.z), Vec3(mn.x, mx.y, mx.z)
                };
                const int edges[12][2] = {
                    {0, 1}, {1, 2}, {2, 3}, {3, 0},
                    {4, 5}, {5, 6}, {6, 7}, {7, 4},
                    {0, 4}, {1, 5}, {2, 6}, {3, 7}
                };

                const ImVec2 mouse_pos(static_cast<float>(x), static_cast<float>(y));
                const ImVec2 display_size(win_w, win_h);
                auto distanceToSegment = [](const ImVec2& p, const ImVec2& a, const ImVec2& b) {
                    const float abx = b.x - a.x;
                    const float aby = b.y - a.y;
                    const float apx = p.x - a.x;
                    const float apy = p.y - a.y;
                    const float ab_len_sq = abx * abx + aby * aby;
                    const float t = ab_len_sq > 1e-5f
                        ? std::clamp((apx * abx + apy * aby) / ab_len_sq, 0.0f, 1.0f)
                        : 0.0f;
                    const float cx = a.x + abx * t;
                    const float cy = a.y + aby * t;
                    const float dx = p.x - cx;
                    const float dy = p.y - cy;
                    return std::sqrt(dx * dx + dy * dy);
                };

                const bool isOrtho = ctx.scene.camera->orthographic && viewport_settings.shading_mode != 2;
                float closest_screen_distance = 1e9f;
                for (const auto& edge : edges) {
                    ImVec2 a, b;
                    if (!projectSelectionPointToScreen(*ctx.scene.camera, display_size, corners[edge[0]], a, isOrtho) ||
                        !projectSelectionPointToScreen(*ctx.scene.camera, display_size, corners[edge[1]], b, isOrtho)) {
                        continue;
                    }
                    closest_screen_distance = std::min(closest_screen_distance, distanceToSegment(mouse_pos, a, b));
                }
                return closest_screen_distance <= 10.0f;
            };

            auto intersectDomainAABB = [&](const Vec3& in_min, const Vec3& in_max, float& out_t) -> bool {
                const Vec3 mn = Vec3::min(in_min, in_max);
                const Vec3 mx = Vec3::max(in_min, in_max);
                float tmin = 0.001f;
                float tmax = 1e9f;

                auto testAxis = [&](float origin, float direction, float min_bound, float max_bound) -> bool {
                    if (std::abs(direction) < 1e-8f) {
                        return origin >= min_bound && origin <= max_bound;
                    }
                    float t1 = (min_bound - origin) / direction;
                    float t2 = (max_bound - origin) / direction;
                    if (t1 > t2) std::swap(t1, t2);
                    tmin = std::max(tmin, t1);
                    tmax = std::min(tmax, t2);
                    return tmin <= tmax;
                };

                if (!testAxis(r.origin.x, r.direction.x, mn.x, mx.x)) return false;
                if (!testAxis(r.origin.y, r.direction.y, mn.y, mx.y)) return false;
                if (!testAxis(r.origin.z, r.direction.z, mn.z, mx.z)) return false;
                out_t = tmin;
                return out_t >= 0.001f;
            };

            for (int system_i = 0; system_i < static_cast<int>(ctx.scene.particle_systems.size()); ++system_i) {
                auto& system = ctx.scene.particle_systems[static_cast<std::size_t>(system_i)];
                if (!system.visible || !system.runtime) continue;

                auto& domains = system.runtime->gridDomains();
                for (int domain_i = 0; domain_i < static_cast<int>(domains.size()); ++domain_i) {
                    auto& domain = domains[static_cast<std::size_t>(domain_i)];
                    if (!domain.enabled) continue;

                    Vec3 min_bound = domain.bounds_min;
                    Vec3 max_bound = domain.bounds_max;
                    if (domain.source_mode == RayTrophiSim::SimulationGridDomainSourceMode::ObjectBounds &&
                        !ctx.scene.resolveObjectBoundsForSimulation(domain.source_name, min_bound, max_bound)) {
                        continue;
                    }
                    const Vec3 pad(std::max(0.0f, domain.padding));
                    float domain_t = 0.0f;
                    const Vec3 pick_min = min_bound - pad;
                    const Vec3 pick_max = max_bound + pad;
                    if (isNearProjectedDomainEdge(pick_min, pick_max) &&
                        intersectDomainAABB(pick_min, pick_max, domain_t) &&
                        domain_t < closest_domain_t) {
                        closest_domain_t = domain_t;
                        closest_domain_system_index = system_i;
                        closest_domain_index = domain_i;
                    }
                }
            }

            // ===========================================================================
            // SMART SELECTION: GPU picking (O(1)) with CPU fallback
            // GPU mode: Try pick buffer first, fall back to CPU linear scan
            // CPU mode: Linear scan through mesh_cache with updated vertices
            // ===========================================================================

            HitRecord rec;
            bool hit = false;
            float closest_so_far = 1e9f;
            HitRecord temp_rec;

            // ===============================================================
            // GPU SECIM: KIMLIGI GPU VERIR, YUZEYI CPU.
            //
            // * Ikisi de gerekli, ve nedeni yalnizca hiz degil. Asagidaki her
            //   sey `rec`e bagli -- ucgen, uv, malzeme, terrain_id, alt eleman
            //   -- ve ISIK/KAMERA/ALAN oncelik karsilastirmasi bir MESAFE
            //   ister (`closest_so_far`). GPU bunlarin hicbirini vermiyor;
            //   yalnizca "bu pikselde hangi obje var" diyor.
            //
            // * Eski GPU yolu (`if (false && ...)`) tam da burada sessizce
            //   bozuktu: basariya ulastiginda CPU taramasini ATLIYOR, yani
            //   `closest_so_far` 1e9'da KALIYORDU. Sonuc: sahnedeki herhangi
            //   bir isik/kamera gizmosu, objenin ONUNDE olmasa bile oncelik
            //   karsilastirmasini kazaniyordu. Belirtisi "yanlis obje secildi"
            //   -- yani yolun kapatilma gerekcesi olan belirtinin ta kendisi.
            //
            // O yuzden GPU'nun adlandirdigi objeyi CPU ile bir kez vuruyoruz:
            // tarama O(sahne) degil O(o obje). Kimlik GPU'dan geldigi icin
            // "kucuk obje secilemiyor / yanlis obje seciliyor" sinifi kapanir;
            // yuzey CPU'dan geldigi icin asagisi degismeden calisir.
            //
            // * Ad onbellegi (`mesh_cache`) YOK. Eski yol ID->ad->onbellek
            //   cozumlemesi yapiyordu ve o onbellek bayatliyordu; burada ad
            //   dogrudan `world.objects` uzerinde eslestiriliyor. nodeName bir
            //   GRUPTUR, kimlik degil (cok materyalli import TEK objedir), bu
            //   yuzden esleseni tek tek degil HEPSI vurulur, en yakini alinir.
            extern bool g_optix_rebuild_pending;
            extern bool g_vulkan_rebuild_pending;
            const bool rebuild_pending = g_optix_rebuild_pending || g_vulkan_rebuild_pending;

            std::string gpu_picked_name;
            if (!rebuild_pending) {
                // u,v yukarida (~738) hesaplandi ve v ZATEN cevrildi.
                // `scene.pick_gpu` <-> `scene.pick_ray` uyum taramasi tam bu
                // koordinatlarla yapildi (35 noktada 34 uyum), o yuzden burada
                // koordinat donusumu YOK -- uydurulacak her donusum o olcumu
                // gecersiz kilardi.
                rtapi::GpuPickResult gp;
                const rtapi::Result gr = rtapi::pickObjectGpu(u, v, gp);
                if (gr.ok && gp.ok && gp.hit && !gp.object.empty() &&
                    gp.object.find("ForceField") == std::string::npos &&
                    gp.object.find("Force Field") == std::string::npos) {
                    gpu_picked_name = gp.object;
                }
            }

            if (!gpu_picked_name.empty() && !Core::isObjectLocked(ctx.scene, gpu_picked_name)) {
                for (const auto& obj : ctx.scene.world.objects) {
                    if (!obj) continue;
                    std::string obj_name;
                    if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
                        obj_name = tm->nodeName;
                    } else if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
                        obj_name = tri->getNodeName();
                    }
                    if (obj_name != gpu_picked_name) continue;
                    if(auto mesh=std::dynamic_pointer_cast<TriangleMesh>(obj))RigAuthoring::refreshDeferredCpuMesh(*mesh);
                    if (obj->hit(r, 0.001f, closest_so_far, temp_rec)) {
                        hit = true;
                        closest_so_far = temp_rec.t;
                        rec = temp_rec;
                    }
                }
            }

            // =======================================================================
            // CPU BVH PICKING: Faster fallback for large scenes (e.g. 1.2M triangles)
            // =======================================================================
            // * Buraya dusmenin iki mesru yolu var: GPU secim yolu yok
            //   (Vulkan raster backend'i hazir degil, ya da rebuild bekliyor),
            //   veya GPU bir obje adlandirdi ama isin onu SIYIRDI -- siluet
            //   pikseli. Ikisinde de tam tarama dogru cevabi verir.
            if (!hit) {
                // Lazy CPU BVH refit. Sculpt defers the whole-mesh Embree refit to avoid a
                // freeze on brush release (see g_cpu_bvh_stale); the picking fallback is the
                // first consumer that actually needs an up-to-date BVH, so bring it current
                // here — once — right before we query it. GPU pick handles the common case,
                // so this rarely fires; when it does it's a one-time cost on a click rather
                // than a stall on every brush stroke.
                RigAuthoring::refreshDeferredCpuSkinning(ctx.scene);
                extern bool g_cpu_bvh_stale;
                if (g_cpu_bvh_stale && ctx.scene.bvh) {
                    ctx.renderer.refitBVH(ctx.scene, ctx.render_settings.UI_use_embree);
                    g_cpu_bvh_stale = false;
                }
                // Use BVH in ALL viewport modes. After the vertex sync above,
                // Triangle::hit() uses world-space positions so the BVH's internal
                // AABB pruning may be slightly stale (local-space) but can still
                // return valid hits. We try BVH first for O(log N) performance,
                // then fall back to linear scan if BVH misses or is unavailable.
                if (ctx.scene.bvh && !pending_timeline_selection_sync) {
                    if (ctx.scene.bvh->hit(
                            r, 0.001f, closest_so_far, temp_rec,
                            /*ignore_volumes=*/true)) {
                        hit = true;
                        closest_so_far = temp_rec.t;
                        rec = temp_rec;
                    }
                }
                
                // Fallback to Linear Scan if BVH missed or missing.
                // Linear scan always works because we synced vertices above.
                if (!hit && (pending_timeline_selection_sync || ctx.scene.world.objects.size() < 1000 || !ctx.scene.bvh || interactive_selection_fallback)) {
                    for (const auto& obj : ctx.scene.world.objects) {
                        if (!obj) continue;
                        if (obj->hit(
                                r, 0.001f, closest_so_far, temp_rec,
                                /*ignore_volumes=*/true)) {
                            // Filter ForceField helper meshes and locked objects by resolved hit name.
                            if (temp_rec.triangle) {
                                const std::string& name = temp_rec.triangle->getNodeName();
                                if (name.find("ForceField") != std::string::npos ||
                                    name.find("Force Field") != std::string::npos ||
                                    Core::isObjectLocked(ctx.scene, name)) {
                                    continue;
                                }
                            }
                            hit = true;
                            closest_so_far = temp_rec.t;
                            rec = temp_rec;
                        }
                    }
                }
            }
            
            // Check Gas Volumes (not in main BVH, separate list)
            for (const auto& gas : ctx.scene.gas_volumes) {
                if (gas->hit(r, 0.001f, closest_so_far, temp_rec)) {
                    hit = true;
                    closest_so_far = temp_rec.t;
                    rec = temp_rec;
                }
            }

            // Check VDB Volumes (not in main BVH, separate list)
            for (const auto& vdb : ctx.scene.vdb_volumes) {
                // Simulation cache surfaces are render representations of a
                // domain, not independent authoring objects. They are absent
                // from the hierarchy and must not form an invisible selection
                // shell around meshes/lights inside the domain.
                if (!vdb || vdb->transient) continue;
                if (vdb->hit(r, 0.001f, closest_so_far, temp_rec)) {
                    hit = true;
                    closest_so_far = temp_rec.t;
                    rec = temp_rec;
                }
            }

            // ===========================================================
            // APPLY PICK FOCUS (Using Found Hits)
            // ===========================================================
            if (is_picking_focus) {
                float min_dist = 1e9f;
                bool found_hit = false;

                // Check Object Hit
                if (hit && rec.t < min_dist) {
                    min_dist = rec.t;
                    found_hit = true;
                }
                // Check Light Hit
                if (closest_light && closest_t < min_dist) {
                    min_dist = closest_t;
                    found_hit = true;
                }
                // Check Camera Hit
                if (closest_camera && closest_camera_t < min_dist) {
                    min_dist = closest_camera_t;
                    found_hit = true;
                }
                // Check Force Field Hit
                if (closest_force_field && closest_force_field_t < min_dist) {
                    min_dist = closest_force_field_t;
                    found_hit = true;
                }
                // Check Simulation Domain Hit
                if (closest_domain_index >= 0 && closest_domain_t < min_dist) {
                    min_dist = closest_domain_t;
                    found_hit = true;
                }
                if (closest_emitter_index >= 0 &&
                    closest_emitter_t < min_dist) {
                    min_dist = closest_emitter_t;
                    found_hit = true;
                }

                if (found_hit) {
                    min_dist = std::max(min_dist, 0.05f);
                    ctx.scene.camera->focus_dist = min_dist;
                    ctx.scene.camera->update_camera_vectors();
                    if (ctx.backend_ptr) {
                        ctx.backend_ptr->syncCamera(*ctx.scene.camera);
                        ctx.backend_ptr->resetAccumulation();
                    }
                    ctx.renderer.resetCPUAccumulation();
                   // SCENE_LOG_INFO(std::string("Pick Focus set to: ") + std::to_string(min_dist) + "m");
                }

                is_picking_focus = false;
                ctx.start_render = true;
                return;
            }

            // Priority Selection: ForceField > Camera > Light > Object (by distance)
            if (closest_force_field &&
                closest_force_field_t < closest_so_far &&
                closest_force_field_t < closest_camera_t &&
                closest_force_field_t < closest_t &&
                (closest_emitter_index < 0 ||
                 closest_force_field_t < closest_emitter_t)) {
                if (ctrl_held) {
                    SelectableItem item;
                    item.type = SelectableType::ForceField;
                    item.force_field = closest_force_field;
                    item.name = closest_force_field->name;
                    if (ctx.selection.isSelected(item)) ctx.selection.removeFromSelection(item);
                    else ctx.selection.addToSelection(item);
                } else {
                    ctx.selection.selectForceField(closest_force_field);
                }
                return;
            }

            if (closest_domain_index >= 0 &&
                closest_domain_t < closest_so_far &&
                closest_domain_t < closest_camera_t &&
                closest_domain_t < closest_t &&
                closest_domain_t < closest_force_field_t &&
                (closest_emitter_index < 0 ||
                 closest_domain_t < closest_emitter_t)) {
                auto& system = ctx.scene.particle_systems[static_cast<std::size_t>(closest_domain_system_index)];
                auto& domain = system.runtime->gridDomains()[static_cast<std::size_t>(closest_domain_index)];
                const Vec3 mn = Vec3::min(domain.bounds_min, domain.bounds_max);
                const Vec3 mx = Vec3::max(domain.bounds_min, domain.bounds_max);

                SelectableItem item;
                item.type = SelectableType::SimulationDomain;
                item.particle_system_index = closest_domain_system_index;
                item.simulation_domain_index = closest_domain_index;
                item.name = domain.name;
                item.position = (mn + mx) * 0.5f;
                item.scale = mx - mn;

                ctx.scene.setActiveParticleSystemObject(static_cast<std::size_t>(closest_domain_system_index));
                if (ctrl_held) {
                    if (ctx.selection.isSelected(item)) ctx.selection.removeFromSelection(item);
                    else ctx.selection.addToSelection(item);
                } else {
                    ctx.selection.selectSimulationDomain(closest_domain_system_index, closest_domain_index, domain.name);
                    ctx.selection.selected.position = item.position;
                    ctx.selection.selected.scale = item.scale;
                }
                show_forcefield_tab = true;
                tab_to_focus = "Simulation";
                return;
            }

            if (closest_emitter_index >= 0 &&
                closest_emitter_t < closest_so_far &&
                closest_emitter_t < closest_camera_t &&
                closest_emitter_t < closest_t &&
                closest_emitter_t < closest_force_field_t &&
                (closest_domain_index < 0 ||
                 closest_emitter_t < closest_domain_t)) {
                auto& system = ctx.scene.particle_systems[
                    static_cast<std::size_t>(closest_emitter_system_index)];
                auto& emitter = system.runtime->emitters()[
                    static_cast<std::size_t>(closest_emitter_index)];
                SelectableItem item;
                item.type = SelectableType::ParticleEmitter;
                item.particle_system_index = closest_emitter_system_index;
                item.particle_emitter_index = closest_emitter_index;
                item.name = emitter.name;
                item.position = closest_emitter_position;
                ctx.scene.setActiveParticleSystemObject(
                    static_cast<std::size_t>(closest_emitter_system_index));
                if (ctrl_held) {
                    if (ctx.selection.isSelected(item)) {
                        ctx.selection.removeFromSelection(item);
                    } else {
                        ctx.selection.addToSelection(item);
                    }
                } else {
                    ctx.selection.selectParticleEmitter(
                        closest_emitter_system_index,
                        closest_emitter_index,
                        emitter.name);
                    ctx.selection.selected.position = closest_emitter_position;
                }
                show_forcefield_tab = true;
                tab_to_focus = "Simulation";
                return;
            }

            if (closest_camera && closest_camera_t < closest_so_far && closest_camera_t < closest_t) {
                // Camera is the closest thing clicked
                if (ctrl_held) {
                    SelectableItem item;
                    item.type = SelectableType::Camera;
                    item.camera = closest_camera;
                    item.name = closest_camera->nodeName.empty() ? "Camera" : closest_camera->nodeName;

                    if (ctx.selection.isSelected(item)) {
                        ctx.selection.removeFromSelection(item);
                    } else {
                        ctx.selection.addToSelection(item);
                    }
                } else {
                    ctx.selection.selectCamera(closest_camera);
                }
                return; // Camera selected, done
            }

            if (closest_light && closest_t < closest_so_far) {
                if (ctrl_held) {
                    SelectableItem item;
                    item.type = SelectableType::Light;
                    item.light = closest_light;
                    item.light_index = closest_light_index;
                    item.name = closest_light->nodeName.empty()
                        ? "Light"
                        : closest_light->nodeName;

                    if (ctx.selection.isSelected(item)) {
                        ctx.selection.removeFromSelection(item);
                    } else {
                        ctx.selection.addToSelection(item);
                    }
                } else {
                    ctx.selection.selectLight(
                        closest_light, closest_light_index,
                        closest_light->nodeName.empty()
                            ? "Light"
                            : closest_light->nodeName);
                }
                return;
            }

            // Object-mode fallback: right-button box selection already resolves
            // flat meshes from the canonical hierarchy cache without depending on
            // CPU BVH membership. Reuse that exact path for a left-click point when
            // both GPU picking and CPU surface picking miss. The narrow region keeps
            // normal clicks precise while preventing a newly staged/added flat mesh
            // from becoming unselectable until an Open/Import rebuild occurs.
            if (!hit) {
                constexpr float point_pick_radius = 1.0f;
                performObjectMarqueeSelection(
                    ctx,
                    static_cast<float>(x) - point_pick_radius,
                    static_cast<float>(y) - point_pick_radius,
                    static_cast<float>(x) + point_pick_radius,
                    static_cast<float>(y) + point_pick_radius);
                return;
            }

            if (hit && (rec.t < closest_t)) {

                // --- VDB VOLUME SELECTION ---
                if (rec.vdb_volume) {
                    std::shared_ptr<VDBVolume> found_vdb = nullptr;
                    int index = -1;

                    // Find shared_ptr for this VDB
                    for (size_t i = 0; i < ctx.scene.vdb_volumes.size(); ++i) {
                        if (ctx.scene.vdb_volumes[i].get() == rec.vdb_volume) {
                            found_vdb = ctx.scene.vdb_volumes[i];
                            index = (int)i;
                            break;
                        }
                    }

                    if (found_vdb) {
                        if (ctrl_held) {
                            // Multi-selection
                            SelectableItem item;
                            item.type = SelectableType::VDBVolume;
                            item.vdb_volume = found_vdb;
                            item.vdb_index = index;
                            item.name = found_vdb->name;

                            if (ctx.selection.isSelected(item)) {
                                ctx.selection.removeFromSelection(item);
                            }
                            else {
                                ctx.selection.addToSelection(item);
                            }
                        }
                        else {
                            // Single selection
                            ctx.selection.selectVDBVolume(found_vdb, index, found_vdb->name);
                           // SCENE_LOG_INFO("Selected VDB Volume via viewport: " + found_vdb->name);
                        }
                    }
                }
                
                // --- GAS VOLUME SELECTION ---
                else if (rec.gas_volume) {
                    std::shared_ptr<GasVolume> found_gas = nullptr;
                    int index = -1;

                    // Find shared_ptr for this Gas Volume
                    for (size_t i = 0; i < ctx.scene.gas_volumes.size(); ++i) {
                        if (ctx.scene.gas_volumes[i].get() == rec.gas_volume) {
                            found_gas = ctx.scene.gas_volumes[i];
                            index = (int)i;
                            break;
                        }
                    }

                    if (found_gas) {
                        if (ctrl_held) {
                            // Multi-selection
                            SelectableItem item;
                            item.type = SelectableType::GasVolume;
                            item.gas_volume = found_gas;
                            item.vdb_index = index; // Reuse vdb_index for gas index
                            item.name = found_gas->name;

                            if (ctx.selection.isSelected(item)) {
                                ctx.selection.removeFromSelection(item);
                            }
                            else {
                                ctx.selection.addToSelection(item);
                            }
                        }
                        else {
                            // Single selection
                            ctx.selection.selectGasVolume(found_gas, index, found_gas->name);
                           // SCENE_LOG_INFO("Selected Gas Volume via viewport: " + found_gas->name);
                        }
                    }
                }

                // --- TRIANGLE SELECTION ---
                else if (rec.triangle) {
                    std::shared_ptr<Triangle> found_tri = nullptr;
                    int index = -1;

                    if (!mesh_cache_valid) {
                        rebuildMeshCache(ctx.scene.world.objects);
                    }

                    // Try fast O(1) lookup first with const-correctness
                    auto it = tri_to_index.find(rec.triangle);
                    if (it != tri_to_index.end()) {
                        index = it->second;
                        if (index >= 0 && index < (int)ctx.scene.world.objects.size()) {
                            found_tri = std::dynamic_pointer_cast<Triangle>(ctx.scene.world.objects[index]);
                            if (!found_tri) {
                                for (const auto& kv : mesh_cache) {
                                    for (const auto& pair : kv.second) {
                                        if (pair.second && pair.second.get() == rec.triangle) {
                                            found_tri = pair.second;
                                            break;
                                        }
                                    }
                                    if (found_tri) break;
                                }
                            }
                        }
                    }

                    if (found_tri && !Core::isObjectLocked(ctx.scene, found_tri->getNodeName())) {
                        if (ctrl_held) {
                            SelectableItem item;
                            item.type = SelectableType::Object;
                            item.object = found_tri;
                            item.object_index = index;
                            item.name = found_tri->getNodeName();

                            if (ctx.selection.isSelected(item)) {
                                ctx.selection.removeFromSelection(item);
                            } else {
                                ctx.selection.addToSelection(item);
                            }
                        } else {
                            ctx.selection.selectObject(found_tri, index, found_tri->getNodeName());
                           // SCENE_LOG_INFO("Selected via CPU Viewport: " + found_tri->nodeName);

                            TerrainObject* terrain = found_tri->terrain_id >= 0
                                ? TerrainManager::getInstance().getTerrain(found_tri->terrain_id)
                                : nullptr;
                            std::string tName = found_tri->getNodeName();
                            if (!terrain && tName.find("Terrain_") == 0) {
                                size_t chunkPos = tName.find("_Chunk");
                                if (chunkPos != std::string::npos) {
                                    tName = tName.substr(0, chunkPos);
                                }
                                terrain = TerrainManager::getInstance().getTerrainByName(tName);
                            }
                            if (terrain) {
                                terrain_brush.active_terrain_id = terrain->id;
                                show_terrain_tab = true;
                            }
                        }
                    } else {
                        SCENE_LOG_INFO("Selection: BVH hit stale triangle - falling back to linear scan");
                        if (!mesh_cache_valid) {
                            rebuildMeshCache(ctx.scene.world.objects);
                        }
                        HitRecord retry_rec;
                        float retry_closest = 1e9f;
                        bool retry_hit = false;
                        for (const auto& obj : ctx.scene.world.objects) {
                            if (!obj) continue;
                            if (obj->hit(
                                    r, 0.001f, retry_closest, retry_rec,
                                    /*ignore_volumes=*/true)) {
                                if (retry_rec.triangle) {
                                    const std::string& retry_name = retry_rec.triangle->getNodeName();
                                    if (retry_name.find("ForceField") != std::string::npos ||
                                        retry_name.find("Force Field") != std::string::npos) {
                                        continue;
                                    }
                                }
                                retry_hit = true;
                                retry_closest = retry_rec.t;
                            }
                        }
                        if (retry_hit && retry_rec.triangle) {
                            auto it2 = tri_to_index.find(retry_rec.triangle);
                            if (it2 != tri_to_index.end()) {
                                int idx2 = it2->second;
                                if (idx2 >= 0 && idx2 < (int)ctx.scene.world.objects.size()) {
                                    auto retry_tri = std::dynamic_pointer_cast<Triangle>(ctx.scene.world.objects[idx2]);
                                    if (!retry_tri) {
                                        for (const auto& kv : mesh_cache) {
                                            for (const auto& pair : kv.second) {
                                                if (pair.second && pair.second.get() == retry_rec.triangle) {
                                                    retry_tri = pair.second;
                                                    break;
                                                }
                                            }
                                            if (retry_tri) break;
                                        }
                                    }
                                    if (retry_tri) {
                                        ctx.selection.selectObject(retry_tri, idx2, retry_tri->getNodeName());
                                       // SCENE_LOG_INFO("Selected via linear fallback: " + retry_tri->nodeName);
                                    }
                                }
                            }
                        }
                    }
                }
                // --- FLAT/PROXY DIRECT-MESH SELECTION ---
                // A dense mesh stored directly in world.objects as a single TriangleMesh reports
                // HitRecord.tri_mesh (no facade pointer). Resolve its representative facade and
                // select it like any object so gizmo/properties/transform treat it normally.
                else if (rec.tri_mesh) {
                    if (!mesh_cache_valid) rebuildMeshCache(ctx.scene.world.objects);
                    auto repIt = direct_mesh_rep_by_ptr.find(rec.tri_mesh);
                    std::shared_ptr<Triangle> found_tri =
                        (repIt != direct_mesh_rep_by_ptr.end()) ? repIt->second : nullptr;
                    std::shared_ptr<TriangleMesh> found_mesh;
                    int direct_index = -1;

                    for (size_t i = 0; i < ctx.scene.world.objects.size(); ++i) {
                        auto world_mesh = std::dynamic_pointer_cast<TriangleMesh>(ctx.scene.world.objects[i]);
                        if (world_mesh && world_mesh.get() == rec.tri_mesh) {
                            found_mesh = world_mesh;
                            direct_index = static_cast<int>(i);
                            break;
                        }
                    }

                    // A live import/topology swap can produce a valid flat hit
                    // before the UI representative cache is refreshed. Resolve the
                    // canonical world mesh by identity and create only the single
                    // lightweight selection handle needed by the legacy gizmo API.
                    if (!found_tri) {
                        if (found_mesh) {
                            auto& world_mesh = found_mesh;
                            const size_t faceCount = world_mesh->geometry
                                ? world_mesh->geometry->indices.size() / 3
                                : 0;
                            const uint32_t repFace = faceCount > 0
                                ? (std::min)(rec.tri_face, static_cast<uint32_t>(faceCount - 1))
                                : 0u;
                            found_tri = std::make_shared<Triangle>(world_mesh, repFace);
                            const std::string cacheName = world_mesh->nodeName.empty()
                                ? "Unnamed"
                                : world_mesh->nodeName;
                            direct_mesh_rep_by_ptr[world_mesh.get()] = found_tri;
                            direct_mesh_nodes[cacheName] = DirectMeshNode{ world_mesh, direct_index, found_tri };
                            mesh_cache[cacheName].push_back({ direct_index, found_tri });
                            tri_to_index[found_tri.get()] = direct_index;
                        }
                    }

                    if (found_tri && found_mesh) {
                        // ★★★★★ INDEKS TAZE TARAMADAN GELIR, ONBELLEKTEN DEGIL.
                        //
                        //   Eski hali onbellegi TERCIH ediyordu:
                        //     index = tri_to_index.count(found_tri) ? tri_to_index[...]
                        //                                           : direct_index;
                        //   Oysa `direct_index` hemen yukarida, BU TIKTA, kimlik
                        //   karsilastirmasiyla (`world_mesh.get() == rec.tri_mesh`)
                        //   GUNCEL `world.objects` uzerinden bulunmustu. Yani
                        //   otoriter olan deger, bayat olabilecek bir onbellegin
                        //   YEDEGI yapilmisti.
                        //
                        // ★★★★ Belirti tam olarak buydu (olculdu 2026-09-16):
                        //   "isaret edilen obje ile secilen obje KONUMLARI farkli,
                        //   cok nadir tutarli". `object_index` dogrudan
                        //   `world.objects`e indeks olarak kullaniliyor, yani bayat
                        //   bir indeks gizmoyu BASKA BIR OBJENIN uzerine oturtur --
                        //   isabet, mesh ve AD dogru oldugu halde. Ayni olcumde
                        //   `linear_flat_object` DOGRU geliyordu; yanlis olan tek
                        //   sey indeksti.
                        //
                        // ★★★ Onbellekler ham POINTER ile anahtarlanmis ve 710
                        //   nesneli bir sahnede `world.objects` yeniden kuruluyor
                        //   (scatter, import, gizleme). Pointer geri donusebilir,
                        //   indeks kaymistir: "cok nadir tutarli" tam olarak
                        //   bayat indeksin tesadufen hala dogru oldugu durumdur.
                        //
                        // ★★ Onbellek SILINMIYOR, DUZELTILIYOR: dogru degeri geri
                        //   yaziyoruz ki bir sonraki tik da dogru olsun. Bir cache
                        //   isabeti cagiranin bekledigi seyi dondurmek zorundadir.
                        auto idxIt = tri_to_index.find(found_tri.get());
                        int index = direct_index >= 0
                            ? direct_index
                            : ((idxIt != tri_to_index.end()) ? idxIt->second : -1);
                        if (direct_index >= 0) tri_to_index[found_tri.get()] = direct_index;
                        const std::string& name = rec.tri_mesh->nodeName;
                        if (ctrl_held) {
                            SelectableItem item;
                            item.type = SelectableType::Object;
                            item.object = found_tri;
                            item.mesh_object = found_mesh;
                            item.mesh_face_index = rec.tri_face;
                            item.object_index = index;
                            item.name = name;
                            if (ctx.selection.isSelected(item)) ctx.selection.removeFromSelection(item);
                            else ctx.selection.addToSelection(item);
                        } else {
                            ctx.selection.selectObject(found_mesh, index, name, rec.tri_face, found_tri);

                            // ★ Terrain is a FLAT mesh, so a viewport click on it lands here —
                            // not in the facade branch above, which is the only other place that
                            // bound the terrain tools. Bind by the persistent id carried on the
                            // mesh (the facade inherits it), with the legacy name path kept for
                            // old data, exactly like the facade and hierarchy paths do.
                            const int terrainId = rec.tri_mesh->terrain_id;
                            TerrainObject* terrain = terrainId >= 0
                                ? TerrainManager::getInstance().getTerrain(terrainId)
                                : nullptr;
                            if (!terrain && name.rfind("Terrain_", 0) == 0) {
                                std::string tName = name;
                                const size_t chunkPos = tName.find("_Chunk");
                                if (chunkPos != std::string::npos) tName = tName.substr(0, chunkPos);
                                terrain = TerrainManager::getInstance().getTerrainByName(tName);
                            }
                            if (terrain) {
                                terrain_brush.active_terrain_id = terrain->id;
                                show_terrain_tab = true;
                            }
                        }
                    }
                }
                else if (closest_camera && closest_camera_t < closest_t) {
                    // Camera is closer than light
                    if (ctrl_held) {
                        SelectableItem item;
                        item.type = SelectableType::Camera;
                        item.camera = closest_camera;
                        item.name = "Camera";

                        if (ctx.selection.isSelected(item)) {
                            ctx.selection.removeFromSelection(item);
                        }
                        else {
                            ctx.selection.addToSelection(item);
                        }
                    }
                    else {
                        ctx.selection.selectCamera(closest_camera);
                    }
                }
                else if (closest_light) {
                    if (ctrl_held) {
                        SelectableItem item;
                        item.type = SelectableType::Light;
                        item.light = closest_light;
                        item.light_index = closest_light_index;
                        item.name = "Light";

                        if (ctx.selection.isSelected(item)) {
                            ctx.selection.removeFromSelection(item);
                        }
                        else {
                            ctx.selection.addToSelection(item);
                        }
                    }
                    else {
                        ctx.selection.selectLight(closest_light);
                    }
                }
                else {
                    // Clicked on empty space - clear selection only if Ctrl is not held
                    if (!ctrl_held) {
                        ctx.selection.clearSelection();
                    }
                }
            }
        }
    }
}

// ============================================================================
// Delete Operation (Shared by Menu and Key Shortcut)
// ============================================================================
// OPTIMIZED VERSION - O(n) instead of O(n�)
void SceneUI::triggerDelete(UIContext& ctx) {
    if (AudioUI::editSelection(ctx, false)) return;
    if(ctx.scene.rigView.edit_mode)return;
    if (!ctx.selection.hasSelection()) return;

    // Collect all items to delete (supports multi-selection)
    std::vector<SelectableItem> items_to_delete = ctx.selection.multi_selection;

    // OPTIMIZATION: Collect ALL hittable pointers to delete into a single set for O(1) lookup
    // Using Hittable* (base class) for type safety
    std::unordered_set<Hittable*> objects_to_delete;
    std::vector<std::string> deleted_names;
    std::vector<std::pair<std::string, std::vector<std::shared_ptr<Triangle>>>> undo_data;

    int deleted_spline_count = 0;
    for (const auto& item : items_to_delete) {
        if (item.type == SelectableType::Object && item.spline_object &&
            MeshEdit::deleteSplineObject(ctx, history, item.spline_object)) {
            ++deleted_spline_count;
        }
    }

    // ===========================================================================
    // VDB VOLUME DELETION
    // ===========================================================================
    bool vdb_deleted = false;
    for (const auto& item : items_to_delete) {
        if (item.type == SelectableType::VDBVolume && item.vdb_volume) {
            // Unload GPU resources
            item.vdb_volume->unload();

            // Remove from Scene VDB list
            if (ctx.scene.removeVDBVolume(item.vdb_volume)) {
                vdb_deleted = true;
                SCENE_LOG_INFO("Deleted VDB Volume: " + item.vdb_volume->name);
            }

            // Also ensure it is removed from world.objects (Hittable list)
            // This is handled generically below if we add it to objects_to_delete, 
            // OR we can explicitly remove it here.
            // Since VDBVolume is a Hittable, forcing it into objects_to_delete is safest.
            objects_to_delete.insert(item.vdb_volume.get());
        }
    }

    if (vdb_deleted) {
        ctx.renderer.resetCPUAccumulation();
    }

    // ===========================================================================
    // GAS VOLUME DELETION
    // ===========================================================================
    bool gas_deleted = false;
    for (const auto& item : items_to_delete) {
        if (item.type == SelectableType::GasVolume && item.gas_volume) {
            // Unload GPU resources
            item.gas_volume->freeGPUResources();

            // Remove from Scene Gas list
            if (ctx.scene.removeGasVolume(item.gas_volume)) {
                gas_deleted = true;
                SCENE_LOG_INFO("Deleted Gas Volume: " + item.gas_volume->name);
            }

            // GasVolume is a Hittable, must be removed from world.objects
            objects_to_delete.insert(item.gas_volume.get());
        }
    }

    if (gas_deleted) {
        ctx.renderer.resetCPUAccumulation();
    }

    // ===========================================================================
    // FORCE FIELD DELETION
    // ===========================================================================
    int ff_deleted_count = 0;
    for (const auto& item : items_to_delete) {
        if (item.type == SelectableType::ForceField && item.force_field) {
            if (ctx.scene.removeForceField(item.force_field)) {
                ff_deleted_count++;
                SCENE_LOG_INFO("Deleted Force Field: " + item.force_field->name);
            }
        }
    }

    if (ff_deleted_count > 0) {
        // Reset accumulation if needed (force fields might affect visual simulation)
        ctx.renderer.resetCPUAccumulation();
        if (ctx.backend_ptr) ctx.backend_ptr->resetAccumulation();
    }

    std::vector<int> particle_system_indices_to_delete;
    for (const auto& item : items_to_delete) {
        if (item.type == SelectableType::ParticleSystem && item.particle_system_index >= 0) {
            particle_system_indices_to_delete.push_back(item.particle_system_index);
        }
    }
    std::sort(particle_system_indices_to_delete.begin(), particle_system_indices_to_delete.end(), std::greater<int>());
    particle_system_indices_to_delete.erase(
        std::unique(particle_system_indices_to_delete.begin(), particle_system_indices_to_delete.end()),
        particle_system_indices_to_delete.end());

    int particle_system_deleted_count = 0;
    for (int index : particle_system_indices_to_delete) {
        if (ctx.scene.removeParticleSystemObject(static_cast<std::size_t>(index))) {
            ++particle_system_deleted_count;
            SCENE_LOG_INFO("Deleted Particle System #" + std::to_string(index));
        }
    }

    if (particle_system_deleted_count > 0) {
        ctx.renderer.resetCPUAccumulation();
        if (ctx.backend_ptr) ctx.backend_ptr->resetAccumulation();
    }

    std::vector<std::pair<int, int>> simulation_domains_to_delete;
    for (const auto& item : items_to_delete) {
        if (item.type == SelectableType::SimulationDomain &&
            item.particle_system_index >= 0 &&
            item.simulation_domain_index >= 0) {
            simulation_domains_to_delete.emplace_back(item.particle_system_index, item.simulation_domain_index);
        }
    }
    std::sort(simulation_domains_to_delete.begin(), simulation_domains_to_delete.end(),
        [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second > b.second;
        });
    simulation_domains_to_delete.erase(
        std::unique(simulation_domains_to_delete.begin(), simulation_domains_to_delete.end()),
        simulation_domains_to_delete.end());

    // Selection drives the domain authoring overlay. Clear it before detaching
    // the RT volume/compute buffers so no later UI pass in this frame can draw
    // or manipulate an index whose domain has already been erased. This also
    // makes hierarchy-context deletion and viewport Del share identical gizmo
    // lifetime semantics.
    if (!simulation_domains_to_delete.empty()) {
        ctx.selection.clearSelection();
    }

    int simulation_domain_deleted_count = 0;
    for (const auto& [system_index, domain_index] : simulation_domains_to_delete) {
        if (system_index < 0 || system_index >= static_cast<int>(ctx.scene.particle_systems.size())) {
            continue;
        }
        auto& system = ctx.scene.particle_systems[static_cast<std::size_t>(system_index)];
        if (!system.runtime ||
            domain_index < 0 ||
            domain_index >= static_cast<int>(system.runtime->gridDomains().size())) {
            continue;
        }
        const std::string domain_name = system.runtime->gridDomains()[static_cast<std::size_t>(domain_index)].name;
        // Domain removal invalidates RT volume and dense-compute device
        // addresses. Drain the active backend before SceneData detaches and
        // destroys those resources.
        extern std::unique_ptr<Backend::IBackend> g_backend;
        extern std::unique_ptr<Backend::IViewportBackend> g_viewport_backend;
        Backend::IBackend* render_backend = g_backend
            ? g_backend.get() : ctx.backend_ptr;
        Backend::IBackend* viewport_backend = g_viewport_backend
            ? static_cast<Backend::IBackend*>(g_viewport_backend.get())
            : nullptr;
        if (render_backend) render_backend->waitForCompletion();
        if (viewport_backend && viewport_backend != render_backend)
            viewport_backend->waitForCompletion();

        // Live dense gas/fluid fields publish borrowed VkBuffer device
        // addresses to Vulkan RT. Rendering is drained above; invalidate those
        // borrowed views before the owning compute buffers are destroyed.
        // The remaining domains republish valid addresses on the next render
        // synchronization.
        ctx.scene.invalidateSimulationDenseGpuAddresses();
        bool rebuilt_vulkan_without_domain = false;
        auto detach_render_consumer = [&]() {
            auto* vulkan_backend =
                dynamic_cast<Backend::VulkanBackendAdapter*>(render_backend);
            if (!vulkan_backend) {
                return;
            }

            // Two-phase destruction: rebuild RT topology while the removed
            // domain's solver buffers are still alive. Only after this callback
            // returns does SceneData release those buffers. This closes the
            // old one-frame window where an existing TLAS/descriptor could
            // still dereference a buffer already destroyed by SimComputeVk.
            vulkan_backend->rebuildAccelerationStructure();
            vulkan_backend->updateGeometry(ctx.scene.world.objects);
            syncVDBVolumesToGPU(ctx);
            vulkan_backend->resetAccumulation();
            rebuilt_vulkan_without_domain = true;
        };

        if (ctx.scene.removeSimulationGridDomain(
                static_cast<std::size_t>(system_index),
                static_cast<std::size_t>(domain_index),
                detach_render_consumer)) {
            ++simulation_domain_deleted_count;
            SCENE_LOG_INFO("Deleted Simulation Domain: " + domain_name);
        }
        if (rebuilt_vulkan_without_domain) {
            // SceneData raises this flag conservatively for callers that defer
            // topology work. This path has already rebuilt atomically above.
            extern bool g_vulkan_rebuild_pending;
            g_vulkan_rebuild_pending = false;
        }
    }

    if (simulation_domain_deleted_count > 0) {
        ctx.renderer.resetCPUAccumulation();
        if (ctx.backend_ptr) ctx.backend_ptr->resetAccumulation();
    }

    // Build mesh cache once if needed
    if (!mesh_cache_valid) rebuildMeshCache(ctx.scene.world.objects);

    // First pass: Collect all triangles to delete
    for (const auto& item : items_to_delete) {
        if (item.type == SelectableType::Object && item.object) {
            std::string deleted_name = item.name;

            auto cache_it = mesh_cache.find(deleted_name);
            if (cache_it != mesh_cache.end()) {
                std::vector<std::shared_ptr<Triangle>> tris_for_undo;
                for (auto& pair : cache_it->second) {
                    pair.second->visible = false;
                    tris_for_undo.push_back(pair.second);
                    // Flat (direct SoA) node: the flip above only hides the throwaway REP FACADE
                    // (mesh_cache's UI handle) — the real TriangleMesh sitting in world.objects
                    // never got touched, so the HUD flat-triangle count, a fresh backend rebuild,
                    // and any other consumer scanning world.objects for visible geometry all kept
                    // seeing the "deleted" object as fully alive. Hide the actual mesh directly.
                    // A multi-material import shares one nodeName across SEVERAL TriangleMesh
                    // objects (one per material), each with its own rep in cache_it->second —
                    // hide every one of them via parentMesh, not just a single direct_mesh_nodes
                    // entry (which only ever tracks the LAST material seen during cache rebuild
                    // and would leave the other materials' geometry visible).
                    if (pair.second->parentMesh) {
                        pair.second->parentMesh->visible = false;
                    }
                }

                if (!tris_for_undo.empty()) {
                    ctx.scene.markObjectPendingDelete(deleted_name);
                    deleted_names.push_back(deleted_name);
                    undo_data.push_back({ deleted_name, std::move(tris_for_undo) });
                }
            }
            setSelectionSceneNodeLocalVisibility(ctx, deleted_name, false);
        }
    }

    // OPTIMIZATION: Single remove_if pass for ALL objects - O(n) instead of O(n�)
    // CRITICAL: Using raw pointer .get() instead of dynamic_pointer_cast for massive speedup
    // dynamic_pointer_cast does RTTI check on every call = very slow on 4M objects
    // We already know exact pointers from mesh_cache, so just compare raw pointers
    if (!objects_to_delete.empty()) {
        auto& objs = ctx.scene.world.objects;
        objs.erase(
            std::remove_if(objs.begin(), objs.end(), [&](const std::shared_ptr<Hittable>& h) {
                // Fast O(1) lookup - no RTTI, just pointer comparison with base class
                return objects_to_delete.count(h.get()) > 0;
                }),
            objs.end()
        );
    }

    if (vdb_deleted || gas_deleted) {
        ctx.selection.clearSelection();
        const bool activeVulkanRT =
            (g_backend && dynamic_cast<Backend::VulkanBackendAdapter*>(g_backend.get()) != nullptr) ||
            (ctx.backend_ptr && dynamic_cast<Backend::VulkanBackendAdapter*>(ctx.backend_ptr) != nullptr);

        // Now that world.objects no longer contains the deleted volume, sync the
        // volume SSBO and force Vulkan TLAS rebuild. Syncing before the erase left
        // the stale AABB instance alive until a backend switch rebuilt everything.
        if (ctx.backend_ptr) {
            syncVDBVolumesToGPU(ctx);
            if (gas_deleted) {
                ctx.renderer.updateBackendGasVolumes(ctx.scene);
            }
            ctx.backend_ptr->resetAccumulation();
        }
        if (activeVulkanRT) {
            extern bool g_vulkan_rebuild_pending;
            g_vulkan_rebuild_pending = true;
        }
        ctx.renderer.resetCPUAccumulation();
        ctx.start_render = true;
        g_ProjectManager.markModified();
    }

    // Track deletions in ProjectManager (batch update)
    auto& proj_data = g_ProjectManager.getProjectData();
    for (const auto& deleted_name : deleted_names) {
        // Check Imported Models
        bool found = false;
        for (auto& model : proj_data.imported_models) {
            std::string prefix = std::to_string(model.id) + "_";
            if (deleted_name.find(prefix) == 0) {
                model.deleted_objects.push_back(deleted_name);
                found = true;
                break;
            }
            for (const auto& obj_inst : model.objects) {
                if (obj_inst.node_name == deleted_name) {
                    model.deleted_objects.push_back(deleted_name);
                    found = true;
                    break;
                }
            }
            if (found) break;
        }

        // Check Procedural Objects
        if (!found) {
            auto it = std::remove_if(proj_data.procedural_objects.begin(), proj_data.procedural_objects.end(),
                [&](const ProceduralObjectData& p) { return p.display_name == deleted_name; });
            proj_data.procedural_objects.erase(it, proj_data.procedural_objects.end());
        }

        // Check Water Surfaces - remove from WaterManager if name matches
        auto& water_surfaces = WaterManager::getInstance().getWaterSurfaces();
        for (auto& surf : water_surfaces) {
            if (surf.name == deleted_name) {
                // Don't call removeWaterSurface here - triangles already removed above
                // Just mark for removal from water_surfaces vector
                surf.id = -1; // Mark for removal
                break;
            }
        }
    }

    // Remove marked water surfaces
    auto& water_surfaces = WaterManager::getInstance().getWaterSurfaces();
    water_surfaces.erase(
        std::remove_if(water_surfaces.begin(), water_surfaces.end(),
            [](const WaterSurface& s) { return s.id == -1; }),
        water_surfaces.end()
    );

    // Record undo commands
    for (auto& [name, tris] : undo_data) {
        history.record(std::make_unique<DeleteObjectCommand>(name, tris));
    }

    // Handle light deletions
    int deleted_lights = 0;
    for (const auto& item : items_to_delete) {
        if (item.type == SelectableType::Light && item.light) {
            auto& lights = ctx.scene.lights;
            auto it = std::find(lights.begin(), lights.end(), item.light);
            if (it != lights.end()) {
                history.record(std::make_unique<DeleteLightCommand>(item.light));
                lights.erase(it);
                deleted_lights++;
            }
        }
    }

    // ===========================================================================
    // Handle camera deletions
    // ===========================================================================
    int deleted_cameras = 0;
    for (const auto& item : items_to_delete) {
        if (item.type == SelectableType::Camera && item.camera) {
            // Safety checks are in removeCamera method
            if (ctx.scene.cameras.size() <= 1) {
                SCENE_LOG_WARN("Cannot delete the last camera in scene");
                continue;
            }

            // Check if this is the active camera
            if (item.camera == ctx.scene.camera) {
                SCENE_LOG_WARN("Cannot delete the active camera. Switch to another camera first.");
                continue;
            }

            // Remove camera
            if (ctx.scene.removeCamera(item.camera)) {
                deleted_cameras++;
                SCENE_LOG_INFO("Camera deleted successfully");
            }
        }
    }

    // Only rebuild once after all deletions are done
    int deleted_objects = static_cast<int>(deleted_names.size());
    if (deleted_objects > 0 || deleted_lights > 0 || deleted_cameras > 0 ||
        particle_system_deleted_count > 0 || simulation_domain_deleted_count > 0 ||
        deleted_spline_count > 0) {
        ctx.selection.clearSelection();
        g_ProjectManager.markModified();

        // Keep UI caches warm; object tombstones are hidden by name instead of forcing
        // a full mesh cache rebuild for large scenes.
        for (const auto& name : deleted_names) {
            auto countIt = cached_triangle_count_by_object.find(name);
            if (countIt != cached_triangle_count_by_object.end()) {
                if (cached_scene_triangle_count >= countIt->second) {
                    cached_scene_triangle_count -= countIt->second;
                }
                cached_triangle_count_by_object.erase(countIt);
            }

            mesh_cache.erase(name);
            bbox_cache.erase(name);
            material_slots_cache.erase(name);
            // Flat node: also drop the direct-mesh rep caches, or a click on the
            // tombstoned object (stale BVH window) resolves through the old rep.
            auto dmn_it = direct_mesh_nodes.find(name);
            if (dmn_it != direct_mesh_nodes.end()) {
                if (dmn_it->second.mesh) {
                    direct_mesh_rep_by_ptr.erase(dmn_it->second.mesh.get());
                }
                direct_mesh_nodes.erase(dmn_it);
            }
        }
        mesh_ui_cache.erase(
            std::remove_if(mesh_ui_cache.begin(), mesh_ui_cache.end(),
                [&](const auto& entry) {
                    return std::find(deleted_names.begin(), deleted_names.end(), entry.first) != deleted_names.end();
                }),
            mesh_ui_cache.end());
        last_scene_obj_count = ctx.scene.world.objects.size();

        if (deleted_objects > 0) {
            // Only mesh/object deletion changes triangle picking. Particle
            // systems and simulation domains have no triangle entries; running
            // this for a domain teardown needlessly touches shared scene caches
            // during the Vulkan two-phase resource transition.
            rebuildTriToIndex(ctx.scene.world.objects);

            extern bool g_cpu_sync_pending;
            for (const auto& name : deleted_names) {
                setSelectionObjectVisibility(ctx, name, false);
            }
            ctx.renderer.resetCPUAccumulation();
            if (selectionHasGpuRenderBackend(ctx)) {
                g_cpu_sync_pending = true;
            } else {
                // CPU render mode: Embree renders from the built BVH, not the visible
                // flags — without a rebuild the soft-deleted object keeps rendering
                // (the build pass skips !visible objects, so a rebuild removes it).
                extern bool g_bvh_rebuild_pending;
                g_bvh_rebuild_pending = true;
            }
            ctx.start_render = true;

            // A regular object delete is a SOFT delete (visible=false + pending-delete tombstone;
            // world.objects isn't physically shrunk until the next save) — so world.objects.size()
            // doesn't change here. Several systems gate an "did the scene actually change" decision
            // on g_scene_geometry_generation instead of (or in addition to) object count:
            // refreshSceneGeometryStats's HUD cache, and the Solid→Rendered switch's
            // geometryChangedSinceSolid check that decides whether to force a full Vulkan RT
            // updateGeometry/TLAS rebuild (Main.cpp). Without this bump both silently concluded
            // "nothing changed" after a delete and kept serving pre-delete state — the deleted
            // object stayed in the HUD triangle count, and switching Solid→Vulkan RT after a
            // Solid-mode delete skipped the full rebuild that would have caught up.
            extern std::atomic<uint64_t> g_scene_geometry_generation;
            extern bool g_geometry_dirty;
            g_scene_geometry_generation.fetch_add(1, std::memory_order_release);
            g_geometry_dirty = true;
        }

        // Update lights if any were deleted
        if (deleted_lights > 0) {
            syncSelectionSceneState(ctx, true, false);
        }

        // Update GPU camera if cameras changed
        if (deleted_cameras > 0 && ctx.scene.camera) {
            syncSelectionSceneState(ctx, false, true);
        }

        // ===========================================================================
        // AUTO-CLEANUP TIMELINE TRACKS FOR DELETED ENTITIES
        // ===========================================================================
        // Remove timeline tracks for deleted objects/lights/cameras
        // This prevents orphan keyframes from cluttering the timeline
        for (const auto& deleted_name : deleted_names) {
            auto it = ctx.scene.timeline.tracks.find(deleted_name);
            if (it != ctx.scene.timeline.tracks.end()) {
                ctx.scene.timeline.tracks.erase(it);
            }
        }

        // Also clean up deleted lights and cameras from timeline
        for (const auto& item : items_to_delete) {
            if (item.type == SelectableType::Light && item.light) {
                auto it = ctx.scene.timeline.tracks.find(item.light->nodeName);
                if (it != ctx.scene.timeline.tracks.end()) {
                    ctx.scene.timeline.tracks.erase(it);
                }
            }
            else if (item.type == SelectableType::Camera && item.camera) {
                auto it = ctx.scene.timeline.tracks.find(item.camera->nodeName);
                if (it != ctx.scene.timeline.tracks.end()) {
                    ctx.scene.timeline.tracks.erase(it);
                }
            }
        }

        ctx.start_render = true;
    }
}

// ============================================================================
// MARQUEE (BOX) SELECTION
// ============================================================================
void SceneUI::drawMarqueeRect() {
    if (!is_marquee_selecting) return;

    ImDrawList* draw_list = ImGui::GetForegroundDrawList();

    // Normalize rectangle (handle dragging in any direction)
    float x1 = fminf(marquee_start.x, marquee_end.x);
    float y1 = fminf(marquee_start.y, marquee_end.y);
    float x2 = fmaxf(marquee_start.x, marquee_end.x);
    float y2 = fmaxf(marquee_start.y, marquee_end.y);

    // Draw filled rect with transparency
    draw_list->AddRectFilled(ImVec2(x1, y1), ImVec2(x2, y2), IM_COL32(100, 150, 255, 40));
    // Draw border
    draw_list->AddRect(ImVec2(x1, y1), ImVec2(x2, y2), IM_COL32(100, 150, 255, 200), 0.0f, 0, 2.0f);
}

void SceneUI::triggerDuplicate(UIContext& ctx) {
    if (AudioUI::editSelection(ctx, true)) return;
    if(ctx.scene.rigView.edit_mode)return;
    SceneSelection& sel = ctx.selection;
    if (!sel.hasSelection()) return;

    struct PendingDuplicateCacheEntry {
        std::string source_name;
        std::string new_name;
        Matrix4x4 transform;
        std::vector<std::pair<int, std::shared_ptr<Triangle>>> cache_entries;
    };

    // Build a list of objects to duplicate
    // If multi-selection exists, use it. Otherwise use the single active selection.
    std::vector<SelectableItem> itemsToDuplicate;
    if (sel.multi_selection.size() > 0) {
        itemsToDuplicate = sel.multi_selection;
    } else {
        itemsToDuplicate.push_back(sel.selected);
    }

    std::vector<std::shared_ptr<Hittable>> allNewTriangles;
    std::vector<SelectableItem> newSelectionList;
    std::vector<PendingDuplicateCacheEntry> pendingCacheEntries;

    // Flat (SoA TriangleMesh) duplicates: a flat node's mesh_cache entry holds only ONE
    // representative facade, so the facade-clone path below would clone a single triangle that
    // still shares the original's geometry. Flat objects are deep-copied as whole TriangleMeshes
    // instead and committed separately (registered like rebuildMeshCache's direct-mesh path).
    std::vector<std::shared_ptr<TriangleMesh>> newFlatMeshes;
    std::vector<std::string> newFlatNames;
    std::vector<std::string> newFlatSourceNames; // original node names (for incremental backend clone)
    bool anyFlatDuplicated = false;
    
    // Temporary map for name uniqueness check
    if (!mesh_cache_valid) rebuildMeshCache(ctx.scene.world.objects);
    
    // Perform duplication for each item
    bool anyDuplicated = false;
    std::unordered_set<std::string> alreadyDuplicated; // Track duplicated source names
    std::unordered_set<std::string> assignedNames;   // Track names assigned to clones
    
    for (const auto& item : itemsToDuplicate) {
        if (item.type == SelectableType::Object && (item.mesh_object || item.object)) {
            
            // Use item.name as primary, fallback to nodeName
            std::string targetName = item.name;
            if (targetName.empty()) {
                targetName = item.mesh_object
                    ? item.mesh_object->nodeName
                    : item.object->getNodeName();
            }
            if (targetName.empty()) targetName = "Unnamed";
            
            // Skip if this object name was already duplicated
            if (alreadyDuplicated.count(targetName) > 0) continue;
            alreadyDuplicated.insert(targetName);

            // Unique name generation
            std::string baseName = targetName;
            size_t lastUnderscore = baseName.rfind('_');
            if (lastUnderscore != std::string::npos) {
                std::string suffix = baseName.substr(lastUnderscore + 1);
                if (!suffix.empty() && std::all_of(suffix.begin(), suffix.end(), ::isdigit)) {
                    baseName = baseName.substr(0, lastUnderscore);
                }
            }
            int copyNum = 1;
            std::string newName;
            do { 
                newName = baseName + "_" + std::to_string(copyNum++); 
            } while (mesh_cache.count(newName) > 0 || assignedNames.count(newName) > 0);
            
            assignedNames.insert(newName);

            // ── FLAT path: object is a flat SoA TriangleMesh (no per-face facades). Deep-copy the
            // whole mesh (independent geometry SoA via GeometryDetail's deep copy ctor) + a fresh
            // transform, then register/commit it below. The standard geometry rebuild propagates to
            // every backend (CPU BVH, Vulkan RT, OptiX) — no facade-specific incremental clone.
            {
                std::shared_ptr<TriangleMesh> srcFlat = item.mesh_object;
                if (!srcFlat) {
                    auto dit = direct_mesh_nodes.find(targetName);
                    if (dit != direct_mesh_nodes.end()) srcFlat = dit->second.mesh;
                }
                if (srcFlat && srcFlat->geometry) {
                    auto newMesh = std::make_shared<TriangleMesh>();
                    newMesh->geometry = std::make_shared<DNA::GeometryDetail>(*srcFlat->geometry);
                    newMesh->nodeName = newName;
                    newMesh->prefabSourceId = srcFlat->prefabSourceId;
#ifndef RT_PLAYER
                    Vegetation::duplicateSceneMesh(srcFlat, newMesh);
#endif
                    matter::copyObjectSubstance(ctx.scene, targetName, newName);
                    auto newFlatTransform = std::make_shared<Transform>();
                    if (srcFlat->transform) *newFlatTransform = *srcFlat->transform;
                    newMesh->transform = newFlatTransform;

                    newFlatMeshes.push_back(newMesh);
                    newFlatNames.push_back(newName);
                    newFlatSourceNames.push_back(targetName);
                    anyDuplicated = true;
                    anyFlatDuplicated = true;
                    continue; // handled as a flat mesh; skip the facade-clone path
                }
            }

            // Create Unique Transform
            std::shared_ptr<Transform> newTransform = std::make_shared<Transform>();
            Transform* sourceTransform = item.mesh_object && item.mesh_object->transform
                ? item.mesh_object->transform.get()
                : (item.object ? item.object->getTransformPtr() : nullptr);
            if (sourceTransform) {
                *newTransform = *sourceTransform;
            }

            // Duplicate Triangles - search by targetName
            std::shared_ptr<Triangle> firstNewTri = nullptr;
            auto it = mesh_cache.find(targetName);
            if (it != mesh_cache.end()) {
                const int baseIndex = static_cast<int>(ctx.scene.world.objects.size() + allNewTriangles.size());
                PendingDuplicateCacheEntry pendingCacheEntry;
                pendingCacheEntry.source_name = targetName;
                pendingCacheEntry.new_name = newName;
                pendingCacheEntry.cache_entries.reserve(it->second.size());

                int localIndex = 0;
                for (auto& pair : it->second) {
                    auto& oldTri = pair.second;
                    auto newTri = std::make_shared<Triangle>(*oldTri);
                    newTri->setTransformHandle(newTransform);
                    newTri->setNodeName(newName);
                    
                    allNewTriangles.push_back(newTri);
                    pendingCacheEntry.cache_entries.push_back({baseIndex + localIndex, newTri});
                    ++localIndex;
                    if (!firstNewTri) firstNewTri = newTri;
                }

                if (!pendingCacheEntry.cache_entries.empty()) {
                    if (firstNewTri) {
                        pendingCacheEntry.transform = firstNewTri->getTransformMatrix();
                    }
                    pendingCacheEntries.push_back(std::move(pendingCacheEntry));
                }
            }
            
            if (firstNewTri) {
                SelectableItem newItem;
                newItem.type = SelectableType::Object;
                newItem.object = firstNewTri;
                newItem.object_index = (int)ctx.scene.world.objects.size() + (int)allNewTriangles.size() - 1;
                newItem.name = newName;
                
                if (Transform* th = firstNewTri->getTransformPtr()) {
                    Matrix4x4 pivotMat = th->getPivotMatrix();
                    newItem.position = Vec3(pivotMat.m[0][3], pivotMat.m[1][3], pivotMat.m[2][3]);
                } else {
                    newItem.position = Vec3(0, 0, 0);
                }
                newItem.rotation = Vec3(0, 0, 0); // Decomposed on next update if needed
                newItem.scale = Vec3(1, 1, 1);
                
                newSelectionList.push_back(newItem);
                anyDuplicated = true;
            }
        }
    }
    
    // VDB Duplication
    for (const auto& item : itemsToDuplicate) {
        if (item.type == SelectableType::VDBVolume && item.vdb_volume) {
            auto oldVDB = item.vdb_volume;
            auto newVDB = std::make_shared<VDBVolume>();
            
            newVDB->loadVDB(oldVDB->getFilePath());
            VDBVolumeManager::getInstance().uploadToGPU(newVDB->getVDBVolumeID());
            newVDB->setTransform(oldVDB->getTransform());
            
            auto oldShader = oldVDB->getShader();
            if (oldShader) {
                auto newShader = std::make_shared<VolumeShader>(*oldShader);
                newShader->name = oldShader->name + " (Copy)";
                newVDB->setShader(newShader);
            }
            
            newVDB->name = oldVDB->name + "_Copy";
            ctx.scene.addVDBVolume(newVDB);
            ctx.scene.world.add(newVDB);
            
            SelectableItem newSel;
            newSel.type = SelectableType::VDBVolume;
            newSel.vdb_volume = newVDB;
            newSel.vdb_index = (int)ctx.scene.vdb_volumes.size() - 1;
            newSel.name = newVDB->name;
            newSel.position = newVDB->getPosition();
            newSel.rotation = newVDB->getRotation();
            newSel.scale = newVDB->getScale();
            
            newSelectionList.push_back(newSel);
            anyDuplicated = true;
        }
    }

    // Light Duplication
    for (const auto& item : itemsToDuplicate) {
        if (item.type == SelectableType::Light && item.light) {
            std::shared_ptr<Light> newLight = nullptr;
            auto l = item.light;
            
            if (auto pl = std::dynamic_pointer_cast<PointLight>(l)) newLight = std::make_shared<PointLight>(*pl);
            else if (auto dl = std::dynamic_pointer_cast<DirectionalLight>(l)) newLight = std::make_shared<DirectionalLight>(*dl);
            else if (auto sl = std::dynamic_pointer_cast<SpotLight>(l)) newLight = std::make_shared<SpotLight>(*sl);
            else if (auto al = std::dynamic_pointer_cast<AreaLight>(l)) newLight = std::make_shared<AreaLight>(*al);

            if (newLight) {
                std::string newName = l->nodeName + "_Copy";
                newLight->nodeName = newName;
                
                ctx.scene.lights.push_back(newLight);
                history.record(std::make_unique<AddLightCommand>(newLight));
                
                SelectableItem newSel;
                newSel.type = SelectableType::Light;
                newSel.light = newLight;
                newSel.light_index = (int)ctx.scene.lights.size() - 1;
                newSel.name = newName;
                newSel.position = newLight->position;
                newSel.rotation = Vec3(0, 0, 0);
                newSel.scale = Vec3(1, 1, 1);
                
                newSelectionList.push_back(newSel);
                anyDuplicated = true;
            }
        }
    }

    if (anyDuplicated) {
        if (!allNewTriangles.empty()) {
            ctx.scene.world.objects.insert(ctx.scene.world.objects.end(), allNewTriangles.begin(), allNewTriangles.end());

            // Incrementally extend selection caches instead of rescanning the full scene.
            for (auto& pending : pendingCacheEntries) {
                mesh_cache[pending.new_name] = pending.cache_entries;
                mesh_ui_cache.push_back({pending.new_name, mesh_cache[pending.new_name]});

                auto bbox_it = bbox_cache.find(pending.source_name);
                if (bbox_it != bbox_cache.end()) {
                    bbox_cache[pending.new_name] = bbox_it->second;
                }

                auto mats_it = material_slots_cache.find(pending.source_name);
                if (mats_it != material_slots_cache.end()) {
                    material_slots_cache[pending.new_name] = mats_it->second;
                }
            }
        }

        // Commit flat (whole-TriangleMesh) duplicates: append to world.objects and register the
        // selection caches exactly like rebuildMeshCache's direct-mesh branch (one representative
        // facade as the UI handle), so the clones are immediately selectable / movable / pickable.
        for (size_t fi = 0; fi < newFlatMeshes.size(); ++fi) {
            auto& newMesh = newFlatMeshes[fi];
            const std::string& newName = newFlatNames[fi];
            const int idx = static_cast<int>(ctx.scene.world.objects.size());
            ctx.scene.world.objects.push_back(newMesh);

            auto rep = std::make_shared<Triangle>(newMesh, 0);
            mesh_cache[newName] = { { idx, rep } };
            mesh_ui_cache.push_back({ newName, mesh_cache[newName] });
            tri_to_index[rep.get()] = idx;
            direct_mesh_nodes[newName] = DirectMeshNode{ newMesh, idx, rep };
            direct_mesh_rep_by_ptr[newMesh.get()] = rep;

            // Feed the SAME incremental backend-clone path the facade duplicates use, so the clone
            // appears on every backend WITHOUT a full geometry rebuild — critical for the shift+drag
            // flow (a full rebuild mid-drag disrupts the active gizmo manipulation, leaving the clone
            // frozen on top of the source). cache_entries.front() is the Vulkan representative.
            PendingDuplicateCacheEntry pendingCacheEntry;
            pendingCacheEntry.source_name = newFlatSourceNames[fi];
            pendingCacheEntry.new_name = newName;
            pendingCacheEntry.transform = newMesh->transform ? newMesh->transform->getFinal() : Matrix4x4();
            pendingCacheEntry.cache_entries = { { idx, rep } };
            pendingCacheEntries.push_back(std::move(pendingCacheEntry));

            SelectableItem newItem;
            newItem.type = SelectableType::Object;
            newItem.mesh_object = newMesh;
            newItem.mesh_face_index = 0;
            newItem.object = rep; // temporary compatibility handle for legacy property tools
            newItem.object_index = idx;
            newItem.name = newName;
            Matrix4x4 pivotMat = newMesh->transform->getPivotMatrix();
            newItem.position = Vec3(pivotMat.m[0][3], pivotMat.m[1][3], pivotMat.m[2][3]);
            newItem.rotation = Vec3(0, 0, 0);
            newItem.scale = Vec3(1, 1, 1);
            newSelectionList.push_back(newItem);
        }

        sel.clearSelection();
        for (const auto& newItem : newSelectionList) {
            sel.addToSelection(newItem);
        }

        // Record object duplicates after the UI path has already created them.
        // SceneHistory::record() does not execute commands; redo re-inserts the
        // exact Hittables and undo removes them. This was previously missing,
        // so Ctrl+Z / rt.undo() after a mesh duplicate reported nothing to undo.
        for (const auto& pending : pendingCacheEntries) {
            std::vector<std::shared_ptr<Hittable>> createdObjects;
            for (const auto& object : ctx.scene.world.objects) {
                if (!object) continue;
                std::string nodeName;
                if (auto tri = std::dynamic_pointer_cast<Triangle>(object)) {
                    nodeName = tri->getNodeName();
                } else if (auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object)) {
                    nodeName = mesh->nodeName;
                }
                if (nodeName == pending.new_name) createdObjects.push_back(object);
            }
            if (!createdObjects.empty()) {
                history.record(std::make_unique<DuplicateObjectCommand>(
                    pending.source_name, pending.new_name, createdObjects));
            }
        }
        
        bool rasterCloneSucceeded = false;
        if (Backend::IViewportBackend* viewportBackend = getSelectionViewportBackend(ctx)) {
            std::vector<Backend::IViewportBackend::RasterObjectClone> clones;
            clones.reserve(pendingCacheEntries.size());
            for (const auto& pending : pendingCacheEntries) {
                clones.push_back({pending.source_name, pending.new_name, pending.transform});
            }
            rasterCloneSucceeded = viewportBackend->cloneRasterObjects(clones);
        }
        g_viewport_raster_rebuild_pending = !rasterCloneSucceeded;
        extern bool g_geometry_dirty;
        extern std::atomic<uint64_t> g_scene_geometry_generation;
        g_geometry_dirty = true;
        g_scene_geometry_generation.fetch_add(1, std::memory_order_release);
        extern bool g_vulkan_rebuild_pending;
        Backend::IBackend* renderBackend = getSelectionRenderBackend(ctx);
        bool optixCloneSucceeded = false;
        if (auto* optixBackend = dynamic_cast<Backend::OptixBackend*>(renderBackend)) {
            for (const auto& pending : pendingCacheEntries) {
                auto* optix = optixBackend->getOptixWrapper();
                if (!optix) {
                    optixCloneSucceeded = false;
                    break;
                }
                const auto newIds = optix->cloneInstancesByNodeName(pending.source_name, pending.new_name);
                if (newIds.empty()) {
                    optixCloneSucceeded = false;
                    break;
                }
                optixBackend->updateObjectTransform(pending.new_name, pending.transform);
                optixCloneSucceeded = true;
            }
            if (optixCloneSucceeded) {
                optixBackend->rebuildAccelerationStructure();
                optixBackend->resetAccumulation();
            }
        }
        bool vulkanCloneSucceeded = false;
        if (auto* vkBackend = dynamic_cast<Backend::VulkanBackendAdapter*>(renderBackend)) {
            vulkanCloneSucceeded = !pendingCacheEntries.empty();
            for (const auto& pending : pendingCacheEntries) {
                std::shared_ptr<Hittable> representative;
                if (!pending.cache_entries.empty()) {
                    representative = pending.cache_entries.front().second;
                }
                if (!vkBackend->cloneRtObjectByNodeName(
                        pending.source_name, pending.new_name, representative, pending.transform)) {
                    vulkanCloneSucceeded = false;
                    break;
                }
            }
            g_vulkan_rebuild_pending = !vulkanCloneSucceeded;
        } else if (renderBackend && !optixCloneSucceeded) {
            g_optix_rebuild_pending = true;
        }
        extern bool g_bvh_rebuild_pending;
        extern int g_bvh_rebuild_deferred_frames;
        if (renderBackend && dynamic_cast<Backend::VulkanBackendAdapter*>(renderBackend) != nullptr) {
            g_bvh_rebuild_deferred_frames = std::max(g_bvh_rebuild_deferred_frames, 30);
            g_bvh_rebuild_pending = false;
        } else if (renderBackend && dynamic_cast<Backend::OptixBackend*>(renderBackend) != nullptr) {
            g_bvh_rebuild_deferred_frames = std::max(g_bvh_rebuild_deferred_frames, 30);
            g_bvh_rebuild_pending = false;
        } else {
            g_bvh_rebuild_pending = true;
        }
        
        ctx.renderer.resetCPUAccumulation();
        syncSelectionSceneState(ctx, true, false);
        
        ProjectManager::getInstance().markModified();
    }
}

void SceneUI::performObjectMarqueeSelection(UIContext& ctx, float x1, float y1, float x2, float y2) {
    RigAuthoring::refreshDeferredCpuSkinning(ctx.scene);
    ImGuiIO& io = ImGui::GetIO();
    if (!ctx.scene.camera) return;

    Camera& cam = *ctx.scene.camera;
    float screen_w = io.DisplaySize.x;
    float screen_h = io.DisplaySize.y;

    const bool isOrtho = cam.orthographic && viewport_settings.shading_mode != 2;

    std::vector<SelectableItem> itemsInRegion;

    if (!mesh_cache_valid) rebuildMeshCache(ctx.scene.world.objects);
    // 1. Mesh Objects
    struct InstanceGroup {
        int object_index = -1;
        std::shared_ptr<Triangle> representative_tri = nullptr;
        std::shared_ptr<HittableInstance> instance = nullptr;
        std::vector<std::shared_ptr<Triangle>> tris;
    };

    for (auto& [name, triangles] : mesh_cache) {
        if (triangles.empty()) continue;

        // Group triangles in this entry by their unique instance key
        std::unordered_map<void*, InstanceGroup> groups;
        for (auto& pair : triangles) {
            int obj_idx = pair.first;
            auto& tri = pair.second;
            if (!tri) continue;

            std::shared_ptr<HittableInstance> inst = nullptr;
            if (obj_idx >= 0 && obj_idx < (int)ctx.scene.world.objects.size()) {
                inst = std::dynamic_pointer_cast<HittableInstance>(ctx.scene.world.objects[obj_idx]);
            }

            void* key = nullptr;
            if (inst) {
                key = (void*)inst.get();
            } else {
                key = (void*)tri->getTransformPtr();
                if (!key) {
                    key = (void*)(uintptr_t)(obj_idx + 1);
                }
            }

            auto& group = groups[key];
            if (group.object_index == -1) {
                group.object_index = obj_idx;
                group.representative_tri = tri;
                group.instance = inst;
            }
            group.tris.push_back(tri);
        }

        // Process each instance group independently
        for (auto& [key, group] : groups) {
            Vec3 bb_min, bb_max;
            Matrix4x4 obj_transform;
            bool has_transform = false;

            if (group.instance) {
                // For HittableInstance, use its world bounding box directly
                AABB box;
                group.instance->bounding_box(0, 0, box);
                bb_min = box.min;
                bb_max = box.max;
            } else {
                // Get pre-calculated local bounds from cache
                auto bbox_it = bbox_cache.find(name);
                if (bbox_it != bbox_cache.end()) {
                    bb_min = bbox_it->second.first;
                    bb_max = bbox_it->second.second;
                } else {
                    // Fallback to manual computation if missing
                    bb_min = Vec3(1e10f, 1e10f, 1e10f);
                    bb_max = Vec3(-1e10f, -1e10f, -1e10f);
                    for (auto& tri : group.tris) {
                        Vec3 v0 = tri->getOriginalVertexPosition(0);
                        Vec3 v1 = tri->getOriginalVertexPosition(1);
                        Vec3 v2 = tri->getOriginalVertexPosition(2);
                        bb_min.x = fminf(bb_min.x, fminf(v0.x, fminf(v1.x, v2.x)));
                        bb_min.y = fminf(bb_min.y, fminf(v0.y, fminf(v1.y, v2.y)));
                        bb_min.z = fminf(bb_min.z, fminf(v0.z, fminf(v1.z, v2.z)));
                        bb_max.x = fmaxf(bb_max.x, fmaxf(v0.x, fmaxf(v1.x, v2.x)));
                        bb_max.y = fmaxf(bb_max.y, fmaxf(v0.y, fmaxf(v1.y, v2.y)));
                        bb_max.z = fmaxf(bb_max.z, fmaxf(v0.z, fmaxf(v1.z, v2.z)));
                    }
                }

                Transform* th = group.representative_tri->getTransformPtr();
                if (th) {
                    obj_transform = th->getMatrix();
                    has_transform = true;
                }
            }

            float proj_min_x, proj_min_y, proj_max_x, proj_max_y;
            bool success = projectAABBToScreen(cam, ImVec2(screen_w, screen_h), bb_min, bb_max, obj_transform, has_transform, isOrtho, proj_min_x, proj_min_y, proj_max_x, proj_max_y);
            if (!success) {
                continue;
            }

            bool overlaps_marquee = proj_max_x >= x1 && proj_min_x <= x2 &&
                                    proj_max_y >= y1 && proj_min_y <= y2;

            if (overlaps_marquee) {
                SelectableItem item;
                item.type = SelectableType::Object;
                item.object = group.representative_tri;
                item.object_index = group.object_index;
                item.name = name;
                itemsInRegion.push_back(item);
            }
        }
    }

    // 2. Lights
    for (size_t i = 0; i < ctx.scene.lights.size(); ++i) {
        auto& light = ctx.scene.lights[i];
        if (!light) continue;

        ImVec2 screenPos;
        if (projectSelectionPointToScreen(cam, ImVec2(screen_w, screen_h), light->position, screenPos, isOrtho)) {
            if (screenPos.x >= x1 && screenPos.x <= x2 && screenPos.y >= y1 && screenPos.y <= y2) {
                SelectableItem item;
                item.type = SelectableType::Light;
                item.light = light;
                item.light_index = (int)i;
                item.name = "Light_" + std::to_string(i);
                itemsInRegion.push_back(item);
            }
        }
    }

    // 3. Cameras
    for (size_t i = 0; i < ctx.scene.cameras.size(); ++i) {
        auto& camera = ctx.scene.cameras[i];
        if (!camera || camera == ctx.scene.camera) continue;

        ImVec2 screenPos;
        if (projectSelectionPointToScreen(cam, ImVec2(screen_w, screen_h), camera->lookfrom, screenPos, isOrtho)) {
            if (screenPos.x >= x1 && screenPos.x <= x2 && screenPos.y >= y1 && screenPos.y <= y2) {
                SelectableItem item;
                item.type = SelectableType::Camera;
                item.camera = camera;
                item.name = camera->nodeName.empty() ? "Camera" : camera->nodeName;
                itemsInRegion.push_back(item);
            }
        }
    }

    // 4. Force Fields
    for (size_t i = 0; i < ctx.scene.force_field_manager.force_fields.size(); ++i) {
        auto& field = ctx.scene.force_field_manager.force_fields[i];
        if (!field || !field->visible) continue;

        ImVec2 screenPos;
        if (projectSelectionPointToScreen(cam, ImVec2(screen_w, screen_h), field->position, screenPos, isOrtho)) {
            if (screenPos.x >= x1 && screenPos.x <= x2 && screenPos.y >= y1 && screenPos.y <= y2) {
                SelectableItem item;
                item.type = SelectableType::ForceField;
                item.force_field = field;
                item.name = field->name;
                itemsInRegion.push_back(item);
            }
        }
    }

    // 5. Simulation Domains
    for (size_t i = 0; i < ctx.scene.particle_systems.size(); ++i) {
        auto& system = ctx.scene.particle_systems[i];
        if (!system.runtime) continue;

        for (size_t j = 0; j < system.runtime->gridDomains().size(); ++j) {
            auto& domain = system.runtime->gridDomains()[j];
            const Vec3 mn = Vec3::min(domain.bounds_min, domain.bounds_max);
            const Vec3 mx = Vec3::max(domain.bounds_min, domain.bounds_max);
            Vec3 center = (mn + mx) * 0.5f;

            ImVec2 screenPos;
            if (projectSelectionPointToScreen(cam, ImVec2(screen_w, screen_h), center, screenPos, isOrtho)) {
                if (screenPos.x >= x1 && screenPos.x <= x2 && screenPos.y >= y1 && screenPos.y <= y2) {
                    SelectableItem item;
                    item.type = SelectableType::SimulationDomain;
                    item.particle_system_index = (int)i;
                    item.simulation_domain_index = (int)j;
                    item.name = domain.name;
                    item.position = center;
                    item.scale = mx - mn;
                    itemsInRegion.push_back(item);
                }
            }
        }
    }

    // Apply Modifiers: Shift = Add, Ctrl = Subtract, None = Replace
    bool shift_held = io.KeyShift;
    bool ctrl_held = io.KeyCtrl;

    if (ctrl_held) {
        for (const auto& item : itemsInRegion) {
            ctx.selection.removeFromSelection(item);
        }
    } else if (shift_held) {
        for (const auto& item : itemsInRegion) {
            if (!ctx.selection.isSelected(item)) {
                ctx.selection.addToSelection(item);
            }
        }
    } else {
        ctx.selection.clearSelection();
        for (const auto& item : itemsInRegion) {
            ctx.selection.addToSelection(item);
        }
    }

    ctx.renderer.resetCPUAccumulation();
    if (ctx.backend_ptr) {
        ctx.backend_ptr->resetAccumulation();
    }
    ctx.start_render = true;
}

void SceneUI::performObjectLassoSelection(UIContext& ctx, const std::vector<ImVec2>& points) {
    if (points.size() < 3) return;

    RigAuthoring::refreshDeferredCpuSkinning(ctx.scene);
    ImGuiIO& io = ImGui::GetIO();
    if (!ctx.scene.camera) return;

    Camera& cam = *ctx.scene.camera;
    float screen_w = io.DisplaySize.x;
    float screen_h = io.DisplaySize.y;

    const bool isOrtho = cam.orthographic && viewport_settings.shading_mode != 2;

    auto isPointInPolygon = [](const ImVec2& p, const std::vector<ImVec2>& polygon) -> bool {
        bool inside = false;
        for (size_t i = 0, j = polygon.size() - 1; i < polygon.size(); j = i++) {
            if (((polygon[i].y > p.y) != (polygon[j].y > p.y)) &&
                (p.x < (polygon[j].x - polygon[i].x) * (p.y - polygon[i].y) / (polygon[j].y - polygon[i].y) + polygon[i].x)) {
                inside = !inside;
            }
        }
        return inside;
    };

    std::vector<SelectableItem> itemsInRegion;

    if (!mesh_cache_valid) rebuildMeshCache(ctx.scene.world.objects);
    // 1. Mesh Objects
    struct InstanceGroup {
        int object_index = -1;
        std::shared_ptr<Triangle> representative_tri = nullptr;
        std::shared_ptr<HittableInstance> instance = nullptr;
        std::vector<std::shared_ptr<Triangle>> tris;
    };

    for (auto& [name, triangles] : mesh_cache) {
        if (triangles.empty()) continue;

        // Group triangles in this entry by their unique instance key
        std::unordered_map<void*, InstanceGroup> groups;
        for (auto& pair : triangles) {
            int obj_idx = pair.first;
            auto& tri = pair.second;
            if (!tri) continue;

            std::shared_ptr<HittableInstance> inst = nullptr;
            if (obj_idx >= 0 && obj_idx < (int)ctx.scene.world.objects.size()) {
                inst = std::dynamic_pointer_cast<HittableInstance>(ctx.scene.world.objects[obj_idx]);
            }

            void* key = nullptr;
            if (inst) {
                key = (void*)inst.get();
            } else {
                key = (void*)tri->getTransformPtr();
                if (!key) {
                    key = (void*)(uintptr_t)(obj_idx + 1);
                }
            }

            auto& group = groups[key];
            if (group.object_index == -1) {
                group.object_index = obj_idx;
                group.representative_tri = tri;
                group.instance = inst;
            }
            group.tris.push_back(tri);
        }

        // Process each instance group independently
        for (auto& [key, group] : groups) {
            Vec3 bb_min, bb_max;
            Matrix4x4 obj_transform;
            bool has_transform = false;

            if (group.instance) {
                // For HittableInstance, use its world bounding box directly
                AABB box;
                group.instance->bounding_box(0, 0, box);
                bb_min = box.min;
                bb_max = box.max;
            } else {
                // Get pre-calculated local bounds from cache
                auto bbox_it = bbox_cache.find(name);
                if (bbox_it != bbox_cache.end()) {
                    bb_min = bbox_it->second.first;
                    bb_max = bbox_it->second.second;
                } else {
                    // Fallback to manual computation if missing
                    bb_min = Vec3(1e10f, 1e10f, 1e10f);
                    bb_max = Vec3(-1e10f, -1e10f, -1e10f);
                    for (auto& tri : group.tris) {
                        Vec3 v0 = tri->getOriginalVertexPosition(0);
                        Vec3 v1 = tri->getOriginalVertexPosition(1);
                        Vec3 v2 = tri->getOriginalVertexPosition(2);
                        bb_min.x = fminf(bb_min.x, fminf(v0.x, fminf(v1.x, v2.x)));
                        bb_min.y = fminf(bb_min.y, fminf(v0.y, fminf(v1.y, v2.y)));
                        bb_min.z = fminf(bb_min.z, fminf(v0.z, fminf(v1.z, v2.z)));
                        bb_max.x = fmaxf(bb_max.x, fmaxf(v0.x, fmaxf(v1.x, v2.x)));
                        bb_max.y = fmaxf(bb_max.y, fmaxf(v0.y, fmaxf(v1.y, v2.y)));
                        bb_max.z = fmaxf(bb_max.z, fmaxf(v0.z, fmaxf(v1.z, v2.z)));
                    }
                }

                Transform* th = group.representative_tri->getTransformPtr();
                if (th) {
                    obj_transform = th->getMatrix();
                    has_transform = true;
                }
            }

            // Compute projected corners
            Vec3 world_corners[8];
            Vec3 local_corners[8] = {
                Vec3(bb_min.x, bb_min.y, bb_min.z), Vec3(bb_max.x, bb_min.y, bb_min.z),
                Vec3(bb_min.x, bb_max.y, bb_min.z), Vec3(bb_max.x, bb_max.y, bb_min.z),
                Vec3(bb_min.x, bb_min.y, bb_max.z), Vec3(bb_max.x, bb_min.y, bb_max.z),
                Vec3(bb_min.x, bb_max.y, bb_max.z), Vec3(bb_max.x, bb_max.y, bb_max.z)
            };
            if (has_transform) {
                for (int ci = 0; ci < 8; ++ci) {
                    world_corners[ci] = obj_transform.transform_point(local_corners[ci]);
                }
            } else {
                for (int ci = 0; ci < 8; ++ci) {
                    world_corners[ci] = local_corners[ci];
                }
            }

            bool overlaps_lasso = false;
            // 1. Check if any AABB corner projects inside the lasso polygon
            for (int ci = 0; ci < 8; ++ci) {
                ImVec2 sp;
                if (projectSelectionPointToScreen(cam, ImVec2(screen_w, screen_h), world_corners[ci], sp, isOrtho)) {
                    if (isPointInPolygon(sp, points)) {
                        overlaps_lasso = true;
                        break;
                    }
                }
            }

            // 2. Check if center projects inside the lasso polygon
            if (!overlaps_lasso) {
                Vec3 center = (world_corners[0] + world_corners[7]) * 0.5f;
                ImVec2 center_screen;
                if (projectSelectionPointToScreen(cam, ImVec2(screen_w, screen_h), center, center_screen, isOrtho)) {
                    if (isPointInPolygon(center_screen, points)) {
                        overlaps_lasso = true;
                    }
                }
            }

            // 3. Check if any lasso point is inside the 2D projected bounding box
            if (!overlaps_lasso) {
                float proj_min_x, proj_min_y, proj_max_x, proj_max_y;
                if (projectAABBToScreen(cam, ImVec2(screen_w, screen_h), bb_min, bb_max, obj_transform, has_transform, isOrtho, proj_min_x, proj_min_y, proj_max_x, proj_max_y)) {
                    for (const auto& pt : points) {
                        if (pt.x >= proj_min_x && pt.x <= proj_max_x && pt.y >= proj_min_y && pt.y <= proj_max_y) {
                            overlaps_lasso = true;
                            break;
                        }
                    }
                }
            }

            if (overlaps_lasso) {
                SelectableItem item;
                item.type = SelectableType::Object;
                item.object = group.representative_tri;
                item.object_index = group.object_index;
                item.name = name;
                itemsInRegion.push_back(item);
            }
        }
    }

    // 2. Lights
    for (size_t i = 0; i < ctx.scene.lights.size(); ++i) {
        auto& light = ctx.scene.lights[i];
        if (!light) continue;

        ImVec2 screenPos;
        if (projectSelectionPointToScreen(cam, ImVec2(screen_w, screen_h), light->position, screenPos, isOrtho)) {
            if (isPointInPolygon(screenPos, points)) {
                SelectableItem item;
                item.type = SelectableType::Light;
                item.light = light;
                item.light_index = (int)i;
                item.name = "Light_" + std::to_string(i);
                itemsInRegion.push_back(item);
            }
        }
    }

    // 3. Cameras
    for (size_t i = 0; i < ctx.scene.cameras.size(); ++i) {
        auto& camera = ctx.scene.cameras[i];
        if (!camera || camera == ctx.scene.camera) continue;

        ImVec2 screenPos;
        if (projectSelectionPointToScreen(cam, ImVec2(screen_w, screen_h), camera->lookfrom, screenPos, isOrtho)) {
            if (isPointInPolygon(screenPos, points)) {
                SelectableItem item;
                item.type = SelectableType::Camera;
                item.camera = camera;
                item.name = camera->nodeName.empty() ? "Camera" : camera->nodeName;
                itemsInRegion.push_back(item);
            }
        }
    }

    // 4. Force Fields
    for (size_t i = 0; i < ctx.scene.force_field_manager.force_fields.size(); ++i) {
        auto& field = ctx.scene.force_field_manager.force_fields[i];
        if (!field || !field->visible) continue;

        ImVec2 screenPos;
        if (projectSelectionPointToScreen(cam, ImVec2(screen_w, screen_h), field->position, screenPos, isOrtho)) {
            if (isPointInPolygon(screenPos, points)) {
                SelectableItem item;
                item.type = SelectableType::ForceField;
                item.force_field = field;
                item.name = field->name;
                itemsInRegion.push_back(item);
            }
        }
    }

    // 5. Simulation Domains
    for (size_t i = 0; i < ctx.scene.particle_systems.size(); ++i) {
        auto& system = ctx.scene.particle_systems[i];
        if (!system.runtime) continue;

        for (size_t j = 0; j < system.runtime->gridDomains().size(); ++j) {
            auto& domain = system.runtime->gridDomains()[j];
            const Vec3 mn = Vec3::min(domain.bounds_min, domain.bounds_max);
            const Vec3 mx = Vec3::max(domain.bounds_min, domain.bounds_max);
            Vec3 center = (mn + mx) * 0.5f;

            ImVec2 screenPos;
            if (projectSelectionPointToScreen(cam, ImVec2(screen_w, screen_h), center, screenPos, isOrtho)) {
                if (isPointInPolygon(screenPos, points)) {
                    SelectableItem item;
                    item.type = SelectableType::SimulationDomain;
                    item.particle_system_index = (int)i;
                    item.simulation_domain_index = (int)j;
                    item.name = domain.name;
                    item.position = center;
                    item.scale = mx - mn;
                    itemsInRegion.push_back(item);
                }
            }
        }
    }

    // Apply Modifiers: Shift = Add, Ctrl = Subtract, None = Replace
    bool shift_held = io.KeyShift;
    bool ctrl_held = io.KeyCtrl;

    if (ctrl_held) {
        for (const auto& item : itemsInRegion) {
            ctx.selection.removeFromSelection(item);
        }
    } else if (shift_held) {
        for (const auto& item : itemsInRegion) {
            if (!ctx.selection.isSelected(item)) {
                ctx.selection.addToSelection(item);
            }
        }
    } else {
        ctx.selection.clearSelection();
        for (const auto& item : itemsInRegion) {
            ctx.selection.addToSelection(item);
        }
    }

    ctx.renderer.resetCPUAccumulation();
    if (ctx.backend_ptr) {
        ctx.backend_ptr->resetAccumulation();
    }
    ctx.start_render = true;
}
