#include "Backend/VulkanStartupDiagnostics.h"
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
#include "Viewport/PlayerSwapchainPresenter.h"
#endif
#include <sstream>
#include "Core/RuntimeSceneViewer.h"
#include "MeshEdit/SplineObject.h"
#include "PlayerExitAudio.h"
#include "Api/ViewportCaptureState.h"
#include "Core/PlayerAtmosphere.h"
#include "Core/RuntimeFrameStep.h"
#include "Core/PlayerCharacterController.h"
#include "Viewport/RayFusionViewportPasses.h"
#include "Core/PlayerSceneLoad.h"
#ifdef RT_PLAYER
#include "Core/PlayerOperator.h"
#include "Core/RuntimeProjectHost.h"
#endif
#include "Audio/AudioRuntime.h"
#include "Animation/RigPoseView.h"

#include "Core/VulkanSceneSync.h"
#include "LiveWorld/SceneSpawns.h"
#include "LiveWorld/WorldState.h"
#include "Core/RuntimeSimulationClock.h"
#include "Mech/MechScene.h"
#include "PostProcess/PostService.h"
#include "Game/GameModule.h"
#include "Game/GameIdentity.h"
#include "Game/GameRuntime.h"
#include "Game/GameStateMachine.h"
#include "Game/HudCanvas.h"
#include "Game/HudMenuDefaults.h"
#include "Game/PlaytestSnapshot.h"
#include "Backend/VulkanViewportBackend.h"
#include "ProjectManager.h"
#include "InstanceManager.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "Backend/SceneTextureManager.h"
#include "UIContext.h"
#include "SceneHistory.h"
#include "SceneSelection.h"
#include "Renderer.h"
#include "scene_data.h"
#include "ParticleSimulation.h"
#include "PerfProfile.h"
#include "TriangleMesh.h"
#include "HittableInstance.h"
#include "Camera.h"
#include "VDBVolume.h"
#include "GasVolume.h"
#include "globals.h"

#include <SDL.h>
#include <filesystem>
#include <fstream>
#include <exception>
#include <algorithm>
#include <chrono>
#include <unordered_map>
#include <unordered_set>
#include "Api/RtApiCore.h"
#include "Api/RtApiViewport.h"
#include "Api/RtApiRealtimeDenoiser.h"

extern std::unique_ptr<Backend::IViewportBackend> g_viewport_backend;
extern bool g_camera_dirty;
extern bool g_lights_dirty;
extern bool g_materials_dirty;
extern bool g_texture_pool_dirty;
extern bool g_geometry_dirty;
extern bool g_world_dirty;
extern bool g_viewport_world_dirty;
extern bool g_solid_viewport_active;
extern bool g_material_preview_viewport_active;
extern bool g_vulkan_device_lost;
extern bool g_dense_mesh_as_hittable;
extern bool g_gpu_refit_pending;
extern bool g_geometry_deform_pending;
extern bool g_viewport_raster_rebuild_pending;
extern bool g_viewport_raster_scatter_update_pending;
extern bool g_gas_volumes_dirty;
extern bool g_cpu_bvh_refit_pending;

namespace AppRuntime {
namespace {

rtapi::Result validateProjectSlice(const std::string& path) {
    std::ifstream input(projectPathFromUtf8(path), std::ios::binary);
    if (!input) {
        return rtapi::Result::fail("cannot read project: " + path);
    }
    const auto metadata = nlohmann::json::parse(input, nullptr, false);
    if (metadata.is_discarded() || !metadata.is_object()) {
        return rtapi::Result::fail("invalid project metadata: " + path);
    }
    // These systems still require editor finalization. Refuse before the shared
    // loader clears the current scene, rather than silently displaying less.
    // Scatter ("instances") loads as native InstanceGroups that the shared raster
    // build reads directly (VulkanViewportBackend::buildRasterGeometry); no
    // editor materialization is involved on a Vulkan device, so it is accepted.
    // VDB / gas volumes publish through the shared volume table service
    // (AppRuntime::publishVolumes); fracture still needs editor finalization.
    // Water surfaces (baked flat geometry + shared material rendering) and hair
    // grooms (shared hairLinePipeline) now load in Player. Pre-cut fracture groups
    // also load: the shards are ordinary flat meshes restored from the geometry
    // sidecar and the rigid bodies carry the group membership. Only the cutter
    // (Studio) is absent; the recipe's authoring data (sites, seed) is ignored here
    // and reconcileFractureShards() drops bodies whose shard did not come back.
    const bool hasHairGrooms =
        metadata.contains("hair") && metadata["hair"].is_object() &&
        metadata["hair"].contains("grooms") && metadata["hair"]["grooms"].is_object() &&
        !metadata["hair"]["grooms"].empty();
    if (hasHairGrooms) {
        bool hasBakedCards = false;
        auto scanNodes = [&](const nlohmann::json& arr) {
            if (!arr.is_array() || hasBakedCards) return;
            for (const auto& obj : arr) {
                if (!obj.is_object()) continue;
                const std::string n = obj.value("node_name", obj.value("name", std::string()));
                if (n.find("_HairCards") != std::string::npos ||
                    n.find("HairCards") != std::string::npos) {
                    hasBakedCards = true;
                    return;
                }
            }
        };
        if (metadata.contains("objects")) scanNodes(metadata["objects"]);
        if (!hasBakedCards && metadata.contains("scene") && metadata["scene"].is_object() &&
            metadata["scene"].contains("objects")) {
            scanNodes(metadata["scene"]["objects"]);
        }
        if (!hasBakedCards && metadata.contains("models") && metadata["models"].is_array()) {
            for (const auto& m : metadata["models"]) {
                if (m.is_object() && m.contains("objects")) scanNodes(m["objects"]);
            }
        }
        if (!hasBakedCards && metadata.contains("instances") && metadata["instances"].is_array()) {
            for (const auto& inst : metadata["instances"]) {
                if (inst.is_object() && inst.contains("objects")) scanNodes(inst["objects"]);
            }
        }
        if (!hasBakedCards) {
            return rtapi::Result::fail(
                "unsupported_in_player_scene: hair runtime requires baked fur cards (_HairCards)");
        }
    }
    return rtapi::Result::success();
}

// Player side of a saved fracture: no cutting, only a consistency pass. Shards come
// back from the project's geometry sidecar; a recipe whose shards are absent (a
// project saved with geometry off) cannot be re-cut here, and the rigid bodies bound
// to those missing shards would still count as group members (dragging the group
// centre toward the origin), so they are dropped.
// True once after any scatter group's authored state moved on (placement, wind
// switch, shadow policy). Dozens of groups, so this is free per frame.
bool scatterRevisionsChanged() {
    static std::uint64_t seen = 0;
    std::uint64_t key = 1469598103934665603ull;
    const auto mix = [&key](std::uint64_t v) { key = (key ^ v) * 1099511628211ull; };
    for (const auto& group : InstanceManager::getInstance().getGroups()) {
        if (group.transient) continue; // simulation bridges raise g_gpu_refit_pending
        mix(static_cast<std::uint64_t>(group.id));
        mix(group.transform_revision);
        mix(group.instances.size());
        mix(group.wind_settings.enabled ? 1u : 0u);
        mix(static_cast<std::uint64_t>(group.localShadowInvalidation()));
    }
    if (key == seen) return false;
    seen = key;
    return true;
}

void reconcileFractureShards(SceneData& scene) {
    if (scene.fracture_recipes.empty()) {
        return;
    }
    int intact_recipes = 0;
    int missing_recipes = 0;
    std::size_t dropped_bodies = 0;
    for (const auto& entry : scene.fracture_recipes) {
        std::unordered_set<std::string> alive;
        for (const auto& shard : entry.second.shard_nodes) {
            if (scene.getFlatNodeMesh(shard)) {
                alive.insert(shard);
            }
        }
        if (alive.empty()) {
            ++missing_recipes;
            SCENE_LOG_WARN("[Player] Fracture '" + entry.first +
                           "': none of its saved shards are in the scene (the cutter is "
                           "Studio-only); the object stays whole.");
        } else {
            ++intact_recipes;
        }
        const std::string prefix = entry.first + "__shard_";
        auto& bodies = scene.rigid_bodies;
        const std::size_t before = bodies.size();
        bodies.erase(std::remove_if(bodies.begin(), bodies.end(),
                                    [&](const RayTrophiSim::RigidBodyObject& rb) {
                                        return rb.source_name.rfind(prefix, 0) == 0 &&
                                               alive.count(rb.source_name) == 0;
                                    }),
                     bodies.end());
        dropped_bodies += before - bodies.size();
    }
    if (dropped_bodies > 0 && scene.rigid_body_system) {
        scene.rigid_body_system->setBodies(&scene.rigid_bodies);
    }
    SCENE_LOG_INFO("[Player] Fracture groups: " + std::to_string(intact_recipes) +
                   " loaded pre-cut, " + std::to_string(missing_recipes) + " without shards, " +
                   std::to_string(dropped_bodies) + " orphan bodies dropped.");
}

std::shared_ptr<TriangleMesh> flatMesh(const std::shared_ptr<Hittable>& object) {
    if (auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object)) {
        return mesh;
    }
    if (auto instance = std::dynamic_pointer_cast<HittableInstance>(object)) {
        // The canonical source is the instance's flat mesh, never source_triangles.
        return std::dynamic_pointer_cast<TriangleMesh>(instance->mesh);
    }
    return {};
}

struct ViewerAdvanceCache {
    const SceneData* last_particle_scene = nullptr;
    std::uint64_t last_particle_scene_rev = 0;
    std::uint64_t last_billboard_sim_steps = UINT64_MAX;
    bool last_had_particles = false;
    bool last_had_domains = false;
    bool last_billboard_has_camera = false;
    Vec3 last_billboard_lookfrom{};
    Vec3 last_billboard_lookat{};
    Vec3 last_billboard_vup{};
    const void* last_billboard_backend = nullptr;
    std::uint64_t last_particle_buffer_sig = 0;
    std::uint64_t last_audio_scene_rev = UINT64_MAX;
    float audio_tick_accum = 0.0f;
    std::uint64_t last_cloudless_scene_rev = UINT64_MAX;
    std::uint64_t last_cloudless_cloud_rev = UINT64_MAX;
    const void* last_cloudless_backend = nullptr;
};

std::unordered_map<const RuntimeSceneViewer*, ViewerAdvanceCache>& viewerAdvanceCaches() {
    static std::unordered_map<const RuntimeSceneViewer*, ViewerAdvanceCache> caches;
    return caches;
}

} // namespace

RuntimeSceneViewer::RuntimeSceneViewer(UIContext& context, SceneHistory& history)
    : context_(context), history_(history) {
    bindProjectHost(context_, *this);
}

RuntimeSceneViewer::~RuntimeSceneViewer() {
    if (async_open_thread_.joinable()) {
        async_open_thread_.join();
#if defined(RT_PLAYER)
        silencePlayerExit(context_.scene.audio.get());
#endif
    }
    viewerAdvanceCaches().erase(this);
    unbindProjectHost(*this);
    releaseBackend();
}

void RuntimeSceneViewer::releaseBackend() noexcept {
    if (!backend_) {
        return;
    }
    if (context_.backend_ptr == backend_) {
        context_.backend_ptr = nullptr;
    }
    if (context_.renderer.m_backend == backend_) {
        context_.renderer.setBackend(nullptr);
    }
    if (g_viewport_backend.get() == backend_) {
        // A Vulkan simulation backend borrows this device; destroy it while the
        // device is alive (same rule as Studio's backend reset). Left to
        // ~SceneData it calls into a destroyed device on every Player exit.
        auto &compute = context_.scene.simulation_world.compute();
        if (compute.backendType() == RayTrophiSim::ComputeBackendType::VulkanCompute) {
            context_.scene.invalidateSimulationDenseGpuAddresses();
            compute.setBackend(nullptr);
        }
        try {
            g_viewport_backend->waitForCompletion();
            g_viewport_backend->shutdown();
        } catch (...) {
            SCENE_LOG_WARN("[Player] Vulkan shutdown failed");
        }
        g_viewport_backend.reset();
    }
    backend_ = nullptr;
    material_buffer_ready_ = false;
}

rtapi::Result RuntimeSceneViewer::initializeBackend() {
    if (backend_) {
        return rtapi::Result::success();
    }
    if (g_viewport_backend) {
        return rtapi::Result::fail("a different runtime already owns the Vulkan viewport");
    }
    auto backend = std::make_unique<Backend::VulkanViewportBackend>();
#ifdef RT_PLAYER
    Backend::VulkanStartupDiagnostics startup;
#endif
    const bool initialized = backend->initialize();
#ifdef RT_PLAYER
    loader_api_ = startup.loaderApi;
    device_api_ = startup.deviceApi();
#endif
    if (!initialized) {
        // Name the GPU and the missing feature: on Android this is the only thing the
        // user can act on (an unsupported device), so it must reach the screen, not the log.
        const std::string rejected = Backend::rayFusionDeviceRejections();
        if (!rejected.empty()) {
            return rtapi::Result::fail("This device's GPU is not supported - " + rejected);
        }
#ifdef __ANDROID__
        const std::string reason = startup.message("VulkanViewportBackend::initialize returned false");
        SCENE_LOG_ERROR("[Player] Vulkan viewport initialization failed: " + reason);
        return rtapi::Result::fail(reason);
#else
        return rtapi::Result::fail("Player Vulkan viewport initialization failed");
#endif
    }
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
    if (!PlayerSwapchainPresenter::instance().attach(*backend->getVulkanDevice())) {
        return rtapi::Result::fail("Player Vulkan swapchain initialization failed");
    }
#endif
#ifdef RT_PLAYER
    backend->setPresentationTier(Backend::RenderPresentationTier::FastRaster);
#endif
    backend->setViewportMode(Backend::ViewportMode::MaterialPreview);
    // Match Studio: capture opts into synchronous readback; ordinary display
    // uses the backend's frame ring and its initial blocking seed.
    backend->setInteractiveViewportSynchronousPresent(rtapi::viewportCaptureEnabled());
    backend_ = backend.get();
    g_viewport_backend = std::move(backend);
    context_.backend_ptr = backend_;
    context_.renderer.setBackend(backend_);
    g_hasVulkan = true;
    g_hasVulkanRT = backend_->getInfo().hasHardwareRT;
    // The Player initializes Vulkan lazily; Studio has already published its
    // device discovery before the adapter snapshots these capabilities.
    // Refresh after successful creation so texture/material services see the
    // real device instead of the startup all-false capability snapshot.
    if (!getSharedSceneTextureManager()->initialize(
            captureRuntimeRenderCapabilities(), "PlayerSceneViewer")) {
#ifdef __ANDROID__
        return rtapi::Result::fail(startup.message("SceneTextureManager::initialize returned false"));
#else
        return rtapi::Result::fail("Player scene texture service initialization failed");
#endif
    }
    g_solid_viewport_active = true;
    g_material_preview_viewport_active = true;
    // Apply low-power defaults (Desktop iGPU / Android) once on backend init so
    // explicit user or CLI overrides remain intact.
    if (AppRuntime::currentQualityTier() == AppRuntime::RuntimeQualityTier::MobileLowPower) {
        static bool s_applied_low_power_defaults = false;
        if (!s_applied_low_power_defaults) {
            s_applied_low_power_defaults = true;
            ::render_settings.realtime_taa = false;
            ::render_settings.realtime_depth_of_field = false;
            if (::render_settings.raster_viewport_quality_preset ==
                RasterViewportQualityPreset::Auto) {
                ::render_settings.raster_viewport_quality_preset =
                    RasterViewportQualityPreset::Performance;
            }
        }
    }
    return rtapi::Result::success();
}

rtapi::Result RuntimeSceneViewer::prepareScene() {
    // The shared loader defaults weighted rigs to Studio's transient Rest view.
    // Runtime characters with clips must instead evaluate their saved graph/controller.
    for (const auto &model : context_.scene.importedModelContexts) {
        if (!model.hasAnimation) {
            continue;
        }
        std::string error;
        if (!RigAuthoring::setPoseView(context_.scene, model.importName, "animated", error)) {
            return rtapi::Result::fail("Player character playback: " + error);
        }
    }
    flat_meshes_ = 0;
    triangles_ = 0;
    auto& materials = MaterialManager::getInstance();
    default_material_used_ = materials.getAllMaterials().empty();
    if (default_material_used_) {
        const auto id = materials.addMaterial("Player default",
            std::make_shared<PrincipledBSDF>(Vec3(0.8f, 0.8f, 0.8f)));
        if (id != 0) {
            return rtapi::Result::fail("failed to create Player default material at slot zero");
        }
        SCENE_LOG_WARN("[Player] Project has no material table; using a default material for ID 0");
    }
    const auto& available_materials = materials.getAllMaterials();
    if (available_materials.empty()) {
        return rtapi::Result::fail("Player has no valid material table");
    }
    for (const auto& object : context_.scene.world.objects) {
        if (!object) {
            continue;
        }
        // Volumes are Hittables in world.objects (CPU ray intersection) but draw
        // through the volume table, not the raster mesh build.
        if (std::dynamic_pointer_cast<VDBVolume>(object) ||
            std::dynamic_pointer_cast<GasVolume>(object)) {
            continue;
        }
        // A spline is authoring data (trails, roads, guides); it draws nothing itself.
        if (std::dynamic_pointer_cast<MeshEdit::SplineObject>(object)) continue;
        const auto mesh = flatMesh(object);
        if (!mesh) {
            return rtapi::Result::fail(
                "unsupported_in_player_scene: geometry must use flat TriangleMesh sources");
        }
        ++flat_meshes_;
        triangles_ += mesh->num_triangles();
        const auto* ids = mesh->geometry ? mesh->geometry->get_material_ids() : nullptr;
        if (!ids && !available_materials[0]) {
            return rtapi::Result::fail("flat mesh has no valid default material");
        }
        for (size_t vertex = 0; ids && vertex < mesh->num_vertices(); ++vertex) {
            if (ids[vertex] >= available_materials.size() || !available_materials[ids[vertex]]) {
                return rtapi::Result::fail("flat mesh references missing material ID " +
                                           std::to_string(ids[vertex]));
            }
        }
    }
    if (flat_meshes_ == 0 || triangles_ == 0) {
        return rtapi::Result::fail("project has no flat mesh geometry to display");
    }
    if (!context_.scene.camera) {
        return rtapi::Result::fail("project has no active camera");
    }
    if (!Game::preparePlayerController(context_.scene)) {
        return rtapi::Result::fail("Player character controller setup: missing actor, clips or collision meshes");
    }
    if (context_.renderer.getHairSystem().getGroomCount() != 0) {
        bool hasBakedFurCards = false;
        for (const auto& obj : context_.scene.world.objects) {
            if (auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
                if (mesh->nodeName.find("_HairCards") != std::string::npos ||
                    mesh->nodeName.find("HairCards") != std::string::npos) {
                    hasBakedFurCards = true;
                    break;
                }
            }
        }
        if (hasBakedFurCards) {
            context_.renderer.getHairSystem().clearAll();
            context_.renderer.uploadHairToGPU();
        } else {
            return rtapi::Result::fail(
                "unsupported_in_player_scene: hair runtime requires baked fur cards (_HairCards)");
        }
    }

    // The reference grid is an editor overlay that a project carries in its
    // render settings (grid_opacity, default 0.4). A game runtime never draws it;
    // opacity 0 is the backend's own "hidden" value.
    context_.render_settings.grid_opacity = 0.0f;
    // ProjectManager::openProject restores raster_viewport_quality_preset,
    // realtime_taa, and realtime_depth_of_field from the project JSON. Enforce
    // MobileLowPower defaults after project load so iGPUs do not pay for
    // TAA/DoF accidentally re-enabled by a desktop project file.
    if (AppRuntime::currentQualityTier() == AppRuntime::RuntimeQualityTier::MobileLowPower) {
        context_.render_settings.realtime_taa = false;
        context_.render_settings.realtime_depth_of_field = false;
        ::render_settings.realtime_taa = false;
        ::render_settings.realtime_depth_of_field = false;
        if (context_.render_settings.raster_viewport_quality_preset ==
            RasterViewportQualityPreset::Auto) {
            context_.render_settings.raster_viewport_quality_preset =
                RasterViewportQualityPreset::Performance;
            ::render_settings.raster_viewport_quality_preset =
                RasterViewportQualityPreset::Performance;
        }
    }
    // Same two-way material service Studio uses: Renderer uploads to its own
    // backend and to a separate viewport backend only when one exists. The
    // Player has a single device, so this is one upload.
    if (playerSceneLoad().busy()) {
        playerSceneLoad().checkpoint(83, "upload_materials");
    }
    context_.renderer.updateBackendMaterials(context_.scene, backend_);
    auto* vulkan = dynamic_cast<Backend::VulkanBackendAdapter*>(backend_);
    auto* device = vulkan ? vulkan->getVulkanDevice() : nullptr;
    material_buffer_ready_ = device && device->m_materialBuffer.buffer != VK_NULL_HANDLE &&
                             device->m_materialBuffer.size > 0;
    if (!material_buffer_ready_) {
        return rtapi::Result::fail("Vulkan material buffer upload did not produce a valid buffer");
    }
    if (playerSceneLoad().busy()) {
        playerSceneLoad().checkpoint(87, "prepare_viewport");
    }
    const auto t_vp_start = std::chrono::steady_clock::now();
    if (backend_->getViewportMode() == Backend::ViewportMode::Rendered) {
        backend_->setViewportMode(Backend::ViewportMode::MaterialPreview);
        if (auto* vulkan = dynamic_cast<Backend::VulkanBackendAdapter*>(backend_)) {
            vulkan->reclaimRayFusionSceneAS();
        }
    }
    direct_rt_geometry_dirty_ = true;
    direct_rt_unpublished_attempts_ = 0;
    buildRasterScene(*backend_, context_.scene, context_.renderer);
    const auto t_vp_raster = std::chrono::steady_clock::now();
    // Volume table after the raster build, same order as Studio's rebuild path
    // (geometry, then syncVDBVolumesToGPU + updateBackendGasVolumes).
    publishVolumes(context_.scene, context_.renderer, nullptr, backend_);
    context_.renderer.updateBackendGasVolumes(context_.scene);
    g_gas_volumes_dirty = false;
    backend_->setLights(context_.scene.lights);
    // Only precompute CPU Nishita LUTs when the scene actually uses Nishita and
    // there is no Vulkan GPU LUT generator (syncVulkanWorld handles GPU Nishita
    // LUTs and falls back to world.flushLUT() if GPU generation is unavailable).
    auto* vulkan_world = dynamic_cast<Backend::VulkanBackendAdapter*>(backend_);
    if (!vulkan_world && context_.renderer.world.getMode() == WORLD_MODE_NISHITA) {
        context_.renderer.world.initializeLUT();
    }
    auto world_data = context_.renderer.world.getGPUData();
    syncVulkanWorld(vulkan_world, context_.renderer.world, world_data);
    const auto t_vp_end = std::chrono::steady_clock::now();
    const double raster_ms =
        std::chrono::duration<double, std::milli>(t_vp_raster - t_vp_start).count();
    const double world_ms =
        std::chrono::duration<double, std::milli>(t_vp_end - t_vp_raster).count();
    SCENE_LOG_INFO("[SceneLoad] prepare_viewport total=" +
                   std::to_string(static_cast<int>(raster_ms + world_ms + 0.5)) +
                   " ms (raster=" + std::to_string(static_cast<int>(raster_ms + 0.5)) +
                   " ms, world_vol=" + std::to_string(static_cast<int>(world_ms + 0.5)) + " ms)");
    context_.scene.camera->update_camera_vectors();
    // Clouds continue from the time the project was saved at; a new device or
    // project always gets a fresh push.
    cloud_time_s_ = context_.renderer.world.getCloudTime();
    audio_time_s_ = 0.0;
    animation_time_s_ = 0.0;
    animation_ticks_ = 0;
    animation_updates_ = 0;
    animation_skin_sync_calls_ = 0;
    audio_ticks_ = 0;
    cloud_push_.invalidate();
    cloud_pushes_ = 0;
    module_publishes_ = 0;
    world_syncs_ = 0;
    backend_->syncCamera(*context_.scene.camera);
    backend_->resetAccumulation();
    Backend::RasterFrameTelemetry previous_frame;
    consumed_baseline_ = backend_->getInteractiveViewportFrameTelemetry(previous_frame)
        ? previous_frame.frames_consumed : 0;
    g_geometry_dirty = false;
    g_materials_dirty = false;
    g_texture_pool_dirty = false;
    g_camera_dirty = false;
    g_lights_dirty = false;
    g_world_dirty = false;
    g_viewport_world_dirty = false;
    return rtapi::Result::success();
}

namespace {
const char* mapProjectLoadStage(int progress) {
    switch (progress) {
        case 10: return "read_geometry";
        case 35: return "read_textures";
        case 40: return "read_materials";
        case 80: return "restore_audio";
        case 81: return "prepare_particles";
        case 82: return "restore_physics";
        default: return "project_data";
    }
}
} // namespace

rtapi::Result RuntimeSceneViewer::prepareOpenState(const std::string& path) {
    auto& load = playerSceneLoad();
    load.begin(path);
    load.checkpoint(2, "check_project");
    if (g_vulkan_device_lost) {
        last_open_error_ = "Vulkan device lost; restart Player before opening another project";
        load.finish(last_open_error_);
        return rtapi::Result::fail(last_open_error_);
    }
    const auto validation = validateProjectSlice(path);
    if (!validation.ok) {
        last_open_error_ = validation.error;
        load.finish(last_open_error_);
        return validation;
    }
    load.checkpoint(8, "prepare_device");
    const auto initialization = initializeBackend();
    if (!initialization.ok) {
        last_open_error_ = initialization.error;
        load.finish(last_open_error_);
        releaseBackend();
        return initialization;
    }
    const bool capture_enabled = rtapi::viewportCaptureEnabled();
    rtapi::setViewportCapture(false);
    if (capture_enabled) {
        rtapi::setViewportCapture(true);
    }
    scene_ready_ = false;
    material_buffer_ready_ = false;
    frame_available_ = false;
    frame_scene_revision_ = 0;
    project_path_.clear();
    context_.active_model_path.clear();
    width_ = 0;
    height_ = 0;
    frames_rendered_ = 0;
    pixel_signature_ = 0;
    simulation_error_.clear();
    raster_refits_ = 0;
    raster_rebuilds_ = 0;
    raster_refit_nodes_ = 0;
    raster_refit_total_ms_ = 0.0;
    raster_transform_batches_ = 0;
    direct_rt_geometry_rebuilds_ = 0;
    direct_rt_blas_refit_nodes_ = 0;
    direct_rt_transform_batches_ = 0;
    particle_draws_ = 0;
    particle_uploads_ = 0;
    error_.clear();
    history_.clear();
    context_.selection.clearSelection();
    g_dense_mesh_as_hittable = true;
    // ProjectManager::newProject owns before_project_open. Some of those
    // hooks free GPU images and must run only after the previous frame drains.
    AppRuntime::characterController().configure({});
    return rtapi::Result::success();
}

rtapi::Result RuntimeSceneViewer::finalizeOpenedProject(const std::string& path, bool load_ok) {
    auto& load = playerSceneLoad();
    try {
        if (!load_ok) {
            if (error_.empty()) {
                error_ = "project open failed: " + path;
            }
        } else {
            reconcileFractureShards(context_.scene);
            load.checkpoint(72, "game_setup");
            bool modules_ok = true;
            for (const auto& hooks : Game::registry().hooks()) {
                if (hooks.after_project_open &&
                    !hooks.after_project_open(context_.scene, path, error_)) {
                    modules_ok = false;
                    break;
                }
            }
            if (modules_ok) {
                Game::loadPlayerController(path);
                load.checkpoint(80, "scene_setup");
                const auto preparation = prepareScene();
                if (!preparation.ok) {
                    error_ = preparation.error;
                }
            }
        }
        if (!error_.empty()) {
            last_open_error_ = error_;
            load.finish(last_open_error_);
            return rtapi::Result::fail(error_);
        }
        project_path_ = path;
        context_.active_model_path = path;
        context_.start_render = false;
        ++scene_revision_;
        scene_ready_ = true;
        refresh_requested_ = true;
        last_open_error_.clear();
        rtapi::notifySceneLoaded();
#ifdef RT_PLAYER
        Game::bindOpenedGameIdentity(path);
        Game::clearRuntimeControlState();
        Game::playtestSnapshot().capture(context_.scene);
        Game::ensureDefaultPlayerMenu(Game::hudCanvas());
        loadOperatorAtmosphere(context_);
        restorePlayerOperatorToneMapping();
#endif
        if (Game::modulesSetupPending()) {
            load.checkpoint(91, "game_design");
        } else {
            load.checkpoint(97, "first_frame");
        }
        return rtapi::Result::success();
    } catch (const std::exception& error) {
        error_ = error.what();
        last_open_error_ = error_;
        load.finish(last_open_error_);
        scene_ready_ = false;
        return rtapi::Result::fail("Player project initialization failed: " + error_);
    }
}

rtapi::Result RuntimeSceneViewer::beginOpenProjectAsync(const std::string& path) {
    if (async_open_in_flight_) {
        return rtapi::Result::fail("A game is already loading");
    }
    if (async_open_thread_.joinable()) {
        async_open_thread_.join();
    }
    const auto prep = prepareOpenState(path);
    if (!prep.ok) {
        return prep;
    }
    auto& load = playerSceneLoad();
    // The worker reads into this empty scene while the main thread continues
    // to present the loading overlay. It cannot reset the viewport a second time.
    if (backend_) {
        backend_->waitForCompletion();
    }
    if (deviceLost()) {
        last_open_error_ = "Vulkan device lost before scene reset";
        load.finish(last_open_error_);
        return rtapi::Result::fail(last_open_error_);
    }
    ProjectManager::getInstance().newProject(context_.scene, context_.renderer, false);
    if (deviceLost()) {
        last_open_error_ = "Vulkan device lost during scene reset";
        load.finish(last_open_error_);
        return rtapi::Result::fail(last_open_error_);
    }
    load.checkpointAsync(15, "project_data", "Reading project file...");

    async_open_path_ = path;
    async_open_ok_ = false;
    async_open_exception_.clear();
    async_open_done_.store(false, std::memory_order_release);
    async_open_in_flight_ = true;

    async_open_thread_ = std::thread([this, path]() {
        try {
            async_open_ok_ = ProjectManager::getInstance().openProject(
                path, context_.scene, context_.render_settings, context_.renderer, nullptr,
                [](int progress, const std::string& detail) {
                    playerSceneLoad().checkpointAsync(15 + progress * 55 / 100,
                                                      mapProjectLoadStage(progress), detail);
                }, ProjectManager::SceneReset::AlreadyResetOnMainThread);
        } catch (const std::exception& e) {
            async_open_ok_ = false;
            async_open_exception_ = e.what();
        } catch (...) {
            async_open_ok_ = false;
            async_open_exception_ = "Unknown exception while loading project";
        }
        async_open_done_.store(true, std::memory_order_release);
    });
    return rtapi::Result::success();
}

bool RuntimeSceneViewer::pollAsyncOpenProject(rtapi::Result* finished_result) {
    if (!async_open_in_flight_) {
        return false;
    }
    if (!async_open_done_.load(std::memory_order_acquire)) {
        return true;
    }
    if (async_open_thread_.joinable()) {
        async_open_thread_.join();
    }
    async_open_in_flight_ = false;
    if (deviceLost()) {
        async_open_ok_ = false;
        async_open_exception_ = "Vulkan device lost while loading project";
    }
    if (!async_open_exception_.empty()) {
        error_ = "Player project initialization failed: " + async_open_exception_;
    }
    const auto result = finalizeOpenedProject(async_open_path_, async_open_ok_);
    if (finished_result) {
        *finished_result = result;
    }
    return false;
}

rtapi::Result RuntimeSceneViewer::openProject(const std::string& path) {
    if (async_open_in_flight_) {
        return rtapi::Result::fail("A game is already loading");
    }
    const auto prep = prepareOpenState(path);
    if (!prep.ok) {
        return prep;
    }
    auto& load = playerSceneLoad();
    try {
        load.checkpoint(15, "project_data");
        const bool ok = ProjectManager::getInstance().openProject(
            path, context_.scene, context_.render_settings, context_.renderer, backend_,
            [&load](int progress, const std::string& detail) {
                load.checkpoint(15 + progress * 55 / 100, mapProjectLoadStage(progress), detail);
            });
        return finalizeOpenedProject(path, ok);
    } catch (const std::exception& error) {
        error_ = error.what();
        last_open_error_ = error_;
        load.finish(last_open_error_);
        scene_ready_ = false;
        return rtapi::Result::fail("Player project initialization failed: " + error_);
    }
}

bool RuntimeSceneViewer::needsFrame() const {
    return scene_ready_ && backend_ &&
           (refresh_requested_ || backend_->needsViewportRender() || g_camera_dirty ||
#ifdef RT_PLAYER
            AppRuntime::playerVideoCardEnabled() ||
#endif
            rtapi::viewportCaptureNeedsFrame());
}

bool RuntimeSceneViewer::deviceLost() const {
    return g_vulkan_device_lost;
}

void RuntimeSceneViewer::requestFrame() {
    refresh_requested_ = true;
    frame_available_ = false;
    frame_scene_revision_ = 0;
    Backend::RasterFrameTelemetry previous_frame;
    if (backend_ && backend_->getInteractiveViewportFrameTelemetry(previous_frame)) {
        consumed_baseline_ = previous_frame.frames_consumed;
    }
}

void RuntimeSceneViewer::advanceRuntime(float dt_seconds) {
    auto& load = playerSceneLoad();
    if (load.busy() && g_vulkan_device_lost) {
        load.finish("Vulkan device lost");
    }
    if (!scene_ready_ || !backend_ || g_vulkan_device_lost) {
        return;
    }
#ifdef RT_PLAYER
    {
        // Every block of advanceRuntime carries a scope: the Player HUD "sim"
        // figure is this whole function, and 10 ms of it was unattributed.
        RTPERF_FRAME_SCOPE("player.advance.atmosphere");
        tickPlayerAtmosphere(context_, dt_seconds);
    }
#endif
    // Publish the same scene grading/exposure state as Studio. The existing
    // raster post pass consumes it directly; no CPU pixel processing is needed.
    const bool post_requested = context_.apply_tonemap;
    const float previous_exposure = g_display_post.exposure;
    const float previous_camera_exposure = g_display_post.camera_exposure;
    {
        RTPERF_FRAME_SCOPE("player.advance.post_tick");
        rtpost::tick(context_);
    }
    // Studio's tick also requests frames merely while the HDR meter is enabled.
    // Raster does not produce that meter: only an actual gain change or an API
    // edit should wake an otherwise settled Player scene.
    if (post_requested || previous_exposure != g_display_post.exposure ||
        previous_camera_exposure != g_display_post.camera_exposure) {
        refresh_requested_ = true;
    }
    context_.apply_tonemap = false;
    auto& scene = context_.scene;
    // A game never rewinds its live simulation implicitly (see scene_data.h).
    scene.setSimLiveNeverRewinds(true);
    // The raster viewport is the only render path here and it supports the
    // per-node refit, so physics write-back takes the cheap path (Studio sets the
    // same flag from its frame tail).
    scene.setDeformRefitActive(true);

    // A game runs the simulation as a free-running clock: no timeline cache, no
    // scrubbing. No RT backend to fence (Studio passes null for it too). The
    // raster viewport does read simulation buffers (vertex-pulled particles, wet
    // paint atlas) and orders that with a barrier at the start of its frame, so
    // the tick submits its compute work once, asynchronously.
    animation_time_s_ += dt_seconds > 0.0f
        ? (std::min)(static_cast<double>(dt_seconds), 0.25) : 0.0;
    FrameStepInput step_in;
    step_in.dt_seconds = dt_seconds;
    step_in.animation_time_s = static_cast<float>(animation_time_s_);
    step_in.live_mode = true;
    step_in.playing = false;
    step_in.defer_compute_submit = true;
    step_in.backend = backend_;
    const FrameStepResult step = [&] {
        RTPERF_FRAME_SCOPE("player.advance.simulation_tick");
        return stepRuntimeFrame(scene, context_.renderer, step_in);
    }();
    if (step.camera_changed) {
        g_camera_dirty = true;
        refresh_requested_ = true;
    }
    ++animation_ticks_;
    if (step.animation_updated) {
        ++animation_updates_;
    }
    const bool animated = step.animation_updated;
    const SimulationClockResult &clock = step.clock;
    const SimulationClockStats &clock_stats = simulationClock().stats();
    if (load.busy() && load.stage() == "game_design" && !Game::modulesSetupPending()) {
        const std::string status = Game::modulesSetupStatus();
#ifdef RT_PLAYER
        // Re-capture the baseline snapshot now that game_design (components, rules,
        // blackboard, NPCs) has finished initializing so Restart Level restores them all.
        Game::playtestSnapshot().capture(scene);
#endif
        load.setDetail(status);
        load.checkpoint(97, "first_frame", status);
        refresh_requested_ = true;
    }
    // A gas inventory step error holds only the affected domain: the simulation
    // step skips a held domain itself ("remains held; reset required"). The
    // frame step (controller, animation, game rules, HUD) must keep running,
    // so the error is recorded for status and logged once per distinct message.
    if (clock.step_error != simulation_error_) {
        simulation_error_ = clock.step_error;
        if (!simulation_error_.empty()) {
            SCENE_LOG_WARN("[Player] Gas inventory held, domain stepping paused; game keeps running: " +
                           simulation_error_);
        }
    }

    const bool sim_stepped = (clock_stats.steps_last_tick > 0);
    bool has_live_particles = false;
    bool has_live_domains = !scene.fluid_objects.empty();
    std::uint64_t particle_buffer_sig = 14695981039346656037ull;
    const auto mixSig = [&](std::uint64_t v) {
        particle_buffer_sig ^= v;
        particle_buffer_sig *= 1099511628211ull;
    };
    mixSig(g_scene_geometry_generation.load(std::memory_order_acquire));
    mixSig(static_cast<std::uint64_t>(scene.particle_systems.size()));
    for (const auto& ps : scene.particle_systems) {
        if (!ps.runtime) {
            continue;
        }
        const std::size_t alive_count = ps.runtime->aliveCount();
        mixSig(reinterpret_cast<std::uint64_t>(ps.runtime.get()));
        mixSig(static_cast<std::uint64_t>(ps.runtime->buffers().alive.size()));
        mixSig(static_cast<std::uint64_t>(alive_count));
        mixSig(ps.runtime->stats().device_resident ? 1ull : 0ull);
        if (alive_count > 0) {
            has_live_particles = true;
        }
        if (!ps.runtime->gridDomains().empty() || !ps.runtime->gridDomainStates().empty()) {
            has_live_domains = true;
        }
    }

    auto& cache = viewerAdvanceCaches()[this];
    const bool particle_buffers_changed =
        (cache.last_particle_buffer_sig != particle_buffer_sig) ||
        g_viewport_raster_rebuild_pending;
    const bool particle_scene_changed =
        (cache.last_particle_scene != &scene) || (cache.last_particle_scene_rev != scene_revision_) ||
        particle_buffers_changed;
    const bool sim_steps_changed =
        (cache.last_billboard_sim_steps != clock_stats.live_steps_total);
    const bool should_sync_domains = sim_stepped || has_live_domains ||
        cache.last_had_domains || particle_scene_changed || sim_steps_changed;

    const bool has_cam = (scene.camera != nullptr);
    const Vec3 cam_lookfrom = has_cam ? scene.camera->lookfrom : Vec3(0.0f);
    const Vec3 cam_lookat = has_cam ? scene.camera->lookat : Vec3(0.0f);
    const Vec3 cam_vup = has_cam ? scene.camera->vup : Vec3(0.0f);
    auto sameVec3Exact = [](const Vec3& a, const Vec3& b) {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    };
    const bool billboard_camera_changed =
        (cache.last_billboard_has_camera != has_cam) ||
        (has_cam &&
         (!sameVec3Exact(cam_lookfrom, cache.last_billboard_lookfrom) ||
          !sameVec3Exact(cam_lookat, cache.last_billboard_lookat) ||
          !sameVec3Exact(cam_vup, cache.last_billboard_vup)));
    const bool billboard_pose_and_sim_unchanged =
        !sim_stepped &&
        !sim_steps_changed &&
        !billboard_camera_changed &&
        (cache.last_billboard_backend == backend_) &&
        (has_live_particles == cache.last_had_particles) &&
        (has_live_domains == cache.last_had_domains) &&
        !particle_scene_changed;
    const bool should_upload_billboards =
        (sim_stepped || has_live_particles || has_live_domains ||
         cache.last_had_particles || particle_scene_changed || sim_steps_changed) &&
        !billboard_pose_and_sim_unchanged;

    // Liquid / Matter splat and whitewater instances: the same bridges Studio's
    // frame tail reaches through syncParticleRenderInstances. The Player never
    // ran them, so a domain in Particles (splat) mode simulated at full cost but
    // owned no instance group: nothing in raster, nothing in RT, and the GPU
    // sphere proxy (keyed by that group id) skipped it as well. Called directly
    // so particle-system pools stay billboard-only, as before. Volume views
    // (SurfaceSDF, fog) are published by the clock's syncSimulationRenderVolumes.
    if (should_sync_domains) {
        RTPERF_FRAME_SCOPE("player.advance.fluid_splat_instances");
        scene.syncDomainFluidParticleInstances(true);
        scene.syncFluidFoamRenderInstances(true);
    }

    bool changed = clock.render_updated || animated || step.actor_changed ||
                   step.interaction_hint || step.foliage_updated;
    const bool transformsChanged = g_gpu_refit_pending;
    const bool rendered = backend_->getViewportMode() == Backend::ViewportMode::Rendered;
    const bool spawned = !LiveWorld::sceneSpawns().changes().empty();
    direct_rt_geometry_dirty_ |= g_viewport_raster_rebuild_pending || (spawned && !rendered);
    bool rt_refit = false;

    // Before the refit below: a body may be born and move in the same frame.
    // Full RT has no raster copy to update; restoreRaster() builds the current scene.
    if (spawned) {
        changed = true;
        if (rendered) {
            auto* vulkan = dynamic_cast<Backend::VulkanBackendAdapter*>(backend_);
            direct_rt_geometry_dirty_ |=
                !applyRtSpawnChanges(direct_rt_geometry_dirty_ ? nullptr : vulkan, scene, nullptr);
        } else {
            g_viewport_raster_rebuild_pending |= !applySpawnChanges(backend_);
        }
    }
    // Plants the world's ledger hid or gave back: only their masks change. One copy exists at a
    // time here, and building either reads the ledger.
    if (LiveWorld::plantsStale(rendered ? LiveWorld::SceneCopy::RayTraced : LiveWorld::SceneCopy::Raster)) {
        LiveWorld::clearPlantsStale(LiveWorld::SceneCopy::Raster);
        LiveWorld::clearPlantsStale(LiveWorld::SceneCopy::RayTraced);
        changed = true;
        auto* vulkan = dynamic_cast<Backend::VulkanBackendAdapter*>(backend_);
        if (rendered) {
            direct_rt_geometry_dirty_ |= !vulkan || !vulkan->applyRtScatterVisibility();
        } else if (!g_viewport_raster_rebuild_pending && !g_viewport_raster_scatter_update_pending) {
            g_viewport_raster_scatter_update_pending = !vulkan || !vulkan->applyRasterScatterVisibility();
        }
    }
    if (g_geometry_deform_pending) {
        RTPERF_FRAME_SCOPE("player.advance.deform_refit");
        g_geometry_deform_pending = false;
        const auto nodes = scene.takePendingDeformNodes();
        if (rendered && !direct_rt_geometry_dirty_) {
            auto *vulkan = dynamic_cast<Backend::VulkanBackendAdapter *>(backend_);
            rt_refit = vulkan && vulkan->refitFlatMeshBlasBatch(nodes);
        }
        if (rt_refit) {
            direct_rt_blas_refit_nodes_ += nodes.size();
        } else {
            direct_rt_geometry_dirty_ = true;
        }
        if (!rendered) {
            const auto refit_start = std::chrono::steady_clock::now();
            if (!g_viewport_raster_rebuild_pending &&
                refitRasterDeformedNodes(*backend_, scene, nodes)) {
                ++raster_refits_;
                raster_refit_nodes_ += nodes.size();
                raster_refit_total_ms_ += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - refit_start).count();
            } else {
                g_viewport_raster_rebuild_pending = true;
            }
        }
        changed = true;
    }
    if (rendered && !direct_rt_geometry_dirty_ && (transformsChanged || animated || rt_refit)) {
        // One TLAS refresh for the updated bounds and all live transforms.
        // This path also refreshes the procedural sphere cloud without remapping instances.
        RTPERF_FRAME_SCOPE("player.advance.rt_scene_geometry");
        backend_->updateSceneGeometry(scene.world.objects, context_.renderer.finalBoneMatrices);
        ++direct_rt_transform_batches_;
        backend_->resetAccumulation();
    }
    if (rendered) {
        // Returning to raster always rebuilds it from the current scene in restoreRaster().
        // Do not service raster work while Full RT owns presentation.
        changed |= g_viewport_raster_rebuild_pending || g_gpu_refit_pending;
        g_viewport_raster_rebuild_pending = false;
        g_gpu_refit_pending = false;
    } else if (g_viewport_raster_rebuild_pending) {
        RTPERF_FRAME_SCOPE("player.advance.raster_rebuild");
        buildRasterScene(*backend_, scene, context_.renderer);
        g_viewport_raster_rebuild_pending = false;
        g_gpu_refit_pending = false;  // a full build carries the current transforms
        ++raster_rebuilds_;
        changed = true;
    } else if (g_gpu_refit_pending || step.foliage_transforms_changed || scatterRevisionsChanged()) {
        // CPU wind and trampled plants change the scatter group revision without setting
        // the global refit flag. GPU wind moves no matrix: with 650k plants an
        // unconditional sync cost 12 ms of CPU every frame.
        // Coalesce both requests so a moving actor never causes a second upload.
        RTPERF_FRAME_SCOPE("player.advance.raster_transform_sync");
        backend_->syncRasterInstanceTransforms(scene.world.objects);
        g_gpu_refit_pending = false;
        ++raster_transform_batches_;
        changed = true;
    }
    // Run after generic deform/instance servicing: that path reads P_orig and
    // cannot substitute for skinning (FBX bind vertices may still be centimetres).
    // This is the same bind buffers + bone matrices service Studio uses.
    if (animated && !rendered) {
        RTPERF_FRAME_SCOPE("player.advance.skinned_vertices");
        backend_->syncRasterSkinnedVertices(
            scene.world.objects, context_.renderer.finalBoneMatrices);
        ++animation_skin_sync_calls_;
    }
    // Particles: re-upload when simulation steps or live particles/domains exist.
    // Billboards face the camera, so a system with live particles still updates
    // even when frozen; idle frames with zero live particles/domains are skipped.
    if (!scene.particle_systems.empty() && should_upload_billboards) {
        RTPERF_FRAME_SCOPE("player.advance.particle_upload");
        if (auto* vulkan = dynamic_cast<Backend::VulkanBackendAdapter*>(backend_)) {
            particle_draws_ = uploadParticleBillboards(*vulkan, scene, false);
            ++particle_uploads_;
        }
    }
    cache.last_particle_scene = &scene;
    cache.last_particle_scene_rev = scene_revision_;
    cache.last_billboard_sim_steps = clock_stats.live_steps_total;
    cache.last_had_particles = has_live_particles;
    cache.last_had_domains = has_live_domains;
    cache.last_billboard_has_camera = has_cam;
    cache.last_billboard_lookfrom = cam_lookfrom;
    cache.last_billboard_lookat = cam_lookat;
    cache.last_billboard_vup = cam_vup;
    cache.last_billboard_backend = backend_;
    cache.last_particle_buffer_sig = particle_buffer_sig;

    // Scatter edited at runtime: same raster refresh Studio's frame tail runs;
    // a refused refresh falls back to the full raster build next iteration.
    if (g_viewport_raster_scatter_update_pending) {
        RTPERF_FRAME_SCOPE("player.advance.scatter_refresh");
        g_viewport_raster_scatter_update_pending = false;
        if (rendered) {
            direct_rt_geometry_dirty_ = true;
            changed = true;
        } else {
            auto *vulkan = dynamic_cast<Backend::VulkanBackendAdapter *>(backend_);
            if (vulkan && vulkan->refreshRasterScatterInstances()) {
                changed = true;
            } else {
                g_viewport_raster_rebuild_pending = true;
            }
        }
    }

    // Scene audio: the same per-frame tick Studio's Audio panel runs, with the
    // game clock as the transport (playing from project open). Throttled to
    // 60 Hz while advancing the transport clock every frame so high-FPS loops
    // do not rescan audio state on every iteration.
    const double audio_dt = dt_seconds > 0.0f
        ? (std::min)(static_cast<double>(dt_seconds), 0.25)
        : 0.0;
    audio_time_s_ += audio_dt;
    cache.audio_tick_accum += static_cast<float>(audio_dt);
    const bool audio_scene_changed =
        (cache.last_audio_scene_rev != scene_revision_) || (audio_ticks_ == 0);
    if (audio_scene_changed || cache.audio_tick_accum >= (1.0f / 60.0f)) {
        RTPERF_FRAME_SCOPE("player.advance.audio");
        audio::tickRuntime(context_, audio_time_s_, true);
        ++audio_ticks_;
        cache.audio_tick_accum = 0.0f;
        cache.last_audio_scene_rev = scene_revision_;
    }

    // Clouds / local weather. Time only runs while a cloud layer is enabled: a
    // per-frame push resets accumulation, so a cloudless scene must not pay a
    // continuous redraw for a sky it does not draw.
    const bool clouds_enabled = context_.renderer.world.getClouds().anyEnabled();
    const std::uint64_t cloud_rev = context_.renderer.world.cloudRevision();
    if (clouds_enabled) {
        cloud_time_s_ += dt_seconds > 0.0f ? (std::min)(dt_seconds, 0.25f) : 0.0f;
    }
    const bool should_push_clouds = clouds_enabled ||
        cache.last_cloudless_scene_rev != scene_revision_ ||
        cache.last_cloudless_cloud_rev != cloud_rev ||
        cache.last_cloudless_backend != backend_ ||
        cloud_pushes_ == 0;
    if (should_push_clouds) {
        RTPERF_FRAME_SCOPE("player.advance.cloud_push");
        if (pushCloudState(context_.renderer.world, scene, cloud_time_s_,
                           scene.camera ? scene.camera->lookfrom : Vec3(0.0f), cloud_push_,
                           nullptr, backend_)) {
            ++cloud_pushes_;
            changed = true;
        }
        if (!clouds_enabled) {
            cache.last_cloudless_scene_rev = scene_revision_;
            cache.last_cloudless_cloud_rev = cloud_rev;
            cache.last_cloudless_backend = backend_;
        } else {
            cache.last_cloudless_cloud_rev = UINT64_MAX;
        }
    }
    // Sky / atmosphere / sun edits: same world sync Studio's dirty servicing runs.
    if (g_world_dirty || g_viewport_world_dirty) {
        RTPERF_FRAME_SCOPE("player.advance.world_sync");
        auto world_data = context_.renderer.world.getGPUData();
        syncVulkanWorld(dynamic_cast<Backend::VulkanBackendAdapter*>(backend_),
                        context_.renderer.world, world_data);
        g_world_dirty = false;
        g_viewport_world_dirty = false;
        ++world_syncs_;
        changed = true;
    }

    // Volume edits (VDB transform/shader, gas settings): Studio services the same
    // flag with syncVDBVolumesToGPU + updateBackendGasVolumes.
    if (g_gas_volumes_dirty) {
        RTPERF_FRAME_SCOPE("player.advance.gas_volumes");
        publishVolumes(scene, context_.renderer, nullptr, backend_);
        context_.renderer.updateBackendGasVolumes(scene);
        g_gas_volumes_dirty = false;
        changed = true;
    }

    // Bulk material / texture-pool changes (per-slot edits already upload through
    // Renderer::updateBackendMaterial). Same call as Studio's dirty servicing.
    if (g_materials_dirty || g_texture_pool_dirty) {
        RTPERF_FRAME_SCOPE("player.advance.materials");
        context_.renderer.updateBackendMaterials(scene, backend_);
        g_materials_dirty = false;
        g_texture_pool_dirty = false;
        changed = true;
    }
    for (const std::uint16_t material_id : Mech::takeChangedMaterials()) {
        context_.renderer.updateBackendMaterial(scene, material_id, backend_);
        changed = true;
    }
    // Module-owned GPU results (ModuleHooks::publish, e.g. wet paint): the clock
    // ticked them above; after the material sync so a freshly bound texture is
    // resident before the device copy.
    {
        RTPERF_FRAME_SCOPE("player.advance.module_publish");
        std::vector<std::uint16_t> published_materials;
        bool published = false;
        for (const auto& hooks : Game::registry().hooks()) {
            if (!Game::registry().isModuleEnabled(hooks.module)) continue;
            if (!hooks.publish) continue;
            // Per module: module_publish reached 11 ms with no way to tell
            // which module (or which material re-sync) owned it.
            const auto hook_start = std::chrono::steady_clock::now();
            const std::size_t before = published_materials.size();
            if (hooks.publish(backend_, published_materials)) published = true;
            rtperf::recordFast("player.advance.publish." + std::string(hooks.module),
                               std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - hook_start).count());
            for (std::size_t m = before; m < published_materials.size(); ++m) {
                rtperf::recordFast("player.advance.publish_material_from." +
                                       std::string(hooks.module), 0.0);
            }
        }
        if (published) {
            // Per-publish sync: only the materials the module reports changed.
            RTPERF_FRAME_SCOPE("player.advance.publish_material_sync");
            for (const std::uint16_t material_id : published_materials) {
                const auto sync_start = std::chrono::steady_clock::now();
                context_.renderer.updateBackendMaterial(scene, material_id, backend_);
                rtperf::recordFast("player.advance.publish_material." + std::to_string(material_id),
                                   std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - sync_start).count());
            }
            ++module_publishes_;
            changed = true;
        }
    }
    if (g_lights_dirty) {
        RTPERF_FRAME_SCOPE("player.advance.lights");
        backend_->setLights(scene.lights);
        g_lights_dirty = false;
        changed = true;
    }
    // The Player has no CPU picking/render BVH to keep current.
    g_cpu_bvh_refit_pending = false;
    if (changed) {
        backend_->resetAccumulation();
        refresh_requested_ = true;
    }
}

void RuntimeSceneViewer::forceRedraw() {
    if (!scene_ready_ || !backend_) {
        return;
    }
    backend_->resetAccumulation();
    refresh_requested_ = true;
}

void RuntimeSceneViewer::rebuildDirectRtGeometry() {
    auto& scene = context_.scene;
    backend_->updateGeometry(scene.world.objects);
    backend_->updateSceneGeometry(scene.world.objects, context_.renderer.finalBoneMatrices);
    publishVolumes(scene, context_.renderer, nullptr, backend_);
    context_.renderer.updateBackendGasVolumes(scene);
    backend_->resetAccumulation();
    direct_rt_geometry_dirty_ = false;
    ++direct_rt_geometry_rebuilds_;
}

bool RuntimeSceneViewer::syncRenderPresentation() {
    auto* vulkan = dynamic_cast<Backend::VulkanBackendAdapter*>(backend_);
    if (!vulkan) {
        return false;
    }
    const bool rendered = backend_->getViewportMode() == Backend::ViewportMode::Rendered;
    const auto restoreRaster = [&] {
        backend_->setViewportMode(Backend::ViewportMode::MaterialPreview);
        vulkan->reclaimRayFusionSceneAS();
        buildRasterScene(*backend_, context_.scene, context_.renderer);
        direct_rt_geometry_dirty_ = true;
    };
    if (!vulkan->wantsDirectRtPresentation()) {
        if (rendered) {
            restoreRaster();
        }
        return false;
    }
    if (!rendered) {
        vulkan->enterDirectRtPresentation();
        direct_rt_geometry_dirty_ = true;
        direct_rt_unpublished_attempts_ = 0;
    }
    if (direct_rt_geometry_dirty_) {
        rebuildDirectRtGeometry();
    }
    if (vulkan->hasDirectRtGeometry()) {
        return true;
    }
    vulkan->failDirectRtPresentation("full RT scene acceleration structure is unavailable");
    restoreRaster();
    return false;
}

bool RuntimeSceneViewer::render(SDL_Surface* surface, SDL_Texture* texture) {
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
    (void)texture;
    if (!scene_ready_ || !backend_ || !surface) {
#else
    if (!scene_ready_ || !backend_ || !surface || !texture) {
#endif
        return false;
    }
    try {
        if (g_vulkan_device_lost) {
            error_ = "Vulkan device lost; restart Player to recreate the scene viewer";
            scene_ready_ = false;
            frame_available_ = false;
            playerSceneLoad().finish(error_);
            return false;
        }
        const bool resized = width_ != surface->w || height_ != surface->h;
        if (resized) {
            width_ = surface->w;
            height_ = surface->h;
            if (context_.scene.camera) {
                const float aspect = static_cast<float>(width_) / height_;
                context_.scene.camera->aspect = aspect;
                context_.scene.camera->aspect_ratio = aspect;
                context_.scene.camera->update_camera_vectors();
                g_camera_dirty = true;
            }
            backend_->resetAccumulation();
            framebuffer_.assign(static_cast<size_t>(width_) * height_, 0);
        }
        const bool cameraMoving = g_camera_dirty;
        if (g_camera_dirty && context_.scene.camera) {
            backend_->syncCamera(*context_.scene.camera);
            backend_->resetAccumulation();
            g_camera_dirty = false;
        }
        // Two measured halves: the backend frame (GPU work + its readback into
        // the CPU surface) and the SDL texture upload that presents it.
        // Also cover the first frame after project.open, before the next tick.
        rtpost::syncDisplay(context_.color_processor, context_.scene.camera.get(), false);
        const auto render_start = std::chrono::steady_clock::now();
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
        const auto before = PlayerSwapchainPresenter::instance().frameSerial();
        const bool hadFrame = frame_available_ && frame_scene_revision_ == scene_revision_;
#endif
        const bool wasDirectRt = backend_->getViewportMode() == Backend::ViewportMode::Rendered;
        const bool directRt = syncRenderPresentation();
        if (resized || directRt != wasDirectRt) {
            Backend::RenderParams params{};
            params.imageWidth = width_;
            params.imageHeight = height_;
            params.samplesPerPixel = 1;
            params.minSamples = 1;
            params.maxBounces = 4;
            params.adaptiveThreshold = 0.01f;
            if (directRt) {
                const auto& settings = context_.render_settings;
                params.samplesPerPixel = settings.max_samples > 0 ? settings.max_samples : 100;
                params.minSamples = settings.min_samples;
                params.maxBounces = settings.max_bounces;
                params.diffuseBounces = settings.diffuse_bounces;
                params.transmissionBounces = settings.transmission_bounces;
                params.useAdaptiveSampling = settings.use_adaptive_sampling;
                params.adaptiveThreshold = settings.variance_threshold;
            }
            backend_->setRenderParams(params);
        }
        if (directRt) {
            auto* vulkan = static_cast<Backend::VulkanBackendAdapter*>(backend_);
            vulkan->setMotionAovOptions(context_.render_settings.motion_aov_enabled,
                                        context_.render_settings.motion_halton_jitter);
            vulkan->configureRealtimeDenoiser(context_.render_settings.realtime_denoiser,
                                              cameraMoving);
            vulkan->configureUpscale(context_.render_settings.upscale,
                                     vulkan->realtimeDenoiserStats(false).moving, true);
        }
        backend_->renderProgressive(surface, nullptr, nullptr, width_, height_,
                                     &framebuffer_, nullptr);
        if (directRt && !g_vulkan_device_lost) {
            auto* vulkan = static_cast<Backend::VulkanBackendAdapter*>(backend_);
            if (vulkan->directRtPresenting()) {
                direct_rt_unpublished_attempts_ = 0;
            } else if (vulkan->getRTPipelineStatus().state == Backend::RTPipelineStatus::State::Compiling) {
                // The worker has no frame to publish yet. Keep pumping events
                // and poll on the next frame, including in on-demand mode.
                direct_rt_unpublished_attempts_ = 0;
                refresh_requested_ = true;
                return false;
            } else if (++direct_rt_unpublished_attempts_ < 3) {
                backend_->resetAccumulation();
            } else {
                vulkan->failDirectRtPresentation("full RT did not publish a GPU frame");
                syncRenderPresentation();
                backend_->renderProgressive(surface, nullptr, nullptr, width_, height_,
                                             &framebuffer_, nullptr);
            }
        }
        const auto upload_start = std::chrono::steady_clock::now();
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
        const bool upload_failed = g_vulkan_device_lost;
#else
        const bool upload_failed = g_vulkan_device_lost ||
            SDL_UpdateTexture(texture, nullptr, surface->pixels, surface->pitch) != 0;
#endif
#if !defined(RT_PLAYER) || !(defined(_WIN32) || defined(__ANDROID__))
        const auto upload_end = std::chrono::steady_clock::now();
#endif
        last_render_ms_ = std::chrono::duration<double, std::milli>(upload_start - render_start).count();
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
        last_upload_ms_ = 0.0;
#else
        last_upload_ms_ = std::chrono::duration<double, std::milli>(upload_end - upload_start).count();
#endif
        if (!backend_->getInteractiveViewportFrameTelemetry(last_telemetry_)) {
            last_telemetry_ = Backend::RasterFrameTelemetry{};
        }
        if (upload_failed) {
            error_ = g_vulkan_device_lost ? "Vulkan device lost" : SDL_GetError();
            SCENE_LOG_ERROR("[Player] Frame delivery failed at " +
                            (g_vulkan_device_lost
                                ? std::string("Vulkan: ") + g_vulkan_device_lost_msg
                                : std::string("SDL_UpdateTexture: ") + error_));
            scene_ready_ = false;
            frame_available_ = false;
            playerSceneLoad().finish(error_);
            return false;
        }
        ++frames_rendered_;
        refresh_requested_ = false;
        const bool capture_enabled = rtapi::viewportCaptureEnabled();
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
        const bool rasterSubmitted = PlayerSwapchainPresenter::instance().frameSerial() != before;
        frame_available_ = rasterSubmitted || hadFrame;
#else
        Backend::RasterFrameTelemetry telemetry;
        const bool measured = backend_->getInteractiveViewportFrameTelemetry(telemetry) &&
                              telemetry.available && telemetry.width == width_ &&
                              telemetry.height == height_;
        // A previous scene's telemetry is not evidence for this surface. A new
        // consumed slot or a completed dirty render establishes the new epoch.
        const bool settled = !backend_->needsViewportRender();
        frame_available_ = measured &&
            ((telemetry.frames_consumed > 0 &&
              (telemetry.frames_consumed != consumed_baseline_ || settled)) ||
             (!telemetry.async_present && telemetry.draw_calls > 0 && settled));
#endif
        const bool firstSceneFrame = frame_available_ && frame_scene_revision_ != scene_revision_;
        if (frame_available_) {
            frame_scene_revision_ = scene_revision_;
            auto& load = playerSceneLoad();
            if (load.busy() && load.stage() == "first_frame") {
                load.finish();
            }
        }
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
        if (!capture_enabled || !rasterSubmitted) {
            return rasterSubmitted;
        }
        const auto& telemetry = last_telemetry_;
#endif
        // Cheap signature for camera/reload acceptance, not a second image render.
        const auto* bytes = static_cast<const unsigned char*>(surface->pixels);
        pixel_signature_ = 1469598103934665603ull;
        unsigned nonzeroSamples = 0;
        for (int y = 0; y < height_; y += (height_ / 16 + 1)) {
            for (int x = 0; x < width_; x += (width_ / 16 + 1)) {
                const auto* pixel = bytes + y * surface->pitch + x * 4;
                if (firstSceneFrame && (pixel[0] || pixel[1] || pixel[2])) {
                    ++nonzeroSamples;
                }
                for (int channel = 0; channel < 3; ++channel) {
                    pixel_signature_ = (pixel_signature_ ^ pixel[channel]) * 1099511628211ull;
                }
            }
        }
        if (firstSceneFrame) {
            SCENE_LOG_INFO("[Player] First scene frame uploaded: revision=" +
                           std::to_string(scene_revision_) +
                           " size=" + std::to_string(width_) + "x" + std::to_string(height_) +
                           " submitted=" + std::to_string(telemetry.frames_submitted) +
                           " consumed=" + std::to_string(telemetry.frames_consumed) +
                           " draws=" + std::to_string(telemetry.draw_calls) +
                           " nonzero_rgb_samples=" + std::to_string(nonzeroSamples));
        }
        if (capture_enabled && frame_available_) {
            rtapi::publishViewportFrame(surface->pixels, width_, height_, surface->pitch);
        }
        return true;
    } catch (const std::exception& error) {
        error_ = error.what();
        SCENE_LOG_ERROR("[Player] Render failed: " + error_);
        playerSceneLoad().finish(error_);
        scene_ready_ = false;
        frame_available_ = false;
        return false;
    }
}

std::uint64_t RuntimeSceneViewer::scatterInstanceCount() {
    std::uint64_t count = 0;
    for (const auto& group : InstanceManager::getInstance().getGroups()) {
        count += group.instances.size();
    }
    return count;
}

std::uint64_t RuntimeSceneViewer::aliveParticles() const {
    std::uint64_t alive = 0;
    for (const auto& system : context_.scene.particle_systems) {
        if (system.runtime) {
            alive += system.runtime->aliveCount();
        }
    }
    return alive;
}

nlohmann::json RuntimeSceneViewer::simulationStatus() const {
    const SimulationClockStats& clock = simulationClock().stats();
    const auto* rbs = context_.scene.rigid_body_system.get();
    return {
        {"runtime_present", scene_ready_ && context_.scene.anySimulationRuntimeEnabled()},
        {"rigid_bodies", context_.scene.rigid_bodies.size()},
        {"particle_systems", context_.scene.particle_systems.size()},
        {"particles_alive", aliveParticles()},
        {"particle_draws", particle_draws_}, {"particle_uploads", particle_uploads_},
        {"stopped", !simulation_error_.empty()}, {"error", simulation_error_},
        {"clock_ticks", clock.ticks}, {"driven_ticks", clock.driven_ticks},
        {"driven_seconds", clock.driven_seconds}, {"last_dt_seconds", clock.last_dt_seconds},
        {"live_mode", clock.last_live_mode}, {"render_updates", clock.render_updates},
        {"raster_refits", raster_refits_}, {"raster_rebuilds", raster_rebuilds_},
        {"raster_refit_nodes", raster_refit_nodes_}, {"raster_refit_total_ms", raster_refit_total_ms_},
        {"raster_transform_batches", raster_transform_batches_},
        {"direct_rt_geometry_rebuilds", direct_rt_geometry_rebuilds_},
        {"direct_rt_blas_refit_nodes", direct_rt_blas_refit_nodes_},
        {"direct_rt_transform_batches", direct_rt_transform_batches_},
        {"rigid_writeback_bake_calls", rbs ? rbs->writebackBakeCalls() : 0},
        {"rigid_writeback_transform_calls", rbs ? rbs->writebackTransformCalls() : 0},
        {"rigid_writeback_skipped_sleeping", rbs ? rbs->writebackSkippedSleeping() : 0},
        {"clouds_enabled", context_.renderer.world.getClouds().anyEnabled()},
        {"cloud_time_s", cloud_time_s_}, {"cloud_pushes", cloud_pushes_},
        {"world_syncs", world_syncs_},
        {"audio_time_s", audio_time_s_}, {"audio_ticks", audio_ticks_},
        {"module_publishes", module_publishes_}
    };
}

nlohmann::json RuntimeSceneViewer::status() const {
    Backend::RasterFrameTelemetry telemetry;
    const bool measured = backend_ && backend_->getInteractiveViewportFrameTelemetry(telemetry) &&
                          telemetry.available;
    const auto& controller = AppRuntime::characterController();
    const Vec3& feet = controller.position();
    nlohmann::json result = {
        {"host_active", true}, {"host", "player"},
        {"loader_api", loader_api_ ? nlohmann::json(Backend::vulkanApiString(loader_api_))
                                   : nlohmann::json(nullptr)},
        {"device_api", device_api_ ? nlohmann::json(Backend::vulkanApiString(device_api_))
                                   : nlohmann::json(nullptr)},
        {"stage", "static_scene_viewer"}, {"scene_loading_supported", true},
        {"rendering_supported", true}, {"animation_playback", true},
        {"animation_ticks", animation_ticks_}, {"animation_updates", animation_updates_},
        {"animation_skin_sync_calls", animation_skin_sync_calls_},
        {"character_controller", {{"enabled", controller.config().enabled},
                          {"ready", controller.ready()},
                          {"position", {feet.x, feet.y, feet.z}}}},
        {"scene_ready", scene_ready_}, {"frame_available", frame_available_},
        {"render_pending", needsFrame()},
        {"project_path", project_path_}, {"scene_revision", scene_revision_},
        {"scene_load", playerSceneLoad().status()},
        {"frame_scene_revision", frame_scene_revision_},
        {"last_open_error", last_open_error_}, {"error", error_},
        {"flat_meshes", flat_meshes_}, {"triangles", triangles_},
        {"material_count", MaterialManager::getInstance().getAllMaterials().size()},
        {"default_material_used", default_material_used_},
        {"material_buffer_ready", material_buffer_ready_ && !g_vulkan_device_lost},
        {"width", width_}, {"height", height_}, {"render_calls", frames_rendered_},
        {"pixel_signature", std::to_string(pixel_signature_)}, {"telemetry_available", measured},
        {"async_present", measured && telemetry.async_present},
        {"frames_submitted", measured ? telemetry.frames_submitted : 0},
        {"frames_consumed", measured ? telemetry.frames_consumed : 0},
        {"draw_calls", measured ? telemetry.draw_calls : 0},
        {"visible_triangles", measured ? telemetry.visible_triangles : 0},
        {"device_lost", g_vulkan_device_lost},
        {"scatter_groups", InstanceManager::getInstance().getGroups().size()},
        {"vdb_volumes", context_.scene.vdb_volumes.size()},
        {"gas_volumes", context_.scene.gas_volumes.size()},
        {"scatter_instances", scatterInstanceCount()},
        {"simulation", simulationStatus()},
        {"loop", loop_status_}
    };
#ifdef __ANDROID__
    if (deviceLost()) {
        result["device_lost_reason"] = g_vulkan_device_lost_msg;
    }
    if (deviceLost() || (!scene_ready_ && (!last_open_error_.empty() || !error_.empty()))) {
        std::vector<LogEntry> lines;
        g_sceneLog.getLines(lines);
        std::vector<std::string> recent;
        for (auto it = lines.rbegin(); it != lines.rend() && recent.size() < 12; ++it) {
            if (it->level == LogLevel::Warning || it->level == LogLevel::Error) {
                const char* severity = it->level == LogLevel::Error ? "[ERROR] " : "[WARNING] ";
                recent.push_back(severity + it->msg);
            }
        }
        std::reverse(recent.begin(), recent.end());
        result["startup_log"] = std::move(recent);
    }
#endif
    return result;
}

} // namespace AppRuntime
