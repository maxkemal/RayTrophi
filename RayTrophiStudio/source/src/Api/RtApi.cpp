#include "../Hair/HairUploadPolicy.h"
#include "Animation/DeferredCpuSkinning.h"
#ifndef RT_PLAYER
#include "Import/StudioUsd.h"
#endif
#include "PostProcess/PostService.h"
#include "Core/RuntimeProjectHost.h"
/*
* =========================================================================
* Project:       RayTrophi Studio
* Repository:    https://github.com/maxkemal/RayTrophi
* File:          Api/RtApi.cpp
* Author:        Kemal Demirtas
* Date:          July 2026
* License:       MIT
* =========================================================================
*/
#include "Api/RtApiWorld.h"
#include "Api/RtApiProject.h"
#include "Api/RtApiCamera.h"
#include "Api/RtApiRender.h"
#include "Api/RtApiScatter.h"
#ifndef RT_PLAYER
#include "Vegetation/VegetationScatter.h"
#endif
#include "Api/RtApiScene.h"
#include "Api/RtApiMaterial.h"
#include "Api/RtApiPhysics.h"
#include "RtApiInternal.h"
#include "SceneSelection.h"
#include "Renderer.h"
#include "RtManualSimulationStep.h"
#include "Backend/VulkanRecoveryPolicy.h"

#include <deque>
#include <SDL.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <unordered_set>
#include <utility>
#include <vector>

#include "scene_ui.h"          // UIContext, SceneHistory
#include "SceneCommand.h"      // TransformCommand / TransformState
#include "Backend/IBackend.h"  // backend resetAccumulation
#include "Backend/IViewportBackend.h"  // g_viewport_backend (volume counters)
#include "Backend/VulkanBackend.h"     // VulkanBackendAdapter volume instrumentation
#include "globals.h"                   // g_vulkan_sim_compute_ctx (volume table ownership)
#include <memory>
#include "TriangleMesh.h"
#include "Prefab/PrefabSource.h"
#include "MeshEdit/SplineObject.h"
#include "MeshEdit/SplineObjectLifecycle.h"
#include "Camera.h"            // Faz 5.1a: active-camera get/set
#include "World.h"             // Faz 5.1c: NishitaSkyParams / background (rt.world)
#include "GeometryNodesV2.h"   // rebakeFromOrig / recomputeOrigNormals; GeometryNodeGraphV2 (Faz 3d)
#include "MaterialNodesV2.h"   // MaterialNodeGraphV2 (Faz 3d node-graph construction)
#include "TerrainManager.h"
#include "TerrainNodesV2.h"
#include "NodeSystem/Graph.h"  // GraphBase: registerNode / addLink / markAllDirty
#include "NodeSystem/NodeRegistry.h"  // typeId -> factory (Faz 3d)
#include "KeyframeSystem.h"    // TimelineManager / Keyframe / TransformKeyframe (Faz 3c)
#include "ProjectManager.h"
#include <chrono>
#include "Autosave.h"
#include "SceneExporter.h"          // scene.export_gltf (rtapi::exportSceneGltf)
#include "Api/RtPython.h"
#include "MaterialManager.h"
#include "PrincipledBSDF.h"
#include "PBRMaterialSnapshot.h"
#include "ColorProcessingParams.h"  // Faz 5.1d: rt.post parameters
#include "MeshModifiers.h"          // Faz 5.2b: rt.modifiers
#include "InstanceManager.h"        // Faz 5.2c: rt.scatter
#include "InstanceGroup.h"          // Faz 5.2c: rt.scatter
#include "FoliageAssetLibrary.h"
#include "RigidBodySystem.h"        // Faz 5.3a: rt.physics
#include "Fluid/FluidObject.h"      // Faz 5.3b: rt.fluid
#include "Fluid/FluidSimulationSystem.h" // Faz 5.3b: rt.fluid
#include "Fluid/APICFluidSolver.h"  // Faz 5.3b: rt.fluid
#include "Api/RtApiCore.h"
#include "../Atmosphere/StudioAtmosphere.h"

// Defined by Core/Main.cpp and scene_ui_stylize.cpp.
extern SceneUI ui;
extern bool stylize_redisplay;
extern std::atomic<bool> rendering_in_progress;
extern std::atomic<bool> rendering_stopped_cpu;
extern std::atomic<bool> rendering_stopped_gpu;

// Viewport-driven sequence save state machine globals (Main.cpp file scope).
// Accessed through the API facade so Python/CLI automation does not reach Main.cpp
// internals directly.
extern bool        g_seq_save_active;
extern int         g_seq_save_frame;
extern int         g_seq_save_end;
extern std::string g_seq_save_dir;
extern bool        g_seq_save_denoise;
extern bool        g_camera_dirty;   // Core/Main.cpp — arms backend camera-buffer resync
extern bool        g_world_dirty;    // Core/Main.cpp — arms backend world/sky resync
void               markWorldDirty(); // ★ RENDER + VIEWPORT bayraklarini BIRLIKTE kurar
extern bool        g_lights_dirty;   // Core/Main.cpp — arms backend light-buffer resync
extern bool        g_solid_viewport_active;
extern bool        g_geometry_dirty;
extern std::atomic<uint64_t> g_scene_geometry_generation;
extern bool        g_bvh_rebuild_pending;
extern bool        g_optix_rebuild_pending;
extern bool        g_vulkan_rebuild_pending;
extern bool        g_viewport_raster_rebuild_pending;
// Owner of the Vulkan volume instrumentation buffer when the app is in viewport
// mode. Declared here rather than pulled in from a UI header because those drag
// ImGui along; it lives at global scope, so this must stay OUTSIDE namespace
// rtapi — declaring it inside would silently create a second, never-defined
// symbol and fail at link time rather than at the point of the mistake.
extern std::unique_ptr<Backend::IViewportBackend> g_viewport_backend;
// The RENDER backend, by role. Deliberately not read through UIContext: in an
// interactive shading mode that pointer is the viewport backend.
extern std::unique_ptr<Backend::IBackend> g_backend;

#include "TerrainFillCommand.h"

namespace rtapi {

// g_ctx and g_history have external linkage within rtapi so they can be
// accessed by other workspace components (like RtConsole.cpp)
UIContext* g_ctx = nullptr;
SceneHistory* g_history = nullptr;
RenderJobInfo g_render_job;
bool renderJobActive() { return g_render_job.state == RenderJobState::Rendering; }

namespace {

std::mutex g_queue_mutex;
std::deque<std::function<void(UIContext&)>> g_queue;

// Event callbacks (Faz 3b). Registered/fired on the main thread only, so no
// lock is needed. int keys are handed back to callers for unsubscription.
std::vector<std::pair<int, std::function<void(int)>>> g_frame_change_cbs;
std::vector<std::pair<int, std::function<void()>>>    g_scene_load_cbs;
int  g_next_cb_id = 1;
int  g_last_seen_frame = -1;     // drain-poll baseline; -1 = uninitialised
bool g_scene_loaded_pending = false;  // set by notifySceneLoaded(), drained next frame

TriangleMesh* findFlatMesh(UIContext& ctx, const std::string& name) {
    for (auto& obj : ctx.scene.world.objects) {
        if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (tm->nodeName == name) return tm.get();
        }
    }
    return nullptr;
}

} // namespace

// MaterialParamKind / MaterialValue / parseMaterialParam / readMaterialValue /
// writeMaterialValue / validateMaterialParamValue live at rtapi:: scope
// (declared in RtApiInternal.h) rather than in the anonymous namespace above —
// RtApiMaterial.cpp's material-scoped material.set_param reuses them so the
// two setters (object-scoped and material-scoped) cannot drift apart on field
// mapping or validation range.

bool parseMaterialParam(const std::string& name, MaterialParamKind& out, bool& is_color) {
    is_color = false;
    if (name == "base_color") { out = MaterialParamKind::BaseColor; is_color = true; return true; }
    if (name == "roughness") { out = MaterialParamKind::Roughness; return true; }
    if (name == "metallic") { out = MaterialParamKind::Metallic; return true; }
    if (name == "specular") { out = MaterialParamKind::Specular; return true; }
    if (name == "emission") { out = MaterialParamKind::Emission; is_color = true; return true; }
    if (name == "emission_strength") { out = MaterialParamKind::EmissionStrength; return true; }
    if (name == "transmission") { out = MaterialParamKind::Transmission; return true; }
    if (name == "ior") { out = MaterialParamKind::Ior; return true; }
    if (name == "opacity") { out = MaterialParamKind::Opacity; return true; }
    if (name == "translucent") { out = MaterialParamKind::Translucent; return true; }
    if (name == "alpha_cutout") { out = MaterialParamKind::AlphaCutout; return true; }
    // Thin-shell film.
    if (name == "is_bubble") { out = MaterialParamKind::IsBubble; return true; }
    if (name == "bubble_ior") { out = MaterialParamKind::BubbleIor; return true; }
    if (name == "bubble_film") { out = MaterialParamKind::BubbleFilm; return true; }
    // Resin coat + interior inclusions.
    if (name == "resin_density") { out = MaterialParamKind::ResinDensity; return true; }
    if (name == "resin_color") { out = MaterialParamKind::ResinColor; is_color = true; return true; }
    if (name == "resin_roughness") { out = MaterialParamKind::ResinRoughness; return true; }
    if (name == "resin_inclusion") { out = MaterialParamKind::ResinInclusion; return true; }
    if (name == "resin_dirt") { out = MaterialParamKind::ResinDirt; return true; }
    if (name == "resin_dirt_color") { out = MaterialParamKind::ResinDirtColor; is_color = true; return true; }
    if (name == "resin_inclusion_scale") { out = MaterialParamKind::ResinInclusionScale; return true; }
    if (name == "resin_shard") { out = MaterialParamKind::ResinShard; return true; }
    if (name == "resin_shard_hue") { out = MaterialParamKind::ResinShardHue; return true; }
    if (name == "resin_object_space") { out = MaterialParamKind::ResinObjectSpace; return true; }
    if (name == "dust_style") { out = MaterialParamKind::DustStyle; return true; }
    if (name == "dust_color_a") { out = MaterialParamKind::DustColorA; is_color = true; return true; }
    if (name == "dust_color_b") { out = MaterialParamKind::DustColorB; is_color = true; return true; }
    if (name == "shard_shape") { out = MaterialParamKind::ShardShape; return true; }
    if (name == "micro_detail_strength") {
        out = MaterialParamKind::MicroDetailStrength;
        return true;
    }
    if (name == "micro_detail_scale") {
        out = MaterialParamKind::MicroDetailScale;
        return true;
    }
    if (name == "uv_scale_x") { out = MaterialParamKind::UvScaleX; return true; }
    if (name == "uv_scale_y") { out = MaterialParamKind::UvScaleY; return true; }
    if (name == "uv_offset_x") { out = MaterialParamKind::UvOffsetX; return true; }
    if (name == "uv_offset_y") { out = MaterialParamKind::UvOffsetY; return true; }
    // Subsurface scattering (random walk). Panel-only until now, so none of the
    // SSS plan's claims could be measured from a script.
    if (name == "subsurface") { out = MaterialParamKind::Subsurface; return true; }
    if (name == "subsurface_color") { out = MaterialParamKind::SubsurfaceColor; is_color = true; return true; }
    if (name == "subsurface_radius") { out = MaterialParamKind::SubsurfaceRadius; is_color = true; return true; }
    if (name == "subsurface_scale") { out = MaterialParamKind::SubsurfaceScale; return true; }
    if (name == "subsurface_anisotropy") { out = MaterialParamKind::SubsurfaceAnisotropy; return true; }
    if (name == "subsurface_ior") { out = MaterialParamKind::SubsurfaceIor; return true; }
    if (name == "subsurface_method") { out = MaterialParamKind::SubsurfaceMethod; return true; }
    if (name == "subsurface_max_steps") { out = MaterialParamKind::SubsurfaceMaxSteps; return true; }
    return false;
}

MaterialValue readMaterialValue(const PrincipledBSDF& material, MaterialParamKind kind) {
    MaterialValue value;
    switch (kind) {
        case MaterialParamKind::BaseColor:        value.color = material.albedoProperty.color; break;
        case MaterialParamKind::Roughness:        value.scalar = material.getScalarRoughness(); break;
        case MaterialParamKind::Metallic:         value.scalar = material.getScalarMetallic(); break;
        case MaterialParamKind::Specular:         value.scalar = material.specularProperty.intensity; break;
        case MaterialParamKind::Emission:         value.color = material.emissionProperty.color; break;
        case MaterialParamKind::EmissionStrength: value.scalar = material.emissionProperty.intensity; break;
        case MaterialParamKind::Transmission:     value.scalar = material.transmission; break;
        case MaterialParamKind::Ior:              value.scalar = material.ior; break;
        case MaterialParamKind::Opacity:          value.scalar = material.opacityProperty.alpha; break;
        case MaterialParamKind::Translucent:      value.scalar = material.translucent; break;
        case MaterialParamKind::AlphaCutout:      value.scalar = material.coverage.alphaCutout ? 1.0f : 0.0f; break;
        // Bools and ints ride the scalar (bool: >0.5 = true; int: rounded) so
        // the undo record below stays one type. A separate value variant would
        // buy nothing and would have to be threaded through every edit path.
        case MaterialParamKind::IsBubble:            value.scalar = material.getIsBubble() ? 1.0f : 0.0f; break;
        case MaterialParamKind::BubbleIor:           value.scalar = material.getBubbleIor(); break;
        case MaterialParamKind::BubbleFilm:          value.scalar = material.getBubbleFilm(); break;
        case MaterialParamKind::ResinDensity:        value.scalar = material.getTransmissionDensity(); break;
        case MaterialParamKind::ResinColor:          value.color  = material.getResinColor(); break;
        case MaterialParamKind::ResinRoughness:      value.scalar = material.getResinRoughness(); break;
        case MaterialParamKind::ResinInclusion:      value.scalar = material.getResinInclusion(); break;
        case MaterialParamKind::ResinDirt:           value.scalar = material.getResinDirt(); break;
        case MaterialParamKind::ResinDirtColor:      value.color  = material.getResinDirtColor(); break;
        case MaterialParamKind::ResinInclusionScale: value.scalar = material.getResinInclusionScale(); break;
        case MaterialParamKind::ResinShard:          value.scalar = material.getResinShard(); break;
        case MaterialParamKind::ResinShardHue:       value.scalar = material.getResinShardHue(); break;
        case MaterialParamKind::ResinObjectSpace:    value.scalar = material.getResinObjectSpace() ? 1.0f : 0.0f; break;
        case MaterialParamKind::DustStyle:           value.scalar = static_cast<float>(material.getDustStyle()); break;
        case MaterialParamKind::DustColorA:          value.color  = material.getDustColorA(); break;
        case MaterialParamKind::DustColorB:          value.color  = material.getDustColorB(); break;
        case MaterialParamKind::ShardShape:          value.scalar = static_cast<float>(material.getShardShape()); break;
        case MaterialParamKind::MicroDetailStrength:
            value.scalar = material.micro_detail_strength;
            break;
        case MaterialParamKind::MicroDetailScale:
            value.scalar = material.micro_detail_scale;
            break;
        case MaterialParamKind::UvScaleX:            value.scalar = material.textureTransform.scale.u; break;
        case MaterialParamKind::UvScaleY:            value.scalar = material.textureTransform.scale.v; break;
        case MaterialParamKind::UvOffsetX:           value.scalar = material.textureTransform.translation.u; break;
        case MaterialParamKind::UvOffsetY:           value.scalar = material.textureTransform.translation.v; break;
        case MaterialParamKind::Subsurface:           value.scalar = material.getSubsurface(); break;
        case MaterialParamKind::SubsurfaceColor:      value.color  = material.getSubsurfaceColor(); break;
        case MaterialParamKind::SubsurfaceRadius:     value.color  = material.getSubsurfaceRadius(); break;
        case MaterialParamKind::SubsurfaceScale:      value.scalar = material.getSubsurfaceScale(); break;
        case MaterialParamKind::SubsurfaceAnisotropy: value.scalar = material.getSubsurfaceAnisotropy(); break;
        case MaterialParamKind::SubsurfaceIor:        value.scalar = material.getSubsurfaceIOR(); break;
        case MaterialParamKind::SubsurfaceMethod:     value.scalar = static_cast<float>(material.getSssMethod()); break;
        case MaterialParamKind::SubsurfaceMaxSteps:   value.scalar = static_cast<float>(material.getSssWalkMaxSteps()); break;
    }
    return value;
}

void writeMaterialValue(PrincipledBSDF& material, MaterialParamKind kind, const MaterialValue& value) {
    switch (kind) {
        case MaterialParamKind::Translucent: material.translucent = value.scalar; break;
        case MaterialParamKind::AlphaCutout: material.coverage.setCutout(value.scalar); break;
        case MaterialParamKind::BaseColor:        material.albedoProperty.color = value.color; break;
        case MaterialParamKind::Roughness:        material.roughnessProperty.color = Vec3(value.scalar); break;
        case MaterialParamKind::Metallic:         material.metallicProperty.intensity = value.scalar; break;
        case MaterialParamKind::Specular:         material.specularProperty.intensity = value.scalar; break;
        case MaterialParamKind::Emission:         material.emissionProperty.color = value.color; break;
        case MaterialParamKind::EmissionStrength: material.emissionProperty.intensity = value.scalar; break;
        case MaterialParamKind::Transmission:     material.setTransmission(value.scalar, material.ior); break;
        case MaterialParamKind::Ior:              material.setTransmission(material.transmission, value.scalar); break;
        case MaterialParamKind::Opacity:          material.opacityProperty.alpha = value.scalar; break;
        case MaterialParamKind::IsBubble:            material.setIsBubble(value.scalar > 0.5f); break;
        case MaterialParamKind::BubbleIor:           material.setBubbleIor(value.scalar); break;
        case MaterialParamKind::BubbleFilm:          material.setBubbleFilm(value.scalar); break;
        case MaterialParamKind::ResinDensity:        material.setTransmissionDensity(value.scalar); break;
        case MaterialParamKind::ResinColor:          material.setResinColor(value.color); break;
        case MaterialParamKind::ResinRoughness:      material.setResinRoughness(value.scalar); break;
        case MaterialParamKind::ResinInclusion:      material.setResinInclusion(value.scalar); break;
        case MaterialParamKind::ResinDirt:           material.setResinDirt(value.scalar); break;
        case MaterialParamKind::ResinDirtColor:      material.setResinDirtColor(value.color); break;
        case MaterialParamKind::ResinInclusionScale: material.setResinInclusionScale(value.scalar); break;
        case MaterialParamKind::ResinShard:          material.setResinShard(value.scalar); break;
        case MaterialParamKind::ResinShardHue:       material.setResinShardHue(value.scalar); break;
        case MaterialParamKind::ResinObjectSpace:    material.setResinObjectSpace(value.scalar > 0.5f); break;
        case MaterialParamKind::DustStyle:           material.setDustStyle(static_cast<int>(value.scalar + 0.5f)); break;
        case MaterialParamKind::DustColorA:          material.setDustColorA(value.color); break;
        case MaterialParamKind::DustColorB:          material.setDustColorB(value.color); break;
        case MaterialParamKind::ShardShape:          material.setShardShape(static_cast<int>(value.scalar + 0.5f)); break;
        // No setter to route through: textureTransform is a plain public struct
        // on PrincipledBSDF. The snapshot->GPU push at the end of this function
        // is what makes the edit reach the renderer, so these need nothing more.
        case MaterialParamKind::MicroDetailStrength:
            material.micro_detail_strength = value.scalar;
            break;
        case MaterialParamKind::MicroDetailScale:
            material.micro_detail_scale = value.scalar;
            break;
        case MaterialParamKind::UvScaleX:            material.textureTransform.scale.u = value.scalar; break;
        case MaterialParamKind::UvScaleY:            material.textureTransform.scale.v = value.scalar; break;
        case MaterialParamKind::UvOffsetX:           material.textureTransform.translation.u = value.scalar; break;
        case MaterialParamKind::UvOffsetY:           material.textureTransform.translation.v = value.scalar; break;
        case MaterialParamKind::Subsurface:           material.setSubsurface(value.scalar); break;
        case MaterialParamKind::SubsurfaceColor:      material.setSubsurfaceColor(value.color); break;
        case MaterialParamKind::SubsurfaceRadius:     material.setSubsurfaceRadius(value.color); break;
        case MaterialParamKind::SubsurfaceScale:      material.setSubsurfaceScale(value.scalar); break;
        case MaterialParamKind::SubsurfaceAnisotropy: material.setSubsurfaceAnisotropy(value.scalar); break;
        case MaterialParamKind::SubsurfaceIor:        material.setSubsurfaceIOR(value.scalar); break;
        case MaterialParamKind::SubsurfaceMethod:     material.setSssMethod(static_cast<int>(value.scalar)); break;
        case MaterialParamKind::SubsurfaceMaxSteps:   material.setSssWalkMaxSteps(static_cast<int>(value.scalar)); break;
    }
    if (!material.gpuMaterial) material.gpuMaterial = std::make_shared<GpuMaterial>();
    applyPBRMaterialSnapshotToGpuMaterial(capturePBRMaterialSnapshot(material), *material.gpuMaterial);
}

Result validateMaterialParamValue(MaterialParamKind kind, bool is_color, const MaterialValue& value) {
    if (is_color) {
        if (!std::isfinite(value.color.x) || !std::isfinite(value.color.y) ||
            !std::isfinite(value.color.z) || value.color.x < 0.0f ||
            value.color.y < 0.0f || value.color.z < 0.0f) {
            return Result::fail("color components must be finite and non-negative");
        }
        return Result::success();
    }
    if (!std::isfinite(value.scalar)) return Result::fail("value must be finite");
    if (kind == MaterialParamKind::AlphaCutout && !MaterialCoverage::validCutoutValue(value.scalar)) return Result::fail("alpha_cutout must be 0 (legacy) or 1 (cutout)");
    if (kind == MaterialParamKind::MicroDetailScale &&
        (value.scalar < 0.1f || value.scalar > 10.0f)) {
        return Result::fail("micro_detail_scale must be in the range [0.1, 10]");
    }
    const bool unit_range = kind == MaterialParamKind::Roughness ||
                            kind == MaterialParamKind::MicroDetailStrength ||
                            kind == MaterialParamKind::Metallic ||
                            kind == MaterialParamKind::Specular ||
                            kind == MaterialParamKind::Transmission ||
                            kind == MaterialParamKind::Opacity ||
                            kind == MaterialParamKind::Translucent ||
                            kind == MaterialParamKind::Subsurface;
    if (unit_range && (value.scalar < 0.0f || value.scalar > 1.0f)) {
        return Result::fail("value must be in the range [0, 1]");
    }
    if (kind == MaterialParamKind::EmissionStrength && value.scalar < 0.0f) {
        return Result::fail("emission_strength must be non-negative");
    }
    if (kind == MaterialParamKind::Ior && (value.scalar < 1.0f || value.scalar > 10.0f)) {
        return Result::fail("ior must be in the range [1, 10]");
    }
    if (kind == MaterialParamKind::SubsurfaceIor && (value.scalar < 1.0f || value.scalar > 3.0f)) {
        return Result::fail("subsurface_ior must be in the range [1, 3]");
    }
    if (kind == MaterialParamKind::SubsurfaceScale && value.scalar <= 0.0f) {
        return Result::fail("subsurface_scale must be positive");
    }
    if (kind == MaterialParamKind::SubsurfaceAnisotropy && (value.scalar < -0.99f || value.scalar > 0.99f)) {
        return Result::fail("subsurface_anisotropy must be in the range [-0.99, 0.99]");
    }
    if (kind == MaterialParamKind::SubsurfaceMethod && value.scalar != 0.0f && value.scalar != 1.0f) {
        return Result::fail("subsurface_method must be 0 (random walk) or 1 (fast)");
    }
    if (kind == MaterialParamKind::SubsurfaceMaxSteps &&
        (value.scalar != std::floor(value.scalar) || value.scalar < 8.0f || value.scalar > 256.0f)) {
        return Result::fail("subsurface_max_steps must be an integer in [8, 256]");
    }
    return Result::success();
}

// Declared in RtApiInternal.h — RtApiMaterial.cpp needs it, so it cannot live in
// this file's anonymous namespace.
std::vector<uint16_t> objectMaterialIds(UIContext& ctx, const std::string& object_name) {
    std::vector<uint16_t> ids;
    std::unordered_set<uint16_t> seen;
    for (const auto& object : ctx.scene.world.objects) {
        const auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
        if (!mesh || mesh->nodeName != object_name || !mesh->geometry) continue;
        const uint16_t* material_ids = mesh->geometry->get_material_ids();
        const size_t vertex_count = mesh->num_vertices();
        if (!material_ids) {
            if (MaterialManager::getInstance().getMaterial(0) && seen.insert(0).second) ids.push_back(0);
            continue;
        }
        for (size_t i = 0; i < vertex_count; ++i) {
            const uint16_t id = material_ids[i];
            if (id != MaterialManager::INVALID_MATERIAL_ID && seen.insert(id).second) ids.push_back(id);
        }
    }
    return ids;
}

namespace {

struct MaterialEdit {
    uint16_t material_id = MaterialManager::INVALID_MATERIAL_ID;
    MaterialValue before;
    MaterialValue after;
};

class MaterialParamCommand final : public SceneCommand {
public:
    MaterialParamCommand(std::string object_name, std::string param_name,
                         MaterialParamKind kind, std::vector<MaterialEdit> edits)
        : object_name_(std::move(object_name)), param_name_(std::move(param_name)),
          kind_(kind), edits_(std::move(edits)) {}

    void execute(UIContext& ctx) override { apply(ctx, false); }
    void undo(UIContext& ctx) override { apply(ctx, true); }
    Type getType() const override { return Type::Generic; }
    std::string getDescription() const override {
        return "Set " + param_name_ + " on " + object_name_;
    }

private:
    void apply(UIContext& ctx, bool before) {
        for (const MaterialEdit& edit : edits_) {
            auto* material = dynamic_cast<PrincipledBSDF*>(
                MaterialManager::getInstance().getMaterial(edit.material_id));
            if (!material) continue;
            writeMaterialValue(*material, kind_, before ? edit.before : edit.after);
            ctx.renderer.updateBackendMaterial(ctx.scene, edit.material_id);
        }
        ctx.renderer.resetCPUAccumulation();
        if (ctx.backend_ptr) ctx.backend_ptr->resetAccumulation();
        ctx.start_render = true;
        ProjectManager::getInstance().markModified();
    }

    std::string object_name_;
    std::string param_name_;
    MaterialParamKind kind_;
    std::vector<MaterialEdit> edits_;
};

} // namespace

Version version() { return {}; }

void bind(UIContext* ctx, SceneHistory* history) {
    g_ctx = ctx;
    g_history = history;
    g_render_job = {};
}

UIContext* boundContext() {
    return g_ctx;
}

void unbind() {
    g_ctx = nullptr;
    g_history = nullptr;
    g_render_job = {};
    clearEventCallbacks();
    g_last_seen_frame = -1;
    g_scene_loaded_pending = false;
    std::lock_guard<std::mutex> lock(g_queue_mutex);
    g_queue.clear();
}

bool isBound() { return g_ctx != nullptr; }

void enqueue(std::function<void(UIContext&)> fn) {
    if (!fn) return;
    {
        std::lock_guard<std::mutex> lock(g_queue_mutex);
        g_queue.push_back(std::move(fn));
    }
    // ★ Wake the main loop. With the window unfocused it sleeps in
    // SDL_WaitEventTimeout for up to 500 ms (Viewport::backgroundWaitMilliseconds)
    // and nothing else wakes it, so every IPC request waited out that sleep:
    // a script-driven app that was not the foreground window ran its tests
    // 10-16x slower and its GPU dropped clocks between requests (2026-11-11,
    // session-to-session spread of +-20 % in GPU timings). SDL_PushEvent is
    // thread-safe; the loop drains the queue at the top of the next iteration.
    static const Uint32 wake_event = SDL_RegisterEvents(1);
    if (wake_event != static_cast<Uint32>(-1)) {
        SDL_Event event{};
        event.type = wake_event;
        SDL_PushEvent(&event);
    }
}

void drainMainThreadQueue() {
    if (!g_ctx) return;
    // Swap out under the lock, run without it: a callback may enqueue again.
    std::deque<std::function<void(UIContext&)>> pending;
    {
        std::lock_guard<std::mutex> lock(g_queue_mutex);
        pending.swap(g_queue);
    }
    for (auto& fn : pending) fn(*g_ctx);

    // Terrain graph workers finish off-thread, but splat/river/mesh publication
    // must be finalized from this once-per-frame main-thread hook.
    pollTerrainEvaluations();

    // Event dispatch (Faz 3b). Runs here because drainMainThreadQueue is already
    // the once-per-frame, scene-load-gated, main-thread hook.
    //
    // Dispatch by MOVE-out / MOVE-back, never copy: a callback holds a py::function,
    // and copying one mutates a Python refcount (needs the GIL, which this drain does
    // not necessarily hold). std::move touches no refcounts. Moving the list out also
    // makes dispatch re-entrancy-safe — a callback that subscribes lands in the now-
    // empty member list and is appended back afterwards.
    if (g_scene_loaded_pending) {
        g_scene_loaded_pending = false;
        g_last_seen_frame = ui.timeline.getCurrentFrame();  // rebaseline; a load is not a frame change

        std::vector<std::pair<int, std::function<void()>>> local;
        local.swap(g_scene_load_cbs);
        for (auto& [id, fn] : local) if (fn) fn();
        for (auto& e : local) g_scene_load_cbs.push_back(std::move(e));
    }

    const int frame = ui.timeline.getCurrentFrame();
    if (g_last_seen_frame < 0) {
        g_last_seen_frame = frame;  // first drain establishes the baseline silently
    } else if (frame != g_last_seen_frame) {
        g_last_seen_frame = frame;

        std::vector<std::pair<int, std::function<void(int)>>> local;
        local.swap(g_frame_change_cbs);
        for (auto& [id, fn] : local) if (fn) fn(frame);
        for (auto& e : local) g_frame_change_cbs.push_back(std::move(e));
    }
}

// ---------------------------------------------------------------------------
// Events (Faz 3b).
// ---------------------------------------------------------------------------
int addFrameChangeCallback(std::function<void(int)> fn) {
    if (!fn) return -1;
    const int id = g_next_cb_id++;
    g_frame_change_cbs.emplace_back(id, std::move(fn));
    return id;
}

int addSceneLoadCallback(std::function<void()> fn) {
    if (!fn) return -1;
    const int id = g_next_cb_id++;
    g_scene_load_cbs.emplace_back(id, std::move(fn));
    return id;
}

void removeFrameChangeCallback(int id) {
    g_frame_change_cbs.erase(
        std::remove_if(g_frame_change_cbs.begin(), g_frame_change_cbs.end(),
                       [id](const auto& e) { return e.first == id; }),
        g_frame_change_cbs.end());
}

void removeSceneLoadCallback(int id) {
    g_scene_load_cbs.erase(
        std::remove_if(g_scene_load_cbs.begin(), g_scene_load_cbs.end(),
                       [id](const auto& e) { return e.first == id; }),
        g_scene_load_cbs.end());
}

void clearEventCallbacks() {
    g_frame_change_cbs.clear();
    g_scene_load_cbs.clear();
}

void notifySceneLoaded() {
#ifndef RT_PLAYER
    AppRuntime::invalidateStudioAtmosphere();
#endif
    g_scene_loaded_pending = true;
}

namespace {
// Bir isabetten OBJE ADI cikarir. Flat SoA ONCE denenir: bu depoda geometri
// her zaman flat SoA'dir ve yalnizca facade'a bakan kod flat mesh'leri
// "yok" sayar -- tam olarak "obje secilemiyor"un sessiz uretim yolu.
std::string facadeNameFromHit(const HitRecord& rec) {
    return rec.triangle ? rec.triangle->getNodeName() : std::string();
}
std::string flatNameFromHit(const HitRecord& rec) {
    return rec.tri_mesh ? rec.tri_mesh->nodeName : std::string();
}
std::string pickedNameFromHit(const HitRecord& rec) {
    if (rec.tri_mesh && !rec.tri_mesh->nodeName.empty()) return rec.tri_mesh->nodeName;
    if (rec.triangle) return rec.triangle->getNodeName();
    return std::string();
}
bool isHelperName(const std::string& n) {
    return n.find("ForceField") != std::string::npos ||
           n.find("Force Field") != std::string::npos;
}
} // namespace

Result pickRayDiagnostics(float u, float v, PickDiagnostics& out) {
    out = {};
    if (!g_ctx) return {false, "no UI context"};
    if (!g_ctx->scene.camera) return {false, "scene has no camera"};
    if (!std::isfinite(u) || !std::isfinite(v) || u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f)
        return {false, "u and v are normalized screen coordinates in [0,1]"};

    RigAuthoring::refreshDeferredCpuSkinning(g_ctx->scene);
    if(g_cpu_bvh_stale&&g_ctx->scene.bvh){g_ctx->renderer.refitBVH(g_ctx->scene,g_ctx->render_settings.UI_use_embree);g_cpu_bvh_stale=false;}
    const Ray viewportRay = g_ctx->scene.camera->get_viewport_ray(u, v);
    const Ray renderRay   = g_ctx->scene.camera->get_ray(u, v);
    const Vec3 dv = viewportRay.direction.normalize();
    const Vec3 dr = renderRay.direction.normalize();
    for (int i = 0; i < 3; ++i) { out.viewport_ray_dir[i] = dv[i]; out.render_ray_dir[i] = dr[i]; }
    out.ray_divergence_deg = std::acos(std::clamp(dv.dot(dr), -1.0f, 1.0f)) * 57.2957795f;
    out.depth_of_field = g_ctx->scene.camera->effectiveAperture() > 0.0f;
    out.world_objects = g_ctx->scene.world.objects.size();

    // Etkilesimli yolun SECECEGI isin. Olcum ikisini de yapar ama HANGISININ
    // gercekten kullanildigini bilmeden iki yon arasindaki fark yorumlanamaz.
    // Kosul `useInteractiveViewportSelectionFallback` ile BIREBIR ayni olmak
    // zorunda; ayrilirsa enstruman baska bir secimi tarif eder.
    out.shading_mode = ui.viewport_settings.shading_mode;
    out.interactive_fallback_ray =
        (g_viewport_backend != nullptr || dynamic_cast<Backend::IViewportBackend*>(g_ctx->backend_ptr) != nullptr) &&
        out.shading_mode != 2;

    // ── BVH yolu ────────────────────────────────────────────────────────────
    HitRecord rec{};
    out.bvh_present = static_cast<bool>(g_ctx->scene.bvh);
    if (g_ctx->scene.bvh) {
        HitRecord tmp{};
        if (g_ctx->scene.bvh->hit(viewportRay, 0.001f, 1e30f, tmp)) {
            out.bvh_hit = true;
            out.bvh_object = pickedNameFromHit(tmp);
            out.bvh_t = tmp.t;
        }
    }

    // ── Dogrusal tarama: BVH'ye HIC bakmaz ──────────────────────────────────
    // Yavas oldugu icin degil, BAGIMSIZ oldugu icin burada: BVH'nin AABB
    // budamasini atlar, yani BVH'nin bayat olup olmadigini ancak bu cevap
    // gosterebilir. Teshis yolu oldugu icin maliyeti kabul ediliyor.
    float closest = 1e30f;
    const TriangleMesh* hitMesh = nullptr;
    for (size_t i = 0; i < g_ctx->scene.world.objects.size(); ++i) {
        const auto& obj = g_ctx->scene.world.objects[i];
        if (!obj) continue;
        HitRecord tmp{};
        if (!obj->hit(viewportRay, 0.001f, closest, tmp)) continue;
        const std::string name = pickedNameFromHit(tmp);
        if (isHelperName(name)) continue;
        closest = tmp.t;
        out.linear_hit = true;
        out.linear_object = name;
        out.linear_t = tmp.t;
        out.linear_has_facade = tmp.triangle != nullptr;
        out.linear_has_flat = tmp.tri_mesh != nullptr;
        out.linear_facade_object = facadeNameFromHit(tmp);
        out.linear_flat_object = flatNameFromHit(tmp);
        out.linear_hit_point[0] = tmp.point.x;
        out.linear_hit_point[1] = tmp.point.y;
        out.linear_hit_point[2] = tmp.point.z;
        out.linear_hit_index = static_cast<int>(i);
        hitMesh = tmp.tri_mesh;
        if (std::dynamic_pointer_cast<TriangleMesh>(obj)) out.linear_hit_entry_kind = "TriangleMesh";
        else if (std::dynamic_pointer_cast<HittableInstance>(obj)) out.linear_hit_entry_kind = "HittableInstance";
        else if (std::dynamic_pointer_cast<Triangle>(obj)) out.linear_hit_entry_kind = "Triangle";
        else out.linear_hit_entry_kind = "other";
    }
    // ★★★★ SECIMIN YAPTIGI ARAMANIN BIREBIR AYNISI: POINTER kimligi
    //   (`world_mesh.get() == rec.tri_mesh`), isim DEGIL. Isimle aramak baska
    //   bir soruyu cevaplardi ve enstruman olctugu seyden ayrilirdi -- bir
    //   instance'in paylasilan kaynak mesh'i ile tiklanan kopyasi AYNI ada
    //   sahip olabilir ama AYNI POINTER degildir, ve ariza tam orada.
    if (hitMesh) {
        for (size_t i = 0; i < g_ctx->scene.world.objects.size(); ++i) {
            auto wm = std::dynamic_pointer_cast<TriangleMesh>(g_ctx->scene.world.objects[i]);
            if (wm && wm.get() == hitMesh) { out.linear_identity_index = static_cast<int>(i); break; }
        }
    }

    // ★★★ "Ikisi de isabet etmedi" ANLASMA SAYILMAZ. Oyle saymak, hicbir sey
    //   bulamayan bir olcumu "her sey yolunda"ya cevirirdi.
    out.paths_agree = out.bvh_hit && out.linear_hit && out.bvh_object == out.linear_object;
    out.ok = true;
    return {true, ""};
}

Result pickObjectGpu(float u, float v, GpuPickResult& out) {
    out = GpuPickResult{};
    if (!g_ctx) return {false, "no UI context"};
    if (!std::isfinite(u) || !std::isfinite(v) || u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f)
        return {false, "u and v are normalized screen coordinates in [0,1]"};

    // Viewport backend ONCE denenir: raster'i cizen odur, ve secim cizilenle
    // ayni geometriyi sormak zorunda.
    Backend::VulkanBackendAdapter* vba =
        dynamic_cast<Backend::VulkanBackendAdapter*>(g_viewport_backend.get());
    if (!vba) vba = dynamic_cast<Backend::VulkanBackendAdapter*>(g_ctx->backend_ptr);
    if (!vba) return {false, "no Vulkan raster backend"};

    Backend::VulkanBackendAdapter::ObjectPickResult r;
    vba->pickObjectAtNormalized(u, v, r);
    out.ok = r.ok;
    out.hit = r.hit;
    out.object = r.object;
    out.instance_index = r.instance_index;
    out.mesh_key = r.mesh_key;
    out.reason = r.reason;
    out.gpu_ms = r.gpu_ms;
    return {true, ""};
}

std::vector<std::string> listObjects() {
    std::vector<std::string> names;
    if (!g_ctx) return names;
    std::unordered_set<std::string> seen;
    for (auto& obj : g_ctx->scene.world.objects) {
        if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (tm->nodeName.empty()) continue;
            if (g_ctx->scene.isEditorPendingDeleteObjectName(tm->nodeName)) continue;
            if (seen.insert(tm->nodeName).second) names.push_back(tm->nodeName);
        } else if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
            const std::string& name = tri->getNodeName();
            if (name.empty()) continue;
            if (g_ctx->scene.isEditorPendingDeleteObjectName(name)) continue;
            if (seen.insert(name).second) names.push_back(name);
        }
    }
    return names;
}

bool objectExists(const std::string& name) {
    if (!g_ctx || name.empty()) return false;
    if (g_ctx->scene.isEditorPendingDeleteObjectName(name)) return false;
    if (findFlatMesh(*g_ctx, name)) return true;
    for (const auto& obj : g_ctx->scene.world.objects) {
        if (auto spline = std::dynamic_pointer_cast<MeshEdit::SplineObject>(obj)) {
            if (spline->nodeName == name) return true;
        }
        if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
            if (tri->getNodeName() == name) return true;
        }
    }
    return false;
}

Result getObjectInfo(const std::string& name, ObjectInfo& out) {
    if (!g_ctx) return notBound();
    if (!objectExists(name)) return Result::fail("object not found: " + name);

    out = {};
    out.name = name;
    {
        ObjectVisibility vis;
        out.visible = getObjectVisibility(name, vis).ok && vis.visible;
    }

    // ★ Walk EVERY mesh carrying this name, not just the first hit. A
    // multi-material import is one object spread over several flat meshes,
    // so a first-hit read reports a slice of the object as the whole -- and
    // nothing in the reply would say so.
    Vec3 lo(0.0f), hi(0.0f);
    bool seen = false;
    auto accumulate = [&](const Vec3& p) {
        if (!seen) { lo = hi = p; seen = true; return; }
        lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
        hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
    };

    for (auto& obj : g_ctx->scene.world.objects) {
        if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (tm->nodeName != name) continue;
            PrefabSource::mergeId(out.prefab_source_id, *tm, out.mesh_count == 0);
            ++out.mesh_count;
            out.triangle_count += tm->num_triangles();
            out.vertex_count += tm->num_vertices();
            if (!tm->geometry) continue;
            const Vec3* positions = tm->geometry->get_positions_orig();
            const size_t count = tm->geometry->get_vertex_count();
            if (!positions) continue;
            for (size_t i = 0; i < count; ++i) accumulate(positions[i]);
        }
    }

    // Facade path: objects still built from per-face Triangles never appear
    // as a TriangleMesh, so a flat-only sweep reports them as empty.
    if (out.mesh_count == 0) {
        for (auto& obj : g_ctx->scene.world.objects) {
            auto tri = std::dynamic_pointer_cast<Triangle>(obj);
            if (!tri || tri->getNodeName() != name) continue;
            ++out.triangle_count;
            out.vertex_count += 3;
            accumulate(tri->getV0());
            accumulate(tri->getV1());
            accumulate(tri->getV2());
        }
    }

    if (!seen) {
        // Bounds genuinely absent (an object with no geometry). Report that
        // rather than leaving zeroed corners that read as a point at origin.
        return Result::success();
    }

    out.has_bounds = true;
    out.local_min = lo;
    out.local_max = hi;

    Matrix4x4 world;
    if (getObjectWorldTransform(name, world, nullptr).ok) {
        // Transform all eight corners: rotation turns the local box, so
        // mapping only min/max would shrink or skew the result.
        bool first = true;
        Vec3 wlo(0.0f), whi(0.0f);
        for (int corner = 0; corner < 8; ++corner) {
            const Vec3 local((corner & 1) ? hi.x : lo.x,
                             (corner & 2) ? hi.y : lo.y,
                             (corner & 4) ? hi.z : lo.z);
            const Vec3 p = world.transform_point(local);
            if (first) { wlo = whi = p; first = false; continue; }
            wlo.x = std::min(wlo.x, p.x); wlo.y = std::min(wlo.y, p.y); wlo.z = std::min(wlo.z, p.z);
            whi.x = std::max(whi.x, p.x); whi.y = std::max(whi.y, p.y); whi.z = std::max(whi.z, p.z);
        }
        out.world_min = wlo;
        out.world_max = whi;
    } else {
        out.world_min = lo;
        out.world_max = hi;
    }
    return Result::success();
}

// ---------------------------------------------------------------------------
// Mesh data (Faz 3a).
// ---------------------------------------------------------------------------
Result getMeshPositions(const std::string& name, MeshBufferView& out) {
    if (!g_ctx) return notBound();
    TriangleMesh* tm = findFlatMesh(*g_ctx, name);
    if (!tm || !tm->geometry) return Result::fail("object not found: " + name);
    const Vec3* p = tm->geometry->get_positions_orig();
    if (!p) return Result::fail("object has no position data: " + name);
    out.data = const_cast<float*>(reinterpret_cast<const float*>(p));
    out.vertex_count = tm->geometry->get_vertex_count();
    out.components = 3;
    return Result::success();
}

Result getMeshNormals(const std::string& name, MeshBufferView& out) {
    if (!g_ctx) return notBound();
    TriangleMesh* tm = findFlatMesh(*g_ctx, name);
    if (!tm || !tm->geometry) return Result::fail("object not found: " + name);
    const Vec3* n = tm->geometry->get_normals_orig();
    if (!n) return Result::fail("object has no normal data: " + name);
    out.data = const_cast<float*>(reinterpret_cast<const float*>(n));
    out.vertex_count = tm->geometry->get_vertex_count();
    out.components = 3;
    return Result::success();
}

Result getMeshUVs(const std::string& name, MeshBufferView& out) {
    if (!g_ctx) return notBound();
    TriangleMesh* tm = findFlatMesh(*g_ctx, name);
    if (!tm || !tm->geometry) return Result::fail("object not found: " + name);
    const Vec2* uv = tm->geometry->get_uvs();
    if (!uv) return Result::fail("object has no UV data: " + name);
    out.data = const_cast<float*>(reinterpret_cast<const float*>(uv));
    out.vertex_count = tm->geometry->get_vertex_count();
    out.components = 2;
    return Result::success();
}

namespace {

Result checkMeshWrite(TriangleMesh*& tm, const std::string& name, size_t vertex_count) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    tm = findFlatMesh(*g_ctx, name);
    if (!tm || !tm->geometry) return Result::fail("object not found: " + name);
    const size_t expected = tm->geometry->get_vertex_count();
    if (vertex_count != expected) {
        return Result::fail("vertex count mismatch for '" + name + "': expected " +
                             std::to_string(expected) + ", got " + std::to_string(vertex_count));
    }
    return Result::success();
}

} // namespace

Result setMeshPositions(const std::string& name, const float* data, size_t vertex_count) {
    if (!data) return Result::fail("positions data is null");
    TriangleMesh* tm = nullptr;
    Result err = checkMeshWrite(tm, name, vertex_count);
    if (!err) return err;

    Vec3* po = tm->geometry->get_attribute_data_mut<Vec3>("P_orig");
    if (!po) return Result::fail("object has no P_orig buffer: " + name);
    std::memcpy(po, data, vertex_count * sizeof(Vec3));
    if (tm->transform) GeometryNodesV2::rebakeFromOrig(*tm);
    scheduleSceneMutationRebuilds(*g_ctx, true);
    return Result::success();
}

Result setMeshNormals(const std::string& name, const float* data, size_t vertex_count) {
    if (!data) return Result::fail("normals data is null");
    TriangleMesh* tm = nullptr;
    Result err = checkMeshWrite(tm, name, vertex_count);
    if (!err) return err;

    Vec3* no = tm->geometry->get_attribute_data_mut<Vec3>("N_orig");
    if (!no) return Result::fail("object has no N_orig buffer: " + name);
    std::memcpy(no, data, vertex_count * sizeof(Vec3));
    if (tm->transform) GeometryNodesV2::rebakeFromOrig(*tm);
    scheduleSceneMutationRebuilds(*g_ctx, true);
    return Result::success();
}

Result setMeshUVs(const std::string& name, const float* data, size_t vertex_count) {
    if (!data) return Result::fail("uvs data is null");
    TriangleMesh* tm = nullptr;
    Result err = checkMeshWrite(tm, name, vertex_count);
    if (!err) return err;

    Vec2* uv = tm->geometry->get_uvs_mut();
    if (!uv) return Result::fail("object has no UV buffer: " + name);
    std::memcpy(uv, data, vertex_count * sizeof(Vec2));
    scheduleSceneMutationRebuilds(*g_ctx, false);
    return Result::success();
}

Result recomputeMeshNormals(const std::string& name) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    TriangleMesh* tm = findFlatMesh(*g_ctx, name);
    if (!tm || !tm->geometry) return Result::fail("object not found: " + name);

    GeometryNodesV2::recomputeOrigNormals(*tm->geometry);
    if (tm->transform) GeometryNodesV2::rebakeFromOrig(*tm);
    scheduleSceneMutationRebuilds(*g_ctx, true);
    return Result::success();
}

namespace {

// Flat-only transform lookup: every scene node type (skinned, terrain, water,
// procedural, imported) is a flat SoA TriangleMesh — the API has no facade path.
Transform* findObjectTransform(UIContext& ctx, const std::string& name, Result& err) {
    for (const auto& object : ctx.scene.world.objects) {
        auto spline = std::dynamic_pointer_cast<MeshEdit::SplineObject>(object);
        if (spline && spline->nodeName == name) {
            if (!spline->transform) {
                err = Result::fail("spline has no transform handle: " + name);
                return nullptr;
            }
            return spline->transform.get();
        }
    }
    TriangleMesh* fm = findFlatMesh(ctx, name);
    if (!fm) {
        err = Result::fail("object not found: " + name);
        return nullptr;
    }
    if (!fm->transform) {
        err = Result::fail("object has no transform handle: " + name);
        return nullptr;
    }
    return fm->transform.get();
}

} // namespace

Result getObjectTransform(const std::string& name, Matrix4x4& out) {
    if (!g_ctx) return notBound();
    Result err;
    Transform* t = findObjectTransform(*g_ctx, name, err);
    if (!t) return err;
    out = t->base;
    return Result::success();
}

// Forward declaration: the rigid body list lives with the physics section far
// below, but the simulated-pose reader has to consult it.
static RayTrophiSim::RigidBodyObject* findRigidBodyForNode(const std::string& object_name);

Result getObjectWorldTransform(const std::string& name, Matrix4x4& out, bool* out_simulated) {
    if (!g_ctx) return notBound();
    if (out_simulated) *out_simulated = false;
    Result err;
    Transform* t = findObjectTransform(*g_ctx, name, err);
    if (!t) return err;
    out = t->getFinal();

    // ★★★ Measured 2026-08-19, and it cost a wrong fix first: the rigid solver
    // does not write a transform AT ALL. RigidBodySystem::step bakes the world
    // delta D = B(t)*inv(B0) straight into the mesh vertices (rigid_baker_) and
    // deliberately leaves the transform handle alone, because moving an
    // imported object's transform corrupted it in the renderer. So both
    // Transform::base AND Transform::current keep reading the spawn pose while
    // the object visibly falls.
    //
    // `last_rigid_delta` is the pose-tracking authority (RigidBodySystem.h says
    // so in as many words). Compose it onto the unchanged spawn transform.
    // NOT last_written_pivot: that is D applied to the authored PIVOT POINT,
    // which is identity for many objects and nowhere near the geometry on
    // imported meshes.
    if (const RayTrophiSim::RigidBodyObject* rb = findRigidBodyForNode(name)) {
        if (rb->has_written && rb->kind == RayTrophiSim::BodyKind::Rigid) {
            if (rb->render_writeback == RayTrophiSim::RigidRenderWriteback::Bake) {
                out = rb->last_rigid_delta * out;
            }
            if (out_simulated) *out_simulated = true;
        }
    }
    return Result::success();
}

Result setObjectTransform(const std::string& name, const Matrix4x4& matrix) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!g_history) return Result::fail("rtapi has no SceneHistory bound");

    Result err;
    Transform* t = findObjectTransform(*g_ctx, name, err);
    if (!t) return err;

    TransformState old_state;
    old_state.matrix = t->base;
    TransformState new_state;
    new_state.matrix = matrix;

    // Same sequence as the gizmo drag-commit path: apply through the command
    // (so backend TLAS/refit bookkeeping runs), then record it for undo.
    auto cmd = std::make_unique<TransformCommand>(name, old_state, new_state);
    cmd->execute(*g_ctx);
    g_history->record(std::move(cmd));
    ProjectManager::getInstance().markModified();
    return Result::success();
}

Result deleteObject(const std::string& name) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!g_history) return Result::fail("rtapi has no SceneHistory bound");
    for (const auto& object : g_ctx->scene.world.objects) {
        auto spline = std::dynamic_pointer_cast<MeshEdit::SplineObject>(object);
        if (spline && spline->nodeName == name) {
            return MeshEdit::deleteSplineObject(*g_ctx, *g_history, spline)
                ? Result::success() : Result::fail("failed to delete spline: " + name);
        }
    }
    if (!objectExists(name)) return Result::fail("object not found: " + name);

    // Empty facade list: flat nodes are captured inside the command's execute().
    auto cmd = std::make_unique<DeleteObjectCommand>(name, std::vector<std::shared_ptr<Triangle>>{});
    cmd->execute(*g_ctx);
    g_history->record(std::move(cmd));
    return Result::success();
}

Result duplicateObject(const std::string& name, std::string& out_new_name) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    out_new_name.clear();

    // Locate the flat mesh + its world index, then drive the UI's own duplicate
    // flow through the selection — it owns the deep SoA copy, selection-cache
    // registration and the incremental backend clone; reimplementing that here
    // would rot the moment the UI path evolves.
    std::shared_ptr<TriangleMesh> mesh;
    int index = -1;
    for (size_t i = 0; i < g_ctx->scene.world.objects.size(); ++i) {
        if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(g_ctx->scene.world.objects[i])) {
            if (tm->nodeName == name &&
                !g_ctx->scene.isEditorPendingDeleteObjectName(name)) {
                mesh = tm;
                index = static_cast<int>(i);
                break;
            }
        }
    }
    if (!mesh) return Result::fail("object not found: " + name);

    auto rep = std::make_shared<Triangle>(mesh, 0u);
    g_ctx->selection.clearSelection();
    g_ctx->selection.selectObject(mesh, index, name, 0u, rep);

    ui.triggerDuplicate(*g_ctx);

    if (g_ctx->selection.hasSelection() && g_ctx->selection.selected.name != name) {
        out_new_name = g_ctx->selection.selected.name;
        return Result::success();
    }
    return Result::fail("duplicate failed for: " + name);
}

Result importModel(const std::string& filepath) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
#ifndef RT_PLAYER
    if (StudioUsd::accepts(filepath)) {
        std::string error;
        return StudioUsd::begin(ui, filepath, error) ? Result::success() : Result::fail(error);
    }
#endif
    const bool ok = ProjectManager::getInstance().importModel(
        filepath, g_ctx->scene, g_ctx->renderer, g_ctx->backend_ptr);
    if (!ok) return Result::fail("import failed: " + filepath);
    scheduleSceneMutationRebuilds(*g_ctx, true);
    g_ctx->start_render = true;
    ui.mesh_cache_valid = false;   // new nodes need fresh selection caches
    return Result::success();
}

Result exportSceneGltf(const std::string& filepath,
                       const SceneExportOptions& options,
                       SceneExportStats& out_stats) {
    out_stats = SceneExportStats{};
    if (!g_ctx) return notBound();
    if (filepath.empty()) return Result::fail("filepath is empty");

    std::string ext = std::filesystem::path(filepath).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext != ".glb" && ext != ".gltf") {
        return Result::fail("filepath must end in .glb or .gltf (got '" + ext + "')");
    }

    ExportSettings settings;
    settings.export_geometry = options.geometry;
    settings.export_materials = options.materials;
    settings.export_cameras = options.cameras;
    settings.export_lights = options.lights;
    settings.export_animations = options.animations;
    settings.export_skinning = options.skinning;
    settings.export_selected_only = options.selected_only;
    settings.bake_terrain_materials = options.bake_terrain_materials;
    settings.terrain_bake_resolution = options.terrain_bake_resolution;
    settings.use_gpu_instancing_extension = options.gpu_instancing;
    settings.binary_mode = (ext == ".glb");

    std::vector<std::shared_ptr<Hittable>> selected;
    if (options.selected_only) {
        for (const SelectableItem& item : g_ctx->selection.multi_selection) {
            if (item.type != SelectableType::Object) continue;
            if (item.mesh_object)  selected.push_back(item.mesh_object);
            else if (item.object)  selected.push_back(item.object);
        }
        if (selected.empty()) return Result::fail("selected_only requested but nothing is selected");
    }

    SceneExporter& exporter = SceneExporter::getInstance();
    const bool ok = exporter.exportScene(filepath, g_ctx->scene, settings, selected);

    const rtgltf::WriteStats& s = exporter.last_stats;
    out_stats.meshes = s.mesh_count;
    out_stats.primitives = s.primitive_count;
    out_stats.triangles = s.triangle_count;
    out_stats.vertices = s.vertex_count;
    out_stats.nodes = s.node_count;
    out_stats.instances = s.instance_count;
    out_stats.instanced_groups = s.instanced_group_count;
    out_stats.materials = s.material_count;
    out_stats.images = s.image_count;
    out_stats.file_bytes = s.file_bytes;
    out_stats.peak_writer_mb = s.peak_writer_mb;
    out_stats.seconds_total = s.seconds_total;
    out_stats.seconds_collect = s.seconds_collect;
    out_stats.seconds_materials = s.seconds_materials;
    out_stats.seconds_plan = s.seconds_plan;
    out_stats.seconds_write = s.seconds_write;

    if (!ok) {
        return Result::fail(exporter.last_error.empty()
            ? ("export failed: " + filepath)
            : ("export failed: " + exporter.last_error));
    }
    return Result::success();
}

Result sceneExportEstimate(const SceneExportOptions& options,
                           SceneExportEstimate& out_estimate) {
    out_estimate = SceneExportEstimate{};
    if (!g_ctx) return notBound();

    ExportSettings settings;
    settings.export_geometry = options.geometry;
    settings.export_materials = options.materials;
    settings.export_cameras = options.cameras;
    settings.export_lights = options.lights;
    settings.export_animations = options.animations;
    settings.export_skinning = options.skinning;
    settings.export_selected_only = options.selected_only;
    settings.bake_terrain_materials = options.bake_terrain_materials;
    settings.terrain_bake_resolution = options.terrain_bake_resolution;
    settings.use_gpu_instancing_extension = options.gpu_instancing;

    // ★ The SAME call the panel makes, not a re-implementation. A second copy
    // of the counting rules is exactly how the panel drifted away from the
    // writer in the first place.
    const SceneExporter::ExportEstimate est =
        SceneExporter::getInstance().computeExportEstimate(g_ctx->scene, settings);

    out_estimate.objects = est.object_count;
    out_estimate.triangles = est.triangle_count;
    out_estimate.legacy_triangles = est.legacy_triangle_count;
    out_estimate.instances = est.instance_count;
    out_estimate.unique_instance_sources = est.unique_instance_sources;
    out_estimate.instance_triangles = est.instance_triangle_count;
    out_estimate.materialised_instance_triangles = est.materialised_instance_triangles;
    out_estimate.estimated_peak_mb = est.estimated_peak_mb;
    return Result::success();
}

namespace {

std::shared_ptr<TriangleMesh> createPrimitiveMesh(const std::string& type_in, float size, const std::string& name) {
    std::string type = type_in;
    std::transform(type.begin(), type.end(), type.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    auto mesh = std::make_shared<TriangleMesh>();
    mesh->nodeName = name;
    mesh->transform = std::make_shared<Transform>();

    mesh->geometry->add_attribute<Vec3>("P");
    mesh->geometry->add_attribute<Vec3>("N");
    mesh->geometry->add_attribute<Vec3>("P_orig");
    mesh->geometry->add_attribute<Vec3>("N_orig");
    mesh->geometry->add_attribute<Vec2>("uv");
    mesh->geometry->add_attribute<uint16_t>("materialID");

    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<Vec2> uvs;
    auto& indices = mesh->geometry->indices;
    indices.clear();

    const float hs = size * 0.5f;
    constexpr float M_PI_F = 3.14159265358979323846f;

    if (type == "cube" || type == "box") {
        static const Vec3 face_normals[6] = {
            Vec3(0, 0, 1), Vec3(0, 0, -1),
            Vec3(1, 0, 0), Vec3(-1, 0, 0),
            Vec3(0, 1, 0), Vec3(0, -1, 0)
        };
        const Vec3 face_verts[6][4] = {
            { Vec3(-hs, -hs,  hs), Vec3( hs, -hs,  hs), Vec3( hs,  hs,  hs), Vec3(-hs,  hs,  hs) },
            { Vec3( hs, -hs, -hs), Vec3(-hs, -hs, -hs), Vec3(-hs,  hs, -hs), Vec3( hs,  hs, -hs) },
            { Vec3( hs, -hs,  hs), Vec3( hs, -hs, -hs), Vec3( hs,  hs, -hs), Vec3( hs,  hs,  hs) },
            { Vec3(-hs, -hs, -hs), Vec3(-hs, -hs,  hs), Vec3(-hs,  hs,  hs), Vec3(-hs,  hs, -hs) },
            { Vec3(-hs,  hs,  hs), Vec3( hs,  hs,  hs), Vec3( hs,  hs, -hs), Vec3(-hs,  hs, -hs) },
            { Vec3(-hs, -hs, -hs), Vec3( hs, -hs, -hs), Vec3( hs, -hs,  hs), Vec3(-hs, -hs,  hs) }
        };
        static const Vec2 face_uvs[4] = {
            Vec2(0.0f, 0.0f), Vec2(1.0f, 0.0f), Vec2(1.0f, 1.0f), Vec2(0.0f, 1.0f)
        };

        for (int f = 0; f < 6; ++f) {
            uint32_t base_idx = static_cast<uint32_t>(positions.size());
            for (int v = 0; v < 4; ++v) {
                positions.push_back(face_verts[f][v]);
                normals.push_back(face_normals[f]);
                uvs.push_back(face_uvs[v]);
            }
            indices.push_back(base_idx + 0);
            indices.push_back(base_idx + 1);
            indices.push_back(base_idx + 2);
            indices.push_back(base_idx + 0);
            indices.push_back(base_idx + 2);
            indices.push_back(base_idx + 3);
        }
    } else if (type == "plane") {
        positions = {
            Vec3(-hs, 0.0f, -hs), Vec3( hs, 0.0f, -hs),
            Vec3( hs, 0.0f,  hs), Vec3(-hs, 0.0f,  hs)
        };
        normals = {
            Vec3(0, 1, 0), Vec3(0, 1, 0), Vec3(0, 1, 0), Vec3(0, 1, 0)
        };
        uvs = {
            Vec2(0.0f, 0.0f), Vec2(1.0f, 0.0f), Vec2(1.0f, 1.0f), Vec2(0.0f, 1.0f)
        };
        indices = { 0, 2, 1, 0, 3, 2 };
    } else if (type == "sphere") {
        const int stacks = 20;
        const int slices = 32;
        const float radius = hs;

        for (int i = 0; i <= stacks; ++i) {
            float phi = M_PI_F * static_cast<float>(i) / static_cast<float>(stacks);
            float cos_phi = std::cos(phi);
            float sin_phi = std::sin(phi);

            for (int j = 0; j <= slices; ++j) {
                float theta = 2.0f * M_PI_F * static_cast<float>(j) / static_cast<float>(slices);
                float cos_theta = std::cos(theta);
                float sin_theta = std::sin(theta);

                Vec3 norm(sin_phi * cos_theta, cos_phi, sin_phi * sin_theta);
                Vec3 pos = norm * radius;
                Vec2 uv(static_cast<float>(j) / static_cast<float>(slices), 1.0f - static_cast<float>(i) / static_cast<float>(stacks));

                positions.push_back(pos);
                normals.push_back(norm);
                uvs.push_back(uv);
            }
        }

        for (int i = 0; i < stacks; ++i) {
            for (int j = 0; j < slices; ++j) {
                uint32_t first = static_cast<uint32_t>(i * (slices + 1) + j);
                uint32_t second = first + static_cast<uint32_t>(slices + 1);

                indices.push_back(first);
                indices.push_back(second);
                indices.push_back(first + 1);

                indices.push_back(second);
                indices.push_back(second + 1);
                indices.push_back(first + 1);
            }
        }
    } else if (type == "cylinder") {
        const int slices = 32;
        const float radius = hs;
        const float half_h = hs;

        for (int i = 0; i <= slices; ++i) {
            float theta = 2.0f * M_PI_F * static_cast<float>(i) / static_cast<float>(slices);
            float cos_t = std::cos(theta);
            float sin_t = std::sin(theta);
            Vec3 n(cos_t, 0.0f, sin_t);
            float u = static_cast<float>(i) / static_cast<float>(slices);

            positions.push_back(Vec3(radius * cos_t, -half_h, radius * sin_t));
            normals.push_back(n);
            uvs.push_back(Vec2(u, 0.0f));

            positions.push_back(Vec3(radius * cos_t, half_h, radius * sin_t));
            normals.push_back(n);
            uvs.push_back(Vec2(u, 1.0f));
        }

        for (int i = 0; i < slices; ++i) {
            uint32_t b0 = static_cast<uint32_t>(i * 2);
            uint32_t t0 = b0 + 1;
            uint32_t b1 = b0 + 2;
            uint32_t t1 = b0 + 3;

            indices.push_back(b0);
            indices.push_back(b1);
            indices.push_back(t0);

            indices.push_back(t0);
            indices.push_back(b1);
            indices.push_back(t1);
        }

        uint32_t top_center_idx = static_cast<uint32_t>(positions.size());
        positions.push_back(Vec3(0.0f, half_h, 0.0f));
        normals.push_back(Vec3(0.0f, 1.0f, 0.0f));
        uvs.push_back(Vec2(0.5f, 0.5f));

        uint32_t top_ring_start = static_cast<uint32_t>(positions.size());
        for (int i = 0; i <= slices; ++i) {
            float theta = 2.0f * M_PI_F * static_cast<float>(i) / static_cast<float>(slices);
            float cos_t = std::cos(theta);
            float sin_t = std::sin(theta);
            positions.push_back(Vec3(radius * cos_t, half_h, radius * sin_t));
            normals.push_back(Vec3(0.0f, 1.0f, 0.0f));
            uvs.push_back(Vec2(0.5f + 0.5f * cos_t, 0.5f + 0.5f * sin_t));
        }

        for (int i = 0; i < slices; ++i) {
            indices.push_back(top_center_idx);
            indices.push_back(top_ring_start + i + 1);
            indices.push_back(top_ring_start + i);
        }

        uint32_t bot_center_idx = static_cast<uint32_t>(positions.size());
        positions.push_back(Vec3(0.0f, -half_h, 0.0f));
        normals.push_back(Vec3(0.0f, -1.0f, 0.0f));
        uvs.push_back(Vec2(0.5f, 0.5f));

        uint32_t bot_ring_start = static_cast<uint32_t>(positions.size());
        for (int i = 0; i <= slices; ++i) {
            float theta = 2.0f * M_PI_F * static_cast<float>(i) / static_cast<float>(slices);
            float cos_t = std::cos(theta);
            float sin_t = std::sin(theta);
            positions.push_back(Vec3(radius * cos_t, -half_h, radius * sin_t));
            normals.push_back(Vec3(0.0f, -1.0f, 0.0f));
            uvs.push_back(Vec2(0.5f + 0.5f * cos_t, 0.5f + 0.5f * sin_t));
        }

        for (int i = 0; i < slices; ++i) {
            indices.push_back(bot_center_idx);
            indices.push_back(bot_ring_start + i);
            indices.push_back(bot_ring_start + i + 1);
        }
    } else if (type == "torus") {
        const int main_segments = 32;
        const int tube_segments = 16;
        const float R = hs * 0.7f;
        const float r = hs * 0.3f;

        for (int i = 0; i <= main_segments; ++i) {
            float u = 2.0f * M_PI_F * static_cast<float>(i) / static_cast<float>(main_segments);
            float cos_u = std::cos(u);
            float sin_u = std::sin(u);

            for (int j = 0; j <= tube_segments; ++j) {
                float v = 2.0f * M_PI_F * static_cast<float>(j) / static_cast<float>(tube_segments);
                float cos_v = std::cos(v);
                float sin_v = std::sin(v);

                Vec3 pos(
                    (R + r * cos_v) * cos_u,
                    r * sin_v,
                    (R + r * cos_v) * sin_u
                );
                Vec3 norm(cos_v * cos_u, sin_v, cos_v * sin_u);
                Vec2 uv(static_cast<float>(i) / static_cast<float>(main_segments), static_cast<float>(j) / static_cast<float>(tube_segments));

                positions.push_back(pos);
                normals.push_back(norm);
                uvs.push_back(uv);
            }
        }

        for (int i = 0; i < main_segments; ++i) {
            for (int j = 0; j < tube_segments; ++j) {
                uint32_t first = static_cast<uint32_t>(i * (tube_segments + 1) + j);
                uint32_t second = first + static_cast<uint32_t>(tube_segments + 1);

                indices.push_back(first);
                indices.push_back(second);
                indices.push_back(first + 1);

                indices.push_back(second);
                indices.push_back(second + 1);
                indices.push_back(first + 1);
            }
        }
    } else {
        return nullptr;
    }

    size_t vCount = positions.size();
    mesh->geometry->resize_vertices(vCount);

    Vec3* pos = mesh->geometry->get_attribute_data_mut<Vec3>("P");
    Vec3* norm = mesh->geometry->get_attribute_data_mut<Vec3>("N");
    Vec3* origP = mesh->geometry->get_attribute_data_mut<Vec3>("P_orig");
    Vec3* origN = mesh->geometry->get_attribute_data_mut<Vec3>("N_orig");
    Vec2* uv_ptr = mesh->geometry->get_attribute_data_mut<Vec2>("uv");
    uint16_t* matIDs = mesh->geometry->get_attribute_data_mut<uint16_t>("materialID");

    if (pos && origP) {
        std::memcpy(pos, positions.data(), vCount * sizeof(Vec3));
        std::memcpy(origP, positions.data(), vCount * sizeof(Vec3));
    }
    if (norm && origN) {
        std::memcpy(norm, normals.data(), vCount * sizeof(Vec3));
        std::memcpy(origN, normals.data(), vCount * sizeof(Vec3));
    }
    if (uv_ptr) {
        std::memcpy(uv_ptr, uvs.data(), vCount * sizeof(Vec2));
    }
    if (matIDs) {
        std::memset(matIDs, 0, vCount * sizeof(uint16_t));
    }

    mesh->build_local_bvh();
    return mesh;
}

} // namespace

Result addPrimitive(const std::string& type, const std::string& requested_name, float size, std::string& out_new_name) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!g_history) return Result::fail("rtapi has no SceneHistory bound");
    if (size <= 0.0f) return Result::fail("size must be positive");

    std::string base_name = requested_name;
    if (base_name.empty()) {
        base_name = type;
        if (!base_name.empty()) base_name[0] = static_cast<char>(std::toupper(base_name[0]));
    }

    std::string candidate_name = base_name;
    int index = 1;
    // ★ A deleted object stays in world.objects under its name until the
    // pending deletes are compacted, and the name stays marked deleted.
    // objectExists() says "free" for it, so re-adding a just-deleted name used
    // to build a mesh that every reader treated as deleted (and compaction
    // would erase): success returned, no object in the scene (2026-10-19, the
    // second run of every test that adds and deletes the same primitive).
    while (objectExists(candidate_name) ||
           g_ctx->scene.isEditorPendingDeleteObjectName(candidate_name)) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), ".%03d", index++);
        candidate_name = base_name + buf;
    }

    auto mesh = createPrimitiveMesh(type, size, candidate_name);
    if (!mesh) return Result::fail("unknown primitive type '" + type + "' (expected cube|sphere|plane|cylinder|torus)");

    g_history->executeAndRecord(*g_ctx, std::make_unique<AddObjectCommand>(mesh));

    out_new_name = candidate_name;
    return Result::success();
}

Result getMaterialParam(const std::string& object_name, const std::string& param,
                        MaterialParamValue& out) {
    if (!g_ctx) return notBound();
    if (!objectExists(object_name)) return Result::fail("object not found: " + object_name);

    MaterialParamKind kind;
    bool is_color = false;
    if (!parseMaterialParam(param, kind, is_color)) {
        return Result::fail("unknown material parameter: " + param);
    }

    const auto ids = objectMaterialIds(*g_ctx, object_name);
    for (uint16_t id : ids) {
        auto* material = dynamic_cast<PrincipledBSDF*>(MaterialManager::getInstance().getMaterial(id));
        if (!material) continue;
        const MaterialValue value = readMaterialValue(*material, kind);
        out = {};
        out.is_color = is_color;
        out.scalar = value.scalar;
        out.color = value.color;
        return Result::success();
    }
    return Result::fail("object has no Principled BSDF material: " + object_name);
}

namespace {

Result setMaterialParamValue(const std::string& object_name, const std::string& param,
                             const MaterialValue& requested, bool supplied_color) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!g_history) return Result::fail("rtapi has no SceneHistory bound");
    if (!objectExists(object_name)) return Result::fail("object not found: " + object_name);

    MaterialParamKind kind;
    bool expects_color = false;
    if (!parseMaterialParam(param, kind, expects_color)) {
        return Result::fail("unknown material parameter: " + param);
    }
    if (expects_color != supplied_color) {
        return Result::fail(param + (expects_color ? " expects an RGB value" : " expects a scalar value"));
    }

    if (Result r = validateMaterialParamValue(kind, supplied_color, requested); !r) {
        return Result::fail(param + " " + r.error);
    }

    std::vector<MaterialEdit> edits;
    for (uint16_t id : objectMaterialIds(*g_ctx, object_name)) {
        auto* material = dynamic_cast<PrincipledBSDF*>(MaterialManager::getInstance().getMaterial(id));
        if (!material) continue;
        MaterialEdit edit;
        edit.material_id = id;
        edit.before = readMaterialValue(*material, kind);
        edit.after = requested;
        edits.push_back(edit);
    }
    if (edits.empty()) {
        return Result::fail("object has no Principled BSDF material: " + object_name);
    }

    auto command = std::make_unique<MaterialParamCommand>(object_name, param, kind, std::move(edits));
    command->execute(*g_ctx);
    g_history->record(std::move(command));
    return Result::success();
}

} // namespace

Result setMaterialParam(const std::string& object_name, const std::string& param, float value) {
    MaterialValue requested;
    requested.scalar = value;
    return setMaterialParamValue(object_name, param, requested, false);
}

Result setMaterialParam(const std::string& object_name, const std::string& param, const Vec3& value) {
    MaterialValue requested;
    requested.color = value;
    return setMaterialParamValue(object_name, param, requested, true);
}

// Light facade (list/get/add/delete + position, direction, color, intensity,
// cone and area parameters) moved to Api/RtApiLights.cpp.

Result undo() {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!g_history || !g_history->canUndo()) return Result::fail("nothing to undo");
    g_history->undo(*g_ctx);
    return Result::success();
}

Result redo() {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!g_history || !g_history->canRedo()) return Result::fail("nothing to redo");
    g_history->redo(*g_ctx);
    return Result::success();
}

std::string undoDescription() {
    return g_history ? g_history->getUndoDescription() : std::string();
}

std::string redoDescription() {
    return g_history ? g_history->getRedoDescription() : std::string();
}

Result requestRender() {
    if (!g_ctx) return notBound();
    g_ctx->start_render = true;
    return Result::success();
}

Result resetAccumulation() {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("accumulation is owned by the final render job");
    if (g_ctx->backend_ptr) g_ctx->backend_ptr->resetAccumulation();
    g_ctx->renderer.resetCPUAccumulation();
    return Result::success();
}

Result renderFrame(const std::string& output_path, int spp) {
    if (!g_ctx) return notBound();
    if (output_path.empty()) return Result::fail("render output path is empty");
    if (spp <= 0) return Result::fail("render spp must be greater than zero");
    if (g_render_job.state == RenderJobState::Rendering) {
        return Result::fail("a final render job is already running");
    }
    if (rendering_in_progress.load() || g_ctx->is_animation_mode) {
        return Result::fail("cannot start a final render while animation rendering is active");
    }

    std::error_code path_error;
    std::filesystem::path path = std::filesystem::absolute(output_path, path_error);
    if (path_error) return Result::fail("invalid render output path: " + output_path);
    if (!path.has_extension()) path += ".png";
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (extension != ".png") return Result::fail("final render output must be a .png file");

    const std::filesystem::path parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, path_error);
        if (path_error) return Result::fail("cannot create render output directory: " + parent.string());
    }

    g_render_job = {};
    g_render_job.state = RenderJobState::Rendering;
    g_render_job.output_path = path.lexically_normal().string();
    g_render_job.target_samples = spp;

    rendering_stopped_cpu = false;
    rendering_stopped_gpu = false;
    g_ctx->renderer.resetCPUAccumulation();
    if (g_ctx->backend_ptr) g_ctx->backend_ptr->resetAccumulation();
    g_ctx->render_settings.final_render_samples = spp;
    g_ctx->render_settings.render_target_samples = spp;
    g_ctx->render_settings.render_current_samples = 0;
    g_ctx->render_settings.render_progress = 0.0f;
    g_ctx->render_settings.render_elapsed_seconds = 0.0f;
    g_ctx->render_settings.render_estimated_remaining = 0.0f;
    g_ctx->render_settings.is_rendering_active = true;
    g_ctx->render_settings.is_render_paused = false;
    g_ctx->render_settings.is_final_render_mode = true;

    // Already in Rendered: a deferred RT upload must be flushed even if the
    // mode-transition block does not run. Otherwise the transition owns it.
    if (ui.viewport_settings.shading_mode == 2) {
        Hair::UploadPolicy::ForceRT force;
        g_ctx->renderer.uploadHairToGPU();
    }
    // Final output must come from the path-traced Rendered viewport. The normal
    // mode-transition block owns backend creation/full sync if we came from Solid.
    ui.viewport_settings.shading_mode = 2;
    g_ctx->start_render = true;
    
    // ★★★ A render must NOT touch the volume counters. This used to call
    // setVolumeInstrumentation(true) here "so probe queries do not report 0
    // volume rays". It reset and re-enabled the counters on every render.start
    // with the default whole-image region, so a caller's region, a caller's
    // disable, and anything counted before the render were silently replaced.
    // Measured 2026-09-28: every region (a 2% corner included) counted the full
    // 1680x945xspp; disabled + render read back enabled=true. The instrument
    // looked like it worked and measured something else.
    // The routing concern it papered over is solved where it lives:
    // setVolumeInstrumentation/volumeStats now cover EVERY Vulkan device.
    // Callers enable the counters themselves (render.volume_counters).

    return Result::success();
}

RenderJobInfo renderStatus() {
    RenderJobInfo info = g_render_job;
    if (g_ctx && info.state == RenderJobState::Rendering) {
        info.current_samples = g_ctx->render_settings.render_current_samples;
        info.target_samples = std::max(1, g_render_job.target_samples);
        info.progress = std::clamp(
            static_cast<float>(info.current_samples) / static_cast<float>(info.target_samples),
            0.0f, 1.0f);
    }
    return info;
}

Result cancelRender() {
    if (!g_ctx) return notBound();
    if (g_render_job.state != RenderJobState::Rendering) {
        return Result::fail("no final render job is running");
    }
    rendering_stopped_cpu = true;
    rendering_stopped_gpu = true;
    g_ctx->render_settings.is_final_render_mode = false;
    g_ctx->render_settings.is_rendering_active = false;
    g_ctx->start_render = false;
    g_render_job.state = RenderJobState::Cancelled;
    return Result::success();
}

bool renderOutputPending() {
    return g_render_job.state == RenderJobState::Rendering;
}

std::string renderOutputPath() {
    return g_render_job.output_path;
}

namespace {
// ★★★ EVERY Vulkan device, not "the active one".
//
// The process runs up to two Vulkan devices (render backend + raster viewport
// backend) and each owns its OWN instrumentation buffer. This used to pick one
// device per call through g_ctx->backend_ptr — which the main loop re-points
// EVERY FRAME by shading mode (Main.cpp, getActiveViewportBackendForShading),
// while render.start traces on the render device whatever the viewport shows.
// Measured 2026-09-28: render.volume_counters(enabled=false)
// followed by a render read back enabled=true and full-image counts, and a
// region written before a render read back as 0,0,1,1 after it — the reset and
// the read were landing on different devices, and the rays were being counted
// on a third state nobody had reset. Every region measurement was therefore a
// whole-image measurement that looked like a region one.
// Reset writes all devices; the read SUMS them (a given ray is traced on
// exactly one device, so the sum is that ray's count wherever it ran).
std::vector<Backend::VulkanBackendAdapter*> vulkanBackendsForStats() {
    std::vector<Backend::VulkanBackendAdapter*> out;
    auto add = [&out](Backend::IBackend* b) {
        auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(b);
        if (vk && std::find(out.begin(), out.end(), vk) == out.end()) out.push_back(vk);
    };
    // ★★ Name the devices, never derive them from backend_ptr. In Solid,
    // backend_ptr IS the viewport backend, so "backend_ptr + viewport" was ONE
    // device and the render device (g_backend, where render.start traces) was
    // never reset. Measured 2026-09-28 on the first all-devices build: counters
    // disabled, render.start, read back enabled=true — the render device's
    // stale state from an earlier Rendered session.
    add(::g_backend.get());
    add(::g_viewport_backend.get());
    if (g_ctx) add(g_ctx->backend_ptr);
    return out;
}

// Word-wise sum of two snapshots. The layout is pinned by the static_assert in
// VulkanVolumeInstrumentation.h (40 x 4-byte words). `enabled` (word 15) is
// OR-ed and the region (words 25..28, floats) is taken from the first device:
// both are written identically to every device by setVolumeInstrumentation.
VulkanRT::VolumePerformanceStats sumStats(const VulkanRT::VolumePerformanceStats& a,
                                          const VulkanRT::VolumePerformanceStats& b) {
    constexpr size_t kWords = sizeof(VulkanRT::VolumePerformanceStats) / 4;
    uint32_t wa[kWords], wb[kWords];
    std::memcpy(wa, &a, sizeof(wa));
    std::memcpy(wb, &b, sizeof(wb));
    for (size_t i = 0; i < kWords; ++i) {
        if (i == 15) wa[i] = (wa[i] | wb[i]) ? 1u : 0u;
        else if (i >= 25 && i <= 28) continue;
        else wa[i] += wb[i];
    }
    VulkanRT::VolumePerformanceStats out;
    std::memcpy(&out, wa, sizeof(out));
    return out;
}
} // namespace

VolumeInstrumentationInfo volumeStats() {
    VolumeInstrumentationInfo out;
    const auto backends = vulkanBackendsForStats();
    if (backends.empty()) return out;   // available stays false: no Vulkan backend
    // ★ Synchronized readback (true), the same call the panel's Refresh makes.
    // A non-synchronized read races the in-flight frame and returns a partially
    // updated set — which looks like a plausible measurement, not like an error.
    VulkanRT::VolumePerformanceStats s{};
    for (size_t i = 0; i < backends.size(); ++i) {
        const VulkanRT::VolumePerformanceStats d = backends[i]->getVolumePerformanceStats(true);
        s = (i == 0) ? d : sumStats(s, d);
        VolumeInstrumentationInfo::DeviceRow row;
        row.role = backends[i] == dynamic_cast<Backend::VulkanBackendAdapter*>(::g_backend.get())
            ? "render"
            : backends[i] == dynamic_cast<Backend::VulkanBackendAdapter*>(::g_viewport_backend.get())
                ? "viewport" : "active";
        row.enabled = d.enabled != 0u;
        row.region[0] = d.regionMinX; row.region[1] = d.regionMinY;
        row.region[2] = d.regionMaxX; row.region[3] = d.regionMaxY;
        row.paths_traced = d.pathsTraced;
        row.volume_rays = d.volumeRays;
        out.devices.push_back(row);
    }
    out.available = true;
    out.enabled = s.enabled != 0u;
    out.volume_rays = s.volumeRays;
    out.density_samples = s.densitySamples;
    out.shadow_density_samples = s.shadowDensitySamples;
    out.empty_segments_skipped = s.emptySegmentsSkipped;
    out.topology_segments_skipped = s.topologySegmentsSkipped;
    out.majorant_segments_skipped = s.majorantSegmentsSkipped;
    out.majorant_queries = s.majorantQueries;
    out.majorant_available_queries = s.majorantAvailableQueries;
    out.extinction_terminations = s.extinctionTerminations;
    out.step_budget_exhausted = s.stepBudgetExhausted;
    out.completed_intervals = s.completedIntervals;
    out.temporal_accepted = s.temporalAccepted;
    out.temporal_rejected = s.temporalRejected;
    out.solid_probe_runs = s.solidProbeRuns;
    out.solid_probe_hits = s.solidProbeHits;
    out.gas_handoffs = s.gasHandoffs;
    out.layered_handoffs = s.layeredHandoffs;
    out.arbiter_rejects = s.arbiterRejects;
    out.teleports = s.teleports;
    out.arbiter_candidates = s.arbiterCandidates;
    out.arbiter_gate_open = s.arbiterGateOpen;
    out.arbiter_no_box = s.arbiterNoBox;
    out.arbiter_empty_range = s.arbiterEmptyRange;
    out.arbiter_no_crossing = s.arbiterNoCrossing;
    out.region_min_x = s.regionMinX;
    out.region_min_y = s.regionMinY;
    out.region_max_x = s.regionMaxX;
    out.region_max_y = s.regionMaxY;
    out.paths_traced = s.pathsTraced;
    out.paths_bounce_capped = s.pathsBounceCapped;
    out.paths_pass_capped = s.pathsPassCapped;
    out.charged_specular = s.chargedSpecular;
    out.charged_diffuse = s.chargedDiffuse;
    out.charged_transmission = s.chargedTransmission;
    out.charged_other = s.chargedOther;
    out.free_passes = s.freePasses;
    out.medium_passes = s.mediumPasses;
    out.arbiter_started_inside = s.arbiterStartedInside;
    out.arbiter_inside_found = s.arbiterInsideFound;
    out.walk_paths = s.walkPaths;
    out.walk_events = s.walkEvents;
    out.walk_probe_traces = s.walkProbeTraces;
    out.walk_shadow_traces = s.walkShadowTraces;
    out.walk_shadow_skipped = s.walkShadowSkipped;
    out.walk_event_capped = s.walkEventCapped;
    out.sdf_main_samples = s.sdfMainSamples;
    out.sdf_main_queries = s.sdfMainQueries;
    out.sdf_main_skipped = s.sdfMainSkipped;
    out.sdf_arbiter_samples = s.sdfArbiterSamples;
    out.sdf_arbiter_queries = s.sdfArbiterQueries;
    out.sdf_arbiter_skipped = s.sdfArbiterSkipped;
    out.light_cache_hits = s.lightCacheHits;
    out.light_cache_misses = s.lightCacheMisses;
    out.light_cache_fills = s.lightCacheFills;
    out.light_cache_fill_samples = s.lightCacheFillSamples;
    out.camera_volume_rays = s.cameraVolumeRays;
    out.camera_density_samples = s.cameraDensitySamples;
    out.camera_shadow_density_samples = s.cameraShadowDensitySamples;
    out.secondary_volume_rays = s.secondaryVolumeRays;
    out.secondary_density_samples = s.secondaryDensitySamples;
    out.secondary_shadow_density_samples = s.secondaryShadowDensitySamples;
    out.radiance_cache_marches = s.radianceCacheMarches;
    out.radiance_cache_fallbacks = s.radianceCacheFallbacks;
    return out;
}

VolumeLightCacheInfo volumeLightCache() {
    VolumeLightCacheInfo out;
    out.max_cells = Backend::volumeLightCacheMaxCells();
    // Only the render backend traces RT; the raster viewport adapter never
    // allocates a cache, so reporting it would only add an empty row.
    auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(::g_backend.get());
    if (!vk) return out;
    const Backend::VulkanBackendAdapter::VolumeLightCacheStatus st = vk->volumeLightCacheStatus();
    out.available = true;
    out.buffer_bytes = st.buffer_bytes;
    out.used_bytes = st.used_bytes;
    out.channels = st.channels;
    out.header_publishes = st.header_publishes;
    for (const auto& s : st.slots) {
        VolumeLightCacheSlotInfo row;
        row.slot = s.slot;
        row.dims[0] = s.dims[0]; row.dims[1] = s.dims[1]; row.dims[2] = s.dims[2];
        row.bytes = s.bytes;
        row.keyed = s.keyed;
        out.slots.push_back(row);
    }
    return out;
}

Result setVolumeLightCache(int max_cells) {
    if (max_cells < 8 || max_cells > 256)
        return Result::fail("max_cells must be in [8, 256]");
    Backend::setVolumeLightCacheMaxCells(max_cells);
    // Every Vulkan adapter re-derives its header from the slots it last
    // published; the raster viewport adapter has no cache and ignores it.
    for (auto* backend : vulkanBackendsForStats()) backend->refreshVolumeLightCache();
    return Result::success();
}

VolumeMarchLodInfo volumeMarchLod() {
    const Backend::VolumeMarchLod lod = Backend::volumeMarchLod();
    VolumeMarchLodInfo out;
    out.camera_light_stride = lod.camera_light_stride;
    out.secondary_light_stride = lod.secondary_light_stride;
    out.secondary_step_scale = lod.secondary_step_scale;
    out.secondary_max_steps = lod.secondary_max_steps;
    out.secondary_radiance_cache = lod.secondary_radiance_cache;
    out.camera_max_steps = lod.camera_max_steps;
    return out;
}

Result setVolumeMarchLod(const VolumeMarchLodInfo& lod) {
    auto in = [](int v, int lo, int hi) { return v >= lo && v <= hi; };
    if (!in(lod.camera_light_stride, 1, 16))
        return Result::fail("camera_light_stride must be in [1, 16]");
    if (!in(lod.secondary_light_stride, 1, 16))
        return Result::fail("secondary_light_stride must be in [1, 16]");
    if (!in(lod.secondary_step_scale, 1, 16))
        return Result::fail("secondary_step_scale must be in [1, 16]");
    if (lod.secondary_max_steps != 0 && !in(lod.secondary_max_steps, 4, 511))
        return Result::fail("secondary_max_steps must be 0 or in [4, 511]");
    if (lod.camera_max_steps != 0 && !in(lod.camera_max_steps, 4, 511))
        return Result::fail("camera_max_steps must be 0 or in [4, 511]");
    Backend::VolumeMarchLod b;
    b.camera_light_stride = lod.camera_light_stride;
    b.secondary_light_stride = lod.secondary_light_stride;
    b.secondary_step_scale = lod.secondary_step_scale;
    b.secondary_max_steps = lod.secondary_max_steps;
    b.secondary_radiance_cache = lod.secondary_radiance_cache;
    b.camera_max_steps = lod.camera_max_steps;
    Backend::setVolumeMarchLod(b);
    for (auto* backend : vulkanBackendsForStats()) backend->refreshVolumeMarchLod();
    return Result::success();
}

Result setVolumeInstrumentation(bool enabled, const std::array<float, 4>& region) {
    const auto backends = vulkanBackendsForStats();
    if (backends.empty())
        return Result::fail("no active Vulkan backend (volume counters are Vulkan-only)");
    for (float v : region)
        if (!(v >= 0.0f && v <= 1.0f))
            return Result::fail("region values must be normalized to [0, 1]");
    if (!(region[0] < region[2] && region[1] < region[3]))
        return Result::fail("region must be [x0, y0, x1, y1] with x0 < x1 and y0 < y1");
    VulkanRT::VolumeInstrumentationRegion r;
    r.minX = region[0]; r.minY = region[1]; r.maxX = region[2]; r.maxY = region[3];
    for (auto* backend : backends) backend->resetVolumePerformanceStats(enabled, r);
    return Result::success();
}

namespace {
const char* debugViewName(int v) {
    static const char* names[] = {
        "off", "photon_grid", "light_shafts", "photon_energy", "caustic_cells",
        "photon_directions", "bounce_count", "transmission", "absorption",
        "medium_density", "normal", "albedo", "depth", "material_id",
        "sample_heatmap", "acoustic_surface", "motion_vectors", "motion_history"};
    return (v >= 0 && v < 18) ? names[v] : "unknown";
}
} // namespace

RenderBudgetInfo renderBudget() {
    RenderBudgetInfo out;
    if (!g_ctx) return out;
    const auto& rs = g_ctx->render_settings;
    out.max_bounces = rs.max_bounces;
    out.diffuse_bounces = rs.diffuse_bounces;
    out.transmission_bounces = rs.transmission_bounces;
    out.rr_start_bounce = rs.rr_start_bounce;
    out.debug_view = rs.debug_view;
    out.debug_view_name = debugViewName(rs.debug_view);
    // Mirrors the effective-budget selection in the main loop.
    out.motion_profile_active = rs.motion_profile_active;
    out.effective_max_bounces = rs.motion_profile_active ? rs.motion_max_bounces : rs.max_bounces;
    out.effective_diffuse_bounces = rs.motion_profile_active ? rs.motion_diffuse_bounces : rs.diffuse_bounces;
    out.effective_transmission_bounces =
        rs.motion_profile_active ? rs.motion_transmission_bounces : rs.transmission_bounces;
    out.effective_diffuse_bounces = std::min(out.effective_diffuse_bounces, out.effective_max_bounces);
    out.effective_transmission_bounces = std::min(out.effective_transmission_bounces, out.effective_max_bounces);
    return out;
}

Result setRenderBudget(std::optional<int> max_bounces,
                       std::optional<int> diffuse_bounces,
                       std::optional<int> transmission_bounces,
                       std::optional<int> debug_view,
                       std::optional<int> rr_start_bounce) {
    if (!g_ctx) return Result::fail("no UI context");
    // Same range as the panel's DragInt (1..64).
    auto inRange = [](const std::optional<int>& v) { return !v || (*v >= 1 && *v <= 64); };
    if (!inRange(max_bounces) || !inRange(diffuse_bounces) || !inRange(transmission_bounces))
        return Result::fail("bounce counts must be in [1, 64]");
    if (debug_view && (*debug_view < 0 || *debug_view > 17))
        return Result::fail("debug_view must be in [0, 17]");
    if (!inRange(rr_start_bounce))
        return Result::fail("rr_start_bounce must be in [1, 64]");
    auto& rs = g_ctx->render_settings;
    if (max_bounces) rs.max_bounces = *max_bounces;
    if (diffuse_bounces) rs.diffuse_bounces = *diffuse_bounces;
    if (transmission_bounces) rs.transmission_bounces = *transmission_bounces;
    if (debug_view) rs.debug_view = *debug_view;
    if (rr_start_bounce) rs.rr_start_bounce = *rr_start_bounce;
    // Sub-budgets stay as authored; the backend limits them to the total.
    rs.diffuse_bounces = std::clamp(rs.diffuse_bounces, 1, 64);
    rs.transmission_bounces = std::clamp(rs.transmission_bounces, 1, 64);
    // ★ The main loop's render-param change detection (which resets
    // accumulation) only runs inside the start_render block. Raising it only
    // for debug_view left a CONVERGED viewport showing the old bounce budget
    // after a bounce edit - measured 2026-10-26: samples stayed 128, no RT
    // dispatch for 3 s, while render.get_settings already reported the new value.
    if (max_bounces || diffuse_bounces || transmission_bounces || debug_view || rr_start_bounce)
        g_ctx->start_render = true;
    return Result::success();
}

MotionProfileInfo motionProfile() {
    MotionProfileInfo out;
    if (!g_ctx) return out;
    const auto& rs = g_ctx->render_settings;
    out.enabled = rs.motion_profile_enabled;
    out.max_bounces = rs.motion_max_bounces;
    out.diffuse_bounces = rs.motion_diffuse_bounces;
    out.transmission_bounces = rs.motion_transmission_bounces;
    out.settle_ms = rs.motion_settle_ms;
    out.active = rs.motion_profile_active;
    return out;
}

Result setMotionProfile(std::optional<bool> enabled,
                        std::optional<int> max_bounces,
                        std::optional<int> diffuse_bounces,
                        std::optional<int> transmission_bounces,
                        std::optional<int> settle_ms) {
    if (!g_ctx) return Result::fail("no UI context");
    auto inRange = [](const std::optional<int>& v) { return !v || (*v >= 1 && *v <= 64); };
    if (!inRange(max_bounces) || !inRange(diffuse_bounces) || !inRange(transmission_bounces))
        return Result::fail("bounce counts must be in [1, 64]");
    if (settle_ms && (*settle_ms < 0 || *settle_ms > 5000))
        return Result::fail("settle_ms must be in [0, 5000]");
    auto& rs = g_ctx->render_settings;
    if (enabled) rs.motion_profile_enabled = *enabled;
    if (max_bounces) rs.motion_max_bounces = *max_bounces;
    if (diffuse_bounces) rs.motion_diffuse_bounces = *diffuse_bounces;
    if (transmission_bounces) rs.motion_transmission_bounces = *transmission_bounces;
    if (settle_ms) rs.motion_settle_ms = *settle_ms;
    rs.motion_diffuse_bounces = std::clamp(rs.motion_diffuse_bounces, 1, 64);
    rs.motion_transmission_bounces = std::clamp(rs.motion_transmission_bounces, 1, 64);
    // The main loop flips motion_profile_active on the next frame (disabling
    // drops it at once) and applies the effective budget from there.
    g_ctx->start_render = true;
    return Result::success();
}

VolumeTablesInfo volumeTables() {
    VolumeTablesInfo out;
    auto describe = [&](const char* role, Backend::IBackend* backend) {
        if (!backend) return;
        VolumeTableInfo info;
        info.role = role;
        auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(backend);
        if (!vk) { out.backends.push_back(info); return; }
        info.is_vulkan = true;
        out.available = true;
        info.dense_gas_mirror_buffers =
            static_cast<uint32_t>(vk->denseGasMirrorBufferCount());
        if (auto* dev = vk->getVulkanDevice()) {
            info.instance_count = dev->m_volumeCount;
            info.buffer_allocated = dev->m_volumeBuffer.buffer != VK_NULL_HANDLE;
            info.sim_device_is_this_backends =
                (g_vulkan_sim_compute_ctx.device != nullptr) &&
                (g_vulkan_sim_compute_ctx.device == static_cast<void*>(dev->getDevice()));
        }
        out.backends.push_back(info);
    };
    // ★ MUST be g_backend, not g_ctx->backend_ptr. In an interactive shading
    // mode backend_ptr can already be the VIEWPORT backend, so this row silently
    // became a duplicate of the row below — two identical rows read as "neither
    // backend owns the simulation device", which is not a reachable state and
    // sent one diagnosis down the wrong path entirely. The instrument must name
    // the two ROLES, not whatever pointer the UI happens to be holding.
    describe("render", ::g_backend.get());
    // Reported separately even when it is the SAME object as the render backend:
    // "one row" vs "two rows" is itself the answer to "does this session have a
    // second Vulkan device?", and collapsing them would hide the case this
    // method exists to expose.
    describe("viewport", ::g_viewport_backend.get());
    return out;
}

InstancePreparationInfo instancePreparationStats() {
    InstancePreparationInfo out;
    auto describe = [&](const char* role, Backend::IBackend* backend) {
        if (!backend) return;
        InstancePreparationRow row;
        row.role = role;
        auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(backend);
        if (!vk) { out.backends.push_back(row); return; }
        row.is_vulkan = true;
        out.available = true;
        const auto s = vk->getInstancePreparationStats();
        row.gpu_path_available = s.gpuPathAvailable;
        row.gpu_path_used_last_frame = s.gpuPathUsedLastFrame;
        row.last_path = s.lastPath == 1 ? "gpu_build" : s.lastPath == 2 ? "gpu_update"
            : s.lastPath == 3 ? "gpu_raster" : "idle_or_cpu";
        row.instance_count = s.instanceCount;
        row.dirty_group_count = s.dirtyGroupCount;
        row.upload_bytes = s.uploadBytes;
        row.cpu_prepare_ms = s.cpuPrepareMs;
        row.gpu_dispatches = s.gpuDispatches;
        row.cpu_fallbacks = s.cpuFallbacks;
        row.sphere_records = vk->proceduralSphereRecordCount();
        row.sphere_pool_capacity = vk->proceduralSpherePoolCapacity();
        out.backends.push_back(row);
    };
    // Same two ROLES as volumeTables(), for the same reason.
    describe("render", ::g_backend.get());
    describe("viewport", ::g_viewport_backend.get());
    return out;
}

std::vector<SurfaceCompositionProbeRow> probeSurfaceComposition(const float world[3]) {
    std::vector<SurfaceCompositionProbeRow> out;
    auto probe = [&](const char* role, Backend::IBackend* backend) {
        auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(backend);
        if (!vk) return;
        const auto p = vk->probeSurfaceComposition(world);
        SurfaceCompositionProbeRow r;
        r.role = role;
        r.found = p.found;
        r.has_buffer = p.has_buffer;
        r.slot = p.slot;
        r.vdb_id = p.vdb_id;
        for (int a = 0; a < 3; ++a) { r.cell[a] = p.cell[a]; r.device[a] = p.values[a]; }
        r.address_offset = p.address_offset;
        r.uvw_bytes = p.uvw_bytes;
        // The host copy the producer published on the scene volume.
        if (g_ctx && p.vdb_id >= 0) {
            for (const auto& vol : g_ctx->scene.vdb_volumes) {
                if (!vol || vol->getVDBVolumeID() != p.vdb_id) continue;
                const int nx = vol->render_isosurface_uvw_dim[0];
                const int ny = vol->render_isosurface_uvw_dim[1];
                const std::size_t index = (static_cast<std::size_t>(p.cell[0]) +
                    static_cast<std::size_t>(p.cell[1]) * nx +
                    static_cast<std::size_t>(p.cell[2]) * nx * ny) * 3u;
                if (index + 2 < vol->render_isosurface_composition.size()) {
                    r.host_found = true;
                    for (int a = 0; a < 3; ++a)
                        r.host[a] = vol->render_isosurface_composition[index + a];
                }
                break;
            }
        }
        out.push_back(r);
    };
    probe("render", ::g_backend.get());
    probe("viewport", ::g_viewport_backend.get());
    return out;
}

VolumeSlotsInfo volumeSlots() {
    VolumeSlotsInfo out;
    auto sourceName = [](int source_type) -> const char* {
        switch (source_type) {
            case 0: return "nanovdb";
            case 3: return "cloud";
            case 4: return "sdf";
            case 5: return "live_gas";
            default: return "other";
        }
    };
    // Same role rule as volumeTables(): name the two ROLES, not backend_ptr.
    auto describe = [&](const char* role, Backend::IBackend* backend) {
        if (!backend) return;
        VolumeSlotTable table;
        table.role = role;
        auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(backend);
        if (vk) {
            table.is_vulkan = true;
            out.available = true;
            table.upload_serial = vk->volumeUploadSerial();
            table.preview_material_count = vk->previewBoundMaterialCount();
            if (auto* dev = vk->getVulkanDevice()) table.instance_count = dev->m_volumeCount;
            for (const auto& d : vk->describeVolumeSlots()) {
                VolumeSlotRow r;
                r.slot = d.slot;
                r.stable_key = d.stable_key;
                r.name = d.name;
                r.vdb_id = d.vdb_id;
                r.published = d.published;
                r.packet_order = d.packet_order;
                r.has_contents = d.has_contents;
                r.is_active = d.is_active;
                r.source = d.has_contents ? sourceName(d.source_type) : "";
                r.volume_type = d.volume_type;
                r.has_density = d.has_density;
                r.has_temperature = d.has_temperature;
                r.density_device_local = d.density_device_local;
                r.temperature_device_local = d.temperature_device_local;
                r.iso_material_slot = d.iso_material_slot;
                r.has_uvw = d.has_uvw;
                r.has_composition = d.has_composition;
                for (int k = 0; k < 3; ++k) r.uvw_dim[k] = d.uvw_dim[k];
                r.emission_mode = d.emission_mode;
                r.color_ramp_enabled = d.color_ramp_enabled;
                r.blackbody_intensity = d.blackbody_intensity;
                r.temperature_scale = d.temperature_scale;
                r.temperature_min = d.temperature_min;
                r.temperature_max = d.temperature_max;
                r.aabb_min = Vec3(d.aabb_min[0], d.aabb_min[1], d.aabb_min[2]);
                r.aabb_max = Vec3(d.aabb_max[0], d.aabb_max[1], d.aabb_max[2]);
                table.slots.push_back(std::move(r));
            }
        }
        out.backends.push_back(std::move(table));
    };
    describe("render", ::g_backend.get());
    describe("viewport", ::g_viewport_backend.get());

    if (!g_ctx) return out;
    for (const auto& system : g_ctx->scene.particle_systems) {
        if (!system.runtime) continue;
        const auto& descs = system.runtime->gridDomains();
        for (std::size_t d = 0; d < descs.size(); ++d) {
            DomainVolumeRow row;
            row.system = system.name;
            row.domain_index = static_cast<int>(d);
            row.domain = descs[d].name;
            const bool fluid = RayTrophiSim::simulationDomainHasLiquid(descs[d]);
            row.type = descs[d].type == RayTrophiSim::SimulationDomainType::Matter
                ? "matter"
                : (fluid ? "fluid" : "gas");
            if (fluid) {
                using Mode = RayTrophiSim::Fluid::FluidRenderMode;
                const Mode m = descs[d].fluid_render_mode;
                row.render_mode = m == Mode::Particles ? "particles"
                                : m == Mode::VolumeFog ? "fog" : "surface";
            }
            if (d < system.domain_vdb_ids.size()) row.vdb_id = system.domain_vdb_ids[d];
            if (d < system.domain_volumes.size() && system.domain_volumes[d]) {
                row.has_volume = true;
                row.volume_name = system.domain_volumes[d]->name;
            }
            if (d < system.domain_fog_vdb_ids.size()) row.fog_vdb_id = system.domain_fog_vdb_ids[d];
            if (d < system.domain_fog_volumes.size() && system.domain_fog_volumes[d]) {
                row.has_fog_volume = true;
                row.fog_volume_name = system.domain_fog_volumes[d]->name;
            }
            out.domains.push_back(std::move(row));
        }
    }
    return out;
}

void completeRenderOutput(bool ok, const std::string& error) {
    if (g_render_job.state != RenderJobState::Rendering) return;
    if (g_ctx) {
        g_render_job.current_samples = g_ctx->render_settings.render_current_samples;
        g_render_job.target_samples = std::max(1, g_render_job.target_samples);
        g_render_job.progress = ok ? 1.0f : g_ctx->render_settings.render_progress;
        g_ctx->render_settings.is_final_render_mode = false;
        g_ctx->render_settings.is_rendering_active = false;
        g_ctx->start_render = false;
    }
    g_render_job.state = ok ? RenderJobState::Completed : RenderJobState::Failed;
    g_render_job.error = ok ? std::string() : error;
}

// ---------------------------------------------------------------------------
// Sequence render (multi-frame). Hooks into the g_seq_save_active state machine
// that already exists in Main.cpp; the main loop drives frame accumulation and
// PNG writes, then sets quit when running in CLI mode.
// ---------------------------------------------------------------------------
namespace {
struct SequenceState {
    int spp = 128;
    int start_frame = 0;
};
SequenceState g_seq_state;
} // namespace

Result renderSequence(const std::string& output_dir, int spp,
                      int start_frame, int end_frame) {
    if (!g_ctx) return notBound();
    if (output_dir.empty()) return Result::fail("sequence output directory is empty");
    if (spp <= 0) return Result::fail("sequence spp must be greater than zero");
    if (start_frame < 0) return Result::fail("start_frame must be non-negative");
    if (end_frame < start_frame)
        return Result::fail("end_frame must be >= start_frame");
    if (g_seq_save_active)
        return Result::fail("a sequence render is already running");
    if (g_render_job.state == RenderJobState::Rendering)
        return Result::fail("a single-frame render job is already running");
    if (rendering_in_progress.load() && g_ctx->is_animation_mode && !g_seq_save_active)
        return Result::fail("cannot start a sequence while animation rendering is active");

    std::error_code dir_error;
    std::filesystem::create_directories(output_dir, dir_error);
    if (dir_error)
        return Result::fail("cannot create sequence output directory: " + output_dir);

    // Mirror the exact sequence the UI uses (Main.cpp ~L4469) so the backend
    // and state machine behave identically for CLI vs interactive launches.
    g_seq_state.spp = spp;
    g_seq_state.start_frame = start_frame;

    // Set the active frame before engaging the sequence machine.
    const rtapi::Result frame_result = setFrame(start_frame);
    if (!frame_result.ok) return frame_result;

    // Configure the render quality to match the requested spp before the
    // state machine starts accumulating the first frame.
    g_ctx->render_settings.final_render_samples = spp;
    g_ctx->render_settings.render_target_samples = spp;
    g_ctx->render_settings.render_current_samples = 0;
    g_ctx->render_settings.render_progress = 0.0f;
    g_ctx->render_settings.is_rendering_active = true;
    g_ctx->render_settings.is_render_paused = false;
    g_ctx->render_settings.is_final_render_mode = false;  // sequence uses interactive path

    // Switch to Rendered mode so g_seq_save_active state machine can accumulate.
    ui.viewport_settings.shading_mode = 2;

    // Arm the state machine (same variables used by the UI export button).
    g_seq_save_dir = output_dir;
    g_seq_save_frame = start_frame;
    g_seq_save_end = end_frame;
    g_seq_save_denoise = false;
    g_seq_save_active = true;

    rendering_in_progress = true;
    g_ctx->is_animation_mode = true;
    g_ctx->render_settings.animation_render_locked = true;
    rendering_stopped_gpu = false;
    rendering_stopped_cpu = false;
    g_ctx->start_render = true;

    return Result::success();
}

SequenceJobInfo sequenceStatus() {
    SequenceJobInfo info;
    info.active = g_seq_save_active;
    info.current_frame = g_seq_save_frame;
    info.start_frame = g_seq_state.start_frame;
    info.end_frame = g_seq_save_end;
    info.output_dir = g_seq_save_dir;
    if (g_seq_save_active && info.end_frame >= info.start_frame) {
        const int total_frames = info.end_frame - info.start_frame + 1;
        const int done_frames = info.current_frame - info.start_frame;
        info.total_progress = std::clamp(
            static_cast<float>(done_frames) / static_cast<float>(total_frames),
            0.0f, 1.0f);
        if (g_ctx) {
            info.frame_progress = std::clamp(
                g_ctx->render_settings.render_progress, 0.0f, 1.0f);
        }
    } else if (!g_seq_save_active && g_seq_save_frame > g_seq_save_end) {
        // Completed.
        info.total_progress = 1.0f;
        info.frame_progress = 1.0f;
    }
    return info;
}

Result cancelSequence() {
    if (!g_ctx) return notBound();
    if (!g_seq_save_active)
        return Result::fail("no sequence render is running");
    // Same path as the UI's "Stop Anim" button: signal the stop atomics;
    // the state machine in Main.cpp detects them next frame and cleans up.
    rendering_stopped_cpu = true;
    rendering_stopped_gpu = true;
    return Result::success();
}

std::string currentProjectPath() {
    return ProjectManager::getInstance().getCurrentFilePath();
}

Result saveProject(const std::string& filepath) {
    if (!g_ctx) return notBound();
    if (rendering_in_progress.load() || g_render_job.state == RenderJobState::Rendering)
        return Result::fail("cannot save project while rendering");
    ProjectManager& projects = ProjectManager::getInstance();
    const bool ok = filepath.empty()
        ? projects.saveProject(g_ctx->scene, g_ctx->render_settings, g_ctx->renderer)
        : projects.saveProject(filepath, g_ctx->scene, g_ctx->render_settings, g_ctx->renderer);
    if (!ok) {
        return Result::fail(filepath.empty()
            ? "project has no current path or save failed"
            : "project save failed: " + filepath);
    }
    return Result::success();
}

static void fillAutosaveStatus(const raytrophi::autosave::Status& in, AutosaveStatus& out) {
    out.enabled = in.enabled;
    out.interval_sec = in.interval_sec;
    out.path = in.path;
    out.file_exists = in.file_exists;
    out.file_bytes = in.file_bytes;
    out.seconds_since_last_write = in.seconds_since_last_write;
    out.seconds_until_next = in.seconds_until_next;
    out.last_write_ms = in.last_write_ms;
    out.last_reason = in.last_reason;
    out.last_ok = in.last_ok;
    out.last_error = in.last_error;
    out.write_count = in.write_count;
    out.skipped_unmodified = in.skipped_unmodified;
    out.scene_is_modified = in.scene_is_modified;
    out.writing = in.writing;
}

Result autosaveNow(const std::string& reason, AutosaveStatus& out) {
    out = AutosaveStatus{};
    if (!g_ctx) return notBound();
    if (rendering_in_progress.load() || g_render_job.state == RenderJobState::Rendering)
        return Result::fail("cannot autosave while rendering");
    const std::string tag = reason.empty() ? std::string("manual") : reason;
    const bool ok = raytrophi::autosave::writeNow(
        g_ctx->scene, g_ctx->render_settings, g_ctx->renderer, tag);
    fillAutosaveStatus(raytrophi::autosave::status(), out);
    if (!ok) return Result::fail(out.last_error.empty() ? "autosave failed" : out.last_error);
    return Result::success();
}

Result viewportRecoveryStatus(ViewportRecoveryStatus& out) {
    out = ViewportRecoveryStatus{};
    out.viewport_alive = (g_viewport_backend != nullptr);
    out.rebuild_pending = g_viewport_rebuild_pending_after_loss.load(std::memory_order_acquire);
    out.device_lost_count = g_viewport_device_lost_count.load(std::memory_order_acquire);
    out.rebuild_attempts = g_viewport_rebuild_attempts.load(std::memory_order_acquire);
    out.consecutive_losses = g_viewport_recovery_consecutive_losses.load(std::memory_order_acquire);
    out.given_up = g_viewport_recovery_given_up.load(std::memory_order_acquire);
    out.max_streak = 3;   // kViewportRecoveryMaxStreak (Main.cpp)
    const long long notBefore = g_viewport_rebuild_not_before_ms.load(std::memory_order_acquire);
    if (notBefore != 0) {
        const long long nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        out.gate_remaining_ms = static_cast<double>(notBefore - nowMs);
        if (out.gate_remaining_ms < 0.0) out.gate_remaining_ms = 0.0;
    }
    return Result::success();
}

Result viewportRetryDeviceRecovery() {
    VulkanRecoveryPolicy::resetAttempts();
    g_viewport_recovery_given_up.store(false, std::memory_order_release);
    g_viewport_recovery_consecutive_losses.store(0, std::memory_order_release);
    g_viewport_rebuild_pending_after_loss.store(true, std::memory_order_release);
    // Preserve a pending driver-reset delay; a retry must not bypass it.
    return Result::success();
}



Result autosaveStatus(AutosaveStatus& out) {
    out = AutosaveStatus{};
    fillAutosaveStatus(raytrophi::autosave::status(), out);
    return Result::success();
}

Result setAutosaveSettings(std::optional<bool> enabled, std::optional<int> interval_sec,
                           AutosaveStatus& out) {
    out = AutosaveStatus{};
    // Validate everything before writing anything: a half-applied patch
    // would persist to the preference file.
    if (interval_sec &&
        (*interval_sec < raytrophi::autosave::kMinIntervalSec ||
         *interval_sec > raytrophi::autosave::kMaxIntervalSec)) {
        fillAutosaveStatus(raytrophi::autosave::status(), out);
        return Result::fail("interval_sec must be in [" +
                            std::to_string(raytrophi::autosave::kMinIntervalSec) + ", " +
                            std::to_string(raytrophi::autosave::kMaxIntervalSec) + "]");
    }
    if (enabled) raytrophi::autosave::setEnabled(*enabled);
    if (interval_sec) raytrophi::autosave::setIntervalSec(*interval_sec);
    fillAutosaveStatus(raytrophi::autosave::status(), out);
    return Result::success();
}

// Same reset as File > New (SceneUI::performNewProject), which lives with the
// Studio UI; the Player has no editor scene to reset and refuses.
// Declared locally by its IPC/Python callers (not in RtApi.h: that header is
// included almost everywhere and a new line there rebuilds most of the tree).
Result newProject() {
    if (!g_ctx) return notBound();
#ifdef RT_PLAYER
    return Result::fail("project.new is not available in the Player");
#else
    if (rendering_in_progress.load() || g_render_job.state == RenderJobState::Rendering)
        return Result::fail("cannot start a new project while rendering");
    ui.performNewProject(*g_ctx);
    return Result::success();
#endif
}

Result openProject(const std::string& filepath) {
    if (!g_ctx) return notBound();
    if (rendering_in_progress.load() || g_render_job.state == RenderJobState::Rendering)
        return Result::fail("cannot open project while rendering");
    if (filepath.empty()) return Result::fail("project path is empty");
    std::error_code file_error;
    if (!std::filesystem::is_regular_file(
            AppRuntime::projectPathFromUtf8(filepath), file_error)) {
        return Result::fail("project file not found: " + filepath);
    }

    if (auto runtime_result = AppRuntime::tryOpenRuntimeProject(*g_ctx, filepath)) {
        return *runtime_result;
    }

    // ★★ BEFORE the load, and the pairing matters as much as the calls do.
    //
    // These maps are keyed by node NAME and hold shared_ptrs pulled out of the
    // OLD scene. Surviving a load, a new scene with a same-named node is
    // reported as already fractured and a re-fracture reads the previous
    // scene's geometry — silently, with no error anywhere. The UI's open path
    // has cleared them for a while; this one never did.
    ui.resetFractureState(g_ctx->scene);

    // ★★★ KURAL/PARITE: script yolu da panel yolu gibi Solid'e duser. Bu satir
    //   olmadan `project.open` cagiran bir ajan, panelden imkansiz olan bir
    //   durumu (agir mod bagliyken sahne sokme) uretebilirdi -- ve o durum
    //   surucuyu kaybettiriyor. Bkz. scene_ui.h'deki kural.
    //   Sonuc `viewport.shading` ile OLCULEBILIR: acilistan sonra 'solid'.
    enterSolidViewportForSceneLoad(ui, "ipc:project.open");

    const bool ok = ProjectManager::getInstance().openProject(
        filepath, g_ctx->scene, g_ctx->render_settings, g_ctx->renderer, g_ctx->backend_ptr);
    if (!ok) return Result::fail("project open failed: " + filepath);

    // Commands and selections retain scene-owned pointers, so neither may cross
    // a project boundary. Backend/geometry dirty flags are scheduled by
    // ProjectManager::openProject and consumed by the normal main-loop path.
    g_ctx->selection.clearSelection();
    if (g_history) g_history->clear();
    ui.timeline.reset();
    ui.timeline.setCurrentFrame(g_ctx->scene.timeline.current_frame);
    g_ctx->render_settings.animation_current_frame = g_ctx->scene.timeline.current_frame;
    g_ctx->render_settings.animation_playback_frame = g_ctx->scene.timeline.current_frame;
    g_ctx->active_model_path = filepath;
    ui.invalidateCache();
    ui.mesh_cache_valid = false;
    // ★ AFTER the load: re-cut every fracture the project recorded. The UI's
    // open path does this from draw() once the loader thread finishes; a
    // scripted open finishes here, so it has to do it here. Without it a
    // script could save a fractured scene and reopen it whole — and the test
    // that was supposed to prove persistence would be the thing that failed to
    // exercise it.
    ui.replayFractureRecipes(*g_ctx);
    g_ctx->start_render = true;
    notifySceneLoaded();
    return Result::success();
}

int currentFrame() {
    if (!g_ctx) return 0;
    return ui.timeline.getCurrentFrame();
}

Result setFrame(int frame) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (frame < 0) return Result::fail("frame must be non-negative");
    // ★★★ Moving the playhead from a script is a USER-equivalent action, so it
    // takes the timeline back from any scripted stepping in progress. Without
    // this the loop kept honouring a stale claim and the requested frame did
    // not reach the solvers at all: setFrame wrote four frame variables and
    // set start_render, but never touched syncRigidToFrame/restoreSimFrame.
    // The number moved and the scene did not - reported from the panel side as
    // "the viewport does not follow the timeline when IPC drives it".
    g_ctx->scene.releaseScriptPhysicsClaim(SceneData::SimDriver::User);
    // The timeline widget clamps the playhead to [start, end] on every draw, so
    // a frame past the end used to "succeed" and silently land on the end
    // (250 = 10.4 s of cloud time at 24 fps). Refuse instead of changing the
    // authored range as a side effect; widen it with setTimelineRange.
    if (frame < g_ctx->render_settings.animation_start_frame ||
        frame > g_ctx->render_settings.animation_end_frame) {
        return Result::fail("frame " + std::to_string(frame) + " is outside the timeline range [" +
                            std::to_string(g_ctx->render_settings.animation_start_frame) + ", " +
                            std::to_string(g_ctx->render_settings.animation_end_frame) +
                            "]; widen it with timeline.set_range");
    }
    ui.timeline.setCurrentFrame(frame);
    g_ctx->scene.timeline.current_frame = frame;
    g_ctx->render_settings.animation_current_frame = frame;
    g_ctx->render_settings.animation_playback_frame = frame;
    g_ctx->start_render = true;
    return Result::success();
}

Result setTimelineRange(int start_frame, int end_frame) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (start_frame < 0 || end_frame <= start_frame)
        return Result::fail("timeline range needs 0 <= start < end");
    g_ctx->render_settings.animation_start_frame = start_frame;
    g_ctx->render_settings.animation_end_frame = end_frame;
    const int current = g_ctx->render_settings.animation_current_frame;
    if (current < start_frame || current > end_frame) {
        const int clamped = current < start_frame ? start_frame : end_frame;
        ui.timeline.setCurrentFrame(clamped);
        g_ctx->scene.timeline.current_frame = clamped;
        g_ctx->render_settings.animation_current_frame = clamped;
        g_ctx->render_settings.animation_playback_frame = clamped;
    }
    g_ctx->start_render = true;
    return Result::success();
}

// ---------------------------------------------------------------------------
// Keyframes (Faz 3c).
// ---------------------------------------------------------------------------
Result insertKeyframe(const std::string& object_name, const std::string& channel,
                      int frame, const Vec3& value) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (frame < 0) return Result::fail("frame must be non-negative");
    if (!objectExists(object_name)) return Result::fail("object not found: " + object_name);

    enum Channel { LOC, ROT, SCL } which;
    if (channel == "location")      which = LOC;
    else if (channel == "rotation") which = ROT;
    else if (channel == "scale")    which = SCL;
    else return Result::fail("unknown channel '" + channel + "' (expected location|rotation|scale)");

    auto& timeline = g_ctx->scene.timeline;

    Keyframe kf(frame);
    kf.has_transform = true;
    kf.transform.clearAllChannels();
    // Preserve any channels already keyed at this frame — addKeyframe replaces the
    // whole TransformKeyframe on a merge, so we must carry the existing one forward.
    auto track_it = timeline.tracks.find(object_name);
    if (track_it != timeline.tracks.end()) {
        for (auto& existing : track_it->second.keyframes) {
            if (existing.frame == frame && existing.has_transform) {
                kf.transform = existing.transform;
                break;
            }
        }
    }

    switch (which) {
        case LOC:
            kf.transform.position = value;
            kf.transform.has_pos_x = kf.transform.has_pos_y = kf.transform.has_pos_z = true;
            break;
        case ROT:
            kf.transform.rotation = value;
            kf.transform.has_rot_x = kf.transform.has_rot_y = kf.transform.has_rot_z = true;
            break;
        case SCL:
            kf.transform.scale = value;
            kf.transform.has_scl_x = kf.transform.has_scl_y = kf.transform.has_scl_z = true;
            break;
    }
    kf.transform.refreshCompoundFlags();

    timeline.insertKeyframe(object_name, kf);
    g_ctx->start_render = true;
    ProjectManager::getInstance().markModified();
    return Result::success();
}

Result removeKeyframe(const std::string& object_name, int frame) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    auto& timeline = g_ctx->scene.timeline;
    if (timeline.tracks.find(object_name) == timeline.tracks.end()) {
        return Result::fail("no animation track for object: " + object_name);
    }
    timeline.removeKeyframe(object_name, frame);
    g_ctx->start_render = true;
    ProjectManager::getInstance().markModified();
    return Result::success();
}

std::vector<int> listKeyframes(const std::string& object_name) {
    std::vector<int> frames;
    if (!g_ctx) return frames;
    auto it = g_ctx->scene.timeline.tracks.find(object_name);
    if (it == g_ctx->scene.timeline.tracks.end()) return frames;
    for (const auto& k : it->second.keyframes) frames.push_back(k.frame);
    return frames;
}

// Node graph facade (construction, pin params, serialized property reflection)
// moved to Api/RtApiNodes.cpp.

// ---------------------------------------------------------------------------
// Camera (Faz 5.1a).
// ---------------------------------------------------------------------------
namespace {

Camera* activeCamera() {
    return (g_ctx && g_ctx->scene.camera) ? g_ctx->scene.camera.get() : nullptr;
}

// Shared post-edit path: re-derive basis vectors, arm the backend camera resync,
// reset accumulation (a real visual change, not a post-process tweak) and render.
void cameraChanged(Camera& cam) {
    cam.update_camera_vectors();
    g_camera_dirty = true;
    resetAccumulation();
    if (g_ctx) g_ctx->start_render = true;
}

} // namespace

Result getCamera(CameraState& out) {
    if (!g_ctx) return notBound();
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    out.position = cam->lookfrom;
    out.target = cam->lookat;
    out.up = cam->vup;
    out.fov = cam->vfov;                 // UI treats vfov as the authoritative field
    out.focus_distance = cam->focus_dist;
    out.aperture = cam->aperture;
    out.depth_of_field = cam->depth_of_field;
    // ★★★ UYGULANAN buyukluk: kapi kapaliysa 0. `aperture`e bakip "bulaniklik
    //   var" diye olcmek, anahtari gormemek demektir.
    out.effective_lens_radius = cam->effectiveLensRadius();
    out.lens_distortion = cam->distortion;
    out.auto_lens = cam->auto_lens_characteristics && cam->camera_mode == CameraMode::Cinema;
    out.auto_exposure = cam->auto_exposure;
    out.use_physical_exposure = cam->use_physical_exposure;
    out.iso_preset_index = cam->iso_preset_index;
    out.shutter_preset_index = cam->shutter_preset_index;
    out.fstop_preset_index = cam->fstop_preset_index;
    out.ev_compensation = cam->ev_compensation;
    // ★ Cozulmus degerler: preset INDEKSI bir olcum degildir, ajanin "hangi
    //   ISO" sorusuna cevabi burasi.
    if (cam->iso_preset_index >= 0 &&
        cam->iso_preset_index < (int)CameraPresets::ISO_PRESET_COUNT)
        out.iso_value = static_cast<float>(CameraPresets::ISO_PRESETS[cam->iso_preset_index].iso_value);
    if (cam->shutter_preset_index >= 0 &&
        cam->shutter_preset_index < (int)CameraPresets::SHUTTER_SPEED_PRESET_COUNT)
        out.shutter_seconds = CameraPresets::SHUTTER_SPEED_PRESETS[cam->shutter_preset_index].speed_seconds;
    // ★★ TEK tanim: preset indeksi 0 (Custom) ise f-sayisi aciklidan
    //   TURETILIR. Eskiden burada yalnizca preset okunurdu, yani Custom bir
    //   kamerada `camera.get` her zaman sabit 2.8 raporlardi -- olcum degil,
    //   varsayilan.
    out.f_number = cam->fNumber();
    // ★★★★ UYGULANAN carpan, kameranin kendi hesabi DEGIL. 2026-09-06'ya kadar
    //   burasi `cam->exposureFactor()` dondururdu; o fonksiyon kameranin kendi
    //   `auto_exposure` / `use_physical_exposure` bayraklarini okur, oysa yeni
    //   post yapisinda pozlama modunun sahibi POST ZINCIRIDIR
    //   (`rtpost::ExposureSettings.mode`, bkz. `post.get_exposure`): mod
    //   Physical Camera degilse bu kadranlar HIC okunmaz ve carpan 1.0'dir.
    //   Eski satir, ajanin "kadrani cevirdim, carpan degisti" diye olcup
    //   goruntude hicbir sey degismedigini gormemesi demekti -- olcu aleti
    //   ayarin degil, uygulanan degerin aynasi olmali.
    out.exposure_factor = g_display_post.camera_exposure;
    return Result::success();
}

Result setCameraPosition(const Vec3& position) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    cam->lookfrom = position;
    cameraChanged(*cam);
    return Result::success();
}

Result setCameraTarget(const Vec3& target) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    cam->lookat = target;
    cameraChanged(*cam);
    return Result::success();
}

Result setCameraFov(float fov) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (fov <= 0.0f || fov >= 180.0f) return Result::fail("fov must be in (0, 180) degrees");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    cam->vfov = fov;   // keep both fields in sync, matching the UI camera panel
    cam->fov = fov;
    cameraChanged(*cam);
    return Result::success();
}

Result setCameraFocusDistance(float focus_distance) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (focus_distance <= 0.0f) return Result::fail("focus_distance must be positive");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    cam->focus_dist = focus_distance;
    cameraChanged(*cam);
    return Result::success();
}

Result setCameraDepthOfField(bool enabled) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    cam->depth_of_field = enabled;
    // ★ Aciklik hic yazilmamissa f-sayisindan turet, yoksa "actim ama hicbir
    //   sey olmadi" -- varsayilan kamerada aciklik 0'dir.
    if (enabled && cam->aperture <= 1e-5f) cam->setFNumber(cam->fNumber());
    cameraChanged(*cam);
    return Result::success();
}

Result setCameraAperture(float aperture) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (aperture < 0.0f) return Result::fail("aperture must be non-negative");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    cam->aperture = aperture;
    cameraChanged(*cam);
    return Result::success();
}

Result setCameraLensDistortion(float k) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!std::isfinite(k) || k < -0.5f || k > 0.5f)
        return Result::fail("lens_distortion must be finite and in [-0.5, 0.5]");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    // The auto calculation would overwrite the value on the next update: a
    // setter that "succeeds" and then reverts is worse than a refusal.
    if (cam->auto_lens_characteristics && cam->camera_mode == CameraMode::Cinema)
        return Result::fail("Cinema Auto Lens Characteristics owns lens_distortion; turn it off first");
    cam->distortion = k;
    cameraChanged(*cam);
    return Result::success();
}

// ── Fiziksel pozlama (MEVCUT preset modeli) ────────────────────────────────
// ★★★ Degerler KIRPILMAZ, REDDEDILIR: sessizce kirpilan bir kadran, ajanin
//   "ayarladim" deyip baska bir degeri olcmesi demektir.
// ★★ Ve `auto_exposure` acikken ISO/enstantane/diyafram OKUNMAZ. Bu setter'lar
//   yine de basarili doner cunku ayari GERCEKTEN yaziyorlar; goruntunun
//   degismemesi modelin oncelik sirasidir. Ajan bunu `camera.get`'in
//   `exposure_factor` alanindan gorur -- kadran "olu" degil, kapali.

Result setCameraAutoExposure(bool enabled) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    cam->auto_exposure = enabled;
    cameraChanged(*cam);
    return Result::success();
}

Result setCameraUsePhysicalExposure(bool enabled) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    cam->use_physical_exposure = enabled;
    cameraChanged(*cam);
    return Result::success();
}

Result setCameraIsoPreset(int index) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (index < 0 || index >= (int)CameraPresets::ISO_PRESET_COUNT)
        return Result::fail("iso_preset_index out of range [0, " +
                            std::to_string((int)CameraPresets::ISO_PRESET_COUNT - 1) + "]");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    cam->iso_preset_index = index;
    cameraChanged(*cam);
    return Result::success();
}

Result setCameraShutterPreset(int index) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (index < 0 || index >= (int)CameraPresets::SHUTTER_SPEED_PRESET_COUNT)
        return Result::fail("shutter_preset_index out of range [0, " +
                            std::to_string((int)CameraPresets::SHUTTER_SPEED_PRESET_COUNT - 1) + "]");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    cam->shutter_preset_index = index;
    cameraChanged(*cam);
    return Result::success();
}

Result setCameraFStopPreset(int index) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (index < 0 || index >= (int)CameraPresets::FSTOP_PRESET_COUNT)
        return Result::fail("fstop_preset_index out of range [0, " +
                            std::to_string((int)CameraPresets::FSTOP_PRESET_COUNT - 1) + "]");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    // ★★★★ 2026-09-06 II: kayitli borc ODENDI. Bu preset eskiden yalnizca
    //   pozlamayi ve Cinema lens kusurlarini suruyordu; panelin f-stop kadrani
    //   ise ayni anda `aperture`i yaziyordu. Yani ayni ada sahip iki yuzey iki
    //   farkli sey yapiyordu ve `camera.get`in f-sayisi ile panelin gosterdigi
    //   ayrisabiliyordu -- CLAUDE.md'nin "panel ile script ayni seyi yapmali"
    //   kurali tam olarak bunu yasaklar.
    //   ★ Bulaniklik yine de zorla ACILMAZ: `depth_of_field` ayri bir anahtar,
    //   burada yazilan aciklik anahtar kapaliyken orneklenmez.
    //   Index 0 = "Custom": preset f-sayisi yoktur, aciklik oldugu gibi kalir.
    if (index > 0) cam->setFNumber(CameraPresets::FSTOP_PRESETS[index].f_number);
    cam->fstop_preset_index = index;
    cameraChanged(*cam);
    return Result::success();
}

Result setCameraEvCompensation(float ev) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!(ev >= -10.0f && ev <= 10.0f))
        return Result::fail("ev_compensation must be in [-10, +10] stops");
    Camera* cam = activeCamera();
    if (!cam) return Result::fail("no active camera in the scene");
    cam->ev_compensation = ev;
    cameraChanged(*cam);
    return Result::success();
}

// ---------------------------------------------------------------------------
// World / environment (Faz 5.1c).
// ---------------------------------------------------------------------------
namespace {

void worldChanged() {
    markWorldDirty();
    resetAccumulation();
    if (g_ctx) g_ctx->start_render = true;
}

// Re-derive sun_direction from elevation/azimuth (same formula as World.cpp),
// avoiding CUDA make_float3/normalize by writing the components directly.
void recomputeSunDirection(NishitaSkyParams& p) {
    const float elevRad = p.sun_elevation * 3.14159265f / 180.0f;
    const float azimRad = p.sun_azimuth * 3.14159265f / 180.0f;
    float dx = std::cos(elevRad) * std::sin(azimRad);
    float dy = std::sin(elevRad);
    float dz = std::cos(elevRad) * std::cos(azimRad);
    const float len = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (len > 1e-8f) { dx /= len; dy /= len; dz /= len; }
    p.sun_direction.x = dx;
    p.sun_direction.y = dy;
    p.sun_direction.z = dz;
}

// Push the world sun onto the scene's first directional light. WHY THIS EXISTS:
// SceneUI::sync_sun_with_light defaults ON, and SceneUI::processSunSync() runs
// every UI frame reading the directional light back INTO the Nishita params
// (reverse sync). Without a matching forward push, a scripted sun_elevation/
// azimuth would be reverted on the very next frame — the round-trip smoke passes
// (same script call) but the change never sticks visually. Pushing the sun here
// makes the light agree, so reverse-sync finds no discrepancy and leaves the
// scripted value alone. It also makes the change actually visible: the
// directional light is what casts shadows / lights the scene, not the sky disc.
// Mirrors the timeline "world drives light" branch in scene_ui_world.cpp.
const char* worldModeName(WorldMode m) {
    switch (m) {
        case WORLD_MODE_COLOR:   return "solid";
        case WORLD_MODE_HDRI:    return "hdri";
        case WORLD_MODE_NISHITA: return "nishita";
        default:                 return "solid";
    }
}

bool parseWorldMode(const std::string& s, WorldMode& out) {
    if (s == "solid" || s == "color")   { out = WORLD_MODE_COLOR;   return true; }
    if (s == "hdri" || s == "env")      { out = WORLD_MODE_HDRI;    return true; }
    if (s == "nishita" || s == "sky")   { out = WORLD_MODE_NISHITA; return true; }
    return false;
}

void syncDirectionalLightToWorldSun(const NishitaSkyParams& p) {
    if (!g_ctx) return;
    for (auto& light : g_ctx->scene.lights) {
        if (light && light->type() == LightType::Directional) {
            // light->direction is the direction light TRAVELS (sun -> ground),
            // i.e. the negated direction TO the sun.
            light->direction = Vec3(-p.sun_direction.x, -p.sun_direction.y, -p.sun_direction.z);
            light->intensity = p.sun_intensity;
            g_lights_dirty = true;
            break;  // first directional light only, matching the UI sync
        }
    }
}

} // namespace

Result getWorld(WorldState& out) {
    if (!g_ctx) return notBound();
    const NishitaSkyParams p = g_ctx->renderer.world.getNishitaParams();
    out.mode = worldModeName(g_ctx->renderer.world.getMode());
    out.background_color = g_ctx->renderer.world.getColor();
    out.sun_elevation = p.sun_elevation;
    out.sun_azimuth = p.sun_azimuth;
    out.sun_intensity = p.sun_intensity;
    out.atmosphere_intensity = p.atmosphere_intensity;
    out.sun_size = p.sun_size;
    return Result::success();
}

Result setWorldMode(const std::string& mode) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    WorldMode m;
    if (!parseWorldMode(mode, m))
        return Result::fail("unknown world mode '" + mode + "' (expected solid|hdri|nishita)");
    const bool enteringNishita =
        m == WORLD_MODE_NISHITA && g_ctx->renderer.world.getMode() != WORLD_MODE_NISHITA;
    g_ctx->renderer.world.setMode(m);
    worldChanged();
    if (enteringNishita) {
        bool created = false;
        std::string name;
        if (Result r = ensureWorldSunLight(created, name); !r) return r;
    }
    return Result::success();
}

Result setWorldBackgroundColor(const Vec3& color) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    // The UI writes BOTH: world.setColor() is what the renderer/miss shader reads
    // (also the Nishita sun tint); scene.background_color is the serialized field.
    // Setting only the latter left the render source unchanged.
    g_ctx->renderer.world.setColor(color);
    g_ctx->scene.background_color = color;
    worldChanged();
    return Result::success();
}

Result setWorldSunElevation(float degrees) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    NishitaSkyParams p = g_ctx->renderer.world.getNishitaParams();
    p.sun_elevation = degrees;
    recomputeSunDirection(p);
    g_ctx->renderer.world.setNishitaParams(p);
    syncDirectionalLightToWorldSun(p);  // else processSunSync reverts it next frame
    worldChanged();
    return Result::success();
}

Result setWorldSunAzimuth(float degrees) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    NishitaSkyParams p = g_ctx->renderer.world.getNishitaParams();
    p.sun_azimuth = degrees;
    recomputeSunDirection(p);
    g_ctx->renderer.world.setNishitaParams(p);
    syncDirectionalLightToWorldSun(p);  // else processSunSync reverts it next frame
    worldChanged();
    return Result::success();
}

Result setWorldSunIntensity(float intensity) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (intensity < 0.0f) return Result::fail("sun intensity must be non-negative");
    NishitaSkyParams p = g_ctx->renderer.world.getNishitaParams();
    p.sun_intensity = intensity;
    g_ctx->renderer.world.setNishitaParams(p);
    // Also drive the directional light so the scene actually brightens/dims and
    // the UI Light-Sync path (which mirrors light->intensity into the sun) agrees.
    g_ctx->renderer.world.setSunIntensity(intensity);
    syncDirectionalLightToWorldSun(p);
    worldChanged();
    return Result::success();
}

Result setWorldAtmosphereIntensity(float intensity) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (intensity < 0.0f) return Result::fail("atmosphere intensity must be non-negative");
    NishitaSkyParams p = g_ctx->renderer.world.getNishitaParams();
    p.atmosphere_intensity = intensity;
    g_ctx->renderer.world.setNishitaParams(p);
    worldChanged();
    return Result::success();
}

Result setWorldSunSize(float degrees) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (degrees < 0.0f) return Result::fail("sun size must be non-negative");
    NishitaSkyParams p = g_ctx->renderer.world.getNishitaParams();
    p.sun_size = degrees;
    g_ctx->renderer.world.setNishitaParams(p);
    worldChanged();
    return Result::success();
}

Result getWorldAtmosphere(WorldAtmosphereInfo& out) {
    if (!g_ctx) return notBound();
    const NishitaSkyParams p = g_ctx->renderer.world.getNishitaParams();
    out.air_density = p.air_density;
    out.dust_density = p.dust_density;
    out.ozone_density = p.ozone_density;
    out.ozone_absorption_scale = p.ozone_absorption_scale;
    out.altitude = p.altitude;
    out.mie_anisotropy = p.mie_anisotropy;
    out.planet_radius = p.planet_radius;
    out.atmosphere_height = p.atmosphere_height;
    out.rayleigh_scattering = Vec3(p.rayleigh_scattering.x, p.rayleigh_scattering.y, p.rayleigh_scattering.z);
    out.mie_scattering = Vec3(p.mie_scattering.x, p.mie_scattering.y, p.mie_scattering.z);
    out.rayleigh_density = p.rayleigh_density;
    out.mie_density = p.mie_density;
    return Result::success();
}

Result updateWorldAtmosphere(const WorldAtmosphereUpdate& update) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    NishitaSkyParams p = g_ctx->renderer.world.getNishitaParams();

    // ★ Sinirlar SESSIZ DEGIL: kirpmak yerine reddediyoruz. Bir gezegen
    //   yaricapini 0 yapmak LUT integralini bozar ve belirtisi "gokyuzu tuhaf"
    //   olur -- panelin yalan soyledigi sinifin tam ornegi.
    auto reject = [](const char* what) { return Result::fail(std::string(what)); };
    if (update.air_density && *update.air_density < 0.0f) return reject("air_density must be >= 0");
    if (update.dust_density && *update.dust_density < 0.0f) return reject("dust_density must be >= 0");
    if (update.ozone_density && *update.ozone_density < 0.0f) return reject("ozone_density must be >= 0");
    if (update.ozone_absorption_scale && *update.ozone_absorption_scale < 0.0f)
        return reject("ozone_absorption_scale must be >= 0");
    if (update.mie_anisotropy && (*update.mie_anisotropy <= -1.0f || *update.mie_anisotropy >= 1.0f))
        return reject("mie_anisotropy (g) must be within (-1, 1)");
    if (update.planet_radius && *update.planet_radius < 1000.0f)
        return reject("planet_radius is in METRES and must be >= 1000");
    if (update.atmosphere_height && *update.atmosphere_height < 1000.0f)
        return reject("atmosphere_height is in METRES and must be >= 1000");
    if (update.rayleigh_density && *update.rayleigh_density < 1.0f)
        return reject("rayleigh_density is a SCALE HEIGHT in metres and must be >= 1");
    if (update.mie_density && *update.mie_density < 1.0f)
        return reject("mie_density is a SCALE HEIGHT in metres and must be >= 1");

    if (update.air_density)             p.air_density = *update.air_density;
    if (update.dust_density)            p.dust_density = *update.dust_density;
    if (update.ozone_density)           p.ozone_density = *update.ozone_density;
    if (update.ozone_absorption_scale)  p.ozone_absorption_scale = *update.ozone_absorption_scale;
    if (update.altitude)                p.altitude = *update.altitude;
    if (update.mie_anisotropy)          p.mie_anisotropy = *update.mie_anisotropy;
    if (update.planet_radius)           p.planet_radius = *update.planet_radius;
    if (update.atmosphere_height)       p.atmosphere_height = *update.atmosphere_height;
    if (update.rayleigh_scattering)
        p.rayleigh_scattering = make_float3(update.rayleigh_scattering->x,
                                            update.rayleigh_scattering->y,
                                            update.rayleigh_scattering->z);
    if (update.mie_scattering)
        p.mie_scattering = make_float3(update.mie_scattering->x,
                                       update.mie_scattering->y,
                                       update.mie_scattering->z);
    if (update.rayleigh_density)        p.rayleigh_density = *update.rayleigh_density;
    if (update.mie_density)             p.mie_density = *update.mie_density;

    // setNishitaParams'in kendi karsilastirmasi LUT'u kirletiyor; burada ayrica
    // isaretlemiyoruz ki "hangi alan LUT'a giriyor" sorusunun TEK bir cevabi olsun.
    g_ctx->renderer.world.setNishitaParams(p);
    worldChanged();
    return Result::success();
}

Result getWorldClimate(WorldClimateInfo& out) {
    if (!g_ctx) return notBound();
    const World& world = g_ctx->renderer.world;
    const atmosphere::ClimateState& c = world.getClimate();
    out.surface_temperature_k = c.surface_temperature_k;
    out.lapse_rate_k_per_m = c.lapse_rate_k_per_m;
    out.surface_relative_humidity = c.surface_relative_humidity;
    out.surface_pressure_pa = c.surface_pressure_pa;
    out.wind_direction = c.wind_direction;
    out.wind_speed_mps = c.wind_speed_mps;
    out.instability = c.instability;
    // From the packet, deliberately: a mirror that stopped syncing shows up
    // here as a disagreement with the fields above.
    const NishitaSkyParams p = world.getNishitaParams();
    out.applied_mie_humidity_scale = atmosphere::hygroscopicMieScale(p.derived_relative_humidity);
    out.applied_temperature_c = p.derived_temperature_c;
    return Result::success();
}

Result updateWorldClimate(const WorldClimateUpdate& update) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    atmosphere::ClimateState c = g_ctx->renderer.world.getClimate();
    if (update.surface_temperature_k)     c.surface_temperature_k = *update.surface_temperature_k;
    if (update.lapse_rate_k_per_m)        c.lapse_rate_k_per_m = *update.lapse_rate_k_per_m;
    if (update.surface_relative_humidity) c.surface_relative_humidity = *update.surface_relative_humidity;
    if (update.surface_pressure_pa)       c.surface_pressure_pa = *update.surface_pressure_pa;
    if (update.wind_direction)            c.wind_direction = *update.wind_direction;
    if (update.wind_speed_mps)            c.wind_speed_mps = *update.wind_speed_mps;
    if (update.instability)               c.instability = *update.instability;

    std::string error;
    if (!g_ctx->renderer.world.setClimate(c, &error)) return Result::fail(error);
    worldChanged();
    return Result::success();
}

Result sampleWorldClimate(const Vec3& scene_pos, ClimateSampleInfo& out) {
    if (!g_ctx) return notBound();
    const atmosphere::ClimateSample s = g_ctx->renderer.world.sampleClimate(scene_pos);
    out.altitude_m = s.altitude_m;
    out.temperature_k = s.temperature_k;
    out.relative_humidity = s.relative_humidity;
    out.pressure_pa = s.pressure_pa;
    out.air_density_kg_m3 = s.air_density_kg_m3;
    out.wind_mps = s.wind_mps;
    return Result::success();
}

Result getWorldAerial(WorldAerialInfo& out) {
    if (!g_ctx) return notBound();
    const World& world = g_ctx->renderer.world;
    const NishitaSkyParams p = world.getNishitaParams();
    out.aerial_perspective = world.getAdvancedParams().aerial_perspective != 0;
    out.fog_enabled = p.fog_enabled != 0;
    out.fog_density = p.fog_density;
    out.fog_height = p.fog_height;
    out.fog_falloff = p.fog_falloff;
    out.fog_distance = p.fog_distance;
    out.fog_albedo = Vec3(p.fog_albedo.x, p.fog_albedo.y, p.fog_albedo.z);
    out.fog_anisotropy = p.fog_anisotropy;
    return Result::success();
}

Result updateWorldAerial(const WorldAerialUpdate& update) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    auto reject = [](const char* what) { return Result::fail(std::string(what)); };
    if (update.fog_density && !(*update.fog_density >= 0.0f))
        return reject("fog_density is an extinction in 1/m and must be >= 0");
    if (update.fog_falloff && !(*update.fog_falloff >= 0.0f))
        return reject("fog_falloff is in 1/m and must be >= 0");
    if (update.fog_distance && !(*update.fog_distance > 0.0f))
        return reject("fog_distance is in METRES and must be > 0");
    if (update.fog_height && !std::isfinite(*update.fog_height))
        return reject("fog_height must be finite (scene Y, metres)");
    if (update.fog_anisotropy && !(*update.fog_anisotropy > -0.95f && *update.fog_anisotropy < 0.95f))
        return reject("fog_anisotropy (Henyey-Greenstein g) must be within (-0.95, 0.95)");
    if (update.fog_albedo) {
        const Vec3& a = *update.fog_albedo;
        if (!(a.x >= 0.0f && a.x <= 1.0f && a.y >= 0.0f && a.y <= 1.0f && a.z >= 0.0f && a.z <= 1.0f))
            return reject("fog_albedo is a single-scattering albedo, each channel 0..1");
    }

    World& world = g_ctx->renderer.world;
    NishitaSkyParams p = world.getNishitaParams();
    if (update.fog_enabled)    p.fog_enabled = *update.fog_enabled ? 1 : 0;
    if (update.fog_density)    p.fog_density = *update.fog_density;
    if (update.fog_height)     p.fog_height = *update.fog_height;
    if (update.fog_falloff)    p.fog_falloff = *update.fog_falloff;
    if (update.fog_distance)   p.fog_distance = *update.fog_distance;
    if (update.fog_albedo)
        p.fog_albedo = make_float3(update.fog_albedo->x, update.fog_albedo->y, update.fog_albedo->z);
    if (update.fog_anisotropy) p.fog_anisotropy = *update.fog_anisotropy;
    world.setNishitaParams(p);

    if (update.aerial_perspective) {
        AtmosphereAdvanced adv = world.getAdvancedParams();
        adv.aerial_perspective = *update.aerial_perspective ? 1 : 0;
        world.setAdvancedParams(adv);
    }
    worldChanged();
    return Result::success();
}

AtmosphereStatsInfo atmosphereStats() {
    AtmosphereStatsInfo out;
    // Same role rule as volumeSlots(): name the two ROLES, even when both
    // point at one object -- "one device or two" is part of the answer.
    auto describe = [&](const char* role, Backend::IBackend* backend) {
        if (!backend) return;
        AtmosphereStatsRow row;
        row.role = role;
        if (auto* vk = dynamic_cast<Backend::VulkanBackendAdapter*>(backend)) {
            row.is_vulkan = true;
            row.lut_ready = vk->atmosphereLutReady();
            row.froxel_available = vk->aerialFroxelAvailable();
            row.froxel_active = vk->aerialFroxelActive();
            row.froxel_dispatches = vk->aerialFroxelDispatchCount();
        }
        out.backends.push_back(std::move(row));
    };
    describe("render", ::g_backend.get());
    describe("viewport", ::g_viewport_backend.get());
    return out;
}

Result getWorldThermal(WorldThermalInfo& out) {
    if (!g_ctx) return notBound();
    // ★ worldThermal() lives on ParticleSimulationSystem, not SceneData
    // directly -- same reason every grid domain / flow source / collider
    // creator goes through ensureParticleSimulationSystem(): it is the one
    // canonical runtime the scene lazily creates, and it is where this state
    // actually lives (ParticleSimulation.h).
    const auto& t = g_ctx->scene.ensureParticleSimulationSystem().worldThermal();
    out.ambient_kelvin = t.ambient_kelvin;
    out.inherit_atmosphere = t.inherit_atmosphere;
    out.effective_ambient_kelvin = t.ambientKelvin();
    out.ambient_source = t.inherit_atmosphere ? "atmosphere" : "local";
    out.reference_kelvin = t.reference_kelvin;
    out.drying_scale = t.dryingScale();
    out.kelvin_per_unit = t.kelvin_per_unit;
    out.convection_coefficient = t.convection_coefficient;
    out.oxygen_availability = t.oxygen_availability;
    return Result::success();
}

Result setWorldThermal(const float* ambient_kelvin, const float* kelvin_per_unit,
                       const float* convection_coefficient, const float* oxygen_availability,
                       const bool* inherit_atmosphere, const float* reference_kelvin) {
    if (!g_ctx) return notBound();
    auto& t = g_ctx->scene.ensureParticleSimulationSystem().worldThermal();
    if (reference_kelvin && !(*reference_kelvin > 0.0f))
        return Result::fail("reference_kelvin must be positive");
    if (inherit_atmosphere) t.inherit_atmosphere = *inherit_atmosphere;
    // Moving the zero re-interprets every stored normalized temperature; it is
    // a calibration edit, like kelvin_per_unit, not an ambient one.
    if (reference_kelvin) t.reference_kelvin = *reference_kelvin;
    if (ambient_kelvin) {
        if (*ambient_kelvin <= 0.0f) return Result::fail("ambient_kelvin must be positive");
        t.ambient_kelvin = *ambient_kelvin;
    }
    if (kelvin_per_unit) {
        if (*kelvin_per_unit <= 0.0f) return Result::fail("kelvin_per_unit must be positive");
        t.kelvin_per_unit = *kelvin_per_unit;
    }
    if (convection_coefficient) {
        if (*convection_coefficient < 0.0f) return Result::fail("convection_coefficient must be non-negative");
        t.convection_coefficient = *convection_coefficient;
    }
    if (oxygen_availability) {
        // ★ Clamped, not rejected out of range: this is the cheap "seal the box"
        // knob (MaterialStateField.h), and a script sweeping 0..1 should not have
        // to know the exact edges to stay valid.
        t.oxygen_availability = std::clamp(*oxygen_availability, 0.0f, 1.0f);
    }
    return Result::success();
}

// ---------------------------------------------------------------------------
// Post-processing helpers (Faz 5.1d).
// CRITICAL RULE: Post-processing changes MUST NEVER call resetAccumulation.
// ---------------------------------------------------------------------------
// Post operations are implemented in RtApiPost.cpp.

// ---------------------------------------------------------------------------
// Mesh Modifiers (Faz 5.2b) — Implemented in RtApiModifiers.cpp
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Scatter & Foliage System (Faz 5.2c)
// ---------------------------------------------------------------------------

// Shared with RtApiAtmosphere.cpp (scatter.get_wind/set_wind); declared in
// RtApiInternal.h.
InstanceGroup* findScatterGroupHelper(const std::string& key) {
    InstanceManager& im = InstanceManager::getInstance();
    if (key.empty()) return nullptr;
    try {
        size_t idx = 0;
        int id = std::stoi(key, &idx);
        if (idx == key.size()) {
            if (auto g = im.getGroup(id)) return g;
        }
    } catch (...) {}
    return im.findGroupByName(key);
}

Result listScatterGroups(std::vector<rtapi::ScatterGroupInfo>& out_groups) {
    out_groups.clear();
    if (!g_ctx) return notBound();

    InstanceManager& im = InstanceManager::getInstance();
    const auto& groups = im.getGroups();
    out_groups.reserve(groups.size());

    for (const auto& g : groups) {
        if (g.transient) continue;
        rtapi::ScatterGroupInfo info;
        info.id = g.id;
        info.name = g.name;
        info.target_type = (g.target_type == InstanceGroup::TargetType::TERRAIN) ? "terrain" : "mesh";
        info.target_node_name = g.target_node_name;
        info.instance_count = g.getInstanceCount();
        info.triangle_count = g.getTriangleCount();
        info.density_mask = g.brush_settings.density_mask_attribute;
        info.exclusion_mask = g.brush_settings.exclusion_mask_attribute;
        info.exclusion_threshold = g.brush_settings.exclusion_threshold;
        info.scale_mask = g.brush_settings.scale_mask_attribute;
        info.scale_mask_influence = g.brush_settings.scale_mask_influence;
        info.splat_include_channel = g.brush_settings.splat_map_channel;
        info.splat_exclude_channel = g.brush_settings.exclusion_channel;
        info.rayfusion_as_mode = g.rayfusion_as_mode == 1u ? "include"
                               : g.rayfusion_as_mode == 2u ? "exclude"
                               : "auto";

        for (const auto& src : g.sources) {
            rtapi::ScatterSourceInfo sinfo;
            sinfo.name = src.name;
            sinfo.weight = src.weight;
            sinfo.scale_min = src.settings.scale_min;
            sinfo.scale_max = src.settings.scale_max;
            sinfo.rotation_random_y = src.settings.rotation_random_y;
            sinfo.align_to_normal = src.settings.align_to_normal;
            info.sources.push_back(sinfo);
        }
        out_groups.push_back(info);
    }
    return Result::success();
}

Result createScatterGroup(const std::string& name, const std::string& target_node_name,
                           const std::string& target_type_in, rtapi::ScatterGroupInfo& out_info) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (name.empty()) return Result::fail("scatter group name cannot be empty");

    InstanceManager& im = InstanceManager::getInstance();
    std::string type_lower = target_type_in;
    std::transform(type_lower.begin(), type_lower.end(), type_lower.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });

    int new_id = im.createGroup(name, target_node_name, {});
    InstanceGroup* group = im.getGroup(new_id);
    if (!group) return Result::fail("failed to create scatter group: " + name);

    group->target_type = (type_lower == "terrain") ? InstanceGroup::TargetType::TERRAIN : InstanceGroup::TargetType::MESH;
    group->target_node_name = target_node_name;

    out_info.id = group->id;
    out_info.name = group->name;
    out_info.target_type = (group->target_type == InstanceGroup::TargetType::TERRAIN) ? "terrain" : "mesh";
    out_info.target_node_name = group->target_node_name;
    out_info.instance_count = 0;
    out_info.triangle_count = 0;
    return Result::success();
}

Result deleteScatterGroup(const std::string& group_id_or_name) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    InstanceManager& im = InstanceManager::getInstance();
    InstanceGroup* group = findScatterGroupHelper(group_id_or_name);
    if (!group) return Result::fail("scatter group not found: " + group_id_or_name);

    int id = group->id;
    SceneUI::syncInstancesToScene(*g_ctx, *group, true);
    im.deleteGroup(id);

    scheduleSceneMutationRebuilds(*g_ctx, true);
    ui.mesh_cache_valid = false;
    return Result::success();
}

Result clearScatterGroup(const std::string& group_id_or_name) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    InstanceGroup* group = findScatterGroupHelper(group_id_or_name);
    if (!group) return Result::fail("scatter group not found: " + group_id_or_name);

    group->clearInstances();
    SceneUI::syncInstancesToScene(*g_ctx, *group, true);

    scheduleSceneMutationRebuilds(*g_ctx, true);
    ui.mesh_cache_valid = false;
    return Result::success();
}

Result addScatterSource(const std::string& group_id_or_name, const std::string& mesh_name,
                        float weight, float scale_min, float scale_max,
                        float rotation_y, bool align_to_normal) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    InstanceGroup* group = findScatterGroupHelper(group_id_or_name);
    if (!group) return Result::fail("scatter group not found: " + group_id_or_name);

    if (!objectExists(mesh_name)) return Result::fail("source mesh object not found: " + mesh_name);

    ScatterSource source;
    source.name = mesh_name;
    source.weight = std::clamp(weight, 0.0f, 100.0f);
    source.settings.scale_min = std::max(0.01f, scale_min);
    source.settings.scale_max = std::max(source.settings.scale_min, scale_max);
    source.settings.rotation_random_y = std::clamp(rotation_y, 0.0f, 360.0f);
    source.settings.align_to_normal = align_to_normal;

    std::unordered_set<TriangleMesh*> seenMeshes;
    for (auto& obj : g_ctx->scene.world.objects) {
        if (auto tmesh = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
            if (tmesh->nodeName != mesh_name || !tmesh->geometry) continue;
            if (!seenMeshes.insert(tmesh.get()).second) continue;
            source.flat_meshes.push_back(tmesh);
        } else if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
            if (tri->getNodeName() == mesh_name) source.triangles.push_back(tri);
        }
    }
    if (!source.flat_meshes.empty()) source.triangles.clear();
    source.computeCenter();
#ifndef RT_PLAYER
    Vegetation::linkSource(source);
#endif

    group->sources.push_back(std::move(source));
    return Result::success();
}

Result listFoliageAssets(std::vector<FoliageAssetInfo>& out_assets) {
    out_assets.clear();
    const auto& registry = FoliageAssets::catalog(false);
    for (const auto& asset : registry.getAssets()) {
        if (asset.asset_kind != "model") continue;
        FoliageAssetInfo info;
        info.name = asset.name;
        info.category = asset.category;
        info.relative_path = asset.relative_entry_path.generic_string();
        out_assets.push_back(std::move(info));
    }
    return Result::success();
}

Result addLibraryScatterSource(const std::string& group_id_or_name, const std::string& relative_path,
                               float height_m, float height_variation, float ground_tilt) {
    if (!std::isfinite(height_m) || height_m > 200.0f ||
        !(height_variation >= 0.0f && height_variation <= 0.95f)) {
        return Result::fail("height_m must be at most 200 and height_variation in [0,0.95]");
    }
    if (!(ground_tilt >= 0.0f && ground_tilt <= 1.0f)) {
        return Result::fail("ground_tilt must be in [0,1]");
    }
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    InstanceGroup* group = findScatterGroupHelper(group_id_or_name);
    if (!group) return Result::fail("scatter group not found: " + group_id_or_name);

    ScatterSource source;
    std::string error;
    // Empty display name => loadScatterSource names the source after the asset
    // file, as the panel does. The old fixed "API_Library_Asset" made every
    // script-added source report the same name, so scatter.list_groups could not
    // tell two sources apart — the readback existed but carried no information.
    if (!FoliageAssets::loadScatterSource(relative_path, std::string{}, 1.0f, source, &error)) {
        return Result::fail("failed to load asset from library: " + error);
    }
    
    // Attempt to autoconfigure placement like UI does, based on group name
    const std::string layerType = group->name + " " + group->brush_settings.density_mask_attribute;
    const float target = height_m < 0.0f ? FoliageAssets::defaultTargetHeight(layerType) : height_m;
    FoliageAssets::configurePlacement(source, target, height_variation, ground_tilt > 0.0f, ground_tilt);
    if (target == 0.0f) { // authored size
        source.settings.scale_min = 1.0f - height_variation;
        source.settings.scale_max = 1.0f + height_variation;
    }
    
    if (group->sources.empty() && (relative_path.starts_with("vegetation/") ||
                                   relative_path.starts_with("vegetation\\"))) {
        group->wind_settings.enabled = true;
        group->wind_settings.inherit_atmosphere = true;
    }
    group->brush_settings.use_global_settings = false;
    group->sources.push_back(std::move(source));
    group->gpu_dirty = true;
    
    return Result::success();
}

Result removeScatterSource(const std::string& group_id_or_name, int source_index) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    InstanceGroup* group = findScatterGroupHelper(group_id_or_name);
    if (!group) return Result::fail("scatter group not found: " + group_id_or_name);

    if (source_index < 0 || source_index >= static_cast<int>(group->sources.size())) {
        return Result::fail("invalid scatter source index: " + std::to_string(source_index));
    }

    group->sources.erase(group->sources.begin() + source_index);
    group->clearInstances();
    SceneUI::syncInstancesToScene(*g_ctx, *group, true);

    scheduleSceneMutationRebuilds(*g_ctx, true);
    ui.mesh_cache_valid = false;
    return Result::success();
}

Result setScatterGroupSettings(const std::string& group_id_or_name,
                               const ScatterGroupSettingsPatch& patch) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    InstanceGroup* group = findScatterGroupHelper(group_id_or_name);
    if (!group) return Result::fail("scatter group not found: " + group_id_or_name);

    // A splat channel is an index into RGBA, and -1 means "off". Clamping an
    // out-of-range channel to 3 would silently mask against the alpha channel
    // instead of reporting the typo, so refuse it.
    const auto checkChannel = [](const std::optional<int>& channel, const char* what) -> Result {
        if (channel && (*channel < -1 || *channel > 3))
            return Result::fail(std::string(what) + " must be -1 (off) or 0..3 (splat RGBA), got " +
                                std::to_string(*channel));
        return Result::success();
    };
    if (Result r = checkChannel(patch.splat_include_channel, "splat_include_channel"); !r) return r;
    if (Result r = checkChannel(patch.splat_exclude_channel, "splat_exclude_channel"); !r) return r;

    auto& bs = group->brush_settings;
    if (patch.target_count) bs.target_count = std::clamp(*patch.target_count, 0, 5000000);
    if (patch.seed) bs.seed = *patch.seed;
    if (patch.min_distance) bs.min_distance = std::max(0.0f, *patch.min_distance);
    if (patch.slope_max) bs.slope_max = std::clamp(*patch.slope_max, 0.0f, 90.0f);
    if (patch.height_min) bs.height_min = *patch.height_min;
    if (patch.height_max) bs.height_max = *patch.height_max;
    if (patch.density_mask) bs.density_mask_attribute = *patch.density_mask;
    if (patch.exclusion_mask) bs.exclusion_mask_attribute = *patch.exclusion_mask;
    if (patch.exclusion_threshold) bs.exclusion_threshold = std::clamp(*patch.exclusion_threshold, 0.0f, 1.0f);
    if (patch.scale_mask) bs.scale_mask_attribute = *patch.scale_mask;
    if (patch.scale_mask_influence) bs.scale_mask_influence = std::clamp(*patch.scale_mask_influence, 0.0f, 1.0f);
    if (patch.splat_include_channel) bs.splat_map_channel = *patch.splat_include_channel;
    if (patch.splat_exclude_channel) bs.exclusion_channel = *patch.splat_exclude_channel;
    if (patch.rayfusion_as_mode) {
        const std::string& mode = *patch.rayfusion_as_mode;
        if (mode == "auto") {
            group->rayfusion_as_mode = 0u;
        } else if (mode == "include") {
            group->rayfusion_as_mode = 1u;
        } else if (mode == "exclude") {
            group->rayfusion_as_mode = 2u;
        } else {
            return Result::fail("rayfusion_as_mode must be 'auto', 'include', or 'exclude', got: " + mode);
        }
        g_viewport_raster_rebuild_pending = true;
    }

    // The panel drives placement off these too; without this the node UI keeps
    // showing the previous values until something else marks the group dirty.
    group->gpu_dirty = true;
    return Result::success();
}

Result fillScatterGroup(const std::string& group_id_or_name, int& out_spawned) {
    out_spawned = 0;
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    InstanceGroup* group = findScatterGroupHelper(group_id_or_name);
    if (!group) return Result::fail("scatter group not found: " + group_id_or_name);

    if (group->sources.empty()) return Result::fail("scatter group has no source meshes: " + group->name);

    if (group->target_type == InstanceGroup::TargetType::MESH) {
        if (group->target_node_name.empty()) return Result::fail("scatter group has no target mesh node name");

        std::vector<std::shared_ptr<Triangle>> surfaceTris;
        for (auto& obj : g_ctx->scene.world.objects) {
            if (auto tmesh = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
                if (tmesh->nodeName != group->target_node_name || !tmesh->geometry) continue;
                for (size_t f = 0; f < tmesh->num_triangles(); ++f) {
                    surfaceTris.push_back(std::make_shared<Triangle>(tmesh, static_cast<uint32_t>(f)));
                }
            } else if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
                if (tri->getNodeName() == group->target_node_name) {
                    surfaceTris.push_back(tri);
                }
            }
        }
        if (surfaceTris.empty()) return Result::fail("target surface mesh has no triangles: " + group->target_node_name);

        group->clearInstances();
        out_spawned = group->scatterFillMesh(surfaceTris);
    } else if (group->target_type == InstanceGroup::TargetType::TERRAIN) {
        if (group->target_node_name.empty()) return Result::fail("scatter group has no target terrain node name");
        TerrainObject* terrain = TerrainManager::getInstance().getTerrainByName(group->target_node_name);
        if (!terrain) return Result::fail("target terrain not found: " + group->target_node_name);
        return fillWithHistory(*group, terrain, out_spawned);
    } else {
        return Result::fail("unsupported scatter target type");
    }
    SceneUI::syncInstancesToScene(*g_ctx, *group, false);

    g_geometry_dirty = true;
    g_scene_geometry_generation.fetch_add(1, std::memory_order_release);
    g_bvh_rebuild_pending = true;
    g_optix_rebuild_pending = true;
    g_vulkan_rebuild_pending = true;
    g_viewport_raster_rebuild_pending = true;
    ui.mesh_cache_valid = false;

    scheduleSceneMutationRebuilds(*g_ctx, true);
    return Result::success();
}

Result addScatterInstance(const std::string& group_id_or_name, Vec3 pos, Vec3 rot, Vec3 scale, int source_index) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    InstanceGroup* group = findScatterGroupHelper(group_id_or_name);
    if (!group) return Result::fail("scatter group not found: " + group_id_or_name);

    InstanceTransform transform(pos, rot, scale);
    transform.source_index = source_index;
    group->addInstance(transform);

    SceneUI::syncInstancesToScene(*g_ctx, *group, false);

    g_geometry_dirty = true;
    g_scene_geometry_generation.fetch_add(1, std::memory_order_release);
    g_bvh_rebuild_pending = true;
    g_optix_rebuild_pending = true;
    g_vulkan_rebuild_pending = true;
    g_viewport_raster_rebuild_pending = true;
    ui.mesh_cache_valid = false;

    scheduleSceneMutationRebuilds(*g_ctx, true);
    return Result::success();
}

// ---------------------------------------------------------------------------
// Physics Engine (Faz 5.3a)
// ---------------------------------------------------------------------------

static RayTrophiSim::RigidBodyObject* findRigidBodyForNode(const std::string& object_name) {
    if (!g_ctx) return nullptr;
    for (auto& rb : g_ctx->scene.rigid_bodies) {
        if (rb.source_name == object_name) return &rb;
    }
    return nullptr;
}

Result getPhysicsBody(const std::string& object_name, rtapi::PhysicsBodyInfo& out_info) {
    if (!g_ctx) return notBound();
    if (!objectExists(object_name)) return Result::fail("object not found: " + object_name);

    auto rb = findRigidBodyForNode(object_name);
    if (!rb) return Result::fail("no physics body attached to object: " + object_name);

    out_info.object_name = object_name;
    out_info.kind = (rb->kind == RayTrophiSim::BodyKind::Cloth) ? "cloth" :
                    (rb->kind == RayTrophiSim::BodyKind::SoftBody) ? "soft" : "rigid";
    out_info.render_writeback =
        (rb->render_writeback == RayTrophiSim::RigidRenderWriteback::Transform) ? "transform"
                                                                                : "bake";
    out_info.motion_type = (rb->motion_type == RayTrophiSim::RigidBodyMotionType::Static) ? "static" :
                           (rb->motion_type == RayTrophiSim::RigidBodyMotionType::Kinematic) ? "kinematic" : "dynamic";
    out_info.shape = (rb->shape == RayTrophiSim::RigidBodyShape::Sphere) ? "sphere" :
                     (rb->shape == RayTrophiSim::RigidBodyShape::Capsule) ? "capsule" :
                     (rb->shape == RayTrophiSim::RigidBodyShape::Mesh) ? "mesh" : "box";
    out_info.enabled = rb->enabled;
    out_info.mass = rb->mass;
    out_info.friction = rb->friction;
    out_info.restitution = rb->restitution;
    out_info.linear_damping = rb->linear_damping;
    out_info.angular_damping = rb->angular_damping;
    out_info.gravity_scale = rb->gravity_scale;
    out_info.soft_stiffness = rb->getSoftStiffness();
    out_info.soft_pressure = rb->getSoftPressure();
    out_info.soft_damping = rb->getSoftDamping();

    out_info.collider_fit = rb->collider_fit_manual ? "manual" : "auto";
    out_info.collider_center = rb->collider_center;
    out_info.collider_half_extents = rb->collider_half_extents;
    out_info.resolved_valid = false;
    if (rb->kind == RayTrophiSim::BodyKind::Rigid) {
        Matrix4x4 pose = Matrix4x4::identity();
        Vec3 half(0.0f, 0.0f, 0.0f);
        RayTrophiSim::RigidBodyShape resolved_shape = rb->shape;
        if (g_ctx->scene.resolveRigidBodyShapeForSimulation(*rb, pose, half, resolved_shape)) {
            out_info.resolved_valid = true;
            out_info.resolved_center = Vec3(pose.m[0][3], pose.m[1][3], pose.m[2][3]);
            out_info.resolved_half_extents = half;
            // World AABB of the oriented box: sum of |R_ij| * half_j per axis.
            const float hx = half.x, hy = half.y, hz = half.z;
            Vec3 ext;
            ext.x = std::fabs(pose.m[0][0]) * hx + std::fabs(pose.m[0][1]) * hy + std::fabs(pose.m[0][2]) * hz;
            ext.y = std::fabs(pose.m[1][0]) * hx + std::fabs(pose.m[1][1]) * hy + std::fabs(pose.m[1][2]) * hz;
            ext.z = std::fabs(pose.m[2][0]) * hx + std::fabs(pose.m[2][1]) * hy + std::fabs(pose.m[2][2]) * hz;
            out_info.resolved_aabb_min = out_info.resolved_center - ext;
            out_info.resolved_aabb_max = out_info.resolved_center + ext;
        }
    }
    return Result::success();
}

Result setPhysicsColliderFit(const std::string& object_name, const std::string* fit,
                             const Vec3* center, const Vec3* half_extents,
                             PhysicsBodyInfo& out_info) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!objectExists(object_name)) return Result::fail("object not found: " + object_name);

    auto rb = findRigidBodyForNode(object_name);
    if (!rb) return Result::fail("no physics body attached to object: " + object_name);

    auto finite3 = [](const Vec3& v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    bool manual = rb->collider_fit_manual;
    if (fit) {
        std::string f = *fit;
        std::transform(f.begin(), f.end(), f.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
        if (f == "auto") manual = false;
        else if (f == "manual") manual = true;
        else return Result::fail("collider_fit must be \"auto\" or \"manual\", got: " + *fit);
    }
    if (center && !finite3(*center)) return Result::fail("collider_center must be finite numbers");
    if (half_extents) {
        if (!finite3(*half_extents)) return Result::fail("collider_half_extents must be finite numbers");
        if (!(half_extents->x > 0.0f && half_extents->y > 0.0f && half_extents->z > 0.0f))
            return Result::fail("collider_half_extents must all be > 0");
    }
    if (manual && !half_extents && !rb->collider_fit_manual) {
        return Result::fail("switching to manual fit requires collider_half_extents (object space, > 0)");
    }
    if (center) rb->collider_center = *center;
    if (half_extents) rb->collider_half_extents = *half_extents;
    rb->collider_fit_manual = manual;

    g_ctx->scene.captureRigidBodyRestPose(*rb);
    if (g_ctx->scene.rigid_body_system) {
        g_ctx->scene.rigid_body_system->resetRuntime(true);
    }
    return getPhysicsBody(object_name, out_info);
}

Result addPhysicsBody(const std::string& object_name, const std::string& kind_in,
                      const std::string& motion_type_in, const std::string& shape_in,
                      float mass, rtapi::PhysicsBodyInfo& out_info,
                      const std::string& render_writeback_in) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!objectExists(object_name)) return Result::fail("object not found: " + object_name);

    std::string kind_str = kind_in;
    std::transform(kind_str.begin(), kind_str.end(), kind_str.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });

    std::string motion_str = motion_type_in;
    std::transform(motion_str.begin(), motion_str.end(), motion_str.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });

    std::string shape_str = shape_in;
    std::transform(shape_str.begin(), shape_str.end(), shape_str.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });

    RayTrophiSim::BodyKind bkind = RayTrophiSim::BodyKind::Rigid;
    if (kind_str == "soft" || kind_str == "softbody" || kind_str == "soft_body") {
        bkind = RayTrophiSim::BodyKind::SoftBody;
    } else if (kind_str == "cloth") {
        bkind = RayTrophiSim::BodyKind::Cloth;
    }

    bool is_dynamic = (motion_str != "static");
    RayTrophiSim::RigidBodyObject* rb = nullptr;

    if (bkind == RayTrophiSim::BodyKind::Rigid) {
        rb = g_ctx->scene.addRigidBodyForObject(object_name, is_dynamic);
    } else {
        rb = g_ctx->scene.addSoftBodyForObject(object_name, bkind);
    }

    if (!rb) return Result::fail("failed to add physics body for object: " + object_name);

    if (motion_str == "static") rb->motion_type = RayTrophiSim::RigidBodyMotionType::Static;
    else if (motion_str == "kinematic") rb->motion_type = RayTrophiSim::RigidBodyMotionType::Kinematic;
    else rb->motion_type = RayTrophiSim::RigidBodyMotionType::Dynamic;

    if (shape_str == "sphere") rb->shape = RayTrophiSim::RigidBodyShape::Sphere;
    else if (shape_str == "capsule") rb->shape = RayTrophiSim::RigidBodyShape::Capsule;
    else if (shape_str == "mesh") rb->shape = RayTrophiSim::RigidBodyShape::Mesh;
    else rb->shape = RayTrophiSim::RigidBodyShape::Box;

    std::string wb_str = render_writeback_in;
    std::transform(wb_str.begin(), wb_str.end(), wb_str.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
    if (wb_str == "transform") rb->render_writeback = RayTrophiSim::RigidRenderWriteback::Transform;
    else rb->render_writeback = RayTrophiSim::RigidRenderWriteback::Bake;

    if (mass > 0.0f) rb->mass = mass;

    g_ctx->scene.captureRigidBodyRestPose(*rb);
    if (g_ctx->scene.rigid_body_system) {
        g_ctx->scene.rigid_body_system->resetRuntime(true);
    }

    return getPhysicsBody(object_name, out_info);
}

Result removePhysicsBody(const std::string& object_name) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!objectExists(object_name)) return Result::fail("object not found: " + object_name);

    if (!g_ctx->scene.removeRigidBodyForObject(object_name)) {
        return Result::fail("no physics body attached to object: " + object_name);
    }
    return Result::success();
}

Result updatePhysicsBody(const std::string& object_name,
                        const std::string* kind, const std::string* motion_type,
                        const std::string* shape, const bool* enabled,
                        const float* mass, const float* friction, const float* restitution,
                        const float* linear_damping, const float* angular_damping,
                        const float* gravity_scale, const float* soft_stiffness,
                        const float* soft_pressure, const float* soft_damping,
                        const std::string* render_writeback) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (!objectExists(object_name)) return Result::fail("object not found: " + object_name);

    auto rb = findRigidBodyForNode(object_name);
    if (!rb) return Result::fail("no physics body attached to object: " + object_name);

    if (kind) {
        std::string k = *kind;
        std::transform(k.begin(), k.end(), k.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
        if (k == "soft" || k == "softbody" || k == "soft_body") rb->kind = RayTrophiSim::BodyKind::SoftBody;
        else if (k == "cloth") rb->kind = RayTrophiSim::BodyKind::Cloth;
        else rb->kind = RayTrophiSim::BodyKind::Rigid;
    }
    if (motion_type) {
        std::string m = *motion_type;
        std::transform(m.begin(), m.end(), m.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
        if (m == "static") { rb->motion_type = RayTrophiSim::RigidBodyMotionType::Static; rb->dynamic = false; }
        else if (m == "kinematic") { rb->motion_type = RayTrophiSim::RigidBodyMotionType::Kinematic; rb->dynamic = true; }
        else { rb->motion_type = RayTrophiSim::RigidBodyMotionType::Dynamic; rb->dynamic = true; }
    }
    if (shape) {
        std::string s = *shape;
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
        if (s == "sphere") rb->shape = RayTrophiSim::RigidBodyShape::Sphere;
        else if (s == "capsule") rb->shape = RayTrophiSim::RigidBodyShape::Capsule;
        else if (s == "mesh") rb->shape = RayTrophiSim::RigidBodyShape::Mesh;
        else rb->shape = RayTrophiSim::RigidBodyShape::Box;
    }
    if (enabled) rb->enabled = *enabled;
    if (mass) rb->mass = std::max(0.001f, *mass);
    if (friction) rb->friction = std::clamp(*friction, 0.0f, 10.0f);
    if (restitution) rb->restitution = std::clamp(*restitution, 0.0f, 1.0f);
    if (linear_damping) rb->linear_damping = std::clamp(*linear_damping, 0.0f, 10.0f);
    if (angular_damping) rb->angular_damping = std::clamp(*angular_damping, 0.0f, 10.0f);
    if (gravity_scale) rb->gravity_scale = *gravity_scale;
    if (soft_stiffness) rb->setSoftStiffness(std::clamp(*soft_stiffness, 0.0f, 1.0f));
    if (soft_pressure) rb->setSoftPressure(std::max(0.0f, *soft_pressure));
    if (soft_damping) rb->setSoftDamping(std::clamp(*soft_damping, 0.0f, 1.0f));
    if (render_writeback) {
        std::string wb = *render_writeback;
        std::transform(wb.begin(), wb.end(), wb.begin(), [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
        rb->render_writeback = (wb == "transform")
            ? RayTrophiSim::RigidRenderWriteback::Transform
            : RayTrophiSim::RigidRenderWriteback::Bake;
    }

    g_ctx->scene.captureRigidBodyRestPose(*rb);
    if (g_ctx->scene.rigid_body_system) {
        g_ctx->scene.rigid_body_system->resetRuntime(true);
    }
    return Result::success();
}

Result resetPhysicsSimulation() {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");

    g_ctx->scene.ensureRigidBodySystem();
    if (g_ctx->scene.rigid_body_system) {
        g_ctx->scene.rigid_body_system->resetRuntime(true);
    }
    return Result::success();
}

Result stepPhysicsSimulation(float dt) {
    if (!g_ctx) return notBound();
    if (renderJobActive()) return Result::fail("scene is locked by the final render job");
    if (dt <= 0.0f) dt = 0.0166667f;

    g_ctx->scene.ensureRigidBodySystem();
    if (g_ctx->scene.rigid_body_system) {
        RayTrophiSim::SimulationContext simCtx = g_ctx->scene.simulation_world.makeContext(dt, 0, 1);
        simCtx.dt = dt;
        g_ctx->scene.rigid_body_system->step(simCtx);
        g_ctx->scene.processFractureImpacts();
        // ★ The PRODUCER belongs here too, and forgetting it is the same mistake
        // the consumer used to have — just mirrored.
        //
        // The consumer was once wired only to this scripted step and not to the
        // app's loops, so blast events piled up unconsumed during playback. That
        // was fixed by pumping it in all four app loops... and the producer was
        // then added to those same four loops and NOT here. Result: fire broke
        // structures interactively while the scripted gate reported `queued: 0`
        // and looked like a dead feature.
        //
        // A step is a step. Anything the app's loop does after stepping, this
        // has to do as well, or "works in the app" and "works in the test" keep
        // taking turns being false.
        g_ctx->scene.emitCombustionStructuralImpulses(dt);
        g_ctx->scene.processStructuralImpulseEvents();

        // ★★★★ Claim the step, and MOVE THE PLAYHEAD with it.
        //
        // Before this, a scripted step advanced the solver while the playhead
        // stood still. Two clocks disagreed - the script at t = 0.24 s, the
        // loop at frame 0 - and the loop corrected the world to match itself:
        // the next tick reset the rigid runtime to the rest pose and erased
        // every step, while physics.step kept returning success. Measured over
        // IPC 2026-08-19: 0.29 m of real motion (exactly gravity), 100% of it
        // put back one call later.
        //
        // Two clocks that disagree do not need an arbiter, they need to be one
        // clock. The user reported the visible half independently: driving
        // physics from a script did not move the playhead.
        //
        // The timeline still belongs to the USER. Scrubbing, play or stop drop
        // this claim immediately (updateSimulationTimeline), and the script
        // learns about it because sim_epoch_ changed under it - see
        // getSimControlState. A reverted step and a step that did nothing used
        // to be indistinguishable; that is the part that made this expensive.
        //
        // 24 fps matches the value scene_ui.cpp passes to
        // updateSimulationTimeline. It is hardcoded there too; if that ever
        // becomes a scene setting, both sites have to read it.
        publishManualSimulationStep(*g_ctx, dt);
    }
    return Result::success();
}

// Who last moved the solvers, and a counter that changes whenever ANYTHING
// does. A caller reads this around its own measurement: if the epoch moved,
// the measurement is void - and, crucially, the caller KNOWS that instead of
// reading a reverted pose as a physics result.
Result getSimControlState(SimControlStateInfo& out) {
    if (!g_ctx) return notBound();
    out.epoch = g_ctx->scene.simEpoch();
    out.driver = g_ctx->scene.simDriverName();
    out.script_driving = g_ctx->scene.scriptDrivingPhysics();
    out.script_sim_seconds = g_ctx->scene.scriptSimSeconds();
    out.frame = ui.timeline.getCurrentFrame();
    out.playing = ui.timeline.isPlaying();
    out.dropped_seeds = g_ctx->scene.lastResetDroppedFluidSeeds();
    const auto& rewind = g_ctx->scene.lastSimRewind();
    out.last_rewind_valid = rewind.valid;
    out.last_rewind_frame = rewind.frame;
    out.last_rewind_part = rewind.first_changed_part;
    out.last_rewind_absorbed = rewind.absorbed;
    out.last_rewind_fluid_affected = rewind.fluid_affected;
    out.rewind_history.clear();
    for (const auto& r : g_ctx->scene.simRewindHistory()) {
        out.rewind_history.push_back({r.frame, r.first_changed_part, r.absorbed, r.fluid_affected});
    }
    return Result::success();
}

Result setPhysicsGravity(Vec3 gravity) {
    if (!g_ctx) return notBound();
    g_ctx->scene.ensureRigidBodySystem();
    if (g_ctx->scene.rigid_body_system) {
        g_ctx->scene.rigid_body_system->setGravity(gravity);
    }
    return Result::success();
}

Result getPhysicsGravity(Vec3& out_gravity) {
    out_gravity = Vec3(0.0f, -9.81f, 0.0f);
    if (!g_ctx) return notBound();
    g_ctx->scene.ensureRigidBodySystem();
    return Result::success();
}

// ---------------------------------------------------------------------------
// Fluid Simulation Engine (Faz 5.3b) — Implemented in RtApiFluid.cpp
// ---------------------------------------------------------------------------

Result runScriptFile(const std::string& filepath) {
    if (!g_ctx) return notBound();
    if (!rtpython::isInitialized()) return Result::fail("Python runtime is not initialized");
    const rtpython::ExecutionResult result = rtpython::executeFile(filepath);
    return result.ok ? Result::success() : Result::fail(result.error);
}

} // namespace rtapi
