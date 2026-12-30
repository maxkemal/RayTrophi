#ifndef RT_PLAYER
#ifndef RT_PLAYER
#include "Import/StudioUsdExport.h"
#endif
#include "Import/StudioUsd.h"
#endif
#include "RtPlayerIpcPolicy.h"
#include "TerrainLodApi.h"
#include "Core/RuntimeProjectHost.h"
#include "ProjectManager.h"
#include "Api/RtApiVdbVolume.h"
#include "Fluid/MixedGpuStageDiagnostics.h"
#include "RtIpcLiquidEmission.h"
#include "RtIpcDomainWalls.h"
#include "RtIpcMatterSeedSources.h"
#include "RtUvBindings.h"
#include "Fluid/SourceSplatGeometryJson.h"
#include "RtLensWeatherBindings.h"
#include "RtObjectSubstanceBindings.h"
#include "RtPostBindings.h"
#include "RtVolumeMaterialBindings.h"
#include "RtWeatherEffectsBindings.h"
#include "RtPhaseGrid.h"
#include "RtMatterLanes.h"
#include "RtSimulationTransport.h"
#include "RtSimRuntime.h"
#include "RtSimOutcome.h"
#include "RtSimProbe.h"
#include "RtMatterModels.h"
#include "RtFluidLabelBindings.h"
#include "RtViewportCutoutBindings.h"
#include "RtRasterDiagnosticsBindings.h"
#include "RtScreenGiBindings.h"
#include "RtIpcRealtimeDenoiser.h"
#include "RtIpcRestirGi.h"
#include "Api/RtApiIndirectSource.h"
#include "Api/RtApiHairLighting.h"
#include "Api/RtApiHairMaterial.h"
#include "RtIpcUpscale.h"
#include "RtReflectionBindings.h"
#include "RtRigBindings.h"
#include "RtClipBindingBindings.h"
/*
 * =========================================================================
 * Project:       RayTrophi Studio
 * File:          Api/RtIpc.cpp
 * Date:          July 2026
 * License:       MIT
 * =========================================================================
 *
 * IPC/JSON gate (Faz 4c). Windows Named Pipe server that exposes the rtapi
 * facade to any external process via a JSON-RPC-like protocol. The pipe name
 * is fixed: \\.\pipe\RayTrophiStudio. One client at a time.
 *
 * Architecture:
 *   Worker thread → ReadFile (message mode pipe) → parse JSON
 *     → rtapi::enqueue(lambda that sets a promise) → future.get()
 *     → WriteFile JSON response
 *
 * The worker NEVER touches scene data directly; all mutations run on the main
 * thread via rtapi::enqueue(), which is drained once per frame by Main.cpp.
 */
#include "Api/RtIpc.h"
#include "Api/RtApiAnimation.h"
#include "Api/RtApiWorld.h"
#include "Api/RtApiSimGraph.h"
#include "Api/RtApiProject.h"
#include "Api/RtApiCamera.h"
#include "Api/RtApiRender.h"
#include "Api/RtApiFluid.h"
#include "Api/RtApiEditor.h"
#include "Api/RtApiParticle.h"
#include "Api/RtApiScatter.h"
#include "Api/RtApiPhysics.h"
#include "Api/RtApiScene.h"
#include "Api/RtApiPerf.h"
#include "Api/RtApiMeshTools.h"
#include "Api/RtApiMaterial.h"
#include "Api/RtApiViewport.h"
#include "Api/RtApiNodes.h"
#include "Api/RtApiTerrain.h"
#include "Api/RtApiCore.h"
#include "Api/RtApiMotion.h"
#include "Api/RtApiDenoiser.h"
#include "Core/SceneObjectRename.h"
#include "Core/SceneOutlinerState.h"
#include "Fluid/FluidFoam.h"
#include "Api/RtPython.h"   // addons.* dispatch (rtpython::listAddons/enableAddon/...)
#include "RtAudioBindings.h"
#include "RtIpcSecurity.h"
#include "RtIpcSession.h"
#include "RtIpcAudit.h"
#include "RtIpcTransport.h"
#include "RtIpcFracture.h"
#include "RtIpcPhysicsRuntime.h"
#include "RtIpcPaintWet.h"
#include "RtIpcBodyPose.h"
#include "RtIpcPhysicalAnimation.h"
#include "RtIpcBoneAttachment.h"
#include "RtIpcStreaming.h"
#include "RtIpcVegetation.h"
#include "RtIpcModelGen.h"
#include "RtIpcMeshBoolean.h"
#include "RtIpcWear.h"
#include "RtIpcWorldEntities.h"
#include "RtIpcWorldTime.h"
#include "RtIpcWorldNight.h"
#include "RtIpcVolumetricLight.h"
#include "RtIpcHairCards.h"
#include "RtIpcFauna.h"
#ifndef RT_PLAYER
#include "RtIpcAssetLibrary.h"
#endif
#include "RtIpcInventory.h"
#include "RtIpcAnimals.h"
#include "RtIpcEcosystem.h"
#include "RtIpcPropertyKeys.h"
#include "RtIpcWater.h"
#include "RtIpcGame.h"
#include "Api/RtApiBatchV2.h"
#include "Api/RtApiRayVisibility.h"
#include "RtIpcGrainGenerator.h"
#include "RtIpcSourceSplatGeometry.h"
#include "RtRayGpuTimingBindings.h"
#include "RtIpcParticle.h"
#include "RtIpcKinematicCollider.h"
#include "RtIpcSecurity.h"
#include "RtIpcTemplates.h"
#include "RtIpcRayFusion.h"
#include "RtIpcAgentDiscovery.h"
#include "RtIpcMeshTools.h"
#include "RtIpcMeshShapes.h"
#include "RtIpcMeshEdit.h"
#include "RtIpcMech.h"
bool dispatchGroundTracksIpc(const std::string& method, const nlohmann::json& params, const std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>& enqueue, nlohmann::json& out);
bool dispatchControlIpc(const std::string& method, const nlohmann::json& params, const std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>& enqueue, nlohmann::json& out);
#include "RtIpcParamValidation.h"
#include "scene_ui.h"

#include <cstdio>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <future>
#include <map>
#include <string>
#include <vector>

#include "json.hpp"
#include "Viewport/BodyCapsuleShadows.h"
#include "Viewport/ShadowDirtyReasons.h"

using json = nlohmann::json;

namespace rtapi { Result newProject(); }  // RtApi.cpp; kept out of RtApi.h (rebuild cost)

namespace {

constexpr std::size_t kMaxMessageBytes = rtipc_transport::kMaxMessageBytes;
constexpr int kDispatchTimeoutSec = 30;

std::atomic<bool> g_running{false};
std::atomic<bool> g_stop_requested{false};
thread_local UIContext* g_inline_dispatch_context = nullptr;

enum class DispatchState : unsigned char { Pending, Executing, Completed, Cancelled };

struct DispatchTicket {
    std::atomic<DispatchState> state{DispatchState::Pending};
    std::promise<json> promise;
};

// ---------------------------------------------------------------------------
// Helpers: enqueue an rtapi call on the main thread and wait for the result.
// ---------------------------------------------------------------------------

// Wait for an enqueued call's result. Polls in short slices instead of one long
// blocking wait so that stop() (which sets g_stop_requested and stops draining the
// main-thread queue) makes this return promptly instead of hanging for the full
// dispatch timeout. The enqueued lambda holds its own shared_ptr to the promise,
// so bailing out early here is safe — it just sets a value nobody reads.
json waitForFuture(std::future<json>& future, const std::shared_ptr<DispatchTicket>& ticket) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(kDispatchTimeoutSec);
    for (;;) {
        if (future.wait_for(std::chrono::milliseconds(50)) == std::future_status::ready) {
            return future.get();
        }
        if (g_stop_requested.load(std::memory_order_acquire)) {
            DispatchState expected = DispatchState::Pending;
            ticket->state.compare_exchange_strong(expected, DispatchState::Cancelled,
                                                   std::memory_order_acq_rel);
            return json{{"__error", "server stopping"}};
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            DispatchState expected = DispatchState::Pending;
            if (ticket->state.compare_exchange_strong(expected, DispatchState::Cancelled,
                                                       std::memory_order_acq_rel)) {
                return json{{"__error", "main thread dispatch timeout; request cancelled before execution"}};
            }
            // Once execution has begun, returning a timeout would make mutation
            // outcome ambiguous and invite unsafe retries. Wait for the real result.
        }
    }
}

// Enqueue a void-returning rtapi mutation, returning Result as JSON.
json enqueueResult(std::function<rtapi::Result(UIContext&)> fn) {
    if (g_inline_dispatch_context) {
        try {
            rtapi::Result result = fn(*g_inline_dispatch_context);
            return result.ok ? json(true) : json{{"__error", result.error}};
        } catch (const std::exception& e) {
            return json{{"__error", e.what()}};
        }
    }
    auto ticket = std::make_shared<DispatchTicket>();
    auto future = ticket->promise.get_future();

    rtapi::enqueue([fn = std::move(fn), ticket](UIContext& ctx) {
        DispatchState expected = DispatchState::Pending;
        if (!ticket->state.compare_exchange_strong(expected, DispatchState::Executing,
                                                    std::memory_order_acq_rel)) {
            if (expected == DispatchState::Cancelled)
                ticket->promise.set_value(json{{"__error", "request cancelled before execution"}});
            return;
        }
        try {
            rtapi::Result r = fn(ctx);
            if (r.ok)
                ticket->promise.set_value(json(true));
            else
                ticket->promise.set_value(json{{"__error", r.error}});
        } catch (const std::exception& e) {
            ticket->promise.set_value(json{{"__error", e.what()}});
        }
        ticket->state.store(DispatchState::Completed, std::memory_order_release);
    });

    return waitForFuture(future, ticket);
}

// Enqueue a query that returns a json value directly.
json enqueueQuery(std::function<json(UIContext&)> fn) {
    if (g_inline_dispatch_context) {
        try { return fn(*g_inline_dispatch_context); }
        catch (const std::exception& e) { return json{{"__error", e.what()}}; }
    }
    auto ticket = std::make_shared<DispatchTicket>();
    auto future = ticket->promise.get_future();

    rtapi::enqueue([fn = std::move(fn), ticket](UIContext& ctx) {
        DispatchState expected = DispatchState::Pending;
        if (!ticket->state.compare_exchange_strong(expected, DispatchState::Executing,
                                                    std::memory_order_acq_rel)) {
            if (expected == DispatchState::Cancelled)
                ticket->promise.set_value(json{{"__error", "request cancelled before execution"}});
            return;
        }
        try {
            ticket->promise.set_value(fn(ctx));
        } catch (const std::exception& e) {
            ticket->promise.set_value(json{{"__error", e.what()}});
        }
        ticket->state.store(DispatchState::Completed, std::memory_order_release);
    });

    return waitForFuture(future, ticket);
}

// ---------------------------------------------------------------------------
// JSON param helpers.
// ---------------------------------------------------------------------------
std::string requireString(const json& params, const char* key) {
    if (!params.contains(key) || !params[key].is_string())
        throw std::runtime_error(std::string("missing or invalid string param: ") + key);
    return params[key].get<std::string>();
}

int requireInt(const json& params, const char* key) {
    if (!params.contains(key) || !params[key].is_number_integer())
        throw std::runtime_error(std::string("missing or invalid int param: ") + key);
    return params[key].get<int>();
}

float requireFloat(const json& params, const char* key) {
    if (!params.contains(key) || !params[key].is_number())
        throw std::runtime_error(std::string("missing or invalid number param: ") + key);
    return params[key].get<float>();
}

bool requireBool(const json& params, const char* key) {
    if (!params.contains(key) || !params[key].is_boolean())
        throw std::runtime_error(std::string("missing or invalid boolean param: ") + key);
    return params[key].get<bool>();
}

std::string optionalString(const json& params, const char* key, const std::string& default_val = "") {
    if (!params.contains(key)) return default_val;
    if (!params[key].is_string()) throw std::runtime_error(std::string("invalid string param: ") + key);
    return params[key].get<std::string>();
}

int optionalInt(const json& params, const char* key, int default_val = 0) {
    if (!params.contains(key)) return default_val;
    if (!params[key].is_number_integer()) throw std::runtime_error(std::string("invalid int param: ") + key);
    return params[key].get<int>();
}

float optionalFloat(const json& params, const char* key, float default_val = 0.0f) {
    if (!params.contains(key)) return default_val;
    if (!params[key].is_number()) throw std::runtime_error(std::string("invalid number param: ") + key);
    return params[key].get<float>();
}

bool optionalBool(const json& params, const char* key, bool default_val = false) {
    if (!params.contains(key)) return default_val;
    if (!params[key].is_boolean()) throw std::runtime_error(std::string("invalid boolean param: ") + key);
    return params[key].get<bool>();
}

// ★ Every element is type-checked BEFORE get<float>. Most translation units
// build with ExceptionHandling=false, where nlohmann's JSON_THROW is
// std::abort(); the linker may pick that copy of from_json<float>, so a
// string inside a vec3 used to kill the app instead of returning an error
// (2026-11-07: "-1.25" passed as a string by a PowerShell caller).
float numberElement(const json& value, const char* key) {
    if (!value.is_number()) throw std::runtime_error(std::string("non-numeric element in param: ") + key);
    return value.get<float>();
}

Vec3 requireVec3(const json& params, const char* key) {
    if (!params.contains(key) || !params[key].is_array() || params[key].size() != 3)
        throw std::runtime_error(std::string("missing or invalid Vec3 param: ") + key);
    auto& a = params[key];
    return Vec3(numberElement(a[0], key), numberElement(a[1], key), numberElement(a[2], key));
}

Vec3 optionalVec3(const json& params, const char* key, const Vec3& default_val = Vec3(0.0f, 0.0f, 0.0f)) {
    if (!params.contains(key)) return default_val;
    if (!params[key].is_array() || params[key].size() != 3)
        throw std::runtime_error(std::string("invalid Vec3 param: ") + key);
    auto& a = params[key];
    return Vec3(numberElement(a[0], key), numberElement(a[1], key), numberElement(a[2], key));
}

Matrix4x4 requireMatrix(const json& params, const char* key) {
    if (!params.contains(key) || !params[key].is_array() || params[key].size() != 4)
        throw std::runtime_error(std::string("missing or invalid 4x4 matrix param: ") + key);
    Matrix4x4 m = Matrix4x4::identity();
    for (int r = 0; r < 4; ++r) {
        auto& row = params[key][r];
        if (!row.is_array() || row.size() != 4)
            throw std::runtime_error("each matrix row must have 4 elements");
        for (int c = 0; c < 4; ++c)
            m.m[r][c] = numberElement(row[c], key);
    }
    return m;
}

// Clustered light mask of the last raster frame (BodyCapsuleShadows.h).
json lightClusterJson() {
    const RayFusion::PreviewLightClusterStats c = RayFusion::previewLightClusterStats();
    return json{{"uploaded", c.uploaded},
                {"uploads", c.uploads},
                {"grid", {RayFusion::kPreviewLightClusterX, RayFusion::kPreviewLightClusterY,
                          RayFusion::kPreviewLightClusterZ}},
                {"global_mask", c.globalMask},
                {"bounded_lights", c.boundedLights},
                {"occupied_clusters", c.occupiedClusters},
                {"max_lights_per_cluster", c.maxLightsPerCluster},
                {"mean_lights_per_occupied", c.meanLightsPerOccupied}};
}

// Cumulative shadow tile redraw reasons (Viewport/ShadowDirtyReasons.h).
json shadowDirtyCountsJson(const RayFusion::ShadowDirtyReasonCounts& c) {
    return json{{"dirty_views", c.dirtyViews}, {"fresh", c.fresh}, {"view_matrix", c.viewMatrix},
                {"base", c.base}, {"caster_set", c.casterSet}, {"caster_content", c.casterContent},
                {"camera_dependent", c.cameraDependent}, {"scatter_cull", c.scatterCull},
                {"spheres", c.spheres}, {"none", c.none}};
}

json shadowDirtyReasonsJson() {
    const RayFusion::ShadowDirtyReasonStats r = RayFusion::shadowDirtyReasons();
    json casters = json::array();
    for (const auto& [key, count] : r.changedCasters)
        casters.push_back({{"mesh_key", key}, {"frames", count}});
    return json{{"cumulative", true},
                {"frames", r.frames},
                {"all", shadowDirtyCountsJson(r.all)},
                {"directional", shadowDirtyCountsJson(r.directional)},
                {"cascades", RayFusion::shadowCascadeRows<json, json>(r)},
                {"materials_hash_changes", r.materialsHashChanges},
                {"geometry_generation_changes", r.geometryGenerationChanges},
                {"desc_set_changes", r.descSetChanges},
                {"changed_casters", casters}};
}

json matrixToJson(const Matrix4x4& m) {
    json rows = json::array();
    for (int r = 0; r < 4; ++r) {
        json row = json::array();
        for (int c = 0; c < 4; ++c) row.push_back(m.m[r][c]);
        rows.push_back(std::move(row));
    }
    return rows;
}

json roadCarveValuesToJson(const rtapi::RoadCarveValues& c) {
    return json{{"road_width", c.road_width},
                {"shoulder_width", c.shoulder_width},
                {"grading_falloff", c.grading_falloff},
                {"foliage_margin", c.foliage_margin},
                {"max_grade_percent", c.max_grade_percent},
                {"elevation_offset", c.elevation_offset},
                {"max_cut_meters", c.max_cut_meters},
                {"max_fill_meters", c.max_fill_meters},
                {"crown_meters", c.crown_meters},
                {"ditch_width", c.ditch_width},
                {"ditch_depth", c.ditch_depth},
                {"use_point_width", c.use_point_width}};
}

json vec3ToJson(const Vec3& v) {
    return json::array({v.x, v.y, v.z});
}

// Full lights.get payload; shared with lights.set_influence's reply.
json lightInfoToJson(const rtapi::LightInfo& info) {
    return json{{"index", info.index}, {"name", info.name}, {"type", info.type},
                {"position", vec3ToJson(info.position)},
                {"direction", vec3ToJson(info.direction)},
                {"color", vec3ToJson(info.color)},
                {"intensity", info.intensity}, {"radius", info.radius},
                {"spot_angle", info.spot_angle}, {"spot_falloff", info.spot_falloff},
                {"width", info.width}, {"height", info.height},
                {"visible", info.visible},
                {"cast_shadows", info.cast_shadows},
                {"distance_falloff", info.distance_falloff},
                {"influence_range", info.influence_range},
                {"influence_range_auto", info.influence_range_auto},
                {"influence_range_effective", info.influence_range_effective},
                {"influence_box_enabled", info.influence_box_enabled},
                {"influence_box_min", vec3ToJson(info.influence_box_min)},
                {"influence_box_max", vec3ToJson(info.influence_box_max)}};
}

// Collider fit block shared by physics.get_body / add_body / set_collider_fit.
// `collider_*` are the AUTHORED object-space values; `resolved_*` is what the
// engine would build right now in world space, so an agent can verify the fit.
void appendColliderFitJson(json& out, const rtapi::PhysicsBodyInfo& info) {
    out["collider_fit"] = info.collider_fit;
    out["collider_center"] = vec3ToJson(info.collider_center);
    out["collider_half_extents"] = vec3ToJson(info.collider_half_extents);
    out["resolved_valid"] = info.resolved_valid;
    if (info.resolved_valid) {
        out["resolved_center"] = vec3ToJson(info.resolved_center);
        out["resolved_half_extents"] = vec3ToJson(info.resolved_half_extents);
        out["resolved_aabb_min"] = vec3ToJson(info.resolved_aabb_min);
        out["resolved_aabb_max"] = vec3ToJson(info.resolved_aabb_max);
    }
}

json materialInfoToJson(const rtapi::MaterialInfo& info) {
    return json{{"id", info.id}, {"name", info.name}, {"type", info.type}};
}

json substanceCountsToJson(
        const std::vector<rtapi::FluidDomainInfo::SubstanceCount>& counts) {
    json out = json::array();
    for (const auto& c : counts) {
        out.push_back(json{{"name", c.name}, {"tag", c.tag},
                           {"particles", c.particles}});
    }
    return out;
}

json fluidViewsToJson(const std::vector<rtapi::FluidDomainInfo::ViewInfo>& views) {
    json out = json::array();
    for (const auto& v : views) {
        out.push_back(json{{"view", v.view}, {"substances", v.substances},
                           {"untagged", v.untagged}, {"live", v.live},
                           {"vdb_id", v.vdb_id}, {"labels", v.labels},
                           {"particles", v.particles}, {"whitewater", v.whitewater}});
    }
    return out;
}

json labelRoutesToJson(const std::vector<std::pair<std::string, std::string>>& routes) {
    json out = json::object();
    for (const auto& kv : routes) out[kv.first] = kv.second;
    return out;
}

json substanceBindingsToJson(
        const std::vector<rtapi::FluidDomainInfo::SubstanceMaterialBinding>& b) {
    json out = json::array();
    for (const auto& e : b) {
        out.push_back(json{{"substance", e.substance},
                           {"material_id", e.material_id},
                           {"material", e.material},
                           {"representation", e.representation},
                           // "inherit" resolved against the domain mode: what is
                           // actually drawn. Assert on THIS, not on the authored
                           // value, or a delegated answer reads as an answer.
                           {"effective_representation", e.effective_representation},
                           // Reported AS AUTHORED — a negative viscosity is the
                           // "inherit the domain" sentinel, not an error. A
                           // reader that could not see it could not tell an
                           // override from a coincidence.
                           {"kinematic_viscosity", e.kinematic_viscosity},
                           {"miscibility", e.miscibility},
                           // State of matter, separate from `representation`:
                           // a solid still has to be drawn somehow.
                           {"phase", e.phase}});
    }
    return out;
}

Vec3 vec3FromJson(const json& j, const Vec3& fallback) {
    if (!j.is_array() || j.size() < 3) return fallback;
    return Vec3(j[0].get<float>(), j[1].get<float>(), j[2].get<float>());
}

// Flow source <-> JSON. Key names match the Python dict exactly, so a script
// ported from rt.flow_source to remote IPC keeps working verbatim.
json flowSourceToJson(const rtapi::SimulationFlowSourceInfo& s) {
    json out{
        {"producer_uid", s.producer_uid},
        {"name", s.name}, {"domain", s.domain}, {"phase", s.phase},
        {"source_mode", s.source_mode}, {"source_object", s.source_object},
        {"enabled", s.enabled},
        {"parent_object", s.parent_object}, {"velocity_space", s.velocity_space},
        {"inherit_velocity", s.inherit_velocity},
        {"position", vec3ToJson(s.position)}, {"velocity", vec3ToJson(s.velocity)},
        {"radius", s.radius}, {"velocity_coupling", s.velocity_coupling},
        {"density", s.density}, {"temperature", s.temperature},
        {"fuel", s.fuel}, {"falloff", s.falloff},
        {"fluid_particles_per_second", s.fluid_particles_per_second},
        {"particle_pool_weight", s.particle_pool_weight},
        {"pool_requested_particles", s.pool_requested_particles},
        {"pool_granted_particles", s.pool_granted_particles},
        {"fluid_velocity_spread", s.fluid_velocity_spread},
        {"fluid_emit_along_normal", s.fluid_emit_along_normal},
        // ★ Reported as the NAME, not as the hashed tag. The hash is an internal
        // identity; a script that read it back would have no way to turn it into
        // anything meaningful, and comparing hashes across a rename would give a
        // difference nobody could interpret.
        {"fluid_substance", s.fluid_substance},
        {"fluid_temperature_override", s.fluid_temperature_override},
        {"fluid_temperature_kelvin", s.fluid_temperature_kelvin},
        {"fluid_birth_kelvin", s.fluid_birth_kelvin},
        {"fluid_birth_model", s.fluid_birth_model},
        {"fluid_birth_lowered", s.fluid_birth_lowered},
        {"splat_geometry", s.splat_geometry},
        {"grain_birth_saturation", s.grain_birth_saturation},
        {"use_time_limit", s.use_time_limit},
        {"start_time", s.start_time}, {"end_time", s.end_time},
        {"use_mass_limit", s.use_mass_limit},
        {"max_emitted_mass_kg", s.max_emitted_mass_kg},
        {"total_emitted_particles", s.total_emitted_particles},
        {"total_emitted_mass_kg", s.total_emitted_mass_kg},
        {"parcel_mass_kg", s.parcel_mass_kg},
        {"withheld_mass_kg_step", s.withheld_mass_kg_step},
        {"withheld_mass_kg_total", s.withheld_mass_kg_total}};
    writeLiquidEmissionInfo(out, s);
    return out;
}

// Overlay whichever fields the request mentions onto an existing info struct.
// ★ Overlay rather than construct: see the read-modify-write note at
// flow_source.update for why building fresh would silently reset the rest.
void applyFlowSourceJson(rtapi::SimulationFlowSourceInfo& s, const json& p) {
#define RT_FS_FIELD(key, member) \
    if (p.contains(key)) s.member = p.at(key).get<decltype(s.member)>()
    RT_FS_FIELD("name", name);
    RT_FS_FIELD("domain", domain);
    RT_FS_FIELD("phase", phase);
    RT_FS_FIELD("source_mode", source_mode);
    RT_FS_FIELD("source_object", source_object);
    RT_FS_FIELD("enabled", enabled);
    RT_FS_FIELD("parent_object", parent_object);
    RT_FS_FIELD("velocity_space", velocity_space);
    RT_FS_FIELD("inherit_velocity", inherit_velocity);
    RT_FS_FIELD("radius", radius);
    RT_FS_FIELD("velocity_coupling", velocity_coupling);
    RT_FS_FIELD("density", density);
    RT_FS_FIELD("temperature", temperature);
    RT_FS_FIELD("fuel", fuel);
    RT_FS_FIELD("falloff", falloff);
    if (p.contains("liquid_emission")) s.liquid_emission = p.at("liquid_emission").get<std::string>();
    RT_FS_FIELD("fluid_particles_per_second", fluid_particles_per_second);
    RT_FS_FIELD("particle_pool_weight", particle_pool_weight);
    RT_FS_FIELD("fluid_velocity_spread", fluid_velocity_spread);
    RT_FS_FIELD("fluid_emit_along_normal", fluid_emit_along_normal);
    RT_FS_FIELD("fluid_substance", fluid_substance);
    RT_FS_FIELD("fluid_temperature_override", fluid_temperature_override);
    RT_FS_FIELD("fluid_temperature_kelvin", fluid_temperature_kelvin);
    if (p.contains("splat_geometry")) {
        p.at("splat_geometry").get_to(s.splat_geometry);
    }
    RT_FS_FIELD("grain_birth_saturation", grain_birth_saturation);
    RT_FS_FIELD("use_time_limit", use_time_limit);
    RT_FS_FIELD("start_time", start_time);
    RT_FS_FIELD("end_time", end_time);
    // The count budget became a mass budget (2026-10-27); a count is not an
    // amount of material, so it is refused rather than converted.
    for (const char* retired : {"use_particle_limit", "max_emitted_particles"}) {
        if (p.contains(retired)) {
            throw std::runtime_error(std::string(retired) + " was retired: the source budget "
                "is mass now (use_mass_limit, max_emitted_mass_kg). flow_source.list reports "
                "total_emitted_mass_kg and total_emitted_particles to size it.");
        }
    }
    RT_FS_FIELD("use_mass_limit", use_mass_limit);
    RT_FS_FIELD("max_emitted_mass_kg", max_emitted_mass_kg);
#undef RT_FS_FIELD
    if (p.contains("position")) s.position = vec3FromJson(p.at("position"), s.position);
    if (p.contains("velocity")) s.velocity = vec3FromJson(p.at("velocity"), s.velocity);
}

// Force field (Faz 5.6a) <-> JSON. The key names match the Python dict exactly,
// so a script ported from rt.forcefield to remote IPC keeps working verbatim.
json forceFieldToJson(const rtapi::ForceFieldInfo& info) {
    return json{
        {"id", info.id}, {"name", info.name}, {"type", info.type},
        {"shape", info.shape}, {"falloff", info.falloff},
        {"enabled", info.enabled}, {"visible", info.visible},
        {"position", vec3ToJson(info.position)}, {"rotation", vec3ToJson(info.rotation)},
        {"scale", vec3ToJson(info.scale)}, {"direction", vec3ToJson(info.direction)},
        {"axis", vec3ToJson(info.axis)},
        {"strength", info.strength}, {"falloff_radius", info.falloff_radius},
        {"inner_radius", info.inner_radius},
        {"use_noise", info.use_noise}, {"noise_octaves", info.noise_octaves},
        {"noise_seed", info.noise_seed}, {"noise_frequency", info.noise_frequency},
        {"noise_lacunarity", info.noise_lacunarity},
        {"noise_persistence", info.noise_persistence},
        {"noise_amplitude", info.noise_amplitude}, {"noise_speed", info.noise_speed},
        {"inward_force", info.inward_force}, {"upward_force", info.upward_force},
        {"linear_drag", info.linear_drag}, {"quadratic_drag", info.quadratic_drag},
        {"thermal_delta_kelvin", info.thermal_delta_kelvin},
        {"thermal_rate_per_s", info.thermal_rate_per_s},
        {"fluid_surface_drag", info.fluid_surface_drag},
        {"fluid_drag_coupling", info.fluid_drag_coupling},
        {"fluid_surface_depth", info.fluid_surface_depth},
        {"fluid_curl_detail", info.fluid_curl_detail},
        {"start_frame", info.start_frame}, {"end_frame", info.end_frame},
        {"phase", info.phase},
        {"affects_gas", info.affects_gas}, {"affects_particles", info.affects_particles},
        {"affects_cloth", info.affects_cloth},
        {"affects_rigidbody", info.affects_rigidbody},
        {"affects_fluid", info.affects_fluid}};
}

// Skeletal animation (Faz 5.6c) <-> JSON.
json animCharacterToJson(const rtapi::AnimCharacterInfo& info) {
    return json{{"name", info.name}, {"has_animation", info.has_animation},
                {"clip_count", info.clip_count}, {"bone_count", info.bone_count},
                {"uses_graph", info.uses_graph},
                {"graph_asset_key", info.graph_asset_key},
                {"graph_follows_timeline", info.graph_follows_timeline},
                {"root_motion", info.root_motion},
                {"root_motion_bone", info.root_motion_bone},
                {"root_motion_resolved_bone", info.root_motion_resolved_bone},
                {"root_motion_cycle_travel", json::array({info.root_motion_cycle_travel.x,
                                                          info.root_motion_cycle_travel.y,
                                                          info.root_motion_cycle_travel.z})},
                {"root_motion_travel_valid", info.root_motion_travel_valid},
                {"visible", info.visible}};
}

json animPlaybackToJson(const rtapi::AnimPlaybackInfo& info) {
    return json{{"clip", info.clip}, {"playing", info.playing},
                {"paused", info.paused}, {"blending", info.blending},
                {"time", info.time}, {"normalized_time", info.normalized_time},
                {"layer", info.layer}};
}

// Shared simulation colliders (rt.collider in Python). Keys match the Python
// dict one-to-one, so a script and an IPC client describe a collider the same
// way. Before this, colliders were Python-only: an IPC test could not put a
// wall in front of a particle stream at all.
json simulationColliderToJson(const rtapi::SimulationColliderInfo& c) {
    return json{
        {"name", c.name}, {"source_mode", c.source_mode},
        {"source_object", c.source_object}, {"enabled", c.enabled},
        {"fluid_collision_enabled", c.fluid_collision_enabled},
        {"plane_y", c.plane_y}, {"sphere_center", vec3ToJson(c.sphere_center)},
        {"sphere_radius", c.sphere_radius},
        {"capsule_start", vec3ToJson(c.capsule_start)},
        {"capsule_end", vec3ToJson(c.capsule_end)},
        {"capsule_radius", c.capsule_radius},
        {"bounds_min", vec3ToJson(c.bounds_min)},
        {"bounds_max", vec3ToJson(c.bounds_max)},
        {"friction", c.friction}, {"restitution", c.restitution},
        {"thickness", c.thickness},
        {"contact_friction", c.contact_friction},
        {"contact_adhesion_pa", c.contact_adhesion_pa},
        {"sdf_resolution_mode", c.sdf_resolution_mode},
        {"sdf_ready", c.sdf_ready}, {"sdf_resolution", c.sdf_resolution},
        {"sdf_dims", json::array({c.sdf_dims[0], c.sdf_dims[1], c.sdf_dims[2]})},
        {"sdf_cooked_on_gpu", c.sdf_cooked_on_gpu}, {"sdf_cook_ms", c.sdf_cook_ms},
        {"resolved_valid", c.resolved_valid},
        {"resolved_world_min", vec3ToJson(c.resolved_world_min)},
        {"resolved_world_max", vec3ToJson(c.resolved_world_max)},
        {"resolved_size", vec3ToJson(c.resolved_size)},
        {"gas_interaction_enabled", c.gas_interaction_enabled},
        {"gas_density_rate", c.gas_density_rate},
        {"gas_temperature_rate", c.gas_temperature_rate},
        {"gas_fuel_rate", c.gas_fuel_rate},
        {"gas_flame_rate", c.gas_flame_rate},
        {"gas_ignite_on_contact", c.gas_ignite_on_contact},
        {"msf_substance", c.msf_substance},
        {"msf_override_ignition", c.msf_override_ignition},
        {"msf_ignition_kelvin", c.msf_ignition_kelvin},
        {"msf_burn_rate_scale", c.msf_burn_rate_scale},
        {"msf_fuel_capacity_scale", c.msf_fuel_capacity_scale},
        {"msf_mask_resolution", c.msf_mask_resolution},
        {"msf_generate_char_mask", c.msf_generate_char_mask},
        {"msf_auto_transfer", c.msf_auto_transfer},
        {"msf_transfer_domain", c.msf_transfer_domain},
        {"msf_transfer_rate_kg_s", c.msf_transfer_rate_kg_s},
        {"msf_transfer_min_mass_kg", c.msf_transfer_min_mass_kg},
        {"msf_transfer_particles_per_kg", c.msf_transfer_particles_per_kg},
        {"msf_transfer_max_batch_particles", c.msf_transfer_max_batch_particles},
        {"msf_transfer_velocity", vec3ToJson(c.msf_transfer_velocity)},
        {"msf_melt_flow_enabled", c.msf_melt_flow_enabled},
        {"msf_melt_height_loss", c.msf_melt_height_loss},
        {"msf_melt_spread", c.msf_melt_spread},
        {"msf_melt_sdf_refresh", c.msf_melt_sdf_refresh},
        {"msf_melt_sdf_revision_interval", c.msf_melt_sdf_revision_interval},
        {"msf_melt_sdf_change_threshold", c.msf_melt_sdf_change_threshold}};
}

void applySimulationColliderPatch(const json& patch, rtapi::SimulationColliderInfo& c) {
    auto str = [&](const char* key, std::string& target) {
        if (patch.contains(key)) target = patch[key].get<std::string>();
    };
    auto flt = [&](const char* key, float& target) {
        if (patch.contains(key)) target = patch[key].get<float>();
    };
    auto integer = [&](const char* key, int& target) {
        if (patch.contains(key)) target = patch[key].get<int>();
    };
    auto unsigned32 = [&](const char* key, uint32_t& target) {
        if (patch.contains(key)) target = patch[key].get<uint32_t>();
    };
    auto boolean = [&](const char* key, bool& target) {
        if (patch.contains(key)) target = patch[key].get<bool>();
    };
    auto vector = [&](const char* key, Vec3& target) {
        if (patch.contains(key)) target = requireVec3(patch, key);
    };
    str("source_mode", c.source_mode); str("source_object", c.source_object);
    boolean("enabled", c.enabled);
    boolean("fluid_collision_enabled", c.fluid_collision_enabled);
    flt("plane_y", c.plane_y);
    vector("sphere_center", c.sphere_center); flt("sphere_radius", c.sphere_radius);
    vector("capsule_start", c.capsule_start); vector("capsule_end", c.capsule_end);
    flt("capsule_radius", c.capsule_radius);
    vector("bounds_min", c.bounds_min); vector("bounds_max", c.bounds_max);
    flt("friction", c.friction); flt("restitution", c.restitution);
    flt("thickness", c.thickness);
    flt("contact_friction", c.contact_friction);
    flt("contact_adhesion_pa", c.contact_adhesion_pa);
    integer("sdf_resolution_mode", c.sdf_resolution_mode);
    boolean("gas_interaction_enabled", c.gas_interaction_enabled);
    flt("gas_density_rate", c.gas_density_rate);
    flt("gas_temperature_rate", c.gas_temperature_rate);
    flt("gas_fuel_rate", c.gas_fuel_rate); flt("gas_flame_rate", c.gas_flame_rate);
    boolean("gas_ignite_on_contact", c.gas_ignite_on_contact);
    str("msf_substance", c.msf_substance);
    boolean("msf_override_ignition", c.msf_override_ignition);
    flt("msf_ignition_kelvin", c.msf_ignition_kelvin);
    flt("msf_burn_rate_scale", c.msf_burn_rate_scale);
    flt("msf_fuel_capacity_scale", c.msf_fuel_capacity_scale);
    integer("msf_mask_resolution", c.msf_mask_resolution);
    boolean("msf_generate_char_mask", c.msf_generate_char_mask);
    boolean("msf_auto_transfer", c.msf_auto_transfer);
    str("msf_transfer_domain", c.msf_transfer_domain);
    flt("msf_transfer_rate_kg_s", c.msf_transfer_rate_kg_s);
    flt("msf_transfer_min_mass_kg", c.msf_transfer_min_mass_kg);
    flt("msf_transfer_particles_per_kg", c.msf_transfer_particles_per_kg);
    unsigned32("msf_transfer_max_batch_particles", c.msf_transfer_max_batch_particles);
    vector("msf_transfer_velocity", c.msf_transfer_velocity);
    boolean("msf_melt_flow_enabled", c.msf_melt_flow_enabled);
    flt("msf_melt_height_loss", c.msf_melt_height_loss);
    flt("msf_melt_spread", c.msf_melt_spread);
    boolean("msf_melt_sdf_refresh", c.msf_melt_sdf_refresh);
    unsigned32("msf_melt_sdf_revision_interval", c.msf_melt_sdf_revision_interval);
    flt("msf_melt_sdf_change_threshold", c.msf_melt_sdf_change_threshold);
}

void applyForceFieldPatch(const json& patch, rtapi::ForceFieldInfo& info) {
    auto str = [&](const char* key, std::string& target) {
        if (patch.contains(key)) target = patch[key].get<std::string>();
    };
    auto flt = [&](const char* key, float& target) {
        if (patch.contains(key)) target = patch[key].get<float>();
    };
    auto integer = [&](const char* key, int& target) {
        if (patch.contains(key)) target = patch[key].get<int>();
    };
    auto boolean = [&](const char* key, bool& target) {
        if (patch.contains(key)) target = patch[key].get<bool>();
    };
    auto vector = [&](const char* key, Vec3& target) {
        if (patch.contains(key)) target = requireVec3(patch, key);
    };
    str("name", info.name); str("type", info.type);
    str("shape", info.shape); str("falloff", info.falloff);
    boolean("enabled", info.enabled); boolean("visible", info.visible);
    vector("position", info.position); vector("rotation", info.rotation);
    vector("scale", info.scale); vector("direction", info.direction);
    vector("axis", info.axis);
    flt("strength", info.strength); flt("falloff_radius", info.falloff_radius);
    flt("inner_radius", info.inner_radius);
    boolean("use_noise", info.use_noise);
    integer("noise_octaves", info.noise_octaves); integer("noise_seed", info.noise_seed);
    flt("noise_frequency", info.noise_frequency);
    flt("noise_lacunarity", info.noise_lacunarity);
    flt("noise_persistence", info.noise_persistence);
    flt("noise_amplitude", info.noise_amplitude);
    flt("noise_speed", info.noise_speed);
    flt("inward_force", info.inward_force); flt("upward_force", info.upward_force);
    flt("linear_drag", info.linear_drag); flt("quadratic_drag", info.quadratic_drag);
    flt("thermal_delta_kelvin", info.thermal_delta_kelvin);
    flt("thermal_rate_per_s", info.thermal_rate_per_s);
    boolean("fluid_surface_drag", info.fluid_surface_drag);
    flt("fluid_drag_coupling", info.fluid_drag_coupling);
    flt("fluid_surface_depth", info.fluid_surface_depth);
    flt("fluid_curl_detail", info.fluid_curl_detail);
    flt("start_frame", info.start_frame); flt("end_frame", info.end_frame);
    flt("phase", info.phase);
    boolean("affects_gas", info.affects_gas);
    boolean("affects_particles", info.affects_particles);
    boolean("affects_cloth", info.affects_cloth);
    boolean("affects_rigidbody", info.affects_rigidbody);
    boolean("affects_fluid", info.affects_fluid);
}

// Node parameter (Faz 5.1b) <-> JSON. Scalars map to JSON number/bool/string,
// vectors to a JSON array, an unset default to null.
json nodeParamToJson(const rtapi::NodeParamValue& v) {
    using K = rtapi::NodeParamValue::Kind;
    switch (v.kind) {
        case K::Float:   return json(v.floats[0]);
        case K::Int:     return json(v.int_value);
        case K::Bool:    return json(v.bool_value);
        case K::Vector2: return json::array({v.floats[0], v.floats[1]});
        case K::Vector3: return json::array({v.floats[0], v.floats[1], v.floats[2]});
        case K::Vector4: return json::array({v.floats[0], v.floats[1], v.floats[2], v.floats[3]});
        case K::String:  return json(v.string_value);
        case K::Rows:    return json(v.rows);
        case K::None:    default: return json(nullptr);
    }
}

rtapi::NodeParamValue nodeParamFromJson(const json& value) {
    using K = rtapi::NodeParamValue::Kind;
    rtapi::NodeParamValue out;
    if (value.is_boolean()) {
        out.kind = K::Bool; out.bool_value = value.get<bool>();
    } else if (value.is_number_integer() || value.is_number_unsigned()) {
        out.kind = K::Int; out.int_value = value.get<int>(); out.floats[0] = static_cast<float>(out.int_value);
    } else if (value.is_number_float()) {
        out.kind = K::Float; out.floats[0] = value.get<float>();
    } else if (value.is_string()) {
        out.kind = K::String; out.string_value = value.get<std::string>();
    } else if (value.is_array() && !value.empty() && value[0].is_array()) {
        // [[pos, r, g, b], ...]: a list property (nodes.set_property only).
        out.kind = K::Rows;
        for (const auto& row : value) {
            if (!row.is_array()) throw std::runtime_error("every row of a list value must be an array");
            std::vector<float> r;
            for (const auto& x : row) {
                if (!x.is_number()) throw std::runtime_error("list rows must hold numbers");
                r.push_back(x.get<float>());
            }
            out.rows.push_back(std::move(r));
        }
    } else if (value.is_array()) {
        if (value.size() < 2 || value.size() > 4)
            throw std::runtime_error("vector parameter must have 2, 3 or 4 components");
        out.kind = (value.size() == 2) ? K::Vector2 : (value.size() == 3) ? K::Vector3 : K::Vector4;
        for (size_t i = 0; i < value.size(); ++i) out.floats[i] = value[i].get<float>();
    } else {
        throw std::runtime_error("unsupported node parameter value (expected number/bool/string/array)");
    }
    return out;
}

// ---------------------------------------------------------------------------
// Method dispatch. Every rtapi function that is not mesh-binary gets a handler.
// ---------------------------------------------------------------------------
// ★★ Hata durumunda bile TAM DURUMU dondurur: "neden yazmadi" sorusunun cevabi
//   tam olarak bu alanlarda, ve yalnizca bir hata dizesi dondurmek olcu aletini
//   kapatmak olurdu.
static json autosaveStatusJson(const rtapi::AutosaveStatus& st, const rtapi::Result& r) {
    json j{{"enabled", st.enabled},
           {"interval_sec", st.interval_sec},
           {"path", st.path},
           {"file_exists", st.file_exists},
           {"file_bytes", st.file_bytes},
           {"seconds_since_last_write", st.seconds_since_last_write},
           {"seconds_until_next", st.seconds_until_next},
           {"last_write_ms", st.last_write_ms},
           {"last_reason", st.last_reason},
           {"last_ok", st.last_ok},
           {"last_error", st.last_error},
           {"write_count", st.write_count},
           {"skipped_unmodified", st.skipped_unmodified},
           {"scene_is_modified", st.scene_is_modified},
           {"writing", st.writing}};
    if (!r.ok) j["__error"] = r.error;
    return j;
}

// One domain as fluid.list_domains reports it; fluid.run samples the same
// object between its steps, so both read identically.
json grainMeshNearJson(const rtapi::FluidDomainInfo& info) {
    return json{
        {"enabled", info.grain_mesh_near_enabled},
        {"source_materials", info.grain_mesh_near_source_materials},
        {"shape", info.grain_mesh_near_shape},
        {"sources", info.grain_mesh_near_sources},
        {"distance", info.grain_mesh_near_distance},
        {"budget", info.grain_mesh_near_budget},
        {"status", info.grain_mesh_near_status},
        {"exemplars", info.grain_mesh_near_exemplars},
        {"exemplars_without_volume", info.grain_mesh_near_exemplars_without_volume},
        {"exemplar_triangles", info.grain_mesh_near_exemplar_triangles},
        {"mean_volume_scale", info.grain_mesh_near_mean_volume_scale},
        {"mesh_sources", info.grain_mesh_near_mesh_sources},
        {"near_instances", info.grain_mesh_near_instances},
        {"near_over_budget", info.grain_mesh_near_over_budget},
        {"sphere_instances", info.grain_mesh_near_sphere_instances},
        {"mesh_slots", info.grain_mesh_near_mesh_slots}};
}

json fluidDomainListJson(const rtapi::FluidDomainInfo& info) {
    return json{
            {"id", info.id}, {"name", info.name}, {"type", info.type},
            {"phases", info.phases},
            {"domain_min", json::array({info.domain_min.x, info.domain_min.y, info.domain_min.z})},
            {"domain_max", json::array({info.domain_max.x, info.domain_max.y, info.domain_max.z})},
            {"voxel_size", info.voxel_size}, {"particle_count", info.particle_count},
            {"fluid_model_particles", info.fluid_model_particles},
            {"granular_model_particles", info.granular_model_particles},
            {"elastic_model_particles", info.elastic_model_particles},
            {"unresolved_model_particles", info.unresolved_model_particles},
            {"active_density_cells", info.active_density_cells}, {"max_density", info.max_density},
            {"gas_phase_mass_kg", info.gas_phase_mass_kg}, {"gas_phase_energy_j", info.gas_phase_energy_j},
            {"gas_phase_active_cells", info.gas_phase_active_cells},
            {"gas_condensate_kg", info.gas_condensate_kg},
            {"gas_condensate_cells", info.gas_condensate_cells},
            {"gas_condensate_mean_kg_m3", info.gas_condensate_mean_kg_m3},
            {"saturation_measured", info.saturation_measured},
            {"condensable_substance", info.condensable_substance},
            {"fog_condensed_kg", info.fog_condensed_kg},
            {"fog_evaporated_kg", info.fog_evaporated_kg},
            {"fog_latent_to_air_j", info.fog_latent_to_air_j},
            {"rained_kg", info.rained_kg},
            {"rain_parcels", info.rain_parcels},
            {"fog_autoconverted_kg", info.fog_autoconverted_kg},
            {"rain_absorbed_kg", info.rain_absorbed_kg},
            {"emission_withheld_kg_step", info.emission_withheld_kg_step},
            {"emission_withheld_kg_total", info.emission_withheld_kg_total},
            {"gas_rain_kg", info.gas_rain_kg},
            {"gas_rain_cells", info.gas_rain_cells},
            {"gas_foreign_kg", info.gas_foreign_kg},
            {"gas_foreign_cells", info.gas_foreign_cells},
            {"gas_rain_centroid", json::array({info.gas_rain_centroid.x, info.gas_rain_centroid.y, info.gas_rain_centroid.z})},
            {"gas_phase_mass_centroid", json::array({
                info.gas_phase_mass_centroid.x,
                info.gas_phase_mass_centroid.y,
                info.gas_phase_mass_centroid.z})},
            {"live_state", info.live_state},
            {"render_mode", info.render_mode}, {"backend", info.backend},
            {"boundary", info.boundary}, {"default_substance", info.default_substance},
            {"kinematic_viscosity", info.kinematic_viscosity},
            {"viscosity_sweeps", info.viscosity_sweeps},
            {"viscosity_wall_slip", info.viscosity_wall_slip},
            {"liquid_physics_substance", info.liquid_physics_substance},
            {"granular_enabled", info.granular_enabled},
            {"granular_friction_angle", info.granular_friction_angle_degrees},
            {"granular_cohesion", info.granular_cohesion},
            {"granular_dilatancy", info.granular_dilatancy_degrees},
            {"granular_young_modulus", info.granular_young_modulus},
            {"granular_poisson_ratio", info.granular_poisson_ratio},
            {"granular_tensile_cutoff", info.granular_tensile_cutoff},
            {"granular_hardening", info.granular_hardening},
            {"granular_compaction_hardening", info.granular_compaction_hardening},
            {"granular_compaction_limit", info.granular_compaction_limit},
            {"granular_fracture_strain", info.granular_fracture_strain},
            {"granular_damage_rate", info.granular_damage_rate},
            {"granular_healing_rate", info.granular_healing_rate},
            {"granular_rebonding", info.granular_rebonding},
            {"granular_snow_plasticity", info.granular_snow_plasticity},
            {"granular_snow_critical_compression", info.granular_snow_critical_compression},
            {"granular_snow_critical_stretch", info.granular_snow_critical_stretch},
            {"granular_snow_hardening", info.granular_snow_hardening},
            {"granular_snow_max_hardening", info.granular_snow_max_hardening},
            {"granular_snow_min_hardening", info.granular_snow_min_hardening},
            {"granular_snow_heterogeneity", info.granular_snow_heterogeneity},
            {"granular_snow_clump_size", info.granular_snow_clump_size},
            {"granular_density", info.granular_density},
            {"granular_predicted_substeps", info.granular_predicted_substeps},
            {"granular_wave_speed_m_s", info.granular_wave_speed_m_s},
            {"granular_sizing_young_modulus", info.granular_sizing_young_modulus},
            {"granular_frame_dt", info.granular_frame_dt},
            {"granular_max_solver_substeps", info.granular_max_solver_substeps},
                {"granular_softening_temperature", info.granular_softening_temperature},
                {"granular_softening_range", info.granular_softening_range},
                {"granular_residual_strength", info.granular_residual_strength},
                {"granular_tack_peak", info.granular_tack_peak},
                {"granular_thermal_conductivity", info.granular_thermal_conductivity},
                {"surface_resolution_multiplier", info.surface_resolution_multiplier},
                {"kernel_radius_voxels", info.kernel_radius_voxels},
                {"particle_radius_voxels", info.particle_radius_voxels},
                {"narrow_band_voxels", info.narrow_band_voxels},
                {"smoothing_iterations", info.smoothing_iterations},
                {"anisotropy_enabled", info.anisotropy_enabled},
                {"anisotropy_radius_voxels", info.anisotropy_radius_voxels},
                {"anisotropy_max_stretch", info.anisotropy_max_stretch},
                {"anisotropy_neighbor_min", info.anisotropy_neighbor_min},
                {"position_smoothing", info.position_smoothing},
                {"surface_measured", info.surface_measured},
                {"surface_grid_dim", json::array({info.surface_grid_dim[0], info.surface_grid_dim[1], info.surface_grid_dim[2]})},
                {"surface_voxel", info.surface_voxel},
                {"surface_build_ms", info.surface_build_ms},
                {"surface_bin_ms", info.surface_bin_ms},
                {"surface_anisotropy_ms", info.surface_anisotropy_ms},
                {"surface_schedule_ms", info.surface_schedule_ms},
                {"surface_gather_ms", info.surface_gather_ms},
                {"surface_smooth_ms", info.surface_smooth_ms},
                {"surface_active_cells", info.surface_active_cells},
                {"surface_work_cells", info.surface_work_cells},
                {"surface_bin_cells", info.surface_bin_cells},
                {"surface_gpu", info.surface_gpu},
                {"surface_route", info.surface_route},
                {"surface_gpu_status", info.surface_gpu_status},
                {"surface_upload_bytes", info.surface_upload_bytes},
                {"surface_download_bytes", info.surface_download_bytes},
                {"thermal_liquid_enabled", info.thermal_liquid_enabled},
                {"fog_autoconversion_kg_m3", info.fog_autoconversion_kg_m3},
                {"fog_autoconversion_rate", info.fog_autoconversion_rate},
                {"fog_ceiling_kg_m3", info.fog_ceiling_kg_m3},
                {"thermal_ambient_kelvin", info.thermal_ambient_kelvin},
                {"thermal_measured", info.thermal_measured},
                {"thermal_frozen_particles", info.thermal_frozen_particles},
                {"thermal_froze_this_frame", info.thermal_froze_this_frame},
                {"thermal_melted_this_frame", info.thermal_melted_this_frame},
                {"thermal_cold_unsupported", info.thermal_cold_unsupported},
                {"thermal_mushy_particles", info.thermal_mushy_particles},
                {"thermal_fusion_released_j", info.thermal_fusion_released_j},
                {"thermal_fusion_absorbed_j", info.thermal_fusion_absorbed_j},
                {"thermal_air_cooled_particles", info.thermal_air_cooled_particles},
                {"thermal_field_heated_particles", info.thermal_field_heated_particles},
                {"thermal_convecting_particles", info.thermal_convecting_particles},
                {"thermal_conducting_cells", info.thermal_conducting_cells},
                {"thermal_gas_exchange_particles", info.thermal_gas_exchange_particles},
                {"thermal_heat_to_gas_j", info.thermal_heat_to_gas_j},
                {"thermal_evaporated_kg", info.thermal_evaporated_kg},
                {"thermal_condensed_kg", info.thermal_condensed_kg},
                {"thermal_condensation_splits", info.thermal_condensation_splits},
                {"thermal_solid_contact_particles", info.thermal_solid_contact_particles},
                {"thermal_heat_to_solid_j", info.thermal_heat_to_solid_j},
                {"thermal_heat_to_ambient_j", info.thermal_heat_to_ambient_j},
                {"settle_on_seed", info.settle_on_seed},
                {"settle_max_steps", info.settle_max_steps},
                {"settle_displacement_m", info.settle_displacement_m},
                {"settle_pending", info.settle_pending},
                {"settle_ran", info.settle_ran},
                {"settle_converged", info.settle_converged},
                {"settle_plateau", info.settle_plateau},
                {"settle_steps", info.settle_steps},
                {"settle_particles", info.settle_particles},
                {"settle_first_p95_m", info.settle_first_p95_m},
                {"settle_residual_p95_m", info.settle_residual_p95_m},
                {"settle_ms", info.settle_ms},
                {"live_max_speed_m_s", info.live_max_speed_m_s},
                {"live_mean_speed_m_s", info.live_mean_speed_m_s},
                {"live_motion_samples", info.live_motion_samples},
                {"live_motion_mean_m", info.live_motion_mean_m},
                {"live_motion_p95_m", info.live_motion_p95_m},
                {"live_motion_max_m", info.live_motion_max_m},
                {"pressure_iterations", info.pressure_iterations},
                {"pressure_iterations_grid_scaled", info.pressure_iterations_grid_scaled},
                {"pressure_relative_residual", info.pressure_relative_residual},
                {"pressure_cg_iterations", info.pressure_cg_iterations},
                {"pressure_cg_max_iterations", info.pressure_cg_max_iterations},
                {"pressure_cg_final_relative_residual", info.pressure_cg_final_relative_residual},
                {"pressure_cg_multigrid", info.pressure_cg_multigrid},
                {"seed_mode", info.seed_mode},
                {"seed_mesh_object", info.seed_mesh_object},
                {"seed_error", info.seed_error},
                {"seed_min", json::array({info.seed_min.x, info.seed_min.y, info.seed_min.z})},
                {"seed_max", json::array({info.seed_max.x, info.seed_max.y, info.seed_max.z})},
                {"seed_particles_per_cell", info.seed_particles_per_cell},
                {"seed_grain_saturation", info.seed_grain_saturation},
                {"seed_fill_level", info.seed_fill_level},
                {"seed_ran", info.seed_ran},
                {"seed_truncated", info.seed_truncated},
                {"seed_requested_particles", info.seed_requested_particles},
                {"seed_emitted_particles", info.seed_emitted_particles},
                {"seed_top_y", info.seed_top_y},
                {"seed_region_top_y", info.seed_region_top_y},
                {"thermal_contact_shell_kelvin", info.thermal_contact_shell_kelvin},
                {"thermal_contact_parcel_kelvin", info.thermal_contact_parcel_kelvin},
                {"thermal_contact_shell_cells", info.thermal_contact_shell_cells},
                {"thermal_grain_measured", info.thermal_grain_measured},
                {"thermal_grain_count", info.thermal_grain_count},
                {"thermal_grain_wetted", info.thermal_grain_wetted},
                {"thermal_grain_min_kelvin", info.thermal_grain_min_kelvin},
                {"thermal_grain_mean_kelvin", info.thermal_grain_mean_kelvin},
                {"thermal_grain_max_kelvin", info.thermal_grain_max_kelvin},
                {"thermal_grain_heat_to_liquid_j", info.thermal_grain_heat_to_liquid_j},
                {"thermal_in_cell_mixed_cells", info.thermal_in_cell_mixed_cells},
                {"thermal_in_cell_heat_j", info.thermal_in_cell_heat_j},
                {"thermal_grain_heat_to_gas_j", info.thermal_grain_heat_to_gas_j},
                {"thermal_grain_heat_to_walls_j", info.thermal_grain_heat_to_walls_j},
                {"thermal_grain_energy_residual_j", info.thermal_grain_energy_residual_j},
                {"thermal_grain_ms", info.thermal_grain_ms},
                {"thermal_grain_air_humid", info.thermal_grain_air_humid},
                {"thermal_contact_cooled_particles", info.thermal_contact_cooled_particles},
                {"thermal_min_kelvin", info.thermal_min_kelvin},
                {"thermal_mean_kelvin", info.thermal_mean_kelvin},
                {"thermal_max_kelvin", info.thermal_max_kelvin},
                {"thermal_viscosity_field", info.thermal_viscosity_field},
                {"thermal_min_viscosity", info.thermal_min_viscosity},
                {"thermal_max_viscosity", info.thermal_max_viscosity},
            {"granular_yielded", info.granular_yielded_particles},
            {"granular_detached", info.granular_detached_particles},
            {"granular_invalid", info.granular_invalid_particles},
            {"granular_sleeping", info.granular_sleeping_particles},
            {"granular_damaged", info.granular_damaged_particles},
            {"granular_damage_over_10", info.granular_damage_over_10_particles},
            {"granular_damage_over_50", info.granular_damage_over_50_particles},
            {"granular_damage_over_90", info.granular_damage_over_90_particles},
            {"granular_max_yield", info.granular_max_yield},
            {"granular_max_plastic", info.granular_max_plastic_increment},
            {"granular_max_accumulated_plastic", info.granular_max_accumulated_plastic},
            {"granular_mean_accumulated_plastic", info.granular_mean_accumulated_plastic},
            {"granular_max_fracture_history", info.granular_max_fracture_history},
            {"granular_mean_fracture_history", info.granular_mean_fracture_history},
            {"granular_max_damage", info.granular_max_damage},
            {"granular_mean_damage", info.granular_mean_damage},
            {"granular_requested_young_modulus", info.granular_requested_young_modulus},
            {"granular_effective_young_modulus", info.granular_effective_young_modulus},
            {"granular_required_substeps", info.granular_required_substeps},
            {"mpm_law", info.mpm_law},
            {"granular_solver_substeps", info.granular_solver_substeps},
            {"granular_stiffness_capped", info.granular_stiffness_capped},
            {"granular_wave_substeps", info.granular_wave_substeps},
            {"granular_strain_substeps", info.granular_strain_substeps},
            {"granular_strain_rate", info.granular_strain_rate},
            {"granular_strain_limited", info.granular_strain_limited_particles},
                {"granular_compaction_capped", info.granular_compaction_capped_particles},
                {"granular_hardening_capped", info.granular_hardening_capped_particles},
                {"granular_min_plastic_jacobian", info.granular_min_plastic_jacobian},
                {"granular_max_plastic_jacobian", info.granular_max_plastic_jacobian},
                {"granular_mean_plastic_jacobian", info.granular_mean_plastic_jacobian},
                {"granular_counted", info.granular_counted_particles},
                {"granular_material_measured", info.granular_material_measured},
                {"granular_min_softening", info.granular_min_softening},
                {"granular_softened", info.granular_softened_particles},
            {"granular_overburden_pressure", info.granular_overburden_pressure},
            {"granular_young_modulus_for_load", info.granular_young_modulus_for_load},
            {"granular_stiffness_below_load", info.granular_stiffness_below_load},
            {"surface_material", info.surface_material},
            {"splat_material", info.splat_material},
            {"splat_geometry", info.splat_geometry},
            {"splat_geometry_source", info.splat_geometry_source},
            {"splat_subdivisions", info.splat_subdivisions},
            {"splat_triangles", info.splat_triangles},
            {"splat_radius_factor", info.splat_radius_factor},
            {"splat_size_multiplier", info.splat_size_multiplier},
            {"virtual_grains_requested", info.virtual_grains_requested},
            {"virtual_grains_effective", info.virtual_grains_effective},
            {"primary_visual_children", info.primary_visual_children},
            {"whitewater_visual_children", info.whitewater_visual_children},
            {"granular_physical_carriers",
             info.granular_physical_carriers},
            {"virtual_grain_count", info.virtual_grain_count},
            {"virtual_grain_budget", info.virtual_grain_budget},
            {"virtual_grain_rt_estimated_bytes",
             info.virtual_grain_rt_estimated_bytes},
            {"grain_size_variation", info.grain_size_variation},
            {"grain_mesh_near", grainMeshNearJson(info)},
            {"fog_spread_voxels", info.fog_spread_voxels},
            {"fog_erosion_strength", info.fog_erosion_strength},
            {"fog_erosion_size", info.fog_erosion_size},
            {"fog_erosion_detail", info.fog_erosion_detail},
            {"fog_erosion_seed", info.fog_erosion_seed},
            {"fog_erosion_depth", info.fog_erosion_depth},
            {"fog_resolution_multiplier", info.fog_resolution_multiplier},
            {"particle_kelvin_measured", info.particle_kelvin_measured},
            {"particle_min_kelvin", info.particle_min_kelvin},
            {"particle_max_kelvin", info.particle_max_kelvin},
            {"surface_offset_voxels", info.surface_offset_voxels},
            {"pore_amount", info.pore_amount},
            {"pore_scale", info.pore_scale},
            {"pore_detail", info.pore_detail},
            {"coord_space", info.coord_space == 1 ? "domain"
                          : info.coord_space == 2 ? "world" : "material"},
            {"uvw_available", info.uvw_available},
            {"uvw_dim", json::array({info.uvw_dim[0], info.uvw_dim[1], info.uvw_dim[2]})},
            {"uvw_origin", json::array({info.uvw_origin[0], info.uvw_origin[1],
                                        info.uvw_origin[2]})},
            {"uvw_voxel", info.uvw_voxel},
            {"uvw_refresh_period", info.uvw_refresh_period},
            {"substances", substanceCountsToJson(info.substances)},
            {"substance_materials", substanceBindingsToJson(info.substance_materials)}, {"views", fluidViewsToJson(info.views)}, {"views_measured", info.views_measured}, {"label_routes", labelRoutesToJson(info.label_routes)}, {"hidden_particles", info.hidden_particles}, {"max_particles", info.max_particles}, {"max_auto_resolution", info.max_auto_resolution},
                {"particle_labels", fluidLabelsToJson(info.particle_labels)},
            {"uvw_drift", info.uvw_drift},
            // Measured on the last simulated step, not derived from the
            // binding: parcels-with-zero-cells is the reading that says
            // "the chunk is thinner than the voxel size".
            {"solid_phase_particles", info.solid_phase_particles},
            {"solid_phase_cells", info.solid_phase_cells},
            {"sealed_pockets", info.sealed_pockets},
            {"sealed_pocket_cells", info.sealed_pocket_cells},
            {"sealed_pockets_measured", info.sealed_pockets_measured},
            {"interior_fluid_cells", info.interior_fluid_cells},
            {"reseed_added_particles", info.reseed_added_particles},
            {"reseed_removed_particles", info.reseed_removed_particles},
            {"solid_phase", info.solid_phase_enabled},
            {"solid_phase_fill", info.solid_phase_fill},
            {"uvw_particles", info.uvw_particles},
            {"enabled", info.enabled},
            {"visible", info.visible}};
}

// "code" names the kind of failure and "field" the parameter at fault, when a dispatcher knows them.
json errorResponse(const json& result) {
    json response{{"error", result["__error"]}};
    for (const char* key : {"code", "field"})
        if (result.contains(key) && result[key].is_string()) response[key] = result[key];
    return response;
}

// One place for every edit: a handler that forgets to mark the project loses the
// "save changes?" prompt and silences autosave, with no other symptom.
void markProjectEdited(const std::string& method) {
    if (rtipc_security::editsProject(method)) ProjectManager::getInstance().markModified();
}

json dispatchMethod(const std::string& method, const json& params) {
    if (!rtipc_product::supportsMethod(method)) {
        return json{{"__error", "unsupported_in_player: " + method}};
    }
    // ★ Before ANY handler: a null, wrong-typed or missing parameter reaching a
    // get<T>()/at() aborts the process in this build (JSON_NOEXCEPTION). The
    // check kinds come from the generated descriptor table; batch children
    // re-enter here, so they are checked too.
    {
        std::string param_error;
        if (!rtipc_validation::checkParams(method, params, param_error))
            return json{{"__error", param_error}};
    }
    json uv_result;
    if (dispatchUvIpc(method, params,
            [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
            uv_result)) return uv_result;
    json upscale_result;
    if (dispatchUpscaleIpc(method, params,
            [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
            upscale_result)) return upscale_result;
    json realtime_denoiser_result;
    if (dispatchRealtimeDenoiserIpc(method, params,
            [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
            realtime_denoiser_result)) return realtime_denoiser_result;
    json restir_gi_result;
    if (dispatchRestirGiIpc(method, params,
            [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
            restir_gi_result)) return restir_gi_result;
    json volume_material_result;
    if (dispatchVolumeMaterialIpc(method, params,
            [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
            volume_material_result)) return volume_material_result;
    json object_substance_result;
    if (dispatchObjectSubstanceIpc(method, params,
        [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
        object_substance_result)) return object_substance_result;
    json audio_result;
    if (dispatchAudioIpc(method, params,
            [](RtIpcTemplateQuery q) { return enqueueQuery(std::move(q)); }, audio_result)) {
        return audio_result;
    }
    json lens_weather_result;
    if (dispatchLensWeatherIpc(method, params,
        [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
        lens_weather_result)) return lens_weather_result;
    json weather_effects_result;
    if (dispatchWeatherEffectsIpc(method, params,
        [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
        weather_effects_result)) return weather_effects_result;
    json clip_binding_result;
    if (dispatchClipBindingIpc(method, params, [](RtIpcTemplateQuery q) { return enqueueQuery(std::move(q)); }, clip_binding_result)) return clip_binding_result;
    json rig_result;
    if (dispatchRigIpc(method, params, [](RtIpcTemplateQuery q) { return enqueueQuery(std::move(q)); }, rig_result)) return rig_result;
    nlohmann::json track_result;
    if (dispatchGroundTracksIpc(method, params, [](RtIpcTemplateQuery q) { return enqueueQuery(std::move(q)); }, track_result)) return track_result;
    nlohmann::json control_result;
    if (dispatchControlIpc(method, params, [](RtIpcTemplateQuery q) { return enqueueQuery(std::move(q)); }, control_result)) return control_result;
    nlohmann::json mech_result;
    if (dispatchMechIpc(method, params, [](RtIpcTemplateQuery q) { return enqueueQuery(std::move(q)); }, mech_result)) return mech_result;
    json rayfusion_result;
    if (dispatchRayFusionIpc(method, params, [](RtIpcTemplateQuery q) { return enqueueQuery(std::move(q)); }, rayfusion_result)) return rayfusion_result;
    json mesh_tool_result;
    if (dispatchMeshToolMethod(method, params, mesh_tool_result)) return mesh_tool_result;
    if (method.rfind("mesh.shapes.", 0) == 0) {
        return enqueueQuery([method, params](UIContext&) {
            json result;
            if (!dispatchMeshShapesIpc(method, params, result)) {
                return json{{"__error", "unknown mesh shape operation"}};
            }
            return result;
        });
    }
    // Polygon editing (mesh.edit.* selection + the extrude/inset/bevel/loop
    // cut/dissolve/weld operators) runs through enqueueQuery so the frame loop
    // owns the topology change, unlike the read-only tool catalogue above.
    json mesh_edit_result;
    nlohmann::json phase_grid_result;
    if (dispatchSimProbeIpc(method, params,
        [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
        phase_grid_result)) return phase_grid_result;
    if (dispatchSimRuntimeIpc(method, params,
        [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
        phase_grid_result)) return phase_grid_result;
    if (dispatchSimOutcomeIpc(method, params,
        [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
        phase_grid_result)) return phase_grid_result;
    if (dispatchSimulationTransportIpc(method, params,
        [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
        phase_grid_result)) return phase_grid_result;
    if (dispatchMatterLanesIpc(method, params,
        [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
        phase_grid_result)) return phase_grid_result;
    if (dispatchMatterModelIpc(method, params,
        [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
        phase_grid_result)) return phase_grid_result;
    if (dispatchPhaseGridIpc(method, params,
        [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
        phase_grid_result)) return phase_grid_result;
    if (dispatchMeshEditIpc(method, params, [](RtIpcTemplateQuery q) { return enqueueQuery(std::move(q)); }, mesh_edit_result)) return mesh_edit_result;

    json post_result;
    if (dispatchViewportCutoutIpc(method, params, [](RtIpcTemplateQuery q) { return enqueueQuery(std::move(q)); }, post_result)) return post_result;
    if (dispatchPostExposureIpc(method, params, [](RtIpcTemplateQuery q) { return enqueueQuery(std::move(q)); }, post_result)) return post_result;
    json template_result;
    if (dispatchTemplateIpc(
            method, params,
            [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
            template_result)) return template_result;

    json agent_result;
    if (dispatchAgentMethod(
            method, params,
            [](RtIpcTemplateQuery query) { return enqueueQuery(std::move(query)); },
            agent_result)) return agent_result;

    auto auditEventJson = [](const rtipc_audit::Event& event) {
        return json{{"sequence", event.sequence}, {"timestamp", event.timestamp},
                    {"connection_id", event.connection_id}, {"token_id", event.token_id},
                    {"peer_address", event.peer_address}, {"method", event.method},
                    {"allowed", event.allowed}, {"outcome", event.outcome},
                    {"duration_us", event.duration_us},
                    {"bytes_received", event.bytes_received}, {"bytes_sent", event.bytes_sent}};
    };
    if (method == "ipc.admin.audit.list") {
        json result = json::array();
        for (const auto& event : rtipc_audit::recent(
                 static_cast<size_t>((std::max)(1, (std::min)(params.value("maximum", 256), 2048)))))
            result.push_back(auditEventJson(event));
        return result;
    }
    if (method == "ipc.admin.audit.clear") {
        rtipc_audit::clear(); return json(true);
    }
    if (method == "ipc.admin.audit.export") {
        std::string error;
        return rtipc_audit::exportJsonl(requireString(params, "filepath"), error)
            ? json(true) : json{{"__error", error}};
    }
    auto sessionInfoJson = [](const rtipc_session::SessionInfo& session) {
        return json{{"connection_id", session.connection_id}, {"transport", session.transport},
                    {"peer_address", session.peer_address}, {"peer_port", session.peer_port},
                    {"tls_version", session.tls_version}, {"tls_cipher", session.tls_cipher},
                    {"token_id", session.token_id}, {"connected_at", session.connected_at},
                    {"last_activity_at", session.last_activity_at},
                    {"request_count", session.request_count}, {"error_count", session.error_count},
                    {"bytes_received", session.bytes_received}, {"bytes_sent", session.bytes_sent},
                    {"active", session.active},
                    {"disconnect_requested", session.disconnect_requested}};
    };
    if (method == "ipc.admin.sessions.list") {
        json result = json::array();
        for (const auto& session : rtipc_session::listSessions(params.value("include_closed", false)))
            result.push_back(sessionInfoJson(session));
        return result;
    }
    if (method == "ipc.admin.sessions.get") {
        rtipc_session::SessionInfo session;
        if (!rtipc_session::getSession(requireString(params, "connection_id"), session))
            return json{{"__error", "session not found"}};
        return sessionInfoJson(session);
    }
    if (method == "ipc.admin.sessions.disconnect")
        return rtipc::disconnectSession(requireString(params, "connection_id"))
            ? json(true) : json{{"__error", "active session not found"}};
    if (method == "ipc.admin.sessions.disconnect_all")
        return json(rtipc::disconnectAllSessions());
    auto tokenInfoJson = [](const rtipc::TokenInfo& token) {
        return json{{"id", token.id}, {"display_name", token.display_name},
                    {"capabilities", token.capabilities}, {"created_at", token.created_at},
                    {"expires_at", token.expires_at}, {"last_used_at", token.last_used_at},
                    {"revoked", token.revoked}, {"allowed_cidrs", token.allowed_cidrs}};
    };
    if (method == "ipc.admin.tokens.list") {
        return enqueueQuery([tokenInfoJson](UIContext&) {
            json result = json::array();
            for (const auto& token : rtipc::listTokens()) result.push_back(tokenInfoJson(token));
            return result;
        });
    }
    if (method == "ipc.admin.tokens.create") {
        const std::string name = requireString(params, "display_name");
        const int capabilities = requireInt(params, "capabilities");
        const int64_t expires = params.value("expires_at", int64_t{0});
        const auto allowed_cidrs = params.value("allowed_cidrs", std::vector<std::string>{});
        return enqueueQuery([name, capabilities, expires, allowed_cidrs, tokenInfoJson](UIContext&) {
            rtipc::TokenInfo token; std::string raw, error;
            if (!rtipc::createToken(name, static_cast<uint32_t>(capabilities), allowed_cidrs, expires,
                                    token, raw, error)) return json{{"__error", error}};
            return json{{"token", tokenInfoJson(token)}, {"raw_token", raw}};
        });
    }
    if (method == "ipc.admin.tokens.revoke") {
        const std::string id = requireString(params, "token_id");
        return enqueueQuery([id](UIContext&) {
            std::string error;
            return rtipc::revokeToken(id, error) ? json(true) : json{{"__error", error}};
        });
    }
    if (method == "ipc.admin.tokens.update") {
        const std::string id = requireString(params, "token_id");
        const int capabilities = requireInt(params, "capabilities");
        const int64_t expires = params.value("expires_at", int64_t{0});
        const auto cidrs = params.value("allowed_cidrs", std::vector<std::string>{});
        std::string error;
        return rtipc::updateToken(id, static_cast<uint32_t>(capabilities), cidrs, expires, error)
            ? json(true) : json{{"__error", error}};
    }
    if (method == "ipc.admin.tokens.rotate") {
        const std::string id = requireString(params, "token_id");
        return enqueueQuery([id, tokenInfoJson](UIContext&) {
            rtipc::TokenInfo token; std::string raw, error;
            if (!rtipc::rotateToken(id, token, raw, error)) return json{{"__error", error}};
            return json{{"token", tokenInfoJson(token)}, {"raw_token", raw}};
        });
    }
    if (method == "batch") {
        if (!params.contains("calls") || !params["calls"].is_array())
            throw std::runtime_error("batch requires a calls array");
        const json calls = params["calls"];
        const bool includeTransaction = params.value("include_transaction", false);
        const auto aiTitle = params.value("ai_title", std::string{});
        if (params.contains("version") && params["version"] != 1) {
#ifndef RT_PLAYER
            if (params["version"].is_number_integer() && params["version"] == 2) {
                return enqueueQuery([calls, includeTransaction, aiTitle](UIContext&) {
                    json result;
                    const auto status = rtapi::runAtomicBatch(calls, result, includeTransaction, aiTitle);
                    return status.ok ? std::move(result) : json{{"__error", status.error}};
                });
            }
#endif
            throw std::runtime_error("unsupported batch version");
        }
        if (includeTransaction || !aiTitle.empty())
            throw std::runtime_error("include_transaction and ai_title require batch version 2");
        if (calls.empty() || calls.size() > 64)
            throw std::runtime_error("batch must contain between 1 and 64 calls");
        return enqueueQuery([calls](UIContext& ctx) {
            struct InlineScope {
                explicit InlineScope(UIContext& value) { g_inline_dispatch_context = &value; }
                ~InlineScope() { g_inline_dispatch_context = nullptr; }
            } scope(ctx);
            json output = json::array();
            for (const auto& call : calls) {
                if (!call.is_object() || !call.contains("method") || !call["method"].is_string()) {
                    output.push_back(json{{"error", "invalid batch call"}}); continue;
                }
                const std::string child_method = call["method"].get<std::string>();
                if (child_method == "batch") {
                    output.push_back(json{{"error", "nested batch is not allowed"}}); continue;
                }
                json child_params = call.value("params", json::object());
                if (!child_params.is_object()) {
                    output.push_back(json{{"error", "batch call params must be an object"}}); continue;
                }
                try {
                    json result = dispatchMethod(child_method, child_params);
                    if (result.is_object() && result.contains("__error"))
                        output.push_back(errorResponse(result));
                    else {
                        markProjectEdited(child_method);
                        output.push_back(json{{"result", result}});
                    }
                } catch (const std::exception& e) {
                    output.push_back(json{{"error", e.what()}});
                }
            }
            return output;
        });
    }

    // ── 2D spline authoring (shared rtapi core) ────────────────────────
    if (method == "spline.list") {
        return enqueueQuery([](UIContext&) {
            std::vector<rtapi::SplineInfo> infos;
            const auto r = rtapi::listSplines(infos);
            if (!r.ok) return json{{"__error", r.error}};
            json result = json::array();
            for (const auto& info : infos) {
                result.push_back({{"name", info.name}, {"curve_type", info.curve_type},
                                  {"plane", info.plane}, {"closed", info.closed},
                                  {"point_count", info.point_count}});
            }
            return result;
        });
    }
    if (method == "spline.create") {
        const std::string primitive = params.value("primitive", std::string("open_line"));
        const std::string name = params.value("name", std::string("Spline"));
        const std::string plane = params.value("plane", std::string("xy"));
        return enqueueQuery([primitive, name, plane](UIContext&) {
            std::string created;
            const auto result = rtapi::createSpline(primitive, name, plane, created);
            return result.ok ? json(created) : json{{"__error", result.error}};
        });
    }
    if (method == "spline.get") {
        const std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            std::string payload;
            const auto r = rtapi::getSpline(name, payload);
            if (!r.ok) return json{{"__error", r.error}};
            return json::parse(payload);
        });
    }
    if (method == "spline.set") {
        const std::string name = requireString(params, "name");
        if (!params.contains("spline")) return json{{"__error", "spline payload is required"}};
        const std::string payload = params["spline"].dump();
        return enqueueQuery([name, payload](UIContext&) {
            const auto r = rtapi::setSpline(name, payload);
            return r.ok ? json(true) : json{{"__error", r.error}};
        });
    }
    if (method == "spline.insert_point") {
        const std::string name = requireString(params, "name");
        const int segment = requireInt(params, "segment");
        const float t = params.value("t", 0.5f);
        return enqueueQuery([name, segment, t](UIContext&) {
            int index = -1;
            const auto r = rtapi::insertSplinePoint(name, segment, t, index);
            return r.ok ? json{{"index", index}} : json{{"__error", r.error}};
        });
    }
    if (method == "spline.subdivide") {
        const std::string name = requireString(params, "name");
        const auto segments = params.value("segments", std::vector<int>{});
        const int cuts = params.value("cuts", 1);
        return enqueueQuery([name, segments, cuts](UIContext&) {
            int index = -1;
            const auto r = rtapi::subdivideSpline(name, segments, cuts, index);
            return r.ok ? json{{"last_index", index}} : json{{"__error", r.error}};
        });
    }
    if (method == "spline.extrude") {
        const std::string name = requireString(params, "name");
        const int endpoint = requireInt(params, "endpoint");
        if (!params.contains("position") || !params["position"].is_array() || params["position"].size() != 3)
            return json{{"__error", "position must be a three-component array"}};
        const Vec3 position(params["position"][0].get<float>(), params["position"][1].get<float>(),
                            params["position"][2].get<float>());
        return enqueueQuery([name, endpoint, position](UIContext&) {
            int index = -1;
            const auto r = rtapi::extrudeSplineEndpoint(name, endpoint, position, index);
            return r.ok ? json{{"index", index}} : json{{"__error", r.error}};
        });
    }
    if (method == "spline.append_point") {
        const std::string name = requireString(params, "name");
        if (!params.contains("position") || !params["position"].is_array() || params["position"].size() != 3)
            return json{{"__error", "position must be a three-component array"}};
        const Vec3 position(params["position"][0].get<float>(), params["position"][1].get<float>(),
                            params["position"][2].get<float>());
        return enqueueQuery([name, position](UIContext&) {
            int index = -1;
            const auto r = rtapi::appendSplinePoint(name, position, index);
            return r.ok ? json{{"index", index}} : json{{"__error", r.error}};
        });
    }
    if (method == "scene.raycast") {
        if (!params.contains("origin") || !params["origin"].is_array() || params["origin"].size() != 3)
            return json{{"__error", "origin must be a three-component array"}};
        if (!params.contains("direction") || !params["direction"].is_array() || params["direction"].size() != 3)
            return json{{"__error", "direction must be a three-component array"}};
        const Vec3 origin(params["origin"][0].get<float>(), params["origin"][1].get<float>(),
                          params["origin"][2].get<float>());
        const Vec3 direction(params["direction"][0].get<float>(), params["direction"][1].get<float>(),
                             params["direction"][2].get<float>());
        const std::string filter = params.value("filter", std::string("mesh_and_terrain"));
        return enqueueQuery([origin, direction, filter](UIContext&) {
            rtapi::RaycastHit hit;
            const auto r = rtapi::raycastScene(origin, direction, filter, hit);
            if (!r.ok) return json{{"__error", r.error}};
            return json{
                {"hit", hit.hit},
                {"kind", hit.kind},
                {"object", hit.object},
                {"position", {hit.position.x, hit.position.y, hit.position.z}},
                {"normal", {hit.normal.x, hit.normal.y, hit.normal.z}},
                {"distance", hit.distance}
            };
        });
    }
    if (method == "terrain.road.list_profiles") {
        return enqueueQuery([](UIContext&) {
            std::vector<rtapi::RoadProfileInfo> profiles;
            const auto r = rtapi::listRoadProfiles(profiles);
            if (!r.ok) return json{{"__error", r.error}};
            json rows = json::array();
            for (const auto& p : profiles) {
                json row = roadCarveValuesToJson(p.carve);
                row["id"] = p.id;
                row["display_name"] = p.display_name;
                rows.push_back(std::move(row));
            }
            return rows;
        });
    }
    if (method == "terrain.road.assign_profile") {
        const std::string spline = requireString(params, "spline");
        const std::string profile = requireString(params, "profile");
        return enqueueResult([spline, profile](UIContext&) {
            return rtapi::assignRoadProfile(spline, profile);
        });
    }
    if (method == "terrain.road.clear_profile") {
        const std::string spline = requireString(params, "spline");
        return enqueueResult([spline](UIContext&) { return rtapi::clearRoadProfile(spline); });
    }
    if (method == "terrain.road.get_assignment") {
        const std::string spline = requireString(params, "spline");
        return enqueueQuery([spline](UIContext&) {
            rtapi::RoadAssignmentInfo info;
            const auto r = rtapi::getRoadAssignment(spline, info);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"spline_object", info.spline_object},
                        {"profile_id", info.profile_id},
                        {"crossing_mode", info.crossing_mode},
                        {"enabled", info.enabled},
                        {"has_override", info.has_override},
                        {"curve_exists", info.curve_exists},
                        {"effective", roadCarveValuesToJson(info.effective)}};
        });
    }
    if (method == "terrain.road.list_assignments") {
        return enqueueQuery([](UIContext&) {
            std::vector<rtapi::RoadAssignmentInfo> rows;
            const auto r = rtapi::listRoadAssignments(rows);
            if (!r.ok) return json{{"__error", r.error}};
            json out = json::array();
            for (const auto& info : rows) {
                out.push_back({{"spline_object", info.spline_object},
                               {"profile_id", info.profile_id},
                               {"crossing_mode", info.crossing_mode},
                               {"enabled", info.enabled},
                               {"has_override", info.has_override},
                               {"curve_exists", info.curve_exists},
                               {"effective", roadCarveValuesToJson(info.effective)}});
            }
            return out;
        });
    }
    if (method == "terrain.road.set_crossing_mode") {
        const std::string spline = requireString(params, "spline");
        const std::string mode = requireString(params, "mode");
        return enqueueResult([spline, mode](UIContext&) {
            return rtapi::setRoadCrossingMode(spline, mode);
        });
    }
    if (method == "terrain.road.set_enabled") {
        const std::string spline = requireString(params, "spline");
        const bool enabled = params.value("enabled", true);
        return enqueueResult([spline, enabled](UIContext&) {
            return rtapi::setRoadEnabled(spline, enabled);
        });
    }
    if (method == "terrain.road.set_carve_override") {
        const std::string spline = requireString(params, "spline");
        // Partial by design: the base is what the assignment solves with TODAY,
        // so "widen this one segment" is one call. An empty call is REFUSED - a
        // mistyped key would otherwise pin the current values and report success,
        // which reads back as a write that landed and did nothing.
        static const char* const kFields[] = {
            "road_width", "shoulder_width", "grading_falloff", "foliage_margin",
            "max_grade_percent", "elevation_offset", "max_cut_meters",
            "max_fill_meters", "crown_meters", "ditch_width", "ditch_depth",
            "use_point_width"};
        bool anyField = false;
        for (const char* field : kFields) {
            if (params.contains(field)) { anyField = true; break; }
        }
        if (!anyField) {
            return json{{"__error", "set_carve_override needs at least one of: "
                                    "road_width, shoulder_width, grading_falloff, "
                                    "foliage_margin, max_grade_percent, elevation_offset, "
                                    "max_cut_meters, max_fill_meters, crown_meters, "
                                    "ditch_width, ditch_depth, use_point_width"}};
        }
        const json fields = params;
        return enqueueQuery([spline, fields](UIContext&) -> json {
            rtapi::RoadAssignmentInfo info;
            const auto read = rtapi::getRoadAssignment(spline, info);
            if (!read.ok) return json{{"__error", read.error}};
            rtapi::RoadCarveValues values = info.effective;
            values.road_width = optionalFloat(fields, "road_width", values.road_width);
            values.shoulder_width = optionalFloat(fields, "shoulder_width", values.shoulder_width);
            values.grading_falloff =
                optionalFloat(fields, "grading_falloff", values.grading_falloff);
            values.foliage_margin = optionalFloat(fields, "foliage_margin", values.foliage_margin);
            values.max_grade_percent =
                optionalFloat(fields, "max_grade_percent", values.max_grade_percent);
            values.elevation_offset =
                optionalFloat(fields, "elevation_offset", values.elevation_offset);
            values.max_cut_meters = optionalFloat(fields, "max_cut_meters", values.max_cut_meters);
            values.max_fill_meters =
                optionalFloat(fields, "max_fill_meters", values.max_fill_meters);
            values.crown_meters = optionalFloat(fields, "crown_meters", values.crown_meters);
            values.ditch_width = optionalFloat(fields, "ditch_width", values.ditch_width);
            values.ditch_depth = optionalFloat(fields, "ditch_depth", values.ditch_depth);
            values.use_point_width =
                optionalBool(fields, "use_point_width", values.use_point_width);
            const auto write = rtapi::setRoadCarveOverride(spline, values);
            if (!write.ok) return json{{"__error", write.error}};
            // Echo what was stored: the caller sees the merged result rather than
            // assuming the fields it did not send kept the value it imagined.
            return roadCarveValuesToJson(values);
        });
    }
    if (method == "terrain.road.clear_carve_override") {
        const std::string spline = requireString(params, "spline");
        return enqueueResult([spline](UIContext&) {
            return rtapi::clearRoadCarveOverride(spline);
        });
    }
    if (method == "terrain.road.get_route") {
        const std::string spline = requireString(params, "spline");
        const int maxSamples = params.value("max_samples", 0);
        return enqueueQuery([spline, maxSamples](UIContext&) {
            rtapi::RoadRouteInfo info;
            const auto r = rtapi::getRoadRoute(spline, maxSamples, info);
            if (!r.ok) return json{{"__error", r.error}};
            json samples = json::array();
            for (const auto& sample : info.samples) {
                samples.push_back({{"x", sample.x},
                                   {"z", sample.z},
                                   {"height_meters", sample.height_meters},
                                   {"ground_meters", sample.ground_meters},
                                   {"distance_meters", sample.distance_meters},
                                   {"crossing", sample.crossing}});
            }
            return json{{"spline_object", info.spline_object},
                        {"terrain", info.terrain},
                        {"sample_count", info.sample_count},
                        {"bridge_samples", info.bridge_samples},
                        {"ford_samples", info.ford_samples},
                        {"tunnel_samples", info.tunnel_samples},
                        {"length_meters", info.length_meters},
                        {"peak_cut_meters", info.peak_cut_meters},
                        {"peak_fill_meters", info.peak_fill_meters},
                        {"revision", info.revision},
                        {"crossing_diagnostic", info.crossing_diagnostic},
                        {"samples", std::move(samples)}};
        });
    }
    if (method == "terrain.road.build_mesh") {
        const std::string spline = requireString(params, "spline");
        rtapi::RoadMeshOptions options;
        options.object = params.value("object", std::string());
        options.include_shoulder = params.value("include_shoulder", true);
        options.surface_offset = optionalFloat(params, "surface_offset", options.surface_offset);
        options.uv_meters_per_tile =
            optionalFloat(params, "uv_meters_per_tile", options.uv_meters_per_tile);
        options.skip_tunnels = params.value("skip_tunnels", true);
        return enqueueQuery([spline, options](UIContext&) {
            rtapi::RoadMeshInfo info;
            const auto r = rtapi::buildRoadMesh(spline, options, info);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"object", info.object_name},
                        {"vertex_count", info.vertex_count},
                        {"triangle_count", info.triangle_count},
                        {"span_count", info.span_count},
                        {"length_meters", info.length_meters},
                        {"replaced_existing", info.replaced_existing}};
        });
    }
    if (method == "terrain.road.clear_mesh") {
        const std::string spline = requireString(params, "spline");
        return enqueueResult([spline](UIContext&) { return rtapi::clearRoadMesh(spline); });
    }
    if (method == "terrain.road.get_diagnostics") {
        return enqueueQuery([](UIContext&) {
            rtapi::RoadDiagnostics diagnostics;
            const auto r = rtapi::getRoadDiagnostics(diagnostics);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"assignment_count", diagnostics.assignment_count},
                        {"enabled_count", diagnostics.enabled_count},
                        {"dangling", diagnostics.dangling},
                        {"unknown_profiles", diagnostics.unknown_profiles}};
        });
    }
    if (method == "spline.keyframe.insert") {
        const std::string name = requireString(params, "name");
        const int frame = requireInt(params, "frame");
        const bool objectTransform = params.value("object_transform", true);
        const bool points = params.value("points", true);
        return enqueueResult([name, frame, objectTransform, points](UIContext&) {
            return rtapi::insertSplineKeyframe(name, frame, objectTransform, points);
        });
    }
    if (method == "spline.keyframe.remove") {
        const std::string name = requireString(params, "name");
        const int frame = requireInt(params, "frame");
        const bool objectTransform = params.value("object_transform", true);
        const bool points = params.value("points", true);
        return enqueueResult([name, frame, objectTransform, points](UIContext&) {
            return rtapi::removeSplineKeyframe(name, frame, objectTransform, points);
        });
    }
    if (method == "spline.keyframe.list") {
        const std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            std::vector<rtapi::SplineKeyInfo> keys;
            const auto result = rtapi::listSplineKeyframes(name, keys);
            if (!result.ok) return json{{"__error", result.error}};
            json output = json::array();
            for (const auto& key : keys) {
                output.push_back({{"frame", key.frame},
                                  {"object_transform", key.has_object_transform},
                                  {"points", key.has_points},
                                  {"point_count", key.point_count}});
            }
            return output;
        });
    }
    if (method == "spline.animation.self_test") {
        return enqueueQuery([](UIContext&) {
            std::string details;
            const auto result = rtapi::splineAnimationSelfTest(details);
            return result.ok ? json{{"ok", true}, {"details", details}}
                             : json{{"__error", result.error}, {"details", details}};
        });
    }
    if (method == "spline.skin.create") {
        const std::string spline = requireString(params, "spline");
        const std::string output = params.value("output", std::string());
        const float radius = params.value("radius", 0.1f);
        const int pathSamples = params.value("path_samples", 48);
        const int radialSegments = params.value("radial_segments", 12);
        const bool capStart = params.value("cap_start", true);
        const bool capEnd = params.value("cap_end", true);
        const bool pointRadius = params.value("use_point_radius", true);
        rtapi::SplineSkinSettings settings;
        settings.custom_profile = params.value("custom_profile", std::string());
        settings.radius = radius; settings.path_samples = pathSamples;
        settings.radial_segments = radialSegments; settings.cap_start = capStart;
        settings.cap_end = capEnd; settings.use_point_radius = pointRadius;
        settings.taper_start = params.value("taper_start", 1.0f);
        settings.taper_end = params.value("taper_end", 1.0f);
        settings.taper_falloff = params.value("taper_falloff", 1.0f);
        settings.twist_start_degrees = params.value("twist_start_degrees", 0.0f);
        settings.twist_end_degrees = params.value("twist_end_degrees", 0.0f);
        settings.wave_amplitude = params.value("wave_amplitude", 0.0f);
        settings.wave_cycles = params.value("wave_cycles", 1.0f);
        settings.wave_phase_degrees = params.value("wave_phase_degrees", 0.0f);
        settings.wave_noise = params.value("wave_noise", 0.0f);
        settings.wave_seed = params.value("wave_seed", 0);
        settings.wave_axis = params.value("wave_axis", 1);
        return enqueueQuery([spline, output, settings](UIContext&) {
            rtapi::SplineSkinInfo info;
            const auto result = rtapi::createSplineSkinAdvanced(spline, output, settings, info);
            if (!result.ok) return json{{"__error", result.error}};
            return json{{"object_name", info.object_name},
                        {"source_node", info.source_node}, {"profile_node", info.profile_node},
                        {"taper_node", info.taper_node},
                        {"twist_node", info.twist_node}, {"wave_node", info.wave_node},
                        {"skin_node", info.skin_node},
                        {"output_node", info.output_node}, {"vertex_count", info.vertex_count},
                        {"triangle_count", info.triangle_count}};
        });
    }
    if (method == "spline.skin.finalize") {
        const std::string spline = requireString(params, "spline");
        return enqueueQuery([spline](UIContext&) {
            rtapi::SplineSkinInfo info;
            const auto result = rtapi::finalizeSplineSkinPreview(spline, info);
            return result.ok
                ? json{{"object_name", info.object_name}, {"vertex_count", info.vertex_count},
                       {"triangle_count", info.triangle_count}}
                : json{{"__error", result.error}};
        });
    }
    if (method == "spline.skin.clear") {
        const std::string spline = requireString(params, "spline");
        return enqueueResult([spline](UIContext&) {
            return rtapi::clearSplineSkinPreview(spline);
        });
    }
    // ── Fixed-topology geometry deformation cache ─────────────────────────
    auto geometryCacheJson = [](const rtapi::GeometryCacheInfo& info) {
        return json{{"object_name", info.object_name},
                    {"start_frame", info.start_frame}, {"end_frame", info.end_frame},
                    {"frame_step", info.frame_step}, {"vertex_count", info.vertex_count},
                    {"sample_count", info.sample_count}, {"memory_bytes", info.memory_bytes},
                    {"enabled", info.enabled}, {"topology_valid", info.topology_valid},
                    {"source_stale", info.source_stale}};
    };
    if (method == "geometry_cache.bake") {
        const std::string name = requireString(params, "object_name");
        const int start = requireInt(params, "start_frame");
        const int end = requireInt(params, "end_frame");
        const int step = params.value("frame_step", 1);
        return enqueueQuery([name, start, end, step, geometryCacheJson](UIContext&) {
            rtapi::GeometryCacheInfo info;
            const auto result = rtapi::bakeGeometryCache(name, start, end, step, info);
            return result.ok ? geometryCacheJson(info) : json{{"__error", result.error}};
        });
    }
    if (method == "geometry_cache.status") {
        const std::string name = requireString(params, "object_name");
        return enqueueQuery([name, geometryCacheJson](UIContext&) {
            rtapi::GeometryCacheInfo info;
            const auto result = rtapi::getGeometryCacheInfo(name, info);
            return result.ok ? geometryCacheJson(info) : json{{"__error", result.error}};
        });
    }
    if (method == "geometry_cache.set_enabled") {
        const std::string name = requireString(params, "object_name");
        const bool enabled = requireBool(params, "enabled");
        return enqueueResult([name, enabled](UIContext&) {
            return rtapi::setGeometryCacheEnabled(name, enabled);
        });
    }
    if (method == "geometry_cache.clear") {
        const std::string name = requireString(params, "object_name");
        return enqueueResult([name](UIContext&) { return rtapi::clearGeometryCache(name); });
    }
    if (method == "geometry_cache.self_test") {
        return enqueueQuery([](UIContext&) {
            std::string details;
            const auto result = rtapi::geometryCacheSelfTest(details);
            return result.ok ? json{{"ok", true}, {"details", details}}
                             : json{{"__error", result.error}, {"details", details}};
        });
    }
    // ── Version ─────────────────────────────────────────────────────────
    if (method == "version") {
        return enqueueQuery([](UIContext&) {
            rtapi::Version v = rtapi::version();
            return json(std::to_string(v.major) + "." +
                        std::to_string(v.minor) + "." +
                        std::to_string(v.patch));
        });
    }


    // ── Scene queries ───────────────────────────────────────────────────
    if (method == "scene.pick_gpu") {
        const float u = requireFloat(params, "u");
        const float v = requireFloat(params, "v");
        return enqueueQuery([u, v](UIContext&) {
            rtapi::GpuPickResult g;
            rtapi::Result r = rtapi::pickObjectGpu(u, v, g);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"ok", g.ok},
                        {"hit", g.hit},
                        {"object", g.object},
                        {"instance_index", g.instance_index},
                        {"mesh_key", g.mesh_key},
                        {"reason", g.reason},
                        {"gpu_ms", g.gpu_ms}};
        });
    }
    if (method == "scene.pick_ray") {
        // u,v NORMALIZE ekran koordinati [0,1], v YUKARI dogru -- piksel degil.
        // Piksel gondermek cagirani viewport'un o anki cozunurlugunu bilmeye
        // zorlardi ve yanlis cozunurlukle gonderilen bir piksel tam olarak
        // teshis etmeye calistigimiz belirtiyi (yanlis obje) uretirdi.
        const float u = requireFloat(params, "u");
        const float v = requireFloat(params, "v");
        return enqueueQuery([u, v](UIContext&) {
            rtapi::PickDiagnostics d;
            rtapi::Result r = rtapi::pickRayDiagnostics(u, v, d);
            if (!r.ok) return json{{"__error", r.error}};
            return json{
                {"viewport_ray_dir", {d.viewport_ray_dir[0], d.viewport_ray_dir[1], d.viewport_ray_dir[2]}},
                {"render_ray_dir", {d.render_ray_dir[0], d.render_ray_dir[1], d.render_ray_dir[2]}},
                {"ray_divergence_deg", d.ray_divergence_deg},
                {"depth_of_field", d.depth_of_field},
                {"bvh_present", d.bvh_present},
                {"bvh_hit", d.bvh_hit},
                {"bvh_object", d.bvh_object},
                {"bvh_t", d.bvh_t},
                {"linear_hit", d.linear_hit},
                {"linear_object", d.linear_object},
                {"linear_t", d.linear_t},
                {"paths_agree", d.paths_agree},
                {"world_objects", d.world_objects},
                {"shading_mode", d.shading_mode},
                {"interactive_fallback_ray", d.interactive_fallback_ray},
                {"gate_rig_edit_mode", d.gate_rig_edit_mode},
                {"gate_hud_captured", d.gate_hud_captured},
                {"gate_dragging", d.gate_dragging},
                {"gate_blocks_selection", d.gate_blocks_selection},
                {"linear_has_facade", d.linear_has_facade},
                {"linear_has_flat", d.linear_has_flat},
                {"linear_facade_object", d.linear_facade_object},
                {"linear_flat_object", d.linear_flat_object},
                {"linear_handles_agree", d.linear_handles_agree},
                {"linear_hit_index", d.linear_hit_index},
                {"linear_identity_index", d.linear_identity_index},
                {"linear_hit_entry_kind", d.linear_hit_entry_kind},
                {"linear_hit_point", {d.linear_hit_point[0], d.linear_hit_point[1], d.linear_hit_point[2]}}};
        });
    }
    if (method == "scene.list_objects") {
        return enqueueQuery([](UIContext&) {
            return json(rtapi::listObjects());
        });
    }
    if (method == "scene.object_exists") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            return json(rtapi::objectExists(name));
        });
    }
    if (method == "scene.object_info") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            rtapi::ObjectInfo info;
            rtapi::Result r = rtapi::getObjectInfo(name, info);
            if (!r.ok) return json{{"__error", r.error}};
            json out{{"name", info.name},
                     {"triangles", info.triangle_count},
                     {"vertices", info.vertex_count},
                     {"meshes", info.mesh_count},
                     {"has_bounds", info.has_bounds},
                     {"visible", info.visible}};
            if (!info.prefab_source_id.empty()) {
                out["prefab_source_id"] = info.prefab_source_id;
            }
            // ★ Bounds are what lets an automated caller MEASURE an assembly
            // instead of eyeballing a screenshot. They are absent -- not
            // zeroed -- when the object carries no geometry, so "no bounds"
            // never reads as "a point at the origin".
            if (info.has_bounds) {
                const Vec3 size = info.world_max - info.world_min;
                const Vec3 center = (info.world_max + info.world_min) * 0.5f;
                out["local_min"] = vec3ToJson(info.local_min);
                out["local_max"] = vec3ToJson(info.local_max);
                out["world_min"] = vec3ToJson(info.world_min);
                out["world_max"] = vec3ToJson(info.world_max);
                out["world_size"] = vec3ToJson(size);
                out["world_center"] = vec3ToJson(center);
            }
            return out;
        });
    }

    // ── Visibility (outliner eye) ───────────────────────────────────────
    if (method == "scene.set_visible") {
        std::string name = requireString(params, "name");
        const bool visible = requireBool(params, "visible");
        return enqueueResult([name, visible](UIContext&) {
            return rtapi::setObjectVisible(name, visible);
        });
    }
    if (method == "scene.get_visible") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            rtapi::ObjectVisibility v;
            rtapi::Result r = rtapi::getObjectVisibility(name, v);
            if (!r.ok) return json{{"__error", r.error}};
            // -1 = that backend is absent or not Vulkan; there is no read-back,
            // which is not the same as "zero instances".
            return json{{"name", v.name},
                        {"visible", v.visible},
                        {"pending_delete", v.pending_delete},
                        {"entries", v.entries},
                        {"visible_entries", v.visible_entries},
                        {"viewport_raster_instances", v.viewport_raster_instances},
                        {"viewport_raster_visible", v.viewport_raster_visible},
                        {"viewport_rt_instances", v.viewport_rt_instances},
                        {"viewport_rt_visible", v.viewport_rt_visible},
                        {"render_rt_instances", v.render_rt_instances},
                        {"render_rt_visible", v.render_rt_visible},
                        {"render_is_viewport", v.render_is_viewport}};
        });
    }
    // Camera / shadow flags (Backend/ObjectRayVisibility.h). Vulkan RT, raster
    // and RayFusion honour them; OptiX and CPU render the object normally.
    if (method == "scene.set_ray_visibility") {
        std::string name = requireString(params, "name");
        const bool camera = requireBool(params, "camera");
        const bool shadow = requireBool(params, "shadow");
        return enqueueResult([name, camera, shadow](UIContext&) {
            return rtapi::setObjectRayVisibility(name, camera, shadow);
        });
    }
    if (method == "scene.get_ray_visibility") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            rtapi::ObjectRayVisibility v;
            rtapi::Result r = rtapi::getObjectRayVisibility(name, v);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"name", name}, {"camera", v.camera}, {"shadow", v.shadow},
                        {"mask", v.mask}, {"visible", v.visible}};
        });
    }

    // ── Transform ───────────────────────────────────────────────────────
    if (method == "scene.get_transform") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            Matrix4x4 m;
            rtapi::Result r = rtapi::getObjectTransform(name, m);
            if (!r.ok) return json{{"__error", r.error}};
            Vec3 t(0.0f), rot(0.0f), s(1.0f);
            m.decompose(t, rot, s);
            return json{{"matrix", matrixToJson(m)},
                        {"translation", vec3ToJson(t)},
                        {"rotation", vec3ToJson(rot)},
                        {"scale", vec3ToJson(s)}};
        });
    }
    if (method == "scene.get_world_transform") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            Matrix4x4 m;
            bool simulated = false;
            rtapi::Result r = rtapi::getObjectWorldTransform(name, m, &simulated);
            if (!r.ok) return json{{"__error", r.error}};
            Vec3 t(0.0f), rot(0.0f), s(1.0f);
            m.decompose(t, rot, s);
            // ★ `simulated` false means no solver has contributed to this pose,
            // so the numbers are the authored ones. Without it a caller cannot
            // tell "the body did not move" from "nothing is driving this body".
            return json{{"matrix", matrixToJson(m)},
                        {"translation", vec3ToJson(t)},
                        {"rotation", vec3ToJson(rot)},
                        {"scale", vec3ToJson(s)},
                        {"simulated", simulated}};
        });
    }
    if (method == "scene.set_transform") {
        std::string name = requireString(params, "name");
        // Matrix wins when given; otherwise the same component form the script
        // binding takes, so a scene can be authored identically over either
        // channel instead of IPC callers having to compose Euler by hand.
        if (params.contains("matrix")) {
            Matrix4x4 matrix = requireMatrix(params, "matrix");
            return enqueueResult([name, matrix](UIContext&) {
                return rtapi::setObjectTransform(name, matrix);
            });
        }
        const bool has_t = params.contains("translation");
        const bool has_r = params.contains("rotation");
        const bool has_s = params.contains("scale");
        if (!has_t && !has_r && !has_s)
            throw std::runtime_error(
                "scene.set_transform needs 'matrix', or one of "
                "'translation' / 'rotation' / 'scale'");
        const Vec3 in_t = has_t ? requireVec3(params, "translation") : Vec3(0.0f);
        const Vec3 in_r = has_r ? requireVec3(params, "rotation") : Vec3(0.0f);
        const Vec3 in_s = has_s ? requireVec3(params, "scale") : Vec3(1.0f);
        return enqueueResult([=](UIContext&) {
            Matrix4x4 m = Matrix4x4::identity();
            rtapi::Result got = rtapi::getObjectTransform(name, m);
            if (!got.ok) return got;
            if (!has_r && !has_s) {
                m.m[0][3] = in_t.x; m.m[1][3] = in_t.y; m.m[2][3] = in_t.z;
                return rtapi::setObjectTransform(name, m);
            }
            Vec3 t(0.0f), r(0.0f), s(1.0f);
            m.decompose(t, r, s);
            if (has_t) t = in_t;
            if (has_r) r = in_r;
            if (has_s) s = in_s;
            return rtapi::setObjectTransform(name, Matrix4x4::composeTRS(t, r, s));
        });
    }

    // ── Object lifecycle ────────────────────────────────────────────────
    if (method == "scene.delete") {
        std::string name = requireString(params, "name");
        return enqueueResult([name](UIContext&) {
            return rtapi::deleteObject(name);
        });
    }
    if (method == "scene.duplicate") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            std::string newName;
            rtapi::Result r = rtapi::duplicateObject(name, newName);
            if (!r.ok) return json{{"__error", r.error}};
            return json(newName);
        });
    }
    if (method == "scene.rename") {
        std::string name = requireString(params, "name");
        std::string newName = requireString(params, "new_name");
        return enqueueQuery([name, newName](UIContext&) {
            std::string appliedName;
            rtapi::Result r = rtapi::renameObject(name, newName, appliedName);
            if (!r.ok) return json{{"__error", r.error}};
            return json(appliedName);
        });
    }
    if (method == "scene.batch_rename") {
        if (!params.contains("names") || !params["names"].is_array()) {
            throw std::runtime_error("missing or non-array parameter 'names'");
        }
        std::vector<std::string> names;
        for (const auto& item : params["names"]) {
            if (!item.is_string()) {
                throw std::runtime_error("each entry in 'names' must be a string");
            }
            names.push_back(item.get<std::string>());
        }
        Core::BatchRenameOptions opts;
        opts.find_text = params.value("find", std::string{});
        opts.replace_text = params.value("replace", std::string{});
        opts.prefix = params.value("prefix", std::string{});
        opts.suffix = params.value("suffix", std::string{});
        opts.decode_unicode_escapes = params.value("decode_unicode", false);
        opts.add_numbering = params.value("numbering", false);
        opts.number_start = params.value("number_start", 1);
        return enqueueQuery([names, opts](UIContext&) {
            std::vector<Core::BatchRenamePair> pairs;
            rtapi::Result r = rtapi::batchRenameObjects(names, opts, pairs);
            if (!r.ok) return json{{"__error", r.error}};
            json out = json::array();
            for (const auto& p : pairs) {
                out.push_back({{"old_name", p.old_name}, {"new_name", p.new_name}});
            }
            return out;
        });
    }
    if (method == "scene.set_locked") {
        std::string name = requireString(params, "name");
        bool locked = params.value("locked", true);
        return enqueueResult([name, locked](UIContext&) {
            return rtapi::setObjectLocked(name, locked);
        });
    }
    if (method == "scene.solo") {
        std::string name = params.value("name", std::string{});
        return enqueueResult([name](UIContext&) {
            return name.empty() ? rtapi::clearSolo() : rtapi::setSoloObject(name);
        });
    }
#ifndef RT_PLAYER
    if (method == "scene.usd_status") {
        // Answered here: the main loop serves no queue while a scene is loading.
        return json::parse(StudioUsd::status());
    }
#endif
    if (method == "scene.import_model") {
        std::string path = requireString(params, "path");
        return enqueueResult([path](UIContext&) {
            return rtapi::importModel(path);
        });
    }
    if (method == "player.display") {
        return enqueueQuery([](UIContext&) {
            json out;
            const rtapi::Result r = AppRuntime::runtimeDisplayStatus(out);
            if (!r.ok) return json{{"__error", r.error}};
            return out;
        });
    }
    if (method == "player.set_display") {
        // Optional keys, all validated by the Player's display host before any
        // is applied: fullscreen, width, height, render_scale, pacing_hz,
        // continuous, hud, body_overlay, video_card. The value() reads below are what the descriptor
        // generator types each key from, and so what checkParams() rejects
        // before dispatch: a wrong-typed value never reaches the host.
        json patch = json::object();
        for (const char* key : {"fullscreen", "width", "height", "render_scale",
                                "pacing_hz", "continuous", "hud", "body_overlay", "video_card",
                                "render_width", "render_height"}) {
            if (params.contains(key)) patch[key] = params[key];
        }
        (void)params.value("fullscreen", false);
        (void)params.value("width", 0);
        (void)params.value("height", 0);
        (void)params.value("render_scale", 1.0);
        (void)params.value("render_width", 0);
        (void)params.value("render_height", 0);
        (void)params.value("pacing_hz", 60.0);
        (void)params.value("continuous", false);
        (void)params.value("hud", true);
        (void)params.value("body_overlay", false);
        (void)params.value("video_card", false);
        return enqueueQuery([patch](UIContext&) {
            const rtapi::Result r = AppRuntime::setRuntimeDisplay(patch);
            if (!r.ok) return json{{"__error", r.error}};
            json out;
            AppRuntime::runtimeDisplayStatus(out);
            return out;
        });
    }
    if (method == "scene.import_vdb") {
        std::string path = requireString(params, "path");
        const int orientation = params.value("orientation", 0);
        return enqueueQuery([path, orientation](UIContext&) {
            rtapi::VdbImportInfo info;
            const rtapi::Result r = rtapi::importVdbVolume(path, orientation, info);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"name", info.name},
                        {"local_bounds_min", vec3ToJson(info.local_bounds_min)},
                        {"local_bounds_max", vec3ToJson(info.local_bounds_max)},
                        {"position", vec3ToJson(info.position)},
                        {"scale", vec3ToJson(info.scale)},
                        {"auto_scaled", info.auto_scaled},
                        {"gpu_uploaded", info.gpu_uploaded},
                        {"fire_shader", info.fire_shader},
                        {"scene_vdb_count", info.scene_vdb_count}};
        });
    }
#ifndef RT_PLAYER
    if (method == "scene.export_usd") {
        std::string path = requireString(params, "path");
        const bool overwrite = params.value("overwrite", false);
        return enqueueQuery([path, overwrite](UIContext& ctx) -> json {
            std::string out;
            auto r = StudioUsd::exportScene(ctx, path, overwrite, out);
            if (!r.ok) {
                return json{{"__error", r.error}};
            }
            return json::parse(out);
        });
    }
#endif
    if (method == "scene.export_gltf") {
        // Export had no script surface at all until now, which is why a crowded
        // scene taking minutes on one core could only be found by hand. The reply
        // carries MEASURED cost so an agent can regress it.
        std::string path = requireString(params, "path");
        rtapi::SceneExportOptions opt;
        opt.geometry = params.value("geometry", true);
        opt.materials = params.value("materials", true);
        opt.cameras = params.value("cameras", false);
        opt.lights = params.value("lights", false);
        opt.animations = params.value("animations", true);
        opt.skinning = params.value("skinning", true);
        opt.selected_only = params.value("selected_only", false);
        opt.bake_terrain_materials = params.value("bake_terrain_materials", true);
        opt.terrain_bake_resolution = params.value("terrain_bake_resolution", 1024);
        opt.gpu_instancing = params.value("gpu_instancing", true);
        return enqueueQuery([path, opt](UIContext&) -> json {
            rtapi::SceneExportStats st;
            const rtapi::Result r = rtapi::exportSceneGltf(path, opt, st);
            if (!r.ok) return json{{"__error", r.error}};
            return json{
                {"path", path},
                {"meshes", st.meshes},
                {"primitives", st.primitives},
                {"triangles", st.triangles},
                {"vertices", st.vertices},
                {"nodes", st.nodes},
                {"instances", st.instances},
                {"instanced_groups", st.instanced_groups},
                {"materials", st.materials},
                {"images", st.images},
                {"file_bytes", st.file_bytes},
                {"peak_writer_mb", st.peak_writer_mb},
                {"seconds_total", st.seconds_total},
                {"seconds_collect", st.seconds_collect},
                {"seconds_materials", st.seconds_materials},
                {"seconds_plan", st.seconds_plan},
                {"seconds_write", st.seconds_write}
            };
        });
    }
    if (method == "scene.export_estimate") {
        // The PRE-export numbers the Export Settings panel shows. Same options
        // as scene.export_gltf so the two replies are directly comparable —
        // that comparison is the only thing that catches the panel drifting
        // away from the writer again (it already did once, on scatter).
        rtapi::SceneExportOptions opt;
        opt.geometry = params.value("geometry", true);
        opt.materials = params.value("materials", true);
        opt.cameras = params.value("cameras", false);
        opt.lights = params.value("lights", false);
        opt.animations = params.value("animations", true);
        opt.skinning = params.value("skinning", true);
        opt.selected_only = params.value("selected_only", false);
        opt.bake_terrain_materials = params.value("bake_terrain_materials", true);
        opt.terrain_bake_resolution = params.value("terrain_bake_resolution", 1024);
        opt.gpu_instancing = params.value("gpu_instancing", true);
        return enqueueQuery([opt](UIContext&) -> json {
            rtapi::SceneExportEstimate est;
            const rtapi::Result r = rtapi::sceneExportEstimate(opt, est);
            if (!r.ok) return json{{"__error", r.error}};
            return json{
                {"objects", est.objects},
                {"triangles", est.triangles},
                {"legacy_triangles", est.legacy_triangles},
                {"instances", est.instances},
                {"unique_instance_sources", est.unique_instance_sources},
                {"instance_triangles", est.instance_triangles},
                {"materialised_instance_triangles", est.materialised_instance_triangles},
                {"estimated_peak_mb", est.estimated_peak_mb}
            };
        });
    }
    json grain_generator_result;
    if (dispatchMatterSeedSourcesIpc(method, params,
            [](RtIpcParticleQuery query) { return enqueueQuery(std::move(query)); },
            grain_generator_result)) return grain_generator_result;
    if (dispatchDomainWallsIpc(method, params,
            [](RtIpcParticleQuery query) { return enqueueQuery(std::move(query)); },
            grain_generator_result)) return grain_generator_result;
    if (dispatchRayGpuTimingIpc(method, params,
            [](RtIpcParticleQuery query) { return enqueueQuery(std::move(query)); },
            grain_generator_result)) return grain_generator_result;
    if (dispatchSourceSplatGeometryIpc(method, params,
            [](RtIpcParticleQuery query) { return enqueueQuery(std::move(query)); },
            grain_generator_result)) return grain_generator_result;
    if (dispatchGrainGeneratorIpc(method, params,
            [](RtIpcParticleQuery query) { return enqueueQuery(std::move(query)); },
            grain_generator_result)) {
        return grain_generator_result;
    }
    if (method == "scene.add_primitive") {
        std::string type = requireString(params, "type");
        std::string name = params.value("name", "");
        float size = params.value("size", 1.0f);
        return enqueueQuery([type, name, size](UIContext&) {
            std::string newName;
            rtapi::Result r = rtapi::addPrimitive(type, name, size, newName);
            if (!r.ok) return json{{"__error", r.error}};
            return json(newName);
        });
    }

    // ── Material ────────────────────────────────────────────────────────
    if (method == "material.get") {
        std::string obj = requireString(params, "object_name");
        std::string param = requireString(params, "param");
        return enqueueQuery([obj, param](UIContext&) {
            rtapi::MaterialParamValue val;
            rtapi::Result r = rtapi::getMaterialParam(obj, param, val);
            if (!r.ok) return json{{"__error", r.error}};
            if (val.is_color) return vec3ToJson(val.color);
            return json(val.scalar);
        });
    }
    if (method == "material.set") {
        std::string obj = requireString(params, "object_name");
        std::string param = requireString(params, "param");
        // value can be scalar or [r,g,b]
        if (!params.contains("value"))
            throw std::runtime_error("missing param: value");
        if (params["value"].is_number()) {
            float value = params["value"].get<float>();
            return enqueueResult([obj, param, value](UIContext&) {
                return rtapi::setMaterialParam(obj, param, value);
            });
        } else if (params["value"].is_array() && params["value"].size() == 3 &&
                   params["value"][0].is_number() && params["value"][1].is_number() &&
                   params["value"][2].is_number()) {
            Vec3 color(params["value"][0].get<float>(),
                       params["value"][1].get<float>(),
                       params["value"][2].get<float>());
            return enqueueResult([obj, param, color](UIContext&) {
                return rtapi::setMaterialParam(obj, param, color);
            });
        } else {
            throw std::runtime_error("value must be a number or [r,g,b] array");
        }
    }

    // ── Material assets (Faz 5.5a) ──────────────────────────────────────
    if (method == "material.list") {
        return enqueueQuery([](UIContext&) {
            json result = json::array();
            for (const rtapi::MaterialInfo& info : rtapi::listMaterials())
                result.push_back(materialInfoToJson(info));
            return result;
        });
    }
    if (method == "material.info") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            rtapi::MaterialInfo info;
            rtapi::Result r = rtapi::getMaterial(name, info);
            if (!r.ok) return json{{"__error", r.error}};
            return materialInfoToJson(info);
        });
    }
    if (method == "material.create") {
        std::string type = requireString(params, "type");
        std::string name = params.value("name", "");
        std::string clone_from = optionalString(params, "clone_from", "");
        return enqueueQuery([type, name, clone_from](UIContext&) {
            std::string created;
            rtapi::Result r = rtapi::createMaterial(type, name, created, clone_from);
            if (!r.ok) return json{{"__error", r.error}};
            return json(created);
        });
    }
    if (method == "material.of_object") {
        std::string obj = requireString(params, "object_name");
        return enqueueQuery([obj](UIContext&) {
            return json(rtapi::objectMaterials(obj));
        });
    }
    if (method == "material.assign") {
        std::string obj = requireString(params, "object_name");
        std::string mat = requireString(params, "material_name");
        std::string source = optionalString(params, "source_material_name", "");
        return enqueueResult([obj, mat, source](UIContext&) {
            return rtapi::assignMaterial(obj, mat, source);
        });
    }
    if (method == "material.set_texture") {
        std::string mat = requireString(params, "material_name");
        std::string slot = requireString(params, "slot");
        std::string path = requireString(params, "path");
        return enqueueResult([mat, slot, path](UIContext&) {
            return rtapi::setMaterialTexture(mat, slot, path);
        });
    }
    if (method == "material.clear_texture") {
        std::string mat = requireString(params, "material_name");
        std::string slot = requireString(params, "slot");
        return enqueueResult([mat, slot](UIContext&) {
            return rtapi::clearMaterialTexture(mat, slot);
        });
    }
    if (method == "material.memory") {
        return enqueueQuery([](UIContext&) -> json {
            json out;
            auto result = rtapi::materialMemory(out);
            return result ? out : json{{"__error", result.error}};
        });
    }
    if (method == "material.purge_unused") {
        const bool dry = optionalBool(params, "dry_run", true);
        return enqueueQuery([dry](UIContext&) -> json {
            json out;
            auto result = rtapi::purgeUnusedMaterials(dry, out);
            return result ? out : json{{"__error", result.error}};
        });
    }
    if (method == "material.textures") {
        std::string mat = requireString(params, "material_name");
        return enqueueQuery([mat](UIContext&) {
            json result = json::array();
            for (const auto& binding : rtapi::materialTextureSlots(mat)) {
                result.push_back({{"slot", binding.slot}, {"texture", binding.texture}});
            }
            return result;
        });
    }
    // material.get/material.set (above) edit through an OBJECT: every material
    // that object's flat meshes reference gets the same value. These two edit
    // exactly one material ASSET, by name, so a multi-material object (a menu
    // carafe's glass body + brass cap + rubber foot on one flat mesh) does not
    // get a sibling material's param bled onto it by a script that only meant
    // to touch the glass.
    if (method == "material.get_param") {
        std::string mat = requireString(params, "material_name");
        std::string param = requireString(params, "param");
        return enqueueQuery([mat, param](UIContext&) {
            rtapi::MaterialParamValue val;
            rtapi::Result r = rtapi::getMaterialParamByName(mat, param, val);
            if (!r.ok) return json{{"__error", r.error}};
            if (val.is_color) return vec3ToJson(val.color);
            return json(val.scalar);
        });
    }
    if (method == "material.set_param") {
        std::string mat = requireString(params, "material_name");
        std::string param = requireString(params, "param");
        if (!params.contains("value"))
            throw std::runtime_error("missing param: value");
        if (params["value"].is_number()) {
            float value = params["value"].get<float>();
            return enqueueResult([mat, param, value](UIContext&) {
                return rtapi::setMaterialParamByName(mat, param, value);
            });
        } else if (params["value"].is_array() && params["value"].size() == 3 &&
                   params["value"][0].is_number() && params["value"][1].is_number() &&
                   params["value"][2].is_number()) {
            Vec3 color(params["value"][0].get<float>(),
                       params["value"][1].get<float>(),
                       params["value"][2].get<float>());
            return enqueueResult([mat, param, color](UIContext&) {
                return rtapi::setMaterialParamByName(mat, param, color);
            });
        } else {
            throw std::runtime_error("value must be a number or [r,g,b] array");
        }
    }

    // ── Selection (Faz 5.5a) ────────────────────────────────────────────
    if (method == "select.list") {
        return enqueueQuery([](UIContext&) {
            json result = json::array();
            for (const rtapi::SelectionItem& item : rtapi::listSelection()) {
                result.push_back(json{{"type", item.type}, {"name", item.name},
                                      {"index", item.index}, {"primary", item.primary}});
            }
            return result;
        });
    }
    if (method == "select.object") {
        std::string name = requireString(params, "name");
        bool additive = params.value("additive", false);
        return enqueueResult([name, additive](UIContext&) {
            return rtapi::selectObject(name, additive);
        });
    }
    if (method == "select.deselect_object") {
        std::string name = requireString(params, "name");
        return enqueueResult([name](UIContext&) {
            return rtapi::deselectObject(name);
        });
    }
    if (method == "select.light") {
        int index = requireInt(params, "index");
        bool additive = params.value("additive", false);
        return enqueueResult([index, additive](UIContext&) {
            return rtapi::selectLight(index, additive);
        });
    }
    if (method == "select.all_objects") {
        return enqueueQuery([](UIContext&) {
            int count = 0;
            rtapi::Result r = rtapi::selectAllObjects(count);
            if (!r.ok) return json{{"__error", r.error}};
            return json(count);
        });
    }
    if (method == "select.clear") {
        return enqueueResult([](UIContext&) { return rtapi::clearSelection(); });
    }

    // ── Lights ──────────────────────────────────────────────────────────
    if (method == "lights.list") {
        return enqueueQuery([](UIContext&) {
            json result = json::array();
            for (const rtapi::LightInfo& info : rtapi::listLights()) {
                result.push_back(json{
                    {"index", info.index}, {"name", info.name},
                    {"type", info.type}, {"position", vec3ToJson(info.position)},
                    {"cast_shadows", info.cast_shadows},
                    {"distance_falloff", info.distance_falloff},
                    {"influence_range_effective", info.influence_range_effective},
                    {"influence_box_enabled", info.influence_box_enabled}
                });
            }
            return result;
        });
    }
    if (method == "lights.add") {
        std::string type = requireString(params, "type");
        Vec3 pos = requireVec3(params, "position");
        return enqueueQuery([type, pos](UIContext&) {
            std::string name;
            rtapi::Result r = rtapi::addLight(type, pos, name);
            if (!r.ok) return json{{"__error", r.error}};
            return json(name);
        });
    }
    if (method == "lights.delete") {
        int index = requireInt(params, "index");
        return enqueueResult([index](UIContext&) {
            return rtapi::deleteLight(index);
        });
    }
    if (method == "lights.set_position") {
        int index = requireInt(params, "index");
        Vec3 pos = requireVec3(params, "position");
        return enqueueResult([index, pos](UIContext&) {
            return rtapi::setLightPosition(index, pos);
        });
    }
    // Appearance / shape parameters (Faz 5.5a).
    if (method == "lights.get") {
        int index = requireInt(params, "index");
        return enqueueQuery([index](UIContext&) {
            rtapi::LightInfo info;
            rtapi::Result r = rtapi::getLight(index, info);
            if (!r.ok) return json{{"__error", r.error}};
            return lightInfoToJson(info);
        });
    }
    if (method == "lights.set_direction") {
        int index = requireInt(params, "index");
        Vec3 dir = requireVec3(params, "direction");
        return enqueueResult([index, dir](UIContext&) {
            return rtapi::setLightDirection(index, dir);
        });
    }
    if (method == "lights.set_color") {
        int index = requireInt(params, "index");
        Vec3 color = requireVec3(params, "color");
        return enqueueResult([index, color](UIContext&) {
            return rtapi::setLightColor(index, color);
        });
    }
    if (method == "lights.set_intensity") {
        int index = requireInt(params, "index");
        float value = requireFloat(params, "intensity");
        return enqueueResult([index, value](UIContext&) {
            return rtapi::setLightIntensity(index, value);
        });
    }
    if (method == "lights.set_visible") {
        int index = requireInt(params, "index");
        bool visible = requireBool(params, "visible");
        return enqueueResult([index, visible](UIContext&) {
            return rtapi::setLightVisible(index, visible);
        });
    }
    if (method == "lights.set_cast_shadows") {
        int index = requireInt(params, "index");
        bool cast_shadows = requireBool(params, "cast_shadows");
        return enqueueResult([index, cast_shadows](UIContext&) {
            return rtapi::setLightCastShadows(index, cast_shadows);
        });
    }
    if (method == "lights.set_distance_falloff") {
        int index = requireInt(params, "index");
        float distance_falloff = requireFloat(params, "distance_falloff");
        return enqueueResult([index, distance_falloff](UIContext&) {
            return rtapi::setLightDistanceFalloff(index, distance_falloff);
        });
    }
    if (method == "lights.set_influence") {
        // All optional keys are type-checked here (wrong types abort the app).
        const int index = requireInt(params, "index");
        rtapi::LightInfluenceEdit edit;
        if (params.contains("range")) {
            edit.has_range = true;
            edit.range = requireFloat(params, "range");
        }
        if (params.contains("box_enabled")) {
            edit.has_box_enabled = true;
            edit.box_enabled = requireBool(params, "box_enabled");
        }
        if (params.contains("box_min")) {
            edit.has_box_min = true;
            edit.box_min = requireVec3(params, "box_min");
        }
        if (params.contains("box_max")) {
            edit.has_box_max = true;
            edit.box_max = requireVec3(params, "box_max");
        }
        return enqueueQuery([index, edit](UIContext&) {
            rtapi::Result r = rtapi::setLightInfluence(index, edit);
            if (!r.ok) return json{{"__error", r.error}};
            rtapi::LightInfo info;
            r = rtapi::getLight(index, info);
            if (!r.ok) return json{{"__error", r.error}};
            return lightInfoToJson(info);
        });
    }
    if (method == "lights.set_param") {
        int index = requireInt(params, "index");
        std::string param = requireString(params, "param");
        float value = requireFloat(params, "value");
        return enqueueResult([index, param, value](UIContext&) {
            return rtapi::setLightParam(index, param, value);
        });
    }
    if (method == "lights.rename") {
        int index = requireInt(params, "index");
        std::string name = requireString(params, "name");
        return enqueueResult([index, name](UIContext&) {
            return rtapi::renameLight(index, name);
        });
    }

    // ── Camera (Faz 5.1a) ───────────────────────────────────────────────
    if (method == "camera.get") {
        return enqueueQuery([](UIContext&) {
            rtapi::CameraState s;
            rtapi::Result r = rtapi::getCamera(s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"position", vec3ToJson(s.position)}, {"target", vec3ToJson(s.target)},
                        {"up", vec3ToJson(s.up)}, {"fov", s.fov},
                        {"focus_distance", s.focus_distance}, {"aperture", s.aperture},
                        {"depth_of_field", s.depth_of_field},
                        {"effective_lens_radius", s.effective_lens_radius},
                        {"lens_distortion", s.lens_distortion},
                        {"auto_lens", s.auto_lens},
                        {"auto_exposure", s.auto_exposure},
                        {"use_physical_exposure", s.use_physical_exposure},
                        {"iso_preset_index", s.iso_preset_index},
                        {"shutter_preset_index", s.shutter_preset_index},
                        {"fstop_preset_index", s.fstop_preset_index},
                        {"ev_compensation", s.ev_compensation},
                        // Cozulmus degerler + uygulanan carpan: AYAR DEGIL SONUC.
                        {"iso_value", s.iso_value},
                        {"shutter_seconds", s.shutter_seconds},
                        {"f_number", s.f_number},
                        {"exposure_factor", s.exposure_factor}};
        });
    }
    if (method == "camera.set_auto_exposure") {
        bool v = requireBool(params, "enabled");
        return enqueueResult([v](UIContext&) { return rtapi::setCameraAutoExposure(v); });
    }
    if (method == "camera.set_use_physical_exposure") {
        bool v = requireBool(params, "enabled");
        return enqueueResult([v](UIContext&) { return rtapi::setCameraUsePhysicalExposure(v); });
    }
    if (method == "camera.set_iso_preset") {
        int v = requireInt(params, "index");
        return enqueueResult([v](UIContext&) { return rtapi::setCameraIsoPreset(v); });
    }
    if (method == "camera.set_shutter_preset") {
        int v = requireInt(params, "index");
        return enqueueResult([v](UIContext&) { return rtapi::setCameraShutterPreset(v); });
    }
    if (method == "camera.set_fstop_preset") {
        int v = requireInt(params, "index");
        return enqueueResult([v](UIContext&) { return rtapi::setCameraFStopPreset(v); });
    }
    if (method == "camera.set_ev_compensation") {
        float v = requireFloat(params, "ev");
        return enqueueResult([v](UIContext&) { return rtapi::setCameraEvCompensation(v); });
    }
    if (method == "camera.set_position") {
        Vec3 p = requireVec3(params, "position");
        return enqueueResult([p](UIContext&) { return rtapi::setCameraPosition(p); });
    }
    if (method == "camera.set_target") {
        Vec3 t = requireVec3(params, "target");
        return enqueueResult([t](UIContext&) { return rtapi::setCameraTarget(t); });
    }
    if (method == "camera.set_fov") {
        float f = requireFloat(params, "fov");
        return enqueueResult([f](UIContext&) { return rtapi::setCameraFov(f); });
    }
    if (method == "camera.set_focus_distance") {
        float f = requireFloat(params, "focus_distance");
        return enqueueResult([f](UIContext&) { return rtapi::setCameraFocusDistance(f); });
    }
    if (method == "camera.set_aperture") {
        float f = requireFloat(params, "aperture");
        return enqueueResult([f](UIContext&) { return rtapi::setCameraAperture(f); });
    }
    if (method == "camera.set_depth_of_field") {
        bool v = requireBool(params, "enabled");
        return enqueueResult([v](UIContext&) { return rtapi::setCameraDepthOfField(v); });
    }
    if (method == "camera.set_lens_distortion") {
        float k = requireFloat(params, "lens_distortion");
        return enqueueResult([k](UIContext&) { return rtapi::setCameraLensDistortion(k); });
    }

    // ── Viewport navigation / pivot lock ────────────────────────────────
    // ★★★ `camera.get_pivot` is the measurement the rest of this block exists
    //   for: it returns nav_distance and focus_distance side by side. They were
    //   the SAME number until 2026-09-23, and that is why focusing near froze
    //   panning. A test that only orbits cannot see the difference; a test that
    //   reads both can.
    // ★★★★★ Which camera is the scene actually bound to. `active_is_orphan` is
    //   the field this method was written for: an active camera that is NOT in
    //   the registry means the view is being driven through an object nothing
    //   else knows about.
    if (method == "camera.list") {
        return enqueueQuery([](UIContext&) {
            rtapi::CameraListState s;
            rtapi::Result r = rtapi::listCameras(s);
            if (!r.ok) return json{{"__error", r.error}};
            json arr = json::array();
            for (const auto& c : s.cameras) {
                arr.push_back(json{{"index", c.index}, {"name", c.name},
                                   {"position", vec3ToJson(c.position)},
                                   {"target", vec3ToJson(c.target)},
                                   {"fov", c.fov}, {"active", c.active}});
            }
            return json{{"count", s.count}, {"active_index", s.active_index},
                        {"has_active_camera", s.has_active_camera},
                        {"active_is_orphan", s.active_is_orphan},
                        {"active_index_out_of_range", s.active_index_out_of_range},
                        {"cameras", arr}};
        });
    }
    if (method == "camera.get_pivot") {
        return enqueueQuery([](UIContext&) {
            rtapi::CameraPivotState s;
            rtapi::Result r = rtapi::getCameraPivot(s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"mode", s.mode}, {"locked", s.locked},
                        {"pivot", vec3ToJson(s.pivot)},
                        {"nav_distance", s.nav_distance},
                        {"focus_distance", s.focus_distance},
                        {"orthographic", s.orthographic},
                        {"ortho_height", s.ortho_height},
                        {"selection_name", s.selection_name}};
        });
    }
    if (method == "camera.set_pivot_mode") {
        std::string m = requireString(params, "mode");
        return enqueueResult([m](UIContext&) { return rtapi::setCameraPivotMode(m); });
    }
    if (method == "camera.orbit") {
        float yaw   = requireFloat(params, "yaw");
        float pitch = requireFloat(params, "pitch");
        return enqueueResult([yaw, pitch](UIContext&) { return rtapi::orbitCamera(yaw, pitch); });
    }
    if (method == "camera.dolly") {
        float f = requireFloat(params, "factor");
        return enqueueResult([f](UIContext&) { return rtapi::dollyCamera(f); });
    }
    if (method == "camera.pan") {
        float right = requireFloat(params, "right");
        float up    = requireFloat(params, "up");
        return enqueueResult([right, up](UIContext&) { return rtapi::panCamera(right, up); });
    }
    if (method == "camera.frame_selected") {
        bool lock = optionalBool(params, "lock_pivot", true);
        return enqueueResult([lock](UIContext&) { return rtapi::frameSelected(lock); });
    }

    // ── World / environment (Faz 5.1c) ──────────────────────────────────
    if (method == "world.get") {
        return enqueueQuery([](UIContext&) {
            rtapi::WorldState s;
            rtapi::Result r = rtapi::getWorld(s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"mode", s.mode},
                        {"background_color", vec3ToJson(s.background_color)},
                        {"sun_elevation", s.sun_elevation}, {"sun_azimuth", s.sun_azimuth},
                        {"sun_intensity", s.sun_intensity},
                        {"atmosphere_intensity", s.atmosphere_intensity},
                        {"sun_size", s.sun_size}};
        });
    }
    if (method == "world.set_mode") {
        std::string m = requireString(params, "mode");
        return enqueueResult([m](UIContext&) { return rtapi::setWorldMode(m); });
    }
    if (method == "world.ensure_sun_light") {
        return enqueueQuery([](UIContext&) {
            bool created = false;
            std::string name;
            rtapi::Result r = rtapi::ensureWorldSunLight(created, name);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"created", created}, {"name", name}};
        });
    }
    if (method == "world.set_background_color") {
        Vec3 c = requireVec3(params, "background_color");
        return enqueueResult([c](UIContext&) { return rtapi::setWorldBackgroundColor(c); });
    }
    if (method == "world.set_sun_elevation") {
        float d = requireFloat(params, "sun_elevation");
        return enqueueResult([d](UIContext&) { return rtapi::setWorldSunElevation(d); });
    }
    if (method == "world.set_sun_azimuth") {
        float d = requireFloat(params, "sun_azimuth");
        return enqueueResult([d](UIContext&) { return rtapi::setWorldSunAzimuth(d); });
    }
    if (method == "world.set_sun_intensity") {
        float v = requireFloat(params, "sun_intensity");
        return enqueueResult([v](UIContext&) { return rtapi::setWorldSunIntensity(v); });
    }
    if (method == "world.set_atmosphere_intensity") {
        float v = requireFloat(params, "atmosphere_intensity");
        return enqueueResult([v](UIContext&) { return rtapi::setWorldAtmosphereIntensity(v); });
    }
    if (method == "world.set_sun_size") {
        float d = requireFloat(params, "sun_size");
        return enqueueResult([d](UIContext&) { return rtapi::setWorldSunSize(d); });
    }
    if (method == "world.get_atmosphere") {
        return enqueueQuery([](UIContext&) {
            rtapi::WorldAtmosphereInfo a;
            rtapi::Result r = rtapi::getWorldAtmosphere(a);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"air_density", a.air_density},
                        {"dust_density", a.dust_density},
                        {"ozone_density", a.ozone_density},
                        {"ozone_absorption_scale", a.ozone_absorption_scale},
                        {"altitude", a.altitude},
                        {"mie_anisotropy", a.mie_anisotropy},
                        {"planet_radius", a.planet_radius},
                        {"atmosphere_height", a.atmosphere_height},
                        {"rayleigh_scattering", vec3ToJson(a.rayleigh_scattering)},
                        {"mie_scattering", vec3ToJson(a.mie_scattering)},
                        {"rayleigh_density", a.rayleigh_density},
                        {"mie_density", a.mie_density}};
        });
    }
    if (method == "world.set_atmosphere") {
        // ★ Ayristirma LAMBDA'NIN DISINDA: bicimsiz bir vec3 burada firlatir ve
        //   dispatcher onu bir hata mesajina cevirir. Ana thread'de firlatmak
        //   uygulamayi indirirdi.
        struct AtmoOpt { bool has = false; float value = 0.0f; };
        auto optNumber = [&](const char* key) {
            AtmoOpt o;
            if (params.contains(key) && params.at(key).is_number()) {
                o.has = true;
                o.value = params.at(key).get<float>();
            }
            return o;
        };
        const AtmoOpt air      = optNumber("air_density");
        const AtmoOpt dust     = optNumber("dust_density");
        const AtmoOpt ozone    = optNumber("ozone_density");
        const AtmoOpt ozoneAbs = optNumber("ozone_absorption_scale");
        // humidity/temperature moved to world.set_climate (Kelvin). Reject the
        // old keys loudly instead of dropping them: a silently ignored field
        // is a script that "worked" and changed nothing.
        // (Iterated, not params.contains("literal"): the descriptor generator
        //  reads literal contains() calls as ACCEPTED params and would
        //  advertise the retired keys to agents.)
        static const char* const kRetiredKeys[] = { "humidity", "temperature" };
        for (const char* retired : kRetiredKeys) {
            if (params.contains(retired))
                throw std::runtime_error("humidity/temperature moved to world.set_climate "
                                         "(surface_relative_humidity, surface_temperature_k in KELVIN)");
        }
        const AtmoOpt altitude = optNumber("altitude");
        const AtmoOpt mieG     = optNumber("mie_anisotropy");
        const AtmoOpt planetR  = optNumber("planet_radius");
        const AtmoOpt atmoH    = optNumber("atmosphere_height");
        const AtmoOpt rayH     = optNumber("rayleigh_density");
        const AtmoOpt mieH     = optNumber("mie_density");
        const bool hasRayS = params.contains("rayleigh_scattering");
        const bool hasMieS = params.contains("mie_scattering");
        const Vec3 rayS = hasRayS ? requireVec3(params, "rayleigh_scattering") : Vec3();
        const Vec3 mieS = hasMieS ? requireVec3(params, "mie_scattering") : Vec3();
        return enqueueResult([=](UIContext&) {
            rtapi::WorldAtmosphereUpdate u;
            if (air.has)      u.air_density = &air.value;
            if (dust.has)     u.dust_density = &dust.value;
            if (ozone.has)    u.ozone_density = &ozone.value;
            if (ozoneAbs.has) u.ozone_absorption_scale = &ozoneAbs.value;
            if (altitude.has) u.altitude = &altitude.value;
            if (mieG.has)     u.mie_anisotropy = &mieG.value;
            if (planetR.has)  u.planet_radius = &planetR.value;
            if (atmoH.has)    u.atmosphere_height = &atmoH.value;
            if (rayH.has)     u.rayleigh_density = &rayH.value;
            if (mieH.has)     u.mie_density = &mieH.value;
            if (hasRayS)      u.rayleigh_scattering = &rayS;
            if (hasMieS)      u.mie_scattering = &mieS;
            return rtapi::updateWorldAtmosphere(u);
        });
    }
    if (method == "world.get_climate") {
        return enqueueQuery([](UIContext&) {
            rtapi::WorldClimateInfo c;
            rtapi::Result r = rtapi::getWorldClimate(c);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"surface_temperature_k", c.surface_temperature_k},
                        {"lapse_rate_k_per_m", c.lapse_rate_k_per_m},
                        {"surface_relative_humidity", c.surface_relative_humidity},
                        {"surface_pressure_pa", c.surface_pressure_pa},
                        {"wind_direction", vec3ToJson(c.wind_direction)},
                        {"wind_speed_mps", c.wind_speed_mps},
                        {"instability", c.instability},
                        {"applied_mie_humidity_scale", c.applied_mie_humidity_scale},
                        {"applied_temperature_c", c.applied_temperature_c}};
        });
    }
    if (method == "world.set_climate") {
        // Parsed OUTSIDE the lambda: a malformed vec3 throws here and becomes
        // an error reply instead of taking down the main thread.
        struct ClimOpt { bool has = false; float value = 0.0f; };
        auto optNumber = [&](const char* key) {
            ClimOpt o;
            if (params.contains(key)) {
                if (!params.at(key).is_number())
                    throw std::runtime_error(std::string(key) + " must be a number");
                o.has = true;
                o.value = params.at(key).get<float>();
            }
            return o;
        };
        const ClimOpt tempK  = optNumber("surface_temperature_k");
        const ClimOpt lapse  = optNumber("lapse_rate_k_per_m");
        const ClimOpt rh     = optNumber("surface_relative_humidity");
        const ClimOpt press  = optNumber("surface_pressure_pa");
        const ClimOpt speed  = optNumber("wind_speed_mps");
        const ClimOpt instab = optNumber("instability");
        const bool hasDir = params.contains("wind_direction");
        const Vec3 dir = hasDir ? requireVec3(params, "wind_direction") : Vec3();
        return enqueueResult([=](UIContext&) {
            rtapi::WorldClimateUpdate u;
            if (tempK.has) u.surface_temperature_k = &tempK.value;
            if (lapse.has) u.lapse_rate_k_per_m = &lapse.value;
            if (rh.has)    u.surface_relative_humidity = &rh.value;
            if (press.has) u.surface_pressure_pa = &press.value;
            if (speed.has) u.wind_speed_mps = &speed.value;
            if (instab.has) u.instability = &instab.value;
            if (hasDir)    u.wind_direction = &dir;
            return rtapi::updateWorldClimate(u);
        });
    }
    if (method == "world.sample_climate") {
        const Vec3 pos = requireVec3(params, "position");
        return enqueueQuery([pos](UIContext&) {
            rtapi::ClimateSampleInfo s;
            rtapi::Result r = rtapi::sampleWorldClimate(pos, s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"altitude_m", s.altitude_m},
                        {"temperature_k", s.temperature_k},
                        {"relative_humidity", s.relative_humidity},
                        {"pressure_pa", s.pressure_pa},
                        {"air_density_kg_m3", s.air_density_kg_m3},
                        {"wind_mps", vec3ToJson(s.wind_mps)}};
        });
    }
    if (method == "world.get_aerial") {
        return enqueueQuery([](UIContext&) {
            rtapi::WorldAerialInfo a;
            rtapi::Result r = rtapi::getWorldAerial(a);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"aerial_perspective", a.aerial_perspective},
                        {"fog_enabled", a.fog_enabled},
                        {"fog_density", a.fog_density},
                        {"fog_height", a.fog_height},
                        {"fog_falloff", a.fog_falloff},
                        {"fog_distance", a.fog_distance},
                        {"fog_albedo", vec3ToJson(a.fog_albedo)},
                        {"fog_anisotropy", a.fog_anisotropy}};
        });
    }
    if (method == "world.set_aerial") {
        // The artistic aerial ramp and the flat fog colour are gone, not
        // renamed-in-place: reject them loudly. (Iterated, not literal
        // contains(): the descriptor generator would advertise them.)
        static const char* const kRetiredKeys[] = {
            "aerial_density", "aerial_min_distance", "aerial_max_distance",
            "fog_color", "fog_sun_scatter" };
        for (const char* retired : kRetiredKeys) {
            if (params.contains(retired))
                throw std::runtime_error(std::string(retired) +
                    " no longer exists: air haze comes from the atmosphere itself "
                    "(world.set_atmosphere / world.set_climate); the fog is a lit "
                    "medium (fog_albedo, fog_anisotropy)");
        }
        // Parsed OUTSIDE the lambda: a malformed value throws here and becomes
        // an error reply instead of taking down the main thread.
        const bool hasAerial   = params.contains("aerial_perspective");
        const bool aerial      = optionalBool(params, "aerial_perspective", true);
        const bool hasFog      = params.contains("fog_enabled");
        const bool fogOn       = optionalBool(params, "fog_enabled", false);
        const bool hasDensity  = params.contains("fog_density");
        const float density    = optionalFloat(params, "fog_density", 0.0f);
        const bool hasHeight   = params.contains("fog_height");
        const float height     = optionalFloat(params, "fog_height", 0.0f);
        const bool hasFalloff  = params.contains("fog_falloff");
        const float falloff    = optionalFloat(params, "fog_falloff", 0.0f);
        const bool hasDistance = params.contains("fog_distance");
        const float distance   = optionalFloat(params, "fog_distance", 0.0f);
        const bool hasAniso    = params.contains("fog_anisotropy");
        const float aniso      = optionalFloat(params, "fog_anisotropy", 0.0f);
        const bool hasAlbedo   = params.contains("fog_albedo");
        const Vec3 albedo      = hasAlbedo ? requireVec3(params, "fog_albedo") : Vec3();
        return enqueueResult([=](UIContext&) {
            rtapi::WorldAerialUpdate u;
            if (hasAerial)   u.aerial_perspective = &aerial;
            if (hasFog)      u.fog_enabled = &fogOn;
            if (hasDensity)  u.fog_density = &density;
            if (hasHeight)   u.fog_height = &height;
            if (hasFalloff)  u.fog_falloff = &falloff;
            if (hasDistance) u.fog_distance = &distance;
            if (hasAniso)    u.fog_anisotropy = &aniso;
            if (hasAlbedo)   u.fog_albedo = &albedo;
            return rtapi::updateWorldAerial(u);
        });
    }
    // ── Clouds (Faz 3; docs/dev/ATMOSPHERE_CLOUDS.md) ────────────────────
    // JSON pass-through: the schema is atmosphere::cloudsToJson, one definition.
    if (method == "world.get_weather") {
        return enqueueQuery([](UIContext&) {
            std::string out;
            rtapi::Result r = rtapi::getWeatherJson(out);
            if (!r.ok) return json{{"__error", r.error}};
            return json::parse(out);
        });
    }
    if (method == "world.get_clouds") {
        return enqueueQuery([](UIContext&) {
            std::string out;
            rtapi::Result r = rtapi::getCloudsJson(out);
            if (!r.ok) return json{{"__error", r.error}};
            return json::parse(out);
        });
    }
    if (method == "world.set_clouds") {
        // Partial patch: layers (element-wise), cirrus, weather, quality.
        if (params.contains("layers") && !params.at("layers").is_array())
            throw std::runtime_error("layers must be an array of layer objects");
        const std::string patch = params.dump();
        return enqueueResult([patch](UIContext&) { return rtapi::setCloudsJson(patch); });
    }
    if (method == "world.apply_cloud_preset") {
        std::string name = requireString(params, "preset");
        return enqueueResult([name](UIContext&) { return rtapi::applyCloudPreset(name); });
    }
    if (method == "world.cloud_stats") {
        return enqueueQuery([](UIContext&) {
            std::string out;
            rtapi::Result r = rtapi::cloudStatsJson(out);
            if (!r.ok) return json{{"__error", r.error}};
            return json::parse(out);
        });
    }
    if (method == "world.trigger_lightning") {
        // One flash now. position [x, y, z] (only x, z used) aims a ground strike;
        // without it the system picks a storm cell. intensity multiplies
        // lightning.intensity.
        rtapi::LightningStrikeRequest request;
        request.has_position = params.contains("position");
        if (request.has_position) request.position = requireVec3(params, "position");
        request.intensity = optionalFloat(params, "intensity", 1.0f);
        return enqueueQuery([request](UIContext&) {
            rtapi::LightningStrikeInfo info;
            rtapi::Result r = rtapi::triggerLightning(request, info);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"ok", true}, {"lane", info.lane}, {"onset_s", info.onset_s},
                        {"duration_s", info.duration_s}, {"aimed", info.aimed}};
        });
    }
    if (method == "world.sample_clouds") {
        // mode, points | segments, steps, backend -- validated in rtapi.
        if (params.contains("mode")) (void)requireString(params, "mode");
        if (params.contains("steps")) (void)requireInt(params, "steps");
        if (params.contains("backend")) (void)requireString(params, "backend");
        if (!params.contains("points") && !params.contains("segments"))
            throw std::runtime_error("points or segments required");
        const std::string request = params.dump();
        return enqueueQuery([request](UIContext&) {
            std::string out;
            rtapi::Result r = rtapi::sampleCloudsJson(request, out);
            if (!r.ok) return json{{"__error", r.error}};
            return json::parse(out);
        });
    }
    if (method == "world.sample_weather_local") {
        // points -- validated in rtapi.
        if (!params.contains("points")) throw std::runtime_error("points required");
        const std::string request = params.dump();
        return enqueueQuery([request](UIContext&) {
            std::string out;
            rtapi::Result r = rtapi::sampleWeatherLocalJson(request, out);
            if (!r.ok) return json{{"__error", r.error}};
            return json::parse(out);
        });
    }
    if (method == "world.local_weather_stats") {
        return enqueueQuery([](UIContext&) {
            std::string out;
            rtapi::Result r = rtapi::localWeatherStatsJson(out);
            if (!r.ok) return json{{"__error", r.error}};
            return json::parse(out);
        });
    }
    if (method == "world.atmosphere_stats") {
        return enqueueQuery([](UIContext&) {
            const rtapi::AtmosphereStatsInfo s = rtapi::atmosphereStats();
            json rows = json::array();
            for (const auto& r : s.backends) {
                rows.push_back({{"role", r.role},
                                {"is_vulkan", r.is_vulkan},
                                {"lut_ready", r.lut_ready},
                                {"froxel_available", r.froxel_available},
                                {"froxel_active", r.froxel_active},
                                {"froxel_dispatches", r.froxel_dispatches}});
            }
            return json{{"backends", rows}};
        });
    }
    if (method == "world.get_thermal") {
        return enqueueQuery([](UIContext&) {
            rtapi::WorldThermalInfo t;
            rtapi::Result r = rtapi::getWorldThermal(t);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"ambient_kelvin", t.ambient_kelvin},
                        {"inherit_atmosphere", t.inherit_atmosphere},
                        {"effective_ambient_kelvin", t.effective_ambient_kelvin},
                        {"ambient_source", t.ambient_source},
                        {"reference_kelvin", t.reference_kelvin},
                        {"drying_scale", t.drying_scale},
                        {"kelvin_per_unit", t.kelvin_per_unit},
                        {"convection_coefficient", t.convection_coefficient},
                        {"oxygen_availability", t.oxygen_availability}};
        });
    }
    if (method == "world.set_thermal") {
        return enqueueResult([params](UIContext&) {
            float ambient_val = 0.0f;      const float* p_ambient = nullptr;
            float kelvin_val = 0.0f;       const float* p_kelvin = nullptr;
            float convection_val = 0.0f;   const float* p_convection = nullptr;
            float oxygen_val = 0.0f;       const float* p_oxygen = nullptr;
            if (params.contains("ambient_kelvin")) { ambient_val = params.at("ambient_kelvin").get<float>(); p_ambient = &ambient_val; }
            if (params.contains("kelvin_per_unit")) { kelvin_val = params.at("kelvin_per_unit").get<float>(); p_kelvin = &kelvin_val; }
            if (params.contains("convection_coefficient")) { convection_val = params.at("convection_coefficient").get<float>(); p_convection = &convection_val; }
            if (params.contains("oxygen_availability")) { oxygen_val = params.at("oxygen_availability").get<float>(); p_oxygen = &oxygen_val; }
            bool inherit_val = false;      const bool* p_inherit = nullptr;
            float reference_val = 0.0f;    const float* p_reference = nullptr;
            if (params.contains("inherit_atmosphere")) { inherit_val = params.at("inherit_atmosphere").get<bool>(); p_inherit = &inherit_val; }
            if (params.contains("reference_kelvin")) { reference_val = params.at("reference_kelvin").get<float>(); p_reference = &reference_val; }
            return rtapi::setWorldThermal(p_ambient, p_kelvin, p_convection, p_oxygen,
                                          p_inherit, p_reference);
        });
    }

    // ── Post-processing (Faz 5.1d) ──────────────────────────────────────
    if (method == "post.get") {
        return enqueueQuery([](UIContext&) {
            rtapi::PostState s;
            rtapi::Result r = rtapi::getPost(s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"exposure", s.exposure}, {"gamma", s.gamma},
                        {"saturation", s.saturation}, {"color_temperature", s.color_temperature},
                        {"tone_mapping", s.tone_mapping}, {"vignette_enabled", s.vignette_enabled},
                        {"vignette_strength", s.vignette_strength}, {"stylize_enabled", s.stylize_enabled},
                        {"stylize_strength", s.stylize_strength}};
        });
    }
    if (method == "post.set_exposure") {
        float v = requireFloat(params, "exposure");
        return enqueueResult([v](UIContext&) { return rtapi::setPostExposure(v); });
    }
    if (method == "post.set_gamma") {
        float v = requireFloat(params, "gamma");
        return enqueueResult([v](UIContext&) { return rtapi::setPostGamma(v); });
    }
    if (method == "post.set_saturation") {
        float v = requireFloat(params, "saturation");
        return enqueueResult([v](UIContext&) { return rtapi::setPostSaturation(v); });
    }
    if (method == "post.set_color_temperature") {
        float v = requireFloat(params, "color_temperature");
        return enqueueResult([v](UIContext&) { return rtapi::setPostColorTemperature(v); });
    }
    if (method == "post.set_tone_mapping") {
        std::string s = requireString(params, "tone_mapping");
        return enqueueResult([s](UIContext&) { return rtapi::setPostToneMapping(s); });
    }
    if (method == "post.set_vignette_enabled") {
        bool v = requireBool(params, "vignette_enabled");
        return enqueueResult([v](UIContext&) { return rtapi::setPostVignetteEnabled(v); });
    }
    if (method == "post.set_vignette_strength") {
        float v = requireFloat(params, "vignette_strength");
        return enqueueResult([v](UIContext&) { return rtapi::setPostVignetteStrength(v); });
    }
    if (method == "post.set_stylize_enabled") {
        bool v = requireBool(params, "stylize_enabled");
        return enqueueResult([v](UIContext&) { return rtapi::setPostStylizeEnabled(v); });
    }
    if (method == "post.set_stylize_strength") {
        float v = requireFloat(params, "stylize_strength");
        return enqueueResult([v](UIContext&) { return rtapi::setPostStylizeStrength(v); });
    }

    // ── Mesh Modifiers (Faz 5.2b) ───────────────────────────────────────
    if (method == "modifiers.get_stack") {
        std::string name = requireString(params, "object");
        return enqueueQuery([name](UIContext&) {
            std::vector<rtapi::ModifierInfo> stack;
            rtapi::Result r = rtapi::getModifierStack(name, stack);
            if (!r.ok) return json{{"__error", r.error}};
            json arr = json::array();
            for (const auto& mod : stack) {
                arr.push_back({{"index", mod.index}, {"name", mod.name}, {"type", mod.type},
                               {"enabled", mod.enabled}, {"levels", mod.levels},
                               {"render_levels", mod.render_levels}, {"smooth_angle", mod.smooth_angle}});
            }
            return arr;
        });
    }
    if (method == "modifiers.add") {
        std::string obj = requireString(params, "object");
        std::string type = optionalString(params, "type", "catmull_clark");
        std::string name = optionalString(params, "name", "");
        int levels = optionalInt(params, "levels", 1);
        int rlevels = optionalInt(params, "render_levels", 2);
        return enqueueQuery([obj, type, name, levels, rlevels](UIContext&) {
            rtapi::ModifierInfo mod;
            rtapi::Result r = rtapi::addModifier(obj, type, name, levels, rlevels, mod);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"index", mod.index}, {"name", mod.name}, {"type", mod.type},
                        {"enabled", mod.enabled}, {"levels", mod.levels},
                        {"render_levels", mod.render_levels}, {"smooth_angle", mod.smooth_angle}};
        });
    }
    if (method == "modifiers.remove") {
        std::string obj = requireString(params, "object");
        int index = optionalInt(params, "index", 0);
        return enqueueResult([obj, index](UIContext&) { return rtapi::removeModifier(obj, index); });
    }
    if (method == "modifiers.set_param") {
        std::string obj = requireString(params, "object");
        int index = optionalInt(params, "index", 0);

        std::string name_str = optionalString(params, "name", "");
        const std::string* p_name = params.contains("name") ? &name_str : nullptr;

        bool enabled_val = false;
        const bool* p_enabled = nullptr;
        if (params.contains("enabled")) { enabled_val = params["enabled"].get<bool>(); p_enabled = &enabled_val; }

        int levels_val = 0;
        const int* p_levels = nullptr;
        if (params.contains("levels")) { levels_val = params["levels"].get<int>(); p_levels = &levels_val; }

        int rlevels_val = 0;
        const int* p_rlevels = nullptr;
        if (params.contains("render_levels")) { rlevels_val = params["render_levels"].get<int>(); p_rlevels = &rlevels_val; }

        float smooth_val = 0.0f;
        const float* p_smooth = nullptr;
        if (params.contains("smooth_angle")) { smooth_val = params["smooth_angle"].get<float>(); p_smooth = &smooth_val; }

        return enqueueResult([obj, index, name_str, p_name, enabled_val, p_enabled, levels_val, p_levels, rlevels_val, p_rlevels, smooth_val, p_smooth](UIContext&) {
            return rtapi::updateModifier(obj, index,
                                          p_name ? &name_str : nullptr,
                                          p_enabled ? &enabled_val : nullptr,
                                          p_levels ? &levels_val : nullptr,
                                          p_rlevels ? &rlevels_val : nullptr,
                                          p_smooth ? &smooth_val : nullptr);
        });
    }
    if (method == "modifiers.apply") {
        std::string obj = requireString(params, "object");
        int index = optionalInt(params, "index", 0);
        return enqueueResult([obj, index](UIContext&) { return rtapi::applyModifier(obj, index); });
    }

    // ── Scatter & Foliage System (Faz 5.2c) ─────────────────────────────
    if (method == "scatter.list_groups") {
        return enqueueQuery([](UIContext&) {
            std::vector<rtapi::ScatterGroupInfo> groups;
            rtapi::Result r = rtapi::listScatterGroups(groups);
            if (!r.ok) return json{{"__error", r.error}};
            json arr = json::array();
            for (const auto& g : groups) {
                json sources = json::array();
                for (const auto& s : g.sources) {
                    sources.push_back({{"name", s.name}, {"weight", s.weight},
                                       {"scale_min", s.scale_min}, {"scale_max", s.scale_max},
                                       {"rotation_y", s.rotation_random_y}, {"align_to_normal", s.align_to_normal}});
                }
                arr.push_back({{"id", g.id}, {"name", g.name}, {"target_type", g.target_type},
                               {"target_node_name", g.target_node_name}, {"instance_count", g.instance_count},
                               {"triangle_count", g.triangle_count}, {"sources", sources},
                               {"density_mask", g.density_mask},
                               {"exclusion_mask", g.exclusion_mask},
                               {"exclusion_threshold", g.exclusion_threshold},
                               {"scale_mask", g.scale_mask},
                               {"scale_mask_influence", g.scale_mask_influence},
                               {"splat_include_channel", g.splat_include_channel},
                               {"splat_exclude_channel", g.splat_exclude_channel},
                               {"rayfusion_as_mode", g.rayfusion_as_mode}});
            }
            return arr;
        });
    }
    if (method == "scatter.create_group") {
        std::string name = requireString(params, "name");
        std::string target_node = optionalString(params, "target_node", "");
        std::string target_type = optionalString(params, "target_type", "mesh");
        return enqueueQuery([name, target_node, target_type](UIContext&) {
            rtapi::ScatterGroupInfo info;
            rtapi::Result r = rtapi::createScatterGroup(name, target_node, target_type, info);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"id", info.id}, {"name", info.name}, {"target_type", info.target_type},
                        {"target_node_name", info.target_node_name}, {"instance_count", info.instance_count},
                        {"triangle_count", info.triangle_count}};
        });
    }
    if (method == "scatter.delete_group") {
        std::string group = requireString(params, "group");
        return enqueueResult([group](UIContext&) { return rtapi::deleteScatterGroup(group); });
    }
    if (method == "scatter.clear") {
        std::string group = requireString(params, "group");
        return enqueueResult([group](UIContext&) { return rtapi::clearScatterGroup(group); });
    }
    if (method == "scatter.add_source") {
        std::string group = requireString(params, "group");
        std::string mesh_name = requireString(params, "mesh");
        float weight = optionalFloat(params, "weight", 1.0f);
        float scale_min = optionalFloat(params, "scale_min", 0.8f);
        float scale_max = optionalFloat(params, "scale_max", 1.2f);
        float rot_y = optionalFloat(params, "rotation_y", 360.0f);
        bool align = optionalBool(params, "align_to_normal", true);
        return enqueueResult([group, mesh_name, weight, scale_min, scale_max, rot_y, align](UIContext&) {
            return rtapi::addScatterSource(group, mesh_name, weight, scale_min, scale_max, rot_y, align);
        });
    }
    if (method == "scatter.list_assets") {
        return enqueueQuery([](UIContext&) {
            std::vector<rtapi::FoliageAssetInfo> assets;
            rtapi::Result r = rtapi::listFoliageAssets(assets);
            if (!r.ok) return json{{"__error", r.error}};
            json arr = json::array();
            for (const auto& a : assets) {
                arr.push_back({{"name", a.name}, {"category", a.category}, {"relative_path", a.relative_path}});
            }
            return arr;
        });
    }
    if (method == "scatter.add_library_source") {
        std::string group = requireString(params, "group");
        std::string relative_path = requireString(params, "relative_path");
        const float height = optionalFloat(params, "height_m", -1.0f);
        const float variation = optionalFloat(params, "height_variation", 0.15f);
        const float tilt = optionalFloat(params, "ground_tilt", 0.0f);
        return enqueueResult([group, relative_path, height, variation, tilt](UIContext&) {
            return rtapi::addLibraryScatterSource(group, relative_path, height, variation, tilt);
        });
    }
    if (method == "scatter.set_settings") {
        std::string group = requireString(params, "group");
        rtapi::ScatterGroupSettingsPatch patch;
        // Absent means "leave alone". Writing a default for an unmentioned key
        // would make every partial call silently reset the rest of the group.
        if (params.contains("target_count"))        patch.target_count = params["target_count"].get<int>();
        if (params.contains("seed"))                patch.seed = params["seed"].get<int>();
        if (params.contains("min_distance"))        patch.min_distance = params["min_distance"].get<float>();
        if (params.contains("slope_max"))           patch.slope_max = params["slope_max"].get<float>();
        if (params.contains("height_min"))          patch.height_min = params["height_min"].get<float>();
        if (params.contains("height_max"))          patch.height_max = params["height_max"].get<float>();
        if (params.contains("density_mask"))        patch.density_mask = params["density_mask"].get<std::string>();
        if (params.contains("exclusion_mask"))      patch.exclusion_mask = params["exclusion_mask"].get<std::string>();
        if (params.contains("exclusion_threshold")) patch.exclusion_threshold = params["exclusion_threshold"].get<float>();
        if (params.contains("scale_mask"))          patch.scale_mask = params["scale_mask"].get<std::string>();
        if (params.contains("scale_mask_influence")) patch.scale_mask_influence = params["scale_mask_influence"].get<float>();
        if (params.contains("splat_include_channel")) patch.splat_include_channel = params["splat_include_channel"].get<int>();
        if (params.contains("splat_exclude_channel")) patch.splat_exclude_channel = params["splat_exclude_channel"].get<int>();
        if (params.contains("rayfusion_as_mode"))     patch.rayfusion_as_mode = params["rayfusion_as_mode"].get<std::string>();
        return enqueueResult([group, patch](UIContext&) {
            return rtapi::setScatterGroupSettings(group, patch);
        });
    }
    if (method == "water.get_wind") {
        std::string surface = requireString(params, "surface");
        return enqueueQuery([surface](UIContext&) {
            rtapi::WaterWindInfo w;
            rtapi::Result r = rtapi::getWaterWind(surface, w);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"surface", w.surface}, {"type", w.type},
                        {"inherit_atmosphere", w.inherit_atmosphere},
                        {"wind_source", w.wind_source},
                        {"speed_mps", w.speed_mps},
                        {"direction_degrees", w.direction_degrees},
                        {"effective_speed_mps", w.effective_speed_mps},
                        {"effective_direction_degrees", w.effective_direction_degrees}};
        });
    }
    if (method == "water.set_wind") {
        std::string surface = requireString(params, "surface");
        rtapi::WaterWindPatch patch;
        if (params.contains("inherit_atmosphere")) patch.inherit_atmosphere = params["inherit_atmosphere"].get<bool>();
        if (params.contains("speed_mps"))          patch.speed_mps = params["speed_mps"].get<float>();
        if (params.contains("direction_degrees"))  patch.direction_degrees = params["direction_degrees"].get<float>();
        return enqueueResult([surface, patch](UIContext&) {
            return rtapi::setWaterWind(surface, patch);
        });
    }
    if (method == "scatter.wind_hierarchy") {
        return enqueueQuery([](UIContext&) {
            Backend::FoliageWindStats s;
            rtapi::Result r = rtapi::getScatterWindHierarchy(s);
            if (!r.ok) return json{{"__error", r.error}};
            json sources = json::array();
            for (const auto& x : s.sources) {
                sources.push_back({{"group", x.group}, {"group_id", x.group_id}, {"source", x.source},
                                   {"mode", x.mode}, {"meshes", x.meshes}, {"vertices", x.vertices},
                                   {"islands", x.islands}, {"leaf_islands", x.leaf_islands},
                                   {"wood_islands", x.wood_islands}, {"branches", x.branches},
                                   {"synthetic_branches", x.synthetic_branches},
                                   {"trunk_vertices", x.trunk_vertices},
                                   {"branch_vertices", x.branch_vertices},
                                   {"leaf_vertices", x.leaf_vertices}, {"lod_records", x.lod_records},
                                   {"height", x.height}, {"trunk_radius", x.trunk_radius},
                                   {"canopy_factor", x.canopy_factor}, {"build_ms", x.build_ms},
                                   {"cached", x.cached}});
            }
            return json{{"gpu_wind", s.gpu_wind}, {"active", s.active}, {"plants", s.plants},
                        {"grass_instances", s.grass_instances}, {"groups", s.groups},
                        {"records", s.records}, {"header_only_records", s.header_only_records},
                        {"static_bytes", s.static_bytes}, {"sources", sources}};
        });
    }
    if (method == "scatter.wind_probe") {
        const std::string group = params.contains("group") && params["group"].is_string()
                                      ? params["group"].get<std::string>() : std::string();
        const int instance = params.value("instance", 0);
        const int plantFirst = params.value("plant_first", -1);
        const int count = params.value("count", 1);
        return enqueueQuery([group, instance, plantFirst, count](UIContext&) {
            rtapi::ScatterWindProbeResult res;
            rtapi::Result r = rtapi::probeScatterWind(group, instance, plantFirst, count, res);
            if (!r.ok) return json{{"__error", r.error}};
            json samples = json::array();
            for (const auto& p : res.samples) {
                samples.push_back({{"plant", p.plant}, {"group_id", p.group_id},
                                   {"instance", p.instance},
                                   {"theta", {p.theta[0], p.theta[1]}},
                                   {"theta_deg", std::sqrt(p.theta[0] * p.theta[0] + p.theta[1] * p.theta[1]) * 57.29578f},
                                   {"omega", {p.omega[0], p.omega[1]}},
                                   {"load", p.load}, {"phase", p.phase}, {"gust", p.gust},
                                   {"cross_gust", p.cross_gust},
                                   {"force_dir", {p.force_dir[0], p.force_dir[1]}},
                                   {"last_time", p.last_time}, {"initialized", p.initialized},
                                   {"height", p.height}, {"natural_hz", p.natural_hz},
                                   {"compliance", p.compliance}});
            }
            return json{{"armed", res.armed}, {"armed_first", res.armed_first},
                        {"armed_count", res.armed_count}, {"samples", samples}};
        });
    }
    if (method == "scatter.get_wind") {
        std::string group = requireString(params, "group");
        return enqueueQuery([group](UIContext&) {
            rtapi::ScatterWindInfo w;
            rtapi::Result r = rtapi::getScatterWind(group, w);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"enabled", w.enabled},
                        {"inherit_atmosphere", w.inherit_atmosphere},
                        {"wind_source", w.wind_source},
                        {"speed", w.speed}, {"strength", w.strength},
                        {"turbulence", w.turbulence}, {"wave_size", w.wave_size},
                        {"direction", vec3ToJson(w.direction)},
                        {"reference_wind_mps", w.reference_wind_mps},
                        {"effective_speed", w.effective_speed},
                        {"effective_strength", w.effective_strength},
                        {"effective_direction", vec3ToJson(w.effective_direction)},
                        {"local_shadow_invalidation", w.local_shadow_invalidation},
                        {"local_shadow_invalidation_source", w.local_shadow_invalidation_source},
                        {"lod_distance", w.lod_distance}, {"lod_fade", w.lod_fade},
                        {"lod_min_screen_size", w.lod_min_screen_size},
                        {"trunk_bend", w.trunk_bend}, {"branch_bend", w.branch_bend},
                        {"leaf_flutter", w.leaf_flutter}, {"sway_frequency", w.sway_frequency}};
        });
    }
    if (method == "scatter.set_wind") {
        std::string group = requireString(params, "group");
        rtapi::ScatterWindPatch patch;
        if (params.contains("enabled"))            patch.enabled = params["enabled"].get<bool>();
        if (params.contains("inherit_atmosphere")) patch.inherit_atmosphere = params["inherit_atmosphere"].get<bool>();
        if (params.contains("speed"))              patch.speed = params["speed"].get<float>();
        if (params.contains("strength"))           patch.strength = params["strength"].get<float>();
        if (params.contains("turbulence"))         patch.turbulence = params["turbulence"].get<float>();
        if (params.contains("wave_size"))          patch.wave_size = params["wave_size"].get<float>();
        if (params.contains("direction"))          patch.direction = requireVec3(params, "direction");
        if (params.contains("local_shadow_invalidation"))
            patch.local_shadow_invalidation = requireString(params, "local_shadow_invalidation");
        if (params.contains("lod_distance"))        patch.lod_distance = params["lod_distance"].get<float>();
        if (params.contains("lod_fade"))            patch.lod_fade = params["lod_fade"].get<float>();
        if (params.contains("lod_min_screen_size")) patch.lod_min_screen_size = params["lod_min_screen_size"].get<float>();
        if (params.contains("trunk_bend"))          patch.trunk_bend = params["trunk_bend"].get<float>();
        if (params.contains("branch_bend"))         patch.branch_bend = params["branch_bend"].get<float>();
        if (params.contains("leaf_flutter"))        patch.leaf_flutter = params["leaf_flutter"].get<float>();
        if (params.contains("sway_frequency"))      patch.sway_frequency = params["sway_frequency"].get<float>();
        return enqueueResult([group, patch](UIContext&) {
            return rtapi::setScatterWind(group, patch);
        });
    }
    if (method == "scatter.get_lod") {
        std::string group = requireString(params, "group");
        return enqueueQuery([group](UIContext&) {
            rtapi::ScatterLodInfo l;
            rtapi::Result r = rtapi::getScatterLod(group, l);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"mode", l.mode}, {"foliage", l.foliage},
                        {"built_meshes", json::parse(l.built_meshes_json)},
                        {"lod1_px", l.lod1_px}, {"lod2_px", l.lod2_px},
                        {"proxy_px", l.proxy_px}, {"cull_px", l.cull_px},
                        {"lod1_keep", l.lod1_keep}, {"lod2_keep", l.lod2_keep},
                        {"effective_enabled", l.effective_enabled},
                        {"effective_lod1_px", l.effective_lod1_px},
                        {"effective_lod2_px", l.effective_lod2_px},
                        {"effective_proxy_px", l.effective_proxy_px},
                        {"effective_cull_px", l.effective_cull_px},
                        {"effective_lod1_keep", l.effective_lod1_keep},
                        {"effective_lod2_keep", l.effective_lod2_keep}};
        });
    }
    if (method == "scatter.set_lod") {
        std::string group = requireString(params, "group");
        rtapi::ScatterLodPatch patch;
        if (params.contains("mode"))      patch.mode = requireString(params, "mode");
        if (params.contains("lod1_px"))   patch.lod1_px = requireFloat(params, "lod1_px");
        if (params.contains("lod2_px"))   patch.lod2_px = requireFloat(params, "lod2_px");
        if (params.contains("proxy_px"))  patch.proxy_px = requireFloat(params, "proxy_px");
        if (params.contains("cull_px"))   patch.cull_px = requireFloat(params, "cull_px");
        if (params.contains("lod1_keep")) patch.lod1_keep = requireFloat(params, "lod1_keep");
        if (params.contains("lod2_keep")) patch.lod2_keep = requireFloat(params, "lod2_keep");
        return enqueueQuery([group, patch](UIContext&) {
            int changed = 0;
            rtapi::Result r = rtapi::setScatterLod(group, patch, changed);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"changed_groups", changed}};
        });
    }
    if (method == "scatter.get_shadow") {
        std::string group = requireString(params, "group");
        return enqueueQuery([group](UIContext&) {
            rtapi::ScatterShadowInfo s;
            rtapi::Result r = rtapi::getScatterShadow(group, s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"mode", s.mode}, {"foliage", s.foliage},
                        {"distance_m", s.distance_m}, {"lod_bias", s.lod_bias},
                        {"effective_mode", s.effective_mode},
                        {"effective_distance_m", s.effective_distance_m},
                        {"effective_lod_bias", s.effective_lod_bias}};
        });
    }
    if (method == "scatter.set_shadow") {
        std::string group = requireString(params, "group");
        rtapi::ScatterShadowPatch patch;
        if (params.contains("mode"))       patch.mode = requireString(params, "mode");
        if (params.contains("distance_m")) patch.distance_m = requireFloat(params, "distance_m");
        if (params.contains("lod_bias"))   patch.lod_bias = requireInt(params, "lod_bias");
        return enqueueQuery([group, patch](UIContext&) {
            int changed = 0;
            rtapi::Result r = rtapi::setScatterShadow(group, patch, changed);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"changed_groups", changed}};
        });
    }
    if (method == "scatter.fill") {
        std::string group = requireString(params, "group");
        return enqueueQuery([group](UIContext&) {
            int spawned = 0;
            rtapi::Result r = rtapi::fillScatterGroup(group, spawned);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"spawned", spawned}};
        });
    }

    // ── Physics Engine (Faz 5.3a) ────────────────────────────────────────
    if (method == "physics.get_body") {
        std::string obj = requireString(params, "object");
        return enqueueQuery([obj](UIContext&) {
            rtapi::PhysicsBodyInfo info;
            rtapi::Result r = rtapi::getPhysicsBody(obj, info);
            if (!r.ok) return json{{"__error", r.error}};
            json out{{"object_name", info.object_name}, {"kind", info.kind},
                     {"render_writeback", info.render_writeback},
                     {"motion_type", info.motion_type}, {"shape", info.shape},
                     {"enabled", info.enabled}, {"mass", info.mass},
                     {"friction", info.friction}, {"restitution", info.restitution},
                     {"linear_damping", info.linear_damping}, {"angular_damping", info.angular_damping},
                     {"gravity_scale", info.gravity_scale}};
            appendColliderFitJson(out, info);
            return out;
        });
    }
    if (method == "physics.add_body") {
        static const std::unordered_set<std::string> kAllowedAddBodyKeys = {
            "object", "kind", "motion_type", "shape", "mass", "render_writeback",
            "collider_fit", "collider_center", "collider_half_extents"
        };
        for (auto it = params.begin(); it != params.end(); ++it) {
            if (!kAllowedAddBodyKeys.count(it.key())) {
                throw std::runtime_error("physics.add_body: unknown parameter '" + it.key() +
                                         "' (use physics.set_body_material for friction/restitution)");
            }
        }
        std::string obj = requireString(params, "object");
        std::string kind = optionalString(params, "kind", "rigid");
        std::string motion_type = optionalString(params, "motion_type", "dynamic");
        std::string shape = optionalString(params, "shape", "box");
        float mass = optionalFloat(params, "mass", 1.0f);
        std::string render_writeback = optionalString(params, "render_writeback", "bake");
        // Optional collider fit ("auto" default | "manual" + centre/half extents,
        // object space). Types are validated here; values by rtapi.
        const bool has_fit = params.contains("collider_fit");
        const bool has_center = params.contains("collider_center");
        const bool has_half = params.contains("collider_half_extents");
        std::string fit = optionalString(params, "collider_fit", "auto");
        Vec3 fit_center = optionalVec3(params, "collider_center");
        Vec3 fit_half = optionalVec3(params, "collider_half_extents", Vec3(0.5f, 0.5f, 0.5f));
        return enqueueQuery([obj, kind, motion_type, shape, mass, render_writeback,
                             has_fit, has_center, has_half, fit, fit_center, fit_half](UIContext&) {
            rtapi::PhysicsBodyInfo info;
            rtapi::Result r = rtapi::addPhysicsBody(obj, kind, motion_type, shape, mass, info,
                                                    render_writeback);
            if (!r.ok) return json{{"__error", r.error}};
            if (has_fit || has_center || has_half) {
                r = rtapi::setPhysicsColliderFit(obj, has_fit ? &fit : nullptr,
                                                 has_center ? &fit_center : nullptr,
                                                 has_half ? &fit_half : nullptr, info);
                if (!r.ok) return json{{"__error", r.error}};
            }
            json out{{"object_name", info.object_name}, {"kind", info.kind},
                     {"render_writeback", info.render_writeback},
                     {"motion_type", info.motion_type}, {"shape", info.shape},
                     {"enabled", info.enabled}, {"mass", info.mass}};
            appendColliderFitJson(out, info);
            return out;
        });
    }
    if (method == "physics.set_body_material") {
        static const std::unordered_set<std::string> kAllowedMatKeys = {
            "object", "friction", "restitution"
        };
        for (auto it = params.begin(); it != params.end(); ++it) {
            if (!kAllowedMatKeys.count(it.key())) {
                throw std::runtime_error("physics.set_body_material: unknown parameter '" + it.key() + "'");
            }
        }
        std::string obj = requireString(params, "object");
        const bool has_friction = params.contains("friction");
        const bool has_restitution = params.contains("restitution");
        if (!has_friction && !has_restitution) {
            throw std::runtime_error("physics.set_body_material needs friction and/or restitution");
        }
        float friction = has_friction ? optionalFloat(params, "friction", 0.5f) : 0.5f;
        float restitution = has_restitution ? optionalFloat(params, "restitution", 0.2f) : 0.2f;
        if (has_friction && (!std::isfinite(friction) || friction < 0.0f || friction > 5.0f)) {
            throw std::runtime_error("physics.set_body_material: friction must be in [0, 5]");
        }
        if (has_restitution && (!std::isfinite(restitution) || restitution < 0.0f || restitution > 1.0f)) {
            throw std::runtime_error("physics.set_body_material: restitution must be in [0, 1]");
        }
        return enqueueQuery([obj, has_friction, has_restitution, friction, restitution](UIContext&) {
            rtapi::Result r = rtapi::updatePhysicsBody(
                obj, nullptr, nullptr, nullptr, nullptr, nullptr,
                has_friction ? &friction : nullptr,
                has_restitution ? &restitution : nullptr);
            if (!r.ok) return json{{"__error", r.error}};
            rtapi::PhysicsBodyInfo info;
            r = rtapi::getPhysicsBody(obj, info);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"object_name", info.object_name},
                        {"friction", info.friction},
                        {"restitution", info.restitution}};
        });
    }
    if (method == "physics.set_collider_fit") {
        std::string obj = requireString(params, "object");
        const bool has_fit = params.contains("collider_fit");
        const bool has_center = params.contains("collider_center");
        const bool has_half = params.contains("collider_half_extents");
        if (!has_fit && !has_center && !has_half)
            throw std::runtime_error("physics.set_collider_fit needs collider_fit, collider_center or collider_half_extents");
        std::string fit = optionalString(params, "collider_fit", "auto");
        Vec3 fit_center = optionalVec3(params, "collider_center");
        Vec3 fit_half = optionalVec3(params, "collider_half_extents", Vec3(0.5f, 0.5f, 0.5f));
        return enqueueQuery([obj, has_fit, has_center, has_half, fit, fit_center, fit_half](UIContext&) {
            rtapi::PhysicsBodyInfo info;
            rtapi::Result r = rtapi::setPhysicsColliderFit(obj, has_fit ? &fit : nullptr,
                                                           has_center ? &fit_center : nullptr,
                                                           has_half ? &fit_half : nullptr, info);
            if (!r.ok) return json{{"__error", r.error}};
            json out{{"object_name", info.object_name}, {"shape", info.shape}};
            appendColliderFitJson(out, info);
            return out;
        });
    }
    if (method == "physics.remove_body") {
        std::string obj = requireString(params, "object");
        return enqueueResult([obj](UIContext&) { return rtapi::removePhysicsBody(obj); });
    }
    if (method == "physics.reset") {
        return enqueueResult([](UIContext&) { return rtapi::resetPhysicsSimulation(); });
    }
    if (method == "sim.control_state") {
        return enqueueQuery([](UIContext&) {
            rtapi::SimControlStateInfo info;
            rtapi::Result r = rtapi::getSimControlState(info);
            if (!r.ok) return json{{"__error", r.error}};
            // ★ `epoch` is the load-bearing field. Read it before and after a
            // measurement; if it changed, something re-posed the solvers under
            // you and the numbers you just read are not a physics result.
            return json{{"epoch", info.epoch},
                        {"driver", info.driver},
                        {"script_driving", info.script_driving},
                        {"script_sim_seconds", info.script_sim_seconds},
                        {"frame", info.frame},
                        {"playing", info.playing},
                        // ★★★★ Fluid domains the most recent auto-reset wiped
                        // and did not refill (one-shot seed, no reseed
                        // recipe) — see docs/dev/NEXT_BUILD_CHECKS.md §A1.
                        {"dropped_seeds", info.dropped_seeds},
                        {"last_rewind", info.last_rewind_valid
                            ? json{{"frame", info.last_rewind_frame},
                                   {"first_changed_part", info.last_rewind_part},
                                   {"absorbed", info.last_rewind_absorbed},
                                   {"fluid_affected", info.last_rewind_fluid_affected}}
                            : json(nullptr)},
                        {"rewind_history", [&info] {
                            json rows = json::array();
                            for (const auto& r : info.rewind_history) {
                                rows.push_back({{"frame", r.frame},
                                                {"first_changed_part", r.first_changed_part},
                                                {"absorbed", r.absorbed},
                                                {"fluid_affected", r.fluid_affected}});
                            }
                            return rows;
                        }()}};
        });
    }
    if (method == "physics.step") {
        float dt = optionalFloat(params, "dt", 0.0166667f);
        return enqueueResult([dt](UIContext&) { return rtapi::stepPhysicsSimulation(dt); });
    }
    if (method == "physics.set_gravity") {
        Vec3 g = requireVec3(params, "gravity");
        return enqueueResult([g](UIContext&) { return rtapi::setPhysicsGravity(g); });
    }
    json physics_runtime_result;
    if (dispatchPhysicsRuntimeIpc(method, params,
            [](RtIpcPaintWetQuery query) { return enqueueQuery(std::move(query)); },
            physics_runtime_result)) {
        return physics_runtime_result;
    }
    json fracture_result;
    if (dispatchFractureIpc(
            method, params,
            [](RtIpcFractureQuery query) { return enqueueQuery(std::move(query)); },
            fracture_result)) {
        return fracture_result;
    }
    json paint_wet_result;
    json body_game_result;
    const RtIpcPaintWetEnqueue body_game_enqueue =
        [](RtIpcPaintWetQuery query) { return enqueueQuery(std::move(query)); };
    if (dispatchBodyPoseIpc(method, params, body_game_enqueue, body_game_result) ||
        dispatchGameIpc(method, params, body_game_enqueue, body_game_result)) {
        return body_game_result;
    }
    json physical_animation_result;
    if (dispatchPhysicalAnimationIpc(
            method, params,
            [](RtIpcPhysicalAnimationQuery query) {
                return enqueueQuery(std::move(query));
            },
            physical_animation_result)) {
        return physical_animation_result;
    }
    json bone_attachment_result;
    if (dispatchBoneAttachmentIpc(
            method, params,
            [](RtIpcBoneAttachmentQuery query) {
                return enqueueQuery(std::move(query));
            },
            bone_attachment_result)) {
        return bone_attachment_result;
    }
    if (dispatchPaintWetIpc(
            method, params,
            [](RtIpcPaintWetQuery query) { return enqueueQuery(std::move(query)); },
            paint_wet_result)) {
        return paint_wet_result;
    }
    json particle_result;
    if (dispatchParticleIpc(
            method, params,
            [](RtIpcParticleQuery query) { return enqueueQuery(std::move(query)); },
            particle_result)) {
        return particle_result;
    }
    json kinematic_collider_result;
    if (dispatchKinematicColliderIpc(
            method, params,
            [](RtIpcKinematicColliderQuery query) {
                return enqueueQuery(std::move(query));
            },
            kinematic_collider_result)) {
        return kinematic_collider_result;
    }

    // ── Fluid Simulation Engine (Faz 5.3b) ──────────────────────────────
    if (method == "fluid.create_domain" || method == "gas.create_domain") {
        std::string default_type = (method == "gas.create_domain") ? "gas" : "fluid";
        std::string name = optionalString(params, "name", default_type == "gas" ? "GasDomain" : "Fluid");
        std::string type = optionalString(params, "type", default_type);
        Vec3 dmin = optionalVec3(params, "domain_min", Vec3(-1.0f, 0.0f, -1.0f));
        Vec3 dmax = optionalVec3(params, "domain_max", Vec3(1.0f, 2.0f, 1.0f));
        float vs = optionalFloat(params, "voxel_size", 0.05f);
        return enqueueQuery([name, dmin, dmax, vs, type](UIContext&) {
            rtapi::FluidDomainInfo info;
            rtapi::Result r = rtapi::createFluidDomain(name, dmin, dmax, vs, type, info);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"id", info.id}, {"name", info.name}, {"type", info.type},
                        {"phases", info.phases}, {"voxel_size", info.voxel_size},
                        {"particle_count", info.particle_count},
                        {"fluid_model_particles", info.fluid_model_particles},
                        {"granular_model_particles", info.granular_model_particles},
                        {"elastic_model_particles", info.elastic_model_particles},
                        {"unresolved_model_particles", info.unresolved_model_particles},
                        {"active_density_cells", info.active_density_cells}, {"max_density", info.max_density},
                        {"gas_phase_mass_kg", info.gas_phase_mass_kg}, {"gas_phase_energy_j", info.gas_phase_energy_j},
                        {"gas_phase_active_cells", info.gas_phase_active_cells},
                        {"gas_condensate_kg", info.gas_condensate_kg},
                        {"gas_condensate_cells", info.gas_condensate_cells},
                        {"gas_condensate_mean_kg_m3", info.gas_condensate_mean_kg_m3},
                        {"saturation_measured", info.saturation_measured},
                        {"condensable_substance", info.condensable_substance},
                        {"fog_condensed_kg", info.fog_condensed_kg},
                        {"fog_evaporated_kg", info.fog_evaporated_kg},
                        {"fog_latent_to_air_j", info.fog_latent_to_air_j},
                        {"rained_kg", info.rained_kg},
                        {"rain_parcels", info.rain_parcels},
                        {"fog_autoconverted_kg", info.fog_autoconverted_kg},
                        {"rain_absorbed_kg", info.rain_absorbed_kg},
                        {"gas_rain_kg", info.gas_rain_kg},
                        {"gas_rain_cells", info.gas_rain_cells},
                        {"gas_foreign_kg", info.gas_foreign_kg},
                        {"gas_foreign_cells", info.gas_foreign_cells},
                        {"gas_rain_centroid", json::array({info.gas_rain_centroid.x, info.gas_rain_centroid.y, info.gas_rain_centroid.z})},
                        {"gas_phase_mass_centroid", json::array({
                            info.gas_phase_mass_centroid.x,
                            info.gas_phase_mass_centroid.y,
                            info.gas_phase_mass_centroid.z})},
                        {"live_state", info.live_state}, {"render_mode", info.render_mode}};
        });
    }
    if (method == "fluid.get" || method == "gas.get") {
        std::string domain = requireString(params, "domain");
        return enqueueQuery([domain](UIContext&) {
            rtapi::FluidDomainInfo info;
            rtapi::Result r = rtapi::getFluidDomain(domain, info);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"id", info.id}, {"name", info.name}, {"type", info.type},
                        {"phases", info.phases},
                        {"domain_min", json::array({info.domain_min.x, info.domain_min.y, info.domain_min.z})},
                        {"domain_max", json::array({info.domain_max.x, info.domain_max.y, info.domain_max.z})},
                        {"voxel_size", info.voxel_size}, {"particle_count", info.particle_count},
                        {"fluid_model_particles", info.fluid_model_particles},
                        {"granular_model_particles", info.granular_model_particles},
                        {"elastic_model_particles", info.elastic_model_particles},
                        {"unresolved_model_particles", info.unresolved_model_particles},
                        {"active_density_cells", info.active_density_cells}, {"max_density", info.max_density},
                        {"gas_phase_mass_kg", info.gas_phase_mass_kg}, {"gas_phase_energy_j", info.gas_phase_energy_j},
                        {"gas_phase_active_cells", info.gas_phase_active_cells},
                        {"gas_condensate_kg", info.gas_condensate_kg},
                        {"gas_condensate_cells", info.gas_condensate_cells},
                        {"gas_condensate_mean_kg_m3", info.gas_condensate_mean_kg_m3},
                        {"saturation_measured", info.saturation_measured},
                        {"condensable_substance", info.condensable_substance},
                        {"fog_condensed_kg", info.fog_condensed_kg},
                        {"fog_evaporated_kg", info.fog_evaporated_kg},
                        {"fog_latent_to_air_j", info.fog_latent_to_air_j},
                        {"rained_kg", info.rained_kg},
                        {"rain_parcels", info.rain_parcels},
                        {"fog_autoconverted_kg", info.fog_autoconverted_kg},
                        {"rain_absorbed_kg", info.rain_absorbed_kg},
                        {"gas_rain_kg", info.gas_rain_kg},
                        {"gas_rain_cells", info.gas_rain_cells},
                        {"gas_foreign_kg", info.gas_foreign_kg},
                        {"gas_foreign_cells", info.gas_foreign_cells},
                        {"gas_rain_centroid", json::array({info.gas_rain_centroid.x, info.gas_rain_centroid.y, info.gas_rain_centroid.z})},
                        {"gas_phase_mass_centroid", json::array({
                            info.gas_phase_mass_centroid.x,
                            info.gas_phase_mass_centroid.y,
                            info.gas_phase_mass_centroid.z})},
                        {"live_state", info.live_state},
                        {"render_mode", info.render_mode}, {"backend", info.backend},
                        {"boundary", info.boundary}, {"default_substance", info.default_substance},
                        {"kinematic_viscosity", info.kinematic_viscosity},
                        {"viscosity_sweeps", info.viscosity_sweeps},
                        {"viscosity_wall_slip", info.viscosity_wall_slip},
                        {"liquid_physics_substance", info.liquid_physics_substance},
                        {"granular_enabled", info.granular_enabled},
                        {"granular_friction_angle", info.granular_friction_angle_degrees},
                        {"granular_cohesion", info.granular_cohesion},
                        {"granular_dilatancy", info.granular_dilatancy_degrees},
                        {"granular_young_modulus", info.granular_young_modulus},
                        {"granular_poisson_ratio", info.granular_poisson_ratio},
                        {"granular_tensile_cutoff", info.granular_tensile_cutoff},
                        {"granular_hardening", info.granular_hardening},
                        {"granular_compaction_hardening", info.granular_compaction_hardening},
                        {"granular_compaction_limit", info.granular_compaction_limit},
                        {"granular_fracture_strain", info.granular_fracture_strain},
                        {"granular_damage_rate", info.granular_damage_rate},
                        {"granular_healing_rate", info.granular_healing_rate},
                        {"granular_rebonding", info.granular_rebonding},
                        {"granular_snow_plasticity", info.granular_snow_plasticity},
                        {"granular_snow_critical_compression", info.granular_snow_critical_compression},
                        {"granular_snow_critical_stretch", info.granular_snow_critical_stretch},
                        {"granular_snow_hardening", info.granular_snow_hardening},
                        {"granular_snow_max_hardening", info.granular_snow_max_hardening},
                        {"granular_snow_min_hardening", info.granular_snow_min_hardening},
                        {"granular_snow_heterogeneity", info.granular_snow_heterogeneity},
                        {"granular_snow_clump_size", info.granular_snow_clump_size},
                        {"granular_density", info.granular_density},
                        {"granular_predicted_substeps", info.granular_predicted_substeps},
                        {"granular_wave_speed_m_s", info.granular_wave_speed_m_s},
                        {"granular_sizing_young_modulus", info.granular_sizing_young_modulus},
                        {"granular_frame_dt", info.granular_frame_dt},
                        {"granular_max_solver_substeps", info.granular_max_solver_substeps},
                        {"granular_softening_temperature", info.granular_softening_temperature},
                        {"granular_softening_range", info.granular_softening_range},
                        {"granular_residual_strength", info.granular_residual_strength},
                        {"granular_tack_peak", info.granular_tack_peak},
                        {"granular_thermal_conductivity", info.granular_thermal_conductivity},
                        {"surface_resolution_multiplier", info.surface_resolution_multiplier},
                        {"kernel_radius_voxels", info.kernel_radius_voxels},
                        {"particle_radius_voxels", info.particle_radius_voxels},
                        {"narrow_band_voxels", info.narrow_band_voxels},
                        {"smoothing_iterations", info.smoothing_iterations},
                        {"anisotropy_enabled", info.anisotropy_enabled},
                        {"anisotropy_radius_voxels", info.anisotropy_radius_voxels},
                        {"anisotropy_max_stretch", info.anisotropy_max_stretch},
                        {"anisotropy_neighbor_min", info.anisotropy_neighbor_min},
                        {"position_smoothing", info.position_smoothing},
                        {"surface_measured", info.surface_measured},
                        {"surface_grid_dim", json::array({info.surface_grid_dim[0], info.surface_grid_dim[1], info.surface_grid_dim[2]})},
                        {"surface_voxel", info.surface_voxel},
                        {"surface_build_ms", info.surface_build_ms},
                        {"surface_bin_ms", info.surface_bin_ms},
                        {"surface_anisotropy_ms", info.surface_anisotropy_ms},
                        {"surface_schedule_ms", info.surface_schedule_ms},
                        {"surface_gather_ms", info.surface_gather_ms},
                        {"surface_smooth_ms", info.surface_smooth_ms},
                        {"surface_active_cells", info.surface_active_cells},
                        {"surface_work_cells", info.surface_work_cells},
                        {"surface_bin_cells", info.surface_bin_cells},
                        {"surface_gpu", info.surface_gpu},
                        {"surface_route", info.surface_route},
                        {"surface_gpu_status", info.surface_gpu_status},
                        {"surface_upload_bytes", info.surface_upload_bytes},
                        {"surface_download_bytes", info.surface_download_bytes},
                        {"thermal_liquid_enabled", info.thermal_liquid_enabled},
                        {"fog_autoconversion_kg_m3", info.fog_autoconversion_kg_m3},
                        {"fog_autoconversion_rate", info.fog_autoconversion_rate},
                        {"fog_ceiling_kg_m3", info.fog_ceiling_kg_m3},
                        {"thermal_ambient_kelvin", info.thermal_ambient_kelvin},
                        {"thermal_measured", info.thermal_measured},
                        {"thermal_frozen_particles", info.thermal_frozen_particles},
                        {"thermal_froze_this_frame", info.thermal_froze_this_frame},
                        {"thermal_melted_this_frame", info.thermal_melted_this_frame},
                        {"thermal_cold_unsupported", info.thermal_cold_unsupported},
                        {"thermal_mushy_particles", info.thermal_mushy_particles},
                        {"thermal_fusion_released_j", info.thermal_fusion_released_j},
                        {"thermal_fusion_absorbed_j", info.thermal_fusion_absorbed_j},
                        {"thermal_air_cooled_particles", info.thermal_air_cooled_particles},
                        {"thermal_field_heated_particles", info.thermal_field_heated_particles},
                        {"thermal_convecting_particles", info.thermal_convecting_particles},
                        {"thermal_conducting_cells", info.thermal_conducting_cells},
                        {"thermal_gas_exchange_particles", info.thermal_gas_exchange_particles},
                        {"thermal_heat_to_gas_j", info.thermal_heat_to_gas_j},
                        {"thermal_evaporated_kg", info.thermal_evaporated_kg},
                        {"thermal_condensed_kg", info.thermal_condensed_kg},
                        {"thermal_condensation_splits", info.thermal_condensation_splits},
                        {"thermal_solid_contact_particles", info.thermal_solid_contact_particles},
                        {"thermal_heat_to_solid_j", info.thermal_heat_to_solid_j},
                        {"thermal_heat_to_ambient_j", info.thermal_heat_to_ambient_j},
                        {"settle_on_seed", info.settle_on_seed},
                        {"settle_max_steps", info.settle_max_steps},
                        {"settle_displacement_m", info.settle_displacement_m},
                        {"settle_pending", info.settle_pending},
                        {"settle_ran", info.settle_ran},
                        {"settle_converged", info.settle_converged},
                        {"settle_plateau", info.settle_plateau},
                        {"settle_steps", info.settle_steps},
                        {"settle_particles", info.settle_particles},
                        {"settle_first_p95_m", info.settle_first_p95_m},
                        {"settle_residual_p95_m", info.settle_residual_p95_m},
                        {"settle_ms", info.settle_ms},
                        {"live_max_speed_m_s", info.live_max_speed_m_s},
                        {"live_mean_speed_m_s", info.live_mean_speed_m_s},
                        {"live_motion_samples", info.live_motion_samples},
                        {"live_motion_mean_m", info.live_motion_mean_m},
                        {"live_motion_p95_m", info.live_motion_p95_m},
                        {"live_motion_max_m", info.live_motion_max_m},
                        {"pressure_iterations", info.pressure_iterations},
                        {"pressure_iterations_grid_scaled", info.pressure_iterations_grid_scaled},
                        {"pressure_relative_residual", info.pressure_relative_residual},
                        {"pressure_cg_iterations", info.pressure_cg_iterations},
                        {"pressure_cg_max_iterations", info.pressure_cg_max_iterations},
                        {"pressure_cg_final_relative_residual", info.pressure_cg_final_relative_residual},
                        {"pressure_cg_multigrid", info.pressure_cg_multigrid},
                        {"seed_mode", info.seed_mode},
                {"seed_mesh_object", info.seed_mesh_object},
                {"seed_error", info.seed_error},
                        {"seed_min", json::array({info.seed_min.x, info.seed_min.y, info.seed_min.z})},
                        {"seed_max", json::array({info.seed_max.x, info.seed_max.y, info.seed_max.z})},
                        {"seed_particles_per_cell", info.seed_particles_per_cell},
                        {"seed_grain_saturation", info.seed_grain_saturation},
                        {"seed_fill_level", info.seed_fill_level},
                        {"seed_ran", info.seed_ran},
                        {"seed_truncated", info.seed_truncated},
                        {"seed_requested_particles", info.seed_requested_particles},
                        {"seed_emitted_particles", info.seed_emitted_particles},
                        {"seed_top_y", info.seed_top_y},
                        {"seed_region_top_y", info.seed_region_top_y},
                        {"thermal_contact_shell_kelvin", info.thermal_contact_shell_kelvin},
                        {"thermal_contact_parcel_kelvin", info.thermal_contact_parcel_kelvin},
                        {"thermal_contact_shell_cells", info.thermal_contact_shell_cells},
                        {"thermal_grain_measured", info.thermal_grain_measured},
                        {"thermal_grain_count", info.thermal_grain_count},
                        {"thermal_grain_wetted", info.thermal_grain_wetted},
                        {"thermal_grain_min_kelvin", info.thermal_grain_min_kelvin},
                        {"thermal_grain_mean_kelvin", info.thermal_grain_mean_kelvin},
                        {"thermal_grain_max_kelvin", info.thermal_grain_max_kelvin},
                        {"thermal_grain_heat_to_liquid_j", info.thermal_grain_heat_to_liquid_j},
                        {"thermal_in_cell_mixed_cells", info.thermal_in_cell_mixed_cells},
                        {"thermal_in_cell_heat_j", info.thermal_in_cell_heat_j},
                        {"thermal_grain_heat_to_gas_j", info.thermal_grain_heat_to_gas_j},
                        {"thermal_grain_heat_to_walls_j", info.thermal_grain_heat_to_walls_j},
                        {"thermal_grain_energy_residual_j", info.thermal_grain_energy_residual_j},
                        {"thermal_grain_ms", info.thermal_grain_ms},
                        {"thermal_grain_air_humid", info.thermal_grain_air_humid},
                        {"thermal_contact_cooled_particles", info.thermal_contact_cooled_particles},
                        {"thermal_min_kelvin", info.thermal_min_kelvin},
                        {"thermal_mean_kelvin", info.thermal_mean_kelvin},
                        {"thermal_max_kelvin", info.thermal_max_kelvin},
                        {"thermal_viscosity_field", info.thermal_viscosity_field},
                        {"thermal_min_viscosity", info.thermal_min_viscosity},
                        {"thermal_max_viscosity", info.thermal_max_viscosity},
                        {"granular_yielded", info.granular_yielded_particles},
                        {"granular_detached", info.granular_detached_particles},
                        {"granular_invalid", info.granular_invalid_particles},
                        {"granular_sleeping", info.granular_sleeping_particles},
                        {"granular_damaged", info.granular_damaged_particles},
                        {"granular_damage_over_10", info.granular_damage_over_10_particles},
                        {"granular_damage_over_50", info.granular_damage_over_50_particles},
                        {"granular_damage_over_90", info.granular_damage_over_90_particles},
                        {"granular_max_yield", info.granular_max_yield},
                        {"granular_max_plastic", info.granular_max_plastic_increment},
                        {"granular_max_accumulated_plastic", info.granular_max_accumulated_plastic},
                        {"granular_mean_accumulated_plastic", info.granular_mean_accumulated_plastic},
                        {"granular_max_fracture_history", info.granular_max_fracture_history},
                        {"granular_mean_fracture_history", info.granular_mean_fracture_history},
                        {"granular_max_damage", info.granular_max_damage},
                        {"granular_mean_damage", info.granular_mean_damage},
                        {"granular_requested_young_modulus", info.granular_requested_young_modulus},
                        {"granular_effective_young_modulus", info.granular_effective_young_modulus},
                        {"granular_required_substeps", info.granular_required_substeps},
                        {"mpm_law", info.mpm_law},
                        {"granular_solver_substeps", info.granular_solver_substeps},
                        {"granular_stiffness_capped", info.granular_stiffness_capped},
                        {"granular_wave_substeps", info.granular_wave_substeps},
                        {"granular_strain_substeps", info.granular_strain_substeps},
                        {"granular_strain_rate", info.granular_strain_rate},
                        {"granular_strain_limited", info.granular_strain_limited_particles},
                        {"granular_compaction_capped", info.granular_compaction_capped_particles},
                        {"granular_hardening_capped", info.granular_hardening_capped_particles},
                        {"granular_min_plastic_jacobian", info.granular_min_plastic_jacobian},
                        {"granular_max_plastic_jacobian", info.granular_max_plastic_jacobian},
                        {"granular_mean_plastic_jacobian", info.granular_mean_plastic_jacobian},
                        {"granular_counted", info.granular_counted_particles},
                        {"granular_material_measured", info.granular_material_measured},
                        {"granular_min_softening", info.granular_min_softening},
                        {"granular_softened", info.granular_softened_particles},
                        {"granular_overburden_pressure", info.granular_overburden_pressure},
                        {"granular_young_modulus_for_load", info.granular_young_modulus_for_load},
                        {"granular_stiffness_below_load", info.granular_stiffness_below_load},
                        {"surface_material", info.surface_material},
                        {"splat_material", info.splat_material},
                        {"splat_geometry", info.splat_geometry},
                        {"splat_geometry_source", info.splat_geometry_source},
                        {"splat_subdivisions", info.splat_subdivisions},
                        {"splat_triangles", info.splat_triangles},
                        {"splat_radius_factor", info.splat_radius_factor},
                        {"splat_size_multiplier", info.splat_size_multiplier},
                        {"virtual_grains_requested", info.virtual_grains_requested},
                        {"virtual_grains_effective", info.virtual_grains_effective},
                        {"primary_visual_children", info.primary_visual_children},
                        {"whitewater_visual_children", info.whitewater_visual_children},
                        {"granular_physical_carriers",
                         info.granular_physical_carriers},
                        {"virtual_grain_count", info.virtual_grain_count},
                        {"virtual_grain_budget", info.virtual_grain_budget},
                        {"virtual_grain_rt_estimated_bytes",
                         info.virtual_grain_rt_estimated_bytes},
                        {"grain_size_variation", info.grain_size_variation},
                        {"grain_mesh_near", grainMeshNearJson(info)},
                        {"fog_spread_voxels", info.fog_spread_voxels},
                        {"fog_erosion_strength", info.fog_erosion_strength},
                        {"fog_erosion_size", info.fog_erosion_size},
                        {"fog_erosion_detail", info.fog_erosion_detail},
                        {"fog_erosion_seed", info.fog_erosion_seed},
                        {"fog_erosion_depth", info.fog_erosion_depth},
                        {"fog_resolution_multiplier", info.fog_resolution_multiplier},
                        {"particle_kelvin_measured", info.particle_kelvin_measured},
                        {"particle_min_kelvin", info.particle_min_kelvin},
                        {"particle_max_kelvin", info.particle_max_kelvin},
                        {"surface_offset_voxels", info.surface_offset_voxels},
                        {"pore_amount", info.pore_amount},
                        {"pore_scale", info.pore_scale},
                        {"pore_detail", info.pore_detail},
                        {"coord_space", info.coord_space == 1 ? "domain"
                                      : info.coord_space == 2 ? "world" : "material"},
                        {"uvw_available", info.uvw_available},
                        {"uvw_dim", json::array({info.uvw_dim[0], info.uvw_dim[1], info.uvw_dim[2]})},
                        {"uvw_origin", json::array({info.uvw_origin[0], info.uvw_origin[1],
                                                    info.uvw_origin[2]})},
                        {"uvw_voxel", info.uvw_voxel},
                        {"uvw_refresh_period", info.uvw_refresh_period},
                        {"substances", substanceCountsToJson(info.substances)},
                        {"substance_materials", substanceBindingsToJson(info.substance_materials)}, {"views", fluidViewsToJson(info.views)}, {"views_measured", info.views_measured}, {"label_routes", labelRoutesToJson(info.label_routes)}, {"hidden_particles", info.hidden_particles}, {"max_particles", info.max_particles}, {"max_auto_resolution", info.max_auto_resolution},
                        {"particle_labels", fluidLabelsToJson(info.particle_labels)},
                        {"uvw_drift", info.uvw_drift},
                    // Measured on the last simulated step, not derived from the
                    // binding: parcels-with-zero-cells is the reading that says
                    // "the chunk is thinner than the voxel size".
                        {"solid_phase_particles", info.solid_phase_particles},
                        {"solid_phase_cells", info.solid_phase_cells},
                        {"sealed_pockets", info.sealed_pockets},
                        {"sealed_pocket_cells", info.sealed_pocket_cells},
                        {"sealed_pockets_measured", info.sealed_pockets_measured},
                        {"interior_fluid_cells", info.interior_fluid_cells},
                        {"reseed_added_particles", info.reseed_added_particles},
                        {"reseed_removed_particles", info.reseed_removed_particles},
                        {"solid_phase", info.solid_phase_enabled},
                        {"solid_phase_fill", info.solid_phase_fill},
                        {"uvw_particles", info.uvw_particles},
                        {"enabled", info.enabled},
                        {"visible", info.visible}};
        });
    }
    // ".list" in the name is what classifies this as Read in RtIpcSecurity —
    // keep the suffix if this method is ever renamed.
    if (method == "fluid.list_domains" || method == "gas.list_domains") {
        return enqueueQuery([](UIContext&) {
            std::vector<rtapi::FluidDomainInfo> domains;
            rtapi::Result r = rtapi::listFluidDomains(domains);
            if (!r.ok) return json{{"__error", r.error}};
            json arr = json::array();
            for (const auto& info : domains) {
                arr.push_back(fluidDomainListJson(info));
            }
            return json{{"domains", arr}};
        });
    }
    if (method == "fluid.seed") {
        std::string domain = requireString(params, "domain");
        // ★ No hardcoded fallback box here any more. Omitting the region now
        // means "derive it from the domain"; the old default was a fixed box at
        // y 1.0-1.5 that silently seeded nothing in any domain not containing it.
        const bool has_region = params.contains("seed_min") && params.contains("seed_max");
        Vec3 smin = optionalVec3(params, "seed_min", Vec3(0.0f, 0.0f, 0.0f));
        Vec3 smax = optionalVec3(params, "seed_max", Vec3(0.0f, 0.0f, 0.0f));
        int ppc = optionalInt(params, "particles_per_cell", 4);
        bool replace = optionalBool(params, "replace", true);
        bool persistent = optionalBool(params, "persistent", false);
        // fill_level (0..1) = Fill Domain, the panel's resting tank.
        const float fill_level = optionalFloat(params, "fill_level", -1.0f);
        // Water each seeded DEM grain holds, 0..1 of capacity; omitted keeps it.
        const float grain_saturation = optionalFloat(params, "grain_saturation", -1.0f);
        return enqueueResult([domain, smin, smax, has_region, ppc, replace, persistent,
                              fill_level, grain_saturation](UIContext&) {
            return rtapi::seedFluidParticles(domain,
                                             has_region ? &smin : nullptr,
                                             has_region ? &smax : nullptr,
                                             ppc, replace, persistent, fill_level,
                                             grain_saturation);
        });
    }
    if (method == "fluid.seed_mesh") {
        std::string domain = requireString(params, "domain");
        std::string object = requireString(params, "object");
        int ppc = optionalInt(params, "particles_per_cell", 8);
        bool replace = optionalBool(params, "replace", true);
        bool persistent = optionalBool(params, "persistent", false);
        const float grain_saturation = optionalFloat(params, "grain_saturation", -1.0f);
        return enqueueResult([domain, object, ppc, replace, persistent,
                              grain_saturation](UIContext&) {
            return rtapi::seedFluidParticlesFromMesh(domain, object, ppc, replace,
                                                     persistent, grain_saturation);
        });
    }
    if (method == "fluid.clear" || method == "gas.clear") {
        std::string domain = requireString(params, "domain");
        bool clear_seed = optionalBool(params, "clear_seed", false);
        return enqueueResult([domain, clear_seed](UIContext&) {
            return rtapi::clearFluidParticles(domain, clear_seed);
        });
    }
    if (method == "fluid.settle") {
        // Seed settle (MatterSeedSettle): settings, and request = relax the
        // current particles to rest at the start of the next step.
        std::string domain = requireString(params, "domain");
        const bool has_on_seed = params.contains("on_seed");
        const bool on_seed = optionalBool(params, "on_seed", true);
        const bool has_steps = params.contains("max_steps");
        const int max_steps = optionalInt(params, "max_steps", 240);
        const bool has_speed = params.contains("displacement_m");
        const float speed = optionalFloat(params, "displacement_m", 0.0002f);
        const bool request = optionalBool(params, "request", true);
        return enqueueResult([=](UIContext&) {
            return rtapi::settleFluidDomain(domain, has_on_seed ? &on_seed : nullptr,
                has_steps ? &max_steps : nullptr, has_speed ? &speed : nullptr, request);
        });
    }
    if (method == "fluid.remove_domain" || method == "gas.remove_domain") {
        std::string domain = requireString(params, "domain");
        return enqueueResult([domain](UIContext&) { return rtapi::removeFluidDomain(domain); });
    }
    if (method == "fluid.set_param" || method == "gas.set_param") {
        std::string domain = requireString(params, "domain");
        return enqueueResult([domain, params](UIContext&) {
            if (params.contains("matter_liquid_multirate")) {
                // Retired 2026-11-11: a liquid + MPM domain always runs the
                // liquid on its own clock. Refused before anything is applied
                // (unknown keys are otherwise ignored), so an old script does
                // not believe it still selects a path.
                return rtapi::Result::fail("matter_liquid_multirate was removed: liquid + MPM "
                    "domains always run the liquid on its own clock");
            }
            Vec3 dmin, dmax;
            float voxel_size = 0.0f, wall_slip = 0.0f;
            int   sweeps = 0;
            std::string render_mode, backend, boundary, default_substance;
            bool enabled = false, visible = false;
            const Vec3* p_dmin = nullptr; const Vec3* p_dmax = nullptr;
            const float* p_voxel = nullptr;
            const int* p_sweeps = nullptr; const float* p_wall_slip = nullptr;
            const std::string* p_render = nullptr; const std::string* p_backend = nullptr;
            const std::string* p_boundary = nullptr; const std::string* p_substance = nullptr;
            const bool* p_enabled = nullptr; const bool* p_visible = nullptr;
            if (params.contains("domain_min")) { dmin = requireVec3(params, "domain_min"); p_dmin = &dmin; }
            if (params.contains("domain_max")) { dmax = requireVec3(params, "domain_max"); p_dmax = &dmax; }
            if (params.contains("voxel_size")) { voxel_size = params.at("voxel_size").get<float>(); p_voxel = &voxel_size; }
            if (params.contains("render_mode")) { render_mode = params.at("render_mode").get<std::string>(); p_render = &render_mode; }
            if (params.contains("backend")) { backend = params.at("backend").get<std::string>(); p_backend = &backend; }
            else if (params.contains("device")) { backend = params.at("device").get<std::string>(); p_backend = &backend; }
            if (params.contains("boundary")) { boundary = params.at("boundary").get<std::string>(); p_boundary = &boundary; }
            if (params.contains("default_substance")) {
                default_substance = params.at("default_substance").get<std::string>();
                p_substance = &default_substance;
            }
            // `viscosity` is intentionally NOT accepted as an alias: the old key
            // carried a unitless 0..200 dial and the new one is m²/s, so a script
            // still sending viscosity=20 for honey must fail visibly rather than
            // silently request lava.
            if (params.contains("viscosity")) {
                return rtapi::Result::fail(
                    "'viscosity' was removed: derive a substance and use substance.set "
                    "liquid_kinematic_viscosity in m^2/s, then select default_substance. "
                    "The old value was unitless and is not convertible.");
            }
            // ★ The domain's physics moved to its default substance
            // (docs/dev/MADDE_TIPLERI_TASARIMI.md). These keys are REFUSED, not
            // ignored: a script still setting granular_young_modulus here would
            // otherwise run with the substance's value and never know.
            static const char* kMovedToSubstance[][2] = {
                {"preset", "default_substance (a substance name; substance.list)"},
                {"chemistry_preset", "default_substance"},
                {"kinematic_viscosity", "liquid_kinematic_viscosity"},
                {"granular_enabled", "default_constitutive_model (granular|fluid)"},
                {"granular_friction_angle", "granular_friction_degrees"},
                {"granular_cohesion", "granular_cohesion"},
                {"granular_dilatancy", "granular_dilatancy_degrees"},
                {"granular_young_modulus", "granular_young_modulus"},
                {"granular_poisson_ratio", "granular_poisson_ratio"},
                {"granular_tensile_cutoff", "granular_tensile_cutoff"},
                {"granular_hardening", "granular_hardening"},
                {"granular_compaction_hardening", "granular_compaction_hardening"},
                {"granular_compaction_limit", "granular_compaction_limit"},
                {"granular_fracture_strain", "granular_fracture_strain"},
                {"granular_damage_rate", "granular_damage_rate"},
                {"granular_healing_rate", "granular_healing_rate"},
                {"granular_rebonding", "granular_rebonding"},
                {"granular_snow_plasticity", "granular_snow_plasticity"},
                {"granular_snow_critical_compression", "granular_snow_critical_compression"},
                {"granular_snow_critical_stretch", "granular_snow_critical_stretch"},
                {"granular_snow_hardening", "granular_snow_hardening"},
                {"granular_snow_max_hardening", "granular_snow_max_hardening"},
                {"granular_snow_min_hardening", "granular_snow_min_hardening"},
                {"granular_snow_heterogeneity", "granular_snow_heterogeneity"},
                {"granular_snow_clump_size", "granular_snow_clump_size"},
                {"granular_softening_temperature", "granular_softening_kelvin"},
                {"granular_softening_range", "granular_softening_range"},
                {"granular_residual_strength", "granular_residual_strength"},
                {"granular_tack_peak", "granular_tack_peak"},
                {"granular_thermal_conductivity", "parcel_conduction"},
                {"thermal_freeze_kelvin", "melt_kelvin"},
                {"thermal_viscosity_range", "liquid_freeze_viscosity_range"},
                {"thermal_cold_viscosity", "liquid_cold_viscosity"},
            };
            for (const auto& moved : kMovedToSubstance) {
                if (params.contains(moved[0])) {
                    return rtapi::Result::fail(std::string("'") + moved[0] +
                        "' is a property of the domain's substance now: derive one "
                        "(substance.derive) and set '" + moved[1] +
                        "' with substance.set, then fluid.set_param default_substance=...");
                }
            }
            if (params.contains("viscosity_sweeps")) {
                sweeps = params.at("viscosity_sweeps").get<int>(); p_sweeps = &sweeps;
            }
            if (params.contains("viscosity_wall_slip")) {
                wall_slip = params.at("viscosity_wall_slip").get<float>(); p_wall_slip = &wall_slip;
            }
            // Material name, or "" to go back to the built-in dielectric.
            std::string surface_material; const std::string* p_surf_mat = nullptr;
            if (params.contains("surface_material")) {
                surface_material = params.at("surface_material").get<std::string>();
                p_surf_mat = &surface_material;
            }
            float surface_offset = 0.0f; const float* p_surface_offset = nullptr;
            if (params.contains("surface_offset_voxels")) {
                surface_offset = params.at("surface_offset_voxels").get<float>();
                p_surface_offset = &surface_offset;
            }
            // Procedural porosity on the SDF isosurface.
            float pore_amount = 0.0f; const float* p_pore_amt = nullptr;
            float pore_scale = 0.0f;  const float* p_pore_scl = nullptr;
            float pore_detail = 0.0f; const float* p_pore_det = nullptr;
            if (params.contains("pore_amount")) {
                pore_amount = params.at("pore_amount").get<float>(); p_pore_amt = &pore_amount;
            }
            if (params.contains("pore_scale")) {
                pore_scale = params.at("pore_scale").get<float>(); p_pore_scl = &pore_scale;
            }
            if (params.contains("pore_detail")) {
                pore_detail = params.at("pore_detail").get<float>(); p_pore_det = &pore_detail;
            }
            // Coordinate space, by NAME. The wire value is an enum index, but a
            // script writing `2` has to be read against a table to be understood
            // — and worse, an index silently changes meaning if the enum ever
            // grows. Numbers stay accepted so an existing caller does not break.
            int coord_space = 0; const int* p_coord = nullptr;
            if (params.contains("coord_space")) {
                const auto& cs = params.at("coord_space");
                if (cs.is_string()) {
                    const std::string name = cs.get<std::string>();
                    coord_space = (name == "domain") ? 1 : (name == "world") ? 2 : 0;
                } else {
                    coord_space = cs.get<int>();
                }
                p_coord = &coord_space;
            }
            int uvw_period = 0; const int* p_uvw_period = nullptr;
            if (params.contains("uvw_refresh_period")) {
                uvw_period = params.at("uvw_refresh_period").get<int>();
                p_uvw_period = &uvw_period;
            }
            // Solid-phase coupling: master switch + cell fill fraction.
            bool solid_phase = false; const bool* p_solid_phase = nullptr;
            if (params.contains("solid_phase")) {
                solid_phase = params.at("solid_phase").get<bool>();
                p_solid_phase = &solid_phase;
            }
            float solid_fill = 0.0f; const float* p_solid_fill = nullptr;
            if (params.contains("solid_phase_fill")) {
                solid_fill = params.at("solid_phase_fill").get<float>();
                p_solid_fill = &solid_fill;
            }
            if (params.contains("enabled")) { enabled = params.at("enabled").get<bool>(); p_enabled = &enabled; }
            if (params.contains("visible")) { visible = params.at("visible").get<bool>(); p_visible = &visible; }
            int granular_max_solver_substeps=0; const int* p_granular_max_solver_substeps=nullptr;
            if(params.contains("granular_max_solver_substeps")){granular_max_solver_substeps=params.at("granular_max_solver_substeps").get<int>();p_granular_max_solver_substeps=&granular_max_solver_substeps;}
            // Surface reconstruction + thermal liquid: separate API calls
            // (setFluidSurfaceDetail / setFluidThermal), same method on the
            // wire. Parsed here, applied AFTER the main update so a
            // default_substance in the same call (whose solver hints switch the
            // thermal chain) cannot undo explicit thermal keys.
            rtapi::FluidSurfaceDetailPatch surface_patch;
            bool has_surface_patch = false;
            if(params.contains("surface_resolution_multiplier")){surface_patch.surface_resolution_multiplier=params.at("surface_resolution_multiplier").get<int>();has_surface_patch=true;}
            if(params.contains("kernel_radius_voxels")){surface_patch.kernel_radius_voxels=params.at("kernel_radius_voxels").get<float>();has_surface_patch=true;}
            if(params.contains("particle_radius_voxels")){surface_patch.particle_radius_voxels=params.at("particle_radius_voxels").get<float>();has_surface_patch=true;}
            if(params.contains("narrow_band_voxels")){surface_patch.narrow_band_voxels=params.at("narrow_band_voxels").get<float>();has_surface_patch=true;}
            if(params.contains("smoothing_iterations")){surface_patch.smoothing_iterations=params.at("smoothing_iterations").get<int>();has_surface_patch=true;}
            if(params.contains("anisotropy_enabled")){surface_patch.anisotropy_enabled=params.at("anisotropy_enabled").get<bool>();has_surface_patch=true;}
            if(params.contains("anisotropy_radius_voxels")){surface_patch.anisotropy_radius_voxels=params.at("anisotropy_radius_voxels").get<float>();has_surface_patch=true;}
            if(params.contains("anisotropy_max_stretch")){surface_patch.anisotropy_max_stretch=params.at("anisotropy_max_stretch").get<float>();has_surface_patch=true;}
            if(params.contains("anisotropy_neighbor_min")){surface_patch.anisotropy_neighbor_min=params.at("anisotropy_neighbor_min").get<int>();has_surface_patch=true;}
            if(params.contains("position_smoothing")){surface_patch.position_smoothing=params.at("position_smoothing").get<float>();has_surface_patch=true;}
            if(params.contains("surface_gpu")){surface_patch.surface_gpu=params.at("surface_gpu").get<bool>();has_surface_patch=true;}
            rtapi::FluidThermalPatch thermal_patch;
            bool has_thermal_patch = false;
            if(params.contains("thermal_liquid_enabled")){thermal_patch.enabled=params.at("thermal_liquid_enabled").get<bool>();has_thermal_patch=true;}
            if(params.contains("thermal_air_cooling_rate")||params.contains("thermal_contact_cooling_rate")){
                return rtapi::Result::fail("thermal_air_cooling_rate / thermal_contact_cooling_rate were removed: walls and air are films against each parcel's heat capacity (500 / 20 W/(m^2 K)); a Thermal field's strength is forcefield thermal_rate_per_s. The old 1/s rates have no successor.");
            }
            if(params.contains("fog_autoconversion_kg_m3")){thermal_patch.fog_autoconversion_kg_m3=params.at("fog_autoconversion_kg_m3").get<float>();has_thermal_patch=true;}
            if(params.contains("fog_autoconversion_rate")){thermal_patch.fog_autoconversion_rate=params.at("fog_autoconversion_rate").get<float>();has_thermal_patch=true;}
            if(params.contains("fog_ceiling_kg_m3")){thermal_patch.fog_ceiling_kg_m3=params.at("fog_ceiling_kg_m3").get<float>();has_thermal_patch=true;}
            rtapi::Result main_result = rtapi::updateFluidDomain(domain, p_dmin, p_dmax, p_voxel, p_render,
                                            p_backend, p_boundary, p_substance,
                                            p_sweeps, p_wall_slip, p_surf_mat,
                                            p_surface_offset,
                                            p_pore_amt, p_pore_scl, p_pore_det,
                                            p_coord, p_uvw_period,
                                            p_solid_phase, p_solid_fill,
                                            p_enabled, p_visible,
                                            p_granular_max_solver_substeps);
            if (!main_result.ok) return main_result;
            if (has_thermal_patch) {
                rtapi::Result tr = rtapi::setFluidThermal(domain, thermal_patch);
                if (!tr.ok) return tr;
            }
            if (params.contains("pressure_iterations") ||
                params.contains("pressure_relative_residual") ||
                params.contains("pressure_iterations_grid_scaled")) {
                const bool has_iter = params.contains("pressure_iterations");
                const bool has_res = params.contains("pressure_relative_residual");
                const bool has_scaled = params.contains("pressure_iterations_grid_scaled");
                const int iter = optionalInt(params, "pressure_iterations", 24);
                const float res = optionalFloat(params, "pressure_relative_residual", 1.0e-5f);
                const bool scaled = optionalBool(params, "pressure_iterations_grid_scaled", true);
                rtapi::Result pr = rtapi::setFluidPressureSolver(domain,
                    has_iter ? &iter : nullptr, has_res ? &res : nullptr,
                    has_scaled ? &scaled : nullptr);
                if (!pr.ok) return pr;
            }
            if (params.contains("max_particles")) {
                const int64_t mp = params.at("max_particles").get<int64_t>();
                if (mp < 0) return rtapi::Result::fail("max_particles must be >= 0");
                rtapi::Result mr = rtapi::setFluidMaxParticles(domain, static_cast<uint64_t>(mp));
                if (!mr.ok) return mr;
            }
            if (params.contains("max_auto_resolution")) {
                rtapi::Result rr = rtapi::setFluidMaxResolution(domain,
                    params.at("max_auto_resolution").get<int>());
                if (!rr.ok) return rr;
            }
            if (has_surface_patch) {
                rtapi::Result sr = rtapi::setFluidSurfaceDetail(domain, surface_patch);
                if (!sr.ok) return sr;
            }
            return main_result;
        });
    }
    if (method == "fluid.reset" || method == "gas.reset") {
        return enqueueResult([](UIContext&) { return rtapi::resetFluidSimulation(); });
    }
    if (method == "fluid.run") {
        // ★ One job for N steps (2026-10-20). A test that called fluid.step and
        // fluid.list_domains per step paid ~2 frames of IPC cadence per step
        // (269 frames for 120 steps measured): most of a test's wall time was
        // the round trip, not the solver. Here the steps run back to back on
        // the frame loop and only the samples come back.
        //   steps        >= 1 (no ceiling; the caller owns the time)
        //   dt           step length (default 1/60)
        //   sample_every keep every k-th step's sample (0 = only the last)
        //   domains      names to report (default: all)
        //   fields       keys of each fluid.list_domains row to keep
        //                (default: all of them)
        //   sum_fields   per-step quantities summed over EVERY step, so a
        //                ledger (heat moved, events) is not lost between samples
        //   max_fields   kept as the maximum over every step
        const int steps = optionalInt(params, "steps", 1);
        if (steps < 1) return json{{"ok", false}, {"error", "steps must be >= 1"}};
        const float dt = optionalFloat(params, "dt", 0.0166667f);
        const int sample_every = std::max(0, optionalInt(params, "sample_every", 0));
        const auto names = [&](const char* key) {
            std::vector<std::string> out;
            if (params.contains(key) && params.at(key).is_array()) {
                for (const auto& v : params.at(key)) out.push_back(v.get<std::string>());
            }
            return out;
        };
        const auto domains = names("domains");
        const auto fields = names("fields");
        const auto sums = names("sum_fields");
        const auto maxima = names("max_fields");
        return enqueueQuery([=](UIContext&) {
            const bool per_step = !sums.empty() || !maxima.empty();
            json samples = json::array();
            std::map<std::string, json> summed, peak;  // domain -> {field: value}
            const auto rows = [&]() {
                std::vector<rtapi::FluidDomainInfo> infos;
                json out = json::object();
                if (!rtapi::listFluidDomains(infos).ok) return out;
                for (const auto& info : infos) {
                    if (!domains.empty() &&
                        std::find(domains.begin(), domains.end(), info.name) == domains.end()) {
                        continue;
                    }
                    out[info.name] = fluidDomainListJson(info);
                }
                return out;
            };
            const auto trimmed = [&](const json& all) {
                if (fields.empty()) return all;
                json out = json::object();
                for (auto it = all.begin(); it != all.end(); ++it) {
                    json row = json::object();
                    for (const auto& f : fields) {
                        if (it.value().contains(f)) row[f] = it.value()[f];
                    }
                    out[it.key()] = row;
                }
                return out;
            };
            // Server-side step time: the simulation world's step alone, with
            // no IPC cadence in it (MADDE_TIPLERI §6b: the client wall clock
            // measures the frame loop, not the solver).
            std::vector<double> step_ms;
            step_ms.reserve(static_cast<std::size_t>(steps));
            for (int k = 1; k <= steps; ++k) {
                const auto step_begin = std::chrono::steady_clock::now();
                const rtapi::Result r = rtapi::stepFluidSimulation(dt);
                step_ms.push_back(std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - step_begin).count());
                if (!r.ok) {
                    return json{{"ok", false}, {"error", r.error}, {"steps_done", k - 1},
                                {"samples", samples}};
                }
                const bool sample = (sample_every > 0 && k % sample_every == 0) || k == steps;
                if (!per_step && !sample) continue;
                const json all = rows();
                for (auto it = all.begin(); it != all.end(); ++it) {
                    for (const auto& f : sums) {
                        if (it.value().contains(f) && it.value()[f].is_number()) {
                            const double v = it.value()[f].get<double>();
                            auto& slot = summed[it.key()][f];
                            slot = (slot.is_number() ? slot.get<double>() : 0.0) + v;
                        }
                    }
                    for (const auto& f : maxima) {
                        if (it.value().contains(f) && it.value()[f].is_number()) {
                            const double v = it.value()[f].get<double>();
                            auto& slot = peak[it.key()][f];
                            slot = slot.is_number() ? std::max(slot.get<double>(), v) : v;
                        }
                    }
                }
                if (sample) samples.push_back(json{{"step", k}, {"domains", trimmed(all)}});
            }
            json sums_json = json::object(), max_json = json::object();
            for (const auto& [name, v] : summed) sums_json[name] = v;
            for (const auto& [name, v] : peak) max_json[name] = v;
            std::vector<double> sorted_ms = step_ms;
            std::sort(sorted_ms.begin(), sorted_ms.end());
            const auto at = [&](double q) {
                return sorted_ms.empty() ? 0.0
                    : sorted_ms[std::min(sorted_ms.size() - 1,
                        static_cast<std::size_t>(q * double(sorted_ms.size() - 1)))];
            };
            double total = 0.0;
            for (const double v : step_ms) total += v;
            return json{{"ok", true}, {"steps_done", steps}, {"samples", samples},
                        {"sums", sums_json}, {"max", max_json},
                        {"step_ms", {{"median", at(.5)}, {"p90", at(.9)}, {"max", at(1.0)},
                                     {"mean", step_ms.empty() ? 0.0 : total / step_ms.size()},
                                     {"all", step_ms}}}};
        });
    }
    if (method == "fluid.step" || method == "gas.step") {
        float dt = optionalFloat(params, "dt", 0.0166667f);
        return enqueueResult([dt](UIContext&) { return rtapi::stepFluidSimulation(dt); });
    }
    if (method == "gas.get_settings") {
        std::string domain = requireString(params, "domain");
        return enqueueQuery([domain](UIContext&) {
            rtapi::GasDomainSettings s;
            auto r = rtapi::getGasDomainSettings(domain, s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"quality_profile", s.quality_profile},
                        {"resource_budget_mb", s.resource_budget_mb},
                        {"enforce_resource_budget", s.enforce_resource_budget},
                        {"use_sparse_tiles", s.use_sparse_tiles},
                        {"render_to_nanovdb", s.render_to_nanovdb},
                        {"fire_enabled", s.fire_enabled},
                        {"ignition_temperature", s.ignition_temperature},
                        {"burn_rate", s.burn_rate}, {"heat_release", s.heat_release},
                        {"smoke_generation", s.smoke_generation},
                        {"flame_dissipation", s.flame_dissipation},
                        {"fire_max_temperature", s.fire_max_temperature},
                        {"structural_coupling_enabled", s.structural_coupling_enabled},
                        {"structural_pressure_scale", s.structural_pressure_scale},
                        {"structural_min_intensity", s.structural_min_intensity},
                        {"structural_event_interval", s.structural_event_interval},
                        {"buoyancy_heat", s.buoyancy_heat},
                        {"buoyancy_density", s.buoyancy_density},
                        {"ambient_stratification", s.ambient_stratification},
                        {"inherit_atmosphere", s.inherit_atmosphere},
                        {"effective_ambient_stratification", s.effective_ambient_stratification},
                        {"pressure_iterations", s.pressure_iterations},
                        {"surface_dust_enabled", s.surface_dust_enabled},
                        {"surface_dust_threshold", s.surface_dust_threshold},
                        {"surface_dust_emission", s.surface_dust_emission},
                        {"surface_dust_temperature", s.surface_dust_temperature},
                        {"surface_dust_max_density", s.surface_dust_max_density},
                        {"surface_dust_supply", s.surface_dust_supply},
                        {"dissipation_override", s.dissipation_override},
                        {"density_dissipation", s.density_dissipation},
                        {"temperature_dissipation", s.temperature_dissipation},
                        {"fuel_dissipation", s.fuel_dissipation},
                        {"vorticity", s.vorticity}, {"fire_expansion", s.fire_expansion},
                        {"turbulence_strength", s.turbulence_strength},
                        {"turbulence_scale", s.turbulence_scale},
                        {"turbulence_octaves", s.turbulence_octaves},
                        {"turbulence_octaves_effective", s.turbulence_octaves_effective},
                        {"turbulence_lacunarity", s.turbulence_lacunarity},
                        {"turbulence_persistence", s.turbulence_persistence},
                        {"turbulence_speed", s.turbulence_speed}};
        });
    }
    if (method == "gas.set_settings") {
        std::string domain = requireString(params, "domain");
        return enqueueResult([domain, params](UIContext&) {
            rtapi::GasDomainSettings s;
            auto r = rtapi::getGasDomainSettings(domain, s);
            if (!r.ok) return r;
#define RT_GAS_JSON(name, type) if (params.contains(#name)) s.name = params.at(#name).get<type>()
            RT_GAS_JSON(quality_profile, std::string);
            RT_GAS_JSON(resource_budget_mb, uint32_t);
            RT_GAS_JSON(enforce_resource_budget, bool);
            RT_GAS_JSON(use_sparse_tiles, bool);
            RT_GAS_JSON(render_to_nanovdb, bool);
            RT_GAS_JSON(fire_enabled, bool);
            RT_GAS_JSON(ignition_temperature, float);
            RT_GAS_JSON(burn_rate, float);
            RT_GAS_JSON(heat_release, float);
            RT_GAS_JSON(smoke_generation, float);
            RT_GAS_JSON(flame_dissipation, float);
            RT_GAS_JSON(fire_max_temperature, float);
            RT_GAS_JSON(structural_coupling_enabled, bool);
            RT_GAS_JSON(structural_pressure_scale, float);
            RT_GAS_JSON(structural_min_intensity, float);
            RT_GAS_JSON(structural_event_interval, float);
            RT_GAS_JSON(buoyancy_heat, float);
            RT_GAS_JSON(buoyancy_density, float);
            RT_GAS_JSON(ambient_stratification, float);
            RT_GAS_JSON(inherit_atmosphere, bool);
            RT_GAS_JSON(pressure_iterations, int);
            RT_GAS_JSON(surface_dust_enabled, bool);
            RT_GAS_JSON(surface_dust_threshold, float);
            RT_GAS_JSON(surface_dust_emission, float);
            RT_GAS_JSON(surface_dust_temperature, float);
            RT_GAS_JSON(surface_dust_max_density, float);
            RT_GAS_JSON(surface_dust_supply, float);
            RT_GAS_JSON(dissipation_override, bool);
            RT_GAS_JSON(density_dissipation, float);
            RT_GAS_JSON(temperature_dissipation, float);
            RT_GAS_JSON(fuel_dissipation, float);
            RT_GAS_JSON(vorticity, float);
            RT_GAS_JSON(fire_expansion, float);
            RT_GAS_JSON(turbulence_strength, float);
            RT_GAS_JSON(turbulence_scale, float);
            RT_GAS_JSON(turbulence_octaves, int);
            RT_GAS_JSON(turbulence_lacunarity, float);
            RT_GAS_JSON(turbulence_persistence, float);
            RT_GAS_JSON(turbulence_speed, float);
#undef RT_GAS_JSON
            return rtapi::updateGasDomainSettings(domain, s);
        });
    }
    if (method == "gas.measure_plume") {
        std::string domain = requireString(params, "domain");
        float threshold = params.value("density_threshold", 0.01f);
        return enqueueQuery([domain, threshold](UIContext&) {
            rtapi::GasPlumeMeasurement m;
            rtapi::Result r = rtapi::measureGasPlume(domain, threshold, m);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"measured", m.measured},
                        {"threshold", m.threshold},
                        {"active_cells", m.active_cells},
                        {"total_cells", m.total_cells},
                        {"fill_fraction", m.fill_fraction},
                        {"bounds_min", json::array({m.bounds_min.x, m.bounds_min.y, m.bounds_min.z})},
                        {"bounds_max", json::array({m.bounds_max.x, m.bounds_max.y, m.bounds_max.z})},
                        {"centroid", json::array({m.centroid.x, m.centroid.y, m.centroid.z})},
                        {"top_above_floor", m.top_above_floor},
                        {"centroid_above_floor", m.centroid_above_floor},
                        {"max_width", m.max_width},
                        {"max_width_height", m.max_width_height},
                        {"peak_temperature", m.peak_temperature},
                        {"mean_temperature", m.mean_temperature},
                        {"touching_ceiling", m.touching_ceiling},
                        {"pressure_measured", m.pressure_measured},
                        {"pressure_min", m.pressure_min},
                        {"pressure_max", m.pressure_max},
                        {"pressure_min_height", m.pressure_min_height}};
        });
    }
    if (method == "gas.field_stats") {
        std::string domain = requireString(params, "domain");
        float threshold = params.value("density_threshold", 0.01f);
        int bins = optionalInt(params, "bins", 64);
        return enqueueQuery([domain, threshold, bins](UIContext&) {
            rtapi::GasFieldStats s;
            rtapi::Result r = rtapi::measureGasFields(domain, threshold, bins, s);
            if (!r.ok) return json{{"__error", r.error}};
            const auto percentiles = [](const rtapi::GasFieldPercentiles& p) {
                return json{{"min", p.minimum}, {"p1", p.p1}, {"p5", p.p5}, {"p25", p.p25},
                            {"p50", p.p50}, {"p75", p.p75}, {"p95", p.p95}, {"p99", p.p99},
                            {"max", p.maximum}, {"mean", p.mean}};
            };
            return json{{"measured", s.measured}, {"threshold", s.threshold},
                        {"active_cells", s.active_cells},
                        {"density", percentiles(s.density)},
                        {"density_histogram", s.density_histogram},
                        {"flame_measured", s.flame_measured},
                        {"burning_cells", s.burning_cells},
                        {"flame", percentiles(s.flame)},
                        {"temperature_measured", s.temperature_measured},
                        {"temperature_kelvin", percentiles(s.temperature_kelvin)},
                        {"temperature_histogram", s.temperature_histogram},
                        {"emission_measured", s.emission_measured},
                        {"ramp_coordinate", percentiles(s.ramp_coordinate)},
                        {"ramp_histogram", s.ramp_histogram},
                        {"emission_luminance", percentiles(s.emission_luminance)},
                        {"voxel_optical_depth", percentiles(s.voxel_optical_depth)},
                        {"emitting_cells", s.emitting_cells},
                        {"limited_cells", s.limited_cells}};
        });
    }
    if (method == "gas.fit_temperature_range") {
        std::string domain = requireString(params, "domain");
        rtapi::GasTemperatureFitRequest request;
        request.low_percentile = optionalFloat(params, "low_percentile", request.low_percentile);
        request.high_percentile = optionalFloat(params, "high_percentile", request.high_percentile);
        request.floor_kelvin = optionalFloat(params, "floor_kelvin", request.floor_kelvin);
        request.median_target = optionalFloat(params, "median_target", request.median_target);
        request.fit_gamma = optionalBool(params, "fit_gamma", request.fit_gamma);
        return enqueueQuery([domain, request](UIContext&) {
            rtapi::GasTemperatureFit f;
            rtapi::Result r = rtapi::fitGasTemperatureRange(domain, request, f);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"fitted", f.fitted}, {"temperature_min", f.temperature_min},
                        {"temperature_max", f.temperature_max},
                        {"temperature_gamma", f.temperature_gamma},
                        {"median_before_gamma", f.median_before_gamma}, {"cells", f.cells}};
        });
    }
    if (method == "gas.get_shader") {
        std::string domain = requireString(params, "domain");
        return enqueueQuery([domain](UIContext&) {
            rtapi::GasShaderSettings s;
            auto r = rtapi::getGasShaderSettings(domain, s);
            if (!r.ok) return nlohmann::json{{"ok", false}, {"error", r.error}};
            return nlohmann::json{
                {"ok", true},
                {"preset", s.preset},
                {"density_multiplier", s.density_multiplier},
                {"density_cutoff", s.density_cutoff},
                {"blackbody_intensity", s.blackbody_intensity},
                {"temperature_min", s.temperature_min},
                {"temperature_max", s.temperature_max},
                {"scattering_coefficient", s.scattering_coefficient},
                {"absorption_coefficient", s.absorption_coefficient},
                {"voxel_step_multiplier", s.voxel_step_multiplier},
                {"max_steps", s.max_steps},
                {"shadow_steps", s.shadow_steps},
                {"shadow_stride", s.shadow_stride},
                {"shadow_strength", s.shadow_strength},
                {"random_walk", s.random_walk},
                {"random_walk_max_events", s.random_walk_max_events},
                {"random_walk_exact_events", s.random_walk_exact_events}};
        });
    }
    if (method == "gas.set_shader") {
        std::string domain = requireString(params, "domain");
        return enqueueResult([domain, params](UIContext&) {
            rtapi::GasShaderSettings s;
            auto r = rtapi::getGasShaderSettings(domain, s);
            if (!r.ok) return r;
            if (!params.contains("preset")) s.preset.clear();
#define RT_GASSHADER_JSON(name, type) if (params.contains(#name)) s.name = params.at(#name).get<type>()
            RT_GASSHADER_JSON(preset, std::string);
            RT_GASSHADER_JSON(density_multiplier, float);
            RT_GASSHADER_JSON(density_cutoff, float);
            RT_GASSHADER_JSON(blackbody_intensity, float);
            RT_GASSHADER_JSON(temperature_min, float);
            RT_GASSHADER_JSON(temperature_max, float);
            RT_GASSHADER_JSON(scattering_coefficient, float);
            RT_GASSHADER_JSON(absorption_coefficient, float);
            RT_GASSHADER_JSON(voxel_step_multiplier, float);
            RT_GASSHADER_JSON(max_steps, int);
            RT_GASSHADER_JSON(shadow_steps, int);
            RT_GASSHADER_JSON(shadow_stride, int);
            RT_GASSHADER_JSON(shadow_strength, float);
            RT_GASSHADER_JSON(random_walk, bool);
            RT_GASSHADER_JSON(random_walk_max_events, int);
            RT_GASSHADER_JSON(random_walk_exact_events, int);
#undef RT_GASSHADER_JSON
            return rtapi::updateGasShaderSettings(domain, s);
        });
    }
    if (method == "fluid.get_environment") {
        std::string domain = requireString(params, "domain");
        return enqueueQuery([domain](UIContext&) {
            rtapi::DomainEnvironmentInfo e;
            auto r = rtapi::getDomainEnvironment(domain, e);
            if (!r.ok) return nlohmann::json{{"ok", false}, {"error", r.error}};
            return nlohmann::json{
                {"ok", true},
                {"override_enabled", e.override_enabled},
                {"ambient_kelvin", e.ambient_kelvin},
                {"oxygen", e.oxygen},
                {"effective_ambient_kelvin", e.effective_ambient_kelvin},
                {"effective_oxygen", e.effective_oxygen},
                {"world_ambient_kelvin", e.world_ambient_kelvin},
                {"world_oxygen", e.world_oxygen}};
        });
    }
    if (method == "fluid.set_environment") {
        std::string domain = requireString(params, "domain");
        std::optional<bool> overrideEnabled;
        std::optional<float> ambientK, oxygen;
        if (params.contains("override_enabled")) overrideEnabled = requireBool(params, "override_enabled");
        if (params.contains("ambient_kelvin")) ambientK = requireFloat(params, "ambient_kelvin");
        if (params.contains("oxygen")) oxygen = requireFloat(params, "oxygen");
        return enqueueResult([=](UIContext&) {
            return rtapi::setDomainEnvironment(domain, overrideEnabled, ambientK, oxygen);
        });
    }
    if (method == "fluid.state_digest") {
        std::string domain = requireString(params, "domain");
        return enqueueQuery([domain](UIContext&) {
            rtapi::FluidStateDigest dg;
            auto r = rtapi::getFluidStateDigest(domain, dg);
            if (!r.ok) return nlohmann::json{{"ok", false}, {"error", r.error}};
            // Hashes as hex strings: a 64-bit value does not survive a JSON
            // double on every client.
            auto hex = [](uint64_t v) { char b[17]; std::snprintf(b, sizeof(b), "%016llx",
                                        static_cast<unsigned long long>(v)); return std::string(b); };
            return nlohmann::json{
                {"ok", true}, {"live", dg.live}, {"particles", dg.particles},
                {"position_hash", hex(dg.position_hash)}, {"velocity_hash", hex(dg.velocity_hash)},
                {"centroid", nlohmann::json::array({dg.centroid[0], dg.centroid[1], dg.centroid[2]})},
                {"mean_speed", dg.mean_speed},
                {"bounds_measured", dg.bounds_measured},
                {"bounds_min", nlohmann::json::array({dg.bounds_min[0], dg.bounds_min[1], dg.bounds_min[2]})},
                {"bounds_max", nlohmann::json::array({dg.bounds_max[0], dg.bounds_max[1], dg.bounds_max[2]})},
                {"bounds_p05", nlohmann::json::array({dg.bounds_p05[0], dg.bounds_p05[1], dg.bounds_p05[2]})},
                {"bounds_p95", nlohmann::json::array({dg.bounds_p95[0], dg.bounds_p95[1], dg.bounds_p95[2]})},
                {"whitewater_particles", dg.whitewater_particles},
                {"whitewater_position_hash", hex(dg.whitewater_position_hash)}};
        });
    }
    if (method == "fluid.surface_parity") {
        std::string domain = requireString(params, "domain");
        return enqueueQuery([domain](UIContext&) {
            rtapi::FluidSurfaceParity p;
            auto r = rtapi::getFluidSurfaceParity(domain, p);
            if (!r.ok) return nlohmann::json{{"ok", false}, {"error", r.error}};
            return nlohmann::json{
                {"ok", true}, {"live", p.live}, {"gpu_ok", p.gpu_ok},
                {"gpu_status", p.gpu_status}, {"particles", p.particles},
                {"grid", nlohmann::json::array({p.grid[0], p.grid[1], p.grid[2]})},
                {"voxel", p.voxel}, {"cells", p.cells},
                {"compared_cells", p.compared_cells},
                {"cpu_active", p.cpu_active}, {"gpu_active", p.gpu_active},
                {"band_mismatch", p.band_mismatch}, {"sign_mismatch", p.sign_mismatch},
                {"max_abs_phi", p.max_abs_phi}, {"mean_abs_phi", p.mean_abs_phi},
                {"max_abs_phi_over_h", p.max_abs_phi_over_h},
                {"uvw_compared", p.uvw_compared}, {"uvw_max_abs", p.uvw_max_abs},
                {"composition_cpu", p.composition_cpu}, {"composition_gpu", p.composition_gpu},
                {"composition_slot_mismatch", p.composition_slot_mismatch},
                {"composition_weight_max_abs", p.composition_weight_max_abs},
                {"cpu_ms", p.cpu_ms}, {"gpu_ms", p.gpu_ms},
                {"upload_bytes", p.upload_bytes}, {"download_bytes", p.download_bytes}};
        });
    }
    if (method == "fluid.particle_extremes") {
        std::string domain = requireString(params, "domain");
        const int count = params.contains("count") ? requireInt(params, "count") : 8;
        if (count < 1 || count > 64) throw std::runtime_error("count must be 1..64");
        return enqueueQuery([domain, count](UIContext&) {
            rtapi::FluidParticleExtremes ex;
            auto r = rtapi::getFluidParticleExtremes(domain, static_cast<uint32_t>(count), ex);
            if (!r.ok) return nlohmann::json{{"ok", false}, {"error", r.error}};
            auto rows = [](const std::vector<rtapi::FluidParticleProbe>& list) {
                nlohmann::json out = nlohmann::json::array();
                for (const auto& p : list) {
                    out.push_back({
                        {"index", p.index}, {"particle_id", p.particle_id},
                        {"substance", p.substance}, {"substance_tag", p.substance_tag},
                        {"model", p.model}, {"granular_transport", p.granular_transport},
                        {"kelvin", p.kelvin}, {"mass_fraction", p.mass_fraction},
                        {"rest_mass_kg", p.rest_mass_kg},
                        {"fusion_solid_fraction", p.fusion_solid_fraction},
                        {"pore_water_kg", p.pore_water_kg}, {"frozen", p.frozen},
                        {"position", nlohmann::json::array({p.position[0], p.position[1], p.position[2]})},
                        {"velocity", nlohmann::json::array({p.velocity[0], p.velocity[1], p.velocity[2]})},
                        {"speed", p.speed}, {"granular_sleeping", p.granular_sleeping},
                        {"granular_detached", p.granular_detached},
                        {"granular_damage", p.granular_damage},
                        {"granular_pressure", p.granular_pressure},
                        {"support_accel", p.support_accel}});
                }
                return out;
            };
            return nlohmann::json{
                {"ok", true}, {"live", ex.live}, {"particles", ex.particles},
                {"measured", ex.measured},
                {"hottest", rows(ex.hottest)}, {"coldest", rows(ex.coldest)},
                {"fastest", rows(ex.fastest)}};
        });
    }
    if (method == "fluid.sample_solid_phi") {
        std::string domain = requireString(params, "domain");
        if (!params.contains("points") || !params["points"].is_array()) {
            throw std::runtime_error("points must be an array of [x, y, z]");
        }
        std::vector<std::array<float, 3>> points;
        for (const auto& p : params["points"]) {
            if (!p.is_array() || p.size() != 3) {
                throw std::runtime_error("points must be an array of [x, y, z]");
            }
            points.push_back({p[0].get<float>(), p[1].get<float>(), p[2].get<float>()});
        }
        return enqueueQuery([domain, points](UIContext&) {
            std::vector<rtapi::FluidSolidPhiSample> samples;
            double voxel_m = 0.0;
            bool has_field = false;
            auto r = rtapi::sampleFluidSolidPhi(domain, points, samples, voxel_m, has_field);
            if (!r.ok) return nlohmann::json{{"ok", false}, {"error", r.error}};
            nlohmann::json rows = nlohmann::json::array();
            for (const auto& s : samples) {
                rows.push_back({
                    {"ijk", nlohmann::json::array({s.ijk[0], s.ijk[1], s.ijk[2]})},
                    {"solid", s.solid}, {"cell_has_phi", s.cell_has_phi},
                    {"cell_phi", s.cell_phi}, {"phi", s.phi}});
            }
            return nlohmann::json{{"ok", true}, {"voxel_m", voxel_m},
                                  {"has_phi_field", has_field}, {"samples", rows}};
        });
    }
    if (method == "fluid.gas_cell_extremes") {
        std::string domain = requireString(params, "domain");
        const int count = params.contains("count") ? requireInt(params, "count") : 8;
        if (count < 1 || count > 64) throw std::runtime_error("count must be 1..64");
        return enqueueQuery([domain, count](UIContext&) {
            rtapi::FluidGasCellExtremes ex;
            auto r = rtapi::getFluidGasCellExtremes(domain, static_cast<uint32_t>(count), ex);
            if (!r.ok) return nlohmann::json{{"ok", false}, {"error", r.error}};
            auto rows = [](const std::vector<rtapi::FluidGasCellProbe>& list) {
                nlohmann::json out = nlohmann::json::array();
                for (const auto& p : list) {
                    out.push_back({
                        {"cell", p.cell},
                        {"ijk", nlohmann::json::array({p.ijk[0], p.ijk[1], p.ijk[2]})},
                        {"center", nlohmann::json::array({p.center[0], p.center[1], p.center[2]})},
                        {"virtual_kelvin", p.virtual_kelvin}, {"air_kelvin", p.air_kelvin},
                        {"vapour_kg", p.vapour_kg}, {"vapour_kg_m3", p.vapour_kg_m3},
                        {"pure_vapour_kg_m3", p.pure_vapour_kg_m3},
                        {"condensate_kg", p.condensate_kg}, {"rain_kg", p.rain_kg},
                        {"rain_kelvin", p.rain_kelvin}, {"foreign_kg", p.foreign_kg},
                        {"energy_j", p.energy_j}, {"solid", p.solid}});
                }
                return out;
            };
            return nlohmann::json{
                {"ok", true}, {"live", ex.live}, {"inventory", ex.inventory},
                {"condensable_substance", ex.condensable_substance},
                {"cells", ex.cells}, {"voxel_m", ex.voxel_m},
                {"max_vapour_over_pure", ex.max_vapour_over_pure},
                {"hottest", rows(ex.hottest)}, {"most_vapour", rows(ex.most_vapour)}};
        });
    }
    if (method == "fluid.get_whitewater") {
        std::string domain = requireString(params, "domain");
        return enqueueQuery([domain](UIContext&) {
            RayTrophiSim::Fluid::FoamParams p;
            rtapi::WhitewaterStats st;
            auto r = rtapi::getFluidWhitewater(domain, p, st);
            if (!r.ok) return nlohmann::json{{"ok", false}, {"error", r.error}};
            return nlohmann::json{
                {"ok", true},
                {"enabled", p.enabled},
                {"max_foam", static_cast<uint64_t>(p.max_foam)},
                {"volume_color", nlohmann::json::array({p.volume_color.x, p.volume_color.y, p.volume_color.z})},
                {"trapped_air_rate", p.trapped_air_rate},
                {"wave_crest_rate", p.wave_crest_rate},
                {"ta_min", p.ta_min},
                {"ta_max", p.ta_max},
                {"wc_min", p.wc_min},
                {"wc_max", p.wc_max},
                {"ke_min", p.ke_min},
                {"ke_max", p.ke_max},
                {"crest_cos", p.crest_cos},
                {"neighbor_radius_voxels", p.neighbor_radius_voxels},
                {"lifetime", p.lifetime},
                {"buoyancy", p.buoyancy},
                {"fluid_drag", p.fluid_drag},
                {"spray_drag", p.spray_drag},
                {"spawn_jitter_voxels", p.spawn_jitter_voxels},
                {"volume_opacity", p.volume_opacity},
                {"volume_bubble_strength", p.volume_bubble_strength},
                {"volume_spray_strength", p.volume_spray_strength},
                {"volume_density", p.volume_density},
                {"spray_max_neighbors", p.spray_max_neighbors},
                {"bubble_min_neighbors", p.bubble_min_neighbors},
                {"views", nlohmann::json{
                    {"spray", st.spray_view}, {"foam", st.foam_view}, {"bubble", st.bubble_view}}},
                {"stats", nlohmann::json{
                    {"live", st.live}, {"alive", st.alive}, {"spray", st.spray},
                    {"foam", st.foam}, {"bubble", st.bubble}, {"spawned", st.spawned},
                    {"gen_ms", st.gen_ms}, {"advect_ms", st.advect_ms},
                    {"crit_on_gpu", st.crit_on_gpu}, {"neigh_on_gpu", st.neigh_on_gpu},
                    {"inputs_current", st.inputs_current}, {"overflow_fallback", st.overflow_fallback},
                    {"bin_cells", st.bin_cells}, {"bin_bytes", st.bin_bytes}, {"input_ms", st.input_ms},
                    {"in_sdf", st.in_sdf}, {"in_splat", st.in_splat},
                    {"in_fog", st.in_fog}, {"hidden", st.hidden}}}};
        });
    }
    if (method == "fluid.set_whitewater") {
        std::string domain = requireString(params, "domain");
        // Applies the present keys onto `p`. Type errors THROW (requireX); run it
        // once on a scratch copy here so they fail the request, never the queue.
        auto apply = [](const json& params, RayTrophiSim::Fluid::FoamParams& p) -> std::string {
            bool any = false;
            if (params.contains("enabled")) { p.enabled = requireBool(params, "enabled"); any = true; }
            if (params.contains("max_foam")) {
                const int m = requireInt(params, "max_foam");
                if (m < 0) return std::string("max_foam must be >= 0");
                p.max_foam = static_cast<std::size_t>(m); any = true;
            }
            if (params.contains("render_mode"))
                return std::string("render_mode was removed: whitewater follows the label routes "
                                   "(fluid.set_label_views spray/foam/bubble)");
            if (params.contains("volume_color")) { p.volume_color = requireVec3(params, "volume_color"); any = true; }
            if (params.contains("trapped_air_rate")) { p.trapped_air_rate = requireFloat(params, "trapped_air_rate"); any = true; }
            if (params.contains("wave_crest_rate")) { p.wave_crest_rate = requireFloat(params, "wave_crest_rate"); any = true; }
            if (params.contains("ta_min")) { p.ta_min = requireFloat(params, "ta_min"); any = true; }
            if (params.contains("ta_max")) { p.ta_max = requireFloat(params, "ta_max"); any = true; }
            if (params.contains("wc_min")) { p.wc_min = requireFloat(params, "wc_min"); any = true; }
            if (params.contains("wc_max")) { p.wc_max = requireFloat(params, "wc_max"); any = true; }
            if (params.contains("ke_min")) { p.ke_min = requireFloat(params, "ke_min"); any = true; }
            if (params.contains("ke_max")) { p.ke_max = requireFloat(params, "ke_max"); any = true; }
            if (params.contains("crest_cos")) { p.crest_cos = requireFloat(params, "crest_cos"); any = true; }
            if (params.contains("neighbor_radius_voxels")) { p.neighbor_radius_voxels = requireFloat(params, "neighbor_radius_voxels"); any = true; }
            if (params.contains("lifetime")) { p.lifetime = requireFloat(params, "lifetime"); any = true; }
            if (params.contains("buoyancy")) { p.buoyancy = requireFloat(params, "buoyancy"); any = true; }
            if (params.contains("fluid_drag")) { p.fluid_drag = requireFloat(params, "fluid_drag"); any = true; }
            if (params.contains("spray_drag")) { p.spray_drag = requireFloat(params, "spray_drag"); any = true; }
            if (params.contains("spawn_jitter_voxels")) { p.spawn_jitter_voxels = requireFloat(params, "spawn_jitter_voxels"); any = true; }
            if (params.contains("volume_opacity")) { p.volume_opacity = requireFloat(params, "volume_opacity"); any = true; }
            if (params.contains("volume_bubble_strength")) { p.volume_bubble_strength = requireFloat(params, "volume_bubble_strength"); any = true; }
            if (params.contains("volume_spray_strength")) { p.volume_spray_strength = requireFloat(params, "volume_spray_strength"); any = true; }
            if (params.contains("volume_density")) { p.volume_density = requireFloat(params, "volume_density"); any = true; }
            if (params.contains("spray_max_neighbors")) { p.spray_max_neighbors = requireInt(params, "spray_max_neighbors"); any = true; }
            if (params.contains("bubble_min_neighbors")) { p.bubble_min_neighbors = requireInt(params, "bubble_min_neighbors"); any = true; }
            if (!any) return std::string("no whitewater key given");
            return std::string();
        };
        {
            RayTrophiSim::Fluid::FoamParams scratch;
            const std::string err = apply(params, scratch);
            if (!err.empty()) throw std::runtime_error(err);
        }
        const json patch = params;
        return enqueueResult([domain, patch, apply](UIContext&) {
            RayTrophiSim::Fluid::FoamParams p;
            rtapi::WhitewaterStats st;
            auto r = rtapi::getFluidWhitewater(domain, p, st);
            if (!r.ok) return r;
            const std::string err = apply(patch, p);
            if (!err.empty()) return rtapi::Result::fail(err);
            return rtapi::setFluidWhitewater(domain, p);
        });
    }
    if (method == "fluid.set_label_views") {
        std::string domain = requireString(params, "domain");
        const bool reset = params.contains("reset") && requireBool(params, "reset");
        std::vector<std::pair<std::string, std::string>> routes;
        if (params.contains("routes")) {
            const auto& r = params.at("routes");
            if (!r.is_object()) throw std::runtime_error("routes must be an object {label: route}");
            for (auto it = r.begin(); it != r.end(); ++it) {
                if (!it.value().is_string())
                    throw std::runtime_error("route for '" + it.key() + "' must be a string");
                routes.emplace_back(it.key(), it.value().get<std::string>());
            }
        }
        return enqueueResult([domain, routes, reset](UIContext&) {
            return rtapi::setFluidLabelRoutes(domain, routes, reset);
        });
    }
    if (method == "fluid.get_surface_interior") {
        std::string domain = requireString(params, "domain");
        return enqueueQuery([domain](UIContext&) {
            rtapi::FluidSurfaceInteriorSettings s;
            auto r = rtapi::getFluidSurfaceInterior(domain, s);
            if (!r.ok) return nlohmann::json{{"ok", false}, {"error", r.error}};
            auto v3 = [](const Vec3& v) { return nlohmann::json::array({v.x, v.y, v.z}); };
            return nlohmann::json{
                {"ok", true},
                {"created", s.created},
                {"tint_active", s.tint_active},
                {"absorption_color", v3(s.absorption_color)},
                {"absorption_coefficient", s.absorption_coefficient},
                {"refraction_tint", v3(s.refraction_tint)}};
        });
    }
    if (method == "fluid.set_surface_interior") {
        std::string domain = requireString(params, "domain");
        std::optional<Vec3> absColor, tint;
        std::optional<float> absCoef;
        if (params.contains("absorption_color")) absColor = requireVec3(params, "absorption_color");
        if (params.contains("absorption_coefficient")) absCoef = requireFloat(params, "absorption_coefficient");
        if (params.contains("refraction_tint")) tint = requireVec3(params, "refraction_tint");
        return enqueueResult([=](UIContext&) {
            return rtapi::setFluidSurfaceInterior(domain, absColor, absCoef, tint);
        });
    }
    if (method == "fluid.get_fog_shader") {
        std::string domain = requireString(params, "domain");
        return enqueueQuery([domain](UIContext&) {
            rtapi::FluidFogShaderSettings s;
            auto r = rtapi::getFluidFogShaderSettings(domain, s);
            if (!r.ok) return nlohmann::json{{"ok", false}, {"error", r.error}};
            auto v3 = [](const Vec3& v) { return nlohmann::json::array({v.x, v.y, v.z}); };
            return nlohmann::json{
                {"ok", true},
                {"created", s.created},
                {"density_multiplier", s.density_multiplier},
                {"density_cutoff", s.density_cutoff},
                {"scattering_coefficient", s.scattering_coefficient},
                {"scattering_color", v3(s.scattering_color)},
                {"anisotropy", s.anisotropy},
                {"anisotropy_back", s.anisotropy_back},
                {"lobe_mix", s.lobe_mix},
                {"multi_scatter", s.multi_scatter},
                {"absorption_coefficient", s.absorption_coefficient},
                {"absorption_color", v3(s.absorption_color)},
                {"voxel_step_multiplier", s.voxel_step_multiplier},
                {"max_steps", s.max_steps},
                {"shadow_steps", s.shadow_steps},
                {"shadow_stride", s.shadow_stride},
                {"shadow_strength", s.shadow_strength},
                {"random_walk", s.random_walk},
                {"random_walk_max_events", s.random_walk_max_events},
                {"random_walk_exact_events", s.random_walk_exact_events}};
        });
    }
    if (method == "fluid.set_fog_shader") {
        std::string domain = requireString(params, "domain");
        // Parsed here so a malformed value fails the request, not the queue.
        std::optional<float> densityMul, densityCut, scatCoef, aniso, absCoef, stepMul, shadowStrength;
        std::optional<float> anisoBack, lobeMix, multiScatter;
        std::optional<int> maxSteps, shadowSteps, shadowStride, rwMaxEvents, rwExactEvents;
        if (params.contains("random_walk_exact_events")) rwExactEvents = requireInt(params, "random_walk_exact_events");
        std::optional<bool> randomWalk;
        if (params.contains("random_walk")) randomWalk = params.at("random_walk").get<bool>();
        if (params.contains("random_walk_max_events")) rwMaxEvents = requireInt(params, "random_walk_max_events");
        std::optional<Vec3> scatColor, absColor;
        if (params.contains("density_multiplier")) densityMul = requireFloat(params, "density_multiplier");
        if (params.contains("density_cutoff")) densityCut = requireFloat(params, "density_cutoff");
        if (params.contains("scattering_coefficient")) scatCoef = requireFloat(params, "scattering_coefficient");
        if (params.contains("scattering_color")) scatColor = requireVec3(params, "scattering_color");
        if (params.contains("anisotropy")) aniso = requireFloat(params, "anisotropy");
        if (params.contains("anisotropy_back")) anisoBack = requireFloat(params, "anisotropy_back");
        if (params.contains("lobe_mix")) lobeMix = requireFloat(params, "lobe_mix");
        if (params.contains("multi_scatter")) multiScatter = requireFloat(params, "multi_scatter");
        if (params.contains("absorption_coefficient")) absCoef = requireFloat(params, "absorption_coefficient");
        if (params.contains("absorption_color")) absColor = requireVec3(params, "absorption_color");
        if (params.contains("voxel_step_multiplier")) stepMul = requireFloat(params, "voxel_step_multiplier");
        if (params.contains("max_steps")) maxSteps = requireInt(params, "max_steps");
        if (params.contains("shadow_steps")) shadowSteps = requireInt(params, "shadow_steps");
        if (params.contains("shadow_stride")) shadowStride = requireInt(params, "shadow_stride");
        if (params.contains("shadow_strength")) shadowStrength = requireFloat(params, "shadow_strength");
        return enqueueResult([=](UIContext&) {
            rtapi::FluidFogShaderSettings s;
            auto r = rtapi::getFluidFogShaderSettings(domain, s);
            if (!r.ok) return r;
            if (densityMul) s.density_multiplier = *densityMul;
            if (densityCut) s.density_cutoff = *densityCut;
            if (scatCoef) s.scattering_coefficient = *scatCoef;
            if (scatColor) s.scattering_color = *scatColor;
            if (aniso) s.anisotropy = *aniso;
            if (anisoBack) s.anisotropy_back = *anisoBack;
            if (lobeMix) s.lobe_mix = *lobeMix;
            if (multiScatter) s.multi_scatter = *multiScatter;
            if (absCoef) s.absorption_coefficient = *absCoef;
            if (absColor) s.absorption_color = *absColor;
            if (stepMul) s.voxel_step_multiplier = *stepMul;
            if (maxSteps) s.max_steps = *maxSteps;
            if (shadowSteps) s.shadow_steps = *shadowSteps;
            if (shadowStride) s.shadow_stride = *shadowStride;
            if (shadowStrength) s.shadow_strength = *shadowStrength;
            if (randomWalk) s.random_walk = *randomWalk;
            if (rwMaxEvents) s.random_walk_max_events = *rwMaxEvents;
            if (rwExactEvents) s.random_walk_exact_events = *rwExactEvents;
            return rtapi::updateFluidFogShaderSettings(domain, s);
        });
    }
    // Substance library (docs/dev/MADDE_TIPLERI_TASARIMI.md): built-ins are
    // read-only, project substances derive from them and store only overrides.
    if (method == "substance.list") {
        return enqueueQuery([](UIContext&) {
            std::vector<rtapi::SubstanceSummary> rows;
            auto r = rtapi::listSubstances(rows);
            if (!r.ok) return nlohmann::json{{"__error", r.error}};
            nlohmann::json out = nlohmann::json::array();
            for (const auto& row : rows) {
                out.push_back({{"name", row.name}, {"based_on", row.based_on},
                               {"category", row.category}, {"builtin", row.builtin},
                               {"catalogue", nlohmann::json::parse(row.catalogue_json)}});
            }
            return nlohmann::json{{"ok", true}, {"substances", out}};
        });
    }
    if (method == "substance.get") {
        const std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            std::string text;
            auto r = rtapi::getSubstance(name, text);
            if (!r.ok) return nlohmann::json{{"__error", r.error}};
            nlohmann::json out = nlohmann::json::parse(text);
            out["ok"] = true;
            return out;
        });
    }
    if (method == "substance.derive") {
        const std::string name = requireString(params, "name");
        const std::string based_on = requireString(params, "based_on");
        return enqueueResult([name, based_on](UIContext&) {
            return rtapi::deriveSubstance(name, based_on);
        });
    }
    if (method == "substance.set") {
        const std::string name = requireString(params, "name");
        if (!params.contains("fields") || !params["fields"].is_object())
            throw std::runtime_error("substance.set: 'fields' must be an object");
        const std::string fields = params["fields"].dump();
        return enqueueResult([name, fields](UIContext&) {
            return rtapi::setSubstanceFields(name, fields);
        });
    }
    if (method == "substance.remove") {
        const std::string name = requireString(params, "name");
        return enqueueResult([name](UIContext&) { return rtapi::removeSubstance(name); });
    }
    if (method == "msf.water_budget") {
        return enqueueQuery([](UIContext&) {
            rtapi::SurfaceWaterBudgetInfo b;
            auto r = rtapi::getSurfaceWaterBudget(b);
            if (!r.ok) return nlohmann::json{{"ok", false}, {"error", r.error}};
            return nlohmann::json{
                {"ok", true}, {"ran", b.ran}, {"stale", b.stale},
                {"surface_water_kg", b.surface_water_kg},
                {"absorbed_kg", b.absorbed_kg},
                {"evaporated_kg", b.evaporated_kg},
                {"evaporation_latent_j", b.evaporation_latent_j},
                {"vapour_vented_kg", b.vapour_vented_kg},
                {"mean_kg_m2", b.mean_kg_m2}, {"max_kg_m2", b.max_kg_m2},
                {"wet_elements", b.wet_elements}};
        });
    }
    if (method == "msf.ignite") {
        // position [x, y, z] + radius, or entity (+ optional radius).
        rtapi::MsfIgniteRequest request;
        request.has_position = params.contains("position");
        if (request.has_position) request.position = requireVec3(params, "position");
        request.entity = optionalString(params, "entity", "");
        request.radius = optionalFloat(params, "radius", 0.0f);
        request.delta_kelvin = optionalFloat(params, "delta_kelvin", 900.0f);
        request.duration_s = optionalFloat(params, "duration_s", 1.0f);
        return enqueueQuery([request](UIContext&) {
            rtapi::MsfIgniteInfo info;
            rtapi::Result r = rtapi::msfIgnite(request, info);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"ok", true}, {"field", info.field_name},
                        {"position", {info.position.x, info.position.y, info.position.z}},
                        {"radius", info.radius}, {"start_frame", info.start_frame},
                        {"end_frame", info.end_frame},
                        {"fields_in_scene", info.fields_in_scene}};
        });
    }
    if (method == "msf.fields") {
        return enqueueQuery([](UIContext&) {
            std::vector<rtapi::MaterialFieldInfo> fields;
            auto r = rtapi::listMaterialFields(fields);
            if (!r.ok) return nlohmann::json{{"ok", false}, {"error", r.error}};
            nlohmann::json rows = nlohmann::json::array();
            for (const auto& f : fields) {
                rows.push_back({
                    {"object_key", f.object_key},
                    {"substance", f.substance},
                    {"topology_generation", f.topology_generation},
                    {"content_generation", f.content_generation},
                    {"element_count", f.element_count},
                    {"mask_resolution", f.mask_resolution},
                    {"centers_dirty", f.centers_dirty},
                    {"mean_integrity", f.mean_integrity},
                    {"minimum_integrity", f.minimum_integrity},
                    {"mass_loss", f.mass_loss},
                    {"initial_mass", f.initial_mass},
                    {"solid_mass", f.solid_mass},
                    {"pyrolyzed_mass", f.pyrolyzed_mass},
                    {"molten_reservoir_mass", f.molten_reservoir_mass},
                    {"transferred_mass", f.transferred_mass},
                    {"thermal_depth_m", f.thermal_depth_m},
                    {"surface_area_m2", f.surface_area_m2},
                    {"surface_water_kg", f.surface_water_kg},
                    {"max_water_saturation", f.max_water_saturation},
                    {"mass_conservation_error", f.mass_conservation_error},
                    {"mass_budget_overflow", f.mass_budget_overflow},
                    {"mass_negative", f.mass_negative},
                    {"mass_invalid_elements", f.mass_invalid_elements},
                    {"temperature_valid", f.temperature_valid},
                    {"temperature_fresh", f.temperature_fresh},
                    {"mean_kelvin", f.mean_kelvin},
                    {"min_kelvin", f.min_kelvin},
                    {"max_kelvin", f.max_kelvin},
                    {"domain", "surface_uv"},
                    {"semantics", f.semantics}
                });
            }
            return nlohmann::json{{"ok", true}, {"fields", std::move(rows)}};
        });
    }
    if (method == "fluid.get_combustion") {
        std::string domain=requireString(params,"domain");
        return enqueueQuery([domain](UIContext&) {
            rtapi::CombustibleFluidSettings s;
            auto r=rtapi::getCombustibleFluidSettings(domain,s);
            if(!r.ok) return json{{"__error",r.error}};
            return json{
                        {"enabled",s.enabled},
                        {"auto_ignite",s.auto_ignite},
                        {"ignition_temperature",s.ignition_temperature},
                        {"evaporation_rate",s.evaporation_rate},
                        {"surface_fuel_capacity",s.surface_fuel_capacity},
                        {"heat_release",s.heat_release},
                        {"smoke_yield",s.smoke_yield},
                        {"surface_cooling",s.surface_cooling}};
        });
    }
    if (method == "fluid.set_combustion") {
        std::string domain=requireString(params,"domain");
        return enqueueResult([domain,params](UIContext&) {
            rtapi::CombustibleFluidSettings s;
            auto r=rtapi::getCombustibleFluidSettings(domain,s);
            if(!r.ok) return r;
#define RT_FLUID_FIRE_JSON(name,type) \
            if(params.contains(#name)) s.name=params.at(#name).get<type>()
            RT_FLUID_FIRE_JSON(enabled,bool);
            if(params.contains("chemistry_preset"))
                return rtapi::Result::fail("chemistry_preset was removed: the chemistry is "
                                           "the domain's default_substance (fluid.set_param)");
            RT_FLUID_FIRE_JSON(auto_ignite,bool);
            RT_FLUID_FIRE_JSON(ignition_temperature,float);
            RT_FLUID_FIRE_JSON(evaporation_rate,float);
            RT_FLUID_FIRE_JSON(surface_fuel_capacity,float);
            RT_FLUID_FIRE_JSON(heat_release,float);
            RT_FLUID_FIRE_JSON(smoke_yield,float);
            RT_FLUID_FIRE_JSON(surface_cooling,float);
#undef RT_FLUID_FIRE_JSON
            return rtapi::updateCombustibleFluidSettings(domain,s);
        });
    }

    auto terrainInfoJson = [](const rtapi::TerrainInfo& info) {
        return json{{"id", info.id}, {"name", info.name},
                    {"resolution", json::array({info.width, info.height})},
                    {"size", info.size}, {"height_scale", info.height_scale},
                    // ★ `resolution` is the FIELD grid; `mesh_resolution` is the
                    // vertex grid dial (0 = follow the field) and `mesh_grid` is
                    // what was actually built, so a reader never re-derives the
                    // 0 case and never confuses the two resolutions.
                    {"mesh_resolution", info.mesh_resolution},
                    {"mesh_grid", json::array({info.mesh_width, info.mesh_height})},
                    {"paint_resolution", info.paint_resolution},
                    {"paint_grid", json::array({info.paint_width, info.paint_height})},
                    {"has_surface_semantic", info.has_surface_semantic},
                    {"surface_semantic_channels", json::array({
                        "flow", "wetness", "ice", "hardness"})},
                    {"has_node_graph", info.has_node_graph}, {"dirty", info.dirty}};
    };
    if (method == "terrain.get_lod") {
        return rtapi::terrainRasterLod();
    }
    if (method == "terrain.set_lod") {
        return enqueueQuery([settings = params.value("settings", json(nullptr))](UIContext&) {
            return rtapi::setTerrainRasterLodIpc(settings);
        });
    }
    if (method == "terrain.list") {
        return enqueueQuery([terrainInfoJson](UIContext&) {
            std::vector<rtapi::TerrainInfo> terrains;
            rtapi::Result r = rtapi::listTerrains(terrains);
            if (!r.ok) return json{{"__error", r.error}};
            json out = json::array();
            for (const auto& info : terrains) out.push_back(terrainInfoJson(info));
            return out;
        });
    }
    if (method == "terrain.get") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name, terrainInfoJson](UIContext&) {
            rtapi::TerrainInfo info;
            rtapi::Result r = rtapi::getTerrain(name, info);
            if (!r.ok) return json{{"__error", r.error}};
            return terrainInfoJson(info);
        });
    }
    if (method == "terrain.create") {
        std::string name = optionalString(params, "name", "Terrain");
        int resolution = optionalInt(params, "resolution", 1024);
        float size = optionalFloat(params, "size", 1000.0f);
        float height_scale = optionalFloat(params, "height_scale", 100.0f);
        int mesh_resolution = optionalInt(params, "mesh_resolution", 0);
        return enqueueQuery([name, resolution, size, height_scale, mesh_resolution,
                             terrainInfoJson](UIContext&) {
            rtapi::TerrainInfo info;
            rtapi::Result r = rtapi::createTerrain(name, resolution, size, height_scale,
                                                   mesh_resolution, info);
            if (!r.ok) return json{{"__error", r.error}};
            return terrainInfoJson(info);
        });
    }
    if (method == "terrain.import_heightmap") {
        std::string filepath = requireString(params, "filepath");
        std::string name = optionalString(params, "name", "TerrainImported");
        float size = optionalFloat(params, "size", 1000.0f);
        float height_scale = optionalFloat(params, "height_scale", 100.0f);
        int max_resolution = optionalInt(params, "max_resolution", 2048);
        return enqueueQuery([filepath, name, size, height_scale, max_resolution, terrainInfoJson](UIContext&) {
            rtapi::TerrainInfo info;
            rtapi::Result r = rtapi::importTerrainHeightmap(filepath, name, size, height_scale,
                                                            max_resolution, info);
            if (!r.ok) return json{{"__error", r.error}};
            return terrainInfoJson(info);
        });
    }
    if (method == "terrain.set_mesh_resolution") {
        std::string name = requireString(params, "name");
        int mesh_resolution = requireInt(params, "mesh_resolution");
        return enqueueQuery([name, mesh_resolution, terrainInfoJson](UIContext&) {
            rtapi::TerrainInfo info;
            rtapi::Result r = rtapi::setTerrainMeshResolution(name, mesh_resolution, info);
            if (!r.ok) return json{{"__error", r.error}};
            return terrainInfoJson(info);
        });
    }
    if (method == "terrain.set_paint_resolution") {
        std::string name = requireString(params, "name");
        int paint_resolution = requireInt(params, "paint_resolution");
        return enqueueQuery([name, paint_resolution, terrainInfoJson](UIContext&) {
            rtapi::TerrainInfo info;
            rtapi::Result r = rtapi::setTerrainPaintResolution(name, paint_resolution, info);
            if (!r.ok) return json{{"__error", r.error}};
            return terrainInfoJson(info);
        });
    }
    if (method == "terrain.remove") {
        std::string name = requireString(params, "name");
        return enqueueResult([name](UIContext&) { return rtapi::removeTerrain(name); });
    }
    if (method == "terrain.export_heightmap") {
        std::string name = requireString(params, "name");
        std::string filepath = requireString(params, "filepath");
        return enqueueResult([name, filepath](UIContext&) {
            return rtapi::exportTerrainHeightmap(name, filepath);
        });
    }
    auto terrainEvaluationJson = [](const rtapi::TerrainEvaluationInfo& info) {
        return json{{"terrain", info.terrain_name}, {"state", info.state},
                    {"progress", info.progress}, {"current_node_id", info.current_node_id},
                    {"error", info.error}, {"path", info.path}};
    };
    if (method == "terrain.evaluate") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name, terrainEvaluationJson](UIContext&) {
            rtapi::TerrainEvaluationInfo info;
            rtapi::Result r = rtapi::evaluateTerrain(name, info);
            if (!r.ok) return json{{"__error", r.error}};
            return terrainEvaluationJson(info);
        });
    }
    if (method == "terrain.evaluation_status") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name, terrainEvaluationJson](UIContext&) {
            rtapi::TerrainEvaluationInfo info;
            rtapi::Result r = rtapi::getTerrainEvaluationStatus(name, info);
            if (!r.ok) return json{{"__error", r.error}};
            return terrainEvaluationJson(info);
        });
    }
    auto frozenNodeJson = [](const rtapi::TerrainFrozenNodeInfo& info) {
        return json{{"node_id", info.node_id}, {"node_name", info.node_name},
                    {"type_id", info.type_id}, {"state", info.state},
                    {"settings_changed", info.settings_changed}, {"width", info.width},
                    {"height", info.height}, {"bytes", info.bytes}, {"file", info.file}};
    };
    if (method == "terrain.list_frozen_nodes") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name, frozenNodeJson](UIContext&) {
            std::vector<rtapi::TerrainFrozenNodeInfo> nodes;
            rtapi::Result r = rtapi::listTerrainFrozenNodes(name, nodes);
            if (!r.ok) return json{{"__error", r.error}};
            json list = json::array();
            for (const auto& node : nodes) list.push_back(frozenNodeJson(node));
            return json{{"nodes", std::move(list)}};
        });
    }
    if (method == "terrain.set_node_frozen") {
        std::string name = requireString(params, "name");
        const int node_id = requireInt(params, "node_id");
        const bool frozen = optionalBool(params, "frozen", true);
        return enqueueQuery([name, node_id, frozen, frozenNodeJson](UIContext&) {
            rtapi::TerrainFrozenNodeInfo info;
            rtapi::Result r = rtapi::setTerrainNodeFrozen(
                name, static_cast<unsigned int>(node_id), frozen, info);
            if (!r.ok) return json{{"__error", r.error}};
            return frozenNodeJson(info);
        });
    }
    if (method == "terrain.cancel_evaluation") {
        std::string name = requireString(params, "name");
        return enqueueResult([name](UIContext&) { return rtapi::cancelTerrainEvaluation(name); });
    }
    if (method == "terrain.erode") {
        std::string name = requireString(params, "name");
        rtapi::TerrainErosionSettings settings;
        settings.type = optionalString(params, "type", "hydraulic");
        settings.backend = optionalString(params, "backend", "auto");
        settings.iterations = optionalInt(params, "iterations", 0);
        settings.seed = static_cast<unsigned int>(optionalInt(params, "seed", 1337));
        settings.strength = optionalFloat(params, "strength", 0.2f);
        settings.direction = optionalFloat(params, "direction", 45.0f);
        settings.talus_angle = optionalFloat(params, "talus_angle", 0.5f);
        settings.amount = optionalFloat(params, "amount", 0.3f);
        settings.undo = optionalBool(params, "undo", true);
        // Landscape Evolution Model cycle. The negative defaults are sentinels
        // meaning "leave the solver default alone", so a caller that tunes one
        // dial does not silently reset the other twenty.
        settings.fluvial_cycle = optionalInt(params, "fluvial_cycle", -1);
        settings.fluvial_quality = optionalString(params, "fluvial_quality", "");
        settings.fluvial_iterations = optionalInt(params, "fluvial_iterations", -1);
        settings.fluvial_time_step = optionalFloat(params, "fluvial_time_step", -1.0f);
        settings.rain_rate = optionalFloat(params, "rain_rate", -1.0f);
        settings.orographic_rain = optionalFloat(params, "orographic_rain", -1.0f);
        settings.rain_wind_degrees = optionalFloat(params, "rain_wind_degrees", -1000.0f);
        settings.incision_k = optionalFloat(params, "incision_k", -1.0f);
        settings.stream_power_m = optionalFloat(params, "stream_power_m", -1.0f);
        settings.stream_power_n = optionalFloat(params, "stream_power_n", -1.0f);
        settings.transport_k = optionalFloat(params, "transport_k", -1.0f);
        settings.sediment_cover = optionalFloat(params, "sediment_cover", -1.0f);
        settings.settling_velocity = optionalFloat(params, "settling_velocity", -1.0f);
        settings.sediment_route_steps = optionalInt(params, "sediment_route_steps", -1);
        settings.avulsion_interval = optionalInt(params, "avulsion_interval", -1);
        settings.alluvium_steps = optionalInt(params, "alluvium_steps", -1);
        settings.drainage_refresh_interval = optionalInt(params, "drainage_refresh_interval", -1);
        settings.drainage_fill_passes = optionalInt(params, "drainage_fill_passes", -1);
        settings.drainage_accumulate_passes = optionalInt(params, "drainage_accumulate_passes", -1);
        settings.drainage_coarsest_size = optionalInt(params, "drainage_coarsest_size", -1);
        settings.flat_gradient = optionalFloat(params, "flat_gradient", -1.0f);
        settings.flat_resolve_passes = optionalInt(params, "flat_resolve_passes", -1);
        settings.mass_wasting = optionalInt(params, "mass_wasting", -1);
        settings.repose_angle_degrees = optionalFloat(params, "repose_angle_degrees", -1.0f);
        settings.alluvium_slope_degrees = optionalFloat(params, "alluvium_slope_degrees", -1.0f);
        settings.alluvium_rate = optionalFloat(params, "alluvium_rate", -1.0f);
        settings.alluvium_consolidation = optionalFloat(params, "alluvium_consolidation", -1.0f);
        settings.mass_wasting_rate = optionalFloat(params, "mass_wasting_rate", -1.0f);
        settings.mass_wasting_steps = optionalInt(params, "mass_wasting_steps", -1);
        settings.hillslope_diffusion = optionalFloat(params, "hillslope_diffusion", -1.0f);
        settings.incision_safety = optionalFloat(params, "incision_safety", -1.0f);
        settings.deposition_safety = optionalFloat(params, "deposition_safety", -1.0f);
        settings.max_step_meters = optionalFloat(params, "max_step_meters", -1.0f);
        settings.lake_epsilon_meters = optionalFloat(params, "lake_epsilon_meters", -1.0f);
        settings.headwater_area_km2 = optionalFloat(params, "headwater_area_km2", -1.0f);
        return enqueueResult([name, settings](UIContext&) { return rtapi::erodeTerrain(name, settings); });
    }
    if (method == "terrain.erosion_stats") {
        return enqueueQuery([](UIContext&) {
            rtapi::TerrainErosionStats stats;
            const auto result = rtapi::getTerrainErosionStats(stats);
            if (!result.ok) return json{{"__error", result.error}};
            return json{
                {"eroded", stats.eroded},
                {"deposited", stats.deposited},
                {"exported", stats.exported},
                {"carried", stats.carried},
                {"mass_error", stats.mass_error},
                {"mass_error_fraction", stats.mass_error_fraction},
                {"lake_cells", stats.lake_cells},
                {"lake_area_fraction", stats.lake_area_fraction},
                {"max_drainage_area_km2", stats.max_drainage_area_km2},
                {"max_drainage_area_fraction", stats.max_drainage_area_fraction},
                {"deep_lake_cells", stats.deep_lake_cells},
                {"deep_lake_area_fraction", stats.deep_lake_area_fraction},
                {"deepest_lake_meters", stats.deepest_lake_meters},
                {"deposited_cells", stats.deposited_cells},
                {"deposited_area_fraction", stats.deposited_area_fraction},
                {"deepest_deposit_meters", stats.deepest_deposit_meters},
                {"mean_deposit_meters", stats.mean_deposit_meters},
                {"drainage_density", stats.drainage_density},
                {"unresolved_flat_cells", stats.unresolved_flat_cells},
                {"unresolved_flat_fraction", stats.unresolved_flat_fraction},
                {"cycle_iterations", stats.cycle_iterations},
                {"gpu_path", stats.gpu_path}};
        });
    }
    if (method == "terrain.apply_preset") {
        std::string name = requireString(params, "name");
        std::string preset = requireString(params, "preset");
        bool replace_graph = optionalBool(params, "replace_graph", false);
        bool add_satmap = optionalBool(params, "add_satmap", false);
        return enqueueQuery([name, preset, replace_graph, add_satmap](UIContext&) {
            std::vector<std::string> faults;
            const auto result = rtapi::applyTerrainPreset(
                name, preset, faults, replace_graph, add_satmap);
            if (!result.ok) return json{{"__error", result.error}};
            // wiring_faults is the measurement, not decoration: an empty list
            // is the only evidence the setup actually connected everything.
            return json{{"applied", true},
                        {"wiring_faults", faults},
                        {"wiring_fault_count", static_cast<int>(faults.size())}};
        });
    }
    if (method == "terrain.list_fields") {
        std::string name = requireString(params, "terrain");
        return enqueueQuery([name](UIContext&) {
            std::vector<std::string> fields;
            rtapi::Result r = rtapi::listTerrainAnalysisFields(name, fields);
            if (!r.ok) return json{{"__error", r.error}};
            return json(fields);
        });
    }
    if (method == "terrain.field_stats") {
        std::string terrainName = requireString(params, "terrain");
        std::string fieldName = requireString(params, "field");
        int histogramBins = optionalInt(params, "histogram_bins", 0);
        std::vector<rtapi::TerrainFieldCoordinate> coordinates;
        if (params.contains("samples")) {
            if (!params["samples"].is_array())
                throw std::runtime_error("invalid array param: samples");
            coordinates.reserve(params["samples"].size());
            for (const auto& coordinate : params["samples"]) {
                if (!coordinate.is_array() || coordinate.size() != 2 ||
                    !coordinate[0].is_number_integer() ||
                    !coordinate[1].is_number_integer()) {
                    throw std::runtime_error("each samples entry must be [x, y] integers");
                }
                coordinates.push_back({coordinate[0].get<int>(), coordinate[1].get<int>()});
            }
        }
        return enqueueQuery([terrainName, fieldName, histogramBins,
                             coordinates = std::move(coordinates)](UIContext&) {
            rtapi::TerrainFieldStats stats;
            const auto result = rtapi::getTerrainFieldStats(
                terrainName, fieldName, histogramBins, coordinates, stats);
            if (!result.ok) return json{{"__error", result.error}};
            json samples = json::array();
            for (const auto& sample : stats.samples) {
                samples.push_back({{"x", sample.x}, {"y", sample.y}, {"value", sample.value}});
            }
            return json{
                {"terrain", stats.terrain}, {"field", stats.field},
                {"width", stats.width}, {"height", stats.height},
                {"channels", stats.channels}, {"value_count", stats.value_count},
                {"finite_count", stats.finite_count},
                {"non_finite_count", stats.non_finite_count},
                {"nonzero_count", stats.nonzero_count},
                {"nonzero_fraction", stats.nonzero_fraction},
                {"min", stats.minimum}, {"max", stats.maximum}, {"mean", stats.mean},
                {"constant", stats.constant},
                {"histogram_min", stats.histogram_min},
                {"histogram_max", stats.histogram_max},
                {"histogram", stats.histogram}, {"samples", samples}};
        });
    }
    if (method == "terrain.list_layers") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            std::vector<rtapi::TerrainLayerInfo> layers;
            const auto result = rtapi::listTerrainLayers(name, layers);
            if (!result.ok) return json{{"__error", result.error}};
            json out = json::array();
            for (const auto& l : layers) {
                out.push_back({{"slot", l.slot},
                               {"channel", l.channel},
                               {"semantic_overlay", l.semantic_overlay},
                               {"bound", l.bound},
                               {"material", l.material},
                               {"uv_scale", l.uv_scale},
                               {"overlay_strength", l.overlay_strength},
                               // Overlays render UNDER the snow the splat map
                               // placed; this exempts a slot from that burial.
                               {"overlay_ignore_cover", l.overlay_ignore_cover},
                               {"terrain_blend", l.terrain_blend},
                               {"soil", l.soil},
                               // channel_coverage 0 on a bound overlay means
                               // the graph never fills that channel, so the
                               // material cannot appear no matter the dials.
                               {"channel_measured", l.channel_measured},
                               // channel_constant: min==max, a flat fill that
                               // selects nothing while reporting full coverage.
                               {"channel_constant", l.channel_constant},
                               {"channel_min", l.channel_min},
                               {"channel_max", l.channel_max},
                               {"channel_mean", l.channel_mean},
                               {"channel_coverage", l.channel_coverage}});
            }
            return json{{"layers", out}};
        });
    }
    if (method == "terrain.set_layer") {
        std::string name = requireString(params, "name");
        int slot = requireInt(params, "slot");
        // Absent means "leave alone"; an explicit empty material clears the
        // slot. Collapsing those two would make clearing impossible.
        const bool hasMaterial = params.contains("material") && !params["material"].is_null();
        const bool hasUvScale = params.contains("uv_scale") && !params["uv_scale"].is_null();
        const bool hasStrength = params.contains("overlay_strength") &&
            !params["overlay_strength"].is_null();
        const bool setBlend = params.contains("terrain_blend");
        if (setBlend && (!params["terrain_blend"].is_number_integer() ||
            params["terrain_blend"] < 0 || params["terrain_blend"] > 7)) {
            throw std::runtime_error("terrain_blend requires an integer from 0 to 7");
        }
        int blend = setBlend ? params.at("terrain_blend").get<int>() : 0;
        const bool hasIgnoreCover = params.contains("overlay_ignore_cover") &&
            !params["overlay_ignore_cover"].is_null();
        const bool hasSoil = params.contains("soil") && !params["soil"].is_null();
        if ((hasMaterial && !params["material"].is_string()) ||
            (hasUvScale && !params["uv_scale"].is_number()) ||
            (hasStrength && !params["overlay_strength"].is_number()) ||
            (hasIgnoreCover && !params["overlay_ignore_cover"].is_boolean()) ||
            (hasSoil && !params["soil"].is_string()))
            throw std::runtime_error("terrain.set_layer: material and soil must be strings, "
                                     "uv_scale and overlay_strength numbers, overlay_ignore_cover a boolean (or null)");
        std::string material = hasMaterial ? params["material"].get<std::string>() : std::string();
        std::string soil = hasSoil ? params["soil"].get<std::string>() : std::string();
        float uvScale = hasUvScale ? params["uv_scale"].get<float>() : 1.0f;
        float strength = hasStrength ? params["overlay_strength"].get<float>() : 1.0f;
        bool ignoreCover = hasIgnoreCover ? params["overlay_ignore_cover"].get<bool>() : false;
        return enqueueResult([name, slot, hasMaterial, material, hasUvScale, uvScale,
                              hasStrength, strength, hasIgnoreCover, ignoreCover, setBlend, blend,
                              hasSoil, soil](UIContext&) {
            return rtapi::setTerrainLayer(name, slot,
                                          hasMaterial ? &material : nullptr,
                                          hasUvScale ? &uvScale : nullptr,
                                          hasStrength ? &strength : nullptr,
                                          hasIgnoreCover ? &ignoreCover : nullptr,
                                          setBlend ? &blend : nullptr,
                                          hasSoil ? &soil : nullptr);
        });
    }
    if (method == "terrain.list_satmap_presets") {
        return enqueueQuery([](UIContext&) {
            std::vector<rtapi::TerrainSatMapPresetInfo> presets;
            const auto result = rtapi::listTerrainSatMapPresets(presets);
            if (!result.ok) return json{{"__error", result.error}};
            json items = json::array();
            for (const auto& preset : presets) items.push_back({
                {"id", preset.id}, {"label", preset.label}, {"category", preset.category},
                {"description", preset.description}, {"version", preset.version},
                {"layer_count", preset.layer_count}});
            return items;
        });
    }
    if (method == "terrain.apply_satmap_preset") {
        std::string name = requireString(params, "name");
        std::string preset = requireString(params, "preset");
        return enqueueQuery([name, preset](UIContext&) {
            std::vector<std::string> warnings;
            const auto result = rtapi::applyTerrainSatMapPreset(name, preset, warnings);
            if (!result.ok) return json{{"__error", result.error}};
            return json{{"ok", true}, {"warnings", warnings}};
        });
    }
    if (method == "terrain.slope_area_fit") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            rtapi::TerrainSlopeAreaFit fit;
            const auto result = rtapi::getTerrainSlopeAreaFit(name, fit);
            if (!result.ok) return json{{"__error", result.error}};
            return json{
                {"measured", fit.measured},
                // Read r_squared FIRST: a confident theta fitted to scatter is
                // exactly the number that ends a debugging session early.
                {"r_squared", fit.r_squared},
                {"concavity_index", fit.concavity_index},
                {"intercept", fit.intercept},
                {"bin_count", fit.bin_count},
                {"channel_cells", fit.channel_cells},
                {"flow_peak", fit.flow_peak},
                {"status", fit.status}};
        });
    }
    if (method == "terrain.landform_stats") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            rtapi::TerrainLandformStats st;
            const auto result = rtapi::getTerrainLandformStats(name, st);
            if (!result.ok) return json{{"__error", result.error}};
            return json{
                {"measured", st.measured},
                {"status", st.status},
                {"width", st.width},
                {"height", st.height},
                {"size_meters", st.size_meters},
                {"cell_meters", st.cell_meters},
                {"relief_meters", st.relief_meters},
                {"flat_fraction", st.flat_fraction},
                {"gentle_fraction", st.gentle_fraction},
                {"median_slope_deg", st.median_slope_deg},
                {"p95_slope_deg", st.p95_slope_deg},
                // Rock: how much of the map is too steep to hold soil, and
                // whether the steep part is rough. Read the two together.
                {"cliff_fraction", st.cliff_fraction},
                {"roughness_slope_ratio", st.roughness_slope_ratio},
                {"steep_roughness_meters", st.steep_roughness_meters},
                {"gentle_roughness_meters", st.gentle_roughness_meters},
                // The ladder the scalar below is derived from. Published so
                // the reader can see the curve rather than trust a threshold.
                {"relief_window_meters", st.relief_window_meters},
                {"relief_window_relief", st.relief_window_relief},
                // Relief added by the last doubling of the window: the
                // sharpest read on whether the tile has broad landforms.
                {"broad_growth", st.broad_growth},
                {"landform_scale_meters", st.landform_scale_meters},
                {"landform_scale_saturated", st.landform_scale_saturated},
                {"realised_hurst", st.realised_hurst},
                {"hurst_sample_count", st.hurst_sample_count},
                // Macro-micro coherence: the worst octave's departure from the
                // fitted power law, and the scale it sits at.
                {"spectrum_kink", st.spectrum_kink},
                {"spectrum_kink_signed", st.spectrum_kink_signed},
                {"spectrum_kink_meters", st.spectrum_kink_meters},
                {"local_relief_p10", st.local_relief_p10},
                {"local_relief_p90", st.local_relief_p90},
                {"local_relief_ratio", st.local_relief_ratio},
                {"lowland_fraction", st.lowland_fraction},
                {"midland_fraction", st.midland_fraction},
                {"hypsometric_integral", st.hypsometric_integral}};
        });
    }
    if (method == "terrain.flow_authority") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            rtapi::TerrainFlowAuthority authority;
            const auto result = rtapi::getTerrainFlowAuthority(name, authority);
            if (!result.ok) return json{{"__error", result.error}};
            return json{
                {"has_flow_node", authority.has_flow_node},
                {"evaluated", authority.evaluated},
                {"discharge_measured", authority.discharge_measured},
                // The state nothing else reports: geometry-derived channels
                // rendered over an eroded surface, still looking like rivers.
                {"erosion_unwired", authority.erosion_unwired},
                {"source", authority.source},
                {"has_river_network", authority.has_river_network},
                {"river_network_source", authority.river_network_source},
                {"river_area_physical", authority.river_area_physical},
                {"river_direction_channels", authority.river_direction_channels},
                {"river_lake_mask_connected", authority.river_lake_mask_connected},
                {"river_lake_spill_connected", authority.river_lake_spill_connected}};
        });
    }
    if (method == "terrain.calculate_flow") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            rtapi::TerrainFlowStats stats;
            const auto result = rtapi::calculateTerrainFlow(name, stats);
            if (!result.ok) return json{{"__error", result.error}};
            return json{
                {"width", stats.width},
                {"height", stats.height},
                {"max_accumulation", stats.max_accumulation},
                {"mean_accumulation", stats.mean_accumulation},
                {"channel_cells", stats.channel_cells},
                {"border_terminations", stats.border_terminations},
                {"inland_terminations", stats.inland_terminations},
                {"inland_termination_ratio", stats.inland_termination_ratio}};
        });
    }
    if (method == "terrain.sample_height") {
        std::string name = requireString(params, "name");
        float world_x = requireFloat(params, "world_x");
        float world_z = requireFloat(params, "world_z");
        return enqueueQuery([name, world_x, world_z](UIContext&) {
            float height = 0.0f;
            rtapi::Result r = rtapi::sampleTerrainHeight(name, world_x, world_z, height);
            if (!r.ok) return json{{"__error", r.error}};
            return json(height);
        });
    }
    // Terrain brush strokes. `dabs` is a list of [world_x, world_z] pairs: a
    // stroke is a drag, and a single-point-only surface would only ever test a
    // case the artist does not produce.
    auto readTerrainDabs = [](const json& p) {
        if (!p.contains("dabs") || !p.at("dabs").is_array() || p.at("dabs").empty())
            throw std::runtime_error("missing/invalid parameter: dabs");
        std::vector<rtapi::TerrainBrushDab> dabs;
        for (const auto& value : p.at("dabs")) {
            if (!value.is_array() || value.size() != 2)
                throw std::runtime_error("each terrain dab must be [world_x, world_z]");
            rtapi::TerrainBrushDab dab;
            dab.world_x = value[0].get<float>();
            dab.world_z = value[1].get<float>();
            dabs.push_back(dab);
        }
        return dabs;
    };
    if (method == "terrain.sculpt") {
        std::string name = requireString(params, "name");
        auto dabs = readTerrainDabs(params);
        rtapi::TerrainSculptSettings settings;
        settings.mode = optionalString(params, "mode", "raise");
        settings.radius = optionalFloat(params, "radius", 5.0f);
        settings.strength = optionalFloat(params, "strength", 0.5f);
        settings.curve = optionalFloat(params, "curve", 2.0f);
        settings.dt = optionalFloat(params, "dt", 1.0f / 60.0f);
        settings.use_fixed_height = optionalBool(params, "use_fixed_height", false);
        settings.flatten_target = optionalFloat(params, "flatten_target", 0.0f);
        settings.stamp_texture_path = optionalString(params, "stamp_texture", "");
        settings.stamp_rotation = optionalFloat(params, "stamp_rotation", 0.0f);
        settings.undo = optionalBool(params, "undo", true);
        return enqueueQuery([name, dabs, settings](UIContext&) {
            rtapi::TerrainBrushResult out;
            const auto r = rtapi::sculptTerrain(name, dabs, settings, out);
            if (!r.ok) return json{{"__error", r.error}};
            return json{
                {"dab_count", out.dab_count},
                {"height_before", out.height_before},
                {"height_after", out.height_after},
                {"height_delta", out.height_after - out.height_before},
                {"field_min_before", out.field_min_before},
                {"field_max_before", out.field_max_before},
                {"field_min_after", out.field_min_after},
                {"field_max_after", out.field_max_after}};
        });
    }
    if (method == "terrain.paint_splat") {
        std::string name = requireString(params, "name");
        auto dabs = readTerrainDabs(params);
        rtapi::TerrainSplatPaintSettings settings;
        settings.channel = optionalInt(params, "channel", 0);
        settings.radius = optionalFloat(params, "radius", 5.0f);
        settings.strength = optionalFloat(params, "strength", 1.0f);
        settings.dt = optionalFloat(params, "dt", 1.0f / 60.0f);
        settings.undo = optionalBool(params, "undo", true);
        return enqueueQuery([name, dabs, settings](UIContext&) {
            rtapi::TerrainSplatPaintResult out;
            const auto r = rtapi::paintTerrainSplat(name, dabs, settings, out);
            if (!r.ok) return json{{"__error", r.error}};
            return json{
                {"dab_count", out.dab_count},
                {"channel", out.channel},
                {"coverage_before", out.coverage_before},
                {"coverage_after", out.coverage_after},
                {"coverage_delta", out.coverage_after - out.coverage_before}};
        });
    }
    if (method == "terrain.carve_river") {
        std::string name = requireString(params, "name");
        std::string river = requireString(params, "river");
        rtapi::TerrainRiverCarveSettings settings;
        settings.mode = optionalString(params, "mode", "natural");
        settings.depth_multiplier = optionalFloat(params, "depth_multiplier", 1.0f);
        settings.smoothness = optionalFloat(params, "smoothness", 0.5f);
        settings.post_erosion = optionalBool(params, "post_erosion", false);
        settings.post_erosion_iterations = optionalInt(params, "post_erosion_iterations", 12);
        settings.noise_strength = optionalFloat(params, "noise_strength", 0.3f);
        settings.deep_pools = optionalBool(params, "deep_pools", true);
        settings.riffles = optionalBool(params, "riffles", true);
        settings.asymmetric_banks = optionalBool(params, "asymmetric_banks", true);
        settings.point_bars = optionalBool(params, "point_bars", true);
        settings.undo = optionalBool(params, "undo", true);
        return enqueueResult([name, river, settings](UIContext&) {
            return rtapi::carveTerrainRiver(name, river, settings);
        });
    }
    if (method == "terrain.list_rivers") {
        return enqueueQuery([](UIContext&) {
            std::vector<rtapi::TerrainRiverInfo> rivers;
            rtapi::Result r = rtapi::listTerrainRivers(rivers);
            if (!r.ok) return json{{"__error", r.error}};
            json out = json::array();
            for (const auto& river : rivers) {
                out.push_back(json{{"id", river.id}, {"name", river.name},
                                   {"control_points", river.control_point_count},
                                   {"follow_terrain", river.follow_terrain}});
            }
            return out;
        });
    }

    // ── Undo / Redo ─────────────────────────────────────────────────────
    auto hairSettingsJson = [](const rtapi::HairSettings& s) {
        return json{{"guide_count",s.guide_count},{"children_per_guide",s.children_per_guide},{"points_per_strand",s.points_per_strand},{"length",s.length},{"length_variation",s.length_variation},{"root_radius",s.root_radius},{"tip_radius",s.tip_radius},{"clumpiness",s.clumpiness},{"child_radius",s.child_radius},{"curl_frequency",s.curl_frequency},{"curl_radius",s.curl_radius},{"wave_frequency",s.wave_frequency},{"wave_amplitude",s.wave_amplitude},{"frizz",s.frizz},{"roughness",s.roughness},{"gravity",s.gravity},{"force_influence",s.force_influence},{"use_dynamics",s.use_dynamics},{"physics_damping",s.physics_damping},{"physics_stiffness",s.physics_stiffness},{"physics_mass",s.physics_mass},{"use_tangent_shading",s.use_tangent_shading},{"use_bspline",s.use_bspline},{"subdivisions",s.subdivisions},{"use_mesh_map",s.use_mesh_map},{"lift",s.lift}};
    };
    auto hairInfoJson = [hairSettingsJson](const rtapi::HairGroomInfo& i) {
        json j{{"name",i.name},{"bound_mesh",i.bound_mesh},{"guide_count",i.guide_count},{"child_count",i.child_count},{"point_count",i.point_count},{"material",i.material},{"visible",i.visible},{"dirty",i.dirty},{"settings",hairSettingsJson(i.settings)}};
        unsigned lighting=0;
        if(rtapi::getHairCinematicBounces(i.name,lighting).ok) j["cinematic_bounces"]=lighting;
        json physical;
        if(rtapi::getHairMaterialParams(i.name,physical).ok) j["material_params"]=std::move(physical);
        if (!i.strands.empty()) {
            json arr = json::array();
            for (const auto& s : i.strands) {
                json pts = json::array();
                for (const auto& p : s.points) pts.push_back({p.x, p.y, p.z});
                arr.push_back({{"points", std::move(pts)}, {"has_coat_color", s.has_coat_color},
                               {"coat_color", {s.coat_color.x, s.coat_color.y, s.coat_color.z}}});
            }
            j["strands"] = std::move(arr);
        }
        return j;
    };
    auto readHairSettings = [](const json& p, rtapi::HairSettings s) {
#define RT_HAIR_JSON(n,t) if (p.contains(#n)) s.n=p.at(#n).get<t>()
        RT_HAIR_JSON(guide_count,uint32_t); RT_HAIR_JSON(children_per_guide,uint32_t); RT_HAIR_JSON(points_per_strand,uint32_t); RT_HAIR_JSON(length,float); RT_HAIR_JSON(length_variation,float); RT_HAIR_JSON(root_radius,float); RT_HAIR_JSON(tip_radius,float); RT_HAIR_JSON(clumpiness,float); RT_HAIR_JSON(child_radius,float); RT_HAIR_JSON(curl_frequency,float); RT_HAIR_JSON(curl_radius,float); RT_HAIR_JSON(wave_frequency,float); RT_HAIR_JSON(wave_amplitude,float); RT_HAIR_JSON(frizz,float); RT_HAIR_JSON(roughness,float); RT_HAIR_JSON(gravity,float); RT_HAIR_JSON(force_influence,float); RT_HAIR_JSON(use_dynamics,bool); RT_HAIR_JSON(physics_damping,float); RT_HAIR_JSON(physics_stiffness,float); RT_HAIR_JSON(physics_mass,float); RT_HAIR_JSON(use_tangent_shading,bool); RT_HAIR_JSON(use_bspline,bool); RT_HAIR_JSON(subdivisions,uint32_t); RT_HAIR_JSON(use_mesh_map,bool); RT_HAIR_JSON(lift,float);
#undef RT_HAIR_JSON
        return s;
    };
    if (method == "hair.list") return enqueueQuery([hairInfoJson](UIContext&) { std::vector<rtapi::HairGroomInfo> v; auto r=rtapi::listHairGrooms(v); if(!r.ok)return json{{"__error",r.error}}; json out=json::array(); for(const auto& i:v)out.push_back(hairInfoJson(i)); return out; });
    if (method == "hair.get") { auto name=requireString(params,"name"); bool inc=optionalBool(params,"include_strands",false); return enqueueQuery([name,inc,hairInfoJson](UIContext&){rtapi::HairGroomInfo i; auto r=rtapi::getHairGroom(name,i,inc); return r.ok?hairInfoJson(i):json{{"__error",r.error}};}); }
    if (method == "hair.create") { auto mesh=requireString(params,"mesh"); auto name=optionalString(params,"name","HairGroom"); auto s=readHairSettings(params,{}); return enqueueQuery([mesh,name,s,hairInfoJson](UIContext&){rtapi::HairGroomInfo i; auto r=rtapi::createHairGroom(mesh,name,s,i); return r.ok?hairInfoJson(i):json{{"__error",r.error}};}); }
    if (method == "hair.update") {
        auto name=requireString(params,"name");
        if(params.contains("material_params")) {
            if(params.size()!=2)throw std::runtime_error("set material_params separately from groom settings");
            return enqueueResult([name,edits=params.at("material_params")](UIContext&){return rtapi::updateHairMaterialParams(name,edits);});
        }
        if(params.contains("cinematic_bounces")) {
            const auto& value=params["cinematic_bounces"];
            if(params.size()!=2)throw std::runtime_error("set cinematic_bounces separately from geometry settings");
            if(!value.is_number_integer() || (value.is_number_unsigned() ? value.get<uint64_t>()>16u :
                (value.get<int64_t>()<0||value.get<int64_t>()>16)))throw std::runtime_error("cinematic_bounces must be an integer from 0 to 16");
            int n=optionalInt(params,"cinematic_bounces",0);
            return enqueueResult([name,n](UIContext&){return rtapi::setHairCinematicBounces(name,n);});
        }
        if(params.contains("visible")) (void)requireBool(params,"visible");
        return enqueueResult([name,params,readHairSettings](UIContext&){rtapi::HairGroomInfo i; auto r=rtapi::getHairGroom(name,i); if(!r.ok)return r; i.settings=readHairSettings(params,i.settings); bool visible=params.value("visible",i.visible); return rtapi::updateHairGroom(name,i.settings,params.contains("visible")?&visible:nullptr);});
    }
    if (method == "hair.rename") { auto name=requireString(params,"name"); auto next=requireString(params,"new_name"); return enqueueQuery([name,next,hairInfoJson](UIContext&){rtapi::HairGroomInfo i; auto r=rtapi::renameHairGroom(name,next,i); return r.ok?hairInfoJson(i):json{{"__error",r.error}};}); }
    if (method == "hair.remove") { auto name=requireString(params,"name"); return enqueueResult([name](UIContext&){return rtapi::removeHairGroom(name);}); }
    if (method == "hair.restyle") { auto name=requireString(params,"name"); return enqueueResult([name](UIContext&){return rtapi::restyleHairGroom(name);}); }
    if (method == "hair.list_presets") return enqueueQuery([](UIContext&){std::vector<std::string> presets; auto r=rtapi::listHairPresets(presets); return r.ok?json(presets):json{{"__error",r.error}};});
    if (method == "hair.apply_preset") { auto name=requireString(params,"name"); auto preset=requireString(params,"preset"); return enqueueResult([name,preset](UIContext&){return rtapi::applyHairPreset(name,preset);}); }
    if (method == "hair.trim") { auto name=requireString(params,"name"); float factor=requireFloat(params,"length_factor"); return enqueueResult([name,factor](UIContext&){return rtapi::trimHairGroom(name,factor);}); }
    if (method == "hair.grow") { auto name=requireString(params,"name"); float factor=requireFloat(params,"length_factor"); return enqueueResult([name,factor](UIContext&){return rtapi::growHairGroom(name,factor);}); }
    if (method == "hair.comb") { auto name=requireString(params,"name"); Vec3 direction=requireVec3(params,"direction"); float strength=optionalFloat(params,"strength",0.5f); float stiffness=optionalFloat(params,"root_stiffness",0.75f); return enqueueResult([name,direction,strength,stiffness](UIContext&){return rtapi::combHairGroom(name,direction,strength,stiffness);}); }
    if (method == "hair.smooth") { auto name=requireString(params,"name"); float strength=optionalFloat(params,"strength",0.5f); int iterations=optionalInt(params,"iterations",2); return enqueueResult([name,strength,iterations](UIContext&){return rtapi::smoothHairGroom(name,strength,iterations);}); }
    if (method == "hair.reset_simulation") { auto name=requireString(params,"name"); return enqueueResult([name](UIContext&){return rtapi::resetHairSimulation(name);}); }
    if (method == "hair.bake") { auto name=requireString(params,"name"); return enqueueResult([name](UIContext&){return rtapi::bakeHairGroom(name);}); }

    auto paintLayerJson = [](const rtapi::PaintLayerInfo& l) { return json{{"index",l.index},{"id",l.id},{"name",l.name},{"visible",l.visible},{"locked",l.locked},{"opacity",l.opacity},{"blend_mode",l.blend_mode},{"channels",l.channels}}; };
    auto paintTargetJson = [paintLayerJson](const rtapi::PaintTargetInfo& i) { json layers=json::array(); for(const auto& l:i.layers)layers.push_back(paintLayerJson(l)); return json{{"object",i.object_name},{"material_id",i.material_id},{"resolution",i.resolution},{"channels",i.channels},{"layers",layers}}; };
    if (method == "paint.get") { auto object=requireString(params,"object"); int material=optionalInt(params,"material_id",-1); return enqueueQuery([object,material,paintTargetJson](UIContext&){rtapi::PaintTargetInfo i; auto r=rtapi::getPaintTarget(object,material,i); return r.ok?paintTargetJson(i):json{{"__error",r.error}};}); }
    if (method == "paint.ensure") { auto object=requireString(params,"object"); int material=optionalInt(params,"material_id",-1); int resolution=optionalInt(params,"resolution",1024); return enqueueQuery([object,material,resolution,paintTargetJson](UIContext&){rtapi::PaintTargetInfo i; auto r=rtapi::ensurePaintTarget(object,material,resolution,i); return r.ok?paintTargetJson(i):json{{"__error",r.error}};}); }
    if (method == "paint.add_layer") { auto object=requireString(params,"object"); auto name=optionalString(params,"name","Paint Layer"); int material=optionalInt(params,"material_id",-1); int insert=optionalInt(params,"insert_at",-1); return enqueueQuery([object,name,material,insert,paintLayerJson](UIContext&){rtapi::PaintLayerInfo i; auto r=rtapi::addPaintLayer(object,material,name,insert,i); return r.ok?paintLayerJson(i):json{{"__error",r.error}};}); }
    if (method == "paint.remove_layer") { auto object=requireString(params,"object"); int layer=requireInt(params,"layer_index"); int material=optionalInt(params,"material_id",-1); return enqueueResult([object,layer,material](UIContext&){return rtapi::removePaintLayer(object,material,layer);}); }
    if (method == "paint.update_layer") { auto object=requireString(params,"object"); int layer=requireInt(params,"layer_index"); int material=optionalInt(params,"material_id",-1); return enqueueResult([object,layer,material,params](UIContext&){std::string name,blend; bool visible=true,locked=false; float opacity=1.0f; const std::string* pn=nullptr; const std::string* pb=nullptr; const bool* pv=nullptr; const bool* pl=nullptr; const float* po=nullptr; if(params.contains("name")){name=params.at("name").get<std::string>();pn=&name;} if(params.contains("visible")){visible=params.at("visible").get<bool>();pv=&visible;} if(params.contains("locked")){locked=params.at("locked").get<bool>();pl=&locked;} if(params.contains("opacity")){opacity=params.at("opacity").get<float>();po=&opacity;} if(params.contains("blend_mode")){blend=params.at("blend_mode").get<std::string>();pb=&blend;} return rtapi::updatePaintLayer(object,material,layer,pn,pv,pl,po,pb);}); }
    if (method == "paint.fill") { auto object=requireString(params,"object"); int layer=requireInt(params,"layer_index"); int material=optionalInt(params,"material_id",-1); auto channel=requireString(params,"channel"); Vec3 color=requireVec3(params,"color"); return enqueueResult([object,layer,material,channel,color](UIContext&){return rtapi::fillPaintLayer(object,material,layer,channel,color);}); }
    if (method == "paint.clear_channel") { auto object=requireString(params,"object"); int layer=requireInt(params,"layer_index"); int material=optionalInt(params,"material_id",-1); auto channel=requireString(params,"channel"); return enqueueResult([object,layer,material,channel](UIContext&){return rtapi::clearPaintLayerChannel(object,material,layer,channel);}); }
    if (method == "paint.duplicate_layer") { auto object=requireString(params,"object"); int layer=requireInt(params,"layer_index"); int material=optionalInt(params,"material_id",-1); return enqueueQuery([object,layer,material,paintLayerJson](UIContext&){rtapi::PaintLayerInfo i; auto r=rtapi::duplicatePaintLayer(object,material,layer,i); return r.ok?paintLayerJson(i):json{{"__error",r.error}};}); }
    if (method == "paint.move_layer") { auto object=requireString(params,"object"); int from=requireInt(params,"from_index"); int to=requireInt(params,"to_index"); int material=optionalInt(params,"material_id",-1); return enqueueResult([object,from,to,material](UIContext&){return rtapi::movePaintLayer(object,material,from,to);}); }
    if (method == "paint.merge_down") { auto object=requireString(params,"object"); int layer=requireInt(params,"layer_index"); int material=optionalInt(params,"material_id",-1); return enqueueResult([object,layer,material](UIContext&){return rtapi::mergePaintLayerDown(object,material,layer);}); }
    if (method == "paint.flatten") { auto object=requireString(params,"object"); int material=optionalInt(params,"material_id",-1); return enqueueResult([object,material](UIContext&){return rtapi::flattenPaintLayers(object,material);}); }
    if (method == "paint.bake_height_to_normal") { auto object=requireString(params,"object"); int material=optionalInt(params,"material_id",-1); float strength=optionalFloat(params,"strength",4.0f); bool clear=optionalBool(params,"clear_height",false); return enqueueResult([object,material,strength,clear](UIContext&){return rtapi::bakePaintHeightToNormal(object,material,strength,clear);}); }
    if (method == "paint.import_channel") { auto object=requireString(params,"object"); int layer=requireInt(params,"layer_index"); int material=optionalInt(params,"material_id",-1); auto channel=requireString(params,"channel"); auto path=requireString(params,"filepath"); return enqueueResult([object,layer,material,channel,path](UIContext&){return rtapi::importPaintChannel(object,material,layer,channel,path);}); }
    if (method == "paint.export_channel") { auto object=requireString(params,"object"); int layer=optionalInt(params,"layer_index",-1); int material=optionalInt(params,"material_id",-1); auto channel=requireString(params,"channel"); auto path=requireString(params,"filepath"); return enqueueResult([object,layer,material,channel,path](UIContext&){return rtapi::exportPaintChannel(object,material,layer,channel,path);}); }
    if (method == "paint.list_mask_presets") return enqueueQuery([](UIContext&){std::vector<std::string> presets; auto r=rtapi::listPaintMaskPresets(presets); return r.ok?json(presets):json{{"__error",r.error}};});
    if (method == "paint.apply_mask") { auto object=requireString(params,"object"); int layer=requireInt(params,"layer_index"); int material=optionalInt(params,"material_id",-1); auto preset=requireString(params,"preset"); float strength=optionalFloat(params,"strength",1.0f); unsigned int seed=static_cast<unsigned int>(optionalInt(params,"seed",1337)); return enqueueResult([object,layer,material,preset,strength,seed](UIContext&){return rtapi::applyPaintMaskPreset(object,material,layer,preset,strength,seed);}); }

    auto readSculptPoints = [](const json& p) {
        if (!p.contains("points") || !p.at("points").is_array())
            throw std::runtime_error("missing/invalid parameter: points");
        std::vector<Vec3> points;
        for (const auto& value : p.at("points")) {
            if (!value.is_array() || value.size() != 3)
                throw std::runtime_error("each sculpt point must be [x, y, z]");
            points.emplace_back(value[0].get<float>(), value[1].get<float>(), value[2].get<float>());
        }
        return points;
    };
    if (method == "sculpt.get") {
        auto object=requireString(params,"object");
        return enqueueQuery([object](UIContext&){rtapi::SculptInfo i; auto r=rtapi::getSculptInfo(object,i); return r.ok?json{{"object",i.object_name},{"vertex_count",i.vertex_count},{"has_mask",i.has_mask},{"mask_min",i.mask_min},{"mask_max",i.mask_max}}:json{{"__error",r.error}};});
    }
    if (method == "sculpt.stroke") {
        auto object=requireString(params,"object"); auto tool=requireString(params,"tool"); auto points=readSculptPoints(params);
        rtapi::SculptStrokeSettings s; s.tool=tool; s.points=std::move(points);
        s.radius=optionalFloat(params,"radius",0.25f); s.strength=optionalFloat(params,"strength",0.05f);
        s.falloff=optionalFloat(params,"falloff",0.75f); s.seed=static_cast<unsigned int>(optionalInt(params,"seed",1337));
        s.use_mask=optionalBool(params,"use_mask",true); s.undo=optionalBool(params,"undo",true);
        if (params.contains("direction")) s.direction=requireVec3(params,"direction");
        return enqueueResult([object,s](UIContext&){return rtapi::applySculptStroke(object,s);});
    }
    if (method == "sculpt.paint_mask") {
        auto object=requireString(params,"object"); auto points=readSculptPoints(params);
        float radius=requireFloat(params,"radius"); float value=requireFloat(params,"value");
        float strength=optionalFloat(params,"strength",1.0f); bool undo=optionalBool(params,"undo",true);
        return enqueueResult([object,points=std::move(points),radius,value,strength,undo](UIContext&){return rtapi::paintSculptMask(object,points,radius,value,strength,undo);});
    }
    if (method == "sculpt.mask_operation") {
        auto object=requireString(params,"object"); auto operation=requireString(params,"operation");
        unsigned int seed=static_cast<unsigned int>(optionalInt(params,"seed",1337)); bool undo=optionalBool(params,"undo",true);
        return enqueueResult([object,operation,seed,undo](UIContext&){return rtapi::applySculptMaskOperation(object,operation,seed,undo);});
    }

    if (method == "undo") {
        if (params.contains("transaction_id")) {
#ifdef RT_PLAYER
            throw std::runtime_error("transaction undo requires Studio");
#else
            const auto id = requireString(params, "transaction_id");
            return enqueueResult([id](UIContext&) { return rtapi::undoTransaction(id); });
#endif
        }
        return enqueueResult([](UIContext&) { return rtapi::undo(); });
    }
    if (method == "redo") {
        return enqueueResult([](UIContext&) { return rtapi::redo(); });
    }
    if (method == "undo_description") {
        return enqueueQuery([](UIContext&) { return json(rtapi::undoDescription()); });
    }
    if (method == "redo_description") {
        return enqueueQuery([](UIContext&) { return json(rtapi::redoDescription()); });
    }

    // ── Render ──────────────────────────────────────────────────────────
    if (method == "request_render") {
        return enqueueResult([](UIContext&) { return rtapi::requestRender(); });
    }
    if (method == "reset_accumulation") {
        return enqueueResult([](UIContext&) { return rtapi::resetAccumulation(); });
    }
    if (method == "render.start") {
        std::string path = requireString(params, "output_path");
        int spp = requireInt(params, "spp");
        return enqueueResult([path, spp](UIContext&) {
            return rtapi::renderFrame(path, spp);
        });
    }
    if (method == "render.status") {
        return enqueueQuery([](UIContext&) {
            rtapi::RenderJobInfo info = rtapi::renderStatus();
            const char* state = "idle";
            switch (info.state) {
                case rtapi::RenderJobState::Rendering: state = "rendering"; break;
                case rtapi::RenderJobState::Completed: state = "completed"; break;
                case rtapi::RenderJobState::Failed:    state = "failed";    break;
                case rtapi::RenderJobState::Cancelled: state = "cancelled"; break;
                default: break;
            }
            return json{{"state", state}, {"output_path", info.output_path},
                        {"error", info.error}, {"current_samples", info.current_samples},
                        {"target_samples", info.target_samples}, {"progress", info.progress}};
        });
    }
    if (method == "render.cancel") {
        return enqueueResult([](UIContext&) { return rtapi::cancelRender(); });
    }
    if (method == "render.volume_counters") {
        const bool on = requireBool(params, "enabled");
        std::array<float, 4> region{0.0f, 0.0f, 1.0f, 1.0f};
        if (params.contains("region")) {
            const json& r = params["region"];
            if (!r.is_array() || r.size() != 4)
                throw std::runtime_error("region must be [x0, y0, x1, y1] (normalized)");
            for (size_t i = 0; i < 4; ++i) {
                if (!r[i].is_number()) throw std::runtime_error("region values must be numbers");
                region[i] = r[i].get<float>();
            }
        }
        return enqueueResult([on, region](UIContext&) {
            return rtapi::setVolumeInstrumentation(on, region);
        });
    }
    if (method == "render.volume_light_cache") {
        return enqueueQuery([](UIContext&) {
            const rtapi::VolumeLightCacheInfo c = rtapi::volumeLightCache();
            json slots = json::array();
            for (const auto& s : c.slots) {
                slots.push_back(json{{"slot", s.slot},
                                     {"dims", json::array({s.dims[0], s.dims[1], s.dims[2]})},
                                     {"bytes", s.bytes},
                                     {"keyed", s.keyed}});
            }
            // `available` false = no Vulkan RT backend; `buffer_bytes` 0 = no
            // TLAS yet (the cache is RT-only). There is no off state.
            return json{{"available", c.available},
                        {"max_cells", c.max_cells},
                        {"buffer_bytes", c.buffer_bytes},
                        {"used_bytes", c.used_bytes},
                        {"channels", c.channels},
                        {"header_publishes", c.header_publishes},
                        {"slots", slots}};
        });
    }
    if (method == "render.volume_march_lod") {
        return enqueueQuery([](UIContext&) {
            const rtapi::VolumeMarchLodInfo l = rtapi::volumeMarchLod();
            return json{{"camera_light_stride", l.camera_light_stride},
                        {"secondary_light_stride", l.secondary_light_stride},
                        {"secondary_step_scale", l.secondary_step_scale},
                        {"secondary_max_steps", l.secondary_max_steps},
                        {"secondary_radiance_cache", l.secondary_radiance_cache},
                        {"camera_max_steps", l.camera_max_steps}};
        });
    }
    if (method == "render.set_volume_march_lod") {
        // Every field optional: omitted ones keep their current value.
        const bool hasCam = params.contains("camera_light_stride");
        const bool hasSec = params.contains("secondary_light_stride");
        const bool hasScale = params.contains("secondary_step_scale");
        const bool hasMax = params.contains("secondary_max_steps");
        const int cam = optionalInt(params, "camera_light_stride", 0);
        const int sec = optionalInt(params, "secondary_light_stride", 0);
        const int scale = optionalInt(params, "secondary_step_scale", 0);
        const int maxSteps = optionalInt(params, "secondary_max_steps", 0);
        const bool hasCameraMax = params.contains("camera_max_steps");
        const int cameraMax = optionalInt(params, "camera_max_steps", 0);
        const bool hasCache = params.contains("secondary_radiance_cache");
        const bool cache = hasCache ? requireBool(params, "secondary_radiance_cache") : true;
        return enqueueResult([=](UIContext&) {
            rtapi::VolumeMarchLodInfo l = rtapi::volumeMarchLod();
            if (hasCam) l.camera_light_stride = cam;
            if (hasSec) l.secondary_light_stride = sec;
            if (hasScale) l.secondary_step_scale = scale;
            if (hasMax) l.secondary_max_steps = maxSteps;
            if (hasCache) l.secondary_radiance_cache = cache;
            if (hasCameraMax) l.camera_max_steps = cameraMax;
            return rtapi::setVolumeMarchLod(l);
        });
    }
    if (method == "render.set_volume_light_cache") {
        const int maxCells = requireInt(params, "max_cells");
        return enqueueResult([maxCells](UIContext&) {
            return rtapi::setVolumeLightCache(maxCells);
        });
    }
    if (method == "render.get_settings") {
        return enqueueQuery([](UIContext&) {
            const rtapi::RenderBudgetInfo b = rtapi::renderBudget();
            return json{{"max_bounces", b.max_bounces},
                        {"diffuse_bounces", b.diffuse_bounces},
                        {"transmission_bounces", b.transmission_bounces},
                        {"rr_start_bounce", b.rr_start_bounce},
                        {"debug_view", b.debug_view},
                        {"debug_view_name", b.debug_view_name},
                        {"motion_profile_active", b.motion_profile_active},
                        {"effective_max_bounces", b.effective_max_bounces},
                        {"effective_diffuse_bounces", b.effective_diffuse_bounces},
                        {"effective_transmission_bounces", b.effective_transmission_bounces}};
        });
    }
    if (method == "render.rt_pipeline_status") {
        return enqueueQuery([](UIContext&) {
            const rtapi::RtPipelineStatusInfo s = rtapi::rtPipelineStatus();
            // null seconds = the driver gave no per-stage feedback.
            json stages = json::array();
            for (const auto& st : s.stage_seconds)
                stages.push_back({{"stage", st.name},
                                  {"seconds", st.seconds >= 0.0 ? json(st.seconds) : json(nullptr)}});
            return json{{"available", s.available},
                        {"backend", s.backend},
                        {"rt_pipeline_state", s.state},
                        {"variant", s.variant},
                        {"optimizing", s.optimizing},
                        {"awaiting_install", s.awaiting_install},
                        {"compile_seconds", s.compile_seconds},
                        // null = the driver gave no creation feedback, NOT a miss.
                        {"cache_hit", s.cache_hit_known ? json(s.cache_hit) : json(nullptr)},
                        {"cache_loaded", s.cache_loaded},
                        {"cache_loaded_bytes", s.cache_loaded_bytes},
                        {"cache_path", s.cache_path},
                        {"cache_reject_reason", s.cache_reject_reason},
                        {"deferred_threads", s.deferred_threads},
                        {"build_count", s.build_count},
                        {"stage_seconds", stages},
                        {"error", s.error}};
        });
    }
    if (method == "render.set_settings") {
        // Keys written inline so the descriptor generator can read them.
        std::optional<int> maxB, diffB, transB, dv, rr;
        std::optional<std::string> indirectSource;
        if (params.contains("max_bounces")) maxB = requireInt(params, "max_bounces");
        if (params.contains("diffuse_bounces")) diffB = requireInt(params, "diffuse_bounces");
        if (params.contains("transmission_bounces")) transB = requireInt(params, "transmission_bounces");
        if (params.contains("debug_view")) dv = requireInt(params, "debug_view");
        if (params.contains("rr_start_bounce")) rr = requireInt(params, "rr_start_bounce");
        if (params.contains("indirect_source")) {
            if (!params["indirect_source"].is_string()) {
                throw std::invalid_argument("indirect_source must be 'path' or 'probe'");
            }
            indirectSource = params["indirect_source"].get<std::string>();
        }
        return enqueueResult([maxB, diffB, transB, dv, rr, indirectSource](UIContext&) {
            if (indirectSource) {
                const auto src = rtapi::setIndirectSource(*indirectSource);
                if (!src.ok) return src;
            }
            return rtapi::setRenderBudget(maxB, diffB, transB, dv, rr);
        });
    }
    if (method == "render.motion_stats") {
        const std::string sample = optionalString(params, "sample", "");
        return enqueueQuery([sample](UIContext&) {
            const rtapi::MotionStatsInfo s = rtapi::motionStats(sample);
            json devices = json::array();
            for (const auto& d : s.devices) {
                devices.push_back(json{
                    {"role", d.role},
                    {"rt_available", d.rt_available},
                    {"rt_enabled", d.rt_enabled},
                    {"rt_history_valid", d.rt_history_valid},
                    {"halton_jitter", d.halton_jitter},
                    {"jitter", json::array({d.jitter_x, d.jitter_y})},
                    {"width", d.width},
                    {"height", d.height},
                    {"dispatches", d.dispatches},
                    {"object_motion_dispatches", d.object_motion_dispatches},
                    {"skinned_motion_dispatches", d.skinned_motion_dispatches},
                    {"history_resets", d.history_resets},
                    {"raster_available", d.raster_available},
                    {"raster_objects_available", d.raster_objects_available},
                    {"raster_reason", d.raster_reason}});
            }
            json out{{"enabled", s.enabled},
                     {"halton_jitter", s.halton_jitter},
                     {"devices", devices},
                     {"sampled", s.sampled}};
            if (!sample.empty()) {
                out["sample_source"] = s.sample_source;
                out["sample_role"] = s.sample_role;
                out["sample_reason"] = s.sample_reason;
                // Absent, not zero, when nothing was read back.
                if (s.sampled) {
                    out["pixels"] = s.pixels;
                    out["rejected_fraction"] = s.rejected_fraction;
                    out["reactive_fraction"] = s.reactive_fraction;
                    out["mean_dx"] = s.mean_dx;
                    out["mean_dy"] = s.mean_dy;
                    out["mean_motion_px"] = s.mean_motion_px;
                    out["max_motion_px"] = s.max_motion_px;
                }
            }
            return out;
        });
    }
    if (method == "render.set_motion") {
        // Keys written inline so the descriptor generator can read them.
        std::optional<bool> en, halton;
        if (params.contains("enabled")) en = requireBool(params, "enabled");
        if (params.contains("halton_jitter")) halton = requireBool(params, "halton_jitter");
        return enqueueResult([=](UIContext&) {
            return rtapi::setMotion(en, halton);
        });
    }
    if (method == "render.get_motion_profile") {
        return enqueueQuery([](UIContext&) {
            const rtapi::MotionProfileInfo m = rtapi::motionProfile();
            return json{{"enabled", m.enabled},
                        {"max_bounces", m.max_bounces},
                        {"diffuse_bounces", m.diffuse_bounces},
                        {"transmission_bounces", m.transmission_bounces},
                        {"settle_ms", m.settle_ms},
                        {"active", m.active}};
        });
    }
    if (method == "render.set_motion_profile") {
        // Keys written inline so the descriptor generator can read them.
        std::optional<bool> en;
        std::optional<int> maxB, diffB, transB, settle;
        if (params.contains("enabled")) en = requireBool(params, "enabled");
        if (params.contains("max_bounces")) maxB = requireInt(params, "max_bounces");
        if (params.contains("diffuse_bounces")) diffB = requireInt(params, "diffuse_bounces");
        if (params.contains("transmission_bounces")) transB = requireInt(params, "transmission_bounces");
        if (params.contains("settle_ms")) settle = requireInt(params, "settle_ms");
        return enqueueResult([=](UIContext&) {
            return rtapi::setMotionProfile(en, maxB, diffB, transB, settle);
        });
    }
    if (method == "render.get_denoiser") {
        return enqueueQuery([](UIContext&) {
            const rtapi::DenoiserInfo d = rtapi::denoiser();
            return json{{"viewport_enabled", d.viewport_enabled},
                        {"render_enabled", d.render_enabled},
                        {"timeline_enabled", d.timeline_enabled},
                        {"mode", d.mode},
                        {"quality", d.quality},
                        {"schedule", d.schedule},
                        {"blend", d.blend}};
        });
    }
    if (method == "render.set_denoiser") {
        // Keys written inline so the descriptor generator can read them.
        std::optional<bool> vp, rn, tl;
        std::optional<std::string> mode, quality, schedule;
        std::optional<float> blend;
        if (params.contains("viewport_enabled")) vp = requireBool(params, "viewport_enabled");
        if (params.contains("render_enabled")) rn = requireBool(params, "render_enabled");
        if (params.contains("timeline_enabled")) tl = requireBool(params, "timeline_enabled");
        if (params.contains("mode")) mode = requireString(params, "mode");
        if (params.contains("quality")) quality = requireString(params, "quality");
        if (params.contains("blend")) blend = requireFloat(params, "blend");
        if (params.contains("schedule")) schedule = requireString(params, "schedule");
        return enqueueResult([=](UIContext&) {
            return rtapi::setDenoiser(vp, rn, tl, mode, quality, blend, schedule);
        });
    }
    if (method == "render.denoiser_stats") {
        return enqueueQuery([](UIContext&) {
            const rtapi::DenoiserStatsInfo s = rtapi::denoiserStats();
            // mean is null (not 0) when nothing was denoised: no call is not a free call.
            return json{{"calls", s.calls},
                        {"succeeded", s.succeeded},
                        {"gpu_path", s.gpu_path},
                        {"cpu_path", s.cpu_path},
                        {"surface_path", s.surface_path},
                        {"repeat_sample_calls", s.repeat_sample_calls},
                        {"converged_calls", s.converged_calls},
                        {"skipped_by_schedule", s.skipped_by_schedule},
                        {"cache_presents", s.cache_presents},
                        {"total_ms", s.total_ms},
                        {"mean_ms", s.calls ? json(s.total_ms / double(s.calls)) : json(nullptr)},
                        {"max_ms", s.max_ms},
                        {"last_ms", s.last_ms},
                        {"last_width", s.last_width},
                        {"last_height", s.last_height},
                        {"last_sample_count", s.last_sample_count},
                        {"last_path", s.last_path}};
        });
    }
    if (method == "render.reset_denoiser_stats") {
        return enqueueResult([](UIContext&) {
            rtapi::resetDenoiserStats();
            return rtapi::Result::success();
        });
    }
    if (method == "render.volume_stats") {
        return enqueueQuery([](UIContext&) {
            const rtapi::VolumeInstrumentationInfo s = rtapi::volumeStats();
            json devices = json::array();
            for (const auto& d : s.devices) {
                devices.push_back(json{
                    {"role", d.role}, {"enabled", d.enabled},
                    {"region", json::array({d.region[0], d.region[1], d.region[2], d.region[3]})},
                    {"paths_traced", d.paths_traced}, {"volume_rays", d.volume_rays}});
            }
            // `available` and `enabled` ship alongside the numbers on purpose. A
            // caller that reads only the counters cannot tell an all-zero
            // snapshot caused by "counters were never switched on" from one
            // caused by "no ray entered a volume" — and those lead to opposite
            // conclusions about the scene.
            return json{
                {"available", s.available},
                {"enabled", s.enabled},
                {"volume_rays", s.volume_rays},
                {"density_samples", s.density_samples},
                {"shadow_density_samples", s.shadow_density_samples},
                {"empty_segments_skipped", s.empty_segments_skipped},
                {"topology_segments_skipped", s.topology_segments_skipped},
                {"majorant_segments_skipped", s.majorant_segments_skipped},
                {"majorant_queries", s.majorant_queries},
                {"majorant_available_queries", s.majorant_available_queries},
                {"extinction_terminations", s.extinction_terminations},
                {"step_budget_exhausted", s.step_budget_exhausted},
                {"completed_intervals", s.completed_intervals},
                {"temporal_accepted", s.temporal_accepted},
                {"temporal_rejected", s.temporal_rejected},
                {"solid_probe_runs", s.solid_probe_runs},
                {"solid_probe_hits", s.solid_probe_hits},
                {"gas_handoffs", s.gas_handoffs},
                {"layered_handoffs", s.layered_handoffs},
                {"arbiter_rejects", s.arbiter_rejects},
                {"teleports", s.teleports},
                {"arbiter_candidates", s.arbiter_candidates},
                {"arbiter_gate_open", s.arbiter_gate_open},
                {"arbiter_no_box", s.arbiter_no_box},
                {"arbiter_empty_range", s.arbiter_empty_range},
                {"arbiter_no_crossing", s.arbiter_no_crossing},
                {"region", json::array({s.region_min_x, s.region_min_y,
                                        s.region_max_x, s.region_max_y})},
                {"paths_traced", s.paths_traced},
                {"paths_bounce_capped", s.paths_bounce_capped},
                {"paths_pass_capped", s.paths_pass_capped},
                {"charged_specular", s.charged_specular},
                {"charged_diffuse", s.charged_diffuse},
                {"charged_transmission", s.charged_transmission},
                {"charged_other", s.charged_other},
                {"free_passes", s.free_passes},
                {"medium_passes", s.medium_passes},
                {"arbiter_started_inside", s.arbiter_started_inside},
                {"arbiter_inside_found", s.arbiter_inside_found},
                {"walk_paths", s.walk_paths},
                {"walk_events", s.walk_events},
                {"walk_probe_traces", s.walk_probe_traces},
                {"walk_shadow_traces", s.walk_shadow_traces},
                {"walk_shadow_skipped", s.walk_shadow_skipped},
                {"walk_event_capped", s.walk_event_capped},
                {"sdf_main_samples", s.sdf_main_samples},
                {"sdf_main_queries", s.sdf_main_queries},
                {"sdf_main_skipped", s.sdf_main_skipped},
                {"sdf_arbiter_samples", s.sdf_arbiter_samples},
                {"sdf_arbiter_queries", s.sdf_arbiter_queries},
                {"sdf_arbiter_skipped", s.sdf_arbiter_skipped},
                {"light_cache_hits", s.light_cache_hits},
                {"light_cache_misses", s.light_cache_misses},
                {"light_cache_fills", s.light_cache_fills},
                {"light_cache_fill_samples", s.light_cache_fill_samples},
                {"camera_volume_rays", s.camera_volume_rays},
                {"camera_density_samples", s.camera_density_samples},
                {"camera_shadow_density_samples", s.camera_shadow_density_samples},
                {"secondary_volume_rays", s.secondary_volume_rays},
                {"secondary_density_samples", s.secondary_density_samples},
                {"secondary_shadow_density_samples", s.secondary_shadow_density_samples},
                {"radiance_cache_marches", s.radiance_cache_marches},
                {"radiance_cache_fallbacks", s.radiance_cache_fallbacks},
                {"devices", devices}};
        });
    }
    if (method == "render.volume_tables") {
        return enqueueQuery([](UIContext&) {
            const rtapi::VolumeTablesInfo t = rtapi::volumeTables();
            json backends = json::array();
            for (const auto& b : t.backends) {
                backends.push_back(json{
                    {"role", b.role},
                    {"is_vulkan", b.is_vulkan},
                    {"instance_count", b.instance_count},
                    {"buffer_allocated", b.buffer_allocated},
                    {"sim_device_is_this_backends", b.sim_device_is_this_backends},
                    {"dense_gas_mirror_buffers", b.dense_gas_mirror_buffers}});
            }
            // Two rows means two Vulkan devices in this session. A "viewport"
            // row with instance_count == 0 while "render" is non-zero is the
            // realtime volume failure by itself: the raster viewport cannot draw
            // a volume it was never given, and nothing else reports that.
            return json{{"available", t.available}, {"backends", backends}};
        });
    }
    if (method == "render.instance_stats") {
        return enqueueQuery([](UIContext&) {
            const rtapi::InstancePreparationInfo t = rtapi::instancePreparationStats();
            json backends = json::array();
            for (const auto& b : t.backends) {
                backends.push_back(json{
                    {"role", b.role},
                    {"is_vulkan", b.is_vulkan},
                    {"gpu_path_available", b.gpu_path_available},
                    {"gpu_path_used_last_frame", b.gpu_path_used_last_frame},
                    {"last_path", b.last_path},
                    {"instance_count", b.instance_count},
                    {"dirty_group_count", b.dirty_group_count},
                    {"upload_bytes", b.upload_bytes},
                    {"cpu_prepare_ms", b.cpu_prepare_ms},
                    {"gpu_dispatches", b.gpu_dispatches},
                    {"cpu_fallbacks", b.cpu_fallbacks},
                    {"sphere_records", b.sphere_records},
                    {"sphere_pool_capacity", b.sphere_pool_capacity}});
            }
            return json{{"available", t.available}, {"backends", backends}};
        });
    }
    if (method == "render.probe_surface_composition") {
        if (!params.contains("point") || !params["point"].is_array() || params["point"].size() != 3)
            throw std::runtime_error("point must be [x, y, z]");
        const float point[3] = {params["point"][0].get<float>(), params["point"][1].get<float>(),
                                params["point"][2].get<float>()};
        return enqueueQuery([point](UIContext&) {
            json rows = json::array();
            for (const auto& r : rtapi::probeSurfaceComposition(point)) {
                rows.push_back({
                    {"role", r.role}, {"found", r.found}, {"has_buffer", r.has_buffer},
                    {"slot", r.slot}, {"vdb_id", r.vdb_id},
                    {"cell", json::array({r.cell[0], r.cell[1], r.cell[2]})},
                    {"device", json::array({r.device[0], r.device[1], r.device[2]})},
                    {"host_found", r.host_found},
                    {"host", json::array({r.host[0], r.host[1], r.host[2]})},
                    {"address_offset", r.address_offset}, {"uvw_bytes", r.uvw_bytes}});
            }
            return json{{"ok", true}, {"backends", rows}};
        });
    }
    if (method == "render.volume_slots") {
        return enqueueQuery([](UIContext&) {
            const rtapi::VolumeSlotsInfo t = rtapi::volumeSlots();
            json backends = json::array();
            for (const auto& b : t.backends) {
                json slots = json::array();
                for (const auto& s : b.slots) {
                    slots.push_back(json{
                        {"slot", s.slot}, {"stable_key", s.stable_key},
                        {"name", s.name}, {"vdb_id", s.vdb_id},
                        {"published", s.published}, {"packet_order", s.packet_order},
                        {"has_contents", s.has_contents},
                        {"is_active", s.is_active}, {"source", s.source},
                        {"volume_type", s.volume_type},
                        {"has_density", s.has_density},
                        {"has_temperature", s.has_temperature},
                        {"density_device_local", s.density_device_local},
                        {"temperature_device_local", s.temperature_device_local},
                        {"iso_material_slot", s.iso_material_slot},
                        {"has_uvw", s.has_uvw},
                        {"has_composition", s.has_composition},
                        {"uvw_dim", nlohmann::json::array({s.uvw_dim[0], s.uvw_dim[1], s.uvw_dim[2]})},
                        {"emission_mode", s.emission_mode},
                        {"color_ramp_enabled", s.color_ramp_enabled},
                        {"blackbody_intensity", s.blackbody_intensity},
                        {"temperature_scale", s.temperature_scale},
                        {"temperature_min", s.temperature_min},
                        {"temperature_max", s.temperature_max},
                        {"aabb_min", json::array({s.aabb_min.x, s.aabb_min.y, s.aabb_min.z})},
                        {"aabb_max", json::array({s.aabb_max.x, s.aabb_max.y, s.aabb_max.z})}});
                }
                backends.push_back(json{
                    {"role", b.role}, {"is_vulkan", b.is_vulkan},
                    {"upload_serial", b.upload_serial},
                    {"preview_material_count", b.preview_material_count},
                    {"instance_count", b.instance_count}, {"slots", slots}});
            }
            json domains = json::array();
            for (const auto& d : t.domains) {
                domains.push_back(json{
                    {"system", d.system}, {"domain_index", d.domain_index},
                    {"domain", d.domain}, {"type", d.type},
                    {"render_mode", d.render_mode}, {"vdb_id", d.vdb_id},
                    {"has_volume", d.has_volume}, {"volume_name", d.volume_name},
                    {"fog_vdb_id", d.fog_vdb_id}, {"has_fog_volume", d.has_fog_volume},
                    {"fog_volume_name", d.fog_volume_name}});
            }
            return json{{"available", t.available}, {"backends", backends},
                        {"domains", domains}};
        });
    }
    // -- sim_graph.* : every method names the scope it means -----------------
    //
    // *** `scope` is REQUIRED and there is no active-domain fallback. Making it
    // optional would let a script that forgot it configure whichever entity
    // happened to be selected, succeed, and report nothing.
    // `owner` is the entity name; it is unused for scope "world" (there is one).
    if (method == "sim_graph.list") {
        return enqueueQuery([](UIContext&) {
            json arr = json::array();
            for (const auto& g : rtapi::simGraphList())
                arr.push_back(json{{"scope", g.scope}, {"owner", g.owner},
                                   {"nodes", g.node_count},
                                   {"owner_node", g.owner_node},
                                   {"owner_missing", g.owner_missing}});
            return json{{"graphs", arr}};
        });
    }
    if (method == "sim_graph.create") {
        std::string scope = requireString(params, "scope");
        std::string owner = optionalString(params, "owner", "");
        return enqueueResult([scope, owner](UIContext&) {
            return rtapi::simGraphCreate(scope, owner);
        });
    }
    if (method == "sim_graph.delete") {
        std::string scope = requireString(params, "scope");
        std::string owner = optionalString(params, "owner", "");
        return enqueueResult([scope, owner](UIContext&) {
            return rtapi::simGraphDelete(scope, owner);
        });
    }
    if (method == "sim_graph.clear") {
        std::string scope = requireString(params, "scope");
        std::string owner = optionalString(params, "owner", "");
        return enqueueResult([scope, owner](UIContext&) {
            return rtapi::simGraphClear(scope, owner);
        });
    }
    if (method == "sim_graph.add_node") {
        std::string scope = requireString(params, "scope");
        std::string owner = optionalString(params, "owner", "");
        std::string type_id = requireString(params, "type");
        return enqueueQuery([scope, owner, type_id](UIContext&) {
            uint32_t id = 0;
            auto r = rtapi::simGraphAddNode(scope, owner, type_id, id);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"id", id}};
        });
    }
    if (method == "sim_graph.set_node") {
        std::string scope = requireString(params, "scope");
        std::string owner = optionalString(params, "owner", "");
        int node_id = requireInt(params, "node");
        std::string key = requireString(params, "key");
        std::string value = requireString(params, "value");
        return enqueueResult([scope, owner, node_id, key, value](UIContext&) {
            return rtapi::simGraphSetNodeText(scope, owner,
                                              static_cast<uint32_t>(node_id), key, value);
        });
    }
    if (method == "sim_graph.connect") {
        std::string scope = requireString(params, "scope");
        std::string owner = optionalString(params, "owner", "");
        int from_node = requireInt(params, "from_node");
        int to_node = requireInt(params, "to_node");
        int from_pin = optionalInt(params, "from_pin", 0);
        int to_pin = optionalInt(params, "to_pin", 0);
        return enqueueResult([scope, owner, from_node, from_pin, to_node, to_pin](UIContext&) {
            return rtapi::simGraphConnect(scope, owner,
                                          static_cast<uint32_t>(from_node), from_pin,
                                          static_cast<uint32_t>(to_node), to_pin);
        });
    }
    if (method == "sim_graph.evaluate") {
        std::string scope = requireString(params, "scope");
        std::string owner = optionalString(params, "owner", "");
        return enqueueQuery([scope, owner](UIContext&) {
            const rtapi::SimGraphEvaluation e = rtapi::simGraphEvaluate(scope, owner);
            json commands = json::array();
            for (const auto& c : e.commands) {
                commands.push_back(json{{"kind", c.kind}, {"scope", c.scope},
                                        {"target", c.target},
                                        {"key", c.key}, {"value", c.value},
                                        {"text", c.text}, {"source_node", c.source_node}});
            }
            json restarts = json::array();
            for (const auto& r : e.restart_requests)
                restarts.push_back(json{{"node", r.node_id}, {"reason", r.reason}});
            // ★ commands are the graph's INTENT, in dependency order. Nothing was
            // applied by this call, and restart_requests were reported, not acted on.
            // * `error` carries WHY nothing was evaluated. Without it an
            // unfound graph and a graph that declares nothing look identical.
            return json{{"evaluated", e.evaluated},
                        {"error", e.error},
                        {"commands", commands},
                        {"restart_requests", restarts}};
        });
    }
    if (method == "sim_graph.nodes") {
        std::string scope = requireString(params, "scope");
        std::string owner = optionalString(params, "owner", "");
        return enqueueQuery([scope, owner](UIContext&) {
            std::vector<rtapi::SimNodeInfo> nodes;
            const rtapi::Result found = rtapi::simGraphNodes(scope, owner, nodes);
            // ★ A missing graph is an ERROR, not an empty node list. Reporting
            // zero nodes would tell the caller its owner name was fine.
            if (!found.ok) return json{{"__error", found.error}};
            json arr = json::array();
            for (const auto& n : nodes) {
                json j{{"id", n.id}, {"owner_node", n.is_owner_node},
                       {"type", n.type_id}, {"name", n.display_name},
                       {"enabled", n.enabled}, {"inputs", n.input_count},
                       {"outputs", n.output_count}, {"domain", n.domain},
                       {"channel", n.channel}, {"source", n.source}};
                if (n.has_stats) {
                    // stats_available false = could NOT measure. Distinct from zero.
                    j["stats_available"] = n.stats_available;
                    j["particle_count"] = n.particle_count;
                    // array_in_sync false: the backing array is longer than the
                    // live particle count. Reported, not hidden — the statistics
                    // still cover the live particles only.
                    j["array_size"] = n.array_size;
                    j["array_in_sync"] = n.array_in_sync;
                    // Surface Inspect: false = the host mirror was not refreshed
                    // since the last dispatch, so these are the previous
                    // readback's numbers (or the initialisation values).
                    j["host_fresh"] = n.host_fresh;
                    j["min_value"] = n.min_value;
                    j["max_value"] = n.max_value;
                    j["mean_value"] = n.mean_value;
                }
                if (n.has_cache_status) {
                    j["cache_valid"] = n.cache_valid;
                    j["cache_baking"] = n.cache_baking;
                    // ★ A cache that exists but no longer matches the authored
                    // config. Reported separately from `cache_valid` because it
                    // IS valid — it just describes a different scene.
                    j["cache_stale"] = n.cache_stale;
                    j["cache_ram_frames"] = n.cache_ram_frames;
                }
                if (!n.fields.empty()) {
                    json fields = json::array();
                    for (const auto& f : n.fields) {
                        // ★ in_use false = this graph has no opinion about the
                        // parameter. It is NOT the same as a value of zero.
                        fields.push_back(json{{"key", f.key},
                                              {"in_use", f.in_use},
                                              {"value", f.value},
                                              {"requires_restart", f.requires_restart}});
                    }
                    j["fields"] = fields;
                }
                arr.push_back(std::move(j));
            }
            return json{{"nodes", arr}};
        });
    }
    if (method == "sim_graph.set_node_value") {
        std::string scope = requireString(params, "scope");
        std::string owner = optionalString(params, "owner", "");
        int node_id = requireInt(params, "node");
        std::string key = requireString(params, "key");
        float value = requireFloat(params, "value");
        return enqueueResult([scope, owner, node_id, key, value](UIContext&) {
            return rtapi::simGraphSetNodeValue(scope, owner,
                                               static_cast<uint32_t>(node_id), key, value);
        });
    }
    if (method == "sim_graph.apply") {
        std::string scope = requireString(params, "scope");
        std::string owner = optionalString(params, "owner", "");
        bool allow_restart = optionalBool(params, "allow_restart", false);
        return enqueueQuery([scope, owner, allow_restart](UIContext&) {
            const rtapi::SimApplyResult r = rtapi::simGraphApply(scope, owner, allow_restart);
            // ★ `refused` is not an error: it is the graph asking permission to
            // discard a running simulation. Reported, never done silently.
            return json{{"ok", r.ok}, {"applied", r.applied},
                        {"overrides_held", r.overrides_held},
                        {"refused", r.refused}, {"failed", r.failed}};
        });
    }
    if (method == "sim_graph.clear_overrides") {
        return enqueueResult([](UIContext&) { return rtapi::simGraphClearOverrides(); });
    }
    if (method == "matter.exchanges") {
        return enqueueQuery([](UIContext&) {
            const rtapi::MatterExchangeReport report = rtapi::matterExchangeReport();
            nlohmann::json rows = nlohmann::json::array();
            for (const auto& e : report.exchanges) {
                rows.push_back({
                    {"event_id", e.event_id}, {"kind", e.kind},
                    {"source", e.source}, {"target", e.target},
                    {"substance", e.substance},
                    {"source_mass_kg", e.source_mass_kg},
                    {"target_mass_kg", e.target_mass_kg},
                    {"source_energy_j", e.source_energy_j},
                    {"target_energy_j", e.target_energy_j},
                    {"latent_required_j", e.latent_required_j},
                    {"latent_accounted_j", e.latent_accounted_j},
                    {"source_momentum_kg_m_s", {
                        e.source_momentum_kg_m_s.x,
                        e.source_momentum_kg_m_s.y,
                        e.source_momentum_kg_m_s.z}},
                    {"target_momentum_kg_m_s", {
                        e.target_momentum_kg_m_s.x,
                        e.target_momentum_kg_m_s.y,
                        e.target_momentum_kg_m_s.z}}
                });
            }
            return nlohmann::json{
                {"traced", report.traced}, {"step", report.step},
                {"exchanges", std::move(rows)},
                {"source_mass_kg", report.source_mass_kg},
                {"target_mass_kg", report.target_mass_kg},
                {"mass_error_kg", report.mass_error_kg},
                {"source_energy_j", report.source_energy_j},
                {"target_energy_j", report.target_energy_j},
                {"latent_required_j", report.latent_required_j},
                {"latent_accounted_j", report.latent_accounted_j},
                {"energy_error_j", report.energy_error_j}
            };
        });
    }
    if (method == "sim_graph.couplings") {
        return enqueueQuery([](UIContext&) {
            const rtapi::SimCouplingReport r = rtapi::simGraphCouplings();
            auto pack = [](const std::vector<rtapi::SimCouplingEntry>& v) {
                json arr = json::array();
                for (const auto& e : v) {
                    arr.push_back(json{
                        {"coupling", e.coupling},
                        {"producer", e.producer}, {"consumer", e.consumer},
                        {"source_domain", e.source_domain},
                        {"target_domain", e.target_domain},
                        {"active", e.active}, {"source_node", e.source_node},
                        {"scope", e.scope}, {"owner", e.owner}});
                }
                return arr;
            };
            // ★ `traced` distinguishes "stepped and nothing coupled" from "never
            // asked". An empty `actual` alone cannot tell those apart, and
            // reading it as zero is the mistake this flag exists to prevent.
            return json{{"declared", pack(r.declared)},
                        {"actual", pack(r.actual)},
                        {"traced", r.traced},
                        {"order_matches", r.order_matches},
                        {"declared_not_running", r.declared_not_running},
                        {"running_not_declared", r.running_not_declared}};
        });
    }
    // ── rt.attr: unified attribute discovery + measurement (section 9.5-9.6) ──
    // Replaces the split sim_graph.attributes/surface_attributes pair: one
    // surface for object|domain|world, and the measurement half that used to
    // require placing a Field/Surface Inspect node in a graph just to read a
    // number.
    if (method == "attr.list") {
        std::string scope = requireString(params, "scope");
        std::string id = optionalString(params, "id", "");
        return enqueueQuery([scope, id](UIContext&) {
            return json{{"attributes", rtapi::listAttributes(scope, id)}};
        });
    }
    if (method == "attr.stats") {
        std::string scope = requireString(params, "scope");
        std::string id = optionalString(params, "id", "");
        std::string name = requireString(params, "name");
        return enqueueQuery([scope, id, name](UIContext&) {
            rtapi::AttrStatsInfo s;
            const rtapi::Result r = rtapi::getAttributeStats(scope, id, name, s);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"available", s.available}, {"count", s.count},
                        {"array_size", s.array_size}, {"in_sync", s.in_sync},
                        {"min_value", s.min_value}, {"max_value", s.max_value},
                        {"mean_value", s.mean_value}};
        });
    }
    if (method == "sim_graph.domain_intersections") {
        std::string domain = requireString(params, "domain");
        return enqueueQuery([domain](UIContext&) {
            std::vector<rtapi::SimIntersectionEntry> entries;
            const rtapi::Result r = rtapi::simDomainIntersections(domain, entries);
            if (!r.ok) return json{{"__error", r.error}};
            json arr = json::array();
            for (const auto& e : entries)
                arr.push_back(json{{"name", e.name}, {"kind", e.kind},
                                   {"intersects", e.intersects},
                                   {"measurable", e.measurable}});
            return json{{"entries", arr}};
        });
    }
    // ── rt.editor: which editor is on screen, as values ─────────────────────
    // ★ See the EditorState note in RtApi.h. This is not a crack in the "panels
    // are not scripted" rule; it is the part of the panel that was never a draw
    // call. Without it an agent cannot tell whether the UI agrees with the core,
    // and that disagreement is this repo's most expensive bug class.
    if (method == "editor.get_state") {
        return enqueueQuery([](UIContext&) {
            const rtapi::EditorState s = rtapi::editorState();
            return json{{"bottom_editor", s.bottom_editor},
                        {"node_editor_domain", s.node_editor_domain},
                        {"node_editor_open", s.node_editor_open},
                        {"open_editors", s.open_editors},
                        {"sim_graph_scope", s.sim_graph_scope},
                        {"sim_graph_owner", s.sim_graph_owner},
                        {"properties_tab", s.properties_tab}};
        });
    }
    // ── rt.perf: where the time went ────────────────────────────────────────
    // ★★ Deliberately NOT enqueued onto the frame loop. Every other query here
    // is, because it reads scene state and must not race the UI thread. These
    // read a self-locking counter registry instead, and the moment worth asking
    // about is precisely when the frame loop is busy — an enqueued read would
    // block behind the very work it is trying to describe, and only ever report
    // finished builds.
    if (method == "perf.list") {
        json arr = json::array();
        for (const rtapi::PerfSection& s : rtapi::perfSections()) {
            arr.push_back({{"name", s.name},
                           {"last_ms", s.last_ms},
                           {"total_ms", s.total_ms},
                           {"max_ms", s.max_ms},
                           {"count", s.count},
                           {"last_rss_delta_mb", s.last_rss_delta_mb},
                           {"rss_after_mb", s.rss_after_mb},
                           {"rss_measured", s.rss_measured},
                           {"seq", s.seq}});
        }
        return arr;
    }
    if (method == "perf.get") {
        const std::string name = requireString(params, "name");
        rtapi::PerfSection s;
        // ★ A missing section returns found:false, never zeros. A zeroed timing
        // reads as "measured, and it was free" — the exact shape of silent
        // failure this repository keeps paying for.
        if (!rtapi::perfSection(name, s)) return json{{"found", false}, {"name", name}};
        return json{{"found", true},
                    {"name", s.name},
                    {"last_ms", s.last_ms},
                    {"total_ms", s.total_ms},
                    {"max_ms", s.max_ms},
                    {"count", s.count},
                    {"last_rss_delta_mb", s.last_rss_delta_mb},
                    {"rss_after_mb", s.rss_after_mb},
                    {"rss_measured", s.rss_measured},
                    {"seq", s.seq}};
    }
    if (method == "perf.reset") {
        rtapi::perfReset();
        return json{{"ok", true}};
    }
    if (method == "perf.set_logging") {
        const bool enabled = requireBool(params, "enabled");
        rtapi::perfSetLogging(enabled);
        return json{{"ok", true}, {"logging", rtapi::perfLogging()}};
    }
    // Unlike the timing reads above this one walks the live backends, so it
    // IS enqueued: a backend torn down mid-read would be a use-after-free.
    if (method == "perf.get_gpu_memory") {
        return enqueueQuery([](UIContext&) {
            const rtapi::GpuMemoryReport r = rtapi::gpuMemoryReport();
            json devices = json::array();
            for (const auto& d : r.devices) {
                json cats = json::object();
                for (const auto& c : d.categories) {
                    cats[c.name] = json{{"device_local_bytes", c.device_local_bytes},
                                        {"host_bytes", c.host_bytes},
                                        {"allocations", c.allocations}};
                }
                devices.push_back(json{
                    {"role", d.role}, {"backend", d.backend}, {"tracked", d.tracked},
                    {"device_local_bytes", d.device_local_bytes},
                    {"host_bytes", d.host_bytes}, {"allocations", d.allocations},
                    {"categories", cats},
                    {"compaction", json{
                        {"supported", d.compaction_supported},
                        {"compacted", d.compacted},
                        {"skipped_skinned", d.compaction_skipped_skinned},
                        {"failures", d.compaction_failures},
                        {"bytes_before", d.compaction_bytes_before},
                        {"bytes_after", d.compaction_bytes_after}}}});
            }
            return json{{"vram_measured", r.vram_measured},
                        {"vram_usage_bytes", r.vram_usage_bytes},
                        {"vram_budget_bytes", r.vram_budget_bytes},
                        {"tracked_device_local_bytes", r.tracked_device_local_bytes},
                        {"untracked_bytes", r.untracked_bytes},
                        {"simulation", json::parse(r.simulation_memory_json)},
                        {"blas_compaction_enabled", r.blas_compaction_enabled},
                        {"devices", devices}};
        });
    }
    // Enqueued for the same reason as get_gpu_memory: it reaches into the
    // simulation's compute backend, which a scene teardown can replace.
    if (method == "perf.gpu_kernel_timings") {
        const bool reset = params.value("reset", false);
        const bool wetPaintFallback = params.value("wet_paint_fallback", false);
        return enqueueQuery([reset, wetPaintFallback](UIContext&) {
            const rtapi::GpuKernelTimingReport r =
                rtapi::gpuKernelTimings(reset, wetPaintFallback);
            json kernels = json::array();
            for (const auto& k : r.kernels) {
                json entry{{"kernel", k.kernel}, {"ms", k.ms}, {"calls", k.calls}};
                if (!k.samples_ms.empty()) {
                    entry["samples_ms"] = k.samples_ms;
                }
                kernels.push_back(std::move(entry));
            }
            return json{{"supported", r.supported},
                        {"enabled", r.enabled},
                        {"total_ms", r.total_ms},
                        {"kernels", kernels}};
        });
    }
    if (method == "perf.set_gpu_kernel_timing") {
        const bool enabled = requireBool(params, "enabled");
        const bool wetPaintFallback = params.value("wet_paint_fallback", false);
        return enqueueResult([enabled, wetPaintFallback](UIContext&) {
            return rtapi::setGpuKernelTiming(enabled, wetPaintFallback);
        });
    }
    if (method == "perf.set_blas_compaction") {
        const bool enabled = requireBool(params, "enabled");
        return enqueueResult([enabled](UIContext&) {
            return rtapi::setBlasCompaction(enabled);
        });
    }
    if (method == "editor.set_bottom_editor") {
        std::string name = requireString(params, "name");
        return enqueueResult([name](UIContext&) { return rtapi::setBottomEditor(name); });
    }
    if (method == "editor.set_properties_tab") {
        std::string name = requireString(params, "name");
        return enqueueResult([name](UIContext&) { return rtapi::setPropertiesTab(name); });
    }
    if (method == "editor.set_node_domain") {
        std::string name = requireString(params, "name");
        return enqueueResult([name](UIContext&) { return rtapi::setNodeEditorDomain(name); });
    }
    if (method == "editor.set_sim_graph_scope") {
        std::string scope = requireString(params, "scope");
        std::string owner = optionalString(params, "owner", "");
        return enqueueResult([scope, owner](UIContext&) {
            return rtapi::setSimGraphScope(scope, owner);
        });
    }
    if (method == "sim_cache.status") {
        return enqueueQuery([](UIContext&) {
            rtapi::SimCacheStatus s;
            const rtapi::Result r = rtapi::simCacheStatus(s);
            if (!r.ok) return json{{"__error", r.error}};
            // ★ `valid`, `baking` and `ram_frames` are reported separately: all
            // three can read "nothing usable" and they mean different things.
            return json{{"valid", s.valid}, {"baking", s.baking},
                        {"cache_dir", s.cache_dir},
                        {"ram_frames", s.ram_frames},
                        {"has_range", s.has_range},
                        {"first_frame", s.first_frame},
                        {"last_frame", s.last_frame},
                        {"config_signature", s.config_signature},
                        {"predates_edit_frame", s.predates_edit_frame},
                        {"predates_edit_reason", s.predates_edit_reason},
                        {"ram_bytes", s.ram_bytes},
                        {"budget_bytes", s.budget_bytes},
                        {"budget_reached", s.budget_reached}};
        });
    }
    if (method == "sim_cache.bake") {
        std::string dir = requireString(params, "cache_dir");
        int start = optionalInt(params, "start_frame", 0);
        int end = requireInt(params, "end_frame");
        float fps = optionalFloat(params, "fps", 24.0f);
        return enqueueResult([dir, start, end, fps](UIContext&) {
            return rtapi::simBake(dir, start, end, fps);
        });
    }
    if (method == "sim_cache.clear") {
        const bool ramOnly = params.contains("ram_only") && requireBool(params, "ram_only");
        return enqueueResult([ramOnly](UIContext&) { return rtapi::simClearCache(ramOnly); });
    }
    if (method == "viewport.status") {
        return enqueueQuery([](UIContext&) {
            const rtapi::ViewportStatusInfo s = rtapi::viewportStatus();
            // ★ `available` and `rendering_active` are reported so a caller can
            // tell "the viewport is idle" from "the scene is cheap". Reading
            // zero counters without checking these is what cost a diagnosis
            // round on 2026-08-16.
            return json{
                {"available", s.available},
                {"backend", s.backend},
                {"width", s.width},
                {"height", s.height},
                {"samples", s.samples},
                {"accumulation_complete", s.accumulation_complete},
                {"ms_per_sample", s.ms_per_sample},
                {"rendering_active", s.rendering_active},
                {"capture_enabled", s.capture_enabled},
                {"frame_available", s.frame_available},
                {"shading", s.shading},
                {"mesh_updates", json{
                    {"available", s.mesh_updates.available},
                    {"raster_refits", s.mesh_updates.raster_refits},
                    {"raster_rebuilds", s.mesh_updates.raster_rebuilds},
                    {"raster_refit_nodes", s.mesh_updates.raster_refit_nodes},
                    {"raster_refit_total_ms", s.mesh_updates.raster_refit_total_ms},
                    {"raster_transform_batches", s.mesh_updates.raster_transform_batches},
                    {"direct_rt_geometry_rebuilds", s.mesh_updates.direct_rt_geometry_rebuilds},
                    {"direct_rt_blas_refit_nodes", s.mesh_updates.direct_rt_blas_refit_nodes},
                    {"direct_rt_transform_batches", s.mesh_updates.direct_rt_transform_batches},
                    {"rigid_writeback_bake_calls", s.mesh_updates.rigid_writeback_bake_calls},
                    {"rigid_writeback_transform_calls", s.mesh_updates.rigid_writeback_transform_calls},
                    {"rigid_writeback_skipped_sleeping", s.mesh_updates.rigid_writeback_skipped_sleeping}}}};
        });
    }
    if (method == "viewport.shading") {
        return enqueueQuery([](UIContext&) {
            const rtapi::ViewportShadingInfo s = rtapi::viewportShading();
            return json{
                {"mode", s.mode},
                {"matcap_preset", s.matcap_preset},
                {"interactive_available", s.interactive_available}};
        });
    }
    if (method == "viewport.set_shading") {
        std::string mode = requireString(params, "mode");
        int matcap_preset = optionalInt(params, "matcap_preset", -1);
        return enqueueResult([mode, matcap_preset](UIContext&) {
            return rtapi::setViewportShading(mode, matcap_preset);
        });
    }
    if (method == "viewport.scene_load_guard") {
        return enqueueQuery([](UIContext&) {
            return json{{"enabled", rtapi::sceneLoadGuard()}};
        });
    }
    if (method == "viewport.set_rt_shadow") {
        const bool enabled = requireBool(params, "enabled");
        return enqueueResult([enabled](UIContext&) {
            return rtapi::setRtShadow(enabled);
        });
    }
    if (method == "viewport.rt_shadow") {
        return enqueueQuery([](UIContext&) {
            const rtapi::RtShadowInfo s = rtapi::rtShadow();
            return json{
                {"supported", s.supported},
                {"enabled", s.enabled},
                {"ready", s.ready},
                {"rays", s.rays},
                {"cascades_replaced", s.cascades_replaced},
                {"reason", s.reason}};
        });
    }
    if (method == "viewport.frame_timings") {
        return enqueueQuery([](UIContext&) {
            const rtapi::RasterTimingInfo t = rtapi::rasterTimings();
            json stages = json::array();
            for (const auto& s : t.stages) {
                stages.push_back({{"name", s.name},
                                  {"cpu_mean_ms", s.cpu_mean_ms},
                                  {"cpu_p95_ms", s.cpu_p95_ms},
                                  {"gpu_mean_ms", s.gpu_mean_ms},
                                  {"gpu_p95_ms", s.gpu_p95_ms},
                                  {"frames_ran", s.frames_ran}});
            }
            json mainSamples = json::array();
            for (const auto& sample : t.raster_main_gpu_samples) {
                mainSamples.push_back({{"frame_serial", sample.frame_serial}, {"ms", sample.ms}});
            }
            json shadowLights = json::array();
            const RayFusion::ShadowDirtyReasonStats invalidationStats = RayFusion::shadowDirtyReasons();
            for (const auto& l : t.shadow_lights) {
                // Cumulative per-light casters whose change redrew its faces
                // (read twice and subtract); [] when none ever did.
                json invalidatedBy = json::array();
                for (const auto& entry : invalidationStats.invalidatedBy) {
                    if (entry.lightIndex != static_cast<std::uint32_t>(l.light_index)) continue;
                    for (const auto& [key, count] : entry.casters)
                        invalidatedBy.push_back({{"mesh_key", key}, {"frames", count}});
                }
                shadowLights.push_back({{"invalidated_by", invalidatedBy},
                                        {"light_index", l.light_index},
                                        {"type", l.type},
                                        {"faces", l.faces},
                                        {"dirty_faces", l.dirty_faces},
                                        {"cached_faces", l.cached_faces},
                                        {"draw_calls", l.draw_calls},
                                        {"triangles", l.triangles},
                                        {"far_z", l.far_z},
                                        {"culled_by_camera", l.culled_by_camera},
                                        {"influence_range", l.influence_range},
                                        {"influence_box", l.influence_box},
                                        {"relevant", l.relevant},
                                        {"skipped_irrelevant", l.skipped_irrelevant},
                                        // Scatter instances in the light's per-instance
                                        // face subsets (last evaluation, not cumulative).
                                        {"scatter_instances", RayFusion::shadowLightScatterInstances(
                                            invalidationStats, static_cast<std::uint32_t>(l.light_index))}});
            }
            json response{
                {"available", t.available},
                {"gpu_supported", t.gpu_supported},
                {"gpu_unsupported_reason", t.gpu_unsupported_reason},
                {"present_path", t.present_path},
                {"frames", t.frames},
                {"frames_with_gpu", t.frames_with_gpu},
                {"frame_cpu_mean_ms", t.frame_cpu_mean_ms},
                {"frame_cpu_p95_ms", t.frame_cpu_p95_ms},
                {"frame_gpu_mean_ms", t.frame_gpu_mean_ms},
                {"frame_gpu_p95_ms", t.frame_gpu_p95_ms},
                {"window_wall_ms", t.window_wall_ms},
                {"stages", stages},
                {"shadow_lights", shadowLights},
                {"shadow_irrelevant_lights", t.shadow_irrelevant_lights},
                {"shadow_dirty_reasons", shadowDirtyReasonsJson()},
                {"applied", json{
                    {"screen_gi", screenGiDictionary<json>(t.screen_gi)},
                    {"reflection", reflectionDictionary<json>(t.reflection)},
                    {"shading", t.shading},
                    {"quality_preset", t.quality_preset},
                    {"lighting_preset", t.lighting_preset},
                    {"width", t.width},
                    {"height", t.height},
                    {"depth_prepass", t.depth_prepass},
                    {"gpu_culling", t.gpu_culling},
                    {"global_instance_buffer", t.global_instance_buffer},
                    {"rt_shadow_requested", t.rt_shadow_requested},
                    {"rt_shadow_ready", t.rt_shadow_ready},
                    {"rt_cascades_replaced", t.rt_cascades_replaced},
                    {"directional_cascades", t.directional_cascades},
                    {"shadowed_lights", t.shadowed_lights},
                    {"scene_lights", t.scene_lights},
                    {"volume_count", t.volume_count},
                    {"visible_triangles", t.visible_triangles},
                    {"total_instances", t.total_instances},
                    {"draw_calls", t.draw_calls},
                    {"tiled_gpu", t.tiled_gpu},
                    {"feature_spec", json{
                        {"active", t.material_spec_active},
                        {"terrain", t.material_spec_terrain},
                        {"graph", t.material_spec_graph},
                        {"weather", t.material_spec_weather},
                        {"glass", t.material_spec_glass},
                        {"rebuilds", t.material_spec_rebuilds}}}}},
                {"warnings", t.warnings}};
            if (t.gpu_supported) {
                response["raster_main_gpu_samples"] = std::move(mainSamples);
            }
            return response;
        });
    }
    if (method == "viewport.reset_frame_timings") {
        return enqueueResult([](UIContext&) {
            return rtapi::resetRasterTimings();
        });
    }
    if (method == "viewport.set_raster_depth_prepass") {
        const bool enabled = requireBool(params, "enabled");
        return enqueueResult([enabled](UIContext&) {
            return rtapi::setRasterDepthPrepass(enabled);
        });
    }
    if (method == "viewport.set_shading_profile") {
        std::vector<std::string> off;
        const auto it = params.find("off");
        if (it != params.end()) {
            if (!it->is_array())
                throw std::invalid_argument("'off' must be an array of block names");
            for (const auto& entry : *it) {
                if (!entry.is_string())
                    throw std::invalid_argument("'off' entries must be strings");
                off.push_back(entry.get<std::string>());
            }
        }
        return enqueueResult([off](UIContext&) {
            return rtapi::setShadingProfile(off);
        });
    }
    if (method == "viewport.shading_profile") {
        return enqueueQuery([](UIContext&) {
            const rtapi::ShadingProfileState state = rtapi::shadingProfile();
            json out;
            out["off"] = state.off;
            out["available"] = state.available;
            out["applied"] = state.applied;
            return out;
        });
    }
    if (method == "viewport.set_raster_path") {
        const std::string mode = requireString(params, "mode");
        const int skipHidden = params.contains("skip_hidden")
            ? (requireBool(params, "skip_hidden") ? 1 : 0) : -1;
        return enqueueResult([mode, skipHidden](UIContext&) {
            return rtapi::setRasterPath(mode, skipHidden);
        });
    }
    if (method == "viewport.raster_path") {
        return enqueueQuery([](UIContext&) {
            return rasterPathDictionary<json>();
        });
    }
    if (method == "viewport.raster_depth_prepass") {
        return enqueueQuery([](UIContext&) {
            return rasterDepthPrepassDictionary<json>();
        });
    }
    if (method == "viewport.set_hiz_occlusion") {
        const bool enabled = requireBool(params, "enabled");
        return enqueueResult([enabled](UIContext&) {
            return rtapi::setRasterHiZOcclusion(enabled);
        });
    }
    if (method == "viewport.shadow_cascades") {
        return enqueueQuery([](UIContext&) {
            const auto c = rtapi::sunShadowCascades();
            return json{{"distance_m", c.distance_m},
                        {"small_caster_texels", c.small_caster_texels},
                        {"far_update_interval", c.far_update_interval},
                        {"recenter_fraction", c.recenter_fraction}};
        });
    }
    if (method == "viewport.set_shadow_cascades") {
        rtapi::SunShadowCascadesPatch patch;
        if (params.contains("distance_m")) patch.distance_m = requireFloat(params, "distance_m");
        if (params.contains("small_caster_texels"))
            patch.small_caster_texels = requireFloat(params, "small_caster_texels");
        if (params.contains("far_update_interval"))
            patch.far_update_interval = requireInt(params, "far_update_interval");
        if (params.contains("recenter_fraction"))
            patch.recenter_fraction = requireFloat(params, "recenter_fraction");
        return enqueueQuery([patch](UIContext&) {
            rtapi::SunShadowCascadesInfo c;
            rtapi::Result r = rtapi::setSunShadowCascades(patch, c);
            if (!r.ok) return json{{"__error", r.error}};
            return json{{"distance_m", c.distance_m},
                        {"small_caster_texels", c.small_caster_texels},
                        {"far_update_interval", c.far_update_interval},
                        {"recenter_fraction", c.recenter_fraction}};
        });
    }
    if (method == "viewport.reload_shaders") {
        std::vector<std::string> names;
        if (params.contains("names")) {
            const json& list = params["names"];
            if (!list.is_array())
                throw std::invalid_argument("names must be an array of shader names");
            for (const auto& n : list) {
                if (!n.is_string())
                    throw std::invalid_argument("names must be an array of shader names");
                names.push_back(n.get<std::string>());
            }
        }
        return enqueueQuery([names](UIContext&) {
            rtapi::ShaderReloadInfo info;
            rtapi::Result r = rtapi::reloadShaders(names, info);
            json out{{"reloaded", info.reloaded}, {"skipped", info.skipped},
                     {"reloadable", info.reloadable}, {"directory", info.directory},
                     {"devices", info.devices}};
            if (!r.ok) out["__error"] = r.error;
            return out;
        });
    }
    if (method == "viewport.hiz_occlusion") {
        return enqueueQuery([](UIContext&) {
            const auto t = rtapi::viewportFrameTelemetry();
            return json{{"enabled", rtapi::rasterHiZOcclusion()},
                        {"active", t.hiz_occlusion},
                        {"occluded_instances", t.occluded_instances}};
        });
    }
    {
        json streaming_result;
        if (dispatchStreamingIpc(
                method, params,
                [](RtIpcStreamingQuery query) { return enqueueQuery(std::move(query)); },
                [](RtIpcStreamingResultFn fn) { return enqueueResult(std::move(fn)); },
                streaming_result)) {
            return streaming_result;
        }
    }
    {
        json vegetation_result;
        if (dispatchVegetationIpc(method, params,
                [](RtIpcVegetationQuery query) { return enqueueQuery(std::move(query)); }, vegetation_result))
            return vegetation_result;
    }
    {
        json model_result;
        if (dispatchModelGenIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, model_result))
            return model_result;
    }
    {
        json boolean_result;
        if (dispatchMeshBooleanIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, boolean_result))
            return boolean_result;
    }
    {
        json wear_result;
        if (dispatchWearIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, wear_result))
            return wear_result;
    }
    {
        json property_keys_result;
        if (dispatchPropertyKeysIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, property_keys_result))
            return property_keys_result;
    }
    {
        json world_result;
        if (dispatchWorldEntitiesIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, world_result))
            return world_result;
    }
    {
        json time_result;
        if (dispatchWorldTimeIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, time_result))
            return time_result;
    }
    {
        json night_result;
        if (dispatchWorldNightIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, night_result))
            return night_result;
    }
#ifndef RT_PLAYER
    {
        json cards_result;
        if (dispatchHairCardsIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, cards_result))
            return cards_result;
    }
#endif
    {
        json volume_result;
        if (dispatchVolumetricLightIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, volume_result))
            return volume_result;
    }
    {
        json fauna_result;
        if (dispatchInventoryIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, fauna_result))
            return fauna_result;
        if (dispatchFaunaIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, fauna_result))
            return fauna_result;
#ifndef RT_PLAYER
        if (dispatchAssetLibraryIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, fauna_result))
            return fauna_result;
#endif
    }
    {
        json animals_result;
        if (dispatchAnimalsIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, animals_result))
            return animals_result;
    }
    {
        json ecosystem_result;
        if (dispatchEcosystemIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); }, ecosystem_result))
            return ecosystem_result;
    }
    {
        json water_result;
        if (dispatchWaterIpc(method, params,
                [](std::function<json(UIContext&)> query) { return enqueueQuery(std::move(query)); },
                water_result)) {
            return water_result;
        }
    }
    if (method == "viewport.light_relevance") {
        return enqueueQuery([](UIContext&) {
            const rtapi::LightRelevanceInfo r = rtapi::lightRelevance();
            json lights = json::array();
            for (const auto& l : r.lights) {
                lights.push_back({{"gpu_index", l.gpu_index},
                                  {"scene_index", l.scene_index},
                                  {"name", l.name},
                                  {"type", l.type},
                                  {"relevant", l.relevant},
                                  {"seen_last", l.seen_last}});
            }
            return json{{"known", r.known},
                        {"last_mask", r.last_mask},
                        {"relevant_mask", r.relevant_mask},
                        {"light_count", r.light_count},
                        {"readbacks", r.readbacks},
                        {"hold_readbacks", r.hold_readbacks},
                        {"lights", lights},
                        {"clusters", lightClusterJson()}};
        });
    }
    if (method == "viewport.set_raster_gpu_instancing") {
        const bool enabled = requireBool(params, "enabled");
        return enqueueResult([enabled](UIContext&) {
            return rtapi::setRasterGpuInstancing(enabled);
        });
    }
    if (method == "viewport.set_scene_load_guard") {
        const bool enabled = requireBool(params, "enabled");
        return enqueueResult([enabled](UIContext&) {
            return rtapi::setSceneLoadGuard(enabled);
        });
    }
    if (method == "viewport.quality") {
        return enqueueQuery([](UIContext&) {
            const rtapi::ViewportQualityInfo q = rtapi::viewportQuality();
            return json{
                {"preset", q.preset},
                {"scatter_lod_split", q.scatter_lod_split},
                {"raster_viewport_available", q.raster_viewport_available},
                {"shadow_atlas_resolution", q.shadow_atlas_resolution},
                {"shadow_tile_resolution", q.shadow_tile_resolution},
                {"volume_shadow_tile_resolution", q.volume_shadow_tile_resolution},
                {"volume_shadow_depth_layers", q.volume_shadow_depth_layers},
                {"volume_shadow_steps", q.volume_shadow_steps},
                {"shadow_tile_capacity", q.shadow_tile_capacity},
                {"shadow_light_budget", q.shadow_light_budget},
                {"shadow_pcf_samples", q.shadow_pcf_samples},
                {"directional_shadow_cascades", q.directional_shadow_cascades},
                {"scene_pbr_shader", q.scene_pbr_shader},
                {"opaque_core_parity", q.opaque_core_parity},
                {"material_graph_surface", q.material_graph_surface},
                {"clearcoat", q.clearcoat},
                {"subsurface", q.subsurface},
                {"translucency", q.translucency},
                {"surface_anisotropy", q.surface_anisotropy},
                {"transparency", q.transparency},
                {"transmission", q.transmission},
                {"resin_interior", q.resin_interior},
                {"sdf_surface", q.sdf_surface},
                {"volumes", q.volumes}};
        });
    }
    if (method == "viewport.set_quality") {
        std::string preset = requireString(params, "preset");
        return enqueueResult([preset](UIContext&) {
            return rtapi::setViewportQuality(preset);
        });
    }
    if (method == "viewport.set_depth_of_field") {
        const bool enabled = params.value("enabled", true);
        const float maxCoC = params.value("max_coc_pixels", 24.0f);
        const int maxTaps = params.value("max_taps", 32);
        return enqueueResult([enabled, maxCoC, maxTaps](UIContext&) {
            return rtapi::setViewportDepthOfField(enabled, maxCoC, maxTaps);
        });
    }
    if (method == "viewport.set_taa") {
        const bool enabled = params.value("enabled", true);
        const int samples = params.value("samples", 16);
        return enqueueResult([enabled, samples](UIContext&) {
            return rtapi::setViewportTaa(enabled, samples);
        });
    }
    if (method == "viewport.taa") {
        return enqueueQuery([](UIContext&) {
            const rtapi::ViewportTaaInfo t = rtapi::viewportTaa();
            return json{
                {"enabled", t.enabled},
                {"target_samples", t.target_samples},
                {"accumulated_samples", t.accumulated_samples},
                {"converged", t.converged},
                {"supported", t.supported},
                {"last_ms", t.last_ms},
                {"inactive_reason", t.inactive_reason}};
        });
    }
    if (method == "viewport.set_af") {
        const bool enabled = requireBool(params, "enabled");
        const int area = requireInt(params, "area_mode");
        const int focus = requireInt(params, "focus_mode");
        const int point = requireInt(params, "selected_point");
        return enqueueResult([enabled, area, focus, point](UIContext&) {
            return rtapi::setViewportAf(enabled, area, focus, point);
        });
    }
    if (method == "viewport.set_gizmo_occlusion") {
        const bool enabled = requireBool(params, "enabled");
        const float alpha = params.contains("hidden_alpha")
            ? params["hidden_alpha"].get<float>() : 0.25f;
        return enqueueResult([enabled, alpha](UIContext&) {
            return rtapi::setViewportGizmoOcclusion(enabled, alpha);
        });
    }
    if (method == "viewport.get_gizmo_occlusion") {
        return enqueueQuery([](UIContext&) {
            const rtapi::ViewportGizmoOcclusionInfo g = rtapi::viewportGizmoOcclusion();
            return json{
                {"enabled", g.enabled},
                {"hidden_alpha", g.hidden_alpha},
                {"active", g.active},
                {"inactive_reason", g.inactive_reason},
                {"rays", g.rays},
                {"segments", g.segments},
                {"hidden_pieces", g.hidden_pieces},
                {"cache_entries", g.cache_entries},
                {"budget_exhausted", g.budget_exhausted}};
        });
    }
    if (method == "viewport.get_af") {
        return enqueueQuery([](UIContext&) {
            const rtapi::ViewportAfInfo a = rtapi::viewportAf();
            return json{
                {"enabled", a.enabled},
                {"area_mode", a.area_mode},
                {"focus_mode", a.focus_mode},
                {"selected_point", a.selected_point},
                {"point_count", a.point_count},
                {"active", a.active},
                {"inactive_reason", a.inactive_reason}};
        });
    }
    if (method == "viewport.get_depth_of_field") {
        return enqueueQuery([](UIContext&) {
            const rtapi::ViewportDepthOfFieldInfo d = rtapi::viewportDepthOfField();
            return json{
                {"enabled", d.enabled},
                {"max_coc_pixels", d.max_coc_pixels},
                {"max_taps", d.max_taps},
                {"camera_aperture", d.camera_aperture},
                {"camera_depth_of_field", d.camera_depth_of_field},
                {"camera_focus_distance", d.camera_focus_distance},
                {"active", d.active},
                {"inactive_reason", d.inactive_reason}};
        });
    }
    if (method == "viewport.preview_lighting") {
        return enqueueQuery([](UIContext&) {
            const rtapi::ViewportPreviewLightingInfo p = rtapi::viewportPreviewLighting();
            return json{
                {"preset", p.preset},
                {"uses_scene_lights", p.uses_scene_lights},
                {"scene_light_count", p.scene_light_count},
                {"scene_light_total", p.scene_light_total},
                {"shadows", p.shadows},
                {"shadowed_light_count", p.shadowed_light_count},
                {"world_ambient", p.world_ambient},
                {"world_background", p.world_background},
                {"world_sun_direct", p.world_sun_direct},
                {"world_sun_shadow", p.world_sun_shadow},
                {"world_ibl_supported", p.world_ibl_supported},
                {"world_ibl_ready", p.world_ibl_ready},
                {"world_ibl_fallback", p.world_ibl_fallback},
                {"world_ibl_source", p.world_ibl_source},
                {"world_sky_capture_supported", p.world_sky_capture_supported},
                {"world_background_source", p.world_background_source},
                {"material_preview_active", p.material_preview_active},
                // Uygulanan goruntuleme donusumu: post.get AYARI verir, bunlar
                // shader'a GIDEN degerlerdir. Ikisi ayrisirsa onizleme yalan
                // soyluyor demektir.
                {"display_tone_mapping", p.display_tone_mapping},
                {"display_exposure", p.display_exposure},
                {"display_gamma", p.display_gamma},
                {"display_saturation", p.display_saturation},
                {"display_color_temperature", p.display_color_temperature},
                {"display_vignette_enabled", p.display_vignette_enabled},
                {"display_vignette_strength", p.display_vignette_strength}};
        });
    }
    if (method == "viewport.set_preview_lighting") {
        std::string preset = requireString(params, "preset");
        return enqueueResult([preset](UIContext&) {
            return rtapi::setViewportPreviewLighting(preset);
        });
    }
    if (method == "viewport.frame_telemetry") {
        return enqueueQuery([](UIContext&) {
            const rtapi::ViewportFrameTelemetryInfo t = rtapi::viewportFrameTelemetry();
            // ★ `available` false ise butun sayilar YOKLUK. Onu okumadan
            // stale_presents=0 gormek "koprü saglikli" DEGIL, "raster viewport
            // hic kosmadi" demektir.
            // ★★ Ekran yolu olcumu raster telemetrisinden BAGIMSIZ yayinlanir:
            // Rendered modunda raster viewport yoktur ama ana dongu pikselleri
            // yine CPU'da tasir. Onu `available` erken donusunun arkasina
            // koymak, olcumu tam gerekli oldugu modda gizlerdi.
            json display = json::object();
            if (t.display_available) {
                display = json{
                    {"display_available", true},
                    {"display_post_ms", t.display_post_ms},
                    {"display_texture_upload_ms", t.display_texture_upload_ms},
                    {"display_loop_period_ms", t.display_loop_period_ms},
                    {"display_post_was_noop_copy", t.display_post_was_noop_copy},
                    {"display_frames", t.display_frames}};
            } else {
                display = json{{"display_available", false}};
            }
            // ★★★★ Teshis alanlari `available` erken donusunun ONUNDE uretilir.
            // Surucu kaybi ring'i olduren seyin ta kendisidir: onlari
            // `available` kapisinin arkasina koymak, tam da okunmalari gereken
            // anda gizlerdi -- ve bir ajan "olcum yok"u "sorun yok" diye okurdu.
            const json diag{
                {"stale_descset_rebuilds", t.stale_descset_rebuilds},
                {"device_lost", t.device_lost},
                {"raster_sphere_groups", t.raster_sphere_groups},
                {"sphere_impostor_ready", t.sphere_impostor_ready},
                {"sphere_impostors_uploaded", t.sphere_impostors_uploaded},
                {"sphere_impostors_drawn", t.sphere_impostors_drawn}};
            if (!t.available) {
                json miss{
                    {"available", false},
                    {"reason", "No raster viewport frame has been presented yet "
                               "(Rendered mode, no Vulkan viewport backend, or "
                               "no frame drawn since startup)."}};
                miss.update(display);
                miss.update(diag);
                return miss;
            }
            json out{
                {"available", true},
                {"async_present", t.async_present},
                {"synchronous_present", t.synchronous_present},
                {"slot_count", t.slot_count},
                {"width", t.width},
                {"height", t.height},
                {"frame_ms", t.frame_ms},
                {"cpu_record_ms", t.cpu_record_ms},
                {"slot_wait_ms", t.slot_wait_ms},
                {"submit_ms", t.submit_ms},
                {"image_readback_ms", t.image_readback_ms},
                {"host_read_ms", t.host_read_ms},
                {"present_ms", t.present_ms},
                {"frames_submitted", t.frames_submitted},
                {"frames_consumed", t.frames_consumed},
                {"stale_presents", t.stale_presents},
                {"slot_waits", t.slot_waits},
                {"blocking_seeds", t.blocking_seeds},
                {"resource_drains", t.resource_drains},
                {"resource_drain_wait_ms", t.resource_drain_wait_ms},
                {"last_frame_drain_wait_ms", t.last_frame_drain_wait_ms},
                {"last_drain_reason", t.last_drain_reason},
                {"last_frame_instance_uploads", t.last_frame_instance_uploads},
                {"last_frame_instance_upload_bytes", t.last_frame_instance_upload_bytes},
                {"shadow_views_total", t.shadow_views_total},
                {"shadow_views_dirty", t.shadow_views_dirty},
                {"shadow_views_cached", t.shadow_views_cached},
                {"shadow_draw_calls", t.shadow_draw_calls},
                {"shadow_triangles", t.shadow_triangles},
                {"shadow_culled_lights", t.shadow_culled_lights},
                {"shadow_irrelevant_lights", t.shadow_irrelevant_lights},
                {"present_latency_frames", t.present_latency_frames},
                {"stale_descset_rebuilds", t.stale_descset_rebuilds},
                {"device_lost", t.device_lost},
                {"global_instance_buffer", t.global_instance_buffer},
                {"gpu_culling", t.gpu_culling},
                {"depth_prepass", t.depth_prepass},
                {"total_instances", t.total_instances},
                {"cull_mesh_count", t.cull_mesh_count},
                {"draw_calls", t.draw_calls},
                {"visible_triangles", t.visible_triangles},
                {"full_triangles", t.full_triangles},
                {"proxy_triangles", t.proxy_triangles},
                {"full_instances", t.full_instances},
                {"proxy_instances", t.proxy_instances},
                {"lod_triangles", t.lod_triangles},
                {"lod_instances", t.lod_instances},
                {"lod_culled_instances", t.lod_culled_instances},
                {"hiz_occlusion", t.hiz_occlusion},
                {"occluded_instances", t.occluded_instances},
                {"scatter_triangle_target", t.scatter_triangle_target}};
            out.update(display);
            out.update(diag);
            return out;
        });
    }
    if (method == "viewport.get_screenshot") {
        return enqueueQuery([](UIContext&) {
            std::string base64_img = rtapi::getViewportScreenshotAsBase64();
            if (base64_img.empty()) {
                return json{{"error", "Frame capture is not enabled or no frame available. Run viewport.capture(enabled=True) first."}};
            }
            return json{{"image_base64", base64_img}};
        });
    }
    if (method == "viewport.capture") {
        bool enabled = requireBool(params, "enabled");
        return enqueueResult([enabled](UIContext&) {
            return rtapi::setViewportCapture(enabled);
        });
    }
    if (method == "viewport.render_frames") {
        int count = requireInt(params, "count");
        return enqueueQuery([count](UIContext&) {
            rtapi::ViewportRenderResult res = rtapi::renderViewportFrames(count);
            if (!res.success) {
                return json{{"error", res.error}};
            }
            return json{
                {"samples_rendered", res.samples_rendered},
                {"converged", res.converged},
                {"ms_per_frame", res.ms_per_frame}
            };
        });
    }

    if (method == "render.probe") {
        rtapi::ViewportProbeRegion region;
        region.x      = optionalInt(params, "x", 0);
        region.y      = optionalInt(params, "y", 0);
        region.width  = optionalInt(params, "width", 0);
        region.height = optionalInt(params, "height", 0);
        float threshold = optionalFloat(params, "threshold", 0.001f);
        return enqueueQuery([region, threshold](UIContext&) {
            const rtapi::ViewportProbeInfo p =
                rtapi::probeViewportFrame(region, threshold);
            json hist = json::array();
            for (uint32_t bucket : p.histogram) hist.push_back(bucket);
            return json{
                {"available", p.available},
                {"width", p.width},
                {"height", p.height},
                {"pixels", p.pixels},
                {"mean_luminance", p.mean_luminance},
                {"min_luminance", p.min_luminance},
                {"max_luminance", p.max_luminance},
                {"black_fraction", p.black_fraction},
                {"nan_fraction", p.nan_fraction},
                {"histogram", hist}};
        });
    }
    if (method == "render.start_sequence") {
        std::string dir = requireString(params, "output_dir");
        int spp = requireInt(params, "spp");
        int sf = requireInt(params, "start_frame");
        int ef = requireInt(params, "end_frame");
        return enqueueResult([dir, spp, sf, ef](UIContext&) {
            return rtapi::renderSequence(dir, spp, sf, ef);
        });
    }
    if (method == "render.sequence_status") {
        return enqueueQuery([](UIContext&) {
            rtapi::SequenceJobInfo info = rtapi::sequenceStatus();
            return json{{"active", info.active}, {"current_frame", info.current_frame},
                        {"start_frame", info.start_frame}, {"end_frame", info.end_frame},
                        {"frame_progress", info.frame_progress},
                        {"total_progress", info.total_progress},
                        {"output_dir", info.output_dir}, {"error", info.error}};
        });
    }
    if (method == "render.cancel_sequence") {
        return enqueueResult([](UIContext&) { return rtapi::cancelSequence(); });
    }

    // ── Project ─────────────────────────────────────────────────────────
    if (method == "project.path") {
        return enqueueQuery([](UIContext&) {
            return json(rtapi::currentProjectPath());
        });
    }
    if (method == "project.save") {
        std::string path;
        if (params.contains("path") && params["path"].is_string())
            path = params["path"].get<std::string>();
        return enqueueResult([path](UIContext&) {
            return rtapi::saveProject(path);
        });
    }
#ifndef RT_PLAYER
    if (method == "project.save_player") {
        const std::string path = requireString(params, "path");
        const bool overwrite = optionalBool(params, "overwrite", false);
        return enqueueResult([path, overwrite](UIContext&) {
            return rtapi::savePlayerProject(path, overwrite);
        });
    }
    if (method == "project.texture_bake") {
        return enqueueResult([](UIContext&) { return rtapi::textureBakeStart(); });
    }
    if (method == "project.texture_bake_status") {
        return enqueueQuery([](UIContext&) {
            rtapi::TextureBakeStatus status;
            const rtapi::Result result = rtapi::textureBakeStatus(status);
            auto output = status.asDictionary<json>();
            if (!result.ok) {
                output["__error"] = result.error;
            }
            return output;
        });
    }
#endif
    if (method == "viewport.retry_device_recovery") {
        return enqueueResult([](UIContext&) {
            return rtapi::viewportRetryDeviceRecovery();
        });
    }
    if (method == "viewport.device_recovery_status") {
        return enqueueQuery([](UIContext&) {
            rtapi::ViewportRecoveryStatus st;
            rtapi::Result r = rtapi::viewportRecoveryStatus(st);
            json j{{"viewport_alive", st.viewport_alive},
                   {"rebuild_pending", st.rebuild_pending},
                   {"device_lost_count", st.device_lost_count},
                   {"rebuild_attempts", st.rebuild_attempts},
                   {"gate_remaining_ms", st.gate_remaining_ms},
                   {"consecutive_losses", st.consecutive_losses},
                   {"given_up", st.given_up},
                   {"max_streak", st.max_streak}};
            if (!r.ok) j["__error"] = r.error;
            return j;
        });
    }
    if (method == "render.optix_accum_status") {
        return enqueueQuery([](UIContext&) {
            rtapi::OptixAccumStatus st;
            rtapi::Result r = rtapi::optixAccumStatus(st);
            json j{{"available", st.available},
                   {"accumulated_samples", st.accumulated_samples},
                   {"wipe_count", st.wipe_count},
                   {"wipe_resolution", st.wipe_resolution},
                   {"wipe_camera", st.wipe_camera},
                   {"buffer_w_read", st.buffer_w_read},
                   {"buffer_w_mean", st.buffer_w_mean},
                   {"buffer_w_max", st.buffer_w_max},
                   {"buffer_w_center", st.buffer_w_center},
                   {"adaptive_sampling", st.adaptive_sampling},
                   {"min_samples", st.min_samples},
                   {"variance_threshold", st.variance_threshold},
                   {"samples_per_pixel", st.samples_per_pixel},
                   {"prev_zero_pixels", st.prev_zero_pixels},
                   {"read_w", st.read_w},
                   {"read_h", st.read_h},
                   {"image_w", st.image_w},
                   {"image_h", st.image_h},
                   {"reset_buffers_calls", st.reset_buffers_calls},
                   {"set_render_params_calls", st.set_render_params_calls},
                   {"set_render_params_reason", st.set_render_params_reason},
                   {"first_cuda_error", st.first_cuda_error},
                   {"first_cuda_error_site", st.first_cuda_error_site},
                   {"last_wipe_from", json::array({st.last_wipe_from[0], st.last_wipe_from[1]})},
                   {"last_wipe_to", json::array({st.last_wipe_to[0], st.last_wipe_to[1]})}};
            if (!r.ok) j["__error"] = r.error;
            return j;
        });
    }
    if (method == "project.autosave_now") {
        std::string reason;
        if (params.contains("reason") && params["reason"].is_string())
            reason = params["reason"].get<std::string>();
        return enqueueQuery([reason](UIContext&) {
            rtapi::AutosaveStatus st;
            rtapi::Result r = rtapi::autosaveNow(reason, st);
            return autosaveStatusJson(st, r);
        });
    }
    if (method == "project.autosave_status") {
        return enqueueQuery([](UIContext&) {
            rtapi::AutosaveStatus st;
            rtapi::Result r = rtapi::autosaveStatus(st);
            return autosaveStatusJson(st, r);
        });
    }
    if (method == "project.autosave_set") {
        std::optional<bool> enabled;
        std::optional<int> interval_sec;
        if (params.contains("enabled")) {
            if (!params["enabled"].is_boolean()) throw std::runtime_error("enabled must be a boolean");
            enabled = params["enabled"].get<bool>();
        }
        if (params.contains("interval_sec")) {
            if (!params["interval_sec"].is_number_integer())
                throw std::runtime_error("interval_sec must be an integer");
            interval_sec = params["interval_sec"].get<int>();
        }
        if (!enabled && !interval_sec)
            throw std::runtime_error("project.autosave_set needs enabled and/or interval_sec");
        return enqueueQuery([enabled, interval_sec](UIContext&) {
            rtapi::AutosaveStatus st;
            rtapi::Result r = rtapi::setAutosaveSettings(enabled, interval_sec, st);
            return autosaveStatusJson(st, r);
        });
    }
    if (method == "project.new") {
        return enqueueResult([](UIContext&) { return rtapi::newProject(); });
    }
    if (method == "project.open") {
        std::string path = requireString(params, "path");
        return enqueueResult([path](UIContext&) {
            return rtapi::openProject(path);
        });
    }

    // ── Timeline ────────────────────────────────────────────────────────
    if (method == "timeline.get_frame") {
        return enqueueQuery([](UIContext&) {
            return json(rtapi::currentFrame());
        });
    }
    if (method == "timeline.set_range") {
        int start_frame = requireInt(params, "start_frame");
        int end_frame = requireInt(params, "end_frame");
        return enqueueResult([start_frame, end_frame](UIContext&) {
            return rtapi::setTimelineRange(start_frame, end_frame);
        });
    }
    if (method == "timeline.set_frame") {
        int frame = requireInt(params, "frame");
        return enqueueResult([frame](UIContext&) {
            return rtapi::setFrame(frame);
        });
    }

    // ── Keyframes ───────────────────────────────────────────────────────
    if (method == "anim.insert_key") {
        std::string obj = requireString(params, "object_name");
        std::string ch = requireString(params, "channel");
        int frame = requireInt(params, "frame");
        Vec3 val = requireVec3(params, "value");
        return enqueueResult([obj, ch, frame, val](UIContext&) {
            return rtapi::insertKeyframe(obj, ch, frame, val);
        });
    }
    if (method == "anim.remove_key") {
        std::string obj = requireString(params, "object_name");
        int frame = requireInt(params, "frame");
        return enqueueResult([obj, frame](UIContext&) {
            return rtapi::removeKeyframe(obj, frame);
        });
    }
    if (method == "anim.list_keys") {
        std::string obj = requireString(params, "object_name");
        return enqueueQuery([obj](UIContext&) {
            return json(rtapi::listKeyframes(obj));
        });
    }

    // ── Skeletal playback (Faz 5.6c) ────────────────────────────────────
    if (method == "anim.characters") {
        return enqueueQuery([](UIContext&) {
            json result = json::array();
            for (const rtapi::AnimCharacterInfo& info : rtapi::listAnimCharacters())
                result.push_back(animCharacterToJson(info));
            return result;
        });
    }
    if (method == "anim.character") {
        std::string character = requireString(params, "character");
        return enqueueQuery([character](UIContext&) {
            rtapi::AnimCharacterInfo info;
            rtapi::Result r = rtapi::getAnimCharacter(character, info);
            if (!r.ok) return json{{"__error", r.error}};
            return animCharacterToJson(info);
        });
    }
    if (method == "anim.clips") {
        std::string character = requireString(params, "character");
        return enqueueQuery([character](UIContext&) {
            std::vector<rtapi::AnimClipInfo> clips;
            rtapi::Result r = rtapi::listAnimClips(character, clips);
            if (!r.ok) return json{{"__error", r.error}};
            json result = json::array();
            for (const rtapi::AnimClipInfo& clip : clips) {
                result.push_back(json{{"name", clip.name},
                                      {"duration_seconds", clip.duration_seconds},
                                      {"ticks_per_second", clip.ticks_per_second},
                                      {"loop", clip.loop},
                                      {"start_frame", clip.start_frame},
                                      {"end_frame", clip.end_frame}});
            }
            return result;
        });
    }
    if (method == "anim.source_clips") {
        // The RAW loader output, not a character's controller state. This is the
        // acceptance instrument for swapping the importer: same file in, same
        // channel/key numbers out.
        return enqueueQuery([](UIContext&) -> json {
            std::vector<rtapi::AnimSourceClipInfo> clips;
            rtapi::Result r = rtapi::listAnimSourceClips(clips);
            if (!r.ok) return json{{"__error", r.error}};
            json result = json::array();
            for (const rtapi::AnimSourceClipInfo& c : clips) {
                result.push_back(json{{"name", c.name},
                                      {"model_name", c.model_name},
                                      {"duration_ticks", c.duration_ticks},
                                      {"ticks_per_second", c.ticks_per_second},
                                      {"duration_seconds", c.duration_seconds},
                                      {"start_frame", c.start_frame},
                                      {"end_frame", c.end_frame},
                                      {"position_channels", c.position_channels},
                                      {"rotation_channels", c.rotation_channels},
                                      {"scaling_channels", c.scaling_channels},
                                      {"position_keys", c.position_keys},
                                      {"rotation_keys", c.rotation_keys},
                                      {"scaling_keys", c.scaling_keys},
                                      {"first_key_time", c.first_key_time},
                                      {"last_key_time", c.last_key_time}});
            }
            return result;
        });
    }
    if (method == "anim.source_channels") {
        std::string clip = params.value("clip", "");
        return enqueueQuery([clip](UIContext&) -> json {
            std::vector<rtapi::AnimSourceChannelInfo> channels;
            rtapi::Result r = rtapi::listAnimSourceChannels(clip, channels);
            if (!r.ok) return json{{"__error", r.error}};
            json result = json::array();
            for (const rtapi::AnimSourceChannelInfo& c : channels) {
                result.push_back(json{{"node_name", c.node_name},
                                      {"position_keys", c.position_keys},
                                      {"rotation_keys", c.rotation_keys},
                                      {"scaling_keys", c.scaling_keys}});
            }
            return result;
        });
    }
    if (method == "anim.play") {
        std::string character = requireString(params, "character");
        std::string clip = requireString(params, "clip");
        float blend = params.value("blend", 0.3f);
        int layer = params.value("layer", 0);
        return enqueueResult([character, clip, blend, layer](UIContext&) {
            return rtapi::playAnimClip(character, clip, blend, layer);
        });
    }
    if (method == "anim.stop") {
        std::string character = requireString(params, "character");
        float blend_out = params.value("blend_out", 0.3f);
        int layer = params.value("layer", 0);
        return enqueueResult([character, blend_out, layer](UIContext&) {
            return rtapi::stopAnimation(character, blend_out, layer);
        });
    }
    if (method == "anim.set_paused") {
        std::string character = requireString(params, "character");
        bool paused = params.value("paused", true);
        return enqueueResult([character, paused](UIContext&) {
            return rtapi::setAnimPaused(character, paused);
        });
    }
    if (method == "anim.set_time") {
        std::string character = requireString(params, "character");
        float seconds = requireFloat(params, "seconds");
        int layer = params.value("layer", 0);
        return enqueueResult([character, seconds, layer](UIContext&) {
            return rtapi::setAnimTime(character, seconds, layer);
        });
    }
    if (method == "anim.set_speed") {
        std::string character = requireString(params, "character");
        float speed = requireFloat(params, "speed");
        int layer = params.value("layer", 0);
        return enqueueResult([character, speed, layer](UIContext&) {
            return rtapi::setAnimSpeed(character, speed, layer);
        });
    }
    if (method == "anim.set_loop") {
        std::string character = requireString(params, "character");
        bool loop = requireBool(params, "loop");
        int layer = params.value("layer", 0);
        return enqueueResult([character, loop, layer](UIContext&) {
            return rtapi::setAnimLoop(character, loop, layer);
        });
    }
    if (method == "anim.set_root_motion") {
        std::string character = requireString(params, "character");
        bool enabled = requireBool(params, "enabled");
        std::string bone = params.value("bone", std::string());
        return enqueueResult([character, enabled, bone](UIContext&) {
            return rtapi::setAnimRootMotion(character, enabled, bone);
        });
    }
    if (method == "anim.status") {
        std::string character = requireString(params, "character");
        int layer = params.value("layer", 0);
        return enqueueQuery([character, layer](UIContext&) {
            rtapi::AnimPlaybackInfo info;
            rtapi::Result r = rtapi::getAnimPlayback(character, layer, info);
            if (!r.ok) return json{{"__error", r.error}};
            return animPlaybackToJson(info);
        });
    }
    if (method == "anim.set_graph_param") {
        std::string character = requireString(params, "character");
        std::string name = requireString(params, "name");
        if (!params.contains("value")) throw std::runtime_error("missing param: value");
        if (params["value"].is_boolean()) {
            bool value = params["value"].get<bool>();
            return enqueueResult([character, name, value](UIContext&) {
                return rtapi::setAnimGraphBool(character, name, value);
            });
        }
        if (!params["value"].is_number())
            throw std::runtime_error("value must be a boolean or a number");
        float value = params["value"].get<float>();
        return enqueueResult([character, name, value](UIContext&) {
            return rtapi::setAnimGraphFloat(character, name, value);
        });
    }
    if (method == "anim.trigger_graph_param") {
        std::string character = requireString(params, "character");
        std::string name = requireString(params, "name");
        return enqueueResult([character, name](UIContext&) {
            return rtapi::triggerAnimGraphParam(character, name);
        });
    }
    if (method == "anim.graph_status") {
        std::string character = requireString(params, "character");
        return enqueueQuery([character](UIContext&) {
            rtapi::AnimPlaybackInfo info;
            rtapi::Result r = rtapi::getAnimGraphPlayback(character, info);
            if (!r.ok) return json{{"__error", r.error}};
            return animPlaybackToJson(info);
        });
    }
    if (method == "anim.state_machines") {
        std::string character = requireString(params, "character");
        return enqueueQuery([character](UIContext&) {
            std::vector<rtapi::AnimStateMachineInfo> machines;
            rtapi::Result r = rtapi::listAnimStateMachines(character, machines);
            if (!r.ok) return json{{"__error", r.error}};
            json result = json::array();
            for (const auto& m : machines) {
                json states = json::array();
                for (const auto& s : m.states) {
                    states.push_back(json{
                        {"name", s.name}, {"is_default", s.is_default},
                        {"is_current", s.is_current}, {"pose_node_id", s.pose_node_id},
                        {"pose_connected", s.pose_connected}
                    });
                }
                json transitions = json::array();
                for (const auto& t : m.transitions) {
                    transitions.push_back(json{
                        {"from", t.from}, {"to", t.to}, {"condition", t.condition},
                        {"parameter", t.parameter}, {"compare_value", t.compare_value},
                        {"has_exit_time", t.has_exit_time}, {"exit_time", t.exit_time},
                        {"blend_time", t.blend_time}
                    });
                }
                result.push_back(json{
                    {"node_id", m.node_id},
                    {"current_state", m.current_state},
                    {"target_state", m.target_state},
                    {"transitioning", m.transitioning},
                    {"transition_progress", m.transition_progress},
                    {"states", states},
                    {"transitions", transitions},
                    {"recent_events", m.recent_events}
                });
            }
            return result;
        });
    }
    if (method == "anim.force_state") {
        std::string character = requireString(params, "character");
        std::string state = requireString(params, "state");
        unsigned int node_id = static_cast<unsigned int>(optionalInt(params, "node_id", 0));
        return enqueueResult([character, state, node_id](UIContext&) {
            return rtapi::forceAnimState(character, state, node_id);
        });
    }

    // ── Node graphs ─────────────────────────────────────────────────────
    if (method == "nodes.types") {
        return enqueueQuery([](UIContext&) {
            json result = json::array();
            for (const rtapi::NodeTypeDesc& t : rtapi::listNodeTypes()) {
                result.push_back(json{
                    {"type_id", t.type_id}, {"category", t.category},
                    {"display_name", t.display_name}, {"description", t.description}
                });
            }
            return result;
        });
    }
    // Graph lifecycle + apply (Faz 5.5b / 5.5c).
    if (method == "nodes.graphs") {
        std::string gt = requireString(params, "graph_type");
        return enqueueQuery([gt](UIContext&) {
            return json(rtapi::listNodeGraphs(gt));
        });
    }
    if (method == "nodes.create_graph") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        return enqueueResult([gt, gn](UIContext&) {
            return rtapi::createNodeGraph(gt, gn);
        });
    }
    if (method == "nodes.remove_graph") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        return enqueueResult([gt, gn](UIContext&) {
            return rtapi::removeNodeGraph(gt, gn);
        });
    }
    if (method == "nodes.apply") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        return enqueueQuery([gt, gn](UIContext&) {
            rtapi::NodeGraphApplyInfo info;
            rtapi::Result r = rtapi::applyNodeGraph(gt, gn, info);
            if (!r.ok) return json{{"__error", r.error}};
            // warnings mirror the editor's diagnostics panel; a successful apply
            // can still report per-pixel slots or an unbound Attribute name.
            return json{{"ok", info.ok}, {"warnings", info.warnings},
                        {"errors", info.errors}};
        });
    }
    if (method == "nodes.add") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        std::string tid = requireString(params, "type_id");
        return enqueueQuery([gt, gn, tid](UIContext&) {
            unsigned int id = 0;
            rtapi::Result r = rtapi::addNode(gt, gn, tid, id);
            if (!r.ok) return json{{"__error", r.error}};
            return json(id);
        });
    }
    if (method == "nodes.remove") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        unsigned int nid = params.value("node_id", 0u);
        return enqueueResult([gt, gn, nid](UIContext&) {
            return rtapi::removeNode(gt, gn, nid);
        });
    }
    if (method == "nodes.link") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        unsigned int fn = params.value("from_node", 0u);
        int fo = requireInt(params, "from_output");
        unsigned int tn = params.value("to_node", 0u);
        int ti = requireInt(params, "to_input");
        return enqueueQuery([gt, gn, fn, fo, tn, ti](UIContext&) {
            unsigned int lid = 0;
            rtapi::Result r = rtapi::linkNodes(gt, gn, fn, fo, tn, ti, lid);
            if (!r.ok) return json{{"__error", r.error}};
            return json(lid);
        });
    }
    if (method == "nodes.link_by_key") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        unsigned int fn = params.value("from_node", 0u);
        std::string fo = requireString(params, "from_output");
        unsigned int tn = params.value("to_node", 0u);
        std::string ti = requireString(params, "to_input");
        return enqueueQuery([gt, gn, fn, fo, tn, ti](UIContext&) {
            unsigned int lid = 0;
            rtapi::Result r = rtapi::linkNodesByKey(gt, gn, fn, fo, tn, ti, lid);
            if (!r.ok) return json{{"__error", r.error}};
            return json(lid);
        });
    }
    if (method == "nodes.list") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        return enqueueQuery([gt, gn](UIContext&) {
            std::vector<rtapi::NodeDesc> descs;
            rtapi::Result r = rtapi::listNodes(gt, gn, descs);
            if (!r.ok) return json{{"__error", r.error}};
            json result = json::array();
            for (const rtapi::NodeDesc& d : descs) {
                result.push_back(json{
                    {"id", d.id}, {"type_id", d.type_id},
                    {"display_name", d.display_name},
                    {"inputs", d.input_count}, {"outputs", d.output_count}
                });
            }
            return result;
        });
    }
    if (method == "nodes.list_ports") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        unsigned int nid = params.value("node_id", 0u);
        return enqueueQuery([gt, gn, nid](UIContext&) {
            std::vector<rtapi::NodePortInfo> ports;
            rtapi::Result r = rtapi::listNodePorts(gt, gn, nid, ports);
            if (!r.ok) return json{{"__error", r.error}};
            json result = json::array();
            for (const auto& p : ports) {
                result.push_back(json{
                    {"index", p.index}, {"direction", p.direction}, {"key", p.key},
                    {"name", p.name}, {"type", p.data_type}, {"exposure", p.exposure},
                    {"section", p.section}, {"visible", p.visible}, {"connected", p.connected}
                });
            }
            return result;
        });
    }
    if (method == "nodes.set_port_visible") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        unsigned int nid = params.value("node_id", 0u);
        std::string direction = requireString(params, "direction");
        std::string key = requireString(params, "port_key");
        bool visible = params.value("visible", true);
        return enqueueResult([gt, gn, nid, direction, key, visible](UIContext&) {
            return rtapi::setNodePortVisible(gt, gn, nid, direction, key, visible);
        });
    }

    if (method == "nodes.list_params") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        unsigned int nid = params.value("node_id", 0u);
        return enqueueQuery([gt, gn, nid](UIContext&) {
            std::vector<rtapi::NodeParamInfo> ps;
            rtapi::Result r = rtapi::listNodeParams(gt, gn, nid, ps);
            if (!r.ok) return json{{"__error", r.error}};
            json result = json::array();
            for (const rtapi::NodeParamInfo& p : ps) {
                result.push_back(json{
                    {"index", p.index}, {"name", p.name}, {"type", p.data_type},
                    {"connected", p.connected}, {"value", nodeParamToJson(p.value)}
                });
            }
            return result;
        });
    }
    if (method == "nodes.get_param") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        unsigned int nid = params.value("node_id", 0u);
        int pin = requireInt(params, "pin_index");
        return enqueueQuery([gt, gn, nid, pin](UIContext&) {
            rtapi::NodeParamValue v;
            rtapi::Result r = rtapi::getNodeParam(gt, gn, nid, pin, v);
            if (!r.ok) return json{{"__error", r.error}};
            return nodeParamToJson(v);
        });
    }
    if (method == "nodes.set_param") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        unsigned int nid = params.value("node_id", 0u);
        int pin = requireInt(params, "pin_index");
        if (!params.contains("value"))
            throw std::runtime_error("missing param: value");
        rtapi::NodeParamValue v = nodeParamFromJson(params["value"]);
        return enqueueResult([gt, gn, nid, pin, v](UIContext&) {
            return rtapi::setNodeParam(gt, gn, nid, pin, v);
        });
    }
    if (method == "nodes.list_properties") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        unsigned int nid = params.value("node_id", 0u);
        return enqueueQuery([gt, gn, nid](UIContext&) {
            std::vector<rtapi::NodePropertyInfo> properties;
            rtapi::Result r = rtapi::listNodeProperties(gt, gn, nid, properties);
            if (!r.ok) return json{{"__error", r.error}};
            json result = json::array();
            for (const auto& p : properties) {
                result.push_back(json{{"name", p.name}, {"type", p.data_type},
                                      {"value", nodeParamToJson(p.value)}});
            }
            return result;
        });
    }
    if (method == "nodes.get_property") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        unsigned int nid = params.value("node_id", 0u);
        std::string property = requireString(params, "property");
        return enqueueQuery([gt, gn, nid, property](UIContext&) {
            rtapi::NodeParamValue value;
            rtapi::Result r = rtapi::getNodeProperty(gt, gn, nid, property, value);
            if (!r.ok) return json{{"__error", r.error}};
            return nodeParamToJson(value);
        });
    }
    if (method == "nodes.set_property") {
        std::string gt = requireString(params, "graph_type");
        std::string gn = requireString(params, "graph_name");
        unsigned int nid = params.value("node_id", 0u);
        std::string property = requireString(params, "property");
        if (!params.contains("value")) throw std::runtime_error("missing param: value");
        rtapi::NodeParamValue value = nodeParamFromJson(params["value"]);
        return enqueueResult([gt, gn, nid, property, value](UIContext&) {
            return rtapi::setNodeProperty(gt, gn, nid, property, value);
        });
    }

    // ── Force fields (Faz 5.6a) ─────────────────────────────────────────
    // Same shape as the Python binding: the facade takes a whole struct, and
    // forcefield.set_param turns a partial params object into a read-patch-write.
    if (method == "forcefield.types") {
        return enqueueQuery([](UIContext&) { return json(rtapi::forceFieldTypes()); });
    }
    // ═══════════════════════════════════════════════════════════════════════
    // FLOW SOURCES — the emitters, reachable from IPC at last.
    // ═══════════════════════════════════════════════════════════════════════
    // ★★★ These existed only as a Python binding, which meant an emitter could
    // not be driven from OUTSIDE the application at all. Every scenario this
    // project tests — a pour, a mixture, a keyed valve — starts at an emitter,
    // so the whole category was untestable by an external rig while looking
    // complete from inside the app. That is precisely the gap the script/IPC
    // parity rule exists to prevent, and it had opened here unnoticed.
    if (method == "fluid.set_splat_material") {
        std::string domain = requireString(params, "domain");
        // Empty clears the explicit override. Built-in spheres then use the
        // scene fallback; scene-object splats recover their face materials.
        std::string material = params.value("material", "");
        return enqueueResult([domain, material](UIContext&) {
            return rtapi::setFluidSplatMaterial(domain, material);
        });
    }
    if (method == "fluid.set_splat_geometry") {
        std::string domain = requireString(params, "domain");
        // Only supplied keys are written; the rest keep their value.
        rtapi::FluidSplatGeometryPatch patch;
        if (params.contains("geometry")) patch.geometry = requireString(params, "geometry");
        if (params.contains("geometry_source"))
            patch.geometry_source = params.at("geometry_source").get<std::string>();
        if (params.contains("subdivisions"))
            patch.subdivisions = requireInt(params, "subdivisions");
        if (params.contains("radius_factor"))
            patch.radius_factor = params.at("radius_factor").get<float>();
        if (params.contains("size_multiplier"))
            patch.size_multiplier = params.at("size_multiplier").get<float>();
        if (params.contains("virtual_grains"))
            patch.virtual_grains = requireInt(params, "virtual_grains");
        if (params.contains("grain_size_variation"))
            patch.grain_size_variation =
                params.at("grain_size_variation").get<float>();
        if (params.contains("granular_physical_carriers"))
            patch.granular_physical_carriers =
                requireBool(params, "granular_physical_carriers");
        if (params.contains("virtual_grain_budget"))
            patch.virtual_grain_budget =
                params.at("virtual_grain_budget").get<uint64_t>();
        if (params.contains("near_mesh_enabled"))
            patch.near_mesh_enabled = requireBool(params, "near_mesh_enabled");
        if (params.contains("near_mesh_shape"))
            patch.near_mesh_shape = params.at("near_mesh_shape").get<std::string>();
        if (params.contains("near_mesh_source_materials"))
            patch.near_mesh_source_materials = requireBool(params, "near_mesh_source_materials");
        if (params.contains("near_mesh_sources"))
            patch.near_mesh_sources =
                params.at("near_mesh_sources").get<std::vector<std::string>>();
        if (params.contains("near_mesh_distance"))
            patch.near_mesh_distance = params.at("near_mesh_distance").get<float>();
        if (params.contains("near_mesh_budget"))
            patch.near_mesh_budget = params.at("near_mesh_budget").get<uint32_t>();
        return enqueueResult([domain, patch](UIContext&) {
            return rtapi::setFluidSplatGeometry(domain, patch);
        });
    }
    if (method == "fluid.set_fog") {
        std::string domain = requireString(params, "domain");
        // Only supplied keys are written; the rest keep their value.
        rtapi::FluidFogPatch patch;
        if (params.contains("spread_voxels"))
            patch.spread_voxels = params.at("spread_voxels").get<float>();
        if (params.contains("erosion_strength"))
            patch.erosion_strength = params.at("erosion_strength").get<float>();
        if (params.contains("erosion_size"))
            patch.erosion_size = params.at("erosion_size").get<float>();
        if (params.contains("erosion_detail"))
            patch.erosion_detail = params.at("erosion_detail").get<int>();
        if (params.contains("erosion_seed"))
            patch.erosion_seed = params.at("erosion_seed").get<int>();
        if (params.contains("erosion_depth"))
            patch.erosion_depth = params.at("erosion_depth").get<float>();
        if (params.contains("resolution_multiplier"))
            patch.resolution_multiplier = params.at("resolution_multiplier").get<int>();
        return enqueueResult([domain, patch](UIContext&) {
            return rtapi::setFluidFog(domain, patch);
        });
    }
    if (method == "fluid.set_substance_material") {
        std::string domain = requireString(params, "domain");
        std::string substance = requireString(params, "substance");
        // Absent material clears the binding; "dielectric" selects the built-in
        // refractive liquid for that substance specifically.
        std::string material = params.value("material", "");
        std::optional<std::string> representation;
        if (params.contains("representation")) representation = requireString(params, "representation");
        // ★ std::optional, not a sentinel value: for viscosity a NEGATIVE number
        // is meaningful (inherit the domain), so "not supplied" cannot be
        // encoded as -1 the way it can for an id. Absent means leave alone.
        std::optional<float> viscosity;
        if (params.contains("kinematic_viscosity"))
            viscosity = params.at("kinematic_viscosity").get<float>();
        std::optional<float> miscibility;
        if (params.contains("miscibility"))
            miscibility = params.at("miscibility").get<float>();
        // "liquid" | "solid". Absent leaves the phase alone; an unrecognised
        // value is REJECTED by the core rather than snapped, because guessing
        // here would change whether matter blocks flow.
        std::optional<std::string> phase;
        if (params.contains("phase")) phase = requireString(params, "phase");
        return enqueueResult([domain, substance, material, representation,
                              viscosity, miscibility, phase](UIContext&) {
            return rtapi::setFluidSubstanceMaterial(domain, substance, material,
                                                     representation ? &*representation : nullptr,
                                                     viscosity ? &*viscosity : nullptr,
                                                     miscibility ? &*miscibility : nullptr,
                                                     phase ? &*phase : nullptr);
        });
    }
    if (method == "flow_source.list") {
        return enqueueQuery([](UIContext&) {
            std::vector<rtapi::SimulationFlowSourceInfo> sources;
            rtapi::Result r = rtapi::listSimulationFlowSources(sources);
            if (!r.ok) return json{{"__error", r.error}};
            json result = json::array();
            for (const auto& s : sources) result.push_back(flowSourceToJson(s));
            return result;
        });
    }
    if (method == "flow_source.get") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            rtapi::SimulationFlowSourceInfo info;
            rtapi::Result r = rtapi::getSimulationFlowSource(name, info);
            if (!r.ok) return json{{"__error", r.error}};
            return flowSourceToJson(info);
        });
    }
    // ★★★★ Moving a domain carries its emitters. Read `sources_carried`: a move
    //   reporting 0 on a domain that visibly owns emitters means they are
    //   PARENTED, and those follow their parent object by design.
    if (method == "sim.move_domain") {
        std::string name = requireString(params, "domain");
        Vec3 d = requireVec3(params, "delta");
        return enqueueQuery([name, d](UIContext&) {
            rtapi::SimulationDomainMoveResult r;
            rtapi::Result res = rtapi::moveSimulationDomain(name, d, r);
            if (!res.ok) return json{{"__error", res.error}};
            return json{{"sources_carried", r.sources_carried},
                        {"center", vec3ToJson(r.center)},
                        {"bounds_min", vec3ToJson(r.bounds_min)},
                        {"bounds_max", vec3ToJson(r.bounds_max)}};
        });
    }
    if (method == "flow_source.create") {
        // Defaults come from the struct, so a caller names a domain and gets a
        // working emitter; every other field is optional.
        rtapi::SimulationFlowSourceInfo seed;
        applyFlowSourceJson(seed, params);
        return enqueueQuery([seed](UIContext&) {
            rtapi::SimulationFlowSourceInfo out;
            rtapi::Result r = rtapi::createSimulationFlowSource(seed, out);
            if (!r.ok) return json{{"__error", r.error}};
            return flowSourceToJson(out);
        });
    }
    if (method == "flow_source.update") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name, params](UIContext&) {
            // ★ READ-MODIFY-WRITE. updateSimulationFlowSource takes a COMPLETE
            // info struct, so building one from the request alone would reset
            // every field the caller did not mention — a script setting only the
            // substance would silently move the emitter back to its default
            // position and rate. Fetch, overlay, write.
            rtapi::SimulationFlowSourceInfo info;
            rtapi::Result got = rtapi::getSimulationFlowSource(name, info);
            if (!got.ok) return json{{"__error", got.error}};
            applyFlowSourceJson(info, params);
            rtapi::Result r = rtapi::updateSimulationFlowSource(name, info);
            if (!r.ok) return json{{"__error", r.error}};
            rtapi::SimulationFlowSourceInfo after;
            rtapi::getSimulationFlowSource(info.name, after);
            return flowSourceToJson(after);
        });
    }
    if (method == "flow_source.remove") {
        std::string name = requireString(params, "name");
        return enqueueResult([name](UIContext&) {
            return rtapi::removeSimulationFlowSource(name);
        });
    }
    if (method == "forcefield.list") {
        return enqueueQuery([](UIContext&) {
            json result = json::array();
            for (const rtapi::ForceFieldInfo& info : rtapi::listForceFields())
                result.push_back(forceFieldToJson(info));
            return result;
        });
    }
    if (method == "forcefield.get") {
        std::string field = requireString(params, "field");
        return enqueueQuery([field](UIContext&) {
            rtapi::ForceFieldInfo info;
            rtapi::Result r = rtapi::getForceField(field, info);
            if (!r.ok) return json{{"__error", r.error}};
            return forceFieldToJson(info);
        });
    }
    if (method == "forcefield.create") {
        std::string type = requireString(params, "type");
        std::string name = params.value("name", "");
        return enqueueQuery([type, name](UIContext&) {
            rtapi::ForceFieldInfo info;
            rtapi::Result r = rtapi::createForceField(type, name, info);
            if (!r.ok) return json{{"__error", r.error}};
            return forceFieldToJson(info);
        });
    }
    if (method == "forcefield.remove") {
        std::string field = requireString(params, "field");
        return enqueueResult([field](UIContext&) { return rtapi::removeForceField(field); });
    }
    if (method == "forcefield.set_param") {
        std::string field = requireString(params, "field");
        json patch = params;
        patch.erase("field");
        return enqueueResult([field, patch](UIContext&) {
            rtapi::ForceFieldInfo info;
            rtapi::Result read = rtapi::getForceField(field, info);
            if (!read.ok) return read;
            applyForceFieldPatch(patch, info);
            return rtapi::updateForceField(field, info);
        });
    }
    if (method == "forcefield.evaluate") {
        Vec3 position = requireVec3(params, "position");
        float time = params.value("time", 0.0f);
        Vec3 velocity(0.0f, 0.0f, 0.0f);
        if (params.contains("velocity")) velocity = requireVec3(params, "velocity");
        return enqueueQuery([position, time, velocity](UIContext&) {
            Vec3 force;
            rtapi::Result r = rtapi::evaluateForceFields(position, time, velocity, force);
            if (!r.ok) return json{{"__error", r.error}};
            return vec3ToJson(force);
        });
    }

    // ── Shared simulation colliders (rt.collider parity) ────────────────
    if (method == "collider.list") {
        return enqueueQuery([](UIContext&) {
            std::vector<rtapi::SimulationColliderInfo> colliders;
            rtapi::Result r = rtapi::listSimulationColliders(colliders);
            if (!r.ok) return json{{"__error", r.error}};
            json out = json::array();
            for (const auto& c : colliders) out.push_back(simulationColliderToJson(c));
            return json{{"colliders", out}};
        });
    }
    if (method == "collider.get") {
        std::string name = requireString(params, "name");
        return enqueueQuery([name](UIContext&) {
            rtapi::SimulationColliderInfo c;
            rtapi::Result r = rtapi::getSimulationCollider(name, c);
            if (!r.ok) return json{{"__error", r.error}};
            return simulationColliderToJson(c);
        });
    }
    if (method == "collider.create") {
        std::string name = requireString(params, "name");
        json patch = params;
        return enqueueQuery([name, patch](UIContext&) {
            rtapi::SimulationColliderInfo c;
            c.name = name;
            applySimulationColliderPatch(patch, c);
            rtapi::SimulationColliderInfo created;
            rtapi::Result r = rtapi::createSimulationCollider(c, created);
            if (!r.ok) return json{{"__error", r.error}};
            return simulationColliderToJson(created);
        });
    }
    if (method == "collider.update") {
        std::string name = requireString(params, "name");
        json patch = params;
        return enqueueResult([name, patch](UIContext&) {
            rtapi::SimulationColliderInfo c;
            rtapi::Result read = rtapi::getSimulationCollider(name, c);
            if (!read.ok) return read;
            applySimulationColliderPatch(patch, c);
            return rtapi::updateSimulationCollider(name, c);
        });
    }
    if (method == "collider.remove") {
        std::string name = requireString(params, "name");
        return enqueueResult([name](UIContext&) {
            return rtapi::removeSimulationCollider(name);
        });
    }
    if (method == "collider.rebuild_sdf") {
        std::string name = requireString(params, "name");
        return enqueueResult([name](UIContext&) {
            return rtapi::rebuildSimulationColliderSDF(name);
        });
    }

    if (method == "fluid.step_stats") {
        std::string domain = requireString(params, "domain");
        return enqueueQuery([domain](UIContext&) {
            rtapi::FluidStepStats s;
            auto r = rtapi::getFluidStepStats(domain, s);
            if (!r.ok) return json{{"ok", false}, {"error", r.error}};
            json j{{"ok", true}, {"measured", s.measured}};
            if (!s.measured) return j;
            j["resolution"] = json::array({s.resolution[0], s.resolution[1], s.resolution[2]});
            j["normalize_window_used"] = s.normalize_window_used;
            j["normalize_window_cells"] = s.normalize_window_cells;
            j["full_grid_cells"] = s.full_grid_cells;
            j["pressure_window_used"] = s.pressure_window_used;
            j["pressure_window_cells"] = s.pressure_window_cells;
            j["transfer_sparse_used"] = s.transfer_sparse_used;
            j["flip_sparse_used"] = s.flip_sparse_used;
            j["transfer_sparse_active_tiles"] = s.transfer_sparse_active_tiles;
            j["transfer_sparse_allocated_tiles"] = s.transfer_sparse_allocated_tiles;
            j["transfer_sparse_resident_bytes"] = s.transfer_sparse_resident_bytes;
            j["transfer_sparse_status"] = s.transfer_sparse_status;
            j["transfer_sparse_canonical"] = s.transfer_sparse_canonical;
            j["transfer_sparse_blocked"] = s.transfer_sparse_blocked;
            j["pressure_sparse_used"] = s.pressure_sparse_used;
            j["pressure_sparse_active_tiles"] = s.pressure_sparse_active_tiles;
            j["pressure_sparse_allocated_tiles"] = s.pressure_sparse_allocated_tiles;
            j["pressure_sparse_resident_bytes"] = s.pressure_sparse_resident_bytes;
            j["viscosity_sparse_used"] = s.viscosity_sparse_used;
            j["viscosity_sparse_active_tiles"] = s.viscosity_sparse_active_tiles;
            j["viscosity_sparse_allocated_tiles"] = s.viscosity_sparse_allocated_tiles;
            j["viscosity_sparse_resident_bytes"] = s.viscosity_sparse_resident_bytes;
            j["viscosity_pcg_iterations"] = s.viscosity_pcg_iterations;
            j["viscosity_pcg_relative_residual"] = s.viscosity_pcg_relative_residual;
            j["viscosity_pcg_unconverged"] = s.viscosity_pcg_unconverged;
            j["occupancy_on_gpu"] = s.occupancy_on_gpu;
            j["particle_count"] = s.particle_count;
            j["gpu_status"] = s.gpu_status;
            j["p2g_on_gpu"] = s.p2g_on_gpu;
            j["pressure_on_gpu"] = s.pressure_on_gpu;
            j["g2p_on_gpu"] = s.g2p_on_gpu;
            j["density_on_gpu"] = s.density_on_gpu;
            j["collider_query_gpu"] = s.collider_query_gpu;
            j["collider_query_ms"] = s.collider_query_ms;
            j["collider_query_error"] = s.collider_query_error;
            j["recovered_solid_particles"] = s.recovered_solid_particles;
            j["mpm_surface_pushed_particles"] = s.mpm_surface_pushed_particles;
            j["mpm_resting_particles"] = s.mpm_resting_particles;
            j["total_ms"] = s.total_ms;
            j["p2g_ms"] = s.p2g_ms;
            j["pressure_ms"] = s.pressure_ms;
            j["g2p_ms"] = s.g2p_ms;
            j["advect_ms"] = s.advect_ms;
            j["density_ms"] = s.density_ms;
            j["upload_bytes"] = s.upload_bytes;
            j["download_bytes"] = s.download_bytes;
            j["upload_calls"] = s.upload_calls;
            j["download_calls"] = s.download_calls;
            j["dispatch_calls"] = s.dispatch_calls;
            j["batch_end_calls"] = s.batch_end_calls;
            j["synchronize_calls"] = s.synchronize_calls;
            j["fence_waits"] = s.fence_waits;
            j["upload_call_ms"] = s.upload_call_ms;
            j["download_call_ms"] = s.download_call_ms;
            j["dispatch_call_ms"] = s.dispatch_call_ms;
            j["mixed_stages"] = RayTrophiSim::Fluid::mixedGpuStagesJson(s.mixed_stages);
            j["batch_end_ms"] = s.batch_end_ms;
            j["synchronize_ms"] = s.synchronize_ms;
            return j;
        });
    }
    if (method == "gas.step_stats") {
        std::string domain = requireString(params, "domain");
        return enqueueQuery([domain](UIContext&) {
            rtapi::GasStepStats s;
            auto r = rtapi::getGasStepStats(domain, s);
            if (!r.ok) return json{{"ok", false}, {"error", r.error}};
            json j{{"ok", true}, {"measured", s.measured}};
            j["inventory_transport"] = s.inventory_transport;
            j["inventory_step_held"] = s.inventory_step_held;
            j["inventory_error"] = s.inventory_error;
            if (!s.measured) return j;
            j["resolution"] = json::array({s.resolution[0], s.resolution[1], s.resolution[2]});
                j["total_ms"] = s.total_ms;
                j["voxelize_ms"] = s.voxelize_ms;
                j["inventory_advection_ms"] = s.inventory_advection_ms;
                j["inventory_grid_upload_bytes"] = s.inventory_grid_upload_bytes;
                j["inventory_grid_download_bytes"] = s.inventory_grid_download_bytes;
                j["inventory_snapshot_download_bytes"] = s.inventory_snapshot_download_bytes;
                j["inventory_query_download_bytes"] = s.inventory_query_download_bytes;
                j["analysis_ms"] = s.analysis_ms;
                j["gpu_collider_source_ms"] = s.gpu_collider_source_ms;
                j["gpu_msf_ms"] = s.gpu_msf_ms;
                j["gpu_surface_exchange_ms"] = s.gpu_surface_exchange_ms;
                j["gpu_source_upload_ms"] = s.gpu_source_upload_ms;
                j["gpu_velocity_advect_ms"] = s.gpu_velocity_advect_ms;
                j["gpu_scalar_advect_ms"] = s.gpu_scalar_advect_ms;
                j["gpu_combustion_ms"] = s.gpu_combustion_ms;
                j["gpu_body_forces_ms"] = s.gpu_body_forces_ms;
                j["gpu_dissipation_ms"] = s.gpu_dissipation_ms;
                j["gpu_pressure_ms"] = s.gpu_pressure_ms;
                j["gpu_publish_ms"] = s.gpu_publish_ms;
                j["gpu_majorant_ms"] = s.gpu_majorant_ms;
                j["gpu_host_sync_ms"] = s.gpu_host_sync_ms;
                j["gpu_surface_dust_ms"] = s.gpu_surface_dust_ms;
                j["gpu_scalar_dissipate_ms"] = s.gpu_scalar_dissipate_ms;
                j["cpu_total_ms"] = s.cpu_total_ms;
                j["cpu_advect_velocity_ms"] = s.cpu_advect_velocity_ms;
                j["cpu_advect_scalar_ms"] = s.cpu_advect_scalar_ms;
                j["cpu_boundary_ms"] = s.cpu_boundary_ms;
                j["cpu_combustion_ms"] = s.cpu_combustion_ms;
                j["cpu_surface_dust_ms"] = s.cpu_surface_dust_ms;
                j["cpu_buoyancy_ms"] = s.cpu_buoyancy_ms;
                j["cpu_force_fields_ms"] = s.cpu_force_fields_ms;
                j["cpu_vorticity_ms"] = s.cpu_vorticity_ms;
                j["cpu_turbulence_ms"] = s.cpu_turbulence_ms;
                j["cpu_dissipation_ms"] = s.cpu_dissipation_ms;
                j["cpu_pressure_ms"] = s.cpu_pressure_ms;
                j["max_density"] = s.max_density;
                j["max_temperature"] = s.max_temperature;
                j["max_speed"] = s.max_speed;
                j["cfl"] = s.cfl;
                j["cell_count"] = s.cell_count;
                j["active_density_cells"] = s.active_density_cells;
                j["active_blocks"] = s.active_blocks;
                j["total_blocks"] = s.total_blocks;
                j["grid_memory_bytes"] = s.grid_memory_bytes;
                j["burning_cells"] = s.burning_cells;
                j["combustion_measured"] = s.combustion_measured;
                j["combustion_burning_cells"] = s.combustion_burning_cells;
                j["combustion_inerted_cells"] = s.combustion_inerted_cells;
                j["combustion_steam_masked_cells"] = s.combustion_steam_masked_cells;
                j["combustion_min_oxygen_fraction"] = s.combustion_min_oxygen_fraction;
                j["combustion_burned_fuel"] = s.combustion_burned_fuel;
                j["solid_cells"] = s.solid_cells;
                j["liquid_boundary_cells"] = s.liquid_boundary_cells;
                j["liquid_boundary_mean_velocity"] = json::array({
                    s.liquid_boundary_mean_velocity.x,
                    s.liquid_boundary_mean_velocity.y,
                    s.liquid_boundary_mean_velocity.z});
            return j;
        });
    }
    // ── Script ──────────────────────────────────────────────────────────
    if (method == "script.run_file") {
        std::string path = requireString(params, "path");
        return enqueueResult([path](UIContext&) {
            return rtapi::runScriptFile(path);
        });
    }

    // ── Addons ──────────────────────────────────────────────────────────
    // rtpython::* run on the main thread here (via enqueue), where the embedded
    // interpreter holds the GIL — same context as the UI's addon checkbox path.
    if (method == "addons.list") {
        return enqueueQuery([](UIContext&) {
            json arr = json::array();
            for (const rtpython::AddonInfo& a : rtpython::listAddons()) {
                arr.push_back(json{
                    {"module_name", a.module_name}, {"display_name", a.display_name},
                    {"description", a.description}, {"version", a.version},
                    {"enabled", a.enabled}, {"loaded", a.loaded}});
            }
            return arr;
        });
    }
    if (method == "addons.enable" || method == "addons.disable" || method == "addons.reload") {
        std::string name = requireString(params, "module_name");
        const std::string op = method.substr(std::string("addons.").size());
        return enqueueQuery([name, op](UIContext&) {
            std::string err;
            bool ok = op == "enable"  ? rtpython::enableAddon(name, err)
                    : op == "disable" ? rtpython::disableAddon(name, err)
                                      : rtpython::reloadAddon(name, err);
            if (!ok) return json{{"__error", err}};
            return json(true);
        });
    }

    // ── Events (subscribe not exposed via IPC — stateless protocol) ────

    // ── Unknown method ──────────────────────────────────────────────────
    return json{{"__error", "unknown method: " + method}};
}

// ---------------------------------------------------------------------------
// Parse, authenticate and dispatch a single transport-independent request.
// ---------------------------------------------------------------------------
bool authorizeRemoteCall(uint32_t capabilities, const std::string& method,
                         const json& params, std::string& error) {
    if (!rtipc_security::authorize(capabilities, method, error)) return false;
    const char* key = nullptr;
    if (method == "scene.import_model" || method == "scene.import_vdb" ||
        method == "scene.export_usd" ||
        method == "project.open" || method == "scene.load" ||
        method == "project.save" || method == "project.save_player" ||
        method == "script.run_file") key = "path";
    else if (method == "sim_cache.bake") key = "cache_dir";
    else if (method == "terrain.import_heightmap" || method == "terrain.export_heightmap" ||
             method == "paint.import_channel" || method == "paint.export_channel" ||
             method == "ipc.admin.audit.export") key = "filepath";
    else if (method == "render.start") key = "output_path";
    else if (method == "observe.snapshot") key = "path";
    else if (method == "render.start_sequence") key = "output_dir";
    if (!key) return true;
    if (!params.contains(key) || !params[key].is_string() ||
        params[key].get_ref<const std::string&>().empty()) {
        error = "remote file operation requires an explicit path"; return false;
    }
    return rtipc_security::authorizePath(method, params[key].get<std::string>(), error);
}

bool jsonDepthAllowed(const std::string& message, int maximum = 64) {
    int depth = 0; bool quoted = false, escaped = false;
    for (const unsigned char value : message) {
        if (quoted) {
            if (escaped) escaped = false;
            else if (value == '\\') escaped = true;
            else if (value == '"') quoted = false;
            continue;
        }
        if (value == '"') quoted = true;
        else if (value == '{' || value == '[') { if (++depth > maximum) return false; }
        else if (value == '}' || value == ']') { if (--depth < 0) return false; }
    }
    return depth == 0 && !quoted;
}

std::string processJsonMessage(const std::string& message,
                               const rtipc_transport::RequestContext& context = {}) {
    const auto started = std::chrono::steady_clock::now();
    const bool remote_request = context.remote;
    json response;
    int request_id = 0;
    std::string audit_method;
    std::string audit_token;
    auto finish = [&](json payload, bool allowed, const std::string& outcome) {
        std::string encoded = payload.dump();
        if (encoded.size() > kMaxMessageBytes)
            encoded = json{{"id", request_id}, {"error", "response exceeds size limit"}}.dump();
        rtipc_audit::Event event;
        event.connection_id = context.connection_id; event.token_id = audit_token;
        event.peer_address = context.peer_address; event.method = audit_method;
        event.allowed = allowed; event.outcome = outcome;
        event.duration_us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count());
        event.bytes_received = message.size(); event.bytes_sent = encoded.size();
        rtipc_audit::record(std::move(event));
        return encoded;
    };
    try {
        if (!jsonDepthAllowed(message)) throw std::runtime_error("JSON nesting exceeds limit");
        json request = json::parse(message);
        if (!request.is_object()) throw std::runtime_error("request must be a JSON object");
        if (request.contains("id")) {
            if (!request["id"].is_number_integer()) throw std::runtime_error("id must be an integer");
            request_id = request["id"].get<int>();
        }
        rtipc_security::Authentication authentication;
        if (remote_request) {
            std::string defense_error;
            if (!rtipc_audit::allowAuthenticationAttempt(context.peer_address, defense_error))
                return finish(json{{"id", request_id}, {"error", "authentication failed"}},
                              false, "auth_throttled");
            if (!request.contains("auth") || !request["auth"].is_string()) {
                rtipc_audit::recordAuthentication(context.peer_address, false);
                return finish(json{{"id", request_id}, {"error", "authentication failed"}},
                              false, "auth_missing");
            }
            authentication = rtipc_security::authenticate(
                request["auth"].get<std::string>(), context.peer_address);
            rtipc_audit::recordAuthentication(context.peer_address, authentication.ok);
            if (!authentication.ok)
                return finish(json{{"id", request_id}, {"error", "authentication failed"}},
                              false, "auth_failed");
            audit_token = authentication.token_id;
            rtipc_session::bindToken(context.connection_id, authentication.token_id);
        }
        if (!request.contains("method") || !request["method"].is_string())
            throw std::runtime_error("missing or invalid 'method' field");
        const std::string method = request["method"].get<std::string>();
        audit_method = method;
        json params = request.value("params", json::object());
        if (!params.is_object()) throw std::runtime_error("params must be a JSON object");
        if (remote_request) {
            std::string defense_error;
            if (!rtipc_audit::allowRequest(authentication.token_id, method, defense_error))
                return finish(json{{"id", request_id}, {"error", defense_error}},
                              false, "rate_limited");
        }
        if (remote_request && method != "batch") {
            std::string policy_error;
            if (!authorizeRemoteCall(authentication.capabilities, method, params, policy_error))
                return finish(json{{"id", request_id}, {"error", policy_error}},
                              false, "policy_denied");
        }
        if (remote_request && method == "batch" && params.contains("calls") && params["calls"].is_array()) {
            for (const auto& call : params["calls"]) {
                if (!call.is_object() || !call.contains("method") || !call["method"].is_string()) continue;
                const std::string child = call["method"].get<std::string>();
                const json child_params = call.value("params", json::object());
                std::string policy_error;
                if (!child_params.is_object() ||
                    !authorizeRemoteCall(authentication.capabilities, child, child_params, policy_error))
                    return finish(json{{"id", request_id}, {"error", policy_error}},
                                  false, "batch_policy_denied");
            }
        }
        json result = dispatchMethod(method, params);
        const bool rejected = result.is_object() && result.contains("__error");
        if (!rejected) markProjectEdited(method);
        response = rejected ? errorResponse(result) : json{{"result", result}};
        response["id"] = request_id;
    } catch (const json::exception& e) {
        response = json{{"id", request_id}, {"error", std::string("JSON error: ") + e.what()}};
    } catch (const std::exception& e) {
        response = json{{"id", request_id}, {"error", std::string("dispatch error: ") + e.what()}};
    }
    const bool failed = response.is_object() && response.contains("error");
    return finish(response, !failed, failed ? "dispatch_error" : "success");
}


} // namespace

namespace rtipc {

bool start(std::string& error) {
    // All platforms: the local transport is a named pipe on Windows and an abstract
    // unix socket elsewhere (RtIpcTransportLocal.cpp). Android's QA channel depends on it.
    if (g_running.load()) {
        return true;  // already running
    }
    if (!rtapi::isBound()) {
        error = "rtapi must be bound before starting IPC server";
        return false;
    }

    g_stop_requested.store(false, std::memory_order_release);

    const char* remote_enabled = std::getenv("RAYTROPHI_REMOTE_IPC");
    const bool remote = remote_enabled && std::string(remote_enabled) == "1";
    const char* bootstrap_token = std::getenv("RAYTROPHI_REMOTE_IPC_TOKEN");
    const char* token_store = std::getenv("RAYTROPHI_REMOTE_IPC_TOKEN_STORE");
    const char* allow_files = std::getenv("RAYTROPHI_REMOTE_IPC_ALLOW_FILES");
    const char* allow_scripts = std::getenv("RAYTROPHI_REMOTE_IPC_ALLOW_SCRIPTS");
    const char* allow_cidrs = std::getenv("RAYTROPHI_REMOTE_IPC_ALLOW_CIDRS");
    const char* audit_path = std::getenv("RAYTROPHI_REMOTE_IPC_AUDIT_JSONL");
    if (remote && (!bootstrap_token || std::strlen(bootstrap_token) < 32)) {
        error = "remote IPC requires a TOKEN of at least 32 characters";
        return false;
    }
    uint32_t capabilities = rtipc_security::Read | rtipc_security::SceneWrite |
                            rtipc_security::Render;
    if (allow_files && std::string(allow_files) == "1")
        capabilities |= rtipc_security::FilesRead | rtipc_security::FilesWrite;
    if (allow_scripts && std::string(allow_scripts) == "1")
        capabilities |= rtipc_security::Scripts | rtipc_security::Addons;
    std::vector<std::string> bootstrap_cidrs;
    if (allow_cidrs && *allow_cidrs) {
        std::string rules = allow_cidrs;
        size_t begin = 0;
        while (begin <= rules.size()) {
            const size_t comma = rules.find(',', begin);
            std::string rule = rules.substr(begin, comma - begin);
            rule.erase(0, rule.find_first_not_of(" \t"));
            const size_t last = rule.find_last_not_of(" \t");
            if (last != std::string::npos) rule.erase(last + 1);
            if (!rule.empty()) bootstrap_cidrs.push_back(std::move(rule));
            if (comma == std::string::npos) break;
            begin = comma + 1;
        }
    }
    if (!rtipc_security::initialize(remote ? bootstrap_token : "", capabilities,
                                    bootstrap_cidrs,
                                    token_store ? token_store : "", error))
        return false;
    if (!rtipc_audit::initialize(audit_path ? audit_path : "", error)) {
        rtipc_security::shutdown(); return false;
    }

    const rtipc_transport::MessageHandler handler =
        [](const std::string& message, const rtipc_transport::RequestContext& context) {
            return processJsonMessage(message, context);
        };
    if (!rtipc_transport::startLocal(g_stop_requested, handler, error)) {
        rtipc_audit::shutdown();
        rtipc_security::shutdown();
        return false;
    }
    if (!rtipc_transport::startTls(g_stop_requested, handler, error)) {
        g_stop_requested.store(true, std::memory_order_release);
        rtipc_transport::stopLocal();
        rtipc_audit::shutdown();
        rtipc_security::shutdown();
        return false;
    }
    g_running.store(true, std::memory_order_release);
    return true;
}

void stop() noexcept {
    if (!g_running.load(std::memory_order_acquire)) return;

    g_stop_requested.store(true, std::memory_order_release);
    rtipc_transport::stopTls();
    rtipc_transport::stopLocal();
    rtipc_security::shutdown();
    rtipc_session::shutdown();
    rtipc_audit::shutdown();
    g_running.store(false, std::memory_order_release);
}

bool isRunning() {
    return g_running.load(std::memory_order_acquire);
}

bool isRemoteRunning() {
    return rtipc_transport::isTlsRunning();
}

TokenInfo publicTokenInfo(const rtipc_security::TokenInfo& source) {
    TokenInfo result;
    result.id = source.id; result.display_name = source.display_name;
    result.capabilities = source.capabilities; result.created_at = source.created_at;
    result.expires_at = source.expires_at; result.last_used_at = source.last_used_at;
    result.revoked = source.revoked;
    result.allowed_cidrs = source.allowed_cidrs;
    return result;
}

bool createToken(const std::string& display_name, uint32_t capabilities,
                 const std::vector<std::string>& allowed_cidrs,
                 int64_t expires_at, TokenInfo& out_info,
                 std::string& out_raw_token, std::string& error) {
    rtipc_security::TokenInfo internal;
    if (!rtipc_security::createToken(display_name, capabilities, allowed_cidrs, expires_at,
                                     internal, out_raw_token, error)) return false;
    out_info = publicTokenInfo(internal); return true;
}

bool revokeToken(const std::string& token_id, std::string& error) {
    if (!rtipc_security::revokeToken(token_id, error)) return false;
    rtipc_session::disconnectToken(token_id);
    rtipc_transport::interruptLocalDisconnectedSession();
    rtipc_transport::interruptDisconnectedSessions();
    return true;
}

bool updateToken(const std::string& token_id, uint32_t capabilities,
                 const std::vector<std::string>& allowed_cidrs,
                 int64_t expires_at, std::string& error) {
    return rtipc_security::updateToken(token_id, capabilities, allowed_cidrs,
                                      expires_at, error);
}

bool rotateToken(const std::string& token_id, TokenInfo& out_info,
                 std::string& out_raw_token, std::string& error) {
    rtipc_security::TokenInfo internal;
    if (!rtipc_security::rotateToken(token_id, internal, out_raw_token, error)) return false;
    out_info = publicTokenInfo(internal); return true;
}

std::vector<TokenInfo> listTokens() {
    std::vector<TokenInfo> result;
    for (const auto& token : rtipc_security::listTokens()) result.push_back(publicTokenInfo(token));
    return result;
}

SessionInfo publicSessionInfo(const rtipc_session::SessionInfo& source) {
    SessionInfo result;
    result.connection_id = source.connection_id; result.transport = source.transport;
    result.peer_address = source.peer_address; result.peer_port = source.peer_port;
    result.tls_version = source.tls_version; result.tls_cipher = source.tls_cipher;
    result.token_id = source.token_id; result.connected_at = source.connected_at;
    result.last_activity_at = source.last_activity_at; result.request_count = source.request_count;
    result.error_count = source.error_count; result.bytes_received = source.bytes_received;
    result.bytes_sent = source.bytes_sent; result.active = source.active;
    result.disconnect_requested = source.disconnect_requested;
    return result;
}

std::vector<SessionInfo> listSessions(bool include_closed) {
    std::vector<SessionInfo> result;
    for (const auto& session : rtipc_session::listSessions(include_closed))
        result.push_back(publicSessionInfo(session));
    return result;
}

bool disconnectSession(const std::string& connection_id) {
    const bool disconnected = rtipc_session::disconnect(connection_id);
    rtipc_transport::interruptLocalDisconnectedSession();
    rtipc_transport::interruptDisconnectedSessions();
    return disconnected;
}

size_t disconnectAllSessions() {
    const size_t count = rtipc_session::disconnectAll();
    rtipc_transport::interruptLocalDisconnectedSession();
    rtipc_transport::interruptDisconnectedSessions();
    return count;
}

std::vector<AuditEvent> recentAuditEvents(size_t maximum) {
    std::vector<AuditEvent> result;
    for (const auto& source : rtipc_audit::recent(maximum)) {
        AuditEvent event;
        event.sequence = source.sequence; event.timestamp = source.timestamp;
        event.connection_id = source.connection_id; event.token_id = source.token_id;
        event.peer_address = source.peer_address; event.method = source.method;
        event.outcome = source.outcome; event.duration_us = source.duration_us;
        event.bytes_received = source.bytes_received; event.bytes_sent = source.bytes_sent;
        event.allowed = source.allowed; result.push_back(std::move(event));
    }
    return result;
}

void clearAuditEvents() { rtipc_audit::clear(); }

void disableRemoteAccess() noexcept {
    rtipc_session::disconnectAll();
    rtipc_transport::stopTls();
}

RemoteStatus remoteStatus() {
    const auto source = rtipc_transport::tlsStatus();
    RemoteStatus result;
    result.running = source.running; result.bind_address = source.bind_address;
    result.port = source.port; result.certificate_path = source.certificate_path;
    result.certificate_sha256 = source.certificate_sha256;
    result.certificate_not_after = source.certificate_not_after;
    result.subject_alt_names = source.subject_alt_names;
    return result;
}

} // namespace rtipc
