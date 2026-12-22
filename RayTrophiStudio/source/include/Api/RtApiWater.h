#pragma once

#include "Api/RtApiResult.h"
#include "Vec3.h"
#include "json.hpp"

#include <cstdint>
#include <string>

// Canonical Water V4 scripting & IPC facade.
// UI, Python (rt.water.*), and IPC (water.*) all call these functions over
// the same Water::WaterWorld instance so behavior and validation stay identical.
namespace rtapi {

// Status, cascade configuration, time mode, layout version, and body count.
Result waterStatus(nlohmann::json& out);

// List all Water V4 bodies.
Result waterList(nlohmann::json& out);

// Fetch a single body by numeric id or name.
Result waterGet(const nlohmann::json& params, nlohmann::json& out);

// Create a new Ocean, Lake, River, or Volume body. out: {"body": {...}}
Result waterCreate(const nlohmann::json& spec, nlohmann::json& out);

// Patch an existing body by id (or name). out: {"body": {...}}
Result waterUpdate(const nlohmann::json& params, nlohmann::json& out);

// Remove a body by id (or name). out: {"removed_id": id}
Result waterRemove(const nlohmann::json& params, nlohmann::json& out);

// Apply a preset to an existing body. out: {"body": {...}}
Result waterSetPreset(const nlohmann::json& params, nlohmann::json& out);

// Configure cascade slice count, base scale, resolution, and quality tier.
Result waterSetCascade(const nlohmann::json& params, nlohmann::json& out);

// Set double-precision simulation time and/or time mode (realtime/timeline/static).
Result waterSetTime(const nlohmann::json& params, nlohmann::json& out);

// Query water elevation, wave height, depth, normal, flow velocity, foam, and submersion.
Result waterQuery(const Vec3& worldPos,
                  uint64_t expectedLayoutVersion,
                  bool includeWaves,
                  bool respectClipVolumes,
                  nlohmann::json& out);

// Many points in one call against one wave-set snapshot (buoyancy hulls,
// agents). params: points [[x,y,z],...] (<= 4096), include_waves,
// respect_clip_volumes, expected_layout_version. Result is column arrays.
Result waterQueryBatch(const nlohmann::json& params, nlohmann::json& out);

// Compute snapped cascade slices, active/culled counts, and GPU body packing stats.
Result waterCascadeInfo(const Vec3& cameraPos, nlohmann::json& out);

// W4b dynamic waves. add_wake: a scripted body {position [x, z] | [x, y, z],
// radius_m 0.5, depth_m 0.3, velocity [vx, vz] 0, duration_s 0.5, ramp_s
// 0.15}: it plunges to depth_m over ramp_s, moves at velocity and is removed
// after duration_s of water time. Returns its id.
Result waterAddWake(const nlohmann::json& params, nlohmann::json& out);

// W4b: what the dynamic wave field did (steps, sources, window, rain). {"arm":
// true} asks the next recorded frame to copy the field back; "probe" carries
// the latest copy (serial, max |h|, foam) and {"points": [[x, z], ...]} samples it.
Result waterDynamicStatus(const nlohmann::json& params, nlohmann::json& out);

// W4a shore field: what was baked from the scene (grid, region, land/water
// nodes, meshes and triangles read, timing, why there is none).
// {"points": [[x, z], ...]} also samples the field there:
// depth (m), signed distance to the waterline (m, < 0 over water), shore normal.
Result waterShoreStatus(const nlohmann::json& params, nlohmann::json& out);

// Re-bake the shore field from the scene now (main thread) and report it like
// water.shore_status. The frame loop also re-bakes on its own when the static
// scene or the primary ocean/lake changes, after a short quiet period.
Result waterRebuildShore(nlohmann::json& out);

// W6a river flow: per river ({"id"|"name"} = one, else all) the field baked
// from its bed and rocks: grid, wall nodes, free-standing obstacles, dammed
// sections, top speed, pile-up, meshes / scattered rocks / terrains read,
// solver residual and timing. {"points": [[x, z], ...]} samples what the
// ribbon shader and the physics query read there.
Result waterRiverFlow(const nlohmann::json& params, nlohmann::json& out);

// Re-bake every river's flow from the scene now (main thread) and report it
// like water.river_flow. The frame loop also re-bakes on its own when a river
// or the static scene changes.
Result waterRebuildRiverFlow(nlohmann::json& out);

// W6d: one step of editing a river: {"op": "state" | "select" | "set" |
// "insert" | "append" | "remove" | "reverse", "id"|"name" (default: the selected
// river), "point", ...}. The viewport handles and the panel call this too.
// "undo": false leaves out the undo step (a drag records one at its end).
Result waterRiverEdit(const nlohmann::json& params, nlohmann::json& out);
// For such a drag: the points before it, and the undo step after it.
nlohmann::json waterRiverPointsJson(uint64_t bodyId);
void recordWaterRiverEdit(uint64_t bodyId, const std::string& label, const nlohmann::json& before);

// GPU wave-buffer probe. {"arm": true[, "id"|"name"]} asks the next recorded
// viewport frame to copy the FFT layers of that body's wave set (default set 0);
// reading with "points": [[x, z], ...] also compares the CPU wave query with the
// GPU buffer at those points (W1 acceptance); without "arm" returns the latest completed probe:
// measured 4 sigma(h) per cascade vs the spectrum's expectation, foam cover,
// and an FNV-1a hash (same water time -> same hash). Needs the raster viewport
// to draw frames; poll until "valid" and "serial" == the armed request.
Result waterWaveProbe(const nlohmann::json& params, nlohmann::json& out);

// W3a: the ocean/lake surface the Vulkan path tracer built. Bodies with an RT
// grid BLAS in the current TLAS, the ones skipped (more than 4, or not
// ocean/lake), grid size, whether the RT device's wave textures are live (not
// the 1x1 fallback) and whether the displacement shader loaded, prepass and
// out-of-band TLAS rebuild counters, the water time of the last prepass and
// the last issue. Written by the RT render loop: all zero until Rendered mode
// or render.start has drawn a frame with water.
Result waterRtStatus(nlohmann::json& out);

// Import legacy RTP v3 water/river records into Water V4 without altering legacy state.
Result waterImportLegacy(const nlohmann::json& legacyWaterArray,
                         const nlohmann::json& legacyRiversObject,
                         nlohmann::json& out);

} // namespace rtapi
