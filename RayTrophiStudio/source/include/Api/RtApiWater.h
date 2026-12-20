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

// Compute snapped cascade slices, active/culled counts, and GPU body packing stats.
Result waterCascadeInfo(const Vec3& cameraPos, nlohmann::json& out);

// Push a dynamic ripple/wake impulse into WaterInteractionQueue (consumed by SWE compute).
Result waterWakeImpulse(const Vec3& worldPos,
                        float radiusMeters,
                        float strength,
                        nlohmann::json& out);

// Return baked ShoreField status and pending wake/splash event counts.
Result waterShoreStatus(nlohmann::json& out);

// GPU wave-buffer probe. {"arm": true} asks the next recorded viewport frame to
// copy the FFT wave buffer; without "arm" returns the latest completed probe:
// measured 4 sigma(h) per cascade vs the spectrum's expectation, foam cover,
// and an FNV-1a hash (same water time -> same hash). Needs the raster viewport
// to draw frames; poll until "valid" and "serial" == the armed request.
Result waterWaveProbe(const nlohmann::json& params, nlohmann::json& out);

// Import legacy RTP v3 water/river records into Water V4 without altering legacy state.
Result waterImportLegacy(const nlohmann::json& legacyWaterArray,
                         const nlohmann::json& legacyRiversObject,
                         nlohmann::json& out);

} // namespace rtapi
