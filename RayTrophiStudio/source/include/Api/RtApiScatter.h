#pragma once
/*
* RtApiScatter.h - rtapi facade, scatter and foliage.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "Viewport/FoliageWindStats.h"
#include "Vec3.h"

#include <optional>
#include <string>
#include <vector>

namespace rtapi {

// ---------------------------------------------------------------------------
// Scatter & Foliage System (Faz 5.2c). Allows managing scatter layers/groups,
// adding/removing source meshes, configuring density/slope/height rules,
// procedural surface filling, and manual instance positioning.
// ---------------------------------------------------------------------------
struct ScatterSourceInfo {
    std::string name;
    float weight = 1.0f;
    float scale_min = 0.8f;
    float scale_max = 1.2f;
    float rotation_random_y = 360.0f;
    bool align_to_normal = true;
};

struct ScatterGroupInfo {
    int id = -1;
    std::string name;
    std::string target_type; // "mesh" or "terrain"
    std::string target_node_name;
    size_t instance_count = 0;
    size_t triangle_count = 0;
    std::vector<ScatterSourceInfo> sources;

    // Placement masks, reported so a caller can VERIFY what it set. A setter
    // with no readback cannot be tested: the call returns success whether or
    // not the name it wrote resolves to a field that exists.
    //
    // The two roles are deliberately asymmetric and must not be collapsed:
    //   density_mask   INCLUDE, probabilistic — the value is a placement
    //                  probability, so 0.3 thins a stand rather than cutting it.
    //   exclusion_mask EXCLUDE, hard threshold — value >= exclusion_threshold
    //                  forbids placement outright (water, roads, rock faces).
    // Empty name = that mask is off. Names are terrain analysis fields; see
    // listTerrainAnalysisFields() for what a given terrain actually carries.
    std::string density_mask;
    std::string exclusion_mask;
    float exclusion_threshold = 0.5f;   // shared by exclusion_mask AND splat_exclude_channel
    std::string scale_mask;
    float scale_mask_influence = 1.0f;  // 0 = scale mask ignored, 1 = scale follows it fully
    int splat_include_channel = -1;     // -1 = off, 0..3 = splat map RGBA
    int splat_exclude_channel = -1;
    std::string rayfusion_as_mode = "auto"; // "auto" | "include" | "exclude"
};

// Every field optional: absent leaves the authored value alone. Replaces a
// positional pointer list that had grown to nine arguments and still could not
// reach the exclusion mask at all.
struct ScatterGroupSettingsPatch {
    std::optional<int> target_count;
    std::optional<int> seed;
    std::optional<float> min_distance;
    std::optional<float> slope_max;
    std::optional<float> height_min;
    std::optional<float> height_max;
    std::optional<std::string> density_mask;
    std::optional<std::string> exclusion_mask;
    std::optional<float> exclusion_threshold;
    std::optional<std::string> scale_mask;
    std::optional<float> scale_mask_influence;
    std::optional<int> splat_include_channel;
    std::optional<int> splat_exclude_channel;
    std::optional<std::string> rayfusion_as_mode; // "auto" | "include" | "exclude"
};

struct FoliageAssetInfo {
    std::string name;
    std::string category;
    std::string relative_path;
};

Result listFoliageAssets(std::vector<FoliageAssetInfo>& out_assets);
/// height_m: mean plant height in metres, 0 = the size the asset was authored at,
/// negative = guess from the group name (forest 8 m, grass 0.35 m, otherwise 1 m).
/// ground_tilt: 0 = stands upright (trees), 1 = lies on the slope (logs, rocks).
Result addLibraryScatterSource(const std::string& group_id_or_name, const std::string& relative_path,
                               float height_m = -1.0f, float height_variation = 0.15f,
                               float ground_tilt = 0.0f);

Result listScatterGroups(std::vector<ScatterGroupInfo>& out_groups);
Result createScatterGroup(const std::string& name, const std::string& target_node_name,
                           const std::string& target_type, ScatterGroupInfo& out_info);
Result deleteScatterGroup(const std::string& group_id_or_name);
Result clearScatterGroup(const std::string& group_id_or_name);
Result addScatterSource(const std::string& group_id_or_name, const std::string& mesh_name,
                        float weight = 1.0f, float scale_min = 0.8f, float scale_max = 1.2f,
                        float rotation_y = 360.0f, bool align_to_normal = true);
Result removeScatterSource(const std::string& group_id_or_name, int source_index = 0);
Result setScatterGroupSettings(const std::string& group_id_or_name,
                               const ScatterGroupSettingsPatch& patch);
Result fillScatterGroup(const std::string& group_id_or_name, int& out_spawned);
Result addScatterInstance(const std::string& group_id_or_name, Vec3 pos, Vec3 rot, Vec3 scale, int source_index = 0);

// Foliage wind (Faz 2; implemented in RtApiAtmosphere.cpp). With
// inherit_atmosphere the direction follows world.set_climate's wind and
// speed/strength are the group's RESPONSE at reference_wind_mps: sway speed
// x v/v_ref, bend x (v/v_ref)^2. effective_* is what the animation runs with.
struct ScatterWindInfo {
    bool enabled = false;
    bool inherit_atmosphere = false;
    std::string wind_source = "local";   // "atmosphere" | "local"
    float speed = 1.0f;
    float strength = 0.1f;
    float turbulence = 1.5f;
    float wave_size = 50.0f;
    Vec3 direction = Vec3(1, 0, 0);
    float reference_wind_mps = 5.0f;
    float effective_speed = 1.0f;
    float effective_strength = 0.1f;
    Vec3 effective_direction = Vec3(1, 0, 0);
    // Wind LOD: beyond lod_distance (+ lod_fade band) or under
    // lod_min_screen_size of screen height, plants settle to rest and stop
    // being rewritten. 0 disables the respective gate.
    float lod_distance = 35.0f;
    float lod_fade = 10.0f;
    float lod_min_screen_size = 0.01f;
    // Hierarchical GPU wind response of bushes/trees (1 = tuned default):
    // trunk bend, branch bend, leaf flutter, sway frequency.
    float trunk_bend = 1.0f;
    float branch_bend = 1.0f;
    float leaf_flutter = 1.0f;
    float sway_frequency = 1.0f;
    // Local (point/spot/area) light shadow cache policy: "auto" | "rigid" |
    // "static". Always the RESOLVED value; _source says whether it was
    // authored or is the wind default (wind foliage -> rigid, else auto).
    std::string local_shadow_invalidation = "auto";
    std::string local_shadow_invalidation_source = "default";   // "default" | "authored"
};
struct ScatterWindPatch {
    std::optional<std::string> local_shadow_invalidation;  // "auto" | "rigid" | "static"
    std::optional<float> lod_distance;          // m, >= 0
    std::optional<float> lod_fade;              // m, >= 0
    std::optional<float> lod_min_screen_size;   // fraction of screen height, 0..1
    std::optional<float> trunk_bend;            // 0..5
    std::optional<float> branch_bend;           // 0..5
    std::optional<float> leaf_flutter;          // 0..5
    std::optional<float> sway_frequency;        // 0.1..5
    std::optional<bool> enabled;
    std::optional<bool> inherit_atmosphere;
    std::optional<float> speed;
    std::optional<float> strength;
    std::optional<float> turbulence;
    std::optional<float> wave_size;
    std::optional<Vec3> direction;        // horizontal part is used, normalized
};
Result getScatterWind(const std::string& group_id_or_name, ScatterWindInfo& out);

// Ocean / lake wind (Faz 2). `surface` is a numeric id or the surface name.
// With inherit_atmosphere the ocean's wind is the climate's; effective_* is
// what the water shader receives (speed floored at 0.1 m/s), direction in
// degrees (0 = +X, 90 = +Z). Rivers have no wind: their flow is authored.
struct WaterWindInfo {
    std::string surface;
    std::string type;                  // plane | river | custom | lake
    bool inherit_atmosphere = false;
    std::string wind_source = "local"; // "atmosphere" | "local"
    float speed_mps = 10.0f;           // authored
    float direction_degrees = 0.0f;    // authored
    float effective_speed_mps = 10.0f;
    float effective_direction_degrees = 0.0f;
};
struct WaterWindPatch {
    std::optional<bool> inherit_atmosphere;
    std::optional<float> speed_mps;
    std::optional<float> direction_degrees;
};
Result getWaterWind(const std::string& surface, WaterWindInfo& out);

// Clouds (Faz 3; RtApiClouds.cpp). JSON in/out; the schema is
// atmosphere::cloudsToJson. get adds read-only context (time_seconds,
// wind_offset_m, revision, any_enabled, presets). set takes a PARTIAL patch:
// objects merge, `layers` merges element-wise; invalid values are rejected,
// never clamped.
// Weather derived from the climate (docs/dev/ATMOSPHERE_WEATHER.md §2):
// {climate, derived: {cloud_base_m, cloud_type, precipitation_mm_h, ...},
//  derive_from_climate}. Read-only; inputs are world.set_climate
// (instability) and world.set_clouds (derive_from_climate).
Result getWeatherJson(std::string& out_json);
Result getCloudsJson(std::string& out_json);
// One-shot lightning strike (RtApiClouds.cpp). Lightning is time-driven by
// lightning.rate_per_minute; this adds ONE flash that starts at the current
// cloud time and flows through the same producer (bolt, lit base, attachment).
// Needs lightning.enabled, storms.enabled, a cloud layer and a live storm
// cell, else fails with the missing prerequisite; rate_per_minute 0 is fine.
// position (x, z used): aimed ground strike, hosted by the nearest cell; unset:
// the system picks a cell by its lightning weight. intensity multiplies
// lightning.intensity. The flash is visible while the cloud clock advances.
struct LightningStrikeRequest {
    bool has_position = false;
    Vec3 position;
    float intensity = 1.0f;
};
struct LightningStrikeInfo {
    int lane = -1;
    double onset_s = 0.0;
    float duration_s = 0.0f;   // nominal; each flash scales it 0.65..1.35
    bool aimed = false;
};
Result triggerLightning(const LightningStrikeRequest& request, LightningStrikeInfo& out);
Result setCloudsJson(const std::string& patch_json);
Result applyCloudPreset(const std::string& name);
// Per-backend cloud resource counters (JSON): textures built, generations,
// sample dispatches. `renderer` says which renderer draws the picture.
Result cloudStatsJson(std::string& out_json);
// Measures the SAME density function the renderers use, on the GPU.
// Request: {"mode":"density"|"transmittance"|"base_density",
//           "points":[[x,y,z],...] | "segments":[[[a],[b]],...],
//           "steps":256, "backend":"render"|"viewport"}
// Reply: {"values":[...]} -- 1/m for density, 0..1 for transmittance.
// Also "precipitation" (mm/h), "precipitation_form", "volume_sdf", and
// "near_precip": reply {"points":[{rate_mm_h, dominant_form, forms, ...}]},
// the state near_precip.glsl draws the near-camera drops from.
Result sampleCloudsJson(const std::string& request_json, std::string& out_json);
// Local weather (docs/dev/ATMOSPHERE_LOCAL_WINDS_FOG.md §2-4) at points.
// Request: {"points":[[x,y,z],...]}. Reply: {"points":[{suitability:{value,
// orographic, lee, ridge, heating, terrain}, recent_rain, rain_now, ground_y,
// local_mean_y, on_terrain, in_fog_map, fog:{radiation_per_m, radiation_top_y,
// mist_per_m, mist_top_y}, extinction_per_m (at the point's y)}],
// time_quantum_s}. The fog values come from the published map the froxel
// draws: the answer is the picture.
Result sampleWeatherLocalJson(const std::string& request_json, std::string& out_json);
// The published local weather: fog map (placement, revision, drivers,
// max extinction, fogged fraction), terrain field, and per backend the
// revision of the fog texels on the GPU and the upload count.
Result localWeatherStatsJson(std::string& out_json);
Result setWaterWind(const std::string& surface, const WaterWindPatch& patch);
Result setScatterWind(const std::string& group_id_or_name, const ScatterWindPatch& patch);

// Hierarchical GPU foliage wind (raster viewport, Vulkan). The bake report of
// every wind scatter source (trunk / branch / leaf split, branch count, mode)
// plus table sizes. Empty sources until the raster scene was built once.
Result getScatterWindHierarchy(Backend::FoliageWindStats& out);
// Plant spring readback. Arms a GPU copy of `count` plants starting at the
// plant of (group, instance) -- or at `plant_first` when group is empty --
// and returns the LAST completed readback (one or two frames old): call,
// let a frame pass, call again. count 0 only reads.
struct ScatterWindProbeResult {
    bool armed = false;
    uint32_t armed_first = 0;
    uint32_t armed_count = 0;
    std::vector<Backend::FoliageWindProbe> samples;
};
Result probeScatterWind(const std::string& group_id_or_name, int instance, int plant_first,
                        int count, ScatterWindProbeResult& out);

// Scatter LOD chain (include/Viewport/ScatterLod.h, docs/dev/SCATTER_LOD_SHADOW_POLICY.md).
// Thresholds are projected bounding-sphere DIAMETERS in pixels of the viewport
// height: below lod1_px an instance draws the thinned LOD1, below lod2_px LOD2,
// below proxy_px the cross-ribbon card. 0 disables a level. mode "auto" uses
// the built-in defaults (proxy card only for wind foliage), "custom" the
// authored values, "off" the source mesh everywhere. The effective_* values
// are what the GPU applies. Keep fractions are baked into the LOD meshes:
// changing them rebuilds the raster geometry.
struct ScatterLodInfo {
    std::string built_meshes_json = "[]";
    std::string mode = "auto";      // stored mode
    bool foliage = false;           // wind-animated, non-transient (proxy card allowed in auto)
    float lod1_px = 0.0f, lod2_px = 0.0f, proxy_px = 0.0f, cull_px = 0.0f;  // authored (custom)
    float lod1_keep = 0.0f, lod2_keep = 0.0f;                                // authored (custom)
    bool effective_enabled = false;
    float effective_lod1_px = 0.0f, effective_lod2_px = 0.0f;
    float effective_proxy_px = 0.0f, effective_cull_px = 0.0f;
    float effective_lod1_keep = 0.0f, effective_lod2_keep = 0.0f;
};
struct ScatterLodPatch {
    std::optional<std::string> mode;  // "auto" | "custom" | "off"
    std::optional<float> lod1_px, lod2_px, proxy_px, cull_px;   // >= 0, <= 4096
    std::optional<float> lod1_keep, lod2_keep;                  // (0, 1)
};
Result getScatterLod(const std::string& group_id_or_name, ScatterLodInfo& out);
// group "*" applies the patch to every non-transient scatter group (A/B).
// Returns the number of groups changed in `changed`.
Result setScatterLod(const std::string& group_id_or_name, const ScatterLodPatch& patch,
                     int& changed);

// Scatter per-group shadow policy (include/Viewport/ScatterShadowPolicy.h).
struct ScatterShadowInfo {
    std::string mode = "auto";          // stored mode: auto | none | near | all
    bool foliage = false;
    float distance_m = 0.0f;            // authored
    int lod_bias = 0;                   // authored [0..2]
    std::string effective_mode = "all"; // resolved: none | near | all
    float effective_distance_m = 0.0f;
    int effective_lod_bias = 0;
};
struct ScatterShadowPatch {
    std::optional<std::string> mode;    // "auto" | "none" | "near" | "all"
    std::optional<float> distance_m;    // [0, 10000]
    std::optional<int> lod_bias;        // [0, 2]
};
Result getScatterShadow(const std::string& group_id_or_name, ScatterShadowInfo& out);
Result setScatterShadow(const std::string& group_id_or_name, const ScatterShadowPatch& patch,
                        int& changed);

} // namespace rtapi
