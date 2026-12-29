#pragma once
/*
* RtApiRender.h - rtapi facade, render control, volume instrumentation, path tracer settings, RT pipeline state and shading mode.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "Vec3.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace rtapi {

// ---------------------------------------------------------------------------
// Render control.
// ---------------------------------------------------------------------------
Result requestRender();       // arms the start_render trigger flag
Result resetAccumulation();   // active backend if any, else CPU accumulation

// Targeted final-render job. The call is asynchronous because the canonical
// progressive renderer advances in Main.cpp's frame loop. Poll renderStatus()
// from Python/UI, or use the CLI which waits and exits automatically.
enum class RenderJobState {
    Idle,
    Rendering,
    Completed,
    Failed,
    Cancelled
};

struct RenderJobInfo {
    RenderJobState state = RenderJobState::Idle;
    std::string output_path;
    std::string error;
    int current_samples = 0;
    int target_samples = 0;
    float progress = 0.0f;
};

Result renderFrame(const std::string& output_path, int spp);
RenderJobInfo renderStatus();
Result cancelRender();

// Multi-frame sequence render (CLI --frames / Python rt.render.start_sequence).
// Frames [start_frame, end_frame] inclusive are rendered with spp samples each
// and saved to output_dir/frame_NNNN.png using the same g_seq_save_active state
// machine as the UI viewport-driven sequence export. The call is asynchronous;
// the main loop drives frame accumulation and file writes, then sets quit on CLI.
struct SequenceJobInfo {
    bool active = false;
    int current_frame = 0;
    int start_frame = 0;
    int end_frame = 0;
    float frame_progress = 0.0f;  // 0..1 progress of the current frame
    float total_progress = 0.0f;  // 0..1 overall sequence progress
    std::string output_dir;
    std::string error;
};
Result renderSequence(const std::string& output_dir, int spp,
                      int start_frame, int end_frame);
SequenceJobInfo sequenceStatus();
Result cancelSequence();

// Main-loop bridge: output is saved only after the normal render + denoise +
// tonemap/stylize display pipeline has produced the final SDL surface.
bool renderOutputPending();
std::string renderOutputPath();
void completeRenderOutput(bool ok, const std::string& error = {});
// ---------------------------------------------------------------------------
// Vulkan volume instrumentation (render.volume_stats / render.volume_counters).
//
// ★ These counters existed for a long time but reached only the Volume
// Performance panel, so diagnosing a volume cost or a missing-surface report
// meant asking a human to read numbers off a panel and type them back. That is
// the one manual step that stops a render regression from being reproducible.
//
// The counters are OPT-IN: GPU atomics cost a little, so leaving them on
// contaminates frame-time measurements. Enable, render some frames, read, then
// disable. Counters accumulate until reset.
//
// ★★ Zeroes need care. `volume_rays == 0` means no ray entered a volume at all
// (wrong camera, wrong frame, or the domain is not in the TLAS) — it does NOT
// mean the volume is cheap. And `solid_probe_runs == 0` with rays > 0 means the
// gate suppressed every probe, which is a different failure from a probe that
// ran and found nothing (`hits == 0`). Report both, never just their sum.
struct VolumeInstrumentationInfo {
    bool     available = false;   // false = no Vulkan backend active
    bool     enabled = false;
    uint32_t volume_rays = 0;
    uint32_t density_samples = 0;
    uint32_t shadow_density_samples = 0;
    uint32_t empty_segments_skipped = 0;
    uint32_t topology_segments_skipped = 0;
    uint32_t majorant_segments_skipped = 0;
    uint32_t majorant_queries = 0;
    uint32_t majorant_available_queries = 0;
    uint32_t extinction_terminations = 0;
    uint32_t step_budget_exhausted = 0;
    uint32_t completed_intervals = 0;
    uint32_t temporal_accepted = 0;
    uint32_t temporal_rejected = 0;
    uint32_t solid_probe_runs = 0;
    uint32_t solid_probe_hits = 0;
    uint32_t gas_handoffs = 0;
    uint32_t layered_handoffs = 0;
    uint32_t arbiter_rejects = 0;
    uint32_t teleports = 0;
    uint32_t arbiter_candidates = 0;
    uint32_t arbiter_gate_open = 0;
    uint32_t arbiter_no_box = 0;
    uint32_t arbiter_empty_range = 0;
    uint32_t arbiter_no_crossing = 0;
    // Normalized pixel region the counters were restricted to ([min, max)).
    float region_min_x = 0.0f, region_min_y = 0.0f;
    float region_max_x = 1.0f, region_max_y = 1.0f;
    // ★★ Path budget accounting (raygen). A surface whose paths die on the
    // bounce cap renders black exactly like an unlit one; paths_bounce_capped /
    // paths_traced is the fraction that ran out of budget still scattering.
    // paths_pass_capped means the FREE passes (transparent/handoff, cap
    // maxBounces + 32) ran out first. charged_* partition every bounce spent;
    // medium_passes counts straight gas/fog continuations, which are FREE
    // (inside free_passes): ~1 per box crossed is healthy, many per path is
    // short-hop re-entry.
    uint32_t paths_traced = 0;
    uint32_t paths_bounce_capped = 0;
    uint32_t paths_pass_capped = 0;
    uint32_t charged_specular = 0;
    uint32_t charged_diffuse = 0;
    uint32_t charged_transmission = 0;
    uint32_t charged_other = 0;
    uint32_t free_passes = 0;
    uint32_t medium_passes = 0;
    // The arbiter began inside a liquid (a refracted ray looking for the exit)
    // and whether it found that exit.
    uint32_t arbiter_started_inside = 0;
    uint32_t arbiter_inside_found = 0;
    // Random walk cost split: events, and the traces an event makes (solid
    // probe after each flight; geometry shadow ray per NEE unless the
    // in-volume transmittance was ~0, counted as skipped).
    uint32_t walk_paths = 0;
    uint32_t walk_events = 0;
    uint32_t walk_probe_traces = 0;
    uint32_t walk_shadow_traces = 0;
    uint32_t walk_shadow_skipped = 0;
    uint32_t walk_event_capped = 0;
    uint32_t sdf_main_samples = 0;
    uint32_t sdf_main_queries = 0;
    uint32_t sdf_main_skipped = 0;
    uint32_t sdf_arbiter_samples = 0;
    uint32_t sdf_arbiter_queries = 0;
    uint32_t sdf_arbiter_skipped = 0;
    // Volume light cache (render.volume_light_cache). Read hits WITH misses:
    // on a static frame misses must fall toward zero after the first samples.
    uint32_t light_cache_hits = 0;
    uint32_t light_cache_misses = 0;
    uint32_t light_cache_fills = 0;
    uint32_t light_cache_fill_samples = 0;
    // Camera vs secondary split of volume_rays / density_samples /
    // shadow_density_samples (docs/dev/RT_GAS_SECONDARY_MARCH.md). Each class
    // is counted on its own: camera + secondary < total means a closest-hit
    // never classified its trace.
    uint32_t camera_volume_rays = 0;
    uint32_t camera_density_samples = 0;
    uint32_t camera_shadow_density_samples = 0;
    uint32_t secondary_volume_rays = 0;
    uint32_t secondary_density_samples = 0;
    uint32_t secondary_shadow_density_samples = 0;
    // Bounce rays that crossed a box on the radiance cache vs. fell back to the
    // full march (a vertex was missing). Fallbacks should fall toward zero on a
    // static frame.
    uint32_t radiance_cache_marches = 0;
    uint32_t radiance_cache_fallbacks = 0;
    // Per-device breakdown behind the summed numbers above. Diagnostic for the
    // instrument itself: a region that is written before a render and reads
    // back as 0,0,1,1 after it is visible here as WHICH device lost it.
    struct DeviceRow {
        std::string role;          // "render" (g_backend) | "viewport" | "active"
        bool enabled = false;
        float region[4] = {0.0f, 0.0f, 1.0f, 1.0f};
        uint32_t paths_traced = 0;
        uint32_t volume_rays = 0;
    };
    std::vector<DeviceRow> devices;
};
VolumeInstrumentationInfo volumeStats();
// Also zeroes the counters. `region` is a normalized [x0, y0, x1, y1] pixel
// rectangle; counters count only launches inside it (default: whole image).
Result setVolumeInstrumentation(bool enabled,
                                const std::array<float, 4>& region = {0.0f, 0.0f, 1.0f, 1.0f});
// ---------------------------------------------------------------------------
// Vulkan RT volume light cache (render.volume_light_cache /
// render.set_volume_light_cache). docs/dev/VOLUME_LIGHT_CACHE.md.
//
// Per-cell density integral toward each cached light, filled lazily by the
// volume closest-hit and read by in-scatter and by surface shadows through gas.
// Always on (accepted 2026-10-25); max_cells is process state and is NOT saved
// with the project.
//
// ★ "Turning it off" for a comparison is not an option any more: a miss
// already runs the old march, so a broken cache shows as misses in
// render.volume_stats, never as a different image path to toggle.
//
// ★ `slots[].bytes == 0` means that slot is not cached
// (inactive, or the backend has not published a TLAS yet) - it is not "free".
struct VolumeLightCacheSlotInfo {
    int      slot = -1;
    int      dims[3] = {0, 0, 0};
    uint64_t bytes = 0;
    bool     keyed = false;        // header carries a non-zero volume key
};
struct VolumeLightCacheInfo {
    bool     available = false;    // false = no Vulkan RT backend
    int      max_cells = 64;
    uint64_t buffer_bytes = 0;     // allocated on the RT device (0 = none yet)
    uint64_t used_bytes = 0;
    uint32_t channels = 0;
    uint64_t header_publishes = 0; // header uploads since start (proves refresh)
    std::vector<VolumeLightCacheSlotInfo> slots;
};
VolumeLightCacheInfo volumeLightCache();
// max_cells is the longest-axis cell count and must be in [8, 256]; a value
// outside that range is rejected, not clamped. A change refills every cell.
Result setVolumeLightCache(int max_cells);
// ---------------------------------------------------------------------------
// Vulkan RT gas march LOD (render.volume_march_lod /
// render.set_volume_march_lod). docs/dev/RT_GAS_SECONDARY_MARCH.md §8.
//
// The straight gas march evaluates in-scatter every `*_light_stride` density
// samples and holds it in between; density and transmittance stay per sample.
// Off the camera segment (bounce >= 1) the density step is also scaled and
// capped. Random-walk, fog-mixture and SurfaceSDF marches are unaffected.
// Process state, NOT saved with the project.
//
// secondary_radiance_cache: bounce rays cross the box on cell-sized lookups of
// a per-vertex density + source-radiance cache (isotropic phase, no area
// lights) instead of the full march; a missing vertex falls back to the march.
//
// ★ 1 / 1 / 1 / 0 with the radiance cache off is the exact march before this
// setting existed - use it as the reference image, not a separate code path.
struct VolumeMarchLodInfo {
    int camera_light_stride = 1;     // 1..16 (2 banded shadowed gas, no gain)
    int secondary_light_stride = 4;  // 1..16
    int secondary_step_scale = 2;    // 1..16
    int secondary_max_steps = 128;   // 0 (authored budget) or 4..511
    int camera_max_steps = 64;       // 0 (authored budget) or 4..511
    bool secondary_radiance_cache = true;
};
VolumeMarchLodInfo volumeMarchLod();
// Out-of-range values are rejected, not clamped. Resets accumulation.
Result setVolumeMarchLod(const VolumeMarchLodInfo& lod);
// ---------------------------------------------------------------------------
// Path tracer budget + Debug Visualizer (render.get_settings / set_settings).
//
// ★ These were panel-only. A black surface caused by paths dying on the bounce
// cap could only be diagnosed by a human dragging "Total Bounces" and reading
// the "Bounce Count" view; an agent could see the black but not test the cause.
// Writes go to the same RenderSettings the panel edits; the main loop's change
// detection resets accumulation, exactly as for a panel edit.
struct RenderBudgetInfo {
    int max_bounces = 0;          // AUTHORED budget (what the panel shows)
    int diffuse_bounces = 0;
    int transmission_bounces = 0;
    int rr_start_bounce = 3;      // first bounce Russian roulette may end a path (Vulkan RT)
    int debug_view = 0;           // 0 = off, 6 = Bounce Count, 15 = Acoustic Surface; see globals.h
    std::string debug_view_name;
    // What the backend is told to trace right now: equals the authored budget
    // unless the motion profile is active. Reported separately so a reader
    // never mistakes the motion budget for the authored one.
    bool motion_profile_active = false;
    int effective_max_bounces = 0;
    int effective_diffuse_bounces = 0;
    int effective_transmission_bounces = 0;
};
RenderBudgetInfo renderBudget();
// Unset optionals are left alone. diffuse/transmission are clamped to
// [1, max_bounces] the same way the panel clamps them. rr_start_bounce in
// [1, 64]; a change resets accumulation.
Result setRenderBudget(std::optional<int> max_bounces,
                       std::optional<int> diffuse_bounces,
                       std::optional<int> transmission_bounces,
                       std::optional<int> debug_view,
                       std::optional<int> rr_start_bounce = std::nullopt);

// Motion bounce profile (render.get_motion_profile / set_motion_profile).
// While the camera pose changes, and for settle_ms after, the backend traces
// with these budgets; the authored budget is never overwritten. Measured
// 2026-10-26 (interior, 1680x945): 10/4/8 = 96 ms/sample, 2/2/2 = 31 ms.
struct MotionProfileInfo {
    bool enabled = false;
    int max_bounces = 2;           // 1..64
    int diffuse_bounces = 2;       // clamped to [1, max_bounces]
    int transmission_bounces = 2;  // clamped to [1, max_bounces]
    int settle_ms = 150;           // 0..5000
    bool active = false;           // read-only: profile budget in use right now
};
MotionProfileInfo motionProfile();
// Out-of-range values are rejected, not clamped (sub-budgets are clamped to
// max_bounces like the panel). Saved with the project.
Result setMotionProfile(std::optional<bool> enabled,
                        std::optional<int> max_bounces,
                        std::optional<int> diffuse_bounces,
                        std::optional<int> transmission_bounces,
                        std::optional<int> settle_ms);
// ---------------------------------------------------------------------------
// Per-backend volume TABLE state (render.volume_tables).
//
// ★★★★★ This exists because of a bug that had no symptom other than absence.
// The process runs up to TWO Vulkan devices — the render backend and the
// dedicated raster viewport backend (g_viewport_backend) — and the volume SSBO
// is per DEVICE. The volume packet was published to the render backend only, so
// the viewport adapter's table stayed empty forever: every realtime volume
// consumer (gas march, SurfaceSDF, the material-preview branch) gates on
// `m_volumeCount > 0` and refused silently, on every scene, with no warning.
//
// `volumeStats()` above could not see this: it reports what the SHADER counted,
// and a pass that was never recorded counts nothing — the same zero a scene with
// no volumes produces. This reports what was PUBLISHED, per consumer, which is
// the value that separates the two.
//
// ★ `sim_device_is_this_backends` matters for the same reason: live dense-gas
// grids are raw buffer device addresses owned by the simulation compute context,
// and an address is only meaningful on the device that made it. A backend with
// instance_count > 0 and sim_device_is_this_backends == false renders baked VDB
// and SurfaceSDF correctly but shows live gas frozen at its last host NanoVDB
// grid — a known consequence, not a fault.
struct VolumeTableInfo {
    std::string role;                        // "render" | "viewport"
    bool        is_vulkan = false;           // false: nothing below is meaningful
    uint32_t    instance_count = 0;          // VulkanDevice::m_volumeCount
    bool        buffer_allocated = false;    // the binding-9/20 SSBO exists
    bool        sim_device_is_this_backends = false;
    // How many live dense-gas grids this backend copied into its OWN device
    // memory because it cannot dereference the simulation's addresses. Expected
    // 0 on the backend that owns the sim device, and >= 1 on the other one when
    // a live gas domain is present. A backend with
    // sim_device_is_this_backends == false, a gas domain in the scene, and 0
    // here will draw NO gas — that combination is the whole failure, stated as
    // three numbers instead of as an empty screen.
    uint32_t    dense_gas_mirror_buffers = 0;
};
struct VolumeTablesInfo {
    bool available = false;                  // false = no Vulkan backend at all
    std::vector<VolumeTableInfo> backends;
};
VolumeTablesInfo volumeTables();

// TLAS instance preparation per Vulkan backend role (render.instance_stats).
// Until 2026-10-22 these numbers existed only in the Volume Performance panel.
// instance_count is the TLAS size the last build/update saw; the procedural
// sphere cloud is ONE of those instances, its primitives are sphere_records.
struct InstancePreparationRow {
    std::string role;                  // "render" | "viewport"
    bool is_vulkan = false;
    bool gpu_path_available = false;
    bool gpu_path_used_last_frame = false;
    std::string last_path;             // idle_or_cpu | gpu_build | gpu_update | gpu_raster
    uint32_t instance_count = 0;
    uint32_t dirty_group_count = 0;
    uint64_t upload_bytes = 0;
    double cpu_prepare_ms = 0.0;
    uint64_t gpu_dispatches = 0;
    uint64_t cpu_fallbacks = 0;
    uint64_t sphere_records = 0;
    uint32_t sphere_pool_capacity = 0;
};
struct InstancePreparationInfo {
    bool available = false;            // false = no Vulkan backend at all
    std::vector<InstancePreparationRow> backends;
};
InstancePreparationInfo instancePreparationStats();
// ---------------------------------------------------------------------------
// Per-SLOT volume table (render.volume_slots).
//
// ★★ volume_tables reports COUNTS, and a count cannot answer the questions the
// volume-identity bugs of this repo turned on: is this slot still the same
// object (stable_key), was the SSBO laid out for it (published), is its content
// live or deliberately inactive (is_active), and did a publish happen at all
// between two reads (upload_serial). A retired liquid volume that keeps its slot
// and one that is still drawn look identical as "instance_count 1".
//
// Identity test recipe: read twice around an operation; a stable_key that
// changes for the same volume name is churn, an upload_serial that does not
// move means nothing was republished.
struct VolumeSlotRow {
    int slot = -1;               // TLAS customIndex
    int stable_key = 0;
    std::string name;
    int vdb_id = -1;
    bool published = false;
    bool packet_order = false;   // no TLAS on this backend: no name/stable_key, match by vdb_id
    bool has_contents = false;
    int  is_active = 0;
    std::string source;          // "nanovdb" | "cloud" | "sdf" | "live_gas" | "other"
    int  volume_type = -1;
    bool has_density = false;
    bool has_temperature = false;
    int density_device_local = -1; // -1 unknown, 0 host heap, 1 device-local heap
    int temperature_device_local = -1;
    // Surface material resolution on this device (see the backend diag).
    float iso_material_slot = 0.0f;
    bool has_uvw = false;
    bool has_composition = false;
    int uvw_dim[3] = {0, 0, 0};
    int emission_mode = 0;
    bool color_ramp_enabled = false;
    float blackbody_intensity = 0.0f;
    float temperature_scale = 0.0f;
    float temperature_min = 0.0f;
    float temperature_max = 0.0f;
    Vec3 aabb_min = Vec3(0.0f, 0.0f, 0.0f);
    Vec3 aabb_max = Vec3(0.0f, 0.0f, 0.0f);
};
struct VolumeSlotTable {
    std::string role;            // "render" | "viewport"
    bool is_vulkan = false;
    uint64_t upload_serial = 0;
    // Raster material table size the SDF shader indexes (0 on a backend that
    // never drew a material-preview frame).
    uint32_t preview_material_count = 0;
    uint32_t instance_count = 0; // uploaded count; may differ from slots.size()
    std::vector<VolumeSlotRow> slots;
};
// The per-substance composition cell a surface shader reads at a world point,
// read back from each Vulkan device's own buffer, beside the host copy the
// producer published (render.probe_surface_composition).
struct SurfaceCompositionProbeRow {
    std::string role;            // "render" | "viewport"
    bool found = false;          // a surface slot with a composition address
    bool has_buffer = false;     // the address resolves into a buffer that device owns
    int slot = -1;
    int vdb_id = -1;
    int cell[3] = {0, 0, 0};
    float device[3] = {0, 0, 0}; // slot A, slot B (material id + 1), weight of B
    bool host_found = false;
    float host[3] = {0, 0, 0};
    uint64_t address_offset = 0; // composition address - buffer address
    uint64_t uvw_bytes = 0;      // expected offset (the residual field precedes it)
};
std::vector<SurfaceCompositionProbeRow> probeSurfaceComposition(const float world[3]);

// Scene side: which volume each grid domain currently owns.
struct DomainVolumeRow {
    std::string system;
    int domain_index = -1;
    std::string domain;
    std::string type;            // "gas" | "fluid"
    std::string render_mode;     // liquid only: "particles" | "surface" | "fog"
    int vdb_id = -1;             // SURFACE volume (gas: its only volume)
    bool has_volume = false;
    std::string volume_name;
    // Liquid FOG view, on its own volume (FluidDomainFogVolume.cpp).
    int fog_vdb_id = -1;
    bool has_fog_volume = false;
    std::string fog_volume_name;
};
struct VolumeSlotsInfo {
    bool available = false;
    std::vector<VolumeSlotTable> backends;
    std::vector<DomainVolumeRow> domains;
};
VolumeSlotsInfo volumeSlots();
// ---------------------------------------------------------------------------
// Viewport measurement.
//
// ★★★ An agent that can only SAVE a render is guessing; one that can read the
// render's DATA is measuring. Both halves of the 2026-08-16 black-band round
// were lost to this gap: every counter had to be copied out of the panel by
// hand, and one whole round was spent on a dump taken from a frame with no fire
// in it — a condition the agent could not check because it could neither drive
// the viewport nor query it.
//
// ★★ Everything here stays inside the IPC data-model rule: names, ids and
// VALUES only. Driving is a command, counters are a value struct, pixels are a
// buffer. No handle, no engine object and no core access crosses the boundary.
// See docs/dev/IPC_SECURITY_PERFORMANCE.md, "Data model boundary".
struct ViewportMeshUpdateStats {
    bool available = false;
    uint64_t raster_refits = 0;
    uint64_t raster_rebuilds = 0;
    uint64_t raster_refit_nodes = 0;
    double raster_refit_total_ms = 0.0;
    uint64_t raster_transform_batches = 0;
    uint64_t direct_rt_geometry_rebuilds = 0;
    uint64_t direct_rt_blas_refit_nodes = 0;
    uint64_t direct_rt_transform_batches = 0;
    uint64_t rigid_writeback_bake_calls = 0;
    uint64_t rigid_writeback_transform_calls = 0;
    uint64_t rigid_writeback_skipped_sleeping = 0;
};

struct ViewportStatusInfo {
    bool available = false;      // false = no backend bound yet
    std::string backend;         // "vulkan", "optix", "cpu"
    int  width = 0;
    int  height = 0;
    int  samples = 0;            // accumulated samples so far
    bool accumulation_complete = false;
    float ms_per_sample = 0.0f;
    // ★ Distinguishes "converged, so it stopped" from "never started". Reading
    // zero counters while this is false is NOT a measurement of a cheap scene;
    // it is the absence of a measurement, which is the trap volume_rays == 0
    // set on 2026-08-16.
    bool rendering_active = false;
    bool capture_enabled = false;   // is the probe buffer being filled?
    bool frame_available = false;   // has a frame been captured yet?
    // ★ WHICH viewport produced the numbers above. A probe taken in Solid mode
    // and one taken in Rendered mode are different measurements of different
    // images; reporting the counters without this field invites comparing them.
    std::string shading;            // "solid" | "material" | "rendered" | "matcap"
    ViewportMeshUpdateStats mesh_updates;
};
ViewportStatusInfo viewportStatus();
// ---------------------------------------------------------------------------
// Ray tracing pipeline build state (render.rt_pipeline_status).
//
// ★★ The first Rendered use after a shader change compiles the RT pipeline for
// minutes on a worker thread; Rendered shows a raster mode meanwhile. An agent
// reading samples == 0 in that window cannot tell "compiling" from "broken"
// without this value -- and a render.start issued then just waits.
struct RtPipelineStatusInfo {
    std::string variant;
    bool optimizing = false;
    bool available = false;        // false = the active backend builds no RT pipeline
    std::string backend;           // "vulkan", "optix", "cpu"
    std::string state;             // "none" | "compiling" | "ready" | "failed"
    bool awaiting_install = false; // compiled; installs on the next Rendered frame
    double compile_seconds = 0.0;  // running while compiling, last build's duration otherwise
    bool cache_hit_known = false;  // driver returned pipeline creation feedback
    bool cache_hit = false;        // last build served from the on-disk pipeline cache
    bool cache_loaded = false;     // a valid cache file was loaded at device creation
    uint64_t cache_loaded_bytes = 0;
    std::string cache_path;
    std::string cache_reject_reason;
    uint32_t deferred_threads = 0; // threads that joined the last build; 0 = synchronous
    uint32_t build_count = 0;
    std::string error;
    // Driver compile time per stage of the last build, in stage order;
    // seconds < 0 = no value from the driver. Stages compile in parallel.
    struct StageTime { std::string name; double seconds = -1.0; };
    std::vector<StageTime> stage_seconds;
};
RtPipelineStatusInfo rtPipelineStatus();
// ---------------------------------------------------------------------------
// Viewport shading mode.
//
// ★★★ Panel-only until 2026-08-19, and it broke agent chains in the middle: an
// agent could drive the scene, force frames and measure pixels, but could not
// say which viewport it was measuring, so "switch to Rendered and check" always
// ended in "please click the button" — exactly the manual step CLAUDE.md rule 1
// forbids. Names cross the boundary, never the panel's integer.
struct ViewportShadingInfo {
    std::string mode;                    // current mode, as a name
    int  matcap_preset = 0;              // 0..9, meaningful in matcap mode
    // ★ false = this machine has no raster viewport (no Vulkan), so "rendered"
    // is the ONLY reachable mode. Without this a caller reads a rejected
    // set_shading as a bug in its own request.
    bool interactive_available = false;
};
ViewportShadingInfo viewportShading();

} // namespace rtapi
