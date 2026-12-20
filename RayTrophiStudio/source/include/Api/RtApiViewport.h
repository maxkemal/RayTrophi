#pragma once
/*
* RtApiViewport.h - rtapi facade, raster/realtime viewport telemetry, GPU instancing, raster quality, TAA and material preview lighting.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "RayFusion/ScreenGi.h"
#include "RayFusion/Reflection.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace rtapi {

// ---------------------------------------------------------------------------
// Raster/Realtime viewport frame presentation telemetry.
//
// ★★★ Realtime yol haritasi Faz 0.5a (docs/dev/REALTIME_RENDERER_ROADMAP.md)
// viewport sunumunu seri `submit -> fence -> readback -> fence -> memcpy`
// zincirinden iki slotlu asenkron bir halkaya tasidi. Bu degisimin BASARISI
// GORUNMEZ: goruntu ayni cikar, yalnizca stall kalkar. Yani "koprü calisiyor
// mu" sorusunun tek dogru cevabi olcumdur, bakmak degil — ve bir panele bakip
// karar vermek CLAUDE.md kural 1'in yasakladigi seyin ta kendisi.
//
// ★ `available == false` bu backend'de raster frame ring HIC KURULMADI demek
// (Rendered modu, Vulkan yok, ya da henuz tek kare cizilmedi). Asagidaki butun
// sayilar o durumda YOKLUKtur, sifir olcumu degil.
struct ViewportFrameTelemetryInfo {
    bool available = false;
    // false = surucu kalici frame kaynaklarini reddetti; eski senkron yol
    // calisiyor. Kural 6: sessizce yanlis gorunme, raporla.
    bool async_present = false;
    // Capture acikken sunum bilerek senkronlanir ki bir probe AZ ONCE cizilen
    // kareyi okusun. setViewportCapture bunu kendisi acar/kapatir.
    bool synchronous_present = false;
    int  slot_count = 0;
    int  width = 0;
    int  height = 0;

    // Son kare, milisaniye.
    double frame_ms = 0.0;
    double cpu_record_ms = 0.0;
    double slot_wait_ms = 0.0;
    double submit_ms = 0.0;
    double image_readback_ms = 0.0;   // YALNIZ eski senkron yolda > 0
    double host_read_ms = 0.0;
    double present_ms = 0.0;

    // Ring kurulusundan beri sayaclar.
    uint64_t frames_submitted = 0;
    uint64_t frames_consumed = 0;
    // ★★ En onemli sayac: raster is yapildi ama sunulacak tamamlanmis slot
    // yoktu, ekrana eski pikseller gitti. Kucuk ve SABIT olmasi beklenir;
    // kare sayisiyla birlikte buyumesi halkanin kalici olarak geride
    // kaldigini soyler.
    uint64_t stale_presents = 0;
    uint64_t slot_waits = 0;      // slot yeniden kullanilmadan once beklenen kare
    uint64_t blocking_seeds = 0;  // bilerek bloke edilen kare (tohum / capture)
    uint64_t resource_drains = 0; // buffer mutasyonu icin ucustaki kareyi bosaltma
    // Toplam ve son karedeki gercek drenaj bekleme suresi (ms) ve son sebep etiketi.
    double resource_drain_wait_ms = 0.0;
    double last_frame_drain_wait_ms = 0.0;
    std::string last_drain_reason;
    // Son karede CPU golgesine yazilan instance sayisi ve bayt (matris + bound).
    uint64_t last_frame_instance_uploads = 0;
    uint64_t last_frame_instance_upload_bytes = 0;
    // Golge atlasi: son karedeki gorunum/onbellek/cizim sayaclari.
    uint64_t shadow_views_total = 0;
    uint64_t shadow_views_dirty = 0;
    uint64_t shadow_views_cached = 0;
    uint64_t shadow_draw_calls = 0;
    uint64_t shadow_triangles = 0;
    uint64_t shadow_culled_lights = 0;
    uint64_t shadow_irrelevant_lights = 0; // shadowed lights whose faces the relevance mask kept
    int present_latency_frames = 0; // 0 = bu kare, 1 = bir onceki

    // ── Geometri gonderimi ──────────────────────────────────────────────────
    // ★★★ Sunum telemetrisinin cevaplayamadigi soruyu olcer: "raster mi yavas,
    // yoksa CPU instance taramasi mi?"
    //
    // ★★ gpu_culling false + global_instance_buffer true = sahne CULLING'SIZ ve
    // PROXY'SIZ ciziliyor: her mesh'in butun instance'lari, kamera nereye
    // bakarsa baksin. Bu kombinasyon bir ARIZADIR ve ekranda DOGRU gorunur --
    // yalnizca yavastir. Tam bu yuzden olculuyor.
    bool global_instance_buffer = false;
    bool gpu_culling = false;
    // ★ Derinlik on gecisi bu karede KOSTU mu (istenen degil, UYGULANAN).
    bool depth_prepass = false;
    uint64_t total_instances = 0;
    uint64_t cull_mesh_count = 0;
    uint64_t draw_calls = 0;
    // ★ gpu_culling acikken bu sayilar GPU'dan okunur ve BIR KARE GERIDIR.
    uint64_t visible_triangles = 0;
    uint64_t full_triangles = 0;
    uint64_t proxy_triangles = 0;
    uint64_t full_instances = 0;
    uint64_t proxy_instances = 0;
    // Thinned LOD1+LOD2 levels of the scatter LOD chain; included in
    // visible_triangles.
    uint64_t lod_triangles = 0;
    uint64_t lod_instances = 0;
    uint64_t lod_culled_instances = 0;
    bool     hiz_occlusion = false;
    uint64_t occluded_instances = 0;
    // ★ Adi bilerek "target": GPU culling'de sert tavan degil, kareler arasi
    // yakinsayan bir mesafe esiginin hedefidir.
    uint64_t scatter_triangle_target = 0;

    // ── Ekran yolu (ana dongu) ─────────────────────────────────────
    // ★★★ Yukaridaki alanlar backend'in `renderProgressive` cagrisini olcer ve
    // orada BITER. Ama kare orada bitmiyor: ana dongu original_surface'i
    // display surface'e (post veya duz kopya) ve sonra SDL_Texture'a tasir.
    // 4K'da bunlarin her biri 31.6 MB'lik AYRI bir tam-kare gecistir. Backend
    // telemetrisine bakip "kare 10 ms" demek bu iki gecisi saymamaktir.
    //
    // ★★ Bu alanlar raster viewport OLMASA DA gecerlidir (Rendered modu da ayni
    // ekran yolundan geciyor), o yuzden `available` false iken de yayinlanir.
    bool     display_available = false;
    double   display_post_ms = 0.0;             // original_surface -> surface
    double   display_texture_upload_ms = 0.0;   // surface -> SDL_Texture
    double   display_loop_period_ms = 0.0;      // ana dongunun tam periyodu
    // ★ Post gercekten calisti mi, yoksa no-op tespit edilip duz kopya mi
    // yapildi? Ikisi de tam-kare maliyet, ama biri KALDIRILABILIR is.
    bool     display_post_was_noop_copy = false;
    uint64_t display_frames = 0;

    // ── Teshis: device-lost avi ─────────────────────────────────────────────
    // ★★★★ Material-preview descriptor set'i, altindaki VkImage'lari yok eden
    // bir doku purge'unden SONRA bayat yakalandi ve cizimden once yeniden
    // kuruldu. > 0 = proje acilisindaki device-lost'un kok neden sinifi
    // GORULDU. Bkz. docs/dev/BUG_VIEWPORT_DEVICE_LOST_ON_PROJECT_OPEN.md
    //
    // ★ Bu alanlar `available` false iken de anlamlidir: surucu kaybi zaten
    // ring'i olduren seydir, yani "olcum yok" dedigi an tam da okunmasi
    // gereken andir.
    uint64_t stale_descset_rebuilds = 0;
    bool     device_lost = false;
    // Solid/Matcap sphere impostor for simulation splat pools. raster_sphere_
    // groups is core state (pools currently handed to the impostor instead of
    // instanced geometry); the other three come from the viewport backend.
    // uploaded > 0 with drawn == 0 = a draw gate closed; groups > 0 with
    // uploaded == 0 = the pools hold no visible particle.
    uint64_t raster_sphere_groups = 0;
    bool     sphere_impostor_ready = false;
    uint64_t sphere_impostors_uploaded = 0;
    uint64_t sphere_impostors_drawn = 0;
};

// ★★★ Ana dongu bu olcumu her karede buraya birakir. Backend'den GELMEZ --
// backend'in gorus alani `renderProgressive` ile sinirli, ve tam olarak bu
// yuzden ekran yolunun maliyeti yillarca olculmedi.
struct DisplayPathTiming {
    double post_ms = 0.0;
    double texture_upload_ms = 0.0;
    double loop_period_ms = 0.0;
    bool   post_was_noop_copy = false;
};
void noteDisplayPathTiming(const DisplayPathTiming& t);
ViewportFrameTelemetryInfo viewportFrameTelemetry();

// `mode`: solid | material | rendered | matcap. "preview" is accepted as an
// alias for material because the panel button reads Preview.
// `matcap_preset`: 0..9, or -1 to leave it alone.
// Resets accumulation exactly like the panel buttons do — otherwise the next
// probe would measure the frame from the mode you just left.
Result setViewportShading(const std::string& mode, int matcap_preset = -1);
// ---------------------------------------------------------------------------
// Sahne yukleme kalkani (scene_ui.h'deki kural) — ACIK/KAPALI.
//
// ★★★★ Bu, bir tercih degil bir HATA AYIKLAMA anahtaridir ve varlik sebebi
// olcum: kural, device-lost'a giden tek yolu kapatti; kok nedeni arayan
// tripwire de bu yuzden asla tetiklenemez hale geldi. Kalkani kapatmadan
// "tripwire sustu, o sinif elendi" demek OLCUM YAPMADAN sonuc bildirmektir.
//
// Kapaliyken her sahne acilisi Scene Log'a bir UYARI yazar. Panele bilerek
// konmadi: arizali yolu menuden secilebilir birakmak kurali tercihe cevirirdi.
Result setSceneLoadGuard(bool enabled);
bool   sceneLoadGuard();
// ---------------------------------------------------------------------------
// Raster GPU instancing: global instance buffer + GPU culling + scatter LOD
// proxies. Measured 2026-09-08: the realtime viewport never turned this on, so
// a foliage scene submitted 45.9M triangles per frame with proxies carrying
// 30k of them, and every frame paid a full frame-ring drain because the
// drain-free direct write lives behind the same flag. Kept switchable so the
// fix can be measured against the path it replaced, not merely asserted.
// Read the outcome from viewport.frame_telemetry.
Result setRasterGpuInstancing(bool enabled);
// Alfa-test'li derinlik on gecisi: overdraw golgelendirmesini erken-Z ile eler
// ve RT golge isininin cikis noktasi olan derinligi uretir.
Result setRasterDepthPrepass(bool enabled);
bool rasterDepthPrepass();
// Shading cost profile of the raster material shader (measurement only):
// every named block is compiled out so its cost reads as a main_pass delta in
// viewport.frame_timings. Empty list = production shader. Not saved; the image
// is knowingly wrong while any block is off. Unknown names fail the call.
Result setShadingProfile(const std::vector<std::string>& off);
struct ShadingProfileState {
    std::vector<std::string> off;        // blocks currently requested off
    std::vector<std::string> available;  // every accepted block name
    bool applied = false;                // material pipeline built with this request
};
ShadingProfileState shadingProfile();
// Hi-Z occlusion culling (previous frame conservative max-depth pyramid).
Result setRasterHiZOcclusion(bool enabled);
bool rasterHiZOcclusion();

// Dynamic spatial streaming & residency manager (Core/ResidencyManager.h).
struct StreamingStatusInfo {
    bool     enabled = true;
    uint64_t index_generation = 0;
    uint64_t last_update_frame = 0;
    uint32_t total_cells = 0;
    uint32_t fine_cells = 0;
    uint32_t coarse_cells = 0;
    uint32_t unloaded_cells = 0;
    uint32_t total_mesh_objects = 0;
    uint32_t total_scatter_instances = 0;
    uint64_t lru_evictions_total = 0;
    float    estimated_vram_mb = 0.0f;
    float    estimated_ram_mb = 0.0f;
    float    cell_size_m = 64.0f;
    float    fine_radius_m = 120.0f;
    float    coarse_radius_m = 260.0f;
    float    evict_radius_m = 450.0f;
    float    forward_bias_m = 40.0f;
    uint32_t vram_budget_mb = 1024u;
    uint32_t ram_budget_mb = 2048u;
};
struct StreamingConfigPatch {
    std::optional<bool>     enabled;
    std::optional<float>    cell_size_m;
    std::optional<float>    fine_radius_m;
    std::optional<float>    coarse_radius_m;
    std::optional<float>    evict_radius_m;
    std::optional<float>    forward_bias_m;
    std::optional<uint32_t> vram_budget_mb;
    std::optional<uint32_t> ram_budget_mb;
};
struct MeshletStatsInfo {
    std::string object;
    uint64_t    source_triangles = 0;
    uint32_t    lod0_meshlets = 0;
    uint32_t    lod1_meshlets = 0;
    uint32_t    total_meshlets = 0;
    std::vector<uint32_t> meshlets_per_level;
    std::vector<uint32_t> triangles_per_level;
    uint32_t    lod_regions = 0;
    bool        cache_hit = false;
    std::string cache_dir;
};
Result getStreamingStatus(StreamingStatusInfo& out);
Result configureStreaming(const StreamingConfigPatch& patch);
Result buildMeshletStats(const std::string& object_name, MeshletStatsInfo& out);

// Faz 2C: GPU compute foliage wind toggle (raster_cull.comp) + hierarchical wind height gate.
Result setRasterGpuWind(bool enabled);
bool rasterGpuWind();
Result setHierarchicalWindMinHeight(float min_height_m);
float hierarchicalWindMinHeight();

// Faz 3B: Fixed-VRAM Meshlet Mega-Buffer + GPU DAG culling stats & live scene sync.
struct MegaBufferStatsInfo {
    bool     ready = false;
    bool     mdi_count_supported = false;
    bool     live_draw_enabled = false;
    bool     live_draw_active = false;
    uint32_t pool_budget_mb = 0;
    float    used_vram_mb = 0.0f;
    uint32_t resident_meshes = 0;
    uint32_t resident_meshlets = 0;
    uint32_t visible_meshlets = 0;
    uint32_t lod0_drawn = 0;
    uint32_t lod1_drawn = 0;
    uint32_t lod2_plus_drawn = 0;
    uint32_t lod_skipped = 0;
    uint32_t frustum_culled = 0;
    uint32_t cone_culled = 0;
    uint32_t hiz_culled = 0;
    uint32_t legacy_meshes_skipped = 0;
    uint64_t lru_evictions = 0;
};
Result getMegaBufferStats(MegaBufferStatsInfo& out);
Result uploadObjectToMegaBuffer(const std::string& object_name, MegaBufferStatsInfo& out);
Result setMegaBufferLive(bool enabled, MegaBufferStatsInfo& out);
Result syncSceneToMegaBuffer(uint32_t min_triangles,
                             uint32_t max_meshes,
                             bool enable_live,
                             uint32_t& out_uploaded,
                             MegaBufferStatsInfo& out_stats);

// Faz 4A: Texture Mip Streaming (64x64 base mip + watermark LRU) + Impact Paint Pool.
struct TextureStreamingStatusInfo {
    bool     enabled = false;
    uint32_t vram_budget_mb = 512u;
    uint32_t base_mip_size = 64u;
    uint32_t total_textures = 0u;
    uint32_t full_res_textures = 0u;
    uint32_t base_mip_textures = 0u;
    uint32_t pinned_textures = 0u;
    float    resident_vram_mb = 0.0f;
    float    full_vram_mb = 0.0f;
    float    base_only_vram_mb = 0.0f;
    float    saved_vram_mb = 0.0f;
    uint64_t promotions = 0u;
    uint64_t demotions = 0u;
    uint32_t pending_promotions = 0u;
    uint32_t impact_pool_capacity = 128u;
    uint32_t impact_pool_budget_mb = 384u;
    uint32_t impact_pool_active = 0u;
    uint32_t impact_pool_pinned = 0u;
    uint64_t impact_pool_recycled = 0u;
    uint64_t impact_pool_hits = 0u;
    float    impact_pool_vram_mb = 0.0f;
    bool     impact_pool_lru_recycle = true;
    uint32_t impact_pool_registered = 0u;
    uint32_t impact_pool_frozen = 0u;
    uint32_t impact_pool_pending_hits = 0u;
    uint64_t impact_pool_restored = 0u;
    uint64_t impact_pool_deferred = 0u;
};
struct TextureStreamingConfigPatch {
    std::optional<bool>     enabled;
    std::optional<uint32_t> vram_budget_mb;
    std::optional<uint32_t> base_mip_size;
    std::optional<float>    high_watermark_pct;
    std::optional<float>    low_watermark_pct;
    std::optional<uint32_t> max_upload_mb_per_frame;
    std::optional<uint32_t> impact_pool_capacity;
    std::optional<uint32_t> impact_pool_budget_mb;
    std::optional<bool>     impact_pool_lru_recycle;
};
Result getTextureStreamingStatus(TextureStreamingStatusInfo& out);
Result configureTextureStreaming(const TextureStreamingConfigPatch& patch,
                                 TextureStreamingStatusInfo& out);

// Faz 4B: 64-bit (meshletId, triId) Visibility Buffer + zero-overdraw resolve.
struct VisBufferStatsInfo {
    bool        ready         = false;
    bool        active        = false;
    std::string mode          = "off";
    uint32_t    width         = 0;
    uint32_t    height        = 0;
    uint32_t    pixels_shaded = 0;
    uint32_t    lod0_pixels   = 0;
    uint32_t    lod1_pixels   = 0;
    uint32_t    lod2_plus_pixels = 0;
    float       coverage_pct  = 0.0f;
};
Result getVisBufferStats(VisBufferStatsInfo& out);
Result setVisBufferMode(const std::string& mode, VisBufferStatsInfo& out);

// Legacy / low-power GPU compatibility gate + small-scene Hi-Z auto-skip.
struct LowPowerCompatInfo {
    std::string mode                   = "auto";
    bool        low_power_gpu          = false;
    uint32_t    max_push_constants     = 0;
    bool        compat_active          = false;
    uint32_t    hiz_min_instances      = 2048;
    bool        hiz_skipped_last_frame = false;
};
Result getLowPowerCompatStatus(LowPowerCompatInfo& out);
Result setLowPowerCompat(const std::optional<std::string>& mode,
                         const std::optional<uint32_t>& hiz_min_instances,
                         LowPowerCompatInfo& out);

// Same-frame directional RT hard shadows with alpha cutouts; cascades are the fallback.
struct RtShadowInfo {
    bool supported = false;   // cihaz ray query destekliyor mu
    bool enabled = false;     // kol (ISTEK)
    bool ready = false;       // enabled, valid resources + last dispatch recorded; not GPU completion
    uint32_t rays = 0;        // ray upper bound (mask pixels); sky pixels do not trace
    // ★★★ Devralinan cascade VIEW sayisi: maliyetin gercekten TASINDIGINI
    //   soyleyebilen tek sayi. `rays` artarken bunun 0 kalmasi, iki yolun da
    //   her kare kostugu anlamina gelir -- "maliyet hic dusmedi" tam olarak bu
    //   gorunuyordu. 0 ve ready=true birlikteyse sebep genellikle sahnede HACIM
    //   olmasidir: SDF yuzeyi, hacim shader'i ve derin golge atlasi ekran
    //   maskesini hic okumaz, o yuzden cascade'ler onlar icin ayakta kalir.
    uint32_t cascades_replaced = 0;
    std::string reason;       // hazir degilse NEDEN
};
Result setRtShadow(bool enabled);
RtShadowInfo rtShadow();
// ── Per-pass raster frame timing ────────────────────────────────────────────
// ★★★ Reset, drive the camera, read. The viewport renders only when it is
//   marked dirty, so a still camera measures nothing -- and says so in
//   `warnings` rather than returning a confident zero. `applied` carries the
//   configuration the measured frames ACTUALLY ran under, so a number can never
//   be attributed to the wrong settings.
struct RasterStageInfo {
    std::string name;
    double cpu_mean_ms = 0.0, cpu_p95_ms = 0.0;
    double gpu_mean_ms = 0.0, gpu_p95_ms = 0.0;
    uint32_t frames_ran = 0;
};
struct RasterMainPassGpuSample {
    uint64_t frame_serial = 0;
    double ms = 0.0;
};

struct RasterShadowLightInfo {
    uint32_t light_index = 0;
    std::string type;   // point | directional | area | spot
    uint32_t faces = 0, dirty_faces = 0, cached_faces = 0, draw_calls = 0;
    uint64_t triangles = 0;
    double far_z = 0.0;
    bool culled_by_camera = false;
    // LightInfluence bound / visible-relevance mask (see LightInfluence.h).
    float influence_range = 0.0f;   // effective range, 0 = unbounded
    bool influence_box = false;
    bool relevant = true;
    bool skipped_irrelevant = false;
};

struct RasterTimingInfo {
    const char* present_path = "readback";
    RayFusion::ScreenGiStatus screen_gi;
    RayFusion::ReflectionStatus reflection;
    bool available = false;
    bool gpu_supported = false;
    std::string gpu_unsupported_reason;
    uint32_t frames = 0, frames_with_gpu = 0;
    double frame_cpu_mean_ms = 0.0, frame_cpu_p95_ms = 0.0;
    double frame_gpu_mean_ms = 0.0, frame_gpu_p95_ms = 0.0;
    double window_wall_ms = 0.0;
    std::vector<RasterStageInfo> stages;
    std::vector<RasterMainPassGpuSample> raster_main_gpu_samples;
    // What the frames actually did, not what a panel asked for.
    std::string shading, quality_preset, lighting_preset;
    uint32_t width = 0, height = 0;
    bool depth_prepass = false, gpu_culling = false, global_instance_buffer = false;
    bool rt_shadow_requested = false, rt_shadow_ready = false;
    uint32_t rt_cascades_replaced = 0, directional_cascades = 0;
    uint32_t shadowed_lights = 0, scene_lights = 0, volume_count = 0;
    uint64_t visible_triangles = 0;
    uint32_t total_instances = 0, draw_calls = 0;
    bool material_spec_active = false;
    bool material_spec_terrain = true, material_spec_graph = true, material_spec_weather = true, material_spec_glass = true;
    uint32_t material_spec_rebuilds = 0;
    bool tiled_gpu = false;
    // Last recorded frame's per-light shadow atlas breakdown.
    std::vector<RasterShadowLightInfo> shadow_lights;
    // Shadowed lights whose shadow redraw was skipped by the relevance mask.
    uint32_t shadow_irrelevant_lights = 0;
    std::vector<std::string> warnings;
};
RasterTimingInfo rasterTimings();
Result resetRasterTimings();
bool   rasterGpuInstancing();
// ---------------------------------------------------------------------------
// Raster viewport quality preset.
//
// ★★★ Panel-only until 2026-09-01, and that made the scatter LOD path
// UNTESTABLE from a script: an agent could read full_triangles/proxy_triangles
// from viewport.frame_telemetry but had no way to turn the proxy substitution
// OFF, so it could never establish the reference the numbers are compared
// against. Measuring a LOD system without being able to disable it is measuring
// a ratio with no denominator.
//
// Names cross the boundary, never the panel's integer: auto, performance,
// balanced, quality, full.
struct ViewportQualityInfo {
    std::string preset;                  // current preset, as a name
    // ★ Full's distinguishing behaviour, reported as a VALUE rather than left
    // for the caller to infer from the name. A caller that special-cases the
    // string breaks the day a preset is added; this flag does not.
    bool scatter_lod_split = true;       // false only in 'full'
    // ★ false = this machine has no raster viewport, so the preset is stored
    // but nothing reads it. Without this a probe reads a preset that has no
    // effect and calls it a measurement.
    bool raster_viewport_available = false;
    // Scene-lighting quality values consumed by both the panel and backend.
    // Atlas allocation is intentionally fixed; tile size changes do not
    // destroy an image that an in-flight frame may still sample.
    int shadow_atlas_resolution = 4096;
    int shadow_tile_resolution = 512;
    int shadow_tile_capacity = 64;
    int shadow_light_budget = 8;
    int shadow_pcf_samples = 9;
    int directional_shadow_cascades = 3;
    // Preset budgets, not GPU availability or measured timing.
    int volume_shadow_tile_resolution = 0;
    int volume_shadow_depth_layers = 0;
    int volume_shadow_steps = 0;
    std::string scene_pbr_shader = "ggx";
    // Explicit RT-parity contract. These values prevent UI/scripts from
    // mistaking a bounded raster approximation for traversal-based RT.
    std::string opaque_core_parity = "rt_aligned";
    std::string material_graph_surface = "bounded";
    std::string clearcoat = "iridescent_lobe";
    std::string subsurface = "curvature_wrap_rt_albedo";
    std::string translucency = "thin_surface_approx";
    std::string surface_anisotropy = "unsupported_abi_conflict";
    std::string transparency = "unsorted_alpha";
    std::string transmission = "screen_space_thickness";
    std::string resin_interior = "procedural_interior_approx";
    // Same NanoVDB field/transform/iso threshold as Vulkan RT, with bounded
    // raster lighting and environment continuation (not recursive traversal).
    std::string sdf_surface = "shared_nanovdb_depth_pbr";
    // Same sparse/dense fields and optical controls as Vulkan RT; realtime is
    // bounded single scattering rather than recursive volume transport.
    std::string volumes = "shared_vdb_dense_single_scatter";
};
ViewportQualityInfo viewportQuality();

// Applying a preset rebuilds the raster scene (proxy split changes which draw
// commands exist) and resets accumulation, exactly like the panel combo.
Result setViewportQuality(const std::string& preset);

// Sun shadow cascades (raster): reach and cost knobs. Engine-wide, saved in
// the project (render settings "shadow_cascade_*"). IPC viewport.shadow_cascades
// / viewport.set_shadow_cascades, panel Viewport > Quality.
struct SunShadowCascadesInfo {
    float distance_m = 80.0f;          // reach ahead of a perspective camera
    float small_caster_texels = 2.0f;  // middle/far tiles skip smaller casters
    int   far_update_interval = 2;     // middle/far tiles may lag N / 2N frames
    float recenter_fraction = 0.1f;    // middle/far tiles keep their center
};
struct SunShadowCascadesPatch {
    std::optional<float> distance_m;
    std::optional<float> small_caster_texels;
    std::optional<int>   far_update_interval;
    std::optional<float> recenter_fraction;
};
SunShadowCascadesInfo sunShadowCascades();
// Clamps (distance 20..500 m, texels 0..64, interval 1..8, recenter 0..0.25)
// and returns the stored values in `out`.
Result setSunShadowCascades(const SunShadowCascadesPatch& patch, SunShadowCascadesInfo& out);

// Hot reload of compute shaders from the shader directory (IPC
// viewport.reload_shaders). For same-session before/after measurement: the
// weather advects, so an A/B across a restart measures a different sky
// (Backend/CloudShaderReload.h). Empty `names` = every reloadable shader.
// The new .spv must keep the old bindings and push-constant block.
struct ShaderReloadInfo {
    std::vector<std::string> reloaded;    // once per device swapped
    std::vector<std::string> skipped;     // "name: reason"
    std::vector<std::string> reloadable;  // accepted names
    std::string directory;
    int devices = 0;
};
Result reloadShaders(const std::vector<std::string>& names, ShaderReloadInfo& out);

// Realtime (raster) alan derinligi. ★★★ SIDDET BURADA DEGIL: bulaniklik
// yaricapi kameranin `aperture` ve `focus_distance` alanlarindan gelir --
// path tracer'in lensiyle AYNI formul, boylece Rendered ile Realtime ayni
// sahnede ayni bulanikligi verir. Buradaki iki sayi MALIYET tavanlaridir.
// ★★★ Kamera kendi DoF anahtarina sahiptir (`camera.set_depth_of_field`) ve o
// KAPALIYKEN aciklik dolu olabilir -- bu yuzden `camera_aperture` burada ETKIN
// degeri raporlar, fiziksel degeri degil. Yoksa "aciklik 0.2 ama ekran keskin"
// gibi kendi icinde celisen bir rapor uretirdi.
// ★★ Varsayilan kamerada aperture 0'dir; DoF acik olsa bile gecis duz bir
// tonemap'e erken cikar. "Actim ama hicbir sey olmadi"nin cevabi genellikle
// budur: once camera.set_aperture ile bir lens ac.
// ★ Yalnizca Material shading modunda ve perspektif kamerada kosar.
struct ViewportDepthOfFieldInfo {
    bool  enabled = true;
    float max_coc_pixels = 24.0f;
    int   max_taps = 32;
    // Asagidakiler AYAR DEGIL SONUCTUR: kadranin gercekten is yapip
    // yapmadigini disaridan gormenin tek yolu.
    float camera_aperture = 0.0f;          // ETKIN aciklik (anahtar kapaliysa 0)
    bool  camera_depth_of_field = false;   // kameranin kendi anahtari
    float camera_focus_distance = 0.0f;
    bool  active = false;          // bu karede gercekten bulanistiriyor mu
    std::string inactive_reason;   // aktif degilse NEDEN
};
Result setViewportDepthOfField(bool enabled, float max_coc_pixels, int max_taps);
// ── Realtime raster TAA ─────────────────────────────────────────────────────
// ★★★★★ `samples` bir KALITE kadrani degil bir DURMA KOSULU: viewport o kadar
//   jitterli ornek biriktirene kadar kare ister, sonra birakir. Yani buyutmek
//   "daha iyi" degil, "duruktan sonra daha uzun GPU" demektir ve bu takas
//   olculebilir olmali -- `accumulated_samples` ve `last_ms` tam olarak bunun
//   icin var.
// ★★★ `enabled` ISTEKTIR, `accumulated_samples` OLCUMDUR. Hat dort ayri yerde
//   sessizce kapanabilir (shader yok / pipeline kurulamadi / gecmis tahsisi
//   basarisiz / mod raster degil) ve dordu de `enabled = true` ile yasar.
struct ViewportTaaInfo {
    bool enabled = true;
    int  target_samples = 16;
    // OLCUM: su ana kadar biriken ornek. 0 = bu kare taze basladi (kamera
    // oynadi ya da sahne degisti); target'a esit = yakinsadi, viewport artik
    // yeni kare ISTEMIYOR.
    int  accumulated_samples = 0;
    bool converged = false;
    bool supported = false;
    float last_ms = 0.0f;   // gecen karedeki TAA dispatch + kopya
    std::string inactive_reason;
};
Result setViewportTaa(bool enabled, int samples);
ViewportTaaInfo viewportTaa();
// ── Vizor AF noktalari ──────────────────────────────────────────────────────
// ★★★★ Bu bir IZLEME overlay'i DEGILDIR: AF-C modunda her karede kameranin
//   `focus_distance`ini YAZAR, ve secili nokta hangi nesneye odaklanildigini
//   belirler. Yani kamera durumunu degistiren bir arac -- 2026-09-06'ya kadar
//   yalnizca bir viewport popup'inda yasiyordu ve script'ten HIC erisilemiyordu
//   (kural 1 ihlali: panelden erisilen ama test edilemeyen yetenek).
// ★★ `active` yalnizca ayara bakmaz: Camera HUD kapaliysa, sahnede BVH yoksa
//   veya sekans render'i suruyorsa cizim hic yapilmaz. Sebep ADIYLA doner.
struct ViewportAfInfo {
    bool enabled = false;
    int  area_mode = 0;        // 0=Single, 1=Zone9, 2=Zone21, 3=Wide, 4=CenterWeighted
    int  focus_mode = 1;       // 0=MF, 1=AF-S, 2=AF-C
    int  selected_point = 4;
    int  point_count = 9;      // secili alan modunun urettigi nokta sayisi
    bool active = false;
    std::string inactive_reason;
};
Result setViewportAf(bool enabled, int area_mode, int focus_mode, int selected_point);
ViewportAfInfo viewportAf();
ViewportDepthOfFieldInfo viewportDepthOfField();

// Scene gizmo occlusion (UI/GizmoOcclusion.h): domain/collider/force-field
// lines tested against the scene BVH; parts behind geometry draw at
// hidden_alpha. enabled=false is x-ray (all gizmos on top). The counters are
// the LAST drawn frame's: rays (cache misses), segments, hidden_pieces,
// budget_exhausted (ran out of rays; the rest drew unoccluded).
struct ViewportGizmoOcclusionInfo {
    bool enabled = true;
    float hidden_alpha = 0.25f;
    bool active = false;
    std::string inactive_reason;
    uint64_t rays = 0;
    uint64_t segments = 0;
    uint64_t hidden_pieces = 0;
    uint64_t cache_entries = 0;
    bool budget_exhausted = false;
};
// hidden_alpha outside [0, 1] is rejected, not clamped.
Result setViewportGizmoOcclusion(bool enabled, float hidden_alpha);
ViewportGizmoOcclusionInfo viewportGizmoOcclusion();
// ---------------------------------------------------------------------------
// Material preview lighting preset.
//
// ★★★ 'scene' is the default realtime raster view; 'three_point' deliberately
// lights the frame with a fixed inspection rig that exists nowhere in the scene.
// 'scene' reads the SAME light buffer the renderer reads. So "does the preview
// agree with Rendered" is a question you can only ask in 'scene'.
//
// Shadow ownership is reported as a value, not inferred from the preset:
// Scene uses the bounded shared atlas; the three-point rig remains shadow-free.
struct ViewportPreviewLightingInfo {
    std::string preset;                 // three_point | scene
    bool uses_scene_lights = false;     // true only in 'scene'
    // Lights the preview would actually evaluate, after the clamp. Compare with
    // scene_light_total: a gap means the preview is showing fewer lights than
    // the renderer, which looks like a lighting difference and is not one.
    int  scene_light_count = 0;
    int  scene_light_total = 0;         // visible lights in the scene
    bool shadows = false;               // true for Scene's shared shadow atlas
    int  shadowed_light_count = 0;      // deterministic atlas allocation result
    bool world_ambient = false;          // canonical color/HDRI/Nishita contribution
    bool world_background = false;       // Scene draws the canonical world behind geometry
    bool world_sun_direct = false;       // Nishita sun participates as a direct light
    bool world_sun_shadow = false;       // Nishita sun owns a directional atlas tile
    bool world_ibl_supported = false;    // Vulkan HDRI convolution pipeline exists
    bool world_ibl_ready = false;        // the current world owns irradiance/prefilter/BRDF maps
    bool world_ibl_fallback = false;     // world is using the bounded per-fragment fallback
    // Which producer filled those maps: "none", "hdri" (uploaded environment
    // texture) or "sky" (Physical Sky baked into an equirect). ready alone
    // cannot answer that, and the two paths have very different frame costs.
    std::string world_ibl_source = "none";
    bool world_sky_capture_supported = false;
    // ★★★★ Arka planin GERCEKTEN cizdigi kaynak, RASTER VIEWPORT'u suren
    //   adapter'dan okunur (varsa `g_viewport_backend`, yoksa render backend).
    //   Diger world_ibl_* alanlari backend'ler uzerinde OR'lanir; bu alan
    //   OR'lanMAZ, cunku arizanin tamami "RT adapter dogru, viewport adapter
    //   degil" ayrismasidir ve OR onu gizler.
    //   "color" | "hdri" | "sky" | "solid_fallback" | "sky_analytic_fallback"
    // ★★★★ VARSAYILAN "not_drawn", "color" DEGIL. `three_point` preset'inde
    //   gokyuzu gecisi HIC kosmaz (`recordMaterialPreviewSkyPass` erken doner),
    //   yani olculecek bir arka plan yoktur. Varsayilani "color" birakmak, tam
    //   da bu alanin yakalamak icin var oldugu hatayi yapardi: "olcemedim"
    //   sessizce "duz renk olctum"e donusurdu ve rapor makul gorunurdu.
    std::string world_background_source = "not_drawn";
    // ★ false = Material Preview is not the mode on screen, so this preset is
    // stored but nothing draws with it.
    bool material_preview_active = false;

    // ── Uygulanan goruntuleme donusumu ─────────────────────────────────────
    // ★★★ Bunlar bir AYAR degil, GPU'ya GERCEKTEN gonderilen degerlerdir
    //   (globals.h icindeki g_display_post aynasi). `post.get` ayarin ne
    //   oldugunu soyler; burasi onizlemenin onu gorup gormedigini soyler.
    //   Ikisinin ayrisabilecegi tek yer bu ayna, ve o ayrisma ekranda
    //   "renk biraz farkli" diye gorunur -- kimsenin bug diye raporlamadigi
    //   belirti. Rendered yolu (tonemap.comp) AYNI degerleri okuyor, yani bu
    //   alanlar iki modun ayni operator zincirini paylastiginin kanitidir.
    float display_exposure = 1.0f;
    float display_gamma = 1.0f;
    float display_saturation = 1.0f;
    float display_color_temperature = 6500.0f;
    float display_vignette_strength = 0.0f;
    bool  display_vignette_enabled = false;
    // AGX | ACES | Uncharted | Filmic | None
    // ★ 'None' bu projede "hicbir sey yapma" DEGIL, "varsayilan operator
    //   (Reinhard)" anlamina geliyor -- bir adlandirma borcu, bkz.
    //   post_chain.glsl.
    std::string display_tone_mapping;
};
ViewportPreviewLightingInfo viewportPreviewLighting();

Result setViewportPreviewLighting(const std::string& preset);

// Per-frame capture of the displayed frame costs a copy, so it is opt-in and
// off by default. Enabling it does not change what is rendered.
Result setViewportCapture(bool enabled);

// Force the viewport to accumulate N frames synchronously.
// Used by agents to artificially advance the viewport without waiting for UI loops.
//
// ★★★ This ACCUMULATES but does not PUBLISH. The capture buffer is filled by the
// display loop (Main.cpp), from the same SDL surface the viewport presents; this
// call renders without a surface on purpose. Over IPC that is invisible, because
// each request returns to the loop and the loop publishes before the next one
// arrives. Inside a SINGLE script it is not: the script holds the main thread, so
// no frame is ever published and frame_available stays false however many frames
// were rendered. Measured 2026-08-19.
//   script:  capture(true); render_frames(8); status() -> frame_available FALSE
//   IPC:     the same three calls -> frame_available TRUE
// A script that needs a measured frame has to hand control back - split it across
// separate script.run_file calls, or drive the sequence over IPC.
// This is the producer-vs-consumer split CLAUDE.md warns about: the producer is
// the display loop, the consumer is the probe, and they are different loops.
struct ViewportRenderResult {
    bool success = false;
    std::string error;
    int samples_rendered = 0;
    bool converged = false;
    float ms_per_frame = 0.0f;
};
ViewportRenderResult renderViewportFrames(int count);

// Rectangle in pixels. All zero = whole frame.
struct ViewportProbeRegion {
    int x = 0, y = 0, width = 0, height = 0;
};

// Numeric description of the captured frame. This is the half that turns "it
// looks black" into a threshold an automated check can fail on.
struct ViewportProbeInfo {
    bool available = false;      // false = capture disabled or no frame yet
    int  width = 0;              // of the probed REGION, not the frame
    int  height = 0;
    uint32_t pixels = 0;
    float mean_luminance = 0.0f;
    float min_luminance = 0.0f;
    float max_luminance = 0.0f;
    // Fraction of pixels at or below the black threshold. The black band was a
    // step change in exactly this number.
    float black_fraction = 0.0f;
    // ★ A separate class of failure nobody was watching for: a NaN reads as
    // neither black nor lit, and averages hide it completely.
    float nan_fraction = 0.0f;
    uint32_t histogram[8] = {0};  // luminance buckets, 0..1 clamped
};
ViewportProbeInfo probeViewportFrame(const ViewportProbeRegion& region,
                                     float black_threshold = 0.001f);

// Captures the current viewport frame and returns it as a Base64 encoded JPEG string.
std::string getViewportScreenshotAsBase64();

// Engine-side hook. Called by the display loop with the SAME frame the viewport
// shows, so a probe measures what the user sees rather than a re-render. Copies
// under a lock and only when capture is enabled; a no-op otherwise.
// `pixels` is tightly packed RGBA8 unless `pitch_bytes` says otherwise.
void publishViewportFrame(const void* pixels, int width, int height,
                          int pitch_bytes);

// ★ Cheap gate for the display loop. The publish call itself is a no-op when
// capture is off, but the CALLER still has to convert the surface to RGBA8 to
// make the call — a per-frame allocation charged to every user who never asked
// for a probe. Test this first and skip the conversion entirely.
bool viewportCaptureEnabled();

} // namespace rtapi
