/*
* =========================================================================
* Project:       RayTrophi Studio
* Repository:    https://github.com/maxkemal/RayTrophi
* File:          Api/RtApi.h
* Author:        Kemal Demirtas
* Date:          July 2026
* License:       MIT
* =========================================================================
*
* RtApi — the single stable facade every scripting/automation entry point
* goes through (embedded Python "rt" module, ImGui console, headless CLI,
* future IPC/JSON listener). See docs/API_SCRIPTING_ROADMAP.md.
*
* Rules (must hold for every function added here):
*  - Objects are addressed by nodeName string, never by pointer.
*  - Scene mutations run on the main thread only; cross-thread callers use
*    enqueue() and the main loop drains once per frame.
*  - Mutations go through SceneCommand + SceneHistory so they are undoable.
*  - No exceptions across this boundary: mutations return Result.
*  - Keep this header light: forward declarations only, no heavy includes.
*/
#pragma once
#include "Fluid/SourceSplatGeometry.h"
#include "Fluid/MixedGpuStageStats.h"
#include "Api/RtApiRayFusion.h"
#include "Api/RtApiRasterDiagnostics.h"
#include "Api/RtApiScreenGi.h"
#include "Api/RtApiDenoiser.h"
#include "Api/RtApiMotion.h"
#include "Api/RtApiRealtimeDenoiser.h"
#include "Api/RtApiUpscale.h"
#include "Api/RtApiReflection.h"
#include "Api/RtApiRig.h"
#include "Api/RtApiRigMotion.h"
#include "Api/RtApiRigEnvelopeWeights.h"
#include "Api/RtApiRigEditing.h"
#include "Api/RtApiClipBinding.h"
#include "Api/RtApiKinematicCollider.h"
#include "Fluid/FluidParticleLabels.h"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <optional>
#include <vector>
#include "Matrix4x4.h"
#include "Vec3.h"

// Whitewater settings are passed by reference only; the full type lives in
// Fluid/FluidFoam.h, which the implementation files include.
namespace RayTrophiSim { namespace Fluid { struct FoamParams; } }

struct UIContext;
class SceneHistory;
namespace NodeSystem { namespace Sim { class SimulationNodeGraph; } }

namespace rtapi {

// ---------------------------------------------------------------------------
// Versioning — semantic; bump minor on additions, major on breaking changes.
// ---------------------------------------------------------------------------
struct Version {
    int major = 0;
    int minor = 5;
    int patch = 0;
};
Version version();

// ---------------------------------------------------------------------------
// Result — the error model of the whole API surface (no exceptions).
// ---------------------------------------------------------------------------
struct Result {
    bool ok = false;
    std::string error;

    static Result success() { return { true, {} }; }
    static Result fail(std::string msg) { return { false, std::move(msg) }; }
    explicit operator bool() const { return ok; }
};

// ---------------------------------------------------------------------------
// Lifecycle — called once from Main.cpp after UIContext / SceneUI exist.
// ---------------------------------------------------------------------------
void bind(UIContext* ctx, SceneHistory* history);
void unbind();
bool isBound();
// The bound context, for in-process callers that must run an IPC handler
// directly (the rt.agent script bindings reuse the agent.* dispatch instead of
// reimplementing it, so script and IPC cannot answer differently). Null when
// unbound. Not an IPC-visible value: nothing here crosses the wire.
UIContext* boundContext();

// ---------------------------------------------------------------------------
// Main-thread dispatch.
// enqueue() may be called from any thread; the callback runs inside the next
// drainMainThreadQueue(), which Main.cpp calls once per frame (skipped while
// a scene load is in progress).
// ---------------------------------------------------------------------------
void enqueue(std::function<void(UIContext&)> fn);
void drainMainThreadQueue();

// ---------------------------------------------------------------------------
// Events (Faz 3b). Callbacks fire on the main thread from drainMainThreadQueue,
// which runs once per frame with scene loads gated out. on_frame_change fires
// whenever the timeline frame differs from the previous drain; on_scene_load
// fires once after a project/scene finishes loading. Each add* returns an id
// used to unsubscribe. Exceptions thrown by a callback are caught by the
// runtime layer and never cross this boundary.
// ---------------------------------------------------------------------------
int addFrameChangeCallback(std::function<void(int)> fn);   // arg: new frame
int addSceneLoadCallback(std::function<void()> fn);
void removeFrameChangeCallback(int id);
void removeSceneLoadCallback(int id);
void clearEventCallbacks();

// Internal notification hooks. notifySceneLoaded() is called by the facade's
// own openProject and by Main.cpp once a UI-driven load completes.
void notifySceneLoaded();

struct TemplateOpenInfo {
    std::string template_id;
    std::string state;
    std::string code;
    bool opened = false;
    bool ui_state_applied = false;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;
};
Result openTemplate(const std::string& id, const std::string& conflict_policy,
                    TemplateOpenInfo& out);
Result saveUserTemplate(const std::string& display_name,
                        const std::string& description,
                        const std::string& category);
Result deleteUserTemplate(const std::string& template_id);

// ---------------------------------------------------------------------------
// Scene queries (main thread only). The API surface is flat-only: every scene
// node is a flat SoA TriangleMesh (skinned, terrain, water, procedural,
// imported alike) — there is no Triangle-facade path in this API.
// ---------------------------------------------------------------------------
struct ObjectInfo {
    std::string name;
    size_t triangle_count = 0;
    size_t vertex_count = 0;
    // ★ Bounds are the reason this struct exists for an automated caller.
    // Without them an agent that assembles geometry (legs meeting a rail,
    // a cushion resting on a frame) can only EYEBALL the result in a
    // screenshot -- it cannot measure whether two parts actually touch.
    // Triangle/vertex counts answer "how heavy", never "where".
    bool has_bounds = false;
    Vec3 local_min;      // Object-space AABB over every mesh carrying this name
    Vec3 local_max;
    Vec3 world_min;      // Same corners pushed through the world transform
    Vec3 world_max;
    // ★ How many meshes carry this name. Multi-material import produces ONE
    // object spread over SEVERAL flat meshes, and the counts above used to
    // come from whichever mesh was found FIRST -- reporting a fraction of
    // the object as if it were the whole. A caller seeing mesh_count > 1
    // knows the aggregate is real rather than a first-hit sample.
    size_t mesh_count = 0;
    // Outliner eye state: true only when EVERY scene entry carrying the name
    // is visible. See getObjectVisibility for the per-backend breakdown.
    bool visible = true;
    std::string prefab_source_id;
};

// ★★★★★ SECIM TESHISI. Bu depoda secim IPC'de HIC YOKTU, ve kuralin kendi
//   ifadesiyle bu, secimin TEST EDILEMEZ olmasi demekti -- "kucuk objeler
//   secilemiyor / yanlis obje seciliyor" tam da bu yuzden yillarca
//   olculmeden yasayabilecek bir arizadir.
//
// ★★★★ Bu yapi secim POLITIKASINI KOPYALAMAZ. Kopyalasaydi enstruman
//   olctugu seyden bagimsiz evrilirdi ve bir gun ikisi ayrilirdi -- "testte
//   dogru, uygulamada yanlis"in klasik uretim yolu. Bunun yerine AYNI isini
//   iki ayri yola sorar ve IKISININ CEVABINI YAN YANA koyar: anlasmazligin
//   kendisi olcumdur.
//
// ★★★ Isin de iki varyanti raporlanir. `get_ray` render isinidir (mercek
//   bozulmasi + rastgele diyafram ornegi), `get_viewport_ray` raster'in
//   cizdigi deterministik pinhole isindir. Ikisi ayrisiyorsa kucuk objeler
//   kacar ve komsusu secilir -- ve bu, BVH bayatligiyla BIREBIR AYNI
//   belirtiyi verir. Ayirt edebilmek icin ikisi de olculur.
struct PickDiagnostics {
    bool ok = false;
    std::string error;
    // Hangi isin kullanildi ve digeri nereye giderdi.
    float viewport_ray_dir[3]{};   // deterministik (raster'in cizdigi)
    float render_ray_dir[3]{};     // mercek + diyafram ornekli
    float ray_divergence_deg = 0.0f;
    bool  depth_of_field = false;  // diyafram ornegi devrede mi
    // BVH yolunun cevabi.
    bool bvh_present = false;
    bool bvh_hit = false;
    std::string bvh_object;
    float bvh_t = 0.0f;
    // Dogrusal tarama yolunun cevabi (BVH'yi hic kullanmaz).
    bool linear_hit = false;
    std::string linear_object;
    float linear_t = 0.0f;
    // Iki yol ayni objede anlasti mi. FALSE ise BVH bayat demektir: AABB
    // budamasi kucuk objeyi eliyor, buyuk komsu isabet ediyor, ve etkilesimli
    // yol BVH'ye ONCE sordugu icin dogrusal taramayi HIC calistirmiyor.
    bool paths_agree = false;
    // Aranan havuzun boyu. Kucuk/sifir ise sorun secimde degil, objelerin
    // world.objects'e hic ulasmamasinda (flat SoA / scatter genislememesi).
    size_t world_objects = 0;
    int shading_mode = 0;
    bool interactive_fallback_ray = false;  // secim hangi isini SECERDI
    // ★★★★★ GIRDI KAPISI. 2026-09-16'da secim bir oturumda TAMAMEN olmustu ve
    //   `scene.pick_ray` isin/BVH/nesne listesinin KUSURSUZ oldugunu gosterdi
    //   (paths_agree true, divergence 0, dogru objede isabet). Yani tik hic
    //   islenmiyordu: ariza isinda degil, ONUNDEKI KAPIDAYDI. Kullanici
    //   uygulamayi yeniden acmak zorunda kaldi, cunku kapiya SORULAMIYORDU.
    //
    // ★★★★ Bu alanlar YAPISKAN olanlar: bir kez true kalirsa secim kalici
    //   olarak oluyor ve yalnizca sahne/proje yeniden yuklenince temizleniyor
    //   -- "tekrar acinca duzeldi"nin tam olarak aciklamasi.
    //
    // ★★★ Kare-anlik olanlar (WantCaptureMouse, ImGuizmo::IsOver) BILEREK
    //   YAYINLANMIYOR: tik disinda orneklendiklerinde anlamsizlar ve kapiymis
    //   gibi raporlamak, olcmedigi bir seyi olcuyormus gibi gosteren bir
    //   enstruman olurdu.
    bool gate_rig_edit_mode = false;   // acikken handleMouseSelection ANINDA doner
    bool gate_hud_captured = false;    // HUD tiki yuttu; yalnizca bir sonraki tikta sifirlanir
    bool gate_dragging = false;        // gizmo manipulasyonu surdugu varsayiliyor
    bool gate_blocks_selection = false; // yukaridakilerden HERHANGI biri
    // ★★★★★ ISABETI HANGI TUTAMAK TASIDI. Etkilesimli secim once `rec.triangle`
    //   (facade) dalini, sonra `rec.tri_mesh` (flat SoA) dalini deniyor. Bu
    //   depoda geometri HER ZAMAN flat SoA'dir ve facade eski yoldur; ikisi
    //   birden doluysa secim FACADE dalini alir ve `tri_to_index` uzerinden
    //   bir INDEKSE cozer. O indeks flat mesh'in kendisini degil temsilci bir
    //   ucgeni gosteriyorsa, isabet DOGRU olmasina ragmen YANLIS OBJE secilir.
    // ★★★★ Bu yuzden iki ad AYRI AYRI raporlanir: tek bir "object" alani,
    //   ikisinin ayristigi durumu yapisal olarak gizlerdi -- ve ayrisma tam
    //   olarak aradigimiz ariza.
    bool linear_has_facade = false;      // rec.triangle dolu mu
    bool linear_has_flat = false;        // rec.tri_mesh dolu mu
    std::string linear_facade_object;    // facade'in verdigi ad
    std::string linear_flat_object;      // flat SoA'nin verdigi ad
    bool linear_handles_agree = false;   // ikisi ayni objeyi mi gosteriyor
    // ★★★★★ ISABETI URETEN `world.objects` GIRDISI ile `rec.tri_mesh`in
    //   KIMLIGI ayni mi. Secim, tiklanan objeyi `world_mesh.get() ==
    //   rec.tri_mesh` pointer karsilastirmasiyla buluyor. Bir instance
    //   (`HittableInstance`) icin `rec.tri_mesh` PAYLASILAN KAYNAK mesh'i
    //   gosterir, tikladigin kopyayi degil -- yani tarama kaynagin indeksini
    //   bulur ve gizmo KAYNAGIN konumuna gider.
    // ★★★★ Bildirilen belirti tam bu: "isaret edilen obje ile secilen obje
    //   KONUMLARI farkli, cok nadir tutarli" -- nadir tutarli, tikladigin
    //   seyin zaten kaynagin kendisi oldugu durumdur.
    // ★★★ `hit_index` ile `identity_index` AYRI raporlanir. Tek bir indeks
    //   alani bu ikisinin ayristigi durumu yapisal olarak gizlerdi, ve
    //   ayrisma aradigimiz arizanin TA KENDISI.
    int linear_hit_index = -1;        // isabeti ureten world.objects girdisi
    int linear_identity_index = -1;   // secimin pointer ile buldugu girdi (direct_index)
    std::string linear_hit_entry_kind; // TriangleMesh | HittableInstance | Triangle | other
    float linear_hit_point[3]{};      // dunya uzayinda carpma noktasi
};
Result pickRayDiagnostics(float u, float v, PickDiagnostics& out);

// ★★★★★ GPU SECIMI. CPU isini degil, GPU'nun CIZDIGI goruntuyu sorar: raster
//   geciste kullanilan AYNI vertex/instance tamponlari ve AYNI (jittersiz)
//   viewProj ile bir obje-ID hedefi cizilir ve tek piksel geri okunur.
//   Boylece CPU geometri kopyasinin uzayina dair butun hata sinifina
//   (bkz. POSTMORTEM_CPU_PICK_P_VS_PORIG.md) yapisal olarak bagisiktir.
// ★★★★ Sonuc ADLA degil KIMLIKLE cozulur: (mesh yuvasi, instance yuvasi)
//   dogrudan raster instance indeksine cevrilir. Eski OptiX GPU secimi tam da
//   ID->ad->secim onbellegi yolundan cozdugu icin kapatilmisti.
// ★★★ `hit` false ise bu bir ARIZA DEGIL: o pikselde geometri yok. `ok`
//   cagrinin yurudugunu, `reason` ise yurumediyse NEDENINI soyler -- ucunu
//   tek bayraga katlamak "bos piksel" ile "secim calismiyor"u ayirt
//   edilemez yapardi.
struct GpuPickResult {
    bool ok = false;
    bool hit = false;
    std::string object;
    int instance_index = -1;
    std::string mesh_key;
    std::string reason;
    double gpu_ms = 0.0;
};
Result pickObjectGpu(float u, float v, GpuPickResult& out);

std::vector<std::string> listObjects();
bool objectExists(const std::string& name);
Result getObjectInfo(const std::string& name, ObjectInfo& out);

// ---------------------------------------------------------------------------
// Object visibility (the outliner eye). The outliner calls setObjectVisible;
// it holds no visibility logic of its own.
// Semantics: every scene entry carrying the name is flipped -- flat
// TriangleMeshes, Triangle facades AND their parentMesh, HittableInstances --
// plus the outliner's representative facades, then BOTH the viewport and the
// render backend get setVisibilityByNodeName. Pending-delete objects stay
// hidden: a show request on one is refused rather than silently ignored.
// Not undoable (the outliner toggle never was); marks the project modified.
// ---------------------------------------------------------------------------
Result setObjectVisible(const std::string& name, bool visible);

struct ObjectVisibility {
    std::string name;
    bool visible = false;          // every entry visible and not pending delete
    bool pending_delete = false;
    int entries = 0;               // scene entries carrying the name
    int visible_entries = 0;       // ...of which Hittable::visible is true
    // ★★ Backend read-back: the masks the backends will actually draw/trace.
    // -1 means that backend is absent or not Vulkan (no read-back exists).
    // Hidden in the viewport but still traced in RT (or the reverse) shows up
    // ONLY here -- the Hittable flags above can agree with both.
    int viewport_raster_instances = -1;
    int viewport_raster_visible = -1;
    int viewport_rt_instances = -1;
    int viewport_rt_visible = -1;
    int render_rt_instances = -1;
    int render_rt_visible = -1;
    bool render_is_viewport = false; // one backend serves both roles
};
Result getObjectVisibility(const std::string& name, ObjectVisibility& out);

// ---------------------------------------------------------------------------
// 2D Spline authoring. The JSON payload is versioned by SplineSerialization
// and is shared by project files, Python and IPC.
// ---------------------------------------------------------------------------
struct SplineInfo {
    std::string name;
    std::string curve_type;
    int plane = 1;
    bool closed = false;
    size_t point_count = 0;
};
Result listSplines(std::vector<SplineInfo>& out);
Result createSpline(const std::string& primitive, const std::string& name,
                    const std::string& plane, std::string& out_name);
Result getSpline(const std::string& name, std::string& out_json);
Result setSpline(const std::string& name, const std::string& json_payload);
Result insertSplinePoint(const std::string& name, int segment, float t, int& out_index);
Result subdivideSpline(const std::string& name, const std::vector<int>& segments,
                       int cuts, int& out_last_index);
Result extrudeSplineEndpoint(const std::string& name, int endpoint, const Vec3& position,
                             int& out_index);
// Append at the tail, valid from ZERO points. extrudeSplineEndpoint needs two
// points to derive a tangent, so a curve could not be BUILT from script - only
// extended after a primitive had been placed somewhere first.
Result appendSplinePoint(const std::string& name, const Vec3& position, int& out_index);

// ---------------------------------------------------------------------------
// Scene raycast. This is the VALUE behind the viewport's "place a point where
// the cursor aims" tools: without it the drawing workflow is reachable only by
// clicking, i.e. not testable from script. filter is mesh_and_terrain (default),
// terrain_only or ground_plane.
// ---------------------------------------------------------------------------
struct RaycastHit {
    bool hit = false;
    std::string kind;         // "mesh" | "terrain" | "ground_plane" | "none"
    std::string object;       // hit mesh name; empty for terrain/ground plane
    Vec3 position;
    Vec3 normal;
    float distance = 0.0f;
};
Result raycastScene(const Vec3& origin, const Vec3& direction,
                    const std::string& filter, RaycastHit& out);

// ---------------------------------------------------------------------------
// Road assignments. The registry stores NO curve geometry: an assignment is a
// SplineObject name plus the road semantics on top. Curve editing stays on the
// `spline.*` surface, so there is one authority for the geometry of a curve and
// no `set_points` duplicate here.
// ---------------------------------------------------------------------------
// The cross-section a road actually solves with. ONE shape shared by the shipped
// profiles, the per-assignment override and the readback, so a caller can never
// be shown one set of numbers while the solver uses another.
struct RoadCarveValues {
    float road_width = 4.0f;
    float shoulder_width = 1.5f;
    float grading_falloff = 3.0f;
    float foliage_margin = 2.0f;
    float max_grade_percent = 12.0f;
    float elevation_offset = 0.0f;
    // How far the road may deviate from the ground. Without these the grade
    // limiter is unbounded and a road crossing a mountain becomes a canyon plus
    // a mountain-high embankment.
    float max_cut_meters = 8.0f;
    float max_fill_meters = 6.0f;
    // Crown and ditch are not cosmetic. A ditchless, crownless road is a flat
    // linear trench, and a flat linear trench is a perfect channel to any flow
    // solver reading the carved height afterwards - which is how carved roads
    // came to be classified as river beds. A crowned surface sheds sideways and
    // the ditch carries the water away: the road pushes, the ditch moves.
    float crown_meters = 0.12f;
    float ditch_width = 1.2f;
    float ditch_depth = 0.5f;
    bool use_point_width = true;
};
struct RoadProfileInfo {
    std::string id;
    std::string display_name;
    RoadCarveValues carve;
};
struct RoadAssignmentInfo {
    std::string spline_object;
    std::string profile_id;
    std::string crossing_mode;
    bool enabled = true;
    bool has_override = false;
    // False when the named SplineObject is not in the scene. A segment that
    // stops grading because its curve was deleted must be visible, not silent.
    bool curve_exists = true;
    // What this assignment will ACTUALLY be solved with - the override when one
    // is set, the profile otherwise. Without it "the road came out wrong" and
    // "the override never landed" are the same observation.
    RoadCarveValues effective;
};
Result listRoadProfiles(std::vector<RoadProfileInfo>& out);
Result assignRoadProfile(const std::string& spline_object, const std::string& profile_id);
Result clearRoadProfile(const std::string& spline_object);
Result getRoadAssignment(const std::string& spline_object, RoadAssignmentInfo& out);
Result listRoadAssignments(std::vector<RoadAssignmentInfo>& out);
Result setRoadCrossingMode(const std::string& spline_object, const std::string& mode);
Result setRoadEnabled(const std::string& spline_object, bool enabled);
// Per-assignment cross-section override, so one segment can be widened without
// cloning a whole profile. Validated against the SAME bounds the solver uses;
// an out-of-range value is refused, never clamped, because a clamped write reads
// back as a successful one that simply did something else.
Result setRoadCarveOverride(const std::string& spline_object, const RoadCarveValues& values);
Result clearRoadCarveOverride(const std::string& spline_object);
struct RoadDiagnostics {
    int assignment_count = 0;
    int enabled_count = 0;
    std::vector<std::string> dangling;
    std::vector<std::string> unknown_profiles;
};
Result getRoadDiagnostics(RoadDiagnostics& out);

// ---------------------------------------------------------------------------
// Road route measurement and the optional surface mesh.
//
// Both read the SOLVED route out of the terrain graph's Road Network node - the
// very samples that carved the terrain. Re-sampling the curve here would produce
// a second answer to the same question, and the two would disagree first on the
// bends where it is most visible.
// ---------------------------------------------------------------------------
struct RoadRouteSampleInfo {
    float x = 0.0f;                 // terrain-local metres
    float z = 0.0f;
    float height_meters = 0.0f;     // solved road surface
    float ground_meters = 0.0f;     // terrain before the road
    float distance_meters = 0.0f;   // along the route
    std::string crossing;           // terrain | bridge | ford | tunnel
};
struct RoadRouteInfo {
    std::string spline_object;
    std::string terrain;
    int sample_count = 0;
    int bridge_samples = 0;
    int ford_samples = 0;
    int tunnel_samples = 0;
    float length_meters = 0.0f;
    float peak_cut_meters = 0.0f;
    float peak_fill_meters = 0.0f;
    unsigned long long revision = 0;
    // Empty unless a crossing was declared and could not be resolved (a Ford
    // with no Water field, for instance). Reported rather than downgraded.
    std::string crossing_diagnostic;
    // Decimated to at most the requested count, endpoints always included.
    std::vector<RoadRouteSampleInfo> samples;
};
// max_samples <= 0 returns the counters with no sample list.
Result getRoadRoute(const std::string& spline_object, int max_samples, RoadRouteInfo& out);

struct RoadMeshOptions {
    // Empty asks for "<spline>_RoadSurface". An assignment remembers the object
    // it generated, so a rebuild replaces that geometry instead of stacking a
    // second road on the first.
    std::string object;
    bool include_shoulder = true;
    float surface_offset = 0.05f;
    float uv_meters_per_tile = 4.0f;
    bool skip_tunnels = true;
};
struct RoadMeshInfo {
    std::string object_name;
    size_t vertex_count = 0;
    size_t triangle_count = 0;
    int span_count = 0;
    float length_meters = 0.0f;
    bool replaced_existing = false;
};
Result buildRoadMesh(const std::string& spline_object, const RoadMeshOptions& options,
                     RoadMeshInfo& out);
// Deletes the generated surface and forgets the ownership. The terrain-only road
// stays valid: the mesh is a view of the route, never the authority for it.
Result clearRoadMesh(const std::string& spline_object);
struct SplineKeyInfo {
    int frame = 0;
    bool has_object_transform = false;
    bool has_points = false;
    size_t point_count = 0;
};
Result insertSplineKeyframe(const std::string& name, int frame,
                            bool include_object_transform = true,
                            bool include_points = true);
Result removeSplineKeyframe(const std::string& name, int frame,
                            bool remove_object_transform = true,
                            bool remove_points = true);
Result listSplineKeyframes(const std::string& name, std::vector<SplineKeyInfo>& out);
Result splineAnimationSelfTest(std::string& out_details);
struct SplineSkinInfo {
    std::string object_name;
    unsigned int source_node = 0;
    unsigned int profile_node = 0;
    unsigned int taper_node = 0;
    unsigned int twist_node = 0;
    unsigned int wave_node = 0;
    unsigned int skin_node = 0;
    unsigned int output_node = 0;
    size_t vertex_count = 0;
    size_t triangle_count = 0;
};
struct SplineSkinSettings {
    std::string custom_profile;
    float radius = 0.1f;
    int path_samples = 48;
    int radial_segments = 12;
    bool cap_start = true;
    bool cap_end = true;
    bool use_point_radius = true;
    float taper_start = 1.0f;
    float taper_end = 1.0f;
    float taper_falloff = 1.0f;
    float twist_start_degrees = 0.0f;
    float twist_end_degrees = 0.0f;
    float wave_amplitude = 0.0f;
    float wave_cycles = 1.0f;
    float wave_phase_degrees = 0.0f;
    float wave_noise = 0.0f;
    int wave_seed = 0;
    int wave_axis = 1;
};
Result createSplineSkin(const std::string& spline_name, const std::string& output_name,
                        float radius, int path_samples, int radial_segments,
                        bool cap_start, bool cap_end, bool use_point_radius,
                        SplineSkinInfo& out);
Result createSplineSkinAdvanced(const std::string& spline_name,
                                const std::string& output_name,
                                const SplineSkinSettings& settings,
                                SplineSkinInfo& out);
Result finalizeSplineSkinPreview(const std::string& spline_name,
                                 SplineSkinInfo& out);
Result clearSplineSkinPreview(const std::string& spline_name);

// ---------------------------------------------------------------------------
// Fixed-topology geometry deformation cache. Samples contain only local-space
// flat-mesh positions; UV/material/topology remain canonical on TriangleMesh.
// ---------------------------------------------------------------------------
struct GeometryCacheInfo {
    std::string object_name;
    int start_frame = 0;
    int end_frame = 0;
    int frame_step = 1;
    size_t vertex_count = 0;
    size_t sample_count = 0;
    size_t memory_bytes = 0;
    bool enabled = false;
    bool topology_valid = false;
    bool source_stale = false;
};
Result bakeGeometryCache(const std::string& object_name, int start_frame,
                         int end_frame, int frame_step, GeometryCacheInfo& out);
Result getGeometryCacheInfo(const std::string& object_name, GeometryCacheInfo& out);
Result setGeometryCacheEnabled(const std::string& object_name, bool enabled);
Result clearGeometryCache(const std::string& object_name);
Result geometryCacheSelfTest(std::string& out_details);

// ---------------------------------------------------------------------------
// Transform (undoable via TransformCommand, which is flat-aware).
// Flat-only: reads/writes the TriangleMesh's own transform handle.
// ---------------------------------------------------------------------------
Result getObjectTransform(const std::string& name, Matrix4x4& out);
Result setObjectTransform(const std::string& name, const Matrix4x4& matrix);

// ★★★ getObjectTransform above returns the AUTHORED pose, and no solver
// writes there. Worse than that, and it cost a wrong fix first: the rigid
// solver does not write a transform AT ALL. RigidBodySystem::step bakes the
// world delta D = B(t)*inv(B0) into the MESH VERTICES and deliberately leaves
// the transform handle untouched (moving an imported object's transform
// corrupted it in the renderer). So `Transform::current` is empty too, and
// composing final = current * base changes nothing.
//
// Measured 2026-08-19: physics.set_gravity + physics.add_body + 240 x
// physics.step, over BOTH channels, and every transform reader still said
// y = 50.0 - successfully, with entirely plausible numbers. The obvious
// reading is "the solver is broken"; the truth was "the pose you are asking
// for is not stored in a pose".
//
// This reader composes the rigid body's `last_rigid_delta` (the pose-tracking
// authority) onto the spawn transform. `out_simulated`, when given, says
// whether a solver actually contributed - false means the value is merely the
// authored pose, which is exactly the distinction a validation case must not
// have to guess. Free fall, buoyancy draft, restitution: none of them are
// observable without this.
//
// Soft bodies and cloth own vertices rather than a pose; for those this
// reports the authored transform with out_simulated = false.
Result getObjectWorldTransform(const std::string& name, Matrix4x4& out,
                               bool* out_simulated = nullptr);

// ---------------------------------------------------------------------------
// Object lifecycle (undoable). Delete hides + marks pending-delete (physical
// purge happens at save time, same as the UI path); undo restores fully.
// duplicateObject reuses the UI's whole duplicate flow (deep SoA copy +
// incremental backend clone); the clone becomes the current selection and its
// generated name is returned. importModel runs the ProjectManager import
// synchronously on the main thread (blocks until loaded).
// ---------------------------------------------------------------------------
Result deleteObject(const std::string& name);
Result duplicateObject(const std::string& name, std::string& out_new_name);
Result renameObject(const std::string& old_name, const std::string& new_name,
                    std::string& out_new_name);
Result importModel(const std::string& filepath);
Result addPrimitive(const std::string& type, const std::string& name, float size, std::string& out_new_name);

// ---------------------------------------------------------------------------
// Scene export (glTF 2.0: .glb or .gltf + sidecar .bin).
//
// The export ran for years with NO script surface, which is why a crowded-scene
// regression could only be found by exporting by hand and watching Task Manager.
// exportSceneGltf returns MEASURED cost - per-phase seconds plus the writer's
// own peak heap - so export performance is regressable from a script.
//
// Runs synchronously on the calling thread and blocks until the file is closed.
// ---------------------------------------------------------------------------
struct SceneExportOptions {
    bool geometry = true;
    bool materials = true;
    bool cameras = false;
    bool lights = false;
    bool animations = true;
    bool skinning = true;
    bool selected_only = false;          // uses the current multi-selection
    bool bake_terrain_materials = true;
    int  terrain_bake_resolution = 1024;
    bool gpu_instancing = true;          // EXT_mesh_gpu_instancing for scatter
};

struct SceneExportStats {
    uint64_t meshes = 0;
    uint64_t primitives = 0;
    uint64_t triangles = 0;
    uint64_t vertices = 0;
    uint64_t nodes = 0;
    uint64_t instances = 0;
    uint64_t instanced_groups = 0;
    uint64_t materials = 0;
    uint64_t images = 0;
    uint64_t file_bytes = 0;
    double   peak_writer_mb = 0.0;   // heap the writer asked for, not process RSS
    double   seconds_total = 0.0;
    double   seconds_collect = 0.0;
    double   seconds_materials = 0.0;
    double   seconds_plan = 0.0;
    double   seconds_write = 0.0;
};

Result exportSceneGltf(const std::string& filepath,
                       const SceneExportOptions& options,
                       SceneExportStats& out_stats);

// ---------------------------------------------------------------------------
// PRE-EXPORT ESTIMATE — the numbers the Export Settings panel shows BEFORE the
// user commits to a write.
//
// ★★★ This exists because the panel lied. The exporter was fixed on 2026-09-04
// to read scatter from InstanceManager (on Vulkan, scatter is never expanded
// into world.objects), but the panel's estimate kept walking world.objects
// only — so it reported "0 instances" for a scene the writer then happily wrote
// a thousand of. No error, no warning, a perfectly plausible number.
//
// An agent that can only read exportSceneGltf's MEASURED stats is structurally
// blind to that: measured and estimated must be comparable from a script, or
// the next divergence is invisible again. Compare estimated.instances against
// SceneExportStats::instances after a real export.
// ---------------------------------------------------------------------------
struct SceneExportEstimate {
    uint64_t objects = 0;
    uint64_t triangles = 0;               // non-instanced triangles
    uint64_t legacy_triangles = 0;        // of those, Triangle-facade objects
    uint64_t instances = 0;               // scatter/foliage placements
    uint64_t unique_instance_sources = 0; // distinct source meshes
    uint64_t instance_triangles = 0;      // counted ONCE per unique source
    uint64_t materialised_instance_triangles = 0; // legacy-facade part of the above
    double   estimated_peak_mb = 0.0;
};

Result sceneExportEstimate(const SceneExportOptions& options,
                           SceneExportEstimate& out_estimate);

// ---------------------------------------------------------------------------
// Material parameters (undoable). An object may use more than one material;
// setters update every distinct Principled BSDF material assigned to that
// flat mesh. Shared materials retain their normal shared-material semantics.
// Supported color parameters: base_color, emission,
//   resin_color, resin_dirt_color, dust_color_a, dust_color_b.
// Supported scalar parameters: roughness, metallic, specular,
// emission_strength, transmission, ior, opacity,
//   bubble_ior, bubble_film,
//   resin_density, resin_roughness, resin_inclusion, resin_dirt,
//   resin_inclusion_scale, resin_shard, resin_shard_hue.
// Booleans ride the scalar (>0.5 = true): is_bubble, resin_object_space.
// Enums ride the scalar (rounded): dust_style (0..3), shard_shape (0..1).
//
// Names match the .rtp serializer keys (MaterialNodesV2.h) so a save file and
// a script speak the same vocabulary. NOTE resin_density is the field the
// shaders call transmission_density — it is the resin COAT thickness on the
// resin path and the interior depth on the glass path.
//
// The thin-shell (is_bubble) and resin parameters also drive the fluid
// ISOSURFACE when a material is bound to a grid domain's fluid surface, so
// these are what a script needs to exercise volume_closesthit.rchit's
// thin-shell and resin branches.
// ---------------------------------------------------------------------------
struct MaterialParamValue {
    bool is_color = false;
    float scalar = 0.0f;
    Vec3 color;
};

Result getMaterialParam(const std::string& object_name, const std::string& param,
                        MaterialParamValue& out);
Result setMaterialParam(const std::string& object_name, const std::string& param,
                        float value);
Result setMaterialParam(const std::string& object_name, const std::string& param,
                        const Vec3& value);

// ---------------------------------------------------------------------------
// Material assets (Faz 5.5a, implemented in RtApiMaterial.cpp). The functions
// above edit parameters through an OBJECT; these manage the assets themselves,
// which is what lets a script build a look from scratch. Materials are addressed
// by name — MaterialManager keeps Material::materialName and its registry key
// identical, so the name is a stable handle for the asset's lifetime.
//
// createMaterial may adjust the requested name to keep it unique; the name that
// was actually registered comes back in out_name. assignMaterial replaces the
// object's WHOLE material assignment (every slot), which is the useful primitive
// for scripted look-building. Not undoable — bulk authoring, like mesh writes.
//
// Texture slots: base_color | roughness | metallic | normal | emission |
// opacity | specular | transmission | height. Principled BSDF only.
// ---------------------------------------------------------------------------
struct MaterialInfo {
    uint16_t id = 0;
    std::string name;
    std::string type;   // "principled" | "volumetric" | "other"
};

std::vector<MaterialInfo> listMaterials();
Result getMaterial(const std::string& name, MaterialInfo& out);
Result createMaterial(const std::string& type, const std::string& requested_name,
                      std::string& out_name, const std::string& clone_from = "");
std::vector<std::string> objectMaterials(const std::string& object_name);
Result assignMaterial(const std::string& object_name, const std::string& material_name,
                      const std::string& source_material_name = "");
Result setMaterialTexture(const std::string& material_name, const std::string& slot,
                          const std::string& filepath);
Result clearMaterialTexture(const std::string& material_name, const std::string& slot);
// One populated texture slot and the IDENTITY of the texture bound to it.
// The identity matters on its own: two materials that report the same texture
// name ARE sharing one decoded image. That is legitimate for a reused map and a
// defect when the two materials came from different source files -- which is how
// an import-time cache-key collision presents, and it is invisible if the readback
// only says "this slot has something in it".
struct MaterialTextureBinding {
    std::string slot;     // base_color | roughness | ... (see materialTextureSlots)
    std::string texture;  // Texture::name — a file path, or an "embedded_..." cache key
};
std::vector<MaterialTextureBinding> materialTextureSlots(const std::string& material_name);

// getMaterialParam/setMaterialParam above edit through an OBJECT: every
// Principled BSDF the object's flat meshes reference gets the same value,
// which is wrong the moment one object carries several DIFFERENT materials
// (a menu carafe's glass body + brass cap + rubber foot are one flat mesh,
// three materials — object.set would smear "transmission=1" onto the cap and
// foot too). These two edit exactly one material asset, by name, the same way
// setMaterialTexture already does, and touch nothing else that happens to
// share the object. Not undoable, matching the other asset calls in this file.
// Same param vocabulary as object-scoped get/set (see the comment above
// MaterialParamValue).
// Named ...ByName (not an overload of the object-scoped pair above): the
// object-scoped setMaterialParam(object_name, param, float) already claims
// that exact signature, and C++ cannot overload on a parameter's NAME, only
// its type — object_name and material_name are both std::string.
Result getMaterialParamByName(const std::string& material_name, const std::string& param,
                              MaterialParamValue& out);
Result setMaterialParamByName(const std::string& material_name, const std::string& param, float value);
Result setMaterialParamByName(const std::string& material_name, const std::string& param, const Vec3& value);

// ---------------------------------------------------------------------------
// Selection (Faz 5.5a). Most editor operations are selection-driven, so this is
// what lets a script drive those paths instead of duplicating them. NOT undoable
// — selection is treated like viewport navigation, the same exception the camera
// API takes. `index` is the object's index in scene.world.objects, or the light
// index; `primary` marks the item the gizmo follows.
// ---------------------------------------------------------------------------
struct SelectionItem {
    std::string type;   // "object"|"light"|"camera"|"vdb_volume"|"force_field"|...
    std::string name;
    int index = -1;
    bool primary = false;
};

std::vector<SelectionItem> listSelection();
Result selectObject(const std::string& name, bool additive = false);
Result deselectObject(const std::string& name);
Result selectLight(int index, bool additive = false);
Result selectAllObjects(int& out_count);
Result clearSelection();

// ---------------------------------------------------------------------------
// Lights (undoable via Add/Delete/TransformLightCommand). Lights are indexed
// into scene.lights; index is stable until a light is added/removed.
// type strings: "point" | "directional" | "spot" | "area".
// addLight uses the same defaults as the UI menu; for "directional" the
// position parameter is stored but the direction keeps its default until a
// dedicated parameter API lands (Faz 1c).
// ---------------------------------------------------------------------------
struct LightInfo {
    int index = -1;
    std::string name;
    std::string type;
    Vec3 position;
    Vec3 direction;                 // directional / spot only
    Vec3 color = Vec3(1.0f);
    float intensity = 1.0f;
    float radius = 0.0f;            // soft-shadow / source radius
    float spot_angle = 0.0f;        // spot only, degrees
    float spot_falloff = 0.0f;      // spot only
    float width = 0.0f;             // area only
    float height = 0.0f;            // area only
    bool visible = true;
    bool cast_shadows = true;
    float distance_falloff = 2.0f;
};

std::vector<LightInfo> listLights();
Result getLight(int index, LightInfo& out);
Result addLight(const std::string& type, const Vec3& position, std::string& out_name);
Result deleteLight(int index);
// The Nishita sun lights surfaces ONLY through a directional light (Vulkan RT
// never adds the sky sun as a light, and RayFusion no longer does either). If
// the scene has no directional light (a hidden one counts), add one aligned with the world
// sun (direction, intensity, angular size) as an undoable "Sun" light.
// created=false and name="" when one already exists. setWorldMode calls this
// on the switch INTO nishita only -- a sun the user deletes afterwards stays
// deleted.
Result ensureWorldSunLight(bool& created, std::string& out_name);
Result setLightPosition(int index, const Vec3& position);

// Geometric edits below reuse LightState + TransformLightCommand (the viewport
// gizmo's own path); appearance edits use a sibling command. Both are undoable.
// setLightParam accepts: radius | spot_angle | spot_falloff | width | height |
// intensity (the last one forwards to setLightIntensity).
Result setLightDirection(int index, const Vec3& direction);
Result setLightParam(int index, const std::string& param, float value);
Result setLightColor(int index, const Vec3& color);
Result setLightIntensity(int index, float intensity);
Result setLightVisible(int index, bool visible);
Result setLightCastShadows(int index, bool cast_shadows);
Result setLightDistanceFalloff(int index, float distance_falloff);
Result renameLight(int index, const std::string& name);

// ---------------------------------------------------------------------------
// Mesh data (Faz 3a). Positions/normals are exposed in the mesh's local/bind
// space (P_orig/N_orig), matching the flat-node transform invariant that the
// rest of the API already relies on (P = transform->getFinal() * P_orig).
// A write re-bakes world P/N from the edited local buffers before returning,
// so a later gizmo/transform edit composes with the script instead of
// silently overwriting it. UVs have no local/world split and are written
// in place. Buffers returned by the getters point directly at engine memory
// (zero-copy) and are only valid for the duration of the current script call;
// any further scene mutation may relocate them. Not undoable — bulk vertex
// edits are treated like sculpt strokes, not single commands.
// ---------------------------------------------------------------------------
struct MeshBufferView {
    float* data = nullptr;   // interleaved, `components` floats per vertex
    size_t vertex_count = 0;
    int components = 0;      // 3 for positions/normals, 2 for uvs
};

Result getMeshPositions(const std::string& name, MeshBufferView& out);
Result getMeshNormals(const std::string& name, MeshBufferView& out);
Result getMeshUVs(const std::string& name, MeshBufferView& out);

// `vertex_count` must match the object's current vertex count. Triggers the
// same CPU BVH / Vulkan / OptiX rebuild path as other scene-geometry edits.
Result setMeshPositions(const std::string& name, const float* data, size_t vertex_count);
// Undoable flat-SoA position commit. Uses the shared geometry command and
// schedules the same BVH/backend refresh as other scene mutations.
Result setMeshPositionsUndoable(const std::string& name, const float* data, size_t vertex_count);
Result setMeshNormals(const std::string& name, const float* data, size_t vertex_count);
Result setMeshUVs(const std::string& name, const float* data, size_t vertex_count);

// Re-derives N_orig from current P_orig topology (area-weighted, weld-aware),
// then re-bakes world N. Useful after setMeshPositions() when the caller does
// not want to compute normals itself.
Result recomputeMeshNormals(const std::string& name);

struct MeshValidationInfo {
    bool valid = false;
    size_t vertex_count = 0;
    size_t triangle_count = 0;
    size_t non_finite_vertices = 0;
    size_t out_of_range_indices = 0;
    size_t degenerate_triangles = 0;
    size_t non_finite_normals = 0;
};

// Read-only structural validation of the canonical flat SoA mesh.
Result validateMesh(const std::string& name, MeshValidationInfo& out);

struct MeshOperationPlanInfo {
    bool ok = false;
    std::string operation_id;
    std::string object_name;
    std::string backend;
    bool preview = false;
    bool commit = false;
    bool undoable = false;
    bool requires_cpu_fallback = false;
    uint64_t expected_revision = 0;
    std::vector<std::string> diagnostic_codes;
    std::vector<std::string> diagnostic_messages;
    std::vector<bool> diagnostic_warnings;
};

// Side-effect-free preflight shared by UI/IPC/agent callers. It never commits
// geometry; commit remains blocked until a real operation implementation exists.
Result planMeshOperation(const std::string& object_name,
                         const std::string& operation_id,
                         const std::string& backend,
                         bool preview,
                         bool commit,
                         MeshOperationPlanInfo& out);

// ---------------------------------------------------------------------------
// Camera (Faz 5.1a). Operates on the scene's active camera. position=lookfrom,
// target=lookat, fov in vertical degrees, aperture drives depth-of-field.
// Not undoable (camera is treated like viewport navigation); each setter marks
// the camera dirty, resets accumulation, and requests a render.
// ---------------------------------------------------------------------------
struct CameraState {
    Vec3 position;
    Vec3 target;
    Vec3 up;
    float fov = 45.0f;
    float focus_distance = 10.0f;
    // ★★ DoF diyaframi. Pozlamayi ETKILEMEZ -- fiziksel bir kamerada ederdi,
    //   burada etmiyor cunku bu alan yillardir yalnizca lens yaricapini
    //   suruyor ve anlamini degistirmek her mevcut sahnenin gorunumunu
    //   sessizce degistirirdi. Pozlamanin f-sayisi ayri: exposure_f_number.
    float aperture = 0.0f;

    // ★★★★ AYRI BIR OLGU: lens diski ORNEKLENIYOR mu (2026-09-06 II).
    //   `aperture == 0` yillarca hem "aciklik" hem "kapali" demekti; f-stop
    //   kadrani aciklaga baglaninca o sentinel'e geri donmenin yolu kalmadi.
    //   Artik `aperture` her zaman fiziksel aciklik, `depth_of_field` ise
    //   anahtar. ★★ Bulanikligin gercek olcusu `effective_lens_radius`:
    //   anahtar kapaliysa 0 doner, aciklik degeri KORUNUR. Bir ajanin
    //   "bulaniklik olacak mi" sorusuna cevap veren alan budur, `aperture`
    //   degil.
    bool  depth_of_field = false;
    float effective_lens_radius = 0.0f;

    // Radial lens distortion k applied to primary rays (Vulkan RT, OptiX, CPU;
    // RayFusion raster does NOT apply it). |k| <= 0.001 is not applied.
    // auto_lens: Cinema-mode Auto Lens Characteristics owns k (and CA,
    // vignetting); setCameraLensDistortion refuses while it is active.
    float lens_distortion = 0.0f;
    bool  auto_lens = false;

    // ── Fiziksel pozlama (MEVCUT model, preset tabanli) ────────────────────
    // ★★★ Bu alanlar yeni bir model DEGIL: motorun yillardir kullandigi
    //   ISO/enstantane/f-stop preset zincirini disari acar. Carpan GORELIDIR
    //   (`current_val / baseline_val`), mutlak fotometrik formul degil -- bu
    //   motorda isik siddeti keyfi birimde ve mutlak formul her sahneyi
    //   karartirdi. Tek tanim: Camera::exposureFactor().
    //
    // ★★★★ ONCELIK SIRASININ SAHIBI ARTIK POST ZINCIRIDIR (2026-09-06).
    //   Kadranlarin okunup okunmadigina `post.get_exposure`in `mode` alani
    //   karar verir: "physical" ise ISO/enstantane/f-stop OKUNUR, "manual" ve
    //   "auto_histogram" modlarinda HIC okunmaz ve kamera terimi 1.0'dir.
    //   ★★ Asagidaki iki bayrak MIRASTIR: `rtpost::syncDisplay` physical modda
    //   ikisini de zorlar, yani realtime/Rendered goruntusunu DEGISTIRMEZLER.
    //   Hala CPU render dongusu ve OptiX yolu tarafindan okunuyorlar -- onlari
    //   ayni kapiya baglamak ayri bir parti (bkz. docs/dev/NEXT_BUILD_CHECKS).
    //   Kadran cevirmeden once modu ayarla: post.configure_exposure {mode}.
    bool  auto_exposure = true;
    bool  use_physical_exposure = false;
    int   iso_preset_index = 1;
    int   shutter_preset_index = 1;
    int   fstop_preset_index = 4;
    float ev_compensation = 0.0f;
    // Cozulmus preset degerleri + uygulanan carpan. ★ AYAR DEGIL SONUCTUR:
    // bir ajanin kadranin gercekten ise yaradigini gorebilmesi icin doner.
    // ★★★ `exposure_factor` UYGULANAN degerdir (`g_display_post.camera_exposure`),
    // kameranin kendi hesabi degil: mod physical degilse 1.0 doner. "Ayarladim
    // ama sayi kimildamadi" cevabi budur, ve dogru cevaptir.
    float iso_value = 100.0f;
    float shutter_seconds = 0.004f;
    float f_number = 2.8f;
    float exposure_factor = 1.0f;
};

Result getCamera(CameraState& out);
Result setCameraPosition(const Vec3& position);
Result setCameraTarget(const Vec3& target);
Result setCameraFov(float fov);
Result setCameraFocusDistance(float focus_distance);
Result setCameraAperture(float aperture);
// k in [-0.5, 0.5]: negative = barrel, positive = pincushion. Rejected (not
// clamped) outside the range, and while Cinema auto lens owns the value.
Result setCameraLensDistortion(float k);
// ★ Anahtar aciklaga DOKUNMAZ: kapatip acmak eski bulanikligi geri getirir.
Result setCameraDepthOfField(bool enabled);

// Fiziksel pozlama. ★★ `auto_exposure` acikken diger uc kadran OKUNMAZ;
// setCameraAutoExposure(false) + setCameraUsePhysicalExposure(true) yapilmadan
// ISO/enstantane/diyafram degistirmek goruntuye DOKUNMAZ. Bu bir ariza degil,
// modelin oncelik sirasi -- ve tam bu yuzden `camera.get` cozulmus degerleri ve
// uygulanan carpani da dondurur.
Result setCameraAutoExposure(bool enabled);
Result setCameraUsePhysicalExposure(bool enabled);
Result setCameraIsoPreset(int index);
Result setCameraShutterPreset(int index);
Result setCameraFStopPreset(int index);
Result setCameraEvCompensation(float ev);

// ---------------------------------------------------------------------------
// Viewport camera NAVIGATION (Api/RtApiCameraNav.cpp).
//
// ★★★ These are the gestures the mouse and numpad drive, exposed as values so
//   they can be tested. They were panel-only until 2026-09-23, which made the
//   bug they were built for structurally invisible: the orbit pivot and the
//   lens focal plane were the same number, so focusing near collapsed the
//   navigation radius and the viewport stopped responding to pan and dolly --
//   no error, no log, and nothing a screenshot could show.
//
// ★★★★★ THE PIVOT IS DERIVED, NOT STORED. In "selection" mode it is recomputed
//   from the current selection at the start of every gesture, so it cannot go
//   stale and it follows an animated object for free. In "free" mode the
//   navigation anchor is the camera's own target, as before.
// ---------------------------------------------------------------------------
struct CameraPivotState {
    std::string mode;             // "free" | "selection"
    bool  locked = false;         // an anchor is armed (selection mode with a selection)
    Vec3  pivot;                  // the anchor navigation actually turns around
    // ★★★ nav_distance and focus_distance are SEPARATE FACTS and this pairing is
    //   the measurement that proves it. One is the orbit radius, the other is
    //   the lens focal plane. Moving the focus ring must not move nav_distance.
    float nav_distance = 10.0f;
    float focus_distance = 10.0f;
    bool  orthographic = false;
    float ortho_height = 10.0f;
    std::string selection_name;   // empty when nothing is selected
};

// ★★★★★ WHICH CAMERA ARE WE BOUND TO. Added 2026-09-24 as an INSTRUMENT, before
//   hunting the bug it exists to measure: the raster viewport does not refresh
//   when the default scene's camera is translated, but it does after a project
//   open / scene import / File>New. Those three are exactly the paths that
//   REGISTER the camera (`SceneData::setActiveCamera` → `cameras` + `camera`).
//   ★★★ Until this call existed the question "is the active camera actually in
//   the camera list" had no answer, and three separate root-cause guesses were
//   made about a thing nobody could measure. All three were wrong. Add the
//   instrument first; then look.
struct CameraInfo {
    int index = -1;
    std::string name;             // Camera::nodeName, empty when unnamed
    Vec3 position;
    Vec3 target;
    float fov = 45.0f;
    bool active = false;          // same object as SceneData::camera (pointer identity)
};

struct CameraListState {
    int count = 0;                // scene.cameras.size()
    int active_index = 0;         // scene.active_camera_index
    bool has_active_camera = false;   // scene.camera != nullptr
    // ★★★ THE MEASUREMENT. True when an active camera exists but is NOT in the
    //   registry — the scene is being driven through a camera nothing else
    //   knows about. A consumer that resolves the view through `cameras`
    //   (rather than through `camera`) would silently follow a different
    //   object, which is exactly "the viewport does not follow my camera".
    bool active_is_orphan = false;
    // active_index points past the end of `cameras`. Separate from orphan on
    // purpose: an empty registry and a stale index are different faults and
    // collapsing them would hide whichever is not being looked for.
    bool active_index_out_of_range = false;
    std::vector<CameraInfo> cameras;
};

Result listCameras(CameraListState& out);

Result getCameraPivot(CameraPivotState& out);
// "free" disarms the anchor; "selection" locks it to the selection's bounds centre.
Result setCameraPivotMode(const std::string& mode);
// Re-derive the anchor from the current selection. Cheap and idempotent; the
// mouse/numpad handlers call it at the start of each gesture. A no-op in free mode.
Result refreshPivotFromSelection();

// Orbit around the pivot: world-Y yaw, camera-right pitch, in degrees.
Result orbitCamera(float yaw_degrees, float pitch_degrees);
// Distance MULTIPLIER toward the pivot (0.5 = half as far, 2.0 = twice as far).
// ★ Does not touch focus_distance: dollying is not refocusing.
Result dollyCamera(float factor);
// Slide the camera in world units along its own right/up axes. The pivot rides
// along, so a pan does not break the lock or change pan speed mid-gesture.
Result panCamera(float right, float up);
// Frame the selection's bounding sphere. lock_pivot also switches to "selection".
Result frameSelected(bool lock_pivot);

// ---------------------------------------------------------------------------
// World / environment (Faz 5.1c). Narrow surface: background color plus the
// Nishita sky's sun. Elevation/azimuth setters recompute the sun direction.
// Clouds/fog/weather are intentionally out of scope for now. Not undoable;
// each setter marks the world dirty, resets accumulation, and requests a render.
// ---------------------------------------------------------------------------
struct WorldState {
    std::string mode;                  // "solid" | "hdri" | "nishita"
    Vec3 background_color;             // only visible in "solid" mode
    float sun_elevation = 15.0f;       // degrees
    float sun_azimuth = 0.0f;          // degrees
    float sun_intensity = 1.0f;
    float atmosphere_intensity = 10.0f;
    float sun_size = 0.545f;           // degrees
};

Result getWorld(WorldState& out);
// Sky model: "solid" (background_color), "hdri" (environment map), "nishita"
// (procedural Raytrophi spectral sky). background_color only shows in "solid".
Result setWorldMode(const std::string& mode);
Result setWorldBackgroundColor(const Vec3& color);
Result setWorldSunElevation(float degrees);
Result setWorldSunAzimuth(float degrees);
Result setWorldSunIntensity(float intensity);
Result setWorldAtmosphereIntensity(float intensity);
Result setWorldSunSize(float degrees);

// ---------------------------------------------------------------------------
// Physical atmosphere (Nishita) — the parameters the SkyView/transmittance LUT
// is BAKED FROM. Until now only sun angle + the two intensities were
// scriptable, so the whole "Physical Sky" block (air/dust/ozone, humidity,
// temperature, scale heights, planet geometry) could be exercised ONLY by
// dragging a slider. That is exactly the class of surface this repo treats as
// untestable — and it is where the interactive LUT rebuild cost lives, so a
// regression there had no automatable probe.
//
// ★ Every field optional (partial update, same shape as updateFluidDomain):
//   a nullptr leaves the value untouched. Any field that differs from the
//   current value dirties the atmosphere LUT — that is the cost this surface
//   exists to measure.
// ---------------------------------------------------------------------------
struct WorldAtmosphereInfo {
    float air_density = 1.0f;             // Rayleigh multiplier
    float dust_density = 1.0f;            // Mie/aerosol multiplier
    float ozone_density = 1.0f;
    float ozone_absorption_scale = 1.0f;  // "blue hour" strength
    // humidity/temperature moved to WorldClimateInfo (they are climate, the
    // sky only reads them).
    float altitude = 0.0f;                // camera height, metres
    float mie_anisotropy = 0.8f;          // g
    float planet_radius = 6360000.0f;     // metres
    float atmosphere_height = 60000.0f;   // metres
    Vec3  rayleigh_scattering;            // per-channel coefficients
    Vec3  mie_scattering;
    float rayleigh_density = 8000.0f;     // Rayleigh SCALE HEIGHT, metres
    float mie_density = 1200.0f;          // Mie SCALE HEIGHT, metres
};

struct WorldAtmosphereUpdate {
    const float* air_density = nullptr;
    const float* dust_density = nullptr;
    const float* ozone_density = nullptr;
    const float* ozone_absorption_scale = nullptr;
    const float* altitude = nullptr;
    const float* mie_anisotropy = nullptr;
    const float* planet_radius = nullptr;
    const float* atmosphere_height = nullptr;
    const Vec3*  rayleigh_scattering = nullptr;
    const Vec3*  mie_scattering = nullptr;
    const float* rayleigh_density = nullptr;
    const float* mie_density = nullptr;
};

Result getWorldAtmosphere(WorldAtmosphereInfo& out);
Result updateWorldAtmosphere(const WorldAtmosphereUpdate& update);

// ---------------------------------------------------------------------------
// Climate (docs/dev/ATMOSPHERE_SYSTEM.md §2-3). The world's single owner of
// ambient temperature, humidity, pressure and wind; renderers read a packet
// mirrored from it, and physics will read it through sampleWorldClimate.
//
// ★ Units are in the names. Temperature is KELVIN here (the old sky field was
//   Celsius); the rename is deliberate so an old caller fails loudly.
// ★ Invalid input is REJECTED, never clamped: a clamped value is a panel that
//   shows one number while the renderer uses another.
// ---------------------------------------------------------------------------
struct WorldClimateInfo {
    float surface_temperature_k = 288.15f;
    float lapse_rate_k_per_m = 0.0065f;       // ISA 0.0065; negative = inversion
    float surface_relative_humidity = 0.1f;   // 0..1
    float surface_pressure_pa = 101325.0f;
    Vec3  wind_direction;                     // horizontal unit vector (toward)
    float wind_speed_mps = 0.0f;
    float instability = 0.0f;              // 0 stable .. 1 violently unstable
    // Read back from the RENDER PACKET, not from the climate: proves the value
    // reached the sky LUT input (hygroscopic Mie scale; 1.0 = dry aerosol).
    float applied_mie_humidity_scale = 1.0f;
    float applied_temperature_c = 15.0f;
};

struct WorldClimateUpdate {
    const float* surface_temperature_k = nullptr;
    const float* lapse_rate_k_per_m = nullptr;
    const float* surface_relative_humidity = nullptr;
    const float* surface_pressure_pa = nullptr;
    const Vec3*  wind_direction = nullptr;    // any horizontal vector; normalized
    const float* wind_speed_mps = nullptr;
    const float* instability = nullptr;
};

struct ClimateSampleInfo {
    float altitude_m = 0.0f;                  // scene Y + sky altitude offset
    float temperature_k = 288.15f;
    float relative_humidity = 0.1f;
    float pressure_pa = 101325.0f;
    float air_density_kg_m3 = 1.225f;
    Vec3  wind_mps;
};

Result getWorldClimate(WorldClimateInfo& out);
Result updateWorldClimate(const WorldClimateUpdate& update);
// scene_pos in scene metres. Pure read; does not dirty anything.
Result sampleWorldClimate(const Vec3& scene_pos, ClimateSampleInfo& out);

// ---------------------------------------------------------------------------
// Aerial perspective + height fog (docs/dev/ATMOSPHERE_SYSTEM.md Faz 1b).
// One medium integrated into the aerial froxel by both Vulkan backends. The air
// part has no knobs of its own -- its amount is the atmosphere's (air/dust
// density, climate humidity); only the on/off toggle lives here. The fog is a
// height layer: sigma(y) = fog_density * exp(-fog_falloff * max(y - fog_height, 0)).
// ---------------------------------------------------------------------------
struct WorldAerialInfo {
    bool  aerial_perspective = true;   // air scattering toward the camera
    bool  fog_enabled = false;
    float fog_density = 0.0001f;       // extinction 1/m at and below fog_height
    float fog_height = 500.0f;         // scene Y, metres
    float fog_falloff = 0.003f;        // 1/m above fog_height
    float fog_distance = 10000.0f;     // metres from the camera
    Vec3  fog_albedo;                  // 0..1 per channel
    float fog_anisotropy = 0.6f;       // Henyey-Greenstein g, -0.95..0.95
};

struct WorldAerialUpdate {
    const bool*  aerial_perspective = nullptr;
    const bool*  fog_enabled = nullptr;
    const float* fog_density = nullptr;
    const float* fog_height = nullptr;
    const float* fog_falloff = nullptr;
    const float* fog_distance = nullptr;
    const Vec3*  fog_albedo = nullptr;
    const float* fog_anisotropy = nullptr;
};

Result getWorldAerial(WorldAerialInfo& out);
// Rejects out-of-range values (no clamping): a clamped value is a script that
// "worked" and set something else.
Result updateWorldAerial(const WorldAerialUpdate& update);

// Per Vulkan device (render = Vulkan RT, viewport = RayFusion): is the froxel
// there, is this device reading it, how many times was it rebuilt. The
// dispatch counter is the proof the froxel follows the camera and the medium
// -- and ONLY them: a counter that climbs while nothing moves is a rebuild
// every frame.
struct AtmosphereStatsRow {
    std::string role;                  // "render" | "viewport"
    bool     is_vulkan = false;
    bool     lut_ready = false;        // this device's transmittance/sky-view LUTs
    bool     froxel_available = false; // pipeline + atlas exist
    bool     froxel_active = false;    // last frame read the froxel
    uint64_t froxel_dispatches = 0;
};
struct AtmosphereStatsInfo {
    std::vector<AtmosphereStatsRow> backends;
};
AtmosphereStatsInfo atmosphereStats();

// ---------------------------------------------------------------------------
// World thermal ambient (docs/dev/SIMULATION_NODE_OBJECT_MODEL.md section 7
// item 1). Distinct from WorldState above: that one is the render sky, this
// is the ambient condition every uncoupled substance relaxes toward. Mirrors
// WorldThermalState (MaterialStateField.h) field for field so a script sees
// exactly what the solver reads -- this is the first scripting surface it has
// ever had.
// ---------------------------------------------------------------------------
struct WorldThermalInfo {
    float ambient_kelvin = 293.0f;            // the LOCAL value (used when not inheriting)
    // Faz 2. inherit_atmosphere: the ambient follows world.set_climate. The
    // solvers read effective_ambient_kelvin; `ambient_source` names where it
    // came from ("atmosphere" | "local") so a script never has to re-derive it.
    bool  inherit_atmosphere = false;
    float effective_ambient_kelvin = 293.0f;
    std::string ambient_source = "local";
    // Calibration zero: normalized 0 == this many Kelvin. Separate from the
    // ambient so a keyed climate cannot re-interpret stored temperatures.
    float reference_kelvin = 293.0f;
    float drying_scale = 1.0f;                // (1 - RH) when inheriting, else 1
    float kelvin_per_unit = 350.0f;
    float convection_coefficient = 1.0f;
    float oxygen_availability = 1.0f;
};
Result getWorldThermal(WorldThermalInfo& out);
// Every field optional: nullptr leaves it unchanged. Same partial-update
// shape as updateFluidDomain, so a caller (or a World node's opt-in fields)
// can touch one field without first reading the other three.
Result setWorldThermal(const float* ambient_kelvin = nullptr,
                       const float* kelvin_per_unit = nullptr,
                       const float* convection_coefficient = nullptr,
                       const float* oxygen_availability = nullptr,
                       const bool* inherit_atmosphere = nullptr,
                       const float* reference_kelvin = nullptr);

// ---------------------------------------------------------------------------
// Post-processing (Faz 5.1d). Exposure, tonemapping, color adjustment,
// vignette, and stylize settings. CRITICAL RULE: Post-processing changes
// MUST NEVER call resetAccumulation (accumulation is preserved).
// ---------------------------------------------------------------------------
struct PostState {
    float exposure = 1.0f;
    float gamma = 2.2f;
    float saturation = 1.0f;
    float color_temperature = 6500.0f;
    std::string tone_mapping = "agx";  // "agx" | "aces" | "uncharted" | "filmic" | "none"
    bool vignette_enabled = true;
    float vignette_strength = 0.0f;
    bool stylize_enabled = false;
    float stylize_strength = 0.75f;
};

Result getPost(PostState& out);
Result setPostExposure(float exposure);
Result setPostGamma(float gamma);
Result setPostSaturation(float saturation);
Result setPostColorTemperature(float temp_k);
Result setPostToneMapping(const std::string& type);
Result setPostVignetteEnabled(bool enabled);
Result setPostVignetteStrength(float strength);
Result setPostStylizeEnabled(bool enabled);
Result setPostStylizeStrength(float strength);

// ---------------------------------------------------------------------------
// Undo / redo (thin wrappers over SceneHistory).
// ---------------------------------------------------------------------------
Result undo();
Result undoTransaction(const std::string& transaction_id);
Result redo();
std::string undoDescription();
std::string redoDescription();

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

// ---------------------------------------------------------------------------
// Simulation node graph (Faz N0/N1/N2).
// docs/dev/NODE_SIMULATION_ARCHITECTURE_PLAN.md, BOLUM D.
//
// ★★ The graph DRIVES the existing solvers; it is not a simulation core and it
// owns no state. Evaluating it produces COMMANDS — an intent the caller can
// inspect without anything being applied. That separation is what lets a script
// verify a graph's meaning without running a simulation.
struct SimCommandInfo {
    std::string kind;        // "bind_domain", "set_parameter", "couple"
    // "domain" | "object" | "world" — which storage this command targets.
    // Only set_parameter reads this today: a World command carries no target
    // name (there is exactly one world), so the apply layer needs this to
    // tell "domain command with an empty target" (an error) apart from
    // "world command, which has none by design".
    std::string scope = "domain";
    std::string target;      // domain/object NAME — identity, never a handle
    std::string key;
    float       value = 0.0f;
    std::string text;
    uint32_t    source_node = 0;
};
// ★ A node asking for a restart REPORTS it; nothing acts on it. Discarding a
// running simulation is the user's decision, and doing it silently is the
// failure shape this codebase keeps rediscovering.
struct SimRestartRequest {
    uint32_t    node_id = 0;
    std::string reason;
};
struct SimGraphEvaluation {
    bool evaluated = false;
    // ★★ Why a graph produced nothing. An empty command list on a graph that was
    // never found must not read as "this graph declares no commands" — that is
    // the "a default is not a measurement" shape. `evaluated` false plus this
    // string says the reading was not taken.
    std::string error;
    std::vector<SimCommandInfo>   commands;        // topological order IS meaningful
    std::vector<SimRestartRequest> restart_requests;
};
// One opt-in parameter on a Solver / Domain Settings node.
//
// ★★★ `in_use` false does NOT mean "zero". It means this graph has no opinion
// about the parameter and will not write it. Collapsing the two would make an
// untouched dial overwrite an authored value with a number nobody chose.
struct SimNodeField {
    std::string key;          // the same name readParameter/writeParameter use
    bool        in_use = false;
    float       value = 0.0f;
    // Applying this field would discard the accumulated simulation state.
    // Reported per field so the prompt can name the one dial responsible.
    bool        requires_restart = false;
};

struct SimNodeInfo {
    uint32_t    id = 0;
    // The implicit node naming this graph's owner. It cannot be retargeted, so a
    // panel should draw it pinned rather than offering an editable name field.
    bool        is_owner_node = false;
    std::string type_id;
    std::string display_name;
    bool        enabled = true;
    int         input_count = 0;
    int         output_count = 0;
    std::string domain;      // DomainRef nodes
    std::string channel;     // Field nodes
    std::string source;      // "grid" | "attribute"
    // Field Inspect only. ★ `stats_available` false means the value could NOT be
    // measured; it is not the same as a field that measured zero.
    bool     has_stats = false;
    bool     stats_available = false;
    uint32_t particle_count = 0;   // elements measured
    // ★★ The backing array can be LONGER than the particle count — a granular
    // array outlived six removed particles on 2026-08-17. `array_in_sync` false
    // means the solver's arrays disagree with each other; the statistics above
    // still describe the live particles only.
    uint32_t array_size = 0;
    bool     array_in_sync = true;
    // ★★★ Surface Inspect only. False means the reading is the host mirror as of
    // the last readback — or, before any readback, the INITIALISATION values.
    // Measured 2026-08-17: fuel_remaining = -1 across a whole crate is the
    // "not seeded yet" sentinel, not a fuel level.
    bool     host_fresh = true;
    // ★ double: substance_tag is a uint32 identity and a float rounds it into a
    // DIFFERENT identity past 2^24 (measured: ...163 read back as ...160).
    double   min_value = 0.0;
    double   max_value = 0.0;
    double   mean_value = 0.0;
    // Cache node only. ★★★ `cache_stale` true means a cache EXISTS and was built
    // from a DIFFERENT authored config — it still serves frames, and they
    // describe a scene that no longer exists. Nothing else tells it apart from a
    // healthy cache, which is how stale physics reaches a render.
    bool     has_cache_status = false;
    bool     cache_valid = false;
    bool     cache_baking = false;
    bool     cache_stale = false;
    uint32_t cache_ram_frames = 0;
    // Solver / Domain Settings nodes. Empty for every other node type.
    // ★ Published so a script can DISCOVER which parameters a node offers
    // instead of reading the source — the same reason the attribute naming
    // layer exists.
    std::vector<SimNodeField> fields;
};

// ── Editor view state (rt.editor) ───────────────────────────────────────────
//
// ★★★ Not a hole in the "panels are not scripted" rule — a correction to what
// that rule was protecting. Drawing is exempt because a draw call has no meaning
// outside a frame's draw context, and `rt.ui` (register your own panel, emit
// widgets) stays in-process for exactly that reason. But which editor is OPEN is
// not a draw call, it is a VALUE, and leaving it unreadable made agents
// structurally blind to this repository's most expensive failure class: the
// panel disagreeing with the core. `Volume` as a default made the panel a liar;
// the gas shader reader answered from a field the writer never touched. Neither
// is visible to a caller that can only read the solver.
//
// ★★ What is deliberately NOT here: driving widgets ("click the button labelled
// X"). That would make labels load-bearing, break on every restyle, and restore
// the UI as an authority. If a button does something, that something needs its
// own API — which is rule 1, not an exception to it.
struct EditorState {
    // "none" | "dope_sheet" | "graph_editor" | "audio" | "audio_mixer" | "console" | "assets" |
    // "simulation" | "geometry" | "material" | "terrain" | "anim_graph"
    std::string bottom_editor;
    // "simulation" | "geometry" | "material" | "terrain" | "animation"
    std::string node_editor_domain;
    bool        node_editor_open = false;   // the Nodes window itself is showing
    // ★★★ EVERY bottom editor currently showing, not just the first one found.
    // `bottom_editor` above names one, and a reader that only ever names one
    // cannot report the failure it is most likely to be asked about: two panels
    // open at once because an exclusivity rule was routed around. A reader that
    // structurally cannot see a defect is the same trap as the gas shader reader
    // that answered from a field its writer never touched.
    std::vector<std::string> open_editors;
    // Which SCOPED simulation graph the Nodes canvas is on: "object" | "domain"
    // | "world", plus the owner's name (empty for world, and empty for the
    // other two when nothing has been picked yet). Reported even when the Nodes
    // window is closed — it is the selection, not a property of the window.
    std::string sim_graph_scope;
    std::string sim_graph_owner;
};
EditorState editorState();
Result setBottomEditor(const std::string& name);
Result setNodeEditorDomain(const std::string& name);
// ★ Selecting a scope does not require a graph to exist there: the panel draws
// an explicit empty state, which is how a user reaches graph creation at all.
Result setSimGraphScope(const std::string& scope, const std::string& owner);

// ── rt.perf: where the time went, as values ─────────────────────────────────
//
// ★★★ A timing that only reaches the Scene Log is not a measurement this project
// can use. The single maintainer cannot sit in front of every build, and an
// agent driving the app over IPC cannot read the log at all — so the previous
// mesh profiler (MeshProfileTimer.h, macro compiled out to `((void)0)`) produced
// exactly zero readable numbers. Sections are values now.
//
// ★ Section names are stable strings written by whoever performs the work, so a
// caller reads a phase by name rather than by guessing at ordering:
//   terrain.graph.evaluate / .height / .aux_outputs / .finalize_mesh
//   terrain.mesh_fill / .create / .update / .publish_fields
//   terrain.splat_resize
//   Renderer::rebuildBVH(...) / Renderer::rebuildBackendGeometry(GPU)
//
// ★★ Reading does NOT go through the frame-loop queue (see PerfProfile.h): the
// most useful moment to ask what a build is spending its time on is while the
// UI thread is busy, and an enqueued read would wait behind that exact work.
struct PerfSection {
    std::string name;
    double   last_ms = 0.0;
    double   total_ms = 0.0;
    double   max_ms = 0.0;
    uint64_t count = 0;
    double   last_rss_delta_mb = 0.0;   // working-set delta across the scope
    double   rss_after_mb = 0.0;
    // ★ false ise iki rss alani da YOKLUKTUR, "0 MB olctum" DEGIL. Kare basina
    //   kosan bolumler (loop.*) calisma setini bilerek olcmez: olcumun kendi
    //   maliyeti olculen bolumun anlamli bir yuzdesi olurdu.
    bool     rss_measured = true;
    uint64_t seq = 0;                   // monotonic write order, newest highest
};
// Newest write first.
std::vector<PerfSection> perfSections();
bool perfSection(const std::string& name, PerfSection& out);
Result perfReset();
// Mirror completed sections into the Scene Log as well. Off by default.
Result perfSetLogging(bool enabled);
bool perfLogging();

// -- GPU kernel timing: what the solver actually spends on the device ---------
//
// ★★★ THE ROWS ABOVE MEASURE THE CPU, AND FOR THE SIMULATION THAT STOPPED
// BEING THE SAME THING. When the gas chain became device-resident the stages
// stopped calling synchronize(), so a host timer around a stage now measures
// how long it took to ENQUEUE that stage, not how long the GPU spent on it.
// The work does not disappear — it is billed to whichever later stage happens
// to synchronize. The observed shape was a body-force row reading 0.03 ms while
// the pressure row grew by the same amount, which reads like a ranking and is
// not one.
//
// These numbers come from timestamps the DEVICE writes around each dispatch,
// so they stay true wherever the submission boundary falls. Keyed by kernel
// name and summed over every dispatch since the last reset.
//
// ★ Off by default. Enable, step the frames you care about, then read with
//   reset=true. Do NOT read in the same batch as the frame that feeds it: the
//   counter you read would be the previous interval's.
struct GpuKernelTime {
    std::string kernel;
    double   ms = 0.0;      // total device time since the last reset
    uint32_t calls = 0;     // dispatches that produced `ms`
    std::vector<double> samples_ms; // Bounded samples for Player compute passes.
};
struct GpuKernelTimingReport {
    bool supported = false;   // false = the compute queue has no timestamps,
                              // which is ABSENCE, not "measured zero"
    bool enabled = false;
    std::vector<GpuKernelTime> kernels;  // descending by ms
    double total_ms = 0.0;
};
GpuKernelTimingReport gpuKernelTimings(bool reset, bool wetPaintFallback = false);
Result setGpuKernelTiming(bool enabled, bool wetPaintFallback = false);

// -- GPU memory: who holds the VRAM ------------------------------------------
//
// *** The driver's number (vram_usage_bytes) is process-wide: with a dedicated
// viewport VkDevice and a render VkDevice on one card it cannot say which of
// them is full. These are the app's own allocation records per device and per
// purpose. untracked_bytes = usage - tracked: CUDA/OptiX, simulation compute,
// the exposure meter and driver overhead live there. It is only a reading when
// vram_measured is true.
struct GpuMemoryCategory {
    std::string name;             // geometry, accel_struct, scratch, texture, render_target, other
    uint64_t device_local_bytes = 0;
    uint64_t host_bytes = 0;      // host-visible heaps (staging, readback)
    uint32_t allocations = 0;
};
struct GpuMemoryDevice {
    std::string role;             // "render" or "viewport"
    std::string backend;          // "vulkan", or the backend name when not Vulkan
    bool tracked = false;         // false: no VulkanDevice, categories are absent
    uint64_t device_local_bytes = 0;
    uint64_t host_bytes = 0;
    uint32_t allocations = 0;
    std::vector<GpuMemoryCategory> categories;
    bool compaction_supported = false;
    uint64_t compacted = 0;
    uint64_t compaction_skipped_skinned = 0;   // skinned BLAS rebuild in place; left at build size
    uint64_t compaction_failures = 0;
    uint64_t compaction_bytes_before = 0;   // of the compacted BLAS only
    uint64_t compaction_bytes_after = 0;
};
struct GpuMemoryReport {
    std::string simulation_memory_json = "{}";
    bool vram_measured = false;
    uint64_t vram_usage_bytes = 0;
    uint64_t vram_budget_bytes = 0;
    uint64_t tracked_device_local_bytes = 0;
    int64_t untracked_bytes = 0;
    bool blas_compaction_enabled = true;
    std::vector<GpuMemoryDevice> devices;
};
// Touches the backends: call on the frame-loop thread.
GpuMemoryReport gpuMemoryReport();
// Process-wide; applies to BLAS built from now on (rebuild to see the effect).
Result setBlasCompaction(bool enabled);

void initSimulationNodes();   // register types + install the attribute resolver

// ── Scoped simulation graphs ────────────────────────────────────────────────
//
// Decision record: docs/dev/SIMULATION_NODE_OBJECT_MODEL.md, section 8 steps 1-2.
//
// ★★★ A graph belongs to a NAMED scene entity: an object, a domain, or the
// world. There is no "the" simulation graph any more, and — deliberately — no
// optional scope argument. "Use the active domain" is exactly the silent
// assumption this repository keeps paying for: the call succeeds, configures a
// different entity, and no later reading contradicts it.
//
// scope is "object" | "domain" | "world"; owner is the entity's name, and is
// ignored for "world" because there is only one.
struct SimGraphRef {
    std::string scope;
    std::string owner;
    uint32_t    node_count = 0;
    // The implicit node naming this graph's owner. 0 means the scope has none —
    // World, which has no owner node by design (there is only one world, so
    // there is no name to pick between; see section 8 step 4).
    uint32_t    owner_node = 0;
    // ★★★ The named entity is GONE, but the graph is still here. Removing a
    // domain drops its graph at that one call site; objects are deleted through
    // several paths (command history, UI, project load), so instead of claiming
    // to have hooked them all this is MEASURED and reported. A stranded graph
    // still draws and still accepts edits while driving nothing — the fracture
    // UI state shape — and a flag nobody can read is how that stays invisible.
    bool        owner_missing = false;
};
std::vector<SimGraphRef> simGraphList();
// Idempotent: creating an existing graph succeeds and changes nothing. Fails
// when the named entity does not exist, so a typo cannot produce a live graph
// that drives nothing.
Result simGraphCreate(const std::string& scope, const std::string& owner);
Result simGraphDelete(const std::string& scope, const std::string& owner);

// ★★★ The editor panel draws THIS object; it does not keep a copy. A panel that
// mirrors state the core owns is how the fracture UI cache outlived a scene
// change and how the panel came to disagree with the solver — so the drawing
// surface is given the original, never a snapshot.
//
// ★★ Returns null when no graph exists for the scope. The panel must say so
// rather than fall back to another graph: showing one owner's nodes under
// another's name is the panel-lies failure this layer exists to end.
// Forward-declared to keep solver/node headers out of the API header (D.4).
NodeSystem::Sim::SimulationNodeGraph* simulationGraph(const std::string& scope,
                                                      const std::string& owner);
// Discoverability, which is the whole point of the naming layer: until now the
// only way to learn an attribute existed was to read the solver source.
std::vector<std::string> simListAttributes(const std::string& domain);
// Same, for per-object surface (MSF) attributes: temperature, char, melt,
// surface_water_kg_m2, fuel_remaining, mass_loss. N5.
std::vector<std::string> simListSurfaceAttributes(const std::string& object);

// ── Unified attribute discovery + measurement (rt.attr) ─────────────────────
//
// Decision record: docs/dev/SIMULATION_NODE_OBJECT_MODEL.md, section 9.5-9.6.
// `simListAttributes`/`simListSurfaceAttributes` above are the domain/object
// halves of the SAME naming layer, kept split because that is how the panel's
// Field Inspect / Surface Inspect node pickers happen to consume them. This is
// the one script/IPC surface that merges them, and adds the half that never
// had a caller-facing path at all: measuring a named attribute did not exist
// outside placing a Field/Surface Inspect node in a graph and evaluating it.
//
// scope is "object" | "domain" | "world"; id is the entity's name, ignored for
// "world" because there is only one.
struct AttrStatsInfo {
    // ★ false means the value could NOT be measured — no live particles, no
    // MSF field, unknown name. Not the same as a field that measured zero;
    // collapsing the two is the "a default is not a measurement" mistake.
    bool     available = false;
    uint32_t count = 0;         // elements actually counted
    uint32_t array_size = 0;    // backing array length
    bool     in_sync = true;    // array_size == count; false = solver arrays disagree
    double   min_value = 0.0;
    double   max_value = 0.0;
    double   mean_value = 0.0;
};
std::vector<std::string> listAttributes(const std::string& scope, const std::string& id);
Result getAttributeStats(const std::string& scope, const std::string& id,
                         const std::string& name, AttrStatsInfo& out);
// ★ clear() empties the canvas but re-seeds the owner node: a scoped graph is
// never ownerless, because a node authored on an ownerless canvas would name
// nothing.
Result simGraphClear(const std::string& scope, const std::string& owner);
Result simGraphAddNode(const std::string& scope, const std::string& owner,
                       const std::string& type_id, uint32_t& out_id);
Result simGraphSetNodeText(const std::string& scope, const std::string& owner,
                           uint32_t node_id, const std::string& key,
                           const std::string& value);
Result simGraphSetNodeValue(const std::string& scope, const std::string& owner,
                            uint32_t node_id, const std::string& key, float value);
Result simGraphConnect(const std::string& scope, const std::string& owner,
                       uint32_t from_node, int from_pin,
                       uint32_t to_node, int to_pin);
SimGraphEvaluation simGraphEvaluate(const std::string& scope, const std::string& owner);
// ★★★ Returns a Result, not just the vector. An empty list from a graph that
// was never found is indistinguishable from a graph that genuinely has no
// nodes — "a default is not a measurement", and here the default would tell a
// caller its typo'd owner name was fine. Measured 2026-08-18: the test that
// asserted an unknown owner is refused caught exactly this.
Result simGraphNodes(const std::string& scope, const std::string& owner,
                     std::vector<SimNodeInfo>& out_nodes);

// N3 — applying the graph as an OVERRIDE layer.
//
// ★★★ Overrides are reversible by construction: the authored value is captured
// before the first write of a key and restored by simGraphClearOverrides().
// A graph never mutates authored data (plan B.5) — solver configuration is
// runtime state and has to stay resettable to frame 0.
struct SimApplyResult {
    bool     ok = false;
    uint32_t applied = 0;
    uint32_t overrides_held = 0;     // keys whose authored value we are holding
    // Parameters that need a simulation restart, when the caller did not allow
    // one. ★ Refused and reported, never applied quietly: a graph edit must not
    // discard a running simulation on its own.
    std::vector<std::string> refused;
    std::vector<std::string> failed;
};
SimApplyResult simGraphApply(const std::string& scope, const std::string& owner,
                             bool allow_restart);
// ★★★ The override layer is deliberately NOT scoped. It is keyed by the entity
// and parameter actually written, so it already spans graphs — and restoring
// "only this graph's" overrides is not a thing the solver can do: two graphs
// that wrote the same key hold one authored value between them. Scoping the
// restore would leave whichever graph cleared second unable to put anything
// back, silently stranding an authored value.
Result   simGraphClearOverrides();   // restores every captured authored value
uint32_t simGraphOverrideCount();

// N4 — couplings, and the reason this phase exists.
//
// ★★★ The graph DECLARES couplings; stepGridDomains decides the order they
// actually run in. Both are reported here so they can be compared. A graph that
// showed a chosen order while the solver ran a different one would look like
// control and be a lie — and "producer ≠ consumer" is already one of this
// repository's recurring failure classes.
struct SimCouplingEntry {
    std::string coupling;        // "fluid_to_gas", "gas_to_fluid_ignition", ...
    std::string producer;        // actual entries only: which system wrote
    std::string consumer;        // actual entries only: which system read
    std::string source_domain;
    std::string target_domain;
    bool        active = false;
    uint32_t    source_node = 0; // declared entries only
    // Which graph declared it (declared entries only). A coupling joins two
    // domains, so the report spans every scope and has to say where each
    // declaration came from.
    std::string scope;
    std::string owner;
};
struct SimCouplingReport {
    std::vector<SimCouplingEntry> declared;   // graph order
    std::vector<SimCouplingEntry> actual;     // solver execution order
    // ★ false means the solver was never asked — no particle system exists. An
    // empty `actual` with traced == true means "stepped, and nothing coupled",
    // which is a measurement. Without this flag the two are indistinguishable.
    bool traced = false;
    bool order_matches = true;
    std::vector<std::string> declared_not_running;
    std::vector<std::string> running_not_declared;
};
SimCouplingReport simGraphCouplings();

// Per-step physical transfer ledger. Mass is kg, energy is joules and momentum
// is kg*m/s. It reports what the solver actually transferred, never authored
// intent.
struct MatterExchangeEntry {
    uint64_t event_id = 0;
    std::string kind;
    std::string source;
    std::string target;
    std::string substance;
    double source_mass_kg = 0.0;
    double target_mass_kg = 0.0;
    double source_energy_j = 0.0;
    double target_energy_j = 0.0;
    double latent_required_j = 0.0;
    double latent_accounted_j = 0.0;
    Vec3 source_momentum_kg_m_s;
    Vec3 target_momentum_kg_m_s;
};
struct MatterExchangeReport {
    bool traced = false;
    uint64_t step = 0;
    std::vector<MatterExchangeEntry> exchanges;
    double source_mass_kg = 0.0;
    double target_mass_kg = 0.0;
    double mass_error_kg = 0.0;
    double source_energy_j = 0.0;
    double target_energy_j = 0.0;
    double latent_required_j = 0.0;
    double latent_accounted_j = 0.0;
    double energy_error_j = 0.0;
};
MatterExchangeReport matterExchangeReport();

// ── Measured interaction: which forces/colliders geometrically reach a domain
//
// Decision record: SIMULATION_NODE_OBJECT_MODEL.md section 9.6 stage 3 (and
// 1.3/9.1: a force field and a collider carry no `domain` field, and that is
// the correct ontology — force is spatial, not declared to a region). The only
// honest answer to "does this affect that domain" is a geometric overlap of
// world-space bounds, never a name lookup, so this is a REPORT, not a link a
// script can author.
struct SimIntersectionEntry {
    std::string name;
    std::string kind;          // "force" | "collider"
    bool        intersects = false;
    // ★ false when this entry's world extent could not be bounded from the
    // fields available (a mesh_sdf/convex/mesh_bvh collider carries no box in
    // SimulationColliderInfo) — reported as unmeasurable, never guessed as
    // non-intersecting. Same shape as "false, NOT zeros" elsewhere in this file.
    bool        measurable = true;
};
Result simDomainIntersections(const std::string& domain,
                              std::vector<SimIntersectionEntry>& out);

// N6 — the bake, and the state a script needs to reason about it.
//
// ★★ "Bake" in this application is not a hidden background job: playing the
// timeline caches each frame in RAM, and bakeSimulation() writes a deterministic
// disk cache for a frame range. Both already exist; what was missing was any way
// to SEE the result from outside.
//
// ★★★ Three states look identical from the outside and are not: nothing baked
// yet, a bake running, and a bake INVALIDATED because the authored config
// changed. The last is the one that silently makes a render use stale physics,
// and it is invisible without the signature.
struct SimCacheStatus {
    bool     valid = false;          // a disk bake is bound and usable
    bool     baking = false;         // a cooperative bake is running right now
    std::string cache_dir;           // empty when the bake is RAM-only
    uint32_t ram_frames = 0;         // frames held in the timeline scrub cache
    int      first_frame = 0;
    int      last_frame = 0;
    bool     has_range = false;      // false when ram_frames == 0
    uint64_t config_signature = 0;   // authored config hash the cache was built from
    // Cached frames up to this one were simulated before a live edit that kept
    // the past (a force field changed mid-run): replaying them shows the OLD
    // setup. -1 = none. predates_edit_reason names the edit.
    int      predates_edit_frame = -1;
    std::string predates_edit_reason;
    // ★★★ MEASURED SIZE, and the reason the cap is now in bytes. The scrub
    // cache used to be bounded by a FRAME COUNT, which bounds memory only if a
    // frame has a fixed size — at 64^3 a frame is ~4 MiB and 600 frames is
    // 2.4 GiB, at 160x248x160 the same 600 frames is 137 GiB. The old RAM
    // estimator also excluded grid states outright, so the one number a script
    // or the UI could read was blind to the largest consumer by two orders of
    // magnitude. `ram_bytes` covers the compressed grid cache; `budget_bytes`
    // is the ceiling at which capture stops accepting new frames.
    uint64_t ram_bytes = 0;
    uint64_t budget_bytes = 0;
    // ★ Capture REFUSES past the budget rather than evicting: a scrub cache that
    // silently drops frames the user believes are baked reads as "the sim
    // changed when I scrubbed back", which is indistinguishable from a solver
    // bug. True means frames in the baked range may be missing for that reason.
    bool     budget_reached = false;
};
Result simCacheStatus(SimCacheStatus& out);
// Blocking on purpose: baking is an explicit action, and the caller asked for
// it. The interactive UI uses the cooperative begin/tick path instead.
Result simBake(const std::string& cache_dir, int start_frame, int end_frame,
               float fps);
// ram_only drops the RAM timeline frames but keeps the disk bake bound, so the
// next timeline read comes FROM DISK. Playback prefers RAM, which carries more
// state than the disk format; without this a test of the disk path would read
// the RAM frame and pass whatever the file contains.
Result simClearCache(bool ram_only = false);

// ---------------------------------------------------------------------------
// Project and timeline. Project loading is synchronous and clears selection +
// undo history because commands from the previous scene must never survive.
// Passing an empty path to saveProject() saves to the current project path.
// setFrame() schedules normal TimelineWidget evaluation in the same UI frame.
// ---------------------------------------------------------------------------
std::string currentProjectPath();
Result saveProject(const std::string& filepath = {});

// Autosave. Ayar, geri yukleme yolu ve Hub dugmesi vardi; dosyayi YAZAN
// kimse yoktu (2026-09-16). Status yalnizca ayari degil SONUCU raporlar:
// write_count 0 iken skipped_unmodified buyuyorsa arizali olan autosave
// degil, `is_modified` bayragidir.
struct AutosaveStatus {
    bool enabled = false;
    int interval_sec = 0;
    std::string path;
    bool file_exists = false;
    uint64_t file_bytes = 0;
    double seconds_since_last_write = -1.0;
    double seconds_until_next = -1.0;
    double last_write_ms = 0.0;
    std::string last_reason;
    bool last_ok = false;
    std::string last_error;
    uint64_t write_count = 0;
    uint64_t skipped_unmodified = 0;
    bool scene_is_modified = false;
    bool writing = false;        // an interval write is running in the background
};
Result autosaveNow(const std::string& reason, AutosaveStatus& out);
Result autosaveStatus(AutosaveStatus& out);
// Persisted autosave preferences. Unset fields are left alone; an interval
// outside [30, 86400] s is rejected, not clamped. Returns the new status.
Result setAutosaveSettings(std::optional<bool> enabled, std::optional<int> interval_sec,
                           AutosaveStatus& out);

// OptiX birikim aleti. "Sayac ilerliyor ama goruntu birikmiyor" sorusunu
// cevaplar: wipe_count, accumulated_samples'tan BAGIMSIZ sayilir, cunku
// cozunurluk dalinda tampon sifirlanirken sayac sifirlanmaz -- yani ikisi
// birbirini yalanlar ve hangisinin dogru oldugu ancak silinmeyi sayarak bilinir.
struct OptixAccumStatus {
    bool available = false;         // OptiX backend etkin degilse false
    int accumulated_samples = 0;
    uint64_t wipe_count = 0;        // tampon kac kez sifirlandi
    uint64_t wipe_resolution = 0;   // bunlarin kaci cozunurluk degisimi yuzunden
    uint64_t wipe_camera = 0;       // kamera degisimi dali (AYRI mekanizma: memset)
    int last_wipe_from[2]{0, 0};
    int last_wipe_to[2]{0, 0};
    // Birikim tamponunun KENDISINDEN okunan ornek sayisi (.w). Host sayaci
    // ile bunun ayrismasi arizanin ta kendisidir: sayac 35 derken buffer_w 1
    // ise birikim yazilmiyor demektir.
    bool  buffer_w_read = false;
    float buffer_w_mean = -1.0f;
    float buffer_w_max = -1.0f;
    float buffer_w_center = -1.0f;
    bool  adaptive_sampling = false;
    int   min_samples = 0;
    float variance_threshold = 0.0f;
    int   samples_per_pixel = 0;
    // Cekirdegin son launch'ta "gecmis ornek yok" gordugu piksel sayisi.
    // Host tarafindaki her okuma, olcmeye calistigi bellegin aynisini kullanir;
    // bu alan o kor noktayi kapatir.
    unsigned int prev_zero_pixels = 0;
    // Aletin KENDISINI dogrulamak icin: okunan bolge ile cizilen bolge.
    // Ayrisiyorlarsa buffer_w_* degerleri yanlis yeri olcuyordur.
    int read_w = 0, read_h = 0, image_w = 0, image_h = 0;
    // resetBuffers() cagri sayisi ve setRenderParams kapisini ACAN alan.
    // Ikisi birlikte okunur: kapi her kare aciliyorsa neden buradadir.
    uint64_t reset_buffers_calls = 0;
    uint64_t set_render_params_calls = 0;
    std::string set_render_params_reason;
    // ★ 719 YAPISKANDIR: baglam bozulunca her cagri onu dondurur, yani hatanin
    //   raporlandigi satir kokeni GOSTERMEZ. Bu iki alan ilk gorulen hatayi ve
    //   nerede gorunduğunu tutar.
    int first_cuda_error = 0;
    std::string first_cuda_error_site;
};
Result optixAccumStatus(OptixAccumStatus& out);

// TDR / cihaz kaybi kurtarma aleti. `viewport_alive` bir POINTER kontrolu
// degildir tek basina yeterli degildir -- rebuild_pending ile birlikte okunur.
struct ViewportRecoveryStatus {
    bool viewport_alive = false;      // g_viewport_backend != nullptr
    bool rebuild_pending = false;     // cihaz kaybindan sonra yeniden kurulmayi bekliyor
    int  device_lost_count = 0;       // oturum boyunca kac kez cihaz kaybedildi
    int  rebuild_attempts = 0;        // kac kez yeniden kurmayi denedik
    double gate_remaining_ms = 0.0;   // >0 ise surucunun sifirlanmasini bekliyoruz
    int  consecutive_losses = 0;      // ART ARDA kayip -- dongu gostergesi
    bool given_up = false;            // butce doldu, otomatik kurtarma durdu
    int  max_streak = 0;              // butce degeri
};
Result viewportRecoveryStatus(ViewportRecoveryStatus& out);
// "Biraktim" durumunu temizler ve bir deneme daha planlar. TDR'yi ureten is
// sahnede duruyorsa bu yeni bir surucu sifirlamasi demektir -- o yuzden
// otomatik degil, ISTEK uzerine.
Result viewportRetryDeviceRecovery();
Result openProject(const std::string& filepath);
int currentFrame();
Result setFrame(int frame);
// Authored timeline range [start_frame, end_frame] (saved with the project).
// setFrame refuses frames outside it rather than silently clamping.
Result setTimelineRange(int start_frame, int end_frame);

// ---------------------------------------------------------------------------
// Keyframes (Faz 3c). Inserts a transform key on the object's timeline track at
// `frame`. channel is "location" | "rotation" | "scale"; value is that channel's
// full Vec3 (rotation in Euler degrees). An existing key at the same frame keeps
// its other channels — only the named channel is (re)written. Not undoable;
// treated like other bulk-authoring API writes. Schedules a re-render.
// ---------------------------------------------------------------------------
Result insertKeyframe(const std::string& object_name, const std::string& channel,
                      int frame, const Vec3& value);
Result removeKeyframe(const std::string& object_name, int frame);
std::vector<int> listKeyframes(const std::string& object_name);

// ---------------------------------------------------------------------------
// Skeletal animation playback (Faz 5.6c, implemented in RtApiAnim.cpp).
//
// ⚠️ SCOPE — this is deliberately the PLAYBACK + PARAMETER half only. Animation
// node-graph TOPOLOGY (add/link/remove nodes, state machines, blend spaces) is
// NOT exposed, because the layer underneath it is still moving:
//   * three playback paths coexist (node graph, Ozz runtime, AnimationController)
//     selected by useAnimGraph / preferOzzRuntime, and preferOzzRuntime is true;
//   * the Ozz runtime is a declared future migration and today a stub
//     (buildStubAnimationSet / IntegrationState::StubReady), so the pose and
//     skeleton model can still change underneath a frozen API;
//   * AnimationNodeGraph is NOT a NodeSystem::GraphBase — it owns its own node
//     and link vectors, so rt.nodes cannot address it without either an
//     invasive refactor or a second node-scripting dialect.
// What IS exposed here keeps its meaning whichever runtime wins: characters,
// clips, transport (play/stop/pause/time/speed/loop) and graph parameters.
// Revisit topology once the runtime question is settled and AnimationNodeGraph
// shares the common graph base.
//
// Characters are addressed by import name (ImportedModelContext::importName).
// `layer` indexes the controller's animation layers (0..3); layer 0 is the base
// layer. Not undoable — playback is transport state, like the timeline frame.
// ---------------------------------------------------------------------------
struct AnimCharacterInfo {
    std::string name;                 // import name, the handle for every call
    bool has_animation = false;
    int clip_count = 0;
    int bone_count = 0;               // weighted bones
    bool uses_graph = false;          // node graph instead of the clip controller
    std::string graph_asset_key;
    bool graph_follows_timeline = false;
    bool root_motion = false;
    std::string root_motion_bone;     // empty = auto detect
    // What the runtime actually uses: the override, or the auto-detected bone
    // of the first clip. cycle_travel is that bone's travel over one loop in
    // its parent space (the per-loop step root motion adds); travel_valid is
    // false when the bone has no position keys, i.e. root motion cannot move.
    std::string root_motion_resolved_bone;
    Vec3 root_motion_cycle_travel = Vec3(0.0f, 0.0f, 0.0f);
    bool root_motion_travel_valid = false;
    bool visible = true;
};

struct AnimClipInfo {
    std::string name;
    float duration_seconds = 0.0f;
    float ticks_per_second = 24.0f;
    bool loop = true;
    int start_frame = 0;
    int end_frame = 0;
};

// ---------------------------------------------------------------------------
// RAW IMPORTED CLIPS — SceneData::animationDataList, before any controller.
//
// ★★★ This is the acceptance instrument for replacing the Assimp importer.
// AnimClipInfo above describes what a CHARACTER's AnimationController plays;
// this describes what the LOADER actually produced, which is the thing that has
// to stay identical when the loader is swapped. The brief's acceptance rule is
// "the same .glb must give the same vertex/triangle/joint/CHANNEL counts on the
// old and new path" - without a script-readable channel/key count there is no
// way to state that as a number, and "looks like it still animates" is not a
// measurement.
//
// It is also what makes Faz 0 (the animation KEY TYPE migration) checkable:
// that phase must change nothing, so every count here must be byte-identical
// before and after it.
// ---------------------------------------------------------------------------
struct AnimSourceClipInfo {
    std::string name;
    std::string model_name;         // import prefix this clip came in with
    double   duration_ticks = 0.0;  // AnimationData::duration, in TICKS
    double   ticks_per_second = 0.0;
    double   duration_seconds = 0.0;// derived; 0 when ticks_per_second is 0
    int      start_frame = 0;
    int      end_frame = 0;
    // Channel = one animated node name present in that key map.
    uint64_t position_channels = 0;
    uint64_t rotation_channels = 0;
    uint64_t scaling_channels = 0;
    uint64_t position_keys = 0;     // summed over all channels
    uint64_t rotation_keys = 0;
    uint64_t scaling_keys = 0;
    double   first_key_time = 0.0;  // min key time in ticks across all channels
    double   last_key_time = 0.0;   // max key time in ticks
};

// Per-node breakdown, only filled when the caller asks for it: a rigged
// character has hundreds of nodes and the totals above answer most questions.
struct AnimSourceChannelInfo {
    std::string node_name;
    uint64_t position_keys = 0;
    uint64_t rotation_keys = 0;
    uint64_t scaling_keys = 0;
};

Result listAnimSourceClips(std::vector<AnimSourceClipInfo>& out);

// `clip_name` empty = the first clip. Returns channels sorted by node name so
// two runs are diffable without post-processing.
Result listAnimSourceChannels(const std::string& clip_name,
                              std::vector<AnimSourceChannelInfo>& out);

struct AnimPlaybackInfo {
    std::string clip;
    bool playing = false;
    bool paused = false;
    bool blending = false;
    float time = 0.0f;                // seconds into the clip
    float normalized_time = 0.0f;     // 0..1
    int layer = 0;
};

// Characters this module can actually DRIVE — imports that own an AnimationController.
// A static mesh import (cube, plane) also has an ImportedModelContext but no controller, and
// listing those made the obvious loop over characters() fail on scenes with no animation.
// getAnimCharacter() below is deliberately unfiltered: a name asked for by hand still answers.
std::vector<AnimCharacterInfo> listAnimCharacters();
Result getAnimCharacter(const std::string& character, AnimCharacterInfo& out);
Result listAnimClips(const std::string& character, std::vector<AnimClipInfo>& out);

Result playAnimClip(const std::string& character, const std::string& clip,
                    float blend_seconds = 0.3f, int layer = 0);
Result stopAnimation(const std::string& character, float blend_out_seconds = 0.3f,
                     int layer = 0);
Result setAnimPaused(const std::string& character, bool paused);
Result setAnimTime(const std::string& character, float seconds, int layer = 0);
Result setAnimSpeed(const std::string& character, float speed, int layer = 0);
Result setAnimLoop(const std::string& character, bool loop, int layer = 0);
// Root motion unrolls a looping clip: the root bone gains completed_loops *
// cycle_travel, derived from the clip time (deterministic on the timeline);
// the object's transform is never moved. bone empty = auto detect.
Result setAnimRootMotion(const std::string& character, bool enabled, const std::string& bone);
Result getAnimPlayback(const std::string& character, int layer, AnimPlaybackInfo& out);

// Graph parameters drive the character's animation node graph (its Parameter
// nodes and state-machine transition conditions). They are only meaningful for
// a character whose uses_graph is true; setting them on a clip-driven character
// is reported rather than silently ignored.
Result setAnimGraphFloat(const std::string& character, const std::string& name, float value);
Result setAnimGraphBool(const std::string& character, const std::string& name, bool value);
Result triggerAnimGraphParam(const std::string& character, const std::string& name);
Result getAnimGraphPlayback(const std::string& character, AnimPlaybackInfo& out);

// ★A state machine's LIVE state used to be visible ONLY in the AnimGraph panel,
// which makes the whole node class untestable: a machine pinned to its default
// state, a machine with no transitions authored, and a machine whose state
// inputs are disconnected all look identical from outside (the character just
// keeps playing one clip, or stops). These read the RUNTIME graph — the clone
// the renderer actually evaluates — so a script can assert on what ran, not on
// what the editor asset says should run.
struct AnimStateMachineTransitionInfo {
    std::string from;
    std::string to;
    std::string condition;        // "none" | "bool" | "float_greater" | "float_less" | "trigger"
    std::string parameter;
    float compare_value = 0.0f;
    bool has_exit_time = true;
    float exit_time = 0.9f;
    float blend_time = 0.3f;
};

struct AnimStateMachineStateInfo {
    std::string name;
    bool is_default = false;
    bool is_current = false;
    // A state's pose comes from the node it names, or — for graphs authored before
    // states carried a node id — from the input pin at the state's own index.
    // pose_connected == false means the state evaluates to an EMPTY pose: the
    // character freezes at its last pose and nothing is logged. That is the single
    // most useful bit here, so it is measured rather than assumed.
    unsigned int pose_node_id = 0;
    bool pose_connected = false;
};

struct AnimStateMachineInfo {
    unsigned int node_id = 0;
    std::string current_state;
    std::string target_state;     // empty unless transitioning
    bool transitioning = false;
    float transition_progress = 0.0f;   // 0..1 across the transition's blend time
    std::vector<AnimStateMachineStateInfo> states;
    std::vector<AnimStateMachineTransitionInfo> transitions;
    std::vector<std::string> recent_events;   // newest last; from the graph debug trace
};

Result listAnimStateMachines(const std::string& character,
                             std::vector<AnimStateMachineInfo>& out);

// Jump a state machine straight to `state`, cancelling any running transition —
// the scripted twin of clicking a state in the State Machine panel. node_id 0
// means the character's first state machine.
Result forceAnimState(const std::string& character, const std::string& state,
                      unsigned int node_id = 0);

// ---------------------------------------------------------------------------
// Node graphs (Faz 3d). Builds material / geometry node graphs through the
// shared NodeRegistry (typeId -> factory). graph_type is "material" (addressed
// by material name) or "geometry" (addressed by object nodeName); the named
// graph must already exist. This is graph-construction only: nodes and links
// are created and the graph is marked dirty, but evaluation/apply still runs
// through the normal editor path (open the node editor's Live toggle, or a
// future rt.nodes.evaluate). Pins are addressed by node id + slot index.
// ---------------------------------------------------------------------------
struct NodeTypeDesc {
    std::string type_id;
    std::string category;
    std::string display_name;
    std::string description;
};

struct NodeDesc {
    unsigned int id = 0;
    std::string type_id;
    std::string display_name;
    int input_count = 0;
    int output_count = 0;
};

struct NodePortInfo {
    int index = 0;
    std::string direction;  // input|output
    std::string key;
    std::string name;
    std::string data_type;
    std::string exposure;   // primary|optional|diagnostic
    std::string section;
    bool visible = true;
    bool connected = false;
};

// Graph lifecycle (Faz 5.5b). A material graph is keyed by material name and is
// seeded from that material the way the node editor seeds it; a geometry graph
// is keyed by object nodeName and starts empty. Terrain graphs are owned by the
// TerrainObject and are created by applyTerrainPreset instead.
std::vector<std::string> listNodeGraphs(const std::string& graph_type);
Result createNodeGraph(const std::string& graph_type, const std::string& graph_name);
Result removeNodeGraph(const std::string& graph_type, const std::string& graph_name);

// Applies a graph to what it drives — the step that closes the scripted
// authoring loop (Faz 5.5c). This is NOT terrain's async evaluate: for a
// material it is the editor's own Apply, i.e. fold the constant chains into the
// material, publish the volume branch, compile the spatially-varying chains
// into the per-pixel program, force the one-time geometry pass a Pointiness /
// Attribute read needs, then re-upload material + program and reset
// accumulation. Pushing the material to a device cannot substitute for the
// compile. Geometry graphs run the Geo-DAG apply (swaps the object's mesh);
// terrain graphs keep their async contract and stay with evaluateTerrain.
//
// `warnings` mirrors the editor's diagnostics panel — a successful apply can
// still report that slots shade per-pixel, or that an Attribute name found no
// free slot and compiled to 0.
struct NodeGraphApplyInfo {
    bool ok = false;
    std::vector<std::string> warnings;
    std::vector<std::string> errors;
};

Result applyNodeGraph(const std::string& graph_type, const std::string& graph_name,
                      NodeGraphApplyInfo& out);

std::vector<NodeTypeDesc> listNodeTypes();
Result addNode(const std::string& graph_type, const std::string& graph_name,
               const std::string& type_id, unsigned int& out_node_id);
Result removeNode(const std::string& graph_type, const std::string& graph_name,
                  unsigned int node_id);
Result linkNodes(const std::string& graph_type, const std::string& graph_name,
                 unsigned int from_node, int from_output, unsigned int to_node,
                 int to_input, unsigned int& out_link_id);
Result linkNodesByKey(const std::string& graph_type, const std::string& graph_name,
                      unsigned int from_node, const std::string& from_output,
                      unsigned int to_node, const std::string& to_input,
                      unsigned int& out_link_id);
Result listNodes(const std::string& graph_type, const std::string& graph_name,
                 std::vector<NodeDesc>& out);
Result listNodePorts(const std::string& graph_type, const std::string& graph_name,
                     unsigned int node_id, std::vector<NodePortInfo>& out);
Result setNodePortVisible(const std::string& graph_type, const std::string& graph_name,
                          unsigned int node_id, const std::string& direction,
                          const std::string& port_key, bool visible);

// ---------------------------------------------------------------------------
// Node parameters (Faz 5.1b). A node's scriptable parameters are its input
// pins' default values — the value used when the pin is unconnected. Pins are
// addressed by input-slot index (0-based), matching listNodeParams() order.
// setNodeParam coerces the provided components to the pin's declared data type;
// a linked input keeps its connection and ignores its default during evaluation
// until unlinked. Setting a parameter marks the node (and everything downstream)
// dirty. Not undoable — treated like other bulk graph authoring. Evaluation
// still runs through the normal editor path (same scope note as Faz 3d).
// ---------------------------------------------------------------------------
struct NodeParamValue {
    // Rows: a list of equal-length numeric rows, for node PROPERTIES that are
    // lists - Color Ramp stops [pos, r, g, b], Float Curve points [x, y],
    // RGB Curves "curves.<i>.points". Never a pin value.
    enum class Kind { None, Float, Int, Bool, Vector2, Vector3, Vector4, String, Rows };
    Kind kind = Kind::None;
    float floats[4] = { 0.0f, 0.0f, 0.0f, 0.0f };  // scalar in [0]; vectors fill in order
    int int_value = 0;
    bool bool_value = false;
    std::string string_value;
    std::vector<std::vector<float>> rows;
};

struct NodeParamInfo {
    int index = 0;
    std::string name;
    std::string data_type;   // "float"|"int"|"bool"|"vector2/3/4"|"color"|"string"|...
    bool connected = false;  // a linked input ignores its default during evaluation
    NodeParamValue value;
};

Result listNodeParams(const std::string& graph_type, const std::string& graph_name,
                      unsigned int node_id, std::vector<NodeParamInfo>& out);
Result getNodeParam(const std::string& graph_type, const std::string& graph_name,
                    unsigned int node_id, int pin_index, NodeParamValue& out);
Result setNodeParam(const std::string& graph_type, const std::string& graph_name,
                    unsigned int node_id, int pin_index, const NodeParamValue& value);

struct NodePropertyInfo {
    std::string name;        // dotted serialized path, e.g. "amplitude", "params.iterations",
                             // "curves.2.points" (a list element is addressed by its index)
    std::string data_type;   // float|int|bool|string|rows
    NodeParamValue value;
};

Result listNodeProperties(const std::string& graph_type, const std::string& graph_name,
                          unsigned int node_id, std::vector<NodePropertyInfo>& out);
Result getNodeProperty(const std::string& graph_type, const std::string& graph_name,
                       unsigned int node_id, const std::string& property, NodeParamValue& out);
Result setNodeProperty(const std::string& graph_type, const std::string& graph_name,
                       unsigned int node_id, const std::string& property,
                       const NodeParamValue& value);

// ---------------------------------------------------------------------------
// Mesh Modifiers (Faz 5.2b). Allows adding, querying, updating, removing,
// and applying mesh modifiers (e.g., Catmull-Clark / Simple Subdivision).
// ---------------------------------------------------------------------------
struct ModifierInfo {
    int index = 0;
    std::string name;
    std::string type;       // "catmull_clark", "simple", "smooth"
    bool enabled = true;
    int levels = 1;         // Viewport level
    int render_levels = 2;  // Render level
    float smooth_angle = 0.5f;
};

Result getModifierStack(const std::string& object_name, std::vector<ModifierInfo>& out_stack);
Result addModifier(const std::string& object_name, const std::string& type, const std::string& name,
                   int levels, int render_levels, ModifierInfo& out_mod);
Result removeModifier(const std::string& object_name, int index);
Result updateModifier(const std::string& object_name, int index,
                       const std::string* new_name, const bool* enabled,
                       const int* levels, const int* render_levels,
                       const float* smooth_angle);
Result applyModifier(const std::string& object_name, int index = 0);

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
};

struct FoliageAssetInfo {
    std::string name;
    std::string category;
    std::string relative_path;
};

Result listFoliageAssets(std::vector<FoliageAssetInfo>& out_assets);
Result addLibraryScatterSource(const std::string& group_id_or_name, const std::string& relative_path);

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
};
struct ScatterWindPatch {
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

// ---------------------------------------------------------------------------
// Physics Engine (Faz 5.3a). Rigid Body, Soft Body, and Cloth simulation.
// ---------------------------------------------------------------------------
struct PhysicsBodyInfo {
    std::string object_name;
    std::string kind;        // "rigid", "soft", "cloth"
    std::string render_writeback = "bake"; // "bake" | "transform"
    std::string motion_type; // "dynamic", "static", "kinematic"
    std::string shape;       // "box", "sphere", "capsule", "mesh"
    bool enabled = true;
    float mass = 1.0f;
    float friction = 0.5f;
    float restitution = 0.2f;
    float linear_damping = 0.05f;
    float angular_damping = 0.05f;
    float gravity_scale = 1.0f;
    float soft_stiffness = 0.8f;
    float soft_pressure = 0.0f;
    float soft_damping = 0.05f;
};

Result getPhysicsBody(const std::string& object_name, PhysicsBodyInfo& out_info);
Result addPhysicsBody(const std::string& object_name, const std::string& kind,
                      const std::string& motion_type, const std::string& shape,
                      float mass, PhysicsBodyInfo& out_info,
                      const std::string& render_writeback = "bake");
Result removePhysicsBody(const std::string& object_name);
Result updatePhysicsBody(const std::string& object_name,
                        const std::string* kind = nullptr, const std::string* motion_type = nullptr,
                        const std::string* shape = nullptr, const bool* enabled = nullptr,
                        const float* mass = nullptr, const float* friction = nullptr, const float* restitution = nullptr,
                        const float* linear_damping = nullptr, const float* angular_damping = nullptr,
                        const float* gravity_scale = nullptr, const float* soft_stiffness = nullptr,
                        const float* soft_pressure = nullptr, const float* soft_damping = nullptr,
                        const std::string* render_writeback = nullptr);
Result resetPhysicsSimulation();
// ★★★★ Advances the solver AND the playhead, and claims the timeline for
// the caller until the user takes it back.
//
// It used to advance only the solver. The playhead stayed put, so the frame
// loop saw a rigid state that disagreed with the displayed frame and corrected
// it - resetting the runtime to the rest pose and erasing every scripted step,
// while this call kept returning success. Measured over IPC 2026-08-19:
// 0.29 m of real motion (exactly gravity, read inside one batch), 100% of it
// gone one call later. A caller did real work, was told it worked, measured
// nothing, and had every reason to blame the solver.
//
// The timeline is still the USER's: scrubbing, play or stop drop the claim on
// the spot. What the caller gets is not ownership, it is NOTICE - see
// getSimControlState.
Result stepPhysicsSimulation(float dt = 0.0166667f);

// Who last moved the solvers, and an epoch that changes whenever anything
// does. Read it before and after a measurement: if it moved, the measurement
// is void. Without it a reverted pose and an unmoved body read identically.
struct SimControlStateInfo {
    unsigned long long epoch = 0;
    std::string driver = "none";   // none | user | playback | script
    bool script_driving = false;
    double script_sim_seconds = 0.0;
    int frame = 0;
    bool playing = false;
    // ★★★★ Names of fluid domains the MOST RECENT resetSimulationToStart()
    // wiped and did not refill — a one-shot fluid.seed() domain (the default:
    // no `persistent`/`fluid_reseed_on_reset`), by design, does not survive a
    // reset. That reset runs automatically whenever the scene's sim config
    // signature changes ANYWHERE (e.g. an unrelated new domain), so without
    // this a domain's particles could vanish with no error at all. Empty most
    // of the time; check it after creating a domain if another one just went
    // quiet. See docs/dev/NEXT_BUILD_CHECKS.md §A1.
    std::vector<std::string> dropped_seeds;
    // What the timeline's setup-signature watcher saw the last time the
    // signature moved: the frame, the FIRST signature section that differed
    // from the last matching tick, whether the fluid coupling moved too, and
    // whether the seed-start drift guard kept the bake instead of rewinding.
    bool last_rewind_valid = false;
    int last_rewind_frame = -1;
    std::string last_rewind_part;
    bool last_rewind_absorbed = false;
    bool last_rewind_fluid_affected = false;
    struct RewindEntry {
        int frame = -1;
        std::string first_changed_part;
        bool absorbed = false;
        bool fluid_affected = false;
    };
    std::vector<RewindEntry> rewind_history;  // oldest first, at most 8
};
Result getSimControlState(SimControlStateInfo& out);
Result setPhysicsGravity(Vec3 gravity);
Result getPhysicsGravity(Vec3& out_gravity);

// What a cut actually produced. `shard_objects` is what you hand to
// makePhysicsFractureGroup, and `shard_clusters` is the parallel cluster index
// per shard — same order, same length, so the two cannot drift.
struct FractureResultInfo {
    std::string object;
    std::vector<std::string> shard_objects;
    std::vector<int> shard_clusters;
    int cluster_count = 0;
    // Sites the generator settled on, which is NOT always what was asked for:
    // candidates outside the hull are rejected. Reported so a test can tell
    // "the pattern starved" apart from "the cut failed".
    int site_count = 0;
};

// Cut `node` into Voronoi shards. The object is parked (kept alive, pulled out
// of the scene) and the shards take its place, exactly as the panel does — this
// drives the same generator, so there is one parking/naming/erasing path.
// `pattern`: 0 uniform, 1 impact-clustered, 2 thermal (burn-guided).
Result fractureObject(const std::string& node, int site_count, uint32_t seed,
                      int pattern, int cluster_count, bool exact_surface,
                      float preview_gap, FractureResultInfo& out_info);
// Drop the shards and restore the parked original.
Result unfractureObject(const std::string& node);
// The group names + members "Make Breakable" would create for this object, so a
// script registers the same clusters the panel would.
Result fractureClusterGroups(const std::string& node,
                             std::vector<std::string>& out_groups,
                             std::vector<std::vector<std::string>>& out_members);

struct FractureGroupInfo {
    std::string group;
    int shard_count = 0;
    int broken_count = 0;
    // ★ The authored resistance, in METRES PER SECOND: the velocity change this
    // group absorbs before it comes apart. Mass-free, so one value reads the
    // same on a plank and on a tower leg.
    float base_break_velocity = 0.0f;
    // Summed shard mass [kg]. The two impulse figures below are this times the
    // velocity above, which is the only reason they can be compared against an
    // incoming impulse at all.
    float group_mass_kg = 0.0f;
    float base_break_impulse = 0.0f;      // N.s, = velocity * mass
    float effective_break_impulse = 0.0f; // N.s, after thermal weakening
    bool integrity_weakening = true;
    float integrity_exponent = 1.5f;
    float minimum_threshold_scale = 0.15f;
    float mean_integrity = 1.0f;
    float minimum_integrity = 1.0f;
    float remaining_support_ratio = 1.0f;
    // World centre of the group's shards. Exposed so a test can tell "survived
    // because it was out of range" apart from "survived because it held" — a
    // localisation check that cannot measure distance is really a radius check
    // wearing a strength check's clothes.
    Vec3 world_center = Vec3(0.0f, 0.0f, 0.0f);
    // World AABB size of the group. The pressure bridge derives its impulse from
    // the projection of exactly this box, so when a blast lands harder on a far
    // cluster than a near one, this is the number that explains it — a finely
    // shattered region has smaller boxes and therefore catches less of the front.
    // Without it that observation can only be guessed at from one aggregate.
    Vec3 world_extent = Vec3(0.0f, 0.0f, 0.0f);
    // ★ Where the integrity numbers above came from, so a test can tell a
    // per-cluster reading apart from the whole-object average silently
    // substituted when the cluster's region held no elements. Several clusters
    // reporting the identical mean is the visible symptom of that fallback and
    // reads exactly like uniform damage without these two fields.
    bool integrity_regional = false;
    int integrity_sampled_elements = 0;
};

Result makePhysicsFractureGroup(const std::string& group,
                                const std::vector<std::string>& shard_objects,
                                float break_velocity,   // m/s, times mass = N.s
                                bool integrity_weakening,
                                float integrity_exponent,
                                float minimum_threshold_scale,
                                FractureGroupInfo& out_info,
                                // Node the shards were cut from — the one that
                                // carries the MSF field. Required whenever the
                                // group name differs from the object name (i.e.
                                // any structural cluster), or the group finds no
                                // damage and never thermally weakens.
                                const std::string& source_object = "");
Result getPhysicsFractureGroup(const std::string& group,
                               FractureGroupInfo& out_info);
Result breakPhysicsFractureGroup(const std::string& group, float strength);
Result applyPhysicsFractureImpulse(const std::string& group, Vec3 point,
                                   Vec3 direction, float impulse,
                                   bool& out_triggered);

struct StructuralImpulseInfo {
    uint64_t queued = 0;
    uint64_t consumed = 0;
    uint64_t affected_groups = 0;
    uint64_t fractured_groups = 0;
    float last_peak_pressure_kpa = 0.0f;
    // ★ Now real newton-seconds: pressure x projected area x duration x coupling.
    // Fracture thresholds authored against the old area-free expression are not
    // comparable with these numbers.
    float last_max_impulse = 0.0f;
    float last_projected_area_m2 = 0.0f;
};
Result emitGasPressurePulse(const std::string& domain, Vec3 center,
                            float radius, float peak_pressure_kpa,
                            float duration_seconds, float coupling,
                            uint64_t& out_sequence);
Result getStructuralImpulseInfo(StructuralImpulseInfo& out_info);

struct AshDebrisInfo {
    bool enabled = true;
    uint64_t max_particles = 4096;
    float particles_per_kg = 120.0f;
    float near_distance = 12.0f;
    float far_lod_scale = 0.25f;
    float lifetime_seconds = 5.0f;
    uint64_t alive_particles = 0;
    uint64_t events = 0;
    uint64_t requested_particles = 0;
    uint64_t spawned_particles = 0;
    uint64_t lod_reduced_particles = 0;
    uint64_t budget_rejected_particles = 0;
    float accepted_mass_kg = 0.0f;
    // Debris mass held back by a full particle budget. Budget limits VISUAL
    // detail; it is never allowed to destroy mass, so anything unrepresented
    // waits here for the next event instead of vanishing.
    float reservoir_mass_kg = 0.0f;
};
Result configureAshDebris(bool enabled, uint64_t max_particles,
                          float particles_per_kg, float near_distance,
                          float far_lod_scale, float lifetime_seconds);
Result emitAshDebris(Vec3 center, Vec3 velocity, float mass_kg,
                     float camera_distance, uint32_t seed,
                     uint64_t& out_spawned);
Result getAshDebrisInfo(AshDebrisInfo& out_info);

// ---------------------------------------------------------------------------
// Force fields (Faz 5.6a, implemented in RtApiForceField.cpp). One field drives
// every simulation family at once — gas, particles, cloth, rigid bodies and the
// APIC liquid — through Physics::ForceFieldManager, so this is the highest-
// leverage sim surface a script can reach.
//
// Fields are addressed by ID or by name (`id_or_name`); the manager assigns the
// ID and keeps it stable for the field's lifetime, while names are only uniqued
// on create, so prefer the ID when a script holds a handle across edits.
//
// The write surface is deliberately ONE function: read with getForceField(),
// modify the struct, write it back with updateForceField(). A field carries ~35
// parameters and per-parameter setters would have meant ~35 entry points on
// every layer (facade + binding + IPC dispatch + capability). The bindings turn
// this into a kwargs patch, so from a script it still reads as a partial edit.
//
// NOT undoable — matches the force-field panel, which mutates the manager
// directly. Every mutation runs the panel's own post-edit step: invalidate the
// rigid-body cache and reset CPU + backend accumulation. Skipping that leaves a
// stale simulation cache and a stale image, so a scripted edit would appear to
// do nothing until the next unrelated scene change.
//
// evaluateForceFields() is a read-only probe of the combined field at a point —
// the same evaluation the solvers run. It is what lets a script verify a field
// does what it intends without stepping a simulation.
// ---------------------------------------------------------------------------
struct ForceFieldInfo {
    int id = -1;
    std::string name;
    // wind | gravity | attractor | repeller | vortex | turbulence | curlnoise |
    // drag | magnetic | directionalnoise | thermal
    std::string type = "wind";
    std::string shape = "sphere";     // infinite | sphere | box | cylinder | cone
    // none | linear | smooth | sphere | inverse_square | exponential | custom
    std::string falloff = "smooth";
    bool enabled = true;
    bool visible = true;              // viewport gizmo only, not a force switch

    Vec3 position;
    Vec3 rotation;                    // euler degrees
    Vec3 scale = Vec3(1.0f, 1.0f, 1.0f);
    Vec3 direction = Vec3(0.0f, -1.0f, 0.0f);   // wind / gravity
    Vec3 axis = Vec3(0.0f, 1.0f, 0.0f);         // vortex

    float strength = 1.0f;
    float falloff_radius = 5.0f;      // outer radius where the force reaches 0
    float inner_radius = 0.0f;        // inner radius at full strength

    bool use_noise = false;
    int noise_octaves = 4;
    int noise_seed = 42;
    float noise_frequency = 0.5f;
    float noise_lacunarity = 2.0f;
    float noise_persistence = 0.5f;
    float noise_amplitude = 1.0f;
    float noise_speed = 0.1f;

    float inward_force = 0.0f;        // vortex: spiral pull toward the centre
    float upward_force = 0.0f;        // vortex: lift along the axis (tornado)
    float linear_drag = 0.1f;         // drag: F = -drag * v
    float quadratic_drag = 0.0f;      // drag: F = -drag * v^2

    // thermal: Kelvin added on top of the local ambient at the core, attenuated
    // by the falloff. A Thermal field exerts no force at all — it drives Material
    // State Field surface heating (ignition, char, incandescence) only.
    float thermal_delta_kelvin = 600.0f;
    // thermal: relaxation rate toward ambient + delta inside the field (1/s),
    // for matter parcels and MSF surfaces alike.
    float thermal_rate_per_s = 2.0f;

    // Wind -> APIC liquid coupling. With the drag model on, `strength` is read
    // as the TARGET surface speed (m/s) rather than an acceleration, and only
    // the horizontal band just below the free surface is pushed.
    bool fluid_surface_drag = true;
    float fluid_drag_coupling = 4.0f;
    float fluid_surface_depth = 0.5f;
    float fluid_curl_detail = 0.0f;

    float start_frame = 0.0f;
    float end_frame = -1.0f;          // -1 = never stops
    float phase = 0.0f;

    bool affects_gas = true;
    bool affects_particles = true;
    bool affects_cloth = true;
    bool affects_rigidbody = true;
    bool affects_fluid = true;
};

std::vector<std::string> forceFieldTypes();
std::vector<ForceFieldInfo> listForceFields();
Result getForceField(const std::string& id_or_name, ForceFieldInfo& out);
// Seeds the per-type defaults the panel's "add field" menu uses (noise on for
// turbulence/curl, a cylinder + spiral for vortex, linear drag for drag), so a
// scripted field behaves like one created from the UI.
Result createForceField(const std::string& type, const std::string& requested_name,
                        ForceFieldInfo& out);
Result removeForceField(const std::string& id_or_name);
Result updateForceField(const std::string& id_or_name, const ForceFieldInfo& info);
Result evaluateForceFields(Vec3 world_position, float time, Vec3 velocity, Vec3& out_force);

// ---------------------------------------------------------------------------
// Particle systems (Faz 5.6b, implemented in RtApiParticle.cpp). Emitters,
// solver settings and live statistics for the discrete particle runtime.
//
// ⚠️ Particle COLLIDERS and grid domains are NOT here: they hang off the same
// ParticleSimulationSystem and are already scripted as `simulation collider` /
// fluid domain (RtApiFluid.cpp). Adding a second spelling of them would mean
// two facades mutating one runtime.
//
// Emitters are addressed by INDEX or by name; the index is the position in the
// runtime's emitter list and shifts when an earlier emitter is removed, exactly
// like the panel's list. Names are not uniqued by the runtime, so a name lookup
// returns the first match.
//
// Same one-write-function shape as force fields: read with getParticleEmitter(),
// modify, write back with updateParticleEmitter(); the bindings expose it as a
// kwargs/JSON patch. Not undoable (the panel edits the runtime directly).
//
// ★`burst_count` is one-shot but must NOT be zeroed to "consume" it — the
// runtime tracks that separately so the burst survives serialization and
// replays on rewind. A script that clears burst_count kills the effect on disk.
//
// ★★ Particle roadmap Phase 1: every per-system call takes a trailing
// ParticleSystemRef. Before it, all of them resolved to the ACTIVE system,
// which is the particle panel's selection focus -- so a script could only ever
// address the system created last, and what it edited depended on what a human
// had clicked. An empty ref keeps that default; an explicit ref never falls
// back to the active system, it fails.
//
// Emitters can also be addressed by their stable uid as "uid:<n>" (the uid is
// the saved timeline identity, see ParticleEmitterInfo::uid). Unlike the
// index it survives removal of an earlier emitter and a save/load round trip.
// ---------------------------------------------------------------------------
struct ParticleSystemRef {
    int id = -1;                  // ParticleSystemObject::id (stable); wins when >= 0
    std::string index_or_name;    // panel index or name, used when id < 0
    bool isDefault() const { return id < 0 && index_or_name.empty(); }
};

struct ParticleEmitterInfo {
    int index = -1;
    uint64_t uid = 0;        // stable, saved; address as "uid:<n>". Read-only.
    uint32_t system_id = 0;  // system the emitter was read from. Read-only.
    std::string name = "Particle Emitter";
    std::string source_mode = "point";  // point | object_origin | force_field_origin
    std::string spawn_mode = "center";  // center | object_aabb_surface | mesh_surface
    std::string source_name;            // object / force field the emitter binds to
    bool enabled = true;

    Vec3 point = Vec3(0.0f, 1.0f, 0.0f);
    Vec3 local_offset;
    Vec3 direction = Vec3(0.0f, 1.0f, 0.0f);
    float surface_offset = 0.02f;

    float rate_per_second = 32.0f;
    int burst_count = 0;                // one-shot; see the note above
    float speed = 2.0f;
    float spread = 0.35f;
    float lifetime_seconds = 4.0f;
    float mass = 1.0f;

    // Look over life = the system's appearance profile with this id (see
    // ParticleAppearanceInfo). 0 on add creates a default profile for the
    // emitter; any other value must name a profile of the same system.
    uint32_t appearance_profile_id = 0;
    float size_jitter = 0.0f;           // +/- fraction applied to the profile size
    float angular_velocity = 0.0f;
    float angular_jitter = 0.0f;
    unsigned int seed = 1;

    // Object binding. When set, `point`/`local_offset`/`direction` are
    // parent-LOCAL and the emitter rides the object's full transform —
    // including motion produced by rigid-body physics.
    std::string parent_object;
    std::string velocity_space = "local"; // local|world
    float inherit_velocity = 1.0f;

    // Per-emitter particle -> gas deposit. Off by default, in which case the
    // system-wide rates apply. Fuel is what lets a flying particle IGNITE the
    // gas it passes through.
    bool  override_grid_deposit = false;
    float grid_density_deposit = 0.0f;
    float grid_temperature_deposit = 0.0f;
    float grid_fuel_deposit = 0.0f;
};

// Solver settings are per particle SYSTEM, not per emitter.
struct ParticlePhysicsInfo {
    std::string mode = "spark";        // spark | granular | fluid | gas
    std::string quality = "realtime";  // realtime | preview | offline
    // auto | gpu_required | cpu. gpu_required does not fall back: the step is
    // refused and particle.stats reports step_blocked + gpu_status.
    std::string execution_policy = "auto";
    float particle_radius = 0.04f;
    bool self_collision_enabled = false;
    int solver_iterations = 1;
    int max_neighbors_per_particle = 32;
    float viscosity = 0.0f;
    float cohesion = 0.0f;
    float pressure_stiffness = 0.0f;
    float rest_density = 1000.0f;
    float buoyancy = 0.0f;
    float gravity_scale = 1.0f;
    float vorticity = 0.0f;
    // Particle -> gas grid deposit, per second and per particle. This is what
    // makes debris CARRY fire and smoke instead of being a decorative overlay;
    // fuel deposit additionally needs the domain's Fuel channel + fire enabled.
    float grid_density_deposit = 0.0f;
    float grid_temperature_deposit = 0.0f;
    float grid_fuel_deposit = 0.0f;
    bool grid_deposit_fade_with_age = true;
    // Faz 2: drag relaxes toward the climate wind. Read-only report of what
    // that wind is right now (zero when not inheriting).
    bool inherit_atmosphere = true;
    Vec3 effective_air_wind = Vec3(0, 0, 0);
};

// Counts are read live from the runtime, so they are correct the instant an
// emitter is added. The timings are per-step measurements and stay zero until
// the simulation has actually stepped.
struct ParticleStatsInfo {
    uint32_t system_id = 0;   // which system these numbers describe
    int alive_count = 0;
    int capacity = 0;
    int emitter_count = 0;
    int collider_count = 0;
    int domain_count = 0;
    float total_ms = 0.0f;
    float emit_ms = 0.0f;
    float integrate_ms = 0.0f;
    float self_collision_ms = 0.0f;
    float grid_domain_ms = 0.0f;

    // ── Execution / transfer telemetry (particle roadmap Phase 0 / 1.5 B) ──
    // A system is either device resident for the whole step or runs the CPU
    // reference; the Phase 0 "partial GPU" force stage is gone, and the old
    // gpu_force_* / forces_on_gpu / force_* / mirror_* names went with it.
    std::string execution_policy = "auto";   // auto | gpu_required | cpu
    std::string compute_backend = "none";
    // Why the step ran where it did. "gpu_resident" is the only value meaning
    // the device ran it. Values: not_attempted, cpu_policy, no_compute_context,
    // backend_not_vulkan, no_dispatch_support, host_consumer_colliders,
    // host_consumer_self_collision, host_consumer_grid_domains,
    // buffers_not_ready, dispatch_failed, gpu_required_blocked, gpu_resident
    std::string gpu_status = "not_attempted";
    bool device_resident = false;
    bool step_blocked = false;
    std::string emit_backend = "cpu";             // spawn decisions stay on the CPU
    std::string forces_backend = "cpu";
    std::string integrate_backend = "cpu";        // lifetime + integration
    std::string scene_collision_backend = "off";  // off | cpu
    std::string self_collision_backend = "off";   // off | cpu
    float gpu_step_ms = 0.0f;   // host wall time of the resident step incl. transfers
    // Where position/velocity are authoritative: host | equal | device.
    std::string residency = "host";
    int resident_capacity = 0;      // device slots (power of two)
    uint32_t slot_records = 0;      // spawn/kill slot writes sent this step
    // Transfers of the resident step (the CPU path makes none). A healthy
    // resident step uploads slot records only and downloads nothing unless a
    // consumer asked for host state (then the download rides the step).
    uint64_t step_upload_bytes = 0;
    uint64_t step_download_bytes = 0;
    uint32_t step_dispatch_calls = 0;
    uint32_t step_synchronize_calls = 0;
    double step_upload_call_ms = 0.0;
    double step_download_call_ms = 0.0;
    double step_synchronize_ms = 0.0;
    // Host snapshots of device kinematics, CUMULATIVE since the runtime was
    // created: diff two reads. sync_count = a consumer paid its own
    // synchronisation; mirrored_steps = the download rode a step's fence.
    uint64_t snapshot_sync_count = 0;
    uint64_t snapshot_mirrored_steps = 0;
    uint64_t snapshot_download_bytes = 0;
    std::string snapshot_last_reason = "none";
    // A resident step only knows NaN/Inf when its state came home; otherwise
    // nonfinite_measured is false and the count means nothing.
    uint32_t nonfinite_particles = 0;
    bool nonfinite_measured = false;

    // Particle -> gas deposit, last step, counted per particle. Panel-only
    // until 2026-09-25, so "my particles do not feed the gas" could not be
    // measured from a script. Read in order:
    //   landed             reached at least one gas domain OF THIS SYSTEM
    //   dropped_no_domain  had a non-zero rate but was inside none of this
    //                      system's gas domains (a domain owned by another
    //                      particle system does not count -- deposit is
    //                      per-system)
    //   dropped_no_channel reached a domain with no Fuel channel
    // All three stay 0 when the deposit rates are 0: nothing was attempted.
    uint32_t grid_deposit_landed = 0;
    uint32_t grid_deposit_dropped_no_domain = 0;
    uint32_t grid_deposit_dropped_no_channel = 0;
};

// Bounded read of live particle state for CPU/GPU comparison and baselines.
// On a device-resident system this is an explicit host snapshot, counted in
// particle.stats snapshot_* (reason "state_sample").
struct ParticleStateSample {
    int alive_count = 0;
    int capacity = 0;
    int returned = 0;
    std::vector<int> indices;
    std::vector<Vec3> positions;
    std::vector<Vec3> velocities;
    std::vector<float> ages;
    // Aggregates over ALL alive particles, not only the returned slice, so a
    // whole-population comparison needs no full dump.
    Vec3 centroid = Vec3(0.0f);
    Vec3 mean_velocity = Vec3(0.0f);
    Vec3 bounds_min = Vec3(0.0f);
    Vec3 bounds_max = Vec3(0.0f);
    int nonfinite = 0;
};

struct FluidStepStats {
    RayTrophiSim::Fluid::MixedGpuStageStats mixed_stages;
    bool measured = false;
    uint64_t normalize_window_cells = 0;
    uint64_t full_grid_cells = 0;
    bool normalize_window_used = false;
    uint64_t pressure_window_cells = 0;
    bool pressure_window_used = false;
    bool transfer_sparse_used = false;
    bool flip_sparse_used = false;
    uint64_t transfer_sparse_active_tiles = 0;
    uint64_t transfer_sparse_allocated_tiles = 0;
    uint64_t transfer_sparse_resident_bytes = 0;
    std::string transfer_sparse_status;
    // Compact pages were the canonical device MAC velocity: no dense velocity
    // or FLIP bank existed (docs/dev/MATTER_SPARSE_S1_SIVI_GPU.md). Blocked: a
    // compact P2G failed, the lane runs dense until sparse is toggled.
    bool transfer_sparse_canonical = false;
    bool transfer_sparse_blocked = false;
    bool pressure_sparse_used = false;
    uint64_t pressure_sparse_active_tiles = 0;
    uint64_t pressure_sparse_allocated_tiles = 0;
    uint64_t pressure_sparse_resident_bytes = 0;
    bool viscosity_sparse_used = false;
    uint64_t viscosity_sparse_active_tiles = 0;
    uint64_t viscosity_sparse_allocated_tiles = 0;
    uint64_t viscosity_sparse_resident_bytes = 0;
    int viscosity_pcg_iterations = 0;
    float viscosity_pcg_relative_residual = 0.0f;
    int viscosity_pcg_unconverged = 0;
    bool occupancy_on_gpu = false;
    int resolution[3] = {0, 0, 0};
    std::size_t particle_count = 0;
    std::string gpu_status;
    bool p2g_on_gpu = false;
    bool pressure_on_gpu = false;
    bool g2p_on_gpu = false;
    bool density_on_gpu = false;
    bool collider_query_gpu = false;
    float collider_query_ms = 0.0f;
    std::string collider_query_error;
    // Parcels solid recovery teleported out of collider cells this frame, and
    // MPM parcels the true-surface push put back onto a collider instead.
    std::size_t recovered_solid_particles = 0;
    std::size_t mpm_surface_pushed_particles = 0;
    // MPM parcels resting this frame (gpu_status matter_asleep = the step slept).
    std::size_t mpm_resting_particles = 0;
    float total_ms = 0.0f;
    float p2g_ms = 0.0f;
    float pressure_ms = 0.0f;
    float g2p_ms = 0.0f;
    float advect_ms = 0.0f;
    float density_ms = 0.0f;
    uint64_t upload_bytes = 0;
    uint64_t download_bytes = 0;
    uint32_t upload_calls = 0;
    uint32_t download_calls = 0;
    uint32_t dispatch_calls = 0;
    uint32_t batch_end_calls = 0;
    uint32_t synchronize_calls = 0;
    uint32_t fence_waits = 0;
    double upload_call_ms = 0.0;
    double download_call_ms = 0.0;
    double dispatch_call_ms = 0.0;
    double batch_end_ms = 0.0;
    double synchronize_ms = 0.0;
};
Result getFluidStepStats(const std::string& domain_id_or_name, FluidStepStats& out);

// ★★★ THE GAS STEP'S STAGE BREAKDOWN, which existed only in the panel.
//
// The panel has printed these rows for a long time; a script could read the
// step TOTAL and nothing else. So "which stage got slower" was a question only
// a human with the panel open could answer, and every optimisation A/B in this
// area was run by pasting a screenshot. That is the panel-only failure this
// repo's first rule exists for, and it bit during the 2026-09-20 transfer-cost
// investigation.
//
// ★ All times are HOST WALL TIME measured around the call, so a GPU row
// includes whatever submit/fence the host waited on. That is the cost the frame
// actually pays; it is NOT isolated kernel time, and reading it as such will
// make a transfer-bound stage look compute-bound.
struct GasStepStats {
    bool  measured = false;      // ★ false = no step ran, NOT "zero milliseconds"
    int   resolution[3] = {0, 0, 0};
    std::size_t cell_count = 0;
    std::size_t active_density_cells = 0;
    std::size_t grid_memory_bytes = 0;

    // Occupancy at BLOCK granularity (the majorant grid's 8^3 blocks), which is
    // the number that decides what sparse dispatch can actually save. It is
    // always LESS flattering than active_density_cells: one live cell keeps its
    // whole block alive. Compare the two before converting any kernel.
    // -1 = not measured (no GPU path). 0 means the grid really is empty.
    int active_blocks = -1;
    int total_blocks = 0;

    float total_ms = 0.0f;
    float voxelize_ms = 0.0f;
    float inventory_advection_ms = 0.0f;
    std::string inventory_transport = "idle";
    uint64_t inventory_grid_upload_bytes = 0;
    uint64_t inventory_grid_download_bytes = 0;
    uint64_t inventory_snapshot_download_bytes = 0;
    uint64_t inventory_query_download_bytes = 0;
    bool inventory_step_held = false;
    std::string inventory_error;
    float analysis_ms = 0.0f;

    // Device stages, in execution order.
    float gpu_collider_source_ms = 0.0f;
    float gpu_msf_ms = 0.0f;
    float gpu_surface_exchange_ms = 0.0f;
    float gpu_source_upload_ms = 0.0f;
    float gpu_velocity_advect_ms = 0.0f;
    float gpu_scalar_advect_ms = 0.0f;
    float gpu_combustion_ms = 0.0f;
    float gpu_body_forces_ms = 0.0f;
    float gpu_dissipation_ms = 0.0f;
    float gpu_pressure_ms = 0.0f;
    float gpu_publish_ms = 0.0f;
    float gpu_majorant_ms = 0.0f;
    float gpu_host_sync_ms = 0.0f;
    float gpu_surface_dust_ms = 0.0f;
    float gpu_scalar_dissipate_ms = 0.0f;

    // Host operator chain that still had to run.
    float cpu_total_ms = 0.0f;
    float cpu_advect_velocity_ms = 0.0f;
    float cpu_advect_scalar_ms = 0.0f;
    float cpu_boundary_ms = 0.0f;
    float cpu_combustion_ms = 0.0f;
    float cpu_surface_dust_ms = 0.0f;
    float cpu_buoyancy_ms = 0.0f;
    float cpu_force_fields_ms = 0.0f;
    float cpu_vorticity_ms = 0.0f;
    float cpu_turbulence_ms = 0.0f;
    float cpu_dissipation_ms = 0.0f;
    float cpu_pressure_ms = 0.0f;

    // Field state, so a timing regression can be told apart from a heavier sim.
    float max_density = 0.0f;
    float max_temperature = 0.0f;
    float max_speed = 0.0f;
    float cfl = 0.0f;            // > 1: the semi-Lagrangian trace smears detail
    std::size_t burning_cells = 0;
    // The combustion pass (FG1). measured=false: fire off or no step. The air
    // temperature, not the field's virtual temperature, gates ignition, and
    // the oxygen left by the cell's vapour throttles the burn.
    bool combustion_measured = false;
    uint64_t combustion_burning_cells = 0;
    uint64_t combustion_inerted_cells = 0;       // oxygen below a full burn
    uint64_t combustion_steam_masked_cells = 0;  // hot only through steam's Tv
    float combustion_min_oxygen_fraction = -1.0f;  // -1: no hot fuel cell
    double combustion_burned_fuel = 0.0;           // fuel units this step
    std::size_t solid_cells = 0;
    std::size_t liquid_boundary_cells = 0;
    Vec3 liquid_boundary_mean_velocity;
};
Result getGasStepStats(const std::string& domain_id_or_name, GasStepStats& out);

// An unresolvable explicit `system` makes listParticleEmitters return empty;
// use the Result-returning form below when that must be told apart from "no
// emitters".
std::vector<ParticleEmitterInfo> listParticleEmitters(const ParticleSystemRef& system = {});
Result listParticleEmitters(const ParticleSystemRef& system, std::vector<ParticleEmitterInfo>& out);
Result getParticleEmitter(const std::string& index_or_name, ParticleEmitterInfo& out,
                          const ParticleSystemRef& system = {});
Result addParticleEmitter(const ParticleEmitterInfo& info, ParticleEmitterInfo& out,
                          const ParticleSystemRef& system = {});
Result removeParticleEmitter(const std::string& index_or_name,
                             const ParticleSystemRef& system = {});
Result updateParticleEmitter(const std::string& index_or_name, const ParticleEmitterInfo& info,
                             const ParticleSystemRef& system = {});
Result clearParticleEmitters(const ParticleSystemRef& system = {});

// Particle SYSTEMS, not particles.
struct ParticleSystemInfo {
    int index = -1;
    uint32_t id = 0;
    std::string name;
    bool active = false;          // panel selection focus; NOT a simulation gate
    bool enabled = true;
    bool visible = true;
    bool emitter_only = true;
    bool render_in_raytrace = false;
    int domain_count = 0;
    int flow_source_count = 0;
    int emitter_count = 0;
    int collider_count = 0;
    int appearance_profile_count = 0;
};
Result listParticleSystems(std::vector<ParticleSystemInfo>& out);
Result getParticleSystem(const ParticleSystemRef& system, ParticleSystemInfo& out);
Result addParticleSystem(const std::string& name, ParticleSystemInfo& out);
Result setParticleSystemEmitterOnly(const std::string& index_or_name,
                                    bool emitter_only);
// Writes name and visible from `info`; every other field is read-only here
// (emitter_only / render_in_raytrace live in the render settings; the
// billboard blend moved to appearance profiles in Phase 1.5). `enabled` is reported but not written: the runtime simulates
// only while enabled AND visible, the panel edits only `visible`, and a second
// switch with the same effect that only a script can flip would be a field the
// panel cannot show honestly. A duplicate name is refused: names are how
// scripts and the panel tell systems apart.
Result updateParticleSystem(const ParticleSystemRef& system, const ParticleSystemInfo& info);
// Removes ONE system with its emitters, colliders, domains and render state.
Result removeParticleSystem(const ParticleSystemRef& system);
// Moves the panel's selection focus. A value, so it crosses IPC (CLAUDE.md
// rule 1: the editor's state is scriptable, its draw calls are not).
Result setActiveParticleSystem(const ParticleSystemRef& system);
Result clearParticleSystems();

// Appearance profiles (particle roadmap Phase 1.5). A profile is the look of a
// particle over its life — colour ramp, opacity / size / emission curves over
// normalized age (0 = birth, 1 = death), piecewise linear — plus the billboard
// blend. Emitters reference one by `appearance_profile_id`; several emitters
// may share one. Every renderer reads the same baked 64-sample LUT.
struct ParticleCurveKeyInfo {
    float t = 0.0f;
    float value = 0.0f;
};
struct ParticleColorStopInfo {
    float t = 0.0f;
    Vec3 color = Vec3(1.0f, 1.0f, 1.0f);
};
struct ParticleAppearanceInfo {
    uint32_t id = 0;          // per system; read-only (0 on add = issue a new one)
    uint32_t system_id = 0;   // read-only
    std::string name = "Appearance";
    std::string blend = "additive";                // additive | alpha
    std::vector<ParticleColorStopInfo> color_ramp;  // colour >= 0 (HDR allowed)
    std::vector<ParticleCurveKeyInfo> opacity_curve;   // 0..1
    std::vector<ParticleCurveKeyInfo> size_curve;      // billboard width, metres
    std::vector<ParticleCurveKeyInfo> emission_curve;  // colour multiplier, >= 0
    std::vector<uint64_t> used_by_emitter_uids;        // read-only
};
Result listParticleAppearances(const ParticleSystemRef& system,
                               std::vector<ParticleAppearanceInfo>& out);
Result getParticleAppearance(uint32_t profile_id, ParticleAppearanceInfo& out,
                             const ParticleSystemRef& system = {});
Result addParticleAppearance(const ParticleAppearanceInfo& info, ParticleAppearanceInfo& out,
                             const ParticleSystemRef& system = {});
// Replaces every authored field of the profile (read-modify-write, like
// updateParticleEmitter). Validation happens before anything is written.
Result updateParticleAppearance(uint32_t profile_id, const ParticleAppearanceInfo& info,
                                const ParticleSystemRef& system = {});
// Refused while an emitter still references the profile.
Result removeParticleAppearance(uint32_t profile_id, const ParticleSystemRef& system = {});

// How a system's particles are drawn in the real render paths. Was panel-only
// until Phase 1, so no script could build a visible debris effect.
struct ParticleRenderMeshSourceInfo {
    std::string node_name;
    float weight = 1.0f;
    bool resolved = false;   // read-only: the node exists in the scene right now
};
struct ParticleRenderInfo {
    bool emitter_only = true;          // carrier-only: no billboards, no RT instances
    bool render_in_raytrace = true;
    std::string shape = "sphere";      // sphere | cube | tetra | quad | scene_meshes
    float size_multiplier = 1.0f;
    int sphere_subdivisions = 1;       // 0..3
    bool emissive = true;
    bool inherit_color_from_emitter = true;
    Vec3 base_color = Vec3(1.0f, 0.6f, 0.2f);
    float emission_strength = 6.0f;
    float roughness = 0.6f;
    // Only used when shape == scene_meshes. Writing refuses a node that does
    // not exist; reading reports a since-deleted node with resolved = false
    // instead of hiding it.
    std::vector<ParticleRenderMeshSourceInfo> mesh_sources;
};
Result getParticleRender(const ParticleSystemRef& system, ParticleRenderInfo& out);
Result updateParticleRender(const ParticleSystemRef& system, const ParticleRenderInfo& info);

// Create one of the authored production presets (the same recipes the particle
// panel's preset list installs), additively: existing systems are untouched.
//
// ★★★ This exists because a preset that can only be created by clicking is a
// preset nobody can CALIBRATE. Every nuclear/explosion recipe is twenty coupled
// numbers whose only honest test is "run it and measure the cloud", and that
// loop cannot close while its first step is a human pressing a button. See
// measureGasPlume below for the other half.
//
// `preset` is the lowercase slug: campfire | explosion | smoke | ground_burst |
// fireball | flamethrower | burning_fuel_spill | ignited_fuel_jet |
// nuclear.
Result addParticleSystemPreset(const std::string& preset, ParticleSystemInfo& out);

// Measured extent of a gas domain's live field — the instrument that makes a
// plume recipe testable without a human looking at it.
//
// ★★★ `measured` is NOT decoration. Every extent below reads 0 both when the
// domain is genuinely empty and when the field could not be sampled (no live
// runtime, GPU-resident data not read back, domain never stepped). Without this
// flag a script watching a cloud rise would read "height 0" and conclude the
// detonation failed — a plausible, completely wrong observation. Callers MUST
// check it before acting on any number here.
struct GasPlumeMeasurement {
    bool measured = false;
    // Cells whose density exceeds `threshold`, and the fraction of the domain
    // they occupy. A cloud that fills the box has outgrown its domain.
    uint64_t active_cells = 0;
    uint64_t total_cells = 0;
    float fill_fraction = 0.0f;
    // World-space AABB of those cells. Empty (min > max) when active_cells == 0.
    Vec3 bounds_min;
    Vec3 bounds_max;
    // Density-weighted centroid, and the plume's top as a HEIGHT ABOVE THE
    // DOMAIN FLOOR — the quantity stratification is authored against, so a test
    // can assert the cap landed where the recipe said it would.
    Vec3 centroid;
    float top_above_floor = 0.0f;
    float centroid_above_floor = 0.0f;
    // Widest horizontal extent, and the height at which it occurs. For a
    // mushroom these separate the cap from the stem: a plume whose widest slice
    // sits at its own top has NOT capped, it is still a rising column.
    float max_width = 0.0f;
    float max_width_height = 0.0f;
    // Peak and mean temperature over the active cells, in the solver's
    // normalized heat units. `peak_temperature` is what fire_max_temperature
    // clamps; `mean_temperature` is roughly the anomaly stratification balances.
    float peak_temperature = 0.0f;
    float mean_temperature = 0.0f;
    // ★ Whether the top of the plume is touching the domain lid. When true the
    // cap's shape is the BOX talking, not the stratification, and every other
    // number here is describing a clipped cloud.
    bool touching_ceiling = false;
    float threshold = 0.01f;
    // ── Projection pressure, reported so a CONDENSATION model can be decided
    //    on data instead of on assumption. ★ These are the incompressible
    //    projection's Lagrange multiplier, NOT pascals: there is no absolute
    //    pressure in this solver. What they are good for is the SHAPE of the
    //    field — whether the expansion front is followed by a region of
    //    genuinely lower pressure (a rarefaction), which is the thing a
    //    condensation disc would key off.
    //    `pressure_measured` is false when the channel is off or unsized; the
    //    values then read 0, which is not the same as "no pressure".
    bool  pressure_measured = false;
    float pressure_min = 0.0f;
    float pressure_max = 0.0f;
    float pressure_min_height = 0.0f;   // above the domain floor
};
Result measureGasPlume(const std::string& domain_id_or_name,
                       float density_threshold,
                       GasPlumeMeasurement& out);

// Distribution of a live gas field over cells above `threshold`, and the same
// cells pushed through the authored emission chain. Check the *_measured flags:
// a channel that was not computed reads 0, which is not a measured zero.
struct GasFieldPercentiles {
    float minimum = 0.0f, p1 = 0.0f, p5 = 0.0f, p25 = 0.0f, p50 = 0.0f;
    float p75 = 0.0f, p95 = 0.0f, p99 = 0.0f, maximum = 0.0f, mean = 0.0f;
};
struct GasFieldStats {
    bool measured = false;
    float threshold = 0.01f;
    uint64_t active_cells = 0;
    GasFieldPercentiles density;
    std::vector<uint64_t> density_histogram;
    bool flame_measured = false;
    uint64_t burning_cells = 0;                 // active cells with flame above 1e-3
    GasFieldPercentiles flame;                  // over those cells only
    bool temperature_measured = false;
    GasFieldPercentiles temperature_kelvin;
    std::vector<uint64_t> temperature_histogram;
    // Independent emission with a color ramp only: the chain has no other form
    // here. Excludes the flame field, which only live dense gas publishes.
    bool emission_measured = false;
    GasFieldPercentiles ramp_coordinate;
    std::vector<uint64_t> ramp_histogram;
    GasFieldPercentiles emission_luminance;     // before the radiance limit
    GasFieldPercentiles voxel_optical_depth;    // peak RGB, after soot burnout
    uint64_t emitting_cells = 0;
    uint64_t limited_cells = 0;                 // above the limiter's knee
};
Result measureGasFields(const std::string& domain, float density_threshold, int bins,
                        GasFieldStats& out);

// Fits the material's temperature range, and optionally its gamma, to the
// current field. Writes the material once; it does not follow later frames.
struct GasTemperatureFitRequest {
    float low_percentile = 1.0f;
    float high_percentile = 99.5f;
    float floor_kelvin = 800.0f;      // gas below this cannot glow
    float median_target = 0.5f;       // ramp coordinate the median lands on
    bool fit_gamma = true;
};
struct GasTemperatureFit {
    bool fitted = false;
    float temperature_min = 0.0f;
    float temperature_max = 0.0f;
    float temperature_gamma = 1.0f;
    float median_before_gamma = 0.0f;
    uint64_t cells = 0;
};
Result fitGasTemperatureRange(const std::string& domain, const GasTemperatureFitRequest& request,
                              GasTemperatureFit& out);

Result getParticlePhysics(ParticlePhysicsInfo& out, const ParticleSystemRef& system = {});
Result updateParticlePhysics(const ParticlePhysicsInfo& info,
                             const ParticleSystemRef& system = {});
Result getParticleStats(ParticleStatsInfo& out, const ParticleSystemRef& system = {});
// Alive particles in slot order, starting at the `offset`-th alive particle,
// every `stride`-th one, at most `max_count` (clamped to 4096).
Result getParticleStateSample(int max_count, int offset, int stride,
                              ParticleStateSample& out,
                              const ParticleSystemRef& system = {});

// Direct particle authoring / control. spawnParticle bypasses the emitters and
// injects one particle; stepParticleSimulation advances only the particle
// system (fluid/gas domains have their own step), and clearParticles drops the
// live particles while keeping emitters and settings.
Result spawnParticle(Vec3 position, Vec3 velocity, float lifetime_seconds, float mass,
                     float size, int& out_index, const ParticleSystemRef& system = {});
Result clearParticles(const ParticleSystemRef& system = {});
Result stepParticleSimulation(float dt = 0.0166667f, const ParticleSystemRef& system = {});

// ---------------------------------------------------------------------------
// Fluid Simulation Engine (Faz 5.3b). APIC liquid & grid domain simulation.
// ---------------------------------------------------------------------------
struct FluidDomainInfo {
    uint32_t id = 0;
    std::string name;
    std::string type;        // "fluid", "gas", or unified "matter"
    std::vector<std::string> phases; // Active physical phases in this domain.
    Vec3 domain_min;
    Vec3 domain_max;
    float voxel_size = 0.05f;
    size_t particle_count = 0;
    size_t fluid_model_particles = 0;
    size_t granular_model_particles = 0;
    size_t elastic_model_particles = 0;
    size_t unresolved_model_particles = 0;
    // Density grid the liquid splats every step (the Volume render mode's
    // input). Valid only when live_state is true, like particle_count.
    size_t active_density_cells = 0;
    float  max_density = 0.0f;
    double gas_phase_mass_kg = 0.0;
    double gas_phase_energy_j = 0.0;
    size_t gas_phase_active_cells = 0;
    Vec3 gas_phase_mass_centroid;
    // Fog water carried by the air (GasSaturation.h): kg total, cells holding
    // it, and the mean concentration over those cells in kg/m^3 (the
    // atmosphere layer's unit). gas_phase_mass_kg above is VAPOUR only.
    double gas_condensate_kg = 0.0;
    size_t gas_condensate_cells = 0;
    double gas_condensate_mean_kg_m3 = 0.0;
    // Last gas step's saturation adjustment. saturation_measured false = it
    // did not run (no thermal chain and no fog water, or no vapour data).
    bool   saturation_measured = false;
    std::string condensable_substance;
    double fog_condensed_kg = 0.0;
    double fog_evaporated_kg = 0.0;
    double fog_latent_to_air_j = 0.0;
    double fog_autoconverted_kg = 0.0;   // fog water -> rain water, last step
    double rained_kg = 0.0;              // rain water -> liquid (parcels + absorbed)
    // Liquid-source emission the Max Particles ceiling withheld, kg (last
    // step / since the reset): the sources are refilling losses, not pouring
    // their authored rate.
    double emission_withheld_kg_step = 0.0;
    double emission_withheld_kg_total = 0.0;
    double rain_absorbed_kg = 0.0;       // the part absorbed by liquid surface parcels
    size_t rain_parcels = 0;
    // Rain water in the air (falling or pooled), kg and cells holding it.
    double gas_rain_kg = 0.0;
    size_t gas_rain_cells = 0;
    // Non-condensable gas in the air (fuel vapour, combustion products and any
    // boiled substance that is not condensable_substance), kg and cells. Never
    // in gas_phase_mass_kg, never condenses into fog water.
    double gas_foreign_kg = 0.0;
    size_t gas_foreign_cells = 0;
    // Mass-weighted centre of the rain water in the air (0 when none): wind
    // drift shows as its horizontal shift.
    Vec3 gas_rain_centroid;
    // ★★★ particle_count is only a MEASUREMENT when this is true.
    //
    // Measured 2026-08-16: fluid.get reported particle_count = 0 for a domain
    // that fluid.list_domains reported as 9963 at the same instant. get resolves
    // through the ACTIVE particle system only, list walks every system; when the
    // lookup missed, get fell back to the legacy FluidObject mirror, which
    // deliberately owns no stepped particle copy and is therefore always empty.
    // Zero read as "the domain is empty" instead of "I could not measure it".
    //
    // A script watching a burn would have concluded there was nothing left to
    // burn — a plausible, completely wrong observation, which is the worst kind.
    // Callers must check this before acting on particle_count.
    bool live_state = false;
    std::string render_mode; // "fog" (liquid), "volume" (gas), "surface", "particles"
    std::string backend;     // "cpu", "gpu", "vulkan", "cpu_sparse"
    std::string boundary;    // "closed", "open", "periodic"
    // The domain's material: a substance name (substance.list). Replaces the
    // `preset` key (a FluidPreset name). Accepted on write by fluid.set_param.
    // Empty for a gas-only domain, which has no liquid material.
    std::string default_substance;
    // ★ Everything from here to the granular block is RESOLVED from the
    // substance each step (read-only here; edit it with substance.set).
    // Kinematic viscosity in m²/s; 0 when below what the voxel resolves.
    float kinematic_viscosity = 0.0f;
    int   viscosity_sweeps = 8;
    float viscosity_wall_slip = 1.0f;  // 0 = no-slip, 1 = free-slip
    // Whose liquid physics run: default_substance, or the dominant parcel
    // liquid when the domain holds none of its default (adoptParcelLiquidSubstance).
    std::string liquid_physics_substance;
    bool  granular_enabled = false;
    float granular_friction_angle_degrees = 35.0f;
    float granular_cohesion = 0.0f;
    float granular_dilatancy_degrees = 5.0f;
    float granular_young_modulus = 2.0e5f;
    float granular_poisson_ratio = 0.25f;
    float granular_tensile_cutoff = 0.0f;
    float granular_hardening = 0.0f;
    float granular_compaction_hardening = 0.0f;
    float granular_compaction_limit = 0.0f;
    float granular_fracture_strain = 0.04f;
    float granular_damage_rate = 6.0f;
    float granular_healing_rate = 0.0f;
    bool  granular_rebonding = false;
    // Stomakhin 2013 snow plasticity from the Default Substance; when true the
    // Drucker-Prager fields above are inert.
    bool  granular_snow_plasticity = false;
    float granular_snow_critical_compression = 0.025f;
    float granular_snow_critical_stretch = 0.0075f;
    float granular_snow_hardening = 10.0f;
    float granular_snow_max_hardening = 5.0f;
    float granular_snow_min_hardening = 0.1f;
    float granular_snow_heterogeneity = 0.1f;
    float granular_snow_clump_size = 0.12f;
    float granular_density = 1600.0f;
    // What this material costs per frame at rest, from the same arithmetic the
    // planner runs (Granular::planGranularSubsteps): the elastic wave CFL at the
    // timeline fps. The live run adds strain-rate/velocity terms
    // (granular_solver_substeps). The panel shows the same numbers.
    int   granular_predicted_substeps = 0;
    float granular_wave_speed_m_s = 0.0f;
    float granular_sizing_young_modulus = 0.0f;
    float granular_frame_dt = 0.0f;
    int   granular_max_solver_substeps = 32;
    // Thermal/burn softening of the skeleton. 0 K disables it.
    float granular_softening_temperature = 0.0f;
    float granular_softening_range = 40.0f;
    float granular_residual_strength = 0.05f;
    float granular_tack_peak = 1.0f;
    float granular_thermal_conductivity = 0.0f;
    // Material shading the SurfaceSDF isosurface; empty = built-in dielectric.
    std::string surface_material;
    // Explicit material shading splat geometry. Empty means scene default for
    // Built-in Icosphere or preserved per-face materials for a scene object.
    std::string splat_material;
    // Splat geometry, as written by setFluidSplatGeometry / the Splat Geometry
    // panel. splat_triangles is what ONE splat costs: the icosphere count for
    // "icosphere", 0 for "scene_object" (depends on the node, not measured here).
    std::string splat_geometry;          // "icosphere" | "scene_object"
    std::string splat_geometry_source;   // scene node name, "" when unset
    int   splat_subdivisions = 0;        // 0..3
    int   splat_triangles = 0;
    float splat_radius_factor = 0.0f;
    float splat_size_multiplier = 0.0f;
    int   virtual_grains_requested = 1;
    int   virtual_grains_effective = 1;
    int   primary_visual_children = 1;
    int   whitewater_visual_children = 1;
    bool  granular_physical_carriers = true;
    uint64_t virtual_grain_count = 0;
    uint64_t virtual_grain_budget = 0;
    uint64_t virtual_grain_rt_estimated_bytes = 0;
    float grain_size_variation = 0.0f;
    // Near-camera grain meshes: settings, then the split the render bridge
    // produced on its last pass ("off" / "active" / why it is not running).
    bool  grain_mesh_near_enabled = false;
    bool grain_mesh_near_source_materials = false;
    std::string grain_mesh_near_shape = "scene";
    std::vector<std::string> grain_mesh_near_sources;
    float grain_mesh_near_distance = 0.0f;
    uint32_t grain_mesh_near_budget = 0;
    std::string grain_mesh_near_status = "off";
    uint32_t grain_mesh_near_exemplars = 0;
    uint32_t grain_mesh_near_exemplars_without_volume = 0;
    uint64_t grain_mesh_near_exemplar_triangles = 0;
    float grain_mesh_near_mean_volume_scale = 1.0f;
    uint32_t grain_mesh_near_mesh_sources = 0;
    uint64_t grain_mesh_near_instances = 0;
    uint64_t grain_mesh_near_over_budget = 0;
    uint64_t grain_mesh_near_sphere_instances = 0;
    uint64_t grain_mesh_near_mesh_slots = 0;
    // VolumeFog Gaussian spread (sigma, simulation voxels); 0 = raw splat.
    float fog_spread_voxels = 0.0f;
    // VolumeFog world-space erosion (fluid.set_fog); strength 0 = off.
    float fog_erosion_strength = 0.0f;
    float fog_erosion_size = 0.2f;
    int   fog_erosion_detail = 3;
    int   fog_erosion_seed = 0;
    float fog_erosion_depth = 0.0f;           // 0 = thin-fog remap; > 0 = surface band, world units
    int   fog_resolution_multiplier = 1;      // fog grid / solver grid, 1..4
    // Particle temperature range, Kelvin, over parcels that carry one (> 0).
    // Measured on every read, whether or not the thermal chain is on: this is
    // what the fog's blackbody emission is fed. particle_kelvin_measured is
    // false when no particle carries a temperature.
    bool  particle_kelvin_measured = false;
    float particle_min_kelvin = 0.0f;
    float particle_max_kelvin = 0.0f;
    // Zero-level-set displacement in simulation voxels. This is the canonical
    // geometric fullness control; optical volume density must never be used to
    // grow or shrink a SurfaceSDF.
    float surface_offset_voxels = 0.65f;
    // Procedural porosity on the isosurface (fermented dough / aerated batter /
    // pumice). Bubbles are cut out of the FIELD before the surface is found, so
    // the pore rims are real geometry with real normals — not an alpha cutout.
    // 0 = off. Bubble size is in world units, so it survives resolution changes.
    float pore_amount = 0.0f;
    float pore_scale  = 0.05f;
    float pore_detail = 0.5f;
    // Coordinate space every isosurface pattern is addressed in.
    // 0 = Material, 1 = Domain, 2 = World. See setFluidSurface's coord_space.
    int   coord_space = 0;
    // ── Material coordinate (UVW) diagnostics ───────────────────────────────
    // Read-only. There is nothing to author here — the coordinate is carried by
    // the particles automatically — but it MUST be observable, or the only way
    // to tell a working anchor from a silent fallback to world space is to look
    // at a render and judge.
    //
    // ★ uvw_drift is the measurement that separates those two. It is the mean
    // |uvw - position| over the particles: the average distance each parcel of
    // liquid has travelled since birth, in world units.
    //   ~0            -> nothing has moved (or the coordinate is being reseeded
    //                    every frame, which is the failure this catches)
    //   grows with the pour -> the coordinate is being carried, as intended
    // A test asserts that it RISES while liquid falls. Asserting it is merely
    // non-zero would pass on a coordinate that was seeded once and then frozen.
    // ── Substance breakdown ─────────────────────────────────────────────────
    // Which substances are actually present in this domain right now, and how
    // much of each. One entry per distinct tag found on the live particles.
    //
    // ★ Reported by NAME wherever a flow source in this domain claims the tag,
    // because a hash is not something a caller can act on. Unresolvable tags
    // (liquid poured by a source that has since been renamed or deleted, or
    // handed over by a mass transfer) keep their number and an empty name —
    // "present but unnamed" is a real and different state from "absent", and
    // collapsing the two would hide exactly the case where identity outlived
    // its source.
    struct SubstanceCount {
        std::string name;        // empty when the tag resolves to nothing
        uint32_t    tag = 0u;    // 0 = untagged liquid (domain material)
        uint64_t    particles = 0;
    };
    std::vector<SubstanceCount> substances;
    // Substance -> material bindings authored on this domain. material_id -1
    // means "the built-in dielectric FOR THAT SUBSTANCE" — a real choice, not
    // an unset value.
    struct SubstanceMaterialBinding {
        std::string substance;
        int         material_id = -1;
        std::string material;    // resolved name, empty when id is -1 or stale
        std::string representation;
        // What this substance is ACTUALLY drawn as, with "inherit" already
        // resolved against the domain's own mode: "splat" or "sdf".
        //
        // ★★★ REPORTED BECAUSE "inherit" IS NOT AN ANSWER. Two knobs decide one
        // question here — the domain default and this override — and reading
        // back "inherit" tells a script only that the question was delegated,
        // not what came out of it. A test asserting on `representation` passes
        // happily while the substance is drawn the other way. The panel shows
        // the same resolution, so the script and the picture can be compared.
        // Read-only: routing is still authored through `representation`.
        std::string effective_representation; // "splat", "sdf", "fog"
        // ★ REPORTED AS AUTHORED, including the -1 sentinel: a reader has to be
        // able to tell "inherits the domain" from "was explicitly set to the
        // same number the domain happens to have". Resolving it here would make
        // the two indistinguishable and a test could not prove the override was
        // ever written.
        float kinematic_viscosity = -1.0f;  // < 0 = inherit domain
        float miscibility = 1.0f;
        // "liquid" or "solid" — a state of MATTER, reported separately from
        // `representation` above because they are separate axes: a solid can be
        // drawn as splat spheres or reconstructed into the isosurface.
        std::string phase;
    };
    std::vector<SubstanceMaterialBinding> substance_materials;
    // What the view resolver decided, one entry per view this domain holds a
    // resource for ("sdf" | "splat" | "fog"). `live`: some parcel present now
    // resolves there. `vdb_id`: the volume the view is published on (-1 for
    // splat, or before the first publish). Same plan the renderer and the
    // panel's "Now drawing" read; compare it with render.volume_slots.
    struct ViewInfo {
        std::string view;
        std::vector<std::string> substances;  // named bindings resolving here
        bool untagged = false;                // untagged parcels resolve here
        bool live = false;
        int  vdb_id = -1;
        // State labels (body, spray, ...) of live parcels resolving here, and
        // how many parcels are drawn in this view (countParticlesPerView).
        std::vector<std::string> labels;
        uint64_t particles = 0;
        // Whitewater particles drawn in this view (routed by the same labels).
        uint64_t whitewater = 0;
    };
    std::vector<ViewInfo> views;
    bool views_measured = false;  // false: no live state, views are authored only
    // Parcels routed to no view (a label route set to "hidden").
    uint64_t hidden_particles = 0;
    // Particle budget: seeding and emitters stop here (fluid.set_param max_particles).
    uint64_t max_particles = 0;
    // Per-axis grid density knob (fluid.set_param max_auto_resolution).
    int max_auto_resolution = 0;
    // Where each state label is drawn: (label, route) with route one of
    // follow | sdf | splat | fog | hidden. fluid.set_label_views edits it.
    std::vector<std::pair<std::string, std::string>> label_routes;
    RayTrophiSim::Fluid::ParticleLabelReport particle_labels;
    bool  uvw_available = false;   // the domain published a coordinate field
    int   uvw_dim[3] = { 0, 0, 0 };
    // World placement of that grid, as the SHADER will index it. Reported so a
    // script can check producer and consumer agree without a render.
    // ★ Worth reporting because the failure it catches is silent: a grid indexed
    // over the wrong region still shades, it just smears the pattern along the
    // flow — which looks like a quality limit rather than like a wiring bug.
    float uvw_origin[3] = { 0.0f, 0.0f, 0.0f };
    float uvw_voxel = 0.0f;
    // Solver steps between resets of one coordinate generation. Two run half a
    // period apart and are blended, which is what bounds the stretch.
    int   uvw_refresh_period = 240;
    float uvw_drift = 0.0f;        // mean |uvw - position|, world units
    uint64_t uvw_particles = 0;    // particles the drift was averaged over
    // ── Solid-phase measurement (last simulated step) ───────────────────────
    // Parcels carrying a substance the domain declares SOLID, and the cells
    // they actually blocked.
    //
    // ★★★ BOTH, because the pair is the diagnosis and either alone lies. Zero
    // parcels means the binding or the emitter never took. Parcels with zero
    // cells means the phase DID land and the chunk is simply thinner than the
    // voxel size can express — the fix is resolution, not the binding, and no
    // amount of re-authoring the material would ever reveal that. This is the
    // number a script asserts on; the rendered picture cannot distinguish the
    // two states at all.
    uint64_t solid_phase_particles = 0;
    uint64_t solid_phase_cells = 0;
    // ── Sealed pressure pockets (last simulated step) ───────────────────
    // Fluid regions the projection found with no pressure reference — every
    // face fluid-fluid or closed — and the cells they held. Such a region makes
    // the Poisson block singular, and a singular block does not fail loudly: the
    // pressure simply grows with the ITERATION COUNT and hurls the particles at
    // its boundary. Liquid trapped under a collider is the usual way one forms.
    //
    // ★★ A SCRIPT CAN ASSERT ON THIS AND A PICTURE CANNOT. On screen a sealed
    // pocket looks like "the solver is unstable"; only this counter says which
    // frame it appeared and how big it was. Non-zero is not automatically a bug
    // (a genuinely enclosed volume is legal, and the solver now handles it), but
    // it is always the first number to read when contact goes violent.
    uint64_t sealed_pockets = 0;
    uint64_t sealed_pocket_cells = 0;
    // False when the scan did not run at all (GPU pressure path, or the
    // non-free-surface solver). Assert on THIS before asserting on the counts,
    // or a test that never exercised the scan will report a clean bill of health.
    bool sealed_pockets_measured = false;
    // Fluid cells with liquid on all six sides (see active_fluid_cells for the
    // total). Near zero while particles are plentiful = the liquid is thinner
    // than one voxel everywhere, so there is no pressure field and no splash;
    // raise the emission rate or lower the voxel size. A script can assert on
    // this ratio; a rendered frame cannot be told apart from a viscous liquid.
    uint64_t interior_fluid_cells = 0;
    uint64_t reseed_added_particles = 0;
    uint64_t reseed_removed_particles = 0;
    uint64_t granular_yielded_particles = 0;
    uint64_t granular_detached_particles = 0;
    uint64_t granular_invalid_particles = 0;
    uint64_t granular_sleeping_particles = 0;
    uint64_t granular_damaged_particles = 0;
    uint64_t granular_damage_over_10_particles = 0;
    uint64_t granular_damage_over_50_particles = 0;
    uint64_t granular_damage_over_90_particles = 0;
    float granular_max_yield = 0.0f;
    float granular_max_plastic_increment = 0.0f;
    float granular_max_accumulated_plastic = 0.0f;
    float granular_mean_accumulated_plastic = 0.0f;
    float granular_max_fracture_history = 0.0f;
    float granular_mean_fracture_history = 0.0f;
    float granular_max_damage = 0.0f;
    float granular_mean_damage = 0.0f;
    float granular_requested_young_modulus = 0.0f;
    float granular_effective_young_modulus = 0.0f;
    int granular_required_substeps = 1;
    int granular_solver_substeps = 1;
    bool granular_stiffness_capped = false;
    // Law the MPM lane ran last step: "drucker_prager", "snow", "elastic", or
    // "none" (no MPM parcel / not measured). docs/dev/ELASTIK_MPM.md.
    std::string mpm_law = "none";
    // Which limit sized the subcycle, and whether the shader had to clamp the
    // deformation-gradient increment because it was not granted.
    int granular_wave_substeps = 1;
    int granular_strain_substeps = 1;
    float granular_strain_rate = 0.0f;
    uint64_t granular_strain_limited_particles = 0;
    uint64_t granular_compaction_capped_particles = 0;
    // Snow: parcels whose hardened modulus hit the substep's wave limit.
    uint64_t granular_hardening_capped_particles = 0;
    // J_P = det(F_P): < 1 compacted (harder), > 1 loosened/torn (softer).
    float granular_min_plastic_jacobian = 1.0f;
    float granular_max_plastic_jacobian = 1.0f;
    float granular_mean_plastic_jacobian = 1.0f;
    uint64_t granular_counted_particles = 0;
    // False = no backend counted the constitutive state: every granular_*
    // counter is then a default, not a measured zero.
    bool granular_material_measured = false;
    // Melt readout: how far the weakest particle has softened, and how many
    // have softened at all. below_load is judged on the SOFTENED stiffness.
    float granular_min_softening = 1.0f;
    uint64_t granular_softened_particles = 0;
    // Material validity: the load this domain puts on its own bottom layer and
    // the stiffness the small-strain model needs to carry it.
    float granular_overburden_pressure = 0.0f;
    float granular_young_modulus_for_load = 0.0f;
    bool granular_stiffness_below_load = false;
    // Domain-wide solid-phase coupling: master switch, and how full of solid
    // parcels a cell must be to block flow (fraction of the seed density).
    bool  solid_phase_enabled = true;
    float solid_phase_fill = 0.25f;
    // ── Surface reconstruction (SurfaceSDF) ─────────────────────────────────
    // The level-set controls that decide how fine and how clean the rendered
    // liquid surface is. Written through setFluidSurfaceDetail. Until
    // 2026-09-25 these were panel-only, so the one lever that refines the
    // surface WITHOUT raising the simulation cost could not be measured or
    // A/B-rendered by a script.
    int   surface_resolution_multiplier = 1;   // SDF grid = sim grid x this (1..4)
    float kernel_radius_voxels = 2.0f;
    float particle_radius_voxels = 0.55f;
    float narrow_band_voxels = 3.0f;
    int   smoothing_iterations = 2;
    bool  anisotropy_enabled = false;
    float anisotropy_radius_voxels = 2.5f;
    float anisotropy_max_stretch = 4.0f;
    int   anisotropy_neighbor_min = 6;
    float position_smoothing = 0.9f;
    // Build the surface on the simulation Vulkan device (GPU_YUZEY_LEVEL_SET.md).
    bool  surface_gpu = true;
    // Measured, from the last surface build. surface_measured false = no build
    // has happened for this domain yet (not "zero cost").
    bool  surface_measured = false;
    int   surface_grid_dim[3] = {0, 0, 0};
    float surface_voxel = 0.0f;
    float surface_build_ms = 0.0f;
    float surface_bin_ms = 0.0f;
    float surface_anisotropy_ms = 0.0f;
    float surface_schedule_ms = 0.0f;
    float surface_gather_ms = 0.0f;
    float surface_smooth_ms = 0.0f;
    uint64_t surface_active_cells = 0;
    uint64_t surface_work_cells = 0;
    uint64_t surface_bin_cells = 0;
    // Which builder made the last surface: "cpu", "gpu_host" (GPU, proxy read
    // back for a host consumer), "gpu_live" (Vulkan RT reads the device buffers).
    // surface_gpu_status names why a requested GPU build fell back to the CPU.
    std::string surface_route;
    std::string surface_gpu_status;
    uint64_t surface_upload_bytes = 0;
    uint64_t surface_download_bytes = 0;
    // ── Thermal liquid (cooling / ν(T) / freezing) ─────────────────────────
    // See APICSolverParams::thermal_* and FluidThermalLiquid.h. Written through
    // setFluidThermal.
    bool  thermal_liquid_enabled = false;
    // Fog water microphysics of the domain's air (APICSolverParams::fog_*):
    // kg/m^3 autoconversion onset, 1/s rate, kg/m^3 hard ceiling.
    float fog_autoconversion_kg_m3 = 1.0e-3f;
    float fog_autoconversion_rate = 1.0e-3f;
    float fog_ceiling_kg_m3 = 5.0e-3f;
    // The temperature parcels cool toward and are born at (domain override or
    // world ambient), resolved — so a script need not repeat that rule.
    float thermal_ambient_kelvin = 293.0f;
    // Measured, last simulated frame. thermal_measured false = the chain did
    // not run (off, granular, empty), NOT "nothing is hot".
    bool     thermal_measured = false;
    uint64_t thermal_frozen_particles = 0;
    uint64_t thermal_froze_this_frame = 0;
    uint64_t thermal_melted_this_frame = 0;
    // Cold enough to set but touching no support. Non-zero with zero frozen is
    // the reading for "the wax touches nothing it can set against".
    uint64_t thermal_cold_unsupported = 0;
    // Fusion latent heat: parcels part solid/part liquid, held at their melt
    // point, and the latent heat freezing released / melting absorbed.
    uint64_t thermal_mushy_particles = 0;
    double   thermal_fusion_released_j = 0.0;
    double   thermal_fusion_absorbed_j = 0.0;
    uint64_t thermal_air_cooled_particles = 0;
    uint64_t thermal_field_heated_particles = 0;  // inside a Thermal force field
    uint64_t thermal_convecting_particles = 0;  // Boussinesq kick this step
    uint64_t thermal_conducting_cells = 0;        // liquid cells in the conduction pass
    uint64_t thermal_gas_exchange_particles = 0; // surface parcels trading heat with gas
    double   thermal_heat_to_gas_j = 0.0;        // net liquid -> gas heat this step
    double   thermal_evaporated_kg = 0.0;        // below-boiling evaporation this step
    double   thermal_condensed_kg = 0.0;         // vapour condensed onto the surface this step
    uint64_t thermal_condensation_splits = 0;    // parcels grown past 2x mass and split
    uint64_t thermal_solid_contact_particles = 0; // parcels trading heat with MSF surfaces
    double   thermal_heat_to_solid_j = 0.0;        // net liquid -> surfaces this step
    double   thermal_heat_to_ambient_j = 0.0;      // walls + outside air (films) this step
    // Contact-weighted temperatures the touching parcels saw (K, 0 = none).
    double   thermal_contact_shell_kelvin = 0.0;
    double   thermal_contact_parcel_kelvin = 0.0;
    uint64_t thermal_contact_shell_cells = 0;
    // Grain carriers in the thermal chain (2026-10-19, MatterGrainThermal).
    // thermal_grain_measured false: no grains or the pass did not run.
    bool     thermal_grain_measured = false;
    uint64_t thermal_grain_count = 0;
    uint64_t thermal_grain_wetted = 0;
    float    thermal_grain_min_kelvin = 0.0f;
    float    thermal_grain_mean_kelvin = 0.0f;
    float    thermal_grain_max_kelvin = 0.0f;
    double   thermal_grain_heat_to_liquid_j = 0.0;
    double   thermal_grain_heat_to_gas_j = 0.0;
    double   thermal_grain_heat_to_walls_j = 0.0;
    double   thermal_grain_energy_residual_j = 0.0;
    float    thermal_grain_ms = 0.0f;
    // Parcels of one cell trading heat (snow beside water), 2026-10-20.
    uint64_t thermal_in_cell_mixed_cells = 0;
    double   thermal_in_cell_heat_j = 0.0;
    // P9: the grain-air film read a vapour inventory (host or device readback);
    // false with a humid gas lane = it treated the air as dry.
    bool     thermal_grain_air_humid = false;
    // Seed settle (2026-10-19, MatterSeedSettle): the settings, and what the
    // last relaxation did. first/residual: 95th percentile of per-carrier
    // displacement in the first and last relaxation step (m per step);
    // plateau = stopped at the solver's floor, not at rest.
    bool     settle_on_seed = true;
    int      settle_max_steps = 240;
    float    settle_displacement_m = 0.0002f;
    bool     settle_pending = false;
    bool     settle_ran = false;
    bool     settle_converged = false;
    bool     settle_plateau = false;
    int      settle_steps = 0;
    uint64_t settle_particles = 0;
    float    settle_first_p95_m = 0.0f;
    float    settle_residual_p95_m = 0.0f;
    float    settle_ms = 0.0f;
    // Live carrier speeds now (every particle of the domain, m/s): "is it at
    // rest" for liquid too, which acceptance_metrics covers only for grains.
    float    live_max_speed_m_s = 0.0f;
    float    live_mean_speed_m_s = 0.0f;
    // Last frame's displacement of a carrier sample (up to 4096, matched by
    // id; m per frame). Positions, so a velocity column cannot fool it.
    uint64_t live_motion_samples = 0;
    float    live_motion_mean_m = 0.0f;
    float    live_motion_p95_m = 0.0f;
    float    live_motion_max_m = 0.0f;
    // Liquid pressure solve (2026-10-20): the cap and the relative tolerance,
    // and what the last step used. iterations == max_iterations with a
    // residual above the tolerance = the solve stopped unconverged.
    int      pressure_iterations = 24;
    float    pressure_relative_residual = 1.0e-5f;
    bool     pressure_iterations_grid_scaled = true;
    int      pressure_cg_iterations = 0;
    int      pressure_cg_max_iterations = 0;
    double   pressure_cg_final_relative_residual = 0.0;
    bool     pressure_cg_multigrid = false;
    // Seed recipe (fluid.seed) and what the last seed did. seed_truncated:
    // the particle budget cut it; the liquid then ends at seed_top_y, below
    // seed_region_top_y.
    std::string seed_mode;            // "box" | "fill_level" | "mesh_volume"
    std::string seed_mesh_object;     // Mesh Volume: the object whose inside is filled
    std::string seed_error;           // why the last seed emitted nothing (empty = ok)
    Vec3     seed_min = Vec3(0.0f);
    Vec3     seed_max = Vec3(0.0f);
    int      seed_particles_per_cell = 8;
    // Birth water of seeded DEM grains, 0..1 of their capacity (0 = dry).
    float    seed_grain_saturation = 0.0f;
    float    seed_fill_level = 0.5f;
    bool     seed_ran = false;
    bool     seed_truncated = false;
    uint64_t seed_requested_particles = 0;
    uint64_t seed_emitted_particles = 0;
    float    seed_top_y = 0.0f;
    float    seed_region_top_y = 0.0f;
    uint64_t thermal_contact_cooled_particles = 0;
    float    thermal_min_kelvin = 0.0f;
    float    thermal_mean_kelvin = 0.0f;
    float    thermal_max_kelvin = 0.0f;
    bool     thermal_viscosity_field = false;
    float    thermal_min_viscosity = 0.0f;
    float    thermal_max_viscosity = 0.0f;
    bool enabled = true;
    bool visible = true;
};

// Splat-sphere geometry of a liquid domain. Empty fields keep their value.
struct FluidSplatGeometryPatch {
    std::optional<std::string> geometry;         // icosphere | icosphere_mesh | scene_object
    std::optional<std::string> geometry_source;  // live scene node; "" clears
    std::optional<int>   subdivisions;           // 0..3 (20/80/320/1280 tris)
    // Procedural granular spheres use max(radius_factor*size_multiplier,
    // equivalent MPM point-volume radius). Scene-object geometry is unmodified.
    std::optional<float> radius_factor;          // 0.05..1.5, x voxel size
    std::optional<float> size_multiplier;        // 0.05..8
    std::optional<int> virtual_grains;            // 1..32 per physical carrier
    std::optional<float> grain_size_variation;   // 0..0.75, volume-normalized
    std::optional<bool> granular_physical_carriers;
    std::optional<uint64_t> virtual_grain_budget; // 1M..32M visual spheres
    // Near-camera grain meshes (Fluid/GrainMeshNear.h). Needs geometry
    // 'icosphere' and one visual sphere per particle; sources are live scene
    // nodes (e.g. the shard_objects of physics.fracture_object).
    std::optional<bool> near_mesh_enabled;
    std::optional<bool> near_mesh_source_materials;
    std::optional<std::string> near_mesh_shape; // scene | rock | voronoi
    std::optional<std::vector<std::string>> near_mesh_sources;  // live scene nodes
    std::optional<float> near_mesh_distance;     // > 0 m from the camera
    std::optional<uint32_t> near_mesh_budget;    // mesh instances; 0 = all spheres
};

// Volumetric Fog shaping of a liquid domain. Empty fields keep their value.
struct FluidFogPatch {
    std::optional<float> spread_voxels;  // 0..6, Gaussian sigma; 0 = raw splat
    std::optional<float> erosion_strength;  // 0..1; 0 = off
    std::optional<float> erosion_size;      // 0.001..100 world units, largest feature
    std::optional<int>   erosion_detail;    // 1..6 fBm octaves
    std::optional<int>   erosion_seed;
    std::optional<float> erosion_depth;          // 0..1 world units; 0 = thin-fog remap
    std::optional<int>   resolution_multiplier;  // 1..4
};

// Overlay patches: fields left empty keep their value.
struct FluidSurfaceDetailPatch {
    std::optional<int>   surface_resolution_multiplier;  // 1..4
    std::optional<float> kernel_radius_voxels;           // 0.5..6
    std::optional<float> particle_radius_voxels;         // 0.05..2
    std::optional<float> narrow_band_voxels;             // 1..8
    std::optional<int>   smoothing_iterations;           // 0..8
    std::optional<bool>  anisotropy_enabled;
    std::optional<float> anisotropy_radius_voxels;       // 1..6
    std::optional<float> anisotropy_max_stretch;         // 1..8
    std::optional<int>   anisotropy_neighbor_min;        // 1..24
    std::optional<float> position_smoothing;             // 0..1
    std::optional<bool>  surface_gpu;
};

struct FluidThermalPatch {
    std::optional<bool>  enabled;
    std::optional<float> fog_autoconversion_kg_m3;   // 0..1000 kg/m^3
    std::optional<float> fog_autoconversion_rate;    // 0..100 1/s
    std::optional<float> fog_ceiling_kg_m3;          // 0..1000 kg/m^3
    // The freeze point (melt_kelvin), the near-freeze viscosity curve and parcel
    // conduction are the default substance's: edit them with substance.set.
};

struct GasDomainSettings {
    std::string quality_profile = "preview"; // interactive, preview, final, cinema, custom
    uint32_t resource_budget_mb = 4096;
    bool enforce_resource_budget = true;
    bool use_sparse_tiles = true;
    bool render_to_nanovdb = true;
    bool fire_enabled = false;
    float ignition_temperature = 0.3f;
    float burn_rate = 1.5f;
    float heat_release = 2.0f;
    float smoke_generation = 0.6f;
    float flame_dissipation = 3.0f;
    float fire_max_temperature = 10.0f;
    // Combustion -> structure. See SimulationGridDomainDesc for why the
    // pressure scale is a CALIBRATION knob and not a physical constant.
    bool  structural_coupling_enabled = false;
    float structural_pressure_scale = 400.0f;
    float structural_min_intensity = 0.05f;
    float structural_event_interval = 0.25f;
    float buoyancy_heat = 1.0f;
    float buoyancy_density = 0.08f;
    // Stable stratification in heat units per world unit ABOVE THE DOMAIN
    // FLOOR. 0 = uniform ambient. A rising plume settles at
    // h* = anomaly / ambient_stratification instead of climbing to the lid, so
    // this is the knob that gives a mushroom cap an altitude the author owns.
    float ambient_stratification = 0.0f;
    // Faz 2: derive the stratification from the climate lapse rate. The
    // authored value above is then ignored; effective_ambient_stratification
    // is what the solver runs with (normalized heat units per metre).
    bool  inherit_atmosphere = false;
    float effective_ambient_stratification = 0.0f;   // read-only
    // Red-black SOR sweeps in the pressure projection. A convergence dial:
    // too few and the field stops being divergence-free, which reads as gas
    // leaking and losing its swirl rather than as a softer image.
    int pressure_iterations = 40;
    float vorticity = 0.35f;
    // Per-second loss rates for the domain's own fields. Off by default, in
    // which case the solver's global rates apply -- those are tuned for
    // spark-carried smoke (0.5/s) and will erase a long-lived cloud. See
    // SimulationGridDomainDesc for the measurement that found this.
    // Wind-lofted surface dust. Off by default. When on, any surface seeing a
    // horizontal wind faster than `surface_dust_threshold` releases smoke in
    // proportion to the excess — which is how a blast's ground skirt gets a
    // radius the shock earned rather than one the author typed.
    bool  surface_dust_enabled = false;
    float surface_dust_threshold = 6.0f;
    float surface_dust_emission = 0.25f;
    // Heat carried by lofted ground. 0 = cold dust, which spreads as a flat
    // density current and never billows. Keep it small; see the note on
    // gas_surface_dust_temperature in ParticleSimulation.h.
    float surface_dust_temperature = 0.0f;
    float surface_dust_max_density = 2.0f;
    // Total density one ground column can ever release. 0 = unlimited, which
    // turns the blast's travelling ring into a uniform carpet.
    float surface_dust_supply = 3.0f;
    bool  dissipation_override = false;
    float density_dissipation = 0.5f;
    float temperature_dissipation = 0.5f;
    float fuel_dissipation = 0.25f;
    float fire_expansion = 0.0f;
    float turbulence_strength = 0.0f;
    float turbulence_scale = 1.2f;
    int turbulence_octaves = 3;
    float turbulence_lacunarity = 2.0f;
    float turbulence_persistence = 0.5f;
    float turbulence_speed = 0.5f;
    // ★ MEASUREMENT, NOT A SETTING. Octaves the grid can actually carry at this
    // voxel size; writes to it are ignored. `turbulence_octaves` above is what
    // was asked for, and the two differ whenever the finest octave's wavelength
    // falls under four cells — at which point the noise is grid-scale speckle
    // rather than turbulence, and a dial reading 5 while 3 run is exactly the
    // panel-lies failure this field exists to prevent.
    int turbulence_octaves_effective = 3;
};

// The chemistry itself (flammable, flash point, vaporization) is the domain's
// default substance; these are the combustion controls layered on top.
struct CombustibleFluidSettings {
    bool enabled = false;
    bool auto_ignite = false;
    float ignition_temperature = 0.8f;
    float evaporation_rate = 0.35f;
    float surface_fuel_capacity = 4.0f;
    float heat_release = 2.0f;
    float smoke_yield = 0.45f;
    float surface_cooling = 0.35f;
};

// ★★★★ Moving a simulation domain carries everything anchored to it.
//   Until 2026-09-24 there was no way to move a domain from a script at all,
//   which is why this failure went uncaught: the box moved, its emitters stayed
//   where they were, and the re-simulated smoke reappearing at the old spot read
//   as a stale cache instead of as stale emitters.
//   ★ `sources_carried` is the measurement that tells the two apart. A move that
//   reports 0 on a domain that visibly owns emitters means they are PARENTED --
//   those follow their parent object, not the domain, on purpose.
struct SimulationDomainMoveResult {
    int sources_carried = 0;
    Vec3 center;
    Vec3 bounds_min;
    Vec3 bounds_max;
};

// Works for gas AND fluid domains: they share one descriptor, so they share one
// mover. Fails when no domain carries that name.
Result moveSimulationDomain(const std::string& domain_name, const Vec3& delta,
                            SimulationDomainMoveResult& out);

struct SimulationFlowSourceInfo {
    uint64_t producer_uid = 0; // Read-only stable timeline identity.
    std::string name;
    std::string domain;
    std::string phase = "auto";
    std::string source_mode = "point"; // point|object_bounds|mesh_surface
    std::string source_object;
    bool enabled = true;
    // Object binding. When set, `position`/`velocity` are parent-LOCAL.
    std::string parent_object;
    std::string velocity_space = "local"; // local|world
    float inherit_velocity = 1.0f;
    Vec3 position = Vec3(0.0f, 1.0f, 0.0f);
    Vec3 velocity = Vec3(0.0f, 1.0f, 0.0f);
    float radius = 0.35f;
    float velocity_coupling = 8.0f;
    float density = 1.0f;
    float temperature = 0.0f;
    float fuel = 0.0f;
    float falloff = 1.0f;
    // Liquid source mode; runtime diagnostics below are read-only.
    std::string liquid_emission = "rate"; // rate|inflow|outflow
    double fluid_flux_m3_s = 0;
    double fluid_flux_target_m3_s = 0;
    int fluid_overpack_dropped_total = 0;
    double drained_mass_kg_step = 0;
    double drained_mass_kg_total = 0;
    std::string liquid_emission_status;
    float fluid_particles_per_second = 1000.0f;
    float particle_pool_weight = 1.0f;
    int pool_requested_particles = 0;
    int pool_granted_particles = 0;
    float fluid_velocity_spread = 0.15f;
    bool fluid_emit_along_normal = false;
    // Substance this source pours; empty = untagged (domain material).
    std::string fluid_substance;
    // Kelvin the emitted liquid is born at. Off = the domain ambient. NOT the
    // `temperature` above, which is the gas solver's normalised unit.
    bool  fluid_temperature_override = false;
    float fluid_temperature_kelvin = 353.0f;
    // Read-only (2026-10-20, replaces fluid_born_solid, which said "solid" for
    // a liquid capped at its boiling point too, and reported a birth for gas
    // sources): the Kelvin particles are born at, the constitutive model they
    // are born in ("fluid", "granular", "elastic"; "" = this source pours no
    // particles - a gas source of a domain with a gas phase), and why the
    // ambient was overridden: "solid_under_melt" (Snow, Ice kept solid in a
    // warmer domain), "liquid_at_boiling" (a liquid never born above Tb), or "".
    float       fluid_birth_kelvin = 0.0f;
    std::string fluid_birth_model;
    std::string fluid_birth_lowered;
    // Wet-at-birth fraction of the grain substance's water capacity (0..1).
    RayTrophiSim::Fluid::SourceSplatGeometry splat_geometry;
    float grain_birth_saturation = 0.0f;
    bool use_time_limit = false;
    float start_time = 0.0f;
    float end_time = 5.0f;
    // Total material this source may pour, kg (rest mass + birth pore water).
    // Replaced use_particle_limit/max_emitted_particles (2026-10-27).
    bool use_mass_limit = false;
    float max_emitted_mass_kg = 100.0f;
    // Read-only runtime: emitted since the reset, and what the domain's Max
    // Particles ceiling withheld (last step / since the reset). withheld > 0
    // means the source is not pouring its authored rate.
    int total_emitted_particles = 0;
    double total_emitted_mass_kg = 0.0;
    // Read-only: one parcel's birth mass for this source now (grain sphere
    // mass, or the liquid voxel/PPC mass); 0 = it pours no particles. A mass
    // budget for N parcels is N x this.
    double parcel_mass_kg = 0.0;
    double withheld_mass_kg_step = 0.0;
    double withheld_mass_kg_total = 0.0;
};

struct SimulationColliderInfo {
    std::string name;
    std::string source_mode = "plane"; // plane|sphere|capsule|aabb|obb|mesh_sdf|convex|mesh_bvh
    std::string source_object;
    bool enabled = true;
    bool fluid_collision_enabled = true;
    float plane_y = 0.0f;
    Vec3 sphere_center = Vec3(0.0f, 1.0f, 0.0f);
    float sphere_radius = 1.0f;
    Vec3 capsule_start = Vec3(0.0f);
    Vec3 capsule_end = Vec3(0.0f, 2.0f, 0.0f);
    float capsule_radius = 0.5f;
    Vec3 bounds_min = Vec3(-1.0f);
    Vec3 bounds_max = Vec3(1.0f);
    float friction = 0.0f;       // particle systems: tangential speed lost per hit, 0..1
    float restitution = 0.35f;
    float thickness = 0.0f;
    // Contact surface for continuum bodies (docs/dev/COLLIDER_TEMAS_YUZEYI.md):
    // Coulomb mu of the MPM lane's wall contact, and the tensile stress (Pa) the
    // surface holds before a body lets go. Not `friction` above: that one is a
    // per-hit speed loss fraction for particle systems, a different unit.
    float contact_friction = 0.5f;
    float contact_adhesion_pa = 0.0f;
    int sdf_resolution_mode = 1; // 0=32^3, 1=64^3, 2=128^3
    bool sdf_ready = false;      // read-only asynchronous cook status
    int sdf_resolution = 0;      // read-only cooked cubic resolution
    int sdf_dims[3] = {0, 0, 0}; // read-only cooked lattice (Auto is per axis)
    bool sdf_cooked_on_gpu = false; // read-only: P2 GPU cook, else CPU worker
    float sdf_cook_ms = 0.0f;       // read-only: last cook's wall time
    // Read-only: the shape the solvers actually resolve THIS frame. For an
    // object-bound collider bounds_min/max above are only the authored fallback
    // box; the live shape comes from the source object, and a reader that only
    // saw bounds_min/max could not tell a collider that follows its object from
    // one stuck at an old pose. resolved_size is the oriented box edge lengths
    // (OBB-family modes) or the world AABB size (aabb).
    bool resolved_valid = false;
    Vec3 resolved_world_min = Vec3(0.0f);
    Vec3 resolved_world_max = Vec3(0.0f);
    Vec3 resolved_size = Vec3(0.0f);
    bool gas_interaction_enabled = false;
    float gas_density_rate = 0.0f;
    float gas_temperature_rate = 0.0f;
    float gas_fuel_rate = 0.0f;
    float gas_flame_rate = 0.0f;
    bool gas_ignite_on_contact = false;
    // ── Material State Field (thermo-chemistry) ──────────────────────────────
    // What this object is made of. Drives pyrolysis/ignition/charring from real
    // physical constants; see MaterialStateField.h. This is how "the crate in
    // the room catches fire from the burning floor" is authored.
    std::string msf_substance = "Wood (Oak)";
    bool  msf_override_ignition = false;
    float msf_ignition_kelvin = 573.0f;
    float msf_burn_rate_scale = 1.0f;
    float msf_fuel_capacity_scale = 1.0f;
    int   msf_mask_resolution = 128;
    bool  msf_generate_char_mask = true;
    bool  msf_auto_transfer = false;
    std::string msf_transfer_domain;
    float msf_transfer_rate_kg_s = 0.10f;
    float msf_transfer_min_mass_kg = 0.01f;
    float msf_transfer_particles_per_kg = 2048.0f;
    uint32_t msf_transfer_max_batch_particles = 256u;
    Vec3 msf_transfer_velocity = Vec3(0.0f, -0.1f, 0.0f);
    bool msf_melt_flow_enabled = true;
    float msf_melt_height_loss = 0.85f;
    float msf_melt_spread = 1.50f;
    bool msf_melt_sdf_refresh = false; // legacy; explicit force rebuild is authoritative
    uint32_t msf_melt_sdf_revision_interval = 4u;
    float msf_melt_sdf_change_threshold = 0.025f;
};

// Per-domain volume appearance. Separated from GasDomainSettings because it is
// a LOOK, not a solver setting — and because a fire domain rendered with the
// default smoke preset has no blackbody emission at all, so it simulates fire
// correctly and shows flat grey. Scripts need to be able to fix that.
struct GasShaderSettings {
    std::string preset = "fire";   // fire|smoke  (applied first, then overrides)
    float density_multiplier = 1.0f;
    float density_cutoff = 0.01f;
    float blackbody_intensity = 5.0f;
    float temperature_min = 800.0f;   // Kelvin
    float temperature_max = 1900.0f;  // Kelvin
    float scattering_coefficient = 0.15f;
    float absorption_coefficient = 0.5f;
    // ── Ray march budget ────────────────────────────────────────────────────
    // Panel-only until 2026-09-20, which made the march impossible to tune or
    // verify from a script — and the march is exactly what the blocking
    // complaint was about. voxel_step_multiplier is the primary sample spacing
    // in VOXELS (0.5 = one sample every other voxel), so it follows the domain
    // resolution instead of a world-space constant. max_steps is a strict
    // per-ray ceiling; the realtime raster viewport applies its own ceiling on
    // top (96/256/512 by viewport quality preset), so raising max_steps past
    // that does nothing there while still affecting RT and the final render.
    float voxel_step_multiplier = 0.5f;
    int   max_steps = 128;
    int   shadow_steps = 8;
    int   shadow_stride = 4;
    float shadow_strength = 0.8f;
    // Path-traced multiple scattering (Vulkan RT random walk); see
    // VolumeShader::ScatteringSettings::random_walk. Off = the march.
    bool  random_walk = false;
    int   random_walk_max_events = 32;   // 8..512
    int   random_walk_exact_events = 4;   // 1..512, then similarity (sigma_s(1-g), isotropic)
};

Result getGasShaderSettings(const std::string& domain_id_or_name,
                            GasShaderSettings& out_settings);
Result updateGasShaderSettings(const std::string& domain_id_or_name,
                               const GasShaderSettings& settings);

// The FOG view's medium of a liquid domain (desc.fluid_fog_shader), the shader
// the panel's "Edit Fog Medium..." opens. Was panel-only: a black region inside
// fog could not be A/B'd against "less fog" without a human dragging a slider.
// Reading a domain whose fog has not drawn yet reports the default recipe
// (makeLiquidFogShader) and `created: false`; writing creates it from that
// recipe first, exactly as the fog sync would.
struct FluidFogShaderSettings {
    bool  created = false;   // false: no fog drawn yet, values are the default recipe
    float density_multiplier = 50.0f;
    float density_cutoff = 0.01f;
    float scattering_coefficient = 1.0f;
    Vec3  scattering_color = Vec3(0.55f, 0.74f, 0.92f);
    float anisotropy = 0.0f;
    float anisotropy_back = -0.3f;   // backward HG lobe, -0.99..0
    float lobe_mix = 0.7f;           // 1 = all forward lobe
    float multi_scatter = 0.3f;      // multi-scatter approximation (0..1), see the volume panel
    float absorption_coefficient = 2.0f;
    Vec3  absorption_color = Vec3(0.15f, 0.42f, 0.78f);
    float voxel_step_multiplier = 1.0f;
    int   max_steps = 128;
    int   shadow_steps = 8;
    int   shadow_stride = 1;
    float shadow_strength = 1.0f;
    // Path-traced multiple scattering (Vulkan RT random walk); see
    // VolumeShader::ScatteringSettings::random_walk. Off = the march.
    bool  random_walk = false;
    int   random_walk_max_events = 32;   // 8..512
    int   random_walk_exact_events = 4;   // 1..512, then similarity (sigma_s(1-g), isotropic)
};
// A domain's thermal environment (gas OR liquid): the world ambient/oxygen, or
// the domain's own override inside its bounds. The panel's Environment tab
// edits the same three fields. The liquid's cooling reads the override too
// (fluidDomainAmbientKelvin) although the panel used to offer it on gas only.
struct DomainEnvironmentInfo {
    bool  override_enabled = false;
    float ambient_kelvin = 293.0f;      // the domain's own value (used when overriding)
    float oxygen = 1.0f;                // 0..1, the domain's own value
    float effective_ambient_kelvin = 293.0f;   // what the solvers read
    float effective_oxygen = 1.0f;
    float world_ambient_kelvin = 293.0f;
    float world_oxygen = 1.0f;
};
Result getDomainEnvironment(const std::string& domain_id_or_name, DomainEnvironmentInfo& out);
// Unset optionals are left alone. ambient_kelvin is rejected outside [0, 3000]
// (the panel's range); oxygen is clamped to 0..1 like world.set_thermal.
Result setDomainEnvironment(const std::string& domain_id_or_name,
                            std::optional<bool> override_enabled,
                            std::optional<float> ambient_kelvin,
                            std::optional<float> oxygen);

Result getFluidFogShaderSettings(const std::string& domain_id_or_name,
                                 FluidFogShaderSettings& out_settings);
Result updateFluidFogShaderSettings(const std::string& domain_id_or_name,
                                    const FluidFogShaderSettings& settings);
// The liquid BODY behind a SurfaceSDF isosurface. The iso walk reads exactly
// three fields of the domain's surface volume shader (desc.shader):
//   absorption_color x absorption_coefficient — Beer-Lambert depth absorption
//     of the body, applied under a bound surface material too;
//   refraction_tint — the colour cast of the BUILT-IN dielectric's refracted
//     lobe only; a bound material owns its own transmission colour
//     (tint_active reports which case holds).
// Density, emission and the rest of that shader are fog controls and do not
// reach the surface, which is why this is not a full shader editor.
// The shader is created and tuned by the render sync on the first surface
// draw; writing before that fails instead of installing an untuned preset
// (an untuned gas preset walks 16 steps and renders the body black).
struct FluidSurfaceInteriorSettings {
    bool  created = false;
    bool  tint_active = true;
    Vec3  absorption_color = Vec3(0.85f, 0.40f, 0.12f);
    float absorption_coefficient = 2.5f;     // per world unit of depth
    Vec3  refraction_tint = Vec3(0.92f, 0.96f, 1.0f);
};
// Route parcels of a state label to a view: `routes` maps label name
// (unknown, body, spray, foam, bubble, mist, frozen) to follow | sdf | splat |
// fog | hidden. reset_defaults first restores the design table. Unknown
// names fail the whole call and change nothing. Render only: never re-simulates.
Result setFluidLabelRoutes(const std::string& domain_id_or_name,
                           const std::vector<std::pair<std::string, std::string>>& routes,
                           bool reset_defaults);
Result getFluidSurfaceInterior(const std::string& domain_id_or_name,
                               FluidSurfaceInteriorSettings& out);

// Fingerprint of a liquid domain's live particle state, for determinism
// probes. The hashes are over the exact float BITS (FNV-1a), so two runs
// match only if every parcel is bit-identical in the same order; the
// centroid and mean speed are the tolerant view of the same state.
// Whitewater (massless secondary) particles are reported separately: the
// Faz 2-W gate is that enabling whitewater leaves the PRIMARY hashes intact.
struct FluidStateDigest {
    bool     live = false;
    uint64_t particles = 0;
    uint64_t position_hash = 0, velocity_hash = 0;
    double   centroid[3] = { 0.0, 0.0, 0.0 };
    double   mean_speed = 0.0;
    bool bounds_measured = false;
    double bounds_min[3] = {0.0, 0.0, 0.0};
    double bounds_max[3] = {0.0, 0.0, 0.0};
    // 5th/95th percentile per axis: the body's extent without the few strays
    // that set bounds_min/max (an elastic test read 0.35 vs 0.64 m width from
    // run to run on the same shape, 2026-11-02).
    double bounds_p05[3] = {0.0, 0.0, 0.0};
    double bounds_p95[3] = {0.0, 0.0, 0.0};
    uint64_t whitewater_particles = 0;
    uint64_t whitewater_position_hash = 0;
};
Result getFluidStateDigest(const std::string& domain_id_or_name, FluidStateDigest& out);

// The hottest and coldest live particles of a domain, each with what it is
// (2026-10-21). thermal_max_kelvin says THAT a parcel ran past every source;
// only this says WHICH one: its substance, solver model, mass and phase share.
// Unwritten particles (0 K or non-finite) are skipped, as in particle_max_kelvin.
struct FluidParticleProbe {
    uint64_t    index = 0;          // slot in the live particle arrays (not stable)
    uint64_t    particle_id = 0;    // stable identity; 0 = the domain keeps none
    std::string substance;          // resolved name; "" = untagged (domain default)
    uint32_t    substance_tag = 0;
    std::string model;              // fluid | granular | elastic | auto
    std::string granular_transport; // dem | mpm for a granular parcel, else ""
    float       kelvin = 0.0f;
    float       mass_fraction = 0.0f;
    float       rest_mass_kg = 0.0f;
    float       fusion_solid_fraction = -1.0f;  // -1 = unresolved (NaN) or absent
    float       pore_water_kg = 0.0f;
    bool        frozen = false;     // kParticleFlagFrozen
    double      position[3] = { 0.0, 0.0, 0.0 };
    double      velocity[3] = { 0.0, 0.0, 0.0 };
    float       speed = 0.0f;
    // MPM granular state (zero / false where the parcel carries none).
    bool        granular_sleeping = false;   // settle's sleep flag
    bool        granular_detached = false;   // cohesion broken (snow/soil)
    float       granular_damage = 0.0f;
    float       granular_pressure = 0.0f;    // -trace(stress)/3, Pa per unit density
    // Settle's support measure: mean acceleration along gravity (m/s^2);
    // "supported" below 0.25 g. -1 = not yet measured.
    float       support_accel = -1.0f;
};
struct FluidParticleExtremes {
    bool     live = false;
    uint64_t particles = 0;         // live particle count
    uint64_t measured = 0;          // particles with a written temperature
    std::vector<FluidParticleProbe> hottest;  // descending kelvin
    std::vector<FluidParticleProbe> coldest;  // ascending kelvin
    // Descending speed: what keeps an MPM domain from sleeping.
    std::vector<FluidParticleProbe> fastest;
};
// count 1..64 per list.
Result getFluidParticleExtremes(const std::string& domain_id_or_name, uint32_t count,
                                FluidParticleExtremes& out);

// GPU surface builder vs the CPU reference on the same live particles
// (docs/dev/GPU_YUZEY_LEVEL_SET.md). Metres; compared = cells where either
// side is inside the narrow band. gpu_ok=false with gpu_status = why the GPU
// route refused (or failed); live=false = the domain has not stepped.
struct FluidSurfaceParity {
    bool     live = false;
    bool     gpu_ok = false;
    std::string gpu_status;
    uint64_t particles = 0;
    int      grid[3] = {0, 0, 0};
    float    voxel = 0.0f;
    uint64_t cells = 0;
    uint64_t compared_cells = 0;
    uint64_t cpu_active = 0;
    uint64_t gpu_active = 0;
    uint64_t band_mismatch = 0;     // inside the band on one side only
    uint64_t sign_mismatch = 0;     // the surface on opposite sides of a cell
    double   max_abs_phi = 0.0;
    double   mean_abs_phi = 0.0;
    double   max_abs_phi_over_h = 0.0;
    bool     uvw_compared = false;
    double   uvw_max_abs = 0.0;     // material-coordinate residual, metres
    // Per-substance material mixture: whether each side built one (a single-
    // material domain builds none on either), cells whose material pair
    // differs, largest blend-weight difference.
    bool     composition_cpu = false;
    bool     composition_gpu = false;
    uint64_t composition_slot_mismatch = 0;
    double   composition_weight_max_abs = 0.0;
    double   cpu_ms = 0.0;
    double   gpu_ms = 0.0;          // host wall time including the device wait
    uint64_t upload_bytes = 0;
    uint64_t download_bytes = 0;
};
Result getFluidSurfaceParity(const std::string& domain_id_or_name, FluidSurfaceParity& out);

// The hottest and the most vapour-laden air cells of a Matter domain's gas
// grid (2026-10-21). Rain parcels are born at their cell's rain temperature,
// so a parcel past every source means an air cell past it; this says which
// cell and what it holds. air_kelvin is T (the field holds Tv); vapour above
// pure_vapour_kg_m3 (1 atm of pure vapour at that T) is vapour past its
// physical ceiling.
struct FluidGasCellProbe {
    uint64_t cell = 0;
    int      ijk[3] = { 0, 0, 0 };
    double   center[3] = { 0.0, 0.0, 0.0 };
    float    virtual_kelvin = 0.0f;     // the field's Tv
    float    air_kelvin = 0.0f;         // T behind Tv
    float    vapour_kg = 0.0f;
    float    vapour_kg_m3 = 0.0f;
    float    pure_vapour_kg_m3 = 0.0f;  // P Mv / (R T)
    float    condensate_kg = 0.0f;      // fog water
    float    rain_kg = 0.0f;
    float    rain_kelvin = 0.0f;        // rain energy / (c rain); 0 = no rain
    float    foreign_kg = 0.0f;
    float    energy_j = 0.0f;
    bool     solid = false;
};
struct FluidGasCellExtremes {
    bool     live = false;
    bool     inventory = false;   // the domain carries a vapour inventory
    std::string condensable_substance;
    uint64_t cells = 0;
    double   voxel_m = 0.0;
    float    max_vapour_over_pure = 0.0f;  // over every fluid cell
    std::vector<FluidGasCellProbe> hottest;       // by air_kelvin, descending
    std::vector<FluidGasCellProbe> most_vapour;   // by vapour_kg_m3, descending
};
// count 1..64 per list.
Result getFluidGasCellExtremes(const std::string& domain_id_or_name, uint32_t count,
                               FluidGasCellExtremes& out);

// The collider distance the MPM grid contact reads (grid.solid_phi, metres,
// < 0 inside), at world points (fluid.sample_solid_phi).
struct FluidSolidPhiSample {
    int32_t ijk[3] = {0, 0, 0};  // cell holding the point (clamped)
    bool  solid = false;         // the cell mask (centre inside a collider)
    bool  cell_has_phi = false;  // a collider wrote this cell's distance
    float cell_phi = 0.0f;       // the cell centre's distance
    // Trilinear over the 8 surrounding cell centres, cells without a distance
    // read as 2 h: the value the parcel safety push and phi_face see.
    float phi = 0.0f;
};
// 1..4096 points. voxel_m is the grid's h; has_phi_field false = no collider
// stamped a distance (the field is not allocated).
Result sampleFluidSolidPhi(const std::string& domain_id_or_name,
                           const std::vector<std::array<float, 3>>& points,
                           std::vector<FluidSolidPhiSample>& out, double& voxel_m,
                           bool& has_phi_field);

// A liquid domain's particle budget (the panel's Max Particles). Seeding and
// emitters stop at it. No ceiling (at least 1); the panel's 10M is a drag range.
Result setFluidMaxParticles(const std::string& domain_id_or_name, uint64_t max_particles);
// Liquid pressure solve: iteration cap (>= 1), relative residual (> 0;
// the solvers clamp to [1e-8, 1e-2]) and whether the cap grows with the grid
// (effective cap = max(cap, 4 x longest axis)). Null keeps a value.
// fluid.set_param pressure_iterations / pressure_relative_residual /
// pressure_iterations_grid_scaled.
Result setFluidPressureSolver(const std::string& domain_id_or_name, const int* iterations,
                              const float* relative_residual,
                              const bool* grid_scaled = nullptr);
// The grid's per-axis density knob (panel: Max Auto Resolution), gas or liquid.
// No ceiling (at least 32). The resource budget, when enforced, may still
// coarsen the grid, and a GPU grid stops at ~1080^3 cells (32-bit face
// indices); read the result back as fluid.get resolution / voxel_size.
Result setFluidMaxResolution(const std::string& domain_id_or_name, int max_auto_resolution);

// Whitewater (Ihmsen spray / foam / bubbles): the secondary, massless particle
// layer, a stand-in for what the solver cannot resolve. `params` is the
// domain's FoamParams. WHERE each type is drawn is not a whitewater setting:
// the domain's label routes decide it (fluid.set_label_views), the same rows
// that route the solver's own spray / foam / bubble parcels.
struct WhitewaterStats {
    bool     live = false;          // the domain has a live state to count
    uint64_t alive = 0, spray = 0, foam = 0, bubble = 0, spawned = 0;
    float    gen_ms = 0.0f, advect_ms = 0.0f;
    bool     crit_on_gpu = false, neigh_on_gpu = false;
    bool     inputs_current = false, overflow_fallback = false;
    uint64_t bin_cells = 0, bin_bytes = 0;
    float    input_ms = 0.0f;
    // Resolved view per type ("sdf" | "splat" | "fog" | "hidden"): the answer
    // of the label routes, not live content.
    std::string spray_view, foam_view, bubble_view;
    // Live whitewater per resolved view (0 without a live state).
    uint64_t in_sdf = 0, in_splat = 0, in_fog = 0, hidden = 0;
};
Result getFluidWhitewater(const std::string& domain_id_or_name,
                          RayTrophiSim::Fluid::FoamParams& params,
                          WhitewaterStats& stats);
// Validates everything before writing: a range with min >= max, a bubble
// threshold not above the spray threshold or a negative rate fails the call
// and changes nothing. A change to generation or
// dynamics drops the RAM timeline cache (the foam is simulated state); a
// render-only change just repaints.
Result setFluidWhitewater(const std::string& domain_id_or_name,
                          const RayTrophiSim::Fluid::FoamParams& params);
// Unset optionals are left alone. Colours are clamped to 0..1, the
// coefficient to >= 0.
Result setFluidSurfaceInterior(const std::string& domain_id_or_name,
                               std::optional<Vec3> absorption_color,
                               std::optional<float> absorption_coefficient,
                               std::optional<Vec3> refraction_tint);
// Substance library: built-ins (read-only) followed by project substances
// derived from them (docs/dev/MADDE_TIPLERI_TASARIMI.md). Temperatures are
// Kelvin, energy J/kg, viscosity m^2/s; every field is keyed as in
// RayTrophiSim::substanceFieldSpecs().
struct SubstanceSummary {
    std::string name;
    std::string based_on;   // empty for a built-in
    std::string category;   // liquid | granular | solid | fuel
    bool builtin = false;
    std::string catalogue_json; // Shared family/tier/origin metadata, JSON object.
};
Result listSubstances(std::vector<SubstanceSummary>& out);
// Resolved fields/overrides, catalogue metadata, edit_scope and affected_references.
Result getSubstance(const std::string& name, std::string& out_json);
// A new project substance identical to `based_on`. Built-ins are edited this way.
Result deriveSubstance(const std::string& name, const std::string& based_on);
// Patch fields of a project substance; null drops an override. Transactional.
// Invalidates the simulation: the frames were solved with the old values.
Result setSubstanceFields(const std::string& name, const std::string& fields_json);
// Refuses while a flow source, collider, domain binding or another substance
// still names it ("missing" must never read as "deleted").
Result removeSubstance(const std::string& name);

struct MaterialFieldInfo {
    std::string object_key;
    std::string substance;
    uint64_t topology_generation = 0;
    uint64_t content_generation = 0;
    uint32_t element_count = 0;
    int mask_resolution = 0;
    bool centers_dirty = false;
    float mean_integrity = 1.0f;
    float minimum_integrity = 1.0f;
    float mass_loss = 0.0f;
    float initial_mass = 0.0f;
    float solid_mass = 0.0f;
    float pyrolyzed_mass = 0.0f;
    float molten_reservoir_mass = 0.0f;
    float transferred_mass = 0.0f;
    // Contact-heat body model: each element stands for area * thermal_depth_m
    // of the body. A closed mesh gets volume/area (capped at the Biot depth),
    // an open one a 1 mm sheet. surface_area_m2 * thermal_depth_m * rho * c is
    // the heat capacity the liquid sees, so "hot iron in water" can tell a
    // solid block from a hollow shell without guessing from the decay curve.
    float thermal_depth_m = 0.0f;
    float surface_area_m2 = 0.0f;
    // Surface water held now (host copy), kg, and the wettest element's
    // saturation water / water_capacity_kg_m2 (2026-10-18).
    double surface_water_kg = 0.0;
    float max_water_saturation = 0.0f;
    // ★ Read the header comment on MaterialMassBudgetSummary before treating
    // mass_conservation_error as a pass/fail gate. It is now measured on the RAW
    // field, so it can be non-zero — that is the whole point. It used to be
    // derived from the four clamped masses above, which made it structurally
    // incapable of reporting anything but 0.0.
    float mass_conservation_error = 0.0f;
    // The two independent ways the budget can break, reported separately so a
    // failure names itself: overflow = one kilogram spent by two processes,
    // negative = a sink ran backwards.
    float mass_budget_overflow = 0.0f;
    float mass_negative = 0.0f;
    uint32_t mass_invalid_elements = 0u;
    // Element temperature (Kelvin) from the last host readback; valid=false
    // until one has landed, so a missing copy never reads as "293 K".
    bool temperature_valid = false;
    // ★ valid says a copy EXISTS, not that it is current: an empty domain
    // requests no readback, so the copy can date from the field's creation
    // (Ek 11, 2026-10-19: 293.7 K reported while the shell was at 390 K).
    // fresh = taken after the last device dispatch. Every msf.fields call
    // requests the next one, so a stale read heals after one step.
    bool temperature_fresh = false;
    float mean_kelvin = 0.0f;
    float min_kelvin = 0.0f;
    float max_kelvin = 0.0f;
    std::vector<std::string> semantics;
};

// Read-only Phase-0 field-contract view used by scripts and diagnostics.
Result listMaterialFields(std::vector<MaterialFieldInfo>& out_fields);
// One-shot ignition (RtApiFluid.cpp). There is no direct "set surface
// temperature" path: MSF surfaces are heated by Thermal force fields, so this
// places a short-lived Thermal field (sphere, `radius` = falloff radius) that
// relaxes the surface under it toward ambient + delta_kelvin, then expires by
// its own end_frame (expired ones are removed on the next call). Whether the
// surface then burns is the substance's call (ignition_kelvin, fuel).
// entity: heats the object's whole MSF field (radius <= 0: its bounding
// radius). position: needs radius > 0. Fails with "no MSF domain in scene"
// when no object carries a Material State Field.
struct MsfIgniteRequest {
    bool has_position = false;
    Vec3 position;
    std::string entity;
    float radius = 0.0f;
    float delta_kelvin = 900.0f;
    float duration_s = 1.0f;
};
struct MsfIgniteInfo {
    std::string field_name;    // the ephemeral Thermal force field
    Vec3 position;
    float radius = 0.0f;
    int start_frame = 0;
    int end_frame = 0;
    int fields_in_scene = 0;   // MSF fields existing (objects that can burn)
};
Result msfIgnite(const MsfIgniteRequest& request, MsfIgniteInfo& out);

// The host surface-water budget of the last frame (2026-10-18): water is mass,
// taken from liquid parcels (absorbed) and released as vapour into a gas
// inventory or the atmosphere (vented), its latent heat paid by the surface.
// stale = a wet surface waited for a fresh host copy (the budget did not run).
struct SurfaceWaterBudgetInfo {
    bool ran = false;
    bool stale = false;
    double surface_water_kg = 0.0;
    double absorbed_kg = 0.0;
    double evaporated_kg = 0.0;
    double evaporation_latent_j = 0.0;
    double vapour_vented_kg = 0.0;
    float mean_kg_m2 = 0.0f;
    float max_kg_m2 = 0.0f;
    uint32_t wet_elements = 0;
};
Result getSurfaceWaterBudget(SurfaceWaterBudgetInfo& out);

struct MoltenMassTransferInfo {
    uint64_t queued = 0, completed = 0;
    uint64_t deferred_no_domain = 0, deferred_no_capacity = 0;
    // Requests that ended without transferring and without being retried, and
    // requests thrown away because the simulation was reset or a cached frame
    // restored. Both used to be invisible.
    uint64_t dropped = 0, discarded_on_reset = 0;
    float requested_mass = 0.0f, transferred_mass = 0.0f;
    uint64_t spawned_particles = 0;
    std::string last_object, last_domain, last_substance;
    float last_temperature_kelvin = 0.0f;
    float last_combustible_fraction = 0.0f;
    uint64_t live_tagged_particles = 0;
    float mean_remaining_mass_fraction = 0.0f;
};
Result queueMoltenMassTransfer(const std::string& object_key,
                               const std::string& preferred_domain,
                               float mass_kg, float particles_per_kg,
                               Vec3 velocity, uint64_t& out_sequence);
Result getMoltenMassTransferInfo(MoltenMassTransferInfo& out);

Result createFluidDomain(const std::string& name, Vec3 domain_min, Vec3 domain_max,
                         float voxel_size, const std::string& type, FluidDomainInfo& out_info);
Result removeFluidDomain(const std::string& domain_id_or_name);
Result getFluidDomain(const std::string& domain_id_or_name, FluidDomainInfo& out_info);
// Enumerate every simulation grid domain (liquid AND gas) across all particle
// systems. Without this a script can only address domains whose names it
// authored itself, so it can never clean up what a UI preset left behind.
Result listFluidDomains(std::vector<FluidDomainInfo>& out_domains);
// ★★★ seed_min/seed_max are POINTERS, and null means "derive from the domain".
//
// Both channels used to substitute the same hardcoded box, (-0.5, 1.0, -0.5) to
// (0.5, 1.5, 0.5), when the caller omitted the region. That box is not derived
// from anything: any domain that does not happen to contain it seeds nothing.
// Combined with the empty-overlap silence this produced a call that succeeded,
// created no particles, and left the caller to blame the solver (measured
// 2026-08-19).
//
// Null now fills the bottom half of the domain, inset by one voxel, which is
// what "seed this tank" means and is correct for every domain rather than for
// one. Passing a region explicitly is unchanged, and a region that does not
// overlap the domain is now REFUSED with both boxes in the message.
Result seedFluidParticles(const std::string& domain_id_or_name,
                           const Vec3* seed_min, const Vec3* seed_max,
                           int particles_per_cell = 4, bool replace = true,
                           bool persistent = false, float fill_level = -1.0f,
                           float grain_saturation = -1.0f);
// fill_level >= 0: Fill Domain (resting tank up to that fraction of the domain
// height, a persistent FillLevel recipe; seed_min/max ignored). Seeded parcels
// are the domain's Default Substance in either mode.
Result clearFluidParticles(const std::string& domain_id_or_name,
                           bool clear_seed_recipe = false);
// Fill the INSIDE of a scene object (Seed Mode "Mesh Volume"), e.g. a hidden
// castle mesh seeded with sand. Liquid/MPM parcels use particles_per_cell like
// a box seed; DEM grains use their physical packing. Fails (and seeds nothing)
// when the object is missing, does not overlap the domain, or has no inside on
// the domain grid (an open surface).
Result seedFluidParticlesFromMesh(const std::string& domain_id_or_name,
                                  const std::string& object_name,
                                  int particles_per_cell = 8, bool replace = true,
                                  bool persistent = false,
                                  float grain_saturation = -1.0f);
// Seed settle: a seed (and on request any current particles) is relaxed to
// rest before t = 0 without advancing time (MatterSeedSettle). Null keeps a
// setting; request = settle the current particles at the start of the next
// step. fluid.list_domains reports settle_*.
Result settleFluidDomain(const std::string& domain_id_or_name, const bool* on_seed,
                         const int* max_steps, const float* displacement_m, bool request);
// Assign by material NAME so scripts never depend on unstable registry ids.
// Empty clears the override (scene default / source-object face materials).
Result setFluidSplatMaterial(const std::string& domain_id_or_name,
                             const std::string& material_name);
Result updateFluidDomain(const std::string& domain_id_or_name,
                         const Vec3* domain_min = nullptr, const Vec3* domain_max = nullptr,
                         const float* voxel_size = nullptr, const std::string* render_mode = nullptr,
                         const std::string* backend = nullptr, const std::string* boundary = nullptr,
                         // The domain's material, by substance NAME (substance.list).
                         // Writes the substance's solver hints once and resolves
                         // its physics; viscosity and the granular skeleton are
                         // edited on the substance, not here.
                         const std::string* default_substance = nullptr,
                         const int* viscosity_sweeps = nullptr,
                         const float* viscosity_wall_slip = nullptr,
                         // Scene material shading the SurfaceSDF isosurface, BY NAME.
                         // Empty string clears it back to the built-in dielectric.
                         // A name and not an index: material ids shift as the scene
                         // is edited, so an id in a script is a number nobody can
                         // check, and pointing at the wrong material is silent.
                         const std::string* surface_material = nullptr,
                         // Geometric SurfaceSDF dilation in simulation voxels.
                         // Bounded to [-0.75, 1.25]; constant reconstruction cost.
                         const float* surface_offset_voxels = nullptr,
                         // Procedural porosity — see FluidDomainInfo::pore_*.
                         // On the DOMAIN because a pore is a property of the
                         // SUBSTANCE, and because the gas/liquid handoff arbiter
                         // evaluates the same field: the two must agree term for
                         // term or smoke is clipped against a surface the shader
                         // never draws.
                         const float* pore_amount = nullptr,
                         const float* pore_scale = nullptr,
                         const float* pore_detail = nullptr,
                         // Coordinate space every isosurface pattern is
                         // addressed in — textures, resin interior, porosity and
                         // the opacity mask, all through one anchor.
                         // 0 = Material (carried by the liquid, default and
                         //     identical to World until something moves),
                         // 1 = Domain (carried by the container),
                         // 2 = World (fixed to the scene).
                         // Out-of-range values are clamped, not rejected: this
                         // is a look control and refusing a script mid-sequence
                         // over a typo'd enum is worse than snapping it.
                         const int* coord_space = nullptr,
                         // Solver steps between resets of one material-coordinate
                         // generation. Clamped to >= 2: below that the two
                         // generations reset on the same step and stop being two.
                         const int* uvw_refresh_period = nullptr,
                         // Solid-phase coupling for this domain.
                         //   solid_phase       — master switch. Off leaves every
                         //     substance's authored phase intact and simply
                         //     stamps nothing, so it is the one control that
                         //     answers "is the solid causing this?" without
                         //     destroying the setup being tested.
                         //   solid_phase_fill  — cell fill fraction (of the seed
                         //     density) required to block. Too low dams a
                         //     channel with one stray parcel; too high blocks
                         //     nothing while the panel still says Solid.
                         const bool* solid_phase = nullptr,
                         const float* solid_phase_fill = nullptr,
                         const bool* enabled = nullptr, const bool* visible = nullptr,
                         const int* granular_max_solver_substeps = nullptr);
// Surface reconstruction controls of a fluid domain (see FluidDomainInfo's
// surface_* block). Out-of-range values are REJECTED, not clamped: these decide
// cost as much as look (the multiplier is cubic), and a silently snapped 8 -> 4
// would let a script believe it had asked for a detail level it did not get.
// Rebuilds the surface on the next bridge update; the simulation is untouched.
Result setFluidSurfaceDetail(const std::string& domain_id_or_name,
                             const FluidSurfaceDetailPatch& patch);
// Splat geometry (the Splat Geometry & Preview panel). Rejected, not clamped,
// like setFluidSurfaceDetail: subdivision multiplies every splat's triangles
// by four per level. "scene_object" needs a live scene node, either in this
// patch or already on the domain; a missing node would silently fall back to
// the icosphere. Procedural granular spheres retain a PPC-derived physical
// volume floor; larger authored sizes win. Takes effect on the next bridge
// update, no simulation reset.
Result setFluidSplatGeometry(const std::string& domain_id_or_name,
                             const FluidSplatGeometryPatch& patch);
// VolumeFog shaping. Render-side only (the solver density is untouched), so
// it applies to a paused frame without re-simulating. Rejected, not clamped.
Result setFluidFog(const std::string& domain_id_or_name,
                   const FluidFogPatch& patch);
// Thermal-liquid chain of a fluid domain (cooling, ν(T), freezing). Editing it
// demotes the rheology preset to "custom", like any other rheology field.
Result setFluidThermal(const std::string& domain_id_or_name,
                       const FluidThermalPatch& patch);
// Bind a material to a SUBSTANCE within one fluid domain. An empty
// `material_name` clears the binding; the literal "dielectric" binds the
// built-in refractive liquid for that substance specifically, which is how one
// substance can be a full Principled BSDF while another stays plain water in
// the same body.
//
// ★ Keyed by substance NAME rather than by emitter: at a surface point where two
// streams have met there is no "which emitter", but there is a mixture of
// substances — so this is the only key the shading question can be answered
// with, and two emitters pouring the same substance are one body.
//
// ★★ Also carries the substance's PHYSICS, because a substance is one authored
// thing. Splitting "what it looks like" from "how it flows" across two calls is
// what let the panel imply that mixing was a shading choice. Both are optional:
// a null pointer leaves the current value, it does not reset it.
//   kinematic_viscosity — ABSOLUTE m^2/s. Negative means inherit the domain's.
//   miscibility         — 1 fully miscible (soft gradient), 0 immiscible
//                         (sharp front). The pair uses the MINIMUM of its two.
//   phase               — "liquid" (default) or "solid". A solid substance's
//                         parcels are rasterized into the grid's solid mask
//                         every step, so the liquid flows around them and
//                         clings to them.
//
// ★★★ `phase` IS NOT `representation`. Representation says how a parcel is
// DRAWN; phase says what it IS. They are kept apart so a scene's flow can
// never change because somebody switched a display mode — the same rule the
// substance viscosity gather is built on.
//
// ★ A solid here is an OBSTACLE with mass and velocity, not a rigid body: the
// parcels have no cohesion, so a pile spreads under load. Dragged cohesive
// clusters belong to Jolt rather than to a second rigid solver in the fluid
// step, and saying so is more useful to a caller than a number that quietly
// under-delivers.
Result setFluidSubstanceMaterial(const std::string& domain_id_or_name,
                                 const std::string& substance,
                                 const std::string& material_name,
                                 const std::string* representation = nullptr,
                                 const float* kinematic_viscosity = nullptr,
                                 const float* miscibility = nullptr,
                                 const std::string* phase = nullptr);

Result getGasDomainSettings(const std::string& domain_id_or_name, GasDomainSettings& out_settings);
Result updateGasDomainSettings(const std::string& domain_id_or_name, const GasDomainSettings& settings);
Result getCombustibleFluidSettings(const std::string& domain_id_or_name,
                                   CombustibleFluidSettings& out_settings);
Result updateCombustibleFluidSettings(const std::string& domain_id_or_name,
                                      const CombustibleFluidSettings& settings);
// One timeline key on a flow source. Only the channels whose has_* flag is set
// are written, so two calls can key different channels on the same frame — the
// same independent-channel model the panel's diamond buttons author.
struct SimulationFlowSourceKey {
    int frame = 0;
    bool has_enabled = false;           bool  enabled = true;
    bool has_position = false;          Vec3  position;
    bool has_velocity = false;          Vec3  velocity;
    bool has_radius = false;            float radius = 0.35f;
    bool has_density = false;           float density = 1.0f;
    bool has_temperature = false;       float temperature = 0.0f;
    bool has_fuel = false;              float fuel = 0.0f;
    bool has_falloff = false;           float falloff = 1.0f;
    bool has_velocity_coupling = false; float velocity_coupling = 8.0f;
    bool has_flow_rate = false;         float flow_rate = 1000.0f;
};
Result keySimulationFlowSource(const std::string& name, const SimulationFlowSourceKey& key);
Result clearSimulationFlowSourceKey(const std::string& name, int frame);

struct ParticleEmitterKey {
    int frame = 0;
    bool has_enabled = false;   bool  enabled = true;
    bool has_rate = false;      float rate_per_second = 32.0f;
    bool has_speed = false;     float speed = 2.0f;
    bool has_spread = false;    float spread = 0.35f;
    bool has_point = false;     Vec3  point;
    bool has_direction = false; Vec3  direction;
};
Result keyParticleEmitter(const std::string& name, const ParticleEmitterKey& key,
                          const ParticleSystemRef& system = {});
Result clearParticleEmitterKey(const std::string& name, int frame,
                               const ParticleSystemRef& system = {});

Result listSimulationFlowSources(std::vector<SimulationFlowSourceInfo>& out_sources);
Result getSimulationFlowSource(const std::string& name, SimulationFlowSourceInfo& out_source);
Result createSimulationFlowSource(const SimulationFlowSourceInfo& source,
                                  SimulationFlowSourceInfo& out_source);
Result updateSimulationFlowSource(const std::string& name,
                                  const SimulationFlowSourceInfo& source);
Result removeSimulationFlowSource(const std::string& name);
Result listSimulationColliders(std::vector<SimulationColliderInfo>& out_colliders);
Result getSimulationCollider(const std::string& name, SimulationColliderInfo& out_collider);
Result createSimulationCollider(const SimulationColliderInfo& collider,
                                SimulationColliderInfo& out_collider);
Result updateSimulationCollider(const std::string& name,
                                const SimulationColliderInfo& collider);
Result removeSimulationCollider(const std::string& name);
Result rebuildSimulationColliderSDF(const std::string& name);
Result resetFluidSimulation();
Result stepFluidSimulation(float dt = 0.0166667f);

// ---------------------------------------------------------------------------
// Terrain System (Faz 5.3c). The public handle is the terrain name; persistent
// manager ids remain diagnostic metadata and are never required by scripts.
// Creation/removal use the TerrainManager's normal mesh registration path and
// schedule the same renderer/acceleration-structure rebuilds as UI mutations.
// ---------------------------------------------------------------------------
struct TerrainInfo {
    int id = -1;
    std::string name;
    // FIELD grid: heights and every analysis product live here.
    int width = 0;
    int height = 0;
    float size = 0.0f;
    float height_scale = 0.0f;
    // MESH grid: the vertex/triangle resolution, which is a separate decision.
    // mesh_resolution == 0 means "follow the field" (the historical behaviour);
    // mesh_width/mesh_height report the grid that was actually built, so a
    // caller never has to re-derive the 0 case.
    int mesh_resolution = 0;
    int mesh_width = 0;
    int mesh_height = 0;
    // PAINT grid: the splat map and macro color map resolution.
    int paint_resolution = 0;
    int paint_width = 0;
    int paint_height = 0;
    bool has_surface_semantic = false;
    bool has_node_graph = false;
    bool dirty = false;
};

// ★ Vertex-grid resolution, independent of the field. 0 restores "same as the
// field". Values above the field resolution are clamped down to it: a mesh
// denser than the data it samples invents detail it cannot have.
Result setTerrainMeshResolution(const std::string& terrain_name, int mesh_resolution,
                                TerrainInfo& out_info);

// ★ Paint-grid resolution, independent of the field. 0 restores "same as the
// field". This dictates the size of splatMap and macroColorMap.
Result setTerrainPaintResolution(const std::string& terrain_name, int paint_resolution,
                                 TerrainInfo& out_info);

Result listTerrains(std::vector<TerrainInfo>& out_terrains);
Result getTerrain(const std::string& terrain_name, TerrainInfo& out_info);

// The named analysis fields a terrain is CURRENTLY publishing, in sorted order.
// This is a measurement of the live terrain, not a catalogue of what the node
// library could publish: a name is here only because some output node ran and
// wrote it this evaluation. Anything that consumes a field by name (scatter
// masks, the foliage layer picker) should offer these rather than a hardcoded
// list, or it will offer names the terrain does not have and hide the ones a
// Publish Field node just created.
Result listTerrainAnalysisFields(const std::string& terrain_name,
                                 std::vector<std::string>& out_fields);

struct TerrainFieldCoordinate {
    int x = 0;
    int y = 0;
};

struct TerrainFieldSample {
    int x = 0;
    int y = 0;
    float value = 0.0f;
};

// Numeric measurement of one LIVE scalar analysis field. Histogram generation
// is optional (0 bins = omit); requested coordinates are returned in order.
// Non-finite values are counted and excluded from finite statistics so a
// poisoned field cannot masquerade as an ordinary constant/empty mask.
struct TerrainFieldStats {
    std::string terrain;
    std::string field;
    int width = 0;
    int height = 0;
    int channels = 1;
    size_t value_count = 0;
    size_t finite_count = 0;
    size_t non_finite_count = 0;
    size_t nonzero_count = 0;
    double nonzero_fraction = 0.0;
    double minimum = 0.0;
    double maximum = 0.0;
    double mean = 0.0;
    bool constant = false;
    double histogram_min = 0.0;
    double histogram_max = 0.0;
    std::vector<size_t> histogram;
    std::vector<TerrainFieldSample> samples;
};

Result getTerrainFieldStats(const std::string& terrain_name,
                            const std::string& field_name,
                            int histogram_bins,
                            const std::vector<TerrainFieldCoordinate>& coordinates,
                            TerrainFieldStats& out_stats);

// ============================================================================
// TERRAIN LAYER SLOTS
// ============================================================================
// Eight slots. 0-3 are weighted by the splat map and normalized against each
// other: they partition the surface, so raising one lowers the rest. 4-7 are
// weighted by the semantic map (Flow, Wetness, Ice, Hardness) and composited
// OVER that blend by their own unnormalized weight.
//
// The two families cannot share one normalization. A semantic weight states
// how strongly a condition holds at a pixel, not what share of it that
// condition owns - Flow=0.8 means "strong current here", not "80% river" -
// and a river bed material covers the substrate rather than competing with it
// for area.
//
// An empty semantic slot keeps the built-in shading for that channel (wetness
// darkening, ice tint, hardness roughness), so binding a material is opt-in
// and a terrain authored before overlays existed renders unchanged.

struct TerrainLayerInfo {
    int slot = 0;                  ///< 0-7
    std::string channel;           ///< "Splat R".."Splat A", "Semantic Flow".."Semantic Hardness"
    bool semantic_overlay = false; ///< true for slots 4-7
    bool bound = false;            ///< false = no material; overlays fall back to built-in shading
    std::string material;          ///< Material name, empty when unbound
    float uv_scale = 1.0f;
    float overlay_strength = 1.0f; ///< Only meaningful for semantic overlay slots
    /// Overlays render UNDER what covers them, because a semantic value is a
    /// MEASUREMENT and its coverage is a VISIBILITY decision. Per channel:
    ///   Flow, Wetness - buried by snow. Flow reads 0.9 under two metres of
    ///     snow, and painting it there put a river across a snow-filled valley.
    ///   Ice           - a cover in its own right, never buried. Flag refused.
    ///   Hardness      - gated by ROCK EXPOSURE, not merely by snow. It is a
    ///     substrate property: 0.8 under two metres of valley soil is still
    ///     0.8, so an unmasked material painted granite across meadows. The
    ///     gate turns the slot into a bedrock VARIANT - hard outcrops against
    ///     soft ones - while the unmasked field keeps driving erosion
    ///     resistance and soil capacity.
    /// Set this to paint the slot regardless of what covers it.
    bool overlay_ignore_cover = false;

    // ---- Measured drive signal (semantic overlay slots only) ----
    // Binding a material to a channel the graph never fills does nothing, and
    // nothing says so: the slot reports bound=true and the render is simply
    // unchanged. Auto Splat's semantic output fills R (Flow) and hard-zeroes
    // G/B/A, so an Ice material behind it is inert. These numbers make that
    // visible instead of leaving it to be discovered by elimination.
    bool channel_measured = false; ///< false when no semantic map exists yet
    float channel_min = 0.0f;      ///< Lowest weight over the paint grid
    float channel_max = 0.0f;      ///< Peak weight over the paint grid
    float channel_mean = 0.0f;     ///< Mean weight over the paint grid
    /// Fraction of the surface where this channel exceeds 1/255. A bound slot
    /// with coverage 0 is a material that cannot appear.
    float channel_coverage = 0.0f;
    /// min == max: the channel is a flat fill and carries no spatial
    /// information, so it cannot select anything. This is the WORSE of the
    /// two dead cases: an unwired Surface Composer Hardness input falls back
    /// to a constant 0.45, which reports coverage 1.0 and looks healthy while
    /// washing the bound material evenly over the entire terrain.
    bool channel_constant = false;
};

Result listTerrainLayers(const std::string& terrain_name,
                         std::vector<TerrainLayerInfo>& out_layers);

/**
 * @brief Bind or edit one terrain layer slot.
 *
 * @param material Material name to bind. Pass "" to CLEAR the slot; clearing a
 *        semantic overlay restores the built-in shading for that channel.
 *        Pass nullptr to leave the current binding alone.
 * @param uv_scale Tiling scale, or nullptr to leave unchanged.
 * @param overlay_strength Overlay dial for slots 4-7, or nullptr to leave
 *        unchanged. Rejected for slots 0-3, which are normalized against each
 *        other and have no independent strength.
 * @param overlay_ignore_cover Exempt slots 4-7 from burial, or nullptr to
 *        leave unchanged. Rejected for slots 0-3 and for slot 6 (Ice), which
 *        is a cover in its own right and is never buried. See
 *        TerrainLayerInfo::overlay_ignore_cover for what buries each channel.
 */
Result setTerrainLayer(const std::string& terrain_name, int slot,
                       const std::string* material,
                       const float* uv_scale,
                       const float* overlay_strength,
                       const bool* overlay_ignore_cover);
// `resolution` is the FIELD grid; `mesh_resolution` is the vertex grid (0 =
// follow the field). Both are creation parameters because decimating after the
// fact still pays one full-resolution acceleration-structure build.
Result createTerrain(const std::string& requested_name, int resolution, float size,
                     float height_scale, int mesh_resolution, TerrainInfo& out_info);
Result importTerrainHeightmap(const std::string& filepath, const std::string& requested_name,
                              float size, float height_scale, int max_resolution,
                              TerrainInfo& out_info);
Result removeTerrain(const std::string& terrain_name);
Result exportTerrainHeightmap(const std::string& terrain_name, const std::string& filepath);

struct TerrainEvaluationInfo {
    std::string terrain_name;
    std::string state;       // "idle"|"running"|"completed"|"cancelled"|"failed"
    float progress = 0.0f;
    unsigned int current_node_id = 0;
    std::string error;
};

Result evaluateTerrain(const std::string& terrain_name, TerrainEvaluationInfo& out_info);
Result getTerrainEvaluationStatus(const std::string& terrain_name, TerrainEvaluationInfo& out_info);
Result cancelTerrainEvaluation(const std::string& terrain_name);

struct TerrainErosionSettings {
    std::string type = "hydraulic";  // hydraulic|thermal|fluvial|wind
    std::string backend = "auto";    // auto|gpu|cpu
    int iterations = 0;              // 0 keeps the solver's type default
    unsigned int seed = 1337;
    float strength = 0.2f;           // wind
    float direction = 45.0f;         // wind degrees
    float talus_angle = 0.5f;        // thermal
    float amount = 0.3f;             // thermal erosion amount
    bool undo = true;

    // ---- Landscape Evolution Model cycle (hydraulic only) ----------------
    // Every one of these also exists on the Hydraulic Erosion panel. They are
    // here because a solver whose behaviour can only be changed by hand cannot
    // be swept, asserted on, or bisected -- which in this repo has repeatedly
    // meant it was never actually tested. A negative value keeps the solver
    // default, so a caller only states what it means to change.
    int fluvial_cycle = -1;              // <0 default, 0 off, 1 on
    // draft|balanced|high; empty keeps whatever the budgets already are.
    // Applied BEFORE the individual budget fields below, so a call may pick a
    // preset and then override one dial of it.
    std::string fluvial_quality;
    int fluvial_iterations = -1;
    float fluvial_time_step = -1.0f;
    float rain_rate = -1.0f;
    float orographic_rain = -1.0f;
    float rain_wind_degrees = -1000.0f;  // sentinel: bearings may be negative
    float incision_k = -1.0f;
    float stream_power_m = -1.0f;
    float stream_power_n = -1.0f;
    float transport_k = -1.0f;
    float sediment_cover = -1.0f;
    float settling_velocity = -1.0f;
    int sediment_route_steps = -1;
    // Avulsion: route steps between rebuilds of the flow directions from the
    // live bed. 0 disables it, which restores the pre-2026-08-26 behaviour of
    // routing sediment along a channel the deposit has already buried.
    int avulsion_interval = -1;
    // Alluvial spreading: fresh deposit relaxing toward a stable fan slope.
    float alluvium_slope_degrees = -1.0f;
    float alluvium_rate = -1.0f;
    int alluvium_steps = -1;
    float alluvium_consolidation = -1.0f;
    int drainage_refresh_interval = -1;
    int drainage_fill_passes = -1;
    int drainage_accumulate_passes = -1;
    int drainage_coarsest_size = -1;
    /// ★★★★ Slope in m/m assumed for a depression-filled FLAT, and the single
    /// dial behind "rivers on low-gradient ground look straight and angular".
    ///
    /// A flat has no gradient, so flow direction there is decided by the
    /// conditioning algorithm. The old scheme lifted each flood ring by a few
    /// ulp, which is a geodesic distance field whose level sets are squares -
    /// hence descent along 0 and 45 degrees, channels that never merge. It was
    /// also numerically zero drop, and incision is clamped to a fraction of the
    /// drop to the receiver, so a flat could not cut a channel AT ALL and the
    /// first drainage solve's pattern was frozen for the whole run.
    ///
    /// Now the flat gradient is built from two geodesic distance fields
    /// (Garbrecht & Martz 1997: distance to the outlet AND distance from higher
    /// ground) and given this physical magnitude, so incision engages, a bed
    /// forms, and the bed's own relief takes over.
    ///
    /// 2e-4 is a real floodplain. Larger = more decisive, more incised flat
    /// drainage. 0 disables the ramp and restores the frozen behaviour, which
    /// makes this a usable A/B control.
    float flat_gradient = -1.0f;
    /// GPU only. The geodesic fronts advance ONE CELL PER PASS, so this is
    /// literally "the widest flat, in cells, that resolves". Read
    /// unresolved_flat_cells back: anything above zero means this is too low
    /// and those cells are terminal sinks truncating the catchments above them.
    int flat_resolve_passes = -1;
    int mass_wasting = -1;               // <0 default, 0 off, 1 on
    float repose_angle_degrees = -1.0f;
    float mass_wasting_rate = -1.0f;
    int mass_wasting_steps = -1;
    float hillslope_diffusion = -1.0f;
    float incision_safety = -1.0f;
    float deposition_safety = -1.0f;
    float max_step_meters = -1.0f;
    float lake_epsilon_meters = -1.0f;
    float headwater_area_km2 = -1.0f;
};

// Mass ledger and shape diagnostics of the last erosion run. Exposed so a
// script can assert on physics instead of on a screenshot: the ledger closing
// proves sediment transport does not leak, lake coverage on slopes exposes an
// under-converged depression fill, and drainage density plus the largest
// catchment describe whether a river hierarchy formed at all.
struct TerrainErosionStats {
    double eroded = 0.0;
    double deposited = 0.0;
    double exported = 0.0;
    double carried = 0.0;
    double mass_error = 0.0;
    double mass_error_fraction = 0.0;
    int lake_cells = 0;
    float lake_area_fraction = 0.0f;
    float max_drainage_area_km2 = 0.0f;
    /// Largest catchment as a fraction of the whole map. READ THIS ONE: the
    /// km2 figure alone is not interpretable without the terrain's size, and a
    /// shredded drainage graph still renders as a convincing river network.
    /// Single digits mean no trunk river exists.
    float max_drainage_area_fraction = 0.0f;
    /// lake_cells / lake_area_fraction count ANY standing water, including the
    /// depression-fill ladder's few-ulp lift, so they can report a quarter of
    /// the map and mean nothing. These carry a 10 cm threshold.
    int   deep_lake_cells = 0;
    float deep_lake_area_fraction = 0.0f;
    float deepest_lake_meters = 0.0f;
    // Deposit shape - read together, never one alone. A ridge is few cells and
    // thick (deepest / mean above ~10); a fan is many cells and thin (ratio
    // 2-4). A high area fraction WITH a low ratio across the whole map means
    // the spreading pass is smoothing bedrock, not building fans.
    int deposited_cells = 0;
    float deposited_area_fraction = 0.0f;
    float deepest_deposit_meters = 0.0f;
    float mean_deposit_meters = 0.0f;
    float drainage_density = 0.0f;
    /// ★★★ Flat cells the outlet front never reached, so they carry no routing
    /// gradient and swallow every catchment above them. They render as
    /// perfectly ordinary ground, which is why this is a number and not a
    /// look-at-it check. -1 means the readback failed, i.e. NOT MEASURED -
    /// deliberately distinguishable from a measured zero. GPU path only.
    int unresolved_flat_cells = 0;
    float unresolved_flat_fraction = 0.0f;
    int cycle_iterations = 0;
    bool gpu_path = false;
};

/**
 * @brief Which field the graph's Flow node classified, and whether that is
 *        the same landscape the render shows.
 *
 * Two quantities were both called flow: DISCHARGE, a physical field the
 * erosion sim measures against the terrain it is carving, and CHANNEL, a 0-1
 * selection of which cells read as a watercourse. Consumers used to be wired
 * to whichever happened to be available, per pin.
 *
 * The state worth catching is erosion_unwired: the graph HAS an erosion sim
 * and the Flow node is not reading it, so channels are classified from bare
 * geometry - no lakes, no infiltration, no erosion history - while the render
 * shows the eroded surface. The output still looks like a river network,
 * which is why nothing else reports it.
 *
 * river_network_source separately verifies that River Network receives area
 * and direction from one producer. "mixed" is never a stylistic choice: it
 * means catchment magnitude and downstream receivers describe different
 * drainage graphs.
 *
 * It reported "hydraulic" until the compact terrain port contract moved
 * Drainage Area and Flow Direction to Watershed Analysis. Hydraulic Erosion
 * cannot own that pair any more, so a network fed from its remaining Flow pin
 * -- sediment transport, not discharge -- reports "mixed".
 */
struct TerrainFlowAuthority {
    bool has_flow_node = false;
    /// False before the graph has been evaluated once; the rest is then stale.
    bool evaluated = false;
    bool discharge_measured = false;
    bool erosion_unwired = false;
    /// "none" | "not_evaluated" | "measured" | "derived" | "derived_erosion_unwired"
    std::string source = "none";
    bool has_river_network = false;
    bool river_area_physical = false;
    int river_direction_channels = 0;
    bool river_lake_mask_connected = false;
    bool river_lake_spill_connected = false;
    /// "none" | "unwired" | "watershed" | "mixed"
    std::string river_network_source = "none";
};

Result getTerrainFlowAuthority(const std::string& terrain_name,
                               TerrainFlowAuthority& out_authority);

/**
 * @brief The slope-area relation: does this landscape look fluvially graded?
 *
 * A river network cut by stream-power erosion satisfies S = k * A^-theta, so
 * on log-log axes channel cells fall on a straight line with a negative
 * slope. Noise, diffusion and hand-sculpted relief do not - they scatter.
 * This is the cheapest check that separates "an erosion pass ran" from "the
 * erosion pass produced real fluvial form", and nothing else in the app
 * distinguishes those two: both render as plausible terrain.
 *
 * concavity_index is theta. Real landscapes sit near 0.4-0.6; values far
 * outside that, or a low r_squared, say the network is not graded whatever it
 * looks like. Judge r_squared FIRST: a confident-looking theta fitted to
 * scatter is exactly the kind of number that ends a debugging session early.
 */
struct TerrainSlopeAreaFit {
    bool measured = false;         ///< False when no flow field has been computed yet
    float concavity_index = 0.0f;  ///< theta, from the log-log regression
    float intercept = 0.0f;        ///< log(k)
    float r_squared = 0.0f;        ///< Fit quality over the binned medians
    int bin_count = 0;             ///< Bins that held enough cells to count
    int channel_cells = 0;         ///< Cells above the channel threshold
    /// Largest value in the flow field this fit read. Reported because the
    /// field is filled by terrain.calculate_flow, NOT by evaluating the node
    /// graph: without that call the buffer is the right SIZE and all zero, so
    /// the fit used to pass its size guard and answer "too_few_channels" --
    /// an empty input dressed as a statement about the landscape.
    float flow_peak = 0.0f;
    /// "no_flow_field" | "flow_field_empty" | "too_few_channels" | "ok"
    std::string status = "no_flow_field";
};

Result getTerrainSlopeAreaFit(const std::string& terrain_name,
                              TerrainSlopeAreaFit& out_fit);

/**
 * @brief Shape statistics of a terrain's realised heightfield.
 *
 * Every number here is measured on the baked heightmap, never read back from a
 * generator's own bookkeeping. That distinction is the point: a node can only
 * report the exponent it was ASKED for, and the gap between the two is exactly
 * where "the panel looks right and the terrain does not" lives.
 */
struct TerrainLandformStats {
    bool measured = false;
    int width = 0, height = 0;
    float size_meters = 0.0f;       ///< World extent of one side
    float cell_meters = 0.0f;
    float relief_meters = 0.0f;     ///< p99.5 - p0.5 of elevation

    /// Slope distribution. Gentle ground is not a cosmetic property: it is
    /// where sediment settles, where foliage and roads go, and the first thing
    /// missing when a generator spends all of its relief on high-frequency
    /// dissection instead of on landforms.
    float flat_fraction = 0.0f;     ///< Cells under 3 degrees
    float gentle_fraction = 0.0f;   ///< Cells under 8 degrees
    float median_slope_deg = 0.0f;
    float p95_slope_deg = 0.0f;
    /// Area steeper than 40 degrees. Soil and scree cannot hold that angle, so
    /// this is the share of the map that has to read as bare rock. Zero means
    /// there is no rock in the terrain no matter what the shader does.
    float cliff_fraction = 0.0f;

    /// Cell-scale roughness in the steepest fifth of the map divided by the
    /// same in the gentlest fifth. Rock is rough BECAUSE it is steep - bare,
    /// jointed, shedding blocks - while soil creeps smooth, so a landscape
    /// with rock in it sits well above 1.
    ///
    /// Read it WITH cliff_fraction, never alone: a terrain with no steep
    /// ground at all still scores high here, because its "steepest fifth" is
    /// merely its least flat fifth. That pairing is the whole reading.
    float roughness_slope_ratio = 0.0f;
    float steep_roughness_meters = 0.0f;   ///< Absolute, so "rough" has a size
    float gentle_roughness_meters = 0.0f;

    /// Mean local relief against window width, one entry per octave from 8
    /// cells up to half the tile. THE LADDER IS PUBLISHED, not just the scalar
    /// derived from it: a single "landform scale" number is a threshold
    /// pretending to be a measurement, and the shape of this curve is what
    /// actually says whether the terrain has broad country in it.
    std::vector<float> relief_window_meters;
    std::vector<float> relief_window_relief;

    /// How much relief the LAST doubling of the window adds: R(half tile) /
    /// R(quarter tile). This is the sharpest thing the ladder says and it needs
    /// no threshold to read. Near 1.0 the field is already uncorrelated at a
    /// quarter of the tile - there are no landforms at the tile's own scale,
    /// and the map reads as one texture repeated however the relief is scaled.
    /// Measured on the shipped generator: 1.05 with Feature Size at 600 m on a
    /// 4096 m terrain, against 1.37 at 2048 m.
    float broad_growth = 0.0f;

    /// Correlation length: the first window past which doubling buys under 15%
    /// more relief - the width of the broadest landform present. Coarse by
    /// construction (the ladder is octave-spaced, so this is quantised to
    /// powers of two) and it is NOT expected to equal the authored Feature
    /// Size; read broad_growth and the ladder for the sharper answer.
    ///
    /// NOT defined as "where relief reaches most of the tile's total": mean
    /// window relief never approaches the tile's tail-to-tail relief, so that
    /// criterion reports the full tile for every terrain and measures nothing.
    float landform_scale_meters = 0.0f;
    bool landform_scale_saturated = false;  ///< True when the growth knee was found inside the ladder

    /// Slope of log(local relief) against log(window size), fitted over the
    /// WELL-SAMPLED band only: windows below landform_scale_meters and no wider
    /// than an eighth of the tile. Both exclusions matter. Above the landform
    /// scale the curve flattens by construction; near the tile the statistic is
    /// averaged over a handful of windows and rolls off because the tile ends,
    /// not because the field does. Including either drags the exponent toward
    /// 0.5 whatever the field is doing - a mistake that reads as "the roughness
    /// dial is dead" when the dial is fine and the range is not.
    float realised_hurst = 0.0f;
    int hurst_sample_count = 0;

    /// MACRO-MICRO COHERENCE, in one number.
    ///
    /// A landscape built from layers that agree with each other has a single
    /// power law from the grid to the landform: every doubling of the window
    /// multiplies relief by the same factor. A layer pasted on at one scale -
    /// a detail pass that does not match the landform it sits on, or a band
    /// guard that quietly drops octaves - shows up as a KINK, and only as a
    /// kink. Slope, relief and hypsometry all stay perfectly healthy while it
    /// is there, which is why it needs its own reading.
    ///
    /// spectrum_kink is the largest departure of any octave from the fitted
    /// exponent, in the same units as realised_hurst, measured over the
    /// well-sampled band. Under about 0.05 the scales are one landscape.
    /// spectrum_kink_meters names the window where the worst departure sits,
    /// so the offending layer can be found by its scale.
    float spectrum_kink = 0.0f;
    float spectrum_kink_meters = 0.0f;
    /// Signed: negative means that octave is STARVED of detail relative to the
    /// law (a missing band), positive means it carries too much (a pasted-on
    /// layer). The sign is what tells you which way to look.
    float spectrum_kink_signed = 0.0f;

    /// Local relief across an 8x8 grid of tiles, in metres, and the p90/p10
    /// ratio. A homogeneous fractal gives every tile the same relief (ratio
    /// near 1). A landscape has massifs and basins, so the ratio is several.
    float local_relief_p10 = 0.0f;
    float local_relief_p90 = 0.0f;
    float local_relief_ratio = 0.0f;

    /// Hypsometry: area fraction in the lowest and middle fifths of the
    /// elevation range, and the hypsometric integral (mean - min)/(max - min).
    /// Deposition makes real landscapes bottom-heavy; an unshaped fractal is
    /// gaussian, so its area piles into the MIDDLE band instead.
    float lowland_fraction = 0.0f;
    float midland_fraction = 0.0f;
    float hypsometric_integral = 0.0f;

    /// "no_heightfield" | "flat" | "ok"
    std::string status = "no_heightfield";
};

Result getTerrainLandformStats(const std::string& terrain_name,
                               TerrainLandformStats& out_stats);

Result erodeTerrain(const std::string& terrain_name, const TerrainErosionSettings& settings);
Result getTerrainErosionStats(TerrainErosionStats& out_stats);
/**
 * @brief Build a terrain node setup from a named preset.
 *
 * @param out_wiring_faults Links the setup asked for and did not get, one
 *        readable line each. A refused connection leaves the graph looking
 *        complete while the consumer quietly falls back to a synthesized
 *        value, so this list is the only way to see a half-wired setup from
 *        outside the app. An empty list means every wire landed.
 */
Result applyTerrainPreset(const std::string& terrain_name, const std::string& preset,
                          std::vector<std::string>& out_wiring_faults,
                          bool replace_graph = false, bool add_satmap = false);
struct TerrainSatMapPresetInfo {
    std::string id;
    std::string label;
    std::string category;
    std::string description;
    int version = 1;
    int layer_count = 0;
};
Result listTerrainSatMapPresets(std::vector<TerrainSatMapPresetInfo>& out_presets);
Result applyTerrainSatMapPreset(const std::string& terrain_name, const std::string& preset_id,
                                std::vector<std::string>& out_warnings);
/**
 * @brief Statistics of the drainage accumulation field, reported so a script
 *        can tell a connected network from one that dies in its own pits.
 *
 * inland_terminations is the diagnostic that matters. A cell is a termination
 * when it carries channel-grade discharge and no neighbour carries more, i.e.
 * the channel ends there. A healthy network terminates only where it leaves
 * the map, so every inland termination is a reach whose water went nowhere -
 * exactly what an unfilled depression or a mis-ordered accumulation pass
 * produces, and exactly what looks like a river cut off at a lake shore.
 */
struct TerrainFlowStats {
    int width = 0;
    int height = 0;
    float max_accumulation = 0.0f;
    float mean_accumulation = 0.0f;
    /// Cells above the channel threshold (1% of peak accumulation).
    int channel_cells = 0;
    /// Terminations on the map border - these are legitimate outlets.
    int border_terminations = 0;
    /// Terminations away from the border - these are lost reaches.
    int inland_terminations = 0;
    /// inland_terminations / channel_cells, 0 when there are no channels.
    float inland_termination_ratio = 0.0f;
};

Result calculateTerrainFlow(const std::string& terrain_name, TerrainFlowStats& out_stats);
Result sampleTerrainHeight(const std::string& terrain_name, float world_x, float world_z,
                           float& out_height);

// ---------------------------------------------------------------------------
// Terrain brush strokes (sculpt + splat paint).
//
// ★★★ These exist because the brushes were PANEL ONLY. The whole terrain sculpt
// and splat stack could be driven by nothing but a mouse drag, so nothing could
// regression-test it — which is how a 0..1 clamp inside TerrainManager::sculpt
// survived: on a metre-authored (graph) terrain every dab crushed the touched
// cells to 1.0, i.e. the brush flattened the landform instead of raising it,
// and no script could see it.
//
// A stroke is a LIST of world-space dabs, not one point: a real brush stroke is
// a drag, and single-dab-only would test a case the artist never produces.
// ---------------------------------------------------------------------------
struct TerrainBrushDab {
    float world_x = 0.0f;
    float world_z = 0.0f;
};

struct TerrainSculptSettings {
    /// raise|lower|flatten|smooth|stamp - the five modes the Sculpt dock shows.
    std::string mode = "raise";
    float radius = 5.0f;    ///< metres
    float strength = 0.5f;  ///< metres of height change per second at full falloff
    float curve = 2.0f;     ///< falloff exponent, 0.25..4 (dock range)
    /// Seconds this dab represents. The panel feeds one frame (1/60); a script
    /// gets the same per-dab displacement by keeping the default.
    float dt = 1.0f / 60.0f;
    /// Flatten only. With use_fixed_height false the terrain's own height under
    /// the first dab is the target, which is what the panel does on click.
    bool use_fixed_height = false;
    float flatten_target = 0.0f;
    /// Stamp only: greyscale image used as the imprint (empty = no stamp, and
    /// the dab then does nothing, exactly like the panel with no stamp loaded).
    std::string stamp_texture_path;
    float stamp_rotation = 0.0f; ///< degrees
    bool undo = true;
};

struct TerrainBrushResult {
    int dab_count = 0;
    /// World height (metres) at the FIRST dab, before and after the stroke.
    /// This is the measurement that separates "the brush ran" from "the brush
    /// moved the ground the way it was asked to" - a raise stroke that reports
    /// after <= before is the clamp bug class, not a slow brush.
    float height_before = 0.0f;
    float height_after = 0.0f;
    /// Raw field bounds (metres / scale_y) over the whole terrain.
    float field_min_before = 0.0f;
    float field_max_before = 0.0f;
    float field_min_after = 0.0f;
    float field_max_after = 0.0f;
};

struct TerrainSplatPaintSettings {
    int channel = 0;        ///< splat channel / layer index 0..3
    float radius = 5.0f;    ///< metres
    float strength = 1.0f;
    float dt = 1.0f / 60.0f;
    bool undo = true;
};

struct TerrainSplatPaintResult {
    int dab_count = 0;
    int channel = 0;
    /// Mean weight of the painted channel over the splat map, 0..1, before and
    /// after. A paint stroke that leaves coverage unchanged did not paint.
    float coverage_before = 0.0f;
    float coverage_after = 0.0f;
};

Result sculptTerrain(const std::string& terrain_name,
                     const std::vector<TerrainBrushDab>& dabs,
                     const TerrainSculptSettings& settings,
                     TerrainBrushResult& out_result);
Result paintTerrainSplat(const std::string& terrain_name,
                         const std::vector<TerrainBrushDab>& dabs,
                         const TerrainSplatPaintSettings& settings,
                         TerrainSplatPaintResult& out_result);

struct TerrainRiverCarveSettings {
    std::string mode = "natural"; // simple|natural
    float depth_multiplier = 1.0f;
    float smoothness = 0.5f;
    bool post_erosion = false;
    int post_erosion_iterations = 12;
    float noise_strength = 0.3f;
    bool deep_pools = true;
    bool riffles = true;
    bool asymmetric_banks = true;
    bool point_bars = true;
    bool undo = true;
};

struct TerrainRiverInfo {
    int id = -1;
    std::string name;
    int control_point_count = 0;
    bool follow_terrain = true;
};

Result listTerrainRivers(std::vector<TerrainRiverInfo>& out_rivers);
Result carveTerrainRiver(const std::string& terrain_name, const std::string& river_name,
                         const TerrainRiverCarveSettings& settings);

// ---------------------------------------------------------------------------
// Hair & Groom System (Faz 5.4a). Interactive mouse strokes remain an artist
// workflow; this facade exposes deterministic groom creation and styling.
// ---------------------------------------------------------------------------
struct HairSettings {
    uint32_t guide_count = 1000;
    uint32_t children_per_guide = 4;
    uint32_t points_per_strand = 8;
    float length = 0.1f;
    float length_variation = 0.2f;
    float root_radius = 0.001f;
    float tip_radius = 0.0001f;
    float clumpiness = 0.5f;
    float child_radius = 0.01f;
    float curl_frequency = 0.0f;
    float curl_radius = 0.01f;
    float wave_frequency = 0.0f;
    float wave_amplitude = 0.0f;
    float frizz = 0.0f;
    float roughness = 0.0f;
    float gravity = 0.0f;
    float force_influence = 1.0f;
    bool use_dynamics = false;
    float physics_damping = 0.95f;
    float physics_stiffness = 0.1f;
    float physics_mass = 1.0f;
    bool use_tangent_shading = true;
    bool use_bspline = true;
    uint32_t subdivisions = 2;
};

struct HairGroomInfo {
    std::string name;
    std::string bound_mesh;
    size_t guide_count = 0;
    size_t child_count = 0;
    size_t point_count = 0;
    std::string material;
    bool visible = true;
    bool dirty = false;
    HairSettings settings;
};

Result listHairGrooms(std::vector<HairGroomInfo>& out_grooms);
Result getHairGroom(const std::string& groom_name, HairGroomInfo& out_info);
Result createHairGroom(const std::string& mesh_name, const std::string& requested_name,
                       const HairSettings& settings, HairGroomInfo& out_info);
Result removeHairGroom(const std::string& groom_name);
Result renameHairGroom(const std::string& groom_name, const std::string& new_name,
                       HairGroomInfo& out_info);
Result updateHairGroom(const std::string& groom_name, const HairSettings& settings,
                       const bool* visible = nullptr);
Result restyleHairGroom(const std::string& groom_name);
Result listHairPresets(std::vector<std::string>& out_presets);
Result applyHairPreset(const std::string& groom_name, const std::string& preset);
Result trimHairGroom(const std::string& groom_name, float length_factor);
Result growHairGroom(const std::string& groom_name, float length_factor);
Result combHairGroom(const std::string& groom_name, Vec3 world_direction,
                     float strength = 0.5f, float root_stiffness = 0.75f);
Result smoothHairGroom(const std::string& groom_name, float strength = 0.5f,
                       int iterations = 2);
Result resetHairSimulation(const std::string& groom_name);
Result bakeHairGroom(const std::string& groom_name);

// ---------------------------------------------------------------------------
// Mesh Paint Automation (Faz 5.4b). Mouse strokes remain interactive; this
// surface exposes deterministic layer-stack and full-channel operations.
// ---------------------------------------------------------------------------
struct PaintLayerInfo {
    int index = -1;
    uint32_t id = 0;
    std::string name;
    bool visible = true;
    bool locked = false;
    float opacity = 1.0f;
    std::string blend_mode;
    std::vector<std::string> channels;
};

struct PaintTargetInfo {
    std::string object_name;
    uint16_t material_id = 0;
    int resolution = 0;
    std::vector<std::string> channels;
    std::vector<PaintLayerInfo> layers;
};

Result getPaintTarget(const std::string& object_name, int material_id,
                      PaintTargetInfo& out_info);
Result ensurePaintTarget(const std::string& object_name, int material_id, int resolution,
                         PaintTargetInfo& out_info);
Result addPaintLayer(const std::string& object_name, int material_id,
                     const std::string& name, int insert_at, PaintLayerInfo& out_info);
Result removePaintLayer(const std::string& object_name, int material_id, int layer_index);
Result updatePaintLayer(const std::string& object_name, int material_id, int layer_index,
                        const std::string* name = nullptr, const bool* visible = nullptr,
                        const bool* locked = nullptr, const float* opacity = nullptr,
                        const std::string* blend_mode = nullptr);
Result fillPaintLayer(const std::string& object_name, int material_id, int layer_index,
                      const std::string& channel, Vec3 color);
Result clearPaintLayerChannel(const std::string& object_name, int material_id,
                              int layer_index, const std::string& channel);
Result duplicatePaintLayer(const std::string& object_name, int material_id, int layer_index,
                           PaintLayerInfo& out_info);
Result movePaintLayer(const std::string& object_name, int material_id,
                      int from_index, int to_index);
Result mergePaintLayerDown(const std::string& object_name, int material_id, int layer_index);
Result flattenPaintLayers(const std::string& object_name, int material_id);
Result bakePaintHeightToNormal(const std::string& object_name, int material_id,
                              float strength = 4.0f, bool clear_height = false);
Result importPaintChannel(const std::string& object_name, int material_id, int layer_index,
                          const std::string& channel, const std::string& filepath);
Result exportPaintChannel(const std::string& object_name, int material_id, int layer_index,
                          const std::string& channel, const std::string& filepath);
Result listPaintMaskPresets(std::vector<std::string>& out_presets);
Result applyPaintMaskPreset(const std::string& object_name, int material_id, int layer_index,
                            const std::string& preset, float strength = 1.0f,
                            unsigned int seed = 1337);

// ---------------------------------------------------------------------------
// Deterministic Sculpt Automation (Faz 5.4c). Points and directions are world
// space; viewport picking and mouse-event replay are intentionally excluded.
// ---------------------------------------------------------------------------
struct SculptInfo {
    std::string object_name;
    size_t vertex_count = 0;
    bool has_mask = false;
    float mask_min = 0.0f;
    float mask_max = 0.0f;
};

struct SculptStrokeSettings {
    std::string tool = "inflate"; // draw|inflate|flatten|smooth|stamp|noise
    std::vector<Vec3> points;
    float radius = 0.25f;
    float strength = 0.05f;
    float falloff = 0.75f;
    Vec3 direction = Vec3(0.0f, 1.0f, 0.0f); // flatten/stamp direction
    unsigned int seed = 1337;
    bool use_mask = true;
    bool undo = true;
};

Result getSculptInfo(const std::string& object_name, SculptInfo& out_info);
Result applySculptStroke(const std::string& object_name,
                         const SculptStrokeSettings& settings);
Result paintSculptMask(const std::string& object_name, const std::vector<Vec3>& points,
                       float radius, float value, float strength = 1.0f,
                       bool undo = true);
Result applySculptMaskOperation(const std::string& object_name,
                                const std::string& operation,
                                unsigned int seed = 1337, bool undo = true);

// ---------------------------------------------------------------------------
// Polygon mesh editing (extrude / inset / bevel / loop cut / dissolve / weld).
//
// ★★★ These operators were IMPLEMENTED long before this header reached them.
// mesh.tools.list advertised every one of them with "scriptable": true and
// "ipc_exposed": true, but nothing could CALL them -- the only way in was a
// button in the edit-mode overlay. The catalogue was reporting intent, not
// reach, which is the failure this repo keeps paying for: an instrument that
// reports fullness.
//
// ★★ Selection is part of the capability, not a detail below it. Each
// operator consumes the editable cache's selection, so an operator without a
// selection API is a lever with nothing attached -- it would return "nothing
// selected" forever and look like a broken operator rather than a missing
// one.
//
// ★ Ids are indices into the editable cache: faces index polygon_faces,
// edges index polygon_edges, vertices index vertices. They are only stable
// until the topology changes, so an operator INVALIDATES them -- read the
// state back after each commit rather than reusing a list across operations.
// ---------------------------------------------------------------------------
enum class MeshElementDomain { Vertex, Edge, Face };
enum class MeshSelectMode { Set, Add, Remove };

struct MeshEditState {
    std::string object;
    bool cache_valid = false;
    bool half_edge_valid = false;   // false => operators fall back to triangle soup
    size_t vertex_count = 0;
    size_t edge_count = 0;          // polygon edges
    size_t face_count = 0;          // polygon faces (quads/ngons, not triangles)
    size_t triangle_count = 0;
    size_t selected_vertices = 0;
    size_t selected_edges = 0;
    size_t selected_faces = 0;
    // ★ Why the half-edge build failed. half_edge_valid alone is a defaulted
    // measurement -- "non-manifold mesh" and "build never ran" read the same.
    std::string half_edge_message;
    bool half_edge_manifold = true;
    size_t non_manifold_edges = 0;
    size_t skipped_polygons = 0;
};

// Builds the editable cache for `object` and makes it the active edit target.
// Every operator below calls this implicitly, so it is only needed to inspect
// or select before editing.
Result meshEditBegin(const std::string& object);
// `object` empty reports the currently active edit object.
Result meshEditGetState(const std::string& object, MeshEditState& out);
Result meshEditSelect(const std::string& object, MeshElementDomain domain,
                      MeshSelectMode mode, const std::vector<int>& ids);
Result meshEditSelectAll(const std::string& object, MeshElementDomain domain);
Result meshEditClearSelection(const std::string& object);
Result meshEditGetSelection(const std::string& object, MeshElementDomain domain,
                            std::vector<int>& out);

// ★ Geometric selection. An automated caller does not know face ids -- it
// knows "the top face" or "everything in this box". Without these the id
// list is unreachable in practice and the operators stay theoretical.
Result meshEditSelectByNormal(const std::string& object, const Vec3& direction,
                              float max_angle_degrees, MeshSelectMode mode,
                              size_t* out_count = nullptr);
Result meshEditSelectByBox(const std::string& object, const Vec3& box_min,
                           const Vec3& box_max, MeshElementDomain domain,
                           MeshSelectMode mode, bool world_space,
                           size_t* out_count = nullptr);

Result meshExtrudeFaces(const std::string& object, float distance);
Result meshInsetFaces(const std::string& object, float amount);
Result meshBevelEdges(const std::string& object, float width, int segments,
                      bool round_profile);
Result meshLoopCut(const std::string& object, float t);
Result meshDissolveEdges(const std::string& object);
Result meshDissolveVertices(const std::string& object);
Result meshMergeVertices(const std::string& object);
Result meshWeldVertices(const std::string& object, float distance);

// ---------------------------------------------------------------------------
// Scripting. Execution stays on the main thread; Python exceptions are caught
// by the runtime layer and returned through the facade's normal Result model.
// ---------------------------------------------------------------------------
Result runScriptFile(const std::string& filepath);

} // namespace rtapi
