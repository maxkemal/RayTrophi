#pragma once
/*
* RtApiScene.h - rtapi facade, scene queries, visibility, splines, raycast, roads, transforms, object lifecycle, export, selection, lights, mesh data and keyframes.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "Vec3.h"
#include "Matrix4x4.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rtapi {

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
    // Realtime influence bound (LightInfluence.h). influence_range is the
    // stored value (0 = auto); *_auto / *_effective are derived (0 = unbounded).
    float influence_range = 0.0f;
    float influence_range_auto = 0.0f;
    float influence_range_effective = 0.0f;
    bool influence_box_enabled = false;
    Vec3 influence_box_min;
    Vec3 influence_box_max;
};

// One uploaded raster scene light and its visible-relevance state.
// gpu_index = position among scene lights with visible == true, in scene order
// (the order the viewport backend's setLights uploads), capped at 32.
struct LightRelevanceEntry {
    int gpu_index = 0;
    int scene_index = -1;
    std::string name;
    std::string type;
    bool relevant = true;   // hysteresis-filtered (what the shadow pass uses)
    bool seen_last = false; // bit in the newest completed readback
};
struct LightRelevanceInfo {
    bool known = false;
    uint32_t last_mask = 0;
    uint32_t relevant_mask = 0;
    uint32_t light_count = 0;
    uint64_t readbacks = 0;
    uint32_t hold_readbacks = 0;
    std::vector<LightRelevanceEntry> lights;
};
LightRelevanceInfo lightRelevance();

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
// Influence bound edit. Each optional is applied only when has_*; range >= 0
// (0 = auto). Nothing changes when validation fails (a box that ends enabled
// needs max > min on every axis).
struct LightInfluenceEdit {
    bool has_range = false;
    float range = 0.0f;
    bool has_box_enabled = false;
    bool box_enabled = false;
    bool has_box_min = false;
    Vec3 box_min;
    bool has_box_max = false;
    Vec3 box_max;
};
Result setLightInfluence(int index, const LightInfluenceEdit& edit);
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

} // namespace rtapi
