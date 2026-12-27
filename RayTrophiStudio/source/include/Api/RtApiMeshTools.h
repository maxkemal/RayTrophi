#pragma once
/*
* RtApiMeshTools.h - rtapi facade, hair/groom, mesh paint, sculpt automation and polygon mesh editing.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "Vec3.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rtapi {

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
    bool use_mesh_map = false;
    float lift = 0.25f;
};

struct HairStrandSample {
    std::vector<Vec3> points;
    bool has_coat_color = false;
    Vec3 coat_color{0.0f, 0.0f, 0.0f};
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
    std::vector<HairStrandSample> strands;
};

Result listHairGrooms(std::vector<HairGroomInfo>& out_grooms);
Result getHairGroom(const std::string& groom_name, HairGroomInfo& out_info, bool include_strands = false);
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

} // namespace rtapi
