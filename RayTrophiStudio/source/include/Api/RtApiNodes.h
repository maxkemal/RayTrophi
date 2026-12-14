#pragma once
/*
* RtApiNodes.h - rtapi facade, material/geometry node graphs, node parameters and mesh modifiers.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"

#include <string>
#include <vector>

namespace rtapi {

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

} // namespace rtapi
