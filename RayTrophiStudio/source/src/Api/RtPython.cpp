#ifndef RT_PLAYER
#ifndef RT_PLAYER
#include "Import/StudioUsdExport.h"
#endif
#include "Import/StudioUsd.h"
#endif
#include "Fluid/MixedGpuStageDiagnostics.h"
#include "TerrainLodApi.h"
#include "Api/RtApiVdbVolume.h"
#include "RtPythonLiquidEmission.h"
#include "RtPythonDomainWalls.h"
#include "RtPythonMatterSeedSources.h"
#include "RtUvBindings.h"
#include "RtLensWeatherBindings.h"
#include "RtObjectSubstanceBindings.h"
#include "RtPostBindings.h"
#include "RtVolumeMaterialBindings.h"
#include "RtAudioBindings.h"
#include "RtWeatherEffectsBindings.h"
#include "RtPhaseGrid.h"
#include "RtMatterLanes.h"
#include "RtSimulationTransport.h"
#include "RtSimRuntime.h"
#include "RtSimOutcome.h"
#include "RtSimProbe.h"
#include "RtMatterModels.h"
#include "RtDomainVisualBindings.h"
#include "RtFluidLabelBindings.h"
#include "RtViewportCutoutBindings.h"
#include "RtRasterDiagnosticsBindings.h"
#include "RtScreenGiBindings.h"
#include "RtRealtimeDenoiserBindings.h"
#include "RtRestirGiBindings.h"
#include "Api/RtApiIndirectSource.h"
#include "Api/RtApiHairLighting.h"
#include "Api/RtApiHairMaterial.h"
#include "RtUpscaleBindings.h"
#include "RtReflectionBindings.h"
#include "RtRigBindings.h"
#include "RtPythonMech.h"
void registerGroundTracksPython(pybind11::module_& module);
void registerControlPython(pybind11::module_& module);
#include "RtClipBindingBindings.h"
/*
* =========================================================================
* Project:       RayTrophi Studio
* File:          Api/RtPython.cpp
* Date:          July 2026
* License:       MIT
* =========================================================================
*/
#include "Api/RtPython.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#include <cstdlib>
#endif

#include <pybind11/embed.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "Api/RtApiAnimation.h"
#include "Api/RtApiWorld.h"
#include "Api/RtApiSimGraph.h"
#include "Api/RtApiProject.h"
#include "Api/RtApiNodes.h"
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
#include "RtPythonMeshShapes.h"
#include "Api/RtApiViewport.h"
#include "Api/RtApiTerrain.h"
#include "Api/RtApiCore.h"
#include "Api/RtApiMotion.h"
#include "Api/RtApiDenoiser.h"
#include "Viewport/BodyCapsuleShadows.h"
#include "Viewport/ShadowDirtyReasons.h"
#include "Api/RtApiRayVisibility.h"
#include "Core/SceneObjectRename.h"
#include "Core/SceneOutlinerState.h"
#include "Fluid/FluidFoam.h"
#include "Api/RtUi.h"   // Faz 4b: addon panels + regions (implementation in RtUi.cpp)
#include "RtUiBindings.h"
#include "RtPyCommon.h" // shared binding helpers + rtpy::registerSceneBindings
#include "RtPythonFracture.h"
#include "RtPythonPhysicsRuntime.h"
#include "RtPythonGrainGenerator.h"
#include "RtPythonSourceSplatGeometry.h"
#include "RtRayGpuTimingBindings.h"
#include "RtPythonParticle.h"
#include "RtPythonPaintWet.h"
#include "RtPythonBodyPose.h"
#include "RtPythonPhysicalAnimation.h"
#include "RtPythonBoneAttachment.h"
#include "RtPythonStreaming.h"
#include "RtPythonVegetation.h"
#include "RtPythonModelGen.h"
#include "RtPythonWear.h"
#include "RtPythonWorldEntities.h"
#include "RtPythonWorldTime.h"
#include "RtPythonWorldNight.h"
#include "RtPythonVolumetricLight.h"
#include "RtPythonHairCards.h"
#include "RtPythonFauna.h"
#ifndef RT_PLAYER
#include "RtPythonAssetLibrary.h"
#endif
#include "RtPythonInventory.h"
#include "RtPythonEcosystem.h"
#include "RtPythonPropertyKeys.h"
#include "RtPythonWater.h"
#include "RtPythonExternalBody.h"
#include "RtPythonGame.h"
#include "RtPythonKinematicCollider.h"
#include "RtPythonPressure.h"
#include "RtPythonDebris.h"
#include "RtPythonMassTransfer.h"
#include "RtPythonTemplates.h"
#include "RtPythonRayFusion.h"
#include "RtPythonAgent.h"
#include "RtPythonMeshEdit.h"

namespace rtapi { Result newProject(); }  // RtApi.cpp; kept out of RtApi.h (rebuild cost)

namespace py = pybind11;

namespace {

std::unique_ptr<py::scoped_interpreter> g_interpreter;
std::mutex g_output_mutex;
std::string g_output;

void appendConsoleOutput(const std::string& text) {
    if (text.empty()) return;
    std::lock_guard<std::mutex> lock(g_output_mutex);
    g_output += text;
    constexpr std::size_t kMaxConsoleBytes = 4u * 1024u * 1024u;
    if (g_output.size() > kMaxConsoleBytes) {
        const std::size_t trim = g_output.size() - kMaxConsoleBytes;
        const std::size_t line = g_output.find('\n', trim);
        g_output.erase(0, line == std::string::npos ? trim : line + 1);
    }
}

void appendConsoleLine(const std::string& text) {
    appendConsoleOutput(text);
    if (text.empty() || text.back() != '\n') appendConsoleOutput("\n");
}

// requireResult / vec3ToPython / vec3FromPython now live in RtPyCommon.h so
// RtPyScene.cpp can share them; they stay at global scope, so the unqualified
// call sites below are unchanged.

py::list matrixToPython(const Matrix4x4& matrix) {
    py::list rows;
    for (int row = 0; row < 4; ++row) {
        py::list values;
        for (int col = 0; col < 4; ++col) values.append(matrix.m[row][col]);
        rows.append(std::move(values));
    }
    return rows;
}

Matrix4x4 matrixFromPython(const py::handle& value) {
    py::sequence rows = py::reinterpret_borrow<py::sequence>(value);
    if (py::len(rows) != 4) throw py::value_error("transform must contain four rows");

    Matrix4x4 matrix = Matrix4x4::identity();
    for (int row = 0; row < 4; ++row) {
        py::sequence columns = py::reinterpret_borrow<py::sequence>(rows[row]);
        if (py::len(columns) != 4) throw py::value_error("each transform row must contain four values");
        for (int col = 0; col < 4; ++col) matrix.m[row][col] = py::cast<float>(columns[col]);
    }
    return matrix;
}

struct TransformProxy {
    py::list get(const std::string& name) const {
        Matrix4x4 matrix;
        requireResult(rtapi::getObjectTransform(name, matrix));
        return matrixToPython(matrix);
    }

    void set(const std::string& name, const py::handle& value) const {
        requireResult(rtapi::setObjectTransform(name, matrixFromPython(value)));
    }
};

// Wraps engine-owned memory in a zero-copy NumPy view. The capsule's no-op
// deleter exists only so pybind11 treats `view.data` as borrowed rather than
// copying it; the array is valid only for the current script call — see
// rtapi::MeshBufferView's lifetime note in RtApi.h.
py::array_t<float> meshBufferToArray(const rtapi::MeshBufferView& view) {
    const auto rows = static_cast<py::ssize_t>(view.vertex_count);
    const auto cols = static_cast<py::ssize_t>(view.components);
    if (!view.data || rows == 0) return py::array_t<float>(std::vector<py::ssize_t>{rows, cols});
    py::capsule owner(view.data, [](void*) {});
    return py::array_t<float>({ rows, cols },
                               { static_cast<py::ssize_t>(cols * sizeof(float)), static_cast<py::ssize_t>(sizeof(float)) },
                               view.data, owner);
}

using MeshWriteArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

void requireMeshShape(const MeshWriteArray& array, int expected_components, const char* what) {
    if (array.ndim() != 2 || array.shape(1) != expected_components) {
        throw py::value_error(std::string(what) + " array must have shape (N, " +
                               std::to_string(expected_components) + ")");
    }
}

struct ConsoleStream {
    std::size_t write(const std::string& text) {
        appendConsoleOutput(text);
        return text.size();
    }
    void flush() {}
    bool isatty() const { return false; }
};

// ── Node parameter marshaling (Faz 5.1b) ────────────────────────────────────
// NodeParamValue <-> native Python: scalars round-trip as float/int/bool/str,
// vectors as tuples. See rtapi::NodeParamValue in RtApi.h.
py::object nodeParamToPython(const rtapi::NodeParamValue& v) {
    using K = rtapi::NodeParamValue::Kind;
    switch (v.kind) {
        case K::Float:   return py::float_(v.floats[0]);
        case K::Int:     return py::int_(v.int_value);
        case K::Bool:    return py::bool_(v.bool_value);
        case K::Vector2: return py::make_tuple(v.floats[0], v.floats[1]);
        case K::Vector3: return py::make_tuple(v.floats[0], v.floats[1], v.floats[2]);
        case K::Vector4: return py::make_tuple(v.floats[0], v.floats[1], v.floats[2], v.floats[3]);
        case K::String:  return py::str(v.string_value);
        case K::Rows: {
            py::list rows;
            for (const auto& row : v.rows) rows.append(py::cast(row));
            return std::move(rows);
        }
        case K::None:    default: return py::none();
    }
}

rtapi::NodeParamValue nodeParamFromPython(const py::handle& value) {
    using K = rtapi::NodeParamValue::Kind;
    rtapi::NodeParamValue out;
    // bool must be checked before int — Python bool is a subclass of int.
    if (py::isinstance<py::bool_>(value)) {
        out.kind = K::Bool; out.bool_value = py::cast<bool>(value);
    } else if (py::isinstance<py::int_>(value)) {
        out.kind = K::Int; out.int_value = py::cast<int>(value); out.floats[0] = static_cast<float>(out.int_value);
    } else if (py::isinstance<py::float_>(value)) {
        out.kind = K::Float; out.floats[0] = py::cast<float>(value);
    } else if (py::isinstance<py::str>(value)) {
        out.kind = K::String; out.string_value = py::cast<std::string>(value);
    } else if ((py::isinstance<py::tuple>(value) || py::isinstance<py::list>(value)) &&
               py::len(value) > 0 &&
               (py::isinstance<py::tuple>(value[py::int_(0)]) ||
                py::isinstance<py::list>(value[py::int_(0)]))) {
        // [[pos, r, g, b], ...]: a list property (nodes.set_property only).
        out.kind = K::Rows;
        out.rows = py::cast<std::vector<std::vector<float>>>(value);
    } else if (py::isinstance<py::tuple>(value) || py::isinstance<py::list>(value)) {
        auto seq = py::cast<std::vector<float>>(value);
        if (seq.size() < 2 || seq.size() > 4)
            throw py::value_error("vector parameter must have 2, 3 or 4 components");
        out.kind = (seq.size() == 2) ? K::Vector2 : (seq.size() == 3) ? K::Vector3 : K::Vector4;
        for (size_t i = 0; i < seq.size(); ++i) out.floats[i] = seq[i];
    } else {
        throw py::type_error("unsupported node parameter value (expected float/int/bool/str/tuple)");
    }
    return out;
}

} // namespace

// Dosya kapsaminda: pybind lambda'lari yakalamasiz, yani kapsayan fonksiyonun
// yerel bir lambda'sina basvuramazlar (E1735).
// Near-camera grain mesh settings + the split the render bridge published.
static py::dict grainMeshNearDict(const rtapi::FluidDomainInfo& info) {
    py::dict split;
    split["enabled"] = info.grain_mesh_near_enabled;
    split["source_materials"] = info.grain_mesh_near_source_materials;
    split["shape"] = info.grain_mesh_near_shape;
    split["sources"] = info.grain_mesh_near_sources;
    split["distance"] = info.grain_mesh_near_distance;
    split["budget"] = info.grain_mesh_near_budget;
    split["status"] = info.grain_mesh_near_status;
    split["exemplars"] = info.grain_mesh_near_exemplars;
    split["exemplars_without_volume"] = info.grain_mesh_near_exemplars_without_volume;
    split["exemplar_triangles"] = info.grain_mesh_near_exemplar_triangles;
    split["mean_volume_scale"] = info.grain_mesh_near_mean_volume_scale;
    split["mesh_sources"] = info.grain_mesh_near_mesh_sources;
    split["near_instances"] = info.grain_mesh_near_instances;
    split["near_over_budget"] = info.grain_mesh_near_over_budget;
    split["sphere_instances"] = info.grain_mesh_near_sphere_instances;
    split["mesh_slots"] = info.grain_mesh_near_mesh_slots;
    return split;
}

static py::dict autosaveStatusToDict(const rtapi::AutosaveStatus& st) {
    py::dict d;
    d["enabled"] = st.enabled;
    d["interval_sec"] = st.interval_sec;
    d["path"] = st.path;
    d["file_exists"] = st.file_exists;
    d["file_bytes"] = st.file_bytes;
    d["seconds_since_last_write"] = st.seconds_since_last_write;
    d["seconds_until_next"] = st.seconds_until_next;
    d["last_write_ms"] = st.last_write_ms;
    d["last_reason"] = st.last_reason;
    d["last_ok"] = st.last_ok;
    d["last_error"] = st.last_error;
    d["write_count"] = st.write_count;
    d["skipped_unmodified"] = st.skipped_unmodified;
    d["scene_is_modified"] = st.scene_is_modified;
    d["writing"] = st.writing;
    return d;
}

PYBIND11_EMBEDDED_MODULE(rt, module) {
    module.doc() = "RayTrophi Studio embedded scripting API";
    registerVolumeMaterialPython(module);

    rtpy::registerTemplateBindings(module);
    rtpy::registerAudioBindings(module);
    rtpy::registerBodyPoseBindings(module);
    rtpy::registerExternalBodyBindings(module);
    rtpy::registerGameBindings(module);
    rtpy::registerRayFusionBindings(module);
    rtpy::registerAgentBindings(module);

    module.def("version", [] {
        const rtapi::Version v = rtapi::version();
        return std::to_string(v.major) + "." + std::to_string(v.minor) + "." + std::to_string(v.patch);
    });

    py::class_<ConsoleStream>(module, "_ConsoleStream")
        .def(py::init<>())
        .def("write", &ConsoleStream::write)
        .def("flush", &ConsoleStream::flush)
        .def("isatty", &ConsoleStream::isatty);

    py::class_<TransformProxy>(module, "_TransformProxy")
        .def(py::init<>())
        .def("__getitem__", &TransformProxy::get)
        .def("__setitem__", &TransformProxy::set);

    py::module_ scene = module.def_submodule("scene", "Scene queries and undoable mutations");
    rtpy::registerSceneAuthoringBindings(scene);
    scene.def("objects", [] {
        py::list result;
        for (const std::string& name : rtapi::listObjects()) {
            rtapi::ObjectInfo info;
            requireResult(rtapi::getObjectInfo(name, info));
            py::dict item;
            item["name"] = info.name;
            item["triangles"] = info.triangle_count;
            item["vertices"] = info.vertex_count;
            item["meshes"] = info.mesh_count;
            item["has_bounds"] = info.has_bounds;
            item["visible"] = info.visible;
            if (!info.prefab_source_id.empty()) {
                item["prefab_source_id"] = info.prefab_source_id;
            }
            if (info.has_bounds) {
                item["world_min"] = py::make_tuple(info.world_min.x, info.world_min.y, info.world_min.z);
                item["world_max"] = py::make_tuple(info.world_max.x, info.world_max.y, info.world_max.z);
            }
            result.append(std::move(item));
        }
        return result;
    });
    scene.def("raycast", [](py::handle origin, py::handle direction,
                            const std::string& filter) -> py::dict {
        rtapi::RaycastHit hit;
        requireResult(rtapi::raycastScene(vec3FromPython(origin), vec3FromPython(direction),
                                          filter, hit));
        py::dict out;
        out["hit"] = hit.hit;
        out["kind"] = hit.kind;
        out["object"] = hit.object;
        out["position"] = py::make_tuple(hit.position.x, hit.position.y, hit.position.z);
        out["normal"] = py::make_tuple(hit.normal.x, hit.normal.y, hit.normal.z);
        out["distance"] = hit.distance;
        return out;
    }, py::arg("origin"), py::arg("direction"), py::arg("filter") = "mesh_and_terrain");
    scene.def("pick_gpu", [](float u, float v) -> py::dict {
        rtapi::GpuPickResult g;
        requireResult(rtapi::pickObjectGpu(u, v, g));
        py::dict out;
        out["ok"] = g.ok;
        out["hit"] = g.hit;
        out["object"] = g.object;
        out["instance_index"] = g.instance_index;
        out["mesh_key"] = g.mesh_key;
        out["reason"] = g.reason;
        out["gpu_ms"] = g.gpu_ms;
        return out;
    }, py::arg("u"), py::arg("v"));
    scene.def("pick_ray", [](float u, float v) -> py::dict {
        rtapi::PickDiagnostics d;
        requireResult(rtapi::pickRayDiagnostics(u, v, d));
        py::dict out;
        out["viewport_ray_dir"] = py::make_tuple(d.viewport_ray_dir[0], d.viewport_ray_dir[1], d.viewport_ray_dir[2]);
        out["render_ray_dir"] = py::make_tuple(d.render_ray_dir[0], d.render_ray_dir[1], d.render_ray_dir[2]);
        out["ray_divergence_deg"] = d.ray_divergence_deg;
        out["depth_of_field"] = d.depth_of_field;
        out["bvh_present"] = d.bvh_present;
        out["bvh_hit"] = d.bvh_hit;
        out["bvh_object"] = d.bvh_object;
        out["bvh_t"] = d.bvh_t;
        out["linear_hit"] = d.linear_hit;
        out["linear_object"] = d.linear_object;
        out["linear_t"] = d.linear_t;
        out["paths_agree"] = d.paths_agree;
        out["world_objects"] = d.world_objects;
        out["shading_mode"] = d.shading_mode;
        out["interactive_fallback_ray"] = d.interactive_fallback_ray;
        out["gate_rig_edit_mode"] = d.gate_rig_edit_mode;
        out["gate_hud_captured"] = d.gate_hud_captured;
        out["gate_dragging"] = d.gate_dragging;
        out["gate_blocks_selection"] = d.gate_blocks_selection;
        out["linear_has_facade"] = d.linear_has_facade;
        out["linear_has_flat"] = d.linear_has_flat;
        out["linear_facade_object"] = d.linear_facade_object;
        out["linear_flat_object"] = d.linear_flat_object;
        out["linear_handles_agree"] = d.linear_handles_agree;
        out["linear_hit_index"] = d.linear_hit_index;
        out["linear_identity_index"] = d.linear_identity_index;
        out["linear_hit_entry_kind"] = d.linear_hit_entry_kind;
        out["linear_hit_point"] = py::make_tuple(d.linear_hit_point[0], d.linear_hit_point[1], d.linear_hit_point[2]);
        return out;
    }, py::arg("u"), py::arg("v"));
    scene.def("exists", &rtapi::objectExists, py::arg("name"));
    // Outliner eye; same core call as the panel and scene.set_visible over IPC.
    scene.def("set_visible", [](const std::string& name, bool visible) {
        requireResult(rtapi::setObjectVisible(name, visible));
    }, py::arg("name"), py::arg("visible"));
    scene.def("get_visible", [](const std::string& name) -> py::dict {
        rtapi::ObjectVisibility v;
        requireResult(rtapi::getObjectVisibility(name, v));
        py::dict d;
        d["name"] = v.name;
        d["visible"] = v.visible;
        d["pending_delete"] = v.pending_delete;
        d["entries"] = v.entries;
        d["visible_entries"] = v.visible_entries;
        d["viewport_raster_instances"] = v.viewport_raster_instances;
        d["viewport_raster_visible"] = v.viewport_raster_visible;
        d["viewport_rt_instances"] = v.viewport_rt_instances;
        d["viewport_rt_visible"] = v.viewport_rt_visible;
        d["render_rt_instances"] = v.render_rt_instances;
        d["render_rt_visible"] = v.render_rt_visible;
        d["render_is_viewport"] = v.render_is_viewport;
        return d;
    }, py::arg("name"));
    // Camera / shadow flags; same core call as scene.set_ray_visibility over IPC.
    scene.def("set_ray_visibility", [](const std::string& name, bool camera, bool shadow) {
        requireResult(rtapi::setObjectRayVisibility(name, camera, shadow));
    }, py::arg("name"), py::arg("camera") = true, py::arg("shadow") = true);
    scene.def("get_ray_visibility", [](const std::string& name) -> py::dict {
        rtapi::ObjectRayVisibility v;
        requireResult(rtapi::getObjectRayVisibility(name, v));
        py::dict d;
        d["name"] = name;
        d["camera"] = v.camera;
        d["shadow"] = v.shadow;
        d["mask"] = v.mask;
        d["visible"] = v.visible;
        return d;
    }, py::arg("name"));
    scene.def("delete", [](const std::string& name) { requireResult(rtapi::deleteObject(name)); });
    scene.def("duplicate", [](const std::string& name) {
        std::string newName;
        requireResult(rtapi::duplicateObject(name, newName));
        return newName;
    });
    scene.def("rename", [](const std::string& name, const std::string& new_name) {
        std::string appliedName;
        requireResult(rtapi::renameObject(name, new_name, appliedName));
        return appliedName;
    }, py::arg("name"), py::arg("new_name"));
    scene.def("batch_rename", [](const std::vector<std::string>& names,
                                 const std::string& find,
                                 const std::string& replace,
                                 const std::string& prefix,
                                 const std::string& suffix,
                                 bool decode_unicode,
                                 bool numbering,
                                 int number_start) {
        Core::BatchRenameOptions opts;
        opts.find_text = find;
        opts.replace_text = replace;
        opts.prefix = prefix;
        opts.suffix = suffix;
        opts.decode_unicode_escapes = decode_unicode;
        opts.add_numbering = numbering;
        opts.number_start = number_start;
        std::vector<Core::BatchRenamePair> pairs;
        requireResult(rtapi::batchRenameObjects(names, opts, pairs));
        py::list out;
        for (const auto& p : pairs) {
            py::dict d;
            d["old_name"] = p.old_name;
            d["new_name"] = p.new_name;
            out.append(d);
        }
        return out;
    }, py::arg("names"), py::arg("find") = "", py::arg("replace") = "",
       py::arg("prefix") = "", py::arg("suffix") = "",
       py::arg("decode_unicode") = false, py::arg("numbering") = false,
       py::arg("number_start") = 1);
    scene.def("set_locked", [](const std::string& name, bool locked) {
        requireResult(rtapi::setObjectLocked(name, locked));
    }, py::arg("name"), py::arg("locked") = true);
    scene.def("is_locked", [](const std::string& name) {
        bool locked = false;
        requireResult(rtapi::isObjectLocked(name, locked));
        return locked;
    }, py::arg("name"));
    scene.def("solo", [](const std::string& name) {
        if (name.empty()) {
            requireResult(rtapi::clearSolo());
        } else {
            requireResult(rtapi::setSoloObject(name));
        }
    }, py::arg("name") = "");
    scene.def("clear_solo", []() {
        requireResult(rtapi::clearSolo());
    });
#ifndef RT_PLAYER
    scene.def("usd_status", []() {
        return py::module_::import("json").attr("loads")(StudioUsd::status());
    });
#endif
    scene.def("import_model", [](const std::string& path) { requireResult(rtapi::importModel(path)); });
    scene.def("import_vdb", [](const std::string& path, int orientation) {
        rtapi::VdbImportInfo info;
        requireResult(rtapi::importVdbVolume(path, orientation, info));
        py::dict out;
        out["name"] = info.name;
        out["auto_scaled"] = info.auto_scaled;
        out["gpu_uploaded"] = info.gpu_uploaded;
        out["fire_shader"] = info.fire_shader;
        out["scene_vdb_count"] = info.scene_vdb_count;
        return out;
    }, py::arg("path"), py::arg("orientation") = 0);
#ifndef RT_PLAYER
    scene.def("export_usd", [](const std::string& path, bool overwrite) {
        auto* ctx = rtapi::boundContext();
        if (!ctx) {
            throw std::runtime_error("No Studio scene bound");
        }
        std::string out;
        requireResult(StudioUsd::exportScene(*ctx, path, overwrite, out));
        return py::module_::import("json").attr("loads")(out);
    }, py::arg("path"), py::arg("overwrite") = false);
#endif
    scene.def("export_gltf", [](const std::string& path, bool geometry, bool materials,
                                bool cameras, bool lights, bool animations, bool skinning,
                                bool selected_only, bool bake_terrain_materials,
                                int terrain_bake_resolution, bool gpu_instancing) -> py::dict {
        rtapi::SceneExportOptions opt;
        opt.geometry = geometry;
        opt.materials = materials;
        opt.cameras = cameras;
        opt.lights = lights;
        opt.animations = animations;
        opt.skinning = skinning;
        opt.selected_only = selected_only;
        opt.bake_terrain_materials = bake_terrain_materials;
        opt.terrain_bake_resolution = terrain_bake_resolution;
        opt.gpu_instancing = gpu_instancing;

        rtapi::SceneExportStats st;
        requireResult(rtapi::exportSceneGltf(path, opt, st));

        py::dict out;
        out["path"] = path;
        out["meshes"] = st.meshes;
        out["primitives"] = st.primitives;
        out["triangles"] = st.triangles;
        out["vertices"] = st.vertices;
        out["nodes"] = st.nodes;
        out["instances"] = st.instances;
        out["instanced_groups"] = st.instanced_groups;
        out["materials"] = st.materials;
        out["images"] = st.images;
        out["file_bytes"] = st.file_bytes;
        out["peak_writer_mb"] = st.peak_writer_mb;
        out["seconds_total"] = st.seconds_total;
        out["seconds_collect"] = st.seconds_collect;
        out["seconds_materials"] = st.seconds_materials;
        out["seconds_plan"] = st.seconds_plan;
        out["seconds_write"] = st.seconds_write;
        return out;
    }, py::arg("path"), py::arg("geometry") = true, py::arg("materials") = true,
       py::arg("cameras") = false, py::arg("lights") = false,
       py::arg("animations") = true, py::arg("skinning") = true,
       py::arg("selected_only") = false, py::arg("bake_terrain_materials") = true,
       py::arg("terrain_bake_resolution") = 1024, py::arg("gpu_instancing") = true);
    // The PRE-export estimate the Export Settings panel shows. Compare it with
    // export_gltf's MEASURED reply: a gap means the panel and the writer have
    // drifted apart, which is how scatter went missing from the panel once.
    scene.def("export_estimate", [](bool geometry, bool materials,
                                    bool cameras, bool lights, bool animations, bool skinning,
                                    bool selected_only, bool bake_terrain_materials,
                                    int terrain_bake_resolution, bool gpu_instancing) -> py::dict {
        rtapi::SceneExportOptions opt;
        opt.geometry = geometry;
        opt.materials = materials;
        opt.cameras = cameras;
        opt.lights = lights;
        opt.animations = animations;
        opt.skinning = skinning;
        opt.selected_only = selected_only;
        opt.bake_terrain_materials = bake_terrain_materials;
        opt.terrain_bake_resolution = terrain_bake_resolution;
        opt.gpu_instancing = gpu_instancing;

        rtapi::SceneExportEstimate est;
        requireResult(rtapi::sceneExportEstimate(opt, est));

        py::dict out;
        out["objects"] = est.objects;
        out["triangles"] = est.triangles;
        out["legacy_triangles"] = est.legacy_triangles;
        out["instances"] = est.instances;
        out["unique_instance_sources"] = est.unique_instance_sources;
        out["instance_triangles"] = est.instance_triangles;
        out["materialised_instance_triangles"] = est.materialised_instance_triangles;
        out["estimated_peak_mb"] = est.estimated_peak_mb;
        return out;
    }, py::arg("geometry") = true, py::arg("materials") = true,
       py::arg("cameras") = false, py::arg("lights") = false,
       py::arg("animations") = true, py::arg("skinning") = true,
       py::arg("selected_only") = false, py::arg("bake_terrain_materials") = true,
       py::arg("terrain_bake_resolution") = 1024, py::arg("gpu_instancing") = true);
    rtpy::registerGrainGeneratorBindings(scene);
    scene.def("add_primitive", [](const std::string& type, const std::string& name, float size) {
        std::string newName;
        requireResult(rtapi::addPrimitive(type, name, size, newName));
        return newName;
    }, py::arg("type"), py::arg("name") = std::string(), py::arg("size") = 1.0f);
    // ★★★ The pose a SOLVER produced, not the one an author typed. The rigid
    // solver bakes its motion into the MESH VERTICES and never touches the
    // transform handle, so get_transform keeps reporting the spawn pose for a
    // body that has been falling for a thousand steps - successfully, with
    // plausible numbers. Any physics check (free fall, buoyancy draft,
    // restitution) has to read this one, AND check its 'simulated' flag.
    scene.def("get_world_transform", [](const std::string& name) -> py::dict {
        Matrix4x4 m;
        bool simulated = false;
        requireResult(rtapi::getObjectWorldTransform(name, m, &simulated));
        Vec3 t(0.0f), r(0.0f), s(1.0f);
        m.decompose(t, r, s);
        py::dict d;
        d["matrix"] = matrixToPython(m);
        d["translation"] = vec3ToPython(t);
        d["rotation"] = vec3ToPython(r);
        d["scale"] = vec3ToPython(s);
        d["simulated"] = simulated;
        return d;
    }, py::arg("name"),
       "The simulated world pose: the rigid solver's motion composed onto the "
       "authored transform. Use this to measure physics; get_transform answers "
       "what was authored and does not move when a solver runs. The returned "
       "dict carries 'simulated': False means no solver has contributed, so "
       "these are merely the authored numbers - a check must not read that as "
       "'the body did not move'.");

    scene.def("get_transform", [](const std::string& name) -> py::dict {
        Matrix4x4 m;
        requireResult(rtapi::getObjectTransform(name, m));
        Vec3 t(0.0f), r(0.0f), s(1.0f);
        m.decompose(t, r, s);
        py::dict d;
        d["matrix"] = matrixToPython(m);
        d["translation"] = vec3ToPython(t);
        // Reported alongside the matrix so a script can ask which way an object
        // actually points instead of assuming the axis it was authored on. A
        // test that hardcodes "the beam runs along X" is measuring its own
        // assumption the moment anyone rescales the scene.
        d["rotation"] = vec3ToPython(r);
        d["scale"] = vec3ToPython(s);
        return d;
    }, py::arg("name"));

    scene.def("set_transform", [](const std::string& name, const py::handle& translation, const py::handle& rotation, const py::handle& scale, const py::handle& matrix) {
        if (!matrix.is_none()) {
            requireResult(rtapi::setObjectTransform(name, matrixFromPython(matrix)));
            return;
        }
        Matrix4x4 m = Matrix4x4::identity();
        requireResult(rtapi::getObjectTransform(name, m));
        // ★ `rotation` and `scale` used to be ACCEPTED AND DROPPED: only the
        // translation column was written, so `set_transform(o, scale=(3,.3,.3))`
        // returned success and left a unit cube. Silent no-op parameters are
        // worse than missing ones — every scene built by a script that passed
        // them was quietly the wrong shape, and the tests written against those
        // scenes measured geometry that was never there.
        if (rotation.is_none() && scale.is_none()) {
            // Translation only: patch the column in place rather than round-trip
            // through Euler, so a matrix carrying shear (or any basis this
            // decomposition cannot name) survives a move untouched.
            if (!translation.is_none()) {
                Vec3 t = vec3FromPython(translation);
                m.m[0][3] = t.x; m.m[1][3] = t.y; m.m[2][3] = t.z;
            }
            requireResult(rtapi::setObjectTransform(name, m));
            return;
        }
        Vec3 t(0.0f), r(0.0f), s(1.0f);
        m.decompose(t, r, s);
        if (!translation.is_none()) t = vec3FromPython(translation);
        if (!rotation.is_none())    r = vec3FromPython(rotation);
        if (!scale.is_none())       s = vec3FromPython(scale);
        requireResult(rtapi::setObjectTransform(
            name, Matrix4x4::composeTRS(t, r, s)));
    }, py::arg("name"), py::arg("translation") = py::none(), py::arg("rotation") = py::none(), py::arg("scale") = py::none(), py::arg("matrix") = py::none());

    scene.attr("transform") = TransformProxy{};

    py::module_ mesh = module.def_submodule("mesh",
        "Flat SoA mesh vertex data (local/bind space, zero-copy reads)");
    mesh.def("positions", [](const std::string& name) {
        rtapi::MeshBufferView view;
        requireResult(rtapi::getMeshPositions(name, view));
        return meshBufferToArray(view);
    }, py::arg("name"));
    mesh.def("normals", [](const std::string& name) {
        rtapi::MeshBufferView view;
        requireResult(rtapi::getMeshNormals(name, view));
        return meshBufferToArray(view);
    }, py::arg("name"));
    mesh.def("uvs", [](const std::string& name) {
        rtapi::MeshBufferView view;
        requireResult(rtapi::getMeshUVs(name, view));
        return meshBufferToArray(view);
    }, py::arg("name"));
    mesh.def("set_positions", [](const std::string& name, const MeshWriteArray& positions) {
        requireMeshShape(positions, 3, "positions");
        requireResult(rtapi::setMeshPositions(name, positions.data(), static_cast<size_t>(positions.shape(0))));
    }, py::arg("name"), py::arg("positions"));
    mesh.def("set_normals", [](const std::string& name, const MeshWriteArray& normals) {
        requireMeshShape(normals, 3, "normals");
        requireResult(rtapi::setMeshNormals(name, normals.data(), static_cast<size_t>(normals.shape(0))));
    }, py::arg("name"), py::arg("normals"));
    mesh.def("set_uvs", [](const std::string& name, const MeshWriteArray& uvs) {
        requireMeshShape(uvs, 2, "uvs");
        requireResult(rtapi::setMeshUVs(name, uvs.data(), static_cast<size_t>(uvs.shape(0))));
    }, py::arg("name"), py::arg("uvs"));
    mesh.def("recompute_normals", [](const std::string& name) {
        requireResult(rtapi::recomputeMeshNormals(name));
    }, py::arg("name"));
    rtpy::registerMeshShapes(mesh);
    rtpy::registerMeshEditBindings(mesh);

    // ── 2D Spline authoring (shared rtapi core) ─────────────────────────
    py::module_ spline = module.def_submodule("spline", "2D spline authoring and evaluation source");
    spline.def("create", [](const std::string& primitive, const std::string& name,
                              const std::string& plane) {
        std::string created;
        requireResult(rtapi::createSpline(primitive, name, plane, created));
        return created;
    }, py::arg("primitive") = "open_line", py::arg("name") = "Spline",
       py::arg("plane") = "xy");
    spline.def("list", []() {
        std::vector<rtapi::SplineInfo> infos;
        requireResult(rtapi::listSplines(infos));
        py::list result;
        for (const auto& info : infos) {
            py::dict item;
            item["name"] = info.name;
            item["curve_type"] = info.curve_type;
            item["plane"] = info.plane;
            item["closed"] = info.closed;
            item["point_count"] = info.point_count;
            result.append(item);
        }
        return result;
    });
    spline.def("get", [](const std::string& name) {
        std::string payload;
        requireResult(rtapi::getSpline(name, payload));
        return payload;
    }, py::arg("name"));
    spline.def("set", [](const std::string& name, const std::string& payload) {
        requireResult(rtapi::setSpline(name, payload));
    }, py::arg("name"), py::arg("payload"));
    spline.def("insert_point", [](const std::string& name, int segment, float t) {
        int index = -1;
        requireResult(rtapi::insertSplinePoint(name, segment, t, index));
        return index;
    }, py::arg("name"), py::arg("segment"), py::arg("t"));
    spline.def("subdivide", [](const std::string& name, const std::vector<int>& segments, int cuts) {
        int index = -1;
        requireResult(rtapi::subdivideSpline(name, segments, cuts, index));
        return index;
    }, py::arg("name"), py::arg("segments"), py::arg("cuts") = 1);
    spline.def("extrude", [](const std::string& name, int endpoint, py::handle position) {
        int index = -1;
        requireResult(rtapi::extrudeSplineEndpoint(name, endpoint, vec3FromPython(position), index));
        return index;
    }, py::arg("name"), py::arg("endpoint"), py::arg("position"));
    // One shape for profiles, assignments and the override echo, so a caller
    // never reads carve numbers in two different layouts.
    auto roadCarveValuesToPython = [](const rtapi::RoadCarveValues& c) {
        py::dict carve;
        carve["road_width"] = c.road_width;
        carve["shoulder_width"] = c.shoulder_width;
        carve["grading_falloff"] = c.grading_falloff;
        carve["foliage_margin"] = c.foliage_margin;
        carve["max_grade_percent"] = c.max_grade_percent;
        carve["elevation_offset"] = c.elevation_offset;
        carve["max_cut_meters"] = c.max_cut_meters;
        carve["max_fill_meters"] = c.max_fill_meters;
        carve["crown_meters"] = c.crown_meters;
        carve["ditch_width"] = c.ditch_width;
        carve["ditch_depth"] = c.ditch_depth;
        carve["use_point_width"] = c.use_point_width;
        return carve;
    };
    spline.def("list_road_profiles", [roadCarveValuesToPython] {
        std::vector<rtapi::RoadProfileInfo> profiles;
        requireResult(rtapi::listRoadProfiles(profiles));
        py::list out;
        for (const auto& p : profiles) {
            py::dict row;
            row["id"] = p.id;
            row["display_name"] = p.display_name;
            row["carve"] = roadCarveValuesToPython(p.carve);
            out.append(row);
        }
        return out;
    });
    spline.def("assign_road_profile", [](const std::string& spline_object,
                                          const std::string& profile_id) {
        requireResult(rtapi::assignRoadProfile(spline_object, profile_id));
    }, py::arg("spline"), py::arg("profile"));
    spline.def("clear_road_profile", [](const std::string& spline_object) {
        requireResult(rtapi::clearRoadProfile(spline_object));
    }, py::arg("spline"));
    spline.def("list_road_assignments", [roadCarveValuesToPython] {
        std::vector<rtapi::RoadAssignmentInfo> rows;
        requireResult(rtapi::listRoadAssignments(rows));
        py::list out;
        for (const auto& info : rows) {
            py::dict row;
            row["spline_object"] = info.spline_object;
            row["profile_id"] = info.profile_id;
            row["crossing_mode"] = info.crossing_mode;
            row["enabled"] = info.enabled;
            row["has_override"] = info.has_override;
            row["curve_exists"] = info.curve_exists;
            row["effective"] = roadCarveValuesToPython(info.effective);
            out.append(row);
        }
        return out;
    });
    spline.def("get_road_assignment", [roadCarveValuesToPython](
                                          const std::string& spline_object) {
        rtapi::RoadAssignmentInfo info;
        requireResult(rtapi::getRoadAssignment(spline_object, info));
        py::dict row;
        row["spline_object"] = info.spline_object;
        row["profile_id"] = info.profile_id;
        row["crossing_mode"] = info.crossing_mode;
        row["enabled"] = info.enabled;
        row["has_override"] = info.has_override;
        row["curve_exists"] = info.curve_exists;
        // What the solve will ACTUALLY use. Without it, "the road came out
        // wrong" and "the override never landed" are the same observation.
        row["effective"] = roadCarveValuesToPython(info.effective);
        return row;
    }, py::arg("spline"));
    spline.def("set_road_carve_override", [roadCarveValuesToPython](
            const std::string& spline_object, py::kwargs kwargs) {
        // Partial: the base is what this assignment solves with today, so
        // widening one segment is one call. An empty call is refused, because a
        // mistyped keyword would otherwise pin the current values and look like
        // a write that landed.
        rtapi::RoadAssignmentInfo info;
        requireResult(rtapi::getRoadAssignment(spline_object, info));
        rtapi::RoadCarveValues values = info.effective;
        bool anyField = false;
        auto takeFloat = [&](const char* key, float& target) {
            if (!kwargs.contains(key)) return;
            target = kwargs[key].cast<float>();
            anyField = true;
        };
        takeFloat("road_width", values.road_width);
        takeFloat("shoulder_width", values.shoulder_width);
        takeFloat("grading_falloff", values.grading_falloff);
        takeFloat("foliage_margin", values.foliage_margin);
        takeFloat("max_grade_percent", values.max_grade_percent);
        takeFloat("elevation_offset", values.elevation_offset);
        takeFloat("max_cut_meters", values.max_cut_meters);
        takeFloat("max_fill_meters", values.max_fill_meters);
        takeFloat("crown_meters", values.crown_meters);
        takeFloat("ditch_width", values.ditch_width);
        takeFloat("ditch_depth", values.ditch_depth);
        if (kwargs.contains("use_point_width")) {
            values.use_point_width = kwargs["use_point_width"].cast<bool>();
            anyField = true;
        }
        if (!anyField) {
            throw std::runtime_error(
                "set_road_carve_override needs at least one of: road_width, "
                "shoulder_width, grading_falloff, foliage_margin, "
                "max_grade_percent, elevation_offset, max_cut_meters, "
                "max_fill_meters, crown_meters, ditch_width, ditch_depth, "
                "use_point_width");
        }
        requireResult(rtapi::setRoadCarveOverride(spline_object, values));
        return roadCarveValuesToPython(values);
    }, py::arg("spline"));
    spline.def("clear_road_carve_override", [](const std::string& spline_object) {
        requireResult(rtapi::clearRoadCarveOverride(spline_object));
    }, py::arg("spline"));
    spline.def("set_road_crossing_mode", [](const std::string& spline_object,
                                             const std::string& mode) {
        requireResult(rtapi::setRoadCrossingMode(spline_object, mode));
    }, py::arg("spline"), py::arg("mode"));
    spline.def("set_road_enabled", [](const std::string& spline_object, bool enabled) {
        requireResult(rtapi::setRoadEnabled(spline_object, enabled));
    }, py::arg("spline"), py::arg("enabled") = true);
    spline.def("get_road_route", [](const std::string& spline_object, int max_samples) {
        rtapi::RoadRouteInfo info;
        requireResult(rtapi::getRoadRoute(spline_object, max_samples, info));
        py::dict out;
        out["spline_object"] = info.spline_object;
        out["terrain"] = info.terrain;
        out["sample_count"] = info.sample_count;
        out["bridge_samples"] = info.bridge_samples;
        out["ford_samples"] = info.ford_samples;
        out["tunnel_samples"] = info.tunnel_samples;
        out["length_meters"] = info.length_meters;
        out["peak_cut_meters"] = info.peak_cut_meters;
        out["peak_fill_meters"] = info.peak_fill_meters;
        out["revision"] = info.revision;
        out["crossing_diagnostic"] = info.crossing_diagnostic;
        py::list samples;
        for (const auto& sample : info.samples) {
            py::dict row;
            row["x"] = sample.x;
            row["z"] = sample.z;
            row["height_meters"] = sample.height_meters;
            row["ground_meters"] = sample.ground_meters;
            row["distance_meters"] = sample.distance_meters;
            row["crossing"] = sample.crossing;
            samples.append(row);
        }
        out["samples"] = samples;
        return out;
    }, py::arg("spline"), py::arg("max_samples") = 0);
    spline.def("build_road_mesh", [](const std::string& spline_object, py::kwargs kwargs) {
        rtapi::RoadMeshOptions options;
        if (kwargs.contains("object"))
            options.object = kwargs["object"].cast<std::string>();
        if (kwargs.contains("include_shoulder"))
            options.include_shoulder = kwargs["include_shoulder"].cast<bool>();
        if (kwargs.contains("surface_offset"))
            options.surface_offset = kwargs["surface_offset"].cast<float>();
        if (kwargs.contains("uv_meters_per_tile"))
            options.uv_meters_per_tile = kwargs["uv_meters_per_tile"].cast<float>();
        if (kwargs.contains("skip_tunnels"))
            options.skip_tunnels = kwargs["skip_tunnels"].cast<bool>();
        rtapi::RoadMeshInfo info;
        requireResult(rtapi::buildRoadMesh(spline_object, options, info));
        py::dict out;
        out["object"] = info.object_name;
        out["vertex_count"] = info.vertex_count;
        out["triangle_count"] = info.triangle_count;
        out["span_count"] = info.span_count;
        out["length_meters"] = info.length_meters;
        out["replaced_existing"] = info.replaced_existing;
        return out;
    }, py::arg("spline"));
    spline.def("clear_road_mesh", [](const std::string& spline_object) {
        requireResult(rtapi::clearRoadMesh(spline_object));
    }, py::arg("spline"));
    spline.def("road_diagnostics", [] {
        rtapi::RoadDiagnostics diagnostics;
        requireResult(rtapi::getRoadDiagnostics(diagnostics));
        py::dict out;
        out["assignment_count"] = diagnostics.assignment_count;
        out["enabled_count"] = diagnostics.enabled_count;
        out["dangling"] = diagnostics.dangling;
        out["unknown_profiles"] = diagnostics.unknown_profiles;
        return out;
    });
    spline.def("append_point", [](const std::string& name, py::handle position) {
        int index = -1;
        requireResult(rtapi::appendSplinePoint(name, vec3FromPython(position), index));
        return index;
    }, py::arg("name"), py::arg("position"));
    spline.def("insert_keyframe", [](const std::string& name, int frame,
                                      bool object_transform, bool points) {
        requireResult(rtapi::insertSplineKeyframe(name, frame, object_transform, points));
    }, py::arg("name"), py::arg("frame"), py::arg("object_transform") = true,
       py::arg("points") = true);
    spline.def("remove_keyframe", [](const std::string& name, int frame,
                                      bool object_transform, bool points) {
        requireResult(rtapi::removeSplineKeyframe(name, frame, object_transform, points));
    }, py::arg("name"), py::arg("frame"), py::arg("object_transform") = true,
       py::arg("points") = true);
    spline.def("list_keyframes", [](const std::string& name) {
        std::vector<rtapi::SplineKeyInfo> keys;
        requireResult(rtapi::listSplineKeyframes(name, keys));
        py::list result;
        for (const auto& key : keys) {
            py::dict item;
            item["frame"] = key.frame;
            item["object_transform"] = key.has_object_transform;
            item["points"] = key.has_points;
            item["point_count"] = key.point_count;
            result.append(item);
        }
        return result;
    }, py::arg("name"));
    spline.def("animation_self_test", []() {
        std::string details;
        requireResult(rtapi::splineAnimationSelfTest(details));
        return details;
    });
    spline.def("create_skin", [](const std::string& splineName,
                                  const std::string& outputName, float radius,
                                  int pathSamples, int radialSegments,
                                  bool capStart, bool capEnd, bool usePointRadius,
                                  float taperStart, float taperEnd, float taperFalloff,
                                  float twistStart, float twistEnd, float waveAmplitude,
                                  float waveCycles, float wavePhase, float waveNoise,
                                  int waveSeed, int waveAxis,
                                  const std::string& customProfile) {
        rtapi::SplineSkinSettings settings;
        settings.custom_profile = customProfile;
        settings.radius = radius; settings.path_samples = pathSamples;
        settings.radial_segments = radialSegments; settings.cap_start = capStart;
        settings.cap_end = capEnd; settings.use_point_radius = usePointRadius;
        settings.taper_start = taperStart; settings.taper_end = taperEnd;
        settings.taper_falloff = taperFalloff;
        settings.twist_start_degrees = twistStart;
        settings.twist_end_degrees = twistEnd;
        settings.wave_amplitude = waveAmplitude; settings.wave_cycles = waveCycles;
        settings.wave_phase_degrees = wavePhase; settings.wave_noise = waveNoise;
        settings.wave_seed = waveSeed; settings.wave_axis = waveAxis;
        rtapi::SplineSkinInfo info;
        requireResult(rtapi::createSplineSkinAdvanced(splineName, outputName, settings, info));
        py::dict result;
        result["object_name"] = info.object_name;
        result["source_node"] = info.source_node;
        result["profile_node"] = info.profile_node;
        result["taper_node"] = info.taper_node;
        result["twist_node"] = info.twist_node;
        result["wave_node"] = info.wave_node;
        result["skin_node"] = info.skin_node;
        result["output_node"] = info.output_node;
        result["vertex_count"] = info.vertex_count;
        result["triangle_count"] = info.triangle_count;
        return result;
    }, py::arg("spline"), py::arg("output") = "", py::arg("radius") = 0.1f,
       py::arg("path_samples") = 48, py::arg("radial_segments") = 12,
       py::arg("cap_start") = true, py::arg("cap_end") = true,
       py::arg("use_point_radius") = true,
       py::arg("taper_start") = 1.0f, py::arg("taper_end") = 1.0f,
       py::arg("taper_falloff") = 1.0f,
       py::arg("twist_start_degrees") = 0.0f, py::arg("twist_end_degrees") = 0.0f,
       py::arg("wave_amplitude") = 0.0f, py::arg("wave_cycles") = 1.0f,
       py::arg("wave_phase_degrees") = 0.0f, py::arg("wave_noise") = 0.0f,
       py::arg("wave_seed") = 0, py::arg("wave_axis") = 1,
       py::arg("custom_profile") = "");
    spline.def("finalize_skin", [](const std::string& splineName) {
        rtapi::SplineSkinInfo info;
        requireResult(rtapi::finalizeSplineSkinPreview(splineName, info));
        py::dict result;
        result["object_name"] = info.object_name;
        result["vertex_count"] = info.vertex_count;
        result["triangle_count"] = info.triangle_count;
        return result;
    }, py::arg("spline"));
    spline.def("clear_skin", [](const std::string& splineName) {
        requireResult(rtapi::clearSplineSkinPreview(splineName));
    }, py::arg("spline"));

    py::module_ geometryCache = module.def_submodule(
        "geometry_cache", "Fixed-topology flat-mesh deformation cache");
    auto geometryCacheDict = [](const rtapi::GeometryCacheInfo& info) {
        py::dict item;
        item["object_name"] = info.object_name;
        item["start_frame"] = info.start_frame;
        item["end_frame"] = info.end_frame;
        item["frame_step"] = info.frame_step;
        item["vertex_count"] = info.vertex_count;
        item["sample_count"] = info.sample_count;
        item["memory_bytes"] = info.memory_bytes;
        item["enabled"] = info.enabled;
        item["topology_valid"] = info.topology_valid;
        item["source_stale"] = info.source_stale;
        return item;
    };
    geometryCache.def("bake", [geometryCacheDict](const std::string& objectName,
                                                    int startFrame, int endFrame,
                                                    int frameStep) {
        rtapi::GeometryCacheInfo info;
        requireResult(rtapi::bakeGeometryCache(
            objectName, startFrame, endFrame, frameStep, info));
        return geometryCacheDict(info);
    }, py::arg("object_name"), py::arg("start_frame"), py::arg("end_frame"),
       py::arg("frame_step") = 1);
    geometryCache.def("status", [geometryCacheDict](const std::string& objectName) {
        rtapi::GeometryCacheInfo info;
        requireResult(rtapi::getGeometryCacheInfo(objectName, info));
        return geometryCacheDict(info);
    }, py::arg("object_name"));
    geometryCache.def("set_enabled", [](const std::string& objectName, bool enabled) {
        requireResult(rtapi::setGeometryCacheEnabled(objectName, enabled));
    }, py::arg("object_name"), py::arg("enabled"));
    geometryCache.def("clear", [](const std::string& objectName) {
        requireResult(rtapi::clearGeometryCache(objectName));
    }, py::arg("object_name"));
    geometryCache.def("self_test", []() {
        std::string details;
        requireResult(rtapi::geometryCacheSelfTest(details));
        return details;
    });

    // ── Mesh Modifiers (Faz 5.2b) ───────────────────────────────────────
    py::module_ modifiers = module.def_submodule("modifiers", "Mesh modifier stack: subdivision, simple, smooth");
    modifiers.def("get_stack", [](const std::string& object_name) -> py::list {
        std::vector<rtapi::ModifierInfo> stack;
        requireResult(rtapi::getModifierStack(object_name, stack));
        py::list result;
        for (const auto& mod : stack) {
            py::dict d;
            d["index"] = mod.index;
            d["name"] = mod.name;
            d["type"] = mod.type;
            d["enabled"] = mod.enabled;
            d["levels"] = mod.levels;
            d["render_levels"] = mod.render_levels;
            d["smooth_angle"] = mod.smooth_angle;
            result.append(d);
        }
        return result;
    }, py::arg("object_name"));

    modifiers.def("add", [](const std::string& object_name, const std::string& type, const std::string& name,
                            int levels, int render_levels) -> py::dict {
        rtapi::ModifierInfo mod;
        requireResult(rtapi::addModifier(object_name, type, name, levels, render_levels, mod));
        py::dict d;
        d["index"] = mod.index;
        d["name"] = mod.name;
        d["type"] = mod.type;
        d["enabled"] = mod.enabled;
        d["levels"] = mod.levels;
        d["render_levels"] = mod.render_levels;
        d["smooth_angle"] = mod.smooth_angle;
        return d;
    }, py::arg("object_name"), py::arg("type") = "catmull_clark", py::arg("name") = "",
       py::arg("levels") = 1, py::arg("render_levels") = 2);

    modifiers.def("remove", [](const std::string& object_name, int index) {
        requireResult(rtapi::removeModifier(object_name, index));
    }, py::arg("object_name"), py::arg("index") = 0);

    modifiers.def("set_param", [](const std::string& object_name, int index, const py::kwargs& kwargs) {
        std::string name_val;
        const std::string* p_name = nullptr;
        if (kwargs.contains("name")) { name_val = py::cast<std::string>(kwargs["name"]); p_name = &name_val; }

        bool enabled_val = false;
        const bool* p_enabled = nullptr;
        if (kwargs.contains("enabled")) { enabled_val = py::cast<bool>(kwargs["enabled"]); p_enabled = &enabled_val; }

        int levels_val = 0;
        const int* p_levels = nullptr;
        if (kwargs.contains("levels")) { levels_val = py::cast<int>(kwargs["levels"]); p_levels = &levels_val; }

        int rlevels_val = 0;
        const int* p_rlevels = nullptr;
        if (kwargs.contains("render_levels")) { rlevels_val = py::cast<int>(kwargs["render_levels"]); p_rlevels = &rlevels_val; }

        float smooth_val = 0.0f;
        const float* p_smooth = nullptr;
        if (kwargs.contains("smooth_angle")) { smooth_val = py::cast<float>(kwargs["smooth_angle"]); p_smooth = &smooth_val; }

        requireResult(rtapi::updateModifier(object_name, index, p_name, p_enabled, p_levels, p_rlevels, p_smooth));
    }, py::arg("object_name"), py::arg("index") = 0);

    modifiers.def("apply", [](const std::string& object_name, int index) {
        requireResult(rtapi::applyModifier(object_name, index));
    }, py::arg("object_name"), py::arg("index") = 0);

    // ── Scatter & Foliage System (Faz 5.2c) ─────────────────────────────
    py::module_ scatter = module.def_submodule("scatter", "Scatter and foliage layers");
    scatter.def("list_groups", []() -> py::list {
        std::vector<rtapi::ScatterGroupInfo> groups;
        requireResult(rtapi::listScatterGroups(groups));
        py::list result;
        for (const auto& g : groups) {
            py::dict d;
            d["id"] = g.id;
            d["name"] = g.name;
            d["target_type"] = g.target_type;
            d["target_node_name"] = g.target_node_name;
            d["instance_count"] = g.instance_count;
            d["triangle_count"] = g.triangle_count;
            d["rayfusion_as_mode"] = g.rayfusion_as_mode;

            py::list sources;
            for (const auto& s : g.sources) {
                py::dict sd;
                sd["name"] = s.name;
                sd["weight"] = s.weight;
                sd["scale_min"] = s.scale_min;
                sd["scale_max"] = s.scale_max;
                sd["rotation_random_y"] = s.rotation_random_y;
                sd["align_to_normal"] = s.align_to_normal;
                sources.append(sd);
            }
            d["sources"] = sources;
            result.append(d);
        }
        return result;
    });

    scatter.def("create_group", [](const std::string& name, const std::string& target_node, const std::string& target_type) -> py::dict {
        rtapi::ScatterGroupInfo info;
        requireResult(rtapi::createScatterGroup(name, target_node, target_type, info));
        py::dict d;
        d["id"] = info.id;
        d["name"] = info.name;
        d["target_type"] = info.target_type;
        d["target_node"] = info.target_node_name;
        d["target_node_name"] = info.target_node_name;
        d["instance_count"] = info.instance_count;
        d["triangle_count"] = info.triangle_count;
        return d;
    }, py::arg("name"), py::arg("target_node") = "", py::arg("target_type") = "mesh");

    scatter.def("delete_group", [](const std::string& group) {
        requireResult(rtapi::deleteScatterGroup(group));
    }, py::arg("group"));

    scatter.def("clear", [](const std::string& group) {
        requireResult(rtapi::clearScatterGroup(group));
    }, py::arg("group"));

    scatter.def("add_source", [](const std::string& group, const std::string& mesh, float weight,
                                float scale_min, float scale_max, float rotation_y, bool align_to_normal) {
        requireResult(rtapi::addScatterSource(group, mesh, weight, scale_min, scale_max, rotation_y, align_to_normal));
    }, py::arg("group"), py::arg("mesh"), py::arg("weight") = 1.0f,
       py::arg("scale_min") = 0.8f, py::arg("scale_max") = 1.2f,
       py::arg("rotation_y") = 360.0f, py::arg("align_to_normal") = true);

    scatter.def("remove_source", [](const std::string& group, int source_index) {
        requireResult(rtapi::removeScatterSource(group, source_index));
    }, py::arg("group"), py::arg("source_index") = 0);

    scatter.def("list_assets", []() -> py::list {
        std::vector<rtapi::FoliageAssetInfo> assets;
        requireResult(rtapi::listFoliageAssets(assets));
        py::list result;
        for (const auto& a : assets) {
            py::dict d;
            d["name"] = a.name;
            d["category"] = a.category;
            d["relative_path"] = a.relative_path;
            result.append(d);
        }
        return result;
    });

    scatter.def("add_library_source", [](const std::string& group, const std::string& relative_path,
                                          float height_m, float height_variation, float ground_tilt) {
        requireResult(rtapi::addLibraryScatterSource(group, relative_path, height_m, height_variation, ground_tilt));
    }, py::arg("group"), py::arg("relative_path"), py::arg("height_m") = -1.0f, py::arg("height_variation") = 0.15f,
       py::arg("ground_tilt") = 0.0f);

    scatter.def("set_settings", [](const std::string& group, const py::kwargs& kwargs) {
        rtapi::ScatterGroupSettingsPatch patch;
        const auto readInt = [&](const char* key, std::optional<int>& slot) {
            if (kwargs.contains(key)) slot = py::cast<int>(kwargs[key]);
        };
        const auto readFloat = [&](const char* key, std::optional<float>& slot) {
            if (kwargs.contains(key)) slot = py::cast<float>(kwargs[key]);
        };
        const auto readString = [&](const char* key, std::optional<std::string>& slot) {
            if (kwargs.contains(key)) slot = py::cast<std::string>(kwargs[key]);
        };
        readInt("target_count", patch.target_count);
        readInt("seed", patch.seed);
        readFloat("min_distance", patch.min_distance);
        readFloat("slope_max", patch.slope_max);
        readFloat("height_min", patch.height_min);
        readFloat("height_max", patch.height_max);
        readString("density_mask", patch.density_mask);
        readString("exclusion_mask", patch.exclusion_mask);
        readFloat("exclusion_threshold", patch.exclusion_threshold);
        readString("scale_mask", patch.scale_mask);
        readFloat("scale_mask_influence", patch.scale_mask_influence);
        readInt("splat_include_channel", patch.splat_include_channel);
        readInt("splat_exclude_channel", patch.splat_exclude_channel);
        readString("rayfusion_as_mode", patch.rayfusion_as_mode);
        requireResult(rtapi::setScatterGroupSettings(group, patch));
    }, py::arg("group"),
       "Keywords: target_count, seed, min_distance, slope_max, height_min, height_max, "
       "density_mask, exclusion_mask, exclusion_threshold, scale_mask, scale_mask_influence, "
       "splat_include_channel, splat_exclude_channel. Omitted keys are left alone. "
       "density_mask includes probabilistically; exclusion_mask forbids at/above "
       "exclusion_threshold. Mask names come from rt.terrain.list_fields().");

    // Ocean / lake wind (Faz 2). There is no rt.water namespace yet; two calls
    // do not justify inventing one.
    module.def("water_get_wind", [](const std::string& surface) {
        rtapi::WaterWindInfo w;
        requireResult(rtapi::getWaterWind(surface, w));
        py::dict d;
        d["surface"] = w.surface;
        d["type"] = w.type;
        d["inherit_atmosphere"] = w.inherit_atmosphere;
        d["wind_source"] = w.wind_source;
        d["speed_mps"] = w.speed_mps;
        d["direction_degrees"] = w.direction_degrees;
        d["effective_speed_mps"] = w.effective_speed_mps;
        d["effective_direction_degrees"] = w.effective_direction_degrees;
        return d;
    }, py::arg("surface"));
    module.def("water_set_wind", [](const std::string& surface, const py::kwargs& kwargs) {
        rtapi::WaterWindPatch patch;
        if (kwargs.contains("inherit_atmosphere"))
            patch.inherit_atmosphere = py::cast<bool>(kwargs["inherit_atmosphere"]);
        if (kwargs.contains("speed_mps")) patch.speed_mps = py::cast<float>(kwargs["speed_mps"]);
        if (kwargs.contains("direction_degrees"))
            patch.direction_degrees = py::cast<float>(kwargs["direction_degrees"]);
        requireResult(rtapi::setWaterWind(surface, patch));
    }, py::arg("surface"),
       "Keywords: inherit_atmosphere, speed_mps, direction_degrees. Omitted keys are left alone.");

    scatter.def("wind_hierarchy", []() {
        Backend::FoliageWindStats s;
        requireResult(rtapi::getScatterWindHierarchy(s));
        py::dict d;
        d["gpu_wind"] = s.gpu_wind;
        d["active"] = s.active;
        d["plants"] = s.plants;
        d["grass_instances"] = s.grass_instances;
        d["groups"] = s.groups;
        d["records"] = s.records;
        d["header_only_records"] = s.header_only_records;
        d["static_bytes"] = s.static_bytes;
        py::list sources;
        for (const auto& x : s.sources) {
            py::dict e;
            e["group"] = x.group; e["group_id"] = x.group_id; e["source"] = x.source;
            e["mode"] = x.mode; e["meshes"] = x.meshes; e["vertices"] = x.vertices;
            e["islands"] = x.islands; e["leaf_islands"] = x.leaf_islands;
            e["wood_islands"] = x.wood_islands; e["branches"] = x.branches;
            e["synthetic_branches"] = x.synthetic_branches;
            e["trunk_vertices"] = x.trunk_vertices; e["branch_vertices"] = x.branch_vertices;
            e["leaf_vertices"] = x.leaf_vertices; e["lod_records"] = x.lod_records;
            e["height"] = x.height; e["trunk_radius"] = x.trunk_radius;
            e["canopy_factor"] = x.canopy_factor; e["build_ms"] = x.build_ms; e["cached"] = x.cached;
            sources.append(e);
        }
        d["sources"] = sources;
        return d;
    }, "Bake report of the hierarchical bush/tree wind (trunk/branch/leaf split per scatter source).");
    scatter.def("wind_probe", [](const std::string& group, int instance, int plant_first, int count) {
        rtapi::ScatterWindProbeResult res;
        requireResult(rtapi::probeScatterWind(group, instance, plant_first, count, res));
        py::dict d;
        d["armed"] = res.armed;
        d["armed_first"] = res.armed_first;
        d["armed_count"] = res.armed_count;
        py::list samples;
        for (const auto& p : res.samples) {
            py::dict e;
            e["plant"] = p.plant; e["group_id"] = p.group_id; e["instance"] = p.instance;
            e["theta"] = py::make_tuple(p.theta[0], p.theta[1]);
            e["omega"] = py::make_tuple(p.omega[0], p.omega[1]);
            e["load"] = p.load; e["phase"] = p.phase; e["gust"] = p.gust; e["cross_gust"] = p.cross_gust;
            e["force_dir"] = py::make_tuple(p.force_dir[0], p.force_dir[1]);
            e["last_time"] = p.last_time; e["initialized"] = p.initialized;
            e["height"] = p.height; e["natural_hz"] = p.natural_hz; e["compliance"] = p.compliance;
            samples.append(e);
        }
        d["samples"] = samples;
        return d;
    }, py::arg("group") = std::string(), py::arg("instance") = 0, py::arg("plant_first") = -1,
       py::arg("count") = 1,
       "Arms a plant spring readback and returns the last completed one (a frame or two old).");
    scatter.def("get_wind", [](const std::string& group) {
        rtapi::ScatterWindInfo w;
        requireResult(rtapi::getScatterWind(group, w));
        py::dict d;
        d["enabled"] = w.enabled;
        d["inherit_atmosphere"] = w.inherit_atmosphere;
        d["wind_source"] = w.wind_source;
        d["speed"] = w.speed;
        d["strength"] = w.strength;
        d["turbulence"] = w.turbulence;
        d["wave_size"] = w.wave_size;
        d["direction"] = vec3ToPython(w.direction);
        d["reference_wind_mps"] = w.reference_wind_mps;
        d["effective_speed"] = w.effective_speed;
        d["effective_strength"] = w.effective_strength;
        d["effective_direction"] = vec3ToPython(w.effective_direction);
        d["local_shadow_invalidation"] = w.local_shadow_invalidation;
        d["local_shadow_invalidation_source"] = w.local_shadow_invalidation_source;
        d["lod_distance"] = w.lod_distance;
        d["lod_fade"] = w.lod_fade;
        d["lod_min_screen_size"] = w.lod_min_screen_size;
        d["trunk_bend"] = w.trunk_bend;
        d["branch_bend"] = w.branch_bend;
        d["leaf_flutter"] = w.leaf_flutter;
        d["sway_frequency"] = w.sway_frequency;
        return d;
    }, py::arg("group"));
    scatter.def("set_wind", [](const std::string& group, const py::kwargs& kwargs) {
        rtapi::ScatterWindPatch patch;
        if (kwargs.contains("enabled")) patch.enabled = py::cast<bool>(kwargs["enabled"]);
        if (kwargs.contains("inherit_atmosphere"))
            patch.inherit_atmosphere = py::cast<bool>(kwargs["inherit_atmosphere"]);
        const auto readFloat = [&](const char* key, std::optional<float>& slot) {
            if (kwargs.contains(key)) slot = py::cast<float>(kwargs[key]);
        };
        readFloat("speed", patch.speed);
        readFloat("strength", patch.strength);
        readFloat("turbulence", patch.turbulence);
        readFloat("wave_size", patch.wave_size);
        if (kwargs.contains("direction")) patch.direction = vec3FromPython(kwargs["direction"]);
        if (kwargs.contains("local_shadow_invalidation"))
            patch.local_shadow_invalidation = py::cast<std::string>(kwargs["local_shadow_invalidation"]);
        if (kwargs.contains("lod_distance")) patch.lod_distance = py::cast<float>(kwargs["lod_distance"]);
        if (kwargs.contains("lod_fade")) patch.lod_fade = py::cast<float>(kwargs["lod_fade"]);
        if (kwargs.contains("lod_min_screen_size"))
            patch.lod_min_screen_size = py::cast<float>(kwargs["lod_min_screen_size"]);
        readFloat("trunk_bend", patch.trunk_bend);
        readFloat("branch_bend", patch.branch_bend);
        readFloat("leaf_flutter", patch.leaf_flutter);
        readFloat("sway_frequency", patch.sway_frequency);
        requireResult(rtapi::setScatterWind(group, patch));
    }, py::arg("group"),
       "Keywords: enabled, inherit_atmosphere, speed, strength, turbulence, wave_size, "
       "direction, local_shadow_invalidation ('auto'|'rigid'|'static'), lod_distance, lod_fade, lod_min_screen_size (wind LOD; 0 disables a gate), "
       "trunk_bend, branch_bend, leaf_flutter, sway_frequency (bush/tree GPU wind response, 1 = default). Omitted keys are left alone.");

    scatter.def("get_lod", [](const std::string& group) {
        rtapi::ScatterLodInfo l;
        requireResult(rtapi::getScatterLod(group, l));
        py::dict d;
        d["mode"] = l.mode;
        d["foliage"] = l.foliage;
        d["built_meshes"] = py::module_::import("json").attr("loads")(l.built_meshes_json);
        d["lod1_px"] = l.lod1_px;
        d["lod2_px"] = l.lod2_px;
        d["proxy_px"] = l.proxy_px;
        d["cull_px"] = l.cull_px;
        d["lod1_keep"] = l.lod1_keep;
        d["lod2_keep"] = l.lod2_keep;
        d["effective_enabled"] = l.effective_enabled;
        d["effective_lod1_px"] = l.effective_lod1_px;
        d["effective_lod2_px"] = l.effective_lod2_px;
        d["effective_proxy_px"] = l.effective_proxy_px;
        d["effective_cull_px"] = l.effective_cull_px;
        d["effective_lod1_keep"] = l.effective_lod1_keep;
        d["effective_lod2_keep"] = l.effective_lod2_keep;
        return d;
    }, py::arg("group"));
    scatter.def("set_lod", [](const std::string& group, const py::kwargs& kwargs) -> int {
        rtapi::ScatterLodPatch patch;
        if (kwargs.contains("mode")) patch.mode = py::cast<std::string>(kwargs["mode"]);
        const auto readFloat = [&](const char* key, std::optional<float>& slot) {
            if (kwargs.contains(key)) slot = py::cast<float>(kwargs[key]);
        };
        readFloat("lod1_px", patch.lod1_px);
        readFloat("lod2_px", patch.lod2_px);
        readFloat("proxy_px", patch.proxy_px);
        readFloat("cull_px", patch.cull_px);
        readFloat("lod1_keep", patch.lod1_keep);
        readFloat("lod2_keep", patch.lod2_keep);
        int changed = 0;
        requireResult(rtapi::setScatterLod(group, patch, changed));
        return changed;
    }, py::arg("group"),
       "Scatter LOD chain. group '*' = every non-transient group. Keywords: mode "
       "('auto'|'custom'|'off'), lod1_px, lod2_px, proxy_px, cull_px (projected diameter in px, "
       "0 = level off), lod1_keep, lod2_keep (area/triangle fraction, rebuilds LOD meshes). "
       "Returns the number of groups changed.");

    scatter.def("get_shadow", [](const std::string& group) {
        rtapi::ScatterShadowInfo s;
        requireResult(rtapi::getScatterShadow(group, s));
        py::dict d;
        d["mode"] = s.mode;
        d["foliage"] = s.foliage;
        d["distance_m"] = s.distance_m;
        d["lod_bias"] = s.lod_bias;
        d["effective_mode"] = s.effective_mode;
        d["effective_distance_m"] = s.effective_distance_m;
        d["effective_lod_bias"] = s.effective_lod_bias;
        return d;
    }, py::arg("group"));
    scatter.def("set_shadow", [](const std::string& group, const py::kwargs& kwargs) -> int {
        rtapi::ScatterShadowPatch patch;
        if (kwargs.contains("mode")) patch.mode = py::cast<std::string>(kwargs["mode"]);
        if (kwargs.contains("distance_m")) patch.distance_m = py::cast<float>(kwargs["distance_m"]);
        if (kwargs.contains("lod_bias")) patch.lod_bias = py::cast<int>(kwargs["lod_bias"]);
        int changed = 0;
        requireResult(rtapi::setScatterShadow(group, patch, changed));
        return changed;
    }, py::arg("group"),
       "Scatter per-group shadow policy. group '*' = every non-transient group. Keywords: mode "
       "('auto'|'none'|'near'|'all'), distance_m ([0, 10000]), lod_bias ([0, 2]). "
       "Returns the number of groups changed.");

    scatter.def("fill", [](const std::string& group) -> int {
        int spawned = 0;
        requireResult(rtapi::fillScatterGroup(group, spawned));
        return spawned;
    }, py::arg("group"));

    scatter.def("add_instance", [](const std::string& group, const py::tuple& position, const py::tuple& rotation, const py::tuple& scale, int source_index) {
        Vec3 pos = vec3FromPython(position);
        Vec3 rot = vec3FromPython(rotation);
        Vec3 scl = vec3FromPython(scale);
        requireResult(rtapi::addScatterInstance(group, pos, rot, scl, source_index));
    }, py::arg("group"), py::arg("position") = py::make_tuple(0,0,0), py::arg("rotation") = py::make_tuple(0,0,0), py::arg("scale") = py::make_tuple(1,1,1), py::arg("source_index") = 0);

    // ── Physics Engine (Faz 5.3a) ────────────────────────────────────────
    py::module_ physics = module.def_submodule("physics", "Rigid body, soft body, and cloth physics");
    rtpy::registerFractureBindings(physics);
    rtpy::registerPhysicsRuntimeBindings(physics);
    py::module_ debris = module.def_submodule("debris", "Budgeted ash and small debris LOD");
    rtpy::registerDebrisBindings(debris);
    rtpy::registerMassTransferBindings(module);
    // Collider fit block shared by physics.get / add_body / set_collider_fit.
    auto addColliderFit = [](py::dict& d, const rtapi::PhysicsBodyInfo& info) {
        d["collider_fit"] = info.collider_fit;
        d["collider_center"] = vec3ToPython(info.collider_center);
        d["collider_half_extents"] = vec3ToPython(info.collider_half_extents);
        d["resolved_valid"] = info.resolved_valid;
        if (info.resolved_valid) {
            d["resolved_center"] = vec3ToPython(info.resolved_center);
            d["resolved_half_extents"] = vec3ToPython(info.resolved_half_extents);
            d["resolved_aabb_min"] = vec3ToPython(info.resolved_aabb_min);
            d["resolved_aabb_max"] = vec3ToPython(info.resolved_aabb_max);
        }
    };
    physics.def("get", [addColliderFit](const std::string& object_name) -> py::dict {
        rtapi::PhysicsBodyInfo info;
        requireResult(rtapi::getPhysicsBody(object_name, info));
        py::dict d;
        d["object_name"] = info.object_name;
        d["kind"] = info.kind;
        d["render_writeback"] = info.render_writeback;
        d["motion_type"] = info.motion_type;
        d["shape"] = info.shape;
        d["enabled"] = info.enabled;
        d["mass"] = info.mass;
        d["friction"] = info.friction;
        d["restitution"] = info.restitution;
        d["linear_damping"] = info.linear_damping;
        d["angular_damping"] = info.angular_damping;
        d["gravity_scale"] = info.gravity_scale;
        d["soft_stiffness"] = info.soft_stiffness;
        d["soft_pressure"] = info.soft_pressure;
        d["soft_damping"] = info.soft_damping;
        addColliderFit(d, info);
        return d;
    }, py::arg("object_name"));

    physics.def("set_body_material", [](const std::string& object_name,
                                        const py::object& friction,
                                        const py::object& restitution) -> py::dict {
        float f_val = 0.5f; const float* p_f = nullptr;
        if (!friction.is_none()) {
            f_val = py::cast<float>(friction);
            if (!std::isfinite(f_val) || f_val < 0.0f || f_val > 5.0f)
                throw std::runtime_error("set_body_material: friction must be in [0, 5]");
            p_f = &f_val;
        }
        float r_val = 0.2f; const float* p_r = nullptr;
        if (!restitution.is_none()) {
            r_val = py::cast<float>(restitution);
            if (!std::isfinite(r_val) || r_val < 0.0f || r_val > 1.0f)
                throw std::runtime_error("set_body_material: restitution must be in [0, 1]");
            p_r = &r_val;
        }
        if (!p_f && !p_r)
            throw std::runtime_error("set_body_material needs friction and/or restitution");
        requireResult(rtapi::updatePhysicsBody(object_name, nullptr, nullptr, nullptr, nullptr,
                                               nullptr, p_f, p_r));
        rtapi::PhysicsBodyInfo info;
        requireResult(rtapi::getPhysicsBody(object_name, info));
        py::dict d;
        d["object_name"] = info.object_name;
        d["friction"] = info.friction;
        d["restitution"] = info.restitution;
        return d;
    }, py::arg("object_name"), py::arg("friction") = py::none(),
       py::arg("restitution") = py::none());

    physics.def("set_collider_fit", [addColliderFit](const std::string& object_name, const py::object& collider_fit,
                                                     const py::object& collider_center,
                                                     const py::object& collider_half_extents) -> py::dict {
        std::string fit_val; const std::string* p_fit = nullptr;
        if (!collider_fit.is_none()) { fit_val = py::cast<std::string>(collider_fit); p_fit = &fit_val; }
        Vec3 center_val(0.0f, 0.0f, 0.0f); const Vec3* p_center = nullptr;
        if (!collider_center.is_none()) { center_val = vec3FromPython(py::cast<py::tuple>(collider_center)); p_center = &center_val; }
        Vec3 half_val(0.5f, 0.5f, 0.5f); const Vec3* p_half = nullptr;
        if (!collider_half_extents.is_none()) { half_val = vec3FromPython(py::cast<py::tuple>(collider_half_extents)); p_half = &half_val; }
        if (!p_fit && !p_center && !p_half)
            throw std::runtime_error("set_collider_fit needs collider_fit, collider_center or collider_half_extents");
        rtapi::PhysicsBodyInfo info;
        requireResult(rtapi::setPhysicsColliderFit(object_name, p_fit, p_center, p_half, info));
        py::dict d;
        d["object_name"] = info.object_name;
        d["shape"] = info.shape;
        addColliderFit(d, info);
        return d;
    }, py::arg("object_name"), py::arg("collider_fit") = py::none(),
       py::arg("collider_center") = py::none(), py::arg("collider_half_extents") = py::none());

    physics.def("add_body", [addColliderFit](const std::string& object_name, const std::string& kind, const std::string& motion_type,
                               const std::string& shape, float mass,
                               const std::string& render_writeback,
                               const py::object& collider_fit, const py::object& collider_center,
                               const py::object& collider_half_extents) -> py::dict {
        rtapi::PhysicsBodyInfo info;
        requireResult(rtapi::addPhysicsBody(object_name, kind, motion_type, shape, mass, info,
                                            render_writeback));
        if (!collider_fit.is_none() || !collider_center.is_none() || !collider_half_extents.is_none()) {
            std::string fit_val; const std::string* p_fit = nullptr;
            if (!collider_fit.is_none()) { fit_val = py::cast<std::string>(collider_fit); p_fit = &fit_val; }
            Vec3 center_val(0.0f, 0.0f, 0.0f); const Vec3* p_center = nullptr;
            if (!collider_center.is_none()) { center_val = vec3FromPython(py::cast<py::tuple>(collider_center)); p_center = &center_val; }
            Vec3 half_val(0.5f, 0.5f, 0.5f); const Vec3* p_half = nullptr;
            if (!collider_half_extents.is_none()) { half_val = vec3FromPython(py::cast<py::tuple>(collider_half_extents)); p_half = &half_val; }
            requireResult(rtapi::setPhysicsColliderFit(object_name, p_fit, p_center, p_half, info));
        }
        py::dict d;
        d["object_name"] = info.object_name;
        d["kind"] = info.kind;
        d["render_writeback"] = info.render_writeback;
        d["motion_type"] = info.motion_type;
        d["shape"] = info.shape;
        d["enabled"] = info.enabled;
        d["mass"] = info.mass;
        d["friction"] = info.friction;
        d["restitution"] = info.restitution;
        d["linear_damping"] = info.linear_damping;
        d["angular_damping"] = info.angular_damping;
        d["gravity_scale"] = info.gravity_scale;
        addColliderFit(d, info);
        return d;
    }, py::arg("object_name"), py::arg("kind") = "rigid", py::arg("motion_type") = "dynamic",
       py::arg("shape") = "box", py::arg("mass") = 1.0f, py::arg("render_writeback") = "bake",
       py::arg("collider_fit") = py::none(), py::arg("collider_center") = py::none(),
       py::arg("collider_half_extents") = py::none());

    physics.def("remove_body", [](const std::string& object_name) {
        requireResult(rtapi::removePhysicsBody(object_name));
    }, py::arg("object_name"));

    physics.def("set_param", [](const std::string& object_name, const py::kwargs& kwargs) {
        std::string kind_val; const std::string* p_kind = nullptr;
        if (kwargs.contains("kind")) { kind_val = py::cast<std::string>(kwargs["kind"]); p_kind = &kind_val; }

        std::string motion_val; const std::string* p_motion = nullptr;
        if (kwargs.contains("motion_type")) { motion_val = py::cast<std::string>(kwargs["motion_type"]); p_motion = &motion_val; }

        std::string shape_val; const std::string* p_shape = nullptr;
        if (kwargs.contains("shape")) { shape_val = py::cast<std::string>(kwargs["shape"]); p_shape = &shape_val; }

        bool enabled_val = false; const bool* p_enabled = nullptr;
        if (kwargs.contains("enabled")) { enabled_val = py::cast<bool>(kwargs["enabled"]); p_enabled = &enabled_val; }

        float mass_val = 0.0f; const float* p_mass = nullptr;
        if (kwargs.contains("mass")) { mass_val = py::cast<float>(kwargs["mass"]); p_mass = &mass_val; }

        float fric_val = 0.0f; const float* p_fric = nullptr;
        if (kwargs.contains("friction")) { fric_val = py::cast<float>(kwargs["friction"]); p_fric = &fric_val; }

        float rest_val = 0.0f; const float* p_rest = nullptr;
        if (kwargs.contains("restitution")) { rest_val = py::cast<float>(kwargs["restitution"]); p_rest = &rest_val; }

        float ldamp_val = 0.0f; const float* p_ldamp = nullptr;
        if (kwargs.contains("linear_damping")) { ldamp_val = py::cast<float>(kwargs["linear_damping"]); p_ldamp = &ldamp_val; }

        float adamp_val = 0.0f; const float* p_adamp = nullptr;
        if (kwargs.contains("angular_damping")) { adamp_val = py::cast<float>(kwargs["angular_damping"]); p_adamp = &adamp_val; }

        float gscale_val = 0.0f; const float* p_gscale = nullptr;
        if (kwargs.contains("gravity_scale")) { gscale_val = py::cast<float>(kwargs["gravity_scale"]); p_gscale = &gscale_val; }

        float sstiff_val = 0.0f; const float* p_sstiff = nullptr;
        if (kwargs.contains("soft_stiffness")) { sstiff_val = py::cast<float>(kwargs["soft_stiffness"]); p_sstiff = &sstiff_val; }

        float spress_val = 0.0f; const float* p_spress = nullptr;
        if (kwargs.contains("soft_pressure")) { spress_val = py::cast<float>(kwargs["soft_pressure"]); p_spress = &spress_val; }

        float sdamp_val = 0.0f; const float* p_sdamp = nullptr;
        if (kwargs.contains("soft_damping")) { sdamp_val = py::cast<float>(kwargs["soft_damping"]); p_sdamp = &sdamp_val; }

        std::string wb_val; const std::string* p_wb = nullptr;
        if (kwargs.contains("render_writeback")) { wb_val = py::cast<std::string>(kwargs["render_writeback"]); p_wb = &wb_val; }

        requireResult(rtapi::updatePhysicsBody(object_name, p_kind, p_motion, p_shape, p_enabled,
                                                 p_mass, p_fric, p_rest, p_ldamp, p_adamp,
                                                 p_gscale, p_sstiff, p_spress, p_sdamp, p_wb));
    }, py::arg("object_name"));

    physics.def("reset", []() {
        requireResult(rtapi::resetPhysicsSimulation());
    });

    // ★★★★ Advances the solver AND the playhead. It used to move only the
    // solver, so the frame loop found a rigid state that disagreed with the
    // displayed frame and reset it to rest - erasing every step while this
    // call returned success.
    physics.def("step", [](float dt) {
        requireResult(rtapi::stepPhysicsSimulation(dt));
    }, py::arg("dt") = 0.0166667f,
       "Advance the physics solver by dt and move the playhead with it. Claims "
       "the timeline until the user scrubs, plays or stops; check "
       "rt.sim.control_state()['epoch'] around a measurement to find out "
       "whether that happened.");

    // rt.sim - control state shared by every solver.
    py::module_ sim = module.def_submodule(
        "sim", "Simulation control state: who is driving the solvers.");
    rtpy::registerSimulationAuthoringBindings(sim);
    sim.def("control_state", []() -> py::dict {
        rtapi::SimControlStateInfo info;
        requireResult(rtapi::getSimControlState(info));
        py::dict d;
        d["epoch"] = info.epoch;
        d["driver"] = info.driver;
        d["script_driving"] = info.script_driving;
        d["script_sim_seconds"] = info.script_sim_seconds;
        d["frame"] = info.frame;
        d["playing"] = info.playing;
        // ★★★★ Fluid domains the most recent auto-reset wiped and did not
        // refill (one-shot fluid.seed(), no reseed recipe) -- see
        // docs/dev/NEXT_BUILD_CHECKS.md §A1. Usually empty.
        d["dropped_seeds"] = info.dropped_seeds;
        if (info.last_rewind_valid) {
            py::dict r;
            r["frame"] = info.last_rewind_frame;
            r["first_changed_part"] = info.last_rewind_part;
            r["absorbed"] = info.last_rewind_absorbed;
            r["fluid_affected"] = info.last_rewind_fluid_affected;
            d["last_rewind"] = r;
        } else {
            d["last_rewind"] = py::none();
        }
        py::list history;
        for (const auto& r : info.rewind_history) {
            py::dict e;
            e["frame"] = r.frame;
            e["first_changed_part"] = r.first_changed_part;
            e["absorbed"] = r.absorbed;
            e["fluid_affected"] = r.fluid_affected;
            history.append(e);
        }
        d["rewind_history"] = history;
        return d;
    },
    "Who last moved the solvers, and an epoch that changes whenever anything "
    "did. Read it before and after a measurement: if the epoch moved, the "
    "solvers were re-posed under you and the numbers are not a physics "
    "result. Without this a reverted pose and a body that never moved read "
    "exactly the same. 'dropped_seeds' names any fluid domain whose one-shot "
    "seed the most recent auto-reset wiped without refilling.");

    // ★★★ One mover for gas AND fluid: they share SimulationGridDomainDesc, so
    //   two per-type functions would be two bodies that must not diverge. It
    //   lives on the EXISTING `sim` submodule rather than a second one of the
    //   same name -- `sim.` is already the namespace for grid-domain verbs that
    //   belong to neither solver, which is exactly what this is.
    sim.def("move_domain", [](const std::string& domain, const py::object& delta) {
        rtapi::SimulationDomainMoveResult r;
        requireResult(rtapi::moveSimulationDomain(domain, vec3FromPython(delta), r));
        py::dict d;
        d["sources_carried"] = r.sources_carried;
        d["center"]          = vec3ToPython(r.center);
        d["bounds_min"]      = vec3ToPython(r.bounds_min);
        d["bounds_max"]      = vec3ToPython(r.bounds_max);
        return d;
    }, py::arg("domain"), py::arg("delta"),
       "Translate a gas/fluid domain and carry its unparented flow sources with "
       "it. Read 'sources_carried': 0 on a domain that visibly owns emitters "
       "means they are PARENTED, and those follow their parent object.");

    physics.def("set_gravity", [](const py::handle& gravity) {
        requireResult(rtapi::setPhysicsGravity(vec3FromPython(gravity)));
    }, py::arg("gravity") = py::make_tuple(0.0f, -9.81f, 0.0f));

    physics.def("get_gravity", []() -> py::tuple {
        Vec3 g(0, -9.81f, 0);
        requireResult(rtapi::getPhysicsGravity(g));
        return vec3ToPython(g);
    });

    // ── Force fields (Faz 5.6a) ─────────────────────────────────────────
    // One field drives gas + particles + cloth + rigid bodies + APIC liquid.
    // The facade takes a whole struct; set_param turns kwargs into a partial
    // edit by reading the field first and writing back only what changed.
    py::module_ forcefield = module.def_submodule(
        "forcefield", "Universal force fields shared by every simulation family");

    auto forceFieldToDict = [](const rtapi::ForceFieldInfo& info) -> py::dict {
        py::dict d;
        d["id"] = info.id;
        d["name"] = info.name;
        d["type"] = info.type;
        d["shape"] = info.shape;
        d["falloff"] = info.falloff;
        d["enabled"] = info.enabled;
        d["visible"] = info.visible;
        d["position"] = vec3ToPython(info.position);
        d["rotation"] = vec3ToPython(info.rotation);
        d["scale"] = vec3ToPython(info.scale);
        d["direction"] = vec3ToPython(info.direction);
        d["axis"] = vec3ToPython(info.axis);
        d["strength"] = info.strength;
        d["falloff_radius"] = info.falloff_radius;
        d["inner_radius"] = info.inner_radius;
        d["use_noise"] = info.use_noise;
        d["noise_octaves"] = info.noise_octaves;
        d["noise_seed"] = info.noise_seed;
        d["noise_frequency"] = info.noise_frequency;
        d["noise_lacunarity"] = info.noise_lacunarity;
        d["noise_persistence"] = info.noise_persistence;
        d["noise_amplitude"] = info.noise_amplitude;
        d["noise_speed"] = info.noise_speed;
        d["inward_force"] = info.inward_force;
        d["upward_force"] = info.upward_force;
        d["linear_drag"] = info.linear_drag;
        d["quadratic_drag"] = info.quadratic_drag;
        d["thermal_delta_kelvin"] = info.thermal_delta_kelvin;
        d["thermal_rate_per_s"] = info.thermal_rate_per_s;
        d["fluid_surface_drag"] = info.fluid_surface_drag;
        d["fluid_drag_coupling"] = info.fluid_drag_coupling;
        d["fluid_surface_depth"] = info.fluid_surface_depth;
        d["fluid_curl_detail"] = info.fluid_curl_detail;
        d["start_frame"] = info.start_frame;
        d["end_frame"] = info.end_frame;
        d["phase"] = info.phase;
        d["affects_gas"] = info.affects_gas;
        d["affects_particles"] = info.affects_particles;
        d["affects_cloth"] = info.affects_cloth;
        d["affects_rigidbody"] = info.affects_rigidbody;
        d["affects_fluid"] = info.affects_fluid;
        return d;
    };

    forcefield.def("types", []() { return rtapi::forceFieldTypes(); });

    forcefield.def("list", [forceFieldToDict]() -> py::list {
        py::list out;
        for (const rtapi::ForceFieldInfo& info : rtapi::listForceFields())
            out.append(forceFieldToDict(info));
        return out;
    });

    forcefield.def("get", [forceFieldToDict](const std::string& field) {
        rtapi::ForceFieldInfo info;
        requireResult(rtapi::getForceField(field, info));
        return forceFieldToDict(info);
    }, py::arg("field"));

    forcefield.def("create", [forceFieldToDict](const std::string& type, const std::string& name) {
        rtapi::ForceFieldInfo info;
        requireResult(rtapi::createForceField(type, name, info));
        return forceFieldToDict(info);
    }, py::arg("type") = "wind", py::arg("name") = "");

    forcefield.def("remove", [](const std::string& field) {
        requireResult(rtapi::removeForceField(field));
    }, py::arg("field"));

    forcefield.def("set_param", [](const std::string& field, const py::kwargs& kwargs) {
        rtapi::ForceFieldInfo info;
        requireResult(rtapi::getForceField(field, info));
        auto str = [&](const char* key, std::string& target) {
            if (kwargs.contains(key)) target = py::cast<std::string>(kwargs[key]);
        };
        auto flt = [&](const char* key, float& target) {
            if (kwargs.contains(key)) target = py::cast<float>(kwargs[key]);
        };
        auto integer = [&](const char* key, int& target) {
            if (kwargs.contains(key)) target = py::cast<int>(kwargs[key]);
        };
        auto boolean = [&](const char* key, bool& target) {
            if (kwargs.contains(key)) target = py::cast<bool>(kwargs[key]);
        };
        auto vector = [&](const char* key, Vec3& target) {
            if (kwargs.contains(key)) target = vec3FromPython(kwargs[key]);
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
        requireResult(rtapi::updateForceField(field, info));
    }, py::arg("field"));

    forcefield.def("evaluate", [](const py::handle& position, float time,
                                  const py::handle& velocity) -> py::tuple {
        Vec3 force;
        requireResult(rtapi::evaluateForceFields(vec3FromPython(position), time,
                                                 vec3FromPython(velocity), force));
        return vec3ToPython(force);
    }, py::arg("position"), py::arg("time") = 0.0f,
       py::arg("velocity") = py::make_tuple(0.0f, 0.0f, 0.0f));

    // rt.particle lives in RtPythonParticle.cpp (particle roadmap Phase 1).
    rtpy::registerParticleBindings(module);

    // ── Fluid & Gas Simulation Engine (Faz 5.3b) ────────────────────────
    py::module_ fluid = module.def_submodule("fluid", "APIC liquid & fluid domain simulation");
    rtpy::registerDomainWallBindings(fluid);
    rtpy::registerMatterSeedSources(fluid);
    registerSubstanceSplatGeometry(fluid);
    rtpy::registerPhaseGridBindings(fluid);
    rtpy::registerMatterLaneBindings(fluid);
    rtpy::registerMatterModelBindings(fluid);
    rtpy::registerDomainVisualBindings(fluid);
    auto py_create_domain = [](const std::string& name, const py::tuple& domain_min, const py::tuple& domain_max, float voxel_size, const std::string& type) -> py::dict {
        Vec3 dmin = vec3FromPython(domain_min);
        Vec3 dmax = vec3FromPython(domain_max);
        rtapi::FluidDomainInfo info;
        requireResult(rtapi::createFluidDomain(name, dmin, dmax, voxel_size, type, info));
        py::dict d;
        d["id"] = info.id;
        d["name"] = info.name;
        d["type"] = info.type;
        d["phases"] = info.phases;
        d["domain_min"] = vec3ToPython(info.domain_min);
        d["domain_max"] = vec3ToPython(info.domain_max);
        d["voxel_size"] = info.voxel_size;
        d["particle_count"] = info.particle_count;
        d["fluid_model_particles"] = info.fluid_model_particles;
        d["granular_model_particles"] = info.granular_model_particles;
        d["elastic_model_particles"] = info.elastic_model_particles;
        d["unresolved_model_particles"] = info.unresolved_model_particles;
        d["active_density_cells"] = info.active_density_cells;
        d["max_density"] = info.max_density;
        d["gas_phase_mass_kg"] = info.gas_phase_mass_kg;
        d["gas_phase_energy_j"] = info.gas_phase_energy_j;
        d["gas_phase_active_cells"] = info.gas_phase_active_cells;
        d["gas_condensate_kg"] = info.gas_condensate_kg;
        d["gas_condensate_cells"] = info.gas_condensate_cells;
        d["gas_condensate_mean_kg_m3"] = info.gas_condensate_mean_kg_m3;
        d["saturation_measured"] = info.saturation_measured;
        d["condensable_substance"] = info.condensable_substance;
        d["fog_condensed_kg"] = info.fog_condensed_kg;
        d["fog_evaporated_kg"] = info.fog_evaporated_kg;
        d["fog_latent_to_air_j"] = info.fog_latent_to_air_j;
        d["rained_kg"] = info.rained_kg;
        d["emission_withheld_kg_step"] = info.emission_withheld_kg_step;
        d["emission_withheld_kg_total"] = info.emission_withheld_kg_total;
        d["rain_parcels"] = info.rain_parcels;
        d["fog_autoconverted_kg"] = info.fog_autoconverted_kg;
        d["rain_absorbed_kg"] = info.rain_absorbed_kg;
        d["gas_rain_kg"] = info.gas_rain_kg;
        d["gas_rain_cells"] = info.gas_rain_cells;
        d["gas_foreign_kg"] = info.gas_foreign_kg;
        d["gas_foreign_cells"] = info.gas_foreign_cells;
        d["gas_rain_centroid"] = vec3ToPython(info.gas_rain_centroid);
        d["gas_phase_mass_centroid"] = vec3ToPython(info.gas_phase_mass_centroid);
        d["live_state"] = info.live_state;
        d["render_mode"] = info.render_mode;
        d["backend"] = info.backend;
        d["boundary"] = info.boundary;
        d["default_substance"] = info.default_substance;
        d["kinematic_viscosity"] = info.kinematic_viscosity;
        d["viscosity_sweeps"] = info.viscosity_sweeps;
        d["viscosity_wall_slip"] = info.viscosity_wall_slip;
        d["liquid_physics_substance"] = info.liquid_physics_substance;
        d["granular_enabled"] = info.granular_enabled;
        d["granular_friction_angle"] = info.granular_friction_angle_degrees;
        d["granular_cohesion"] = info.granular_cohesion;
        d["granular_dilatancy"] = info.granular_dilatancy_degrees;
        d["granular_young_modulus"] = info.granular_young_modulus;
        d["granular_poisson_ratio"] = info.granular_poisson_ratio;
        d["granular_tensile_cutoff"] = info.granular_tensile_cutoff;
        d["granular_hardening"] = info.granular_hardening;
        d["granular_compaction_hardening"] = info.granular_compaction_hardening;
        d["granular_compaction_limit"] = info.granular_compaction_limit;
        d["granular_fracture_strain"] = info.granular_fracture_strain;
        d["granular_damage_rate"] = info.granular_damage_rate;
        d["granular_healing_rate"] = info.granular_healing_rate;
        d["granular_rebonding"] = info.granular_rebonding;
        d["granular_snow_plasticity"] = info.granular_snow_plasticity;
        d["granular_snow_critical_compression"] = info.granular_snow_critical_compression;
        d["granular_snow_critical_stretch"] = info.granular_snow_critical_stretch;
        d["granular_snow_hardening"] = info.granular_snow_hardening;
        d["granular_snow_max_hardening"] = info.granular_snow_max_hardening;
        d["granular_snow_min_hardening"] = info.granular_snow_min_hardening;
        d["granular_snow_heterogeneity"] = info.granular_snow_heterogeneity;
        d["granular_snow_clump_size"] = info.granular_snow_clump_size;
        d["granular_density"] = info.granular_density;
        d["granular_predicted_substeps"] = info.granular_predicted_substeps;
        d["granular_wave_speed_m_s"] = info.granular_wave_speed_m_s;
        d["granular_sizing_young_modulus"] = info.granular_sizing_young_modulus;
        d["granular_frame_dt"] = info.granular_frame_dt;
        d["granular_max_solver_substeps"] = info.granular_max_solver_substeps;
        d["granular_softening_temperature"] = info.granular_softening_temperature;
        d["granular_softening_range"] = info.granular_softening_range;
        d["granular_residual_strength"] = info.granular_residual_strength;
        d["granular_tack_peak"] = info.granular_tack_peak;
        d["granular_thermal_conductivity"] = info.granular_thermal_conductivity;
        d["surface_resolution_multiplier"] = info.surface_resolution_multiplier;
        d["kernel_radius_voxels"] = info.kernel_radius_voxels;
        d["particle_radius_voxels"] = info.particle_radius_voxels;
        d["narrow_band_voxels"] = info.narrow_band_voxels;
        d["smoothing_iterations"] = info.smoothing_iterations;
        d["anisotropy_enabled"] = info.anisotropy_enabled;
        d["anisotropy_radius_voxels"] = info.anisotropy_radius_voxels;
        d["anisotropy_max_stretch"] = info.anisotropy_max_stretch;
        d["anisotropy_neighbor_min"] = info.anisotropy_neighbor_min;
        d["position_smoothing"] = info.position_smoothing;
        d["surface_measured"] = info.surface_measured;
        d["surface_voxel"] = info.surface_voxel;
        d["surface_build_ms"] = info.surface_build_ms;
        d["surface_bin_ms"] = info.surface_bin_ms;
        d["surface_anisotropy_ms"] = info.surface_anisotropy_ms;
        d["surface_schedule_ms"] = info.surface_schedule_ms;
        d["surface_gather_ms"] = info.surface_gather_ms;
        d["surface_smooth_ms"] = info.surface_smooth_ms;
        d["surface_active_cells"] = info.surface_active_cells;
        d["surface_gpu"] = info.surface_gpu;
        d["surface_route"] = info.surface_route;
        d["surface_gpu_status"] = info.surface_gpu_status;
        d["surface_upload_bytes"] = info.surface_upload_bytes;
        d["surface_download_bytes"] = info.surface_download_bytes;
        d["surface_work_cells"] = info.surface_work_cells;
        d["surface_bin_cells"] = info.surface_bin_cells;
        d["thermal_liquid_enabled"] = info.thermal_liquid_enabled;
        d["fog_autoconversion_kg_m3"] = info.fog_autoconversion_kg_m3;
        d["fog_autoconversion_rate"] = info.fog_autoconversion_rate;
        d["fog_ceiling_kg_m3"] = info.fog_ceiling_kg_m3;
        d["thermal_ambient_kelvin"] = info.thermal_ambient_kelvin;
        d["thermal_measured"] = info.thermal_measured;
        d["thermal_frozen_particles"] = info.thermal_frozen_particles;
        d["thermal_froze_this_frame"] = info.thermal_froze_this_frame;
        d["thermal_melted_this_frame"] = info.thermal_melted_this_frame;
        d["thermal_cold_unsupported"] = info.thermal_cold_unsupported;
        d["thermal_mushy_particles"] = info.thermal_mushy_particles;
        d["thermal_fusion_released_j"] = info.thermal_fusion_released_j;
        d["thermal_fusion_absorbed_j"] = info.thermal_fusion_absorbed_j;
        d["thermal_air_cooled_particles"] = info.thermal_air_cooled_particles;
        d["thermal_field_heated_particles"] = info.thermal_field_heated_particles;
        d["thermal_convecting_particles"] = info.thermal_convecting_particles;
        d["thermal_conducting_cells"] = info.thermal_conducting_cells;
        d["thermal_gas_exchange_particles"] = info.thermal_gas_exchange_particles;
        d["thermal_heat_to_gas_j"] = info.thermal_heat_to_gas_j;
        d["thermal_evaporated_kg"] = info.thermal_evaporated_kg;
        d["thermal_condensed_kg"] = info.thermal_condensed_kg;
        d["thermal_condensation_splits"] = info.thermal_condensation_splits;
        d["thermal_solid_contact_particles"] = info.thermal_solid_contact_particles;
        d["thermal_heat_to_solid_j"] = info.thermal_heat_to_solid_j;
        d["thermal_heat_to_ambient_j"] = info.thermal_heat_to_ambient_j;
        d["settle_on_seed"] = info.settle_on_seed;
        d["settle_max_steps"] = info.settle_max_steps;
        d["settle_displacement_m"] = info.settle_displacement_m;
        d["settle_pending"] = info.settle_pending;
        d["settle_ran"] = info.settle_ran;
        d["settle_converged"] = info.settle_converged;
        d["settle_plateau"] = info.settle_plateau;
        d["settle_steps"] = info.settle_steps;
        d["settle_particles"] = info.settle_particles;
        d["settle_first_p95_m"] = info.settle_first_p95_m;
        d["settle_residual_p95_m"] = info.settle_residual_p95_m;
        d["settle_ms"] = info.settle_ms;
        d["live_max_speed_m_s"] = info.live_max_speed_m_s;
        d["live_mean_speed_m_s"] = info.live_mean_speed_m_s;
        d["live_motion_samples"] = info.live_motion_samples;
        d["live_motion_mean_m"] = info.live_motion_mean_m;
        d["live_motion_p95_m"] = info.live_motion_p95_m;
        d["live_motion_max_m"] = info.live_motion_max_m;
        d["pressure_iterations"] = info.pressure_iterations;
        d["pressure_iterations_grid_scaled"] = info.pressure_iterations_grid_scaled;
        d["pressure_relative_residual"] = info.pressure_relative_residual;
        d["pressure_cg_iterations"] = info.pressure_cg_iterations;
        d["pressure_cg_max_iterations"] = info.pressure_cg_max_iterations;
        d["pressure_cg_final_relative_residual"] = info.pressure_cg_final_relative_residual;
        d["pressure_cg_multigrid"] = info.pressure_cg_multigrid;
        d["seed_mode"] = info.seed_mode;
        d["seed_mesh_object"] = info.seed_mesh_object;
        d["seed_error"] = info.seed_error;
        d["seed_min"] = vec3ToPython(info.seed_min);
        d["seed_max"] = vec3ToPython(info.seed_max);
        d["seed_particles_per_cell"] = info.seed_particles_per_cell;
        d["seed_grain_saturation"] = info.seed_grain_saturation;
        d["seed_fill_level"] = info.seed_fill_level;
        d["seed_ran"] = info.seed_ran;
        d["seed_truncated"] = info.seed_truncated;
        d["seed_requested_particles"] = info.seed_requested_particles;
        d["seed_emitted_particles"] = info.seed_emitted_particles;
        d["seed_top_y"] = info.seed_top_y;
        d["seed_region_top_y"] = info.seed_region_top_y;
        d["thermal_contact_shell_kelvin"] = info.thermal_contact_shell_kelvin;
        d["thermal_contact_parcel_kelvin"] = info.thermal_contact_parcel_kelvin;
        d["thermal_contact_shell_cells"] = info.thermal_contact_shell_cells;
        d["thermal_grain_measured"] = info.thermal_grain_measured;
        d["thermal_grain_count"] = info.thermal_grain_count;
        d["thermal_grain_wetted"] = info.thermal_grain_wetted;
        d["thermal_grain_min_kelvin"] = info.thermal_grain_min_kelvin;
        d["thermal_grain_mean_kelvin"] = info.thermal_grain_mean_kelvin;
        d["thermal_grain_max_kelvin"] = info.thermal_grain_max_kelvin;
        d["thermal_grain_heat_to_liquid_j"] = info.thermal_grain_heat_to_liquid_j;
        d["thermal_in_cell_mixed_cells"] = info.thermal_in_cell_mixed_cells;
        d["thermal_in_cell_heat_j"] = info.thermal_in_cell_heat_j;
        d["thermal_grain_heat_to_gas_j"] = info.thermal_grain_heat_to_gas_j;
        d["thermal_grain_heat_to_walls_j"] = info.thermal_grain_heat_to_walls_j;
        d["thermal_grain_energy_residual_j"] = info.thermal_grain_energy_residual_j;
        d["thermal_grain_ms"] = info.thermal_grain_ms;
        d["thermal_grain_air_humid"] = info.thermal_grain_air_humid;
        d["thermal_contact_cooled_particles"] = info.thermal_contact_cooled_particles;
        d["thermal_min_kelvin"] = info.thermal_min_kelvin;
        d["thermal_mean_kelvin"] = info.thermal_mean_kelvin;
        d["thermal_max_kelvin"] = info.thermal_max_kelvin;
        d["thermal_viscosity_field"] = info.thermal_viscosity_field;
        d["thermal_min_viscosity"] = info.thermal_min_viscosity;
        d["thermal_max_viscosity"] = info.thermal_max_viscosity;
        d["surface_grid_dim"] = py::make_tuple(info.surface_grid_dim[0], info.surface_grid_dim[1], info.surface_grid_dim[2]);
        d["granular_yielded"] = info.granular_yielded_particles;
        d["granular_detached"] = info.granular_detached_particles;
        d["granular_invalid"] = info.granular_invalid_particles;
        d["granular_sleeping"] = info.granular_sleeping_particles;
        d["granular_damaged"] = info.granular_damaged_particles;
        d["granular_damage_over_10"] = info.granular_damage_over_10_particles;
        d["granular_damage_over_50"] = info.granular_damage_over_50_particles;
        d["granular_damage_over_90"] = info.granular_damage_over_90_particles;
        d["granular_max_yield"] = info.granular_max_yield;
        d["granular_max_plastic"] = info.granular_max_plastic_increment;
        d["granular_max_accumulated_plastic"] = info.granular_max_accumulated_plastic;
        d["granular_mean_accumulated_plastic"] = info.granular_mean_accumulated_plastic;
        d["granular_max_fracture_history"] = info.granular_max_fracture_history;
        d["granular_mean_fracture_history"] = info.granular_mean_fracture_history;
        d["granular_max_damage"] = info.granular_max_damage;
        d["granular_mean_damage"] = info.granular_mean_damage;
        d["granular_requested_young_modulus"] = info.granular_requested_young_modulus;
        d["granular_effective_young_modulus"] = info.granular_effective_young_modulus;
        d["granular_required_substeps"] = info.granular_required_substeps;
        d["mpm_law"] = info.mpm_law;
        d["granular_solver_substeps"] = info.granular_solver_substeps;
        d["granular_stiffness_capped"] = info.granular_stiffness_capped;
        d["granular_wave_substeps"] = info.granular_wave_substeps;
        d["granular_strain_substeps"] = info.granular_strain_substeps;
        d["granular_strain_rate"] = info.granular_strain_rate;
        d["granular_strain_limited"] = info.granular_strain_limited_particles;
        d["granular_compaction_capped"] = info.granular_compaction_capped_particles;
        d["granular_hardening_capped"] = info.granular_hardening_capped_particles;
        d["granular_min_plastic_jacobian"] = info.granular_min_plastic_jacobian;
        d["granular_max_plastic_jacobian"] = info.granular_max_plastic_jacobian;
        d["granular_mean_plastic_jacobian"] = info.granular_mean_plastic_jacobian;
        d["granular_counted"] = info.granular_counted_particles;
        d["granular_material_measured"] = info.granular_material_measured;
        d["granular_min_softening"] = info.granular_min_softening;
        d["granular_softened"] = info.granular_softened_particles;
        d["granular_overburden_pressure"] = info.granular_overburden_pressure;
        d["granular_young_modulus_for_load"] = info.granular_young_modulus_for_load;
        d["granular_stiffness_below_load"] = info.granular_stiffness_below_load;
        d["surface_material"] = info.surface_material;
        d["splat_material"] = info.splat_material;
        d["splat_geometry"] = info.splat_geometry;
        d["splat_geometry_source"] = info.splat_geometry_source;
        d["splat_subdivisions"] = info.splat_subdivisions;
        d["splat_triangles"] = info.splat_triangles;
        d["splat_radius_factor"] = info.splat_radius_factor;
        d["splat_size_multiplier"] = info.splat_size_multiplier;
        d["virtual_grains_requested"] = info.virtual_grains_requested;
        d["virtual_grains_effective"] = info.virtual_grains_effective;
        d["primary_visual_children"] = info.primary_visual_children;
        d["whitewater_visual_children"] = info.whitewater_visual_children;
        d["granular_physical_carriers"] =
            info.granular_physical_carriers;
        d["virtual_grain_count"] = info.virtual_grain_count;
        d["virtual_grain_budget"] = info.virtual_grain_budget;
        d["virtual_grain_rt_estimated_bytes"] =
            info.virtual_grain_rt_estimated_bytes;
        d["grain_size_variation"] = info.grain_size_variation;
        d["grain_mesh_near"] = grainMeshNearDict(info);
        d["fog_spread_voxels"] = info.fog_spread_voxels;
        d["fog_erosion_strength"] = info.fog_erosion_strength;
        d["fog_erosion_size"] = info.fog_erosion_size;
        d["fog_erosion_detail"] = info.fog_erosion_detail;
        d["fog_erosion_seed"] = info.fog_erosion_seed;
        d["fog_erosion_depth"] = info.fog_erosion_depth;
        d["fog_resolution_multiplier"] = info.fog_resolution_multiplier;
        d["particle_kelvin_measured"] = info.particle_kelvin_measured;
        d["particle_min_kelvin"] = info.particle_min_kelvin;
        d["particle_max_kelvin"] = info.particle_max_kelvin;
        d["surface_offset_voxels"] = info.surface_offset_voxels;
        // Porosity was readable over IPC but not from Python — a script could
        // set it and never read it back. Closed here rather than in a separate
        // pass: the file was already open for the coordinate fields below.
        d["pore_amount"] = info.pore_amount;
        d["pore_scale"] = info.pore_scale;
        d["pore_detail"] = info.pore_detail;
        d["coord_space"] = info.coord_space == 1 ? "domain"
                         : info.coord_space == 2 ? "world" : "material";
        d["uvw_available"] = info.uvw_available;
        d["uvw_dim"] = py::make_tuple(info.uvw_dim[0], info.uvw_dim[1], info.uvw_dim[2]);
        d["uvw_origin"] = py::make_tuple(info.uvw_origin[0], info.uvw_origin[1],
                                         info.uvw_origin[2]);
        d["uvw_voxel"] = info.uvw_voxel;
        d["uvw_refresh_period"] = info.uvw_refresh_period;
        {
            py::list subs;
            for (const auto& s : info.substances) {
                py::dict e;
                e["name"] = s.name; e["tag"] = s.tag; e["particles"] = s.particles;
                subs.append(e);
            }
            d["substances"] = subs;
            py::list binds;
            for (const auto& b : info.substance_materials) {
                py::dict e;
                e["substance"] = b.substance; e["material_id"] = b.material_id;
                e["material"] = b.material; e["representation"] = b.representation;
                // "inherit" already resolved against the domain mode: what is
                // actually DRAWN. Assert on this, not on the authored value.
                e["effective_representation"] = b.effective_representation;
                // As authored: a negative viscosity is the inherit sentinel.
                e["kinematic_viscosity"] = b.kinematic_viscosity;
                e["miscibility"] = b.miscibility;
                // State of matter, a separate axis from representation.
                e["phase"] = b.phase;
                binds.append(e);
            }
            d["substance_materials"] = binds;
            py::list views;
            for (const auto& v : info.views) {
                py::dict e;
                e["view"] = v.view;
                py::list names;
                for (const auto& n : v.substances) names.append(n);
                e["substances"] = names;
                e["untagged"] = v.untagged;
                e["live"] = v.live;
                e["vdb_id"] = v.vdb_id;
                py::list lbls;
                for (const auto& l : v.labels) lbls.append(l);
                e["labels"] = lbls;
                e["particles"] = v.particles;
                e["whitewater"] = v.whitewater;
                views.append(e);
            }
            d["views"] = views;
            d["views_measured"] = info.views_measured;
            {
                py::dict routes;
                for (const auto& kv : info.label_routes) routes[py::str(kv.first)] = kv.second;
                d["label_routes"] = routes;
            }
            d["hidden_particles"] = info.hidden_particles;
            d["max_particles"] = info.max_particles;
            d["max_auto_resolution"] = info.max_auto_resolution;
            d["particle_labels"] = fluidLabelsToPython(info.particle_labels);
        }
        d["uvw_drift"] = info.uvw_drift;
        // Measured on the last simulated step (see FluidDomainInfo).
        d["solid_phase_particles"] = info.solid_phase_particles;
        d["solid_phase_cells"] = info.solid_phase_cells;
        d["sealed_pockets"] = info.sealed_pockets;
        d["sealed_pocket_cells"] = info.sealed_pocket_cells;
        d["sealed_pockets_measured"] = info.sealed_pockets_measured;
        d["interior_fluid_cells"] = info.interior_fluid_cells;
        d["reseed_added_particles"] = info.reseed_added_particles;
        d["reseed_removed_particles"] = info.reseed_removed_particles;
        d["solid_phase"] = info.solid_phase_enabled;
        d["solid_phase_fill"] = info.solid_phase_fill;
        d["uvw_particles"] = info.uvw_particles;
        d["enabled"] = info.enabled;
        d["visible"] = info.visible;
        return d;
    };

    fluid.def("create_domain", py_create_domain, py::arg("name") = "Fluid", py::arg("domain_min") = py::make_tuple(-1.0f, 0.0f, -1.0f),
       py::arg("domain_max") = py::make_tuple(1.0f, 2.0f, 1.0f), py::arg("voxel_size") = 0.05f, py::arg("type") = "fluid");

    py::module_ gas = module.def_submodule("gas", "Smoke & gas grid domain simulation");
    gas.def("create_domain", [py_create_domain](const std::string& name, const py::tuple& domain_min, const py::tuple& domain_max, float voxel_size) {
        return py_create_domain(name, domain_min, domain_max, voxel_size, "gas");
    }, py::arg("name") = "GasDomain", py::arg("domain_min") = py::make_tuple(-1.0f, 0.0f, -1.0f),
       py::arg("domain_max") = py::make_tuple(1.0f, 2.0f, 1.0f), py::arg("voxel_size") = 0.05f);

    fluid.def("remove_domain", [](const std::string& domain) {
        requireResult(rtapi::removeFluidDomain(domain));
    }, py::arg("domain"));

    // Enumerates liquid AND gas domains — a script that only knows the names it
    // authored itself cannot tear down what a UI preset created.
    fluid.def("list_domains", []() -> py::list {
        std::vector<rtapi::FluidDomainInfo> domains;
        requireResult(rtapi::listFluidDomains(domains));
        py::list out;
        for (const auto& info : domains) {
            py::dict d;
            d["id"] = info.id;
            d["name"] = info.name;
            d["type"] = info.type;
            d["phases"] = info.phases;
            d["domain_min"] = vec3ToPython(info.domain_min);
            d["domain_max"] = vec3ToPython(info.domain_max);
            d["voxel_size"] = info.voxel_size;
            d["particle_count"] = info.particle_count;
            d["fluid_model_particles"] = info.fluid_model_particles;
            d["granular_model_particles"] = info.granular_model_particles;
            d["elastic_model_particles"] = info.elastic_model_particles;
            d["unresolved_model_particles"] = info.unresolved_model_particles;
            d["active_density_cells"] = info.active_density_cells;
            d["max_density"] = info.max_density;
            d["gas_phase_mass_kg"] = info.gas_phase_mass_kg;
            d["gas_phase_energy_j"] = info.gas_phase_energy_j;
            d["gas_phase_active_cells"] = info.gas_phase_active_cells;
            d["gas_condensate_kg"] = info.gas_condensate_kg;
            d["gas_condensate_cells"] = info.gas_condensate_cells;
            d["gas_condensate_mean_kg_m3"] = info.gas_condensate_mean_kg_m3;
            d["saturation_measured"] = info.saturation_measured;
            d["condensable_substance"] = info.condensable_substance;
            d["fog_condensed_kg"] = info.fog_condensed_kg;
            d["fog_evaporated_kg"] = info.fog_evaporated_kg;
            d["fog_latent_to_air_j"] = info.fog_latent_to_air_j;
            d["rained_kg"] = info.rained_kg;
        d["emission_withheld_kg_step"] = info.emission_withheld_kg_step;
        d["emission_withheld_kg_total"] = info.emission_withheld_kg_total;
            d["rain_parcels"] = info.rain_parcels;
            d["fog_autoconverted_kg"] = info.fog_autoconverted_kg;
            d["rain_absorbed_kg"] = info.rain_absorbed_kg;
            d["gas_rain_kg"] = info.gas_rain_kg;
            d["gas_rain_cells"] = info.gas_rain_cells;
            d["gas_foreign_kg"] = info.gas_foreign_kg;
            d["gas_foreign_cells"] = info.gas_foreign_cells;
            d["gas_rain_centroid"] = vec3ToPython(info.gas_rain_centroid);
            d["gas_phase_mass_centroid"] = vec3ToPython(info.gas_phase_mass_centroid);
            d["live_state"] = info.live_state;
            d["render_mode"] = info.render_mode;
            d["backend"] = info.backend;
            d["boundary"] = info.boundary;
            d["default_substance"] = info.default_substance;
            d["kinematic_viscosity"] = info.kinematic_viscosity;
            d["viscosity_sweeps"] = info.viscosity_sweeps;
            d["viscosity_wall_slip"] = info.viscosity_wall_slip;
        d["liquid_physics_substance"] = info.liquid_physics_substance;
            d["granular_enabled"] = info.granular_enabled;
            d["granular_friction_angle"] = info.granular_friction_angle_degrees;
            d["granular_cohesion"] = info.granular_cohesion;
            d["granular_dilatancy"] = info.granular_dilatancy_degrees;
            d["granular_young_modulus"] = info.granular_young_modulus;
            d["granular_poisson_ratio"] = info.granular_poisson_ratio;
            d["granular_tensile_cutoff"] = info.granular_tensile_cutoff;
            d["granular_hardening"] = info.granular_hardening;
            d["granular_compaction_hardening"] = info.granular_compaction_hardening;
            d["granular_compaction_limit"] = info.granular_compaction_limit;
            d["granular_fracture_strain"] = info.granular_fracture_strain;
            d["granular_damage_rate"] = info.granular_damage_rate;
            d["granular_healing_rate"] = info.granular_healing_rate;
            d["granular_rebonding"] = info.granular_rebonding;
            d["granular_snow_plasticity"] = info.granular_snow_plasticity;
            d["granular_snow_critical_compression"] = info.granular_snow_critical_compression;
            d["granular_snow_critical_stretch"] = info.granular_snow_critical_stretch;
            d["granular_snow_hardening"] = info.granular_snow_hardening;
            d["granular_snow_max_hardening"] = info.granular_snow_max_hardening;
            d["granular_snow_min_hardening"] = info.granular_snow_min_hardening;
            d["granular_snow_heterogeneity"] = info.granular_snow_heterogeneity;
            d["granular_snow_clump_size"] = info.granular_snow_clump_size;
            d["granular_density"] = info.granular_density;
            d["granular_predicted_substeps"] = info.granular_predicted_substeps;
            d["granular_wave_speed_m_s"] = info.granular_wave_speed_m_s;
            d["granular_sizing_young_modulus"] = info.granular_sizing_young_modulus;
            d["granular_frame_dt"] = info.granular_frame_dt;
            d["granular_max_solver_substeps"] = info.granular_max_solver_substeps;
        d["granular_softening_temperature"] = info.granular_softening_temperature;
        d["granular_softening_range"] = info.granular_softening_range;
        d["granular_residual_strength"] = info.granular_residual_strength;
        d["granular_tack_peak"] = info.granular_tack_peak;
        d["granular_thermal_conductivity"] = info.granular_thermal_conductivity;
        d["surface_resolution_multiplier"] = info.surface_resolution_multiplier;
        d["kernel_radius_voxels"] = info.kernel_radius_voxels;
        d["particle_radius_voxels"] = info.particle_radius_voxels;
        d["narrow_band_voxels"] = info.narrow_band_voxels;
        d["smoothing_iterations"] = info.smoothing_iterations;
        d["anisotropy_enabled"] = info.anisotropy_enabled;
        d["anisotropy_radius_voxels"] = info.anisotropy_radius_voxels;
        d["anisotropy_max_stretch"] = info.anisotropy_max_stretch;
        d["anisotropy_neighbor_min"] = info.anisotropy_neighbor_min;
        d["position_smoothing"] = info.position_smoothing;
        d["surface_measured"] = info.surface_measured;
        d["surface_voxel"] = info.surface_voxel;
        d["surface_build_ms"] = info.surface_build_ms;
        d["surface_bin_ms"] = info.surface_bin_ms;
        d["surface_anisotropy_ms"] = info.surface_anisotropy_ms;
        d["surface_schedule_ms"] = info.surface_schedule_ms;
        d["surface_gather_ms"] = info.surface_gather_ms;
        d["surface_smooth_ms"] = info.surface_smooth_ms;
        d["surface_active_cells"] = info.surface_active_cells;
        d["surface_gpu"] = info.surface_gpu;
        d["surface_route"] = info.surface_route;
        d["surface_gpu_status"] = info.surface_gpu_status;
        d["surface_upload_bytes"] = info.surface_upload_bytes;
        d["surface_download_bytes"] = info.surface_download_bytes;
        d["surface_work_cells"] = info.surface_work_cells;
        d["surface_bin_cells"] = info.surface_bin_cells;
        d["thermal_liquid_enabled"] = info.thermal_liquid_enabled;
        d["fog_autoconversion_kg_m3"] = info.fog_autoconversion_kg_m3;
        d["fog_autoconversion_rate"] = info.fog_autoconversion_rate;
        d["fog_ceiling_kg_m3"] = info.fog_ceiling_kg_m3;
        d["thermal_ambient_kelvin"] = info.thermal_ambient_kelvin;
        d["thermal_measured"] = info.thermal_measured;
        d["thermal_frozen_particles"] = info.thermal_frozen_particles;
        d["thermal_froze_this_frame"] = info.thermal_froze_this_frame;
        d["thermal_melted_this_frame"] = info.thermal_melted_this_frame;
        d["thermal_cold_unsupported"] = info.thermal_cold_unsupported;
        d["thermal_mushy_particles"] = info.thermal_mushy_particles;
        d["thermal_fusion_released_j"] = info.thermal_fusion_released_j;
        d["thermal_fusion_absorbed_j"] = info.thermal_fusion_absorbed_j;
        d["thermal_air_cooled_particles"] = info.thermal_air_cooled_particles;
        d["thermal_field_heated_particles"] = info.thermal_field_heated_particles;
        d["thermal_convecting_particles"] = info.thermal_convecting_particles;
        d["thermal_conducting_cells"] = info.thermal_conducting_cells;
        d["thermal_gas_exchange_particles"] = info.thermal_gas_exchange_particles;
        d["thermal_heat_to_gas_j"] = info.thermal_heat_to_gas_j;
        d["thermal_evaporated_kg"] = info.thermal_evaporated_kg;
        d["thermal_condensed_kg"] = info.thermal_condensed_kg;
        d["thermal_condensation_splits"] = info.thermal_condensation_splits;
        d["thermal_solid_contact_particles"] = info.thermal_solid_contact_particles;
        d["thermal_heat_to_solid_j"] = info.thermal_heat_to_solid_j;
        d["thermal_heat_to_ambient_j"] = info.thermal_heat_to_ambient_j;
        d["settle_on_seed"] = info.settle_on_seed;
        d["settle_max_steps"] = info.settle_max_steps;
        d["settle_displacement_m"] = info.settle_displacement_m;
        d["settle_pending"] = info.settle_pending;
        d["settle_ran"] = info.settle_ran;
        d["settle_converged"] = info.settle_converged;
        d["settle_plateau"] = info.settle_plateau;
        d["settle_steps"] = info.settle_steps;
        d["settle_particles"] = info.settle_particles;
        d["settle_first_p95_m"] = info.settle_first_p95_m;
        d["settle_residual_p95_m"] = info.settle_residual_p95_m;
        d["settle_ms"] = info.settle_ms;
        d["live_max_speed_m_s"] = info.live_max_speed_m_s;
        d["live_mean_speed_m_s"] = info.live_mean_speed_m_s;
        d["live_motion_samples"] = info.live_motion_samples;
        d["live_motion_mean_m"] = info.live_motion_mean_m;
        d["live_motion_p95_m"] = info.live_motion_p95_m;
        d["live_motion_max_m"] = info.live_motion_max_m;
        d["pressure_iterations"] = info.pressure_iterations;
        d["pressure_iterations_grid_scaled"] = info.pressure_iterations_grid_scaled;
        d["pressure_relative_residual"] = info.pressure_relative_residual;
        d["pressure_cg_iterations"] = info.pressure_cg_iterations;
        d["pressure_cg_max_iterations"] = info.pressure_cg_max_iterations;
        d["pressure_cg_final_relative_residual"] = info.pressure_cg_final_relative_residual;
        d["pressure_cg_multigrid"] = info.pressure_cg_multigrid;
        d["seed_mode"] = info.seed_mode;
        d["seed_mesh_object"] = info.seed_mesh_object;
        d["seed_error"] = info.seed_error;
        d["seed_min"] = vec3ToPython(info.seed_min);
        d["seed_max"] = vec3ToPython(info.seed_max);
        d["seed_particles_per_cell"] = info.seed_particles_per_cell;
        d["seed_grain_saturation"] = info.seed_grain_saturation;
        d["seed_fill_level"] = info.seed_fill_level;
        d["seed_ran"] = info.seed_ran;
        d["seed_truncated"] = info.seed_truncated;
        d["seed_requested_particles"] = info.seed_requested_particles;
        d["seed_emitted_particles"] = info.seed_emitted_particles;
        d["seed_top_y"] = info.seed_top_y;
        d["seed_region_top_y"] = info.seed_region_top_y;
        d["thermal_contact_shell_kelvin"] = info.thermal_contact_shell_kelvin;
        d["thermal_contact_parcel_kelvin"] = info.thermal_contact_parcel_kelvin;
        d["thermal_contact_shell_cells"] = info.thermal_contact_shell_cells;
        d["thermal_grain_measured"] = info.thermal_grain_measured;
        d["thermal_grain_count"] = info.thermal_grain_count;
        d["thermal_grain_wetted"] = info.thermal_grain_wetted;
        d["thermal_grain_min_kelvin"] = info.thermal_grain_min_kelvin;
        d["thermal_grain_mean_kelvin"] = info.thermal_grain_mean_kelvin;
        d["thermal_grain_max_kelvin"] = info.thermal_grain_max_kelvin;
        d["thermal_grain_heat_to_liquid_j"] = info.thermal_grain_heat_to_liquid_j;
        d["thermal_in_cell_mixed_cells"] = info.thermal_in_cell_mixed_cells;
        d["thermal_in_cell_heat_j"] = info.thermal_in_cell_heat_j;
        d["thermal_grain_heat_to_gas_j"] = info.thermal_grain_heat_to_gas_j;
        d["thermal_grain_heat_to_walls_j"] = info.thermal_grain_heat_to_walls_j;
        d["thermal_grain_energy_residual_j"] = info.thermal_grain_energy_residual_j;
        d["thermal_grain_ms"] = info.thermal_grain_ms;
        d["thermal_grain_air_humid"] = info.thermal_grain_air_humid;
        d["thermal_contact_cooled_particles"] = info.thermal_contact_cooled_particles;
        d["thermal_min_kelvin"] = info.thermal_min_kelvin;
        d["thermal_mean_kelvin"] = info.thermal_mean_kelvin;
        d["thermal_max_kelvin"] = info.thermal_max_kelvin;
        d["thermal_viscosity_field"] = info.thermal_viscosity_field;
        d["thermal_min_viscosity"] = info.thermal_min_viscosity;
        d["thermal_max_viscosity"] = info.thermal_max_viscosity;
        d["surface_grid_dim"] = py::make_tuple(info.surface_grid_dim[0], info.surface_grid_dim[1], info.surface_grid_dim[2]);
            d["granular_yielded"] = info.granular_yielded_particles;
            d["granular_detached"] = info.granular_detached_particles;
            d["granular_invalid"] = info.granular_invalid_particles;
            d["granular_sleeping"] = info.granular_sleeping_particles;
            d["granular_damaged"] = info.granular_damaged_particles;
            d["granular_damage_over_10"] = info.granular_damage_over_10_particles;
            d["granular_damage_over_50"] = info.granular_damage_over_50_particles;
            d["granular_damage_over_90"] = info.granular_damage_over_90_particles;
            d["granular_max_yield"] = info.granular_max_yield;
            d["granular_max_plastic"] = info.granular_max_plastic_increment;
            d["granular_max_accumulated_plastic"] = info.granular_max_accumulated_plastic;
            d["granular_mean_accumulated_plastic"] = info.granular_mean_accumulated_plastic;
            d["granular_max_fracture_history"] = info.granular_max_fracture_history;
            d["granular_mean_fracture_history"] = info.granular_mean_fracture_history;
            d["granular_max_damage"] = info.granular_max_damage;
            d["granular_mean_damage"] = info.granular_mean_damage;
            d["granular_requested_young_modulus"] = info.granular_requested_young_modulus;
            d["granular_effective_young_modulus"] = info.granular_effective_young_modulus;
            d["granular_required_substeps"] = info.granular_required_substeps;
            d["mpm_law"] = info.mpm_law;
            d["granular_solver_substeps"] = info.granular_solver_substeps;
            d["granular_stiffness_capped"] = info.granular_stiffness_capped;
            d["granular_wave_substeps"] = info.granular_wave_substeps;
            d["granular_strain_substeps"] = info.granular_strain_substeps;
            d["granular_strain_rate"] = info.granular_strain_rate;
            d["granular_strain_limited"] = info.granular_strain_limited_particles;
        d["granular_compaction_capped"] = info.granular_compaction_capped_particles;
        d["granular_hardening_capped"] = info.granular_hardening_capped_particles;
        d["granular_min_plastic_jacobian"] = info.granular_min_plastic_jacobian;
        d["granular_max_plastic_jacobian"] = info.granular_max_plastic_jacobian;
        d["granular_mean_plastic_jacobian"] = info.granular_mean_plastic_jacobian;
        d["granular_counted"] = info.granular_counted_particles;
        d["granular_material_measured"] = info.granular_material_measured;
        d["granular_min_softening"] = info.granular_min_softening;
        d["granular_softened"] = info.granular_softened_particles;
            d["granular_overburden_pressure"] = info.granular_overburden_pressure;
            d["granular_young_modulus_for_load"] = info.granular_young_modulus_for_load;
            d["granular_stiffness_below_load"] = info.granular_stiffness_below_load;
            d["surface_material"] = info.surface_material;
            d["splat_material"] = info.splat_material;
            d["splat_geometry"] = info.splat_geometry;
            d["splat_geometry_source"] = info.splat_geometry_source;
            d["splat_subdivisions"] = info.splat_subdivisions;
            d["splat_triangles"] = info.splat_triangles;
            d["splat_radius_factor"] = info.splat_radius_factor;
            d["splat_size_multiplier"] = info.splat_size_multiplier;
            d["virtual_grains_requested"] = info.virtual_grains_requested;
            d["virtual_grains_effective"] = info.virtual_grains_effective;
            d["primary_visual_children"] = info.primary_visual_children;
            d["whitewater_visual_children"] = info.whitewater_visual_children;
            d["granular_physical_carriers"] =
                info.granular_physical_carriers;
            d["virtual_grain_count"] = info.virtual_grain_count;
            d["virtual_grain_budget"] = info.virtual_grain_budget;
            d["virtual_grain_rt_estimated_bytes"] =
                info.virtual_grain_rt_estimated_bytes;
            d["grain_size_variation"] = info.grain_size_variation;
            d["grain_mesh_near"] = grainMeshNearDict(info);
            d["fog_spread_voxels"] = info.fog_spread_voxels;
            d["fog_erosion_strength"] = info.fog_erosion_strength;
            d["fog_erosion_size"] = info.fog_erosion_size;
            d["fog_erosion_detail"] = info.fog_erosion_detail;
            d["fog_erosion_seed"] = info.fog_erosion_seed;
            d["fog_erosion_depth"] = info.fog_erosion_depth;
            d["fog_resolution_multiplier"] = info.fog_resolution_multiplier;
            d["particle_kelvin_measured"] = info.particle_kelvin_measured;
            d["particle_min_kelvin"] = info.particle_min_kelvin;
            d["particle_max_kelvin"] = info.particle_max_kelvin;
            d["surface_offset_voxels"] = info.surface_offset_voxels;
            d["pore_amount"] = info.pore_amount;
            d["pore_scale"] = info.pore_scale;
            d["pore_detail"] = info.pore_detail;
            d["coord_space"] = info.coord_space == 1 ? "domain"
                             : info.coord_space == 2 ? "world" : "material";
            d["uvw_available"] = info.uvw_available;
            d["uvw_dim"] = py::make_tuple(info.uvw_dim[0], info.uvw_dim[1], info.uvw_dim[2]);
            d["uvw_origin"] = py::make_tuple(info.uvw_origin[0], info.uvw_origin[1],
                                             info.uvw_origin[2]);
            d["uvw_voxel"] = info.uvw_voxel;
            d["uvw_refresh_period"] = info.uvw_refresh_period;
            {
                py::list subs;
                for (const auto& s : info.substances) {
                    py::dict e;
                    e["name"] = s.name; e["tag"] = s.tag; e["particles"] = s.particles;
                    subs.append(e);
                }
                d["substances"] = subs;
                py::list binds;
                for (const auto& b : info.substance_materials) {
                    py::dict e;
                    e["substance"] = b.substance; e["material_id"] = b.material_id;
                    e["material"] = b.material; e["representation"] = b.representation;
                    // "inherit" already resolved against the domain mode: what is
                    // actually DRAWN. Assert on this, not on the authored value.
                    e["effective_representation"] = b.effective_representation;
                    // As authored: a negative viscosity is the inherit sentinel.
                    e["kinematic_viscosity"] = b.kinematic_viscosity;
                    e["miscibility"] = b.miscibility;
                    // State of matter, a separate axis from representation.
                    e["phase"] = b.phase;
                    binds.append(e);
                }
                d["substance_materials"] = binds;
                py::list views;
                for (const auto& v : info.views) {
                    py::dict e;
                    e["view"] = v.view;
                    py::list names;
                    for (const auto& n : v.substances) names.append(n);
                    e["substances"] = names;
                    e["untagged"] = v.untagged;
                    e["live"] = v.live;
                    e["vdb_id"] = v.vdb_id;
                    py::list lbls;
                    for (const auto& l : v.labels) lbls.append(l);
                    e["labels"] = lbls;
                    e["particles"] = v.particles;
                    e["whitewater"] = v.whitewater;
                    views.append(e);
                }
                d["views"] = views;
                d["views_measured"] = info.views_measured;
                {
                    py::dict routes;
                    for (const auto& kv : info.label_routes) routes[py::str(kv.first)] = kv.second;
                    d["label_routes"] = routes;
                }
                d["hidden_particles"] = info.hidden_particles;
                d["max_particles"] = info.max_particles;
                d["max_auto_resolution"] = info.max_auto_resolution;
                d["particle_labels"] = fluidLabelsToPython(info.particle_labels);
            }
            d["uvw_drift"] = info.uvw_drift;
        // Measured on the last simulated step (see FluidDomainInfo).
        d["solid_phase_particles"] = info.solid_phase_particles;
        d["solid_phase_cells"] = info.solid_phase_cells;
        d["sealed_pockets"] = info.sealed_pockets;
        d["sealed_pocket_cells"] = info.sealed_pocket_cells;
        d["sealed_pockets_measured"] = info.sealed_pockets_measured;
        d["interior_fluid_cells"] = info.interior_fluid_cells;
        d["reseed_added_particles"] = info.reseed_added_particles;
        d["reseed_removed_particles"] = info.reseed_removed_particles;
        d["solid_phase"] = info.solid_phase_enabled;
        d["solid_phase_fill"] = info.solid_phase_fill;
            d["uvw_particles"] = info.uvw_particles;
            d["enabled"] = info.enabled;
            d["visible"] = info.visible;
            out.append(d);
        }
        return out;
    });

    fluid.def("get", [](const std::string& domain) -> py::dict {
        rtapi::FluidDomainInfo info;
        requireResult(rtapi::getFluidDomain(domain, info));
        py::dict d;
        d["id"] = info.id;
        d["name"] = info.name;
        d["type"] = info.type;
        d["phases"] = info.phases;
        d["domain_min"] = vec3ToPython(info.domain_min);
        d["domain_max"] = vec3ToPython(info.domain_max);
        d["voxel_size"] = info.voxel_size;
        d["particle_count"] = info.particle_count;
        d["fluid_model_particles"] = info.fluid_model_particles;
        d["granular_model_particles"] = info.granular_model_particles;
        d["elastic_model_particles"] = info.elastic_model_particles;
        d["unresolved_model_particles"] = info.unresolved_model_particles;
        d["active_density_cells"] = info.active_density_cells;
        d["max_density"] = info.max_density;
        d["gas_phase_mass_kg"] = info.gas_phase_mass_kg;
        d["gas_phase_energy_j"] = info.gas_phase_energy_j;
        d["gas_phase_active_cells"] = info.gas_phase_active_cells;
        d["gas_condensate_kg"] = info.gas_condensate_kg;
        d["gas_condensate_cells"] = info.gas_condensate_cells;
        d["gas_condensate_mean_kg_m3"] = info.gas_condensate_mean_kg_m3;
        d["saturation_measured"] = info.saturation_measured;
        d["condensable_substance"] = info.condensable_substance;
        d["fog_condensed_kg"] = info.fog_condensed_kg;
        d["fog_evaporated_kg"] = info.fog_evaporated_kg;
        d["fog_latent_to_air_j"] = info.fog_latent_to_air_j;
        d["rained_kg"] = info.rained_kg;
        d["emission_withheld_kg_step"] = info.emission_withheld_kg_step;
        d["emission_withheld_kg_total"] = info.emission_withheld_kg_total;
        d["rain_parcels"] = info.rain_parcels;
        d["fog_autoconverted_kg"] = info.fog_autoconverted_kg;
        d["rain_absorbed_kg"] = info.rain_absorbed_kg;
        d["gas_rain_kg"] = info.gas_rain_kg;
        d["gas_rain_cells"] = info.gas_rain_cells;
        d["gas_foreign_kg"] = info.gas_foreign_kg;
        d["gas_foreign_cells"] = info.gas_foreign_cells;
        d["gas_rain_centroid"] = vec3ToPython(info.gas_rain_centroid);
        d["gas_phase_mass_centroid"] = vec3ToPython(info.gas_phase_mass_centroid);
        d["live_state"] = info.live_state;
        d["render_mode"] = info.render_mode;
        d["backend"] = info.backend;
        d["boundary"] = info.boundary;
        d["default_substance"] = info.default_substance;
        d["kinematic_viscosity"] = info.kinematic_viscosity;
        d["viscosity_sweeps"] = info.viscosity_sweeps;
        d["viscosity_wall_slip"] = info.viscosity_wall_slip;
        d["liquid_physics_substance"] = info.liquid_physics_substance;
        d["granular_enabled"] = info.granular_enabled;
        d["granular_friction_angle"] = info.granular_friction_angle_degrees;
        d["granular_cohesion"] = info.granular_cohesion;
        d["granular_dilatancy"] = info.granular_dilatancy_degrees;
        d["granular_young_modulus"] = info.granular_young_modulus;
        d["granular_poisson_ratio"] = info.granular_poisson_ratio;
        d["granular_tensile_cutoff"] = info.granular_tensile_cutoff;
        d["granular_hardening"] = info.granular_hardening;
        d["granular_compaction_hardening"] = info.granular_compaction_hardening;
        d["granular_compaction_limit"] = info.granular_compaction_limit;
        d["granular_fracture_strain"] = info.granular_fracture_strain;
        d["granular_damage_rate"] = info.granular_damage_rate;
        d["granular_healing_rate"] = info.granular_healing_rate;
        d["granular_rebonding"] = info.granular_rebonding;
        d["granular_snow_plasticity"] = info.granular_snow_plasticity;
        d["granular_snow_critical_compression"] = info.granular_snow_critical_compression;
        d["granular_snow_critical_stretch"] = info.granular_snow_critical_stretch;
        d["granular_snow_hardening"] = info.granular_snow_hardening;
        d["granular_snow_max_hardening"] = info.granular_snow_max_hardening;
        d["granular_snow_min_hardening"] = info.granular_snow_min_hardening;
        d["granular_snow_heterogeneity"] = info.granular_snow_heterogeneity;
        d["granular_snow_clump_size"] = info.granular_snow_clump_size;
        d["granular_density"] = info.granular_density;
        d["granular_predicted_substeps"] = info.granular_predicted_substeps;
        d["granular_wave_speed_m_s"] = info.granular_wave_speed_m_s;
        d["granular_sizing_young_modulus"] = info.granular_sizing_young_modulus;
        d["granular_frame_dt"] = info.granular_frame_dt;
        d["granular_max_solver_substeps"] = info.granular_max_solver_substeps;
        d["granular_softening_temperature"] = info.granular_softening_temperature;
        d["granular_softening_range"] = info.granular_softening_range;
        d["granular_residual_strength"] = info.granular_residual_strength;
        d["granular_tack_peak"] = info.granular_tack_peak;
        d["granular_thermal_conductivity"] = info.granular_thermal_conductivity;
        d["surface_resolution_multiplier"] = info.surface_resolution_multiplier;
        d["kernel_radius_voxels"] = info.kernel_radius_voxels;
        d["particle_radius_voxels"] = info.particle_radius_voxels;
        d["narrow_band_voxels"] = info.narrow_band_voxels;
        d["smoothing_iterations"] = info.smoothing_iterations;
        d["anisotropy_enabled"] = info.anisotropy_enabled;
        d["anisotropy_radius_voxels"] = info.anisotropy_radius_voxels;
        d["anisotropy_max_stretch"] = info.anisotropy_max_stretch;
        d["anisotropy_neighbor_min"] = info.anisotropy_neighbor_min;
        d["position_smoothing"] = info.position_smoothing;
        d["surface_measured"] = info.surface_measured;
        d["surface_voxel"] = info.surface_voxel;
        d["surface_build_ms"] = info.surface_build_ms;
        d["surface_bin_ms"] = info.surface_bin_ms;
        d["surface_anisotropy_ms"] = info.surface_anisotropy_ms;
        d["surface_schedule_ms"] = info.surface_schedule_ms;
        d["surface_gather_ms"] = info.surface_gather_ms;
        d["surface_smooth_ms"] = info.surface_smooth_ms;
        d["surface_active_cells"] = info.surface_active_cells;
        d["surface_gpu"] = info.surface_gpu;
        d["surface_route"] = info.surface_route;
        d["surface_gpu_status"] = info.surface_gpu_status;
        d["surface_upload_bytes"] = info.surface_upload_bytes;
        d["surface_download_bytes"] = info.surface_download_bytes;
        d["surface_work_cells"] = info.surface_work_cells;
        d["surface_bin_cells"] = info.surface_bin_cells;
        d["thermal_liquid_enabled"] = info.thermal_liquid_enabled;
        d["fog_autoconversion_kg_m3"] = info.fog_autoconversion_kg_m3;
        d["fog_autoconversion_rate"] = info.fog_autoconversion_rate;
        d["fog_ceiling_kg_m3"] = info.fog_ceiling_kg_m3;
        d["thermal_ambient_kelvin"] = info.thermal_ambient_kelvin;
        d["thermal_measured"] = info.thermal_measured;
        d["thermal_frozen_particles"] = info.thermal_frozen_particles;
        d["thermal_froze_this_frame"] = info.thermal_froze_this_frame;
        d["thermal_melted_this_frame"] = info.thermal_melted_this_frame;
        d["thermal_cold_unsupported"] = info.thermal_cold_unsupported;
        d["thermal_mushy_particles"] = info.thermal_mushy_particles;
        d["thermal_fusion_released_j"] = info.thermal_fusion_released_j;
        d["thermal_fusion_absorbed_j"] = info.thermal_fusion_absorbed_j;
        d["thermal_air_cooled_particles"] = info.thermal_air_cooled_particles;
        d["thermal_field_heated_particles"] = info.thermal_field_heated_particles;
        d["thermal_convecting_particles"] = info.thermal_convecting_particles;
        d["thermal_conducting_cells"] = info.thermal_conducting_cells;
        d["thermal_gas_exchange_particles"] = info.thermal_gas_exchange_particles;
        d["thermal_heat_to_gas_j"] = info.thermal_heat_to_gas_j;
        d["thermal_evaporated_kg"] = info.thermal_evaporated_kg;
        d["thermal_condensed_kg"] = info.thermal_condensed_kg;
        d["thermal_condensation_splits"] = info.thermal_condensation_splits;
        d["thermal_solid_contact_particles"] = info.thermal_solid_contact_particles;
        d["thermal_heat_to_solid_j"] = info.thermal_heat_to_solid_j;
        d["thermal_heat_to_ambient_j"] = info.thermal_heat_to_ambient_j;
        d["settle_on_seed"] = info.settle_on_seed;
        d["settle_max_steps"] = info.settle_max_steps;
        d["settle_displacement_m"] = info.settle_displacement_m;
        d["settle_pending"] = info.settle_pending;
        d["settle_ran"] = info.settle_ran;
        d["settle_converged"] = info.settle_converged;
        d["settle_plateau"] = info.settle_plateau;
        d["settle_steps"] = info.settle_steps;
        d["settle_particles"] = info.settle_particles;
        d["settle_first_p95_m"] = info.settle_first_p95_m;
        d["settle_residual_p95_m"] = info.settle_residual_p95_m;
        d["settle_ms"] = info.settle_ms;
        d["live_max_speed_m_s"] = info.live_max_speed_m_s;
        d["live_mean_speed_m_s"] = info.live_mean_speed_m_s;
        d["live_motion_samples"] = info.live_motion_samples;
        d["live_motion_mean_m"] = info.live_motion_mean_m;
        d["live_motion_p95_m"] = info.live_motion_p95_m;
        d["live_motion_max_m"] = info.live_motion_max_m;
        d["pressure_iterations"] = info.pressure_iterations;
        d["pressure_iterations_grid_scaled"] = info.pressure_iterations_grid_scaled;
        d["pressure_relative_residual"] = info.pressure_relative_residual;
        d["pressure_cg_iterations"] = info.pressure_cg_iterations;
        d["pressure_cg_max_iterations"] = info.pressure_cg_max_iterations;
        d["pressure_cg_final_relative_residual"] = info.pressure_cg_final_relative_residual;
        d["pressure_cg_multigrid"] = info.pressure_cg_multigrid;
        d["seed_mode"] = info.seed_mode;
        d["seed_mesh_object"] = info.seed_mesh_object;
        d["seed_error"] = info.seed_error;
        d["seed_min"] = vec3ToPython(info.seed_min);
        d["seed_max"] = vec3ToPython(info.seed_max);
        d["seed_particles_per_cell"] = info.seed_particles_per_cell;
        d["seed_grain_saturation"] = info.seed_grain_saturation;
        d["seed_fill_level"] = info.seed_fill_level;
        d["seed_ran"] = info.seed_ran;
        d["seed_truncated"] = info.seed_truncated;
        d["seed_requested_particles"] = info.seed_requested_particles;
        d["seed_emitted_particles"] = info.seed_emitted_particles;
        d["seed_top_y"] = info.seed_top_y;
        d["seed_region_top_y"] = info.seed_region_top_y;
        d["thermal_contact_shell_kelvin"] = info.thermal_contact_shell_kelvin;
        d["thermal_contact_parcel_kelvin"] = info.thermal_contact_parcel_kelvin;
        d["thermal_contact_shell_cells"] = info.thermal_contact_shell_cells;
        d["thermal_grain_measured"] = info.thermal_grain_measured;
        d["thermal_grain_count"] = info.thermal_grain_count;
        d["thermal_grain_wetted"] = info.thermal_grain_wetted;
        d["thermal_grain_min_kelvin"] = info.thermal_grain_min_kelvin;
        d["thermal_grain_mean_kelvin"] = info.thermal_grain_mean_kelvin;
        d["thermal_grain_max_kelvin"] = info.thermal_grain_max_kelvin;
        d["thermal_grain_heat_to_liquid_j"] = info.thermal_grain_heat_to_liquid_j;
        d["thermal_in_cell_mixed_cells"] = info.thermal_in_cell_mixed_cells;
        d["thermal_in_cell_heat_j"] = info.thermal_in_cell_heat_j;
        d["thermal_grain_heat_to_gas_j"] = info.thermal_grain_heat_to_gas_j;
        d["thermal_grain_heat_to_walls_j"] = info.thermal_grain_heat_to_walls_j;
        d["thermal_grain_energy_residual_j"] = info.thermal_grain_energy_residual_j;
        d["thermal_grain_ms"] = info.thermal_grain_ms;
        d["thermal_grain_air_humid"] = info.thermal_grain_air_humid;
        d["thermal_contact_cooled_particles"] = info.thermal_contact_cooled_particles;
        d["thermal_min_kelvin"] = info.thermal_min_kelvin;
        d["thermal_mean_kelvin"] = info.thermal_mean_kelvin;
        d["thermal_max_kelvin"] = info.thermal_max_kelvin;
        d["thermal_viscosity_field"] = info.thermal_viscosity_field;
        d["thermal_min_viscosity"] = info.thermal_min_viscosity;
        d["thermal_max_viscosity"] = info.thermal_max_viscosity;
        d["surface_grid_dim"] = py::make_tuple(info.surface_grid_dim[0], info.surface_grid_dim[1], info.surface_grid_dim[2]);
        d["granular_yielded"] = info.granular_yielded_particles;
        d["granular_detached"] = info.granular_detached_particles;
        d["granular_invalid"] = info.granular_invalid_particles;
        d["granular_sleeping"] = info.granular_sleeping_particles;
        d["granular_damaged"] = info.granular_damaged_particles;
        d["granular_damage_over_10"] = info.granular_damage_over_10_particles;
        d["granular_damage_over_50"] = info.granular_damage_over_50_particles;
        d["granular_damage_over_90"] = info.granular_damage_over_90_particles;
        d["granular_max_yield"] = info.granular_max_yield;
        d["granular_max_plastic"] = info.granular_max_plastic_increment;
        d["granular_max_accumulated_plastic"] = info.granular_max_accumulated_plastic;
        d["granular_mean_accumulated_plastic"] = info.granular_mean_accumulated_plastic;
        d["granular_max_fracture_history"] = info.granular_max_fracture_history;
        d["granular_mean_fracture_history"] = info.granular_mean_fracture_history;
        d["granular_max_damage"] = info.granular_max_damage;
        d["granular_mean_damage"] = info.granular_mean_damage;
        d["granular_requested_young_modulus"] = info.granular_requested_young_modulus;
        d["granular_effective_young_modulus"] = info.granular_effective_young_modulus;
        d["granular_required_substeps"] = info.granular_required_substeps;
        d["mpm_law"] = info.mpm_law;
        d["granular_solver_substeps"] = info.granular_solver_substeps;
        d["granular_stiffness_capped"] = info.granular_stiffness_capped;
        d["granular_wave_substeps"] = info.granular_wave_substeps;
        d["granular_strain_substeps"] = info.granular_strain_substeps;
        d["granular_strain_rate"] = info.granular_strain_rate;
        d["granular_strain_limited"] = info.granular_strain_limited_particles;
        d["granular_compaction_capped"] = info.granular_compaction_capped_particles;
        d["granular_hardening_capped"] = info.granular_hardening_capped_particles;
        d["granular_min_plastic_jacobian"] = info.granular_min_plastic_jacobian;
        d["granular_max_plastic_jacobian"] = info.granular_max_plastic_jacobian;
        d["granular_mean_plastic_jacobian"] = info.granular_mean_plastic_jacobian;
        d["granular_counted"] = info.granular_counted_particles;
        d["granular_material_measured"] = info.granular_material_measured;
        d["granular_min_softening"] = info.granular_min_softening;
        d["granular_softened"] = info.granular_softened_particles;
        d["granular_overburden_pressure"] = info.granular_overburden_pressure;
        d["granular_young_modulus_for_load"] = info.granular_young_modulus_for_load;
        d["granular_stiffness_below_load"] = info.granular_stiffness_below_load;
        d["surface_material"] = info.surface_material;
        d["splat_material"] = info.splat_material;
        d["splat_geometry"] = info.splat_geometry;
        d["splat_geometry_source"] = info.splat_geometry_source;
        d["splat_subdivisions"] = info.splat_subdivisions;
        d["splat_triangles"] = info.splat_triangles;
        d["splat_radius_factor"] = info.splat_radius_factor;
        d["splat_size_multiplier"] = info.splat_size_multiplier;
        d["virtual_grains_requested"] = info.virtual_grains_requested;
        d["virtual_grains_effective"] = info.virtual_grains_effective;
        d["primary_visual_children"] = info.primary_visual_children;
        d["whitewater_visual_children"] = info.whitewater_visual_children;
        d["granular_physical_carriers"] =
            info.granular_physical_carriers;
        d["virtual_grain_count"] = info.virtual_grain_count;
        d["virtual_grain_budget"] = info.virtual_grain_budget;
        d["virtual_grain_rt_estimated_bytes"] =
            info.virtual_grain_rt_estimated_bytes;
        d["grain_size_variation"] = info.grain_size_variation;
        d["grain_mesh_near"] = grainMeshNearDict(info);
        d["fog_spread_voxels"] = info.fog_spread_voxels;
        d["fog_erosion_strength"] = info.fog_erosion_strength;
        d["fog_erosion_size"] = info.fog_erosion_size;
        d["fog_erosion_detail"] = info.fog_erosion_detail;
        d["fog_erosion_seed"] = info.fog_erosion_seed;
        d["fog_erosion_depth"] = info.fog_erosion_depth;
        d["fog_resolution_multiplier"] = info.fog_resolution_multiplier;
        d["particle_kelvin_measured"] = info.particle_kelvin_measured;
        d["particle_min_kelvin"] = info.particle_min_kelvin;
        d["particle_max_kelvin"] = info.particle_max_kelvin;
        d["surface_offset_voxels"] = info.surface_offset_voxels;
        // Porosity was readable over IPC but not from Python — a script could
        // set it and never read it back. Closed here rather than in a separate
        // pass: the file was already open for the coordinate fields below.
        d["pore_amount"] = info.pore_amount;
        d["pore_scale"] = info.pore_scale;
        d["pore_detail"] = info.pore_detail;
        d["coord_space"] = info.coord_space == 1 ? "domain"
                         : info.coord_space == 2 ? "world" : "material";
        d["uvw_available"] = info.uvw_available;
        d["uvw_dim"] = py::make_tuple(info.uvw_dim[0], info.uvw_dim[1], info.uvw_dim[2]);
        d["uvw_origin"] = py::make_tuple(info.uvw_origin[0], info.uvw_origin[1],
                                         info.uvw_origin[2]);
        d["uvw_voxel"] = info.uvw_voxel;
        d["uvw_refresh_period"] = info.uvw_refresh_period;
        {
            py::list subs;
            for (const auto& s : info.substances) {
                py::dict e;
                e["name"] = s.name; e["tag"] = s.tag; e["particles"] = s.particles;
                subs.append(e);
            }
            d["substances"] = subs;
            py::list binds;
            for (const auto& b : info.substance_materials) {
                py::dict e;
                e["substance"] = b.substance; e["material_id"] = b.material_id;
                e["material"] = b.material; e["representation"] = b.representation;
                // "inherit" already resolved against the domain mode: what is
                // actually DRAWN. Assert on this, not on the authored value.
                e["effective_representation"] = b.effective_representation;
                // As authored: a negative viscosity is the inherit sentinel.
                e["kinematic_viscosity"] = b.kinematic_viscosity;
                e["miscibility"] = b.miscibility;
                // State of matter, a separate axis from representation.
                e["phase"] = b.phase;
                binds.append(e);
            }
            d["substance_materials"] = binds;
            py::list views;
            for (const auto& v : info.views) {
                py::dict e;
                e["view"] = v.view;
                py::list names;
                for (const auto& n : v.substances) names.append(n);
                e["substances"] = names;
                e["untagged"] = v.untagged;
                e["live"] = v.live;
                e["vdb_id"] = v.vdb_id;
                py::list lbls;
                for (const auto& l : v.labels) lbls.append(l);
                e["labels"] = lbls;
                e["particles"] = v.particles;
                e["whitewater"] = v.whitewater;
                views.append(e);
            }
            d["views"] = views;
            d["views_measured"] = info.views_measured;
            {
                py::dict routes;
                for (const auto& kv : info.label_routes) routes[py::str(kv.first)] = kv.second;
                d["label_routes"] = routes;
            }
            d["hidden_particles"] = info.hidden_particles;
            d["max_particles"] = info.max_particles;
            d["max_auto_resolution"] = info.max_auto_resolution;
            d["particle_labels"] = fluidLabelsToPython(info.particle_labels);
        }
        d["uvw_drift"] = info.uvw_drift;
        // Measured on the last simulated step (see FluidDomainInfo).
        d["solid_phase_particles"] = info.solid_phase_particles;
        d["solid_phase_cells"] = info.solid_phase_cells;
        d["sealed_pockets"] = info.sealed_pockets;
        d["sealed_pocket_cells"] = info.sealed_pocket_cells;
        d["sealed_pockets_measured"] = info.sealed_pockets_measured;
        d["interior_fluid_cells"] = info.interior_fluid_cells;
        d["reseed_added_particles"] = info.reseed_added_particles;
        d["reseed_removed_particles"] = info.reseed_removed_particles;
        d["solid_phase"] = info.solid_phase_enabled;
        d["solid_phase_fill"] = info.solid_phase_fill;
        d["uvw_particles"] = info.uvw_particles;
        d["enabled"] = info.enabled;
        d["visible"] = info.visible;
        return d;
    }, py::arg("domain"));

    // ★ seed_min/seed_max default to None, NOT to a box. The old defaults were
    // a fixed region at y 1.0-1.5 derived from nothing, so any domain that did
    // not contain it seeded zero particles and said so to nobody.
    fluid.def("seed", [](const std::string& domain, const py::object& seed_min,
                          const py::object& seed_max, int particles_per_cell,
                          bool replace, bool persistent, float fill_level,
                          float grain_saturation) {
        const bool has_region = !seed_min.is_none() && !seed_max.is_none();
        Vec3 smin, smax;
        if (has_region) {
            smin = vec3FromPython(seed_min.cast<py::tuple>());
            smax = vec3FromPython(seed_max.cast<py::tuple>());
        }
        requireResult(rtapi::seedFluidParticles(domain,
                                                 has_region ? &smin : nullptr,
                                                 has_region ? &smax : nullptr,
                                                 particles_per_cell, replace,
                                                 persistent, fill_level, grain_saturation));
    }, py::arg("domain"), py::arg("seed_min") = py::none(),
       py::arg("seed_max") = py::none(),
       py::arg("particles_per_cell") = 4, py::arg("replace") = true,
       py::arg("persistent") = false, py::arg("fill_level") = -1.0f,
       py::arg("grain_saturation") = -1.0f,
       "Fill a fluid domain with particles. Omit seed_min/seed_max to fill the "
       "bottom half of the domain; a region that does not overlap the domain is "
       "refused rather than silently creating nothing. particles_per_cell applies "
       "to this initial fill. Point, object-bounds and mesh-surface flow sources "
       "use their independent fluid_particles_per_second rate.");

    fluid.def("seed_mesh", [](const std::string& domain, const std::string& object,
                               int particles_per_cell, bool replace, bool persistent,
                               float grain_saturation) {
        requireResult(rtapi::seedFluidParticlesFromMesh(domain, object, particles_per_cell,
                                                        replace, persistent, grain_saturation));
    }, py::arg("domain"), py::arg("object"), py::arg("particles_per_cell") = 8,
       py::arg("replace") = true, py::arg("persistent") = false,
       py::arg("grain_saturation") = -1.0f,
       "Fill the inside of a scene object (Seed Mode 'Mesh Volume'), e.g. a hidden "
       "castle mesh seeded with sand. Raises when the object is missing, does not "
       "overlap the domain, or has no inside on the domain grid (open surface).");

    // Script twin of fluid.run: N steps in one call. In-process there is no
    // IPC round trip to save, so it only steps; read fluid.list_domains after.
    fluid.def("run", [](int steps, float dt) {
        if (steps < 1) throw std::runtime_error("steps must be >= 1");
        for (int k = 0; k < steps; ++k) requireResult(rtapi::stepFluidSimulation(dt));
    }, py::arg("steps"), py::arg("dt") = 0.0166667f, "Step the simulation N times.");

    fluid.def("clear", [](const std::string& domain, bool clear_seed) {
        requireResult(rtapi::clearFluidParticles(domain, clear_seed));
    }, py::arg("domain"), py::arg("clear_seed") = false);

    // Seed settle (MatterSeedSettle): None keeps a setting; request relaxes
    // the current particles to rest at the start of the next step.
    fluid.def("settle", [](const std::string& domain, py::object on_seed,
                           py::object max_steps, py::object displacement_m, bool request) {
        bool seed_value = false; int steps_value = 0; float speed_value = 0.0f;
        const bool* seed_ptr = nullptr; const int* steps_ptr = nullptr;
        const float* speed_ptr = nullptr;
        if (!on_seed.is_none()) { seed_value = py::cast<bool>(on_seed); seed_ptr = &seed_value; }
        if (!max_steps.is_none()) { steps_value = py::cast<int>(max_steps); steps_ptr = &steps_value; }
        if (!displacement_m.is_none()) { speed_value = py::cast<float>(displacement_m); speed_ptr = &speed_value; }
        requireResult(rtapi::settleFluidDomain(domain, seed_ptr, steps_ptr, speed_ptr, request));
    }, py::arg("domain"), py::arg("on_seed") = py::none(), py::arg("max_steps") = py::none(),
       py::arg("displacement_m") = py::none(), py::arg("request") = true,
       "Relax a fluid/matter domain to rest before t = 0 without advancing time.");

    // Bind a material to a SUBSTANCE inside one domain. "" clears the binding;
    // "dielectric" selects the built-in refractive liquid for that substance,
    // which is what lets one substance be a Principled BSDF and another stay
    // plain water in the same body.
    // Also carries the substance's PHYSICS: a substance is one authored thing,
    // and separating how it looks from how it flows is what made the old panel
    // imply that mixing was a shading choice.
    //   kinematic_viscosity — ABSOLUTE m^2/s; NEGATIVE = inherit the domain's.
    //   miscibility         — 1 soft gradient, 0 sharp front. The pair takes the
    //                         minimum of its two: refusing to mix is unilateral.
    //   phase               — "liquid" (default) or "solid". Solid parcels are
    //                         rasterized into the grid's solid mask each step,
    //                         so the liquid flows around and clings to them.
    // ★ None means "leave alone", not "reset". For viscosity a sentinel could
    // not have carried that, because a negative value is itself meaningful.
    // ★★ `phase` is NOT `representation`: one says what the matter IS, the
    // other how it is DRAWN. A solid can be splat spheres or an isosurface.
    fluid.def("set_splat_material",
              [](const std::string& domain, const std::string& material) {
        requireResult(rtapi::setFluidSplatMaterial(domain, material));
    }, py::arg("domain"), py::arg("material") = std::string());

    // Splat geometry of a liquid domain. None = leave that field alone.
    fluid.def("set_splat_geometry",
              [](const std::string& domain, const py::object& geometry,
                 const py::object& geometry_source, const py::object& subdivisions,
                 const py::object& radius_factor, const py::object& size_multiplier,
                 const py::object& virtual_grains,
                 const py::object& grain_size_variation,
                 const py::object& virtual_grain_budget,
                 const py::object& granular_physical_carriers,
                 const py::object& near_mesh_enabled,
                 const py::object& near_mesh_sources,
                 const py::object& near_mesh_distance,
                 const py::object& near_mesh_budget,
                 const py::object& near_mesh_source_materials,
                 const py::object& near_mesh_shape) {
        rtapi::FluidSplatGeometryPatch patch;
        if (!geometry.is_none()) patch.geometry = py::cast<std::string>(geometry);
        if (!geometry_source.is_none()) patch.geometry_source = py::cast<std::string>(geometry_source);
        if (!subdivisions.is_none()) patch.subdivisions = py::cast<int>(subdivisions);
        if (!radius_factor.is_none()) patch.radius_factor = py::cast<float>(radius_factor);
        if (!size_multiplier.is_none()) patch.size_multiplier = py::cast<float>(size_multiplier);
        if (!virtual_grains.is_none()) patch.virtual_grains = py::cast<int>(virtual_grains);
        if (!grain_size_variation.is_none()) {
            patch.grain_size_variation = py::cast<float>(grain_size_variation);
        }
        if (!virtual_grain_budget.is_none()) {
            patch.virtual_grain_budget = py::cast<uint64_t>(virtual_grain_budget);
        }
        if (!granular_physical_carriers.is_none()) {
            patch.granular_physical_carriers =
                py::cast<bool>(granular_physical_carriers);
        }
        if (!near_mesh_shape.is_none()) patch.near_mesh_shape = py::cast<std::string>(near_mesh_shape);
        if (!near_mesh_source_materials.is_none()) {
            patch.near_mesh_source_materials = py::cast<bool>(near_mesh_source_materials);
        }
        if (!near_mesh_enabled.is_none()) patch.near_mesh_enabled = py::cast<bool>(near_mesh_enabled);
        if (!near_mesh_sources.is_none()) {
            patch.near_mesh_sources = py::cast<std::vector<std::string>>(near_mesh_sources);
        }
        if (!near_mesh_distance.is_none()) patch.near_mesh_distance = py::cast<float>(near_mesh_distance);
        if (!near_mesh_budget.is_none()) patch.near_mesh_budget = py::cast<uint32_t>(near_mesh_budget);
        requireResult(rtapi::setFluidSplatGeometry(domain, patch));
    }, py::arg("domain"), py::arg("geometry") = py::none(),
       py::arg("geometry_source") = py::none(), py::arg("subdivisions") = py::none(),
       py::arg("radius_factor") = py::none(), py::arg("size_multiplier") = py::none(),
       py::arg("virtual_grains") = py::none(),
       py::arg("grain_size_variation") = py::none(),
       py::arg("virtual_grain_budget") = py::none(),
       py::arg("granular_physical_carriers") = py::none(),
       py::arg("near_mesh_enabled") = py::none(),
       py::arg("near_mesh_sources") = py::none(),
       py::arg("near_mesh_distance") = py::none(),
       py::arg("near_mesh_budget") = py::none(),
       py::arg("near_mesh_source_materials") = py::none(),
       py::arg("near_mesh_shape") = py::none(),
       "Near meshes: near_mesh_shape 'scene' | 'rock' | 'voronoi'; "
       "near_mesh_source_materials=True preserves scene exemplar face materials and UVs. "
       "Near meshes support DEM, MPM and fluid splats, use one primary shape per carrier, "
       "and leave solver physics and whitewater refinement unchanged. "
       "Splat geometry: geometry 'icosphere' | 'icosphere_mesh' | 'scene_object', geometry_source "
       "(live scene node), subdivisions 0..3 (20/80/320/1280 triangles), "
       "radius_factor 0.05..1.5, size_multiplier 0.05..8. Out-of-range values "
       "are rejected, not clamped. Procedural granular spheres also have a "
       "PPC-derived minimum radius equal to the volume represented by one MPM point; "
       "larger authored sizes are preserved. virtual_grains 1..32 controls "
       "render-only spheres per physical carrier; grain_size_variation 0..0.75 "
       "changes child diameters deterministically while preserving volume. "
       "virtual_grain_budget 1000000..32000000 fixes the domain visual-sphere "
       "budget used with Max Particles, preventing frame-to-frame count changes. "
       "granular_physical_carriers draws one sphere per physical granular MPM "
       "carrier so attached virtual clusters cannot hide carrier motion.");

    // VolumeFog shaping of a liquid domain. None = leave that field alone.
    fluid.def("set_fog",
              [](const std::string& domain, const py::object& spread_voxels,
                 const py::object& erosion_strength, const py::object& erosion_size,
                 const py::object& erosion_detail, const py::object& erosion_seed,
                 const py::object& erosion_depth, const py::object& resolution_multiplier) {
        rtapi::FluidFogPatch patch;
        if (!spread_voxels.is_none()) patch.spread_voxels = py::cast<float>(spread_voxels);
        if (!erosion_strength.is_none()) patch.erosion_strength = py::cast<float>(erosion_strength);
        if (!erosion_size.is_none()) patch.erosion_size = py::cast<float>(erosion_size);
        if (!erosion_detail.is_none()) patch.erosion_detail = py::cast<int>(erosion_detail);
        if (!erosion_seed.is_none()) patch.erosion_seed = py::cast<int>(erosion_seed);
        if (!erosion_depth.is_none()) patch.erosion_depth = py::cast<float>(erosion_depth);
        if (!resolution_multiplier.is_none())
            patch.resolution_multiplier = py::cast<int>(resolution_multiplier);
        requireResult(rtapi::setFluidFog(domain, patch));
    }, py::arg("domain"), py::arg("spread_voxels") = py::none(),
       py::arg("erosion_strength") = py::none(), py::arg("erosion_size") = py::none(),
       py::arg("erosion_detail") = py::none(), py::arg("erosion_seed") = py::none(),
       py::arg("erosion_depth") = py::none(), py::arg("resolution_multiplier") = py::none(),
       "Volumetric Fog: spread_voxels 0..6 is the Gaussian sigma (simulation "
       "voxels) applied to the splatted density before it is raymarched; 0 "
       "draws the raw splat. erosion_strength 0..1 (0 = off) cuts the thin "
       "parts of the spread density into clumps with world-space fBm; cells at "
       "full rest packing (1.0) are kept. erosion_size 0.001..100 is the largest "
       "clump in world units, erosion_detail 1..6 octaves, erosion_seed any int. "
       "erosion_depth 0..1 world units > 0 erodes a band under the surface of "
       "dense bodies instead (0 = thin-fog remap). resolution_multiplier 1..4 "
       "splats the fog on a grid that many times finer than the solver grid. "
       "Render-side only. Out-of-range values are rejected.");

    fluid.def("set_substance_material",
              [](const std::string& domain, const std::string& substance,
                 const std::string& material, const py::object& representation,
                 const py::object& kinematic_viscosity, const py::object& miscibility,
                 const py::object& phase) {
        std::string rep;
        const std::string* p_rep = nullptr;
        if (!representation.is_none()) { rep = py::cast<std::string>(representation); p_rep = &rep; }
        float visc_val = 0.0f; const float* p_visc = nullptr;
        if (!kinematic_viscosity.is_none()) {
            visc_val = py::cast<float>(kinematic_viscosity); p_visc = &visc_val;
        }
        float misc_val = 0.0f; const float* p_misc = nullptr;
        if (!miscibility.is_none()) {
            misc_val = py::cast<float>(miscibility); p_misc = &misc_val;
        }
        std::string phase_val; const std::string* p_phase = nullptr;
        if (!phase.is_none()) { phase_val = py::cast<std::string>(phase); p_phase = &phase_val; }
        requireResult(rtapi::setFluidSubstanceMaterial(domain, substance, material,
                                                       p_rep, p_visc, p_misc, p_phase));
    }, py::arg("domain"), py::arg("substance"), py::arg("material") = std::string(),
       py::arg("representation") = py::none(),
       py::arg("kinematic_viscosity") = py::none(),
       py::arg("miscibility") = py::none(),
       py::arg("phase") = py::none());

    fluid.def("set_param", [](const std::string& domain, const py::kwargs& kwargs) {
        // Retired 2026-11-11 (liquid + MPM always on the liquid's own clock):
        // refused before anything is applied.
        if (kwargs.contains("matter_liquid_multirate"))
            throw std::runtime_error("matter_liquid_multirate was removed: liquid + MPM "
                                     "domains always run the liquid on its own clock");
        Vec3 dmin_val; const Vec3* p_dmin = nullptr;
        if (kwargs.contains("domain_min")) { dmin_val = vec3FromPython(kwargs["domain_min"]); p_dmin = &dmin_val; }

        Vec3 dmax_val; const Vec3* p_dmax = nullptr;
        if (kwargs.contains("domain_max")) { dmax_val = vec3FromPython(kwargs["domain_max"]); p_dmax = &dmax_val; }

        float vs_val = 0.0f; const float* p_vs = nullptr;
        if (kwargs.contains("voxel_size")) { vs_val = py::cast<float>(kwargs["voxel_size"]); p_vs = &vs_val; }

        std::string rm_val; const std::string* p_rm = nullptr;
        if (kwargs.contains("render_mode")) { rm_val = py::cast<std::string>(kwargs["render_mode"]); p_rm = &rm_val; }

        std::string dev_val; const std::string* p_dev = nullptr;
        if (kwargs.contains("backend") || kwargs.contains("device")) {
            dev_val = kwargs.contains("backend") ? py::cast<std::string>(kwargs["backend"]) : py::cast<std::string>(kwargs["device"]);
            p_dev = &dev_val;
        }

        std::string bound_val; const std::string* p_bound = nullptr;
        if (kwargs.contains("boundary")) { bound_val = py::cast<std::string>(kwargs["boundary"]); p_bound = &bound_val; }

        std::string substance_val; const std::string* p_substance = nullptr;
        if (kwargs.contains("default_substance")) {
            substance_val = py::cast<std::string>(kwargs["default_substance"]);
            p_substance = &substance_val;
        }
        // The domain's physics moved to its default substance. Refused, not
        // ignored, so a script cannot keep running against values it no
        // longer controls (same list as the IPC fluid.set_param).
        static const char* kMovedToSubstance[][2] = {
            {"preset", "default_substance (a substance name; rt.substance.list())"},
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
            if (kwargs.contains(moved[0])) {
                throw std::runtime_error(std::string("'") + moved[0] +
                    "' is a property of the domain's substance now: rt.substance.derive(...), "
                    "rt.substance.set(name, {'" + moved[1] + "': ...}), then "
                    "set_param(domain, default_substance=name)");
            }
        }

        // No `viscosity` alias on purpose: it used to be a unitless 0..200 dial
        // and is now m^2/s, so silently accepting the old keyword would turn a
        // script's honey into lava. Reject it with the conversion spelled out.
        if (kwargs.contains("viscosity")) {
            throw std::runtime_error(
                "'viscosity' was removed: derive a substance and use substance.set "
                "liquid_kinematic_viscosity in m^2/s, then select default_substance. "
                "The old value was unitless and is not convertible.");
        }

        int sweeps_val = 0; const int* p_sweeps = nullptr;
        if (kwargs.contains("viscosity_sweeps")) { sweeps_val = py::cast<int>(kwargs["viscosity_sweeps"]); p_sweeps = &sweeps_val; }

        float slip_val = 0.0f; const float* p_slip = nullptr;
        if (kwargs.contains("viscosity_wall_slip")) { slip_val = py::cast<float>(kwargs["viscosity_wall_slip"]); p_slip = &slip_val; }

        // Material name shading the SurfaceSDF isosurface; "" = built-in dielectric.
        std::string surf_mat_val; const std::string* p_surf_mat = nullptr;
        if (kwargs.contains("surface_material")) { surf_mat_val = py::cast<std::string>(kwargs["surface_material"]); p_surf_mat = &surf_mat_val; }

        float surface_offset_val = 0.0f; const float* p_surface_offset = nullptr;
        if (kwargs.contains("surface_offset_voxels")) {
            surface_offset_val = py::cast<float>(kwargs["surface_offset_voxels"]);
            p_surface_offset = &surface_offset_val;
        }

        // Procedural porosity on the SDF isosurface (crumb / aeration).
        float pore_amt_val = 0.0f; const float* p_pore_amt = nullptr;
        if (kwargs.contains("pore_amount")) { pore_amt_val = py::cast<float>(kwargs["pore_amount"]); p_pore_amt = &pore_amt_val; }
        float pore_scl_val = 0.0f; const float* p_pore_scl = nullptr;
        if (kwargs.contains("pore_scale")) { pore_scl_val = py::cast<float>(kwargs["pore_scale"]); p_pore_scl = &pore_scl_val; }
        float pore_det_val = 0.0f; const float* p_pore_det = nullptr;
        if (kwargs.contains("pore_detail")) { pore_det_val = py::cast<float>(kwargs["pore_detail"]); p_pore_det = &pore_det_val; }

        bool enabled_val = false; const bool* p_enabled = nullptr;
        if (kwargs.contains("enabled")) { enabled_val = py::cast<bool>(kwargs["enabled"]); p_enabled = &enabled_val; }

        bool visible_val = false; const bool* p_visible = nullptr;
        if (kwargs.contains("visible")) { visible_val = py::cast<bool>(kwargs["visible"]); p_visible = &visible_val; }

        // Coordinate space for every isosurface pattern. By NAME, matching the
        // IPC vocabulary and the read-back, so a script never keeps an enum
        // table of its own; an int is still accepted for wire symmetry.
        int coord_val = 0; const int* p_coord = nullptr;
        if (kwargs.contains("coord_space")) {
            const py::object cs = kwargs["coord_space"];
            if (py::isinstance<py::str>(cs)) {
                const std::string name = py::cast<std::string>(cs);
                coord_val = (name == "domain") ? 1 : (name == "world") ? 2 : 0;
            } else {
                coord_val = py::cast<int>(cs);
            }
            p_coord = &coord_val;
        }
        int uvw_period = 0; const int* p_uvw_period = nullptr;
        if (kwargs.contains("uvw_refresh_period")) {
            uvw_period = py::cast<int>(kwargs["uvw_refresh_period"]);
            p_uvw_period = &uvw_period;
        }

        // Solid-phase coupling. The master switch is the control that answers
        // "is the solid causing this?" without destroying the authoring under
        // test, so it has to be reachable from a script like everything else.
        bool solid_phase_val = false; const bool* p_solid_phase = nullptr;
        if (kwargs.contains("solid_phase")) {
            solid_phase_val = py::cast<bool>(kwargs["solid_phase"]);
            p_solid_phase = &solid_phase_val;
        }
        float solid_fill_val = 0.0f; const float* p_solid_fill = nullptr;
        if (kwargs.contains("solid_phase_fill")) {
            solid_fill_val = py::cast<float>(kwargs["solid_phase_fill"]);
            p_solid_fill = &solid_fill_val;
        }

        int granular_max_solver_substeps=0; const int* p_granular_max_solver_substeps=nullptr;
        if(kwargs.contains("granular_max_solver_substeps")){granular_max_solver_substeps=py::cast<int>(kwargs["granular_max_solver_substeps"]);p_granular_max_solver_substeps=&granular_max_solver_substeps;}

        // Same split as the IPC fluid.set_param: surface + thermal keys go to
        // their own API calls, applied after the main update (a default
        // substance's hints in the same call must not undo explicit thermal keys).
        rtapi::FluidSurfaceDetailPatch surface_patch;
        bool has_surface_patch = false;
        if(kwargs.contains("surface_resolution_multiplier")){surface_patch.surface_resolution_multiplier=py::cast<int>(kwargs["surface_resolution_multiplier"]);has_surface_patch=true;}
        if(kwargs.contains("kernel_radius_voxels")){surface_patch.kernel_radius_voxels=py::cast<float>(kwargs["kernel_radius_voxels"]);has_surface_patch=true;}
        if(kwargs.contains("particle_radius_voxels")){surface_patch.particle_radius_voxels=py::cast<float>(kwargs["particle_radius_voxels"]);has_surface_patch=true;}
        if(kwargs.contains("narrow_band_voxels")){surface_patch.narrow_band_voxels=py::cast<float>(kwargs["narrow_band_voxels"]);has_surface_patch=true;}
        if(kwargs.contains("smoothing_iterations")){surface_patch.smoothing_iterations=py::cast<int>(kwargs["smoothing_iterations"]);has_surface_patch=true;}
        if(kwargs.contains("anisotropy_enabled")){surface_patch.anisotropy_enabled=py::cast<bool>(kwargs["anisotropy_enabled"]);has_surface_patch=true;}
        if(kwargs.contains("anisotropy_radius_voxels")){surface_patch.anisotropy_radius_voxels=py::cast<float>(kwargs["anisotropy_radius_voxels"]);has_surface_patch=true;}
        if(kwargs.contains("anisotropy_max_stretch")){surface_patch.anisotropy_max_stretch=py::cast<float>(kwargs["anisotropy_max_stretch"]);has_surface_patch=true;}
        if(kwargs.contains("anisotropy_neighbor_min")){surface_patch.anisotropy_neighbor_min=py::cast<int>(kwargs["anisotropy_neighbor_min"]);has_surface_patch=true;}
        if(kwargs.contains("position_smoothing")){surface_patch.position_smoothing=py::cast<float>(kwargs["position_smoothing"]);has_surface_patch=true;}
        if(kwargs.contains("surface_gpu")){surface_patch.surface_gpu=py::cast<bool>(kwargs["surface_gpu"]);has_surface_patch=true;}
        rtapi::FluidThermalPatch thermal_patch;
        bool has_thermal_patch = false;
        if(kwargs.contains("thermal_liquid_enabled")){thermal_patch.enabled=py::cast<bool>(kwargs["thermal_liquid_enabled"]);has_thermal_patch=true;}
        if(kwargs.contains("thermal_air_cooling_rate")||kwargs.contains("thermal_contact_cooling_rate")){
            throw std::runtime_error("thermal_air_cooling_rate / thermal_contact_cooling_rate were removed: walls and air are films against each parcel's heat capacity (500 / 20 W/(m^2 K)); a Thermal field's strength is forcefield thermal_rate_per_s. The old 1/s rates have no successor.");
        }
        if(kwargs.contains("fog_autoconversion_kg_m3")){thermal_patch.fog_autoconversion_kg_m3=py::cast<float>(kwargs["fog_autoconversion_kg_m3"]);has_thermal_patch=true;}
        if(kwargs.contains("fog_autoconversion_rate")){thermal_patch.fog_autoconversion_rate=py::cast<float>(kwargs["fog_autoconversion_rate"]);has_thermal_patch=true;}
        if(kwargs.contains("fog_ceiling_kg_m3")){thermal_patch.fog_ceiling_kg_m3=py::cast<float>(kwargs["fog_ceiling_kg_m3"]);has_thermal_patch=true;}

        requireResult(rtapi::updateFluidDomain(domain, p_dmin, p_dmax, p_vs, p_rm, p_dev, p_bound, p_substance, p_sweeps, p_slip, p_surf_mat,
                                               p_surface_offset,
                                               p_pore_amt, p_pore_scl, p_pore_det, p_coord,
                                               p_uvw_period, p_solid_phase, p_solid_fill,
                                               p_enabled, p_visible,
                                               p_granular_max_solver_substeps));
        if (has_thermal_patch) requireResult(rtapi::setFluidThermal(domain, thermal_patch));
        if (kwargs.contains("pressure_iterations") || kwargs.contains("pressure_relative_residual") ||
            kwargs.contains("pressure_iterations_grid_scaled")) {
            int iter = 0; float res = 0.0f; bool scaled = true;
            const bool has_iter = kwargs.contains("pressure_iterations");
            const bool has_res = kwargs.contains("pressure_relative_residual");
            const bool has_scaled = kwargs.contains("pressure_iterations_grid_scaled");
            if (has_iter) iter = py::cast<int>(kwargs["pressure_iterations"]);
            if (has_res) res = py::cast<float>(kwargs["pressure_relative_residual"]);
            if (has_scaled) scaled = py::cast<bool>(kwargs["pressure_iterations_grid_scaled"]);
            requireResult(rtapi::setFluidPressureSolver(domain, has_iter ? &iter : nullptr,
                                                        has_res ? &res : nullptr,
                                                        has_scaled ? &scaled : nullptr));
        }
        if (kwargs.contains("max_particles"))
            requireResult(rtapi::setFluidMaxParticles(domain, py::cast<uint64_t>(kwargs["max_particles"])));
        if (kwargs.contains("max_auto_resolution"))
            requireResult(rtapi::setFluidMaxResolution(domain, py::cast<int>(kwargs["max_auto_resolution"])));
        if (has_surface_patch) requireResult(rtapi::setFluidSurfaceDetail(domain, surface_patch));
    }, py::arg("domain"),
       "Update canonical fluid parameters. Granular CFL substeps preserve authored stiffness; "
       "granular_max_solver_substeps is retained for compatibility and no longer caps them.");

    fluid.def("reset", []() {
        requireResult(rtapi::resetFluidSimulation());
    });

    fluid.def("step", [](float dt) {
        requireResult(rtapi::stepFluidSimulation(dt));
    }, py::arg("dt") = 0.0166667f);

    fluid.def("step_stats", [](const std::string& domain) {
        rtapi::FluidStepStats s;
        requireResult(rtapi::getFluidStepStats(domain, s));
        py::dict d;
        d["measured"] = s.measured;
        if (!s.measured) return d;
        d["resolution"] = py::make_tuple(s.resolution[0], s.resolution[1], s.resolution[2]);
        d["normalize_window_used"] = s.normalize_window_used;
        d["normalize_window_cells"] = s.normalize_window_cells;
        d["full_grid_cells"] = s.full_grid_cells;
        d["pressure_window_used"] = s.pressure_window_used;
        d["pressure_window_cells"] = s.pressure_window_cells;
        d["transfer_sparse_used"] = s.transfer_sparse_used;
        d["flip_sparse_used"] = s.flip_sparse_used;
        d["transfer_sparse_active_tiles"] = s.transfer_sparse_active_tiles;
        d["transfer_sparse_allocated_tiles"] = s.transfer_sparse_allocated_tiles;
        d["transfer_sparse_resident_bytes"] = s.transfer_sparse_resident_bytes;
        d["transfer_sparse_status"] = s.transfer_sparse_status;
        d["transfer_sparse_canonical"] = s.transfer_sparse_canonical;
        d["transfer_sparse_blocked"] = s.transfer_sparse_blocked;
        d["pressure_sparse_used"] = s.pressure_sparse_used;
        d["pressure_sparse_active_tiles"] = s.pressure_sparse_active_tiles;
        d["pressure_sparse_allocated_tiles"] = s.pressure_sparse_allocated_tiles;
        d["pressure_sparse_resident_bytes"] = s.pressure_sparse_resident_bytes;
        d["viscosity_sparse_used"] = s.viscosity_sparse_used;
        d["viscosity_sparse_active_tiles"] = s.viscosity_sparse_active_tiles;
        d["viscosity_sparse_allocated_tiles"] = s.viscosity_sparse_allocated_tiles;
        d["viscosity_sparse_resident_bytes"] = s.viscosity_sparse_resident_bytes;
        d["viscosity_pcg_iterations"] = s.viscosity_pcg_iterations;
        d["viscosity_pcg_relative_residual"] = s.viscosity_pcg_relative_residual;
        d["viscosity_pcg_unconverged"] = s.viscosity_pcg_unconverged;
        d["occupancy_on_gpu"] = s.occupancy_on_gpu;
        d["particle_count"] = s.particle_count;
        d["gpu_status"] = s.gpu_status;
        d["p2g_on_gpu"] = s.p2g_on_gpu;
        d["pressure_on_gpu"] = s.pressure_on_gpu;
        d["g2p_on_gpu"] = s.g2p_on_gpu;
        d["density_on_gpu"] = s.density_on_gpu;
        d["collider_query_gpu"] = s.collider_query_gpu;
        d["collider_query_ms"] = s.collider_query_ms;
        d["collider_query_error"] = s.collider_query_error;
        d["recovered_solid_particles"] = s.recovered_solid_particles;
        d["mpm_surface_pushed_particles"] = s.mpm_surface_pushed_particles;
        d["mpm_resting_particles"] = s.mpm_resting_particles;
        d["total_ms"] = s.total_ms;
        d["p2g_ms"] = s.p2g_ms;
        d["pressure_ms"] = s.pressure_ms;
        d["g2p_ms"] = s.g2p_ms;
        d["advect_ms"] = s.advect_ms;
        d["density_ms"] = s.density_ms;
        d["upload_bytes"] = s.upload_bytes;
        d["download_bytes"] = s.download_bytes;
        d["upload_calls"] = s.upload_calls;
        d["download_calls"] = s.download_calls;
        d["dispatch_calls"] = s.dispatch_calls;
        d["batch_end_calls"] = s.batch_end_calls;
        d["synchronize_calls"] = s.synchronize_calls;
        d["fence_waits"] = s.fence_waits;
        d["upload_call_ms"] = s.upload_call_ms;
        d["download_call_ms"] = s.download_call_ms;
        d["dispatch_call_ms"] = s.dispatch_call_ms;
        d["mixed_stages"] = py::module_::import("json").attr("loads")(
            RayTrophiSim::Fluid::mixedGpuStagesJson(s.mixed_stages).dump());
        d["batch_end_ms"] = s.batch_end_ms;
        d["synchronize_ms"] = s.synchronize_ms;
        return d;
    }, py::arg("domain"));

    // Gas domains share the production grid-domain implementation with
    // rt.fluid, so expose the complete lifecycle/control surface under the
    // semantically correct rt.gas namespace as well.
    gas.attr("get") = fluid.attr("get");
    gas.attr("remove_domain") = fluid.attr("remove_domain");
    gas.attr("clear") = fluid.attr("clear");
    gas.attr("set_param") = fluid.attr("set_param");
    gas.attr("reset") = fluid.attr("reset");
    gas.attr("step") = fluid.attr("step");
    rtpy::registerPressureBindings(gas);

    auto gas_settings_to_dict = [](const rtapi::GasDomainSettings& s) {
        py::dict d;
        d["quality_profile"] = s.quality_profile;
        d["resource_budget_mb"] = s.resource_budget_mb;
        d["enforce_resource_budget"] = s.enforce_resource_budget;
        d["use_sparse_tiles"] = s.use_sparse_tiles;
        d["render_to_nanovdb"] = s.render_to_nanovdb;
        d["fire_enabled"] = s.fire_enabled;
        d["ignition_temperature"] = s.ignition_temperature;
        d["burn_rate"] = s.burn_rate;
        d["heat_release"] = s.heat_release;
        d["smoke_generation"] = s.smoke_generation;
        d["flame_dissipation"] = s.flame_dissipation;
        d["fire_max_temperature"] = s.fire_max_temperature;
        d["structural_coupling_enabled"] = s.structural_coupling_enabled;
        d["structural_pressure_scale"] = s.structural_pressure_scale;
        d["structural_min_intensity"] = s.structural_min_intensity;
        d["structural_event_interval"] = s.structural_event_interval;
        d["buoyancy_heat"] = s.buoyancy_heat;
        d["buoyancy_density"] = s.buoyancy_density;
        d["ambient_stratification"] = s.ambient_stratification;
        d["inherit_atmosphere"] = s.inherit_atmosphere;
        d["effective_ambient_stratification"] = s.effective_ambient_stratification;
        d["pressure_iterations"] = s.pressure_iterations;
        d["surface_dust_enabled"] = s.surface_dust_enabled;
        d["surface_dust_threshold"] = s.surface_dust_threshold;
        d["surface_dust_emission"] = s.surface_dust_emission;
        d["surface_dust_temperature"] = s.surface_dust_temperature;
        d["surface_dust_max_density"] = s.surface_dust_max_density;
        d["surface_dust_supply"] = s.surface_dust_supply;
        d["dissipation_override"] = s.dissipation_override;
        d["density_dissipation"] = s.density_dissipation;
        d["temperature_dissipation"] = s.temperature_dissipation;
        d["fuel_dissipation"] = s.fuel_dissipation;
        d["vorticity"] = s.vorticity;
        d["fire_expansion"] = s.fire_expansion;
        d["turbulence_strength"] = s.turbulence_strength;
        d["turbulence_scale"] = s.turbulence_scale;
        d["turbulence_octaves"] = s.turbulence_octaves;
        d["turbulence_octaves_effective"] = s.turbulence_octaves_effective;
        d["turbulence_lacunarity"] = s.turbulence_lacunarity;
        d["turbulence_persistence"] = s.turbulence_persistence;
        d["turbulence_speed"] = s.turbulence_speed;
        return d;
    };
    gas.def("field_stats", [](const std::string& domain, float density_threshold, int bins) -> py::dict {
        rtapi::GasFieldStats s;
        requireResult(rtapi::measureGasFields(domain, density_threshold, bins, s));
        const auto percentiles = [](const rtapi::GasFieldPercentiles& p) {
            py::dict d;
            d["min"] = p.minimum; d["p1"] = p.p1; d["p5"] = p.p5; d["p25"] = p.p25;
            d["p50"] = p.p50; d["p75"] = p.p75; d["p95"] = p.p95; d["p99"] = p.p99;
            d["max"] = p.maximum; d["mean"] = p.mean;
            return d;
        };
        py::dict d;
        d["measured"] = s.measured;
        d["threshold"] = s.threshold;
        d["active_cells"] = s.active_cells;
        d["density"] = percentiles(s.density);
        d["density_histogram"] = s.density_histogram;
        d["flame_measured"] = s.flame_measured;
        d["burning_cells"] = s.burning_cells;
        d["flame"] = percentiles(s.flame);
        d["temperature_measured"] = s.temperature_measured;
        d["temperature_kelvin"] = percentiles(s.temperature_kelvin);
        d["temperature_histogram"] = s.temperature_histogram;
        d["emission_measured"] = s.emission_measured;
        d["ramp_coordinate"] = percentiles(s.ramp_coordinate);
        d["ramp_histogram"] = s.ramp_histogram;
        d["emission_luminance"] = percentiles(s.emission_luminance);
        d["voxel_optical_depth"] = percentiles(s.voxel_optical_depth);
        d["emitting_cells"] = s.emitting_cells;
        d["limited_cells"] = s.limited_cells;
        return d;
    }, py::arg("domain"), py::arg("density_threshold") = 0.01f, py::arg("bins") = 64,
       "Distribution of a live gas field and of the same cells through the emission chain. "
       "Check measured, temperature_measured and emission_measured first.");
    gas.def("fit_temperature_range", [](const std::string& domain, float low_percentile,
                                        float high_percentile, float floor_kelvin,
                                        float median_target, bool fit_gamma) -> py::dict {
        rtapi::GasTemperatureFitRequest request;
        request.low_percentile = low_percentile;
        request.high_percentile = high_percentile;
        request.floor_kelvin = floor_kelvin;
        request.median_target = median_target;
        request.fit_gamma = fit_gamma;
        rtapi::GasTemperatureFit f;
        requireResult(rtapi::fitGasTemperatureRange(domain, request, f));
        py::dict d;
        d["temperature_min"] = f.temperature_min;
        d["temperature_max"] = f.temperature_max;
        d["temperature_gamma"] = f.temperature_gamma;
        d["median_before_gamma"] = f.median_before_gamma;
        d["cells"] = f.cells;
        return d;
    }, py::arg("domain"), py::arg("low_percentile") = 1.0f, py::arg("high_percentile") = 99.5f,
       py::arg("floor_kelvin") = 800.0f, py::arg("median_target") = 0.5f,
       py::arg("fit_gamma") = true,
       "Fit the material's temperature range and gamma to the current field. Writes once.");
    gas.def("measure_plume", [](const std::string& domain, float density_threshold) -> py::dict {
        rtapi::GasPlumeMeasurement m;
        requireResult(rtapi::measureGasPlume(domain, density_threshold, m));
        py::dict d;
        // ★ Check `measured` before anything else: every extent below reads 0
        // both for an empty domain and for one that could not be sampled.
        d["measured"] = m.measured;
        d["threshold"] = m.threshold;
        d["active_cells"] = m.active_cells;
        d["total_cells"] = m.total_cells;
        d["fill_fraction"] = m.fill_fraction;
        d["bounds_min"] = py::make_tuple(m.bounds_min.x, m.bounds_min.y, m.bounds_min.z);
        d["bounds_max"] = py::make_tuple(m.bounds_max.x, m.bounds_max.y, m.bounds_max.z);
        d["centroid"] = py::make_tuple(m.centroid.x, m.centroid.y, m.centroid.z);
        d["top_above_floor"] = m.top_above_floor;
        d["centroid_above_floor"] = m.centroid_above_floor;
        d["max_width"] = m.max_width;
        d["max_width_height"] = m.max_width_height;
        d["peak_temperature"] = m.peak_temperature;
        d["mean_temperature"] = m.mean_temperature;
        d["touching_ceiling"] = m.touching_ceiling;
        d["pressure_measured"] = m.pressure_measured;
        d["pressure_min"] = m.pressure_min;
        d["pressure_max"] = m.pressure_max;
        d["pressure_min_height"] = m.pressure_min_height;
        return d;
    }, py::arg("domain"), py::arg("density_threshold") = 0.01f,
       "Measure the live gas field: plume extent, cap height above the domain "
       "floor, widest slice and its height, peak/mean heat, and whether the "
       "plume is clipped by the domain lid.");

    gas.def("get_settings", [gas_settings_to_dict](const std::string& domain) {
        rtapi::GasDomainSettings settings;
        requireResult(rtapi::getGasDomainSettings(domain, settings));
        return gas_settings_to_dict(settings);
    }, py::arg("domain"));
    gas.def("set_settings", [](const std::string& domain, const py::kwargs& kwargs) {
        rtapi::GasDomainSettings s;
        requireResult(rtapi::getGasDomainSettings(domain, s));
#define RT_GAS_KW(name, type) if (kwargs.contains(#name)) s.name = py::cast<type>(kwargs[#name])
        RT_GAS_KW(quality_profile, std::string);
        RT_GAS_KW(resource_budget_mb, uint32_t);
        RT_GAS_KW(enforce_resource_budget, bool);
        RT_GAS_KW(use_sparse_tiles, bool);
        RT_GAS_KW(render_to_nanovdb, bool);
        RT_GAS_KW(fire_enabled, bool);
        RT_GAS_KW(ignition_temperature, float);
        RT_GAS_KW(burn_rate, float);
        RT_GAS_KW(heat_release, float);
        RT_GAS_KW(smoke_generation, float);
        RT_GAS_KW(flame_dissipation, float);
        RT_GAS_KW(fire_max_temperature, float);
        RT_GAS_KW(structural_coupling_enabled, bool);
        RT_GAS_KW(structural_pressure_scale, float);
        RT_GAS_KW(structural_min_intensity, float);
        RT_GAS_KW(structural_event_interval, float);
        RT_GAS_KW(buoyancy_heat, float);
        RT_GAS_KW(buoyancy_density, float);
        RT_GAS_KW(ambient_stratification, float);
        RT_GAS_KW(inherit_atmosphere, bool);
        RT_GAS_KW(pressure_iterations, int);
        RT_GAS_KW(surface_dust_enabled, bool);
        RT_GAS_KW(surface_dust_threshold, float);
        RT_GAS_KW(surface_dust_emission, float);
        RT_GAS_KW(surface_dust_temperature, float);
        RT_GAS_KW(surface_dust_max_density, float);
        RT_GAS_KW(surface_dust_supply, float);
        RT_GAS_KW(dissipation_override, bool);
        RT_GAS_KW(density_dissipation, float);
        RT_GAS_KW(temperature_dissipation, float);
        RT_GAS_KW(fuel_dissipation, float);
        RT_GAS_KW(vorticity, float);
        RT_GAS_KW(fire_expansion, float);
        RT_GAS_KW(turbulence_strength, float);
        RT_GAS_KW(turbulence_scale, float);
        RT_GAS_KW(turbulence_octaves, int);
        RT_GAS_KW(turbulence_lacunarity, float);
        RT_GAS_KW(turbulence_persistence, float);
        RT_GAS_KW(turbulence_speed, float);
#undef RT_GAS_KW
        requireResult(rtapi::updateGasDomainSettings(domain, s));
    }, py::arg("domain"));

    // Volume appearance. Without this a script could enable fire and still get
    // flat grey smoke, because the default shader has no blackbody emission.
    auto gas_shader_to_dict = [](const rtapi::GasShaderSettings& s) {
        py::dict d;
        d["preset"] = s.preset;
        d["density_multiplier"] = s.density_multiplier;
        d["density_cutoff"] = s.density_cutoff;
        d["blackbody_intensity"] = s.blackbody_intensity;
        d["temperature_min"] = s.temperature_min;
        d["temperature_max"] = s.temperature_max;
        d["scattering_coefficient"] = s.scattering_coefficient;
        d["absorption_coefficient"] = s.absorption_coefficient;
        d["voxel_step_multiplier"] = s.voxel_step_multiplier;
        d["max_steps"] = s.max_steps;
        d["shadow_steps"] = s.shadow_steps;
        d["shadow_stride"] = s.shadow_stride;
        d["shadow_strength"] = s.shadow_strength;
        d["random_walk"] = s.random_walk;
        d["random_walk_max_events"] = s.random_walk_max_events;
        d["random_walk_exact_events"] = s.random_walk_exact_events;
        return d;
    };
    gas.def("step_stats", [](const std::string& domain) {
        rtapi::GasStepStats s;
        requireResult(rtapi::getGasStepStats(domain, s));
        py::dict d;
        d["measured"] = s.measured;
        d["inventory_transport"] = s.inventory_transport;
        d["inventory_step_held"] = s.inventory_step_held;
        d["inventory_error"] = s.inventory_error;
        if (!s.measured) return d;
        d["resolution"] = py::make_tuple(s.resolution[0], s.resolution[1], s.resolution[2]);
        d["total_ms"] = s.total_ms;
        d["voxelize_ms"] = s.voxelize_ms;
        d["inventory_advection_ms"] = s.inventory_advection_ms;
        d["inventory_grid_upload_bytes"] = s.inventory_grid_upload_bytes;
        d["inventory_grid_download_bytes"] = s.inventory_grid_download_bytes;
        d["inventory_snapshot_download_bytes"] = s.inventory_snapshot_download_bytes;
        d["inventory_query_download_bytes"] = s.inventory_query_download_bytes;
        d["analysis_ms"] = s.analysis_ms;
        d["gpu_collider_source_ms"] = s.gpu_collider_source_ms;
        d["gpu_msf_ms"] = s.gpu_msf_ms;
        d["gpu_surface_exchange_ms"] = s.gpu_surface_exchange_ms;
        d["gpu_source_upload_ms"] = s.gpu_source_upload_ms;
        d["gpu_velocity_advect_ms"] = s.gpu_velocity_advect_ms;
        d["gpu_scalar_advect_ms"] = s.gpu_scalar_advect_ms;
        d["gpu_combustion_ms"] = s.gpu_combustion_ms;
        d["gpu_body_forces_ms"] = s.gpu_body_forces_ms;
        d["gpu_dissipation_ms"] = s.gpu_dissipation_ms;
        d["gpu_pressure_ms"] = s.gpu_pressure_ms;
        d["gpu_publish_ms"] = s.gpu_publish_ms;
        d["gpu_majorant_ms"] = s.gpu_majorant_ms;
        d["gpu_host_sync_ms"] = s.gpu_host_sync_ms;
        d["gpu_surface_dust_ms"] = s.gpu_surface_dust_ms;
        d["gpu_scalar_dissipate_ms"] = s.gpu_scalar_dissipate_ms;
        d["cpu_total_ms"] = s.cpu_total_ms;
        d["cpu_advect_velocity_ms"] = s.cpu_advect_velocity_ms;
        d["cpu_advect_scalar_ms"] = s.cpu_advect_scalar_ms;
        d["cpu_boundary_ms"] = s.cpu_boundary_ms;
        d["cpu_combustion_ms"] = s.cpu_combustion_ms;
        d["cpu_surface_dust_ms"] = s.cpu_surface_dust_ms;
        d["cpu_buoyancy_ms"] = s.cpu_buoyancy_ms;
        d["cpu_force_fields_ms"] = s.cpu_force_fields_ms;
        d["cpu_vorticity_ms"] = s.cpu_vorticity_ms;
        d["cpu_turbulence_ms"] = s.cpu_turbulence_ms;
        d["cpu_dissipation_ms"] = s.cpu_dissipation_ms;
        d["cpu_pressure_ms"] = s.cpu_pressure_ms;
        d["max_density"] = s.max_density;
        d["max_temperature"] = s.max_temperature;
        d["max_speed"] = s.max_speed;
        d["cfl"] = s.cfl;
        d["cell_count"] = s.cell_count;
        d["active_density_cells"] = s.active_density_cells;
        d["active_blocks"] = s.active_blocks;
        d["total_blocks"] = s.total_blocks;
        d["grid_memory_bytes"] = s.grid_memory_bytes;
        d["burning_cells"] = s.burning_cells;
        d["combustion_measured"] = s.combustion_measured;
        d["combustion_burning_cells"] = s.combustion_burning_cells;
        d["combustion_inerted_cells"] = s.combustion_inerted_cells;
        d["combustion_steam_masked_cells"] = s.combustion_steam_masked_cells;
        d["combustion_min_oxygen_fraction"] = s.combustion_min_oxygen_fraction;
        d["combustion_burned_fuel"] = s.combustion_burned_fuel;
        d["solid_cells"] = s.solid_cells;
        d["liquid_boundary_cells"] = s.liquid_boundary_cells;
        d["liquid_boundary_mean_velocity"] =
            vec3ToPython(s.liquid_boundary_mean_velocity);
        return d;
    }, py::arg("domain"));
    gas.def("get_shader", [gas_shader_to_dict](const std::string& domain) {
        rtapi::GasShaderSettings s;
        requireResult(rtapi::getGasShaderSettings(domain, s));
        return gas_shader_to_dict(s);
    }, py::arg("domain"));
    gas.def("set_shader", [](const std::string& domain, const py::kwargs& kwargs) {
        rtapi::GasShaderSettings s;
        requireResult(rtapi::getGasShaderSettings(domain, s));
        // An omitted preset keeps the current look and only applies the
        // individual overrides below; passing one re-bases from that preset.
        if (!kwargs.contains("preset")) s.preset.clear();
#define RT_GASSHADER_KW(name, type) if (kwargs.contains(#name)) s.name = py::cast<type>(kwargs[#name])
        RT_GASSHADER_KW(preset, std::string);
        RT_GASSHADER_KW(density_multiplier, float);
        RT_GASSHADER_KW(density_cutoff, float);
        RT_GASSHADER_KW(blackbody_intensity, float);
        RT_GASSHADER_KW(temperature_min, float);
        RT_GASSHADER_KW(temperature_max, float);
        RT_GASSHADER_KW(scattering_coefficient, float);
        RT_GASSHADER_KW(absorption_coefficient, float);
        RT_GASSHADER_KW(voxel_step_multiplier, float);
        RT_GASSHADER_KW(max_steps, int);
        RT_GASSHADER_KW(shadow_steps, int);
        RT_GASSHADER_KW(shadow_stride, int);
        RT_GASSHADER_KW(shadow_strength, float);
        RT_GASSHADER_KW(random_walk, bool);
        RT_GASSHADER_KW(random_walk_max_events, int);
        RT_GASSHADER_KW(random_walk_exact_events, int);
#undef RT_GASSHADER_KW
        requireResult(rtapi::updateGasShaderSettings(domain, s));
    }, py::arg("domain"));

    // Thermal environment of a gas or liquid domain (IPC fluid.get/set_environment).
    fluid.def("get_environment", [](const std::string& domain) {
        rtapi::DomainEnvironmentInfo e;
        requireResult(rtapi::getDomainEnvironment(domain, e));
        py::dict d;
        d["override_enabled"] = e.override_enabled;
        d["ambient_kelvin"] = e.ambient_kelvin;
        d["oxygen"] = e.oxygen;
        d["effective_ambient_kelvin"] = e.effective_ambient_kelvin;
        d["effective_oxygen"] = e.effective_oxygen;
        d["world_ambient_kelvin"] = e.world_ambient_kelvin;
        d["world_oxygen"] = e.world_oxygen;
        return d;
    }, py::arg("domain"),
       "The domain's thermal environment: its override and the effective values "
       "the solvers read (world default when not overriding).");
    fluid.def("set_environment", [](const std::string& domain, const py::object& override_enabled,
                                    const py::object& ambient_kelvin, const py::object& oxygen) {
        std::optional<bool> o;
        std::optional<float> k, ox;
        if (!override_enabled.is_none()) o = py::cast<bool>(override_enabled);
        if (!ambient_kelvin.is_none()) k = py::cast<float>(ambient_kelvin);
        if (!oxygen.is_none()) ox = py::cast<float>(oxygen);
        requireResult(rtapi::setDomainEnvironment(domain, o, k, ox));
    }, py::arg("domain"), py::arg("override_enabled") = py::none(),
       py::arg("ambient_kelvin") = py::none(), py::arg("oxygen") = py::none(),
       "Override the world ambient (K) and oxygen (0..1) inside this domain; "
       "omitted arguments are unchanged.");

    // Determinism fingerprint (IPC fluid.state_digest). Hashes as hex strings.
    fluid.def("state_digest", [](const std::string& domain) {
        rtapi::FluidStateDigest dg;
        requireResult(rtapi::getFluidStateDigest(domain, dg));
        auto hex = [](uint64_t v) { char b[17]; std::snprintf(b, sizeof(b), "%016llx",
                                    static_cast<unsigned long long>(v)); return std::string(b); };
        py::dict d;
        d["live"] = dg.live; d["particles"] = dg.particles;
        d["position_hash"] = hex(dg.position_hash); d["velocity_hash"] = hex(dg.velocity_hash);
        d["centroid"] = py::make_tuple(dg.centroid[0], dg.centroid[1], dg.centroid[2]);
        d["mean_speed"] = dg.mean_speed;
        d["bounds_measured"] = dg.bounds_measured;
        d["bounds_min"] = py::make_tuple(dg.bounds_min[0], dg.bounds_min[1], dg.bounds_min[2]);
        d["bounds_max"] = py::make_tuple(dg.bounds_max[0], dg.bounds_max[1], dg.bounds_max[2]);
        d["bounds_p05"] = py::make_tuple(dg.bounds_p05[0], dg.bounds_p05[1], dg.bounds_p05[2]);
        d["bounds_p95"] = py::make_tuple(dg.bounds_p95[0], dg.bounds_p95[1], dg.bounds_p95[2]);
        d["whitewater_particles"] = dg.whitewater_particles;
        d["whitewater_position_hash"] = hex(dg.whitewater_position_hash);
        return d;
    }, py::arg("domain"), "Bit-exact fingerprint of the live particle state (determinism probes).");

    // GPU surface builder vs the CPU reference (IPC fluid.surface_parity).
    fluid.def("surface_parity", [](const std::string& domain) {
        rtapi::FluidSurfaceParity p;
        requireResult(rtapi::getFluidSurfaceParity(domain, p));
        py::dict d;
        d["live"] = p.live; d["gpu_ok"] = p.gpu_ok; d["gpu_status"] = p.gpu_status;
        d["particles"] = p.particles;
        d["grid"] = py::make_tuple(p.grid[0], p.grid[1], p.grid[2]);
        d["voxel"] = p.voxel; d["cells"] = p.cells; d["compared_cells"] = p.compared_cells;
        d["cpu_active"] = p.cpu_active; d["gpu_active"] = p.gpu_active;
        d["band_mismatch"] = p.band_mismatch; d["sign_mismatch"] = p.sign_mismatch;
        d["max_abs_phi"] = p.max_abs_phi; d["mean_abs_phi"] = p.mean_abs_phi;
        d["max_abs_phi_over_h"] = p.max_abs_phi_over_h;
        d["uvw_compared"] = p.uvw_compared; d["uvw_max_abs"] = p.uvw_max_abs;
        d["composition_cpu"] = p.composition_cpu; d["composition_gpu"] = p.composition_gpu;
        d["composition_slot_mismatch"] = p.composition_slot_mismatch;
        d["composition_weight_max_abs"] = p.composition_weight_max_abs;
        d["cpu_ms"] = p.cpu_ms; d["gpu_ms"] = p.gpu_ms;
        d["upload_bytes"] = p.upload_bytes; d["download_bytes"] = p.download_bytes;
        return d;
    }, py::arg("domain"), "GPU surface builder vs the CPU reference on the same live particles.");

    // Hottest / coldest particles with what they are (IPC fluid.particle_extremes).
    fluid.def("particle_extremes", [](const std::string& domain, int count) {
        if (count < 1 || count > 64) throw std::runtime_error("count must be 1..64");
        rtapi::FluidParticleExtremes ex;
        requireResult(rtapi::getFluidParticleExtremes(domain, static_cast<uint32_t>(count), ex));
        auto rows = [](const std::vector<rtapi::FluidParticleProbe>& list) {
            py::list out;
            for (const auto& p : list) {
                py::dict d;
                d["index"] = p.index; d["particle_id"] = p.particle_id;
                d["substance"] = p.substance; d["substance_tag"] = p.substance_tag;
                d["model"] = p.model; d["granular_transport"] = p.granular_transport;
                d["kelvin"] = p.kelvin; d["mass_fraction"] = p.mass_fraction;
                d["rest_mass_kg"] = p.rest_mass_kg;
                d["fusion_solid_fraction"] = p.fusion_solid_fraction;
                d["pore_water_kg"] = p.pore_water_kg; d["frozen"] = p.frozen;
                d["position"] = py::make_tuple(p.position[0], p.position[1], p.position[2]);
                d["velocity"] = py::make_tuple(p.velocity[0], p.velocity[1], p.velocity[2]);
                d["speed"] = p.speed; d["granular_sleeping"] = p.granular_sleeping;
                d["granular_detached"] = p.granular_detached;
                d["granular_damage"] = p.granular_damage;
                d["granular_pressure"] = p.granular_pressure;
                d["support_accel"] = p.support_accel;
                out.append(d);
            }
            return out;
        };
        py::dict d;
        d["live"] = ex.live; d["particles"] = ex.particles; d["measured"] = ex.measured;
        d["hottest"] = rows(ex.hottest); d["coldest"] = rows(ex.coldest);
        d["fastest"] = rows(ex.fastest);
        return d;
    }, py::arg("domain"), py::arg("count") = 8,
       "Hottest and coldest live particles (count 1..64 each) with substance, solver model, "
       "granular transport, mass fraction, solid share, position and velocity.");

    // Collider distance at world points (IPC fluid.sample_solid_phi).
    fluid.def("sample_solid_phi", [](const std::string& domain,
                                     const std::vector<std::array<float, 3>>& points) {
        std::vector<rtapi::FluidSolidPhiSample> samples;
        double voxel_m = 0.0;
        bool has_field = false;
        requireResult(rtapi::sampleFluidSolidPhi(domain, points, samples, voxel_m, has_field));
        py::list rows;
        for (const auto& s : samples) {
            py::dict d;
            d["ijk"] = py::make_tuple(s.ijk[0], s.ijk[1], s.ijk[2]);
            d["solid"] = s.solid; d["cell_has_phi"] = s.cell_has_phi;
            d["cell_phi"] = s.cell_phi; d["phi"] = s.phi;
            rows.append(d);
        }
        py::dict d;
        d["voxel_m"] = voxel_m; d["has_phi_field"] = has_field; d["samples"] = rows;
        return d;
    }, py::arg("domain"), py::arg("points"),
       "Collider signed distance (m, < 0 inside) the MPM grid contact reads, at 1..4096 "
       "world points: cell mask, cell-centre distance and the trilinear value.");

    // Hottest / most vapour-laden gas cells (IPC fluid.gas_cell_extremes).
    fluid.def("gas_cell_extremes", [](const std::string& domain, int count) {
        if (count < 1 || count > 64) throw std::runtime_error("count must be 1..64");
        rtapi::FluidGasCellExtremes ex;
        requireResult(rtapi::getFluidGasCellExtremes(domain, static_cast<uint32_t>(count), ex));
        auto rows = [](const std::vector<rtapi::FluidGasCellProbe>& list) {
            py::list out;
            for (const auto& p : list) {
                py::dict d;
                d["cell"] = p.cell;
                d["ijk"] = py::make_tuple(p.ijk[0], p.ijk[1], p.ijk[2]);
                d["center"] = py::make_tuple(p.center[0], p.center[1], p.center[2]);
                d["virtual_kelvin"] = p.virtual_kelvin; d["air_kelvin"] = p.air_kelvin;
                d["vapour_kg"] = p.vapour_kg; d["vapour_kg_m3"] = p.vapour_kg_m3;
                d["pure_vapour_kg_m3"] = p.pure_vapour_kg_m3;
                d["condensate_kg"] = p.condensate_kg; d["rain_kg"] = p.rain_kg;
                d["rain_kelvin"] = p.rain_kelvin; d["foreign_kg"] = p.foreign_kg;
                d["energy_j"] = p.energy_j; d["solid"] = p.solid;
                out.append(d);
            }
            return out;
        };
        py::dict d;
        d["live"] = ex.live; d["inventory"] = ex.inventory;
        d["condensable_substance"] = ex.condensable_substance;
        d["cells"] = ex.cells; d["voxel_m"] = ex.voxel_m;
        d["max_vapour_over_pure"] = ex.max_vapour_over_pure;
        d["hottest"] = rows(ex.hottest); d["most_vapour"] = rows(ex.most_vapour);
        return d;
    }, py::arg("domain"), py::arg("count") = 8,
       "Hottest (air T) and most vapour-laden gas cells (count 1..64 each) with Tv, T, "
       "vapour against 1 atm of pure vapour, fog, rain and its temperature.");

    // Whitewater (IPC fluid.get_whitewater / set_whitewater).
    fluid.def("get_whitewater", [](const std::string& domain) {
        RayTrophiSim::Fluid::FoamParams p;
        rtapi::WhitewaterStats st;
        requireResult(rtapi::getFluidWhitewater(domain, p, st));
        py::dict d;
        d["enabled"] = p.enabled;
        d["max_foam"] = static_cast<uint64_t>(p.max_foam);
        d["volume_color"] = py::make_tuple(p.volume_color.x, p.volume_color.y, p.volume_color.z);
        d["trapped_air_rate"] = p.trapped_air_rate;
        d["wave_crest_rate"] = p.wave_crest_rate;
        d["ta_min"] = p.ta_min;
        d["ta_max"] = p.ta_max;
        d["wc_min"] = p.wc_min;
        d["wc_max"] = p.wc_max;
        d["ke_min"] = p.ke_min;
        d["ke_max"] = p.ke_max;
        d["crest_cos"] = p.crest_cos;
        d["neighbor_radius_voxels"] = p.neighbor_radius_voxels;
        d["lifetime"] = p.lifetime;
        d["buoyancy"] = p.buoyancy;
        d["fluid_drag"] = p.fluid_drag;
        d["spray_drag"] = p.spray_drag;
        d["spawn_jitter_voxels"] = p.spawn_jitter_voxels;
        d["volume_opacity"] = p.volume_opacity;
        d["volume_bubble_strength"] = p.volume_bubble_strength;
        d["volume_spray_strength"] = p.volume_spray_strength;
        d["volume_density"] = p.volume_density;
        d["spray_max_neighbors"] = p.spray_max_neighbors;
        d["bubble_min_neighbors"] = p.bubble_min_neighbors;
        py::dict s;
        s["live"] = st.live; s["alive"] = st.alive; s["spray"] = st.spray;
        s["foam"] = st.foam; s["bubble"] = st.bubble; s["spawned"] = st.spawned;
        s["gen_ms"] = st.gen_ms; s["advect_ms"] = st.advect_ms;
        s["crit_on_gpu"] = st.crit_on_gpu; s["neigh_on_gpu"] = st.neigh_on_gpu;
        s["inputs_current"] = st.inputs_current;
        s["overflow_fallback"] = st.overflow_fallback;
        s["bin_cells"] = st.bin_cells;
        s["bin_bytes"] = st.bin_bytes;
        s["input_ms"] = st.input_ms;
        s["in_sdf"] = st.in_sdf; s["in_splat"] = st.in_splat;
        s["in_fog"] = st.in_fog; s["hidden"] = st.hidden;
        d["stats"] = s;
        py::dict views;
        views["spray"] = st.spray_view; views["foam"] = st.foam_view; views["bubble"] = st.bubble_view;
        d["views"] = views;
        return d;
    }, py::arg("domain"), "Whitewater settings of a liquid domain plus live counts and timings.");
    fluid.def("set_whitewater", [](const std::string& domain, const py::kwargs& kwargs) {
        RayTrophiSim::Fluid::FoamParams p;
        rtapi::WhitewaterStats st;
        requireResult(rtapi::getFluidWhitewater(domain, p, st));
        bool any = false;
        if (kwargs.contains("enabled")) { p.enabled = py::cast<bool>(kwargs["enabled"]); any = true; }
        if (kwargs.contains("max_foam")) { p.max_foam = py::cast<std::size_t>(kwargs["max_foam"]); any = true; }
        if (kwargs.contains("render_mode"))
            throw py::value_error("render_mode was removed: whitewater follows the label routes "
                                  "(fluid.set_label_views spray/foam/bubble)");
        if (kwargs.contains("volume_color")) {
            auto c = py::cast<std::vector<float>>(kwargs["volume_color"]);
            if (c.size() != 3) throw py::value_error("volume_color needs 3 floats");
            p.volume_color = Vec3(c[0], c[1], c[2]); any = true;
        }
        if (kwargs.contains("trapped_air_rate")) { p.trapped_air_rate = py::cast<float>(kwargs["trapped_air_rate"]); any = true; }
        if (kwargs.contains("wave_crest_rate")) { p.wave_crest_rate = py::cast<float>(kwargs["wave_crest_rate"]); any = true; }
        if (kwargs.contains("ta_min")) { p.ta_min = py::cast<float>(kwargs["ta_min"]); any = true; }
        if (kwargs.contains("ta_max")) { p.ta_max = py::cast<float>(kwargs["ta_max"]); any = true; }
        if (kwargs.contains("wc_min")) { p.wc_min = py::cast<float>(kwargs["wc_min"]); any = true; }
        if (kwargs.contains("wc_max")) { p.wc_max = py::cast<float>(kwargs["wc_max"]); any = true; }
        if (kwargs.contains("ke_min")) { p.ke_min = py::cast<float>(kwargs["ke_min"]); any = true; }
        if (kwargs.contains("ke_max")) { p.ke_max = py::cast<float>(kwargs["ke_max"]); any = true; }
        if (kwargs.contains("crest_cos")) { p.crest_cos = py::cast<float>(kwargs["crest_cos"]); any = true; }
        if (kwargs.contains("neighbor_radius_voxels")) { p.neighbor_radius_voxels = py::cast<float>(kwargs["neighbor_radius_voxels"]); any = true; }
        if (kwargs.contains("lifetime")) { p.lifetime = py::cast<float>(kwargs["lifetime"]); any = true; }
        if (kwargs.contains("buoyancy")) { p.buoyancy = py::cast<float>(kwargs["buoyancy"]); any = true; }
        if (kwargs.contains("fluid_drag")) { p.fluid_drag = py::cast<float>(kwargs["fluid_drag"]); any = true; }
        if (kwargs.contains("spray_drag")) { p.spray_drag = py::cast<float>(kwargs["spray_drag"]); any = true; }
        if (kwargs.contains("spawn_jitter_voxels")) { p.spawn_jitter_voxels = py::cast<float>(kwargs["spawn_jitter_voxels"]); any = true; }
        if (kwargs.contains("volume_opacity")) { p.volume_opacity = py::cast<float>(kwargs["volume_opacity"]); any = true; }
        if (kwargs.contains("volume_bubble_strength")) { p.volume_bubble_strength = py::cast<float>(kwargs["volume_bubble_strength"]); any = true; }
        if (kwargs.contains("volume_spray_strength")) { p.volume_spray_strength = py::cast<float>(kwargs["volume_spray_strength"]); any = true; }
        if (kwargs.contains("volume_density")) { p.volume_density = py::cast<float>(kwargs["volume_density"]); any = true; }
        if (kwargs.contains("spray_max_neighbors")) { p.spray_max_neighbors = py::cast<int>(kwargs["spray_max_neighbors"]); any = true; }
        if (kwargs.contains("bubble_min_neighbors")) { p.bubble_min_neighbors = py::cast<int>(kwargs["bubble_min_neighbors"]); any = true; }
        if (!any) throw py::value_error("no whitewater key given");
        requireResult(rtapi::setFluidWhitewater(domain, p));
    }, py::arg("domain"), "Edit whitewater settings by keyword; omitted keys are unchanged.");

    // Where each state label is drawn (IPC fluid.set_label_views). The current
    // table is fluid.get(domain)["label_routes"].
    fluid.def("set_label_views", [](const std::string& domain, const py::dict& routes, bool reset) {
        std::vector<std::pair<std::string, std::string>> r;
        for (auto item : routes)
            r.emplace_back(py::cast<std::string>(item.first), py::cast<std::string>(item.second));
        requireResult(rtapi::setFluidLabelRoutes(domain, r, reset));
    }, py::arg("domain"), py::arg("routes") = py::dict(), py::arg("reset") = false,
       "Route state labels to views, e.g. {'spray': 'hidden'}. Routes: follow, sdf, "
       "splat, fog, hidden. reset=True restores the default table first.");

    // Liquid body behind the SurfaceSDF isosurface
    // (IPC fluid.get_surface_interior / set_surface_interior).
    fluid.def("get_surface_interior", [](const std::string& domain) {
        rtapi::FluidSurfaceInteriorSettings s;
        requireResult(rtapi::getFluidSurfaceInterior(domain, s));
        auto v3 = [](const Vec3& v) { return py::make_tuple(v.x, v.y, v.z); };
        py::dict d;
        d["created"] = s.created;
        d["tint_active"] = s.tint_active;
        d["absorption_color"] = v3(s.absorption_color);
        d["absorption_coefficient"] = s.absorption_coefficient;
        d["refraction_tint"] = v3(s.refraction_tint);
        return d;
    }, py::arg("domain"),
       "Depth absorption and built-in refraction tint of the liquid body under its isosurface.");
    fluid.def("set_surface_interior", [](const std::string& domain, const py::object& absorption_color,
                                         const py::object& absorption_coefficient,
                                         const py::object& refraction_tint) {
        auto vec = [](const py::object& o) -> std::optional<Vec3> {
            if (o.is_none()) return std::nullopt;
            auto seq = py::cast<std::vector<float>>(o);
            if (seq.size() != 3) throw py::value_error("expected 3 floats");
            return Vec3(seq[0], seq[1], seq[2]);
        };
        std::optional<float> coef;
        if (!absorption_coefficient.is_none()) coef = py::cast<float>(absorption_coefficient);
        requireResult(rtapi::setFluidSurfaceInterior(domain, vec(absorption_color), coef,
                                                     vec(refraction_tint)));
    }, py::arg("domain"), py::arg("absorption_color") = py::none(),
       py::arg("absorption_coefficient") = py::none(), py::arg("refraction_tint") = py::none(),
       "Set the liquid body's depth absorption and built-in refraction tint; "
       "omitted arguments are unchanged.");

    // Fog view medium of a LIQUID domain (IPC fluid.get_fog_shader / set_fog_shader).
    fluid.def("get_fog_shader", [](const std::string& domain) {
        rtapi::FluidFogShaderSettings s;
        requireResult(rtapi::getFluidFogShaderSettings(domain, s));
        auto v3 = [](const Vec3& v) { return py::make_tuple(v.x, v.y, v.z); };
        py::dict d;
        d["created"] = s.created;
        d["density_multiplier"] = s.density_multiplier;
        d["density_cutoff"] = s.density_cutoff;
        d["scattering_coefficient"] = s.scattering_coefficient;
        d["scattering_color"] = v3(s.scattering_color);
        d["anisotropy"] = s.anisotropy;
        d["anisotropy_back"] = s.anisotropy_back;
        d["lobe_mix"] = s.lobe_mix;
        d["multi_scatter"] = s.multi_scatter;
        d["absorption_coefficient"] = s.absorption_coefficient;
        d["absorption_color"] = v3(s.absorption_color);
        d["voxel_step_multiplier"] = s.voxel_step_multiplier;
        d["max_steps"] = s.max_steps;
        d["shadow_steps"] = s.shadow_steps;
        d["shadow_stride"] = s.shadow_stride;
        d["shadow_strength"] = s.shadow_strength;
        d["random_walk"] = s.random_walk;
        d["random_walk_max_events"] = s.random_walk_max_events;
        d["random_walk_exact_events"] = s.random_walk_exact_events;
        return d;
    }, py::arg("domain"),
       "Fog-view medium of a liquid domain. created=False: no fog has drawn yet "
       "and the values are the default recipe.");
    fluid.def("set_fog_shader", [](const std::string& domain, const py::kwargs& kwargs) {
        rtapi::FluidFogShaderSettings s;
        requireResult(rtapi::getFluidFogShaderSettings(domain, s));
        auto color = [&](const char* key, Vec3& target) {
            if (!kwargs.contains(key)) return;
            auto seq = py::cast<std::vector<float>>(kwargs[key]);
            if (seq.size() != 3) throw py::value_error(std::string(key) + " must have 3 components");
            target = Vec3(seq[0], seq[1], seq[2]);
        };
#define RT_FOGSHADER_KW(name, type) if (kwargs.contains(#name)) s.name = py::cast<type>(kwargs[#name])
        RT_FOGSHADER_KW(density_multiplier, float);
        RT_FOGSHADER_KW(density_cutoff, float);
        RT_FOGSHADER_KW(scattering_coefficient, float);
        RT_FOGSHADER_KW(anisotropy, float);
        RT_FOGSHADER_KW(anisotropy_back, float);
        RT_FOGSHADER_KW(lobe_mix, float);
        RT_FOGSHADER_KW(multi_scatter, float);
        RT_FOGSHADER_KW(absorption_coefficient, float);
        RT_FOGSHADER_KW(voxel_step_multiplier, float);
        RT_FOGSHADER_KW(max_steps, int);
        RT_FOGSHADER_KW(shadow_steps, int);
        RT_FOGSHADER_KW(shadow_stride, int);
        RT_FOGSHADER_KW(shadow_strength, float);
        RT_FOGSHADER_KW(random_walk, bool);
        RT_FOGSHADER_KW(random_walk_max_events, int);
        RT_FOGSHADER_KW(random_walk_exact_events, int);
#undef RT_FOGSHADER_KW
        color("scattering_color", s.scattering_color);
        color("absorption_color", s.absorption_color);
        requireResult(rtapi::updateFluidFogShaderSettings(domain, s));
    }, py::arg("domain"),
       "Edit the fog-view medium; omitted keys are unchanged. Repaints the "
       "current frame, no simulation step needed.");

    fluid.def("get_combustion", [](const std::string& domain) {
        rtapi::CombustibleFluidSettings s;
        requireResult(rtapi::getCombustibleFluidSettings(domain,s));
        py::dict d;
        d["enabled"]=s.enabled;
        d["auto_ignite"]=s.auto_ignite;
        d["ignition_temperature"]=s.ignition_temperature;
        d["evaporation_rate"]=s.evaporation_rate;
        d["surface_fuel_capacity"]=s.surface_fuel_capacity;
        d["heat_release"]=s.heat_release;
        d["smoke_yield"]=s.smoke_yield;
        d["surface_cooling"]=s.surface_cooling;
        return d;
    },py::arg("domain"));
    fluid.def("set_combustion", [](const std::string& domain,
                                   const py::kwargs& kwargs) {
        rtapi::CombustibleFluidSettings s;
        requireResult(rtapi::getCombustibleFluidSettings(domain,s));
#define RT_FLUID_FIRE_KW(name,type) \
        if(kwargs.contains(#name)) s.name=py::cast<type>(kwargs[#name])
        RT_FLUID_FIRE_KW(enabled,bool);
        if(kwargs.contains("chemistry_preset"))
            throw std::runtime_error("chemistry_preset was removed: the chemistry is the domain's "
                                     "default_substance (fluid set_param)");
        RT_FLUID_FIRE_KW(auto_ignite,bool);
        RT_FLUID_FIRE_KW(ignition_temperature,float);
        RT_FLUID_FIRE_KW(evaporation_rate,float);
        RT_FLUID_FIRE_KW(surface_fuel_capacity,float);
        RT_FLUID_FIRE_KW(heat_release,float);
        RT_FLUID_FIRE_KW(smoke_yield,float);
        RT_FLUID_FIRE_KW(surface_cooling,float);
#undef RT_FLUID_FIRE_KW
        requireResult(rtapi::updateCombustibleFluidSettings(domain,s));
    },py::arg("domain"));

    auto flow_to_dict = [](const rtapi::SimulationFlowSourceInfo& s) {
        py::dict d;
        writeLiquidEmissionPython(d, s);
        d["producer_uid"] = s.producer_uid;
        d["name"] = s.name; d["domain"] = s.domain; d["phase"] = s.phase;
        d["source_mode"] = s.source_mode; d["source_object"] = s.source_object;
        d["enabled"] = s.enabled; d["parent_object"] = s.parent_object;
        d["velocity_space"] = s.velocity_space;
        d["inherit_velocity"] = s.inherit_velocity;
        d["position"] = vec3ToPython(s.position);
        d["velocity"] = vec3ToPython(s.velocity); d["radius"] = s.radius;
        d["velocity_coupling"] = s.velocity_coupling;
        d["density"] = s.density; d["temperature"] = s.temperature;
        d["fuel"] = s.fuel; d["falloff"] = s.falloff;
        d["fluid_particles_per_second"] = s.fluid_particles_per_second;
        d["particle_pool_weight"] = s.particle_pool_weight;
        d["pool_requested_particles"] = s.pool_requested_particles;
        d["pool_granted_particles"] = s.pool_granted_particles;
        d["fluid_velocity_spread"] = s.fluid_velocity_spread;
        d["fluid_emit_along_normal"] = s.fluid_emit_along_normal;
        d["fluid_substance"] = s.fluid_substance;
        d["fluid_temperature_override"] = s.fluid_temperature_override;
        d["fluid_temperature_kelvin"] = s.fluid_temperature_kelvin;
        d["fluid_birth_kelvin"] = s.fluid_birth_kelvin;
        d["fluid_birth_model"] = s.fluid_birth_model;
        d["fluid_birth_lowered"] = s.fluid_birth_lowered;
        writeSourceSplatGeometry(d, s);
        d["grain_birth_saturation"] = s.grain_birth_saturation;
        d["use_time_limit"] = s.use_time_limit;
        d["start_time"] = s.start_time; d["end_time"] = s.end_time;
        d["use_mass_limit"] = s.use_mass_limit;
        d["max_emitted_mass_kg"] = s.max_emitted_mass_kg;
        d["total_emitted_particles"] = s.total_emitted_particles;
        d["total_emitted_mass_kg"] = s.total_emitted_mass_kg;
        d["parcel_mass_kg"] = s.parcel_mass_kg;
        d["withheld_mass_kg_step"] = s.withheld_mass_kg_step;
        d["withheld_mass_kg_total"] = s.withheld_mass_kg_total;
        return d;
    };
    auto apply_flow_kwargs = [](rtapi::SimulationFlowSourceInfo& s,
                                const py::kwargs& kw) {
        applyLiquidEmissionPython(s, kw);
        applySourceSplatGeometry(s, kw);
#define RT_FLOW_KW(name,type) if (kw.contains(#name)) s.name = py::cast<type>(kw[#name])
        RT_FLOW_KW(name, std::string); RT_FLOW_KW(domain, std::string);
        RT_FLOW_KW(phase, std::string);
        RT_FLOW_KW(source_mode, std::string); RT_FLOW_KW(source_object, std::string);
        RT_FLOW_KW(enabled, bool); RT_FLOW_KW(radius, float);
        RT_FLOW_KW(parent_object, std::string); RT_FLOW_KW(velocity_space, std::string);
        RT_FLOW_KW(inherit_velocity, float);
        RT_FLOW_KW(velocity_coupling, float); RT_FLOW_KW(density, float);
        RT_FLOW_KW(temperature, float); RT_FLOW_KW(fuel, float);
        RT_FLOW_KW(falloff, float); RT_FLOW_KW(fluid_particles_per_second, float);
        RT_FLOW_KW(particle_pool_weight, float);
        RT_FLOW_KW(fluid_velocity_spread, float);
        RT_FLOW_KW(fluid_emit_along_normal, bool);
        RT_FLOW_KW(fluid_substance, std::string);
        RT_FLOW_KW(fluid_temperature_override, bool);
        RT_FLOW_KW(fluid_temperature_kelvin, float);
        RT_FLOW_KW(grain_birth_saturation, float);
        RT_FLOW_KW(use_time_limit, bool);
        RT_FLOW_KW(start_time, float); RT_FLOW_KW(end_time, float);
        for (const char* retired : {"use_particle_limit", "max_emitted_particles"}) {
            if (kw.contains(retired)) {
                throw py::value_error(std::string(retired) + " was retired: the source "
                    "budget is mass now (use_mass_limit, max_emitted_mass_kg)");
            }
        }
        RT_FLOW_KW(use_mass_limit, bool); RT_FLOW_KW(max_emitted_mass_kg, float);
#undef RT_FLOW_KW
        if (kw.contains("position")) s.position = vec3FromPython(kw["position"]);
        if (kw.contains("velocity")) s.velocity = vec3FromPython(kw["velocity"]);
    };
    py::module_ flow_source = module.def_submodule(
        "flow_source", "Gas scalar injection and APIC liquid flow emitters");
    registerSourceSplatGeometry(flow_source);
    flow_source.def("list", [flow_to_dict] {
        std::vector<rtapi::SimulationFlowSourceInfo> sources;
        requireResult(rtapi::listSimulationFlowSources(sources));
        py::list out; for (const auto& s : sources) out.append(flow_to_dict(s));
        return out;
    });
    flow_source.def("get", [flow_to_dict](const std::string& name) {
        rtapi::SimulationFlowSourceInfo s;
        requireResult(rtapi::getSimulationFlowSource(name, s));
        return flow_to_dict(s);
    }, py::arg("name"));
    flow_source.def("create", [flow_to_dict, apply_flow_kwargs](
        const std::string& name, const std::string& domain, const py::kwargs& kw) {
        rtapi::SimulationFlowSourceInfo s; s.name = name; s.domain = domain;
        apply_flow_kwargs(s, kw);
        rtapi::SimulationFlowSourceInfo created;
        requireResult(rtapi::createSimulationFlowSource(s, created));
        return flow_to_dict(created);
    }, py::arg("name"), py::arg("domain"));
    flow_source.def("update", [apply_flow_kwargs](
        const std::string& name, const py::kwargs& kw) {
        rtapi::SimulationFlowSourceInfo s;
        requireResult(rtapi::getSimulationFlowSource(name, s));
        apply_flow_kwargs(s, kw);
        requireResult(rtapi::updateSimulationFlowSource(name, s));
    }, py::arg("name"));
    flow_source.def("remove", [](const std::string& name) {
        requireResult(rtapi::removeSimulationFlowSource(name));
    }, py::arg("name"));
    // Timeline keys — only the channels actually passed are keyed. `flow_rate`
    // is the liquid emission rate, i.e. the hose valve.
    flow_source.def("key", [](const std::string& name, int frame,
                              const py::kwargs& kw) {
        rtapi::SimulationFlowSourceKey key;
        key.frame = frame;
        if (kw.contains("enabled")) { key.has_enabled = true; key.enabled = py::cast<bool>(kw["enabled"]); }
        if (kw.contains("position")) { key.has_position = true; key.position = vec3FromPython(kw["position"]); }
        if (kw.contains("velocity")) { key.has_velocity = true; key.velocity = vec3FromPython(kw["velocity"]); }
        if (kw.contains("radius")) { key.has_radius = true; key.radius = py::cast<float>(kw["radius"]); }
        if (kw.contains("density")) { key.has_density = true; key.density = py::cast<float>(kw["density"]); }
        if (kw.contains("temperature")) { key.has_temperature = true; key.temperature = py::cast<float>(kw["temperature"]); }
        if (kw.contains("fuel")) { key.has_fuel = true; key.fuel = py::cast<float>(kw["fuel"]); }
        if (kw.contains("falloff")) { key.has_falloff = true; key.falloff = py::cast<float>(kw["falloff"]); }
        if (kw.contains("velocity_coupling")) { key.has_velocity_coupling = true; key.velocity_coupling = py::cast<float>(kw["velocity_coupling"]); }
        if (kw.contains("flow_rate")) { key.has_flow_rate = true; key.flow_rate = py::cast<float>(kw["flow_rate"]); }
        requireResult(rtapi::keySimulationFlowSource(name, key));
    }, py::arg("name"), py::arg("frame"));
    flow_source.def("clear_key", [](const std::string& name, int frame) {
        requireResult(rtapi::clearSimulationFlowSourceKey(name, frame));
    }, py::arg("name"), py::arg("frame"));

    auto collider_to_dict = [](const rtapi::SimulationColliderInfo& c) {
        py::dict d;
        d["name"] = c.name; d["source_mode"] = c.source_mode;
        d["source_object"] = c.source_object; d["enabled"] = c.enabled;
        d["fluid_collision_enabled"] = c.fluid_collision_enabled;
        d["plane_y"] = c.plane_y; d["sphere_center"] = vec3ToPython(c.sphere_center);
        d["sphere_radius"] = c.sphere_radius;
        d["capsule_start"] = vec3ToPython(c.capsule_start);
        d["capsule_end"] = vec3ToPython(c.capsule_end);
        d["capsule_radius"] = c.capsule_radius;
        d["bounds_min"] = vec3ToPython(c.bounds_min);
        d["bounds_max"] = vec3ToPython(c.bounds_max);
        d["friction"] = c.friction; d["restitution"] = c.restitution;
        d["thickness"] = c.thickness;
        d["contact_friction"] = c.contact_friction;
        d["contact_adhesion_pa"] = c.contact_adhesion_pa;
        d["sdf_resolution_mode"] = c.sdf_resolution_mode;
        d["sdf_ready"] = c.sdf_ready;
        d["sdf_resolution"] = c.sdf_resolution;
        d["sdf_dims"] = py::make_tuple(c.sdf_dims[0], c.sdf_dims[1], c.sdf_dims[2]);
        d["sdf_cooked_on_gpu"] = c.sdf_cooked_on_gpu;
        d["sdf_cook_ms"] = c.sdf_cook_ms;
        d["resolved_valid"] = c.resolved_valid;
        d["resolved_world_min"] = vec3ToPython(c.resolved_world_min);
        d["resolved_world_max"] = vec3ToPython(c.resolved_world_max);
        d["resolved_size"] = vec3ToPython(c.resolved_size);
        d["gas_interaction_enabled"] = c.gas_interaction_enabled;
        d["gas_density_rate"] = c.gas_density_rate;
        d["gas_temperature_rate"] = c.gas_temperature_rate;
        d["gas_fuel_rate"] = c.gas_fuel_rate;
        d["gas_flame_rate"] = c.gas_flame_rate;
        d["gas_ignite_on_contact"] = c.gas_ignite_on_contact;
        d["msf_substance"] = c.msf_substance;
        d["msf_override_ignition"] = c.msf_override_ignition;
        d["msf_ignition_kelvin"] = c.msf_ignition_kelvin;
        d["msf_burn_rate_scale"] = c.msf_burn_rate_scale;
        d["msf_fuel_capacity_scale"] = c.msf_fuel_capacity_scale;
        d["msf_mask_resolution"] = c.msf_mask_resolution;
        d["msf_generate_char_mask"] = c.msf_generate_char_mask;
        d["msf_auto_transfer"] = c.msf_auto_transfer;
        d["msf_transfer_domain"] = c.msf_transfer_domain;
        d["msf_transfer_rate_kg_s"] = c.msf_transfer_rate_kg_s;
        d["msf_transfer_min_mass_kg"] = c.msf_transfer_min_mass_kg;
        d["msf_transfer_particles_per_kg"] = c.msf_transfer_particles_per_kg;
        d["msf_transfer_max_batch_particles"] = c.msf_transfer_max_batch_particles;
        d["msf_transfer_velocity"] = vec3ToPython(c.msf_transfer_velocity);
        d["msf_melt_flow_enabled"] = c.msf_melt_flow_enabled;
        d["msf_melt_height_loss"] = c.msf_melt_height_loss;
        d["msf_melt_spread"] = c.msf_melt_spread;
        d["msf_melt_sdf_refresh"] = c.msf_melt_sdf_refresh;
        d["msf_melt_sdf_revision_interval"] = c.msf_melt_sdf_revision_interval;
        d["msf_melt_sdf_change_threshold"] = c.msf_melt_sdf_change_threshold;
        return d;
    };
    auto apply_collider_kwargs = [](rtapi::SimulationColliderInfo& c,
                                    const py::kwargs& kw) {
#define RT_COLLIDER_KW(name,type) if (kw.contains(#name)) c.name = py::cast<type>(kw[#name])
        RT_COLLIDER_KW(name, std::string); RT_COLLIDER_KW(source_mode, std::string);
        RT_COLLIDER_KW(source_object, std::string); RT_COLLIDER_KW(enabled, bool);
        RT_COLLIDER_KW(fluid_collision_enabled, bool);
        RT_COLLIDER_KW(plane_y, float); RT_COLLIDER_KW(sphere_radius, float);
        RT_COLLIDER_KW(capsule_radius, float); RT_COLLIDER_KW(friction, float);
        RT_COLLIDER_KW(restitution, float); RT_COLLIDER_KW(thickness, float);
        RT_COLLIDER_KW(contact_friction, float); RT_COLLIDER_KW(contact_adhesion_pa, float);
        RT_COLLIDER_KW(gas_interaction_enabled, bool);
        RT_COLLIDER_KW(gas_density_rate, float); RT_COLLIDER_KW(gas_temperature_rate, float);
        RT_COLLIDER_KW(gas_fuel_rate, float); RT_COLLIDER_KW(gas_flame_rate, float);
        RT_COLLIDER_KW(gas_ignite_on_contact, bool);
        RT_COLLIDER_KW(msf_substance, std::string);
        RT_COLLIDER_KW(msf_override_ignition, bool);
        RT_COLLIDER_KW(msf_ignition_kelvin, float);
        RT_COLLIDER_KW(msf_burn_rate_scale, float);
        RT_COLLIDER_KW(msf_fuel_capacity_scale, float);
        RT_COLLIDER_KW(msf_mask_resolution, int);
        RT_COLLIDER_KW(msf_generate_char_mask, bool);
        RT_COLLIDER_KW(msf_auto_transfer, bool);
        RT_COLLIDER_KW(msf_transfer_domain, std::string);
        RT_COLLIDER_KW(msf_transfer_rate_kg_s, float);
        RT_COLLIDER_KW(msf_transfer_min_mass_kg, float);
        RT_COLLIDER_KW(msf_transfer_particles_per_kg, float);
        RT_COLLIDER_KW(msf_transfer_max_batch_particles, uint32_t);
        RT_COLLIDER_KW(msf_melt_flow_enabled, bool);
        RT_COLLIDER_KW(msf_melt_height_loss, float);
        RT_COLLIDER_KW(msf_melt_spread, float);
        RT_COLLIDER_KW(msf_melt_sdf_refresh, bool);
        RT_COLLIDER_KW(msf_melt_sdf_revision_interval, uint32_t);
        RT_COLLIDER_KW(msf_melt_sdf_change_threshold, float);
        if (kw.contains("msf_transfer_velocity"))
            c.msf_transfer_velocity = vec3FromPython(kw["msf_transfer_velocity"]);
        RT_COLLIDER_KW(sdf_resolution_mode, int);
#undef RT_COLLIDER_KW
        if (kw.contains("sphere_center")) c.sphere_center = vec3FromPython(kw["sphere_center"]);
        if (kw.contains("capsule_start")) c.capsule_start = vec3FromPython(kw["capsule_start"]);
        if (kw.contains("capsule_end")) c.capsule_end = vec3FromPython(kw["capsule_end"]);
        if (kw.contains("bounds_min")) c.bounds_min = vec3FromPython(kw["bounds_min"]);
        if (kw.contains("bounds_max")) c.bounds_max = vec3FromPython(kw["bounds_max"]);
    };
    py::module_ collider = module.def_submodule(
        "collider", "Shared particle, APIC liquid and gas simulation colliders");
    collider.def("list", [collider_to_dict] {
        std::vector<rtapi::SimulationColliderInfo> colliders;
        requireResult(rtapi::listSimulationColliders(colliders));
        py::list out; for (const auto& c : colliders) out.append(collider_to_dict(c));
        return out;
    });
    collider.def("get", [collider_to_dict](const std::string& name) {
        rtapi::SimulationColliderInfo c;
        requireResult(rtapi::getSimulationCollider(name, c));
        return collider_to_dict(c);
    }, py::arg("name"));
    collider.def("create", [collider_to_dict, apply_collider_kwargs](
        const std::string& name, const py::kwargs& kw) {
        rtapi::SimulationColliderInfo c; c.name = name;
        apply_collider_kwargs(c, kw);
        rtapi::SimulationColliderInfo created;
        requireResult(rtapi::createSimulationCollider(c, created));
        return collider_to_dict(created);
    }, py::arg("name"));
    collider.def("update", [apply_collider_kwargs](
        const std::string& name, const py::kwargs& kw) {
        rtapi::SimulationColliderInfo c;
        requireResult(rtapi::getSimulationCollider(name, c));
        apply_collider_kwargs(c, kw);
        requireResult(rtapi::updateSimulationCollider(name, c));
    }, py::arg("name"));
    collider.def("remove", [](const std::string& name) {
        requireResult(rtapi::removeSimulationCollider(name));
    }, py::arg("name"));
    collider.def("rebuild_sdf", [](const std::string& name) {
        requireResult(rtapi::rebuildSimulationColliderSDF(name));
    }, py::arg("name"), "Force an asynchronous rebuild of a mesh_sdf collider");
    rtpy::registerKinematicColliderBindings(collider);

    // Material State Field: what scene objects are MADE of. Substance names are
    // assigned on the collider that represents the object, because MSF is keyed
    // by the collider's source object.
    py::module_ msf = module.def_submodule(
        "msf", "Material State Field: substances, ignition and charring");
    // Substance library: rt.substance (built-ins read-only; derive to edit).
    py::module_ substance = module.def_submodule(
        "substance", "Substance library: built-ins and project substances derived from them");
    rtpy::registerObjectSubstanceBindings(substance);
    substance.def("list", [] {
        std::vector<rtapi::SubstanceSummary> rows;
        requireResult(rtapi::listSubstances(rows));
        py::list out;
        for (const auto& row : rows) {
            py::dict d;
            d["name"] = row.name;
            d["based_on"] = row.based_on;
            d["category"] = row.category;
            d["builtin"] = row.builtin;
            d["catalogue"] = py::module_::import("json").attr("loads")(row.catalogue_json);
            out.append(d);
        }
        return out;
    }, "Every substance: name, based_on, category, builtin");
    substance.def("get", [](const std::string& name) {
        std::string text;
        requireResult(rtapi::getSubstance(name, text));
        return py::module_::import("json").attr("loads")(text);
    }, py::arg("name"), "Resolved fields of one substance and which ones it overrides");
    substance.def("derive", [](const std::string& name, const std::string& based_on) {
        requireResult(rtapi::deriveSubstance(name, based_on));
    }, py::arg("name"), py::arg("based_on"),
       "Create a project substance identical to based_on (built-ins are edited this way)");
    substance.def("set", [](const std::string& name, const py::dict& fields) {
        const std::string text =
            py::cast<std::string>(py::module_::import("json").attr("dumps")(fields));
        requireResult(rtapi::setSubstanceFields(name, text));
    }, py::arg("name"), py::arg("fields"),
       "Set fields of a project substance; None drops an override");
    substance.def("remove", [](const std::string& name) {
        requireResult(rtapi::removeSubstance(name));
    }, py::arg("name"), "Remove a project substance nothing references");
    msf.def("water_budget", [] {
        rtapi::SurfaceWaterBudgetInfo b;
        requireResult(rtapi::getSurfaceWaterBudget(b));
        py::dict d;
        d["ran"] = b.ran;
        d["stale"] = b.stale;
        d["surface_water_kg"] = b.surface_water_kg;
        d["absorbed_kg"] = b.absorbed_kg;
        d["evaporated_kg"] = b.evaporated_kg;
        d["evaporation_latent_j"] = b.evaporation_latent_j;
        d["vapour_vented_kg"] = b.vapour_vented_kg;
        d["mean_kg_m2"] = b.mean_kg_m2;
        d["max_kg_m2"] = b.max_kg_m2;
        d["wet_elements"] = b.wet_elements;
        return d;
    }, "Surface-water budget of the last frame: absorbed, evaporated, vented (kg)");
    msf.def("ignite", [](py::object position, const std::string& entity, float radius,
                         float delta_kelvin, float duration_s) {
        rtapi::MsfIgniteRequest request;
        request.has_position = !position.is_none();
        if (request.has_position) request.position = vec3FromPython(position);
        request.entity = entity;
        request.radius = radius;
        request.delta_kelvin = delta_kelvin;
        request.duration_s = duration_s;
        rtapi::MsfIgniteInfo info;
        requireResult(rtapi::msfIgnite(request, info));
        py::dict d;
        d["field"] = info.field_name;
        d["position"] = vec3ToPython(info.position);
        d["radius"] = info.radius;
        d["start_frame"] = info.start_frame;
        d["end_frame"] = info.end_frame;
        d["fields_in_scene"] = info.fields_in_scene;
        return d;
    }, py::arg("position") = py::none(), py::arg("entity") = std::string(),
       py::arg("radius") = 0.0f, py::arg("delta_kelvin") = 900.0f, py::arg("duration_s") = 1.0f,
       "One-shot ignition: a short Thermal pulse on the surfaces within radius of position, "
       "or on the whole object `entity`. Raises 'no MSF domain in scene' when no object carries a field.");
    msf.def("fields", [] {
        std::vector<rtapi::MaterialFieldInfo> fields;
        requireResult(rtapi::listMaterialFields(fields));
        py::list out;
        for (const auto& f : fields) {
            py::dict d;
            d["object_key"] = f.object_key;
            d["substance"] = f.substance;
            d["topology_generation"] = f.topology_generation;
            d["content_generation"] = f.content_generation;
            d["element_count"] = f.element_count;
            d["mask_resolution"] = f.mask_resolution;
            d["centers_dirty"] = f.centers_dirty;
            d["mean_integrity"] = f.mean_integrity;
            d["minimum_integrity"] = f.minimum_integrity;
            d["mass_loss"] = f.mass_loss;
            d["initial_mass"] = f.initial_mass;
            d["solid_mass"] = f.solid_mass;
            d["pyrolyzed_mass"] = f.pyrolyzed_mass;
            d["molten_reservoir_mass"] = f.molten_reservoir_mass;
            d["transferred_mass"] = f.transferred_mass;
            d["thermal_depth_m"] = f.thermal_depth_m;
            d["surface_area_m2"] = f.surface_area_m2;
            d["surface_water_kg"] = f.surface_water_kg;
            d["max_water_saturation"] = f.max_water_saturation;
            d["mass_conservation_error"] = f.mass_conservation_error;
            d["mass_budget_overflow"] = f.mass_budget_overflow;
            d["mass_negative"] = f.mass_negative;
            d["mass_invalid_elements"] = f.mass_invalid_elements;
            d["temperature_valid"] = f.temperature_valid;
            d["temperature_fresh"] = f.temperature_fresh;
            d["mean_kelvin"] = f.mean_kelvin;
            d["min_kelvin"] = f.min_kelvin;
            d["max_kelvin"] = f.max_kelvin;
            d["domain"] = "surface_uv";
            py::list semantics;
            for (const auto& semantic : f.semantics) semantics.append(semantic);
            d["semantics"] = semantics;
            out.append(std::move(d));
        }
        return out;
    }, "Read-only metadata for live Material State Fields");

    py::module_ matter = module.def_submodule(
        "matter", "Physical matter transfers and conservation measurements");
    matter.def("exchanges", [] {
        const rtapi::MatterExchangeReport report = rtapi::matterExchangeReport();
        py::list rows;
        for (const auto& e : report.exchanges) {
            py::dict d;
            d["event_id"] = e.event_id;
            d["kind"] = e.kind;
            d["source"] = e.source;
            d["target"] = e.target;
            d["substance"] = e.substance;
            d["source_mass_kg"] = e.source_mass_kg;
            d["target_mass_kg"] = e.target_mass_kg;
            d["source_energy_j"] = e.source_energy_j;
            d["target_energy_j"] = e.target_energy_j;
            d["latent_required_j"] = e.latent_required_j;
            d["latent_accounted_j"] = e.latent_accounted_j;
            d["source_momentum_kg_m_s"] = py::make_tuple(
                e.source_momentum_kg_m_s.x,
                e.source_momentum_kg_m_s.y,
                e.source_momentum_kg_m_s.z);
            d["target_momentum_kg_m_s"] = py::make_tuple(
                e.target_momentum_kg_m_s.x,
                e.target_momentum_kg_m_s.y,
                e.target_momentum_kg_m_s.z);
            rows.append(std::move(d));
        }
        py::dict out;
        out["traced"] = report.traced;
        out["step"] = report.step;
        out["exchanges"] = std::move(rows);
        out["source_mass_kg"] = report.source_mass_kg;
        out["target_mass_kg"] = report.target_mass_kg;
        out["mass_error_kg"] = report.mass_error_kg;
        out["source_energy_j"] = report.source_energy_j;
        out["target_energy_j"] = report.target_energy_j;
        out["latent_required_j"] = report.latent_required_j;
        out["latent_accounted_j"] = report.latent_accounted_j;
        out["energy_error_j"] = report.energy_error_j;
        return out;
    }, "Matter transfers that actually ran in the latest simulation step");

    py::module_ terrain = module.def_submodule("terrain", "Terrain creation, queries, and procedural operations");
    auto terrain_info_to_dict = [](const rtapi::TerrainInfo& info) -> py::dict {
        py::dict d;
        d["id"] = info.id;
        d["name"] = info.name;
        d["resolution"] = py::make_tuple(info.width, info.height);   // FIELD grid
        d["mesh_resolution"] = info.mesh_resolution;                 // 0 = follow the field
        d["mesh_grid"] = py::make_tuple(info.mesh_width, info.mesh_height);
        d["paint_resolution"] = info.paint_resolution;               // 0 = follow the field
        d["paint_grid"] = py::make_tuple(info.paint_width, info.paint_height);
        d["has_surface_semantic"] = info.has_surface_semantic;
        d["surface_semantic_channels"] = py::make_tuple(
            "flow", "wetness", "ice", "hardness");
        d["size"] = info.size;
        d["height_scale"] = info.height_scale;
        d["has_node_graph"] = info.has_node_graph;
        d["dirty"] = info.dirty;
        return d;
    };
    terrain.def("get_lod", []() {
        return py::module_::import("json").attr("loads")(rtapi::terrainRasterLod().dump());
    });
    terrain.def("set_lod", [](py::dict settings) {
        auto codec = py::module_::import("json");
        auto text = py::cast<std::string>(codec.attr("dumps")(settings));
        return codec.attr("loads")(rtapi::terrainRasterLod(nlohmann::json::parse(text)).dump());
    }, py::arg("settings"), "Set enabled or pixels (0.1-1.0), resetting terrain counters.");
    terrain.def("list", [terrain_info_to_dict]() -> py::list {
        std::vector<rtapi::TerrainInfo> terrains;
        requireResult(rtapi::listTerrains(terrains));
        py::list out;
        for (const auto& info : terrains) out.append(terrain_info_to_dict(info));
        return out;
    });
    terrain.def("get", [terrain_info_to_dict](const std::string& name) -> py::dict {
        rtapi::TerrainInfo info;
        requireResult(rtapi::getTerrain(name, info));
        return terrain_info_to_dict(info);
    }, py::arg("name"));
    terrain.def("create", [terrain_info_to_dict](const std::string& name, int resolution,
                                                   float size, float height_scale,
                                                   int mesh_resolution) -> py::dict {
        rtapi::TerrainInfo info;
        requireResult(rtapi::createTerrain(name, resolution, size, height_scale,
                                           mesh_resolution, info));
        return terrain_info_to_dict(info);
    }, py::arg("name") = "Terrain", py::arg("resolution") = 1024,
       py::arg("size") = 1000.0f, py::arg("height_scale") = 100.0f,
       py::arg("mesh_resolution") = 0,
       "resolution is the FIELD (analysis) grid; mesh_resolution is the vertex "
       "grid, 0 to follow the field. Both are creation parameters because "
       "decimating afterwards still pays one full-resolution build.");
    terrain.def("import_heightmap", [terrain_info_to_dict](const std::string& filepath,
                         const std::string& name, float size, float height_scale,
                         int max_resolution) -> py::dict {
        rtapi::TerrainInfo info;
        requireResult(rtapi::importTerrainHeightmap(filepath, name, size, height_scale,
                                                     max_resolution, info));
        return terrain_info_to_dict(info);
    }, py::arg("filepath"), py::arg("name") = "TerrainImported",
       py::arg("size") = 1000.0f, py::arg("height_scale") = 100.0f,
       py::arg("max_resolution") = 2048);
    terrain.def("set_mesh_resolution", [terrain_info_to_dict](const std::string& name,
                                                              int mesh_resolution) -> py::dict {
        rtapi::TerrainInfo info;
        requireResult(rtapi::setTerrainMeshResolution(name, mesh_resolution, info));
        return terrain_info_to_dict(info);
    }, py::arg("name"), py::arg("mesh_resolution"),
       "Vertex-grid resolution, independent of the field (analysis) resolution. "
       "0 follows the field, which is the historical behaviour. Asking for more "
       "than the field is refused, not clamped -- a mesh denser than its data "
       "would interpolate detail that does not exist.");
    terrain.def("set_paint_resolution", [terrain_info_to_dict](const std::string& name,
                                                               int paint_resolution) -> py::dict {
        rtapi::TerrainInfo info;
        requireResult(rtapi::setTerrainPaintResolution(name, paint_resolution, info));
        return terrain_info_to_dict(info);
    }, py::arg("name"), py::arg("paint_resolution"),
       "Set the independent splat/SatMap evaluation grid. 0 follows the field; "
       "higher values let procedural paint nodes generate real high-frequency detail.");
    terrain.def("remove", [](const std::string& name) {
        requireResult(rtapi::removeTerrain(name));
    }, py::arg("name"));
    terrain.def("export_heightmap", [](const std::string& name, const std::string& filepath) {
        requireResult(rtapi::exportTerrainHeightmap(name, filepath));
    }, py::arg("name"), py::arg("filepath"));
    auto terrain_eval_to_dict = [](const rtapi::TerrainEvaluationInfo& info) -> py::dict {
        py::dict d;
        d["terrain"] = info.terrain_name;
        d["state"] = info.state;
        d["progress"] = info.progress;
        d["current_node_id"] = info.current_node_id;
        d["error"] = info.error;
        d["path"] = info.path;
        return d;
    };
    terrain.def("evaluate", [terrain_eval_to_dict](const std::string& name) -> py::dict {
        rtapi::TerrainEvaluationInfo info;
        requireResult(rtapi::evaluateTerrain(name, info));
        return terrain_eval_to_dict(info);
    }, py::arg("name"));
    terrain.def("evaluation_status", [terrain_eval_to_dict](const std::string& name) -> py::dict {
        rtapi::TerrainEvaluationInfo info;
        requireResult(rtapi::getTerrainEvaluationStatus(name, info));
        return terrain_eval_to_dict(info);
    }, py::arg("name"));
    auto frozen_node_to_dict = [](const rtapi::TerrainFrozenNodeInfo& info) -> py::dict {
        py::dict d;
        d["node_id"] = info.node_id;
        d["node_name"] = info.node_name;
        d["type_id"] = info.type_id;
        d["state"] = info.state;
        d["settings_changed"] = info.settings_changed;
        d["width"] = info.width;
        d["height"] = info.height;
        d["bytes"] = info.bytes;
        d["file"] = info.file;
        return d;
    };
    terrain.def("list_frozen_nodes", [frozen_node_to_dict](const std::string& name) {
        std::vector<rtapi::TerrainFrozenNodeInfo> nodes;
        requireResult(rtapi::listTerrainFrozenNodes(name, nodes));
        py::list out;
        for (const auto& node : nodes) out.append(frozen_node_to_dict(node));
        return out;
    }, py::arg("name"));
    terrain.def("set_node_frozen", [frozen_node_to_dict](const std::string& name,
                                                         unsigned int node_id, bool frozen) {
        rtapi::TerrainFrozenNodeInfo info;
        requireResult(rtapi::setTerrainNodeFrozen(name, node_id, frozen, info));
        return frozen_node_to_dict(info);
    }, py::arg("name"), py::arg("node_id"), py::arg("frozen") = true,
       "Keep an erosion node's result with the project. Freezing it again captures a "
       "new run. Call evaluate() afterwards.");
    terrain.def("cancel_evaluation", [](const std::string& name) {
        requireResult(rtapi::cancelTerrainEvaluation(name));
    }, py::arg("name"));
    terrain.def("erode", [](const std::string& name, const std::string& type,
                             const std::string& backend, const py::kwargs& kwargs) {
        rtapi::TerrainErosionSettings settings;
        settings.type = type;
        settings.backend = backend;
        if (kwargs.contains("iterations")) settings.iterations = py::cast<int>(kwargs["iterations"]);
        if (kwargs.contains("seed")) settings.seed = py::cast<unsigned int>(kwargs["seed"]);
        if (kwargs.contains("strength")) settings.strength = py::cast<float>(kwargs["strength"]);
        if (kwargs.contains("direction")) settings.direction = py::cast<float>(kwargs["direction"]);
        if (kwargs.contains("talus_angle")) settings.talus_angle = py::cast<float>(kwargs["talus_angle"]);
        if (kwargs.contains("amount")) settings.amount = py::cast<float>(kwargs["amount"]);
        if (kwargs.contains("undo")) settings.undo = py::cast<bool>(kwargs["undo"]);
        // Landscape Evolution Model cycle. Absent keywords keep the solver
        // default rather than resetting it, so tuning one dial from a script
        // does not quietly clear the other twenty.
        auto optInt = [&](const char* key, int& dst) {
            if (kwargs.contains(key)) dst = py::cast<int>(kwargs[key]);
        };
        auto optBool = [&](const char* key, int& dst) {
            if (kwargs.contains(key)) dst = py::cast<bool>(kwargs[key]) ? 1 : 0;
        };
        auto optFloat = [&](const char* key, float& dst) {
            if (kwargs.contains(key)) dst = py::cast<float>(kwargs[key]);
        };
        optBool("fluvial_cycle", settings.fluvial_cycle);
        if (kwargs.contains("fluvial_quality"))
            settings.fluvial_quality = py::cast<std::string>(kwargs["fluvial_quality"]);
        optBool("mass_wasting", settings.mass_wasting);
        optInt("fluvial_iterations", settings.fluvial_iterations);
        optInt("sediment_route_steps", settings.sediment_route_steps);
        optInt("avulsion_interval", settings.avulsion_interval);
        optInt("alluvium_steps", settings.alluvium_steps);
        optInt("drainage_refresh_interval", settings.drainage_refresh_interval);
        optInt("drainage_fill_passes", settings.drainage_fill_passes);
        optInt("drainage_accumulate_passes", settings.drainage_accumulate_passes);
        optInt("drainage_coarsest_size", settings.drainage_coarsest_size);
        optInt("flat_resolve_passes", settings.flat_resolve_passes);
        optInt("mass_wasting_steps", settings.mass_wasting_steps);
        optFloat("fluvial_time_step", settings.fluvial_time_step);
        optFloat("rain_rate", settings.rain_rate);
        optFloat("orographic_rain", settings.orographic_rain);
        optFloat("rain_wind_degrees", settings.rain_wind_degrees);
        optFloat("incision_k", settings.incision_k);
        optFloat("stream_power_m", settings.stream_power_m);
        optFloat("stream_power_n", settings.stream_power_n);
        optFloat("transport_k", settings.transport_k);
        optFloat("sediment_cover", settings.sediment_cover);
        optFloat("settling_velocity", settings.settling_velocity);
        optFloat("repose_angle_degrees", settings.repose_angle_degrees);
        optFloat("alluvium_slope_degrees", settings.alluvium_slope_degrees);
        optFloat("alluvium_rate", settings.alluvium_rate);
        optFloat("alluvium_consolidation", settings.alluvium_consolidation);
        optFloat("mass_wasting_rate", settings.mass_wasting_rate);
        optFloat("hillslope_diffusion", settings.hillslope_diffusion);
        optFloat("flat_gradient", settings.flat_gradient);
        optFloat("incision_safety", settings.incision_safety);
        optFloat("deposition_safety", settings.deposition_safety);
        optFloat("max_step_meters", settings.max_step_meters);
        optFloat("lake_epsilon_meters", settings.lake_epsilon_meters);
        optFloat("headwater_area_km2", settings.headwater_area_km2);
        requireResult(rtapi::erodeTerrain(name, settings));
    }, py::arg("name"), py::arg("type") = "hydraulic", py::arg("backend") = "auto");
    terrain.def("erosion_stats", []() {
        rtapi::TerrainErosionStats stats;
        requireResult(rtapi::getTerrainErosionStats(stats));
        py::dict out;
        out["eroded"] = stats.eroded;
        out["deposited"] = stats.deposited;
        out["exported"] = stats.exported;
        out["carried"] = stats.carried;
        out["mass_error"] = stats.mass_error;
        out["mass_error_fraction"] = stats.mass_error_fraction;
        out["lake_cells"] = stats.lake_cells;
        out["lake_area_fraction"] = stats.lake_area_fraction;
        out["max_drainage_area_km2"] = stats.max_drainage_area_km2;
        out["max_drainage_area_fraction"] = stats.max_drainage_area_fraction;
        out["deep_lake_cells"] = stats.deep_lake_cells;
        out["deep_lake_area_fraction"] = stats.deep_lake_area_fraction;
        out["deepest_lake_meters"] = stats.deepest_lake_meters;
        out["deposited_cells"] = stats.deposited_cells;
        out["deposited_area_fraction"] = stats.deposited_area_fraction;
        out["deepest_deposit_meters"] = stats.deepest_deposit_meters;
        out["mean_deposit_meters"] = stats.mean_deposit_meters;
        out["drainage_density"] = stats.drainage_density;
        out["unresolved_flat_cells"] = stats.unresolved_flat_cells;
        out["unresolved_flat_fraction"] = stats.unresolved_flat_fraction;
        out["cycle_iterations"] = stats.cycle_iterations;
        out["gpu_path"] = stats.gpu_path;
        return out;
    });
    terrain.def("apply_preset", [](const std::string& name, const std::string& preset,
                                    bool replace_graph, bool add_satmap) {
        std::vector<std::string> faults;
        requireResult(rtapi::applyTerrainPreset(name, preset, faults, replace_graph, add_satmap));
        // Returned rather than raised: a partially wired setup is a real
        // result the caller must be able to assert on.
        py::list result;
        for (const auto& fault : faults) result.append(fault);
        return result;
    }, py::arg("name"), py::arg("preset"), py::arg("replace_graph") = false,
       py::arg("add_satmap") = false,
       "Apply a terrain preset. Returns the list of links the setup could not "
       "make; an empty list means the graph was wired completely.");
    terrain.def("list_fields", [](const std::string& name) {
        std::vector<std::string> fields;
        requireResult(rtapi::listTerrainAnalysisFields(name, fields));
        return fields;
    }, py::arg("terrain"),
       "Named analysis fields this terrain is currently publishing, sorted. "
       "A name is present only because an output node wrote it this evaluation, "
       "so this measures the live terrain rather than listing what the node "
       "library could produce. Use these for scatter mask names.");

    terrain.def("field_stats", [](const std::string& terrainName,
                                   const std::string& fieldName,
                                   int histogramBins,
                                   const std::vector<std::vector<int>>& sampleCoordinates) {
        std::vector<rtapi::TerrainFieldCoordinate> coordinates;
        coordinates.reserve(sampleCoordinates.size());
        for (const auto& coordinate : sampleCoordinates) {
            if (coordinate.size() != 2) {
                throw std::runtime_error("each sample must be [x, y]");
            }
            coordinates.push_back({coordinate[0], coordinate[1]});
        }
        rtapi::TerrainFieldStats stats;
        requireResult(rtapi::getTerrainFieldStats(
            terrainName, fieldName, histogramBins, coordinates, stats));
        py::dict out;
        out["terrain"] = stats.terrain;
        out["field"] = stats.field;
        out["width"] = stats.width;
        out["height"] = stats.height;
        out["channels"] = stats.channels;
        out["value_count"] = stats.value_count;
        out["finite_count"] = stats.finite_count;
        out["non_finite_count"] = stats.non_finite_count;
        out["nonzero_count"] = stats.nonzero_count;
        out["nonzero_fraction"] = stats.nonzero_fraction;
        out["min"] = stats.minimum;
        out["max"] = stats.maximum;
        out["mean"] = stats.mean;
        out["constant"] = stats.constant;
        out["histogram_min"] = stats.histogram_min;
        out["histogram_max"] = stats.histogram_max;
        out["histogram"] = stats.histogram;
        py::list samples;
        for (const auto& sample : stats.samples) {
            py::dict item;
            item["x"] = sample.x;
            item["y"] = sample.y;
            item["value"] = sample.value;
            samples.append(item);
        }
        out["samples"] = samples;
        return out;
    }, py::arg("terrain"), py::arg("field"), py::arg("histogram_bins") = 0,
       py::arg("samples") = std::vector<std::vector<int>>{},
       "Measure one live scalar terrain analysis field. Returns dimensions, "
       "finite/non-finite counts, min/max/mean, nonzero coverage, optional "
       "histogram bins and requested [x, y] samples.");

    terrain.def("list_layers", [](const std::string& name) {
        std::vector<rtapi::TerrainLayerInfo> layers;
        requireResult(rtapi::listTerrainLayers(name, layers));
        py::list result;
        for (const auto& l : layers) {
            py::dict d;
            d["slot"] = l.slot;
            d["channel"] = l.channel;
            d["semantic_overlay"] = l.semantic_overlay;
            d["bound"] = l.bound;
            d["material"] = l.material;
            d["uv_scale"] = l.uv_scale;
            d["overlay_strength"] = l.overlay_strength;
            // Overlays render UNDER the snow the splat map placed; this
            // exempts a slot from that burial.
            d["terrain_blend"] = l.terrain_blend;
            d["soil"] = l.soil;
            d["overlay_ignore_cover"] = l.overlay_ignore_cover;
            // channel_coverage 0 on a bound overlay = the graph never fills
            // that channel; the material cannot appear at any strength.
            d["channel_measured"] = l.channel_measured;
            // channel_constant: min==max, a flat fill that selects nothing
            // while still reporting full coverage.
            d["channel_constant"] = l.channel_constant;
            d["channel_min"] = l.channel_min;
            d["channel_max"] = l.channel_max;
            d["channel_mean"] = l.channel_mean;
            d["channel_coverage"] = l.channel_coverage;
            result.append(d);
        }
        return result;
    }, py::arg("name"),
       "List the eight terrain layer slots. Slots 0-3 are splat-weighted and "
       "normalized against each other; slots 4-7 are semantic overlays "
       "(Flow/Wetness/Ice/Hardness) composited over that blend.");
    terrain.def("set_layer", [](const std::string& name, int slot,
                                py::object material, py::object uv_scale,
                                py::object overlay_strength,
                                py::object overlay_ignore_cover, py::object terrain_blend,
                                py::object soil) {
        const bool setBlend = !terrain_blend.is_none();
        if (setBlend && (!py::isinstance<py::int_>(terrain_blend) ||
                         py::isinstance<py::bool_>(terrain_blend))) {
            throw py::value_error("terrain_blend requires an integer from 0 to 7");
        }
        int blend = setBlend ? terrain_blend.cast<int>() : 0;
        std::string soilName;
        const bool hasSoil = !soil.is_none();
        if (hasSoil) soilName = soil.cast<std::string>();
        // None means "leave alone"; an empty string clears the slot. Merging
        // the two would leave no way to unbind a material.
        std::string materialName;
        const bool hasMaterial = !material.is_none();
        if (hasMaterial) materialName = material.cast<std::string>();
        float uvScale = 1.0f;
        const bool hasUvScale = !uv_scale.is_none();
        if (hasUvScale) uvScale = uv_scale.cast<float>();
        float strength = 1.0f;
        const bool hasStrength = !overlay_strength.is_none();
        if (hasStrength) strength = overlay_strength.cast<float>();
        bool ignoreCover = false;
        const bool hasIgnoreCover = !overlay_ignore_cover.is_none();
        if (hasIgnoreCover) ignoreCover = overlay_ignore_cover.cast<bool>();
        requireResult(rtapi::setTerrainLayer(name, slot,
                                             hasMaterial ? &materialName : nullptr,
                                             hasUvScale ? &uvScale : nullptr,
                                             hasStrength ? &strength : nullptr,
                                             hasIgnoreCover ? &ignoreCover : nullptr,
                                             setBlend ? &blend : nullptr,
                                             hasSoil ? &soilName : nullptr));
    }, py::arg("name"), py::arg("slot"), py::arg("material") = py::none(),
       py::arg("uv_scale") = py::none(), py::arg("overlay_strength") = py::none(),
       py::arg("overlay_ignore_cover") = py::none(), py::arg("terrain_blend") = py::none(),
       py::arg("soil") = py::none(),
       "Terrain-wide terrain_blend bits: 1 height, 2 distant macro, 4 triplanar. "
       "Bind or edit one terrain layer slot. material=\"\" clears the slot; "
       "clearing a semantic overlay restores the built-in shading for that "
       "channel. overlay_strength applies to slots 4-7 only. "
       "overlay_ignore_cover exempts a slot from snow burial - overlays "
       "normally render UNDER the snow the splat map placed, because a "
       "semantic value is a measurement and its coverage is a visibility "
       "decision.");
    terrain.def("list_satmap_presets", []() {
        std::vector<rtapi::TerrainSatMapPresetInfo> presets;
        requireResult(rtapi::listTerrainSatMapPresets(presets));
        py::list result;
        for (const auto& preset : presets) {
            py::dict item;
            item["id"] = preset.id; item["label"] = preset.label;
            item["category"] = preset.category; item["description"] = preset.description;
            item["version"] = preset.version; item["layer_count"] = preset.layer_count;
            result.append(item);
        }
        return result;
    });
    terrain.def("apply_satmap_preset", [](const std::string& name, const std::string& preset) {
        std::vector<std::string> warnings;
        requireResult(rtapi::applyTerrainSatMapPreset(name, preset, warnings));
        return warnings;
    }, py::arg("name"), py::arg("preset"));
    terrain.def("slope_area_fit", [](const std::string& name) {
        rtapi::TerrainSlopeAreaFit fit;
        requireResult(rtapi::getTerrainSlopeAreaFit(name, fit));
        py::dict out;
        out["measured"] = fit.measured;
        out["r_squared"] = fit.r_squared;
        out["concavity_index"] = fit.concavity_index;
        out["intercept"] = fit.intercept;
        out["bin_count"] = fit.bin_count;
        out["channel_cells"] = fit.channel_cells;
        out["flow_peak"] = fit.flow_peak;
        out["status"] = fit.status;
        return out;
    }, py::arg("name"),
       "Fit S = k * A^-theta over the channel network. A fluvially graded "
       "landscape gives a straight log-log line with theta near 0.4-0.6; "
       "noise and diffusion scatter. Judge r_squared before theta - a "
       "confident theta fitted to scatter is worse than no number.");
    terrain.def("landform_stats", [](const std::string& name) {
        rtapi::TerrainLandformStats st;
        requireResult(rtapi::getTerrainLandformStats(name, st));
        py::dict out;
        out["measured"] = st.measured;
        out["status"] = st.status;
        out["width"] = st.width;
        out["height"] = st.height;
        out["size_meters"] = st.size_meters;
        out["cell_meters"] = st.cell_meters;
        out["relief_meters"] = st.relief_meters;
        out["flat_fraction"] = st.flat_fraction;
        out["gentle_fraction"] = st.gentle_fraction;
        out["median_slope_deg"] = st.median_slope_deg;
        out["p95_slope_deg"] = st.p95_slope_deg;
        out["cliff_fraction"] = st.cliff_fraction;
        out["roughness_slope_ratio"] = st.roughness_slope_ratio;
        out["steep_roughness_meters"] = st.steep_roughness_meters;
        out["gentle_roughness_meters"] = st.gentle_roughness_meters;
        out["relief_window_meters"] = st.relief_window_meters;
        out["relief_window_relief"] = st.relief_window_relief;
        out["broad_growth"] = st.broad_growth;
        out["landform_scale_meters"] = st.landform_scale_meters;
        out["landform_scale_saturated"] = st.landform_scale_saturated;
        out["realised_hurst"] = st.realised_hurst;
        out["hurst_sample_count"] = st.hurst_sample_count;
        out["spectrum_kink"] = st.spectrum_kink;
        out["spectrum_kink_signed"] = st.spectrum_kink_signed;
        out["spectrum_kink_meters"] = st.spectrum_kink_meters;
        out["local_relief_p10"] = st.local_relief_p10;
        out["local_relief_p90"] = st.local_relief_p90;
        out["local_relief_ratio"] = st.local_relief_ratio;
        out["lowland_fraction"] = st.lowland_fraction;
        out["midland_fraction"] = st.midland_fraction;
        out["hypsometric_integral"] = st.hypsometric_integral;
        return out;
    }, py::arg("name"),
       "Shape statistics measured on the BAKED heightfield, never read back "
       "from a generator's own settings. relief_window_meters and "
       "relief_window_relief are the relief-vs-window ladder itself; "
       "broad_growth is the relief added by the last doubling of the window "
       "and is the sharpest read on it: near 1.0 the field is already "
       "uncorrelated at a quarter of the tile, so there are no landforms at "
       "the tile's own scale and the map reads as one texture repeated. "
       "landform_scale_meters is the growth knee, coarse and octave-quantised, "
       "and it is NOT expected to equal the authored Feature Size. "
       "cliff_fraction is the area over 40 degrees - ground too steep to "
       "hold soil, so the share that must read as bare rock - and "
       "roughness_slope_ratio is cell-scale roughness on the steepest fifth "
       "over the gentlest fifth. Read those two TOGETHER: a terrain with no "
       "steep ground still scores a high ratio, because its steepest fifth is "
       "only its least flat fifth. "
       "local_relief_ratio near 1 "
       "means every part of the map is equally rugged - no massifs, no basins. "
       "lowland_fraction well under midland_fraction means the hypsometry is "
       "gaussian rather than depositional, which is what a fitted fBm gives "
       "and what a landscape does not. "
       "spectrum_kink is macro-micro coherence in one number: the largest "
       "departure of any octave from the fitted power law, in the same units "
       "as realised_hurst. A landscape whose layers agree has ONE law from "
       "the grid to the landform, so a detail pass that does not match what "
       "it sits on, or a band guard quietly dropping octaves, shows up here "
       "and ONLY here - slope, relief and hypsometry all stay healthy while "
       "it is there. Under about 0.05 the scales are one landscape. "
       "spectrum_kink_meters names the window it sits at and "
       "spectrum_kink_signed says which way: negative is starved of detail "
       "at that scale, positive is carrying too much. "
       "realised_hurst is fitted only below "
       "landform_scale_meters; above it the curve flattens by construction and "
       "including those windows drags any exponent toward 0.5.");
    terrain.def("flow_authority", [](const std::string& name) {
        rtapi::TerrainFlowAuthority authority;
        requireResult(rtapi::getTerrainFlowAuthority(name, authority));
        py::dict out;
        out["has_flow_node"] = authority.has_flow_node;
        out["evaluated"] = authority.evaluated;
        out["discharge_measured"] = authority.discharge_measured;
        out["erosion_unwired"] = authority.erosion_unwired;
        out["source"] = authority.source;
        out["has_river_network"] = authority.has_river_network;
        out["river_network_source"] = authority.river_network_source;
        out["river_area_physical"] = authority.river_area_physical;
        out["river_direction_channels"] = authority.river_direction_channels;
        out["river_lake_mask_connected"] = authority.river_lake_mask_connected;
        out["river_lake_spill_connected"] = authority.river_lake_spill_connected;
        return out;
    }, py::arg("name"),
       "Report which field the graph's Flow node classified. source == "
       "\"derived_erosion_unwired\" means the graph has an erosion sim whose "
       "discharge is not wired into Flow, so channels come from bare geometry "
       "while the render shows the eroded surface. river_network_source reports "
       "whether River Network reads one paired authority (\"watershed\") or two "
       "different producers (\"mixed\"). It no longer answers \"hydraulic\": the "
       "compact port contract moved Drainage Area and Flow Direction off "
       "Hydraulic Erosion, so a network fed from its Flow pin (sediment "
       "transport, not discharge) reads as mixed. "
       "river_lake_mask_connected and river_lake_spill_connected diagnose the "
       "accepted-lake exclusion and inlet-to-outlet transfer contract.");
    terrain.def("calculate_flow", [](const std::string& name) {
        rtapi::TerrainFlowStats stats;
        requireResult(rtapi::calculateTerrainFlow(name, stats));
        py::dict out;
        out["width"] = stats.width;
        out["height"] = stats.height;
        out["max_accumulation"] = stats.max_accumulation;
        out["mean_accumulation"] = stats.mean_accumulation;
        out["channel_cells"] = stats.channel_cells;
        out["border_terminations"] = stats.border_terminations;
        out["inland_terminations"] = stats.inland_terminations;
        out["inland_termination_ratio"] = stats.inland_termination_ratio;
        return out;
    }, py::arg("name"));
    terrain.def("sample_height", [](const std::string& name, float world_x, float world_z) {
        float height = 0.0f;
        requireResult(rtapi::sampleTerrainHeight(name, world_x, world_z, height));
        return height;
    }, py::arg("name"), py::arg("world_x"), py::arg("world_z"));
    // Terrain brush strokes. `dabs` is a sequence of (world_x, world_z) pairs;
    // a stroke is a drag, so the surface takes the whole path rather than one
    // point. Returns the before/after measurement, not just success.
    auto read_terrain_dabs = [](const py::sequence& dabs) {
        std::vector<rtapi::TerrainBrushDab> out;
        for (const auto& item : dabs) {
            py::sequence pair = py::cast<py::sequence>(item);
            if (py::len(pair) != 2)
                throw std::runtime_error("each terrain dab must be (world_x, world_z)");
            rtapi::TerrainBrushDab dab;
            dab.world_x = py::cast<float>(pair[0]);
            dab.world_z = py::cast<float>(pair[1]);
            out.push_back(dab);
        }
        if (out.empty()) throw std::runtime_error("a terrain stroke needs at least one dab");
        return out;
    };
    terrain.def("sculpt", [read_terrain_dabs](const std::string& name, const py::sequence& dabs,
                                              const py::kwargs& kwargs) -> py::dict {
        rtapi::TerrainSculptSettings settings;
        if (kwargs.contains("mode")) settings.mode = py::cast<std::string>(kwargs["mode"]);
        if (kwargs.contains("radius")) settings.radius = py::cast<float>(kwargs["radius"]);
        if (kwargs.contains("strength")) settings.strength = py::cast<float>(kwargs["strength"]);
        if (kwargs.contains("curve")) settings.curve = py::cast<float>(kwargs["curve"]);
        if (kwargs.contains("dt")) settings.dt = py::cast<float>(kwargs["dt"]);
        if (kwargs.contains("use_fixed_height")) settings.use_fixed_height = py::cast<bool>(kwargs["use_fixed_height"]);
        if (kwargs.contains("flatten_target")) settings.flatten_target = py::cast<float>(kwargs["flatten_target"]);
        if (kwargs.contains("stamp_texture")) settings.stamp_texture_path = py::cast<std::string>(kwargs["stamp_texture"]);
        if (kwargs.contains("stamp_rotation")) settings.stamp_rotation = py::cast<float>(kwargs["stamp_rotation"]);
        if (kwargs.contains("undo")) settings.undo = py::cast<bool>(kwargs["undo"]);
        rtapi::TerrainBrushResult out;
        requireResult(rtapi::sculptTerrain(name, read_terrain_dabs(dabs), settings, out));
        py::dict d;
        d["dab_count"] = out.dab_count;
        d["height_before"] = out.height_before;
        d["height_after"] = out.height_after;
        d["height_delta"] = out.height_after - out.height_before;
        d["field_min_before"] = out.field_min_before;
        d["field_max_before"] = out.field_max_before;
        d["field_min_after"] = out.field_min_after;
        d["field_max_after"] = out.field_max_after;
        return d;
    }, py::arg("name"), py::arg("dabs"),
       "Run a terrain sculpt stroke. mode=raise|lower|flatten|smooth|stamp. "
       "Returns the world height under the first dab before and after, so a "
       "raise that does not raise is visible as height_delta <= 0.");
    terrain.def("paint_splat", [read_terrain_dabs](const std::string& name, const py::sequence& dabs,
                                                   const py::kwargs& kwargs) -> py::dict {
        rtapi::TerrainSplatPaintSettings settings;
        if (kwargs.contains("channel")) settings.channel = py::cast<int>(kwargs["channel"]);
        if (kwargs.contains("radius")) settings.radius = py::cast<float>(kwargs["radius"]);
        if (kwargs.contains("strength")) settings.strength = py::cast<float>(kwargs["strength"]);
        if (kwargs.contains("dt")) settings.dt = py::cast<float>(kwargs["dt"]);
        if (kwargs.contains("undo")) settings.undo = py::cast<bool>(kwargs["undo"]);
        rtapi::TerrainSplatPaintResult out;
        requireResult(rtapi::paintTerrainSplat(name, read_terrain_dabs(dabs), settings, out));
        py::dict d;
        d["dab_count"] = out.dab_count;
        d["channel"] = out.channel;
        d["coverage_before"] = out.coverage_before;
        d["coverage_after"] = out.coverage_after;
        d["coverage_delta"] = out.coverage_after - out.coverage_before;
        return d;
    }, py::arg("name"), py::arg("dabs"),
       "Paint one terrain splat channel along a stroke. Returns the mean channel "
       "weight over the splat map before and after: a stroke that leaves "
       "coverage_delta at 0 did not paint.");
    terrain.def("carve_river", [](const std::string& name, const std::string& river,
                                   const py::kwargs& kwargs) {
        rtapi::TerrainRiverCarveSettings settings;
        if (kwargs.contains("mode")) settings.mode = py::cast<std::string>(kwargs["mode"]);
        if (kwargs.contains("depth_multiplier")) settings.depth_multiplier = py::cast<float>(kwargs["depth_multiplier"]);
        if (kwargs.contains("smoothness")) settings.smoothness = py::cast<float>(kwargs["smoothness"]);
        if (kwargs.contains("post_erosion")) settings.post_erosion = py::cast<bool>(kwargs["post_erosion"]);
        if (kwargs.contains("post_erosion_iterations")) settings.post_erosion_iterations = py::cast<int>(kwargs["post_erosion_iterations"]);
        if (kwargs.contains("noise_strength")) settings.noise_strength = py::cast<float>(kwargs["noise_strength"]);
        if (kwargs.contains("deep_pools")) settings.deep_pools = py::cast<bool>(kwargs["deep_pools"]);
        if (kwargs.contains("riffles")) settings.riffles = py::cast<bool>(kwargs["riffles"]);
        if (kwargs.contains("asymmetric_banks")) settings.asymmetric_banks = py::cast<bool>(kwargs["asymmetric_banks"]);
        if (kwargs.contains("point_bars")) settings.point_bars = py::cast<bool>(kwargs["point_bars"]);
        if (kwargs.contains("undo")) settings.undo = py::cast<bool>(kwargs["undo"]);
        requireResult(rtapi::carveTerrainRiver(name, river, settings));
    }, py::arg("name"), py::arg("river"));
    terrain.def("list_rivers", []() {
        std::vector<rtapi::TerrainRiverInfo> rivers;
        requireResult(rtapi::listTerrainRivers(rivers));
        py::list result;
        for (const auto& river : rivers) {
            py::dict item;
            item["id"] = river.id;
            item["name"] = river.name;
            item["control_points"] = river.control_point_count;
            item["follow_terrain"] = river.follow_terrain;
            result.append(std::move(item));
        }
        return result;
    });

    py::module_ hair = module.def_submodule("hair", "Deterministic hair groom generation and styling");
    rtpy::registerHairCardBindings(hair);
    auto hair_settings_to_dict = [](const rtapi::HairSettings& s) {
        py::dict d;
#define RT_HAIR_PY_FIELD(name) d[#name] = s.name
        RT_HAIR_PY_FIELD(guide_count); RT_HAIR_PY_FIELD(children_per_guide);
        RT_HAIR_PY_FIELD(points_per_strand); RT_HAIR_PY_FIELD(length);
        RT_HAIR_PY_FIELD(length_variation); RT_HAIR_PY_FIELD(root_radius);
        RT_HAIR_PY_FIELD(tip_radius); RT_HAIR_PY_FIELD(clumpiness);
        RT_HAIR_PY_FIELD(child_radius); RT_HAIR_PY_FIELD(curl_frequency);
        RT_HAIR_PY_FIELD(curl_radius); RT_HAIR_PY_FIELD(wave_frequency);
        RT_HAIR_PY_FIELD(wave_amplitude); RT_HAIR_PY_FIELD(frizz);
        RT_HAIR_PY_FIELD(roughness); RT_HAIR_PY_FIELD(gravity);
        RT_HAIR_PY_FIELD(force_influence); RT_HAIR_PY_FIELD(use_dynamics);
        RT_HAIR_PY_FIELD(physics_damping); RT_HAIR_PY_FIELD(physics_stiffness);
        RT_HAIR_PY_FIELD(physics_mass); RT_HAIR_PY_FIELD(use_tangent_shading);
        RT_HAIR_PY_FIELD(use_bspline); RT_HAIR_PY_FIELD(subdivisions);
        RT_HAIR_PY_FIELD(use_mesh_map); RT_HAIR_PY_FIELD(lift);
#undef RT_HAIR_PY_FIELD
        return d;
    };
    auto hair_info_to_dict = [hair_settings_to_dict](const rtapi::HairGroomInfo& info) {
        py::dict d;
        d["name"] = info.name; d["bound_mesh"] = info.bound_mesh;
        d["guide_count"] = info.guide_count; d["child_count"] = info.child_count;
        d["point_count"] = info.point_count; d["material"] = info.material;
        d["visible"] = info.visible; d["dirty"] = info.dirty;
        d["settings"] = hair_settings_to_dict(info.settings);
        unsigned lighting=0;
        if(rtapi::getHairCinematicBounces(info.name,lighting).ok) d["cinematic_bounces"]=lighting;
        nlohmann::json physical;
        if(rtapi::getHairMaterialParams(info.name,physical).ok)
            d["material_params"]=py::module_::import("json").attr("loads")(physical.dump());
        if (!info.strands.empty()) {
            py::list strands_list;
            for (const auto& s : info.strands) {
                py::list pts;
                for (const auto& p : s.points) pts.append(py::make_tuple(p.x, p.y, p.z));
                py::dict sd;
                sd["points"] = pts;
                sd["has_coat_color"] = s.has_coat_color;
                sd["coat_color"] = py::make_tuple(s.coat_color.x, s.coat_color.y, s.coat_color.z);
                strands_list.append(sd);
            }
            d["strands"] = strands_list;
        }
        return d;
    };
    auto apply_hair_kwargs = [](rtapi::HairSettings& s, const py::kwargs& k) {
#define RT_HAIR_KW(name, type) if (k.contains(#name)) s.name = py::cast<type>(k[#name])
        RT_HAIR_KW(guide_count, uint32_t); RT_HAIR_KW(children_per_guide, uint32_t);
        RT_HAIR_KW(points_per_strand, uint32_t); RT_HAIR_KW(length, float);
        RT_HAIR_KW(length_variation, float); RT_HAIR_KW(root_radius, float);
        RT_HAIR_KW(tip_radius, float); RT_HAIR_KW(clumpiness, float);
        RT_HAIR_KW(child_radius, float); RT_HAIR_KW(curl_frequency, float);
        RT_HAIR_KW(curl_radius, float); RT_HAIR_KW(wave_frequency, float);
        RT_HAIR_KW(wave_amplitude, float); RT_HAIR_KW(frizz, float);
        RT_HAIR_KW(roughness, float); RT_HAIR_KW(gravity, float);
        RT_HAIR_KW(force_influence, float); RT_HAIR_KW(use_dynamics, bool);
        RT_HAIR_KW(physics_damping, float); RT_HAIR_KW(physics_stiffness, float);
        RT_HAIR_KW(physics_mass, float); RT_HAIR_KW(use_tangent_shading, bool);
        RT_HAIR_KW(use_bspline, bool); RT_HAIR_KW(subdivisions, uint32_t);
        RT_HAIR_KW(use_mesh_map, bool); RT_HAIR_KW(lift, float);
#undef RT_HAIR_KW
    };
    hair.def("list", [hair_info_to_dict]() {
        std::vector<rtapi::HairGroomInfo> grooms;
        requireResult(rtapi::listHairGrooms(grooms));
        py::list out; for (const auto& groom : grooms) out.append(hair_info_to_dict(groom));
        return out;
    });
    hair.def("get", [hair_info_to_dict](const std::string& name, bool include_strands) {
        rtapi::HairGroomInfo info; requireResult(rtapi::getHairGroom(name, info, include_strands));
        return hair_info_to_dict(info);
    }, py::arg("name"), py::arg("include_strands") = false);
    hair.def("create", [hair_info_to_dict, apply_hair_kwargs](const std::string& mesh,
             const std::string& name, const py::kwargs& kwargs) {
        rtapi::HairSettings settings; apply_hair_kwargs(settings, kwargs);
        rtapi::HairGroomInfo info;
        requireResult(rtapi::createHairGroom(mesh, name, settings, info));
        return hair_info_to_dict(info);
    }, py::arg("mesh"), py::arg("name") = "HairGroom");
    hair.def("update", [apply_hair_kwargs](const std::string& name, const py::kwargs& kwargs) {
        if(kwargs.contains("material_params")) {
            if(kwargs.size()!=1)throw std::runtime_error("set material_params separately from groom settings");
            auto text=py::cast<std::string>(py::module_::import("json").attr("dumps")(kwargs["material_params"],py::arg("allow_nan")=false));
            requireResult(rtapi::updateHairMaterialParams(name,nlohmann::json::parse(text)));
            return;
        }
        if(kwargs.contains("cinematic_bounces")) {
            if(kwargs.size()!=1)throw std::runtime_error("set cinematic_bounces separately from geometry settings");
            auto v=kwargs["cinematic_bounces"];
            if(!py::isinstance<py::int_>(v)||py::isinstance<py::bool_>(v))
                throw std::runtime_error("cinematic_bounces must be an integer from 0 to 16");
            requireResult(rtapi::setHairCinematicBounces(name,py::cast<int>(v)));
            return;
        }
        rtapi::HairGroomInfo info; requireResult(rtapi::getHairGroom(name, info));
        apply_hair_kwargs(info.settings, kwargs);
        bool visible = info.visible;
        const bool* visible_ptr = nullptr;
        if (kwargs.contains("visible")) { visible = py::cast<bool>(kwargs["visible"]); visible_ptr = &visible; }
        requireResult(rtapi::updateHairGroom(name, info.settings, visible_ptr));
    }, py::arg("name"));
    hair.def("rename", [hair_info_to_dict](const std::string& name, const std::string& new_name) {
        rtapi::HairGroomInfo info; requireResult(rtapi::renameHairGroom(name, new_name, info));
        return hair_info_to_dict(info);
    }, py::arg("name"), py::arg("new_name"));
    hair.def("remove", [](const std::string& name) { requireResult(rtapi::removeHairGroom(name)); }, py::arg("name"));
    hair.def("restyle", [](const std::string& name) { requireResult(rtapi::restyleHairGroom(name)); }, py::arg("name"));
    hair.def("list_presets", []() {
        std::vector<std::string> presets; requireResult(rtapi::listHairPresets(presets));
        return presets;
    });
    hair.def("apply_preset", [](const std::string& name, const std::string& preset) {
        requireResult(rtapi::applyHairPreset(name, preset));
    }, py::arg("name"), py::arg("preset"));
    hair.def("trim", [](const std::string& name, float length_factor) {
        requireResult(rtapi::trimHairGroom(name, length_factor));
    }, py::arg("name"), py::arg("length_factor"));
    hair.def("grow", [](const std::string& name, float length_factor) {
        requireResult(rtapi::growHairGroom(name, length_factor));
    }, py::arg("name"), py::arg("length_factor"));
    hair.def("comb", [](const std::string& name, const py::handle& direction,
                          float strength, float root_stiffness) {
        requireResult(rtapi::combHairGroom(name, vec3FromPython(direction), strength, root_stiffness));
    }, py::arg("name"), py::arg("direction"), py::arg("strength") = 0.5f,
       py::arg("root_stiffness") = 0.75f);
    hair.def("smooth", [](const std::string& name, float strength, int iterations) {
        requireResult(rtapi::smoothHairGroom(name, strength, iterations));
    }, py::arg("name"), py::arg("strength") = 0.5f, py::arg("iterations") = 2);
    hair.def("reset_simulation", [](const std::string& name) {
        requireResult(rtapi::resetHairSimulation(name));
    }, py::arg("name"));
    hair.def("bake", [](const std::string& name) {
        requireResult(rtapi::bakeHairGroom(name));
    }, py::arg("name"));

    py::module_ paint = module.def_submodule("paint", "Deterministic mesh paint layer automation");
    // rt.paint.wet_* (GPU wet paint) lives in RtPythonPaintWet.cpp.
    rtpy::registerPaintWetBindings(paint);
    auto paint_layer_to_dict = [](const rtapi::PaintLayerInfo& layer) {
        py::dict d;
        d["index"] = layer.index; d["id"] = layer.id; d["name"] = layer.name;
        d["visible"] = layer.visible; d["locked"] = layer.locked;
        d["opacity"] = layer.opacity; d["blend_mode"] = layer.blend_mode;
        d["channels"] = layer.channels;
        return d;
    };
    auto paint_target_to_dict = [paint_layer_to_dict](const rtapi::PaintTargetInfo& info) {
        py::dict d;
        d["object"] = info.object_name; d["material_id"] = info.material_id;
        d["resolution"] = info.resolution; d["channels"] = info.channels;
        py::list layers; for (const auto& layer : info.layers) layers.append(paint_layer_to_dict(layer));
        d["layers"] = std::move(layers);
        return d;
    };
    paint.def("get", [paint_target_to_dict](const std::string& object, int material_id) {
        rtapi::PaintTargetInfo info; requireResult(rtapi::getPaintTarget(object, material_id, info));
        return paint_target_to_dict(info);
    }, py::arg("object"), py::arg("material_id") = -1);
    paint.def("ensure", [paint_target_to_dict](const std::string& object, int material_id, int resolution) {
        rtapi::PaintTargetInfo info;
        requireResult(rtapi::ensurePaintTarget(object, material_id, resolution, info));
        return paint_target_to_dict(info);
    }, py::arg("object"), py::arg("material_id") = -1, py::arg("resolution") = 1024);
    paint.def("add_layer", [paint_layer_to_dict](const std::string& object, const std::string& name,
                                                   int material_id, int insert_at) {
        rtapi::PaintLayerInfo info;
        requireResult(rtapi::addPaintLayer(object, material_id, name, insert_at, info));
        return paint_layer_to_dict(info);
    }, py::arg("object"), py::arg("name") = "Paint Layer", py::arg("material_id") = -1,
       py::arg("insert_at") = -1);
    paint.def("remove_layer", [](const std::string& object, int layer_index, int material_id) {
        requireResult(rtapi::removePaintLayer(object, material_id, layer_index));
    }, py::arg("object"), py::arg("layer_index"), py::arg("material_id") = -1);
    paint.def("update_layer", [](const std::string& object, int layer_index, int material_id,
                                   const py::kwargs& kwargs) {
        std::string name, blend; bool visible = true, locked = false; float opacity = 1.0f;
        const std::string* p_name = nullptr; const std::string* p_blend = nullptr;
        const bool* p_visible = nullptr; const bool* p_locked = nullptr; const float* p_opacity = nullptr;
        if (kwargs.contains("name")) { name = py::cast<std::string>(kwargs["name"]); p_name = &name; }
        if (kwargs.contains("visible")) { visible = py::cast<bool>(kwargs["visible"]); p_visible = &visible; }
        if (kwargs.contains("locked")) { locked = py::cast<bool>(kwargs["locked"]); p_locked = &locked; }
        if (kwargs.contains("opacity")) { opacity = py::cast<float>(kwargs["opacity"]); p_opacity = &opacity; }
        if (kwargs.contains("blend_mode")) { blend = py::cast<std::string>(kwargs["blend_mode"]); p_blend = &blend; }
        requireResult(rtapi::updatePaintLayer(object, material_id, layer_index, p_name, p_visible,
                                               p_locked, p_opacity, p_blend));
    }, py::arg("object"), py::arg("layer_index"), py::arg("material_id") = -1);
    paint.def("fill", [](const std::string& object, int layer_index, const std::string& channel,
                           const py::handle& color, int material_id) {
        requireResult(rtapi::fillPaintLayer(object, material_id, layer_index, channel,
                                             vec3FromPython(color)));
    }, py::arg("object"), py::arg("layer_index"), py::arg("channel"),
       py::arg("color"), py::arg("material_id") = -1);
    paint.def("clear_channel", [](const std::string& object, int layer_index,
                                    const std::string& channel, int material_id) {
        requireResult(rtapi::clearPaintLayerChannel(object, material_id, layer_index, channel));
    }, py::arg("object"), py::arg("layer_index"), py::arg("channel"),
       py::arg("material_id") = -1);
    paint.def("duplicate_layer", [paint_layer_to_dict](const std::string& object,
              int layer_index, int material_id) {
        rtapi::PaintLayerInfo info;
        requireResult(rtapi::duplicatePaintLayer(object, material_id, layer_index, info));
        return paint_layer_to_dict(info);
    }, py::arg("object"), py::arg("layer_index"), py::arg("material_id") = -1);
    paint.def("move_layer", [](const std::string& object, int from_index, int to_index,
                                 int material_id) {
        requireResult(rtapi::movePaintLayer(object, material_id, from_index, to_index));
    }, py::arg("object"), py::arg("from_index"), py::arg("to_index"),
       py::arg("material_id") = -1);
    paint.def("merge_down", [](const std::string& object, int layer_index, int material_id) {
        requireResult(rtapi::mergePaintLayerDown(object, material_id, layer_index));
    }, py::arg("object"), py::arg("layer_index"), py::arg("material_id") = -1);
    paint.def("flatten", [](const std::string& object, int material_id) {
        requireResult(rtapi::flattenPaintLayers(object, material_id));
    }, py::arg("object"), py::arg("material_id") = -1);
    paint.def("bake_height_to_normal", [](const std::string& object, float strength,
                                            bool clear_height, int material_id) {
        requireResult(rtapi::bakePaintHeightToNormal(object, material_id, strength, clear_height));
    }, py::arg("object"), py::arg("strength") = 4.0f,
       py::arg("clear_height") = false, py::arg("material_id") = -1);
    paint.def("import_channel", [](const std::string& object, int layer_index,
                                     const std::string& channel, const std::string& filepath,
                                     int material_id) {
        requireResult(rtapi::importPaintChannel(object, material_id, layer_index, channel, filepath));
    }, py::arg("object"), py::arg("layer_index"), py::arg("channel"),
       py::arg("filepath"), py::arg("material_id") = -1);
    paint.def("export_channel", [](const std::string& object, const std::string& channel,
                                     const std::string& filepath, int layer_index, int material_id) {
        requireResult(rtapi::exportPaintChannel(object, material_id, layer_index, channel, filepath));
    }, py::arg("object"), py::arg("channel"), py::arg("filepath"),
       py::arg("layer_index") = -1, py::arg("material_id") = -1);
    paint.def("list_mask_presets", []() {
        std::vector<std::string> presets; requireResult(rtapi::listPaintMaskPresets(presets));
        return presets;
    });
    paint.def("apply_mask", [](const std::string& object, int layer_index,
                                 const std::string& preset, float strength,
                                 unsigned int seed, int material_id) {
        requireResult(rtapi::applyPaintMaskPreset(object, material_id, layer_index,
                                                   preset, strength, seed));
    }, py::arg("object"), py::arg("layer_index"), py::arg("preset"),
       py::arg("strength") = 1.0f, py::arg("seed") = 1337,
       py::arg("material_id") = -1);

    py::module_ sculpt = module.def_submodule("sculpt", "Deterministic flat-mesh sculpt automation");
    auto sculpt_points = [](const py::iterable& values) {
        std::vector<Vec3> result;
        for (const py::handle value : values) result.push_back(vec3FromPython(value));
        return result;
    };
    sculpt.def("get", [](const std::string& object) {
        rtapi::SculptInfo info; requireResult(rtapi::getSculptInfo(object, info));
        py::dict d; d["object"] = info.object_name; d["vertex_count"] = info.vertex_count;
        d["has_mask"] = info.has_mask; d["mask_min"] = info.mask_min; d["mask_max"] = info.mask_max;
        return d;
    }, py::arg("object"));
    sculpt.def("stroke", [sculpt_points](const std::string& object, const std::string& tool,
                 const py::iterable& points, float radius, float strength, float falloff,
                 const py::handle& direction, unsigned int seed, bool use_mask, bool undo) {
        rtapi::SculptStrokeSettings s; s.tool = tool; s.points = sculpt_points(points);
        s.radius = radius; s.strength = strength; s.falloff = falloff;
        s.direction = vec3FromPython(direction); s.seed = seed; s.use_mask = use_mask; s.undo = undo;
        requireResult(rtapi::applySculptStroke(object, s));
    }, py::arg("object"), py::arg("tool"), py::arg("points"), py::arg("radius") = 0.25f,
       py::arg("strength") = 0.05f, py::arg("falloff") = 0.75f,
       py::arg("direction") = py::make_tuple(0.0f, 1.0f, 0.0f), py::arg("seed") = 1337,
       py::arg("use_mask") = true, py::arg("undo") = true);
    sculpt.def("paint_mask", [sculpt_points](const std::string& object, const py::iterable& points,
                 float radius, float value, float strength, bool undo) {
        requireResult(rtapi::paintSculptMask(object, sculpt_points(points), radius, value, strength, undo));
    }, py::arg("object"), py::arg("points"), py::arg("radius"), py::arg("value"),
       py::arg("strength") = 1.0f, py::arg("undo") = true);
    sculpt.def("mask_operation", [](const std::string& object, const std::string& operation,
                                      unsigned int seed, bool undo) {
        requireResult(rtapi::applySculptMaskOperation(object, operation, seed, undo));
    }, py::arg("object"), py::arg("operation"), py::arg("seed") = 1337, py::arg("undo") = true);

    // rt.select + rt.material + rt.lights live in RtPyScene.cpp (this TU was
    // already at its size budget when the scene-core surface was expanded).
    rtpy::registerSceneBindings(module);

    py::module_ anim = module.def_submodule("anim", "Keyframe animation (transform tracks)");
    registerClipBindingPython(anim);
    rtpy::registerPhysicalAnimationBindings(anim);
    rtpy::registerBoneAttachmentBindings(anim);
    rtpy::registerPropertyKeyBindings(anim);
    anim.def("insert_key", [](const std::string& object_name, const std::string& channel,
                              int frame, const py::handle& value) {
        requireResult(rtapi::insertKeyframe(object_name, channel, frame, vec3FromPython(value)));
    }, py::arg("object_name"), py::arg("channel"), py::arg("frame"), py::arg("value"));
    anim.def("remove_key", [](const std::string& object_name, int frame) {
        requireResult(rtapi::removeKeyframe(object_name, frame));
    }, py::arg("object_name"), py::arg("frame"));
    anim.def("list_keys", [](const std::string& object_name) {
        return rtapi::listKeyframes(object_name);
    }, py::arg("object_name"));

    // ── Skeletal playback (Faz 5.6c) ────────────────────────────────────
    // Transport + graph parameters only; node-graph topology is deliberately
    // not exposed while the animation runtime is still being decided.
    auto characterToDict = [](const rtapi::AnimCharacterInfo& info) -> py::dict {
        py::dict d;
        d["name"] = info.name;
        d["has_animation"] = info.has_animation;
        d["clip_count"] = info.clip_count;
        d["bone_count"] = info.bone_count;
        d["uses_graph"] = info.uses_graph;
        d["graph_asset_key"] = info.graph_asset_key;
        d["graph_follows_timeline"] = info.graph_follows_timeline;
        d["root_motion"] = info.root_motion;
        d["root_motion_bone"] = info.root_motion_bone;
        d["root_motion_resolved_bone"] = info.root_motion_resolved_bone;
        d["root_motion_cycle_travel"] = py::make_tuple(info.root_motion_cycle_travel.x,
                                                       info.root_motion_cycle_travel.y,
                                                       info.root_motion_cycle_travel.z);
        d["root_motion_travel_valid"] = info.root_motion_travel_valid;
        d["visible"] = info.visible;
        return d;
    };
    auto playbackToDict = [](const rtapi::AnimPlaybackInfo& info) -> py::dict {
        py::dict d;
        d["clip"] = info.clip;
        d["playing"] = info.playing;
        d["paused"] = info.paused;
        d["blending"] = info.blending;
        d["time"] = info.time;
        d["normalized_time"] = info.normalized_time;
        d["layer"] = info.layer;
        return d;
    };

    anim.def("characters", [characterToDict]() -> py::list {
        py::list out;
        for (const rtapi::AnimCharacterInfo& info : rtapi::listAnimCharacters())
            out.append(characterToDict(info));
        return out;
    });
    anim.def("character", [characterToDict](const std::string& character) {
        rtapi::AnimCharacterInfo info;
        requireResult(rtapi::getAnimCharacter(character, info));
        return characterToDict(info);
    }, py::arg("character"));
    anim.def("clips", [](const std::string& character) -> py::list {
        std::vector<rtapi::AnimClipInfo> clips;
        requireResult(rtapi::listAnimClips(character, clips));
        py::list out;
        for (const rtapi::AnimClipInfo& clip : clips) {
            py::dict d;
            d["name"] = clip.name;
            d["duration_seconds"] = clip.duration_seconds;
            d["ticks_per_second"] = clip.ticks_per_second;
            d["loop"] = clip.loop;
            d["start_frame"] = clip.start_frame;
            d["end_frame"] = clip.end_frame;
            out.append(d);
        }
        return out;
    }, py::arg("character"));
    // Raw loader output, no character required. See RtApi.h: this is the number
    // an importer replacement has to reproduce exactly.
    anim.def("source_clips", []() -> py::list {
        std::vector<rtapi::AnimSourceClipInfo> clips;
        requireResult(rtapi::listAnimSourceClips(clips));
        py::list out;
        for (const rtapi::AnimSourceClipInfo& c : clips) {
            py::dict d;
            d["name"] = c.name;
            d["model_name"] = c.model_name;
            d["duration_ticks"] = c.duration_ticks;
            d["ticks_per_second"] = c.ticks_per_second;
            d["duration_seconds"] = c.duration_seconds;
            d["start_frame"] = c.start_frame;
            d["end_frame"] = c.end_frame;
            d["position_channels"] = c.position_channels;
            d["rotation_channels"] = c.rotation_channels;
            d["scaling_channels"] = c.scaling_channels;
            d["position_keys"] = c.position_keys;
            d["rotation_keys"] = c.rotation_keys;
            d["scaling_keys"] = c.scaling_keys;
            d["first_key_time"] = c.first_key_time;
            d["last_key_time"] = c.last_key_time;
            out.append(d);
        }
        return out;
    });
    anim.def("source_channels", [](const std::string& clip) -> py::list {
        std::vector<rtapi::AnimSourceChannelInfo> channels;
        requireResult(rtapi::listAnimSourceChannels(clip, channels));
        py::list out;
        for (const rtapi::AnimSourceChannelInfo& c : channels) {
            py::dict d;
            d["node_name"] = c.node_name;
            d["position_keys"] = c.position_keys;
            d["rotation_keys"] = c.rotation_keys;
            d["scaling_keys"] = c.scaling_keys;
            out.append(d);
        }
        return out;
    }, py::arg("clip") = std::string());
    anim.def("play", [](const std::string& character, const std::string& clip,
                        float blend, int layer) {
        requireResult(rtapi::playAnimClip(character, clip, blend, layer));
    }, py::arg("character"), py::arg("clip"), py::arg("blend") = 0.3f, py::arg("layer") = 0);
    anim.def("stop", [](const std::string& character, float blend_out, int layer) {
        requireResult(rtapi::stopAnimation(character, blend_out, layer));
    }, py::arg("character"), py::arg("blend_out") = 0.3f, py::arg("layer") = 0);
    anim.def("set_paused", [](const std::string& character, bool paused) {
        requireResult(rtapi::setAnimPaused(character, paused));
    }, py::arg("character"), py::arg("paused") = true);
    anim.def("set_time", [](const std::string& character, float seconds, int layer) {
        requireResult(rtapi::setAnimTime(character, seconds, layer));
    }, py::arg("character"), py::arg("seconds"), py::arg("layer") = 0);
    anim.def("set_speed", [](const std::string& character, float speed, int layer) {
        requireResult(rtapi::setAnimSpeed(character, speed, layer));
    }, py::arg("character"), py::arg("speed"), py::arg("layer") = 0);
    anim.def("set_loop", [](const std::string& character, bool loop, int layer) {
        requireResult(rtapi::setAnimLoop(character, loop, layer));
    }, py::arg("character"), py::arg("loop"), py::arg("layer") = 0);
    anim.def("set_root_motion", [](const std::string& character, bool enabled, const std::string& bone) {
        requireResult(rtapi::setAnimRootMotion(character, enabled, bone));
    }, py::arg("character"), py::arg("enabled"), py::arg("bone") = std::string());
    anim.def("status", [playbackToDict](const std::string& character, int layer) {
        rtapi::AnimPlaybackInfo info;
        requireResult(rtapi::getAnimPlayback(character, layer, info));
        return playbackToDict(info);
    }, py::arg("character"), py::arg("layer") = 0);
    anim.def("set_graph_param", [](const std::string& character, const std::string& name,
                                   const py::handle& value) {
        if (py::isinstance<py::bool_>(value))
            requireResult(rtapi::setAnimGraphBool(character, name, py::cast<bool>(value)));
        else
            requireResult(rtapi::setAnimGraphFloat(character, name, py::cast<float>(value)));
    }, py::arg("character"), py::arg("name"), py::arg("value"));
    anim.def("trigger_graph_param", [](const std::string& character, const std::string& name) {
        requireResult(rtapi::triggerAnimGraphParam(character, name));
    }, py::arg("character"), py::arg("name"));
    anim.def("graph_status", [playbackToDict](const std::string& character) {
        rtapi::AnimPlaybackInfo info;
        requireResult(rtapi::getAnimGraphPlayback(character, info));
        return playbackToDict(info);
    }, py::arg("character"));
    anim.def("state_machines", [](const std::string& character) {
        std::vector<rtapi::AnimStateMachineInfo> machines;
        requireResult(rtapi::listAnimStateMachines(character, machines));
        py::list out;
        for (const auto& m : machines) {
            py::list states;
            for (const auto& s : m.states) {
                py::dict d;
                d["name"] = s.name;
                d["is_default"] = s.is_default;
                d["is_current"] = s.is_current;
                d["pose_node_id"] = s.pose_node_id;
                d["pose_connected"] = s.pose_connected;
                states.append(d);
            }
            py::list transitions;
            for (const auto& t : m.transitions) {
                py::dict d;
                d["from"] = t.from;
                d["to"] = t.to;
                d["condition"] = t.condition;
                d["parameter"] = t.parameter;
                d["compare_value"] = t.compare_value;
                d["has_exit_time"] = t.has_exit_time;
                d["exit_time"] = t.exit_time;
                d["blend_time"] = t.blend_time;
                transitions.append(d);
            }
            py::dict entry;
            entry["node_id"] = m.node_id;
            entry["current_state"] = m.current_state;
            entry["target_state"] = m.target_state;
            entry["transitioning"] = m.transitioning;
            entry["transition_progress"] = m.transition_progress;
            entry["states"] = states;
            entry["transitions"] = transitions;
            entry["recent_events"] = m.recent_events;
            out.append(entry);
        }
        return out;
    }, py::arg("character"),
       "Live state machines of the character's RUNTIME graph: current state, "
       "transition progress, and whether each state's pose input resolves. "
       "pose_connected False means that state evaluates to an empty pose.");
    anim.def("force_state", [](const std::string& character, const std::string& state,
                               unsigned int node_id) {
        requireResult(rtapi::forceAnimState(character, state, node_id));
    }, py::arg("character"), py::arg("state"), py::arg("node_id") = 0u,
       "Jump straight to a state, cancelling any running transition. "
       "node_id 0 targets the character's first state machine.");

    py::module_ nodes = module.def_submodule("nodes",
        "Node graph construction (material / geometry / terrain graphs via NodeRegistry)");
    rtpy::registerNodeAuthoringBindings(nodes);
    nodes.def("graphs", [](const std::string& graph_type) {
        return rtapi::listNodeGraphs(graph_type);
    }, py::arg("graph_type"), "Existing graph names for material|geometry|terrain.");
    nodes.def("create_graph", [](const std::string& graph_type, const std::string& graph_name) {
        requireResult(rtapi::createNodeGraph(graph_type, graph_name));
    }, py::arg("graph_type"), py::arg("graph_name"),
       "Material graphs are keyed by material name and seeded from it; geometry "
       "graphs are keyed by object name and start empty. Terrain graphs come from "
       "rt.terrain.apply_preset.");
    nodes.def("remove_graph", [](const std::string& graph_type, const std::string& graph_name) {
        requireResult(rtapi::removeNodeGraph(graph_type, graph_name));
    }, py::arg("graph_type"), py::arg("graph_name"));
    nodes.def("apply", [](const std::string& graph_type, const std::string& graph_name) {
        rtapi::NodeGraphApplyInfo info;
        requireResult(rtapi::applyNodeGraph(graph_type, graph_name, info));
        py::dict out;
        out["ok"] = info.ok;
        out["warnings"] = info.warnings;
        out["errors"] = info.errors;
        return out;
    }, py::arg("graph_type"), py::arg("graph_name"),
       "Applies a graph to what it drives (material: the editor's own Apply — fold, "
       "publish, compile the per-pixel program, re-upload; geometry: Geo-DAG apply). "
       "Terrain keeps its async contract: use rt.terrain.evaluate. Returns "
       "{ok, warnings, errors} — warnings mirror the editor's diagnostics.");
    nodes.def("types", [] {
        py::list result;
        for (const rtapi::NodeTypeDesc& t : rtapi::listNodeTypes()) {
            py::dict item;
            item["type_id"] = t.type_id;
            item["category"] = t.category;
            item["display_name"] = t.display_name;
            item["description"] = t.description;
            result.append(std::move(item));
        }
        return result;
    });
    nodes.def("add", [](const std::string& graph_type, const std::string& graph_name,
                        const std::string& type_id) {
        unsigned int id = 0;
        requireResult(rtapi::addNode(graph_type, graph_name, type_id, id));
        return id;
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("type_id"));
    nodes.def("remove", [](const std::string& graph_type, const std::string& graph_name,
                           unsigned int node_id) {
        requireResult(rtapi::removeNode(graph_type, graph_name, node_id));
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("node_id"));
    nodes.def("link", [](const std::string& graph_type, const std::string& graph_name,
                         unsigned int from_node, int from_output,
                         unsigned int to_node, int to_input) {
        unsigned int link_id = 0;
        requireResult(rtapi::linkNodes(graph_type, graph_name, from_node, from_output,
                                       to_node, to_input, link_id));
        return link_id;
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("from_node"),
       py::arg("from_output"), py::arg("to_node"), py::arg("to_input"));
    nodes.def("link_by_key", [](const std::string& graph_type, const std::string& graph_name,
                                 unsigned int from_node, const std::string& from_output,
                                 unsigned int to_node, const std::string& to_input) {
        unsigned int link_id = 0;
        requireResult(rtapi::linkNodesByKey(graph_type, graph_name, from_node, from_output,
                                            to_node, to_input, link_id));
        return link_id;
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("from_node"),
       py::arg("from_output"), py::arg("to_node"), py::arg("to_input"));
    nodes.def("list", [](const std::string& graph_type, const std::string& graph_name) {
        std::vector<rtapi::NodeDesc> descs;
        requireResult(rtapi::listNodes(graph_type, graph_name, descs));
        py::list result;
        for (const rtapi::NodeDesc& d : descs) {
            py::dict item;
            item["id"] = d.id;
            item["type_id"] = d.type_id;
            item["display_name"] = d.display_name;
            item["inputs"] = d.input_count;
            item["outputs"] = d.output_count;
            result.append(std::move(item));
        }
        return result;
    }, py::arg("graph_type"), py::arg("graph_name"));

    nodes.def("list_ports", [](const std::string& graph_type, const std::string& graph_name,
                                unsigned int node_id) {
        std::vector<rtapi::NodePortInfo> ports;
        requireResult(rtapi::listNodePorts(graph_type, graph_name, node_id, ports));
        py::list result;
        for (const auto& p : ports) {
            py::dict item;
            item["index"] = p.index;
            item["direction"] = p.direction;
            item["key"] = p.key;
            item["name"] = p.name;
            item["type"] = p.data_type;
            item["exposure"] = p.exposure;
            item["section"] = p.section;
            item["visible"] = p.visible;
            item["connected"] = p.connected;
            result.append(std::move(item));
        }
        return result;
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("node_id"));
    nodes.def("set_port_visible", [](const std::string& graph_type,
                                      const std::string& graph_name,
                                      unsigned int node_id,
                                      const std::string& direction,
                                      const std::string& port_key,
                                      bool visible) {
        requireResult(rtapi::setNodePortVisible(graph_type, graph_name, node_id,
                                                direction, port_key, visible));
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("node_id"),
       py::arg("direction"), py::arg("port_key"), py::arg("visible"));

    // Node parameters (Faz 5.1b): a node's input-pin default values. list_params
    // enumerates them (index/name/type/connected/value); get/set_param address a
    // pin by input-slot index. A connected input keeps its link and ignores its
    // default until unlinked.
    nodes.def("list_params", [](const std::string& graph_type, const std::string& graph_name,
                                unsigned int node_id) {
        std::vector<rtapi::NodeParamInfo> params;
        requireResult(rtapi::listNodeParams(graph_type, graph_name, node_id, params));
        py::list result;
        for (const rtapi::NodeParamInfo& p : params) {
            py::dict item;
            item["index"] = p.index;
            item["name"] = p.name;
            item["type"] = p.data_type;
            item["connected"] = p.connected;
            item["value"] = nodeParamToPython(p.value);
            result.append(std::move(item));
        }
        return result;
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("node_id"));
    nodes.def("get_param", [](const std::string& graph_type, const std::string& graph_name,
                              unsigned int node_id, int pin_index) {
        rtapi::NodeParamValue value;
        requireResult(rtapi::getNodeParam(graph_type, graph_name, node_id, pin_index, value));
        return nodeParamToPython(value);
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("node_id"), py::arg("pin_index"));
    nodes.def("set_param", [](const std::string& graph_type, const std::string& graph_name,
                              unsigned int node_id, int pin_index, const py::handle& value) {
        requireResult(rtapi::setNodeParam(graph_type, graph_name, node_id, pin_index,
                                          nodeParamFromPython(value)));
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("node_id"),
       py::arg("pin_index"), py::arg("value"));
    nodes.def("list_properties", [](const std::string& graph_type, const std::string& graph_name,
                                     unsigned int node_id) {
        std::vector<rtapi::NodePropertyInfo> properties;
        requireResult(rtapi::listNodeProperties(graph_type, graph_name, node_id, properties));
        py::list result;
        for (const auto& p : properties) {
            py::dict item;
            item["name"] = p.name;
            item["type"] = p.data_type;
            item["value"] = nodeParamToPython(p.value);
            result.append(std::move(item));
        }
        return result;
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("node_id"));
    nodes.def("get_property", [](const std::string& graph_type, const std::string& graph_name,
                                  unsigned int node_id, const std::string& property) {
        rtapi::NodeParamValue value;
        requireResult(rtapi::getNodeProperty(graph_type, graph_name, node_id, property, value));
        return nodeParamToPython(value);
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("node_id"), py::arg("property"));
    nodes.def("set_property", [](const std::string& graph_type, const std::string& graph_name,
                                  unsigned int node_id, const std::string& property,
                                  const py::handle& value) {
        requireResult(rtapi::setNodeProperty(graph_type, graph_name, node_id, property,
                                              nodeParamFromPython(value)));
    }, py::arg("graph_type"), py::arg("graph_name"), py::arg("node_id"),
       py::arg("property"), py::arg("value"));

    // Events (Faz 3b). Callbacks fire on the main thread; re-acquire the GIL
    // there and never let a Python exception cross back into C++.
    module.def("on_frame_change", [](py::function fn) {
        return rtapi::addFrameChangeCallback([fn](int frame) {
            py::gil_scoped_acquire gil;
            try { fn(frame); }
            catch (const py::error_already_set& e) { appendConsoleLine(e.what()); }
        });
    }, py::arg("callback"));
    module.def("on_scene_load", [](py::function fn) {
        return rtapi::addSceneLoadCallback([fn]() {
            py::gil_scoped_acquire gil;
            try { fn(); }
            catch (const py::error_already_set& e) { appendConsoleLine(e.what()); }
        });
    }, py::arg("callback"));
    module.def("remove_frame_change_callback", &rtapi::removeFrameChangeCallback, py::arg("id"));
    module.def("remove_scene_load_callback", &rtapi::removeSceneLoadCallback, py::arg("id"));

    py::module_ camera = module.def_submodule("camera", "Active camera get/set (Faz 5.1a)");
    rtpy::registerLensWeatherBindings(camera);
    camera.def("get", [] {
        rtapi::CameraState s;
        requireResult(rtapi::getCamera(s));
        py::dict d;
        d["position"]       = vec3ToPython(s.position);
        d["target"]         = vec3ToPython(s.target);
        d["up"]             = vec3ToPython(s.up);
        d["fov"]            = s.fov;
        d["focus_distance"] = s.focus_distance;
        d["aperture"]       = s.aperture;
        d["lens_distortion"] = s.lens_distortion;
        d["auto_lens"]       = s.auto_lens;
        d["auto_exposure"]          = s.auto_exposure;
        d["use_physical_exposure"]  = s.use_physical_exposure;
        d["iso_preset_index"]       = s.iso_preset_index;
        d["shutter_preset_index"]   = s.shutter_preset_index;
        d["fstop_preset_index"]     = s.fstop_preset_index;
        d["ev_compensation"]        = s.ev_compensation;
        // Cozulmus + uygulanan: AYAR DEGIL SONUC.
        d["iso_value"]              = s.iso_value;
        d["shutter_seconds"]        = s.shutter_seconds;
        d["f_number"]               = s.f_number;
        d["exposure_factor"]        = s.exposure_factor;
        return d;
    });
    camera.def("set", [](const py::kwargs& kwargs) {
        // Only the provided fields change (rt.camera.set(position=(..), fov=60)).
        if (kwargs.contains("position"))
            requireResult(rtapi::setCameraPosition(vec3FromPython(kwargs["position"])));
        if (kwargs.contains("target"))
            requireResult(rtapi::setCameraTarget(vec3FromPython(kwargs["target"])));
        if (kwargs.contains("fov"))
            requireResult(rtapi::setCameraFov(py::cast<float>(kwargs["fov"])));
        if (kwargs.contains("focus_distance"))
            requireResult(rtapi::setCameraFocusDistance(py::cast<float>(kwargs["focus_distance"])));
        if (kwargs.contains("aperture"))
            requireResult(rtapi::setCameraAperture(py::cast<float>(kwargs["aperture"])));
        if (kwargs.contains("lens_distortion"))
            requireResult(rtapi::setCameraLensDistortion(py::cast<float>(kwargs["lens_distortion"])));
        // ★ AF: kamera odagini YAZAN bir arac oldugu icin kamera setter'lariyla
        //   ayni yerde duruyor; kapilarini `viewport.get_af` raporlar.
        if (kwargs.contains("af_area_mode") || kwargs.contains("af_focus_mode") ||
            kwargs.contains("af_selected_point") || kwargs.contains("af_points")) {
            const rtapi::ViewportAfInfo cur = rtapi::viewportAf();
            const bool en = kwargs.contains("af_points")
                          ? py::cast<bool>(kwargs["af_points"]) : cur.enabled;
            const int area = kwargs.contains("af_area_mode")
                           ? py::cast<int>(kwargs["af_area_mode"]) : cur.area_mode;
            const int fm = kwargs.contains("af_focus_mode")
                         ? py::cast<int>(kwargs["af_focus_mode"]) : cur.focus_mode;
            const int pt = kwargs.contains("af_selected_point")
                         ? py::cast<int>(kwargs["af_selected_point"]) : cur.selected_point;
            requireResult(rtapi::setViewportAf(en, area, fm, pt));
        }
        // ★ Anahtar aciklaktan AYRI: aciklagi yazmak DoF'u acmaz.
        if (kwargs.contains("depth_of_field"))
            requireResult(rtapi::setCameraDepthOfField(py::cast<bool>(kwargs["depth_of_field"])));
        // ★★ auto_exposure ACIKKEN preset'ler okunmaz; ikisini birlikte
        //   gecmek isteyenler icin auto_exposure ONCE uygulanir.
        if (kwargs.contains("auto_exposure"))
            requireResult(rtapi::setCameraAutoExposure(py::cast<bool>(kwargs["auto_exposure"])));
        if (kwargs.contains("use_physical_exposure"))
            requireResult(rtapi::setCameraUsePhysicalExposure(py::cast<bool>(kwargs["use_physical_exposure"])));
        if (kwargs.contains("iso_preset_index"))
            requireResult(rtapi::setCameraIsoPreset(py::cast<int>(kwargs["iso_preset_index"])));
        if (kwargs.contains("shutter_preset_index"))
            requireResult(rtapi::setCameraShutterPreset(py::cast<int>(kwargs["shutter_preset_index"])));
        if (kwargs.contains("fstop_preset_index"))
            requireResult(rtapi::setCameraFStopPreset(py::cast<int>(kwargs["fstop_preset_index"])));
        if (kwargs.contains("ev_compensation"))
            requireResult(rtapi::setCameraEvCompensation(py::cast<float>(kwargs["ev_compensation"])));
    });

    // ── Viewport navigation / pivot lock ─────────────────────────────────
    // ★★★ `get_pivot` returns nav_distance and focus_distance TOGETHER on
    //   purpose: they were one number until 2026-09-23, and that is precisely
    //   why pulling focus near made panning and dollying crawl. Reading both
    //   is the test that they stayed apart.
    // ★★★★★ `active_is_orphan`: the active camera is not in scene.cameras, i.e.
    //   the view is driven through an object the registry never heard of.
    camera.def("list", [] {
        rtapi::CameraListState s;
        requireResult(rtapi::listCameras(s));
        py::list arr;
        for (const auto& c : s.cameras) {
            py::dict d;
            d["index"]    = c.index;
            d["name"]     = c.name;
            d["position"] = vec3ToPython(c.position);
            d["target"]   = vec3ToPython(c.target);
            d["fov"]      = c.fov;
            d["active"]   = c.active;
            arr.append(d);
        }
        py::dict out;
        out["count"]                    = s.count;
        out["active_index"]             = s.active_index;
        out["has_active_camera"]        = s.has_active_camera;
        out["active_is_orphan"]         = s.active_is_orphan;
        out["active_index_out_of_range"]= s.active_index_out_of_range;
        out["cameras"]                  = arr;
        return out;
    }, "Camera registry: count, active index, and whether the active camera is registered at all.");
    camera.def("get_pivot", [] {
        rtapi::CameraPivotState s;
        requireResult(rtapi::getCameraPivot(s));
        py::dict d;
        d["mode"]           = s.mode;
        d["locked"]         = s.locked;
        d["pivot"]          = vec3ToPython(s.pivot);
        d["nav_distance"]   = s.nav_distance;
        d["focus_distance"] = s.focus_distance;
        d["orthographic"]   = s.orthographic;
        d["ortho_height"]   = s.ortho_height;
        d["selection_name"] = s.selection_name;
        return d;
    }, "Pivot mode, anchor point, navigation radius and the (separate) lens focal plane.");
    camera.def("set_pivot_mode", [](const std::string& mode) {
        requireResult(rtapi::setCameraPivotMode(mode));
    }, py::arg("mode"), "'free' or 'selection' (lock the orbit anchor to the selection).");
    camera.def("orbit", [](float yaw, float pitch) {
        requireResult(rtapi::orbitCamera(yaw, pitch));
    }, py::arg("yaw"), py::arg("pitch") = 0.0f,
       "Orbit around the pivot: world-Y yaw and camera-right pitch, in degrees.");
    camera.def("dolly", [](float factor) {
        requireResult(rtapi::dollyCamera(factor));
    }, py::arg("factor"),
       "Distance multiplier toward the pivot (0.5 = half as far). Does not refocus.");
    camera.def("pan", [](float right, float up) {
        requireResult(rtapi::panCamera(right, up));
    }, py::arg("right"), py::arg("up"),
       "Slide the camera in world units along its own right/up axes.");
    camera.def("frame_selected", [](bool lock_pivot) {
        requireResult(rtapi::frameSelected(lock_pivot));
    }, py::arg("lock_pivot") = true,
       "Frame the selection (numpad '.'); also locks the pivot to it by default.");

    py::module_ world = module.def_submodule("world", "World/environment: background + Nishita sun (Faz 5.1c)");
    rtpy::registerWorldEntityBindings(world);
    py::module_ time = world.def_submodule("time", "World calendar: hour, day of year, latitude, sun drive");
    rtpy::registerWorldTimeBindings(time);
    py::module_ night = world.def_submodule("night", "Moon and stars of the physical sky");
    rtpy::registerWorldNightBindings(night);
    py::module_ light_volume = world.def_submodule("light_volume", "Realtime light shafts, shadowed fog and dust");
    rtpy::registerVolumetricLightBindings(light_volume);
    py::module_ fauna = module.def_submodule("fauna", "Living World fauna: settings, status, suitability");
    rtpy::registerFaunaBindings(fauna);
#ifndef RT_PLAYER
    py::module_ asset = module.def_submodule("asset", "Online and local asset library (SimReady, Megascans)");
    rtpy::registerAssetLibraryBindings(asset);
#endif
    auto inventory = module.def_submodule("inventory");
    rtpy::registerInventoryBindings(inventory);
    py::module_ ecosystem = module.def_submodule("ecosystem", "Living World vegetation suitability and fill density");
    rtpy::registerEcosystemBindings(ecosystem);
    world.def("get", [] {
        rtapi::WorldState s;
        requireResult(rtapi::getWorld(s));
        py::dict d;
        d["mode"]                  = s.mode;
        d["background_color"]      = vec3ToPython(s.background_color);
        d["sun_elevation"]         = s.sun_elevation;
        d["sun_azimuth"]           = s.sun_azimuth;
        d["sun_intensity"]         = s.sun_intensity;
        d["atmosphere_intensity"]  = s.atmosphere_intensity;
        d["sun_size"]              = s.sun_size;
        return d;
    });
    world.def("set", [](const py::kwargs& kwargs) {
        // Apply mode first so a same-call background_color lands in solid mode.
        if (kwargs.contains("mode"))
            requireResult(rtapi::setWorldMode(py::cast<std::string>(kwargs["mode"])));
        if (kwargs.contains("background_color"))
            requireResult(rtapi::setWorldBackgroundColor(vec3FromPython(kwargs["background_color"])));
        if (kwargs.contains("sun_elevation"))
            requireResult(rtapi::setWorldSunElevation(py::cast<float>(kwargs["sun_elevation"])));
        if (kwargs.contains("sun_azimuth"))
            requireResult(rtapi::setWorldSunAzimuth(py::cast<float>(kwargs["sun_azimuth"])));
        if (kwargs.contains("sun_intensity"))
            requireResult(rtapi::setWorldSunIntensity(py::cast<float>(kwargs["sun_intensity"])));
        if (kwargs.contains("atmosphere_intensity"))
            requireResult(rtapi::setWorldAtmosphereIntensity(py::cast<float>(kwargs["atmosphere_intensity"])));
        if (kwargs.contains("sun_size"))
            requireResult(rtapi::setWorldSunSize(py::cast<float>(kwargs["sun_size"])));
    });

    // Physical atmosphere -- the parameters the SkyView/transmittance LUT is
    // BAKED FROM. Separate from world.get/set on purpose: those are the sun and
    // the two intensities, these are the medium. Every one of them dirties the
    // LUT, so this is also the surface a timing probe drives.
    world.def("get_atmosphere", [] {
        rtapi::WorldAtmosphereInfo a;
        requireResult(rtapi::getWorldAtmosphere(a));
        py::dict d;
        d["air_density"]            = a.air_density;
        d["dust_density"]           = a.dust_density;
        d["ozone_density"]          = a.ozone_density;
        d["ozone_absorption_scale"] = a.ozone_absorption_scale;
        d["altitude"]               = a.altitude;
        d["mie_anisotropy"]         = a.mie_anisotropy;
        d["planet_radius"]          = a.planet_radius;
        d["atmosphere_height"]      = a.atmosphere_height;
        d["rayleigh_scattering"]    = vec3ToPython(a.rayleigh_scattering);
        d["mie_scattering"]         = vec3ToPython(a.mie_scattering);
        d["rayleigh_density"]       = a.rayleigh_density;
        d["mie_density"]            = a.mie_density;
        return d;
    });
    world.def("set_atmosphere", [](const py::kwargs& kwargs) {
        rtapi::WorldAtmosphereUpdate u;
        if (kwargs.contains("humidity") || kwargs.contains("temperature"))
            throw std::runtime_error("humidity/temperature moved to world.set_climate "
                                     "(surface_relative_humidity, surface_temperature_k in KELVIN)");
        float air = 0.0f, dust = 0.0f, ozone = 0.0f, ozoneAbs = 0.0f;
        float altitude = 0.0f;
        float mieG = 0.0f, planetR = 0.0f, atmoH = 0.0f, rayH = 0.0f, mieH = 0.0f;
        Vec3 rayS, mieS;
        auto grab = [&](const char* key, float& slot, const float*& ptr) {
            if (!kwargs.contains(key)) return;
            slot = py::cast<float>(kwargs[key]);
            ptr = &slot;
        };
        grab("air_density", air, u.air_density);
        grab("dust_density", dust, u.dust_density);
        grab("ozone_density", ozone, u.ozone_density);
        grab("ozone_absorption_scale", ozoneAbs, u.ozone_absorption_scale);
        grab("altitude", altitude, u.altitude);
        grab("mie_anisotropy", mieG, u.mie_anisotropy);
        grab("planet_radius", planetR, u.planet_radius);
        grab("atmosphere_height", atmoH, u.atmosphere_height);
        grab("rayleigh_density", rayH, u.rayleigh_density);
        grab("mie_density", mieH, u.mie_density);
        if (kwargs.contains("rayleigh_scattering")) {
            rayS = vec3FromPython(kwargs["rayleigh_scattering"]);
            u.rayleigh_scattering = &rayS;
        }
        if (kwargs.contains("mie_scattering")) {
            mieS = vec3FromPython(kwargs["mie_scattering"]);
            u.mie_scattering = &mieS;
        }
        requireResult(rtapi::updateWorldAtmosphere(u));
    });

    // Climate authority (docs/dev/ATMOSPHERE_SYSTEM.md). Temperature in KELVIN.
    world.def("get_climate", [] {
        rtapi::WorldClimateInfo c;
        requireResult(rtapi::getWorldClimate(c));
        py::dict d;
        d["surface_temperature_k"]      = c.surface_temperature_k;
        d["lapse_rate_k_per_m"]         = c.lapse_rate_k_per_m;
        d["surface_relative_humidity"]  = c.surface_relative_humidity;
        d["surface_pressure_pa"]        = c.surface_pressure_pa;
        d["wind_direction"]             = vec3ToPython(c.wind_direction);
        d["wind_speed_mps"]             = c.wind_speed_mps;
        d["instability"]                = c.instability;
        d["applied_mie_humidity_scale"] = c.applied_mie_humidity_scale;
        d["applied_temperature_c"]      = c.applied_temperature_c;
        return d;
    });
    world.def("set_climate", [](const py::kwargs& kwargs) {
        rtapi::WorldClimateUpdate u;
        float tempK = 0.0f, lapse = 0.0f, rh = 0.0f, press = 0.0f, speed = 0.0f, instab = 0.0f;
        Vec3 dir;
        auto grab = [&](const char* key, float& slot, const float*& ptr) {
            if (!kwargs.contains(key)) return;
            slot = py::cast<float>(kwargs[key]);
            ptr = &slot;
        };
        grab("surface_temperature_k", tempK, u.surface_temperature_k);
        grab("lapse_rate_k_per_m", lapse, u.lapse_rate_k_per_m);
        grab("surface_relative_humidity", rh, u.surface_relative_humidity);
        grab("surface_pressure_pa", press, u.surface_pressure_pa);
        grab("wind_speed_mps", speed, u.wind_speed_mps);
        grab("instability", instab, u.instability);
        if (kwargs.contains("wind_direction")) {
            dir = vec3FromPython(kwargs["wind_direction"]);
            u.wind_direction = &dir;
        }
        requireResult(rtapi::updateWorldClimate(u));
    });
    world.def("sample_climate", [](py::object position) {
        rtapi::ClimateSampleInfo s;
        requireResult(rtapi::sampleWorldClimate(vec3FromPython(position), s));
        py::dict d;
        d["altitude_m"]        = s.altitude_m;
        d["temperature_k"]     = s.temperature_k;
        d["relative_humidity"] = s.relative_humidity;
        d["pressure_pa"]       = s.pressure_pa;
        d["air_density_kg_m3"] = s.air_density_kg_m3;
        d["wind_mps"]          = vec3ToPython(s.wind_mps);
        return d;
    }, py::arg("position"));

    // Aerial perspective + height fog (ATMOSPHERE_SYSTEM.md Faz 1b). Parity
    // with world.get_aerial / world.set_aerial / world.atmosphere_stats.
    world.def("get_aerial", [] {
        rtapi::WorldAerialInfo a;
        requireResult(rtapi::getWorldAerial(a));
        py::dict d;
        d["aerial_perspective"] = a.aerial_perspective;
        d["fog_enabled"]        = a.fog_enabled;
        d["fog_density"]        = a.fog_density;
        d["fog_height"]         = a.fog_height;
        d["fog_falloff"]        = a.fog_falloff;
        d["fog_distance"]       = a.fog_distance;
        d["fog_albedo"]         = vec3ToPython(a.fog_albedo);
        d["fog_anisotropy"]     = a.fog_anisotropy;
        return d;
    });
    world.def("set_aerial", [](const py::kwargs& kwargs) {
        static const char* const kRetiredKeys[] = {
            "aerial_density", "aerial_min_distance", "aerial_max_distance",
            "fog_color", "fog_sun_scatter" };
        for (const char* retired : kRetiredKeys) {
            if (kwargs.contains(retired))
                throw std::runtime_error(std::string(retired) +
                    " no longer exists: air haze comes from the atmosphere itself; "
                    "the fog is a lit medium (fog_albedo, fog_anisotropy)");
        }
        rtapi::WorldAerialUpdate u;
        bool aerial = true, fogOn = false;
        float density = 0.0f, height = 0.0f, falloff = 0.0f, distance = 0.0f, aniso = 0.0f;
        Vec3 albedo;
        if (kwargs.contains("aerial_perspective")) {
            aerial = py::cast<bool>(kwargs["aerial_perspective"]);
            u.aerial_perspective = &aerial;
        }
        if (kwargs.contains("fog_enabled")) {
            fogOn = py::cast<bool>(kwargs["fog_enabled"]);
            u.fog_enabled = &fogOn;
        }
        auto grab = [&](const char* key, float& slot, const float*& ptr) {
            if (!kwargs.contains(key)) return;
            slot = py::cast<float>(kwargs[key]);
            ptr = &slot;
        };
        grab("fog_density", density, u.fog_density);
        grab("fog_height", height, u.fog_height);
        grab("fog_falloff", falloff, u.fog_falloff);
        grab("fog_distance", distance, u.fog_distance);
        grab("fog_anisotropy", aniso, u.fog_anisotropy);
        if (kwargs.contains("fog_albedo")) {
            albedo = vec3FromPython(kwargs["fog_albedo"]);
            u.fog_albedo = &albedo;
        }
        requireResult(rtapi::updateWorldAerial(u));
    });
    world.def("ensure_sun_light", [] {
        bool created = false;
        std::string name;
        requireResult(rtapi::ensureWorldSunLight(created, name));
        py::dict d;
        d["created"] = created;
        d["name"]    = name;
        return d;
    });
    // Clouds (Faz 3). JSON-schema pass-through (atmosphere::cloudsToJson);
    // dicts cross the boundary through Python's json module.
    auto pyDumps = [](const py::object& o) {
        return py::cast<std::string>(py::module_::import("json").attr("dumps")(o));
    };
    auto pyLoads = [](const std::string& s) {
        return py::module_::import("json").attr("loads")(s);
    };
    world.def("get_weather", [pyLoads] {
        std::string out;
        requireResult(rtapi::getWeatherJson(out));
        return pyLoads(out);
    }, "Weather derived from the climate (read-only): climate, derived, derive_from_climate.");
    rtpy::registerWeatherEffectsBindings(world);
    world.def("get_clouds", [pyLoads] {
        std::string out;
        requireResult(rtapi::getCloudsJson(out));
        return pyLoads(out);
    });
    world.def("set_clouds", [pyDumps](const py::kwargs& kwargs) {
        requireResult(rtapi::setCloudsJson(pyDumps(kwargs)));
    }, "Partial patch: layers=[{...}, ...] (element-wise; formation_role/group and optical material modifiers supported), cirrus={...}, weather={...}, quality={...}, material={...}.");
    world.def("apply_cloud_preset", [](const std::string& preset) {
        requireResult(rtapi::applyCloudPreset(preset));
    }, py::arg("preset"));
    world.def("cloud_stats", [pyLoads] {
        std::string out;
        requireResult(rtapi::cloudStatsJson(out));
        return pyLoads(out);
    });
    world.def("trigger_lightning", [](py::object position, float intensity) {
        rtapi::LightningStrikeRequest request;
        request.has_position = !position.is_none();
        if (request.has_position) request.position = vec3FromPython(position);
        request.intensity = intensity;
        rtapi::LightningStrikeInfo info;
        requireResult(rtapi::triggerLightning(request, info));
        py::dict d;
        d["lane"] = info.lane;
        d["onset_s"] = info.onset_s;
        d["duration_s"] = info.duration_s;
        d["aimed"] = info.aimed;
        return d;
    }, py::arg("position") = py::none(), py::arg("intensity") = 1.0f,
       "One lightning flash now. position aims a ground strike (x, z used); without it a storm "
       "cell is chosen. intensity multiplies lightning.intensity. Needs lightning, storms and a "
       "cloud layer enabled.");
    world.def("sample_clouds", [pyDumps, pyLoads](const py::kwargs& kwargs) {
        std::string out;
        requireResult(rtapi::sampleCloudsJson(pyDumps(kwargs), out));
        return pyLoads(out);
    }, "mode='density'|'transmittance'|'base_density'|'precipitation'|'precipitation_form'|"
       "'volume_sdf' (storm cell volume signed distance, m; 1e6 = no volume), "
       "points=[[x,y,z],...] or segments=[[[a],[b]],...], steps=256, backend='render'|'viewport'.");
    world.def("sample_weather_local", [pyDumps, pyLoads](const py::kwargs& kwargs) {
        std::string out;
        requireResult(rtapi::sampleWeatherLocalJson(pyDumps(kwargs), out));
        return pyLoads(out);
    }, "points=[[x,y,z],...] -> birth suitability, recent rain, rain now and the local fog "
       "the froxel draws at each point.");
    world.def("local_weather_stats", [pyLoads] {
        std::string out;
        requireResult(rtapi::localWeatherStatsJson(out));
        return pyLoads(out);
    });
    world.def("atmosphere_stats", [] {
        const rtapi::AtmosphereStatsInfo s = rtapi::atmosphereStats();
        py::list rows;
        for (const auto& r : s.backends) {
            py::dict d;
            d["role"]              = r.role;
            d["is_vulkan"]         = r.is_vulkan;
            d["lut_ready"]         = r.lut_ready;
            d["froxel_available"]  = r.froxel_available;
            d["froxel_active"]     = r.froxel_active;
            d["froxel_dispatches"] = r.froxel_dispatches;
            rows.append(d);
        }
        py::dict out;
        out["backends"] = rows;
        return out;
    });

    // Ambient thermal condition every uncoupled substance relaxes toward.
    // Distinct from world.get/set above (render sky) -- see WorldThermalInfo.
    world.def("get_thermal", [] {
        rtapi::WorldThermalInfo t;
        requireResult(rtapi::getWorldThermal(t));
        py::dict d;
        d["ambient_kelvin"]          = t.ambient_kelvin;
        d["inherit_atmosphere"]      = t.inherit_atmosphere;
        d["effective_ambient_kelvin"] = t.effective_ambient_kelvin;
        d["ambient_source"]          = t.ambient_source;
        d["reference_kelvin"]        = t.reference_kelvin;
        d["drying_scale"]            = t.drying_scale;
        d["kelvin_per_unit"]         = t.kelvin_per_unit;
        d["convection_coefficient"]  = t.convection_coefficient;
        d["oxygen_availability"]     = t.oxygen_availability;
        return d;
    });
    world.def("set_thermal", [](const py::kwargs& kwargs) {
        float ambient_val = 0.0f;      const float* p_ambient = nullptr;
        float kelvin_val = 0.0f;       const float* p_kelvin = nullptr;
        float convection_val = 0.0f;   const float* p_convection = nullptr;
        float oxygen_val = 0.0f;       const float* p_oxygen = nullptr;
        if (kwargs.contains("ambient_kelvin")) { ambient_val = py::cast<float>(kwargs["ambient_kelvin"]); p_ambient = &ambient_val; }
        if (kwargs.contains("kelvin_per_unit")) { kelvin_val = py::cast<float>(kwargs["kelvin_per_unit"]); p_kelvin = &kelvin_val; }
        if (kwargs.contains("convection_coefficient")) { convection_val = py::cast<float>(kwargs["convection_coefficient"]); p_convection = &convection_val; }

        if (kwargs.contains("oxygen_availability")) { oxygen_val = py::cast<float>(kwargs["oxygen_availability"]); p_oxygen = &oxygen_val; }
        bool inherit_val = false;      const bool* p_inherit = nullptr;
        float reference_val = 0.0f;    const float* p_reference = nullptr;
        if (kwargs.contains("inherit_atmosphere")) { inherit_val = py::cast<bool>(kwargs["inherit_atmosphere"]); p_inherit = &inherit_val; }
        if (kwargs.contains("reference_kelvin")) { reference_val = py::cast<float>(kwargs["reference_kelvin"]); p_reference = &reference_val; }
        requireResult(rtapi::setWorldThermal(p_ambient, p_kelvin, p_convection, p_oxygen,
                                             p_inherit, p_reference));
    });

    py::module_ post = module.def_submodule("post", "Post-processing: exposure, tonemap, vignette, stylize (Faz 5.1d)");
    registerPostExposurePython(post);
    post.def("get", [] {
        rtapi::PostState s;
        requireResult(rtapi::getPost(s));
        py::dict d;
        d["exposure"]          = s.exposure;
        d["gamma"]             = s.gamma;
        d["saturation"]        = s.saturation;
        d["color_temperature"] = s.color_temperature;
        d["tone_mapping"]      = s.tone_mapping;
        d["vignette_enabled"]  = s.vignette_enabled;
        d["vignette_strength"] = s.vignette_strength;
        d["stylize_enabled"]   = s.stylize_enabled;
        d["stylize_strength"]  = s.stylize_strength;
        return d;
    });
    post.def("set", [](const py::kwargs& kwargs) {
        if (kwargs.contains("exposure"))
            requireResult(rtapi::setPostExposure(py::cast<float>(kwargs["exposure"])));
        if (kwargs.contains("gamma"))
            requireResult(rtapi::setPostGamma(py::cast<float>(kwargs["gamma"])));
        if (kwargs.contains("saturation"))
            requireResult(rtapi::setPostSaturation(py::cast<float>(kwargs["saturation"])));
        if (kwargs.contains("color_temperature"))
            requireResult(rtapi::setPostColorTemperature(py::cast<float>(kwargs["color_temperature"])));
        if (kwargs.contains("tone_mapping"))
            requireResult(rtapi::setPostToneMapping(py::cast<std::string>(kwargs["tone_mapping"])));
        if (kwargs.contains("vignette_enabled"))
            requireResult(rtapi::setPostVignetteEnabled(py::cast<bool>(kwargs["vignette_enabled"])));
        if (kwargs.contains("vignette_strength"))
            requireResult(rtapi::setPostVignetteStrength(py::cast<float>(kwargs["vignette_strength"])));
        if (kwargs.contains("stylize_enabled"))
            requireResult(rtapi::setPostStylizeEnabled(py::cast<bool>(kwargs["stylize_enabled"])));
        if (kwargs.contains("stylize_strength"))
            requireResult(rtapi::setPostStylizeStrength(py::cast<float>(kwargs["stylize_strength"])));
    });

    registerUvPython(module);
    registerRigPython(module);
    registerGroundTracksPython(module);
    registerControlPython(module);
    registerMechPython(module);
    py::module_ project = module.def_submodule("project", "Project file operations");
    project.def("path", &rtapi::currentProjectPath);
    project.def("save", [](const std::string& path) {
        requireResult(rtapi::saveProject(path));
    }, py::arg("path") = std::string());
#ifndef RT_PLAYER
    project.def("save_player", [](const std::string& path, bool overwrite) {
        requireResult(rtapi::savePlayerProject(path, overwrite));
    }, py::arg("path"), py::arg("overwrite") = false);
#endif
    project.def("texture_bake", []() {
        requireResult(rtapi::textureBakeStart());
    });
    project.def("texture_bake_status", []() -> py::dict {
        rtapi::TextureBakeStatus st;
        requireResult(rtapi::textureBakeStatus(st));
        return st.asDictionary<py::dict>();
    });
    project.def("autosave_now", [](const std::string& reason) -> py::dict {
        rtapi::AutosaveStatus st;
        requireResult(rtapi::autosaveNow(reason, st));
        return autosaveStatusToDict(st);
    }, py::arg("reason") = std::string("manual"));
    project.def("autosave_status", []() -> py::dict {
        rtapi::AutosaveStatus st;
        requireResult(rtapi::autosaveStatus(st));
        return autosaveStatusToDict(st);
    });
    project.def("autosave_set", [](std::optional<bool> enabled,
                                   std::optional<int> interval_sec) -> py::dict {
        rtapi::AutosaveStatus st;
        requireResult(rtapi::setAutosaveSettings(enabled, interval_sec, st));
        return autosaveStatusToDict(st);
    }, py::arg("enabled") = py::none(), py::arg("interval_sec") = py::none());
    project.def("new", []() { requireResult(rtapi::newProject()); });
    project.def("open", [](const std::string& path) {
        requireResult(rtapi::openProject(path));
    }, py::arg("path"));

    py::module_ timeline = module.def_submodule("timeline", "Timeline controls");
    rtpy::registerSimulationTransportBindings(timeline, sim);
    rtpy::registerSimRuntimeBindings(sim);
    rtpy::registerSimOutcomeBindings(sim);
    rtpy::registerSimProbeBindings(sim);
    timeline.def("get_frame", &rtapi::currentFrame);
    timeline.def("set_frame", [](int frame) { requireResult(rtapi::setFrame(frame)); }, py::arg("frame"));
    timeline.def("set_range", [](int start_frame, int end_frame) {
        requireResult(rtapi::setTimelineRange(start_frame, end_frame));
    }, py::arg("start_frame"), py::arg("end_frame"));

    py::module_ render = module.def_submodule("render", "Asynchronous final-render jobs");
    bindRayGpuTimingPython(render);
    bindRealtimeDenoiser(render);
    bindRestirGi(render);
    bindUpscale(render);
    render.def("optix_accum_status", []() -> py::dict {
        rtapi::OptixAccumStatus st;
        requireResult(rtapi::optixAccumStatus(st));
        py::dict d;
        d["available"] = st.available;
        d["accumulated_samples"] = st.accumulated_samples;
        d["wipe_count"] = st.wipe_count;
        d["wipe_resolution"] = st.wipe_resolution;
        d["wipe_camera"] = st.wipe_camera;
        d["buffer_w_read"] = st.buffer_w_read;
        d["buffer_w_mean"] = st.buffer_w_mean;
        d["buffer_w_max"] = st.buffer_w_max;
        d["buffer_w_center"] = st.buffer_w_center;
        d["adaptive_sampling"] = st.adaptive_sampling;
        d["min_samples"] = st.min_samples;
        d["variance_threshold"] = st.variance_threshold;
        d["samples_per_pixel"] = st.samples_per_pixel;
        d["prev_zero_pixels"] = st.prev_zero_pixels;
        d["read_w"] = st.read_w;
        d["read_h"] = st.read_h;
        d["image_w"] = st.image_w;
        d["image_h"] = st.image_h;
        d["reset_buffers_calls"] = st.reset_buffers_calls;
        d["set_render_params_calls"] = st.set_render_params_calls;
        d["set_render_params_reason"] = st.set_render_params_reason;
        d["first_cuda_error"] = st.first_cuda_error;
        d["first_cuda_error_site"] = st.first_cuda_error_site;
        d["last_wipe_from"] = py::make_tuple(st.last_wipe_from[0], st.last_wipe_from[1]);
        d["last_wipe_to"] = py::make_tuple(st.last_wipe_to[0], st.last_wipe_to[1]);
        return d;
    });
    render.def("start", [](const std::string& output_path, int spp) {
        requireResult(rtapi::renderFrame(output_path, spp));
    }, py::arg("output_path"), py::arg("spp"));
    render.def("status", [] {
        const rtapi::RenderJobInfo info = rtapi::renderStatus();
        const char* state = "idle";
        switch (info.state) {
            case rtapi::RenderJobState::Rendering: state = "rendering"; break;
            case rtapi::RenderJobState::Completed: state = "completed"; break;
            case rtapi::RenderJobState::Failed:    state = "failed"; break;
            case rtapi::RenderJobState::Cancelled: state = "cancelled"; break;
            case rtapi::RenderJobState::Idle:
            default: break;
        }
        py::dict result;
        result["state"] = state;
        result["output_path"] = info.output_path;
        result["error"] = info.error;
        result["current_samples"] = info.current_samples;
        result["target_samples"] = info.target_samples;
        result["progress"] = info.progress;
        return result;
    });
    render.def("cancel", [] { requireResult(rtapi::cancelRender()); });
    render.def("volume_counters", [](bool enabled, const py::object& region) {
        std::array<float, 4> r{0.0f, 0.0f, 1.0f, 1.0f};
        if (!region.is_none()) {
            auto seq = py::cast<std::vector<float>>(region);
            if (seq.size() != 4) throw std::runtime_error("region must be (x0, y0, x1, y1)");
            for (size_t i = 0; i < 4; ++i) r[i] = seq[i];
        }
        requireResult(rtapi::setVolumeInstrumentation(enabled, r));
    }, py::arg("enabled"), py::arg("region") = py::none(),
       "Enable/disable the Vulkan volume GPU counters and zero them. They are "
       "opt-in: the atomics cost a little, so leave them off while measuring "
       "frame time. region=(x0, y0, x1, y1), normalized to the image, limits "
       "every counter to that pixel rectangle.");
    render.def("volume_light_cache", [] {
        const rtapi::VolumeLightCacheInfo c = rtapi::volumeLightCache();
        py::dict d;
        d["available"] = c.available;
        d["max_cells"] = c.max_cells;
        d["buffer_bytes"] = c.buffer_bytes;
        d["used_bytes"] = c.used_bytes;
        d["channels"] = c.channels;
        d["header_publishes"] = c.header_publishes;
        py::list slots;
        for (const auto& s : c.slots) {
            py::dict r;
            r["slot"] = s.slot;
            r["dims"] = py::make_tuple(s.dims[0], s.dims[1], s.dims[2]);
            r["bytes"] = s.bytes;
            r["keyed"] = s.keyed;
            slots.append(r);
        }
        d["slots"] = slots;
        return d;
    }, "Vulkan RT volume light cache: settings, allocated/used bytes and per-slot "
       "cell grids. buffer_bytes 0 means no TLAS yet (RT only).");
    render.def("set_volume_light_cache", [](int max_cells) {
        requireResult(rtapi::setVolumeLightCache(max_cells));
    }, py::arg("max_cells"),
       "Resolution of the volume light cache (longest-axis cells, 8..256). A change "
       "refills every cell. Not saved with the project.");
    render.def("volume_march_lod", [] {
        const rtapi::VolumeMarchLodInfo l = rtapi::volumeMarchLod();
        py::dict d;
        d["camera_light_stride"] = l.camera_light_stride;
        d["secondary_light_stride"] = l.secondary_light_stride;
        d["secondary_step_scale"] = l.secondary_step_scale;
        d["secondary_max_steps"] = l.secondary_max_steps;
        d["secondary_radiance_cache"] = l.secondary_radiance_cache;
        d["camera_max_steps"] = l.camera_max_steps;
        return d;
    }, "Vulkan RT gas march LOD: in-scatter stride on the camera segment and on "
       "later bounces, the later-bounce step scale / step cap, and the camera step cap.");
    render.def("set_volume_march_lod", [](py::object camera_light_stride,
                                          py::object secondary_light_stride,
                                          py::object secondary_step_scale,
                                          py::object secondary_max_steps,
                                          py::object secondary_radiance_cache,
                                          py::object camera_max_steps) {
        rtapi::VolumeMarchLodInfo l = rtapi::volumeMarchLod();
        if (!camera_light_stride.is_none()) l.camera_light_stride = camera_light_stride.cast<int>();
        if (!secondary_light_stride.is_none()) l.secondary_light_stride = secondary_light_stride.cast<int>();
        if (!secondary_step_scale.is_none()) l.secondary_step_scale = secondary_step_scale.cast<int>();
        if (!secondary_max_steps.is_none()) l.secondary_max_steps = secondary_max_steps.cast<int>();
        if (!secondary_radiance_cache.is_none())
            l.secondary_radiance_cache = secondary_radiance_cache.cast<bool>();
        if (!camera_max_steps.is_none()) l.camera_max_steps = camera_max_steps.cast<int>();
        requireResult(rtapi::setVolumeMarchLod(l));
    }, py::arg("camera_light_stride") = py::none(),
       py::arg("secondary_light_stride") = py::none(),
       py::arg("secondary_step_scale") = py::none(),
       py::arg("secondary_max_steps") = py::none(),
       py::arg("secondary_radiance_cache") = py::none(),
       py::arg("camera_max_steps") = py::none(),
       "Set the gas march LOD; omitted fields keep their value. 1/1/1/0 with the "
       "radiance cache off and camera_max_steps=0 is the full-quality reference march. Resets "
       "accumulation; not saved with the project.");
    render.def("get_settings", [] {
        const rtapi::RenderBudgetInfo b = rtapi::renderBudget();
        py::dict d;
        d["max_bounces"] = b.max_bounces;
        d["diffuse_bounces"] = b.diffuse_bounces;
        d["transmission_bounces"] = b.transmission_bounces;
        d["rr_start_bounce"] = b.rr_start_bounce;
        d["debug_view"] = b.debug_view;
        d["debug_view_name"] = b.debug_view_name;
        d["motion_profile_active"] = b.motion_profile_active;
        d["effective_max_bounces"] = b.effective_max_bounces;
        d["effective_diffuse_bounces"] = b.effective_diffuse_bounces;
        d["effective_transmission_bounces"] = b.effective_transmission_bounces;
        return d;
    }, "Path tracer bounce budget (authored and effective), Russian roulette start "
       "and the active Debug Visualizer view.");
    render.def("rt_pipeline_status", [] {
        const rtapi::RtPipelineStatusInfo s = rtapi::rtPipelineStatus();
        py::dict d;
        d["available"] = s.available;
        d["backend"] = s.backend;
        d["rt_pipeline_state"] = s.state;
        d["variant"] = s.variant;
        d["optimizing"] = s.optimizing;
        d["awaiting_install"] = s.awaiting_install;
        d["compile_seconds"] = s.compile_seconds;
        d["cache_hit"] = s.cache_hit_known ? py::object(py::bool_(s.cache_hit)) : py::object(py::none());
        d["cache_loaded"] = s.cache_loaded;
        d["cache_loaded_bytes"] = s.cache_loaded_bytes;
        d["cache_path"] = s.cache_path;
        d["cache_reject_reason"] = s.cache_reject_reason;
        d["deferred_threads"] = s.deferred_threads;
        d["build_count"] = s.build_count;
        py::list stages;
        for (const auto& st : s.stage_seconds) {
            py::dict e;
            e["stage"] = st.name;
            e["seconds"] = st.seconds >= 0.0 ? py::object(py::float_(st.seconds)) : py::object(py::none());
            stages.append(e);
        }
        d["stage_seconds"] = stages;
        d["error"] = s.error;
        return d;
    }, "Ray tracing pipeline build state: rt_pipeline_state is none|compiling|ready|failed. "
       "The first Rendered use after a shader change compiles for minutes on a worker "
       "while the viewport shows a raster mode; samples stay 0 until 'ready'. "
       "cache_hit is None when the driver gave no creation feedback.");
    render.def("set_settings", [](const py::object& max_bounces, const py::object& diffuse_bounces,
                                  const py::object& transmission_bounces, const py::object& debug_view,
                                  const py::object& rr_start_bounce, const py::object& indirect_source) {
        auto opt = [](const py::object& o) -> std::optional<int> {
            if (o.is_none()) return std::nullopt;
            return py::cast<int>(o);
        };
        if (!indirect_source.is_none()) {
            requireResult(rtapi::setIndirectSource(py::cast<std::string>(indirect_source)));
        }
        requireResult(rtapi::setRenderBudget(opt(max_bounces), opt(diffuse_bounces),
                                             opt(transmission_bounces), opt(debug_view),
                                             opt(rr_start_bounce)));
    }, py::arg("max_bounces") = py::none(), py::arg("diffuse_bounces") = py::none(),
       py::arg("transmission_bounces") = py::none(), py::arg("debug_view") = py::none(),
       py::arg("rr_start_bounce") = py::none(), py::arg("indirect_source") = py::none(),
       "Set the bounce budget (1..64) and/or the Debug Visualizer view (0..17, "
       "6 = Bounce Count, 15 = Acoustic Surface). Omitted arguments are unchanged; sub-budgets are "
       "clamped to max_bounces like the panel does. rr_start_bounce (1..64, Vulkan RT) is "
       "the first bounce Russian roulette may end a path.");
    render.def("motion_stats", [](const std::string& sample) {
        const rtapi::MotionStatsInfo s = rtapi::motionStats(sample);
        py::dict out;
        out["enabled"] = s.enabled;
        out["halton_jitter"] = s.halton_jitter;
        py::list devices;
        for (const auto& d : s.devices) {
            py::dict e;
            e["role"] = d.role;
            e["rt_available"] = d.rt_available;
            e["rt_enabled"] = d.rt_enabled;
            e["rt_history_valid"] = d.rt_history_valid;
            e["halton_jitter"] = d.halton_jitter;
            e["jitter"] = py::make_tuple(d.jitter_x, d.jitter_y);
            e["width"] = d.width;
            e["height"] = d.height;
            e["dispatches"] = d.dispatches;
            e["object_motion_dispatches"] = d.object_motion_dispatches;
            e["skinned_motion_dispatches"] = d.skinned_motion_dispatches;
            e["history_resets"] = d.history_resets;
            e["raster_available"] = d.raster_available;
            e["raster_objects_available"] = d.raster_objects_available;
            e["raster_reason"] = d.raster_reason;
            devices.append(e);
        }
        out["devices"] = devices;
        out["sampled"] = s.sampled;
        if (!sample.empty()) {
            out["sample_source"] = s.sample_source;
            out["sample_role"] = s.sample_role;
            out["sample_reason"] = s.sample_reason;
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
    }, py::arg("sample") = std::string(),
       "Motion AOV state per Vulkan device; sample='rt' or 'raster' also reads the motion "
       "image back once (stalls a frame) and summarises it: rejected/reactive fractions and "
       "mean/max motion in pixels.");
    render.def("set_motion", [](const py::object& enabled, const py::object& halton_jitter) {
        std::optional<bool> en, halton;
        if (!enabled.is_none()) en = py::cast<bool>(enabled);
        if (!halton_jitter.is_none()) halton = py::cast<bool>(halton_jitter);
        requireResult(rtapi::setMotion(en, halton));
    }, py::arg("enabled") = py::none(), py::arg("halton_jitter") = py::none(),
       "Turn the RT motion AOV on/off and switch Halton sub-pixel jitter (resets "
       "accumulation; lowers converged AA quality). Not saved with the project.");
    render.def("get_motion_profile", [] {
        const rtapi::MotionProfileInfo m = rtapi::motionProfile();
        py::dict d;
        d["enabled"] = m.enabled;
        d["max_bounces"] = m.max_bounces;
        d["diffuse_bounces"] = m.diffuse_bounces;
        d["transmission_bounces"] = m.transmission_bounces;
        d["settle_ms"] = m.settle_ms;
        d["active"] = m.active;
        return d;
    }, "Motion bounce profile: budgets traced while the camera moves and for "
       "settle_ms after; active says whether it is in use right now.");
    render.def("set_motion_profile", [](const py::object& enabled, const py::object& max_bounces,
                                        const py::object& diffuse_bounces,
                                        const py::object& transmission_bounces,
                                        const py::object& settle_ms) {
        auto opt = [](const py::object& o) -> std::optional<int> {
            if (o.is_none()) return std::nullopt;
            return py::cast<int>(o);
        };
        std::optional<bool> en;
        if (!enabled.is_none()) en = py::cast<bool>(enabled);
        requireResult(rtapi::setMotionProfile(en, opt(max_bounces), opt(diffuse_bounces),
                                              opt(transmission_bounces), opt(settle_ms)));
    }, py::arg("enabled") = py::none(), py::arg("max_bounces") = py::none(),
       py::arg("diffuse_bounces") = py::none(), py::arg("transmission_bounces") = py::none(),
       py::arg("settle_ms") = py::none(),
       "Set the motion bounce profile; omitted arguments are unchanged. Bounces 1..64, "
       "settle_ms 0..5000. The authored budget is never overwritten.");
    render.def("get_denoiser", [] {
        const rtapi::DenoiserInfo d = rtapi::denoiser();
        py::dict out;
        out["viewport_enabled"] = d.viewport_enabled;
        out["render_enabled"] = d.render_enabled;
        out["timeline_enabled"] = d.timeline_enabled;
        out["mode"] = d.mode;
        out["quality"] = d.quality;
        out["schedule"] = d.schedule;
        out["blend"] = d.blend;
        return out;
    }, "OIDN denoiser settings: viewport/final render/timeline switches, AOV mode "
       "(fast|quality), viewport model tier (fast|balanced|high) and blend.");
    render.def("set_denoiser", [](const py::object& viewport_enabled, const py::object& render_enabled,
                                  const py::object& timeline_enabled, const py::object& mode,
                                  const py::object& quality, const py::object& blend,
                                  const py::object& schedule) {
        auto optBool = [](const py::object& o) -> std::optional<bool> {
            if (o.is_none()) return std::nullopt;
            return py::cast<bool>(o);
        };
        auto optStr = [](const py::object& o) -> std::optional<std::string> {
            if (o.is_none()) return std::nullopt;
            return py::cast<std::string>(o);
        };
        std::optional<float> b;
        if (!blend.is_none()) b = py::cast<float>(blend);
        requireResult(rtapi::setDenoiser(optBool(viewport_enabled), optBool(render_enabled),
                                         optBool(timeline_enabled), optStr(mode), optStr(quality), b,
                                         optStr(schedule)));
    }, py::arg("viewport_enabled") = py::none(), py::arg("render_enabled") = py::none(),
       py::arg("timeline_enabled") = py::none(), py::arg("mode") = py::none(),
       py::arg("quality") = py::none(), py::arg("blend") = py::none(),
       py::arg("schedule") = py::none(),
       "Set denoiser settings; omitted arguments are unchanged. mode: fast|quality, "
       "quality: fast|balanced|high (final renders always use high), blend in [0, 1], "
       "schedule: every_sample|progressive|converged_only (viewport only).");
    render.def("denoiser_stats", [] {
        const rtapi::DenoiserStatsInfo s = rtapi::denoiserStats();
        py::dict d;
        d["calls"] = s.calls;
        d["succeeded"] = s.succeeded;
        d["gpu_path"] = s.gpu_path;
        d["cpu_path"] = s.cpu_path;
        d["surface_path"] = s.surface_path;
        d["repeat_sample_calls"] = s.repeat_sample_calls;
        d["converged_calls"] = s.converged_calls;
        d["skipped_by_schedule"] = s.skipped_by_schedule;
        d["cache_presents"] = s.cache_presents;
        d["total_ms"] = s.total_ms;
        d["mean_ms"] = s.calls ? py::object(py::float_(s.total_ms / double(s.calls))) : py::object(py::none());
        d["max_ms"] = s.max_ms;
        d["last_ms"] = s.last_ms;
        d["last_width"] = s.last_width;
        d["last_height"] = s.last_height;
        d["last_sample_count"] = s.last_sample_count;
        d["last_path"] = s.last_path;
        return d;
    }, "Viewport denoise cost since the last reset: call counts per path, wall ms "
       "(fetch + OIDN + tonemap + copy) and how many calls re-denoised an "
       "unchanged sample (repeat_sample_calls) or a converged image.");
    render.def("reset_denoiser_stats", [] { rtapi::resetDenoiserStats(); },
               "Zero the denoiser cost counters.");
    render.def("volume_stats", [] {
        const rtapi::VolumeInstrumentationInfo s = rtapi::volumeStats();
        py::dict d;
        d["available"] = s.available;
        d["enabled"] = s.enabled;
        d["volume_rays"] = s.volume_rays;
        d["density_samples"] = s.density_samples;
        d["shadow_density_samples"] = s.shadow_density_samples;
        d["empty_segments_skipped"] = s.empty_segments_skipped;
        d["topology_segments_skipped"] = s.topology_segments_skipped;
        d["majorant_segments_skipped"] = s.majorant_segments_skipped;
        d["majorant_queries"] = s.majorant_queries;
        d["majorant_available_queries"] = s.majorant_available_queries;
        d["extinction_terminations"] = s.extinction_terminations;
        d["step_budget_exhausted"] = s.step_budget_exhausted;
        d["completed_intervals"] = s.completed_intervals;
        d["temporal_accepted"] = s.temporal_accepted;
        d["temporal_rejected"] = s.temporal_rejected;
        d["solid_probe_runs"] = s.solid_probe_runs;
        d["solid_probe_hits"] = s.solid_probe_hits;
        d["gas_handoffs"] = s.gas_handoffs;
        d["layered_handoffs"] = s.layered_handoffs;
        d["arbiter_rejects"] = s.arbiter_rejects;
        d["teleports"] = s.teleports;
        d["arbiter_candidates"] = s.arbiter_candidates;
        d["arbiter_gate_open"] = s.arbiter_gate_open;
        d["arbiter_no_box"] = s.arbiter_no_box;
        d["arbiter_empty_range"] = s.arbiter_empty_range;
        d["arbiter_no_crossing"] = s.arbiter_no_crossing;
        d["region"] = py::make_tuple(s.region_min_x, s.region_min_y,
                                     s.region_max_x, s.region_max_y);
        d["paths_traced"] = s.paths_traced;
        d["paths_bounce_capped"] = s.paths_bounce_capped;
        d["paths_pass_capped"] = s.paths_pass_capped;
        d["charged_specular"] = s.charged_specular;
        d["charged_diffuse"] = s.charged_diffuse;
        d["charged_transmission"] = s.charged_transmission;
        d["charged_other"] = s.charged_other;
        d["free_passes"] = s.free_passes;
        d["medium_passes"] = s.medium_passes;
        d["arbiter_started_inside"] = s.arbiter_started_inside;
        d["arbiter_inside_found"] = s.arbiter_inside_found;
        d["walk_paths"] = s.walk_paths;
        d["walk_events"] = s.walk_events;
        d["walk_probe_traces"] = s.walk_probe_traces;
        d["walk_shadow_traces"] = s.walk_shadow_traces;
        d["walk_shadow_skipped"] = s.walk_shadow_skipped;
        d["walk_event_capped"] = s.walk_event_capped;
        d["sdf_main_samples"] = s.sdf_main_samples;
        d["sdf_main_queries"] = s.sdf_main_queries;
        d["sdf_main_skipped"] = s.sdf_main_skipped;
        d["sdf_arbiter_samples"] = s.sdf_arbiter_samples;
        d["sdf_arbiter_queries"] = s.sdf_arbiter_queries;
        d["sdf_arbiter_skipped"] = s.sdf_arbiter_skipped;
        d["light_cache_hits"] = s.light_cache_hits;
        d["light_cache_misses"] = s.light_cache_misses;
        d["light_cache_fills"] = s.light_cache_fills;
        d["light_cache_fill_samples"] = s.light_cache_fill_samples;
        d["camera_volume_rays"] = s.camera_volume_rays;
        d["camera_density_samples"] = s.camera_density_samples;
        d["camera_shadow_density_samples"] = s.camera_shadow_density_samples;
        d["secondary_volume_rays"] = s.secondary_volume_rays;
        d["secondary_density_samples"] = s.secondary_density_samples;
        d["secondary_shadow_density_samples"] = s.secondary_shadow_density_samples;
        d["radiance_cache_marches"] = s.radiance_cache_marches;
        d["radiance_cache_fallbacks"] = s.radiance_cache_fallbacks;
        py::list devices;
        for (const auto& row : s.devices) {
            py::dict r;
            r["role"] = row.role;
            r["enabled"] = row.enabled;
            r["region"] = py::make_tuple(row.region[0], row.region[1], row.region[2], row.region[3]);
            r["paths_traced"] = row.paths_traced;
            r["volume_rays"] = row.volume_rays;
            devices.append(r);
        }
        d["devices"] = devices;
        return d;
    }, "Synchronized snapshot of the Vulkan volume counters. Check 'available' "
       "(Vulkan backend present) and 'enabled' before reading any number — an "
       "all-zero result means one of those is false far more often than it "
       "means the volume was free.");
    render.def("volume_tables", [] {
        const rtapi::VolumeTablesInfo t = rtapi::volumeTables();
        py::dict d;
        py::list backends;
        for (const auto& b : t.backends) {
            py::dict e;
            e["role"] = b.role;
            e["is_vulkan"] = b.is_vulkan;
            e["instance_count"] = b.instance_count;
            e["buffer_allocated"] = b.buffer_allocated;
            e["sim_device_is_this_backends"] = b.sim_device_is_this_backends;
            e["dense_gas_mirror_buffers"] = b.dense_gas_mirror_buffers;
            backends.append(e);
        }
        d["available"] = t.available;
        d["backends"] = backends;
        return d;
    }, "What the volume SSBO actually CONTAINS, per backend. The raster viewport "
       "can be a second VulkanBackendAdapter with its own VkDevice and its own "
       "volume table; a 'viewport' row with instance_count 0 while 'render' is "
       "non-zero means the realtime viewport was never given the volumes and "
       "will draw none. volume_stats() cannot see this — a pass that never ran "
       "counts zero, exactly like a scene with no volumes.");
    render.def("instance_stats", [] {
        const rtapi::InstancePreparationInfo t = rtapi::instancePreparationStats();
        py::dict d;
        py::list backends;
        for (const auto& b : t.backends) {
            py::dict e;
            e["role"] = b.role;
            e["is_vulkan"] = b.is_vulkan;
            e["gpu_path_available"] = b.gpu_path_available;
            e["gpu_path_used_last_frame"] = b.gpu_path_used_last_frame;
            e["last_path"] = b.last_path;
            e["instance_count"] = b.instance_count;
            e["dirty_group_count"] = b.dirty_group_count;
            e["upload_bytes"] = b.upload_bytes;
            e["cpu_prepare_ms"] = b.cpu_prepare_ms;
            e["gpu_dispatches"] = b.gpu_dispatches;
            e["cpu_fallbacks"] = b.cpu_fallbacks;
            e["sphere_records"] = b.sphere_records;
            e["sphere_pool_capacity"] = b.sphere_pool_capacity;
            backends.append(e);
        }
        d["available"] = t.available;
        d["backends"] = backends;
        return d;
    }, "TLAS instance preparation per Vulkan backend role: instance_count, last "
       "build/update path, CPU prepare ms, and the procedural sphere cloud's "
       "record count (its primitives, which are not TLAS instances).");
    render.def("probe_surface_composition", [](float x, float y, float z) {
        const float point[3] = {x, y, z};
        py::list out;
        for (const auto& r : rtapi::probeSurfaceComposition(point)) {
            py::dict d;
            d["role"] = r.role; d["found"] = r.found; d["has_buffer"] = r.has_buffer;
            d["slot"] = r.slot; d["vdb_id"] = r.vdb_id;
            d["cell"] = py::make_tuple(r.cell[0], r.cell[1], r.cell[2]);
            d["device"] = py::make_tuple(r.device[0], r.device[1], r.device[2]);
            d["host_found"] = r.host_found;
            d["host"] = py::make_tuple(r.host[0], r.host[1], r.host[2]);
            d["address_offset"] = r.address_offset; d["uvw_bytes"] = r.uvw_bytes;
            out.append(d);
        }
        return out;
    }, py::arg("x"), py::arg("y"), py::arg("z"),
       "Composition cell a surface shader reads at a world point, per device and on the host.");
    render.def("volume_slots", [] {
        const rtapi::VolumeSlotsInfo t = rtapi::volumeSlots();
        auto vec3 = [](const Vec3& v) { return py::make_tuple(v.x, v.y, v.z); };
        py::list backends;
        for (const auto& b : t.backends) {
            py::list slots;
            for (const auto& s : b.slots) {
                py::dict e;
                e["slot"] = s.slot;
                e["stable_key"] = s.stable_key;
                e["name"] = s.name;
                e["vdb_id"] = s.vdb_id;
                e["published"] = s.published;
                e["packet_order"] = s.packet_order;
                e["has_contents"] = s.has_contents;
                e["is_active"] = s.is_active;
                e["source"] = s.source;
                e["volume_type"] = s.volume_type;
                e["has_density"] = s.has_density;
                e["has_temperature"] = s.has_temperature;
                e["density_device_local"] = s.density_device_local;
                e["temperature_device_local"] = s.temperature_device_local;
                e["iso_material_slot"] = s.iso_material_slot;
                e["has_uvw"] = s.has_uvw;
                e["has_composition"] = s.has_composition;
                e["uvw_dim"] = py::make_tuple(s.uvw_dim[0], s.uvw_dim[1], s.uvw_dim[2]);
                e["emission_mode"] = s.emission_mode;
                e["color_ramp_enabled"] = s.color_ramp_enabled;
                e["blackbody_intensity"] = s.blackbody_intensity;
                e["temperature_scale"] = s.temperature_scale;
                e["temperature_min"] = s.temperature_min;
                e["temperature_max"] = s.temperature_max;
                e["aabb_min"] = vec3(s.aabb_min);
                e["aabb_max"] = vec3(s.aabb_max);
                slots.append(e);
            }
            py::dict e;
            e["role"] = b.role;
            e["is_vulkan"] = b.is_vulkan;
            e["upload_serial"] = b.upload_serial;
            e["preview_material_count"] = b.preview_material_count;
            e["instance_count"] = b.instance_count;
            e["slots"] = slots;
            backends.append(e);
        }
        py::list domains;
        for (const auto& d : t.domains) {
            py::dict e;
            e["system"] = d.system;
            e["domain_index"] = d.domain_index;
            e["domain"] = d.domain;
            e["type"] = d.type;
            e["render_mode"] = d.render_mode;
            e["vdb_id"] = d.vdb_id;
            e["has_volume"] = d.has_volume;
            e["volume_name"] = d.volume_name;
            e["fog_vdb_id"] = d.fog_vdb_id;
            e["has_fog_volume"] = d.has_fog_volume;
            e["fog_volume_name"] = d.fog_volume_name;
            domains.append(e);
        }
        py::dict d;
        d["available"] = t.available;
        d["backends"] = backends;
        d["domains"] = domains;
        return d;
    }, "One row per TLAS volume slot per backend (identity, published, is_active, "
       "source, channels) plus which volume each grid domain owns. Read twice "
       "around an operation: a stable_key change for the same name is identity "
       "churn; an unchanged upload_serial means nothing was republished.");

    // ── Viewport measurement ────────────────────────────────────────────────
    // ★ Reading a render's DATA instead of saving it and looking. See
    // docs/dev/AGENT_VIEWPORT_MEASUREMENT_PLAN.md for what this cost to learn.
    render.def("probe", [](int x, int y, int width, int height, float threshold) {
        rtapi::ViewportProbeRegion region;
        region.x = x; region.y = y; region.width = width; region.height = height;
        const rtapi::ViewportProbeInfo p = rtapi::probeViewportFrame(region, threshold);
        py::dict d;
        d["available"] = p.available;
        d["width"] = p.width;
        d["height"] = p.height;
        d["pixels"] = p.pixels;
        d["mean_luminance"] = p.mean_luminance;
        d["min_luminance"] = p.min_luminance;
        d["max_luminance"] = p.max_luminance;
        d["black_fraction"] = p.black_fraction;
        d["nan_fraction"] = p.nan_fraction;
        py::list hist;
        for (uint32_t bucket : p.histogram) hist.append(bucket);
        d["histogram"] = hist;
        return d;
    }, py::arg("x") = 0, py::arg("y") = 0, py::arg("width") = 0,
       py::arg("height") = 0, py::arg("threshold") = 0.001f,
       "Numeric statistics of the captured viewport frame. Requires "
       "rt.viewport.capture(True); 'available' is false until a frame has been "
       "captured, and that is NOT the same as a black frame.");

    // ── rt.perf: where the time went ────────────────────────────────────────
    //
    // ★★★ The predecessor of this surface wrote its numbers to the Scene Log
    // and then had its macro compiled out. Both halves defeat the way this
    // project is actually tested: a script cannot read the Scene Log, and a
    // disabled macro measures nothing. Sections are values.
    py::module_ perf = module.def_submodule("perf",
        "Build/render phase timings as values: name, last/total/max ms, call "
        "count and the working-set delta across the scope.");
    perf.def("list", [] {
        py::list out;
        for (const rtapi::PerfSection& s : rtapi::perfSections()) {
            py::dict d;
            d["name"] = s.name;
            d["last_ms"] = s.last_ms;
            d["total_ms"] = s.total_ms;
            d["max_ms"] = s.max_ms;
            d["count"] = s.count;
            d["last_rss_delta_mb"] = s.last_rss_delta_mb;
            d["rss_after_mb"] = s.rss_after_mb;
            d["rss_measured"] = s.rss_measured;
            d["seq"] = s.seq;
            out.append(std::move(d));
        }
        return out;
    }, "Every recorded section, newest write first.");
    perf.def("get", [](const std::string& name) -> py::object {
        rtapi::PerfSection s;
        // ★ None, not a zeroed record. A zero reads as "measured, and it cost
        // nothing", which is how a missing measurement becomes a false one.
        if (!rtapi::perfSection(name, s)) return py::none();
        py::dict d;
        d["name"] = s.name;
        d["last_ms"] = s.last_ms;
        d["total_ms"] = s.total_ms;
        d["max_ms"] = s.max_ms;
        d["count"] = s.count;
        d["last_rss_delta_mb"] = s.last_rss_delta_mb;
        d["rss_after_mb"] = s.rss_after_mb;
        d["rss_measured"] = s.rss_measured;
        d["seq"] = s.seq;
        return d;
    }, py::arg("name"),
       "One section by name, or None when it has never been recorded.");
    perf.def("reset", [] {
        requireResult(rtapi::perfReset());
    }, "Clear the counters. Write ordering (seq) stays monotonic across it.");
    perf.def("set_logging", [](bool enabled) {
        requireResult(rtapi::perfSetLogging(enabled));
    }, py::arg("enabled"),
       "Also mirror completed sections into the Scene Log. Off by default.");
    perf.def("logging", [] { return rtapi::perfLogging(); },
       "Whether Scene Log mirroring is on.");
    perf.def("gpu_kernel_timings", [](bool reset, bool wetPaintFallback) {
        const rtapi::GpuKernelTimingReport r = rtapi::gpuKernelTimings(reset, wetPaintFallback);
        py::list kernels;
        for (const auto& k : r.kernels) {
            py::dict kd;
            kd["kernel"] = k.kernel;
            kd["ms"] = k.ms;
            kd["calls"] = k.calls;
            if (!k.samples_ms.empty()) {
                kd["samples_ms"] = k.samples_ms;
            }
            kernels.append(kd);
        }
        py::dict out;
        // ★ `supported` false means the compute queue has no timestamps. That is
        //   ABSENCE, not a measured zero — an empty kernel list under
        //   supported=false says nothing about what the GPU did.
        out["supported"] = r.supported;
        out["enabled"] = r.enabled;
        out["total_ms"] = r.total_ms;
        out["kernels"] = kernels;
        return out;
    }, py::arg("reset") = false, py::arg("wet_paint_fallback") = false,
       "Device time per kernel. wet_paint_fallback selects the independent paint context.");
    perf.def("set_gpu_kernel_timing", [](bool enabled, bool wetPaintFallback) {
        requireResult(rtapi::setGpuKernelTiming(enabled, wetPaintFallback));
    }, py::arg("enabled"), py::arg("wet_paint_fallback") = false,
       "Make the simulation compute backend write timestamps around each "
       "dispatch. Off by default.");
    perf.def("get_gpu_memory", [] {
        const rtapi::GpuMemoryReport r = rtapi::gpuMemoryReport();
        py::list devices;
        for (const auto& d : r.devices) {
            py::dict cats;
            for (const auto& c : d.categories) {
                py::dict cd;
                cd["device_local_bytes"] = c.device_local_bytes;
                cd["host_bytes"] = c.host_bytes;
                cd["allocations"] = c.allocations;
                cats[py::str(c.name)] = cd;
            }
            py::dict comp;
            comp["supported"] = d.compaction_supported;
            comp["compacted"] = d.compacted;
            comp["skipped_skinned"] = d.compaction_skipped_skinned;
            comp["failures"] = d.compaction_failures;
            comp["bytes_before"] = d.compaction_bytes_before;
            comp["bytes_after"] = d.compaction_bytes_after;
            py::dict dd;
            dd["role"] = d.role;
            dd["backend"] = d.backend;
            dd["tracked"] = d.tracked;
            dd["device_local_bytes"] = d.device_local_bytes;
            dd["host_bytes"] = d.host_bytes;
            dd["allocations"] = d.allocations;
            dd["categories"] = cats;
            dd["compaction"] = comp;
            devices.append(dd);
        }
        py::dict out;
        out["vram_measured"] = r.vram_measured;
        out["vram_usage_bytes"] = r.vram_usage_bytes;
        out["vram_budget_bytes"] = r.vram_budget_bytes;
        out["tracked_device_local_bytes"] = r.tracked_device_local_bytes;
        out["untracked_bytes"] = r.untracked_bytes;
        out["simulation"] = py::module_::import("json").attr("loads")(r.simulation_memory_json);
        out["blas_compaction_enabled"] = r.blas_compaction_enabled;
        out["devices"] = devices;
        return out;
    }, "VRAM by device (render/viewport) and purpose, plus the driver's "
       "process-wide usage and the untracked remainder.");
    perf.def("set_blas_compaction", [](bool enabled) {
        requireResult(rtapi::setBlasCompaction(enabled));
    }, py::arg("enabled"),
       "Process-wide BLAS compaction switch; affects BLAS built afterwards.");

    // ── rt.editor: the application's own editor view state ──────────────────
    //
    // ★★★ Distinct from `rt.ui` on purpose. `rt.ui` means "draw your own panel"
    // and can only work in-process, because a widget call is meaningless outside
    // a frame's draw context. `rt.editor` means "which editor is showing", which
    // is a value and crosses IPC like any other. Keeping them apart is what
    // makes the drawing exemption honest instead of a blanket blind spot — see
    // the EditorState note in RtApi.h.
    py::module_ editor = module.def_submodule("editor",
        "Editor view state: which bottom editor is open and which node graph "
        "domain it shows. Values only -- widgets are rt.ui and stay in-process.");
    editor.def("get_state", [] {
        const rtapi::EditorState s = rtapi::editorState();
        py::dict d;
        d["bottom_editor"] = s.bottom_editor;
        d["node_editor_domain"] = s.node_editor_domain;
        d["node_editor_open"] = s.node_editor_open;
        d["open_editors"] = s.open_editors;
        d["sim_graph_scope"] = s.sim_graph_scope;
        d["sim_graph_owner"] = s.sim_graph_owner;
        d["properties_tab"] = s.properties_tab;
        return d;
    }, "Which bottom editor is on screen right now.");
    editor.def("set_bottom_editor", [](const std::string& name) {
        requireResult(rtapi::setBottomEditor(name));
    }, py::arg("name"),
       "none|dope_sheet|graph_editor|console|assets|simulation|geometry|"
       "material|terrain|anim_graph");
    editor.def("set_properties_tab", [](const std::string& name) {
        requireResult(rtapi::setPropertiesTab(name));
    }, py::arg("name"),
       "character_studio");
    editor.def("set_node_domain", [](const std::string& name) {
        requireResult(rtapi::setNodeEditorDomain(name));
    }, py::arg("name"),
       "simulation|geometry|material|terrain|animation");
    editor.def("set_sim_graph_scope", [](const std::string& scope,
                                         const std::string& owner) {
        requireResult(rtapi::setSimGraphScope(scope, owner));
    }, py::arg("scope"), py::arg("owner") = std::string(),
       "Which scoped simulation graph the Nodes canvas shows: object|domain|"
       "world plus the owner name. Selecting a scope with no graph is allowed "
       "and draws the empty state -- that is how creation is reached.");

    // ── Simulation node graph (Faz N0/N1/N2) ────────────────────────────────
    // ★ Evaluating produces COMMANDS, not effects. A script can read what a
    // graph MEANS without running a simulation, which is what makes the layer
    // testable at all. See NODE_SIMULATION_ARCHITECTURE_PLAN.md, BOLUM D.
    py::module_ sim_graph = module.def_submodule("sim_graph",
        "Simulation node graph: build it, read its intent, apply it as an "
        "override layer. Nothing here owns simulation state.");
    // *** scope and owner are POSITIONAL AND REQUIRED on every call below.
    // Giving `scope` a default would restore the "active domain" assumption the
    // scoped model exists to remove: the call would succeed against whichever
    // entity happened to be current and never report that it guessed.
    sim_graph.def("list", [] {
        py::list arr;
        for (const auto& g : rtapi::simGraphList()) {
            py::dict d;
            d["scope"] = g.scope; d["owner"] = g.owner;
            d["nodes"] = g.node_count; d["owner_node"] = g.owner_node;
            // True = the entity this graph names no longer exists. The graph
            // still draws and still accepts edits, and drives nothing.
            d["owner_missing"] = g.owner_missing;
            arr.append(d);
        }
        return arr;
    }, "Every simulation graph in the scene, with its scope and owner.");
    sim_graph.def("create", [](const std::string& scope, const std::string& owner) {
        requireResult(rtapi::simGraphCreate(scope, owner));
    }, py::arg("scope"), py::arg("owner") = std::string(),
       "Create the graph for a scene entity, seeded with its owner node. "
       "Idempotent. Fails if the named entity does not exist, so a typo cannot "
       "produce a live graph that drives nothing.");
    sim_graph.def("delete", [](const std::string& scope, const std::string& owner) {
        requireResult(rtapi::simGraphDelete(scope, owner));
    }, py::arg("scope"), py::arg("owner") = std::string());
    sim_graph.def("clear", [](const std::string& scope, const std::string& owner) {
        requireResult(rtapi::simGraphClear(scope, owner));
    }, py::arg("scope"), py::arg("owner") = std::string(),
       "Empty the canvas. The owner node is re-seeded: a scoped graph is never "
       "ownerless.");
    sim_graph.def("add_node", [](const std::string& scope, const std::string& owner,
                                 const std::string& type_id) {
        uint32_t id = 0;
        requireResult(rtapi::simGraphAddNode(scope, owner, type_id, id));
        return id;
    }, py::arg("scope"), py::arg("owner"), py::arg("type"));
    sim_graph.def("set_node", [](const std::string& scope, const std::string& owner,
                                 uint32_t node, const std::string& key,
                                 const std::string& value) {
        requireResult(rtapi::simGraphSetNodeText(scope, owner, node, key, value));
    }, py::arg("scope"), py::arg("owner"), py::arg("node"), py::arg("key"), py::arg("value"));
    sim_graph.def("set_node_value", [](const std::string& scope, const std::string& owner,
                                       uint32_t node, const std::string& key, float value) {
        requireResult(rtapi::simGraphSetNodeValue(scope, owner, node, key, value));
    }, py::arg("scope"), py::arg("owner"), py::arg("node"), py::arg("key"), py::arg("value"));
    sim_graph.def("apply", [](const std::string& scope, const std::string& owner,
                              bool allow_restart) {
        const rtapi::SimApplyResult r = rtapi::simGraphApply(scope, owner, allow_restart);
        py::dict d;
        d["ok"] = r.ok; d["applied"] = r.applied;
        d["overrides_held"] = r.overrides_held;
        d["refused"] = r.refused; d["failed"] = r.failed;
        return d;
    }, py::arg("scope"), py::arg("owner"), py::arg("allow_restart") = false,
       "Apply the graph as an OVERRIDE layer. Authored values are captured "
       "before the first write and restored by clear_overrides(). Parameters "
       "needing a restart are refused and reported unless allow_restart=True.");
    sim_graph.def("clear_overrides", [] {
        requireResult(rtapi::simGraphClearOverrides());
    }, "Restore every authored value ANY graph overrode. Deliberately not "
       "scoped: two graphs that wrote the same key share one authored value, so "
       "a per-graph restore could not put it back.");
    sim_graph.def("override_count", [] { return rtapi::simGraphOverrideCount(); });
    sim_graph.def("connect", [](const std::string& scope, const std::string& owner,
                                uint32_t from_node, uint32_t to_node,
                                int from_pin, int to_pin) {
        requireResult(rtapi::simGraphConnect(scope, owner, from_node, from_pin,
                                             to_node, to_pin));
    }, py::arg("scope"), py::arg("owner"), py::arg("from_node"), py::arg("to_node"),
       py::arg("from_pin") = 0, py::arg("to_pin") = 0);
    sim_graph.def("evaluate", [](const std::string& scope, const std::string& owner) {
        const rtapi::SimGraphEvaluation e = rtapi::simGraphEvaluate(scope, owner);
        py::list commands;
        for (const auto& c : e.commands) {
            py::dict d;
            d["kind"] = c.kind; d["target"] = c.target; d["key"] = c.key;
            d["value"] = c.value; d["text"] = c.text; d["source_node"] = c.source_node;
            commands.append(d);
        }
        py::list restarts;
        for (const auto& r : e.restart_requests) {
            py::dict d; d["node"] = r.node_id; d["reason"] = r.reason;
            restarts.append(d);
        }
        py::dict out;
        out["evaluated"] = e.evaluated;
        // * Says WHY nothing was evaluated. Without it, a graph that was not
        // found is indistinguishable from one that declares nothing.
        out["error"] = e.error;
        out["commands"] = commands;
        out["restart_requests"] = restarts;
        return out;
    }, py::arg("scope"), py::arg("owner"),
       "Evaluate the graph and return its intent. Nothing is applied, and a "
       "restart request is REPORTED, never acted on.");
    sim_graph.def("nodes", [](const std::string& scope, const std::string& owner) {
        std::vector<rtapi::SimNodeInfo> nodes;
        // ★ Raises when the graph does not exist. An empty list would say
        // "this graph has no nodes" about a graph that was never found.
        requireResult(rtapi::simGraphNodes(scope, owner, nodes));
        py::list arr;
        for (const auto& n : nodes) {
            py::dict d;
            d["id"] = n.id; d["owner_node"] = n.is_owner_node;
            d["type"] = n.type_id; d["name"] = n.display_name;
            d["enabled"] = n.enabled; d["inputs"] = n.input_count;
            d["outputs"] = n.output_count; d["domain"] = n.domain;
            d["channel"] = n.channel; d["source"] = n.source;
            if (n.has_stats) {
                d["stats_available"] = n.stats_available;
                d["particle_count"] = n.particle_count;
                d["array_size"] = n.array_size;
                d["array_in_sync"] = n.array_in_sync;
                d["host_fresh"] = n.host_fresh;
                d["min_value"] = n.min_value;
                d["max_value"] = n.max_value;
                d["mean_value"] = n.mean_value;
            }
            if (n.has_cache_status) {
                d["cache_valid"] = n.cache_valid;
                d["cache_baking"] = n.cache_baking;
                d["cache_stale"] = n.cache_stale;
                d["cache_ram_frames"] = n.cache_ram_frames;
            }
            if (!n.fields.empty()) {
                py::list fields;
                for (const auto& f : n.fields) {
                    py::dict fd;
                    fd["key"] = f.key;
                    // ★ False means this graph has no opinion about the
                    // parameter -- NOT that its value is zero.
                    fd["in_use"] = f.in_use;
                    fd["value"] = f.value;
                    fd["requires_restart"] = f.requires_restart;
                    fields.append(fd);
                }
                d["fields"] = fields;
            }
            arr.append(d);
        }
        return arr;
    }, py::arg("scope"), py::arg("owner"),
       "Nodes with their parameters. On a Field Inspect node, 'stats_available' "
       "false means the value could NOT be measured -- not that it measured zero. "
       "'array_in_sync' false means the attribute array is longer than the live "
       "particle count; the statistics still cover the live particles only.");
    sim_graph.def("couplings", [] {
        const rtapi::SimCouplingReport r = rtapi::simGraphCouplings();
        auto pack = [](const std::vector<rtapi::SimCouplingEntry>& v) {
            py::list arr;
            for (const auto& e : v) {
                py::dict d;
                d["coupling"] = e.coupling;
                d["producer"] = e.producer;
                d["consumer"] = e.consumer;
                d["source_domain"] = e.source_domain;
                d["target_domain"] = e.target_domain;
                d["active"] = e.active;
                d["source_node"] = e.source_node;
                d["scope"] = e.scope;
                d["owner"] = e.owner;
                arr.append(d);
            }
            return arr;
        };
        py::dict out;
        out["declared"] = pack(r.declared);
        out["actual"] = pack(r.actual);
        out["traced"] = r.traced;
        out["order_matches"] = r.order_matches;
        out["declared_not_running"] = r.declared_not_running;
        out["running_not_declared"] = r.running_not_declared;
        return out;
    }, "Couplings the graph DECLARES and the ones the solver actually RAN last "
       "step, in execution order. The graph does not schedule couplings -- "
       "comparing the two is the point. 'traced' false means the solver was "
       "never asked; an empty 'actual' with traced true is a measurement.");
    sim_graph.def("domain_intersections", [](const std::string& domain) {
        std::vector<rtapi::SimIntersectionEntry> entries;
        requireResult(rtapi::simDomainIntersections(domain, entries));
        py::list arr;
        for (const auto& e : entries) {
            py::dict d;
            d["name"] = e.name;
            d["kind"] = e.kind;
            d["intersects"] = e.intersects;
            d["measurable"] = e.measurable;
            arr.append(d);
        }
        return arr;
    }, py::arg("domain"),
       "Force fields and colliders whose world-space bounds geometrically "
       "overlap this domain's box -- a MEASUREMENT, never a declared link: "
       "neither ForceFieldInfo nor SimulationColliderInfo carries a `domain` "
       "field, because force is spatial, not declared to a region (section "
       "9.1). Bounding-volume overlap, not exact clipping: an 'obb' collider's "
       "box ignores rotation (can only over-report, never hide a real "
       "intersection), and 'measurable' false means a mesh_sdf/convex/mesh_bvh "
       "collider carried no box to test at all -- reported, not guessed as "
       "non-intersecting.");
    // N6 — the bake, and the state a script needs to reason about it.
    py::module_ sim_cache = module.def_submodule(
        "sim_cache", "Simulation bake and timeline cache state");
    sim_cache.def("status", [] {
        rtapi::SimCacheStatus s;
        requireResult(rtapi::simCacheStatus(s));
        py::dict d;
        d["valid"] = s.valid;
        d["baking"] = s.baking;
        d["cache_dir"] = s.cache_dir;
        d["ram_frames"] = s.ram_frames;
        d["has_range"] = s.has_range;
        d["first_frame"] = s.first_frame;
        d["last_frame"] = s.last_frame;
        d["config_signature"] = s.config_signature;
        d["predates_edit_frame"] = s.predates_edit_frame;
        d["predates_edit_reason"] = s.predates_edit_reason;
        d["ram_bytes"] = s.ram_bytes;
        d["budget_bytes"] = s.budget_bytes;
        d["budget_reached"] = s.budget_reached;
        return d;
    }, "Bake state. 'valid' (disk bake bound), 'baking' (running) and "
       "'ram_frames' (timeline scrub cache) are SEPARATE: all three can read "
       "'nothing usable' and they mean different things. 'config_signature' is "
       "the authored config the cache was built from -- when it changes, a bake "
       "that still exists no longer describes this scene.");
    sim_cache.def("bake", [](const std::string& cache_dir, int end_frame,
                             int start_frame, float fps) {
        requireResult(rtapi::simBake(cache_dir, start_frame, end_frame, fps));
    }, py::arg("cache_dir"), py::arg("end_frame"), py::arg("start_frame") = 0,
       py::arg("fps") = 24.0f,
       "Deterministically bake [start_frame, end_frame] to a disk point cache. "
       "BLOCKING: it walks the whole simulation on the calling thread.");
    sim_cache.def("clear", [](bool ram_only) {
        requireResult(rtapi::simClearCache(ram_only));
    }, py::arg("ram_only") = false,
       "Drop the timeline cache and unbind the disk bake (free-run preview). "
       "ram_only=True keeps the disk bake bound so playback reads from disk.");

    // ── rt.attr: unified attribute discovery + measurement (section 9.5-9.6) ──
    // ★ Merges sim_graph.attributes (domain) and sim_graph.surface_attributes
    // (object) into one surface that also covers world, and adds stats():
    // until now, measuring a named attribute's value required placing a
    // Field/Surface Inspect node in a graph and evaluating it.
    py::module_ attr = module.def_submodule("attr",
        "Attribute discovery and measurement across object/domain/world scope.");
    attr.def("list", [](const std::string& scope, const std::string& id) {
        return rtapi::listAttributes(scope, id);
    }, py::arg("scope"), py::arg("id") = std::string(),
       "Attribute names that actually exist for this scope ('object' | "
       "'domain' | 'world', id ignored for world -- there is only one). "
       "Discoverability: until now the only way to learn an attribute existed "
       "was to read the solver source.");
    attr.def("stats", [](const std::string& scope, const std::string& id,
                         const std::string& name) {
        rtapi::AttrStatsInfo s;
        requireResult(rtapi::getAttributeStats(scope, id, name, s));
        py::dict d;
        d["available"] = s.available;
        d["count"] = s.count;
        d["array_size"] = s.array_size;
        d["in_sync"] = s.in_sync;
        d["min_value"] = s.min_value;
        d["max_value"] = s.max_value;
        d["mean_value"] = s.mean_value;
        return d;
    }, py::arg("scope"), py::arg("id"), py::arg("name"),
       "Measure one named attribute directly, without building a graph around "
       "it. 'available' false means it could NOT be measured (no live "
       "particles, no MSF field, unknown name) -- not the same as a value that "
       "measured zero. A world field is a single scalar: min/max/mean all read "
       "the same number on purpose.");

    py::module_ viewport = module.def_submodule("viewport",
        "Viewport state and per-frame capture for render.probe().");
    viewport.def("device_recovery_status", []() -> py::dict {
        rtapi::ViewportRecoveryStatus st;
        requireResult(rtapi::viewportRecoveryStatus(st));
        py::dict d;
        d["viewport_alive"] = st.viewport_alive;
        d["rebuild_pending"] = st.rebuild_pending;
        d["device_lost_count"] = st.device_lost_count;
        d["rebuild_attempts"] = st.rebuild_attempts;
        d["gate_remaining_ms"] = st.gate_remaining_ms;
        d["consecutive_losses"] = st.consecutive_losses;
        d["given_up"] = st.given_up;
        d["max_streak"] = st.max_streak;
        return d;
    });
    viewport.def("retry_device_recovery", []() {
        requireResult(rtapi::viewportRetryDeviceRecovery());
    });
    registerViewportCutoutPython(viewport);
    viewport.def("capture", [](bool enabled) {
        requireResult(rtapi::setViewportCapture(enabled));
    }, py::arg("enabled"),
       "Enable per-frame capture of the displayed frame so render.probe can "
       "measure it. Off by default: it costs one copy per frame.");
    viewport.def("status", [] {
        const rtapi::ViewportStatusInfo s = rtapi::viewportStatus();
        py::dict d;
        d["available"] = s.available;
        d["backend"] = s.backend;
        d["width"] = s.width;
        d["height"] = s.height;
        d["samples"] = s.samples;
        d["accumulation_complete"] = s.accumulation_complete;
        d["ms_per_sample"] = s.ms_per_sample;
        d["rendering_active"] = s.rendering_active;
        d["capture_enabled"] = s.capture_enabled;
        d["frame_available"] = s.frame_available;
        d["shading"] = s.shading;
        py::dict mu;
        mu["available"] = s.mesh_updates.available;
        mu["raster_refits"] = s.mesh_updates.raster_refits;
        mu["raster_rebuilds"] = s.mesh_updates.raster_rebuilds;
        mu["raster_refit_nodes"] = s.mesh_updates.raster_refit_nodes;
        mu["raster_refit_total_ms"] = s.mesh_updates.raster_refit_total_ms;
        mu["raster_transform_batches"] = s.mesh_updates.raster_transform_batches;
        mu["direct_rt_geometry_rebuilds"] = s.mesh_updates.direct_rt_geometry_rebuilds;
        mu["direct_rt_blas_refit_nodes"] = s.mesh_updates.direct_rt_blas_refit_nodes;
        mu["direct_rt_transform_batches"] = s.mesh_updates.direct_rt_transform_batches;
        mu["rigid_writeback_bake_calls"] = s.mesh_updates.rigid_writeback_bake_calls;
        mu["rigid_writeback_transform_calls"] = s.mesh_updates.rigid_writeback_transform_calls;
        mu["rigid_writeback_skipped_sleeping"] = s.mesh_updates.rigid_writeback_skipped_sleeping;
        d["mesh_updates"] = mu;
        return d;
    }, "Viewport state. Check 'rendering_active' and 'samples' before trusting "
       "any counter: an idle viewport reports zeros that look exactly like a "
       "cheap scene.");
    // ★ Script/IPC parity: viewport.render_frames existed over IPC with no
    // binding, so an in-app test could enable capture and probe but never make
    // the viewport actually produce the frame it was probing.
    viewport.def("render_frames", [](int count) {
        const rtapi::ViewportRenderResult r = rtapi::renderViewportFrames(count);
        py::dict d;
        d["samples_rendered"] = r.samples_rendered;
        d["converged"] = r.converged;
        d["ms_per_frame"] = r.ms_per_frame;
        return d;
    }, py::arg("count"),
       "Render this many viewport frames and report what was accumulated. "
       
       "IMPORTANT: this accumulates but does not PUBLISH a frame for capture - "
       "the display loop does that, and it cannot run while your script holds "
       "the main thread. Inside one script, frame_available stays false no "
       "matter how many frames you render here, so screenshot_base64 and "
       "render.probe have nothing fresh to read. Split the sequence across "
       "separate script runs, or drive it over IPC where each call returns to "
       "the loop.");

    // ★ Was panel-only until 2026-08-19. Every chain that needed a specific
    // viewport ("switch to Rendered, then measure") had to stop and ask a human
    // to click, which is the manual step CLAUDE.md rule 1 exists to prevent.
    viewport.def("shading", [] {
        const rtapi::ViewportShadingInfo s = rtapi::viewportShading();
        py::dict d;
        d["mode"] = s.mode;
        d["matcap_preset"] = s.matcap_preset;
        d["interactive_available"] = s.interactive_available;
        return d;
    }, "Which viewport is on screen: solid | material | rendered | matcap. "
       "'interactive_available' false means this machine has no raster viewport "
       "and only 'rendered' can be selected.");
    // Parity with viewport.get_screenshot over IPC. A script test that wants to
    // check what a vision model would be handed must be able to ask for the same
    // bytes; otherwise the only way to test the vision path is to run a model.
    viewport.def("screenshot_base64", [] {
        const std::string img = rtapi::getViewportScreenshotAsBase64();
        if (img.empty())
            throw std::runtime_error(
                "No frame to encode. Enable rt.viewport.capture(True) and render "
                "at least one frame first - an empty string here means 'not "
                "measured', not 'the screen is empty'.");
        return img;
    }, "The captured viewport frame as a base64 JPEG (quality 80). This is what "
       "a vision-capable model is shown. Requires rt.viewport.capture(True).");
    // ★★★ Realtime yol haritasi Faz 0.5a. Asenkron sunum koprüsünün BASARISI
    // GORUNMEZ: goruntu ayni, yalnizca seri stall kalkar. Gozle dogrulanamayan
    // bir degisiklik, olculemiyorsa test edilemez.
    viewport.def("frame_telemetry", [] {
        const rtapi::ViewportFrameTelemetryInfo t = rtapi::viewportFrameTelemetry();
        py::dict d;
        d["available"] = t.available;
        // ★★ Ekran yolu raster telemetrisinden BAGIMSIZ: Rendered modunda
        // raster viewport yok ama ana dongu pikselleri yine CPU'da tasiyor.
        d["display_available"] = t.display_available;
        if (t.display_available) {
            d["display_post_ms"] = t.display_post_ms;
            d["display_texture_upload_ms"] = t.display_texture_upload_ms;
            d["display_loop_period_ms"] = t.display_loop_period_ms;
            d["display_post_was_noop_copy"] = t.display_post_was_noop_copy;
            d["display_frames"] = t.display_frames;
        }
        // Teshis alanlari `available` kapisinin ONUNDE: surucu kaybi ring'i
        // olduren seyin ta kendisi, yani "olcum yok" dedigi an tam da
        // okunmasi gereken andir.
        d["stale_descset_rebuilds"] = t.stale_descset_rebuilds;
        d["device_lost"] = t.device_lost;
        d["raster_sphere_groups"] = t.raster_sphere_groups;
        d["sphere_impostor_ready"] = t.sphere_impostor_ready;
        d["sphere_impostors_uploaded"] = t.sphere_impostors_uploaded;
        d["sphere_impostors_drawn"] = t.sphere_impostors_drawn;
        if (!t.available) return d;
        d["async_present"] = t.async_present;
        d["synchronous_present"] = t.synchronous_present;
        d["slot_count"] = t.slot_count;
        d["width"] = t.width;
        d["height"] = t.height;
        d["frame_ms"] = t.frame_ms;
        d["cpu_record_ms"] = t.cpu_record_ms;
        d["slot_wait_ms"] = t.slot_wait_ms;
        d["submit_ms"] = t.submit_ms;
        d["image_readback_ms"] = t.image_readback_ms;
        d["host_read_ms"] = t.host_read_ms;
        d["present_ms"] = t.present_ms;
        d["frames_submitted"] = t.frames_submitted;
        d["frames_consumed"] = t.frames_consumed;
        d["stale_presents"] = t.stale_presents;
        d["slot_waits"] = t.slot_waits;
        d["blocking_seeds"] = t.blocking_seeds;
        d["resource_drains"] = t.resource_drains;
        d["resource_drain_wait_ms"] = t.resource_drain_wait_ms;
        d["last_frame_drain_wait_ms"] = t.last_frame_drain_wait_ms;
        d["last_drain_reason"] = t.last_drain_reason;
        d["last_frame_instance_uploads"] = t.last_frame_instance_uploads;
        d["last_frame_instance_upload_bytes"] = t.last_frame_instance_upload_bytes;
        d["shadow_views_total"] = t.shadow_views_total;
        d["shadow_views_dirty"] = t.shadow_views_dirty;
        d["shadow_views_cached"] = t.shadow_views_cached;
        d["shadow_draw_calls"] = t.shadow_draw_calls;
        d["shadow_triangles"] = t.shadow_triangles;
        d["shadow_culled_lights"] = t.shadow_culled_lights;
        d["shadow_irrelevant_lights"] = t.shadow_irrelevant_lights;
        d["present_latency_frames"] = t.present_latency_frames;
        d["global_instance_buffer"] = t.global_instance_buffer;
        d["gpu_culling"] = t.gpu_culling;
        d["depth_prepass"] = t.depth_prepass;
        d["total_instances"] = t.total_instances;
        d["cull_mesh_count"] = t.cull_mesh_count;
        d["draw_calls"] = t.draw_calls;
        d["visible_triangles"] = t.visible_triangles;
        d["full_triangles"] = t.full_triangles;
        d["proxy_triangles"] = t.proxy_triangles;
        d["full_instances"] = t.full_instances;
        d["proxy_instances"] = t.proxy_instances;
        d["lod_triangles"] = t.lod_triangles;
        d["lod_instances"] = t.lod_instances;
        d["lod_culled_instances"] = t.lod_culled_instances;
        d["hiz_occlusion"] = t.hiz_occlusion;
        d["occluded_instances"] = t.occluded_instances;
        d["scatter_triangle_target"] = t.scatter_triangle_target;
        return d;
    }, "Raster/Realtime viewport frame presentation telemetry. 'available' "
       "false means no raster frame has ever been presented (Rendered mode, no "
       "Vulkan viewport backend, or nothing drawn yet) - the missing keys are "
       "ABSENCE, not zeros. 'async_present' false means the driver refused "
       "persistent frame slots and the old synchronous readback path is live. "
       "'image_readback_ms' is non-zero ONLY on that fallback path. Watch "
       "'stale_presents': raster work ran but no completed slot was ready, so "
       "the viewer saw older pixels - small and constant is normal, growing "
       "with frame count is not. Note that rt.viewport.capture(True) forces "
       "synchronous presentation so a probe reads the frame just recorded; "
       "timings taken with capture on are NOT the interactive timings. "
       "'stale_descset_rebuilds' and 'device_lost' are published even when "
       "'available' is false, because a lost device is what kills the ring: "
       "gating them behind availability would hide them exactly when they "
       "matter. stale_descset_rebuilds > 0 means a texture purge orphaned the "
       "material-preview descriptor set and the viewport rebuilt it before "
       "drawing - the suspected project-open device-lost root cause.");

    // Panel-only until 2026-09-01. Without it the scatter LOD numbers in
    // frame_telemetry had no reference point: a script could read
    // full_triangles/proxy_triangles but could not turn the proxy substitution
    // OFF to see what the scene costs at full detail.
    viewport.def("quality", [] {
        const rtapi::ViewportQualityInfo q = rtapi::viewportQuality();
        py::dict d;
        d["preset"] = q.preset;
        d["scatter_lod_split"] = q.scatter_lod_split;
        d["raster_viewport_available"] = q.raster_viewport_available;
        d["shadow_atlas_resolution"] = q.shadow_atlas_resolution;
        d["shadow_tile_resolution"] = q.shadow_tile_resolution;
        d["volume_shadow_tile_resolution"] = q.volume_shadow_tile_resolution;
        d["volume_shadow_depth_layers"] = q.volume_shadow_depth_layers;
        d["volume_shadow_steps"] = q.volume_shadow_steps;
        d["shadow_tile_capacity"] = q.shadow_tile_capacity;
        d["shadow_light_budget"] = q.shadow_light_budget;
        d["shadow_pcf_samples"] = q.shadow_pcf_samples;
        d["directional_shadow_cascades"] = q.directional_shadow_cascades;
        d["scene_pbr_shader"] = q.scene_pbr_shader;
        d["opaque_core_parity"] = q.opaque_core_parity;
        d["material_graph_surface"] = q.material_graph_surface;
        d["clearcoat"] = q.clearcoat;
        d["subsurface"] = q.subsurface;
        d["translucency"] = q.translucency;
        d["surface_anisotropy"] = q.surface_anisotropy;
        d["transparency"] = q.transparency;
        d["transmission"] = q.transmission;
        d["resin_interior"] = q.resin_interior;
        d["sdf_surface"] = q.sdf_surface;
        d["volumes"] = q.volumes;
        return d;
    }, "Raster viewport quality preset: auto | performance | balanced | quality "
       "| full. 'scatter_lod_split' is the behaviour that actually matters and "
       "is reported as a VALUE: false (only in 'full') means NO instance is "
       "replaced by a proxy impostor, so proxy_instances in frame_telemetry "
       "will be 0 and the frame costs what the scene really is. "
       "'raster_viewport_available' false means the preset is stored but "
       "nothing reads it on this machine.");

    viewport.def("set_taa",
        [](bool enabled, int samples) {
            requireResult(rtapi::setViewportTaa(enabled, samples));
        },
        py::arg("enabled") = true, py::arg("samples") = 16,
        "Realtime raster temporal anti-aliasing. 'samples' is a STOPPING "
        "CONDITION, not a quality dial: the viewport keeps drawing frames until "
        "it has accumulated that many jittered samples, then goes idle.");
    viewport.def("taa", []() {
        const rtapi::ViewportTaaInfo t = rtapi::viewportTaa();
        py::dict out;
        out["enabled"] = t.enabled;
        out["target_samples"] = t.target_samples;
        out["accumulated_samples"] = t.accumulated_samples;
        out["converged"] = t.converged;
        out["supported"] = t.supported;
        out["last_ms"] = t.last_ms;
        out["inactive_reason"] = t.inactive_reason;
        return out;
    }, "'enabled' is the request; 'accumulated_samples' is the measurement. "
       "Reading it right after a camera move gives 0 or 1 -- that is correct, "
       "not a failure: accumulation restarts whenever the image changes.");

    viewport.def("set_depth_of_field",
        [](bool enabled, float max_coc_pixels, int max_taps) {
            requireResult(rtapi::setViewportDepthOfField(enabled, max_coc_pixels, max_taps));
        },
        py::arg("enabled") = true, py::arg("max_coc_pixels") = 24.0f,
        py::arg("max_taps") = 32);
    viewport.def("set_gizmo_occlusion", [](bool enabled, float hidden_alpha) {
        requireResult(rtapi::setViewportGizmoOcclusion(enabled, hidden_alpha));
    }, py::arg("enabled") = true, py::arg("hidden_alpha") = 0.25f,
       "Scene gizmos (domains, colliders, force fields) tested against the scene: "
       "parts behind geometry draw at hidden_alpha. enabled=False is x-ray.");
    viewport.def("get_gizmo_occlusion", []() {
        const rtapi::ViewportGizmoOcclusionInfo g = rtapi::viewportGizmoOcclusion();
        py::dict out;
        out["enabled"] = g.enabled;
        out["hidden_alpha"] = g.hidden_alpha;
        out["active"] = g.active;
        out["inactive_reason"] = g.inactive_reason;
        out["rays"] = g.rays;
        out["segments"] = g.segments;
        out["hidden_pieces"] = g.hidden_pieces;
        out["cache_entries"] = g.cache_entries;
        out["budget_exhausted"] = g.budget_exhausted;
        return out;
    });
    viewport.def("get_depth_of_field", []() {
        const rtapi::ViewportDepthOfFieldInfo d = rtapi::viewportDepthOfField();
        py::dict out;
        out["enabled"] = d.enabled;
        out["max_coc_pixels"] = d.max_coc_pixels;
        out["max_taps"] = d.max_taps;
        out["camera_aperture"] = d.camera_aperture;
        out["camera_focus_distance"] = d.camera_focus_distance;
        out["active"] = d.active;
        out["inactive_reason"] = d.inactive_reason;
        return out;
    });
    viewport.def("set_quality", [](const std::string& preset) {
        requireResult(rtapi::setViewportQuality(preset));
    }, py::arg("preset"),
       "Set the raster viewport quality preset: auto | performance | balanced | "
       "quality | full. 'full' disables scatter proxy substitution entirely - "
       "frustum culling stays on, but every visible instance draws its own mesh, "
       "so on dense scatter scenes this is deliberately slow. Rebuilds the "
       "raster scene and resets accumulation, so probe again after switching.");

    viewport.def("preview_lighting", [] {
        const rtapi::ViewportPreviewLightingInfo p = rtapi::viewportPreviewLighting();
        py::dict d;
        d["preset"] = p.preset;
        d["uses_scene_lights"] = p.uses_scene_lights;
        d["scene_light_count"] = p.scene_light_count;
        d["scene_light_total"] = p.scene_light_total;
        d["shadows"] = p.shadows;
        d["shadowed_light_count"] = p.shadowed_light_count;
        d["world_ambient"] = p.world_ambient;
        d["world_background"] = p.world_background;
        d["world_sun_direct"] = p.world_sun_direct;
        d["world_sun_shadow"] = p.world_sun_shadow;
        d["world_ibl_supported"] = p.world_ibl_supported;
        d["world_ibl_ready"] = p.world_ibl_ready;
        d["world_ibl_fallback"] = p.world_ibl_fallback;
        d["world_ibl_source"] = p.world_ibl_source;
        d["world_sky_capture_supported"] = p.world_sky_capture_supported;
        d["world_background_source"] = p.world_background_source;
        d["material_preview_active"] = p.material_preview_active;
        // post.get AYARI verir; bunlar shader'a GIDEN degerler.
        d["display_tone_mapping"] = p.display_tone_mapping;
        d["display_exposure"] = p.display_exposure;
        d["display_gamma"] = p.display_gamma;
        d["display_saturation"] = p.display_saturation;
        d["display_color_temperature"] = p.display_color_temperature;
        d["display_vignette_enabled"] = p.display_vignette_enabled;
        d["display_vignette_strength"] = p.display_vignette_strength;
        return d;
    }, "Realtime/material raster lighting mode: three_point | scene. "
       "'scene' is the default and reads the renderer's own light buffer; "
       "'three_point' uses a fixed material-inspection rig, so "
       "comparing preview against Rendered is only meaningful in 'scene'. "
       "Scene reports its shared shadow-atlas allocation, canonical world "
       "background/ambient, HDRI IBL readiness and Nishita direct-sun shadow "
       "state. world_ibl_fallback reports the raw-environment approximation. "
       "A gap between "
       "shadowed_light_count and scene_light_count means "
       "later lights still illuminate but have no atlas tile. A gap "
       "between scene_light_count and scene_light_total means the preview is "
       "clamped to fewer lights than the renderer uses.");

    viewport.def("set_preview_lighting", [](const std::string& preset) {
        requireResult(rtapi::setViewportPreviewLighting(preset));
    }, py::arg("preset"),
       "Set realtime/material raster lighting: three_point | scene. Legacy "
       "classic/studio/outdoor names are accepted as three_point aliases. "
       "Resets accumulation, so render frames again before probing. Only takes "
       "visible effect in Material Preview shading mode.");

    viewport.def("set_shading", [](const std::string& mode, int matcap_preset) {
        requireResult(rtapi::setViewportShading(mode, matcap_preset));
    }, py::arg("mode"), py::arg("matcap_preset") = -1,
       "Switch the viewport: solid | material | rendered | matcap ('preview' is "
       "accepted for material). Resets accumulation, so probe again after "
       "switching rather than reading the frame from the mode you left. Raises "
       "when the mode is unavailable instead of silently falling back.");

    viewport.def("set_rt_shadow", [](bool enabled) {
        requireResult(rtapi::setRtShadow(enabled));
    }, py::arg("enabled"),
       "Enable same-frame alpha-tested hard shadows for the first visible directional "
       "light, or the world sun if none. Off by default. Other lights and surfaces "
       "use cascades. Automatically requires a depth prepass. Read rt_shadow() for "
       "enabled/ready/reason and the ray upper bound. No accumulation or soft shadows.");

    viewport.def("rt_shadow", []() {
        const rtapi::RtShadowInfo s = rtapi::rtShadow();
        py::dict d;
        d["supported"] = s.supported;
        d["enabled"] = s.enabled;
        d["ready"] = s.ready;
        d["rays"] = s.rays;
        d["cascades_replaced"] = s.cascades_replaced;
        d["reason"] = s.reason;
        return d;
    }, "RT shadow mask state. 'enabled' is the REQUEST, 'ready' is what actually "
       "built, and they differ whenever ray query is unsupported, the shader is "
       "missing or the scene acceleration structure has not been built yet - "
       "'reason' says which.");

    viewport.def("frame_timings", []() {
        const rtapi::RasterTimingInfo t = rtapi::rasterTimings();
        py::list mainSamples;
        for (const auto& sample : t.raster_main_gpu_samples) {
            py::dict entry;
            entry["frame_serial"] = sample.frame_serial;
            entry["ms"] = sample.ms;
            mainSamples.append(entry);
        }
        py::list stages;
        for (const auto& s : t.stages) {
            py::dict d;
            d["name"] = s.name;
            d["cpu_mean_ms"] = s.cpu_mean_ms;
            d["cpu_p95_ms"] = s.cpu_p95_ms;
            d["gpu_mean_ms"] = s.gpu_mean_ms;
            d["gpu_p95_ms"] = s.gpu_p95_ms;
            d["frames_ran"] = s.frames_ran;
            stages.append(d);
        }
        py::dict applied;
        applied["shading"] = t.shading;
        applied["quality_preset"] = t.quality_preset;
        applied["lighting_preset"] = t.lighting_preset;
        applied["width"] = t.width;
        applied["height"] = t.height;
        applied["depth_prepass"] = t.depth_prepass;
        applied["gpu_culling"] = t.gpu_culling;
        applied["global_instance_buffer"] = t.global_instance_buffer;
        applied["rt_shadow_requested"] = t.rt_shadow_requested;
        applied["rt_shadow_ready"] = t.rt_shadow_ready;
        applied["rt_cascades_replaced"] = t.rt_cascades_replaced;
        applied["tiled_gpu"] = t.tiled_gpu;
        {
            py::dict spec;
            spec["active"] = t.material_spec_active;
            spec["terrain"] = t.material_spec_terrain;
            spec["graph"] = t.material_spec_graph;
            spec["weather"] = t.material_spec_weather;
            spec["glass"] = t.material_spec_glass;
            spec["rebuilds"] = t.material_spec_rebuilds;
            applied["feature_spec"] = spec;
        }
        applied["directional_cascades"] = t.directional_cascades;
        applied["shadowed_lights"] = t.shadowed_lights;
        applied["scene_lights"] = t.scene_lights;
        applied["volume_count"] = t.volume_count;
        applied["visible_triangles"] = t.visible_triangles;
        applied["total_instances"] = t.total_instances;
        applied["draw_calls"] = t.draw_calls;
        applied["screen_gi"] = screenGiDictionary<py::dict>(t.screen_gi);
        applied["reflection"] = reflectionDictionary<py::dict>(t.reflection);
        py::dict d;
        d["available"] = t.available;
        if (t.gpu_supported) {
            d["raster_main_gpu_samples"] = mainSamples;
        }
        d["gpu_supported"] = t.gpu_supported;
        d["gpu_unsupported_reason"] = t.gpu_unsupported_reason;
        d["present_path"] = t.present_path;
        d["frames"] = t.frames;
        d["frames_with_gpu"] = t.frames_with_gpu;
        d["frame_cpu_mean_ms"] = t.frame_cpu_mean_ms;
        d["frame_cpu_p95_ms"] = t.frame_cpu_p95_ms;
        d["frame_gpu_mean_ms"] = t.frame_gpu_mean_ms;
        d["frame_gpu_p95_ms"] = t.frame_gpu_p95_ms;
        d["window_wall_ms"] = t.window_wall_ms;
        d["stages"] = stages;
        {
            py::list shadowLights;
            const RayFusion::ShadowDirtyReasonStats invalidationStats = RayFusion::shadowDirtyReasons();
            for (const auto& l : t.shadow_lights) {
                py::dict e;
                py::list invalidatedBy;
                for (const auto& entry : invalidationStats.invalidatedBy) {
                    if (entry.lightIndex != static_cast<std::uint32_t>(l.light_index)) continue;
                    for (const auto& [key, count] : entry.casters) {
                        py::dict c; c["mesh_key"] = key; c["frames"] = count; invalidatedBy.append(c);
                    }
                }
                e["invalidated_by"] = invalidatedBy;
                e["light_index"] = l.light_index;
                e["type"] = l.type;
                e["faces"] = l.faces;
                e["dirty_faces"] = l.dirty_faces;
                e["cached_faces"] = l.cached_faces;
                e["draw_calls"] = l.draw_calls;
                e["triangles"] = l.triangles;
                e["far_z"] = l.far_z;
                e["culled_by_camera"] = l.culled_by_camera;
                e["influence_range"] = l.influence_range;
                e["influence_box"] = l.influence_box;
                e["relevant"] = l.relevant;
                e["skipped_irrelevant"] = l.skipped_irrelevant;
                e["scatter_instances"] = RayFusion::shadowLightScatterInstances(
                    invalidationStats, static_cast<std::uint32_t>(l.light_index));
                shadowLights.append(e);
            }
            d["shadow_lights"] = shadowLights;
            d["shadow_irrelevant_lights"] = t.shadow_irrelevant_lights;
            // Cumulative redraw reasons (Viewport/ShadowDirtyReasons.h).
            const RayFusion::ShadowDirtyReasonStats r = RayFusion::shadowDirtyReasons();
            auto counts = [](const RayFusion::ShadowDirtyReasonCounts& c) {
                py::dict x;
                x["dirty_views"] = c.dirtyViews; x["fresh"] = c.fresh;
                x["view_matrix"] = c.viewMatrix; x["base"] = c.base;
                x["caster_set"] = c.casterSet; x["caster_content"] = c.casterContent;
                x["camera_dependent"] = c.cameraDependent; x["scatter_cull"] = c.scatterCull;
                x["spheres"] = c.spheres; x["none"] = c.none;
                return x;
            };
            py::dict reasons;
            reasons["cumulative"] = true;
            reasons["frames"] = r.frames;
            reasons["all"] = counts(r.all);
            reasons["directional"] = counts(r.directional);
            reasons["cascades"] = RayFusion::shadowCascadeRows<py::list, py::dict>(r);
            reasons["materials_hash_changes"] = r.materialsHashChanges;
            reasons["geometry_generation_changes"] = r.geometryGenerationChanges;
            reasons["desc_set_changes"] = r.descSetChanges;
            py::list changed;
            for (const auto& [key, count] : r.changedCasters) {
                py::dict e; e["mesh_key"] = key; e["frames"] = count; changed.append(e);
            }
            reasons["changed_casters"] = changed;
            d["shadow_dirty_reasons"] = reasons;
        }
        d["applied"] = applied;
        d["warnings"] = t.warnings;
        return d;
    }, "Per-pass CPU and GPU cost of the raster viewport frame, over the window "
       "since the last reset_frame_timings(). Reset, drive the camera, read: the "
       "viewport renders only when marked dirty, so a still camera measures "
       "nothing and says so in 'warnings'. 'applied' is what the measured frames "
       "ACTUALLY did, not what a panel requested.");

    viewport.def("light_relevance", []() {
        const rtapi::LightRelevanceInfo r = rtapi::lightRelevance();
        py::dict d;
        d["known"] = r.known;
        d["last_mask"] = r.last_mask;
        d["relevant_mask"] = r.relevant_mask;
        d["light_count"] = r.light_count;
        d["readbacks"] = r.readbacks;
        d["hold_readbacks"] = r.hold_readbacks;
        py::list lights;
        for (const auto& l : r.lights) {
            py::dict e;
            e["gpu_index"] = l.gpu_index;
            e["scene_index"] = l.scene_index;
            e["name"] = l.name;
            e["type"] = l.type;
            e["relevant"] = l.relevant;
            e["seen_last"] = l.seen_last;
            lights.append(e);
        }
        d["lights"] = lights;
        const RayFusion::PreviewLightClusterStats c = RayFusion::previewLightClusterStats();
        py::dict cl;
        cl["uploaded"] = c.uploaded;
        cl["uploads"] = c.uploads;
        cl["grid"] = py::make_tuple(RayFusion::kPreviewLightClusterX,
                                    RayFusion::kPreviewLightClusterY,
                                    RayFusion::kPreviewLightClusterZ);
        cl["global_mask"] = c.globalMask;
        cl["bounded_lights"] = c.boundedLights;
        cl["occupied_clusters"] = c.occupiedClusters;
        cl["max_lights_per_cluster"] = c.maxLightsPerCluster;
        cl["mean_lights_per_occupied"] = c.meanLightsPerOccupied;
        d["clusters"] = cl;
        return d;
    }, "Raster visible-relevance mask per uploaded light, plus the clustered "
       "light mask statistics (clusters). gpu_index = position "
       "among visible scene lights in scene order (max 32). known=false means "
       "every light counts as relevant (no readback yet).");

    viewport.def("reset_frame_timings", []() {
        requireResult(rtapi::resetRasterTimings());
    }, "Clear the per-pass timing window before a measured run.");

    viewport.def("set_shading_profile", [](const std::vector<std::string>& off) {
        requireResult(rtapi::setShadingProfile(off));
    }, py::arg("off") = std::vector<std::string>{},
       "Measurement only: compile the named blocks out of the raster material "
       "shader (light_loop, shadows, ambient, normal_map, textures, terrain, "
       "weather, ext_lobes, opt_tex, clearcoat, graph, rayfusion_gi) so each "
       "block's cost reads as a main_pass delta in frame_timings. [] restores "
       "the production shader. The image is intentionally wrong meanwhile.");
    viewport.def("shading_profile", []() {
        const rtapi::ShadingProfileState state = rtapi::shadingProfile();
        py::dict d;
        d["off"] = state.off;
        d["available"] = state.available;
        d["applied"] = state.applied;
        return d;
    }, "Requested-off shading blocks, accepted names, and whether the material "
       "pipeline has been rebuilt with that request (applied).");

    viewport.def("set_raster_depth_prepass", [](bool enabled) {
        requireResult(rtapi::setRasterDepthPrepass(enabled));
    }, py::arg("enabled"),
       "Enable/disable the alpha-tested depth prepass in the raster viewport. ON "
       "is the default. It does two jobs: early-Z then rejects hidden fragments "
       "before the scene shader runs, and it produces the per-pixel depth a "
       "ray-traced shadow pass needs to know where to start its ray. Measured "
       "motivation: in a forest scene the fusion path spent 427.6 ms per frame "
       "against 17.5 ms for solid at 2.6x MORE triangles, so about 98 percent of "
       "the frame was fragment shading multiplied by 18.4 triangles per pixel. "
       "Kept switchable because a fix that cannot be turned off also destroys "
       "the measurement that would judge it.");

    viewport.def("set_raster_path", [](const std::string& mode, py::object skip_hidden) {
        requireResult(rtapi::setRasterPath(
            mode, skip_hidden.is_none() ? -1 : (skip_hidden.cast<bool>() ? 1 : 0)));
    }, py::arg("mode"), py::arg("skip_hidden") = py::none(),
       "'forward' draws every triangle twice (prepass + main pass); 'visibility' draws "
       "covered meshes once into ids and shades each pixel in one fullscreen pass.");

    viewport.def("raster_path", []() {
        return rasterPathDictionary<py::dict>();
    }, "Requested path and what the last recorded frame really used.");

    viewport.def("raster_depth_prepass", []() {
        return rasterDepthPrepassDictionary<py::dict>();
    }, "Current request and last recorded frame: effective, forced_by_rt_shadow, observed.");

    viewport.def("set_hiz_occlusion", [](bool enabled) {
        requireResult(rtapi::setRasterHiZOcclusion(enabled));
    }, py::arg("enabled"),
       "Enable/disable previous-frame Hi-Z occlusion culling in raster_cull.comp.");

    viewport.def("shadow_cascades", []() {
        const auto c = rtapi::sunShadowCascades();
        py::dict d;
        d["distance_m"] = c.distance_m;
        d["small_caster_texels"] = c.small_caster_texels;
        d["far_update_interval"] = c.far_update_interval;
        d["recenter_fraction"] = c.recenter_fraction;
        return d;
    }, "Sun shadow cascade reach (distance_m) and cost knobs.");

    viewport.def("set_shadow_cascades", [](py::object distance_m, py::object small_caster_texels,
                                           py::object far_update_interval, py::object recenter_fraction) {
        rtapi::SunShadowCascadesPatch patch;
        if (!distance_m.is_none()) patch.distance_m = distance_m.cast<float>();
        if (!small_caster_texels.is_none()) patch.small_caster_texels = small_caster_texels.cast<float>();
        if (!far_update_interval.is_none()) patch.far_update_interval = far_update_interval.cast<int>();
        if (!recenter_fraction.is_none()) patch.recenter_fraction = recenter_fraction.cast<float>();
        rtapi::SunShadowCascadesInfo c;
        requireResult(rtapi::setSunShadowCascades(patch, c));
        py::dict d;
        d["distance_m"] = c.distance_m;
        d["small_caster_texels"] = c.small_caster_texels;
        d["far_update_interval"] = c.far_update_interval;
        d["recenter_fraction"] = c.recenter_fraction;
        return d;
    }, py::arg("distance_m") = py::none(), py::arg("small_caster_texels") = py::none(),
       py::arg("far_update_interval") = py::none(), py::arg("recenter_fraction") = py::none(),
       "Set sun shadow cascade reach/cost knobs (clamped); returns the stored values.");

    viewport.def("reload_shaders", [](py::object names) {
        std::vector<std::string> list;
        if (!names.is_none()) list = names.cast<std::vector<std::string>>();
        rtapi::ShaderReloadInfo info;
        requireResult(rtapi::reloadShaders(list, info));
        py::dict d;
        d["reloaded"] = info.reloaded;
        d["skipped"] = info.skipped;
        d["reloadable"] = info.reloadable;
        d["directory"] = info.directory;
        d["devices"] = info.devices;
        return d;
    }, py::arg("names") = py::none(),
       "Rebuild compute pipelines from the shader directory (same-session shader A/B).");

    viewport.def("hiz_occlusion", []() {
        const auto t = rtapi::viewportFrameTelemetry();
        py::dict d;
        d["enabled"] = rtapi::rasterHiZOcclusion();
        d["active"] = t.hiz_occlusion;
        d["occluded_instances"] = t.occluded_instances;
        return d;
    }, "Hi-Z occlusion culling request, active status, and occluded instance count.");

    rtpy::registerStreamingBindings(module, viewport);
    rtpy::registerVegetationBindings(module);
    rtpy::registerModelGenBindings(module);
    rtpy::registerWearBindings(module);
    rtpy::registerWaterBindings(module);

    viewport.def("set_raster_gpu_instancing", [](bool enabled) {
        requireResult(rtapi::setRasterGpuInstancing(enabled));
    }, py::arg("enabled"),
       "Enable/disable the global instance buffer, GPU culling and scatter LOD "
       "proxies in the raster viewport. ON is the default. OFF forces the "
       "per-mesh fallback, which is what the realtime viewport ran "
       "unconditionally until 2026-09-08 because its buildRasterGeometry "
       "override never called the layout builder: measured on a 1000-instance "
       "foliage scene that meant 45.9M triangles submitted per frame with LOD "
       "proxies carrying 30k of them, plus 0.98 full frame-ring drains per "
       "frame. It is kept switchable because a fix that cannot be turned off "
       "destroys the measurement that would judge it. The scene looks CORRECT "
       "either way -- only the numbers differ, so read them from "
       "viewport.frame_telemetry: gpu_culling, global_instance_buffer, "
       "cull_mesh_count, visible_triangles, proxy_triangles and resource_drains.");
    viewport.def("raster_gpu_instancing", [] {
        py::dict result;
        result["enabled"] = rtapi::rasterGpuInstancing();
        return result;
    }, "Is raster GPU instancing allowed? See set_raster_gpu_instancing. This is "
       "the REQUEST; viewport.frame_telemetry gpu_culling reports what actually "
       "engaged, and the two differ whenever the cull resources failed to build.");

    viewport.def("set_scene_load_guard", [](bool enabled) {
        requireResult(rtapi::setSceneLoadGuard(enabled));
    }, py::arg("enabled"),
       "Enable/disable the scene-load Solid guard. ON (default) means opening a "
       "project or template drops Material/Rendered to Solid first, because "
       "tearing a loaded scene down under a heavy viewport mode loses the Vulkan "
       "device. Turn it OFF only to REPRODUCE that fault on purpose: with the "
       "guard on, the descriptor-set tripwire can never fire, so its silence "
       "proves nothing. Every load logs a warning while it is off. Read the "
       "outcome from viewport.frame_telemetry: stale_descset_rebuilds and "
       "device_lost.");
    viewport.def("scene_load_guard", [] {
        py::dict result;
        result["enabled"] = rtapi::sceneLoadGuard();
        return result;
    }, "Is the scene-load Solid guard active? See set_scene_load_guard.");

    // Multi-frame sequence render (maps to the g_seq_save_active state machine).
    render.def("start_sequence", [](const std::string& output_dir, int spp,
                                    int start_frame, int end_frame) {
        requireResult(rtapi::renderSequence(output_dir, spp, start_frame, end_frame));
    }, py::arg("output_dir"), py::arg("spp"), py::arg("start_frame"), py::arg("end_frame"));
    render.def("sequence_status", [] {
        const rtapi::SequenceJobInfo info = rtapi::sequenceStatus();
        py::dict result;
        result["active"]          = info.active;
        result["current_frame"]   = info.current_frame;
        result["start_frame"]     = info.start_frame;
        result["end_frame"]       = info.end_frame;
        result["frame_progress"]  = info.frame_progress;
        result["total_progress"]  = info.total_progress;
        result["output_dir"]      = info.output_dir;
        result["error"]           = info.error;
        return result;
    });
    render.def("cancel_sequence", [] { requireResult(rtapi::cancelSequence()); });


    py::module_ addons = module.def_submodule("addons", "Addon management (Faz 4a)");
    addons.def("list", [] {
        py::list result;
        for (const rtpython::AddonInfo& a : rtpython::listAddons()) {
            py::dict item;
            item["module_name"]  = a.module_name;
            item["display_name"] = a.display_name;
            item["description"]  = a.description;
            item["version"]      = a.version;
            item["enabled"]      = a.enabled;
            item["loaded"]       = a.loaded;
            result.append(std::move(item));
        }
        return result;
    });
    addons.def("enable", [](const std::string& module_name) {
        std::string err;
        if (!rtpython::enableAddon(module_name, err)) throw std::runtime_error(err);
    }, py::arg("module_name"));
    addons.def("disable", [](const std::string& module_name) {
        std::string err;
        if (!rtpython::disableAddon(module_name, err)) throw std::runtime_error(err);
    }, py::arg("module_name"));
    addons.def("reload", [](const std::string& module_name) {
        std::string err;
        if (!rtpython::reloadAddon(module_name, err)) throw std::runtime_error(err);
    }, py::arg("module_name"));

    // rt.ui (Faz 4b): panels, regions and the immediate-mode widget surface.
    // Implemented in RtUi.cpp — it is the only part of the Python layer that
    // links against ImGui, and RtPython.cpp had outgrown its size budget.
    rtui::registerBindings(module);

    module.def("undo", [] { requireResult(rtapi::undo()); });
    module.def("undo", [](const std::string& id) { requireResult(rtapi::undoTransaction(id)); },
               py::arg("transaction_id"));
    module.def("redo", [] { requireResult(rtapi::redo()); });
    module.def("request_render", [] { requireResult(rtapi::requestRender()); });
    module.def("reset_accumulation", [] { requireResult(rtapi::resetAccumulation()); });
    module.def("run_script", [](const std::string& path) { requireResult(rtapi::runScriptFile(path)); });
}

namespace rtpython {

bool initialize(std::string& error) {
    error.clear();
    if (g_interpreter) return true;
    if (!rtapi::isBound()) {
        error = "rtapi must be bound before Python initialization";
        return false;
    }

    try {
        const std::filesystem::path pythonHome = std::filesystem::current_path() / "python";
#ifdef _WIN32
        if (std::filesystem::exists(pythonHome)) {
            _putenv_s("PYTHONHOME", pythonHome.string().c_str());
        }
#endif
        g_interpreter = std::make_unique<py::scoped_interpreter>();

        py::module_ sys = py::module_::import("sys");
        py::module_ rt = py::module_::import("rt");
        py::object stream = rt.attr("_ConsoleStream")();
        sys.attr("stdout") = stream;
        sys.attr("stderr") = stream;

        py::list path = sys.attr("path");
        const std::filesystem::path scripts = std::filesystem::current_path() / "scripts";
        if (std::filesystem::exists(scripts)) path.insert(0, scripts.string());

        appendConsoleLine("RayTrophi Python ready (rt " + py::cast<std::string>(rt.attr("version")()) + ")");

        // Faz 4a: auto-load persisted-enabled addons. Failures are logged per-addon
        // and never abort Python init (one bad addon must not break scripting).
        loadEnabledAddons();
        return true;
    } catch (const py::error_already_set& e) {
        error = e.what();
    } catch (const std::exception& e) {
        error = e.what();
    }

    g_interpreter.reset();
    appendConsoleLine("Python initialization failed: " + error);
    return false;
}

void shutdown() noexcept {
    if (!g_interpreter) return;
    try {
        unloadAllAddons();  // run unregister() while the interpreter is still alive
        // Destroy any py::function objects (event callbacks + rt.ui panels) NOW,
        // while the interpreter and GIL are still alive. rtapi::unbind() (called
        // after this in Main.cpp) also clears the event callbacks, but a py::function
        // destructor needs the GIL — running it after the interpreter is gone would
        // fault. This makes unbind()'s clear a no-op.
        rtui::clearPanels();
        rtapi::clearEventCallbacks();
        g_interpreter.reset();
    } catch (...) {
        // Shutdown must never escape into the renderer teardown path.
    }
}

bool isInitialized() {
    return static_cast<bool>(g_interpreter);
}

ExecutionResult execute(const std::string& source, const std::string& filename) {
    if (!g_interpreter) return { false, "Python runtime is not initialized" };
    if (source.empty()) return { true, {} };

    try {
        py::dict globals = py::module_::import("__main__").attr("__dict__");
        globals["__file__"] = filename;
        if (filename == "<console>") {
            // Py_single_input invokes sys.displayhook, giving the console true
            // REPL behaviour for expressions while still accepting statements.
            py::eval<py::eval_single_statement>(source, globals, globals);
        } else {
            py::exec(source, globals, globals);
        }
        return { true, {} };
    } catch (const py::error_already_set& e) {
        const std::string traceback = e.what();
        appendConsoleLine(traceback);
        return { false, traceback };
    } catch (const std::exception& e) {
        appendConsoleLine(e.what());
        return { false, e.what() };
    }
}

ExecutionResult executeFile(const std::string& filepath) {
    if (!g_interpreter) return { false, "Python runtime is not initialized" };
    if (!std::filesystem::is_regular_file(filepath)) {
        return { false, "script file not found: " + filepath };
    }
    try {
        py::dict globals = py::module_::import("__main__").attr("__dict__");
        globals["__file__"] = filepath;
        py::eval_file(filepath, globals, globals);
        return { true, {} };
    } catch (const py::error_already_set& e) {
        const std::string traceback = e.what();
        appendConsoleLine(traceback);
        return { false, traceback };
    } catch (const std::exception& e) {
        appendConsoleLine(e.what());
        return { false, e.what() };
    }
}

std::string consoleOutputSnapshot() {
    std::lock_guard<std::mutex> lock(g_output_mutex);
    return g_output;
}

void appendConsoleText(const std::string& text) {
    appendConsoleOutput(text);
}

void clearConsoleOutput() {
    std::lock_guard<std::mutex> lock(g_output_mutex);
    g_output.clear();
}

std::vector<std::string> getSubmodulePaths() {
    std::vector<std::string> result;
    result.push_back("rt");  // root is always present
    if (!g_interpreter) return result;
    try {
        py::module_ rt = py::module_::import("rt");
        py::list dir_list = py::module_::import("builtins").attr("dir")(rt);
        std::vector<std::string> subs;
        for (auto item : dir_list) {
            std::string name = py::cast<std::string>(item);
            if (name.rfind("__", 0) == 0) continue;
            py::object attr = rt.attr(name.c_str());
            if (PyModule_Check(attr.ptr())) {
                subs.push_back("rt." + name);
            }
        }
        std::sort(subs.begin(), subs.end());
        for (auto& s : subs) result.push_back(std::move(s));
    } catch (...) {
        // Reflection failure: fall back to just the root module.
    }
    return result;
}

// Addon loader (Faz 4a) moved to Api/RtAddons.cpp — discovery, enable/disable,
// reload and addon_state.json persistence. Declarations stay in Api/RtPython.h.

std::vector<std::string> getModuleAttributes(const std::string& module_path) {
    std::vector<std::string> attrs;
    if (!g_interpreter) return attrs;
    try {
        py::object obj;
        if (module_path.empty() || module_path == "rt") {
            obj = py::module_::import("rt");
        } else {
            std::string sub = module_path;
            if (sub.rfind("rt.", 0) == 0) {
                sub = sub.substr(3);
            }
            obj = py::module_::import("rt");
            size_t pos = 0;
            std::string token;
            std::string s = sub;
            while ((pos = s.find('.')) != std::string::npos) {
                token = s.substr(0, pos);
                if (!token.empty()) obj = obj.attr(token.c_str());
                s.erase(0, pos + 1);
            }
            if (!s.empty()) obj = obj.attr(s.c_str());
        }

        py::list dir_list = py::module_::import("builtins").attr("dir")(obj);
        for (auto item : dir_list) {
            std::string s = py::cast<std::string>(item);
            if (s.rfind("__", 0) != 0) {
                attrs.push_back(s);
            }
        }
    } catch (...) {
        // Safe fallback in case of module resolve error
    }
    return attrs;
}

std::string getAttributeDocstring(const std::string& module_path, const std::string& attr) {
    if (!g_interpreter) return "";
    try {
        py::object obj;
        if (module_path.empty() || module_path == "rt") {
            obj = py::module_::import("rt");
        } else {
            std::string sub = module_path;
            if (sub.rfind("rt.", 0) == 0) {
                sub = sub.substr(3);
            }
            obj = py::module_::import("rt");
            size_t pos = 0;
            std::string token;
            std::string s = sub;
            while ((pos = s.find('.')) != std::string::npos) {
                token = s.substr(0, pos);
                if (!token.empty()) obj = obj.attr(token.c_str());
                s.erase(0, pos + 1);
            }
            if (!s.empty()) obj = obj.attr(s.c_str());
        }

        py::object target = obj.attr(attr.c_str());
        if (py::hasattr(target, "__doc__") && !target.attr("__doc__").is_none()) {
            return py::cast<std::string>(target.attr("__doc__"));
        }
    } catch (...) {
        // Safe fallback in case of doc resolution error
    }
    return "";
}

std::string getAttributeType(const std::string& module_path, const std::string& attr) {
    if (!g_interpreter) return "unknown";
    try {
        py::object obj;
        if (module_path.empty() || module_path == "rt") {
            obj = py::module_::import("rt");
        } else {
            std::string sub = module_path;
            if (sub.rfind("rt.", 0) == 0) {
                sub = sub.substr(3);
            }
            obj = py::module_::import("rt");
            size_t pos = 0;
            std::string token;
            std::string s = sub;
            while ((pos = s.find('.')) != std::string::npos) {
                token = s.substr(0, pos);
                if (!token.empty()) obj = obj.attr(token.c_str());
                s.erase(0, pos + 1);
            }
            if (!s.empty()) obj = obj.attr(s.c_str());
        }

        py::object target = obj.attr(attr.c_str());
        py::object builtins = py::module_::import("builtins");

        bool is_callable = py::cast<bool>(builtins.attr("callable")(target));
        if (is_callable) {
            bool is_class = py::cast<bool>(builtins.attr("isinstance")(target, builtins.attr("type")));
            if (is_class) {
                return "class";
            }
            return "method";
        }

        std::string type_str = py::cast<std::string>(builtins.attr("type")(target).attr("__name__"));
        if (type_str == "module") {
            return "module";
        }

        return "property";
    } catch (...) {
    }
    return "unknown";
}

} // namespace rtpython
