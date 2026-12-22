#include "RtPythonWater.h"

#include "Api/RtApiWater.h"
#include "json.hpp"

#include <pybind11/stl.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace rtpy {

namespace {

using json = nlohmann::json;

py::object jsonToPy(const json& value) {
    py::module_ jsonMod = py::module_::import("json");
    return jsonMod.attr("loads")(value.dump());
}

json pyToJson(const py::object& obj) {
    py::module_ jsonMod = py::module_::import("json");
    std::string dumped = jsonMod.attr("dumps")(obj).cast<std::string>();
    return json::parse(dumped);
}

py::object requireWater(const rtapi::Result& res, const json& out) {
    if (!res.ok) {
        throw std::runtime_error(res.error);
    }
    return jsonToPy(out);
}

} // namespace

void registerWaterBindings(py::module_& module) {
    auto water = module.def_submodule("water", "Water V4 unified ocean/lake/river/volume API");

    water.def("status", []() {
        json out;
        return requireWater(rtapi::waterStatus(out), out);
    }, "Return Water V4 status, time, layout version, and cascade configuration.");

    water.def("list", []() {
        json out;
        return requireWater(rtapi::waterList(out), out);
    }, "List all Water V4 bodies.");

    water.def("get", [](const py::object& params) {
        json out;
        return requireWater(rtapi::waterGet(pyToJson(params), out), out);
    }, py::arg("params"), "Get a single Water V4 body by id or name.");

    water.def("create", [](const py::object& spec) {
        json out;
        return requireWater(rtapi::waterCreate(pyToJson(spec), out), out);
    }, py::arg("spec"), "Create a Water V4 body (ocean, lake, river, or volume).");

    water.def("update", [](const py::object& params) {
        json out;
        return requireWater(rtapi::waterUpdate(pyToJson(params), out), out);
    }, py::arg("params"), "Update an existing Water V4 body.");

    water.def("remove", [](const py::object& params) {
        json out;
        return requireWater(rtapi::waterRemove(pyToJson(params), out), out);
    }, py::arg("params"), "Remove an existing Water V4 body.");

    water.def("set_preset", [](const py::object& params) {
        json out;
        return requireWater(rtapi::waterSetPreset(pyToJson(params), out), out);
    }, py::arg("params"), "Apply a preset to an existing Water V4 body.");

    water.def("set_cascade", [](const py::object& params) {
        json out;
        return requireWater(rtapi::waterSetCascade(pyToJson(params), out), out);
    }, py::arg("params"), "Configure Water V4 cascade LOD settings.");

    water.def("set_time", [](const py::object& params) {
        json out;
        return requireWater(rtapi::waterSetTime(pyToJson(params), out), out);
    }, py::arg("params"), "Set Water V4 double-precision time and time mode.");

    water.def("query", [](float x, float y, float z,
                          uint64_t expectedLayoutVersion,
                          bool includeWaves,
                          bool respectClipVolumes) {
        json out;
        return requireWater(
            rtapi::waterQuery(Vec3(x, y, z), expectedLayoutVersion,
                              includeWaves, respectClipVolumes, out),
            out);
    }, py::arg("x"), py::arg("y"), py::arg("z"),
       py::arg("expected_layout_version") = 0,
       py::arg("include_waves") = true,
       py::arg("respect_clip_volumes") = true,
       "Query water height, depth, normal, flow velocity, foam, and submersion.");

    water.def("cascade_info", [](float camX, float camY, float camZ) {
        json out;
        return requireWater(rtapi::waterCascadeInfo(Vec3(camX, camY, camZ), out), out);
    }, py::arg("camera_x") = 0.0f, py::arg("camera_y") = 0.0f, py::arg("camera_z") = 0.0f,
       "Return snapped cascade LOD slices, active/culled counts, and GPU body packing stats.");

    water.def("add_wake", [](const py::dict& params) {
        json out;
        return requireWater(rtapi::waterAddWake(pyToJson(params), out), out);
    }, py::arg("params"),
       "W4b: add a scripted body to the dynamic wave field {position [x, z], radius_m, depth_m, "
       "velocity [vx, vz], duration_s, ramp_s}; returns its id.");

    water.def("dynamic_status", [](const py::dict& params) {
        json out;
        return requireWater(rtapi::waterDynamicStatus(pyToJson(params), out), out);
    }, py::arg("params") = py::dict(),
       "W4b: dynamic wave field state; {arm: true} copies it back, {points: [[x, z]]} samples it.");

    water.def("wave_probe", [](bool arm, uint64_t id, const std::vector<std::vector<double>>& points) {
        json out;
        json params = json::object();
        if (arm) params["arm"] = true;
        if (id != 0) params["id"] = id;
        if (!points.empty()) params["points"] = points;
        return requireWater(rtapi::waterWaveProbe(params, out), out);
    }, py::arg("arm") = false, py::arg("id") = 0,
       py::arg("points") = std::vector<std::vector<double>>{},
       "Arm (arm=True, optional body id -> its wave set) or read the GPU wave-buffer "
       "probe: measured Hm0/sigma per cascade vs the spectrum, foam cover and a "
       "determinism hash; points=[[x, z], ...] also compares the CPU wave query with "
       "the GPU buffer there. Needs the raster viewport to draw frames; poll until "
       "'valid' and 'serial' == request.");

    water.def("query_batch", [](const std::vector<std::vector<double>>& points,
                                bool includeWaves, bool respectClipVolumes) {
        json out;
        json params = {{"points", points},
                       {"include_waves", includeWaves},
                       {"respect_clip_volumes", respectClipVolumes}};
        return requireWater(rtapi::waterQueryBatch(params, out), out);
    }, py::arg("points"), py::arg("include_waves") = true,
       py::arg("respect_clip_volumes") = true,
       "Query many [x, y, z] points against one wave-set snapshot; returns column "
       "arrays (height, wave_height, normal, foam, submerged, body_id, wave_set).");

    water.def("rt_status", []() {
        json out;
        return requireWater(rtapi::waterRtStatus(out), out);
    }, "W3a: the path tracer's ocean/lake grids (bodies, live waves, prepass and "
       "TLAS rebuild counters, last issue). Zero until Rendered mode drew water.");

    water.def("shore_status", [](py::object points) {
        json params = json::object();
        if (!points.is_none()) {
            json arr = json::array();
            for (py::handle p : points) {
                auto seq = py::reinterpret_borrow<py::sequence>(p);
                if (py::len(seq) != 2) throw py::value_error("points are (x, z) pairs");
                arr.push_back({seq[0].cast<float>(), seq[1].cast<float>()});
            }
            params["points"] = std::move(arr);
        }
        json out;
        return requireWater(rtapi::waterShoreStatus(params, out), out);
    }, py::arg("points") = py::none(),
       "W4a shore field baked from the scene (grid, bake stats, last issue); "
       "points=[(x, z), ...] also samples depth / signed distance / shore normal.");

    water.def("rebuild_shore", []() {
        json out;
        return requireWater(rtapi::waterRebuildShore(out), out);
    }, "Re-bake the shore field from the scene now and return water.shore_status.");

    water.def("river_flow", [](const py::dict& params) {
        json out;
        return requireWater(rtapi::waterRiverFlow(pyToJson(params), out), out);
    }, py::arg("params") = py::dict(),
       "W6a: river flow baked around bed and rocks; {id|name} = one river, {points: [[x, z]]} samples it.");

    water.def("river_edit", [](const py::dict& params) {
        json out;
        return requireWater(rtapi::waterRiverEdit(pyToJson(params), out), out);
    }, py::arg("params") = py::dict(),
       "W6d: edit a river point by point; {op: state|select|set|insert|append|remove|reverse, point, position, width, along}.");

    water.def("rebuild_river_flow", []() {
        json out;
        return requireWater(rtapi::waterRebuildRiverFlow(out), out);
    }, "Re-bake every river's flow from the scene now and return water.river_flow.");
}

} // namespace rtpy
