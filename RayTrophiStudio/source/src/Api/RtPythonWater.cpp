#include "RtPythonWater.h"

#include "Api/RtApiWater.h"
#include "json.hpp"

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

    water.def("wake_impulse", [](float x, float y, float z, float radiusMeters, float strength) {
        json out;
        return requireWater(
            rtapi::waterWakeImpulse(Vec3(x, y, z), radiusMeters, strength, out), out);
    }, py::arg("x"), py::arg("y"), py::arg("z"),
       py::arg("radius_meters") = 1.0f,
       py::arg("strength") = 0.5f,
       "Queue a dynamic wake ripple impulse for the GPU SWE water solver.");

    water.def("wave_probe", [](bool arm) {
        json out;
        json params = json::object();
        if (arm) params["arm"] = true;
        return requireWater(rtapi::waterWaveProbe(params, out), out);
    }, py::arg("arm") = false,
       "Arm (arm=True) or read the GPU wave-buffer probe: measured Hm0/sigma per "
       "cascade vs the spectrum, foam cover and a determinism hash. Needs the "
       "raster viewport to draw frames; poll until 'valid' and 'serial' == request.");

    water.def("shore_status", []() {
        json out;
        return requireWater(rtapi::waterShoreStatus(out), out);
    }, "Return active baked ShoreField status and pending wake/splash counts.");
}

} // namespace rtpy
