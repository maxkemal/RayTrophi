#include "RtPythonWorldEntities.h"

#include "Api/RtApiWorldEntities.h"

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace rtpy {
namespace {

using json = nlohmann::json;

py::object call(rtapi::Result (*method)(const json&, json&), const py::dict& request) {
    const std::string text = py::cast<std::string>(py::module_::import("json").attr("dumps")(request));
    const json params = json::parse(text, nullptr, false);
    if (params.is_discarded()) throw std::runtime_error("arguments must be plain finite values");
    json out;
    if (const rtapi::Result r = method(params, out); !r.ok) throw std::runtime_error(r.error);
    return py::module_::import("json").attr("loads")(out.dump());
}

} // namespace

void registerWorldEntityBindings(py::module_& world) {
    world.def("spawn", [](const py::list& items) {
        py::dict request;
        request["items"] = items;
        return call(rtapi::worldSpawn, request);
    }, py::arg("items"), "Make objects while the world runs, all or none. Item: source, at, rotation_deg, scale, collision, rigid_body, key.");
    world.def("despawn", [](const py::object& handles, bool all) {
        py::dict request;
        if (!handles.is_none()) request["handles"] = handles;
        if (all) request["all"] = true;
        return call(rtapi::worldDespawn, request);
    }, py::arg("handles") = py::none(), py::arg("all") = false, "Remove spawned objects. Old handles are skipped.");
    world.def("spawned", []() {
        return call([](const json&, json& out) { return rtapi::worldSpawned(out); }, py::dict());
    }, "The living spawned objects and where each was born.");
    world.def("plants", [](const py::list& at, double radius, int limit, const py::object& group) {
        py::dict request;
        request["at"] = at;
        request["radius"] = radius;
        request["limit"] = limit;
        if (!group.is_none()) request["group"] = group;
        return call(rtapi::worldPlants, request);
    }, py::arg("at"), py::arg("radius"), py::arg("limit") = 32, py::arg("group") = py::none(),
       "The plants around a place, nearest first, with the key that record_change takes.");
    world.def("record_change", [](const py::dict& key, const std::string& kind, const py::object& restore_seconds) {
        py::dict request;
        request["key"] = key;
        request["kind"] = kind;
        if (!restore_seconds.is_none()) request["restore_seconds"] = restore_seconds;
        return call(rtapi::worldRecordChange, request);
    }, py::arg("key"), py::arg("kind"), py::arg("restore_seconds") = py::none(),
       "Remember that a generated thing was removed or depleted now, for a time or for good.");
    world.def("changes", [](const py::object& source) {
        py::dict request;
        if (!source.is_none()) request["source"] = source;
        return call(rtapi::worldChanges, request);
    }, py::arg("source") = py::none(), "The world clock and what happened to generated things.");
}

} // namespace rtpy
