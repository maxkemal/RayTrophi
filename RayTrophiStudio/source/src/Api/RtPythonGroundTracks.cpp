#include "Api/RtApiTerrain.h"
#include <pybind11/pybind11.h>
#include <string>

namespace py = pybind11;

void registerGroundTracksPython(py::module_& m) {
    auto jsonMod = py::module_::import("json");
    auto tracks = m.def_submodule("terrain_tracks", "Terrain ground track / mud rut field");

    tracks.def("get", [jsonMod]() {
        std::string body;
        const auto r = rtapi::getTerrainTracks(body);
        if (!r.ok) {
            throw std::runtime_error(r.error);
        }
        return jsonMod.attr("loads")(body);
    });

    tracks.def("set", [jsonMod](const py::object& params) {
        const std::string raw = jsonMod.attr("dumps")(params).cast<std::string>();
        std::string body;
        const auto r = rtapi::setTerrainTracks(raw, body);
        if (!r.ok) {
            throw std::runtime_error(r.error);
        }
        return jsonMod.attr("loads")(body);
    }, py::arg("params"));

    tracks.def("clear", [jsonMod]() {
        std::string body;
        const auto r = rtapi::clearTerrainTracks(body);
        if (!r.ok) {
            throw std::runtime_error(r.error);
        }
        return jsonMod.attr("loads")(body);
    });

    tracks.def("stats", [jsonMod]() {
        std::string body;
        const auto r = rtapi::statsTerrainTracks(body);
        if (!r.ok) {
            throw std::runtime_error(r.error);
        }
        return jsonMod.attr("loads")(body);
    });
}
