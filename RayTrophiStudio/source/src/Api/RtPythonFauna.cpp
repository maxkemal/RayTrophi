#ifndef RT_PLAYER
#include "RtPythonFauna.h"
#include "Api/RtApiFauna.h"
#include "Api/RtApiFaunaAuthor.h"
#include "../Fauna/BirdSceneFeed.h"
#include "../Fauna/FishSceneFeed.h"
#include <stdexcept>

namespace py = pybind11;
namespace rtpy {
namespace {
using Json = nlohmann::json;
Json arguments(const py::dict& fields) {
    auto text = py::module_::import("json").attr("dumps")(fields, py::arg("allow_nan") = false);
    return Json::parse(text.cast<std::string>());
}
py::object result(rtapi::Result r, const Json& out) {
    if (!r.ok) throw std::runtime_error(r.error);
    return py::module_::import("json").attr("loads")(out.dump());
}
}
void registerFaunaBindings(py::module_& fauna) {
    auto bindRead = [&](const char* name, rtapi::Result (*fn)(Json&)) {
        fauna.def(name, [fn]() { Json out; return result(fn(out), out); });
    };
    bindRead("species", rtapi::faunaSpecies);
    bindRead("get", rtapi::faunaGet);
    fauna.def("status", []() {
        Json out;
        return result(rtapi::faunaStatus(out), out);
    }, "Read drawing stats and models by species (state, error, LOD triangles, memory_bytes).");
    fauna.def("set", [](py::kwargs fields) {
        Json out;
        return result(rtapi::faunaSet(arguments(fields), out), out);
    }, "Patch scene fauna settings. fur_nearest limits raster fur to 0..512 animals (default 4).");
    fauna.def("sample", [](py::object at) {
        Json out;
        return result(rtapi::faunaSample(arguments(py::dict(py::arg("at") = at)), out), out);
    }, py::arg("at"));
    fauna.def("disturb", [](py::object at, py::object radius) {
        auto r = rtapi::faunaDisturb(arguments(py::dict(py::arg("at") = at, py::arg("radius") = radius)));
        if (!r.ok) throw std::runtime_error(r.error);
    }, py::arg("at"), py::arg("radius"));

    const auto bindCall = [](py::module_& where, const char* name, rtapi::Result (*fn)(const Json&, Json&)) {
        where.def(name, [fn](py::kwargs fields) { Json out; return result(fn(arguments(fields), out), out); });
    };
    auto behavior = fauna.def_submodule("behavior");
    bindCall(behavior, "probe", rtapi::faunaBehaviorProbe);
    bindCall(fauna, "habitat_tag", rtapi::faunaHabitatTag);
    auto habitatRegions = fauna.def_submodule("habitat_regions",
                                              "Per-species habitat spawn rules");
    habitatRegions.def("get", []() {
        Json out;
        return result(rtapi::faunaHabitatRegionsGet(out), out);
    });
    habitatRegions.def("set", [](py::kwargs fields) {
        Json out;
        return result(rtapi::faunaHabitatRegionsSet(arguments(fields), out), out);
    }, "Replace habitat rules. Pass regions={} to clear all rules.");
    bindCall(fauna, "species_set", rtapi::faunaSpeciesSet);
    bindCall(fauna, "species_remove", rtapi::faunaSpeciesRemove);
    bindCall(fauna, "reload", rtapi::faunaReload);
    auto author = fauna.def_submodule("author", "Creatures built from a recipe and a seed");
    bindCall(author, "families", rtapi::faunaAuthorFamilies);
    bindCall(author, "build", rtapi::faunaAuthorBuild);
    bindCall(author, "preview", rtapi::faunaAuthorPreview);
    bindCall(author, "save", rtapi::faunaAuthorSave);
    bindCall(author, "export", rtapi::faunaAuthorExport);
    bindCall(author, "add_character", rtapi::faunaAuthorAddCharacter);
    bindCall(author, "add_editable", rtapi::faunaAuthorAddEditable);
    bindCall(author, "capture_edits", rtapi::faunaAuthorCaptureEdits);
    bindCall(author, "apply_edits", rtapi::faunaAuthorApplyEdits);

    auto birds = fauna.def_submodule("birds");
    birds.def("get", []() { Json out; return result(Fauna::birdGet(out), out); });
    birds.def("status", []() { Json out; return result(Fauna::birdStatus(out), out); });
    birds.def("set", [](py::kwargs fields) {
        Json out;
        return result(Fauna::birdSet(arguments(fields), out), out);
    });
    birds.def("around", [](py::kwargs fields) {
        Json out;
        return result(Fauna::birdAround(arguments(fields), out), out);
    });
    auto fish = fauna.def_submodule("fish", "Fish in scene water volumes");
    fish.def("get", []() { Json out; return result(Fauna::fishGet(out), out); });
    fish.def("status", []() { Json out; return result(Fauna::fishStatus(out), out); });
    fish.def("set", [](py::kwargs fields) {
        Json out;
        return result(Fauna::fishSet(arguments(fields), out), out);
    });
    fish.def("around", [](py::kwargs fields) {
        Json out;
        return result(Fauna::fishAround(arguments(fields), out), out);
    });
    auto animals = fauna.def_submodule("animals", "Ground animals: settings, status, who is around");
    animals.def("get", []() { Json out; return result(rtapi::faunaAnimalsGet(out), out); });
    animals.def("status", []() { Json out; return result(rtapi::faunaAnimalsStatus(out), out); });
    animals.def("set", [](py::kwargs fields) {
        Json out;
        return result(rtapi::faunaAnimalsSet(arguments(fields), out), out);
    });
    animals.def("around", [](py::object at, py::object radius, py::object limit) {
        Json out;
        const auto p = arguments(py::dict(py::arg("at") = at, py::arg("radius") = radius,
                                          py::arg("limit") = limit));
        return result(rtapi::faunaAnimalsAround(p, out), out);
    }, py::arg("at"), py::arg("radius"), py::arg("limit") = 32);
    fauna.def("around", [](py::object at, py::object radius, py::object limit) {
        Json out;
        const auto p = arguments(py::dict(py::arg("at") = at, py::arg("radius") = radius,
                                          py::arg("limit") = limit));
        return result(rtapi::faunaAround(p, out), out);
    }, py::arg("at"), py::arg("radius"), py::arg("limit") = 32);
}
} // namespace rtpy
#endif // RT_PLAYER
