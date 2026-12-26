#include "RtPythonVegetation.h"

#include "Api/RtApiVegetation.h"
#include "Vegetation/VegetationAsset.h"
#include "RtPyCommon.h"

namespace py = pybind11;

namespace rtpy {
namespace {

using json = nlohmann::json;

py::object toPython(const json& value) { return py::module_::import("json").attr("loads")(value.dump()); }

json fromPython(const py::handle& value) {
    const std::string text = py::cast<std::string>(py::module_::import("json").attr("dumps")(value));
    return json::parse(text, nullptr, false);
}

Vec3 position(const py::object& value) { return value.is_none() ? Vec3(0.0f) : vec3FromPython(value); }

} // namespace

void registerVegetationBindings(py::module_& module) {
    auto vegetation = module.def_submodule("vegetation", "Plant generator and its library assets");
    vegetation.def("catalog_preferences", [](const py::dict& patch) {
        json out;
        requireResult(rtapi::vegetationCatalogPreferences(fromPython(patch), out));
        return toPython(out);
    }, py::arg("patch") = py::dict(), "Read or update this user's plant library preferences.");
    vegetation.def("species", [](const std::string& search, const std::string& category,
                                 const std::string& sort) {
        json out;
        requireResult(rtapi::vegetationSpecies(out, search, category, sort));
        return toPython(out);
    }, py::arg("search") = "", py::arg("category") = "all", py::arg("sort") = "catalog",
       "Search names and tags. Sort by catalog, name, height_asc or height_desc.");
    vegetation.def("parameters", [](const std::string& species) {
        json out;
        requireResult(rtapi::vegetationParameters(species, out));
        return toPython(out);
    }, py::arg("species"), "Every recipe parameter with its range or choices and the species default.");
    vegetation.def("repair", [](const std::string& asset, bool dryRun) {
        json out;
        requireResult(rtapi::vegetationRepair({{"asset", asset}, {"dry_run", dryRun}}, out));
        if (out.value("writes", 0) > 0) {
            requireResult(rtapi::vegetationPublish());
        }
        return toPython(out);
    }, py::arg("asset") = "", py::arg("dry_run") = false,
       "Back up recipes and restore missing files. Pass a generated stem to limit the scan.");
    vegetation.def("list", []() {
        json out;
        requireResult(rtapi::vegetationList(out));
        return toPython(out);
    }, "Generated plants in the library, newest first.");
    vegetation.def("recipe", [](const std::string& asset) {
        json out;
        requireResult(rtapi::vegetationRecipe(asset, out));
        return toPython(out);
    }, py::arg("asset"), "Stored recipe of a generated plant; its parameters can be passed to build().");
    vegetation.def("build", [](const std::string& species, const py::dict& parameters, const std::string& name,
                               bool overwrite, bool save, bool add_to_scene, const py::object& at,
                               const py::object& preview) {
        if (add_to_scene && !save) throw py::value_error("add_to_scene needs save=True");
        const Vec3 where = position(at);
        json request = {{"species", species}, {"name", name}, {"overwrite", overwrite}, {"save", save}};
        request["parameters"] = fromPython(parameters);
        if (!preview.is_none()) {
            request["preview"] = fromPython(preview);
        }
        json out;
        requireResult(rtapi::vegetationBuild(request, out));
        if (save) requireResult(rtapi::vegetationPublish());
        if (add_to_scene) {
            json scene;
            requireResult(rtapi::vegetationAddToScene(out["asset"].get<std::string>(), where, scene));
            out["objects"] = scene["objects"];
        }
        return toPython(out);
    }, py::arg("species"), py::arg("parameters") = py::dict(), py::arg("name") = "", py::arg("overwrite") = false,
       py::arg("save") = true, py::arg("add_to_scene") = false, py::arg("position") = py::none(),
       py::arg("preview") = py::none(),
       "Generate a plant. Use save=False, preview=dict(yaw=32, zoom=1) for jpeg_hex. "
       "preview=dict(impostor=True, atlas=True, mip=0) returns the 4 x 2 RGBA sheet in "
       "impostor.atlas. Integer mip 0..5 selects 160..5 px per view, also for single cards.");
    vegetation.def("path", [](const py::dict& request) {
        json out;
        requireResult(rtapi::vegetationPath(fromPython(request), out));
        return toPython(out);
    }, py::arg("request"), "Sample a world guide into a local ivy or hedge path.");
    vegetation.def("scene_get", [](const std::string& object) {
        json out;
        requireResult(rtapi::vegetationSceneGet(object, out));
        return toPython(out);
    }, py::arg("object") = "", "Read a plant recipe by object name or primary selection.");
    vegetation.def("presets", []() {
        json out;
        requireResult(rtapi::vegetationPresets(out));
        return toPython(out);
    }, "List local recipe names and the supported format and generator.");
    vegetation.def("save_preset", [](const std::string& preset, uint64_t revision) {
        json out;
        requireResult(rtapi::vegetationSavePreset({{"preset", preset}, {"revision", revision}}, out));
        return toPython(out);
    }, py::arg("preset"), py::arg("revision"), "Save the draft under a new name.");
    vegetation.def("load_preset", [](const std::string& preset, uint64_t revision) {
        json out;
        requireResult(rtapi::vegetationLoadPreset({{"preset", preset}, {"revision", revision}}, out));
        return toPython(out);
    }, py::arg("preset"), py::arg("revision"), "Replace the draft in one undoable step.");
    vegetation.def("draft", [](const py::dict& request) {
        json out;
        requireResult(rtapi::vegetationDraft(fromPython(request), out));
        return toPython(out);
    }, py::arg("request") = py::dict(),
       "Open Vegetation Studio with action=open. Read overrides with get. Use revision with set, reset, undo, redo, "
       "shuffle (seed only), mesh, scene, axes, branch, fan_out, focus or restore. "
       "Axes returns tree-local paths. Set accepts species and all overrides including branchSplines. "
       "Reset accepts an optional group from parameters.");
    vegetation.def("scatter", [](const py::dict& request) {
        json out;
        requireResult(rtapi::vegetationScatter(fromPython(request), out));
        return toPython(out);
    }, py::arg("request"),
       "Use populate_plan with group=terrain and rules, then populate_apply with expected=plan. "
       "Use distribution with group and source_id, then bind with expected=state and rules. "
       "Refill with expected=state replaces all terrain placements. "
       "Read, refresh or detach a plant. Use action='variants' with source_id, revision, "
       "count (2-4 including original), amount, shape and color (0-1) to split a source.");
    vegetation.def("scene_apply", [](const py::dict& request) {
        Vegetation::PreviewCache cache;
        json out;
        requireResult(rtapi::vegetationPrepareScene(fromPython(request), cache, out));
        requireResult(rtapi::vegetationCommitScene(cache, out));
        return toPython(out);
    }, py::arg("request"), "Create a plant or edit by object, source_id and revision.");
    vegetation.def("add_to_scene", [](const std::string& asset, const py::object& at) {
        json out;
        requireResult(rtapi::vegetationAddToScene(asset, position(at), out));
        return toPython(out);
    }, py::arg("asset"), py::arg("position") = py::none(), "Import a generated plant as a scene object.");
}

} // namespace rtpy
