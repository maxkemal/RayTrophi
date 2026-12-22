#include "RtPythonModelGen.h"

#include "RtIpcModelGen.h"
#include "RtPyCommon.h"

#include "Api/RtApiInternal.h"

namespace py = pybind11;

namespace rtpy {
namespace {

using json = nlohmann::json;

py::object toPython(const json& value) { return py::module_::import("json").attr("loads")(value.dump()); }

json fromPython(const py::handle& value) {
    const std::string text = py::cast<std::string>(py::module_::import("json").attr("dumps")(value));
    return json::parse(text, nullptr, false);
}

// Scripts already run on the main thread, so the queued part is called in place. Going through the
// same dispatcher keeps rt.model and model.* identical.
py::object call(const char* method, const json& params) {
    json out;
    if (!dispatchModelGenIpc(method, params, [](std::function<json(UIContext&)> work) {
            return rtapi::g_ctx ? work(*rtapi::g_ctx) : json{{"__error", "rtapi is not bound to a UIContext"}};
        }, out))
        throw std::runtime_error("model tools are not available in this build");
    if (out.is_object() && out.contains("__error")) {
        throw std::runtime_error(out["__error"].is_string() ? out["__error"].get<std::string>() : "model failed");
    }
    return toPython(out);
}

} // namespace

void registerModelGenBindings(py::module_& module) {
    auto model = module.def_submodule("model", "Compiles a short text into one mesh object; help() describes the language");
    model.def("build", [](const std::string& source, const std::string& quality, const py::object& position,
                          bool dry_run, const py::object& view, bool overwrite) {
        return call("model.build", {{"source", source}, {"quality", quality}, {"position", fromPython(position)},
                                    {"dry_run", dry_run}, {"view", fromPython(view)}, {"overwrite", overwrite}});
    }, py::arg("source"), py::arg("quality") = "game", py::arg("position") = py::none(), py::arg("dry_run") = false,
       py::arg("view") = false, py::arg("overwrite") = false,
       "Build the text into an object with the model's name, replacing its previous version in one undo step.");
    model.def("patch", [](const std::string& name, const std::string& lines, const py::object& quality,
                          bool dry_run, const py::object& view, bool overwrite) {
        return call("model.patch", {{"name", name}, {"lines", lines}, {"quality", fromPython(quality)},
                                    {"dry_run", dry_run}, {"view", fromPython(view)}, {"overwrite", overwrite}});
    }, py::arg("name"), py::arg("lines"), py::arg("quality") = py::none(), py::arg("dry_run") = false,
       py::arg("view") = false, py::arg("overwrite") = false, "Change some lines of a model and rebuild it.");
    model.def("library", [](const std::string& search, const std::string& category, const std::string& name) {
        return call("model.library", {{"search", search}, {"category", category}, {"model", name}});
    }, py::arg("search") = "", py::arg("category") = "", py::arg("model") = "",
       "List ready-made models, or the settings of one.");
    model.def("add", [](const std::string& name, const py::object& set, const std::string& object, const std::string& quality,
                        const py::object& position, bool dry_run, const py::object& view) {
        return call("model.add", {{"model", name}, {"set", fromPython(set)}, {"name", object}, {"quality", quality},
                                  {"position", fromPython(position)}, {"dry_run", dry_run}, {"view", fromPython(view)}});
    }, py::arg("model"), py::arg("set") = py::none(), py::arg("name") = "", py::arg("quality") = "game",
       py::arg("position") = py::none(), py::arg("dry_run") = false, py::arg("view") = false,
       "Place a library model as a new object. Its base stands on the position.");
    model.def("set", [](const std::string& name, const py::object& set, const py::object& quality, bool dry_run, bool overwrite) {
        return call("model.set", {{"name", name}, {"set", fromPython(set)}, {"quality", fromPython(quality)},
                                  {"dry_run", dry_run}, {"overwrite", overwrite}});
    }, py::arg("name"), py::arg("set") = py::none(), py::arg("quality") = py::none(), py::arg("dry_run") = false,
       py::arg("overwrite") = false, "Change settings of a model in the scene and rebuild it.");
    model.def("save", [](const std::string& name, const std::string& id, const std::string& title, const std::string& about, bool overwrite) {
        return call("model.save", {{"name", name}, {"id", id}, {"title", title}, {"about", about}, {"overwrite", overwrite}});
    }, py::arg("name"), py::arg("id"), py::arg("title") = "", py::arg("about") = "", py::arg("overwrite") = false,
       "Keep a model of the scene in the library, under My Models.");
    model.def("inspect", [](const std::string& name, const std::string& part, bool source) {
        json params = {{"name", name}, {"source", source}};
        if (!part.empty()) params["part"] = part;
        return call("model.inspect", params);
    }, py::arg("name") = "", py::arg("part") = "", py::arg("source") = false,
       "Measurements of a model or one part. Without a name, lists the models.");
    model.def("view", [](const std::string& name, const py::object& views, int size, const std::string& path) {
        return call("model.view", {{"name", name}, {"views", fromPython(views)}, {"size", size}, {"path", path}});
    }, py::arg("name"), py::arg("views") = py::none(), py::arg("size") = 320, py::arg("path") = "",
       "Write a picture of the model with one colour per part.");
    model.def("help", [](const std::string& topic) {
        return call("model.help", {{"topic", topic}});
    }, py::arg("topic") = "", "The language on one page, or one operator.");
}

} // namespace rtpy
