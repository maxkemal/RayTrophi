#include "RtPythonWear.h"

#include "RtIpcWear.h"
#include "RtPyCommon.h"

#include "Api/RtApiInternal.h"

namespace py = pybind11;

namespace rtpy {
namespace {

using json = nlohmann::json;

// Scripts already run on the main thread, so the queued part is called in place. Going through the
// same dispatcher keeps rt.wear and wear.* identical.
py::object call(const char* method, const json& params) {
    json out;
    if (!dispatchWearIpc(method, params, [](std::function<json(UIContext&)> work) {
            return rtapi::g_ctx ? work(*rtapi::g_ctx) : json{{"__error", "rtapi is not bound to a UIContext"}};
        }, out))
        throw std::runtime_error("wear tools are not available in this build");
    if (out.is_object() && out.contains("__error"))
        throw std::runtime_error(out["__error"].is_string() ? out["__error"].get<std::string>() : "wear failed");
    return py::module_::import("json").attr("loads")(out.dump());
}

} // namespace

void registerWearBindings(py::module_& module) {
    auto wear = module.def_submodule("wear", "Ages an object: chipped edges, dents, worn paint, rust, dirt and dust");
    wear.def("apply", [](const std::string& object, const py::kwargs& settings) {
        const std::string text = py::cast<std::string>(py::module_::import("json").attr("dumps")(settings));
        json params = json::parse(text, nullptr, false);
        if (!params.is_object()) throw std::runtime_error("wear.apply: settings must be plain values");
        params["object"] = object;
        return call("wear.apply", params);
    }, py::arg("object"), "Age an object, or change its wear. Settings: preset, amount, seed, edges, scratches, rust, dirt, dust, stains, "
       "chips, dents, relief, size, resolution, separate_layers, overwrite. What is left out keeps its last value.");
    wear.def("get", [](const std::string& object) { return call("wear.get", {{"object", object}}); }, py::arg("object"), "The wear of an object and its settings.");
    wear.def("clear", [](const std::string& object, bool overwrite) { return call("wear.clear", {{"object", object}, {"overwrite", overwrite}}); },
             py::arg("object"), py::arg("overwrite") = false, "Bring back the object as it was before it was worn.");
    wear.def("presets", []() { return call("wear.presets", json::object()); }, "Names of the presets, and the range of every setting.");
}

} // namespace rtpy
