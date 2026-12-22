#include "RtPythonPropertyKeys.h"

#include "RtIpcPropertyKeys.h"
#include "RtPyCommon.h"

#include "Api/RtApiInternal.h"

namespace py = pybind11;

namespace rtpy {
namespace {

using json = nlohmann::json;

json fromPython(const py::handle& value) {
    const std::string text = py::cast<std::string>(py::module_::import("json").attr("dumps")(value));
    json parsed = json::parse(text, nullptr, false);
    if (parsed.is_discarded()) throw py::value_error("values must be finite numbers");
    return parsed;
}

// Scripts already run on the main thread, so the queued part is called in place.
// Going through the same dispatcher keeps rt.anim and anim.* identical.
py::object call(const char* method, const json& params) {
    json out;
    if (!dispatchPropertyKeysIpc(method, params, [](std::function<json(UIContext&)> work) {
            return rtapi::g_ctx ? work(*rtapi::g_ctx) : json{{"__error", "rtapi is not bound to a UIContext"}};
        }, out))
        throw std::runtime_error("property keys are not available in this build");
    if (out.is_object() && out.contains("__error"))
        throw std::runtime_error(out["__error"].is_string() ? out["__error"].get<std::string>() : "property key failed");
    return py::module_::import("json").attr("loads")(out.dump());
}

} // namespace

void registerPropertyKeyBindings(py::module_& anim) {
    anim.def("list_keyable", []() { return call("anim.list_keyable", json::object()); },
        "Targets and properties that material, world, terrain and water keys accept.");
    anim.def("insert_property_key", [](const std::string& kind, int frame, const std::string& target,
                                       const py::object& properties, const py::object& values,
                                       const std::string& material) {
        json params = {{"kind", kind}, {"frame", frame}, {"target", target},
                       {"properties", fromPython(properties)}, {"values", fromPython(values)}};
        if (!material.empty()) params["material"] = material;
        return call("anim.insert_property_key", params);
    }, py::arg("kind"), py::arg("frame"), py::arg("target") = "", py::arg("properties") = py::none(),
       py::arg("values") = py::none(), py::arg("material") = "",
       "Key the current state of a material, the world, a terrain or a V3 water surface; values override it.");
    anim.def("remove_property_key", [](const std::string& kind, int frame, const std::string& target,
                                       const py::object& properties) {
        return call("anim.remove_property_key", {{"kind", kind}, {"frame", frame}, {"target", target},
                                                 {"properties", fromPython(properties)}});
    }, py::arg("kind"), py::arg("frame"), py::arg("target") = "", py::arg("properties") = py::none(),
       "Remove one kind of data, or some of its properties, from the key at a frame.");
    anim.def("list_property_keys", [](const std::string& kind, const std::string& target) {
        return call("anim.list_property_keys", {{"kind", kind}, {"target", target}});
    }, py::arg("kind"), py::arg("target") = "", "Keys of one kind with their values; no target lists every track.");
}

} // namespace rtpy
