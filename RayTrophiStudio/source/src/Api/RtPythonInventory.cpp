#ifndef RT_PLAYER
#include "RtPythonInventory.h"
#include "Api/RtApiInventory.h"
#include <stdexcept>
namespace py = pybind11;
namespace rtpy {
void registerInventoryBindings(py::module_ &inventory) {
    for (const char *method : {"get", "status", "configure", "load_definitions", "add", "remove",
                               "transfer", "pickup", "drop"}) {
        inventory.def(method, [method](py::kwargs fields) {
            auto json = py::module_::import("json");
            auto text = json.attr("dumps")(fields, py::arg("allow_nan") = false);
            auto request = nlohmann::json::parse(text.cast<std::string>());
            request["op"] = method;
            nlohmann::json out;
            const auto result = rtapi::inventory(request, out);
            if (!result.ok)
                throw std::runtime_error(result.error);
            return json.attr("loads")(out.dump());
        });
    }
}
} // namespace rtpy
#endif
