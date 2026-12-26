#ifndef RT_PLAYER
#include "RtPythonEcosystem.h"
#include "Api/RtApiEcosystem.h"
#include <stdexcept>
namespace py=pybind11;
namespace rtpy {
void registerEcosystemBindings(py::module_& ecosystem) {
    using Json=nlohmann::json;
    auto bind=[&](const char* name,rtapi::Result (*call)(const Json&,Json&)) {
        ecosystem.def(name,[call](py::object group,py::object at,py::object species) {
            py::dict p;
            p["group_id"]=group;
            p["at"]=at;
            p["species"]=species;
            auto json=py::module_::import("json");
            auto text=json.attr("dumps")(p,py::arg("allow_nan")=false);
            Json out;
            auto r=call(Json::parse(text.cast<std::string>()),out);
            if (!r.ok) throw std::runtime_error(r.error);
            return json.attr("loads")(out.dump());
        },py::arg("group_id"),py::arg("at"),py::arg("species"));
    };
    bind("preview",rtapi::ecosystemPreview);
    bind("why",rtapi::ecosystemWhy);
    bind("apply",rtapi::ecosystemApply);
}
}
#endif
