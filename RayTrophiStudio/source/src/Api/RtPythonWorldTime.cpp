#ifndef RT_PLAYER
#include "RtPythonWorldTime.h"
#include "Api/RtApiWorldTime.h"
#include <stdexcept>
namespace py=pybind11;
namespace rtpy {
void registerWorldTimeBindings(py::module_& time) {
    time.def("get",[](){
        nlohmann::json out;
        rtapi::worldTimeGet(out);
        return py::module_::import("json").attr("loads")(out.dump());
    });
    time.def("set",[](py::kwargs fields){
        auto json=py::module_::import("json");
        auto text=json.attr("dumps")(fields,py::arg("allow_nan")=false);
        nlohmann::json out;
        auto r=rtapi::worldTimeSet(nlohmann::json::parse(text.cast<std::string>()),out);
        if (!r.ok) throw std::runtime_error(r.error);
        return json.attr("loads")(out.dump());
    });
}
}
#endif
