#pragma once
#include "Api/RtApiMeshShapes.h"
#include "RtPyCommon.h"
namespace rtpy {
inline void registerMeshShapes(pybind11::module_& mesh) {
    namespace py = pybind11;
    py::module_ bindings = mesh.def_submodule("shapes", "Mesh morph and corrective shape channels");
    bindings.def("list", [](const std::string& name) {
        std::vector<rtapi::MeshShapeInfo> shapes;
        requireResult(rtapi::listMeshShapes(name, shapes));
        py::list result;
        for (const auto& shape : shapes) {
            py::dict item;
            item["name"] = shape.name;
            item["kind"] = shape.kind;
            item["weight"] = shape.weight;
            item["delta_count"] = shape.delta_count;
            item["joint"] = shape.joint;
            item["axis"] = py::make_tuple(shape.axis.x, shape.axis.y, shape.axis.z);
            item["start_degrees"] = shape.start_degrees;
            item["end_degrees"] = shape.end_degrees;
            result.append(item);
        }
        return result;
    }, py::arg("name"));
    bindings.def("set_weight", [](const std::string& name,
                                      const std::string& shape, float weight) {
        requireResult(rtapi::setMeshShapeWeight(name, shape, weight));
    }, py::arg("name"), py::arg("shape"), py::arg("weight"));
    bindings.def("add", [](const std::string& name, const py::dict& value) {
        DNA::MeshShape shape;
        if (!value.contains("name")) throw std::invalid_argument("shape.name is required");
        shape.name = py::cast<std::string>(value["name"]);
        if (value.contains("kind")) shape.kind = py::cast<std::string>(value["kind"]);
        if (value.contains("weight")) shape.weight = py::cast<float>(value["weight"]);
        if (value.contains("joint")) shape.joint = py::cast<std::string>(value["joint"]);
        if (value.contains("axis")) shape.axis = vec3FromPython(value["axis"]);
        if (value.contains("start_degrees")) shape.start_degrees = py::cast<float>(value["start_degrees"]);
        if (value.contains("end_degrees")) shape.end_degrees = py::cast<float>(value["end_degrees"]);
        if (value.contains("deltas")) {
            for (const auto& item : py::cast<py::list>(value["deltas"])) {
                const py::dict delta_value = py::cast<py::dict>(item);
                DNA::ShapeDelta delta;
                delta.vertex = py::cast<uint32_t>(delta_value["vertex"]);
                if (delta_value.contains("position")) delta.position = vec3FromPython(delta_value["position"]);
                if (delta_value.contains("normal")) delta.normal = vec3FromPython(delta_value["normal"]);
                shape.deltas.push_back(delta);
            }
        }
        std::size_t index = 0;
        requireResult(rtapi::addMeshShape(name, shape, index));
        return index;
    }, py::arg("name"), py::arg("shape"));
}
}
