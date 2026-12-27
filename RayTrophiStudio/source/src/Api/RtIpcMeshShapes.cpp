#include "RtIpcMeshShapes.h"

#include "Api/RtApiMeshShapes.h"

#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace {
using nlohmann::json;

Vec3 readVec3(const json& value, const char* field, bool& ok) {
    if (!value.contains(field) || !value[field].is_array() || value[field].size() != 3) {
        ok = false;
        return Vec3(0.0f);
    }
    ok = value[field][0].is_number() && value[field][1].is_number() &&
         value[field][2].is_number();
    if (!ok) return Vec3(0.0f);
    return Vec3(value[field][0].get<float>(), value[field][1].get<float>(),
                value[field][2].get<float>());
}

json shapeInfoJson(const rtapi::MeshShapeInfo& info) {
    return { {"name", info.name}, {"kind", info.kind}, {"weight", info.weight},
             {"delta_count", info.delta_count}, {"joint", info.joint},
             {"axis", {info.axis.x, info.axis.y, info.axis.z}},
             {"start_degrees", info.start_degrees}, {"end_degrees", info.end_degrees} };
}
}

bool dispatchMeshShapesIpc(const std::string& method, const nlohmann::json& params,
                           nlohmann::json& out_result) {
    using nlohmann::json;
    if (method == "mesh.shapes.list") {
        const std::string object = params.value("object", "");
        std::vector<rtapi::MeshShapeInfo> shapes;
        const rtapi::Result result = rtapi::listMeshShapes(object, shapes);
        if (!result.ok) { out_result = {{"__error", result.error}}; return true; }
        json items = json::array();
        for (const auto& shape : shapes) items.push_back(shapeInfoJson(shape));
        out_result = {{"object", object}, {"shapes", std::move(items)}};
        return true;
    }
    if (method == "mesh.shapes.set_weight") {
        const std::string object = params.value("object", "");
        const std::string shape = params.value("shape", "");
        const float weight = params.value("weight", -1.0f);
        const rtapi::Result result = rtapi::setMeshShapeWeight(object, shape, weight);
        if (!result.ok) { out_result = {{"__error", result.error}}; return true; }
        out_result = {{"object", object}, {"shape", shape}, {"weight", weight}};
        return true;
    }
    if (method == "mesh.shapes.add") {
        const std::string object = params.value("object", "");
        const json spec = params.value("shape", json::object());
        if (!spec.is_object()) { out_result = {{"__error", "shape must be an object"}}; return true; }
        DNA::MeshShape shape;
        shape.name = spec.value("name", "");
        shape.kind = spec.value("kind", "expression");
        shape.weight = spec.value("weight", 0.0f);
        shape.joint = spec.value("joint", "");
        bool ok = true;
        if (spec.contains("axis")) shape.axis = readVec3(spec, "axis", ok);
        if (!ok) { out_result = {{"__error", "shape axis must be [x,y,z]"}}; return true; }
        shape.start_degrees = spec.value("start_degrees", 0.0f);
        shape.end_degrees = spec.value("end_degrees", 90.0f);
        if (spec.contains("deltas")) {
            if (!spec["deltas"].is_array()) { out_result = {{"__error", "shape deltas must be an array"}}; return true; }
            for (const auto& item : spec["deltas"]) {
                if (!item.is_object() || !item.contains("vertex") || !item["vertex"].is_number_unsigned() ||
                    item["vertex"] > UINT32_MAX) {
                    out_result = {{"__error", "each shape delta needs an unsigned vertex"}}; return true;
                }
                DNA::ShapeDelta delta;
                delta.vertex = item["vertex"].get<uint32_t>();
                if (item.contains("position")) delta.position = readVec3(item, "position", ok);
                if (!ok) { out_result = {{"__error", "shape delta position must be [x,y,z]"}}; return true; }
                if (item.contains("normal")) delta.normal = readVec3(item, "normal", ok);
                if (!ok) { out_result = {{"__error", "shape delta normal must be [x,y,z]"}}; return true; }
                shape.deltas.push_back(delta);
            }
        }
        std::size_t index = 0;
        const rtapi::Result result = rtapi::addMeshShape(object, shape, index);
        if (!result.ok) { out_result = {{"__error", result.error}}; return true; }
        out_result = {{"object", object}, {"index", index}, {"shape", shape.name}};
        return true;
    }
    return false;
}
