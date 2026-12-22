#include "RtIpcMeshBoolean.h"

#include "Api/RtApiMeshBoolean.h"

namespace {

using json = nlohmann::json;

// Only text is accepted: reading another JSON type as a string would end the application.
bool readText(const json& params, const char* key, bool required, std::string& value, json& out) {
    if (!params.contains(key) || params[key].is_null()) {
        if (!required) return true;
        out = {{"__error", std::string("missing required parameter: ") + key}, {"code", "invalid_parameter"}, {"field", key}};
        return false;
    }
    if (!params[key].is_string()) {
        out = {{"__error", std::string(key) + ": expected text"}, {"code", "invalid_parameter"}, {"field", key}};
        return false;
    }
    value = params[key].get<std::string>();
    return true;
}

} // namespace

bool dispatchMeshBooleanIpc(const std::string& method, const nlohmann::json& params,
                            const RtIpcMeshBooleanEnqueue& enqueue, nlohmann::json& output) {
    if (method == "mesh.boolean") {
        rtapi::MeshBooleanRequest request;
        if (!readText(params, "target", true, request.target, output) || !readText(params, "cutter", true, request.cutter, output) ||
            !readText(params, "operation", false, request.operation, output) ||
            !readText(params, "cutter_after", false, request.cutter_after, output))
            return true;
        output = enqueue([request](UIContext&) {
            rtapi::MeshBooleanInfo info;
            if (const rtapi::Result r = rtapi::meshBoolean(request, info); !r.ok) return json{{"__error", r.error}, {"code", "boolean_failed"}};
            json out = {{"ok", true}, {"target", info.target}, {"cutter", info.cutter}, {"operation", info.operation},
                        {"cutter_after", info.cutter_after}, {"vertices", info.vertices}, {"triangles", info.triangles},
                        {"surfaces", info.surfaces}, {"volume_before", info.volume_before}, {"volume_after", info.volume_after},
                        {"milliseconds", info.milliseconds}};
            if (!info.warnings.empty()) out["warnings"] = info.warnings;
            return out;
        });
        return true;
    }
    return false;
}
