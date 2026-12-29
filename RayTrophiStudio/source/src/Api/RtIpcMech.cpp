#include "RtIpcMech.h"

#include "Api/RtApiMech.h"

namespace {
using Json = nlohmann::json;

Json failure(const rtapi::Result &result) {
    return {{"__error", result.error}, {"code", result.error}};
}

bool requiresName(const Json &params, Json &output) {
    if (!params.is_object() || !params.contains("name") || !params["name"].is_string() ||
        params["name"].get<std::string>().empty()) {
        output = {{"__error", "name must be a non-empty string"}, {"code", "invalid_parameter"}};
        return false;
    }
    return true;
}

bool valid(const std::string &method, const Json &params, Json &output) {
    if (method == "mech.get_chase_camera") {
        return true;
    }
    if (method == "mech.set_chase_camera") {
        if (!params.is_object()) {
            output = {{"__error", "params must be an object"}, {"code", "invalid_parameter"}};
            return false;
        }
        if (params.contains("mode") && !params["mode"].is_string()) {
            output = {{"__error", "mode must be a string"}, {"code", "invalid_parameter"}};
            return false;
        }
        for (const char *k : {"distance", "height", "stiffness", "look_ahead",
                              "speed_pullback", "min_ground_clearance"}) {
            if (params.contains(k) && !params[k].is_number()) {
                output = {{"__error", std::string(k) + " must be a number"},
                          {"code", "invalid_parameter"}};
                return false;
            }
        }
        return true;
    }
    if (!requiresName(params, output)) {
        return false;
    }
    if (method == "mech.set_part" &&
        (!params.contains("part") || !params["part"].is_object() ||
         !params["part"].contains("id") || !params["part"]["id"].is_string() ||
         params["part"]["id"].get<std::string>().empty())) {
        output = {{"__error", "part must be an object with a non-empty id"},
                  {"code", "invalid_parameter"}};
        return false;
    }
    if ((method == "mech.set_channel" &&
         (!params.contains("channel") || !params["channel"].is_string() ||
          params["channel"].get<std::string>().empty() || !params.contains("value") ||
          !params["value"].is_number())) ||
        ((method == "mech.load" || method == "mech.save") &&
         (!params.contains("path") || !params["path"].is_string() ||
          params["path"].get<std::string>().empty())) ||
        (method == "mech.set_mode" && (!params.contains("mode") || !params["mode"].is_string() ||
                                       params["mode"].get<std::string>().empty()))) {
        output = {{"__error", "invalid mechanical rig parameter"}, {"code", "invalid_parameter"}};
        return false;
    }
    if (method == "mech.set_driver" &&
        ((params.contains("enabled") && !params["enabled"].is_boolean()) ||
         (params.contains("active") && !params["active"].is_boolean()))) {
        output = {{"__error", "enabled must be a boolean"}, {"code", "invalid_parameter"}};
        return false;
    }
    if (method == "mech.reset" &&
        ((params.contains("position") && (!params["position"].is_array() || params["position"].size() != 3)) ||
         (params.contains("yaw") && !params["yaw"].is_number()))) {
        output = {{"__error", "invalid reset parameter"}, {"code", "invalid_parameter"}};
        return false;
    }
    if (method == "mech.create" &&
        (!params.contains("definition") || !params["definition"].is_object())) {
        output = {{"__error", "definition must be an object"}, {"code", "invalid_parameter"}};
        return false;
    }
    return true;
}
} // namespace

bool dispatchMechIpc(const std::string &method, const nlohmann::json &params,
                     const RtIpcTemplateEnqueue &enqueue, nlohmann::json &output) {
    // Spelled out: the capability audit and descriptor generator read these comparisons.
    if (method == "mech.create" || method == "mech.get" || method == "mech.set_part" ||
        method == "mech.set_channel" || method == "mech.get_channels" ||
        method == "mech.state" || method == "mech.remove" || method == "mech.load" ||
        method == "mech.save" || method == "mech.set_mode" || method == "mech.set_driver" ||
        method == "mech.reset" || method == "mech.get_chase_camera" ||
        method == "mech.set_chase_camera") {
        if (!valid(method, params, output)) {
            return true;
        }
        output = enqueue([method, params](UIContext &) {
            nlohmann::json result;
            const auto operation = method.substr(5);
            const auto status = rtapi::mechCommand(operation, params, result);
            return status.ok ? result : failure(status);
        });
        return true;
    }
    return false;
}
