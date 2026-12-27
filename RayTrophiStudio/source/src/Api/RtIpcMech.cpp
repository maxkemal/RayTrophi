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
        method == "mech.save" || method == "mech.set_mode") {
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
