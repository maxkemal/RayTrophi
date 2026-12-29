#include "Api/RtApiAnimation.h"
#include "json.hpp"
#include <functional>
#include <string>

struct UIContext;
using RtIpcControlEnqueue = std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;

bool dispatchControlIpc(const std::string& method,
                        const nlohmann::json& params,
                        const RtIpcControlEnqueue& enqueue,
                        nlohmann::json& out) {
    using json = nlohmann::json;

    if (method == "control.list") {
        if (!params.contains("character") || !params["character"].is_string()) {
            out = {{"__error", "character must be a string"}, {"code", "invalid_parameter"}};
            return true;
        }
        const std::string character = params.at("character").get<std::string>();
        out = enqueue([character](UIContext&) {
            std::string body;
            const auto r = rtapi::listRigControlRig(character, body);
            return r.ok ? json::parse(body) : json{{"__error", r.error}, {"code", r.error}};
        });
        return true;
    }

    if (method == "control.get") {
        if (!params.contains("character") || !params["character"].is_string() ||
            !params.contains("control") || !params["control"].is_string()) {
            out = {{"__error", "character and control must be strings"},
                   {"code", "invalid_parameter"}};
            return true;
        }
        const std::string character = params.at("character").get<std::string>();
        const std::string control = params.at("control").get<std::string>();
        out = enqueue([character, control](UIContext&) {
            std::string body;
            const auto r = rtapi::getRigControl(character, control, body);
            return r.ok ? json::parse(body) : json{{"__error", r.error}, {"code", r.error}};
        });
        return true;
    }

    if (method == "control.set") {
        if (!params.contains("character") || !params["character"].is_string() ||
            !params.contains("control") || !params["control"].is_string() ||
            !params.contains("value") || !params["value"].is_object()) {
            out = {{"__error", "character, control and object value are required"},
                   {"code", "invalid_parameter"}};
            return true;
        }
        const std::string character = params.at("character").get<std::string>();
        const std::string control = params.at("control").get<std::string>();
        const std::string valueJson = params.at("value").dump();
        out = enqueue([character, control, valueJson](UIContext&) {
            std::string body;
            const auto r = rtapi::setRigControl(character, control, valueJson, body);
            return r.ok ? json::parse(body) : json{{"__error", r.error}, {"code", r.error}};
        });
        return true;
    }

    if (method == "control.select") {
        if (!params.contains("character") || !params["character"].is_string() ||
            !params.contains("control") || !params["control"].is_string()) {
            out = {{"__error", "character and control must be strings"},
                   {"code", "invalid_parameter"}};
            return true;
        }
        const std::string character = params.at("character").get<std::string>();
        const std::string control = params.at("control").get<std::string>();
        if (params.contains("add") && !params["add"].is_boolean()) {
            out = {{"__error", "add must be a boolean"}, {"code", "invalid_parameter"}};
            return true;
        }
        const bool add = params.value("add", false);
        out = enqueue([character, control, add](UIContext&) {
            std::string body;
            const auto r = rtapi::selectRigControl(character, control, add, body);
            return r.ok ? json::parse(body) : json{{"__error", r.error}, {"code", r.error}};
        });
        return true;
    }

    if (method == "control.reset") {
        if (!params.contains("character") || !params["character"].is_string() ||
            !params.contains("control") || !params["control"].is_string()) {
            out = {{"__error", "character and control must be strings"},
                   {"code", "invalid_parameter"}};
            return true;
        }
        const std::string character = params.at("character").get<std::string>();
        const std::string control = params.at("control").get<std::string>();
        out = enqueue([character, control](UIContext&) {
            std::string body;
            const auto r = rtapi::resetRigControl(character, control, body);
            return r.ok ? json::parse(body) : json{{"__error", r.error}, {"code", r.error}};
        });
        return true;
    }

    if (method == "control.mirror") {
        if (!params.contains("character") || !params["character"].is_string() ||
            !params.contains("control") || !params["control"].is_string()) {
            out = {{"__error", "character and control must be strings"},
                   {"code", "invalid_parameter"}};
            return true;
        }
        const std::string character = params.at("character").get<std::string>();
        const std::string control = params.at("control").get<std::string>();
        out = enqueue([character, control](UIContext&) {
            std::string body;
            const auto r = rtapi::mirrorRigControl(character, control, body);
            return r.ok ? json::parse(body) : json{{"__error", r.error}, {"code", r.error}};
        });
        return true;
    }

    if (method == "rig.set_studio_stage") {
        if (!params.contains("stage") || !params["stage"].is_string()) {
            out = {{"__error", "stage must be a string"}, {"code", "invalid_parameter"}};
            return true;
        }
        const std::string stage = params.at("stage").get<std::string>();
        if (params.contains("step") && !params["step"].is_string()) {
            out = {{"__error", "step must be a string"}, {"code", "invalid_parameter"}};
            return true;
        }
        const std::string step = params.value("step", std::string());
        out = enqueue([stage, step](UIContext&) {
            std::string body;
            const auto r = rtapi::setRigStudioStage(stage, step, body);
            return r.ok ? json::parse(body) : json{{"__error", r.error}, {"code", r.error}};
        });
        return true;
    }

    return false;
}
