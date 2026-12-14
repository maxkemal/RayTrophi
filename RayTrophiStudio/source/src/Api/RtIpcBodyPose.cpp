#include "RtIpcBodyPose.h"
#include "Api/RtApiResult.h"
#include "Api/RtApiBodyPose.h"
#include "Api/RtApiExternalBody.h"
#include "Api/RtApiCharacter.h"
#include "Api/RtApiPlayerOperator.h"

using json = nlohmann::json;

bool dispatchBodyPoseIpc(const std::string &method, const json &params,
                         const RtIpcPaintWetEnqueue &enqueue, json &output) {
    if (method == "player.operator") {
        const std::string operation = params.value("operation", std::string("status"));
        const json config = params.value("config", json::object());
        output = enqueue([operation, config](UIContext&) {
            json value;
            const auto result = rtapi::playerOperator(operation, config, value);
            return result.ok ? value : json{{"__error", result.error}};
        });
        return true;
    }
    if (method == "anim.delete_character") {
        if (!params.contains("character") || !params["character"].is_string()) {
            output = {{"__error", "character must be a string"}};
            return true;
        }
        const auto character = params.at("character").get<std::string>();
        output = enqueue([character](UIContext&) {
            const auto result = rtapi::deleteCharacter(character);
            return result.ok ? json{{"ok", true}} : json{{"__error", result.error}};
        });
        return true;
    }
    if (method == "anim.set_external_pose") {
        const json request = {{"character", params.at("character")},
                              {"person_id", params.at("person_id")},
                              {"config", params.value("config", json::object())}};
        output = enqueue([request](UIContext&) {
            const auto result = rtapi::setExternalBodyPose(request);
            return result.ok ? json{{"ok", true}} : json{{"__error", result.error}};
        });
        return true;
    }
    if (method == "anim.external_poses") {
        output = enqueue([](UIContext&) {
            json value;
            const auto result = rtapi::getExternalBodyPoses(value);
            return result.ok ? value : json{{"__error", result.error}};
        });
        return true;
    }
    if (method == "anim.clear_external_pose") {
        const json request = {{"character", params.at("character")}};
        output = enqueue([request](UIContext&) {
            const auto result = rtapi::clearExternalBodyPose(request);
            return result.ok ? json{{"ok", true}} : json{{"__error", result.error}};
        });
        return true;
    }
    if (method == "input.set_body_poses") {
        const json packet = {{"t", params.at("t")}, {"persons", params.at("persons")}};
        output = enqueue([packet](UIContext &) {
            const auto result = rtapi::setBodyPoses(packet);
            return result.ok ? json{{"ok", true}} : json{{"__error", result.error}};
        });
        return true;
    }
    if (method == "input.body_poses") {
        output = enqueue([](UIContext &) {
            json value;
            const auto result = rtapi::getBodyPoses(value);
            return result.ok ? value : json{{"__error", result.error}};
        });
        return true;
    }
    if (method == "input.body_proxies") {
        output = enqueue([](UIContext &) {
            json value;
            const auto result = rtapi::getBodyProxies(value);
            return result.ok ? value : json{{"__error", result.error}};
        });
        return true;
    }
    if (method == "input.body_proxy_config") {
        const json config = params.value("config", json::object());
        if (!config.is_object()) {
            output = {{"__error", "config must be an object"}};
            return true;
        }
        output = enqueue([config](UIContext &) {
            json value;
            const auto result = rtapi::setBodyProxyConfig(config, value);
            return result.ok ? value : json{{"__error", result.error}};
        });
        return true;
    }
    if (method == "input.clear_body_poses") {
        output = enqueue([](UIContext &) {
            const auto result = rtapi::clearBodyPoses();
            return result.ok ? json{{"ok", true}} : json{{"__error", result.error}};
        });
        return true;
    }
    if (method == "perception.status") {
        output = enqueue([](UIContext &) {
            json value;
            const auto result = rtapi::getPerceptionStatus(value);
            return result.ok ? value : json{{"__error", result.error}};
        });
        return true;
    }
    if (method == "perception.set_streams") {
        const json config = params.contains("config") ? params.at("config") : params;
        if (!config.is_object()) {
            output = {{"__error", "config must be an object"}};
            return true;
        }
        output = enqueue([config](UIContext &) {
            json value;
            const auto result = rtapi::setPerceptionStreams(config, value);
            return result.ok ? value : json{{"__error", result.error}};
        });
        return true;
    }
    return false;
}
