#include "Api/RtApiHud.h"
#include "Game/GameBlackboard.h"
#include "Game/GameDesign.h"
#include "Game/HudCanvas.h"
#include "RtApiInternal.h"
#ifndef RT_PLAYER
#include "ProjectManager.h"
#endif

namespace rtapi {

Result hudCommand(const std::string &operation, const nlohmann::json &config,
                  nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    const bool read_only = (operation == "status");
    if (!read_only && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    if (!config.is_object()) {
        return Result::fail("hud config must be a JSON object");
    }
    try {
        std::string error;
        auto &hud = Game::hudCanvas();
        if (operation == "status") {
            output = hud.snapshot();
            return Result::success();
        }
        if (operation == "configure") {
            const auto spec = config.contains("widgets") ? config["widgets"] : config;
            if (!Game::setAuthoredHud(spec, error)) {
                return Result::fail(error);
            }
#ifndef RT_PLAYER
            ProjectManager::getInstance().markModified();
#endif
            output = hud.snapshot();
            return Result::success();
        }
        if (operation == "set_widget") {
            const auto widget = config.contains("widget") && config["widget"].is_object()
                ? config["widget"]
                : config;
            if (!hud.setWidget(widget, error)) {
                return Result::fail(error);
            }
            (void)Game::setAuthoredHud(hud.toAuthoredJson(), error);
#ifndef RT_PLAYER
            ProjectManager::getInstance().markModified();
#endif
            output = hud.snapshot();
            return Result::success();
        }
        if (operation == "remove_widget") {
            if (!config.contains("id") || !config["id"].is_string()) {
                return Result::fail("hud.remove_widget requires string id");
            }
            const bool removed = hud.removeWidget(config["id"].get_ref<const std::string &>());
            if (removed) {
                (void)Game::setAuthoredHud(hud.toAuthoredJson(), error);
#ifndef RT_PLAYER
                ProjectManager::getInstance().markModified();
#endif
            }
            output = nlohmann::json::object();
            output["removed"] = removed;
            output["count"] = hud.snapshot()["count"];
            return Result::success();
        }
        if (operation == "clear") {
            (void)Game::setAuthoredHud(nlohmann::json(), error);
#ifndef RT_PLAYER
            ProjectManager::getInstance().markModified();
#endif
            output = hud.snapshot();
            return Result::success();
        }
        return Result::fail("unknown hud operation: " + operation);
    } catch (const std::exception &ex) {
        return Result::fail(std::string("hud error: ") + ex.what());
    }
}

Result hudToast(const std::string &text, double duration_s, nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (text.empty()) {
        return Result::fail("hud.toast requires non-empty text");
    }
    std::string formatted;
    Game::blackboard().formatTemplate(text, formatted);
    Game::hudCanvas().pushToast(formatted, duration_s);
    std::string ignored;
    (void)Game::blackboard().set("scene", "hud.last_toast", formatted, ignored);
    (void)Game::blackboard().set("scene", "hud.last_toast_duration_s", duration_s, ignored);
    output = Game::hudCanvas().snapshot();
    output["formatted_text"] = formatted;
    return Result::success();
}

} // namespace rtapi
