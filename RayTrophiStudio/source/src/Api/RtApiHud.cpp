#include "Api/RtApiHud.h"
#include "Game/GameBlackboard.h"
#include "Game/GameDesign.h"
#include "Game/GameDesignEditCommand.h"
#include "Game/HudCanvas.h"
#include "RtApiInternal.h"
#ifndef RT_PLAYER
#include "ProjectManager.h"
#endif
#include <cmath>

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
            const auto dimensions = config.find("canvas_size");
            const auto draft = config.find("widget");
            const auto time = config.find("message_time_s");
            if (dimensions == config.end()) {
                return draft == config.end() && time == config.end()
                    ? Result::success()
                    : Result::fail("HUD preview options require canvas_size");
            }
            if (!dimensions->is_array() || dimensions->size() != 2 ||
                !(*dimensions)[0].is_number() || !(*dimensions)[1].is_number()) {
                return Result::fail("hud.status canvas_size requires [width, height]");
            }
            float message_time_s = -1.0f;
            if (time != config.end()) {
                if (!time->is_number()) {
                    return Result::fail("message_time_s must be a number from 0 to 3");
                }
                message_time_s = time->get<float>();
                if (!std::isfinite(message_time_s) || message_time_s < 0 || message_time_s > 3) {
                    return Result::fail("message_time_s must be a number from 0 to 3");
                }
            }
            if (!hud.preview((*dimensions)[0].get<float>(), (*dimensions)[1].get<float>(),
                             draft == config.end() ? nullptr : &*draft,
                             output["preview"], error, message_time_s)) {
                return Result::fail(error);
            }
            return Result::success();
        }
        if (operation == "configure") {
            const auto spec = config.contains("widgets") ? config["widgets"] : config;
            const nlohmann::json before = Game::authoredHud();
            if (!Game::setAuthoredHud(spec, error)) {
                return Result::fail(error);
            }
            Game::recordHudEdit(g_history, "HUD: configure", before, Game::authoredHud());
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
            const nlohmann::json before = Game::authoredHud();
            if (!hud.setWidget(widget, error)) {
                return Result::fail(error);
            }
            (void)Game::setAuthoredHud(hud.toAuthoredJson(), error);
            Game::recordHudEdit(g_history,
                                "HUD: set widget " + widget.value("id", std::string()),
                                before, Game::authoredHud());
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
            const nlohmann::json before = Game::authoredHud();
            const bool removed = hud.removeWidget(config["id"].get_ref<const std::string &>());
            if (removed) {
                (void)Game::setAuthoredHud(hud.toAuthoredJson(), error);
                Game::recordHudEdit(g_history,
                                    "HUD: remove widget " + config["id"].get<std::string>(),
                                    before, Game::authoredHud());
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
            const nlohmann::json before = Game::authoredHud();
            (void)Game::setAuthoredHud(nlohmann::json(), error);
            Game::recordHudEdit(g_history, "HUD: clear", before, Game::authoredHud());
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
    if (!std::isfinite(duration_s)) {
        return Result::fail("hud.toast requires a finite duration_s");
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
