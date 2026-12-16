#include "Api/RtApiHud.h"
#include "Game/GameBlackboard.h"
#include "Game/GameDesign.h"
#include "Game/GameDesignEditCommand.h"
#include "Game/GameModule.h"
#include "Game/GameRuntime.h"
#include "Game/HudBriefing.h"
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
            const auto margins = config.find("safe_insets");
            const auto page = config.find("menu_page");
            if (dimensions == config.end()) {
                return draft == config.end() && time == config.end() &&
                       margins == config.end() && page == config.end()
                    ? Result::success()
                    : Result::fail("HUD preview options require canvas_size");
            }
            if (!dimensions->is_array() || dimensions->size() != 2 ||
                !(*dimensions)[0].is_number() || !(*dimensions)[1].is_number()) {
                return Result::fail("hud.status canvas_size requires [width, height]");
            }
            const float width = (*dimensions)[0].get<float>();
            const float height = (*dimensions)[1].get<float>();
            std::array<float, 4> insets{};
            if (margins != config.end()) {
                if (!margins->is_array() || margins->size() != insets.size()) {
                    return Result::fail("safe_insets requires [left, top, right, bottom]");
                }
                for (std::size_t i = 0; i < insets.size(); ++i) {
                    if (!(*margins)[i].is_number()) {
                        return Result::fail("safe_insets requires nonnegative finite distances");
                    }
                    insets[i] = (*margins)[i].get<float>();
                    if (insets[i] < 0.0f || !std::isfinite(insets[i])) {
                        return Result::fail("safe_insets requires nonnegative finite distances");
                    }
                }
            }
            std::string preview_page;
            if (page != config.end()) {
                if (!page->is_string()) {
                    return Result::fail("menu_page must be gameplay, main, pause, settings or lost");
                }
                preview_page = page->get<std::string>();
                if (preview_page != "gameplay" && preview_page != "main" &&
                    preview_page != "pause" && preview_page != "settings" &&
                    preview_page != "lost") {
                    return Result::fail("menu_page must be gameplay, main, pause, settings or lost");
                }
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
            if (!hud.preview(width, height,
                             draft == config.end() ? nullptr : &*draft,
                             output["preview"], error, message_time_s, insets, preview_page)) {
                return Result::fail(error);
            }
            output["safe_rect"] = Game::HudCanvas::safeRect(width, height, insets);
            return Result::success();
        }
        if (operation == "briefing") {
            const std::string action = config.value("operation", std::string("start"));
            auto &briefing = Game::hudBriefing();
            if (action == "status") {
                output = briefing.status();
                return Result::success();
            }
            if (action == "advance") {
                briefing.advance();
            } else if (action == "skip") {
                briefing.skip();
            } else if (action == "stop") {
                briefing.stop();
            } else if (action == "start") {
                if (!briefing.start(config, error)) {
                    return Result::fail(error);
                }
            } else {
                return Result::fail("hud.briefing operation must be start, advance, skip, stop or status");
            }
            g_ctx->start_render = true;
            output = briefing.status();
            return Result::success();
        }
        if (operation == "menu") {
            if (config.size() != 1 || !config.contains("action") || !config["action"].is_string()) {
                return Result::fail("hud.menu requires an action string");
            }
            if (!hud.menuAction(config["action"].get_ref<const std::string &>(), error)) {
                return Result::fail(error);
            }
            g_ctx->start_render = true;
            output = hud.snapshot();
            return Result::success();
        }
        if (operation == "animate") {
            // Runtime animation only (pulse | flash | blink | enter | exit); never edits the
            // authored HUD, so no history entry and no project-modified flag.
            for (auto field = config.begin(); field != config.end(); ++field) {
                if (field.key() != "widget" && field.key() != "anim" &&
                    field.key() != "duration_s") {
                    return Result::fail("hud.animate unknown field: " + field.key());
                }
            }
            if (!config.contains("widget") || !config["widget"].is_string() ||
                !config.contains("anim") || !config["anim"].is_string()) {
                return Result::fail("hud.animate requires string widget and anim "
                                    "(pulse|flash|blink|enter|exit)");
            }
            double duration_s = 0.0;
            if (config.contains("duration_s")) {
                if (!config["duration_s"].is_number()) {
                    return Result::fail("hud.animate duration_s must be a number");
                }
                duration_s = config["duration_s"].get<double>();
            }
            if (!hud.animate(config["widget"].get_ref<const std::string &>(),
                             config["anim"].get_ref<const std::string &>(), duration_s,
                             error)) {
                return Result::fail(error);
            }
            output = hud.snapshot();
            return Result::success();
        }
        if (operation == "apply_template") {
#ifdef RT_PLAYER
            return Result::fail("HUD template authoring is available in Studio");
#else
            if (config.size() != 1 || !config.contains("template") ||
                config["template"] != "player_menu") {
                return Result::fail("hud.apply_template requires template player_menu");
            }
            if (!g_history || Game::playtestActive() || Game::modulesSetupPending()) {
                return Result::fail("finish loading and stop Playtest before adding a HUD template");
            }
            const auto before = Game::authoredHud();
            auto merged = hud.toAuthoredJson();
            for (auto &widget : Game::HudCanvas::playerMenuTemplate()) {
                merged.push_back(std::move(widget));
            }
            if (!Game::setAuthoredHud(merged, error)) {
                return Result::fail(error);
            }
            Game::recordHudEdit(g_history, "HUD: add player menu", before, Game::authoredHud());
            ProjectManager::getInstance().markModified();
            output = hud.snapshot();
            return Result::success();
#endif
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
