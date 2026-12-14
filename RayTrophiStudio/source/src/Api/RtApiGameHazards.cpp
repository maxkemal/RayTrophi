#include "Api/RtApiGameHazards.h"

#include "Game/GameDesignEditCommand.h"
#include "Game/GameHazards.h"
#include "ProjectManager.h"
#include "RtApiInternal.h"

#include <exception>
#include <string>

namespace rtapi {

Result gameHazardsCommand(const std::string &operation, const nlohmann::json &config,
                          nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("game.hazards config must be an object");
    }
    if (operation != "status" && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        std::string error;
        if (operation == "status") {
            output = Game::hazardsStatus();
            return Result::success();
        }
        if (operation == "set_enabled") {
            const auto id_it = config.find("id");
            if (id_it == config.end() || !id_it->is_string() ||
                id_it->get_ref<const std::string &>().empty()) {
                return Result::fail("game.hazards set_enabled requires non-empty id string");
            }
            const auto enabled_it = config.find("enabled");
            if (enabled_it == config.end() || !enabled_it->is_boolean()) {
                return Result::fail("game.hazards set_enabled requires boolean enabled");
            }
            if (!Game::hazardSetEnabled(id_it->get_ref<const std::string &>(),
                                        enabled_it->get<bool>(), error)) {
                return Result::fail(error);
            }
            output = Game::hazardsStatus();
            return Result::success();
        }
        if (operation == "get_authored") {
            output = {{"zones", Game::hazardsAuthored()}};
            return Result::success();
        }
        if (operation == "configure") {
            // Replaces all authored zones; one undo entry, same path as the panel editor.
            const auto zones_it = config.find("zones");
            if (zones_it == config.end() || !zones_it->is_array()) {
                return Result::fail("game.hazards configure requires a zones array");
            }
            const nlohmann::json before = Game::hazardsAuthored();
            if (!Game::setHazardsAuthored(*zones_it, error)) {
                return Result::fail(error);
            }
            const nlohmann::json after = Game::hazardsAuthored();
            Game::recordDesignEdit(g_history, "Hazards: configure", before, after,
                                   [](const nlohmann::json &state, std::string &err) {
                                       return Game::setHazardsAuthored(state, err);
                                   });
#ifndef RT_PLAYER
            ProjectManager::getInstance().markModified();
#endif
            output = Game::hazardsStatus();
            return Result::success();
        }
        if (operation == "reset") {
            Game::hazardsReset();
            output = Game::hazardsStatus();
            return Result::success();
        }
        return Result::fail("game.hazards operation must be status, get_authored, configure, set_enabled or reset");
    } catch (const std::exception &e) {
        return Result::fail(std::string("game.hazards: ") + e.what());
    }
}

} // namespace rtapi
