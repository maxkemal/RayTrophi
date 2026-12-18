#include "Api/RtApiGameState.h"

#include "Game/GameDesignEditCommand.h"
#include "Game/GameStateMachine.h"
#include "ProjectManager.h"
#include "RtApiInternal.h"

#include <exception>
#include <string>

namespace rtapi {

Result gameStateCommand(const std::string &operation, const nlohmann::json &config,
                        nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("game.state config must be an object");
    }
    if (operation != "status" && operation != "get_authored" && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        std::string error;
        if (operation == "status") {
            output = Game::gameStateStatus();
            return Result::success();
        }
        if (operation == "get_authored") {
            output = {{"game_state", Game::gameStateAuthored()}};
            return Result::success();
        }
        if (operation == "configure") {
            // Same path as the panel editor: validated write, one undo entry.
            const auto it = config.find("game_state");
            if (it == config.end()) {
                return Result::fail("game.state configure requires game_state (object or null)");
            }
            const nlohmann::json before = Game::gameStateAuthored();
            if (!Game::setGameStateAuthored(*it, error)) {
                return Result::fail(error);
            }
            Game::recordDesignEdit(g_history, "Game State: configure", before,
                                   Game::gameStateAuthored(),
                                   [](const nlohmann::json &state, std::string &err) {
                                       return Game::setGameStateAuthored(
                                           state.empty() ? nlohmann::json(nullptr) : state, err);
                                   });
#ifndef RT_PLAYER
            ProjectManager::getInstance().markModified();
#endif
            output = Game::gameStateStatus();
            return Result::success();
        }
        bool ok = false;
        if (operation == "set") {
            const auto it = config.find("state");
            if (it == config.end() || !it->is_string() ||
                it->get_ref<const std::string &>().empty()) {
                return Result::fail("game.state set requires non-empty state string");
            }
            ok = Game::gameStateSet(it->get_ref<const std::string &>(), error);
        } else if (operation == "pause") {
            ok = Game::gameStatePause(error);
        } else if (operation == "resume") {
            ok = Game::gameStateResume(error);
        } else if (operation == "toggle_pause") {
            ok = Game::gameStateTogglePause(error);
        } else if (operation == "stop") {
            ok = Game::gameStateStop(error);
        } else if (operation == "restart") {
            ok = Game::gameStateRestart(error);
        } else if (operation == "win") {
            ok = Game::gameStateWin(error);
        } else if (operation == "lose") {
            const auto it = config.find("reason");
            if (it != config.end() && !it->is_string()) {
                return Result::fail("game.state lose reason must be a string");
            }
            ok = Game::gameStateLose(
                it == config.end() ? std::string{} : it->get<std::string>(), error);
        } else {
            return Result::fail("game.state operation must be status, get_authored, configure, "
                                "set, pause, resume, toggle_pause, stop, restart, win or lose");
        }
        if (!ok) {
            return Result::fail(error);
        }
        output = Game::gameStateStatus();
        return Result::success();
    } catch (const std::exception &e) {
        return Result::fail(std::string("game.state: ") + e.what());
    }
}

} // namespace rtapi
