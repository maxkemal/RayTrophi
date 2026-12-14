#include "Api/RtApiGameObjectives.h"

#include "Game/GameObjectives.h"
#include "Game/GameRuntime.h"
#include "RtApiInternal.h"

#ifndef RT_PLAYER
#include "Game/GameDesignEditCommand.h"
#include "Game/GameModule.h"
#include "ProjectManager.h"
#endif

#include <exception>
#include <string>

namespace rtapi {

namespace {

bool idFromConfig(const nlohmann::json &config, bool required, std::string &id,
                  std::string &error) {
    id.clear();
    const auto it = config.find("id");
    if (it == config.end() || it->is_null()) {
        if (required) {
            error = "game.objectives requires id string";
            return false;
        }
        return true;
    }
    if (!it->is_string() || it->get_ref<const std::string &>().empty()) {
        error = "game.objectives id must be a non-empty string";
        return false;
    }
    id = it->get<std::string>();
    return true;
}

} // namespace

Result gameObjectivesCommand(const std::string &operation, const nlohmann::json &config,
                             nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("game.objectives config must be an object");
    }
    if (operation != "status" && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        std::string error;
        std::string id;
        bool changed = false;
        if (operation == "status") {
            output = Game::objectivesStatus();
            return Result::success();
        }
        if (operation == "configure") {
#ifdef RT_PLAYER
            return Result::fail("Configure objectives in Studio and save the project");
#else
            if (Game::modulesSetupPending() || Game::playtestActive()) {
                return Result::fail("Finish opening the project or stop Playtest first");
            }
            // An empty object clears the document (the same as null).
            const nlohmann::json document = config.empty() ? nlohmann::json() : config;
            const nlohmann::json before = Game::objectivesAuthored();
            if (!Game::objectivesConfigure(document, error)) {
                return Result::fail(error);
            }
            const nlohmann::json after = Game::objectivesAuthored();
            if (before != after) {
                ProjectManager::getInstance().markModified();
                Game::recordDesignEdit(
                    g_history, "Objectives", before, after,
                    [](const nlohmann::json &state, std::string &message) {
                        if (Game::playtestActive()) {
                            message = "Stop Playtest before editing objectives";
                            return false;
                        }
                        if (!Game::objectivesConfigure(state, message)) {
                            return false;
                        }
                        ProjectManager::getInstance().markModified();
                        return true;
                    });
            }
            output = Game::objectivesStatus();
            return Result::success();
#endif
        }
        if (operation == "activate" || operation == "complete" || operation == "fail") {
            if (!idFromConfig(config, true, id, error)) {
                return Result::fail(error);
            }
            const bool ok = operation == "activate"   ? Game::objectiveActivate(id, changed, error)
                            : operation == "complete" ? Game::objectiveComplete(id, changed, error)
                                                      : Game::objectiveFail(id, changed, error);
            if (!ok) {
                return Result::fail(error);
            }
            output = Game::objectivesStatus();
            output["changed"] = changed;
            return Result::success();
        }
        if (operation == "progress") {
            if (!idFromConfig(config, true, id, error)) {
                return Result::fail(error);
            }
            int amount = 1;
            if (const auto it = config.find("amount"); it != config.end()) {
                if (!it->is_number_integer() || it->get<long long>() < 1 ||
                    it->get<long long>() > 1000000) {
                    return Result::fail("game.objectives amount must be an integer in [1, 1000000]");
                }
                amount = static_cast<int>(it->get<long long>());
            }
            if (!Game::objectiveProgress(id, amount, changed, error)) {
                return Result::fail(error);
            }
            output = Game::objectivesStatus();
            output["changed"] = changed;
            return Result::success();
        }
        if (operation == "reset") {
            if (!idFromConfig(config, false, id, error)) {
                return Result::fail(error);
            }
            if (!Game::objectiveReset(id, error)) {
                return Result::fail(error);
            }
            output = Game::objectivesStatus();
            return Result::success();
        }
        if (operation == "set_checkpoint") {
            if (!idFromConfig(config, true, id, error)) {
                return Result::fail(error);
            }
            if (!Game::checkpointSet(id, error)) {
                return Result::fail(error);
            }
            output = Game::objectivesStatus();
            return Result::success();
        }
        if (operation == "respawn") {
            if (!Game::checkpointRespawnPlayer(g_ctx->scene, error)) {
                return Result::fail(error);
            }
            output = Game::objectivesStatus();
            return Result::success();
        }
        return Result::fail("game.objectives operation must be status, configure, activate, "
                            "complete, fail, progress, reset, set_checkpoint or respawn");
    } catch (const std::exception &e) {
        return Result::fail(std::string("game.objectives: ") + e.what());
    }
}

} // namespace rtapi
