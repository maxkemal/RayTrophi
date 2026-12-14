#include "Api/RtApiGameDynamicTextures.h"

#include "Game/DynamicTextures.h"
#include "RtApiInternal.h"

#ifndef RT_PLAYER
#include "Game/GameDesignEditCommand.h"
#include "Game/GameModule.h"
#include "ProjectManager.h"
#endif

#include <exception>

namespace rtapi {

#ifndef RT_PLAYER
namespace {

bool applyDynamicTextures(const nlohmann::json &config, nlohmann::json &output,
                          std::string &error) {
    if (renderJobActive()) {
        error = "scene is locked by the final render job";
        return false;
    }
    if (Game::modulesSetupPending()) {
        error = "Finish opening the project before editing dynamic textures";
        return false;
    }
    return Game::dynamicTexturesCommand("configure", config, output, error);
}
} // namespace
#endif

Result gameDynamicTexturesCommand(const std::string &operation, const nlohmann::json &config,
                                  nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("game.dynamic_textures config must be an object");
    }
    try {
        std::string error;
#ifndef RT_PLAYER
        if (operation == "configure") {
            nlohmann::json before;
            const auto empty = nlohmann::json::object();
            if (!Game::dynamicTexturesCommand("get_authored", empty, before, error) ||
                !applyDynamicTextures(config, output, error)) {
                return Result::fail(error);
            }
            if (before != output) {
                ProjectManager::getInstance().markModified();
                Game::recordDesignEdit(
                    g_history, "Dynamic textures", before, output,
                    [](const nlohmann::json &state, std::string &message) {
                        nlohmann::json ignored;
                        if (!applyDynamicTextures(state, ignored, message)) {
                            return false;
                        }
                        ProjectManager::getInstance().markModified();
                        return true;
                    });
            }
            return Result::success();
        }
#endif
        if (!Game::dynamicTexturesCommand(operation, config, output, error)) {
            return Result::fail(error);
        }
        return Result::success();
    } catch (const std::exception &e) {
        return Result::fail(std::string("game.dynamic_textures: ") + e.what());
    }
}

} // namespace rtapi
