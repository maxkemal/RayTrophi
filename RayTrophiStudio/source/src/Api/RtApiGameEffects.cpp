#include "Api/RtApiGameEffects.h"

#include "Game/GameEffects.h"
#include "Game/TransientVfx.h"
#include "Game/GameEvents.h"
#include "Game/GameRuntime.h"
#include "RtApiInternal.h"
#ifndef RT_PLAYER
#include "ProjectManager.h"
#endif

#include <cmath>

namespace rtapi {

Result gameEffectsCommand(const std::string &operation, const nlohmann::json &config,
                          nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("game.effects config must be an object");
    }
    if (operation != "status" && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        std::string error;
        if (operation == "status") {
            output = Game::effectsStatus();
            output["authored"] = Game::authoredEffects();
            return Result::success();
        }
        if (operation == "preview" || operation == "stop_preview") {
            if (operation == "stop_preview") {
                Game::TransientVfx::stop(true);
            } else if (!config.contains("action")) {
                return Result::fail("vfx_preview_requires_action");
            } else if (!Game::TransientVfx::preview(config, error)) {
                return Result::fail(error);
            }
            output = Game::effectsStatus();
            return Result::success();
        }
        if (operation == "configure") {
#ifdef RT_PLAYER
            return Result::fail("authoring effect presets requires Studio");
#else
            if (Game::playtestActive()) {
                return Result::fail("stop Playtest before authoring effect presets");
            }
            const auto effects = config.find("effects");
            if (effects == config.end()) {
                return Result::fail("game.effects configure requires effects");
            }
            if (!Game::setAuthoredEffects(*effects, error)) {
                return Result::fail(error);
            }
            ProjectManager::getInstance().markModified();
            output = Game::effectsStatus();
            output["authored"] = Game::authoredEffects();
            return Result::success();
#endif
        }
        if (operation == "play") {
            const auto preset = config.find("preset");
            if (preset == config.end() || !preset->is_string()) {
                return Result::fail("game.effects play requires preset string");
            }
            Game::Event event;
            event.type = "effect.play";
            const auto vector = [&](const char *key, float out[3]) {
                const auto it = config.find(key);
                if (it == config.end()) {
                    return true;
                }
                if (!it->is_array() || it->size() != 3) {
                    return false;
                }
                for (int i = 0; i < 3; ++i) {
                    if (!(*it)[i].is_number() || !std::isfinite((*it)[i].get<double>())) {
                        return false;
                    }
                    out[i] = (*it)[i].get<float>();
                }
                return true;
            };
            if (!vector("position", event.position) || !vector("normal", event.normal)) {
                return Result::fail("game.effects play position/normal must be numeric [x,y,z]");
            }
            if (const auto target = config.find("target");
                target != config.end() && target->is_string()) {
                event.target = target->get<std::string>();
            }
            if (!Game::playEffect(g_ctx->scene, preset->get<std::string>(), event, error)) {
                return Result::fail(error);
            }
            output = Game::effectsStatus();
            return Result::success();
        }
        if (operation == "stop") {
            Game::stopAllEffectPulses(g_ctx->scene);
            output = Game::effectsStatus();
            return Result::success();
        }
        return Result::fail("Expected status, configure, play, stop, preview or stop_preview");
    } catch (const std::exception &e) {
        return Result::fail(std::string("game.effects: ") + e.what());
    }
}

} // namespace rtapi
