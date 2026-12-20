#include "Api/RtApiGameEffects.h"

#include "Game/GameEffects.h"
#include "../Game/VfxActors.h"
#include "../Game/VfxActorPlayback.h"
#include "Game/TransientVfx.h"
#include "../Game/VfxLaunch.h"
#include "Game/GameEvents.h"
#include "Game/GameRuntime.h"
#include "RtApiInternal.h"
#ifndef RT_PLAYER
#include "ProjectManager.h"
#include "Game/GameDesignEditCommand.h"
#include "SceneSelection.h"
#include "Api/RtApiCamera.h"
#include "Camera.h"
#include "VfxGasFrame.h"
#include "VfxGpuBake.h"
#include "VfxMatterCommand.h"
#include "VfxSolverFrame.h"
#include "../Game/VfxDependencies.h"
#include "VfxDomainCommand.inl"
#endif

#include <cmath>

namespace rtapi {
#include "VfxActorCommands.inl"

Result gameEffectsCommand(const std::string &operation, const nlohmann::json &config,
                          nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("game.effects config must be an object");
    }
    if (operation != "status" && operation != "library" && operation != "actor.list" &&
        operation != "actor.samples" &&
        operation != "solver_release" && operation.rfind("capture.", 0) != 0 &&
        operation != "matter_cancel" && operation != "stream_cancel" &&
        operation != "stream_status" && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        std::string error;
        if (operation.rfind("actor.", 0) == 0 || operation == "library.favorite") {
            return vfxActorCommand(operation, config, output);
        }
        if (operation.rfind("capture.", 0) == 0) {
#ifdef RT_PLAYER
            return Result::fail("vfx_capture_requires_studio");
#else
            if (operation == "capture.start" && renderJobActive()) {
                return Result::fail("Finish the render before capturing VFX.");
            }
            return domainfx::command(g_ctx->scene, operation, config, output);
#endif
        }
        if (operation == "library") {
            return readVfxLibrary(config, output);
        }
        if (operation == "asset_info" || operation == "asset_reload") {
            if (!Game::TransientVfx::assetCommand(operation, config, output, error)) {
                return Result::fail(error);
            }
            return Result::success();
        }
        if (operation == "matter_arm" || operation == "matter_finish" ||
            operation == "matter_cancel" || operation.rfind("stream_", 0) == 0) {
#ifdef RT_PLAYER
            return Result::fail("vfx_solver_requires_studio");
#else
            return vfxbake::matterCommand(g_ctx->scene, operation, config, output);
#endif
        }
        if (operation == "solver_bake") {
#ifdef RT_PLAYER
            return Result::fail("vfx_solver_requires_studio");
#else
            return vfxbake::command(g_ctx->scene, config, output);
#endif
        }
        if (operation == "solver_capture" || operation == "solver_read" ||
            operation == "solver_release") {
#ifdef RT_PLAYER
            return Result::fail("vfx_solver_requires_studio");
#else
            return vfxsolver::command(g_ctx->scene, operation, config, output);
#endif
        }
        if (operation == "gas_frame") {
#ifdef RT_PLAYER
            return Result::fail("vfx_gas_capture_requires_studio");
#else
            return readVfxGasFrame(g_ctx->scene, config, output);
#endif
        }
        if (operation == "status") {
            output = Game::effectsStatus();
            output["authored"] = Game::authoredEffects();
            return Result::success();
        }
        if (operation == "launch") {
            if (!Game::TransientVfx::launch(g_ctx->scene, config, error)) {
                return Result::fail(error);
            }
            output = Game::effectsStatus();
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
            const auto project = currentProjectPath();
            const auto folder = project.empty() ? std::filesystem::path{} :
                std::filesystem::absolute(AppRuntime::projectPathFromUtf8(project)).parent_path();
            Game::VfxDependencies::verify(*effects, folder);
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
        return Result::fail(
            "Expected status, library, library.favorite, actor.*, capture.start/status/cancel, "
            "configure, play, stop, preview, "
            "stop_preview, gas_frame, "
            "solver_capture, solver_read, solver_release, solver_bake, matter_arm, "
            "matter_finish, matter_cancel, stream_begin, stream_append, stream_status, "
            "stream_finish, stream_cancel, asset_info or asset_reload");
    } catch (const std::exception &e) {
        return Result::fail(std::string("game.effects: ") + e.what());
    }
}

} // namespace rtapi
