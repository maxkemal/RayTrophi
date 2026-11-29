#include "Api/RtApiGame.h"
#include "Audio/AudioService.h"
#include "Camera.h"
#include "Core/PlayerThirdPersonController.h"
#include "Game/GameModule.h"
#include "Game/GameRuntime.h"
#include "Game/GameSession.h"
#include "RtApiInternal.h"
#include "Game/GameDesign.h"
#ifndef RT_PLAYER
#include "ProjectManager.h"
#endif
#ifndef RT_PLAYER
#include "Core/StudioPlayPaint.h"
#endif
#include "UI/SimulationTransport.h"
#include "globals.h"
#include "scene_ui.h"

#include <chrono>

namespace rtapi {
Result gameSessionCommand(const std::string &operation, const nlohmann::json &config,
                          nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    const bool read_only = operation == "status" || operation == "controller.status" ||
                           operation == "interaction.status" || operation == "authored.status" ||
                           operation == "audio_cues.status";
    if (!read_only && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        if (operation == "audio_cues.status" || operation == "audio_cues.configure") {
            const bool configure = operation == "audio_cues.configure";
            if (!config.is_object() || (!configure && !config.empty()) ||
                (configure && (config.size() != 1 || !config.contains("cues")))) {
                return Result::fail(configure ? "audio_cues.configure takes only a cues array"
                                              : "audio_cues.status takes no settings");
            }
            if (configure) {
                if (Game::modulesSetupPending() || Game::playtestActive()) {
                    return Result::fail("finish loading and stop Playtest before authoring");
                }
                std::string error;
                if (!Game::setAuthoredAudioCues(g_ctx->scene, config.at("cues"), error)) {
                    return Result::fail(error);
                }
#ifndef RT_PLAYER
                ProjectManager::getInstance().markModified();
#endif
            }
            output = {{"cues", Game::authoredAudioCues()},
                      {"runtime", g_ctx->scene.audio
                          ? g_ctx->scene.audio->invoke("cue_status", nlohmann::json::object())
                          : nlohmann::json{{"ready", false}}}};
            return Result::success();
        }
        if (operation == "audio_cues.preview") {
            if (!config.is_object() || config.size() != 1 || !config.contains("id") ||
                !config.at("id").is_string()) {
                return Result::fail("audio_cues.preview takes only a cue id");
            }
            if (!g_ctx->scene.audio || !g_ctx->scene.camera) {
                return Result::fail("audio preview needs the scene listener");
            }
            const auto& listener = g_ctx->scene.camera->lookfrom;
            output = g_ctx->scene.audio->invoke("cue_play", {
                {"id", config.at("id")}, {"position", {listener.x, listener.y, listener.z}}
            });
            return output.value("played", false) ? Result::success()
                : Result::fail(output.value("reason", std::string("audio preview did not play")));
        }
        if (operation == "authored.status" || operation == "authored.configure" ||
            operation == "authored.clear") {
            if (!config.is_object() || (operation != "authored.configure" && !config.empty())) {
                return Result::fail("invalid authored game session request");
            }
            if (operation != "authored.status") {
                if (Game::modulesSetupPending() || Game::playtestActive()) {
                    return Result::fail("finish loading and stop Playtest before authoring");
                }
                std::string error;
                if (!Game::setAuthoredSession(g_ctx->scene,
                        operation == "authored.clear" ? nlohmann::json() : config, error)) {
                    return Result::fail(error);
                }
#ifndef RT_PLAYER
                ProjectManager::getInstance().markModified();
#endif
            }
            output = {{"config", Game::authoredSession()}};
            return Result::success();
        }
        if (operation == "interaction.use") {
            if (!config.is_object() || !config.empty()) {
                return Result::fail("interaction.use takes an empty settings object");
            }
#ifndef RT_PLAYER
            if (!Game::playtestActive()) {
                return Result::fail("start Studio Playtest before interacting");
            }
#endif
            if (!AppRuntime::thirdPersonController().requestInteraction()) {
                return Result::fail("the player interaction action is unavailable");
            }
            output = {{"queued", true}};
            return Result::success();
        }
        if (operation == "controller.status" || operation == "controller.configure") {
            if (operation == "controller.status" && !config.empty()) {
                return Result::fail("controller.status takes no settings");
            }
            std::string error;
            if (operation == "controller.configure" &&
                !Game::setAuthoredThirdPersonController(g_ctx->scene, config, error)) {
                return Result::fail(error);
            }
#ifndef RT_PLAYER
            if (operation == "controller.configure") {
                ProjectManager::getInstance().markModified();
            }
#endif
            output = {{"third_person_controller", Game::authoredThirdPersonController()}};
            return Result::success();
        }
        if (operation == "interaction.status" || operation == "interaction.configure") {
            if (!config.is_object() ||
                (operation == "interaction.status" && !config.empty())) {
                return Result::fail("interaction.status takes an empty settings object");
            }
            if (operation == "interaction.configure") {
                if (config.size() != 1 || !config.contains("targets")) {
                    return Result::fail("interaction.configure requires only a targets array");
                }
                if (Game::modulesSetupPending()) {
                    return Result::fail("wait for the project game design to finish loading");
                }
                std::string error;
                if (!Game::setAuthoredInteractionTargets(g_ctx->scene, config.at("targets"),
                                                         error)) {
                    return Result::fail(error);
                }
            }
            const auto& controller = AppRuntime::thirdPersonController();
            const auto& selected = controller.interactionTarget();
            nlohmann::json selection;
            if (selected) {
                selection = {
                    {"type", selected.kind},
                    {"index", selected.index},
                    {"position", {selected.position.x, selected.position.y, selected.position.z}}
                };
            }
            output = {{"targets", Game::authoredInteractionTargets()},
                      {"ready", controller.ready() && controller.config().reach_distance > 0.f},
                      {"selection", selection}};
            return Result::success();
        }
        if (!config.is_object() || (operation != "configure" && !config.empty())) {
            return Result::fail("session_config_only_allowed_for_configure");
        }
        std::string error;
        return Game::runtimeCommand(g_ctx->scene, operation, config, output, error)
                   ? Result::success()
                   : Result::fail(error);
    } catch (const std::exception &exception) {
        return Result::fail(std::string("invalid_session_request: ") + exception.what());
    }
}

Result postGameEvent(const nlohmann::json &event) {
    if (!g_ctx) {
        return notBound();
    }
    if (renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    std::string error;
    return Game::postExternalEvent(event, error) ? Result::success() : Result::fail(error);
}

Result getGameRules(nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    output = Game::session().snapshot()["rules"];
    return Result::success();
}

Result gameModules(nlohmann::json &output) {
    output = Game::registry().describe();
    return Result::success();
}

namespace {
double steadySeconds() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

nlohmann::json playtestStatus() {
    const Game::PlaytestState &p = Game::playtest();
    nlohmann::json modules = nlohmann::json::object();
    for (const auto &hooks : Game::registry().hooks()) {
        if (hooks.playtest_status) {
            modules[hooks.module] = hooks.playtest_status(g_ctx->scene);
        }
    }
    return {{"active", p.active},
            {"mode", g_sim_timeline_mode ? "timeline" : "live"},
            {"seconds", p.active ? steadySeconds() - p.started_seconds : 0.0},
            {"particles", p.active ? "billboards" : "scene"},
            {"background", p.active || !g_sim_timeline_mode ? "steps" : "sleeps"},
            {"session_configured", Game::session().configured()},
            {"third_person_ready", AppRuntime::thirdPersonController().ready()},
            {"modules", modules}};
}
} // namespace

Result gamePlaytest(const std::string &operation, nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (operation != "start" && operation != "stop" && operation != "status") {
        return Result::fail("operation must be start, stop or status");
    }
    Game::PlaytestState &p = Game::playtest();
    if (operation != "status" && (renderJobActive() || rendering_in_progress.load())) {
        return Result::fail("scene is locked by the final render job");
    }
    if (operation == "start" && !p.active) {
        for (const auto &hooks : Game::registry().hooks()) {
            std::string refusal;
            if (hooks.playtest_can_start && !hooks.playtest_can_start(refusal)) {
                return Result::fail(refusal);
            }
        }
#ifndef RT_PLAYER
        std::string controller_error;
        if (!Game::prepareStudioPlayer(g_ctx->scene, g_ctx->active_model_path, controller_error)) {
            return Result::fail(controller_error);
        }
        if (!Game::startAuthoredSession(g_ctx->scene, controller_error)) {
            Game::stopStudioPlayer(g_ctx->scene);
            return Result::fail(controller_error);
        }
#endif
        p = Game::PlaytestState{};
        p.previous_timeline_mode = g_sim_timeline_mode;
#ifndef RT_PLAYER
        if (AppRuntime::thirdPersonController().ready() && g_viewport_backend &&
            g_ctx->scene_ui_ptr && g_ctx->scene_ui_ptr->viewport_settings.shading_mode == 2) {
            g_ctx->scene_ui_ptr->viewport_settings.shading_mode = 1;
            p.restore_rendered_shading = true;
        }
#endif
        SimulationTransport::setTimelineMode(*g_ctx, false);
        for (const auto &hooks : Game::registry().hooks()) {
            if (hooks.playtest_start) {
                hooks.playtest_start(g_ctx->scene);
            }
        }
        p.started_seconds = steadySeconds();
        p.active = true;
        g_ctx->start_render = true;
    } else if (operation == "stop" && p.active) {
#ifndef RT_PLAYER
        Game::stopStudioPlayer(g_ctx->scene);
        Game::endAuthoredSession();
#endif
        for (const auto &hooks : Game::registry().hooks()) {
            if (hooks.playtest_stop) {
                hooks.playtest_stop(g_ctx->scene);
            }
        }
        SimulationTransport::setTimelineMode(*g_ctx, p.previous_timeline_mode);
        if (p.restore_rendered_shading && g_ctx->scene_ui_ptr &&
            g_ctx->scene_ui_ptr->viewport_settings.shading_mode == 1) {
            g_ctx->scene_ui_ptr->viewport_settings.shading_mode = 2;
        }
        p = Game::PlaytestState{};
        g_ctx->start_render = true;
    }
    output = playtestStatus();
    return Result::success();
}

Result gameInputInject(const nlohmann::json &config, nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("game.input_inject requires a JSON object");
    }
    auto &controller = AppRuntime::thirdPersonController();
    const bool status_only = config.empty() || config.value("status_only", false);
    if (status_only) {
        output = controller.virtualInputStatus();
        return Result::success();
    }
    if (renderJobActive() || rendering_in_progress.load()) {
        return Result::fail("scene is locked by the final render job");
    }
#ifndef RT_PLAYER
    if (!Game::playtestActive()) {
        return Result::fail("start Studio Playtest before injecting player input");
    }
#endif
    if (!controller.ready()) {
        return Result::fail("third-person player controller is not ready");
    }

    const bool clear = config.value("clear", false);
    if (clear) {
        controller.clearVirtualInput();
    }

    const bool has_command =
        config.contains("move") || config.contains("look_delta") ||
        config.contains("action") || config.contains("sprint") ||
        config.contains("interact") || config.contains("duration_s");
    if (!has_command) {
        output = controller.virtualInputStatus();
        return Result::success();
    }

    AppRuntime::VirtualInputCommand cmd;
    if (config.contains("move")) {
        const auto &move = config.at("move");
        if (!move.is_array() || move.size() != 2 ||
            !move[0].is_number() || !move[1].is_number()) {
            return Result::fail("move must be a 2-element number array [x, y]");
        }
        cmd.move_x = move[0].get<float>();
        cmd.move_y = move[1].get<float>();
    }
    if (config.contains("look_delta")) {
        const auto &look = config.at("look_delta");
        if (!look.is_array() || look.size() != 2 ||
            !look[0].is_number() || !look[1].is_number()) {
            return Result::fail("look_delta must be a 2-element number array [dx, dy]");
        }
        cmd.look_dx = look[0].get<float>();
        cmd.look_dy = look[1].get<float>();
    }
    if (config.contains("action")) {
        if (!config.at("action").is_string()) {
            return Result::fail("action must be a string");
        }
        const auto action = config.at("action").get<std::string>();
        if (action == "forward") {
            cmd.move_y = 1.0f;
        } else if (action == "back") {
            cmd.move_y = -1.0f;
        } else if (action == "left") {
            cmd.move_x = -1.0f;
        } else if (action == "right") {
            cmd.move_x = 1.0f;
        } else if (action == "sprint") {
            cmd.sprint = true;
        } else if (action == "interact") {
            cmd.interact = true;
        } else {
            return Result::fail("unknown action: " + action);
        }
    }
    if (config.contains("sprint")) {
        if (!config.at("sprint").is_boolean()) {
            return Result::fail("sprint must be a boolean");
        }
        cmd.sprint = config.at("sprint").get<bool>();
    }
    if (config.contains("interact")) {
        if (!config.at("interact").is_boolean()) {
            return Result::fail("interact must be a boolean");
        }
        cmd.interact = config.at("interact").get<bool>();
    }
    if (config.contains("duration_s")) {
        if (!config.at("duration_s").is_number()) {
            return Result::fail("duration_s must be a number");
        }
        cmd.duration_s = config.at("duration_s").get<float>();
    }

    const bool replace = config.value("replace", false);
    if (!controller.injectVirtualInput(cmd, replace)) {
        return Result::fail("virtual input queue is full or controller is unavailable");
    }
    output = controller.virtualInputStatus();
    return Result::success();
}
} // namespace rtapi
