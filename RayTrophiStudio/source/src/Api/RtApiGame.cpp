#include "Api/RtApiGame.h"
#include "Audio/AudioService.h"
#include "Camera.h"
#include "Core/PlayerThirdPersonController.h"
#include "Core/RuntimeFrameStep.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameModule.h"
#include "Game/GameRulesV2.h"
#include "Game/GameRuntime.h"
#include "Game/GameSession.h"
#include "Game/SurfaceQuery.h"
#include "RtApiInternal.h"
#include "Game/GameDesign.h"
#ifndef RT_PLAYER
#include "ProjectManager.h"
#include "Template/TemplateUiStateAdapter.h"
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
            {"paused", p.paused},
            {"ejected", p.ejected},
            {"step_pending", p.step_pending},
            {"steps_completed", p.steps_completed},
            {"mode", g_sim_timeline_mode ? "timeline" : "live"},
            {"seconds", p.active ? steadySeconds() - p.started_seconds : 0.0},
            {"particles", p.active ? "billboards" : "scene"},
            {"background", p.active && p.paused && !p.step_pending ? "sleeps" :
                (p.active || !g_sim_timeline_mode ? "steps" : "sleeps")},
            {"session_configured", Game::session().configured()},
            {"third_person_ready", AppRuntime::thirdPersonController().ready()},
            {"modules", modules}};
}
} // namespace

Result gamePlaytest(const std::string &operation, nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    const bool transport = operation == "pause" || operation == "resume" ||
        operation == "step" || operation == "eject" || operation == "possess";
    if (!transport && operation != "start" && operation != "stop" && operation != "status") {
        return Result::fail("operation must be start, stop, status, pause, resume, step, "
                            "eject or possess");
    }
    Game::PlaytestState &p = Game::playtest();
    if (operation != "status" && (renderJobActive() || rendering_in_progress.load())) {
        return Result::fail("scene is locked by the final render job");
    }
    if (transport) {
#ifdef RT_PLAYER
        return Result::fail("Playtest transport requires Studio");
#else
        if (!p.active) {
            return Result::fail("start Studio Playtest before using its transport");
        }
        if (g_ctx->scene.isSimulationBaking()) {
            return Result::fail("Playtest transport is unavailable during a simulation bake");
        }
        if (operation == "pause") {
            p.paused = true;
            Game::releaseStudioPlaytestInput(false);
        } else if (operation == "resume") {
            p.paused = false;
            p.step_pending = false;
            p.stepping_frame = false;
        } else if (operation == "step") {
            if (!p.paused || p.step_pending) {
                return Result::fail("step requires paused Playtest with no queued step");
            }
            p.step_pending = true;
        } else {
            if (!AppRuntime::thirdPersonController().ready()) {
                return Result::fail("Playtest has no third-person camera to hand off");
            }
            p.ejected = operation == "eject";
            Game::releaseStudioPlaytestInput(true);
        }
        g_ctx->start_render = true;
        output = playtestStatus();
        return Result::success();
#endif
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

Result gameInspectorWorkspace(const std::string& mode, nlohmann::json& output) {
#ifdef RT_PLAYER
    return Result::fail("Inspector workspaces require Studio");
#else
    if (!g_ctx || !g_ctx->scene_ui_ptr) {
        return notBound();
    }
    const int tab = raytrophi::templates::TemplateUiStateAdapter::workspaceTab(mode);
    if (tab < 0) {
        return Result::fail("unknown Inspector workspace: " + mode);
    }
    auto& ui = *g_ctx->scene_ui_ptr;
    ui.active_properties_tab = tab;
    ui.focus_properties_panel_next_frame = true;
    output = {{"workspace_mode", mode}, {"properties_tab", tab}};
    return Result::success();
#endif
}

namespace {
GameDebugOverlaySettings debugOverlaySettings;
}

GameDebugOverlaySettings gameDebugOverlaySettings() {
    return debugOverlaySettings;
}

Result gameDebugOverlay(const nlohmann::json& config, nlohmann::json& output) {
#ifdef RT_PLAYER
    return Result::fail("Playtest debug overlays require Studio");
#else
    if (!g_ctx) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("debug overlay config must be an object");
    }
    auto next = debugOverlaySettings;
    for (auto it = config.begin(); it != config.end(); ++it) {
        const auto& key = it.key();
        if (!it.value().is_boolean()) {
            return Result::fail("debug overlay setting must be boolean: " + key);
        }
        const bool value = it.value().get<bool>();
        if (key == "colliders") {
            next.colliders = value;
        } else if (key == "triggers") {
            next.triggers = value;
        } else if (key == "domains") {
            next.domains = value;
        } else {
            return Result::fail("unknown debug overlay setting: " + key);
        }
    }
    output = {{"colliders", next.colliders}, {"triggers", next.triggers},
              {"domains", next.domains}};
    debugOverlaySettings = next;
    return Result::success();
#endif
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
    if (Game::playtest().ejected) {
        return Result::fail("possess the Playtest character before injecting player input");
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

Result gameBlackboardCommand(const std::string &operation, const nlohmann::json &config,
                             nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    const bool read_only = (operation == "status" || operation == "get");
    if (!read_only && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    if (!config.is_object()) {
        return Result::fail("game.blackboard config must be an object");
    }
    try {
        std::string error;
        auto &bb = Game::blackboard();
        if (operation == "status") {
            const std::string scope = config.value("scope", std::string());
            output = bb.snapshot(scope);
            output["authored"] = Game::authoredVariables();
            return Result::success();
        }
        if (operation == "get") {
            const std::string scope = config.value("scope", std::string("scene"));
            if (!config.contains("name") || !config["name"].is_string()) {
                return Result::fail("blackboard get requires string name");
            }
            const auto &name = config["name"].get_ref<const std::string &>();
            const auto val = bb.get(scope, name);
            output = nlohmann::json::object();
            output["scope"] = scope;
            output["name"] = name;
            output["exists"] = val.has_value();
            output["value"] = val ? Game::Blackboard::valueToJson(*val) : nlohmann::json(nullptr);
            return Result::success();
        }
        if (operation == "set") {
            const std::string scope = config.value("scope", std::string("scene"));
            if (!config.contains("name") || !config["name"].is_string() ||
                !config.contains("value")) {
                return Result::fail("blackboard set requires name and value");
            }
            if (!bb.setJson(scope, config["name"].get_ref<const std::string &>(), config["value"],
                            error)) {
                return Result::fail(error);
            }
            output = bb.snapshot(scope);
            return Result::success();
        }
        if (operation == "add") {
            const std::string scope = config.value("scope", std::string("scene"));
            if (!config.contains("name") || !config["name"].is_string() ||
                !config.contains("delta") || !config["delta"].is_number()) {
                return Result::fail("blackboard add requires name and numeric delta");
            }
            if (!bb.add(scope, config["name"].get_ref<const std::string &>(),
                        config["delta"].get<double>(), error)) {
                return Result::fail(error);
            }
            output = bb.snapshot(scope);
            return Result::success();
        }
        if (operation == "toggle") {
            const std::string scope = config.value("scope", std::string("scene"));
            if (!config.contains("name") || !config["name"].is_string()) {
                return Result::fail("blackboard toggle requires name");
            }
            if (!bb.toggle(scope, config["name"].get_ref<const std::string &>(), error)) {
                return Result::fail(error);
            }
            output = bb.snapshot(scope);
            return Result::success();
        }
        if (operation == "remove") {
            const std::string scope = config.value("scope", std::string("scene"));
            if (!config.contains("name") || !config["name"].is_string()) {
                return Result::fail("blackboard remove requires name");
            }
            const bool removed = bb.remove(scope, config["name"].get_ref<const std::string &>());
            output = nlohmann::json::object();
            output["removed"] = removed;
            return Result::success();
        }
        if (operation == "clear") {
            const std::string scope = config.value("scope", std::string());
            if (scope.empty()) {
                bb.clearSceneAndEntities();
            } else if (scope == "all") {
                bb.clearAll();
            } else {
                bb.clearScope(scope);
            }
            output = bb.snapshot();
            return Result::success();
        }
        if (operation == "configure") {
            const auto vars = config.contains("variables") ? config["variables"] : config;
            if (!Game::setAuthoredVariables(vars, error)) {
                return Result::fail(error);
            }
#ifndef RT_PLAYER
            ProjectManager::getInstance().markModified();
#endif
            output = bb.snapshot();
            output["authored"] = Game::authoredVariables();
            return Result::success();
        }
        if (operation == "start_timer") {
            if (!config.contains("id") || !config["id"].is_string() ||
                !config.contains("duration_s") || !config["duration_s"].is_number()) {
                return Result::fail("blackboard start_timer requires id and duration_s");
            }
            if (!bb.startTimer(config["id"].get<std::string>(), config["duration_s"].get<double>(),
                               config.value("repeat", false),
                               config.value("event_type", std::string("timer.fired")),
                               config.value("target", std::string()), error)) {
                return Result::fail(error);
            }
            output = bb.snapshot();
            return Result::success();
        }
        if (operation == "stop_timer") {
            if (!config.contains("id") || !config["id"].is_string()) {
                return Result::fail("blackboard stop_timer requires id");
            }
            const bool stopped = bb.stopTimer(config["id"].get_ref<const std::string &>());
            output = nlohmann::json::object();
            output["stopped"] = stopped;
            return Result::success();
        }
        return Result::fail("unknown game.blackboard operation: " + operation);
    } catch (const std::exception &ex) {
        return Result::fail(std::string("game.blackboard error: ") + ex.what());
    }
}

Result gameComponentsCommand(const std::string &operation, const nlohmann::json &config,
                             nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    const bool read_only = (operation == "status" || operation == "get" ||
                            operation == "authored.status");
    if (!read_only && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    if (!config.is_object()) {
        return Result::fail("game.components config must be an object");
    }
    try {
        std::string error;
        auto &reg = Game::components();
        if (operation == "authored.status") {
            output = {{"entities", Game::authoredComponents()}};
            return Result::success();
        }
        if (operation == "authored.patch") {
#ifdef RT_PLAYER
            return Result::fail("authored component editing requires Studio");
#else
            if (Game::playtestActive()) {
                return Result::fail("stop Playtest before authoring components");
            }
            const auto delta = config.find("entities");
            if (delta == config.end() || !delta->is_object()) {
                return Result::fail("authored.patch requires an entities object");
            }
            if (!Game::patchAuthoredComponents(*delta, error, /*replace_existing=*/true)) {
                return Result::fail(error);
            }
            ProjectManager::getInstance().markModified();
            output = {{"entities", Game::authoredComponents()}};
            return Result::success();
#endif
        }
        if (operation == "status" || operation == "get") {
            const std::string entity = config.value("entity", std::string());
            output = reg.snapshot(entity);
            return Result::success();
        }
        if (operation == "configure") {
            const auto spec = config.contains("components") ? config["components"] : config;
            if (!Game::setAuthoredComponents(spec, error)) {
                return Result::fail(error);
            }
#ifndef RT_PLAYER
            ProjectManager::getInstance().markModified();
#endif
            output = reg.snapshot();
            return Result::success();
        }
        if (operation == "set") {
            if (!config.contains("entity") || !config["entity"].is_string() ||
                !config.contains("components") || !config["components"].is_object()) {
                return Result::fail("components set requires entity string and components object");
            }
            if (!reg.setEntity(config["entity"].get<std::string>(), config["components"], error)) {
                return Result::fail(error);
            }
            output = reg.snapshot(config["entity"].get_ref<const std::string &>());
            return Result::success();
        }
        if (operation == "remove") {
            if (!config.contains("entity") || !config["entity"].is_string()) {
                return Result::fail("components remove requires entity string");
            }
            const bool removed = reg.removeEntity(config["entity"].get_ref<const std::string &>());
            output = nlohmann::json::object();
            output["removed"] = removed;
            return Result::success();
        }
        if (operation == "clear") {
            (void)Game::setAuthoredComponents(nlohmann::json(), error);
#ifndef RT_PLAYER
            ProjectManager::getInstance().markModified();
#endif
            output = reg.snapshot();
            return Result::success();
        }
        if (operation == "damage") {
            if (!config.contains("entity") || !config["entity"].is_string() ||
                !config.contains("amount") || !config["amount"].is_number()) {
                return Result::fail("components damage requires entity and numeric amount");
            }
            std::vector<Game::Event> emitted;
            const double now = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count();
            if (!reg.applyDamage(config["entity"].get<std::string>(), config["amount"].get<float>(),
                                 now, emitted, error)) {
                return Result::fail(error);
            }
            for (auto &ev : emitted) {
                Game::postEvent(std::move(ev));
            }
            output = reg.snapshot(config["entity"].get_ref<const std::string &>());
            return Result::success();
        }
        if (operation == "heal") {
            if (!config.contains("entity") || !config["entity"].is_string() ||
                !config.contains("amount") || !config["amount"].is_number()) {
                return Result::fail("components heal requires entity and numeric amount");
            }
            if (!reg.heal(config["entity"].get<std::string>(), config["amount"].get<float>(),
                          error)) {
                return Result::fail(error);
            }
            output = reg.snapshot(config["entity"].get_ref<const std::string &>());
            return Result::success();
        }
        if (operation == "add_tag") {
            if (!config.contains("entity") || !config["entity"].is_string() ||
                !config.contains("tag") || !config["tag"].is_string()) {
                return Result::fail("components add_tag requires entity and tag");
            }
            if (!reg.addTag(config["entity"].get<std::string>(), config["tag"].get<std::string>(),
                            error)) {
                return Result::fail(error);
            }
            output = reg.snapshot(config["entity"].get_ref<const std::string &>());
            return Result::success();
        }
        if (operation == "remove_tag") {
            if (!config.contains("entity") || !config["entity"].is_string() ||
                !config.contains("tag") || !config["tag"].is_string()) {
                return Result::fail("components remove_tag requires entity and tag");
            }
            const bool removed =
                reg.removeTag(config["entity"].get_ref<const std::string &>(),
                              config["tag"].get_ref<const std::string &>());
            output = nlohmann::json::object();
            output["removed"] = removed;
            return Result::success();
        }
        return Result::fail("unknown game.components operation: " + operation);
    } catch (const std::exception &ex) {
        return Result::fail(std::string("game.components error: ") + ex.what());
    }
}

Result gameRulesV2Command(const std::string &operation, const nlohmann::json &config,
                          nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    const bool read_only = (operation == "status");
    if (!read_only && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    if (!config.is_object()) {
        return Result::fail("game.rules_v2 config must be an object");
    }
    try {
        std::string error;
        auto &r = Game::rulesV2();
        if (operation == "status") {
            output = r.snapshot();
            return Result::success();
        }
        if (operation == "configure") {
            if (!config.contains("rules") || !config["rules"].is_array()) {
                return Result::fail("game.rules_v2 configure requires a rules array");
            }
            if (!Game::setAuthoredRulesV2(config["rules"], error)) {
                return Result::fail(error);
            }
#ifndef RT_PLAYER
            ProjectManager::getInstance().markModified();
#endif
            output = r.snapshot();
            return Result::success();
        }
        if (operation == "clear") {
            (void)Game::setAuthoredRulesV2(nlohmann::json(), error);
#ifndef RT_PLAYER
            ProjectManager::getInstance().markModified();
#endif
            output = r.snapshot();
            return Result::success();
        }
        if (operation == "reset") {
            r.resetRuntime();
            output = r.snapshot();
            return Result::success();
        }
        return Result::fail("unknown game.rules_v2 operation: " + operation);
    } catch (const std::exception &ex) {
        return Result::fail(std::string("game.rules_v2 error: ") + ex.what());
    }
}

Result gameSurfaceQuery(const nlohmann::json &config, nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (!config.is_object()) {
        return Result::fail("game.surface_query requires a JSON object");
    }
    float x = 0.0f;
    float z = 0.0f;
    if (config.contains("position") && config["position"].is_array() &&
        config["position"].size() >= 3 && config["position"][0].is_number() &&
        config["position"][2].is_number()) {
        x = config["position"][0].get<float>();
        z = config["position"][2].get<float>();
    } else if (config.contains("x") && config.contains("z") && config["x"].is_number() &&
               config["z"].is_number()) {
        x = config["x"].get<float>();
        z = config["z"].get<float>();
    } else if (AppRuntime::thirdPersonController().ready()) {
        const Vec3 p = AppRuntime::thirdPersonController().position();
        x = p.x;
        z = p.z;
    } else if (g_ctx->scene.camera) {
        x = g_ctx->scene.camera->lookfrom.x;
        z = g_ctx->scene.camera->lookfrom.z;
    }
    const auto sample = Game::querySurface(g_ctx->scene, x, z);
    output = Game::surfaceSampleToJson(sample);
    output["x"] = x;
    output["z"] = z;
    return Result::success();
}

Result gameRuntimeTier(const nlohmann::json &config, nlohmann::json &output) {
    if (!config.is_object()) {
        return Result::fail("game.runtime_tier requires a JSON object");
    }
    if (config.contains("tier")) {
        if (!config["tier"].is_string()) {
            return Result::fail("tier must be a string (mobile_low_power|desktop_balanced|desktop_high)");
        }
        AppRuntime::RuntimeQualityTier parsed;
        if (!AppRuntime::parseQualityTier(config["tier"].get_ref<const std::string &>(), parsed)) {
            return Result::fail("unknown runtime quality tier: " + config["tier"].get<std::string>());
        }
        AppRuntime::setQualityTier(parsed);
    }
    output = AppRuntime::qualityTierProfileJson(AppRuntime::currentQualityTier());
    return Result::success();
}
} // namespace rtapi
