#include "Api/RtApiGame.h"
#include "Audio/AudioService.h"
#include "Camera.h"
#include "Core/PlayerThirdPersonController.h"
#include "Core/RuntimeFrameStep.h"
#include "Game/GameBlackboard.h"
#include "Game/GameComponents.h"
#include "Game/GameModule.h"
#include "Game/GameNavigation.h"
#include "Game/GameNpc.h"
#include "Game/GameRl.h"
#include "Game/GameRulesV2.h"
#include "Game/GameRuntime.h"
#include "Game/GameScript.h"
#include "Game/GameSession.h"
#include "Game/PlaytestSnapshot.h"
#include "Game/SurfaceQuery.h"
#include "RtApiInternal.h"
#include "Game/GameDesign.h"
#include "Game/GameDesignEditCommand.h"
#ifndef RT_PLAYER
#include "../Physics/Jolt/JoltWorld.h"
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
            if (operation == "controller.configure") {
                // The authored document only reaches the live controller when it is
                // (re)prepared. Without this the Player answered OK and kept the
                // old movement until the next project open (which re-reads the file
                // and drops the change) - a configure that silently did nothing.
#ifdef RT_PLAYER
                if (AppRuntime::thirdPersonController().ready()) {
                    Game::loadPlayerController(g_ctx->active_model_path);
                    if (!Game::preparePlayerController(g_ctx->scene)) {
                        return Result::fail("controller config stored, but the live player could "
                                            "not be re-prepared with it");
                    }
                    output["applied"] = "live (player returned to spawn)";
                } else {
                    output["applied"] = "on next project open";
                }
#else
                output["applied"] = Game::playtestActive() ? "on next Playtest start"
                                                           : "on Playtest start";
#endif
            }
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

Result setGameModuleEnabled(const std::string &module, bool enabled, nlohmann::json &output) {
    if (module.empty()) {
        return Result::fail("module is required");
    }
    std::string error;
    if (!Game::registry().setModuleEnabled(module, enabled, error)) {
        return Result::fail(error);
    }
    output = Game::registry().describe();
    return Result::success();
}

Result gamePlayerCamera(const std::string &operation, const nlohmann::json &config,
                        nlohmann::json &output) {
    const std::string op = operation.empty() ? "status" : operation;
    if (op == "set") {
        if (!config.is_object() || !config.contains("mode") || !config.at("mode").is_string()) {
            return Result::fail("game.player_camera set requires string config.mode");
        }
        std::string error;
        if (!Game::setAuthoredPlayerCameraMode(config.at("mode").get<std::string>(), error)) {
            return Result::fail(error);
        }
    } else if (op != "status") {
        return Result::fail("unknown game.player_camera operation: " + op);
    }
    output = {{"mode", Game::authoredPlayerCameraMode()},
              {"resolved_mode", Game::resolvedPlayerCameraMode()},
              {"third_person_enabled", AppRuntime::thirdPersonController().config().enabled}};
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
        if (!Game::registry().isModuleEnabled(hooks.module)) {
            continue;
        }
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
            {"snapshot", Game::playtestSnapshot().status()},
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
            if (!Game::registry().isModuleEnabled(hooks.module)) {
                continue;
            }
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
        // Stop returns the authored scene to this exact state (Unity behaviour).
        Game::playtestSnapshot().capture(g_ctx->scene);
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
            if (!Game::registry().isModuleEnabled(hooks.module)) {
                continue;
            }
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
            if (!Game::registry().isModuleEnabled(hooks.module)) {
                continue;
            }
            if (hooks.playtest_stop) {
                hooks.playtest_stop(g_ctx->scene);
            }
        }
        Game::restoreRuntimeEntities(g_ctx->scene);
#ifndef RT_PLAYER
        // After the spawned/despawned entities are undone: put every remaining object,
        // light, field, climate, joint and game-state value back to its Play-time value.
        Game::playtestSnapshot().restore(g_ctx->scene);
#endif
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

#ifndef RT_PLAYER
Result colliderDebugSnapshot(const SceneData& scene, const std::string& name,
                             nlohmann::json& output) {
    for (const auto& body : scene.rigid_bodies) {
        if (!body.enabled || body.kind != RayTrophiSim::BodyKind::Rigid ||
            body.source_name != name) {
            continue;
        }
        using RayTrophiSim::JoltIntegration::JoltColliderGeometry;
        JoltColliderGeometry geometry;
        const auto* world = scene.rigid_body_system ? scene.rigid_body_system->sharedWorld()
                                                   : nullptr;
        const bool live = world && body.created &&
            world->getBodyColliderGeometry(body.handle, JoltColliderGeometry::maxDebugTriangles,
                                           geometry);
        auto triangles = nlohmann::json::array();
        for (const auto& triangle : geometry.triangles) {
            triangles.push_back({
                {triangle[0].x, triangle[0].y, triangle[0].z},
                {triangle[1].x, triangle[1].y, triangle[1].z},
                {triangle[2].x, triangle[2].y, triangle[2].z},
            });
        }
        output = {{"object", name}, {"state", live ? "live" : "pending"},
                  {"triangles", std::move(triangles)}, {"truncated", geometry.truncated}};
        if (live) {
            output["shape"] = std::string(geometry.shape);
        }
        return Result::success();
    }
    return Result::fail("enabled rigid collider not found: " + name);
}
#endif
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
    if (const auto object = config.find("collider_object"); object != config.end()) {
        if (config.size() != 1 || !object->is_string() ||
            object->get_ref<const std::string&>().empty()) {
            return Result::fail("debug overlay collider_object requires one nonempty object name");
        }
        return colliderDebugSnapshot(g_ctx->scene, object->get_ref<const std::string&>(), output);
    }
    if (const auto object = config.find("path_object"); object != config.end()) {
        if (config.size() != 1 || !object->is_string() ||
            object->get_ref<const std::string&>().empty()) {
            return Result::fail("debug overlay path_object requires one nonempty object name");
        }
        const auto& name = object->get_ref<const std::string&>();
        const auto* mover = Game::components().findMoverPath(g_ctx->scene, name);
        if (!mover) {
            return Result::fail("enabled mover path not found: " + name);
        }
        auto points = nlohmann::json::array();
        for (const Vec3& point : mover->targets) {
            points.push_back({point.x, point.y, point.z});
        }
        output = {{"object", name}, {"points", std::move(points)}, {"active", mover->active},
                  {"segment_index", mover->segment_index}, {"direction", mover->direction},
                  {"loop", mover->loop}, {"ping_pong", mover->ping_pong}};
        return Result::success();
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
        } else if (key == "paths") {
            next.paths = value;
        } else {
            return Result::fail("unknown debug overlay setting: " + key);
        }
    }
    output = {{"colliders", next.colliders}, {"triggers", next.triggers},
              {"domains", next.domains}, {"paths", next.paths}};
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
        } else if (action == "jump") {
            // One-shot, not a held command: consumed by the next character step
            if (!controller.requestJump()) {
                return Result::fail("jump needs a ready player and jump_speed > 0");
            }
            output = controller.virtualInputStatus();
            return Result::success();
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
            const nlohmann::json before = Game::authoredVariables();
            if (!Game::setAuthoredVariables(vars, error)) {
                return Result::fail(error);
            }
            Game::recordVariablesEdit(g_history, "Variables: configure", before,
                                      Game::authoredVariables());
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
            const nlohmann::json before = Game::authoredComponents();
            if (!Game::patchAuthoredComponents(*delta, error, /*replace_existing=*/true)) {
                return Result::fail(error);
            }
            Game::recordComponentsEdit(g_history, "Components: authored patch", before,
                                       Game::authoredComponents());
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
            const nlohmann::json before = Game::authoredComponents();
            if (!Game::setAuthoredComponents(spec, error)) {
                return Result::fail(error);
            }
            Game::recordComponentsEdit(g_history, "Components: configure", before,
                                       Game::authoredComponents());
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
            const nlohmann::json before = Game::authoredComponents();
            (void)Game::setAuthoredComponents(nlohmann::json(), error);
            Game::recordComponentsEdit(g_history, "Components: clear", before,
                                       Game::authoredComponents());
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
            const nlohmann::json before = Game::authoredRulesV2();
            if (!Game::setAuthoredRulesV2(config["rules"], error)) {
                return Result::fail(error);
            }
            Game::recordRulesV2Edit(g_history, "Rules: configure", before,
                                    Game::authoredRulesV2());
#ifndef RT_PLAYER
            ProjectManager::getInstance().markModified();
#endif
            output = r.snapshot();
            return Result::success();
        }
        if (operation == "clear") {
            const nlohmann::json before = Game::authoredRulesV2();
            (void)Game::setAuthoredRulesV2(nlohmann::json(), error);
            Game::recordRulesV2Edit(g_history, "Rules: clear", before, Game::authoredRulesV2());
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

Result gameNavigationCommand(const std::string &operation, const nlohmann::json &config,
                             nlohmann::json &output) {
    if (!g_ctx) {
        return Result::fail("Scene context is not bound");
    }
    if (!config.is_object()) {
        return Result::fail("game.navigation config must be a JSON object");
    }
    auto parseVec3 = [](const nlohmann::json &arr, Vec3 &out) -> bool {
        if (!arr.is_array() || arr.size() != 3 || !arr[0].is_number() ||
            !arr[1].is_number() || !arr[2].is_number()) {
            return false;
        }
        out = Vec3(arr[0].get<float>(), arr[1].get<float>(), arr[2].get<float>());
        return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z);
    };
    if (operation == "status" || operation.empty()) {
        output = Game::navigation().statusJson();
        return Result::success();
    }
    if (operation == "clear") {
        Game::navigation().clear();
        output = Game::navigation().statusJson();
        return Result::success();
    }
    if (operation == "bake") {
        Game::NavGridConfig cfg;
        if (config.contains("cell_size") && config["cell_size"].is_number()) {
            cfg.cell_size = config["cell_size"].get<float>();
        }
        if (config.contains("agent_radius") && config["agent_radius"].is_number()) {
            cfg.agent_radius = config["agent_radius"].get<float>();
        }
        if (config.contains("agent_height") && config["agent_height"].is_number()) {
            cfg.agent_height = config["agent_height"].get<float>();
        }
        if (config.contains("max_step_height") && config["max_step_height"].is_number()) {
            cfg.max_step_height = config["max_step_height"].get<float>();
        }
        if (config.contains("max_slope_deg") && config["max_slope_deg"].is_number()) {
            cfg.max_slope_deg = config["max_slope_deg"].get<float>();
        }
        if (config.contains("bounds_min")) {
            parseVec3(config["bounds_min"], cfg.bounds_min);
        }
        if (config.contains("bounds_max")) {
            parseVec3(config["bounds_max"], cfg.bounds_max);
        }
        if (config.contains("ignore_entities") && config["ignore_entities"].is_array()) {
            for (const auto &item : config["ignore_entities"]) {
                if (item.is_string()) {
                    cfg.ignore_entities.push_back(item.get<std::string>());
                }
            }
        }
        std::string error;
        if (!Game::navigation().bake(g_ctx->scene, cfg, error)) {
            return Result::fail(error);
        }
        output = Game::navigation().statusJson();
        return Result::success();
    }
    if (operation == "find_path") {
        Vec3 start, goal;
        if (!config.contains("start") || !parseVec3(config["start"], start) ||
            !config.contains("goal") || !parseVec3(config["goal"], goal)) {
            return Result::fail("find_path requires numeric [x,y,z] start and goal");
        }
        std::vector<Vec3> path;
        std::string error;
        if (!Game::navigation().findPath(start, goal, path, error)) {
            return Result::fail(error);
        }
        nlohmann::json pts = nlohmann::json::array();
        for (const auto &p : path) {
            pts.push_back(nlohmann::json::array({p.x, p.y, p.z}));
        }
        output = nlohmann::json{{"found", true}, {"count", pts.size()}, {"path", std::move(pts)}};
        return Result::success();
    }
    if (operation == "sample") {
        float x = 0.0f;
        float z = 0.0f;
        if (config.contains("position") && config["position"].is_array() &&
            config["position"].size() >= 3 && config["position"][0].is_number() &&
            config["position"][2].is_number()) {
            x = config["position"][0].get<float>();
            z = config["position"][2].get<float>();
        } else if (config.contains("x") && config.contains("z") &&
                   config["x"].is_number() && config["z"].is_number()) {
            x = config["x"].get<float>();
            z = config["z"].get<float>();
        } else {
            return Result::fail("sample requires position [x,y,z] or numeric x and z");
        }
        float y = 0.0f;
        const bool walkable = Game::navigation().sampleHeight(x, z, y);
        output = nlohmann::json{{"walkable", walkable}, {"x", x}, {"y", y}, {"z", z}};
        return Result::success();
    }
    return Result::fail("unknown game.navigation operation: " + operation);
}

Result gameNpcCommand(const std::string &operation, const nlohmann::json &config,
                      nlohmann::json &output) {
    if (!g_ctx) {
        return Result::fail("Scene context is not bound");
    }
    if (!config.is_object()) {
        return Result::fail("game.npc config must be a JSON object");
    }
    if (operation == "status" || operation.empty()) {
        const std::string filter =
            (config.contains("entity") && config["entity"].is_string())
                ? config["entity"].get<std::string>()
                : std::string();
        output = Game::npcStatusJson(filter);
        return Result::success();
    }
    if (!config.contains("entity") || !config["entity"].is_string() ||
        config["entity"].get<std::string>().empty()) {
        return Result::fail("game.npc requires non-empty string entity");
    }
    const std::string entity = config["entity"].get<std::string>();
    std::string error;
    if (operation == "set_goal") {
        if (!config.contains("goal") || !config["goal"].is_array() ||
            config["goal"].size() != 3 || !config["goal"][0].is_number() ||
            !config["goal"][1].is_number() || !config["goal"][2].is_number()) {
            return Result::fail("set_goal requires numeric [x,y,z] goal");
        }
        const Vec3 goal(config["goal"][0].get<float>(),
                        config["goal"][1].get<float>(),
                        config["goal"][2].get<float>());
        if (!Game::setNpcGoal(entity, goal, error)) {
            return Result::fail(error);
        }
        output = Game::npcStatusJson(entity);
        return Result::success();
    }
    if (operation == "clear_goal") {
        if (!Game::clearNpcGoal(entity, error)) {
            return Result::fail(error);
        }
        output = Game::npcStatusJson(entity);
        return Result::success();
    }
    if (operation == "set_state") {
        if (!config.contains("state") || !config["state"].is_string()) {
            return Result::fail("set_state requires string state");
        }
        if (!Game::setNpcState(entity, config["state"].get<std::string>(), error)) {
            return Result::fail(error);
        }
        output = Game::npcStatusJson(entity);
        return Result::success();
    }
    if (operation == "set_waypoints") {
        if (!config.contains("waypoints") || !config["waypoints"].is_array()) {
            return Result::fail("set_waypoints requires array waypoints");
        }
        std::vector<Vec3> pts;
        for (const auto &pt : config["waypoints"]) {
            if (!pt.is_array() || pt.size() != 3 || !pt[0].is_number() ||
                !pt[1].is_number() || !pt[2].is_number()) {
                return Result::fail("each waypoint must be numeric [x,y,z]");
            }
            pts.emplace_back(pt[0].get<float>(), pt[1].get<float>(), pt[2].get<float>());
        }
        const bool loop = config.value("loop_patrol", true);
        if (!Game::setNpcWaypoints(entity, pts, loop, error)) {
            return Result::fail(error);
        }
        output = Game::npcStatusJson(entity);
        return Result::success();
    }
    return Result::fail("unknown game.npc operation: " + operation);
}

Result gameRlCommand(const std::string &operation, const nlohmann::json &config,
                     nlohmann::json &output) {
    if (!g_ctx) {
        return Result::fail("Scene context is not bound");
    }
    if (!config.is_object()) {
        return Result::fail("game.rl config must be a JSON object");
    }
    if (operation == "status" || operation.empty()) {
        output = Game::rl().statusJson();
        return Result::success();
    }
    std::string error;
    if (operation == "reset") {
        if (!Game::rl().resetEpisode(g_ctx->scene, config, output, error)) {
            return Result::fail(error);
        }
        return Result::success();
    }
    if (operation == "step") {
        if (!Game::rl().stepEpisode(g_ctx->scene, config, output, error)) {
            return Result::fail(error);
        }
        return Result::success();
    }
    if (operation == "observe") {
        if (!Game::rl().observeEpisode(g_ctx->scene, config, output, error)) {
            return Result::fail(error);
        }
        return Result::success();
    }
    if (operation == "attach_policy") {
        if (!config.contains("entity") || !config["entity"].is_string() ||
            !config.contains("policy") || !config["policy"].is_object()) {
            return Result::fail("attach_policy requires string entity and object policy");
        }
        if (!Game::rl().attachPolicy(config["entity"].get<std::string>(), config["policy"], error)) {
            return Result::fail(error);
        }
        output = Game::rl().statusJson();
        return Result::success();
    }
    if (operation == "detach_policy") {
        if (!config.contains("entity") || !config["entity"].is_string()) {
            return Result::fail("detach_policy requires string entity");
        }
        Game::rl().detachPolicy(config["entity"].get<std::string>());
        output = Game::rl().statusJson();
        return Result::success();
    }
    return Result::fail("unknown game.rl operation: " + operation);
}

Result gameScriptCommand(const std::string &operation, const nlohmann::json &config,
                         nlohmann::json &output) {
    if (!config.is_object()) {
        return Result::fail("game.script config must be a JSON object");
    }
    if (operation == "status" || operation.empty()) {
        output = Game::script().statusJson();
        return Result::success();
    }
    if (operation == "clear") {
        Game::script().clear();
        output = Game::script().statusJson();
        return Result::success();
    }
    if (operation == "set_enabled") {
        Game::script().setEnabled(config.value("enabled", true));
        output = Game::script().statusJson();
        return Result::success();
    }
    std::string error;
    if (operation == "load") {
        if (!config.contains("source") || !config["source"].is_string()) {
            return Result::fail("game.script load requires string source");
        }
        if (!Game::script().loadSource(config["source"].get<std::string>(), error)) {
            return Result::fail(error);
        }
        output = Game::script().statusJson();
        return Result::success();
    }
    if (operation == "run") {
        if (!config.contains("source") || !config["source"].is_string()) {
            return Result::fail("game.script run requires string source");
        }
        std::string res_str;
        if (!Game::script().runSnippet(config["source"].get<std::string>(), res_str, error)) {
            return Result::fail(error);
        }
        output = Game::script().statusJson();
        output["result"] = res_str;
        return Result::success();
    }
    return Result::fail("unknown game.script operation: " + operation);
}

Result gameBuildPackage(const nlohmann::json &config, nlohmann::json &output) {
#ifdef RT_PLAYER
    (void)config;
    (void)output;
    return Result::fail("game.build_package is Studio-only");
#else
    if (!config.is_object()) {
        return Result::fail("game.build_package requires a JSON object");
    }
    std::string scene_path =
        (config.contains("scene_path") && config["scene_path"].is_string())
            ? config["scene_path"].get<std::string>()
            : ProjectManager::getInstance().getCurrentFilePath();
    if (scene_path.empty()) {
        return Result::fail("Save the project (.rtp) first or pass scene_path");
    }
    std::string scene_name =
        (config.contains("scene_name") && config["scene_name"].is_string())
            ? config["scene_name"].get<std::string>()
            : ProjectManager::getInstance().getProjectName();
    if (scene_name.empty()) {
        scene_name = "RayTrophi Game";
    }
    auto hasUnsafeChars = [](const std::string &s) {
        return s.find_first_of("\";|&`$\r\n") != std::string::npos;
    };
    if (hasUnsafeChars(scene_path) || hasUnsafeChars(scene_name)) {
        return Result::fail("scene_path and scene_name must not contain shell metacharacters");
    }
    const bool zip = config.value("zip", false);
    const bool preflight = config.value("preflight_only", false);

    std::string script_path = "scripts\\package_player.ps1";
    {
        std::error_code ec;
        std::filesystem::path dir = std::filesystem::current_path(ec);
        for (int up = 0; up < 5 && !ec && !dir.empty(); ++up) {
            const auto cand = dir / "scripts" / "package_player.ps1";
            if (std::filesystem::exists(cand, ec)) {
                script_path = cand.string();
                break;
            }
            const auto parent = dir.parent_path();
            if (parent == dir) break;
            dir = parent;
        }
    }

    std::string cmd =
        "powershell -NoProfile -ExecutionPolicy Bypass -File \"" + script_path + "\" "
        "-Scenes \"" + scene_path + "\" -SceneNames \"" + scene_name + "\"";
    if (zip) {
        cmd += " -Zip";
    }
    if (preflight) {
        cmd += " -ScenePreflightOnly";
    }
    cmd += " 2>&1";

    std::string log;
    int exit_code = -1;
#ifdef _WIN32
    FILE *pipe = _popen(cmd.c_str(), "r");
    if (!pipe) {
        return Result::fail("Failed to launch scripts/package_player.ps1");
    }
    char buf[512];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        log += buf;
        if (log.size() > 32768) {
            log.resize(32768);
            log += "\n...[truncated]...";
            break;
        }
    }
    exit_code = _pclose(pipe);
#else
    return Result::fail("game.build_package is only supported on Windows Studio");
#endif

    output = nlohmann::json{
        {"ok", exit_code == 0},
        {"exit_code", exit_code},
        {"out_dir", "dist/RayTrophiPlayer"},
        {"scene_path", scene_path},
        {"scene_name", scene_name},
        {"preflight_only", preflight},
        {"zip", zip},
        {"log", log}
    };
    return exit_code == 0 ? Result::success()
                          : Result::fail("package_player.ps1 exited with code " + std::to_string(exit_code));
#endif
}
} // namespace rtapi
