#include "Api/RtApiGame.h"
#include "Api/RtApiInputMap.h"
#include "Api/RtApiPackageProcess.h"
#include "Audio/AudioService.h"
#include "Camera.h"
#include "Core/PlayerCharacterController.h"
#include "Core/RuntimeFrameStep.h"
#include "Core/RuntimeProjectHost.h"
#include "Game/CameraShake.h"
#include "Game/GameBlackboard.h"
#include "Game/GameCombat.h"
#include "Game/GameComponents.h"
#include "Game/GameDebugState.h"
#include "Game/GameModule.h"
#include "Game/GameNavigation.h"
#include "Game/GameNpc.h"
#include "Game/GameNpcLocomotion.h"
#include "Game/GameNpcPerception.h"
#include "../Game/NpcBelief.h"
#include "Game/GameRl.h"
#include "Game/GameRulesV2.h"
#include "Game/GameRuntime.h"
#include "Game/GameScript.h"
#include "Game/GameSession.h"
#include "Game/HudCanvas.h"
#include "Game/InputMap.h"
#include "Game/ModuleInspector.h"
#include "Game/PlaytestSnapshot.h"
#include "Game/SurfaceQuery.h"
#include "RtApiInternal.h"
#include "Game/GameDesign.h"
#include "Game/GameDesignEditCommand.h"
#include "Game/GameIdentity.h"
#include "Api/RtApiFluid.h"
#ifndef RT_PLAYER
#include "../Physics/Jolt/JoltWorld.h"
#include "ProjectManager.h"
#include "Template/TemplateUiStateAdapter.h"
#endif
#ifndef RT_PLAYER
#include "Backend/IViewportBackend.h"
extern std::unique_ptr<Backend::IViewportBackend> g_viewport_backend;
#endif
#include "UI/SimulationTransport.h"
#include "globals.h"
#include "scene_ui.h"
#include "BreathingCommand.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#if defined(_WIN32) && !defined(RT_PLAYER)
#include <Windows.h>
#include <future>
#include <mutex>
#endif

namespace rtapi {
void msfClearIgnitionFields();  // RtApiFluid.cpp
Result gameSessionCommand(const std::string &operation, const nlohmann::json &config,
                          nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    const bool read_only = operation == "status" || operation == "breathing.status" ||
                           operation == "controller.status" ||
                           operation == "interaction.status" || operation == "authored.status" ||
                           operation == "audio_cues.status" || operation == "module_inspector.status";
    if (!read_only && renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    try {
        if (operation == "breathing.status" || operation == "breathing.configure" ||
            operation == "breathing.preview") {
            return BreathingCommand::command(operation, config, output);
        }
        if (operation == "module_inspector.status") {
            if (!config.is_object() || !config.empty()) {
                return Result::fail("module_inspector.status takes no settings");
            }
            output = Game::moduleInspectorStatus(g_ctx->scene);
            return Result::success();
        }
        if (operation == "module_inspector.configure") {
#ifdef RT_PLAYER
            return Result::fail("module Inspector authoring is available in Studio");
#else
            if (!config.is_object() || config.size() != 2 || !config.contains("module") ||
                !config["module"].is_string() || !config.contains("values")) {
                return Result::fail("module_inspector.configure requires {module, values}");
            }
            if (!g_history || Game::modulesSetupPending() || Game::playtestActive()) {
                return Result::fail("finish loading and stop Playtest before editing modules");
            }
            const auto module = config["module"].get<std::string>();
            nlohmann::json before, after;
            std::string error;
            if (!Game::editModuleInspector(g_ctx->scene, module, config["values"],
                                           before, after, error)) {
                return Result::fail(error);
            }
            if (!after.empty()) {
                Game::recordDesignEdit(g_history, "Edit module Inspector", std::move(before),
                    std::move(after), [module](const nlohmann::json &values, std::string &issue) {
                        if (!g_ctx || Game::modulesSetupPending() || Game::playtestActive()) {
                            issue = "finish loading and stop Playtest before editing modules";
                            return false;
                        }
                        if (!Game::restoreModuleInspector(g_ctx->scene, module, values, issue)) {
                            return false;
                        }
                        ProjectManager::getInstance().markModified();
                        return true;
                    });
                ProjectManager::getInstance().markModified();
            }
            output = Game::moduleInspectorStatus(g_ctx->scene);
            return Result::success();
#endif
        }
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
            if (!AppRuntime::characterController().requestInteraction()) {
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
                !Game::setAuthoredCharacterController(g_ctx->scene, config, error)) {
                return Result::fail(error);
            }
#ifndef RT_PLAYER
            if (operation == "controller.configure") {
                ProjectManager::getInstance().markModified();
            }
#endif
            output = {{"character_controller", Game::authoredCharacterController()}};
            if (operation == "controller.configure") {
                // The authored document only reaches the live controller when it is
                // (re)prepared. Without this the Player answered OK and kept the
                // old movement until the next project open (which re-reads the file
                // and drops the change) - a configure that silently did nothing.
#ifdef RT_PLAYER
                if (AppRuntime::characterController().ready()) {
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
            const auto& controller = AppRuntime::characterController();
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
                      {"doors", Game::doorStatusJson()},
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
              {"character_controller_enabled", AppRuntime::characterController().config().enabled}};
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
            {"character_ready", AppRuntime::characterController().ready()},
            {"snapshot", Game::playtestSnapshot().status()},
            {"modules", modules}};
}
} // namespace

Result gamePlaytest(const std::string &operation, nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    const bool transport = operation == "pause" || operation == "resume" ||
        operation == "restart" || operation == "step" || operation == "eject" ||
        operation == "possess";
    if (!transport && operation != "start" && operation != "stop" && operation != "status") {
        return Result::fail("operation must be start, stop, status, pause, resume, restart, "
                            "step, eject or possess");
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
            Game::releaseInputMapActions();
            p.paused = true;
            Game::releaseStudioPlaytestInput(false);
        } else if (operation == "resume") {
            p.paused = false;
            p.step_pending = false;
            p.stepping_frame = false;
        } else if (operation == "restart") {
            Game::releaseInputMapActions();
            Game::releaseStudioPlaytestInput(true);
            p.paused = false;
            p.ejected = false;
            p.step_pending = false;
            p.stepping_frame = false;
            Game::restoreRuntimeEntities(g_ctx->scene);
            Game::playtestSnapshot().restore(g_ctx->scene, true);
            msfClearIgnitionFields();
            resetFluidSimulation();
            for (const auto &hooks : Game::registry().hooks()) {
                if (!Game::registry().isModuleEnabled(hooks.module)) {
                    continue;
                }
                if (hooks.playtest_stop) {
                    hooks.playtest_stop(g_ctx->scene);
                }
                if (hooks.playtest_start) {
                    hooks.playtest_start(g_ctx->scene);
                }
            }
            auto &controller = AppRuntime::characterController();
            if (controller.ready() && controller.config().has_spawn) {
                (void)controller.teleport(controller.config().spawn);
            }
            Game::hudCanvas().resetMenu();
            p.started_seconds = steadySeconds();
        } else if (operation == "step") {
            if (!p.paused || p.step_pending) {
                return Result::fail("step requires paused Playtest with no queued step");
            }
            p.step_pending = true;
        } else {
            if (!AppRuntime::characterController().ready()) {
                return Result::fail("Playtest has no character camera to hand off");
            }
            p.ejected = operation == "eject";
            if (p.ejected) {
                Game::releaseInputMapActions();
            }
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
        Game::hudCanvas().resetMenu();
        p.previous_timeline_mode = g_sim_timeline_mode;
#ifndef RT_PLAYER
        if (AppRuntime::characterController().ready() && g_viewport_backend &&
            g_ctx->scene_ui_ptr && g_ctx->scene_ui_ptr->viewport_settings.shading_mode == 2) {
            g_ctx->scene_ui_ptr->viewport_settings.shading_mode = 1;
            p.restore_rendered_shading = true;
        }
#endif
        SimulationTransport::setTimelineMode(*g_ctx, false);
        g_ctx->scene.setSimLiveNeverRewinds(true);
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
        Game::releaseInputMapActions();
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
        // The snapshot does not capture simulation state; make "Stop returns to
        // the seeded start" explicit instead of an accident of the timeline path.
        // Ignition fields born during play are not in the snapshot: remove them
        // first, then rewind every domain to its seed (same call as sim.reset).
        msfClearIgnitionFields();
        resetFluidSimulation();
        g_ctx->scene.setSimLiveNeverRewinds(false);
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
    nlohmann::json game_debug_config = nlohmann::json::object();
    for (auto it = config.begin(); it != config.end(); ++it) {
        const auto& key = it.key();
        if (key == "enabled" || key == "layers" || key == "watch") {
            game_debug_config[key] = it.value(); // owned by Game/GameDebugState.h
            continue;
        }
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
    {
        std::string state_error;
        if (!Game::debugStateApply(game_debug_config, state_error)) {
            return Result::fail(state_error);
        }
    }
    output = {{"colliders", next.colliders}, {"triggers", next.triggers},
              {"domains", next.domains}, {"paths", next.paths}};
    const nlohmann::json game_debug_status = Game::debugStateStatus();
    for (auto it = game_debug_status.begin(); it != game_debug_status.end(); ++it) {
        output[it.key()] = it.value();
    }
    debugOverlaySettings = next;
    return Result::success();
#endif
}

Result gameInputMap(const std::string &operation, const nlohmann::json &config,
                    nlohmann::json &output) {
    if (!config.is_object()) {
        return Result::fail("game.input_map requires a config object");
    }
    if (operation == "status") {
        output = Game::inputMapStatus();
        return Result::success();
    }
    if (operation == "tap_key") {
#ifdef RT_PLAYER
        if (config.size() != 1 || !config.contains("key") || !config["key"].is_string()) {
            return Result::fail("game.input_map tap_key requires a physical key name");
        }
        std::string error;
        if (!Game::enqueueMappedKeyTap(config["key"].get_ref<const std::string &>(), error)) {
            return Result::fail(error);
        }
        output = {{"queued", true}};
        return Result::success();
#else
        return Result::fail("tap_key is available in Player");
#endif
    }
    if (operation != "validate" && operation != "configure") {
        return Result::fail("unknown game.input_map operation: " + operation);
    }
    if (config.size() != 1 || !config.contains("actions")) {
        return Result::fail("game.input_map requires config.actions");
    }
    std::string error;
    if (operation == "validate") {
        nlohmann::json normalized;
        if (!Game::validateInputMap(config["actions"], normalized, error)) {
            return Result::fail(error);
        }
        output = {{"actions", std::move(normalized)}};
        return Result::success();
    }
#ifdef RT_PLAYER
    return Result::fail("Configure Input Map in Studio and save the project");
#else
    if (!g_ctx) {
        return notBound();
    }
    if (Game::modulesSetupPending() || Game::playtestActive() || renderJobActive()) {
        return Result::fail("Finish opening the project or stop Playtest/rendering first");
    }
    if (!config["actions"].is_array()) {
        return Result::fail("game.input_map configure requires an actions array");
    }
    auto before = Game::authoredInputMap();
    if (!Game::setAuthoredInputMap(config["actions"], error)) {
        return Result::fail(error);
    }
    auto after = Game::authoredInputMap();
    if (!(before.empty() && after.empty()) && before != after) {
        ProjectManager::getInstance().markModified();
        Game::recordDesignEdit(g_history, "Input Map", std::move(before), std::move(after),
            [](const nlohmann::json &state, std::string &error) {
                if (Game::playtestActive()) {
                    error = "Stop Playtest before editing Input Map";
                    return false;
                }
                if (!Game::setAuthoredInputMap(state, error)) {
                    return false;
                }
                ProjectManager::getInstance().markModified();
                return true;
            });
    }
    output = Game::inputMapStatus();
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
    auto &controller = AppRuntime::characterController();
    // Type-check every flag first: a json type_error aborts this build.
    for (const char *key : {"status_only", "clear", "replace", "sprint", "crouch", "interact",
                            "fire", "aim", "reload"}) {
        if (config.contains(key) && !config.at(key).is_boolean()) {
            return Result::fail(std::string(key) + " must be a boolean");
        }
    }
    if (config.contains("lean")) {
        const auto& lean = config.at("lean");
        if (!lean.is_number() || !std::isfinite(lean.get<double>()) ||
            lean.get<double>() < -1.0 || lean.get<double>() > 1.0) {
            return Result::fail("lean must be a finite number in [-1, 1]");
        }
        const bool enabled = controller.firstPerson() &&
                             controller.config().first_person.lean.distance_m > 0.f;
        if (lean.get<double>() != 0.0 && !enabled) {
            return Result::fail("lean needs a first-person controller with lean.distance_m > 0");
        }
    }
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
        return Result::fail("character controller is not ready");
    }

    const bool clear = config.value("clear", false);
    if (clear) {
        controller.clearVirtualInput();
    }

    const bool has_command =
        config.contains("move") || config.contains("look_delta") ||
        config.contains("action") || config.contains("sprint") ||
        config.contains("crouch") || config.contains("interact") ||
        config.contains("fire") || config.contains("aim") ||
        config.contains("reload") || config.contains("duration_s") || config.contains("lean");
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
        // Radians, not pixels or degrees. The queue clamps to +-4*pi, which is exactly two
        // full turns: a clamped yaw wraps back to ~0 and the look silently does nothing.
        constexpr float kMaxLook = 12.5663706f;
        if (!std::isfinite(cmd.look_dx) || !std::isfinite(cmd.look_dy) ||
            std::abs(cmd.look_dx) > kMaxLook || std::abs(cmd.look_dy) > kMaxLook) {
            return Result::fail("look_delta is in radians (|value| <= 4*pi); "
                                "pixels/degrees would wrap to no rotation");
        }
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
        } else if (action == "crouch") {
            if (controller.config().crouch_height <= 0.f) {
                return Result::fail("crouch needs crouch_height > 0 in the controller profile");
            }
            cmd.crouch = true;
        } else if (action == "fire") {
            cmd.fire = true;
        } else if (action == "aim") {
            cmd.aim = true;
        } else if (action == "reload") {
            cmd.reload = true;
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
    if (config.contains("crouch")) {
        cmd.crouch = config.at("crouch").get<bool>();
    }
    if (config.contains("interact")) {
        if (!config.at("interact").is_boolean()) {
            return Result::fail("interact must be a boolean");
        }
        cmd.interact = config.at("interact").get<bool>();
    }
    if (config.contains("fire")) {
        cmd.fire = config.at("fire").get<bool>();
    }
    if (config.contains("aim")) {
        cmd.aim = config.at("aim").get<bool>();
    }
    if (config.contains("reload")) {
        cmd.reload = config.at("reload").get<bool>();
    }
    if (config.contains("lean")) {
        cmd.lean = config.at("lean").get<float>();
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
            const double now = Game::runtimeClockSeconds();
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
        // Generic entity resources (Game components): same semantics as the rule actions
        // resource.add / resource.set / resource.transfer, events posted the same way.
        if (operation == "resource_add" || operation == "resource_set" ||
            operation == "resource_transfer") {
            const auto str = [&](const char *key) {
                return config.contains(key) && config[key].is_string() &&
                       !config[key].get_ref<const std::string &>().empty();
            };
            const auto num = [&](const char *key) {
                return config.contains(key) && config[key].is_number() &&
                       std::isfinite(config[key].get<double>());
            };
            if (!str("entity")) {
                return Result::fail("components " + operation + " requires entity string");
            }
            const std::string entity = config["entity"].get<std::string>();
            std::vector<Game::Event> emitted;
            bool ok = false;
            if (operation == "resource_add") {
                if (!str("resource") || !num("delta")) {
                    return Result::fail("components resource_add requires resource and numeric delta");
                }
                ok = reg.resourceAdd(entity, config["resource"].get<std::string>(),
                                     config["delta"].get<float>(), emitted, error);
            } else if (operation == "resource_set") {
                const bool has_value = config.contains("value");
                const bool has_max = config.contains("max");
                if (!str("resource") || (!has_value && !has_max) ||
                    (has_value && !num("value")) || (has_max && !num("max"))) {
                    return Result::fail(
                        "components resource_set requires resource and numeric value and/or max");
                }
                const float value = has_value ? config["value"].get<float>() : 0.0f;
                const float max = has_max ? config["max"].get<float>() : 0.0f;
                ok = reg.resourceSet(entity, config["resource"].get<std::string>(),
                                     has_value ? &value : nullptr, has_max ? &max : nullptr,
                                     emitted, error);
            } else {
                if (!str("from") || !str("to") ||
                    (config.contains("amount") && !num("amount")) ||
                    (config.contains("duration_s") && !num("duration_s"))) {
                    return Result::fail(
                        "components resource_transfer requires from, to and numeric amount/duration_s");
                }
                ok = reg.resourceTransfer(
                    entity, config["from"].get<std::string>(), config["to"].get<std::string>(),
                    config.contains("amount") ? config["amount"].get<float>() : -1.0f,
                    config.contains("duration_s") ? config["duration_s"].get<float>() : 0.0f,
                    emitted, error);
            }
            if (!ok) {
                return Result::fail(error);
            }
            nlohmann::json events = nlohmann::json::array();
            for (auto &ev : emitted) {
                events.push_back({{"type", ev.type}, {"target", ev.target}, {"other", ev.other},
                                  {"value", ev.value}});
                Game::postEvent(std::move(ev));
            }
            output = reg.snapshot(entity);
            output["events"] = std::move(events);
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
    } else if (AppRuntime::characterController().ready()) {
        const Vec3 p = AppRuntime::characterController().position();
        x = p.x;
        z = p.z;
    } else if (g_ctx->scene.camera) {
        x = g_ctx->scene.camera->lookfrom.x;
        z = g_ctx->scene.camera->lookfrom.z;
    }
    std::string error;
    return Game::describeContact(g_ctx->scene, config, x, z, output, error)
        ? Result::success() : Result::fail(error);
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
    if (operation == "emit_sound") {
        std::string error;
        if (!Game::emitNpcSoundFromJson(config, Game::runtimeClockSeconds(), output, error)) {
            return Result::fail(error);
        }
        return Result::success();
    }
    if (operation == "emit_clue") {
        std::string error;
        if (!Game::emitNpcClueFromJson(config, Game::runtimeClockSeconds(), output, error)) {
            return Result::fail(error);
        }
        return Result::success();
    }
    if (operation == "sim_status") {
        output = Game::npcSimLodStatusJson();
        return Result::success();
    }
    if (operation == "configure_sim") {
        std::string error;
        if (!Game::configureNpcSimLod(config, output, error)) {
            return Result::fail(error);
        }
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
    if (operation == "talk") {
        const auto seconds = config.value("seconds", nlohmann::json(4.0));
        const auto pose = config.value("pose", nlohmann::json("talk"));
        if (!seconds.is_number() || !pose.is_string()) {
            return Result::fail("talk requires numeric seconds and string pose");
        }
        if (!Game::setNpcTalk(entity, seconds.get<float>(), pose.get<std::string>(), error)) {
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
        output["authored"] = Game::authoredGameplayScript();
        return Result::success();
    }
    if (operation == "clear" || operation == "set_enabled" || operation == "load") {
#ifndef RT_PLAYER
        if (Game::modulesSetupPending() || Game::playtestActive() || renderJobActive()) {
            return Result::fail("Finish opening the project or stop Playtest/rendering first");
        }
        auto before = Game::authoredGameplayScript();
        auto after = before;
        if (after.is_null()) {
            after = {{"source", ""}, {"enabled", true}};
        }
        if (operation == "clear") {
            after = nullptr;
        } else if (operation == "set_enabled") {
            if (!config.contains("enabled") || !config["enabled"].is_boolean()) {
                return Result::fail("game.script set_enabled requires boolean enabled");
            }
            after["enabled"] = config["enabled"];
        } else {
            if (!config.contains("source") || !config["source"].is_string()) {
                return Result::fail("game.script load requires string source");
            }
            after["source"] = config["source"];
        }
        std::string error;
        if (!Game::setAuthoredGameplayScript(after, error)) {
            return Result::fail(error);
        }
        if (before != after) {
            ProjectManager::getInstance().markModified();
            Game::recordDesignEdit(g_history, "Gameplay Script", before, after,
                [](const nlohmann::json &state, std::string &error) {
                    if (Game::playtestActive()) {
                        error = "Stop Playtest before editing the gameplay script";
                        return false;
                    }
                    if (!Game::setAuthoredGameplayScript(state, error)) {
                        return false;
                    }
                    ProjectManager::getInstance().markModified();
                    return true;
                });
        }
        output = Game::script().statusJson();
        output["authored"] = Game::authoredGameplayScript();
        return Result::success();
#endif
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

#if defined(_WIN32) && !defined(RT_PLAYER)
namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

struct WindowsPackageJob {
    std::future<json> future;
    json status = {{"state", "idle"}};
};

WindowsPackageJob windows_package_job;

} // namespace

namespace package {

fs::path locateScript(const fs::path &leaf) {
    std::error_code ec;
    auto dir = fs::current_path(ec);
    while (!ec && !dir.empty()) {
        const auto candidate = dir / "scripts" / leaf;
        if (fs::is_regular_file(candidate, ec)) {
            return candidate;
        }
        if (dir == dir.parent_path()) {
            break;
        }
        ec.clear();
        dir = dir.parent_path();
    }
    return {};
}

namespace {
using WinHandle = std::unique_ptr<void, decltype(&CloseHandle)>;

struct PackagePipe {
    WinHandle read{nullptr, CloseHandle};
    WinHandle write{nullptr, CloseHandle};

    bool open(bool child_reads) {
        SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        HANDLE reader = nullptr;
        HANDLE writer = nullptr;
        if (!CreatePipe(&reader, &writer, &security, 0)) {
            return false;
        }
        read.reset(reader);
        write.reset(writer);
        return SetHandleInformation(child_reads ? writer : reader, HANDLE_FLAG_INHERIT, 0)
            != FALSE;
    }
};
} // namespace

ProcessResult runScript(const fs::path &script, const std::wstring &arguments,
                        std::string_view request_text) {
    wchar_t system_dir[MAX_PATH]{};
    const auto length = GetSystemDirectoryW(system_dir, MAX_PATH);
    if (length == 0 || length >= MAX_PATH) {
        return {1, "Cannot locate Windows PowerShell"};
    }
    const auto powershell = fs::path(system_dir) / "WindowsPowerShell/v1.0/powershell.exe";
    // Paths point to files, so they cannot contain quotes or have trailing separators.
    std::wstring command = L"\"" + powershell.native() +
        L"\" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"" +
        script.native() + L"\"" + arguments;
    static std::mutex spawn_mutex;
    std::unique_lock spawn_lock(spawn_mutex);
    PackagePipe input;
    PackagePipe output;
    if (!input.open(true) || !output.open(false)) {
        return {1, "Cannot open the Windows packaging pipes"};
    }
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = input.read.get();
    startup.hStdOutput = output.write.get();
    startup.hStdError = output.write.get();
    PROCESS_INFORMATION process{};
    const auto root = script.parent_path().parent_path();
    if (!CreateProcessW(powershell.c_str(), command.data(), nullptr, nullptr, TRUE,
                        CREATE_NO_WINDOW, nullptr, root.c_str(), &startup, &process)) {
        return {1, "Cannot start Windows packager. Error " + std::to_string(GetLastError())};
    }
    WinHandle child(process.hProcess, CloseHandle);
    CloseHandle(process.hThread);
    input.read.reset();
    output.write.reset();
    spawn_lock.unlock();
    DWORD written = 0;
    const bool sent = request_text.empty() || (WriteFile(input.write.get(), request_text.data(),
                                static_cast<DWORD>(request_text.size()), &written, nullptr) &&
                      written == request_text.size());
    input.write.reset();

    std::string log;
    char chunk[4096];
    DWORD read = 0;
    while (ReadFile(output.read.get(), chunk, sizeof(chunk), &read, nullptr) && read > 0) {
        log.append(chunk, read);
        if (log.size() > 32768) {
            log.erase(0, log.size() - 32768);
        }
    }
    WaitForSingleObject(child.get(), INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(child.get(), &exit_code);
    if (!sent) {
        log += "\nCould not send the full build profile to PowerShell.";
    }
    return {sent ? exit_code : 1, std::move(log)};
}

} // namespace package

namespace {

json runWindowsPackage(const fs::path &script, const json &request, bool zip, bool preflight) {
    std::wstring arguments = L" -ReadProfileRequest";
    if (zip) {
        arguments += L" -Zip";
    }
    if (preflight) {
        arguments += L" -ScenePreflightOnly";
    }
    auto result = package::runScript(script, arguments, request.dump(-1, ' ', true));
    const bool ok = result.exit_code == 0;
    const auto root = script.parent_path().parent_path();
    const auto out = root / "dist/RayTrophiPlayer";
    return {{"state", ok ? "succeeded" : "failed"}, {"ok", ok},
            {"exit_code", result.exit_code}, {"preflight_only", preflight}, {"zip", zip},
            {"out_dir", AppRuntime::projectPathToUtf8(out)},
            {"zip_path", ok && zip && !preflight ? AppRuntime::projectPathToUtf8(out) + ".zip" : ""},
            {"log", std::move(result.log)}};
}

Result startPlayerTest(const fs::path &exe, const fs::path &startup_scene, json &output) {
    // Both arguments name files, so neither can contain quote characters or end in backslash.
    std::wstring command = L"\"" + exe.native() + L"\" --project \"" +
        startup_scene.native() + L"\"";
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, FALSE, 0, nullptr,
                        exe.parent_path().c_str(), &startup, &process)) {
        return Result::fail("Could not start Player. Windows error " +
                            std::to_string(GetLastError()));
    }
    output = {{"state", "player_started"}, {"pid", process.dwProcessId},
              {"startup_scene", AppRuntime::projectPathToUtf8(startup_scene)}};
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return Result::success();
}

} // namespace
#endif

Result gameBuildPackage(const nlohmann::json &config, nlohmann::json &output) {
#if !defined(_WIN32) || defined(RT_PLAYER)
    (void)config;
    (void)output;
    return Result::fail("game.build_package is only supported on Windows Studio");
#else
    if (!config.is_object() || (config.contains("operation") && !config["operation"].is_string())) {
        return Result::fail("game.build_package requires an object with an optional operation");
    }
    const auto operation = config.value("operation", std::string());
    const bool legacy = operation.empty();
    auto &job = windows_package_job;
    if (job.future.valid() &&
        job.future.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        try {
            job.status = job.future.get();
        } catch (const std::exception &ex) {
            job.status = {{"state", "failed"}, {"log", ex.what()}};
        }
    }
    if (operation == "status") {
        output = job.status;
        output["profile"] = Game::authoredWindowsBuildProfile();
        return Result::success();
    }
    if (Game::modulesSetupPending() || Game::playtestActive() || renderJobActive()) {
        return Result::fail("Finish opening the project or stop Playtest/rendering first");
    }
    auto &projects = ProjectManager::getInstance();
    if (operation == "configure") {
        if (!config.contains("profile")) {
            return Result::fail("configure requires a profile object or null to clear it");
        }
        const auto before = Game::authoredWindowsBuildProfile();
        std::string error;
        if (!Game::setAuthoredWindowsBuildProfile(config["profile"], error)) {
            return Result::fail(error);
        }
        const auto after = Game::authoredWindowsBuildProfile();
        if (after != before) {
            projects.markModified();
            Game::recordDesignEdit(g_history, "Windows Build Profile", before, after,
                [](const json &state, std::string &error) {
                    if (!Game::setAuthoredWindowsBuildProfile(state, error)) {
                        return false;
                    }
                    ProjectManager::getInstance().markModified();
                    return true;
                });
        }
        output = {{"profile", after}};
        return Result::success();
    }
    if (!legacy && operation != "preflight" && operation != "build" && operation != "test") {
        return Result::fail("unknown game.build_package operation: " + operation);
    }
    if (job.future.valid()) {
        return Result::fail("A Windows package job is already running");
    }
    for (const char *key : {"zip", "preflight_only"}) {
        if (config.contains(key) && !config[key].is_boolean()) {
            return Result::fail(std::string(key) + " must be boolean");
        }
    }
    const auto script = package::locateScript(L"package_player.ps1");
    if (script.empty()) {
        return Result::fail("Cannot find scripts/package_player.ps1 from Studio");
    }
    const auto root = script.parent_path().parent_path();
    const auto current = projects.getCurrentFilePath();
    json request;
    if (legacy) {
        for (const char *key : {"scene_path", "scene_name"}) {
            if (config.contains(key) && !config[key].is_string()) {
                return Result::fail(std::string(key) + " must be a string");
            }
        }
        const auto path = config.value("scene_path", current);
        if (path.empty()) {
            return Result::fail("Save the project first or pass scene_path");
        }
        request = {{"scenes", json::array({path})},
                   {"title", config.value("scene_name", projects.getProjectName())}};
    } else {
        request = Game::authoredWindowsBuildProfile();
        if (current.empty() || request.is_null() || projects.hasUnsavedChanges()) {
            return Result::fail("Apply the Windows Build Profile and save the project first");
        }
        std::error_code ec;
        const auto project = fs::absolute(AppRuntime::projectPathFromUtf8(current), ec);
        if (ec || !fs::is_regular_file(project, ec)) {
            return Result::fail("Saved project file is unavailable");
        }
        const auto project_root = project.parent_path();
        request["root"] = AppRuntime::projectPathToUtf8(project_root);
        const auto &identity = Game::authoredGameIdentity();
        if (!identity.is_null()) {
            const auto startup = project_root / AppRuntime::projectPathFromUtf8(
                request["scenes"][0].get<std::string>());
            if (!fs::equivalent(project, startup, ec)) {
                return Result::fail("The game identity owner must be the first profile scene");
            }
            request["game_identity"] = identity;
        }
        const auto exe = root / "x64/Release/RayTrophiPlayer.exe";
        if (!fs::is_regular_file(exe, ec)) {
            return Result::fail("Windows Release RayTrophiPlayer.exe is missing");
        }
        if (operation == "test") {
            const auto scene = project_root / AppRuntime::projectPathFromUtf8(
                request["scenes"][0].get<std::string>());
            if (!fs::is_regular_file(scene, ec)) {
                return Result::fail("Startup scene is missing: " +
                                    AppRuntime::projectPathToUtf8(scene));
            }
            return startPlayerTest(exe, scene, output);
        }
    }
    const bool preflight = operation == "preflight" || config.value("preflight_only", false);
    const bool zip = config.value("zip", false);
    if (legacy) {
        output = runWindowsPackage(script, request, zip, preflight);
        return output.value("ok", false) ? Result::success()
                                        : Result::fail(output.value("log", std::string()));
    }
    job.future = std::async(std::launch::async, runWindowsPackage, script, request, zip, preflight);
    job.status = {{"state", "running"}, {"operation", operation}};
    output = job.status;
    return Result::success();
#endif
}
Result gameCameraShake(const std::string &operation, const nlohmann::json &config,
                       nlohmann::json &output) {
    if (!config.is_object()) {
        return Result::fail("config must be an object");
    }
    if (operation == "clear") {
        Game::CameraShake::clear();
    } else if (operation == "trigger") {
        Game::CameraShake::Params params;
        const struct {
            const char *key;
            float *field;
        } fields[] = {{"amplitude_m", &params.amplitude_m},
                      {"angle_deg", &params.angle_deg},
                      {"duration_s", &params.duration_s},
                      {"frequency_hz", &params.frequency_hz}};
        for (const auto &item : config.items()) {
            const auto it = std::find_if(std::begin(fields), std::end(fields),
                                         [&](const auto &f) { return item.key() == f.key; });
            if (it == std::end(fields)) {
                return Result::fail("unknown camera shake field: " + item.key());
            }
            if (!item.value().is_number()) {
                return Result::fail(item.key() + " must be a number");
            }
            *it->field = item.value().get<float>();
        }
        if (!Game::CameraShake::validParams(params)) {
            return Result::fail("camera shake out of range: amplitude_m 0..2, angle_deg 0..30, "
                                "duration_s (0,10], frequency_hz (0,60]");
        }
        if (!Game::CameraShake::trigger(params)) {
            return Result::fail("camera shake has zero amplitude and zero angle");
        }
    } else if (operation == "hit_punch") {
        const float strength = config.value("strength", 1.0f);
        const float duration_s = config.value("duration_s", 0.28f);
        if (config.contains("hit_point") && config["hit_point"].is_array() &&
            config["hit_point"].size() == 3 && g_ctx && g_ctx->scene.camera) {
            const auto &cam = *g_ctx->scene.camera;
            const Vec3 fwd = (cam.lookat - cam.lookfrom).normalize();
            const Vec3 right = Vec3::cross(fwd, cam.vup).normalize();
            const Vec3 up = Vec3::cross(right, fwd).normalize();
            const auto &hp = config["hit_point"];
            if (!Game::CameraShake::triggerHitPunchFromWorld(
                    hp[0].get<float>(), hp[1].get<float>(), hp[2].get<float>(),
                    cam.lookfrom.x, cam.lookfrom.y, cam.lookfrom.z,
                    fwd.x, fwd.y, fwd.z, right.x, right.y, right.z,
                    up.x, up.y, up.z, strength, duration_s)) {
                return Result::fail("camera hit_punch out of range");
            }
        } else {
            Game::CameraShake::HitPunchParams hp;
            hp.strength = strength;
            hp.duration_s = duration_s;
            hp.right_bias = config.value("right_bias", 0.0f);
            hp.up_bias = config.value("up_bias", 0.0f);
            hp.forward_bias = config.value("forward_bias", 1.0f);
            if (!Game::CameraShake::triggerHitPunch(hp)) {
                return Result::fail("camera hit_punch out of range");
            }
        }
    } else if (operation != "status") {
        return Result::fail("operation must be status, trigger, hit_punch or clear");
    }
    output = Game::CameraShake::status();
    output["applied_by"] = "character_controller";
    output["controller_running"] = AppRuntime::characterController().ready();
    return Result::success();
}
} // namespace rtapi
