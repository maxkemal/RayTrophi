#include "Paint/PaintGameModule.h"
#include "Game/GameModule.h"
#include "Game/GameRules.h"
#include "Game/GameRuntime.h" // complete Game::InteractionTarget (GameModule.h forward-declares it)
#include "Paint/BalloonPaintDemo.h"
#include "Game/GameDesign.h"
#include "Paint/PaintDesign.h"
#include "Paint/PaintPlayerHooks.h"
#include "Paint/WetPaintGpu.h"
#ifndef RT_PLAYER
#include "Core/StudioPlayPaint.h"
#endif
#include "PerfProfile.h"
#include "globals.h"
#include "scene_data.h"

#include <algorithm>
#include <cstdint>

namespace Paint {
namespace {
constexpr const char* kModule = "paint";

bool validateDab(nlohmann::json& action, std::string& error) {
    if (!Game::jsonOnlyKeys(action, {"type", "radius", "amount", "color", "position"}, error)) {
        return false;
    }
    if (!action.contains("radius")) {
        action["radius"] = 0.15;
    }
    if (!action.contains("amount")) {
        action["amount"] = 0.8;
    }
    if (!Game::jsonScalar(action["radius"], 0.001, 5) || !Game::jsonScalar(action["amount"], 0, 1)) {
        error = "invalid_paint_action_radius_or_amount";
        return false;
    }
    if (action.contains("color") && !Game::jsonVector(action["color"], 3, 0, 1)) {
        error = "invalid_paint_action_color";
        return false;
    }
    if (action.contains("position") && !Game::jsonVector(action["position"], 3, -10000, 10000)) {
        error = "invalid_paint_action_position";
        return false;
    }
    return true;
}

bool validateTypeOnly(nlohmann::json& action, std::string& error) {
    return Game::jsonOnlyKeys(action, {"type"}, error);
}

bool validateBurst(nlohmann::json& action, std::string& error) {
    if (!Game::jsonOnlyKeys(action, {"type", "count"}, error)) {
        return false;
    }
    if (!action.contains("count")) {
        action["count"] = 1;
    }
    if (!action["count"].is_number_integer() || !Game::jsonScalar(action["count"], 1, 3)) {
        error = "invalid_balloon_action_count";
        return false;
    }
    return true;
}

bool executeDab(Game::ActionContext& context, std::string& error) {
    const auto& command = context.command;
    const auto& action = command.action;
    auto& paint = Paint::wetPaintGpu();
    if (paint.empty()) {
        error = "paint_action_requires_wet_surfaces";
        return false;
    }
    Paint::WetPaintDab dab;
    static constexpr float colors[6][3] = {{1, 0.15f, 0.1f}, {0.1f, 0.35f, 1},
                                           {1, 0.8f, 0.1f},  {0.1f, 0.9f, 0.3f},
                                           {0.8f, 0.1f, 1},  {0.1f, 0.9f, 0.9f}};
    const int color = std::max(0, command.event.person) % 6;
    for (int axis = 0; axis < 3; ++axis) {
        dab.position[axis] = action.contains("position") ? action["position"][axis].get<float>()
                                                         : command.event.position[axis];
        dab.color[axis] =
            action.contains("color") ? action["color"][axis].get<float>() : colors[color][axis];
    }
    dab.radius = action["radius"].get<float>();
    dab.amount = action["amount"].get<float>();
    paint.queueDab(dab);
    return true;
}

bool executePaintReset(Game::ActionContext& context, std::string&) {
    context.set_metric("coverage", 0.0);
    auto& paint = Paint::wetPaintGpu();
    return paint.empty() || paint.resetPaint();
}

bool executeRoomReset(Game::ActionContext& context, std::string& error) {
    // Paint cleared AND every popped balloon back (the balloon demo's reset;
    // without a prepared demo it only clears the paint).
    context.set_metric("coverage", 0.0);
    nlohmann::json output;
    return Paint::balloonPaintCommand(context.scene, "reset", nlohmann::json::object(), output,
                                      error);
}

bool executeBurst(Game::ActionContext& context, std::string& error) {
    const auto& action = context.command.action;
    nlohmann::json output;
    if (!Paint::balloonPaintCommand(context.scene, "status", nlohmann::json::object(), output,
                                    error)) {
        return false;
    }
    const auto serial_before = output.value("events_total", std::uint64_t{0});
    if (!Paint::balloonPaintCommand(context.scene, "burst", {{"count", action["count"]}}, output,
                                    error)) {
        return false;
    }
    if (output.value("events_total", std::uint64_t{0}) == serial_before) {
        error = "no_balloon_available";
        return false;
    }
    return true;
}

// True while the balloon demo was started by the Studio play test (so stop only
// stops what play started).
bool g_playtest_started_demo = false;

bool demoStatus(SceneData& scene, nlohmann::json& status) {
    std::string error;
    return Paint::balloonPaintCommand(scene, "status", nlohmann::json::object(), status, error);
}

void visitBalloons(SceneData&, const std::function<void(const Game::InteractionCandidate&)>& visit) {
    // The callback is a plain function pointer; the context carries the visitor.
    Paint::visitInteractionBalloons(
        const_cast<void*>(static_cast<const void*>(&visit)),
        [](void* context, int id, const Vec3& position, float radius) {
            const auto& fn =
                *static_cast<const std::function<void(const Game::InteractionCandidate&)>*>(
                    context);
            fn({id, position, radius, 0});
        });
}

bool activateBalloon(SceneData& scene, const Game::InteractionTarget& target) {
    nlohmann::json output;
    std::string error;
    return Paint::balloonPaintCommand(scene, "pop", {{"balloon", target.index}}, output, error);
}
} // namespace

void registerGameModule(Game::ModuleRegistry& registry) {
    std::string error;
    const auto check = [&](bool ok) {
        if (!ok) {
            SCENE_LOG_ERROR(std::string("[GameModule] ") + kModule + ": " + error);
        }
    };
    check(registry.registerEventType("balloon.pop", kModule, error));
    check(registry.registerAction({"paint.dab", kModule, validateDab, executeDab}, error));
    check(registry.registerAction({"paint.reset", kModule, validateTypeOnly, executePaintReset},
                                  error));
    check(registry.registerAction({"room.reset", kModule, validateTypeOnly, executeRoomReset},
                                  error));
    check(registry.registerAction({"balloon.burst", kModule, validateBurst, executeBurst}, error));

    Game::InteractionProvider balloons;
    balloons.kind = "balloon";
    balloons.module = kModule;
    balloons.reach_animation = true;
    balloons.visit = visitBalloons;
    balloons.activate = activateBalloon;
    check(registry.registerInteractionProvider(std::move(balloons), error));

    Game::ModuleHooks hooks;
    hooks.module = kModule;
    hooks.before_project_open = [] {
        g_playtest_started_demo = false;
        resetBalloonPaintDemo();
    };
    hooks.after_project_open = [](SceneData& scene, const std::string& path, std::string& err) {
        // The project's own game design wins; the .balloons.json sidecar is the
        // older self-contained form, read only when there is none.
        return Game::gameDesignPending() || loadBalloonPaintProject(scene, path, err);
    };
    hooks.setup_pending = paintDesignPending;
    hooks.setup_status = paintDesignStatus;
    hooks.reconcile = reconcilePaintDesign;
    hooks.apply_setup = tickPaintDesign;
    hooks.design_save = savePaintDesign;
    hooks.design_saved = paintDesignSaved;
    hooks.design_apply = applyPaintDesign;
    hooks.design_reset = resetPaintDesign;
    hooks.live_tick = [](SceneData& scene, float dt) {
        RTPERF_FRAME_SCOPE("simulation.balloon_demo");
        tickBalloonPaintDemo(scene, dt);
    };
    // GPU wet paint is not a timeline simulation: it runs on wall/game time
    // whenever a surface exists and idles when nothing is wet.
    hooks.surface_tick = [](SceneData& scene, float dt) {
        WetPaintGpu& paint = wetPaintGpu();
        if (paint.empty()) return false;
        RTPERF_FRAME_SCOPE("simulation.wet_paint");
        if (!paint.tick(scene, dt)) return false;
        const WetPaintStats& st = paint.stats();
        return st.stamped_texels > 0 || st.ticked_tiles > 0;
    };
    hooks.frame_end = [](double ms, float dt) { observeBalloonPaintFrame(ms, dt); };
    hooks.publish = [](Backend::IBackend* backend, std::vector<std::uint16_t>& materials) {
        const int published = wetPaintGpu().publish(nullptr, backend);
        if (!published) return false;
        if (published & kWetPaintPublishedHost) {
            for (const uint16_t id : wetPaintGpu().hostPublishedMaterials()) {
                materials.push_back(id);
            }
        }
        return true;
    };
    hooks.sample_metrics = [](SceneData& scene, const Game::MetricSink& sink) {
        // No write when nothing is wet or the readback fails: the previous
        // value stays (a missing sample is not a measured zero).
        if (wetPaintGpu().empty()) return;
        WetPaintCoverage coverage;
        if (wetPaintGpu().coverage(scene, coverage, /*allow_stale=*/true)) {
            sink("coverage", coverage.ratio);
        }
    };
    hooks.on_event = [](const Game::Event& event, std::vector<Game::RuleAction>& actions) {
        if (event.type == "session.state" && event.target == "resetting") {
            // End of a session: the next child gets a clean room, balloons included.
            actions.push_back({{{"type", "room.reset"}}, event});
        }
    };
    hooks.playtest_can_start = [](std::string& error) {
#ifndef RT_PLAYER
        void* paint_device = wetPaintGpu().publicationDevice();
        if (paint_device && g_viewport_backend &&
            !AppRuntime::usesPaintDevice(g_viewport_backend.get(), paint_device)) {
            error = "Wet paint is on a different Vulkan device. Reopen the scene before starting Play.";
            return false;
        }
#else
        (void)error;
#endif
        return true;
    };
    hooks.playtest_start = [](SceneData& scene) {
        // The Player starts the demo on project load when its design says so.
        g_playtest_started_demo = false;
        nlohmann::json st;
        std::string error;
        if (Paint::balloonPaintCommand(scene, "status", nlohmann::json::object(), st, error) &&
            st.value("prepared", false) && !st.value("running", false) &&
            st.contains("config") && st["config"].value("autostart", false)) {
            nlohmann::json ignored;
            g_playtest_started_demo = Paint::balloonPaintCommand(
                scene, "start", nlohmann::json::object(), ignored, error);
        }
    };
    hooks.playtest_stop = [](SceneData& scene) {
        if (g_playtest_started_demo) {
            nlohmann::json ignored;
            std::string error;
            Paint::balloonPaintCommand(scene, "stop", nlohmann::json::object(), ignored, error);
            g_playtest_started_demo = false;
        }
    };
    hooks.playtest_status = [](SceneData& scene) {
        nlohmann::json status = {{"prepared", false}, {"running", false}};
        nlohmann::json st;
        if (demoStatus(scene, st)) {
            status["prepared"] = st.value("prepared", false);
            status["running"] = st.value("running", false);
        }
        status["started_by_playtest"] = g_playtest_started_demo;
        return status;
    };
    // Player input, attendant reset and operator-console settings.
    installPlayerInputHooks(hooks);
    installPlayerSettingsHooks(hooks);
    check(registry.registerHooks(std::move(hooks), error));
}
} // namespace Paint
