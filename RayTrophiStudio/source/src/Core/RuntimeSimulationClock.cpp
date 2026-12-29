#include "Mech/MechScene.h"
#include "Terrain/GroundTrackService.h"
#include "Core/RuntimeSimulationClock.h"
#include "NightSkySync.h"
#include <sstream>

#include "Backend/VulkanBackend.h"
#include "../Fauna/AnimalSceneFeed.h"
#include "../Fauna/BirdSceneFeed.h"
#include "../Fauna/FishSceneFeed.h"
#include "../Fauna/FaunaSceneFeed.h"
#include "../LiveWorld/AnimalBodiesHost.h"
#include "../LiveWorld/Calendar.h"
#include "../LiveWorld/PlantSeasonsHost.h"
#include "Fluid/GasInventoryGpu.h"
#include "Game/GameModule.h"
#include "Game/GameRuntime.h"
#include "Game/GameStateMachine.h"
#include "Game/HudCanvas.h"
#include "Light.h"
#include "LiveWorld/WorldState.h"
#include "World.h"
#include "globals.h"
#include "PerfProfile.h"
#include "Physics/SimDomainScheduler.h"
#include "scene_data.h"

#include "Core/RuntimeFrameStep.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace AppRuntime {

SimulationClock& simulationClock() {
    static SimulationClock clock;
    return clock;
}

float SimulationClock::liveStepSeconds() const {
    float hz = rate_.sim_hz;
    if (!(hz > 0.0f)) {
        hz = currentQualityTier() == RuntimeQualityTier::MobileLowPower ? 30.0f : 60.0f;
    }
    hz = std::clamp(hz, 1.0f, 1000.0f);
    return 1.0f / hz;
}

namespace {

// Timeless surface work of every game module (e.g. wet paint): runs with or
// without a simulation runtime. Returns true when any surface changed.
bool tickSurfaces(SceneData& scene, float dt) {
    bool changed = false;
    for (const auto& hooks : Game::registry().hooks()) {
        if (!Game::registry().isModuleEnabled(hooks.module)) continue;
        if (hooks.surface_tick && hooks.surface_tick(scene, dt)) changed = true;
    }
    return changed;
}

// The calendar fills the clock's day and year before anything reads them, and writes the
// physical sky and the first directional light while it drives the sun.
void syncWorldCalendar(SceneData& scene, World* world) {
    World* sky = world && world->getMode() == WORLD_MODE_NISHITA ? world : nullptr;
    if (LiveWorld::syncCalendar(Fauna::dayFromSky(scene, world), sky)) {
        const auto sun = sky->getNishitaParams().sun_direction;
        for (const auto& light : scene.lights) {
            if (light && light->type() == LightType::Directional) {
                light->direction = Vec3(-sun.x, -sun.y, -sun.z);
                g_lights_dirty = true;
                break;
            }
        }
        g_world_dirty = true;
        g_viewport_world_dirty = true;
    }
    if (world && syncNightSky(*world)) {
        g_world_dirty = true;
        g_viewport_world_dirty = true;
    }
}

// The running world after the game had its say: clock, calendar, seasons, ledger, fauna,
// animal capsules.
void tickLivingWorld(SceneData& scene, World* world, double dt) {
    LiveWorld::tickWorld(scene, dt, [&] {
        syncWorldCalendar(scene, world);
        LiveWorld::tickPlantSeasons(LiveWorld::worldState().clock);
    });
    Fauna::tickFaunaForScene(scene, dt);
    Fauna::tickAnimalsForScene(scene, dt);
    Fauna::tickBirdsForScene(scene, dt);
    Fauna::tickFishForScene(scene, dt);
    LiveWorld::tickAnimalBodies(scene, dt);
}

} // namespace

SimulationClockResult SimulationClock::tick(SceneData& scene,
                                            const SimulationClockInput& requested_input) {
    auto input = requested_input;
    SimulationClockResult result;
    if (!input.render_owns_sim && !scene.isSimulationBaking()) {
        for (const auto& hooks : Game::registry().hooks()) {
            if (!Game::registry().isModuleEnabled(hooks.module)) continue;
            if (hooks.reconcile) result.render_updated |= hooks.reconcile(scene);
        }
    }
    if (Game::modulesSetupPending() && !input.render_owns_sim) {
        // A just-opened project's game design (paint surfaces, demo). Applied
        // here, not in the loader, so it lands on a ready scene in both apps.
        for (const auto& hooks : Game::registry().hooks()) {
            if (!Game::registry().isModuleEnabled(hooks.module)) continue;
            if (hooks.setup_pending && hooks.apply_setup && hooks.setup_pending()) {
                hooks.apply_setup(scene);
            }
        }
#ifdef RT_PLAYER
        if (!Game::modulesSetupPending()) {
            std::string error;
            if (!Game::startAuthoredSession(scene, error)) {
                SCENE_LOG_WARN("[Game] " + error);
            }
        }
#endif
        result.render_updated = true;
    }

    if (scene.isSimulationBaking()) {
        // A cooperative disk bake owns the sim timeline while it runs. Advance it a
        // time-budgeted slice per tick and keep the loop awake so the next slice
        // fires. Skip the normal live/timeline drive entirely: the bake is the sole
        // stepper, so the two cannot race on sim state.
        ++stats_.ticks;
        scene.tickSimulationDiskBake(20.0 /* ms budget per frame */);
        result.disk_bake_slice = true;
        result.render_updated = true;
        ++stats_.render_updates;
        return result;
    }
    if (input.render_owns_sim) {
        return result;
    }
    // Paused Playtest "step once": exactly one fixed-size step, bypassing the
    // accumulator (a paused clock must not bank time).
    bool forced_single_step = false;
#ifndef RT_PLAYER
    if (Game::playtestActive() && Game::hudCanvas().menuBlocksGameplay()) {
        return result;
    }
    if (Game::playtestActive() && Game::playtest().paused) {
        if (!Game::consumeStudioPlaytestStep()) {
            return result;
        }
        input.dt_seconds = Game::kStudioPlaytestStepSeconds;
        input.live_mode = true;
        input.ui_editing = false;
        forced_single_step = true;
    }
#endif
    // game_state pause (Game/GameStateMachine.h): gameplay stands still. Only the
    // frozen game frame runs (HUD + rule event queue, so rules still see
    // game_state.* events); module live ticks, the simulation step and surfaces
    // do not. Inert unless a game_state section is authored.
    if (input.live_mode && !input.ui_editing && Game::gameplayFrozen()) {
        Game::tickRuntime(scene, input.dt_seconds);
        tickLivingWorld(scene, input.world, 0.0);
        return result;
    }
    const auto demo_frame_start = std::chrono::steady_clock::now();
    if (input.live_mode && !input.ui_editing) {
        RTPERF_SCOPE("runtime.clock.game_tick");
        Game::tickRuntime(scene, input.dt_seconds);
    }
    if (input.live_mode && !input.ui_editing) {
        RTPERF_SCOPE("runtime.clock.module_live_tick");
        for (const auto& hooks : Game::registry().hooks()) {
            if (!Game::registry().isModuleEnabled(hooks.module)) continue;
            if (!hooks.live_tick) continue;
            // Per module: runtime.clock.module_live_tick had no breakdown.
            const auto hook_start = std::chrono::steady_clock::now();
            hooks.live_tick(scene, input.dt_seconds);
            rtperf::recordFast("runtime.clock.live_tick." + std::string(hooks.module),
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - hook_start).count());
        }
    }
    // After the game: what a rule wrote into the ledger shows in this frame. Without a running
    // game time stands, and changes made by a script or the panel still show.
    const double world_dt = input.live_mode && !input.ui_editing ? input.dt_seconds : 0.0;
    tickLivingWorld(scene, input.world, world_dt);
    if (scene.rigid_body_system) {
        if (Mech::hasActiveVehicles(scene)) {
            static bool s_trackSamplerInstalled = false;
            if (!s_trackSamplerInstalled) {
                Terrain::installTerrainTrackLayerSampler();
                s_trackSamplerInstalled = true;
            }
            scene.rigid_body_system->ensureSharedWorld();
        }
        Mech::setPhysicsWorld(scene, scene.rigid_body_system->joltWorld());
    }
    if (Mech::tickBeforePhysics(scene, world_dt)) result.render_updated = true;
    const bool has_vehicles = Mech::hasActiveVehicles(scene);
    if (!scene.anySimulationRuntimeEnabled() && !has_vehicles) {
        accumulator_ = 0.0f;
        interp_.alpha = 1.0f;
        interp_.interpolated_domains = 0;
        stats_.steps_last_tick = 0;
        if (tickSurfaces(scene, std::clamp(input.dt_seconds, 0.0f, 1.0f / 30.0f))) {
            result.render_updated = true;
            ++stats_.render_updates;
        }
        return result;
    }
    ++stats_.ticks;

    float dt = std::clamp(input.dt_seconds, 0.0f, 1.0f / 30.0f);
    {
        RTPERF_SCOPE("runtime.clock.domain_scheduler");
        RayTrophiSim::DomainScheduler::tick(scene, dt, RayTrophiSim::DomainScheduler::isLiveGameRuntime() && input.live_mode && !input.ui_editing);
    }

    // ---- Fixed-rate live stepping ------------------------------------------
    // Live free-run (not the timeline bake/scrub path, which keeps its own
    // frame-locked dt) advances in whole steps of 1/sim_hz. Real time banks in
    // the accumulator; at most max_steps_per_tick steps run per tick and the
    // surplus is dropped (slow motion, never a spiral of death). A tick that
    // banks less than one step runs NO simulation work at all: no GPU wait, no
    // step, no readback, no submit. Game rules and module live_tick hooks above
    // already ran every frame; only the solver is rate-limited.
    const bool fixed_rate_live = input.live_mode && !input.playing;
    int live_steps = 1;
    stats_.dropped_seconds_last_tick = 0.0;
    if (fixed_rate_live) {
        const float step_dt = liveStepSeconds();
        if (forced_single_step) {
            accumulator_ = 0.0f;
            interp_.alpha = 1.0f;
            live_steps = 1;
            dt = std::clamp(input.dt_seconds, 0.0f, 1.0f / 30.0f);
        } else {
            const float real_dt = std::isfinite(input.dt_seconds)
                ? std::clamp(input.dt_seconds, 0.0f, 0.25f) : 0.0f;
            const int max_steps = std::max(1, rate_.max_steps_per_tick);
            accumulator_ += real_dt;
            // Tolerance: a vsynced 60 Hz frame measuring 16.66 ms against a
            // 16.6667 ms step must not flip between 0 and 2 steps.
            const float eps = step_dt * 1.0e-3f;
            live_steps = 0;
            while (accumulator_ + eps >= step_dt && live_steps < max_steps) {
                accumulator_ -= step_dt;
                ++live_steps;
            }
            accumulator_ = std::max(accumulator_, 0.0f);
            if (accumulator_ + eps >= step_dt) {
                const float whole = std::floor((accumulator_ + eps) / step_dt) * step_dt;
                accumulator_ = std::max(accumulator_ - whole, 0.0f);
                stats_.dropped_seconds_last_tick = whole;
                stats_.dropped_seconds_total += whole;
            }
            const bool dropped = stats_.dropped_seconds_last_tick > 0.0;
            interp_.alpha = (rate_.interpolate && !dropped)
                ? std::clamp(accumulator_ / step_dt, 0.0f, 1.0f) : 1.0f;
        }
        interp_.enabled = rate_.interpolate;
        dt = step_dt;
        if (forced_single_step) dt = std::clamp(input.dt_seconds, 0.0f, 1.0f / 30.0f);
        // Frame numbers in live mode count FIXED steps, so the world's nominal
        // step must be the real one (msf.ignite sizes its frame span with it).
        scene.getSimulationWorld().setFixedTimestep(forced_single_step ? dt : step_dt);
        stats_.steps_last_tick = static_cast<std::uint32_t>(live_steps);
        stats_.live_steps_total += static_cast<std::uint64_t>(live_steps);
        if (live_steps == 0) {
            // A play->live edge is handled by the first stepping tick below
            // (previous_playing_ stays as it was until then).
            ++stats_.live_idle_ticks;
            stats_.last_live_mode = true;
            stats_.last_playing = false;
            result.render_updated = true;  // live mode: the viewer keeps presenting
            ++stats_.render_updates;
            // Wet paint and other timeless surfaces still run on wall time; they
            // need no solver fence (the no-runtime path above runs them without
            // one as well).
            tickSurfaces(scene, std::clamp(input.dt_seconds, 0.0f, 1.0f / 30.0f));
            const bool pt_active = Game::playtestActive();
            const float mech_alpha = (fixed_rate_live && pt_active)
                                         ? std::clamp(accumulator_ / step_dt, 0.0f, 1.0f)
                                         : interp_.alpha;
            if (Mech::applyInterpolatedVisuals(scene, mech_alpha)) {
                result.render_updated = true;
            }
            if (Mech::updateChaseCamera(scene, input.dt_seconds, mech_alpha, pt_active)) {
                result.render_updated = true;
            }
            const double idle_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - demo_frame_start).count();
            for (const auto& hooks : Game::registry().hooks()) {
                if (!Game::registry().isModuleEnabled(hooks.module)) continue;
                if (hooks.frame_end) hooks.frame_end(idle_ms, input.dt_seconds);
            }
            return result;
        }
    } else {
        accumulator_ = 0.0f;
        interp_.alpha = 1.0f;
        interp_.interpolated_domains = 0;
        stats_.steps_last_tick = 0;
    }
    // Vulkan RT samples live Gas fields directly from the simulation compute
    // buffers (device addresses, not a copied NanoVDB snapshot). The interactive
    // renderer may have two asynchronous frame slots still reading those buffers.
    // Do not let the next simulation step overwrite them until both RT reads have
    // completed. Queue ordering inside the simulation compute context alone cannot
    // protect a different render queue; the old race eventually presented as a
    // pause-independent TDR during particle-driven explosions.
    const bool play_to_pause_edge = previous_playing_ && !input.playing;
    const int resident_sim_frame = scene.simulationTimelineFrame();
    const bool paused_frame_replace = !input.live_mode && !input.playing &&
        resident_sim_frame >= 0 && input.timeline_frame != resident_sim_frame;
    auto* vulkan_render_backend = dynamic_cast<Backend::VulkanBackendAdapter*>(input.render_backend);
    if ((input.live_mode || input.playing || paused_frame_replace || play_to_pause_edge) &&
        vulkan_render_backend != nullptr) {
        vulkan_render_backend->waitForCompletion();
    }
    previous_playing_ = input.playing;

    // Timeline Start/End only changes the playback window. It must never
    // invalidate a settled melt/fluid state or jump a heavy RT scene to frame zero
    // merely because the generic UI settle gate just closed.
    if (!range_known_) {
        previous_start_ = input.timeline_start;
        previous_end_ = input.timeline_end;
        range_known_ = true;
    } else if (input.timeline_start != previous_start_ || input.timeline_end != previous_end_) {
        scene.preserveSimulationForTimelineRangeEdit();
        previous_start_ = input.timeline_start;
        previous_end_ = input.timeline_end;
    }

    // Timeline mode (Studio default): play bakes into the cache, scrub restores, a
    // stopped timeline stays frozen. Live mode: continuous free-run. ui_editing
    // defers cache invalidation until a dragged widget settles.
    // Deferred frame submit: the simulation step leaves its recording open,
    // wet paint below records into the same command buffer, and the tick ends
    // with ONE async submission. The context is re-read after the step because
    // the world may switch its backend during it (CPU <-> Vulkan).
    const bool defer_submit = input.defer_compute_submit;
    if (defer_submit) scene.getSimulationWorld().compute().setDeferFrameSubmit(true);
    {
        RTPERF_FRAME_SCOPE("simulation.timeline");
        scene.updateSimulationTimeline(input.timeline_frame, input.playing, dt, 24.0f,
                                       input.live_mode, input.ui_editing, live_steps);
        Mech::setLastPhysicsStepCount(fixed_rate_live ? live_steps : 1);
        if (Mech::tickAfterPhysics(scene, fixed_rate_live ? dt * static_cast<float>(live_steps) : dt)) {
            result.render_updated = true;
        }
        const bool pt_active = Game::playtestActive();
        const float mech_alpha = (fixed_rate_live && pt_active)
                                     ? std::clamp(accumulator_ / liveStepSeconds(), 0.0f, 1.0f)
                                     : interp_.alpha;
        if (Mech::applyInterpolatedVisuals(scene, mech_alpha)) {
            result.render_updated = true;
        }
        if (Mech::updateChaseCamera(scene, input.dt_seconds, mech_alpha, pt_active)) {
            result.render_updated = true;
        }
    }
    result.drove = true;
    ++stats_.driven_ticks;
    stats_.driven_seconds += fixed_rate_live ? dt * static_cast<float>(live_steps) : dt;
    stats_.last_dt_seconds = dt;
    stats_.last_live_mode = input.live_mode;
    stats_.last_playing = input.playing;

    result.step_error = RayTrophiSim::Fluid::gasInventoryStepError(scene);
    if (!result.step_error.empty()) {
        result.pause_requested = true;
    }
    stats_.last_step_error = result.step_error;

    // A fluid-affecting edit rewinds the sim to frame 0 instead of auto-resimming up
    // to a high parked frame. The rewind request is generated after the frame-change
    // fence above, so fence again before frame-zero restores mutate RT-visible
    // geometry. Moving the playhead is the caller's (it owns the timeline).
    if (scene.consumeSimRewindRequest()) {
        if (vulkan_render_backend != nullptr) {
            vulkan_render_backend->waitForCompletion();
        }
        scene.deferMeltDisplacementOnce();
        result.rewind_to_start = true;
        ++stats_.rewinds;
    }

    // Keep rendering only while the simulation actually changes (live mode, or a
    // baked/scrubbed frame). A frozen timeline lets the render converge and idle.
    result.render_updated = input.live_mode || scene.simulation_render_updated;
    // After the particle step, so this frame's contact events are stamped.
    if (tickSurfaces(scene, dt)) {
        result.render_updated = true;
    }
    if (defer_submit) {
        RTPERF_FRAME_SCOPE("simulation.compute_submit");
        auto& compute = scene.simulation_world.compute();
        compute.submitAsync();             // no-op when wet paint already submitted
        compute.setDeferFrameSubmit(false); // never leaks into a non-owner caller
    }
    if (result.render_updated) {
        ++stats_.render_updates;
    }
    const double frame_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - demo_frame_start).count();
    for (const auto& hooks : Game::registry().hooks()) {
        if (!Game::registry().isModuleEnabled(hooks.module)) continue;
        if (hooks.frame_end) hooks.frame_end(frame_ms, input.dt_seconds);
    }
    return result;
}

} // namespace AppRuntime
