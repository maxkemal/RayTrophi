#include "RtSimulationTransport.h"
#include "Physics/SimDomainScheduler.h"
#include "RtApiInternal.h"
#include "scene_ui.h"
#include "UI/SimulationTransport.h"
#include "Core/RuntimeSimulationClock.h"
#include "globals.h"

#include <stdexcept>
#include "Api/RtApiSimGraph.h"

namespace rtapi {
namespace {
void requireTransportContext(bool mutation) {
    if (!g_ctx) {
        throw std::runtime_error("rtapi is not bound to a UIContext");
    }
    if (mutation && (renderJobActive() || rendering_in_progress.load())) {
        throw std::runtime_error("timeline transport is locked by the final render job");
    }
}
}

nlohmann::json timelineTransport() {
    requireTransportContext(false);
    SimCacheStatus cache;
    const auto result = simCacheStatus(cache);
    if (!result.ok) {
        throw std::runtime_error(result.error);
    }
    return {{"playing", ui.timeline.isPlaying()}, {"frame", ui.timeline.getCurrentFrame()},
        {"fps", g_ctx->render_settings.animation_fps},
        {"start_frame", g_ctx->render_settings.animation_start_frame},
        {"end_frame", g_ctx->render_settings.animation_end_frame},
        {"loop", ui.timeline.isLooping()},
        {"mode", g_sim_timeline_mode ? "timeline" : "live"},
        {"script_driving", g_ctx->scene.scriptDrivingPhysics()},
        {"cache", {{"valid", cache.valid}, {"baking", cache.baking},
            {"ram_frames", cache.ram_frames}, {"has_range", cache.has_range},
            {"first_frame", cache.first_frame}, {"last_frame", cache.last_frame},
            {"budget_reached", cache.budget_reached}}}};
}

nlohmann::json setTimelinePlaying(bool playing) {
    requireTransportContext(true);
    ui.timeline.setPlayback(*g_ctx, playing);
    return timelineTransport();
}

nlohmann::json setSimulationMode(const std::string& mode) {
    requireTransportContext(true);
    if (mode != "timeline" && mode != "live") {
        throw std::invalid_argument("mode must be timeline or live");
    }
    SimulationTransport::setTimelineMode(*g_ctx, mode == "timeline");
    return timelineTransport();
}

nlohmann::json simRuntimeConfig(const nlohmann::json& patch) {
    auto& clock = AppRuntime::simulationClock();
    auto next = clock.rateConfig();
    if (!patch.is_null() && !patch.is_object()) {
        throw std::invalid_argument("sim.runtime_config params must be an object");
    }
    bool mutation = false;
    bool reset_rate = false;
    nlohmann::json scheduler_patch = nlohmann::json::object(); // G1a domain scheduler limits
    if (patch.is_object()) {
        for (auto it = patch.begin(); it != patch.end(); ++it) {
            const std::string& key = it.key();
            const auto& value = it.value();
            if (key == "sim_hz") {
                if (!value.is_number()) throw std::invalid_argument("sim_hz must be a number");
                const double hz = value.get<double>();
                if (!(hz == 0.0 || (hz >= 1.0 && hz <= 1000.0))) {
                    throw std::invalid_argument("sim_hz must be 0 (automatic) or in [1, 1000]");
                }
                next.sim_hz = static_cast<float>(hz);
            } else if (key == "max_steps_per_tick") {
                if (!value.is_number_integer()) {
                    throw std::invalid_argument("max_steps_per_tick must be an integer");
                }
                const long long steps = value.get<long long>();
                if (steps < 1 || steps > 16) {
                    throw std::invalid_argument("max_steps_per_tick must be in [1, 16]");
                }
                next.max_steps_per_tick = static_cast<int>(steps);
            } else if (key == "interpolate") {
                if (!value.is_boolean()) throw std::invalid_argument("interpolate must be a boolean");
                next.interpolate = value.get<bool>();
            } else if (key == "max_active_domains" || key == "sim_budget_ms" ||
                       key == "pressure_check_interval" ||
                       key == "max_live_substeps" ||
                       key == "gpu_resident" ||
                       key == "budget_enforce" ||
                       key == "max_active_gas_domains" ||
                       key == "reset_to_tier_defaults") {
                if (key == "reset_to_tier_defaults") {
                    if (!value.is_boolean()) {
                        throw std::invalid_argument("reset_to_tier_defaults must be a boolean");
                    }
                    if (value.get<bool>()) reset_rate = true;
                }
                scheduler_patch[key] = value; // validated by DomainScheduler::applyConfig
            } else {
                throw std::invalid_argument("unknown sim.runtime_config field: " + key);
            }
            mutation = true;
        }
    }
    if (!scheduler_patch.empty()) {
        std::string scheduler_error;
        if (!RayTrophiSim::DomainScheduler::applyConfig(scheduler_patch, scheduler_error)) {
            throw std::invalid_argument(scheduler_error);
        }
    }
    if (mutation) {
        if (reset_rate) {
            next = {};
        }
        clock.rateConfig() = next;
        // Alpha is recomputed by the next tick; never leave a stale blend behind.
        clock.renderInterp().enabled = next.interpolate;
        if (!next.interpolate) clock.renderInterp().alpha = 1.0f;
    }
    const auto& config = clock.rateConfig();
    const auto& stats = clock.stats();
    const auto& interp = clock.renderInterp();
    return {{"scheduler", RayTrophiSim::DomainScheduler::configJson()},
            {"config", {{"sim_hz", config.sim_hz},
                        {"sim_hz_effective", 1.0f / clock.liveStepSeconds()},
                        {"step_seconds", clock.liveStepSeconds()},
                        {"max_steps_per_tick", config.max_steps_per_tick},
                        {"interpolate", config.interpolate}}},
            {"status", {{"steps_last_tick", stats.steps_last_tick},
                        {"steps_total", stats.live_steps_total},
                        {"idle_ticks", stats.live_idle_ticks},
                        {"dropped_seconds_total", stats.dropped_seconds_total},
                        {"dropped_seconds_last_tick", stats.dropped_seconds_last_tick},
                        {"accumulator_seconds", clock.accumulatorSeconds()},
                        {"alpha", interp.alpha},
                        {"interpolated_domains", interp.interpolated_domains}}}};
}
}
