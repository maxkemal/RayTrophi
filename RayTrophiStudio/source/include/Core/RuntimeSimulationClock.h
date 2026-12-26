#pragma once

#include <cstdint>
#include <string>

struct SceneData;
namespace Backend {
class IBackend;
}

class World;

namespace AppRuntime {

// The one simulation clock both executables drive (docs/dev/PLAYER_GAME_PAINT_ROOM.md
// step 1). It used to live inside SceneUI's draw pass, read ImGui's DeltaTime and
// widget state, and therefore never ran in the Player. Callers now pass every UI
// fact explicitly; the clock owns only simulation work.
struct SimulationClockInput {
    float dt_seconds = 0.0f;       // wall time since the previous tick; clamped to 1/30 s
    int timeline_frame = 0;        // parked playhead in live mode
    int timeline_start = 0;
    int timeline_end = 0;
    bool playing = false;
    bool live_mode = false;        // free run (games, Studio live preview) vs timeline bake/scrub
    bool ui_editing = false;       // Studio: a widget is being dragged, defer cache invalidation
    bool render_owns_sim = false;  // a sequence-render worker is the sole stepper
    // Vulkan RT backend that may still read simulation device buffers. Null for a
    // raster-only viewport. (The raster viewport DOES read them: GPU particles are
    // vertex-pulled from the simulation buffers and the wet-paint atlas is
    // sampled. It orders itself with a barrier at the start of its frame.)
    Backend::IBackend* render_backend = nullptr;
    // The scene's sky. The world calendar writes its sun while drive_sun is on.
    World* world = nullptr;
    // One async compute submission per tick instead of a host fence after the
    // simulation step plus a second submission for wet paint. Player only: on
    // its single graphics+compute queue that fence also waited for the render
    // frame queued ahead (PLAYER_ANDROID_PERF_PLAN, 2026-11-23 burst cost).
    bool defer_compute_submit = false;
};

struct SimulationClockResult {
    bool drove = false;            // the simulation timeline was driven this tick
    bool disk_bake_slice = false;  // a cooperative disk bake owned the tick
    bool render_updated = false;   // present a new frame / reset accumulation
    bool rewind_to_start = false;  // caller moves its playhead to timeline_start
    bool pause_requested = false;  // a step error stopped playback
    std::string step_error;
};

struct SimulationClockStats {
    std::uint64_t ticks = 0;          // tick() calls that found a simulation runtime
    std::uint64_t driven_ticks = 0;   // ticks that drove the simulation timeline
    std::uint64_t render_updates = 0;
    std::uint64_t rewinds = 0;
    double driven_seconds = 0.0;      // sum of clamped dt over driven ticks
    float last_dt_seconds = 0.0f;
    bool last_live_mode = false;
    bool last_playing = false;
    std::string last_step_error;
    // Fixed-rate live stepping (G1b).
    std::uint64_t live_steps_total = 0;     // stepOnce() calls issued by the live path
    std::uint64_t live_idle_ticks = 0;      // live ticks that ran zero steps (no GPU work)
    std::uint32_t steps_last_tick = 0;
    double dropped_seconds_total = 0.0;     // real time discarded by the step cap (slow motion)
    double dropped_seconds_last_tick = 0.0;
};

// Live (free-run) stepping policy. The sim advances in fixed steps of 1/sim_hz,
// at most max_steps_per_tick per tick; surplus accumulated time is dropped so a
// slow frame becomes slow motion instead of a spiral of death.
struct SimulationRateConfig {
    // 0 = automatic: 60 Hz, or 30 Hz on RuntimeQualityTier::MobileLowPower.
    float sim_hz = 0.0f;
    int max_steps_per_tick = 2;
    // Draw domain splat particles at lerp(previous step, current step, alpha).
    bool interpolate = true;
};

// What the render-side sync reads/writes. Owned by the clock, read by
// SceneData::syncDomainFluidParticleInstances (same thread as the tick).
struct SimulationRenderInterp {
    bool enabled = true;               // config.interpolate
    float alpha = 1.0f;                // effective: 1 when disabled / steps dropped / not live
    std::uint32_t interpolated_domains = 0;  // domains drawn interpolated in the last sync
};

class SimulationClock {
public:
    SimulationClockResult tick(SceneData& scene, const SimulationClockInput& input);
    const SimulationClockStats& stats() const {
        return stats_;
    }

    SimulationRateConfig& rateConfig() {
        return rate_;
    }
    const SimulationRateConfig& rateConfig() const {
        return rate_;
    }
    // Resolved step length in seconds (sim_hz 0 -> tier default).
    float liveStepSeconds() const;
    SimulationRenderInterp& renderInterp() {
        return interp_;
    }
    const SimulationRenderInterp& renderInterp() const {
        return interp_;
    }
    float accumulatorSeconds() const {
        return accumulator_;
    }

private:
    bool previous_playing_ = false;
    bool range_known_ = false;
    int previous_start_ = 0;
    int previous_end_ = 0;
    SimulationClockStats stats_;
    SimulationRateConfig rate_;
    SimulationRenderInterp interp_;
    float accumulator_ = 0.0f;
};

// Process-wide clock. Studio's SceneUI and the Player loop both tick this one, so
// the IPC runtime summary reports the same counters in either executable.
SimulationClock& simulationClock();

} // namespace AppRuntime
