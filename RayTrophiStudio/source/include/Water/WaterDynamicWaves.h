#pragma once

// Water V4 W4b: dynamic waves (wakes, footsteps, impacts, rain rings).
//
// CPU side, no Vulkan: the wake-source registry the game feeds (rigid bodies,
// the player, scripts), the rain rate, the stats the renderer publishes and
// the readback mailbox the API reads. The GPU side is WaterVulkanDynamic.cpp
// + shaders/water/water_dynamic_step.comp; the surface samples the field in
// water_clipmap.vert / water_raster_slw.frag (shaders/water/water_dynamic.glsl).
//
// ★ The field is a world-locked TOROIDAL grid around the camera: world cell w
//   lives in texel (w mod kWaterDynamicRes). The window scrolls with the
//   camera without copying; cells that scroll in start flat. A ripple stays
//   where it was made while the camera moves (W4 acceptance).
// ★ Stepped at a FIXED kWaterDynamicStepSeconds from the water clock (an
//   accumulator, at most kWaterDynamicMaxStepsPerFrame per frame), so a wake
//   moves at the same speed at 30 and 120 FPS. A held clock holds it; a jump
//   (scrub, loop, > 0.25 s) resets it: the field is history, not a function
//   of time.
// ★ Raster only (W4b). The path tracer does not see wakes yet.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace Water {

// Must equal WATER_DYN_RES / WATER_DYN_CELL / WATER_DYN_SPONGE_CELLS (water_dynamic.glsl).
inline constexpr uint32_t kWaterDynamicRes = 256u;
inline constexpr float kWaterDynamicCellMeters = 0.25f;
inline constexpr float kWaterDynamicSpanMeters = kWaterDynamicRes * kWaterDynamicCellMeters; // 64 m
inline constexpr float kWaterDynamicSpongeCells = 12.0f;
inline constexpr double kWaterDynamicStepSeconds = 1.0 / 60.0;
inline constexpr uint32_t kWaterDynamicMaxStepsPerFrame = 4u;
inline constexpr uint32_t kWaterDynamicMaxSources = 64u;   // per frame, nearest to the camera
inline constexpr float kWaterDynamicQuietSeconds = 15.0f;  // keep stepping this long after the last source
inline constexpr float kWaterDynamicMaxWaveSpeed = 2.2f;   // m/s cap on sqrt(g h)
inline constexpr float kWaterDynamicBaseDamping = 0.4f;    // 1/s

// River currents handed to the step (W6a): a coarse velocity grid around the
// camera, refilled only when its snapped origin, a river or its flow changes.
// Must equal WATER_CURRENT_RES / WATER_CURRENT_CELL (water_dynamic_step.comp).
inline constexpr uint32_t kWaterCurrentRes = 64u;
inline constexpr float kWaterCurrentCellMeters = 1.25f;  // 80 m: the window + the snap
inline constexpr float kWaterCurrentSnapMeters = 5.0f;

// One body touching the water at `time` (water seconds). The GPU moves it
// along its velocity inside the frame's steps.
struct WaterWakeSource {
    uint64_t id = 0;
    float x = 0.0f;
    float z = 0.0f;
    float radius = 0.5f;     // horizontal radius (m)
    float depth = 0.0f;      // submerged depth (m)
    float depthRate = 0.0f;  // d(depth)/dt (m/s): > 0 plunging, < 0 lifting out
    float vx = 0.0f;         // horizontal velocity (m/s)
    float vz = 0.0f;
    double time = 0.0;
};

// GPU ABI (std430), water_dynamic_step.comp WaterWakeSourceGpu.
struct alignas(16) GpuWaterWakeSource {
    float posRadiusDepth[4] = {}; // x, z, radius, depth at timeRel
    float velRateTime[4] = {};    // vx, vz, depthRate, timeRel (s, relative to the frame's water time)
};
static_assert(sizeof(GpuWaterWakeSource) == 32, "water_dynamic_step.comp WaterWakeSourceGpu");

// Push constants of water_dynamic_step.comp.
struct alignas(16) GpuWaterDynamicPush {
    int32_t origin[2] = {};
    int32_t prevOrigin[2] = {};
    float shoreRegion[4] = {};
    float stepSeconds = 0.0f;
    float gravity = 9.81f;
    float maxWaveSpeed = kWaterDynamicMaxWaveSpeed;
    float baseDamping = kWaterDynamicBaseDamping;
    float defaultDepth = 10.0f;
    float foamDecay = 0.45f;
    float stepTimeRel = 0.0f;
    uint32_t sourceCount = 0;
    uint32_t flags = 0;       // 1 = reset, 2 = simulate (else scroll only), 4 = river currents
    uint32_t sourceBase = 0;
    float currentOrigin[2] = {}; // world XZ of the currents grid's node (0, 0)
};
static_assert(sizeof(GpuWaterDynamicPush) == 80, "water_dynamic_step.comp push layout");

// Fills kWaterCurrentRes^2 x (vx, vz, depth, 1 = river) from the world's rivers.
// Returns the number of nodes a river covers. Row = z, column = x.
class WaterWorld;
uint32_t fillRiverCurrents(const WaterWorld& world, float originX, float originZ, float* out);

// Source ids: kind in the top byte, so producers never collide.
enum class WaterWakeKind : uint8_t { RigidBody = 1, Player = 2, Script = 3, Plunge = 4 };
inline uint64_t waterWakeId(WaterWakeKind kind, uint64_t local) {
    return (static_cast<uint64_t>(kind) << 56) | (local & 0x00FFFFFFFFFFFFFFull);
}

// Any thread. A body spanning [bottomY, topY] with centre (x, z): the
// submerged depth is read from the water surface (Water::queryWaterAt);
// depth rate comes from the previous report of the same id (or -vy when the
// clock did not move). A body out of the water is forgotten after its last
// report at depth 0 (lifting out makes waves too). No-op without water bodies.
void reportWakeBody(uint64_t id, float x, float z, float bottomY, float topY, float radius,
                    float vx, float vy, float vz);

// A scripted body (IPC water.add_wake): plunges to `depth` over `rampSeconds`,
// moves at (vx, vz) and is removed after `durationSeconds` of water time.
struct ScriptedWake {
    float x = 0.0f;
    float z = 0.0f;
    float radius = 0.5f;
    float depth = 0.3f;
    float vx = 0.0f;
    float vz = 0.0f;
    float durationSeconds = 0.5f;
    float rampSeconds = 0.15f;
};
uint64_t addScriptedWake(const ScriptedWake& wake);

// Renderer, once per frame: the live sources at `waterTime` (stale reports
// and finished scripted wakes are dropped), nearest kWaterDynamicMaxSources
// to the camera within the window.
size_t collectWakeSources(double waterTime, float cameraX, float cameraZ,
                          std::vector<WaterWakeSource>& out);
size_t registeredWakeSources();
void clearWakeSources();

// Rain reaching the ground (mm/h, 0 for snow), published by the backend
// with the cloud state. Drives the analytic rain rings.
void setSurfaceRainRate(float mmPerHour);
float surfaceRainRate();
// Share of ring cells holding a drop per cycle for a rain rate.
float rainRingIntensity(float mmPerHour);

// What the renderer did last frame (water.dynamic_status).
struct WaterDynamicStats {
    bool ready = false;            // pipeline and images exist
    bool active = false;           // stepping (a source in the last kWaterDynamicQuietSeconds)
    uint64_t stepsTotal = 0;
    uint64_t resets = 0;
    uint64_t scrolls = 0;
    uint32_t lastFrameSteps = 0;
    uint32_t lastFrameSources = 0;
    uint32_t riverCurrentNodes = 0; // currents nodes a river covers (0 = no river here)
    int32_t originCell[2] = {};    // window origin cell
    double lastStepWaterTime = 0.0;
    float quietSecondsLeft = 0.0f;
    std::string lastIssue;
};
void publishWaterDynamicStats(const WaterDynamicStats& stats);
WaterDynamicStats waterDynamicStats();

// Readback of the whole field (API asks, the next recorded frame copies,
// published once that frame retired).
struct WaterDynamicProbeResult {
    bool valid = false;
    uint64_t serial = 0;
    uint64_t request = 0;
    double waterTime = 0.0;
    int32_t originCell[2] = {};
    bool active = false;
    // kWaterDynamicRes^2 x (h, v, foam, 0), TEXEL order (toroidal).
    std::shared_ptr<const std::vector<float>> texels;
};

// Values at a world point from a probe result; false outside its window.
bool sampleWaterDynamicProbe(const WaterDynamicProbeResult& r, float x, float z,
                             float& height, float& velocity, float& foam);

class WaterDynamicProbeMailbox {
public:
    static WaterDynamicProbeMailbox& global();
    uint64_t arm();
    bool takeRequest(uint64_t& outRequest); // renderer
    void publish(const WaterDynamicProbeResult& result);
    bool pending() const;
    WaterDynamicProbeResult latest() const;

private:
    WaterDynamicProbeMailbox() = default;
    mutable std::mutex mutex_;
    uint64_t nextRequest_ = 1;
    uint64_t armed_ = 0;      // 0 = nothing requested
    bool taken_ = false;      // copy recorded, waiting for its frame to retire
    WaterDynamicProbeResult latest_;
};

} // namespace Water
