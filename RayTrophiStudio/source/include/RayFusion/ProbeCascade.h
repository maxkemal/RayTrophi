#pragma once

// Cascaded probe windows: policy and pure math, no GPU types.
//
// Cascade 0 is the ordinary probe window (RayFusion::ProbeField, its own slots
// 0..kMaxProbeSlots-1). Cascades 1 and 2 are coarser windows of the same class
// that follow the camera and live behind it in the same texel buffer. They only
// exist while auto-fit runs the camera-local regime; a scene that fits one
// window, or a window the user placed, keeps exactly one cascade.
#include "RayFusion/ProbeField.h"

#include <atomic>
#include <string>
#include <vector>

namespace RayFusion {

constexpr uint32_t kMaxCascades = 3;
constexpr uint32_t kCoarseCascadeSlots = 2048;
constexpr uint32_t kTotalProbeSlots =
    kMaxProbeSlots + (kMaxCascades - 1u) * kCoarseCascadeSlots;

// Outer band (in cells) over which a cascade hands over to the next one, and
// over which the last one fades into the unoccluded-sky estimate.
constexpr float kCascadeBlendCells = 2.0f;
constexpr float kCascadeSkyFadeCells = 2.5f;
// The coarse windows are only six cells high: a two-cell band above and below
// would leave no height at which they answer fully.
constexpr float kCoarseVerticalFadeCells = 1.0f;
// Share of a point's interpolation weight that must come from measured probes
// before a cascade is trusted fully. Terrain buries the lower probes of most
// ground points, so this must stay well below one half.
constexpr float kCascadeFullValidShare = 0.25f;

struct CascadeSpec {
    std::array<uint32_t, 3> counts;
    float spacing;
};
// index 1: 108 x 36 x 108 m; index 2: 306 x 102 x 306 m.
inline CascadeSpec coarseCascadeSpec(uint32_t index) {
    return index <= 1u ? CascadeSpec{{18u, 6u, 18u}, 6.0f}
                       : CascadeSpec{{18u, 6u, 18u}, 17.0f};
}

inline uint32_t cascadeSlotBase(uint32_t index) {
    return index == 0u ? 0u : kMaxProbeSlots + (index - 1u) * kCoarseCascadeSlots;
}

// Distance at which the trace pass clamps its moments, and against which the
// consumer tests "open sky". The near window keeps the 6 m room-scale clamp;
// a coarse cell needs a clamp well beyond its own probe spacing or every
// surface would read as occluded from its neighbours.
constexpr float kNearMomentClamp = 6.0f;
inline float cascadeMomentClamp(uint32_t index, float spacing) {
    if (index == 0u) return kNearMomentClamp;
    const float scaled = 3.0f * spacing;
    return scaled > kNearMomentClamp ? scaled : kNearMomentClamp;
}

// 0 = auto, 1..3 = forced. Written by the API and the project loader.
inline std::atomic<int>& probeCascadeRequest() {
    static std::atomic<int> value{0};
    return value;
}

// How many cascades run: only the camera-local auto-fit window can be extended.
uint32_t activeCascadeCount(int request, bool cameraLocalAutoFit);

// Window placement for a camera-following grid, with one cell of hysteresis.
Cell followMinimum(const Grid& grid, const float position[3]);

// Consumer mirror of probe_field.glsl, for the isolated checks.
float cascadeEdgeWeight(const Grid& grid, const float point[3], float fadeCells,
                        float verticalFadeCells);
float cascadeConfidence(float edgeWeight, float validShare);
struct CascadeBlend {
    float weight[kMaxCascades]{};
    float sky = 1.0f;
};
CascadeBlend blendCascades(const float* confidence, uint32_t count);

// Splits one trace batch over the cascades.
struct CascadeNeed {
    uint32_t unfilled = 0;  // never measured
    uint32_t pending = 0;   // due for a trace (includes unfilled)
};
void splitCascadeBudget(const CascadeNeed* need, uint32_t count, uint32_t batch,
                        bool catchUp, uint32_t* out);

// Catch-up batch size from the measured cost of one probe: about
// kCatchUpTraceMs of GPU per batch, at most doubling from the previous batch.
constexpr float kCatchUpTraceMs = 1.0f;
constexpr uint32_t kCatchUpMaxProbes = 512;
constexpr uint32_t kCatchUpThreshold = 64;  // unfilled probes that start it
uint32_t catchUpBatch(double msPerProbe, uint32_t baseBatch, uint32_t previousBatch);

struct ProbeCascadeInfo {
    uint32_t index = 0;
    float spacing = 0.0f;
    uint32_t counts[3]{};
    float extentM[3]{};
    uint32_t valid = 0, total = 0, pending = 0;
    float fillSeconds = 0.0f;  // duration of the last completed refill
    bool filling = false;
};
struct ProbeCascadeStatus {
    uint32_t active = 0;
    std::string reason;
    uint32_t batchProbes = 0;  // probes in the last submitted batch
    std::vector<ProbeCascadeInfo> cascades;
};
void publishProbeCascadeStatus(const ProbeCascadeStatus& status);
ProbeCascadeStatus probeCascadeStatus();

} // namespace RayFusion
