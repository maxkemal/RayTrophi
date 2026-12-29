#include "RayFusion/ProbeCascade.h"

#include <algorithm>
#include <cmath>
#include <mutex>

namespace RayFusion {
namespace {
float smooth01(float x) {
    const float t = (std::min)((std::max)(x, 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
std::mutex statusMutex;
ProbeCascadeStatus publishedStatus;
} // namespace

uint32_t activeCascadeCount(int request, bool cameraLocalAutoFit) {
    if (!cameraLocalAutoFit) return 1u;
    if (request <= 0) return kMaxCascades;
    return (std::min)(static_cast<uint32_t>(request), kMaxCascades);
}

Cell followMinimum(const Grid& grid, const float position[3]) {
    Cell minimum = grid.minimum;
    for (int axis = 0; axis < 3; ++axis) {
        const int64_t cell =
            static_cast<int64_t>(std::floor(position[axis] / grid.spacing));
        const int64_t centred = cell - static_cast<int64_t>(grid.counts[axis] / 2);
        if (std::abs(centred - minimum[axis]) > 1 || cell < minimum[axis] ||
            cell >= minimum[axis] + static_cast<int64_t>(grid.counts[axis]))
            minimum[axis] = centred;
    }
    return minimum;
}

float cascadeEdgeWeight(const Grid& grid, const float point[3], float fadeCells,
                        float verticalFadeCells) {
    if (!(fadeCells > 0.0f) || !(verticalFadeCells > 0.0f)) return 1.0f;
    float inside = 1.0e30f;  // distance to the edge, in units of that axis' band
    for (int axis = 0; axis < 3; ++axis) {
        const float lo = (static_cast<float>(grid.minimum[axis]) + 0.5f) * grid.spacing;
        const float hi = (static_cast<float>(grid.minimum[axis]) +
                          static_cast<float>(grid.counts[axis]) - 0.5f) * grid.spacing;
        const float band = (axis == 1 ? verticalFadeCells : fadeCells) * grid.spacing;
        inside = (std::min)(inside, (std::min)(point[axis] - lo, hi - point[axis]) / band);
    }
    return smooth01(inside);
}

float cascadeConfidence(float edgeWeight, float validShare) {
    return edgeWeight * smooth01(validShare / kCascadeFullValidShare);
}

CascadeBlend blendCascades(const float* confidence, uint32_t count) {
    CascadeBlend out;
    for (uint32_t i = 0; i < count && i < kMaxCascades; ++i) {
        out.weight[i] = out.sky * confidence[i];
        out.sky -= out.weight[i];
    }
    return out;
}

void splitCascadeBudget(const CascadeNeed* need, uint32_t count, uint32_t batch,
                        bool catchUp, uint32_t* out) {
    for (uint32_t i = 0; i < count; ++i) out[i] = 0u;
    if (count == 0u || batch == 0u) return;
    if (!catchUp) {
        // Steady state: the near window keeps its whole budget, each coarse
        // window refreshes with an eighth of it on top.
        out[0] = (std::min)(batch, need[0].pending);
        for (uint32_t i = 1; i < count; ++i)
            out[i] = (std::min)((std::max)(1u, batch / 8u), need[i].pending);
        return;
    }
    // Holes read as open sky, and the widest window covers the most screen: fill
    // coarse to fine, keeping a quarter for the surroundings of the camera.
    const uint32_t reserve = need[0].unfilled ? (std::min)(batch / 4u, need[0].unfilled) : 0u;
    uint32_t left = batch;
    for (uint32_t i = count; i-- > 1u;) {
        const uint32_t take = (std::min)(need[i].unfilled, left > reserve ? left - reserve : 0u);
        out[i] = take;
        left -= take;
    }
    out[0] = (std::min)(left, need[0].pending);
    left -= out[0];
    for (uint32_t i = 1; i < count && left > 0u; ++i) {
        const uint32_t more = need[i].pending > out[i] ? need[i].pending - out[i] : 0u;
        const uint32_t take = (std::min)(more, left);
        out[i] += take;
        left -= take;
    }
}

uint32_t catchUpBatch(double msPerProbe, uint32_t baseBatch, uint32_t previousBatch) {
    uint32_t target = baseBatch * 2u;  // nothing measured yet
    if (msPerProbe > 0.0 && std::isfinite(msPerProbe)) {
        const double probes = static_cast<double>(kCatchUpTraceMs) / msPerProbe;
        target = probes >= kCatchUpMaxProbes ? kCatchUpMaxProbes
                                             : static_cast<uint32_t>(probes);
    }
    target = (std::min)(target, (std::max)(previousBatch, baseBatch) * 2u);
    return (std::min)((std::max)(target, baseBatch), kCatchUpMaxProbes);
}

void publishProbeCascadeStatus(const ProbeCascadeStatus& status) {
    std::lock_guard<std::mutex> lock(statusMutex);
    publishedStatus = status;
}

ProbeCascadeStatus probeCascadeStatus() {
    std::lock_guard<std::mutex> lock(statusMutex);
    return publishedStatus;
}

} // namespace RayFusion
