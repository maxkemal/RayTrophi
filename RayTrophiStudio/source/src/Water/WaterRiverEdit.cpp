#include "Water/WaterRiverEdit.h"

#include "Water/WaterRiverCurve.h"
#include "Water/WaterWorld.h"

#include <algorithm>
#include <cmath>

namespace Water {

WaterEditState& waterEditState() {
    static WaterEditState state;
    return state;
}

void refreshWaterEditState() {
    WaterEditState& s = waterEditState();
    const WaterBody* body = WaterWorld::global().findBody(s.bodyId);
    if (!body) {
        s.bodyId = 0;
        s.point = -1;
        s.drawPoints = false;
        return;
    }
    if (body->kind != WaterBodyKind::River) {
        s.point = -1;
        s.drawPoints = false;
    } else if (s.point >= static_cast<int32_t>(body->riverPoints.size())) {
        s.point = -1;
    }
}

std::vector<float> riverPointAlong(const WaterBody& river) {
    return buildRiverCurve(river).pointAlong;
}

bool riverPointOnCurve(const WaterBody& river, float alongMeters, WaterRiverPoint& out, size_t& index) {
    const RiverCurve curve = buildRiverCurve(river);
    const std::vector<float>& at = curve.pointAlong;
    if (!curve.valid() || at.size() < 2u || !std::isfinite(alongMeters)) return false;
    const float along = std::clamp(alongMeters, 0.0f, curve.length);
    size_t seg = 0;
    while (seg + 2u < at.size() && at[seg + 1u] <= along) ++seg;
    const size_t n = river.riverPoints.size();
    const WaterRiverPoint& a = river.riverPoints[seg % n];
    const WaterRiverPoint& b = river.riverPoints[(seg + 1u) % n];
    const float t = std::clamp((along - at[seg]) / (std::max)(at[seg + 1u] - at[seg], 1e-4f), 0.0f, 1.0f);
    const auto mix = [t](float x, float y) { return x + (y - x) * t; };
    const RiverRing ring = curve.at(along);
    out = WaterRiverPoint{};
    out.position = ring.center;
    out.width = ring.width;
    // Not the ring's: a falling sheet is thinner and faster than its channel.
    out.depth = mix(a.depth, b.depth);
    out.flowSpeed = mix(a.flowSpeed, b.flowSpeed);
    out.discharge = mix(a.discharge, b.discharge);
    out.froude = mix(a.froude, b.froude);
    out.foamPotential = mix(a.foamPotential, b.foamPotential);
    index = seg + 1u;
    return true;
}

} // namespace Water
