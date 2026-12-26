#include "Water/WaterRiverMesh.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace Water {

namespace {

// How far each side of a ring may reach before the bend folds it over its
// neighbours: metres on the -right and +right side.
struct BendReach { float minus = 1e9f, plus = 1e9f; };

std::vector<BendReach> bendReach(const RiverCurve& curve) {
    const std::vector<RiverRing>& r = curve.rings;
    const size_t n = r.size();
    std::vector<float> bend(n, 0.0f);   // d(right)/ds along the heading, 1/m
    for (size_t i = 0; i < n; ++i) {
        const RiverRing& a = r[i > 0u ? i - 1u : i];
        const RiverRing& b = r[(std::min)(i + 1u, n - 1u)];
        const float dx = b.center.x - a.center.x, dz = b.center.z - a.center.z;
        const float level = std::sqrt(dx * dx + dz * dz);
        if (level < 1e-3f) continue;
        // heading = right turned a quarter: (right.z, -right.x)
        bend[i] = ((b.right.x - a.right.x) * r[i].right.z - (b.right.z - a.right.z) * r[i].right.x) / level;
    }
    std::vector<BendReach> out(n);
    // The tightest bend within half a width decides, so the edge stays smooth.
    for (size_t i = 0; i < n; ++i) {
        const float reach = 0.5f * r[i].width;
        float lo = 0.0f, hi = 0.0f;
        auto look = [&](size_t j) {
            const float fade = 1.0f - std::fabs(r[j].along - r[i].along) / reach;
            if (fade <= 0.0f) return false;
            lo = (std::max)(lo, bend[j] * fade);
            hi = (std::max)(hi, -bend[j] * fade);
            return true;
        };
        for (size_t j = i; j < n && look(j); ++j) {}
        for (size_t j = i; j-- > 0u && look(j);) {}
        if (lo > 1e-4f) out[i].minus = 0.92f / lo;
        if (hi > 1e-4f) out[i].plus = 0.92f / hi;
    }
    return out;
}

} // namespace

WaterRiverMeshData buildRiverRibbonMesh(const RiverCurve& curve,
                                        const WaterRiverMeshOptions& options) {
    WaterRiverMeshData out;
    if (!curve.valid()) {
        return out;
    }
    const uint32_t wSegs = options.widthSegments > 0u
        ? options.widthSegments
        : static_cast<uint32_t>(std::clamp(std::ceil(curve.maxWidth / 0.5f), 4.0f, 48.0f));
    const uint32_t cols = wSegs + 1u;
    const float invLength = 1.0f / (std::max)(curve.length, 1e-3f);

    out.totalLengthMeters = curve.length;
    out.vertices.reserve(curve.rings.size() * cols);
    const std::vector<BendReach> reach = bendReach(curve);
    for (size_t ringIndex = 0; ringIndex < curve.rings.size(); ++ringIndex) {
        const RiverRing& rs = curve.rings[ringIndex];
        const float halfW = rs.width * 0.5f;
        // Inside a bend tighter than the river is wide the ribbon ends at the
        // centre of the bend: past it lies water that other rings already draw.
        const float lo = -(std::min)(halfW, reach[ringIndex].minus);
        const float hi = (std::min)(halfW, reach[ringIndex].plus);
        for (uint32_t c = 0; c < cols; ++c) {
            const float metres = lo + (hi - lo) * static_cast<float>(c) / static_cast<float>(wSegs);
            const float lateral = metres / halfW;
            const float u = std::clamp(0.5f + 0.5f * lateral, 0.0f, 1.0f);
            const bool isBankEdge = std::fabs(lateral) > 0.999f;
            const float edgeDist01 = (std::max)(0.0f, 1.0f - std::fabs(lateral));
            const float bankTaper = 1.0f - std::clamp(edgeDist01 / 0.14f, 0.0f, 1.0f);
            const float smoothSkirt = bankTaper * bankTaper * (3.0f - 2.0f * bankTaper);

            WaterRiverVertex v;
            v.posX = rs.center.x + rs.right.x * (lateral * halfW);
            v.posY = rs.center.y - options.bankSkirtDropMeters * smoothSkirt * (1.0f - rs.waterfall);
            v.posZ = rs.center.z + rs.right.z * (lateral * halfW);
            v.alongMeters = rs.along;
            // The shader takes the across direction from the horizontal part of
            // the tangent: a vertical drop keeps a trace of its heading.
            const float lean = rs.inFall ? 0.05f : 0.0f;
            v.flowDirX = rs.tangent.x + rs.right.z * lean;
            v.flowDirY = rs.tangent.y;
            v.flowDirZ = rs.tangent.z - rs.right.x * lean;
            v.crossUV = u;
            // Authored channel profile: smooth shallow taper into the bank skirt.
            const float channelProfile = (std::max)(0.0f, 1.0f - lateral * lateral);
            v.depth = isBankEdge ? 0.0f : rs.depth * channelProfile * (1.0f - 0.65f * smoothSkirt);
            v.speed = rs.speed;
            v.foamPotential = rs.foam;
            v.waterfallFactor = rs.waterfall;
            v.widthMeters = rs.width;
            v.along01 = rs.along * invLength;
            v.fallSeconds = rs.fallSeconds;
            v.fallenMeters = rs.fallen;
            out.vertices.push_back(v);
        }
    }

    out.indices.reserve((curve.rings.size() - 1u) * wSegs * 6u);
    for (size_t r = 0; r + 1u < curve.rings.size(); ++r) {
        for (uint32_t c = 0; c < wSegs; ++c) {
            const uint32_t i00 = static_cast<uint32_t>(r * cols + c);
            const uint32_t i10 = i00 + 1u;
            const uint32_t i01 = static_cast<uint32_t>((r + 1u) * cols + c);
            const uint32_t i11 = i01 + 1u;
            out.indices.insert(out.indices.end(), {i00, i01, i10, i10, i01, i11});
        }
    }
    return out;
}

} // namespace Water
