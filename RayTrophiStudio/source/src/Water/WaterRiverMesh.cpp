#include "Water/WaterRiverMesh.h"

#include <algorithm>
#include <cmath>

namespace Water {

WaterRiverMeshData buildRiverRibbonMesh(const RiverCurve& curve,
                                        const WaterRiverMeshOptions& options) {
    WaterRiverMeshData out;
    if (!curve.valid()) {
        return out;
    }
    const uint32_t wSegs = options.widthSegments > 0u
        ? options.widthSegments
        : static_cast<uint32_t>(std::clamp(std::ceil(curve.maxWidth / kRiverRingSpacingMeters), 4.0f, 32.0f));
    const uint32_t cols = wSegs + 1u;
    const float invLength = 1.0f / (std::max)(curve.length, 1e-3f);

    out.totalLengthMeters = curve.length;
    out.vertices.reserve(curve.rings.size() * cols);
    for (const RiverRing& rs : curve.rings) {
        const float halfW = rs.width * 0.5f;
        for (uint32_t c = 0; c < cols; ++c) {
            const float u = static_cast<float>(c) / static_cast<float>(wSegs);
            const float lateral = (u - 0.5f) * 2.0f;
            const bool isBankEdge = (c == 0u || c == wSegs);

            WaterRiverVertex v;
            v.posX = rs.center.x + rs.right.x * (lateral * halfW);
            v.posY = rs.center.y - (isBankEdge ? options.bankSkirtDropMeters * (1.0f - rs.waterfall) : 0.0f);
            v.posZ = rs.center.z + rs.right.z * (lateral * halfW);
            v.alongMeters = rs.along;
            // The shader takes the across direction from the horizontal part of
            // the tangent: a vertical drop keeps a trace of its heading.
            const float lean = rs.inFall ? 0.05f : 0.0f;
            v.flowDirX = rs.tangent.x + rs.right.z * lean;
            v.flowDirY = rs.tangent.y;
            v.flowDirZ = rs.tangent.z - rs.right.x * lean;
            v.crossUV = u;
            // Authored channel profile: used where no ground was baked.
            v.depth = rs.depth * (isBankEdge ? 0.02f : (std::max)(0.0f, 1.0f - lateral * lateral));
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
