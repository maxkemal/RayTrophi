#include "Water/WaterRiverMesh.h"
#include "Water/WaterShoreline.h"

#include <algorithm>
#include <cmath>

namespace Water {

namespace {

float lerpF(float a, float b, float t) {
    return a + (b - a) * t;
}

Vec3 lerpV(const Vec3& a, const Vec3& b, float t) {
    return Vec3(lerpF(a.x, b.x, t), lerpF(a.y, b.y, t), lerpF(a.z, b.z, t));
}

Vec3 normalizeSafe(const Vec3& v, const Vec3& fallback) {
    const float lenSq = v.x * v.x + v.y * v.y + v.z * v.z;
    if (lenSq < 1e-8f) {
        return fallback;
    }
    const float inv = 1.0f / std::sqrt(lenSq);
    return Vec3(v.x * inv, v.y * inv, v.z * inv);
}

// Catmull-Rom interpolation across XZ with monotone Y to avoid vertical overshoot.
Vec3 catmullRomXZ(const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& p3, float t) {
    const float t2 = t * t;
    const float t3 = t2 * t;
    const auto cr = [&](float a, float b, float c, float d) {
        return 0.5f * ((2.0f * b) +
                       (-a + c) * t +
                       (2.0f * a - 5.0f * b + 4.0f * c - d) * t2 +
                       (-a + 3.0f * b - 3.0f * c + d) * t3);
    };
    const float smoothT = t2 * (3.0f - 2.0f * t);
    return Vec3(cr(p0.x, p1.x, p2.x, p3.x),
                lerpF(p1.y, p2.y, smoothT),
                cr(p0.z, p1.z, p2.z, p3.z));
}

} // namespace

WaterRiverMeshData buildRiverRibbonMesh(const WaterBody& riverBody,
                                        const WaterRiverMeshOptions& options) {
    WaterRiverMeshData out;
    if (riverBody.kind != WaterBodyKind::River || riverBody.riverPoints.size() < 2u) {
        return out;
    }

    const auto& pts = riverBody.riverPoints;
    const size_t n = pts.size();
    const size_t segCount = riverBody.riverClosed ? n : (n - 1u);
    const uint32_t sub = (std::max)(options.subdivisionsPerSegment, 1u);
    const uint32_t wSegs = (std::max)(options.widthSegments, 1u);
    const uint32_t cols = wSegs + 1u;

    struct RingSample {
        Vec3 center;
        Vec3 tangent;
        Vec3 right;
        float width;
        float depth;
        float speed;
        float foam;
        float waterfall;
        float along;
    };

    std::vector<RingSample> rings;
    rings.reserve(segCount * sub + 1u);

    float accumDist = 0.0f;
    Vec3 prevPos = pts.front().position;
    bool prevWasWaterfall = false;

    for (size_t seg = 0; seg < segCount; ++seg) {
        const size_t i1 = seg;
        const size_t i2 = (seg + 1u) % n;
        const size_t i0 = riverBody.riverClosed ? ((seg + n - 1u) % n) : (seg > 0u ? seg - 1u : 0u);
        const size_t i3 = riverBody.riverClosed ? ((seg + 2u) % n) : (std::min)(seg + 2u, n - 1u);

        const WaterRiverPoint& p0 = pts[i0];
        const WaterRiverPoint& p1 = pts[i1];
        const WaterRiverPoint& p2 = pts[i2];
        const WaterRiverPoint& p3 = pts[i3];

        const uint32_t startStep = (seg == 0u) ? 0u : 1u;
        for (uint32_t s = startStep; s <= sub; ++s) {
            const float t = static_cast<float>(s) / static_cast<float>(sub);
            const Vec3 pos = catmullRomXZ(p0.position, p1.position, p2.position, p3.position, t);

            if (!rings.empty()) {
                const float dx = pos.x - prevPos.x;
                const float dy = pos.y - prevPos.y;
                const float dz = pos.z - prevPos.z;
                accumDist += std::sqrt(dx * dx + dy * dy + dz * dz);
            }

            const float tNext = (std::min)(t + 0.02f, 1.0f);
            const float tPrev = (std::max)(t - 0.02f, 0.0f);
            const Vec3 nextP = catmullRomXZ(p0.position, p1.position, p2.position, p3.position, tNext);
            const Vec3 prevP = catmullRomXZ(p0.position, p1.position, p2.position, p3.position, tPrev);
            const Vec3 tangent = normalizeSafe(
                Vec3(nextP.x - prevP.x, nextP.y - prevP.y, nextP.z - prevP.z),
                Vec3(1.0f, 0.0f, 0.0f));
            const Vec3 right = normalizeSafe(
                Vec3(-tangent.z, 0.0f, tangent.x),
                Vec3(0.0f, 0.0f, 1.0f));

            const DualPhaseFlowSample flow = evaluateRiverFlowAndWaterfall(
                p1, p2, t, 0.0, riverBody.waterfallThresholdSlope);

            RingSample rs;
            rs.center = pos;
            rs.tangent = tangent;
            rs.right = right;
            rs.width = (std::max)(lerpF(p1.width, p2.width, t), 0.25f);
            rs.depth = (std::max)(lerpF(p1.depth, p2.depth, t), 0.05f);
            rs.speed = flow.speed;
            rs.foam = flow.foamIntensity;
            rs.waterfall = flow.waterfallFactor;
            rs.along = accumDist;
            rings.push_back(rs);

            // Detect base of waterfall to emit plunge-pool foam / VFX mist anchor.
            if (prevWasWaterfall && !flow.isWaterfall) {
                WaterPlungePool pool;
                pool.position = pos;
                pool.radiusMeters = (std::max)(rs.width * 0.75f, 2.0f);
                pool.intensity = std::clamp(flow.speed * 0.25f + 0.4f, 0.4f, 1.0f);
                out.plungePools.push_back(pool);
            }
            prevWasWaterfall = flow.isWaterfall;
            prevPos = pos;
        }
    }

    out.totalLengthMeters = accumDist;
    out.vertices.reserve(rings.size() * cols);
    for (const RingSample& rs : rings) {
        const float halfW = rs.width * 0.5f;
        for (uint32_t c = 0; c < cols; ++c) {
            const float u = static_cast<float>(c) / static_cast<float>(wSegs);
            const float lateral = (u - 0.5f) * 2.0f;
            const bool isBankEdge = (c == 0u || c == wSegs);
            const float edgeDrop = isBankEdge ? options.bankSkirtDropMeters : 0.0f;

            WaterRiverVertex v;
            v.posX = rs.center.x + rs.right.x * (lateral * halfW);
            v.posY = rs.center.y - edgeDrop;
            v.posZ = rs.center.z + rs.right.z * (lateral * halfW);
            v.alongMeters = rs.along;

            v.flowDirX = rs.tangent.x;
            v.flowDirY = rs.tangent.y;
            v.flowDirZ = rs.tangent.z;
            v.crossUV = u;

            // Taper depth smoothly down toward the river banks.
            const float bankProfile = (std::max)(0.0f, 1.0f - lateral * lateral);
            v.depth = rs.depth * (isBankEdge ? 0.02f : bankProfile);
            v.speed = rs.speed;
            v.foamPotential = rs.foam;
            v.waterfallFactor = rs.waterfall;
            out.vertices.push_back(v);
        }
    }

    if (rings.size() >= 2u) {
        out.indices.reserve((rings.size() - 1u) * wSegs * 6u);
        for (size_t r = 0; r + 1u < rings.size(); ++r) {
            for (uint32_t c = 0; c < wSegs; ++c) {
                const uint32_t i00 = static_cast<uint32_t>(r * cols + c);
                const uint32_t i10 = i00 + 1u;
                const uint32_t i01 = static_cast<uint32_t>((r + 1u) * cols + c);
                const uint32_t i11 = i01 + 1u;

                out.indices.push_back(i00);
                out.indices.push_back(i01);
                out.indices.push_back(i10);

                out.indices.push_back(i10);
                out.indices.push_back(i01);
                out.indices.push_back(i11);
            }
        }
    }

    return out;
}

} // namespace Water
