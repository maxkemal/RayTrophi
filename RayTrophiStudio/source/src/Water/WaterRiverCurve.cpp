#include "Water/WaterRiverCurve.h"

#include "Water/WaterShoreline.h"
#include "Water/WaterWorld.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>

namespace Water {

namespace {

float lerpF(float a, float b, float t) { return a + (b - a) * t; }
Vec3 lerpV(const Vec3& a, const Vec3& b, float t) {
    return Vec3(lerpF(a.x, b.x, t), lerpF(a.y, b.y, t), lerpF(a.z, b.z, t));
}

Vec3 normalizeSafe(const Vec3& v, const Vec3& fallback) {
    const float lenSq = v.x * v.x + v.y * v.y + v.z * v.z;
    if (lenSq < 1e-12f) {
        return fallback;
    }
    const float inv = 1.0f / std::sqrt(lenSq);
    return Vec3(v.x * inv, v.y * inv, v.z * inv);
}

// Cubic between a and b; ma, mb are the end slopes per metre of `run`.
float hermite(float a, float b, float ma, float mb, float run, float t) {
    const float t2 = t * t, t3 = t2 * t;
    return a * (2.0f * t3 - 3.0f * t2 + 1.0f) + b * (3.0f * t2 - 2.0f * t3) +
           run * (ma * (t3 - 2.0f * t2 + t) + mb * (t3 - t2));
}

// Slope at a point between two reaches of lengths ha, hb and slopes da, db:
// smooth through the point, never past either value (no wells, no humps).
float monotoneSlope(float ha, float da, float hb, float db) {
    if (da * db <= 0.0f) return 0.0f;
    const float wa = 2.0f * hb + ha, wb = hb + 2.0f * ha;
    return (wa + wb) / (wa / da + wb / db);
}

// Slopes at both ends of one control segment, per metre of its level run.
struct SegmentSlopes {
    float x0 = 0.0f, z0 = 0.0f, y0 = 0.0f, w0 = 0.0f, d0 = 0.0f;
    float x1 = 0.0f, z1 = 0.0f, y1 = 0.0f, w1 = 0.0f, d1 = 0.0f;
};

RiverRing mixRings(const RiverRing& a, const RiverRing& b, float t) {
    RiverRing r;
    r.center = lerpV(a.center, b.center, t);
    r.tangent = normalizeSafe(lerpV(a.tangent, b.tangent, t), a.tangent);
    r.right = normalizeSafe(lerpV(a.right, b.right, t), a.right);
    r.width = lerpF(a.width, b.width, t);
    r.depth = lerpF(a.depth, b.depth, t);
    r.speed = lerpF(a.speed, b.speed, t);
    r.foam = lerpF(a.foam, b.foam, t);
    r.waterfall = lerpF(a.waterfall, b.waterfall, t);
    r.along = lerpF(a.along, b.along, t);
    r.fallen = lerpF(a.fallen, b.fallen, t);
    r.fallSeconds = lerpF(a.fallSeconds, b.fallSeconds, t);
    r.inFall = t < 0.5f ? a.inFall : b.inFall;
    return r;
}

float smooth01(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

std::mutex g_curveMutex;
std::shared_ptr<const RiverCurveTable> g_curveTable;
const WaterWorld* g_curveWorld = nullptr;

} // namespace

uint64_t riverCurveHash(const WaterBody& river) {
    uint64_t h = 0xcbf29ce484222325ull;
    auto add = [&h](float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        h = (h ^ u) * 0x100000001b3ull;
        h ^= h >> 29;
    };
    add(river.riverClosed ? 1.0f : 0.0f);
    add(river.waterfallThresholdSlope);
    for (const WaterRiverPoint& p : river.riverPoints) {
        add(p.position.x); add(p.position.y); add(p.position.z);
        add(p.width); add(p.depth); add(p.flowSpeed); add(p.froude); add(p.foamPotential);
    }
    return h == 0 ? 1 : h;
}

RiverCurve buildRiverCurve(const WaterBody& river) {
    RiverCurve out;
    out.bodyId = river.id;
    if (river.kind != WaterBodyKind::River || river.riverPoints.size() < 2u) {
        return out;
    }
    out.hash = riverCurveHash(river);
    out.closed = river.riverClosed;
    const auto& pts = river.riverPoints;
    const size_t n = pts.size();
    const size_t segCount = out.closed ? n : (n - 1u);

    auto chord = [&](size_t seg) {
        const Vec3& a = pts[seg].position;
        const Vec3& b = pts[(seg + 1u) % n].position;
        const float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };
    float total = 0.0f;
    for (size_t seg = 0; seg < segCount; ++seg) total += chord(seg);
    const float spacing = (std::max)(kRiverRingSpacingMeters,
                                     total / static_cast<float>(kRiverMaxRings));

    // Falls: runs of segments steeper than the threshold that drop far enough.
    const float threshold = (std::max)(river.waterfallThresholdSlope, 0.05f);
    auto run = [&](size_t seg) {
        const Vec3& a = pts[seg].position;
        const Vec3& b = pts[(seg + 1u) % n].position;
        return std::sqrt((b.x - a.x) * (b.x - a.x) + (b.z - a.z) * (b.z - a.z));
    };
    auto dropOf = [&](size_t seg) { return pts[seg].position.y - pts[(seg + 1u) % n].position.y; };
    std::vector<uint8_t> fallSeg(segCount, 0);
    for (size_t seg = 0; seg < segCount;) {
        size_t end = seg;
        float drop = 0.0f;
        while (end < segCount && dropOf(end) > 0.0f && dropOf(end) >= threshold * run(end)) drop += dropOf(end++);
        if (end == seg) { ++seg; continue; }
        if (drop >= kRiverMinFallDrop) std::fill(fallSeg.begin() + seg, fallSeg.begin() + end, uint8_t{1});
        seg = end;
    }

    // One cubic per segment. The run between two points is the parameter, so
    // unevenly spaced points neither loop nor bulge; height, width and depth
    // are monotone, so a steady slope stays a slope instead of a stair with a
    // level tread at every point.
    std::vector<SegmentSlopes> slopes(segCount);
    {
        auto runOf = [&](size_t seg) { return (std::max)(run(seg), 1e-3f); };
        auto rate = [&](size_t seg, auto&& field) {
            return (field(pts[(seg + 1u) % n]) - field(pts[seg])) / runOf(seg);
        };
        const auto fx = [](const WaterRiverPoint& p) { return p.position.x; };
        const auto fy = [](const WaterRiverPoint& p) { return p.position.y; };
        const auto fz = [](const WaterRiverPoint& p) { return p.position.z; };
        const auto fw = [](const WaterRiverPoint& p) { return p.width; };
        const auto fd = [](const WaterRiverPoint& p) { return p.depth; };
        for (size_t seg = 0; seg < segCount; ++seg) {
            SegmentSlopes& s = slopes[seg];
            s.x0 = s.x1 = rate(seg, fx); s.z0 = s.z1 = rate(seg, fz); s.y0 = s.y1 = rate(seg, fy);
        }
        for (size_t joint = 0; joint < segCount; ++joint) {
            // The point between segment `a` and segment `b`.
            const size_t b = joint;
            if (b == 0u && !out.closed) continue;
            const size_t a = (b + segCount - 1u) % segCount;
            const float ha = runOf(a), hb = runOf(b);
            const float w = monotoneSlope(ha, rate(a, fw), hb, rate(b, fw));
            const float d = monotoneSlope(ha, rate(a, fd), hb, rate(b, fd));
            slopes[a].w1 = slopes[b].w0 = w;
            slopes[a].d1 = slopes[b].d0 = d;
            if (fallSeg[a] || fallSeg[b]) {
                // A fall runs straight. The water beside it lines up with it,
                // unless it drops too steeply to have a heading.
                if (fallSeg[a] != fallSeg[b]) {
                    const size_t f = fallSeg[a] ? a : b;
                    if (run(f) > 0.3f) {
                        const float x = rate(f, fx), z = rate(f, fz);
                        if (fallSeg[a]) { slopes[b].x0 = x; slopes[b].z0 = z; }
                        else { slopes[a].x1 = x; slopes[a].z1 = z; }
                    }
                }
                continue;
            }
            const float ka = hb / (ha + hb), kb = ha / (ha + hb);
            slopes[a].x1 = slopes[b].x0 = rate(a, fx) * ka + rate(b, fx) * kb;
            slopes[a].z1 = slopes[b].z0 = rate(a, fz) * ka + rate(b, fz) * kb;
            slopes[a].y1 = slopes[b].y0 = monotoneSlope(ha, rate(a, fy), hb, rate(b, fy));
        }
        if (!out.closed) {
            // Open ends: the first and last reach keep bending the way they do.
            SegmentSlopes& s = slopes.front();
            s.x0 = 1.5f * rate(0, fx) - 0.5f * s.x1;
            s.z0 = 1.5f * rate(0, fz) - 0.5f * s.z1;
            SegmentSlopes& e = slopes.back();
            e.x1 = 1.5f * rate(segCount - 1u, fx) - 0.5f * e.x0;
            e.z1 = 1.5f * rate(segCount - 1u, fz) - 0.5f * e.z0;
        }
    }

    constexpr float kGravity = 9.81f;
    float along = 0.0f;
    double speedSum = 0.0;
    size_t speedCount = 0;
    float fallen = 0.0f, fallSeconds = 0.0f, lipSpeed = 0.0f, lipDepth = 0.0f, fallV2 = 0.0f;
    for (size_t seg = 0; seg < segCount; ++seg) {
        const size_t i2 = (seg + 1u) % n;
        const WaterRiverPoint& p1 = pts[seg];
        const WaterRiverPoint& p2 = pts[i2];
        const bool falls = fallSeg[seg] != 0;
        const bool lipHere = falls && (seg == 0u || !fallSeg[seg - 1u]);
        // Free water keeps its speed; water sliding down a rock face loses most of it.
        const float slope = dropOf(seg) / (std::max)(run(seg), 1e-3f);
        const float freeFall = lerpF(0.35f, 1.0f, std::clamp((slope - 0.65f) / 1.35f, 0.0f, 1.0f));
        const SegmentSlopes& sl = slopes[seg];
        const float h = (std::max)(run(seg), 1e-3f);
        auto pointAt = [&](float t) {
            Vec3 p(hermite(p1.position.x, p2.position.x, sl.x0, sl.x1, h, t),
                   hermite(p1.position.y, p2.position.y, sl.y0, sl.y1, h, t),
                   hermite(p1.position.z, p2.position.z, sl.z0, sl.z1, h, t));
            if (falls) {
                // Ballistic: constant horizontal speed from a level lip. The
                // spline would swing past the base of a near-vertical drop.
                // A fall made of several points bends at each of them.
                p.x = lerpF(p1.position.x, p2.position.x, t);
                p.z = lerpF(p1.position.z, p2.position.z, t);
                p.y = lerpF(p1.position.y, p2.position.y, lipHere ? t * t : t);
            }
            return p;
        };
        out.pointAlong.push_back(along);
        if (lipHere) {
            if (out.rings.empty()) {
                lipSpeed = (std::max)(p1.flowSpeed, 0.3f);
                lipDepth = (std::max)(p1.depth, 0.05f);
            } else {
                lipSpeed = (std::max)(out.rings.back().speed, 0.3f);
                lipDepth = out.rings.back().depth;
                out.rings.back().fallen = 0.0f;
                out.rings.back().fallSeconds = 0.0f;
            }
            fallen = fallSeconds = 0.0f;
            fallV2 = lipSpeed * lipSpeed;
            RiverFall f;
            f.alongLip = along;
            f.lip = p1.position;
            f.unitDischarge = lipDepth * lipSpeed;
            out.falls.push_back(f);
        }
        const uint32_t sub = static_cast<uint32_t>(
            std::clamp(std::ceil(chord(seg) / (falls ? (std::min)(spacing, kRiverFallRingSpacingMeters) : spacing)),
                       4.0f, 512.0f));
        for (uint32_t s = (seg == 0u) ? 0u : 1u; s <= sub; ++s) {
            const float t = static_cast<float>(s) / static_cast<float>(sub);
            const Vec3 pos = pointAt(t);
            float step = 0.0f, dropped = 0.0f;
            if (!out.rings.empty()) {
                const Vec3& q = out.rings.back().center;
                const float dx = pos.x - q.x, dy = pos.y - q.y, dz = pos.z - q.z;
                step = std::sqrt(dx * dx + dy * dy + dz * dz);
                dropped = (std::max)(-dy, 0.0f);
                along += step;
            }
            const Vec3 a = pointAt((std::max)(t - 0.02f, 0.0f));
            const Vec3 b = pointAt((std::min)(t + 0.02f, 1.0f));
            RiverRing r;
            r.center = pos;
            r.tangent = normalizeSafe(Vec3(b.x - a.x, b.y - a.y, b.z - a.z),
                                      out.rings.empty() ? Vec3(1.0f, 0.0f, 0.0f) : out.rings.back().tangent);
            // A vertical drop has no heading of its own: it keeps the lip's.
            const float level = std::sqrt(r.tangent.x * r.tangent.x + r.tangent.z * r.tangent.z);
            r.right = level < 0.02f && !out.rings.empty()
                ? out.rings.back().right
                : normalizeSafe(Vec3(-r.tangent.z, 0.0f, r.tangent.x), Vec3(0.0f, 0.0f, 1.0f));
            const DualPhaseFlowSample flow =
                evaluateRiverFlowAndWaterfall(p1, p2, t, 0.0, river.waterfallThresholdSlope);
            r.width = (std::max)(hermite(p1.width, p2.width, sl.w0, sl.w1, h, t), 0.25f);
            r.depth = (std::max)(hermite(p1.depth, p2.depth, sl.d0, sl.d1, h, t), 0.05f);
            r.speed = flow.speed;
            r.foam = flow.foamIntensity;
            r.waterfall = flow.waterfallFactor;
            r.along = along;
            if (falls) {
                const float before = std::sqrt(fallV2);
                fallV2 += 2.0f * kGravity * freeFall * dropped;
                const float now = std::sqrt(fallV2);
                fallen += dropped;
                fallSeconds += step / (std::max)(0.5f * (before + now), 0.1f);
                r.inFall = s > 0u;
                r.waterfall = r.inFall ? 1.0f : 0.0f;
                r.speed = now;
                r.depth = (std::max)(lipDepth * lipSpeed / now, 0.05f); // the sheet thins as it speeds up
            } else {
                r.waterfall = (std::min)(r.waterfall, 0.5f); // a steep rapid is not a curtain
                speedSum += r.speed;
                ++speedCount;
            }
            r.fallen = fallen;
            r.fallSeconds = fallSeconds;
            out.maxWidth = (std::max)(out.maxWidth, r.width);
            out.rings.push_back(r);
        }
        if (falls && (seg + 1u == segCount || !fallSeg[seg + 1u])) {
            const RiverRing& r = out.rings.back();
            RiverFall& f = out.falls.back();
            f.alongBase = along;
            f.base = r.center;
            f.right = r.right;
            f.forward = Vec3(r.right.z, 0.0f, -r.right.x);
            f.width = r.width;
            f.drop = fallen;
            f.flightSeconds = fallSeconds;
            f.impactSpeed = r.speed;
            f.poolRadius = std::clamp(0.5f + 0.35f * r.speed, 1.0f, 8.0f);
            f.strength = smooth01(1.5f, 9.0f, r.speed) * (0.35f + 0.65f * smooth01(0.02f, 0.5f, f.unitDischarge));
        }
    }
    out.pointAlong.push_back(along);
    out.length = along;
    out.meanSpeed = static_cast<float>(speedSum / static_cast<double>((std::max)(speedCount, size_t{1})));

    // Projection chunks and bounds.
    constexpr uint32_t kPairsPerChunk = 16u;
    const uint32_t pairs = static_cast<uint32_t>(out.rings.size()) - 1u;
    const float inf = std::numeric_limits<float>::max();
    out.minX = out.minZ = inf;
    out.maxX = out.maxZ = -inf;
    for (uint32_t b = 0; b < pairs; b += kPairsPerChunk) {
        RiverCurve::Chunk c;
        c.begin = b;
        c.end = (std::min)(b + kPairsPerChunk, pairs);
        c.minX = c.minZ = inf;
        c.maxX = c.maxZ = -inf;
        for (uint32_t i = c.begin; i <= c.end; ++i) {
            const RiverRing& r = out.rings[i];
            const float hw = r.width * 0.5f;
            c.minX = (std::min)(c.minX, r.center.x - hw); c.maxX = (std::max)(c.maxX, r.center.x + hw);
            c.minZ = (std::min)(c.minZ, r.center.z - hw); c.maxZ = (std::max)(c.maxZ, r.center.z + hw);
        }
        out.minX = (std::min)(out.minX, c.minX); out.maxX = (std::max)(out.maxX, c.maxX);
        out.minZ = (std::min)(out.minZ, c.minZ); out.maxZ = (std::max)(out.maxZ, c.maxZ);
        out.chunks.push_back(c);
    }
    return out;
}

RiverRing RiverCurve::at(float alongMeters) const {
    if (rings.empty()) return {};
    if (alongMeters <= rings.front().along) return rings.front();
    if (alongMeters >= rings.back().along) return rings.back();
    const auto it = std::upper_bound(rings.begin(), rings.end(), alongMeters,
                                     [](float v, const RiverRing& r) { return v < r.along; });
    const RiverRing& b = *it;
    const RiverRing& a = *(it - 1);
    return mixRings(a, b, (alongMeters - a.along) / (std::max)(b.along - a.along, 1e-6f));
}

bool projectToRiver(const RiverCurve& curve, float x, float z, RiverProjection& out) {
    if (!curve.valid() || x < curve.minX || x > curve.maxX || z < curve.minZ || z > curve.maxZ) {
        return false;
    }
    float best = std::numeric_limits<float>::max();
    uint32_t bestPair = 0;
    float bestT = 0.0f;
    bool hit = false;
    const uint32_t lastPair = static_cast<uint32_t>(curve.rings.size()) - 2u;
    for (const RiverCurve::Chunk& c : curve.chunks) {
        if (x < c.minX || x > c.maxX || z < c.minZ || z > c.maxZ) continue;
        for (uint32_t i = c.begin; i < c.end; ++i) {
            const RiverRing& a = curve.rings[i];
            const RiverRing& b = curve.rings[i + 1u];
            const float abx = b.center.x - a.center.x, abz = b.center.z - a.center.z;
            const float len2 = abx * abx + abz * abz;
            const float px = x - a.center.x, pz = z - a.center.z;
            const float raw = len2 > 1e-10f ? (px * abx + pz * abz) / len2 : 0.0f;
            // The ribbon ends square: nothing before the source or past the mouth.
            if (!curve.closed) {
                const float slack = 0.05f / (std::max)(std::sqrt(len2), 1e-4f);
                if ((i == 0u && raw < -slack) || (i == lastPair && raw > 1.0f + slack)) continue;
            }
            const float t = std::clamp(raw, 0.0f, 1.0f);
            const float dx = px - abx * t, dz = pz - abz * t;
            const float d2 = dx * dx + dz * dz;
            const float hw = 0.5f * lerpF(a.width, b.width, t);
            if (d2 <= hw * hw && d2 < best) {
                best = d2;
                bestPair = i;
                bestT = t;
                hit = true;
            }
        }
    }
    if (!hit) return false;
    out.ring = mixRings(curve.rings[bestPair], curve.rings[bestPair + 1u], bestT);
    const float side = (x - out.ring.center.x) * out.ring.right.x +
                       (z - out.ring.center.z) * out.ring.right.z;
    out.lateral = std::copysign(std::sqrt(best), side);
    out.cross01 = std::clamp(0.5f + out.lateral / out.ring.width, 0.0f, 1.0f);
    return true;
}

std::shared_ptr<const RiverCurve> RiverCurveTable::find(uint64_t bodyId) const {
    for (const auto& c : curves) {
        if (c->bodyId == bodyId) return c;
    }
    return nullptr;
}

std::shared_ptr<const RiverCurveTable> acquireRiverCurves(const WaterWorld& world) {
    std::lock_guard<std::mutex> lock(g_curveMutex);
    if (g_curveTable && g_curveWorld == &world && g_curveTable->layoutVersion == world.layoutVersion()) {
        return g_curveTable;
    }
    auto fresh = std::make_shared<RiverCurveTable>();
    fresh->layoutVersion = world.layoutVersion();
    for (const WaterBody& b : world.bodies()) {
        if (!b.enabled || b.kind != WaterBodyKind::River || b.riverPoints.size() < 2u) continue;
        std::shared_ptr<const RiverCurve> curve = g_curveTable ? g_curveTable->find(b.id) : nullptr;
        if (!curve || curve->hash != riverCurveHash(b)) {
            curve = std::make_shared<const RiverCurve>(buildRiverCurve(b));
        }
        if (curve->valid()) fresh->curves.push_back(std::move(curve));
    }
    g_curveTable = fresh;
    g_curveWorld = &world;
    return g_curveTable;
}

} // namespace Water
