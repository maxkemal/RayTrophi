#include "Water/WaterRtSurface.h"

#include "Water/WaterShoreBake.h"
#include "Water/WaterRiverCurve.h"
#include "Water/WaterSpectrum.h"
#include "Water/WaterWaveSet.h"
#include "Water/WaterWorld.h"

#include <algorithm>
#include <mutex>

namespace Water {

namespace {

uint64_t mixKey(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

WaterRtSurfaceMesh buildRtSurfaceMesh() {
    WaterRtSurfaceMesh out;
    const WaterClipmapMesh clip = WaterCascadeManager::buildClipmapMesh(
        kWaterClipmapRings, kWaterClipmapResolution, kWaterClipmapBaseHalfExtent);
    out.vertices = clip.vertices;
    out.indices = clip.indices;
    out.clipmapVertexCount = static_cast<uint32_t>(out.vertices.size());

    // Skirt: the outermost ring's boundary loop, joined to a scaled copy of
    // itself at kWaterRtSkirtHalfExtentMeters. The inner loop REUSES the ring
    // vertices (displaced), so the skirt meets the waves without a crack;
    // the outer loop is flat at the body elevation (ring = kWaterRtSkirtRing).
    const int res = clip.ringResolution;
    const int side = res + 1;
    const uint32_t ringBase =
        static_cast<uint32_t>((clip.ringCount - 1) * side * side);
    auto vid = [&](int x, int z) { return ringBase + static_cast<uint32_t>(z * side + x); };

    // Counter-clockwise seen from +Y with x right, z up: bottom, right, top, left.
    std::vector<uint32_t> loop;
    loop.reserve(static_cast<size_t>(res) * 4u);
    for (int x = 0; x < res; ++x) loop.push_back(vid(x, 0));
    for (int z = 0; z < res; ++z) loop.push_back(vid(res, z));
    for (int x = res; x > 0; --x) loop.push_back(vid(x, res));
    for (int z = res; z > 0; --z) loop.push_back(vid(0, z));

    const float outerHalf = kWaterClipmapBaseHalfExtent *
                            static_cast<float>(1u << (clip.ringCount - 1));
    const float scale = kWaterRtSkirtHalfExtentMeters / outerHalf;
    const uint32_t farBase = static_cast<uint32_t>(out.vertices.size());
    for (uint32_t idx : loop) {
        WaterClipmapVertex v = out.vertices[idx];
        v.x *= scale;
        v.z *= scale;
        v.ringIndex = kWaterRtSkirtRing;
        v.morphFactor = 0.0f;
        out.vertices.push_back(v);
    }
    const uint32_t n = static_cast<uint32_t>(loop.size());
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t j = (i + 1u) % n;
        const uint32_t in0 = loop[i];
        const uint32_t in1 = loop[j];
        const uint32_t out0 = farBase + i;
        const uint32_t out1 = farBase + j;
        // Same (+Y facing) winding as the clipmap triangles.
        out.indices.insert(out.indices.end(), {in0, in1, out0});
        out.indices.insert(out.indices.end(), {in1, out1, out0});
    }
    return out;
}

std::mutex g_statsMutex;
WaterRtSurfaceStats g_stats;

} // namespace

WaterRtSurfacePlan planWaterRtSurfaces(const WaterWorld& world, const WaterWaveSetTable& sets) {
    WaterRtSurfacePlan plan;
    uint64_t key = 0x5157a7e3ull;
    std::shared_ptr<const RiverCurveTable> curves;
    const std::vector<WaterBody>& bodies = world.bodies();
    for (size_t i = 0; i < bodies.size(); ++i) {
        const WaterBody& b = bodies[i];
        if (!b.enabled ||
            (b.kind != WaterBodyKind::Ocean && b.kind != WaterBodyKind::Lake &&
             b.kind != WaterBodyKind::River)) {
            continue;
        }
        // The RT body SSBO holds kWaterMaxDrawnBodies records in world order;
        // the closest-hit shader reads the body through this slot.
        if (i >= kWaterMaxDrawnBodies || plan.bodies.size() >= kWaterRtMaxBodies) {
            plan.skippedBodies.push_back(b.id);
            continue;
        }
        WaterRtSurfaceBody rb;
        rb.bodyId = b.id;
        rb.bodySlot = static_cast<uint32_t>(i);
        if (b.kind == WaterBodyKind::River) {
            if (!curves) {
                curves = acquireRiverCurves(world);
            }
            rb.river = curves->find(b.id);
            if (!rb.river || rb.river->rings.size() < 2) {
                plan.skippedBodies.push_back(b.id);
                continue;
            }
            key = mixKey(key, rb.river->hash);
        }
        rb.elevation = b.elevation;
        rb.infinite = b.isInfinite || b.kind == WaterBodyKind::Ocean;
        rb.boundsMinXZ[0] = b.boundsMin.x;
        rb.boundsMinXZ[1] = b.boundsMin.z;
        rb.boundsMaxXZ[0] = b.boundsMax.x;
        rb.boundsMaxXZ[1] = b.boundsMax.z;
        // Overflow seas (beyond kWaterMaxWaveSets) are drawn with set 0, the
        // same rule the raster and the CPU query use.
        int set = sets.setForBody(b.id);
        if (set < 0 && waterBodyIsSpectral(b)) {
            set = 0;
        }
        if (set >= 0 && static_cast<size_t>(set) < sets.sets.size()) {
            const WaterSpectrumStats& st = sets.sets[static_cast<size_t>(set)].stats;
            rb.hasWaves = true;
            rb.waveLayerBase = static_cast<uint32_t>(set) * kWaterSpectrumCascades;
            rb.peakWavelengthMeters = static_cast<float>(
                (std::max)(st.peakWavelengthMeters, st.swellWavelengthMeters));
            const ShoreWaveParams sw = shoreWaveParams(b, st, world.timeSeconds());
            rb.shoreWave[0] = sw.breakerHeight;
            rb.shoreWave[1] = sw.period;
            rb.shoreWave[2] = sw.runup;
            rb.shoreWave[3] = sw.phase;
        }
        plan.bodies.push_back(rb);
        // Topology = which bodies have a BLAS, and in which slot. Elevation,
        // bounds and waves only change what the displacement writes.
        key = mixKey(key, b.id);
        key = mixKey(key, rb.bodySlot);
    }
    plan.topologyKey = plan.bodies.empty() ? 0ull : mixKey(key, plan.bodies.size());
    return plan;
}

const WaterRtSurfaceMesh& waterRtSurfaceMesh() {
    static const WaterRtSurfaceMesh mesh = buildRtSurfaceMesh();
    return mesh;
}

WaterRtSurfaceStats waterRtSurfaceStats() {
    std::lock_guard<std::mutex> lock(g_statsMutex);
    return g_stats;
}

void publishWaterRtSurfaceStats(const WaterRtSurfaceStats& stats) {
    std::lock_guard<std::mutex> lock(g_statsMutex);
    g_stats = stats;
}

} // namespace Water
