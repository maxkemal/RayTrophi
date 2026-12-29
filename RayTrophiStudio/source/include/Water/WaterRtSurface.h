#pragma once

// Water V4 W3a: the ocean/lake surface the PATH TRACER sees.
//
// Before W3a a V4 body had no ray-traceable geometry at all (B1): the raster
// clipmap is drawn by a vertex shader, the closest-hit water branch needs a
// mesh hit, so a mesh-less ocean was simply absent from Rendered mode and
// render.start. The RT surface is the SAME clipmap the raster draws (same
// rings, same resolvability fades and fold limit, see water_rt_displace.comp
// vs water_clipmap.vert), displaced on the GPU into a BLAS that is refit
// inside the trace command buffer, plus a flat skirt out to the horizon.
//
// This header is platform independent: it plans which bodies get a grid,
// builds the rest mesh and carries the stats the IPC reports. The Vulkan
// side lives in WaterVulkanRenderer (displacement) and the RT backend
// (buffers, BLAS, TLAS instance).

#include "Water/WaterCascadeManager.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Water {

class WaterWorld;
struct WaterWaveSetTable;
struct RiverCurve;

// RT grids per scene. Each is a full clipmap + skirt (~10k vertices) and a
// BLAS refit per changed frame; four seas in one shot is already unusual.
inline constexpr uint32_t kWaterRtMaxBodies = 4u;
// TLAS customIndex of an RT water instance: this flag | body slot. The
// closest-hit shader branches on it (WATER_V4_RT_INSTANCE_FLAG, keep equal).
inline constexpr uint32_t kWaterRtInstanceFlag = 1u << 23;
// The clipmap both the raster and the RT surface use. The vertex shaders
// derive ring spacing from it: ring 0 spacing = 2 * half extent / resolution.
inline constexpr int kWaterClipmapRings = 9;
inline constexpr int kWaterClipmapResolution = 32;
inline constexpr float kWaterClipmapBaseHalfExtent = 6.0f;
// Skirt vertices carry this ring index: never displaced, always at elevation.
inline constexpr float kWaterRtSkirtRing = 255.0f;
// The skirt reaches this far from the camera (metres). The horizon of a
// camera 300 m above the sea is ~62 km away.
inline constexpr float kWaterRtSkirtHalfExtentMeters = 65536.0f;

struct WaterRtSurfaceBody {
    std::shared_ptr<const RiverCurve> river;
    uint64_t bodyId = 0;
    uint32_t bodySlot = 0;         // index into the RT body SSBO == index in world.bodies()
    uint32_t waveLayerBase = 0;    // wave set index * cascades
    float elevation = 0.0f;
    float peakWavelengthMeters = 0.0f; // max(wind peak, swell): drives the resolvability fades
    bool hasWaves = false;         // false: no wave set (flat surface, never displaced)
    bool infinite = true;          // Ocean; a Lake is clamped to its XZ bounds
    float boundsMinXZ[2] = {0.0f, 0.0f};
    float boundsMaxXZ[2] = {0.0f, 0.0f};
    float shoreWave[4] = {};       // W4a surf (ShoreWaveParams), see GpuWaterRtDisplacePush
};

struct WaterRtSurfacePlan {
    std::vector<WaterRtSurfaceBody> bodies;
    // Enabled Ocean/Lake/River bodies beyond kWaterRtMaxBodies or beyond the RT
    // body SSBO; they are reported, not silently dropped (K12 rule).
    std::vector<uint64_t> skippedBodies;
    // Changes with the RT body set, slots or a river curve edit,
    // i.e. when the TLAS must be rebuilt. Parameter edits only refit.
    uint64_t topologyKey = 0;
};

// Enabled Ocean, Lake and River bodies, in world order, at most kWaterRtMaxBodies.
WaterRtSurfacePlan planWaterRtSurfaces(const WaterWorld& world, const WaterWaveSetTable& sets);

struct WaterRtSurfaceMesh {
    std::vector<WaterClipmapVertex> vertices; // clipmap rings, then the skirt
    std::vector<uint32_t> indices;
    uint32_t clipmapVertexCount = 0;
};

// Built once: the raster clipmap plus a flat skirt from its outer ring to
// kWaterRtSkirtHalfExtentMeters (the raster surface ends at 98 km; a path
// tracer looking at the horizon would see sky under the sea).
const WaterRtSurfaceMesh& waterRtSurfaceMesh();

// What the RT backend actually built and refit, for water.rt_status. Written
// by the render thread, read by the IPC thread.
struct WaterRtSurfaceStats {
    bool hardwareRt = false;       // the RT device can trace at all
    bool wavesLive = false;        // RT wave textures are live (not the 1x1 fallback)
    bool displaceReady = false;    // water_rt_displace.spv loaded
    std::vector<uint64_t> bodies;  // bodies with a BLAS in the current TLAS
    std::vector<uint64_t> skippedBodies;
    uint32_t vertexCountPerBody = 0;
    uint32_t triangleCountPerBody = 0;
    uint32_t riverCount = 0;
    uint64_t riverBlasBuilds = 0;
    uint64_t prepassCount = 0;     // trace submissions that re-displaced + refit
    uint64_t tlasRebuilds = 0;     // topology changes that requested a TLAS rebuild
    double lastPrepassWaterTime = 0.0;
    std::string lastIssue;         // last reason the surface could not be built/refit
};

WaterRtSurfaceStats waterRtSurfaceStats();
void publishWaterRtSurfaceStats(const WaterRtSurfaceStats& stats);

} // namespace Water
