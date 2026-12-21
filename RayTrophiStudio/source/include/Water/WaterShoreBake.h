#pragma once

// W4a: the shore field baked from the SCENE (terrain, rocks, piers - any
// static mesh), so shore foam, contact foam around obstacles and depth-limited
// waves come from real geometry instead of the screen-space water thickness.
//
// What a mesh contributes, per grid node (node-centred grid, one field for
// the primary ocean/lake):
//   * contour  - every triangle that crosses the water plane marks the cells
//                along its plane intersection segment as land. This is what
//                catches vertical walls (pier legs, cliffs, boat hulls at rest)
//                that cover no cell centre in a top-down projection.
//   * ground   - the highest surface point at or below waterY + kBandAbove
//                (a rock just breaking the surface is land, a bridge deck high
//                above is not). Below the waterline it is the sea bed, so
//                depth = waterY - ground.
// Dynamic and kinematic rigid bodies, trigger volumes, NPCs and hidden objects
// are skipped: they move, their foam is wakes (W4b), not shore.
// The node heights are handed to buildShoreFieldFromHeightmap (depth, chamfer
// SDF, shore normal, wetness) and published on WaterInteractionQueue.

#include <cstdint>
#include <string>

struct SceneData;

namespace Water {

struct WaterBody;
struct WaterSpectrumStats;

// Ground up to this height above the still water is baked exactly (the
// field's signed depth); higher ground reads as "at least this high". The
// swash run-up is capped below it so the water never climbs past what the
// field knows.
inline constexpr float kShoreBandAboveMeters = 3.0f;
inline constexpr float kShoreRunupCapMeters = 0.8f * kShoreBandAboveMeters;

// Surf the shader draws (water_shore_field.glsl waterSurfAt), from the body's
// sea state - not constants: a calm lake laps, a storm sea throws bores.
//   breakerHeight Hb = Hm0 * (0.5 + 0.5 * shoaling_strength)
//   period T         = energy-weighted mean of wind sea and swell periods
//   runup R          = swash_strength * Hb, capped at kShoreRunupCapMeters
//   phase            = water time * time_scale / T (wrapped), the wave count
struct ShoreWaveParams {
    float breakerHeight = 0.0f;
    float period = 0.0f;
    float runup = 0.0f;
    float phase = 0.0f;
};
ShoreWaveParams shoreWaveParams(const WaterBody& body, const WaterSpectrumStats& stats,
                                double waterTimeSeconds);

struct WaterShoreBakeStats {
    uint64_t bakes = 0;              // completed bakes (field or "nothing to bake")
    uint64_t fieldVersion = 0;       // WaterInteractionQueue shore field version published
    bool hasField = false;
    uint64_t bodyId = 0;             // body the field belongs to (primary ocean/lake)
    float waterElevation = 0.0f;
    uint32_t width = 0;
    uint32_t height = 0;
    float cellMeters = 0.0f;
    float originX = 0.0f;
    float originZ = 0.0f;
    float sizeX = 0.0f;
    float sizeZ = 0.0f;
    bool regionClamped = false;      // shoreline extent exceeded kMaxSpanMeters
    uint32_t meshesScanned = 0;
    uint32_t meshesSkipped = 0;      // dynamic / hidden / trigger / NPC
    uint32_t terrainsSampled = 0;    // terrains read from their heightmap, not triangles
    uint64_t trianglesUsed = 0;      // triangles that touched the band
    uint64_t contourSegments = 0;    // water-plane crossings rasterised
    uint32_t landNodes = 0;
    uint32_t waterNodes = 0;
    double milliseconds = 0.0;
    std::string lastIssue;           // why there is no field, empty when fine
};

// Bakes now (main thread: reads scene geometry) and publishes the field, or
// clears it when there is no shore near the primary body. Returns hasField.
bool bakeShoreFieldFromScene(const SceneData& scene);

// Called once per frame by the app loop (Studio Main.cpp, Player): re-bakes
// when the water layout or the static scene changed, after a short quiet
// period so a sculpt stroke or a gizmo drag does not bake every frame.
// force = water.rebuild_shore.
void serviceShoreBake(const SceneData& scene, double nowSeconds, bool sceneLoading, bool force = false);
// Ask the next serviceShoreBake to bake (IPC; any thread).
void requestShoreBake();

WaterShoreBakeStats shoreBakeStats();

} // namespace Water
