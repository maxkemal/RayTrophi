#pragma once

// W6a: the baked flow of a river around its bed and rocks.
//
// CPU, scene-free. WaterRiverFlowBake reads the static scene into a
// RiverGround (bed height + "a rock is here" per node); solveRiverFlow turns
// that into the field the ribbon shader and the physics query both read:
// velocity that bends around rocks and speeds up over shallows, the real
// depth, the water piled up in front of a rock, and foam (rim, wake, rapid).
//
// ★ Solved ONCE per change of river or scene, never per frame: the game pays
//   one small texture per river.
//
// Model: steady depth-averaged flow with bed friction, v = c h^(2/3) (-grad p),
// div(h v) = 0, on the river's own (along x cross) grid. Rocks and dry bed are
// walls. The authored flow speed stays the reach-scale truth (it comes from
// the terrain's hydrology); the solve only says how the water distributes
// around it: v = authored * v_solved / (local section mean of v_solved).

#include "Water/WaterRiverCurve.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace Water {

// Node (row r, column c) = cell centre: along = (r + 0.5) * cellAlong, cross01 =
// (c + 0.5) / cols. Rows run downstream.
struct RiverFlowGrid {
    uint32_t rows = 0;
    uint32_t cols = 0;
    float cellAlong = 1.0f;
    std::vector<RiverRing> ring;  // one cross-section per row

    size_t index(uint32_t r, uint32_t c) const { return static_cast<size_t>(r) * cols + c; }
    size_t count() const { return static_cast<size_t>(rows) * cols; }
    float cellCross(uint32_t r) const { return ring[r].width / static_cast<float>(cols); }
    Vec3 position(uint32_t r, uint32_t c) const;
};

struct RiverFlowGridOptions {
    float targetCellMeters = 0.35f;
    uint32_t maxRows = 2048;
    uint32_t minCols = 24;
    uint32_t maxCols = 48;
};
RiverFlowGrid makeRiverFlowGrid(const RiverCurve& curve, const RiverFlowGridOptions& options = {});

inline constexpr float kRiverNoGround = -1.0e30f;
// Water shallower than this is a dry wall for the flow.
inline constexpr float kRiverDryDepth = 0.02f;

struct RiverGround {
    std::vector<float> bed;        // highest surface under the water, kRiverNoGround = none read
    std::vector<uint8_t> solid;    // rock or bank breaks the surface here
};

struct RiverFlowSample {
    float along = 0.0f;       // m/s downstream
    float cross = 0.0f;       // m/s towards ring.right
    float depth = 0.0f;       // m, 0 = dry
    float foam = 0.0f;        // 0..1
    float height = 0.0f;      // m, still-water offset (pile-up > 0, dip < 0)
    float turbulence = 0.0f;  // 0..1, ripple strength
};

struct RiverFlowStats {
    uint32_t rows = 0;
    uint32_t cols = 0;
    float cellAlongMeters = 0.0f;
    uint32_t solidNodes = 0;
    uint32_t groundNodes = 0;    // nodes with a bed read from the scene
    uint32_t obstacles = 0;      // rocks standing free in the stream
    uint32_t blockedRows = 0;    // cross-sections with no water at all
    float maxSpeed = 0.0f;
    float maxPileUpMeters = 0.0f;
    float residual = 0.0f;       // worst node imbalance / mean face flux
    uint32_t sweeps = 0;
    // Filled by the scene bake.
    uint32_t meshesRead = 0;
    uint32_t instancesRead = 0;  // scattered rocks
    uint32_t terrainsRead = 0;
    double milliseconds = 0.0;
    std::string lastIssue;
};

struct RiverFlowField {
    uint64_t bodyId = 0;
    uint64_t curveHash = 0;   // RiverCurve::hash it was solved on
    uint64_t groundHash = 0;  // of the RiverGround + grid
    uint32_t rows = 0;
    uint32_t cols = 0;
    float length = 0.0f;
    // GPU layers, row-major with u = along (width = rows), v = cross (height = cols):
    // layer 0 = (v along, v cross, depth, foam), layer 1 = (height, turbulence, 0, 0).
    std::vector<float> layer0;
    std::vector<float> layer1;
    RiverFlowStats stats;

    bool valid() const { return rows > 1u && cols > 1u && layer0.size() == size_t(rows) * cols * 4u; }
    // Bilinear, clamped, exactly as the GPU sampler reads it.
    RiverFlowSample sample(float along01, float cross01) const;
};

uint64_t riverGroundHash(const RiverFlowGrid& grid, const RiverGround& ground);
RiverFlowField solveRiverFlow(const RiverCurve& curve, const RiverFlowGrid& grid, const RiverGround& ground);

// Published fields, one per river. Readers check curveHash against the
// river's current curve: a field of an edited river is ignored until re-baked.
class RiverFlowRegistry {
public:
    static RiverFlowRegistry& global();
    void publish(std::shared_ptr<const RiverFlowField> field);
    // Drops the fields of bodies not in `alive`.
    void retain(const std::vector<uint64_t>& alive);
    std::shared_ptr<const RiverFlowField> find(uint64_t bodyId) const;
    std::shared_ptr<const RiverFlowField> findFor(const RiverCurve& curve) const;
    uint64_t version() const;

private:
    RiverFlowRegistry() = default;
    struct Impl;
    Impl& impl() const;
};

} // namespace Water
