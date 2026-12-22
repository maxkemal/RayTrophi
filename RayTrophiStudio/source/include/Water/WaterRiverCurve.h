#pragma once

// W6a: the ONE river curve. The ribbon mesh, the physics query and the baked
// flow field all read these rings, so a boat on a bend floats on the water
// that is drawn there (K10: the query used straight segments and a linear Y
// while the mesh used a cubic and its own Y).

#include "Water/WaterTypes.h"
#include "Vec3.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace Water {

class WaterWorld;

// One cross-section of the river. The ribbon is linear between rings.
struct RiverRing {
    Vec3 center = Vec3(0.0f);
    Vec3 tangent = Vec3(1.0f, 0.0f, 0.0f);  // downstream, unit, 3D
    Vec3 right = Vec3(0.0f, 0.0f, 1.0f);    // horizontal unit; +cross direction
    float width = 1.0f;
    float depth = 1.0f;       // authored centre depth (m)
    float speed = 0.0f;       // authored flow speed (m/s)
    float foam = 0.0f;
    float waterfall = 0.0f;   // 0..1
    float along = 0.0f;       // metres from the source
    // W6b, on a fall: metres dropped and seconds flown since the lip. Kept
    // after the base (waterfall is 0 there), so nothing between two rings
    // ever interpolates them back to zero.
    float fallen = 0.0f;
    float fallSeconds = 0.0f;
    bool inFall = false;
};

// W6b: one free-falling reach, from the ring at the lip to the ring where it
// lands. Its line is ballistic: level at the lip, steepest at the base. The
// curtain, the plunge pool, the spray and the sound all read this record.
struct RiverFall {
    float alongLip = 0.0f;
    float alongBase = 0.0f;
    Vec3 lip = Vec3(0.0f);
    Vec3 base = Vec3(0.0f);
    Vec3 forward = Vec3(1.0f, 0.0f, 0.0f); // horizontal unit, downstream
    Vec3 right = Vec3(0.0f, 0.0f, 1.0f);
    float width = 1.0f;           // at the base
    float drop = 0.0f;            // m
    float flightSeconds = 0.0f;
    float impactSpeed = 0.0f;     // m/s at the base
    float unitDischarge = 0.0f;   // lip depth x lip speed (m^2/s)
    float poolRadius = 1.0f;      // m of boiling water past the base
    float strength = 0.0f;        // 0..1: how violently it lands
};
// A shorter drop is a step in a rapid, not a fall.
inline constexpr float kRiverMinFallDrop = 0.5f;

struct RiverCurve {
    uint64_t bodyId = 0;
    // Content hash of everything the rings depend on: a baked flow field is
    // valid only for the curve it was solved on.
    uint64_t hash = 0;
    std::vector<RiverRing> rings;
    std::vector<RiverFall> falls;   // downstream order
    // Metres from the source to every control point (closed: and back to the first).
    std::vector<float> pointAlong;
    float length = 0.0f;
    float meanSpeed = 0.0f;   // of the reaches between falls
    float maxWidth = 0.0f;
    bool closed = false;
    // Runs of rings with their XZ bounds (half width included), for projection.
    struct Chunk {
        uint32_t begin = 0;   // ring pairs [begin, end): pair i joins rings i, i+1
        uint32_t end = 0;
        float minX = 0.0f, minZ = 0.0f, maxX = 0.0f, maxZ = 0.0f;
    };
    std::vector<Chunk> chunks;
    float minX = 0.0f, minZ = 0.0f, maxX = 0.0f, maxZ = 0.0f;

    bool valid() const { return rings.size() >= 2u; }
    // Interpolated cross-section at `along` metres (clamped).
    RiverRing at(float alongMeters) const;
};

// Rings about every `ringSpacing` metres (coarser when the river would exceed
// kRiverMaxRings), at least 4 per control segment.
inline constexpr float kRiverRingSpacingMeters = 0.75f;
// Falling water bends fast and carries the finest detail.
inline constexpr float kRiverFallRingSpacingMeters = 0.35f;
inline constexpr uint32_t kRiverMaxRings = 4096u;
RiverCurve buildRiverCurve(const WaterBody& river);
uint64_t riverCurveHash(const WaterBody& river);

struct RiverProjection {
    RiverRing ring;         // the cross-section through the point
    float lateral = 0.0f;   // signed metres from the centreline along ring.right
    float cross01 = 0.5f;   // 0 = -right bank, 1 = +right bank
};
// False outside the ribbon.
bool projectToRiver(const RiverCurve& curve, float x, float z, RiverProjection& out);

// Curves of every enabled river of the world, rebuilt when its layout version
// moves (an unchanged river keeps its curve object).
struct RiverCurveTable {
    uint64_t layoutVersion = 0;
    std::vector<std::shared_ptr<const RiverCurve>> curves;
    std::shared_ptr<const RiverCurve> find(uint64_t bodyId) const;
};
std::shared_ptr<const RiverCurveTable> acquireRiverCurves(const WaterWorld& world);

} // namespace Water
