#pragma once

#include "LiveWorld/Environment.h"

#include <cstdint>

// What the land offers to animals. Contract of docs/dev/LIVING_WORLD_WORK_PACKAGES.md; owner:
// Claude. The engine's implementation (H1, Codex) reads scatter, terrain and water; tests use a
// small one of their own.
namespace LiveWorld {

enum class Resource : uint8_t { Pasture = 0, Browse, Water, Cover, Count };

struct HabitatSample {
    Reading pasture_kg_m2; // dry grass and herbs that can be eaten now; eaten amounts are out
    Reading browse_kg_m2;  // leaves of shrubs within reach
    Reading cover;         // 0..1, how well an animal is hidden here
    Reading walkable;      // 0..1; 0 = deep water, cliff, inside a building
};

struct Place {
    Vec3 at{0.0f, 0.0f, 0.0f};
    float amount = 0.0f; // kg within a few metres; 1 for water
    bool found = false;
    bool known = false;  // false: nobody could tell. found = false, known = true: there is none
};

// Read only, called from the simulation thread. Same place, clock, scene and intake history give
// the same answer. No call allocates once the map is built.
class Habitat {
  public:
    virtual ~Habitat() = default;
    virtual HabitatSample sample(const Vec3& at, const ClockSample& clock) const = 0;
    // Best place by amount / (distance + 10 m), within max_m. Ties go to the smaller cell index.
    virtual Place find(Resource what, const Vec3& at, float max_m,
                       const ClockSample& clock) const = 0;
    virtual uint64_t revision() const = 0; // rises when the land changed, not for intake
};

} // namespace LiveWorld
