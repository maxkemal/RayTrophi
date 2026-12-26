#pragma once

#include "Fauna/AnimalWorld.h"
#include "LiveWorld/EntityKey.h"
#include "Vec3.h"

#include <cstdint>
#include <span>

namespace Fauna::Behaviors {

bool sightBlocked(const AnimalInput& input, const Vec3& from, const Vec3& to);
const AnimalStimulus* perceive(const AnimalInput& input, const Vec3& position,
                               double seconds, AnimalDecision& decision);

// Fixed-step clock-driven behavior evaluators (60 Hz canonical internal step -> identical at
// 30 FPS and 120 FPS when reaching the same clockSeconds).
inline constexpr double kBehaviorStepS = 1.0 / 60.0;

struct SurfaceSample {
    Vec3 position{0.0f, 0.0f, 0.0f};
    Vec3 up{0.0f, 1.0f, 0.0f};
    float yaw = 0.0f;
    float speedMps = 0.0f;
    bool active = false; // climbing / swimming / diving / ambushing
};

struct TrunkTarget {
    Vec3 base{0.0f, 0.0f, 0.0f};
    float radiusM = 0.25f;
    float heightM = 6.0f;
    Vec3 axis{0, 1, 0};
};

// 1. Walking insect: ant pheromone trail loop + optional trunk climbing.
bool evaluateAntTrail(const LiveWorld::EntityKey& key, uint64_t seed, double clockSeconds,
                      std::span<const Vec3> trailWaypoints, const TrunkTarget* trunk,
                      SurfaceSample& out);

// 2. Walking arachnid: spider patrol & ambush crouch near shrub/prey.
bool evaluateSpiderAmbush(const LiveWorld::EntityKey& key, uint64_t seed, double clockSeconds,
                          const Vec3& home, float patrolRadiusM, const Vec3* preyPos,
                          SurfaceSample& out);

struct ClimbState {
    Vec3 base{0.f};
    float height = 0;
    float cooldown = 0;
    float angle = 0;
    bool descending = false;
};

// The world integrates from contact. The standalone evaluator below samples a preview loop.
bool stepClimb(ClimbState& state, std::span<const TrunkTarget> trunks, const Vec3& position,
               float ground, bool threatened, float dt, SurfaceSample& out);

bool evaluateSquirrelClimb(const LiveWorld::EntityKey& key, uint64_t seed, double clockSeconds,
                           const TrunkTarget& trunk, bool threatened, SurfaceSample& out);

} // namespace Fauna::Behaviors
