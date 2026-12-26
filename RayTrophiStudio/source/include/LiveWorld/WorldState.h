#pragma once

#include "LiveWorld/ChangeLedger.h"
#include "LiveWorld/Environment.h"

#include <functional>

struct SceneData;

// The running world: its clock and what happened in it. One per process, main thread only.
// Owner: Claude. Studio and the Player drive it from the shared simulation clock, so a film, a
// simulation and a game read the same time.
namespace LiveWorld {

struct WorldState {
    ClockSample clock;   // clock.jumped is true for exactly one tick after load, restore or a skip
    ChangeLedger ledger; // write with record(); plants and insects follow within one tick
};

WorldState& worldState();

// Once per simulation tick. Advances the clock by dt * clock.rate and applies the ledger to the
// scene: removed plants disappear, returned ones appear. dt = 0 applies changes without time.
// afterClock runs once the new time is set and before the plants are updated.
void tickWorld(SceneData& scene, double dt, const std::function<void()>& afterClock = {});

// A new or closed scene: seconds 0, no changes. The next tick reports a jump.
void resetWorldState();
// Time did not flow here (scrub, load, playback restart).
void jumpWorldTo(double seconds);

// Plants the ledger hid or gave back, which a copy of the scene on the graphics card does not
// show yet. Each copy is brought up to date when it is the one on screen.
enum class SceneCopy { Raster, RayTraced };
bool plantsStale(SceneCopy copy);
void clearPlantsStale(SceneCopy copy);

} // namespace LiveWorld
