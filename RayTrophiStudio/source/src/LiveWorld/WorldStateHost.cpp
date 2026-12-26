// The one place where the running world's clock moves (LiveWorld/WorldState.h) and where its
// ledger reaches the scene. The insects follow in package R1.
#include "LiveWorld/WorldState.h"

#include "InstanceManager.h"
#include "scene_data.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace LiveWorld {
namespace {

bool jump_pending = true;
bool raster_plants_stale = false;
bool rt_plants_stale = false;

} // namespace

WorldState& worldState() {
    static WorldState state;
    return state;
}

void tickWorld(SceneData&, double dt, const std::function<void()>& afterClock) {
    WorldState& world = worldState();
    const double step = dt * static_cast<double>(world.clock.rate);
    if (std::isfinite(step) && step > 0.0) {
        world.clock.seconds += step;
    }
    world.clock.jumped = std::exchange(jump_pending, false);
    if (afterClock) afterClock();
    // Between two events of the ledger this is a comparison of numbers.
    if (InstanceManager::getInstance().updateScatterVisibility(world.ledger, world.clock.seconds,
                                                               world.clock.jumped)) {
        raster_plants_stale = rt_plants_stale = true;
    }
}

void resetWorldState() {
    WorldState& world = worldState();
    world.clock = {};
    world.ledger.clear();
    jump_pending = true;
}

void jumpWorldTo(double seconds) {
    worldState().clock.seconds = std::isfinite(seconds) ? (std::max)(seconds, 0.0) : 0.0;
    jump_pending = true;
}

bool plantsStale(SceneCopy copy) { return copy == SceneCopy::Raster ? raster_plants_stale : rt_plants_stale; }
void clearPlantsStale(SceneCopy copy) {
    (copy == SceneCopy::Raster ? raster_plants_stale : rt_plants_stale) = false;
}

} // namespace LiveWorld
