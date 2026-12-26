#pragma once

#include "LiveWorld/Environment.h"

// Feeds Vegetation::floweringState() from the scene's scatter layers. Plants follow the seasons
// only once the world calendar is used (it drives the sun, or its date was set).
namespace LiveWorld {
// Simulation thread, after syncCalendar and before the ledger reaches the scatter layers.
void tickPlantSeasons(const ClockSample& clock);
// Scene reset: forget the bound plants.
void clearPlantSeasons();
} // namespace LiveWorld
