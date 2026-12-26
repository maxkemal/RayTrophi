#include "PlantSeasonsHost.h"

#include "Calendar.h"
#include "../Fauna/FaunaSceneFeed.h"
#include "../Vegetation/PlantSeasons.h"
#include "InstanceManager.h"

#include <chrono>

namespace LiveWorld {
namespace {
uint64_t bound = 0; // placement key of the bound plants; 0 = none
std::chrono::steady_clock::time_point boundAt{};

// Compared with Calendar.cpp's defaults: no sun drive, origin at mid year.
bool calendarUsed() {
    nlohmann::json saved;
    saveCalendar(saved);
    const auto& calendar = saved["calendar"];
    return calendar["drive_sun"].get<bool>() || calendar["origin_days"].get<double>() != 182.5;
}
} // namespace

void tickPlantSeasons(const ClockSample& clock) {
    const auto& groups = InstanceManager::getInstance().getGroups();
    const uint64_t key = calendarUsed() ? Fauna::scatterPlacementKey(groups, 0) : 0;
    // Binding copies the key of every plant: under a brush stroke at most once per second.
    const auto now = std::chrono::steady_clock::now();
    if (key != bound && (!key || !bound || clock.jumped || now - boundAt >= std::chrono::seconds(1))) {
        bound = key;
        boundAt = now;
        if (key) Vegetation::bindPlantSeasons(groups);
        else Vegetation::bindPlantSeasons({});
    }
    Vegetation::floweringState().tick(clock);
}

void clearPlantSeasons() {
    bound = 0;
    Vegetation::bindPlantSeasons({});
}
} // namespace LiveWorld
