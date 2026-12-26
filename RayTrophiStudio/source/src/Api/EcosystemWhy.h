#pragma once
#include "Api/RtApiResult.h"
#include "LiveWorld/Habitat.h"
#include "json.hpp"

namespace rtapi {
// Install once on the simulation thread. A getter avoids retaining the
// pasture map across population disable, terrain rebuild and scene close.
using HabitatReader = const LiveWorld::Habitat* (*)();
void setEcosystemHabitatReader(HabitatReader reader);
Result explainFauna(const nlohmann::json& at,nlohmann::json& out);
}
