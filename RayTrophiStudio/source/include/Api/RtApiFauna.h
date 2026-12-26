#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

// Insects around the viewer (docs/dev/LIVING_WORLD_INSECTS.md). IPC (fauna.*), Python (rt.fauna)
// and the panel call these; the JSON fields are frozen in LIVING_WORLD_WORK_PACKAGES.md 3.2.
// Main thread. The panel keeps no state of its own: it reads faunaGet() and writes faunaSet().
namespace rtapi {

Result faunaSpecies(nlohmann::json& out);
Result faunaSpeciesSet(const nlohmann::json& request, nlohmann::json& out);
Result faunaSpeciesRemove(const nlohmann::json& request, nlohmann::json& out);
Result faunaReload(const nlohmann::json& request, nlohmann::json& out);
Result faunaGet(nlohmann::json& out);
Result faunaSet(const nlohmann::json& request, nlohmann::json& out);    // out: as faunaGet()
Result faunaStatus(nlohmann::json& out);
Result faunaSample(const nlohmann::json& request, nlohmann::json& out); // "why is nothing here?"
Result faunaDisturb(const nlohmann::json& request);
Result faunaBehaviorProbe(const nlohmann::json& request, nlohmann::json& out);
Result faunaHabitatRegionsGet(nlohmann::json& out);
Result faunaHabitatRegionsSet(const nlohmann::json& request, nlohmann::json& out);
// {} lists the tags; {group, kind} makes a scatter layer count as flower, light, shore, shrub,
// canopy or carrion; kind "" removes the tag. out: {tags, alerts}.
Result faunaHabitatTag(const nlohmann::json& request, nlohmann::json& out);
Result faunaAround(const nlohmann::json& request, nlohmann::json& out); // insects near point

// Ground animals (fauna.animals.*). Off until enabled.
Result faunaAnimalsGet(nlohmann::json& out);
Result faunaAnimalsSet(const nlohmann::json& request, nlohmann::json& out); // out: as Get
Result faunaAnimalsStatus(nlohmann::json& out);
Result faunaAnimalsAround(const nlohmann::json& request, nlohmann::json& out); // {at, radius, limit?}

} // namespace rtapi
