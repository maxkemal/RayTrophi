#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

// Objects that appear and disappear while the world runs, and the record of what happened to
// generated things. IPC (world.*) and Python (rt.world) call these; the JSON fields are frozen in
// LIVING_WORLD_WORK_PACKAGES.md 3.2. Main thread.
namespace rtapi {

Result worldSpawn(const nlohmann::json& request, nlohmann::json& out);   // all or nothing
Result worldDespawn(const nlohmann::json& request, nlohmann::json& out);
Result worldSpawned(nlohmann::json& out);
// The plants around a place, nearest first, with the key that record_change takes.
Result worldPlants(const nlohmann::json& request, nlohmann::json& out);
Result worldTakePlant(const nlohmann::json& request, nlohmann::json& out);
Result worldRecordChange(const nlohmann::json& request, nlohmann::json& out);
Result worldChanges(const nlohmann::json& request, nlohmann::json& out);

} // namespace rtapi
