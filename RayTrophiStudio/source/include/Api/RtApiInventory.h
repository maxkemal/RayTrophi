#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

namespace rtapi {

// Canonical inventory service used by IPC, scripting and game rule actions.
Result inventory(const nlohmann::json &request, nlohmann::json &out);
Result inventoryLoadDefinitions(const nlohmann::json &request, nlohmann::json &out);
Result inventorySave(nlohmann::json &out);

// Installs the canonical world.spawn/world.despawn/world.record_change bridge.
// Call after the API context is bound and whenever the active scene changes.
void bindInventoryWorldCallbacks();

} // namespace rtapi
