#pragma once

#include "json.hpp"

#include <functional>
#include <string>

struct UIContext;

using RtIpcWorldEntitiesEnqueue = std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;

// world.spawn, world.despawn, world.spawned, world.plants, world.record_change,
// world.changes; false for the rest
// of world.*, which RtIpc.cpp answers. Studio and Player.
bool dispatchWorldEntitiesIpc(const std::string& method, const nlohmann::json& params,
                              const RtIpcWorldEntitiesEnqueue& enqueue, nlohmann::json& output);
