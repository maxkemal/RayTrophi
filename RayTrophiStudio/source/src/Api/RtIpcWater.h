#pragma once

#include "json.hpp"

#include <functional>
#include <string>

struct UIContext;

using RtIpcWaterEnqueue = std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;

// Returns true when method belongs to the Water V4 IPC namespace (water.* / river.*),
// excluding the legacy water.get_wind / water.set_wind handled directly in RtIpc.cpp.
bool dispatchWaterIpc(const std::string& method,
                      const nlohmann::json& params,
                      const RtIpcWaterEnqueue& enqueue,
                      nlohmann::json& output);
