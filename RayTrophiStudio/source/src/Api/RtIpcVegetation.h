#pragma once

#include "json.hpp"

#include <functional>
#include <string>

struct UIContext;

using RtIpcVegetationQuery = std::function<nlohmann::json(UIContext&)>;
using RtIpcVegetationEnqueue = std::function<nlohmann::json(RtIpcVegetationQuery)>;

// vegetation.*; false when the method is not one of them. Generation runs on the calling (IPC)
// thread so the window keeps drawing; only scene and library work is queued.
bool dispatchVegetationIpc(const std::string& method, const nlohmann::json& params,
                           const RtIpcVegetationEnqueue& enqueue, nlohmann::json& output);
