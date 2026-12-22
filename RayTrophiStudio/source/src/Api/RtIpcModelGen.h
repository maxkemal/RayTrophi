#pragma once

#include "json.hpp"

#include <functional>
#include <string>

struct UIContext;

using RtIpcModelGenEnqueue = std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;

// model.*; false when the method is not one of them. Compiling runs on the calling (IPC) thread so
// the window keeps drawing; only scene work is queued.
bool dispatchModelGenIpc(const std::string& method, const nlohmann::json& params,
                         const RtIpcModelGenEnqueue& enqueue, nlohmann::json& output);
