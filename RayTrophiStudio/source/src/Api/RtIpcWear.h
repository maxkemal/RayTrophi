#pragma once

#include "json.hpp"

#include <functional>
#include <string>

struct UIContext;

using RtIpcWearEnqueue = std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;

// wear.*; false when the method is not one of them. Painting runs on the calling (IPC) thread so the
// window keeps drawing; only scene work is queued.
bool dispatchWearIpc(const std::string& method, const nlohmann::json& params, const RtIpcWearEnqueue& enqueue, nlohmann::json& output);
