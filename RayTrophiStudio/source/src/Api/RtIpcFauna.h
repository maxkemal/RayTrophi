#pragma once
#include "json.hpp"
#include <functional>
#include <string>
struct UIContext;
using RtIpcFaunaEnqueue = std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;
bool dispatchFaunaIpc(const std::string& method, const nlohmann::json& params,
                      const RtIpcFaunaEnqueue& enqueue, nlohmann::json& output);
