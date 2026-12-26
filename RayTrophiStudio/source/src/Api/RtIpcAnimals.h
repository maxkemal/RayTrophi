#pragma once
#include "json.hpp"
#include <functional>
#include <string>
struct UIContext;
using RtIpcAnimalsEnqueue = std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;
bool dispatchAnimalsIpc(const std::string& method, const nlohmann::json& params,
                        const RtIpcAnimalsEnqueue& enqueue, nlohmann::json& output);
