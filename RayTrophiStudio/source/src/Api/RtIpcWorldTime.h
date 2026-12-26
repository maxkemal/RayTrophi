#pragma once
#include "json.hpp"
#include <functional>
#include <string>
struct UIContext;
using RtIpcWorldTimeEnqueue = std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;
bool dispatchWorldTimeIpc(const std::string& method, const nlohmann::json& params,
                      const RtIpcWorldTimeEnqueue& enqueue, nlohmann::json& output);
