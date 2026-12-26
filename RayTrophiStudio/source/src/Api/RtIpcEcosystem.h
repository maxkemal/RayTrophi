#pragma once
#include "json.hpp"
#include <functional>
#include <string>
struct UIContext;
using RtIpcEcosystemEnqueue = std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;
bool dispatchEcosystemIpc(const std::string& method, const nlohmann::json& params,
                      const RtIpcEcosystemEnqueue& enqueue, nlohmann::json& output);
