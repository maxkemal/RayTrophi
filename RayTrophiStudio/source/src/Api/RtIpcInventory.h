#pragma once
#include "json.hpp"
#include <functional>
#include <string>
struct UIContext;
using RtIpcInventoryEnqueue = std::function<nlohmann::json(std::function<nlohmann::json(UIContext&)>)>;
bool dispatchInventoryIpc(const std::string &method, const nlohmann::json &params,
                          const RtIpcInventoryEnqueue &enqueue, nlohmann::json &output);
