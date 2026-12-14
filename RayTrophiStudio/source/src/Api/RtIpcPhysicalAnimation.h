#pragma once

#include "json.hpp"

#include <functional>

struct UIContext;

using RtIpcPhysicalAnimationQuery =
    std::function<nlohmann::json(UIContext&)>;
using RtIpcPhysicalAnimationEnqueue =
    std::function<nlohmann::json(RtIpcPhysicalAnimationQuery)>;

bool dispatchPhysicalAnimationIpc(const std::string& method,
                                  const nlohmann::json& params,
                                  const RtIpcPhysicalAnimationEnqueue& enqueue,
                                  nlohmann::json& output);
