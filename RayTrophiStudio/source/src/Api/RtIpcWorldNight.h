#pragma once
#include "RtIpcWorldTime.h"
bool dispatchWorldNightIpc(const std::string& method, const nlohmann::json& params,
                           const RtIpcWorldTimeEnqueue& enqueue, nlohmann::json& output);
