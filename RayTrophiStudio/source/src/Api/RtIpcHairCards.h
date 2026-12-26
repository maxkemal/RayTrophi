#pragma once
#include "RtIpcWorldTime.h"
bool dispatchHairCardsIpc(const std::string& method, const nlohmann::json& params,
                          const RtIpcWorldTimeEnqueue& enqueue, nlohmann::json& output);
