#pragma once

#include "RtIpcTemplates.h"

bool dispatchMechIpc(const std::string& method, const nlohmann::json& params,
                    const RtIpcTemplateEnqueue& enqueue, nlohmann::json& output);
