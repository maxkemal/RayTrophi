#pragma once

#include "RtIpcTemplates.h"
#include "json.hpp"
#include <string>

bool dispatchRestirGiIpc(const std::string& method,
                         const nlohmann::json& params,
                         const RtIpcTemplateEnqueue& enqueue,
                         nlohmann::json& result);
