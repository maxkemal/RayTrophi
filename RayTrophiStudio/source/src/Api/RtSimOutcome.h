#pragma once

#include "Api/SimOutcomeApi.h"
#include "RtIpcTemplates.h"

namespace pybind11 { class module_; }
namespace rtpy { void registerSimOutcomeBindings(pybind11::module_& sim); }

bool dispatchSimOutcomeIpc(const std::string& method,
                           const nlohmann::json& params,
                           const RtIpcTemplateEnqueue& enqueue,
                           nlohmann::json& result);
