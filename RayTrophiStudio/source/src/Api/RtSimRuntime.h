#pragma once

#include "Api/SimRuntimeApi.h"
#include "RtIpcTemplates.h"

namespace pybind11 { class module_; }
namespace rtpy { void registerSimRuntimeBindings(pybind11::module_& sim); }

// sim.runtime_status / sim.domain_policy / sim.domain_wake /
// sim.domain_sleep. Returns false when `method` is not one of them.
bool dispatchSimRuntimeIpc(const std::string& method, const nlohmann::json& params,
    const RtIpcTemplateEnqueue& enqueue, nlohmann::json& result);
