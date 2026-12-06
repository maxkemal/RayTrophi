#pragma once

#include "Api/SimProbeApi.h"
#include "RtIpcTemplates.h"

namespace pybind11 { class module_; }
namespace rtpy { void registerSimProbeBindings(pybind11::module_& sim); }

// sim.probe. Returns false when `method` is not it.
bool dispatchSimProbeIpc(const std::string& method, const nlohmann::json& params,
    const RtIpcTemplateEnqueue& enqueue, nlohmann::json& result);
