#pragma once

#include "Api/RtApiResult.h"
#include "json.hpp"

#include <functional>
#include <string>

struct UIContext;

using RtIpcStreamingQuery =
    std::function<nlohmann::json(UIContext&)>;
using RtIpcStreamingEnqueueQuery =
    std::function<nlohmann::json(RtIpcStreamingQuery)>;
using RtIpcStreamingResultFn =
    std::function<rtapi::Result(UIContext&)>;
using RtIpcStreamingEnqueueResult =
    std::function<nlohmann::json(RtIpcStreamingResultFn)>;

bool dispatchStreamingIpc(const std::string& method,
                          const nlohmann::json& params,
                          const RtIpcStreamingEnqueueQuery& enqueueQuery,
                          const RtIpcStreamingEnqueueResult& enqueueResult,
                          nlohmann::json& output);
