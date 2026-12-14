#pragma once

#include "json.hpp"

#include <functional>
#include <string>

struct UIContext;

using RtIpcBoneAttachmentQuery =
    std::function<nlohmann::json(UIContext&)>;
using RtIpcBoneAttachmentEnqueue =
    std::function<nlohmann::json(RtIpcBoneAttachmentQuery)>;

bool dispatchBoneAttachmentIpc(const std::string& method,
                               const nlohmann::json& params,
                               const RtIpcBoneAttachmentEnqueue& enqueue,
                               nlohmann::json& output);
