#pragma once

#include "Animation/BoneAttachment.h"
#include "Api/RtApiResult.h"
#include "json.hpp"

#include <string>
#include <vector>

namespace rtapi {

Result attachObjectToBone(const BoneAttachment::Entry& entry,
                          bool keepWorldPose = false,
                          BoneAttachment::Entry* outEntry = nullptr);

Result detachObjectFromBone(const std::string& objectName);

Result listBoneAttachments(std::vector<BoneAttachment::Entry>& out,
                           const std::string& characterFilter = "");

Result clearBoneAttachments(const std::string& characterFilter = "");

Result boneAttachmentCommand(const std::string& operation,
                             const nlohmann::json& params,
                             nlohmann::json& output);

} // namespace rtapi
