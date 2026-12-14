#pragma once
#include "Api/RtApiResult.h"

#include <string>
#include <vector>

namespace rtapi {
struct TemplateOpenInfo;

Result openTemplateAtDestination(const std::string &id, const std::string &conflictPolicy,
                                 const std::string &destination, TemplateOpenInfo &out,
                                 std::string &projectPath, std::vector<std::string> &createdScenes);
} // namespace rtapi
