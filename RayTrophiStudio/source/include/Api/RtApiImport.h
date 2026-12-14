#pragma once
#include "Api/RtApiResult.h"
#include <string>
namespace rtapi {
std::string getFbxReader();
Result setFbxReader(const std::string& reader);
}
