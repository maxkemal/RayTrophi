#pragma once
#include "Api/RtApiResult.h"
#include <string>
namespace rtapi {
Result setRigPoseView(const std::string& character,const std::string& mode);
Result getRigPoseView(const std::string& character,std::string& mode,std::string& effectiveMode);
}
