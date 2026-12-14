#include "Api/RtApiPhysicalAnimation.h"

#include "Animation/PhysicalAnimation.h"
#include "RtApiInternal.h"

namespace rtapi {

Result physicalAnimationCommand(const std::string& operation,
                                 const nlohmann::json& params,
                                 nlohmann::json& output) {
    if (!g_ctx) {
        return notBound();
    }

    std::string error;
    if (!PhysicalAnimation::command(g_ctx->scene, operation, params, output, error)) {
        return Result::fail(error.empty() ? "physical animation command failed" : error);
    }
    return Result::success();
}

} // namespace rtapi
