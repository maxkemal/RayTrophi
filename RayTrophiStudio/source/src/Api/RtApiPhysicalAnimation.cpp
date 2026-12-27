#include "Api/RtApiPhysicalAnimation.h"

#include "Animation/PhysicalAnimation.h"
#include "Animation/FaceMotion.h"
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

Result faceMotionCommand(const std::string& operation,
                         const nlohmann::json& params,
                         nlohmann::json& output) {
    if (!g_ctx) return notBound();
    std::string error;
    if (!PhysicalAnimation::faceCommand(g_ctx->scene, operation, params, output, error))
        return Result::fail(error.empty() ? "face motion command failed" : error);
    // A paused, converged viewport would otherwise never run the evaluation.
    if (operation == "set") g_ctx->start_render = true;
    return Result::success();
}

} // namespace rtapi
