#include "Api/RtApiPhysicalAnimation.h"

#include "Animation/PhysicalAnimation.h"
#include "Animation/FaceMotion.h"
#include "RtApiInternal.h"
#include "SceneCommand.h"
#include "Renderer.h"
#include "TriangleMesh.h"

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
    if (operation == "secondary" && params.contains("swing")) {
        // Rebind once when runtime shape bases appear/disappear; GPU skinning
        // then uses its existing per-frame shape hash/dispatch route.
        if (output.value("rebind_geometry", false)) {
            const auto body = params.value("character", std::string()) + "_Body";
            for (const auto& object : g_ctx->scene.world.objects) {
                auto mesh = std::dynamic_pointer_cast<TriangleMesh>(object);
                if (mesh && mesh->nodeName == body)
                    mesh->applySkinning(g_ctx->renderer.finalBoneMatrices);
            }
            scheduleSceneMutationRebuilds(*g_ctx, true);
        }
        g_ctx->start_render = true;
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
