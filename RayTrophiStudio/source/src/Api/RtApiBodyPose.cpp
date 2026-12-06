#include "Api/RtApiBodyPose.h"
#include "Input/BodyPoseRuntime.h"
#include "Input/BodyProxy.h"
#include "Input/ExternalBodyRig.h"
#include "Input/PerceptionState.h"
#include "RtApiInternal.h"

namespace rtapi {

Result setBodyPoses(const nlohmann::json &packet) {
    if (!g_ctx) {
        return notBound();
    }
    if (renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    std::string error;
    try {
        if (!Input::bodyPoses().set(packet, error)) {
            return Result::fail(error);
        }
        Input::tickExternalBodyRigs(g_ctx->scene);
        return Result::success();
    } catch (const std::exception &exception) {
        return Result::fail(std::string("invalid_body_packet: ") + exception.what());
    }
}

Result getBodyPoses(nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    output = Input::bodyPoses().snapshot();
    return Result::success();
}

Result clearBodyPoses() {
    if (!g_ctx) {
        return notBound();
    }
    Input::bodyPoses().clear();
    Input::bodyProxies().clear();
    Input::tickExternalBodyRigs(g_ctx->scene);
    return Result::success();
}

Result getBodyProxies(nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    Input::bodyPoses().expire();
    Input::bodyProxies().refresh(Input::bodyPoses());
    output = Input::bodyProxies().snapshot();
    return Result::success();
}

Result setBodyProxyConfig(const nlohmann::json &input, nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    std::string error;
    if (!Input::bodyProxies().setConfig(input, error)) {
        return Result::fail(error);
    }
    output = Input::bodyProxies().configJson();
    return Result::success();
}

Result getPerceptionStatus(nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    output = Input::perceptionState().statusJson();
    return Result::success();
}

Result setPerceptionStreams(const nlohmann::json &input, nlohmann::json &output) {
    if (!g_ctx) {
        return notBound();
    }
    if (renderJobActive()) {
        return Result::fail("scene is locked by the final render job");
    }
    std::string error;
    if (!Input::perceptionState().applyStreams(input, error)) {
        return Result::fail(error);
    }
    output = Input::perceptionState().statusJson();
    return Result::success();
}

} // namespace rtapi
