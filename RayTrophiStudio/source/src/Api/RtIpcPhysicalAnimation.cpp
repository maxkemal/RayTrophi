#include "RtIpcPhysicalAnimation.h"

#include "Api/RtApiPhysicalAnimation.h"

namespace {

using json = nlohmann::json;

const char* operationFor(const std::string& method) {
    if (method == "anim.physical.secondary") {
        return "secondary";
    }
    if (method == "rig.face.get") return "face.get";
    if (method == "rig.face.set") return "face.set";
    if (method == "anim.physical.configure") {
        return "configure";
    }
    if (method == "anim.physical.impact") {
        return "impact";
    }
    if (method == "anim.physical.status") {
        return "status";
    }
    if (method == "anim.physical.reset") {
        return "reset";
    }
    return nullptr;
}

} // namespace

bool dispatchPhysicalAnimationIpc(const std::string& method,
                                  const nlohmann::json& params,
                                  const RtIpcPhysicalAnimationEnqueue& enqueue,
                                  nlohmann::json& output) {
    const char* operation = operationFor(method);
    if (!operation) {
        return false;
    }

    output = enqueue([operation, params](UIContext&) {
        json result;
        const rtapi::Result status = operation == std::string("face.get") ||
                                             operation == std::string("face.set")
                                         ? rtapi::faceMotionCommand(
                                               operation == std::string("face.get") ? "get" : "set",
                                               params, result)
                                         : rtapi::physicalAnimationCommand(operation, params, result);
        return status.ok ? std::move(result) : json{{"__error", status.error}};
    });
    return true;
}
