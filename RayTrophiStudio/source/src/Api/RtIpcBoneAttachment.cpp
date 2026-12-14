#include "RtIpcBoneAttachment.h"

#include "Api/RtApiBoneAttachment.h"

namespace {

using json = nlohmann::json;

const char* operationFor(const std::string& method) {
    if (method == "anim.attach_to_bone") {
        return "attach";
    }
    if (method == "anim.detach_from_bone") {
        return "detach";
    }
    if (method == "anim.list_bone_attachments") {
        return "list";
    }
    if (method == "anim.clear_bone_attachments") {
        return "clear";
    }
    return nullptr;
}

} // namespace

bool dispatchBoneAttachmentIpc(const std::string& method,
                               const nlohmann::json& params,
                               const RtIpcBoneAttachmentEnqueue& enqueue,
                               nlohmann::json& output) {
    const char* operation = operationFor(method);
    if (!operation) {
        return false;
    }

    output = enqueue([operation, params](UIContext&) {
        json result;
        const rtapi::Result status = rtapi::boneAttachmentCommand(
            operation, params, result);
        return status.ok ? std::move(result) : json{{"__error", status.error}};
    });
    return true;
}
