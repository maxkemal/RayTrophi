#include "Api/RtApiBoneAttachment.h"

#include "RtApiInternal.h"

namespace rtapi {

Result attachObjectToBone(const BoneAttachment::Entry& entry,
                          bool keepWorldPose,
                          BoneAttachment::Entry* outEntry) {
    if (!g_ctx) {
        return notBound();
    }
    std::string error;
    if (!BoneAttachment::attach(g_ctx->scene, entry, keepWorldPose, outEntry, error)) {
        return Result::fail(error.empty() ? "bone attach failed" : error);
    }
    return Result::success();
}

Result detachObjectFromBone(const std::string& objectName) {
    if (!g_ctx) {
        return notBound();
    }
    std::string error;
    if (!BoneAttachment::detach(objectName, error)) {
        return Result::fail(error.empty() ? "bone detach failed" : error);
    }
    return Result::success();
}

Result listBoneAttachments(std::vector<BoneAttachment::Entry>& out,
                           const std::string& characterFilter) {
    if (!g_ctx) {
        return notBound();
    }
    out = BoneAttachment::list(characterFilter);
    return Result::success();
}

Result clearBoneAttachments(const std::string& characterFilter) {
    if (!g_ctx) {
        return notBound();
    }
    BoneAttachment::clear(characterFilter);
    return Result::success();
}

Result boneAttachmentCommand(const std::string& operation,
                             const nlohmann::json& params,
                             nlohmann::json& output) {
    if (!g_ctx) {
        return notBound();
    }

    if (operation == "attach") {
        BoneAttachment::Entry entry;
        std::string parseError;
        if (!BoneAttachment::entryFromJson(params, entry, parseError)) {
            return Result::fail(parseError);
        }
        bool keepWorldPose = false;
        if (params.contains("keep_world_pose") && params["keep_world_pose"].is_boolean()) {
            keepWorldPose = params["keep_world_pose"].get<bool>();
        }
        BoneAttachment::Entry resolved;
        const Result r = attachObjectToBone(entry, keepWorldPose, &resolved);
        if (!r.ok) {
            return r;
        }
        output = nlohmann::json{
            {"ok", true},
            {"attachment", BoneAttachment::entryToJson(resolved)}
        };
        return Result::success();
    }

    if (operation == "detach") {
        std::string objectName;
        if (params.is_object() && params.contains("object_name") &&
            params["object_name"].is_string()) {
            objectName = params["object_name"].get<std::string>();
        }
        const Result r = detachObjectFromBone(objectName);
        if (!r.ok) {
            return r;
        }
        output = nlohmann::json{
            {"ok", true},
            {"object_name", objectName}
        };
        return Result::success();
    }

    if (operation == "list") {
        std::string characterFilter;
        if (params.is_object() && params.contains("character") &&
            params["character"].is_string()) {
            characterFilter = params["character"].get<std::string>();
        }
        std::vector<BoneAttachment::Entry> items;
        const Result r = listBoneAttachments(items, characterFilter);
        if (!r.ok) {
            return r;
        }
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& item : items) {
            arr.push_back(BoneAttachment::entryToJson(item));
        }
        output = nlohmann::json{
            {"ok", true},
            {"count", arr.size()},
            {"attachments", std::move(arr)}
        };
        return Result::success();
    }

    if (operation == "clear") {
        std::string characterFilter;
        if (params.is_object() && params.contains("character") &&
            params["character"].is_string()) {
            characterFilter = params["character"].get<std::string>();
        }
        const Result r = clearBoneAttachments(characterFilter);
        if (!r.ok) {
            return r;
        }
        output = nlohmann::json{{"ok", true}};
        return Result::success();
    }

    return Result::fail("unknown bone attachment operation: " + operation);
}

} // namespace rtapi
