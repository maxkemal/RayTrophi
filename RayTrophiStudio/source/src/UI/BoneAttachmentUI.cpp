#include "UI/BoneAttachmentUI.h"

#include "Animation/BoneAttachment.h"
#include "Animation/RigView.h"
#include "Api/RtApiBoneAttachment.h"
#include "TriangleMesh.h"
#include "imgui.h"
#include "scene_ui.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace RigUI {
namespace {

struct AttachmentFormState {
    std::string objectName;
    std::string boneName;
    bool keepWorldPose = true;
    std::string statusText;
    bool statusError = false;
};

std::unordered_map<std::string, AttachmentFormState> g_forms;

std::vector<std::string> collectAttachableObjects(const SceneData& scene,
                                                  const std::string& characterName) {
    std::vector<std::string> names;
    std::unordered_set<std::string> seen;
    const std::string prefix = characterName + "_";

    for (const auto& obj : scene.world.objects) {
        auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj);
        if (!mesh || mesh->nodeName.empty()) {
            continue;
        }
        if (mesh->hasSkinWeights() &&
            (mesh->nodeName == characterName ||
             mesh->nodeName.rfind(prefix, 0) == 0)) {
            continue;
        }
        if (seen.insert(mesh->nodeName).second) {
            names.push_back(mesh->nodeName);
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

} // namespace

void drawBoneAttachments(UIContext& ctx, const std::string& characterName) {
    if (characterName.empty()) {
        return;
    }

    const SceneData::ImportedModelContext* model = nullptr;
    for (const auto& m : ctx.scene.importedModelContexts) {
        if (m.importName == characterName) {
            model = &m;
            break;
        }
    }
    if (!model || model->skeletonNodes.empty()) {
        return;
    }

    ImGui::PushID(characterName.c_str());
    if (!ImGui::TreeNode("Bone Sockets (Attachments)")) {
        ImGui::PopID();
        return;
    }

    auto& form = g_forms[characterName];
    if (form.boneName.empty()) {
        RigAuthoring::BoneView selected;
        if (RigAuthoring::selectedBone(ctx.scene, selected) &&
            selected.character == characterName && !selected.name.empty()) {
            form.boneName = selected.name;
        } else {
            for (const auto& node : model->skeletonNodes) {
                if (node.name.find("RightHand") != std::string::npos) {
                    form.boneName = node.name;
                    break;
                }
            }
            if (form.boneName.empty()) {
                form.boneName = model->skeletonNodes.front().name;
            }
        }
    }

    const auto objects = collectAttachableObjects(ctx.scene, characterName);
    if (form.objectName.empty() && !objects.empty()) {
        form.objectName = objects.front();
    }

    const char* objPreview = form.objectName.empty() ? "(none)" : form.objectName.c_str();
    if (ImGui::BeginCombo("Object", objPreview)) {
        for (const auto& objName : objects) {
            const bool isSelected = (objName == form.objectName);
            if (ImGui::Selectable(objName.c_str(), isSelected)) {
                form.objectName = objName;
            }
            if (isSelected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }

    const char* bonePreview = form.boneName.empty() ? "(none)" : form.boneName.c_str();
    if (ImGui::BeginCombo("Bone", bonePreview)) {
        for (const auto& node : model->skeletonNodes) {
            const bool isSelected = (node.name == form.boneName);
            if (ImGui::Selectable(node.name.c_str(), isSelected)) {
                form.boneName = node.name;
            }
            if (isSelected) {
                ImGui::SetItemDefaultFocus();
            }
        }
        ImGui::EndCombo();
    }

    ImGui::Checkbox("Keep world pose", &form.keepWorldPose);
    ImGui::SameLine();
    const bool canAttach = !form.objectName.empty() && !form.boneName.empty();
    if (!canAttach) {
        ImGui::BeginDisabled();
    }
    if (ImGui::SmallButton("Attach")) {
        BoneAttachment::Entry entry;
        entry.object_name = form.objectName;
        entry.character = characterName;
        entry.bone_name = form.boneName;
        entry.enabled = true;
        const rtapi::Result res = rtapi::attachObjectToBone(entry, form.keepWorldPose);
        form.statusError = !res.ok;
        form.statusText = res.ok ? ("Attached " + entry.object_name) : res.error;
    }
    if (!canAttach) {
        ImGui::EndDisabled();
    }

    if (!form.statusText.empty()) {
        if (form.statusError) {
            ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.4f, 1.0f), "%s", form.statusText.c_str());
        } else {
            ImGui::TextDisabled("%s", form.statusText.c_str());
        }
    }

    std::vector<BoneAttachment::Entry> entries;
    rtapi::listBoneAttachments(entries, characterName);
    if (!entries.empty()) {
        ImGui::Separator();
        for (auto entry : entries) {
            ImGui::PushID(entry.object_name.c_str());
            bool changed = false;
            changed |= ImGui::Checkbox("##enabled", &entry.enabled);
            ImGui::SameLine();
            ImGui::Text("%s -> %s", entry.object_name.c_str(), entry.bone_name.c_str());
            ImGui::SameLine();
            if (ImGui::SmallButton("Detach")) {
                const rtapi::Result res = rtapi::detachObjectFromBone(entry.object_name);
                form.statusError = !res.ok;
                form.statusText = res.ok ? ("Detached " + entry.object_name) : res.error;
                ImGui::PopID();
                continue;
            }

            float offset[3] = {entry.offset.x, entry.offset.y, entry.offset.z};
            float rot[3] = {entry.rotation_deg.x, entry.rotation_deg.y, entry.rotation_deg.z};
            float scl[3] = {entry.scale.x, entry.scale.y, entry.scale.z};
            if (ImGui::DragFloat3("Offset", offset, 0.005f)) {
                entry.offset = Vec3(offset[0], offset[1], offset[2]);
                changed = true;
            }
            if (ImGui::DragFloat3("Rotation", rot, 0.5f)) {
                entry.rotation_deg = Vec3(rot[0], rot[1], rot[2]);
                changed = true;
            }
            if (ImGui::DragFloat3("Scale", scl, 0.01f, 0.01f, 100.0f)) {
                entry.scale = Vec3(scl[0], scl[1], scl[2]);
                changed = true;
            }
            if (changed) {
                const rtapi::Result res = rtapi::attachObjectToBone(entry, false);
                if (!res.ok) {
                    form.statusError = true;
                    form.statusText = res.error;
                }
            }
            ImGui::PopID();
        }
    }

    ImGui::TreePop();
    ImGui::PopID();
}

} // namespace RigUI
