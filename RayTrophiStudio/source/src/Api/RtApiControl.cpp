#include "RtApiInternal.h"
#include "Api/RtApiAnimation.h"
#include "Animation/ControlRig.h"
#include "Animation/RigBindMath.h"
#include "Animation/RigPoseAuthoring.h"
#include "Animation/RigSelection.h"
#include "Api/RtApiRig.h"
#include "Api/RtApiRigIK.h"
#include "Api/RtApiRigSelection.h"
#include "ProjectManager.h"
#include "Backend/IBackend.h"
#include "Renderer.h"
#include "scene_data.h"
#include "scene_ui.h"
#ifndef RT_PLAYER
#include "../UI/CharacterStudioPanel.h"
#endif

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <unordered_set>

using json = nlohmann::json;

namespace rtapi {
namespace {

using ImportedModel = SceneData::ImportedModelContext;

struct RigPoseSnapshot {
    RigAuthoring::PoseAuthoringState pose;
    std::unordered_map<std::string, RigAuthoring::PoseAuthoringState> characterPoses;
};

// Stores user-authored Euler triplets so readback preserves e.g. ry=90/100 without gimbal flip.
std::unordered_map<std::string, Vec3>& authoredIkEulerMap() {
    static std::unordered_map<std::string, Vec3> map;
    return map;
}

std::string ikEulerKey(const std::string& character, const std::string& controlId) {
    return character + "::" + controlId;
}

class ControlPoseCommand final : public SceneCommand {
    RigPoseSnapshot before;
    RigPoseSnapshot after;
    std::string description;

    void apply(UIContext& ctx, const RigPoseSnapshot& snap) {
        ctx.scene.rigView.pose = snap.pose;
        ctx.scene.rigView.character_poses = snap.characterPoses;
        ctx.scene.rigView.pose.invalidateEvaluation();
        ctx.start_render = true;
        ctx.renderer.resetCPUAccumulation();
        if (ctx.backend_ptr) {
            ctx.backend_ptr->resetAccumulation();
        }
        ProjectManager::getInstance().markModified();
    }

  public:
    ControlPoseCommand(RigPoseSnapshot b, RigPoseSnapshot a, std::string desc)
        : before(std::move(b)), after(std::move(a)), description(std::move(desc)) {}

    void execute(UIContext& ctx) override {
        apply(ctx, after);
    }
    void undo(UIContext& ctx) override {
        apply(ctx, before);
    }
    Type getType() const override {
        return Type::Generic;
    }
    bool isHeavyGeometry() const override {
        return false;
    }
    std::string getDescription() const override {
        return description;
    }
};

ImportedModel* findCharacterModel(SceneData& scene, const std::string& character) {
    for (auto& m : scene.importedModelContexts) {
        if (m.importName == character) {
            return &m;
        }
    }
    return nullptr;
}

bool findIKControlDef(const ImportedModel& model,
                      const std::string& name,
                      RigAuthoring::IKControl& out) {
    for (const auto& ik : model.rigAnatomy.controls) {
        if (ik.name == name) {
            out = ik;
            return true;
        }
    }
    return false;
}

const RayTrophi::SceneNode* findNode(const RayTrophi::NodeHierarchy& h,
                                     const std::string& uniqueName) {
    for (const auto& n : h.nodes) {
        if (n.uniqueName == uniqueName) {
            return &n;
        }
    }
    return nullptr;
}

Vec3 mirrorWorldPointInRigSpace(const Vec3& worldPt, const Matrix4x4& placement) {
    Matrix4x4 inv;
    if (RigAuthoring::bindAffineInverse(placement, inv)) {
        Vec3 local = inv.transform_point(worldPt);
        local.x = -local.x;
        return placement.transform_point(local);
    }
    return Vec3(-worldPt.x, worldPt.y, worldPt.z);
}

void clearStalePoseStateIfInvalid(SceneData& scene) {
    static int s_lastLoadCounter = -1;
    if (s_lastLoadCounter != scene.load_counter) {
        s_lastLoadCounter = scene.load_counter;
        authoredIkEulerMap().clear();
        scene.rigView.pose = RigAuthoring::PoseAuthoringState{};
        scene.rigView.character_poses.clear();
        return;
    }
    // Prune saved poses for characters removed from the scene, and prune stale IK keys.
    auto pruneIKKeys = [](RigAuthoring::PoseAuthoringState& st, const ImportedModel& owner) {
        for (auto ikIt = st.ik.begin(); ikIt != st.ik.end();) {
            RigAuthoring::IKControl dummy;
            if (!findIKControlDef(owner, ikIt->first, dummy)) {
                ikIt = st.ik.erase(ikIt);
            } else {
                ++ikIt;
            }
        }
        for (auto ikIt = st.previewIK.begin(); ikIt != st.previewIK.end();) {
            RigAuthoring::IKControl dummy;
            if (!findIKControlDef(owner, ikIt->first, dummy)) {
                ikIt = st.previewIK.erase(ikIt);
            } else {
                ++ikIt;
            }
        }
    };
    for (auto it = scene.rigView.character_poses.begin();
         it != scene.rigView.character_poses.end();) {
        auto* savedOwner = findCharacterModel(scene, it->first);
        if (!savedOwner) {
            it = scene.rigView.character_poses.erase(it);
        } else {
            pruneIKKeys(it->second, *savedOwner);
            ++it;
        }
    }
    auto& poseState = scene.rigView.pose;
    if (poseState.character.empty()) {
        return;
    }
    auto* owner = findCharacterModel(scene, poseState.character);
    if (!owner) {
        poseState = RigAuthoring::PoseAuthoringState{};
        return;
    }
    pruneIKKeys(poseState, *owner);
    for (auto it = poseState.locals.begin(); it != poseState.locals.end();) {
        if (!findNode(owner->nodeHierarchy, it->first)) {
            it = poseState.locals.erase(it);
        } else {
            ++it;
        }
    }
}

void switchActiveCharacter(RigPoseSnapshot& snap, const std::string& character) {
    if (!snap.pose.character.empty() && snap.pose.character != character) {
        snap.characterPoses[snap.pose.character] = snap.pose;
        auto it = snap.characterPoses.find(character);
        if (it != snap.characterPoses.end()) {
            snap.pose = it->second;
        } else {
            snap.pose = RigAuthoring::PoseAuthoringState{};
            snap.pose.character = character;
        }
        snap.pose.invalidateEvaluation();
    } else {
        snap.pose.character = character;
    }
    snap.pose.active = true;
}

bool matchBindIKPose(const ImportedModel& model,
                     const RigAuthoring::IKControl& ikDef,
                     const Matrix4x4& placement,
                     RigAuthoring::IKPose& outPose,
                     std::string& error) {
    if (!RigAuthoring::matchIKPose(model.nodeHierarchy, ikDef, placement, outPose, error)) {
        return false;
    }
    outPose.pole = RigAuthoring::computeBindPole(
        model.nodeHierarchy, ikDef, placement, outPose.pole);
    outPose.enabled = true;
    outPose.orientationEnabled = true;
    return true;
}

bool ensureControlRigRuntime(SceneData& scene,
                             ImportedModel& model,
                             RayTrophi::NodeHierarchy& outPose,
                             Matrix4x4& outPlacement,
                             RigAuthoring::ControlRig& outRig,
                             std::string& error) {
    clearStalePoseStateIfInvalid(scene);
    if (!RigAuthoring::rigScenePlacement(scene, model.importName, outPlacement, error)) {
        outPlacement = Matrix4x4::identity();
    }
    if (!RigAuthoring::currentPoseHierarchy(scene, model.importName, outPose, error, true)) {
        return false;
    }
    if (model.rigAnatomy.controls.empty() && !model.rigAnatomy.chains.empty()) {
        RigAuthoring::IKPoses matched;
        std::string ikErr;
        if (RigAuthoring::ensureAutoLimbIKControls(
                model.rigAnatomy, outPose, outPlacement, matched, ikErr) &&
            !matched.empty()) {
            auto& targetPose = (scene.rigView.pose.character == model.importName ||
                                scene.rigView.pose.character.empty())
                                   ? scene.rigView.pose
                                   : scene.rigView.character_poses[model.importName];
            targetPose.active = true;
            targetPose.character = model.importName;
            for (const auto& kv : matched) {
                if (!targetPose.ik.count(kv.first)) {
                    targetPose.ik[kv.first] = kv.second;
                }
            }
            targetPose.invalidateEvaluation();
            ++model.rigRevision;
        }
    }
    outRig = RigAuthoring::deriveControlRig(model.rigAnatomy, outPose);
    return true;
}

bool readFiniteFloat(const json& obj, const char* key, float& out, std::string& error) {
    if (!obj.contains(key)) {
        return false;
    }
    if (!obj[key].is_number()) {
        error = std::string("invalid_parameter:") + key;
        return false;
    }
    const double v = obj[key].get<double>();
    if (!std::isfinite(v)) {
        error = std::string("nonfinite_parameter:") + key;
        return false;
    }
    out = static_cast<float>(v);
    return true;
}

bool readVec3(const json& obj, const char* key, Vec3& out, std::string& error) {
    if (!obj.contains(key)) {
        return false;
    }
    const auto& arr = obj[key];
    if (!arr.is_array() || arr.size() != 3 ||
        !arr[0].is_number() || !arr[1].is_number() || !arr[2].is_number()) {
        error = std::string("invalid_parameter:") + key;
        return false;
    }
    const double x = arr[0].get<double>();
    const double y = arr[1].get<double>();
    const double z = arr[2].get<double>();
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        error = std::string("nonfinite_parameter:") + key;
        return false;
    }
    out = Vec3(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
    return true;
}

bool hasChannel(const RigAuthoring::ControlDefinition& def, const std::string& id) {
    for (const auto& ch : def.channels) {
        if (ch.id == id) {
            return true;
        }
    }
    return false;
}

json controlStateJson(const SceneData& scene,
                      const ImportedModel& model,
                      const std::string& character,
                      const RigAuthoring::ControlDefinition& def,
                      const RayTrophi::NodeHierarchy& pose,
                      const Matrix4x4& placement) {
    json j = RigAuthoring::serializeControlDefinition(def);
    json values = json::object();

    const RigAuthoring::PoseAuthoringState* posePtr = &scene.rigView.pose;
    if (posePtr->character != character) {
        auto sIt = scene.rigView.character_poses.find(character);
        if (sIt != scene.rigView.character_poses.end()) {
            posePtr = &sIt->second;
        }
    }
    const auto& poseState = *posePtr;

    if (def.binding == "ik" || def.binding == "aim" || def.binding == "pole") {
        RigAuthoring::IKPose ikPose;
        bool havePose = false;
        if (poseState.character == character) {
            auto it = poseState.ik.find(def.target);
            if (it != poseState.ik.end()) {
                ikPose = it->second;
                havePose = true;
            }
        }
        if (!havePose) {
            RigAuthoring::IKControl ikDef;
            std::string mErr;
            if (findIKControlDef(model, def.target, ikDef) &&
                matchBindIKPose(model, ikDef, placement, ikPose, mErr)) {
                havePose = true;
            }
        }
        if (havePose) {
            if (def.binding == "pole") {
                values["tx"] = ikPose.pole.x;
                values["ty"] = ikPose.pole.y;
                values["tz"] = ikPose.pole.z;
                values["pole"] = {ikPose.pole.x, ikPose.pole.y, ikPose.pole.z};
            } else {
                const Vec3 worldOffset = placement.transform_vector(def.offset);
                values["enabled"] = ikPose.enabled;
                values["ik_weight"] = ikPose.blend;
                values["tx"] = ikPose.target.x + worldOffset.x;
                values["ty"] = ikPose.target.y + worldOffset.y;
                values["tz"] = ikPose.target.z + worldOffset.z;
                values["pole"] = {ikPose.pole.x, ikPose.pole.y, ikPose.pole.z};
                Vec3 reportedEuler(0.0f, 0.0f, 0.0f);
                bool isLimited = false;
                auto eIt = authoredIkEulerMap().find(ikEulerKey(character, def.id));
                if (eIt != authoredIkEulerMap().end()) {
                    reportedEuler = eIt->second;
                }
                // Check actual constrained tip bone orientation against authored target.
                RigAuthoring::IKControl ikDef;
                RigAuthoring::IKPose bindMatch;
                RigAuthoring::IKPose actualMatch;
                std::string mErr;
                if (findIKControlDef(model, def.target, ikDef) &&
                    matchBindIKPose(model, ikDef, placement, bindMatch, mErr) &&
                    RigAuthoring::matchIKPose(pose, ikDef, placement, actualMatch, mErr)) {
                    Quaternion actualDelta = actualMatch.orientationWorld * bindMatch.orientationWorld.conjugate();
                    actualDelta.normalize();
                    const Matrix4x4 authoredM =
                        Matrix4x4::composeTRS(Vec3(0, 0, 0), reportedEuler, Vec3(1, 1, 1));
                    Quaternion authoredDelta = Quaternion::fromMatrix(authoredM);
                    authoredDelta.normalize();
                    float qDot = std::fabs(authoredDelta.x * actualDelta.x +
                                           authoredDelta.y * actualDelta.y +
                                           authoredDelta.z * actualDelta.z +
                                           authoredDelta.w * actualDelta.w);
                    qDot = std::clamp(qDot, 0.0f, 1.0f);
                    const float angleErrDeg = 2.0f * std::acos(qDot) * (180.0f / 3.14159265358979323846f);
                    if (angleErrDeg > 0.5f) {
                        isLimited = true;
                        Vec3 dPos, dRot, dScale;
                        actualDelta.toMatrix().decompose(dPos, dRot, dScale);
                        // Preserve single-axis sign cleanly for readability.
                        if (std::fabs(reportedEuler.x) > 0.5f &&
                            std::fabs(reportedEuler.y) <= 0.5f &&
                            std::fabs(reportedEuler.z) <= 0.5f) {
                            const float actualAng = 2.0f * std::acos(std::clamp(std::fabs(actualDelta.w), 0.0f, 1.0f)) *
                                                    (180.0f / 3.14159265358979323846f);
                            reportedEuler = Vec3(std::copysign(actualAng, reportedEuler.x), 0.0f, 0.0f);
                        } else {
                            reportedEuler = dRot;
                        }
                    }
                }
                values["rx"] = reportedEuler.x;
                values["ry"] = reportedEuler.y;
                values["rz"] = reportedEuler.z;
                values["limited"] = isLimited;
            }
        }
    } else if (def.binding == "driven") {
        values["value"] = 0.0f;
    } else {
        const auto* baseNode = findNode(model.nodeHierarchy, def.target);
        const auto* curNode = findNode(pose, def.target);
        Matrix4x4 baseMat = baseNode ? baseNode->localBind : Matrix4x4::identity();
        Matrix4x4 curMat = curNode ? curNode->localBind : baseMat;
        if (poseState.character == character) {
            auto it = poseState.locals.find(def.target);
            if (it != poseState.locals.end()) {
                curMat = it->second;
            }
        }
        Vec3 basePos, baseRot, baseScale;
        Vec3 curPos, curRot, curScale;
        baseMat.decompose(basePos, baseRot, baseScale);
        curMat.decompose(curPos, curRot, curScale);
        values["tx"] = curPos.x - basePos.x;
        values["ty"] = curPos.y - basePos.y;
        values["tz"] = curPos.z - basePos.z;
        values["rx"] = curRot.x - baseRot.x;
        values["ry"] = curRot.y - baseRot.y;
        values["rz"] = curRot.z - baseRot.z;
    }

    j["values"] = values;
    j["selected"] = RigAuthoring::isBoneSelected(scene.rigView, character, def.anchorBone) ||
                    RigAuthoring::isBoneSelected(scene.rigView, character, def.target);
    return j;
}

void commitPoseChange(UIContext& ctx,
                      const RigPoseSnapshot& before,
                      const RigPoseSnapshot& after,
                      const std::string& label) {
    if (g_history) {
        g_history->executeAndRecord(
            ctx, std::make_unique<ControlPoseCommand>(before, after, label));
    } else {
        ctx.scene.rigView.pose = after.pose;
        ctx.scene.rigView.character_poses = after.characterPoses;
        ctx.scene.rigView.pose.invalidateEvaluation();
        ctx.start_render = true;
        ctx.renderer.resetCPUAccumulation();
        if (ctx.backend_ptr) {
            ctx.backend_ptr->resetAccumulation();
        }
        ProjectManager::getInstance().markModified();
    }
}

Result buildResponseForControl(const std::string& character,
                               ImportedModel& model,
                               const RigAuthoring::ControlDefinition& def,
                               std::string& jsonOut) {
    RayTrophi::NodeHierarchy evalPose;
    Matrix4x4 placement;
    std::string error;
    if (!RigAuthoring::rigScenePlacement(g_ctx->scene, character, placement, error)) {
        placement = Matrix4x4::identity();
    }
    if (!RigAuthoring::currentPoseHierarchy(g_ctx->scene, character, evalPose, error, true)) {
        return Result::fail(error);
    }
    jsonOut = controlStateJson(g_ctx->scene, model, character, def, evalPose, placement).dump();
    return Result::success();
}

} // namespace

Result listRigControlRig(const std::string& character, std::string& jsonOut) {
    jsonOut.clear();
    if (!g_ctx) {
        return Result::fail("api_not_bound");
    }
    auto* model = findCharacterModel(g_ctx->scene, character);
    if (!model) {
        return Result::fail("unknown_character");
    }
    RayTrophi::NodeHierarchy pose;
    Matrix4x4 placement;
    RigAuthoring::ControlRig rig;
    std::string error;
    if (!ensureControlRigRuntime(g_ctx->scene, *model, pose, placement, rig, error)) {
        return Result::fail(error);
    }
    json items = json::array();
    for (const auto& def : rig.controls) {
        items.push_back(controlStateJson(g_ctx->scene, *model, character, def, pose, placement));
    }
    json out = {
        {"character", character},
        {"count", items.size()},
        {"controls", items},
    };
    jsonOut = out.dump();
    return Result::success();
}

Result getRigControl(const std::string& character,
                     const std::string& controlId,
                     std::string& jsonOut) {
    jsonOut.clear();
    if (!g_ctx) {
        return Result::fail("api_not_bound");
    }
    auto* model = findCharacterModel(g_ctx->scene, character);
    if (!model) {
        return Result::fail("unknown_character");
    }
    RayTrophi::NodeHierarchy pose;
    Matrix4x4 placement;
    RigAuthoring::ControlRig rig;
    std::string error;
    if (!ensureControlRigRuntime(g_ctx->scene, *model, pose, placement, rig, error)) {
        return Result::fail(error);
    }
    const auto* def = RigAuthoring::findControl(rig, controlId);
    if (!def) {
        return Result::fail("unknown_control");
    }
    jsonOut = controlStateJson(g_ctx->scene, *model, character, *def, pose, placement).dump();
    return Result::success();
}

Result setRigControl(const std::string& character,
                     const std::string& controlId,
                     const std::string& valueJson,
                     std::string& jsonOut) {
    jsonOut.clear();
    if (!g_ctx) {
        return Result::fail("api_not_bound");
    }
    auto* model = findCharacterModel(g_ctx->scene, character);
    if (!model) {
        return Result::fail("unknown_character");
    }
    json payload;
    try {
        payload = json::parse(valueJson);
    } catch (const std::exception&) {
        return Result::fail("invalid_json");
    }
    if (!payload.is_object()) {
        return Result::fail("expected_object");
    }

    static const std::unordered_set<std::string> kKnownKeys = {
        "enabled", "ik_weight", "tx", "ty", "tz", "rx", "ry", "rz", "position", "pole",
    };
    for (auto it = payload.begin(); it != payload.end(); ++it) {
        if (!kKnownKeys.count(it.key())) {
            return Result::fail("unknown_control_field:" + it.key());
        }
    }

    RayTrophi::NodeHierarchy pose;
    Matrix4x4 placement;
    RigAuthoring::ControlRig rig;
    std::string error;
    if (!ensureControlRigRuntime(g_ctx->scene, *model, pose, placement, rig, error)) {
        return Result::fail(error);
    }
    const auto* def = RigAuthoring::findControl(rig, controlId);
    if (!def) {
        return Result::fail("unknown_control");
    }
    if (def->readonly) {
        return Result::fail("control_readonly");
    }
    if (def->binding == "driven") {
        return Result::fail("driven_control_not_yet_bound");
    }

    const RigPoseSnapshot beforeSnap{g_ctx->scene.rigView.pose, g_ctx->scene.rigView.character_poses};
    RigPoseSnapshot nextSnap = beforeSnap;
    switchActiveCharacter(nextSnap, character);
    auto& nextState = nextSnap.pose;

    if (def->binding == "pole") {
        RigAuthoring::IKControl ikDef;
        if (!findIKControlDef(*model, def->target, ikDef)) {
            return Result::fail("unknown_ik_control");
        }
        auto& ikPose = nextState.ik[def->target];
        if (!ikPose.enabled) {
            std::string mErr;
            if (!matchBindIKPose(*model, ikDef, placement, ikPose, mErr)) {
                return Result::fail(mErr);
            }
        }
        std::string parseErr;
        float v = 0.0f;
        if (readFiniteFloat(payload, "tx", v, parseErr)) {
            ikPose.pole.x = v;
        } else if (!parseErr.empty()) {
            return Result::fail(parseErr);
        }
        if (readFiniteFloat(payload, "ty", v, parseErr)) {
            ikPose.pole.y = v;
        } else if (!parseErr.empty()) {
            return Result::fail(parseErr);
        }
        if (readFiniteFloat(payload, "tz", v, parseErr)) {
            ikPose.pole.z = v;
        } else if (!parseErr.empty()) {
            return Result::fail(parseErr);
        }
        Vec3 poleVec;
        if (readVec3(payload, "pole", poleVec, parseErr)) {
            ikPose.pole = poleVec;
        } else if (!parseErr.empty()) {
            return Result::fail(parseErr);
        }
    } else if (def->binding == "ik" || def->binding == "aim") {
        RigAuthoring::IKControl ikDef;
        if (!findIKControlDef(*model, def->target, ikDef)) {
            return Result::fail("unknown_ik_control");
        }
        auto& ikPose = nextState.ik[def->target];
        const bool wasEnabled = ikPose.enabled && ikPose.blend > 0.0f;
        if (!ikPose.enabled) {
            std::string mErr;
            if (!matchBindIKPose(*model, ikDef, placement, ikPose, mErr)) {
                return Result::fail(mErr);
            }
        }
        if (payload.contains("enabled")) {
            if (!payload["enabled"].is_boolean()) {
                return Result::fail("invalid_parameter:enabled");
            }
            ikPose.enabled = payload["enabled"].get<bool>();
        } else {
            ikPose.enabled = true;
        }
        std::string parseErr;
        float v = 0.0f;
        if (readFiniteFloat(payload, "ik_weight", v, parseErr)) {
            ikPose.blend = std::clamp(v, 0.0f, 1.0f);
        } else if (!parseErr.empty()) {
            return Result::fail(parseErr);
        }
        const bool nowEnabled = ikPose.enabled && ikPose.blend > 0.0f;
        // Zero-jump IK -> FK transition: bake the currently solved limb locals.
        if (wasEnabled && !nowEnabled) {
            for (const std::string& bName : {ikDef.root, ikDef.mid, ikDef.tip}) {
                if (const auto* n = findNode(pose, bName)) {
                    nextState.locals[bName] = n->localBind;
                }
            }
        }
        // Zero-jump FK -> IK transition: re-match target/pole/orientation from current FK pose.
        if (!wasEnabled && nowEnabled &&
            !payload.contains("tx") && !payload.contains("ty") && !payload.contains("tz") &&
            !payload.contains("position")) {
            RigAuthoring::IKPose fkMatched;
            std::string mErr;
            if (RigAuthoring::matchIKPose(pose, ikDef, placement, fkMatched, mErr)) {
                ikPose.target = fkMatched.target;
                ikPose.pole = RigAuthoring::computeBindPole(
                    pose, ikDef, placement, fkMatched.pole);
                ikPose.orientationWorld = fkMatched.orientationWorld;
                ikPose.orientationEnabled = true;
            }
        }
        const Vec3 worldOffset = placement.transform_vector(def->offset);
        if (readFiniteFloat(payload, "tx", v, parseErr)) {
            ikPose.target.x = v - worldOffset.x;
        } else if (!parseErr.empty()) {
            return Result::fail(parseErr);
        }
        if (readFiniteFloat(payload, "ty", v, parseErr)) {
            ikPose.target.y = v - worldOffset.y;
        } else if (!parseErr.empty()) {
            return Result::fail(parseErr);
        }
        if (readFiniteFloat(payload, "tz", v, parseErr)) {
            ikPose.target.z = v - worldOffset.z;
        } else if (!parseErr.empty()) {
            return Result::fail(parseErr);
        }
        Vec3 posVec;
        if (readVec3(payload, "position", posVec, parseErr)) {
            ikPose.target = posVec - worldOffset;
        } else if (!parseErr.empty()) {
            return Result::fail(parseErr);
        }
        Vec3 poleVec;
        if (readVec3(payload, "pole", poleVec, parseErr)) {
            ikPose.pole = poleVec;
        } else if (!parseErr.empty()) {
            return Result::fail(parseErr);
        }
        // Absolute paw/end-effector rotation relative to bind orientation (no accumulation!).
        if (payload.contains("rx") || payload.contains("ry") || payload.contains("rz")) {
            const std::string key = ikEulerKey(character, def->id);
            Vec3 authoredDeg(0.0f, 0.0f, 0.0f);
            auto eIt = authoredIkEulerMap().find(key);
            if (eIt != authoredIkEulerMap().end()) {
                authoredDeg = eIt->second;
            }
            if (readFiniteFloat(payload, "rx", v, parseErr)) authoredDeg.x = v;
            else if (!parseErr.empty()) return Result::fail(parseErr);
            if (readFiniteFloat(payload, "ry", v, parseErr)) authoredDeg.y = v;
            else if (!parseErr.empty()) return Result::fail(parseErr);
            if (readFiniteFloat(payload, "rz", v, parseErr)) authoredDeg.z = v;
            else if (!parseErr.empty()) return Result::fail(parseErr);
            authoredIkEulerMap()[key] = authoredDeg;

            RigAuthoring::IKPose bindMatch;
            std::string bErr;
            if (matchBindIKPose(*model, ikDef, placement, bindMatch, bErr)) {
                const Matrix4x4 deltaM =
                    Matrix4x4::composeTRS(Vec3(0, 0, 0), authoredDeg, Vec3(1, 1, 1));
                Quaternion deltaQ = Quaternion::fromMatrix(deltaM);
                deltaQ.normalize();
                ikPose.orientationEnabled = true;
                ikPose.orientationWorld = deltaQ * bindMatch.orientationWorld;
                ikPose.orientationWorld.normalize();
            }
        }
    } else {
        const auto* baseNode = findNode(model->nodeHierarchy, def->target);
        if (!baseNode) {
            return Result::fail("unknown_bone");
        }
        Matrix4x4 baseMat = baseNode->localBind;
        Matrix4x4 curMat = baseMat;
        auto itLocal = nextState.locals.find(def->target);
        if (itLocal != nextState.locals.end()) {
            curMat = itLocal->second;
        }
        Vec3 basePos, baseRot, baseScale;
        Vec3 curPos, curRot, curScale;
        baseMat.decompose(basePos, baseRot, baseScale);
        curMat.decompose(curPos, curRot, curScale);
        Vec3 newPos = curPos;
        Vec3 newRot = curRot;

        const bool allowsTranslate = hasChannel(*def, "tx") || hasChannel(*def, "ty") ||
                                     hasChannel(*def, "tz");
        std::string parseErr;
        float v = 0.0f;
        if (payload.contains("tx") || payload.contains("ty") || payload.contains("tz")) {
            if (!allowsTranslate) {
                return Result::fail("control_is_rotation_only");
            }
            if (readFiniteFloat(payload, "tx", v, parseErr)) newPos.x = basePos.x + v;
            else if (!parseErr.empty()) return Result::fail(parseErr);
            if (readFiniteFloat(payload, "ty", v, parseErr)) newPos.y = basePos.y + v;
            else if (!parseErr.empty()) return Result::fail(parseErr);
            if (readFiniteFloat(payload, "tz", v, parseErr)) newPos.z = basePos.z + v;
            else if (!parseErr.empty()) return Result::fail(parseErr);
        }
        if (readFiniteFloat(payload, "rx", v, parseErr)) newRot.x = baseRot.x + v;
        else if (!parseErr.empty()) return Result::fail(parseErr);
        if (readFiniteFloat(payload, "ry", v, parseErr)) newRot.y = baseRot.y + v;
        else if (!parseErr.empty()) return Result::fail(parseErr);
        if (readFiniteFloat(payload, "rz", v, parseErr)) newRot.z = baseRot.z + v;
        else if (!parseErr.empty()) return Result::fail(parseErr);

        const Matrix4x4 newLocal = Matrix4x4::composeTRS(newPos, newRot, baseScale);
        nextState.locals[def->target] = newLocal;

        if (def->id == "root") {
            Matrix4x4 oldWorld = placement * curMat;
            Matrix4x4 newWorld = placement * newLocal;
            Matrix4x4 invOldWorld;
            if (RigAuthoring::bindAffineInverse(oldWorld, invOldWorld)) {
                const Matrix4x4 deltaWorld = newWorld * invOldWorld;
                Quaternion deltaQ = Quaternion::fromMatrix(deltaWorld);
                deltaQ.normalize();
                for (auto& kv : nextState.ik) {
                    if (kv.second.enabled) {
                        kv.second.target = deltaWorld.transform_point(kv.second.target);
                        kv.second.pole = deltaWorld.transform_point(kv.second.pole);
                        if (kv.second.orientationEnabled) {
                            kv.second.orientationWorld = deltaQ * kv.second.orientationWorld;
                            kv.second.orientationWorld.normalize();
                        }
                    }
                }
            }
        }
    }

    ++nextState.serial;
    commitPoseChange(*g_ctx, beforeSnap, nextSnap, "Set control " + controlId);
    return buildResponseForControl(character, *model, *def, jsonOut);
}

Result selectRigControl(const std::string& character,
                        const std::string& controlId,
                        bool addToSelection,
                        std::string& jsonOut) {
    jsonOut.clear();
    if (!g_ctx) {
        return Result::fail("api_not_bound");
    }
    auto* model = findCharacterModel(g_ctx->scene, character);
    if (!model) {
        return Result::fail("unknown_character");
    }
    RayTrophi::NodeHierarchy pose;
    Matrix4x4 placement;
    RigAuthoring::ControlRig rig;
    std::string error;
    if (!ensureControlRigRuntime(g_ctx->scene, *model, pose, placement, rig, error)) {
        return Result::fail(error);
    }
    const auto* def = RigAuthoring::findControl(rig, controlId);
    if (!def) {
        return Result::fail("unknown_control");
    }
    const std::string mode = addToSelection ? "toggle" : "replace";
    const Result sel = selectRigBones(
        character, {def->anchorBone}, def->anchorBone, mode, def->anchorBone);
    if (!sel.ok) {
        return sel;
    }
    json out = {
        {"ok", true},
        {"character", character},
        {"control", controlId},
        {"bone", def->anchorBone},
        {"multi_select", addToSelection},
    };
    jsonOut = out.dump();
    return Result::success();
}

Result resetRigControl(const std::string& character,
                       const std::string& controlId,
                       std::string& jsonOut) {
    jsonOut.clear();
    if (!g_ctx) {
        return Result::fail("api_not_bound");
    }
    auto* model = findCharacterModel(g_ctx->scene, character);
    if (!model) {
        return Result::fail("unknown_character");
    }
    RayTrophi::NodeHierarchy pose;
    Matrix4x4 placement;
    RigAuthoring::ControlRig rig;
    std::string error;
    if (!ensureControlRigRuntime(g_ctx->scene, *model, pose, placement, rig, error)) {
        return Result::fail(error);
    }
    const auto* def = RigAuthoring::findControl(rig, controlId);
    if (!def) {
        return Result::fail("unknown_control");
    }
    if (def->binding == "driven") {
        return Result::fail("driven_control_not_yet_bound");
    }

    const RigPoseSnapshot beforeSnap{g_ctx->scene.rigView.pose, g_ctx->scene.rigView.character_poses};
    RigPoseSnapshot nextSnap = beforeSnap;
    switchActiveCharacter(nextSnap, character);
    auto& nextState = nextSnap.pose;

    authoredIkEulerMap().erase(ikEulerKey(character, def->id));

    if (def->binding == "ik" || def->binding == "aim" || def->binding == "pole") {
        RigAuthoring::IKControl ikDef;
        if (findIKControlDef(*model, def->target, ikDef)) {
            RigAuthoring::IKPose matched;
            std::string mErr;
            if (matchBindIKPose(*model, ikDef, placement, matched, mErr)) {
                if (def->binding == "pole") {
                    nextState.ik[def->target].pole = matched.pole;
                } else {
                    nextState.ik[def->target] = matched;
                }
            }
        }
    } else {
        nextState.locals.erase(def->target);
        if (def->id == "root") {
            for (const auto& ikDef : model->rigAnatomy.controls) {
                RigAuthoring::IKPose matched;
                std::string mErr;
                if (matchBindIKPose(*model, ikDef, placement, matched, mErr)) {
                    nextState.ik[ikDef.name] = matched;
                }
            }
        }
    }
    ++nextState.serial;
    commitPoseChange(*g_ctx, beforeSnap, nextSnap, "Reset control " + controlId);
    return buildResponseForControl(character, *model, *def, jsonOut);
}

Result mirrorRigControl(const std::string& character,
                        const std::string& controlId,
                        std::string& jsonOut) {
    jsonOut.clear();
    if (!g_ctx) {
        return Result::fail("api_not_bound");
    }
    auto* model = findCharacterModel(g_ctx->scene, character);
    if (!model) {
        return Result::fail("unknown_character");
    }
    RayTrophi::NodeHierarchy pose;
    Matrix4x4 placement;
    RigAuthoring::ControlRig rig;
    std::string error;
    if (!ensureControlRigRuntime(g_ctx->scene, *model, pose, placement, rig, error)) {
        return Result::fail(error);
    }
    const auto* src = RigAuthoring::findControl(rig, controlId);
    if (!src) {
        return Result::fail("unknown_control");
    }
    if (src->mirrorId.empty()) {
        return Result::fail("control_has_no_mirror");
    }
    const auto* dst = RigAuthoring::findControl(rig, src->mirrorId);
    if (!dst) {
        return Result::fail("mirror_control_missing");
    }

    const RigPoseSnapshot beforeSnap{g_ctx->scene.rigView.pose, g_ctx->scene.rigView.character_poses};
    RigPoseSnapshot nextSnap = beforeSnap;
    switchActiveCharacter(nextSnap, character);
    auto& nextState = nextSnap.pose;

    Matrix4x4 mirrorFrame = placement;
    if (const auto* rootDef = RigAuthoring::findControl(rig, "root")) {
        auto itLocal = nextState.locals.find(rootDef->target);
        if (itLocal != nextState.locals.end()) {
            mirrorFrame = placement * itLocal->second;
        } else if (const auto* rNode = findNode(model->nodeHierarchy, rootDef->target)) {
            mirrorFrame = placement * rNode->localBind;
        }
    }

    if (src->binding == "ik" || src->binding == "aim" || src->binding == "pole") {
        auto it = nextState.ik.find(src->target);
        if (it == nextState.ik.end()) {
            return Result::fail("source_control_has_no_pose");
        }
        RigAuthoring::IKPose mirrored = it->second;
        mirrored.target = mirrorWorldPointInRigSpace(it->second.target, mirrorFrame);
        mirrored.pole = mirrorWorldPointInRigSpace(it->second.pole, mirrorFrame);
        if (it->second.orientationEnabled) {
            Quaternion fq = Quaternion::fromMatrix(mirrorFrame);
            fq.normalize();
            Quaternion localQ = fq.conjugate() * it->second.orientationWorld;
            localQ.y = -localQ.y;
            localQ.z = -localQ.z;
            localQ.normalize();
            mirrored.orientationWorld = fq * localQ;
            mirrored.orientationWorld.normalize();
        }
        nextState.ik[dst->target] = mirrored;
        auto eIt = authoredIkEulerMap().find(ikEulerKey(character, src->id));
        if (eIt != authoredIkEulerMap().end()) {
            authoredIkEulerMap()[ikEulerKey(character, dst->id)] =
                Vec3(eIt->second.x, -eIt->second.y, -eIt->second.z);
        }
    } else {
        const auto* srcBase = findNode(model->nodeHierarchy, src->target);
        const auto* dstBase = findNode(model->nodeHierarchy, dst->target);
        if (!srcBase || !dstBase) {
            return Result::fail("unknown_bone");
        }
        auto it = nextState.locals.find(src->target);
        if (it == nextState.locals.end()) {
            nextState.locals.erase(dst->target);
        } else {
            Vec3 sbPos, sbRot, sbScale;
            Vec3 sPos, sRot, sScale;
            Vec3 dbPos, dbRot, dbScale;
            srcBase->localBind.decompose(sbPos, sbRot, sbScale);
            it->second.decompose(sPos, sRot, sScale);
            dstBase->localBind.decompose(dbPos, dbRot, dbScale);
            const Vec3 dPos = sPos - sbPos;
            const Vec3 dRot = sRot - sbRot;
            const Vec3 mPos(dbPos.x - dPos.x, dbPos.y + dPos.y, dbPos.z + dPos.z);
            const Vec3 mRot(dbRot.x + dRot.x, dbRot.y - dRot.y, dbRot.z - dRot.z);
            nextState.locals[dst->target] = Matrix4x4::composeTRS(mPos, mRot, dbScale);
        }
    }

    ++nextState.serial;
    commitPoseChange(*g_ctx, beforeSnap, nextSnap, "Mirror control " + controlId);
    return buildResponseForControl(character, *model, *dst, jsonOut);
}

Result setRigStudioStage(const std::string& stage,
                         const std::string& step,
                         std::string& jsonOut) {
    jsonOut.clear();
#ifdef RT_PLAYER
    (void)stage;
    (void)step;
    return Result::fail("studio_only");
#else
    if (!CharacterStudio::setStage(stage, step)) {
        return Result::fail("invalid_studio_stage");
    }
    json result = CharacterStudio::panelStateJson();
    result["ok"] = true;
    jsonOut = result.dump();
    return Result::success();
#endif
}

} // namespace rtapi
