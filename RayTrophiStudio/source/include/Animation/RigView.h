#pragma once
#include "Animation/RigViewState.h"
#include <cstdint>

struct SceneData;
namespace RigAuthoring {
bool rigScenePlacement(const SceneData&,const std::string& character,Matrix4x4& output,std::string& error);
struct RigCopyBone { std::string source_bone, target_bone; };
struct BoneView {
    std::string character, name, parent, pose_source;
    int bone_index = -1;
    bool weighted = false;
    bool authoring_owned = false;
    uint64_t rig_revision = 0;
    std::string template_id;
    int template_version=1;
    bool in_bonedata=false, in_skeleton_nodes=false, in_node_hierarchy=false, in_ozz_skeleton=false;
    Matrix4x4 scene_transform = Matrix4x4::identity();
    Matrix4x4 local_rest;
    Matrix4x4 world = Matrix4x4::identity();
};
bool listBones(const SceneData&, const std::string& character, std::vector<BoneView>&, std::string& error);
std::vector<std::string> listCharacters(const SceneData&);
bool selectBone(SceneData&, const std::string& character, const std::string& bone, std::string& error);
void clearSelection(SceneData&);
void clearPoseSnapshots(SceneData&);
bool selectedBone(const SceneData&, BoneView&);
void captureGlobals(SceneData&, const std::string& character, const JointGlobals&, const std::string& source);
void captureRuntimeGlobals(SceneData&, const std::string& character, const std::vector<Matrix4x4>&,
                           const std::vector<int>& sceneToJoint);
}
