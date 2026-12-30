#include "Animation/RigPoseAuthoring.h"
#include "Animation/PhysicalAnimation.h"
#include "Animation/RigIKTimeline.h"
#include "Animation/RigPoseView.h"
#include "Animation/RigBindingScope.h"
#include "Animation/DeferredCpuSkinning.h"
#include "PerfProfile.h"
#include "globals.h"
#include <mutex>
#include <unordered_map>
#include "TriangleMesh.h"
#include <cmath>
namespace RigAuthoring {
namespace {
thread_local bool gpuAuthoringReady=false;
using Palette=std::vector<Matrix4x4>;
struct DeferredMesh {
 std::weak_ptr<TriangleMesh> mesh;
 std::weak_ptr<DNA::GeometryDetail> geometry;
 std::shared_ptr<const Palette> palette;
};
struct StatsEntry { std::weak_ptr<AnimationController> owner; AuthoringCpuSkinStats stats; };
std::mutex deferredMutex;
std::unordered_map<const TriangleMesh*,DeferredMesh> deferred;
std::unordered_map<std::string,StatsEntry> statsByCharacter;
void publishDeferred(const std::vector<std::shared_ptr<TriangleMesh>>& meshes,const Palette& palette) {
 if(meshes.empty())return;
 auto p=std::make_shared<const Palette>(palette); // one snapshot per character, not per part
 std::lock_guard<std::mutex> lock(deferredMutex);
 for(auto i=deferred.begin();i!=deferred.end();)if(i->second.mesh.expired())i=deferred.erase(i);else ++i;
 for(const auto& mesh:meshes)deferred[mesh.get()]={mesh,mesh->geometry,p};
}
void publishStats(const SceneData::ImportedModelContext& model,const AuthoringCpuSkinStats& stats) {
 std::lock_guard<std::mutex> lock(deferredMutex);
 for(auto i=statsByCharacter.begin();i!=statsByCharacter.end();)if(i->second.owner.expired())i=statsByCharacter.erase(i);else ++i;
 statsByCharacter[model.importName]={model.animator,stats};
}

const AnimationData* selectedClip(const SceneData& scene,const std::string& character) {
 const auto key=scene.rigView.pose.clips.find(character);if(key==scene.rigView.pose.clips.end())return nullptr;
 for(const auto& clip:scene.animationDataList)if(clip&&clip->rigAuthoring&&clip->modelName==character&&clip->name==key->second)return clip.get();return nullptr;
}
}
AuthoringGpuScope::AuthoringGpuScope(bool ready):previous(gpuAuthoringReady){gpuAuthoringReady=ready;}
AuthoringGpuScope::~AuthoringGpuScope(){gpuAuthoringReady=previous;}
AuthoringCpuSkinStats authoringCpuSkinStats(const SceneData& scene,const std::string& character){
 std::lock_guard<std::mutex> lock(deferredMutex);
 auto i=statsByCharacter.find(character);if(i==statsByCharacter.end())return {};
 for(const auto& model:scene.importedModelContexts)if(model.importName==character&&model.animator&&i->second.owner.lock()==model.animator)return i->second.stats;
 return {};
}
// The cache and counters belong to the one live project, not to a node name.
void clearProjectDeferredCpuSkinning(){
 std::lock_guard<std::mutex> lock(deferredMutex);
 deferred.clear();statsByCharacter.clear();
}
bool forgetDeferredCpuMesh(const TriangleMesh& mesh){std::lock_guard<std::mutex> lock(deferredMutex);return deferred.erase(&mesh)!=0;}
void forgetDeferredCpuSkinning(const SceneData& scene,const std::string& character){
 std::lock_guard<std::mutex> lock(deferredMutex);statsByCharacter.erase(character);
 for(const auto& object:scene.world.objects)if(auto mesh=std::dynamic_pointer_cast<TriangleMesh>(object);mesh&&meshBelongsToRig(scene,character,*mesh))deferred.erase(mesh.get());
}
bool refreshDeferredCpuMesh(TriangleMesh& mesh){
 std::shared_ptr<const Palette> palette;
 {std::lock_guard<std::mutex> lock(deferredMutex);auto i=deferred.find(&mesh);if(i==deferred.end())return false;
  if(i->second.mesh.lock().get()==&mesh&&i->second.geometry.lock()==mesh.geometry)palette=i->second.palette;
  deferred.erase(i);}
 if(!palette||palette->empty())return false;
 RTPERF_FRAME_SCOPE("anim.authoring.cpu_demand");
 const bool changed=mesh.applySkinning(*palette);
 // Even a pose-hash hit may follow a CPU update while the acceleration structure was stale.
 g_cpu_bvh_stale=true;
 return changed;
}
bool refreshDeferredCpuSkinning(const SceneData& scene,bool visibleOnly){
 bool changed=false;for(const auto& object:scene.world.objects)if(auto mesh=std::dynamic_pointer_cast<TriangleMesh>(object);mesh&&(!visibleOnly||mesh->visible))changed=refreshDeferredCpuMesh(*mesh)||changed;
 return changed;
}
bool canAuthorPose(const SceneData& scene,const std::string& character,std::string& error) {
    error.clear();
    if(scene.rigView.edit_mode) {
        error="rig_edit_active";
        return false;
    }
    for(const auto& model:scene.importedModelContexts)if(model.importName==character) {
        if(!model.authoringOwned) {
            error="rig_pose_requires_owned_rig";
            return false;
        }
        if(model.nodeHierarchy.empty()||!model.hasSkeletonRepresentation) {
            error="character_has_no_skeleton";
            return false;
        }
        if(model.nodeHierarchy.size()>4096) {
            error="rig_pose_limit";
            return false;
        }
        bool deforming=false;
        for(const auto& object:scene.world.objects) {
            auto mesh=std::dynamic_pointer_cast<TriangleMesh>(object);
            if(mesh&&meshBelongsToRig(scene,character,*mesh)&&mesh->hasSkinWeights()) {
                deforming=true;
                break;
            }
        }
        for(const auto& node:model.nodeHierarchy.nodes) {
            const auto index=scene.boneData.boneNameToIndex.find(node.uniqueName);
            const auto offset=scene.boneData.boneOffsetMatrices.find(node.uniqueName);
            if(index==scene.boneData.boneNameToIndex.end() ||
               (deforming&&offset==scene.boneData.boneOffsetMatrices.end())) {
                error="rig_pose_invalid_binding";
                return false;
            }
        }
        std::vector<PreviewJoint> joints;
        return sampleRigPose(model.nodeHierarchy,nullptr,0,joints,error);
    }
    error="unknown_character";
    return false;
}
bool enterPose(SceneData& scene,const std::string& character,std::string& error) {
 if(!canAuthorPose(scene,character,error))return false;
 auto view=scene.rigView;
 if(!view.pose.character.empty()&&view.pose.character!=character&&view.pose.active){
  view.character_poses[view.pose.character]=view.pose;
 }
 auto& state=view.pose;
 auto savedIt=view.character_poses.find(character);
 if(savedIt!=view.character_poses.end()){
  state=savedIt->second;
  state.active=true;
  state.character=character;
  state.invalidateEvaluation();
  ++state.serial;
  state.frame=scene.timeline.current_frame;
 }else{
  state=PoseAuthoringState{};
  state.active=true;
  state.invalidateEvaluation();
  ++state.serial;
  state.character=character;
  state.frame=scene.timeline.current_frame;
  state.controlHandle="target";
 }
 for(const auto& model:scene.importedModelContexts)if(model.importName==character)state.revision=model.rigRevision;
 if(!state.clips.count(character))for(const auto& clip:scene.animationDataList)if(clip&&clip->rigAuthoring&&clip->modelName==character){state.clips[character]=clip->name;break;}
 view.visible=true;
 if(view.character!=character)for(const auto& m:scene.importedModelContexts)if(m.importName==character){view.character=character;view.bone=m.nodeHierarchy.nodes.front().uniqueName;view.selected_bones={view.bone};view.selection_character=character;view.selection_anchor=view.bone;}
 scene.rigView=std::move(view);return true;
}
void leavePose(SceneData& scene) {
 auto& s=scene.rigView.pose;if(!s.character.empty())scene.rigView.pose_view_dirty.insert(s.character);s.active=false;++s.serial;s.locals.clear();s.preview.clear();s.limitHits.clear();s.hasPreview=false;
 s.ik.clear();s.previewIK.clear();
 s.control.clear();
}
void synchronizePoseFrame(SceneData& scene) {
 auto& s=scene.rigView.pose;if(s.frame!=scene.timeline.current_frame){s.locals.clear();s.preview.clear();s.previewIK.clear();for(auto i=s.ik.begin();i!=s.ik.end();)if(!i->second.contact)i=s.ik.erase(i);else ++i;s.limitHits.clear();s.hasPreview=false;s.frame=scene.timeline.current_frame;s.invalidateEvaluation();++s.serial;}
}
bool needsIKPlacementEvaluation(const SceneData& scene) {
 const auto& s=scene.rigView.pose;if(!s.active)return false;IKPoses effective;std::string controlError;if(!effectiveIKControls(scene,s.character,true,effective,controlError)||!hasEnabledIK(effective))return false;
 Matrix4x4 placement;std::string error;if(!rigScenePlacement(scene,s.character,placement,error))return false;
 if(!s.placementAcknowledged)return true;
 for(int r=0;r<4;++r)for(int c=0;c<4;++c)if(placement.m[r][c]!=s.evaluatedPlacement.m[r][c])return true;
 return false;
}
bool currentPoseHierarchy(const SceneData& scene,const std::string& character,RayTrophi::NodeHierarchy& output,std::string& error,bool preview,std::vector<std::string>* limitHits,bool evaluateIK) {
 const PoseAuthoringState* statePtr = &scene.rigView.pose;
 if (statePtr->character != character) {
  auto savedIt = scene.rigView.character_poses.find(character);
  if (savedIt != scene.rigView.character_poses.end()) {
   statePtr = &savedIt->second;
  }
 }
 const auto& state = *statePtr;
 if(!std::isfinite(state.fps)||state.fps<=0||scene.timeline.current_frame<0){error="invalid_preview_time";return false;}
 for(const auto& model:scene.importedModelContexts)if(model.importName==character) {
  const JointGlobals empty;const bool editing=state.active&&state.character==character&&state.frame==scene.timeline.current_frame;
  const auto& overrides=editing?(preview&&state.hasPreview?state.preview:state.locals):empty;
  RayTrophi::NodeHierarchy sampled;std::vector<std::string> hits;
  if(!poseHierarchy(model.nodeHierarchy,selectedClip(scene,character),double(scene.timeline.current_frame)/state.fps,overrides,sampled,error))return false;
  if(evaluateIK) {
   IKPoses controls;
   if (statePtr == &scene.rigView.pose) {
    if(!effectiveIKControls(scene,character,preview,controls,error))return false;
   } else if (editing) {
    controls = (preview && state.hasPreview && !state.previewIK.empty()) ? state.previewIK : state.ik;
   }
   if(hasEnabledIK(controls)){Matrix4x4 placement;if(!rigScenePlacement(scene,character,placement,error))return false;RayTrophi::NodeHierarchy solved;if(!solveIKPose(sampled,model.rigAnatomy.controls,controls,placement,solved,error))return false;sampled=std::move(solved);}
  }
  if(!constrainJointPose(model.nodeHierarchy,model.rigAnatomy.joints,sampled,output,hits,error))return false;
  if(limitHits)*limitHits=std::move(hits);return true;
 }error="unknown_character";return false;
}
bool applyAuthoringPose(SceneData& scene,SceneData::ImportedModelContext& model,std::vector<Matrix4x4>& skin,bool cpu,bool& changed,bool timelinePlaying) {
 auto& state=scene.rigView.pose;
 const bool activePrimary=state.active&&state.character==model.importName;
 auto savedIt=scene.rigView.character_poses.find(model.importName);
 const bool activeSaved=(savedIt!=scene.rigView.character_poses.end()&&savedIt->second.active);
 const bool active=activePrimary||activeSaved;
 if(!active && (isRestPoseView(scene,model.importName)||!selectedClip(scene,model.importName))){if(model.rigPoseSource=="authored_clip"||model.rigPoseSource=="pose")forgetDeferredCpuSkinning(scene,model.importName);return false;}
 RTPERF_FRAME_SCOPE("anim.authoring.pose");
 changed=false;synchronizePoseFrame(scene);RayTrophi::NodeHierarchy pose;std::string error;
 if(!currentPoseHierarchy(scene,model.importName,pose,error,true))return true;
 std::vector<PreviewJoint> joints;if(!sampleRigPose(pose,nullptr,0,joints,error))return true;
 if(skin.size()<scene.boneData.getBoneIndexCapacity())skin.resize(scene.boneData.getBoneIndexCapacity(),Matrix4x4::identity());
 auto inverse=model.globalInverseTransform;const auto found=scene.boneData.perModelInverses.find(model.importName);if(found!=scene.boneData.perModelInverses.end())inverse=found->second;
 JointGlobals globals;std::vector<std::pair<unsigned int,Matrix4x4>> matrices,previous;
 for(const auto& joint:joints) {
  globals[joint.name]=joint.world;
  const auto i=scene.boneData.boneNameToIndex.find(joint.name);const auto offset=scene.boneData.boneOffsetMatrices.find(joint.name);
  if(i==scene.boneData.boneNameToIndex.end()||offset==scene.boneData.boneOffsetMatrices.end())continue;
  const auto matrix=inverse*joint.world*offset->second;
  for(int r=0;r<4;++r)for(int c=0;c<4;++c)if(!std::isfinite(matrix.m[r][c]))return true;
  previous.emplace_back(i->second,skin[i->second]);matrices.emplace_back(i->second,matrix);
 }
 for(const auto& p:matrices)skin[p.first]=p.second;
 captureGlobals(scene,model.importName,globals,active?"pose":"authored_clip");
 // Fresh base pose -> exactly one secondary evaluation -> final palette/shape
 // weights -> CPU skin. Do not take the controller/ozz branch a second time.
 const auto* clip=selectedClip(scene,model.importName);
 const auto& clockState=state.character!=model.importName&&savedIt!=scene.rigView.character_poses.end()?savedIt->second:state;
 const double seconds=clip&&clip->ticksPerSecond>0?clip->duration/clip->ticksPerSecond:0.;
 const size_t index=static_cast<size_t>(&model-scene.importedModelContexts.data());
 {RTPERF_FRAME_SCOPE("anim.authoring.secondary");
 changed=PhysicalAnimation::applyAuthoringSecondary(scene,index,skin,clip?clip->name:std::string(),clockState.fps,seconds,timelinePlaying,active);}
 for(const auto& p:previous)for(int r=0;r<4;++r)for(int c=0;c<4;++c)changed=changed||skin[p.first].m[r][c]!=p.second.m[r][c];
 // The authored palette/secondary state ALWAYS evaluates. GPU playback can
 // consume exactly that palette and ShapeBase without materializing CPU P/N.
 // Pause, editing, CPU fallback and explicit selection/samples use real skinning.
 const bool canDefer=deferAuthoringCpuSkin(cpu,gpuAuthoringReady,timelinePlaying,active,scene.rigView.edit_mode);
 AuthoringCpuSkinStats stats;std::vector<std::shared_ptr<TriangleMesh>> pending;
 {RTPERF_FRAME_SCOPE("anim.authoring.cpu_skin");
 for(const auto& o:scene.world.objects){auto mesh=std::dynamic_pointer_cast<TriangleMesh>(o);if(!mesh||!mesh->hasSkinWeights()||!meshBelongsToRig(scene,model.importName,*mesh))continue;
  if(mesh->visible)++stats.visible;else ++stats.hidden;
  if(!mesh->visible||canDefer){pending.push_back(mesh);if(mesh->visible)++stats.deferred;continue;}
  forgetDeferredCpuMesh(*mesh);
  if(mesh->applySkinning(skin)){++stats.updated;changed=true;if(!cpu)g_cpu_bvh_stale=true;}
 }}
 publishDeferred(pending,skin);publishStats(model,stats);
 if(stats.deferred)g_cpu_bvh_stale=true;
 model.rigPoseViewCpuApplied=false;model.rigPoseViewCpuRestorePending=true;
 model.restPoseApplied=false; // A clipless character must re-enter rest after the pose ends.
 if(active){state.acknowledgeEvaluation(scene.timeline.current_frame);state.placementAcknowledged=rigScenePlacement(scene,model.importName,state.evaluatedPlacement,error);scene.rigView.pose_view_dirty.erase(model.importName);}
 return true;
}
}
