#pragma once
// Narrow on-demand CPU pose synchronization. No scene/mesh ABI changes.
#include <cstddef>
#include <string>
struct SceneData;
class TriangleMesh;
namespace RigAuthoring {
// Only the actual backend caller may authorize skipping authored CPU skinning.
class AuthoringGpuScope {
    bool previous;
public:
    explicit AuthoringGpuScope(bool ready);
    ~AuthoringGpuScope();
    AuthoringGpuScope(const AuthoringGpuScope&)=delete;
    AuthoringGpuScope& operator=(const AuthoringGpuScope&)=delete;
};
// Policy exposed to the standalone decision test; actual GPU scope is supplied by the caller.
constexpr bool deferAuthoringCpuSkin(bool cpu,bool gpuReady,bool playing,bool activePose,bool rigEdit){
    return !cpu&&gpuReady&&playing&&!activePose&&!rigEdit;
}
struct AuthoringCpuSkinStats { size_t visible=0,hidden=0,deferred=0,updated=0; };
AuthoringCpuSkinStats authoringCpuSkinStats(const SceneData&,const std::string& character);
// Demand exact current CPU P/N using the published palette, never a stale P.
bool refreshDeferredCpuMesh(TriangleMesh&);
bool refreshDeferredCpuSkinning(const SceneData&,bool visibleOnly=true);
// Discard snapshots on project replacement; never replay them into the new scene.
void clearProjectDeferredCpuSkinning();
bool forgetDeferredCpuMesh(const TriangleMesh&);
void forgetDeferredCpuSkinning(const SceneData&,const std::string& character);
}
