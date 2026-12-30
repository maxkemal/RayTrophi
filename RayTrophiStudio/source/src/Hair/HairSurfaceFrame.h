#pragma once
// Private CPU skin snapshot. Single flat skinned meshes use one posed vertex
// evaluation per frame and groom-specific persistent bind CDF / kd-tree.
// Unbound, legacy, multi-mesh and headless paths retain the original producer.
#include "HairChildSurface.h"
#include "Transform.h"
#include "PerfProfile.h"
#include "Core/RenderStateManager.h"
#include <memory>
namespace Hair::ChildSurface {
using Bytes=std::vector<unsigned char>;
inline void appendBytes(Bytes& out,const void* ptr,size_t n){
    const size_t at=out.size();out.resize(at+n);if(n)std::memcpy(out.data()+at,ptr,n);
}
template<class T> inline void appendKey(Bytes& out,const T& item){appendBytes(out,&item,sizeof(T));}
template<class T> inline void appendRange(Bytes& out,const T* ptr,size_t n){
    appendKey(out,n);if(ptr&&n)appendBytes(out,ptr,n*sizeof(T));
}
struct MeshFrame {
    std::weak_ptr<TriangleMesh> mesh;
    std::weak_ptr<DNA::GeometryDetail> geometry;
    uint64_t frame=0,sceneGeneration=0,epoch=0;
    Bytes pose,bind;
    std::vector<Vertex> vertices;
};
struct GroomFrame {
    uint64_t frame=0,meshEpoch=0;
    std::weak_ptr<DNA::GeometryDetail> geometry;
    Bytes bind,meshBind,pose;
    Surface surface;
};
struct FrameCache {
    std::unordered_map<const TriangleMesh*,MeshFrame> meshes;
    std::unordered_map<std::string,GroomFrame> grooms;
    Surface fallback;
};
// The global Renderer outlives this thread's thread_local objects: its
// ~HairSystem runs from atexit, after they are destroyed. Keep the map itself
// undestroyed (process lifetime) so forgetFrame stays valid there.
inline auto& frameCaches(){
    static thread_local auto* caches=new std::unordered_map<const HairSystem*,FrameCache>();
    return *caches;
}
inline thread_local uint64_t meshEpochCounter=0;
inline void forgetFrame(const HairSystem& sys){frameCaches().erase(&sys);}
inline void forgetFrame(const HairSystem& sys,const std::string& name){
    if(auto it=frameCaches().find(&sys);it!=frameCaches().end()){it->second.grooms.erase(name);it->second.meshes.clear();}
}
inline Bytes meshBindKey(const DNA::GeometryDetail& d) {
    Bytes k;const size_t n=d.get_vertex_count();
    appendRange(k,d.indices.data(),d.indices.size());
    appendRange(k,d.get_positions_orig(),d.get_positions_orig()?n:0);
    appendRange(k,d.get_uvs(),d.get_uvs()?n:0);
    appendRange(k,d.get_material_ids(),d.get_material_ids()?n:0);
    const auto* len=d.get_attribute_data<float>("fur_length");
    appendRange(k,len,len?n:0);
    return k;
}
inline Bytes groomBindKey(const HairGroom& g){
    Bytes k;appendKey(k,g.initialMeshTransform);appendKey(k,g.params.useMeshMap);appendKey(k,g.params.length);
    appendRange(k,g.bound.faceIndex.data(),g.bound.faceIndex.size());
    appendRange(k,g.bound.faceMesh.data(),g.bound.faceMesh.size());
    appendKey(k,g.guides.size());
    for(const auto& s:g.guides){appendKey(k,s.triangleIndex);appendKey(k,s.barycentricUV);appendKey(k,s.baseRootPos);appendKey(k,s.points.size());}
    return k;
}
inline Bytes poseKey(const DNA::GeometryDetail& d,const Matrix4x4& bind,const Matrix4x4& current,const std::vector<Matrix4x4>& palette){
    Bytes k;appendKey(k,bind);appendKey(k,current);appendRange(k,palette.data(),palette.size());
    for(const auto& s:d.shapes){appendKey(k,s.weight);appendKey(k,s.deltas.size());}
    return k;
}
inline const Surface& updateGroomFrame(GroomFrame& entry,const MeshFrame& m,const HairGroom& g,const std::shared_ptr<DNA::GeometryDetail>& geometry){
    const uint64_t frame=m.frame;
    const auto& d=*geometry;
    Bytes bind=groomBindKey(g);
    const bool sameBind=entry.geometry.lock()==geometry&&entry.bind==bind&&entry.meshBind==m.bind&&entry.surface.vertices.size()==m.vertices.size();
    if(sameBind&&entry.frame==frame&&entry.pose==m.pose&&entry.meshEpoch==m.epoch)return entry.surface;
    RTPERF_FRAME_SCOPE("hair.surface.groom_pose");
    auto& s=entry.surface;
    if(!sameBind){
        // Flat face metadata comes directly from the same SoA lanes as Triangle.
        RTPERF_FRAME_SCOPE("hair.surface.bind_build");
        s=Surface();s.slotFace.assign(g.bound.size(),none);s.allFaces.reserve(g.bound.size());
        const Vec2* uv=d.get_uvs();const uint16_t* mids=d.get_material_ids();
        for(size_t slot=0;slot<g.bound.size();++slot){
            if(slot>=g.bound.faceMesh.size()||g.bound.faceMesh[slot]!=0)continue;
            const size_t off=size_t(g.bound.faceIndex[slot])*3;if(off+2>=d.indices.size())continue;
            Face f{};f.slot=uint32_t(slot);
            bool valid=true;for(int i=0;i<3;++i){f.v[i]=d.indices[off+i];if(f.v[i]>=m.vertices.size()){valid=false;break;}f.uv[i]=uv?uv[f.v[i]]:Vec2{};}
            if(!valid)continue;
            f.material=mids?mids[f.v[0]]:0;
            s.slotFace[slot]=uint32_t(s.allFaces.size());s.allFaces.push_back(f);
        }
    }
    s.vertices=m.vertices;
    if(!g.params.useMeshMap)for(auto& v:s.vertices){v.len=-1;v.hasDir=v.hasColor=false;v.dir=Vec3{};v.color=Vec3{};}
    if(!sameBind){s.buildSampling(g);entry.bind=std::move(bind);entry.meshBind=m.bind;entry.geometry=geometry;}
    entry.frame=frame;entry.pose=m.pose;entry.meshEpoch=m.epoch;return s;
}
// The mesh cache is frame-local: in-place morph/delta, skin-weight and attribute
// edits between frames are naturally observed even where no revision exists.
// Explicit hair edits/rebind/scene clear invalidate it within a frame too.
inline const Surface& frameSurface(const HairSystem& sys,const HairGroom& g,const std::vector<Matrix4x4>* palette){
    auto& cache=frameCaches()[&sys];
    const auto frame=sys.dynamicsFrame();
    auto mesh=g.bound.meshes.size()==1?g.bound.meshes[0].lock():nullptr;
    if(!frame||!palette||palette->empty()||!mesh||!mesh->geometry||!g.bound.legacy.empty()||!g.bound.hasSkinData()||!mesh->geometry->get_positions_orig()||
       mesh->geometry->get_positions_orig_count()<mesh->geometry->get_vertex_count()||
       mesh->geometry->get_vertex_count()>262144||g.bound.size()>524288||
       (!cache.grooms.count(g.name)&&cache.grooms.size()>=16)){
        RTPERF_FRAME_SCOPE("hair.surface.uncached");cache.fallback=Surface(g,palette);return cache.fallback;
    }
    auto& m=cache.meshes[mesh.get()];
    auto& d=*mesh->geometry;
    const auto current=mesh->transform?mesh->transform->getFinal():Matrix4x4::identity();
    Bytes pose=poseKey(d,g.initialMeshTransform,current,*palette);
    // A second groom can share the same actual posed surface (the map channels
    // are evaluated once then masked for non-map grooms).
    const uint64_t sceneGeneration=Core::RenderStateManager::instance().geometryGeneration();
    const bool meshFresh=m.frame==frame&&m.sceneGeneration==sceneGeneration&&m.mesh.lock()==mesh&&m.geometry.lock()==mesh->geometry&&m.pose==pose&&!g.isDirty;
    if(!meshFresh){
        RTPERF_FRAME_SCOPE("hair.surface.mesh_pose");
        m.frame=frame;m.sceneGeneration=sceneGeneration;m.epoch=++meshEpochCounter;m.mesh=mesh;m.geometry=mesh->geometry;m.pose=pose;
        m.bind=meshBindKey(d);
        m.vertices=meshVertices(*mesh,g.initialMeshTransform,Matrix4x4::identity(),current,palette,true);
    }
    return updateGroomFrame(cache.grooms[g.name],m,g,mesh->geometry);
}
}
