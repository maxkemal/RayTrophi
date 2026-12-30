#pragma once
// Private CPU skin snapshot: one actual mesh pose, shared read-only views,
// one bind version per static mesh/groom. No per-frame serialized bindKey.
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
template<class T> inline void appendKey(Bytes& out,const T& v){appendBytes(out,&v,sizeof(T));}
template<class T> inline void appendRange(Bytes& out,const T* ptr,size_t n){appendKey(out,n);if(ptr&&n)appendBytes(out,ptr,n*sizeof(T));}
struct BuildKey {
    Bytes bytes;
    void raw(const void* ptr,size_t n){appendBytes(bytes,ptr,n);}
    template<class T> void item(const T& v){raw(&v,sizeof(T));}
    template<class T> void range(const T* ptr,size_t n){item(n);if(ptr&&n)raw(ptr,n*sizeof(T));}
};
struct CompareKey {
    const Bytes& old;size_t at=0;bool equal=true;
    void raw(const void* ptr,size_t n){if(!equal)return;if(n>old.size()-at||(n&&std::memcmp(old.data()+at,ptr,n))){equal=false;return;}at+=n;}
    template<class T> void item(const T& v){raw(&v,sizeof(T));}
    template<class T> void range(const T* ptr,size_t n){item(n);if(ptr&&n)raw(ptr,n*sizeof(T));}
    bool same()const{return equal&&at==old.size();}
};
template<class Key> inline void visitMeshBind(Key& k,const DNA::GeometryDetail& d){
    const size_t n=d.get_vertex_count();k.range(d.indices.data(),d.indices.size());
    const auto* rest=d.get_positions_orig();const auto* uv=d.get_uvs();const auto* material=d.get_material_ids();
    k.range(rest,rest?n:0);k.range(uv,uv?n:0);k.range(material,material?n:0);
    const auto* len=d.get_attribute_data<float>("fur_length");const auto* color=d.get_attribute_data<Vec3>("coat_color");
    k.range(len,len?n:0);k.range(color,color?n:0); // color is also static GPU data
}
template<class Key> inline void visitGroomBind(Key& k,const HairGroom& g){
    k.item(g.initialMeshTransform);k.item(g.params.useMeshMap);k.item(g.params.length);
    k.range(g.bound.faceIndex.data(),g.bound.faceIndex.size());k.range(g.bound.faceMesh.data(),g.bound.faceMesh.size());
    k.item(g.guides.size());
    for(const auto& s:g.guides){if constexpr(std::is_same_v<Key,CompareKey>)if(!k.equal)break;
        k.item(s.triangleIndex);k.item(s.barycentricUV);k.item(s.baseRootPos);k.item(s.points.size());}
}
inline Bytes poseKey(const DNA::GeometryDetail& d,const Matrix4x4& bind,const Matrix4x4& current,const std::vector<Matrix4x4>& palette){
    Bytes k;appendKey(k,bind);appendKey(k,current);appendRange(k,palette.data(),palette.size());
    for(const auto& s:d.shapes){appendKey(k,s.weight);appendKey(k,s.deltas.size());}return k;
}
// Built-in anatomy skins are transient derivatives of an authoritative
// immutable asset. Authoring may replace them, explicitly mark generation, or
// notify a groom edit. Generic/imported meshes continue exact raw comparison.
struct MeshStamp {
    const void *indices=nullptr,*rest=nullptr,*uv=nullptr,*material=nullptr,*length=nullptr,*color=nullptr;
    size_t vertexCount=0,indexCount=0;
    bool operator==(const MeshStamp&)const=default;
};
inline MeshStamp stampMesh(const DNA::GeometryDetail& d){return {d.indices.data(),d.get_positions_orig(),d.get_uvs(),d.get_material_ids(),
    d.get_attribute_data<float>("fur_length"),d.get_attribute_data<Vec3>("coat_color"),d.get_vertex_count(),d.indices.size()};}
struct GroomStamp {
    const void *faceMesh=nullptr,*faceIndex=nullptr,*guides=nullptr;
    size_t faceMeshCount=0,faceIndexCount=0,guideCount=0;
    uint32_t points=0;
    float length=0;
    bool map=false;
    bool operator==(const GroomStamp&)const=default;
};
inline GroomStamp stampGroom(const HairGroom& g){return {g.bound.faceMesh.data(),g.bound.faceIndex.data(),g.guides.data(),
    g.bound.faceMesh.size(),g.bound.faceIndex.size(),g.guides.size(),g.params.pointsPerStrand,g.params.length,g.params.useMeshMap};}
struct MeshFrame {
    std::weak_ptr<TriangleMesh> mesh;std::weak_ptr<DNA::GeometryDetail> geometry;
    uint64_t frame=0,sceneGeneration=0,epoch=0,bindVersion=0;
    Bytes pose,bind;
    MeshStamp stamp;Matrix4x4 bindXf;
    bool authoritative=false,inspectBind=true;
    std::shared_ptr<const std::vector<Vertex>> mapped,unmapped;
    std::shared_ptr<const std::vector<float>> staticVertices;
    const std::shared_ptr<const std::vector<Vertex>>& view(bool useMap){
        if(useMap)return mapped;
        if(!unmapped){
            auto v=std::make_shared<std::vector<Vertex>>(*mapped);
            #pragma omp parallel for schedule(static) if(v->size()>=8192)
            for(int i=0;i<int(v->size());++i){auto& p=(*v)[i];p.len=-1;p.hasDir=p.hasColor=false;p.dir=Vec3{};p.color=Vec3{};}
            unmapped=std::move(v);
        }
        return unmapped;
    }
};
struct GroomFrame {
    uint64_t frame=0,meshEpoch=0,meshBindVersion=0;
    std::weak_ptr<DNA::GeometryDetail> geometry;
    Bytes bind;Surface surface;GroomStamp stamp;bool inspectBind=true;
};
struct FrameCache {
    std::unordered_map<const TriangleMesh*,MeshFrame> meshes;
    std::unordered_map<std::string,GroomFrame> grooms;
    Surface fallback;
};
// Keep map alive through global Renderer atexit (DEVIR shutdown trap).
inline auto& frameCaches(){static thread_local auto* caches=new std::unordered_map<const HairSystem*,FrameCache>();return *caches;}
inline thread_local uint64_t meshEpochCounter=0;
inline void forgetFrame(const HairSystem& sys){frameCaches().erase(&sys);}
inline void forgetFrame(const HairSystem& sys,const std::string& name){
    if(auto it=frameCaches().find(&sys);it!=frameCaches().end()){it->second.grooms.erase(name);
        // A groom edit may also edit a mesh paint map. Invalidate pose while
        // preserving its exact static snapshot for comparison on next use.
        for(auto& [k,m]:it->second.meshes){m.frame=0;m.inspectBind=true;}}
}
inline void notifyFrameGroomEdit(const HairSystem& sys,const std::string& name){
    if(auto it=frameCaches().find(&sys);it!=frameCaches().end()){
        if(auto g=it->second.grooms.find(name);g!=it->second.grooms.end())g->second.inspectBind=true;
        for(auto& [mesh,m]:it->second.meshes)m.inspectBind=true;
    }
}
inline const Surface& updateGroomFrame(GroomFrame& entry,MeshFrame& m,const HairGroom& g,const std::shared_ptr<DNA::GeometryDetail>& geometry){
    const uint64_t frame=m.frame;const auto& d=*geometry;const auto stamp=stampGroom(g);
    const bool compatible=entry.geometry.lock()==geometry&&entry.meshBindVersion==m.bindVersion;
    bool sameBind=compatible;
    if(!m.authoritative||entry.inspectBind||g.isDirty||entry.stamp!=stamp||!compatible){
        RTPERF_FRAME_SCOPE("hair.surface.groom_bind_validate");
        CompareKey cmp{entry.bind};visitGroomBind(cmp,g);sameBind=compatible&&cmp.same();
    }
    entry.inspectBind=false;entry.stamp=stamp;
    if(sameBind&&entry.frame==frame&&entry.meshEpoch==m.epoch)return entry.surface;
    RTPERF_FRAME_SCOPE("hair.surface.groom_pose");
    auto& s=entry.surface;
    if(!sameBind){
        RTPERF_FRAME_SCOPE("hair.surface.bind_build");
        s=Surface();s.slotFace.assign(g.bound.size(),none);s.allFaces.reserve(g.bound.size());
        const Vec2* uv=d.get_uvs();const uint16_t* mids=d.get_material_ids();
        for(size_t slot=0;slot<g.bound.size();++slot){
            if(slot>=g.bound.faceMesh.size()||g.bound.faceMesh[slot]!=0)continue;
            const size_t off=size_t(g.bound.faceIndex[slot])*3;if(off+2>=d.indices.size())continue;
            Face f{};f.slot=uint32_t(slot);
            bool valid=true;for(int i=0;i<3;++i){f.v[i]=d.indices[off+i];if(f.v[i]>=m.mapped->size()){valid=false;break;}f.uv[i]=uv?uv[f.v[i]]:Vec2{};}
            if(!valid)continue;f.material=mids?mids[f.v[0]]:0;
            s.slotFace[slot]=uint32_t(s.allFaces.size());s.allFaces.push_back(f);
        }
    }
    s.vertices.share(m.view(g.params.useMeshMap));
    if(!sameBind){
        s.buildSampling(g);s.rasterFaceNodes=s.staticFaceNodeLanes();s.rasterBindVersion=nextRasterVersion();
        BuildKey build;visitGroomBind(build,g);entry.bind=std::move(build.bytes);
        entry.meshBindVersion=m.bindVersion;entry.geometry=geometry;
    }
    s.rasterUseMap=g.params.useMeshMap;s.rasterPoseVertices=m.mapped;
    s.rasterStaticVertices=m.staticVertices;s.rasterMeshVersion=m.bindVersion;
    entry.frame=frame;entry.meshEpoch=m.epoch;return s;
}
inline const Surface& frameSurface(const HairSystem& sys,const HairGroom& g,const std::vector<Matrix4x4>* palette){
    auto& cache=frameCaches()[&sys];const auto frame=sys.dynamicsFrame();
    auto mesh=g.bound.meshes.size()==1?g.bound.meshes[0].lock():nullptr;
    if(!frame||!palette||palette->empty()||!mesh||!mesh->geometry||!g.bound.legacy.empty()||!g.bound.hasSkinData()||!mesh->geometry->get_positions_orig()||
       mesh->geometry->get_positions_orig_count()<mesh->geometry->get_vertex_count()||
       mesh->geometry->get_vertex_count()>262144||g.bound.size()>524288||(!cache.grooms.count(g.name)&&cache.grooms.size()>=16)){
        RTPERF_FRAME_SCOPE("hair.surface.uncached");cache.fallback=Surface(g,palette);return cache.fallback;
    }
    auto& m=cache.meshes[mesh.get()];auto& d=*mesh->geometry;
    const auto current=mesh->transform?mesh->transform->getFinal():Matrix4x4::identity();
    Bytes pose=poseKey(d,g.initialMeshTransform,current,*palette);
    const uint64_t sceneGeneration=Core::RenderStateManager::instance().geometryGeneration();
    const bool compatible=m.mesh.lock()==mesh&&m.geometry.lock()==mesh->geometry;
    // Actual derived role metadata, not a user-controlled name alone.
    const bool authoritative=mesh->transient&&mesh->nodeName.ends_with("__Anatomy_skin")&&
        std::any_of(d.shapes.begin(),d.shapes.end(),[](const auto& shape){return shape.kind=="cinematic_anatomy_runtime"&&shape.name.starts_with("__anat_effort_");});
    const bool fresh=m.frame==frame&&m.sceneGeneration==sceneGeneration&&compatible&&m.pose==pose&&!m.inspectBind&&!g.isDirty;
    if(!fresh){
        RTPERF_FRAME_SCOPE("hair.surface.mesh_pose");
        const auto stamp=stampMesh(d);
        bool same=compatible&&m.bindVersion!=0;
        if(!authoritative||!m.authoritative||m.inspectBind||g.isDirty||m.sceneGeneration!=sceneGeneration||m.stamp!=stamp||
           std::memcmp(&m.bindXf,&g.initialMeshTransform,sizeof(Matrix4x4))||!same){
            RTPERF_FRAME_SCOPE("hair.surface.mesh_bind_validate");
            CompareKey cmp{m.bind};visitMeshBind(cmp,d);cmp.item(g.initialMeshTransform);
            same=compatible&&cmp.same();
        }
        m.frame=frame;m.sceneGeneration=sceneGeneration;m.epoch=++meshEpochCounter;
        m.mesh=mesh;m.geometry=mesh->geometry;m.pose=std::move(pose);
        m.authoritative=authoritative;m.inspectBind=false;m.stamp=stamp;m.bindXf=g.initialMeshTransform;
        m.mapped=std::make_shared<std::vector<Vertex>>(meshVertices(*mesh,g.initialMeshTransform,Matrix4x4::identity(),current,palette,true));
        m.unmapped.reset();
        if(!same||!m.bindVersion){
            BuildKey key;visitMeshBind(key,d);key.item(g.initialMeshTransform);m.bind=std::move(key.bytes);
            m.bindVersion=nextRasterVersion();m.staticVertices=staticVertexLanes(*m.mapped);
        }
    }
    return updateGroomFrame(cache.grooms[g.name],m,g,mesh->geometry);
}
} // namespace Hair::ChildSurface
