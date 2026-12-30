#pragma once
// Private CPU skin snapshot: one actual mesh pose, shared read-only views,
// one bind version per static mesh/groom. No per-frame serialized bindKey.
#include "HairChildSurface.h"
#include "HairRasterPoseHandoff.h"
#include "HairGpuGuideGoal.h"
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
    const auto* dir=d.get_attribute_data<Vec3>("fur_dir");k.range(dir,dir?n:0);
}
// Gather eligibility must be invalidated with authoritative topology/skin
// edits even when rest/UV bytes happen to be unchanged.
template<class Key> inline void visitGatherWeights(Key& k,const DNA::GeometryDetail& d){
    k.item(d.skin_weights.size());
    for(const auto& row:d.skin_weights){if constexpr(std::is_same_v<Key,CompareKey>)if(!k.equal)break;
        k.item(row.size());for(const auto& w:row){k.item(w.first);k.item(w.second);}}
}
template<class Key> inline void visitGroomBind(Key& k,const HairGroom& g){
    k.item(g.initialMeshTransform);k.item(g.params.useMeshMap);k.item(g.params.length);
    const bool goal=GpuGuideGoal::simpleStatic(g);k.item(goal);
    if(goal){k.item(g.params.rootRadius);k.item(g.params.tipRadius);k.item(g.params.pointsPerStrand);}
    k.range(g.bound.faceIndex.data(),g.bound.faceIndex.size());k.range(g.bound.faceMesh.data(),g.bound.faceMesh.size());
    k.item(g.guides.size());
    for(const auto& s:g.guides){if constexpr(std::is_same_v<Key,CompareKey>)if(!k.equal)break;
        k.item(s.triangleIndex);k.item(s.barycentricUV);k.item(s.baseRootPos);k.item(s.points.size());
        if(goal){k.item(s.baseLength);k.range(s.restGroomedPositions.data(),s.restGroomedPositions.size());}}
}
inline Bytes poseKey(const DNA::GeometryDetail& d,const Matrix4x4& bind,const Matrix4x4& current,const std::vector<Matrix4x4>& palette){
    Bytes k;appendKey(k,bind);appendKey(k,current);appendRange(k,palette.data(),palette.size());
    for(const auto& s:d.shapes){appendKey(k,s.weight);appendKey(k,s.deltas.size());}return k;
}
// Built-in anatomy skins are transient derivatives of an authoritative
// immutable asset. Authoring may replace them, explicitly mark generation, or
// notify a groom edit. Generic/imported meshes continue exact raw comparison.
struct MeshStamp {
    const void *indices=nullptr,*rest=nullptr,*uv=nullptr,*material=nullptr,*length=nullptr,*color=nullptr,*dir=nullptr,*weights=nullptr;
    size_t vertexCount=0,indexCount=0;
    bool operator==(const MeshStamp&)const=default;
};
inline MeshStamp stampMesh(const DNA::GeometryDetail& d){return {d.indices.data(),d.get_positions_orig(),d.get_uvs(),d.get_material_ids(),
    d.get_attribute_data<float>("fur_length"),d.get_attribute_data<Vec3>("coat_color"),d.get_attribute_data<Vec3>("fur_dir"),d.skin_weights.data(),d.get_vertex_count(),d.indices.size()};}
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
    uint64_t gatherMapVersion=0,gatherScratchVersion=0;
    std::shared_ptr<const std::vector<float>> gatherMap,gatherScratch;
    Matrix4x4 currentXf;
    bool sparse=false;
    float neckScale=-1.f;
    std::vector<uint32_t> neckRegion;
    SkinTupleCache tuples;ShapeDemandRows shapeRows;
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
inline void forgetFrame(const HairSystem& sys){frameCaches().erase(&sys);GpuGuideGoal::forget(sys);}
inline void forgetFrame(const HairSystem& sys,const std::string& name){
    GpuGuideGoal::consume(sys,name);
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
inline bool canDeferGoal(const HairSystem& sys,const HairGroom& g){
    if(!sys.proceduralChildren()||std::getenv("RAYTROPHI_HAIR_GOAL_VERIFY")||!GpuGuideGoal::ordered()||g.isDirty||!GpuGuideGoal::simpleStatic(g))return false;
    const auto identity=Matrix4x4::identity();if(std::memcmp(&g.transform,&identity,sizeof(identity)))return false;
    const auto mesh=g.bound.meshes[0].lock();if(!mesh||!mesh->geometry)return false;
    auto c=frameCaches().find(&sys);if(c==frameCaches().end())return false;
    auto m=c->second.meshes.find(mesh.get());auto e=c->second.grooms.find(g.name);
    if(m==c->second.meshes.end()||e==c->second.grooms.end())return false;
    const auto& s=m->second;const auto& b=e->second;
    return s.authoritative&&s.gatherMap&&s.sceneGeneration==Core::RenderStateManager::instance().geometryGeneration()&&
        s.geometry.lock()==mesh->geometry&&!s.inspectBind&&!b.inspectBind&&b.geometry.lock()==mesh->geometry&&b.meshBindVersion==s.bindVersion&&
        b.stamp==stampGroom(g)&&b.surface.rasterGoalRecords;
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
        if(m.authoritative&&m.gatherMap){s.rasterGoalRecords=GpuGuideGoal::build(g,d,s);if(s.rasterGoalRecords)s.rasterGoalVersion=nextRasterVersion();}
        BuildKey build;visitGroomBind(build,g);entry.bind=std::move(build.bytes);
        entry.meshBindVersion=m.bindVersion;entry.geometry=geometry;
    }
    s.rasterUseMap=g.params.useMeshMap;s.rasterPoseVertices=m.mapped;
    s.rasterStaticVertices=m.staticVertices;s.rasterMeshVersion=m.bindVersion;
    s.rasterGeometry=geometry.get();s.rasterGatherMap=m.gatherMap;s.rasterGatherScratch=m.gatherScratch;
    s.rasterGatherMapVersion=m.gatherMapVersion;s.rasterGatherScratchVersion=m.gatherScratchVersion;s.rasterCurrentXf=m.currentXf;
    entry.frame=frame;entry.meshEpoch=m.epoch;return s;
}
// Only Guide/Raster requests inside the explicitly ordered GPU playback
// handoff may read a sparse posed CPU surface. Full is the default for all
// CPU child generation, RT publication, edit and public paths.
enum class SurfaceNeed {Full,Guide,Raster};
inline bool collectGuideDemand(const HairSystem& sys,const HairGroom& g,const TriangleMesh& mesh,MeshFrame& m,
                               float horseScale,const std::vector<uint32_t>* priorContacts,std::vector<uint32_t>& selected,bool neckBindingCold){
    const auto& d=*mesh.geometry;const size_t count=d.get_vertex_count();
    std::vector<uint8_t> seen(count,0);auto add=[&](uint32_t v){if(v<count&&!seen[v]){seen[v]=1;selected.push_back(v);}};
    for(const auto& name:sys.getGroomNames()){
        const auto* h=sys.getGroom(name);if(!h||!h->isVisible||h->bound.meshes.size()!=1||h->bound.meshes[0].lock().get()!=&mesh)continue;
        if(h->boundMeshName!=g.boundMeshName||std::memcmp(&h->initialMeshTransform,&g.initialMeshTransform,sizeof(Matrix4x4)))return false;
        if(canDeferGoal(sys,*h))continue;
        for(const auto& s:h->guides){size_t slot=s.triangleIndex;
            if(slot>=h->bound.faceIndex.size()||slot>=h->bound.faceMesh.size()||h->bound.faceMesh[slot]!=0)continue;
            size_t off=size_t(h->bound.faceIndex[slot])*3;if(off+2>=d.indices.size())continue;
            for(int c=0;c<3;++c)add(d.indices[off+c]);}
    }
    if(horseScale>0&&neckBindingCold){
        // Exact candidate region in HorseNeckSupportRuntime::prepare; cached
        // support from previous scale also included, even across a seek.
        if(m.neckScale!=horseScale){
            m.neckRegion.clear();const auto inv=g.initialMeshTransform.inverse();const auto* rest=d.get_positions_orig();
            for(uint32_t i=0;i<count;++i){Vec3 r=inv.transform_point(g.initialMeshTransform.transform_point(rest[i]))/horseScale;
                if(std::abs(r.x)<.40f&&r.y>.96f&&r.z>.08f&&r.z<1.38f)m.neckRegion.push_back(i);}
            m.neckScale=horseScale;
        }
        for(auto i:m.neckRegion)add(i);
    }
    if(priorContacts)for(auto i:*priorContacts)add(i);
    return true;
}
inline const Surface& frameSurface(const HairSystem& sys,const HairGroom& g,const std::vector<Matrix4x4>* palette,
                                   SurfaceNeed need=SurfaceNeed::Full,float horseScale=0.f,const std::vector<uint32_t>* priorContacts=nullptr,bool neckBindingCold=true){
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
            CompareKey cmp{m.bind};visitMeshBind(cmp,d);if(authoritative)visitGatherWeights(cmp,d);cmp.item(g.initialMeshTransform);
            same=compatible&&cmp.same();
        }
        if(!compatible||m.inspectBind||m.sceneGeneration!=sceneGeneration||g.isDirty)m.shapeRows={};
        m.frame=frame;m.sceneGeneration=sceneGeneration;m.epoch=++meshEpochCounter;
        m.mesh=mesh;m.geometry=mesh->geometry;m.pose=std::move(pose);
        m.authoritative=authoritative;m.inspectBind=false;m.stamp=stamp;m.bindXf=g.initialMeshTransform;m.currentXf=current;
        const auto* handoff=RasterPoseHandoff::active;
        std::vector<uint32_t> demanded;
        const bool sparse=need==SurfaceNeed::Guide&&handoff&&handoff->deferring&&same&&authoritative&&m.gatherMap&&m.mapped&&
            collectGuideDemand(sys,g,*mesh,m,horseScale,priorContacts,demanded,neckBindingCold);
        const bool gpuOnly=need==SurfaceNeed::Raster&&same&&authoritative&&m.gatherMap&&m.mapped&&RasterPoseHandoff::find(&d)&&GpuGuideGoal::ordered();
        if(gpuOnly){RTPERF_FRAME_SCOPE("hair.surface.mesh_pose_gpu_only");}
        else if(sparse){
            RTPERF_FRAME_SCOPE("hair.surface.mesh_pose_demand");
            const bool haveTuples=m.tuples.vertex.size()==d.get_vertex_count();
            if(haveTuples){RTPERF_FRAME_SCOPE("hair.surface.mesh_pose_tuples");m.tuples.prepare(d.skin_weights,palette,demanded);}
            if(!m.shapeRows.matches(d))m.shapeRows.build(d);
            m.mapped=std::make_shared<std::vector<Vertex>>(meshVertices(d,g.initialMeshTransform,Matrix4x4::identity(),current,palette,true,&demanded,m.mapped.get(),haveTuples?&m.tuples:nullptr,&m.shapeRows));
        }else m.mapped=std::make_shared<std::vector<Vertex>>(meshVertices(*mesh,g.initialMeshTransform,Matrix4x4::identity(),current,palette,true));
        m.sparse=sparse||gpuOnly;m.unmapped.reset();
        if(!same||!m.bindVersion){
            BuildKey key;visitMeshBind(key,d);if(authoritative)visitGatherWeights(key,d);key.item(g.initialMeshTransform);m.bind=std::move(key.bytes);
            m.bindVersion=nextRasterVersion();m.staticVertices=staticVertexLanes(*m.mapped);
            m.gatherMap.reset();m.gatherScratch.reset();m.neckScale=-1.f;m.neckRegion.clear();m.tuples={};
            // Canonical derived indexed skin only. Exact first-corner map; the
            // raster skinning path keeps de-indexed corners in source-index order.
            const size_t n=d.get_vertex_count();bool ok=authoritative&&d.skin_weights.size()==n;
            if(ok)for(const auto& ws:d.skin_weights){float sum=0.f;if(ws.size()>4){ok=false;break;}
                for(auto [i,w]:ws){if(w==0.f)continue;if(i<0||size_t(i)>=palette->size()||!(w>0.f)||!std::isfinite(w)){ok=false;break;}sum+=w;}
                if(!ok||(sum!=0.f&&std::abs(sum-1.f)>2e-6f)){ok=false;break;}}
            if(ok){
                const auto map=buildRasterGatherMap(n,d.indices,d.get_attribute_data<Vec3>("fur_dir"));
                if(map){
                    m.gatherMap=map;m.gatherScratch=std::make_shared<std::vector<float>>(n*12,0.f);
                    m.gatherMapVersion=nextRasterVersion();m.gatherScratchVersion=nextRasterVersion();m.tuples.build(d.skin_weights);}
            }
        }
    }
    // A CPU consumer, a missed GPU skin submission, or an optional gather
    // failure must promote to the exact full surface before it reads children.
    if(m.sparse&&(need==SurfaceNeed::Full||(need==SurfaceNeed::Raster&&!RasterPoseHandoff::find(&d)))){
        RTPERF_FRAME_SCOPE("hair.surface.mesh_pose_promote");
        m.mapped=std::make_shared<std::vector<Vertex>>(meshVertices(*mesh,g.initialMeshTransform,Matrix4x4::identity(),current,palette,true));
        m.sparse=false;m.unmapped.reset();m.epoch=++meshEpochCounter;
    }
    return updateGroomFrame(cache.grooms[g.name],m,g,mesh->geometry);
}
} // namespace Hair::ChildSurface
