#pragma once
// GPU-2 goal data and the CPU cache handoff for *static* canonical coat.
// Dynamic history is deliberately excluded until native physics passes.
// Explicit CPU consumers materialize only a deferred static groom, never GPU readback.
#include "HairChildSurface.h"
#include "HairGuideFramePolar.h"
#include "HairRasterPoseHandoff.h"
#include "PerfProfile.h"
#include <mutex>
#include <unordered_map>
namespace Hair::GpuGuideGoal {
inline bool simpleStatic(const HairGroom& g){
    const auto& p=g.params;
    return !p.useDynamics&&p.forceInfluence==0.f&&p.waveAmplitude==0.f&&p.curlRadius==0.f&&p.frizz==0.f&&p.roughness==0.f&&p.gravity==0.f
        &&p.pointsPerStrand>=2&&p.pointsPerStrand<=16&&g.bound.meshes.size()==1&&g.bound.legacy.empty()
        &&std::isfinite(p.rootRadius)&&std::isfinite(p.tipRadius);
}
inline void append(std::vector<float>& out,const std::array<uint32_t,3>& vi,float u,float v,
                   const Vec3* rawP,const Vec3* rawN,const Matrix4x4& bind,const Matrix4x4& bindNormal,
                   Vec3 root,const std::vector<Vec3>& rest,float rootRadius,float tipRadius){
    using ChildSurface::unit;using ChildSurface::tangent;
    const float w=1.f-u-v;
    const Vec3 n=unit(rawN[0]*w+rawN[1]*u+rawN[2]*v,Vec3(0,1,0));
    const Vec3 rawT=tangent(rawP[1]-rawP[0],n);
    const Vec3 N=unit(bindNormal.transform_vector(n),Vec3(0,1,0));
    Vec3 T=tangent(bind.transform_vector(rawT),N);
    const Vec3 B=Vec3::cross(N,T).normalize();T=Vec3::cross(B,N).normalize();
    const Vec3 a=bind.transform_vector(rawP[1]-rawP[0]),b=bind.transform_vector(rawP[2]-rawP[0]);
    const auto lane=[&](float x,float y,float z,float w){out.insert(out.end(),{x,y,z,w});};
    const auto v4=[&](Vec3 x,float w){lane(x.x,x.y,x.z,w);};
    // All vertex indices are *numeric* exact floats, not bitcasts (GPU-1 fix).
    lane(float(vi[0]),float(vi[1]),float(vi[2]),u);v4(T,v);v4(B,0);v4(N,0);
    lane(Vec3::dot(a,T),Vec3::dot(a,B),Vec3::dot(b,T),Vec3::dot(b,B));
    for(uint32_t k=0;k<rest.size();++k){float t=float(k)/float(rest.size()-1);
        v4(rest[k]-root,rootRadius*(1.f-t)+tipRadius*t);}
}
inline std::shared_ptr<const std::vector<float>> build(const HairGroom& g,const DNA::GeometryDetail& d,const ChildSurface::Surface& s){
    if(!simpleStatic(g)||g.guides.empty()||d.get_vertex_count()>=16777216u)return {};
    const auto* p=d.get_positions_orig();const auto* n=d.get_normals_orig();
    if(!p||!n||d.get_positions_orig_count()<d.get_vertex_count()||d.get_core_attribute_count(DNA::Attr::N_orig)<d.get_vertex_count())return {};
    const unsigned P=g.params.pointsPerStrand;auto data=std::make_shared<std::vector<float>>();data->reserve(g.guides.size()*(5+P)*4);
    const auto bn=g.initialMeshTransform.inverse().transpose();
    for(const auto& guide:g.guides){
        const auto* f=s.boundFace(guide.triangleIndex);
        if(!f||guide.restGroomedPositions.size()!=P||guide.points.size()!=P||!(guide.baseLength>0.f&&guide.baseLength<=.025f))return {};
        Vec3 pp[3],nn[3];for(unsigned i=0;i<3;++i){if(f->v[i]>=d.get_vertex_count())return {};pp[i]=p[f->v[i]];nn[i]=n[f->v[i]];}
        append(*data,f->v,guide.barycentricUV.u,guide.barycentricUV.v,pp,nn,g.initialMeshTransform,bn,guide.baseRootPos,guide.restGroomedPositions,g.params.rootRadius,g.params.tipRadius);
    }
    return data;
}
struct Deferred {std::vector<Matrix4x4> palette;};
using State=std::unordered_map<std::string,Deferred>;
inline auto& states(){static auto* p=new std::unordered_map<const HairSystem*,State>;return *p;}
inline auto& mutex(){static auto* p=new std::recursive_mutex;return *p;}
inline thread_local bool forcing=false;
struct ForceScope {bool old=forcing;ForceScope(){forcing=true;}~ForceScope(){forcing=old;}};
inline bool ordered(){auto* f=RasterPoseHandoff::active;return f&&f->goals&&!forcing;}
inline bool has(const HairSystem& s,const std::string& n){std::lock_guard l(mutex());auto it=states().find(&s);return it!=states().end()&&it->second.count(n);}
inline bool any(const HairSystem& s){std::lock_guard l(mutex());auto it=states().find(&s);return it!=states().end()&&!it->second.empty();}
inline void mark(const HairSystem& s,const std::string& n,const std::vector<Matrix4x4>& p){std::lock_guard l(mutex());states()[&s][n].palette=p;}
inline bool consume(const HairSystem& s,const std::string& n){std::lock_guard l(mutex());auto it=states().find(&s);return it!=states().end()&&it->second.erase(n)>0;}
inline void forget(const HairSystem& s){std::lock_guard l(mutex());states().erase(&s);}
inline void sync(HairSystem& s,const std::string& n){
    std::vector<Matrix4x4> p;
    {std::lock_guard l(mutex());auto it=states().find(&s);if(it==states().end())return;auto j=it->second.find(n);if(j==it->second.end())return;p=j->second.palette;}
    RTPERF_FRAME_SCOPE("sim.hair.gpu_goal_materialize");ForceScope force;s.updateSkinnedGroom(n,p);consume(s,n);
}
inline void syncAll(HairSystem& s){
    std::vector<std::string> names;{std::lock_guard l(mutex());auto it=states().find(&s);if(it==states().end())return;for(const auto& [n,d]:it->second)names.push_back(n);}
    for(const auto& n:names)sync(s,n);
}
}
