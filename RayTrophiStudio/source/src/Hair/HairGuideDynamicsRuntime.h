#pragma once
#include "HairGuideDynamicsMath.h"
#include "HorseNeckSupportRuntime.h"
#include "Hair/HairSystem.h"
#include "TriangleMesh.h"
#include "Transform.h"
#include <mutex>
#include <unordered_map>
#include <string>
#include <cstring>
namespace Hair::GuideDynamics {
struct Frame {double time=0;bool published=false,running=false;std::unordered_map<std::string,std::vector<Capsule>> body;std::unordered_map<std::string,float> horseScale;};
struct GroomState {
    FixedClock clock;Model simulation;std::vector<Vec3> lastGoals,lastNormals;std::vector<Capsule> lastCaps;
    NeckContact::State neck;
    uint64_t poseHash=0;double forceTime=0;bool poseReady=false;
};
struct System {Frame frame,rigidFrame;std::unordered_map<std::string,GroomState> grooms;};
inline std::recursive_mutex guard;
inline std::unordered_map<const HairSystem*,System> systems;
inline thread_local bool ticking=false;
inline thread_local double sampleTime=std::numeric_limits<double>::quiet_NaN();
struct TickScope{bool old=ticking;TickScope(){ticking=true;}~TickScope(){ticking=old;}};
inline float forceTime(float fallback){return std::isfinite(sampleTime)?float(sampleTime):fallback;}
inline void forget(const HairSystem& sys,const std::string& name){std::lock_guard lock(guard);if(auto it=systems.find(&sys);it!=systems.end())it->second.grooms.erase(name);}
inline void forget(const HairSystem& sys){std::lock_guard lock(guard);systems.erase(&sys);}
inline bool dynamic(const HairGroom& g){if(!g.params.useDynamics)return false;for(const auto& s:g.guides)if(dynamicGuide(true,s.baseLength))return true;return false;}
inline bool wake(const HairSystem& sys,const HairGroom& groom){std::lock_guard lock(guard);auto it=systems.find(&sys);if(it==systems.end()||!dynamic(groom))return false;const auto& f=groom.bound.hasSkinData()?it->second.frame:it->second.rigidFrame;if(!f.published)return false;auto st=it->second.grooms.find(groom.name);return st==it->second.grooms.end()||!st->second.clock.valid||std::abs(f.time-st->second.clock.last)>1e-9||f.running!=st->second.clock.running;}
// All matrix lanes, mesh transform and shape weights are relevant to exact roots.
inline bool poseChanged(const HairSystem& sys,const HairGroom& groom,const std::vector<Matrix4x4>& matrices,float fieldTime,bool fieldActive){
    uint64_t hash=1469598103934665603ull;auto add=[&](float v){uint32_t bits;std::memcpy(&bits,&v,4);hash=(hash^bits)*1099511628211ull;};
    for(const auto& m:matrices)for(int r=0;r<3;++r)for(int c=0;c<4;++c)add(m.m[r][c]);
    for(auto& w:groom.bound.meshes)if(auto mesh=w.lock();mesh&&mesh->geometry){if(mesh->transform)for(int r=0;r<3;++r)for(int c=0;c<4;++c)add(mesh->transform->getFinal().m[r][c]);for(const auto& sh:mesh->geometry->shapes)add(sh.weight);}
    if(fieldActive)add(fieldTime);
    std::lock_guard lock(guard);auto& st=systems[&sys].grooms[groom.name];const bool changed=!st.poseReady||hash!=st.poseHash;st.poseHash=hash;st.poseReady=true;return changed;
}
inline std::vector<Capsule> capsules(const Frame& f,const HairGroom& g){auto it=f.body.find(g.boundMeshName);return it==f.body.end()?std::vector<Capsule>{}:it->second;}
inline bool solve(HairSystem& sys,HairGroom& groom,const std::vector<Vec3>& styled,const std::vector<float>& lengths,const std::function<Vec3(const Vec3&,const Vec3&)>& force){
    if(!dynamic(groom))return false;
    std::lock_guard lock(guard);auto& system=systems[&sys];auto& st=system.grooms[groom.name];auto& sim=st.simulation;const auto& frame=groom.bound.hasSkinData()?system.frame:system.rigidFrame;
    const uint32_t count=uint32_t(groom.guides.size()),P=groom.params.pointsPerStrand;if(!count||P<2||styled.size()!=size_t(count)*P)return false;
    std::vector<uint8_t> active(count);std::vector<Vec3> roots(count),normals(count);
    for(uint32_t g=0;g<count;++g){const auto& strand=groom.guides[g];active[g]=dynamicGuide(true,strand.baseLength);roots[g]=styled[size_t(g)*P];normals[g]=strand.rootNormal;}
    const auto curCaps=capsules(frame,groom);
    const bool fresh=sim.count!=count||sim.points!=P||sim.active!=active||st.lastGoals.size()!=styled.size()||st.lastCaps.size()!=curCaps.size();
    if(fresh){sim.count=count;sim.points=P;sim.active=active;sim.p=sim.prev=styled;sim.goals=styled;sim.lengths=lengths;sim.normals=normals;sim.neighbors=neighborPairs(roots,active,std::clamp(groom.params.childRadius*2.f,.004f,.045f));st.lastGoals=styled;st.lastNormals=normals;st.lastCaps=curCaps;st.clock={};}
    bool rebase=false;std::vector<Tick> ticks;
    if(ticking&&frame.published)ticks=st.clock.sample(frame.time,frame.running,rebase);
    const auto horse=frame.horseScale.find(groom.boundMeshName);
    const bool contact=horse!=frame.horseScale.end()&&NeckContact::prepare(st.neck,groom,horse->second);
    const float margin=contact?.004f*horse->second*groom.initialMeshTransform.transform_vector(Vec3(1,0,0)).length():0;
    if(contact)NeckContact::capture(st.neck);
    auto constrainSkin=[&](const std::vector<NeckContact::Plane>& planes){
        for(auto gi:st.neck.active){size_t b=size_t(gi)*P;NeckContact::project(sim.p.data()+b,sim.prev.data()+b,st.neck.support.data()+b,P,margin,[&](unsigned i){return planes[i];});}
    };
    // UI restyle/paused seek carries the old offset into the new goal; it never
    // advances Verlet and never introduces velocity from a setting change.
    if(!ticking||rebase||!frame.published||!frame.running){for(size_t i=0;i<styled.size();++i){const auto d=styled[i]-st.lastGoals[i];sim.p[i]+=d;sim.prev[i]+=d;}}
    else for(const auto& tick:ticks){
        for(size_t i=0;i<styled.size();++i)sim.goals[i]=mix(st.lastGoals[i],styled[i],tick.alpha);
        for(uint32_t i=0;i<count;++i)sim.normals[i]=unit(mix(st.lastNormals[i],normals[i],tick.alpha),normals[i]);
        sim.lengths=lengths;std::vector<Capsule> stepCaps;stepCaps.reserve(curCaps.size());for(size_t i=0;i<curCaps.size();++i)stepCaps.push_back(interpolate(st.lastCaps[i],curCaps[i],tick.alpha));
        Params q;q.damping=std::clamp(groom.params.physicsDamping,0.f,1.f);q.restore=std::clamp(groom.params.physicsStiffness/std::max(groom.params.physicsMass,.05f),0.f,1.f);q.clear=std::max(.0005f,groom.params.rootRadius);sampleTime=tick.seconds;
        sim.simulate(q,stepCaps,[&](Vec3 p,Vec3 v){return (force&&groom.params.forceInfluence>0.f)?force(p,v)*(groom.params.forceInfluence*5.f):Vec3(0.f);});sampleTime=std::numeric_limits<double>::quiet_NaN();
        if(contact)constrainSkin(NeckContact::between(st.neck,tick.alpha));
    }
    if(contact&&(fresh||rebase)&&ticks.empty())constrainSkin(st.neck.now);
    // Render-time roots follow the exact current face even on a 120 Hz frame
    // with no fixed tick. The interpolation offset is presentation-only.
    for(uint32_t g=0;g<count;++g){auto& strand=groom.guides[g];size_t base=size_t(g)*P;strand.prevPositions.resize(P);const auto d=styled[base]-sim.p[base];for(uint32_t k=0;k<P;++k){size_t i=base+k;strand.points[k].position=(k==0||!active[g])?styled[i]:sim.p[i]+d*(1.f-float(k)/float(P-1));strand.prevPositions[k]=sim.prev[i];}}
    // Resolve actual neck skin after the existing dynamic constraints, before
    // HairSystem interpolates children. Roll/actor rotation is already present
    // in the posed normals. Never touch short coat, other species or the root.
    if(contact&&(ticks.empty()||ticks.back().alpha<.99999f)){
        auto support=[&](uint32_t i){return st.neck.now[i];};
        for(auto gi:st.neck.active){
            auto& strand=groom.guides[gi];const size_t b=size_t(gi)*P;
            // Present directly from the fixed solver state, which remains
            // independent of the render frequency on frames without a tick.
            std::vector<Vec3>& pp=strand.prevPositions;
            const auto delta=styled[b]-sim.p[b];
            for(unsigned k=0;k<P;++k){sim.goals[b+k]=k?sim.p[b+k]+delta*(1.f-float(k)/(P-1)):styled[b];pp[k]=sim.prev[b+k];}
            NeckContact::project(sim.goals.data()+b,pp.data(),st.neck.support.data()+b,P,margin,support);
            for(unsigned k=0;k<P;++k)strand.points[k].position=sim.goals[b+k];
        }
    }
    if(contact)st.neck.before.swap(st.neck.now);
    st.lastGoals=styled;st.lastNormals=normals;st.lastCaps=curCaps;return true;
}
}
