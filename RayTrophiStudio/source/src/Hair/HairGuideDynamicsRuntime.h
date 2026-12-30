#pragma once
#include "HairGuideDynamicsMath.h"
#include "PerfProfile.h"
#include "HorseNeckSupportRuntime.h"
#include "HairRasterPoseHandoff.h"
#include "HairGpuPhysicsDevice.h"
#include "Hair/HairSystem.h"
#include "TriangleMesh.h"
#include "Transform.h"
#include <mutex>
#include <unordered_map>
#include <string>
#include <cstring>
namespace Hair::GuideDynamics {
struct Frame {double time=0;bool published=false,running=false;std::unordered_map<std::string,std::vector<Capsule>> body;std::unordered_map<std::string,float> horseScale;};
struct NativeForce {
    const void* object=nullptr;
    Vec3 (*evaluate)(const void*,float,const Vec3&,const Vec3&)=nullptr;
    float time=0;
    explicit operator bool()const{return object&&evaluate;}
    Vec3 operator()(Vec3 p,Vec3 v,float t)const{return object&&evaluate?evaluate(object,t,p,v):Vec3(0.f);}
};
inline thread_local NativeForce currentForce;
struct ForceScope{NativeForce previous=currentForce;explicit ForceScope(NativeForce f){currentForce=f;}~ForceScope(){currentForce=previous;}};
struct GroomState {
    FixedClock clock;Model simulation;
    std::vector<Vec3> lastGoals,lastNormals,styled,roots,normals;
    std::vector<float> lengths;std::vector<uint8_t> nextActive;
    std::vector<Capsule> lastCaps,stepCaps;
    NeckContact::State neck;
    uint64_t poseHash=0;bool poseReady=false,suspended=false;
    std::shared_ptr<GpuPhysics::State> gpu;size_t gpuIndex=0;HairGroom* gpuGroom=nullptr;
};
struct Job {
    GroomState* st=nullptr;HairGroom* groom=nullptr;
    const std::vector<Capsule>* caps=nullptr;
    NativeForce force;
    FixedClock::Ticks ticks{};bool contact=false;float margin=0;
    const std::vector<NeckContact::Plane>* planes=nullptr;
    float tickSeconds=0;bool gpuAllowed=false;
};
struct System {Frame frame,rigidFrame;std::unordered_map<std::string,GroomState> grooms;std::vector<Job> jobs;std::vector<Task> tasks;};
inline std::recursive_mutex guard;
inline std::unordered_map<const HairSystem*,System> systems;
inline thread_local bool ticking=false;
inline thread_local System* activeBatch=nullptr;
struct TickScope{bool old=ticking;TickScope(){ticking=true;}~TickScope(){ticking=old;}};
inline void forget(const HairSystem& sys,const std::string& name){std::lock_guard lock(guard);if(auto it=systems.find(&sys);it!=systems.end())it->second.grooms.erase(name);}
inline void forget(const HairSystem& sys){std::lock_guard lock(guard);systems.erase(&sys);}
inline bool dynamic(const HairGroom& g){if(!g.params.useDynamics)return false;for(const auto& s:g.guides)if(dynamicGuide(true,s.baseLength))return true;return false;}
inline void suspend(const HairSystem& sys,const HairGroom& g){
    std::lock_guard lock(guard);auto si=systems.find(&sys);if(si==systems.end())return;
    if(auto it=si->second.grooms.find(g.name);it!=si->second.grooms.end()){
        auto& st=it->second;st.suspended=true;st.clock.valid=false;st.poseReady=false;
    }
}
inline bool wake(const HairSystem& sys,const HairGroom& groom){if(!groom.isVisible)return false;std::lock_guard lock(guard);auto it=systems.find(&sys);if(it==systems.end()||!dynamic(groom))return false;const auto& f=groom.bound.hasSkinData()?it->second.frame:it->second.rigidFrame;if(!f.published)return false;auto st=it->second.grooms.find(groom.name);return st==it->second.grooms.end()||st->second.suspended||!st->second.clock.valid||std::abs(f.time-st->second.clock.last)>1e-9||f.running!=st->second.clock.running;}
// All matrix lanes, mesh transform and shape weights are relevant to exact roots.
inline bool poseChanged(const HairSystem& sys,const HairGroom& groom,const std::vector<Matrix4x4>& matrices,float fieldTime,bool fieldActive){
    uint64_t hash=1469598103934665603ull;auto add=[&](float v){uint32_t bits;std::memcpy(&bits,&v,4);hash=(hash^bits)*1099511628211ull;};
    for(const auto& m:matrices)for(int r=0;r<3;++r)for(int c=0;c<4;++c)add(m.m[r][c]);
    for(auto& w:groom.bound.meshes)if(auto mesh=w.lock();mesh&&mesh->geometry){if(mesh->transform)for(int r=0;r<3;++r)for(int c=0;c<4;++c)add(mesh->transform->getFinal().m[r][c]);for(const auto& sh:mesh->geometry->shapes)add(sh.weight);}
    if(fieldActive)add(fieldTime);
    std::lock_guard lock(guard);auto& st=systems[&sys].grooms[groom.name];const bool changed=!st.poseReady||hash!=st.poseHash;st.poseHash=hash;st.poseReady=true;return changed;
}
inline const std::vector<Capsule>& capsules(const Frame& f,const HairGroom& g){
    const auto it=f.body.find(g.boundMeshName);
    static const std::vector<Capsule> empty;
    return it==f.body.end()?empty:it->second;
}
inline GroomState& scratch(const HairSystem& sys,const HairGroom& g){
    std::lock_guard lock(guard);auto& st=systems[&sys].grooms[g.name];
    const size_t n=g.guides.size()*g.params.pointsPerStrand;
    st.styled.resize(n);st.lengths.resize(n);return st;
}
inline void constrain(Job& job,const std::vector<NeckContact::Plane>& planes){
    auto& st=*job.st;auto& sim=st.simulation;const auto P=sim.points;
    #pragma omp parallel for schedule(static) if(st.neck.active.size()>=256)
    for(int j=0;j<int(st.neck.active.size());++j){const size_t b=size_t(st.neck.active[j])*P;NeckContact::project(sim.p.data()+b,sim.prev.data()+b,st.neck.support.data()+b,P,job.margin,[&](unsigned i){return planes[i];});}
}
inline bool prepare(Job& job,System& system,HairGroom& groom,GroomState& st){
    if(!groom.isVisible){st.suspended=true;st.poseReady=false;st.clock.valid=false;return false;}
    auto& sim=st.simulation;const auto& frame=groom.bound.hasSkinData()?system.frame:system.rigidFrame;
    const uint32_t count=uint32_t(groom.guides.size()),P=groom.params.pointsPerStrand;
    auto& styled=st.styled;auto& lengths=st.lengths;if(!count||P<2||styled.size()!=size_t(count)*P)return false;
    auto& active=st.nextActive;auto& roots=st.roots;auto& normals=st.normals;
    active.resize(count);roots.resize(count);normals.resize(count);
    for(uint32_t g=0;g<count;++g){const auto& strand=groom.guides[g];active[g]=dynamicGuide(true,strand.baseLength);roots[g]=styled[size_t(g)*P];normals[g]=strand.rootNormal;}
    const auto& caps=capsules(frame,groom);
    const bool fresh=sim.count!=count||sim.points!=P||sim.active!=active||st.lastGoals.size()!=styled.size()||st.lastCaps.size()!=caps.size();
    if(fresh){st.gpu.reset();st.gpuGroom=nullptr;sim.count=count;sim.points=P;sim.active=active;sim.p=sim.prev=styled;sim.goals=styled;sim.lengths=lengths;sim.normals=normals;sim.neighbors=neighborPairs(roots,active,std::clamp(groom.params.childRadius*2.f,.004f,.045f));st.lastGoals=styled;st.lastNormals=normals;st.lastCaps=caps;st.clock={};}
    const bool resumed=st.suspended;if(resumed){
        st.suspended=false;sim.p=sim.prev=sim.goals=styled;st.lastGoals=styled;st.lastNormals=normals;st.lastCaps=caps;st.clock={};
    }
    bool rebase=false;FixedClock::Ticks ticks;
    if(ticking&&frame.published)ticks=st.clock.sample(frame.time,frame.running,rebase);
    const auto horse=frame.horseScale.find(groom.boundMeshName);
    bool contact=horse!=frame.horseScale.end()&&NeckContact::prepare(st.neck,groom,horse->second);
    const float margin=contact?.004f*horse->second*groom.initialMeshTransform.transform_vector(Vec3(1,0,0)).length():0;
    if(contact)NeckContact::capture(st.neck);
    job={&st,&groom,&caps,currentForce,ticks,contact,margin};
    // Retain authored offset on normal pause/seek/brush edit, not on reveal.
    if(!ticking||rebase||!frame.published||!frame.running){for(size_t i=0;i<styled.size();++i){const auto d=styled[i]-st.lastGoals[i];sim.p[i]+=d;sim.prev[i]+=d;}job.ticks.n=0;}
    if(contact&&(fresh||rebase||resumed)&&job.ticks.empty())constrain(job,st.neck.now);
    return true;
}
inline void tickTask(Job& j,size_t k,Task& task){
    auto& st=*j.st;auto& sim=st.simulation;auto& groom=*j.groom;const auto tick=j.ticks.data[k];
    const float a=tick.alpha;
    for(size_t i=0;i<st.styled.size();++i)sim.goals[i]=mix(st.lastGoals[i],st.styled[i],a);
    for(size_t i=0;i<st.normals.size();++i)sim.normals[i]=unit(mix(st.lastNormals[i],st.normals[i],a),st.normals[i]);
    sim.lengths=st.lengths;st.stepCaps.resize(j.caps->size());
    for(size_t i=0;i<st.stepCaps.size();++i)st.stepCaps[i]=interpolate(st.lastCaps[i],(*j.caps)[i],a);
    Params q;q.damping=std::clamp(groom.params.physicsDamping,0.f,1.f);q.restore=std::clamp(groom.params.physicsStiffness/std::max(groom.params.physicsMass,.05f),0.f,1.f);q.clear=std::max(.0005f,groom.params.rootRadius);
    j.tickSeconds=float(tick.seconds);
    task={&sim,&st.stepCaps,q,{}};
    if(j.force&&groom.params.forceInfluence>0.f)task.force={&j,[](const void* ptr,Vec3 p,Vec3 v){const auto& j=*static_cast<const Job*>(ptr);return j.force(p,v,j.tickSeconds)*(j.groom->params.forceInfluence*5.f);}};
    if(j.contact){
        j.planes=&NeckContact::between(st.neck,a);
        task.postContext=&j;task.post=[](const void* ptr,unsigned gi){
            const auto& j=*static_cast<const Job*>(ptr);auto& st=*j.st;auto& sim=st.simulation;
            const size_t b=size_t(gi)*sim.points;
            NeckContact::project(sim.p.data()+b,sim.prev.data()+b,st.neck.support.data()+b,sim.points,j.margin,[&](unsigned i){return (*j.planes)[i];});
        };
    }
}
inline void present(Job& j){
    auto& st=*j.st;auto& groom=*j.groom;auto& sim=st.simulation;
    const unsigned P=sim.points;const auto& styled=st.styled;
    for(unsigned g=0;g<sim.count;++g){auto& strand=groom.guides[g];size_t base=size_t(g)*P;strand.prevPositions.resize(P);const auto d=styled[base]-sim.p[base];for(unsigned k=0;k<P;++k){size_t i=base+k;strand.points[k].position=(k==0||!sim.active[g])?styled[i]:sim.p[i]+d*(1.f-float(k)/float(P-1));strand.prevPositions[k]=sim.prev[i];}}
    if(j.contact&&(j.ticks.empty()||j.ticks.back().alpha<.99999f)){
        auto support=[&](uint32_t i){return st.neck.now[i];};
        for(auto gi:st.neck.active){
            auto& strand=groom.guides[gi];const size_t b=size_t(gi)*P;
            auto& pp=strand.prevPositions;const auto delta=styled[b]-sim.p[b];
            for(unsigned k=0;k<P;++k){sim.goals[b+k]=k?sim.p[b+k]+delta*(1.f-float(k)/(P-1)):styled[b];pp[k]=sim.prev[b+k];}
            NeckContact::project(sim.goals.data()+b,pp.data(),st.neck.support.data()+b,P,j.margin,support);
            for(unsigned k=0;k<P;++k)strand.points[k].position=sim.goals[b+k];
        }
    }
    if(j.contact)st.neck.before.swap(st.neck.now);
    st.lastGoals=styled;st.lastNormals=st.normals;st.lastCaps=*j.caps;
}
#include "HairGpuPhysicsBridge.inl"
inline void runJobs(Job* jobs,size_t n,std::vector<Task>& tasks){
    if(n&&gpuRun(jobs,n,tasks))return;
    for(size_t j=0;j<n;++j)materialize(*jobs[j].st,*jobs[j].groom);
    tasks.resize(n);
    for(size_t k=0;k<30;++k){
        bool any=false;for(size_t j=0;j<n;++j)any|=k<jobs[j].ticks.size();if(!any)break;
        RTPERF_FRAME_SCOPE("sim.hair.fixed_step"); // wall time of one 60Hz crossing across all visible groups
        unsigned count=0;for(size_t j=0;j<n;++j)if(k<jobs[j].ticks.size())tickTask(jobs[j],k,tasks[count++]);
        Model::simulateBatch(tasks.data(),count);
    }
    for(size_t j=0;j<n;++j)present(jobs[j]);
}
struct BatchScope {
    std::unique_lock<std::recursive_mutex> lock{guard};
    System& s;System* previous=activeBatch;
    explicit BatchScope(const HairSystem& sys):s(systems[&sys]){activeBatch=&s;s.jobs.clear();}
    ~BatchScope(){activeBatch=previous;s.jobs.clear();}
    void flush(){runJobs(s.jobs.data(),s.jobs.size(),s.tasks);}
};
// Returns true only when the caller must defer child refresh until the batch
// ends. Immediate UI operations use the same solver without advancing time.
inline bool submit(HairSystem& sys,HairGroom& g,GroomState& st){
    std::lock_guard lock(guard);auto& system=systems[&sys];Job j;
    if(st.gpu){const auto& f=g.bound.hasSkinData()?system.frame:system.rigidFrame;const auto* hf=RasterPoseHandoff::active;
        if(!hf||!hf->physicsDevice||!(hf->goals||hf->rt)||!f.running||!st.clock.valid||!st.clock.running||f.time<st.clock.last-1e-6||f.time-st.clock.last>.5||!sys.proceduralChildren()||g.isDirty||st.simulation.count!=g.guides.size()||st.simulation.points!=g.params.pointsPerStrand||st.suspended)materialize(st,g);}
    if(!prepare(j,system,g,st))return false;j.gpuAllowed=sys.proceduralChildren();
    if(activeBatch==&system){system.jobs.push_back(j);return true;}
    runJobs(&j,1,system.tasks);return false;
}
} // namespace Hair::GuideDynamics
