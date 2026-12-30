#pragma once
// Fixed-tick guide physics. No render thread, scene or GPU dependency; same
// routines are used by the runtime and the standalone deterministic test.
#include "Vec3.h"
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <bit>
#include <limits>
namespace Hair::GuideDynamics {
inline constexpr double step=1./60.;
inline constexpr float shortLength=.025f; // actual strand length; no coat simulation
inline bool dynamicGuide(bool enabled,float length){return enabled&&std::isfinite(length)&&length>shortLength;}
inline Vec3 mix(const Vec3& a,const Vec3& b,float u){return a+(b-a)*u;}
inline Vec3 unit(const Vec3& v,const Vec3& fallback){const float q=v.length_squared();return q>1e-14f?v/std::sqrt(q):fallback;}
struct Capsule {Vec3 a,b;float radius=0;};
inline Capsule interpolate(const Capsule& a,const Capsule& b,float t){return {mix(a.a,b.a,t),mix(a.b,b.b,t),a.radius+(b.radius-a.radius)*t};}
struct Tick {float alpha;double seconds;};
struct FixedClock {
    double last=0;int64_t tick=0;bool valid=false,running=false;
    // Absolute simulation time, not call count. Every 60 Hz crossing occurs once.
    // Rewind/seek and pause move only the time anchor; no integration/velocity impulse.
    struct Ticks {std::array<Tick,30> data{};size_t n=0;
        const Tick* begin()const{return data.data();}const Tick* end()const{return data.data()+n;}
        size_t size()const{return n;}bool empty()const{return n==0;}const Tick& back()const{return data[n-1];}
        void push_back(Tick t){data[n++]=t;}
    };
    Ticks sample(double time,bool play,bool& rebase){
        rebase=false;Ticks out;if(!std::isfinite(time)||std::abs(time)>1e8)return out;
        const int64_t target=static_cast<int64_t>(std::floor((time+1e-6)/step));
        if(!valid||time<last-1e-6||time-last>.5||(!play&&std::abs(time-last)>1e-6)||(play&&!running)){
            valid=true;last=time;tick=target;running=play;rebase=true;return out;
        }
        if(!play){running=false;return out;}if(time<=last+1e-9)return out;
        for(int64_t k=tick+1;k<=target&&out.size()<30;++k){const double t=k*step;out.push_back({float(std::clamp((t-last)/(time-last),0.,1.)),t});}
        last=time;tick=target;running=true;return out;
    }
};
inline float axisParam(Vec3 p,Vec3 a,Vec3 b){const auto d=b-a;const float q=d.length_squared();return q>1e-14f?std::clamp((p-a).dot(d)/q,0.f,1.f):0.f;}
inline float distance(Vec3 p,const Capsule& c){return (p-mix(c.a,c.b,axisParam(p,c.a,c.b))).length();}
inline Vec3 normal(Vec3 diff,const Capsule& c,Vec3 fallback){const Vec3 dir=unit(c.b-c.a,Vec3(0,1,0)),perp=fallback-dir*fallback.dot(dir);return unit(diff,unit(perp,unit(Vec3::cross(dir,Vec3(0,0,1)),Vec3(1,0,0))));}
inline void friction(Vec3& prev,Vec3 p,Vec3 n,float drag){Vec3 v=p-prev;float vn=v.dot(n);v=(v-n*vn)*(1.f-drag)+n*std::max(vn,0.f);prev=p-v;}
inline bool overlapBox(Vec3 a,Vec3 b,const Capsule& c,float r){
    return !(std::max(a.x,b.x)<std::min(c.a.x,c.b.x)-r||std::min(a.x,b.x)>std::max(c.a.x,c.b.x)+r||
             std::max(a.y,b.y)<std::min(c.a.y,c.b.y)-r||std::min(a.y,b.y)>std::max(c.a.y,c.b.y)+r||
             std::max(a.z,b.z)<std::min(c.a.z,c.b.z)-r||std::min(a.z,b.z)>std::max(c.a.z,c.b.z)+r);
}
inline bool projectPointCore(Vec3& p,Vec3& prev,const Capsule& c,float clear,Vec3 fallback,float drag){
    const Vec3 q=mix(c.a,c.b,axisParam(p,c.a,c.b));const Vec3 d=p-q;const float radius=c.radius+clear;if(d.length_squared()>radius*radius*1.000002f)return false;const float dist=d.length();if(dist>=radius)return false;
    const auto n=normal(d,c,fallback);const Vec3 delta=n*(radius-dist);p+=delta;prev+=delta;friction(prev,p,n,drag);return true;
}
inline bool projectPoint(Vec3& p,Vec3& prev,const Capsule& c,float clear,Vec3 fallback,float drag){
    return overlapBox(p,p,c,c.radius+clear)&&projectPointCore(p,prev,c,clear,fallback,drag);
}
struct Closest {float s,t;Vec3 delta;};
inline Closest segmentClosest(Vec3 a,Vec3 b,Vec3 c,Vec3 d){
    const Vec3 u=b-a,v=d-c,w=a-c;const float A=u.dot(u),B=u.dot(v),C=v.dot(v),D=u.dot(w),E=v.dot(w),den=A*C-B*B;
    float s=den>1e-14f?std::clamp((B*E-C*D)/den,0.f,1.f):0.f,t=C>1e-14f?std::clamp((B*s+E)/C,0.f,1.f):0.f;
    if(A>1e-14f)s=std::clamp((B*t-D)/A,0.f,1.f);if(C>1e-14f)t=std::clamp((B*s+E)/C,0.f,1.f);
    return {s,t,mix(a,b,s)-mix(c,d,t)};
}
inline bool projectEdgeCore(Vec3& a,Vec3& b,Vec3& pa,Vec3& pb,const Capsule& c,float clear,Vec3 fallback,bool fixedA,float drag){
    // Root stays exactly on the skin. Allow its unavoidable proxy overlap,
    // but sample the rest of the first segment, not only guide control points.
    const float start=fixedA?.30f:0.f;auto q=segmentClosest(mix(a,b,start),b,c.a,c.b);q.s=start+(1.f-start)*q.s;
    const float radius=c.radius+clear;if(q.delta.length_squared()>radius*radius*1.000002f)return false;const float dist=q.delta.length();if(dist>=radius)return false;
    const auto n=normal(q.delta,c,fallback);const float wa=fixedA?0.f:1.f-q.s,wb=q.s,den=wa*wa+wb*wb;if(den<1e-8f)return false;
    const auto d=n*((radius-dist)/den);if(!fixedA){const auto e=d*wa;a+=e;pa+=e;friction(pa,a,n,drag);}const auto e=d*wb;b+=e;pb+=e;friction(pb,b,n,drag);return true;
}
inline bool projectEdge(Vec3& a,Vec3& b,Vec3& pa,Vec3& pb,const Capsule& c,float clear,Vec3 fallback,bool fixedA,float drag){
    return overlapBox(a,b,c,c.radius+clear)&&projectEdgeCore(a,b,pa,pb,c,clear,fallback,fixedA,drag);
}
struct Pair {uint32_t a,b;float spacing;};
inline void repulse(Vec3& a,Vec3& b,float spacing,Vec3 fallback){const auto d=b-a;if(d.length_squared()>spacing*spacing*1.000002f)return;const float dist=d.length();if(dist>=spacing)return;const auto n=unit(d,fallback);const auto shift=n*((spacing-dist)*.5f);a-=shift;b+=shift;}
// Bounded nearest root-neighbor graph: four closest within radius, stable tie
// by guide index and unique unordered pairs. Built once, not strand/strand collisions.
inline std::vector<Pair> neighborPairs(const std::vector<Vec3>& roots,const std::vector<uint8_t>& active,float radius){
    std::vector<Pair> pairs;const float limit=radius*radius;if(radius<=0)return pairs;
    // Only long guide roots, typically <=1000 for mane/tail; cap inspected
    // candidates through a deterministic sorted-X window, no full hair pairs.
    std::vector<uint32_t> order;for(uint32_t i=0;i<roots.size();++i)if(active[i])order.push_back(i);
    std::sort(order.begin(),order.end(),[&](auto a,auto b){return roots[a].x!=roots[b].x?roots[a].x<roots[b].x:a<b;});
    for(auto a:order){std::array<std::pair<float,uint32_t>,4> nearest;for(auto& q:nearest)q={limit,std::numeric_limits<uint32_t>::max()};
        auto it=std::lower_bound(order.begin(),order.end(),roots[a].x-radius,[&](auto j,float x){return roots[j].x<x;});
        for(;it!=order.end()&&roots[*it].x<=roots[a].x+radius;++it){auto b=*it;if(a==b)continue;float d=(roots[a]-roots[b]).length_squared();std::pair<float,uint32_t> q={d,b};if(q<nearest.back()&&d<limit){nearest.back()=q;std::sort(nearest.begin(),nearest.end());}}
        for(const auto& [d,b]:nearest)if(b!=std::numeric_limits<uint32_t>::max())pairs.push_back({std::min(a,b),std::max(a,b),std::clamp(std::sqrt(d)*.7f,.001f,radius*.5f)});
    }
    std::sort(pairs.begin(),pairs.end(),[](const Pair& a,const Pair& b){return a.a!=b.a?a.a<b.a:a.b<b.b;});pairs.erase(std::unique(pairs.begin(),pairs.end(),[](const Pair& a,const Pair& b){return a.a==b.a&&a.b==b.b;}),pairs.end());return pairs;
}
struct Params {float damping=.95f,restore=.1f,clear=.001f,friction=.30f;};
// Boxes are built from the same min/max and radius expression as the old
// per-point tests. No capsule is dropped for a particular control unless
// BOTH control endpoints are inside the cached guide box, and the capsule box
// is disjoint. A correction escaping the padded guide box refreshes the mask
// before the next capsule, in the original index order. >64 capsules use the
// ordinary loop (rare non-horse rigs). No temporary allocation per guide.
struct Box {
    float x0,y0,z0,x1,y1,z1;
    explicit Box(Vec3 p):x0(p.x),y0(p.y),z0(p.z),x1(p.x),y1(p.y),z1(p.z){}
    void add(Vec3 p){x0=std::min(x0,p.x);y0=std::min(y0,p.y);z0=std::min(z0,p.z);x1=std::max(x1,p.x);y1=std::max(y1,p.y);z1=std::max(z1,p.z);}
    void grow(float e){x0-=e;y0-=e;z0-=e;x1+=e;y1+=e;z1+=e;}
    bool contains(Vec3 p)const{return p.x>=x0&&p.y>=y0&&p.z>=z0&&p.x<=x1&&p.y<=y1&&p.z<=z1;}
    bool overlaps(const Box& b)const{return !(x1<b.x0||x0>b.x1||y1<b.y0||y0>b.y1||z1<b.z0||z0>b.z1);}
    bool overlaps(Vec3 a,Vec3 b)const{return !(std::max(a.x,b.x)<x0||std::min(a.x,b.x)>x1||std::max(a.y,b.y)<y0||std::min(a.y,b.y)>y1||std::max(a.z,b.z)<z0||std::min(a.z,b.z)>z1);}
};
struct Force {
    const void* context=nullptr;
    Vec3 (*sample)(const void*,Vec3,Vec3)=nullptr;
    explicit operator bool()const{return sample!=nullptr;}
    Vec3 operator()(Vec3 p,Vec3 v)const{return sample(context,p,v);}
};
struct Model;
struct Task {Model* m=nullptr;const std::vector<Capsule>* caps=nullptr;Params q{};Force force{};uint32_t guideStart=0,laneStart=0;const void* postContext=nullptr;void (*post)(const void*,unsigned)=nullptr;};
struct Model {
    uint32_t count=0,points=0;std::vector<Vec3> p,prev,goals,normals;std::vector<float> lengths;std::vector<uint8_t> active;std::vector<Pair> neighbors;
    struct GuideBroad {Box bounds{Vec3(0)};uint64_t mask=0;bool valid=false;};
    std::vector<Box> capBoxes;std::vector<GuideBroad> broad;std::vector<Vec3> neighborLane;
    size_t size()const{return size_t(count)*points;}
    void prepare(const std::vector<Capsule>& caps,float clear){
        capBoxes.resize(caps.size(),Box(Vec3(0)));broad.resize(count);neighborLane.resize(size());
        for(size_t i=0;i<caps.size();++i){auto& c=caps[i];Box b(c.a);b.add(c.b);b.grow(c.radius+clear);capBoxes[i]=b;}
    }
    void integrate(unsigned g,const Params& q,Force force){
        const float h=float(step);size_t base=size_t(g)*points;broad[g].valid=false;p[base]=prev[base]=goals[base];
        for(unsigned k=1;k<points;++k){size_t i=base+k;if(!active[g]){p[i]=prev[i]=goals[i];continue;}
            const Vec3 old=p[i],vel=(p[i]-prev[i])*q.damping,acc=force?force(old,(old-prev[i])/h):Vec3(0.f);
            p[i]=old+vel+acc*(h*h);p[i]+=(goals[i]-p[i])*q.restore;prev[i]=old;}
    }
    void repulseLane(unsigned k){
        // PGS ordering per control is unchanged. Move a lane to contiguous
        // scratch so threads don't fight over adjacent Vec3s in every pair.
        auto* lane=neighborLane.data()+size_t(k)*count;
        for(unsigned g=0;g<count;++g)lane[g]=p[size_t(g)*points+k];
        for(const auto& pair:neighbors){
            const float minSpace=pair.spacing*std::min(1.f,float(k)*.5f);
            repulse(lane[pair.a],lane[pair.b],minSpace,Vec3(1,0,0));}
        for(unsigned g=0;g<count;++g)p[size_t(g)*points+k]=lane[g];
    }
    void lengthsPass(unsigned g){
        size_t base=size_t(g)*points;
        for(unsigned k=1;k<points;++k){size_t i=base+k;const Vec3 d=p[i]-p[i-1];const float l=d.length(),target=lengths[i];
            if(l>1e-7f){Vec3 correction=d*((l-target)/l);if(k==1)p[i]-=correction;else{p[i]-=correction*.5f;p[i-1]+=correction*.5f;}}
            else p[i]=p[i-1]+normals[g]*target;}
    }
    void collision(unsigned g,const Params& q,const std::vector<Capsule>& caps,bool final){
        if(!active[g])return;size_t base=size_t(g)*points;
        if(!final)lengthsPass(g);
        const auto n=normals[g];
        if(caps.empty()){
            if(!final)for(unsigned k=1;k<points;++k){size_t i=base+k;const float dist=(p[i]-p[base]).dot(n);
                if(dist<.002f){const auto corr=n*(.002f-dist);p[i]+=corr;prev[i]+=corr;friction(prev[i],p[i],n,q.friction);}}
            return;
        }
        auto guideBox=[&](){Box b(p[base]);for(unsigned k=1;k<points;++k)b.add(p[base+k]);return b;};
        auto& saved=broad[g];auto& bounds=saved.bounds;auto& mask=saved.mask;
        auto rebuild=[&](Box b){bounds=b;bounds.grow(.018f);mask=0;for(unsigned c=0;c<caps.size()&&c<64;++c)if(bounds.overlaps(capBoxes[c]))mask|=uint64_t(1)<<c;saved.valid=true;};
        const Box current=guideBox();
        if(!saved.valid||!bounds.contains(Vec3(current.x0,current.y0,current.z0))||!bounds.contains(Vec3(current.x1,current.y1,current.z1)))rebuild(current);
        for(unsigned k=1;k<points;++k){
            size_t i=base+k;
            auto apply=[&](unsigned c){
                const auto& cap=caps[c];const auto& box=capBoxes[c];bool changed=false;
                auto point=[&](){if(box.overlaps(p[i],p[i]))changed=projectPointCore(p[i],prev[i],cap,q.clear,n,q.friction)||changed;};
                auto edge=[&](){if(box.overlaps(p[i-1],p[i]))changed=projectEdgeCore(p[i-1],p[i],prev[i-1],prev[i],cap,q.clear,n,k==1,q.friction)||changed;};
                if(final){edge();point();}else{point();edge();}
                return changed;
            };
            if(caps.size()>64){for(unsigned c=0;c<caps.size();++c)apply(c);continue;}
            for(uint64_t remaining=mask;remaining;){
                unsigned c=std::countr_zero(remaining);remaining&=remaining-1;
                if(apply(c)&&(!bounds.contains(p[i])||!bounds.contains(p[i-1]))){
                    rebuild(guideBox());
                    // Only later original capsules. Repeating earlier capsules
                    // would change the Gauss-Seidel result.
                    remaining=c==63?0:mask&(~uint64_t(0)<<(c+1));
                }
            }
        }
    }
    static void simulateBatch(Task* tasks,unsigned n);
    void simulate(const Params& q,const std::vector<Capsule>& caps,Force force={}){
        Task t{this,&caps,q,force};simulateBatch(&t,1);
    }
    template<class Fn> void simulate(const Params& q,const std::vector<Capsule>& caps,const Fn& fn){
        simulate(q,caps,Force{&fn,[](const void* p,Vec3 x,Vec3 v){return (*static_cast<const Fn*>(p))(x,v);}});
    }
};
inline void Model::simulateBatch(Task* tasks,unsigned n){
    uint32_t guides=0,lanes=0;
    for(unsigned j=0;j<n;++j){auto& t=tasks[j];t.guideStart=guides;t.laneStart=lanes;guides+=t.m->count;lanes+=t.m->points-1;t.m->prepare(*t.caps,t.q.clear);}
    // A single OpenMP team for all groups. Neighbor PGS order is kept at
    // each longitudinal control; distinct controls never share a variable.
    // Capsule/length passes are independent per guide across all grooms.
    #pragma omp parallel if(guides>=256)
    {
        #pragma omp for schedule(static)
        for(int i=0;i<int(guides);++i){unsigned j=0;while(j+1<n&&tasks[j+1].guideStart<=unsigned(i))++j;auto& t=tasks[j];t.m->integrate(i-t.guideStart,t.q,t.force);}
        for(int round=0;round<5;++round){
            #pragma omp for schedule(static)
            for(int i=0;i<int(lanes);++i){unsigned j=0;while(j+1<n&&tasks[j+1].laneStart<=unsigned(i))++j;auto& t=tasks[j];t.m->repulseLane(1+i-t.laneStart);}
            #pragma omp for schedule(static)
            for(int i=0;i<int(guides);++i){unsigned j=0;while(j+1<n&&tasks[j+1].guideStart<=unsigned(i))++j;auto& t=tasks[j];t.m->collision(i-t.guideStart,t.q,*t.caps,false);}
        }
        #pragma omp for schedule(static)
        for(int i=0;i<int(guides);++i){unsigned j=0;while(j+1<n&&tasks[j+1].guideStart<=unsigned(i))++j;auto& t=tasks[j];const unsigned gi=i-t.guideStart;t.m->collision(gi,t.q,*t.caps,true);if(t.post)t.post(t.postContext,gi);}
    }
}
} // namespace Hair::GuideDynamics
