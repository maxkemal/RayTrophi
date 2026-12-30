#pragma once
// Fixed-tick guide physics. No render thread, scene or GPU dependency; same
// routines are used by the runtime and the standalone deterministic test.
#include "Vec3.h"
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <functional>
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
    std::vector<Tick> sample(double time,bool play,bool& rebase){
        rebase=false;std::vector<Tick> out;if(!std::isfinite(time)||std::abs(time)>1e8)return out;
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
    for(int i=0;i<3;++i){if(std::max(a[i],b[i])<std::min(c.a[i],c.b[i])-r||std::min(a[i],b[i])>std::max(c.a[i],c.b[i])+r)return false;}return true;
}
inline bool projectPoint(Vec3& p,Vec3& prev,const Capsule& c,float clear,Vec3 fallback,float drag){
    if(!overlapBox(p,p,c,c.radius+clear))return false;
    const Vec3 q=mix(c.a,c.b,axisParam(p,c.a,c.b));const Vec3 d=p-q;const float radius=c.radius+clear,dist=d.length();if(dist>=radius)return false;
    const auto n=normal(d,c,fallback);const Vec3 delta=n*(radius-dist);p+=delta;prev+=delta;friction(prev,p,n,drag);return true;
}
struct Closest {float s,t;Vec3 delta;};
inline Closest segmentClosest(Vec3 a,Vec3 b,Vec3 c,Vec3 d){
    const Vec3 u=b-a,v=d-c,w=a-c;const float A=u.dot(u),B=u.dot(v),C=v.dot(v),D=u.dot(w),E=v.dot(w),den=A*C-B*B;
    float s=den>1e-14f?std::clamp((B*E-C*D)/den,0.f,1.f):0.f,t=C>1e-14f?std::clamp((B*s+E)/C,0.f,1.f):0.f;
    if(A>1e-14f)s=std::clamp((B*t-D)/A,0.f,1.f);if(C>1e-14f)t=std::clamp((B*s+E)/C,0.f,1.f);
    return {s,t,mix(a,b,s)-mix(c,d,t)};
}
inline bool projectEdge(Vec3& a,Vec3& b,Vec3& pa,Vec3& pb,const Capsule& c,float clear,Vec3 fallback,bool fixedA,float drag){
    if(!overlapBox(a,b,c,c.radius+clear))return false;
    // Root stays exactly on the skin. Allow its unavoidable proxy overlap,
    // but sample the rest of the first segment, not only guide control points.
    const float start=fixedA?.30f:0.f;auto q=segmentClosest(mix(a,b,start),b,c.a,c.b);q.s=start+(1.f-start)*q.s;
    const float radius=c.radius+clear,dist=q.delta.length();if(dist>=radius)return false;
    const auto n=normal(q.delta,c,fallback);const float wa=fixedA?0.f:1.f-q.s,wb=q.s,den=wa*wa+wb*wb;if(den<1e-8f)return false;
    const auto d=n*((radius-dist)/den);if(!fixedA){const auto e=d*wa;a+=e;pa+=e;friction(pa,a,n,drag);}const auto e=d*wb;b+=e;pb+=e;friction(pb,b,n,drag);return true;
}
struct Pair {uint32_t a,b;float spacing;};
inline void repulse(Vec3& a,Vec3& b,float spacing,Vec3 fallback){const auto d=b-a;const float dist=d.length();if(dist>=spacing)return;const auto n=unit(d,fallback);const auto shift=n*((spacing-dist)*.5f);a-=shift;b+=shift;}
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
struct Model {
    uint32_t count=0,points=0;std::vector<Vec3> p,prev,goals,normals;std::vector<float> lengths;std::vector<uint8_t> active;std::vector<Pair> neighbors;
    size_t size()const{return size_t(count)*points;}
    void simulate(const Params& q,const std::vector<Capsule>& caps,const std::function<Vec3(Vec3,Vec3)>& force){
        const float h=float(step);for(uint32_t g=0;g<count;++g){const size_t base=size_t(g)*points;p[base]=prev[base]=goals[base];for(uint32_t k=1;k<points;++k){const size_t i=base+k;if(!active[g]){p[i]=prev[i]=goals[i];continue;}const Vec3 old=p[i],vel=(p[i]-prev[i])*q.damping,acc=force?force(old,(old-prev[i])/h):Vec3(0.f);p[i]=old+vel+acc*(h*h);p[i]+= (goals[i]-p[i])*q.restore;prev[i]=old;}}
        for(int iter=0;iter<5;++iter){
            for(const auto& pair:neighbors)for(uint32_t k=1;k<points;++k){size_t a=size_t(pair.a)*points+k,b=size_t(pair.b)*points+k;const float minSpace=pair.spacing*std::min(1.f,float(k)*.5f);repulse(p[a],p[b],minSpace,Vec3(1,0,0));}
            // Neighbor repulsion above is ordered. The following constraints
            // touch disjoint guides; capsule order within each guide is unchanged.
            #pragma omp parallel for schedule(static) if(count>=256)
            for(int gi=0;gi<int(count);++gi){uint32_t g=uint32_t(gi);if(!active[g])continue;size_t base=size_t(g)*points;
                for(uint32_t k=1;k<points;++k){size_t i=base+k;const Vec3 d=p[i]-p[i-1];const float l=d.length(),target=lengths[i];if(l>1e-7f){Vec3 correction=d*((l-target)/l);if(k==1)p[i]-=correction;else{p[i]-=correction*.5f;p[i-1]+=correction*.5f;}}else p[i]=p[i-1]+normals[g]*target;}
                for(uint32_t k=1;k<points;++k){size_t i=base+k;if(caps.empty()){
                    const float dist=(p[i]-p[base]).dot(normals[g]);if(dist<.002f){const auto corr=normals[g]*(.002f-dist);p[i]+=corr;prev[i]+=corr;friction(prev[i],p[i],normals[g],q.friction);}}
                    else for(const auto& cap:caps){projectPoint(p[i],prev[i],cap,q.clear,normals[g],q.friction);projectEdge(p[i-1],p[i],prev[i-1],prev[i],cap,q.clear,normals[g],k==1,q.friction);}}
            }
        }
        // Collision takes precedence over impossible length constraints. End
        // with point/edge projection, not the length pass that used to re-enter.
        #pragma omp parallel for schedule(static) if(count>=256)
        for(int gi=0;gi<int(count);++gi){const uint32_t g=uint32_t(gi);if(!active[g])continue;size_t base=size_t(g)*points;for(uint32_t k=1;k<points;++k){size_t i=base+k;for(const auto& cap:caps){projectEdge(p[i-1],p[i],prev[i-1],prev[i],cap,q.clear,normals[g],k==1,q.friction);projectPoint(p[i],prev[i],cap,q.clear,normals[g],q.friction);}}}
    }
};
}
