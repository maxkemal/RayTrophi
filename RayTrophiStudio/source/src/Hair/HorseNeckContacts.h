#pragma once
// SAÇ-1: local material support planes ride the real deformed skin. Capsule
// dynamics still handle body-scale contacts. The final one-sided correction
// tests both controls and segment midpoints, never moves roots, and cancels
// artificial contact velocity. No scene search, ray or mesh traversal per tick.
#include "Vec3.h"
#include <cstdint>
namespace Hair::NeckContact {
struct Plane { Vec3 p,n; };
struct Pair { uint32_t node,mid,nodeFront,nodeBack,midFront,midBack; };
inline constexpr uint32_t invalid=~0u;
// A material plane is only tangent at its saved point. While the ponytail
// slides across it, allow a small geometric safety shell (up to one margin);
// quickly reject the vast majority of controls already outside.
inline float shiftFor(Vec3 pos,const Plane& at,float margin){
    Vec3 d=pos-at.p;float h=Vec3::dot(d,at.n);
    if(h>=2*margin)return 0;
    const Vec3 tangent=d-at.n*h;
    return margin+(std::min)(margin,.055f*tangent.length())-h;
}
template<class Get> inline Plane closestPatch(Vec3 p,uint32_t id,uint32_t front,uint32_t back,float margin,Get& get){
    Plane best=get(id);if(front==invalid)return best;
    const Vec3 delta=p-best.p;float ds=delta.length_squared();
    // Only free ends can sweep onto the adjacent mobile cheek/neck patch.
    // Preserve the near, shallow path and avoid touching any other groom.
    if(ds<25*margin*margin||Vec3::dot(delta,best.n)>12*margin)return best;
    for(auto ix:{front,back}){auto q=get(ix);auto d=(p-q.p).length_squared();if(d<ds){best=q;ds=d;}}
    return best;
}
template<class Get> inline void project(Vec3* p,Vec3* prev,const Pair* support,unsigned P,float margin,Get&& get){
    if(P<2||support[1].node==invalid)return;
    for(int sweep=0;sweep<2;++sweep)for(unsigned k=1;k<P;++k){
        const auto s=support[k];const auto n=closestPatch(p[k],s.node,s.nodeFront,s.nodeBack,margin,get);
        float d=shiftFor(p[k],n,margin);
        if(d>0){Vec3 shift=n.n*d;p[k]+=shift;prev[k]+=shift;}
        const auto m=closestPatch((p[k]+p[k-1])*.5f,s.mid,s.midFront,s.midBack,margin,get);
        d=shiftFor((p[k]+p[k-1])*.5f,m,margin);
        if(d>0){Vec3 shift=m.n*d;if(k==1)shift*=2.f;else {p[k-1]+=shift;prev[k-1]+=shift;}p[k]+=shift;prev[k]+=shift;}
    }
}
}
