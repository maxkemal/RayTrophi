#pragma once
#include "HairChildSurface.h"
#include "HorseNeckContacts.h"
namespace Hair::NeckContact {
struct State {
    const void* topology=nullptr;
    const HairStrand* guides=nullptr;
    unsigned count=0,points=0;size_t vertexCount=0;
    std::vector<Pair> support;
    std::vector<unsigned> active,skinVertices;
    std::vector<Plane> before,now,atTick;
};
inline thread_local const ChildSurface::Surface* currentSurface=nullptr;
inline thread_local const void* currentTopology=nullptr;
struct Scope {
    const ChildSurface::Surface* old=currentSurface;const void* oldKey=currentTopology;
    Scope(const ChildSurface::Surface& s,const void* key){currentSurface=&s;currentTopology=key;}
    ~Scope(){currentSurface=old;currentTopology=oldKey;}
};
// Only called on a verified horse owner. The map from bind curve to nearby skin
// material is built once. Read the EXACT already-skinned parent vertices from
// this frame's guide pass; a mesh is not re-skinned for hair collision.
inline bool prepare(State& st,const HairGroom& g,float scale) {
    if(!currentSurface||!currentTopology||!(scale>0)||g.params.useMeshMap)return false;
    const auto G=uint32_t(g.guides.size()),P=g.params.pointsPerStrand;const auto& surf=*currentSurface;
    if(st.topology==currentTopology&&st.guides==g.guides.data()&&st.count==G&&st.points==P&&st.vertexCount==surf.vertices.size())return !st.active.empty();
    st={};st.topology=currentTopology;st.guides=g.guides.data();st.count=G;st.points=P;st.vertexCount=surf.vertices.size();
    const auto inv=g.initialMeshTransform.inverse();
    for(uint32_t gi=0;gi<G;++gi){
        const auto& s=g.guides[gi];Vec3 r=inv.transform_point(s.baseRootPos)/scale;
        if(s.restGroomedPositions.size()==P&&s.baseLength>.025f&&r.z>.411f&&r.z<1.039f&&r.y>1.46f&&std::abs(r.x)<.035f)st.active.push_back(gi);
    }
    if(st.active.empty())return false;
    std::vector<ChildSurface::Node> nodes;nodes.reserve(surf.vertices.size()/4);
    for(uint32_t i=0;i<surf.vertices.size();++i){
        const Vec3 p=surf.vertices[i].rest,r=inv.transform_point(p)/scale;
        if(std::abs(r.x)<.40f&&r.y>.96f&&r.z>.08f&&r.z<1.38f)nodes.push_back({p,i});
    }
    if(nodes.empty()){st.active.clear();return false;}
    ChildSurface::Surface tree;tree.nodes.reserve(nodes.size());tree.build(nodes,0,nodes.size(),0);
    st.support.assign(size_t(G)*P,{invalid,invalid,invalid,invalid,invalid,invalid});
    auto anchor=[&](Vec3 p){ChildSurface::Sample s;tree.nearest(p,s);return s.guides[0];};
    const Vec3 dz=g.initialMeshTransform.transform_vector(Vec3(0,0,.045f*scale));
    for(auto gi:st.active){
        auto& curve=g.guides[gi].restGroomedPositions;
        for(unsigned k=1;k<P;++k){
            const Vec3 p=curve[k],m=(curve[k-1]+p)*.5f;const bool freeEnd=k*3>=2*(P-1);
            st.support[size_t(gi)*P+k]={anchor(p),anchor(m),freeEnd?anchor(p+dz):invalid,freeEnd?anchor(p-dz):invalid,freeEnd?anchor(m+dz):invalid,freeEnd?anchor(m-dz):invalid};
        }
    }
    std::vector<uint32_t> remap(surf.vertices.size(),invalid);
    auto pack=[&](uint32_t& x){if(x==invalid)return;auto& r=remap[x];if(r==invalid){r=uint32_t(st.skinVertices.size());st.skinVertices.push_back(x);}x=r;};
    for(auto& a:st.support){pack(a.node);pack(a.mid);pack(a.nodeFront);pack(a.nodeBack);pack(a.midFront);pack(a.midBack);}
    return true;
}
inline void capture(State& st){
    const auto& v=currentSurface->vertices;st.now.resize(st.skinVertices.size());
    for(size_t i=0;i<st.skinVertices.size();++i){const auto& s=v[st.skinVertices[i]];st.now[i]={s.p,s.n};}
    if(st.before.size()!=st.now.size())st.before=st.now;
}
inline const std::vector<Plane>& between(State& st,float a){
    if(a>=.99999f)return st.now;
    st.atTick.resize(st.now.size());for(size_t i=0;i<st.now.size();++i){
        const auto& x=st.before[i];const auto& y=st.now[i];
        st.atTick[i]={x.p+(y.p-x.p)*a,ChildSurface::unit(x.n+(y.n-x.n)*a,y.n)};
    }return st.atTick;
}
} // namespace Hair::NeckContact
