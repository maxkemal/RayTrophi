#pragma once
// Private transport to the raster adapter, not RT or public backend ABI.
#include "HairChildSurface.h"
#include "Backend/VulkanBackend.h"
#include <limits>
namespace Hair::RasterGpu {
using Push=VulkanRT::VulkanDevice::HairExpandPush;
static_assert(sizeof(Push)==120);
struct Groom {Push pc;uint32_t count;bool rooted;};
struct Batch;
struct Request {const Batch* data=nullptr;const void* owner=nullptr;bool uploaded=false;};
inline thread_local Request* pending=nullptr;
struct Batch {
    std::vector<float> lanes;
    std::vector<uint32_t> colors,bindKey;
    std::vector<Groom> jobs;
    uint64_t vertexCount=0,bindCount=0;
    bool append(const HairGroom& g,const ChildSurface::Surface& s,uint32_t children,uint32_t seed,float r,float gg,float b) {
        const size_t n=g.guides.size(),P=g.params.pointsPerStrand;
        if(!n)return true;
        if(P<2||P>16||n>UINT32_MAX)return false;
        const uint64_t total=uint64_t(n)*std::max(children,1u),verts=total*(P-1)*2;
        if(total>UINT32_MAX||verts>UINT32_MAX-vertexCount||
           lanes.size()/4>UINT32_MAX||colors.size()>UINT32_MAX)return false;
        const bool rooted=children&&s.hasSurface();
        if(rooted&&bindCount+total>=0x80000000ull)return false;
        Push pc{};
        for(int c=0;c<4;++c)for(int row=0;row<4;++row)pc.transform[c*4+row]=g.transform.m[row][c];
        pc.guideOffset=uint32_t(lanes.size()/4);pc.guideCount=uint32_t(n);
        pc.childrenPerGuide=children;pc.pointsPerStrand=uint32_t(P);
        pc.avgScale=g.params.rootRadius*2.f;pc.childRadius=rooted?-std::max(g.params.childRadius,0.f)-1.f:g.params.childRadius;
        pc.clumpiness=g.params.clumpiness;pc.frizz=g.params.frizz;pc.childBaseSeed=seed;
        pc.guideColorOffset=uint32_t(colors.size());pc.useBSpline=uint32_t(bindCount);
        for(const auto& h:g.guides){
            if(h.points.size()!=P)return false; // never truncate or pad a raster strand silently
            // Legacy unbound CPU guides can carry per-guide clumpScale and
            // non-linear v_coord; the pre-existing RT unbound shader assumes
            // the default. For unsupported imports retain their legacy raster.
            if(children&&!rooted){
                if(h.clumpScale!=1.f)return false;
                for(size_t k=0;k<P;++k)if(std::abs(h.points[k].v_coord-float(k)/float(P-1))>1e-6f)return false;
            }
            auto pack=[](float v){return uint32_t(std::clamp(v,0.f,1.f)*255.f+.5f);};
            colors.push_back(h.hasCoatColor?pack(h.coatColor.x)|(pack(h.coatColor.y)<<8u)|(pack(h.coatColor.z)<<16u)|0xff000000u:0u);
            for(const auto& pt:h.points)lanes.insert(lanes.end(),{pt.position.x,pt.position.y,pt.position.z,pt.radius});
        }
        auto bits=[](float f){uint32_t u;std::memcpy(&u,&f,4);return u;};
        colors.insert(colors.end(),{bits(r),bits(gg),bits(b),bits(std::clamp(g.material.tint,0.f,1.f)),
            bits(g.material.tintColor.x),bits(g.material.tintColor.y),bits(g.material.tintColor.z)});
        if(rooted){
            s.append(lanes,g); // the *same* packed lanes consumed by RT
            // Exactly the static inputs to sampleRootedChild, plus layout and seed.
            bindKey.insert(bindKey.end(),{uint32_t(bindCount),uint32_t(total),children,seed,uint32_t(n),uint32_t(P),
                uint32_t(s.valid()?s.faces.size():0),uint32_t(s.vertices.size()),uint32_t(s.nodes.size())});
            auto fp=[&](float f){bindKey.push_back(bits(f));};auto v3=[&](Vec3 v){fp(v.x);fp(v.y);fp(v.z);};
            for(const auto& f:s.faces){fp(f.cdf);bindKey.insert(bindKey.end(),f.v.begin(),f.v.end());}
            for(const auto& v:s.vertices){v3(v.rest);fp(v.len);}
            for(const auto& nd:s.nodes){v3(nd.p);bindKey.insert(bindKey.end(),{nd.guide,nd.left,nd.right,nd.axis});}
            bindCount+=total;
        }
        jobs.push_back({pc,uint32_t(total),rooted});vertexCount+=verts;return true;
    }
    bool upload(Backend::VulkanBackendAdapter& adapter)const{
#ifndef RT_PLAYER
        if(pending)return false;
        Request r{this,&adapter,false}; struct Scope {~Scope(){pending=nullptr;}} guard;
        pending=&r;adapter.uploadHairViewportLines({},0);return r.uploaded;
#else
        (void)adapter;return false; // Player does not draw this editor overlay
#endif
    }
};
} // namespace Hair::RasterGpu
