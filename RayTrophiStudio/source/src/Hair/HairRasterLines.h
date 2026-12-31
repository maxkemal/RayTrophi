#pragma once
// Raster vertex stream only. No Vulkan handles, guide state or scene ownership.
// Store one large groom's bind-space samples; exact keys, no object-address or
// revision guesses. Posed channels, colors and simulation are evaluated afresh.
#include "HairChildSurface.h"
#include "HairRasterMaterial.h"

namespace Hair::RasterLines {
struct Binding {
    uint32_t face, rngState; float u,v,len;
    uint32_t guides[3]; float weights[3];
};
struct Cache {
    std::vector<uint32_t> key;
    std::vector<Binding> records;
    void release() { if(!records.empty() || !key.empty()) { Cache empty; key.swap(empty.key); records.swap(empty.records); } }
    bool prepare(const ChildSurface::Surface& s,uint32_t children,uint32_t seed,uint32_t numGuides) {
        // These are exactly the inputs to deterministic CDF/rejection/nearest3.
        // Include node order even for equidistant guides. Never compare padding.
        std::vector<uint32_t> k;
        k.reserve(6+s.faces.size()*4+s.vertices.size()*4+s.nodes.size()*7);
        auto fp=[&](float x){uint32_t b;std::memcpy(&b,&x,sizeof(b));k.push_back(b);};
        auto vec=[&](const Vec3& x){fp(x.x);fp(x.y);fp(x.z);};
        k.insert(k.end(),{children,seed,numGuides,uint32_t(s.faces.size()),uint32_t(s.vertices.size()),uint32_t(s.nodes.size())});
        for(const auto& f:s.faces){fp(f.cdf);k.insert(k.end(),f.v.begin(),f.v.end());}
        for(const auto& v:s.vertices){vec(v.rest);fp(v.len);}
        for(const auto& n:s.nodes){vec(n.p);k.insert(k.end(),{n.guide,n.left,n.right,n.axis});}
        if(k==key) return true;
        key.swap(k);
        records.resize(size_t(children)*numGuides);
        return false;
    }
};
inline void emitChildren(std::vector<float>& stream, const HairGroom& g, const ChildSurface::Surface& s,
                         Cache* cache, uint32_t seed, float cr,float cg,float cb,uint32_t materialIndex=RasterMaterial::Legacy) {
    const size_t kids=g.params.interpolatedPerGuide;
    const size_t P=g.params.pointsPerStrand;
    if(P<2 || !kids || !s.valid()) return;
    const size_t n=g.guides.size(),block=32, blocks=(n+block-1)/block;
    const size_t stride=(P-1)*16, start=stream.size();
    const bool hit=cache && cache->prepare(s,uint32_t(kids),seed,uint32_t(n));
    // Each block owns a disjoint range and skips rejected/bare children locally.
    // A final stable compaction preserves guide/child ordering without atomics.
    stream.resize(start+n*kids*stride);
    std::vector<size_t> used(blocks);
    #pragma omp parallel for schedule(static) if(blocks>=4)
    for(int b=0;b<int(blocks);++b){
        const size_t begin=size_t(b)*block,end=(std::min)(n,begin+block);
        float* const first=stream.data()+start+begin*kids*stride;
        float* dst=first;
        HairStrand child;
        for(size_t gi=begin;gi<end;++gi){
            if(g.guides[gi].points.size()<2)continue;
            for(uint32_t ci=0;ci<kids;++ci){
                ChildSurface::Rng rng(seed+uint32_t(gi)*2654435761u+(ci+1u)*2246822519u);
                ChildSurface::Sample a;
                Binding* rec=cache?&cache->records[gi*kids+ci]:nullptr;
                if(hit){
                    if(rec->face==ChildSurface::none)continue;
                    a.face=rec->face;a.u=rec->u;a.v=rec->v;a.len=rec->len;
                    std::copy_n(rec->guides,3,a.guides);std::copy_n(rec->weights,3,a.weight);
                    rng.s=rec->rngState;
                    s.evaluatePose(s.faces[a.face],a.u,a.v,a);
                }else{
                    const bool valid=s.sample(rng,a);
                    if(rec){
                        rec->face=valid?a.face:ChildSurface::none;
                        if(valid){rec->rngState=rng.s;rec->u=a.u;rec->v=a.v;rec->len=a.len;
                            std::copy_n(a.guides,3,rec->guides);std::copy_n(a.weight,3,rec->weights);}
                    }
                    if(!valid)continue;
                }
                ChildSurface::generateSampled(child,g,s,a,rng);
                float r=cr,gg=cg,bb=cb;
                if(materialIndex!=RasterMaterial::Legacy){
                    const auto a=RasterMaterial::rawPigment(child.hasCoatColor?&child.coatColor:nullptr,(materialIndex<<20u)+uint32_t(gi*kids+ci));r=a.x;gg=a.y;bb=a.z;
                }else if(child.hasCoatColor){
                    r=child.coatColor.x;gg=child.coatColor.y;bb=child.coatColor.z;
                    if(g.material.tint>0.f){float t=(std::min)(g.material.tint,1.f);r=r*(1.f-t)+g.material.tintColor.x*t;
                        gg=gg*(1.f-t)+g.material.tintColor.y*t;bb=bb*(1.f-t)+g.material.tintColor.z*t;}
                }
                const float invN=1.f/float(P-1),width=g.params.rootRadius*2.f;
                Vec3 p0=g.transform.transform_point(child.points.front().position);
                for(size_t i=0;i+1<P;++i){
                    Vec3 p1=g.transform.transform_point(child.points[i+1].position);
                    const float v[16]={p0.x,p0.y,p0.z,RasterMaterial::encode(materialIndex,float(i)*invN,child.hasCoatColor),width,r,gg,bb,
                                       p1.x,p1.y,p1.z,RasterMaterial::encode(materialIndex,float(i+1)*invN,child.hasCoatColor),width,r,gg,bb};
                    std::memcpy(dst,v,sizeof(v));dst+=16;p0=p1;
                }
            }
        }
        used[size_t(b)]=size_t(dst-first);
    }
    size_t write=start;
    for(size_t b=0;b<blocks;++b){
        const size_t read=start+b*block*kids*stride;
        if(write!=read && used[b])std::memmove(stream.data()+write,stream.data()+read,used[b]*sizeof(float));
        write+=used[b];
    }
    stream.resize(write);
}
} // namespace Hair::RasterLines
