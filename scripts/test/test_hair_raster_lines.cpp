// CPU proof for the renderer raster stream. No GPU/device/scene or application launch.
#include "../../RayTrophiStudio/source/src/Hair/HairRasterLines.h"
#include "../../RayTrophiStudio/source/src/Hair/HairGuideDynamicsMath.h"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <omp.h>
#ifdef main
#undef main
#endif
namespace Hair {void generateChildStrand(HairStrand&,const HairStrand&,uint32_t,uint32_t,const HairGenerationParams&,uint32_t){throw std::runtime_error("unexpected unbound strand");}}
using namespace Hair;using namespace ChildSurface;
static void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
static uint32_t seed=54329;
static Surface setup(HairGroom& g,bool large) {
    const unsigned n=large?25000:400;
    g.params.pointsPerStrand=4;g.params.interpolatedPerGuide=large?39:24;
    g.params.rootRadius=.0003f;g.params.frizz=.13f;g.params.lift=.3f;g.params.clumpiness=.51f;
    g.material.tint=.10f;g.material.tintColor={.05f,.15f,.25f};
    Surface s;s.vertices.resize(6); const Vec3 pos[6]={{0,0,0},{1,0,0},{0,1,0},{1,1,0},{1,0,0},{0,1,0}};
    for(unsigned j=0;j<6;++j){auto& v=s.vertices[j];v.rest=v.p=pos[j];v.n={0,0,1};v.dir={1,0,0};v.color={.3f,.25f,.1f};v.hasDir=v.hasColor=true;v.len=1;}
    Face f{};f.v={0,1,2};f.cdf=.5f;s.faces.push_back(f);f.v={3,4,5};f.cdf=1;s.faces.push_back(f);
    Rng rng(1234);std::vector<Node> nodes;
    g.guides.resize(n);
    for(unsigned i=0;i<n;++i){auto& h=g.guides[i];auto p=Vec3(rng.next(),rng.next(),0);h.baseRootPos=p;h.baseLength=.04f;h.clumpScale=.52f;
        if(i%271==0)continue; // an invalid guide must not emit holes or race
        nodes.push_back({p,i});h.points.resize(4);for(int j=0;j<4;++j)h.points[j].position=p+Vec3(.001f,.0003f,.013f)*float(j);}
    s.build(nodes,0,nodes.size(),0);return s;
}
static void reference(std::vector<float>& out,const HairGroom& g,const Surface& s){
    HairStrand c;for(unsigned i=0;i<g.guides.size();++i)if(g.guides[i].points.size()>=2)
    for(unsigned j=0;j<g.params.interpolatedPerGuide;++j){generate(c,g,s,i,j,seed);if(c.points.size()<2)continue;
        const float inv=1.f/float(c.points.size()-1);float r=.1f,gg=.2f,b=.3f;
        if(c.hasCoatColor){const float t=g.material.tint;r=c.coatColor.x*(1.f-t)+g.material.tintColor.x*t;gg=c.coatColor.y*(1.f-t)+g.material.tintColor.y*t;b=c.coatColor.z*(1.f-t)+g.material.tintColor.z*t;}
        for(size_t k=0;k+1<c.points.size();++k){auto p0=g.transform.transform_point(c.points[k].position),p1=g.transform.transform_point(c.points[k+1].position);const float w=g.params.rootRadius*2.f;
            out.insert(out.end(),{p0.x,p0.y,p0.z,float(k)*inv,w,r,gg,b,p1.x,p1.y,p1.z,float(k+1)*inv,w,r,gg,b});}
    }
}
static auto now(){return std::chrono::steady_clock::now();}
static double elapsed(decltype(now()) t){return std::chrono::duration<double,std::milli>(now()-t).count();}
static void parity(const char* label,const HairGroom& g,const Surface& s,RasterLines::Cache& cache,bool mustHit){
    const auto t=now();std::vector<float> expected{91},actual{91};reference(expected,g,s);double old=elapsed(t);
    const auto t2=now();RasterLines::emitChildren(actual,g,s,&cache,seed,.1f,.2f,.3f);double opt=elapsed(t2);
    require(expected.size()==actual.size() && !std::memcmp(expected.data(),actual.data(),actual.size()*sizeof(float)),"raster bytes disagree");
    require(cache.prepare(s,g.params.interpolatedPerGuide,seed,uint32_t(g.guides.size())),"missing cache");
    std::cout<<label<<" floats="<<actual.size()<<" old-ms="<<old<<" new-ms="<<opt<<" expected-warm="<<mustHit<<"\n";
}
static void dynamics(){
    using namespace Hair::GuideDynamics; Model a;a.count=400;a.points=12;a.active.assign(a.count,1);a.p.resize(a.size());a.normals.assign(a.count,{0,1,0});a.lengths.assign(a.size(),.008f);std::vector<Vec3> roots;
    for(unsigned gi=0;gi<a.count;++gi){Vec3 r(float(gi%20)*.01f,.05f,float(gi/20)*.01f);roots.push_back(r);for(unsigned k=0;k<a.points;++k)a.p[size_t(gi)*a.points+k]=r+Vec3(.001f,.008f,0)*float(k);}
    a.prev=a.goals=a.p;a.neighbors=neighborPairs(roots,a.active,.014f);auto b=a;
    const std::vector<Capsule> caps={{{.07f,.06f,.03f},{.14f,.2f,.1f},.025f},{{.1f,.05f,.06f},{.1f,.1f,.16f},.03f}};
    auto sim=[&](Model& m,int threads){omp_set_num_threads(threads);for(int k=0;k<16;++k)m.simulate({},caps,[](Vec3,Vec3){return Vec3(.1f,-3.f,0);});};
    sim(a,1);sim(b,4);require(!std::memcmp(a.p.data(),b.p.data(),a.size()*sizeof(Vec3))&&!std::memcmp(a.prev.data(),b.prev.data(),a.size()*sizeof(Vec3)),"guide dynamics thread ordering");
    std::cout<<"constraints: 400x12, 16 ticks, 2 capsules, 1 vs 4 threads: byte-equal\n";
}
int main(int argc,char**){try{
    bool large=argc>1;omp_set_num_threads(large?8:4);
    HairGroom g;Surface s=setup(g,large);RasterLines::Cache c;
    parity("cold",g,s,c,false);
    for(auto& v:s.vertices){v.p.z+=.07f*v.p.y;v.color.y=.4f;v.dir.y+=.13f;v.n.x+=.1f;}
    for(auto& h:g.guides)for(auto& p:h.points)p.position.x+=.003f*p.position.y;
    require(c.prepare(s,g.params.interpolatedPerGuide,seed,uint32_t(g.guides.size())),"pose over-invalidated");
    parity("posed",g,s,c,true);if(large)return 0;
    // CDF, map, guide kd-tree edits can occur in place between two frames.
    auto before=c.key;s.faces[0].cdf=.25f;s.nodes[0].p.x+=.02f;s.vertices[0].len=.81f;
    parity("after bind edit",g,s,c,false);require(c.key!=before,"stale binding");
    for(auto& v:s.vertices)v.len=0;
    parity("all bare",g,s,c,false);parity("cached rejection",g,s,c,true);
    c.release();require(c.records.capacity()==0&&c.key.capacity()==0,"dense cache retained");
    dynamics();return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}}
