// HIZ-2: actual rest/roll reference mesh, synthetic guide sets and packed lanes.
// Exercises the production per-groom cache seam and RT deferral state; no renderer.
#include "../../RayTrophiStudio/source/src/Hair/HairSurfaceFrame.h"
#include "../../RayTrophiStudio/source/src/Hair/HairUploadPolicy.h"
#include <iostream>
#include <fstream>
#include <map>
#include <stdexcept>
#include <chrono>
#ifdef main
#undef main
#endif
using namespace Hair;using namespace Hair::ChildSurface;
static std::map<std::string,int> counts;
namespace rtperf {void recordFast(const std::string& name,double){++counts[name];}}
namespace Hair {void generateChildStrand(HairStrand&,const HairStrand&,uint32_t,uint32_t,const HairGenerationParams&,uint32_t){throw std::runtime_error("unexpected legacy child");}}
static void check(bool c,const char* msg){if(!c)throw std::runtime_error(msg);}
struct Input{std::vector<Vertex> verts;std::vector<uint32_t> indices;};
Input load(const char* file){
    std::ifstream in(file,std::ios::binary);uint32_t n=0,f=0;
    in.read((char*)&n,4);in.read((char*)&f,4);check(n&&f,"fixture");
    Input t;t.verts.resize(n);t.indices.resize(size_t(f)*3);
    for(auto& v:t.verts){float a[16];in.read((char*)a,sizeof(a));v.rest=Vec3(a[0],a[1],a[2]);v.p=Vec3(a[3],a[4],a[5]);v.n=Vec3(a[6],a[7],a[8]);v.dir=Vec3(a[9],a[10],a[11]);v.color=Vec3(a[12],a[13],a[14]);v.len=a[15];v.hasDir=v.hasColor=true;}
    in.read((char*)t.indices.data(),t.indices.size()*4);check(bool(in),"fixture truncated");return t;
}
std::shared_ptr<DNA::GeometryDetail> geom(const Input& t){
    auto d=std::make_shared<DNA::GeometryDetail>();d->resize_vertices(t.verts.size());
    d->add_attribute<Vec3>("P_orig");d->add_attribute<Vec2>("uv");d->add_attribute<uint16_t>("materialID");d->add_attribute<float>("fur_length");
    auto p=d->get_attribute_data_mut<Vec3>("P_orig");auto uv=d->get_attribute_data_mut<Vec2>("uv");auto mi=d->get_attribute_data_mut<uint16_t>("materialID");auto len=d->get_attribute_data_mut<float>("fur_length");
    for(size_t i=0;i<t.verts.size();++i){p[i]=t.verts[i].rest;uv[i]=Vec2(float(i%100)*.01f,float((i/100)%100)*.01f);mi[i]=uint16_t(i%7);len[i]=t.verts[i].len;}
    d->indices.assign(t.indices.begin(),t.indices.end());return d;
}
HairGroom groom(const Input& t,bool map,size_t step){
    HairGroom g;g.name=map?"short":"long";g.params.useMeshMap=map;g.params.pointsPerStrand=map?4:16;g.params.length=map?.008f:.4f;g.params.interpolatedPerGuide=8;
    g.params.childRadius=.008f;g.params.clumpiness=.33f;g.params.frizz=.04f;g.initialMeshTransform=Matrix4x4::identity();
    for(size_t i=0;i<t.indices.size()/3;i+=step){g.bound.faceIndex.push_back(uint32_t(i));g.bound.faceMesh.push_back(0);}
    for(uint32_t i=0;i<512;++i){HairStrand s;uint32_t slot=(i*239u)%uint32_t(g.bound.size());uint32_t face=g.bound.faceIndex[slot];uint32_t a=t.indices[face*3],b=t.indices[face*3+1],c=t.indices[face*3+2];
        s.triangleIndex=slot;s.barycentricUV=Vec2(.2f,.3f);s.baseRootPos=t.verts[a].rest*.5f+t.verts[b].rest*.2f+t.verts[c].rest*.3f;s.baseLength=g.params.length;s.clumpScale=1;
        s.points.resize(g.params.pointsPerStrand);const auto r=t.verts[a].p*.5f+t.verts[b].p*.2f+t.verts[c].p*.3f;
        for(uint32_t k=0;k<s.points.size();++k){float v=float(k)/(s.points.size()-1);s.points[k]={r+Vec3(.001f,.005f,.002f)*v,.0001f*(1-.8f*v),v};}
        g.guides.push_back(std::move(s));
    }return g;
}
Surface reference(const MeshFrame& m,const HairGroom& g,const DNA::GeometryDetail& d){
    Surface s;s.vertices.share(m.mapped);for(auto& v:s.vertices)if(!g.params.useMeshMap){v.len=-1;v.hasColor=v.hasDir=false;v.color=Vec3{};v.dir=Vec3{};}
    auto uv=d.get_uvs();auto mi=d.get_material_ids();s.slotFace.assign(g.bound.size(),0xffffffff);
    for(uint32_t i=0;i<g.bound.size();++i){Face f{};f.slot=i;for(uint32_t j=0;j<3;++j){f.v[j]=d.indices[g.bound.faceIndex[i]*3+j];f.uv[j]=uv[f.v[j]];}f.material=mi[f.v[0]];s.slotFace[i]=uint32_t(s.allFaces.size());s.allFaces.push_back(f);}
    s.buildSampling(g);return s;
}
static bool equal(const std::vector<float>& a,const std::vector<float>& b){return a.size()==b.size()&&std::memcmp(a.data(),b.data(),a.size()*4)==0;}
static void verify(const Surface& a,const Surface& b,const HairGroom& g){
    std::vector<float> x,y;a.append(x,g);b.append(y,g);check(equal(x,y),"packed lanes mismatch");
    for(uint32_t i=0;i<512;++i){HairStrand x,y;generate(x,g,a,i,3,54321);generate(y,g,b,i,3,54321);check(x.points.size()==y.points.size(),"sample reject mismatch");for(size_t j=0;j<x.points.size();++j){check(std::memcmp(&x.points[j].position,&y.points[j].position,sizeof(Vec3))==0&&x.points[j].radius==y.points[j].radius,"child mismatch");}}
}
static void route(){
    auto& s=UploadPolicy::state((void*)1,(void*)2);check(!s.skipRT(3,true),"new route stale");
    s.publishRT(3);check(s.skipRT(3,true),"coalesce");check(!s.skipRT(3,false),"lost BLAS");
    s.defer();check(!s.skipRT(3,true),"deferred stale");s.publishRT(3);{UploadPolicy::ForceRT f;check(UploadPolicy::forceRT()&&s.skipRT(3,true),"transition coalesces already current RT");s.defer();check(!s.skipRT(3,true),"transition cannot skip deferred RT");s.publishRT(3);}
    check(!UploadPolicy::forceRT()&&!s.skipRT(4,true),"next frame");check(!UploadPolicy::state((void*)1,(void*)3).skipRT(3,true),"device replacement");
}
#ifndef HIZ3_PACK_FIXTURE_ONLY
int main(int argc,char**argv){try{
    check(argc==3,"rest/roll fixtures");route();auto rest=load(argv[1]),roll=load(argv[2]);check(rest.indices==roll.indices,"fixture topology");
    auto d=geom(rest);auto shortG=groom(rest,true,1),longG=groom(rest,false,17);
    MeshFrame m;m.frame=1;m.epoch=1;m.bindVersion=nextRasterVersion();m.mapped=std::make_shared<std::vector<Vertex>>(rest.verts);m.staticVertices=staticVertexLanes(*m.mapped);m.pose={1};
    GroomFrame a,b;using Clock=std::chrono::steady_clock;
    auto t=Clock::now();updateGroomFrame(a,m,shortG,d);updateGroomFrame(b,m,longG,d);double coldMs=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
    verify(a.surface,reference(m,shortG,*d),shortG);verify(b.surface,reference(m,longG,*d),longG);
    auto before=counts["hair.surface.bind_build"];check(before==2,"cold bind count");
    const auto* cdf=a.surface.faces.data();const auto* kd=a.surface.nodes.data();
    m.mapped=std::make_shared<std::vector<Vertex>>(roll.verts);m.unmapped.reset();m.frame=2;m.epoch=2;m.pose={2};
    t=Clock::now();updateGroomFrame(a,m,shortG,d);updateGroomFrame(b,m,longG,d);double warmMs=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
    verify(a.surface,reference(m,shortG,*d),shortG);verify(b.surface,reference(m,longG,*d),longG);
    check(cdf==a.surface.faces.data()&&kd==a.surface.nodes.data()&&counts["hair.surface.bind_build"]==before,"pose rebuilt static structures");
    t=Clock::now();updateGroomFrame(a,m,shortG,d);updateGroomFrame(b,m,longG,d);double hitMs=std::chrono::duration<double,std::milli>(Clock::now()-t).count();check(counts["hair.surface.bind_build"]==before,"same-frame bind rebuilt");
    // Same frame, same palette stamp but a geometry/map edit forced a new epoch.
    auto edit=std::make_shared<std::vector<Vertex>>(*m.mapped);(*edit)[0].p.x+=.06f;m.mapped=edit;m.unmapped.reset();m.epoch=3;updateGroomFrame(a,m,shortG,d);check(a.surface.vertices[0].p.x==(*m.mapped)[0].p.x,"epoch did not refresh");verify(a.surface,reference(m,shortG,*d),shortG);
    d->get_attribute_data_mut<float>("fur_length")[0]=.7f;edit=std::make_shared<std::vector<Vertex>>(*m.mapped);(*edit)[0].len=.7f;m.mapped=edit;m.unmapped.reset();m.bindVersion=nextRasterVersion();m.staticVertices=staticVertexLanes(*m.mapped);m.epoch=4;updateGroomFrame(a,m,shortG,d);check(counts["hair.surface.bind_build"]==before+1,"map did not rebuild binding");
    verify(a.surface,reference(m,shortG,*d),shortG);
    shortG.guides[0].barycentricUV.u=.4f;updateGroomFrame(a,m,shortG,d);check(counts["hair.surface.bind_build"]==before+2,"guide bind did not refresh");
    verify(a.surface,reference(m,shortG,*d),shortG);
    auto d2=std::make_shared<DNA::GeometryDetail>(*d);updateGroomFrame(a,m,shortG,d2);check(a.geometry.lock()==d2,"scene replacement");
    verify(a.surface,reference(m,shortG,*d2),shortG);
    std::cout<<"PASS actual "<<rest.verts.size()<<" vertices / "<<rest.indices.size()/3<<" faces; 2 groom bind caches, 4096 child comparisons; cold "<<coldMs<<"ms pose-only "<<warmMs<<"ms hit "<<hitMs<<"ms; route + epoch/map/guide/geometry replacement\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
#endif
