// Actual HIZ mesh pose + production shared groom frame and Batch transport.
// Fixture data is the real cinematic horse skin and roll pose, with controlled
// guide layout at the *same* full nominal counts as the accepted scene.
#define HIZ3_PACK_FIXTURE_ONLY
#include "test_hiz2_surface_frame.cpp"
#include "../../RayTrophiStudio/source/src/Hair/HairRasterGpu.h"
#include <omp.h>
using namespace Hair::RasterGpu;
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
static void poseParity(const Input& input){
    auto d=geom(input);const auto n=input.verts.size();
    d->add_attribute<Vec3>("N_orig");d->add_attribute<Vec3>("fur_dir");d->add_attribute<Vec3>("coat_color");
    auto* normals=d->get_attribute_data_mut<Vec3>("N_orig");auto* dirs=d->get_attribute_data_mut<Vec3>("fur_dir");auto* colors=d->get_attribute_data_mut<Vec3>("coat_color");
    d->skin_weights.resize(n);d->shapes.resize(2);
    for(size_t i=0;i<n;++i){normals[i]=input.verts[i].n;dirs[i]=input.verts[i].dir;colors[i]=input.verts[i].color;
        d->skin_weights[i]={{int(i%4),.7f},{int((i+1)%4),.3f}};
        if(i%3==0)d->shapes[0].deltas.push_back({uint32_t(i),{.002f,.012f,-.003f},{.002f,.001f,-.005f}});
        if(i%7==0)d->shapes[1].deltas.push_back({uint32_t(i),{-.002f,.003f,.004f},{.005f,-.002f,.001f}});
    }
    d->shapes[0].weight=.41f;d->shapes[1].weight=.26f;
    std::vector<Matrix4x4> palette(4,Matrix4x4::identity());
    for(int j=0;j<4;++j){palette[j].m[0][3]=.003f*j;palette[j].m[1][3]=.005f*j;palette[j].m[0][0]=1.f+.01f*j;palette[j].m[1][0]=.005f*j;}
    Matrix4x4 x=Matrix4x4::identity();
    const int workers=omp_get_max_threads();omp_set_num_threads(1);
    auto t=Clock::now();auto a=meshVertices(*d,x,x,x,&palette,true);double serial=ms(t);
    omp_set_num_threads(workers);t=Clock::now();auto b=meshVertices(*d,x,x,x,&palette,true);double parallel=ms(t);
    check(a.size()==b.size()&&a.size()==n,"pose size");
    for(size_t i=0;i<n;++i){const auto& q=a[i];const auto& r=b[i];
        check(!std::memcmp(&q.rest,&r.rest,12)&&!std::memcmp(&q.p,&r.p,12)&&!std::memcmp(&q.n,&r.n,12)&&
            !std::memcmp(&q.dir,&r.dir,12)&&!std::memcmp(&q.color,&r.color,12)&&q.len==r.len&&q.hasDir==r.hasDir&&q.hasColor==r.hasColor,"parallel mesh vertex mismatch");}
    std::cout<<"meshVertices+ShapeBase vertices="<<n<<" serial_ms="<<serial<<" parallel_ms="<<parallel<<" threads="<<workers<<" byte-equal\n";
}
static HairGroom dense(const Input& t,bool map,size_t step,size_t n,uint32_t kids,const char* name){
    HairGroom g=groom(t,map,step);g.name=name;g.params.interpolatedPerGuide=kids;
    g.guides.clear();g.guides.reserve(n);uint32_t P=g.params.pointsPerStrand;
    for(uint32_t i=0;i<n;++i){HairStrand s;const uint32_t slot=(i*239u)%uint32_t(g.bound.size()),face=g.bound.faceIndex[slot],a=t.indices[face*3],b=t.indices[face*3+1],c=t.indices[face*3+2];
        s.triangleIndex=slot;s.barycentricUV={.2f,.3f};s.baseRootPos=t.verts[a].rest*.5f+t.verts[b].rest*.2f+t.verts[c].rest*.3f;s.baseLength=g.params.length;s.clumpScale=1.f;
        s.points.resize(P);Vec3 r=t.verts[a].p*.5f+t.verts[b].p*.2f+t.verts[c].p*.3f;
        for(uint32_t k=0;k<P;++k){float v=float(k)/(P-1);s.points[k]={r+Vec3(.001f,.005f,.002f)*v,.0001f*(1-.8f*v),v};}
        g.guides.push_back(std::move(s));}g.isDirty=false;return g;
}
static void benchmark(const Input& rest,const Input& roll){
    auto d=geom(rest);
    std::vector<HairGroom> g;g.push_back(dense(rest,true,1,25000,39,"coat"));g.push_back(dense(rest,false,300,1312,45,"mane"));g.push_back(dense(rest,false,3000,224,45,"forelock"));g.push_back(dense(rest,false,15,896,45,"tail"));
    MeshFrame m;m.frame=1;m.epoch=1;m.bindVersion=nextRasterVersion();m.mapped=std::make_shared<std::vector<Vertex>>(rest.verts);
    m.staticVertices=staticVertexLanes(*m.mapped);m.authoritative=true;auto mapRest=m.mapped;auto mapRoll=std::make_shared<std::vector<Vertex>>(roll.verts);
    GroomFrame entries[4];for(size_t i=0;i<4;++i)updateGroomFrame(entries[i],m,g[i],d);
    const uint64_t v[4]{entries[0].surface.rasterBindVersion,entries[1].surface.rasterBindVersion,entries[2].surface.rasterBindVersion,entries[3].surface.rasterBindVersion};
    check(&entries[1].surface.vertices.read()==&entries[2].surface.vertices.read()&&&entries[2].surface.vertices.read()==&entries[3].surface.vertices.read(),"nonmap views copied");
    const auto validations=counts["hair.surface.groom_bind_validate"];
    std::vector<double> elapsed;std::vector<uint64_t> key;size_t full=0,dynamic=0,staticCount=0;
    for(int k=0;k<16;++k){
        // Sim/skin has already published the current pose, as during actual animation.
        m.frame++;m.epoch++;m.mapped=k%2?mapRest:mapRoll;m.unmapped.reset();
        for(size_t i=0;i<4;++i)updateGroomFrame(entries[i],m,g[i],d);
        auto t=Clock::now();
        Batch batch;for(size_t i=0;i<4;++i){
            const auto& surf=updateGroomFrame(entries[i],m,g[i],d);
            check(batch.append(g[i],surf,g[i].params.interpolatedPerGuide,54321u+uint32_t(g[i].name.size()),.2f,.1f,.05f),"append");
        }
        check(batch.finalize(),"finalize");double dt=ms(t);elapsed.push_back(dt);
        if(k==0){key=batch.layoutKey;full=(batch.fullFloats()+batch.colors.size())*4;dynamic=(batch.lanes.size()+batch.colors.size())*4;staticCount=batch.staticFloats*4;}
        else check(batch.layoutKey==key,"pose altered resident static key");
        check(batch.poses.size()==1&&batch.blocks.size()==5&&batch.bindCount==1084440&&batch.vertexCount==9133200,"shared payload/count");
        for(size_t i=0;i<4;++i)check(entries[i].surface.rasterBindVersion==v[i],"pose rebuilt bind");
    }
    // In-place edit detection without a hash or serialized per-frame key.
    check(counts["hair.surface.groom_bind_validate"]==validations,"pose rescanned bind");
    const auto prev=entries[0].surface.rasterBindVersion;entries[0].inspectBind=true;g[0].guides[2].barycentricUV.u=.4f;
    updateGroomFrame(entries[0],m,g[0],d);check(entries[0].surface.rasterBindVersion!=prev,"guide bind edit not seen");
    std::sort(elapsed.begin(),elapsed.end());std::cout<<"pack_ms median="<<elapsed[elapsed.size()/2]<<" p95="<<elapsed.back()<<" frames="<<elapsed.size()<<" full_B="<<full<<" dynamic_B="<<dynamic<<" static_B="<<staticCount<<" key_u64="<<key.size()<<" one shared pose=PASS\n";
}
int main(int argc,char** argv){try{check(argc==3,"rest/roll");auto a=load(argv[1]),b=load(argv[2]);poseParity(a);benchmark(a,b);return 0;}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
