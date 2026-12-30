// RT child surface split payload: actual rest/roll fixture, both ping-pong regions.
#define HAIR_RASTER_GPU_USE_FIXTURE_ONLY
#include "test_hair_child_surface.cpp"
#include "../../RayTrophiStudio/source/src/Hair/HairRasterGpu.h"
int main(int argc,char** argv){try{
 check(argc==4,"shader rest.bin roll.bin");GPU gpu;
 for(int pose=2;pose<=3;++pose){HairGroom g;g.params.guideCount=512;g.params.interpolatedPerGuide=8;g.params.pointsPerStrand=4;g.params.length=.008f;g.params.lengthVariation=.1f;g.params.childRadius=.01f;g.params.clumpiness=.3f;g.params.frizz=.005f;g.params.useMeshMap=true;g.guides.resize(512);g.transform.setIdentity();Surface s=load(argv[pose],g);
    std::vector<float> legacy;for(auto& h:g.guides)for(auto& p:h.points)legacy.insert(legacy.end(),{p.position.x,p.position.y,p.position.z,p.radius});s.append(legacy,g);
    Hair::RasterGpu::Batch batch;check(batch.append(g,s,8,54325,.2f,.1f,.05f),"batch");check(batch.finalizeRt(),"relative finalize");std::vector<float> data=batch.lanes;data.resize(batch.fullFloats());
    for(const auto& b:batch.blocks)std::memcpy(data.data()+batch.lanes.size()+b.floatOffset,b.lanes->data(),b.lanes->size()*4);
    GPU::Push push{};for(int i=0;i<4;++i)push.mat[i*5]=1;push.gc=512;push.kids=8;push.P=4;push.K=1;push.B=1;push.avg=1;push.radius=-1-g.params.childRadius;push.clump=g.params.clumpiness;push.frizz=g.params.frizz;push.seed=54325;
    auto ref=gpu.run(legacy,batch.colors,push,argv[1]);push.B|=0x80000000u;
    for(unsigned base:{0u,31u}){auto rebased=data;rebased.insert(rebased.begin(),size_t(base)*4,0.f);push.go=base;auto out=gpu.run(rebased,batch.colors,push,argv[1]);
        check(out.segs.size()==ref.segs.size()&&out.aabb.size()==ref.aabb.size(),"size parity");size_t mismatch=0;
        for(size_t i=0;i<ref.segs.size();++i)mismatch+=std::memcmp(&out.segs[i],&ref.segs[i],sizeof(GPU::Seg))!=0;
        for(size_t i=0;i<ref.aabb.size();++i)mismatch+=std::memcmp(&out.aabb[i],&ref.aabb[i],4)!=0;
        std::cout<<"pose "<<pose<<" base "<<base<<" segments "<<ref.segs.size()<<" mismatch "<<mismatch<<" legacy bytes "<<legacy.size()*4<<" split bytes "<<data.size()*4<<"\n";
        check(mismatch==0,"RT split exact output");}
 }return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
