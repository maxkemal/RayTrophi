// Native Vulkan parity of RT root binding, including rebase and stale epoch.
#define HAIR_RASTER_GPU_USE_FIXTURE_ONLY
#include "test_hair_child_surface.cpp"
#include "../../RayTrophiStudio/source/src/Hair/HairRasterGpu.h"
static void equal(const GPU::Result& a,const GPU::Result& b){
    check(a.segs.size()==b.segs.size()&&a.aabb.size()==b.aabb.size(),"size");
    if(std::memcmp(a.segs.data(),b.segs.data(),a.segs.size()*sizeof(GPU::Seg))){
        size_t n=0;double max=0;for(size_t k=0;k<a.segs.size();++k)if(std::memcmp(&a.segs[k],&b.segs[k],sizeof(GPU::Seg))){
            ++n;for(int j=0;j<16;++j){float x,y;std::memcpy(&x,reinterpret_cast<const char*>(&a.segs[k])+j*4,4);std::memcpy(&y,reinterpret_cast<const char*>(&b.segs[k])+j*4,4);max=std::max(max,double(std::abs(x-y)));}}
        std::cerr<<"segment mismatch "<<n<<" / "<<a.segs.size()<<" max control diff "<<max<<std::endl;throw std::runtime_error("segment exact");}
    check(!std::memcmp(a.aabb.data(),b.aabb.data(),a.aabb.size()*4),"AABB exact");
}
int main(int argc,char** argv){try{
    check(argc==5,"baseline.spv cached.spv rest.bin roll.bin");GPU gpu;
    constexpr uint32_t N=512*8,offset=37;
    auto cache=gpu.make(size_t(offset+N*2)*64);std::memset(cache.p,0,cache.size);
    for(int pose=3;pose<=4;++pose){
        HairGroom g;g.params.guideCount=512;g.params.interpolatedPerGuide=8;
        g.params.pointsPerStrand=4;g.params.length=.008f;g.params.lengthVariation=.1f;
        g.params.childRadius=.01f;g.params.clumpiness=.3f;g.params.frizz=.005f;
        g.params.useMeshMap=true;g.guides.resize(512);g.transform.setIdentity();Surface s=load(argv[pose],g);
        Hair::RasterGpu::Batch b;check(b.append(g,s,8,54325,.2f,.1f,.05f),"batch");check(b.finalizeRt(),"finalize");
        std::vector<float> data=b.lanes;data.resize(b.fullFloats());
        for(const auto& x:b.blocks)std::memcpy(data.data()+b.lanes.size()+x.floatOffset,x.lanes->data(),x.lanes->size()*4);
        GPU::Push p{};for(int i=0;i<4;++i)p.mat[i*5]=1;
        p.gc=512;p.kids=8;p.P=4;p.K=1;p.B=0x80000001u;p.avg=1;p.radius=-1-g.params.childRadius;
        p.clump=g.params.clumpiness;p.frizz=g.params.frizz;p.seed=54325;
        for(unsigned group=0;group<2;++group){
            const uint32_t at=offset+group*N;
            p.seed=54325+group*17+uint32_t(pose-3)*101;
            const auto ref=gpu.run(data,b.colors,p,argv[1]);
            auto disabled=gpu.run(data,b.colors,p,argv[2]);std::cout<<"disabled "<<pose<<"/"<<group<<std::endl;equal(ref,disabled);
            const uint32_t epoch=uint32_t(pose-2);
            std::memcpy(data.data()+p.gc*p.P*4+7,&epoch,4);
            p.B|=0x40000000u|(at<<1);
            auto cold=gpu.run(data,b.colors,p,argv[2],&cache);std::cout<<"cold "<<pose<<"/"<<group<<std::endl;equal(ref,cold);
            auto* bytes=static_cast<unsigned char*>(cache.p);
            std::vector<unsigned char> saved(bytes+at*64,bytes+(at+N)*64);
            // Cached epoch sits in guides.w (byte 44) and is written even for rejected roots.
            for(uint32_t i=0;i<N;++i){uint32_t v;std::memcpy(&v,bytes+(at+i)*64+44,4);check(v==epoch,"epoch not published");}
            auto warm=gpu.run(data,b.colors,p,argv[2],&cache);std::cout<<"warm "<<pose<<"/"<<group<<std::endl;equal(ref,warm);
            check(!std::memcmp(saved.data(),bytes+at*64,saved.size()),"warm record modified");
            // Change actual current-pose lanes, never bind vertices or KD nodes.
            // Cached roots must follow the pose while the immutable record stays exact.
            auto moved=data;
            for(size_t q=0;q<size_t(p.gc)*p.P;++q)moved[q*4]+=.02f;
            const auto bits=[](float f){uint32_t u;std::memcpy(&u,&f,4);return u;};
            const uint32_t h=p.gc*p.P,vb=h+bits(moved[h*4+1]);
            const size_t posed=size_t(vb+bits(moved[vb*4+2]))*4;
            check(posed+s.vertices.size()*12<=b.lanes.size(),"posed surface lanes");
            for(size_t q=0;q<s.vertices.size();++q)moved[posed+q*12]+=.02f;
            auto movedCached=gpu.run(moved,b.colors,p,argv[2],&cache);
            auto prevFlags=p.B;p.B=0x80000001u;
            auto movedRef=gpu.run(moved,b.colors,p,argv[1]);equal(movedCached,movedRef);
            check(std::memcmp(ref.segs.data(),movedCached.segs.data(),ref.segs.size()*sizeof(GPU::Seg))!=0,"pose must change");
            check(!std::memcmp(saved.data(),bytes+at*64,saved.size()),"pose changed bind record");p.B=prevFlags;
            // Ping-pong guide-offset rebase: identical geometry with different buffer base.
            auto rebased=data;rebased.insert(rebased.begin(),31*4,0.f);p.go=31;
            auto ping=gpu.run(rebased,b.colors,p,argv[2],&cache);p.B=0x80000001u;
            auto pingRef=gpu.run(rebased,b.colors,p,argv[1]);equal(ping,pingRef);
            p.go=0;
            std::cout<<"pose "<<pose-3<<" group "<<group<<" epoch "<<epoch<<" segments "<<ref.segs.size()<<" exact, cold/warm ms "<<cold.dispatch_ms<<"/"<<warm.dispatch_ms<<"\n";
        }
    }
    auto* bytes=static_cast<unsigned char*>(cache.p);for(size_t i=0;i<offset*64;++i)check(bytes[i]==0,"prefix overwritten");
    gpu.free(cache);return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
