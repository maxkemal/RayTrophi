// Standalone production SPIR-V, real cinematic rest/roll fixture, own VkDevice.
#define HAIR_RASTER_GPU_USE_FIXTURE_ONLY
#include "test_hair_child_surface.cpp"
#include "../../RayTrophiStudio/source/src/Hair/HairRasterGpuVulkan.h"
using namespace Hair::RasterGpu;
struct Raster {
    GPU& g; Buffer buffers[4],stage[2]; VkDescriptorSetLayout layout{};VkPipelineLayout pipeLayout{};
    VkPipeline pipeline{},cachedPipeline{};VkDescriptorPool pool{};std::vector<VkDescriptorSet> sets;std::vector<Chunk> chunks;
    VkCommandPool cmdPool{};bool detailed;size_t allocated=0;
    Buffer local(size_t bytes){
        Buffer b{};b.size=bytes;VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};ci.size=bytes;ci.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT|VK_BUFFER_USAGE_VERTEX_BUFFER_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;vk(vkCreateBuffer(g.dev,&ci,nullptr,&b.b));
        VkMemoryRequirements req;vkGetBufferMemoryRequirements(g.dev,b.b,&req);uint32_t i=0;
        for(;i<g.mem.memoryTypeCount;++i)if((req.memoryTypeBits&(1u<<i))&&(g.mem.memoryTypes[i].propertyFlags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))break;
        check(i<g.mem.memoryTypeCount,"device local");VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ma.allocationSize=req.size;ma.memoryTypeIndex=i;
        vk(vkAllocateMemory(g.dev,&ma,nullptr,&b.m));vk(vkBindBufferMemory(g.dev,b.b,b.m,0));return b;
    }
    Raster(GPU& gpu,const Batch& b,const char* shader,const char* cached,bool read):g(gpu),detailed(read){
        VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(g.phys,&props);
        auto& lim=props.limits;check(partition(b,lim,chunks),"partition");
        const size_t gb=b.fullFloats()*4,cb=b.colors.size()*4,bytes=b.vertexCount*32,bind=b.bindCount*64;
        check(gb<=lim.maxStorageBufferRange&&cb<=lim.maxStorageBufferRange&&bind<=lim.maxStorageBufferRange,"input descriptors");
        stage[0]=g.make(gb);stage[1]=g.make(cb,b.colors.data());buffers[0]=local(gb);buffers[3]=local(cb);
        buffers[1]=read?g.make(bytes):local(bytes);buffers[2]=local(std::max<size_t>(64,bind));
        allocated=gb+cb+bytes+std::max<size_t>(64,bind);
        VkDescriptorSetLayoutBinding bindings[4]{};
        for(int i=0;i<4;++i)bindings[i]={uint32_t(i),VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=4;li.pBindings=bindings;vk(vkCreateDescriptorSetLayout(g.dev,&li,nullptr,&layout));
        VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push)};VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pl.setLayoutCount=1;pl.pSetLayouts=&layout;pl.pushConstantRangeCount=1;pl.pPushConstantRanges=&pr;vk(vkCreatePipelineLayout(g.dev,&pl,nullptr,&pipeLayout));
        auto createPipe=[&](const char* file,VkPipeline& pipe){
        std::ifstream in(file,std::ios::binary|std::ios::ate);check(bool(in),"raster shader missing");auto n=size_t(in.tellg());in.seekg(0);std::vector<uint32_t> code(n/4);in.read(reinterpret_cast<char*>(code.data()),n);
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};sm.codeSize=n;sm.pCode=code.data();VkShaderModule mod{};vk(vkCreateShaderModule(g.dev,&sm,nullptr,&mod));
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};cp.layout=pipeLayout;cp.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};cp.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;cp.stage.module=mod;cp.stage.pName="main";vk(vkCreateComputePipelines(g.dev,VK_NULL_HANDLE,1,&cp,nullptr,&pipe));vkDestroyShaderModule(g.dev,mod,nullptr);
        };createPipe(shader,pipeline);createPipe(cached,cachedPipeline);
        const uint32_t N=uint32_t(chunks.size());VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,4*N};VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pi.maxSets=N;pi.poolSizeCount=1;pi.pPoolSizes=&ps;vk(vkCreateDescriptorPool(g.dev,&pi,nullptr,&pool));
        sets.resize(N);std::vector<VkDescriptorSetLayout> layouts(N,layout);VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=pool;ai.descriptorSetCount=N;ai.pSetLayouts=layouts.data();vk(vkAllocateDescriptorSets(g.dev,&ai,sets.data()));
        for(unsigned i=0;i<N;++i){VkDescriptorBufferInfo info[4]{};VkWriteDescriptorSet wr[4]{};
            for(unsigned j=0;j<4;++j){info[j]={buffers[j].b,j==1?chunks[i].offset:0,j==1?chunks[i].range:buffers[j].size};
                wr[j]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};wr[j].dstSet=sets[i];wr[j].dstBinding=j;wr[j].descriptorCount=1;wr[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[j].pBufferInfo=&info[j];}
            vkUpdateDescriptorSets(g.dev,4,wr,0,nullptr);}
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cpi.queueFamilyIndex=g.fam;vk(vkCreateCommandPool(g.dev,&cpi,nullptr,&cmdPool));
    }
    ~Raster(){vkDestroyCommandPool(g.dev,cmdPool,nullptr);vkDestroyDescriptorPool(g.dev,pool,nullptr);vkDestroyPipeline(g.dev,pipeline,nullptr);vkDestroyPipeline(g.dev,cachedPipeline,nullptr);vkDestroyPipelineLayout(g.dev,pipeLayout,nullptr);vkDestroyDescriptorSetLayout(g.dev,layout,nullptr);
        for(auto& b:stage)g.free(b);
        for(auto& b:buffers){if(b.p)g.free(b);else{vkDestroyBuffer(g.dev,b.b,nullptr);vkFreeMemory(g.dev,b.m,nullptr);}}}
    double run(const Batch& b,bool reuse) {
        check(b.fullFloats()*4==buffers[0].size&&b.colors.size()*4==buffers[3].size&&b.vertexCount*32==buffers[1].size,"size changed");
        std::memcpy(stage[0].p,b.lanes.data(),b.lanes.size()*4);
        if(!reuse)for(const auto& block:b.blocks)if(!block.lanes->empty())std::memcpy(static_cast<float*>(stage[0].p)+b.lanes.size()+block.floatOffset,block.lanes->data(),block.lanes->size()*4);std::memcpy(stage[1].p,b.colors.data(),buffers[3].size);
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=cmdPool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;VkCommandBuffer cmd{};vk(vkAllocateCommandBuffers(g.dev,&ai,&cmd));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};vk(vkBeginCommandBuffer(cmd,&bi));
        VkBufferCopy c0{0,0,reuse?b.lanes.size()*4:buffers[0].size},c1{0,0,buffers[3].size};vkCmdCopyBuffer(cmd,stage[0].b,buffers[0].b,1,&c0);vkCmdCopyBuffer(cmd,stage[1].b,buffers[3].b,1,&c1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&mb,0,nullptr,0,nullptr);
        for(unsigned i=0;i<chunks.size();++i){auto pc=chunks[i].push;if(reuse)pc.useBSpline|=0x80000000u;
            vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,reuse?cachedPipeline:pipeline);
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeLayout,0,1,&sets[i],0,nullptr);vkCmdPushConstants(cmd,pipeLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push),&pc);vkCmdDispatch(cmd,(pc.Kmax+63u)/64u,1,1);
            mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&mb,0,nullptr,0,nullptr);
        }
        mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;mb.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&mb,0,nullptr,0,nullptr);
        vk(vkEndCommandBuffer(cmd));VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};VkFence fence{};vk(vkCreateFence(g.dev,&fi,nullptr,&fence));VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;
        auto start=std::chrono::steady_clock::now();vk(vkQueueSubmit(g.queue,1,&si,fence));vk(vkWaitForFences(g.dev,1,&fence,VK_TRUE,UINT64_MAX));
        auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        vkDestroyFence(g.dev,fence,nullptr);vkFreeCommandBuffers(g.dev,cmdPool,1,&cmd);return ms;
    }
    const float* data()const{return static_cast<const float*>(buffers[1].p);}
};
static void setup(HairGroom& g,uint32_t n,uint32_t kids,uint32_t points=4){
    g.params.guideCount=n;g.params.interpolatedPerGuide=kids;g.params.pointsPerStrand=points;g.params.length=.008f;g.params.lengthVariation=.1f;g.params.childRadius=.01f;g.params.clumpiness=.3f;g.params.frizz=.005f;g.params.rootRadius=.0001f;g.guides.resize(n);g.transform.setIdentity();
    g.material.tint=.20f;g.material.tintColor={.6f,.4f,.2f};
}
static void attachSurface(Surface& s,uint64_t bind,uint64_t mesh,const std::shared_ptr<const std::vector<float>>& staticV={},const std::shared_ptr<const std::vector<float>>& staticF={}){
    s.rasterBindVersion=bind;s.rasterMeshVersion=mesh;
    s.rasterStaticVertices=staticV?staticV:staticVertexLanes(s.vertices.read());
    s.rasterFaceNodes=staticF?staticF:s.staticFaceNodeLanes();
    s.rasterPoseVertices=std::make_shared<std::vector<Vertex>>(s.vertices.read());s.rasterUseMap=true;
}
static Batch pack(HairGroom& g,Surface& s){Batch b;check(b.append(g,s,g.params.interpolatedPerGuide,54325,.2f,.1f,.05f),"batch append");check(b.finalize(),"finalize");return b;}
static GPU::Result rt(GPU& gpu,const Batch& b,const Surface& surf,const HairGroom& groom,const char* shader){
    auto p=b.jobs[0].pc;GPU::Push push;std::memcpy(&push,&p,sizeof(p));push.go=0;push.K=1;push.B=1;push.groom=0;push.base=0;push.avg=1.f;
    std::vector<float> original;for(const auto& g:groom.guides)for(const auto& pt:g.points)original.insert(original.end(),{pt.position.x,pt.position.y,pt.position.z,pt.radius});
    surf.append(original,groom);return gpu.run(original,b.colors,push,shader);
}
static void parity(GPU& gpu,const Batch& b,const Surface& surf,const HairGroom& groom,Raster& r,const char* before,const char* after,bool reuse){
    auto a=rt(gpu,b,surf,groom,before),c=rt(gpu,b,surf,groom,after);
    check(a.aabb.size()==c.aabb.size()&&!std::memcmp(a.aabb.data(),c.aabb.data(),a.aabb.size()*sizeof(float)),"RT AABB changed");
    size_t bitdiff=0;double maxRT=0;
    for(size_t i=0;i<a.segs.size();++i){auto& x=a.segs[i];auto& y=c.segs[i];if(std::memcmp(&x,&y,sizeof(x)))++bitdiff;
        check(x.color==y.color&&x.id==y.id&&x.groom==y.groom&&x.mat==y.mat,"RT ID changed");
        for(unsigned k=0;k<4;++k)for(unsigned j=0;j<4;++j)maxRT=std::max(maxRT,double(std::abs(x.cp[k][j]-y.cp[k][j])));
    }
    const double ms=r.run(b,reuse);
    double maxCp=0,maxColor=0,maxRoot=0,maxRasterRT=0;size_t rejected=0;
    auto data=r.data();auto& job=b.jobs[0];size_t P=job.pc.pointsPerStrand;
    for(size_t i=0;i<job.count;++i){HairStrand cpu;generate(cpu,groom,surf,uint32_t(i/job.pc.childrenPerGuide),uint32_t(i%job.pc.childrenPerGuide),job.pc.childBaseSeed);
        if(cpu.points.empty()){++rejected;continue;}
        uint32_t packed=c.segs[i*(P+1)].color;
        Vec3 expected=packed?Vec3(float(packed&255u),float((packed>>8u)&255u),float((packed>>16u)&255u))/255.f:Vec3(.2f,.1f,.05f);
        if(packed)expected=expected*.8f+groom.material.tintColor*.2f;
        const float* stream=data+i*(P-1)*16;
        for(size_t k=0;k<P;++k){const float* v=stream+(k?16*(k-1)+8:0);auto& cp=c.segs[i*(P+1)+k].cp[2];
            Vec3 got{v[0],v[1],v[2]};auto& cpuPoint=cpu.points[k].position;
            const double d=(got-cpuPoint).length();maxCp=std::max(maxCp,d);if(!k)maxRoot=std::max(maxRoot,d);
            for(int j=0;j<3;++j)maxColor=std::max(maxColor,double(std::abs(v[5+j]-expected[j])));
            // End-clamped RT spans can duplicate endpoints; compare shared CP against CPU
            maxRasterRT=std::max(maxRasterRT,double((got-Vec3(cp[0],cp[1],cp[2])).length()));
        }
    }
    std::cout<<"reuse="<<reuse<<" N="<<job.count<<" RT-record-bitdiff="<<bitdiff<<" RT-max-CP-mm="<<maxRT*1000<<" raster-CPU-max-mm="<<maxCp*1000<<" raster-RT-max-mm="<<maxRasterRT*1000<<" root-mm="<<maxRoot*1000<<" RGB-max="<<maxColor<<" rejects="<<rejected<<" raster-fence-ms="<<ms<<"\n";
    check(maxRT<1e-8&&maxCp<=.0003&&maxRasterRT<=.0003&&maxRoot<=.0003&&maxColor<1e-5,"parity");
}
// RF material-independent vertex stream proof; production compute, real device.
static void physicalMaterial(GPU& gpu,HairGroom& g,Surface& surf,const char* rtShader,const char* raster,const char* cached){
    Batch physical;physical.physicalShading=true;
    auto A=Hair::RasterMaterial::transmittance(g.material);
    for(unsigned j=0;j<2;++j)check(physical.append(g,surf,g.params.interpolatedPerGuide,54325,A.x,A.y,A.z),"physical append");
    check(physical.finalize()&&physical.materials.size()==2,"physical table");
    auto old=rt(gpu,physical,surf,g,rtShader);
    Raster draw(gpu,physical,raster,cached,true);draw.run(physical,false);
    const uint32_t P=g.params.pointsPerStrand,N=physical.jobs[0].count;
    size_t rejected=0,coatCount=0,checked=0;double maxRandom=0;
    for(uint32_t mi=0;mi<2;++mi)for(uint32_t i=0;i<N;++i){
        auto* verts=draw.data()+(size_t(mi)*N+i)*(P-1u)*16u;
        auto& seg=old.segs[size_t(i)*(P+1u)];uint32_t packed=seg.color;
        if(verts[0]==0.f&&verts[1]==0.f&&verts[2]==0.f&&verts[8]==0.f&&verts[9]==0.f&&verts[10]==0.f){++rejected;continue;}
        bool has=(packed&0xff000000u)!=0u;if(has)++coatCount;
        uint32_t id=(mi<<20u)+i;
        float r1=Hair::RasterMaterial::random(id*1973u),r2=Hair::RasterMaterial::random(id*9277u+83492791u);
        for(unsigned k=0;k<P;++k){
            const auto* v=verts+(k?16*(k-1)+8:0);
            check(uint32_t(v[3])==uint32_t(Hair::RasterMaterial::encode(mi,float(k)/float(P-1),has)),"groom/along/coat code");
            check(uint32_t(v[5])==(packed&0xffffffu),"raw coat RGB24");
            maxRandom=std::max(maxRandom,double(std::max(std::abs(v[6]-r1),std::abs(v[7]-r2))));
            ++checked;
        }
    }
    check(checked>1000&&coatCount>0&&maxRandom<1e-7,"raw pigment parity");
    std::vector<float> cold(draw.data(),draw.data()+physical.vertexCount*8);
    draw.run(physical,true);check(!std::memcmp(cold.data(),draw.data(),cold.size()*4),"raw cached parity");
    for(uint32_t index:{0u,1u,4095u,8191u})for(bool coat:{false,true})for(uint32_t u:{0u,1u,511u,1023u}){
        uint32_t code=uint32_t(Hair::RasterMaterial::encode(index,float(u)/1023.f,coat));
        check(code/2048u==index&&((code&1024u)!=0)==coat&&(code&1023u)==u,"numeric float ABI");
    }
    std::cout<<"physical raw vertices checked="<<checked<<" coat strands="<<coatCount<<" rejects="<<rejected<<" random max="<<maxRandom<<" cached exact, 32B vertex, 144B/groom PASS\n";
}
int main(int argc,char**argv){try{
    check(argc==7||argc==8,"usage old.spv new.spv raster.spv rest.bin roll.bin cached.spv [--physical-only]");
    GPU gpu; HairGroom rest,roll;setup(rest,512,8);setup(roll,512,8);Surface s=load(argv[4],rest),t=load(argv[5],roll);attachSurface(s,nextRasterVersion(),nextRasterVersion());attachSurface(t,s.rasterBindVersion,s.rasterMeshVersion,s.rasterStaticVertices,s.rasterFaceNodes);
    if(argc==8){check(std::string(argv[7])=="--physical-only","option");physicalMaterial(gpu,rest,s,argv[2],argv[3],argv[6]);return 0;}
    auto a=pack(rest,s),b=pack(roll,t);check(a.layoutKey==b.layoutKey,"fixture bind identity");
    {
      Raster r(gpu,a,argv[3],argv[6],true);parity(gpu,a,s,rest,r,argv[1],argv[2],false);parity(gpu,b,t,roll,r,argv[1],argv[2],true);
      std::vector<float> warm(r.data(),r.data()+b.vertexCount*8);r.run(b,false);float maxWarm=0;size_t diff=0;
      for(size_t i=0;i<warm.size();++i){maxWarm=std::max(maxWarm,std::abs(warm[i]-r.data()[i]));if(std::memcmp(&warm[i],r.data()+i,4))++diff;}
      std::cout<<"warm-cold floats-different="<<diff<<" max-lane-diff="<<maxWarm<<"\n";
      check(diff==0,"warm child binding differs");
      for(auto& v:t.vertices)v.len=0.f;attachSurface(t,nextRasterVersion(),nextRasterVersion());auto bare=pack(roll,t);check(bare.layoutKey!=b.layoutKey,"bare map invalidation");
      r.run(bare,false);for(size_t i=0;i<bare.vertexCount;++i)check(r.data()[i*8]==0&&r.data()[i*8+1]==0&&r.data()[i*8+2]==0,"bare child not degenerate");
    }
    {
      // Long dynamic-style P16 control curves, no mesh map, using the *same*
      // map-capable immutable skin payload as another groom. The shared GPU
      // layout must mask length/direction/color exactly like CPU/RT mapless.
      HairGroom gr,gt;setup(gr,512,8,16);setup(gt,512,8,16);
      auto sr=load(argv[4],gr),st=load(argv[5],gt);
      auto mappedR=std::make_shared<std::vector<Vertex>>(sr.vertices.read());
      auto mappedT=std::make_shared<std::vector<Vertex>>(st.vertices.read());
      auto prepare=[](HairGroom& g,Surface& s){
          g.params.useMeshMap=false;g.params.length=.4f;
          for(auto& h:g.guides){Vec3 root=h.points[0].position,tip=h.points.back().position;h.points.resize(16);h.baseLength=.06f;
              for(unsigned j=0;j<16;++j){float u=float(j)/15;h.points[j]={root+(tip-root)*(u*15),.0001f*(1-.8f*u),u};}}
          for(auto& v:s.vertices){v.len=-1.f;v.hasDir=v.hasColor=false;v.dir=v.color=Vec3{};}
          s.allFaces=s.faces;s.buildSampling(g);
      };
      prepare(gr,sr);prepare(gt,st);
      attachSurface(sr,nextRasterVersion(),s.rasterMeshVersion,s.rasterStaticVertices);sr.rasterPoseVertices=mappedR;sr.rasterUseMap=false;
      attachSurface(st,sr.rasterBindVersion,sr.rasterMeshVersion,sr.rasterStaticVertices,sr.rasterFaceNodes);st.rasterPoseVertices=mappedT;st.rasterUseMap=false;
      auto br=pack(gr,sr),bt=pack(gt,st);check(br.layoutKey==bt.layoutKey,"mapless same bind");
      Raster r(gpu,br,argv[3],argv[6],true);
      std::cout<<"mapless P16 shared semantic input\n";
      parity(gpu,br,sr,gr,r,argv[1],argv[2],false);parity(gpu,bt,st,gt,r,argv[1],argv[2],true);
      std::vector<float> warm(r.data(),r.data()+bt.vertexCount*8);r.run(bt,false);
      check(!std::memcmp(warm.data(),r.data(),warm.size()*4),"mapless cached mismatch");
    }
    {
      HairGroom coat;setup(coat,25000,39);Surface full=load(argv[4],coat);attachSurface(full,nextRasterVersion(),nextRasterVersion());Batch large;check(large.append(coat,full,39,54325,.2f,.1f,.05f),"large coat");
      HairGroom longG;setup(longG,2432,45,16);Surface longSurf=load(argv[4],longG);
      for(auto& h:longG.guides){Vec3 root=h.points[0].position,tip=h.points.back().position;h.points.resize(16);for(unsigned j=0;j<16;++j){float u=float(j)/15;h.points[j]={root+(tip-root)*(u*15),.0001f,u};}}
      attachSurface(longSurf,nextRasterVersion(),full.rasterMeshVersion,full.rasterStaticVertices);
      longSurf.rasterPoseVertices=full.rasterPoseVertices;
      check(large.append(longG,longSurf,45,54326,.2f,.1f,.05f),"large long");check(large.finalize(),"large finalize");
      Raster r(gpu,large,argv[3],argv[6],false);
      std::cout<<"full count="<<large.bindCount<<" vertices="<<large.vertexCount<<" guides+surface-color B="<<(large.fullFloats()+large.colors.size())*4<<" dynamic B="<<(large.lanes.size()+large.colors.size())*4<<" alloc B="<<r.allocated<<" chunks="<<r.chunks.size()<<" cold-ms="<<r.run(large,false)<<std::flush;
      for(int i=0;i<3;++i)std::cout<<" warm-ms="<<r.run(large,true)<<std::flush;std::cout<<"\n";
    }
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
