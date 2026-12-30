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
        const size_t gb=b.lanes.size()*4,cb=b.colors.size()*4,bytes=b.vertexCount*32,bind=b.bindCount*64;
        check(gb<=lim.maxStorageBufferRange&&cb<=lim.maxStorageBufferRange&&bind<=lim.maxStorageBufferRange,"input descriptors");
        stage[0]=g.make(gb,b.lanes.data());stage[1]=g.make(cb,b.colors.data());buffers[0]=local(gb);buffers[3]=local(cb);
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
        check(b.lanes.size()*4==buffers[0].size&&b.colors.size()*4==buffers[3].size&&b.vertexCount*32==buffers[1].size,"size changed");
        std::memcpy(stage[0].p,b.lanes.data(),buffers[0].size);std::memcpy(stage[1].p,b.colors.data(),buffers[3].size);
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=cmdPool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;VkCommandBuffer cmd{};vk(vkAllocateCommandBuffers(g.dev,&ai,&cmd));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};vk(vkBeginCommandBuffer(cmd,&bi));
        VkBufferCopy c0{0,0,buffers[0].size},c1{0,0,buffers[3].size};vkCmdCopyBuffer(cmd,stage[0].b,buffers[0].b,1,&c0);vkCmdCopyBuffer(cmd,stage[1].b,buffers[3].b,1,&c1);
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
static Batch pack(HairGroom& g,Surface& s){Batch b;check(b.append(g,s,g.params.interpolatedPerGuide,54325,.2f,.1f,.05f),"batch append");return b;}
static GPU::Result rt(GPU& gpu,const Batch& b,const char* shader){
    auto p=b.jobs[0].pc;GPU::Push push;std::memcpy(&push,&p,sizeof(p));push.K=1;push.B=1;push.groom=0;push.base=0;push.avg=1.f;
    return gpu.run(b.lanes,b.colors,push,shader);
}
static void parity(GPU& gpu,const Batch& b,const Surface& surf,const HairGroom& groom,Raster& r,const char* before,const char* after,bool reuse){
    auto a=rt(gpu,b,before),c=rt(gpu,b,after);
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
int main(int argc,char**argv){try{
    check(argc==7,"usage old.spv new.spv raster.spv rest.bin roll.bin cached.spv");
    GPU gpu; HairGroom rest,roll;setup(rest,512,8);setup(roll,512,8);Surface s=load(argv[4],rest),t=load(argv[5],roll);auto a=pack(rest,s),b=pack(roll,t);check(a.bindKey==b.bindKey,"fixture bind identity");
    {
      Raster r(gpu,a,argv[3],argv[6],true);parity(gpu,a,s,rest,r,argv[1],argv[2],false);parity(gpu,b,t,roll,r,argv[1],argv[2],true);
      std::vector<float> warm(r.data(),r.data()+b.vertexCount*8);r.run(b,false);float maxWarm=0;size_t diff=0;
      for(size_t i=0;i<warm.size();++i){maxWarm=std::max(maxWarm,std::abs(warm[i]-r.data()[i]));if(std::memcmp(&warm[i],r.data()+i,4))++diff;}
      std::cout<<"warm-cold floats-different="<<diff<<" max-lane-diff="<<maxWarm<<"\n";
      check(diff==0,"warm child binding differs");
      for(auto& v:t.vertices)v.len=0.f;auto bare=pack(roll,t);check(bare.bindKey!=b.bindKey,"bare map invalidation");
      r.run(bare,false);for(size_t i=0;i<bare.vertexCount;++i)check(r.data()[i*8]==0&&r.data()[i*8+1]==0&&r.data()[i*8+2]==0,"bare child not degenerate");
    }
    {
      HairGroom coat;setup(coat,25000,39);Surface full=load(argv[4],coat);Batch large=pack(coat,full);
      HairGroom longG;setup(longG,2432,45,16);Surface longSurf=load(argv[4],longG);
      for(auto& h:longG.guides){Vec3 root=h.points[0].position,tip=h.points.back().position;h.points.resize(16);for(unsigned j=0;j<16;++j){float u=float(j)/15;h.points[j]={root+(tip-root)*(u*15),.0001f,u};}}
      check(large.append(longG,longSurf,45,54326,.2f,.1f,.05f),"large long");
      Raster r(gpu,large,argv[3],argv[6],false);
      std::cout<<"full count="<<large.bindCount<<" vertices="<<large.vertexCount<<" guides+surface-color B="<<(large.lanes.size()+large.colors.size())*4<<" alloc B="<<r.allocated<<" chunks="<<r.chunks.size()<<" cold-ms="<<r.run(large,false)<<std::flush;
      for(int i=0;i<3;++i)std::cout<<" warm-ms="<<r.run(large,true)<<std::flush;std::cout<<"\n";
    }
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
