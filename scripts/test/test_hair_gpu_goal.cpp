// Native GPU guide goal shader; actual rest and rolled horse surface fixture.
#define HAIR_RASTER_GPU_USE_FIXTURE_ONLY
#include "test_hair_child_surface.cpp"
#include "../../RayTrophiStudio/source/src/Hair/HairGpuGuideGoal.h"
struct Pipe {
    GPU& g;VkDescriptorSetLayout dl{};VkPipelineLayout pl{};VkPipeline pipe{};VkDescriptorPool pool{};VkDescriptorSet set{};
    Pipe(GPU& gpu,const char* path,const std::vector<Buffer*>& b,uint32_t pushBytes):g(gpu){
        uint32_t n=uint32_t(b.size());std::vector<VkDescriptorSetLayoutBinding> bind(n);
        for(uint32_t i=0;i<n;++i)bind[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=n;li.pBindings=bind.data();vk(vkCreateDescriptorSetLayout(g.dev,&li,nullptr,&dl));
        VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT,0,pushBytes};VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pi.setLayoutCount=1;pi.pSetLayouts=&dl;pi.pushConstantRangeCount=1;pi.pPushConstantRanges=&pc;vk(vkCreatePipelineLayout(g.dev,&pi,nullptr,&pl));
        std::ifstream in(path,std::ios::binary|std::ios::ate);check(bool(in),"SPV file");auto len=size_t(in.tellg());in.seekg(0);std::vector<uint32_t> code(len/4);in.read(reinterpret_cast<char*>(code.data()),len);
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};mi.codeSize=len;mi.pCode=code.data();VkShaderModule module{};vk(vkCreateShaderModule(g.dev,&mi,nullptr,&module));
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.layout=pl;ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=module;ci.stage.pName="main";vk(vkCreateComputePipelines(g.dev,VK_NULL_HANDLE,1,&ci,nullptr,&pipe));vkDestroyShaderModule(g.dev,module,nullptr);
        VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,n};VkDescriptorPoolCreateInfo po{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};po.maxSets=1;po.poolSizeCount=1;po.pPoolSizes=&sz;vk(vkCreateDescriptorPool(g.dev,&po,nullptr,&pool));
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=pool;ai.descriptorSetCount=1;ai.pSetLayouts=&dl;vk(vkAllocateDescriptorSets(g.dev,&ai,&set));
        std::vector<VkDescriptorBufferInfo> infos(n);std::vector<VkWriteDescriptorSet> wr(n);
        for(uint32_t i=0;i<n;++i){infos[i]={b[i]->b,0,b[i]->size};wr[i]={VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};wr[i].dstSet=set;wr[i].dstBinding=i;wr[i].descriptorCount=1;wr[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;wr[i].pBufferInfo=&infos[i];}
        vkUpdateDescriptorSets(g.dev,n,wr.data(),0,nullptr);
    }
    ~Pipe(){vkDestroyDescriptorPool(g.dev,pool,nullptr);vkDestroyPipeline(g.dev,pipe,nullptr);vkDestroyPipelineLayout(g.dev,pl,nullptr);vkDestroyDescriptorSetLayout(g.dev,dl,nullptr);}
    void dispatch(VkCommandBuffer cmd,const void* pc,uint32_t bytes,uint32_t groups){vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&set,0,nullptr);vkCmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,bytes,pc);vkCmdDispatch(cmd,groups,1,1);}
};
int main(int argc,char** argv){try{
    check(argc==4,"rest.bin roll.bin goal.spv");HairGroom g;g.params.guideCount=25000;g.params.pointsPerStrand=4;g.params.length=.006f;g.guides.resize(25000);
    auto rest=load(argv[1],g),roll=load(argv[2],g);check(rest.vertices.size()==roll.vertices.size(),"vertex parity");
    const uint32_t n=25000,P=4,V=uint32_t(rest.vertices.size());Matrix4x4 x;x.setIdentity();
    struct Record{std::array<uint32_t,3> v;float u,w;Vec3 p;std::vector<Vec3> path;};
    std::vector<Record> rec;std::vector<float> lanes;
    for(uint32_t i=0;i<n;++i){Rng r(12345+i*2654435761u);float q=r.next(),u=r.next(),v=r.next();if(u+v>1){u=1-u;v=1-v;}
        auto f=std::upper_bound(rest.faces.begin(),rest.faces.end(),q,[](float q,const Face& f){return q<f.cdf;});if(f==rest.faces.end())--f;
        Vec3 raw[3],norm[3];for(int k=0;k<3;++k){raw[k]=rest.vertices[f->v[k]].rest;norm[k]=rest.vertices[f->v[k]].n;}
        Vec3 root=rest.mix(*f,&Vertex::rest,u,v),dir=unit(rest.mix(*f,&Vertex::dir,u,v)+rest.mix(*f,&Vertex::n,u,v)*.3f,Vec3(0,1,0));std::vector<Vec3> path;
        for(int k=0;k<P;++k)path.push_back(root+dir*(.002f*k));
        GpuGuideGoal::append(lanes,f->v,u,v,raw,norm,x,x,root,path,.000086f,.000024f);
        rec.push_back({f->v,u,v,root,path});
    }
    uint32_t pose=uint32_t(lanes.size()/4),out=pose+V*3;lanes.resize(size_t(out+n*P)*4);
    GPU gpu;auto buf=gpu.make(lanes.size()*4);Pipe pipe(gpu,argv[3],{&buf},24);
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pi.queueFamilyIndex=gpu.fam;VkCommandPool pool{};vk(vkCreateCommandPool(gpu.dev,&pi,nullptr,&pool));
    for(auto* s:{&rest,&roll}){for(uint32_t i=0;i<V;++i){const auto& a=s->vertices[i];auto* dst=&lanes[4*(pose+i*3)];dst[0]=a.p.x;dst[1]=a.p.y;dst[2]=a.p.z;dst[4]=a.n.x;dst[5]=a.n.y;dst[6]=a.n.z;}
        std::memcpy(buf.p,lanes.data(),lanes.size()*4);
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;VkCommandBuffer cmd{};vk(vkAllocateCommandBuffers(gpu.dev,&ai,&cmd));VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};vk(vkBeginCommandBuffer(cmd,&bi));uint32_t pc[]{n,P,0,pose,out,V};pipe.dispatch(cmd,pc,24,(n+63)/64);
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
        vk(vkEndCommandBuffer(cmd));VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;vk(vkQueueSubmit(gpu.queue,1,&si,VK_NULL_HANDLE));vk(vkQueueWaitIdle(gpu.queue));vkFreeCommandBuffers(gpu.dev,pool,1,&cmd);
        double worst=0,rootError=0,radius=0;const float* data=static_cast<float*>(buf.p)+out*4;
        for(uint32_t i=0;i<n;++i){auto& a=rec[i];Face f{};f.v=a.v;auto u=a.u,v=a.w;Vec3 raw[3],pos[3];for(int k=0;k<3;++k){raw[k]=rest.vertices[f.v[k]].rest;pos[k]=s->vertices[f.v[k]].p;}
            Vec3 N0=unit(rest.mix(f,&Vertex::n,u,v),Vec3(0,1,0)),T0=tangent(raw[1]-raw[0],N0),B0=Vec3::cross(N0,T0).normalize();T0=Vec3::cross(B0,N0).normalize();
            Vec3 N1=unit(s->mix(f,&Vertex::n,u,v),N0),T1=tangent(pos[1]-pos[0],N1),B1=Vec3::cross(N1,T1).normalize(),root=s->mix(f,&Vertex::p,u,v);
            auto e=[](Vec3 a,Vec3 b,Vec3 t,Vec3 z){return GuideFrame::Edges2{Vec3::dot(a,t),Vec3::dot(a,z),Vec3::dot(b,t),Vec3::dot(b,z)};};float cs,sn;
            if(GuideFrame::twist(e(raw[1]-raw[0],raw[2]-raw[0],T0,B0),e(pos[1]-pos[0],pos[2]-pos[0],T1,B1),cs,sn)){T1=unit(T1*cs+B1*sn,T1);B1=unit(Vec3::cross(N1,T1),B1);}
            Vec3 prev{},rawPrev{};for(uint32_t k=0;k<P;++k){Vec3 d=a.path[k]-a.p;Vec3 raw=root+T1*Vec3::dot(T0,d)+B1*Vec3::dot(B0,d)+N1*Vec3::dot(N0,d);
                if(k){float len=(raw-rawPrev).length(),l=(raw-prev).length();prev=prev+(l>1e-6f?(raw-prev)/l:N1)*len;}else prev=raw;rawPrev=raw;
                const auto* p=data+4*(i*P+k);float er=(Vec3(p[0],p[1],p[2])-prev).length();check(std::isfinite(er),"finite");worst=std::max(worst,double(er));if(!k)rootError=std::max(rootError,double(er));float t=float(k)/(P-1);radius=std::max(radius,double(std::abs(p[3]-(.000086f*(1-t)+.000024f*t))));
            }
        }
        std::cout<<"guides "<<n<<" points "<<n*P<<" max-mm "<<worst*1000<<" root-mm "<<rootError*1000<<" radius-mm "<<radius*1000<<"\n";check(worst<.00003&&rootError<.00003&&radius<1e-7,"goal parity");
    }
    vkDestroyCommandPool(gpu.dev,pool,nullptr);gpu.free(buf);std::cout<<"PASS native static goal on actual rest/roll surface\n";return 0;
}catch(const std::exception& ex){std::cerr<<ex.what()<<"\n";return 1;}}
