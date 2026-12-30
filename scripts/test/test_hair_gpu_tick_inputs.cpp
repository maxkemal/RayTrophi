#define HAIR_RASTER_GPU_USE_FIXTURE_ONLY
#include "test_hair_child_surface.cpp"
#include <bit>
#include <iomanip>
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
    check(argc==3,"input.bin shader.spv");std::ifstream f(argv[1],std::ios::binary);
    auto rd=[&](void* p,size_t n){check(bool(f.read(static_cast<char*>(p),n)),"read fixture");};
    uint32_t h[5];rd(h,20);uint32_t groups=h[0],guides=h[1],lanes=h[2],size=h[3],ranges=h[4];using V4=std::array<float,4>;
    std::vector<V4> input(size);rd(input.data(),input.size()*16);
    GPU gpu;auto buf=gpu.make(input.size()*16,input.data());Pipe pipe(gpu,argv[2],{&buf},16);
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};pi.queueFamilyIndex=gpu.fam;VkCommandPool pool{};vk(vkCreateCommandPool(gpu.dev,&pi,nullptr,&pool));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ai.commandPool=pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;VkCommandBuffer cmd{};vk(vkAllocateCommandBuffers(gpu.dev,&ai,&cmd));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};vk(vkBeginCommandBuffer(cmd,&bi));uint32_t pc[]{groups,guides,lanes,5};pipe.dispatch(cmd,pc,16,(guides+63)/64);
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);vk(vkEndCommandBuffer(cmd));VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;vk(vkQueueSubmit(gpu.queue,1,&si,VK_NULL_HANDLE));vk(vkQueueWaitIdle(gpu.queue));
    size_t mismatch=0;for(uint32_t r=0;r<ranges;++r){uint32_t z[3];rd(z,12);uint32_t off=z[0],count=z[1],kind=z[2];std::vector<V4> expect(count);rd(expect.data(),count*16);const V4* out=static_cast<V4*>(buf.p)+off;
        uint32_t bad=0;float max=0;for(uint32_t j=0;j<count;++j){for(unsigned k=0;k<4;++k){if(expect[j][k]!=out[j][k]){if(bad<3){std::cout<<"range "<<r<<" group "<<r/4<<" kind "<<kind<<" point "<<j<<" c "<<k<<" CPU "<<std::setprecision(10)<<expect[j][k]<<" GPU "<<out[j][k]<<" bits "<<std::hex<<std::bit_cast<uint32_t>(expect[j][k])<<" "<<std::bit_cast<uint32_t>(out[j][k])<<std::dec<<"\n";}++bad;max=std::max(max,std::abs(expect[j][k]-out[j][k]));}}}
        std::cout<<"range "<<r<<" kind "<<kind<<" count "<<count<<" bad "<<bad<<" max "<<max<<"\n";mismatch+=bad;
    }
    std::cout<<"TOTAL "<<mismatch<<"\n";vkDestroyCommandPool(gpu.dev,pool,nullptr);gpu.free(buf);return mismatch?1:0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}}
