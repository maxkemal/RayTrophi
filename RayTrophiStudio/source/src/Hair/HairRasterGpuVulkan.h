#pragma once
// Raster-owned GPU expansion. Existing adapter mutex and viewport drain are
// held by the only caller. Never use a VkBuffer from the separate RT adapter.
#include "HairRasterGpu.h"
#include "PerfProfile.h"
#include <fstream>
#include <filesystem>
#include <unordered_map>
#include <mutex>
namespace Hair::RasterGpu {
using VulkanRT::VulkanDevice;using VulkanRT::BufferHandle;using VulkanRT::BufferUsage;
using VulkanRT::MemoryLocation;using VulkanRT::BufferCreateInfo;
struct GatherState {
    VkDescriptorSetLayout layout=VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout=VK_NULL_HANDLE;
    VkPipeline pipeline=VK_NULL_HANDLE,goalPipeline=VK_NULL_HANDLE;
    VkDescriptorPool pool=VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets;
};
struct State {
    GatherState gather;
    VkDescriptorSetLayout layout=VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout=VK_NULL_HANDLE;
    VkPipeline pipeline=VK_NULL_HANDLE,cachedPipeline=VK_NULL_HANDLE;
    VkDescriptorPool pool=VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets;
    BufferHandle guides,colors,binds;       // device-local: read at random by every child
    BufferHandle guideStage,colorStage;     // host-written once per frame, copied once
    VkBuffer output=VK_NULL_HANDLE; // borrowed, adapter owns vertex buffer
    std::vector<uint64_t> key;
    bool valid=false;
};
inline std::mutex resourceMutex;
inline std::unordered_map<const void*,State> states;
inline void destroyGather(VkDevice vk,GatherState& g){
    if(g.pool)vkDestroyDescriptorPool(vk,g.pool,nullptr);
    if(g.pipeline)vkDestroyPipeline(vk,g.pipeline,nullptr);
    if(g.goalPipeline)vkDestroyPipeline(vk,g.goalPipeline,nullptr);
    if(g.pipeLayout)vkDestroyPipelineLayout(vk,g.pipeLayout,nullptr);
    if(g.layout)vkDestroyDescriptorSetLayout(vk,g.layout,nullptr);g={};
}
inline void destroy(VulkanDevice& dev,State& s){
    auto vk=dev.getDevice();destroyGather(vk,s.gather);
    dev.destroyBuffer(s.guides);dev.destroyBuffer(s.colors);dev.destroyBuffer(s.guideStage);dev.destroyBuffer(s.colorStage);dev.destroyBuffer(s.binds);
    if(s.pool)vkDestroyDescriptorPool(vk,s.pool,nullptr);
    if(s.pipeline)vkDestroyPipeline(vk,s.pipeline,nullptr);
    if(s.cachedPipeline)vkDestroyPipeline(vk,s.cachedPipeline,nullptr);
    if(s.pipeLayout)vkDestroyPipelineLayout(vk,s.pipeLayout,nullptr);
    if(s.layout)vkDestroyDescriptorSetLayout(vk,s.layout,nullptr);
    s={};
}
inline void release(const void* owner,VulkanDevice& dev){
    GpuPhysics::releaseDevice(dev);
    std::lock_guard lock(resourceMutex);
    auto it=states.find(owner);if(it==states.end())return;
    destroy(dev,it->second);states.erase(it);
}
inline std::vector<uint32_t> readCode(const char* name){
    for(const auto* dir:{"shaders","source/shaders","../shaders"}){
        std::ifstream f(std::filesystem::path(dir)/name,std::ios::binary|std::ios::ate);
        if(!f)continue;const auto bytes=f.tellg();if(bytes<=0||bytes%4!=0)continue;
        std::vector<uint32_t> code(size_t(bytes)/4);f.seekg(0);f.read(reinterpret_cast<char*>(code.data()),bytes);
        if(f&&code[0]==0x07230203u)return code;
    }
    return {};
}
inline bool initialize(VulkanDevice& dev,State& s){
    if(s.pipeline&&s.cachedPipeline)return true;
    const auto cold=readCode("hair_raster_expand.spv"),warm=readCode("hair_raster_expand_cached.spv");
    if(cold.empty()||warm.empty())return false;auto vk=dev.getDevice();
    VkDescriptorSetLayoutBinding b[4]{};
    for(unsigned i=0;i<4;++i)b[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=4;li.pBindings=b;
    if(vkCreateDescriptorSetLayout(vk,&li,nullptr,&s.layout)!=VK_SUCCESS)return false;
    VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push)};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount=1;pi.pSetLayouts=&s.layout;pi.pushConstantRangeCount=1;pi.pPushConstantRanges=&pc;
    if(vkCreatePipelineLayout(vk,&pi,nullptr,&s.pipeLayout)!=VK_SUCCESS)return false;
    auto make=[&](const std::vector<uint32_t>& code,VkPipeline& pipe){
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};mi.codeSize=code.size()*4;mi.pCode=code.data();
    VkShaderModule module=VK_NULL_HANDLE;if(vkCreateShaderModule(vk,&mi,nullptr,&module)!=VK_SUCCESS)return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=module;ci.stage.pName="main";ci.layout=s.pipeLayout;
    const auto result=vkCreateComputePipelines(vk,VK_NULL_HANDLE,1,&ci,nullptr,&pipe);vkDestroyShaderModule(vk,module,nullptr);
    return result==VK_SUCCESS;
    };
    return make(cold,s.pipeline)&&make(warm,s.cachedPipeline);
}
inline bool prepareGather(VulkanDevice& dev,GatherState& g,size_t wanted){
    auto vk=dev.getDevice();
    if(!g.pipeline){
        const auto code=readCode("hair_skin_gather.spv");if(code.empty())return false;
        VkDescriptorSetLayoutBinding b[6]{};for(uint32_t i=0;i<6;++i)b[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=6;li.pBindings=b;
        if(vkCreateDescriptorSetLayout(vk,&li,nullptr,&g.layout)!=VK_SUCCESS)return false;
        VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(GatherPush)};
        VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pi.setLayoutCount=1;pi.pSetLayouts=&g.layout;pi.pushConstantRangeCount=1;pi.pPushConstantRanges=&pc;
        if(vkCreatePipelineLayout(vk,&pi,nullptr,&g.pipeLayout)!=VK_SUCCESS){destroyGather(vk,g);return false;}
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};mi.codeSize=code.size()*4;mi.pCode=code.data();VkShaderModule module=VK_NULL_HANDLE;
        if(vkCreateShaderModule(vk,&mi,nullptr,&module)!=VK_SUCCESS){destroyGather(vk,g);return false;}
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=module;ci.stage.pName="main";ci.layout=g.pipeLayout;
        const auto res=vkCreateComputePipelines(vk,VK_NULL_HANDLE,1,&ci,nullptr,&g.pipeline);vkDestroyShaderModule(vk,module,nullptr);
        if(res!=VK_SUCCESS){destroyGather(vk,g);return false;}
    }
    if(g.sets.size()>=wanted)return true;
    if(g.pool)vkDestroyDescriptorPool(vk,g.pool,nullptr);g.pool=VK_NULL_HANDLE;g.sets.clear();
    const uint32_t n=uint32_t(std::max(size_t(4),wanted));VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,n*6};
    VkDescriptorPoolCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};ci.maxSets=n;ci.poolSizeCount=1;ci.pPoolSizes=&sz;
    if(vkCreateDescriptorPool(vk,&ci,nullptr,&g.pool)!=VK_SUCCESS)return false;
    std::vector<VkDescriptorSetLayout> layouts(n,g.layout);g.sets.resize(n);
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=g.pool;ai.descriptorSetCount=n;ai.pSetLayouts=layouts.data();
    if(vkAllocateDescriptorSets(vk,&ai,g.sets.data())!=VK_SUCCESS){g.sets.clear();return false;}return true;
}
inline bool prepareGoal(VulkanDevice& dev,GatherState& g){
    if(g.goalPipeline)return true;const auto code=readCode("hair_guide_goal.spv");if(code.empty())return false;
    auto vk=dev.getDevice();VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};mi.codeSize=code.size()*4;mi.pCode=code.data();VkShaderModule module=VK_NULL_HANDLE;
    if(vkCreateShaderModule(vk,&mi,nullptr,&module)!=VK_SUCCESS)return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=module;ci.stage.pName="main";ci.layout=g.pipeLayout;
    auto res=vkCreateComputePipelines(vk,VK_NULL_HANDLE,1,&ci,nullptr,&g.goalPipeline);vkDestroyShaderModule(vk,module,nullptr);return res==VK_SUCCESS;
}
inline bool ensure(VulkanDevice& d,BufferHandle& b,uint64_t bytes,BufferUsage usage,MemoryLocation mem){
    if(b.buffer&&b.size>=bytes)return true;
    d.destroyBuffer(b);BufferCreateInfo ci{};ci.size=bytes;ci.usage=usage;ci.location=mem;
    b=d.createBuffer(ci);return b.buffer!=VK_NULL_HANDLE;
}
inline bool writeHost(VulkanDevice& d,const BufferHandle& b,const void* data,size_t bytes){
    void* mapped=nullptr;if(!bytes||vkMapMemory(d.getDevice(),b.memory,0,VK_WHOLE_SIZE,0,&mapped)!=VK_SUCCESS)return false;
    std::memcpy(mapped,data,bytes);VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};mr.memory=b.memory;mr.offset=0;mr.size=VK_WHOLE_SIZE;
    auto result=vkFlushMappedMemoryRanges(d.getDevice(),1,&mr);vkUnmapMemory(d.getDevice(),b.memory);return result==VK_SUCCESS;
}
struct Chunk {Push push;VkDeviceSize offset,range;};
inline bool partition(const Batch& batch,const VkPhysicalDeviceLimits& lim,std::vector<Chunk>& result){
    const uint64_t align=std::max<uint64_t>(1,lim.minStorageBufferOffsetAlignment);
    uint64_t offset=0;
    for(const auto& g:batch.jobs){
        const uint64_t stride=uint64_t(g.pc.pointsPerStrand-1)*64;
        for(uint64_t i=0;i<g.count;){
            const uint64_t aligned=offset-offset%align,lead=offset-aligned;
            if(lead%64||lead>=lim.maxStorageBufferRange)return false;
            const uint64_t n=std::min({uint64_t(g.count)-i,(lim.maxStorageBufferRange-lead)/stride,uint64_t(lim.maxComputeWorkGroupCount[0])*64});
            if(!n)return false;
            Push pc=g.pc;pc.groomIndex=uint32_t(i);pc.Kmax=uint32_t(n);pc.segmentBase=uint32_t(lead/64);
            result.push_back({pc,aligned,lead+n*stride});offset+=n*stride;i+=n;
        }
    }
    return offset==batch.vertexCount*32;
}
inline bool sets(VulkanDevice& d,State& s,size_t wanted){
    if(s.sets.size()>=wanted)return true;
    auto vk=d.getDevice();if(s.pool)vkDestroyDescriptorPool(vk,s.pool,nullptr);
    s.pool=VK_NULL_HANDLE;s.sets.clear();uint32_t cap=uint32_t(std::max(size_t(8),wanted));
    VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,cap*4};
    VkDescriptorPoolCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};ci.maxSets=cap;ci.poolSizeCount=1;ci.pPoolSizes=&sz;
    if(vkCreateDescriptorPool(vk,&ci,nullptr,&s.pool)!=VK_SUCCESS)return false;
    s.sets.resize(cap);std::vector<VkDescriptorSetLayout> layouts(cap,s.layout);
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=s.pool;ai.descriptorSetCount=cap;ai.pSetLayouts=layouts.data();
    if(vkAllocateDescriptorSets(vk,&ai,s.sets.data())!=VK_SUCCESS){s.sets.clear();return false;}
    return true;
}
inline bool expand(const void* owner,VulkanDevice& dev,const Batch& b,BufferHandle& output,uint32_t& vertexCount){
    RTPERF_FRAME_SCOPE("render.hair.raster_gpu");
    if(!b.vertexCount){release(owner,dev);dev.destroyBuffer(output);vertexCount=0;return true;}
    if(!dev.supportsGraphicsQueue())return false;
    VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(dev.getPhysicalDevice(),&props);
    const auto& lim=props.limits;
    const uint64_t guideBytes=b.fullFloats()*4ull,dynamicBytes=b.lanes.size()*4ull,colorBytes=b.colors.size()*4ull,
        bindBytes=std::max(64ull,b.bindCount*64ull),outBytes=b.vertexCount*32;
    if(!b.finalized)return false;
    if(std::max({guideBytes,colorBytes,bindBytes})>lim.maxStorageBufferRange||lim.maxPushConstantsSize<sizeof(Push))return false;
    std::vector<Chunk> chunks;if(!partition(b,lim,chunks)||chunks.empty())return false;
    std::lock_guard lock(resourceMutex);auto& s=states[owner];
    if(!initialize(dev,s)){destroy(dev,s);return false;}
    const bool reuse=s.valid&&s.key==b.layoutKey&&s.binds.buffer&&s.binds.size>=bindBytes&&s.guides.buffer&&s.guides.size>=guideBytes;
    s.valid=false;
    if(!b.gathers.empty()){
        const auto* hf=RasterPoseHandoff::active;
        if(!hf||hf->device!=dev.getDevice()||hf->adapter!=owner||lim.maxPerStageDescriptorStorageBuffers<6||!prepareGather(dev,s.gather,b.gathers.size()))return false;
        for(const auto& g:b.gathers)for(auto info:{g.source.posed,g.source.baseNormals,g.source.boneIDs,g.source.boneWeights,g.source.palette})
            if(!info.buffer||info.range>lim.maxStorageBufferRange)return false;
    }
    if(!b.goals.empty()&&(b.gathers.empty()||!prepareGoal(dev,s.gather)))return false;
    constexpr auto storage=BufferUsage::STORAGE;
    // Never let the shader read host memory: a million children each fetch guides
    // and skin vertices, so those reads would all cross PCIe.
    if(!ensure(dev,s.guideStage,guideBytes,BufferUsage::TRANSFER_SRC,MemoryLocation::CPU_TO_GPU)||
       !ensure(dev,s.colorStage,colorBytes,BufferUsage::TRANSFER_SRC,MemoryLocation::CPU_TO_GPU)||
       !ensure(dev,s.guides,guideBytes,storage|BufferUsage::TRANSFER_DST|BufferUsage::TRANSFER_SRC,MemoryLocation::GPU_ONLY)||
       !ensure(dev,s.colors,colorBytes,storage|BufferUsage::TRANSFER_DST,MemoryLocation::GPU_ONLY)||
       !ensure(dev,s.binds,bindBytes,storage,MemoryLocation::GPU_ONLY)||!sets(dev,s,chunks.size()))return false;
    if(output.buffer!=s.output){dev.destroyBuffer(output);s.output=VK_NULL_HANDLE;}
    if(!ensure(dev,output,outBytes,storage|BufferUsage::VERTEX|BufferUsage::TRANSFER_DST,MemoryLocation::GPU_ONLY))return false;
    s.output=output.buffer;
    std::vector<VkBufferCopy> guideCopies;uint64_t cursor=0;
    std::vector<std::pair<uint64_t,uint64_t>> holes;
    for(const auto& g:b.goals){uint64_t from=uint64_t(g.pc.outBase)*16;holes.emplace_back(from,from+uint64_t(g.pc.count)*g.pc.P*16);}
    for(const auto& c:b.physics){if(c.source.device!=dev.getDevice())return false;holes.emplace_back(c.offset,c.offset+c.source.size);}
    std::sort(holes.begin(),holes.end());for(auto [from,end]:holes){if(from>cursor)guideCopies.push_back({cursor,cursor,from-cursor});cursor=end;}
    if(dynamicBytes>cursor)guideCopies.push_back({cursor,cursor,dynamicBytes-cursor});
    if(!reuse&&guideBytes>dynamicBytes)guideCopies.push_back({dynamicBytes,dynamicBytes,guideBytes-dynamicBytes});
    {
        RTPERF_FRAME_SCOPE("render.hair.raster_gpu_guide_transfer");
        void* mapped=nullptr;
        if(vkMapMemory(dev.getDevice(),s.guideStage.memory,0,VK_WHOLE_SIZE,0,&mapped)!=VK_SUCCESS)return false;
        float* dst=static_cast<float*>(mapped);
        for(const auto& c:guideCopies)if(c.srcOffset<dynamicBytes)std::memcpy(dst+c.srcOffset/4,b.lanes.data()+c.srcOffset/4,size_t(c.size));
        if(!reuse)for(const auto& block:b.blocks)if(!block.lanes->empty())
            std::memcpy(dst+b.lanes.size()+block.floatOffset,block.lanes->data(),block.lanes->size()*4);
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};range.memory=s.guideStage.memory;range.size=VK_WHOLE_SIZE;
        const auto result=vkFlushMappedMemoryRanges(dev.getDevice(),1,&range);vkUnmapMemory(dev.getDevice(),s.guideStage.memory);
        if(result!=VK_SUCCESS||!writeHost(dev,s.colorStage,b.colors.data(),size_t(colorBytes)))return false;
    }
    auto vk=dev.getDevice();VkCommandBuffer cmd=dev.beginSingleTimeCommands();if(!cmd)return false;
    // Queue submission makes the host writes visible to the copy. Bind cache
    // reads also depend on the previous frame's shader writes.
    const VkBufferCopy colorCopy{0,0,colorBytes};
    if(!guideCopies.empty())vkCmdCopyBuffer(cmd,s.guideStage.buffer,s.guides.buffer,uint32_t(guideCopies.size()),guideCopies.data());
    vkCmdCopyBuffer(cmd,s.colorStage.buffer,s.colors.buffer,1,&colorCopy);
    if(!b.physics.empty()){
        RTPERF_FRAME_SCOPE("render.hair.raster_gpu_physics_copy");
        VkMemoryBarrier read{VK_STRUCTURE_TYPE_MEMORY_BARRIER};read.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;read.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&read,0,nullptr,0,nullptr);
        for(const auto& c:b.physics){VkBufferCopy copy{c.source.offset,c.offset,c.source.size};vkCmdCopyBuffer(cmd,c.source.buffer,s.guides.buffer,1,&copy);}
    }
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    before.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&before,0,nullptr,0,nullptr);
    if(!b.gathers.empty()){
        RTPERF_FRAME_SCOPE("render.hair.raster_gpu_skin_gather");
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.gather.pipeline);
        for(size_t j=0;j<b.gathers.size();++j){
            const auto& g=b.gathers[j];
            VkDescriptorBufferInfo infos[6]={{s.guides.buffer,0,guideBytes},g.source.posed,g.source.baseNormals,g.source.boneIDs,g.source.boneWeights,g.source.palette};
            VkWriteDescriptorSet ws[6]{};
            for(uint32_t i=0;i<6;++i){ws[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;ws[i].dstSet=s.gather.sets[j];ws[i].dstBinding=i;ws[i].descriptorCount=1;ws[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;ws[i].pBufferInfo=&infos[i];}
            vkUpdateDescriptorSets(vk,6,ws,0,nullptr);
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.gather.pipeLayout,0,1,&s.gather.sets[j],0,nullptr);
            vkCmdPushConstants(cmd,s.gather.pipeLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(GatherPush),&g.pc);
            vkCmdDispatch(cmd,(g.pc.count+127u)/128u,1,1);
        }
        VkMemoryBarrier gathered{VK_STRUCTURE_TYPE_MEMORY_BARRIER};gathered.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;gathered.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&gathered,0,nullptr,0,nullptr);
    }
    if(!b.goals.empty()){
        RTPERF_FRAME_SCOPE("render.hair.raster_gpu_guide_goal");
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.gather.goalPipeline);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.gather.pipeLayout,0,1,&s.gather.sets[0],0,nullptr);
        for(const auto& g:b.goals){vkCmdPushConstants(cmd,s.gather.pipeLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(GoalPush),&g.pc);vkCmdDispatch(cmd,(g.pc.count+63u)/64u,1,1);}
        VkMemoryBarrier goal{VK_STRUCTURE_TYPE_MEMORY_BARRIER};goal.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;goal.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&goal,0,nullptr,0,nullptr);
    }
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,reuse?s.cachedPipeline:s.pipeline);
    for(size_t i=0;i<chunks.size();++i){
        auto& c=chunks[i];
        VkDescriptorBufferInfo infos[4]={{s.guides.buffer,0,guideBytes},{output.buffer,c.offset,c.range},{s.binds.buffer,0,bindBytes},{s.colors.buffer,0,colorBytes}};
        VkWriteDescriptorSet ws[4]{};
        for(uint32_t j=0;j<4;++j){ws[j].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;ws[j].dstSet=s.sets[i];ws[j].dstBinding=j;ws[j].descriptorCount=1;ws[j].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;ws[j].pBufferInfo=&infos[j];}
        vkUpdateDescriptorSets(vk,4,ws,0,nullptr);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.pipeLayout,0,1,&s.sets[i],0,nullptr);
        if(reuse)c.push.useBSpline|=0x80000000u;
        vkCmdPushConstants(cmd,s.pipeLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push),&c.push);
        vkCmdDispatch(cmd,uint32_t((uint64_t(c.push.Kmax)+63u)/64u),1,1);
        if(i+1<chunks.size()){
            VkMemoryBarrier inter{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            inter.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
            inter.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&inter,0,nullptr,0,nullptr);
        }
    }
    // Explicit optional diagnostic only: actual GPU gathered values, source
    // corner positions, map/header and matrices. Never read back in production.
    static thread_local unsigned verified=0;
    const char* verifyPath=std::getenv("RAYTROPHI_HAIR_GATHER_VERIFY");
    BufferHandle verifyBuffer;const GatherJob* verifyJob=nullptr;
    constexpr uint64_t verifyHeader=48*4,verifyStride=24*4;
    if(verifyPath&&verified<2&&!b.gathers.empty()&&!b.gathers.front().verify.empty()){
        verifyJob=&b.gathers.front();BufferCreateInfo ci{};ci.size=verifyHeader+verifyStride*verifyJob->verify.size();ci.usage=BufferUsage::TRANSFER_DST;ci.location=MemoryLocation::GPU_TO_CPU;
        verifyBuffer=dev.createBuffer(ci);
        if(verifyBuffer.buffer){
            VkMemoryBarrier vb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};vb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;vb.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&vb,0,nullptr,0,nullptr);
            auto copy=[&](VkBuffer src,uint64_t from,uint64_t to,uint64_t n){VkBufferCopy c{from,to,n};vkCmdCopyBuffer(cmd,src,verifyBuffer.buffer,1,&c);};
            copy(s.guides.buffer,uint64_t(verifyJob->pc.transformBase)*16,0,128);
            const auto& gj=b.jobs.front();copy(s.guides.buffer,uint64_t(gj.pc.guideOffset+gj.pc.guideCount*gj.pc.pointsPerStrand)*16,128,48);
            for(size_t i=0;i<verifyJob->verify.size();++i){
                uint32_t v=verifyJob->verify[i].first;const float mapIndex=(*b.blocks[verifyJob->mapBlock].lanes)[size_t(v)*8];const uint32_t corner=mapIndex>=0&&mapIndex<float(verifyJob->source.corners)?uint32_t(mapIndex):UINT32_MAX;uint64_t to=verifyHeader+i*verifyStride;
                copy(s.guides.buffer,uint64_t(verifyJob->pc.outBase+v*3u)*16,to,48);
                copy(s.guides.buffer,uint64_t(verifyJob->pc.mapBase+v*2u)*16,to+48,32);
                if(corner<verifyJob->source.corners)copy(verifyJob->source.posed.buffer,uint64_t(corner)*12,to+80,12);
            }
        }else verifyJob=nullptr;
    }
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};after.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;after.dstAccessMask=VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_VERTEX_INPUT_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&after,0,nullptr,0,nullptr);
    // One queue submission fence, no device-wide idle. Old raster path also
    // waited for one submission while transferring every expanded vertex.
    {RTPERF_FRAME_SCOPE("render.hair.raster_gpu_dispatch");
     RTPERF_FRAME_SCOPE(reuse?"render.hair.raster_gpu_warm":"render.hair.raster_gpu_cold");
     if(!dev.endSingleTimeCommands(cmd)){if(verifyBuffer.buffer)dev.destroyBuffer(verifyBuffer);return false;}}
    for(const auto& c:b.physics)if(c.source.owner)c.source.owner->consumed();
    if(verifyJob&&verifyBuffer.buffer){
        std::vector<float> data(size_t(verifyHeader+verifyStride*verifyJob->verify.size())/4);
        dev.downloadBuffer(verifyBuffer,data.data(),data.size()*4);dev.destroyBuffer(verifyBuffer);
        std::ofstream log(verifyPath,std::ios::app);log<<"gather "<<verified++<<" reuse "<<reuse<<" count/map/xf/out/bones "<<verifyJob->pc.count<<" "<<verifyJob->pc.mapBase<<" "<<verifyJob->pc.transformBase<<" "<<verifyJob->pc.outBase<<" "<<verifyJob->pc.boneCount<<"\nxf GPU:";
        for(int i=0;i<32;++i)log<<" "<<data[i];log<<"\nheader (bits and floats):";
        for(int i=32;i<44;++i){uint32_t u;std::memcpy(&u,&data[i],4);log<<" "<<u<<"/"<<data[i];}log<<"\n";
        for(size_t i=0;i<verifyJob->verify.size();++i){auto [v,cpu]=verifyJob->verify[i];const auto* a=data.data()+verifyHeader/4+i*verifyStride/4;const float corner=a[12];
            log<<v<<" CPU "<<cpu.x<<","<<cpu.y<<","<<cpu.z<<" GPU "<<a[0]<<","<<a[1]<<","<<a[2]<<" corner "<<corner<<" src "<<a[20]<<","<<a[21]<<","<<a[22]<<" mapDir "<<a[13]<<","<<a[14]<<","<<a[15]<<"\n";}
    }
    static thread_local unsigned goalVerified=0;
    if(const auto* path=std::getenv("RAYTROPHI_HAIR_GOAL_VERIFY");path&&goalVerified<2&&!b.goals.empty()){
        for(const auto& g:b.goals)if(!g.verify.empty()){
            std::vector<float> data(g.verify.size()*4);dev.downloadBuffer(s.guides,data.data(),data.size()*4,uint64_t(g.pc.outBase)*16);
            double worst=0;for(size_t i=0;i<g.verify.size();++i){Vec3 p(data[i*4],data[i*4+1],data[i*4+2]);worst=std::max(worst,double((p-g.verify[i]).length())*1000.);}
            std::ofstream log(path,std::ios::app);log<<"goal "<<goalVerified++<<" count "<<g.pc.count<<" samples "<<g.verify.size()<<" max_mm "<<worst<<"\n";
        }
    }
    if(!reuse)s.key=b.layoutKey;s.valid=true;vertexCount=uint32_t(b.vertexCount);return true;
}
inline bool handle(const void* owner,VulkanDevice& dev,BufferHandle& output,uint32_t& count){
    if(!pending||pending->owner!=owner){release(owner,dev);return false;}
    const auto started=std::chrono::steady_clock::now();
    pending->uploaded=expand(owner,dev,*pending->data,output,count);
    if(!pending->uploaded)rtperf::recordFast("render.hair.raster_gpu_fallback",
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count());
    return true;
}
} // namespace Hair::RasterGpu
