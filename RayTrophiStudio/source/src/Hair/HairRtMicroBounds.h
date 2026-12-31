#pragma once
// Private compute pass, one compact AABB stream for only the selected ranges.
// Uses the existing segment SSBO. No changes to shared descriptors/RTX payload.
#include "HairRtBlasSplit.h"
namespace Hair::RtMicroBounds {
using namespace VulkanRT;
using RtBlasSplit::State;
inline void clearStorage(VulkanDevice& d,State& s){
    if(s.microBuffer.buffer)d.destroyBuffer(s.microBuffer);
    s.microBuffer={};s.microSource={};s.microSegmentBinding=VK_NULL_HANDLE;s.microAabbBinding=VK_NULL_HANDLE;
}
inline void release(VulkanDevice& d,State& s){
    VkDevice vk=d.getDevice();clearStorage(d,s);
    if(s.microPipeline)vkDestroyPipeline(vk,s.microPipeline,nullptr);
    if(s.microPipelineLayout)vkDestroyPipelineLayout(vk,s.microPipelineLayout,nullptr);
    if(s.microPool)vkDestroyDescriptorPool(vk,s.microPool,nullptr);
    if(s.microLayout)vkDestroyDescriptorSetLayout(vk,s.microLayout,nullptr);
    s.microPipeline=VK_NULL_HANDLE;s.microPipelineLayout=VK_NULL_HANDLE;
    s.microPool=VK_NULL_HANDLE;s.microLayout=VK_NULL_HANDLE;s.microSet=VK_NULL_HANDLE;
}
inline bool init(VulkanDevice& d,State& s,const std::vector<uint32_t>& code){
    if(s.microPipeline)return true;if(code.empty())return false;
    const VkDevice vk=d.getDevice();
    VkDescriptorSetLayoutBinding bindings[3]{};
    for(uint32_t i=0;i<3;++i){bindings[i].binding=i;bindings[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;bindings[i].descriptorCount=1;bindings[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};dl.bindingCount=3;dl.pBindings=bindings;
    if(vkCreateDescriptorSetLayout(vk,&dl,nullptr,&s.microLayout)!=VK_SUCCESS){release(d,s);return false;}
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dp.maxSets=1;dp.poolSizeCount=1;dp.pPoolSizes=&ps;
    if(vkCreateDescriptorPool(vk,&dp,nullptr,&s.microPool)!=VK_SUCCESS){release(d,s);return false;}
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};da.descriptorPool=s.microPool;da.descriptorSetCount=1;da.pSetLayouts=&s.microLayout;
    if(vkAllocateDescriptorSets(vk,&da,&s.microSet)!=VK_SUCCESS){release(d,s);return false;}
    VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT,0,12};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pl.setLayoutCount=1;pl.pSetLayouts=&s.microLayout;pl.pushConstantRangeCount=1;pl.pPushConstantRanges=&pc;
    if(vkCreatePipelineLayout(vk,&pl,nullptr,&s.microPipelineLayout)!=VK_SUCCESS){release(d,s);return false;}
    VkShaderModule module=VK_NULL_HANDLE;VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};sm.codeSize=code.size()*4;sm.pCode=code.data();
    if(vkCreateShaderModule(vk,&sm,nullptr,&module)!=VK_SUCCESS){release(d,s);return false;}
    VkComputePipelineCreateInfo pi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};pi.layout=s.microPipelineLayout;pi.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;pi.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;pi.stage.module=module;pi.stage.pName="main";
    const VkResult result=vkCreateComputePipelines(vk,VK_NULL_HANDLE,1,&pi,nullptr,&s.microPipeline);
    vkDestroyShaderModule(vk,module,nullptr);
    if(result!=VK_SUCCESS){release(d,s);return false;}return true;
}
inline uint64_t required(const std::vector<RtBlasSplit::Range>& ranges){
    uint64_t n=0;for(auto r:ranges)if(r.micro)n=(std::max)(n,uint64_t(r.microBase)+uint64_t(2)*r.count);return n*sizeof(VkAabbPositionsKHR);
}
inline bool prepare(VulkanDevice& d,State& s,const BufferHandle& segments,const BufferHandle& original,uint64_t bytes){
    if(!bytes)return true;if(!s.microPipeline||!segments.buffer||!original.buffer)return false;
    VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(d.getPhysicalDevice(),&props);
    if(bytes>props.limits.maxStorageBufferRange||segments.size>props.limits.maxStorageBufferRange||original.size>props.limits.maxStorageBufferRange)return false;
    bool grow=s.microBuffer.size<bytes;
    if(grow||s.microSegmentBinding!=segments.buffer||s.microAabbBinding!=original.buffer)d.waitIdle();
    if(grow){
        BufferCreateInfo ci{};ci.size=bytes;ci.usage=BufferUsage::STORAGE|BufferUsage::ACCELERATION;ci.location=MemoryLocation::GPU_ONLY;
        auto next=d.createBuffer(ci);if(!next.buffer)return false;
        if(s.microBuffer.buffer)d.destroyBuffer(s.microBuffer);s.microBuffer=next;
    }
    if(grow||s.microSegmentBinding!=segments.buffer||s.microAabbBinding!=original.buffer){
        VkDescriptorBufferInfo bi[3]{{segments.buffer,0,VK_WHOLE_SIZE},{s.microBuffer.buffer,0,VK_WHOLE_SIZE},{original.buffer,0,VK_WHOLE_SIZE}};
        VkWriteDescriptorSet w[3]{};
        for(uint32_t i=0;i<3;++i){w[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;w[i].dstSet=s.microSet;w[i].dstBinding=i;w[i].descriptorCount=1;w[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w[i].pBufferInfo=&bi[i];}
        vkUpdateDescriptorSets(d.getDevice(),3,w,0,nullptr);s.microSegmentBinding=segments.buffer;s.microAabbBinding=original.buffer;
    }
    return true;
}
inline void record(VkCommandBuffer cmd,const State& s,const std::vector<RtBlasSplit::Range>& ranges){
    if(!required(ranges))return;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};mb.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;mb.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&mb,0,nullptr,0,nullptr);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.microPipeline);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.microPipelineLayout,0,1,&s.microSet,0,nullptr);
    for(auto r:ranges)if(r.micro){uint32_t pc[3]{r.base,r.count,r.microBase};vkCmdPushConstants(cmd,s.microPipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),pc);vkCmdDispatch(cmd,(r.count+127)/128,1,1);}
}
}
