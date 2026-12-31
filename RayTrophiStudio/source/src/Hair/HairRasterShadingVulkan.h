#pragma once
#include "HairRasterMaterial.h"
#include "Backend/VulkanBackend.h"
#include <unordered_map>
#include <cstring>
namespace Hair::RasterShading {
using VulkanRT::VulkanDevice;using VulkanRT::BufferHandle;
using RasterMaterial::Record;
// Hair descriptor fields already exist on the viewport. Only this private table
// owns the new buffer; it never owns or duplicates the device's light buffer.
struct State {
    BufferHandle material;
    std::vector<Record> records;
    std::vector<std::string> names;
    VkDescriptorSet boundSet=VK_NULL_HANDLE;
    VkBuffer boundMaterial=VK_NULL_HANDLE,boundLight=VK_NULL_HANDLE;
};
inline std::unordered_map<const void*,State> states;
inline void release(const void* owner,VulkanDevice& dev){
    auto it=states.find(owner);if(it==states.end())return;
    dev.destroyBuffer(it->second.material);states.erase(it);
}
// Caller has drained the viewport; material data changes only with groom edits
// or a changed visible groom list. No per-frame buffer uploads on animation.
inline bool publish(const void* owner,VulkanDevice& dev,const RasterMaterial::Request* req){
    auto& s=states[owner];const std::vector<Record> neutral{Record{}};
    const std::vector<std::string> empty;
    const auto& incoming=(req&&req->records&&!req->records->empty())?*req->records:neutral;
    const auto& incomingNames=req&&req->names?*req->names:empty;
    if(req&&req->only&&!s.material.buffer)return true; // initial geometry will publish current materials
    std::vector<Record> remapped;
    if(req&&req->only&&s.names!=incomingNames){
        // A visibility/topology edit owns the geometry roster. A concurrent
        // material edit may not replace that roster or regenerate vertices.
        remapped=s.records;
        std::unordered_map<std::string,size_t> slots;
        for(size_t i=0;i<incomingNames.size();++i)slots.emplace(incomingNames[i],i);
        for(size_t i=0;i<s.names.size()&&i<remapped.size();++i)
            if(auto it=slots.find(s.names[i]);it!=slots.end()&&it->second<incoming.size())remapped[i]=incoming[it->second];
    }
    const bool remap=req&&req->only&&s.names!=incomingNames;
    const auto& data=remap?remapped:incoming;
    const auto& names=remap?s.names:incomingNames;
    if(s.material.buffer&&data.size()==s.records.size()&&
       !std::memcmp(data.data(),s.records.data(),data.size()*sizeof(Record))){if(!remap)s.names=names;return true;}
    const size_t bytes=data.size()*sizeof(Record);
    if(!s.material.buffer||s.material.size<bytes){
        VulkanRT::BufferCreateInfo ci{};ci.size=bytes;
        ci.usage=VulkanRT::BufferUsage::STORAGE|VulkanRT::BufferUsage::TRANSFER_DST;
        ci.location=VulkanRT::MemoryLocation::GPU_ONLY;
        auto replacement=dev.createBuffer(ci);if(!replacement.buffer)return false;
        dev.destroyBuffer(s.material);s.material=replacement;s.boundMaterial=VK_NULL_HANDLE;
    }
    dev.uploadBuffer(s.material,data.data(),bytes,0);s.records=data;if(!remap)s.names=names;return true;
}
inline bool createDescriptors(VkDevice vk,VkDescriptorSetLayout& dsl,VkDescriptorPool& pool,VkDescriptorSet& set,VkPipelineLayout& layout,uint32_t pushBytes){
    if(dsl&&pool&&set&&layout)return true;
    VkDescriptorSetLayoutBinding b[2]{};
    for(uint32_t i=0;i<2;i++){b[i].binding=i;b[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;b[i].descriptorCount=1;b[i].stageFlags=VK_SHADER_STAGE_FRAGMENT_BIT;}
    VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};di.bindingCount=2;di.pBindings=b;
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,2};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};pi.maxSets=1;pi.poolSizeCount=1;pi.pPoolSizes=&ps;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorSetCount=1;ai.pSetLayouts=&dsl;
    VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_GEOMETRY_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,0,pushBytes};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};li.setLayoutCount=1;li.pSetLayouts=&dsl;li.pushConstantRangeCount=1;li.pPushConstantRanges=&range;
    if(vkCreateDescriptorSetLayout(vk,&di,nullptr,&dsl)==VK_SUCCESS&&
       vkCreateDescriptorPool(vk,&pi,nullptr,&pool)==VK_SUCCESS){
        ai.descriptorPool=pool;
        if(vkAllocateDescriptorSets(vk,&ai,&set)==VK_SUCCESS&&vkCreatePipelineLayout(vk,&li,nullptr,&layout)==VK_SUCCESS)return true;
    }
    if(layout)vkDestroyPipelineLayout(vk,layout,nullptr);
    if(pool)vkDestroyDescriptorPool(vk,pool,nullptr);
    if(dsl)vkDestroyDescriptorSetLayout(vk,dsl,nullptr);
    layout=VK_NULL_HANDLE;pool=VK_NULL_HANDLE;dsl=VK_NULL_HANDLE;set=VK_NULL_HANDLE;return false;
}
template<class Drain> bool bind(const void* owner,VulkanDevice& dev,VkDescriptorSet set,VkBuffer light,Drain drain){
    auto it=states.find(owner);if(!set||it==states.end()||!it->second.material.buffer)return false;
    auto& s=it->second;auto mat=s.material.buffer;if(!light)light=mat;
    if(s.boundSet==set&&s.boundMaterial==mat&&s.boundLight==light)return true;
    drain();
    VkDescriptorBufferInfo bi[2]{{mat,0,VK_WHOLE_SIZE},{light,0,VK_WHOLE_SIZE}};
    VkWriteDescriptorSet w[2]{};for(uint32_t i=0;i<2;i++){w[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;w[i].dstSet=set;w[i].dstBinding=i;w[i].descriptorCount=1;w[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w[i].pBufferInfo=&bi[i];}
    vkUpdateDescriptorSets(dev.getDevice(),2,w,0,nullptr);
    s.boundSet=set;s.boundMaterial=mat;s.boundLight=light;return true;
}
inline uint32_t materialCount(const void* owner){auto it=states.find(owner);return it==states.end()?0u:uint32_t(it->second.records.size());}
inline void invalidateSet(const void* owner){auto it=states.find(owner);if(it!=states.end())it->second.boundSet=VK_NULL_HANDLE;}
struct alignas(16) Push {
    float viewProj[16];
    float camera[4]; // world position, or direction toward camera for orthographic
    float ambient[4];
    float postA[4]; // exposure (incl camera), gamma, saturation, temperature
    float postB[4]; // vignette, output width/height, tonemap
    uint32_t lightCount,lightingMode,materialCount,pad;
};
static_assert(sizeof(Push)==144);
} // namespace Hair::RasterShading
