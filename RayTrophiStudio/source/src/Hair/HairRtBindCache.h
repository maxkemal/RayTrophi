#pragma once
// Private RT-only immutable root records. A nonzero epoch is published in
// each GPU record by the invocation that actually sampled it, never by the CPU.
#include "HairRtPhysicsUpload.h"
namespace Hair::RtBindCache {
constexpr uint32_t Enabled=0x40000000u, OffsetLimit=0x20000000u;
constexpr uint64_t RecordBytes=64, CapacityLimit=128ull*1024*1024;
struct State {
    VulkanRT::BufferHandle buffer{};
    VkBuffer bound=VK_NULL_HANDLE;
    std::vector<uint64_t> key;
    uint32_t epoch=0;
    uint64_t rejectedSize=0;
    bool initialized=false, enabled=false, shaderAvailable=false;
};
inline auto& states(){static auto* s=new std::unordered_map<VkDevice,std::shared_ptr<State>>;return *s;}
inline auto& mutex(){static auto* m=new std::mutex;return *m;}
inline auto state(VkDevice d){
    std::lock_guard lock(mutex());auto& p=states()[d];if(!p)p=std::make_shared<State>();return p;
}
inline void release(VulkanRT::VulkanDevice& device,VkDevice d){
    std::shared_ptr<State> s;
    {std::lock_guard lock(mutex());auto it=states().find(d);if(it==states().end())return;s=it->second;states().erase(it);}
    if(s->buffer.buffer)device.destroyBuffer(s->buffer);
}
// Project retirement drops the storage, but the private shader pipeline survives.
inline void clearStorage(VulkanRT::VulkanDevice& device,VkDevice d){
    auto s=state(d);const bool available=s->shaderAvailable;
    if(s->buffer.buffer)device.destroyBuffer(s->buffer);
    *s=State{};s->shaderAvailable=available;
}
inline uint64_t requested(const State& s){
    const auto* b=RtPhysicsUpload::split;
    if(!s.shaderAvailable||!b||!b->bindCount||b->bindCount>=OffsetLimit||
       b->bindCount>CapacityLimit/RecordBytes||std::getenv("RAYTROPHI_HAIR_RT_BIND_CACHE_OFF"))return RecordBytes;
    const uint64_t bytes=b->bindCount*RecordBytes;
    return s.rejectedSize==bytes?RecordBytes:bytes;
}
inline bool ensure(VulkanRT::VulkanDevice& device,State& s,uint64_t want){
    s.enabled=false;
    if(s.buffer.size<want){
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(device.getPhysicalDevice(),&props);
        VulkanRT::BufferHandle next{};
        auto allocate=[&](uint64_t n){
            VulkanRT::BufferCreateInfo ci;ci.size=n;ci.usage=VulkanRT::BufferUsage::STORAGE|VulkanRT::BufferUsage::TRANSFER_DST;
            ci.location=VulkanRT::MemoryLocation::GPU_ONLY;return device.createBuffer(ci);
        };
        if(want<=props.limits.maxStorageBufferRange)next=allocate(want);
        if(!next.buffer){s.rejectedSize=want;if(!s.buffer.buffer)next=allocate(RecordBytes);}
        if(next.buffer){if(s.buffer.buffer)device.destroyBuffer(s.buffer);s.buffer=next;s.bound=VK_NULL_HANDLE;s.initialized=false;s.key.clear();s.epoch=0;}
    }
    if(!s.buffer.buffer)return false;
    const auto* b=RtPhysicsUpload::split;
    s.enabled=b&&b->bindCount&&b->bindCount<OffsetLimit&&want>RecordBytes&&s.buffer.size>=want;
    // A single record groom is valid too; worth caching only if larger than dummy.
    if(s.enabled&&s.key!=b->layoutKey){
        s.key=b->layoutKey;
        if(++s.epoch==0){s.epoch=1;s.initialized=false;}
    }
    return true;
}
inline void stage(const State& s,void* ptr){
    if(!s.enabled)return;
    for(const auto& job:RtPhysicsUpload::split->jobs)if(job.rooted){
        const size_t h=size_t(job.pc.guideOffset)+size_t(job.pc.guideCount)*job.pc.pointsPerStrand;
        std::memcpy(static_cast<char*>(ptr)+(h*4+7)*sizeof(float),&s.epoch,sizeof(s.epoch));
    }
}
inline void initialize(VkCommandBuffer cmd,const State& s){
    if(s.initialized)return;
    vkCmdFillBuffer(cmd,s.buffer.buffer,0,VK_WHOLE_SIZE,0u);
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    m.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;m.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&m,0,nullptr,0,nullptr);
}
inline void beforeExpand(VkCommandBuffer cmd,const State& s){
    if(!s.enabled)return;
    VkBufferMemoryBarrier m{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    m.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;m.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    m.srcQueueFamilyIndex=m.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;m.buffer=s.buffer.buffer;m.size=VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,0,nullptr,1,&m,0,nullptr);
}
}
