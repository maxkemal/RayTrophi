#pragma once
#include "HairGpuPhysicsDevice.h"
#include "HairRasterGpu.h"
#include <mutex>
namespace Hair::RtPhysicsUpload {
struct Copy {GpuPhysics::View source;uint64_t offset;};
inline thread_local const std::vector<Copy>* active=nullptr;
inline thread_local const RasterGpu::Batch* split=nullptr;
struct Scope {
    const std::vector<Copy>* old=active;const RasterGpu::Batch* oldSplit=split;
    explicit Scope(const std::vector<Copy>& v,const RasterGpu::Batch* b=nullptr){active=&v;split=b;}
    ~Scope(){active=old;split=oldSplit;}
};
// RT guide buffer is ping-ponged. Independent bind key per slot. Cache
// contains no device handle ownership and is erased at device shutdown.
struct SlotCache {VkBuffer buffer=VK_NULL_HANDLE;uint64_t region=0;std::array<std::vector<uint64_t>,2> key;};
inline auto& caches(){static auto* v=new std::unordered_map<VkDevice,std::shared_ptr<SlotCache>>;return *v;}
inline auto& cacheMutex(){static auto* v=new std::mutex;return *v;}
inline thread_local std::shared_ptr<SlotCache> prepared;
inline thread_local unsigned preparedSlot=0;
inline thread_local bool cold=true;
inline thread_local uint64_t uploadSize=0;
inline void prepare(VkDevice dev,VkBuffer buffer,uint64_t size,unsigned slot){
    {std::lock_guard lock(cacheMutex());auto& entry=caches()[dev];if(!entry)entry=std::make_shared<SlotCache>();prepared=entry;}
    auto& c=*prepared;if(c.buffer!=buffer||c.region!=size){c={};c.buffer=buffer;c.region=size;}
    preparedSlot=slot&1u;cold=!split||c.key[preparedSlot]!=split->layoutKey;
    uploadSize=split&&!cold?split->lanes.size()*4ull:size;
}
inline void release(VkDevice dev){std::lock_guard lock(cacheMutex());caches().erase(dev);prepared.reset();}

inline bool valid(VkDevice device,uint64_t size){
    if(split&&split->fullFloats()*4ull!=size)return false;
    if(!active)return true;uint64_t cursor=0;
    for(const auto& c:*active){if(!c.source||c.source.device!=device||c.offset<cursor||c.offset>size||c.source.size>size-c.offset)return false;cursor=c.offset+c.source.size;}return true;
}
template<class Fn> inline void cpuSpans(uint64_t size,Fn&& f){
    uint64_t cursor=0;if(active)for(const auto& c:*active){if(c.offset>cursor)f(cursor,c.offset-cursor);cursor=c.offset+c.source.size;}if(size>cursor)f(cursor,size-cursor);
}
inline void stage(void* dst,const void* src,uint64_t size){
    uint64_t dynamic=split?split->lanes.size()*4ull:size;
    cpuSpans(dynamic,[&](uint64_t off,uint64_t bytes){std::memcpy(static_cast<char*>(dst)+off,static_cast<const char*>(src)+off,size_t(bytes));});
    if(split&&cold)for(const auto& b:split->blocks)if(!b.lanes->empty())std::memcpy(static_cast<char*>(dst)+dynamic+b.floatOffset*4,b.lanes->data(),b.lanes->size()*4);
}
inline void record(VkCommandBuffer cmd,VkBuffer staging,VkBuffer target,const VkBufferCopy& range){
    cpuSpans(prepared?uploadSize:range.size,[&](uint64_t off,uint64_t bytes){VkBufferCopy c{range.srcOffset+off,range.dstOffset+off,bytes};vkCmdCopyBuffer(cmd,staging,target,1,&c);});
    if(active&&!active->empty()){
        RTPERF_FRAME_SCOPE("render.hair.rt_gpu_physics_copy");
        VkMemoryBarrier read{VK_STRUCTURE_TYPE_MEMORY_BARRIER};read.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;read.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&read,0,nullptr,0,nullptr);
        for(const auto& p:*active){VkBufferCopy c{p.source.offset,range.dstOffset+p.offset,p.source.size};vkCmdCopyBuffer(cmd,p.source.buffer,target,1,&c);}
        VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};ready.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;ready.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&ready,0,nullptr,0,nullptr);
    }
}
inline void consumed(){
    if(active)for(const auto& c:*active)if(c.source.owner)c.source.owner->consumed();
    if(prepared){if(split)prepared->key[preparedSlot]=split->layoutKey;else prepared->key[preparedSlot].clear();prepared=nullptr;}
}
}
