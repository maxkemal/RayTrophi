#pragma once
// RT hair-only partition. Keep segment/AABB buffers and dispatch ordering intact.
#include "Backend/VulkanBackend.h"
#include <cstdlib>
#include <fstream>
#include <mutex>
namespace Hair::RtBlasSplit {
constexpr uint32_t Marker=0x800000u, BaseMask=0x7fffffu;
struct Range {uint32_t base=0,count=0;bool dynamic=false;bool micro=false;uint32_t microBase=0;bool operator==(const Range&)const=default;};
using Push=VulkanRT::VulkanDevice::HairExpandPush;
inline thread_local const std::vector<uint8_t>* flags=nullptr;
struct Scope {
    const std::vector<uint8_t>* old=flags;
    explicit Scope(const std::vector<uint8_t>& value){flags=&value;}
    ~Scope(){flags=old;}
};
inline bool requested(){
    if(std::getenv("RAYTROPHI_HAIR_RT_SPLIT_BLAS_OFF"))return false;
    // For same-device A/B only; no file I/O on the ordinary path.
    if(const char* file=std::getenv("RAYTROPHI_HAIR_RT_SPLIT_BLAS_SWITCH")){
        std::ifstream in(file);int enabled=0;return bool(in>>enabled)&&enabled==1;
    }
    return true;
}
inline std::vector<Range> plan(const std::vector<Push>& jobs,const std::vector<uint8_t>* dynamic,
                               uint32_t total,bool anyDynamic,bool allowSplit){
    const std::vector<Range> fallback{{0,total,anyDynamic}};
    if(!allowSplit||!dynamic||dynamic->size()!=jobs.size()||jobs.size()<2||!anyDynamic)return fallback;
    std::vector<Range> out;uint64_t cursor=0;bool seenStatic=false,seenDynamic=false;
    for(size_t i=0;i<jobs.size();++i){
        const auto& j=jobs[i];const bool dyn=((*dynamic)[i]&1u)!=0;
        if(j.segmentBase!=cursor||j.pointsPerStrand<4||!j.Kmax||!j.guideCount)return fallback;
        const uint64_t spans=uint64_t(j.pointsPerStrand)+((j.useBSpline&1u)?4u:0u)-3u;
        const uint64_t n=uint64_t(j.guideCount)*(std::max)(1u,j.childrenPerGuide);
        if(n>UINT32_MAX||spans>UINT32_MAX||n*spans>UINT32_MAX||n*spans*j.Kmax>UINT32_MAX)return fallback;
        const uint64_t count=n*spans*j.Kmax;
        if(!count||cursor+count>total)return fallback;
        if(out.empty()||out.back().dynamic!=dyn){
            if(cursor>BaseMask||out.size()>=8)return fallback;
            out.push_back({uint32_t(cursor),uint32_t(count),dyn});
        }else out.back().count+=uint32_t(count);
        cursor+=count;seenStatic|=!dyn;seenDynamic|=dyn;
    }
    if(cursor!=total||!seenStatic||!seenDynamic)return fallback;
    return out;
}
// Micro primitives share the original segment stream. Bit 22 with bit 23
// clear is distinct from the old split tag; even bases fit the 22-bit field.
constexpr uint32_t MicroMarker=0x400000u, MicroBaseMask=0x3fffffu;
inline bool microRequested(){
    // RT7: the single Studio executable enables the safety-tested long-groom
    // route. Explicit OFF restores the previous split shader/path.
    if(std::getenv("RAYTROPHI_HAIR_RT_MICRO_OFF"))return false;
    if(const char* file=std::getenv("RAYTROPHI_HAIR_RT_MICRO_SWITCH")){
        std::ifstream in(file);int enabled=0;return bool(in>>enabled)&&enabled==1;
    }
    return true;
}
inline std::vector<Range> microPlan(const std::vector<Push>& jobs,const std::vector<uint8_t>* dynamic,
                                  uint32_t total,bool anyDynamic,const std::vector<Range>& fallback){
    if(!dynamic||dynamic->size()!=jobs.size()||jobs.empty())return fallback;
    std::vector<Range> out;uint64_t cursor=0,microCursor=0;
    for(size_t i=0;i<jobs.size();++i){
        const auto& j=jobs[i];const bool dyn=((*dynamic)[i]&1u)!=0;
        if(j.segmentBase!=cursor||j.pointsPerStrand<4||!j.Kmax||!j.guideCount)return fallback;
        const uint64_t spans=uint64_t(j.pointsPerStrand)+((j.useBSpline&1u)?4u:0u)-3u;
        const uint64_t n=uint64_t(j.guideCount)*(std::max)(1u,j.childrenPerGuide);
        if(n>UINT32_MAX||spans>UINT32_MAX||n*spans>UINT32_MAX||n*spans*j.Kmax>UINT32_MAX)return fallback;
        const uint64_t count=n*spans*j.Kmax;
        if(!count||cursor+count>total)return fallback;
        // Renderer sets the long-groom physical-length proxy independently of dynamics.
        const bool micro=((*dynamic)[i]&2u)!=0;
        if(out.empty()||out.back().dynamic!=dyn||out.back().micro!=micro){
            if(cursor>BaseMask||out.size()>=8||(micro&&(cursor&1u)))return fallback;
            out.push_back({uint32_t(cursor),uint32_t(count),dyn,micro,uint32_t(microCursor)});
        }else out.back().count+=uint32_t(count);
        if(micro)microCursor+=2*count;
        cursor+=count;
        // At most 96 MB of extra AABBs, no duplicate segment stream.
        if(microCursor>4000000u)return fallback;
    }
    if(cursor!=total||!microCursor)return fallback;
    return out;
}
inline uint32_t primitiveCount(Range r){return r.micro?2*r.count:r.count;}
inline uint32_t customIndex(Range r,bool split){return r.micro?(MicroMarker|(r.base>>1)):(split?(Marker|r.base):0u);}
inline uint32_t globalSegment(uint32_t custom,uint32_t primitive){return (custom&0xc00000u)==MicroMarker?(primitive>>1)+((custom&MicroBaseMask)<<1):primitive+((custom&Marker)?(custom&BaseMask):0u);}
struct State {
    bool pendingShaders=false,installedShaders=false,rejected=false;
    bool pendingMicro=false,installedMicro=false;
    std::vector<Range> built;
    VulkanRT::BufferHandle microBuffer{},microSource{}; // source is borrowed
    VkBuffer microSegmentBinding=VK_NULL_HANDLE,microAabbBinding=VK_NULL_HANDLE;
    VkDescriptorSetLayout microLayout=VK_NULL_HANDLE;
    VkDescriptorPool microPool=VK_NULL_HANDLE;
    VkDescriptorSet microSet=VK_NULL_HANDLE;
    VkPipelineLayout microPipelineLayout=VK_NULL_HANDLE;
    VkPipeline microPipeline=VK_NULL_HANDLE;
};
inline auto& states(){static auto* m=new std::unordered_map<VkDevice,std::shared_ptr<State>>;return *m;}
inline auto& mutex(){static auto* m=new std::mutex;return *m;}
inline auto state(VkDevice dev){std::lock_guard guard(mutex());auto& p=states()[dev];if(!p)p=std::make_shared<State>();return p;}
inline void release(VkDevice dev){std::lock_guard guard(mutex());states().erase(dev);}
inline void clear(VkDevice dev){state(dev)->built.clear();}
inline bool split(const State& s){return s.built.size()>1||(!s.built.empty()&&s.built.front().micro);}
}
