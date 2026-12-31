#pragma once
// RT hair-only partition. Keep segment/AABB buffers and dispatch ordering intact.
#include "Backend/VulkanBackend.h"
#include <cstdlib>
#include <fstream>
#include <mutex>
namespace Hair::RtBlasSplit {
constexpr uint32_t Marker=0x800000u, BaseMask=0x7fffffu;
struct Range {uint32_t base=0,count=0;bool dynamic=false;bool operator==(const Range&)const=default;};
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
        const auto& j=jobs[i];const bool dyn=(*dynamic)[i]!=0;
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
inline uint32_t customIndex(Range r,bool split){return split?(Marker|r.base):0u;}
inline uint32_t globalSegment(uint32_t custom,uint32_t primitive){return primitive+((custom&Marker)?(custom&BaseMask):0u);}
struct State {
    bool pendingShaders=false,installedShaders=false,rejected=false;
    std::vector<Range> built;
};
inline auto& states(){static auto* m=new std::unordered_map<VkDevice,std::shared_ptr<State>>;return *m;}
inline auto& mutex(){static auto* m=new std::mutex;return *m;}
inline auto state(VkDevice dev){std::lock_guard guard(mutex());auto& p=states()[dev];if(!p)p=std::make_shared<State>();return p;}
inline void release(VkDevice dev){std::lock_guard guard(mutex());states().erase(dev);}
inline void clear(VkDevice dev){state(dev)->built.clear();}
inline bool split(const State& s){return s.built.size()>1;}
}
