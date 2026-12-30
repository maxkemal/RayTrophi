#pragma once
// Opt-in diagnostic only. Unique GPU query slots, no waits or readbacks until
// device shutdown. Existing camera dispatch timing remains independent.
#include <vulkan/vulkan.h>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <vector>
namespace Hair::RtPrepassTiming {
struct Row {uint32_t segments=0,dispatches=0;bool dynamic=false,build=false,ended=false;};
struct State {VkQueryPool pool=VK_NULL_HANDLE;uint32_t bits=0;double period=0;std::vector<Row> rows;};
inline std::mutex mutex;
inline std::unordered_map<VkDevice,State> states;
inline constexpr uint32_t capacity=256;
inline const char* output(){static const char* p=std::getenv("RAYTROPHI_HAIR_RT_PREPASS_TIMING");return p;}
struct Token {VkQueryPool pool=VK_NULL_HANDLE;uint32_t base=0;};
inline Token begin(VkDevice dev,VkPhysicalDevice physical,uint32_t queueFamily,VkCommandBuffer cmd,uint32_t segments,uint32_t dispatches,bool dynamic){
    if(!output())return {};
    std::lock_guard lock(mutex);auto& s=states[dev];
    if(!s.pool){uint32_t count=0;vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,nullptr);std::vector<VkQueueFamilyProperties> queues(count);vkGetPhysicalDeviceQueueFamilyProperties(physical,&count,queues.data());if(queueFamily>=count||!queues[queueFamily].timestampValidBits)return {};s.bits=queues[queueFamily].timestampValidBits;VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(physical,&props);s.period=props.limits.timestampPeriod;VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};ci.queryType=VK_QUERY_TYPE_TIMESTAMP;ci.queryCount=capacity*3;if(vkCreateQueryPool(dev,&ci,nullptr,&s.pool)!=VK_SUCCESS)return {};s.rows.reserve(capacity);}
    if(s.rows.size()==capacity)return {};uint32_t base=uint32_t(s.rows.size())*3;s.rows.push_back({segments,dispatches,dynamic,false,false});vkCmdResetQueryPool(cmd,s.pool,base,3);vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,s.pool,base);return {s.pool,base};
}
inline void expanded(VkCommandBuffer cmd,Token t){if(t.pool)vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,t.pool,t.base+1);}
inline void end(VkDevice dev,VkCommandBuffer cmd,Token t,bool ok,bool fullBuild){if(!t.pool)return;vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,t.pool,t.base+2);std::lock_guard lock(mutex);auto& r=states.at(dev).rows[t.base/3];r.ended=ok;r.build=fullBuild;}
// Called after existing vkDeviceWaitIdle. Unavailable queries are explicitly
// missing, never a fabricated zero. No reuse means no stale availability.
inline void release(VkDevice dev){if(!output())return;std::lock_guard lock(mutex);auto it=states.find(dev);if(it==states.end())return;auto& s=it->second;if(s.pool){std::ofstream f(output(),std::ios::app);const uint64_t mask=s.bits>=64?UINT64_MAX:((uint64_t(1)<<s.bits)-1);for(uint32_t i=0;i<s.rows.size();++i){const auto& r=s.rows[i];uint64_t v[6]{};VkResult q=vkGetQueryPoolResults(dev,s.pool,i*3,3,sizeof(v),v,2*sizeof(uint64_t),VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);f<<i<<','<<r.segments<<','<<r.dispatches<<','<<r.dynamic<<','<<r.build<<',';if(r.ended&&q==VK_SUCCESS&&v[1]&&v[3]&&v[5])f<<double((v[2]-v[0])&mask)*s.period/1e6<<','<<double((v[4]-v[2])&mask)*s.period/1e6;else f<<"NA,NA";f<<'\n';}vkDestroyQueryPool(dev,s.pool,nullptr);}states.erase(it);}
}
