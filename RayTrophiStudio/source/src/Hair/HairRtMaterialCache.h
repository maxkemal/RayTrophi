#pragma once
// Private cache of successfully published RT hair material bytes.
// A buffer handle is never considered current before its upload fence completes.
#include "Backend/VulkanBackend.h"
#include <mutex>
namespace Hair::RtMaterialCache {
struct State {VkBuffer bound=VK_NULL_HANDLE;std::vector<VulkanRT::HairGpuMaterial> rows;};
inline auto& states(){static auto* m=new std::unordered_map<VkDevice,std::shared_ptr<State>>;return *m;}
inline auto& mutex(){static auto* m=new std::mutex;return *m;}
inline auto state(VkDevice d){std::lock_guard lock(mutex());auto& p=states()[d];if(!p)p=std::make_shared<State>();return p;}
inline void release(VkDevice d){std::lock_guard lock(mutex());states().erase(d);}
inline bool same(const State& s,VkBuffer b,const std::vector<VulkanRT::HairGpuMaterial>& rows){
    return b&&s.bound==b&&s.rows.size()==rows.size()&&!std::memcmp(s.rows.data(),rows.data(),rows.size()*sizeof(rows.front()));
}
}
