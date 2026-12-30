#pragma once
// K-1A: opt-in per-groom Vulkan RT lighting state. Kept private to avoid a
// wide material/renderer header rebuild. Only nondefault entries are stored.
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
namespace Hair {
class HairSystem;
namespace CinematicLighting {
inline constexpr unsigned MaxBounces = 16;
struct Registry {
    std::mutex mutex;
    std::unordered_map<const HairSystem*,std::unordered_map<std::string,unsigned>> values;
};
inline Registry& registry() {
    // HairSystem can be destroyed from static teardown. Keep the mutex/map
    // alive until process exit; all per-scene entries are erased on clear/dtor.
    static auto* state=new Registry;
    return *state;
}
inline unsigned get(const HairSystem& system,const std::string& name) {
    auto& r=registry();std::lock_guard lock(r.mutex);
    const auto s=r.values.find(&system);if(s==r.values.end())return 0;
    const auto g=s->second.find(name);return g==s->second.end()?0:g->second;
}
inline void set(const HairSystem& system,const std::string& name,unsigned count) {
    auto& r=registry();std::lock_guard lock(r.mutex);
    if(count>0 && count<=MaxBounces) {r.values[&system][name]=count;return;}
    auto s=r.values.find(&system);if(s==r.values.end())return;
    s->second.erase(name);if(s->second.empty())r.values.erase(s);
}
inline void clear(const HairSystem& system) {
    auto& r=registry();std::lock_guard lock(r.mutex);r.values.erase(&system);
}
inline void rename(const HairSystem& system,const std::string& from,const std::string& to) {
    auto& r=registry();std::lock_guard lock(r.mutex);
    auto s=r.values.find(&system);if(s==r.values.end())return;
    auto g=s->second.find(from);if(g==s->second.end())return;
    auto count=g->second;s->second.erase(g);s->second[to]=count;
}
// Private Renderer -> Vulkan upload envelope. Do not alter HairMaterialData
// (541 translation units), the material ColorMode enum, or the SSBO stride.
// Only Vulkan consumes this tagged word; normal CPU and OptiX remain exact.
inline constexpr uint32_t TransferTag=0x48410000u;
inline int packTransfer(int mode,unsigned count) {
    return count>0&&count<=MaxBounces?static_cast<int>(TransferTag|(count<<8)|(uint32_t(mode)&255u)):mode;
}
inline unsigned unpackBudget(int mode) {
    uint32_t v=static_cast<uint32_t>(mode);
    if((v&0xffff0000u)!=TransferTag)return 0;
    unsigned n=(v>>8)&31u;return n<=MaxBounces?n:0;
}
inline uint32_t unpackMode(int mode) {
    uint32_t v=static_cast<uint32_t>(mode);
    return (v&0xffff0000u)==TransferTag?(v&255u):v;
}
} // namespace CinematicLighting
} // namespace Hair
