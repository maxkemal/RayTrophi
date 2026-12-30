#pragma once
// Playback-only, same-thread handoff. Borrowed VkBuffers are never kept past
// the existing raster skinning submission and subsequent hair upload.
#include <vulkan/vulkan.h>
#include <cstdint>
#include <vector>
namespace VulkanRT {class VulkanDevice;}
namespace Hair::RasterPoseHandoff {
struct Source {
    const void* geometry=nullptr;
    VkDescriptorBufferInfo posed{},baseNormals{},boneIDs{},boneWeights{},palette{};
    uint32_t corners=0,bones=0;
};
struct Frame {
    bool deferring=false,pending=false,goals=false,rt=false;
    const void* adapter=nullptr;
    VkDevice device=VK_NULL_HANDLE;
    VulkanRT::VulkanDevice* physicsDevice=nullptr;
    std::vector<Source> sources;
};
inline thread_local Frame* active=nullptr;
struct Scope {
    Frame frame;Frame* previous=active;
    explicit Scope(bool enabled,bool goals=false,bool rt=false){if(enabled){frame.deferring=true;frame.goals=goals;frame.rt=rt;active=&frame;}}
    ~Scope(){close();}
    bool finish(){frame.deferring=false;return frame.pending;}
    void close(){if(active==&frame)active=previous;frame.sources.clear();}
};
inline bool deferUpload(){
    if(!active||!active->deferring)return false;
    active->pending=true;return true;
}
inline bool wantsSources(){return active&&active->deferring&&active->pending;}
// Successful same-queue submission: publish borrowed buffers only for
// this explicitly ordered hair upload; no storage crosses a VkDevice.
template<class MeshMap,class Palette>
inline void publish(const void* owner,VkDevice device,const MeshMap& meshes,const Palette& palette,size_t boneCount){
    if(!wantsSources())return;
    auto& hf=*active;hf.adapter=owner;hf.device=device;hf.sources.clear();
    for(const auto& [key,m]:meshes){
        if(!m.hasSkinning||m.indexCount||!m.shapeBinding||!m.shapeBinding->corners)continue;
        auto g=m.shapeBinding->source.lock();
        if(!g||g->indices.size()!=m.vertexCount)continue;
        const uint64_t vbytes=uint64_t(m.vertexCount)*12,wbytes=uint64_t(m.vertexCount)*16;
        if(m.vertexBuffer.size<vbytes||m.baseNormalBuffer.size<vbytes||m.boneIndexBuffer.size<wbytes||m.boneWeightBuffer.size<wbytes||palette.size<boneCount*64ull)continue;
        hf.sources.push_back({g.get(),{m.vertexBuffer.buffer,0,vbytes},{m.baseNormalBuffer.buffer,0,vbytes},{m.boneIndexBuffer.buffer,0,wbytes},{m.boneWeightBuffer.buffer,0,wbytes},{palette.buffer,0,boneCount*64ull},m.vertexCount,uint32_t(boneCount)});
    }
}
inline const Source* find(const void* geometry){
    if(!active||active->deferring||!active->pending||!geometry)return nullptr;
    const Source* result=nullptr;
    for(const auto& s:active->sources)if(s.geometry==geometry){if(result)return nullptr;result=&s;}
    return result;
}
}
