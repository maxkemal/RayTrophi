#pragma once
// Private raster-device transport. No CPU download in normal playback.
// A state is explicitly released before its owning Vulkan device is destroyed.
#include "Backend/VulkanBackend.h"
#include "PerfProfile.h"
#include <array>
#include <vector>
#include <memory>
#include <mutex>
#include <fstream>
#include <filesystem>
#include <cstring>
namespace Hair::GpuPhysics {
using VulkanRT::VulkanDevice;using VulkanRT::BufferHandle;using VulkanRT::BufferUsage;using VulkanRT::MemoryLocation;using VulkanRT::BufferCreateInfo;
using Lane=std::array<float,4>;
struct Layout {uint32_t p,prev,goal,norm,pair,anchor,level,cap,plane,out,outPrev;uint32_t count,P,pairs,levels,caps,planes;uint32_t inputRecord,goalBefore,goalNow,normBefore,normNow,capBefore,capNow,planeBefore,planeNow;};
struct State;
struct View {VkDevice device=VK_NULL_HANDLE;VkBuffer buffer=VK_NULL_HANDLE;uint64_t offset=0,size=0;State* owner=nullptr;explicit operator bool()const{return buffer&&size;}};
struct Push {uint32_t groups,guides,lanes,mode;};
struct Upload {std::vector<VkBufferCopy> copies;uint32_t mode=0;};
struct Packet {
    std::vector<Lane> data;
    std::vector<Upload> stages;
    void add(Upload& u,uint32_t offset,const Lane* a,size_t n){if(!n)return;u.copies.push_back({data.size()*16ull,uint64_t(offset)*16,n*16ull});data.insert(data.end(),a,a+n);}
};
struct State {
    VulkanDevice* dev=nullptr;VkDevice vk=VK_NULL_HANDLE;
    BufferHandle storage,stage;
    VkDescriptorSetLayout dl=VK_NULL_HANDLE;VkPipelineLayout pl=VK_NULL_HANDLE;VkPipeline pipe=VK_NULL_HANDLE;
    VkDescriptorPool pool=VK_NULL_HANDLE;VkDescriptorSet set=VK_NULL_HANDLE;
    std::vector<Layout> layouts;std::vector<uint64_t> key;std::vector<Lane> backup;
    uint32_t groups=0,guides=0,lanes=0;size_t size=0;bool ready=false,outstanding=false;
    ~State(){destroy(false);}
    void destroy(bool keep){
        if(!dev)return;
        if(outstanding){dev->reclaimAsyncCommands(true);outstanding=false;}
        if(keep&&ready&&storage.buffer){backup.resize(size);dev->downloadBuffer(storage,backup.data(),size*16ull);}
        dev->destroyBuffer(stage);dev->destroyBuffer(storage);
        if(pool)vkDestroyDescriptorPool(vk,pool,nullptr);if(pipe)vkDestroyPipeline(vk,pipe,nullptr);
        if(pl)vkDestroyPipelineLayout(vk,pl,nullptr);if(dl)vkDestroyDescriptorSetLayout(vk,dl,nullptr);
        dev=nullptr;vk=VK_NULL_HANDLE;dl=VK_NULL_HANDLE;pl=VK_NULL_HANDLE;pipe=VK_NULL_HANDLE;pool=VK_NULL_HANDLE;set=VK_NULL_HANDLE;
        if(!keep)ready=false;
    }
    bool read(uint32_t off,size_t n,std::vector<Lane>& dst){
        if(!ready||size_t(off)+n>size)return false;dst.resize(n);
        if(dev&&storage.buffer){if(outstanding){dev->reclaimAsyncCommands(true);outstanding=false;}dev->downloadBuffer(storage,dst.data(),n*16ull,uint64_t(off)*16);return true;}
        if(backup.size()==size){std::copy_n(backup.data()+off,n,dst.data());return true;}return false;
    }
    View view(size_t i){if(!ready||!dev||i>=layouts.size())return {};const auto& g=layouts[i];return {vk,storage.buffer,uint64_t(g.out)*16,uint64_t(g.count)*g.P*16,this};}
    bool init(VulkanDevice& d,size_t n){
        if(!d.isInitialized()||!d.supportsGraphicsQueue())return false;
        VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(d.getPhysicalDevice(),&props);
        if(n*16ull>props.limits.maxStorageBufferRange||props.limits.maxComputeSharedMemorySize<32768)return false;
        dev=&d;vk=d.getDevice();size=n;
        std::vector<uint32_t> code;
        for(const auto* dir:{"shaders","source/shaders","../shaders"}){std::ifstream f(std::filesystem::path(dir)/"hair_guide_solve.spv",std::ios::binary|std::ios::ate);
            if(!f||f.tellg()<=0||f.tellg()%4)continue;code.resize(size_t(f.tellg())/4);f.seekg(0);f.read(reinterpret_cast<char*>(code.data()),code.size()*4);if(f&&code[0]==0x07230203u)break;code.clear();}
        if(code.empty())return false;
        auto sb=BufferCreateInfo{};sb.size=n*16ull;sb.usage=BufferUsage::STORAGE|BufferUsage::TRANSFER_SRC|BufferUsage::TRANSFER_DST;sb.location=MemoryLocation::GPU_ONLY;storage=d.createBuffer(sb);if(!storage.buffer)return false;
        VkDescriptorSetLayoutBinding b{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};li.bindingCount=1;li.pBindings=&b;if(vkCreateDescriptorSetLayout(vk,&li,nullptr,&dl)!=VK_SUCCESS)return false;
        VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push)};VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pi.setLayoutCount=1;pi.pSetLayouts=&dl;pi.pushConstantRangeCount=1;pi.pPushConstantRanges=&pc;
        if(vkCreatePipelineLayout(vk,&pi,nullptr,&pl)!=VK_SUCCESS)return false;
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};mi.codeSize=code.size()*4;mi.pCode=code.data();VkShaderModule mod{};if(vkCreateShaderModule(vk,&mi,nullptr,&mod)!=VK_SUCCESS)return false;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};ci.stage={VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=mod;ci.stage.pName="main";ci.layout=pl;
        auto rc=vkCreateComputePipelines(vk,VK_NULL_HANDLE,1,&ci,nullptr,&pipe);vkDestroyShaderModule(vk,mod,nullptr);if(rc!=VK_SUCCESS)return false;
        VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1};VkDescriptorPoolCreateInfo po{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};po.maxSets=1;po.poolSizeCount=1;po.pPoolSizes=&sz;
        if(vkCreateDescriptorPool(vk,&po,nullptr,&pool)!=VK_SUCCESS)return false;
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=pool;ai.descriptorSetCount=1;ai.pSetLayouts=&dl;if(vkAllocateDescriptorSets(vk,&ai,&set)!=VK_SUCCESS)return false;
        VkDescriptorBufferInfo bi{storage.buffer,0,n*16ull};VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};w.dstSet=set;w.dstBinding=0;w.descriptorCount=1;w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.pBufferInfo=&bi;vkUpdateDescriptorSets(vk,1,&w,0,nullptr);return true;
    }
    // The raster expansion fence covers all earlier same-queue writes and
    // transfers. A real CPU read/device release waits explicitly; no host
    // fence between solver and renderer in ordinary frames.
    void consumed(){outstanding=false;}
    bool execute(const Packet& p,bool synchronous){
        if(!dev||!pipe||p.data.empty())return false;if(outstanding){RTPERF_FRAME_SCOPE("sim.hair.gpu_physics_unconsumed_wait");dev->reclaimAsyncCommands(true);outstanding=false;}const uint64_t bytes=p.data.size()*16ull;
        if(!stage.buffer||stage.size<bytes){dev->destroyBuffer(stage);BufferCreateInfo ci{};ci.size=bytes;ci.usage=BufferUsage::TRANSFER_SRC;ci.location=MemoryLocation::CPU_TO_GPU;stage=dev->createBuffer(ci);if(!stage.buffer)return false;}
        void* dst=nullptr;if(vkMapMemory(vk,stage.memory,0,VK_WHOLE_SIZE,0,&dst)!=VK_SUCCESS)return false;
        std::memcpy(dst,p.data.data(),bytes);VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};mr.memory=stage.memory;mr.size=VK_WHOLE_SIZE;auto rc=vkFlushMappedMemoryRanges(vk,1,&mr);vkUnmapMemory(vk,stage.memory);if(rc!=VK_SUCCESS)return false;
        auto cmd=dev->beginSingleTimeCommands();if(!cmd)return false;
        auto barrier=[&](VkPipelineStageFlags from,VkPipelineStageFlags to,VkAccessFlags src,VkAccessFlags dst){VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};b.srcAccessMask=src;b.dstAccessMask=dst;vkCmdPipelineBarrier(cmd,from,to,0,1,&b,0,nullptr,0,nullptr);};
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pl,0,1,&set,0,nullptr);
        auto dispatch=[&](uint32_t mode){Push pc{groups,guides,lanes,mode};vkCmdPushConstants(cmd,pl,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(pc),&pc);vkCmdDispatch(cmd,mode==1?lanes:(guides+63)/64,1,1);barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);};
        for(const auto& u:p.stages){
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
            if(!u.copies.empty())vkCmdCopyBuffer(cmd,stage.buffer,storage.buffer,uint32_t(u.copies.size()),u.copies.data());
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
            if(u.mode==0||u.mode==5){if(u.mode==5)dispatch(5);dispatch(0);for(int i=0;i<5;++i){dispatch(1);dispatch(2);}dispatch(3);}else if(u.mode==4||u.mode==6){if(u.mode==6)dispatch(6);dispatch(4);}
        }
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_TRANSFER_READ_BIT);
        RTPERF_FRAME_SCOPE("sim.hair.gpu_physics_submit");
        if(!(synchronous?dev->endSingleTimeCommands(cmd):dev->endSingleTimeCommandsAsync(cmd)))return false;outstanding=!synchronous;ready=true;return true;
    }
};
inline auto& registry(){static auto* p=new std::vector<std::weak_ptr<State>>;return *p;}
inline auto& registryMutex(){static auto* p=new std::mutex;return *p;}
inline std::shared_ptr<State> make(VulkanDevice& d,size_t n){
    auto state=std::make_shared<State>();if(!state->init(d,n))return {};std::lock_guard l(registryMutex());
    auto& r=registry();r.erase(std::remove_if(r.begin(),r.end(),[](const auto& w){return w.expired();}),r.end());r.push_back(state);return state;
}
inline void releaseDevice(VulkanDevice& d){std::lock_guard l(registryMutex());for(auto& w:registry())if(auto s=w.lock();s&&s->dev==&d)s->destroy(true);}
} // namespace Hair::GpuPhysics
