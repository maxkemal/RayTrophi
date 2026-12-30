#include "Backend/VulkanShapePass.h"
#include "ShapeRecords.h"
#include "DNA/ShapeStaticRevision.h"
#include "PerfProfile.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <mutex>
#include <new>
#include <unordered_map>

extern std::atomic<uint64_t> g_scene_geometry_generation;
namespace VulkanRT {
namespace {
// Unique across bindings so replacement cannot alias an old shadow pose.
std::atomic<uint64_t> nextAppliedShapeRevision{1};
uint64_t newAppliedShapeRevision() {
    return nextAppliedShapeRevision.fetch_add(1,std::memory_order_relaxed);
}
struct ShapeStamp {
    const DNA::ShapeDelta* data=nullptr;
    size_t count=0;
    std::string name,kind;
    bool immutableRuntime=false;
    std::vector<DNA::ShapeDelta> editable;
};
bool immutableRuntime(const DNA::MeshShape& sh) {
    // The only producers of these private kinds construct immutable bases;
    // FleshSwing replacement/removal explicitly raises shapeStaticRevision.
    // The public shape edit API accepts only expression/corrective/body.
    return (sh.kind=="cinematic_anatomy_runtime" && sh.name.rfind("__anat_",0)==0) ||
           (sh.kind=="flesh_swing_runtime" && sh.name.rfind("__flesh_swing_",0)==0);
}
template<class T>
bool sameBytes(const std::vector<T>& v,const T* data,size_t n) {
    return v.size()==n && (!n || std::memcmp(v.data(),data,n*sizeof(T))==0);
}
}
struct ShapeGpuCache {
    VulkanDevice* owner=nullptr;
    VkDescriptorPool pool=VK_NULL_HANDLE;
    VkDescriptorSet set=VK_NULL_HANDLE;
    BufferHandle records,weights;
    VkBuffer outP=VK_NULL_HANDLE,outN=VK_NULL_HANDLE;
    uint32_t count=0;
    uint64_t staticRevision=0, pendingGeneration=0, appliedGeneration=0;
    bool appliedValid=false, needsApply=false;
    std::vector<Vec3> baseP,baseN;
    std::vector<uint32_t> indices;
    std::vector<ShapeStamp> stamps;
    std::vector<float> pendingWeights,appliedWeights;
    void release(bool drain) {
        if(!owner)return;
        // The shape descriptors/static/weight buffers are used only by the
        // compute submissions, never graphics sampling. Rare edit/deletion
        // waits on their existing async submissions; steady frames don't.
        if(drain)owner->reclaimAsyncCommands(true);
        if(set && pool==owner->m_skinningDescPool)owner->freeSkinningDescriptorSet(set);
        set=VK_NULL_HANDLE;pool=VK_NULL_HANDLE;
        if(weights.buffer)owner->destroyBuffer(weights);
        if(records.buffer)owner->destroyBuffer(records);
        weights={};records={};owner=nullptr;appliedValid=false;needsApply=false;
    }
    ~ShapeGpuCache(){release(true);}
};
namespace {
// Device shutdown/pipeline recreation retires even cache references temporarily
// held by geometry snapshots/LOD groups. No cache destructor can touch a dead device.
struct Registry {
    std::mutex mutex;
    std::unordered_map<VulkanDevice*,std::vector<std::weak_ptr<ShapeGpuCache>>> caches;
};
Registry& registry(){static auto* r=new Registry;return *r;}
void registerCache(VulkanDevice& device,const std::shared_ptr<ShapeGpuCache>& cache){
    auto& r=registry();std::lock_guard lock(r.mutex);
    auto& list=r.caches[&device];
    list.erase(std::remove_if(list.begin(),list.end(),[](const auto& w){return w.expired();}),list.end());
    list.push_back(cache);
}
bool pipeline(VulkanDevice& device) {
    if (device.m_shapePipeline) return true;
    if (!device.m_skinningPipelineLayout) return false;
    std::ifstream file(device.shapeShaderPath, std::ios::binary | std::ios::ate);
    if (!file) return false;
    const auto bytes = static_cast<std::streamoff>(file.tellg());
    if (bytes <= 0 || bytes > 1024 * 1024 || bytes % 4) return false;
    std::vector<uint32_t> code(static_cast<size_t>(bytes / 4));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), bytes)) return false;
    VkShaderModuleCreateInfo moduleInfo{};
    moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    moduleInfo.codeSize = static_cast<size_t>(bytes);
    moduleInfo.pCode = code.data();
    VkShaderModule module{};
    const VkDevice vk = device.getDevice();
    if (vkCreateShaderModule(vk, &moduleInfo, nullptr, &module) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.layout = device.m_skinningPipelineLayout;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    const auto status = vkCreateComputePipelines(vk, VK_NULL_HANDLE, 1, &info, nullptr,
                                                 &device.m_shapePipeline);
    vkDestroyShaderModule(vk, module, nullptr);
    return status == VK_SUCCESS;
}


bool validateSource(const DNA::GeometryDetail& g,bool corners,uint32_t count,
                    const BufferHandle& p,const BufferHandle& n) {
    const size_t size=g.get_vertex_count();
    return count && p.buffer && n.buffer && p.size>=count*12ull && n.size>=count*12ull &&
        size && count==(corners?g.indices.size():size) &&
        g.get_core_attribute_count(DNA::Attr::P_orig)>=size &&
        g.get_core_attribute_count(DNA::Attr::N_orig)>=size &&
        g.get_positions_orig() && g.get_normals_orig();
}
bool sameStatic(const ShapeGpuCache& cache,const DNA::GeometryDetail& g,
                bool corners,uint32_t count,uint64_t revision) {
    // Exact base/index comparisons also catch in-place changes to original
    // vertices with unchanged pointer/count (e.g. sculpting/LOD remap).
    const size_t size=g.get_vertex_count();
    if(cache.count!=count||cache.stamps.size()!=g.shapes.size() ||
       !sameBytes(cache.baseP,g.get_positions_orig(),size) ||
       !sameBytes(cache.baseN,g.get_normals_orig(),size))return false;
    if(corners&&!sameBytes(cache.indices,g.indices.data(),g.indices.size()))return false;
    for(size_t k=0;k<g.shapes.size();++k){
        const auto& sh=g.shapes[k];const auto& stamp=cache.stamps[k];
        if(stamp.data!=sh.deltas.data()||stamp.count!=sh.deltas.size()||
           stamp.name!=sh.name||stamp.kind!=sh.kind)return false;
        if(stamp.immutableRuntime){
            if(cache.staticRevision!=revision)return false;
        }else if(!sameBytes(stamp.editable,sh.deltas.data(),sh.deltas.size()))return false;
    }
    return true;
}
void captureStatic(ShapeGpuCache& cache,const DNA::GeometryDetail& g,
                   bool corners,uint32_t count,uint64_t revision) {
    const size_t size=g.get_vertex_count();
    cache.baseP.assign(g.get_positions_orig(),g.get_positions_orig()+size);
    cache.baseN.assign(g.get_normals_orig(),g.get_normals_orig()+size);
    if(corners)cache.indices.assign(g.indices.begin(),g.indices.end());else cache.indices.clear();
    cache.count=count;cache.staticRevision=revision;
    const size_t weightsCount=(std::max)(size_t(1),g.shapes.size());
    cache.pendingWeights.resize(weightsCount);
    cache.appliedWeights.resize(weightsCount);
    cache.stamps.reserve(g.shapes.size());
    for(const auto& sh:g.shapes){
        ShapeStamp stamp;stamp.data=sh.deltas.data();stamp.count=sh.deltas.size();
        stamp.name=sh.name;stamp.kind=sh.kind;stamp.immutableRuntime=immutableRuntime(sh);
        // Generic editable shapes keep a byte-exact snapshot, not merely a
        // pointer/length hash; same-sized edits cannot go stale.
        if(!stamp.immutableRuntime)stamp.editable=sh.deltas;
        cache.stamps.push_back(std::move(stamp));
    }
}
bool uploadStatic(VulkanDevice& device,const BufferHandle& dst,const void* data,uint64_t size) {
    BufferCreateInfo ci{};ci.size=size;ci.usage=BufferUsage::TRANSFER_SRC;
    ci.location=MemoryLocation::CPU_TO_GPU;ci.initialData=data;
    auto staging=device.createBuffer(ci);
    if(!staging.buffer||!staging.memory)return false;
    auto cmd=device.beginSingleTimeCommands();
    bool ok=false;
    if(cmd){
        VkMemoryBarrier b{};b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        // Fallback may overwrite an existing shaped base. Order the copy
        // after any older compute read/write, even with async prior work.
        b.srcAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&b,0,nullptr,0,nullptr);
        VkBufferCopy copy{0,0,size};
        vkCmdCopyBuffer(cmd,staging.buffer,dst.buffer,1,&copy);
        b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,1,&b,0,nullptr,0,nullptr);
        ok=device.endSingleTimeCommands(cmd);
    }
    device.destroyBuffer(staging);
    return ok;
}
bool writeDescriptor(VulkanDevice& device,ShapeGpuCache& cache,
                     const BufferHandle& p,const BufferHandle& n) {
    if(!cache.set){
        VkDescriptorSetAllocateInfo alloc{};alloc.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool=device.m_skinningDescPool;alloc.descriptorSetCount=1;
        alloc.pSetLayouts=&device.m_skinningDescLayout;
        if(vkAllocateDescriptorSets(device.getDevice(),&alloc,&cache.set)!=VK_SUCCESS||!cache.set){
            cache.set=VK_NULL_HANDLE;return false;
        }
        cache.pool=device.m_skinningDescPool;++device.m_skinningDescSetsLive;
    }else{
        // Rebinding destination handles while an async shape command references
        // this set is not legal. Only on destination recreation, not animation.
        device.reclaimAsyncCommands(true);
    }
    VkDescriptorBufferInfo buffers[]={
        {cache.records.buffer,0,cache.records.size},{cache.weights.buffer,0,cache.weights.size},
        {p.buffer,0,cache.count*12ull},{n.buffer,0,cache.count*12ull}};
    constexpr uint32_t slots[]={0,1,5,6};
    VkWriteDescriptorSet writes[4]{};
    for(uint32_t i=0;i<4;++i){
        writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;writes[i].dstSet=cache.set;
        writes[i].dstBinding=slots[i];writes[i].descriptorCount=1;
        writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[i].pBufferInfo=&buffers[i];
    }
    vkUpdateDescriptorSets(device.getDevice(),4,writes,0,nullptr);
    cache.outP=p.buffer;cache.outN=n.buffer;cache.appliedValid=false;
    return true;
}

std::shared_ptr<ShapeGpuCache> createCache(VulkanDevice& device,const DNA::GeometryDetail& g,
    bool corners,BufferHandle& p,BufferHandle& n,uint32_t count,uint64_t revision) {
    RTPERF_SCOPE("accel.vulkan_shape.static_upload");
    const size_t size=g.get_vertex_count();
    if(g.shapes.size()>ShapeRecords::MaxWords)return {};
    const auto index=[&](size_t i){return corners?g.indices[i]:i;};
    std::vector<uint32_t> words;
    if(!ShapeRecords::pack(g.get_positions_orig(),g.get_normals_orig(),
                           size,count,g.shapes,index,words))return {};
    auto cache=std::make_shared<ShapeGpuCache>();cache->owner=&device;
    BufferCreateInfo info{};info.size=words.size()*sizeof(uint32_t);
    info.location=MemoryLocation::GPU_ONLY;info.usage=BufferUsage::STORAGE|BufferUsage::TRANSFER_DST;
    info.category=VramCategory::Geometry;
    cache->records=device.createBuffer(info);
    if(!cache->records.buffer||!cache->records.memory)return {};
    info.size=(std::max)(size_t(1),g.shapes.size())*sizeof(float);
    cache->weights=device.createBuffer(info);
    if(!cache->weights.buffer||!cache->weights.memory)return {};
    if(!uploadStatic(device,cache->records,words.data(),cache->records.size))return {};
    captureStatic(*cache,g,corners,count,revision);
    if(!writeDescriptor(device,*cache,p,n))return {};
    registerCache(device,cache);
    return cache;
}
} // namespace

std::shared_ptr<ShapeBinding> bindShapes(const std::shared_ptr<DNA::GeometryDetail>& source,
                                         bool corners) {
    if (!source || source->shapes.empty()) return {};
    auto result=std::make_shared<ShapeBinding>();result->source=source;result->corners=corners;
    return result;
}
void releaseShapeBinding(ShapeBinding& binding) {
    if(binding.gpu)binding.gpu->release(true);
    binding.gpu.reset();
}
void releaseShapeDeviceCaches(VulkanDevice& device) {
    auto& r=registry();std::vector<std::weak_ptr<ShapeGpuCache>> refs;
    {
        std::lock_guard lock(r.mutex);
        auto it=r.caches.find(&device);if(it==r.caches.end())return;
        refs=std::move(it->second);r.caches.erase(it);
    }
    device.reclaimAsyncCommands(true);
    for(auto& weak:refs)if(auto cache=weak.lock())cache->release(false);
}
bool prepareShapeBase(VulkanDevice& device,ShapeBinding& binding,BufferHandle& p,
                      BufferHandle& n,uint32_t count) {
    RTPERF_SCOPE("accel.vulkan_shape.prepare");
    try {
    auto g=binding.source.lock();
    if(!g||!validateSource(*g,binding.corners,count,p,n)||
       !device.m_skinningDescPool||!pipeline(device))return false;
    const uint64_t revision=DNA::readShapeStaticRevision();
    auto& cache=binding.gpu;
    if(!cache||cache->owner!=&device||cache->pool!=device.m_skinningDescPool||
       !sameStatic(*cache,*g,binding.corners,count,revision)) {
        releaseShapeBinding(binding);
        binding.gpu=createCache(device,*g,binding.corners,p,n,count,revision);
        if(!binding.gpu)return false;
    }
    auto& c=*binding.gpu;
    if(c.outP!=p.buffer||c.outN!=n.buffer)if(!writeDescriptor(device,c,p,n))return false;
    c.pendingGeneration=g_scene_geometry_generation.load(std::memory_order_acquire);
    c.pendingWeights.resize((std::max)(size_t(1),g->shapes.size()));
    c.pendingWeights[0]=0.f;
    for(size_t i=0;i<g->shapes.size();i++)c.pendingWeights[i]=g->shapes[i].weight;
    c.needsApply=!c.appliedValid||c.appliedGeneration!=c.pendingGeneration||
        !sameBytes(c.appliedWeights,c.pendingWeights.data(),c.pendingWeights.size());
    return true;
    } catch(const std::bad_alloc&) {
        releaseShapeBinding(binding);
        return false;
    }
}
void recordShapeBases(VulkanDevice& device,VkCommandBuffer cmd,
                      const std::vector<ShapeBinding*>& shapes) {
    RTPERF_SCOPE("accel.vulkan_shape.record");
    bool any=false;
    for(const auto* b:shapes)if(b&&b->gpu&&b->gpu->needsApply){any=true;break;}
    if(!any)return;
    // Same-queue ordering: previous skin reads the base, previous shape reads
    // the weights. Update/overwrite after those reads, not a host fence.
    VkMemoryBarrier b{};b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,1,&b,0,nullptr,0,nullptr);
    constexpr uint64_t limit=65536;
    for(auto* binding:shapes)if(binding&&binding->gpu&&binding->gpu->needsApply){
        auto& c=*binding->gpu;const uint64_t bytes=c.pendingWeights.size()*sizeof(float);
        const auto* data=reinterpret_cast<const uint8_t*>(c.pendingWeights.data());
        for(uint64_t offset=0;offset<bytes;offset+=limit)
            vkCmdUpdateBuffer(cmd,c.weights.buffer,offset,(std::min)(limit,bytes-offset),data+offset);
    }
    b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,1,&b,0,nullptr,0,nullptr);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,device.m_shapePipeline);
    const auto layout=device.m_skinningPipelineLayout;
    constexpr uint32_t chunk=65535*128;
    for(auto* binding:shapes)if(binding&&binding->gpu&&binding->gpu->needsApply){
        auto& c=*binding->gpu;
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&c.set,0,nullptr);
        for(uint32_t first=0;first<c.count;first+=chunk){
            uint32_t params[]={c.count,first};
            vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,8,params);
            vkCmdDispatch(cmd,((std::min)(chunk,c.count-first)+127)/128,1,1);
        }
    }
    // Shape output P/N is the pre-skin input of the *next dispatch in this
    // very command*. No changed skinning/palette or AS/hair output buffers.
    b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,1,&b,0,nullptr,0,nullptr);
}
void finishShapeBases(const std::vector<ShapeBinding*>& shapes,bool submitted) {
    for(auto* binding:shapes)if(binding&&binding->gpu&&binding->gpu->needsApply){
        auto& c=*binding->gpu;
        if(submitted){
            // A scene-generation-only re-dispatch with identical static data
            // and weights must not invalidate shadow AS for a held pose.
            if(!c.appliedValid ||
               !sameBytes(c.appliedWeights,c.pendingWeights.data(),c.pendingWeights.size()))
                binding->applied=newAppliedShapeRevision();
            std::copy(c.pendingWeights.begin(),c.pendingWeights.end(),c.appliedWeights.begin());
            c.appliedGeneration=c.pendingGeneration;
            c.appliedValid=true;c.needsApply=false;
        } else c.appliedValid=false;
    }
}
bool updateShapeBaseFallback(VulkanDevice& device,ShapeBinding& binding,
                             BufferHandle& positions,BufferHandle& normals,uint32_t count){
    auto g=binding.source.lock();
    // A retired mesh has no weights left to apply: keep its last base instead of
    // failing the whole batch and pushing every live character onto the slow path.
    if(!g)return true;
    // Counts real CPU re-evaluations only, not the early return above.
    RTPERF_SCOPE("accel.vulkan_shape.fallback");
    if(!validateSource(*g,binding.corners,count,positions,normals))return false;
    if(binding.gpu)binding.gpu->appliedValid=false;
    const size_t size=g->get_vertex_count();const Vec3* p=g->get_positions_orig();const Vec3* n=g->get_normals_orig();
    DNA::ShapeBase base;base.evaluate(*g,p,n);
    if(!p||!n)return false;
    std::vector<uint32_t> data(size_t(count)*3);
    const auto index=[&](size_t i){return binding.corners?g->indices[i]:i;};
    for(size_t i=0;i<count;i++){
        if(index(i)>=size)return false;ShapeRecords::put(data.data()+i*3,p[index(i)]);
    }
    if(!uploadStatic(device,positions,data.data(),data.size()*4))return false;
    for(size_t i=0;i<count;i++)ShapeRecords::put(data.data()+i*3,n[index(i)]);
    if(!uploadStatic(device,normals,data.data(),data.size()*4))return false;
    // Exceptional CPU fallback has no exact static-cache stamp; conservatively
    // invalidate shadow data only after both base buffers have been uploaded.
    binding.applied=newAppliedShapeRevision();
    return true;
}
} // namespace VulkanRT
