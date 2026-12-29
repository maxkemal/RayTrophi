#include "Backend/VulkanBackend.h"
#include "Backend/VulkanMaterialTextureBinding.h"
#include "Light.h"
#include "RayFusionProbeBridge.h"
#include "globals.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

namespace Backend {
namespace {
struct alignas(16) GiPush {
    float invViewProj[16]{};
    float params[4]{};   // emissive triangles, near distance, max distance, terrain layers
    float params2[4]{};
    uint32_t shape[4]{}; // trace width, trace height, samples, filter radius
    uint32_t full[4]{};  // viewport width, viewport height, resolution scale
};
static_assert(sizeof(GiPush)==128, "screen GI push ABI");
// Temporal pass inputs that do not fit the push block (binding 20).
struct GiFrameData {
    float prevViewProj[16]{};
    float eye[4]{};       // camera position, w = history usable
    float footprint[4]{}; // per unit distance, ortho, max frames, lighting-change cap
};
static_assert(sizeof(GiFrameData)==96, "screen GI frame block ABI");
// Buffer header: uvec4 meta + vec4 gate. Mirrored by screen_gi_pixel.glsl and its
// users. The pixel stride and the magic change TOGETHER: a stale .spv must read
// "no GI", never neighbouring pixels through the wrong stride.
constexpr uint32_t kGiHeader=32;
constexpr uint32_t kGiPixel=48;
constexpr uint32_t kGiMagic=0x53474933u; // "SGI3"
constexpr uint32_t kGiMaxHistory=32u;
// One descriptor set per recorded frame: a set in flight is never rewritten.
constexpr uint32_t kGiSets=4u;
constexpr VkDeviceSize kGiDummyBytes=4096u;
constexpr uint32_t kGiBindingCount=22u; // 0..22 without 13
void giBarrier(VkCommandBuffer cmd,VkBuffer buffer,VkAccessFlags src,VkAccessFlags dst,
               VkPipelineStageFlags from,VkPipelineStageFlags to) {
    VkBufferMemoryBarrier b{}; b.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask=src; b.dstAccessMask=dst;
    b.srcQueueFamilyIndex=b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    b.buffer=buffer; b.size=VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd,from,to,0,0,nullptr,1,&b,0,nullptr);
}
bool giPipeline(VkDevice device,VkPipelineLayout layout,const std::string& path,
                VkPipeline& pipeline,std::string& error) {
    if (pipeline) return true;
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    if (!file) {error="missing shader: "+path;return false;}
    const auto size=file.tellg();
    if (size<=0 || size_t(size)%4) {error="invalid SPIR-V: "+path;return false;}
    std::vector<uint32_t> words(size_t(size)/4);
    file.seekg(0);file.read(reinterpret_cast<char*>(words.data()),size);
    if (!file || words[0]!=0x07230203u) {error="invalid SPIR-V: "+path;return false;}
    VkShaderModuleCreateInfo mi{};mi.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    mi.codeSize=words.size()*4;mi.pCode=words.data();VkShaderModule module=VK_NULL_HANDLE;
    if (vkCreateShaderModule(device,&mi,nullptr,&module)!=VK_SUCCESS) {error="screen GI shader module failed";return false;}
    VkComputePipelineCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.layout=layout;ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=module;ci.stage.pName="main";
    const auto result=vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&ci,nullptr,&pipeline);
    vkDestroyShaderModule(device,module,nullptr);
    if (result!=VK_SUCCESS) {pipeline=VK_NULL_HANDLE;error="screen GI pipeline creation failed";return false;}
    return true;
}
}
// Same order as the `GiStats` block in screen_gi_stats.glsl.
struct GiStatsBlock {
    uint32_t visSumQ, visCount, fullConf, anyConf, sampled, lumSumQ, visFilled,
        temporalSampled, historyLenQ, rejected, traceSampled, probeEnds, farRays,
        reserved0, reserved1, reserved2;
};
static_assert(sizeof(GiStatsBlock)==64,"GiStats shader block ABI");

class ScreenGiResources {
public:
    VulkanRT::BufferHandle output{},raw{},history[2]{},frame{},dummy{},counters{},stats{};
    // Bir kare gecikmeli okuma burada saklanir; `screenGiStatus()` const oldugu
    // icin ve GPU'yu BEKLETMEDEN okundugu icin.
    mutable RayFusion::ScreenGiMeasurement measurement{};
    VkDescriptorSetLayout setLayout=VK_NULL_HANDLE;
    VkDescriptorPool pool=VK_NULL_HANDLE;
    VkDescriptorSet sets[kGiSets]{};
    VkPipelineLayout layout=VK_NULL_HANDLE;
    VkPipeline trace=VK_NULL_HANDLE,temporal=VK_NULL_HANDLE,filter=VK_NULL_HANDLE;
    VkDescriptorSet consumerSet=VK_NULL_HANDLE;
    VkBuffer consumerBuffer=VK_NULL_HANDLE;
    uint32_t width=0,height=0,traceWidth=0,traceHeight=0,textureCount=1,lightCount=0,emissiveCount=0;
    uint32_t serial=0;        // recorded frames: selects set and history side
    uint32_t stillFrames=0;   // frames since a reset, camera move or light change
    bool prepared=false,recorded=false,outputReady=false,dummyCleared=false,historyValid=false;
    // What the history was rendered with.
    float prevViewProj[16]{};
    float prevEye[3]{},prevForward[3]{};
    float prevLighting[5]{}; // sun direction xyz, sun intensity, env intensity
    float prevLamps[2]{};    // energy sum, position sum
    uint32_t prevLampCount=0;
    std::string reason="not prepared";
};

RayFusion::ScreenGiStatus VulkanBackendAdapter::screenGiStatus() const {
    RayFusion::ScreenGiStatus out;out.settings=m_screenGiSettings;
    out.supported=m_device && m_device->isInitialized() &&
        m_device->getCapabilities().supportsRayQuery;
    if (!out.supported) out.reason="hardware ray query required";
    else if (!out.settings.enabled) out.reason="disabled";
    else if (m_viewportMode!=ViewportMode::MaterialPreview ||
        ::render_settings.material_preview_lighting_preset!=MaterialPreviewLightingPreset::Scene)
        out.reason="requires material viewport and scene lighting";
    else if (m_screenGi) {
        const auto& s=*m_screenGi;
        out.ready=s.prepared && s.recorded;
        out.width=s.width;out.height=s.height;
        out.traceWidth=s.traceWidth;out.traceHeight=s.traceHeight;
        const uint64_t pixels = static_cast<uint64_t>(s.traceWidth) * s.traceHeight;
        out.primaryRayBudget = out.ready ? ((pixels + 1u) / 2u) * out.settings.samples : 0u;
        out.reason=s.reason;
        // ★★ BEKLEMEDEN okunur: deger en son tamamlanan karenindir. Bir kare
        //   gecikme, olcum icin kabul edilebilir; kareyi durdurmak degildir.
        if (out.ready && s.stats.buffer) {
            GiStatsBlock blk{};
            m_device->downloadBuffer(s.stats,&blk,sizeof(blk));
            if (blk.sampled>0u) {
                auto& m=s.measurement;
                m.measured=true;
                m.stats_pixels=blk.sampled;
                m.mean_sky_visibility=blk.visCount>0u
                    ? float(blk.visSumQ)/(4096.0f*float(blk.visCount)) : 0.0f;
                m.full_confidence_fraction=float(blk.fullConf)/float(blk.sampled);
                m.any_confidence_fraction=float(blk.anyConf)/float(blk.sampled);
                m.mean_gi_luminance=float(blk.lumSumQ)/(1024.0f*float(blk.sampled));
                m.visibility_coverage=float(blk.visCount)/float(blk.sampled);
                // ★★★ AYRI bir oran, `visibility_coverage`a KATILMAZ. Ikisini
                //   toplamak, doldurmanin ne kadar is yaptigini gorunmez
                //   yapardi -- ve bir duzeltmenin kendi olcu aletini bozmasi
                //   bu depoda tekrar eden bir hata sinifi.
                m.visibility_filled_fraction=float(blk.visFilled)/float(blk.sampled);
                if (blk.temporalSampled>0u) {
                    m.mean_history_length=float(blk.historyLenQ)/(16.0f*float(blk.temporalSampled));
                    m.rejected_fraction=float(blk.rejected)/float(blk.temporalSampled);
                }
                if (blk.traceSampled>0u) {
                    const float rays=float(blk.traceSampled)*float(out.settings.samples);
                    m.probe_ray_fraction=float(blk.probeEnds)/rays;
                    m.far_ray_fraction=float(blk.farRays)/rays;
                }
            }
        }
        out.measurement=s.measurement;
    }
    return out;
}
bool VulkanBackendAdapter::setScreenGi(const RayFusion::ScreenGiSettings& settings,std::string& error) {
    if (!RayFusion::validateScreenGi(settings,error)) return false;
    if (settings.enabled && !screenGiStatus().supported) {error="screen GI is unsupported on this backend";return false;}
    m_screenGiSettings=settings;
    // Also reached on project load and project.new (raster quality revision).
    if (m_screenGi) {m_screenGi->prepared=false;m_screenGi->recorded=false;m_screenGi->historyValid=false;
        m_screenGi->stillFrames=0;m_screenGi->reason="waiting for next raster frame";}
    m_interactiveViewport.dirty=true;
    return true;
}
bool VulkanBackendAdapter::screenGiPending() const {
    return m_screenGiSettings.enabled && m_screenGi && m_screenGi->recorded &&
        m_screenGi->stillFrames<kGiMaxHistory;
}

// Called on EVERY material frame, before any RT-shadow early return. This
// clears stale GI even when shadows, resources, scene or lighting become invalid.
void VulkanBackendAdapter::resetScreenGiFrame(VkCommandBuffer cmd,uint32_t width,uint32_t height) {
    if (!m_device || !cmd) return;
    if (!m_screenGi) m_screenGi=std::make_shared<ScreenGiResources>();
    auto& s=*m_screenGi;
    const uint32_t scale=(std::max)(m_screenGiSettings.resolutionScale,1u);
    const uint32_t traceWidth=(width+scale-1u)/scale,traceHeight=(height+scale-1u)/scale;
    // A material frame that recorded no GI, or a new size, ends the history.
    if (!s.recorded || s.width!=width || s.height!=height ||
        s.traceWidth!=traceWidth || s.traceHeight!=traceHeight) {
        s.historyValid=false;s.stillFrames=0;
    }
    s.prepared=false;s.recorded=false;s.outputReady=false;
    s.width=width;s.height=height;s.traceWidth=traceWidth;s.traceHeight=traceHeight;
    s.reason=m_screenGiSettings.enabled?"depth or scene AS preparation unavailable":"disabled";
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(m_device->getPhysicalDevice(),&props);
    const VkDeviceSize requested=kGiHeader+uint64_t(traceWidth)*traceHeight*kGiPixel;
    const bool fits=requested<=props.limits.maxStorageBufferRange && width && height;
    const VkDeviceSize bytes=m_screenGiSettings.enabled && fits?requested:kGiHeader;
    if (!s.output.buffer || s.output.size<bytes) {
        drainInteractiveViewportInFlight();
        s.consumerBuffer=VK_NULL_HANDLE;
        if (s.output.buffer) m_device->destroyBuffer(s.output);
        VulkanRT::BufferCreateInfo ci;ci.size=bytes;ci.location=VulkanRT::MemoryLocation::GPU_ONLY;
        ci.usage=VulkanRT::BufferUsage::STORAGE|VulkanRT::BufferUsage::TRANSFER_DST;
        s.output=m_device->createBuffer(ci);
    }
    s.outputReady=s.output.buffer && fits && s.output.size>=requested;
    if (!fits) s.reason="screen GI image exceeds storage-buffer range or is empty";
    if (!s.output.buffer) s.reason="screen GI output allocation failed";
    VkDescriptorBufferInfo info{};
    info.buffer=s.output.buffer?s.output.buffer:m_interactiveViewport.materialPreviewSceneGlobals.buffer;
    info.range=VK_WHOLE_SIZE;
    if (info.buffer && m_interactiveViewport.materialPreviewDescSet &&
        (s.consumerSet!=m_interactiveViewport.materialPreviewDescSet || s.consumerBuffer!=info.buffer)) {
        drainInteractiveViewportInFlight();
        VkWriteDescriptorSet write{};write.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet=m_interactiveViewport.materialPreviewDescSet;write.dstBinding=24;
        write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;write.descriptorCount=1;write.pBufferInfo=&info;
        vkUpdateDescriptorSets(m_device->getDevice(),1,&write,0,nullptr);
        s.consumerSet=write.dstSet;s.consumerBuffer=info.buffer;
    }
    if (!s.output.buffer) return;
    giBarrier(cmd,s.output.buffer,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT);
    const uint32_t zero[kGiHeader/4]{};
    vkCmdUpdateBuffer(cmd,s.output.buffer,0,kGiHeader,zero);
    giBarrier(cmd,s.output.buffer,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

void VulkanBackendAdapter::prepareScreenGiFrame() {
    if (!allowsPresentationRayFusionAS() || !m_screenGiSettings.enabled ||
        !m_screenGi || !m_screenGi->outputReady) {
        return;
    }
    auto& s=*m_screenGi;
    VkImageView envView=VK_NULL_HANDLE;VkSampler envSampler=VK_NULL_HANDLE;
    if (!getMaterialPreviewEnvRadiance(envView,envSampler)) {s.reason="environment radiance is unavailable";return;}
    if (!m_interactiveViewport.depthImage.view || !m_interactiveViewport.postSampler) {s.reason="depth unavailable";return;}
    prepareRayFusionBounce(); // canonical flat hit/material/light service, independent of probe enable
    VulkanRT::BufferHandle bounce[4]{};  // hits, materials, lights, emissive triangles
    const auto status=rayFusionBounceStatus();
    if (!status.ready || !rayFusionBounceBuffers(bounce)) {s.reason="flat bounce tables are unavailable";return;}
    if (status.unsupportedMaterials || status.unsupportedLights) {
        // Per-pixel fallback is used for unsupported hit BSDFs; expose limitations below.
        s.reason="unsupported hits use existing ambient; bounce supports scene point/directional lights";
    }
    s.lightCount=status.lights;
    // ★★ Emissive ucgen SAYISI, `emissiveTriangles` -- CPU tablosunun boyu.
    //   0 ise shader hem NEE'yi hem emission bastirmasini kapatir.
    s.emissiveCount=status.emissiveTriangles;
    const auto device=m_device->getDevice();
    VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(m_device->getPhysicalDevice(),&props);
    if (!s.setLayout) {
        s.textureCount=Backend::MaterialTextureBinding::pageCount(*m_device);
        // No sampled material slot may silently turn into a placeholder or scalar.
        if (props.limits.maxPushConstantsSize<sizeof(GiPush)) {s.reason="screen GI push constants unsupported";return;}
        // 0 AS, 1 raw, 2 env, 3 depth, 4-6 hits/materials/lights, 7+14 texture
        // pages, 8 counters, 9 terrain layers, 10-11 previous probe bounce,
        // 12 emissives, 15 spheres, 16/17 history write/read, 18 output,
        // 19 stats, 20 frame block, 21-22 probe field.
        VkDescriptorSetLayoutBinding bindings[kGiBindingCount]{};
        uint32_t count=0;
        for (uint32_t i=0;i<=22u;++i) {
            if (i==13u) continue;
            auto& binding=bindings[count++];
            binding.binding=i;binding.descriptorCount=1;
            binding.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;
            binding.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            if (i==0u) binding.descriptorType=VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            if (i==2u || i==3u) binding.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            if (i==7u) binding=Backend::MaterialTextureBinding::pagesBinding(*m_device,7,VK_SHADER_STAGE_COMPUTE_BIT);
            if (i==14u) binding=Backend::MaterialTextureBinding::refTableBinding(14,VK_SHADER_STAGE_COMPUTE_BIT);
        }
        VkDescriptorSetLayoutCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount=count;ci.pBindings=bindings;
        if (vkCreateDescriptorSetLayout(device,&ci,nullptr,&s.setLayout)!=VK_SUCCESS) {s.reason="screen GI descriptor layout failed";return;}
    }
    // Material slots reach the shader through the slot->ref table (binding 14).
    if (!s.pool) {
        VkDescriptorPoolSize pages=Backend::MaterialTextureBinding::pagesPoolSize(*m_device, 2u);
        pages.descriptorCount*=kGiSets;
        VkDescriptorPoolSize sizes[]={{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,kGiSets},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,20u*kGiSets},pages};
        VkDescriptorPoolCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        ci.maxSets=kGiSets;ci.poolSizeCount=3;ci.pPoolSizes=sizes;
        if (vkCreateDescriptorPool(device,&ci,nullptr,&s.pool)!=VK_SUCCESS) {s.reason="screen GI descriptor pool failed";return;}
    }
    if (!s.sets[0]) {
        VkDescriptorSetLayout layouts[kGiSets];
        for (auto& layout:layouts) layout=s.setLayout;
        VkDescriptorSetAllocateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ci.descriptorPool=s.pool;ci.descriptorSetCount=kGiSets;ci.pSetLayouts=layouts;
        if (vkAllocateDescriptorSets(device,&ci,s.sets)!=VK_SUCCESS) {s.reason="screen GI descriptor allocation failed";s.sets[0]=VK_NULL_HANDLE;return;}
    }
    if (!s.layout) {
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(GiPush)};
        VkPipelineLayoutCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        ci.setLayoutCount=1;ci.pSetLayouts=&s.setLayout;ci.pushConstantRangeCount=1;ci.pPushConstantRanges=&range;
        if (vkCreatePipelineLayout(device,&ci,nullptr,&s.layout)!=VK_SUCCESS) {s.reason="screen GI pipeline layout failed";return;}
    }
    if (!giPipeline(device, s.layout,
                    m_rayFusionShaderDir + Backend::MaterialTextureBinding::shaderName(
                        *m_device, "/screen_gi_trace.spv"), s.trace, s.reason) ||
        !giPipeline(device, s.layout,
                    m_rayFusionShaderDir + "/screen_gi_temporal.spv", s.temporal, s.reason) ||
        !giPipeline(device, s.layout,
                    m_rayFusionShaderDir + "/screen_gi_filter.spv", s.filter, s.reason)) return;
    auto allocate=[&](VulkanRT::BufferHandle& b,VkDeviceSize bytes,bool transferDst=false) {
        if (b.buffer && b.size>=bytes) return true;
        if (b.buffer) {drainInteractiveViewportInFlight();m_device->destroyBuffer(b);}
        VulkanRT::BufferCreateInfo ci;ci.size=bytes;ci.location=VulkanRT::MemoryLocation::GPU_ONLY;
        ci.usage=transferDst?VulkanRT::BufferUsage::STORAGE|VulkanRT::BufferUsage::TRANSFER_DST
                            :VulkanRT::BufferUsage::STORAGE;
        b=m_device->createBuffer(ci);
        return b.buffer!=VK_NULL_HANDLE;
    };
    const VkDeviceSize pixels=kGiHeader+uint64_t(s.traceWidth)*s.traceHeight*kGiPixel;
    const bool hadDummy=s.dummy.buffer!=VK_NULL_HANDLE;
    if (!allocate(s.raw,pixels) || !allocate(s.history[0],pixels) || !allocate(s.history[1],pixels) ||
        !allocate(s.frame,sizeof(GiFrameData),true) || !allocate(s.dummy,kGiDummyBytes,true) ||
        !allocate(s.counters,sizeof(RayFusion::BounceCounters))) {
        s.reason="screen GI scratch allocation failed";return;
    }
    if (!hadDummy) s.dummyCleared=false;
    // ★★★ Olcum tamponu HOST-VISIBLE: `downloadBuffer` onu dogrudan map eder,
    //   yani staging kopyasi, submit ve fence YOK. Bedeli bir kare gecikmedir
    //   ve o bedel bilincli: kareyi durduran bir enstruman, olctugu seyi
    //   degistirir.
    if (!s.stats.buffer) {
        VulkanRT::BufferCreateInfo sci;sci.size=sizeof(GiStatsBlock);
        sci.location=VulkanRT::MemoryLocation::GPU_TO_CPU;
        sci.usage=VulkanRT::BufferUsage::STORAGE|VulkanRT::BufferUsage::TRANSFER_DST;
        s.stats=m_device->createBuffer(sci);
    }
    if (!s.stats.buffer) {s.reason="screen GI stats allocation failed";return;}
    VkDescriptorImageInfo env{envSampler,envView,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo depth{m_interactiveViewport.postSampler,m_interactiveViewport.depthImage.view,VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    Backend::MaterialTextureBinding::Descriptors textures;
    if (!Backend::MaterialTextureBinding::collect(*m_device,m_textureStorage,textures)) {
        s.reason="material texture pages unavailable";return;
    }
    const VkAccelerationStructureKHR tlas = allowsPresentationRayFusionAS()
        ? m_device->getTLASHandle()
        : VK_NULL_HANDLE;
    VkWriteDescriptorSetAccelerationStructureKHR as{};as.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    as.accelerationStructureCount=1;as.pAccelerationStructures=&tlas;
    const VkBuffer sphereBuf = rayFusionSphereSsboBuffer();
    // The far cache. Without a live probe field a zeroed buffer reads "inactive".
    VkBuffer probeTexels=VK_NULL_HANDLE,probeGrid=VK_NULL_HANDLE;
    ProbeTraceBridge::getLiveFieldBuffers(this,probeTexels,probeGrid);
    if (!probeTexels || !probeGrid) probeTexels=probeGrid=s.dummy.buffer;
    const VkBuffer terrain=(m_device->m_terrainLayerBuffer.buffer && m_device->m_terrainLayerCount>0u)
        ? m_device->m_terrainLayerBuffer.buffer : s.dummy.buffer;
    const uint32_t side=s.serial&1u;
    VkBuffer buffers[23]{};
    buffers[1]=s.raw.buffer;
    buffers[4]=bounce[0].buffer;buffers[5]=bounce[1].buffer;buffers[6]=bounce[2].buffer;
    buffers[8]=s.counters.buffer;buffers[9]=terrain;
    buffers[10]=probeTexels;buffers[11]=probeGrid;
    buffers[12]=bounce[3].buffer;
    buffers[15]=sphereBuf != VK_NULL_HANDLE ? sphereBuf : s.counters.buffer;
    buffers[16]=s.history[side].buffer;buffers[17]=s.history[1u-side].buffer;
    buffers[18]=s.output.buffer;buffers[19]=s.stats.buffer;buffers[20]=s.frame.buffer;
    buffers[21]=probeTexels;buffers[22]=probeGrid;
    VkDescriptorBufferInfo bufferInfos[23]{};
    VkWriteDescriptorSet writes[kGiBindingCount]{};
    const VkDescriptorSet set=s.sets[s.serial%kGiSets];
    uint32_t count=0;
    for (uint32_t i=0;i<=22u;++i) {
        if (i==7u || i==13u || i==14u) continue;
        auto& write=writes[count++];
        write.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;write.dstSet=set;
        write.dstBinding=i;write.descriptorCount=1;
        write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        if (i==0u) {
            write.descriptorType=VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;write.pNext=&as;
        } else if (i==2u || i==3u) {
            write.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            write.pImageInfo=i==2u?&env:&depth;
        } else {
            bufferInfos[i]={buffers[i],0,VK_WHOLE_SIZE};
            if (i==15u && sphereBuf != VK_NULL_HANDLE) bufferInfos[i].range=rayFusionSphereSsboSize();
            write.pBufferInfo=&bufferInfos[i];
        }
    }
    {
        VkWriteDescriptorSet textureWrites[2];
        Backend::MaterialTextureBinding::makeWrites(set,7,14,textures,textureWrites);
        writes[count++]=textureWrites[0];
        writes[count++]=textureWrites[1];
    }
    vkUpdateDescriptorSets(device,count,writes,0,nullptr);
    s.prepared=true;
    s.reason = "checkerboard contact GI up to 3 m, cached hits and probe fallback";
}

// Depth is already shader-readable inside recordRtShadowPass. No extra raster
// pass or CPU readback. Trace -> temporal -> spatial filter.
void VulkanBackendAdapter::recordScreenGi(VkCommandBuffer cmd,const Matrix4x4& viewProj) {
    if (!m_screenGi || !m_screenGi->prepared) {
        markRasterStage(cmd,RasterStage::ScreenGiTrace,false);
        markRasterStage(cmd, RasterStage::ScreenGiTemporal, false);
        markRasterStage(cmd,RasterStage::ScreenGiFilter,false);
        return;
    }
    auto& s=*m_screenGi;
    GiPush push{};const auto inv=viewProj.inverse();
    for (int c=0;c<4;++c) for (int r=0;r<4;++r) push.invViewProj[c*4+r]=float(inv.m[r][c]);
    push.params[0]=float(s.emissiveCount);
    push.params[1]=m_screenGiSettings.nearDistance;
    push.params[2]=m_screenGiSettings.maxDistance;
    push.params[3]=float(m_device->m_terrainLayerCount);
    // Only a recorded GI frame advances the checkerboard phase.
    push.params2[0] = static_cast<float>(s.serial % 4096u);
    const float envIntensity=m_cachedWorld.mode==WORLD_MODE_HDRI?(std::max)(m_cachedWorld.env_intensity,0.0f):1.0f;
    push.params2[1]=envIntensity;
    const auto status = rayFusionBounceStatus();
    uint32_t packedLightsHair = (status.lights & 0xFFFFu) | ((status.hairMaterials & 0xFFFFu) << 16u);
    std::memcpy(&push.params2[2], &packedLightsHair, sizeof(float));
    push.params2[3]=float(s.textureCount);
    push.shape[0]=s.traceWidth;push.shape[1]=s.traceHeight;
    push.shape[2]=m_screenGiSettings.samples;push.shape[3]=m_screenGiSettings.filterRadius;
    push.full[0]=s.width;push.full[1]=s.height;
    push.full[2]=(std::max)(m_screenGiSettings.resolutionScale,1u);

    // World size of one full-res pixel, from the matrix that rasterizes it.
    const auto rowLength=[&](int row) {
        return float(std::sqrt(viewProj.m[row][0]*viewProj.m[row][0]+viewProj.m[row][1]*viewProj.m[row][1]+
                               viewProj.m[row][2]*viewProj.m[row][2]));
    };
    const bool perspective=rowLength(3)>0.5f;
    const float pixelSize=2.0f/((std::max)(rowLength(1),1e-6f)*float((std::max)(s.height,1u)));

    // What would make the history wrong as a whole.
    const float eye[3]={float(m_rasterCullCameraPosition.x),float(m_rasterCullCameraPosition.y),
                        float(m_rasterCullCameraPosition.z)};
    float forward[3];
    {
        const int row=perspective?3:2;
        const float length=(std::max)(rowLength(row),1e-6f);
        for (int i=0;i<3;++i) forward[i]=float(viewProj.m[row][i])/length;
    }
    float moved2=0.0f,facing=0.0f;
    for (int i=0;i<3;++i) {
        moved2+=(eye[i]-s.prevEye[i])*(eye[i]-s.prevEye[i]);
        facing+=forward[i]*s.prevForward[i];
    }
    const bool cameraCut=moved2>16.0f || facing<0.7f;
    const float lighting[5]={m_cachedWorld.nishita.sun_direction.x,m_cachedWorld.nishita.sun_direction.y,
        m_cachedWorld.nishita.sun_direction.z,m_cachedWorld.nishita.sun_intensity,envIntensity};
    float lamps[2]={0.0f,0.0f};
    uint32_t lampCount=0;
    for (const auto& light:m_cachedLights) {
        if (!light) continue;
        ++lampCount;
        lamps[0]+=float(light->color.x+light->color.y+light->color.z)*light->intensity;
        lamps[1]+=float(light->position.x+light->position.y*3.0f+light->position.z*7.0f);
    }
    const auto differs=[](float a,float b) {
        return std::fabs(a-b)>0.05f*(std::max)(std::fabs(a),std::fabs(b))+1e-3f;
    };
    float sunDot=0.0f,sunLength=0.0f;
    for (int i=0;i<3;++i) {sunDot+=lighting[i]*s.prevLighting[i];sunLength+=lighting[i]*lighting[i];}
    const bool lightingChanged=(sunLength>0.5f && sunDot<0.9999f) ||
        differs(lighting[3],s.prevLighting[3]) || differs(lighting[4],s.prevLighting[4]) ||
        lampCount!=s.prevLampCount || differs(lamps[0],s.prevLamps[0]) ||
        std::fabs(lamps[1]-s.prevLamps[1])>0.05f;
    const bool history=s.historyValid && !cameraCut;

    GiFrameData frame{};
    std::memcpy(frame.prevViewProj,s.prevViewProj,sizeof(frame.prevViewProj));
    for (int i=0;i<3;++i) frame.eye[i]=eye[i];
    frame.eye[3]=history?1.0f:0.0f;
    frame.footprint[0]=perspective?pixelSize:0.0f;
    frame.footprint[1]=perspective?0.0f:pixelSize;
    frame.footprint[2]=float(kGiMaxHistory);
    frame.footprint[3]=history && lightingChanged?4.0f:0.0f;

    if (!s.dummyCleared) {
        vkCmdFillBuffer(cmd,s.dummy.buffer,0,VK_WHOLE_SIZE,0u);
        giBarrier(cmd,s.dummy.buffer,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        s.dummyCleared=true;
    }
    giBarrier(cmd,s.frame.buffer,VK_ACCESS_SHADER_READ_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdUpdateBuffer(cmd,s.frame.buffer,0,sizeof(frame),&frame);
    giBarrier(cmd,s.frame.buffer,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    // Olcum sayaclarini SIFIRLA. Her kare bastan sayilir; birikmis bir toplam
    // "bu karede ne oldu"yu degil "uygulama acildigindan beri ne oldu"yu
    // raporlardi ve ikisi ayni sayiya benzer.
    if (s.stats.buffer) {
        const GiStatsBlock zeroStats{};
        giBarrier(cmd,s.stats.buffer,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_HOST_READ_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_HOST_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT);
        vkCmdUpdateBuffer(cmd,s.stats.buffer,0,sizeof(GiStatsBlock),&zeroStats);
        giBarrier(cmd,s.stats.buffer,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    // The previous frame's dispatches may still be running on this queue.
    const uint32_t side=s.serial&1u;
    for (VkBuffer buffer:{s.raw.buffer,s.history[0].buffer,s.history[1].buffer}) {
        giBarrier(cmd,buffer,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    const VkDescriptorSet set=s.sets[s.serial%kGiSets];
    const uint32_t groupsX=(s.traceWidth+7)/8,groupsY=(s.traceHeight+7)/8;
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.layout,0,1,&set,0,nullptr);
    vkCmdPushConstants(cmd,s.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(push),&push);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.trace);
    vkCmdDispatch(cmd,groupsX,groupsY,1);
    giBarrier(cmd,s.raw.buffer,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    markRasterStage(cmd,RasterStage::ScreenGiTrace,true);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.temporal);
    vkCmdDispatch(cmd,groupsX,groupsY,1);
    giBarrier(cmd,s.history[side].buffer,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    markRasterStage(cmd, RasterStage::ScreenGiTemporal, true);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.filter);
    vkCmdDispatch(cmd,groupsX,groupsY,1);
    giBarrier(cmd,s.output.buffer,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT);
    struct { uint32_t meta[4]; float gate[4]; } header{
        {kGiMagic,s.traceWidth,s.traceHeight,push.full[2]},
        {frame.footprint[0],frame.footprint[1],0.0f,0.0f}};
    static_assert(sizeof(header)==kGiHeader,"screen GI header ABI");
    vkCmdUpdateBuffer(cmd,s.output.buffer,0,kGiHeader,&header);
    giBarrier(cmd,s.output.buffer,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    if (s.stats.buffer)
        giBarrier(cmd,s.stats.buffer,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT);
    markRasterStage(cmd,RasterStage::ScreenGiFilter,true);

    for (int c=0;c<4;++c) for (int r=0;r<4;++r) s.prevViewProj[c*4+r]=float(viewProj.m[r][c]);
    for (int i=0;i<3;++i) {s.prevEye[i]=eye[i];s.prevForward[i]=forward[i];}
    for (int i=0;i<5;++i) s.prevLighting[i]=lighting[i];
    s.prevLamps[0]=lamps[0];s.prevLamps[1]=lamps[1];s.prevLampCount=lampCount;
    if (!history || lightingChanged || moved2>1e-6f || facing<0.999999f) s.stillFrames=0;
    else if (s.stillFrames<kGiMaxHistory) ++s.stillFrames;
    s.historyValid=true;
    ++s.serial;
    s.recorded=true;
}
void VulkanBackendAdapter::destroyScreenGi() {
    if (!m_screenGi || !m_device) return;
    auto& s=*m_screenGi;const auto device=m_device->getDevice();
    if (s.trace) vkDestroyPipeline(device,s.trace,nullptr);
    if (s.temporal) vkDestroyPipeline(device,s.temporal,nullptr);
    if (s.filter) vkDestroyPipeline(device,s.filter,nullptr);
    if (s.layout) vkDestroyPipelineLayout(device,s.layout,nullptr);
    if (s.pool) vkDestroyDescriptorPool(device,s.pool,nullptr);
    if (s.setLayout) vkDestroyDescriptorSetLayout(device,s.setLayout,nullptr);
    for (auto b:{&s.raw,&s.history[0],&s.history[1],&s.frame,&s.dummy,&s.output,&s.counters,&s.stats})
        if (b->buffer) m_device->destroyBuffer(*b);
    m_screenGi.reset();
}
}
