// Same-frame per-light shadow service. Flat TLAS hit data, shared raster UV policy.
#include "Backend/VulkanTlasGeneration.h"
#include "RayFusionShadowInstances.h"
#include "RayFusionReceiverDepth.h"
#include "RayFusionUpload.h"
#include "PerfProfile.h"
#include "Viewport/RasterControls.h"
#include "RayFusion/ShadowDiagnostics.h"
#include "LightInfluence.h"
#include "Backend/VulkanBackend.h"
#include "Backend/VulkanMaterialTextureBinding.h"
#include "Backend/VulkanMaterialTextureStorage.h"
#include "Viewport/RasterImageBarrier.h"
#include "RayFusion/ProbeBounce.h"
#include "globals.h"
#include "Light.h"
#include "SpotLight.h"
#include "AreaLight.h"
#include "FoliageWindSystem.h"
#include "Backend/ObjectRayVisibility.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

namespace Backend {
namespace {
struct alignas(16) RtShadowLight {
    float positionType[4]{};
    float toLight[4]{};
    // LightInfluence::GpuEntry (sphere, boxMin, boxMax): pixels outside the
    // light's influence trace no ray for it.
    float sphere[4]{};
    float boxMin[4]{};
    float boxMax[4]{};
};
static_assert(sizeof(RtShadowLight) == 80u, "RT shadow light ABI (rayfusion_rt_shadow.comp ShadowLight)");

struct alignas(16) RtShadowPush {
    float invViewProj[16];
    float eyeRadius[4];
    float params[4];
    uint32_t flags[4];
    uint32_t volumeMeta[4];
};
static_assert(sizeof(RtShadowPush) == 128u, "RT shadow push ABI");
// material_preview_rt_shadow.glsl: uvec4 rtShadowMeta + uvec4 rtShadowCoverage.
constexpr uint32_t kRtShadowHeaderBytes = 32u;
void bufferBarrier(VkCommandBuffer cmd, VkBuffer buffer, VkAccessFlags src,
                   VkAccessFlags dst, VkPipelineStageFlags from, VkPipelineStageFlags to) {
    VkBufferMemoryBarrier b{};
    b.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask=src; b.dstAccessMask=dst;
    b.srcQueueFamilyIndex=b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    b.buffer=buffer; b.size=VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd,from,to,0,0,nullptr,1,&b,0,nullptr);
}
uint64_t rtShadowHashMix(uint64_t seed, const void* data, size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    size_t offset = 0;
    for (; offset + 8 <= size; offset += 8) {
        uint64_t word;
        std::memcpy(&word, bytes + offset, sizeof(word));
        seed = (seed ^ word) * 1099511628211ull;
        seed ^= seed >> 29;
    }
    if (offset < size) {
        uint64_t tail = 0;
        std::memcpy(&tail, bytes + offset, size - offset);
        seed = (seed ^ tail ^ (size - offset)) * 1099511628211ull;
        seed ^= seed >> 29;
    }
    return seed;
}
uint64_t rtShadowHashMix(uint64_t seed, uint64_t value) {
    return rtShadowHashMix(seed, &value, sizeof(value));
}
}
class MaterialPreviewRtShadowResources {
public:
    VkDescriptorSetLayout setLayout=VK_NULL_HANDLE;
    VkDescriptorPool pool=VK_NULL_HANDLE;
    VkDescriptorSet set=VK_NULL_HANDLE;
    VkPipelineLayout layout=VK_NULL_HANDLE;
    VkPipeline pipeline=VK_NULL_HANDLE;
    VkDescriptorSet consumerSet=VK_NULL_HANDLE;
    VkBuffer consumerBuffer=VK_NULL_HANDLE;
    VulkanRT::BufferHandle mask{}, hits{}, materials{}, lights{};
    uint32_t width=0, height=0, textureCount=1, instanceCount=0;
    VulkanBackendAdapter::RtShadowCoverage coverage{};
    bool prepared=false, recorded=false;
    bool giOnly = false;
    bool rasterAo = false;
    bool allOpaque = false;
    bool cpuTablesReady = false;
    uint64_t materialSignature = 0;
    std::vector<VulkanRT::VkGpuMaterialCore> materialsCpu;
    RayFusionShadowInstances shadowInstances;
    bool privateTlas = false;
    RayFusionReceiverDepth depthHistory;
    RayFusion::ShadowDiagnostics diagnostics;
    std::vector<RayFusion::HitInstance> hitsCpu, originalHits, uploadedHits, uploadedOriginal;
    std::string reason="not prepared";
    // Content of the uploaded tables and the descriptor set as last written.
    uint64_t tableSignature=0;     // buffers, descriptors, sizes: a change needs a drain
    uint64_t contentSignature=0;   // light/hit/material bytes: rewritten in place
    bool tableSignatureValid=false;
};

bool VulkanBackendAdapter::ensureRtShadowResources(uint32_t width, uint32_t height) {
    if (!m_device || !m_device->isInitialized()) return false;
    if (!m_rtShadow) m_rtShadow=std::make_shared<MaterialPreviewRtShadowResources>();
    auto& s=*m_rtShadow;
    VkDevice vk=m_device->getDevice();
    // ★ Baslik IKI uvec4: metadata (magic,w,h,birincil isik) + coverage
    //   (sahne isigi bit maskesi, dunya gunesi bayragi). std430'da pixels[]
    //   bu yuzden 32. bayttan baslar -- shader'daki ile TEK sayi.
    const VkDeviceSize bytes = kRtShadowHeaderBytes + VkDeviceSize(width) * height * 8u
                             + RayFusionReceiverDepth::bytes + sizeof(s.depthHistory.limits);
    if (!s.mask.buffer || s.mask.size<bytes) {
        drainInteractiveViewportInFlight();
        if (s.mask.buffer) m_device->destroyBuffer(s.mask);
        s.consumerBuffer=VK_NULL_HANDLE;
        VulkanRT::BufferCreateInfo ci;
        ci.size=bytes; ci.location=VulkanRT::MemoryLocation::GPU_ONLY;
        ci.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST |
                   VulkanRT::BufferUsage::TRANSFER_SRC;
        s.mask=m_device->createBuffer(ci);
        if (!s.mask.buffer) {s.reason="shadow buffer allocation failed";return false;}
    }
    if (!width || !height) return true; // disabled path only needs the inert header
    s.width=width; s.height=height;
    if (s.pipeline) return true;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(m_device->getPhysicalDevice(),&props);
    s.textureCount=Backend::MaterialTextureBinding::pageCount(*m_device);
    VkDescriptorSetLayoutBinding bindings[11]{};
    for(uint32_t i=0;i<11;++i) {
        bindings[i].binding=i; bindings[i].descriptorCount=1;
        bindings[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    bindings[0].descriptorType=VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    bindings[10].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    bindings[1].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[5]=Backend::MaterialTextureBinding::pagesBinding(
        *m_device, 5, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings[8]=Backend::MaterialTextureBinding::refTableBinding(8,VK_SHADER_STAGE_COMPUTE_BIT);
    if (!s.setLayout) {
        VkDescriptorSetLayoutCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount=11;ci.pBindings=bindings;
        if(vkCreateDescriptorSetLayout(vk,&ci,nullptr,&s.setLayout)!=VK_SUCCESS) {
            s.reason="shadow descriptor layout failed";return false;
        }
    }
    if(!s.pool) {
        VkDescriptorPoolSize sizes[]={{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,2},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,7},   // +1 slot->ref table, +1 RfSpheres
            Backend::MaterialTextureBinding::pagesPoolSize(*m_device, 1u)};
        VkDescriptorPoolCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        ci.maxSets=1;ci.poolSizeCount=3;ci.pPoolSizes=sizes;
        if(vkCreateDescriptorPool(vk,&ci,nullptr,&s.pool)!=VK_SUCCESS) {
            s.reason="shadow descriptor pool failed";return false;
        }
    }
    if(!s.set) {
        VkDescriptorSetAllocateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ci.descriptorPool=s.pool;ci.descriptorSetCount=1;ci.pSetLayouts=&s.setLayout;
        if(vkAllocateDescriptorSets(vk,&ci,&s.set)!=VK_SUCCESS) {
            s.reason="shadow descriptor allocation failed";return false;
        }
    }
    if(!s.layout) {
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(RtShadowPush)};
        VkPipelineLayoutCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        ci.setLayoutCount=1;ci.pSetLayouts=&s.setLayout;ci.pushConstantRangeCount=1;ci.pPushConstantRanges=&range;
        if(vkCreatePipelineLayout(vk,&ci,nullptr,&s.layout)!=VK_SUCCESS) {
            s.reason="shadow pipeline layout failed";return false;
        }
    }
    std::ifstream file(m_rayFusionShaderDir + Backend::MaterialTextureBinding::shaderName(
                           *m_device, "/rayfusion_rt_shadow.spv"),
                       std::ios::binary | std::ios::ate);
    if(!file) {s.reason="rayfusion_rt_shadow.spv missing; compile shaders";return false;}
    auto size=file.tellg();
    if(size<=0 || static_cast<size_t>(size)%4u) {s.reason="invalid shadow SPIR-V";return false;}
    std::vector<uint32_t> words(static_cast<size_t>(size)/4u);
    file.seekg(0);file.read(reinterpret_cast<char*>(words.data()),size);
    if(!file) {s.reason="shadow SPIR-V read failed";return false;}
    VkShaderModuleCreateInfo mi{};mi.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    mi.codeSize=words.size()*4u;mi.pCode=words.data();VkShaderModule module=VK_NULL_HANDLE;
    if(vkCreateShaderModule(vk,&mi,nullptr,&module)!=VK_SUCCESS) {s.reason="shadow shader module failed";return false;}
    VkComputePipelineCreateInfo ci{};ci.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;ci.stage.module=module;ci.stage.pName="main";ci.layout=s.layout;
    VkResult result=vkCreateComputePipelines(vk,VK_NULL_HANDLE,1,&ci,nullptr,&s.pipeline);
    vkDestroyShaderModule(vk,module,nullptr);
    if(result!=VK_SUCCESS) {s.pipeline=VK_NULL_HANDLE;s.reason="shadow compute pipeline failed";return false;}
    return true;
}

bool VulkanBackendAdapter::rtShadowCoveredLight(RtShadowCoverage& coverage,
                                                std::string& reason) const {
    // Same constant the cascade record array and the shader's meta.w use: the
    // world sun sits one slot past the last scene light. Spelling 32 here again
    // would be a second copy of a number that already lives in globals.h.
    static constexpr uint32_t kWorldSunSlot =
        static_cast<uint32_t>(::kMaterialPreviewMaxSceneLights);
    coverage = RtShadowCoverage{};
    coverage.primaryLight = kWorldSunSlot;
    reason.clear();
    if(!m_rtShadowAllowed){reason="disabled";return false;}
    if(!m_device || !m_device->isInitialized()){reason="no device";return false;}
    const auto& caps=m_device->getCapabilities();
    if(!caps.supportsRayQuery) {
        reason="ray query and descriptor indexing are required";return false;
    }
    if(m_viewportMode!=ViewportMode::MaterialPreview) {
        reason="material preview viewport is not active";return false;
    }
    if(::render_settings.material_preview_lighting_preset!=MaterialPreviewLightingPreset::Scene) {
        reason="requires scene lighting";return false;
    }
    if(m_rasterInstances.empty()){reason="no raster geometry";return false;}
    if(m_rtShadowHasMaterialPrograms) {
        reason="material graphs require cascade fallback; graph opacity prepass is unavailable";
        return false;
    }
    auto normalized=[](Vec3 v,Vec3& out)->bool{
        const float length=v.length();
        if(!std::isfinite(length) || length<1e-6f)return false;
        out=v*(1.0f/length);return true;
    };
    // Keep the visible-light index identical to the scene light packer.
    uint32_t index = 0;
    bool primary = false;
    for (const auto& light : m_cachedLights) {
        if (!light || !light->visible) {
            continue;
        }
        if (index >= kWorldSunSlot) {
            break;
        }
        if (!light->cast_shadows) {
            ++index;
            continue;
        }
        Vec3 toLight{};
        const bool directional = light->type() == LightType::Directional;
        const bool finitePosition = std::isfinite(light->position.x) &&
            std::isfinite(light->position.y) && std::isfinite(light->position.z);
        if (light->intensity > 0.0f &&
            (directional ? normalized(light->direction * -1.0f, toLight) : finitePosition)) {
            coverage.sceneLightMask |= (1u << index);
            if (!primary || directional) {
                coverage.primaryLight = index;
                coverage.toLight = toLight;
                primary = true;
            }
        }
        ++index;
    }
    if (coverage.sceneLightMask == 0u) {
        reason = "no valid scene light";
        return false;
    }
    return true;
}

// Resolve current CPU addresses and material cores under the render lock.
// No slot data, mapped writes, command recording or descriptor changes here.
bool VulkanBackendAdapter::collectRtShadowTables() {
    auto& s = *m_rtShadow;
    auto& hits = s.hitsCpu;
    if(!getRayFusionHitInstances(hits) || m_cachedGpuMaterials.empty()) {
        s.reason="flat hit/material tables are not ready";return false;
    }
    auto& materials = s.materialsCpu;
    materials.clear();
    materials.reserve(m_cachedGpuMaterials.size());
    s.allOpaque = true;
    for(const auto& material:m_cachedGpuMaterials) {
        VulkanRT::VkGpuMaterialCore core{};VulkanRT::VkGpuMaterialExt ext{};
        VulkanRT::splitGpuMaterial(material,core,ext);materials.push_back(core);
        const auto id=core.opacity_tex;
        if (id || !(core.opacity >= 1.0f)) {
            s.allOpaque = false;
        }
        // The shader reads opacity through the page arrays: a texture that is not
        // paged (uploaded after the last compaction) would read as missing.
        const auto texIt=id ? m_uploadedImages.find(id) : m_uploadedImages.end();
        if(id && (texIt==m_uploadedImages.end() || !m_textureStorage ||
            m_textureStorage->refFor(texIt->second)==Backend::MaterialTexturePages::kNoTexture)) {
            s.reason="opacity texture unavailable; using cascades";return false;
        }
    }
    // Hash the material prefix while the previous submission is in flight.
    // The light records complete this private signature during recording.
    s.materialSignature = rtShadowHashMix(1469598103934665603ull, materials.data(),
                                          materials.size() * sizeof(materials[0]));
    return true;
}

void VulkanBackendAdapter::prefetchRtShadowTables() {
    if (!m_rtShadow) {
        return;
    }
    auto& s = *m_rtShadow;
    // Replace even an unconsumed result after failed acquisition or fallback.
    s.cpuTablesReady = s.prepared && m_rtShadowAllowed && allowsPresentationRayFusionAS() &&
                       collectRtShadowTables();
}

bool VulkanBackendAdapter::prepareRtShadowFrame(
    VkCommandBuffer cmd, uint32_t width, uint32_t height, uint32_t frameSlot, bool eligible) {
    if(!m_device || !cmd) return false;
    resetScreenGiFrame(cmd,width,height);
    // Always publish an inert header, including after disable or failed preparation.
    // An allocated scene-global buffer is a safe descriptor fallback: its first
    // word is a light count (<=32), never the shadow magic 0x52545348.
    ensureRtShadowResources(0,0);
    if(!m_rtShadow) return false;
    auto& s = *m_rtShadow;
    s.prepared = false;
    s.recorded = false;
    s.giOnly = false;
    s.rasterAo = false;
    auto& stats = s.diagnostics;
    stats = {};
    if (const auto* geometry = shadowGeometry(m_rayFusionSceneAS.get(),
            m_device->motionInstanceSerial(), m_device->tlasInstanceCount())) {
        stats.tlasPatchedInstances = geometry->patched;
        stats.tlasReusedInstances = geometry->reused;
        stats.blasBytes = geometry->bytes;
        stats.blasBuilds = geometry->successfulBuilds;
        stats.blasFailures = geometry->failedBuilds;
        stats.groupPublications = geometry->nextPublication;
        stats.groupWidth = ShadowGroupPlan::width();
        stats.planReservedBytes = ShadowGroupPlan::allocated.load(std::memory_order_relaxed);
        const auto family = m_device->shadowTransferFamily();
        stats.transferMode = family == UINT32_MAX ? 0 :
                             family == m_device->getComputeQueueFamily() ? 1 : 2;
    }
    if ((RasterControls::read() & RasterControls::diagnostics) &&
        m_rasterGpuCullActive && m_rasterGpuCull) {
        for (uint32_t i = 0; i < m_rasterCullMeshCount; ++i) {
            RasterGpuCull::MeshResult result{};
            if (m_rasterGpuCull->readMeshResult(i, result)) {
                stats.scatterBandTrianglesSkipped += result.bandTrianglesSkipped;
                stats.scatterBandsSkipped += result.bandsSkipped;
                stats.scatterLod1Instances += result.lod1Instances;
                stats.scatterLod2Instances += result.lod2Instances;
            }
        }
    }
    RayFusion::ShadowSnapshots::instance().publish(this, stats);
    s.privateTlas = false;
    // ★★★ Cleared FIRST, set only on the success path below. Every early return
    //   in this function is a frame the ray pass does not own the light, and the
    //   cascade builder reads this next frame to decide whether to stand down.
    //   Clearing at the top means a return added later cannot forget to do it --
    //   the fail-safe direction is "draw the cascade", never "leave a hole".
    m_rtShadowCoveredLastFrame=false;
    auto bindConsumer=[&]() {
        VkDescriptorBufferInfo info{};
        info.buffer=s.mask.buffer?s.mask.buffer:m_interactiveViewport.materialPreviewSceneGlobals.buffer;
        info.range=VK_WHOLE_SIZE;
        if(!info.buffer || !m_interactiveViewport.materialPreviewDescSet)return;
        if(s.consumerSet==m_interactiveViewport.materialPreviewDescSet && s.consumerBuffer==info.buffer)return;
        drainInteractiveViewportInFlight();
        VkWriteDescriptorSet w{};w.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet=m_interactiveViewport.materialPreviewDescSet;w.dstBinding=23;
        w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;w.descriptorCount=1;w.pBufferInfo=&info;
        vkUpdateDescriptorSets(m_device->getDevice(),1,&w,0,nullptr);
        s.consumerSet=w.dstSet;s.consumerBuffer=info.buffer;
    };
    auto clearHeader=[&]() {
        if(!s.mask.buffer)return;
        bufferBarrier(cmd,s.mask.buffer,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT);
        const uint32_t header[8]={};
        vkCmdUpdateBuffer(cmd,s.mask.buffer,0,kRtShadowHeaderBytes,header);
        bufferBarrier(cmd,s.mask.buffer,VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    };
    // The header must be cleared on the FINAL allocation; do not replace a
    // buffer after recording commands that refer to it.
    if (!eligible || !rtShadowCoveredLight(s.coverage, s.reason)) {
#ifdef _WIN32
        // Reserve binding 23 before recording any command referencing it.
        // Depth-only raster never creates an RT pipeline, TLAS or light table.
        if (eligible && m_rasterDepthPrepassAllowed && width && height &&
            m_interactiveViewport.depthImage.image && s.mask.buffer) {
            const VkDeviceSize pairs = (VkDeviceSize(width) * height + 1u) / 2u;
            const VkDeviceSize bytes = kRtShadowHeaderBytes + pairs * 8u;
            if (s.mask.size < bytes) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(m_device->getPhysicalDevice(), &props);
                if (bytes <= props.limits.maxStorageBufferRange) {
                    VulkanRT::BufferCreateInfo ci;
                    ci.size = bytes;
                    ci.location = VulkanRT::MemoryLocation::GPU_ONLY;
                    ci.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST |
                               VulkanRT::BufferUsage::TRANSFER_SRC;
                    auto snapshot = m_device->createBuffer(ci);
                    if (snapshot.buffer) {
                        drainInteractiveViewportInFlight();
                        m_device->destroyBuffer(s.mask);
                        s.mask = snapshot;
                        s.consumerBuffer = VK_NULL_HANDLE;
                        s.tableSignatureValid = false;
                    }
                }
            }
            s.rasterAo = s.mask.size >= bytes;
        }
#endif
        bindConsumer();
        clearHeader();
        if (!eligible) {
            s.reason = "requires scene lighting, HDR and depth prepass";
            return false;
        }
        // Screen GI shares the readable depth interval, not the shadow mask.
        // A raster sun must not force the indirect pass off.
        if (m_screenGiSettings.enabled && allowsPresentationRayFusionAS() &&
            m_device->getCapabilities().supportsRayQuery &&
            m_interactiveViewport.depthImage.view && m_interactiveViewport.postSampler &&
            m_device->getTLASHandle() != VK_NULL_HANDLE) {
            RayFusionSceneASStatus status{};
            getRayFusionSceneASStatus(status);
            if (status.ready && !status.instances_skipped && !status.meshes_skipped) {
                prepareScreenGiFrame();
                s.giOnly = true;
                return true;
            }
        }
        return s.rasterAo;
    }
    // No unconditional drain here: it made every frame wait for the previous
    // one to leave the GPU (measured as ~24 ms of CPU inside the shadow_atlas
    // stage window with the atlas itself skipped). The tables and descriptors
    // below are rewritten, and the ring drained, only when their content
    // changed; see the table signature.
    const auto& caps=m_device->getCapabilities();
    if(!caps.supportsRayQuery) {
        s.reason="ray query and descriptor indexing are required";
        bindConsumer();clearHeader();return false;
    }
    const bool resources=ensureRtShadowResources(width,height);
    bindConsumer();clearHeader();
    if(!resources || !s.mask.buffer)return false;
    if(!m_interactiveViewport.depthImage.view || !m_interactiveViewport.postSampler) {
        s.reason="viewport depth image or sampler is not ready";return false;
    }
    VkAccelerationStructureKHR tlas = allowsPresentationRayFusionAS()
        ? m_device->getTLASHandle()
        : VK_NULL_HANDLE;
    RayFusionSceneASStatus as{};getRayFusionSceneASStatus(as);
    if(tlas == VK_NULL_HANDLE || !as.ready || as.instances_skipped || as.meshes_skipped) {
        s.reason="scene TLAS is missing or incomplete; using cascades";return false;
    }
    if(m_rtShadowHasMaterialPrograms) {
        s.reason="material graphs require cascade fallback; graph opacity prepass is unavailable";return false;
    }
    if (!s.cpuTablesReady && !collectRtShadowTables()) {
        return false;
    }
    s.cpuTablesReady = false;
    auto& hits = s.hitsCpu;
    auto& materials = s.materialsCpu;
    const auto* scene = shadowGeometry(m_rayFusionSceneAS.get(), m_device->motionInstanceSerial(),
                                       m_device->tlasInstanceCount());
    const bool wind = FoliageWindSystem::isRasterGpuWindEnabled() && m_foliageWindPlantCount;
    auto& shadow = s.shadowInstances;
    if (wind && (m_foliageWindTablesDirty || !m_rasterGpuCullActive || !m_rasterGpuCull ||
                 m_rasterGpuCull->windPlantCount() != m_foliageWindPlantCount)) {
        s.reason = "GPU wind state unavailable, using raster shadows";
        return false;
    }
    RtShadowLight shadowLights[32]{};
    std::array<float, 32> emitterRadii{};
    uint32_t lightIndex = 0;
    for (const auto& light : m_cachedLights) {
        if (!light || !light->visible) {
            continue;
        }
        if (lightIndex >= 32u) {
            break;
        }
        auto& record = shadowLights[lightIndex++];
        record.positionType[0] = light->position.x;
        record.positionType[1] = light->position.y;
        record.positionType[2] = light->position.z;
        record.positionType[3] = light->type() == LightType::Directional ? 1.0f : 0.0f;
        record.toLight[0] = -light->direction.x;
        record.toLight[1] = -light->direction.y;
        record.toLight[2] = -light->direction.z;
        // Negative type tags leave old shaders treating these as local lights.
        // Store a unit axis pointing back to the emitter and its angular cutoff.
        Vec3 axis = light->direction;
        float cutoff = -1.0f;
        if (const auto spot = std::dynamic_pointer_cast<SpotLight>(light)) {
            cutoff = std::cos(spot->getAngleDegrees() * (3.14159265358979323846f / 180.0f));
        } else if (const auto area = std::dynamic_pointer_cast<AreaLight>(light)) {
            axis = area->getU().cross(area->getV());
            // The longer half-diagonal also encloses skewed rectangles.
            const Vec3 u = area->getU() * (0.5f * area->getWidth());
            const Vec3 v = area->getV() * (0.5f * area->getHeight());
            emitterRadii[lightIndex - 1] = (std::max)((u + v).length(), (u - v).length());
            cutoff = 0.0f;
        }
        const float length = axis.length();
        if (cutoff > -1.0f && std::isfinite(length) && length > 1e-6f) {
            record.positionType[3] = -1.0f;
            record.toLight[0] = -axis.x / length;
            record.toLight[1] = -axis.y / length;
            record.toLight[2] = -axis.z / length;
            record.toLight[3] = cutoff;
        }
        const LightInfluence::GpuEntry influence = LightInfluence::pack(*light);
        std::memcpy(record.sphere, influence.sphere, sizeof(record.sphere));
        std::memcpy(record.boxMin, influence.boxMin, sizeof(record.boxMin));
        std::memcpy(record.boxMax, influence.boxMax, sizeof(record.boxMax));
    }
    const auto fullTlas = tlas;
    const uint32_t hitCount = static_cast<uint32_t>(hits.size());
    RTPERF_FRAME_SCOPE("rayfusion.shadow.prepare_tables");
    s.depthHistory.begin(*m_device, frameSlot);
    // The reference keeps every caster in the wind-aware pass. Do not
    // redirect distant receivers to the shared rest-pose TLAS in this mode.
    if (shadowLodReference() || !m_rasterPickHasViewProj || m_camera.orthographic ||
        !ShadowVolume::finite3(m_rasterCullCameraPosition)) {
        s.depthHistory.radius = 0;
    }
    const bool needOriginal = s.depthHistory.radius > 0;
    // The overflow query always uses full geometry. Its table starts after
    // the active prefix, so a count change also moves its GPU destination.
    const VkDeviceSize hitBytes = hits.size() * sizeof(hits[0]);
    const VkDeviceSize tableBytes = needOriginal ? 2 * hitBytes : hitBytes;
    const bool sameBase = s.uploadedOriginal.size() == hits.size();
    const bool originalChanged = needOriginal && (!sameBase ||
        std::memcmp(hits.data(), s.uploadedOriginal.data(), hitBytes) != 0);
    if (originalChanged) {
        s.originalHits = hits;
    } else if (!needOriginal) {
        s.uploadedOriginal.clear();
    }
    const ShadowVolume volume(m_rasterPickViewProj, width, height, shadowLights,
                              !shadowLodReference() && m_rasterPickHasViewProj && !m_camera.orthographic
                                  ? s.coverage.sceneLightMask : 0u,
                              m_rasterCullCameraPosition, s.depthHistory.radius,
                              s.depthHistory.limits, emitterRadii);
    if (!scene || !shadow.select(*m_device, *scene, m_rasterMeshes, m_rasterInstances, m_cachedGpuMaterials,
                                 m_rasterCullFocalLengthPixels,
                                 volume, wind, m_foliageWindStaticWords, hits,
                                 m_rasterGpuCull.get(), m_meshletMegaBuffer.get())) {
        s.reason = "Shadow instance mapping unavailable, using raster shadows";
        return false;
    }
    const auto needsPrivate = [&] {
        return shadow.windCount || shadow.reducedCount || shadow.extraGroups ||
               shadow.changes.size() < shadow.sourceCount;
    };
    const auto preparePrivate = [&] {
        return shadow.prepare(*m_device, m_rayFusionShaderDir, m_rasterGpuCull.get(),
                              [&] { drainInteractiveViewportInFlight(); });
    };
    if (needsPrivate()) {
        bool ready = preparePrivate() &&
                     shadow.pagesCurrent(*scene, m_rasterInstances, m_meshletMegaBuffer.get());
        if (!ready && shadow.extraGroups) {
            shadow.revertGroups(hits);
            ready = !needsPrivate() || preparePrivate();
        }
        if (!ready) {
            s.reason = "Shadow TLAS preparation failed, using raster shadows";
            return false;
        }
        if (needsPrivate()) {
            s.privateTlas = true;
            tlas = shadow.tlas;
        }
    }

    auto upload=[&](VulkanRT::BufferHandle& buffer,const void* data,VkDeviceSize size) {
        if(!buffer.buffer || buffer.size<size) {
            if(buffer.buffer)m_device->destroyBuffer(buffer);
            VulkanRT::BufferCreateInfo ci{};
            ci.size = (&buffer == &s.hits) ? ((size + 65535ull) & ~65535ull) : size;
            ci.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST;
            ci.location=VulkanRT::MemoryLocation::CPU_TO_GPU;buffer=m_device->createBuffer(ci);
        }
        if(!buffer.buffer)return false;
        m_device->uploadBuffer(buffer,data,size);return true;
    };
    // Bind whole buffers. The push count follows the active prefix, so a
    // small count change within capacity needs no descriptor rewrite.
    const VkBuffer signatureVolumeBuffer = m_device->m_volumeBuffer.buffer
        ? m_device->m_volumeBuffer.buffer : s.mask.buffer;
    // Content writes follow older queries on the same queue. Compare hits
    // byte-for-byte so static ranges need neither hashing nor re-upload.
    const VkDeviceSize lightBytes = sizeof(shadowLights);
    const VkDeviceSize materialBytes = materials.size()*sizeof(materials[0]);
    const uint64_t contentSignature =
        rtShadowHashMix(s.materialSignature, shadowLights, sizeof(shadowLights));
    const bool hitsChanged = hits.size() != s.uploadedHits.size() ||
        std::memcmp(hits.data(), s.uploadedHits.data(), hitBytes) != 0;
    uint64_t tableSignature = 1469598103934665603ull;
    tableSignature = rtShadowHashMix(tableSignature, reinterpret_cast<uint64_t>(fullTlas));
    tableSignature = rtShadowHashMix(tableSignature, uint64_t(materials.size()));
    tableSignature = rtShadowHashMix(tableSignature, reinterpret_cast<uint64_t>(tlas));
    // Handle values are reused by the driver: the object generation is the identity.
    tableSignature = rtShadowHashMix(tableSignature, VulkanRT::tlasObjectGeneration());
    tableSignature = rtShadowHashMix(tableSignature, s.privateTlas ? shadow.generation : 0ull);
    tableSignature = rtShadowHashMix(tableSignature, reinterpret_cast<uint64_t>(s.set));
    tableSignature = rtShadowHashMix(tableSignature, reinterpret_cast<uint64_t>(s.mask.buffer));
    tableSignature = rtShadowHashMix(tableSignature, reinterpret_cast<uint64_t>(signatureVolumeBuffer));
    tableSignature = rtShadowHashMix(tableSignature,
        reinterpret_cast<uint64_t>(m_interactiveViewport.depthImage.view));
    tableSignature = rtShadowHashMix(tableSignature,
        reinterpret_cast<uint64_t>(m_interactiveViewport.postSampler));
    tableSignature = rtShadowHashMix(tableSignature, uint64_t(s.textureCount));
    // Page set and slot->ref table change together with the texture generation.
    tableSignature = rtShadowHashMix(tableSignature, textureCacheGeneration());
    for(const auto& entry:m_uploadedImages) {
        tableSignature = rtShadowHashMix(tableSignature, uint64_t(entry.first));
        tableSignature = rtShadowHashMix(tableSignature, reinterpret_cast<uint64_t>(entry.second.view));
        tableSignature = rtShadowHashMix(tableSignature, reinterpret_cast<uint64_t>(entry.second.sampler));
    }
    if(s.tableSignatureValid && s.tableSignature==tableSignature &&
       s.hits.buffer && s.materials.buffer && s.lights.buffer &&
       s.lights.size>=lightBytes && s.hits.size>=tableBytes && s.materials.size>=materialBytes) {
        s.instanceCount = hitCount;
        if (hitsChanged || originalChanged || s.contentSignature != contentSignature) {
            // Keep the address substitution and its primitive lookup in one
            // submission. No host writes while older frames read these tables.
            ShadowBuild::barrier(cmd, VK_ACCESS_MEMORY_WRITE_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT);
            if (hitsChanged) {
                RayFusionUpload::changed(cmd, s.hits.buffer, hits, s.uploadedHits, true);
                s.uploadedHits.swap(hits);
            }
            if (originalChanged) {
                RayFusionUpload::changed(cmd, s.hits.buffer, s.originalHits,
                                         s.uploadedOriginal, sameBase, hitBytes);
                s.uploadedOriginal.swap(s.originalHits);
            }
            if (s.contentSignature != contentSignature) {
                RayFusionShadowInstances::update(cmd, s.lights.buffer, shadowLights, lightBytes);
                RayFusionShadowInstances::update(cmd, s.materials.buffer, materials.data(), materialBytes);
            }
            ShadowBuild::barrier(cmd, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            s.contentSignature=contentSignature;
        }
        s.reason.clear();s.prepared=true;m_rtShadowCoveredLastFrame=true;
        prepareScreenGiFrame();
        return true;
    }
    s.tableSignatureValid=false;
    drainInteractiveViewportInFlight(); // shared compute descriptors and CPU upload tables
    if (!upload(s.lights, shadowLights, sizeof(shadowLights))) {
        s.reason = "shadow light upload allocation failed";
        return false;
    }
    // Only a descriptor rebuild needs a contiguous host copy of both ranges.
    if (needOriginal) {
        const auto& original = originalChanged ? s.originalHits : s.uploadedOriginal;
        hits.insert(hits.end(), original.begin(), original.end());
    }
    if(!upload(s.hits,hits.data(),tableBytes) ||
       !upload(s.materials,materials.data(),materials.size()*sizeof(materials[0]))) {
        s.reason="shadow hit/material upload allocation failed";return false;
    }
    s.instanceCount = hitCount;
    VkDescriptorImageInfo depth{};depth.sampler=m_interactiveViewport.postSampler;
    depth.imageView=m_interactiveViewport.depthImage.view;depth.imageLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    Backend::MaterialTextureBinding::Descriptors textures;
    if(!Backend::MaterialTextureBinding::collect(*m_device,m_textureStorage,textures)) {
        s.reason="material texture pages unavailable";return false;
    }
    VkDescriptorBufferInfo buffers[]={{s.mask.buffer,0,VK_WHOLE_SIZE},
        {s.hits.buffer,0,VK_WHOLE_SIZE},{s.materials.buffer,0,VK_WHOLE_SIZE}};
    const VkBuffer volumeBuffer = m_device->m_volumeBuffer.buffer
        ? m_device->m_volumeBuffer.buffer
        : s.mask.buffer;
    VkDescriptorBufferInfo volumeInfo{volumeBuffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSetAccelerationStructureKHR acceleration{};
    acceleration.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    acceleration.accelerationStructureCount=1;acceleration.pAccelerationStructures=&tlas;
    VkWriteDescriptorSet writes[8]{};
    for(uint32_t i=0;i<8;++i) {
        writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;writes[i].dstSet=s.set;
        writes[i].dstBinding=i;writes[i].descriptorCount=1;
        writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writes[0].descriptorType=VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;writes[0].pNext=&acceleration;
    writes[1].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;writes[1].pImageInfo=&depth;
    for(uint32_t i=0;i<3;++i)writes[i+2].pBufferInfo=&buffers[i];
    VkWriteDescriptorSet textureWrites[2];
    Backend::MaterialTextureBinding::makeWrites(s.set,5,8,textures,textureWrites);
    writes[5]=textureWrites[0];
    writes[6].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[6].pBufferInfo=&volumeInfo;
    VkDescriptorBufferInfo lightInfo{s.lights.buffer, 0, VK_WHOLE_SIZE};
    writes[7].pBufferInfo = &lightInfo;
    const VkBuffer sphereBuf = rayFusionSphereSsboBuffer();
    VkDescriptorBufferInfo sphereInfo{
        sphereBuf != VK_NULL_HANDLE ? sphereBuf : s.mask.buffer,
        0,
        sphereBuf != VK_NULL_HANDLE ? rayFusionSphereSsboSize() : VK_WHOLE_SIZE};
    VkWriteDescriptorSet sphereWrite{};
    sphereWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    sphereWrite.dstSet = s.set;
    sphereWrite.dstBinding = 9;
    sphereWrite.descriptorCount = 1;
    sphereWrite.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sphereWrite.pBufferInfo = &sphereInfo;
    vkUpdateDescriptorSets(m_device->getDevice(),8,writes,0,nullptr);
    VkWriteDescriptorSet extraWrites[2] = {textureWrites[1], sphereWrite};
    vkUpdateDescriptorSets(m_device->getDevice(),2,extraWrites,0,nullptr);
    auto fullAcceleration = acceleration;
    fullAcceleration.pAccelerationStructures = &fullTlas;
    auto fullWrite = writes[0];
    fullWrite.dstBinding = 10;
    fullWrite.pNext = &fullAcceleration;
    vkUpdateDescriptorSets(m_device->getDevice(), 1, &fullWrite, 0, nullptr);
    hits.resize(hitCount);
    s.uploadedHits.swap(hits);
    if (originalChanged) {
        s.uploadedOriginal.swap(s.originalHits);
    }
    s.tableSignature=tableSignature;s.contentSignature=contentSignature;s.tableSignatureValid=true;
    s.reason.clear();s.prepared=true;m_rtShadowCoveredLastFrame=true;
    prepareScreenGiFrame();
    return true;
}

void VulkanBackendAdapter::recordRtShadowPass(VkCommandBuffer cmd,const Matrix4x4& viewProj,
                                               uint32_t width,uint32_t height) {
    if(!cmd)return;
    if (m_rtShadow && m_rtShadow->rasterAo) {
        const auto buffer = m_rtShadow->mask.buffer;
        const auto depth = m_interactiveViewport.depthImage.image;
        constexpr auto tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        constexpr auto depthAccess = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        rasterImageBarrier(cmd, depth, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            depthAccess, VK_ACCESS_TRANSFER_READ_BIT, tests, VK_PIPELINE_STAGE_TRANSFER_BIT);
        bufferBarrier(cmd, buffer, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        // Different magic and zero coverage: direct lights still use the atlas.
        const uint32_t header[8] = {0x414f4431u, width, height, 0u, 0u, 0u, 0u, 0u};
        vkCmdUpdateBuffer(cmd, buffer, 0, sizeof(header), header);
        VkBufferImageCopy copy{};
        copy.bufferOffset = kRtShadowHeaderBytes;
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        copy.imageSubresource.layerCount = 1;
        copy.imageExtent = {width, height, 1};
        vkCmdCopyImageToBuffer(cmd, depth, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
        bufferBarrier(cmd, buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        rasterImageBarrier(cmd, depth, VK_IMAGE_ASPECT_DEPTH_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_ACCESS_TRANSFER_READ_BIT, depthAccess, VK_PIPELINE_STAGE_TRANSFER_BIT, tests);
    }
    if (!m_rtShadow || (!m_rtShadow->prepared && !m_rtShadow->giOnly)) {
        // Close the skipped stages here, or the following main draws are
        // credited to rt_shadow / screen_gi_trace by the MainPass mark.
        markRasterStage(cmd,RasterStage::RtShadow,false);
        markRasterStage(cmd,RasterStage::ScreenGiTrace,false);
        markRasterStage(cmd, RasterStage::ScreenGiTemporal, false);
        markRasterStage(cmd,RasterStage::ScreenGiFilter,false);
        return;
    }
    auto& s=*m_rtShadow;
    rasterImageBarrier(cmd,m_interactiveViewport.depthImage.image,VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT|VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    if (s.giOnly) {
        markRasterStage(cmd, RasterStage::RtShadow, false);
    } else {
        bufferBarrier(cmd, s.mask.buffer, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT);
        const auto& shadow = s.shadowInstances;
        uint64_t bytes = 0;
        if (s.privateTlas) {
            shadow.record(*m_device, cmd);
            bytes = shadow.instances.size + shadow.edits.size +
                    shadow.scratch.size + shadow.backing.size;
        }
        const uint32_t selected = static_cast<uint32_t>(shadow.changes.size());
        auto& stats = s.diagnostics;
        stats.windInstances = shadow.windCount;
        stats.reducedInstances = shadow.reducedCount;
        stats.privateBytes = bytes;
        stats.trianglesSaved = shadow.trianglesSaved;
        stats.sourceInstances = shadow.sourceCount;
        stats.selectedInstances = selected;
        stats.extraInstances = shadow.extraGroups;
        stats.groupedInstances = shadow.restoreGroups.size();
        stats.groupPending = shadow.groupPending;
        stats.groupBoxPairs = shadow.groupBoxPairs;
        stats.groupBoxOverlaps = shadow.groupBoxOverlaps;
        stats.excludedInstances = shadow.sourceCount - (selected - shadow.extraGroups);
        stats.fallbackInstances = shadow.fallbackCount;
        stats.receiverRadius = s.depthHistory.radius;
        stats.shadowReceiverRegions = stats.receiverRadius > 0 ? s.depthHistory.regions : 0;
        stats.shadowReceiverSamples = s.depthHistory.samples;
        stats.shadowOverflowSamples = s.depthHistory.overflow;
        RayFusion::ShadowSnapshots::instance().publish(this, stats);
        const uint32_t header[]={0u,width,height,s.coverage.primaryLight,
                                s.coverage.sceneLightMask,0u,0u,0u};
        const auto histogram = kRtShadowHeaderBytes + VkDeviceSize(width) * height * 8u;
        vkCmdFillBuffer(cmd, s.mask.buffer, histogram, RayFusionReceiverDepth::bytes, 0);
        vkCmdUpdateBuffer(cmd, s.mask.buffer, histogram + RayFusionReceiverDepth::bytes,
                          sizeof(s.depthHistory.limits), s.depthHistory.limits.data());
        vkCmdUpdateBuffer(cmd,s.mask.buffer,0,sizeof(header),header);
        bufferBarrier(cmd,s.mask.buffer,VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        RtShadowPush push{};const Matrix4x4 inv=viewProj.inverse();
        for(int c=0;c<4;++c)for(int r=0;r<4;++r)push.invViewProj[c*4+r]=float(inv.m[r][c]);
        push.eyeRadius[0] = m_rasterCullCameraPosition.x;
        push.eyeRadius[1] = m_rasterCullCameraPosition.y;
        push.eyeRadius[2] = m_rasterCullCameraPosition.z;
        push.eyeRadius[3] = s.depthHistory.radius;
        push.params[0]=0.02f;push.params[1]=1e5f;push.params[2]=float(width);push.params[3]=float(height);
        push.flags[0]=s.textureCount;push.flags[1]=uint32_t(m_cachedGpuMaterials.size());
        push.flags[2]=s.instanceCount;push.flags[3]=s.coverage.primaryLight;
        push.volumeMeta[0] = m_device->m_volumeBuffer.buffer
            ? m_device->m_volumeCount
            : 0u;
        push.volumeMeta[1] = 0x52545349u;
        push.volumeMeta[2] = s.allOpaque ? 1u : 0u;
        push.volumeMeta[3] = (RasterControls::read() & RasterControls::diagnostics) ? 1u : 0u;
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.pipeline);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,s.layout,0,1,&s.set,0,nullptr);
        vkCmdPushConstants(cmd,s.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(push),&push);
        vkCmdDispatch(cmd,(width+7u)/8u,(height+7u)/8u,1);
        bufferBarrier(cmd, s.mask.buffer, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
        s.depthHistory.copy(cmd, s.mask.buffer, histogram);
        markRasterStage(cmd,RasterStage::RtShadow,true);
    }
    recordScreenGi(cmd,viewProj);
    rasterImageBarrier(cmd,m_interactiveViewport.depthImage.image,VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        VK_ACCESS_SHADER_READ_BIT,VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT|VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT|VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT);
    s.recorded = !s.giOnly;
}
void VulkanBackendAdapter::resumeRtShadowShading(VkCommandBuffer cmd,const Matrix4x4& viewProj,
                                                 const VkRenderPassBeginInfo& original) {
    vkCmdEndRenderPass(cmd);
    recordRtShadowPass(cmd,viewProj,original.renderArea.extent.width,original.renderArea.extent.height);
    auto load=original;load.renderPass=m_interactiveViewport.hdrRenderPassLoad;
    load.clearValueCount=0;load.pClearValues=nullptr;
    vkCmdBeginRenderPass(cmd,&load,VK_SUBPASS_CONTENTS_INLINE);
}
void VulkanBackendAdapter::updateRtShadowMaterialPrograms(const std::vector<uint32_t>& words) {
    m_rtShadowHasMaterialPrograms=false;
    if(words.empty())return;
    const uint32_t count=words[0];
    if(size_t(count)>=words.size()) {m_rtShadowHasMaterialPrograms=true;return;}
    for(uint32_t i=0;i<count;++i)if(words[1u+i]!=UINT32_MAX) {
        m_rtShadowHasMaterialPrograms=true;return;
    }
}
bool VulkanBackendAdapter::setRtShadow(bool enabled) {
    if (enabled && !allowsPresentationRayFusionAS()) {
        return false;
    }
    if(m_rtShadowAllowed==enabled)return true;
    m_rtShadowAllowed=enabled;
    m_rtShadowCoveredLastFrame=false;m_rtShadowCascadesReplaced=0;
    if (m_rtShadow) {
        m_rtShadow->prepared = false;
        m_rtShadow->recorded = false;
        m_rtShadow->giOnly = false;
    }
    m_interactiveViewport.dirty=true;return true;
}
bool VulkanBackendAdapter::getRtShadowStatus(bool& supported,bool& ready,uint32_t& rays,
                                             uint32_t& cascadesReplaced,std::string& reason) const {
    cascadesReplaced=m_rtShadowCascadesReplaced;
    supported=m_device && m_device->isInitialized() && m_device->getCapabilities().supportsRayQuery;
    ready=false;rays=0;
    if(!m_rtShadowAllowed){reason="disabled";return supported;}
    if(m_viewportMode!=ViewportMode::MaterialPreview){reason="material preview viewport is not active";return supported;}
    if(m_rasterInstances.empty() || ::render_settings.material_preview_lighting_preset!=MaterialPreviewLightingPreset::Scene) {
        reason="requires mesh geometry and scene lighting";return supported;
    }
    if(!m_rtShadow){reason="not prepared";return supported;}
    const auto& s=*m_rtShadow;
    ready=supported && s.recorded && s.prepared && m_device->getTLASHandle()!=VK_NULL_HANDLE;
    uint32_t lightCount = 0;
    for (uint32_t mask = s.coverage.sceneLightMask; mask != 0u; mask &= mask - 1u) {
        ++lightCount;
    }
    rays = ready ? s.width * s.height * lightCount : 0u;
    reason = s.reason;
    if(!ready && reason.empty())reason="shadow dispatch has not been recorded";
    return supported;
}
void VulkanBackendAdapter::destroyRtShadowResources() {
    destroyScreenGi();
    // ★★ GPU secim gecisi de burada sokulur: kendi render pass'i, framebuffer'i
    //   ve iki goruntusu AYNI VkDevice'a bagli. Viewport kaynaklari yeniden
    //   yaratildiginda geride kalan bir framebuffer, artik var olmayan
    //   goruntulere isaret eden bayat bir tutamak olurdu.
    destroyObjectPick();
    // ★ Yansima RT golgeye BAGLI degil, ama viewport kaynaklari sokulurken onun
    //   da sokulmesi gerek: descriptor'lari ayni VkDevice'in goruntulerine
    //   (G-buffer, HDR hedefi) isaret ediyor. Burada birakmak, yeniden
    //   yaratilmis goruntulere bakan bayat bir set demek olurdu.
    destroyReflection();
    if(!m_rtShadow || !m_device)return;
    auto& s=*m_rtShadow;auto vk=m_device->getDevice();
    RayFusion::ShadowSnapshots::instance().clear(this);
    s.depthHistory.destroy(*m_device);
    s.shadowInstances.destroy(*m_device);
    if(s.pipeline)vkDestroyPipeline(vk,s.pipeline,nullptr);
    if(s.layout)vkDestroyPipelineLayout(vk,s.layout,nullptr);
    if(s.pool)vkDestroyDescriptorPool(vk,s.pool,nullptr);
    if(s.setLayout)vkDestroyDescriptorSetLayout(vk,s.setLayout,nullptr);
    for(auto* buffer:{&s.mask,&s.hits,&s.materials,&s.lights})if(buffer->buffer)m_device->destroyBuffer(*buffer);
    m_rtShadow.reset();
}
} // namespace Backend
