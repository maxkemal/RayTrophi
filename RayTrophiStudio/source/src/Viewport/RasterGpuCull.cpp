#include "Viewport/RasterGpuCull.h"
#include "Viewport/ScatterPageCache.h"
#include "Viewport/ScatterPageControls.h"
#include "Viewport/ScatterPagePool.h"
#include <utility>
#include "Viewport/RasterControls.h"
#include "Viewport/ViewportPipelineCache.h"

#include "Backend/VulkanBackend.h"
#include "Backend/VulkanFailureReporting.h"
#include "globals.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <cstdlib>

bool vulkanLegacyMode();

namespace Backend {

namespace {

// VulkanViewportBackend.cpp'deki loadViewportSPV ile ayni; o dosya-statik
// oldugu icin buradan gorunmuyor.
std::vector<uint32_t> loadCullSPV(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) return {};
    const std::streamsize size = file.tellg();
    if (size <= 0 || (size % static_cast<std::streamsize>(sizeof(uint32_t))) != 0) return {};
    std::vector<uint32_t> buffer(static_cast<size_t>(size) / sizeof(uint32_t));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(buffer.data()), size)) return {};
    return buffer;
}

// Globals blogu, raster_cull.comp icindeki std430 duzeniyle BIREBIR.
//   planes[6]              offset   0, 96 bayt
//   cameraPos              offset  96, 16 bayt
//   scatterTriangleTarget  offset 112
//   lodMinDistanceSq       offset 116
//   lodMaxDistanceSq       offset 120
//   meshCount              offset 124
//   lodBandWidth           offset 128
//   lodPixelScale          offset 132
//   screenLodBandWidth     offset 136
//   hiZEnabled             offset 140
//   hiZPrevViewProj[16]    offset 144, 64 bayt (column-major mat4)
//   hiZParams[4]           offset 208, 16 bayt (mip0W, mip0H, maxMip, depthBias)
struct GlobalsGPU {
    float    planes[24];
    float    cameraPos[4];
    uint32_t scatterTriangleTarget;
    float    lodMinDistanceSq;
    float    lodMaxDistanceSq;
    uint32_t meshCount;
    float    lodBandWidth;
    float    lodPixelScale;
    float    screenLodBandWidth;
    uint32_t hiZEnabled;
    float    hiZPrevViewProj[16];
    float    hiZParams[4];
    float    windParams[4]; // x=windTime, y=prevWindTime, z=windDirX, w=windDirZ
};
static_assert(sizeof(GlobalsGPU) == 240, "GlobalsGPU must match raster_cull.comp std430 layout");

// raster_cull.comp MeshState { vec4 a; vec4 b; }
struct MeshStateGPU {
    float lodDistanceSq;
    float lastFull;
    float lastProxy;
    float lastVisible;
    float lastLod1;
    float lastLod2;
    float lastCulled;
    float lastOccluded;
    uint32_t bandStats[4]{};
};
static_assert(sizeof(MeshStateGPU) == 48, "MeshStateGPU must match raster_cull.comp state[]");

// Per-mesh counters (uint): full, proxy, maxDistSqBits, lod1, lod2, culled, occluded, chunkCulled.
// raster_cull.comp indexes counters[meshIndex * kCounterStride + k].
constexpr uint32_t kCounterStride = 12;

constexpr uint32_t kLocalSize = 256;

#include "ScatterCutReference.inl"

} // namespace

static_assert(sizeof(RasterGpuCull::MeshBinding) == 448,
              "MeshBinding must match the MeshParam struct in raster_cull.comp");
static_assert(sizeof(RasterGpuCull::WindGroupGPU) == 48,
              "WindGroupGPU must be 3 vec4 (raster_cull.comp windGroups[])");
constexpr uint64_t kPlantStateBytes = RasterGpuCull::kPlantStateVec4 * 16u;

struct RasterGpuCull::Impl {
    struct DirtyRange {
        uint32_t offset = 0;
        uint32_t count = 0;
    };

    VulkanRT::VulkanDevice* device = nullptr;

    VkPipeline            pipeline       = VK_NULL_HANDLE;
    VkPipeline            standardPipeline = VK_NULL_HANDLE;
    VkPipelineLayout      pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout descLayout     = VK_NULL_HANDLE;
    VkDescriptorPool      descPool       = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kSlotCount> descSet{};

    std::array<VulkanRT::BufferHandle, kSlotCount> bounds{};  // CPU_TO_GPU
    std::array<VulkanRT::BufferHandle, kSlotCount> chunkBounds{}; // CPU_TO_GPU (1 vec4 per 256-inst chunk)
    VulkanRT::BufferHandle meshParams;                        // CPU_TO_GPU
    VulkanRT::BufferHandle dstMatrices;                       // GPU_ONLY  (STORAGE | VERTEX)
    VulkanRT::BufferHandle dstPrevious;
    VulkanRT::BufferHandle seen;       // GPU_ONLY, uvec2 per source instance
    std::vector<uint8_t> feedbackMeshes;
    uint32_t feedbackPeriod = 0;
    uint32_t feedbackFrame = 1;
    uint32_t layoutGeneration = 0;
    VulkanRT::BufferHandle counters;                          // GPU_ONLY  (STORAGE | TRANSFER_DST)
    VulkanRT::BufferHandle cmds;                              // GPU_ONLY  (STORAGE | INDIRECT)
    std::array<VulkanRT::BufferHandle, kSlotCount> globals{}; // CPU_TO_GPU
    VulkanRT::BufferHandle state; // Persistent GPU LOD history, shared in queue order.
    std::array<VulkanRT::BufferHandle, kSlotCount> results{};
    std::array<void*, kSlotCount> resultsMapped{};
    std::array<uint32_t, kSlotCount> resultCounts{};
    uint32_t readableCount = 0;
    struct CutJob { uint32_t mesh, offset, nextInstance = 0; };
    VulkanRT::BufferHandle cutReadback{};
    void* cutMapped = nullptr;
    CutAudit audit{};
    std::vector<CutJob> cutJobs;
    uint32_t cutTick = 0;

    std::array<void*, kSlotCount> boundsMapped{};
    std::array<void*, kSlotCount> chunkBoundsMapped{};
    void* meshParamsMapped = nullptr;
    std::array<void*, kSlotCount> globalsMapped{};
    void* stateMapped      = nullptr;

    std::vector<float> boundsShadow;
    std::array<std::vector<DirtyRange>, kSlotCount> boundsDirtyRanges{};
    std::array<bool, kSlotCount> boundsFullDirty{{true, true}};
    GlobalsGPU globalsShadow{};
    bool globalsShadowValid = false;
    uint32_t activeSlot = 0;
    uint64_t uploadBytes = 0;

    uint32_t instanceCapacity = 0;   // kaynak (bounds + src matris)
    uint32_t chunkCapacity    = 0;   // 256-instance chunk bounds capacity
    uint32_t totalChunks      = 0;
    uint32_t outCapacity      = 0;   // sikistirilmis cikti yuvasi
    uint32_t meshCapacity     = 0;
    uint32_t drawSlotCapacity = 0;
    uint32_t bandLimit = 0;
    uint32_t usedCommands = 0;
    struct Range {
        uint32_t base = 0;
        uint32_t count = 0;
    };
    std::vector<Range> ranges;

    // Descriptor'i yalnizca kaynak buffer degistiginde yeniden yaz.
    std::array<VkBuffer, kSlotCount> boundSrcInstanceBuffer{};
    std::array<VkBuffer, kSlotCount> boundPreviousBuffer{};
    std::array<VkImageView, kSlotCount> boundHiZView{};
    std::array<VkSampler, kSlotCount> boundHiZSampler{};

    // Fallback 1x1 sampler/image when Hi-Z pyramid is not yet initialized.
    VulkanRT::ImageHandle dummyHiZImage{};
    VkSampler             dummyHiZSampler = VK_NULL_HANDLE;
    bool                  dummyHiZReady   = false;

    std::vector<MeshBinding> bindings;
    uint32_t activeMeshCount = 0;

    // ---- hierarchical foliage wind -------------------------------------
    // Persistent across ensure() growth: plant state must not reset when the
    // instance buffers grow, and the vertex-stage descriptors (material
    // preview set) point at these two.
    VulkanRT::BufferHandle windState;    // GPU_ONLY, kPlantStateBytes per plant
    VulkanRT::BufferHandle windStatic;   // GPU_ONLY, uint words
    uint64_t windStateBytes = 0;
    uint64_t windStaticBytes = 0;
    uint32_t windPlants = 0;
    bool windStateResetPending = true;
    uint64_t windGeneration = 0;
    std::array<VulkanRT::BufferHandle, kSlotCount> windGroups{}; // CPU_TO_GPU
    std::array<void*, kSlotCount> windGroupsMapped{};
    uint32_t windGroupsCapacity = 0;
    std::vector<WindGroupGPU> windGroupsShadow;
    std::array<VulkanRT::BufferHandle, kSlotCount> probe{};      // CPU_TO_GPU readback
    std::array<void*, kSlotCount> probeMapped{};
    std::array<uint32_t, kSlotCount> probeFirst{};
    std::array<uint32_t, kSlotCount> probeCount{};
    uint32_t probeReqFirst = 0;
    uint32_t probeReqCount = 0;
    // flushSlot copies a slot's finished probe here (its fence was waited);
    // reading the mapped slot directly would race the in-flight copy.
    std::vector<float> probeSnapshot;
    uint32_t probeSnapFirst = 0;
    uint32_t probeSnapCount = 0;
    std::array<VkBuffer, kSlotCount> boundWindState{};
    std::array<VkBuffer, kSlotCount> boundWindStatic{};
    std::array<VkBuffer, kSlotCount> boundWindGroups{};

    VulkanRT::BufferHandle makeBuffer(uint64_t size, VulkanRT::BufferUsage usage,
                                      VulkanRT::MemoryLocation loc) {
        VulkanRT::BufferCreateInfo ci{};
        ci.size = size; ci.usage = usage; ci.location = loc; ci.initialData = nullptr;
        return device->createBuffer(ci);
    }

    // Plant state + static table at a given size. A fresh static buffer is
    // zeroed by upload so its header reads "0 plants, 0 src" until filled.
    bool ensureWindCore(uint64_t stateBytes, uint64_t staticBytes) {
        using U = VulkanRT::BufferUsage;
        using M = VulkanRT::MemoryLocation;
        stateBytes = (std::max<uint64_t>)(stateBytes, kPlantStateBytes);
        staticBytes = (std::max<uint64_t>)(staticBytes, kWindStaticHeaderWords * 4u);
        if (!windState.buffer || stateBytes > windStateBytes) {
            if (windState.buffer) device->destroyBuffer(windState);
            const uint64_t sz = (std::max)(stateBytes, windStateBytes + windStateBytes / 2u);
            windState = makeBuffer(sz, U::STORAGE | U::TRANSFER_SRC | U::TRANSFER_DST, M::GPU_ONLY);
            if (!windState.buffer) { windStateBytes = 0; return false; }
            windStateBytes = sz;
            windStateResetPending = true;
            ++windGeneration;
        }
        if (!windStatic.buffer || staticBytes > windStaticBytes) {
            if (windStatic.buffer) device->destroyBuffer(windStatic);
            const uint64_t sz = (std::max)(staticBytes, windStaticBytes + windStaticBytes / 2u);
            windStatic = makeBuffer(sz, U::STORAGE | U::TRANSFER_DST, M::GPU_ONLY);
            if (!windStatic.buffer) { windStaticBytes = 0; return false; }
            windStaticBytes = sz;
            const std::vector<uint32_t> zeros(static_cast<size_t>(kWindStaticHeaderWords), 0u);
            device->uploadBuffer(windStatic, zeros.data(), zeros.size() * 4u, 0);
            ++windGeneration;
        }
        return true;
    }

    bool ensureWindSlots(uint32_t groups) {
        using U = VulkanRT::BufferUsage;
        using M = VulkanRT::MemoryLocation;
        groups = (std::max)(groups, 1u);
        if (groups > windGroupsCapacity || !windGroups[0].buffer) {
            const uint32_t cap = (std::max)(groups, (std::max)(16u, windGroupsCapacity * 2u));
            for (uint32_t sl = 0; sl < kSlotCount; ++sl) {
                if (windGroups[sl].buffer) {
                    if (windGroupsMapped[sl]) device->unmapBuffer(windGroups[sl]);
                    device->destroyBuffer(windGroups[sl]);
                }
                windGroupsMapped[sl] = nullptr;
                windGroups[sl] = makeBuffer(uint64_t(cap) * sizeof(WindGroupGPU), U::STORAGE, M::CPU_TO_GPU);
                if (!windGroups[sl].buffer) return false;
                windGroupsMapped[sl] = device->mapBuffer(windGroups[sl]);
                if (!windGroupsMapped[sl]) return false;
                std::memset(windGroupsMapped[sl], 0, uint64_t(cap) * sizeof(WindGroupGPU));
            }
            windGroupsCapacity = cap;
        }
        for (uint32_t sl = 0; sl < kSlotCount; ++sl) {
            if (probe[sl].buffer) continue;
            probe[sl] = makeBuffer(uint64_t(kMaxWindProbe) * kPlantStateBytes, U::TRANSFER_DST, M::CPU_TO_GPU);
            if (!probe[sl].buffer) return false;
            probeMapped[sl] = device->mapBuffer(probe[sl]);
            if (!probeMapped[sl]) return false;
            probeCount[sl] = 0;
        }
        return true;
    }

    void destroyWind() {
        if (!device) return;
        // The plant state / static tables are also bound in the material
        // preview set (vertex stage) -- frames in flight may still read them.
        if (windState.buffer || windStatic.buffer) device->waitIdle();
        if (windState.buffer) device->destroyBuffer(windState);
        if (windStatic.buffer) device->destroyBuffer(windStatic);
        windState = {}; windStatic = {};
        windStateBytes = windStaticBytes = 0;
        windPlants = 0;
        for (uint32_t sl = 0; sl < kSlotCount; ++sl) {
            if (windGroups[sl].buffer) {
                if (windGroupsMapped[sl]) device->unmapBuffer(windGroups[sl]);
                device->destroyBuffer(windGroups[sl]);
            }
            if (probe[sl].buffer) {
                if (probeMapped[sl]) device->unmapBuffer(probe[sl]);
                device->destroyBuffer(probe[sl]);
            }
            windGroups[sl] = {}; windGroupsMapped[sl] = nullptr;
            probe[sl] = {}; probeMapped[sl] = nullptr; probeCount[sl] = 0;
            boundWindState[sl] = boundWindStatic[sl] = boundWindGroups[sl] = VK_NULL_HANDLE;
        }
        windGroupsCapacity = 0;
        ++windGeneration;
    }

    void markBoundsDirtyAllSlots(uint32_t offset, uint32_t count) {
        if (count == 0) return;
        for (uint32_t s = 0; s < kSlotCount; ++s) {
            if (boundsFullDirty[s]) continue;
            auto& ranges = boundsDirtyRanges[s];
            if (!ranges.empty() &&
                ranges.back().offset + ranges.back().count == offset) {
                ranges.back().count += count;
            } else {
                ranges.push_back({offset, count});
                if (ranges.size() > 1024u) {
                    boundsFullDirty[s] = true;
                    ranges.clear();
                }
            }
        }
    }

#include "ScatterPageDraw.inl"

    void destroyBuffers() {
        if (!device) return;
        auto drop = [&](VulkanRT::BufferHandle& b, void*& mapped) {
            if (b.buffer) {
                if (mapped) { device->unmapBuffer(b); mapped = nullptr; }
                device->destroyBuffer(b);
                b = VulkanRT::BufferHandle{};
            }
        };
        void* none = nullptr;
        for (uint32_t s = 0; s < kSlotCount; ++s) {
            drop(bounds[s], boundsMapped[s]);
            drop(chunkBounds[s], chunkBoundsMapped[s]);
            drop(globals[s], globalsMapped[s]);
            drop(results[s], resultsMapped[s]);
            resultCounts[s] = 0;
            boundsDirtyRanges[s].clear();
            boundsFullDirty[s] = true;
            boundSrcInstanceBuffer[s] = VK_NULL_HANDLE;
            boundPreviousBuffer[s] = VK_NULL_HANDLE;
            boundHiZView[s] = VK_NULL_HANDLE;
            boundHiZSampler[s] = VK_NULL_HANDLE;
        }
        readableCount = 0;
        clearRegions();
        cutJobs.clear();
        boundsShadow.clear();
        globalsShadowValid = false;
        activeSlot = 0;
        drop(meshParams, meshParamsMapped);
        drop(cutReadback, cutMapped);
        audit = {};
        drop(state, stateMapped);
        drop(dstMatrices, none);
        drop(dstPrevious, none);
        drop(seen, none);
        drop(counters, none);
        drop(cmds, none);
        regionCommands = false;
    }
};

RasterGpuCull::RasterGpuCull() : impl_(std::make_unique<Impl>()) {}
RasterGpuCull::~RasterGpuCull() { destroy(); }

bool RasterGpuCull::isReady() const {
    return impl_->pipeline != VK_NULL_HANDLE &&
           impl_->dstMatrices.buffer != VK_NULL_HANDLE &&
           impl_->cmds.buffer != VK_NULL_HANDLE;
}

bool RasterGpuCull::ensure(VulkanRT::VulkanDevice& device,
                           const std::string& shaderDir,
                           uint32_t instanceCapacity,
                           uint32_t outCapacity,
                           uint32_t meshCount,
                           uint32_t drawSlotCount) {
    if (instanceCapacity == 0 || outCapacity == 0 ||
        meshCount == 0 || drawSlotCount == 0) return false;

    if (impl_->device && impl_->device != &device) {
        destroy();
    }
    impl_->device = &device;
    VkDevice vk = device.getDevice();
    if (vk == VK_NULL_HANDLE) return false;

    // ---- pipeline (bir kez) ------------------------------------------------
    if (impl_->pipeline == VK_NULL_HANDLE) {
        const std::string spvPath = shaderDir + "/raster_cull.spv";
        std::vector<uint32_t> spv;
        impl_->regionShader = false;
#if !defined(__ANDROID__)
        const char* draw = std::getenv("RAYTROPHI_SCATTER_CUT_DRAW");
        const char* probe = std::getenv("RAYTROPHI_SCATTER_DAG_PROBE");
        if (draw && probe && std::strcmp(draw,"1")==0 && std::strcmp(probe,"2")==0) {
            spv = loadCullSPV(shaderDir + "/raster_cull_regions.spv");
            impl_->regionShader = !spv.empty();
            if (!impl_->regionShader) {
                SCENE_LOG_WARN("[ScatterDraw] missing variant, using standard draws");
            }
        }
#endif
        if (spv.empty()) spv = loadCullSPV(spvPath);
        if (spv.empty()) {
            SCENE_LOG_WARN("[RasterCull] raster_cull.spv okunamadi: " + spvPath +
                           " -- GPU culling kapali kalacak.");
            return false;
        }

        VkDescriptorPoolSize ps[2] = {
            { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 15 * kSlotCount },
            { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSlotCount },
        };
        VkDescriptorPoolCreateInfo pi{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        pi.poolSizeCount = 2; pi.pPoolSizes = ps; pi.maxSets = kSlotCount;
        if (vkCreateDescriptorPool(vk, &pi, nullptr, &impl_->descPool) != VK_SUCCESS) {
            SCENE_LOG_WARN("[RasterCull] descriptor pool olusturulamadi.");
            return false;
        }

        VkDescriptorSetLayoutBinding b[16]{};
        for (uint32_t i = 0; i < 10; ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        b[10].binding = 10;
        b[10].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b[10].descriptorCount = 1;
        b[10].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[11].binding = 11;
        b[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[11].descriptorCount = 1;
        b[11].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        // 12-14: hierarchical foliage wind (plant state, static tables, groups).
        // 15: visibility feedback.
        for (uint32_t i = 12; i < 16; ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo li{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        li.bindingCount = 16; li.pBindings = b;
        if (vkCreateDescriptorSetLayout(vk, &li, nullptr, &impl_->descLayout) != VK_SUCCESS) {
            destroy(); return false;
        }

        // Tiny 1x1 fallback texture so binding 10 is always a valid descriptor
        // even when Hi-Z is disabled or before the first depth frame.
        impl_->dummyHiZImage = device.createImage2D(
            1u, 1u, VK_FORMAT_R32_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        VkSamplerCreateInfo sci{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (!impl_->dummyHiZImage.view ||
            vkCreateSampler(vk, &sci, nullptr, &impl_->dummyHiZSampler) != VK_SUCCESS) {
            destroy(); return false;
        }
        impl_->dummyHiZReady = false;

        VkPushConstantRange pcr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t) * 4 };
        VkPipelineLayoutCreateInfo pli{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pli.setLayoutCount = 1; pli.pSetLayouts = &impl_->descLayout;
        pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(vk, &pli, nullptr, &impl_->pipelineLayout) != VK_SUCCESS) {
            destroy(); return false;
        }

        VkShaderModuleCreateInfo si{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        si.codeSize = spv.size() * 4; si.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(vk, &si, nullptr, &sm) != VK_SUCCESS) { destroy(); return false; }

        VkComputePipelineCreateInfo ci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        ci.layout = impl_->pipelineLayout;
        ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = sm; ci.stage.pName = "main";
        VkResult r = vkCreateComputePipelines(vk, Backend::currentViewportPipelineCache(vk),
                                              1, &ci, nullptr, &impl_->pipeline);
        if (r == VK_SUCCESS) Backend::markViewportPipelineCacheDirty(vk);
        vkDestroyShaderModule(vk, sm, nullptr);
        if (r != VK_SUCCESS) {
            SCENE_LOG_WARN("[RasterCull] compute pipeline olusturulamadi.");
            destroy(); return false;
        }

        // Keep ordinary meshes on the smaller kernel. The region variant
        // needs many more live registers even for lanes that take pass 0.
        if (impl_->regionShader) {
            auto standard = loadCullSPV(spvPath);
            si.codeSize = standard.size()*4;
            si.pCode = standard.data();
            if (!standard.empty() && vkCreateShaderModule(vk,&si,nullptr,&sm)==VK_SUCCESS) {
                ci.stage.module = sm;
                if (vkCreateComputePipelines(vk,Backend::currentViewportPipelineCache(vk),
                        1,&ci,nullptr,&impl_->standardPipeline)==VK_SUCCESS)
                    Backend::markViewportPipelineCacheDirty(vk);
                else impl_->standardPipeline = VK_NULL_HANDLE;
                vkDestroyShaderModule(vk,sm,nullptr);
            }
        }

        std::array<VkDescriptorSetLayout, kSlotCount> layouts{};
        layouts.fill(impl_->descLayout);
        VkDescriptorSetAllocateInfo ai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        ai.descriptorPool = impl_->descPool; ai.descriptorSetCount = kSlotCount;
        ai.pSetLayouts = layouts.data();
        if (vkAllocateDescriptorSets(vk, &ai, impl_->descSet.data()) != VK_SUCCESS) {
            destroy(); return false;
        }
        if (!impl_->ensureWindCore(0, 0) || !impl_->ensureWindSlots(1)) {
            SCENE_LOG_WARN("[RasterCull] foliage wind buffers could not be created; GPU culling off.");
            destroy(); return false;
        }
    }

    // ---- buffer'lar (geometrik buyume, asla kucultme) -----------------------
    const bool needGrow =
        instanceCapacity > impl_->instanceCapacity ||
        outCapacity      > impl_->outCapacity      ||
        meshCount        > impl_->meshCapacity     ||
        drawSlotCount    > impl_->drawSlotCapacity ||
        impl_->dstMatrices.buffer == VK_NULL_HANDLE;

    if (needGrow) {
        if (impl_->dstMatrices.buffer != VK_NULL_HANDLE) {
            device.waitIdle();
        }
        const uint32_t newInst  = (std::max)(instanceCapacity,
                                             impl_->instanceCapacity + impl_->instanceCapacity / 2u);
        const uint32_t newOut   = (std::max)(outCapacity,
                                             impl_->outCapacity + impl_->outCapacity / 2u);
        const uint32_t newMesh  = (std::max)(meshCount,
                                             impl_->meshCapacity + impl_->meshCapacity / 2u);
        const uint32_t newSlots = (std::max)(drawSlotCount,
                                             impl_->drawSlotCapacity + impl_->drawSlotCapacity / 2u);
        const uint32_t newChunks = (std::max)(1u, (newInst + kLocalSize - 1u) / kLocalSize + newMesh);

        impl_->destroyBuffers();

        auto make = [&](uint64_t size, VulkanRT::BufferUsage usage,
                        VulkanRT::MemoryLocation loc) {
            VulkanRT::BufferCreateInfo ci{};
            ci.size = size; ci.usage = usage; ci.location = loc; ci.initialData = nullptr;
            return device.createBuffer(ci);
        };
        using U = VulkanRT::BufferUsage;
        using M = VulkanRT::MemoryLocation;

        const char* verify = std::getenv("RAYTROPHI_SCATTER_CUT_CHECK");
        const bool auditing = verify && std::strcmp(verify,"1")==0;
        // Audit maps include the complete foliage hierarchy and all masks.
        // Ordinary draws fall back per mesh on overflow.
        impl_->mapBytes = auditing ? (4u << 20) : (512u << 10);
        for (uint32_t s = 0; s < kSlotCount; ++s) {
            impl_->bounds[s]  = make(uint64_t(newInst) * 16, U::STORAGE, M::CPU_TO_GPU);
            impl_->chunkBounds[s] = make(uint64_t(newChunks) * 16, U::STORAGE, M::CPU_TO_GPU);
            impl_->globals[s] = make(sizeof(GlobalsGPU)+(impl_->regionShader ? impl_->mapBytes : 0u),
                                     U::STORAGE,M::CPU_TO_GPU);
            if (!impl_->globals[s].buffer && impl_->regionShader) {
                impl_->globals[s] = make(sizeof(GlobalsGPU),U::STORAGE,M::CPU_TO_GPU);
                impl_->regionShader = false;
            }
            // CPU_TO_GPU selects host-coherent memory on this backend.
            impl_->results[s] = make(uint64_t(newMesh) * sizeof(MeshStateGPU),
                                     U::TRANSFER_DST, M::CPU_TO_GPU);
        }
        impl_->meshParams  = make(uint64_t(newMesh)  * sizeof(MeshBinding), U::STORAGE, M::CPU_TO_GPU);
        const uint64_t stateBytes = uint64_t(newMesh) * sizeof(MeshStateGPU);
        const char* probeMode = std::getenv("RAYTROPHI_SCATTER_DAG_PROBE");
        const bool probeCuts = probeMode && std::strcmp(probeMode,"2")==0 &&
                               stateBytes <= (126ull << 20);
        impl_->state = make(stateBytes + (probeCuts ? ((impl_->regionShader && !auditing) ? 512ull << 10 : 2ull << 20) : 0ull),
                            U::STORAGE | U::TRANSFER_SRC, M::CPU_TO_GPU);
        if (probeCuts && !impl_->state.buffer)
            impl_->state = make(stateBytes, U::STORAGE | U::TRANSFER_SRC, M::CPU_TO_GPU);
        if (probeCuts && auditing && impl_->state.size > stateBytes) {
            impl_->cutReadback = make(CutAudit::bytes + (impl_->regionShader ? CutAudit::commandBytes : 0),
                                           U::TRANSFER_DST, M::CPU_TO_GPU);
            if (impl_->cutReadback.buffer)
                impl_->cutMapped = device.mapBuffer(impl_->cutReadback);
            if (!impl_->cutMapped) {
                SCENE_LOG_WARN("[ScatterCutCheck] readback unavailable");
            }
        }
        impl_->dstMatrices = make(uint64_t(newOut)   * 64, U::STORAGE | U::VERTEX, M::GPU_ONLY);
        impl_->dstPrevious = make(uint64_t(newOut) * 64, U::STORAGE | U::VERTEX, M::GPU_ONLY);
        impl_->seen = make(uint64_t(newInst) * 8, U::STORAGE | U::TRANSFER_DST, M::GPU_ONLY);
        // ★ Mesh basina kCounterStride uint (bkz. kCounterStride);
        //   raster_cull.comp ayni adimla indeksliyor, kucultursen sinir
        //   disina yazar.
        impl_->counters    = make(uint64_t(newMesh) * kCounterStride * 4u,
                                  U::STORAGE | U::TRANSFER_DST, M::GPU_ONLY);
        VkPhysicalDeviceFeatures features{};
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceFeatures(device.getPhysicalDevice(), &features);
        vkGetPhysicalDeviceProperties(device.getPhysicalDevice(), &props);
        impl_->bandLimit = 0;
#if !defined(__ANDROID__)
        // Matches feature enablement at device creation. The original commands
        // remain available to other passes and to platforms without multi-draw.
        if (!vulkanLegacyMode() && features.multiDrawIndirect && features.drawIndirectFirstInstance &&
            (uint64_t(newSlots) + 2ull * newInst) * kCommandStride <=
                props.limits.maxStorageBufferRange && newInst <= 262144u) {
            impl_->bandLimit = (std::min)(8192u, props.limits.maxDrawIndirectCount);
        }
#endif
        const auto commandUsage = U::STORAGE | U::INDIRECT | U::TRANSFER_DST;
        if (impl_->bandLimit) {
            const uint64_t baseBytes = (uint64_t(newSlots) + 2ull * newInst) * kCommandStride;
            const uint64_t expanded = baseBytes + 65536ull*kCommandStride;
            if (impl_->regionShader && expanded <= props.limits.maxStorageBufferRange)
                impl_->cmds = make(expanded, commandUsage | U::TRANSFER_SRC, M::GPU_ONLY);
            impl_->regionCommands = impl_->cmds.buffer != VK_NULL_HANDLE;
            if (!impl_->cmds.buffer)
                impl_->cmds = make(baseBytes, commandUsage, M::GPU_ONLY);
            if (!impl_->cmds.buffer) {
                impl_->bandLimit = 0;
            }
        }
        if (!impl_->bandLimit) {
            impl_->cmds = make(uint64_t(newSlots) * kCommandStride, commandUsage, M::GPU_ONLY);
        }

        bool slotBuffersOk = true;
        for (uint32_t s = 0; s < kSlotCount; ++s) {
            if (!impl_->bounds[s].buffer || !impl_->chunkBounds[s].buffer ||
                !impl_->globals[s].buffer || !impl_->results[s].buffer) {
                slotBuffersOk = false;
                break;
            }
        }
        if (!slotBuffersOk || !impl_->meshParams.buffer ||
            !impl_->state.buffer || !impl_->dstMatrices.buffer || !impl_->dstPrevious.buffer ||
            !impl_->counters.buffer || !impl_->seen.buffer ||
            !impl_->cmds.buffer) {
            SCENE_LOG_WARN("[RasterCull] buffer ayirma basarisiz; GPU culling kapali.");
            impl_->destroyBuffers();
            return false;
        }

        for (uint32_t s = 0; s < kSlotCount; ++s) {
            impl_->boundsMapped[s]  = device.mapBuffer(impl_->bounds[s]);
            impl_->chunkBoundsMapped[s] = device.mapBuffer(impl_->chunkBounds[s]);
            impl_->globalsMapped[s] = device.mapBuffer(impl_->globals[s]);
            impl_->resultsMapped[s] = device.mapBuffer(impl_->results[s]);
            if (!impl_->boundsMapped[s] || !impl_->chunkBoundsMapped[s] ||
                !impl_->globalsMapped[s] || !impl_->resultsMapped[s]) {
                slotBuffersOk = false;
                break;
            }
        }
        impl_->meshParamsMapped = device.mapBuffer(impl_->meshParams);
        impl_->stateMapped      = device.mapBuffer(impl_->state);
        if (!slotBuffersOk || !impl_->meshParamsMapped || !impl_->stateMapped) {
            SCENE_LOG_WARN("[RasterCull] mapleme basarisiz; GPU culling kapali.");
            impl_->destroyBuffers();
            return false;
        }

        for (uint32_t s = 0; s < kSlotCount; ++s) {
            std::memset(impl_->boundsMapped[s], 0, uint64_t(newInst) * 16);
            std::memset(impl_->chunkBoundsMapped[s], 0, uint64_t(newChunks) * 16);
            std::memset(impl_->globalsMapped[s], 0, sizeof(GlobalsGPU));
            impl_->boundsFullDirty[s] = true;
            impl_->boundsDirtyRanges[s].clear();
            impl_->boundSrcInstanceBuffer[s] = VK_NULL_HANDLE;
            impl_->boundPreviousBuffer[s] = VK_NULL_HANDLE;
        }
        impl_->boundsShadow.assign(size_t(newInst) * 4u, 0.0f);
        std::memset(impl_->meshParamsMapped, 0, uint64_t(newMesh) * sizeof(MeshBinding));

        // ★ LOD esigini "cok uzak" ile tohumla: ilk kare her seyi TAM cizer,
        //   sonra butceye dogru yakinsar. Tersi (kucuk tohum) ilk kareyi
        //   tamamen proxy gosterirdi ve bu bir arizaya benzerdi.
        auto* st = static_cast<MeshStateGPU*>(impl_->stateMapped);
        for (uint32_t i = 0; i < newMesh; ++i) {
            st[i] = MeshStateGPU{ 1.0e18f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        }

        impl_->instanceCapacity = newInst;
        impl_->chunkCapacity    = newChunks;
        impl_->totalChunks      = 0;
        impl_->outCapacity      = newOut;
        impl_->meshCapacity     = newMesh;
        impl_->drawSlotCapacity = newSlots;
    }

    return true;
}

void RasterGpuCull::setGlobals(const float planes[24],
                               const float cameraPos[3],
                               uint32_t scatterTriangleTarget,
                               float lodMinDistanceSq,
                               float lodMaxDistanceSq,
                               uint32_t meshCount,
                               float lodBandWidth,
                               float lodPixelScale,
                               float screenLodBandWidth,
                               bool hiZEnabled,
                               const float* hiZPrevViewProj16,
                               float hiZMip0Width,
                               float hiZMip0Height,
                               float hiZMaxMip,
                               const float* windParams4,
                               bool materialCards) {
    GlobalsGPU g{};
    std::memcpy(g.planes, planes, sizeof(float) * 24);
    g.cameraPos[0] = cameraPos[0];
    g.cameraPos[1] = cameraPos[1];
    g.cameraPos[2] = cameraPos[2];
    g.cameraPos[3] = materialCards ? 0.0f : 1.0f;
    g.scatterTriangleTarget = scatterTriangleTarget;
    g.lodMinDistanceSq = lodMinDistanceSq;
    g.lodMaxDistanceSq = lodMaxDistanceSq;
    g.meshCount = meshCount;
    g.lodBandWidth = lodBandWidth;
    g.lodPixelScale = lodPixelScale;
    g.screenLodBandWidth = screenLodBandWidth;
    g.hiZEnabled = (hiZEnabled && hiZPrevViewProj16 && hiZMip0Width > 0.0f && hiZMip0Height > 0.0f)
        ? 1u : 0u;
    if (g.hiZEnabled != 0u) {
        std::memcpy(g.hiZPrevViewProj, hiZPrevViewProj16, sizeof(float) * 16);
        g.hiZParams[0] = hiZMip0Width;
        g.hiZParams[1] = hiZMip0Height;
        g.hiZParams[2] = hiZMaxMip;
        g.hiZParams[3] = 1.0e-4f;
        // Capture the draw and compute decisions together for this frame.
        // Bit 3 identifies the dual index range. Legacy hosts only set bit 0.
        const auto flags = RasterControls::read();
        g.hiZEnabled |= 8u | (flags & RasterControls::diagnostics);
        if (impl_->bandLimit && (flags & RasterControls::bands)) {
            g.hiZEnabled |= RasterControls::bands;
        }
    }
    if (windParams4) {
        std::memcpy(g.windParams, windParams4, sizeof(float) * 4);
    }
    impl_->globalsShadow = g;
    impl_->globalsShadowValid = true;
}

void RasterGpuCull::setFeedback(const std::vector<uint8_t>& meshes, uint32_t generation,
                                uint32_t period) {
    const bool current = generation == impl_->layoutGeneration;
    impl_->feedbackMeshes = current ? meshes : std::vector<uint8_t>{};
    impl_->feedbackPeriod = current ? period : 0u;
}
uint32_t RasterGpuCull::layoutGeneration() const { return impl_->layoutGeneration; }
uint32_t RasterGpuCull::feedbackFrame() const { return impl_->feedbackFrame; }
void* RasterGpuCull::seenBuffer() const { return impl_->seen.buffer; }

void RasterGpuCull::setMeshBindings(const std::vector<MeshBinding>& bindings,
        const std::vector<const ScatterCutData*>& cuts) {
    // Source indices may name other instances now: age every stamp out.
    ++impl_->layoutGeneration;
    impl_->feedbackFrame += 1000u;
    impl_->feedbackMeshes.clear();
    impl_->clearRegions();
    impl_->cutJobs.clear();
    impl_->cutTick = 0;
    impl_->audit = {};
    impl_->readableCount = 0;
    impl_->resultCounts.fill(0);
    impl_->bindings = bindings;
    impl_->activeMeshCount =
        (std::min)(static_cast<uint32_t>(bindings.size()), impl_->meshCapacity);
    impl_->ranges.assign(impl_->drawSlotCapacity, Impl::Range{});
    impl_->usedCommands = impl_->drawSlotCapacity;
    uint32_t chunkCursor = 0;
    for (uint32_t i = 0; i < impl_->activeMeshCount; ++i) {
        auto& b = impl_->bindings[i];
        b.bandBase = 0;
        if (b.instanceCount && b.instanceCount <= impl_->bandLimit &&
            (b.bands[3] > 0 || b.bands[43] > 0) &&
            (impl_->usedCommands + uint64_t(b.instanceCount) * 2) * kCommandStride <=
                impl_->cmds.size) {
            b.bandBase = impl_->usedCommands;
            const uint32_t slots[] = {b.lod1DrawSlot, b.lod2DrawSlot};
            for (uint32_t level = 0; level < 2; ++level) {
                if (slots[level] < impl_->ranges.size() && b.bands[40 * level + 3] > 0) {
                    impl_->ranges[slots[level]] = {impl_->usedCommands, b.instanceCount};
                }
                impl_->usedCommands += b.instanceCount;
            }
        }
        const uint32_t chunks = (b.instanceCount + kLocalSize - 1u) / kLocalSize;
        if (chunks > 0u && chunkCursor + chunks <= impl_->chunkCapacity) {
            b.chunkBase = chunkCursor;
            chunkCursor += chunks;
        } else {
            b.chunkBase = 0u;
        }
    }
    impl_->totalChunks = chunkCursor;
    // Called only after draining all slots. State tail is never in the CPU
    // readback range. Reject an entire prototype if either budget is exhausted.
    if (impl_->regionShader) impl_->beginPages(cuts);
    if (!cuts.empty() && impl_->stateMapped) {
        auto* data = static_cast<uint32_t*>(impl_->stateMapped);
        uint64_t cursor = uint64_t(impl_->meshCapacity)*sizeof(MeshStateGPU)/4;
        uint64_t work = 0;
        const uint64_t cap = impl_->geometryLimit;
        uint64_t remainingBytes = cap - (std::min)(cap,impl_->geometryBytes);
        if (impl_->regionCommands && impl_->bandLimit)
            impl_->regions.resize(impl_->activeMeshCount);
        for (uint32_t i=0; i<impl_->activeMeshCount && i<cuts.size(); ++i) {
            if (!cuts[i] || cuts[i]->words.empty() || cuts[i]->words.size()%8) continue;
            const auto& table = cuts[i]->words;
            const auto& b = bindings[i];
            const uint64_t count = table.size()/8;
            const uint64_t maskWords = ((count+31)/32)*b.instanceCount;
            const uint64_t end = cursor + 2 + table.size() + maskWords;
            if (!b.instanceCount || end > impl_->state.size/4 ||
                work + count*b.instanceCount > 8000000ull ||
                uint64_t(b.trianglesPerInstance)*b.instanceCount > UINT32_MAX) {
                SCENE_LOG_INFO("[ScatterCut] budget skip mesh=" + std::to_string(i));
                continue;
            }
            if (!impl_->regions.empty() && end+3 <= impl_->state.size/4 &&
                impl_->installRegion(i,*cuts[i],uint32_t(cursor+3),remainingBytes))
                cursor += 3;
            else if (impl_->regionShader && !impl_->cutMapped)
                continue; // No draw or audit will consume this mask.
            impl_->cutJobs.push_back({i,uint32_t(cursor)});
            data[cursor] = i;
            data[cursor+1] = uint32_t(count);
            std::memcpy(data+cursor+2,table.data(),table.size()*4);
            std::memset(data+cursor+2+table.size(),0,maskWords*4);
            work += count*b.instanceCount;
            cursor += 2 + table.size() + maskWords;
        }
    }
    if (impl_->regionShader) impl_->commitPages();
    if (impl_->cutMapped && !cuts.empty()) {
        SCENE_LOG_INFO("[ScatterCutCheck] jobs=" + std::to_string(impl_->cutJobs.size()));
    }
    impl_->boundsFullDirty.fill(true);
    if (!impl_->meshParamsMapped || impl_->activeMeshCount == 0) return;
    std::memcpy(impl_->meshParamsMapped, impl_->bindings.data(),
                static_cast<size_t>(impl_->activeMeshCount) * sizeof(MeshBinding));
}

void RasterGpuCull::setBounds(uint32_t firstInstance,
                              const float* centerRadius4,
                              uint32_t count) {
    if (impl_->boundsShadow.empty() || count == 0 || !centerRadius4) return;
    if (static_cast<uint64_t>(firstInstance) + count > impl_->instanceCapacity) return;
    std::memcpy(impl_->boundsShadow.data() + static_cast<size_t>(firstInstance) * 4u,
                centerRadius4, static_cast<size_t>(count) * 16u);
    impl_->markBoundsDirtyAllSlots(firstInstance, count);
}

uint64_t RasterGpuCull::takeUploadBytes() {
    const uint64_t bytes = impl_->uploadBytes;
    impl_->uploadBytes = 0;
    return bytes;
}

void RasterGpuCull::flushSlot(uint32_t slot) {
    if (g_vulkan_device_lost) {
        return;
    }
    const uint32_t s = slot % kSlotCount;
    impl_->activeSlot = s;
    impl_->readableCount = impl_->resultCounts[s];
    // Slot fence completed. Inspect the old globals and bounds BEFORE upload.
    if (impl_->audit.slot == s) {
        const auto& a = impl_->audit;
        checkCut(a, impl_->cutMapped, static_cast<const uint32_t*>(impl_->stateMapped),
                 *static_cast<const GlobalsGPU*>(impl_->globalsMapped[s]),
                 static_cast<const float*>(impl_->boundsMapped[s]),
                 impl_->bindings[a.mesh].firstInstance, impl_->bindings[a.mesh].instanceCount);
        if (a.mesh < impl_->regions.size() && impl_->regions[a.mesh].table) {
            const auto* results = static_cast<const MeshStateGPU*>(impl_->resultsMapped[s]);
            checkRegionCommands(a,impl_->cutMapped,static_cast<const uint32_t*>(impl_->stateMapped),
                                static_cast<uint32_t>(results[a.mesh].lastFull),
                                impl_->bindings[a.mesh].elementCount,
                                impl_->pageMap(s)+impl_->regions[a.mesh].map,
                                (impl_->bindings[a.mesh].flags & kFlagIndexed)!=0);
        }
        impl_->audit.slot = UINT32_MAX;
    }
    impl_->retirePages(s);
    if (!impl_->cutJobs.empty() && impl_->readableCount && impl_->cutTick++ % 240u == 0) {
        const auto* result = static_cast<const MeshStateGPU*>(impl_->resultsMapped[s]);
        for (const auto& job : impl_->cutJobs) {
            if (!result || job.mesh >= impl_->readableCount) continue;
            const auto* stats = result[job.mesh].bandStats;
            SCENE_LOG_INFO("[ScatterCut] mesh=" + std::to_string(job.mesh)
                + " frustum_instances=" + std::to_string(stats[3])
                + " selected_tris=" + std::to_string(stats[2])
                + " source_tris=" + std::to_string(uint64_t(stats[3]) *
                    impl_->bindings[job.mesh].trianglesPerInstance));
        }
    }
    if (impl_->probeMapped[s] && impl_->probeCount[s] > 0) {
        const size_t floats = size_t(impl_->probeCount[s]) * kPlantStateVec4 * 4u;
        impl_->probeSnapshot.resize(floats);
        std::memcpy(impl_->probeSnapshot.data(), impl_->probeMapped[s], floats * sizeof(float));
        impl_->probeSnapFirst = impl_->probeFirst[s];
        impl_->probeSnapCount = impl_->probeCount[s];
        impl_->probeCount[s] = 0;
    }
    if (impl_->globalsShadowValid && impl_->globalsMapped[s]) {
        std::memcpy(impl_->globalsMapped[s], &impl_->globalsShadow, sizeof(GlobalsGPU));
    }
    if (impl_->windGroupsMapped[s] && !impl_->windGroupsShadow.empty()) {
        const size_t n = (std::min<size_t>)(impl_->windGroupsShadow.size(), impl_->windGroupsCapacity);
        std::memcpy(impl_->windGroupsMapped[s], impl_->windGroupsShadow.data(), n * sizeof(WindGroupGPU));
    }
    if (!impl_->boundsMapped[s] || impl_->boundsShadow.empty()) return;
    const bool anyBoundsDirty = impl_->boundsFullDirty[s] || !impl_->boundsDirtyRanges[s].empty();
    if (impl_->boundsFullDirty[s]) {
        std::memcpy(impl_->boundsMapped[s], impl_->boundsShadow.data(),
                    static_cast<size_t>(impl_->instanceCapacity) * 16u);
        impl_->uploadBytes += static_cast<uint64_t>(impl_->instanceCapacity) * 16u;
        impl_->boundsFullDirty[s] = false;
        impl_->boundsDirtyRanges[s].clear();
    } else {
        for (const auto& range : impl_->boundsDirtyRanges[s]) {
            if (range.count == 0 ||
                static_cast<uint64_t>(range.offset) + range.count > impl_->instanceCapacity) {
                continue;
            }
            void* dst = static_cast<uint8_t*>(impl_->boundsMapped[s]) +
                        static_cast<size_t>(range.offset) * 16u;
            const float* src = impl_->boundsShadow.data() + static_cast<size_t>(range.offset) * 4u;
            std::memcpy(dst, src, static_cast<size_t>(range.count) * 16u);
            impl_->uploadBytes += static_cast<uint64_t>(range.count) * 16u;
        }
        impl_->boundsDirtyRanges[s].clear();
    }

    // Recompute conservative 256-instance chunk bounding spheres for GPU chunk culling.
    if (anyBoundsDirty && impl_->chunkBoundsMapped[s] && impl_->totalChunks > 0u) {
        auto* dstChunks = static_cast<float*>(impl_->chunkBoundsMapped[s]);
        for (uint32_t mi = 0; mi < impl_->activeMeshCount; ++mi) {
            const auto& mb = impl_->bindings[mi];
            if (mb.instanceCount < kLocalSize) continue;
            const uint32_t chunks = (mb.instanceCount + kLocalSize - 1u) / kLocalSize;
            if (mb.chunkBase + chunks > impl_->chunkCapacity) continue;
            for (uint32_t ci = 0; ci < chunks; ++ci) {
                const uint32_t localStart = ci * kLocalSize;
                const uint32_t localEnd = (std::min)(localStart + kLocalSize, mb.instanceCount);
                float lo[3] = {1e30f, 1e30f, 1e30f};
                float hi[3] = {-1e30f, -1e30f, -1e30f};
                bool anyVisible = false;
                bool hugeFallback = false;
                for (uint32_t li = localStart; li < localEnd; ++li) {
                    const uint32_t idx = mb.firstInstance + li;
                    if (idx >= impl_->instanceCapacity) continue;
                    const float* b = impl_->boundsShadow.data() + static_cast<size_t>(idx) * 4u;
                    const float r = b[3];
                    if (r < 0.0f) continue;
                    if (r >= 1.0e6f) {
                        hugeFallback = true;
                        break;
                    }
                    anyVisible = true;
                    lo[0] = (std::min)(lo[0], b[0] - r);
                    lo[1] = (std::min)(lo[1], b[1] - r);
                    lo[2] = (std::min)(lo[2], b[2] - r);
                    hi[0] = (std::max)(hi[0], b[0] + r);
                    hi[1] = (std::max)(hi[1], b[1] + r);
                    hi[2] = (std::max)(hi[2], b[2] + r);
                }
                float* outC = dstChunks + static_cast<size_t>(mb.chunkBase + ci) * 4u;
                if (hugeFallback) {
                    outC[0] = 0.0f; outC[1] = 0.0f; outC[2] = 0.0f; outC[3] = 0.0f;
                } else if (!anyVisible) {
                    outC[0] = 0.0f; outC[1] = 0.0f; outC[2] = 0.0f; outC[3] = -1.0f;
                } else {
                    outC[0] = 0.5f * (lo[0] + hi[0]);
                    outC[1] = 0.5f * (lo[1] + hi[1]);
                    outC[2] = 0.5f * (lo[2] + hi[2]);
                    const float dx = hi[0] - lo[0];
                    const float dy = hi[1] - lo[1];
                    const float dz = hi[2] - lo[2];
                    outC[3] = 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz);
                }
            }
        }
    }
}

void RasterGpuCull::flushAllSlots() {
    for (uint32_t s = 0; s < kSlotCount; ++s) {
        flushSlot(s);
    }
    impl_->activeSlot = 0;
}

void RasterGpuCull::record(void* commandBuffer, void* srcInstanceBuffer, uint32_t meshCount,
    void* previousInstanceBuffer, void* hiZImageView, void* hiZSampler) {
    if (!isReady() || !impl_->device) return;
    VkCommandBuffer cmd = static_cast<VkCommandBuffer>(commandBuffer);
    VkBuffer src = static_cast<VkBuffer>(srcInstanceBuffer);
    VkBuffer previous = previousInstanceBuffer ?
        static_cast<VkBuffer>(previousInstanceBuffer) : src;
    VkImageView hiZView = hiZImageView
        ? static_cast<VkImageView>(hiZImageView)
        : impl_->dummyHiZImage.view;
    VkSampler hiZSamp = hiZSampler
        ? static_cast<VkSampler>(hiZSampler)
        : impl_->dummyHiZSampler;
    if (cmd == VK_NULL_HANDLE || src == VK_NULL_HANDLE) return;

    const uint32_t meshes = (std::min)(meshCount, impl_->activeMeshCount);
    if (meshes == 0) return;

    const uint32_t s = impl_->activeSlot % kSlotCount;
    VkDevice vk = impl_->device->getDevice();

    // Ensure fallback 1x1 Hi-Z image is in SHADER_READ_ONLY_OPTIMAL once.
    if (!impl_->dummyHiZReady && impl_->dummyHiZImage.image != VK_NULL_HANDLE) {
        VkImageMemoryBarrier ib{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
        ib.srcAccessMask = 0;
        ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = impl_->dummyHiZImage.image;
        ib.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &ib);
        impl_->dummyHiZReady = true;
    }

    if (!hiZImageView) {
        // Drop CPU cache keys only. A rebuilt pyramid can reuse the same handle.
        for (auto& cached : impl_->boundHiZView) {
            if (cached != impl_->dummyHiZImage.view) {
                cached = VK_NULL_HANDLE;
            }
        }
    }
    // Per-slot descriptor set: slot `s` is only written after beginFrame() waited on its fence.
    if (impl_->boundSrcInstanceBuffer[s] != src || impl_->boundPreviousBuffer[s] != previous ||
        impl_->boundHiZView[s] != hiZView || impl_->boundHiZSampler[s] != hiZSamp ||
        impl_->boundWindState[s] != impl_->windState.buffer ||
        impl_->boundWindStatic[s] != impl_->windStatic.buffer ||
        impl_->boundWindGroups[s] != impl_->windGroups[s].buffer) {
        const VkBuffer bufs[11] = {
            src, impl_->bounds[s].buffer, impl_->meshParams.buffer, impl_->dstMatrices.buffer,
            impl_->counters.buffer, impl_->cmds.buffer, impl_->globals[s].buffer, impl_->state.buffer,
            previous, impl_->dstPrevious.buffer, impl_->chunkBounds[s].buffer
        };
        VkDescriptorBufferInfo bi[15]{};
        VkDescriptorImageInfo hiZInfo{ hiZSamp, hiZView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        VkWriteDescriptorSet w[16]{};
        for (uint32_t i = 0; i < 10; ++i) {
            bi[i].buffer = bufs[i]; bi[i].offset = 0; bi[i].range = VK_WHOLE_SIZE;
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = impl_->descSet[s]; w[i].dstBinding = i; w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
        }
        w[10].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[10].dstSet = impl_->descSet[s]; w[10].dstBinding = 10; w[10].descriptorCount = 1;
        w[10].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[10].pImageInfo = &hiZInfo;
        bi[10].buffer = bufs[10]; bi[10].offset = 0; bi[10].range = VK_WHOLE_SIZE;
        w[11].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[11].dstSet = impl_->descSet[s]; w[11].dstBinding = 11; w[11].descriptorCount = 1;
        w[11].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[11].pBufferInfo = &bi[10];
        const VkBuffer windBufs[4] = { impl_->windState.buffer, impl_->windStatic.buffer,
                                       impl_->windGroups[s].buffer, impl_->seen.buffer };
        for (uint32_t i = 0; i < 4; ++i) {
            bi[11 + i].buffer = windBufs[i]; bi[11 + i].offset = 0; bi[11 + i].range = VK_WHOLE_SIZE;
            w[12 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[12 + i].dstSet = impl_->descSet[s]; w[12 + i].dstBinding = 12 + i;
            w[12 + i].descriptorCount = 1;
            w[12 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[12 + i].pBufferInfo = &bi[11 + i];
        }
        vkUpdateDescriptorSets(vk, 16, w, 0, nullptr);
        impl_->boundWindState[s] = impl_->windState.buffer;
        impl_->boundWindStatic[s] = impl_->windStatic.buffer;
        impl_->boundWindGroups[s] = impl_->windGroups[s].buffer;
        impl_->boundSrcInstanceBuffer[s] = src;
        impl_->boundPreviousBuffer[s] = previous;
        impl_->boundHiZView[s] = hiZView;
        impl_->boundHiZSampler[s] = hiZSamp;
    }

    auto barrier = [&](VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
                       VkAccessFlags srcAccess, VkAccessFlags dstAccess) {
        VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = srcAccess;
        mb.dstAccessMask = dstAccess;
        vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 1, &mb, 0, nullptr, 0, nullptr);
    };

    // The compacted vertex streams and indirect commands are shared between slots.
    // Order prior draw reads before reusing them, and carry LOD state across dispatches.
    // The last shading pass stamped seen[] in its fragment stage.
    ++impl_->feedbackFrame;
    barrier(VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    // A single optional staging buffer. Round-robin batches keep the CPU
    // check bounded. Never overwrite a snapshot before its slot is retired.
    auto& audit = impl_->audit;
    bool capture = false;
    if (impl_->cutMapped && !impl_->cutJobs.empty() && audit.slot == UINT32_MAX &&
        audit.tick++ % 12 == 0) {
        auto& job = impl_->cutJobs[audit.nextJob++ % impl_->cutJobs.size()];
        const auto& b = impl_->bindings[job.mesh];
        const auto* state = static_cast<const uint32_t*>(impl_->stateMapped);
        const uint32_t nodes = state[job.offset+1];
        const VkDeviceSize stride = ((nodes+31)/32)*4ull;
        const uint32_t n = (std::min)(CutAudit::batch, b.instanceCount-job.nextInstance);
        if (job.mesh < meshes && stride*n <= CutAudit::maskBytes &&
            uint64_t(b.firstInstance)+b.instanceCount <= impl_->instanceCapacity) {
            capture = true;
            audit.passes = 0;
            audit.slot = s;
            audit.mesh = job.mesh;
            audit.table = job.offset;
            audit.first = job.nextInstance;
            audit.count = n;
            job.nextInstance = (job.nextInstance+n) % b.instanceCount;
            audit.masks = {4ull*(job.offset+2ull+nodes*8ull) + stride*audit.first, 0, stride*n};
            const VkBufferCopy matrixCopy{64ull*(b.firstInstance+audit.first),
                                          2*CutAudit::maskBytes, 64ull*n};
            barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT);
            vkCmdCopyBuffer(cmd, impl_->state.buffer, impl_->cutReadback.buffer, 1, &audit.masks);
            vkCmdCopyBuffer(cmd, src, impl_->cutReadback.buffer, 1, &matrixCopy);
            // The transfer -> compute barrier below orders history reads before pass 3.
        }
    }

    // 1) Sayaclari sifirla. Bunu atlamak "her kare bir oncekinin ustune say"
    //    demektir; instanceCount saticak ve cizim bolge disina tasacakti.
    vkCmdFillBuffer(cmd, impl_->counters.buffer, 0,
                    static_cast<VkDeviceSize>(meshes) * kCounterStride * 4u, 0);

    // ★★★ Komut buffer'ini da sifirla. HER cizilebilir mesh bir yuva alir ama
    //     HER yuva yazilmaz: LOD ayrimi kapali bir scatter grubunun proxy'si,
    //     ya da sahibi olmayan bir mesh yuvasi bos kalir. Sifirlamazsak o yuva
    //     BASLATILMAMIS GPU bellegi olur ve vkCmdDraw*Indirect onu gecerli bir
    //     komut sanip cop instanceCount ile cizer -- device lost'un sessiz
    //     kaynagi. Sifir dolgu = elementCount 0, instanceCount 0 = gecerli
    //     no-op. Maliyet birkac KB.
    vkCmdFillBuffer(cmd, impl_->cmds.buffer, 0,
                    static_cast<VkDeviceSize>((impl_->regionActive || (impl_->globalsShadow.hiZEnabled & RasterControls::bands))
                        ? impl_->usedCommands : impl_->drawSlotCapacity) * kCommandStride, 0);
    // New plant layout: every spring restarts (initialized = 0 -> equilibrium).
    if (impl_->windStateResetPending && impl_->windState.buffer) {
        vkCmdFillBuffer(cmd, impl_->windState.buffer, 0, impl_->windStateBytes, 0);
        impl_->windStateResetPending = false;
    }
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    const VkPipeline standard = impl_->standardPipeline ? impl_->standardPipeline : impl_->pipeline;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, standard);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipelineLayout,
                            0, 1, &impl_->descSet[s], 0, nullptr);

    // 1b) pass 2 -- plant wind springs, before pass 0 (which only reads them
    //     for the payload decision) and before any vertex stage reads them.
    if (impl_->windPlants > 0) {
        const uint32_t push[2] = { 2u, 0u };
        vkCmdPushConstants(cmd, impl_->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(push), push);
        vkCmdDispatch(cmd, (impl_->windPlants + kLocalSize - 1) / kLocalSize, 1, 1);
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    impl_->preparePages(s);
    // Separate counter lanes and non-overlapping state tail. The existing
    // classify -> finalize dependency also publishes these two counters.
    for (const auto& job : impl_->cutJobs) {
        if (job.mesh >= meshes) continue;
        const uint32_t push[2] = {3u, job.offset};
        vkCmdPushConstants(cmd, impl_->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(push), push);
        vkCmdDispatch(cmd,(impl_->bindings[job.mesh].instanceCount+kLocalSize-1)/kLocalSize,1,1);
    }

    // The region variant consumes pass 3 masks during classification.
    if (impl_->regionActive)
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

    // 2) pass 0 -- mesh basina bir dispatch (mesh sayisi onlarca mertebesinde;
    //    is instance sayisiyla olcekleniyor, dispatch SAYISIYLA degil).
    VkPipeline bound = standard;
    for (uint32_t i = 0; i < meshes; ++i) {
        const uint32_t n = impl_->bindings[i].instanceCount;
        if (n == 0) continue;
        const uint32_t table = impl_->regionActive ? impl_->regions[i].table : 0u;
        const VkPipeline next = table ? impl_->pipeline : standard;
        if (bound != next) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, next);
            bound = next;
        }
        const uint32_t period = i < impl_->feedbackMeshes.size() && impl_->feedbackMeshes[i]
            ? impl_->feedbackPeriod : 0u;
        const uint32_t push[4] = { table ? 4u+table : 0u, i, period, impl_->feedbackFrame };
        vkCmdPushConstants(cmd, impl_->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(push), push);
        vkCmdDispatch(cmd, (n + kLocalSize - 1) / kLocalSize, 1, 1);
    }

    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    if (bound != standard) vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, standard);
    // 3) pass 1 -- indirect komutlar + LOD esigi
    {
        const uint32_t push[2] = { 1u, 0u };
        vkCmdPushConstants(cmd, impl_->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(push), push);
        vkCmdDispatch(cmd, (meshes + kLocalSize - 1) / kLocalSize, 1, 1);
    }

    // Readback goes to the current slot. The CPU reads its prior snapshot while
    // recording, before this command buffer is submitted. Never read live LOD state.
    // Unused indirect slots retain the transfer fill, including when no
    // invocation survives classification. Publish those zeros as well.
    barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    const VkBufferCopy copy{0, 0, VkDeviceSize(meshes) * sizeof(MeshStateGPU)};
    vkCmdCopyBuffer(cmd, impl_->state.buffer, impl_->results[s].buffer, 1, &copy);
    if (capture) {
        auto selected = audit.masks;
        selected.dstOffset = CutAudit::maskBytes;
        vkCmdCopyBuffer(cmd, impl_->state.buffer, impl_->cutReadback.buffer, 1, &selected);
        if (audit.mesh < impl_->regions.size() && impl_->regions[audit.mesh].table) {
            const auto& draw = impl_->regions[audit.mesh].draw;
            const VkBufferCopy copyCommands{draw.commandOffset, CutAudit::bytes,
                                            VkDeviceSize(draw.count+draw.fallbackCount)*kCommandStride};
            vkCmdCopyBuffer(cmd, impl_->cmds.buffer, impl_->cutReadback.buffer, 1, &copyCommands);
        }
    }
    impl_->probeCount[s] = 0;
    if (impl_->probeReqCount > 0 && impl_->probe[s].buffer &&
        impl_->probeReqFirst < impl_->windPlants) {
        const uint32_t n = (std::min)(impl_->probeReqCount, impl_->windPlants - impl_->probeReqFirst);
        const VkBufferCopy pc{VkDeviceSize(impl_->probeReqFirst) * kPlantStateBytes, 0,
                              VkDeviceSize(n) * kPlantStateBytes};
        vkCmdCopyBuffer(cmd, impl_->windState.buffer, impl_->probe[s].buffer, 1, &pc);
        impl_->probeFirst[s] = impl_->probeReqFirst;
        impl_->probeCount[s] = n;
    }
    barrier(VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_HOST_READ_BIT);
    impl_->resultCounts[s] = meshes;
}

void* RasterGpuCull::compactedInstanceBuffer() const { return impl_->dstMatrices.buffer; }
void* RasterGpuCull::commandBuffer() const { return impl_->cmds.buffer; }

void RasterGpuCull::requestShadowPages(uint32_t mesh) {
    if (mesh < impl_->regions.size() && impl_->regions[mesh].asset)
        impl_->regions[mesh].shadowDemand = true;
}

void RasterGpuCull::noteRegionPass(uint32_t mesh, bool depthOnly) {
    impl_->regions[mesh].passes[impl_->activeSlot] |= depthOnly ? 1u : 2u;
    auto& audit = impl_->audit;
    if (audit.slot == impl_->activeSlot && audit.mesh == mesh)
        audit.passes |= depthOnly ? 1u : 2u;
}

const RasterGpuCull::RegionDraw* RasterGpuCull::regionDraw(uint32_t mesh, uint32_t slot) const {
    if (!impl_->regionActive || mesh >= impl_->regions.size() ||
        impl_->bindings[mesh].drawSlot != slot || !impl_->regions[mesh].draw.buffer)
        return nullptr;
    return &impl_->regions[mesh].draw;
}

bool RasterGpuCull::bandDraw(uint32_t slot, uint64_t& offset, uint32_t& count) const {
    if (!impl_->globalsShadowValid ||
        !(impl_->globalsShadow.hiZEnabled & RasterControls::bands) ||
        slot >= impl_->ranges.size() || !impl_->ranges[slot].count) {
        return false;
    }
    offset = commandOffset(impl_->ranges[slot].base);
    count = impl_->ranges[slot].count;
    return true;
}

bool RasterGpuCull::readMeshResult(uint32_t meshIndex, MeshResult& out) const {
    const auto* results = static_cast<const MeshStateGPU*>(
        impl_->resultsMapped[impl_->activeSlot]);
    if (!results || meshIndex >= impl_->readableCount || meshIndex >= impl_->activeMeshCount) {
        return false;
    }
    const auto* st = results + meshIndex;
    out.lodDistanceSq  = st->lodDistanceSq;
    out.fullInstances  = static_cast<uint32_t>(st->lastFull);
    out.proxyInstances = static_cast<uint32_t>(st->lastProxy);
    out.lod1Instances  = static_cast<uint32_t>(st->lastLod1);
    out.lod2Instances  = static_cast<uint32_t>(st->lastLod2);
    out.culledInstances = static_cast<uint32_t>(st->lastCulled);
    out.occludedInstances = static_cast<uint32_t>(st->lastOccluded);
    out.regionTrianglesSkipped = meshIndex < impl_->regions.size() ?
        impl_->regions[meshIndex].saved[impl_->activeSlot] : 0u;
    out.bandTrianglesSkipped = st->bandStats[0];
    out.bandsSkipped = st->bandStats[1];
    return true;
}

void RasterGpuCull::destroy() {
    if (!impl_ || !impl_->device) { if (impl_) impl_->device = nullptr; return; }
    VkDevice vk = impl_->device->getDevice();
    impl_->destroyBuffers();
    impl_->destroyWind();
    if (vk != VK_NULL_HANDLE) {
        if (impl_->standardPipeline) vkDestroyPipeline(vk, impl_->standardPipeline, nullptr);
        if (impl_->pipeline)       vkDestroyPipeline(vk, impl_->pipeline, nullptr);
        if (impl_->pipelineLayout) vkDestroyPipelineLayout(vk, impl_->pipelineLayout, nullptr);
        if (impl_->descLayout)     vkDestroyDescriptorSetLayout(vk, impl_->descLayout, nullptr);
        if (impl_->descPool)       vkDestroyDescriptorPool(vk, impl_->descPool, nullptr);
        if (impl_->dummyHiZSampler) vkDestroySampler(vk, impl_->dummyHiZSampler, nullptr);
    }
    if (impl_->dummyHiZImage.image) {
        impl_->device->destroyImage(impl_->dummyHiZImage);
        impl_->dummyHiZImage = VulkanRT::ImageHandle{};
    }
    impl_->dummyHiZSampler = VK_NULL_HANDLE;
    impl_->dummyHiZReady = false;
    impl_->standardPipeline = VK_NULL_HANDLE;
    impl_->pipeline = VK_NULL_HANDLE;
    impl_->pipelineLayout = VK_NULL_HANDLE;
    impl_->descLayout = VK_NULL_HANDLE;
    impl_->descPool = VK_NULL_HANDLE;
    impl_->descSet.fill(VK_NULL_HANDLE);
    impl_->instanceCapacity = 0;
    impl_->outCapacity = 0;
    impl_->meshCapacity = 0;
    impl_->drawSlotCapacity = 0;
    impl_->activeMeshCount = 0;
    impl_->bindings.clear();
    impl_->device = nullptr;
}

} // namespace Backend

namespace Backend {
void* RasterGpuCull::compactedPreviousBuffer() const {
    return impl_->dstPrevious.buffer;
}
} // namespace Backend

namespace Backend {

bool RasterGpuCull::setWindStatic(const std::vector<uint32_t>& words, uint32_t plantCount) {
    if (!impl_->device || !impl_->pipeline) return false;
    const uint64_t staticBytes = uint64_t(words.size()) * 4u;
    if (!impl_->ensureWindCore(uint64_t(plantCount) * kPlantStateBytes, staticBytes)) {
        impl_->windPlants = 0;
        return false;
    }
    if (!words.empty())
        impl_->device->uploadBuffer(impl_->windStatic, words.data(), staticBytes, 0);
    impl_->windPlants = words.empty() ? 0u : plantCount;
    impl_->windStateResetPending = true;
    return true;
}

void RasterGpuCull::setWindGroups(const std::vector<WindGroupGPU>& groups) {
    if (!impl_->device || !impl_->pipeline) return;
    if (groups.size() > impl_->windGroupsCapacity) {
        // Growth recreates the per-slot buffers; they are only read by this
        // module's compute pass, so waiting once here is enough.
        impl_->device->waitIdle();
        if (!impl_->ensureWindSlots(static_cast<uint32_t>(groups.size()))) return;
    }
    impl_->windGroupsShadow = groups;
}

void RasterGpuCull::setWindProbe(uint32_t firstPlant, uint32_t count) {
    impl_->probeReqFirst = firstPlant;
    impl_->probeReqCount = (std::min)(count, kMaxWindProbe);
}

bool RasterGpuCull::readWindProbe(std::vector<WindProbeSample>& out) const {
    out.clear();
    if (impl_->probeSnapCount == 0) return false;
    const float* f = impl_->probeSnapshot.data();
    for (uint32_t i = 0; i < impl_->probeSnapCount; ++i) {
        const float* v = f + size_t(i) * kPlantStateVec4 * 4u;
        WindProbeSample p;
        p.plant = impl_->probeSnapFirst + i;
        p.theta[0] = v[0]; p.theta[1] = v[1]; p.omega[0] = v[2]; p.omega[1] = v[3];
        p.load = v[8]; p.phase = v[10];
        p.forceDir[0] = v[12]; p.forceDir[1] = v[13];
        p.lastTime = v[16]; p.initialized = v[17] > 0.5f;
        p.branchScale = v[18]; p.leafScale = v[19];
        p.gust = v[20]; p.crossGust = v[21];
        out.push_back(p);
    }
    return true;
}

uint32_t RasterGpuCull::windPlantCount() const { return impl_->windPlants; }
void* RasterGpuCull::windPlantStateBuffer() const { return impl_->windState.buffer; }
void* RasterGpuCull::windStaticBuffer() const { return impl_->windStatic.buffer; }
uint64_t RasterGpuCull::windBufferGeneration() const { return impl_->windGeneration; }

} // namespace Backend
