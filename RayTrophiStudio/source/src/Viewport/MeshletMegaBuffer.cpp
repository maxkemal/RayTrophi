#include "Viewport/MeshletMegaBuffer.h"
#include "Viewport/ViewportPipelineCache.h"

#include "Backend/VulkanBackend.h"
#include "globals.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <vector>

namespace Backend {

namespace {

struct MeshletGpuDesc {
    float    boundSphere[4];
    float    cone[4];
    uint32_t firstIndex;
    uint32_t indexCount;
    int32_t  vertexOffset;
    uint32_t lodLevel;
    float    error;
    float    parentError;
    uint32_t flags;
    uint32_t reserved;
};
static_assert(sizeof(MeshletGpuDesc) == 64, "MeshletGpuDesc must match meshlet_cull.comp");

struct MeshletCullGlobalsGPU {
    float    planes[24];
    float    cameraPos[4]; // xyz, w = errorThresholdPx
    uint32_t meshletCount;
    uint32_t maxDrawCommands;
    float    lodPixelScale;
    uint32_t hiZEnabled;
    float    hiZPrevViewProj[16];
    float    hiZParams[4];
};
static_assert(sizeof(MeshletCullGlobalsGPU) == 208,
              "MeshletCullGlobalsGPU must match meshlet_cull.comp");

constexpr uint32_t kCounterCount = 8u;
constexpr uint32_t kLocalSize = 64u;
constexpr uint32_t kDrawCmdStride = 20u; // sizeof(VkDrawIndexedIndirectCommand)
constexpr uint32_t kMaxResidentMeshes = 4096u;

std::vector<uint32_t> loadMeshletSpv(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) return {};
    const std::streamsize size = file.tellg();
    if (size <= 0 || (size % static_cast<std::streamsize>(sizeof(uint32_t))) != 0) return {};
    std::vector<uint32_t> buf(static_cast<size_t>(size) / sizeof(uint32_t));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(buf.data()), size)) return {};
    return buf;
}

void transformPoint(const float m[16], const float p[3], float out[3]) {
    // Column-major 4x4 (matching matrixToGL).
    out[0] = m[0] * p[0] + m[4] * p[1] + m[8]  * p[2] + m[12];
    out[1] = m[1] * p[0] + m[5] * p[1] + m[9]  * p[2] + m[13];
    out[2] = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
}

float maxAxisScale(const float m[16]) {
    const float sx = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
    const float sy = std::sqrt(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
    const float sz = std::sqrt(m[8] * m[8] + m[9] * m[9] + m[10] * m[10]);
    return (std::max)(sx, (std::max)(sy, sz));
}

} // namespace

struct MeshletMegaBuffer::Impl {
    struct ResidentEntry {
        std::string key;
        uint32_t vertexOffset = 0;
        uint32_t vertexCount = 0;
        uint32_t indexOffset = 0;
        uint32_t indexCount = 0;
        uint32_t meshletOffset = 0;
        uint32_t meshletCount = 0;
        uint64_t lastUsedFrame = 0;
        bool active = true;
    };

    VulkanRT::VulkanDevice* device = nullptr;
    PFN_vkCmdDrawIndexedIndirectCount pfnDrawIndexedIndirectCount = nullptr;
    bool mdiCountSupported = false;

    VkPipeline            pipeline       = VK_NULL_HANDLE;
    VkPipelineLayout      pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout descLayout     = VK_NULL_HANDLE;
    VkDescriptorPool      descPool       = VK_NULL_HANDLE;
    VkDescriptorSet       descSet        = VK_NULL_HANDLE;

    VulkanRT::BufferHandle vertexBuf;    // positions (3 floats/vert)
    VulkanRT::BufferHandle normalBuf;    // normals (3 floats/vert)
    VulkanRT::BufferHandle uvBuf;        // uvs (2 floats/vert)
    VulkanRT::BufferHandle matIdBuf;     // matIds (1 uint/vert)
    VulkanRT::BufferHandle indexBuf;     // global uint32 indices
    VulkanRT::BufferHandle meshletBuf;   // MeshletGpuDesc[] (CPU_TO_GPU)
    VulkanRT::BufferHandle cmdBuf;       // VkDrawIndexedIndirectCommand[] (GPU_ONLY)
    VulkanRT::BufferHandle visCmdBuf;    // VkDrawIndexedIndirectCommand[] (firstInstance=meshletId)
    VulkanRT::BufferHandle counterBuf;   // uint32[8] (STORAGE | INDIRECT | TRANSFER_SRC | TRANSFER_DST)
    VulkanRT::BufferHandle readbackBuf;  // uint32[8] (CPU_TO_GPU)
    VulkanRT::BufferHandle globalsBuf;   // MeshletCullGlobalsGPU (CPU_TO_GPU)
    VulkanRT::BufferHandle instanceMatrixBuf; // mat4[kMaxResidentMeshes] (VERTEX, CPU_TO_GPU)

    void* meshletMapped  = nullptr;
    void* readbackMapped = nullptr;
    void* globalsMapped  = nullptr;
    void* instanceMatrixMapped = nullptr;

    bool     liveDrawEnabled     = false;
    bool     liveDrawActive      = false;
    uint32_t legacyMeshesSkipped = 0;

    VulkanRT::ImageHandle dummyHiZ;
    VkSampler             dummySampler = VK_NULL_HANDLE;
    bool                  dummyReady   = false;
    VkImageView           boundHiZView = VK_NULL_HANDLE;
    VkSampler             boundHiZSamp = VK_NULL_HANDLE;

    uint32_t poolBudgetMb     = 128u;
    uint32_t maxVertices      = 0;
    uint32_t maxIndices       = 0;
    uint32_t maxMeshlets      = 0;
    uint32_t usedVertices     = 0;
    uint32_t usedIndices      = 0;
    uint32_t usedMeshlets     = 0;
    uint64_t lruEvictions     = 0;

    std::vector<ResidentEntry> entries;
    std::unordered_map<std::string, size_t> keyToEntry;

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
        drop(vertexBuf, none);
        drop(normalBuf, none);
        drop(uvBuf, none);
        drop(matIdBuf, none);
        drop(indexBuf, none);
        drop(meshletBuf, meshletMapped);
        drop(cmdBuf, none);
        drop(visCmdBuf, none);
        drop(counterBuf, none);
        drop(readbackBuf, readbackMapped);
        drop(globalsBuf, globalsMapped);
        drop(instanceMatrixBuf, instanceMatrixMapped);
        entries.clear();
        keyToEntry.clear();
        usedVertices = usedIndices = usedMeshlets = 0;
        liveDrawActive = false;
        legacyMeshesSkipped = 0;
        boundHiZView = VK_NULL_HANDLE;
        boundHiZSamp = VK_NULL_HANDLE;
    }
};

MeshletMegaBuffer::MeshletMegaBuffer() : impl_(std::make_unique<Impl>()) {}
MeshletMegaBuffer::~MeshletMegaBuffer() { destroy(); }

bool MeshletMegaBuffer::ensure(VulkanRT::VulkanDevice& device,
                               const std::string& shaderDir,
                               uint32_t poolBudgetMb) {
    if (impl_->device && impl_->device != &device) {
        destroy();
    }
    impl_->device = &device;
    VkDevice vk = device.getDevice();
    if (vk == VK_NULL_HANDLE) return false;

    if (impl_->pipeline != VK_NULL_HANDLE && impl_->vertexBuf.buffer != VK_NULL_HANDLE) {
        return true;
    }

    // Resolve vkCmdDrawIndexedIndirectCount (Vulkan 1.2 core or KHR extension).
    impl_->pfnDrawIndexedIndirectCount = reinterpret_cast<PFN_vkCmdDrawIndexedIndirectCount>(
        vkGetDeviceProcAddr(vk, "vkCmdDrawIndexedIndirectCount"));
    if (!impl_->pfnDrawIndexedIndirectCount) {
        impl_->pfnDrawIndexedIndirectCount = reinterpret_cast<PFN_vkCmdDrawIndexedIndirectCount>(
            vkGetDeviceProcAddr(vk, "vkCmdDrawIndexedIndirectCountKHR"));
    }
    impl_->mdiCountSupported = (impl_->pfnDrawIndexedIndirectCount != nullptr);

    const std::string spvPath = shaderDir + "/meshlet_cull.spv";
    std::vector<uint32_t> spv = loadMeshletSpv(spvPath);
    if (spv.empty()) {
        SCENE_LOG_WARN("[MeshletMegaBuffer] meshlet_cull.spv okunamadi: " + spvPath);
        return false;
    }

    // Partition pool budget: ~60% vertices (36 B/v), ~25% indices (4 B/i), ~15% meshlet descs+cmds.
    const uint32_t budgetMb = (std::max)(32u, (std::min)(2048u, poolBudgetMb));
    impl_->poolBudgetMb = budgetMb;
    const uint64_t budgetBytes = static_cast<uint64_t>(budgetMb) * 1024ull * 1024ull;
    impl_->maxVertices = static_cast<uint32_t>((budgetBytes * 60ull / 100ull) / 36ull);
    impl_->maxIndices  = static_cast<uint32_t>((budgetBytes * 25ull / 100ull) / 4ull);
    impl_->maxMeshlets = (std::max)(4096u, static_cast<uint32_t>((budgetBytes * 15ull / 100ull) / 84ull));

    auto makeBuf = [&](uint64_t bytes, VulkanRT::BufferUsage usage, VulkanRT::MemoryLocation loc) {
        VulkanRT::BufferCreateInfo ci{};
        ci.size = bytes;
        ci.usage = usage;
        ci.location = loc;
        ci.category = VulkanRT::VramCategory::Geometry;
        return device.createBuffer(ci);
    };
    using U = VulkanRT::BufferUsage;
    using M = VulkanRT::MemoryLocation;

    impl_->vertexBuf  = makeBuf(uint64_t(impl_->maxVertices) * 12ull, U::VERTEX | U::STORAGE | U::TRANSFER_DST, M::GPU_ONLY);
    impl_->normalBuf  = makeBuf(uint64_t(impl_->maxVertices) * 12ull, U::VERTEX | U::STORAGE | U::TRANSFER_DST, M::GPU_ONLY);
    impl_->uvBuf      = makeBuf(uint64_t(impl_->maxVertices) * 8ull,  U::VERTEX | U::STORAGE | U::TRANSFER_DST, M::GPU_ONLY);
    impl_->matIdBuf   = makeBuf(uint64_t(impl_->maxVertices) * 4ull,  U::VERTEX | U::STORAGE | U::TRANSFER_DST, M::GPU_ONLY);
    impl_->indexBuf   = makeBuf(uint64_t(impl_->maxIndices)  * 4ull,  U::INDEX  | U::STORAGE | U::TRANSFER_DST, M::GPU_ONLY);
    impl_->meshletBuf = makeBuf(uint64_t(impl_->maxMeshlets) * sizeof(MeshletGpuDesc), U::STORAGE, M::CPU_TO_GPU);
    impl_->cmdBuf     = makeBuf(uint64_t(impl_->maxMeshlets) * kDrawCmdStride, U::STORAGE | U::INDIRECT, M::GPU_ONLY);
    impl_->visCmdBuf  = makeBuf(uint64_t(impl_->maxMeshlets) * kDrawCmdStride, U::STORAGE | U::INDIRECT, M::GPU_ONLY);
    impl_->counterBuf = makeBuf(uint64_t(kCounterCount) * 4ull,
                                U::STORAGE | U::INDIRECT | U::TRANSFER_SRC | U::TRANSFER_DST, M::GPU_ONLY);
    impl_->readbackBuf = makeBuf(uint64_t(kCounterCount) * 4ull, U::TRANSFER_DST, M::CPU_TO_GPU);
    impl_->globalsBuf  = makeBuf(sizeof(MeshletCullGlobalsGPU), U::STORAGE, M::CPU_TO_GPU);
    impl_->instanceMatrixBuf = makeBuf(uint64_t(kMaxResidentMeshes) * 64ull, U::VERTEX | U::STORAGE, M::CPU_TO_GPU);

    if (!impl_->vertexBuf.buffer || !impl_->indexBuf.buffer || !impl_->meshletBuf.buffer ||
        !impl_->cmdBuf.buffer || !impl_->visCmdBuf.buffer || !impl_->counterBuf.buffer ||
        !impl_->readbackBuf.buffer || !impl_->globalsBuf.buffer || !impl_->instanceMatrixBuf.buffer) {
        impl_->destroyBuffers();
        return false;
    }

    impl_->meshletMapped  = device.mapBuffer(impl_->meshletBuf);
    impl_->readbackMapped = device.mapBuffer(impl_->readbackBuf);
    impl_->globalsMapped  = device.mapBuffer(impl_->globalsBuf);
    impl_->instanceMatrixMapped = device.mapBuffer(impl_->instanceMatrixBuf);
    if (!impl_->meshletMapped || !impl_->readbackMapped || !impl_->globalsMapped ||
        !impl_->instanceMatrixMapped) {
        impl_->destroyBuffers();
        return false;
    }
    std::memset(impl_->readbackMapped, 0, kCounterCount * 4u);
    std::memset(impl_->globalsMapped, 0, sizeof(MeshletCullGlobalsGPU));
    std::memset(impl_->instanceMatrixMapped, 0, uint64_t(kMaxResidentMeshes) * 64ull);

    impl_->dummyHiZ = device.createImage2D(
        1u, 1u, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (!impl_->dummyHiZ.view || vkCreateSampler(vk, &sci, nullptr, &impl_->dummySampler) != VK_SUCCESS) {
        destroy();
        return false;
    }
    impl_->dummyReady = false;

    VkDescriptorSetLayoutBinding b[6]{};
    for (uint32_t i = 0; i < 4; ++i) {
        b[i].binding = i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    b[4].binding = 4;
    b[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    b[4].descriptorCount = 1;
    b[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    b[5].binding = 5;
    b[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b[5].descriptorCount = 1;
    b[5].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dli.bindingCount = 6;
    dli.pBindings = b;
    if (vkCreateDescriptorSetLayout(vk, &dli, nullptr, &impl_->descLayout) != VK_SUCCESS) {
        destroy();
        return false;
    }

    VkDescriptorPoolSize ps[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
    };
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = ps;
    dpi.maxSets = 1;
    if (vkCreateDescriptorPool(vk, &dpi, nullptr, &impl_->descPool) != VK_SUCCESS) {
        destroy();
        return false;
    }

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = impl_->descPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &impl_->descLayout;
    if (vkAllocateDescriptorSets(vk, &dsai, &impl_->descSet) != VK_SUCCESS) {
        destroy();
        return false;
    }

    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &impl_->descLayout;
    if (vkCreatePipelineLayout(vk, &pli, nullptr, &impl_->pipelineLayout) != VK_SUCCESS) {
        destroy();
        return false;
    }

    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = spv.size() * sizeof(uint32_t);
    smi.pCode = spv.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(vk, &smi, nullptr, &sm) != VK_SUCCESS) {
        destroy();
        return false;
    }

    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.layout = impl_->pipelineLayout;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = sm;
    cpi.stage.pName = "main";
    const VkResult r = vkCreateComputePipelines(
        vk, Backend::currentViewportPipelineCache(vk), 1, &cpi, nullptr, &impl_->pipeline);
    if (r == VK_SUCCESS) Backend::markViewportPipelineCacheDirty(vk);
    vkDestroyShaderModule(vk, sm, nullptr);
    if (r != VK_SUCCESS) {
        destroy();
        return false;
    }

    SCENE_LOG_INFO("[MeshletMegaBuffer] Pool ready: " + std::to_string(budgetMb) +
                   " MB (maxVerts=" + std::to_string(impl_->maxVertices) +
                   ", maxTris=" + std::to_string(impl_->maxIndices / 3u) +
                   ", maxMeshlets=" + std::to_string(impl_->maxMeshlets) +
                   ", mdiCount=" + std::string(impl_->mdiCountSupported ? "yes" : "fallback") + ")");
    return true;
}

bool MeshletMegaBuffer::hasMesh(const std::string& meshKey) const {
    auto it = impl_->keyToEntry.find(meshKey);
    return it != impl_->keyToEntry.end() && impl_->entries[it->second].active;
}

void MeshletMegaBuffer::setLiveDrawEnabled(bool enabled) {
    impl_->liveDrawEnabled = enabled;
    if (!enabled) {
        impl_->liveDrawActive = false;
        impl_->legacyMeshesSkipped = 0;
    }
}

bool MeshletMegaBuffer::isLiveDrawEnabled() const {
    return impl_->liveDrawEnabled;
}

void MeshletMegaBuffer::noteLiveFrameStats(uint32_t legacyMeshesSkipped, bool drewLive) {
    impl_->legacyMeshesSkipped = legacyMeshesSkipped;
    impl_->liveDrawActive = drewLive;
}

void MeshletMegaBuffer::clearResident() {
    impl_->entries.clear();
    impl_->keyToEntry.clear();
    impl_->usedVertices = 0;
    impl_->usedIndices = 0;
    impl_->usedMeshlets = 0;
    impl_->liveDrawActive = false;
    impl_->legacyMeshesSkipped = 0;
}

bool MeshletMegaBuffer::uploadDag(const std::string& meshKey,
                                  const MeshletBuilder::DagOutput& dag,
                                  const float worldMatrix16[16],
                                  uint64_t frameIndex) {
    if (!impl_->device || !impl_->vertexBuf.buffer || dag.meshlets.empty() || dag.positions.empty()) {
        return false;
    }
    auto existingIt = impl_->keyToEntry.find(meshKey);
    if (existingIt != impl_->keyToEntry.end() && impl_->entries[existingIt->second].active) {
        impl_->entries[existingIt->second].lastUsedFrame = frameIndex;
        return true;
    }

    const uint32_t vCount = static_cast<uint32_t>(dag.positions.size() / 3u);
    const uint32_t mCount = static_cast<uint32_t>(dag.meshlets.size());
    std::vector<uint32_t> expandedIndices;
    expandedIndices.reserve(dag.localTriangleIndices.size());
    for (const auto& md : dag.meshlets) {
        for (uint32_t t = 0; t < md.triangleCount * 3u; ++t) {
            const uint8_t localV = dag.localTriangleIndices[md.triangleOffset + t];
            expandedIndices.push_back(dag.uniqueVertexIndices[md.vertexOffset + localV]);
        }
    }
    const uint32_t iCount = static_cast<uint32_t>(expandedIndices.size());

    // LRU reset if pool capacity is exceeded (simple ring/reset when full).
    if (impl_->usedVertices + vCount > impl_->maxVertices ||
        impl_->usedIndices + iCount > impl_->maxIndices ||
        impl_->usedMeshlets + mCount > impl_->maxMeshlets ||
        impl_->entries.size() >= kMaxResidentMeshes) {
        if (vCount > impl_->maxVertices || iCount > impl_->maxIndices || mCount > impl_->maxMeshlets) {
            return false;
        }
        impl_->lruEvictions += impl_->entries.size();
        impl_->entries.clear();
        impl_->keyToEntry.clear();
        impl_->usedVertices = 0;
        impl_->usedIndices = 0;
        impl_->usedMeshlets = 0;
    }

    const uint32_t vOff = impl_->usedVertices;
    const uint32_t iOff = impl_->usedIndices;
    const uint32_t mOff = impl_->usedMeshlets;
    const uint32_t instanceSlot = static_cast<uint32_t>(impl_->entries.size());

    // Store per-mesh world matrix for Material Preview vertex input bindings 3 & 5.
    if (impl_->instanceMatrixMapped && instanceSlot < kMaxResidentMeshes) {
        float mat[16];
        std::memcpy(mat, worldMatrix16, sizeof(mat));
        // Clear packed raster visibility & foliage wind flags in column w slots.
        mat[3] = 0.0f;  // vObjectRandom
        mat[7] = 0.0f;  // camera visible
        mat[11] = 0.0f; // shadow caster
        mat[15] = 0.0f; // no foliage wind
        std::memcpy(static_cast<float*>(impl_->instanceMatrixMapped) + size_t(instanceSlot) * 16u,
                    mat, sizeof(mat));
    }

    impl_->device->uploadBuffer(impl_->vertexBuf, dag.positions.data(),
                                dag.positions.size() * sizeof(float), uint64_t(vOff) * 12ull);
    if (dag.normals.size() == size_t(vCount) * 3u) {
        impl_->device->uploadBuffer(impl_->normalBuf, dag.normals.data(),
                                    dag.normals.size() * sizeof(float), uint64_t(vOff) * 12ull);
    }
    if (dag.uvs.size() == size_t(vCount) * 2u) {
        impl_->device->uploadBuffer(impl_->uvBuf, dag.uvs.data(),
                                    dag.uvs.size() * sizeof(float), uint64_t(vOff) * 8ull);
    }
    if (dag.matIds.size() == vCount) {
        impl_->device->uploadBuffer(impl_->matIdBuf, dag.matIds.data(),
                                    dag.matIds.size() * sizeof(uint32_t), uint64_t(vOff) * 4ull);
    }
    impl_->device->uploadBuffer(impl_->indexBuf, expandedIndices.data(),
                                expandedIndices.size() * sizeof(uint32_t), uint64_t(iOff) * 4ull);

    auto* dstDescs = static_cast<MeshletGpuDesc*>(impl_->meshletMapped) + mOff;
    const float scale = maxAxisScale(worldMatrix16);
    uint32_t curIdx = iOff;
    for (uint32_t i = 0; i < mCount; ++i) {
        const auto& md = dag.meshlets[i];
        MeshletGpuDesc gd{};
        transformPoint(worldMatrix16, md.boundCenter, gd.boundSphere);
        gd.boundSphere[3] = md.boundRadius * scale;
        gd.cone[0] = worldMatrix16[0] * md.coneAxis[0] + worldMatrix16[4] * md.coneAxis[1] + worldMatrix16[8] * md.coneAxis[2];
        gd.cone[1] = worldMatrix16[1] * md.coneAxis[0] + worldMatrix16[5] * md.coneAxis[1] + worldMatrix16[9] * md.coneAxis[2];
        gd.cone[2] = worldMatrix16[2] * md.coneAxis[0] + worldMatrix16[6] * md.coneAxis[1] + worldMatrix16[10] * md.coneAxis[2];
        const float cLen = std::sqrt(gd.cone[0] * gd.cone[0] + gd.cone[1] * gd.cone[1] + gd.cone[2] * gd.cone[2]);
        if (cLen > 1e-5f) { gd.cone[0] /= cLen; gd.cone[1] /= cLen; gd.cone[2] /= cLen; }
        gd.cone[3] = md.coneCutoff;
        gd.firstIndex = curIdx;
        gd.indexCount = md.triangleCount * 3u;
        gd.vertexOffset = static_cast<int32_t>(vOff);
        gd.lodLevel = md.lodLevel;
        gd.error = md.error * scale;
        gd.parentError = md.parentError < 1e20f ? (md.parentError * scale) : 1.0e30f;
        gd.flags = 1u;
        gd.reserved = instanceSlot;
        dstDescs[i] = gd;
        curIdx += gd.indexCount;
    }

    Impl::ResidentEntry entry;
    entry.key = meshKey;
    entry.vertexOffset = vOff;
    entry.vertexCount = vCount;
    entry.indexOffset = iOff;
    entry.indexCount = iCount;
    entry.meshletOffset = mOff;
    entry.meshletCount = mCount;
    entry.lastUsedFrame = frameIndex;
    impl_->keyToEntry[meshKey] = impl_->entries.size();
    impl_->entries.push_back(std::move(entry));

    impl_->usedVertices += vCount;
    impl_->usedIndices += iCount;
    impl_->usedMeshlets += mCount;
    return true;
}

void MeshletMegaBuffer::recordCull(void* commandBuffer,
                                   const MegaBufferCullParams& params,
                                   void* hiZImageView,
                                   void* hiZSampler) {
    if (!impl_->device || !impl_->pipeline || impl_->usedMeshlets == 0u || !commandBuffer) return;
    VkCommandBuffer cmd = static_cast<VkCommandBuffer>(commandBuffer);
    VkDevice vk = impl_->device->getDevice();

    if (!impl_->dummyReady && impl_->dummyHiZ.image) {
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = impl_->dummyHiZ.image;
        ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &ib);
        impl_->dummyReady = true;
    }

    VkImageView hv = hiZImageView ? static_cast<VkImageView>(hiZImageView) : impl_->dummyHiZ.view;
    VkSampler hs = hiZSampler ? static_cast<VkSampler>(hiZSampler) : impl_->dummySampler;
    if (impl_->boundHiZView != hv || impl_->boundHiZSamp != hs) {
        const VkBuffer bufs[5] = {
            impl_->meshletBuf.buffer, impl_->cmdBuf.buffer,
            impl_->counterBuf.buffer, impl_->globalsBuf.buffer,
            impl_->visCmdBuf.buffer
        };
        VkDescriptorBufferInfo bi[5]{};
        VkDescriptorImageInfo hi{hs, hv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w[6]{};
        for (uint32_t i = 0; i < 4; ++i) {
            bi[i] = {bufs[i], 0, VK_WHOLE_SIZE};
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = impl_->descSet;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
        }
        w[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[4].dstSet = impl_->descSet;
        w[4].dstBinding = 4;
        w[4].descriptorCount = 1;
        w[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[4].pImageInfo = &hi;
        bi[4] = {bufs[4], 0, VK_WHOLE_SIZE};
        w[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[5].dstSet = impl_->descSet;
        w[5].dstBinding = 5;
        w[5].descriptorCount = 1;
        w[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[5].pBufferInfo = &bi[4];
        vkUpdateDescriptorSets(vk, 6, w, 0, nullptr);
        impl_->boundHiZView = hv;
        impl_->boundHiZSamp = hs;
    }

    MeshletCullGlobalsGPU g{};
    std::memcpy(g.planes, params.planes, sizeof(g.planes));
    g.cameraPos[0] = params.cameraPos[0];
    g.cameraPos[1] = params.cameraPos[1];
    g.cameraPos[2] = params.cameraPos[2];
    g.cameraPos[3] = params.errorThresholdPx;
    g.meshletCount = impl_->usedMeshlets;
    g.maxDrawCommands = impl_->maxMeshlets;
    g.lodPixelScale = params.lodPixelScale;
    g.hiZEnabled = params.hiZEnabled ? 1u : 0u;
    if (params.hiZEnabled) {
        std::memcpy(g.hiZPrevViewProj, params.hiZPrevViewProj, sizeof(g.hiZPrevViewProj));
        g.hiZParams[0] = params.hiZMip0Width;
        g.hiZParams[1] = params.hiZMip0Height;
        g.hiZParams[2] = params.hiZMaxMip;
        g.hiZParams[3] = 1.0e-4f;
    }
    std::memcpy(impl_->globalsMapped, &g, sizeof(g));

    vkCmdFillBuffer(cmd, impl_->counterBuf.buffer, 0, kCounterCount * 4u, 0);
    if (!impl_->mdiCountSupported) {
        vkCmdFillBuffer(cmd, impl_->cmdBuf.buffer, 0,
                        uint64_t(impl_->usedMeshlets) * kDrawCmdStride, 0);
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipelineLayout,
                            0, 1, &impl_->descSet, 0, nullptr);
    vkCmdDispatch(cmd, (impl_->usedMeshlets + kLocalSize - 1u) / kLocalSize, 1, 1);

    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);

    const VkBufferCopy copy{0, 0, kCounterCount * 4u};
    vkCmdCopyBuffer(cmd, impl_->counterBuf.buffer, impl_->readbackBuf.buffer, 1, &copy);
}

void MeshletMegaBuffer::recordDraw(void* commandBuffer) {
    if (!impl_->device || impl_->usedMeshlets == 0u || !commandBuffer) return;
    VkCommandBuffer cmd = static_cast<VkCommandBuffer>(commandBuffer);
    const VkBuffer vbs[6] = {
        impl_->vertexBuf.buffer,
        impl_->normalBuf.buffer,
        impl_->matIdBuf.buffer,
        impl_->instanceMatrixBuf.buffer,
        impl_->uvBuf.buffer,
        impl_->instanceMatrixBuf.buffer
    };
    const VkDeviceSize offsets[6] = {0, 0, 0, 0, 0, 0};
    vkCmdBindVertexBuffers(cmd, 0, 6, vbs, offsets);
    vkCmdBindIndexBuffer(cmd, impl_->indexBuf.buffer, 0, VK_INDEX_TYPE_UINT32);
    if (impl_->mdiCountSupported && impl_->pfnDrawIndexedIndirectCount) {
        impl_->pfnDrawIndexedIndirectCount(
            cmd, impl_->cmdBuf.buffer, 0, impl_->counterBuf.buffer, 0,
            impl_->usedMeshlets, kDrawCmdStride);
    } else {
        vkCmdDrawIndexedIndirect(cmd, impl_->cmdBuf.buffer, 0, impl_->usedMeshlets, kDrawCmdStride);
    }
}

void MeshletMegaBuffer::recordVisDraw(void* commandBuffer) {
    if (!impl_->device || impl_->usedMeshlets == 0u || !commandBuffer) return;
    VkCommandBuffer cmd = static_cast<VkCommandBuffer>(commandBuffer);
    const VkBuffer vb = impl_->vertexBuf.buffer;
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &offset);
    vkCmdBindIndexBuffer(cmd, impl_->indexBuf.buffer, 0, VK_INDEX_TYPE_UINT32);
    if (impl_->mdiCountSupported && impl_->pfnDrawIndexedIndirectCount) {
        impl_->pfnDrawIndexedIndirectCount(
            cmd, impl_->visCmdBuf.buffer, 0, impl_->counterBuf.buffer, 0,
            impl_->usedMeshlets, kDrawCmdStride);
    } else {
        vkCmdDrawIndexedIndirect(cmd, impl_->visCmdBuf.buffer, 0, impl_->usedMeshlets, kDrawCmdStride);
    }
}

MeshletMegaBuffer::RawBuffers MeshletMegaBuffer::rawBuffers() const {
    RawBuffers out{};
    out.vertexBuf         = impl_->vertexBuf.buffer;
    out.normalBuf         = impl_->normalBuf.buffer;
    out.uvBuf             = impl_->uvBuf.buffer;
    out.matIdBuf          = impl_->matIdBuf.buffer;
    out.indexBuf          = impl_->indexBuf.buffer;
    out.meshletBuf        = impl_->meshletBuf.buffer;
    out.instanceMatrixBuf = impl_->instanceMatrixBuf.buffer;
    out.visCmdBuf         = impl_->visCmdBuf.buffer;
    out.counterBuf        = impl_->counterBuf.buffer;
    out.usedMeshlets      = impl_->usedMeshlets;
    out.mdiCountSupported = impl_->mdiCountSupported;
    return out;
}

MegaBufferStats MeshletMegaBuffer::stats() const {
    MegaBufferStats s;
    s.ready = impl_->pipeline != VK_NULL_HANDLE && impl_->vertexBuf.buffer != VK_NULL_HANDLE;
    s.mdi_count_supported = impl_->mdiCountSupported;
    s.live_draw_enabled = impl_->liveDrawEnabled;
    s.live_draw_active = impl_->liveDrawActive;
    s.legacy_meshes_skipped = impl_->legacyMeshesSkipped;
    s.pool_budget_mb = impl_->poolBudgetMb;
    const uint64_t usedBytes = uint64_t(impl_->usedVertices) * 36ull +
                               uint64_t(impl_->usedIndices) * 4ull +
                               uint64_t(impl_->usedMeshlets) * sizeof(MeshletGpuDesc);
    s.used_vram_mb = static_cast<float>(usedBytes) / (1024.0f * 1024.0f);
    s.resident_meshes = static_cast<uint32_t>(impl_->entries.size());
    s.resident_meshlets = impl_->usedMeshlets;
    s.lru_evictions = impl_->lruEvictions;
    if (impl_->readbackMapped) {
        const auto* c = static_cast<const uint32_t*>(impl_->readbackMapped);
        s.visible_meshlets = c[0];
        s.lod0_drawn       = c[1];
        s.lod1_drawn       = c[2];
        s.lod_skipped      = c[3];
        s.frustum_culled   = c[4];
        s.cone_culled      = c[5];
        s.hiz_culled       = c[6];
    }
    return s;
}

void MeshletMegaBuffer::destroy() {
    if (!impl_ || !impl_->device) {
        if (impl_) impl_->device = nullptr;
        return;
    }
    VkDevice vk = impl_->device->getDevice();
    impl_->destroyBuffers();
    if (vk != VK_NULL_HANDLE) {
        if (impl_->pipeline)       vkDestroyPipeline(vk, impl_->pipeline, nullptr);
        if (impl_->pipelineLayout) vkDestroyPipelineLayout(vk, impl_->pipelineLayout, nullptr);
        if (impl_->descLayout)     vkDestroyDescriptorSetLayout(vk, impl_->descLayout, nullptr);
        if (impl_->descPool)       vkDestroyDescriptorPool(vk, impl_->descPool, nullptr);
        if (impl_->dummySampler)   vkDestroySampler(vk, impl_->dummySampler, nullptr);
    }
    if (impl_->dummyHiZ.image) {
        impl_->device->destroyImage(impl_->dummyHiZ);
        impl_->dummyHiZ = VulkanRT::ImageHandle{};
    }
    impl_->pipeline = VK_NULL_HANDLE;
    impl_->pipelineLayout = VK_NULL_HANDLE;
    impl_->descLayout = VK_NULL_HANDLE;
    impl_->descPool = VK_NULL_HANDLE;
    impl_->descSet = VK_NULL_HANDLE;
    impl_->dummySampler = VK_NULL_HANDLE;
    impl_->dummyReady = false;
    impl_->device = nullptr;
}

} // namespace Backend
