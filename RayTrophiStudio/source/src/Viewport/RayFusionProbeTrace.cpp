// RayFusion Adım 1b-α — probe üreticisi: ray query ile görünürlük, arazi
// sıçraması ve çoklu sıçrama (asenkron 4-yuvalı halka).
//
// Üretilen değerin BİRİMİ tüketiciye aittir: rfSampleProbeCombined normal
// yönünde okur ve doğrudan albedo ile çarpar, yani texel "normali bu olan
// yüzeyin gördüğü kosinüs ağırlıklı ortalama ışıma"dır (irradiance/PI).

#include "Backend/VulkanBackend.h"
#include "Backend/VulkanMaterialTextureBinding.h"
#include "RayFusion/ProbeCascade.h"
#include "RayFusion/ProbeField.h"
#include "RayFusionProbeBridge.h"
#include "globals.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Backend {
namespace {

// Shader'daki RF_RAYS ve local_size_x ile AYNI olmak zorunda.
constexpr uint32_t kProbeTraceRays = 64u;
constexpr uint32_t kProbeTraceLocalSize = 64u;
constexpr uint32_t kProbeTraceRing = 8u;
constexpr uint32_t kCounterStampOffset = 48u;
constexpr uint32_t kCounterBufferBytes = 64u;
static_assert(sizeof(RayFusion::BounceCounters) <= kCounterStampOffset,
              "BounceCounters must fit before completedSerial stamp");

constexpr float kProbeRayTMax = RayFusion::kProbeTraceDistance;
constexpr float kProbeRayTMin = 0.05f;
constexpr float kProbeDistancePower = 8.0f;

struct alignas(16) ProbeTracePush {
    float params[4];  // x = probe sayısı, y = tmin, z = tmax, w = ışın sayısı
    float params2[4]; // x = mesafe lobu kuvveti, y = bounce, z = packed lights|hair, w = pages
};
static_assert(sizeof(ProbeTracePush) == 32u, "rayfusion_probe_trace.comp push ABI");

std::vector<uint32_t> loadProbeTraceSpv(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return {};
    const std::streamsize bytes = file.tellg();
    if (bytes <= 0 || (bytes % 4) != 0) return {};
    file.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4u);
    if (!file.read(reinterpret_cast<char*>(words.data()), bytes)) return {};
    return words;
}

struct LiveFieldBinding {
    VkBuffer texels = VK_NULL_HANDLE;
    VkBuffer gridParams = VK_NULL_HANDLE;
};

struct PendingAsyncHandshake {
    bool active = false;
    std::vector<RayFusion::Ticket> tickets;
};

std::mutex g_probeBridgeMutex;
std::unordered_map<const void*, LiveFieldBinding> g_liveFieldByOwner;
std::unordered_map<const void*, PendingAsyncHandshake> g_pendingSubmitByOwner;
std::unordered_map<const void*, std::weak_ptr<RayFusionProbeTraceResources>> g_traceStateByOwner;

} // namespace

class RayFusionProbeTraceResources {
public:
    struct RingSlot {
        VkDescriptorSet set = VK_NULL_HANDLE;
        VulkanRT::BufferHandle origins;  // vec4 per probe (CPU -> GPU)
        VulkanRT::BufferHandle results;  // ProbeTexel array (GPU -> CPU)
        VulkanRT::BufferHandle counters; // BounceCounters + 4B completedSerial (GPU -> CPU)
        uint64_t textureGeneration = 0;
        uint32_t pendingSerial = 0;
        uint32_t probeCount = 0;
        bool discarded = false;
        std::vector<RayFusion::Ticket> tickets;
    };

    VulkanRT::VulkanDevice* device = nullptr;
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;
    double timestampPeriodMs = 0.0;
    std::array<RingSlot, kProbeTraceRing> ring{};
    uint32_t ringCursor = 0;
    uint32_t nextSerial = 1;
    uint32_t capacity = 0;
    uint32_t textureArrayLen = 1u;

    RayFusion::BounceCounters lastCounters{};
    bool ready = false;
    uint64_t dispatches = 0;
    uint64_t probesTraced = 0;
    double lastTraceMs = 0.0;
    std::string inactiveReason;
};

namespace ProbeTraceBridge {

void setLiveFieldBuffers(const void* owner, VkBuffer texels, VkBuffer gridParams) {
    std::lock_guard<std::mutex> lock(g_probeBridgeMutex);
    if (owner) g_liveFieldByOwner[owner] = {texels, gridParams};
}

void clearLiveFieldBuffers(const void* owner) {
    std::lock_guard<std::mutex> lock(g_probeBridgeMutex);
    g_liveFieldByOwner.erase(owner);
}

void getLiveFieldBuffers(const void* owner, VkBuffer& outTexels, VkBuffer& outGridParams) {
    std::lock_guard<std::mutex> lock(g_probeBridgeMutex);
    auto it = g_liveFieldByOwner.find(owner);
    if (it == g_liveFieldByOwner.end()) {
        outTexels = VK_NULL_HANDLE;
        outGridParams = VK_NULL_HANDLE;
        return;
    }
    outTexels = it->second.texels;
    outGridParams = it->second.gridParams;
}

void beginAsyncSubmit(const void* owner, std::vector<RayFusion::Ticket> tickets) {
    std::lock_guard<std::mutex> lock(g_probeBridgeMutex);
    g_pendingSubmitByOwner[owner] = {true, std::move(tickets)};
}

void endAsyncSubmit(const void* owner) {
    std::lock_guard<std::mutex> lock(g_probeBridgeMutex);
    g_pendingSubmitByOwner.erase(owner);
}

bool hasAsyncInFlight(const void* owner) { return asyncInFlightCount(owner) != 0u; }

uint32_t asyncInFlightCount(const void* owner) {
    std::shared_ptr<RayFusionProbeTraceResources> state;
    {
        std::lock_guard<std::mutex> lock(g_probeBridgeMutex);
        auto it = g_traceStateByOwner.find(owner);
        if (it != g_traceStateByOwner.end()) state = it->second.lock();
    }
    if (!state || !state->ready) return 0u;
    uint32_t count = 0;
    for (const auto& slot : state->ring) {
        if (slot.pendingSerial != 0u) ++count;
    }
    return count;
}

void discardAsyncInFlight(const void* owner) {
    std::shared_ptr<RayFusionProbeTraceResources> state;
    {
        std::lock_guard<std::mutex> lock(g_probeBridgeMutex);
        auto it = g_traceStateByOwner.find(owner);
        if (it != g_traceStateByOwner.end()) state = it->second.lock();
    }
    if (!state || !state->ready) return;
    for (auto& slot : state->ring) {
        if (slot.pendingSerial != 0u) {
            slot.discarded = true;
            slot.tickets.clear();
        }
    }
}

bool pollAsyncResult(const void* owner, AsyncBatchResult& out) {
    out = {};
    std::shared_ptr<RayFusionProbeTraceResources> state;
    {
        std::lock_guard<std::mutex> lock(g_probeBridgeMutex);
        auto it = g_traceStateByOwner.find(owner);
        if (it != g_traceStateByOwner.end()) state = it->second.lock();
    }
    if (!state || !state->ready || !state->device) return false;

    state->device->reclaimAsyncCommands(false);
    for (uint32_t i = 0; i < kProbeTraceRing; ++i) {
        auto& slot = state->ring[i];
        if (slot.pendingSerial == 0u) continue;
        out.hadWork = true;

        uint32_t gpuSerial = 0u;
        state->device->downloadBuffer(slot.counters, &gpuSerial, sizeof(gpuSerial),
                                      kCounterStampOffset);
        if (gpuSerial != slot.pendingSerial) continue;

        RayFusion::BounceCounters c{};
        state->device->downloadBuffer(slot.counters, &c, sizeof(c), 0u);
        state->lastCounters = c;

        if (state->queryPool != VK_NULL_HANDLE && state->timestampPeriodMs > 0.0) {
            uint64_t ts[2]{};
            if (vkGetQueryPoolResults(state->device->getDevice(), state->queryPool,
                                      i * 2u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                ts[1] >= ts[0]) {
                state->lastTraceMs = static_cast<double>(ts[1] - ts[0]) *
                                     state->timestampPeriodMs;
            }
        }

        const uint32_t count = slot.probeCount;
        const bool discarded = slot.discarded;
        slot.pendingSerial = 0u;
        slot.probeCount = 0u;
        slot.discarded = false;
        ++state->dispatches;
        state->probesTraced += count;

        if (!discarded && count > 0u && !slot.tickets.empty()) {
            out.texels.resize(static_cast<size_t>(count) * RayFusion::kProbeTexels);
            state->device->downloadBuffer(
                slot.results, out.texels.data(),
                out.texels.size() * sizeof(RayFusion::ProbeTexel), 0u);
            out.tickets = std::move(slot.tickets);
            out.ready = true;
            return true;
        }
        slot.tickets.clear();
    }
    return false;
}

} // namespace ProbeTraceBridge

bool VulkanBackendAdapter::ensureRayFusionProbeTraceResources(uint32_t capacity) {
    capacity = capacity < 64u ? 64u : capacity;
    if (!m_device || !m_device->isInitialized()) return false;
    if (!m_device->hasHardwareRT() ||
        !m_device->getCapabilities().supportsRayQuery) {
        if (m_rayFusionProbeTrace)
            m_rayFusionProbeTrace->inactiveReason = m_device->hasHardwareRT()
                ? "device reports no ray query support"
                : "device reports no hardware ray tracing";
        return false;
    }
    auto state = m_rayFusionProbeTrace;
    if (!state) {
        state = std::make_shared<RayFusionProbeTraceResources>();
        m_rayFusionProbeTrace = state;
    }
    if (state->ready && state->capacity >= capacity) return true;
    if (state->ready) {
        destroyRayFusionProbeTraceResources();
        state = std::make_shared<RayFusionProbeTraceResources>();
        m_rayFusionProbeTrace = state;
    }

    const auto words = loadProbeTraceSpv(
        m_rayFusionShaderDir + Backend::MaterialTextureBinding::shaderName(
            *m_device, "/rayfusion_probe_trace_beta.spv"));
    if (words.empty()) {
        state->inactiveReason = "rayfusion_probe_trace_beta.spv is missing; rebuild shaders";
        static bool warned = false;
        if (!warned) {
            SCENE_LOG_WARN("[RayFusion] rayfusion_probe_trace_beta.spv is missing; the probe "
                           "field keeps the sky-bake producer until shaders are rebuilt.");
            warned = true;
        }
        return false;
    }

    VkDevice device = m_device->getDevice();
    state->device = m_device.get();
    state->textureArrayLen = Backend::MaterialTextureBinding::pageCount(*m_device);

    // 14 bindings:
    //   0 TLAS, 1 out texels, 2 env radiance, 3 origins, 4 hits, 5 materials,
    //   6 lights, 7 texture pages, 8 counters, 9 terrain layers,
    //   10 live probe field (multi-bounce), 11 live probe grid,
    //   14 texture ref table, 15 spheres.
    VkDescriptorSetLayoutBinding bindings[14]{};
    auto setStorage = [&](uint32_t idx, uint32_t binding) {
        bindings[idx].binding = binding;
        bindings[idx].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[idx].descriptorCount = 1u;
        bindings[idx].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    };
    bindings[0].binding = 0u;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    bindings[0].descriptorCount = 1u;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    setStorage(1u, 1u);
    bindings[2].binding = 2u;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[2].descriptorCount = 1u;
    bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    setStorage(3u, 3u);
    setStorage(4u, 4u);
    setStorage(5u, 5u);
    setStorage(6u, 6u);
    bindings[7] = Backend::MaterialTextureBinding::pagesBinding(
        *m_device, 7u, VK_SHADER_STAGE_COMPUTE_BIT);
    setStorage(8u, 8u);
    setStorage(9u, 9u);
    setStorage(10u, 10u);
    setStorage(11u, 11u);
    bindings[12] = Backend::MaterialTextureBinding::refTableBinding(
        14u, VK_SHADER_STAGE_COMPUTE_BIT);
    setStorage(13u, 15u);

    VkDescriptorSetLayoutCreateInfo dlci{};
    dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dlci.bindingCount = 14u;
    dlci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(device, &dlci, nullptr, &state->layout) != VK_SUCCESS) {
        state->inactiveReason = "descriptor set layout creation failed";
        return false;
    }

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushRange.size = sizeof(ProbeTracePush);
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &state->layout;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pushRange;
    if (vkCreatePipelineLayout(device, &plci, nullptr, &state->pipelineLayout) != VK_SUCCESS) {
        state->inactiveReason = "pipeline layout creation failed";
        destroyRayFusionProbeTraceResources();
        return false;
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = words.size() * sizeof(uint32_t);
    smci.pCode = words.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &smci, nullptr, &module) != VK_SUCCESS) {
        state->inactiveReason = "shader module creation failed";
        destroyRayFusionProbeTraceResources();
        return false;
    }
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.layout = state->pipelineLayout;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = module;
    cpci.stage.pName = "main";
    const VkResult pipelineResult = vkCreateComputePipelines(
        device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &state->pipeline);
    vkDestroyShaderModule(device, module, nullptr);
    if (pipelineResult != VK_SUCCESS) {
        state->inactiveReason = "compute pipeline creation failed (ray query unsupported?)";
        destroyRayFusionProbeTraceResources();
        return false;
    }

    VkDescriptorPoolSize samplerPool =
        Backend::MaterialTextureBinding::pagesPoolSize(*m_device, 1u);
    samplerPool.descriptorCount *= kProbeTraceRing;
    VkDescriptorPoolSize poolSizes[3] = {
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kProbeTraceRing},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 11u * kProbeTraceRing},
        samplerPool
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.poolSizeCount = 3u;
    dpci.pPoolSizes = poolSizes;
    dpci.maxSets = kProbeTraceRing;
    if (vkCreateDescriptorPool(device, &dpci, nullptr, &state->pool) != VK_SUCCESS) {
        state->inactiveReason = "descriptor pool creation failed";
        destroyRayFusionProbeTraceResources();
        return false;
    }

    VkDescriptorSetLayout layouts[kProbeTraceRing];
    for (uint32_t i = 0; i < kProbeTraceRing; ++i) layouts[i] = state->layout;
    VkDescriptorSet sets[kProbeTraceRing]{};
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = state->pool;
    dsai.descriptorSetCount = kProbeTraceRing;
    dsai.pSetLayouts = layouts;
    if (vkAllocateDescriptorSets(device, &dsai, sets) != VK_SUCCESS) {
        state->inactiveReason = "descriptor set allocation failed";
        destroyRayFusionProbeTraceResources();
        return false;
    }

    for (uint32_t i = 0; i < kProbeTraceRing; ++i) {
        auto& slot = state->ring[i];
        slot.set = sets[i];

        VulkanRT::BufferCreateInfo originInfo{};
        originInfo.size = static_cast<uint64_t>(capacity) * 4u * sizeof(float);
        originInfo.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST;
        originInfo.location = VulkanRT::MemoryLocation::CPU_TO_GPU;
        slot.origins = m_device->createBuffer(originInfo);

        VulkanRT::BufferCreateInfo resultInfo{};
        resultInfo.size = static_cast<uint64_t>(capacity) * RayFusion::kProbeTexels *
                          sizeof(RayFusion::ProbeTexel);
        resultInfo.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_SRC;
        resultInfo.location = VulkanRT::MemoryLocation::GPU_TO_CPU;
        slot.results = m_device->createBuffer(resultInfo);

        VulkanRT::BufferCreateInfo counterInfo{};
        counterInfo.size = kCounterBufferBytes;
        counterInfo.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_SRC |
                            VulkanRT::BufferUsage::TRANSFER_DST;
        counterInfo.location = VulkanRT::MemoryLocation::GPU_TO_CPU;
        slot.counters = m_device->createBuffer(counterInfo);

        if (!slot.origins.buffer || !slot.results.buffer || !slot.counters.buffer) {
            state->inactiveReason = "probe trace buffer allocation failed";
            destroyRayFusionProbeTraceResources();
            return false;
        }
    }

    // Optional GPU timestamp query pool for exact async trace_ms measurement.
    VkPhysicalDeviceProperties props{};
    if (m_device->getPhysicalDevice() != VK_NULL_HANDLE) {
        vkGetPhysicalDeviceProperties(m_device->getPhysicalDevice(), &props);
        if (props.limits.timestampComputeAndGraphics && props.limits.timestampPeriod > 0.0f) {
            VkQueryPoolCreateInfo qpci{};
            qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
            qpci.queryCount = kProbeTraceRing * 2u;
            if (vkCreateQueryPool(device, &qpci, nullptr, &state->queryPool) == VK_SUCCESS) {
                state->timestampPeriodMs =
                    static_cast<double>(props.limits.timestampPeriod) * 1e-6;
            }
        }
    }

    state->capacity = capacity;
    state->inactiveReason.clear();
    state->ready = true;
    {
        std::lock_guard<std::mutex> lock(g_probeBridgeMutex);
        g_traceStateByOwner[this] = state;
    }
    return true;
}

bool VulkanBackendAdapter::traceRayFusionProbes(const float* origins, uint32_t probeCount,
                                               std::vector<RayFusion::ProbeTexel>& out) {
    out.clear();
    if (!allowsPresentationRayFusionAS() || !origins || probeCount == 0u) {
        return false;
    }
    // Sized once for the largest catch-up batch: growing later would drain the GPU.
    if (!ensureRayFusionProbeTraceResources(
            (std::max)(probeCount, RayFusion::kCatchUpMaxProbes))) return false;
    auto state = m_rayFusionProbeTrace;
    if (!state || !state->ready) return false;

    RayFusionSceneASStatus sceneStatus{};
    if (!getRayFusionSceneASStatus(sceneStatus) || !sceneStatus.ready) {
        state->inactiveReason = "scene acceleration structure is not ready";
        return false;
    }

    const VkAccelerationStructureKHR tlas = allowsPresentationRayFusionAS()
        ? m_device->getTLASHandle()
        : VK_NULL_HANDLE;
    if (tlas == VK_NULL_HANDLE) {
        state->inactiveReason = "scene acceleration structure is not built yet";
        return false;
    }
    VkImageView envView = VK_NULL_HANDLE;
    VkSampler envSampler = VK_NULL_HANDLE;
    if (!getMaterialPreviewEnvRadiance(envView, envSampler)) {
        state->inactiveReason = "environment radiance map is not generated yet";
        return false;
    }

    bool asyncMode = false;
    std::vector<RayFusion::Ticket> asyncTickets;
    {
        std::lock_guard<std::mutex> lock(g_probeBridgeMutex);
        auto it = g_pendingSubmitByOwner.find(this);
        if (it != g_pendingSubmitByOwner.end() && it->second.active) {
            asyncMode = true;
            asyncTickets = std::move(it->second.tickets);
            it->second.active = false;
        }
    }

    const uint32_t slotIdx = state->ringCursor % kProbeTraceRing;
    auto& slot = state->ring[slotIdx];
    if (slot.pendingSerial != 0u) {
        state->inactiveReason = "probe trace ring slot still in flight";
        return false;
    }
    state->ringCursor = (slotIdx + 1u) % kProbeTraceRing;

    VkDevice device = m_device->getDevice();
    if (!asyncMode) {
        drainInteractiveViewportInFlight();
    }

    VulkanRT::BufferHandle bounceBuffers[4]{};
    if (!rayFusionBounceBuffers(bounceBuffers)) {
        state->inactiveReason = "bounce descriptors are not ready";
        return false;
    }

    VkBuffer liveTexels = VK_NULL_HANDLE;
    VkBuffer liveGridParams = VK_NULL_HANDLE;
    ProbeTraceBridge::getLiveFieldBuffers(this, liveTexels, liveGridParams);

    VkWriteDescriptorSetAccelerationStructureKHR asInfo{};
    asInfo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    asInfo.accelerationStructureCount = 1u;
    asInfo.pAccelerationStructures = &tlas;

    VkDescriptorBufferInfo resultInfo{slot.results.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo originInfo{slot.origins.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorImageInfo imageInfo{envSampler, envView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo counterInfo{slot.counters.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bounceInfo[3]{};
    for (uint32_t i = 0; i < 3u; ++i) {
        bounceInfo[i] = {bounceBuffers[i].buffer, 0, VK_WHOLE_SIZE};
    }

    const VkBuffer terrainBuf =
        (m_device->m_terrainLayerBuffer.buffer && m_device->m_terrainLayerCount > 0u)
            ? m_device->m_terrainLayerBuffer.buffer
            : slot.counters.buffer;
    VkDescriptorBufferInfo terrainInfo{terrainBuf, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo prevFieldInfo{
        liveTexels != VK_NULL_HANDLE ? liveTexels : slot.counters.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo prevGridInfo{
        liveGridParams != VK_NULL_HANDLE ? liveGridParams : slot.counters.buffer, 0, VK_WHOLE_SIZE};

    const VkBuffer sphereBuf = rayFusionSphereSsboBuffer();
    VkDescriptorBufferInfo sphereInfo{
        sphereBuf != VK_NULL_HANDLE ? sphereBuf : slot.counters.buffer,
        0,
        sphereBuf != VK_NULL_HANDLE ? rayFusionSphereSsboSize() : VK_WHOLE_SIZE};

    VkWriteDescriptorSet writes[12]{};
    const uint32_t dstBindings[12] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 8u, 9u, 10u, 11u, 15u};
    for (uint32_t i = 0; i < 12u; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = slot.set;
        writes[i].dstBinding = dstBindings[i];
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    writes[0].pNext = &asInfo;
    writes[1].pBufferInfo = &resultInfo;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[2].pImageInfo = &imageInfo;
    writes[3].pBufferInfo = &originInfo;
    writes[4].pBufferInfo = &bounceInfo[0];
    writes[5].pBufferInfo = &bounceInfo[1];
    writes[6].pBufferInfo = &bounceInfo[2];
    writes[7].pBufferInfo = &counterInfo;
    writes[8].pBufferInfo = &terrainInfo;
    writes[9].pBufferInfo = &prevFieldInfo;
    writes[10].pBufferInfo = &prevGridInfo;
    writes[11].pBufferInfo = &sphereInfo;
    vkUpdateDescriptorSets(device, 12u, writes, 0u, nullptr);

    const uint64_t texGeneration = textureCacheGeneration();
    if (texGeneration != slot.textureGeneration) {
        if (Backend::MaterialTextureBinding::writeAll(*m_device, m_textureStorage,
                                                      slot.set, 7u, 14u)) {
            slot.textureGeneration = texGeneration;
        }
    }

    m_device->uploadBuffer(slot.origins, origins,
                           static_cast<size_t>(probeCount) * 4u * sizeof(float));

    const uint32_t serial = state->nextSerial++;
    if (state->nextSerial == 0u) state->nextSerial = 1u;

    const auto started = std::chrono::steady_clock::now();
    VkCommandBuffer cmd = m_device->beginSingleTimeCommands();
    if (cmd == VK_NULL_HANDLE) {
        state->inactiveReason = "command buffer allocation failed";
        return false;
    }
    VkMemoryBarrier asBarrier{};
    asBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    asBarrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    asBarrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         1, &asBarrier, 0, nullptr, 0, nullptr);

    vkCmdFillBuffer(cmd, slot.counters.buffer, 0, kCounterBufferBytes, 0u);
    VkMemoryBarrier counterBarrier{};
    counterBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    counterBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    counterBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         1, &counterBarrier, 0, nullptr, 0, nullptr);

    if (state->queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, state->queryPool, slotIdx * 2u, 2u);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            state->queryPool, slotIdx * 2u);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, state->pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, state->pipelineLayout,
                            0, 1, &slot.set, 0, nullptr);
    ProbeTracePush push{};
    push.params[0] = static_cast<float>(probeCount);
    push.params[1] = kProbeRayTMin;
    push.params[2] = kProbeRayTMax;
    push.params[3] = static_cast<float>(kProbeTraceRays);
    push.params2[0] = kProbeDistancePower;
    const auto bounce = rayFusionBounceStatus();
    push.params2[1] = bounce.requested && bounce.ready ? 1.0f : 0.0f;
    const uint32_t packedLightsHair =
        (bounce.lights & 0xFFFFu) | ((bounce.hairMaterials & 0xFFFFu) << 16u);
    std::memcpy(&push.params2[2], &packedLightsHair, sizeof(float));
    push.params2[3] = static_cast<float>(state->textureArrayLen);
    vkCmdPushConstants(cmd, state->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(push), &push);
    static_assert(kProbeTraceLocalSize == RayFusion::kProbeTexels,
                  "one lane per texel in the accumulation phase");
    vkCmdDispatch(cmd, probeCount, 1, 1);

    if (state->queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            state->queryPool, slotIdx * 2u + 1u);
    }

    VkMemoryBarrier postCompute{};
    postCompute.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    postCompute.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    postCompute.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &postCompute, 0, nullptr, 0, nullptr);

    vkCmdFillBuffer(cmd, slot.counters.buffer, kCounterStampOffset, sizeof(uint32_t), serial);

    VkMemoryBarrier hostBarrier{};
    hostBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    hostBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hostBarrier, 0, nullptr, 0, nullptr);

    if (asyncMode) {
        if (!m_device->endSingleTimeCommandsAsync(cmd)) {
            state->inactiveReason = "async probe trace submission failed";
            return false;
        }
        slot.pendingSerial = serial;
        slot.probeCount = probeCount;
        slot.discarded = false;
        slot.tickets = std::move(asyncTickets);
        state->inactiveReason.clear();
        return true;
    }

    m_device->endSingleTimeCommands(cmd);

    out.resize(static_cast<size_t>(probeCount) * RayFusion::kProbeTexels);
    m_device->downloadBuffer(slot.results, out.data(),
                             out.size() * sizeof(RayFusion::ProbeTexel));
    m_device->downloadBuffer(slot.counters, &state->lastCounters,
                             sizeof(RayFusion::BounceCounters));
    state->lastTraceMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    ++state->dispatches;
    state->probesTraced += probeCount;
    state->inactiveReason.clear();
    return true;
}

bool VulkanBackendAdapter::getRayFusionProbeTraceStatus(bool& supported, double& lastMs,
                                                        uint64_t& dispatches,
                                                        uint64_t& probesTraced,
                                                        std::string& reason) const {
    const auto state = m_rayFusionProbeTrace;
    supported = false;
    lastMs = 0.0;
    dispatches = 0;
    probesTraced = 0;
    reason.clear();
    if (!state) {
        reason = "probe tracing has never been requested on this backend";
        return false;
    }
    supported = state->ready;
    lastMs = state->lastTraceMs;
    dispatches = state->dispatches;
    probesTraced = state->probesTraced;
    reason = state->inactiveReason;
    return true;
}

RayFusion::BounceCounters VulkanBackendAdapter::rayFusionBounceCounters() const {
    const auto state = m_rayFusionProbeTrace;
    return state ? state->lastCounters : RayFusion::BounceCounters{};
}

void VulkanBackendAdapter::destroyRayFusionProbeTraceResources() {
    {
        std::lock_guard<std::mutex> lock(g_probeBridgeMutex);
        g_traceStateByOwner.erase(this);
        g_pendingSubmitByOwner.erase(this);
    }
    if (!m_rayFusionProbeTrace) return;
    if (!m_device || !m_device->isInitialized()) {
        m_rayFusionProbeTrace.reset();
        return;
    }
    drainInteractiveViewportInFlight();
    auto& state = *m_rayFusionProbeTrace;
    VkDevice device = m_device->getDevice();
    for (auto& slot : state.ring) {
        if (slot.origins.buffer) m_device->destroyBuffer(slot.origins);
        if (slot.results.buffer) m_device->destroyBuffer(slot.results);
        if (slot.counters.buffer) m_device->destroyBuffer(slot.counters);
        slot.pendingSerial = 0u;
        slot.tickets.clear();
    }
    if (state.queryPool) vkDestroyQueryPool(device, state.queryPool, nullptr);
    if (state.pipeline) vkDestroyPipeline(device, state.pipeline, nullptr);
    if (state.pipelineLayout) vkDestroyPipelineLayout(device, state.pipelineLayout, nullptr);
    if (state.pool) vkDestroyDescriptorPool(device, state.pool, nullptr);
    if (state.layout) vkDestroyDescriptorSetLayout(device, state.layout, nullptr);
    m_rayFusionProbeTrace.reset();
}

} // namespace Backend
