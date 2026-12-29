#include "Backend/VulkanRestirGi.h"
#include "Backend/VulkanBackend.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <mutex>
#include <vector>

namespace VulkanRT {
namespace {

// Mirrors Codex R1 §2 ABI exactly (32 bytes).
struct RestirPush {
    uint32_t width;
    uint32_t height;
    uint32_t frame;
    uint32_t historyValid;
    uint32_t temporalMMax;
    uint32_t spatialSamples;
    uint32_t visibilityRay;
    uint32_t pad;
};
static_assert(sizeof(RestirPush) == 32, "restir_gi push constant ABI");

// Descriptor bindings for restir_gi_temporal.comp and restir_gi_spatial.comp (R1 §2):
// 0 = Reservoir A SSBO (candidate -> temporal in-place)
// 1 = Reservoir B SSBO (history -> spatial result)
// 2 = color storage image
// 3 = albedo storage image
// 4 = normal storage image
// 5 = position rgba32f storage image
// 6 = motion rgba16f storage image
// 7 = TLAS (VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR)
// 8 = stats SSBO: 4 uint (candidates, temporalAccepted, spatialAccepted, discarded)
constexpr uint32_t kBindings = 9u;
constexpr uint32_t kSlots = 2u;
constexpr uint32_t kQueries = 3u; // 0: start, 1: after temporal, 2: after spatial
constexpr uint32_t kStatsWords = 4u;

std::mutex g_activeMutex;
VulkanRestirGi* g_activeRestirGi = nullptr;
VulkanDevice* g_activeDevice = nullptr;

void computeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &b, 0, nullptr, 0, nullptr);
}

std::vector<uint32_t> loadSpirv(const char* name) {
    for (const char* dir : {"shaders/", "source/shaders/", "../shaders/"}) {
        std::ifstream f(std::string(dir) + name, std::ios::binary | std::ios::ate);
        if (!f) {
            continue;
        }
        const auto bytes = f.tellg();
        if (bytes <= 0 || static_cast<size_t>(bytes) % 4 != 0) {
            continue;
        }
        std::vector<uint32_t> code(static_cast<size_t>(bytes) / 4);
        f.seekg(0);
        if (f.read(reinterpret_cast<char*>(code.data()), bytes)) {
            return code;
        }
    }
    return {};
}

VkPipeline createComputePipeline(VkDevice vk,
                                 VkPipelineLayout layout,
                                 const std::vector<uint32_t>& code) {
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = code.size() * sizeof(uint32_t);
    mi.pCode = code.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(vk, &mi, nullptr, &module) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.layout = layout;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    VkPipeline pipeline = VK_NULL_HANDLE;
    const auto res = vkCreateComputePipelines(vk, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline);
    vkDestroyShaderModule(vk, module, nullptr);
    return res == VK_SUCCESS ? pipeline : VK_NULL_HANDLE;
}

} // namespace

struct VulkanRestirGi::Impl {
    uint32_t activeWidth = 0;
    uint32_t activeHeight = 0;
    uint32_t allocWidth = 0;
    uint32_t allocHeight = 0;
    RestirGiSettings settings;
    RestirGiStats status;

    ImageHandle raw;
    ImageHandle albedo;
    ImageHandle normal;
    ImageHandle position;
    ImageHandle motion;
    ImageHandle records[2];

    BufferHandle reservoirs[2];
    BufferHandle statsBuffers[2];

    VkDescriptorSetLayout descriptors = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet sets[2]{};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline temporalPipeline = VK_NULL_HANDLE;
    VkPipeline spatialPipeline = VK_NULL_HANDLE;
    VkQueryPool queries = VK_NULL_HANDLE;

    float timestampPeriod = 0.0f;
    uint32_t timestampBits = 0;
    bool queried[kSlots]{};

    uint64_t lastRtDispatch = 0;
    bool historyValid = false;
    bool failed = false;
    uint32_t parity = 0;

    void collectTiming(VulkanDevice& device, uint32_t slot) {
        if (!queried[slot] || !queries) {
            return;
        }
        uint64_t values[kQueries]{};
        const auto res = vkGetQueryPoolResults(device.getDevice(),
                                               queries,
                                               slot * kQueries,
                                               kQueries,
                                               sizeof(values),
                                               values,
                                               sizeof(uint64_t),
                                               VK_QUERY_RESULT_64_BIT);
        if (res != VK_SUCCESS) {
            return;
        }
        const uint64_t mask = timestampBits == 64
            ? ~uint64_t(0)
            : ((uint64_t(1) << timestampBits) - 1);
        auto toMs = [&](uint32_t a, uint32_t b) {
            return static_cast<double>((values[b] - values[a]) & mask) * timestampPeriod * 1e-6;
        };
        status.temporal_ms = toMs(0, 1);
        status.spatial_ms = toMs(1, 2);
        status.total_ms = toMs(0, 2);
        status.gpu_timing_available = true;
        queried[slot] = false;
    }

    void collectCounters(VulkanDevice& device, uint32_t bufferIndex) {
        if (!statsBuffers[bufferIndex].buffer || status.dispatches == 0) {
            return;
        }
        uint32_t words[kStatsWords]{};
        device.downloadBuffer(statsBuffers[bufferIndex], words, sizeof(words));
        // R1 §2 stats layout: 0=candidates, 1=temporalAccepted, 2=spatialAccepted, 3=discarded
        const uint64_t candidates = words[0];
        const uint64_t accepted = static_cast<uint64_t>(words[1]) + static_cast<uint64_t>(words[2]);
        const uint64_t discarded = words[3];
        status.rejected_samples = discarded;
        status.accept_rate = candidates > 0
            ? static_cast<double>(accepted) / static_cast<double>(candidates * 2u)
            : 0.0;
    }
};

VulkanRestirGi::VulkanRestirGi() : m_impl(std::make_unique<Impl>()) {}

VulkanRestirGi::~VulkanRestirGi() = default;

void VulkanRestirGi::configure(const RestirGiSettings& settings) {
    auto& s = *m_impl;
    const bool changed = s.settings.enabled != settings.enabled ||
                         s.settings.temporal_m_max != settings.temporal_m_max ||
                         s.settings.spatial_samples != settings.spatial_samples ||
                         s.settings.visibility_ray != settings.visibility_ray;
    if (changed) {
        invalidate();
        s.failed = false;
    }
    s.settings = settings;
    if (!settings.enabled) {
        s.status.active = false;
        s.status.reason = "disabled";
    }
}

void VulkanRestirGi::invalidate() {
    auto& s = *m_impl;
    s.historyValid = false;
    ++s.status.resets;
}

void VulkanRestirGi::hold(uint64_t rtDispatch) {
    auto& s = *m_impl;
    if (s.historyValid && s.lastRtDispatch + 1u == rtDispatch) {
        s.lastRtDispatch = rtDispatch;
    } else if (s.historyValid) {
        invalidate();
    }
}

void VulkanRestirGi::setActiveExtent(uint32_t width, uint32_t height) {
    m_impl->activeWidth = width;
    m_impl->activeHeight = height;
}

bool VulkanRestirGi::wantsFrame(bool moving,
                                bool denoiserActive,
                                bool finalRender,
                                bool debug) const {
    const auto& s = *m_impl;
    return s.settings.enabled && moving && denoiserActive && !finalRender && !debug;
}

bool VulkanRestirGi::ensure(VulkanDevice& device,
                            const ImageHandle& raw,
                            const ImageHandle& albedo,
                            const ImageHandle& normal,
                            const ImageHandle& position,
                            const ImageHandle& motion,
                            const ImageHandle& record0,
                            const ImageHandle& record1) {
    auto& s = *m_impl;
    if (!s.settings.enabled) {
        s.status.available = false;
        s.status.active = false;
        s.status.reason = "disabled";
        return false;
    }
    if (!raw.image || !albedo.image || !normal.image || !position.image ||
        !motion.image || !record0.image || !record1.image) {
        s.status.available = false;
        s.status.reason = "motion or first-hit AOVs unavailable";
        return false;
    }
    if (s.failed && s.raw.view == raw.view && s.motion.view == motion.view) {
        return false;
    }
    const uint32_t targetWidth = s.activeWidth ? s.activeWidth : raw.width;
    const uint32_t targetHeight = s.activeHeight ? s.activeHeight : raw.height;
    if (s.temporalPipeline && s.spatialPipeline &&
        s.raw.view == raw.view && s.albedo.view == albedo.view &&
        s.normal.view == normal.view && s.position.view == position.view &&
        s.motion.view == motion.view && s.records[0].view == record0.view &&
        s.records[1].view == record1.view &&
        s.allocWidth == targetWidth && s.allocHeight == targetHeight) {
        return true;
    }

    device.waitIdle();
    destroy(device);

    s.raw = raw;
    s.albedo = albedo;
    s.normal = normal;
    s.position = position;
    s.motion = motion;
    s.records[0] = record0;
    s.records[1] = record1;
    s.allocWidth = targetWidth;
    s.allocHeight = targetHeight;

    auto fail = [&](const char* reason) {
        destroy(device);
        s.status.reason = reason;
        s.failed = true;
        return false;
    };

    const auto temporalCode = loadSpirv("restir_gi_temporal.spv");
    const auto spatialCode = loadSpirv("restir_gi_spatial.spv");
    if (temporalCode.empty() || spatialCode.empty()) {
        return fail("restir_gi_temporal.spv / restir_gi_spatial.spv missing (R1 pending)");
    }

    const uint64_t pixelCount = static_cast<uint64_t>(targetWidth) * static_cast<uint64_t>(targetHeight);
    const uint64_t reservoirBytes = pixelCount * kReservoirStrideBytes;
    uint64_t vramBytes = 0;

    for (auto& buf : s.reservoirs) {
        BufferCreateInfo ci;
        ci.size = reservoirBytes;
        ci.usage = BufferUsage::STORAGE | BufferUsage::TRANSFER_DST;
        ci.location = MemoryLocation::GPU_ONLY;
        buf = device.createBuffer(ci);
        if (!buf.buffer) {
            return fail("ReSTIR GI reservoir buffer allocation failed");
        }
        vramBytes += reservoirBytes;
    }

    // Zero-fill both reservoir buffers on allocation so frame 0 never reads garbage.
    if (VkCommandBuffer clearCmd = device.beginSingleTimeCommands()) {
        vkCmdFillBuffer(clearCmd, s.reservoirs[0].buffer, 0, VK_WHOLE_SIZE, 0u);
        vkCmdFillBuffer(clearCmd, s.reservoirs[1].buffer, 0, VK_WHOLE_SIZE, 0u);
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(clearCmd,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                             0, 1, &b, 0, nullptr, 0, nullptr);
        device.endSingleTimeCommands(clearCmd);
    }

    for (auto& buf : s.statsBuffers) {
        BufferCreateInfo ci;
        ci.size = kStatsWords * sizeof(uint32_t);
        ci.usage = BufferUsage::STORAGE | BufferUsage::TRANSFER_DST;
        ci.location = MemoryLocation::CPU_TO_GPU;
        buf = device.createBuffer(ci);
        if (!buf.buffer) {
            return fail("ReSTIR GI stats buffer allocation failed");
        }
        vramBytes += ci.size;
    }

    const VkAccelerationStructureKHR tlas = device.getTLASHandle();
    if (tlas == VK_NULL_HANDLE) {
        return fail("TLAS unavailable for ReSTIR GI visibility ray");
    }

    const auto vk = device.getDevice();
    VkDescriptorSetLayoutBinding bindings[kBindings]{};
    const VkDescriptorType types[kBindings] = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             // 0: reservoir A
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             // 1: reservoir B
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,              // 2: color
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,              // 3: albedo
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,              // 4: normal
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,              // 5: position
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,              // 6: motion
        VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, // 7: TLAS
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,             // 8: stats
    };
    for (uint32_t i = 0; i < kBindings; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = types[i];
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    di.bindingCount = kBindings;
    di.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(vk, &di, nullptr, &s.descriptors) != VK_SUCCESS) {
        return fail("ReSTIR GI descriptor layout failed");
    }

    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2u * 3u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2u * 5u},
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2u},
    };
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = 2u;
    pi.poolSizeCount = 3u;
    pi.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(vk, &pi, nullptr, &s.pool) != VK_SUCCESS) {
        return fail("ReSTIR GI descriptor pool failed");
    }

    for (uint32_t p = 0; p < 2u; ++p) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = s.pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &s.descriptors;
        if (vkAllocateDescriptorSets(vk, &ai, &s.sets[p]) != VK_SUCCESS) {
            return fail("ReSTIR GI descriptor set allocation failed");
        }

        // Fixed mapping per R1 §2: binding 0 = A (reservoirs[0], RT candidate write
        // -> temporal in-place), binding 1 = B (reservoirs[1], history -> spatial result).
        // Only statsBuffers[p] ping-pongs so RT never overwrites history B.
        VkDescriptorBufferInfo bufA{s.reservoirs[0].buffer, 0, reservoirBytes};
        VkDescriptorBufferInfo bufB{s.reservoirs[1].buffer, 0, reservoirBytes};
        VkDescriptorBufferInfo statsBuf{s.statsBuffers[p].buffer, 0, kStatsWords * sizeof(uint32_t)};
        const ImageHandle* images[5] = {&s.raw, &s.albedo, &s.normal, &s.position, &s.motion};
        VkDescriptorImageInfo imageInfos[5]{};
        VkWriteDescriptorSetAccelerationStructureKHR asInfo{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        asInfo.accelerationStructureCount = 1;
        asInfo.pAccelerationStructures = &tlas;

        VkWriteDescriptorSet writes[kBindings]{};
        for (uint32_t i = 0; i < kBindings; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = s.sets[p];
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = types[i];
        }
        writes[0].pBufferInfo = &bufA;
        writes[1].pBufferInfo = &bufB;
        for (uint32_t j = 0; j < 5u; ++j) {
            imageInfos[j].imageView = images[j]->view;
            imageInfos[j].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            writes[2u + j].pImageInfo = &imageInfos[j];
        }
        writes[7].pNext = &asInfo;
        writes[8].pBufferInfo = &statsBuf;
        vkUpdateDescriptorSets(vk, kBindings, writes, 0, nullptr);
    }

    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RestirPush)};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1;
    li.pSetLayouts = &s.descriptors;
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(vk, &li, nullptr, &s.layout) != VK_SUCCESS) {
        return fail("ReSTIR GI pipeline layout failed");
    }

    s.temporalPipeline = createComputePipeline(vk, s.layout, temporalCode);
    s.spatialPipeline = createComputePipeline(vk, s.layout, spatialCode);
    if (!s.temporalPipeline || !s.spatialPipeline) {
        return fail("ReSTIR GI compute pipeline creation failed");
    }

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(device.getPhysicalDevice(), &properties);
    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device.getPhysicalDevice(), &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(device.getPhysicalDevice(), &familyCount, families.data());
    s.timestampBits = families[device.getComputeQueueFamily()].timestampValidBits;
    s.timestampPeriod = properties.limits.timestampPeriod;
    if (s.timestampBits > 0) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = kSlots * kQueries;
        vkCreateQueryPool(vk, &qi, nullptr, &s.queries);
    }

    s.status.vram_bytes = vramBytes;
    s.status.available = true;
    s.status.reason.clear();
    return true;
}

void VulkanRestirGi::dispatch(VulkanDevice& device,
                              VkCommandBuffer cmd,
                              uint32_t slot,
                              uint64_t epoch,
                              int sample,
                              uint64_t rtDispatch,
                              bool rtHistory,
                              uint32_t rtWriteSlot,
                              const float camera[4]) {
    auto& s = *m_impl;
    if (!s.settings.enabled || !s.status.available || slot >= kSlots) {
        return;
    }

    s.collectTiming(device, slot);
    s.status.epoch = epoch;
    s.status.sample = sample;

    auto stamp = [&](uint32_t q) {
        if (s.queries) {
            vkCmdWriteTimestamp(cmd,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                s.queries,
                                slot * kQueries + q);
        }
    };

    if (s.queries) {
        vkCmdResetQueryPool(cmd, s.queries, slot * kQueries, kQueries);
    }

    VkMemoryBarrier preBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    preBarrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
    preBarrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &preBarrier, 0, nullptr, 0, nullptr);
    vkCmdFillBuffer(cmd, s.statsBuffers[s.parity].buffer, 0, kStatsWords * sizeof(uint32_t), 0);

    VkMemoryBarrier postClear{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    postClear.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    postClear.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &postClear, 0, nullptr, 0, nullptr);

    const uint32_t width = s.activeWidth ? s.activeWidth : s.raw.width;
    const uint32_t height = s.activeHeight ? s.activeHeight : s.raw.height;
    const bool consecutive = s.historyValid && rtHistory && (s.lastRtDispatch + 1u == rtDispatch);
    (void)rtWriteSlot;
    (void)camera;

    RestirPush push{};
    push.width = width;
    push.height = height;
    push.frame = static_cast<uint32_t>(rtDispatch & 0xFFFFFFFFu);
    push.historyValid = consecutive ? 1u : 0u;
    push.temporalMMax = static_cast<uint32_t>(std::clamp(s.settings.temporal_m_max, 1, 20));
    push.spatialSamples = static_cast<uint32_t>(std::clamp(s.settings.spatial_samples, 0, 3));
    push.visibilityRay = s.settings.visibility_ray ? 1u : 0u;
    push.pad = 0u;

    const uint32_t groupsX = (width + 7u) / 8u;
    const uint32_t groupsY = (height + 7u) / 8u;

    stamp(0);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.temporalPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 0, 1, &s.sets[s.parity], 0, nullptr);
    vkCmdPushConstants(cmd, s.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, groupsX, groupsY, 1);
    computeBarrier(cmd);
    stamp(1);

    // Always dispatch spatial even when spatialSamples == 0: it resolves and writes B.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.spatialPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 0, 1, &s.sets[s.parity], 0, nullptr);
    vkCmdPushConstants(cmd, s.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, groupsX, groupsY, 1);
    // Barrier for both SVGF (compute) and next-frame RT raygen (binding 45/46).
    VkMemoryBarrier postBarrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    postBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
    postBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                             VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                         0, 1, &postBarrier, 0, nullptr, 0, nullptr);
    stamp(2);

    s.queried[slot] = (s.queries != VK_NULL_HANDLE);
    s.historyValid = true;
    s.lastRtDispatch = rtDispatch;
    s.status.active = true;
    ++s.status.dispatches;
    s.parity = 1u - s.parity;
}

RestirGiStats VulkanRestirGi::stats(VulkanDevice& device, bool synchronize) {
    auto& s = *m_impl;
    if (synchronize && s.status.available) {
        device.waitIdle();
        for (uint32_t i = 0; i < kSlots; ++i) {
            s.collectTiming(device, i);
        }
        s.collectCounters(device, 1u - s.parity);
    }
    return s.status;
}

const BufferHandle* VulkanRestirGi::reservoirBuffer(uint32_t index) const {
    if (index >= 2u) {
        return nullptr;
    }
    return &m_impl->reservoirs[index];
}

bool VulkanRestirGi::isAvailable() const {
    return m_impl->status.available;
}

bool VulkanRestirGi::hasValidHistory() const {
    return m_impl->historyValid && m_impl->status.available;
}

void VulkanRestirGi::setActiveInstance(VulkanRestirGi* instance, VulkanDevice* device) {
    std::lock_guard<std::mutex> lock(g_activeMutex);
    g_activeRestirGi = instance;
    g_activeDevice = device;
}

RestirGiStats VulkanRestirGi::queryActiveStats(bool synchronize) {
    std::lock_guard<std::mutex> lock(g_activeMutex);
    if (g_activeRestirGi && g_activeDevice) {
        return g_activeRestirGi->stats(*g_activeDevice, synchronize);
    }
    RestirGiStats result;
    result.reason = "disabled";
    return result;
}

bool VulkanRestirGi::queryActiveBuffers(VkBuffer& outA,
                                        VkBuffer& outB,
                                        bool& outActive,
                                        bool& outHistoryValid) {
    std::lock_guard<std::mutex> lock(g_activeMutex);
    outA = VK_NULL_HANDLE;
    outB = VK_NULL_HANDLE;
    outActive = false;
    outHistoryValid = false;
    if (!g_activeRestirGi || !g_activeRestirGi->m_impl->status.available) {
        return false;
    }
    const auto& s = *g_activeRestirGi->m_impl;
    if (!s.settings.enabled || !s.reservoirs[0].buffer || !s.reservoirs[1].buffer) {
        return false;
    }
    outA = s.reservoirs[0].buffer;
    outB = s.reservoirs[1].buffer;
    outActive = true;
    outHistoryValid = s.historyValid;
    return true;
}

void VulkanRestirGi::destroy(VulkanDevice& device) {
    auto& s = *m_impl;
    const auto vk = device.getDevice();
    if (s.temporalPipeline) {
        vkDestroyPipeline(vk, s.temporalPipeline, nullptr);
    }
    if (s.spatialPipeline) {
        vkDestroyPipeline(vk, s.spatialPipeline, nullptr);
    }
    if (s.layout) {
        vkDestroyPipelineLayout(vk, s.layout, nullptr);
    }
    if (s.pool) {
        vkDestroyDescriptorPool(vk, s.pool, nullptr);
    }
    if (s.descriptors) {
        vkDestroyDescriptorSetLayout(vk, s.descriptors, nullptr);
    }
    if (s.queries) {
        vkDestroyQueryPool(vk, s.queries, nullptr);
    }
    s.temporalPipeline = VK_NULL_HANDLE;
    s.spatialPipeline = VK_NULL_HANDLE;
    s.layout = VK_NULL_HANDLE;
    s.pool = VK_NULL_HANDLE;
    s.descriptors = VK_NULL_HANDLE;
    s.queries = VK_NULL_HANDLE;
    s.queried[0] = s.queried[1] = false;

    for (auto& buf : s.reservoirs) {
        if (buf.buffer) {
            device.destroyBuffer(buf);
        }
        buf = {};
    }
    for (auto& buf : s.statsBuffers) {
        if (buf.buffer) {
            device.destroyBuffer(buf);
        }
        buf = {};
    }
    s.allocWidth = 0;
    s.allocHeight = 0;
    s.status.vram_bytes = 0;
    s.status.available = false;
    s.status.active = false;
    s.failed = false;
    invalidate();
}

} // namespace VulkanRT
