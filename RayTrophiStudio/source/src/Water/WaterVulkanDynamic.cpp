// Water V4 W4b: GPU side of the dynamic waves (WaterDynamicWaves.h).
// Owns the toroidal RGBA16F state pair, the per-slot wake-source buffer, the
// water_dynamic_step.comp pipeline and the readback for water.dynamic_status.

#include "Water/WaterDynamicWaves.h"

#include "Water/WaterGpuResources.h"
#include "Water/WaterRiverFlow.h"
#include "Water/WaterWorld.h"
#include "WaterVulkanInternal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace Water {
namespace vkd {

namespace {

constexpr VkPipelineStageFlags kDynReaderStages =
    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

VkDeviceSize sourceBytes() {
    return static_cast<VkDeviceSize>(kWaterFrameSlots) * kWaterDynamicMaxSources *
           sizeof(GpuWaterWakeSource);
}

constexpr size_t kCurrentFloats = static_cast<size_t>(kWaterCurrentRes) * kWaterCurrentRes * 4u;

VkDeviceSize currentBytes() {
    return static_cast<VkDeviceSize>(kWaterFrameSlots) * kCurrentFloats * sizeof(float);
}

// River currents around the camera into this frame slot's part of the buffer.
// The rivers are projected again only when the snapped window, a river or its
// flow moved; the slot is written only when it holds an older copy.
void updateCurrents(State& s, float cameraX, float cameraZ) {
    const WaterWorld& world = WaterWorld::global();
    const float half = 0.5f * static_cast<float>(kWaterCurrentRes) * kWaterCurrentCellMeters;
    const float ox = std::floor(cameraX / kWaterCurrentSnapMeters) * kWaterCurrentSnapMeters +
                     0.5f * kWaterCurrentSnapMeters - half;
    const float oz = std::floor(cameraZ / kWaterCurrentSnapMeters) * kWaterCurrentSnapMeters +
                     0.5f * kWaterCurrentSnapMeters - half;
    const uint64_t flow = RiverFlowRegistry::global().version();
    if (s.dynCurrentStamp == 0u || ox != s.dynCurrentOrigin[0] || oz != s.dynCurrentOrigin[1] ||
        flow != s.dynCurrentFlow || world.layoutVersion() != s.dynCurrentLayout) {
        s.dynCurrentOrigin[0] = ox;
        s.dynCurrentOrigin[1] = oz;
        s.dynCurrentFlow = flow;
        s.dynCurrentLayout = world.layoutVersion();
        s.dynCurrentData.resize(kCurrentFloats);
        s.dynCurrentNodes = fillRiverCurrents(world, ox, oz, s.dynCurrentData.data());
        ++s.dynCurrentStamp;
    }
    const uint32_t slot = s.frameSlot % kWaterFrameSlots;
    if (s.dynCurrentNodes > 0u && s.dynCurrentSlotStamp[slot] != s.dynCurrentStamp) {
        std::memcpy(static_cast<float*>(s.dynCurrentMapped) + slot * kCurrentFloats,
                    s.dynCurrentData.data(), kCurrentFloats * sizeof(float));
        s.dynCurrentSlotStamp[slot] = s.dynCurrentStamp;
    }
}

VkDeviceSize probeBytes() {
    return static_cast<VkDeviceSize>(kWaterDynamicRes) * kWaterDynamicRes * 4u * sizeof(uint16_t);
}

float halfBitsToFloat(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Both images to zero (reset, or going idle) and back to GENERAL for every reader.
void clearDynamicImages(State& s, VkCommandBuffer cmd) {
    VkMemoryBarrier before{};
    before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    before.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, kDynReaderStages | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &before, 0, nullptr, 0, nullptr);
    VkClearColorValue zero{};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    for (OwnedImage& img : s.dynState) {
        vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    }
    VkMemoryBarrier after{};
    after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, kDynReaderStages | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &after, 0, nullptr, 0, nullptr);
    s.dynCleared = true;
    s.dynOriginValid = false;
}

void recordDynamicProbe(State& s, VkCommandBuffer cmd, double now, const int32_t origin[2]) {
    uint64_t request = 0;
    if (s.dynProbeInFlight || !WaterDynamicProbeMailbox::global().takeRequest(request)) {
        return;
    }
    if (s.dynProbeBuf == VK_NULL_HANDLE &&
        !createHostBuffer(s.device, s.physicalDevice, probeBytes(), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          nullptr, s.dynProbeBuf, s.dynProbeMem, &s.dynProbeMapped)) {
        WaterDynamicProbeResult failed;
        failed.request = request;
        WaterDynamicProbeMailbox::global().publish(failed);
        return;
    }
    VkMemoryBarrier toCopy{};
    toCopy.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    toCopy.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    toCopy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &toCopy, 0, nullptr, 0, nullptr);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kWaterDynamicRes, kWaterDynamicRes, 1};
    vkCmdCopyImageToBuffer(cmd, s.dynState[s.dynCurrent].image, VK_IMAGE_LAYOUT_GENERAL,
                           s.dynProbeBuf, 1, &region);
    VkMemoryBarrier toHost{};
    toHost.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    toHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &toHost, 0, nullptr, 0, nullptr);
    s.dynProbeInFlight = true;
    s.dynProbeFrame = s.frameCounter;
    s.dynProbeRequest = request;
    s.dynProbeOrigin[0] = origin[0];
    s.dynProbeOrigin[1] = origin[1];
    s.dynProbeTime = now;
    s.dynProbeActive = s.dynActive;
}

} // namespace

bool createDynamicWaves(State& s, const std::string& shaderDir) {
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    for (OwnedImage& img : s.dynState) {
        if (!createImage(s.device, s.physicalDevice, kWaterDynamicRes, kWaterDynamicRes,
                         VK_FORMAT_R16G16B16A16_SFLOAT, usage, img, 1u)) {
            return false;
        }
    }
    s.dynCurrent = 0;
    s.dynCleared = true; // cleared by ensureDynamicReadable before the first read
    s.dynReady = false;

    auto binding = [](uint32_t b, VkDescriptorType type) {
        VkDescriptorSetLayoutBinding out{};
        out.binding = b;
        out.descriptorType = type;
        out.descriptorCount = 1;
        out.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        return out;
    };
    if (!createHostBuffer(s.device, s.physicalDevice, sourceBytes(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          nullptr, s.dynSourceBuf, s.dynSourceMem, &s.dynSourceMapped) ||
        s.dynSourceMapped == nullptr ||
        !createHostBuffer(s.device, s.physicalDevice, currentBytes(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          nullptr, s.dynCurrentBuf, s.dynCurrentMem, &s.dynCurrentMapped) ||
        s.dynCurrentMapped == nullptr) {
        return true; // the surface still binds the (flat) images
    }
    if (!createComputePipeline(s.device, shaderDir + "/water_dynamic_step.spv",
                               {binding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
                                binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
                                binding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                                binding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                                binding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)},
                               sizeof(GpuWaterDynamicPush),
                               s.dynLayout, s.dynPipeLayout, s.dynPipeline)) {
        return true;
    }
    for (uint32_t p = 0; p < 2; ++p) {
        s.dynDescSets[p] = allocSet(s.device, s.descPool, s.dynLayout);
        if (s.dynDescSets[p] == VK_NULL_HANDLE) {
            return true;
        }
        writeStorageImage(s.device, s.dynDescSets[p], 0, s.dynState[p].view);
        writeStorageImage(s.device, s.dynDescSets[p], 1, s.dynState[p ^ 1u].view);
        // The shore texture is fixed per device (created once at init).
        writeCombinedSampler(s.device, s.dynDescSets[p], 2, s.shoreTex.view, s.linearSampler,
                             VK_IMAGE_LAYOUT_GENERAL);
        writeStorageBuffer(s.device, s.dynDescSets[p], 3, s.dynSourceBuf, sourceBytes());
        writeStorageBuffer(s.device, s.dynDescSets[p], 4, s.dynCurrentBuf, currentBytes());
    }
    s.dynReady = true;
    return true;
}

void destroyDynamicWaves(State& s) {
    const VkDevice dev = s.device;
    if (dev == VK_NULL_HANDLE) {
        return;
    }
    if (s.dynPipeline != VK_NULL_HANDLE) { vkDestroyPipeline(dev, s.dynPipeline, nullptr); s.dynPipeline = VK_NULL_HANDLE; }
    if (s.dynPipeLayout != VK_NULL_HANDLE) { vkDestroyPipelineLayout(dev, s.dynPipeLayout, nullptr); s.dynPipeLayout = VK_NULL_HANDLE; }
    if (s.dynLayout != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(dev, s.dynLayout, nullptr); s.dynLayout = VK_NULL_HANDLE; }
    s.dynDescSets[0] = s.dynDescSets[1] = VK_NULL_HANDLE; // freed with the pool
    if (s.dynSourceMapped != nullptr && s.dynSourceMem != VK_NULL_HANDLE) {
        vkUnmapMemory(dev, s.dynSourceMem);
        s.dynSourceMapped = nullptr;
    }
    destroyBuffer(dev, s.dynSourceBuf, s.dynSourceMem);
    if (s.dynCurrentMapped != nullptr && s.dynCurrentMem != VK_NULL_HANDLE) {
        vkUnmapMemory(dev, s.dynCurrentMem);
        s.dynCurrentMapped = nullptr;
    }
    destroyBuffer(dev, s.dynCurrentBuf, s.dynCurrentMem);
    s.dynCurrentStamp = 0;
    s.dynCurrentNodes = 0;
    for (uint64_t& stamp : s.dynCurrentSlotStamp) stamp = 0;
    if (s.dynProbeMapped != nullptr && s.dynProbeMem != VK_NULL_HANDLE) {
        vkUnmapMemory(dev, s.dynProbeMem);
        s.dynProbeMapped = nullptr;
    }
    destroyBuffer(dev, s.dynProbeBuf, s.dynProbeMem);
    destroyImage(dev, s.dynState[0]);
    destroyImage(dev, s.dynState[1]);
    for (uint32_t slot = 0; slot < kWaterFrameSlots; ++slot) {
        s.cachedSlwSetDynView[slot] = VK_NULL_HANDLE;
    }
    s.dynReady = false;
    s.dynActive = false;
    s.dynCleared = true;
    s.dynOriginValid = false;
    s.dynCurrent = 0;
    s.dynLastTime = std::numeric_limits<double>::quiet_NaN();
    s.dynAccum = 0.0;
    s.dynQuietUntil = -1.0;
    s.dynProbeInFlight = false;
}

void ensureDynamicReadable(State& s, VkCommandBuffer cmd) {
    for (OwnedImage& img : s.dynState) {
        if (img.image == VK_NULL_HANDLE || img.layout == VK_IMAGE_LAYOUT_GENERAL) {
            continue;
        }
        barrierImage(cmd, img.image, img.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     0, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearColorValue zero{};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
        barrierImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, kDynReaderStages | VK_PIPELINE_STAGE_TRANSFER_BIT);
        img.layout = VK_IMAGE_LAYOUT_GENERAL;
    }
}

void recordDynamicWaves(State& s, VkCommandBuffer cmd, float cameraX, float cameraZ,
                        float defaultDepth, float foamDecay) {
    if (s.dynState[0].image == VK_NULL_HANDLE) {
        return;
    }
    ensureDynamicReadable(s, cmd);
    ensureShoreTexReadable(s, cmd);

    const double now = WaterWorld::global().timeSeconds();
    const int32_t half = static_cast<int32_t>(kWaterDynamicRes / 2u);
    const int32_t origin[2] = {
        static_cast<int32_t>(std::floor(cameraX / kWaterDynamicCellMeters)) - half,
        static_cast<int32_t>(std::floor(cameraZ / kWaterDynamicCellMeters)) - half};

    WaterDynamicStats st = waterDynamicStats();
    st.ready = s.dynReady;
    st.lastFrameSteps = 0;
    st.lastFrameSources = 0;
    st.lastIssue.clear();
    if (!s.dynReady) {
        st.lastIssue = "water_dynamic_step.spv pipeline unavailable";
    }

    // Fixed steps from the water clock. A jump (scrub back, loop, > 0.25 s)
    // is not a step: the field is history and starts again flat.
    bool reset = false;
    if (!std::isfinite(s.dynLastTime) || now < s.dynLastTime || now - s.dynLastTime > 0.25) {
        reset = std::isfinite(s.dynLastTime) && !(now == s.dynLastTime);
        s.dynAccum = 0.0;
    } else {
        s.dynAccum += now - s.dynLastTime;
    }
    s.dynLastTime = now;
    uint32_t steps = static_cast<uint32_t>(std::floor(s.dynAccum / kWaterDynamicStepSeconds));
    if (steps > kWaterDynamicMaxStepsPerFrame) {
        steps = kWaterDynamicMaxStepsPerFrame; // a long frame drops its backlog (slow-motion, not a burst)
        s.dynAccum = 0.0;
    } else {
        s.dynAccum -= steps * kWaterDynamicStepSeconds;
    }

    std::vector<WaterWakeSource> sources;
    collectWakeSources(now, cameraX, cameraZ, sources);
    if (!sources.empty()) {
        s.dynQuietUntil = now + kWaterDynamicQuietSeconds;
    }
    if (reset) {
        ++s.dynResets;
        if (!s.dynCleared) {
            clearDynamicImages(s, cmd);
        }
    }
    s.dynActive = s.dynReady && (!sources.empty() || now < s.dynQuietUntil);

    if (s.dynActive) {
        const bool scrolled = !s.dynOriginValid || origin[0] != s.dynOrigin[0] || origin[1] != s.dynOrigin[1];
        if (steps > 0u || scrolled) {
            const uint32_t slotBase = (s.frameSlot % kWaterFrameSlots) * kWaterDynamicMaxSources;
            const uint32_t count = steps > 0u
                ? static_cast<uint32_t>((std::min)(sources.size(), static_cast<size_t>(kWaterDynamicMaxSources)))
                : 0u;
            GpuWaterWakeSource* dst = static_cast<GpuWaterWakeSource*>(s.dynSourceMapped) + slotBase;
            for (uint32_t i = 0; i < count; ++i) {
                const WaterWakeSource& w = sources[i];
                GpuWaterWakeSource g{};
                g.posRadiusDepth[0] = w.x;
                g.posRadiusDepth[1] = w.z;
                g.posRadiusDepth[2] = w.radius;
                g.posRadiusDepth[3] = w.depth;
                g.velRateTime[0] = w.vx;
                g.velRateTime[1] = w.vz;
                g.velRateTime[2] = w.depthRate;
                g.velRateTime[3] = static_cast<float>(w.time - now);
                dst[i] = g;
            }

            // Earlier readers (last frames' surface, the probe copy) before the writes.
            VkMemoryBarrier pre{};
            pre.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            pre.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            pre.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, kDynReaderStages | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &pre, 0, nullptr, 0, nullptr);
            VkMemoryBarrier between{};
            between.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            between.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            between.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

            GpuWaterDynamicPush push{};
            if (s.shoreValid) {
                for (int k = 0; k < 4; ++k) push.shoreRegion[k] = s.shoreRegion[k];
            }
            push.defaultDepth = (std::max)(defaultDepth, 0.1f);
            push.foamDecay = (std::max)(foamDecay, 0.01f);
            push.sourceBase = slotBase;
            updateCurrents(s, cameraX, cameraZ);
            const uint32_t currentFlag = s.dynCurrentNodes > 0u ? 4u : 0u;
            push.currentOrigin[0] = s.dynCurrentOrigin[0];
            push.currentOrigin[1] = s.dynCurrentOrigin[1];
            const uint32_t dispatches = (std::max)(steps, 1u);
            const uint32_t groups = (kWaterDynamicRes + 15u) / 16u;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.dynPipeline);
            for (uint32_t k = 0; k < dispatches; ++k) {
                const bool first = (k == 0u);
                push.origin[0] = origin[0];
                push.origin[1] = origin[1];
                push.prevOrigin[0] = (first && s.dynOriginValid) ? s.dynOrigin[0] : origin[0];
                push.prevOrigin[1] = (first && s.dynOriginValid) ? s.dynOrigin[1] : origin[1];
                push.flags = (steps > 0u ? 2u : 0u) | ((first && !s.dynOriginValid) ? 1u : 0u) | currentFlag;
                push.stepSeconds = steps > 0u ? static_cast<float>(kWaterDynamicStepSeconds) : 0.0f;
                // End of step k, relative to `now` (the frame's water time).
                push.stepTimeRel = steps > 0u
                    ? -static_cast<float>(s.dynAccum + (steps - 1u - k) * kWaterDynamicStepSeconds)
                    : 0.0f;
                push.sourceCount = count;
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.dynPipeLayout,
                                        0, 1, &s.dynDescSets[s.dynCurrent], 0, nullptr);
                vkCmdPushConstants(cmd, s.dynPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(push), &push);
                vkCmdDispatch(cmd, groups, groups, 1);
                s.dynCurrent ^= 1u;
                if (k + 1u < dispatches) {
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 1, &between, 0, nullptr, 0, nullptr);
                }
            }
            VkMemoryBarrier post{};
            post.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            post.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            post.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kDynReaderStages,
                                 0, 1, &post, 0, nullptr, 0, nullptr);
            if (scrolled && s.dynOriginValid) {
                ++s.dynScrolls;
            }
            s.dynStepsTotal += steps;
            s.dynOrigin[0] = origin[0];
            s.dynOrigin[1] = origin[1];
            s.dynOriginValid = true;
            s.dynCleared = false;
            st.lastFrameSteps = steps;
            st.lastFrameSources = count;
            if (steps > 0u) {
                st.lastStepWaterTime = now - s.dynAccum;
            }
        }
    } else if (!s.dynCleared) {
        clearDynamicImages(s, cmd); // idle: the surface reads a flat field
    }

    recordDynamicProbe(s, cmd, now, s.dynOriginValid ? s.dynOrigin : origin);

    st.active = s.dynActive;
    st.stepsTotal = s.dynStepsTotal;
    st.resets = s.dynResets;
    st.riverCurrentNodes = s.dynActive ? s.dynCurrentNodes : 0u;
    st.scrolls = s.dynScrolls;
    st.originCell[0] = s.dynOriginValid ? s.dynOrigin[0] : origin[0];
    st.originCell[1] = s.dynOriginValid ? s.dynOrigin[1] : origin[1];
    st.quietSecondsLeft = s.dynActive ? static_cast<float>((std::max)(s.dynQuietUntil - now, 0.0)) : 0.0f;
    publishWaterDynamicStats(st);
}

void pollDynamicProbe(State& s) {
    if (!s.dynProbeInFlight ||
        s.frameCounter < s.dynProbeFrame + WaterGpuRetireQueue::kRetireDelayFrames) {
        return;
    }
    s.dynProbeInFlight = false;
    WaterDynamicProbeResult r;
    r.request = s.dynProbeRequest;
    r.waterTime = s.dynProbeTime;
    r.originCell[0] = s.dynProbeOrigin[0];
    r.originCell[1] = s.dynProbeOrigin[1];
    r.active = s.dynProbeActive;
    if (s.dynProbeMapped != nullptr) {
        const size_t n = static_cast<size_t>(kWaterDynamicRes) * kWaterDynamicRes * 4u;
        auto texels = std::make_shared<std::vector<float>>(n);
        const uint16_t* src = static_cast<const uint16_t*>(s.dynProbeMapped);
        for (size_t i = 0; i < n; ++i) {
            (*texels)[i] = halfBitsToFloat(src[i]);
        }
        r.texels = std::move(texels);
        r.valid = true;
    }
    WaterDynamicProbeMailbox::global().publish(r);
}

} // namespace vkd
} // namespace Water
