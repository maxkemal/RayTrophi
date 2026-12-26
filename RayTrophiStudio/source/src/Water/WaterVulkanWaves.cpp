// Water V4 FFT wave pass (W1 split from WaterVulkanRenderer.cpp): h0 upload of
// changed wave sets, spectrum animation, IFFT, combine/foam per set and
// cascade, the wave probe copy, and the W4b dynamic waves step.

#include "Water/WaterVulkanRenderer.h"

#include "Water/WaterCascadeManager.h"
#include "Water/WaterGpuAbi.h"
#include "Water/WaterInteractionQueue.h"
#include "Water/WaterWorld.h"
#include "WaterVulkanInternal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace Water {

using namespace vkd;

void WaterVulkanRenderer::recordWaveComputePass(VkCommandBuffer cmd, const Vec3& cameraPos) {
    State& s = *m_state;
    const WaterWorld& world = WaterWorld::global();
    if (!s.initialized) {
        return;
    }
    // One tick per recorded viewport frame: drives the retire fence and the probe.
    // The RT instance ticks once per trace submission (its own frame slots).
    ++s.frameCounter;
    s.retire.collect(s.device, s.frameCounter);
    if (!m_rayTracingOnly) {
        s.probe.poll(s.frameCounter);
        pollDynamicProbe(s);
    }
    if (world.bodies().empty()) {
        return;
    }
    // W4a: the baked shore field (both the viewport and the RT instance).
    uploadShoreFieldIfChanged(s, cmd);

    const WaterCascadeManager mgr;
    const WaterCascadeFrame frame = mgr.buildFrame(world, cameraPos);
    if (frame.activeSliceCount == 0) {
        return;
    }

    ensureGeneral(cmd, s.specHeight, true);
    ensureGeneral(cmd, s.specDispX, true);
    ensureGeneral(cmd, s.specDispZ, true);
    ensureGeneral(cmd, s.ifftScratch, true);
    ensureGeneral(cmd, s.animatedWaves, true);
    ensureGeneral(cmd, s.foam, true);

    const uint32_t groups = (s.fftRes + 15u) / 16u;
    // W1: one sea per wave set (bodies with equal wave parameters share one).
    s.waveSets = acquireWaterWaveSets(world);
    const WaterWaveSetTable& table = *s.waveSets;

    // ★★ Time is READ, never advanced here (W0). The buffer is a pure function
    //   of (water time, layout): same time -> same bits, scrubbing back gives
    //   the same frame. Foam history only integrates small forward steps; a
    //   jump (scrub, loop, layout change) drops it so the result stays a
    //   function of the current time.
    const double waterTime = world.timeSeconds();
    const bool layoutChanged = s.lastWaveLayout != world.layoutVersion();
    const double stepSeconds = std::isfinite(s.lastWaveTime) ? waterTime - s.lastWaveTime : -1.0;
    const double frameStep = std::isfinite(s.lastFrameTime) ? waterTime - s.lastFrameTime : -1.0;
    s.lastFrameTime = waterTime;

    // Seen = an ocean/lake sample survived in this slot's previous frame, which
    // has retired. No answer counts as seen.
    if (!m_rayTracingOnly) {
        const uint32_t next = (s.frameSlot + 1u) % kWaterFrameSlots;
        if (s.seenQueryIssued[next]) {
            uint32_t samples = 0;
            const VkResult got = vkGetQueryPoolResults(s.device, s.seenQueries, next, 1, sizeof(samples),
                                                       &samples, sizeof(samples), 0);
            if (got != VK_SUCCESS || samples > 0) s.wavesSeenFrame = s.frameCounter;
            s.seenQueryIssued[next] = false;
        }
    }
    // Waves nobody has seen for some frames are held for up to 0.2 s. The hold
    // ends before the 0.25 s jump limit below, so the foam history survives.
    // A stopped clock is never held: a still frame shows its exact time.
    s.wavesHeld = !m_rayTracingOnly && !layoutChanged && frameStep > 0.0 &&
                  stepSeconds >= 0.0 && stepSeconds < (std::min)(0.2, 0.25 - 1.5 * frameStep) &&
                  s.frameCounter > s.wavesSeenFrame + 8u &&
                  !WaterWaveProbeMailbox::global().pending();

    const bool timeChanged = !s.wavesHeld && (layoutChanged || !(waterTime == s.lastWaveTime));
    const bool discontinuity = layoutChanged || stepSeconds < 0.0 || stepSeconds > 0.25;
    const float foamStep = discontinuity ? -1.0f : static_cast<float>(stepSeconds);
    if (!s.wavesHeld) s.lastWaveTime = waterTime;
    s.lastWaveLayout = world.layoutVersion();
    uint32_t stages = 0;
    for (uint32_t n = s.fftRes; n > 1u; n >>= 1u) {
        ++stages;
    }

    // Rivers move every frame, held waves or not.
    s.frameWaveStep = (!layoutChanged && frameStep > 0.0 && frameStep <= 0.25)
        ? static_cast<float>(frameStep) : 0.0f;
    s.surfaceDrawn = false;

    // Advance internal ring slot once per frame to match RasterViewportFrameRing.
    s.frameSlot = (s.frameSlot + 1u) % kWaterFrameSlots;

    // Ensure prior frame's vertex/fragment sampling of animatedWaves/foam completes before overwrite.
    // Who reads the wave array: the raster surface (vertex + fragment) on the
    // viewport device, ray tracing shaders on the RT device. A barrier naming
    // a stage its queue never runs is invalid, so each instance names its own.
    // On the RT device this also orders the FFT after the OTHER frame slot's
    // trace (a barrier's first scope is everything earlier in queue order).
    const VkPipelineStageFlags waveReaders = m_rayTracingOnly
        ? (VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
        : (VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    VkMemoryBarrier preWaveBar{};
    preWaveBar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    preWaveBar.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    preWaveBar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, waveReaders, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &preWaveBar, 0, nullptr, 0, nullptr);

    // W2b: keep the waves the previous frame drew, so the surface knows where
    // each piece of it was. After a jump there is no such frame: the copy is
    // taken after the FFT instead, i.e. "the waves did not move".
    auto copyToPrevWaves = [&](VkPipelineStageFlags from, VkAccessFlags fromAccess) {
        VkMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask = fromAccess;
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, from | waveReaders, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &b, 0, nullptr, 0, nullptr);
        VkImageCopy region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, s.animatedWaves.layers};
        region.dstSubresource = region.srcSubresource;
        region.extent = {s.fftRes, s.fftRes, 1};
        vkCmdCopyImage(cmd, s.animatedWaves.image, VK_IMAGE_LAYOUT_GENERAL,
                       s.prevWaves.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, waveReaders,
                             0, 1, &b, 0, nullptr, 0, nullptr);
        // The FFT overwrites what was just read.
        b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &b, 0, nullptr, 0, nullptr);
    };
    const bool keepsPrevWaves = !m_rayTracingOnly && s.prevWaves.image != VK_NULL_HANDLE;
    if (keepsPrevWaves) {
        ensureGeneral(cmd, s.prevWaves, true);
        if (timeChanged ? !discontinuity : s.prevWavesStale) {
            copyToPrevWaves(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            s.prevWavesStale = timeChanged;
        }
    }

    VkMemoryBarrier memBar{};
    memBar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memBar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memBar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

    // h0 of changed sets: CPU-built (WaterWaveSet.cpp), copied in this command
    // buffer so the upload is ordered after the frames still reading the old
    // modes; the staging buffer is retired once this frame has run.
    const VkDeviceSize texelsPerLayer = static_cast<VkDeviceSize>(s.fftRes) * s.fftRes;
    const VkDeviceSize setBytes = texelsPerLayer * kWaterFftCascades * sizeof(WaterH0Texel);
    bool h0BarrierDone = false;
    for (const WaterWaveSet& set : table.sets) {
        if (set.index >= kWaterMaxWaveSets || s.uploadedSetHash[set.index] == set.contentHash) {
            continue;
        }
        VkBuffer staging = VK_NULL_HANDLE;
        VkDeviceMemory stagingMem = VK_NULL_HANDLE;
        void* mapped = nullptr;
        if (!createHostBuffer(s.device, s.physicalDevice, setBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              nullptr, staging, stagingMem, &mapped) || mapped == nullptr) {
            destroyBuffer(s.device, staging, stagingMem);
            continue; // retried next frame; the old sea stays drawn
        }
        WaterH0Texel* dst = static_cast<WaterH0Texel*>(mapped);
        for (uint32_t c = 0; c < kWaterFftCascades; ++c) {
            buildWaterH0Grid(set.key, c, s.fftRes, dst + c * texelsPerLayer);
        }
        if (!h0BarrierDone) {
            // Earlier frames' spectrum passes read the buffer: copy after them.
            VkMemoryBarrier before{};
            before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            before.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            before.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr, 0, nullptr);
            h0BarrierDone = true;
        }
        VkBufferCopy region{};
        region.srcOffset = 0;
        region.dstOffset = static_cast<VkDeviceSize>(set.index) * setBytes;
        region.size = setBytes;
        vkCmdCopyBuffer(cmd, staging, s.h0Buffer, 1, &region);
        s.retire.retireBuffer(staging, stagingMem, s.frameCounter);
        s.uploadedSetHash[set.index] = set.contentHash;
    }
    if (h0BarrierDone) {
        VkMemoryBarrier after{};
        after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &after, 0, nullptr, 0, nullptr);
    }

    // Bands shared with the CPU spectrum (WaterSpectrum.h).
    const auto& kCascades = kWaterCascadeBands;

    for (const WaterWaveSet& set : table.sets) {
      if (!timeChanged || set.index >= kWaterMaxWaveSets) break;
      // Scaled, then wrapped to the loop period: omega is whole cycles of
      // kWaterLoopSeconds, so the wrap is seamless.
      const float setTime = static_cast<float>(waterWaveLoopTime(waterTime, set.key.waves.timeScale));
      for (uint32_t c = 0; c < kWaterFftCascades; ++c) {
        const uint32_t layer = set.index * kWaterFftCascades + c;
        // 1. Spectrum pass: animate the set's h0 (unshifted DFT order, Hermitian)
        GpuWaterSpectrumPush specPush;
        specPush.resolution = s.fftRes;
        specPush.h0Base = static_cast<uint32_t>(layer * texelsPerLayer);
        specPush.patchSize = kCascades[c].patchSizeMeters;
        specPush.timeSeconds = setTime;
        specPush.texelShift = 0.5f * kCascades[c].patchSizeMeters / static_cast<float>(s.fftRes);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.spectrumPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.spectrumPipeLayout,
                                0, 1, &s.spectrumDescSet, 0, nullptr);
        vkCmdPushConstants(cmd, s.spectrumPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(specPush), &specPush);
        vkCmdDispatch(cmd, groups, groups, 1);

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memBar, 0, nullptr, 0, nullptr);

        // 2. Stockham auto-sort 2D Radix-2 IFFT (natural input -> natural output)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.ifftPipeline);
        for (int f = 0; f < 3; ++f) {
            uint32_t ping = 0;
            for (uint32_t dir = 0; dir < 2; ++dir) {
                for (uint32_t st = 0; st < stages; ++st) {
                    GpuWaterIfftPush ip;
                    ip.resolution = s.fftRes;
                    ip.stage = st;
                    ip.direction = dir;
                    ip.pingPong = ping;
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.ifftPipeLayout,
                                            0, 1, &s.ifftDescSets[f * 2 + ping], 0, nullptr);
                    vkCmdPushConstants(cmd, s.ifftPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(ip), &ip);
                    vkCmdDispatch(cmd, groups, groups, 1);
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 1, &memBar, 0, nullptr, 0, nullptr);
                    ping ^= 1u;
                }
            }
        }

        // 3. Combine + Jacobian foam update into the set's cascade layer
        GpuWaterCombinePush combPush;
        combPush.resolution = s.fftRes;
        combPush.sliceIndex = c;
        combPush.patchSize = kCascades[c].patchSizeMeters;
        combPush.choppiness = set.key.waves.choppiness;
        combPush.jacobianThreshold = set.key.jacobianThreshold;
        combPush.foamDecayRate = set.key.foamDecayRate;
        combPush.deltaTime = foamStep;
        combPush.heightSigma = static_cast<float>(set.stats.cascadeSigma[c]);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.combinePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.combinePipeLayout,
                                0, 1, &s.combineDescSets[layer], 0, nullptr);
        vkCmdPushConstants(cmd, s.combinePipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(combPush), &combPush);
        vkCmdDispatch(cmd, groups, groups, 1);

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, waveReaders,
                             0, 1, &memBar, 0, nullptr, 0, nullptr);
      }
    }

    if (keepsPrevWaves && timeChanged && discontinuity) {
        copyToPrevWaves(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        s.prevWavesStale = false;
    }

    // The RT instance stops here: the wave probe and the shore SWE belong to
    // the viewport (one probe mailbox, one SWE domain).
    if (m_rayTracingOnly) {
        return;
    }

    // Probe: copy the requested set's layers this frame will sample.
    {
        uint32_t probeSet = WaterWaveProbeMailbox::global().requestedWaveSet();
        if (probeSet >= table.sets.size()) probeSet = 0;
        const float probeTime = table.sets.empty()
            ? 0.0f
            : static_cast<float>(waterWaveLoopTime(waterTime, table.sets[probeSet].key.waves.timeScale));
        s.probe.recordIfRequested(s.device, s.physicalDevice, cmd, s.animatedWaves.image, s.fftRes,
                                  probeSet * kWaterFftCascades, kWaterFftCascades, s.frameCounter,
                                  waterTime, probeTime, world.layoutVersion(), timeChanged);
    }

    // W4b dynamic waves: one world-locked field around the camera, fixed
    // steps from the water clock; open water outside the shore field takes
    // the first body's depth, its foam decay the wake foam's.
    const WaterBody& primary = world.bodies().front();
    recordDynamicWaves(s, cmd, cameraPos.x, cameraPos.z, primary.defaultDepth, primary.foam.decayRate);
}

} // namespace Water
