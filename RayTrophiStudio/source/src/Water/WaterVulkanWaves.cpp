// Water V4 FFT wave pass (W1 split from WaterVulkanRenderer.cpp): h0 upload of
// changed wave sets, spectrum animation, IFFT, combine/foam per set and
// cascade, the wave probe copy, and the shore SWE / foam advection step.

#include "Water/WaterVulkanRenderer.h"

#include "Water/WaterCascadeManager.h"
#include "Water/WaterGpuAbi.h"
#include "Water/WaterInteractionQueue.h"
#include "Water/WaterShoreline.h"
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
    const bool timeChanged = layoutChanged || !(waterTime == s.lastWaveTime);
    const bool discontinuity = layoutChanged || stepSeconds < 0.0 || stepSeconds > 0.25;
    const float foamStep = discontinuity ? -1.0f : static_cast<float>(stepSeconds);
    const float clampedDt = discontinuity ? 0.0f : std::clamp(static_cast<float>(stepSeconds), 0.0f, 0.1f);
    const bool wakesPending =
        WaterInteractionQueue::global().pendingWakeCount() > 0u || s.sweImpulseDirty;
    s.lastWaveTime = waterTime;
    s.lastWaveLayout = world.layoutVersion();
    uint32_t stages = 0;
    for (uint32_t n = s.fftRes; n > 1u; n >>= 1u) {
        ++stages;
    }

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

    // The shore SWE / foam field is still one domain driven by the first body.
    const WaterBody& primary = world.bodies().front();
    const float wrappedTime = static_cast<float>(waterWaveLoopTime(waterTime, primary.waves.timeScale));

    // 4. Live 2D active-pixel SWE & foam advection driven by ShoreField + wake impulses.
    //    Stepped with WATER time: a held clock holds the ripples too.
    // ★ Gated off (W4a): nothing draws sweFlow / localFoam yet, so this ran a
    //   128^2 SWE + foam advection every realtime frame for no pixel. Shore
    //   foam now comes from the baked shore field; W4b (moving-object wakes)
    //   is the consumer that turns this back on, reading the same field.
    constexpr bool kSweHasConsumer = false;
    if (kSweHasConsumer && s.sweReady && (timeChanged || wakesPending)) {
        ensureGeneral(cmd, s.sweState[0], true);
        ensureGeneral(cmd, s.sweState[1], true);
        ensureGeneral(cmd, s.sweDepth, true);
        ensureGeneral(cmd, s.sweFlow, true);
        ensureGeneral(cmd, s.sweImpulse, true);
        ensureGeneral(cmd, s.localFoam[0], true);
        ensureGeneral(cmd, s.localFoam[1], true);

        const uint32_t sweRes = State::kSweRes;
        const size_t sweCount = static_cast<size_t>(sweRes) * sweRes;
        auto uploadHalfImage = [&](OwnedImage& dst, VkBuffer staging) {
            barrierImage(cmd, dst.image, dst.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy reg{};
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {sweRes, sweRes, 1};
            vkCmdCopyBufferToImage(cmd, staging, dst.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
            barrierImage(cmd, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            dst.layout = VK_IMAGE_LAYOUT_GENERAL;
        };

        WaterInteractionQueue& iq = WaterInteractionQueue::global();
        ShoreFieldData shore;
        uint64_t nextShoreVer = s.uploadedShoreVersion;
        if (s.sweDepthStagingMapped &&
            iq.copyShoreFieldIfNewer(s.uploadedShoreVersion, shore, nextShoreVer)) {
            uint16_t* dstHalf = static_cast<uint16_t*>(s.sweDepthStagingMapped);
            const float halfSpan = State::kSweSpanMeters * 0.5f;
            const float cell = State::kSweSpanMeters / static_cast<float>(sweRes);
            for (uint32_t z = 0; z < sweRes; ++z) {
                const float wz = cameraPos.z - halfSpan + (static_cast<float>(z) + 0.5f) * cell;
                for (uint32_t x = 0; x < sweRes; ++x) {
                    const float wx = cameraPos.x - halfSpan + (static_cast<float>(x) + 0.5f) * cell;
                    dstHalf[static_cast<size_t>(z) * sweRes + x] =
                        floatToHalf((std::max)(shore.sampleWorld(wx, wz).depth, 0.0f));
                }
            }
            uploadHalfImage(s.sweDepth, s.sweDepthStaging);
            s.uploadedShoreVersion = nextShoreVer;
        } else if (s.uploadedShoreVersion == 0 && s.sweDepthStagingMapped) {
            // Seed uniform open-water depth so wakes propagate even before terrain bake.
            uint16_t* dstHalf = static_cast<uint16_t*>(s.sweDepthStagingMapped);
            const uint16_t seedDepth = floatToHalf((std::max)(primary.defaultDepth, 2.0f));
            std::fill(dstHalf, dstHalf + sweCount, seedDepth);
            uploadHalfImage(s.sweDepth, s.sweDepthStaging);
            s.uploadedShoreVersion = 1;
        }

        std::vector<WaterWakeImpulse> wakes;
        if (s.sweImpulseStagingMapped && iq.drainWakeImpulses(wakes) > 0u) {
            std::vector<float> grid(sweCount, 0.0f);
            WaterInteractionQueue::rasterizeWakeImpulses(
                wakes.data(), wakes.size(), cameraPos.x, cameraPos.z,
                State::kSweSpanMeters, sweRes, grid.data());
            uint16_t* dstHalf = static_cast<uint16_t*>(s.sweImpulseStagingMapped);
            for (size_t i = 0; i < sweCount; ++i) {
                dstHalf[i] = floatToHalf(grid[i]);
            }
            uploadHalfImage(s.sweImpulse, s.sweImpulseStaging);
            s.sweImpulseDirty = true;
        } else if (s.sweImpulseDirty && s.sweImpulseStagingMapped) {
            std::memset(s.sweImpulseStagingMapped, 0, sweCount * sizeof(uint16_t));
            uploadHalfImage(s.sweImpulse, s.sweImpulseStaging);
            s.sweImpulseDirty = false;
        }

        const uint32_t sweGroups = (sweRes + 15u) / 16u;
        GpuWaterSwePush swePush{};
        swePush.resolution = sweRes;
        swePush.cellSizeMeters = State::kSweSpanMeters / static_cast<float>(sweRes);
        swePush.deltaTime = (std::min)(clampedDt, 0.033f);
        swePush.gravity = 9.81f;
        swePush.damping = 0.992f;
        swePush.waveSpeedClamp = 6.0f;
        swePush.minActiveDepth = 0.01f;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.swePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.swePipeLayout,
                                0, 1, &s.sweDescSets[s.swePing], 0, nullptr);
        vkCmdPushConstants(cmd, s.swePipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(swePush), &swePush);
        vkCmdDispatch(cmd, sweGroups, sweGroups, 1);

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memBar, 0, nullptr, 0, nullptr);

        GpuWaterFoamPush foamPush{};
        foamPush.resolution = sweRes;
        foamPush.cellSizeMeters = swePush.cellSizeMeters;
        foamPush.deltaTime = clampedDt;
        foamPush.decayRate = primary.foam.decayRate;
        foamPush.shoreFoamDistance = primary.foam.shoreDistance;
        foamPush.shoreFoamIntensity = primary.foam.shoreIntensity;
        foamPush.swashPhase = wrappedTime * 2.1f;
        foamPush.rapidSpeedThreshold = 2.2f;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.foamAdvPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.foamAdvPipeLayout,
                                0, 1, &s.foamAdvDescSets[s.foamPing], 0, nullptr);
        vkCmdPushConstants(cmd, s.foamAdvPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(foamPush), &foamPush);
        vkCmdDispatch(cmd, sweGroups, sweGroups, 1);

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 1, &memBar, 0, nullptr, 0, nullptr);
        s.swePing ^= 1u;
        s.foamPing ^= 1u;
    }
}

} // namespace Water
