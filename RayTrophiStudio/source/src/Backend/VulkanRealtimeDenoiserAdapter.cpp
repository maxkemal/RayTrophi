#include "Backend/VulkanBackend.h"
#include "Backend/VulkanRestirGi.h"
#include "Api/RtApiViewport.h"
#include "Api/RtApiRealtimeDenoiser.h"
#include "Api/RtApiRestirGi.h"
#if defined(RT_PLAYER) && defined(_WIN32)
#include "Viewport/PlayerSwapchainPresenter.h"
#include "FullRtGeometryRelease.h"
#include "MeshModifiers.h"
#endif
#include "globals.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace Backend {
namespace {
// Two in a row: one reset (a slider, a single transform edit, an upscale
// extent switch) is a new still image, not animation. Requiring a streak also
// keeps the FSR extent switch that scene motion triggers from feeding itself.
constexpr int kSceneMotionStreak = 2;
} // namespace

bool VulkanBackendAdapter::wantsDirectRtPresentation() const {
#if defined(RT_PLAYER) && defined(_WIN32)
    if (m_presentationTier != RenderPresentationTier::FullVulkanRT ||
        !m_directRtFailure.empty() ||
        !m_device || !m_device->isInitialized() ||
        m_device->getCapabilities().rtMode != VulkanRT::RayTracingMode::HARDWARE_KHR ||
        !AppRuntime::PlayerSwapchainPresenter::instance().active() ||
        ::render_settings.is_final_render_mode) {
        return false;
    }
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(m_device->getPhysicalDevice(), &properties);
    return properties.apiVersion >= VK_API_VERSION_1_3;
#else
    return false;
#endif
}

void VulkanBackendAdapter::enterDirectRtPresentation() {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    drainInteractiveViewportInFlight();
    yieldRayFusionSceneAS();
    setViewportMode(ViewportMode::Rendered);
}

void VulkanBackendAdapter::reclaimRayFusionSceneAS() {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
#if defined(RT_PLAYER) && defined(_WIN32)
    // Only the Windows Player lends the same device to the direct renderer.
    // The viewer has already left Rendered and will rebuild raster meshes next.
    // Studio's separately owned render device must never be cleared here.
    if (m_rayFusionSceneASYielded && m_viewportMode != ViewportMode::Rendered &&
        m_device && m_device->isInitialized() && !g_vulkan_device_lost) {
        m_device->waitIdle();
        FullRtGeometry::releaseTlas(*m_device);
        FullRtGeometry::releaseBlas(*m_device);
        m_device->m_rtPipelineReady = false;
        m_device->m_tlasInstanceCount = 0;
        m_device->m_tlasSupportsUpdate = false;
        m_device->m_motionLastCpuInstances.clear();
        m_device->m_motionLastSource = -1;
        m_device->m_motionLastCount = 0;
        m_device->m_motionActiveInstances = 0;
        m_device->m_motionPrevValid = false;
        ++m_device->m_motionInstanceSerial;
        m_motionHistory.invalidate();
        m_meshRegistry.clear();
        m_blasMaterialBounds.clear();
        m_blasBuiltNonOpaque.clear();
        m_blasMaterialIds.clear();
        m_vkInstances.clear();
        m_instanceSources.clear();
        m_instance_sync_cache.clear();
        m_rtSharedBlas.clear();
        m_rtSpawnedBlas.clear();
        m_rtFreeBlas.clear();
        m_hairVkInstances.clear();
        m_hairGroomRegistry.clear();
        m_hairTopologySignature = 0;
        m_hairGpuActive = false;
        m_hairDirtyGpu = false;
        m_hairGpuWorstSegments = 0;
        m_meshBlasCount = 0;
        m_tlasVolumeSlotCount = 0;
        m_publishedVolumeByKey.clear();
        m_publishedVolumeKeyOrder.clear();
        m_volumeBlasIndex = UINT32_MAX;
        m_foamSphereBlasIndex = UINT32_MAX;
        m_foamSpherePoolCapacity = 0;
        m_foamSphereTlasIndex = UINT32_MAX;
        m_topology_dirty = true;
        m_geometryBuiltWithPointiness = false;
        m_geometryBuiltWithAttributes = false;
        for (const auto id : m_deviceResidentReleaseQueue) {
            MeshModifiers::CCDeviceGeometry geometry;
            geometry.bufferId = id;
            MeshModifiers::releaseCCDeviceGeometry(geometry);
        }
        m_deviceResidentReleaseQueue.clear();
    }
#endif
    m_rayFusionSceneASYielded = false;
}

bool VulkanBackendAdapter::hasDirectRtGeometry() const {
    return m_device && m_device->getTLASHandle() != VK_NULL_HANDLE;
}

void VulkanBackendAdapter::failDirectRtPresentation(std::string reason) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    m_directRtFailure = std::move(reason);
    retireDirectRtImage();
    m_interactiveViewport.dirty = true;
}

bool VulkanBackendAdapter::directRtCaptureRequested() const {
    return wantsDirectRtPresentation() && rtapi::viewportCaptureEnabled();
}

bool VulkanBackendAdapter::ensureTonemappedReadbackBuffers(uint32_t width, uint32_t height) {
    VulkanRT::BufferCreateInfo info{};
    info.size = uint64_t(width) * height * 4;
    info.usage = VulkanRT::BufferUsage::TRANSFER_DST;
    info.location = VulkanRT::MemoryLocation::GPU_TO_CPU;
    for (auto& staging : m_tonemappedStagings) {
        if (!staging.buffer) {
            staging = m_device->createBuffer(info);
        }
        if (!staging.buffer || staging.size < info.size) {
            return false;
        }
    }
    return true;
}

void VulkanBackendAdapter::retireDirectRtImage() {
#if defined(RT_PLAYER) && defined(_WIN32)
    AppRuntime::PlayerSwapchainPresenter::instance().discard(m_tonemappedImage.image);
#endif
    m_directRtPresenting = false;
    m_directRtBillboardDraws = 0;
}

void VulkanBackendAdapter::publishDirectRtImage() {
#if defined(RT_PLAYER) && defined(_WIN32)
    if (m_tonemappedImage.image && !g_vulkan_device_lost) {
        AppRuntime::PlayerSwapchainPresenter::instance().publish(m_tonemappedImage);
        m_directRtPresenting = true;
        ++m_directRtFrames;
    }
#endif
}

void VulkanBackendAdapter::configureRealtimeDenoiser(
    const VulkanRT::RealtimeDenoiserSettings& settings, bool moving) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    // Replaces a TLAS-serial comparison that could never fire for skinning:
    // the serial and its "seen" copy were both advanced inside the same
    // frame's render, so by the next policy call they were always equal and a
    // skinned scene ran the 1 spp still filter with its history wiped per frame.
    // Keep temporal history across the first two camera-still traces while
    // continuous scene resets establish their own motion classification.
    const bool sceneHandoff = m_policyCameraMoving ||
        (m_sceneResetStreak == 1 && std::strcmp(m_motionSource, "scene") == 0);
    const bool sceneMotion = settings.scene_motion && !moving &&
        (m_sceneResetStreak >= kSceneMotionStreak || sceneHandoff);
    m_policyCameraMoving = moving;
    m_motionSource = moving ? "camera" : (sceneMotion ? "scene" : "none");
    m_realtimeDenoiser.configure(settings, moving || sceneMotion);
}

VulkanRT::RealtimeDenoiserStats VulkanBackendAdapter::realtimeDenoiserStats(bool synchronize) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    auto stats = m_realtimeDenoiser.stats(*m_device, synchronize);
    stats.motion_source = m_motionSource;
    stats.scene_reset_streak = m_sceneResetStreak;
    return stats;
}

bool VulkanBackendAdapter::realtimeDenoiserOwnsViewport() const {
    return m_upscale.protectsDenoiser() || m_realtimeDenoiser.ownsViewport();
}

bool VulkanBackendAdapter::prepareRealtimeDenoiser(int sample) {
    // Still-frame SVGF only when viewport OIDN is off: OIDN owns still frames
    // otherwise and would overwrite the display anyway.
    const bool svgfWanted = m_realtimeDenoiser.wantsFrame(m_accumulationEpoch,
            sample, std::max(m_targetSamples, sample),
            ::render_settings.is_final_render_mode, m_debugView != 0,
            !::render_settings.use_denoiser);
    const bool bridge = sample < m_targetSamples - 1 &&
        m_upscale.bridgeWanted(sample,
            ::render_settings.is_final_render_mode, m_debugView != 0);
    m_svgfThisFrame = false;
    if (!svgfWanted && !m_upscale.active() && !bridge) {
        return false;
    }
    // The guard is the composition contract; SVGF is one optional input
    // provider. The upscaler and its bridge run without SVGF (provider "none":
    // the raw accumulation feeds FSR directly).
    if (!m_rawGuard.ensure(*m_device, m_outputImage)) {
        return false;
    }
    const auto* motion = m_motionHistory.motionImage();
    const auto* record0 = m_motionHistory.historySlot(0);
    const auto* record1 = m_motionHistory.historySlot(1);
    // SVGF also runs under the upscaler / bridge when enabled (forced moving
    // or warm), exactly as before the provider split.
    m_svgfThisFrame = ::render_settings.realtime_denoiser.enabled &&
        !::render_settings.is_final_render_mode &&
        motion && record0 && record1 && m_motionHistory.enabled() &&
        m_realtimeDenoiser.ensure(*m_device, m_outputImage, m_rawGuard.backup(),
            m_varianceImage, m_denoiserAlbedoImage, m_denoiserNormalImage,
            m_denoiserPositionImage, *motion, *record0, *record1);
    // A still SVGF frame with nothing else to compose: without SVGF the
    // guard would only copy raw twice.
    return m_svgfThisFrame || m_upscale.active() || bridge;
}
void VulkanBackendAdapter::setDirectRtSamplesPerFrame(uint32_t samples) {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    if (samples == m_directRtSamplesPerFrame) {
        return;
    }
    m_directRtSamplesPerFrame = samples;
    m_lastDirectRtSamplesPerFrame = 0;
    resetAccumulation();
    m_realtimeDenoiser.invalidate();
}

bool VulkanBackendAdapter::submitRealtimeTrace(uint32_t slot, uint32_t width, uint32_t height,
    const std::function<void(VkCommandBuffer)>& prepass, uint32_t& traceSamples) {
    const bool direct = wantsDirectRtPresentation();
    const bool nativeRt = !m_upscale.active() &&
        ::render_settings.upscale.mode == VulkanRT::UpscaleMode::Off && m_debugView == 0;
    const int remaining = std::max(2, m_targetSamples) - m_currentSamples;
    traceSamples = direct && nativeRt && m_directRtSamplesPerFrame == 2 && remaining >= 2 ? 2 : 1;
    const int sample = m_currentSamples + static_cast<int>(traceSamples);

    std::function<void(VkCommandBuffer)> before, after;
    // A trace that starts a new accumulation while the camera is still is a
    // scene change; a streak of them is animation (configureRealtimeDenoiser).
    const bool reset = m_accumulationEpoch != m_sceneMotionEpoch;
    m_sceneMotionEpoch = m_accumulationEpoch;
    m_sceneResetStreak = reset && !m_policyCameraMoving ?
        std::min(m_sceneResetStreak + 1, 1 << 20) : 0;
    m_upscale.setSlotValid(slot, true);
    if (prepareRealtimeDenoiser(sample)) {
        const auto restirSettings = rtapi::restirGiSettings();
        bool restirActive = false;
        if (restirSettings.enabled) {
            if (!m_restirGi) {
                m_restirGi = new VulkanRT::VulkanRestirGi();
                VulkanRT::VulkanRestirGi::setActiveInstance(m_restirGi, m_device.get());
            }
            m_restirGi->configure(restirSettings);
            const auto* motion = m_motionHistory.motionImage();
            const auto* record0 = m_motionHistory.historySlot(0);
            const auto* record1 = m_motionHistory.historySlot(1);
            const bool moving = m_realtimeDenoiser.ownsViewport() || m_policyCameraMoving;
            const uint32_t activeW = m_upscale.renderWidth(width);
            const uint32_t activeH = m_upscale.renderHeight(height);
            m_restirGi->setActiveExtent(activeW, activeH);
            const auto* prevA = m_restirGi->reservoirBuffer(0);
            const VkBuffer prevBuf = prevA ? prevA->buffer : VK_NULL_HANDLE;
            const bool ensured = m_svgfThisFrame && motion && record0 && record1 &&
                                 m_restirGi->wantsFrame(moving,
                                                        m_svgfThisFrame,
                                                        ::render_settings.is_final_render_mode,
                                                        m_debugView != 0) &&
                                 m_restirGi->ensure(*m_device,
                                                    m_outputImage,
                                                    m_denoiserAlbedoImage,
                                                    m_denoiserNormalImage,
                                                    m_denoiserPositionImage,
                                                    *motion,
                                                    *record0,
                                                    *record1);
            const auto* curA = m_restirGi->reservoirBuffer(0);
            const VkBuffer curBuf = curA ? curA->buffer : VK_NULL_HANDLE;
            // Skip dispatch on the exact frame buffers are newly created/resized,
            // or when accumulating (m_currentSamples != 0): RT bit31 and compute
            // must share the single-sample predicate so stale candidates are never used.
            restirActive = ensured &&
                           m_currentSamples == 0 &&
                           m_motionHistory.enabled() &&
                           !::render_settings.is_final_render_mode &&
                           prevBuf != VK_NULL_HANDLE &&
                           curBuf == prevBuf;
            if (!restirActive && m_currentSamples != 0 && prevBuf != VK_NULL_HANDLE &&
                curBuf == prevBuf) {
                m_restirGi->hold(m_motionHistory.counters().dispatches + 1);
            } else if (!restirActive) {
                m_restirGi->invalidate();
            }
        } else if (m_restirGi) {
            m_restirGi->configure(restirSettings);
        }
        before = [this, slot, sample, restirActive](VkCommandBuffer cmd) {
            // Run ReSTIR GI BEFORE VulkanRawGuard::save so SVGF reads the
            // GI-resolved image from backup instead of the pre-GI copy.
            if (restirActive && m_restirGi) {
                float camera[4];
                m_motionHistory.cameraFootprint(camera);
                m_restirGi->dispatch(*m_device,
                                     cmd,
                                     slot,
                                     m_accumulationEpoch,
                                     sample,
                                     m_motionHistory.counters().dispatches + 1,
                                     m_motionHistory.hasHistory(),
                                     m_motionHistory.writeIndex(),
                                     camera);
            }
            m_rawGuard.save(cmd);
            if (m_svgfThisFrame) {
                // Recorded before m_motionHistory.advance(): writeIndex() is the slot
                // raygen writes in this same submission.
                float camera[4];
                m_motionHistory.cameraFootprint(camera);
                m_realtimeDenoiser.begin(*m_device, cmd, slot,
                    m_accumulationEpoch, sample,
                    m_motionHistory.counters().dispatches + 1,
                    m_motionHistory.hasHistory(), m_motionHistory.writeIndex(), camera,
                    m_upscale.active());
            }
            float vectors[4][4];
            m_motionHistory.cameraVectors(vectors);
            if (m_upscale.active()) {
                m_upscaleInput = m_svgfThisFrame ? "svgf" : "none";
                const bool valid = m_upscale.record(*m_device, cmd, slot,
                    m_accumulationEpoch, sample, vectors, m_camera.fov,
                    1.0f, m_motionHistory.hasHistory(), !m_svgfThisFrame);
                m_upscale.setSlotValid(slot, valid);
            } else if (sample < m_targetSamples - 1 &&
                m_upscale.bridgeWanted(sample,
                    ::render_settings.is_final_render_mode, m_debugView != 0)) {
                m_upscale.recordBridge(cmd, m_accumulationEpoch, sample, vectors);
            }
        };
    }
    const bool composed = static_cast<bool>(before);
    const uint32_t renderWidth = m_upscale.renderWidth(width);
    const uint32_t renderHeight = m_upscale.renderHeight(height);
    const auto billboards = direct
        ? prepareDirectRtBillboards(slot, renderWidth, renderHeight) : nullptr;
    after = [this, composed, billboards](VkCommandBuffer cmd) {
        if (composed) {
            m_rawGuard.restore(cmd);
            m_realtimeDenoiser.end(cmd);
        }
        m_motionHistory.recordSkinnedPositions(cmd);
        if (billboards) billboards(cmd);
    };
    const bool readback = !direct || directRtCaptureRequested();
    const bool submitted = m_device->submitTraceTonemapAsync(slot, width, height, m_outputImage,
        m_tonemappedImage, m_tonemappedStagings[slot], true, prepass, before, after,
        renderWidth, renderHeight, readback, traceSamples, static_cast<bool>(billboards));
    if (submitted && direct) {
        m_lastDirectRtSamplesPerFrame = traceSamples;
    }
    if (submitted && !wantsDirectRtPresentation() && m_targetSamples == 1 && !m_upscale.active() &&
        (::render_settings.upscale.mode != VulkanRT::UpscaleMode::Off ||
         m_upscale.stats(*m_device, false).dispatches > 0)) {
        // After an extent transition a one-sample target has no previous full
        // slot to consume. Pump tonemap once instead of leaving the old size.
        requestPresentRefresh();
    }
    if (!submitted) {
        m_directRtBillboardDraws = 0;
        m_upscale.setSlotValid(slot, false);
        m_upscale.invalidate();
        m_realtimeDenoiser.invalidate();
    }
    return submitted;
}
} // namespace Backend
