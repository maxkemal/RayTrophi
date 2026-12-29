#include "Backend/VulkanViewportBackend.h"
#include "Game/TransientVfx.h"
#include "PerfProfile.h"

#include "Viewport/RasterImageBarrier.h"
#include "Viewport/ViewportPipelineCache.h"
#include "globals.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <utility>
#include <vector>

extern bool g_vulkan_device_lost;

namespace Backend {
namespace {

constexpr float kNear = 0.01f;
constexpr float kFar = 1000000.0f;
constexpr auto kColor = VK_IMAGE_ASPECT_COLOR_BIT;
constexpr auto kGeneral = VK_IMAGE_LAYOUT_GENERAL;
constexpr auto kCompute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

struct RasterFsrPush {
    float reprojection[16]{};
    uint32_t extent[2]{};
    float jitter[2]{};
    uint32_t historyFlags = 0;
};
static_assert(sizeof(RasterFsrPush) == 84, "raster_fsr_inputs.comp push ABI");

std::vector<uint32_t> loadRasterFsrShader(const std::string& shaderDir) {
    std::ifstream file(shaderDir + "/raster_fsr_inputs.spv",
                       std::ios::binary | std::ios::ate);
    if (!file) {
        return {};
    }
    const std::streamsize size = file.tellg();
    if (size <= 0 || size % static_cast<std::streamsize>(sizeof(uint32_t)) != 0) {
        return {};
    }
    std::vector<uint32_t> code(static_cast<size_t>(size) / sizeof(uint32_t));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), size)) {
        return {};
    }
    return code;
}

} // namespace

// Reduced-scale contract (dynamic-resolution style): every raster target keeps
// its display allocation. The scene, its G-buffer, depth and motion are drawn
// into the top-left render-size region (viewport, scissor and render area).
// Passes that index pixels (RT shadow, screen GI, reflection) get the render
// extent; the transmission snapshot, sampled by normalized UV, is resized to
// the render extent. After FSR the display-size output replaces HDR and the
// render-size depth region is blitted (NEAREST) back to a display-size depth,
// so post, DoF and the LDR overlays see display-resolution inputs again.
struct VulkanViewportBackend::RasterFsrInputs {
    VulkanRT::ImageHandle depth;
    VulkanRT::ImageHandle motion;
    VulkanRT::ImageHandle reactive;
    VulkanRT::ImageHandle output;
    // Display-size D32 staging target for rebuilding the display depth.
    VulkanRT::ImageHandle depthUpscale;
    // Scene extent the extent-sized consumers were last configured for.
    uint32_t appliedWidth = 0;
    uint32_t appliedHeight = 0;
    bool loggedScale = false;
    VkDescriptorSetLayout descriptorLayout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;

    void release(VulkanRT::VulkanDevice& device) {
        const VkDevice vk = device.getDevice();
        if (pipeline) {
            vkDestroyPipeline(vk, pipeline, nullptr);
        }
        if (layout) {
            vkDestroyPipelineLayout(vk, layout, nullptr);
        }
        if (pool) {
            vkDestroyDescriptorPool(vk, pool, nullptr);
        }
        if (descriptorLayout) {
            vkDestroyDescriptorSetLayout(vk, descriptorLayout, nullptr);
        }
        for (auto* image : {&depth, &motion, &reactive, &output, &depthUpscale}) {
            if (image->image) {
                device.destroyImage(*image);
            }
        }
    }

    const char* create(VulkanRT::VulkanDevice& device, const std::string& shaderDir,
                       const VulkanRT::ImageHandle& sourceDepth,
                       const VulkanRT::ImageHandle& sourceMotion,
                       const VulkanRT::ImageHandle& waterReactive, VkSampler sampler) {
        const auto code = loadRasterFsrShader(shaderDir);
        if (code.empty()) {
            return "raster_fsr_inputs.spv is unavailable";
        }

        constexpr VkImageUsageFlags usage =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        const uint32_t width = sourceDepth.width;
        const uint32_t height = sourceDepth.height;
        depth = device.createImage2D(width, height, VK_FORMAT_R32_SFLOAT, usage);
        motion = device.createImage2D(width, height, VK_FORMAT_R16G16_SFLOAT, usage);
        reactive = device.createImage2D(width, height, VK_FORMAT_R8_UNORM, usage);
        // TRANSFER_DST: the reduced-scale fallback blits HDR into it when the
        // SDK dispatch fails, so a frame never publishes a render-size corner.
        output = device.createImage2D(width, height, VK_FORMAT_R16G16B16A16_SFLOAT,
                                      usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        // SAMPLED only so the image view is valid; it is a transfer target.
        depthUpscale = device.createImage2D(width, height, VK_FORMAT_D32_SFLOAT,
                                            VK_IMAGE_USAGE_SAMPLED_BIT |
                                            VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                            VK_IMAGE_ASPECT_DEPTH_BIT);
        if (!depth.view || !motion.view || !reactive.view || !output.view ||
            !depthUpscale.image) {
            return "raster FSR image allocation failed";
        }
        appliedWidth = width;
        appliedHeight = height;

        const VkDevice vk = device.getDevice();
        std::array<VkDescriptorSetLayoutBinding, 6> bindings{};
        for (uint32_t i = 0; i < bindings.size(); ++i) {
            auto& binding = bindings[i];
            binding.binding = i;
            binding.descriptorType = (i < 2 || i == 5) ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                           : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo descriptorInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        descriptorInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        descriptorInfo.pBindings = bindings.data();
        if (vkCreateDescriptorSetLayout(vk, &descriptorInfo, nullptr, &descriptorLayout) !=
            VK_SUCCESS) {
            return "raster FSR descriptor layout creation failed";
        }

        const VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3},
        };
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = 1;
        poolInfo.poolSizeCount = 2;
        poolInfo.pPoolSizes = sizes;
        if (vkCreateDescriptorPool(vk, &poolInfo, nullptr, &pool) != VK_SUCCESS) {
            return "raster FSR descriptor pool creation failed";
        }
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = pool;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &descriptorLayout;
        if (vkAllocateDescriptorSets(vk, &allocate, &set) != VK_SUCCESS) {
            return "raster FSR descriptor allocation failed";
        }

        const VkDescriptorImageInfo infos[] = {
            {sampler, sourceDepth.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
            {sampler, sourceMotion.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {VK_NULL_HANDLE, depth.view, kGeneral},
            {VK_NULL_HANDLE, motion.view, kGeneral},
            {VK_NULL_HANDLE, reactive.view, kGeneral},
            {sampler, waterReactive.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        };
        std::array<VkWriteDescriptorSet, 6> writes{};
        for (uint32_t i = 0; i < writes.size(); ++i) {
            auto& write = writes[i];
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = set;
            write.dstBinding = i;
            write.descriptorCount = 1;
            write.descriptorType = bindings[i].descriptorType;
            write.pImageInfo = &infos[i];
        }
        vkUpdateDescriptorSets(vk, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RasterFsrPush)};
        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descriptorLayout;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &push;
        if (vkCreatePipelineLayout(vk, &layoutInfo, nullptr, &layout) != VK_SUCCESS) {
            return "raster FSR pipeline layout creation failed";
        }

        VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        moduleInfo.codeSize = code.size() * sizeof(uint32_t);
        moduleInfo.pCode = code.data();
        VkShaderModule module = VK_NULL_HANDLE;
        if (vkCreateShaderModule(vk, &moduleInfo, nullptr, &module) != VK_SUCCESS) {
            return "raster FSR shader module creation failed";
        }
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.layout = layout;
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main";
        const auto result = vkCreateComputePipelines(
            vk, currentViewportPipelineCache(vk), 1, &info, nullptr, &pipeline);
        vkDestroyShaderModule(vk, module, nullptr);
        if (result != VK_SUCCESS) {
            return "raster FSR input pipeline creation failed";
        }
        markViewportPipelineCacheDirty(vk);
        return nullptr;
    }

    void record(VkCommandBuffer cmd, const RasterFsrPush& push,
                const VulkanRT::ImageHandle& sourceDepth,
                const VulkanRT::ImageHandle& sourceMotion) const {
        constexpr auto depthTests =
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        rasterImageBarrier(cmd, sourceDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           depthTests, kCompute);
        rasterImageBarrier(cmd, sourceMotion.image, kColor,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, kCompute);

        // The bridge images are entirely overwritten. Order the discard after
        // reads and writes by previous submissions on the viewport queue.
        for (auto* image : {&depth, &motion, &reactive, &output}) {
            rasterImageBarrier(cmd, image->image, kColor, VK_IMAGE_LAYOUT_UNDEFINED, kGeneral,
                               VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                               VK_ACCESS_SHADER_WRITE_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, kCompute);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set,
                                0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (push.extent[0] + 7) / 8, (push.extent[1] + 7) / 8, 1);
        for (auto* image : {&depth, &motion, &reactive}) {
            rasterImageBarrier(cmd, image->image, kColor, kGeneral, kGeneral,
                               VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                               kCompute, kCompute);
        }
        rasterImageBarrier(cmd, sourceDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, kCompute, depthTests);
    }

    // Rebuilds a display-size depth from the render-size region. Overlays,
    // DoF, cloud compositing and the selection mask read the display depth.
    // NEAREST keeps real depth values (no blended silhouettes).
    void recordDepthUpscale(VkCommandBuffer cmd, const VulkanRT::ImageHandle& sceneDepth,
                            uint32_t renderWidth, uint32_t renderHeight) const {
        constexpr auto depthAspect = VK_IMAGE_ASPECT_DEPTH_BIT;
        constexpr auto depthTests =
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
        rasterImageBarrier(cmd, sceneDepth.image, depthAspect,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           depthTests | kCompute, transfer);
        rasterImageBarrier(cmd, depthUpscale.image, depthAspect, VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                           transfer, transfer);
        VkImageBlit blit{};
        blit.srcSubresource = {depthAspect, 0, 0, 1};
        blit.dstSubresource = blit.srcSubresource;
        blit.srcOffsets[1] = {static_cast<int32_t>(renderWidth),
                              static_cast<int32_t>(renderHeight), 1};
        blit.dstOffsets[1] = {static_cast<int32_t>(depthUpscale.width),
                              static_cast<int32_t>(depthUpscale.height), 1};
        vkCmdBlitImage(cmd, sceneDepth.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       depthUpscale.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                       VK_FILTER_NEAREST);
        rasterImageBarrier(cmd, sceneDepth.image, depthAspect,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                           transfer, transfer);
        rasterImageBarrier(cmd, depthUpscale.image, depthAspect,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           transfer, transfer);
        VkImageCopy copy{};
        copy.srcSubresource = {depthAspect, 0, 0, 1};
        copy.dstSubresource = copy.srcSubresource;
        copy.extent = {depthUpscale.width, depthUpscale.height, 1};
        vkCmdCopyImage(cmd, depthUpscale.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       sceneDepth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        rasterImageBarrier(cmd, sceneDepth.image, depthAspect,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                           VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_SHADER_READ_BIT,
                           transfer,
                           depthTests | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | kCompute);
    }

    // Reduced-scale fallback for a failed SDK dispatch: a bilinear stretch of
    // the render-size HDR region keeps the published frame display-filling.
    // Leaves output in GENERAL with transfer writes pending.
    void recordColorStretch(VkCommandBuffer cmd, const VulkanRT::ImageHandle& hdr,
                            uint32_t renderWidth, uint32_t renderHeight) const {
        constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
        rasterImageBarrier(cmd, hdr.image, kColor, kGeneral, kGeneral,
                           VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                           kCompute, transfer);
        rasterImageBarrier(cmd, output.image, kColor, kGeneral, kGeneral,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT, kCompute, transfer);
        VkImageBlit blit{};
        blit.srcSubresource = {kColor, 0, 0, 1};
        blit.dstSubresource = blit.srcSubresource;
        blit.srcOffsets[1] = {static_cast<int32_t>(renderWidth),
                              static_cast<int32_t>(renderHeight), 1};
        blit.dstOffsets[1] = {static_cast<int32_t>(output.width),
                              static_cast<int32_t>(output.height), 1};
        vkCmdBlitImage(cmd, hdr.image, kGeneral, output.image, kGeneral, 1, &blit,
                       VK_FILTER_LINEAR);
    }
};

bool VulkanViewportBackend::rasterHdrPassAvailable() const {
    return m_viewportMode == ViewportMode::MaterialPreview &&
           m_interactiveViewport.materialPreviewPipeline != VK_NULL_HANDLE &&
           m_interactiveViewport.materialPreviewDescSet != VK_NULL_HANDLE &&
           (m_externalMaterialBuffer || m_device->m_materialBuffer.buffer) &&
           m_interactiveViewport.materialPreviewFrameUniform.buffer &&
           m_interactiveViewport.postPipeline != VK_NULL_HANDLE &&
           m_interactiveViewport.hdrFramebuffer != VK_NULL_HANDLE;
}

void VulkanViewportBackend::syncRasterTemporalSettings() {
#ifdef RT_PLAYER
    if (m_taaEnabled != ::render_settings.realtime_taa) {
        m_taaEnabled = ::render_settings.realtime_taa;
        m_taaFrameIndex = 0;
        invalidateRasterFsrHistory();
    }
    m_taaTargetSamples = static_cast<uint32_t>(
        (std::max)(1, ::render_settings.realtime_taa_samples));
    m_rasterDepthOfField = ::render_settings.realtime_depth_of_field;

    // DONT_CARE still binds color output 4. Only an unused attachment
    // removes that export. The reverse transition needs a real motion target
    // before TAA or FSR can consume it. Compare the actual pass, since a
    // settings update may already have changed m_taaEnabled.
    if (m_interactiveViewport.hdrRenderPass != VK_NULL_HANDLE &&
        m_rasterPreviousClipStored != m_taaEnabled && m_device &&
        m_device->isInitialized() && !g_vulkan_device_lost) {
        RTPERF_FRAME_SCOPE("viewport.temporal_pass_rebuild");
        drainInteractiveViewportInFlight("temporal_pass_change");
        if (g_vulkan_device_lost) {
            return;
        }
        m_device->waitIdle();
        if (g_vulkan_device_lost) {
            return;
        }
        releaseRasterTargets(false, true);
        m_interactiveViewport = {};
        m_interactiveViewport.dirty = true;
        m_rtShadowCoveredLastFrame = false;
        m_rtShadowCascadesReplaced = 0;
        m_taaFrameIndex = 0;
        invalidateRasterFsrHistory();
    }
#endif
}

const char* VulkanViewportBackend::rasterFsrEligibilityReason() const {
    if (!m_device || !m_device->isInitialized()) {
        return "Vulkan viewport device is unavailable";
    }
    const auto tier = resolvePresentationTier(
        m_presentationTier, m_device->hasHardwareRT(), m_device->getCapabilities().supportsRayQuery);
    if (tier.active != RenderPresentationTier::HybridRayFusionRT) {
        return "Hybrid RayFusion RT is required";
    }
    if (::render_settings.upscale.mode == VulkanRT::UpscaleMode::Off) {
        return "upscale mode is off";
    }
#ifndef _WIN32
    return "AMD's FSR Vulkan runtime requires Windows";
#else
    if (!rasterHdrPassAvailable()) {
        return "Material/RayFusion HDR viewport is required";
    }
    if (!m_taaEnabled) {
        return "raster temporal anti-aliasing is disabled";
    }
    if (!m_rasterPreviousClipStored) {
        return "the HDR pass does not store the raster motion attachment";
    }
    if (m_camera.orthographic) {
        return "orthographic camera is unsupported";
    }
    return nullptr;
#endif
}

bool VulkanViewportBackend::prepareRasterFsr(const std::string& shaderDir, float jitter[2]) {
    const char* inactive = rasterFsrEligibilityReason();
    const bool wasActive = m_rasterFsr.active();
    m_rasterFsr.configure(::render_settings.upscale, inactive == nullptr);
    m_rasterFsr.setEligible(inactive == nullptr, inactive ? inactive : "");

    bool ready = false;
    if (!inactive && m_rasterFsr.prepareRaster(*m_device, m_interactiveViewport.hdrColorImage)) {
        if (!m_rasterFsrInputs && m_rasterFsrInputFailure.empty()) {
            auto inputs = std::make_shared<RasterFsrInputs>();
            const auto error = inputs->create(*m_device, shaderDir,
                m_interactiveViewport.depthImage, m_interactiveViewport.objectPreviousClipImage,
                m_interactiveViewport.waterReactiveImage,
                m_interactiveViewport.postSampler);
            if (error) {
                m_rasterFsrInputFailure = error;
                inputs->release(*m_device);
            } else {
                m_rasterFsrInputs = std::move(inputs);
            }
        }
        if (m_rasterFsrInputs) {
            ready = m_rasterFsr.jitter(m_rasterFrameCounter, jitter);
        } else {
            m_rasterFsr.setEligible(false, m_rasterFsrInputFailure.c_str());
        }
    }
    if (wasActive != ready || (ready && m_rasterFsr.needsReset())) {
        m_taaFrameIndex = 0;
        invalidateRasterFsrHistory();
        m_interactiveViewport.dirty = true;
        if (ready) {
            m_rasterFsr.acceptReset(m_rasterFrameCounter);
        }
    }

    // Scene extent for this frame. The caller reads the same value through
    // m_rasterFsr.renderWidth/Height; both come from the status just prepared.
    if (m_rasterFsrInputs) {
        auto& inputs = *m_rasterFsrInputs;
        const auto& hdr = m_interactiveViewport.hdrColorImage;
        const uint32_t sceneWidth = ready ? m_rasterFsr.renderWidth(hdr.width) : hdr.width;
        const uint32_t sceneHeight = ready ? m_rasterFsr.renderHeight(hdr.height) : hdr.height;
        if (sceneWidth != inputs.appliedWidth || sceneHeight != inputs.appliedHeight) {
            // Extent-sized consumers (transmission snapshot + its framebuffer,
            // cloud targets, reflection/screen-GI buffers) reallocate on the
            // first frame recorded at the new extent, some without their own
            // drain. Drain once here, before recording, so nothing in flight
            // still references what they destroy.
            drainInteractiveViewportInFlight();
            if (m_materialPreviewTransmission) {
                // The snapshot is sampled by normalized UV: it must hold exactly
                // the scene extent. Its copy/replay also use the scene extent.
                ensureMaterialPreviewTransmissionResources(sceneWidth, sceneHeight);
                // A recreated snapshot has a new load render pass; rebuild the
                // glass pipeline against it now rather than after the spec debounce.
                ensureMaterialPreviewGlassPipelines();
            }
            inputs.appliedWidth = sceneWidth;
            inputs.appliedHeight = sceneHeight;
            m_taaFrameIndex = 0;
            invalidateRasterFsrHistory();
            m_interactiveViewport.dirty = true;
            if (!inputs.loggedScale || sceneWidth != hdr.width) {
                inputs.loggedScale = true;
                SCENE_LOG_INFO("[RasterFSR] scene extent " + std::to_string(sceneWidth) + "x" +
                               std::to_string(sceneHeight) + " -> display " +
                               std::to_string(hdr.width) + "x" + std::to_string(hdr.height));
            }
        }
    }
    return ready;
}

bool VulkanViewportBackend::recordRasterFsr(VkCommandBuffer cmd, bool frameRing,
                                             const float jitter[2]) {
    auto& hdr = m_interactiveViewport.hdrColorImage;
    const auto& depth = m_interactiveViewport.depthImage;
    const auto& sourceMotion = m_interactiveViewport.objectPreviousClipImage;
    auto& inputs = *m_rasterFsrInputs;
    // Scene extent applied by prepareRasterFsr this frame. Captured before the
    // dispatch: a failed dispatch deactivates the status and renderWidth()
    // would then report the display extent for a render-size frame.
    const uint32_t sceneWidth = inputs.appliedWidth;
    const uint32_t sceneHeight = inputs.appliedHeight;
    const bool reduced = sceneWidth != hdr.width || sceneHeight != hdr.height;
    RasterFsrPush push{};
    rasterHistoryReprojection(push.reprojection);
    push.extent[0] = sceneWidth;
    push.extent[1] = sceneHeight;
    push.jitter[0] = jitter[0];
    push.jitter[1] = jitter[1];
    const double forwardDot =
        m_taaCurViewD[2][0] * m_taaPrevViewD[2][0] +
        m_taaCurViewD[2][1] * m_taaPrevViewD[2][1] +
        m_taaCurViewD[2][2] * m_taaPrevViewD[2][2];
    const bool cameraHistory =
        m_taaHasPrevViewProj && m_taaPrevDValid && forwardDot >= 0.7 &&
        m_taaPrevProjD[3][3] < 0.5 && m_rasterFsrGeometryGeneration == rasterHistoryGeneration();
    const bool objectHistory = m_faunaMotionActive || m_waterTemporalWritten ||
        (m_rasterUseGlobalInstBuffer &&
        (!m_rasterGlobalInstBuf || m_rasterGlobalInstBuf->hasMotion()));
    push.historyFlags = (cameraHistory ? 1u : 0u) | (objectHistory ? 2u : 0u) |
                        (m_waterTemporalWritten ? 4u : 0u);
    inputs.record(cmd, push, depth, sourceMotion);

    rasterImageBarrier(cmd, hdr.image, kColor, kGeneral, kGeneral,
                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT,
                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | kCompute, kCompute);
    const uint32_t slot = frameRing ? static_cast<uint32_t>(m_rasterFrameCounter % 2) : 0;
    const float fov = m_camera.fov > 1.0f ? m_camera.fov : 60.0f;
    const bool dispatched = m_rasterFsr.recordRaster(*m_device, cmd, slot, m_rasterFrameCounter,
                                   inputs.depth, inputs.motion, inputs.reactive, inputs.output,
                                   fov, kNear, kFar, cameraHistory);
    if (!dispatched) {
        // Re-run the normal path on the next frame (prepare drains and restores
        // the display extent). At native scale leave HDR unmodified so TAA
        // runs instead. At reduced scale HDR holds only a render-size corner:
        // TAA must not run on it, so stretch it to display size here.
        invalidateRasterFsrHistory();
        m_interactiveViewport.dirty = true;
        if (!reduced) {
            return false;
        }
        inputs.recordColorStretch(cmd, hdr, sceneWidth, sceneHeight);
    }

    rasterImageBarrier(cmd, inputs.output.image, kColor, kGeneral, kGeneral,
                       dispatched ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT,
                       dispatched ? kCompute : VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT);
    rasterImageBarrier(cmd, hdr.image, kColor, kGeneral, kGeneral,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                       VK_ACCESS_TRANSFER_WRITE_BIT,
                       kCompute | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkImageCopy copy{};
    copy.srcSubresource = {kColor, 0, 0, 1};
    copy.dstSubresource = copy.srcSubresource;
    copy.extent = {hdr.width, hdr.height, 1};
    vkCmdCopyImage(cmd, inputs.output.image, kGeneral, hdr.image, kGeneral, 1, &copy);
    if (reduced) {
        inputs.recordDepthUpscale(cmd, depth, sceneWidth, sceneHeight);
    }
    if (!dispatched) {
        return true;
    }
    m_rasterFsrGeometryGeneration = rasterHistoryGeneration();
    if (m_rasterFsrSamples < m_taaTargetSamples) {
        ++m_rasterFsrSamples;
    }
    return true;
}

void VulkanViewportBackend::destroyRasterFsr() {
    if (!m_device) {
        return;
    }
    if (m_rasterFsrInputs) {
        m_device->waitIdle();
    }
    m_rasterFsr.destroy(*m_device);
    if (m_rasterFsrInputs) {
        m_rasterFsrInputs->release(*m_device);
        m_rasterFsrInputs.reset();
    }
    m_rasterFsrInputFailure.clear();
    m_rasterFsrSamples = 0;
}

void VulkanViewportBackend::invalidateRasterFsrHistory() {
    m_rasterFsr.invalidate();
    m_rasterFsrSamples = 0;
    m_taaHasPrevViewProj = false;
    m_taaPrevDValid = false;
}

bool VulkanViewportBackend::rasterTaaPending() const {
    if (Game::TransientVfx::pending()) {
        return true;
    }
    if (m_viewportMode == ViewportMode::MaterialPreview && m_rasterFsr.active()) {
        return screenGiPending() || m_rasterFsrSamples < m_taaTargetSamples;
    }
    return VulkanBackendAdapter::rasterTaaPending();
}

void VulkanViewportBackend::advanceRasterTemporalCamera(const Matrix4x4& viewProjection) {
    m_taaPrevViewProj = viewProjection;
    m_taaHasPrevViewProj = true;
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            m_taaPrevViewD[row][col] = m_taaCurViewD[row][col];
            m_taaPrevProjD[row][col] = m_taaCurProjD[row][col];
        }
    }
    m_taaPrevDValid = true;
}

VulkanRT::UpscaleStats VulkanViewportBackend::rasterFsrStatus() const {
    std::lock_guard<std::recursive_mutex> lock(m_mutex);
    auto status = m_rasterFsr.status();
    status.input_provider = "raster";
    if (const char* inactive = rasterFsrEligibilityReason()) {
        status.active = false;
        status.inactive_reason = inactive;
    }
    if (!m_rasterFsrInputFailure.empty()) {
        status.available = false;
        status.reason = m_rasterFsrInputFailure;
    }
    return status;
}

} // namespace Backend
