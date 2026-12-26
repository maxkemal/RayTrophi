#include "Backend/VulkanBackend.h"
#include "Backend/VulkanMaterialTextureBinding.h"
#include "Backend/VulkanMaterialTextureStorage.h"
#include "Backend/TerrainRasterVulkan.h"
#include "Backend/VulkanViewportBackend.h"
#include "Viewport/MaterialPreviewProfile.h"
#include "Viewport/RasterGpuCull.h"
#include "Viewport/RasterInstanceUpload.h"
#include "Viewport/RasterViewportFrameRing.h"
#include "Viewport/RayFusionViewportPasses.h"
#include "Viewport/ViewportPipelineCache.h"
#include "Viewport/VisibilityRaster.h"
#include "globals.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_set>
#include <vector>

namespace VisibilityRaster {
namespace {
// Startup default only. Keep subsequent IPC and script requests effective.
bool startupVisibility() {
    const char* path = std::getenv("RAYTROPHI_RASTER_PATH");
    return !path || std::strcmp(path, "forward") != 0;
}

std::atomic<bool> g_requested{startupVisibility()};
std::atomic<bool> g_skipHidden{true};
State g_state;
} // namespace
void request(bool enabled) { g_requested.store(enabled); }
bool requested() { return g_requested.load(); }
void setSkipHidden(bool enabled) { g_skipHidden.store(enabled); }
bool skipHidden() { return g_skipHidden.load(); }
const State& state() {
    g_state.requested = g_requested.load();
    g_state.skipHidden = g_skipHidden.load();
    return g_state;
}
} // namespace VisibilityRaster

namespace Backend {
namespace {
constexpr uint32_t kMaxDraws = 4095u;          // 12 bits in the id, 0 = no surface
constexpr uint32_t kMaxInstances = 1u << 20u;  // 20 bits in the id
constexpr VkFormat kIdFormat = VK_FORMAT_R32G32_UINT;
constexpr uint32_t kPreviousValid = 1u, kIndexed = 2u, kIndirect = 4u;

// Mirror of VisDraw in shaders/visibility_fetch.glsl (std430).
struct DrawGPU {
    uint64_t position, normal, uv, material, index;
    uint64_t instances, previousInstances, previousPosition, command;
    uint32_t firstIndex;
    int32_t vertexOffset;
    uint32_t flags;
    uint32_t seenFrame;
    uint64_t seen;
};
static_assert(sizeof(DrawGPU) == 96);

bool readWords(const std::filesystem::path& path, std::vector<uint32_t>& words) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return false;
    const auto length = file.tellg();
    if (length <= 0 || static_cast<std::size_t>(length) % sizeof(uint32_t)) return false;
    words.resize(static_cast<std::size_t>(length) / sizeof(uint32_t));
    file.seekg(0);
    return static_cast<bool>(file.read(reinterpret_cast<char*>(words.data()),
                                       static_cast<std::streamsize>(length)));
}
} // namespace

struct VulkanViewportBackend::VisibilityRasterResources {
    struct Item {
        const RasterMeshBuffer* mesh;
        VkBuffer instances;
        VkDeviceSize instanceOffset;
        VkDeviceSize command;        // indirect draws
        uint32_t entry;              // draw table index
        uint32_t count, first;       // direct draws
        int32_t base;
        uint32_t instanceCount, firstInstance;
        bool indexed, indirect, cutout;
    };
    VkRenderPass idPass = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    VulkanRT::ImageHandle ids{};
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, RasterViewportFrameRing::kSlotCount> sets{};
    std::array<VulkanRT::BufferHandle, RasterViewportFrameRing::kSlotCount> tables{};
    std::array<DrawGPU*, RasterViewportFrameRing::kSlotCount> mapped{};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline idOpaque = VK_NULL_HANDLE;
    VkPipeline idCutout = VK_NULL_HANDLE;
    VkPipeline shade = VK_NULL_HANDLE;
    uint32_t shadeMask = 0, shadePages = 0;
    uint64_t shadeProfile = 0;
    bool failed = false;             // until the next full teardown
    PFN_vkGetBufferDeviceAddressKHR address = nullptr;
    uint32_t slot = 0;
    std::vector<Item> items;
    std::unordered_set<const RasterMeshBuffer*> owned;
    std::vector<uint8_t> feedbackMeshes;   // by cull mesh index, for the next cull
    uint32_t feedbackGeneration = 0;
    Vec3 feedbackEye{};
};

bool VulkanViewportBackend::visibilityOwns(const RasterMeshBuffer& mesh) const {
    return m_visibility && !m_visibility->owned.empty() && m_visibility->owned.count(&mesh) != 0u;
}
bool VulkanViewportBackend::visibilityActive() const {
    return m_visibility && !m_visibility->items.empty();
}

// Before the cull is recorded: which instances may be skipped, and how often they
// are checked. A moving eye uncovers things, so it checks more often; a jump
// draws everything again.
void VulkanViewportBackend::applyVisibilityFeedback() {
    if (!m_rasterGpuCull) return;
    if (!m_visibility || !VisibilityRaster::skipHidden()) {
        m_rasterGpuCull->setFeedback({}, 0, 0);
        return;
    }
    auto& s = *m_visibility;
    const float moved = (m_camera.origin - s.feedbackEye).length();
    s.feedbackEye = m_camera.origin;
    const uint32_t period = m_camera.orthographic || !(moved < 1.0f) ? 0u : moved > 0.002f ? 4u : 8u;
    m_rasterGpuCull->setFeedback(s.feedbackMeshes, s.feedbackGeneration, period);
}

// Callers have drained the viewport: the depth view the framebuffer points at is
// about to die (resize) or the whole device path is (keepPipeline = false).
void VulkanViewportBackend::destroyVisibilityRaster(bool targetsOnly) {
    if (!m_visibility || !m_device) return;
    auto& s = *m_visibility;
    VkDevice device = m_device->getDevice();
    s.items.clear();
    s.owned.clear();
    if (s.framebuffer) vkDestroyFramebuffer(device, s.framebuffer, nullptr);
    s.framebuffer = VK_NULL_HANDLE;
    if (s.ids.image) m_device->destroyImage(s.ids);
    s.ids = {};
    if (targetsOnly) return;
    for (VkPipeline pipeline : {s.idOpaque, s.idCutout, s.shade}) {
        if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
    }
    if (s.layout) vkDestroyPipelineLayout(device, s.layout, nullptr);
    if (s.pool) vkDestroyDescriptorPool(device, s.pool, nullptr);
    if (s.setLayout) vkDestroyDescriptorSetLayout(device, s.setLayout, nullptr);
    if (s.sampler) vkDestroySampler(device, s.sampler, nullptr);
    if (s.idPass) vkDestroyRenderPass(device, s.idPass, nullptr);
    for (auto& table : s.tables) {
        if (table.buffer) {
            m_device->unmapBuffer(table);
            m_device->destroyBuffer(table);
        }
    }
    m_visibility.reset();
}

bool VulkanViewportBackend::ensureVisibilityRaster(const std::string& shaderDir, uint32_t width,
                                                   uint32_t height, std::string& reason) {
    auto& iv = m_interactiveViewport;
    const auto& caps = m_device->getCapabilities();
    if (!caps.supportsBufferDeviceAddress) { reason = "buffer device address unsupported"; return false; }
    if (!iv.materialPreviewDescLayout || !iv.hdrRenderPass || !iv.hdrRenderPassLoad ||
        !iv.depthImage.view) { reason = "material viewport not ready"; return false; }
    if (!m_visibility) m_visibility = std::make_shared<VisibilityRasterResources>();
    auto& s = *m_visibility;
    if (s.failed) { reason = "setup failed, see log"; return false; }
    VkDevice device = m_device->getDevice();
    auto fail = [&](const char* what) {
        s.failed = true;
        reason = what;
        SCENE_LOG_WARN(std::string("[Visibility] ") + what + "; the forward path stays in use.");
        return false;
    };

    if (!s.idPass) {
        s.address = reinterpret_cast<PFN_vkGetBufferDeviceAddressKHR>(
            vkGetDeviceProcAddr(device, "vkGetBufferDeviceAddressKHR"));
        if (!s.address) s.address = reinterpret_cast<PFN_vkGetBufferDeviceAddressKHR>(
            vkGetDeviceProcAddr(device, "vkGetBufferDeviceAddress"));
        if (!s.address) return fail("vkGetBufferDeviceAddress missing");

        VkAttachmentDescription attachments[2]{};
        attachments[0].format = kIdFormat;
        attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        attachments[1] = attachments[0];
        attachments[1].format = VK_FORMAT_D32_SFLOAT;
        attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;  // forward prepass depth
        attachments[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        const VkAttachmentReference color{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        const VkAttachmentReference depth{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &color;
        subpass.pDepthStencilAttachment = &depth;
        const VkPipelineStageFlags tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        const VkAccessFlags depthAccess = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        deps[0].srcStageMask = tests | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[0].srcAccessMask = depthAccess | VK_ACCESS_SHADER_READ_BIT;
        deps[0].dstStageMask = tests | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[0].dstAccessMask = depthAccess | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask = tests | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[1].srcAccessMask = depthAccess | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[1].dstStageMask = tests | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        deps[1].dstAccessMask = depthAccess | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        pass.attachmentCount = 2;
        pass.pAttachments = attachments;
        pass.subpassCount = 1;
        pass.pSubpasses = &subpass;
        pass.dependencyCount = 2;
        pass.pDependencies = deps;
        if (vkCreateRenderPass(device, &pass, nullptr, &s.idPass) != VK_SUCCESS)
            return fail("id render pass creation failed");
    }
    if (!s.setLayout) {
        VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(device, &sampler, nullptr, &s.sampler) != VK_SUCCESS)
            return fail("sampler creation failed");
        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set.bindingCount = 2;
        set.pBindings = bindings;
        const uint32_t slots = static_cast<uint32_t>(s.sets.size());
        const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, slots},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, slots}};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = slots;
        pool.poolSizeCount = 2;
        pool.pPoolSizes = sizes;
        if (vkCreateDescriptorSetLayout(device, &set, nullptr, &s.setLayout) != VK_SUCCESS ||
            vkCreateDescriptorPool(device, &pool, nullptr, &s.pool) != VK_SUCCESS)
            return fail("descriptor setup failed");
        for (uint32_t i = 0; i < slots; ++i) {
            VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            alloc.descriptorPool = s.pool;
            alloc.descriptorSetCount = 1;
            alloc.pSetLayouts = &s.setLayout;
            VulkanRT::BufferCreateInfo info{};
            info.size = sizeof(DrawGPU) * kMaxDraws;
            info.usage = VulkanRT::BufferUsage::STORAGE;
            info.location = VulkanRT::MemoryLocation::CPU_TO_GPU;
            s.tables[i] = m_device->createBuffer(info);
            s.mapped[i] = s.tables[i].buffer
                ? static_cast<DrawGPU*>(m_device->mapBuffer(s.tables[i])) : nullptr;
            if (!s.mapped[i] || vkAllocateDescriptorSets(device, &alloc, &s.sets[i]) != VK_SUCCESS)
                return fail("draw table creation failed");
            const VkDescriptorBufferInfo table{s.tables[i].buffer, 0, VK_WHOLE_SIZE};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = s.sets[i];
            write.dstBinding = 1;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &table;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        }
        VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                                 sizeof(RayFusionDrawPush)};
        const VkDescriptorSetLayout layouts[2] = {iv.materialPreviewDescLayout, s.setLayout};
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.setLayoutCount = 2;
        layout.pSetLayouts = layouts;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &push;
        if (vkCreatePipelineLayout(device, &layout, nullptr, &s.layout) != VK_SUCCESS)
            return fail("pipeline layout creation failed");
    }
    if (!s.framebuffer || s.ids.width != width || s.ids.height != height) {
        if (s.framebuffer) {
            drainInteractiveViewportInFlight("visibility_resize");
            destroyVisibilityRaster(true);
        }
        s.ids = m_device->createImage2D(width, height, kIdFormat,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        if (!s.ids.view) return fail("id image creation failed");
        const VkImageView views[2] = {s.ids.view, iv.depthImage.view};
        VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fb.renderPass = s.idPass;
        fb.attachmentCount = 2;
        fb.pAttachments = views;
        fb.width = width;
        fb.height = height;
        fb.layers = 1;
        if (vkCreateFramebuffer(device, &fb, nullptr, &s.framebuffer) != VK_SUCCESS)
            return fail("id framebuffer creation failed");
        const VkDescriptorImageInfo image{s.sampler, s.ids.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        for (VkDescriptorSet set : s.sets) {
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = set;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            write.pImageInfo = &image;
            vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
        }
    }

    const uint64_t profile = MaterialPreviewProfile::currentKey();
    const uint32_t mask = m_mpSpecMask & ~kMpSpecGlass;
    const bool shadeCurrent = s.shade && s.shadeMask == mask && s.shadePages == m_mpSpecTexPages &&
                              s.shadeProfile == profile;
    if (s.idOpaque && s.idCutout && shadeCurrent) return true;

    const auto started = std::chrono::steady_clock::now();
    const std::filesystem::path dir(shaderDir);
    auto module = [&](const std::string& name) {
        std::vector<uint32_t> words;
        VkShaderModule out = VK_NULL_HANDLE;
        if (!readWords(dir / name, words)) return out;
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = words.size() * sizeof(uint32_t);
        ci.pCode = words.data();
        if (vkCreateShaderModule(device, &ci, nullptr, &out) != VK_SUCCESS) return VkShaderModule(VK_NULL_HANDLE);
        return out;
    };
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.lineWidth = 1.0f;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    const VkDynamicState dynamics[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamics;
    VkPipelineColorBlendAttachmentState writes[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        writes[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
        if (i < 3) writes[i].colorWriteMask |= VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.pAttachments = writes;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineVertexInputStateCreateInfo input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineShaderStageCreateInfo stages[2]{};
    for (auto& stage : stages) {
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.pName = "main";
    }
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &samples;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = s.layout;
    auto build = [&](const std::string& vert, const std::string& frag, VkPipeline& out) {
        stages[0].module = module(vert);
        stages[1].module = module(frag);
        VkResult result = VK_ERROR_INITIALIZATION_FAILED;
        if (stages[0].module && stages[1].module) {
            result = vkCreateGraphicsPipelines(device, currentViewportPipelineCache(device), 1,
                                               &info, nullptr, &out);
        }
        for (auto& stage : stages) if (stage.module) vkDestroyShaderModule(device, stage.module, nullptr);
        if (result != VK_SUCCESS) out = VK_NULL_HANDLE;
        else markViewportPipelineCacheDirty(device);
        return result == VK_SUCCESS;
    };

    if (!s.idOpaque || !s.idCutout) {
        // Locations follow material_preview.vert; bindings here: 0 position,
        // 1 material id, 2 instance matrix, 3 uv.
        const VkVertexInputBindingDescription bindings[4] = {
            {0, 12, VK_VERTEX_INPUT_RATE_VERTEX}, {1, 4, VK_VERTEX_INPUT_RATE_VERTEX},
            {2, 64, VK_VERTEX_INPUT_RATE_INSTANCE}, {3, 8, VK_VERTEX_INPUT_RATE_VERTEX}};
        const VkVertexInputAttributeDescription attributes[7] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0}, {2, 1, VK_FORMAT_R32_UINT, 0},
            {3, 2, VK_FORMAT_R32G32B32A32_SFLOAT, 0}, {4, 2, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
            {5, 2, VK_FORMAT_R32G32B32A32_SFLOAT, 32}, {6, 2, VK_FORMAT_R32G32B32A32_SFLOAT, 48},
            {7, 3, VK_FORMAT_R32G32_SFLOAT, 0}};
        input.vertexBindingDescriptionCount = 4;
        input.pVertexBindingDescriptions = bindings;
        input.vertexAttributeDescriptionCount = 7;
        input.pVertexAttributeDescriptions = attributes;
        depth.depthTestEnable = depth.depthWriteEnable = VK_TRUE;
        depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        writes[0].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
        blend.attachmentCount = 1;
        info.renderPass = s.idPass;
        if (!build("visibility_id.spv", "visibility_id_frag.spv", s.idOpaque) ||
            !build("visibility_id.spv",
                   MaterialTextureBinding::shaderName(*m_device, "visibility_id_cutout_frag.spv"),
                   s.idCutout))
            return fail("id pipelines unavailable");
    }
    if (!shadeCurrent) {
        if (s.shade) {
            drainInteractiveViewportInFlight("visibility_variant");
            vkDestroyPipeline(device, s.shade, nullptr);
            s.shade = VK_NULL_HANDLE;
        }
        MaterialPreviewSpecStorage spec{};
        fillMaterialPreviewSpec(mask, spec, m_mpSpecTexPages);
        stages[1].pSpecializationInfo = &spec.info;
        input = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        depth.depthTestEnable = depth.depthWriteEnable = VK_FALSE;
        writes[0].colorWriteMask |= VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        blend.attachmentCount = 4;
        info.renderPass = iv.hdrRenderPass;
        if (!build("visibility_resolve.spv",
                   MaterialTextureBinding::shaderName(*m_device, "visibility_resolve_frag.spv"), s.shade))
            return fail("shading pipeline unavailable");
        s.shadeMask = mask;
        s.shadePages = m_mpSpecTexPages;
        s.shadeProfile = profile;
        saveViewportPipelineCache(device);
    }
    VisibilityRaster::g_state.buildMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    SCENE_LOG_INFO("[Visibility] pipelines ready in " +
                   std::to_string(static_cast<int>(VisibilityRaster::g_state.buildMs)) + " ms");
    return true;
}

// Decides, before the prepass, which meshes this frame draws through ids. The
// forward loop skips exactly the meshes listed here, in both of its passes.
void VulkanViewportBackend::prepareVisibilityRaster(const std::string& shaderDir,
                                                    const Matrix4x4& viewProjUnjittered,
                                                    uint32_t width, uint32_t height, uint32_t slot,
                                                    bool usingFrameRing, bool eligible,
                                                    uint64_t& terrainTriangles) {
    auto& status = VisibilityRaster::g_state;
    if (m_visibility) {
        m_visibility->items.clear();
        m_visibility->owned.clear();
        m_visibility->feedbackMeshes.clear();
    }
    status.active = false;
    status.meshes = status.draws = status.cutoutMeshes = status.forwardMeshes = 0;
    if (!VisibilityRaster::requested()) { status.reason = "not requested"; return; }
    if (!eligible) { status.reason = "needs the material viewport with its depth prepass on a desktop GPU"; return; }
    if (!ensureVisibilityRaster(shaderDir, width, height, status.reason)) return;
    auto& s = *m_visibility;
    s.slot = slot < s.sets.size() ? slot : 0u;
    DrawGPU* table = s.mapped[s.slot];
    VkDevice device = m_device->getDevice();
    auto addressOf = [&](void* buffer) -> uint64_t {
        if (!buffer) return 0;
        VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        info.buffer = static_cast<VkBuffer>(buffer);
        return s.address(device, &info);
    };
    const bool cull = m_rasterGpuCullActive && m_rasterGpuCull;
    void* cullInstances = cull ? m_rasterGpuCull->compactedInstanceBuffer() : nullptr;
    const uint64_t cullInstancesAt = addressOf(cullInstances);
    const uint64_t cullPreviousAt = cull ? addressOf(m_rasterGpuCull->compactedPreviousBuffer()) : 0;
    const uint64_t commandsAt = cull ? addressOf(m_rasterGpuCull->commandBuffer()) : 0;
    const bool global = m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf;
    void* globalInstances = global ? static_cast<void*>(m_rasterGlobalInstBuf->vkBuffer()) : nullptr;
    const uint64_t globalAt = addressOf(globalInstances);
    const uint64_t globalPreviousAt = global
        ? addressOf(static_cast<void*>(m_rasterGlobalInstBuf->previousBuffer())) : 0;
    const bool previousValid = global && m_rasterGlobalInstBuf->previousValid();
    const auto terrainOptions = TerrainRaster::settings();
    const uint64_t seenAt = cull ? addressOf(m_rasterGpuCull->seenBuffer()) : 0;
    const uint32_t seenFrame = cull ? m_rasterGpuCull->feedbackFrame() : 0;

    uint32_t used = 0;
    for (const auto& [key, mesh] : m_rasterMeshes) {
        if (!mesh.matIdBuffer.buffer || !mesh.uvBuffer.buffer || !mesh.vertexBuffer.buffer ||
            mesh.vertexCount == 0u) continue;
        const bool tiled = TerrainRaster::active(mesh, m_rasterInstances, terrainOptions);
        const bool cullDriven = !tiled && cull && mesh.cullDrawSlot != UINT32_MAX;
        if (!cullDriven && mesh.instanceCount == 0u) continue;
        ++status.forwardMeshes;
        if (materialPreviewMeshNeedsTransmission(mesh) || !m_interactiveViewport.materialPreviewCoveredPipeline ||
            materialPreviewShadingPipeline(mesh, true) != m_interactiveViewport.materialPreviewCoveredPipeline)
            continue;
        if (cullDriven && mesh.scatterCut.drawable() &&
            m_rasterGpuCull->regionDraw(mesh.cullMeshIndex, mesh.cullDrawSlot)) continue;

        const auto& normals = mesh.normalBuffer.buffer ? mesh.normalBuffer : mesh.vertexBuffer;
        const auto& previousPosition =
            m_rasterSkinnedMotionVariant && usingFrameRing && mesh.previousSkinPositionReady
                ? mesh.previousSkinPositionBuffer : mesh.vertexBuffer;
        const bool indexed = mesh.indexBuffer.buffer && mesh.indexCount > 0u;
        VisibilityRasterResources::Item item{};
        item.mesh = &mesh;
        item.indexed = indexed;
        item.indirect = cullDriven;
        DrawGPU draw{};
        draw.position = mesh.vertexBuffer.deviceAddress;
        draw.normal = normals.deviceAddress;
        draw.uv = mesh.uvBuffer.deviceAddress;
        draw.material = mesh.matIdBuffer.deviceAddress;
        draw.index = indexed ? mesh.indexBuffer.deviceAddress : 0;
        draw.previousPosition = previousPosition.deviceAddress;
        draw.flags = (previousValid ? kPreviousValid : 0u) | (indexed ? kIndexed : 0u) |
                     (cullDriven ? kIndirect : 0u);
        if (cullDriven) {
            item.instances = static_cast<VkBuffer>(cullInstances);
            item.instanceOffset = static_cast<VkDeviceSize>(mesh.cullOutBase) * 64ull;
            draw.instances = cullInstancesAt + item.instanceOffset;
            draw.previousInstances = cullPreviousAt + item.instanceOffset;
            draw.seen = seenAt;
            draw.seenFrame = seenFrame;
        } else {
            item.firstInstance = global ? mesh.firstInstance : 0u;
            item.instanceCount = mesh.instanceCount;
            const uint64_t skip = static_cast<uint64_t>(item.firstInstance) * 64ull;
            item.instances = global ? static_cast<VkBuffer>(globalInstances) : mesh.instanceBuffer.buffer;
            draw.instances = (global ? globalAt : mesh.instanceBuffer.deviceAddress) + skip;
            draw.previousInstances = global ? globalPreviousAt + skip : draw.instances;
        }
        if (!item.instances || !draw.position || !draw.normal || !draw.uv || !draw.material ||
            !draw.previousPosition || !draw.instances || !draw.previousInstances ||
            (indexed && !draw.index) || (cullDriven && !commandsAt) ||
            item.instanceCount >= kMaxInstances) continue;

        // Plant cards and authored cutouts need the alpha test; the rest can
        // reject hidden fragments before the id shader runs.
        const uint32_t bound = m_interactiveViewport.materialPreviewBoundMaterialCount;
        for (uint32_t encoded : mesh.materialUsage.ids(mesh.cpuMatIds)) {
            const auto& material = m_cachedGpuMaterials[(std::min)(encoded & 0x7fffffffu, bound - 1u)];
            if ((encoded & 0xe0000000u) != 0u || material.opacity_tex != 0u ||
                !(material.opacity >= 0.999f) ||
                (material.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) != 0u) {
                item.cutout = true;
                break;
            }
        }

        const size_t firstItem = s.items.size();
        const uint32_t firstEntry = used;
        bool fits = true;
        auto add = [&] {
            if (used >= kMaxDraws) { fits = false; return; }
            item.entry = used;
            draw.firstIndex = item.first;
            draw.vertexOffset = item.base;
            draw.command = cullDriven ? commandsAt + item.command : 0;
            table[used++] = draw;
            s.items.push_back(item);
        };
        uint64_t triangles = 0;
        if (tiled) {
            triangles = TerrainRaster::submit(mesh, m_rasterInstances, viewProjUnjittered, width, height,
                0, terrainOptions, [&](const TerrainRaster::Range& range, int base) {
                    item.first = range.first;
                    item.count = range.count;
                    item.base = base;
                    item.instanceCount = 1u;
                    add();
                }).triangles;
        } else if (cullDriven) {
            uint64_t offset = RasterGpuCull::commandOffset(mesh.cullDrawSlot);
            uint32_t count = 1;
            if (indexed && mesh.isScatterProxy) {
                m_rasterGpuCull->bandDraw(mesh.cullDrawSlot, offset, count);
            }
            for (uint32_t i = 0; i < count; ++i) {
                item.command = offset + static_cast<uint64_t>(i) * RasterGpuCull::kCommandStride;
                add();
            }
        } else {
            item.count = indexed ? mesh.indexCount : mesh.vertexCount;
            add();
        }
        if (!fits) {  // table full: this mesh stays forward, whole
            s.items.resize(firstItem);
            used = firstEntry;
            continue;
        }
        if (used == firstEntry) continue;  // every terrain tile culled: forward draws nothing too
        terrainTriangles += triangles;
        s.owned.insert(&mesh);
        --status.forwardMeshes;
        ++status.meshes;
        status.cutoutMeshes += item.cutout ? 1u : 0u;
    }
    // Feedback needs every level of a source in the id buffer: a level drawn
    // forward never stamps its instances. Simulation pools stay out.
    if (cull) {
        s.feedbackGeneration = m_rasterGpuCull->layoutGeneration();
        const auto inIds = [&](const std::string& key) {
            if (key.empty()) return true;
            const auto level = m_rasterMeshes.find(key);
            return level == m_rasterMeshes.end() || s.owned.count(&level->second) != 0u;
        };
        for (const auto& [key, mesh] : m_rasterMeshes) {
            if (mesh.cullMeshIndex == UINT32_MAX || !mesh.isScatterGroup || mesh.isScatterProxy ||
                mesh.scatterLodExempt || !s.owned.count(&mesh) || !inIds(mesh.proxyMeshKey) ||
                !inIds(mesh.lodMeshKeys[0]) || !inIds(mesh.lodMeshKeys[1])) continue;
            if (mesh.cullMeshIndex >= s.feedbackMeshes.size())
                s.feedbackMeshes.resize(mesh.cullMeshIndex + 1u, 0u);
            s.feedbackMeshes[mesh.cullMeshIndex] = 1u;
        }
    }
    std::stable_partition(s.items.begin(), s.items.end(),
                          [](const VisibilityRasterResources::Item& item) { return !item.cutout; });
    status.draws = used;
    status.active = !s.items.empty();
    status.reason = status.active ? "" : "no covered mesh in the scene";
}

// Outside any render pass, after the forward prepass wrote its depth.
void VulkanViewportBackend::recordVisibilityIds(VkCommandBuffer cmd, const RayFusionDrawPush& base) {
    auto& s = *m_visibility;
    // The shading pass reads the cull output, plant springs and skinned vertices
    // in the fragment stage; their own barriers only name the vertex stages.
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;  // seen[]
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    VkClearValue clears[2]{};
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = s.idPass;
    begin.framebuffer = s.framebuffer;
    begin.renderArea.extent = {s.ids.width, s.ids.height};
    begin.clearValueCount = 2;
    begin.pClearValues = clears;
    vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.layout, 0, 1,
                            &m_interactiveViewport.materialPreviewDescSet, 0, nullptr);
    RayFusionDrawPush push = base;
    push.materialMeta[1] |= 1u << 30u;  // camera prepass rules in the cutout shader
    const VkBuffer commands = m_rasterGpuCull
        ? static_cast<VkBuffer>(m_rasterGpuCull->commandBuffer()) : VK_NULL_HANDLE;
    VkPipeline bound = VK_NULL_HANDLE;
    const RasterMeshBuffer* boundMesh = nullptr;
    for (const auto& item : s.items) {
        const VkPipeline pipeline = item.cutout ? s.idCutout : s.idOpaque;
        if (pipeline != bound) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            bound = pipeline;
        }
        if (item.mesh != boundMesh) {
            const VkBuffer buffers[4] = {item.mesh->vertexBuffer.buffer, item.mesh->matIdBuffer.buffer,
                                         item.instances, item.mesh->uvBuffer.buffer};
            const VkDeviceSize offsets[4] = {0, 0, item.instanceOffset, 0};
            vkCmdBindVertexBuffers(cmd, 0, 4, buffers, offsets);
            if (item.indexed) {
                vkCmdBindIndexBuffer(cmd, item.mesh->indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
            }
            boundMesh = item.mesh;
        }
        push.materialMeta[2] = item.entry + 1u;
        push.materialMeta[3] = item.firstInstance;
        vkCmdPushConstants(cmd, s.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(push), &push);
        if (item.indirect && item.indexed) {
            vkCmdDrawIndexedIndirect(cmd, commands, item.command, 1, RasterGpuCull::kCommandStride);
        } else if (item.indirect) {
            vkCmdDrawIndirect(cmd, commands, item.command, 1, RasterGpuCull::kCommandStride);
        } else if (item.indexed) {
            vkCmdDrawIndexed(cmd, item.count, item.instanceCount, item.first, item.base, item.firstInstance);
        } else {
            vkCmdDraw(cmd, item.count, item.instanceCount, 0, item.firstInstance);
        }
    }
    vkCmdEndRenderPass(cmd);
}

// Inside the resumed HDR pass, before the forward meshes draw over it.
void VulkanViewportBackend::recordVisibilityShading(VkCommandBuffer cmd, const RayFusionDrawPush& base) {
    auto& s = *m_visibility;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.shade);
    const VkDescriptorSet sets[2] = {m_interactiveViewport.materialPreviewDescSet, s.sets[s.slot]};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.layout, 0, 2, sets, 0, nullptr);
    vkCmdPushConstants(cmd, s.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0, sizeof(base), &base);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}
} // namespace Backend
