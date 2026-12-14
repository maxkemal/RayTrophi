#include "Viewport/MeshletVisibilityBuffer.h"

#include "Backend/VulkanBackend.h"
#include "Viewport/MeshletMegaBuffer.h"
#include "Viewport/ViewportPipelineCache.h"
#include "scene_data.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <vector>

namespace Backend {

namespace {

constexpr uint32_t kVisStatsCount = 4u;

struct VisDrawPush {
    float viewProj[16];
};

struct VisResolvePush {
    float    viewProj[16];
    float    cameraPos[4]; // xyz = camPos, w = mode
    uint32_t dims[4];      // x = w, y = h, z = meshletCount, w = 0
};

std::vector<uint32_t> loadVisSpv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return {};
    const std::streamsize sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return {};
    f.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(sz / 4));
    if (!f.read(reinterpret_cast<char*>(words.data()), sz)) return {};
    return words;
}

} // namespace

struct MeshletVisibilityBuffer::Impl {
    VulkanRT::VulkanDevice* device = nullptr;
    VisBufferMode mode = VisBufferMode::Off;
    bool activeLastFrame = false;

    uint32_t width = 0u;
    uint32_t height = 0u;
    VkFormat depthFormat = VK_FORMAT_D32_SFLOAT;
    VkImageView boundDepthView = VK_NULL_HANDLE;

    VulkanRT::ImageHandle visImage{};
    VkRenderPass renderPass = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;

    VkDescriptorSetLayout visDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool visDescPool = VK_NULL_HANDLE;
    VkDescriptorSet visDescSet = VK_NULL_HANDLE;
    VkPipelineLayout visPipeLayout = VK_NULL_HANDLE;
    VkPipeline visPipeline = VK_NULL_HANDLE;

    VkDescriptorSetLayout resolveDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool resolveDescPool = VK_NULL_HANDLE;
    VkDescriptorSet resolveDescSet = VK_NULL_HANDLE;
    VkPipelineLayout resolvePipeLayout = VK_NULL_HANDLE;
    VkPipeline resolvePipeline = VK_NULL_HANDLE;

    VulkanRT::BufferHandle statsBuf{};
    VulkanRT::BufferHandle readbackBuf{};
    void* readbackMapped = nullptr;

    void destroyTargets() {
        if (!device) return;
        VkDevice vk = device->getDevice();
        if (vk != VK_NULL_HANDLE && framebuffer != VK_NULL_HANDLE) {
            vkDestroyFramebuffer(vk, framebuffer, nullptr);
            framebuffer = VK_NULL_HANDLE;
        }
        if (visImage.image) {
            device->destroyImage(visImage);
            visImage = {};
        }
        width = 0u;
        height = 0u;
        boundDepthView = VK_NULL_HANDLE;
    }
};

MeshletVisibilityBuffer::MeshletVisibilityBuffer() : impl_(std::make_unique<Impl>()) {}
MeshletVisibilityBuffer::~MeshletVisibilityBuffer() { destroy(); }

void MeshletVisibilityBuffer::setMode(VisBufferMode mode) {
    impl_->mode = mode;
    if (mode == VisBufferMode::Off) {
        impl_->activeLastFrame = false;
    }
}

VisBufferMode MeshletVisibilityBuffer::mode() const {
    return impl_->mode;
}

bool MeshletVisibilityBuffer::isEnabled() const {
    return impl_->mode != VisBufferMode::Off;
}

void MeshletVisibilityBuffer::noteInactive() {
    impl_->activeLastFrame = false;
}

VisBufferMode MeshletVisibilityBuffer::parseMode(const std::string& name, bool* ok) {
    std::string lower = name;
    for (char& c : lower) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (ok) *ok = true;
    if (lower == "off" || lower == "none" || lower == "0" || lower == "false") {
        return VisBufferMode::Off;
    }
    if (lower == "shaded" || lower == "resolve" || lower == "on" || lower == "1" || lower == "true") {
        return VisBufferMode::Shaded;
    }
    if (lower == "meshlets" || lower == "meshlet" || lower == "clusters" || lower == "2") {
        return VisBufferMode::Meshlets;
    }
    if (lower == "triangles" || lower == "triangle" || lower == "tris" || lower == "3") {
        return VisBufferMode::Triangles;
    }
    if (lower == "lod" || lower == "4") {
        return VisBufferMode::Lod;
    }
    if (ok) *ok = false;
    return VisBufferMode::Off;
}

std::string MeshletVisibilityBuffer::modeName(VisBufferMode mode) {
    switch (mode) {
    case VisBufferMode::Shaded:    return "shaded";
    case VisBufferMode::Meshlets:  return "meshlets";
    case VisBufferMode::Triangles: return "triangles";
    case VisBufferMode::Lod:       return "lod";
    case VisBufferMode::Off:
    default:                       return "off";
    }
}

bool MeshletVisibilityBuffer::ensure(VulkanRT::VulkanDevice& device,
                                     const std::string& shaderDir,
                                     uint32_t width,
                                     uint32_t height,
                                     uint32_t depthVkFormat,
                                     void* depthImageView) {
    if (width == 0u || height == 0u || !depthImageView) return false;
    if (impl_->device && impl_->device != &device) {
        destroy();
    }
    impl_->device = &device;
    VkDevice vk = device.getDevice();
    if (vk == VK_NULL_HANDLE) return false;

    const VkFormat dFmt = depthVkFormat != 0u
                              ? static_cast<VkFormat>(depthVkFormat)
                              : VK_FORMAT_D32_SFLOAT;
    const VkImageView depthView = static_cast<VkImageView>(depthImageView);

    if (impl_->renderPass != VK_NULL_HANDLE && impl_->depthFormat != dFmt) {
        destroy();
        impl_->device = &device;
    }
    impl_->depthFormat = dFmt;

    // 1. Create render pass & pipelines once.
    if (impl_->renderPass == VK_NULL_HANDLE) {
        VkAttachmentDescription atts[2]{};
        atts[0].format = VK_FORMAT_R32G32_UINT;
        atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[0].finalLayout = VK_IMAGE_LAYOUT_GENERAL;

        atts[1].format = dFmt;
        atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorRef;
        subpass.pDepthStencilAttachment = &depthRef;

        VkSubpassDependency dep{};
        dep.srcSubpass = 0;
        dep.dstSubpass = VK_SUBPASS_EXTERNAL;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpci.attachmentCount = 2;
        rpci.pAttachments = atts;
        rpci.subpassCount = 1;
        rpci.pSubpasses = &subpass;
        rpci.dependencyCount = 1;
        rpci.pDependencies = &dep;
        if (vkCreateRenderPass(vk, &rpci, nullptr, &impl_->renderPass) != VK_SUCCESS) {
            destroy();
            return false;
        }
    }

    if (impl_->visPipeline == VK_NULL_HANDLE) {
        const std::vector<uint32_t> vertSpv = loadVisSpv(shaderDir + "/meshlet_vis.spv");
        const std::vector<uint32_t> fragSpv = loadVisSpv(shaderDir + "/meshlet_vis_frag.spv");
        if (vertSpv.empty() || fragSpv.empty()) {
            SCENE_LOG_WARN("[MeshletVisibilityBuffer] meshlet_vis*.spv okunamadi: " + shaderDir);
            destroy();
            return false;
        }

        VkDescriptorSetLayoutBinding vb[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            vb[i].binding = i;
            vb[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            vb[i].descriptorCount = 1;
            vb[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
        }
        VkDescriptorSetLayoutCreateInfo vdli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        vdli.bindingCount = 2;
        vdli.pBindings = vb;
        if (vkCreateDescriptorSetLayout(vk, &vdli, nullptr, &impl_->visDescLayout) != VK_SUCCESS) {
            destroy();
            return false;
        }

        VkDescriptorPoolSize vps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        VkDescriptorPoolCreateInfo vdpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        vdpi.poolSizeCount = 1;
        vdpi.pPoolSizes = &vps;
        vdpi.maxSets = 1;
        if (vkCreateDescriptorPool(vk, &vdpi, nullptr, &impl_->visDescPool) != VK_SUCCESS) {
            destroy();
            return false;
        }
        VkDescriptorSetAllocateInfo vdsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        vdsai.descriptorPool = impl_->visDescPool;
        vdsai.descriptorSetCount = 1;
        vdsai.pSetLayouts = &impl_->visDescLayout;
        if (vkAllocateDescriptorSets(vk, &vdsai, &impl_->visDescSet) != VK_SUCCESS) {
            destroy();
            return false;
        }

        VkPushConstantRange vpcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(VisDrawPush)};
        VkPipelineLayoutCreateInfo vpli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        vpli.setLayoutCount = 1;
        vpli.pSetLayouts = &impl_->visDescLayout;
        vpli.pushConstantRangeCount = 1;
        vpli.pPushConstantRanges = &vpcr;
        if (vkCreatePipelineLayout(vk, &vpli, nullptr, &impl_->visPipeLayout) != VK_SUCCESS) {
            destroy();
            return false;
        }

        auto makeMod = [&](const std::vector<uint32_t>& code) {
            VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smi.codeSize = code.size() * sizeof(uint32_t);
            smi.pCode = code.data();
            VkShaderModule m = VK_NULL_HANDLE;
            vkCreateShaderModule(vk, &smi, nullptr, &m);
            return m;
        };
        VkShaderModule vm = makeMod(vertSpv);
        VkShaderModule fm = makeMod(fragSpv);
        if (!vm || !fm) {
            if (vm) vkDestroyShaderModule(vk, vm, nullptr);
            if (fm) vkDestroyShaderModule(vk, fm, nullptr);
            destroy();
            return false;
        }

        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vm;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fm;
        stages[1].pName = "main";

        VkVertexInputBindingDescription vbind{0, 12, VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription vattr{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &vbind;
        vi.vertexAttributeDescriptionCount = 1;
        vi.pVertexAttributeDescriptions = &vattr;

        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = 1;
        vp.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;

        VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dyn.dynamicStateCount = 2;
        dyn.pDynamicStates = dynStates;

        VkGraphicsPipelineCreateInfo gpi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpi.stageCount = 2;
        gpi.pStages = stages;
        gpi.pVertexInputState = &vi;
        gpi.pInputAssemblyState = &ia;
        gpi.pViewportState = &vp;
        gpi.pRasterizationState = &rs;
        gpi.pMultisampleState = &ms;
        gpi.pDepthStencilState = &ds;
        gpi.pColorBlendState = &cb;
        gpi.pDynamicState = &dyn;
        gpi.layout = impl_->visPipeLayout;
        gpi.renderPass = impl_->renderPass;
        gpi.subpass = 0;

        const VkResult gr = vkCreateGraphicsPipelines(
            vk, Backend::currentViewportPipelineCache(vk), 1, &gpi, nullptr, &impl_->visPipeline);
        if (gr == VK_SUCCESS) Backend::markViewportPipelineCacheDirty(vk);
        vkDestroyShaderModule(vk, vm, nullptr);
        vkDestroyShaderModule(vk, fm, nullptr);
        if (gr != VK_SUCCESS) {
            destroy();
            return false;
        }
    }

    if (impl_->resolvePipeline == VK_NULL_HANDLE) {
        const std::vector<uint32_t> compSpv = loadVisSpv(shaderDir + "/meshlet_vis_resolve.spv");
        if (compSpv.empty()) {
            SCENE_LOG_WARN("[MeshletVisibilityBuffer] meshlet_vis_resolve.spv okunamadi: " + shaderDir);
            destroy();
            return false;
        }

        VkDescriptorSetLayoutBinding rb[9]{};
        rb[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        rb[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        for (uint32_t i = 2; i < 9; ++i) {
            rb[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo rdli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        rdli.bindingCount = 9;
        rdli.pBindings = rb;
        if (vkCreateDescriptorSetLayout(vk, &rdli, nullptr, &impl_->resolveDescLayout) != VK_SUCCESS) {
            destroy();
            return false;
        }

        VkDescriptorPoolSize rps[2] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7},
        };
        VkDescriptorPoolCreateInfo rdpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        rdpi.poolSizeCount = 2;
        rdpi.pPoolSizes = rps;
        rdpi.maxSets = 1;
        if (vkCreateDescriptorPool(vk, &rdpi, nullptr, &impl_->resolveDescPool) != VK_SUCCESS) {
            destroy();
            return false;
        }
        VkDescriptorSetAllocateInfo rdsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        rdsai.descriptorPool = impl_->resolveDescPool;
        rdsai.descriptorSetCount = 1;
        rdsai.pSetLayouts = &impl_->resolveDescLayout;
        if (vkAllocateDescriptorSets(vk, &rdsai, &impl_->resolveDescSet) != VK_SUCCESS) {
            destroy();
            return false;
        }

        VkPushConstantRange rpcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VisResolvePush)};
        VkPipelineLayoutCreateInfo rpli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        rpli.setLayoutCount = 1;
        rpli.pSetLayouts = &impl_->resolveDescLayout;
        rpli.pushConstantRangeCount = 1;
        rpli.pPushConstantRanges = &rpcr;
        if (vkCreatePipelineLayout(vk, &rpli, nullptr, &impl_->resolvePipeLayout) != VK_SUCCESS) {
            destroy();
            return false;
        }

        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = compSpv.size() * sizeof(uint32_t);
        smi.pCode = compSpv.data();
        VkShaderModule cm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(vk, &smi, nullptr, &cm) != VK_SUCCESS) {
            destroy();
            return false;
        }
        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.layout = impl_->resolvePipeLayout;
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = cm;
        cpi.stage.pName = "main";
        const VkResult cr = vkCreateComputePipelines(
            vk, Backend::currentViewportPipelineCache(vk), 1, &cpi, nullptr, &impl_->resolvePipeline);
        if (cr == VK_SUCCESS) Backend::markViewportPipelineCacheDirty(vk);
        vkDestroyShaderModule(vk, cm, nullptr);
        if (cr != VK_SUCCESS) {
            destroy();
            return false;
        }

        using U = VulkanRT::BufferUsage;
        using M = VulkanRT::MemoryLocation;
        VulkanRT::BufferCreateInfo sci{};
        sci.size = kVisStatsCount * 4ull;
        sci.usage = U::STORAGE | U::TRANSFER_SRC | U::TRANSFER_DST;
        sci.location = M::GPU_ONLY;
        sci.category = VulkanRT::VramCategory::Geometry;
        impl_->statsBuf = device.createBuffer(sci);

        VulkanRT::BufferCreateInfo rci{};
        rci.size = kVisStatsCount * 4ull;
        rci.usage = U::TRANSFER_DST;
        rci.location = M::CPU_TO_GPU;
        rci.category = VulkanRT::VramCategory::Geometry;
        impl_->readbackBuf = device.createBuffer(rci);
        if (!impl_->statsBuf.buffer || !impl_->readbackBuf.buffer) {
            destroy();
            return false;
        }
        impl_->readbackMapped = device.mapBuffer(impl_->readbackBuf);
        if (impl_->readbackMapped) {
            std::memset(impl_->readbackMapped, 0, kVisStatsCount * 4u);
        }
    }

    // 2. Create or resize visibility target & framebuffer.
    if (impl_->width != width || impl_->height != height ||
        impl_->boundDepthView != depthView || impl_->framebuffer == VK_NULL_HANDLE) {
        impl_->destroyTargets();
        impl_->visImage = device.createImage2D(
            width, height, VK_FORMAT_R32G32_UINT,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT);
        if (!impl_->visImage.image || !impl_->visImage.view) {
            impl_->destroyTargets();
            return false;
        }
        VkImageView fbAtts[2] = {impl_->visImage.view, depthView};
        VkFramebufferCreateInfo fbi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbi.renderPass = impl_->renderPass;
        fbi.attachmentCount = 2;
        fbi.pAttachments = fbAtts;
        fbi.width = width;
        fbi.height = height;
        fbi.layers = 1;
        if (vkCreateFramebuffer(vk, &fbi, nullptr, &impl_->framebuffer) != VK_SUCCESS) {
            impl_->destroyTargets();
            return false;
        }
        impl_->width = width;
        impl_->height = height;
        impl_->boundDepthView = depthView;
    }

    return true;
}

void MeshletVisibilityBuffer::recordPass(void* commandBuffer,
                                         MeshletMegaBuffer& megaBuffer,
                                         void* hdrColorImage,
                                         void* hdrColorImageView,
                                         const float viewProj16[16],
                                         const float cameraPos3[3]) {
    if (!impl_->device || !commandBuffer || !hdrColorImage || !hdrColorImageView ||
        impl_->mode == VisBufferMode::Off || impl_->framebuffer == VK_NULL_HANDLE) {
        impl_->activeLastFrame = false;
        return;
    }
    const auto rb = megaBuffer.rawBuffers();
    if (!rb.vertexBuf || !rb.normalBuf || !rb.matIdBuf || !rb.indexBuf ||
        !rb.meshletBuf || !rb.instanceMatrixBuf || !rb.visCmdBuf || rb.usedMeshlets == 0u) {
        impl_->activeLastFrame = false;
        return;
    }

    VkDevice vk = impl_->device->getDevice();
    VkCommandBuffer cmd = static_cast<VkCommandBuffer>(commandBuffer);

    // 1. Update vertex descriptor set (Meshlets + InstanceMatrices).
    VkDescriptorBufferInfo vbi[2] = {
        {static_cast<VkBuffer>(rb.meshletBuf), 0, VK_WHOLE_SIZE},
        {static_cast<VkBuffer>(rb.instanceMatrixBuf), 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet vw[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        vw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        vw[i].dstSet = impl_->visDescSet;
        vw[i].dstBinding = i;
        vw[i].descriptorCount = 1;
        vw[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        vw[i].pBufferInfo = &vbi[i];
    }
    vkUpdateDescriptorSets(vk, 2, vw, 0, nullptr);

    // 2. Render 64-bit Visibility Buffer (R32G32_UINT) against existing depthImage.
    VkClearValue clearVal{};
    clearVal.color.uint32[0] = 0u;
    clearVal.color.uint32[1] = 0u;
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpbi.renderPass = impl_->renderPass;
    rpbi.framebuffer = impl_->framebuffer;
    rpbi.renderArea.extent = {impl_->width, impl_->height};
    rpbi.clearValueCount = 1;
    rpbi.pClearValues = &clearVal;

    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport vp{0.0f, 0.0f, static_cast<float>(impl_->width),
                  static_cast<float>(impl_->height), 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, {impl_->width, impl_->height}};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, impl_->visPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, impl_->visPipeLayout,
                            0, 1, &impl_->visDescSet, 0, nullptr);
    VisDrawPush dPush{};
    std::memcpy(dPush.viewProj, viewProj16, sizeof(dPush.viewProj));
    vkCmdPushConstants(cmd, impl_->visPipeLayout, VK_SHADER_STAGE_VERTEX_BIT,
                       0, sizeof(VisDrawPush), &dPush);
    megaBuffer.recordVisDraw(cmd);
    vkCmdEndRenderPass(cmd);

    // 3. Clear stats buffer & bind compute resolve descriptors.
    vkCmdFillBuffer(cmd, impl_->statsBuf.buffer, 0, kVisStatsCount * 4u, 0u);
    VkMemoryBarrier fillBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    fillBar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    fillBar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &fillBar, 0, nullptr, 0, nullptr);

    VkDescriptorImageInfo visInfo{VK_NULL_HANDLE, impl_->visImage.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo hdrInfo{VK_NULL_HANDLE, static_cast<VkImageView>(hdrColorImageView),
                                  VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo rbi[7] = {
        {static_cast<VkBuffer>(rb.meshletBuf), 0, VK_WHOLE_SIZE},
        {static_cast<VkBuffer>(rb.instanceMatrixBuf), 0, VK_WHOLE_SIZE},
        {static_cast<VkBuffer>(rb.indexBuf), 0, VK_WHOLE_SIZE},
        {static_cast<VkBuffer>(rb.vertexBuf), 0, VK_WHOLE_SIZE},
        {static_cast<VkBuffer>(rb.normalBuf), 0, VK_WHOLE_SIZE},
        {static_cast<VkBuffer>(rb.matIdBuf), 0, VK_WHOLE_SIZE},
        {impl_->statsBuf.buffer, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet rw[9]{};
    rw[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    rw[0].dstSet = impl_->resolveDescSet;
    rw[0].dstBinding = 0;
    rw[0].descriptorCount = 1;
    rw[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    rw[0].pImageInfo = &visInfo;

    rw[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    rw[1].dstSet = impl_->resolveDescSet;
    rw[1].dstBinding = 1;
    rw[1].descriptorCount = 1;
    rw[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    rw[1].pImageInfo = &hdrInfo;

    for (uint32_t i = 0; i < 7; ++i) {
        rw[2 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        rw[2 + i].dstSet = impl_->resolveDescSet;
        rw[2 + i].dstBinding = 2 + i;
        rw[2 + i].descriptorCount = 1;
        rw[2 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        rw[2 + i].pBufferInfo = &rbi[i];
    }
    vkUpdateDescriptorSets(vk, 9, rw, 0, nullptr);

    // 4. Dispatch screen-space zero-overdraw resolve pass.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->resolvePipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->resolvePipeLayout,
                            0, 1, &impl_->resolveDescSet, 0, nullptr);
    VisResolvePush rPush{};
    std::memcpy(rPush.viewProj, viewProj16, sizeof(rPush.viewProj));
    rPush.cameraPos[0] = cameraPos3[0];
    rPush.cameraPos[1] = cameraPos3[1];
    rPush.cameraPos[2] = cameraPos3[2];
    rPush.cameraPos[3] = static_cast<float>(static_cast<uint32_t>(impl_->mode));
    rPush.dims[0] = impl_->width;
    rPush.dims[1] = impl_->height;
    rPush.dims[2] = rb.usedMeshlets;
    rPush.dims[3] = 0u;
    vkCmdPushConstants(cmd, impl_->resolvePipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(VisResolvePush), &rPush);
    vkCmdDispatch(cmd, (impl_->width + 7u) / 8u, (impl_->height + 7u) / 8u, 1u);

    // 5. Make HDR image writes visible to downstream passes & read back stats.
    VkMemoryBarrier doneBar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    doneBar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    doneBar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(
        cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &doneBar, 0, nullptr, 0, nullptr);

    VkBufferCopy cp{0, 0, kVisStatsCount * 4u};
    vkCmdCopyBuffer(cmd, impl_->statsBuf.buffer, impl_->readbackBuf.buffer, 1, &cp);
    impl_->activeLastFrame = true;
}

VisBufferStats MeshletVisibilityBuffer::stats() const {
    VisBufferStats s{};
    s.ready = impl_->visPipeline != VK_NULL_HANDLE && impl_->resolvePipeline != VK_NULL_HANDLE;
    s.active = impl_->activeLastFrame && impl_->mode != VisBufferMode::Off;
    s.mode = modeName(impl_->mode);
    s.width = impl_->width;
    s.height = impl_->height;
    if (impl_->readbackMapped && s.active) {
        const auto* c = static_cast<const uint32_t*>(impl_->readbackMapped);
        s.pixels_shaded = c[0];
        s.lod0_pixels = c[1];
        s.lod1_pixels = c[2];
        const uint64_t totalPx = static_cast<uint64_t>(impl_->width) * impl_->height;
        if (totalPx > 0u) {
            s.coverage_pct = static_cast<float>(s.pixels_shaded) * 100.0f /
                             static_cast<float>(totalPx);
        }
    }
    return s;
}

void MeshletVisibilityBuffer::destroy() {
    if (!impl_ || !impl_->device) return;
    VkDevice vk = impl_->device->getDevice();
    impl_->destroyTargets();
    if (impl_->readbackBuf.buffer) {
        if (impl_->readbackMapped) {
            impl_->device->unmapBuffer(impl_->readbackBuf);
            impl_->readbackMapped = nullptr;
        }
        impl_->device->destroyBuffer(impl_->readbackBuf);
        impl_->readbackBuf = {};
    }
    if (impl_->statsBuf.buffer) {
        impl_->device->destroyBuffer(impl_->statsBuf);
        impl_->statsBuf = {};
    }
    if (vk != VK_NULL_HANDLE) {
        if (impl_->visPipeline) vkDestroyPipeline(vk, impl_->visPipeline, nullptr);
        if (impl_->visPipeLayout) vkDestroyPipelineLayout(vk, impl_->visPipeLayout, nullptr);
        if (impl_->visDescPool) vkDestroyDescriptorPool(vk, impl_->visDescPool, nullptr);
        if (impl_->visDescLayout) vkDestroyDescriptorSetLayout(vk, impl_->visDescLayout, nullptr);
        if (impl_->resolvePipeline) vkDestroyPipeline(vk, impl_->resolvePipeline, nullptr);
        if (impl_->resolvePipeLayout) vkDestroyPipelineLayout(vk, impl_->resolvePipeLayout, nullptr);
        if (impl_->resolveDescPool) vkDestroyDescriptorPool(vk, impl_->resolveDescPool, nullptr);
        if (impl_->resolveDescLayout) vkDestroyDescriptorSetLayout(vk, impl_->resolveDescLayout, nullptr);
        if (impl_->renderPass) vkDestroyRenderPass(vk, impl_->renderPass, nullptr);
    }
    impl_->visPipeline = VK_NULL_HANDLE;
    impl_->visPipeLayout = VK_NULL_HANDLE;
    impl_->visDescPool = VK_NULL_HANDLE;
    impl_->visDescLayout = VK_NULL_HANDLE;
    impl_->visDescSet = VK_NULL_HANDLE;
    impl_->resolvePipeline = VK_NULL_HANDLE;
    impl_->resolvePipeLayout = VK_NULL_HANDLE;
    impl_->resolveDescPool = VK_NULL_HANDLE;
    impl_->resolveDescLayout = VK_NULL_HANDLE;
    impl_->resolveDescSet = VK_NULL_HANDLE;
    impl_->renderPass = VK_NULL_HANDLE;
    impl_->activeLastFrame = false;
    impl_->device = nullptr;
}

} // namespace Backend
