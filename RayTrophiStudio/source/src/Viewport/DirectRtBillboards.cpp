#include "Backend/VulkanViewportBackend.h"

#if defined(RT_PLAYER) && defined(_WIN32)

#include "PerfProfile.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <vector>

namespace Backend {
namespace {

struct DepthPush {
    float viewProjection[16];
    uint32_t extent[4];
};
static_assert(sizeof(DepthPush) == 80, "RT billboard depth shader ABI");

struct BillboardCamera {
    float view[16];
    DepthPush push;
};

BillboardCamera billboardCamera(const CameraParams& camera, uint32_t width, uint32_t height,
    uint32_t renderWidth, uint32_t renderHeight) {
    const Vec3 forward = (camera.lookAt - camera.origin).normalize();
    Vec3 right = Vec3::cross(forward, camera.up).normalize();
    if (right.length() < 0.0001f) {
        right = Vec3(1.0f, 0.0f, 0.0f);
    }
    const Vec3 up = Vec3::cross(right, forward);
    const Matrix4x4 view(
        right.x, right.y, right.z, -Vec3::dot(right, camera.origin),
        up.x, up.y, up.z, -Vec3::dot(up, camera.origin),
        -forward.x, -forward.y, -forward.z, Vec3::dot(forward, camera.origin),
        0.0f, 0.0f, 0.0f, 1.0f);

    constexpr float nearPlane = 0.01f;
    constexpr float farPlane = 1000000.0f;
    const float aspect = static_cast<float>(width) / height;
    Matrix4x4 projection = Matrix4x4::zero();
    if (camera.orthographic) {
        const float halfHeight = 0.5f * (camera.orthoHeight > 1e-4f ? camera.orthoHeight : 10.0f);
        projection.m[0][0] = 1.0f / (halfHeight * aspect);
        projection.m[1][1] = -1.0f / halfHeight;
        projection.m[2][2] = 1.0f / (nearPlane - farPlane);
        projection.m[2][3] = nearPlane / (nearPlane - farPlane);
        projection.m[3][3] = 1.0f;
    } else {
        const float fov = camera.fov > 1.0f ? camera.fov : 60.0f;
        const float focal = 1.0f / std::tan(fov * 0.00872664626f);
        projection.m[0][0] = focal / aspect;
        projection.m[1][1] = -focal;
        projection.m[2][2] = farPlane / (nearPlane - farPlane);
        projection.m[2][3] = farPlane * nearPlane / (nearPlane - farPlane);
        projection.m[3][2] = -1.0f;
    }

    const Matrix4x4 viewProjection = projection * view;
    BillboardCamera result{{}, {{}, {renderWidth, renderHeight, width, height}}};
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            result.view[col * 4 + row] = view.m[row][col];
            result.push.viewProjection[col * 4 + row] = viewProjection.m[row][col];
        }
    }
    return result;
}

VkShaderModule loadDepthShader(VkDevice device, const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return VK_NULL_HANDLE;
    }
    const auto size = static_cast<std::streamsize>(file.tellg());
    if (size <= 0 || size % sizeof(uint32_t) != 0) {
        return VK_NULL_HANDLE;
    }
    std::vector<uint32_t> words(static_cast<size_t>(size) / sizeof(uint32_t));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(words.data()), size)) {
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = static_cast<size_t>(size);
    info.pCode = words.data();
    VkShaderModule module = VK_NULL_HANDLE;
    return vkCreateShaderModule(device, &info, nullptr, &module) == VK_SUCCESS
        ? module : VK_NULL_HANDLE;
}

VkPipeline createDepthPipeline(VkDevice device, VkRenderPass pass, VkPipelineLayout layout,
    VkShaderModule vert, VkShaderModule frag) {
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
        VK_SHADER_STAGE_VERTEX_BIT, vert, "main", nullptr};
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
        VK_SHADER_STAGE_FRAGMENT_BIT, frag, "main", nullptr};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    VkPipelineColorBlendAttachmentState color{};
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1;
    blend.pAttachments = &color;
    const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = states;

    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vi;
    info.pInputAssemblyState = &ia;
    info.pViewportState = &vp;
    info.pRasterizationState = &rs;
    info.pMultisampleState = &ms;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dyn;
    info.layout = layout;
    info.renderPass = pass;
    VkPipeline pipeline = VK_NULL_HANDLE;
    return vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline)
        == VK_SUCCESS ? pipeline : VK_NULL_HANDLE;
}

} // namespace

bool VulkanViewportBackend::ensureDirectRtBillboardDepthPipeline(const std::string& shaderDir) {
    auto& rt = m_rtBillboards;
    const VkDevice device = m_device->getDevice();
    if (rt.depthPipeline) {
        return true;
    }
    const VkDescriptorSetLayoutBinding storage{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
        VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo descriptor{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    descriptor.bindingCount = 1;
    descriptor.pBindings = &storage;
    if (vkCreateDescriptorSetLayout(device, &descriptor, nullptr, &rt.layout) != VK_SUCCESS) {
        return false;
    }
    const VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = pool.poolSizeCount = 1;
    pool.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(device, &pool, nullptr, &rt.pool) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = rt.pool;
    allocate.descriptorSetCount = 1;
    allocate.pSetLayouts = &rt.layout;
    if (vkAllocateDescriptorSets(device, &allocate, &rt.firstHit) != VK_SUCCESS) {
        return false;
    }
    const VkPushConstantRange push{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(DepthPush)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = layout.pushConstantRangeCount = 1;
    layout.pSetLayouts = &rt.layout;
    layout.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(device, &layout, nullptr, &rt.pipelineLayout) != VK_SUCCESS) {
        return false;
    }
    const auto vert = loadDepthShader(device, shaderDir + "/raster_post_fast.spv");
    const auto frag = loadDepthShader(device, shaderDir + "/rt_billboard_depth_frag.spv");
    if (vert && frag) {
        rt.depthPipeline = createDepthPipeline(device, rt.pass, rt.pipelineLayout, vert, frag);
    }
    if (frag) vkDestroyShaderModule(device, frag, nullptr);
    if (vert) vkDestroyShaderModule(device, vert, nullptr);
    return rt.depthPipeline != VK_NULL_HANDLE;
}

std::function<void(VkCommandBuffer)> VulkanViewportBackend::prepareDirectRtBillboards(
    uint32_t slot, uint32_t renderWidth, uint32_t renderHeight) {
    m_directRtBillboardDraws = 0;
    auto& rt = m_rtBillboards;
    auto& iv = m_interactiveViewport;
    if (renderWidth && renderHeight) {
        rt.renderWidth = renderWidth;
        rt.renderHeight = renderHeight;
    }
    const bool quads = !iv.particleAlphaVertices.empty() || !iv.particleAddVertices.empty();
    const bool pulled = std::any_of(iv.particlePulledDraws.begin(), iv.particlePulledDraws.end(),
        [](const ParticlePulledDraw& draw) { return draw.particle_count > 0; });
    if ((!quads && !pulled) || !rt.renderWidth || !rt.renderHeight ||
        !m_tonemappedImage.view || !m_denoiserPositionImage.view || !m_device->supportsGraphicsQueue()) {
        return {};
    }
    const auto now = std::chrono::steady_clock::now();
    if (now < rt.retryAfter) {
        return {};
    }
    const auto fail = [&]() -> std::function<void(VkCommandBuffer)> {
        destroyDirectRtBillboards();
        rt.retryAfter = now + std::chrono::seconds(2);
        return {};
    };
    const VkDevice device = m_device->getDevice();
    const uint32_t width = m_tonemappedImage.width;
    const uint32_t height = m_tonemappedImage.height;
    if (!rt.framebuffer) {
        const auto shaderDir = resolveRayFusionShaderDirectory();
        if (!ensureDirectRtBillboardPasses(device, iv.renderPass, rt.pass) ||
            !ensureDirectRtBillboardDepthPipeline(shaderDir)) {
            return fail();
        }
        ensureParticleBillboardPipelines(shaderDir);
        rt.depth = m_device->createImage2D(width, height, VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        if (!rt.depth.view) {
            return fail();
        }
        const VkImageView views[] = {m_tonemappedImage.view, rt.depth.view};
        VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fb.renderPass = rt.pass;
        fb.attachmentCount = 2;
        fb.pAttachments = views;
        fb.width = width;
        fb.height = height;
        fb.layers = 1;
        if (vkCreateFramebuffer(device, &fb, nullptr, &rt.framebuffer) != VK_SUCCESS) {
            return fail();
        }
        const VkDescriptorImageInfo firstHit{VK_NULL_HANDLE, m_denoiserPositionImage.view,
            VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = rt.firstHit;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        write.pImageInfo = &firstHit;
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
    }

    bool pulledReady = false;
    if (pulled && iv.particlePullAddPipeline) {
        const auto count = std::min(iv.particlePulledDraws.size(), iv.particlePullSlots.size());
        for (std::size_t i = 0; i < count; ++i) {
            if (iv.particlePulledDraws[i].particle_count > 0 && iv.particlePullSlots[i].set) {
                pulledReady = true;
                break;
            }
        }
    }
    if ((!quads || !iv.particleAddPipeline) && !pulledReady) {
        return {};
    }
    const auto camera = billboardCamera(m_camera, width, height, rt.renderWidth, rt.renderHeight);
    return [this, slot, width, height, camera](VkCommandBuffer cmd) {
        RTPERF_FRAME_SCOPE("viewport.particle_billboards.rt_record");
        auto& pass = m_rtBillboards;
        VkMemoryBarrier input{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        input.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
        input.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, 0, 1, &input, 0, nullptr, 0, nullptr);
        if (recordParticleBillboardCompaction(cmd)) {
            makeParticleBillboardCompactionVisible(cmd);
        }
        VkClearValue clear[2]{};
        clear[1].depthStencil.depth = 1.0f;
        VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        begin.renderPass = pass.pass;
        begin.framebuffer = pass.framebuffer;
        begin.renderArea.extent = {width, height};
        begin.clearValueCount = 2;
        begin.pClearValues = clear;
        vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
        const VkViewport viewport{0, 0, static_cast<float>(width), static_cast<float>(height), 0, 1};
        const VkRect2D scissor{{0, 0}, {width, height}};
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pass.depthPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pass.pipelineLayout,
            0, 1, &pass.firstHit, 0, nullptr);
        vkCmdPushConstants(cmd, pass.pipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT,
            0, sizeof(camera.push), &camera.push);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        m_directRtBillboardDraws = recordParticleBillboards(
            cmd, camera.push.viewProjection, camera.view, false, &pass.vertices[slot]);
        vkCmdEndRenderPass(cmd);
        VkMemoryBarrier color{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        color.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        color.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &color, 0, nullptr, 0, nullptr);
    };
}

void VulkanViewportBackend::releaseDirectRtBillboardTargets() {
    auto& rt = m_rtBillboards;
    if (rt.framebuffer) vkDestroyFramebuffer(m_device->getDevice(), rt.framebuffer, nullptr);
    rt.framebuffer = VK_NULL_HANDLE;
    if (rt.depth.image) m_device->destroyImage(rt.depth);
    rt.depth = {};
    rt.renderWidth = rt.renderHeight = 0;
}

void VulkanViewportBackend::destroyDirectRtBillboards() {
    auto& rt = m_rtBillboards;
    const VkDevice device = m_device->getDevice();
    releaseDirectRtBillboardTargets();
    for (auto& vertices : rt.vertices) vertices.release(*m_device);
    if (rt.depthPipeline) vkDestroyPipeline(device, rt.depthPipeline, nullptr);
    if (rt.pipelineLayout) vkDestroyPipelineLayout(device, rt.pipelineLayout, nullptr);
    if (rt.pool) vkDestroyDescriptorPool(device, rt.pool, nullptr);
    if (rt.layout) vkDestroyDescriptorSetLayout(device, rt.layout, nullptr);
    if (rt.pass) vkDestroyRenderPass(device, rt.pass, nullptr);
    rt = {};
    m_directRtBillboardDraws = 0;
}

} // namespace Backend

#endif
