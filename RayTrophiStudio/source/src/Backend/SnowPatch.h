#pragma once

#include <algorithm>
#include "Atmosphere/WeatherSurfaceField.h"
#include "Atmosphere/ObjectSnow.h"
#include "Backend/VulkanViewportBackend.h"
#include "Viewport/RayFusionViewportPasses.h"

namespace Backend::snowPatch {

inline bool active() {
    const auto packet = atmosphere::surface::snapshot();
    const auto objects = atmosphere::surface::objectSnowSnapshot();
    return packet && (packet->words[atmosphere::surface::Packet::patch] != 0 ||
                      (objects && objects->count() != 0));
}

inline void destroy(VkDevice device, VkPipeline& color, VkPipeline& depth) {
    if (depth) {
        vkDestroyPipeline(device, depth, nullptr);
        depth = VK_NULL_HANDLE;
    }
    if (color) {
        vkDestroyPipeline(device, color, nullptr);
        color = VK_NULL_HANDLE;
    }
}

// Reuse the terrain fragment program, scene lights, shadows, motion vectors
// and MRT layout. The patch has no vertex streams or per-mesh allocations.
template<class Create>
bool create(VkDevice device, const VkGraphicsPipelineCreateInfo& base, uint32_t pageCount,
            const std::vector<uint32_t>& code, Create createPipeline,
            VkPipeline& color, VkPipeline& depth) {
    if (code.empty()) {
        return false;
    }
    VkShaderModuleCreateInfo moduleInfo{};
    moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    moduleInfo.codeSize = code.size() * sizeof(uint32_t);
    moduleInfo.pCode = code.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &moduleInfo, nullptr, &module) != VK_SUCCESS) {
        return false;
    }

    using View = VulkanViewportBackend;
    View::MaterialPreviewSpecStorage spec{};
    View::fillMaterialPreviewSpec(View::kMpSpecTerrain | View::kMpSpecWeather |
                                  View::kMpSpecOptTex | View::kMpSpecRayFusionGi |
                                  View::kMpSpecFallbackSky, spec, pageCount);
    VkPipelineShaderStageCreateInfo stages[] = {base.pStages[0], base.pStages[1]};
    stages[0].module = module;
    stages[1].pSpecializationInfo = &spec.info;
    VkPipelineVertexInputStateCreateInfo empty{};
    empty.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    auto assembly = *base.pInputAssemblyState;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    assembly.primitiveRestartEnable = VK_FALSE;
    auto info = base;
    info.pStages = stages;
    info.pVertexInputState = &empty;
    info.pInputAssemblyState = &assembly;

    const VkResult result = createPipeline(device, &info, &color);
    if (result != VK_SUCCESS) {
        color = VK_NULL_HANDLE;
    }
    if (result == VK_SUCCESS) {
        // No fragment stage or color writes in the depth-only draw.
        VkPipelineColorBlendAttachmentState masked[4]{};
        auto blend = *base.pColorBlendState;
        blend.pAttachments = masked;
        info.pColorBlendState = &blend;
        info.stageCount = 1;
        if (createPipeline(device, &info, &depth) != VK_SUCCESS) {
            depth = VK_NULL_HANDLE;
        }
    }
    vkDestroyShaderModule(device, module, nullptr);
    return result == VK_SUCCESS;
}

template<class Viewport>
void draw(VkCommandBuffer cmd, VkPipeline pipeline, const Viewport& viewport,
          const float* viewProjection, const Vec3& eye) {
    if (!pipeline || !viewport.materialPreviewBoundMaterialCount) {
        return;
    }
    RayFusionDrawPush push{};
    std::copy_n(viewProjection, 16, push.viewProj);
    push.cameraPos[0] = eye.x;
    push.cameraPos[1] = eye.y;
    push.cameraPos[2] = eye.z;
    push.cameraPos[3] = 1.f;
    push.materialMeta[0] = viewport.materialPreviewBoundMaterialCount;
    push.materialMeta[1] = 2u;
    push.materialMeta[2] = 3u;
    push.materialMeta[3] = viewport.materialPreviewTextureArrayLen;
    const auto layout = viewport.materialPreviewPipelineLayout;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
                            &viewport.materialPreviewDescSet, 0, nullptr);
    vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0, sizeof(push), &push);
    const auto field = atmosphere::surface::snapshot();
    if (field && field->words[atmosphere::surface::Packet::patch] != 0) {
        vkCmdDraw(cmd, 4, 112 * 112, 0, 0);
    }
    const auto objects = atmosphere::surface::objectSnowSnapshot();
    if (objects && objects->count() != 0) {
        vkCmdDraw(cmd, 4, objects->count(), 0, 112 * 112);
        if (objects->rimCount() > 0) {
            vkCmdDraw(cmd, 8, objects->rimCount() * 4, 0,
                      112 * 112 + atmosphere::surface::ObjectSnow::capacity);
        }
    }
}

} // namespace Backend::snowPatch
