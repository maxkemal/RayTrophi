#include "FaunaShadow.h"
#include "InsectModelPass.h"
#include "CreatureModelBinding.h"
#include <cstring>
#include "../AnimalSceneFeed.h"
#include "../BirdSceneFeed.h"
#include "Viewport/ViewportPipelineCache.h"
#include <cmath>
#include <fstream>
#include <vector>

namespace Fauna::Render {
bool FaunaShadow::create(VkDevice device, VkRenderPass pass, VkPipelineLayout layout,
                         const std::string& dir, bool model) {
    const char* shader = model ? "/fauna_model_shadow.spv" : "/fauna_shadow.spv";
    VkPipelineShaderStageCreateInfo stages[2]{};
    const auto load = [&](unsigned index, const char* name, VkShaderStageFlagBits type) {
        auto& stage = stages[index];
        std::ifstream file(dir + name, std::ios::binary | std::ios::ate);
        if (!file || file.tellg() <= 0) return false;
        const size_t bytes = static_cast<size_t>(file.tellg());
        if (bytes % 4) return false;
        std::vector<uint32_t> words(bytes / 4);
        if (!file.seekg(0).read(reinterpret_cast<char*>(words.data()), bytes)) return false;
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = bytes;
        sm.pCode = words.data();
        stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        if (vkCreateShaderModule(device, &sm, nullptr, &stage.module) != VK_SUCCESS) return false;
        stage.stage = type;
        stage.pName = "main";
        return true;
    };
    if (!load(0, shader, VK_SHADER_STAGE_VERTEX_BIT)) return false;
    if (model && !load(1, "/fauna_model_shadow_frag.spv", VK_SHADER_STAGE_FRAGMENT_BIT)) {
        vkDestroyShaderModule(device, stages[0].module, nullptr);
        return false;
    }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.lineWidth = 1;
    rs.depthBiasEnable = VK_TRUE;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkDynamicState states[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.pDynamicStates = states;
    dyn.dynamicStateCount = 3;
    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.layout = layout;
    info.renderPass = pass;
    info.stageCount = model ? 2 : 1;
    info.pStages = stages;
    info.pVertexInputState = &vi;
    info.pInputAssemblyState = &ia;
    info.pViewportState = &vp;
    info.pRasterizationState = &rs;
    info.pDepthStencilState = &ds;
    info.pMultisampleState = &ms;
    info.pColorBlendState = &cb;
    info.pDynamicState = &dyn;
    auto cache = Backend::currentViewportPipelineCache(device);
    VkPipeline& target = model ? modelPipeline : pipeline;
    const auto result = vkCreateGraphicsPipelines(device, cache, 1, &info, nullptr, &target);
    for (unsigned i = 0; i < info.stageCount; ++i) {
        vkDestroyShaderModule(device, stages[i].module, nullptr);
    }
    if (result == VK_SUCCESS) Backend::markViewportPipelineCacheDirty(device);
    return result == VK_SUCCESS;
}

uint64_t FaunaShadow::prepare(const Vec3& eye, VkDevice device, VkRenderPass pass,
                              VkPipelineLayout layout, const std::string& dir,
                              VkPhysicalDevice physical, float pixels) {
    count = 0;
    if (failed) return 0;
    modelCorners.fill(0);
    const auto useModel = [&](const auto& species, const auto& pose, unsigned selected) {
        if (!species.modelSpec) return;
        ModelDraw draw;
        if (!selectModel(device, species.modelSpec, pose, draw)) return;
        if (!triedModel) {
            triedModel = true;
            create(device, pass, layout, dir, true);
        }
        if (!modelPipeline || !bindModel(device, draw)) return;
        const float distance = (pose.at - eye).length();
        const auto lod = selected < 3 ? selected :
            draw.level(distance, distance < 8.f ? 0u : distance < 24.f ? 1u : 2u);
        const auto row = draw.at(lod);
        std::memcpy(&rows[count - 1], &row, sizeof(row));
        modelCorners[count - 1] = draw.corners[lod];
    };
    const auto animals = animalSpecies();
    for (const auto& p : animalPoses()) {
        if (count == 8) break;
        if (p.form != AnimalForm::Full || p.species >= animals.size()) continue;
        const auto& a = animals[p.species];
        const bool rest = p.act == AnimalAct::Rest || p.act == AnimalAct::Sleep;
        rows[count++] = {p.at.x, p.at.y, p.at.z, p.yaw, a.length_m * p.scale,
                         a.shoulder_m * p.scale, a.look.chest_m * p.scale, p.stride,
                         a.look.neck_m * p.scale, a.look.head_m * p.scale,
                         rest ? 1.f : (p.act == AnimalAct::Graze ? -1.f : 0.f), 0,
                         p.up.x, p.up.y, p.up.z, 0};
        useModel(a, p, 3);
    }
    const auto birds = birdSpecies();
    birdDetail.select(birdPoses(), birds, eye, pixels, [](Vec3, float) { return true; });
    unsigned nearby = 0;
    for (const auto& p : birdPoses()) {
        if (nearby == 16) break;
        if (p.species >= birds.size() || (p.at - eye).length() > 24.f) continue;
        const auto lod = birdDetail.levels[&p - birdPoses().data()];
        if (birds[p.species].modelSpec && lod >= InsectDetail::stamp) continue;
        const auto& b = birds[p.species].look;
        const bool glide = p.state == BirdState::Glide;
        rows[count++] = {p.at.x, p.at.y, p.at.z, p.yaw, b.body_length_m, p.pitch,
                         b.wingspan_m, glide || p.wing_fold >= 1.f ? 0.f : p.wing_phase,
                         0, 0, 1.f - p.wing_fold, 1, 0, 1, 0, glide ? 1.f : 0.f};
        useModel(birds[p.species], p, lod);
        ++nearby;
    }
    // Keep the four largest nearby insect shadows within the existing atlas budget.
    unsigned casters = 0;
    insectModels(insects, drawFrame(), device, physical, eye, pixels,
        [eye, pixels](Vec3 at, float span) { return span * pixels >= 20.f * (at - eye).length(); },
        [&](const InsectDetail::Choice& c, ModelDraw& draw) {
            if (casters >= 4 || count >= rows.size()) return;
            if (!triedModel) {
                triedModel = true;
                create(device, pass, layout, dir, true);
            }
            if (!modelPipeline || !bindModel(device, draw)) return;
            const auto row = draw.at(c.level);
            std::memcpy(&rows[count], &row, sizeof(row));
            modelCorners[count++] = draw.corners[c.level];
            ++casters;
        });
    if (!count) return 0;
    if (!pipeline && !create(device, pass, layout, dir)) {
        failed = true;
        count = 0;
        return 0;
    }
    // Sub-centimetre pose changes must not churn an otherwise static atlas.
    uint64_t signature = count;
    for (unsigned i = 0; i < count; ++i) {
        const auto& p = rows[i];
        if (modelCorners[i]) {
            uint32_t bits[16];
            std::memcpy(bits, &p, sizeof(bits));
            for (auto value : bits) signature = (signature ^ value) * 1099511628211ull;
            continue;
        }
        for (float x : {p.x, p.y, p.z, p.yaw, p.length, p.height, p.width, p.phase,
                        p.neck, p.head, p.fold, p.bird, p.nx, p.ny, p.nz, p.glide})
            signature = (signature ^ uint64_t(std::llround(x * 64))) * 1099511628211ull;
    }
    return signature;
}

unsigned FaunaShadow::draw(VkCommandBuffer cmd, VkPipelineLayout layout) const {
    if (!count || !pipeline) return 0;
    VkPipeline last = VK_NULL_HANDLE;
    for (unsigned i = 0; i < count; ++i) {
        const VkPipeline current = modelCorners[i] ? modelPipeline : pipeline;
        if (last != current) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, current);
            last = current;
        }
        // Tile pass already pushed the column-major matrix in the first 64 bytes.
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           64, sizeof(Pose), &rows[i]);
        const uint32_t vertices = modelCorners[i] ? modelCorners[i] :
                                  (rows[i].bird ? 4u : 7u) * 4 * 6 * 6;
        vkCmdDraw(cmd, vertices, 1, 0, 0);
    }
    return count;
}
void FaunaShadow::release(VkDevice device) {
    if (modelPipeline) vkDestroyPipeline(device, modelPipeline, nullptr);
    modelPipeline = VK_NULL_HANDLE;
    triedModel = false;
    if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
    pipeline = VK_NULL_HANDLE;
    failed = false;
    count = 0;
}
}
