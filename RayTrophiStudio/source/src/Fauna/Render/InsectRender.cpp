#include "InsectRender.h"
#include "BirdDetail.h"
#include "CreatureInstances.h"
#include "CreatureModelPass.h"
#include "InsectModelPass.h"
#include "CreatureFur.h"
#include "../FaunaHostState.h"

#include "../AnimalSceneFeed.h"
#include "../AnimalHost.h"
#include "../BirdSceneFeed.h"
#include "../FishSceneFeed.h"
#include "../FaunaHost.h"
#include "Matrix4x4.h"
#include "PerfProfile.h"
#include "Water/WaterVulkanRenderer.h"
#include "globals.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <unordered_map>
#include <vector>

namespace Fauna::Render {
namespace {

constexpr uint32_t kMaxLooks = 64;
constexpr uint32_t kMaxInstances = 8192;
constexpr uint32_t kMaxBeasts = 512;
constexpr uint32_t kMaxBirds = 2000;
constexpr uint32_t kMaxFish = 2000;
constexpr uint32_t kSets = 8; // one per recorded frame, more than any frames in flight
constexpr VkDeviceSize kUpdateBytes = 65536; // limit of vkCmdUpdateBuffer

struct GpuLook {
    float body[4], wing[4], edge[4], glow[4], shape[4];
};

// std140, mirrors shaders/fauna_common.glsl.
struct GpuFrame {
    float viewProj[16];
    float cascade[4][16];
    float cascadeRect[4][4];
    float sunShadow[4], skyEnv[4], skyFallback[4], sunDir[4], sunRadiance[4], eye[4];
    GpuLook looks[kMaxLooks];
    GpuBeastLook beasts[kMaxBeastLooks];
    float current[16], previous[16], previousEye[4];
};
static_assert(sizeof(GpuFrame) == 144 + 64 + 256 + 64 + 96 + (kMaxLooks + kMaxBeastLooks) * 80);
static_assert(sizeof(GpuFrame) <= 16384 && sizeof(GpuFrame) % 4 == 0);

struct GpuInsect {
    float place[4], pose[4], extra[4], oldPlace[4], oldPose[4];
};
static_assert(sizeof(GpuInsect) == 80);

struct Detail {
    uint32_t rings, sides, segments, limbs, halo;
    uint32_t vertices() const {
        return halo ? 6u : rings * sides * 6u + segments * 24u + (limbs ? 24u : 0u);
    }
};
constexpr Detail kDetails[] = {{12, 8, 6, 1, 0}, {6, 5, 3, 0, 0}, {3, 3, 2, 0, 0}};
constexpr Detail kHalo{0, 0, 0, 0, 1};
constexpr uint32_t kLevels = kCreatureLevels;
constexpr Detail kBeastShadow{0, 0, 0, 0, 1};

struct Buffer {
    VkBuffer handle{};
    VkDeviceMemory memory{};
};

struct Framebuffer {
    VkImageView color{}, depth{}, motion{};
    VkExtent2D size{};
    VkFramebuffer handle{};
};

struct BeastRow {
    GpuBeast now, old;
};

struct History {
    std::unordered_map<uint64_t, GpuBeast> bodies, models;
    std::unordered_map<uint64_t, GpuInsect> insects;

    void clear() {
        bodies.clear();
        models.clear();
        insects.clear();
    }
};

struct Resources {
    History last, nextPoses;
    float previousEye[4]{};
    bool motion = false;
    InsectDetail detail;
    BirdDetail birds;
    VkDevice device{};
    VkFormat format{};
    bool failed = false;
    VkDescriptorSetLayout descriptors{};
    VkDescriptorPool pool{};
    VkDescriptorSet sets[kSets]{};
    uint32_t next = 0;
    VkPipelineLayout layout{};
    VkRenderPass pass{};
    VkPipeline body{}, halo{}, beast{}, shadow{}, model{}, fur{};
    bool triedModel = false;
    Buffer frame, insects, beasts;
    // Stands in for a sky map or a shadow atlas this frame does not have.
    VkImage blank{};
    VkDeviceMemory blankMemory{};
    VkImageView blankView{};
    VkSampler plain{}, compare{};
    bool blankReady = false;
    Framebuffer target;

    void dropTarget() {
        if (target.handle) vkDestroyFramebuffer(device, target.handle, nullptr);
        target = {};
        last.clear();
    }

    void clear() {
        if (!device) return;
        dropTarget();
        for (VkPipeline p : {body, halo, beast, shadow, model, fur}) vkDestroyPipeline(device, p, nullptr);
        vkDestroyRenderPass(device, pass, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorPool(device, pool, nullptr);
        vkDestroyDescriptorSetLayout(device, descriptors, nullptr);
        for (Buffer* b : {&frame, &insects, &beasts}) {
            vkDestroyBuffer(device, b->handle, nullptr);
            vkFreeMemory(device, b->memory, nullptr);
        }
        vkDestroySampler(device, plain, nullptr);
        vkDestroySampler(device, compare, nullptr);
        vkDestroyImageView(device, blankView, nullptr);
        vkDestroyImage(device, blank, nullptr);
        vkFreeMemory(device, blankMemory, nullptr);
        *this = {};
    }
};

// Two targets per view: scene light, and display values for the plain modes.
std::unordered_map<const void*, std::array<Resources, 2>> g_resources;
uint64_t g_drawnPoses = 0;
std::vector<GpuInsect> g_levels[kLevels];
std::vector<GpuInsect> g_glowing;
std::vector<GpuInsect> g_upload;
std::vector<BeastRow> g_herd[kLevels];
std::vector<BeastRow> g_flock[kLevels], g_birdStamps;
std::vector<BeastRow> g_beastUpload;
std::vector<ModelBatch> g_models;
std::vector<std::vector<GpuBeast>> g_oldModels;

// Batch order and LOD can change every frame. Never match by instance index
// or dereference a previous device address after a model has been evicted.
uint32_t addModel(Resources& r, uint64_t id, const ModelDraw& model, uint32_t lod) {
    const auto batch = appendModelBatch(g_models, model, lod);
    const auto& row = g_models[batch].rows.back();
    const auto it = r.last.models.find(id);
    GpuBeast old{};
    if (it != r.last.models.end() && std::memcmp(it->second.up, row.up, 8) == 0 &&
        std::floor(it->second.mood[3]) == std::floor(row.mood[3])) {
        old = it->second;
    }
    r.nextPoses.models[id] = row;
    if (batch >= g_oldModels.size()) {
        g_oldModels.resize(batch + 1);
    }
    g_oldModels[batch].push_back(old);
    return batch;
}
std::vector<FurCandidate> g_fur;

// 0 for no insects. Poses change only with the world clock, so equal means nothing moved.
uint64_t poseMark(std::span<const Pose> poses) {
    uint64_t mark = creatureMark() ^ poses.size();
    for (const Pose& p : poses) {
        uint32_t words[5];
        const float values[5] = {p.at.x, p.at.y, p.at.z, p.wing_phase, p.glow + p.yaw + p.scale};
        std::memcpy(words, values, sizeof(words));
        for (uint32_t w : words) mark = (mark ^ w) * 0x9E3779B97F4A7C15ull;
    }
    return mark;
}

uint32_t memoryType(VkPhysicalDevice physical, uint32_t bits) {
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(physical, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) &&
            (props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool allocate(VkDevice device, VkPhysicalDevice physical, const VkMemoryRequirements& need,
              VkDeviceMemory& out) {
    VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    info.allocationSize = need.size;
    info.memoryTypeIndex = memoryType(physical, need.memoryTypeBits);
    return info.memoryTypeIndex != UINT32_MAX &&
           vkAllocateMemory(device, &info, nullptr, &out) == VK_SUCCESS;
}

bool createBuffer(VkDevice device, VkPhysicalDevice physical, VkDeviceSize bytes,
                  VkBufferUsageFlags usage, Buffer& out) {
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = bytes;
    info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (vkCreateBuffer(device, &info, nullptr, &out.handle) != VK_SUCCESS) return false;
    VkMemoryRequirements need{};
    vkGetBufferMemoryRequirements(device, out.handle, &need);
    return allocate(device, physical, need, out.memory) &&
           vkBindBufferMemory(device, out.handle, out.memory, 0) == VK_SUCCESS;
}

bool createBlank(Resources& r, VkPhysicalDevice physical) {
    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = VK_FORMAT_D32_SFLOAT;
    image.extent = {1, 1, 1};
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (vkCreateImage(r.device, &image, nullptr, &r.blank) != VK_SUCCESS) return false;
    VkMemoryRequirements need{};
    vkGetImageMemoryRequirements(r.device, r.blank, &need);
    if (!allocate(r.device, physical, need, r.blankMemory) ||
        vkBindImageMemory(r.device, r.blank, r.blankMemory, 0) != VK_SUCCESS) {
        return false;
    }
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = r.blank;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = image.format;
    view.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateImageView(r.device, &view, nullptr, &r.blankView) != VK_SUCCESS ||
        vkCreateSampler(r.device, &sampler, nullptr, &r.plain) != VK_SUCCESS) {
        return false;
    }
    sampler.compareEnable = VK_TRUE;
    sampler.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    return vkCreateSampler(r.device, &sampler, nullptr, &r.compare) == VK_SUCCESS;
}

bool createDescriptors(Resources& r) {
    const VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, both, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    info.bindingCount = 3;
    info.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(r.device, &info, nullptr, &r.descriptors) != VK_SUCCESS) {
        return false;
    }
    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kSets},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * kSets},
    };
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = kSets;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(r.device, &pool, nullptr, &r.pool) != VK_SUCCESS) return false;
    VkDescriptorSetLayout layouts[kSets];
    std::fill(std::begin(layouts), std::end(layouts), r.descriptors);
    VkDescriptorSetAllocateInfo sets{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    sets.descriptorPool = r.pool;
    sets.descriptorSetCount = kSets;
    sets.pSetLayouts = layouts;
    if (vkAllocateDescriptorSets(r.device, &sets, r.sets) != VK_SUCCESS) return false;
    const VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Detail)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &r.descriptors;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &push;
    return vkCreatePipelineLayout(r.device, &layout, nullptr, &r.layout) == VK_SUCCESS;
}

bool createPass(Resources& r) {
    VkAttachmentDescription targets[3]{};
    targets[0].format = r.format;
    targets[0].samples = VK_SAMPLE_COUNT_1_BIT;
    targets[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    targets[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    targets[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    targets[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    targets[0].initialLayout = targets[0].finalLayout = VK_IMAGE_LAYOUT_GENERAL;
    targets[1] = targets[0];
    targets[1].format = VK_FORMAT_D32_SFLOAT;
    targets[1].initialLayout = targets[1].finalLayout =
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    targets[2] = targets[0];
    targets[2].format = VK_FORMAT_R16G16_SFLOAT;
    targets[2].initialLayout = targets[2].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const VkAttachmentReference colors[] = {
        {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        {2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
    };
    const VkAttachmentReference depth{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = r.motion ? 2 : 1;
    sub.pColorAttachments = colors;
    sub.pDepthStencilAttachment = &depth;
    constexpr VkPipelineStageFlags out = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    constexpr VkAccessFlags writes = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkAccessFlags any = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    const VkSubpassDependency deps[] = {
        {VK_SUBPASS_EXTERNAL, 0, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, out, any, writes, 0},
        {0, VK_SUBPASS_EXTERNAL, out, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, writes, any, 0},
    };
    VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    info.attachmentCount = r.motion ? 3 : 2;
    info.pAttachments = targets;
    info.subpassCount = 1;
    info.pSubpasses = &sub;
    info.dependencyCount = 2;
    info.pDependencies = deps;
    return vkCreateRenderPass(r.device, &info, nullptr, &r.pass) == VK_SUCCESS;
}

VkShaderModule loadShader(VkDevice device, const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = file ? static_cast<std::streamoff>(file.tellg()) : 0;
    if (bytes < 20 || bytes % 4 != 0) return VK_NULL_HANDLE;
    std::vector<uint32_t> words(static_cast<std::size_t>(bytes) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(words.data()), bytes)) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    info.codeSize = static_cast<std::size_t>(bytes);
    info.pCode = words.data();
    VkShaderModule module = VK_NULL_HANDLE;
    vkCreateShaderModule(device, &info, nullptr, &module);
    return module;
}

bool createPipelines(Resources& r, const std::string& dir, bool modelOnly = false) {
    const VkShaderModule vert = loadShader(r.device, dir + "/fauna_insect.spv");
    const VkShaderModule frag = loadShader(r.device, dir + "/fauna_insect_frag.spv");
    const VkShaderModule beastVert = loadShader(r.device, dir + (modelOnly ? "/fauna_model.spv" : "/fauna_animal.spv"));
    const VkShaderModule beastFrag = loadShader(r.device, dir +
        (modelOnly ? "/fauna_model_frag.spv" : "/fauna_animal_frag.spv"));
    bool made = false;
    if (vert && frag && beastVert && beastFrag) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        for (int i = 0; i < 2; ++i) {
            stages[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[i].stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
            stages[i].module = i ? frag : vert;
            stages[i].pName = "main";
        }
        const VkVertexInputBindingDescription binding{0, sizeof(GpuInsect),
                                                      VK_VERTEX_INPUT_RATE_INSTANCE};
        const VkVertexInputAttributeDescription attributes[] = {
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
            {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32},
            {4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 48},
            {5, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 64},
        };
        VkPipelineVertexInputStateCreateInfo input{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        input.vertexBindingDescriptionCount = 1;
        input.pVertexBindingDescriptions = &binding;
        input.vertexAttributeDescriptionCount = 5;
        input.pVertexAttributeDescriptions = attributes;
        VkPipelineInputAssemblyStateCreateInfo assembly{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo viewport{
            VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount = viewport.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo raster{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo samples{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable = VK_TRUE;
        depth.depthWriteEnable = VK_TRUE;
        depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VkPipelineColorBlendAttachmentState colorStates[2]{};
        auto& blend = colorStates[0];
        colorStates[1].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
        blend.srcColorBlendFactor = blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.srcAlphaBlendFactor = blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo blends{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blends.attachmentCount = r.motion ? 2 : 1;
        blends.pAttachments = colorStates;
        const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic{
            VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = 2;
        dynamic.pDynamicStates = states;
        VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        info.stageCount = 2;
        info.pStages = stages;
        info.pVertexInputState = &input;
        info.pInputAssemblyState = &assembly;
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &samples;
        info.pDepthStencilState = &depth;
        info.pColorBlendState = &blends;
        info.pDynamicState = &dynamic;
        info.layout = r.layout;
        info.renderPass = r.pass;
        made = modelOnly || vkCreateGraphicsPipelines(r.device, VK_NULL_HANDLE, 1, &info, nullptr, &r.body) ==
               VK_SUCCESS;
        depth.depthWriteEnable = VK_FALSE;
        blend.blendEnable = VK_TRUE;
        made = modelOnly || (made && vkCreateGraphicsPipelines(
            r.device, VK_NULL_HANDLE, 1, &info, nullptr, &r.halo) == VK_SUCCESS);
        const VkVertexInputBindingDescription beasts{0, sizeof(BeastRow),
                                                     VK_VERTEX_INPUT_RATE_INSTANCE};
        const VkVertexInputAttributeDescription beastAttributes[] = {
            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
            {2, 0, modelOnly ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SFLOAT, 32},
            {3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 48},
            {4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 64},
            {5, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 80},
            {6, 0, modelOnly ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SFLOAT, 96},
            {7, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 112},
        };
        input.pVertexBindingDescriptions = &beasts;
        input.vertexAttributeDescriptionCount = 8;
        input.pVertexAttributeDescriptions = beastAttributes;
        stages[0].module = beastVert;
        stages[1].module = beastFrag;
        blend.srcColorBlendFactor = blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blend.colorWriteMask = 0x7; // the shadow leaves alpha alone
        colorStates[1].colorWriteMask = 0; // preserve receiver motion
        made = modelOnly || (made && vkCreateGraphicsPipelines(
            r.device, VK_NULL_HANDLE, 1, &info, nullptr, &r.shadow) == VK_SUCCESS);
        depth.depthWriteEnable = VK_TRUE;
        blend.blendEnable = VK_FALSE;
        colorStates[1].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
        blend.colorWriteMask = 0xF;
        made = made && vkCreateGraphicsPipelines(r.device, VK_NULL_HANDLE, 1, &info, nullptr,
                                                 modelOnly ? &r.model : &r.beast) == VK_SUCCESS;
        if (made && modelOnly) {
            auto vs = loadShader(r.device, dir + "/fauna_fur.spv");
            auto fs = loadShader(r.device, dir + "/fauna_fur_frag.spv");
            if (vs && fs) {
                stages[0].module = vs;
                stages[1].module = fs;
                depth.depthWriteEnable = VK_FALSE;
                blend.blendEnable = VK_TRUE;
                blend.colorWriteMask = 0x7;
                blend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                if (vkCreateGraphicsPipelines(r.device, VK_NULL_HANDLE, 1, &info, nullptr,
                                              &r.fur) != VK_SUCCESS) {
                    r.fur = VK_NULL_HANDLE;
                }
            }
            vkDestroyShaderModule(r.device, vs, nullptr);
            vkDestroyShaderModule(r.device, fs, nullptr);
        }
    }
    for (VkShaderModule m : {vert, frag, beastVert, beastFrag}) {
        if (m) vkDestroyShaderModule(r.device, m, nullptr);
    }
    return made;
}

bool ensure(Resources& r, VkDevice device, VkPhysicalDevice physical, const std::string& dir,
            const Target& target) {
    if (r.failed) return false;
    if (!r.device) {
        r.device = device;
        r.format = target.format;
        r.motion = target.motion != VK_NULL_HANDLE;
        if (!createBuffer(device, physical, sizeof(GpuFrame), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                          r.frame) ||
            !createBuffer(device, physical, kMaxInstances * sizeof(GpuInsect),
                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, r.insects) ||
            !createBuffer(device, physical, (kMaxBeasts + kMaxBirds + kMaxFish + 4096 + kMaxInstances / 2) * sizeof(BeastRow),
                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, r.beasts) ||
            !createBlank(r, physical) || !createDescriptors(r) || !createPass(r) ||
            !createPipelines(r, dir)) {
            r.clear();
            r.failed = true;
            SCENE_LOG_ERROR("[Fauna] Animal and insect drawing unavailable. Compile fauna_insect "
                            "and fauna_animal (.vert, _frag.frag).");
            return false;
        }
    }
    if (r.motion != (target.motion != VK_NULL_HANDLE)) {
        return false;
    }
    Framebuffer& t = r.target;
    if (t.color == target.color && t.depth == target.depth &&
        t.motion == target.motion && t.size.width == target.image.width &&
        t.size.height == target.image.height) {
        return true;
    }
    r.dropTarget();
    const VkImageView views[] = {target.color, target.depth, target.motion};
    VkFramebufferCreateInfo info{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    info.renderPass = r.pass;
    info.attachmentCount = r.motion ? 3 : 2;
    info.pAttachments = views;
    info.width = target.image.width;
    info.height = target.image.height;
    info.layers = 1;
    if (vkCreateFramebuffer(device, &info, nullptr, &t.handle) != VK_SUCCESS) {
        t = {};
        return false;
    }
    t.color = target.color;
    t.depth = target.depth;
    t.motion = target.motion;
    t.size = target.image;
    return true;
}

void columns(const Matrix4x4& m, float* out) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) out[c * 4 + r] = m.m[r][c];
    }
}

void put(float* out, const Vec3& v, float w) {
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = w;
}

GpuLook gpuLook(const Look& look) {
    GpuLook g{};
    put(g.body, look.body_color, look.body_length_m);
    put(g.wing, look.wing_color, look.body_width_m);
    put(g.edge, look.wing_edge_color, look.wing_length_m);
    put(g.glow, look.glow_color, look.wing_width_m);
    g.shape[0] = static_cast<float>(look.wing_pairs);
    // A narrow wing is a clear membrane (dragonfly, fly), a broad one carries colour.
    g.shape[1] = look.wing_width_m < 0.6f * look.wing_length_m ? 1.0f : 0.0f;
    return g;
}

// False: certainly outside the picture.
bool inView(const Matrix4x4& vp, const Vec3& at, float room) {
    const auto row = [&](int r) {
        const float* m = vp.m[r];
        return m[0] * at.x + m[1] * at.y + m[2] * at.z + m[3];
    };
    const float w = row(3);
    if (w < -room) return false;
    for (int r = 0; r < 2; ++r) {
        const float* m = vp.m[r];
        if (std::fabs(row(r)) >
            w + room * (std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]) + 1.0f)) {
            return false;
        }
    }
    return true;
}

struct CreatureCount {
    uint32_t animals = 0, birds = 0, fish = 0;
};

CreatureCount gatherCreatures(Resources& r, VkPhysicalDevice physical,
                              const std::string& dir, const Matrix4x4& vp,
                              const Vec3& eye, float pixels) {
    bool prepared = false;
    g_models.clear();
    for (auto& rows : g_oldModels) {
        rows.clear();
    }
    g_birdStamps.clear();
    r.birds.select(birdPoses(), birdSpecies(), eye, pixels,
                   [&](Vec3 at, float span) { return inView(vp, at, span); });
    g_fur.clear();
    for (auto& level : g_herd) level.clear();
    for (auto& level : g_flock) level.clear();
    lastFrame().animals_alive = static_cast<uint32_t>(animalPoses().size());
    CreatureCount count;
    for (const CreatureInstance& c : creatureInstances()) {
        const bool birdModel = c.kind == CreatureKind::Bird && c.modelPose != UINT32_MAX;
        const auto birdLevel = birdModel ? r.birds.levels[c.modelPose] : 0u;
        if (birdModel && birdLevel == InsectDetail::hidden) continue;
        if (birdModel && birdLevel == InsectDetail::stamp) {
            if (count.birds < kMaxBirds) {
                g_birdStamps.push_back({c.body, {}});
                ++count.birds;
            } else {
                ++lastFrame().dropped;
            }
            continue;
        }
        if (!prepared && c.modelPose != UINT32_MAX) {
            prepareModels(r.device, physical);
            prepared = true;
        }
        ModelDraw model;
        const bool ready = c.modelPose != UINT32_MAX && instanceModel(r.device, c, model);
        if (ready && !r.triedModel) {
            r.triedModel = true;
            createPipelines(r, dir, true);
        }
        if (!inView(vp, c.at, ready && r.model ? model.radius + model.maxFur : c.reach_m)) continue;
        const float px = pixels * c.size_m / (std::max)((c.at - eye).length(), 0.1f);
        const bool animal = c.kind == CreatureKind::Animal, bird = c.kind == CreatureKind::Bird;
        if (c.kind == CreatureKind::Fish && px < 1.0f) continue;
        uint32_t& n = animal ? count.animals : bird ? count.birds : count.fish;
        if (n >= (animal ? kMaxBeasts : bird ? kMaxBirds : kMaxFish)) {
            ++lastFrame().dropped;
            continue;
        }
        const uint32_t level = creatureLevel(c.kind, px);
        if (ready && r.model && bindModel(r.device, model)) {
            const float metres = (c.at - eye).length();
            const auto lod = birdModel ? birdLevel : model.level(metres, level);
            const auto batch = addModel(r, c.id, model, lod);
            const bool plumage = bird && lod == 0 && model.maxFur * pixels >= metres;
            if ((animal || plumage) && r.fur && detail::settings.furNearest && metres < 20.0f &&
                model.maxFur > 0.0015f) {
                const auto row = static_cast<uint32_t>(g_models[batch].rows.size() - 1);
                g_fur.push_back({c.id, metres, bird ? -1.f : 0.42f * model.radius, batch, row});
            }
        } else {
            BeastRow row{c.body, {}};
            const auto old = r.last.bodies.find(c.id);
            if (old != r.last.bodies.end() && old->second.up[3] == c.body.up[3]) {
                row.old = old->second;
            }
            r.nextPoses.bodies[c.id] = c.body;
            (animal ? g_herd : g_flock)[level].push_back(row);
        }
        ++n;
    }
    return count;
}

// Sorts what is in view into detail levels. Returns the number of bodies.
uint32_t gather(Resources& r, VkPhysicalDevice physical, const std::string& dir,
                const DrawFrame& frame, const Matrix4x4& vp, const Vec3& eye, float pixels) {
    for (auto& level : g_levels) level.clear();
    g_glowing.clear();
    uint32_t count = 0;
    std::vector<bool> drawn(frame.poses.size());
    insectModels(r.detail, frame, r.device, physical, eye, pixels,
        [&](Vec3 at, float span) { return inView(vp, at, span); },
        [&](const InsectDetail::Choice& c, ModelDraw& draw) {
            if (count >= kMaxInstances / 2) return;
            if (!r.triedModel) {
                r.triedModel = true;
                createPipelines(r, dir, true);
            }
            if (r.model && bindModel(r.device, draw)) {
                addModel(r, c.id, draw, c.level);
                drawn[c.index] = true;
                ++count;
            }
        });
    for (const Pose& p : frame.poses) {
        const bool hasMesh = drawn[&p - frame.poses.data()];
        if (p.species >= frame.looks.size() || p.species >= kMaxLooks || !(p.scale > 0.0f)) continue;
        const Look& look = frame.looks[p.species];
        const float reach = p.scale * (std::max)(look.wing_length_m, look.body_length_m);
        bool drawStamp = !hasMesh;
        if (drawStamp && p.species < frame.species.size() && frame.species[p.species].modelSpec) {
            const auto it = r.detail.previous.find(insectId(p));
            drawStamp = it != r.detail.previous.end() && it->second != InsectDetail::hidden;
        }
        const Vec3& c = look.glow_color;
        const bool drawGlow = p.glow > 0.001f && c.x + c.y + c.z > 0.0f &&
                              g_glowing.size() < kMaxInstances / 2;
        if (!drawStamp && !drawGlow) continue;
        // A glow is wider than its body, a sub-pixel insect is drawn larger: leave room.
        const float distance = (p.at - eye).length();
        const float room = 3.0f * reach + 4.0f * distance / (std::max)(pixels, 1.0f);
        if (!inView(vp, p.at, room)) continue;
        if (drawStamp && count >= kMaxInstances / 2) { // half is reserved for glows
            ++lastFrame().dropped;
            drawStamp = false;
            if (!drawGlow) continue;
        }
        const float px = 2.0f * reach * pixels / (std::max)(distance, 0.05f);
        GpuInsect g{};
        put(g.place, p.at, p.scale);
        put(g.pose, Vec3(p.yaw, p.pitch, p.roll),
            p.wing_rest + p.wing_stroke * std::sin(p.wing_phase));
        const uint64_t seed = (uint64_t(p.key.source) ^ (uint64_t(p.key.candidate) << 17)) *
                              0x9E3779B97F4A7C15ull;
        g.extra[0] = p.glow;
        g.extra[1] = static_cast<float>(p.species);
        g.extra[2] = static_cast<float>(seed >> 48) / 65535.0f;
        const auto id = insectId(p);
        const auto old = r.last.insects.find(id);
        if (old != r.last.insects.end() && old->second.extra[1] == g.extra[1]) {
            std::memcpy(g.oldPlace, old->second.place, sizeof(g.oldPlace));
            std::memcpy(g.oldPose, old->second.pose, sizeof(g.oldPose));
        }
        r.nextPoses.insects[id] = g;
        if (drawStamp) {
            g_levels[px > 60.0f ? 0 : px > 12.0f ? 1 : 2].push_back(g);
            ++count;
        }
        if (drawGlow) {
            g_glowing.push_back(g);
        }
    }
    return count;
}

void writeSet(Resources& r, VkDescriptorSet set, const Water::WaterSkyLighting& sky, bool env,
              bool shadow) {
    const VkDescriptorBufferInfo uniform{r.frame.handle, 0, sizeof(GpuFrame)};
    const VkImageLayout read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const VkDescriptorImageInfo images[] = {
        {env ? sky.envSampler : r.plain, env ? sky.envView : r.blankView, read},
        {shadow ? sky.sunShadowSampler : r.compare, shadow ? sky.sunShadowAtlas : r.blankView, read},
    };
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = i ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                     : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (i) writes[i].pImageInfo = &images[i - 1];
        else writes[i].pBufferInfo = &uniform;
    }
    // Written every frame: the maps belong to others, and a new one may get an old one's handle.
    vkUpdateDescriptorSets(r.device, 3, writes, 0, nullptr);
}

void upload(VkCommandBuffer cmd, VkBuffer buffer, const void* data, VkDeviceSize bytes) {
    for (VkDeviceSize at = 0; at < bytes; at += kUpdateBytes) {
        vkCmdUpdateBuffer(cmd, buffer, at, (std::min)(kUpdateBytes, bytes - at),
                          static_cast<const uint8_t*>(data) + at);
    }
}

} // namespace

bool hasLife() {
    return !drawFrame().poses.empty() || !animalPoses().empty() || !birdPoses().empty() || !fishPoses().empty() || !animalTracks().empty() || g_drawnPoses != 0;
}

void resetMotion(const void* owner) {
    const auto it = g_resources.find(owner);
    if (it != g_resources.end()) {
        it->second[0].last.clear();
    }
}

bool wantsFrame() {
    return creaturesEasing() || poseMark(drawFrame().poses) != g_drawnPoses;
}

uint32_t record(const void* owner, VkDevice device, VkPhysicalDevice physical, VkCommandBuffer cmd,
                const std::string& shader_dir, const Target& target,
                const Matrix4x4& view_projection, const Vec3& eye,
                const Water::WaterSkyLighting& sky) {
    const DrawFrame frame = drawFrame();
    lastFrame() = {};
    g_drawnPoses = poseMark(frame.poses);
    lastFrame().alive = static_cast<uint32_t>(frame.poses.size());
    if (frame.poses.empty() && animalPoses().empty() && birdPoses().empty() && fishPoses().empty() && animalTracks().empty()) {
        resetMotion(owner);
        return 0;
    }
    if (!device || !cmd || !target.color || !target.depth || !target.scene.width ||
        !target.scene.height) {
        lastFrame().reason = "no render target";
        return 0;
    }
    RTPERF_FRAME_SCOPE("viewport.fauna.insects_record");
    const auto start = std::chrono::steady_clock::now();
    // The second row of view * projection is the camera's up axis times its focal length.
    const float* up = view_projection.m[1];
    const float pixels = 0.5f * static_cast<float>(target.scene.height) *
                         std::sqrt(up[0] * up[0] + up[1] * up[1] + up[2] * up[2]);
    Resources& r = g_resources[owner][target.encoded ? 1 : 0];
    if (!ensure(r, device, physical, shader_dir, target)) {
        lastFrame().reason = "drawing unavailable, see the log";
        return 0;
    }

    r.nextPoses.clear();
    if (!target.previous || !target.current) {
        r.last.clear();
    }
    const auto [animals, birds, fish] =
        gatherCreatures(r, physical, shader_dir, view_projection, eye, pixels);
    const uint32_t count = gather(r, physical, shader_dir, frame, view_projection, eye, pixels);
    std::vector<GpuBeast> tracks;
    for (const auto& p : animalTracks()) {
        if (p.opacity <= 0 || !inView(view_projection, p.at, 0.15f)) continue;
        GpuBeast g{};
        put(g.place, p.at, p.opacity);
        put(g.up, p.up, 0);
        put(g.gait, Vec3(p.yaw, 0, 0), 0);
        put(g.mood, Vec3(0), -float(p.surface));
        tracks.push_back(g);
    }
    if (!count && !animals && !birds && !fish && tracks.empty()) {
        r.last.clear();
        lastFrame().reason = "none in view";
        return 0;
    }
    static GpuFrame gpu; // 5.6 KB, main thread only
    gpu = {};
    const bool env = sky.envView && sky.envSampler;
    const uint32_t cascades = (std::min)(sky.sunCascadeCount, sky.kMaxSunCascades);
    const bool shadow = sky.sunShadowAtlas && sky.sunShadowSampler && cascades > 0;
    columns(view_projection, gpu.viewProj);
    columns(target.current ? *target.current : view_projection, gpu.current);
    columns(target.previous ? *target.previous : view_projection, gpu.previous);
    std::memcpy(gpu.previousEye, r.previousEye, sizeof(gpu.previousEye));
    put(r.previousEye, eye, pixels);
    std::swap(r.last, r.nextPoses);
    if (shadow) {
        std::memcpy(gpu.cascade, sky.sunCascadeViewProj, sizeof(gpu.cascade));
        std::memcpy(gpu.cascadeRect, sky.sunCascadeRect, sizeof(gpu.cascadeRect));
        gpu.sunShadow[0] = static_cast<float>(cascades);
        gpu.sunShadow[1] = sky.sunShadowTexel;
        gpu.sunShadow[2] = sky.sunShadowBias;
        gpu.sunShadow[3] = sky.sunShadowNormalOffset;
    }
    gpu.skyEnv[0] = sky.envIntensity;
    gpu.skyEnv[1] = sky.envRotation;
    gpu.skyEnv[2] = sky.envMaxLod;
    gpu.skyEnv[3] = env ? 1.0f : 0.0f;
    put(gpu.skyFallback, sky.fallbackSky, 0.0f);
    put(gpu.sunDir, sky.sunDir, float(target.coverageFrame & 63u));
    put(gpu.sunRadiance, sky.sunRadiance, target.encoded ? 1.0f : 0.0f);
    put(gpu.eye, eye, pixels);
    const std::size_t looks = (std::min)(frame.looks.size(), std::size_t(kMaxLooks));
    for (std::size_t i = 0; i < looks; ++i) gpu.looks[i] = gpuLook(frame.looks[i]);
    if (animals) creatureLooks(gpu.beasts);

    g_upload.clear();
    for (const auto& level : g_levels) g_upload.insert(g_upload.end(), level.begin(), level.end());
    g_upload.insert(g_upload.end(), g_glowing.begin(), g_glowing.end());
    g_beastUpload.clear();
    for (const auto& level : g_herd) g_beastUpload.insert(g_beastUpload.end(), level.begin(), level.end());

    for (const auto& level : g_flock)
        g_beastUpload.insert(g_beastUpload.end(), level.begin(), level.end());

    g_beastUpload.insert(g_beastUpload.end(), g_birdStamps.begin(), g_birdStamps.end());
    for (auto& batch : g_models) {
        batch.first = static_cast<uint32_t>(g_beastUpload.size());
        const auto& old = g_oldModels[&batch - g_models.data()];
        for (size_t i = 0; i < batch.rows.size(); ++i) {
            g_beastUpload.push_back({batch.rows[i], old[i]});
        }
    }
    for (const auto& track : tracks) {
        g_beastUpload.push_back({track, {}});
    }
    // The buffers are written inside the command stream, so frames in flight need no copies.
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    const VkPipelineStageFlags readers = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    vkCmdPipelineBarrier(cmd, readers, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr,
                         0, nullptr);
    upload(cmd, r.frame.handle, &gpu, sizeof(gpu));
    upload(cmd, r.insects.handle, g_upload.data(), g_upload.size() * sizeof(GpuInsect));
    upload(cmd, r.beasts.handle, g_beastUpload.data(), g_beastUpload.size() * sizeof(BeastRow));
    std::swap(barrier.srcAccessMask, barrier.dstAccessMask);
    VkImageMemoryBarrier blank{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    blank.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    blank.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    blank.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    blank.srcQueueFamilyIndex = blank.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    blank.image = r.blank;
    blank.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, readers, 0, 1, &barrier, 0, nullptr,
                         r.blankReady ? 0u : 1u, &blank);
    r.blankReady = true;

    const VkDescriptorSet set = r.sets[r.next++ % kSets];
    writeSet(r, set, sky, env, shadow);
    VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    begin.renderPass = r.pass;
    begin.framebuffer = r.target.handle;
    begin.renderArea.extent = target.scene;
    vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport viewport{0.0f, 0.0f, static_cast<float>(target.scene.width),
                              static_cast<float>(target.scene.height), 0.0f, 1.0f};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &begin.renderArea);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout, 0, 1, &set, 0, nullptr);
    const VkDeviceSize zero = 0;
    uint32_t first = 0;
    const auto draw = [&](const Detail& detail, uint32_t vertices, std::size_t instances) {
        if (!instances) return;
        const auto n = static_cast<uint32_t>(instances);
        vkCmdPushConstants(cmd, r.layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(detail), &detail);
        vkCmdDraw(cmd, vertices, n, 0, first);
        lastFrame().vertices += uint64_t(vertices) * n;
        first += n;
    };
    if (animals || birds || fish || !tracks.empty() || !g_models.empty()) {
        vkCmdBindVertexBuffers(cmd, 0, 1, &r.beasts.handle, &zero);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.shadow);
        size_t plainAnimals = 0;
        for (const auto& level : g_herd) plainAnimals += level.size();
        draw(kBeastShadow, 6, plainAnimals);
        first = 0;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.beast);
        const auto bodies = [&](CreatureKind kind, const std::vector<BeastRow> (&levels)[kLevels]) {
            for (uint32_t i = 0; i < kLevels; ++i) {
                const CreatureDetail& d = kCreatureDetails[i];
                draw(Detail{d.rings, d.sides, 0, 0, 0}, creatureVertices(kind, i), levels[i].size());
            }
        };
        bodies(CreatureKind::Animal, g_herd);
        bodies(CreatureKind::Bird, g_flock); // fish have as many parts as birds
        draw({}, 6, g_birdStamps.size());
        if (!g_models.empty()) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.model);
            for (const auto& batch : g_models) draw({}, batch.corners, batch.rows.size());
        }
        if (!g_fur.empty()) {
            static_assert(sizeof(ShellPush) == sizeof(Detail));
            const float cutoff = rankFur(g_fur, detail::settings.furNearest);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.fur);
            // Back to front. Reuse the exact body row (including gait and wind response).
            for (auto it = g_fur.rbegin(); it != g_fur.rend(); ++it) {
                const auto& batch = g_models[it->batch];
                const auto push = shellPush(*it, batch.corners, cutoff);
                if (!push.layers || push.rankFade <= 0) {
                    continue;
                }
                vkCmdPushConstants(cmd, r.layout, VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   sizeof(push), &push);
                const auto vertices = push.corners * push.layers;
                vkCmdDraw(cmd, vertices, 1, 0, batch.first + it->row);
                lastFrame().vertices += vertices;
            }
        }
        if (!tracks.empty()) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.shadow);
            draw(kBeastShadow, 6, tracks.size());
        }
        first = 0;
    }
    vkCmdBindVertexBuffers(cmd, 0, 1, &r.insects.handle, &zero);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.body);
    for (uint32_t i = 0; i < kLevels; ++i) draw(kDetails[i], kDetails[i].vertices(), g_levels[i].size());
    if (!g_glowing.empty()) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.halo);
        draw(kHalo, kHalo.vertices(), g_glowing.size());
    }
    vkCmdEndRenderPass(cmd);
    lastFrame().drawn = count;
    lastFrame().animals_drawn = animals;
    lastFrame().cpu_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - start).count();
    return count;
}

void release(const void* owner, bool keep_pipelines) {
    const auto it = g_resources.find(owner);
    if (it == g_resources.end()) return;
    for (Resources& r : it->second) {
        if (keep_pipelines) r.dropTarget();
        else r.clear();
    }
    if (keep_pipelines) return;
    g_resources.erase(it);
    g_drawnPoses = 0;
}

} // namespace Fauna::Render
