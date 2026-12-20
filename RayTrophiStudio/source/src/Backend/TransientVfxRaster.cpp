#include "Backend/TransientVfxRaster.h"
#include "../Game/VfxActorPlayback.h"
#include "TransientVfxCache.h"
#include "TransientVfxAssets.h"
#include "TransientVfxLighting.h"
#include "VfxBloom.h"
#include "Matrix4x4.h"
#include "Vec3.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <map>
#include <mutex>
#include <utility>

namespace Backend::TransientVfxRaster {
namespace {
#ifdef __ANDROID__
constexpr bool atlas = true;
#else
constexpr bool atlas = false;
#endif
constexpr uint32_t side = atlas ? 64 : 44;
constexpr uint32_t samples = 24;
constexpr uint32_t frameCount = 16;
constexpr uint32_t layers = atlas ? 5 * frameCount : 1;

struct Push {
    float inv[16];
    float eyeAge[4];
    float centerRadius[4];
    float windLife[4];
    uint32_t control[4];
};
#include "VfxActorView.inl"
static_assert(sizeof(Push) == 128 && offsetof(Push, control) == 112);
constexpr VkShaderStageFlags stages = VK_SHADER_STAGE_COMPUTE_BIT |
    VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT;
using Clock = std::chrono::steady_clock;

// Dynamic viewport and scissor allow the same programs to render into a
// compatible replacement pass. Never retain a descriptor or target view here.
struct Programs {
    VkDevice pipelineDevice{};
    VkFormat pipelineFormat{};
    bool clipBindings = false;
    std::string shaderDir;
    VkPipeline points{};
    VkPipeline compute{};
    VkPipeline graphics{};
    VkPipeline detail{};

    void destroyPrograms() {
        if (pipelineDevice) {
            vkDestroyPipeline(pipelineDevice, graphics, nullptr);
            vkDestroyPipeline(pipelineDevice, detail, nullptr);
            vkDestroyPipeline(pipelineDevice, points, nullptr);
            vkDestroyPipeline(pipelineDevice, compute, nullptr);
        }
        *this = {};
    }
};

struct Resources : Programs {
    TransientVfxCache cache;
    VfxBloom bloom;
    AssetPool assets;
    VkDevice device{};
    VkImage field{};
    VkDeviceMemory memory{};
    VkDeviceSize bytes{};
    VkImageView view{};
    VkSampler linear{};
    VkSampler nearest{};
    VkDescriptorSetLayout descriptors{};
    VkDescriptorPool pool{};
    VkDescriptorSet set{};
    VkPipelineLayout layout{};
    Clock::time_point lastFrame{};
    bool cached = false;
    float intervalMs = 16.67f;
    bool constrained = false;
    uint32_t phase = 0;
    VkRenderPass pass{};
    VkFramebuffer framebuffer{};
    VkFormat format{};
    VkImageView target{};
    VkExtent2D extent{};
    bool written = false;
    bool failed = false;

    // One VFX recording per viewport submission (HDR or LDR). Reacquiring the
    // same command buffer requires its previous fence to have completed. Never
    // infer completion from another slot or from the number of frames elapsed.
    void retireUploads(VkCommandBuffer acquired) {
        if (!device) {
            return;
        }
        const auto shared = cache.retireUpload(device, acquired);
        const auto clips = assets.retireUploads(device, acquired);
        bytes -= shared;
        if (shared || clips) {
            Game::TransientVfx::reportGpu(bytes + assets.gpuBytes, "", cached);
            Game::TransientVfx::reportAssets(assets.slots.size(), assets.bytes, 0, assets.issue);
        }
    }

    void clear(bool keepPipelines = false) {
        if (!keepPipelines) {
            destroyPrograms();
        }
        if (!device) {
            return;
        }
        vkDestroyFramebuffer(device, framebuffer, nullptr);
        vkDestroyRenderPass(device, pass, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorPool(device, pool, nullptr);
        vkDestroyDescriptorSetLayout(device, descriptors, nullptr);
        bloom.clear(device);
        assets.clear(device);
        cache.clear(device);
        vkDestroySampler(device, nearest, nullptr);
        vkDestroySampler(device, linear, nullptr);
        vkDestroyImageView(device, view, nullptr);
        vkDestroyImage(device, field, nullptr);
        vkFreeMemory(device, memory, nullptr);
        Programs retained = std::move(static_cast<Programs&>(*this));
        *this = {};
        static_cast<Programs&>(*this) = std::move(retained);
    }
};

std::mutex resourcesMutex;
std::map<const void*, Resources> resources;

bool createField(Resources& r, VkPhysicalDevice physical) {
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(physical, VK_FORMAT_R8G8B8A8_UNORM, &props);
    constexpr auto required = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
                              VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                              VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    if ((props.optimalTilingFeatures & required) != required) {
        return false;
    }
    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = atlas ? VK_IMAGE_TYPE_2D : VK_IMAGE_TYPE_3D;
    image.format = VK_FORMAT_R8G8B8A8_UNORM;
    image.extent = {side, side, atlas ? 1u : side};
    image.mipLevels = 1;
    image.arrayLayers = layers;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (vkCreateImage(r.device, &image, nullptr, &r.field) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(r.device, r.field, &req);
    VkPhysicalDeviceMemoryProperties memory{};
    vkGetPhysicalDeviceMemoryProperties(physical, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) == 0 ||
            !(memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            continue;
        }
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.memoryTypeIndex = i;
        alloc.allocationSize = req.size;
        if (vkAllocateMemory(r.device, &alloc, nullptr, &r.memory) == VK_SUCCESS) {
            r.bytes = req.size;
            break;
        }
    }
    if (!r.memory || vkBindImageMemory(r.device, r.field, r.memory, 0) != VK_SUCCESS) {
        return false;
    }
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = r.field;
    vi.viewType = atlas ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_3D;
    vi.format = image.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers};
    return vkCreateImageView(r.device, &vi, nullptr, &r.view) == VK_SUCCESS;
}

bool createDescriptors(Resources& r, VkImageView depthView) {
    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(r.device, &sampler, nullptr, &r.nearest) != VK_SUCCESS) {
        return false;
    }
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    if (vkCreateSampler(r.device, &sampler, nullptr, &r.linear) != VK_SUCCESS) {
        return false;
    }
    constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    constexpr auto sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    VkDescriptorSetLayoutBinding bindings[] = {
        {0, storage, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {atlas ? 3u : 1u, sampled, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, sampled, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {4, sampled, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {5, sampled, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}
    };
    VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    di.bindingCount = r.cache.view ? 5u : 3u;
    di.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(r.device, &di, nullptr, &r.descriptors) != VK_SUCCESS) {
        return false;
    }
    const auto sets = r.cache.view ? AssetPool::capacity + 1u : 1u;
    VkDescriptorPoolSize sizes[] = {{storage, sets}, {sampled, sets * (di.bindingCount - 1)}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = sets;
    pool.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pool.poolSizeCount = 2;
    pool.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(r.device, &pool, nullptr, &r.pool) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = r.pool;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &r.descriptors;
    if (vkAllocateDescriptorSets(r.device, &alloc, &r.set) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorImageInfo images[] = {
        {VK_NULL_HANDLE, r.view, VK_IMAGE_LAYOUT_GENERAL},
        {r.linear, r.view, VK_IMAGE_LAYOUT_GENERAL},
        {r.nearest, depthView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
        {r.linear, r.cache.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {r.linear, r.cache.backgroundView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
    };
    VkWriteDescriptorSet writes[5]{};
    for (uint32_t i = 0; i < di.bindingCount; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = r.set;
        writes[i].dstBinding = bindings[i].binding;
        writes[i].descriptorType = bindings[i].descriptorType;
        writes[i].descriptorCount = 1;
        writes[i].pImageInfo = &images[i];
    }
    vkUpdateDescriptorSets(r.device, di.bindingCount, writes, 0, nullptr);
    VkPushConstantRange range{stages, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &r.descriptors;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    return vkCreatePipelineLayout(r.device, &layout, nullptr, &r.layout) == VK_SUCCESS;
}

bool createTarget(Resources& r, VkExtent2D size) {
    VkAttachmentDescription color{};
    color.format = r.format;
    color.samples = VK_SAMPLE_COUNT_1_BIT;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color.initialLayout = color.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkSubpassDependency deps[2]{};
    const auto output = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    constexpr auto rw = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps[0] = {VK_SUBPASS_EXTERNAL, 0, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, output,
               VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT, rw, 0};
    deps[1] = {0, VK_SUBPASS_EXTERNAL, output, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
               rw, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, 0};
    VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    pass.attachmentCount = 1;
    pass.pAttachments = &color;
    pass.subpassCount = 1;
    pass.pSubpasses = &sub;
    pass.dependencyCount = 2;
    pass.pDependencies = deps;
    if (vkCreateRenderPass(r.device, &pass, nullptr, &r.pass) != VK_SUCCESS) {
        return false;
    }
    VkFramebufferCreateInfo fb{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fb.renderPass = r.pass;
    fb.attachmentCount = 1;
    fb.pAttachments = &r.target;
    fb.width = size.width;
    fb.height = size.height;
    fb.layers = 1;
    return vkCreateFramebuffer(r.device, &fb, nullptr, &r.framebuffer) == VK_SUCCESS;
}

struct Module {
    VkDevice device;
    VkShaderModule handle{};
    ~Module() {
        vkDestroyShaderModule(device, handle, nullptr);
    }
    bool load(const std::string& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const std::streamsize size = file.tellg();
        if (size < 20 || size % 4 != 0) {
            return false;
        }
        std::vector<uint32_t> data(static_cast<std::size_t>(size) / 4);
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(data.data()), size)) {
            return false;
        }
        VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        info.codeSize = static_cast<std::size_t>(size);
        info.pCode = data.data();
        return vkCreateShaderModule(device, &info, nullptr, &handle) == VK_SUCCESS;
    }
};

bool createPipelines(Resources& r, const std::string& dir) {
    const bool clipBindings = r.cache.view != VK_NULL_HANDLE;
    if (r.graphics && r.detail && r.compute && r.pipelineDevice == r.device &&
        r.pipelineFormat == r.format && r.clipBindings == clipBindings && r.shaderDir == dir) {
        return true;
    }
    r.destroyPrograms();
    r.pipelineDevice = r.device;
    r.pipelineFormat = r.format;
    r.clipBindings = clipBindings;
    r.shaderDir = dir;
    Module vert{r.device}, frag{r.device}, comp{r.device};
    if (!vert.load(dir + "/transient_vfx.spv") ||
        !frag.load(dir + (r.cache.view ? "/transient_vfx_cache.spv" :
                          atlas ? "/transient_vfx_atlas.spv" : "/transient_vfx_frag.spv")) ||
        !comp.load(dir + (atlas ? "/transient_vfx_bake.spv" : "/transient_vfx_field.spv"))) {
        return false;
    }
    const auto makeStage = [](VkShaderStageFlagBits stage, VkShaderModule module) {
        VkPipelineShaderStageCreateInfo s{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        s.stage = stage;
        s.module = module;
        s.pName = "main";
        return s;
    };
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = makeStage(VK_SHADER_STAGE_COMPUTE_BIT, comp.handle);
    ci.layout = r.layout;
    if (vkCreateComputePipelines(r.device, VK_NULL_HANDLE, 1, &ci, nullptr,
                                 &r.compute) != VK_SUCCESS) {
        return false;
    }
    VkPipelineShaderStageCreateInfo shaders[] = {
        makeStage(VK_SHADER_STAGE_VERTEX_BIT, vert.handle),
        makeStage(VK_SHADER_STAGE_FRAGMENT_BIT, frag.handle)
    };
    VkPipelineVertexInputStateCreateInfo input{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.lineWidth = 1.f;
    VkPipelineMultisampleStateCreateInfo ms{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState blend{};
    blend.blendEnable = VK_TRUE;
    blend.srcColorBlendFactor = blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend.dstColorBlendFactor = blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT;
    VkPipelineColorBlendStateCreateInfo color{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    color.attachmentCount = 1;
    color.pAttachments = &blend;
    VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = states;
    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gi.stageCount = 2;
    gi.pStages = shaders;
    gi.pVertexInputState = &input;
    gi.pInputAssemblyState = &assembly;
    gi.pViewportState = &viewport;
    gi.pRasterizationState = &raster;
    gi.pMultisampleState = &ms;
    gi.pColorBlendState = &color;
    gi.pDynamicState = &dynamic;
    gi.layout = r.layout;
    gi.renderPass = r.pass;
    if (vkCreateGraphicsPipelines(r.device, VK_NULL_HANDLE, 1, &gi, nullptr,
                                  &r.graphics) != VK_SUCCESS) {
        return false;
    }
    Module detailVert{r.device}, detailFrag{r.device};
    if (!detailVert.load(dir + "/transient_vfx_detail.spv") ||
        !detailFrag.load(dir + "/transient_vfx_detail_frag.spv")) {
        return false;
    }
    shaders[0].module = detailVert.handle;
    shaders[1].module = detailFrag.handle;
    if (vkCreateGraphicsPipelines(r.device, VK_NULL_HANDLE, 1, &gi, nullptr,
                                  &r.detail) != VK_SUCCESS) {
        return false;
    }
    Module points{r.device};
    if (r.cache.view && points.load(dir + "/transient_vfx_points.spv")) {
        shaders[0].module = points.handle;
        if (vkCreateGraphicsPipelines(r.device, VK_NULL_HANDLE, 1, &gi, nullptr,
                                      &r.points) != VK_SUCCESS) {
            r.points = VK_NULL_HANDLE;
        }
    }
    return true;
}

void transition(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
                VkImageLayout from, VkImageLayout to, VkPipelineStageFlags src,
                VkPipelineStageFlags dst, VkAccessFlags before, VkAccessFlags after) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = before;
    b.dstAccessMask = after;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {aspect, 0, 1, 0, aspect == VK_IMAGE_ASPECT_COLOR_BIT ? layers : 1u};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 0, nullptr, 0, nullptr, 1, &b);
}

bool bounds(const Matrix4x4& vp, const Game::TransientVfx::Instance& item,
            VkExtent2D size, VkRect2D& rect) {
    float lo[2]{1.f, 1.f};
    float hi[2]{-1.f, -1.f};
    bool behind = false;
    bool ahead = false;
    for (int corner = 0; corner < 8; ++corner) {
        float clip[4]{};
        for (int row = 0; row < 4; ++row) {
            clip[row] = vp.m[row][3];
            for (int k = 0; k < 3; ++k) {
                const float s = (corner & (1 << k)) ? item.radius : -item.radius;
                clip[row] += vp.m[row][k] * (item.center[k] + s);
            }
        }
        if (clip[3] <= 1.e-5f) {
            behind = true;
            continue;
        }
        ahead = true;
        for (int k = 0; k < 2; ++k) {
            const float u = clip[k] / clip[3];
            lo[k] = (std::min)(lo[k], u);
            hi[k] = (std::max)(hi[k], u);
        }
    }
    if (!ahead) {
        return false;
    }
    if (behind) {
        rect = {{0, 0}, size};
        return true;
    }
    const auto pixel = [](float ndc, uint32_t extent) {
        return std::clamp(ndc * .5f + .5f, 0.f, 1.f) * float(extent);
    };
    int x = int(pixel(lo[0], size.width));
    int y = int(pixel(lo[1], size.height));
    int w = int(std::ceil(pixel(hi[0], size.width))) - x;
    int h = int(std::ceil(pixel(hi[1], size.height))) - y;
    if (w <= 0 || h <= 0) {
        return false;
    }
    rect = {{x, y}, {uint32_t(w), uint32_t(h)}};
    return true;
}
} // namespace

bool retire(const void* owner, VkImageView target, VkExtent2D size, bool finished, bool& dirty) {
    std::lock_guard<std::mutex> lock(resourcesMutex);
    const auto it = resources.find(owner);
    if (it == resources.end()) {
        return false;
    }
    auto& r = it->second;
    if (!r.device) {
        return false;
    }
    if (!r.failed && (r.target != target || r.extent.width != size.width ||
                      r.extent.height != size.height)) {
        return true;
    }
    if (!finished) {
        if (r.cached) {
            r.cached = false;
            Game::TransientVfx::reportGpu(r.bytes + r.assets.gpuBytes);
        }
        return false;
    }
    // Resources stay resident for the whole session (2026-12-16): releasing
    // them after a burst made the next shot rebuild the field, descriptors and
    // pipelines (~150 ms of CPU in one frame). Only a new target or extent
    // (above) or the owner's shutdown (release) frees them.
    // Clear the last puff once, then let a stationary viewport sleep. No
    // fence wait, descriptor changes or pipeline rebuild between exhales.
    if (!r.cached) {
        r.cached = true;
        dirty = true;
        Game::TransientVfx::reportGpu(r.bytes + r.assets.gpuBytes, "", true);
    }
    return false;
}

void release(const void* owner, bool keepPipelines) {
    std::lock_guard<std::mutex> lock(resourcesMutex);
    auto it = resources.find(owner);
    if (it != resources.end()) {
        it->second.clear(keepPipelines);
        if (!keepPipelines || !it->second.graphics) {
            resources.erase(it);
        }
        Game::TransientVfx::reportGpu(0);
    }
}

Frame prepare(const void* owner, VkImageView target, VkExtent2D size,
              const std::function<void()>& drain, bool& dirty) {
    Frame frame;
    if (Game::TransientVfx::pending()) {
        uint32_t automaticMask{};
        auto snapshot = Game::TransientVfx::visibleForRaster(automaticMask);
        auto actors = Game::TransientVfx::sampleActors();
        frame.reserve(snapshot.size() + actors.size());
        for (auto& instance : snapshot) {
            const bool automatic = (automaticMask & (1u << frame.size())) != 0;
            frame.push_back({std::move(instance), automatic});
        }
        for (auto& actor : actors) {
            frame.push_back({std::move(actor.draw), false, actor.rotation});
        }
    }
    if (retire(owner, target, size, frame.empty(), dirty)) {
        drain();
        release(owner, true);
        dirty = true;
    } else if (!frame.empty()) {
        std::lock_guard<std::mutex> lock(resourcesMutex);
        if (auto it = resources.find(owner); it != resources.end() && it->second.device) {
            auto& r = it->second;
            const auto before = r.assets.gpuBytes;
            r.assets.retire(r.device, r.pool, frame, drain);
            if (before != r.assets.gpuBytes) {
                Game::TransientVfx::reportGpu(r.bytes + r.assets.gpuBytes, "", r.cached);
                Game::TransientVfx::reportAssets(r.assets.slots.size(), r.assets.bytes, 0,
                                                 r.assets.issue);
            }
        }
    }
    return frame;
}

// Creates the field, descriptors, target and pipelines once per owner and
// target. False when they could not be built (reported once, then skipped).
static bool ensureResources(Resources& r, VkDevice device, VkPhysicalDevice physical,
                            const std::string& dir, VkImageView color, VkImageView depthView,
                            VkExtent2D size, VkFormat format) {
    if (r.failed) {
        return false;
    }
    if (!r.device) {
        const char* issue = atlas ? "mobile_atlas" : nullptr;
        const auto initialize = [&](bool tryCache) {
            r.device = device;
            r.target = color;
            r.extent = size;
            r.format = format;
            if (tryCache) {
                issue = r.cache.load(device, physical, dir, size, format);
                if (issue) {
                    r.cache.clear(device);
                    // Standalone assets work even if no shared library is installed.
                    r.cache.width = 4;
                    r.cache.slices = 1;
                    r.cache.placeholder = true;
                    if (r.cache.create(device, physical, std::vector<uint8_t>(64), size, format)) {
                        r.cache.clear(device);
                    }
                }
            }
            return createField(r, physical) && createDescriptors(r, depthView) &&
                   createTarget(r, size) && createPipelines(r, dir);
        };
        bool ready = initialize(!atlas);
        if (!ready && r.cache.view) {
            r.clear();
            issue = "cache_pipeline_failed";
            ready = initialize(false);
        }
        if (!ready) {
            r.clear();
            r.failed = true;
            Game::TransientVfx::reportGpu(0, "vfx_raster_unavailable");
            return false;
        }
        r.bytes += r.cache.bytes;
        const bool shared = r.cache.view && !r.cache.placeholder;
        const char* cacheFormat = !shared ? "" : !r.cache.library ? "projection_rgba8" :
            (r.cache.bc7 ? "volume8_bc7" : "volume8_rgba8");
        Game::TransientVfx::reportCache(shared ? r.cache.variants : 0u,
                                        issue ? issue : "", cacheFormat);
        Game::TransientVfx::reportGpu(r.bytes);
    }
    return true;
}

// One immutable scene-color copy per hot frame. Refraction runs before all
// additive lights, volumes and sparks, never sampling the active attachment.
static void prepareBackground(VkCommandBuffer cmd, TransientVfxCache& cache, VkImage color,
                              VkExtent2D size, bool copy) {
    constexpr auto sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    constexpr auto aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    constexpr auto fragment = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
    constexpr auto all = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    constexpr auto general = VK_IMAGE_LAYOUT_GENERAL;
    if (!cache.backgroundReady) {
        transition(cmd, cache.background, aspect, VK_IMAGE_LAYOUT_UNDEFINED, sampled,
                   VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, fragment, 0, VK_ACCESS_SHADER_READ_BIT);
        cache.backgroundReady = true;
    }
    if (!copy) {
        return;
    }
    transition(cmd, color, aspect, general, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, all, transfer,
               VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    transition(cmd, cache.background, aspect, sampled, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               fragment, transfer, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageCopy region{};
    region.srcSubresource = region.dstSubresource = {aspect, 0, 0, 1};
    region.extent = {size.width, size.height, 1};
    vkCmdCopyImage(cmd, color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cache.background,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    transition(cmd, cache.background, aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, sampled,
               transfer, fragment, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
    transition(cmd, color, aspect, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, general, transfer, all,
               VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}

static uint32_t drawHeat(VkCommandBuffer cmd, Resources& r, const Frame& frame,
                         const Matrix4x4& vp, Push push, const Matrix4x4& inverse,
                         const Vec3& eye) {
    // The shader also declares the 3D field, even when the heat branch skips it.
    if (!r.written) {
        transition(cmd, r.field, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, VK_ACCESS_SHADER_READ_BIT);
        r.written = true;
    }
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass = r.pass;
    pass.framebuffer = r.framebuffer;
    pass.renderArea = {{0, 0}, r.extent};
    vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.graphics);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout,
                            0, 1, &r.set, 0, nullptr);
    VkViewport viewport{0.f, 0.f, float(r.extent.width), float(r.extent.height), 0.f, 1.f};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    uint32_t draws = 0;
    for (const auto& i : frame) {
        VkRect2D rect{};
        if (i.heatDistortion <= 0.f) {
            continue;
        }
        auto envelope = i;
        expandActorBounds(envelope);
        if (!bounds(vp, envelope, r.extent, rect)) {
            continue;
        }
        actorView(push, i, inverse, eye);
        for (int k = 0; k < 3; ++k) {
            push.centerRadius[k] = i.center[k];
            push.windLife[k] = i.wind[k];
        }
        push.centerRadius[3] = i.radius;
        push.eyeAge[3] = i.age;
        push.windLife[3] = i.duration;
        push.control[0] = 8u;
        push.control[1] = i.seed;
        push.control[2] = i.kind | (i.quality == "low" ? 256u : 0u);
        push.control[3] = static_cast<uint32_t>(i.heatDistortion * 65535.f + .5f);
        vkCmdSetScissor(cmd, 0, 1, &rect);
        vkCmdPushConstants(cmd, r.layout, stages, 0, sizeof(push), &push);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        ++draws;
    }
    vkCmdEndRenderPass(cmd);
    return draws;
}

void record(const void* owner, VkDevice device, VkPhysicalDevice physical,
            VkCommandBuffer cmd, const std::string& dir, VkImage colorImage, VkImageView color,
            VkImage depth, VkImageView depthView, VkExtent2D size, VkFormat format,
            const Matrix4x4& vp, const Vec3& eye, Frame& frame,
            const std::vector<std::shared_ptr<Light>>& sceneLights, bool temporal) {
    if (frame.empty()) {
        // Pre-warm on the first frame of the viewport, so the first muzzle
        // flash or impact of a session does not pay for pipeline creation
        // (2026-12-16: ~150 ms in the frame after the first shot).
        std::lock_guard<std::mutex> lock(resourcesMutex);
        auto& r = resources[owner];
        r.retireUploads(cmd);
        if (!r.device &&
            ensureResources(r, device, physical, dir, color, depthView, size, format)) {
            r.cache.upload(cmd);
            r.cached = true;  // resident, idle: nothing drawn yet
            Game::TransientVfx::reportGpu(r.bytes, "", true);
        }
        return;
    }
    const auto distance = [&](const auto& i) {
        return (Vec3(i.center[0], i.center[1], i.center[2]) - eye).length_squared();
    };
    std::stable_sort(frame.begin(), frame.end(), [&](const auto& a, const auto& b) {
        return distance(a) > distance(b);
    });
    const auto inverse = vp.inverse();
    Push push{};
    for (int i = 0; i < 16; ++i) {
        push.inv[i] = inverse.m[i % 4][i / 4];
    }
    push.eyeAge[0] = eye.x;
    push.eyeAge[1] = eye.y;
    push.eyeAge[2] = eye.z;
    constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    constexpr auto fragment = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    constexpr auto tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    constexpr auto depthAccess = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr auto attachment = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    constexpr auto readOnly = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    constexpr auto general = VK_IMAGE_LAYOUT_GENERAL;
    bool readingDepth = false;
    float bloomGain = 0.f;
    bool lowBloom = true;
    uint32_t bloomLevels = 0;
    const auto now = Clock::now();
    uint32_t lights = 0;
    uint32_t particles = 0;
    uint32_t peakSteps = 0;
    uint32_t cacheDraws = 0;
    uint32_t assetDraws = 0;
    uint32_t heatDraws = 0;
    uint32_t embers = 0;
    constexpr uint32_t emberLimit = atlas ? 32u : 192u;
    bool heatVisible = false;
    uint32_t remaining = atlas ? 96u : 320u;
    float coverage = 0.f;
    Stats streamStats;
    std::map<const Clip*, PointPlan> plans;
    for (const auto& i : frame) {
        if (!atlas && i.asset && i.asset->stream && !i.viewModelScale && i.kind != 6u) {
            auto envelope = i;
            envelope.radius *= i.lightGain > 0.f ? 2.9f :
                (i.embers ? 2.5f : (i.particles ? 1.8f : 1.f));
            VkRect2D area{};
            if (bounds(vp, envelope, size, area)) {
                plans[i.asset.get()].add(i);
                ++streamStats.requests;
            }
        }
        VkRect2D projected{};
        auto projectedActor = i;
        expandActorBounds(projectedActor);
        if (bounds(vp, projectedActor, size, projected)) {
            heatVisible |= i.heatDistortion > 0.f;
            coverage += float(projected.extent.width) * float(projected.extent.height) /
                        (float(size.width) * float(size.height));
        }
    }
    std::lock_guard<std::mutex> lock(resourcesMutex);
    if (auto it = resources.find(owner); it != resources.end()) {
        it->second.retireUploads(cmd);
    }
    for (const auto& i : frame) {
        VkRect2D rect{};
        const bool plasma = i.kind == 11u;
        auto envelope = i;
        if (plasma) {
            envelope.radius *= 3.5f;
        }
        expandActorBounds(envelope);
        const bool volumeVisible = bounds(vp, envelope, size, rect);
        const bool portal = i.kind == 10u;
        const bool light = i.lightGain > 0.f && (!(portal || plasma) || i.emission > 0.f) &&
                           lights < (atlas ? 2u : 6u);
        if (!plasma) {
            envelope.radius *= light ? 2.9f : (i.embers ? 2.5f : (i.particles ? 1.8f : 1.f));
        }
        VkRect2D area{};
        if (!bounds(vp, envelope, size, area)) {
            continue;
        }
        auto& r = resources[owner];
        if (!ensureResources(r, device, physical, dir, color, depthView, size, format)) {
            return;
        }
        if (r.target != color || r.device != device || r.format != format) {
            return;
        }
        if (!readingDepth) {
            r.assets.issue.clear();
            r.cache.upload(cmd);
            const auto before = r.assets.gpuBytes;
            // Launch all clip queues before waiting on the first draw.
            for (const auto& i : frame) {
                auto it = plans.find(i.asset.get());
                if (it == plans.end() || it->second.started) {
                    continue;
                }
                auto& plan = it->second;
                plan.started = true;
                if (r.assets.bind(r, physical, cmd, i.asset, plan.frames.size())) {
                    auto& slot = r.assets.slots.at(i.asset.get());
                    slot.stream.plan(slot.texture, *i.asset, plan, cmd, streamStats);
                }
            }
            // Keep transfers ahead of point draws. When the pool is tight,
            // interleave copies and draws instead so a layer can be reused.
            for (auto& entry : plans) {
                auto it = r.assets.slots.find(entry.first);
                if (it == r.assets.slots.end() || it->second.stream.overflow) {
                    continue;
                }
                auto& slot = it->second;
                auto& plan = entry.second;
                while (!slot.stream.demand.empty()) {
                    auto logical = slot.stream.demand.front();
                    uint32_t layer{};
                    if (auto issue = slot.stream.select(cmd, slot.texture, *slot.clip, plan,
                                                       logical, layer, streamStats)) {
                        r.assets.issue = issue;
                        plan.failed.push_back(logical);
                    }
                }
            }
            if (before != r.assets.gpuBytes) {
                Game::TransientVfx::reportGpu(r.bytes + r.assets.gpuBytes);
            }
            // Draw cadence is a load signal, not a GPU timestamp. Ignore long idle gaps.
            const float ms = std::chrono::duration<float, std::milli>(now - r.lastFrame).count();
            if (ms > 0.f && ms < 150.f) {
                r.intervalMs += .12f * (ms - r.intervalMs);
            }
            r.lastFrame = now;
            r.constrained = r.intervalMs > (r.constrained ? 19.f : 23.f);
            r.phase = temporal ? (r.phase + 1u) % 8u : 0u;
            transition(cmd, depth, VK_IMAGE_ASPECT_DEPTH_BIT, attachment, readOnly,
                       tests | compute | fragment, fragment, depthAccess | VK_ACCESS_SHADER_READ_BIT,
                       VK_ACCESS_SHADER_READ_BIT);
            if (r.cache.view) {
                prepareBackground(cmd, r.cache, colorImage, size, heatVisible);
                if (heatVisible) {
                    heatDraws = drawHeat(cmd, r, frame, vp, push, inverse, eye);
                }
            }
            readingDepth = true;
        }
        const auto previousBytes = r.assets.gpuBytes;
        const auto custom = i.asset && !atlas && !i.viewModelScale && i.kind != 6u
            ? r.assets.bind(r, physical, cmd, i.asset) : VK_NULL_HANDLE;
        if (r.assets.gpuBytes != previousBytes) {
            Game::TransientVfx::reportGpu(r.bytes + r.assets.gpuBytes);
        }
        const auto selected = custom ? custom : r.set;
        const bool pointClip = custom && i.asset->format == 2;
        const bool surfaceClip = custom && i.asset->format == 3;
        uint32_t pointLayer = 0;
        uint32_t instances = 0;
        float fraction = 0.f;
        if (pointClip) {
            const auto& clip = *i.asset;
            auto logical = PointPlan::sample(i, fraction);
            auto& slot = r.assets.slots.at(&clip);
            if (clip.stream) {
                const auto& plan = plans.at(&clip);
                if (std::find(plan.failed.begin(), plan.failed.end(), logical) != plan.failed.end()) {
                    continue;
                }
                if (auto issue = slot.stream.select(cmd, slot.texture, clip, plan,
                                                    logical, pointLayer, streamStats)) {
                    r.assets.issue = issue;
                    continue;
                }
                instances = slot.stream.counts[pointLayer];
            } else {
                pointLayer = logical;
                instances = slot.drawCounts[pointLayer];
            }
        }
        for (int k = 0; k < 3; ++k) {
            push.centerRadius[k] = i.center[k];
            push.windLife[k] = i.wind[k];
        }
        actorView(push, i, inverse, eye);
        push.eyeAge[3] = i.age;
        push.centerRadius[3] = i.radius;
        push.windLife[3] = i.duration;
        // Keep the same shape throughout an exhale. Reduce samples under load.
        const bool volumeBreath = i.kind == 6u && !atlas;
        push.control[0] = volumeBreath ? 7u : i.kind;
        if (plasma) {
            push.control[0] = 16u;
        } else if (portal) {
            push.control[0] = 15u;
            push.windLife[0] = i.emission;
        } else if (surfaceClip) {
            push.control[0] = 10u;
        } else if (i.kind >= 8 && !pointClip) {
            push.control[0] = 4u; // Unsupported point clips use the portable dust field.
        }
        push.control[1] = i.seed;
        const bool low = i.quality == "low" ||
            (i.quality == "auto" && (r.constrained || coverage > 1.6f));
        if (!atlas && format == VK_FORMAT_R16G16B16A16_SFLOAT &&
            volumeVisible && i.bloom > 0.f && i.emission > 0.f) {
            bloomGain = (std::max)(bloomGain, i.bloom);
            lowBloom = lowBloom && low;
        }
        const bool small = (std::max)(rect.extent.width, rect.extent.height) < 96;
        uint32_t steps = i.quality == "high" ? 36u : (low ? 12u : samples);
        if (small && i.quality != "high") {
            steps /= 2;
        }
        if (volumeBreath && r.constrained) {
            steps = (std::min)(steps, 8u);
        }
        const uint32_t requested = low ? (i.particles + 1u) / 2u : i.particles;
        const uint32_t count = (std::min)(remaining, requested);
        const uint32_t glow = (std::min)(emberLimit - embers, i.embers);
        if (!volumeVisible && !light && !count && !glow) {
            continue;
        }
        // Bits 16..31 are kind-specific (breath scale, soot or flame spread). Existing
        // sample count and temporal phase remain in the low bits.
        const auto scale = static_cast<uint32_t>(
            std::clamp(i.viewModelScale, 0.f, 1.f) * 65535.f + .5f);
        push.control[2] = steps | ((r.phase & 7u) << 8u) | (scale << 16u);
        if (plasma) {
            push.control[2] |= static_cast<uint32_t>(i.emission * 4096.f + .5f) << 16u;
        }
        if (i.kind == 2u && i.playback != "volume" && r.cache.variants == 3u) {
            push.control[2] |= 1u << 12;
        }
        if (i.kind == 0u) {
            push.control[2] |= static_cast<uint32_t>(i.flameSpread * 255.f + .5f) << 16u;
        }
        if (i.kind == 1u) {
            push.control[2] |= static_cast<uint32_t>(i.soot * 255.f + .5f) << 16u;
        }

        // One scratch image is shared across effects and consecutive frames
        // on the viewport queue. The last fragment read must retire first.
        push.control[3] = frameCount;
        vkCmdPushConstants(cmd, r.layout, stages, 0, sizeof(push), &push);
        // Flash and fallback breath are analytic. Initialize the descriptor image once
        // even if the first draw of the session happens to be procedural.
        uint32_t blend = 0;
        const bool loop = r.cache.library && (i.kind == 0u || i.kind == 1u || i.kind == 3u);
        if (custom && i.playback == "cache") {
            blend = 255;
        } else if ((custom || (i.assetPath.empty() && r.cache.view && !r.cache.placeholder &&
                               (i.kind == 2u || loop))) && i.playback != "volume") {
            // Near-field parallax needs the 3D field. Crossfade over two radii.
            const float range = std::sqrt(distance(i)) / i.radius;
            const float start = i.playback == "cache" ? 1.f : 3.f;
            const float t = std::clamp((range - start) * .5f, 0.f, 1.f);
            blend = static_cast<uint32_t>(255.f * t * t * (3.f - 2.f * t) + .5f);
        }
        const bool analytic = plasma || portal || push.control[0] == 5u ||
                              push.control[0] == 6u || blend == 255;
        if (!pointClip && volumeVisible && (!r.written || (!atlas && !analytic))) {
            transition(cmd, r.field, VK_IMAGE_ASPECT_COLOR_BIT,
                       r.written ? general : VK_IMAGE_LAYOUT_UNDEFINED, general,
                       r.written ? fragment : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, compute,
                       r.written ? VK_ACCESS_SHADER_READ_BIT : 0, VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.compute);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.layout,
                                    0, 1, &r.set, 0, nullptr);
            vkCmdDispatch(cmd, side / 4, side / 4, (atlas ? layers : side) / 4);
            r.written = true;
            transition(cmd, r.field, VK_IMAGE_ASPECT_COLOR_BIT, general, general,
                       compute, fragment, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        }

        VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        pass.renderPass = r.pass;
        pass.framebuffer = r.framebuffer;
        pass.renderArea = area;
        vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.graphics);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout,
                                0, 1, &selected, 0, nullptr);
        VkViewport viewport{0.f, 0.f, float(size.width), float(size.height), 0.f, 1.f};
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        if (pointClip) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.points);
            vkCmdSetScissor(cmd, 0, 1, &area);
            GrainLights lamps{};
            if (i.kind == 9u && instances) {
                lamps = selectGrainLights(i, sceneLights);
                localizeActorLights(i, lamps);
                const uint32_t budget = i.quality == "high" ? 8192u :
                    (i.quality == "low" ? 2048u : 4096u);
                const uint32_t limit = lamps[1].casts ? budget / 2 : budget;
                uint32_t stride = 1;
                while (stride * limit < instances) {
                    stride *= 2;
                }
                for (const auto& lamp : lamps) {
                    if (!lamp.casts) {
                        continue;
                    }
                    auto shadow = push;
                    shadow.eyeAge[3] = fraction;
                    std::memcpy(&shadow.windLife[0], &lamp.direction, sizeof(uint32_t));
                    std::memcpy(&shadow.windLife[1], &lamp.cone, sizeof(uint32_t));
                    const float total = lamps[0].score + lamps[1].score;
                    shadow.windLife[2] = lamp.score / (std::max)(1.f, total);
                    shadow.windLife[3] = float(size.width);
                    shadow.control[0] = i.asset->stream ? 14u : 13u;
                    shadow.control[1] = pointLayer | (grainByte(lamp.softness) << 16);
                    shadow.control[2] = (stride << 16) | size.height;
                    shadow.control[3] = lamp.colorDistance;
                    vkCmdPushConstants(cmd, r.layout, stages, 0, sizeof(shadow), &shadow);
                    vkCmdDraw(cmd, 6, (instances + stride - 1) / stride, 0, 0);
                }
            }
            // Points need the forward matrix. Keep the volume push intact for later draws.
            auto pointPush = push;
            const auto pointView = actorPointView(i, vp);
            for (int k = 0; k < 16; ++k) {
                pointPush.inv[k] = pointView.m[k % 4][k / 4];
            }
            pointPush.eyeAge[3] = fraction;
            pointPush.control[1] = pointLayer;
            pointPush.control[3] = i.asset->stream ? 3u : 2u;
            if (i.kind == 9u) {
                pointPush.control[0] = i.asset->stream ? 12u : 11u;
                const uint32_t fields[] = {lamps[0].direction, lamps[0].cone,
                                           lamps[1].direction, lamps[1].cone};
                std::memcpy(pointPush.windLife, fields, sizeof(fields));
                pointPush.control[2] = lamps[0].colorDistance;
                pointPush.control[3] = lamps[1].colorDistance;
            }
            vkCmdPushConstants(cmd, r.layout, stages, 0, sizeof(pointPush), &pointPush);
            vkCmdDraw(cmd, 6, instances, 0, 0);
            vkCmdEndRenderPass(cmd);
            ++assetDraws;
            continue;
        }
        if (light || count) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.detail);
            vkCmdSetScissor(cmd, 0, 1, &area);
            push.control[3] = static_cast<uint32_t>(i.lightGain * 1024.f + .5f);
            vkCmdPushConstants(cmd, r.layout, stages, 0, sizeof(push), &push);
            if (light) {
                vkCmdDraw(cmd, 3, 1, 0, 0);
                ++lights;
            }
        }
        if (volumeVisible) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.graphics);
            vkCmdSetScissor(cmd, 0, 1, &rect);
            push.control[3] = frameCount;
            if (blend) {
                ++cacheDraws;
                if (custom || r.cache.library) {
                    push.control[2] |= 1u << 13;
                }
                if (custom) {
                    ++assetDraws;
                    push.control[2] |= 1u << 14;
                    if (i.asset->loop) {
                        push.control[2] |= 1u << 15;
                    }
                    const float cycle = i.age / (i.asset->loop ? i.asset->duration : i.duration);
                    const float phase = i.asset->loop ? cycle - std::floor(cycle) :
                        std::clamp(cycle, 0.f, 1.f);
                    push.control[1] = (push.control[1] & 65535u) |
                        (static_cast<uint32_t>(phase * 65535.f) << 16);
                }
                // Fragment-only control.w: RGB world-space light direction, A cache mix.
                push.control[3] = blend << 24;
                for (uint32_t k = 0; k < 3; ++k) {
                    const float d = std::clamp(i.lightDirection[k], -1.f, 1.f);
                    push.control[3] |= static_cast<uint32_t>(128.f + 127.5f * d) << (8 * k);
                }
            }
            vkCmdPushConstants(cmd, r.layout, stages, 0, sizeof(push), &push);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            if (!portal && !plasma && push.control[0] != 6u && blend < 255) {
                peakSteps = (std::max)(peakSteps, steps);
            }
        }
        if (custom) {
            push.control[1] = i.seed;
            push.control[2] &= ~(3u << 14);
            vkCmdPushConstants(cmd, r.layout, stages, 0, sizeof(push), &push);
        }
        if (count) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.detail);
            vkCmdSetScissor(cmd, 0, 1, &area);
            vkCmdDraw(cmd, 6, count, 0, 1);
            remaining -= count;
            particles += count;
        }
        if (glow) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.detail);
            vkCmdSetScissor(cmd, 0, 1, &area);
            push.control[2] |= 1u << 11;
            vkCmdPushConstants(cmd, r.layout, stages, 0, sizeof(push), &push);
            vkCmdDraw(cmd, 6, glow, 0, 1);
            embers += glow;
        }
        vkCmdEndRenderPass(cmd);
    }
    if (auto it = resources.find(owner); it != resources.end()) {
        auto& r = it->second;
        if (bloomGain > 0.f) {
            if (!r.bloom.attempted) {
                Module shader{device};
                if (shader.load(dir + "/vfx_bloom.spv") &&
                    r.bloom.create(device, physical, color, size, shader.handle)) {
                    r.bytes += r.bloom.bytes;
                    Game::TransientVfx::reportGpu(r.bytes + r.assets.gpuBytes);
                } else {
                    r.bloom.clear(device);
                    Game::TransientVfx::reportGpu(r.bytes + r.assets.gpuBytes,
                                                  "vfx_bloom_unavailable");
                }
                r.bloom.attempted = true;
            }
            if (r.bloom.pipeline) {
                r.bloom.record(cmd, size, bloomGain, lowBloom);
                bloomLevels = lowBloom ? 2u : 4u;
            }
        }
        const auto& pool = r.assets;
        Game::TransientVfx::reportPlayback(pool.slots.size(), pool.bytes, assetDraws,
                                           pool.issue, streamStats);
    }
    Game::TransientVfx::reportDraw(lights, particles, atlas ? 0u : peakSteps, cacheDraws,
                                   embers, heatDraws, bloomLevels);
    if (readingDepth) {
        transition(cmd, depth, VK_IMAGE_ASPECT_DEPTH_BIT, readOnly, attachment,
                   fragment, tests | compute | fragment, VK_ACCESS_SHADER_READ_BIT,
                   depthAccess | VK_ACCESS_SHADER_READ_BIT);
        VkViewport viewport{0.f, 0.f, float(size.width), float(size.height), 0.f, 1.f};
        VkRect2D full{{0, 0}, size};
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &full);
    }
}
} // namespace Backend::TransientVfxRaster
