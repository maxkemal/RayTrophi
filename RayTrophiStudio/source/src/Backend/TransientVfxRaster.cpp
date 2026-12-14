#include "Backend/TransientVfxRaster.h"
#include "Matrix4x4.h"
#include "Vec3.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <map>
#include <mutex>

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
static_assert(sizeof(Push) == 128 && offsetof(Push, control) == 112);
constexpr VkShaderStageFlags stages = VK_SHADER_STAGE_COMPUTE_BIT |
    VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT;
using Clock = std::chrono::steady_clock;

struct Resources {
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
    VkPipeline compute{};
    VkPipeline graphics{};
    VkPipeline detail{};
    Clock::time_point lastFrame{};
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

    void clear() {
        if (!device) {
            return;
        }
        vkDestroyFramebuffer(device, framebuffer, nullptr);
        vkDestroyPipeline(device, graphics, nullptr);
        vkDestroyPipeline(device, detail, nullptr);
        vkDestroyPipeline(device, compute, nullptr);
        vkDestroyRenderPass(device, pass, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorPool(device, pool, nullptr);
        vkDestroyDescriptorSetLayout(device, descriptors, nullptr);
        vkDestroySampler(device, nearest, nullptr);
        vkDestroySampler(device, linear, nullptr);
        vkDestroyImageView(device, view, nullptr);
        vkDestroyImage(device, field, nullptr);
        vkFreeMemory(device, memory, nullptr);
        *this = {};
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
        {2, sampled, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr}
    };
    VkDescriptorSetLayoutCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    di.bindingCount = 3;
    di.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(r.device, &di, nullptr, &r.descriptors) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorPoolSize sizes[] = {{storage, 1}, {sampled, 2}};
    VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool.maxSets = 1;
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
        {r.nearest, depthView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL}
    };
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = r.set;
        writes[i].dstBinding = bindings[i].binding;
        writes[i].descriptorType = bindings[i].descriptorType;
        writes[i].descriptorCount = 1;
        writes[i].pImageInfo = &images[i];
    }
    vkUpdateDescriptorSets(r.device, 3, writes, 0, nullptr);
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
    Module vert{r.device}, frag{r.device}, comp{r.device};
    if (!vert.load(dir + "/transient_vfx.spv") ||
        !frag.load(dir + (atlas ? "/transient_vfx_atlas.spv" : "/transient_vfx_frag.spv")) ||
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
    return vkCreateGraphicsPipelines(r.device, VK_NULL_HANDLE, 1, &gi, nullptr,
                                     &r.detail) == VK_SUCCESS;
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

bool retire(const void* owner, VkImageView target, VkExtent2D size, bool finished) {
    std::lock_guard<std::mutex> lock(resourcesMutex);
    const auto it = resources.find(owner);
    if (it == resources.end()) {
        return false;
    }
    const auto& r = it->second;
    return finished || (!r.failed && (r.target != target || r.extent.width != size.width ||
                                      r.extent.height != size.height));
}

void release(const void* owner) {
    std::lock_guard<std::mutex> lock(resourcesMutex);
    auto it = resources.find(owner);
    if (it != resources.end()) {
        it->second.clear();
        resources.erase(it);
        Game::TransientVfx::reportGpu(0);
    }
}

Frame prepare(const void* owner, VkImageView target, VkExtent2D size,
              const std::function<void()>& drain, bool& dirty) {
    Frame frame;
    if (Game::TransientVfx::pending()) {
        frame = Game::TransientVfx::visible();
    }
    if (retire(owner, target, size, frame.empty())) {
        drain();
        release(owner);
        dirty = true;
    }
    return frame;
}

void record(const void* owner, VkDevice device, VkPhysicalDevice physical,
            VkCommandBuffer cmd, const std::string& dir, VkImageView color,
            VkImage depth, VkImageView depthView, VkExtent2D size, VkFormat format,
            const Matrix4x4& vp, const Vec3& eye, Frame& frame, bool temporal) {
    if (frame.empty()) {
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
    const auto now = Clock::now();
    uint32_t lights = 0;
    uint32_t particles = 0;
    uint32_t peakSteps = 0;
    uint32_t remaining = atlas ? 96u : 320u;
    float coverage = 0.f;
    for (const auto& i : frame) {
        VkRect2D projected{};
        if (bounds(vp, i, size, projected)) {
            coverage += float(projected.extent.width) * float(projected.extent.height) /
                        (float(size.width) * float(size.height));
        }
    }
    std::lock_guard<std::mutex> lock(resourcesMutex);
    for (const auto& i : frame) {
        VkRect2D rect{};
        const bool volumeVisible = bounds(vp, i, size, rect);
        const bool light = i.lightGain > 0.f && lights < (atlas ? 2u : 6u);
        auto envelope = i;
        envelope.radius *= light ? 2.9f : (i.particles ? 1.8f : 1.f);
        VkRect2D area{};
        if (!bounds(vp, envelope, size, area)) {
            continue;
        }
        auto& r = resources[owner];
        if (r.failed) {
            return;
        }
        if (!r.device) {
            r.device = device;
            r.target = color;
            r.extent = size;
            r.format = format;
            if (!createField(r, physical) || !createDescriptors(r, depthView) ||
                !createTarget(r, size) || !createPipelines(r, dir)) {
                r.clear();
                r.failed = true;
                Game::TransientVfx::reportGpu(0, "vfx_raster_unavailable");
                return;
            }
            Game::TransientVfx::reportGpu(r.bytes);
        }
        if (r.target != color || r.device != device || r.format != format) {
            return;
        }
        if (!readingDepth) {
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
            readingDepth = true;
        }
        for (int k = 0; k < 3; ++k) {
            push.centerRadius[k] = i.center[k];
            push.windLife[k] = i.wind[k];
        }
        push.eyeAge[3] = i.age;
        push.centerRadius[3] = i.radius;
        push.windLife[3] = i.duration;
        push.control[0] = i.kind;
        push.control[1] = i.seed;
        const bool low = i.quality == "low" ||
            (i.quality == "auto" && (r.constrained || coverage > 1.6f));
        const bool small = (std::max)(rect.extent.width, rect.extent.height) < 96;
        uint32_t steps = i.quality == "high" ? 36u : (low ? 12u : samples);
        if (small && i.quality != "high") {
            steps /= 2;
        }
        const uint32_t requested = low ? (i.particles + 1u) / 2u : i.particles;
        const uint32_t count = (std::min)(remaining, requested);
        if (!volumeVisible && !light && !count) {
            continue;
        }
        push.control[2] = steps | (r.phase << 8u);

        // One scratch image is shared across effects and consecutive frames
        // on the viewport queue. The last fragment read must retire first.
        push.control[3] = frameCount;
        vkCmdPushConstants(cmd, r.layout, stages, 0, sizeof(push), &push);
        // A flash is evaluated directly. Initialize the descriptor image once
        // even if the first draw of the session happens to be procedural.
        if (volumeVisible && (!r.written || (!atlas && i.kind != 5u))) {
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
                                0, 1, &r.set, 0, nullptr);
        VkViewport viewport{0.f, 0.f, float(size.width), float(size.height), 0.f, 1.f};
        vkCmdSetViewport(cmd, 0, 1, &viewport);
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
            vkCmdPushConstants(cmd, r.layout, stages, 0, sizeof(push), &push);
            vkCmdDraw(cmd, 3, 1, 0, 0);
            peakSteps = (std::max)(peakSteps, steps);
        }
        if (count) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.detail);
            vkCmdSetScissor(cmd, 0, 1, &area);
            vkCmdDraw(cmd, 6, count, 0, 1);
            remaining -= count;
            particles += count;
        }
        vkCmdEndRenderPass(cmd);
    }
    Game::TransientVfx::reportDraw(lights, particles, atlas ? 0u : peakSteps);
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
