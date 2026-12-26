#include "Viewport/VolumetricLight.h"

#include "Atmosphere/VolumetricLightSettings.h"
#include "Backend/AerialFroxelParams.h"
#include "Backend/VulkanBackend.h"
#include "Viewport/ShadowDirtyReasons.h"
#include "Water/WaterVulkanRenderer.h"
#include "globals.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

namespace Backend {
namespace {

// volumetric_light_common.glsl VL_GRID.
constexpr uint32_t kGridX = 160, kGridY = 90, kGridZ = 64;
// Descriptor sets rotate: at most two viewport frames are in flight.
constexpr uint32_t kSets = 4;
constexpr uint32_t kBindings = 10;

struct ParamsGPU { // volumetric_light_params.glsl
    AerialFroxelParamsGPU camera;
    float prevOrigin[4], prevLowerLeft[4], prevHorizontal[4], prevVertical[4];
    float dust[4], noise[4], drift[4], lightDir[4], cloud[4], shadow[4];
    float cascadeRect[4][4];
    float cascade[4][16];
};
static_assert(sizeof(ParamsGPU) == 96 + 10 * 16 + 64 + 256, "light volume params ABI");

VkDescriptorType bindingType(uint32_t b) {
    if (b == 2 || b == 3) return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    if (b == 7 || b == 9) return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
}

void memoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkAccessFlags fromAccess,
                   VkPipelineStageFlags to, VkAccessFlags toAccess) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = fromAccess;
    b.dstAccessMask = toAccess;
    vkCmdPipelineBarrier(cmd, from, to, 0, 1, &b, 0, nullptr, 0, nullptr);
}

} // namespace

struct VolumetricLight::State {
    VulkanRT::ImageHandle scatter[2];
    VulkanRT::ImageHandle integrated;
    VulkanRT::ImageHandle noShadow; // 1x1 depth, bound while the frame has no cascade atlas
    bool noShadowReady = false;     // its layout transition was recorded
    VulkanRT::BufferHandle params;
    VkSampler linear = VK_NULL_HANDLE;
    VkSampler compare = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet sets[kSets]{};
    VkPipeline pipelines[2]{};
    bool imagesTried = false, pipelinesTried = false;
    AerialFroxelParamsGPU previous{};
    bool historyValid = false;
    uint64_t frame = 0;
    VolumetricLightStatus status;
};

VolumetricLight::VolumetricLight() : s(std::make_unique<State>()) {}
VolumetricLight::~VolumetricLight() = default; // shutdown() owns the Vulkan objects

VolumetricLight& VolumetricLight::global() {
    static VolumetricLight instance;
    return instance;
}

VkImageView VolumetricLight::integratedView() const { return s->integrated.view; }
VkSampler VolumetricLight::sampler() const { return s->linear; }
VolumetricLightStatus VolumetricLight::status() const { return s->status; }

void VolumetricLight::skip(const char* reason) {
    s->status.drawn = false;
    s->status.reason = reason;
    s->status.sun_shadow = "none";
    s->status.cascades = 0;
    s->status.cloud_shadow = false;
    s->historyValid = false; // a gap in time: do not blend across it
}

bool VolumetricLight::ensureImages(VulkanRT::VulkanDevice& device) {
    if (s->integrated.view && s->linear) return true;
    if (s->imagesTried) return false;
    s->imagesTried = true;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    s->integrated = device.createImage3D(kGridX, kGridY, kGridZ, VK_FORMAT_R16G16B16A16_SFLOAT, usage);
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    const bool ok = s->integrated.view &&
        vkCreateSampler(device.getDevice(), &si, nullptr, &s->linear) == VK_SUCCESS;
    if (!ok) SCENE_LOG_WARN("[VolumetricLight] could not create the light volume; plain fog is used");
    return ok;
}

static bool createNoShadow(VulkanRT::VulkanDevice& device, VulkanRT::ImageHandle& out, VkSampler& compare) {
    VkDevice d = device.getDevice();
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = VK_FORMAT_D32_SFLOAT;
    ii.extent = {1, 1, 1};
    ii.mipLevels = ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    if (vkCreateImage(d, &ii, nullptr, &out.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(d, out.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = UINT32_MAX;
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(device.getPhysicalDevice(), &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount && ai.memoryTypeIndex == UINT32_MAX; ++i) {
        if ((req.memoryTypeBits & (1u << i)) &&
            (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) ai.memoryTypeIndex = i;
    }
    if (ai.memoryTypeIndex == UINT32_MAX ||
        vkAllocateMemory(d, &ai, nullptr, &out.memory) != VK_SUCCESS ||
        vkBindImageMemory(d, out.image, out.memory, 0) != VK_SUCCESS) return false;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = out.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = ii.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(d, &vi, nullptr, &out.view) != VK_SUCCESS) return false;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.compareEnable = VK_TRUE;
    si.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    return vkCreateSampler(d, &si, nullptr, &compare) == VK_SUCCESS;
}

static VkPipeline createPipeline(VkDevice d, VkPipelineLayout layout, const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return VK_NULL_HANDLE;
    const std::streamsize bytes = file.tellg();
    if (bytes <= 0 || bytes % 4 != 0) return VK_NULL_HANDLE;
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(words.data()), bytes)) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize = words.size() * 4;
    sm.pCode = words.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(d, &sm, nullptr, &module) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = module;
    ci.stage.pName = "main";
    ci.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline) != VK_SUCCESS)
        pipeline = VK_NULL_HANDLE;
    vkDestroyShaderModule(d, module, nullptr);
    return pipeline;
}

bool VolumetricLight::record(VkCommandBuffer cmd, VulkanRT::VulkanDevice& device,
                             const std::string& shaderDir, const AerialFroxelParamsGPU& camera,
                             const Water::WaterSkyLighting& light, const Vec3& windDrift) {
    const atmosphere::VolumetricLightSettings& set = atmosphere::volumetricLight();
    if (!set.enabled) { skip("disabled"); return false; }
    if (camera.origin[3] < 0.5f) { skip("no_physical_sky"); return false; }
    const bool fog = camera.horizontal[3] > 0.5f && camera.fogA[0] > 0.0f;
    if (!fog && set.dust_density <= 0.0f) { skip("no_fog_or_dust"); return false; }
    if (!ensureImages(device)) { skip("no_volume"); return false; }
    VkDevice d = device.getDevice();

    if (!s->pipelinesTried) {
        s->pipelinesTried = true;
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        bool ok = true;
        for (auto& image : s->scatter) {
            image = device.createImage3D(kGridX, kGridY, kGridZ, VK_FORMAT_R16G16B16A16_SFLOAT, usage);
            ok = ok && image.view;
        }
        VulkanRT::BufferCreateInfo bi{};
        bi.size = sizeof(ParamsGPU);
        bi.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST;
        bi.location = VulkanRT::MemoryLocation::GPU_ONLY;
        s->params = device.createBuffer(bi);
        ok = ok && s->params.buffer && createNoShadow(device, s->noShadow, s->compare);

        VkDescriptorSetLayoutBinding binds[kBindings]{};
        for (uint32_t b = 0; b < kBindings; ++b)
            binds[b] = {b, bindingType(b), 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = kBindings;
        dl.pBindings = binds;
        ok = ok && vkCreateDescriptorSetLayout(d, &dl, nullptr, &s->setLayout) == VK_SUCCESS;
        const VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6 * kSets},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * kSets},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * kSets}};
        VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dp.maxSets = kSets;
        dp.poolSizeCount = 3;
        dp.pPoolSizes = sizes;
        ok = ok && vkCreateDescriptorPool(d, &dp, nullptr, &s->pool) == VK_SUCCESS;
        VkDescriptorSetLayout layouts[kSets];
        std::fill(std::begin(layouts), std::end(layouts), s->setLayout);
        VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        da.descriptorPool = s->pool;
        da.descriptorSetCount = kSets;
        da.pSetLayouts = layouts;
        ok = ok && vkAllocateDescriptorSets(d, &da, s->sets) == VK_SUCCESS;
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &s->setLayout;
        ok = ok && vkCreatePipelineLayout(d, &pl, nullptr, &s->layout) == VK_SUCCESS;
        if (ok) {
            s->pipelines[0] = createPipeline(d, s->layout, shaderDir + "/volumetric_light_scatter.spv");
            s->pipelines[1] = createPipeline(d, s->layout, shaderDir + "/volumetric_light_integrate.spv");
        }
        s->status.available = ok && s->pipelines[0] && s->pipelines[1];
        if (!s->status.available)
            SCENE_LOG_WARN("[VolumetricLight] volumetric_light_*.spv missing or refused; plain fog is used");
    }
    if (!s->status.available) { skip("no_pipeline"); return false; }

    const VulkanRT::ImageHandle& transmittance = device.m_lutImages[0];
    const VulkanRT::ImageHandle& skyView = device.m_lutImages[1];
    if (!transmittance.view || !transmittance.sampler || !skyView.view || !skyView.sampler ||
        !device.m_aerialFroxelAtmosphereBuffer.buffer) { skip("no_sky_lut"); return false; }

    const bool cascades = light.sunShadowAtlas && light.sunShadowSampler && light.sunCascadeCount > 0;
    const bool clouds = light.cloudShadowMap && light.cloudShadowSampler && light.cloudShadowExtent > 0.0f;

    // ── Parameters ──────────────────────────────────────────────────────────
    ParamsGPU p{};
    p.camera = camera;
    std::memcpy(p.prevOrigin, s->previous.origin, sizeof(p.prevOrigin));
    std::memcpy(p.prevLowerLeft, s->previous.lowerLeft, sizeof(p.prevLowerLeft));
    std::memcpy(p.prevHorizontal, s->previous.horizontal, sizeof(p.prevHorizontal));
    std::memcpy(p.prevVertical, s->previous.vertical, sizeof(p.prevVertical));
    p.prevOrigin[3] = s->historyValid ? 1.0f : 0.0f;
    // Dust without a sun shadow is a flat glow through walls and trees; the
    // shafts are its only purpose, so an unshadowed frame draws none.
    p.dust[0] = cascades ? set.dust_density : 0.0f;
    p.dust[1] = set.dust_height_m;
    p.dust[2] = set.dust_falloff;
    p.dust[3] = set.dust_anisotropy;
    p.noise[0] = set.patchiness;
    p.noise[1] = 1.0f / (std::max)(set.patch_size_m, 0.5f);
    p.noise[2] = static_cast<float>(s->frame % 1024u);
    p.noise[3] = 0.92f;
    p.drift[0] = windDrift.x;
    p.drift[2] = windDrift.z;
    p.drift[3] = set.dust_gain;
    p.lightDir[0] = light.sunDir.x;
    p.lightDir[1] = light.sunDir.y;
    p.lightDir[2] = light.sunDir.z;
    p.lightDir[3] = cascades ? static_cast<float>(light.sunCascadeCount) : 0.0f;
    if (clouds) {
        p.cloud[0] = light.cloudShadowCenter[0];
        p.cloud[1] = light.cloudShadowCenter[1];
        p.cloud[2] = 1.0f / light.cloudShadowExtent;
        p.cloud[3] = 1.0f;
    }
    if (cascades) {
        p.shadow[0] = light.sunShadowTexel;
        p.shadow[1] = RayFusion::shadowCascadeTuning().sun_shadow_distance_m;
        std::memcpy(p.cascadeRect, light.sunCascadeRect, sizeof(p.cascadeRect));
        std::memcpy(p.cascade, light.sunCascadeViewProj, sizeof(p.cascade));
    }

    // ── Descriptors of this frame ───────────────────────────────────────────
    const uint32_t now = static_cast<uint32_t>(s->frame & 1u);
    const VkDescriptorSet descriptors = s->sets[s->frame % kSets];
    constexpr VkImageLayout kRead = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    constexpr VkImageLayout kGeneral = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorImageInfo images[kBindings]{};
    images[0] = {transmittance.sampler, transmittance.view, kRead};
    images[1] = {skyView.sampler, skyView.view, kRead};
    images[4] = cascades ? VkDescriptorImageInfo{light.sunShadowSampler, light.sunShadowAtlas, kRead}
                         : VkDescriptorImageInfo{s->compare, s->noShadow.view, kRead};
    images[5] = clouds ? VkDescriptorImageInfo{light.cloudShadowSampler, light.cloudShadowMap, kGeneral}
                       : images[0]; // never sampled: cloud.w = 0
    images[6] = {s->linear, s->scatter[now ^ 1u].view, kGeneral};
    images[7] = {VK_NULL_HANDLE, s->scatter[now].view, kGeneral};
    images[8] = {s->linear, s->scatter[now].view, kGeneral};
    images[9] = {VK_NULL_HANDLE, s->integrated.view, kGeneral};
    const VkDescriptorBufferInfo atmosphereInfo{device.m_aerialFroxelAtmosphereBuffer.buffer, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo paramsInfo{s->params.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[kBindings]{};
    for (uint32_t b = 0; b < kBindings; ++b) {
        writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet = descriptors;
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1;
        writes[b].descriptorType = bindingType(b);
        if (b == 2) writes[b].pBufferInfo = &atmosphereInfo;
        else if (b == 3) writes[b].pBufferInfo = &paramsInfo;
        else writes[b].pImageInfo = &images[b];
    }
    vkUpdateDescriptorSets(d, kBindings, writes, 0, nullptr);

    // ── Commands ────────────────────────────────────────────────────────────
    if (!s->noShadowReady) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = kRead;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = s->noShadow.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
        s->noShadowReady = true;
    }
    // The previous frame may still read the volumes and the parameters; the
    // cascade atlas and the cloud map were written earlier in this one.
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_TRANSFER_BIT,
                  VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                      VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                  VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    vkCmdUpdateBuffer(cmd, s->params.buffer, 0, sizeof(p), &p);
    memoryBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s->layout, 0, 1, &descriptors, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipelines[0]);
    vkCmdDispatch(cmd, (kGridX + 7) / 8, (kGridY + 7) / 8, (kGridZ + 3) / 4);
    memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s->pipelines[1]);
    vkCmdDispatch(cmd, (kGridX + 7) / 8, (kGridY + 7) / 8, 1);
    memoryBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

    s->previous = camera;
    s->historyValid = true;
    ++s->frame;
    s->status.drawn = true;
    s->status.reason = "drawn";
    s->status.sun_shadow = light.sunShadowSource;
    s->status.cascades = cascades ? light.sunCascadeCount : 0u;
    s->status.cloud_shadow = clouds;
    ++s->status.dispatches;
    return true;
}

void VolumetricLight::shutdown(VulkanRT::VulkanDevice& device) {
    VkDevice d = device.getDevice();
    if (d) {
        for (VkPipeline p : s->pipelines) if (p) vkDestroyPipeline(d, p, nullptr);
        if (s->layout) vkDestroyPipelineLayout(d, s->layout, nullptr);
        if (s->pool) vkDestroyDescriptorPool(d, s->pool, nullptr);
        if (s->setLayout) vkDestroyDescriptorSetLayout(d, s->setLayout, nullptr);
        if (s->compare) vkDestroySampler(d, s->compare, nullptr);
        if (s->linear) vkDestroySampler(d, s->linear, nullptr);
        if (s->noShadow.view) vkDestroyImageView(d, s->noShadow.view, nullptr);
        if (s->noShadow.image) vkDestroyImage(d, s->noShadow.image, nullptr);
        if (s->noShadow.memory) vkFreeMemory(d, s->noShadow.memory, nullptr);
        for (VulkanRT::ImageHandle* image : {&s->scatter[0], &s->scatter[1], &s->integrated})
            if (image->image || image->view) device.destroyImage(*image);
        if (s->params.buffer) device.destroyBuffer(s->params);
    }
    s = std::make_unique<State>();
}

} // namespace Backend
