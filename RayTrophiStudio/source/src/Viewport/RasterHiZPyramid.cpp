#include "Viewport/RasterHiZPyramid.h"
#include "Viewport/ViewportPipelineCache.h"

#include "Backend/VulkanBackend.h"
#include "globals.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <vector>

namespace Backend {

namespace {

constexpr uint32_t kMaxHiZMips = 14u;

uint32_t prevPow2(uint32_t v) {
    if (v <= 1u) return 1u;
    uint32_t p = 1u;
    while ((p << 1u) <= v) {
        p <<= 1u;
    }
    return p;
}

uint32_t calcMipLevels(uint32_t w, uint32_t h) {
    uint32_t m = 1u;
    uint32_t d = (std::max)(w, h);
    while (d > 1u && m < kMaxHiZMips) {
        d >>= 1u;
        ++m;
    }
    return m;
}

std::vector<uint32_t> loadHiZSpv(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) return {};
    const std::streamsize size = file.tellg();
    if (size <= 0 || (size % static_cast<std::streamsize>(sizeof(uint32_t))) != 0) return {};
    std::vector<uint32_t> buf(static_cast<size_t>(size) / sizeof(uint32_t));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(buf.data()), size)) return {};
    return buf;
}

uint32_t findMemoryType(VkPhysicalDevice phys, uint32_t typeBits, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeBits & (1u << i)) != 0u &&
            (memProps.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

struct PushConstants {
    uint32_t srcW;
    uint32_t srcH;
    uint32_t dstW;
    uint32_t dstH;
    uint32_t isFirstMip;
};

} // namespace

struct RasterHiZPyramid::Impl {
    VulkanRT::VulkanDevice* device = nullptr;

    VkPipeline            pipeline       = VK_NULL_HANDLE;
    VkPipelineLayout      pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout descLayout     = VK_NULL_HANDLE;
    VkDescriptorPool      descPool       = VK_NULL_HANDLE;
    VkSampler             sampler        = VK_NULL_HANDLE;

    VkImage        image     = VK_NULL_HANDLE;
    VkDeviceMemory memory    = VK_NULL_HANDLE;
    VkImageView    fullView  = VK_NULL_HANDLE;
    std::array<VkImageView, kMaxHiZMips> mipViews{};
    std::array<VkDescriptorSet, kMaxHiZMips> descSets{};

    VkImageView boundDepthView = VK_NULL_HANDLE;
    uint32_t mip0W = 0;
    uint32_t mip0H = 0;
    uint32_t mipLevels = 0;
    bool valid = false;

    void destroyImageResources() {
        if (!device) return;
        VkDevice vk = device->getDevice();
        if (vk == VK_NULL_HANDLE) return;
        for (uint32_t i = 0; i < kMaxHiZMips; ++i) {
            if (mipViews[i]) {
                vkDestroyImageView(vk, mipViews[i], nullptr);
                mipViews[i] = VK_NULL_HANDLE;
            }
        }
        if (fullView) {
            vkDestroyImageView(vk, fullView, nullptr);
            fullView = VK_NULL_HANDLE;
        }
        if (image) {
            vkDestroyImage(vk, image, nullptr);
            image = VK_NULL_HANDLE;
        }
        if (memory) {
            vkFreeMemory(vk, memory, nullptr);
            memory = VK_NULL_HANDLE;
        }
        boundDepthView = VK_NULL_HANDLE;
        mip0W = 0;
        mip0H = 0;
        mipLevels = 0;
        valid = false;
    }
};

RasterHiZPyramid::RasterHiZPyramid() : impl_(std::make_unique<Impl>()) {}
RasterHiZPyramid::~RasterHiZPyramid() { destroy(); }

bool RasterHiZPyramid::isReady() const {
    return impl_->pipeline != VK_NULL_HANDLE && impl_->fullView != VK_NULL_HANDLE &&
           impl_->sampler != VK_NULL_HANDLE;
}

bool RasterHiZPyramid::isValid() const {
    return isReady() && impl_->valid;
}

void RasterHiZPyramid::invalidate() {
    impl_->valid = false;
    // Resizes can keep the same mip dimensions and recycle the depth view handle.
    // Force a fresh mip-zero descriptor on the next build after the frame drain.
    impl_->boundDepthView = VK_NULL_HANDLE;
}

void* RasterHiZPyramid::imageView() const { return impl_->fullView; }
void* RasterHiZPyramid::sampler() const { return impl_->sampler; }
uint32_t RasterHiZPyramid::mip0Width() const { return impl_->mip0W; }
uint32_t RasterHiZPyramid::mip0Height() const { return impl_->mip0H; }
uint32_t RasterHiZPyramid::mipLevels() const { return impl_->mipLevels; }

bool RasterHiZPyramid::ensure(VulkanRT::VulkanDevice& device,
                              const std::string& shaderDir,
                              uint32_t srcWidth,
                              uint32_t srcHeight) {
    if (srcWidth == 0 || srcHeight == 0) return false;
    if (impl_->device && impl_->device != &device) {
        destroy();
    }
    impl_->device = &device;
    VkDevice vk = device.getDevice();
    if (vk == VK_NULL_HANDLE) return false;

    // 1. One-time pipeline + sampler + descriptor pool
    if (impl_->pipeline == VK_NULL_HANDLE) {
        const std::string spvPath = shaderDir + "/hiz_build.spv";
        std::vector<uint32_t> spv = loadHiZSpv(spvPath);
        if (spv.empty()) {
            SCENE_LOG_WARN("[RasterHiZ] hiz_build.spv okunamadi: " + spvPath +
                           " -- Hi-Z occlusion culling kapali kalacak.");
            return false;
        }

        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.minLod = 0.0f;
        sci.maxLod = static_cast<float>(kMaxHiZMips);
        if (vkCreateSampler(vk, &sci, nullptr, &impl_->sampler) != VK_SUCCESS) {
            destroy();
            return false;
        }

        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dli.bindingCount = 2;
        dli.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(vk, &dli, nullptr, &impl_->descLayout) != VK_SUCCESS) {
            destroy();
            return false;
        }

        VkDescriptorPoolSize sizes[2] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxHiZMips},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxHiZMips},
        };
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.poolSizeCount = 2;
        dpi.pPoolSizes = sizes;
        dpi.maxSets = kMaxHiZMips;
        if (vkCreateDescriptorPool(vk, &dpi, nullptr, &impl_->descPool) != VK_SUCCESS) {
            destroy();
            return false;
        }

        std::array<VkDescriptorSetLayout, kMaxHiZMips> layouts{};
        layouts.fill(impl_->descLayout);
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = impl_->descPool;
        dsai.descriptorSetCount = kMaxHiZMips;
        dsai.pSetLayouts = layouts.data();
        if (vkAllocateDescriptorSets(vk, &dsai, impl_->descSets.data()) != VK_SUCCESS) {
            destroy();
            return false;
        }

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstants)};
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &impl_->descLayout;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(vk, &pli, nullptr, &impl_->pipelineLayout) != VK_SUCCESS) {
            destroy();
            return false;
        }

        VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smi.codeSize = spv.size() * sizeof(uint32_t);
        smi.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(vk, &smi, nullptr, &sm) != VK_SUCCESS) {
            destroy();
            return false;
        }

        VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpi.layout = impl_->pipelineLayout;
        cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = sm;
        cpi.stage.pName = "main";
        const VkResult r = vkCreateComputePipelines(
            vk, Backend::currentViewportPipelineCache(vk), 1, &cpi, nullptr, &impl_->pipeline);
        if (r == VK_SUCCESS) {
            Backend::markViewportPipelineCacheDirty(vk);
        }
        vkDestroyShaderModule(vk, sm, nullptr);
        if (r != VK_SUCCESS) {
            SCENE_LOG_WARN("[RasterHiZ] compute pipeline olusturulamadi.");
            destroy();
            return false;
        }
    }

    // 2. Pyramid image (recreated on viewport resize)
    const uint32_t targetW = (std::min)(prevPow2(srcWidth), 4096u);
    const uint32_t targetH = (std::min)(prevPow2(srcHeight), 4096u);
    if (impl_->image != VK_NULL_HANDLE && impl_->mip0W == targetW && impl_->mip0H == targetH) {
        return true;
    }

    if (impl_->image != VK_NULL_HANDLE) {
        device.waitIdle();
        impl_->destroyImageResources();
    }

    const uint32_t mips = calcMipLevels(targetW, targetH);
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R32_SFLOAT;
    ici.extent = {targetW, targetH, 1u};
    ici.mipLevels = mips;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(vk, &ici, nullptr, &impl_->image) != VK_SUCCESS) {
        impl_->destroyImageResources();
        return false;
    }

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(vk, impl_->image, &req);
    const uint32_t memType =
        findMemoryType(device.getPhysicalDevice(), req.memoryTypeBits,
                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memType == UINT32_MAX) {
        impl_->destroyImageResources();
        return false;
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = memType;
    if (vkAllocateMemory(vk, &mai, nullptr, &impl_->memory) != VK_SUCCESS ||
        vkBindImageMemory(vk, impl_->image, impl_->memory, 0) != VK_SUCCESS) {
        impl_->destroyImageResources();
        return false;
    }

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = impl_->image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = VK_FORMAT_R32_SFLOAT;
    vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vci.subresourceRange.baseMipLevel = 0;
    vci.subresourceRange.levelCount = mips;
    vci.subresourceRange.baseArrayLayer = 0;
    vci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(vk, &vci, nullptr, &impl_->fullView) != VK_SUCCESS) {
        impl_->destroyImageResources();
        return false;
    }

    for (uint32_t m = 0; m < mips; ++m) {
        vci.subresourceRange.baseMipLevel = m;
        vci.subresourceRange.levelCount = 1;
        if (vkCreateImageView(vk, &vci, nullptr, &impl_->mipViews[m]) != VK_SUCCESS) {
            impl_->destroyImageResources();
            return false;
        }
    }

    // Bind mip-to-mip descriptors for m >= 1 (mip 0 srcTex is bound on recordBuild).
    for (uint32_t m = 1; m < mips; ++m) {
        VkDescriptorImageInfo srcInfo{
            impl_->sampler, impl_->mipViews[m - 1], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo dstInfo{
            VK_NULL_HANDLE, impl_->mipViews[m], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = impl_->descSets[m];
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[0].pImageInfo = &srcInfo;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = impl_->descSets[m];
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[1].pImageInfo = &dstInfo;
        vkUpdateDescriptorSets(vk, 2, writes, 0, nullptr);
    }

    impl_->mip0W = targetW;
    impl_->mip0H = targetH;
    impl_->mipLevels = mips;
    impl_->valid = false;
    return true;
}

void RasterHiZPyramid::recordBuild(void* commandBuffer,
                                   void* depthImagePtr,
                                   void* depthImageViewPtr,
                                   uint32_t srcWidth,
                                   uint32_t srcHeight) {
    if (!isReady() || !commandBuffer || !depthImagePtr || !depthImageViewPtr) return;
    VkCommandBuffer cmd = static_cast<VkCommandBuffer>(commandBuffer);
    VkImage depthImg = static_cast<VkImage>(depthImagePtr);
    VkImageView depthView = static_cast<VkImageView>(depthImageViewPtr);
    VkDevice vk = impl_->device->getDevice();

    // Update mip 0 descriptors when the viewport depth view changes.
    if (impl_->boundDepthView != depthView) {
        VkDescriptorImageInfo srcInfo{
            impl_->sampler, depthView, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
        VkDescriptorImageInfo dstInfo{
            VK_NULL_HANDLE, impl_->mipViews[0], VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = impl_->descSets[0];
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[0].pImageInfo = &srcInfo;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = impl_->descSets[0];
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[1].pImageInfo = &dstInfo;
        vkUpdateDescriptorSets(vk, 2, writes, 0, nullptr);
        impl_->boundDepthView = depthView;
    }

    auto imgBarrier = [&](VkImage img, VkImageAspectFlags aspect,
                          uint32_t baseMip, uint32_t levelCount,
                          VkImageLayout oldL, VkImageLayout newL,
                          VkAccessFlags srcA, VkAccessFlags dstA,
                          VkPipelineStageFlags srcS, VkPipelineStageFlags dstS) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = srcA;
        b.dstAccessMask = dstA;
        b.oldLayout = oldL;
        b.newLayout = newL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {aspect, baseMip, levelCount, 0u, 1u};
        vkCmdPipelineBarrier(cmd, srcS, dstS, 0, 0, nullptr, 0, nullptr, 1, &b);
    };

    // 1. Transition depthImage -> read-only, and all Hi-Z mips -> GENERAL.
    imgBarrier(depthImg, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
               VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    imgBarrier(impl_->image, VK_IMAGE_ASPECT_COLOR_BIT, 0, impl_->mipLevels,
               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
               VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeline);

    // 2. Dispatch each mip sequentially: mip 0 from depthImage, mip m from mip m-1.
    uint32_t prevW = srcWidth;
    uint32_t prevH = srcHeight;
    uint32_t curW = impl_->mip0W;
    uint32_t curH = impl_->mip0H;
    for (uint32_t m = 0; m < impl_->mipLevels; ++m) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipelineLayout,
                                0, 1, &impl_->descSets[m], 0, nullptr);
        const PushConstants pc{prevW, prevH, curW, curH, m == 0u ? 1u : 0u};
        vkCmdPushConstants(cmd, impl_->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (curW + 7u) / 8u, (curH + 7u) / 8u, 1u);

        imgBarrier(impl_->image, VK_IMAGE_ASPECT_COLOR_BIT, m, 1,
                   VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        prevW = curW;
        prevH = curH;
        curW = (std::max)(1u, curW >> 1u);
        curH = (std::max)(1u, curH >> 1u);
    }

    // 3. Restore depthImage to attachment layout for TAA / Post passes.
    imgBarrier(depthImg, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1,
               VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
               VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
               VK_ACCESS_SHADER_READ_BIT,
               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
               VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);

    impl_->valid = true;
}

void RasterHiZPyramid::destroy() {
    if (!impl_ || !impl_->device) {
        if (impl_) impl_->device = nullptr;
        return;
    }
    VkDevice vk = impl_->device->getDevice();
    impl_->destroyImageResources();
    if (vk != VK_NULL_HANDLE) {
        if (impl_->pipeline)       vkDestroyPipeline(vk, impl_->pipeline, nullptr);
        if (impl_->pipelineLayout) vkDestroyPipelineLayout(vk, impl_->pipelineLayout, nullptr);
        if (impl_->descLayout)     vkDestroyDescriptorSetLayout(vk, impl_->descLayout, nullptr);
        if (impl_->descPool)       vkDestroyDescriptorPool(vk, impl_->descPool, nullptr);
        if (impl_->sampler)        vkDestroySampler(vk, impl_->sampler, nullptr);
    }
    impl_->pipeline = VK_NULL_HANDLE;
    impl_->pipelineLayout = VK_NULL_HANDLE;
    impl_->descLayout = VK_NULL_HANDLE;
    impl_->descPool = VK_NULL_HANDLE;
    impl_->sampler = VK_NULL_HANDLE;
    impl_->descSets.fill(VK_NULL_HANDLE);
    impl_->device = nullptr;
}

} // namespace Backend
