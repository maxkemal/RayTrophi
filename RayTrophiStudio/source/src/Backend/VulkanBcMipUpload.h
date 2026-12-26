#pragma once
#include "MaterialImageIdentity.h"

#include "Backend/VulkanBackend.h"
#include "Backend/WetPaintTexturePolicy.h"
#include <algorithm>
#include <cstring>
#include "TextureBcMip.h"
#include "TextureCompressionCache.h"

namespace VulkanBcMip {

inline uint32_t dxgi(VkFormat format) {
    switch (format) {
        case VK_FORMAT_BC4_UNORM_BLOCK: return 80;
        case VK_FORMAT_BC5_UNORM_BLOCK: return 83;
        case VK_FORMAT_BC7_UNORM_BLOCK: return 98;
        case VK_FORMAT_BC7_SRGB_BLOCK: return 99;
        default: return 0;
    }
}

struct Payload {
    VkFormat format = VK_FORMAT_UNDEFINED;
    std::vector<uint8_t> bytes;

    bool read(const TextureCompressedCacheCandidate& candidate,
              bool srgb, uint32_t width, uint32_t height) {
        const auto target = candidate.target;
        if (srgb && target != TextureCompressionTarget::BC7) {
            return false;
        }
        switch (target) {
            case TextureCompressionTarget::BC4:
                format = VK_FORMAT_BC4_UNORM_BLOCK;
                break;
            case TextureCompressionTarget::BC5:
                format = VK_FORMAT_BC5_UNORM_BLOCK;
                break;
            case TextureCompressionTarget::BC7:
                format = srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK;
                break;
            default:
                return false;
        }
        if (candidate.embeddedBlocks) {
            const auto layout = TextureBcMip::layout(width, height, dxgi(format));
            if (!layout.count || candidate.embeddedBlocks->size() != layout.bytes) {
                return false;
            }
            bytes = *candidate.embeddedBlocks;
            return true;
        }
        return TextureBcMip::validFile(candidate.ddsPath, width, height, dxgi(format), &bytes);
    }
};

inline bool supported(VkPhysicalDevice gpu, VkFormat format) {
    VkPhysicalDeviceFeatures core{};
    vkGetPhysicalDeviceFeatures(gpu, &core);
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(gpu, format, &props);
    constexpr VkFormatFeatureFlags required = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    return core.textureCompressionBC && (props.optimalTilingFeatures & required) == required;
}

// Keep the existing colour keys. Linear packed channels can become independent BC images.
inline uint64_t key(const Texture* texture, TextureType type, bool linear, bool single) {
    if (texture && texture->source_content_id) {
        return MaterialImageIdentity::key(texture, type, linear, single);
    }
    const uint64_t uid = texture ? texture->m_uid : 0;
    const uint64_t semantic = linear && Backend::allowCompactPaintTexture(texture)
        ? static_cast<uint64_t>(type) : 0;
    return (uid << 2) | (linear ? 1ull : 0ull) | (single ? 2ull : 0ull) | (semantic << 56);
}

inline TextureType scalarType(TextureType type, int overrideChannel) {
    // A custom channel cannot be recovered from the automatic BC4 extraction.
    return overrideChannel ? TextureType::Unknown : type;
}

template<class Material, class Images>
void setChannelFlags(Material& material, const Images& images, bool opacityAlpha) {
    const auto format = [&](uint32_t id) {
        const auto it = images.find(id);
        return it == images.end() ? VK_FORMAT_UNDEFINED : it->second.format;
    };
    const auto red = [](VkFormat f) {
        return f == VK_FORMAT_BC4_UNORM_BLOCK || f == VK_FORMAT_R8_UNORM;
    };
    material.flags &= ~(15u << 8);
    if (opacityAlpha && !red(format(material.opacity_tex))) {
        material.flags |= 1u << 8;
    }
    if (red(format(material.roughness_tex))) {
        material.flags |= 1u << 9;
    }
    if (red(format(material.metallic_tex))) {
        material.flags |= 1u << 10;
    }
    const auto normal = format(material.normal_tex);
    if (normal == VK_FORMAT_BC5_UNORM_BLOCK || normal == VK_FORMAT_R8G8_UNORM) {
        material.flags |= 1u << 11;
    }
}

// createImage2DWithMips has already transitioned the entire view to TRANSFER_DST.
inline bool upload(VulkanRT::VulkanDevice& device, const void* data, uint64_t size,
                   uint32_t width, uint32_t height, VkFormat format, VkCommandBuffer batch,
                   VulkanRT::ImageHandle& image, VulkanRT::BufferHandle& staging) {
    const auto chain = TextureBcMip::layout(width, height, dxgi(format));
    if (!chain.count || chain.bytes != size || !supported(device.getPhysicalDevice(), format)) {
        return false;
    }
    VulkanRT::BufferCreateInfo ci{};
    ci.size = size;
    ci.usage = VulkanRT::BufferUsage::TRANSFER_SRC;
    ci.location = VulkanRT::MemoryLocation::CPU_TO_GPU;
    staging = device.createBuffer(ci);
    if (!staging.buffer) {
        return false;
    }
    void* mapped = device.mapBuffer(staging);
    if (!mapped) {
        device.destroyBuffer(staging);
        return false;
    }
    std::memcpy(mapped, data, static_cast<size_t>(size));
    device.unmapBuffer(staging);
    image = device.createImage2DWithMips(width, height, chain.count, format,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    if (!image.image) {
        device.destroyBuffer(staging);
        return false;
    }
    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler.maxLod = static_cast<float>(chain.count - 1);
    const auto& caps = device.getCapabilities();
    if (caps.supportsSamplerAnisotropy && chain.count > 1) {
        sampler.anisotropyEnable = VK_TRUE;
        sampler.maxAnisotropy = std::clamp(caps.maxSamplerAnisotropy, 1.0f, 8.0f);
    }
    if (vkCreateSampler(device.getDevice(), &sampler, nullptr, &image.sampler) != VK_SUCCESS) {
        device.destroyImage(image);
        device.destroyBuffer(staging);
        return false;
    }
    VkCommandBuffer cmd = batch ? batch : device.beginSingleTimeCommands();
    if (!cmd) {
        device.destroyImage(image);
        device.destroyBuffer(staging);
        return false;
    }
    std::array<VkBufferImageCopy, 15> copies{};
    for (uint32_t i = 0; i < chain.count; ++i) {
        const auto& level = chain.levels[i];
        copies[i].bufferOffset = level.offset;
        copies[i].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i, 0, 1};
        copies[i].imageExtent = {level.width, level.height, 1};
    }
    vkCmdCopyBufferToImage(cmd, staging.buffer, image.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, chain.count, copies.data());
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, chain.count, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    if (!batch) {
        device.endSingleTimeCommands(cmd);
    }
    return true;
}

} // namespace VulkanBcMip
