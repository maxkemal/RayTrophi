#pragma once

#include "Backend/VulkanBackend.h"
#include "PerfProfile.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

namespace Backend {

// The sampled D32 atlas stays unchanged. A device-local buffer holds only
// opaque depth, before skinned, cutout and camera-compacted draws. Restoring
// that depth first also erases a moving object's previous silhouette.
struct RasterShadowDepthCache {
    VulkanRT::BufferHandle depth{};
    VkRenderPass loadPass = VK_NULL_HANDLE;
    std::vector<uint64_t> signatures;

    static bool supported(VkPhysicalDevice gpu, uint32_t side) {
        const char* value = std::getenv("RT_SHADOW_STATIC_DEPTH");
        if (side < 4096 || (value && value[0] == '0')) {
            return false;
        }
        VkImageFormatProperties props{};
        const auto usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        return vkGetPhysicalDeviceImageFormatProperties(
                   gpu, VK_FORMAT_D32_SFLOAT, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                   usage, 0, &props) == VK_SUCCESS &&
               props.maxExtent.width >= side && props.maxExtent.height >= side;
    }

    // Sized to the whole atlas, so EVERY tile has a slot. A fixed 32 MiB held
    // 8 tiles of 1024^2: on the Full preset the 9th+ shadow face (RoadValley:
    // spot 13 on tile 9) never split, and an NPC under it redrew its whole
    // meadow every frame while the spots on lower tiles were restored.
    void create(VulkanRT::VulkanDevice& device, VkRenderPassCreateInfo pass, uint32_t atlasSide) {
        // Identical attachment format, samples and subpass. Existing pipelines
        // and framebuffer are compatible with a different load operation.
        VkAttachmentDescription attachment = *pass.pAttachments;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        pass.pAttachments = &attachment;
        if (vkCreateRenderPass(device.getDevice(), &pass, nullptr, &loadPass) != VK_SUCCESS) {
            loadPass = VK_NULL_HANDLE;
            return;
        }
        VulkanRT::BufferCreateInfo info{};
        info.size = VkDeviceSize(atlasSide) * atlasSide * sizeof(float);
        info.usage = VulkanRT::BufferUsage::TRANSFER_SRC | VulkanRT::BufferUsage::TRANSFER_DST;
        info.location = VulkanRT::MemoryLocation::GPU_ONLY;
        depth = device.createBuffer(info);
        if (!depth.buffer) {
            destroy(device);
        }
    }

    void destroy(VulkanRT::VulkanDevice& device) {
        if (depth.buffer) {
            device.destroyBuffer(depth);
            depth = {};
        }
        if (loadPass) {
            vkDestroyRenderPass(device.getDevice(), loadPass, nullptr);
            loadPass = VK_NULL_HANDLE;
        }
        signatures.clear();
    }

    void reset(uint32_t capacity, uint32_t tileSize) {
        const VkDeviceSize bytes = VkDeviceSize(tileSize) * tileSize * sizeof(float);
        const auto count = bytes ? (std::min)(VkDeviceSize(capacity), depth.size / bytes) : 0;
        signatures.assign(depth.buffer && loadPass ? count : 0, 0);
    }

    static VkBufferImageCopy region(uint32_t tile, uint32_t side, uint32_t columns) {
        VkBufferImageCopy copy{};
        copy.bufferOffset = VkDeviceSize(tile) * side * side * sizeof(float);
        copy.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        copy.imageOffset = {int32_t((tile % columns) * side), int32_t((tile / columns) * side), 0};
        copy.imageExtent = {side, side, 1};
        return copy;
    }

    // Issue a single copy per direction. Every region in a batch is disjoint.
    // Serialize transfer reads/writes of the shared backing store across frames,
    // including a quality change that remaps the same bytes to different tiles.
    void transfer(VkCommandBuffer cmd, VkImage atlas,
                  const std::vector<VkBufferImageCopy>& regions, bool restore) const {
        if (regions.empty()) {
            return;
        }
        RTPERF_FRAME_SCOPE(restore ? "raster.shadow.static_restore" : "raster.shadow.static_store");
        constexpr auto tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        constexpr auto attachment = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        const auto layout = restore ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                                    : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        VkImageMemoryBarrier image{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        image.image = atlas;
        image.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        image.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        image.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        image.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        image.newLayout = layout;
        image.srcAccessMask = attachment;
        image.dstAccessMask = restore ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_TRANSFER_READ_BIT;
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        memory.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        memory.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, tests | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             1, &memory, 0, nullptr, 1, &image);
        const auto count = static_cast<uint32_t>(regions.size());
        if (restore) {
            vkCmdCopyBufferToImage(cmd, depth.buffer, atlas, layout, count, regions.data());
        } else {
            vkCmdCopyImageToBuffer(cmd, atlas, layout, depth.buffer, count, regions.data());
        }
        image.oldLayout = layout;
        image.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        image.srcAccessMask = image.dstAccessMask;
        image.dstAccessMask = attachment;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, tests, 0,
                             0, nullptr, 0, nullptr, 1, &image);
    }
};

} // namespace Backend
