#include "Backend/VulkanBackend.h"

namespace Backend {
bool VulkanBackendAdapter::ensureRasterObjectMotionImage(uint32_t width, uint32_t height) {
    auto& image = m_interactiveViewport.objectPreviousClipImage;
    if (image.image && image.width == width && image.height == height) {
        return true;
    }
    destroyRasterObjectMotionImage();
    image = m_device->createImage2D(width, height, VK_FORMAT_R16G16_SFLOAT,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    // Water V4 (W2b): the temporal passes keep this in their descriptor sets
    // also in frames without water, so it needs a valid layout from the start.
    auto& reactive = m_interactiveViewport.waterReactiveImage;
    reactive = m_device->createImage2D(width, height, VK_FORMAT_R8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    if (!image.image || !reactive.image) {
        return false;
    }
    VkCommandBuffer cmd = m_device->beginSingleTimeCommands();
    if (!cmd) {
        return false;
    }
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = reactive.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    m_device->endSingleTimeCommands(cmd);
    return true;
}

void VulkanBackendAdapter::destroyRasterObjectMotionImage() {
    for (auto* image : {&m_interactiveViewport.objectPreviousClipImage,
                        &m_interactiveViewport.waterReactiveImage}) {
        if (image->image) {
            m_device->destroyImage(*image);
            *image = {};
        }
    }
}
} // namespace Backend
