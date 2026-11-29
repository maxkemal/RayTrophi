#include "Backend/VulkanBackend.h"

namespace Backend {

void VulkanBackendAdapter::prepareRasterSkinnedMotionHistory() {
    if (!m_device || !m_rasterSkinnedMotionVariant) {
        return;
    }

    for (auto& [key, mesh] : m_rasterMeshes) {
        if (!mesh.hasSkinning || !mesh.rasterSkinPositionCopySource ||
            mesh.previousSkinPositionBuffer.buffer || !mesh.vertexBuffer.buffer) {
            continue;
        }
        VulkanRT::BufferCreateInfo info{};
        info.size = uint64_t(mesh.vertexCount) * sizeof(float) * 3;
        info.usage = VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
        info.category = VulkanRT::VramCategory::Geometry;
        mesh.previousSkinPositionBuffer = m_device->createBuffer(info);
        if (!mesh.previousSkinPositionBuffer.buffer) {
            mesh.rasterSkinPositionCopySource = false;
        }
    }
}

void VulkanBackendAdapter::recordRasterSkinnedMotionHistory(VkCommandBuffer cmd) {
    if (!m_rasterSkinnedMotionVariant) {
        return;
    }

    bool copied = false;
    for (const auto& [key, mesh] : m_rasterMeshes) {
        const auto generation = mesh.rasterSkinPaletteGeneration
            ? mesh.rasterSkinPaletteGeneration : m_rasterSkinGeneration;
        if (!mesh.previousSkinPositionBuffer.buffer ||
            (mesh.previousSkinPositionReady &&
             mesh.previousSkinPositionGeneration == generation)) {
            continue;
        }
        if (!copied) {
            VkMemoryBarrier before{};
            before.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            before.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &before, 0, nullptr, 0, nullptr);
            copied = true;
        }
        VkBufferCopy region{};
        region.size = mesh.previousSkinPositionBuffer.size;
        vkCmdCopyBuffer(cmd, mesh.vertexBuffer.buffer, mesh.previousSkinPositionBuffer.buffer,
                        1, &region);
    }

    if (copied) {
        VkMemoryBarrier after{};
        after.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        after.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                             0, 1, &after, 0, nullptr, 0, nullptr);
    }
}

void VulkanBackendAdapter::commitRasterSkinnedMotionHistory(bool submitted) {
    for (auto& [key, mesh] : m_rasterMeshes) {
        mesh.previousSkinPositionReady = submitted && mesh.previousSkinPositionBuffer.buffer;
        if (mesh.previousSkinPositionReady) {
            mesh.previousSkinPositionGeneration = mesh.rasterSkinPaletteGeneration
                ? mesh.rasterSkinPaletteGeneration : m_rasterSkinGeneration;
        }
    }
}

} // namespace Backend
