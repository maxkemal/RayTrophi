#pragma once

// Water V4 GPU lifetime helpers and the wave-buffer probe.
//
// Split out of WaterVulkanRenderer.cpp (2100+ lines) because both are about
// WHEN a GPU object may be touched, not about how water is drawn.

#include "Water/WaterInteractionQueue.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

namespace Water {

// ★★ Frame-fenced destruction. The raster viewport keeps up to
//   RasterViewportFrameRing::kSlotCount (2) frames in flight, and frame N is
//   recorded only after frame N - kSlotCount retired. An object referenced by
//   the command buffer recorded at counter F is therefore safe to destroy once
//   the counter reaches F + kRetireDelayFrames. Destroying it immediately
//   (river mesh rebuild, viewport resize) was use-after-free on the GPU (B9):
//   usually invisible, occasionally a device-lost that no log explains.
class WaterGpuRetireQueue {
public:
    static constexpr uint64_t kRetireDelayFrames = 3;

    void retireImage(VkImage image, VkImageView view, VkDeviceMemory memory, uint64_t frame);
    void retireBuffer(VkBuffer buffer, VkDeviceMemory memory, uint64_t frame);
    void retireFramebuffer(VkFramebuffer framebuffer, uint64_t frame);
    // Destroys everything whose fence point has passed.
    void collect(VkDevice device, uint64_t currentFrame);
    // Shutdown only: the caller has already drained the device.
    void destroyAll(VkDevice device);
    size_t pending() const { return items_.size(); }

private:
    struct Item {
        uint64_t frame = 0;
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
    };
    static void destroyItem(VkDevice device, Item& item);
    std::vector<Item> items_;
};

// Renderer-side helper owning the host-visible staging buffer.
class WaterWaveProbeReadback {
public:
    // Records the copy of layers [baseLayer, baseLayer + layers) of
    // `wavesImage` (GENERAL layout, res x res RGBA16F) if the mailbox has a
    // request. Returns true if recorded.
    bool recordIfRequested(VkDevice device,
                           VkPhysicalDevice physicalDevice,
                           VkCommandBuffer cmd,
                           VkImage wavesImage,
                           uint32_t resolution,
                           uint32_t baseLayer,
                           uint32_t layers,
                           uint64_t frame,
                           double timeSeconds,
                           float loopTimeSeconds,
                           uint64_t layoutVersion,
                           bool wavesComputedThisFrame);
    // Publishes the result once the recording frame has retired.
    void poll(uint64_t currentFrame);
    bool busy() const { return recorded_; }
    void destroy(VkDevice device);

private:
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    void* mapped_ = nullptr;
    VkDeviceSize size_ = 0;
    bool recorded_ = false;
    WaterWaveProbeResult pendingMeta_;
};

} // namespace Water
