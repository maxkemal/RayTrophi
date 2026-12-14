#include "Viewport/RasterInstanceUpload.h"

#include "Backend/VulkanBackend.h"
#include "Backend/VulkanFailureReporting.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace Backend {

struct RasterGlobalInstanceBuffer::Impl {
    struct DirtyRange {
        uint32_t offset = 0;
        uint32_t count = 0;
    };

    VulkanRT::VulkanDevice* device = nullptr;
    std::array<VulkanRT::BufferHandle, kSlotCount> buffers{};
    std::array<void*, kSlotCount> mapped{};
    std::vector<float> cpuShadow;
    std::array<std::vector<DirtyRange>, kSlotCount> dirtyRanges{};
    std::array<bool, kSlotCount> fullDirty{{true, true}};
    uint32_t activeSlot = 0;
    uint64_t uploadBytes = 0;

    VulkanRT::BufferHandle previous;
    bool previousValid = false;
    bool dirtySinceLastRecord = true;
    bool previousDiffers = true;
    uint32_t capacity = 0;   // in instances

    void markDirtyAllSlots(uint32_t offset, uint32_t count) {
        if (count == 0) return;
        for (uint32_t s = 0; s < kSlotCount; ++s) {
            if (fullDirty[s]) continue;
            auto& ranges = dirtyRanges[s];
            if (!ranges.empty() &&
                ranges.back().offset + ranges.back().count == offset) {
                ranges.back().count += count;
            } else {
                ranges.push_back({offset, count});
                if (ranges.size() > 1024u) {
                    fullDirty[s] = true;
                    ranges.clear();
                }
            }
        }
    }
};

RasterGlobalInstanceBuffer::RasterGlobalInstanceBuffer()
    : impl_(std::make_unique<Impl>()) {}

RasterGlobalInstanceBuffer::~RasterGlobalInstanceBuffer() {
    destroy();
}

bool RasterGlobalInstanceBuffer::ensure(VulkanRT::VulkanDevice& device,
                                        uint32_t instanceCount) {
    if (instanceCount == 0) return true;

    // Already big enough — no-op.
    if (impl_->device == &device &&
        impl_->buffers[0].buffer &&
        impl_->buffers[1].buffer &&
        impl_->capacity >= instanceCount) {
        return true;
    }

    // Geometric growth: max(requested, oldCapacity * 1.5) — same pattern as RT
    // instance source buffers. Never shrink.
    const uint32_t newCapacity = (std::max)(
        instanceCount,
        static_cast<uint32_t>(impl_->capacity + impl_->capacity / 2u));

    const VkDeviceSize requiredBytes =
        static_cast<VkDeviceSize>(newCapacity) * kInstanceStride;

    // Tear down old buffers first.
    if (impl_->previous.buffer) {
        device.destroyBuffer(impl_->previous);
        impl_->previous = {};
    }
    impl_->previousValid = false;
    impl_->dirtySinceLastRecord = true;
    impl_->previousDiffers = true;
    for (uint32_t s = 0; s < kSlotCount; ++s) {
        if (impl_->buffers[s].buffer) {
            if (impl_->mapped[s]) {
                device.unmapBuffer(impl_->buffers[s]);
                impl_->mapped[s] = nullptr;
            }
            device.destroyBuffer(impl_->buffers[s]);
            impl_->buffers[s] = VulkanRT::BufferHandle{};
        }
        impl_->dirtyRanges[s].clear();
        impl_->fullDirty[s] = true;
    }

    VulkanRT::BufferCreateInfo ci{};
    ci.size        = requiredBytes;
    // ★ STORAGE: GPU culling compute shader'i (raster_cull.comp) bu buffer'i
    //   kaynak matris dizisi olarak OKUR. Bu biti dusurursen descriptor
    //   yazimi gecersiz olur ve culling sessizce kurulamaz.
    ci.usage       = VulkanRT::BufferUsage::VERTEX |
                     VulkanRT::BufferUsage::STORAGE |
                     VulkanRT::BufferUsage::TRANSFER_SRC |
                     VulkanRT::BufferUsage::TRANSFER_DST;
    // ★ CPU_TO_GPU = HOST_VISIBLE | HOST_COHERENT: per-slot persistently
    // mapped buffers flushed once the frame ring acquires an idle slot.
    ci.location    = VulkanRT::MemoryLocation::CPU_TO_GPU;
    ci.initialData = nullptr;

    for (uint32_t s = 0; s < kSlotCount; ++s) {
        impl_->buffers[s] = device.createBuffer(ci);
        if (!impl_->buffers[s].buffer) {
            destroy();
            return false;
        }
        impl_->mapped[s] = device.mapBuffer(impl_->buffers[s]);
        if (!impl_->mapped[s]) {
            destroy();
            return false;
        }
        std::memset(impl_->mapped[s], 0, requiredBytes);
    }

    impl_->cpuShadow.assign(static_cast<size_t>(newCapacity) * 16u, 0.0f);
    impl_->capacity = newCapacity;
    impl_->device   = &device;
    impl_->activeSlot = 0;

    ci.usage = VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::STORAGE |
        VulkanRT::BufferUsage::TRANSFER_DST;
    ci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    impl_->previous = device.createBuffer(ci);
    return true;
}

void* RasterGlobalInstanceBuffer::previousBuffer() const {
    const uint32_t s = impl_->activeSlot % kSlotCount;
    return impl_->previousValid && impl_->previous.buffer ?
        impl_->previous.buffer : impl_->buffers[s].buffer;
}

bool RasterGlobalInstanceBuffer::previousValid() const {
    return impl_->previousValid && impl_->previous.buffer;
}

bool RasterGlobalInstanceBuffer::hasMotion() const {
    return impl_ && impl_->previousDiffers;
}

void RasterGlobalInstanceBuffer::invalidatePrevious() {
    impl_->previousValid = false;
    impl_->dirtySinceLastRecord = true;
    impl_->previousDiffers = true;
}

void RasterGlobalInstanceBuffer::recordPrevious(void* commandBuffer) {
    const uint32_t s = impl_->activeSlot % kSlotCount;
    if (!impl_->previous.buffer || !impl_->buffers[s].buffer || !commandBuffer) {
        return;
    }
    if (impl_->previousValid && !impl_->dirtySinceLastRecord) {
        impl_->previousDiffers = false;
        return;
    }
    const auto cmd = static_cast<VkCommandBuffer>(commandBuffer);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
    VkBufferCopy copy{0, 0, impl_->buffers[s].size};
    vkCmdCopyBuffer(cmd, impl_->buffers[s].buffer, impl_->previous.buffer, 1, &copy);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &barrier, 0, nullptr, 0, nullptr);
    impl_->previousValid = true;
    impl_->dirtySinceLastRecord = false;
    impl_->previousDiffers = false;
}

void RasterGlobalInstanceBuffer::write(uint32_t instanceOffset,
                                       const float* matrices4x4,
                                       uint32_t count) {
    if (impl_->cpuShadow.empty() || count == 0 || !matrices4x4) return;
    if (instanceOffset + count > impl_->capacity) return;

    float* dst = impl_->cpuShadow.data() + static_cast<size_t>(instanceOffset) * 16u;
    std::memcpy(dst, matrices4x4, static_cast<size_t>(count) * kInstanceStride);
    impl_->markDirtyAllSlots(instanceOffset, count);
    impl_->dirtySinceLastRecord = true;
    impl_->previousDiffers = true;
}

void RasterGlobalInstanceBuffer::zero(uint32_t instanceOffset,
                                      uint32_t count) {
    if (impl_->cpuShadow.empty() || count == 0) return;
    if (instanceOffset + count > impl_->capacity) return;

    float* dst = impl_->cpuShadow.data() + static_cast<size_t>(instanceOffset) * 16u;
    std::memset(dst, 0, static_cast<size_t>(count) * kInstanceStride);
    impl_->markDirtyAllSlots(instanceOffset, count);
    impl_->dirtySinceLastRecord = true;
    impl_->previousDiffers = true;
}

uint64_t RasterGlobalInstanceBuffer::takeUploadBytes() {
    const uint64_t bytes = impl_->uploadBytes;
    impl_->uploadBytes = 0;
    return bytes;
}

void RasterGlobalInstanceBuffer::flushSlot(uint32_t slot) {
    if (g_vulkan_device_lost) {
        return;
    }
    const uint32_t s = slot % kSlotCount;
    impl_->activeSlot = s;
    if (!impl_->mapped[s] || impl_->cpuShadow.empty()) return;

    if (impl_->fullDirty[s]) {
        std::memcpy(impl_->mapped[s], impl_->cpuShadow.data(),
                    static_cast<size_t>(impl_->capacity) * kInstanceStride);
        impl_->uploadBytes += static_cast<uint64_t>(impl_->capacity) * kInstanceStride;
        impl_->fullDirty[s] = false;
        impl_->dirtyRanges[s].clear();
        return;
    }

    for (const auto& range : impl_->dirtyRanges[s]) {
        if (range.count == 0 || range.offset + range.count > impl_->capacity) continue;
        void* dst = static_cast<uint8_t*>(impl_->mapped[s]) +
                    static_cast<size_t>(range.offset) * kInstanceStride;
        const float* src = impl_->cpuShadow.data() + static_cast<size_t>(range.offset) * 16u;
        std::memcpy(dst, src, static_cast<size_t>(range.count) * kInstanceStride);
        impl_->uploadBytes += static_cast<uint64_t>(range.count) * kInstanceStride;
    }
    impl_->dirtyRanges[s].clear();
}

void RasterGlobalInstanceBuffer::flushAllSlots() {
    for (uint32_t s = 0; s < kSlotCount; ++s) {
        flushSlot(s);
    }
    impl_->activeSlot = 0;
}

void* RasterGlobalInstanceBuffer::vkBuffer() const {
    return impl_->buffers[impl_->activeSlot % kSlotCount].buffer;
}

void* RasterGlobalInstanceBuffer::vkBuffer(uint32_t slot) const {
    return impl_->buffers[slot % kSlotCount].buffer;
}

uint32_t RasterGlobalInstanceBuffer::activeSlot() const {
    return impl_->activeSlot;
}

uint32_t RasterGlobalInstanceBuffer::capacity() const {
    return impl_->capacity;
}

bool RasterGlobalInstanceBuffer::isReady() const {
    return impl_->mapped[0] != nullptr && impl_->buffers[0].buffer != nullptr &&
           impl_->mapped[1] != nullptr && impl_->buffers[1].buffer != nullptr;
}

void RasterGlobalInstanceBuffer::destroy() {
    if (!impl_) return;
    if (impl_->previous.buffer && impl_->device) {
        impl_->device->destroyBuffer(impl_->previous);
        impl_->previous = {};
    }
    impl_->previousValid = false;
    impl_->dirtySinceLastRecord = true;
    impl_->previousDiffers = true;
    for (uint32_t s = 0; s < kSlotCount; ++s) {
        if (impl_->buffers[s].buffer && impl_->device) {
            if (impl_->mapped[s]) {
                impl_->device->unmapBuffer(impl_->buffers[s]);
                impl_->mapped[s] = nullptr;
            }
            impl_->device->destroyBuffer(impl_->buffers[s]);
            impl_->buffers[s] = VulkanRT::BufferHandle{};
        }
        impl_->dirtyRanges[s].clear();
        impl_->fullDirty[s] = true;
    }
    impl_->cpuShadow.clear();
    impl_->activeSlot = 0;
    impl_->capacity = 0;
    impl_->device   = nullptr;
}

} // namespace Backend
