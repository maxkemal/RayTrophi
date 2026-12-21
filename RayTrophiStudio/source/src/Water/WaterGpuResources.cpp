#include "Water/WaterGpuResources.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace Water {

// ------------------------------------------------------------ retire queue

void WaterGpuRetireQueue::retireImage(VkImage image, VkImageView view, VkDeviceMemory memory,
                                      uint64_t frame) {
    if (image == VK_NULL_HANDLE && view == VK_NULL_HANDLE && memory == VK_NULL_HANDLE) return;
    Item it;
    it.frame = frame;
    it.image = image;
    it.view = view;
    it.memory = memory;
    items_.push_back(it);
}

void WaterGpuRetireQueue::retireBuffer(VkBuffer buffer, VkDeviceMemory memory, uint64_t frame) {
    if (buffer == VK_NULL_HANDLE && memory == VK_NULL_HANDLE) return;
    Item it;
    it.frame = frame;
    it.buffer = buffer;
    it.memory = memory;
    items_.push_back(it);
}

void WaterGpuRetireQueue::retireFramebuffer(VkFramebuffer framebuffer, uint64_t frame) {
    if (framebuffer == VK_NULL_HANDLE) return;
    Item it;
    it.frame = frame;
    it.framebuffer = framebuffer;
    items_.push_back(it);
}

void WaterGpuRetireQueue::destroyItem(VkDevice device, Item& it) {
    if (it.framebuffer != VK_NULL_HANDLE) vkDestroyFramebuffer(device, it.framebuffer, nullptr);
    if (it.view != VK_NULL_HANDLE) vkDestroyImageView(device, it.view, nullptr);
    if (it.image != VK_NULL_HANDLE) vkDestroyImage(device, it.image, nullptr);
    if (it.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, it.buffer, nullptr);
    if (it.memory != VK_NULL_HANDLE) vkFreeMemory(device, it.memory, nullptr);
    it = Item{};
}

void WaterGpuRetireQueue::collect(VkDevice device, uint64_t currentFrame) {
    if (device == VK_NULL_HANDLE) return;
    auto keep = items_.begin();
    for (auto it = items_.begin(); it != items_.end(); ++it) {
        if (it->frame + kRetireDelayFrames <= currentFrame) {
            destroyItem(device, *it);
        } else {
            *keep++ = *it;
        }
    }
    items_.erase(keep, items_.end());
}

void WaterGpuRetireQueue::destroyAll(VkDevice device) {
    if (device != VK_NULL_HANDLE) {
        for (Item& it : items_) destroyItem(device, it);
    }
    items_.clear();
}

// ------------------------------------------------------------ wave probe

namespace {

float halfToFloat(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal: normalise.
            int e = -1;
            uint32_t m = mant;
            do {
                ++e;
                m <<= 1;
            } while ((m & 0x0400u) == 0);
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint32_t findHostMemoryType(VkPhysicalDevice phys, uint32_t typeFilter) {
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &props);
    const VkMemoryPropertyFlags want =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want) {
            return i;
        }
    }
    return UINT32_MAX;
}

} // namespace

bool WaterWaveProbeReadback::recordIfRequested(VkDevice device,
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
                                               bool wavesComputedThisFrame) {
    if (recorded_ || cmd == VK_NULL_HANDLE || wavesImage == VK_NULL_HANDLE) return false;
    WaterWaveProbeMailbox& box = WaterWaveProbeMailbox::global();
    uint64_t request = 0;
    if (!box.takeRequest(request)) return false;

    const VkDeviceSize needed =
        static_cast<VkDeviceSize>(resolution) * resolution * layers * 4u * sizeof(uint16_t);
    if (buffer_ == VK_NULL_HANDLE || size_ < needed) {
        destroy(device);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = needed;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bci, nullptr, &buffer_) != VK_SUCCESS) {
            buffer_ = VK_NULL_HANDLE;
            box.fail("wave probe: staging buffer creation failed");
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, buffer_, &req);
        const uint32_t type = findHostMemoryType(physicalDevice, req.memoryTypeBits);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        if (type == UINT32_MAX || vkAllocateMemory(device, &ai, nullptr, &memory_) != VK_SUCCESS) {
            destroy(device);
            box.fail("wave probe: no host-visible memory");
            return false;
        }
        vkBindBufferMemory(device, buffer_, memory_, 0);
        if (vkMapMemory(device, memory_, 0, needed, 0, &mapped_) != VK_SUCCESS) {
            destroy(device);
            box.fail("wave probe: map failed");
            return false;
        }
        size_ = needed;
    }

    // Combine wrote the image in a compute shader; make that visible to the copy.
    VkMemoryBarrier toCopy{};
    toCopy.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    toCopy.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    toCopy.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &toCopy, 0, nullptr, 0, nullptr);

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, baseLayer, layers};
    region.imageExtent = {resolution, resolution, 1};
    vkCmdCopyImageToBuffer(cmd, wavesImage, VK_IMAGE_LAYOUT_GENERAL, buffer_, 1, &region);

    // The next wave pass rewrites the image: order that after this read, and
    // make the buffer write visible to the host once the frame retires.
    VkMemoryBarrier afterCopy{};
    afterCopy.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    afterCopy.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    afterCopy.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 1, &afterCopy, 0, nullptr, 0, nullptr);

    pendingMeta_ = WaterWaveProbeResult{};
    pendingMeta_.recordedFrame = frame;
    pendingMeta_.timeSeconds = timeSeconds;
    pendingMeta_.loopTimeSeconds = loopTimeSeconds;
    pendingMeta_.layoutVersion = layoutVersion;
    pendingMeta_.resolution = resolution;
    pendingMeta_.cascades = (std::min)(layers, 4u);
    pendingMeta_.waveSet = (layers > 0) ? baseLayer / layers : 0;
    pendingMeta_.wavesComputedThisFrame = wavesComputedThisFrame;
    recorded_ = true;
    return true;
}

void WaterWaveProbeReadback::poll(uint64_t currentFrame) {
    if (!recorded_ || mapped_ == nullptr) return;
    // Same fence argument as WaterGpuRetireQueue: the frame that recorded the
    // copy has retired once kRetireDelayFrames later frames were recorded.
    if (currentFrame < pendingMeta_.recordedFrame + WaterGpuRetireQueue::kRetireDelayFrames) return;

    WaterWaveProbeResult r = pendingMeta_;
    const uint32_t n = r.resolution;
    const size_t texels = static_cast<size_t>(n) * n;
    const uint16_t* src = static_cast<const uint16_t*>(mapped_);

    uint64_t hash = 1469598103934665603ull;
    const unsigned char* bytes = static_cast<const unsigned char*>(mapped_);
    const size_t byteCount = texels * r.cascades * 4u * sizeof(uint16_t);
    for (size_t i = 0; i < byteCount; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    r.hash = hash;

    auto decoded = std::make_shared<std::vector<float>>(texels * r.cascades * 4u);
    for (size_t i = 0; i < decoded->size(); ++i) {
        (*decoded)[i] = halfToFloat(src[i]);
    }
    r.texels = decoded;

    double totalVar = 0.0;
    for (uint32_t c = 0; c < r.cascades; ++c) {
        const uint16_t* layer = src + static_cast<size_t>(c) * texels * 4u;
        double sum = 0.0, sum2 = 0.0;
        double mn = 1e30, mx = -1e30;
        size_t foam = 0;
        for (size_t i = 0; i < texels; ++i) {
            const double h = halfToFloat(layer[i * 4u + 1u]); // .y = height
            sum += h;
            sum2 += h * h;
            mn = (std::min)(mn, h);
            mx = (std::max)(mx, h);
            if (halfToFloat(layer[i * 4u + 3u]) > 0.3f) ++foam;
        }
        const double mean = sum / static_cast<double>(texels);
        const double var = (std::max)(sum2 / static_cast<double>(texels) - mean * mean, 0.0);
        r.heightSigma[c] = std::sqrt(var);
        r.heightMin[c] = mn;
        r.heightMax[c] = mx;
        r.foamCoverage[c] = static_cast<double>(foam) / static_cast<double>(texels);
        totalVar += var;
    }
    r.hm0Measured = 4.0 * std::sqrt(totalVar);
    r.valid = true;
    recorded_ = false;
    WaterWaveProbeMailbox::global().publish(r);
}

void WaterWaveProbeReadback::destroy(VkDevice device) {
    if (device != VK_NULL_HANDLE) {
        if (mapped_ != nullptr && memory_ != VK_NULL_HANDLE) vkUnmapMemory(device, memory_);
        if (buffer_ != VK_NULL_HANDLE) vkDestroyBuffer(device, buffer_, nullptr);
        if (memory_ != VK_NULL_HANDLE) vkFreeMemory(device, memory_, nullptr);
    }
    mapped_ = nullptr;
    buffer_ = VK_NULL_HANDLE;
    memory_ = VK_NULL_HANDLE;
    size_ = 0;
    if (recorded_) {
        recorded_ = false;
        WaterWaveProbeMailbox::global().fail("wave probe: renderer shut down before readback");
    }
}

} // namespace Water
