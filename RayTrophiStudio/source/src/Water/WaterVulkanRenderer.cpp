#include "Water/WaterVulkanRenderer.h"
#include "Water/WaterDetailTexture.h"

#include "Water/WaterCascadeManager.h"
#include "Water/WaterDynamicWaves.h"
#include "Water/WaterGpuAbi.h"
#include "Water/WaterGpuResources.h"
#include "Water/WaterInteractionQueue.h"
#include "Water/WaterRiverFlow.h"
#include "Water/WaterRiverMesh.h"
#include "Water/WaterFalls.h"
#include "Water/WaterShoreBake.h"
#include "Water/WaterShoreline.h"
#include "Water/WaterSpectrum.h"
#include "Water/WaterUnderwater.h"
#include "WaterVulkanInternal.h"
#include "Water/WaterWaveSet.h"
#include "Water/WaterWorld.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

namespace Water {

namespace vkd {


uint16_t floatToHalf(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

uint32_t findMemoryType(VkPhysicalDevice phys, uint32_t typeFilter, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

std::vector<uint32_t> loadSpvWords(const std::string& path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        return {};
    }
    const std::streamsize size = file.tellg();
    if (size <= 0 || (size % 4) != 0) {
        return {};
    }
    std::vector<uint32_t> words(static_cast<size_t>(size / 4));
    file.seekg(0, std::ios::beg);
    file.read(reinterpret_cast<char*>(words.data()), size);
    if (words.empty() || words[0] != 0x07230203u) {
        return {};
    }
    return words;
}

void destroyImage(VkDevice device, OwnedImage& img) {
    if (img.view != VK_NULL_HANDLE) {
        vkDestroyImageView(device, img.view, nullptr);
        img.view = VK_NULL_HANDLE;
    }
    if (img.image != VK_NULL_HANDLE) {
        vkDestroyImage(device, img.image, nullptr);
        img.image = VK_NULL_HANDLE;
    }
    if (img.memory != VK_NULL_HANDLE) {
        vkFreeMemory(device, img.memory, nullptr);
        img.memory = VK_NULL_HANDLE;
    }
    img.width = 0;
    img.height = 0;
    img.layers = 1;
    img.format = VK_FORMAT_UNDEFINED;
    img.layout = VK_IMAGE_LAYOUT_UNDEFINED;
}

// Hands an image that the in-flight frames may still reference to the retire
// queue instead of destroying it now (B9), and leaves `img` empty.
void retireOwnedImage(State& s, OwnedImage& img) {
    s.retire.retireImage(img.image, img.view, img.memory, s.frameCounter);
    img = OwnedImage{};
}

bool createImage(VkDevice device,
                 VkPhysicalDevice phys,
                 uint32_t width,
                 uint32_t height,
                 VkFormat format,
                 VkImageUsageFlags usage,
                 OwnedImage& out,
                 uint32_t arrayLayers = 1u,
                 uint32_t mipLevels) {
    destroyImage(device, out);

    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.extent = {width, height, 1};
    ci.mipLevels = mipLevels;
    ci.arrayLayers = arrayLayers;
    ci.format = format;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ci.usage = usage;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateImage(device, &ci, nullptr, &out.image) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements memReq{};
    vkGetImageMemoryRequirements(device, out.image, &memReq);
    const uint32_t memType = findMemoryType(phys, memReq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memType == UINT32_MAX) {
        destroyImage(device, out);
        return false;
    }

    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = memReq.size;
    ai.memoryTypeIndex = memType;
    if (vkAllocateMemory(device, &ai, nullptr, &out.memory) != VK_SUCCESS) {
        destroyImage(device, out);
        return false;
    }
    vkBindImageMemory(device, out.image, out.memory, 0);

    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out.image;
    vi.viewType = (arrayLayers > 1u) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange.aspectMask =
        (format == VK_FORMAT_D32_SFLOAT) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                         : VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange.levelCount = mipLevels;
    vi.subresourceRange.layerCount = arrayLayers;
    if (vkCreateImageView(device, &vi, nullptr, &out.view) != VK_SUCCESS) {
        destroyImage(device, out);
        return false;
    }

    out.format = format;
    out.width = width;
    out.height = height;
    out.layers = arrayLayers;
    out.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
}

VkImageView createSliceView(VkDevice device, const OwnedImage& img, uint32_t layer) {
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = img.format;
    vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    vi.subresourceRange.levelCount = 1;
    vi.subresourceRange.baseArrayLayer = layer;
    vi.subresourceRange.layerCount = 1;
    VkImageView view = VK_NULL_HANDLE;
    vkCreateImageView(device, &vi, nullptr, &view);
    return view;
}

void barrierImage(VkCommandBuffer cmd,
                  VkImage image,
                  VkImageLayout oldLayout,
                  VkImageLayout newLayout,
                  VkAccessFlags srcAccess,
                  VkAccessFlags dstAccess,
                  VkPipelineStageFlags srcStage,
                  VkPipelineStageFlags dstStage,
                  VkImageAspectFlags aspect,
                  uint32_t layerCount) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.oldLayout = oldLayout;
    b.newLayout = newLayout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange.aspectMask = aspect;
    b.subresourceRange.levelCount = 1;
    b.subresourceRange.layerCount = layerCount;
    if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED) {
        b.srcAccessMask = 0;
        srcStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    } else {
        b.srcAccessMask = srcAccess;
    }
    b.dstAccessMask = dstAccess;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void ensureGeneral(VkCommandBuffer cmd, OwnedImage& img, bool clearOnFirstUse) {
    if (img.layout == VK_IMAGE_LAYOUT_GENERAL) {
        return;
    }
    if (clearOnFirstUse) {
        barrierImage(cmd, img.image, img.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     0, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, img.layers);
        VkClearColorValue zero{};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, img.layers};
        vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             &zero, 1, &range);
        barrierImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, img.layers);
    } else {
        barrierImage(cmd, img.image, img.layout, VK_IMAGE_LAYOUT_GENERAL,
                     0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT, img.layers);
    }
    img.layout = VK_IMAGE_LAYOUT_GENERAL;
}

void destroyBuffer(VkDevice device, VkBuffer& buf, VkDeviceMemory& mem) {
    if (buf != VK_NULL_HANDLE) {
        vkDestroyBuffer(device, buf, nullptr);
        buf = VK_NULL_HANDLE;
    }
    if (mem != VK_NULL_HANDLE) {
        vkFreeMemory(device, mem, nullptr);
        mem = VK_NULL_HANDLE;
    }
}

bool createHostBuffer(VkDevice device,
                      VkPhysicalDevice phys,
                      VkDeviceSize size,
                      VkBufferUsageFlags usage,
                      const void* initialData,
                      VkBuffer& outBuf,
                      VkDeviceMemory& outMem,
                      void** outMapped) {
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bci, nullptr, &outBuf) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, outBuf, &req);
    const uint32_t memType = findMemoryType(
        phys, req.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memType == UINT32_MAX) {
        destroyBuffer(device, outBuf, outMem);
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memType;
    if (vkAllocateMemory(device, &ai, nullptr, &outMem) != VK_SUCCESS) {
        destroyBuffer(device, outBuf, outMem);
        return false;
    }
    vkBindBufferMemory(device, outBuf, outMem, 0);
    void* mapped = nullptr;
    if (vkMapMemory(device, outMem, 0, size, 0, &mapped) != VK_SUCCESS) {
        destroyBuffer(device, outBuf, outMem);
        return false;
    }
    if (initialData) {
        std::memcpy(mapped, initialData, static_cast<size_t>(size));
    }
    if (outMapped) {
        *outMapped = mapped;
    } else {
        vkUnmapMemory(device, outMem);
    }
    return true;
}

bool createDeviceBuffer(VkDevice device,
                        VkPhysicalDevice phys,
                        VkDeviceSize size,
                        VkBufferUsageFlags usage,
                        VkBuffer& outBuf,
                        VkDeviceMemory& outMem) {
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bci, nullptr, &outBuf) != VK_SUCCESS) {
        outBuf = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, outBuf, &req);
    const uint32_t memType = findMemoryType(phys, req.memoryTypeBits,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memType == UINT32_MAX) {
        destroyBuffer(device, outBuf, outMem);
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memType;
    if (vkAllocateMemory(device, &ai, nullptr, &outMem) != VK_SUCCESS) {
        destroyBuffer(device, outBuf, outMem);
        return false;
    }
    vkBindBufferMemory(device, outBuf, outMem, 0);
    return true;
}

void writeStorageBuffer(VkDevice device, VkDescriptorSet set, uint32_t binding, VkBuffer buf, VkDeviceSize range) {
    VkDescriptorBufferInfo info{};
    info.buffer = buf;
    info.offset = 0;
    info.range = range;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &info;
    vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
}

void writeUniformBuffer(VkDevice device, VkDescriptorSet set, uint32_t binding, VkBuffer buf, VkDeviceSize range) {
    VkDescriptorBufferInfo info{};
    info.buffer = buf;
    info.offset = 0;
    info.range = range;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w.pBufferInfo = &info;
    vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
}

void writeUniformBufferDynamic(VkDevice device, VkDescriptorSet set, uint32_t binding, VkBuffer buf, VkDeviceSize range) {
    VkDescriptorBufferInfo info{};
    info.buffer = buf;
    info.offset = 0;
    info.range = range;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    w.pBufferInfo = &info;
    vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
}

struct alignas(16) GpuClipmapVertexPush {
    float viewProj[16] = {};
    float cameraPosElevation[4] = {};
    float cascadeOriginSpan[4] = {};
    float waveSet[4] = {}; // x = first wave layer of the body's set (W1)
    float shoreRegion[4] = {}; // W4a: originX, originZ, 1/sizeX, 1/sizeZ (0 = no field)
};
static_assert(sizeof(GpuClipmapVertexPush) == 128, "water_clipmap.vert push layout (128 = spec minimum)");

struct alignas(16) GpuRiverVertexPush {
    float viewProj[16] = {};
    float timeParams[4] = {}; // x = timeSeconds, y = waveAmp, z = mean speed (m/s), w = flow field bound
    float cameraDyn[4] = {};  // xz = camera world XZ, z = dynamic waves live, w = camera world Y
};
static_assert(sizeof(GpuRiverVertexPush) == 96, "water_river.vert push layout");

// Shared UBO layout consumed by BOTH water_raster_slw.frag and water_river.frag.
struct alignas(16) GpuSlwUniforms {
    float cameraPosTime[4] = {};
    float sunDirIntensity[4] = {};
    float absorptionDensity[4] = {};
    float scatteringAniso[4] = {};
    float screenInvSizeDepth[4] = {};
    float foamShoreParams[4] = {};
    float clipMeta[4] = {};      // x = clipCount (0..4), y = isFiniteLake (0/1), z = wave sigma, w = wave layer base
    float lakeBoundsMin[4] = {};
    float lakeBoundsMax[4] = {};
    float clipBounds[8][4] = {}; // pairs: [2*i] = min, [2*i+1] = max
    float sunRadiance[4] = {};   // rgb = directional colour x intensity (W2a)
    float skyEnv[4] = {};        // x = env intensity, y = rotation, z = max lod, w = env bound
    float skyFallback[4] = {};   // rgb = constant sky radiance when no env is bound
    float shoreRegion[4] = {};   // W4a: originX, originZ, 1/sizeX, 1/sizeZ of the shore field
    float shoreMeta[4] = {};     // x = field bound, y = its water elevation, z = SDF range (m)
    float shoreWave[4] = {};     // W4a surf (ShoreWaveParams): Hb, T, run-up R, water time / T
    float dynMeta[4] = {};       // W4b: x = dynamic waves live (0/1), y = rain ring intensity 0..1,
                                 // W6a: z = river flow field bound (0/1), w = river length (m)
    // W2b (water_frame_block.glsl)
    float motionViewProj[16] = {};  // this frame without the temporal jitter
    float prevViewProj[16] = {};
    float sunCascade[4][16] = {};
    float sunCascadeRect[4][4] = {};
    float sunShadow[4] = {};     // x = cascade count, y = atlas texel, z = depth bias, w = normal offset (m)
    float cloudShadow[4] = {};   // xy = map centre XZ, z = 1 / extent, w = bound
    float temporal[4] = {};      // x = previous frame valid, y = water seconds since it
};
static_assert(sizeof(GpuSlwUniforms) == 880, "water_raster_slw/water_river UBO layout");
static_assert(sizeof(GpuSlwUniforms) <= kSlwUboStride, "UBO slot stride");

namespace {
constexpr VkPipelineStageFlags kShoreReaderStages =
    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
} // namespace

void ensureShoreTexReadable(State& s, VkCommandBuffer cmd) {
    if (s.shoreTex.image == VK_NULL_HANDLE || s.shoreTex.layout == VK_IMAGE_LAYOUT_GENERAL) {
        return;
    }
    barrierImage(cmd, s.shoreTex.image, s.shoreTex.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkClearColorValue zero{};
    VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, s.shoreTex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
    barrierImage(cmd, s.shoreTex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, kShoreReaderStages);
    s.shoreTex.layout = VK_IMAGE_LAYOUT_GENERAL;
}

void uploadShoreFieldIfChanged(State& s, VkCommandBuffer cmd) {
    if (s.shoreTex.image == VK_NULL_HANDLE) {
        return;
    }
    ensureShoreTexReadable(s, cmd);
    WaterInteractionQueue& iq = WaterInteractionQueue::global();
    const uint64_t version = iq.shoreFieldVersion();
    if (version == s.shoreTexVersion) {
        return;
    }
    ShoreFieldData field;
    uint64_t got = 0;
    if (!iq.copyShoreFieldIfNewer(s.shoreTexVersion, field, got)) {
        // Cleared (no shore): keep the image, stop reading it (region = 0).
        s.shoreValid = false;
        s.shoreTexVersion = version;
        return;
    }
    // Node-centred on both sides: texel (i, j) = world origin + (i, j)/(N-1) * size.
    const uint32_t n = State::kShoreTexRes;
    const size_t count = static_cast<size_t>(n) * n;
    std::vector<uint16_t> texels(count * 4u);
    const bool same = field.desc.width == n && field.desc.height == n;
    for (uint32_t j = 0; j < n; ++j) {
        const float wz = field.desc.worldOriginZ +
                         field.desc.worldSizeZ * static_cast<float>(j) / static_cast<float>(n - 1u);
        for (uint32_t i = 0; i < n; ++i) {
            const size_t t = static_cast<size_t>(j) * n + i;
            float d, sd, nx, nz;
            if (same) {
                d = field.depth[t]; sd = field.signedDistance[t];
                nx = field.shoreNormalX[t]; nz = field.shoreNormalZ[t];
            } else {
                const float wx = field.desc.worldOriginX +
                                 field.desc.worldSizeX * static_cast<float>(i) / static_cast<float>(n - 1u);
                const ShoreFieldSample smp = field.sampleWorld(wx, wz);
                d = smp.depth; sd = smp.signedDistance; nx = smp.shoreNormalX; nz = smp.shoreNormalZ;
            }
            texels[t * 4u + 0u] = floatToHalf(d);
            texels[t * 4u + 1u] = floatToHalf(sd);
            texels[t * 4u + 2u] = floatToHalf(nx);
            texels[t * 4u + 3u] = floatToHalf(nz);
        }
    }
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory stagingMem = VK_NULL_HANDLE;
    if (!createHostBuffer(s.device, s.physicalDevice, texels.size() * sizeof(uint16_t),
                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT, texels.data(), staging, stagingMem, nullptr)) {
        s.shoreValid = false;
        s.shoreTexVersion = got;
        return;
    }
    // Earlier frames on this queue may still read it: the barrier orders them.
    barrierImage(cmd, s.shoreTex.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 kShoreReaderStages, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {n, n, 1};
    vkCmdCopyBufferToImage(cmd, staging, s.shoreTex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    barrierImage(cmd, s.shoreTex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, kShoreReaderStages);
    s.shoreTex.layout = VK_IMAGE_LAYOUT_GENERAL;
    // Freed once the frame that copies from it has retired.
    s.retire.retireBuffer(staging, stagingMem, s.frameCounter);

    s.shoreRegion[0] = field.desc.worldOriginX;
    s.shoreRegion[1] = field.desc.worldOriginZ;
    s.shoreRegion[2] = 1.0f / (std::max)(field.desc.worldSizeX, 1e-3f);
    s.shoreRegion[3] = 1.0f / (std::max)(field.desc.worldSizeZ, 1e-3f);
    s.shoreElevation = field.desc.waterElevation;
    s.shoreMaxDistance = field.desc.maxDistanceMeters;
    s.shoreValid = true;
    s.shoreTexVersion = got;
}

// W6d: once per device, when the first river appears.
void uploadRiverDetail(State& s, VkCommandBuffer cmd) {
    if (s.riverDetail.view != VK_NULL_HANDLE || s.riverPipeline == VK_NULL_HANDLE) return;
    const WaterDetailTexture tex = buildWaterDetailTexture();
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory stagingMem = VK_NULL_HANDLE;
    if (!createHostBuffer(s.device, s.physicalDevice, tex.texels.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                          tex.texels.data(), staging, stagingMem, nullptr)) {
        return;
    }
    if (!createImage(s.device, s.physicalDevice, kWaterDetailRes, kWaterDetailRes, VK_FORMAT_R8G8B8A8_UNORM,
                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, s.riverDetail, 1u,
                     kWaterDetailMips)) {
        destroyBuffer(s.device, staging, stagingMem);
        return;
    }
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = s.riverDetail.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kWaterDetailMips, 0, 1};
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &b);
    VkBufferImageCopy regions[kWaterDetailMips]{};
    for (uint32_t m = 0; m < kWaterDetailMips; ++m) {
        regions[m].bufferOffset = tex.mipOffset[m];
        regions[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
        regions[m].imageExtent = {kWaterDetailRes >> m, kWaterDetailRes >> m, 1};
    }
    vkCmdCopyBufferToImage(cmd, staging, s.riverDetail.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           kWaterDetailMips, regions);
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &b);
    s.riverDetail.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    s.retire.retireBuffer(staging, stagingMem, s.frameCounter);
}

// Vertex or index data in video memory. In host memory every drawn vertex crosses
// the bus each frame: six kilometre-long rivers cost 5 ms with no pixel on screen.
// The caller records the TRANSFER -> VERTEX_INPUT barrier.
bool uploadGeometry(State& s, VkCommandBuffer cmd, const void* data, VkDeviceSize size,
                    VkBufferUsageFlags usage, VkBuffer& buffer, VkDeviceMemory& memory) {
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory stagingMem = VK_NULL_HANDLE;
    if (!createHostBuffer(s.device, s.physicalDevice, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, data,
                          staging, stagingMem, nullptr)) {
        return false;
    }
    if (!createDeviceBuffer(s.device, s.physicalDevice, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            buffer, memory)) {
        destroyBuffer(s.device, staging, stagingMem);
        return false;
    }
    const VkBufferCopy copy{0, 0, size};
    vkCmdCopyBuffer(cmd, staging, buffer, 1, &copy);
    s.retire.retireBuffer(staging, stagingMem, s.frameCounter);
    return true;
}

void growBox(RiverGpuChunk& box, float x, float y, float z, float margin) {
    const float p[3] = {x, y, z};
    for (int k = 0; k < 3; ++k) {
        box.min[k] = (std::min)(box.min[k], p[k] - margin);
        box.max[k] = (std::max)(box.max[k], p[k] + margin);
    }
}

RiverGpuChunk emptyBox() {
    constexpr float big = (std::numeric_limits<float>::max)();
    return {{big, big, big}, {-big, -big, -big}};
}

// Stretches of 48 rings (about 36 m). The margin covers what the vertex shader
// adds: undulation, wakes, the flow field's height and a fall's bulge.
std::vector<RiverGpuChunk> riverChunks(const WaterRiverMeshData& mesh, size_t rings) {
    std::vector<RiverGpuChunk> out;
    if (rings < 2 || mesh.vertices.size() % rings != 0) return out;
    const size_t cols = mesh.vertices.size() / rings;
    const size_t perRing = mesh.indices.size() / (rings - 1);
    for (size_t first = 0; first + 1 < rings; first += 48) {
        const size_t last = (std::min)(first + 48, rings - 1);
        RiverGpuChunk box = emptyBox();
        for (size_t v = first * cols; v < (last + 1) * cols; ++v)
            growBox(box, mesh.vertices[v].posX, mesh.vertices[v].posY, mesh.vertices[v].posZ, 2.0f);
        box.firstIndex = static_cast<uint32_t>(first * perRing);
        box.indexCount = static_cast<uint32_t>((last - first) * perRing);
        out.push_back(box);
    }
    return out;
}

// Curtain, thrown spray and drifting mist of each fall.
std::vector<RiverGpuChunk> fallBoxes(const RiverCurve& curve) {
    std::vector<RiverGpuChunk> out;
    for (const RiverFall& f : curve.falls) {
        RiverGpuChunk box = emptyBox();
        const float margin = f.width + f.drop + 2.5f * f.impactSpeed + 6.0f;
        growBox(box, f.lip.x, f.lip.y, f.lip.z, margin);
        growBox(box, f.base.x, f.base.y, f.base.z, margin);
        out.push_back(box);
    }
    return out;
}

// Column-major view-projection. Side planes and the camera plane: outside one
// with every corner.
bool boxInView(const float* m, const RiverGpuChunk& box) {
    float ahead = m[15];
    for (int k = 0; k < 3; ++k) {
        const float n = m[k * 4 + 3];
        ahead += n * (n > 0.0f ? box.max[k] : box.min[k]);
    }
    if (ahead < 0.0f) return false;
    for (int axis = 0; axis < 2; ++axis) {
        for (float sign : {1.0f, -1.0f}) {
            float reach = m[15] + sign * m[12 + axis];
            for (int k = 0; k < 3; ++k) {
                const float n = m[k * 4 + 3] + sign * m[k * 4 + axis];
                reach += n * (n > 0.0f ? box.max[k] : box.min[k]);
            }
            if (reach < 0.0f) return false;
        }
    }
    return true;
}

// Does the view cone reach the layer between two heights, however far away?
// Its steepest and shallowest directions are among the four corner edges.
bool layerInView(const float* m, const Vec3& eye, float bottom, float top) {
    if (eye.y >= bottom && eye.y <= top) return true;
    const Vec3 forward(m[3], m[7], m[11]);
    if (forward.x == 0.0f && forward.y == 0.0f && forward.z == 0.0f) return true; // orthographic
    const auto side = [&](int axis, float sign) {
        return Vec3(m[3] + sign * m[axis], m[7] + sign * m[4 + axis], m[11] + sign * m[8 + axis]);
    };
    for (float sx : {1.0f, -1.0f}) {
        for (float sy : {1.0f, -1.0f}) {
            const Vec3 a = side(0, sx), b = side(1, sy);
            const Vec3 edge(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
            const float ahead = edge.x * forward.x + edge.y * forward.y + edge.z * forward.z;
            const float rise = ahead < 0.0f ? -edge.y : edge.y;
            if (eye.y > top ? rise < 0.0f : rise > 0.0f) return true;
        }
    }
    return false;
}

// Ocean or lake, with room for its crests, surf, run-up and wakes.
bool openWaterInView(const float* m, const Vec3& eye, const WaterBody& body, const WaterWaveSet* set) {
    const float margin = 6.0f + (set ? 2.0f * static_cast<float>(set->stats.hm0Grid) : 0.0f);
    if (!layerInView(m, eye, body.elevation - margin, body.elevation + margin)) return false;
    if (body.kind != WaterBodyKind::Lake || body.isInfinite) return true;
    RiverGpuChunk box = emptyBox();
    growBox(box, body.boundsMin.x, body.elevation, body.boundsMin.z, margin);
    growBox(box, body.boundsMax.x, body.elevation, body.boundsMax.z, margin);
    return boxInView(m, box);
}

bool riverInView(const float* m, const RiverGpuMesh& mesh) {
    const auto seen = [&](const RiverGpuChunk& box) { return boxInView(m, box); };
    return std::any_of(mesh.chunks.begin(), mesh.chunks.end(), seen) ||
           std::any_of(mesh.fallBoxes.begin(), mesh.fallBoxes.end(), seen);
}

// River ribbons and their flow textures follow the world and the bake. An
// edit that leaves a river's curve alone (another body's wind) keeps its buffers.
void syncRiverMeshes(State& s, VkCommandBuffer cmd) {
    const WaterWorld& world = WaterWorld::global();
    if (s.cachedRiverLayoutVersion != world.layoutVersion()) {
        const std::shared_ptr<const RiverCurveTable> curves = acquireRiverCurves(world);
        std::vector<RiverGpuMesh> next;
        bool uploaded = false;
        for (const auto& curve : curves->curves) {
            const auto old = std::find_if(s.riverMeshes.begin(), s.riverMeshes.end(), [&](const RiverGpuMesh& m) {
                return m.bodyId == curve->bodyId && m.curveHash == curve->hash;
            });
            if (old != s.riverMeshes.end()) {
                next.push_back(*old);
                s.riverMeshes.erase(old);
                continue;
            }
            const WaterRiverMeshData rmd = buildRiverRibbonMesh(*curve);
            if (!rmd.valid()) continue;
            RiverGpuMesh gpu;
            gpu.bodyId = curve->bodyId;
            gpu.curveHash = curve->hash;
            gpu.meanSpeed = curve->meanSpeed;
            gpu.lengthMeters = curve->length;
            gpu.chunks = riverChunks(rmd, curve->rings.size());
            if (gpu.chunks.empty()) continue;
            uploaded = true;
            if (uploadGeometry(s, cmd, rmd.vertices.data(), rmd.vertices.size() * sizeof(WaterRiverVertex),
                               VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, gpu.vb, gpu.vbMem) &&
                uploadGeometry(s, cmd, rmd.indices.data(), rmd.indices.size() * sizeof(uint32_t),
                               VK_BUFFER_USAGE_INDEX_BUFFER_BIT, gpu.ib, gpu.ibMem)) {
                gpu.indexCount = static_cast<uint32_t>(rmd.indices.size());
                const WaterFallMeshData falls = buildFallMesh(*curve);
                if (!falls.indices.empty() &&
                    uploadGeometry(s, cmd, falls.vertices.data(), falls.vertices.size() * sizeof(WaterFallVertex),
                                   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, gpu.fallVb, gpu.fallVbMem) &&
                    uploadGeometry(s, cmd, falls.indices.data(), falls.indices.size() * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_INDEX_BUFFER_BIT, gpu.fallIb, gpu.fallIbMem)) {
                    gpu.fallBoxes = fallBoxes(*curve);
                    gpu.curtainIndices = falls.curtainIndices;
                    gpu.sprayCards = falls.sprayCards;
                }
                next.push_back(gpu);
            } else {
                // A recorded copy may already target them.
                if (gpu.vb != VK_NULL_HANDLE) s.retire.retireBuffer(gpu.vb, gpu.vbMem, s.frameCounter);
                if (gpu.ib != VK_NULL_HANDLE) s.retire.retireBuffer(gpu.ib, gpu.ibMem, s.frameCounter);
            }
        }
        if (uploaded) {
            VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            ready.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                 0, 1, &ready, 0, nullptr, 0, nullptr);
        }
        // In-flight frames still draw what is left over: retire, do not destroy (B9).
        for (RiverGpuMesh& rm : s.riverMeshes) {
            s.retire.retireBuffer(rm.vb, rm.vbMem, s.frameCounter);
            s.retire.retireBuffer(rm.ib, rm.ibMem, s.frameCounter);
            if (rm.fallVb != VK_NULL_HANDLE) s.retire.retireBuffer(rm.fallVb, rm.fallVbMem, s.frameCounter);
            if (rm.fallIb != VK_NULL_HANDLE) s.retire.retireBuffer(rm.fallIb, rm.fallIbMem, s.frameCounter);
            if (rm.flow.image != VK_NULL_HANDLE) retireOwnedImage(s, rm.flow);
        }
        s.riverMeshes = std::move(next);
        s.cachedRiverLayoutVersion = world.layoutVersion();
        s.cachedRiverFlowVersion = ~0ull;
    }

    constexpr VkPipelineStageFlags kReaders =
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    constexpr VkImageUsageFlags kUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!s.riverMeshes.empty()) uploadRiverDetail(s, cmd);
    if (!s.riverMeshes.empty() && s.riverNoFlow.view == VK_NULL_HANDLE &&
        createImage(s.device, s.physicalDevice, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, kUsage, s.riverNoFlow, 2u)) {
        barrierImage(cmd, s.riverNoFlow.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 2u);
        const VkClearColorValue zero{};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2};
        vkCmdClearColorImage(cmd, s.riverNoFlow.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
        barrierImage(cmd, s.riverNoFlow.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, kReaders,
                     VK_IMAGE_ASPECT_COLOR_BIT, 2u);
        s.riverNoFlow.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    const uint64_t flowVersion = RiverFlowRegistry::global().version();
    if (s.cachedRiverFlowVersion == flowVersion) return;
    s.cachedRiverFlowVersion = flowVersion;
    for (RiverGpuMesh& rm : s.riverMeshes) {
        const std::shared_ptr<const RiverFlowField> field = RiverFlowRegistry::global().find(rm.bodyId);
        const bool usable = field && field->valid() && field->curveHash == rm.curveHash;
        if (usable && rm.flow.view != VK_NULL_HANDLE && rm.flowGroundHash == field->groundHash) continue;
        if (rm.flow.image != VK_NULL_HANDLE) retireOwnedImage(s, rm.flow);
        rm.flowGroundHash = 0;
        if (!usable) continue;

        const size_t texels = static_cast<size_t>(field->rows) * field->cols;
        std::vector<uint16_t> half(texels * 8u);
        for (size_t i = 0; i < texels * 4u; ++i) {
            half[i] = floatToHalf(field->layer0[i]);
            half[texels * 4u + i] = floatToHalf(field->layer1[i]);
        }
        VkBuffer staging = VK_NULL_HANDLE;
        VkDeviceMemory stagingMem = VK_NULL_HANDLE;
        OwnedImage img;
        if (!createHostBuffer(s.device, s.physicalDevice, half.size() * sizeof(uint16_t),
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT, half.data(), staging, stagingMem)) {
            continue;
        }
        if (!createImage(s.device, s.physicalDevice, field->rows, field->cols,
                         VK_FORMAT_R16G16B16A16_SFLOAT, kUsage, img, 2u)) {
            destroyBuffer(s.device, staging, stagingMem);
            continue;
        }
        barrierImage(cmd, img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 2u);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2};
        region.imageExtent = {field->rows, field->cols, 1};
        vkCmdCopyBufferToImage(cmd, staging, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        barrierImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, kReaders,
                     VK_IMAGE_ASPECT_COLOR_BIT, 2u);
        img.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        s.retire.retireBuffer(staging, stagingMem, s.frameCounter);
        rm.flow = img;
        rm.flowGroundHash = field->groundHash;
    }
}

std::mutex& rasterSkyMutex() {
    static std::mutex m;
    return m;
}

WaterSkyLighting& rasterSkySnapshot() {
    static WaterSkyLighting sky;
    return sky;
}

WaterRasterFrameInfo& rasterFrameSnapshot() {
    static WaterRasterFrameInfo info;
    return info;
}

void publishRasterWaterSky(const WaterSkyLighting& sky) {
    std::lock_guard<std::mutex> lock(rasterSkyMutex());
    rasterSkySnapshot() = sky;
}

bool createSlwPipelineAndPass(State& s, const std::string& shaderDir) {
    VkDevice dev = s.device;

    // Render pass: live HDR color (LOAD) + the water's OWN D32 depth (CLEAR).
    // The scene depth is only sampled (uSceneDepth): the fragment shaders do
    // the scene occlusion test themselves, the attachment resolves water vs
    // water. Writing water into the live depth would hide submerged objects
    // from the Hi-Z pass that reads it later; copying it needs TRANSFER_SRC,
    // which the Android depth target does not have.
    // 0 HDR, 1 motion, 2 reactive (W2b, WaterTemporalTargets), 3 water depth.
    VkAttachmentDescription atts[4]{};
    atts[0].format = VK_FORMAT_R16G16B16A16_SFLOAT;
    atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[0].initialLayout = VK_IMAGE_LAYOUT_GENERAL;
    atts[0].finalLayout = VK_IMAGE_LAYOUT_GENERAL;

    atts[1] = atts[0];
    atts[1].format = VK_FORMAT_R16G16_SFLOAT;
    atts[1].initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    atts[1].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    atts[2] = atts[1];
    atts[2].format = VK_FORMAT_R8_UNORM;
    atts[2].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[2].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    atts[3].format = VK_FORMAT_D32_SFLOAT;
    atts[3].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[3].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[3].storeOp = VK_ATTACHMENT_STORE_OP_STORE; // recordDepthMerge samples it
    atts[3].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[3].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[3].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    atts[3].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

    const VkAttachmentReference colorRefs[3] = {
        {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        {2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
    VkAttachmentReference depthRef{3, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};

    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 3;
    sub.pColorAttachments = colorRefs;
    sub.pDepthStencilAttachment = &depthRef;

    VkSubpassDependency deps[2]{};
    VkSubpassDependency& dep = deps[0];
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    // COMPUTE / FRAGMENT: the previous frame's TAA, FSR inputs and depth merge
    // read the targets this pass clears.
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                       VK_PIPELINE_STAGE_TRANSFER_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                        VK_ACCESS_TRANSFER_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                        VK_ACCESS_SHADER_READ_BIT;
    // The motion and reactive targets go to compute, the depth to the merge.
    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 4;
    rpci.pAttachments = atts;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    rpci.dependencyCount = 2;
    rpci.pDependencies = deps;
    if (vkCreateRenderPass(dev, &rpci, nullptr, &s.slwRenderPass) != VK_SUCCESS) {
        return false;
    }
    // Load ops and layouts are outside render pass compatibility: the same
    // pipelines and framebuffer serve both variants.
    atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateRenderPass(dev, &rpci, nullptr, &s.slwRenderPassClearMotion) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetLayoutBinding bindings[11]{};
    for (uint32_t i = 0; i < 4; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = (i == 0)
            ? (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT)
            : VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    bindings[4].binding = 4;
    bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    bindings[4].descriptorCount = 1;
    bindings[4].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    // 5 = prefiltered sky environment (W2a), the one RayFusion surfaces read.
    bindings[5].binding = 5;
    bindings[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[5].descriptorCount = 1;
    bindings[5].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    // 6 = shore field (W4a): depth-limited waves (vertex) and shore foam.
    bindings[6].binding = 6;
    bindings[6].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[6].descriptorCount = 1;
    bindings[6].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    // 7 = dynamic waves (W4b): wake height (vertex), slope and foam (fragment).
    bindings[7].binding = 7;
    bindings[7].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[7].descriptorCount = 1;
    bindings[7].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;

    // W2b: 8 = sun cascade atlas, 9 = cloud shadow map, 10 = previous waves.
    for (uint32_t i = 8; i < 11; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = i == 10 ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    dsl.bindingCount = 11;
    dsl.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &s.slwLayout) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(GpuClipmapVertexPush)};
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &s.slwLayout;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(dev, &pli, nullptr, &s.slwPipeLayout) != VK_SUCCESS) {
        return false;
    }

    const std::vector<uint32_t> vertWords = loadSpvWords(shaderDir + "/water_clipmap_vert.spv");
#ifdef __ANDROID__
    const std::string fragFile = "/water_raster_slw_mobile_frag.spv";
#else
    const std::string fragFile = "/water_raster_slw_frag.spv";
#endif
    const std::vector<uint32_t> fragWords = loadSpvWords(shaderDir + fragFile);
    if (vertWords.empty() || fragWords.empty()) {
        return false;
    }

    auto makeMod = [dev](const std::vector<uint32_t>& words) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = words.size() * sizeof(uint32_t);
        smci.pCode = words.data();
        VkShaderModule m = VK_NULL_HANDLE;
        vkCreateShaderModule(dev, &smci, nullptr, &m);
        return m;
    };
    VkShaderModule vMod = makeMod(vertWords);
    VkShaderModule fMod = makeMod(fragWords);
    if (vMod == VK_NULL_HANDLE || fMod == VK_NULL_HANDLE) {
        if (vMod != VK_NULL_HANDLE) vkDestroyShaderModule(dev, vMod, nullptr);
        if (fMod != VK_NULL_HANDLE) vkDestroyShaderModule(dev, fMod, nullptr);
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vMod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fMod;
    stages[1].pName = "main";

    VkVertexInputBindingDescription vBind{0, sizeof(WaterClipmapVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vAttrs[3]{
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32_SFLOAT, 8},
        {2, 0, VK_FORMAT_R32_SFLOAT, 12}
    };
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &vBind;
    vi.vertexAttributeDescriptionCount = 3;
    vi.pVertexAttributeDescriptions = vAttrs;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE; // Visible from above and underwater.
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE; // the water's own depth: a crest hides the trough behind it
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    // Preserve destination alpha (TAA SkyHistory / depth metadata in HDR buffer).
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = 0xF;
    // Motion and reactive are data: the nearest water replaces them (W2b).
    // Per-attachment blend state needs independentBlend, which the viewport
    // already requires for its HDR pass.
    VkPipelineColorBlendAttachmentState cbas[3]{cba, {}, {}};
    cbas[1].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
    cbas[2].colorWriteMask = VK_COLOR_COMPONENT_R_BIT;

    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 3;
    cb.pAttachments = cbas;

    VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dynStates;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = s.slwPipeLayout;
    gpci.renderPass = s.slwRenderPass;
    gpci.subpass = 0;

    const VkResult res = vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &s.slwPipeline);
    vkDestroyShaderModule(dev, vMod, nullptr);
    vkDestroyShaderModule(dev, fMod, nullptr);
    return res == VK_SUCCESS;
}

// W2b: full-screen, depth-only pass that puts the water's depth into the scene's.
bool createDepthMerge(State& s, const std::string& shaderDir) {
    VkDevice dev = s.device;
    const std::vector<uint32_t> code[2] = {loadSpvWords(shaderDir + "/water_depth_merge_vert.spv"),
                                           loadSpvWords(shaderDir + "/water_depth_merge_frag.spv")};
    if (code[0].empty() || code[1].empty()) {
        return false;
    }
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_D32_SFLOAT;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    att.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference depthRef{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.pDepthStencilAttachment = &depthRef;
    constexpr VkPipelineStageFlags kDepthTests =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = kDepthTests | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dep.dstStageMask = kDepthTests;
    dep.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dep.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &att;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    rpci.dependencyCount = 1;
    rpci.pDependencies = &dep;
    if (vkCreateRenderPass(dev, &rpci, nullptr, &s.mergeRenderPass) != VK_SUCCESS) {
        return false;
    }

    const VkDescriptorSetLayoutBinding bind{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                            VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = 1;
    dsl.pBindings = &bind;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &s.mergeLayout;
    if (vkCreateDescriptorSetLayout(dev, &dsl, nullptr, &s.mergeLayout) != VK_SUCCESS ||
        vkCreatePipelineLayout(dev, &pli, nullptr, &s.mergePipeLayout) != VK_SUCCESS) {
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    bool ok = true;
    for (int i = 0; i < 2; ++i) {
        VkShaderModuleCreateInfo sm{};
        sm.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm.codeSize = code[i].size() * sizeof(uint32_t);
        sm.pCode = code[i].data();
        stages[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[i].stage = i == 0 ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[i].pName = "main";
        ok = vkCreateShaderModule(dev, &sm, nullptr, &stages[i].module) == VK_SUCCESS && ok;
    }
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS;
    const VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dynStates;
    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pDynamicState = &dyn;
    gpci.layout = s.mergePipeLayout;
    gpci.renderPass = s.mergeRenderPass;
    ok = ok && vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &s.mergePipeline) == VK_SUCCESS;
    for (const VkPipelineShaderStageCreateInfo& st : stages) {
        if (st.module != VK_NULL_HANDLE) vkDestroyShaderModule(dev, st.module, nullptr);
    }
    if (!ok) {
        return false;
    }
    for (VkDescriptorSet& set : s.mergeSets) {
        set = allocSet(dev, s.descPool, s.mergeLayout);
    }
    return true;
}

bool createComputePipeline(VkDevice device,
                           const std::string& spvPath,
                           const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                           uint32_t pushSize,
                           VkDescriptorSetLayout& outSetLayout,
                           VkPipelineLayout& outPipeLayout,
                           VkPipeline& outPipeline) {
    const std::vector<uint32_t> code = loadSpvWords(spvPath);
    if (code.empty()) {
        return false;
    }

    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = static_cast<uint32_t>(bindings.size());
    dsl.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(device, &dsl, nullptr, &outSetLayout) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0;
    pcRange.size = pushSize;

    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &outSetLayout;
    pli.pushConstantRangeCount = pushSize > 0 ? 1u : 0u;
    pli.pPushConstantRanges = pushSize > 0 ? &pcRange : nullptr;
    if (vkCreatePipelineLayout(device, &pli, nullptr, &outPipeLayout) != VK_SUCCESS) {
        return false;
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = code.size() * sizeof(uint32_t);
    smci.pCode = code.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &smci, nullptr, &mod) != VK_SUCCESS) {
        return false;
    }

    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.layout = outPipeLayout;

    const VkResult res = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &outPipeline);
    vkDestroyShaderModule(device, mod, nullptr);
    return res == VK_SUCCESS;
}

void writeStorageImage(VkDevice device, VkDescriptorSet set, uint32_t binding, VkImageView view) {
    VkDescriptorImageInfo info{};
    info.imageView = view;
    info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w.pImageInfo = &info;
    vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
}

void writeCombinedSampler(VkDevice device,
                          VkDescriptorSet set,
                          uint32_t binding,
                          VkImageView view,
                          VkSampler sampler,
                          VkImageLayout layout) {
    VkDescriptorImageInfo info{};
    info.sampler = sampler;
    info.imageView = view;
    info.imageLayout = layout;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &info;
    vkUpdateDescriptorSets(device, 1, &w, 0, nullptr);
}

VkDescriptorSet allocSet(VkDevice device, VkDescriptorPool pool, VkDescriptorSetLayout layout) {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &layout;
    VkDescriptorSet out = VK_NULL_HANDLE;
    vkAllocateDescriptorSets(device, &ai, &out);
    return out;
}

// The RT fallback lives on the device the RT descriptors were asked for,
// which is not necessarily s.device: destroy it with ITS device.
void destroyRtFallback(State& s) {
    const VkDevice dev = s.rtFallbackDevice;
    if (dev == VK_NULL_HANDLE) {
        return;
    }
    if (s.rtBodyBufferMapped && s.rtBodyBufferMem != VK_NULL_HANDLE) {
        vkUnmapMemory(dev, s.rtBodyBufferMem);
        s.rtBodyBufferMapped = nullptr;
    }
    destroyBuffer(dev, s.rtBodyBuffer, s.rtBodyBufferMem);
    destroyImage(dev, s.rtFallbackWaves);
    destroyImage(dev, s.rtFallbackFoam);
    destroyImage(dev, s.rtFallbackShore);
    if (s.rtFallbackSampler != VK_NULL_HANDLE) {
        vkDestroySampler(dev, s.rtFallbackSampler, nullptr);
        s.rtFallbackSampler = VK_NULL_HANDLE;
    }
    s.rtFallbackDevice = VK_NULL_HANDLE;
    s.rtBodySyncedLayoutVersion = 0;
    s.rtBodyCount = 0;
}

} // namespace vkd

using namespace vkd;

bool WaterVulkanRenderer::needsRtFallbackInit(VkDevice device) const {
    const State& s = *m_state;
    if (device == VK_NULL_HANDLE) {
        return false;
    }
    if (s.initialized && s.device == device) {
        // Live images bound before the first wave pass still need their
        // first transition (getRtDescriptors does it in the init command).
        return s.animatedWaves.layout != VK_IMAGE_LAYOUT_GENERAL ||
               s.foam.layout != VK_IMAGE_LAYOUT_GENERAL ||
               s.shoreTex.layout != VK_IMAGE_LAYOUT_GENERAL ||
               s.rtBodyBuffer == VK_NULL_HANDLE || s.rtFallbackSampler == VK_NULL_HANDLE;
    }
    if (s.rtFallbackDevice == device &&
        s.rtFallbackWaves.layout == VK_IMAGE_LAYOUT_GENERAL &&
        s.rtFallbackFoam.layout == VK_IMAGE_LAYOUT_GENERAL &&
        s.rtFallbackShore.layout == VK_IMAGE_LAYOUT_GENERAL &&
        s.rtFallbackSampler != VK_NULL_HANDLE &&
        s.rtBodyBuffer != VK_NULL_HANDLE) {
        return false;
    }
    return true;
}

uint32_t WaterVulkanRenderer::getRtDescriptors(VkDevice device,
                                               VkPhysicalDevice physicalDevice,
                                               VkCommandBuffer optionalInitCmd,
                                               VkImageView& outAnimatedWavesView,
                                               VkImageView& outFoamView,
                                               VkSampler& outRepeatSampler,
                                               VkBuffer& outBodyParamsBuffer,
                                               VkImageView& outShoreFieldView,
                                               VkSampler& outShoreSampler) {
    outShoreFieldView = VK_NULL_HANDLE;
    outShoreSampler = VK_NULL_HANDLE;
    outAnimatedWavesView = VK_NULL_HANDLE;
    outFoamView = VK_NULL_HANDLE;
    outRepeatSampler = VK_NULL_HANDLE;
    outBodyParamsBuffer = VK_NULL_HANDLE;
    if (device == VK_NULL_HANDLE || physicalDevice == VK_NULL_HANDLE) {
        return 0;
    }

    State& s = *m_state;
    if (s.rtFallbackDevice != VK_NULL_HANDLE && s.rtFallbackDevice != device) {
        destroyRtFallback(s);
    }

    if (s.rtFallbackSampler == VK_NULL_HANDLE) {
        VkSamplerCreateInfo rci{};
        rci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        rci.magFilter = VK_FILTER_LINEAR;
        rci.minFilter = VK_FILTER_LINEAR;
        rci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        rci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        rci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        vkCreateSampler(device, &rci, nullptr, &s.rtFallbackSampler);
    }

    if (s.rtFallbackWaves.image == VK_NULL_HANDLE) {
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        createImage(device, physicalDevice, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, usage,
                    s.rtFallbackWaves, kWaterLayers);
    }
    if (s.rtFallbackFoam.image == VK_NULL_HANDLE) {
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        createImage(device, physicalDevice, 1, 1, VK_FORMAT_R16_SFLOAT, usage,
                    s.rtFallbackFoam, kWaterLayers);
    }
    if (s.rtFallbackShore.image == VK_NULL_HANDLE) {
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        createImage(device, physicalDevice, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, usage,
                    s.rtFallbackShore);
    }
    if (s.rtBodyBuffer == VK_NULL_HANDLE) {
        const VkDeviceSize ssboSize = sizeof(GpuWaterBodyParams) * kMaxDrawnWaterBodies;
        std::vector<GpuWaterBodyParams> zeroes(kMaxDrawnWaterBodies);
        createHostBuffer(device, physicalDevice, ssboSize,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, zeroes.data(),
                         s.rtBodyBuffer, s.rtBodyBufferMem, &s.rtBodyBufferMapped);
        s.rtBodySyncedLayoutVersion = 0;
    }
    s.rtFallbackDevice = device;

    if (optionalInitCmd != VK_NULL_HANDLE) {
        if (s.rtFallbackWaves.image != VK_NULL_HANDLE &&
            s.rtFallbackWaves.layout != VK_IMAGE_LAYOUT_GENERAL) {
            ensureGeneral(optionalInitCmd, s.rtFallbackWaves, true);
        }
        if (s.rtFallbackFoam.image != VK_NULL_HANDLE &&
            s.rtFallbackFoam.layout != VK_IMAGE_LAYOUT_GENERAL) {
            ensureGeneral(optionalInitCmd, s.rtFallbackFoam, true);
        }
        if (s.rtFallbackShore.image != VK_NULL_HANDLE &&
            s.rtFallbackShore.layout != VK_IMAGE_LAYOUT_GENERAL) {
            ensureGeneral(optionalInitCmd, s.rtFallbackShore, true);
        }
        // The RT instance's live images, bound before its first wave pass:
        // cleared to a flat sea, then the trace command's FFT fills them.
        if (s.initialized && s.device == device) {
            ensureGeneral(optionalInitCmd, s.animatedWaves, true);
            ensureGeneral(optionalInitCmd, s.foam, true);
            ensureShoreTexReadable(s, optionalInitCmd);
        }
    }

    const WaterWorld& world = WaterWorld::global();
    // The shore region rides in the body record: re-pack when it moves too.
    if (s.rtBodyBufferMapped && (s.rtBodySyncedLayoutVersion != world.layoutVersion() ||
                                 s.rtBodySyncedShoreVersion != s.shoreTexVersion)) {
        const std::shared_ptr<const WaterWaveSetTable> rtSets = acquireWaterWaveSets(world);
        std::vector<GpuWaterBodyParams> packed(kMaxDrawnWaterBodies);
        uint32_t count = 0;
        for (const WaterBody& b : world.bodies()) {
            if (count >= kMaxDrawnWaterBodies) break;
            GpuWaterBodyParams g{};
            g.boundsMinElevation[0] = b.boundsMin.x;
            g.boundsMinElevation[1] = b.boundsMin.y;
            g.boundsMinElevation[2] = b.boundsMin.z;
            g.boundsMinElevation[3] = b.elevation;
            g.boundsMaxDepth[0] = b.boundsMax.x;
            g.boundsMaxDepth[1] = b.boundsMax.y;
            g.boundsMaxDepth[2] = b.boundsMax.z;
            g.boundsMaxDepth[3] = b.defaultDepth;
            g.absorption[0] = b.material.absorptionRgb.x;
            g.absorption[1] = b.material.absorptionRgb.y;
            g.absorption[2] = b.material.absorptionRgb.z;
            g.absorption[3] = b.material.absorptionDensity;
            g.scattering[0] = b.material.scatteringRgb.x;
            g.scattering[1] = b.material.scatteringRgb.y;
            g.scattering[2] = b.material.scatteringRgb.z;
            g.scattering[3] = b.material.scatteringAnisotropy;
            g.waveParams[0] = b.waves.windSpeedMps;
            g.waveParams[1] = b.waves.windDirectionRad;
            g.waveParams[2] = b.waves.heightScale;
            g.waveParams[3] = b.waves.choppiness;
            g.foamParams[0] = b.foam.amount;
            g.foamParams[1] = b.foam.jacobianThreshold;
            g.foamParams[2] = b.foam.shoreDistance;
            g.foamParams[3] = b.foam.shoreIntensity;
            uint32_t flags = 0;
            if (b.isInfinite) flags |= 1u;
            if (b.enabled) flags |= 2u;
            // Bits 4..7: wave set (texture layers set*4 .. set*4+3), W1.
            const int waveSet = rtSets->setForBody(b.id);
            if (waveSet > 0) flags |= (static_cast<uint32_t>(waveSet) & 0xFu) << 4;
            g.identity[0] = static_cast<uint32_t>(b.kind);
            g.identity[1] = static_cast<uint32_t>(b.volumeMode);
            // RT flags 16..31: UNORM16 sediment strength.
            flags |= static_cast<uint32_t>(b.material.turbidity * 65535.0f + 0.5f) << 16;
            g.identity[2] = flags;
            g.identity[3] = static_cast<uint32_t>(b.inputPriority);
            if (s.shoreValid && std::fabs(b.elevation - s.shoreElevation) < 0.01f &&
                (b.kind == WaterBodyKind::Ocean || b.kind == WaterBodyKind::Lake)) {
                for (int k = 0; k < 4; ++k) g.shoreRegion[k] = s.shoreRegion[k];
                if (const WaterWaveSet* set = rtSets->setFor(b.id)) {
                    const ShoreWaveParams sw = shoreWaveParams(b, set->stats, world.timeSeconds());
                    g.shoreWave[0] = sw.breakerHeight;
                    g.shoreWave[1] = sw.period;
                    g.shoreWave[2] = sw.runup;
                }
            }
            packed[count++] = g;
        }
        std::memcpy(s.rtBodyBufferMapped, packed.data(),
                    sizeof(GpuWaterBodyParams) * kMaxDrawnWaterBodies);
        s.rtBodyCount = count;
        s.rtBodySyncedLayoutVersion = world.layoutVersion();
        s.rtBodySyncedShoreVersion = s.shoreTexVersion;
    }
    // The surf phase follows the water clock every trace (the RT camera clock
    // is wall time). One float per body; a trace in flight reads either value.
    if (s.rtBodyBufferMapped) {
        GpuWaterBodyParams* mapped = static_cast<GpuWaterBodyParams*>(s.rtBodyBufferMapped);
        uint32_t i = 0;
        for (const WaterBody& b : world.bodies()) {
            if (i >= s.rtBodyCount) break;
            // RT only: choppiness is already baked into the FFT displacements.
            if (b.material.turbidity > 0.0f) {
                mapped[i].waveParams[3] = static_cast<float>(
                    std::fmod(world.timeSeconds(), 3600.0));
            }
            const float period = mapped[i].shoreWave[1];
            mapped[i].shoreWave[3] = period > 0.0f
                ? static_cast<float>(std::fmod(world.timeSeconds() * b.waves.timeScale / period, 4096.0))
                : 0.0f;
            ++i;
        }
    }

    const bool useLive = s.initialized && s.device == device &&
                         s.animatedWaves.layout == VK_IMAGE_LAYOUT_GENERAL &&
                         s.foam.layout == VK_IMAGE_LAYOUT_GENERAL &&
                         s.repeatLinearSampler != VK_NULL_HANDLE;
    outAnimatedWavesView = useLive ? s.animatedWaves.view : s.rtFallbackWaves.view;
    outFoamView = useLive ? s.foam.view : s.rtFallbackFoam.view;
    outRepeatSampler = useLive ? s.repeatLinearSampler : s.rtFallbackSampler;
    outBodyParamsBuffer = s.rtBodyBuffer;
    const bool shoreLive = s.initialized && s.device == device &&
                           s.shoreTex.layout == VK_IMAGE_LAYOUT_GENERAL && s.linearSampler != VK_NULL_HANDLE;
    outShoreFieldView = shoreLive ? s.shoreTex.view : s.rtFallbackShore.view;
    outShoreSampler = shoreLive ? s.linearSampler : s.rtFallbackSampler;
    return world.bodies().empty() ? 0u : s.rtBodyCount;
}

SceneShoreBinding WaterVulkanRenderer::sceneShoreBinding(VkDevice device) const {
    SceneShoreBinding out;
    if (!m_state || m_rayTracingOnly) {
        return out;
    }
    const vkd::State& s = *m_state;
    if (!s.initialized || s.device != device || s.shoreTex.view == VK_NULL_HANDLE ||
        s.shoreTex.layout != VK_IMAGE_LAYOUT_GENERAL || s.linearSampler == VK_NULL_HANDLE) {
        return out;
    }
    out.view = s.shoreTex.view;
    out.sampler = s.linearSampler;
    if (!s.shoreValid) {
        return out;
    }
    // The field belongs to the primary ocean/lake at its plane (as the water
    // surface draw decides it); its surf is what the sand remembers.
    const WaterWorld& world = WaterWorld::global();
    for (const WaterBody& b : world.bodies()) {
        if (!b.enabled || std::fabs(b.elevation - s.shoreElevation) >= 0.01f ||
            (b.kind != WaterBodyKind::Ocean && b.kind != WaterBodyKind::Lake)) {
            continue;
        }
        const std::shared_ptr<const WaterWaveSetTable> sets = acquireWaterWaveSets(world);
        const WaterWaveSet* set = sets ? sets->setFor(b.id) : nullptr;
        if (!set) {
            break;
        }
        const ShoreWaveParams sw = shoreWaveParams(b, set->stats, world.timeSeconds());
        if (!(sw.period > 0.0f) || !(sw.runup > 0.0f)) {
            break;
        }
        for (int k = 0; k < 4; ++k) out.region[k] = s.shoreRegion[k];
        out.wave[0] = sw.breakerHeight;
        out.wave[1] = sw.period;
        out.wave[2] = sw.runup;
        out.wave[3] = sw.phase;
        out.elevation = s.shoreElevation;
        out.active = true;
        break;
    }
    return out;
}

WaterVulkanRenderer& WaterVulkanRenderer::global() {
    static WaterVulkanRenderer instance(false);
    return instance;
}

WaterVulkanRenderer& WaterVulkanRenderer::forRayTracing() {
    static WaterVulkanRenderer instance(true);
    return instance;
}

WaterVulkanRenderer::WaterVulkanRenderer(bool rayTracingOnly)
    : m_state(std::make_unique<State>()), m_rayTracingOnly(rayTracingOnly) {}

WaterVulkanRenderer::~WaterVulkanRenderer() {
    shutdown();
}

void WaterVulkanRenderer::shutdownIfDevice(VkDevice device) {
    const State& s = *m_state;
    if (device != VK_NULL_HANDLE && (s.device == device || s.rtFallbackDevice == device)) {
        shutdown();
    }
}

double WaterVulkanRenderer::lastWaveTime() const {
    return m_state->lastWaveTime;
}

uint64_t WaterVulkanRenderer::lastWaveLayout() const {
    return m_state->lastWaveLayout;
}

uint32_t WaterVulkanRenderer::fftResolution() const {
    return m_state->fftRes;
}

bool WaterVulkanRenderer::recordRtSurfacePass(VkCommandBuffer cmd,
                                              const Vec3& cameraPos,
                                              const WaterRtSurfaceTarget* targets,
                                              uint32_t targetCount) {
    State& s = *m_state;
    if (!m_rayTracingOnly || !s.initialized || s.rtDisplacePipeline == VK_NULL_HANDLE ||
        s.rtDisplaceDescSet == VK_NULL_HANDLE || cmd == VK_NULL_HANDLE ||
        targets == nullptr || targetCount == 0) {
        return false;
    }
    // The wave pass may not have run yet (no spectral body): the array must
    // still be in GENERAL before the displace shader samples it.
    ensureGeneral(cmd, s.animatedWaves, true);
    ensureShoreTexReadable(s, cmd);

    // The previous trace may still read the BLAS vertex buffers this pass
    // overwrites (other frame slot; queue order covers it, the barrier
    // makes it a dependency), and the wave pass just wrote the array.
    VkMemoryBarrier pre{};
    pre.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    pre.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                        VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                        VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    pre.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                             VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR |
                             VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &pre, 0, nullptr, 0, nullptr);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.rtDisplacePipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.rtDisplacePipeLayout,
                            0, 1, &s.rtDisplaceDescSet, 0, nullptr);
    // Same snapping as the raster clipmap (one FFT texel of the 16 m
    // cascade), so the grid does not swim as the camera moves.
    const float texel = 64.0f / static_cast<float>((std::max)(s.fftRes, 1u));
    const float originX = std::floor(cameraPos.x / texel) * texel;
    const float originZ = std::floor(cameraPos.z / texel) * texel;
    bool recorded = false;
    for (uint32_t i = 0; i < targetCount; ++i) {
        const WaterRtSurfaceTarget& t = targets[i];
        if (t.restVertices == 0 || t.positions == 0 || t.restXZ == 0 || t.vertexCount == 0) {
            continue;
        }
        GpuWaterRtDisplacePush push{};
        push.restVertices = t.restVertices;
        push.positions = t.positions;
        push.restXZ = t.restXZ;
        push.originElevation[0] = originX;
        push.originElevation[1] = originZ;
        push.originElevation[2] = t.body.elevation;
        push.originElevation[3] = t.body.peakWavelengthMeters;
        push.boundsXZ[0] = t.body.boundsMinXZ[0];
        push.boundsXZ[1] = t.body.boundsMinXZ[1];
        push.boundsXZ[2] = t.body.boundsMaxXZ[0];
        push.boundsXZ[3] = t.body.boundsMaxXZ[1];
        push.params[0] = t.vertexCount;
        push.params[1] = t.body.waveLayerBase;
        push.params[2] = (t.body.infinite ? 0u : 1u) | (t.body.hasWaves ? 2u : 0u);
        // W4a: the shore field is the primary ocean/lake's (same plane).
        if (s.shoreValid && std::fabs(t.body.elevation - s.shoreElevation) < 0.01f) {
            for (int k = 0; k < 4; ++k) push.shoreRegion[k] = s.shoreRegion[k];
            for (int k = 0; k < 4; ++k) push.shoreWave[k] = t.body.shoreWave[k];
        }
        vkCmdPushConstants(cmd, s.rtDisplacePipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(push), &push);
        vkCmdDispatch(cmd, (t.vertexCount + 63u) / 64u, 1, 1);
        recorded = true;
    }

    // Positions feed the BLAS refit; rest XZ is read by closest-hit.
    VkMemoryBarrier post{};
    post.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    post.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    post.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                             VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
                         0, 1, &post, 0, nullptr, 0, nullptr);
    return recorded;
}

bool WaterVulkanRenderer::isReady() const {
    return m_state->initialized;
}

bool WaterVulkanRenderer::wantsFrame() const {
    const State& s = *m_state;
    const WaterWorld& world = WaterWorld::global();
    if (world.bodies().empty()) {
        return false;
    }
    if (!s.initialized) {
        return true; // first wave pass not recorded yet
    }
    // A redraw is needed only when what the GPU holds is stale or a probe
    // waits for frames to retire. Realtime advancing time makes this true
    // every frame; a paused or Static clock lets the viewport go idle.
    return !(world.timeSeconds() == s.lastWaveTime) ||
           s.lastWaveLayout != world.layoutVersion() ||
           WaterWaveProbeMailbox::global().pending() || s.probe.busy() ||
           WaterDynamicProbeMailbox::global().pending() || s.dynProbeInFlight ||
           WaterInteractionQueue::global().shoreFieldVersion() != s.shoreTexVersion;
}

VkImageView WaterVulkanRenderer::animatedWavesView() const {
    return m_state->animatedWaves.view;
}

VkImageView WaterVulkanRenderer::foamView() const {
    return m_state->foam.view;
}

bool WaterVulkanRenderer::ensureInitialized(VkDevice device,
                                            VkPhysicalDevice physicalDevice,
                                            const std::string& shaderDir) {
    State& s = *m_state;
    if (s.initialized && s.device == device) {
        return true;
    }
    if (s.device != VK_NULL_HANDLE) {
        shutdown();
    }
    if (device == VK_NULL_HANDLE || physicalDevice == VK_NULL_HANDLE) {
        return false;
    }

    s.device = device;
    s.physicalDevice = physicalDevice;
#ifdef __ANDROID__
    s.fftRes = 64;
#else
    s.fftRes = 128;
#endif

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(device, &sci, nullptr, &s.linearSampler) != VK_SUCCESS) {
        shutdown();
        return false;
    }
    // W4a shore field: one fixed image for the life of the device (see State).
    if (!createImage(device, physicalDevice, State::kShoreTexRes, State::kShoreTexRes,
                     VK_FORMAT_R16G16B16A16_SFLOAT,
                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, s.shoreTex)) {
        shutdown();
        return false;
    }
    s.shoreTexVersion = 0;
    s.shoreValid = false;

    VkSamplerCreateInfo rci = sci;
    rci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    rci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    rci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    if (vkCreateSampler(device, &rci, nullptr, &s.repeatLinearSampler) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    // Rivers are seen at a grazing angle: without anisotropy their detail blurs
    // away along the view. The backend enables the feature wherever it exists.
    VkSamplerCreateInfo dci = rci;
    dci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    dci.maxLod = VK_LOD_CLAMP_NONE;
    VkPhysicalDeviceFeatures features{};
    vkGetPhysicalDeviceFeatures(physicalDevice, &features);
    if (features.samplerAnisotropy == VK_TRUE) {
        dci.anisotropyEnable = VK_TRUE;
        dci.maxAnisotropy = 4.0f;
    }
    if (vkCreateSampler(device, &dci, nullptr, &s.detailSampler) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    VkSamplerCreateInfo nci = sci;
    nci.magFilter = VK_FILTER_NEAREST;
    nci.minFilter = VK_FILTER_NEAREST;
    nci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    if (vkCreateSampler(device, &nci, nullptr, &s.nearestSampler) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    // W2b stand-in for the sun cascade atlas; never sampled (cascade count 0).
    VkSamplerCreateInfo cci = sci;
    cci.compareEnable = VK_TRUE;
    cci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    if (!m_rayTracingOnly &&
        (vkCreateSampler(device, &cci, nullptr, &s.shadowFallbackSampler) != VK_SUCCESS ||
         !createImage(device, physicalDevice, 1, 1, VK_FORMAT_D32_SFLOAT,
                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                      s.shadowFallback) ||
         !createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R16G16B16A16_SFLOAT,
                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                      s.prevWaves, kWaterLayers))) {
        shutdown();
        return false;
    }
    s.prevWavesStale = false;

    const VkImageUsageFlags storageUsage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R32G32_SFLOAT, storageUsage, s.specHeight) ||
        !createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R32G32_SFLOAT, storageUsage, s.specDispX) ||
        !createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R32G32_SFLOAT, storageUsage, s.specDispZ) ||
        !createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R32G32_SFLOAT, storageUsage, s.ifftScratch) ||
        !createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R16G16B16A16_SFLOAT,
                     storageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, s.animatedWaves, kWaterLayers) ||
        !createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R16_SFLOAT, storageUsage, s.foam, kWaterLayers) ||
        !createDeviceBuffer(device, physicalDevice,
                            static_cast<VkDeviceSize>(kWaterLayers) * s.fftRes * s.fftRes *
                                sizeof(WaterH0Texel),
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            s.h0Buffer, s.h0Mem)) {
        shutdown();
        return false;
    }
    for (uint32_t c = 0; c < kWaterLayers; ++c) {
        s.animatedWavesSliceViews[c] = createSliceView(device, s.animatedWaves, c);
        s.foamSliceViews[c] = createSliceView(device, s.foam, c);
        if (s.animatedWavesSliceViews[c] == VK_NULL_HANDLE || s.foamSliceViews[c] == VK_NULL_HANDLE) {
            shutdown();
            return false;
        }
    }

    auto bStorage = [](uint32_t binding) {
        VkDescriptorSetLayoutBinding b{};
        b.binding = binding;
        b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        return b;
    };
    auto bSampler = [](uint32_t binding) {
        VkDescriptorSetLayoutBinding b{};
        b.binding = binding;
        b.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        return b;
    };

    auto bBuffer = [](uint32_t binding) {
        VkDescriptorSetLayoutBinding b{};
        b.binding = binding;
        b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b.descriptorCount = 1;
        b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        return b;
    };

    if (!createComputePipeline(device, shaderDir + "/water_fft_spectrum.spv",
                               {bStorage(0), bStorage(1), bStorage(2), bBuffer(3)},
                               sizeof(GpuWaterSpectrumPush),
                               s.spectrumLayout, s.spectrumPipeLayout, s.spectrumPipeline) ||
        !createComputePipeline(device, shaderDir + "/water_fft_ifft.spv",
                               {bStorage(0), bStorage(1)},
                               sizeof(GpuWaterIfftPush),
                               s.ifftLayout, s.ifftPipeLayout, s.ifftPipeline) ||
        !createComputePipeline(device, shaderDir + "/water_fft_combine.spv",
                               {bStorage(0), bStorage(1), bStorage(2), bStorage(3), bStorage(4)},
                               sizeof(GpuWaterCombinePush),
                               s.combineLayout, s.combinePipeLayout, s.combinePipeline) ||
        (!m_rayTracingOnly &&
         !createComputePipeline(device, shaderDir + "/water_underwater.spv",
                                {bSampler(0), bSampler(1), bStorage(2), bSampler(3),
                                 {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
                                  VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                 bSampler(5), bSampler(6), bSampler(7)},
                                sizeof(GpuWaterUnderwaterPush),
                                s.uwLayout, s.uwPipeLayout, s.uwPipeline))) {
        shutdown();
        return false;
    }

    // Combine needs one set per wave layer (5 storage images each).
    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 72 + 5 * kWaterLayers},
        // A river set holds 8 samplers and the UBO; one per drawn body and slot.
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 100 + 8 * kWaterFrameSlots * kMaxDrawnWaterBodies},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 18 + kWaterFrameSlots * kMaxDrawnWaterBodies},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 50 + kWaterLayers + kWaterFrameSlots * kMaxDrawnWaterBodies;
    dpci.poolSizeCount = 4;
    dpci.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(device, &dpci, nullptr, &s.descPool) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    s.spectrumDescSet = allocSet(device, s.descPool, s.spectrumLayout);
    writeStorageImage(device, s.spectrumDescSet, 0, s.specHeight.view);
    writeStorageImage(device, s.spectrumDescSet, 1, s.specDispX.view);
    writeStorageImage(device, s.spectrumDescSet, 2, s.specDispZ.view);
    writeStorageBuffer(device, s.spectrumDescSet, 3, s.h0Buffer, VK_WHOLE_SIZE);

    OwnedImage* fields[3] = {&s.specHeight, &s.specDispX, &s.specDispZ};
    for (int f = 0; f < 3; ++f) {
        s.ifftDescSets[f * 2 + 0] = allocSet(device, s.descPool, s.ifftLayout);
        writeStorageImage(device, s.ifftDescSets[f * 2 + 0], 0, fields[f]->view);
        writeStorageImage(device, s.ifftDescSets[f * 2 + 0], 1, s.ifftScratch.view);

        s.ifftDescSets[f * 2 + 1] = allocSet(device, s.descPool, s.ifftLayout);
        writeStorageImage(device, s.ifftDescSets[f * 2 + 1], 0, s.ifftScratch.view);
        writeStorageImage(device, s.ifftDescSets[f * 2 + 1], 1, fields[f]->view);
    }

    for (uint32_t c = 0; c < kWaterLayers; ++c) {
        s.combineDescSets[c] = allocSet(device, s.descPool, s.combineLayout);
        writeStorageImage(device, s.combineDescSets[c], 0, s.specHeight.view);
        writeStorageImage(device, s.combineDescSets[c], 1, s.specDispX.view);
        writeStorageImage(device, s.combineDescSets[c], 2, s.specDispZ.view);
        writeStorageImage(device, s.combineDescSets[c], 3, s.animatedWavesSliceViews[c]);
        writeStorageImage(device, s.combineDescSets[c], 4, s.foamSliceViews[c]);
    }

    if (m_rayTracingOnly) {
        // The RT backend needs the waves and the grid displacement, nothing
        // that draws: no raster surface, underwater, SWE or river pipelines.
        // A missing displace shader is soft: the FFT still feeds the RT
        // normals, and recordRtSurfacePass reports false (no RT grid).
        if (createComputePipeline(device, shaderDir + "/water_rt_displace.spv",
                                  {bSampler(0), bSampler(1)}, sizeof(GpuWaterRtDisplacePush),
                                  s.rtDisplaceLayout, s.rtDisplacePipeLayout,
                                  s.rtDisplacePipeline)) {
            s.rtDisplaceDescSet = allocSet(device, s.descPool, s.rtDisplaceLayout);
            writeCombinedSampler(device, s.rtDisplaceDescSet, 0, s.animatedWaves.view,
                                 s.repeatLinearSampler, VK_IMAGE_LAYOUT_GENERAL);
            // W4a shore field: fixed image, written once (shoaling near land).
            writeCombinedSampler(device, s.rtDisplaceDescSet, 1, s.shoreTex.view,
                                 s.linearSampler, VK_IMAGE_LAYOUT_GENERAL);
        } else {
            std::fprintf(stderr, "[Water] water_rt_displace.spv unavailable: no RT water surface\n");
        }
        s.initialized = true;
        return true;
    }

    for (uint32_t slot = 0; slot < kWaterFrameSlots; ++slot) {
        s.uwDescSets[slot] = allocSet(device, s.descPool, s.uwLayout);
    }

    // W4b dynamic waves: the images are mandatory (the surface binds one at
    // binding 7), the step pipeline is optional (flat field without it).
    if (!createDynamicWaves(s, shaderDir)) {
        shutdown();
        return false;
    }

    // 15 rings, 6 m -> 98 km. The surface must pass the real horizon of a high
    // viewpoint (62 km from 300 m); 9 rings ended at 1536 m, and from a hill the
    // sea stopped at a visible square edge. The path tracer keeps 9 plus a skirt.
    const WaterClipmapMesh mesh = WaterCascadeManager::buildClipmapMesh(15, 32, 6.0f);
    if (!mesh.vertices.empty() && !mesh.indices.empty() &&
        createHostBuffer(device, physicalDevice,
                         mesh.vertices.size() * sizeof(WaterClipmapVertex),
                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, mesh.vertices.data(),
                         s.clipmapVB, s.clipmapVBMem) &&
        createHostBuffer(device, physicalDevice,
                         mesh.indices.size() * sizeof(uint32_t),
                         VK_BUFFER_USAGE_INDEX_BUFFER_BIT, mesh.indices.data(),
                         s.clipmapIB, s.clipmapIBMem) &&
        createHostBuffer(device, physicalDevice,
                         kWaterFrameSlots * kSlwUboStride * kMaxDrawnWaterBodies,
                         VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr,
                         s.slwUbo, s.slwUboMem, &s.slwUboMapped) &&
        createSlwPipelineAndPass(s, shaderDir)) {
        s.clipmapIndexCount = static_cast<uint32_t>(mesh.indices.size());
        for (uint32_t slot = 0; slot < kWaterFrameSlots; ++slot) {
            s.slwDescSets[slot] = allocSet(device, s.descPool, s.slwLayout);
        }

        // Optional: without it the water still moves right, but fog, DoF, TAA
        // and FSR see the bed's depth (water.status raster_frame.depth_merged).
        if (!createDepthMerge(s, shaderDir)) {
            std::fprintf(stderr, "[Water] water_depth_merge_*.spv unavailable: water depth stays out of the scene depth\n");
        }

        // Optional live River ribbon pipeline sharing s.slwRenderPass.
        VkDescriptorSetLayoutBinding rBind[9]{};
        rBind[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        rBind[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        rBind[2] = {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        rBind[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        // W6a: baked flow field, and the W4b dynamic waves (wakes on rivers).
        const VkShaderStageFlags riverVF = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        rBind[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, riverVF, nullptr};
        rBind[5] = {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, riverVF, nullptr};
        VkDescriptorSetLayoutCreateInfo rdsl{};
        rdsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        // W2b: the sun cascade atlas and the cloud shadow map.
        rBind[6] = {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        rBind[7] = {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        // W6d: foam and ripple detail.
        rBind[8] = {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        rdsl.bindingCount = 9;
        rdsl.pBindings = rBind;
        if (vkCreateDescriptorSetLayout(device, &rdsl, nullptr, &s.riverLayout) == VK_SUCCESS) {
            VkPushConstantRange rpcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(GpuRiverVertexPush)};
            VkPipelineLayoutCreateInfo rpli{};
            rpli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            rpli.setLayoutCount = 1;
            rpli.pSetLayouts = &s.riverLayout;
            rpli.pushConstantRangeCount = 1;
            rpli.pPushConstantRanges = &rpcr;
            if (vkCreatePipelineLayout(device, &rpli, nullptr, &s.riverPipeLayout) == VK_SUCCESS) {
                // The ribbon and what a waterfall adds to it (W6b) share the
                // vertex format (4 x vec4), the set, the push and the states.
                static_assert(sizeof(WaterRiverVertex) == sizeof(WaterFallVertex));
                auto makeRiverPipeline = [&](const char* vertName, const char* fragName, bool depthWrite) {
                    VkPipeline pipe = VK_NULL_HANDLE;
                    const auto rv = loadSpvWords(shaderDir + vertName);
                    const auto rf = loadSpvWords(shaderDir + fragName);
                    if (rv.empty() || rf.empty()) return pipe;
                    auto mk = [device](const std::vector<uint32_t>& w) {
                        VkShaderModuleCreateInfo sm{};
                        sm.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                        sm.codeSize = w.size() * sizeof(uint32_t);
                        sm.pCode = w.data();
                        VkShaderModule m = VK_NULL_HANDLE;
                        vkCreateShaderModule(device, &sm, nullptr, &m);
                        return m;
                    };
                    VkShaderModule vm = mk(rv);
                    VkShaderModule fm = mk(rf);
                    if (vm != VK_NULL_HANDLE && fm != VK_NULL_HANDLE) {
                        VkPipelineShaderStageCreateInfo st[2]{};
                        st[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT; st[0].module = vm; st[0].pName = "main";
                        st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; st[1].module = fm; st[1].pName = "main";
                        VkVertexInputBindingDescription rvb{0, sizeof(WaterRiverVertex), VK_VERTEX_INPUT_RATE_VERTEX};
                        VkVertexInputAttributeDescription rva[4]{
                            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
                            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
                            {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32},
                            {3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 48}
                        };
                        VkPipelineVertexInputStateCreateInfo rvi{};
                        rvi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
                        rvi.vertexBindingDescriptionCount = 1; rvi.pVertexBindingDescriptions = &rvb;
                        rvi.vertexAttributeDescriptionCount = 4; rvi.pVertexAttributeDescriptions = rva;
                        VkPipelineInputAssemblyStateCreateInfo ria{};
                        ria.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
                        ria.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                        VkPipelineViewportStateCreateInfo rvp{};
                        rvp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
                        rvp.viewportCount = 1; rvp.scissorCount = 1;
                        VkPipelineRasterizationStateCreateInfo rrs{};
                        rrs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
                        rrs.polygonMode = VK_POLYGON_MODE_FILL;
                        rrs.cullMode = VK_CULL_MODE_NONE;
                        rrs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
                        rrs.lineWidth = 1.0f;
                        VkPipelineMultisampleStateCreateInfo rms{};
                        rms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
                        rms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
                        VkPipelineDepthStencilStateCreateInfo rds{};
                        rds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
                        rds.depthTestEnable = VK_TRUE; rds.depthWriteEnable = depthWrite ? VK_TRUE : VK_FALSE;
                        rds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
                        VkPipelineColorBlendAttachmentState rcba{};
                        rcba.blendEnable = VK_TRUE;
                        rcba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
                        rcba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
                        rcba.colorBlendOp = VK_BLEND_OP_ADD;
                        rcba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
                        rcba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                        rcba.alphaBlendOp = VK_BLEND_OP_ADD;
                        rcba.colorWriteMask = 0xF;
                        // Motion and reactive (W2b) as in the ocean pipeline. Spray
                        // (no depth writes) leaves the motion of what is behind it
                        // and adds to the reactive value.
                        VkPipelineColorBlendAttachmentState rcbas[3]{rcba, {}, {}};
                        rcbas[1].colorWriteMask =
                            depthWrite ? (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT) : 0u;
                        rcbas[2].colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
                        if (!depthWrite) {
                            rcbas[2].blendEnable = VK_TRUE;
                            rcbas[2].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                            rcbas[2].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                            rcbas[2].colorBlendOp = VK_BLEND_OP_MAX;
                            rcbas[2].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                            rcbas[2].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                            rcbas[2].alphaBlendOp = VK_BLEND_OP_MAX;
                        }
                        VkPipelineColorBlendStateCreateInfo rcb{};
                        rcb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
                        rcb.attachmentCount = 3; rcb.pAttachments = rcbas;
                        VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
                        VkPipelineDynamicStateCreateInfo rdyn{};
                        rdyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
                        rdyn.dynamicStateCount = 2; rdyn.pDynamicStates = dyn;
                        VkGraphicsPipelineCreateInfo rgpci{};
                        rgpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
                        rgpci.stageCount = 2; rgpci.pStages = st;
                        rgpci.pVertexInputState = &rvi; rgpci.pInputAssemblyState = &ria;
                        rgpci.pViewportState = &rvp; rgpci.pRasterizationState = &rrs;
                        rgpci.pMultisampleState = &rms; rgpci.pDepthStencilState = &rds;
                        rgpci.pColorBlendState = &rcb; rgpci.pDynamicState = &rdyn;
                        rgpci.layout = s.riverPipeLayout; rgpci.renderPass = s.slwRenderPass;
                        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &rgpci, nullptr, &pipe);
                    }
                    if (vm != VK_NULL_HANDLE) vkDestroyShaderModule(device, vm, nullptr);
                    if (fm != VK_NULL_HANDLE) vkDestroyShaderModule(device, fm, nullptr);
                    return pipe;
                };
                // The ribbon writes depth: a pool behind an overhanging lip must
                // not draw over the water in front of it. Spray never does.
#ifdef __ANDROID__
                s.riverPipeline = makeRiverPipeline("/water_river_vert.spv", "/water_river_mobile_frag.spv", true);
                s.fallPipeline = makeRiverPipeline("/water_fall_vert.spv", "/water_fall_mobile_frag.spv", false);
#else
                s.riverPipeline = makeRiverPipeline("/water_river_vert.spv", "/water_river_frag.spv", true);
                s.fallPipeline = makeRiverPipeline("/water_fall_vert.spv", "/water_fall_frag.spv", false);
#endif
                if (s.riverPipeline != VK_NULL_HANDLE) {
                    for (uint32_t slot = 0; slot < kWaterFrameSlots; ++slot) {
                        for (State::RiverSet& rs : s.riverSets[slot]) {
                            rs.set = allocSet(device, s.descPool, s.riverLayout);
                        }
                    }
                }
            }
        }
    }

    s.initialized = true;
    return true;
}

void WaterVulkanRenderer::shutdown() {
    State& s = *m_state;
    if (s.device == VK_NULL_HANDLE) {
        destroyRtFallback(s);
        return;
    }
    VkDevice dev = s.device;

    auto destroyPipe = [dev](VkPipeline& p, VkPipelineLayout& pl, VkDescriptorSetLayout& dsl) {
        if (p != VK_NULL_HANDLE) { vkDestroyPipeline(dev, p, nullptr); p = VK_NULL_HANDLE; }
        if (pl != VK_NULL_HANDLE) { vkDestroyPipelineLayout(dev, pl, nullptr); pl = VK_NULL_HANDLE; }
        if (dsl != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(dev, dsl, nullptr); dsl = VK_NULL_HANDLE; }
    };

    destroyPipe(s.spectrumPipeline, s.spectrumPipeLayout, s.spectrumLayout);
    destroyPipe(s.ifftPipeline, s.ifftPipeLayout, s.ifftLayout);
    destroyPipe(s.combinePipeline, s.combinePipeLayout, s.combineLayout);
    destroyPipe(s.uwPipeline, s.uwPipeLayout, s.uwLayout);
    destroyPipe(s.slwPipeline, s.slwPipeLayout, s.slwLayout);
    if (s.fallPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(dev, s.fallPipeline, nullptr);
        s.fallPipeline = VK_NULL_HANDLE;
    }
    destroyPipe(s.riverPipeline, s.riverPipeLayout, s.riverLayout);
    destroyPipe(s.rtDisplacePipeline, s.rtDisplacePipeLayout, s.rtDisplaceLayout);
    s.rtDisplaceDescSet = VK_NULL_HANDLE;
    for (RiverGpuMesh& rm : s.riverMeshes) {
        destroyBuffer(dev, rm.vb, rm.vbMem);
        destroyBuffer(dev, rm.ib, rm.ibMem);
        destroyBuffer(dev, rm.fallVb, rm.fallVbMem);
        destroyBuffer(dev, rm.fallIb, rm.fallIbMem);
        destroyImage(dev, rm.flow);
    }
    s.riverMeshes.clear();
    s.cachedRiverLayoutVersion = 0;
    s.cachedRiverFlowVersion = ~0ull;
    destroyImage(dev, s.riverNoFlow);
    destroyImage(dev, s.riverDetail);
    for (auto& slotSets : s.riverSets) {
        for (State::RiverSet& rs : slotSets) rs = State::RiverSet{}; // freed with the pool
    }

    if (s.slwFramebuffer != VK_NULL_HANDLE) {
        vkDestroyFramebuffer(dev, s.slwFramebuffer, nullptr);
        s.slwFramebuffer = VK_NULL_HANDLE;
    }
    for (VkRenderPass* rp : {&s.slwRenderPass, &s.slwRenderPassClearMotion, &s.mergeRenderPass}) {
        if (*rp != VK_NULL_HANDLE) vkDestroyRenderPass(dev, *rp, nullptr);
        *rp = VK_NULL_HANDLE;
    }
    destroyPipe(s.mergePipeline, s.mergePipeLayout, s.mergeLayout);
    if (s.mergeFramebuffer != VK_NULL_HANDLE) {
        vkDestroyFramebuffer(dev, s.mergeFramebuffer, nullptr);
        s.mergeFramebuffer = VK_NULL_HANDLE;
    }
    s.cachedMergeDepthView = VK_NULL_HANDLE;
    s.cachedMergeWidth = s.cachedMergeHeight = 0;
    for (VkDescriptorSet& set : s.mergeSets) set = VK_NULL_HANDLE; // freed with the pool
    s.surfaceDrawn = false;
    if (s.slwUboMapped && s.slwUboMem != VK_NULL_HANDLE) {
        vkUnmapMemory(dev, s.slwUboMem);
        s.slwUboMapped = nullptr;
    }
    destroyBuffer(dev, s.slwUbo, s.slwUboMem);
    destroyBuffer(dev, s.clipmapVB, s.clipmapVBMem);
    destroyBuffer(dev, s.clipmapIB, s.clipmapIBMem);
    s.clipmapIndexCount = 0;
    s.cachedSlwHdrView = VK_NULL_HANDLE;
    s.cachedSlwDepthView = VK_NULL_HANDLE;
    s.cachedSlwMotionView = VK_NULL_HANDLE;
    s.cachedSlwReactiveView = VK_NULL_HANDLE;
    s.cachedSlwWidth = 0;
    s.cachedSlwHeight = 0;

    if (s.descPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(dev, s.descPool, nullptr);
        s.descPool = VK_NULL_HANDLE;
    }
    if (s.linearSampler != VK_NULL_HANDLE) {
        vkDestroySampler(dev, s.linearSampler, nullptr);
        s.linearSampler = VK_NULL_HANDLE;
    }
    if (s.repeatLinearSampler != VK_NULL_HANDLE) {
        vkDestroySampler(dev, s.repeatLinearSampler, nullptr);
        s.repeatLinearSampler = VK_NULL_HANDLE;
    }
    if (s.detailSampler != VK_NULL_HANDLE) {
        vkDestroySampler(dev, s.detailSampler, nullptr);
        s.detailSampler = VK_NULL_HANDLE;
    }
    if (s.nearestSampler != VK_NULL_HANDLE) {
        vkDestroySampler(dev, s.nearestSampler, nullptr);
        s.nearestSampler = VK_NULL_HANDLE;
    }
    for (uint32_t c = 0; c < kWaterLayers; ++c) {
        if (s.animatedWavesSliceViews[c] != VK_NULL_HANDLE) {
            vkDestroyImageView(dev, s.animatedWavesSliceViews[c], nullptr);
            s.animatedWavesSliceViews[c] = VK_NULL_HANDLE;
        }
        if (s.foamSliceViews[c] != VK_NULL_HANDLE) {
            vkDestroyImageView(dev, s.foamSliceViews[c], nullptr);
            s.foamSliceViews[c] = VK_NULL_HANDLE;
        }
    }

    destroyImage(dev, s.specHeight);
    destroyImage(dev, s.specDispX);
    destroyImage(dev, s.specDispZ);
    destroyImage(dev, s.ifftScratch);
    destroyImage(dev, s.animatedWaves);
    destroyImage(dev, s.prevWaves);
    s.prevWavesStale = false;
    destroyImage(dev, s.shadowFallback);
    if (s.shadowFallbackSampler != VK_NULL_HANDLE) {
        vkDestroySampler(dev, s.shadowFallbackSampler, nullptr);
        s.shadowFallbackSampler = VK_NULL_HANDLE;
    }
    destroyImage(dev, s.foam);
    destroyBuffer(dev, s.h0Buffer, s.h0Mem);
    destroyImage(dev, s.shoreTex);
    s.shoreValid = false;
    s.shoreTexVersion = 0;
    destroyDynamicWaves(s);
    for (uint32_t slot = 0; slot < kWaterFrameSlots; ++slot) {
        destroyImage(dev, s.uwSrc[slot]);
        destroyImage(dev, s.uwOut[slot]);
        destroyImage(dev, s.slwSceneColor[slot]);
        destroyImage(dev, s.slwWaterDepth);
        s.cachedUwDepthView[slot] = VK_NULL_HANDLE;
        s.cachedSlwSetDepthView[slot] = VK_NULL_HANDLE;
        s.cachedSlwSetColorView[slot] = VK_NULL_HANDLE;
        s.cachedSlwSetEnvView[slot] = VK_NULL_HANDLE;
        s.cachedSlwSetEnvSampler[slot] = VK_NULL_HANDLE;
        s.cachedSlwSetShoreView[slot] = VK_NULL_HANDLE;
        s.cachedSlwSetDynView[slot] = VK_NULL_HANDLE;
        s.uwDescSets[slot] = VK_NULL_HANDLE;
        s.slwDescSets[slot] = VK_NULL_HANDLE;
    }

    s.frameSlot = 0;
    // Shutdown runs with the device drained (releaseRasterTargets), so the
    // fence argument is moot: free everything still waiting.
    s.retire.destroyAll(dev);
    s.probe.destroy(dev);
    s.frameCounter = 0;
    s.lastWaveTime = std::numeric_limits<double>::quiet_NaN();
    s.lastWaveLayout = 0;
    s.lastFrameTime = std::numeric_limits<double>::quiet_NaN();
    s.wavesSeenFrame = 0;
    s.openWaterInView = false;
    s.wavesHeld = false;
    if (s.seenQueries != VK_NULL_HANDLE) {
        vkDestroyQueryPool(dev, s.seenQueries, nullptr);
        s.seenQueries = VK_NULL_HANDLE;
    }
    for (bool& issued : s.seenQueryIssued) issued = false;
    s.waveSets.reset();
    for (uint64_t& h : s.uploadedSetHash) h = 0;
    s.lastDroppedBodies = 0;
    destroyRtFallback(s);

    s.device = VK_NULL_HANDLE;
    s.physicalDevice = VK_NULL_HANDLE;
    s.initialized = false;
    s.wasSubmerged = false;
}

bool WaterVulkanRenderer::recordSurfaceDrawPass(VkCommandBuffer cmd,
                                                VkImage hdrColorImage,
                                                VkImageView hdrColorView,
                                                VkImage depthImage,
                                                VkImageView depthView,
                                                uint32_t width,
                                                uint32_t height,
                                                const Vec3& cameraPos,
                                                const float* viewProj16,
                                                const WaterSkyLighting& sky,
                                                const WaterTemporalTargets& temporal,
                                                float nearPlane,
                                                float farPlane) {
    State& s = *m_state;
    const WaterWorld& world = WaterWorld::global();
    const Vec3 sunDir = sky.sunDir;
    s.uwCount[s.frameSlot % kWaterFrameSlots] = 0;
    publishRasterWaterSky(sky);
    if (!s.initialized || s.slwPipeline == VK_NULL_HANDLE || s.clipmapIndexCount == 0 ||
        world.bodies().empty() || !viewProj16 || width == 0 || height == 0 ||
        hdrColorImage == VK_NULL_HANDLE || hdrColorView == VK_NULL_HANDLE ||
        depthImage == VK_NULL_HANDLE || depthView == VK_NULL_HANDLE ||
        temporal.motionView == VK_NULL_HANDLE || temporal.reactiveView == VK_NULL_HANDLE) {
        return false;
    }

    // Without water in the view there is nothing to copy, draw or merge, and
    // TAA / FSR go on as in a scene without water. The underwater pass reads
    // what this one packs, so a camera in the water always draws.
    if (s.riverPipeline != VK_NULL_HANDLE) {
        syncRiverMeshes(s, cmd);
    }
    const std::shared_ptr<const WaterWaveSetTable> drawSets = acquireWaterWaveSets(world);
    const UnderwaterCameraState eyeState =
        evaluateUnderwaterCameraState(world, cameraPos, nearPlane, s.wasSubmerged);
    const bool eyeInWater = eyeState.isIntersectingMeniscus || eyeState.submergedFactor > 0.001f;
    bool openWater = false, riverSeen = false;
    for (const WaterBody& b : world.bodies()) {
        if (b.enabled && (b.kind == WaterBodyKind::Ocean || b.kind == WaterBodyKind::Lake)) {
            openWater = openWater || openWaterInView(viewProj16, cameraPos, b, drawSets->setFor(b.id));
        }
    }
    for (const RiverGpuMesh& rm : s.riverMeshes) {
        const WaterBody* b = world.findBody(rm.bodyId);
        riverSeen = riverSeen || (b && b->enabled && riverInView(viewProj16, rm));
    }
    // Coming into view counts as seen: the occlusion answer is frames away.
    if (eyeInWater || (openWater && !s.openWaterInView)) s.wavesSeenFrame = s.frameCounter;
    s.openWaterInView = openWater;
    if (!openWater && !riverSeen && !eyeInWater) {
        std::lock_guard<std::mutex> lock(rasterSkyMutex());
        WaterRasterFrameInfo& info = rasterFrameSnapshot();
        info = WaterRasterFrameInfo{};
        info.outOfView = true;
        info.wavesHeld = s.wavesHeld;
        return false;
    }

    const uint32_t slot = s.frameSlot % kWaterFrameSlots;
    OwnedImage& sceneColor = s.slwSceneColor[slot];
    VkDescriptorSet slwSet = s.slwDescSets[slot];

    if (sceneColor.width != width || sceneColor.height != height) {
        retireOwnedImage(s, sceneColor);
        const VkImageUsageFlags copySample = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (!createImage(s.device, s.physicalDevice, width, height,
                         VK_FORMAT_R16G16B16A16_SFLOAT, copySample, sceneColor)) {
            return false;
        }
        s.cachedSlwSetColorView[slot] = VK_NULL_HANDLE;
        // A new view may get a freed one's handle: forget, do not compare.
        for (State::RiverSet& rs : s.riverSets[slot]) rs.views[0] = VK_NULL_HANDLE;
    }

    OwnedImage& waterDepth = s.slwWaterDepth;
    if (waterDepth.width != width || waterDepth.height != height) {
        retireOwnedImage(s, waterDepth);
        if (!createImage(s.device, s.physicalDevice, width, height, VK_FORMAT_D32_SFLOAT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, waterDepth)) {
            return false;
        }
    }

    if (s.cachedSlwHdrView != hdrColorView || s.cachedSlwDepthView != waterDepth.view ||
        s.cachedSlwMotionView != temporal.motionView || s.cachedSlwReactiveView != temporal.reactiveView ||
        s.cachedSlwWidth != width || s.cachedSlwHeight != height) {
        // The previous frame may still be rendering through it (B9).
        s.retire.retireFramebuffer(s.slwFramebuffer, s.frameCounter);
        s.slwFramebuffer = VK_NULL_HANDLE;
        VkImageView fbViews[4] = {hdrColorView, temporal.motionView, temporal.reactiveView, waterDepth.view};
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = s.slwRenderPass;
        fbi.attachmentCount = 4;
        fbi.pAttachments = fbViews;
        fbi.width = width;
        fbi.height = height;
        fbi.layers = 1;
        if (vkCreateFramebuffer(s.device, &fbi, nullptr, &s.slwFramebuffer) != VK_SUCCESS) {
            return false;
        }
        s.cachedSlwHdrView = hdrColorView;
        s.cachedSlwDepthView = waterDepth.view;
        s.cachedSlwMotionView = temporal.motionView;
        s.cachedSlwReactiveView = temporal.reactiveView;
        s.cachedSlwWidth = width;
        s.cachedSlwHeight = height;
    }

    if (s.cachedSlwSetColorView[slot] != sceneColor.view ||
        s.cachedSlwSetDepthView[slot] != depthView) {
        writeCombinedSampler(s.device, slwSet, 0, s.animatedWaves.view, s.repeatLinearSampler,
                             VK_IMAGE_LAYOUT_GENERAL);
        writeCombinedSampler(s.device, slwSet, 1, s.foam.view, s.repeatLinearSampler,
                             VK_IMAGE_LAYOUT_GENERAL);
        writeCombinedSampler(s.device, slwSet, 2, sceneColor.view, s.linearSampler,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writeCombinedSampler(s.device, slwSet, 3, depthView, s.nearestSampler,
                             VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        writeUniformBufferDynamic(s.device, slwSet, 4, s.slwUbo, sizeof(GpuSlwUniforms));
        s.cachedSlwSetColorView[slot] = sceneColor.view;
        s.cachedSlwSetDepthView[slot] = depthView;
        s.cachedSlwSetEnvView[slot] = VK_NULL_HANDLE; // binding 5 is rewritten below
        s.cachedSlwSetShoreView[slot] = VK_NULL_HANDLE; // and binding 6
    }

    // Sky environment (W2a). Without one the shader uses skyFallback; the
    // binding still needs a valid 2D view, and the scene-colour copy is one.
    const bool envBound = sky.envView != VK_NULL_HANDLE && sky.envSampler != VK_NULL_HANDLE;
    const VkImageView envView = envBound ? sky.envView : sceneColor.view;
    const VkSampler envSampler = envBound ? sky.envSampler : s.linearSampler;
    if (s.cachedSlwSetEnvView[slot] != envView || s.cachedSlwSetEnvSampler[slot] != envSampler) {
        writeCombinedSampler(s.device, slwSet, 5, envView, envSampler,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        s.cachedSlwSetEnvView[slot] = envView;
        s.cachedSlwSetEnvSampler[slot] = envSampler;
    }
    // Shore field (W4a): the fixed image, written once per set; whether this
    // frame reads it is the UBO / push region (0 = no field).
    ensureShoreTexReadable(s, cmd);
    const bool shoreBound = s.shoreValid && s.shoreTex.layout == VK_IMAGE_LAYOUT_GENERAL;
    const VkImageView shoreView = (s.shoreTex.layout == VK_IMAGE_LAYOUT_GENERAL) ? s.shoreTex.view
                                                                                : sceneColor.view;
    if (s.cachedSlwSetShoreView[slot] != shoreView) {
        writeCombinedSampler(s.device, slwSet, 6, shoreView, s.linearSampler,
                             shoreView == s.shoreTex.view ? VK_IMAGE_LAYOUT_GENERAL
                                                          : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        s.cachedSlwSetShoreView[slot] = shoreView;
    }
    // Dynamic waves (W4b): the image holding the latest state flips with
    // the step parity, so the slot's binding follows it (this slot's set is
    // not in flight: its previous frame retired before this one was recorded).
    ensureDynamicReadable(s, cmd);
    const VkImageView dynView = s.dynState[s.dynCurrent].view;
    if (dynView != VK_NULL_HANDLE && s.cachedSlwSetDynView[slot] != dynView) {
        writeCombinedSampler(s.device, slwSet, 7, dynView, s.repeatLinearSampler, VK_IMAGE_LAYOUT_GENERAL);
        s.cachedSlwSetDynView[slot] = dynView;
    }
    // W2b shadow inputs and the previous waves. Rewritten every frame instead
    // of cached by handle: the atlas and the cloud map belong to others and a
    // recreated image may get the old one's handle.
    if (s.shadowFallback.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        barrierImage(cmd, s.shadowFallback.image, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, VK_ACCESS_SHADER_READ_BIT,
                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                     VK_IMAGE_ASPECT_DEPTH_BIT);
        s.shadowFallback.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    const bool sunShadowBound = sky.sunShadowAtlas != VK_NULL_HANDLE &&
                                sky.sunShadowSampler != VK_NULL_HANDLE && sky.sunCascadeCount > 0;
    const bool cloudShadowBound = sky.cloudShadowMap != VK_NULL_HANDLE &&
                                  sky.cloudShadowSampler != VK_NULL_HANDLE && sky.cloudShadowExtent > 0.0f;
    auto writeShadowInputs = [&](VkDescriptorSet set, uint32_t atlasBinding) {
        writeCombinedSampler(s.device, set, atlasBinding,
                             sunShadowBound ? sky.sunShadowAtlas : s.shadowFallback.view,
                             sunShadowBound ? sky.sunShadowSampler : s.shadowFallbackSampler,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writeCombinedSampler(s.device, set, atlasBinding + 1u,
                             cloudShadowBound ? sky.cloudShadowMap : sceneColor.view,
                             cloudShadowBound ? sky.cloudShadowSampler : s.linearSampler,
                             cloudShadowBound ? VK_IMAGE_LAYOUT_GENERAL
                                              : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    };
    writeShadowInputs(slwSet, 8);
    const VkDescriptorSet underwater = s.uwDescSets[slot];
    writeShadowInputs(underwater, 5);
    writeCombinedSampler(s.device, underwater, 7, shoreView, s.linearSampler,
                         shoreView == s.shoreTex.view ? VK_IMAGE_LAYOUT_GENERAL
                                                      : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    writeCombinedSampler(s.device, underwater, 3, s.animatedWaves.view,
                         s.repeatLinearSampler, VK_IMAGE_LAYOUT_GENERAL);
    writeUniformBufferDynamic(s.device, underwater, 4, s.slwUbo, sizeof(GpuSlwUniforms));
    writeCombinedSampler(s.device, slwSet, 10, s.prevWaves.view, s.repeatLinearSampler,
                         VK_IMAGE_LAYOUT_GENERAL);
    const float rainRings = rainRingIntensity(surfaceRainRate());

    // Copy opaque HDR color into per-slot scratch sampler; depth is sampled directly in
    // DEPTH_STENCIL_READ_ONLY_OPTIMAL (zero copy, depthWriteEnable = VK_FALSE).
    VkImageCopy colorCopy{};
    colorCopy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    colorCopy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    colorCopy.extent = {width, height, 1};
    barrierImage(cmd, hdrColorImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_ACCESS_TRANSFER_READ_BIT,
                 VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT);
    barrierImage(cmd, sceneColor.image, sceneColor.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdCopyImage(cmd, hdrColorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   sceneColor.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &colorCopy);
    barrierImage(cmd, sceneColor.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    sceneColor.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrierImage(cmd, hdrColorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_ACCESS_TRANSFER_READ_BIT,
                 VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);

    // Transition live depth to read-only, flushing prior depth writes/compression cleanly.
    barrierImage(cmd, depthImage, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT);

    // Collect up to kWaterMaxClipVolumes Volume::Clip AABBs for carving
    // boats/caves/tunnels (the rest is reported by water.status, K12).
    uint32_t clipCount = 0;
    uint32_t droppedCount = 0;
    const WaterBody* clipBodies[kWaterMaxClipVolumes]{};
    for (const WaterBody& b : world.bodies()) {
        if (b.enabled && b.kind == WaterBodyKind::Volume &&
            b.volumeMode == WaterVolumeMode::Clip) {
            if (clipCount < kWaterMaxClipVolumes) {
                clipBodies[clipCount++] = &b;
            } else {
                ++droppedCount;
            }
        }
    }

    const uint32_t uboSlotBase = slot * kMaxDrawnWaterBodies;
    const float wrappedTime = static_cast<float>(std::fmod(world.timeSeconds(), 3600.0));
    auto packSlot = [&](uint32_t localSlot, const WaterBody& b, const WaterWaveSet* set,
                        const RiverGpuMesh* river) {
        s.uwBodies[slot][localSlot] = b.id;
        GpuSlwUniforms ubo{};
        std::memcpy(ubo.motionViewProj, temporal.viewProjUnjittered
                        ? temporal.viewProjUnjittered : viewProj16, sizeof(ubo.motionViewProj));
        ubo.cameraPosTime[0] = cameraPos.x;
        ubo.cameraPosTime[1] = cameraPos.y;
        ubo.cameraPosTime[2] = cameraPos.z;
        ubo.cameraPosTime[3] = wrappedTime;
        ubo.sunDirIntensity[0] = sunDir.x;
        ubo.sunDirIntensity[1] = sunDir.y;
        ubo.sunDirIntensity[2] = sunDir.z;
        // w = luminance of the sun radiance (scalar consumers: caustics).
        ubo.sunDirIntensity[3] = 0.2126f * sky.sunRadiance.x + 0.7152f * sky.sunRadiance.y +
                                 0.0722f * sky.sunRadiance.z;
        ubo.sunRadiance[0] = sky.sunRadiance.x;
        ubo.sunRadiance[1] = sky.sunRadiance.y;
        ubo.sunRadiance[2] = sky.sunRadiance.z;
        // W2b: shadows of that sun, and where the surface was a frame ago.
        if (sunShadowBound) {
            const uint32_t cascades = (std::min)(sky.sunCascadeCount, WaterSkyLighting::kMaxSunCascades);
            std::memcpy(ubo.sunCascade, sky.sunCascadeViewProj, sizeof(ubo.sunCascade));
            std::memcpy(ubo.sunCascadeRect, sky.sunCascadeRect, sizeof(ubo.sunCascadeRect));
            ubo.sunShadow[0] = static_cast<float>(cascades);
            ubo.sunShadow[1] = sky.sunShadowTexel;
            ubo.sunShadow[2] = sky.sunShadowBias;
            ubo.sunShadow[3] = sky.sunShadowNormalOffset;
        }
        if (cloudShadowBound) {
            ubo.cloudShadow[0] = sky.cloudShadowCenter[0];
            ubo.cloudShadow[1] = sky.cloudShadowCenter[1];
            ubo.cloudShadow[2] = 1.0f / sky.cloudShadowExtent;
            ubo.cloudShadow[3] = 1.0f;
        }
        if (temporal.viewProjUnjittered && temporal.prevViewProjUnjittered) {
            std::memcpy(ubo.motionViewProj, temporal.viewProjUnjittered, sizeof(ubo.motionViewProj));
            std::memcpy(ubo.prevViewProj, temporal.prevViewProjUnjittered, sizeof(ubo.prevViewProj));
            ubo.temporal[0] = 1.0f;
            ubo.temporal[1] = s.frameWaveStep;
        }
        ubo.skyEnv[0] = sky.envIntensity;
        ubo.skyEnv[1] = sky.envRotation;
        ubo.skyEnv[2] = sky.envMaxLod;
        ubo.skyEnv[3] = envBound ? 1.0f : 0.0f;
        ubo.skyFallback[0] = sky.fallbackSky.x;
        ubo.skyFallback[1] = sky.fallbackSky.y;
        ubo.skyFallback[2] = sky.fallbackSky.z;
        // The field belongs to the primary ocean/lake (its plane); another
        // body at a different elevation must not read its depths.
        const bool shoreHere = shoreBound && std::fabs(b.elevation - s.shoreElevation) < 0.01f &&
                               (b.kind == WaterBodyKind::Ocean || b.kind == WaterBodyKind::Lake);
        for (int i = 0; i < 4; ++i) ubo.shoreRegion[i] = s.shoreRegion[i];
        ubo.shoreMeta[0] = shoreHere ? 1.0f : 0.0f;
        ubo.shoreMeta[1] = s.shoreElevation;
        ubo.shoreMeta[3] = b.elevation;
        ubo.lakeBoundsMin[3] = static_cast<float>(
            static_cast<uint32_t>(b.material.turbidity * 65535.0f + 0.5f)) / 65535.0f;
        ubo.lakeBoundsMax[3] = b.defaultDepth;
        ubo.temporal[2] = b.waves.windSpeedMps;
        ubo.temporal[3] = b.waves.windDirectionRad;
        ubo.shoreMeta[2] = s.shoreMaxDistance;
        if (shoreHere && set) {
            const ShoreWaveParams sw = shoreWaveParams(b, set->stats, world.timeSeconds());
            ubo.shoreWave[0] = sw.breakerHeight;
            ubo.shoreWave[1] = sw.period;
            ubo.shoreWave[2] = sw.runup;
            ubo.shoreWave[3] = sw.phase;
        }
        // The field is a world-space height offset around the camera: it
        // applies to whatever surface is there (the vertex shader adds it too).
        ubo.dynMeta[0] = s.dynActive ? 1.0f : 0.0f;
        ubo.dynMeta[1] = (b.kind == WaterBodyKind::Ocean || b.kind == WaterBodyKind::Lake ||
                          b.kind == WaterBodyKind::River) ? rainRings : 0.0f;
        ubo.dynMeta[2] = (river && river->flow.view != VK_NULL_HANDLE) ? 1.0f : 0.0f;
        ubo.dynMeta[3] = river ? river->lengthMeters : 0.0f;
        ubo.absorptionDensity[0] = b.material.absorptionRgb.x;
        ubo.absorptionDensity[1] = b.material.absorptionRgb.y;
        ubo.absorptionDensity[2] = b.material.absorptionRgb.z;
        ubo.absorptionDensity[3] = b.material.absorptionDensity;
        ubo.scatteringAniso[0] = b.material.scatteringRgb.x;
        ubo.scatteringAniso[1] = b.material.scatteringRgb.y;
        ubo.scatteringAniso[2] = b.material.scatteringRgb.z;
        ubo.scatteringAniso[3] = b.material.scatteringAnisotropy;
        ubo.screenInvSizeDepth[0] = 1.0f / static_cast<float>(width);
        ubo.screenInvSizeDepth[1] = 1.0f / static_cast<float>(height);
        ubo.screenInvSizeDepth[2] = (std::max)(nearPlane, 0.001f);
        ubo.screenInvSizeDepth[3] = (std::max)(farPlane, ubo.screenInvSizeDepth[2] + 1.0f);
        ubo.foamShoreParams[0] = b.foam.amount;
        ubo.foamShoreParams[1] = b.foam.shoreDistance;
        ubo.foamShoreParams[2] = b.foam.shoreIntensity;
        ubo.foamShoreParams[3] = b.material.roughness;
        ubo.clipMeta[0] = static_cast<float>(clipCount);
        ubo.clipMeta[1] = (b.kind == WaterBodyKind::Lake && !b.isInfinite) ? 1.0f : 0.0f;
        // Height sigma of the body's own sea: crest foam and crest SSS gates
        // are relative to it (K3). w = first wave layer of its set (W1).
        ubo.clipMeta[2] = set ? static_cast<float>(set->stats.hm0Grid * 0.25) : 0.0f;
        ubo.clipMeta[3] = set ? static_cast<float>(set->index * kWaterFftCascades) : 0.0f;
        ubo.lakeBoundsMin[0] = b.boundsMin.x;
        ubo.lakeBoundsMin[1] = b.boundsMin.y;
        ubo.lakeBoundsMin[2] = b.boundsMin.z;
        ubo.lakeBoundsMax[0] = b.boundsMax.x;
        ubo.lakeBoundsMax[1] = b.boundsMax.y;
        ubo.lakeBoundsMax[2] = b.boundsMax.z;
        for (uint32_t i = 0; i < clipCount; ++i) {
            ubo.clipBounds[i * 2][0] = clipBodies[i]->boundsMin.x;
            ubo.clipBounds[i * 2][1] = clipBodies[i]->boundsMin.y;
            ubo.clipBounds[i * 2][2] = clipBodies[i]->boundsMin.z;
            ubo.clipBounds[i * 2 + 1][0] = clipBodies[i]->boundsMax.x;
            ubo.clipBounds[i * 2 + 1][1] = clipBodies[i]->boundsMax.y;
            ubo.clipBounds[i * 2 + 1][2] = clipBodies[i]->boundsMax.z;
        }
        std::memcpy(static_cast<uint8_t*>(s.slwUboMapped) +
                        (uboSlotBase + localSlot) * kSlwUboStride,
                    &ubo, sizeof(ubo));
    };

    struct DrawEntry {
        const WaterBody* body = nullptr;
        uint32_t slot = 0;
        const RiverGpuMesh* riverMesh = nullptr;
        const WaterWaveSet* set = nullptr;
    };
    DrawEntry draws[kMaxDrawnWaterBodies];
    uint32_t drawCount = 0;
    for (const WaterBody& b : world.bodies()) {
        if (!b.enabled || b.kind == WaterBodyKind::Volume) {
            continue;
        }
        if (drawCount >= kMaxDrawnWaterBodies) {
            ++droppedCount;
            continue;
        }
        if (b.kind == WaterBodyKind::Ocean || b.kind == WaterBodyKind::Lake) {
            const WaterWaveSet* set = drawSets->setFor(b.id);
            packSlot(drawCount, b, set, nullptr);
            draws[drawCount] = {&b, drawCount, nullptr, set};
            ++drawCount;
        } else if (b.kind == WaterBodyKind::River && s.riverPipeline != VK_NULL_HANDLE) {
            for (const RiverGpuMesh& rm : s.riverMeshes) {
                if (rm.bodyId == b.id && rm.indexCount > 0) {
                    packSlot(drawCount, b, nullptr, &rm);
                    draws[drawCount] = {&b, drawCount, &rm, nullptr};
                    ++drawCount;
                    break;
                }
            }
        }
    }

    s.uwCount[slot] = drawCount;
    // River sets (this slot's previous frame has retired): rewrite what moved.
    for (uint32_t i = 0; i < drawCount; ++i) {
        if (!draws[i].riverMesh) continue;
        State::RiverSet& rs = s.riverSets[slot][i];
        if (rs.set == VK_NULL_HANDLE) continue;
        const OwnedImage& flow = draws[i].riverMesh->flow;
        const VkImageView views[5] = {sceneColor.view, depthView, envView,
                                      flow.view != VK_NULL_HANDLE ? flow.view : s.riverNoFlow.view, dynView};
        if (views[3] == VK_NULL_HANDLE || views[4] == VK_NULL_HANDLE || s.riverDetail.view == VK_NULL_HANDLE) continue;
        writeShadowInputs(rs.set, 6);
        const uint64_t flowKey = draws[i].riverMesh->flowGroundHash ^ draws[i].riverMesh->curveHash;
        if (rs.envSampler == envSampler && rs.flowKey == flowKey && std::equal(views, views + 5, rs.views)) continue;
        rs.flowKey = flowKey;
        writeCombinedSampler(s.device, rs.set, 0, views[0], s.linearSampler,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writeCombinedSampler(s.device, rs.set, 1, views[1], s.nearestSampler,
                             VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        writeUniformBufferDynamic(s.device, rs.set, 2, s.slwUbo, sizeof(GpuSlwUniforms));
        writeCombinedSampler(s.device, rs.set, 3, views[2], envSampler,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writeCombinedSampler(s.device, rs.set, 4, views[3], s.linearSampler,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writeCombinedSampler(s.device, rs.set, 5, views[4], s.repeatLinearSampler, VK_IMAGE_LAYOUT_GENERAL);
        writeCombinedSampler(s.device, rs.set, 8, s.riverDetail.view, s.detailSampler,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        std::copy(views, views + 5, rs.views);
        rs.envSampler = envSampler;
    }

    if (droppedCount != s.lastDroppedBodies) {
        if (droppedCount > 0) {
            std::fprintf(stderr,
                         "[Water] %u bodies/clip volumes over the renderer limits (%u drawn bodies, "
                         "%u clip volumes) are not drawn; see water.status limits\n",
                         droppedCount, kWaterMaxDrawnBodies, kWaterMaxClipVolumes);
        }
        s.lastDroppedBodies = droppedCount;
    }

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    // Did any ocean/lake pixel survive the terrain? Read when the slot returns.
    if (s.seenQueries == VK_NULL_HANDLE) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_OCCLUSION;
        qi.queryCount = kWaterFrameSlots;
        if (vkCreateQueryPool(s.device, &qi, nullptr, &s.seenQueries) != VK_SUCCESS) {
            s.seenQueries = VK_NULL_HANDLE;
        }
    }
    const bool askSeen = openWater && s.seenQueries != VK_NULL_HANDLE;
    if (askSeen) {
        vkCmdResetQueryPool(cmd, s.seenQueries, slot, 1);
    } else if (openWater) {
        s.wavesSeenFrame = s.frameCounter;
    }

    rpbi.renderPass = temporal.motionHoldsScene ? s.slwRenderPass : s.slwRenderPassClearMotion;
    rpbi.framebuffer = s.slwFramebuffer;
    rpbi.renderArea = {{0, 0}, {width, height}};
    VkClearValue clears[4]{};
    clears[1].color = {{65504.0f, 0.0f, 0.0f, 0.0f}}; // "reproject with the camera"
    clears[3].depthStencil = {1.0f, 0u};
    rpbi.clearValueCount = 4;
    rpbi.pClearValues = clears;
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {width, height}};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);

    const float span = 64.0f;
    const float texel = span / static_cast<float>(s.fftRes);
    const VkDeviceSize offset = 0;

    // 1. Draw all Oceans & Lakes
    bool slwBound = false;
    if (askSeen) vkCmdBeginQuery(cmd, s.seenQueries, slot, 0);
    for (uint32_t i = 0; i < drawCount; ++i) {
        if (draws[i].riverMesh ||
            !openWaterInView(viewProj16, cameraPos, *draws[i].body, draws[i].set)) continue;
        if (!slwBound) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.slwPipeline);
            vkCmdBindVertexBuffers(cmd, 0, 1, &s.clipmapVB, &offset);
            vkCmdBindIndexBuffer(cmd, s.clipmapIB, 0, VK_INDEX_TYPE_UINT32);
            slwBound = true;
        }
        const uint32_t dynOffset =
            static_cast<uint32_t>((uboSlotBase + draws[i].slot) * kSlwUboStride);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.slwPipeLayout,
                                0, 1, &slwSet, 1, &dynOffset);
        GpuClipmapVertexPush vPush{};
        std::memcpy(vPush.viewProj, viewProj16, sizeof(vPush.viewProj));
        vPush.cameraPosElevation[0] = cameraPos.x;
        vPush.cameraPosElevation[1] = cameraPos.y;
        vPush.cameraPosElevation[2] = cameraPos.z;
        vPush.cameraPosElevation[3] = draws[i].body->elevation;
        // W4a: the shore field is the primary ocean/lake's (same plane).
        if (s.shoreValid && s.shoreTex.layout == VK_IMAGE_LAYOUT_GENERAL &&
            std::fabs(draws[i].body->elevation - s.shoreElevation) < 0.01f &&
            (draws[i].body->kind == WaterBodyKind::Ocean || draws[i].body->kind == WaterBodyKind::Lake)) {
            for (int k = 0; k < 4; ++k) vPush.shoreRegion[k] = s.shoreRegion[k];
        }
        vPush.cascadeOriginSpan[0] = std::floor(cameraPos.x / texel) * texel;
        vPush.cascadeOriginSpan[1] = std::floor(cameraPos.z / texel) * texel;
        // Dominant wavelength of the body's sea (wind peak or swell): the
        // vertex shader keeps a cascade's displacement only where the ring
        // spacing can carry that cascade's waves.
        const WaterWaveSet* set = draws[i].set;
        vPush.cascadeOriginSpan[2] = set
            ? static_cast<float>((std::max)(set->stats.peakWavelengthMeters,
                                            set->stats.swellWavelengthMeters))
            : 0.0f;
        vPush.cascadeOriginSpan[3] = 1.0f;
        vPush.waveSet[0] = set ? static_cast<float>(set->index * kWaterFftCascades) : 0.0f;
        // W4a surf, only where the shore field applies (shoreRegion set above).
        // The run-up rides in the layer's fraction: the push is at its 128 B cap.
        if (set && vPush.shoreRegion[2] > 0.0f) {
            const ShoreWaveParams sw = shoreWaveParams(*draws[i].body, set->stats, world.timeSeconds());
            vPush.waveSet[0] += (std::min)(sw.runup, 3.99f) * 0.25f;
            vPush.waveSet[1] = sw.phase;
            vPush.waveSet[2] = sw.period;
            vPush.waveSet[3] = sw.breakerHeight;
        }
        vkCmdPushConstants(cmd, s.slwPipeLayout, VK_SHADER_STAGE_VERTEX_BIT,
                           0, sizeof(vPush), &vPush);
        vkCmdDrawIndexed(cmd, s.clipmapIndexCount, 1, 0, 0, 0);
    }
    if (askSeen) {
        vkCmdEndQuery(cmd, s.seenQueries, slot);
        s.seenQueryIssued[slot] = true;
    }

    // 2. River ribbons (dual-phase flow, the main sheet of every fall), then
    // the torn curtains and the spray over all of them.
    const float sprayShare = fallSprayShare(world.cascadeConfig().qualityTier);
    uint32_t riverTriangles = 0, riverTrianglesDrawn = 0;
    for (int pass = 0; pass < 2; ++pass) {
        const VkPipeline pipe = pass == 0 ? s.riverPipeline : s.fallPipeline;
        if (pipe == VK_NULL_HANDLE) continue;
        bool bound = false;
        for (uint32_t i = 0; i < drawCount; ++i) {
            const RiverGpuMesh* rm = draws[i].riverMesh;
            if (!rm) continue;
            const State::RiverSet& rs = s.riverSets[slot][i];
            if (rs.set == VK_NULL_HANDLE || rs.views[3] == VK_NULL_HANDLE) continue;
            uint32_t indexCount = rm->indexCount;
            if (pass == 1) {
                const float share = sprayShare * std::clamp(draws[i].body->waterfallSpray, 0.0f, 2.0f);
                const uint32_t cards = (std::min)(rm->sprayCards,
                    static_cast<uint32_t>(std::lround(static_cast<float>(rm->sprayCards) * share)));
                indexCount = rm->curtainIndices + cards * 6u;
            }
            const std::vector<RiverGpuChunk>& boxes = pass == 0 ? rm->chunks : rm->fallBoxes;
            const auto seen = [&](const RiverGpuChunk& box) { return boxInView(viewProj16, box); };
            riverTriangles += indexCount / 3u;
            if (indexCount == 0 || std::none_of(boxes.begin(), boxes.end(), seen)) continue;
            if (!bound) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
                bound = true;
            }
            const uint32_t dynOffset =
                static_cast<uint32_t>((uboSlotBase + draws[i].slot) * kSlwUboStride);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.riverPipeLayout,
                                    0, 1, &rs.set, 1, &dynOffset);
            GpuRiverVertexPush rPush{};
            std::memcpy(rPush.viewProj, viewProj16, sizeof(rPush.viewProj));
            rPush.timeParams[0] = wrappedTime;
            // River undulation is analytic, not spectral: 0.10 m at heightScale 1
            // (the old River preset amplitude, so rivers keep their look).
            rPush.timeParams[1] = 0.10f * draws[i].body->waves.heightScale;
            rPush.timeParams[2] = rm->meanSpeed;
            rPush.timeParams[3] = rm->flow.view != VK_NULL_HANDLE ? 1.0f : 0.0f;
            rPush.cameraDyn[0] = cameraPos.x;
            rPush.cameraDyn[1] = cameraPos.z;
            rPush.cameraDyn[2] = s.dynActive ? 1.0f : 0.0f;
            rPush.cameraDyn[3] = cameraPos.y;
            vkCmdPushConstants(cmd, s.riverPipeLayout, VK_SHADER_STAGE_VERTEX_BIT,
                               0, sizeof(rPush), &rPush);
            vkCmdBindVertexBuffers(cmd, 0, 1, pass == 0 ? &rm->vb : &rm->fallVb, &offset);
            vkCmdBindIndexBuffer(cmd, pass == 0 ? rm->ib : rm->fallIb, 0, VK_INDEX_TYPE_UINT32);
            if (pass == 1) {
                vkCmdDrawIndexed(cmd, indexCount, 1, 0, 0, 0);
                riverTrianglesDrawn += indexCount / 3u;
                continue;
            }
            for (size_t c = 0; c < boxes.size(); ++c) {
                if (!seen(boxes[c])) continue;
                // Neighbours in view share one draw.
                const uint32_t first = boxes[c].firstIndex;
                uint32_t count = boxes[c].indexCount;
                while (c + 1 < boxes.size() && seen(boxes[c + 1])) count += boxes[++c].indexCount;
                vkCmdDrawIndexed(cmd, count, 1, first, 0, 0);
                riverTrianglesDrawn += count / 3u;
            }
        }
    }

    vkCmdEndRenderPass(cmd);
    waterDepth.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    s.surfaceDrawn = drawCount > 0;
    {
        std::lock_guard<std::mutex> lock(rasterSkyMutex());
        WaterRasterFrameInfo& info = rasterFrameSnapshot();
        info = WaterRasterFrameInfo{};
        info.drawn = s.surfaceDrawn;
        info.openWaterInView = openWater;
        info.wavesHeld = s.wavesHeld;
        info.previousFrame = temporal.prevViewProjUnjittered != nullptr;
        info.motionCleared = !temporal.motionHoldsScene;
        info.riverTriangles = riverTriangles;
        info.riverTrianglesDrawn = riverTrianglesDrawn;
    }

    // Restore depth layout back to DEPTH_STENCIL_ATTACHMENT_OPTIMAL for downstream passes.
    barrierImage(cmd, depthImage, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT);
    return true;
}

bool WaterVulkanRenderer::recordDepthMerge(VkCommandBuffer cmd,
                                           VkImageView depthView,
                                           uint32_t width,
                                           uint32_t height,
                                           const Vec3& cameraPos,
                                           float nearPlane,
                                           const char* temporalName) {
    State& s = *m_state;
    auto publish = [&](bool merged) {
        std::lock_guard<std::mutex> lock(rasterSkyMutex());
        rasterFrameSnapshot().depthMerged = merged;
        rasterFrameSnapshot().temporal = temporalName;
        return merged;
    };
    const VkDescriptorSet set = s.mergeSets[s.frameSlot % kWaterFrameSlots];
    if (!s.initialized || !s.surfaceDrawn || s.mergePipeline == VK_NULL_HANDLE ||
        set == VK_NULL_HANDLE || depthView == VK_NULL_HANDLE ||
        s.slwWaterDepth.width != width || s.slwWaterDepth.height != height) {
        return publish(false);
    }
    const UnderwaterCameraState uw =
        evaluateUnderwaterCameraState(WaterWorld::global(), cameraPos, nearPlane, s.wasSubmerged);
    if (uw.isIntersectingMeniscus || uw.submergedFactor > 0.001f) {
        return publish(false);
    }
    if (s.cachedMergeDepthView != depthView || s.cachedMergeWidth != width ||
        s.cachedMergeHeight != height) {
        s.retire.retireFramebuffer(s.mergeFramebuffer, s.frameCounter);
        s.mergeFramebuffer = VK_NULL_HANDLE;
        s.cachedMergeDepthView = VK_NULL_HANDLE;
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = s.mergeRenderPass;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &depthView;
        fbi.width = width;
        fbi.height = height;
        fbi.layers = 1;
        if (vkCreateFramebuffer(s.device, &fbi, nullptr, &s.mergeFramebuffer) != VK_SUCCESS) {
            return publish(false);
        }
        s.cachedMergeDepthView = depthView;
        s.cachedMergeWidth = width;
        s.cachedMergeHeight = height;
    }
    writeCombinedSampler(s.device, set, 0, s.slwWaterDepth.view, s.nearestSampler,
                         VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = s.mergeRenderPass;
    rpbi.framebuffer = s.mergeFramebuffer;
    rpbi.renderArea = {{0, 0}, {width, height}};
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport vp{0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f};
    const VkRect2D sc{{0, 0}, {width, height}};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.mergePipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.mergePipeLayout,
                            0, 1, &set, 0, nullptr);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
    return publish(true);
}

bool WaterVulkanRenderer::recordUnderwaterPass(VkCommandBuffer cmd,
                                               VkImage hdrColorImage,
                                               VkImageView /*hdrColorView*/,
                                               VkImage depthImage,
                                               VkImageView depthView,
                                               uint32_t width,
                                               uint32_t height,
                                               const Vec3& cameraPos,
                                               float nearPlane,
                                               float farPlane) {
    State& s = *m_state;
    const WaterWorld& world = WaterWorld::global();
    if (!s.initialized || world.bodies().empty() || width == 0 || height == 0 ||
        hdrColorImage == VK_NULL_HANDLE || depthImage == VK_NULL_HANDLE ||
        depthView == VK_NULL_HANDLE) {
        return false;
    }

    const UnderwaterCameraState uw =
        evaluateUnderwaterCameraState(world, cameraPos, nearPlane, s.wasSubmerged);
    s.wasSubmerged = uw.isSubmerged;

    const uint32_t packed = s.uwCount[s.frameSlot % kWaterFrameSlots];
    s.uwCount[s.frameSlot % kWaterFrameSlots] = 0;
    // Zero-cost early-out when camera is completely above water.
    if (!uw.isIntersectingMeniscus && uw.submergedFactor <= 0.001f) {
        return false;
    }

    const uint32_t slot = s.frameSlot % kWaterFrameSlots;
    uint32_t index = 0;
    while (index < packed && s.uwBodies[slot][index] != uw.bodyId) {
        ++index;
    }
    if (index == packed) {
        return false;
    }
    const uint32_t offset = static_cast<uint32_t>(
        (slot * kMaxDrawnWaterBodies + index) * kSlwUboStride);
    OwnedImage& uwSrc = s.uwSrc[slot];
    OwnedImage& uwOut = s.uwOut[slot];
    VkDescriptorSet uwSet = s.uwDescSets[slot];

    if (uwSrc.width != width || uwSrc.height != height) {
        retireOwnedImage(s, uwSrc);
        retireOwnedImage(s, uwOut);
        const VkImageUsageFlags srcUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        const VkImageUsageFlags outUsage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        if (!createImage(s.device, s.physicalDevice, width, height,
                         VK_FORMAT_R16G16B16A16_SFLOAT, srcUsage, uwSrc) ||
            !createImage(s.device, s.physicalDevice, width, height,
                         VK_FORMAT_R16G16B16A16_SFLOAT, outUsage, uwOut)) {
            return false;
        }
        s.cachedUwDepthView[slot] = VK_NULL_HANDLE;
    }

    if (s.cachedUwDepthView[slot] != depthView) {
        writeCombinedSampler(s.device, uwSet, 0, uwSrc.view, s.linearSampler,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        writeCombinedSampler(s.device, uwSet, 1, depthView, s.nearestSampler,
                             VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        writeStorageImage(s.device, uwSet, 2, uwOut.view);
        s.cachedUwDepthView[slot] = depthView;
    }

    VkImageCopy region{};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.extent = {width, height, 1};

    // Copy HDR color -> per-slot uwSrc
    barrierImage(cmd, hdrColorImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_ACCESS_TRANSFER_READ_BIT,
                 VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT);
    barrierImage(cmd, uwSrc.image, uwSrc.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdCopyImage(cmd, hdrColorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   uwSrc.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    barrierImage(cmd, uwSrc.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    uwSrc.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    barrierImage(cmd, uwOut.image, uwOut.layout, VK_IMAGE_LAYOUT_GENERAL,
                 VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    uwOut.layout = VK_IMAGE_LAYOUT_GENERAL;

    // Transition depth for compute sampling, flushing prior depth writes/compression cleanly.
    barrierImage(cmd, depthImage, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT);

    const GpuWaterUnderwaterPush pc = packUnderwaterPushConstants(
        uw, static_cast<float>(width), static_cast<float>(height),
        nearPlane, farPlane, world.timeSeconds());

    VkMemoryBarrier inputs{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    inputs.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    inputs.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &inputs,
                         0, nullptr, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.uwPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.uwPipeLayout,
                            0, 1, &uwSet, 1, &offset);
    vkCmdPushConstants(cmd, s.uwPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (width + 15u) / 16u, (height + 15u) / 16u, 1);

    // Restore depth layout with full read+write visibility for downstream passes.
    barrierImage(cmd, depthImage, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                 VK_ACCESS_SHADER_READ_BIT,
                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT);

    // Copy uwOut -> hdrColorImage
    barrierImage(cmd, uwOut.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    uwOut.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    barrierImage(cmd, hdrColorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    vkCmdCopyImage(cmd, uwOut.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   hdrColorImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    barrierImage(cmd, hdrColorImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    return true;
}

WaterSkyLighting lastRasterWaterSky() {
    std::lock_guard<std::mutex> lock(vkd::rasterSkyMutex());
    return vkd::rasterSkySnapshot();
}

WaterRasterFrameInfo lastRasterWaterFrame() {
    std::lock_guard<std::mutex> lock(vkd::rasterSkyMutex());
    return vkd::rasterFrameSnapshot();
}

} // namespace Water
