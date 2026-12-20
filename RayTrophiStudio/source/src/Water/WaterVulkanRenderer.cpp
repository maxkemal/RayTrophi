#include "Water/WaterVulkanRenderer.h"

#include "Water/WaterCascadeManager.h"
#include "Water/WaterGpuAbi.h"
#include "Water/WaterGpuResources.h"
#include "Water/WaterInteractionQueue.h"
#include "Water/WaterRiverMesh.h"
#include "Water/WaterShoreline.h"
#include "Water/WaterSpectrum.h"
#include "Water/WaterUnderwater.h"
#include "Water/WaterWorld.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace Water {

namespace {

static constexpr uint32_t kWaterFftCascades = 3u;
static_assert(kWaterFftCascades == kWaterSpectrumCascades,
              "FFT cascade images and the CPU spectrum bands must agree");
static constexpr uint32_t kMaxDrawnWaterBodies = 16u;
static constexpr uint32_t kWaterFrameSlots = 2u; // Matches RasterViewportFrameRing::kSlotCount
static constexpr VkDeviceSize kSlwUboStride = 512u; // >= max minUniformBufferOffsetAlignment

struct RiverGpuMesh {
    uint64_t bodyId = 0;
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vbMem = VK_NULL_HANDLE;
    VkBuffer ib = VK_NULL_HANDLE;
    VkDeviceMemory ibMem = VK_NULL_HANDLE;
    uint32_t indexCount = 0;
};

struct OwnedImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t layers = 1;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct State {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    bool initialized = false;
    bool wasSubmerged = false;

    // Frame-fenced lifetime (see WaterGpuRetireQueue) and the wave probe.
    uint64_t frameCounter = 0;
    WaterGpuRetireQueue retire;
    WaterWaveProbeReadback probe;

    // Water time / layout the wave buffer currently holds. NaN = nothing yet.
    double lastWaveTime = std::numeric_limits<double>::quiet_NaN();
    uint64_t lastWaveLayout = 0;
    // CPU spectrum stats of the body driving the FFT (sigma for relative
    // foam gates, Hm0 for the probe); recomputed when the layout changes.
    WaterSpectrumStats primaryStats;
    uint64_t primaryStatsLayout = 0;

    uint32_t fftRes = 128;
    VkSampler linearSampler = VK_NULL_HANDLE;
    VkSampler repeatLinearSampler = VK_NULL_HANDLE;
    VkSampler nearestSampler = VK_NULL_HANDLE;

    OwnedImage specHeight;
    OwnedImage specDispX;
    OwnedImage specDispZ;
    OwnedImage ifftScratch;
    OwnedImage animatedWaves; // 3-layer 2D_ARRAY (0=16m, 1=64m, 2=256m)
    VkImageView animatedWavesSliceViews[kWaterFftCascades] = {};
    OwnedImage foam;          // 3-layer 2D_ARRAY (0=16m, 1=64m, 2=256m)
    VkImageView foamSliceViews[kWaterFftCascades] = {};

    uint32_t frameSlot = 0;

    OwnedImage uwSrc[kWaterFrameSlots];
    OwnedImage uwOut[kWaterFrameSlots];
    VkImageView cachedUwDepthView[kWaterFrameSlots] = {};

    // Single-Layer Water (SLW) surface draw resources
    OwnedImage slwSceneColor[kWaterFrameSlots];
    VkBuffer clipmapVB = VK_NULL_HANDLE;
    VkDeviceMemory clipmapVBMem = VK_NULL_HANDLE;
    VkBuffer clipmapIB = VK_NULL_HANDLE;
    VkDeviceMemory clipmapIBMem = VK_NULL_HANDLE;
    uint32_t clipmapIndexCount = 0;

    VkBuffer slwUbo = VK_NULL_HANDLE;
    VkDeviceMemory slwUboMem = VK_NULL_HANDLE;
    void* slwUboMapped = nullptr;

    VkRenderPass slwRenderPass = VK_NULL_HANDLE;
    VkFramebuffer slwFramebuffer = VK_NULL_HANDLE;
    VkImageView cachedSlwHdrView = VK_NULL_HANDLE;
    VkImageView cachedSlwDepthView = VK_NULL_HANDLE;
    uint32_t cachedSlwWidth = 0;
    uint32_t cachedSlwHeight = 0;
    VkImageView cachedSlwSetDepthView[kWaterFrameSlots] = {};
    VkImageView cachedSlwSetColorView[kWaterFrameSlots] = {};

    VkDescriptorSetLayout slwLayout = VK_NULL_HANDLE;
    VkPipelineLayout slwPipeLayout = VK_NULL_HANDLE;
    VkPipeline slwPipeline = VK_NULL_HANDLE;
    VkDescriptorSet slwDescSets[kWaterFrameSlots] = {};

    // Live River ribbon mesh pipeline & cached GPU meshes
    VkDescriptorSetLayout riverLayout = VK_NULL_HANDLE;
    VkPipelineLayout riverPipeLayout = VK_NULL_HANDLE;
    VkPipeline riverPipeline = VK_NULL_HANDLE;
    VkDescriptorSet riverDescSets[kWaterFrameSlots] = {};
    std::vector<RiverGpuMesh> riverMeshes;
    uint64_t cachedRiverLayoutVersion = 0;

    VkDescriptorPool descPool = VK_NULL_HANDLE;

    VkDescriptorSetLayout spectrumLayout = VK_NULL_HANDLE;
    VkPipelineLayout spectrumPipeLayout = VK_NULL_HANDLE;
    VkPipeline spectrumPipeline = VK_NULL_HANDLE;
    VkDescriptorSet spectrumDescSet = VK_NULL_HANDLE;

    VkDescriptorSetLayout ifftLayout = VK_NULL_HANDLE;
    VkPipelineLayout ifftPipeLayout = VK_NULL_HANDLE;
    VkPipeline ifftPipeline = VK_NULL_HANDLE;
    VkDescriptorSet ifftDescSets[6] = {}; // [field*2 + pingPong]

    VkDescriptorSetLayout combineLayout = VK_NULL_HANDLE;
    VkPipelineLayout combinePipeLayout = VK_NULL_HANDLE;
    VkPipeline combinePipeline = VK_NULL_HANDLE;
    VkDescriptorSet combineDescSets[kWaterFftCascades] = {};

    VkDescriptorSetLayout uwLayout = VK_NULL_HANDLE;
    VkPipelineLayout uwPipeLayout = VK_NULL_HANDLE;
    VkPipeline uwPipeline = VK_NULL_HANDLE;
    VkDescriptorSet uwDescSets[kWaterFrameSlots] = {};

    // Live 2D active-pixel SWE & foam advection (water_swe_step.spv / water_foam_update.spv)
    static constexpr uint32_t kSweRes = 128u;
    static constexpr float kSweSpanMeters = 64.0f;
    OwnedImage sweState[2];
    OwnedImage sweDepth;
    OwnedImage sweFlow;
    OwnedImage sweImpulse;
    OwnedImage localFoam[2];
    VkBuffer sweImpulseStaging = VK_NULL_HANDLE;
    VkDeviceMemory sweImpulseStagingMem = VK_NULL_HANDLE;
    void* sweImpulseStagingMapped = nullptr;
    VkBuffer sweDepthStaging = VK_NULL_HANDLE;
    VkDeviceMemory sweDepthStagingMem = VK_NULL_HANDLE;
    void* sweDepthStagingMapped = nullptr;
    uint64_t uploadedShoreVersion = 0;
    uint32_t swePing = 0;
    uint32_t foamPing = 0;
    bool sweReady = false;
    bool sweImpulseDirty = false;

    VkDescriptorSetLayout sweLayout = VK_NULL_HANDLE;
    VkPipelineLayout swePipeLayout = VK_NULL_HANDLE;
    VkPipeline swePipeline = VK_NULL_HANDLE;
    VkDescriptorSet sweDescSets[2] = {};

    VkDescriptorSetLayout foamAdvLayout = VK_NULL_HANDLE;
    VkPipelineLayout foamAdvPipeLayout = VK_NULL_HANDLE;
    VkPipeline foamAdvPipeline = VK_NULL_HANDLE;
    VkDescriptorSet foamAdvDescSets[2] = {};

    // Always-valid RT descriptor bridge (Set 0, Bindings 41..43)
    VkDevice rtFallbackDevice = VK_NULL_HANDLE;
    VkSampler rtFallbackSampler = VK_NULL_HANDLE;
    OwnedImage rtFallbackWaves;
    OwnedImage rtFallbackFoam;
    VkBuffer rtBodyBuffer = VK_NULL_HANDLE;
    VkDeviceMemory rtBodyBufferMem = VK_NULL_HANDLE;
    void* rtBodyBufferMapped = nullptr;
    uint64_t rtBodySyncedLayoutVersion = 0;
    uint32_t rtBodyCount = 0;
};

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

State& state() {
    static State s;
    return s;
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
                 uint32_t arrayLayers = 1u) {
    destroyImage(device, out);

    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.extent = {width, height, 1};
    ci.mipLevels = 1;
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
    vi.subresourceRange.levelCount = 1;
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
                  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                  uint32_t layerCount = 1u) {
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

void ensureGeneral(VkCommandBuffer cmd, OwnedImage& img, bool clearOnFirstUse = false) {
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
                      void** outMapped = nullptr) {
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
};

struct alignas(16) GpuRiverVertexPush {
    float viewProj[16] = {};
    float timeParams[4] = {}; // x = timeSeconds, y = waveAmp
};

// Shared 272-byte UBO layout consumed by BOTH water_raster_slw.frag and water_river.frag.
struct alignas(16) GpuSlwUniforms {
    float cameraPosTime[4] = {};
    float sunDirIntensity[4] = {};
    float absorptionDensity[4] = {};
    float scatteringAniso[4] = {};
    float screenInvSizeDepth[4] = {};
    float foamShoreParams[4] = {};
    float clipMeta[4] = {};      // x = clipCount (0..4), y = isFiniteLake (0/1)
    float lakeBoundsMin[4] = {};
    float lakeBoundsMax[4] = {};
    float clipBounds[8][4] = {}; // pairs: [2*i] = min, [2*i+1] = max
};

bool createSlwPipelineAndPass(State& s, const std::string& shaderDir) {
    VkDevice dev = s.device;

    // Render pass matching live HDR color + D32 depth (LOAD_OP_LOAD).
    VkAttachmentDescription atts[2]{};
    atts[0].format = VK_FORMAT_R16G16B16A16_SFLOAT;
    atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[0].initialLayout = VK_IMAGE_LAYOUT_GENERAL;
    atts[0].finalLayout = VK_IMAGE_LAYOUT_GENERAL;

    atts[1].format = VK_FORMAT_D32_SFLOAT;
    atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    // MUST be STORE: downstream underwater, post (DoF/aerial), and Hi-Z passes read
    // this exact depthImage. DONT_CARE lets drivers discard/corrupt depth tiles!
    atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

    VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};

    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &colorRef;
    sub.pDepthStencilAttachment = &depthRef;

    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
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
                        VK_ACCESS_SHADER_READ_BIT;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 2;
    rpci.pAttachments = atts;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    rpci.dependencyCount = 1;
    rpci.pDependencies = &dep;
    if (vkCreateRenderPass(dev, &rpci, nullptr, &s.slwRenderPass) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetLayoutBinding bindings[5]{};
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

    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = 5;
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
    ds.depthWriteEnable = VK_FALSE;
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

    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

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

} // namespace

bool WaterVulkanRenderer::needsRtFallbackInit(VkDevice device) const {
    const State& s = state();
    if (device == VK_NULL_HANDLE) {
        return false;
    }
    if (s.initialized && s.device == device &&
        s.animatedWaves.layout == VK_IMAGE_LAYOUT_GENERAL &&
        s.foam.layout == VK_IMAGE_LAYOUT_GENERAL) {
        return false;
    }
    if (s.rtFallbackDevice == device &&
        s.rtFallbackWaves.layout == VK_IMAGE_LAYOUT_GENERAL &&
        s.rtFallbackFoam.layout == VK_IMAGE_LAYOUT_GENERAL &&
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
                                               VkBuffer& outBodyParamsBuffer) {
    outAnimatedWavesView = VK_NULL_HANDLE;
    outFoamView = VK_NULL_HANDLE;
    outRepeatSampler = VK_NULL_HANDLE;
    outBodyParamsBuffer = VK_NULL_HANDLE;
    if (device == VK_NULL_HANDLE || physicalDevice == VK_NULL_HANDLE) {
        return 0;
    }

    State& s = state();
    if (s.rtFallbackDevice != VK_NULL_HANDLE && s.rtFallbackDevice != device) {
        if (s.rtBodyBufferMapped && s.rtBodyBufferMem != VK_NULL_HANDLE) {
            vkUnmapMemory(s.rtFallbackDevice, s.rtBodyBufferMem);
            s.rtBodyBufferMapped = nullptr;
        }
        destroyBuffer(s.rtFallbackDevice, s.rtBodyBuffer, s.rtBodyBufferMem);
        destroyImage(s.rtFallbackDevice, s.rtFallbackWaves);
        destroyImage(s.rtFallbackDevice, s.rtFallbackFoam);
        if (s.rtFallbackSampler != VK_NULL_HANDLE) {
            vkDestroySampler(s.rtFallbackDevice, s.rtFallbackSampler, nullptr);
            s.rtFallbackSampler = VK_NULL_HANDLE;
        }
        s.rtFallbackDevice = VK_NULL_HANDLE;
        s.rtBodySyncedLayoutVersion = 0;
        s.rtBodyCount = 0;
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
                    s.rtFallbackWaves, kWaterFftCascades);
    }
    if (s.rtFallbackFoam.image == VK_NULL_HANDLE) {
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        createImage(device, physicalDevice, 1, 1, VK_FORMAT_R16_SFLOAT, usage,
                    s.rtFallbackFoam, kWaterFftCascades);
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
    }

    const WaterWorld& world = WaterWorld::global();
    if (s.rtBodyBufferMapped && s.rtBodySyncedLayoutVersion != world.layoutVersion()) {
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
            g.identity[0] = static_cast<uint32_t>(b.kind);
            g.identity[1] = static_cast<uint32_t>(b.volumeMode);
            g.identity[2] = flags;
            g.identity[3] = static_cast<uint32_t>(b.inputPriority);
            packed[count++] = g;
        }
        std::memcpy(s.rtBodyBufferMapped, packed.data(),
                    sizeof(GpuWaterBodyParams) * kMaxDrawnWaterBodies);
        s.rtBodyCount = count;
        s.rtBodySyncedLayoutVersion = world.layoutVersion();
    }

    const bool useLive = s.initialized && s.device == device &&
                         s.animatedWaves.layout == VK_IMAGE_LAYOUT_GENERAL &&
                         s.foam.layout == VK_IMAGE_LAYOUT_GENERAL &&
                         s.repeatLinearSampler != VK_NULL_HANDLE;
    outAnimatedWavesView = useLive ? s.animatedWaves.view : s.rtFallbackWaves.view;
    outFoamView = useLive ? s.foam.view : s.rtFallbackFoam.view;
    outRepeatSampler = useLive ? s.repeatLinearSampler : s.rtFallbackSampler;
    outBodyParamsBuffer = s.rtBodyBuffer;
    return world.bodies().empty() ? 0u : s.rtBodyCount;
}

WaterVulkanRenderer& WaterVulkanRenderer::global() {
    static WaterVulkanRenderer instance;
    return instance;
}

WaterVulkanRenderer::~WaterVulkanRenderer() {
    shutdown();
}

bool WaterVulkanRenderer::isReady() const {
    return state().initialized;
}

bool WaterVulkanRenderer::wantsFrame() const {
    const State& s = state();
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
           WaterWaveProbeMailbox::global().pending() || s.probe.busy();
}

VkImageView WaterVulkanRenderer::animatedWavesView() const {
    return state().animatedWaves.view;
}

VkImageView WaterVulkanRenderer::foamView() const {
    return state().foam.view;
}

bool WaterVulkanRenderer::ensureInitialized(VkDevice device,
                                            VkPhysicalDevice physicalDevice,
                                            const std::string& shaderDir) {
    State& s = state();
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

    VkSamplerCreateInfo rci = sci;
    rci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    rci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    rci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    if (vkCreateSampler(device, &rci, nullptr, &s.repeatLinearSampler) != VK_SUCCESS) {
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

    const VkImageUsageFlags storageUsage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R32G32_SFLOAT, storageUsage, s.specHeight) ||
        !createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R32G32_SFLOAT, storageUsage, s.specDispX) ||
        !createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R32G32_SFLOAT, storageUsage, s.specDispZ) ||
        !createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R32G32_SFLOAT, storageUsage, s.ifftScratch) ||
        !createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R16G16B16A16_SFLOAT,
                     storageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, s.animatedWaves, kWaterFftCascades) ||
        !createImage(device, physicalDevice, s.fftRes, s.fftRes, VK_FORMAT_R16_SFLOAT, storageUsage, s.foam, kWaterFftCascades)) {
        shutdown();
        return false;
    }
    for (uint32_t c = 0; c < kWaterFftCascades; ++c) {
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

    if (!createComputePipeline(device, shaderDir + "/water_fft_spectrum.spv",
                               {bStorage(0), bStorage(1), bStorage(2)},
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
        !createComputePipeline(device, shaderDir + "/water_underwater.spv",
                               {bSampler(0), bSampler(1), bStorage(2)},
                               sizeof(GpuWaterUnderwaterPush),
                               s.uwLayout, s.uwPipeLayout, s.uwPipeline)) {
        shutdown();
        return false;
    }

    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 72},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 16}
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 48;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(device, &dpci, nullptr, &s.descPool) != VK_SUCCESS) {
        shutdown();
        return false;
    }

    s.spectrumDescSet = allocSet(device, s.descPool, s.spectrumLayout);
    writeStorageImage(device, s.spectrumDescSet, 0, s.specHeight.view);
    writeStorageImage(device, s.spectrumDescSet, 1, s.specDispX.view);
    writeStorageImage(device, s.spectrumDescSet, 2, s.specDispZ.view);

    OwnedImage* fields[3] = {&s.specHeight, &s.specDispX, &s.specDispZ};
    for (int f = 0; f < 3; ++f) {
        s.ifftDescSets[f * 2 + 0] = allocSet(device, s.descPool, s.ifftLayout);
        writeStorageImage(device, s.ifftDescSets[f * 2 + 0], 0, fields[f]->view);
        writeStorageImage(device, s.ifftDescSets[f * 2 + 0], 1, s.ifftScratch.view);

        s.ifftDescSets[f * 2 + 1] = allocSet(device, s.descPool, s.ifftLayout);
        writeStorageImage(device, s.ifftDescSets[f * 2 + 1], 0, s.ifftScratch.view);
        writeStorageImage(device, s.ifftDescSets[f * 2 + 1], 1, fields[f]->view);
    }

    for (uint32_t c = 0; c < kWaterFftCascades; ++c) {
        s.combineDescSets[c] = allocSet(device, s.descPool, s.combineLayout);
        writeStorageImage(device, s.combineDescSets[c], 0, s.specHeight.view);
        writeStorageImage(device, s.combineDescSets[c], 1, s.specDispX.view);
        writeStorageImage(device, s.combineDescSets[c], 2, s.specDispZ.view);
        writeStorageImage(device, s.combineDescSets[c], 3, s.animatedWavesSliceViews[c]);
        writeStorageImage(device, s.combineDescSets[c], 4, s.foamSliceViews[c]);
    }

    for (uint32_t slot = 0; slot < kWaterFrameSlots; ++slot) {
        s.uwDescSets[slot] = allocSet(device, s.descPool, s.uwLayout);
    }

    // Optional live 2D SWE + Foam advection compute pipelines (soft fallback if unavailable).
    const VkImageUsageFlags sweImgUsage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkDeviceSize sweHalfBytes =
        static_cast<VkDeviceSize>(State::kSweRes) * State::kSweRes * sizeof(uint16_t);
    if (createImage(device, physicalDevice, State::kSweRes, State::kSweRes,
                    VK_FORMAT_R16G16_SFLOAT, sweImgUsage, s.sweState[0]) &&
        createImage(device, physicalDevice, State::kSweRes, State::kSweRes,
                    VK_FORMAT_R16G16_SFLOAT, sweImgUsage, s.sweState[1]) &&
        createImage(device, physicalDevice, State::kSweRes, State::kSweRes,
                    VK_FORMAT_R16_SFLOAT, sweImgUsage, s.sweDepth) &&
        createImage(device, physicalDevice, State::kSweRes, State::kSweRes,
                    VK_FORMAT_R16G16_SFLOAT, sweImgUsage, s.sweFlow) &&
        createImage(device, physicalDevice, State::kSweRes, State::kSweRes,
                    VK_FORMAT_R16_SFLOAT, sweImgUsage, s.sweImpulse) &&
        createImage(device, physicalDevice, State::kSweRes, State::kSweRes,
                    VK_FORMAT_R16_SFLOAT, sweImgUsage, s.localFoam[0]) &&
        createImage(device, physicalDevice, State::kSweRes, State::kSweRes,
                    VK_FORMAT_R16_SFLOAT, sweImgUsage, s.localFoam[1]) &&
        createHostBuffer(device, physicalDevice, sweHalfBytes,
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT, nullptr,
                         s.sweImpulseStaging, s.sweImpulseStagingMem, &s.sweImpulseStagingMapped) &&
        createHostBuffer(device, physicalDevice, sweHalfBytes,
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT, nullptr,
                         s.sweDepthStaging, s.sweDepthStagingMem, &s.sweDepthStagingMapped) &&
        createComputePipeline(device, shaderDir + "/water_swe_step.spv",
                              {bStorage(0), bStorage(1), bStorage(2), bStorage(3)},
                              sizeof(GpuWaterSwePush),
                              s.sweLayout, s.swePipeLayout, s.swePipeline) &&
        createComputePipeline(device, shaderDir + "/water_foam_update.spv",
                              {bSampler(0), bSampler(1), bSampler(2), bSampler(3), bStorage(4)},
                              sizeof(GpuWaterFoamPush),
                              s.foamAdvLayout, s.foamAdvPipeLayout, s.foamAdvPipeline)) {
        for (int p = 0; p < 2; ++p) {
            s.sweDescSets[p] = allocSet(device, s.descPool, s.sweLayout);
            writeStorageImage(device, s.sweDescSets[p], 0, s.sweState[p].view);
            writeStorageImage(device, s.sweDescSets[p], 1, s.sweDepth.view);
            writeStorageImage(device, s.sweDescSets[p], 2, s.sweImpulse.view);
            writeStorageImage(device, s.sweDescSets[p], 3, s.sweState[p ^ 1].view);

            s.foamAdvDescSets[p] = allocSet(device, s.descPool, s.foamAdvLayout);
            writeCombinedSampler(device, s.foamAdvDescSets[p], 0, s.localFoam[p].view,
                                 s.linearSampler, VK_IMAGE_LAYOUT_GENERAL);
            writeCombinedSampler(device, s.foamAdvDescSets[p], 1, s.sweFlow.view,
                                 s.linearSampler, VK_IMAGE_LAYOUT_GENERAL);
            writeCombinedSampler(device, s.foamAdvDescSets[p], 2, s.sweDepth.view,
                                 s.linearSampler, VK_IMAGE_LAYOUT_GENERAL);
            writeCombinedSampler(device, s.foamAdvDescSets[p], 3, s.sweState[p].view,
                                 s.linearSampler, VK_IMAGE_LAYOUT_GENERAL);
            writeStorageImage(device, s.foamAdvDescSets[p], 4, s.localFoam[p ^ 1].view);
        }
        s.sweReady = true;
    }

    // 9 concentric rings (6 m -> 1536 m) push ocean seamlessly into the atmospheric horizon.
    const WaterClipmapMesh mesh = WaterCascadeManager::buildClipmapMesh(9, 32, 6.0f);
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

        // Optional live River ribbon pipeline sharing s.slwRenderPass.
        VkDescriptorSetLayoutBinding rBind[3]{};
        rBind[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        rBind[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        rBind[2] = {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo rdsl{};
        rdsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        rdsl.bindingCount = 3;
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
                const auto rv = loadSpvWords(shaderDir + "/water_river_vert.spv");
#ifdef __ANDROID__
                const auto rf = loadSpvWords(shaderDir + "/water_river_mobile_frag.spv");
#else
                const auto rf = loadSpvWords(shaderDir + "/water_river_frag.spv");
#endif
                if (!rv.empty() && !rf.empty()) {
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
                        VkVertexInputAttributeDescription rva[3]{
                            {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
                            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
                            {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32}
                        };
                        VkPipelineVertexInputStateCreateInfo rvi{};
                        rvi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
                        rvi.vertexBindingDescriptionCount = 1; rvi.pVertexBindingDescriptions = &rvb;
                        rvi.vertexAttributeDescriptionCount = 3; rvi.pVertexAttributeDescriptions = rva;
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
                        rds.depthTestEnable = VK_TRUE; rds.depthWriteEnable = VK_FALSE;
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
                        VkPipelineColorBlendStateCreateInfo rcb{};
                        rcb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
                        rcb.attachmentCount = 1; rcb.pAttachments = &rcba;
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
                        if (vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &rgpci, nullptr, &s.riverPipeline) == VK_SUCCESS) {
                            for (uint32_t slot = 0; slot < kWaterFrameSlots; ++slot) {
                                s.riverDescSets[slot] = allocSet(device, s.descPool, s.riverLayout);
                            }
                        }
                    }
                    if (vm != VK_NULL_HANDLE) vkDestroyShaderModule(device, vm, nullptr);
                    if (fm != VK_NULL_HANDLE) vkDestroyShaderModule(device, fm, nullptr);
                }
            }
        }
    }

    s.initialized = true;
    return true;
}

void WaterVulkanRenderer::shutdown() {
    State& s = state();
    if (s.device == VK_NULL_HANDLE) {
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
    destroyPipe(s.swePipeline, s.swePipeLayout, s.sweLayout);
    destroyPipe(s.foamAdvPipeline, s.foamAdvPipeLayout, s.foamAdvLayout);
    destroyPipe(s.slwPipeline, s.slwPipeLayout, s.slwLayout);
    destroyPipe(s.riverPipeline, s.riverPipeLayout, s.riverLayout);
    for (RiverGpuMesh& rm : s.riverMeshes) {
        destroyBuffer(dev, rm.vb, rm.vbMem);
        destroyBuffer(dev, rm.ib, rm.ibMem);
    }
    s.riverMeshes.clear();
    s.cachedRiverLayoutVersion = 0;

    if (s.slwFramebuffer != VK_NULL_HANDLE) {
        vkDestroyFramebuffer(dev, s.slwFramebuffer, nullptr);
        s.slwFramebuffer = VK_NULL_HANDLE;
    }
    if (s.slwRenderPass != VK_NULL_HANDLE) {
        vkDestroyRenderPass(dev, s.slwRenderPass, nullptr);
        s.slwRenderPass = VK_NULL_HANDLE;
    }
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
    if (s.nearestSampler != VK_NULL_HANDLE) {
        vkDestroySampler(dev, s.nearestSampler, nullptr);
        s.nearestSampler = VK_NULL_HANDLE;
    }
    for (uint32_t c = 0; c < kWaterFftCascades; ++c) {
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
    destroyImage(dev, s.foam);
    destroyImage(dev, s.sweState[0]);
    destroyImage(dev, s.sweState[1]);
    destroyImage(dev, s.sweDepth);
    destroyImage(dev, s.sweFlow);
    destroyImage(dev, s.sweImpulse);
    destroyImage(dev, s.localFoam[0]);
    destroyImage(dev, s.localFoam[1]);
    if (s.sweImpulseStagingMapped && s.sweImpulseStagingMem != VK_NULL_HANDLE) {
        vkUnmapMemory(dev, s.sweImpulseStagingMem);
        s.sweImpulseStagingMapped = nullptr;
    }
    destroyBuffer(dev, s.sweImpulseStaging, s.sweImpulseStagingMem);
    if (s.sweDepthStagingMapped && s.sweDepthStagingMem != VK_NULL_HANDLE) {
        vkUnmapMemory(dev, s.sweDepthStagingMem);
        s.sweDepthStagingMapped = nullptr;
    }
    destroyBuffer(dev, s.sweDepthStaging, s.sweDepthStagingMem);
    s.sweReady = false;
    s.swePing = 0;
    s.foamPing = 0;
    s.uploadedShoreVersion = 0;
    s.sweImpulseDirty = false;
    for (uint32_t slot = 0; slot < kWaterFrameSlots; ++slot) {
        destroyImage(dev, s.uwSrc[slot]);
        destroyImage(dev, s.uwOut[slot]);
        destroyImage(dev, s.slwSceneColor[slot]);
        s.cachedUwDepthView[slot] = VK_NULL_HANDLE;
        s.cachedSlwSetDepthView[slot] = VK_NULL_HANDLE;
        s.cachedSlwSetColorView[slot] = VK_NULL_HANDLE;
        s.uwDescSets[slot] = VK_NULL_HANDLE;
        s.slwDescSets[slot] = VK_NULL_HANDLE;
        s.riverDescSets[slot] = VK_NULL_HANDLE;
    }

    s.frameSlot = 0;
    // Shutdown runs with the device drained (releaseRasterTargets), so the
    // fence argument is moot: free everything still waiting.
    s.retire.destroyAll(dev);
    s.probe.destroy(dev);
    s.frameCounter = 0;
    s.lastWaveTime = std::numeric_limits<double>::quiet_NaN();
    s.lastWaveLayout = 0;
    s.primaryStatsLayout = 0;
    if (s.rtBodyBufferMapped && s.rtBodyBufferMem != VK_NULL_HANDLE) {
        vkUnmapMemory(dev, s.rtBodyBufferMem);
        s.rtBodyBufferMapped = nullptr;
    }
    destroyBuffer(dev, s.rtBodyBuffer, s.rtBodyBufferMem);
    destroyImage(dev, s.rtFallbackWaves);
    destroyImage(dev, s.rtFallbackFoam);
    if (s.rtFallbackSampler != VK_NULL_HANDLE) {
        vkDestroySampler(dev, s.rtFallbackSampler, nullptr);
        s.rtFallbackSampler = VK_NULL_HANDLE;
    }
    s.rtFallbackDevice = VK_NULL_HANDLE;
    s.rtBodySyncedLayoutVersion = 0;
    s.rtBodyCount = 0;

    s.device = VK_NULL_HANDLE;
    s.physicalDevice = VK_NULL_HANDLE;
    s.initialized = false;
    s.wasSubmerged = false;
}

void WaterVulkanRenderer::recordWaveComputePass(VkCommandBuffer cmd, const Vec3& cameraPos) {
    State& s = state();
    const WaterWorld& world = WaterWorld::global();
    if (!s.initialized) {
        return;
    }
    // One tick per recorded viewport frame: drives the retire fence and the probe.
    ++s.frameCounter;
    s.retire.collect(s.device, s.frameCounter);
    s.probe.poll(s.frameCounter);
    if (world.bodies().empty()) {
        return;
    }

    const WaterCascadeManager mgr;
    const WaterCascadeFrame frame = mgr.buildFrame(world, cameraPos);
    if (frame.activeSliceCount == 0) {
        return;
    }

    ensureGeneral(cmd, s.specHeight, true);
    ensureGeneral(cmd, s.specDispX, true);
    ensureGeneral(cmd, s.specDispZ, true);
    ensureGeneral(cmd, s.ifftScratch, true);
    ensureGeneral(cmd, s.animatedWaves, true);
    ensureGeneral(cmd, s.foam, true);

    const uint32_t groups = (s.fftRes + 15u) / 16u;
    // ★ Still ONE body drives the FFT (W1 adds per-body wave sets).
    const WaterBody& primary = world.bodies().front();
    if (s.primaryStatsLayout != world.layoutVersion()) {
        s.primaryStats = computeWaterSpectrumStats(primary.waves, primary.defaultDepth, s.fftRes);
        s.primaryStatsLayout = world.layoutVersion();
    }

    // ★★ Time is READ, never advanced here (W0). The buffer is a pure function
    //   of (water time, layout): same time -> same bits, scrubbing back gives
    //   the same frame. Foam history only integrates small forward steps; a
    //   jump (scrub, loop, layout change) drops it so the result stays a
    //   function of the current time.
    const double waterTime = world.timeSeconds();
    const bool layoutChanged = s.lastWaveLayout != world.layoutVersion();
    const double stepSeconds = std::isfinite(s.lastWaveTime) ? waterTime - s.lastWaveTime : -1.0;
    const bool timeChanged = layoutChanged || !(waterTime == s.lastWaveTime);
    const bool discontinuity = layoutChanged || stepSeconds < 0.0 || stepSeconds > 0.25;
    const float foamStep = discontinuity ? -1.0f : static_cast<float>(stepSeconds);
    const float clampedDt = discontinuity ? 0.0f : std::clamp(static_cast<float>(stepSeconds), 0.0f, 0.1f);
    const bool wakesPending =
        WaterInteractionQueue::global().pendingWakeCount() > 0u || s.sweImpulseDirty;
    s.lastWaveTime = waterTime;
    s.lastWaveLayout = world.layoutVersion();
    uint32_t stages = 0;
    for (uint32_t n = s.fftRes; n > 1u; n >>= 1u) {
        ++stages;
    }

    // Advance internal ring slot once per frame to match RasterViewportFrameRing.
    s.frameSlot = (s.frameSlot + 1u) % kWaterFrameSlots;

    // Ensure prior frame's vertex/fragment sampling of animatedWaves/foam completes before overwrite.
    VkMemoryBarrier preWaveBar{};
    preWaveBar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    preWaveBar.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    preWaveBar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &preWaveBar, 0, nullptr, 0, nullptr);

    VkMemoryBarrier memBar{};
    memBar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memBar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memBar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

    // Bands shared with the CPU spectrum stats (WaterSpectrum.h).
    const auto& kCascades = kWaterCascadeBands;

    // Scaled, then wrapped to the loop period: omega is quantised to whole
    // cycles of kWaterLoopSeconds on the GPU, so the wrap is seamless.
    double loopTime = std::fmod(waterTime * static_cast<double>(primary.waves.timeScale),
                                kWaterLoopSeconds);
    if (loopTime < 0.0) loopTime += kWaterLoopSeconds;
    const float wrappedTime = static_cast<float>(loopTime);

    for (uint32_t c = 0; c < kWaterFftCascades && timeChanged; ++c) {
        // 1. Spectrum pass (unshifted DFT order, strictly Hermitian)
        GpuWaterSpectrumPush specPush;
        specPush.resolution = s.fftRes;
        specPush.sliceIndex = c;
        specPush.patchSize = kCascades[c].patchSizeMeters;
        specPush.timeSeconds = wrappedTime;
        specPush.windSpeedMps = primary.waves.windSpeedMps;
        specPush.windDirectionRad = primary.waves.windDirectionRad;
        specPush.fetchKm = primary.waves.fetchKm;
        specPush.depthMeters = (std::max)(primary.defaultDepth, 1.0f);
        specPush.heightScale = primary.waves.heightScale;
        specPush.kMin = kCascades[c].kMin;
        specPush.kMax = kCascades[c].kMax;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.spectrumPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.spectrumPipeLayout,
                                0, 1, &s.spectrumDescSet, 0, nullptr);
        vkCmdPushConstants(cmd, s.spectrumPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(specPush), &specPush);
        vkCmdDispatch(cmd, groups, groups, 1);

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memBar, 0, nullptr, 0, nullptr);

        // 2. Stockham auto-sort 2D Radix-2 IFFT (natural input -> natural output)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.ifftPipeline);
        for (int f = 0; f < 3; ++f) {
            uint32_t ping = 0;
            for (uint32_t dir = 0; dir < 2; ++dir) {
                for (uint32_t st = 0; st < stages; ++st) {
                    GpuWaterIfftPush ip;
                    ip.resolution = s.fftRes;
                    ip.stage = st;
                    ip.direction = dir;
                    ip.pingPong = ping;
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.ifftPipeLayout,
                                            0, 1, &s.ifftDescSets[f * 2 + ping], 0, nullptr);
                    vkCmdPushConstants(cmd, s.ifftPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(ip), &ip);
                    vkCmdDispatch(cmd, groups, groups, 1);
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 1, &memBar, 0, nullptr, 0, nullptr);
                    ping ^= 1u;
                }
            }
        }

        // 3. Combine + Jacobian foam update into cascade layer c
        GpuWaterCombinePush combPush;
        combPush.resolution = s.fftRes;
        combPush.sliceIndex = c;
        combPush.patchSize = kCascades[c].patchSizeMeters;
        combPush.choppiness = primary.waves.choppiness;
        combPush.jacobianThreshold = primary.foam.jacobianThreshold;
        combPush.foamDecayRate = primary.foam.decayRate;
        combPush.deltaTime = foamStep;
        combPush.heightSigma = static_cast<float>(s.primaryStats.cascadeSigma[c]);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.combinePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.combinePipeLayout,
                                0, 1, &s.combineDescSets[c], 0, nullptr);
        vkCmdPushConstants(cmd, s.combinePipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(combPush), &combPush);
        vkCmdDispatch(cmd, groups, groups, 1);

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                             0, 1, &memBar, 0, nullptr, 0, nullptr);
    }

    // Probe: copy the buffer this frame will sample (computed now or reused).
    s.probe.recordIfRequested(s.device, s.physicalDevice, cmd, s.animatedWaves.image, s.fftRes,
                              kWaterFftCascades, s.frameCounter, waterTime, wrappedTime,
                              world.layoutVersion(), timeChanged);

    // 4. Live 2D active-pixel SWE & foam advection driven by ShoreField + wake impulses.
    //    Stepped with WATER time: a held clock holds the ripples too.
    if (s.sweReady && (timeChanged || wakesPending)) {
        ensureGeneral(cmd, s.sweState[0], true);
        ensureGeneral(cmd, s.sweState[1], true);
        ensureGeneral(cmd, s.sweDepth, true);
        ensureGeneral(cmd, s.sweFlow, true);
        ensureGeneral(cmd, s.sweImpulse, true);
        ensureGeneral(cmd, s.localFoam[0], true);
        ensureGeneral(cmd, s.localFoam[1], true);

        const uint32_t sweRes = State::kSweRes;
        const size_t sweCount = static_cast<size_t>(sweRes) * sweRes;
        auto uploadHalfImage = [&](OwnedImage& dst, VkBuffer staging) {
            barrierImage(cmd, dst.image, dst.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy reg{};
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {sweRes, sweRes, 1};
            vkCmdCopyBufferToImage(cmd, staging, dst.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);
            barrierImage(cmd, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            dst.layout = VK_IMAGE_LAYOUT_GENERAL;
        };

        WaterInteractionQueue& iq = WaterInteractionQueue::global();
        ShoreFieldData shore;
        uint64_t nextShoreVer = s.uploadedShoreVersion;
        if (s.sweDepthStagingMapped &&
            iq.copyShoreFieldIfNewer(s.uploadedShoreVersion, shore, nextShoreVer)) {
            uint16_t* dstHalf = static_cast<uint16_t*>(s.sweDepthStagingMapped);
            const float halfSpan = State::kSweSpanMeters * 0.5f;
            const float cell = State::kSweSpanMeters / static_cast<float>(sweRes);
            for (uint32_t z = 0; z < sweRes; ++z) {
                const float wz = cameraPos.z - halfSpan + (static_cast<float>(z) + 0.5f) * cell;
                for (uint32_t x = 0; x < sweRes; ++x) {
                    const float wx = cameraPos.x - halfSpan + (static_cast<float>(x) + 0.5f) * cell;
                    dstHalf[static_cast<size_t>(z) * sweRes + x] =
                        floatToHalf((std::max)(shore.sampleWorld(wx, wz).depth, 0.0f));
                }
            }
            uploadHalfImage(s.sweDepth, s.sweDepthStaging);
            s.uploadedShoreVersion = nextShoreVer;
        } else if (s.uploadedShoreVersion == 0 && s.sweDepthStagingMapped) {
            // Seed uniform open-water depth so wakes propagate even before terrain bake.
            uint16_t* dstHalf = static_cast<uint16_t*>(s.sweDepthStagingMapped);
            const uint16_t seedDepth = floatToHalf((std::max)(primary.defaultDepth, 2.0f));
            std::fill(dstHalf, dstHalf + sweCount, seedDepth);
            uploadHalfImage(s.sweDepth, s.sweDepthStaging);
            s.uploadedShoreVersion = 1;
        }

        std::vector<WaterWakeImpulse> wakes;
        if (s.sweImpulseStagingMapped && iq.drainWakeImpulses(wakes) > 0u) {
            std::vector<float> grid(sweCount, 0.0f);
            WaterInteractionQueue::rasterizeWakeImpulses(
                wakes.data(), wakes.size(), cameraPos.x, cameraPos.z,
                State::kSweSpanMeters, sweRes, grid.data());
            uint16_t* dstHalf = static_cast<uint16_t*>(s.sweImpulseStagingMapped);
            for (size_t i = 0; i < sweCount; ++i) {
                dstHalf[i] = floatToHalf(grid[i]);
            }
            uploadHalfImage(s.sweImpulse, s.sweImpulseStaging);
            s.sweImpulseDirty = true;
        } else if (s.sweImpulseDirty && s.sweImpulseStagingMapped) {
            std::memset(s.sweImpulseStagingMapped, 0, sweCount * sizeof(uint16_t));
            uploadHalfImage(s.sweImpulse, s.sweImpulseStaging);
            s.sweImpulseDirty = false;
        }

        const uint32_t sweGroups = (sweRes + 15u) / 16u;
        GpuWaterSwePush swePush{};
        swePush.resolution = sweRes;
        swePush.cellSizeMeters = State::kSweSpanMeters / static_cast<float>(sweRes);
        swePush.deltaTime = (std::min)(clampedDt, 0.033f);
        swePush.gravity = 9.81f;
        swePush.damping = 0.992f;
        swePush.waveSpeedClamp = 6.0f;
        swePush.minActiveDepth = 0.01f;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.swePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.swePipeLayout,
                                0, 1, &s.sweDescSets[s.swePing], 0, nullptr);
        vkCmdPushConstants(cmd, s.swePipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(swePush), &swePush);
        vkCmdDispatch(cmd, sweGroups, sweGroups, 1);

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &memBar, 0, nullptr, 0, nullptr);

        GpuWaterFoamPush foamPush{};
        foamPush.resolution = sweRes;
        foamPush.cellSizeMeters = swePush.cellSizeMeters;
        foamPush.deltaTime = clampedDt;
        foamPush.decayRate = primary.foam.decayRate;
        foamPush.shoreFoamDistance = primary.foam.shoreDistance;
        foamPush.shoreFoamIntensity = primary.foam.shoreIntensity;
        foamPush.swashPhase = wrappedTime * 2.1f;
        foamPush.rapidSpeedThreshold = 2.2f;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.foamAdvPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.foamAdvPipeLayout,
                                0, 1, &s.foamAdvDescSets[s.foamPing], 0, nullptr);
        vkCmdPushConstants(cmd, s.foamAdvPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(foamPush), &foamPush);
        vkCmdDispatch(cmd, sweGroups, sweGroups, 1);

        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 1, &memBar, 0, nullptr, 0, nullptr);
        s.swePing ^= 1u;
        s.foamPing ^= 1u;
    }
}

void WaterVulkanRenderer::recordSurfaceDrawPass(VkCommandBuffer cmd,
                                                VkImage hdrColorImage,
                                                VkImageView hdrColorView,
                                                VkImage depthImage,
                                                VkImageView depthView,
                                                uint32_t width,
                                                uint32_t height,
                                                const Vec3& cameraPos,
                                                const float* viewProj16,
                                                const Vec3& sunDir,
                                                float sunIntensity,
                                                float nearPlane,
                                                float farPlane) {
    State& s = state();
    const WaterWorld& world = WaterWorld::global();
    if (!s.initialized || s.slwPipeline == VK_NULL_HANDLE || s.clipmapIndexCount == 0 ||
        world.bodies().empty() || !viewProj16 || width == 0 || height == 0 ||
        hdrColorImage == VK_NULL_HANDLE || hdrColorView == VK_NULL_HANDLE ||
        depthImage == VK_NULL_HANDLE || depthView == VK_NULL_HANDLE) {
        return;
    }

    const uint32_t slot = s.frameSlot % kWaterFrameSlots;
    OwnedImage& sceneColor = s.slwSceneColor[slot];
    VkDescriptorSet slwSet = s.slwDescSets[slot];
    VkDescriptorSet riverSet = s.riverDescSets[slot];

    if (sceneColor.width != width || sceneColor.height != height) {
        retireOwnedImage(s, sceneColor);
        const VkImageUsageFlags copySample = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (!createImage(s.device, s.physicalDevice, width, height,
                         VK_FORMAT_R16G16B16A16_SFLOAT, copySample, sceneColor)) {
            return;
        }
        s.cachedSlwSetColorView[slot] = VK_NULL_HANDLE;
    }

    if (s.cachedSlwHdrView != hdrColorView || s.cachedSlwDepthView != depthView ||
        s.cachedSlwWidth != width || s.cachedSlwHeight != height) {
        // The previous frame may still be rendering through it (B9).
        s.retire.retireFramebuffer(s.slwFramebuffer, s.frameCounter);
        s.slwFramebuffer = VK_NULL_HANDLE;
        VkImageView fbViews[2] = {hdrColorView, depthView};
        VkFramebufferCreateInfo fbi{};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = s.slwRenderPass;
        fbi.attachmentCount = 2;
        fbi.pAttachments = fbViews;
        fbi.width = width;
        fbi.height = height;
        fbi.layers = 1;
        if (vkCreateFramebuffer(s.device, &fbi, nullptr, &s.slwFramebuffer) != VK_SUCCESS) {
            return;
        }
        s.cachedSlwHdrView = hdrColorView;
        s.cachedSlwDepthView = depthView;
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
        if (riverSet != VK_NULL_HANDLE) {
            writeCombinedSampler(s.device, riverSet, 0, sceneColor.view, s.linearSampler,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            writeCombinedSampler(s.device, riverSet, 1, depthView, s.nearestSampler,
                                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
            writeUniformBufferDynamic(s.device, riverSet, 2, s.slwUbo, sizeof(GpuSlwUniforms));
        }
        s.cachedSlwSetColorView[slot] = sceneColor.view;
        s.cachedSlwSetDepthView[slot] = depthView;
    }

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

    // Rebuild cached GPU river meshes only when WaterWorld layoutVersion changes.
    if (s.riverPipeline != VK_NULL_HANDLE && s.cachedRiverLayoutVersion != world.layoutVersion()) {
        // In-flight frames still draw the old ribbons: retire, do not destroy (B9).
        for (RiverGpuMesh& rm : s.riverMeshes) {
            s.retire.retireBuffer(rm.vb, rm.vbMem, s.frameCounter);
            s.retire.retireBuffer(rm.ib, rm.ibMem, s.frameCounter);
        }
        s.riverMeshes.clear();
        for (const WaterBody& body : world.bodies()) {
            if (!body.enabled || body.kind != WaterBodyKind::River) continue;
            const WaterRiverMeshData rmd = buildRiverRibbonMesh(body);
            if (!rmd.valid()) continue;
            RiverGpuMesh gpu;
            gpu.bodyId = body.id;
            if (createHostBuffer(s.device, s.physicalDevice,
                                 rmd.vertices.size() * sizeof(WaterRiverVertex),
                                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, rmd.vertices.data(),
                                 gpu.vb, gpu.vbMem) &&
                createHostBuffer(s.device, s.physicalDevice,
                                 rmd.indices.size() * sizeof(uint32_t),
                                 VK_BUFFER_USAGE_INDEX_BUFFER_BIT, rmd.indices.data(),
                                 gpu.ib, gpu.ibMem)) {
                gpu.indexCount = static_cast<uint32_t>(rmd.indices.size());
                s.riverMeshes.push_back(gpu);
            } else {
                destroyBuffer(s.device, gpu.vb, gpu.vbMem);
                destroyBuffer(s.device, gpu.ib, gpu.ibMem);
            }
        }
        s.cachedRiverLayoutVersion = world.layoutVersion();
    }

    // Collect up to 4 active Volume::Clip AABBs for carving boats/caves/tunnels.
    uint32_t clipCount = 0;
    const WaterBody* clipBodies[4]{};
    for (const WaterBody& b : world.bodies()) {
        if (b.enabled && b.kind == WaterBodyKind::Volume &&
            b.volumeMode == WaterVolumeMode::Clip && clipCount < 4u) {
            clipBodies[clipCount++] = &b;
        }
    }

    const uint32_t uboSlotBase = slot * kMaxDrawnWaterBodies;
    const float wrappedTime = static_cast<float>(std::fmod(world.timeSeconds(), 3600.0));
    auto packSlot = [&](uint32_t localSlot, const WaterBody& b) {
        GpuSlwUniforms ubo{};
        ubo.cameraPosTime[0] = cameraPos.x;
        ubo.cameraPosTime[1] = cameraPos.y;
        ubo.cameraPosTime[2] = cameraPos.z;
        ubo.cameraPosTime[3] = wrappedTime;
        ubo.sunDirIntensity[0] = sunDir.x;
        ubo.sunDirIntensity[1] = sunDir.y;
        ubo.sunDirIntensity[2] = sunDir.z;
        ubo.sunDirIntensity[3] = sunIntensity;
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
        // Height sigma of the FFT sea (all bodies share the primary's waves
        // until W1): crest foam and crest SSS gates are relative to it (K3).
        ubo.clipMeta[2] = static_cast<float>(s.primaryStats.hm0Grid * 0.25);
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
    };
    DrawEntry draws[kMaxDrawnWaterBodies];
    uint32_t drawCount = 0;
    for (const WaterBody& b : world.bodies()) {
        if (!b.enabled || b.kind == WaterBodyKind::Volume || drawCount >= kMaxDrawnWaterBodies) {
            continue;
        }
        if (b.kind == WaterBodyKind::Ocean || b.kind == WaterBodyKind::Lake) {
            packSlot(drawCount, b);
            draws[drawCount] = {&b, drawCount, nullptr};
            ++drawCount;
        } else if (b.kind == WaterBodyKind::River && s.riverPipeline != VK_NULL_HANDLE) {
            for (const RiverGpuMesh& rm : s.riverMeshes) {
                if (rm.bodyId == b.id && rm.indexCount > 0) {
                    packSlot(drawCount, b);
                    draws[drawCount] = {&b, drawCount, &rm};
                    ++drawCount;
                    break;
                }
            }
        }
    }

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = s.slwRenderPass;
    rpbi.framebuffer = s.slwFramebuffer;
    rpbi.renderArea = {{0, 0}, {width, height}};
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
    for (uint32_t i = 0; i < drawCount; ++i) {
        if (draws[i].riverMesh) continue;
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
        vPush.cascadeOriginSpan[0] = std::floor(cameraPos.x / texel) * texel;
        vPush.cascadeOriginSpan[1] = std::floor(cameraPos.z / texel) * texel;
        vPush.cascadeOriginSpan[2] = span;
        vPush.cascadeOriginSpan[3] = 1.0f;
        vkCmdPushConstants(cmd, s.slwPipeLayout, VK_SHADER_STAGE_VERTEX_BIT,
                           0, sizeof(vPush), &vPush);
        vkCmdDrawIndexed(cmd, s.clipmapIndexCount, 1, 0, 0, 0);
    }

    // 2. Draw all live River ribbon meshes (with dual-phase flow & waterfalls)
    bool riverBound = false;
    for (uint32_t i = 0; i < drawCount; ++i) {
        const RiverGpuMesh* rm = draws[i].riverMesh;
        if (!rm) continue;
        if (!riverBound) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.riverPipeline);
            riverBound = true;
        }
        const uint32_t dynOffset =
            static_cast<uint32_t>((uboSlotBase + draws[i].slot) * kSlwUboStride);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s.riverPipeLayout,
                                0, 1, &riverSet, 1, &dynOffset);
        GpuRiverVertexPush rPush{};
        std::memcpy(rPush.viewProj, viewProj16, sizeof(rPush.viewProj));
        rPush.timeParams[0] = wrappedTime;
        // River undulation is analytic, not spectral: 0.10 m at heightScale 1
        // (the old River preset amplitude, so rivers keep their look).
        rPush.timeParams[1] = 0.10f * draws[i].body->waves.heightScale;
        vkCmdPushConstants(cmd, s.riverPipeLayout, VK_SHADER_STAGE_VERTEX_BIT,
                           0, sizeof(rPush), &rPush);
        vkCmdBindVertexBuffers(cmd, 0, 1, &rm->vb, &offset);
        vkCmdBindIndexBuffer(cmd, rm->ib, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, rm->indexCount, 1, 0, 0, 0);
    }

    vkCmdEndRenderPass(cmd);

    // Restore depth layout back to DEPTH_STENCIL_ATTACHMENT_OPTIMAL for downstream passes.
    barrierImage(cmd, depthImage, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                 VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT);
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
    State& s = state();
    const WaterWorld& world = WaterWorld::global();
    if (!s.initialized || world.bodies().empty() || width == 0 || height == 0 ||
        hdrColorImage == VK_NULL_HANDLE || depthImage == VK_NULL_HANDLE ||
        depthView == VK_NULL_HANDLE) {
        return false;
    }

    const UnderwaterCameraState uw =
        evaluateUnderwaterCameraState(world, cameraPos, nearPlane, s.wasSubmerged);
    s.wasSubmerged = uw.isSubmerged;

    // Zero-cost early-out when camera is completely above water.
    if (!uw.isIntersectingMeniscus && uw.submergedFactor <= 0.001f) {
        return false;
    }

    const uint32_t slot = s.frameSlot % kWaterFrameSlots;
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

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.uwPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.uwPipeLayout,
                            0, 1, &uwSet, 0, nullptr);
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

} // namespace Water
