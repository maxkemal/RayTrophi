#pragma once

// PRIVATE to the Water V4 Vulkan renderer: shared by WaterVulkanRenderer.cpp
// (resources, surface, underwater) and WaterVulkanWaves.cpp (FFT wave pass).
// Not a public header; do not include from outside src/Water.

#include "Water/WaterGpuResources.h"
#include "Water/WaterSpectrum.h"
#include "Water/WaterWaveSet.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace Water {
namespace vkd {

inline constexpr uint32_t kWaterFftCascades = kWaterSpectrumCascades;
// Wave texture layers: wave set w, cascade c -> layer w * cascades + c.
inline constexpr uint32_t kWaterLayers = kWaterWaveLayers;
inline constexpr uint32_t kMaxDrawnWaterBodies = kWaterMaxDrawnBodies;
inline constexpr uint32_t kWaterFrameSlots = 2u; // Matches RasterViewportFrameRing::kSlotCount
inline constexpr VkDeviceSize kSlwUboStride = 512u; // >= max minUniformBufferOffsetAlignment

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
    // Wave sets (W1): which bodies share which sea, their CPU stats and the
    // h0 the FFT animates. uploadedSetHash says what the GPU buffer holds.
    std::shared_ptr<const WaterWaveSetTable> waveSets;
    uint64_t uploadedSetHash[kWaterMaxWaveSets] = {};
    VkBuffer h0Buffer = VK_NULL_HANDLE;       // device-local, kWaterLayers * res^2 WaterH0Texel
    VkDeviceMemory h0Mem = VK_NULL_HANDLE;
    uint32_t lastDroppedBodies = 0;            // K12 log-on-change

    uint32_t fftRes = 128;
    VkSampler linearSampler = VK_NULL_HANDLE;
    VkSampler repeatLinearSampler = VK_NULL_HANDLE;
    VkSampler nearestSampler = VK_NULL_HANDLE;

    OwnedImage specHeight;
    OwnedImage specDispX;
    OwnedImage specDispZ;
    OwnedImage ifftScratch;
    // 2D_ARRAY, kWaterLayers layers: set w, cascade c (16/64/256/1024 m) at w*4+c.
    OwnedImage animatedWaves;
    VkImageView animatedWavesSliceViews[kWaterLayers] = {};
    OwnedImage foam;
    VkImageView foamSliceViews[kWaterLayers] = {};

    uint32_t frameSlot = 0;

    OwnedImage uwSrc[kWaterFrameSlots];
    OwnedImage uwOut[kWaterFrameSlots];
    VkImageView cachedUwDepthView[kWaterFrameSlots] = {};

    // Single-Layer Water (SLW) surface draw resources
    OwnedImage slwSceneColor[kWaterFrameSlots];
    OwnedImage slwWaterDepth; // the surface pass's own depth (water occludes water)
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
    VkImageView cachedSlwSetEnvView[kWaterFrameSlots] = {};   // binding 5 / river 3 (W2a)
    VkSampler cachedSlwSetEnvSampler[kWaterFrameSlots] = {};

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
    VkDescriptorSet combineDescSets[kWaterLayers] = {};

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

    // W4a shore field (WaterShoreBake): world-locked RGBA16F
    // (depth, signed distance, shore normal xz), uploaded when its version moves.
    // ★ FIXED size, created once at init: every descriptor that reads it
    //   (raster binding 6, RT displace binding 1, RT set binding 44) is written
    //   once and never rewritten under an in-flight frame. A baked field of
    //   another size is resampled to it on upload.
    static constexpr uint32_t kShoreTexRes = 1024u;
    OwnedImage shoreTex;
    OwnedImage rtFallbackShore;  // 1x1 for binding 44 before the RT instance is up
    uint64_t shoreTexVersion = 0;
    bool shoreValid = false;
    float shoreRegion[4] = {};  // originX, originZ, 1/sizeX, 1/sizeZ
    float shoreElevation = 0.0f;
    float shoreMaxDistance = 0.0f;
    VkImageView cachedSlwSetShoreView[kWaterFrameSlots] = {};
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
    uint64_t rtBodySyncedShoreVersion = 0;
    uint32_t rtBodyCount = 0;

    // RT surface displacement (W3a, ray-tracing instance only):
    // water_rt_displace.spv reads the wave array and writes the RT grid
    // through buffer device addresses (push constants), so the only
    // descriptor is the wave sampler.
    VkDescriptorSetLayout rtDisplaceLayout = VK_NULL_HANDLE;
    VkPipelineLayout rtDisplacePipeLayout = VK_NULL_HANDLE;
    VkPipeline rtDisplacePipeline = VK_NULL_HANDLE;
    VkDescriptorSet rtDisplaceDescSet = VK_NULL_HANDLE;
};

uint16_t floatToHalf(float value);
void barrierImage(VkCommandBuffer cmd,
                  VkImage image,
                  VkImageLayout oldLayout,
                  VkImageLayout newLayout,
                  VkAccessFlags srcAccess,
                  VkAccessFlags dstAccess,
                  VkPipelineStageFlags srcStage,
                  VkPipelineStageFlags dstStage,
                  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                  uint32_t layerCount = 1u);
void ensureGeneral(VkCommandBuffer cmd, OwnedImage& img, bool clearOnFirstUse = false);
// W4a: copies the published shore field to s.shoreTex when its version moved.
void uploadShoreFieldIfChanged(State& s, VkCommandBuffer cmd);
// First use: clear it to "no field" and leave it in GENERAL for every stage.
void ensureShoreTexReadable(State& s, VkCommandBuffer cmd);
void destroyBuffer(VkDevice device, VkBuffer& buf, VkDeviceMemory& mem);
bool createHostBuffer(VkDevice device,
                      VkPhysicalDevice phys,
                      VkDeviceSize size,
                      VkBufferUsageFlags usage,
                      const void* initialData,
                      VkBuffer& outBuf,
                      VkDeviceMemory& outMem,
                      void** outMapped = nullptr);

} // namespace vkd
} // namespace Water
