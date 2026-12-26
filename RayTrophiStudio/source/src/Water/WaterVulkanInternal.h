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
inline constexpr VkDeviceSize kSlwUboStride = 1024u; // >= max minUniformBufferOffsetAlignment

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

// World box of a stretch of river (or of one fall), and its index range.
struct RiverGpuChunk {
    float min[3], max[3];
    uint32_t firstIndex = 0, indexCount = 0;
};

struct RiverGpuMesh {
    std::vector<RiverGpuChunk> chunks;      // ribbon, downstream order
    std::vector<RiverGpuChunk> fallBoxes;   // boxes only: any one visible draws them all
    uint64_t bodyId = 0;
    VkBuffer vb = VK_NULL_HANDLE;
    VkDeviceMemory vbMem = VK_NULL_HANDLE;
    VkBuffer ib = VK_NULL_HANDLE;
    VkDeviceMemory ibMem = VK_NULL_HANDLE;
    uint32_t indexCount = 0;
    // W6b falls (WaterFalls.h): torn curtain, then the spray cards.
    VkBuffer fallVb = VK_NULL_HANDLE;
    VkDeviceMemory fallVbMem = VK_NULL_HANDLE;
    VkBuffer fallIb = VK_NULL_HANDLE;
    VkDeviceMemory fallIbMem = VK_NULL_HANDLE;
    uint32_t curtainIndices = 0;
    uint32_t sprayCards = 0;
    uint64_t curveHash = 0;      // RiverCurve the buffers were built from
    float meanSpeed = 0.0f;
    float lengthMeters = 0.0f;
    // W6a flow field (WaterRiverFlow.h): RGBA16F, 2 layers, x = downstream,
    // y = across. No view = not baked: the shared empty image is bound.
    OwnedImage flow;
    uint64_t flowGroundHash = 0;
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
    // Waves nobody sees are updated a few times a second (recordWaveComputePass).
    double lastFrameTime = std::numeric_limits<double>::quiet_NaN(); // water time of the last frame
    uint64_t wavesSeenFrame = 0;   // frameCounter when ocean/lake pixels were last known on screen
    bool openWaterInView = false;  // last frame, frustum only: terrain may still hide it
    bool wavesHeld = false;        // this frame kept the previous waves
    VkQueryPool seenQueries = VK_NULL_HANDLE; // occlusion, one per frame slot
    bool seenQueryIssued[kWaterFrameSlots] = {};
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
    // W2b: animatedWaves as the previous frame drew it (viewport instance only),
    // for the surface's motion vectors.
    OwnedImage prevWaves;
    bool prevWavesStale = false;   // differs from animatedWaves
    float frameWaveStep = 0.0f;    // water seconds since the previous frame, 0 after a jump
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
    VkRenderPass slwRenderPassClearMotion = VK_NULL_HANDLE; // compatible; see WaterTemporalTargets
    VkImageView cachedSlwMotionView = VK_NULL_HANDLE;
    VkImageView cachedSlwReactiveView = VK_NULL_HANDLE;
    // W2b shadow inputs: a 1x1 stand-in for frames without a cascade atlas.
    OwnedImage shadowFallback;
    VkSampler shadowFallbackSampler = VK_NULL_HANDLE;
    // W2b: water depth -> scene depth (water_depth_merge).
    VkRenderPass mergeRenderPass = VK_NULL_HANDLE;
    VkFramebuffer mergeFramebuffer = VK_NULL_HANDLE;
    VkImageView cachedMergeDepthView = VK_NULL_HANDLE;
    uint32_t cachedMergeWidth = 0;
    uint32_t cachedMergeHeight = 0;
    VkDescriptorSetLayout mergeLayout = VK_NULL_HANDLE;
    VkPipelineLayout mergePipeLayout = VK_NULL_HANDLE;
    VkPipeline mergePipeline = VK_NULL_HANDLE;
    VkDescriptorSet mergeSets[kWaterFrameSlots] = {};
    bool surfaceDrawn = false;     // this frame's slwWaterDepth holds water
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
    VkPipeline fallPipeline = VK_NULL_HANDLE; // W6b, uses riverPipeLayout; no depth writes
    // One set per drawn river and frame slot: each river binds its own flow.
    // `views` = what the set holds, so a slot is rewritten only when that moved.
    struct RiverSet {
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkImageView views[5] = {};  // colour, depth, env, flow, dynamic
        VkSampler envSampler = VK_NULL_HANDLE;
        uint64_t flowKey = 0;
    };
    RiverSet riverSets[kWaterFrameSlots][kMaxDrawnWaterBodies];
    std::vector<RiverGpuMesh> riverMeshes;
    uint64_t cachedRiverLayoutVersion = 0;
    uint64_t cachedRiverFlowVersion = ~0ull;
    OwnedImage riverNoFlow;  // 1x1x2 zeros
    // W6d: foam and ripples of running water (WaterDetailTexture.h), uploaded
    // when the first river is drawn.
    OwnedImage riverDetail;
    VkSampler detailSampler = VK_NULL_HANDLE; // trilinear, repeat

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
    uint64_t uwBodies[kWaterFrameSlots][kMaxDrawnWaterBodies] = {};
    uint32_t uwCount[kWaterFrameSlots] = {};
    VkDescriptorSet uwDescSets[kWaterFrameSlots] = {};

    // W4b dynamic waves (water_dynamic_step.spv, WaterVulkanDynamic.cpp):
    // world-locked toroidal RGBA16F (h, v, foam, 0) ping-pong, the wake
    // sources of each frame slot, and the readback for water.dynamic_status.
    // ★ The images are mandatory (the surface binds one at binding 7 even
    //   when the step pipeline is missing: they are cleared, i.e. flat).
    OwnedImage dynState[2];
    uint32_t dynCurrent = 0;              // image holding the latest state
    VkBuffer dynSourceBuf = VK_NULL_HANDLE;   // kWaterFrameSlots x kWaterDynamicMaxSources
    VkDeviceMemory dynSourceMem = VK_NULL_HANDLE;
    void* dynSourceMapped = nullptr;
    // W6a river currents (kWaterCurrentRes^2 vec4 per frame slot, binding 4).
    VkBuffer dynCurrentBuf = VK_NULL_HANDLE;
    VkDeviceMemory dynCurrentMem = VK_NULL_HANDLE;
    void* dynCurrentMapped = nullptr;
    std::vector<float> dynCurrentData;
    float dynCurrentOrigin[2] = {};
    uint32_t dynCurrentNodes = 0;
    uint64_t dynCurrentStamp = 0;      // 0 = never filled
    uint64_t dynCurrentFlow = 0;
    uint64_t dynCurrentLayout = 0;
    uint64_t dynCurrentSlotStamp[kWaterFrameSlots] = {};
    VkDescriptorSetLayout dynLayout = VK_NULL_HANDLE;
    VkPipelineLayout dynPipeLayout = VK_NULL_HANDLE;
    VkPipeline dynPipeline = VK_NULL_HANDLE;
    VkDescriptorSet dynDescSets[2] = {};  // [i] reads dynState[i], writes dynState[i ^ 1]
    bool dynReady = false;                // pipeline + sets exist
    bool dynActive = false;
    bool dynCleared = true;               // both images hold zeros
    bool dynOriginValid = false;
    int32_t dynOrigin[2] = {};
    double dynLastTime = std::numeric_limits<double>::quiet_NaN();
    double dynAccum = 0.0;
    double dynQuietUntil = -1.0;
    uint64_t dynStepsTotal = 0;
    uint64_t dynResets = 0;
    uint64_t dynScrolls = 0;
    VkImageView cachedSlwSetDynView[kWaterFrameSlots] = {};
    // Readback (host-visible, created on the first request).
    VkBuffer dynProbeBuf = VK_NULL_HANDLE;
    VkDeviceMemory dynProbeMem = VK_NULL_HANDLE;
    void* dynProbeMapped = nullptr;
    bool dynProbeInFlight = false;
    uint64_t dynProbeFrame = 0;
    uint64_t dynProbeRequest = 0;
    int32_t dynProbeOrigin[2] = {};
    double dynProbeTime = 0.0;
    bool dynProbeActive = false;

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
// Shared helpers defined in WaterVulkanRenderer.cpp.
bool createImage(VkDevice device, VkPhysicalDevice phys, uint32_t width, uint32_t height,
                 VkFormat format, VkImageUsageFlags usage, OwnedImage& out, uint32_t arrayLayers,
                 uint32_t mipLevels = 1u);
void destroyImage(VkDevice device, OwnedImage& img);
bool createComputePipeline(VkDevice device, const std::string& spvPath,
                           const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                           uint32_t pushSize, VkDescriptorSetLayout& outSetLayout,
                           VkPipelineLayout& outPipeLayout, VkPipeline& outPipeline);
void writeStorageImage(VkDevice device, VkDescriptorSet set, uint32_t binding, VkImageView view);
void writeStorageBuffer(VkDevice device, VkDescriptorSet set, uint32_t binding, VkBuffer buf,
                        VkDeviceSize range);
void writeCombinedSampler(VkDevice device, VkDescriptorSet set, uint32_t binding, VkImageView view,
                          VkSampler sampler, VkImageLayout layout);
VkDescriptorSet allocSet(VkDevice device, VkDescriptorPool pool, VkDescriptorSetLayout layout);

// W4b dynamic waves (WaterVulkanDynamic.cpp). create: images are mandatory
// (false = out of memory), the pipeline is optional (dynReady). Call after
// the descriptor pool and the shore texture exist.
bool createDynamicWaves(State& s, const std::string& shaderDir);
void destroyDynamicWaves(State& s);
// Once per viewport frame, after the FFT: steps the field from the water clock.
void recordDynamicWaves(State& s, VkCommandBuffer cmd, float cameraX, float cameraZ,
                        float defaultDepth, float foamDecay);
// Every frame: publishes a finished readback.
void pollDynamicProbe(State& s);
// Before the surface samples it: first-use clear and GENERAL layout.
void ensureDynamicReadable(State& s, VkCommandBuffer cmd);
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
