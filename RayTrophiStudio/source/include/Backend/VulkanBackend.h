#include "Viewport/RenderPresentationTier.h"
#include "Backend/LensWeatherGpu.h"
#include "Audio/AcousticRenderDebug.h"
#include "PostProcess/VulkanExposure.h"
/*
 * =========================================================================
 * Project:       RayTrophi Studio
 * File:          VulkanBackend.h
 * Description:   Cross-platform Vulkan Compute/RT Backend
 *                Implements IBackend for AMD/Intel/NVIDIA/Apple(MoltenVK)
 * 
 * Architecture:
 *   VulkanRT::VulkanDevice  - Low-level Vulkan device management
 *   Backend::VulkanBackendAdapter - IBackend implementation using VulkanDevice
 *
 * Why Vulkan over OpenCL:
 *   1. Ray tracing extensions (VK_KHR_ray_tracing_pipeline)
 *   2. macOS support via MoltenVK (OpenCL deprecated on Apple)
 *   3. Unified graphics + compute in single API
 *   4. Active development by Khronos
 *   5. Better driver support across vendors
 * =========================================================================
 */
#ifndef VULKAN_BACKEND_H
#define VULKAN_BACKEND_H

#include <vulkan/vulkan.h>
#include "VulkanRayGpuTiming.h"
#include <vector>
#include <cstdint>
#include <limits>

#include "vulkan_material_types.h"
#include "vulkan_volume_types.h"
#include "Vec3.h"
#include "Matrix4x4.h"
#include "World.h"
#include "Backend/AtmosphereLutParams.h"
#include "Backend/AerialFroxelParams.h"
#include "Backend/CloudParams.h"
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <functional>
#include <mutex>
#include "Backend/IBackend.h"
#include "Backend/AcousticGpuPass.h"
#include "Backend/AcousticSurfacePass.h"
#include "Backend/IViewportBackend.h"
#include "LiveWorld/SpawnChanges.h"
#include "Vegetation/ScatterVisibility.h"
#include "Backend/SceneTextureManager.h"
// ProbeTexel is part of the probe producer signature below; the header is
// std-only, so including it costs nothing beyond the ABI it defines.
#include "RayFusion/ProbeField.h"
#include "RayFusion/ProbeOverlay.h"
#include "Backend/VulkanVolumeInstrumentation.h"
#include "Backend/VulkanVolumeTemporal.h"
#include "Backend/VulkanMotionHistory.h"
#include "Backend/VulkanRealtimeDenoiser.h"
#include "Backend/VulkanRawGuard.h"
#include "Backend/VulkanFsrUpscaler.h"
#include "AtmosphereLUT.h"

// Facade-mesh SoA database (DNA::GeometryDetail) — used by the indexed-BLAS upload path.
class TriangleMesh;
class Texture;
namespace VulkanRT { class VulkanRestirGi; }

#include "Viewport/RasterInstanceUpload.h"
#include "Viewport/RasterGpuCull.h"
#include "Viewport/RasterHiZPyramid.h"
#include "Viewport/MeshletMegaBuffer.h"
#include "Viewport/RasterGpuTimers.h"
#include "RayFusion/ScreenGi.h"
#include "Viewport/RasterStageTimings.h"
#include "Viewport/RasterMaterialVisibility.h"
#include "Viewport/ParticleBillboardData.h"
#include <array>
#include <chrono>

namespace TerrainRaster { struct Grid; }
namespace Backend::MaterialTextureStorage { class Storage; }

namespace VulkanRT {
class RTPipelineLibraries;
struct ShapeBinding;

// ============================================================================
// Capability Detection
// ============================================================================

enum class GPUVendor : uint8_t {
    UNKNOWN,
    NVIDIA,
    AMD,
    INTEL,
    APPLE,      // MoltenVK on macOS
    QUALCOMM,   // Mobile
    ARM_MALI    // Mali
};

enum class RayTracingMode : uint8_t {
    NONE,           // No RT support (fallback to compute)
    COMPUTE,        // Software RT via compute shaders
    HARDWARE_KHR,   // VK_KHR_ray_tracing_pipeline (AMD RDNA2+, Intel Arc, NVIDIA)
    HARDWARE_NV     // VK_NV_ray_tracing (older NVIDIA extension)
};

struct GPUCapabilities {
    GPUVendor vendor = GPUVendor::UNKNOWN;
    RayTracingMode rtMode = RayTracingMode::NONE;
    
    std::string deviceName;
    uint32_t apiVersion = 0;
    uint32_t driverVersion = 0;
    
    // Memory
    uint64_t dedicatedVRAM = 0;         // Bytes
    uint64_t sharedSystemMemory = 0;
    uint32_t maxBufferSize = 0;
    
    // Compute
    uint32_t maxComputeWorkGroupSize[3] = {0, 0, 0};
    uint32_t maxComputeWorkGroupCount[3] = {0, 0, 0};
    uint32_t subgroupSize = 0;          // Warp/wavefront size
    
    // Ray tracing (if supported)
    uint32_t maxRayRecursionDepth = 0;
    uint32_t shaderGroupHandleSize = 0;
    uint32_t shaderGroupBaseAlignment = 0;
    uint32_t minScratchAlignment = 128;
    // VkPhysicalDeviceAccelerationStructurePropertiesKHR::maxInstanceCount: the
    // one TLAS ceiling. Render bridges carry no instance caps of their own.
    uint64_t maxTlasInstances = 0;
    bool supportsRayQuery = false;          // Inline RT in any shader stage
    bool supportsMotionBlur = false;
    
    // Features
    bool supports16BitFloat = false;
    bool supportsInt64Atomics = false;
    bool supportsBufferDeviceAddress = false;
    bool supportsShaderInt64 = false;
    bool supportsDescriptorIndexing = false;
    bool fragmentStoresAndAtomicsEnabled = false;
    bool independentBlendEnabled = false;
    // VK_EXT_memory_budget: the only live VRAM reading we have. Without it the
    // app can only report what it THINKS it allocated.
    bool supportsMemoryBudget = false;
    bool supportsSamplerAnisotropy = false;
    float maxSamplerAnisotropy = 1.0f;
    bool supportsBC4 = false;
    bool supportsBC5 = false;
    bool supportsBC7 = false;

    // External-memory interop (Vulkan ↔ CUDA for OIDN GPU-direct denoise)
    bool supportsExternalMemoryWin32 = false;   // VK_KHR_external_memory_win32
    uint8_t deviceUUID[16] = {};                // VK_UUID_SIZE — for CUDA device matching
    bool hasDeviceUUID = false;

    bool supportsNativeVolumeRaymarch() const {
        return supportsBufferDeviceAddress && supportsShaderInt64;
    }
};

// ============================================================================
// Buffer Management
// ============================================================================

enum class BufferUsage : uint32_t {
    VERTEX          = 0x0001,
    INDEX           = 0x0002,
    UNIFORM         = 0x0004,
    STORAGE         = 0x0008,
    TRANSFER_SRC    = 0x0010,
    TRANSFER_DST    = 0x0020,
    ACCELERATION    = 0x0040,   // For RT acceleration structures
    SHADER_BINDING  = 0x0080,   // For shader binding table
    INDIRECT        = 0x0100    // vkCmdDraw*Indirect / vkCmdDispatchIndirect kaynagi
};

inline BufferUsage operator|(BufferUsage a, BufferUsage b) {
    return static_cast<BufferUsage>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

inline BufferUsage operator&(BufferUsage a, BufferUsage b) {
    return static_cast<BufferUsage>(static_cast<uint32_t>(a) & static_cast<uint32_t>(b));
}

enum class MemoryLocation : uint8_t {
    GPU_ONLY,       // Device local (fastest)
    CPU_TO_GPU,     // Host visible, device local (staging)
    GPU_TO_CPU,     // For readback
    CPU_ONLY        // Host only (debugging)
};

// What an allocation is FOR, for per-device VRAM accounting (see VulkanDevice).
enum class VramCategory : uint8_t {
    Other = 0,      // untagged buffers: uniforms, SSBO tables, staging
    Geometry,       // vertex/index/attribute data (RT combined buffers, raster meshes)
    AccelStruct,    // BLAS/TLAS storage
    Scratch,        // AS build/update scratch
    Texture,        // scene textures and 3D volume textures
    RenderTarget,   // framebuffers, accumulation, denoiser staging
    Count
};

struct BufferCreateInfo {
    uint64_t size = 0;
    BufferUsage usage = BufferUsage::STORAGE;
    MemoryLocation location = MemoryLocation::GPU_ONLY;
    const void* initialData = nullptr;    // Optional
    // Other = take the thread's VramCategoryScope tag.
    VramCategory category = VramCategory::Other;
};

struct BufferHandle {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t size = 0;
    VkDeviceAddress deviceAddress = 0;  // For buffer device address
    void* mappedPtr = nullptr;          // Non-null if persistently mapped
};

// ============================================================================
// Acceleration Structure
// ============================================================================

// ============================================================================
// Hair Rendering GPU Data Structures
// ============================================================================

// Per-B-spline-segment GPU layout — matches GLSL HairSegmentGPU (80 bytes, scalar)
struct HairSegmentGPU {
    float cp0[4];        // xyz = world-space position, w = radius
    float cp1[4];
    float cp2[4];
    float cp3[4];
    uint32_t strandID;
    uint32_t groomID;
    uint32_t materialID;
    uint32_t packedCoatColor; // RGBA8: bits 24..31 = 0xFF when per-strand coatColor is valid
};
static_assert(sizeof(HairSegmentGPU) == 80, "HairSegmentGPU size mismatch");

// Per-groom hair material — matches GLSL HairGpuMaterial (144 bytes, scalar)
// Synced with OptiX GpuHairMaterial feature set (Marschner BSDF)
struct HairGpuMaterial {
    // Block 1: Color & Roughness (16 bytes)
    float baseColor[3];       // offset  0  — Direct color / fallback
    float roughness;           // offset 12  — Longitudinal roughness

    // Block 2: Physical Properties (16 bytes)
    float melanin;             // offset 16
    float melaninRedness;      // offset 20
    float ior;                 // offset 24  — Index of refraction
    float cuticleAngle;        // offset 28  — In radians

    // Block 3: Mode & Surface (16 bytes)
    uint32_t colorMode;        // offset 32  — 0=Direct, 1=Melanin, 2=Absorption, 3=RootUV
    float radialRoughness;     // offset 36  — Azimuthal roughness
    float specularTint;        // offset 40  — 0=white highlight, 1=tinted
    float diffuseSoftness;     // offset 44  — Multiple scattering weight

    // Block 4: Artistic Tint (16 bytes)
    float tintColor[3];        // offset 48
    float tint;                // offset 60  — Tint strength

    // Block 5: Coat / Fur (16 bytes)
    float coatTint[3];         // offset 64
    float coat;                // offset 76  — Coat strength

    // Block 6: Emission (16 bytes)
    float emission[3];         // offset 80
    float emissionStrength;    // offset 92

    // Block 7: Root-Tip Gradient (16 bytes)
    float tipColor[3];         // offset 96
    float rootTipBalance;      // offset 108

    // Block 8: Absorption & Gradient Flag (16 bytes)
    float absorption[3];       // offset 112 — Explicit sigma_a for mode 2
    uint32_t enableGradient;   // offset 124 — 0 or 1

    // Block 9: Random Variation & ID (16 bytes)
    float randomHue;           // offset 128
    float randomValue;         // offset 132
    uint32_t groomID;          // offset 136
    float selfShadow;          // offset 140 — 0=off (fast binary shadow), 1=full deep self-shadow
};
static_assert(sizeof(HairGpuMaterial) == 144, "HairGpuMaterial size mismatch");

// ============================================================================

struct BLASCreateInfo {
    // Triangle geometry
    const float* vertexData = nullptr;        // [x,y,z, x,y,z, ...]
    const float* normalData = nullptr;        // [nx,ny,nz, ...]
    const float* uvData = nullptr;            // [u,v, ...]
    uint32_t vertexCount = 0;
    uint32_t vertexStride = 12;               // Bytes between vertices (default: 3 floats)
    
    // Skinning / Bone animation
    bool hasSkinning = false;
    const int32_t* boneIndicesData = nullptr; // [b0,b1,b2,b3, ...] (16 bytes per vertex)
    const float* boneWeightsData = nullptr;   // [w0,w1,w2,w3, ...] (16 bytes per vertex)
    
    const uint32_t* indexData = nullptr;      // Optional, null for non-indexed
    uint32_t indexCount = 0;
    // Optional per-primitive material indices (one entry per triangle)
    const uint32_t* materialIndexData = nullptr;
    uint32_t materialIndexCount = 0;
    // Optional per-VERTEX pointiness (one float per vertex, MeshPointiness.h). Only
    // supplied when a live material graph reads the Geometry node's Pointiness output;
    // null leaves pointinessAddr at 0 and the shader falls back to the flat value.
    const float* pointinessData = nullptr;
    // Optional per-VERTEX named attributes (Attribute node): INTERLEAVED kMatAttribSlots
    // floats per vertex, i.e. vertexCount * kMatAttribSlots floats total. Null leaves
    // attribAddr at 0 and the shader reads every channel as 0 (unpainted), which is what
    // the CPU does for a mesh with no block.
    const float* attribData = nullptr;
    // Optional river/lake hydrology, 12 floats per vertex:
    // flowXZ, depth, shore | speed, discharge, Froude, foam potential |
    // along-channel metres, normalized cross coordinate, local width, reserved.
    const float* waterData = nullptr;

    // Or curve geometry (for hair)
    bool isCurve = false;
    const float* curveControlPoints = nullptr;
    const float* curveRadii = nullptr;
    const uint32_t* curveSegmentOffsets = nullptr;
    uint32_t curveCount = 0;
    
    bool allowUpdate = false;               // For dynamic geometry
    bool opaqueGeometry = false;            // True when every primitive can skip opacity any-hit

    // Phase 3d zero-copy device-resident geometry: when set, the geometry already lives
    // in a GPU buffer (e.g. written by the CC compute refine) laid out exactly as
    // createBLAS would combine host data — vert | norm | uv | idx | mat, contiguous,
    // with the same offsets derived from the *Count fields. The BLAS builds straight
    // from geometryDeviceAddress with no host upload; the buffer is NOT owned by the
    // BLAS (see AccelStructHandle::externalGeometry). vertexData/normalData/etc. are
    // ignored in this mode; the *Count fields must still be set for offset math.
    bool useDeviceGeometry = false;
    uint64_t geometryDeviceAddress = 0;
};

struct VkGeometryData {
    uint64_t vertexAddr;
    uint64_t normalAddr;
    uint64_t uvAddr;
    uint64_t indexAddr;
    uint64_t materialAddr; // optional device address of per-primitive material index array
    uint64_t pointinessAddr; // optional device address of the per-vertex pointiness array (0 = absent)
    uint64_t attribAddr;     // optional device address of the per-vertex named-attribute block
                             // (interleaved kMatAttribSlots floats per vertex; 0 = absent).
                             // Appended at the END: this struct is read at binding 4 by
                             // closesthit + raygen + shadow_anyhit and must stay byte-identical
                             // in all three (see project_rt_payload_shared_abi).
    uint64_t waterAddr;      // optional 12-float hydrology record per vertex
};
static_assert(sizeof(VkGeometryData) == sizeof(uint64_t) * 8,
              "VkGeometryData must remain byte-identical to the Vulkan RT shader ABI");

struct TLASInstance {
    uint32_t blasIndex = 0;
    Matrix4x4 transform;
    uint32_t materialIndex = 0;
    uint32_t customIndex = 0;           // Extra user data
    uint8_t mask = 0xFF;                // Visibility mask
    bool frontFaceCCW = true;
    uint32_t sbtRecordOffset = 0;       // SBT hit group offset (0=triangle, 1=volume procedural)
    int scatterGroupId = -1;            // Direct InstanceManager lookup for expanded scatter groups
    uint32_t scatterInstanceIndex = UINT32_MAX;
    Matrix4x4 scatterSourceTransform = Matrix4x4::identity(); // flat source pivot/world adjustment
    // Per-instance opacity override: 0 = respect the BLAS geometry flag,
    // 1 = FORCE_OPAQUE, 2 = FORCE_NO_OPAQUE. Lets a material edit that flips
    // opaque<->transmissive take effect with only a TLAS refresh — the
    // BLAS-level VK_GEOMETRY_OPAQUE_BIT is baked at build time and would
    // otherwise need a full BLAS rebuild (the "glass shadow only wakes up on
    // backend switch" bug).
    uint8_t opacityOverride = 0;
    // Paper MSF coverage erosion needs any-hit even when its base material and
    // BLAS are opaque. Kept separate so material edits cannot clear it.
    bool msfForceNoOpaque = false;
    // Material State Field (burn/heat) mask for THIS instance. Per-instance and
    // not per-material on purpose: MSF state belongs to an object, while a
    // material is shared, so a material-level slot would smear one crate's burn
    // marks onto every other crate using the same material.
    // 0 = this instance has no MSF.
    uint32_t msfCharTex = 0;
    // char_color RGB in low 24; high byte = 6-bit molten emission + erosion flags.
    uint32_t msfCharPacked = 0;
    bool freeRow = false; // no object: mask 0, waits for the next spawned one
};

struct VkInstanceData {
    uint32_t materialIndex;
    uint32_t blasIndex;
    // Mirrors TLASInstance above. KEEP BYTE-IDENTICAL with `VkInstanceData` in
    // closesthit.rchit, raygen.rgen AND shadow_anyhit.rahit — all three read the
    // same SSBO (binding 5) and a divergence reads as garbage, not as an error.
    // Defaulted on purpose: this struct is filled field-by-field at several
    // sites, and a site that forgets the MSF pair must write ZERO (= no mask)
    // rather than stack garbage, which would sample a random bindless texture.
    uint32_t msfCharTex = 0;
    uint32_t msfCharPacked = 0;
};

// Compute input for GPU-side VkAccelerationStructureInstanceKHR generation.
// 80-byte std430-friendly ABI; data is a union: mode 0 consumes three matrix
// rows, mode 1 consumes position/rotation/scale. metadata = customIndex, mask,
// sbtRecordOffset, flags; blasAddress is the referenced BLAS device address.
struct alignas(16) GpuTLASInstanceSource {
    float data[12]{};
    uint32_t metadata[4]{};
    uint32_t blasAddressLo = 0;
    uint32_t blasAddressHi = 0;
    uint32_t mode = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(GpuTLASInstanceSource) == 80,
              "GpuTLASInstanceSource must match instance_prepare.comp");

struct InstancePreparationStats {
    bool gpuPathAvailable = false;
    bool gpuPathUsedLastFrame = false;
    uint32_t lastPath = 0; // 0 idle/CPU, 1 GPU BUILD, 2 GPU UPDATE, 3 GPU RASTER
    uint32_t instanceCount = 0;
    uint32_t dirtyGroupCount = 0;
    uint64_t uploadBytes = 0;
    double cpuPrepareMs = 0.0;
    uint64_t gpuDispatches = 0;
    uint64_t cpuFallbacks = 0;
};

struct TLASCreateInfo {
    std::vector<TLASInstance> instances;
    bool allowUpdate = false;
};

// ============================================================================
// Shader Management
// ============================================================================

enum class ShaderStage : uint8_t {
    COMPUTE,
    RAYGEN,
    MISS,
    CLOSEST_HIT,
    ANY_HIT,
    INTERSECTION
};

struct ShaderModuleInfo {
    ShaderStage stage;
    std::vector<uint32_t> spirvCode;    // SPIR-V bytecode
    std::string entryPoint = "main";
};

struct PipelineCreateInfo {
    std::vector<ShaderModuleInfo> shaders;
    uint32_t maxRayRecursion = 1;
    
    // Push constants
    uint32_t pushConstantSize = 0;
    
    // Descriptor layouts will be managed internally
};

// ============================================================================
// Acceleration Structure Handle
// ============================================================================

struct AccelStructHandle {
    VkAccelerationStructureKHR accel = VK_NULL_HANDLE;
    BufferHandle buffer;    // Backing buffer (AS data)
    BufferHandle vertexBuffer;
    BufferHandle normalBuffer;
    BufferHandle uvBuffer;
    BufferHandle indexBuffer;
    BufferHandle materialIndexBuffer;
    // Per-vertex pointiness block; like the others, an ALIAS view into the single combined
    // geometry buffer (never a separate allocation — cleanup must not destroy it twice).
    BufferHandle pointinessBuffer;
    // Per-vertex named-attribute block; same deal — an ALIAS into the combined buffer.
    BufferHandle attribBuffer;
    // Per-vertex hydrology block; ALIAS into the combined geometry buffer.
    BufferHandle waterBuffer;
    VkDeviceAddress deviceAddress = 0;

    // OWNERSHIP INVARIANT: when true, vertexBuffer and all attribute BufferHandles are
    // BORROWED aliases and cleanup must NOT destroy/free them. This covers both
    // device-resident CC output and GPU hair's shared m_hairAabbBuffer.
    //
    // Regression signature if this rule is broken:
    // timeline Play -> Pause works once, the second Pause/Play closes the app, and the
    // stack ends in nvoglv64.dll -> VulkanDevice::destroyBuffer/vkFreeMemory from
    // rebuildAccelerationStructure(). See docs/VULKAN_HAIR_PAUSE_DOUBLE_FREE_POSTMORTEM.md.
    bool externalGeometry = false;

    // Skinning
    bool hasSkinning = false;
    bool allowUpdate = false;
    // MODE_UPDATE must reproduce the geometry flags from the original BLAS build
    // exactly (notably VK_GEOMETRY_OPAQUE_BIT_KHR).
    VkGeometryFlagsKHR geometryFlags = 0;
    // ...and the BUILD flags too. A compacted BLAS was built with
    // ALLOW_COMPACTION; an update that omits it is invalid usage. 0 = not
    // recorded (paths that never compact), callers then use their defaults.
    VkBuildAccelerationStructureFlagsKHR buildFlags = 0;
    uint32_t vertexCount = 0;
    uint32_t indexCount = 0;
    // AABB BLAS only: how many AABBs this AS was built/sized for. A refit is legal only
    // while the count is unchanged (see refitHairAABB_BLAS).
    uint32_t aabbCount = 0;
    // Consecutive MODE_UPDATE refits since the last full build. A refit keeps the original
    // BVH topology, so after enough deformation the tree degenerates — we force a
    // periodic in-place rebuild to reset it.
    uint32_t refitCount = 0;
    std::shared_ptr<ShapeBinding> shapeBinding;
    BufferHandle baseVertexBuffer;
    BufferHandle baseNormalBuffer;
    BufferHandle boneIndexBuffer;
    BufferHandle boneWeightBuffer;

    // Persistent skinning resources — reused every frame to avoid per-frame alloc/free
    BufferHandle persistentBoneMatsBuffer; // GPU bone matrix buffer, grown as needed
    uint64_t    persistentBoneMatsBufSize = 0; // current allocated size in bytes
    VkDescriptorSet skinningDescSet = VK_NULL_HANDLE; // cached desc set (updated in-place)
    BufferHandle skinScratchBuffer;  // Cached BLAS update scratch buffer (avoids alloc/free per frame)
};

// ============================================================================
// Image Handle
// ============================================================================

struct ImageHandle {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    uint32_t width = 0, height = 0;
    uint32_t mipLevels = 1;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t arrayLayer = 0;   // layer inside `image` (shared 2D-array page) - view is a 2D view of this layer
    bool sharedImage = false;  // image+memory are owned by a texture page, not by this handle
};

// ============================================================================
// VRAM accounting
// ============================================================================
// What the app itself holds, per VkDevice and per purpose. The driver's
// VK_EXT_memory_budget number is process-wide and says nothing about WHO holds
// the bytes; with two devices on one card that is exactly the question.
// Allocations made outside VulkanDevice (sim compute, exposure meter) are not
// tracked -- a consumer sees them as usage minus the sum of these reports.
// (VramCategory is declared above BufferCreateInfo, which carries it.)
const char* vramCategoryName(VramCategory category);

// Tags every allocation made on this thread while in scope. Nesting restores
// the outer tag. Untagged buffers are Other; untagged mip-chain images are
// Texture and plain 2D images RenderTarget (see createImage2D*).
class VramCategoryScope {
public:
    explicit VramCategoryScope(VramCategory category);
    ~VramCategoryScope();
    VramCategoryScope(const VramCategoryScope&) = delete;
    VramCategoryScope& operator=(const VramCategoryScope&) = delete;
    static VramCategory current();
private:
    VramCategory m_previous;
};

struct VramCategoryUsage {
    uint64_t deviceLocalBytes = 0;
    uint64_t hostBytes = 0;
    uint32_t allocations = 0;
};

struct VramAllocationReport {
    VramCategoryUsage categories[static_cast<size_t>(VramCategory::Count)];
    uint64_t deviceLocalBytes = 0;
    uint64_t hostBytes = 0;
    uint32_t allocations = 0;
};

// Compaction copies a finished BLAS into an allocation sized to what the
// build actually used. PREFER_FAST_TRACE builds are allocated for the worst
// case; the difference is pure residency.
struct BlasCompactionStats {
    bool enabled = true;
    bool supported = false;
    uint64_t compacted = 0;
    // Skinned BLAS are periodically rebuilt IN PLACE (MODE_BUILD), which needs
    // the build-size allocation, so they are not compacted. Refit-only
    // (ALLOW_UPDATE) BLAS are: an update never grows the structure.
    uint64_t skippedSkinned = 0;
    uint64_t failures = 0;          // compaction failed; the original stays in use
    uint64_t bytesBefore = 0;       // of the compacted ones only
    uint64_t bytesAfter = 0;
};

// ============================================================================
// Main Low-Level Vulkan Device
// ============================================================================

class VulkanDevice {
public:
    VulkanDevice();
    ~VulkanDevice();

    // ── VRAM accounting (see VramCategory) ──
    VramAllocationReport vramAllocationReport() const;
    int bufferDeviceLocal(const BufferHandle& buffer) const;
    // Call right after a successful vkAllocateMemory on this device.
    void noteMemoryAllocated(VkDeviceMemory memory, uint64_t bytes, uint32_t memoryTypeIndex,
                             VramCategory category);
    // The ONLY way this device frees memory: untracks, then vkFreeMemory.
    void freeTrackedMemory(VkDeviceMemory memory);

    // ── BLAS compaction ──
    // Process-wide: a device recreated after a TDR or memory pressure keeps
    // the choice. Takes effect for BLAS built from now on.
    static void setBlasCompactionEnabled(bool enabled);
    static bool blasCompactionEnabled();
    BlasCompactionStats blasCompactionStats() const;
    // Bytes the BLAS storage occupies NOW (after any compaction).
    uint64_t blasResidentBytes(uint32_t index) const {
        return index < m_blasList.size() ? m_blasList[index].buffer.size : 0;
    }
    bool initializeExposureMeter(const std::vector<uint32_t>& code) { return m_exposureMeter.initialize(m_device, m_physicalDevice, code); }
    
    // Non-copyable
    VulkanDevice(const VulkanDevice&) = delete;
    VulkanDevice& operator=(const VulkanDevice&) = delete;

    // ========================================================================
    // Initialization
    // ========================================================================
    
    /**
     * @brief Initialize Vulkan with optional ray tracing
     * @param preferHardwareRT Try to use hardware RT if available
     * @param validationLayers Enable Vulkan validation (debug builds)
     * @return true if successful
     */
    bool initialize(bool preferHardwareRT = true, bool validationLayers = false);
    
    /**
     * @brief Clean up all Vulkan resources
     */
    void shutdown();
    
    /**
     * @brief Check if device is initialized
     */
    bool isInitialized() const { return m_device != VK_NULL_HANDLE; }
    
    /**
     * @brief Get detected GPU capabilities
     */
    const GPUCapabilities& getCapabilities() const { return m_capabilities; }
    bool fsrImageFeaturesEnabled() const {
        return m_fsrImageFeatures;
    }
    
    /**
     * @brief Check if hardware ray tracing is available
     */
    bool hasHardwareRT() const { 
        return m_capabilities.rtMode == RayTracingMode::HARDWARE_KHR ||
               m_capabilities.rtMode == RayTracingMode::HARDWARE_NV;
    }

    bool isRTReady() const { return m_rtPipelineReady; }
    bool hasTLAS() const { return m_tlas.accel != VK_NULL_HANDLE; }

    // ── Motion AOV support (RT_REALTIME_DENOISE_UPSCALE_PLAN.md B2) ─────────
    // Every TLAS build keeps the instance array of the PREVIOUS build, so raygen
    // can move a hit point from this build's transform to the previous one.
    // serial: ++ per build. prevValid: the previous array has the same instance
    // order (same count, same build path) and was captured.
    uint64_t motionInstanceSerial() const { return m_motionInstanceSerial; }
    bool motionPrevInstancesValid() const { return m_motionPrevValid; }
    uint64_t motionActiveInstancesAddress() const { return m_motionActiveInstances; }
    uint64_t motionPrevInstancesAddress() const { return m_motionPrevInstances.deviceAddress; }
    uint32_t motionInstanceCount() const { return m_motionLastCount; }
    // Needed by ray-query consumers that bind the TLAS into their own descriptor
    // set. Returned as a VALUE that the caller must re-check every dispatch: a
    // rebuild produces a NEW handle, and a descriptor still pointing at the old
    // one does not fail -- it traces a destroyed structure.
    VkAccelerationStructureKHR getTLASHandle() const { return m_tlas.accel; }
    uint32_t tlasInstanceCount() const { return m_tlasInstanceCount; }
    std::shared_ptr<AcousticGpuPass> acousticPass;
    std::shared_ptr<AcousticSurfacePass> acousticSurfacePass;
    VkImageView acousticSurfacePosition = VK_NULL_HANDLE;
    VkImageView acousticSurfaceNormal = VK_NULL_HANDLE;
    void recordAcousticSurface(VkCommandBuffer cmd, unsigned slot, unsigned width,
        unsigned height, VkImageView output);
    bool submitAcousticOnly(uint32_t slot);
    bool frameSlotHasImage(uint32_t slot) const {
        return slot < kFrameSlotCount && !m_frameSlots[slot].acousticOnly;
    }
    
    // ========================================================================
    // Buffer Operations
    // ========================================================================
    
    // Triangle BLAS over buffers that already live on this device. Borrowing
    // the raster allocation instead of re-uploading is what keeps the AS bill
    // honest. `indices` is OPTIONAL and must be passed whenever the raster mesh
    // carries one: the welded upload path stores unique vertices, so building
    // from `vertices` alone traces vertices 0-1-2, 3-4-5 ... in storage order --
    // geometry that does not exist. Pass an empty handle / indexCount 0 only
    // for genuinely de-indexed flat SoA (one vertex per triangle corner).
    // `allowUpdate` is for geometry whose POSITIONS are rewritten in place on
    // the device (GPU skinning writes into the very buffer this BLAS borrows).
    // Without it the AS is frozen at the pose of the frame it was built in and
    // nothing says so -- the mesh animates in the raster image while its BLAS
    // keeps casting the first frame's silhouette. It costs a slightly slower
    // BVH, so it is opt-in per mesh rather than a blanket flag.
    uint32_t createTriangleBLAS_Device(const BufferHandle& vertices, uint32_t vertexCount,
                                       uint32_t vertexStride, const BufferHandle& indices,
                                       uint32_t indexCount, uint64_t* outAsBytes,
                                       bool allowUpdate = false,
                                       uint64_t buildBudget = UINT64_MAX);
    // Records a refit of a BLAS created with allowUpdate over vertex data the
    // DEVICE has already rewritten -- no CPU upload, unlike updateBLAS(), which
    // takes CPU pointers and would push a base pose over the skinned result.
    //
    // RECORDS into the caller's command buffer rather than submitting its own:
    // a skinned scene refits every frame, and one submit-plus-fence per BLAS is
    // a CPU stall per mesh per frame. dispatchSkinning() on the RT render path
    // has always folded its refit into the skinning command buffer for exactly
    // this reason. Returns false if the BLAS was not built updatable, which is
    // a programming error, not a transient condition.
    bool recordTriangleBLASRefit(VkCommandBuffer cmd, uint32_t blasIndex);
    void destroyOwnedBLASRange(uint32_t first, uint32_t count);
    BufferHandle createBuffer(const BufferCreateInfo& info);
    void destroyBuffer(BufferHandle& buffer);

    /**
     * @brief Create a buffer whose backing VkDeviceMemory is exportable to CUDA.
     *
     * Uses VK_KHR_external_memory_win32 (Opaque Win32 handle) on Windows.
     * The returned HANDLE is owned by the caller when useKmt=false; when passed
     * to cudaImportExternalMemory with cudaExternalMemoryHandleTypeOpaqueWin32,
     * CUDA takes ownership and the caller must NOT CloseHandle it.
     *
     * outAllocationSize returns the VkDeviceMemory size needed for CUDA import.
     * Returns a zero BufferHandle on failure (extension missing, alloc failure).
     */
    BufferHandle createExportableBuffer(const BufferCreateInfo& info,
                                        void** outWin32Handle,
                                        uint64_t* outAllocationSize);
    
    void* mapBuffer(const BufferHandle& buffer);
    void unmapBuffer(const BufferHandle& buffer);
    
    void uploadBuffer(const BufferHandle& dst, const void* data, uint64_t size, uint64_t offset = 0);
    void downloadBuffer(const BufferHandle& src, void* data, uint64_t size, uint64_t offset = 0);
    
    // ========================================================================
    // Acceleration Structures (Ray Tracing)
    // ========================================================================
    
    /**
     * @brief Build bottom-level acceleration structure (geometry)
     */
    uint32_t createBLAS(const BLASCreateInfo& info);

    /**
     * @brief Begin batched BLAS build mode.
     * All subsequent createBLAS calls record into a single command buffer.
     * Call endBatchedBLASBuild() to submit all builds at once.
     */
    void beginBatchedBLASBuild();

    /**
     * @brief End batched mode and submit all pending BLAS builds in one GPU submission.
     */
    void endBatchedBLASBuild();

    /**
     * @brief Build AABB bottom-level acceleration structure (procedural volumes)
     * @param aabbMin World-space AABB minimum [x,y,z]
     * @param aabbMax World-space AABB maximum [x,y,z]
     * @return BLAS index, or UINT32_MAX on failure
     */
    uint32_t createAABB_BLAS(const float aabbMin[3], const float aabbMax[3]);

    /**
     * @brief Build multi-AABB BLAS for hair geometry (one AABB per segment).
     * @param aabbs Array of per-segment bounding boxes (world space)
     * @return BLAS index, or UINT32_MAX on failure
     */
    uint32_t createHairAABB_BLAS(const std::vector<VkAabbPositionsKHR>& aabbs);

    // In-place hair BLAS refresh: re-upload the AABBs into the existing (host-visible)
    // buffer and rebuild/refit the SAME acceleration structure handle. No destroy, no
    // create, no vkDeviceWaitIdle — which is the whole point, because hair topology is
    // constant while a groom animates or is brushed, and the old path tore the BLAS down
    // and rebuilt it from scratch every time.
    // Returns false when the BLAS index is invalid, the AS was not built with
    // ALLOW_UPDATE, or the AABB count no longer matches — caller must fall back to a
    // full createHairAABB_BLAS.
    bool refitHairAABB_BLAS(uint32_t blasIndex, const std::vector<VkAabbPositionsKHR>& aabbs);

    // Foam point-sphere AABB BLAS (combined, one per foam cloud). The AS + AABB
    // buffer are sized for `poolCapacity` (the group's full instance pool) but only
    // the supplied `aabbs` (LIVE spheres, compact) are built — so each frame rebuilds
    // just the live foam, matching the OptiX compact sphere GAS, while leaving room
    // for the live count to grow up to poolCapacity without a structural rebuild.
    uint32_t createFoamSphereBLAS(const std::vector<VkAabbPositionsKHR>& aabbs, uint32_t poolCapacity);
    bool     updateFoamSphereBLAS(uint32_t blasIndex, const std::vector<VkAabbPositionsKHR>& aabbs);
    // Upload the combined foam sphere SSBO (FoamSphereGPU[count], 32 bytes each)
    // to binding 18.
    bool     updateFoamSphereBuffer(const void* data,
                                    uint32_t count,
                                    uint32_t capacity = 0);

    /**
     * @brief Upload hair segment and material GPU buffers.
     * Called by uploadHairStrands / uploadHairMaterials, also updates descriptors.
     */
    void updateHairSegmentBuffer(const std::vector<HairSegmentGPU>& segments);
    void updateHairMaterialBuffer(const std::vector<HairGpuMaterial>& materials);

    /// Returns the SBT hit-region offset for hair instances.
    /// 1 if no volume shaders loaded, 2 if volume shaders present.
    uint32_t getHairSbtOffset() const { return m_hasVolumeShaders ? 2u : 1u; }
    uint32_t getVolumeRoutedSbtOffset(uint32_t mask, uint32_t original) const;

    /// Returns the SBT hit-region offset for foam point-sphere instances.
    /// Hit region order: triangle(0), [volume], [hair], [sphere] — sphere is
    /// before the optional appended SurfaceSDF group; its existing offset stays stable.
    uint32_t getSphereSbtOffset() const {
        return 1u + (m_hasVolumeShaders ? 1u : 0u) + (m_hasHairShaders ? 1u : 0u);
    }
    bool hasSphereShaders() const { return m_hasSphereShaders; }
    // Before the lazy RT pipeline exists, defer point-sphere groups instead of
    // building their million-entry triangle fallback. Once pipeline creation
    // has resolved optional shader availability, this returns the real choice.
    bool shouldUseProceduralSpherePath() const {
        return m_rtPipeline == VK_NULL_HANDLE || m_hasSphereShaders;
    }
    
    const BufferHandle& getHairMaterialBuffer() const { return m_hairMaterialBuffer; }

    /**
     * @brief Build top-level acceleration structure (instances)
     */
    // When externalCmd is given, the acceleration-structure BUILD is recorded into it and
    // NOT submitted (the caller owns the submit — used by the hair ping-pong prepass so the
    // TLAS rebuild rides the trace command buffer). All host-side work (instance upload, AS
    // create, scratch, descriptor update) still happens inline. externalCmd=NULL keeps the
    // original self-contained behaviour.
    void createTLAS(const TLASCreateInfo& info, VkCommandBuffer externalCmd = VK_NULL_HANDLE);
    bool createInstancePreparePipeline(const std::vector<uint32_t>& computeSPV);
    void destroyInstancePreparePipeline();
    bool instancePrepareReady() const { return m_instancePreparePipeline != VK_NULL_HANDLE; }
    bool recordGpuTLASUpdate(VkCommandBuffer cmd, uint32_t frameSlot,
                             const std::vector<GpuTLASInstanceSource>& sources);
    bool createGpuTLAS(const std::vector<GpuTLASInstanceSource>& sources);
    // True when createTLAS(instanceCount, allowUpdate=true) would take its in-place
    // MODE_UPDATE branch. When false it takes the destroy + recreate branch instead, which
    // also rewrites RT descriptor binding 1 — both are ILLEGAL to do while recording into a
    // command buffer that (or whose sibling frame slot) still references the old TLAS.
    // Callers that record a TLAS build into an EXTERNAL cmd buffer (the hair ping-pong
    // prepass) MUST check this first and fall back to an out-of-band rebuild.
    bool canUpdateTLAS(uint32_t instanceCount) const {
        return m_tlas.accel != VK_NULL_HANDLE && m_tlasSupportsUpdate
            && instanceCount == m_tlasInstanceCount;
    }
    // Records an in-place MODE_BUILD of the CURRENT TLAS from the instance
    // array it was last built from (CPU or GPU path), into `cmd`. For BLASes
    // rebuilt inside the trace command buffer (Water V4 RT surface): a TLAS
    // caches its BLASes' bounds, so a BLAS that moved is culled until the TLAS
    // is rebuilt too. Same object, same address: descriptors stay valid.
    // False (nothing recorded) when there is no updatable TLAS to rebuild.
    bool recordTLASRebuildInPlace(VkCommandBuffer cmd);

    // GPU hair path: build the hair BLAS directly from a device-resident AABB buffer that
    // the compute shader fills (no host AABB array, no upload). Registers and returns the
    // BLAS index, or UINT32_MAX. allowUpdate is set so recordHairBlasRefit can refit it.
    uint32_t createHairAABB_BLAS_Device(const BufferHandle& aabbBuffer, uint32_t aabbCount);
    // GPU hair path: refit the hair BLAS in place, recording into `cmd`. The AABBs already
    // live in the BLAS's geometry buffer (compute wrote them this frame) — no upload. Same
    // periodic MODE_BUILD reset as refitHairAABB_BLAS.
    // forceFullBuild: MODE_BUILD every frame instead of the periodic-reset refit cadence —
    // required for dynamic (Verlet) hair, whose chaotic per-frame motion degenerates a
    // refit-only BVH into a pathological traversal cost.
    bool recordHairBlasRefit(VkCommandBuffer cmd, uint32_t blasIndex, bool forceFullBuild = false);

    // ── GPU hair expansion (hair_expand.comp) — public API ────────────────────
    bool hairExpandReady() const {
        return m_hairExpandPipeline != VK_NULL_HANDLE && m_hairExpandPipelineLayout != VK_NULL_HANDLE
            && m_hairExpandDescLayout != VK_NULL_HANDLE && m_hairExpandDescPool != VK_NULL_HANDLE;
    }
    // Push-constant block for hair_expand.comp — MUST match the shader's `PC` layout
    // (mat4 first, then the scalars in declaration order).
    struct HairExpandPush {
        float    transform[16];  // groom.transform, column-major (GLSL mat4)
        uint32_t guideOffset;
        uint32_t guideCount;
        uint32_t childrenPerGuide;
        uint32_t pointsPerStrand;
        uint32_t Kmax;
        uint32_t useBSpline;
        uint32_t groomIndex;
        uint32_t segmentBase;
        float    avgScale;
        float    childRadius;
        float    clumpiness;
        float    frizz;
        uint32_t childBaseSeed;
        uint32_t guideColorOffset;
    };
    bool createHairExpandPipeline(const std::vector<uint32_t>& computeSPV);
    void destroyHairExpandPipeline();
    // (Re)size guide + segment + AABB buffers for a worst-case segment count and upload the
    // guide points. Returns false if any allocation failed (caller falls back to CPU path).
    bool prepareHairExpandBuffers(const std::vector<float>& guidePointsXYZR,
                                  uint32_t worstCaseSegmentCount,
                                  const std::vector<uint32_t>& guideCoatColors = {});
    // Record the compute dispatches into `cmd` (one per groom). Does not submit.
    void recordHairExpand(VkCommandBuffer cmd, const std::vector<HairExpandPush>& dispatches);
    // Accessors the adapter needs to build the hair BLAS from the compute output.
    const BufferHandle& hairAabbBuffer() const { return m_hairAabbBuffer; }
    // Point-index base of the guide region written by the LAST prepareHairExpandBuffers.
    // The guide buffer is double-buffered (two regions in one allocation) so the CPU can
    // upload frame N+1's guides while the GPU still reads frame N's — callers must add this
    // to each dispatch's guideOffset. See prepareHairExpandBuffers.
    uint32_t hairGuideBasePoints() const { return m_hairGuideBasePoints; }
    uint32_t hairGuideColorBase() const { return m_hairGuideColorBase; }
    
    /**
     * @brief Update existing BLAS (for animation)
     */
    bool updateBLAS(uint32_t blasIndex, const float* newVertices, const float* newNormals = nullptr);

    // Uploads ONE vertex range into a BLAS's geometry buffers without refitting.
    // `positions` / `normals` address the FULL vertex arrays; [firstVertex,
    // firstVertex + vertexCount) is what travels. Split out of updateBLAS so an
    // interactive refit can carry only the vertices that moved and then refit
    // once via updateBLAS(idx, nullptr, nullptr) -- a full-buffer upload per
    // sculpt dab was 2 x 24 MB of blocking staging traffic on a 2M-vertex mesh.
    bool uploadBLASVertexRange(uint32_t blasIndex,
                               const float* positions,
                               const float* normals,
                               uint32_t firstVertex,
                               uint32_t vertexCount);
    
    /**
     * @brief Rebuild TLAS with new transforms
     */
    void updateTLAS(const std::vector<TLASInstance>& instances);
    
    // ========================================================================
    // Pipeline Management
    // ========================================================================
    
    /**
     * @brief Create ray tracing or compute pipeline
     */
    uint32_t createPipeline(const PipelineCreateInfo& info);
    
    // ========================================================================
    // Ray tracing pipeline build (VulkanRTPipelineBuild.cpp)
    // ========================================================================
    // ★★★ The driver compile of the RT pipeline takes MINUTES on the first use
    // after a shader change (volume_closesthit alone is ~4800 lines). It used to
    // run synchronously on the render thread, so switching to Rendered froze the
    // app with no indication why (reported 2026-10-05). Now:
    //   requestRTPipelineBuild()  render thread: starts a worker, returns at once
    //   pollRTPipelineBuild()     render thread: installs a finished build (SBT)
    // The worker compiles through a VkDeferredOperationKHR joined from several
    // threads, against a VkPipelineCache persisted on disk.
    // An empty vector means "stage not present" (all optional except the first three).
    struct RTPipelineShaderSet {
        std::vector<std::uint32_t> raygen, miss, closestHit, anyHit;
        std::vector<std::uint32_t> volumeClosestHit, volumeIntersection;
        std::vector<std::uint32_t> volumeSurfaceClosestHit;
        std::vector<std::uint32_t> hairClosestHit, hairIntersection, hairAnyHit;
        std::vector<std::uint32_t> shadowMiss;
        // The sphere hit group reuses closestHit (gl_HitKindEXT tells them apart).
        std::vector<std::uint32_t> sphereIntersection;
        std::vector<std::uint32_t> photonRaygen;
        // Required: hit and miss stages call it (cloud_callable.rcall).
        std::vector<std::uint32_t> cloudCallable;
    };
    // Ready     - the installed pipeline was built from these exact shaders; nothing started.
    // Compiling - a worker is compiling them (started now or earlier).
    // Failed    - these exact shaders already failed; not retried until they change.
    Backend::RTPipelineStatus::State requestRTPipelineBuild(RTPipelineShaderSet shaders);
    // Installs a finished build. block=true waits for the worker (offline renders
    // that have no viewport to keep alive). Returns true exactly when this call
    // installed a new pipeline.
    bool pollRTPipelineBuild(bool block);
    Backend::RTPipelineStatus getRTPipelineStatus() const;

    // ========================================================================
    // Photon caustic pass (Faz 2 / Dilim 1)
    // ========================================================================
    // Header of the photon hash-grid SSBO (binding 19). Mirrors the GLSL
    // PhotonGridHeader in shaders/photon_grid.glsl byte-for-byte (std430).
    struct PhotonGridHeader {
        float originCell[4];   // xyz grid world origin, w = cell size
        float emitCenter[4];   // xyz emission target centre, w = target radius
        uint32_t tableSize;
        uint32_t photonCount;
        uint32_t frameSeed;
        uint32_t debugMode;
        uint32_t lightIndex;
        uint32_t lightCountReal;
        float energyScale;
        float debugExposure;
    };
    static_assert(sizeof(PhotonGridHeader) == 64, "PhotonGridHeader must match shaders/photon_grid.glsl (64 bytes)");

    bool hasPhotonPipeline() const { return m_hasPhotonRaygen; }
    /// Schedules the photon pass for THIS frame's camera trace: writes the grid
    /// header now and arms a pending flag; the clear + photon trace commands are
    /// recorded at the START of the camera trace command buffer by
    /// recordPhotonPass(). A separate synchronous submit raced the async
    /// ping-pong camera reads — the next frame's grid clear ran while the
    /// previous frame's camera rays were still reading, so the grid appeared
    /// mostly empty with occasional flashes.
    /// clearGrid: pass true ONLY on the first frame after an accumulation reset.
    /// The grid ACCUMULATES photons across frames (progressive photon mapping) —
    /// clearing every frame left each cell with only a handful of photons per
    /// frame, i.e. huge Monte-Carlo variance (flickering blocks that fade in the
    /// image accumulation). Readers normalize by frameSeed+1.
    /// volHeader: header for the VOLUME grid (binding 20, Faz 2V) — debugMode
    /// 0 disables the deposit entirely, energyScale carries σs.
    void schedulePhotonPass(const PhotonGridHeader& header, const PhotonGridHeader& volHeader, bool clearGrid);
    /// Records clear + photon trace + barriers into the given command buffer if
    /// a pass is pending. Called by submitTraceTonemapAsync / traceRaysAndReadback
    /// before their camera trace section. Pushes a copy of the camera push
    /// constants with lightCount = 0 so closesthit skips NEE per photon bounce.
    void recordPhotonPass(VkCommandBuffer cmd);
    /// Host-writes debugMode = 0 into the grid header so raygen stops adding the
    /// (stale) photon-grid caustic when the user turns caustics off mid-session —
    /// the header otherwise keeps its last mode and the gather would keep firing.
    void disablePhotonGrid();

    /**
     * @brief Bind RT descriptors (output image + TLAS)
     */
    void bindRTDescriptors(const ImageHandle& outputImage,
                           const ImageHandle* denoiserColorImage = nullptr,
                           const ImageHandle* denoiserAlbedoImage = nullptr,
                           const ImageHandle* denoiserNormalImage = nullptr,
                           const ImageHandle* varianceImage = nullptr,
                           const ImageHandle* denoiserPositionImage = nullptr,
                           const ImageHandle* pathStatsImage = nullptr,
                           const ImageHandle* volumeTemporalColor0 = nullptr,
                           const ImageHandle* volumeTemporalColor1 = nullptr,
                           const ImageHandle* volumeTemporalMetadata0 = nullptr,
                           const ImageHandle* volumeTemporalMetadata1 = nullptr,
                           const BufferHandle* volumeInstrumentation = nullptr,
                           const ImageHandle* motionImage = nullptr,
                           const ImageHandle* motionHistory0 = nullptr,
                           const ImageHandle* motionHistory1 = nullptr);
    void updateRTTextureDescriptor(uint32_t slot, const ImageHandle& image);
    void clearImage(const ImageHandle& image, float r, float g, float b, float a);

    /** @brief Clear multiple images in a single command buffer submission (batched). */
    struct ImageClearRequest { const ImageHandle* image; float r, g, b, a; };
    // wait = false leaves the clear in flight; later work on the same queue still sees it.
    void clearImages(const std::vector<ImageClearRequest>& requests, bool wait = true);
    
    /**
     * @brief Bind pipeline for execution
     */
    void bindPipeline(uint32_t pipelineIndex);
    
    // ========================================================================
    // Command Execution
    // ========================================================================
    
    /**
     * @brief Begin recording commands
     */
    VkCommandBuffer beginSingleTimeCommands();
    
    /**
     * @brief End recording and submit commands  
     */
    bool endSingleTimeCommands(VkCommandBuffer cmdBuf);

    /**
     * @brief Submit without waiting. The command buffer and its fence are
     * freed by a later call once the fence signalled (or by waitIdle/shutdown).
     * Only for work that orders itself with barriers against the single queue
     * (GPU wet paint publish, 2026-11-18): nothing here waits for it.
     */
    bool endSingleTimeCommandsAsync(VkCommandBuffer cmdBuf,
                                    const BufferHandle& stagingToDestroy = BufferHandle{});
    void reclaimAsyncCommands(bool wait);

    /**
     * @brief Dispatch compute shader
     */
    void dispatchCompute(uint32_t groupsX, uint32_t groupsY, uint32_t groupsZ);
    
    /**
     * @brief Trace rays (ray tracing pipeline)
     */
    void traceRays(uint32_t width, uint32_t height, uint32_t depth = 1);
    bool setRayGpuTiming(bool enabled, std::string& error);
    RayGpuTimingSnapshot rayGpuTimingStats();
    bool rayGpuTimingEnabled() const {
        return m_rayGpuTiming && m_rayGpuTiming->enabled();
    }
    uint32_t beginRayGpuTiming(VkCommandBuffer command, uint32_t width, uint32_t height);
    void endRayGpuTiming(VkCommandBuffer command, uint32_t token);
    // Trace rays + image→buffer copy in a single command buffer (1 GPU sync instead of 4)
    bool traceRaysAndReadback(uint32_t width, uint32_t height, const ImageHandle& outputImage,
                              const BufferHandle& stagingBuffer,
                              const std::function<void(VkCommandBuffer)>& afterTrace = {});
    
    /**
     * @brief Set push constants
     */
    void setPushConstants(const void* data, uint32_t size);
    
    /**
     * @brief Bind a storage image to a pipeline's descriptor set
     */
    void bindStorageImage(uint32_t pipelineIndex, uint32_t bindingIndex, const ImageHandle& image);

    // Update a single combined image sampler entry in the RT descriptor set (binding 6)
  
    
    // ========================================================================
    // Image/Texture Support
    // ========================================================================
    
    ImageHandle createImage2D(uint32_t width, uint32_t height, VkFormat format,
                              VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              VkImageAspectFlags aspectMask = VK_IMAGE_ASPECT_COLOR_BIT);
    // Creates image with full mip chain; pre-transitions all levels to TRANSFER_DST_OPTIMAL.
    // Caller must fill mip 0 then call generateMipmaps to produce and finalize the chain.
    ImageHandle createImage2DWithMips(uint32_t width, uint32_t height, uint32_t mipLevels, VkFormat format,
                                      VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                                                VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                                                VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    // Records blit-based mip generation into cmd. Assumes mip 0 is in TRANSFER_DST_OPTIMAL.
    // All mip levels are transitioned to SHADER_READ_ONLY_OPTIMAL on completion.
    void generateMipmaps(VkCommandBuffer cmd, VkImage image, uint32_t width, uint32_t height, uint32_t mipLevels,
                       uint32_t baseArrayLayer = 0);
    void destroyImage(ImageHandle& image);

    void copyImageToBuffer(const ImageHandle& src, const BufferHandle& dst);
    // Batched variant — issues N image-to-buffer copies in a single command
    // buffer with one fence wait. Replaces the N×submit+wait pattern (3× for
    // the denoiser AOV path), removing per-copy submit/wait overhead which is
    // the dominant cost on the OIDN frame path.
    void copyImagesToBuffersBatched(const ImageHandle* srcs, const BufferHandle* dsts, size_t count);

    // Async batched variant for the denoiser path. Records into a persistent
    // command buffer + signals a persistent fence. Does NOT wait — the caller
    // calls waitDenoiserCopy() the *next* frame, by which time the fence is
    // already signaled at steady state. This is the fence-deferred copy that
    // replaces the per-frame submit+wait stall (~18 ms at 720p aux=1) with a
    // near-zero wait, while CUDA OIDN work overlaps with the next frame's RT.
    bool submitDenoiserCopyAsync(const ImageHandle* srcs, const BufferHandle* dsts, size_t count);
    // Wait for the previously-submitted async denoiser copy. Returns false if
    // there has been no submit yet (first call) or if the wait failed.
    bool waitDenoiserCopy(uint64_t timeoutNs = UINT64_MAX);
    bool hasDenoiserCopyEverSubmitted() const { return m_denoiserCopySlot.everSubmitted; }
    // Force a drain — used by resize/destroy paths before tearing down staging
    // buffers or the cmd pool. Safe to call when nothing is in flight.
    void drainDenoiserCopy();

    void copyBufferToImage(const BufferHandle& src, const ImageHandle& dst, uint32_t baseArrayLayer = 0);
    // Copies a sub-rectangle from `src` into the existing `dst` VkImage. Used
    // by the paint pipeline so that a brush-sized dab does not need a full
    // image stage+copy. Image must already be in VK_IMAGE_LAYOUT_GENERAL.
    void copyBufferToImageRegion(const BufferHandle& src, const ImageHandle& dst,
                                 int32_t offsetX, int32_t offsetY,
                                 uint32_t regionW, uint32_t regionH, uint32_t baseArrayLayer = 0);
    void recordCopyBufferToImage(VkCommandBuffer cmd, const BufferHandle& src, const ImageHandle& dst, uint32_t baseArrayLayer = 0);
    // Like recordCopyBufferToImage but assumes the image is in TRANSFER_DST_OPTIMAL (used for mip uploads).
    void recordCopyBufferToImageDst(VkCommandBuffer cmd, const BufferHandle& src, const ImageHandle& dst, uint32_t baseArrayLayer = 0);

    void transitionImageLayout(VkCommandBuffer cmd, VkImage image,
                               VkImageLayout oldLayout, VkImageLayout newLayout,
                               uint32_t baseArrayLayer = 0);
    
    // ========================================================================
    // Synchronization
    // ========================================================================
    
    void waitIdle();
    void submitAndWait();
    
    // ========================================================================
    // Accessors
    // ========================================================================
    
    VkDevice getDevice() const { return m_device; }
    VkPhysicalDevice getPhysicalDevice() const { return m_physicalDevice; }
    // Device-local heap usage and budget as the DRIVER sees it. heapUsage is
    // per PROCESS, not per VkDevice: with a dedicated viewport device and a
    // render device on the same GPU both report the same total. Returns false
    // (and zeros) when VK_EXT_memory_budget is not enabled -- a zero here is
    // "not measured", never "nothing allocated".
    bool queryDeviceLocalMemory(uint64_t& usageBytes, uint64_t& budgetBytes) const;
    VkInstance getInstance() const { return m_instance; }
    VkQueue getComputeQueue() const { return m_computeQueue; }
    uint32_t getComputeQueueFamily() const { return m_computeQueueFamily; }
    uint32_t shadowTransferFamily() const { return m_shadowTransferFamily; }
    bool supportsGraphicsQueue() const { return m_queueSupportsGraphics; }

    // ★★★ THE SIMULATION COMPUTE CONTEXT IS A SINGLE GLOBAL, AND THIS PROCESS
    // RUNS TWO DEVICES. `createLogicalDevice` publishes every new device into
    // g_vulkan_sim_compute_ctx, and `cleanup` CLEARS it when the dying device
    // owned it. Nothing re-published the survivor, so one Rendered -> Material
    // round trip left the simulation with NO Vulkan compute context at all —
    // measured 2026-09-04 as `render.volume_tables` reporting
    // sim_device_is_this_backends == false on BOTH rows, which is not a
    // reachable state for a single-owner global.
    //
    // These two make the ownership handover explicit instead of accidental:
    // publish claims the context for this device, and adoptSimComputeContext-
    // IfOrphaned is what a surviving device calls when the owner dies.
    void publishAsSimComputeContext();
    static void adoptSimComputeContextIfOrphaned();
    // SSBO Update helpers
    // Uploads the SPLIT material arrays: core -> binding 2, ext -> binding 24.
    // Sizes are in bytes; count is the material count (same for both arrays).
    void updateMaterialBuffer(const void* coreData, uint64_t coreSize,
                              const void* extData, uint64_t extSize, uint32_t count);
    void updateLightBuffer(const void* data, uint64_t size, uint32_t count);
    void updateWorldBuffer(const void* data, uint64_t size, uint32_t count);
    void updateVolumeBuffer(const void* data, uint64_t size, uint32_t count);
    void updateTerrainLayerBuffer(const void* data, uint64_t size, uint32_t count);
    void updateMatProgramBuffer(const void* data, uint64_t size);  // Faz 2b material-program SSBO (binding 23)
    void updateAtmosphereLUTs(const ImageHandle* lutImages);  // uint256_t array of 4 LUT textures
    bool generateAtmosphereLUTGPU(const WorldData& world);
    void clearPendingRTTextureDescriptors();
    void removePendingRTTextureDescriptor(const ImageHandle& image);
    
    // RT Resources (SSBOs)
    VulkanRT::BufferHandle m_materialBuffer;      // binding 2: hot VkGpuMaterialCore records
    VulkanRT::BufferHandle m_materialExtBuffer;   // binding 24: cold VkGpuMaterialExt records
    VulkanRT::BufferHandle m_lightBuffer;
    VulkanRT::BufferHandle m_geometryDataBuffer; // SSBO containing VkGeometryData for each BLAS
    VulkanRT::BufferHandle m_instanceDataBuffer; // SSBO containing VkInstanceData for each TLAS instance
    VulkanRT::BufferHandle m_tlasInstanceBuffer; // Buffer containing VkAccelerationStructureInstanceKHR for TLAS building
    VulkanRT::BufferHandle m_tlasScratchBuffer;  // Persistent TLAS build/update scratch (reused across frames; grows on demand)
    VulkanRT::BufferHandle m_gpuTlasInstanceBuffer;
    // Motion AOV: previous build's instance array (see motionInstanceSerial()).
    VulkanRT::BufferHandle m_motionPrevInstances;
    std::vector<VkAccelerationStructureInstanceKHR> m_motionLastCpuInstances;
    uint64_t m_motionInstanceSerial = 0;
    uint64_t m_motionActiveInstances = 0;
    uint32_t m_motionLastCount = 0;
    int m_motionLastSource = -1;          // 0 = CPU upload, 1 = GPU prepare
    bool m_motionPrevValid = false;
    bool ensureMotionPrevInstances(VkDeviceSize bytes);
    VulkanRT::BufferHandle m_gpuTlasSourceBuffers[2];
    VulkanRT::BufferHandle m_worldBuffer; // SSBO containing complete Nishita parameters
    VulkanRT::BufferHandle m_volumeBuffer; // SSBO containing VkVolumeInstance array (binding 9)
    VulkanRT::BufferHandle m_terrainLayerBuffer; // SSBO containing VkTerrainLayerData array (binding 12)
    VulkanRT::BufferHandle m_matProgramBuffer;   // SSBO: flattened material-program VM stream (binding 23, Faz 2b)
    uint32_t m_volumeCount = 0;
    // Host copy of the last binding-9 upload and a serial bumped on EVERY
    // upload (including empty ones). Read only by render.volume_slots: the
    // count alone cannot tell "slot kept, content inactive" from "slot live",
    // nor whether a publish happened at all between two reads.
    std::vector<VkVolumeInstance> m_volumeShadow;
    uint64_t m_volumeUploadSerial = 0;
    uint32_t m_terrainLayerCount = 0;
    
    // Atmosphere LUT Textures (for raygen/miss shaders)
    // [0] = transmittance_lut, [1] = skyview_lut, [2] = multi_scatter_lut, [3] = aerial_perspective_lut
    ImageHandle m_lutImages[4];
    // ★★★ Yeniden kullanim kosulu: compute LUT yolu bu goruntulere STORAGE
    //   olarak yaziyor, CPU yolu ise onlari yalnizca TRANSFER_DST|SAMPLED ile
    //   kuruyor. Boyut/handle esitligine bakip yeniden kullanmak, storage
    //   olmayan bir goruntuyu imageStore hedefi yapardi -- gecerli gorunen,
    //   surucude tanimsiz bir durum. Bayrak, "bu goruntuleri KIM kurdu"
    //   sorusunun tek cevabi.
    bool m_lutImagesStorageCapable = false;

    uint32_t m_materialCount = 0;
    uint32_t m_lightCount = 0;
    std::vector<AccelStructHandle> m_blasList;
    // Pending texture descriptor updates (slot -> ImageHandle) queued until RT descriptor set exists
    std::vector<std::pair<uint32_t, ImageHandle>> m_pendingTextureDescriptors;
    // Guards m_pendingTextureDescriptors and m_rtDescriptorSet access during async uploads/switch.
    mutable std::mutex m_rtDescriptorMutex;
    // Extension function pointers (loaded dynamically per-device)
    PFN_vkCreateAccelerationStructureKHR fpCreateAccelerationStructureKHR = nullptr;
    PFN_vkDestroyAccelerationStructureKHR fpDestroyAccelerationStructureKHR = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR fpCmdBuildAccelerationStructuresKHR = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR fpGetAccelerationStructureBuildSizesKHR = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR fpGetAccelerationStructureDeviceAddressKHR = nullptr;
    PFN_vkCmdTraceRaysKHR fpCmdTraceRaysKHR = nullptr;
    PFN_vkCreateRayTracingPipelinesKHR fpCreateRayTracingPipelinesKHR = nullptr;
    PFN_vkGetRayTracingShaderGroupHandlesKHR fpGetRayTracingShaderGroupHandlesKHR = nullptr;
    PFN_vkGetBufferDeviceAddressKHR fpGetBufferDeviceAddressKHR = nullptr;
    PFN_vkCmdCopyAccelerationStructureKHR fpCmdCopyAccelerationStructureKHR = nullptr;
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR fpCmdWriteAccelerationStructuresPropertiesKHR = nullptr;
    // VK_KHR_deferred_host_operations (null when the extension was not enabled;
    // the RT pipeline build then takes the synchronous path).
    PFN_vkCreateDeferredOperationKHR fpCreateDeferredOperationKHR = nullptr;
    PFN_vkDestroyDeferredOperationKHR fpDestroyDeferredOperationKHR = nullptr;
    PFN_vkGetDeferredOperationMaxConcurrencyKHR fpGetDeferredOperationMaxConcurrencyKHR = nullptr;
    PFN_vkGetDeferredOperationResultKHR fpGetDeferredOperationResultKHR = nullptr;
    PFN_vkDeferredOperationJoinKHR fpDeferredOperationJoinKHR = nullptr;
    VkDevice m_device = VK_NULL_HANDLE;
    // VRAM accounting state.
    struct TrackedAllocation {
        uint64_t bytes = 0;
        VramCategory category = VramCategory::Other;
        bool deviceLocal = false;
        bool hostVisible = false;
    };
    bool canMapBufferMemory(VkDeviceMemory memory) const;
    mutable std::mutex m_vramTrackMutex;
    std::unordered_map<VkDeviceMemory, TrackedAllocation> m_vramTracked;
    // BLAS compaction. A build that asks for compaction records a
    // COMPACTED_SIZE query into the SAME command buffer; the copy happens once
    // that submission has completed (finishPendingBlasCompactions).
    static constexpr uint32_t kCompactionQueryCapacity = 16;
    VkQueryPool m_compactionQueryPool = VK_NULL_HANDLE;
    struct PendingCompaction {
        VkAccelerationStructureKHR accel = VK_NULL_HANDLE;
        uint32_t query = 0;
    };
    std::vector<PendingCompaction> m_pendingCompactions;
    BlasCompactionStats m_compactionStats;
    bool ensureCompactionQueryPool();
    // True when a query was recorded; the caller then owes a
    // finishPendingBlasCompactions() after the command buffer completed.
    bool recordBlasCompactionQuery(VkCommandBuffer cmd, VkAccelerationStructureKHR accel);
    void finishPendingBlasCompactions();
    VkDescriptorSet m_rtDescriptorSet = VK_NULL_HANDLE;
    // Hash of the last full bindRTDescriptors() write batch. A batch that CHANGES
    // a handle waits for the in-flight trace slots first (descriptor sets must not
    // be updated while a pending command buffer uses them); an identical batch
    // rewrites the same values and needs no wait.
    uint64_t m_rtDescWriteHash = 0;
    // Acceleration structures
    AccelStructHandle m_tlas;
    uint32_t m_tlasInstanceCount = 0;
    bool m_tlasSupportsUpdate = false;
    bool m_recordingGpuTlasBuild = false;
    VkPipeline m_instancePreparePipeline = VK_NULL_HANDLE;
    VkPipelineLayout m_instancePreparePipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_instancePrepareDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_instancePrepareDescPool = VK_NULL_HANDLE;
    VkDescriptorSet m_instancePrepareDescSets[2]{};
    VkBuffer m_instancePrepareBoundSources[2]{};
    VkBuffer m_instancePrepareBoundOutputs[2]{};
    uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties);
    bool m_rtPipelineReady = false;
    std::unique_ptr<VulkanRayGpuTiming> m_rayGpuTiming;
    bool m_hasVolumeShaders = false; // Whether pipeline includes volume procedural hit group
    bool m_hasSurfaceVolumeShader = false;
    bool m_hasHairShaders = false; // Whether pipeline includes hair procedural hit group
    bool m_hasSphereShaders = false; // Whether pipeline includes foam point-sphere procedural hit group
    bool m_hasShadowMiss = false; // Whether a shadow miss shader is at miss index 1
    VkPipeline m_rtPipeline = VK_NULL_HANDLE;
    // Build job state (VulkanRTPipelineBuild.cpp). The worker writes only into
    // its job; m_rtPipeline stays null until pollRTPipelineBuild installs it, so
    // every "ready = (m_rtPipeline != null)" site keeps meaning what it says.
    struct RTPipelineBuildJob;
    std::shared_ptr<RTPipelineBuildJob> m_rtBuildJob;      // in flight or finished-not-installed
    std::unique_ptr<RTPipelineShaderSet> m_rtQueuedShaders; // newer request that arrived mid-compile
    uint64_t m_rtInstalledShaderHash = 0;
    uint64_t m_rtFailedShaderHash = 0;
    mutable std::mutex m_rtBuildStatusMutex;
    Backend::RTPipelineStatus m_rtBuildStatus;              // guarded by m_rtBuildStatusMutex
    int64_t m_rtBuildStartTicks = 0;                        // steady_clock ticks; guarded by the same mutex
    VkPipelineCache m_rtPipelineCache = VK_NULL_HANDLE;
    uint64_t m_rtPipelineCacheShaderHash = 0;               // shaders m_rtPipelineCache was prepared for (0 = none)
    bool m_deferredHostOpsEnabled = false;                  // latched in createLogicalDevice
    bool m_rtCreationFeedbackSupported = false;             // Vulkan 1.3 pipeline creation feedback
    std::shared_ptr<RTPipelineLibraries> m_rtLibraries;
    bool startRTPipelineBuild(RTPipelineShaderSet shaders, uint64_t hash);
    void runRTPipelineBuildJob(RTPipelineBuildJob& job);   // worker thread
    bool installRTPipelineBuild(RTPipelineBuildJob& job);  // render thread
    bool ensureRTPipelineLayouts();
    void loadRTPipelineCache();                             // resolves the path, starts empty
    void prepareRTPipelineCache(uint64_t shaderHash);      // worker: loads the blob only if saved for these shaders
    void saveRTPipelineCache(uint64_t shaderHash);
    void shutdownRTPipelineBuild();                        // joins the worker, frees cache
    
    // Skinning Compute Pipeline
    bool createSkinningPipeline(const std::vector<uint32_t>& computeSPV);
    bool hasSkinningPipeline() const;
    // Preferred Rendered/Vulkan RT path: one palette upload and one command
    // submission for every skinned BLAS. False means the caller should use the
    // established single-BLAS fallback; no partial batch is submitted.
    bool dispatchSkinningBatch(const std::vector<Matrix4x4>& boneMatrices);

    // Single-BLAS compatibility/fallback path.
    void dispatchSkinning(uint32_t blasIndex, const std::vector<Matrix4x4>& boneMatrices);
    bool dispatchSkinningToBuffers(BufferHandle& baseVertexBuffer,
                                   BufferHandle& baseNormalBuffer,
                                   BufferHandle& boneIndexBuffer,
                                   BufferHandle& boneWeightBuffer,
                                   BufferHandle& persistentBoneMatsBuffer,
                                   uint64_t& persistentBoneMatsBufSize,
                                   VkDescriptorSet& skinningDescSet,
                                   const BufferHandle& outVertexBuffer,
                                   const BufferHandle& outNormalBuffer,
                                   uint32_t vertexCount,
                                   const std::vector<Matrix4x4>& boneMatrices);

    // ★★★★ MUST be called for every skinning descriptor set that goes out of
    // scope - when a RasterMeshBuffer or a BLAS is destroyed. The pool is a
    // FIXED number of sets shared by the raster viewport AND the RT BLAS path;
    // dropping the handle instead of freeing it consumes one permanently.
    //
    // That is exactly how GPU skinning died: destroyRasterMesh() destroyed every
    // buffer and then zeroed the struct, dropping skinningDescSet on the floor.
    // Each scene rebuild (adding ANY object rebuilds the raster meshes) leaked
    // one set per skinned mesh, and after the pool ran dry vkAllocateDescriptorSets
    // failed forever - so skinning silently fell back to the CPU, in BOTH the
    // raster viewport and Vulkan RT, and the only trace was one INFO line.
    void freeSkinningDescriptorSet(VkDescriptorSet& set);

    VkPipeline m_shapePipeline = VK_NULL_HANDLE;
    std::string shapeShaderPath;
    VkPipeline m_skinningPipeline = VK_NULL_HANDLE;
    VkPipelineLayout m_skinningPipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_skinningDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_skinningDescPool = VK_NULL_HANDLE;
    // Capacity of m_skinningDescPool and how many sets are currently out. Kept
    // so exhaustion can be REPORTED as a number instead of being inferred from
    // "skinning looks slow" - see freeSkinningDescriptorSet's comment.
    uint32_t m_skinningDescPoolCapacity = 0;
    uint32_t m_skinningDescSetsLive = 0;

    // Sculpt Compute Pipeline (simple GPU sculpt pass)
    bool createSculptPipeline(const std::vector<uint32_t>& computeSPV);
    void dispatchSculpt(const BufferHandle& positions, const BufferHandle& normals, const BufferHandle& weights,
                        uint32_t vertexCount, const void* pushConstants = nullptr, uint32_t pushSize = 0);

    VkPipeline m_sculptPipeline = VK_NULL_HANDLE;
    VkPipelineLayout m_sculptPipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_sculptDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_sculptDescPool = VK_NULL_HANDLE;

    // Tonemap Compute Pipeline (GPU HDR -> LDR sRGB pack; removes per-frame CPU tonemap loop)
    bool createTonemapPipeline(const std::vector<uint32_t>& computeSPV);
    // Legacy synchronous path — kept as fallback. Submits + waits inside the call.
    bool traceRaysTonemapAndReadback(uint32_t w, uint32_t h,
                                     const ImageHandle& hdrImage,
                                     const ImageHandle& ldrImage,
                                     const BufferHandle& ldrStaging);
    // Async path — records into persistent cmd buffer for the given slot and submits
    // signaling that slot's fence. Does NOT wait. Adapter must call waitFrameSlot()
    // before reading the staging buffer or reusing the same slot.
    // doTrace=false skips the photon pass + camera trace and only re-runs the
    // tonemap + LDR copy on the EXISTING accumulation image — used to refresh
    // the presentation (e.g. sample-heatmap toggle) without adding a sample.
    // `prepass`, when set, is recorded into the SAME command buffer just before the camera
    // trace (only when doTrace). The hair GPU path uses it to expand guides + refit the
    // hair BLAS + rebuild the TLAS in place, so those updates ride the ping-pong fence
    // instead of a separate vkDeviceWaitIdle. The callback must leave the acceleration
    // structures ready for the trace (it issues its own AS→raygen barrier).
    bool submitTraceTonemapAsync(uint32_t slot, uint32_t w, uint32_t h,
                                 const ImageHandle& hdrImage,
                                 const ImageHandle& ldrImage,
                                 const BufferHandle& ldrStaging,
                                 bool doTrace = true,
                                 const std::function<void(VkCommandBuffer)>& prepass = {},
                                 const std::function<void(VkCommandBuffer)>& beforeTonemap = {},
                                 const std::function<void(VkCommandBuffer)>& afterTonemap = {},
                                 uint32_t renderWidth = 0, uint32_t renderHeight = 0,
                                 bool readback = true, uint32_t traceSamples = 1,
                                 bool ldrColorWrites = false);
    bool waitFrameSlot(uint32_t slot, uint64_t timeoutNs = UINT64_MAX);
    // Updates the persistent tonemap descriptor set with new image views. Caller MUST
    // ensure no in-flight submission references the previous binding (drain fences first).
    bool updateTonemapDescriptors(const ImageHandle& hdrImage, const ImageHandle& ldrImage,
                                  const ImageHandle* aovAlbedo = nullptr,
                                  const ImageHandle* aovNormal = nullptr,
                                  const ImageHandle* aovPosition = nullptr,
                                  const ImageHandle* aovStats = nullptr);
    bool hasTonemapPipeline() const { return m_tonemapPipeline != VK_NULL_HANDLE; }
    // Debug Visualizer views resolved at tonemap time (6/7/8 = path stats,
    // 10-13 = first-hit AOVs, 14 = sample heatmap). heatScale = exposure /
    // maxSamples, bounceScale = exposure / maxBounces; cam origin drives the
    // Depth ramp; overlay mixes the beauty image back in.
    void setTonemapDebug(uint32_t view, float exposure, float heatScale,
                         float bounceScale, float overlay,
                         float camX, float camY, float camZ) {
        m_tmDebugView = view; m_tmExposure = exposure; m_tmHeatScale = heatScale;
        m_tmBounceScale = bounceScale; m_tmOverlay = overlay;
        m_tmCam[0] = camX; m_tmCam[1] = camY; m_tmCam[2] = camZ;
    }
    static constexpr uint32_t kFrameSlotCount = 2;

    uint32_t m_tmDebugView = 0;
    float    m_tmExposure = 1.0f;
    float    m_tmHeatScale = 0.0f;
    float    m_tmBounceScale = 0.0f;
    float    m_tmOverlay = 0.0f;
    float    m_tmCam[3] = { 0.0f, 0.0f, 0.0f };
    void recordFaunaOverlay(VkCommandBuffer cmd, uint32_t w, uint32_t h, uint32_t slot);
    void releaseFaunaOverlay();
    void setFaunaSun(const std::vector<VkGpuLight>& lights);
    struct FaunaResources;
    std::shared_ptr<FaunaResources> m_fauna;
    VkGpuLight m_faunaSun{};
    std::vector<uint32_t> m_faunaSunShader;
    std::vector<uint32_t> m_faunaShader;
    VkPipeline m_tonemapPipeline = VK_NULL_HANDLE;
    VkPipelineLayout m_tonemapPipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_tonemapDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_tonemapDescPool = VK_NULL_HANDLE;
    VkDescriptorSet m_tonemapDescSet = VK_NULL_HANDLE; // persistent, single set, rewritten on image change

    // Stylize compute pipeline (Vulkan-native GPU stylize, no CUDA). bindings:
    // 0=color SSBO (in/out), 1/2/3=position/albedo/normal AOV storage images,
    // 4=params SSBO. Descriptors rewritten per frame by the adapter.
    bool createStylizePipeline(const std::vector<uint32_t>& computeSPV);
    bool hasStylizePipeline() const { return m_stylizePipeline != VK_NULL_HANDLE; }
    bool updateStylizeDescriptors(const BufferHandle& colorBuf, const BufferHandle& paramsBuf,
                                  VkImageView posView, VkImageView albView, VkImageView nrmView);
    bool dispatchStylizeCompute(uint32_t w, uint32_t h, VkImage posImg, VkImage albImg, VkImage nrmImg);
    VkPipeline m_stylizePipeline = VK_NULL_HANDLE;
    VkPipelineLayout m_stylizePipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_stylizeDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_stylizeDescPool = VK_NULL_HANDLE;
    VkDescriptorSet m_stylizeDescSet = VK_NULL_HANDLE;

    // Atmosphere LUT Compute Pipeline (Nishita LUT generation on Vulkan GPU)
    bool createAtmosphereLUTPipeline(const std::vector<uint32_t>& computeSPV);
    bool hasAtmosphereLUTPipeline() const { return m_atmosphereLutPipeline != VK_NULL_HANDLE; }
    bool updateAtmosphereLUTComputeDescriptors(const ImageHandle* lutImages);

    VkPipeline m_atmosphereLutPipeline = VK_NULL_HANDLE;
    VkPipelineLayout m_atmosphereLutPipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_atmosphereLutDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_atmosphereLutDescPool = VK_NULL_HANDLE;
    VkDescriptorSet m_atmosphereLutDescSet = VK_NULL_HANDLE;
    BufferHandle m_atmosphereLutParamsBuffer;

    // ── Aerial perspective froxel (atmosphere_aerial_froxel.comp) ──────────
    // Air + height fog between the camera and each view depth, 32x32x32,
    // stored as a 1024x128 atlas (layout: shaders/aerial_froxel.glsl). The
    // RT raygen reads it through binding 8 slot [3]; the RayFusion post pass
    // through its own binding 3. Scheduled on the CPU when its inputs change,
    // RECORDED into the frame's own command buffer -- same rule as the photon
    // pass: a separate submit would race the previous frame's reads.
    bool createAerialFroxelPipeline(const std::vector<uint32_t>& computeSPV);
    bool hasAerialFroxel() const {
        return m_aerialFroxelPipeline != VK_NULL_HANDLE && m_aerialFroxel.view != VK_NULL_HANDLE;
    }
    void scheduleAerialFroxel(const AtmosphereLUTParamsGPU& atmosphere, const AerialFroxelParamsGPU& froxel);
    void recordAerialFroxelPass(VkCommandBuffer cmd);
    // Froxel bindings 0/1 <- the current transmittance/sky-view LUTs, or a 1x1
    // placeholder when there is no LUT (non-Nishita world: fog only).
    void writeAerialFroxelLutDescriptors();
    // RT binding 8: [0..2] LUT images, [3] the froxel atlas.
    void writeRtAtmosphereDescriptors();
    void destroyAerialFroxel();

    VkPipeline m_aerialFroxelPipeline = VK_NULL_HANDLE;
    VkPipelineLayout m_aerialFroxelPipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_aerialFroxelDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_aerialFroxelDescPool = VK_NULL_HANDLE;
    VkDescriptorSet m_aerialFroxelDescSet = VK_NULL_HANDLE;
    ImageHandle m_aerialFroxel;              // RGBA16F atlas, lives in GENERAL layout
    ImageHandle m_aerialFroxelPlaceholderLut;// 1x1, bound when no LUT exists
    BufferHandle m_aerialFroxelAtmosphereBuffer; // binding 2, device-local, vkCmdUpdateBuffer
    BufferHandle m_aerialFroxelParamsBuffer;     // binding 4, device-local, vkCmdUpdateBuffer
    AtmosphereLUTParamsGPU m_aerialFroxelPendingAtmosphere{};
    AerialFroxelParamsGPU m_aerialFroxelPendingParams{};
    bool m_aerialFroxelPending = false;
    bool m_aerialFroxelBuilt = false;        // the atlas holds a completed dispatch
    uint64_t m_aerialFroxelDispatchCount = 0;// recorded dispatches (world.atmosphere_stats)

    // ── Clouds (docs/dev/ATMOSPHERE_CLOUDS.md, Faz 3a) ─────────────────────
    // VulkanDeviceClouds.cpp. Generated noise + weather map on THIS device,
    // and the synchronous measurement dispatch behind world.sample_clouds.
    ImageHandle createImage3D(uint32_t w, uint32_t h, uint32_t d, VkFormat format, VkImageUsageFlags usage);
    bool createCloudPipelines(const std::vector<uint32_t>& noiseSPV, const std::vector<uint32_t>& sampleSPV);
    bool hasCloudResources() const { return m_cloudNoisePipeline != VK_NULL_HANDLE && m_cloudBase.view != VK_NULL_HANDLE; }
    // Textures + RT params buffer exist independently of the pipelines: the RT
    // set binds them (30-35) from its first write, before any SPIR-V is loaded,
    // so every binding is valid while the clouds are still off.
    bool ensureCloudTextures();
    void writeRtCloudDescriptors();
    bool ensureLensWeatherLayout();
    bool loadLensWeatherPipelines(const std::string& directory);
    VkDescriptorSetLayout lensWeatherLayout();
    void setLensWeatherCamera(const Backend::CameraParams& camera);
    void noteLensWeatherEnvironment(const atmosphere::CloudState& clouds, const Vec3& wind);
    void recordLensWeather(VkCommandBuffer cmd, VkPipelineLayout postLayout,
                           uint32_t width, uint32_t height);
    nlohmann::json sampleLensWeather();
    void destroyLensWeather();
    struct LensWeatherResources;
    std::shared_ptr<LensWeatherResources> m_lensWeather;
    Backend::LensWeatherCamera m_lensWeatherCamera;
    float m_lensWind[2] = {};
    float m_lensTime = 0;
    void updateCloudRtParams(const Backend::CloudParamsGPU& params,
                             const Backend::CloudCellsGPU& cells);
    void destroyCloudPipelines();
    // RayFusion cloud layer (Faz 3c, cloud_raster.comp). Reduced-resolution
    // march + temporal history (ping-pong) + a stable output the sky pass
    // samples through material-preview binding 25.
    bool createCloudRasterPipeline(const std::vector<uint32_t>& spv);
    bool createCloudScenePipeline(const std::vector<uint32_t>& spv);
    void invalidateCloudSceneDescriptors();
    void recordCloudScene(VkCommandBuffer cmd, VkImageView hdr, VkImageView depth,
                          VkSampler sampler, uint32_t width, uint32_t height,
                          float depthA, float depthB, float depthC, uint32_t steps);
    bool ensureCloudRasterTargets(uint32_t w, uint32_t h, uint32_t interleave);   // true = (re)created
    void writeCloudRasterLutDescriptors();
    void recordCloudRaster(VkCommandBuffer cmd, const Backend::CloudRasterFrameGPU& frame);
    bool createCloudResolvePipeline(const std::vector<uint32_t>& spv);
    // Storm cells (ATMOSPHERE_STORMS.md): cell list SSBO -> cloud_cells.comp
    // -> 256^2 cell map bound at RT 36 / raster 16 / sample 7.
    bool createCloudCellsPipeline(const std::vector<uint32_t>& spv);
    VkPipeline m_cloudCellsPipeline = VK_NULL_HANDLE;
    VkPipelineLayout m_cloudCellsLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_cloudCellsDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_cloudCellsPool = VK_NULL_HANDLE;
    VkDescriptorSet m_cloudCellsSet = VK_NULL_HANDLE;
    ImageHandle m_cloudCellMap;
    BufferHandle m_cloudCellsBuffer;
    // Storm cell volumes (ATMOSPHERE_CLOUD_VOLUMES.md §3.3): RGBA16F atlas of
    // 128^3 slots stacked along z, bound at RT 37 / raster 17 / sample 8. A
    // 1^3 placeholder while the budget is 0, so every binding stays valid.
    // cloud_volume_gen.comp repaints a slot when its entry's shape key
    // changes (updateCloudRtParams); keys are per device (two VkDevices).
    bool createCloudVolumePipeline(const std::vector<uint32_t>& spv);
    bool ensureCloudVolumeAtlas(uint32_t slots);   // true = (re)allocated
    void writeCloudVolumeDescriptors();
    VkPipeline m_cloudVolumePipeline = VK_NULL_HANDLE;
    VkPipelineLayout m_cloudVolumeLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_cloudVolumeDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_cloudVolumePool = VK_NULL_HANDLE;
    VkDescriptorSet m_cloudVolumeSet = VK_NULL_HANDLE;
    ImageHandle m_cloudVolumeAtlas;
    uint32_t m_cloudVolumeSlots = 0;              // slots the atlas holds (0 = placeholder)
    uint64_t m_cloudVolumeKeys[atmosphere::kMaxCloudVolumeSlots] = {};
    uint64_t m_cloudVolumeGenerations = 0;        // slot repaints, lifetime
    uint64_t m_cloudVolumeAllocations = 0;        // atlas (re)allocations, lifetime
    uint32_t m_cloudVolumeLastRepaints = 0;       // slots repainted by the last update
    // Per-update cloud upload WITHOUT a CPU wait: a ring of persistent
    // staging buffers + command buffers, submitted in queue order. The old
    // uploadBuffer path allocated a staging buffer and waited on a fence on
    // every call (every frame while playing, both backends).
    struct CloudUploadSlot {
        BufferHandle staging;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
    };
    static constexpr uint32_t kCloudUploadSlots = 4;   // two calls per frame, two frames ahead
    CloudUploadSlot m_cloudUploadSlots[kCloudUploadSlots];
    uint32_t m_cloudUploadNext = 0;
    // Local fog envelope in cell-map sheet 3 (ATMOSPHERE_LOCAL_WINDS_FOG.md
    // §4): revision of the uploaded map (0 = none) and the upload count.
    uint64_t m_cloudFogRevision = 0;
    uint64_t m_cloudFogUploads = 0;
    void destroyCloudUploadRing();
    void destroyCloudRaster();
    bool createCloudShadowPipeline(const std::vector<uint32_t>& spv);
    VkPipeline m_cloudShadowPipeline = VK_NULL_HANDLE;
    ImageHandle m_cloudShadowMap;   // 512^2, y = 0 plane around the camera
    VkPipeline m_cloudRasterPipeline = VK_NULL_HANDLE;    // march, 1 of N x N pixels
    VkPipeline m_cloudResolvePipeline = VK_NULL_HANDLE;   // full-resolution history resolve
    ImageHandle m_cloudFresh;      // marched samples: rgb in-scatter, a T
    ImageHandle m_cloudFreshAux;   // rgb flash, a cloud depth
    uint32_t m_cloudInterleave = 1;
    uint32_t m_cloudFreshW = 0, m_cloudFreshH = 0;
    uint32_t m_cloudInterleaveFrame = 0;
    VkPipeline m_cloudScenePipeline = VK_NULL_HANDLE;
    VkDescriptorSet m_cloudSceneSet = VK_NULL_HANDLE;
    VkImageView m_cloudSceneHdr = VK_NULL_HANDLE;
    VkImageView m_cloudSceneDepth = VK_NULL_HANDLE;
    VkSampler m_cloudSceneSampler = VK_NULL_HANDLE;
    VkPipelineLayout m_cloudRasterLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_cloudRasterDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_cloudRasterPool = VK_NULL_HANDLE;
    VkDescriptorSet m_cloudRasterSets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    ImageHandle m_cloudHist[2];
    ImageHandle m_cloudRasterOut;
    BufferHandle m_cloudRasterFrameBuf;
    uint32_t m_cloudRasterW = 0, m_cloudRasterH = 0, m_cloudRasterParity = 0;
    bool generateCloudNoise();   // once per device; the noise is seed-independent
    bool generateCloudWeather(const Backend::CloudWeatherGenParams& w);  // no-op when unchanged
    bool sampleClouds(const Backend::CloudParamsGPU& params, uint32_t mode, uint32_t steps,
                      const std::vector<Backend::CloudQueryGPU>& queries, std::vector<float>& out);
    void destroyCloudResources();
    bool dispatchCloudNoise(uint32_t mode, uint32_t size, uint32_t seed, uint32_t cells);
    VkPipeline m_cloudNoisePipeline = VK_NULL_HANDLE;
    VkPipeline m_cloudSamplePipeline = VK_NULL_HANDLE;
    VkPipelineLayout m_cloudNoisePipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_cloudSamplePipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_cloudNoiseDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_cloudSampleDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_cloudDescPool = VK_NULL_HANDLE;
    VkDescriptorSet m_cloudNoiseDescSet = VK_NULL_HANDLE;
    VkDescriptorSet m_cloudSampleDescSet = VK_NULL_HANDLE;
    // Same layout as the sample set, but params / results both bound to the
    // RT params buffer: cloud_sample.comp mode 7 writes the per-frame
    // near-drop state into it (updateCloudRtParams).
    VkDescriptorSet m_cloudNearDescSet = VK_NULL_HANDLE;
    ImageHandle m_cloudBase;     // 128^3 RGBA8, GENERAL
    ImageHandle m_cloudDetail;   // 32^3 RGBA8
    ImageHandle m_cloudCurl;     // 128^2 RGBA8
    ImageHandle m_cloudWeather;  // 2048^2 RGBA8
    ImageHandle m_cloudMajorant; // 256^2 RGBA8, RT delta-tracking bound
    BufferHandle m_cloudRtParamsBuffer;      // GPU_ONLY, ordered upload; RT binding 34
    BufferHandle m_cloudSampleParamsBuffer;  // host-visible; used ONLY by sampleClouds
    BufferHandle m_cloudQueryBuffer;
    BufferHandle m_cloudResultBuffer;
    uint32_t m_cloudQueryCapacity = 0;
    bool m_cloudNoiseReady = false;
    uint64_t m_cloudWeatherHash = 0;         // 0 = never generated
    uint64_t m_cloudNoiseGenerations = 0;    // world.cloud_stats counters
    uint64_t m_cloudWeatherGenerations = 0;
    uint64_t m_cloudSampleDispatches = 0;
    uint64_t m_cloudNearStateDispatches = 0;   // per-update near-drop state (mode 7)

    // Per-slot persistent command buffer + fence for async submit. Lazy-init on first
    // submitTraceTonemapAsync. Cmd buffers are allocated from m_commandPool with
    // RESET_COMMAND_BUFFER semantics (vkBeginCommandBuffer implicitly resets a primary
    // cmd buf when the pool is not RESET_COMMAND_BUFFER_BIT capable, but here we
    // call vkResetCommandBuffer explicitly which requires the pool flag — see
    // createFrameSlots()).
    struct FrameSlot {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        bool everSubmitted = false;
        bool acousticOnly = false;
    };
    rtpost::VulkanExposure m_exposureMeter;
    FrameSlot m_frameSlots[kFrameSlotCount];
    VkCommandPool m_frameSlotCommandPool = VK_NULL_HANDLE; // RESET_COMMAND_BUFFER_BIT capable
    bool ensureFrameSlotsCreated();
    void destroyFrameSlots();

    // Single-slot persistent cmd buffer + fence for the fence-deferred denoiser
    // copy. One slot is sufficient: CUDA fully consumes staging before we submit
    // the next copy (see submitDenoiserCopyAsync notes). Uses the same RESET_-
    // COMMAND_BUFFER pool as the RT path.
    struct DenoiserCopySlot {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        bool everSubmitted = false;
    };
    DenoiserCopySlot m_denoiserCopySlot;
    VkCommandPool    m_denoiserCopyCommandPool = VK_NULL_HANDLE; // RESET_COMMAND_BUFFER_BIT
    bool ensureDenoiserCopySlotCreated();
    void destroyDenoiserCopySlot();

private:
    // Core Vulkan handles
    VkInstance m_instance = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;

    VkQueue m_computeQueue = VK_NULL_HANDLE;
    uint32_t m_computeQueueFamily = 0;
    uint32_t m_shadowTransferFamily = UINT32_MAX;
    bool m_queueSupportsGraphics = false;
    // Latched at device creation so the context can be re-published later, when
    // this device has to adopt an orphaned simulation context. These say what
    // was actually ENABLED, not merely supported — the fallback device path
    // enables neither, and the sim compute backend must keep fluid P2G on the
    // CPU there rather than invoking undefined float-atomic behaviour.
    bool m_simAtomicFloatEnabled = false;
    bool m_simFloat64Enabled = false;
    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    struct AsyncCommandSubmit {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        BufferHandle stagingBuf{};
    };
    std::vector<AsyncCommandSubmit> m_asyncSubmits;   // endSingleTimeCommandsAsync
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    
    // Debug
    VkDebugUtilsMessengerEXT m_debugMessenger = VK_NULL_HANDLE;
    

    
    
    // Compute Pipelines
    std::vector<VkPipeline> m_pipelines;
    std::vector<VkPipelineLayout> m_pipelineLayouts;
    uint32_t m_activePipeline = UINT32_MAX;
    
    // RT Pipeline (separate from compute)

    VkPipelineLayout m_rtPipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_rtDescriptorSetLayout = VK_NULL_HANDLE;

   

    // Hair GPU buffers (bindings 10 and 11)
    BufferHandle m_hairSegmentBuffer;    // HairSegmentGPU[] — binding 10 (GPU_ONLY: shaders read it per ray)
    // Persistent host-visible staging for m_hairSegmentBuffer. The segment SSBO stays
    // device-local so ray traversal reads it at full speed, but it is re-uploaded every
    // frame of a skinned animation — so instead of allocating a fresh multi-hundred-MB
    // staging buffer (and mapping/unmapping/freeing it) on every one of those frames, we
    // keep one persistently-mapped staging buffer and only grow it. m_hairSegmentStagingPtr
    // is its persistent mapping. See updateHairSegmentBuffer.
    BufferHandle m_hairSegmentStaging;
    void*        m_hairSegmentStagingPtr = nullptr;
    BufferHandle m_hairMaterialBuffer;   // HairGpuMaterial[] — binding 11

    // ── GPU hair expansion (hair_expand.comp) ────────────────────────────────
    // Guide control points uploaded by the CPU (skinning+styling result, tiny), plus the
    // compute pipeline that expands them into the segment SSBO + a device-resident AABB
    // buffer with NO host round-trip. See createHairExpandPipeline / recordHairExpand.
    // The whole GPU path is opt-in behind hairExpandReady(): if the pipeline is absent the
    // renderer keeps using the CPU uploadHairStrands path unchanged.
    BufferHandle m_hairGuideBuffer;          // vec4[] guide points (pos.xyz, radius), pre-transform
                                             // DOUBLE-SIZED: two alternating regions (ping-pong)
    uint32_t     m_hairGuideSlot = 0;        // region written by the next upload (0/1)
    uint32_t     m_hairGuideBasePoints = 0;  // point-index base of the region just written
    uint32_t     m_hairGuideSlotPoints = 0;  // capacity of ONE region, in points (vec4s)
    BufferHandle m_hairGuideStaging;         // persistent host-visible staging for the above
    void*        m_hairGuideStagingPtr = nullptr;
    BufferHandle m_hairAabbBuffer;           // VkAabbPositionsKHR[] written by the compute shader,
                                             // consumed as the hair BLAS geometry (worst-case sized)
    VkPipeline            m_hairExpandPipeline = VK_NULL_HANDLE;
    VkPipelineLayout      m_hairExpandPipelineLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_hairExpandDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool      m_hairExpandDescPool = VK_NULL_HANDLE;
    // Persistent set: allocated once, rewritten only when the buffers are (re)allocated
    // (prepareHairExpandBuffers), which happens behind a waitIdle. recordHairExpand only
    // binds it — never allocates per frame, so no in-flight set can be reset out from
    // under the GPU. m_hairExpandDescBuffers caches the buffers it currently points at.
    VkDescriptorSet       m_hairExpandDescSet = VK_NULL_HANDLE;
    VkBuffer              m_hairExpandDescBuffers[4] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
    BufferHandle          m_hairGuideCoatBuffer;
    BufferHandle          m_hairGuideCoatStaging;
    void*                 m_hairGuideCoatStagingPtr = nullptr;
    uint32_t              m_hairGuideColorBase = 0;
    uint32_t              m_hairGuideColorSlotCount = 0;

    // Foam point-sphere buffer (binding 18). One combined buffer for the whole
    // sphere cloud: { vec4 centreRadius, uint matId, float objectRandom,
    // uint pad[2] } per sphere,
    // indexed by gl_PrimitiveID in sphere_intersection.rint / closesthit.rchit.
    // Kept persistently bound (dummy 1-element until foam exists) so binding 18
    // is always valid; the foam consumer re-uploads it each frame.
    BufferHandle m_foamSphereBuffer;     // FoamSphereGPU[] — binding 18
    uint32_t m_foamSphereCount = 0;
    
    // Shader Binding Table
    BufferHandle m_sbtBuffer;
    VkStridedDeviceAddressRegionKHR m_sbtRaygenRegion{};
    VkStridedDeviceAddressRegionKHR m_sbtMissRegion{};
    VkStridedDeviceAddressRegionKHR m_sbtHitRegion{};
    VkStridedDeviceAddressRegionKHR m_sbtCallableRegion{};

    // Photon caustic pass (Faz 2): second raygen group in the same pipeline +
    // world-space hash grid SSBO at binding 19.
    bool m_hasPhotonRaygen = false;
    VkStridedDeviceAddressRegionKHR m_sbtPhotonRegion{};
    BufferHandle m_photonGridBuffer;
    BufferHandle m_photonVolGridBuffer;        // Faz 2V: volume caustic grid (binding 20)
    BufferHandle m_photonVolDirBuffer;         // Debug view 5: photon direction grid (binding 22, 4 ints/slot)
    uint32_t m_photonTableSize = (1u << 20);   // cells (power of two), 20 B each (R,G,B,count,owner key)
    bool m_photonPassPending = false;          // armed by schedulePhotonPass, consumed by recordPhotonPass
    bool m_pendingPhotonClear = false;         // clear cells before tracing (first frame after accum reset)
    uint32_t m_pendingPhotonCount = 0;
    

    
    // Active command buffer (for recording)
    VkCommandBuffer m_activeCommandBuffer = VK_NULL_HANDLE;

    // Batched BLAS build support — reduces N GPU submits to ~1 for large scene loads
    VkCommandBuffer m_batchBLASCmd = VK_NULL_HANDLE;
    bool m_inBatchedBLASBuild = false;
    BufferHandle m_batchScratchBuffer;       // Single reusable scratch buffer for batch
    uint32_t m_batchBLASCount = 0;           // Total BLASes in current batch (for logging)
    uint32_t m_batchBLASInCurrentCmd = 0;    // BLASes in current cmd buffer fragment (barrier logic)
    
    // Descriptor set layouts (one per compute pipeline)
    std::vector<VkDescriptorSetLayout> m_descriptorSetLayouts;
    
    // Active descriptor sets for current dispatch
    std::vector<VkDescriptorSet> m_activeDescriptorSets;
    
    // Push constant staging buffer
    std::vector<uint8_t> m_pushConstantData;
    
    // Detected capabilities
    GPUCapabilities m_capabilities;
    bool m_fsrImageFeatures = false;
    
    
    
  
    
    // Internal helpers
    bool createInstance(bool validationLayers);
    bool selectPhysicalDevice(bool preferHardwareRT);
    bool createLogicalDevice(bool preferHardwareRT);
    bool createCommandPool();
    bool createDescriptorPool();
    void loadRayTracingFunctions();
    void detectCapabilities();
    void setupDebugMessenger();
    

    
    GPUVendor vendorFromID(uint32_t vendorID);
    
    VkBufferUsageFlags translateBufferUsage(BufferUsage usage);
    VkMemoryPropertyFlags translateMemoryLocation(MemoryLocation location);
};

// ============================================================================
// Factory Function
// ============================================================================

/**
 * @brief Create a VulkanDevice with best available capabilities
 */
std::unique_ptr<VulkanDevice> createVulkanDevice(bool preferHardwareRT = true, bool validation = false);

} // namespace VulkanRT

struct TerrainObject;
namespace {
    class VulkanLogHelper {
        std::ostringstream ss;
        LogLevel level;
    public:
        VulkanLogHelper(LogLevel l) : level(l) {}
        ~VulkanLogHelper() { g_sceneLog.add(ss.str(), level); }

        template<typename T>
        VulkanLogHelper& operator<<(const T& t) { ss << t; return *this; }

        // Ignore std::endl
        VulkanLogHelper& operator<<(std::ostream& (*)(std::ostream&)) { return *this; }
    };
    class VulkanNullLogHelper {
    public:
        template<typename T>
        VulkanNullLogHelper& operator<<(const T&) { return *this; }
        VulkanNullLogHelper& operator<<(std::ostream& (*)(std::ostream&)) { return *this; }
    };
}

// ============================================================================
// IBackend Adapter
// ============================================================================
#define VK_INFO() VulkanNullLogHelper()
#define VK_ERROR() VulkanLogHelper(LogLevel::Error)
#define VK_WARN() VulkanLogHelper(LogLevel::Warning)

struct InstanceGroup;
namespace Water { struct WaterSkyLighting; }

namespace RayFusion {
class SphereImpostorRenderer;
class SphereSceneAS;
}

class DirectionalLight;

namespace Backend {

class MaterialPreviewShadowResources;
class MaterialPreviewTransmissionResources;
class MaterialPreviewIblResources;
class MaterialPreviewProbeResources;
class RayFusionSceneASResources;
struct ShadowGroupPlan;
class RayFusionProbeTraceResources;
class MaterialPreviewRtShadowResources;
class ScreenGiResources;
class ReflectionResources;
class RayFusionBounceResources;
class MaterialPreviewSdfSurfaceResources;
class MaterialPreviewVolumeResources;

// Vulkan RT volume light cache resolution (docs/dev/VOLUME_LIGHT_CACHE.md):
// longest-axis cells, [8, 256]. Process state shared by every adapter; only an
// adapter that builds a TLAS allocates a cache. The cache is always on - its
// A/B switch was removed after acceptance (2026-10-25).
int volumeLightCacheMaxCells();
void setVolumeLightCacheMaxCells(int maxCells);

// Vulkan RT gas march LOD (docs/dev/RT_GAS_SECONDARY_MARCH.md §8). Process
// state shared by every adapter, uploaded in the world buffer.
//   *_light_stride       in-scatter evaluated every k density samples, held
//                        in between (1 = every sample, the legacy march)
//   secondary_step_scale density step multiplier off the camera segment
//   secondary_max_steps  step budget off the camera segment (0 = authored)
//   secondary_radiance_cache  bounce rays cross the box on the radiance cache
//                        (cell-sized lookups) instead of the full march (§13)
//   camera_max_steps     step budget on the camera segment (0 = authored)
// 1 / 1 / 1 / 0 / 0 without the radiance cache reproduces the march before this
// setting existed.
struct VolumeMarchLod {
    // 1 since the 2026-10-25 A/B: a camera stride of 2 bought nothing on the
    // full scene (368 -> 374 ms) and drew horizontal bands in shadowed gas.
    int camera_light_stride = 1;
    int secondary_light_stride = 4;
    // 2 / 128 since the nuclear-scene A/B (2026-10-25): a 32-step cap cut a
    // long bounce chord into ~0.7 m steps and brightened the ground +8/255
    // through fiery gas; 2 / 128 kept -30% for +1/255.
    int secondary_step_scale = 2;
    int secondary_max_steps = 128;
    bool secondary_radiance_cache = true;
    // 64 since the 2026-11-01 nuclear-scene A/B: at M=3 it costs 120 ms against
    // 230 at the authored 121, with +1% mean cap luminance. 32 drifts +7..+26%.
    // RayFusion has no temporal jitter and keeps the authored budget.
    int camera_max_steps = 64;
};
VolumeMarchLod volumeMarchLod();
void setVolumeMarchLod(const VolumeMarchLod& lod);
// bits 0-3 camera stride-1, 4-7 secondary stride-1, 8-11 step scale-1,
// 12-20 secondary max steps (0 = no cap), 21 secondary radiance cache,
// 22-30 camera max steps (0 = no cap). Mirrors volume_closesthit.rchit.
uint32_t packVolumeMarchLod(const VolumeMarchLod& lod);

// Maximum number of texture descriptor slots available to shaders.
// Both the RT (binding 6) and raster-preview (binding 1) descriptor arrays
// are sized to this value. Shaders declare runtime arrays ([]) so no shader
// recompilation is needed when this constant changes.
// Purge is triggered at (VULKAN_TEXTURE_CAPACITY - 64) to keep headroom.
static constexpr int32_t VULKAN_TEXTURE_CAPACITY = 2048;
static constexpr int32_t VULKAN_TEXTURE_PURGE_THRESHOLD = VULKAN_TEXTURE_CAPACITY - 64; // 1984

// Draw parameters for the raster-viewport edit-mesh overlay (GPU wireframe /
// vertex-marker / face-fill passes). Geometry lives in dedicated buffers set
// via uploadEditMeshOverlay*; this struct only carries per-frame draw state.
// Positions are uploaded object-local; `model` maps them to world so object
// transform changes never force a vertex re-upload.
struct EditMeshOverlayParams {
    bool enabled = false;
    bool drawEdges = false;
    bool drawPoints = false;
    bool drawFaces = false;        // dim fill of every face (Face select mode)
    bool softHighlight = false;    // tint unselected elements by soft-selection weight (flag bits 8..15)
    bool xray = false;             // draw through the mesh (depth test effectively disabled in-shader)
    Matrix4x4 model;               // object -> world for the uploaded local-space positions
    float pointRadiusPx = 4.0f;
    // Relative (distance-proportional) depth pull toward the camera so the
    // overlay sits on its own surface. Must stay tiny: anything near the
    // mesh's own NDC depth range acts as accidental x-ray.
    float depthBias = 0.00002f;
    float edgeColor[4]       = { 0.61f, 0.65f, 0.69f, 0.89f };
    float pointColor[4]      = { 0.62f, 0.65f, 0.68f, 0.95f };
    float faceColor[4]       = { 0.47f, 0.52f, 0.56f, 0.13f };
    float selectColor[4]     = { 0.28f, 0.73f, 0.84f, 1.0f };
    float selectFaceColor[4] = { 0.28f, 0.73f, 0.84f, 0.48f };
};

// Selection-outline overlay (raster viewport GPU silhouette). The backend
// resolves node names against its own raster instances each frame, re-draws
// just those instances into an R8G8 mask (G = full silhouette, R =
// depth-tested visible) and edge-detects the mask over the finished frame —
// no geometry ever crosses the CPU/GPU boundary for this. The LAST name in
// nodeNames is the primary selection and gets primaryColor; the rest get
// secondaryColor; portions hidden behind other geometry use occludedColor.
struct SelectionOutlineParams {
    bool enabled = false;
    std::vector<std::string> nodeNames;
    // Muted green: the original neon (0,255,128) at 2px read as a thick,
    // attention-grabbing band — keep the outline informative but quiet.
    float primaryColor[4]   = { 0.28f, 0.75f, 0.49f, 0.85f };
    float secondaryColor[4] = { 0.20f, 0.55f, 0.37f, 0.62f };
    float occludedColor[4]  = { 0.63f, 0.63f, 0.63f, 0.47f };
    float thicknessPx = 1.0f;
};

// Host mirror of binding 18 in the procedural sphere shaders.
struct alignas(16) VulkanProceduralSphereRecord {
    float centerRadius[4];
    uint32_t materialId = 0;
    float objectRandom = 0.0f;
    uint32_t padding[2] = {0, 0};
};
static_assert(sizeof(VulkanProceduralSphereRecord) == 32,
              "Sphere shader ABI requires 32-byte records");

/**
 * @brief Vulkan implementation of IBackend
 *
 * Bridges the IBackend interface to VulkanRT::VulkanDevice.
 * Similar to how OptixBackend wraps OptixWrapper.
 */
class VulkanBackendAdapter : public IViewportBackend {
public:
    VulkanBackendAdapter();
    virtual ~VulkanBackendAdapter();

    // ========================================================================
    // IBackend - Initialization
    // ========================================================================
    bool initialize() override;
    void shutdown() override;
    void loadShaders(const ShaderProgramData& data) override;
    BackendInfo getInfo() const override;
    GpuMemoryStats getMemoryStats() const override;
    Backend::RTPipelineStatus getRTPipelineStatus() const override;

    // ========================================================================
    // IBackend - Geometry Upload
    // ========================================================================
    uint32_t uploadTriangles(const std::vector<TriangleData>& triangles, const std::string& meshName,
                             const std::vector<float>* cornerAttribs = nullptr) override;

    // INDEXED upload for a single facade mesh: reads the shared SoA (DNA::GeometryDetail)
    // directly and builds an INDEXED BLAS (unique verts + index buffer) instead of the 3N
    // expanded soup uploadTriangles() produces — a large VRAM win for dense meshes (e.g.
    // Catmull-Clark subdivide). `useOriginalSpace` picks bind/local P_orig (static imported
    // meshes whose world transform lives in the TLAS instance) vs live P (transformless /
    // procedural). Skinned / water / live-deformed meshes stay on uploadTriangles(). The
    // shader already supports indexAddr, so no shader change is needed. Returns the BLAS
    // index (cached by meshName) or UINT32_MAX on failure.
    uint32_t uploadTriangleMeshIndexed(const TriangleMesh* mesh,
                                       const std::string& meshName,
                                       bool useOriginalSpace);

    // Welded INDEXED upload for instanced sources whose facades have no SoA backing
    // (e.g. scatter's centered copies — standalone Triangles cloned from shared
    // source verts through identical transforms, so shared corners are bitwise-equal
    // floats and a byte-exact weld recovers the true indexed mesh). Unique verts +
    // index buffer instead of the 3N soup: ≈3× less vertex/normal/UV VRAM and
    // per-hit fetch traffic, multiplied across every TLAS instance sharing the BLAS.
    // Static geometry only — returns UINT32_MAX for skinned data or when welding
    // finds no sharing; the caller then falls back to uploadTriangles().
    uint32_t uploadWeldedTriangles(const std::vector<TriangleData>& triangles,
                                   const std::string& meshName);

    // Phase 3d: register a BLAS for a DEVICE-RESIDENT CC mesh whose geometry already
    // lives in a GPU buffer (combined non-indexed layout written by the CC compute
    // expand; same VkDevice). No host triangles, no upload — createBLAS builds straight
    // from geometryDeviceAddress. materialIds is the per-triangle host copy (from the CC
    // plan's triMat) used for shader material lookup; the buffer's mat block carries the
    // device copy. Returns the BLAS index (cached by meshName) or UINT32_MAX on failure.
    uint32_t uploadDeviceResidentMesh(const std::string& meshName,
                                      uint64_t geometryDeviceAddress,
                                      uint32_t vertexCount,
                                      uint32_t triCount,
                                      const std::vector<uint32_t>& materialIds,
                                      bool opaqueGeometry);

    // Phase 3d: a static / render-only device-resident CC mesh. Its geometry already lives
    // in a GPU buffer (combined non-indexed layout written by the CC compute expand); there
    // are NO host triangles. Backend-owned; the heavy rebuild registers a BLAS straight from
    // deviceAddress and appends a TLAS instance. Picking / Solid raster fall back to the cage.
    struct DeviceResidentCCMesh {
        std::string meshKey;
        uint64_t bufferId = 0;             // shared mesh-compute buffer handle id (for release)
        uint64_t deviceAddress = 0;
        uint32_t vertexCount = 0;          // triCount * 3
        uint32_t triCount = 0;
        Matrix4x4 transform;               // world transform of the instance
        uint32_t materialID = 0;           // representative material id for the instance
        std::vector<uint32_t> materialIds; // per-triangle material ids (shader lookup)
        bool opaque = false;
        std::string cageNodeName;          // editable cage (picking / raster fallback)
    };

    // Register or replace a device-resident CC mesh (matched by meshKey). The caller must
    // trigger a geometry rebuild afterwards. Replacing queues the old GPU buffer for release.
    void registerDeviceResidentCCMesh(const DeviceResidentCCMesh& mesh);
    // Remove a device-resident CC mesh by key; queues its GPU buffer for deferred release.
    void removeDeviceResidentCCMesh(const std::string& meshKey);
    // True if a live device-resident CC mesh is currently registered for this cage node.
    // The host-display machine uses this to skip the per-frame full CPU BVH rebuild on cage
    // edits (the dense lives on the GPU + is RT-excluded; CPU BVH is deferred to stroke end).
    bool hasDeviceResidentCCNode(const std::string& cageNodeName) const;

    // Slice 4 fast path: queue a position-only refit (UI thread). The entry must already be
    // registered with the same vertexCount; the caller also registerDeviceResidentCCMesh()'s
    // the new buffer so a fallback full rebuild stays correct. Coalesces per meshKey (the
    // superseded buffer is queued for release).
    void queueDeviceResidentCCRefit(const std::string& meshKey, uint64_t newGeomBase,
                                    uint64_t newBufferId, uint32_t vertexCount);
    // Drain queued refits (render thread): MODE_UPDATE-refit each BLAS to its new device
    // buffer + refresh the shader geometry-address binding + refit the TLAS. Returns false if
    // any request could not be refit (missing / non-updatable / topology changed) so the
    // caller can fall back to a full rebuild. No-op (returns true) when the queue is empty.
    bool drainDeviceResidentCCRefits();

    uint32_t uploadHairStrands(const std::vector<HairStrandData>& strands, const std::string& groomName) override;
    void clearHairGeometry(bool rebuild_tlas = true);

    // ── GPU hair path (opt-in; falls back to uploadHairStrands when unavailable) ──
    // True when the compute pipeline exists and hardware RT is present.
    bool hairGpuAvailable() const {
        return m_device && m_device->isInitialized() && m_device->hasHardwareRT() && m_device->hairExpandReady();
    }
    // Upload guide points + per-groom dispatch metadata for GPU expansion. `guidePointsXYZR`
    // is a flat vec4 array (pos.xyz, radius) laid out guide-major, matching the guideOffset
    // fields inside `dispatches`. `worstCaseSegmentCount` sizes the segment/AABB buffers.
    // On the first upload / whenever the worst-case count changes it rebuilds the hair BLAS
    // (running the compute once so the BLAS builds over real AABBs); otherwise it just
    // refreshes the guide buffer and marks the frame dirty for the ping-pong prepass.
    // Returns false on any failure — caller must fall back to the CPU path.
    bool uploadHairGuidesGPU(const std::vector<float>& guidePointsXYZR,
                             const std::vector<VulkanRT::VulkanDevice::HairExpandPush>& dispatches,
                             uint32_t worstCaseSegmentCount,
                             bool anyDynamic = false,
                             const std::vector<uint32_t>& guideCoatColors = {});
    // Records the hair GPU prepass (expand → in-place BLAS rebuild/refit + barriers) into a
    // trace command buffer. Passed as the `prepass` callback to submitTraceTonemapAsync.
    void recordHairPrepass(VkCommandBuffer cmd);
    // True when a GPU hair prepass should run this frame.
    bool hairGpuPrepassPending() const { return m_hairGpuActive && m_hairDirtyGpu; }
    // True while the GPU hair path owns a live hair BLAS. False means the geometry was torn
    // down (full rebuild / clearHairGeometry) and the next upload MUST run the expensive
    // topology path — callers use this to decide whether a redundant upload can be skipped.
    bool hairGpuActive() const { return m_hairGpuActive; }
    // Upload flat LINE_LIST vertex data {x,y,z,v_coord} x vertexCount for the raster viewport hair overlay
    void uploadHairViewportLines(const std::vector<float>& vertexData, uint32_t vertexCount);
    // Upload camera-facing particle billboards for the raster viewport overlay
    // (VulkanViewportParticles.cpp). Vertices carry particle centres; the
    // shader expands quads and reads the appearance LUT. Two groups by the
    // profile's blend: additive and alpha. `pulled` systems are drawn from the
    // simulation's own buffers; the caller guarantees they are on this device.
    // Exchanges the CPU quad vectors with the previous frame to reuse capacity.
    void uploadParticleBillboards(ParticleBillboardUpload& data);
    // Points the billboard descriptor set at the LUT + row-lookup buffers when
    // stale. Safe only while no frame using the set is in flight.
    void writeParticleLutDescriptor();
    // Edit-mesh overlay (raster viewport GPU wireframe/vertex/face passes).
    // Buffers are split by update frequency so each piece re-uploads only
    // when its source actually changes:
    //  - geometry: object-local {x,y,z} per editable vertex (vertex edits / sculpt)
    //  - flags:    one uint per vertex — bit0 selected, bits 8..15 soft-selection weight (selection changes)
    //  - topology: uint32 index pairs for every unique edge + triangulated face fan (topology rebuilds)
    //  - selection indices: index buffers for the currently selected edges/faces
    void uploadEditMeshOverlayGeometry(const std::vector<float>& positions, uint32_t vertexCount);
    void uploadEditMeshOverlayFlags(const std::vector<uint32_t>& flags);
    void uploadEditMeshOverlayTopology(const std::vector<uint32_t>& edgeIndices,
                                       const std::vector<uint32_t>& faceIndices);
    void uploadEditMeshOverlaySelectionIndices(const std::vector<uint32_t>& selEdgeIndices,
                                               const std::vector<uint32_t>& selFaceIndices);
    void setEditMeshOverlayParams(const EditMeshOverlayParams& params);
    void clearEditMeshOverlay();
    // Selection outline (raster viewport GPU silhouette pass). Cheap to call
    // every frame: only re-renders when something actually changed.
    void setSelectionOutlineParams(const SelectionOutlineParams& params);
    void clearSelectionOutline();
    // True once the outline pipelines + targets are live. The UI gates on
    // this so a missing SPIR-V / unsupported format degrades to the ImGui
    // CPU outline instead of silently losing the outline.
    bool hasGpuSelectionOutline() const;
    // Rendered-mode support: renders the selection mask standalone (scene
    // depth prepass + selected-instance mask) and reads the R8G8 mask back
    // (interleaved R,G per pixel; R = depth-tested visible, G = full
    // silhouette). The caller draws the boundary as an ImGui overlay on top
    // of the path-traced image, so this works over any render backend.
    // The camera comes from the CALLER: in Rendered mode this backend's own
    // m_camera is not updated (the render backend owns the camera), so using
    // it would freeze the outline at a stale view. Always renders a
    // PERSPECTIVE projection — the path tracer ignores orthographic cameras.
    // width/height may be smaller than the screen (the caller scales the
    // boundary runs back up). Returns false when raster geometry or the
    // outline pipelines are unavailable; caller then uses the CPU outline.
    // camAspect: the projection aspect of the DISPLAYED image (render
    // width/height, same convention as the gizmo overlay projection) — not
    // the readback target's aspect.
    // fullWidth/fullHeight size the GPU targets (keep them constant — e.g.
    // the screen size — so scale changes don't recreate resources);
    // maskWidth/maskHeight select the sub-region actually rendered and read
    // back (the caller scales the boundary runs back up).
    bool renderSelectionOutlineMaskReadback(const std::vector<std::string>& nodeNames,
                                            const Vec3& camEye, const Vec3& camLookAt,
                                            const Vec3& camUp, float camFovDeg,
                                            float camAspect,
                                            int fullWidth, int fullHeight,
                                            int maskWidth, int maskHeight,
                                            std::vector<uint8_t>& outMaskRG);
    // Targeted raster-instance transform refresh for the Rendered-mode
    // outline: updates ONLY the given nodes' raster instances (composed
    // world matrices, getTransformMatrix convention). Unlike
    // updateObjectTransform it never writes back to the scene objects —
    // that one calls setBaseTransform and would corrupt pivot-composed
    // transforms when fed a composed matrix.
    void setRasterInstanceTransformsForNodes(
        const std::vector<std::pair<std::string, Matrix4x4>>& nodes);
    void updateMeshTransform(uint32_t meshHandle, const Matrix4x4& transform) override;
    void rebuildAccelerationStructure() override;
    void showAllInstances() override;
    void updateSceneGeometry(const std::vector<std::shared_ptr<Hittable>>& objects, const std::vector<Matrix4x4>& boneMatrices) override;
    bool updateFlatMeshBLAS(const std::string& nodeName, const TriangleMesh* mesh) override;
    bool updateFlatMeshUVs(const TriangleMesh* mesh) override;
    void updateInstanceMaterialBinding(const std::string& nodeName, int oldMatID, int newMatID) override;
    void setVisibilityByNodeName(const std::string& nodeName, bool visible) override;
    void setRuntimeVisibilityByNodeName(const std::string& nodeName, bool visible);
    void updateGeometry(const std::vector<std::shared_ptr<Hittable>>& objects) override;
    bool updateTerrainBLASPartial(const std::string& nodeName, const TerrainObject* terrain);
    bool updateMeshBLASPartial(const std::string& nodeName, const std::vector<std::shared_ptr<Triangle>>& triangles);
    int64_t updateMeshBLASPartial(const std::string& nodeName,
                                  const std::vector<size_t>& dirtyIndices,
                                  const std::vector<std::pair<int, std::shared_ptr<Triangle>>>& meshEntries);
    // Append-only fast path for scatter/instance-add mutations: reuses existing BLASes and
    // only refits the TLAS + appends new HittableInstance TLAS records. Falls back to false
    // when topology shape changes in a way the incremental path cannot safely diff (removal,
    // solo-triangle / VDB structure churn, hair-only state, etc.) — caller must then run the
    // full updateGeometry path.
    bool tryAppendGeometryIncremental(const std::vector<std::shared_ptr<Hittable>>& objects);

    // ========================================================================
    // IBackend - Materials & Textures
    // ========================================================================
    void uploadMaterials(const std::vector<MaterialData>& materials) override;
    void uploadMaterialPrograms(const std::vector<uint32_t>& words) override;
    bool updateMaterial(uint32_t materialIndex, const MaterialData& material) override;
    void uploadHairMaterials(const std::vector<HairMaterialData>& materials) override;
    void uploadTerrainLayerMaterials(const std::vector<TerrainLayerData>& layers) override;
    int64_t uploadTexture2D(const void* data, uint32_t width, uint32_t height, uint32_t channels, bool sRGB, bool isFloat = false) override;
    // World environment (HDRI): RGBA float stored as R16G16B16A16_SFLOAT. Half
    // the bandwidth of RGBA32F, and 16F linear filtering is mandatory in Vulkan
    // while 32F filtering is optional (Mali). Values above 65504 are clamped;
    // `clampedTexels` reports how many. Other float uploads keep 32F: data
    // textures need the precision.
    int64_t uploadEnvironmentTexture(const float* rgba, uint32_t width, uint32_t height,
                                     uint64_t* clampedTexels = nullptr);
    int64_t uploadTexture3D(const void* data, uint32_t width, uint32_t height, uint32_t depth, uint32_t channels, bool isFloat = false) override;
    void destroyTexture(int64_t textureHandle) override;
    uint32_t resolveTextureHandle(int64_t texturePtr, int textureType = 0, bool forceLinear = false, bool preferSingleChannel = false) override;
    void releaseInactiveViewportTextureCache();
    virtual const char* sceneTextureOwnerScope() const { return "VulkanBackendAdapter"; }
    bool tryGetUploadedImageHandle(int64_t textureHandle, VulkanRT::ImageHandle& outImage) const;
    uint64_t textureCacheGeneration() const override { return m_textureCacheGeneration; }
    bool buildVulkanBackingRecord(int64_t textureHandle, VulkanBackingRecord& outBacking) const;
    void checkAndTrimVRAMThreshold();
    void registerSceneTextureUpload(TextureHandle sceneHandle, int64_t textureHandle);

    // In-place re-upload: write `data` into the existing VkImage at `textureID`,
    // provided width/height/format match. Used by the paint pipeline so that
    // vulkan_dirty textures don't destroy/create their VkImage every dab — which
    // both thrashes the allocator and forces the RT descriptor path even when
    // the active backend is raster-only. Returns false when the slot is missing
    // or dims/format diverge; caller should fall back to destroy + uploadTexture2D.
    bool updateTexture2DInPlace(int64_t textureID, const void* data,
                                uint32_t width, uint32_t height,
                                uint32_t channels, bool sRGB, bool isFloat = false);

    // Partial-rectangle re-upload. `data` is a tightly-packed regionW × regionH
    // buffer (no row padding) and is copied into the existing VkImage at the
    // specified offset. Returns false on slot/format mismatch — caller falls
    // back to updateTexture2DInPlace or full re-upload. Used by the paint
    // sync to avoid full-texture transfers when only a brush-sized dab
    // changed in CPU pixels.
    bool updateTexture2DRegion(int64_t textureID, const void* data,
                               uint32_t fullWidth, uint32_t fullHeight,
                               uint32_t channels, bool sRGB,
                               int32_t offsetX, int32_t offsetY,
                               uint32_t regionW, uint32_t regionH);

    // Device-to-device copy of an RGBA8 rectangle from a buffer that lives on
    // `vkDevice` (a simulation compute buffer) into the uploaded base colour
    // image of `texture` (GPU wet paint, Paint/WetPaintGpu.h). The buffer is a
    // full page: texel (x, y) at bufferOffset + (y * bufferRowTexels + x) * 4.
    // Returns 1 copied, 0 not resident here yet (retry later), -1 cannot be
    // done on this backend (other VkDevice, format) - use the host path.
    int copyDeviceBufferToTexture(const Texture* texture, void* vkDevice, void* vkBuffer,
                                  uint64_t bufferOffset, uint32_t bufferRowTexels,
                                  int32_t x, int32_t y, uint32_t w, uint32_t h,
                                  bool regenerateMips = true);
    // Copies between begin/end go into ONE command buffer, submitted without
    // waiting: barriers order it after the compute work queued before it and
    // before the frames queued after it (single queue). Before 2026-11-18 every
    // copy did waitIdle + submit + fence wait, i.e. waited for the frame in
    // flight once per surface and plane. The compute writer must have
    // SUBMITTED its work before endDeviceTextureCopies (SimulationComputeContext
    // ::submitAsync). A copy outside a batch is a batch of one.
    void beginDeviceTextureCopies();
    void endDeviceTextureCopies();

private:
    // Records mip 1..N regeneration into `cmd` for paint-style partial
    // updates: mip 0 is assumed to be in VK_IMAGE_LAYOUT_GENERAL (the layout
    // updateTexture2DInPlace/Region use for the buffer→image copy) and mip
    // 1..N in VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL (the steady state
    // outside paint). On exit, every mip is left in SHADER_READ_ONLY_OPTIMAL
    // so the very next sample sees the freshly-blitted chain. Only intended
    // for color-aspect 2D images created with TRANSFER_SRC + TRANSFER_DST +
    // SAMPLED usage flags (uploadTexture2D's mip-chain path).
    void regenerateMipChainAfterPartialUpdate(VkCommandBuffer cmd, const VulkanRT::ImageHandle& img);
    // Open device texture copy batch (begin/endDeviceTextureCopies); the
    // command buffer is begun at its first copy.
    bool m_textureCopyBatchOpen = false;
    VkCommandBuffer m_textureCopyCmd = VK_NULL_HANDLE;

public:
    // Material State Field bridge: the scene layer installs a resolver that maps
    // an object name to its burn/heat mask (bindless index + packed char colour
    // and molten emission). Kept here rather than next to the member it writes,
    // so the member block's access specifier stays untouched.
    void setMaterialStateFieldMaskResolver(
        std::function<bool(const std::string&, uint32_t&, uint32_t&)> resolver) {
        m_msfMaskResolver = std::move(resolver);
    }

    // Per-frame entry point for the bridge. The other refresh call sites are all
    // event driven (scene rebuild, material assignment, hair append) and none of
    // them fire again once a simulation starts — but an MSF field only comes into
    // existence after the sim runs, i.e. long after the last such event. Without
    // this the resolver is installed and never consulted. Cheap in the steady
    // state: it re-resolves names but only re-uploads the instance SSBO when a
    // mask index or packed colour actually changed.
    void syncMaterialStateFieldBindings();

    // ========================================================================
    // IBackend - Rendering
    // ========================================================================
    void setRenderParams(const RenderParams& params) override;
    void setCamera(const CameraParams& camera) override;
    void syncCamera(const Camera& cam) override;
    void setTime(float time, float deltaTime) override;
    void updateInstanceTransforms(const std::vector<std::shared_ptr<Hittable>>& objects) override;
    bool isUsingTLAS() const override;
    std::vector<int> getInstancesByNodeName(const std::string& nodeName) const override;
    void updateInstanceTransform(int instance_id, const float transform[12]) override;
    void updateObjectTransform(const std::string& nodeName, const Matrix4x4& transform) override;
    void setStatusCallback(std::function<void(const std::string&, int)> callback) override;
    void* getNativeCommandQueue() override;
    void renderPass(bool accumulate = true) override;
    void setViewportMode(ViewportMode mode) override;
    ViewportMode getViewportMode() const override;
    bool supportsViewportMode(ViewportMode mode) const override;
    bool updateInteractiveMesh(const std::string& nodeName,
                               const std::vector<std::shared_ptr<Triangle>>& triangles) override;
    // Refit a flat (direct SoA) mesh's RT BLAS straight from its DNA SoA, found by node name — no
    // per-face Triangle facades (a flat mesh has none, so updateInteractiveMesh's facade-list path
    // can't reach it). Used by the physics per-mesh deform refit for rigid-on-flat. Returns false
    // (mesh/BLAS not found, or not an indexed solo BLAS) so the caller can fall back to a rebuild.
    bool refitFlatMeshBLAS(const std::string& nodeName);
    // Refresh existing flat BLASes. The frame owner must refresh the TLAS once afterwards.
    bool refitFlatMeshBlasBatch(const std::vector<std::string> &nodes);
    bool updateRasterMeshFromTriangles(const std::string& nodeName,
                                       const std::vector<std::shared_ptr<Triangle>>& triangles);
    // Refit a flat (direct SoA) mesh's raster vertices straight from its DNA SoA — no per-face
    // Triangle facades (a flat mesh has none). Uses the same efficient dirty-range upload as
    // updateRasterMeshFromTriangles so a sculpt dab stays realtime in Solid without a full
    // buildRasterGeometry (which early-outs on an unchanged scene generation anyway).
   // bool updateRasterMeshFromMeshSoA(const std::string& nodeName, const TriangleMesh* mesh) override;
    bool patchRasterMeshTriangles(const std::string& nodeName,
                                  const std::vector<size_t>& dirtyIndices,
                                  const std::vector<std::pair<int, std::shared_ptr<Triangle>>>& meshEntries);
    bool cloneRasterObjects(const std::vector<RasterObjectClone>& clones) override;
    bool cloneRtObjectByNodeName(const std::string& sourceNodeName,
                                 const std::string& newNodeName,
                                 const std::shared_ptr<Hittable>& representativeSource,
                                 const Matrix4x4& transform);
    void buildRasterGeometry(const std::vector<std::shared_ptr<Hittable>>& objects);
    bool refreshRasterScatterInstances();
    bool refreshRtScatterInstances();
    // Plants the world's ledger hides or gives back (InstanceManager::
    // updateScatterVisibility): only masks change. False: the copy is older than
    // the scatter, lay its rows out again with the refresh above.
    bool applyRasterScatterVisibility();
    bool applyRtScatterVisibility();
    // Objects born or removed while the world runs, in the ray traced copy
    // (package W3). False: build the copy in full.
    bool applyRtSpawns(const LiveWorld::SpawnChanges::Batch& batch,
                       const std::vector<std::shared_ptr<Hittable>>& objects);
    void setRasterScatterPaintActive(bool active);
    void syncRasterInstanceTransforms(const std::vector<std::shared_ptr<Hittable>>& objects);
    void syncRasterSkinnedVertices(const std::vector<std::shared_ptr<Hittable>>& objects,
                                   const std::vector<Matrix4x4>& boneMatrices);
    // The raster copy was refit in place for an edit that moved the scene
    // generation from -> to. Adopt `to` only if the cache was exactly at `from`
    // -- any other bump in between still needs the full build.
    bool adoptRasterGeometryGeneration(uint64_t fromGeneration, uint64_t toGeneration) {
        if (m_rasterMeshes.empty() || m_rasterBuiltGeometryGeneration != fromGeneration) return false;
        m_rasterBuiltGeometryGeneration = toGeneration;
        m_rasterBuiltGenSource = "in_place_mesh_edit";
        return true;
    }
    // The same for objects that were born or removed (VulkanViewportBackend::
    // applyRasterSpawns). Everything else on screen is as before, so temporal
    // history and shadow tiles stay valid: see rasterHistoryGeneration().
    bool adoptRasterSpawnGeneration(uint64_t fromGeneration, uint64_t toGeneration) {
        if (!adoptRasterGeometryGeneration(fromGeneration, toGeneration)) return false;
        m_rasterSpawnGenerations += toGeneration - fromGeneration;
        m_rasterBuiltGenSource = "scene_spawns";
        return true;
    }
    // Moves with every change of the raster copy except births and removals.
    uint64_t rasterHistoryGeneration() const {
        return m_rasterBuiltGeometryGeneration - m_rasterSpawnGenerations;
    }
    // Raster-only invalidation: the next buildRasterGeometry runs even though
    // the scene generation did not move. Meshes are torn down by that build.
    void invalidateRasterGeometryCache(const char* reason) {
        m_rasterBuiltGeometryGeneration = 0;
        m_rasterBuiltGenSource = reason;
    }
    bool hasValidRasterCache(uint64_t sceneGeometryGeneration) const override {
        return !m_rasterMeshes.empty() && m_rasterBuiltGeometryGeneration == sceneGeometryGeneration;
    }
    bool geometryHasPointiness() const override { return m_geometryBuiltWithPointiness; }
    bool geometryHasAttributes() const override { return m_geometryBuiltWithAttributes; }
    void renderProgressive(void* outSurface, void* outWindow, void* outRenderer,
                           int width, int height, void* outFramebuffer, void* outTexture) override;
    void downloadImage(void* outPixels) override;
    bool getDenoiserFrame(DenoiserFrameData& frame, bool useAuxiliary = true, bool includeColor = true) override;
    bool getDenoiserFrameGPU(DenoiserFrameDataGPU& frame, bool useAuxiliary = true) override;
    // GPU-native stylize (no CUDA): upload the graded surface to an SSBO, run the
    // stylize compute over the resident AOV images, download. Returns false → CPU fallback.
    bool applyStylizeGPU(void* surface,
                         const StylizeGPU::KernelParams& params,
                         const StylizeCore::StyleProfileCore& profile) override;
    int getCurrentSampleCount() const override;
    bool isAccumulationComplete() const override;
    bool needsViewportRender() const override {
        if (shouldUseInteractiveViewport()) {
            return m_interactiveViewport.dirty || rayFusionProbeUpdatesPending() ||
                   m_interactiveViewport.presentationPending || rasterTaaPending() ||
                   rayFusionSkinnedRefitsPending() ||
                   acousticGpuPending();
        }
        return m_currentSamples < m_targetSamples || m_tonemapRefreshPending || acousticGpuPending();
    }

    // ========================================================================
    // IBackend - Environment
    // ========================================================================
    void setEnvironmentMap(int64_t hdrTextureHandle) override;
    void setSkyParams() override;
    void setLights(const std::vector<std::shared_ptr<Light>>& lights) override;
    void setWorldData(const void* worldData) override;
    void updateVDBVolumes(const std::vector<GpuVDBVolume>& volumes) override;
    void updateGasVolumes(const std::vector<GpuGasVolume>& volumes) override;

    // Internal helper to sync instance transforms efficiently
    void syncInstanceTransforms(const std::vector<std::shared_ptr<Hittable>>& objects, bool force_rebuild_cache = false);

    // ========================================================================
    // IBackend - Utility
    // ========================================================================
    void waitForCompletion() override;
    void resetAccumulation() override;
    // Same flag the debug-view and acoustic-surface edits already raise.
    void requestPresentRefresh() override { m_tonemapRefreshPending = true; }
    uint64_t accumulationEpoch() const override { return m_accumulationEpoch; }
    VulkanRT::VolumePerformanceStats getVolumePerformanceStats(bool synchronize = true);
    void resetVolumePerformanceStats(bool enabled = true,
                                     const VulkanRT::VolumeInstrumentationRegion& region = {});
    VulkanRT::InstancePreparationStats getInstancePreparationStats() const;
    // Volume light cache (docs/dev/VOLUME_LIGHT_CACHE.md).
    struct VolumeLightCacheStatus {
        struct Slot { int slot = -1; int dims[3] = {0, 0, 0}; uint64_t bytes = 0; bool keyed = false; };
        uint64_t buffer_bytes = 0;
        uint64_t used_bytes = 0;
        uint32_t channels = 0;
        uint64_t header_publishes = 0;
        std::vector<Slot> slots;
    };
    VolumeLightCacheStatus volumeLightCacheStatus() const;
    // Re-derive the cache header from the last published volume slots (after a
    // settings change). Forces every slot to refill.
    void refreshVolumeLightCache();
    // Re-upload the world buffer after a volume march LOD change.
    void refreshVolumeMarchLod();
    // Procedural sphere cloud (one AABB BLAS): live records and pool capacity.
    uint64_t proceduralSphereRecordCount() const { return m_foamSphereRecords.size(); }
    uint32_t proceduralSpherePoolCapacity() const { return m_foamSpherePoolCapacity; }
    float getMillisecondsPerSample() const override;

    // ========================================================================
    // Vulkan-specific access
    // ========================================================================
    VulkanRT::VulkanDevice* getVulkanDevice() { return m_device.get(); }
    void setPresentationTier(RenderPresentationTier tier);
    nlohmann::json presentationStatus() const;
    bool wantsDirectRtPresentation() const;
    void setDirectRtSamplesPerFrame(uint32_t samples);
    uint32_t directRtSamplesPerFrame() const { return m_directRtSamplesPerFrame; }
    uint32_t lastDirectRtSamplesPerFrame() const { return m_lastDirectRtSamplesPerFrame; }
    bool hasDirectRtGeometry() const;
    void enterDirectRtPresentation();
    bool directRtPresenting() const { return m_directRtPresenting; }
    void failDirectRtPresentation(std::string reason);
    bool allowsPresentationRayFusionAS() const;
    bool rayFusionSkinnedRefitsPending() const;
    void prepareRasterSkinnedMotionHistory();
    void recordRasterSkinnedMotionHistory(VkCommandBuffer cmd);
    void commitRasterSkinnedMotionHistory(bool submitted);
    bool setRayGpuTimingCapture(bool enabled, std::string& error);
    VulkanRT::RayGpuTimingSnapshot rayGpuTimingCaptureStats();
    bool rayGpuTimingCaptureEnabled();
    // Live dense-gas grids this backend holds its OWN copy of, because it does
    // not own the simulation compute device. See m_denseGasBuffers.
    std::size_t denseGasMirrorBufferCount() const { return m_denseGasBuffers.size(); }

    // One row per TLAS volume instance, in TLAS (= customIndex) order, joined
    // with what the binding-9 SSBO holds for that slot. Diagnostic only
    // (render.volume_slots); values, no handles.
    struct VolumeSlotDiag {
        int slot = -1;
        int stable_key = 0;          // backend-local object identity; a change = new object
        std::string name;
        int vdb_id = -1;             // resource handle; churns by design (see m_volumeStableKeys)
        bool published = false;      // SSBO was last laid out with THIS object in THIS slot
        bool packet_order = false;   // no TLAS mapping (raster viewport): no object identity
        bool has_contents = false;   // slot < uploaded instance count
        int  is_active = 0;
        int  source_type = -1;       // VkVolumeInstance::source_type
        int  volume_type = -1;
        bool has_density = false;    // vdb_grid_address != 0
        bool has_temperature = false;// vdb_temp_address != 0 (SDF: foam rides this)
        int density_device_local = -1; // -1 unknown, 0 host heap, 1 device-local heap
        int temperature_device_local = -1;
        // Surface material resolution as the shader will read it: the 1-based
        // iso material slot (0 = built-in dielectric), and whether the
        // material-coordinate / per-substance composition fields have an
        // address on THIS device. RT and raster are separate devices.
        float iso_material_slot = 0.0f;
        bool has_uvw = false;
        bool has_composition = false;
        int uvw_dim[3] = {0, 0, 0};
        int emission_mode = 0;
        bool color_ramp_enabled = false;
        float blackbody_intensity = 0.0f;
        float temperature_scale = 0.0f;
        float temperature_min = 0.0f;
        float temperature_max = 0.0f;
        float aabb_min[3] = {0, 0, 0};
        float aabb_max[3] = {0, 0, 0};
    };
    std::vector<VolumeSlotDiag> describeVolumeSlots() const;
    // Diagnostic: the per-substance composition cell (slot A, slot B, weight B)
    // a surface shader would read at `world`, read back from THIS device's own
    // buffer through the published address. Tells "the data never reached this
    // device" apart from "the shader reads it wrong" (2026-11-04, RayFusion).
    struct SurfaceCompositionProbe {
        bool found = false;          // a surface slot with a composition address
        bool has_buffer = false;     // the address resolves into a buffer we own
        int slot = -1;
        int vdb_id = -1;
        int cell[3] = {0, 0, 0};
        float values[3] = {0, 0, 0};
        uint64_t address_offset = 0; // composition address - buffer address
        uint64_t uvw_bytes = 0;      // where the composition should start
    };
    SurfaceCompositionProbe probeSurfaceComposition(const float world[3]) const;
    uint64_t volumeUploadSerial() const { return m_device ? m_device->m_volumeUploadSerial : 0; }
    // Materials the raster SDF/material-preview shaders index (pc.materialMeta.x):
    // a surface material slot past this count shades as the built-in dielectric.
    uint32_t previewBoundMaterialCount() const {
        return m_interactiveViewport.materialPreviewBoundMaterialCount;
    }

    /**
     * @brief Upload Atmosphere LUT host arrays into Vulkan images and bind to descriptor slot 8
     * @param lut Pointer to AtmosphereLUT (may be nullptr)
     */
    void uploadAtmosphereLUT(const AtmosphereLUT* lut);
    bool generateAtmosphereLUTGPU(const WorldData* worldData);
    // ★★★★ "Bu adapter'in LUT'u BU dunyadan mi uretildi?" `World::needsLUTUpdate()`
    //   tek ve paylasilan bir bayrak; iki adapter (RT + raster viewport) ayri
    //   VkDevice'ta oldugu icin ilk uretip bayragi temizleyen otekini bayat
    //   birakiyordu. Cagiran, kisitlama (throttle) kararini verdikten SONRA sorar.
    bool atmosphereLutStale(const WorldData& wd) const;
    // Aerial froxel: schedules a rebuild when the camera plane or the medium
    // (atmosphere block, fog, aerial toggle, LUT availability) changed since the
    // last one. Returns whether this frame may read the atlas. The caller then
    // records the dispatch (VulkanDevice::recordAerialFroxelPass) into its
    // frame command buffer BEFORE the pass that reads it.
    // world_buffer_reads_flag: the RT raygen reads "froxel readable" from the
    // world buffer, so a flip re-uploads it. RayFusion passes the flag as a
    // push constant instead and must not re-upload mid-frame.
    bool syncAerialFroxel(const CameraImagePlane& plane, bool world_buffer_reads_flag = true);
    bool aerialFroxelAvailable() const { return m_device && m_device->hasAerialFroxel(); }
    uint64_t aerialFroxelDispatchCount() const {
        return m_device ? m_device->m_aerialFroxelDispatchCount : 0;
    }
    bool aerialFroxelActive() const { return m_aerialFroxelActive; }
    bool atmosphereLutReady() const { return m_atmosphereLutReady; }
    static uint64_t atmosphereLutSignature(const WorldData& wd);

    // ── Clouds (docs/dev/ATMOSPHERE_CLOUDS.md) ───────────────────────────
    // The cloud authority does not live in WorldData (a POD shared with
    // CUDA), so it arrives through its own call from the same world-sync
    // funnel (Main.cpp syncVulkanWorldToBackend). Building resources is
    // lazy: a clear-sky scene generates nothing.
    void setCloudState(const atmosphere::CloudState& clouds, float time_seconds, const Vec3& drift_m,
                       const Vec3& wind_mps);
    void recordCloudScenePass(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                             float depthA, float depthB, float depthC);
    bool cloudSceneDepthAvailable() const {
        return m_device && m_device->m_cloudScenePipeline != VK_NULL_HANDLE;
    }
    Backend::CloudParamsGPU cloudParamsGPU() const;
    nlohmann::json sampleLensWeather();
    void updateLensWeather(const Camera& camera);
    // Synchronous measurement (world.sample_clouds). Builds the textures on
    // demand, so a query works with clouds off (and measures 0).
    bool sampleClouds(uint32_t mode, uint32_t steps, const std::vector<Backend::CloudQueryGPU>& queries,
                      std::vector<float>& out, std::string& why);
    bool cloudResourcesAvailable() const { return m_device && m_device->hasCloudResources(); }
    bool cloudNoiseReady() const { return m_device && m_device->m_cloudNoiseReady; }
    bool cloudWeatherReady() const { return m_device && m_device->m_cloudWeatherHash != 0; }
    uint64_t cloudNoiseGenerations() const { return m_device ? m_device->m_cloudNoiseGenerations : 0; }
    uint64_t cloudWeatherGenerations() const { return m_device ? m_device->m_cloudWeatherGenerations : 0; }
    uint64_t cloudSampleDispatches() const { return m_device ? m_device->m_cloudSampleDispatches : 0; }
    uint64_t cloudNearStateDispatches() const { return m_device ? m_device->m_cloudNearStateDispatches : 0; }
    uint64_t cloudStateRevisionsSeen() const { return m_cloudStateUpdates; }
    // Local fog envelope in the cell map: uploaded revision (0 = none), uploads.
    uint64_t cloudFogRevision() const { return m_device ? m_device->m_cloudFogRevision : 0; }
    uint64_t cloudFogUploads() const { return m_device ? m_device->m_cloudFogUploads : 0; }
    // Storm cell volumes on this device (world.cloud_stats backends[].volumes).
    bool cloudVolumePipelineReady() const { return m_device && m_device->m_cloudVolumePipeline != VK_NULL_HANDLE; }
    uint32_t cloudVolumeAtlasSlots() const { return m_device ? m_device->m_cloudVolumeSlots : 0; }
    uint64_t cloudVolumeGenerations() const { return m_device ? m_device->m_cloudVolumeGenerations : 0; }
    uint64_t cloudVolumeAllocations() const { return m_device ? m_device->m_cloudVolumeAllocations : 0; }
    uint32_t cloudVolumeLastRepaints() const { return m_device ? m_device->m_cloudVolumeLastRepaints : 0; }
    bool cloudRtRendering() const { return m_cloudRtRendering; }
    void setInteractiveViewportMatcap(int64_t textureID);
    void setInteractiveViewportMatcapPreset(int preset);

    // Full teardown for New/Open project workflows. Destroys the interactive
    // viewport descriptor set (so its binding-1 texture array no longer holds
    // soon-to-be-dead VkImageViews) and then runs rebuildAccelerationStructure
    // to purge m_uploadedImages / BLAS / TLAS / raster meshes. Safe to call on
    // any VulkanBackendAdapter; the next frame will recreate interactive
    // viewport resources and backfill textures from the fresh project.
    void resetForProjectReload();
    struct RtShadowCoverage {
        uint32_t primaryLight = 0;    // maskenin meta.w'si; raporlama icin
        uint32_t sceneLightMask = 0;  // bit i = i. GORUNUR sahne isigi kapsandi
        Vec3 toLight{ 0.0f, 1.0f, 0.0f };
    };

    // The viewport device keeps its scene AS (GBs on a large scene) resident on
    // the SAME GPU the render backend is about to fill. While the viewport shows
    // Rendered nothing traces it. Small structures may remain suspended until
    // revalidation on return. Owned by the frame loop's mode
    // transition, not by setViewportMode: in Rendered the dedicated viewport
    // backend is never told the mode changed.
    void yieldRayFusionSceneAS(bool allowReuse = false);
    void reclaimRayFusionSceneAS();
    bool isRayFusionSceneASYielded() const;

    // RayFusion step 2: acceleration structure residency in the raster viewport.
    // The device was already created with preferHardwareRT; what was missing is
    // that nothing on this side ever built a BLAS.
    bool ensureRayFusionSceneAS();
    // Re-fits the skinned BLASes of the RayFusion scene AS over the vertices
    // the skinning compute wrote this frame. Called from inside
    // ensureRayFusionSceneAS; separate so the gate it implements is readable.
    void refreshRayFusionSkinnedBLAS();
    // The ONE place m_rasterSkinGeneration moves. Every skinning path calls
    // this with the bone matrices it just applied; the generation advances only
    // when that pose differs from the last one, so a held pose costs a hash of
    // a few KB instead of a BLAS refit plus a TLAS rebuild plus a drain.
    void noteSkinnedPose(const std::vector<Matrix4x4>& boneMatrices);

protected:
    bool updateRasterMeshFromTrianglesImpl(const std::string& nodeName,
                                           const std::vector<std::shared_ptr<Triangle>>& triangles);
    bool patchRasterMeshTrianglesImpl(const std::string& nodeName,
                                      const std::vector<size_t>& dirtyIndices,
                                      const std::vector<std::pair<int, std::shared_ptr<Triangle>>>& meshEntries);
    void buildRasterGeometryImpl(const std::vector<std::shared_ptr<Hittable>>& objects);
    void syncRasterInstanceTransformsImpl(const std::vector<std::shared_ptr<Hittable>>& objects);
    void setVisibilityByNodeNameImpl(const std::string& nodeName, bool visible, bool defer_rt);
    void syncRasterSkinnedVerticesImpl(const std::vector<std::shared_ptr<Hittable>>& objects,
                                       const std::vector<Matrix4x4>& boneMatrices);
    virtual bool shouldUseInteractiveViewportImpl() const;
    virtual bool ensureInteractiveViewportResourcesImpl(const std::string& shaderDir, int width, int height);
    virtual void destroyInteractiveViewportResourcesImpl(bool keepPipeline = false);
    virtual void renderInteractiveViewportImpl(void* outSurface, int width, int height, void* outFramebuffer, void* outTexture);
    // Dedicated viewport backends with asynchronous frame slots override this
    // before mutating single-copy raster buffers/descriptors.
    virtual void drainInteractiveViewportInFlight(const char* reason = "unspecified") {}

    // ★★★ Atmosfer LUT compute hatti HER IKI yolun da ihtiyaci.
    //   Eskiden yalnizca renderProgressiveImpl'in RT tembel init blogunda
    //   kuruluyordu; o blok Solid/Matcap/MaterialPreview'da ERKEN DONULDUGU
    //   icin hic calismiyordu. Viewport backend'i AYRI bir adapter ve AYRI bir
    //   VulkanDevice tutuyor, yani etkilesimli modda hat hicbir zaman var
    //   olmadi ve her Physical Sky duzenlemesi CPU LUT'una dusuyordu.
    bool ensureAtmosphereLUTPipeline(const std::string& shaderDir);
    // Bir kez denenir: dosya yoksa ya da derleme basarisizsa her karede tekrar
    // denemek log'u doldurur ve dosya sistemine bakar.
    bool m_atmosphereLutPipelineAttempted = false;
    // Independent of the LUT pipeline: height fog needs the froxel in every
    // world mode, the LUT only in Nishita.
    bool ensureAerialFroxelPipeline(const std::string& shaderDir);
    bool m_aerialFroxelPipelineAttempted = false;
    bool ensureCloudPipelines(const std::string& shaderDir);
    bool syncCloudResources();
    bool m_cloudPipelineAttempted = false;
    atmosphere::CloudState m_cachedClouds;
    float m_cloudTime = 0.0f;
    Vec3 m_cloudDrift = Vec3(0.0f, 0.0f, 0.0f);
    Vec3 m_cloudWind = Vec3(0.0f, 0.0f, 0.0f);
    Vec3 m_cloudNearCamera = Vec3(1e30f, 1e30f, 1e30f);  // camera of the last near-drop state
    bool m_cloudStateSet = false;
    uint64_t m_cloudStateUpdates = 0;
    uint64_t m_cloudFogRevisionSeen = 0;     // local fog map revision of the last setCloudState
    bool m_cloudRtRendering = false;   // last render flag published to the RT params
    // RayFusion cloud layer bookkeeping (recordCloudRasterPass).
    bool m_cloudRasterWritten = false;     // sky pass reads binding 25 this frame
    bool m_cloudShadowBound = false;       // material-preview bindings 26/27 written
    VkDescriptorSet m_cloudBoundPreviewSet = VK_NULL_HANDLE;   // set that holds 25-27
    bool m_cloudRasterHistoryValid = false;
    uint64_t m_cloudRasterKey = 0;
    uint32_t m_cloudRasterFrame = 0;
    Backend::CloudRasterFrameGPU m_cloudRasterPrev{};
    Vec3 m_cloudRasterPrevDrift = Vec3(0.0f, 0.0f, 0.0f);
public:
    void recordCloudRasterPass(VkCommandBuffer cmd, uint32_t width, uint32_t height);
    bool cloudRasterWritten() const { return m_cloudRasterWritten; }
    void setMotionAovOptions(bool enabled, bool haltonJitter);
    // Synchronous readback of the RT (raster=false) or raster TAA motion image.
    bool sampleMotionImage(bool raster, VulkanRT::MotionImageSummary& out);
    // Motion AOV (RT_REALTIME_DENOISE_UPSCALE_PLAN.md B2), VulkanMotionAov.cpp.
    void getMotionAovStatus(VulkanRT::MotionAovStatus& out) const;
    VulkanRT::RealtimeDenoiserStats realtimeDenoiserStats(bool synchronize = true);
    void configureRealtimeDenoiser(const VulkanRT::RealtimeDenoiserSettings& settings,
        bool moving);
    bool realtimeDenoiserOwnsViewport() const;
    bool configureUpscale(const VulkanRT::UpscaleSettings& settings, bool moving,
                          bool renderVisible = true);
    VulkanRT::UpscaleStats upscaleStats(bool synchronize = true);
protected:
    uint64_t m_aerialFroxelInputHash = 0;    // inputs of the last scheduled build, 0 = none
    bool m_aerialFroxelActive = false;       // last syncAerialFroxel() answer
    int m_aerialFroxelFlagUploaded = -1;     // aerialFroxelReady in the last world upload

    // Material preview binding 5 (sahne isiklari) + binding 6 (onizleme sahne
    // globalleri).
    //
    // ★★★ KAYIT BASLAMADAN once cagrilmali: bir descriptor set'i, ucusta olan
    //   bir komut tamponu onu kullaniyorken guncellemek gecersizdir. Fonksiyon
    //   degisim varsa kendisi drain ediyor.
    //
    // ★★★ TABAN SINIFTA, bilerek: material preview hattinin IKI kurulumu var
    //   (VulkanBackendAdapter ve VulkanViewportBackend kendi descriptor
    //   set'ini kuruyor). Bu fonksiyonu yalnizca birine koymak, otekinde
    //   binding 5/6'nin HIC yazilmadigi -- yani shader'in yazilmamis bir
    //   descriptor'u statik olarak kullandigi -- bir set birakirdi.
    void updateMaterialPreviewSceneLightBindings();
    void updateMaterialPreviewProgramBinding();
    bool ensureMaterialPreviewShadowResources(const std::string& shaderDir);
    void destroyMaterialPreviewShadowResources();
    bool ensureMaterialPreviewIblResources(const std::string& shaderDir);
    bool ensureMaterialPreviewFrameUniform();
    void recordMaterialPreviewFrameUniform(VkCommandBuffer cmd, const Matrix4x4& view);
    void destroyMaterialPreviewFrameUniform();
    // Physical Sky has no source image, so one is baked from the canonical
    // world before the IBL builder runs. Signature-gated: an unchanged sky
    // costs a comparison, not a dispatch.
    bool packPreviewWorldUniforms(float* worldColor, float* worldParams,
                                 float* worldSun, float* atmosphereA,
                                 float* atmosphereB) const;
    bool ensureIrradianceStaging();
    bool ensureWorldSkyCaptureResources(const std::string& shaderDir);
    bool refreshWorldSkyCapture(uint64_t& signature);
    void refreshMaterialPreviewIbl();
    void destroyMaterialPreviewIblResources();
    bool bindMaterialPreviewIblDescriptors(VkDescriptorSet set,
                                           const VulkanRT::ImageHandle& fallback);
    bool getMaterialPreviewIblStatus(MaterialPreviewIblStatus& out) const override;
    bool getRasterTaaStatus(RasterTaaStatus& out) const override;
    virtual bool rasterTaaPending() const;
    bool ensureRasterObjectMotionImage(uint32_t width, uint32_t height);
    void destroyRasterObjectMotionImage();
    // Water V4 (W2b): this frame's shadow cascades of one directional light,
    // by GPU light index. False (with sunShadowSource = why) if it has none.
    bool waterSunCascades(uint32_t gpuLightIndex, Water::WaterSkyLighting& out) const;



    bool prepareRealtimeDenoiser(int sample);


    void syncUpscaleFrame(uint32_t width, uint32_t height, bool resourcesReady);
    void releaseUpscaleResources();
    bool upscaleSlotValid(uint32_t slot) const;
    bool submitRealtimeTrace(uint32_t slot, uint32_t width, uint32_t height,
        const std::function<void(VkCommandBuffer)>& prepass, uint32_t& traceSamples);

    // RayFusion probe field, step 1a. The producer is still the sky bake; only
    // the pipe the ambient value travels through has changed.
    bool ensureMaterialPreviewProbeResources();
    void setMaterialPreviewProbeSource(const float* equirectRgba, uint32_t width,
                                       uint32_t height, uint64_t signature);
    void serviceMaterialPreviewProbeField();
    void applyMaterialPreviewProbeAutoFit(const RayFusionSceneASStatus& asStatus);
    bool bindMaterialPreviewProbeDescriptors(VkDescriptorSet set);
    bool getRayFusionProbeStatus(RayFusionProbeStatus& out) const override;
    void setRayFusionProbeProducer(bool traced) override;
    bool setRayFusionProbeBounce(bool enabled) override;
    bool setRayFusionProbeOverlay(bool enabled) override;
    bool setRayFusionProbeFollowCamera(bool enabled) override;
    bool setRayFusionProbeGrid(const RayFusion::GridRequest& request,
                               std::string& error) override;
    bool rayFusionProbeUpdatesPending() const;
    bool rayFusionProbeOverlayRequested() const;
    std::vector<RayFusion::ProbeMarker> rayFusionProbeMarkers() const;
    void setRayFusionProbeOverlayResult(bool ready, uint32_t count, const std::string& reason);
    uint64_t prepareRayFusionBounce();
    RayFusion::BounceStatus rayFusionBounceStatus() const;
    RayFusion::BounceCounters rayFusionBounceCounters() const;
    bool rayFusionBounceBuffers(VulkanRT::BufferHandle (&buffers)[4]) const;
    bool getRayFusionHitInstances(std::vector<RayFusion::HitInstance>& out) const;
    bool rayFusionAcousticGeometry(audio::AcousticGpuGeometry& out) const;
public:
    bool setAcousticSurface(audio::AcousticSurfaceBatch batch);
    void disableAcousticSurface();
    std::string acousticSurfaceError() const;
    audio::AcousticGpuGeometry acousticGpuGeometry() const;
    bool queueAcousticGpu(audio::AcousticGpuBatch batch, const std::string& revision);
    bool pollAcousticGpu(audio::AcousticGpuCompletion& result);
    void cancelAcousticGpu();
    std::string acousticGpuError() const;
    bool acousticGpuPending() const;
protected:
    void serviceAcousticGpuIdle();
    // ★★★ Emissive geometriyi orneklenebilir bir isik listesine cevirir, ve
    //   TLAS'a giren instance kumesinin TAM AYNISINDAN kurar: gizli ya da cap
    //   ile elenmis bir instance'i isik saymak, golge isininin bulamadigi --
    //   yani hicbir seyin engelleyemedigi -- bir isik uretirdi.
    // `materialInNee`: malzeme ID'si basina tek sayim bayragi. 1 ise o
    // malzemenin emission'i listede TAM temsil ediliyor ve yarim kure isini onu
    // EKLEMEMELI -- bu bayrak olmadan ayni isik iki kez sayilirdi.
    bool getRayFusionEmissiveTriangles(std::vector<RayFusion::EmissiveTriangle>& out,
                                       std::vector<uint8_t>& materialInNee,
                                       RayFusion::BounceStatus& status) const;
    void destroyRayFusionBounce();
    void destroyMaterialPreviewProbeResources();

    bool rebuildRayFusionTLAS();
    // RayFusion step 1b-alpha: the probe PRODUCER now traces. The consumer
    // (probe_field.glsl) is deliberately untouched -- that is what makes any
    // visible difference attributable to the producer and nothing else.
    bool ensureRayFusionProbeTraceResources(uint32_t capacity);
    bool traceRayFusionProbes(const float* origins, uint32_t probeCount,
                              std::vector<RayFusion::ProbeTexel>& out);
    bool getRayFusionProbeTraceStatus(bool& supported, double& lastMs,
                                      uint64_t& dispatches, uint64_t& probesTraced,
                                      std::string& reason) const;
    void destroyRayFusionProbeTraceResources();
    // Raw environment radiance (prefiltered mip 0), for producers that do their
    // own cosine integral. Exposed as a view+sampler so the IBL resource type
    // stays private to its own translation unit.
    bool getMaterialPreviewEnvRadiance(VkImageView& view, VkSampler& sampler) const;
    bool getRayFusionSceneASStatus(RayFusionSceneASStatus& out) const override;
    void destroyRayFusionSceneAS();
    void prepareMaterialPreviewShadowFrame(bool currentFrustum = false);
    void updateMaterialPreviewShadowWorldBindings();
    void recordMaterialPreviewShadowPass(VkCommandBuffer cmd);
    void recordMaterialPreviewSkyPass(VkCommandBuffer cmd, const Matrix4x4& view,
                                      uint32_t width, uint32_t height);
    bool ensureMaterialPreviewTransmissionResources(uint32_t width, uint32_t height);
    void destroyMaterialPreviewTransmissionResources();
    void prepareMaterialPreviewTransmissionThickness(VkCommandBuffer cmd);
    // ★★★★★ Replay gecisinin ISI VAR MI. Kapisi bugune kadar yalnizca
    //   "kaynak kuruldu mu" idi, yani gecis HER material sahnesinde kosuyordu:
    //   butun sahne, tam materyal pipeline'indan IKINCI kez. Olculdu 2026-09-09,
    //   camsiz bir bitki sahnesi: 160,9 ms, karenin %40'i, ekranda SIFIR fark.
    //   Is ancak (a) bagli materyallerden biri gecirgense ya da (b) sahnede
    //   hacim varsa vardir -- SDF yuzeyi ve hacim gecisleri bu replay'in ICINDE
    //   kaydediliyor ve ikisi de m_volumeCount>0 kapisina bakiyor.
    //   ★ ONBELLEKLENMIYOR, her kare materyal tablosu taraniyor: birkac yuz
    //   kayit, mikrosaniyeler. Bir bayrak tutmak bu depoda tanidik bir sessiz
    //   ariza uretirdi -- bayat `false` = CAM KAYBOLUR, ve kimse bunu bug diye
    //   raporlamaz. Bkz. feedback_cached_material_id_needs_a_generation.
    bool materialPreviewTransmissionHasWork() const;
    // Replay atlandiginda BIR KEZ kosar: tuketici 17/18 numarali baglantilari
    // kosulsuz orneklendiriyor ve bu goruntulere bugune kadar YALNIZCA replay
    // yaziyordu. Hic yazilmamis bir goruntuyu ornekleyip transmission=0 ile
    // carpmak guvenli DEGILDIR (0 * NaN = NaN).
    void initMaterialPreviewTransmissionSnapshot(VkCommandBuffer cmd);
    void recordMaterialPreviewTransmissionPass(VkCommandBuffer cmd,
                                               const Matrix4x4& viewProj,
                                               const Matrix4x4& view,
                                               uint32_t width, uint32_t height);
    bool ensureMaterialPreviewSdfSurfaceResources(const std::string& shaderDir);
    void destroyMaterialPreviewSdfSurfaceResources();
    void updateMaterialPreviewSdfSurfaceBinding();
    void recordMaterialPreviewSdfSurfacePass(VkCommandBuffer cmd,
                                             const Matrix4x4& viewProj,
                                             const Matrix4x4& view,
                                             uint32_t width, uint32_t height,
                                              bool opaqueSnapshotReady = false);
    bool ensureMaterialPreviewVolumeResources(const std::string& shaderDir);
    void destroyMaterialPreviewVolumeResources();
    void updateMaterialPreviewVolumeBinding();
    void recordMaterialPreviewVolumePass(VkCommandBuffer cmd,
                                         const Matrix4x4& viewProj,
                                         const Matrix4x4& view,
                                         uint32_t width, uint32_t height,
                                         bool opaqueSnapshotReady = false);
    void renderProgressiveImpl(void* outSurface, void* outWindow, void* outRenderer,
                               int width, int height, void* outFramebuffer, void* outTexture);
    virtual void setInteractiveViewportMatcapImpl(int64_t textureID);
    virtual void setInteractiveViewportMatcapPresetImpl(int preset);
    // A texture upload changed what the viewport may show. Viewport material
    // textures are paged (32 sampler2DArray pages): a new texture becomes visible
    // at the next compaction, which rewrites the descriptor sets. Only redraw here.
    void markMaterialPreviewTexturesChanged() {
        m_currentSamples = 0;
        m_interactiveViewport.dirty = true;
    }

    struct InteractiveViewportState {
        bool initialized = false;
        bool dirty = true;          // needs re-render (cleared after draw, set on scene change)
        // Async frame submitted but not copied into the host presentation
        // buffer yet. This wakes a cheap pump call without requiring camera motion.
        bool presentationPending = false;
        int width = 0;
        int height = 0;
        VulkanRT::ImageHandle colorImage;
        VulkanRT::ImageHandle depthImage;
        VulkanRT::BufferHandle stagingBuffer;
        VkRenderPass renderPass = VK_NULL_HANDLE;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;

        // ── Realtime HDR yolu (alan derinligi + tek goruntuleme donusumu) ───
        // ★★★★ Raster viewport ARTIK IKI GECIS: once sahne scene-linear
        //   RGBA16F'e cizilir (gokyuzu, material preview mesh'leri, hacim,
        //   SDF yuzeyi, transmission), sonra `raster_post.comp` DoF + post
        //   zincirini uygulayip 8-bit `colorImage`a yazar, en sonunda
        //   DISPLAY-REFERRED cizimler (izgara, gizmo, solid/matcap, sac,
        //   partikul, edit overlay) LDR gecisinde ustune cizilir.
        //
        //   Neden: DoF, parlak noktanin DAIRE olarak acilmasidir ve bu ancak
        //   tonemap'ten ONCE yapilabilir. Eskiden goruntuleme donusumu her
        //   shader'in icindeydi; bulanistirilacak HDR bir ara hedef YOKTU.
        //
        // ★★ Solid/Matcap modunda HDR gecisi ve compute HIC kosmaz: o modun
        //   icerigi zaten display-referred'dir. Bu yuzden LDR gecisinin iki
        //   varyanti var (CLEAR / LOAD) -- load/store op'lari render-pass
        //   UYUMLULUGUNU etkilemez, yani ikisi ayni pipeline'lari paylasir.
        VulkanRT::ImageHandle hdrColorImage;
        // ★★★ Reflection G-buffer, IKI eklenti. HDR gecisinin 2. ve 3. renk
        //   eklentileri olarak yazilir; `reflection_trace.comp` okur.
        //     normal   : R16G16_SFLOAT        -- oct kodlu SHADING normal
        //     specular : R16G16B16A16_SFLOAT  -- .rgb F0*brdf.x + brdf.y,
        //                                        .a reflectionRoughness
        //   Normali DEPTH'ten geri kurmamanin tek sebebi su: yansimada yon
        //   hatasi normal hatasinin 2 KATI ve roughness 0,05'te lob ~3 derece
        //   -- geometrik normal o lobun icine sigmaz. Agirligin RENK olmasinin
        //   sebebi de tek: altinin yansimasi altin rengindedir.
        VulkanRT::ImageHandle reflectionNormalImage;
        VulkanRT::ImageHandle reflectionSpecularImage;
        VulkanRT::ImageHandle objectPreviousClipImage;
        VulkanRT::ImageHandle waterReactiveImage; // R8, 0 = no water (Water V4 W2b)
        VkRenderPass hdrRenderPassLoad = VK_NULL_HANDLE; // HDR continuation after RT compute
        VkRenderPass hdrRenderPass = VK_NULL_HANDLE;   // RGBA16F + depth + 2 gbuffer (CLEAR)
        VkFramebuffer hdrFramebuffer = VK_NULL_HANDLE;
        VkRenderPass renderPassLoad = VK_NULL_HANDLE;  // LDR, post'tan sonra (LOAD)
        // ★ Ayni kaynak kodla iki kez yaratilir: solid_frag hem HDR gecisinde
        //   (material modunda materyalsiz mesh'lerin geri dususu) hem LDR
        //   gecisinde (solid mod, izgara, gizmo) kullaniliyor ve bir pipeline
        //   yalnizca UYUMLU bir render pass'te baglanabilir.
        VkPipeline solidPipelineHdr = VK_NULL_HANDLE;
        VkPipeline postPipeline = VK_NULL_HANDLE;
        VkPipelineLayout postPipelineLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout postDescLayout = VK_NULL_HANDLE;
        VkDescriptorPool postDescPool = VK_NULL_HANDLE;
        VkDescriptorSet postDescSet = VK_NULL_HANDLE;
        // Binding 3 holds the aerial froxel atlas (not the placeholder): the
        // post pass may read it. Set only by updateRasterPostDescriptors.
        bool postFroxelBound = false;
        // ── TAA (raster_taa.comp) ───────────────────────────────────────────
        // ★★★★★ Iki gecmis goruntusu, ping-pong. Tek bir goruntuye hem okuyup
        //   hem yazmak, komsuluk kutusunu okurken baska bir is parcaciginin
        //   uzerine yazdigi bir texel'i okumak demekti -- yaris, ve belirtisi
        //   "bazen hafif titriyor" olurdu.
        //   Cozulmus sonuc post'un okudugu `hdrColorImage`a KOPYALANIR. Post'un
        //   descriptor'ini TAA ciktisina cevirmek bir kopyayi kurtarirdi ama
        //   TAA kapaliyken/ilk karede iki ayri descriptor durumu demek olurdu;
        //   kopyanin maliyeti olculebilir ve tek yerde.
        VulkanRT::ImageHandle taaHistoryImage[2];
        // Motion AOV written by the TAA pass (raster_taa.comp binding 4):
        // same contract as RT; Material/RayFusion includes previous instance models.
        VulkanRT::ImageHandle taaMotionImage;
        VkPipeline taaPipeline = VK_NULL_HANDLE;
        VkPipelineLayout taaPipelineLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout taaDescLayout = VK_NULL_HANDLE;
        VkDescriptorPool taaDescPool = VK_NULL_HANDLE;
        // [i] = bu karenin ciktisi history[i], girdisi history[1-i].
        VkDescriptorSet taaDescSet[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
        // ★★★★★ AYRI bir LINEAR ornekleyici, `postSampler` DEGIL. Post'unki
        //   bilerek NEAREST (derinligi de o ornekliyor ve D32'nin lineer
        //   filtrelenmesi opsiyoneldir). Gecmisi NEAREST ornekleseydik yeniden
        //   izdusum texel merkezlerine YUVARLANIRDI: TAA kosar, sayaclar artar,
        //   goruntu "calisiyor" gibi durur ve alt-piksel kenar YUMUSAMAZ --
        //   yani dogru gorunen bir hiclik.
        VkSampler taaHistorySampler = VK_NULL_HANDLE;
        VkSampler postSampler = VK_NULL_HANDLE;
        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
        VkPipeline solidPipeline = VK_NULL_HANDLE;
        // Material Preview pipeline (PBR shading with material data)
        VkPipeline materialPreviewPipeline = VK_NULL_HANDLE;
        // ★★★ Derinlik on gecisi. AYNI layout, AYNI vertex girdi durumu, AYNI
        //   descriptor set -- yalnizca fragment shader'i alfa testi disinda
        //   hicbir sey yapmiyor ve renk yazimi kapali. Shader'lari golge
        //   atlasindan devralir (material_preview_shadow{,_frag}.spv): o ikisi
        //   zaten bu pipeline'in vertex attribute konumlariyla birebir ayni ve
        //   pc.viewProj okuyor, yani kamera gecisinde de dogru calisirlar.
        VkPipeline materialPreviewDepthPrepassPipeline = VK_NULL_HANDLE;
        VkPipelineLayout materialPreviewPipelineLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout materialPreviewDescLayout = VK_NULL_HANDLE;
        VkDescriptorPool materialPreviewDescPool = VK_NULL_HANDLE;
        VkDescriptorSet materialPreviewDescSet = VK_NULL_HANDLE;
        VulkanRT::BufferHandle materialPreviewFrameUniform;
        uint32_t materialPreviewTextureArrayLen = 0;
        // ★★★ TRIPWIRE: binding 1 bu descriptor set'e YAZILDIGI andaki doku
        //   kusagi. `purgeUploadedTextureCacheLocked` her cagrildiginda
        //   m_uploadedImages'teki BUTUN VkImage'lari yok ediyor ve
        //   m_textureCacheGeneration'i artiriyor. O purge yollarindan bazilari
        //   (uploadMaterials 12065/12073, terrain 13146) bu descriptor set'i
        //   SOKMUYOR -- yani set olu VkImageView'lara bakmaya devam edebilir ve
        //   sonraki material karesi use-after-free ile cihazi kaybettirir.
        //
        //   Damga ile cizim anindaki kusak esitse o sinif ELENMIS olur; esit
        //   degilse arizanin adi konmus olur. 0 = "henuz yazilmadi".
        //   Bkz. docs/dev/BUG_VIEWPORT_DEVICE_LOST_ON_PROJECT_OPEN.md
        uint64_t materialPreviewDescSetTextureGeneration = 0;
        // Binding 0 can be owned by the derived viewport backend. Keep its
        // material count beside the shared descriptor state so focused base
        // modules never reach into derived-only members.
        uint32_t materialPreviewBoundMaterialCount = 0;
        VkPipeline materialPreviewCoveredPipeline = VK_NULL_HANDLE;
        bool materialPreviewUsesExternalMaterials = false;
        // Binding 6: scene light count plus shadow/world globals.
        VulkanRT::BufferHandle materialPreviewSceneGlobals;
        void* materialPreviewSceneGlobalsMapped = nullptr;
        uint32_t lastPreviewSceneLightCount = UINT32_MAX;
        // ★★ Isik buffer'i BUYUDUGUNDE yok edilip yeniden yaratilir
        //   (VulkanDevice::updateLightBuffer). Descriptor'i bir kez yazip
        //   birakmak, silinmis bir VkBuffer'a bakan bir set birakirdi. Bagli
        //   handle'i takip edip degistiginde yeniden yaziyoruz.
        VkBuffer boundPreviewLightBuffer = VK_NULL_HANDLE;

        // Baked environment maps for specular reflection (binding 2): [0]=studio, [1]=outdoor
        int64_t envMapStudioID  = 0;
        int64_t envMapOutdoorID = 0;
        // Matcap resources for solid viewport
        VulkanRT::ImageHandle matcapImage; // optional matcap texture
        bool matcapUserLoaded = false;     // true only when user explicitly loaded a matcap texture
        int matcapPreset = 2;              // default procedural preset when no user texture (2..9)
        // (no custom matcap storage)
        VkDescriptorSetLayout matcapDescLayout = VK_NULL_HANDLE;
        VkDescriptorPool matcapDescPool = VK_NULL_HANDLE;
        VkDescriptorSet matcapDescSet = VK_NULL_HANDLE;

        // Reference grid (Solid/Matcap viewport overlay)
        VulkanRT::BufferHandle gridVertexBuffer;
        VulkanRT::BufferHandle gridNormalBuffer;
        VulkanRT::BufferHandle identityInstanceBuffer;
        uint32_t gridVertexCount = 0;
        uint32_t gridSegments[10] = {}; // [start,count] pairs: major, minor, axisU, axisV, negAxis
        int gridBuiltPlane = -1;       // plane the cached grid was built for: 0=XZ,1=XY,2=YZ (-1=none)
        float gridBuiltSpacing = 0.0f; // adaptive line spacing the cached grid was built for (0=none)
        float gridBuiltHalf = 0.0f;    // half-extent the cached grid was built with (world units)
        float gridBuiltCenterU = 0.0f; // minor-lattice patch centre (camera footprint, major-snapped)
        float gridBuiltCenterV = 0.0f;
        float gridBuiltFineHalf = 0.0f; // minor-lattice half-extent (drives the minor fade band)

        // Hair polyline overlay (Solid/Matcap viewport)
        VkPipelineLayout hairLinePipelineLayout = VK_NULL_HANDLE;
        VkPipeline hairLinePipeline = VK_NULL_HANDLE;
        VkDescriptorSetLayout hairDescLayout = VK_NULL_HANDLE;
        VkDescriptorPool hairDescPool = VK_NULL_HANDLE;
        VkDescriptorSet hairDescSet = VK_NULL_HANDLE;
        VulkanRT::BufferHandle hairLineVertexBuffer;
        uint32_t hairLineVertexCount = 0;

        // Particle billboard overlay (Solid/Matcap viewport). Two pipelines share
        // the same shaders and their own layout (set 0 = appearance LUT + row
        // lookup) and differ only in blend state; particles are grouped into the
        // matching vertex buffer by their appearance profile's blend.
        VkPipeline particleAddPipeline = VK_NULL_HANDLE;    // additive (fire/spark)
        VkPipeline particleAlphaPipeline = VK_NULL_HANDLE;  // alpha (smoke/dust)
        VkPipelineLayout particlePipelineLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout particleDescLayout = VK_NULL_HANDLE;
        VkDescriptorPool particleDescPool = VK_NULL_HANDLE;
        VkDescriptorSet particleDescSet = VK_NULL_HANDLE;
        VulkanRT::BufferHandle particleLutBuffer;
        std::vector<float> particleLutUploaded;  // content of particleLutBuffer
        VulkanRT::BufferHandle particleRowLookupBuffer;
        std::vector<uint32_t> particleRowLookupUploaded;
        bool particleLutDescriptorStale = true;
        std::vector<ParticleBillboardVertex> particleAddVertices;
        VkPipeline sphereImpostorPipeline = VK_NULL_HANDLE;
        VulkanRT::BufferHandle sphereImpostorBuffer;
        std::vector<SphereImpostorInstance> sphereImpostorsUploaded;
        VkPipeline fluidSphereProxyPipeline = VK_NULL_HANDLE;
        VkPipelineLayout fluidSphereProxyPipelineLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout fluidSphereProxyDescLayout = VK_NULL_HANDLE;
        VkDescriptorPool fluidSphereProxyDescPool = VK_NULL_HANDLE;
        uint32_t fluidSphereProxyDescCapacity = 0;
        struct FluidSphereProxySlot {
            VkDescriptorSet set = VK_NULL_HANDLE;
            uint64_t positionBuffer = 0;
            uint64_t prevPositionBuffer = 0;
        };
        std::vector<FluidSphereProxySlot> fluidSphereProxySlots;
        std::vector<FluidSphereProxyDraw> fluidSphereProxyDraws;
        std::vector<ParticleBillboardVertex> particleAlphaVertices;
        // Vertex pulling of device-resident systems: set 1 = the simulation's
        // own storage buffers, one descriptor set per pulled system.
        VkPipeline particlePullAddPipeline = VK_NULL_HANDLE;
        VkPipeline particlePullAlphaPipeline = VK_NULL_HANDLE;
        VkPipeline particleCompactPipeline = VK_NULL_HANDLE;
        VkPipelineLayout particleCompactLayout = VK_NULL_HANDLE;
        VkPipeline particleCompactAddPipeline = VK_NULL_HANDLE;
        VkPipeline particleCompactAlphaPipeline = VK_NULL_HANDLE;
        bool particleCompactAttempted = false;
        bool particleCompactSupported = false;
        VkPipelineLayout particlePullPipelineLayout = VK_NULL_HANDLE;
        VkDescriptorSetLayout particlePullDescLayout = VK_NULL_HANDLE;
        VkDescriptorPool particlePullDescPool = VK_NULL_HANDLE;
        uint32_t particlePullDescCapacity = 0;
        struct ParticlePullSlot {
            VkDescriptorSet set = VK_NULL_HANDLE;
            uint64_t buffers[kPulledStreamCount] = {};  // what `set` points at
            VulkanRT::BufferHandle compactBuffers[3];  // slots, block offsets, indirect draws
            uint32_t compactCapacity = 0;
            uint32_t compactAttemptedCapacity = 0;
        };
        std::vector<ParticlePullSlot> particlePullSlots;
        std::vector<ParticlePulledDraw> particlePulledDraws;

        // Edit-mesh overlay (Solid/Matcap viewport): GPU wireframe, vertex
        // markers and face fills for mesh edit mode. Own pipeline layout
        // (push-constant only, 128 bytes) shared by all three pipelines.
        VkPipelineLayout editOverlayPipelineLayout = VK_NULL_HANDLE;
        VkPipeline editLinePipeline = VK_NULL_HANDLE;   // LINE_LIST, indexed
        VkPipeline editFacePipeline = VK_NULL_HANDLE;   // TRIANGLE_LIST, indexed, alpha blend
        VkPipeline editPointPipeline = VK_NULL_HANDLE;  // instanced billboard discs
        VulkanRT::BufferHandle editPositionBuffer;      // vec3 object-local per editable vertex
        VulkanRT::BufferHandle editFlagBuffer;          // uint per vertex: bit0 selected, bits 8..15 soft weight
        uint32_t editVertexCount = 0;
        VulkanRT::BufferHandle editEdgeIndexBuffer;     // all unique edges (uint32 pairs)
        uint32_t editEdgeIndexCount = 0;
        VulkanRT::BufferHandle editFaceIndexBuffer;     // triangulated fan of every face
        uint32_t editFaceIndexCount = 0;
        VulkanRT::BufferHandle editSelEdgeIndexBuffer;  // selected edges
        uint32_t editSelEdgeIndexCount = 0;
        VulkanRT::BufferHandle editSelFaceIndexBuffer;  // triangulated selected faces
        uint32_t editSelFaceIndexCount = 0;
        EditMeshOverlayParams editOverlayParams;

        // Selection outline (Solid/Matcap/MaterialPreview viewport): GPU
        // silhouette mask + screen-space edge composite. Render passes and
        // pipelines are created once with the other viewport pipelines; the
        // mask image + framebuffers share the colorImage/depthImage resize
        // lifecycle. selectionInstanceBuffer holds one mat4 per selected
        // instance, re-uploaded only on selection/transform change frames
        // (the viewport only re-renders when dirty anyway).
        VkRenderPass selectionMaskRenderPass = VK_NULL_HANDLE;
        VkRenderPass selectionCompositeRenderPass = VK_NULL_HANDLE;
        VkPipelineLayout selectionMaskPipelineLayout = VK_NULL_HANDLE;
        VkPipeline selectionMaskFullPipeline = VK_NULL_HANDLE;    // depth test OFF -> writes G
        VkPipeline selectionMaskVisiblePipeline = VK_NULL_HANDLE; // depth test ON  -> writes R
        VkPipelineLayout selectionCompositePipelineLayout = VK_NULL_HANDLE;
        VkPipeline selectionCompositePipeline = VK_NULL_HANDLE;
        VkDescriptorSetLayout selectionCompositeDescLayout = VK_NULL_HANDLE;
        VkDescriptorPool selectionCompositeDescPool = VK_NULL_HANDLE;
        VkDescriptorSet selectionCompositeDescSet = VK_NULL_HANDLE;
        VkSampler selectionMaskSampler = VK_NULL_HANDLE;
        VulkanRT::ImageHandle selectionMaskImage; // R8G8_UNORM, viewport-sized
        VkFramebuffer selectionMaskFramebuffer = VK_NULL_HANDLE;
        VkFramebuffer selectionCompositeFramebuffer = VK_NULL_HANDLE;
        VulkanRT::BufferHandle selectionInstanceBuffer;
        std::vector<float> selectionUploadedMatrices;
        SelectionOutlineParams selectionOutlineParams;
    };

    bool shouldUseInteractiveViewport() const;
    // RT pipeline build hand-over (VulkanRTPipelineBuild.cpp compiles on a worker).
    void onRTPipelineInstalled();
    void refreshVolumeStageRouting();
    bool refreshVolumeStageMask(std::size_t instanceIndex);
    bool drawRasterWhileRTPipelineUnavailable(void* s, int width, int height, void* fb, void* tex);
    void leaveRTPipelineRasterFallback();
    bool ensureInteractiveViewportResources(const std::string& shaderDir, int width, int height);
    void destroyInteractiveViewportResources(bool keepPipeline = false);
    void renderInteractiveViewport(void* outSurface, int width, int height, void* outFramebuffer, void* outTexture);
    void purgeUploadedTextureCacheLocked();
    // Packs every 2D material texture into shared 2D-array pages (single storage
    // for RT bindless views and the viewport's page arrays). Waits for the device.
    // Called at the end of a scene texture batch. See VulkanTextureCompaction.cpp.
    void compactMaterialTexturesLocked(bool reclaim = false);
    void publishTerrainMapsLocked(const std::vector<VulkanRT::VkTerrainLayerData>& layers,
                                  bool added);
    int64_t m_terrainDescriptorFallback = 0;
    int64_t uploadCompressedTexture2D(const void* data, uint64_t dataSize, uint32_t width, uint32_t height, VkFormat format);

    std::unique_ptr<VulkanRT::VulkanDevice> m_device;
    
    // Render state
    int m_imageWidth = 0;
    int m_imageHeight = 0;
    int m_currentSamples = 0;
    int m_targetSamples = 0;
    int m_minSamples = 4;
    float m_currentTime = 0.0f;
    bool m_testInitialized = false;
    // A build was requested and not yet installed; renderProgressive polls it.
    bool m_rtPipelineInstallPending = false;
    // Raster mode drawn in Rendered while there is no RT pipeline (the mode
    // the user switched from), its resources live, and the recursion guard.
    ViewportMode m_rtFallbackRasterMode = ViewportMode::Solid;
    bool m_rtFallbackRasterUsed = false;
    bool m_inRTPipelineRasterFallback = false;
    CameraParams m_camera;
    bool m_useAdaptiveSampling = false;
    float m_varianceThreshold = 0.05f;
    int m_maxBounces = 12;
    int m_diffuseBounces = 4;
    int m_transmissionBounces = 8;
    int m_rrStartBounce = 3;
    uint64_t m_accumulationEpoch = 1;   // ++ on every resetAccumulation()
    // What the denoiser staging copy in flight holds: the accumulation epoch
    // and sample count when it was submitted (getDenoiserFrameGPU ping-pong).
    uint64_t m_denoiserCopyEpoch = 0;
    int m_denoiserCopySamples = -1;
    // Photon caustics (Faz 2 / Dilim 1)
    bool  m_causticsEnabled = false;
    bool  m_causticsDebug = false;
    int   m_causticsPhotons = 262144;
    float m_causticsCellSize = 0.05f;
    float m_causticsEnergy = 1.0f;
    bool  m_causticsVolumetric = false;   // Faz 2V
    bool  m_causticsVolDebug = false;
    float m_causticsVolStrength = 1.0f;
    bool  m_causticsVolDirect = false;
    float m_causticsVolNoise = 0.0f;
    // Debug Visualizer (Render Settings → Debug); see raygen CameraPC mode table
    std::string m_acousticSurfaceFailure;
    int   m_debugView = 0;
    float m_debugExposure = 1.0f;
    float m_debugOverlay = 0.0f;
    // ── TAA durumu ──────────────────────────────────────────────────────────
    // ★★★★★ ORNEK BIRIKTIRMEK ICIN KARE GEREK, ve raster viewport yalnizca
    //   DIRTY oldugunda ciziyor. Yani "kamera durunca yakinsasin" kendiliginden
    //   olmaz: yakinsayana kadar bir sonraki kareyi BIZ istemeliyiz. Hedefe
    //   ulasinca istemeyi birakir, yani hareketsiz bir sahnede GPU bosa yanmaz.
    //   Bu, TAA'yi "bedava" sanmanin bedelini gorunur kilan yer: yakinsama
    //   suresince viewport her kare cizer.
    bool m_taaEnabled = true;
    uint32_t m_taaTargetSamples = 16;
    uint32_t m_taaFrameIndex = 0;      // 0 = gecmis yok, bu kare TAM agirlikli
    // ── TAA double-precision kamera durumu ──────────────────────────────────
    // ★★★★★ NEDEN DOUBLE: generic float32 Matrix4x4::inverse() perspektif
    //   matrisine uygulandiginda zFar/zNear koşul sayisi (~1e8) float32'nin
    //   goreli hassasiyetiyle (~1e-7) carpilir → ~10 NDC hata → her karede
    //   10+ piksel hayalet. Matrisler analitik formule ve double hassasiyetiyle
    //   yeniden üretilir; bu sekilde cancellation ve koşul sayisi sorunu
    //   birlikte ortadan kalkar.
    double m_taaCurViewD[4][4]{};   // bu karenin view matrisi (jitter oncesi)
    double m_taaCurProjD[4][4]{};   // bu karenin proj matrisi (jitter oncesi)
    double m_taaPrevViewD[4][4]{};  // bir onceki karenin view matrisi
    double m_taaPrevProjD[4][4]{};  // bir onceki karenin proj matrisi
    bool   m_taaPrevDValid = false; // ilk kare geçene kadar false

    // ★★★★★ SERBEST AKAN kare sayaci, ve `m_taaFrameIndex`ten AYRI olmasi
    //   sart: o bir YAKINSAMA sayaci, bu bir ZAMAN sayaci. Ikisi ayni seye
    //   benziyor ve ayni degil -- yakinsama sayaci hedefe varinca DOYAR
    //   (`if (m_taaFrameIndex < m_taaTargetSamples) ++...`), zaman sayaci
    //   ise cizilen her karede artar.
    //
    // ★★★★ Ikisini karistirmanin belirtisi 2026-09-15'te bildirildi: "taa
    //   once devreye giriyor, en son gurultulu sahne basiliyor". Mekanizma:
    //   ekran GI tohumu `m_taaFrameIndex`e bagliydi, TAA yakinsayinca tohum
    //   DONUYORDU, ve tam o sirada probe alani hala pompaladigi icin kareler
    //   cizilmeye devam ediyordu. Her kare BIT AYNI gurultu deseniyle
    //   uretiliyor ve TAA onu 1/(n+1) ile kendi gecmisine tekrar tekrar
    //   katiyordu -- yani gurultuyu ortalamak yerine KALICILASTIRIYORDU.
    //
    // ★★★ Eski gerekce ("ortalanacak bir sey yokken donmus gurultu dogrudur")
    //   viewport BOSTAYKEN dogruydu. Kaciran kosul, viewport'un bosta
    //   olmadigi ama TAA'nin doymus oldugu ARA DURUMDU.
    uint64_t m_rasterFrameCounter = 0;
    // GPU secim gecisi, cizilen karenin JITTERSIZ matrisini kullanir.
    Matrix4x4 m_rasterPickViewProj{};
    bool m_rasterPickHasViewProj = false;
    std::shared_ptr<class ObjectPickResources> m_objectPick;
public:
    // ★★★ Sonuc ADLA degil KIMLIKLE cozulur: mesh yuvasi ve instance yuvasi
    //   `m_rasterInstances` indeksine cevrilir. Eski OptiX GPU secimi tam da
    //   ID->ad->secim onbellegi cozumlemesi yuzunden kapatilmisti
    //   (`if (false && ...)`), ve o onbellek bayatti.
    struct ObjectPickResult {
        bool ok = false;
        bool hit = false;
        std::string object;        // nodeName, kimlikle cozuldu
        int  instance_index = -1;  // m_rasterInstances indeksi
        std::string mesh_key;
        std::string reason;        // neden calismadi
        double gpu_ms = 0.0;
    };
    // ★★★ NORMALIZE koordinat alir, piksel DEGIL: cagirani viewport'un o anki
    //   cozunurlugunu bilmeye zorlamak, yanlis cozunurlukle gonderilen bir
    //   pikselin tam olarak teshis etmeye calistigimiz belirtiyi (yanlis obje)
    //   uretmesi demekti. v YUKARI dogrudur.
    bool pickObjectAtNormalized(float u, float v, ObjectPickResult& out);
    bool pickObjectAtPixel(int x, int y, ObjectPickResult& out);
    void destroyObjectPick();

    // Read-back of the visibility masks this backend will actually trace/draw
    // for one node name. Hittable::visible is the scene's INTENT; these masks
    // are what setVisibilityByNodeName wrote into the TLAS and raster instance
    // buffers. A disagreement between the two (hidden in the viewport, still
    // traced in RT) is only measurable from here.
    struct NodeMaskCounts {
        int rt_instances = 0;
        int rt_visible = 0;
        int raster_instances = 0;
        int raster_visible = 0;
        // Whole-backend totals: "0 instances of this name" only means "dropped
        // by a rebuild while hidden" when the backend holds instances at all.
        int rt_instances_all = 0;
        int raster_instances_all = 0;
    };
    NodeMaskCounts countInstanceMasksByNodeName(const std::string& nodeName);
protected:   // 1951 satirindaki bolge PROTECTED idi; blok ayni belirtecle kapanmali
    uint32_t m_taaHistoryParity = 0;   // bu karenin yazdigi history slotu
    Matrix4x4 m_taaPrevViewProj;       // JITTERSIZ, yeniden izdusum icin
    bool m_taaHasPrevViewProj = false;
    double m_taaLastMs = 0.0;
    // Realtime raster depth of field (raster_post.comp). Radius comes from the
    // camera lens; these are the cost knobs. See recordRasterPostPass.
    bool     m_rasterDepthOfField = true;
    float    m_rasterDofMaxCoCPixels = 24.0f;
    uint32_t m_rasterDofMaxTaps = 64u;
    // Tonemap-side debug state changed while accumulation is complete: the next
    // renderProgressive call re-runs ONLY tonemap + readback (no trace, no
    // sample added) so the toggle shows up without waiting for camera motion.
    bool  m_tonemapRefreshPending = false;
    // Signature of the post-processing values (exposure/gamma/saturation/...)
    // last baked into the presented frame. Compared against g_display_post
    // each renderProgressive call so a post-panel edit made AFTER accumulation
    // has already converged still triggers the tonemap-only refresh above —
    // otherwise the panel would only take effect while a new sample was still
    // being traced. See renderProgressiveImpl.
    uint64_t m_lastDisplayPostSignature = 0;
    // Views resolved at tonemap time from persistent AOVs — instant, reset-free.
    static bool isTonemapSideView(int v) {
        return v == 6 || v == 7 || v == 8 || (v >= 10 && v <= 15);
    }
    // Push the current debug-view state down to the tonemap dispatch.
    void updateTonemapDebugState() {
        if (!m_device) return;
        const float e = (m_debugExposure > 0.0f) ? m_debugExposure : 0.0f;
        float ovl = m_debugOverlay;
        ovl = (ovl < 0.0f) ? 0.0f : ((ovl > 1.0f) ? 1.0f : ovl);
        m_device->setTonemapDebug(
            isTonemapSideView(m_debugView) && m_debugView != 15 ? (uint32_t)m_debugView : 0u,
            e,
            (m_targetSamples > 0) ? (e / (float)m_targetSamples) : 0.0f,
            (m_maxBounces > 0) ? (e / (float)m_maxBounces) : 0.0f,
            ovl,
            m_camera.origin.x, m_camera.origin.y, m_camera.origin.z);
    }
    ViewportMode m_viewportMode = ViewportMode::Rendered;
    InteractiveViewportState m_interactiveViewport;
    bool m_loggedInteractiveViewportFallback = false;
    bool m_materialPreviewUnsupportedNotified = false;
    bool m_materialPreviewPipelineGaveUp = false;
    std::vector<float> m_hdrPixels;   // Float32 HDR readback buffer — her frame realloc önler
    std::vector<uint16_t> m_halfPixels;
    std::vector<float> m_denoiserColorPixels;
    std::vector<float> m_denoiserAlbedoPixels;
    std::vector<float> m_denoiserNormalPixels;
    std::vector<float> m_denoiserPositionPixels;   // Stylize AOV: stride 4 (x,y,z,encoded matid), bottom-up
    // Output resources
    VulkanRT::ImageHandle m_outputImage;
    VulkanRT::BufferHandle m_stagingBuffer;
    // GPU-tonemapped LDR target: RGBA8 storage image + small staging.
    // When valid, render path skips the per-frame CPU Reinhard+sRGB loop.
    // Two stagings + the device's two frame slots implement frames-in-flight pipelining:
    // CPU consumes slot[(N-1)%2] while GPU writes slot[N%2]. Single shared LDR image
    // is safe because both submissions go to the same queue in order.
    VulkanRT::ImageHandle m_tonemappedImage;
    bool m_directRtPresenting = false;
    uint32_t m_directRtSamplesPerFrame = 0;
    uint32_t m_lastDirectRtSamplesPerFrame = 0;
    std::string m_directRtFailure;
    uint64_t m_directRtFrames = 0;
    uint64_t m_directRtReadbacks = 0;
    bool directRtCaptureRequested() const;
    bool ensureTonemappedReadbackBuffers(uint32_t width, uint32_t height);
    void retireDirectRtImage();
    virtual std::function<void(VkCommandBuffer)> prepareDirectRtBillboards(
        uint32_t, uint32_t, uint32_t) { return {}; }
    virtual void releaseDirectRtBillboardTargets() {}
    uint32_t m_directRtBillboardDraws = 0;
    void publishDirectRtImage();
    VulkanRT::BufferHandle m_tonemappedStagings[2];
    bool m_tonemappedSlotInFlight[2] = {false, false};
    uint32_t m_tonemappedFrameSlot = 0;

    // ── Single-copy AS/buffer hazard guard ───────────────────────────────────────────
    // The BLAS/TLAS and the hair guide/segment buffers are single-copy (not ping-ponged).
    // ANY main-thread path that rewrites one in place (skinned/deform BLAS refit, TLAS
    // update, hair guide upload, incremental append) must first wait for the in-flight
    // async ping-pong trace(s) that read them through the TLAS — modifying an acceleration
    // structure (or a buffer it will read) while a submitted trace is still reading it is
    // undefined behaviour (silent NVIDIA driver reset / TDR). waitFrameSlot waits the whole
    // trace+tonemap submit fence; it does NOT reset the fence (the consume path still
    // displays each slot) and is a no-op when the slot is idle, so calling this liberally is
    // cheap. This is the shared choke point behind the "play→stop / pause with dynamic hair
    // or a force-field sim crashes only in Vulkan RT" reports: the deferred deform/rebuild
    // flush at the pause transition drove these refit paths without a drain.
    void drainInFlightTraces() {
        if (!m_device) return;
        for (uint32_t s = 0; s < VulkanRT::VulkanDevice::kFrameSlotCount; ++s) {
            if (m_tonemappedSlotInFlight[s]) m_device->waitFrameSlot(s);
        }
    }
    VulkanRT::ImageHandle m_denoiserColorImage;
    VulkanRT::ImageHandle m_denoiserAlbedoImage;
    VulkanRT::ImageHandle m_denoiserNormalImage;
    VulkanRT::ImageHandle m_varianceImage;
    VulkanRT::BufferHandle m_denoiserColorStagingBuffer;
    VulkanRT::BufferHandle m_denoiserAlbedoStagingBuffer;
    VulkanRT::BufferHandle m_denoiserNormalStagingBuffer;
    // Stylize AOV: primary-hit world position + depth (rgba32f). Host-readback only;
    // no CUDA interop needed since stylize is a CPU post pass.
    VulkanRT::ImageHandle m_denoiserPositionImage;
    VulkanRT::BufferHandle m_denoiserPositionStagingBuffer;
    // Debug Visualizer path-stats AOV (rgba16f): rgb = path throughput avg,
    // a = bounce count avg. Raygen binding 21; tonemap reads it for the
    // Transmission / Absorption / Bounce Count views.
    VulkanRT::ImageHandle m_pathStatsImage;
    VulkanRT::VulkanVolumeTemporal m_volumeTemporal;
    VulkanRT::VulkanMotionHistory m_motionHistory;   // B2 motion AOV
    VulkanRT::VulkanRealtimeDenoiser m_realtimeDenoiser;
    VulkanRT::VulkanRestirGi* m_restirGi = nullptr;
    VulkanRT::VulkanFsrUpscaler m_upscale;
    // Backs raw up for whichever display-only stage composes into it (SVGF,
    // the upscaler or its bridge); owned by neither.
    VulkanRT::VulkanRawGuard m_rawGuard;
    bool m_svgfThisFrame = false;           // prepareRealtimeDenoiser's decision
    // Scene-motion detection (RealtimeDenoiserSettings::scene_motion), updated
    // per realtime trace and read by the NEXT frame's policy: deciding from the
    // previous trace is what makes it independent of where in the frame the
    // TLAS rebuild / accumulation reset happens.
    uint64_t m_sceneMotionEpoch = 0;        // accumulation epoch of the previous trace
    int m_sceneResetStreak = 0;             // consecutive camera-still traces that reset
    bool m_policyCameraMoving = false;      // last policy's camera-motion input
    const char* m_motionSource = "none";
    const char* m_upscaleInput = "none";    // provider of the last FSR dispatch's input
    bool m_upscaleResetApplied = false;
    uint64_t m_motionSeenInstanceSerial = 0;
    VulkanRT::VulkanVolumeInstrumentation m_volumeInstrumentation;

    // GPU stylize: host-visible color SSBO (graded surface round-trip) + params SSBO.
    // Persistent; color buffer reallocated on resolution change.
    VulkanRT::BufferHandle m_stylizeColorBuf;
    VulkanRT::BufferHandle m_stylizeParamsBuf;
    int m_stylizeColorW = 0;
    int m_stylizeColorH = 0;

    // ---- GPU-direct denoiser interop (Vulkan→CUDA for OIDN) ----
    // Parallel set of staging buffers whose VkDeviceMemory is exportable to
    // CUDA as external memory. The CPU host-path uses the non-shared buffers
    // above; the GPU-direct path uses these shared ones. Interop state
    // (CUDA-imported memory + device ptrs + CUDA-owned prep output buffers)
    // lives behind an opaque pointer so the public header stays CUDA-free.
    VulkanRT::BufferHandle m_denoiserColorSharedStaging;
    VulkanRT::BufferHandle m_denoiserAlbedoSharedStaging;
    VulkanRT::BufferHandle m_denoiserNormalSharedStaging;
    void* m_denoiserColorSharedHandle = nullptr;   // Win32 HANDLE; owned by CUDA once imported
    void* m_denoiserAlbedoSharedHandle = nullptr;
    void* m_denoiserNormalSharedHandle = nullptr;
    uint64_t m_denoiserColorSharedAllocSize = 0;
    uint64_t m_denoiserAlbedoSharedAllocSize = 0;
    uint64_t m_denoiserNormalSharedAllocSize = 0;
    struct VulkanCudaDenoiserInterop;
    VulkanCudaDenoiserInterop* m_gpuDenoiserInterop = nullptr;
    // Clamp false→true transitions: once the GPU path is known to be
    // unsupported on this device (e.g., UUID mismatch), stop retrying.
    bool m_gpuDenoiserDisabled = false;

    // Lazy: imports exportable staging memory into CUDA + allocates prep buffers.
    // Returns true if the interop is ready for this frame's dimensions.
    bool ensureGpuDenoiserInterop(int width, int height, bool needAux);
    void destroyGpuDenoiserInterop();
    void closeUnimportedDenoiserSharedHandles();
    
    // Status callback
    std::function<void(const std::string&, int)> m_statusCallback;
    
    // Mesh registry (meshName -> BLAS index)
    std::unordered_map<std::string, uint32_t> m_meshRegistry;

    // Photon caustics: per-BLAS, PER-MATERIAL local AABBs of the mesh's triangles,
    // keyed by blasIndex. Whether a material is a caustic caster is decided EVERY
    // FRAME against the live MaterialManager state — deciding it at upload time
    // broke project loads, where BLAS upload can run before the imported
    // materials resolve (and material edits after upload never re-evaluated).
    // The bounds are BLAS-LOCAL: solo/project-loaded meshes upload LOCAL (P_orig)
    // vertices and get their world placement from the TLAS instance transform,
    // so the photon emission target transforms these by the live m_vkInstances
    // transforms each frame. Cleared together with m_meshRegistry.
    struct CausticBounds { float minX, minY, minZ, maxX, maxY, maxZ; };
    std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, CausticBounds>>> m_blasMaterialBounds;

    // Opacity each BLAS was BUILT with (true = built WITHOUT the OPAQUE fast-path
    // bit). uploadMaterials() audits the live materials against this and flips the
    // cheap per-instance FORCE_(NO_)OPAQUE override + TLAS refresh when a material
    // edit changes a mesh's opaque<->transmissive class — no BLAS rebuild needed.
    std::unordered_map<uint32_t, bool> m_blasBuiltNonOpaque;

    // CPU mirror of each BLAS's per-triangle material indices (blasIndex -> ids).
    // The hit shaders read materials through geo.materialAddr (baked into the
    // BLAS geometry buffer at build); material *assignment* changes must rewrite
    // that region in place, which requires knowing the current per-triangle ids.
    std::unordered_map<uint32_t, std::vector<uint32_t>> m_blasMaterialIds;

    // Phase 3d: backend-owned static device-resident CC meshes (geometry on the GPU; no
    // host triangles). The heavy rebuild appends a BLAS + TLAS instance for each. Buffers
    // queued in m_deviceResidentReleaseQueue are freed only after the BLAS teardown +
    // GPU idle inside rebuildAccelerationStructure (the hit shader reads them while live).
    std::vector<DeviceResidentCCMesh> m_deviceResidentMeshes;
    std::vector<uint64_t> m_deviceResidentReleaseQueue;

    // Phase 3d Slice 4: a position-only cage edit (same triangle count) re-evaluates the CC
    // stencils into a NEW device buffer, then REFITS the existing BLAS to it instead of a full
    // scene rebuild. queueDeviceResidentCCRefit (UI thread) coalesces per meshKey;
    // drainDeviceResidentCCRefits (render thread) MODE_UPDATE-refits each BLAS + TLAS.
    struct DeviceCCRefitRequest {
        std::string meshKey;
        uint64_t newGeomBase = 0;   // device address of the freshly-evaluated combined buffer
        uint64_t newBufferId = 0;   // compute-backend handle id (replaces the entry's buffer)
        uint32_t vertexCount = 0;   // triCount * 3 (must match the registered BLAS to refit)
    };
    std::vector<DeviceCCRefitRequest> m_deviceResidentRefitQueue;

    // Volume instance tracking for Vulkan volume rendering
    uint32_t m_volumeBlasIndex = UINT32_MAX; // Shared AABB BLAS for all volumes

    // Foam / fluid-splat point-sphere tracking. All point_sphere_mode groups become
    // ONE AABB BLAS (binding-18 sphere SSBO) + ONE TLAS instance instead of N
    // per-particle instances. A pool-capacity change forces a full rebuild.
    uint32_t m_foamSphereBlasIndex   = UINT32_MAX; // index into m_device->m_blasList
    uint32_t m_foamSpherePoolCapacity = 0;         // combined stable primitive capacity
    uint32_t m_foamSphereTlasIndex = UINT32_MAX;   // identity instance in m_vkInstances
    std::vector<VkAabbPositionsKHR> m_foamSphereAabbs;
    std::vector<VulkanProceduralSphereRecord> m_foamSphereRecords;

    bool appendProceduralSphereCloud(
        std::vector<VulkanRT::TLASInstance>& instances,
        std::vector<std::shared_ptr<Hittable>>& instanceSources);
    bool updateProceduralSphereCloud(bool& tlasMaskChanged);
    bool finalizeDeferredProceduralSphereCloud();

    // ── Water V4 RT surface (W3a, VulkanBackend_WaterV4.cpp) ──────────────────
    // The mesh-less ocean/lake as ray-traceable geometry: one displaced grid
    // BLAS per RT body (Water/WaterRtSurface.h), re-displaced and rebuilt
    // INSIDE the trace command buffer from this device's own FFT
    // (WaterVulkanRenderer::forRayTracing()). The state sits behind a pointer
    // so only the owning file includes the Water headers.
    struct WaterRtState;
    std::shared_ptr<WaterRtState> m_waterRt;
    // updateGeometry: (re)creates the water BLASes after every BLAS release
    // and appends their TLAS instances (mask camera-only, customIndex =
    // kWaterRtInstanceFlag | body slot).
    void appendWaterRtSurfaces(std::vector<VulkanRT::TLASInstance>& instances,
                               std::vector<std::shared_ptr<Hittable>>& instanceSources);
    // Once per frame, BEFORE bindRTDescriptors: initializes the RT water FFT
    // on this device, and rebuilds the TLAS out of band when the SET of RT
    // bodies changed (add/remove/enable). Decides whether a prepass is due.
    void syncWaterRtFrame(const std::string& shaderDir);
    bool waterRtPrepassDue() const;
    // Records FFT -> grid displacement -> BLAS builds -> in-place TLAS build.
    // True: it also recorded the TLAS rebuild.
    bool recordWaterRtPrepass(VkCommandBuffer cmd);
    void releaseWaterRtResources();

    // ── Creatures of the living world (VulkanBackend_FaunaRt.cpp) ─────────────
    // One triangle BLAS whose vertices a compute pass rewrites inside the trace
    // command buffer. Same call sites as the water surface above.
    struct FaunaRtState;
    std::shared_ptr<FaunaRtState> m_faunaRt;
    void appendFaunaRtSurface(std::vector<VulkanRT::TLASInstance>& instances,
                              std::vector<std::shared_ptr<Hittable>>& instanceSources);
    // The accumulated picture no longer shows where the creatures are.
    bool faunaRtMoved() const;
    void syncFaunaRtFrame(const std::string& shaderDir);
    bool faunaRtPrepassDue() const;
    // True: the BLAS was rebuilt and the TLAS has to follow.
    bool recordFaunaRtPrepass(VkCommandBuffer cmd);
    void retryFaunaRt(); // what was recorded did not reach the TLAS
    void releaseFaunaRtResources();
    // For a BLAS appended after the hair: moves it in front, returns its index.
    uint32_t placeBlasBeforeHair(uint32_t blas);
    // New TLAS from m_vkInstances plus hair. The caller has idled the device.
    void rebuildTlasOutOfBand();

    // TLAS storage for updates
    std::vector<VulkanRT::TLASInstance> m_vkInstances;
    std::vector<std::shared_ptr<Hittable>> m_lastObjects;
    // Instance source pointers for fast sync (parallel to m_vkInstances)
    std::vector<std::shared_ptr<Hittable>> m_instanceSources;

    // ── Material State Field bridge ──────────────────────────────────────────
    // The backend must not know about the simulation runtime, so the scene layer
    // hands it a resolver instead: object name -> (bindless mask index, packed
    // char colour + molten emission). Returning false means "no MSF on this
    // object", which clears the instance's fields rather than leaving stale ones.
    std::function<bool(const std::string&, uint32_t&, uint32_t&)> m_msfMaskResolver;
    // Fills msfCharTex/msfCharPacked on every entry of m_vkInstances from the
    // resolver. Runs as ONE pass over the instance list rather than at each of
    // the several construction sites, so a new construction site cannot silently
    // miss it. Must run before the instance SSBO is uploaded. Returns true when
    // any instance's mask fields changed, so the per-frame path can skip the
    // buffer recreate + descriptor rewrite on the overwhelmingly common no-op.
    bool refreshMaterialStateFieldInstances();
    std::unordered_map<int64_t, VulkanRT::ImageHandle> m_uploadedImages;
    // Owns the texture pages that m_uploadedImages entries alias (sharedImage).
    std::unique_ptr<Backend::MaterialTextureStorage::Storage> m_textureStorage;
    mutable std::recursive_mutex m_mutex;
    std::shared_ptr<SceneTextureManager> m_sceneTextureManager;
    struct RasterMeshBuffer;
    static void collectRasterSkinPalette(RasterMeshBuffer& mesh,
                                         const std::vector<int32_t>& indices,
                                         const std::vector<float>& weights);
    struct RasterMeshBuffer {
        struct CullingChunk {
            AABB worldBBox;
            std::vector<uint32_t> instanceIndices;
        };

        VulkanRT::BufferHandle vertexBuffer;   // float3 positions (GPU_ONLY)
        VulkanRT::BufferHandle previousSkinPositionBuffer;
        bool previousSkinPositionReady = false;
        uint64_t previousSkinPositionGeneration = 0;
        bool rasterSkinPositionCopySource = false;
        std::vector<uint32_t> rasterSkinPaletteIndices;
        uint64_t rasterSkinPaletteHash = 0;
        uint64_t rasterSkinPaletteGeneration = 0;
        AABB shadowSkinLocalBounds;
        bool shadowSkinBoundsValid = false;
        uint64_t shadowGeometryRevision = 0;
        std::shared_ptr<const ShadowGroupPlan> shadowGroups;
        std::shared_ptr<const TerrainRaster::Grid> terrainGrid;
        bool shadowSkinWorldBounds(const Matrix4x4& transform, AABB& out) const;
        VulkanRT::BufferHandle normalBuffer;   // float3 normals  (GPU_ONLY)
        VulkanRT::BufferHandle uvBuffer;       // float2 UVs (GPU_ONLY) — for MaterialPreview
        VulkanRT::BufferHandle matIdBuffer;    // uint32 per-vertex materialID — for MaterialPreview
        VulkanRT::BufferHandle indexBuffer;     // uint32 indices (optional)
        VulkanRT::BufferHandle instanceBuffer;  // per-instance model matrices
        std::shared_ptr<VulkanRT::ShapeBinding> shapeBinding;
        VulkanRT::BufferHandle baseVertexBuffer;
        VulkanRT::BufferHandle baseNormalBuffer;
        VulkanRT::BufferHandle boneIndexBuffer;
        VulkanRT::BufferHandle boneWeightBuffer;
        VulkanRT::BufferHandle persistentBoneMatsBuffer;
        VkDescriptorSet skinningDescSet = VK_NULL_HANDLE;
        uint64_t persistentBoneMatsBufSize = 0;
        uint32_t vertexCount = 0;
        uint32_t indexCount = 0;
        uint32_t instanceCount = 0;
        bool hasSkinning = false;
        bool isScatterGroup = false;
        bool isScatterProxy = false;
        // Scatter pool that must never be demoted to the card proxy or trimmed
        // by the scatter triangle budget: simulation splats (fluid, foam,
        // particle spheres). A proxy card is a foliage approximation; on a
        // splat pool it read as flat sheets, and the frame-time-adaptive
        // budget moved the full/proxy boundary every frame. isScatterGroup
        // stays true for these so outline/re-cull loops still skip the pool.
        bool scatterLodExempt = false;
        // Last level of the LOD chain: the cross-ribbon card.
        std::string proxyMeshKey;
        // ★★ LOD chain (ScatterLod.h). Owner side: thinned LOD1/LOD2 mesh keys
        //   (empty = that level was not worth building for this source).
        //   Level side: every derived level -- LOD1, LOD2 AND the proxy card --
        //   has isScatterProxy = true, which in this code base means "owns no
        //   instances, drawn from its owner's cull output" (RT AS, outline,
        //   UV patching and the CPU cull path all skip it on that flag).
        //   scatterLodLevel says which one: 1, 2 = thinned, 3 = proxy card.
        std::array<std::string, 2> lodMeshKeys;
        Backend::ScatterCutData scatterCut; // optional prototype, never per instance
        std::string scatterLodOwnerKey;
        uint8_t scatterLodLevel = 0;
        // CPU IDs are for material lookup only when the GPU stream also carries
        // plant tint or a directional card tag. Geometry owns that packed stream.
        bool packedPlantIds = false;
        // A fresh generation even if Vulkan recycles the same addresses.
        uint64_t shadowLodGeneration = 0;
        uint64_t shadowOwnerRevision = 0;
        uint32_t shadowRigidMaterial = UINT32_MAX;
        std::array<float, 40> scatterBands{}; // 8 local spheres + branch displacement
        // Owner side: InstanceGroup id, for the group's ScatterLod settings.
        int scatterGroupId = -1;
        std::vector<uint32_t> instanceIndices;  // indices into m_rasterInstances
        std::vector<CullingChunk> cullingChunks;
        std::vector<uint32_t> visibleInstanceIndicesCache;
        bool visibleInstancesDirty = true;
        uint64_t lastVisibleFrustumRevision = 0;
        uint64_t lastScatterTriangleTarget = 0;
        // Global instance buffer offset for production instancing.
        // vkCmdDraw*(... firstInstance) uses this to index into the single
        // shared buffer instead of binding a per-mesh instance buffer.
        uint32_t firstInstance = 0;
        uint32_t allocatedInstanceSlots = 0; // slots reserved in global buffer
        // GPU culling yuvalari (bkz. Viewport/RasterGpuCull.h).
        // cullMeshIndex: yalnizca kendi instance'i olan mesh'lerde gecerli --
        //   proxy mesh'lerin instance'i YOKTUR, onlarin komutunu SAHIBI yazar.
        // cullDrawSlot: her cizilebilir mesh'in indirect komut yuvasi.
        uint32_t cullMeshIndex = UINT32_MAX;
        uint32_t cullDrawSlot  = UINT32_MAX;
        // Bu mesh'in SIKISTIRILMIS cikti bolgesinin tabani (instance cinsinden).
        // Cizim, instance vertex buffer'ini bu tabandan bayt ofsetiyle baglar;
        // indirect komuttaki firstInstance 0 kalir.
        uint32_t cullOutBase   = 0;
        // CPU shadow copy for dirty-range detection during sculpt
        std::vector<float> cpuPositions;
        std::vector<float> cpuNormals;
        std::vector<uint32_t> cpuMatIds;
        RasterMaterialUsage materialUsage;
        // ★★★★ RayFusion'in publication imzasi bu akisin ICERIGINE bakar
        //   (materyal yeniden atamasi GPU tamponunu YERINDE gunceller, adres
        //   degismez). O hash her kare yeniden hesaplaniyordu ve maliyeti
        //   TLAS instance sayisiyla CARPILIYORDU: 97,6M instance ucgenlik bir
        //   sahnede kare basina ~1 GB'lik seri bayt hash'i, tek cekirdekte.
        //   Belirti "CPU %6" idi -- yani 16 mantiksal cekirdegin BIRI %100.
        //   Hash artik degistiginde hesaplanir; gecerlilik bayragini dusurmek
        //   cpuMatIds'e yazan HER yerin isi (bkz. audit_rayfusion_probe_grid).
        mutable uint64_t matIdsHash = 0;
        mutable bool matIdsHashValid = false;
        // ★★ Scatter proxy'si icin gerekli: impostor seridinin her dilimi,
        //   o dilimin SILUETINI belirleyen kaynak vertex'inin UV'sini ve
        //   materyalini devralir. Bunlar CPU'da tutulmadan proxy'nin
        //   materyale ulasmasi mumkun degil -- ve materyalsiz proxy, uzaktaki
        //   yarim sahnenin dokusuz matcap mukavvaya donmesi demekti.
        std::vector<float> cpuUVs;
        bool spawnShared = false; // spawned or duplicated objects show this mesh too: never edit it for one node
        bool spawnOwned = false;  // made for one spawned object, freed after it left
    };
    // Is the mesh drawn for an object other than `nodeName`? Only spawned and duplicated objects share one.
    bool rasterMeshHasOtherNodes(const RasterMeshBuffer& mesh, const std::string& nodeName) const {
        if (!mesh.spawnShared) return false;
        for (const uint32_t index : mesh.instanceIndices) {
            if (index < m_rasterInstances.size() && !m_rasterInstances[index].freeRow &&
                m_rasterInstances[index].nodeName != nodeName) return true;
        }
        return false;
    }
    struct SelectionOutlineDrawItem {
        const RasterMeshBuffer* mesh = nullptr;
        VkDeviceSize instanceByteOffset = 0;
        float maskValue = 1.0f; // 1.0 = primary selection tier, 0.5 = secondary
    };
    // ── Raster mesh buffers (lightweight, BLAS/TLAS-independent) ────────────


    struct RasterInstance {
        std::string meshKey;       // key into m_rasterMeshes
        std::string nodeName;      // for transform sync lookup
        Matrix4x4 transform;
        AABB localBBox;            // local-space bounding box (from source mesh)
        AABB worldBBox;            // world-space AABB (localBBox transformed)
        uint8_t mask = 0xFF;       // visibility
        uint8_t shownMask = 0xFF;  // scatter rows: the mask of a plant that is there
        int scatterGroupId = -1;   // direct InstanceManager lookup for large scatter groups
        bool rayFusionExcluded = false;
        // Slot of a simulation splat pool. Its mask follows the slot's scale
        // (0 = empty slot), so mask 0 here means "no particle", not "hidden".
        bool simPoolSlot = false;
        bool shadowWind = false;   // wind-enabled foliage, never a simulation pool
        // Resolved LocalShadowInvalidation::Mode for local-light shadow faces
        // (0 = auto: non-scatter instances and anything unresolved).
        std::uint8_t localShadowPolicy = 0;
        // Negative keeps normal Object Info origin hashing. Particle spheres
        // carry a stable logical identity so moving grains keep their colour.
        float objectRandom = -1.0f;
        uint32_t scatterInstanceIndex = UINT32_MAX;
        uint8_t fluidProxyChildIndex = 0;
        Matrix4x4 scatterSourceTransform = Matrix4x4::identity();
        int8_t scatterLodHint = -1; // -1=reclassify, 0=full, 1=proxy during paint
        bool freeRow = false; // no object: mask 0, no name, waits for the next spawned copy
    };
    std::unordered_map<std::string, RasterMeshBuffer> m_rasterMeshes;
    std::vector<RasterInstance> m_rasterInstances;
    std::vector<VulkanRT::VkGpuMaterial> m_cachedGpuMaterials;
    bool m_uploadFloatAsHalf = false;   // set only around uploadEnvironmentTexture
    // CPU-side cache of hair materials for RayFusion bounce table builder.
    // Populated by uploadHairMaterials(); consumed by prepareRayFusionBounce().
    std::vector<VulkanRT::HairGpuMaterial> m_cachedHairGpuMaterials;
    RasterMaterialPrograms m_rasterMaterialPrograms;
    bool materialPreviewMeshNeedsTransmission(const RasterMeshBuffer& mesh) const;
    VkPipeline materialPreviewShadingPipeline(const RasterMeshBuffer& mesh, bool depthPrepassActive) const;
    void createMaterialPreviewCoveredPipeline(const VkGraphicsPipelineCreateInfo& base, const std::string& shaderDir);
    void destroyMaterialPreviewCoveredPipeline();
    std::unordered_map<std::string, std::vector<uint32_t>> m_rasterNodeIndex;
    std::unordered_map<std::string, std::vector<uint32_t>> m_rtNodeIndex;
    size_t m_rasterNodeIndexInstanceCount = 0;
    size_t m_rtNodeIndexInstanceCount = 0;
    bool m_rasterGeometryDirty = true;  // force initial build
    // Focused owner for the shared shadow atlas, per-light matrices and the
    // alpha-cutout depth pipeline. Both Vulkan viewport implementations call
    // the same core; the giant backend files only contain integration wiring.
    std::shared_ptr<MaterialPreviewShadowResources> m_materialPreviewShadows;
    std::shared_ptr<MaterialPreviewIblResources> m_materialPreviewIbl;
    std::shared_ptr<MaterialPreviewProbeResources> m_materialPreviewProbes;
    std::shared_ptr<RayFusionSceneASResources> m_rayFusionSceneAS;
    bool m_rayFusionSceneASYielded = false;
    uint64_t m_rayFusionSceneASYields = 0;
    std::shared_ptr<RayFusion::SphereImpostorRenderer> m_rayFusionSpheres;
    std::shared_ptr<RayFusion::SphereSceneAS> m_rayFusionSphereAS;
    std::unordered_map<uint64_t, std::vector<std::array<float, 4>>> m_rayFusionSpherePrevCache;
    uint64_t m_rayFusionSphereVersion = 0;
    bool m_rasterShadowCacheDirty = true;
    Vec3 m_rasterSceneBoundsMin{ 0.0f, 0.0f, 0.0f };
    Vec3 m_rasterSceneBoundsMax{ 0.0f, 0.0f, 0.0f };
    bool m_rasterSceneBoundsValid = false;
    void markRasterShadowCacheDirty() { m_rasterShadowCacheDirty = true; }
    void syncRayFusionSpheresFromGroups(const std::vector<InstanceGroup>& instanceGroups);
    void destroyRayFusionSpheres();
    VkBuffer rayFusionSphereSsboBuffer() const;
    VkDeviceSize rayFusionSphereSsboSize() const;
    std::shared_ptr<RayFusionProbeTraceResources> m_rayFusionProbeTrace;

    // Same-frame directional RT shadows; off by default, cascade fallback.
    std::shared_ptr<MaterialPreviewRtShadowResources> m_rtShadow;
    std::shared_ptr<ScreenGiResources> m_screenGi;
    RayFusion::ScreenGiSettings m_screenGiSettings;
    // True while the screen GI history is still filling after a change.
    bool screenGiPending() const;
    RayFusion::ScreenGiStatus screenGiStatus() const override;
    bool setScreenGi(const RayFusion::ScreenGiSettings&, std::string& error) override;
    void resetScreenGiFrame(VkCommandBuffer cmd, uint32_t width, uint32_t height);
    void prepareScreenGiFrame();
    void recordScreenGi(VkCommandBuffer cmd, const Matrix4x4& viewProj);
    void destroyScreenGi();

    // ★★★★★ Piksel basina spekuler yansima. Bu gecis env lookup'ini DEGISTIRIR,
    //   metalik bir terim EKLEMEZ: fragment shader agirligi G-buffer'a yazar,
    //   gecis `agirlik * (izlenen - env(R))` ekler. Iskalayan isin goruntuyu HIC
    //   degistirmez (dikis yapisal olarak olusamaz) ve gecis hic kosmazsa
    //   goruntu bugunkunun aynisi kalir.
    // ★ SIRALAMA: `record` ana HDR gecisi KAPANDIKTAN sonra, transmission
    //   replay'den ONCE kosar -- cam boylece yansima duzeltilmis bir goruntuyu
    //   kirar. Screen GI'in yerinde kosamaz: orada G-buffer'i yazan hicbir sey
    //   henuz kosmamistir.
    std::shared_ptr<ReflectionResources> m_reflection;
    // ★ POD bayrak: kare dongusu TU'su `ReflectionResources`i EKSIK tip olarak
    //   goruyor, yani oradan `m_reflection->recorded` okunamaz. Ayni desen
    //   `m_rtShadowCoveredLastFrame`de de bu yuzden var.
    bool m_reflectionRecordedLastFrame = false;
    RayFusion::ReflectionSettings m_reflectionSettings;
    RayFusion::ReflectionStatus reflectionStatus() const override;
    bool setReflection(const RayFusion::ReflectionSettings&, std::string& error) override;
    void resetReflectionFrame(uint32_t width, uint32_t height);
    void prepareReflectionFrame();
    void recordReflectionPass(VkCommandBuffer cmd, const Matrix4x4& viewProj,
                              const Matrix4x4& view, uint32_t width, uint32_t height);
    void destroyReflection();
    bool m_rtShadowAllowed = false;
    bool m_rtShadowHasMaterialPrograms = false;
    void updateRtShadowMaterialPrograms(const std::vector<uint32_t>& words);
    bool ensureRtShadowResources(uint32_t width, uint32_t height);
    bool collectRtShadowTables();
    void prefetchRtShadowTables();
    bool prepareRtShadowFrame(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                              uint32_t frameSlot, bool eligible);
    void resumeRtShadowShading(VkCommandBuffer cmd, const Matrix4x4& viewProj,
                               const VkRenderPassBeginInfo& original);
    void destroyRtShadowResources();
    void recordRtShadowPass(VkCommandBuffer cmd, const Matrix4x4& viewProj,
                            uint32_t width, uint32_t height);
    bool setRtShadow(bool enabled) override;
    bool rtShadowAllowed() const override { return m_rtShadowAllowed; }
    bool getRtShadowStatus(bool& supported, bool& ready, uint32_t& rays,
                           uint32_t& cascadesReplaced,
                           std::string& reason) const override;
    // ★★★ THE single answer to "will the ray pass own this light this frame".
    //   prepareRtShadowFrame picks its light with this, and the cascade builder
    //   decides to stand down with this. Two predicates would drift, and the
    //   drift is silent in BOTH directions: one way the light is shadowed twice
    //   (cost), the other way not at all (a hole).
    //   CPU state only -- it has to be answerable before the frame's command
    //   buffer opens, which is where the cascade views are already built.
    // ★★★★ Bir ISIK degil bir ISIK KUMESI. Dunya gunesi ile bir Directional
    //   sahne isigi bu uygulamada birbirine SENKRONLANIR (sun_elevation/azimuth
    //   degisince ilk directional isik ayni yone yazilir; bkz.
    //   syncDirectionalLightToWorldSun ve scene_ui_world.cpp). Yani raster tek
    //   bir fiziksel gunes icin IKI cascade kumesi cizerken, tek bir ekran
    //   maskesi ikisini de karsilar -- ayni yon, ayni gorunurluk.
    //   ★ Kapsama, senkron ANAHTARINA degil OLCULEN YONE bakar: bir isik ancak
    //   yonu birincil yonle ayni ise (dot >= kAlignDot) devralinir. UI anahtari
    //   kapali ama yonler denk ise yine devralinir; anahtar acik ama biri elle
    //   cevrilmisse devralinmaz. Bayrak bir niyet, yon bir olcumdur.

    bool rtShadowCoveredLight(RtShadowCoverage& coverage, std::string& reason) const;
    // Last frame's ACTUAL outcome, not this frame's intent. The scene AS is
    // built one call AFTER the cascade views (it hangs off the world bindings,
    // which must run after the shadow prepare because that prepare can reseat
    // their buffer), so readiness cannot be read in time. Standing down on the
    // previous frame's measured success makes the miss self-correcting: the
    // frame RT fails, this goes false and the cascade is back the next frame.
    bool m_rtShadowCoveredLastFrame = false;
    uint32_t m_rtShadowCascadesReplaced = 0;

    // ── Per-pass frame timing ───────────────────────────────────────────────
    // ★★★★★ Added 2026-09-09. Before this, a 467 ms foliage frame had NO
    //   breakdown at all: the 92 ms the RT shadow handoff saved had to be
    //   inferred from an A/B on the display loop period, one frame per IPC
    //   round trip. That answers "did this switch help" and nothing else.
    RasterGpuTimers m_rasterGpuTimers;
    RasterStageAccumulator m_rasterStageAccum;
    // Host time recorded per stage this frame, same order as RasterStage.
    std::array<double, RasterStageAccumulator::kStageCount> m_rasterCpuStageMs{};
    std::chrono::steady_clock::time_point m_rasterStageClock{};
    // ★★★★ What the LAST frame actually did, not what the arm asks for. The RT
    //   shadow pass forces a depth prepass on whether or not the user's arm is
    //   set, so reading the arm made the instrument contradict ITSELF: measured
    //   2026-09-09, applied.depth_prepass said false in the same window where
    //   the depth_prepass stage reported 19.5 ms with frames_ran = every frame.
    bool m_rasterDepthPrepassRan = false;
    // Closes the host clock on `stage` and opens the next one. Paired with the
    // GPU mark at the same call site so the two halves cannot describe
    // different boundaries.
    void markRasterStage(VkCommandBuffer cmd, RasterStage stage, bool ran);
    // MaterialPreviewShadowResources is opaque outside its own translation
    // unit, so the two facts the instrument needs about the atlas come through
    // here rather than by reaching into an incomplete type.
    void materialPreviewShadowAtlasState(bool& active, uint32_t& shadowedLights) const;
    const RasterShadowFrameStats& materialPreviewShadowStats() const;
    void beginRasterStageTimings(VkCommandBuffer cmd);
    void publishRasterStageTimings(VkCommandBuffer cmd, double frameCpuMs,
                                   uint64_t visibleTriangles, uint32_t drawCalls);
    // Virtual: the viewport backend adds what only it owns (material spec).
    virtual RasterAppliedState sampleRasterAppliedState() const;
    // ★ Deliberately left in this `protected:` section, like getRtShadowStatus
    //   above it. These override PUBLIC virtuals on IBackend, and callers reach
    //   them through that base -- so narrowing the access here costs nothing and
    //   inserting a `public:`/`private:` pair would silently re-section every
    //   member below, which the derived viewport backend reads.
    bool getRasterStageTimings(RasterStageTimings& out) const override;
    bool resetRasterStageTimings() override;

    // ── Per-pass frame timing ───────────────────────────────────────────────
    // ★★★★★ Added 2026-09-09. Before this, a 467 ms foliage frame had NO
    //   breakdown at all: the 92 ms the RT shadow handoff saved had to be
    //   inferred from an A/B on the display loop period, one frame per IPC
    //   round trip. That answers "did this switch help" and nothing else.
 

    // Host time recorded per stage this frame, same order as RasterStage.
    
  
    // Closes the host clock on `stage` and opens the next one. Paired with the
    // GPU mark at the same call site so the two halves cannot describe
    // different boundaries.

 
    void publishRasterStageTimings(double frameCpuMs);

public:

   
    bool m_rasterUseGlobalInstBuffer = false;  // false = CPU fallback
    void refreshRasterInstanceLayout();
    uint64_t m_rasterBuiltGeometryGeneration = 0;
    uint64_t m_rasterSpawnGenerations = 0; // part of the above that was births and removals
    // ★★★★ Bumped when the skinned raster vertex buffers are rewritten in
    //   place WITH A DIFFERENT POSE. The RayFusion AS gate hashes buffer
    //   HANDLES and counts, and GPU skinning changes neither -- so without a
    //   counter the gate is structurally unable to see a deforming mesh, and
    //   the traced shadow stays at the pose of the frame the AS was built in.
    //
    //   ★★★★★ MEASURED 2026-09-13, and it is why the pose hash exists: bumping
    //   this whenever the skinning DISPATCH ran cost 2.18 ms of refit every
    //   frame on a timeline PARKED at frame 0 -- roughly twice the entire
    //   1.20 ms render frame, spent reproducing a tree that was already
    //   correct. The compute dispatch runs unconditionally; "a dispatch
    //   happened" is therefore not evidence that anything MOVED. Only
    //   noteSkinnedPose() may touch this.
    RenderPresentationTier m_presentationTier = RenderPresentationTier::Automatic;
    // Last RayFusion::rasterQualityStore() revision this backend applied.
    uint64_t m_rasterQualityRevision = 0;
    uint64_t m_rasterSkinGeneration = 0;
    bool m_rasterSkinnedMotionVariant = false;
    uint64_t m_rasterSkinPoseHash = 0;
    const char* m_rasterBuiltGenSource = "init";
    std::string m_rayFusionShaderDir;
    std::shared_ptr<MaterialPreviewTransmissionResources> m_materialPreviewTransmission;
    std::shared_ptr<MaterialPreviewSdfSurfaceResources> m_materialPreviewSdfSurface;
    std::shared_ptr<MaterialPreviewVolumeResources> m_materialPreviewVolume;
    bool m_rasterDepthPrepassAllowed = false;
    std::unique_ptr<Backend::RasterGlobalInstanceBuffer> m_rasterGlobalInstBuf;
    bool m_rasterGlobalInstLayoutDirty = true;   // mesh→firstInstance stale
    uint32_t m_lastFrameInstanceUploadCount = 0;
private:
    std::shared_ptr<RayFusionBounceResources> m_rayFusionBounce;
    // Where the compiled SPV lives. Cached when the IBL resources are created,
    // because the per-frame probe service has no shader-dir argument and adding
    // one to every caller would spread a path through the frame loop.


    // ── Production instancing: single global instance buffer ────────────
  

    void rebuildRasterInstanceLayout();           // compact pack all meshes
    // Layout + upload in ONE body. Every geometry build must end here; the
    // realtime viewport's override once carried its own copy of this tail and
    // silently dropped the layout call, which left GPU culling permanently off.
  
    // A/B lever for the whole global-instance-buffer + GPU-culling path. False
    // forces the per-mesh fallback, which is what shipped before 2026-09-08.
    bool setRasterGpuInstancing(bool enabled) override;
    bool rasterGpuInstancingAllowed() const override { return m_rasterGpuInstancingAllowed; }
    bool m_rasterGpuInstancingAllowed = true;
    bool setRasterDepthPrepass(bool enabled) override;
    bool rasterDepthPrepassAllowed() const override { return m_rasterDepthPrepassAllowed; }
    bool setRasterHiZOcclusion(bool enabled) override {
        m_rasterHiZAllowed = enabled;
        if (!enabled && m_rasterHiZ) m_rasterHiZ->invalidate();
        return true;
    }
    bool rasterHiZOcclusionAllowed() const override { return m_rasterHiZAllowed; }
    bool m_rasterHiZAllowed = true;
    bool uploadMeshletToMegaBuffer(const std::string& key,
                                   const MeshletBuilder::DagOutput& dag,
                                   const float worldMatrix16[16]) override;
    bool setMeshletMegaBufferLive(bool enabled) override;
    MegaBufferStats meshletMegaBufferStats() const override {
        return m_meshletMegaBuffer ? m_meshletMegaBuffer->stats() : MegaBufferStats{};
    }
    FoliageWindStats foliageWindStats() const override;
    void setFoliageWindProbe(uint32_t first, uint32_t count) override;
    bool readFoliageWindProbe(std::vector<FoliageWindProbe>& out) const override;
    bool foliageWindPlant(int groupId, uint32_t instance, uint32_t& outPlant) const override;
    // ★★★★ VARSAYILAN KAPALI, ve bu bir OLCUM sonucudur (2026-09-08).
    //   Orman sahnesinde dort turda: KAPALI 323,5/323,7/324,4/324,1 ms,
    //   ACIK 339,0/366,8/337,4/340,9 -- yani on gecis ~22 ms (%7) EKLIYOR ve
    //   olculebilir hicbir sey kazandirmiyor.
    //   Anlami: bu sahnedeki maliyet OKLUZYON overdraw'i degil, mikro-ucgen
    //   QUAD KUANTALAMASI. Derinlik testi yalnizca GIZLI fragment'i eler;
    //   piksel-altindaki her ucgen kendi 2x2 quad'ini yine de calistirir ve o
    //   fragment'ler GORUNURDUR -- elenecek bir sey yok.
    //   ⚠ Ayrilamayan ikinci ihtimal: ana fragment shader'da `discard` var ve
    //   `early_fragment_tests` beyani YOK, yani surucu erken-Z REDDINI tamamen
    //   kapatmis olabilir. Ikisi de ayni olcumu uretir.
    //   Kol ve pipeline KORUNDU: RT golge maskesi icin piksel basina derinlik
    //   gerekiyor ve orada 113 ms'lik golge terimine karsi 22 ms iyi bir takas.

    void writeRasterInstanceTransformsToGlobal(); // batch write all transforms

    // Generation counter: last g_scene_geometry_generation value seen when
    // raster geometry was built.  Allows skipping redundant rebuilds on
    // Rendered→Solid transitions when scene geometry hasn't changed.

    // Attribution for the token above: which code path last wrote it. Only a FULL
    // raster build may write it; this string is logged by the early-out so a cache
    // that wrongly claims to be current names its writer instead of hiding.
    
private:
    // Solo-mesh BLAS build-order triangle pointers (blasIndex -> ordered tris).
    // Captured during full geometry build so the interactive sculpt/edit refit
    // (updateMeshBLASPartial) can upload vertex positions in the EXACT slot order
    // the BLAS was built with — the editable mesh_cache iteration order is not
    // guaranteed to match the scene-graph traversal order used at build time, and
    // a mismatch would scatter positions into the wrong BLAS slots (corruption).
    std::unordered_map<uint32_t, std::vector<std::shared_ptr<Triangle>>> m_soloBlasBuildTriangles;
    std::unordered_map<uint32_t, std::unordered_map<const Triangle*, uint32_t>> m_soloBlasBuildTriangleSlots;

    // Solo BLASes built via uploadTriangleMeshIndexed() (indexed geometry). These do NOT use
    // m_soloBlasBuildTriangles for refit — their interactive refit re-reads the mesh SoA
    // directly (vCount unique verts), so we record the source mesh + space here instead.
    struct SoloIndexedMeshInfo {
        TriangleMesh* mesh = nullptr;
        bool localSpace = false; // true => refit reads bind/local P_orig, false => live P
    };
    std::unordered_map<uint32_t, SoloIndexedMeshInfo> m_soloBlasIndexedMesh;
    // Spawned objects (VulkanBackend_LiveWorld.cpp). Shared: traced for several objects, so it
    // must not be refit for one of them. Spawned: made for one. Free: its object left.
    std::unordered_set<uint32_t> m_rtSharedBlas;
    std::unordered_set<uint32_t> m_rtSpawnedBlas;
    std::vector<uint32_t> m_rtFreeBlas;
    bool rtBlasServesOthers(uint32_t blasIndex);
    uint32_t uploadSpawnedBlas(TriangleMesh* mesh, const std::string& key);
    bool syncRtScatterMirror();
    // How far each copy has followed InstanceManager::scatterEdits().
    Vegetation::ScatterCursor m_rasterScatterCursor, m_rtScatterCursor;
    void rebuildInstanceSyncCache();
    void publishRtInstances(bool newMeshes);
    // Re-reads a solo indexed BLAS's mesh SoA and MODE_UPDATE-refits it (no 3N gather).
    bool refitIndexedSoloBLAS(uint32_t blasIndex, bool refreshTlas = true);
    bool refitFlatMeshBLAS(const std::string &nodeName, bool refreshTlas);
    // *** CPU mirror for that refit. It REPLACES the two full-size temporaries
    //   the refit used to allocate and free on EVERY sculpt dab, and it is what
    //   lets the refit upload only the vertex range that actually moved.
    //   ONE slot on purpose: only one object is edited at a time, so a second
    //   index simply takes the slot over (its buffers are reused, not
    //   reallocated). Animation that rotates through several meshes therefore
    //   never accumulates mirrors -- it just keeps paying the full upload it
    //   already paid before this existed.
    struct BlasRefitMirror {
        std::vector<float> positions;
        std::vector<float> normals;
        // A mesh whose whole shape changes per refit (keyframed/skinned) gains
        // nothing from the diff, so after a refit that dirtied most of the mesh
        // the diff is skipped -- but re-probed periodically, otherwise sculpting
        // a mesh that was animated earlier would be stuck on the slow path.
        bool diffWorthwhile = true;
        uint32_t refitsSinceProbe = 0;
    };
    static constexpr uint32_t kBlasRefitDiffProbeInterval = 16;
    uint32_t m_blasRefitMirrorIndex = UINT32_MAX;
    BlasRefitMirror m_blasRefitMirror;
    struct InstanceTransformCache { int instance_id; std::shared_ptr<Hittable> representative_hittable; };
    std::vector<InstanceTransformCache> m_instance_sync_cache;
    // Last scatter transform generation consumed by the Vulkan TLAS. Static
    // biome groups therefore cost O(groups), rather than O(all instances), per sync.
    std::unordered_map<int, uint64_t> m_scatterTransformRevisions;
    std::vector<VulkanRT::GpuTLASInstanceSource> m_pendingGpuInstanceSources;
    VulkanRT::InstancePreparationStats m_instancePreparationStats;
    bool m_gpuInstanceUpdatePending = false;
    bool m_gpuInstanceCpuMirrorStale = false;
    uint32_t m_gpuInstanceDirtyGroupCount = 0;
    bool queueGpuScatterInstanceUpdate(const std::unordered_set<int>& dirtyGroups);
    void recordGpuInstancePrepass(VkCommandBuffer cmd, uint32_t frameSlot);
    bool m_topology_dirty = false; // set when instances/BLAS list changes
    std::vector<Matrix4x4> m_currentSkinMatrices;
    void restoreCurrentSkinning(const std::vector<std::shared_ptr<Hittable>>& objects, bool rasterOnly);
    // Lifetime sentinel shared with destroyFn lambdas stored in SceneTextureManager.
    // Set to false before container teardown so lambdas that outlive this backend
    // skip the container-erase step and only destroy GPU handles.
    std::shared_ptr<bool> m_containerAlive = std::make_shared<bool>(true);
    // Uploaded textures (map from opaque handle/key -> ImageHandle)
    public:
    std::unordered_map<uint64_t, int64_t> m_uploadedImageIDs;     // cacheKey (pointer+flags) -> textureId
    std::unordered_map<int64_t, uint64_t> m_textureIdToCacheKey;  // reverse: textureId -> cacheKey (O(1) eviction cleanup)
    // Diagnostic only: cacheKey -> (owning Texture address, its name at claim time).
    // The address is kept for identity comparison and is NEVER dereferenced — a
    // Texture can die and a later one can collide from a different address. Lets
    // resolveTextureHandle report two textures landing on one bindless slot, which
    // otherwise shows up only as a material silently wearing another's image.
    std::unordered_map<uint64_t, std::pair<const void*, std::string>> m_cacheKeyOwner;
    int64_t m_nextTextureID = 1;
    uint64_t m_textureCacheGeneration = 1;

    uint64_t m_textureUploadBytes = 0;
    uint32_t m_textureUploadCount = 0;
    uint32_t m_textureUploadBC4Count = 0;
    uint32_t m_textureUploadBC5Count = 0;
    uint32_t m_textureUploadBC7Count = 0;
    uint32_t m_textureUploadR8Count = 0;
    uint32_t m_textureUploadRGBA8Count = 0;
    uint32_t m_textureUploadFloatCount = 0;
    uint32_t m_textureUploadRG8Count = 0;
    bool m_textureUploadSummaryDirty = false;
    
    // NanoVDB grid device buffers mapped by vdb_id
    std::unordered_map<int, VulkanRT::BufferHandle> m_vdbBuffers;
    // NanoVDB temperature grid device buffers mapped by vdb_id (fire/blackbody)
    std::unordered_map<int, VulkanRT::BufferHandle> m_vdbTempBuffers;
    std::unordered_map<int, VulkanRT::BufferHandle> m_vdbFlameBuffers;
    // Mapped content versions for NanoVDB grids to prevent redundant CPU-to-GPU kopyalama
    std::unordered_map<int, uint32_t> m_vdbUploadedVersions;
    std::unordered_map<int, uint32_t> m_vdbTempUploadedVersions;
    std::unordered_map<int, uint32_t> m_vdbFlameUploadedVersions;
    // Material-coordinate (UVW) field device buffers, mapped by vdb_id, plus the
    // producer version last uploaded. Same lifecycle as the NanoVDB buffers
    // above and torn down with them — a device buffer that outlives its vdb_id
    // is reachable only through a stale address, which reads as valid memory.
    std::unordered_map<int, VulkanRT::BufferHandle> m_uvwBuffers;
    std::unordered_map<int, uint32_t> m_uvwUploadedVersions;
    // ★★★ Live dense-gas grids copied into THIS adapter's own device memory,
    // for the backend that does not own the simulation compute device. The
    // addresses the simulation publishes are raw VkDeviceAddresses and mean
    // nothing on a second VkDevice — they read as zero density, i.e. exactly
    // like empty smoke, which is why the realtime viewport drew no gas at all.
    // Same lifecycle and same stale-sweep rule as m_vdbBuffers above: a device
    // buffer that outlives its vdb_id is reachable only through a stale address,
    // and freed device memory does not stop being readable.
    std::unordered_map<int, VulkanRT::BufferHandle> m_denseGasBuffers;
    std::unordered_map<int, VulkanRT::BufferHandle> m_denseGasTempBuffers;
    std::unordered_map<int, uint64_t> m_denseGasUploadedVersions;
    // VDB volumes in the ORDER they were added to the TLAS (customIndex 0,1,2...)
    // Guarantees SSBO layout matches gl_InstanceCustomIndexEXT lookups in the shader.
    // ★CONTRACT: only updateGeometry()/rebuildAccelerationStructure() — the two
    // places that (re)build the TLAS — may modify this. Every other code path must
    // treat it as read-only truth, and a volume with no content for a frame is
    // published as an is_active=0 SLOT, never removed from the array. Shrinking it
    // desyncs the baked customIndex from the SSBO and silently makes slot i
    // describe a different volume.
    std::vector<std::shared_ptr<Hittable>> m_orderedVDBInstances;
    // Volume slot count recorded when the TLAS was last built; syncVDBVolumesToGPU
    // compares against it to catch violations of the contract above.
    uint32_t m_tlasVolumeSlotCount = 0;
    // Consecutive geometry rebuilds that passed over a visible-but-unloaded
    // volume and re-armed the rebuild flag to try again. Bounded, because a
    // volume that never loads (missing file, failed grid) would otherwise
    // request a rebuild every single frame — a far worse fault than the one the
    // retry exists to fix. Reset whenever a rebuild completes with no misses.
    uint32_t m_volumeNotReadyRetries = 0;
    // Same idea one layer down: a volume that HAS a TLAS slot but whose content
    // was missing from this frame's packet. Bounded so a genuinely deleted
    // volume cannot keep requesting republishes.
    uint32_t m_volumeContentGapRetries = 0;
    // Consecutive clean passes seen for each of the two counters above. The
    // retry budget is rearmed only after a RUN of them, so a volume that
    // alternates present/missing (a continuously regenerating fluid surface)
    // cannot hold the budget open and rebuild forever.
    uint32_t m_volumeNotReadyCleanRuns = 0;
    uint32_t m_volumeContentGapCleanRuns = 0;

    // ★★ Last published volume slot contents, keyed by volume identity rather
    // than by slot index. updateGeometry REBUILDS m_orderedVDBInstances, which
    // re-bakes every customIndex — and several call sites run updateGeometry
    // without a following syncVDBVolumesToGPU (file animations, skinning, the
    // sim worker's light path). Those frames leave the SSBO ordered for the
    // PREVIOUS TLAS, so a volume reads another volume's data: the reported
    // black slab filling a fluid domain. Keeping the data by identity lets the
    // backend re-lay the buffer into the new order by itself, with no scene
    // access and nothing for a call site to forget.
    std::unordered_map<int, VulkanRT::VkVolumeInstance> m_publishedVolumeByKey;
    std::vector<int> m_publishedVolumeKeyOrder;
    // Packet-order publish only (no TLAS mapping): the vdb id each slot was
    // filled from. Diagnostic (render.volume_slots); nothing renders from it.
    std::vector<int> m_publishedPacketVdbIds;
    // Volume identity for each entry of m_orderedVDBInstances, in TLAS order.
    // A backend-local serial per volume OBJECT; kNoVolumeKey for a null entry.
    //
    // ★★ This used to be the VDB volume id (VDBVolume::getVDBVolumeID /
    // GasVolume::live_vdb_id). That is a RESOURCE HANDLE, not an identity, and it
    // churns BY DESIGN: invalidateSimulationRenderBindings (scene_data.h) unloads
    // the grid and drops the id to -1 on every sim rebind so the next
    // registerOrUpdateLiveVolume takes the prev_id < 0 branch and forces a fresh
    // upload. Re-registration then hands back a NEW id for the very same volume.
    // Keyed on that, m_publishedVolumeByKey filled up under the OLD ids, so after a
    // TLAS re-bake republishVolumeSlotsForTLASOrder looked up the NEW ids, missed,
    // and published an INACTIVE slot for a volume that actually had content.
    // Observed as `[VolumeSSBO] volume slot ORDER changed: [51,INT_MIN] -> [52,53]`
    // on exactly the frame the fluid reached the domain floor and the bindings were
    // invalidated. Same root cause family as the volume-identity churn that
    // produced the domain-edge black band: never derive identity from transient
    // runtime state.
    static constexpr int kNoVolumeKey = (std::numeric_limits<int>::min)();
    std::vector<int> computeOrderedVolumeKeys() const;
    // Stable per-object volume key. The weak_ptr is the guard that makes the raw
    // address safe to use as the map key: a destroyed volume's address can be
    // handed to a new allocation, and without the identity check that new volume
    // would silently inherit the dead one's cached SSBO slot.
    int stableVolumeKey(const std::shared_ptr<Hittable>& instance) const;
    mutable std::unordered_map<const void*,
                               std::pair<int, std::weak_ptr<Hittable>>> m_volumeStableKeys;
    mutable int m_nextVolumeStableKey = 1;
    // Re-lay the cached slots into the current TLAS order. No-op when the order
    // is unchanged or nothing has been published yet.
    void republishVolumeSlotsForTLASOrder();

    // ── Volume light cache (docs/dev/VOLUME_LIGHT_CACHE.md) ─────────────────
    // One GPU_ONLY buffer: a 512-byte header (slot table) followed by entries
    // the volume closest-hit fills lazily. The shader finds it through the world
    // buffer (volumeLightCacheLo/Hi), so a reallocation must re-upload the world.
    //
    // `stamps` carries one content stamp per published slot (NanoVDB/dense
    // versions). A publish path that cannot know the versions passes an empty
    // vector, and every slot gets a fresh epoch instead: refilling is the safe
    // answer to "did the density change?", reusing is not.
    void publishVolumeLightCache(const std::vector<uint64_t>& stamps);
    VulkanRT::BufferHandle m_volumeLightCache{};
    VolumeLightCacheStatus m_volumeLightCacheStatus;
    std::vector<uint64_t> m_volumeLightCacheStamps;   // last stamps, slot order
    std::vector<uint32_t> m_volumeLightCacheHeader;   // last uploaded header words
    VkBuffer m_volumeLightCacheHeaderBuffer = VK_NULL_HANDLE;  // buffer it went to
    uint64_t m_volumeLightCacheEpoch = 0;
    uint64_t m_volumeLightCacheAddressUploaded = 0;   // address in the last world upload
    bool m_worldUploadedOnce = false;
    // The lights every pass draws with: the authored ones, with the sun light
    // replaced by its dusk/moon value at night (VulkanBackend_NightSky.cpp).
    std::vector<std::shared_ptr<Light>> m_cachedLights;
    std::vector<std::shared_ptr<Light>> m_authoredLights;
    struct CelestialOverride {
        int index = -1; // -1: the authored lights pass through
        Vec3 travel{0, 0, 0}, color{0, 0, 0};
        float intensity = 0.0f;
        bool operator==(const CelestialOverride& o) const {
            return index == o.index && travel.x == o.travel.x && travel.y == o.travel.y &&
                   travel.z == o.travel.z && color.x == o.color.x && color.y == o.color.y &&
                   color.z == o.color.z && intensity == o.intensity;
        }
    };
    CelestialOverride m_celestial;
    std::shared_ptr<DirectionalLight> m_celestialLight;
    atmosphere::NightInputs m_nightInputs;
    atmosphere::NightState m_night; // of m_cachedWorld
    void updateNight();
    int celestialLightIndex() const;
    CelestialOverride resolveCelestial() const;
    std::vector<std::shared_ptr<Light>> effectiveLights();
    const std::vector<std::shared_ptr<Light>>& cachedLights() const noexcept {
        return m_cachedLights;
    }
    bool isNightMoonless() const noexcept {
        return m_night.enabled &&
               (m_night.active == atmosphere::CelestialLight::None ||
                !(m_night.light_strength > 0.0f));
    }
    void refreshCelestialLight();
    Vec3 mediaSun(float& irradiance) const;
    // Cached world data when device not yet ready
    WorldData m_cachedWorld;
    int64_t m_envTexID = 0;
    // Set to true after uploadAtmosphereLUT() succeeds — used to set _pad5 (nishitaLutReady) in world buffer
    bool m_atmosphereLutReady = false;
    bool m_atmosphereLutGenerationInProgress = false;
    // ★★★★ LUT'un HANGI atmosferden uretildigi. `World::needsLUTUpdate()` TEK
    //   ve PAYLASILAN bir bayrak; iki adapter (RT + raster viewport) ayri
    //   VkDevice'ta yasadigi icin ilk uretip `clearLUTDirty()` cagiran otekini
    //   BAYAT LUT ile birakiyordu -- ve `m_atmosphereLutReady` hala true
    //   oldugundan emniyet agi da devreye girmiyordu. "Hazir mi" bir olcum
    //   degil; "NEYE gore hazir" olcumdur.
    uint64_t m_atmosphereLutSignature = 0;
    uint64_t m_lastCameraHash = 0;
    Vec3 m_prevViewDir;
    bool  m_hasPrevView = false;
    // When true, clear the UI framebuffer/texture on next renderProgressive call
    bool m_forceClearOnNextPresent = false;
    // [PERF] True after resetAccumulation() already cleared GPU images — skip redundant
    // frame-0 clears in renderProgressiveImpl to avoid double work.
    bool m_imagesCleared = false;

    // ── Hair geometry ────────────────────────────────────────────────────────
    // Hair TLAS instances (kept separate from mesh instances so they survive
    // partial scene reloads and are merged in at TLAS build time).
    std::vector<VulkanRT::TLASInstance> m_hairVkInstances;
    // groomName -> BLAS index (so we can re-upload strands when they change)
    std::unordered_map<std::string, uint32_t> m_hairGroomRegistry;

    // Signature of the hair topology the live BLAS was built for (segment / strand /
    // material counts). While it is unchanged, an upload only has to refresh the segment
    // SSBO and refit the BLAS in place — no teardown, no vkDeviceWaitIdle. Grooming and
    // skinned animation change positions, not topology, so they hit that path
    // continuously. 0 = no live hair BLAS / force the full path.
    // The BLAS index itself is NOT cached here; it is read from m_hairVkInstances[0]
    // so it cannot go stale behind a mesh-geometry rebuild.
    uint64_t m_hairTopologySignature = 0;

    // ── GPU hair expansion state (uploadHairGuidesGPU / recordHairPrepass) ────
    bool     m_hairGpuActive = false;                 // GPU path is driving hair this session
    bool     m_hairDirtyGpu  = false;                 // a prepass is due (guides changed this frame)
    bool     m_hairAnyDynamic = false;                // any visible groom uses Verlet dynamics → force hair BLAS MODE_BUILD
    uint32_t m_hairGpuWorstSegments = 0;              // worst-case segment count the buffers/BLAS are sized for
    std::vector<VulkanRT::VulkanDevice::HairExpandPush> m_hairGpuDispatches;   // one per visible groom

    // Number of mesh BLASes stored at the start of m_device->m_blasList.
    // Hair BLASes are always appended after this index so clearHairGeometry()
    // can destroy and remove only the hair BLASes without touching mesh BLASes.
    uint32_t m_meshBlasCount = 0;





    // True once a BLAS has been uploaded WITH the per-vertex pointiness block. The node
    // editor reads it back (geometryHasPointiness) to decide whether a graph that newly
    // reads Pointiness needs a one-time geometry re-upload — without it, every slider
    // tweak in the editor would trigger a full rebuild.
    bool m_geometryBuiltWithPointiness = false;
    // Same gate for the Attribute node's per-vertex block (geometryHasAttributes).
    bool m_geometryBuiltWithAttributes = false;

    // Frustum culling for solid viewport
    struct FrustumPlane {
        Vec3 normal;
        float d;
        float distanceTo(const Vec3& p) const { return Vec3::dot(normal, p) + d; }
    };
    FrustumPlane m_frustumPlanes[6];
    uint64_t m_rasterFrustumRevision = 0;
    uint64_t m_rasterFrustumHash = 0;
    Vec3 m_rasterCullCameraPosition;
    float m_rasterCullFocalLengthPixels = 0.0f;
    float m_rasterMinChunkScreenRadiusPixels = 2.0f;
    // ★ ADI BILEREK "target": GPU culling'e gecisle birlikte bu sayi artik sert
    //   bir tavan degil, kareler arasi yakinsayan bir LOD mesafe esiginin
    //   hedefidir. Hizli kamera hareketinde bir-iki kare asilabilir.
    //   Gerekce: shaders/raster_cull.comp basindaki yorum.
    uint64_t m_rasterScatterTriangleTarget = 96ull * 1000ull * 1000ull;
    float m_rasterScatterTargetScale = 1.0f;
    bool m_rasterScatterPaintActive = false;
    void extractFrustumPlanes(const Matrix4x4& viewProj);
    bool isAABBInFrustum(const AABB& box) const;
    bool isAABBFullyInsideFrustum(const AABB& box) const;
    bool isRasterChunkTooSmallToDraw(const AABB& box) const;
    void updateRasterInstanceWorldBBox(RasterInstance& ri) const;
    void rebuildRasterMeshCullingChunks(RasterMeshBuffer& mesh);
    void setRasterVisibleInstances(RasterMeshBuffer& mesh, const std::vector<uint32_t>& visibleInstanceIndices);
    void uploadVisibleRasterInstances(RasterMeshBuffer& mesh);

    // ── GPU culling (global instance buffer yolu) ───────────────────────────
    // Bu yol acikken CPU tarama yapilmaz; frustum testi ve scatter LOD ayrimi
    // raster_cull.comp icinde olur. Kapali kalirsa (pipeline/buffer kurulamadi)
    // m_rasterGpuCullActive false olur ve durum RAPORLANIR -- sessizce
    // culling'siz cizmek bu modulun duzeltmeye calistigi arizanin kendisidir.
    std::unique_ptr<RasterGpuCull> m_rasterGpuCull;
    bool m_rasterGpuCullActive = false;
    std::unique_ptr<RasterHiZPyramid> m_rasterHiZ;
    bool m_rasterHiZActive = false;
    bool m_rasterHiZHasPrev = false;
    Matrix4x4 m_rasterHiZPrevViewProj;
    uint32_t m_rasterHiZPrevW = 0;
    uint32_t m_rasterHiZPrevH = 0;
    std::unique_ptr<MeshletMegaBuffer> m_meshletMegaBuffer;
    mutable std::recursive_mutex m_meshletPageMutex;
    float m_rasterPrevWindTime = 0.0f;
    uint32_t m_rasterCullDrawSlotCount = 0;
    // ★ Cikti kapasitesi KAYNAKTAN BUYUK olabilir: LOD ayrimi olan her mesh
    //   icin ayri bir proxy bolgesi ayrilir.
    uint32_t m_rasterCullOutCapacity = 0;
    uint32_t m_rasterCullMeshCount = 0;
    bool m_rasterCullBindingsDirty = true;
    // ★★★ What the cull bindings were last built from: the quality preset (it
    //   gates the triangle-target split) and every scatter group's resolved
    //   LOD thresholds. Checked every frame before the cull. Without it a
    //   preset switch only requested a raster rebuild that the geometry
    //   generation gate then skipped, so the bindings kept the OLD split flag
    //   -- the call succeeded and nothing changed (measured 2026-12-14:
    //   identical 13.74 M visible triangles in "full" and "quality").
    uint64_t m_rasterCullBindingsSignature = 0;
    uint64_t rasterCullBindingsSignature() const;
    bool m_loggedRasterGpuCullFailure = false;

    // Son cizim gecisinin geometri olcumu.
    // ★ Temiz-sahne erken cikisinda BU DEGISMEDEN KALIR: o karede yeni bir
    //   olcum yapilmadi, ve sifirlamak "olctum, sifirdi" demek olurdu.
    //   Ekranda duran kare hala son olculen karedir.
    struct RasterGeometryStats {
        bool          global_instance_buffer = false;
        bool          gpu_culling = false;
        // ★ Derinlik on gecisi bu karede KOSTU mu -- ISTENEN degil UYGULANAN.
        //   Kol acik olsa da pipeline kurulamamis olabilir; o zaman sessizce
        //   eski tek gecisli yola dusulur ve ekranda hicbir farki olmaz.
        bool          depth_prepass = false;
        std::uint32_t total_instances = 0;
        std::uint32_t cull_mesh_count = 0;
        std::uint32_t draw_calls = 0;
        std::uint64_t visible_triangles = 0;
        std::uint64_t full_triangles = 0;
        std::uint64_t proxy_triangles = 0;
        std::uint32_t full_instances = 0;
        std::uint32_t proxy_instances = 0;
        // Thinned LOD1+LOD2 levels of the scatter LOD chain (ScatterLod.h).
        std::uint64_t lod_triangles = 0;
        std::uint32_t lod_instances = 0;
        std::uint32_t lod_culled_instances = 0;
        bool          hiz_occlusion = false;
        std::uint32_t occluded_instances = 0;
        std::uint64_t scatter_triangle_target = 0;
    };
    RasterGeometryStats m_rasterGeometryStats;
    // LOD mesafe esiginin sinirlari (dunya birimi kare).
    // ★ Alt sinir yalnizca SON CARE bir kapidir: kontrolcunun esigi tam sifira
    //   surukleyip her seyi proxy yapmasini engeller.
    //
    // ★★ Bilerek KUCUK (1 m). Once 25 m^2 (5 m) idi ve bu, bir arizanin
    //   kaynagiydi: instance'larin tamami kameradan 5 m icinde yogunlasmis bir
    //   sahnede esik bu tabana dayaniyor, hicbir sey demote edilemiyor ve
    //   ucgen hedefi UYGULANAMIYORDU -- tam olarak "alan kucuk gorunuyor ama
    //   butce asilmis" belirtisi. Asil koruma zaten kontrolcudedir: izin
    //   verilen instance sayisi en az 1'dir.
    static constexpr float kRasterLodMinDistanceSq = 1.0f;
    static constexpr float kRasterLodMaxDistanceSq = 1.0e18f;
    // ★★ LOD gecis bandinin yari genisligi, esigin carpani olarak. Mesafe
    //   KARESI uzerinde uygulanir, yani 0.35 dogrusal mesafede kabaca
    //   [-19%, +16%]'lik bir cozunme bandi demektir.
    //   0 yaparsan eski sert anahtar geri gelir: gecis sahnede suprulen
    //   gorunur bir cizgi olur ve tekduze yogun kumede sayim salinir.
    static constexpr float kRasterLodBandWidth = 0.35f;
    // ★★★ Full preset'inin TEK karar noktasi. GPU yolu (rebuildRasterCullBindings)
    //   ve CPU yolu (uploadVisibleRasterInstances) bunu AYNI fonksiyondan
    //   okur. Iki ayri kosul yazmak, birinin unutuldugu ve modun yalnizca
    //   yarim caistigi -- yani GPU culling acikken tam kalite, kapaliyken
    //   proxy'li -- sessiz arizasini uretirdi.
    static bool rasterScatterLodSplitEnabled();
    // Instance basina dunya kuresi (cx, cy, cz, r); r < 0 => gizli.
    // Global instance buffer ile AYNI indekslemeyi kullanir.
    std::vector<float> m_rasterInstanceBounds;
    void writeRasterInstanceBound(uint32_t globalSlot, const RasterInstance& ri, bool neverCull);
    void rebuildRasterCullBindings();
    // Builds the thinned LOD1/LOD2 raster meshes of one scatter source mesh
    // (VulkanBackend_ScatterLod.cpp). `indices` is the source's CPU index
    // list when its raster mesh is indexed (flat sources), else null.
    void ensureScatterLodMeshes(const std::string& sourceMeshKey,
                                const InstanceGroup& group,
                                const uint32_t* indices, size_t indexCount);
    // Fills one owner binding's LOD-chain fields (VulkanBackend_ScatterLod.cpp).
    void fillScatterLodBinding(const RasterMeshBuffer& owner, RasterGpuCull::MeshBinding& b) const;

    // ---- hierarchical foliage wind (VulkanBackend_FoliageWind.cpp) ---------
    // One scatter source's raster meshes and their vertex -> plant transforms.
    struct FoliageWindSourceMesh {
        std::string meshKey;
        Matrix4x4 toPlant = Matrix4x4::identity();
        const uint32_t* indices = nullptr;   // CPU index list of an indexed raster mesh
        size_t indexCount = 0;
    };
    // Bakes (or reuses) the source skeleton and writes the records of its
    // owner meshes, their LOD levels and proxy card. Call after the LOD
    // meshes of every mesh in `meshes` exist.
    void bakeFoliageWindSource(const InstanceGroup& group, size_t sourceIndex,
                               const std::vector<FoliageWindSourceMesh>& meshes);
    // Fills windGroup on the bindings and builds the static table (plants,
    // src -> plant, mesh -> records). Called by rebuildRasterCullBindings
    // AFTER it drained; uploads and rebinds the vertex-stage descriptors.
    void buildFoliageWindTables(std::vector<RasterGpuCull::MeshBinding>& bindings);
    void uploadFoliageWindTables();
    // Per-frame wind group table (effective settings of each wind group).
    void updateFoliageWindGroups();
    // Material preview set bindings 30/31. `drained` = caller already waited;
    // `newSet` = the set was just allocated (always written, never drained).
    void ensureFoliageWindDescriptors(bool drained, bool newSet = false);
    struct FoliageWindLodGeometry {
        std::vector<float> positions;
        std::vector<uint32_t> indices;
    };
    struct FoliageWindSkeletonEntry;
    std::unordered_map<std::string, std::shared_ptr<FoliageWindSkeletonEntry>> m_foliageWindSkeletons;
    std::unordered_map<std::string, std::vector<uint32_t>> m_foliageWindRecords;  // raster mesh key
    std::unordered_map<std::string, FoliageWindLodGeometry> m_foliageWindLodGeometry;
    std::vector<FoliageWindSourceStats> m_foliageWindSourceStats;
    std::vector<int> m_foliageWindGroupIds;            // wind group table order
    std::vector<std::pair<int, uint32_t>> m_foliageWindPlantKeys; // plant -> (group, instance)
    std::unordered_map<uint64_t, uint32_t> m_foliageWindPlantOf;  // (group<<32|instance) -> plant
    std::vector<float> m_foliageWindPlantInfo;         // per plant: H, natural Hz, compliance
    std::vector<uint32_t> m_foliageWindStaticWords;
    uint32_t m_foliageWindPlantCount = 0;
    uint32_t m_foliageWindGrassInstances = 0;
    uint32_t m_foliageWindRecordCount = 0;
    uint32_t m_foliageWindHeaderOnlyRecords = 0;
    bool m_foliageWindTablesDirty = false;
    VulkanRT::BufferHandle m_foliageWindDummy;
    VkBuffer m_foliageWindBoundState = VK_NULL_HANDLE;
    VkBuffer m_foliageWindBoundStatic = VK_NULL_HANDLE;
    VkDescriptorSet m_foliageWindBoundSet = VK_NULL_HANDLE;

    // Selection outline internals shared by the raster-mode composite path
    // and the Rendered-mode mask readback. Caller must hold m_mutex.

    // Resolves node names against m_rasterInstances and uploads one matrix
    // per matched instance into selectionInstanceBuffer. The shared uploader
    // drains before changed host writes; call before command recording starts.
    void resolveSelectionOutlineDraws(const std::vector<std::string>& nodeNames,
                                      std::vector<SelectionOutlineDrawItem>& outDraws);
    bool uploadSelectionOutlineMatrices(const std::vector<float>& matrices);
    // Records the R8G8 mask render pass (G = depth-test-off silhouette,
    // R = visible vs the depth already in depthImage) into cmd.
    void recordSelectionOutlineMaskPass(VkCommandBuffer cmd,
                                        const std::vector<SelectionOutlineDrawItem>& draws,
                                        const Matrix4x4& viewProj, int width, int height);
    void invalidateTargetedTransformIndex();
    void rebuildTargetedTransformIndex();

    // Per-mesh local AABB cache (computed once during buildRasterGeometry)
    std::unordered_map<std::string, AABB> m_rasterMeshBBoxes;

    void destroyRasterMesh(RasterMeshBuffer& mesh);
    void destroyAllRasterMeshes();
    void uploadRasterInstanceBuffer(RasterMeshBuffer& mesh);

    // Batched texture upload — reduces N GPU submits to 1 during uploadMaterials
    bool m_inBatchedTextureUpload = false;
    VkCommandBuffer m_batchTextureCmd = VK_NULL_HANDLE;
    std::vector<VulkanRT::BufferHandle> m_batchTextureStagingBuffers;
    void beginBatchedTextureUpload();
    void endBatchedTextureUpload();

    
};

} // namespace Backend

#endif // VULKAN_BACKEND_H
