#include "Backend/VulkanMaterialTextureBinding.h"
#include "Backend/TerrainRasterVulkan.h"
#include "Viewport/RayFusionViewportPasses.h"
#include "../Fauna/Render/FaunaShadow.h"
#include "Backend/VulkanBackend.h"
#include "Backend/VulkanViewportBackend.h"
#include "Viewport/ViewportPipelineCache.h"
#include "Viewport/RasterGpuCull.h"
#include "Viewport/RasterInstanceUpload.h"
#include "Viewport/RasterMaterialVisibility.h"
#include "Viewport/MaterialPreviewVolumeShadow.h"
#include "Viewport/RayFusionSphereImpostor.h"
#include "Viewport/RasterShadowStats.h"
#include "Viewport/BodyCapsuleShadows.h"
#include "Viewport/ShadowDirtyReasons.h"
#include "Viewport/ShadowCasterDirty.h"
#include "FoliageWindSystem.h"
#include "Viewport/LocalShadowInvalidation.h"
#include "Viewport/ScatterShadowPolicy.h"
#include "InstanceManager.h"
#include "LightInfluence.h"
#include "RasterShadowDepthCache.h"
#include "ShadowCascadePolicy.h"
#include "ForestShadow.h"
#include "SunCasterRange.h"
#include "Core/RuntimeFrameStep.h"
#include "PerfProfile.h"
#include "AreaLight.h"
#include "SpotLight.h"
#include "globals.h"
#include "Water/WaterVulkanRenderer.h"
#include "Water/WaterWorld.h"
#include "Atmosphere/VolumetricLightSettings.h"
#include "Viewport/LowPowerGpuPolicy.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <mutex>

namespace RayFusion {
bool playerProbeFieldEnabled();
} // namespace RayFusion

namespace Backend {
namespace {

constexpr uint32_t kMaxLights = static_cast<uint32_t>(::kMaterialPreviewMaxSceneLights);
constexpr uint32_t kShadowRecordCount = kMaxLights + 1u;
constexpr uint32_t kMaxFaces = 6u;

struct alignas(16) ShadowRecordGPU {
    float viewProj[kMaxFaces][16]{};
    float atlasRect[kMaxFaces][4]{};
    uint32_t meta[4]{};
    float params[4]{};
};
static_assert(sizeof(ShadowRecordGPU) == 512u, "Preview shadow GLSL ABI changed");

bool shadowCacheEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("RT_SHADOW_ATLAS_CACHE");
        return !(value && value[0] == '0');
    }();
    return enabled;
}

struct ShadowView {
    Matrix4x4 viewProj;
    uint32_t tile = 0;
    bool perspective = false;
    uint32_t lightStatsIndex = UINT32_MAX;
    bool skipRedraw = false;
    // Light influence (LightInfluence.h): casters outside it cannot shadow
    // anything the light lights, so they are not drawn into this view.
    bool hasInfluence = false;
    AABB influence;
    // No visible pixel needed this light recently: keep the tile as it is,
    // but only if it still holds THIS view (tileViewKeys); a tile never drawn
    // for it is drawn anyway, so a light becoming relevant never samples
    // another light's depth during the readback latency.
    bool skipIfCurrent = false;
    RayFusion::ShadowCascadeCounts* cascade = nullptr;
    unsigned period = 1;
    // Sun cascades: position among the drawn cascades (0 = nearest) and the
    // world size of one tile texel (small-caster cull).
    unsigned ordinal = 0;
    float texelWorld = 0.0f;
    // Identity of what a local face can see (matrix + influence), keying the
    // per-instance scatter subsets (MaterialPreviewShadowResources::scatterFaces).
    uint64_t scatterFaceKey = 0;
};

uint64_t shadowViewKey(const Matrix4x4& viewProj, uint32_t tile);


void matrixToGL(const Matrix4x4& matrix, float out[16]) {
    const Matrix4x4 transposed = matrix.transpose();
    std::memcpy(out, transposed.m, sizeof(float) * 16u);
}

// Clip planes of a shadow view, taken from the rows of its view-projection
// (clip = M * p, column vectors). The near plane is left out on purpose: a
// caster between the light and the near plane is rare, and dropping the test
// keeps the reject strictly conservative. A box is rejected only when it lies
// entirely outside one plane, so a kept box may still draw nothing.
struct ShadowFrustum {
    float planes[5][4];
    explicit ShadowFrustum(const Matrix4x4& m) {
        for (int c = 0; c < 4; ++c) {
            planes[0][c] = m.m[3][c] + m.m[0][c];
            planes[1][c] = m.m[3][c] - m.m[0][c];
            planes[2][c] = m.m[3][c] + m.m[1][c];
            planes[3][c] = m.m[3][c] - m.m[1][c];
            planes[4][c] = m.m[3][c] - m.m[2][c];
        }
    }
    bool rejects(const AABB& box) const {
        for (const auto& p : planes) {
            const float x = p[0] >= 0.0f ? box.max.x : box.min.x;
            const float y = p[1] >= 0.0f ? box.max.y : box.min.y;
            const float z = p[2] >= 0.0f ? box.max.z : box.min.z;
            if (p[0] * x + p[1] * y + p[2] * z + p[3] < 0.0f) return true;
        }
        return false;
    }
};

// Same mixer as the RayFusion scene AS gate (RayFusionSceneAS.cpp::hashMix).
// It must stay byte-identical: both gates share RasterMeshBuffer::matIdsHash.
uint64_t shadowHashMix(uint64_t seed, const void* data, size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    size_t offset = 0;
    for (; offset + 8 <= size; offset += 8) {
        uint64_t word;
        std::memcpy(&word, bytes + offset, sizeof(word));
        seed = (seed ^ word) * 1099511628211ull;
        seed ^= seed >> 29;
    }
    if (offset < size) {
        uint64_t tail = 0;
        std::memcpy(&tail, bytes + offset, size - offset);
        seed = (seed ^ tail ^ (size - offset)) * 1099511628211ull;
        seed ^= seed >> 29;
    }
    return seed;
}
uint64_t shadowHashMix(uint64_t seed, uint64_t value) {
    return shadowHashMix(seed, &value, sizeof(value));
}
uint64_t shadowViewKey(const Matrix4x4& viewProj, uint32_t tile) {
    uint64_t key = shadowHashMix(0x9e3779b97f4a7c15ull, &viewProj, sizeof(viewProj));
    key = shadowHashMix(key, uint64_t(tile));
    return key == 0ull ? 1ull : key;
}

// False when the last recordMaterialPreviewShadowPass reused the cached atlas
// (or drew nothing). Read by the frame recorder so viewport.frame_timings
// reports shadow_atlas frames_ran as frames that actually rasterised it.
bool g_shadowAtlasDrawnLastRecord = false;

Vec3 safeDirection(const Vec3& value, const Vec3& fallback) {
    return value.length() > 1e-5f ? value.normalize() : fallback;
}

Matrix4x4 makeView(const Vec3& eye, const Vec3& center, Vec3 up) {
    Vec3 forward = safeDirection(center - eye, Vec3(0.0f, 0.0f, -1.0f));
    up = safeDirection(up, Vec3(0.0f, 1.0f, 0.0f));
    if (std::abs(Vec3::dot(forward, up)) > 0.98f)
        up = Vec3(0.0f, 0.0f, 1.0f);
    Vec3 side = Vec3::cross(forward, up).normalize();
    if (side.length() < 1e-5f) side = Vec3(1.0f, 0.0f, 0.0f);
    Vec3 cameraUp = Vec3::cross(side, forward);
    return Matrix4x4(
        side.x, side.y, side.z, -Vec3::dot(side, eye),
        cameraUp.x, cameraUp.y, cameraUp.z, -Vec3::dot(cameraUp, eye),
        -forward.x, -forward.y, -forward.z, Vec3::dot(forward, eye),
        0.0f, 0.0f, 0.0f, 1.0f);
}

Matrix4x4 makePerspective(float fovDegrees, float aspect, float nearZ, float farZ) {
    const float f = 1.0f / std::tan(fovDegrees * 0.5f * 3.14159265358979f / 180.0f);
    Matrix4x4 p = Matrix4x4::zero();
    p.m[0][0] = f / aspect;
    p.m[1][1] = -f;
    p.m[2][2] = farZ / (nearZ - farZ);
    p.m[2][3] = (farZ * nearZ) / (nearZ - farZ);
    p.m[3][2] = -1.0f;
    return p;
}

Matrix4x4 makeOrtho(float halfX, float halfY, float nearZ, float farZ) {
    Matrix4x4 p = Matrix4x4::zero();
    p.m[0][0] = 1.0f / halfX;
    p.m[1][1] = -1.0f / halfY;
    p.m[2][2] = 1.0f / (nearZ - farZ);
    p.m[2][3] = nearZ / (nearZ - farZ);
    p.m[3][3] = 1.0f;
    return p;
}

std::vector<uint32_t> loadSpv(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return {};
    const std::streamsize bytes = file.tellg();
    if (bytes <= 0 || (bytes % 4) != 0) return {};
    file.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4u);
    if (!file.read(reinterpret_cast<char*>(words.data()), bytes)) return {};
    return words;
}

VkShaderModule makeModule(VkDevice device, const std::vector<uint32_t>& words) {
    if (words.empty()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = words.size() * sizeof(uint32_t);
    ci.pCode = words.data();
    VkShaderModule module = VK_NULL_HANDLE;
    return vkCreateShaderModule(device, &ci, nullptr, &module) == VK_SUCCESS
        ? module : VK_NULL_HANDLE;
}

template<class Materials>
bool shadowMeshNeedsAlphaTest(bool hasMatIdBuffer,
                              const RasterMaterialUsage& usage,
                              const std::vector<uint32_t>& stream,
                              uint32_t vertexCount,
                              const Materials& materials,
                              uint32_t boundCount,
                              const RasterMaterialPrograms& programs,
                              bool externalMaterials) {
    if (!hasMatIdBuffer) return false;
    if (!rasterMeshHasExactCoverage(usage, stream, vertexCount,
                                    materials, boundCount, programs, externalMaterials)) {
        return true;
    }
    // rasterMeshHasExactCoverage allows MATERIAL_FLAGS_PREVIEW_CUTOUT because
    // the camera depth prepass runs alpha-test discard; opaquePipeline has no
    // fragment shader, so cutout materials with opacity maps or opacity < 1
    // must remain on alphaPipeline for bit-identical shadows.
    for (uint32_t encoded : usage.ids(stream)) {
        if ((encoded & 0x80000000u) != 0u) continue;
        const uint32_t id = (std::min)(encoded & 0x7fffffffu, boundCount - 1u);
        const auto& m = materials[id];
        if (m.opacity_tex != 0u || !(m.opacity >= 0.999f)) {
            return true;
        }
    }
    return false;
}

// ── Dirty-reason instrumentation (Viewport/ShadowDirtyReasons.h) ───────────
struct ShadowTileParts {
    bool valid = false;
    uint64_t view = 0, base = 0, casterSet = 0, casterContent = 0, camera = 0, scatter = 0, spheres = 0;
};
std::vector<ShadowTileParts> g_shadowTileParts;
RayFusion::ShadowDirtyReasonStats g_shadowDirtyStats;
std::unordered_map<std::string, uint64_t> g_shadowChangedCasterCounts;
std::unordered_map<const void*, uint64_t> g_shadowLastCasterContent;
std::unordered_map<const void*, uint64_t> g_shadowLastCasterLocal;
// Per light (GPU light index): casters whose local-face content change coincided
// with a redraw of one of that light's faces. Cumulative; reported as
// shadow_lights[].invalidated_by.
std::unordered_map<uint32_t, std::unordered_map<std::string, uint64_t>> g_shadowLightInvalidatedBy;
// Per light (GPU light index): scatter instances in its local faces' per-instance
// subsets, as of the last frame its faces were evaluated. Reported as
// shadow_lights[].scatter_instances.
std::unordered_map<uint32_t, uint64_t> g_shadowLightScatterInstances;
uint64_t g_shadowLastMaterialsHash = 0;
uint64_t g_shadowLastGeometryGeneration = 0;
uint64_t g_shadowLastDescSet = 0;
bool g_shadowLastBaseValid = false;

// Engine-wide sun cascade knobs (RayFusion::shadowCascadeTuning).
RayFusion::ShadowCascadeTuning g_shadowCascadeTuning;

void countShadowDirtyReasons(RayFusion::ShadowDirtyReasonCounts& c, const ShadowTileParts& before,
                             const ShadowTileParts& now) {
    ++c.dirtyViews;
    if (!before.valid) {
        ++c.fresh;
        return;
    }
    bool any = false;
    if (before.view != now.view) { ++c.viewMatrix; any = true; }
    if (before.base != now.base) { ++c.base; any = true; }
    if (before.casterSet != now.casterSet) { ++c.casterSet; any = true; }
    if (before.casterContent != now.casterContent) { ++c.casterContent; any = true; }
    if (before.camera != now.camera) { ++c.cameraDependent; any = true; }
    if (before.scatter != now.scatter) { ++c.scatterCull; any = true; }
    if (before.spheres != now.spheres) { ++c.spheres; any = true; }
    if (!any) ++c.none;
}

} // namespace

// Declared by hand in VulkanViewportBackend.cpp: adding it to VulkanBackend.h
// would rebuild every translation unit for one instrumentation bit.
bool materialPreviewShadowAtlasDrawnLastRecord() {
    return g_shadowAtlasDrawnLastRecord;
}

void VulkanBackendAdapter::updateMaterialPreviewProgramBinding() {
    if (!m_device) return;
    const VkDescriptorSet set = m_interactiveViewport.materialPreviewDescSet;
    if (set == VK_NULL_HANDLE) return;

    if (!m_device->m_matProgramBuffer.buffer) {
        const uint32_t emptyProgram = 0u;
        m_device->updateMatProgramBuffer(&emptyProgram, sizeof(emptyProgram));
    }
    if (!m_device->m_matProgramBuffer.buffer) return;

    VkDescriptorBufferInfo info{};
    info.buffer = m_device->m_matProgramBuffer.buffer;
    info.offset = 0;
    info.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.dstBinding = 16;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &info;
    vkUpdateDescriptorSets(m_device->getDevice(), 1, &write, 0, nullptr);
}

class MaterialPreviewShadowResources {
public:
    VulkanRT::ImageHandle atlas;
    VkSampler sampler = VK_NULL_HANDLE;
    VulkanRT::ImageHandle fallbackAtlas;
    VkSampler fallbackSampler = VK_NULL_HANDLE;
    VulkanRT::BufferHandle records;
    VkRenderPass renderPass = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    VkPipeline opaquePipeline = VK_NULL_HANDLE;
    VkPipeline alphaPipeline = VK_NULL_HANDLE;
    VkPipeline skyPipeline = VK_NULL_HANDLE;
    VkDescriptorSet boundSet = VK_NULL_HANDLE;
    VkImageView boundWorldView = VK_NULL_HANDLE;
    std::array<VkImageView, 3> boundLutViews{};
    VkImageLayout atlasLayout = VK_IMAGE_LAYOUT_GENERAL;
    std::array<ShadowRecordGPU, kShadowRecordCount> cpuRecords{};
    // ★ Boyut SceneGlobals ile ayni olmali (bkz. static_assert). Kucuk
    //   kalirsa memcmp degisimi goremez ve post ayarlari GPU'ya HIC gitmez.
    std::array<unsigned char, 144> lastGlobals{};
    bool globalsValid = false;
    std::vector<ShadowView> views;
    uint32_t atlasSize = 4096u;
    uint32_t frameTileSize = 512u;
    uint32_t frameTilesPerRow = 8u;
    uint32_t frameTileCapacity = 64u;
    uint32_t frameLightBudget = 8u;
    uint32_t shadowedLights = 0;
    bool ready = false;
    std::string shaderDir;
    Fauna::Render::FaunaShadow fauna;
    std::unique_ptr<MaterialPreviewVolumeShadow> volumeShadow;
    bool volumeShadowFailed = false;
    VkDeviceSize recordsCapacity = 0;
    uint32_t deepSide = 0, deepLayers = 0, deepSteps = 0;
    bool deepEnabled = false;
    // What each atlas tile currently holds (0 = nothing drawn); see the cache
    // gate in recordMaterialPreviewShadowPass.
    std::vector<uint64_t> tileSignatures;
    // Which view (shadowViewKey) each tile last received a real draw for.
    std::vector<uint64_t> tileViewKeys;
    RasterShadowDepthCache staticDepth;
    ShadowCascadePolicy cascadePolicy;
    struct Motion {
        uint64_t lastHash = 0;
        uint32_t movingFrames = 0;
    };
    std::unordered_map<std::string, Motion> motion;
    struct MeshShadowCacheEntry {
        uint64_t instanceHash = 0;
        // Largest instance bounding-box diagonal (world units); 0 = unknown.
        // Sun cascades skip the mesh where even this spans < N texels.
        float maxInstanceDiagonal = 0.0f;
        // Instance content as LOCAL-light faces see it: each instance is hashed
        // by its LocalShadowInvalidation policy (see Viewport/LocalShadowInvalidation.h).
        uint64_t localHash = 0;
        AABB bounds;
        bool boundsValid = false;
    };
    std::unordered_map<std::string, MeshShadowCacheEntry> meshShadowCache;
    bool meshShadowCacheValid = false;
    // The cache was last rebuilt without local (perspective) faces, so its
    // local hashes and the scatter envelopes were not refreshed. Forces a
    // rebuild on the first frame that has a local face again.
    bool meshShadowCacheLocalStale = false;

    // Light-space center each sun cascade currently uses (stable cascades,
    // ShadowCascadeTuning::recenter_fraction). Key: gpu light index * 4 + profile.
    struct CascadeAnchor {
        Vec3 center;
        Vec3 toLight;
        float radius = 0.0f;
        uint32_t tileSize = 0;
    };
    std::unordered_map<uint32_t, CascadeAnchor> cascadeAnchors;

    // ── Per-instance scatter culling for LOCAL (perspective) faces ──────────
    // A scatter group's instances can span the whole terrain, so one union box
    // never rejects it, and its camera-culled draw list made every local face
    // that touched it follow the camera. Local faces instead draw only the
    // instances whose sway envelope can reach the face, straight from the
    // global instance buffer (slot = firstInstance + i), which is
    // camera-independent.
    //
    // Envelope: each instance's worldBBox padded by half its own diagonal,
    // taken when the instance was last (re)placed. Wind sways a plant around
    // its anchor and stays inside it; only an instance leaving its envelope,
    // a visibility flip or a different instance set bumps `generation`, and
    // only then are the face subsets rebuilt (O(instances), never per frame).
    struct ScatterEnvelope {
        std::vector<uint32_t> indices;      // mesh.instanceIndices at the last build
        std::vector<AABB> boxes;            // padded; inverted (min > max) = not drawable
        std::vector<uint64_t> localHashes;  // per-instance policy-aware local content
        AABB unionBox;                      // of the drawable boxes
        bool unionValid = false;
        uint32_t firstInstance = 0;
        uint64_t generation = 0;            // globally unique, see scatterEnvelopeSerial
        // What the last bump changed: subsets at prevGeneration whose face
        // misses changedRegion carry over without a rebuild. Invalid after a
        // structural change (new instance set): every subset rebuilds.
        uint64_t prevGeneration = 0;
        AABB changedRegion;
        bool changedRegionValid = false;
        uint64_t localVersion = 0;          // bumps when any localHashes entry changed
        uint64_t keyHash = 0;               // hash of the mesh key
        bool usable = false;                // false: the mesh keeps the camera-culled path
        bool seen = false;
    };
    std::unordered_map<std::string, ScatterEnvelope> scatterEnvelopes;
    uint64_t scatterEnvelopeSerial = 0;

    struct ScatterRun {
        uint32_t first = 0; // global instance slot
        uint32_t count = 0;
    };
    // One scatter mesh as seen by one local face.
    struct ScatterFaceSubset {
        uint64_t envelopeGeneration = 0;
        std::vector<uint32_t> positions;    // ascending indices into the mesh's instance list
        std::vector<ScatterRun> runs;
        uint64_t hash = 0;
        uint64_t hashLocalVersion = 0;
        bool hashValid = false;
        uint64_t changedFrame = 0;          // frame the subset content last changed
        uint64_t lastUsedFrame = 0;
    };
    std::unordered_map<uint64_t, ScatterFaceSubset> scatterFaces;
    ForestShadow::RangeCache<ShadowCascadePolicy::Ranges> cascadeRanges;
    RasterShadowFrameStats lastFrameStats;
    uint64_t cachedMaterialsHash = 0;
    bool cachedMaterialsHashValid = false;
    size_t cachedMaterialsCount = 0;
    uint32_t cachedBoundMatCount = 0;
    uint32_t cachedTexArrayLen = 0;
    VkDescriptorSet cachedDescSet = VK_NULL_HANDLE;
    uint64_t cachedAccumulationEpoch = 0;
};

bool VulkanBackendAdapter::ensureMaterialPreviewShadowResources(const std::string& shaderDir) {
    if (!m_device || !m_device->isInitialized() ||
        m_interactiveViewport.materialPreviewPipelineLayout == VK_NULL_HANDLE)
        return false;
    if (m_materialPreviewShadows && m_materialPreviewShadows->ready) return true;

    // Fail before allocating the 4096^2 atlas when a packaged build has stale
    // shader outputs. The viewport can remain usable without repeatedly
    // allocating and destroying a large depth image on every resource check.
    const auto opaqueWords = loadSpv(shaderDir + "/material_preview_shadow_opaque.spv");
    const auto alphaVertWords = loadSpv(shaderDir + "/material_preview_shadow.spv");
    const auto alphaFragWords = loadSpv(shaderDir + Backend::MaterialTextureBinding::shaderName(*m_device, "/material_preview_shadow_frag.spv"));
    const auto skyVertWords = loadSpv(shaderDir + "/material_preview_sky_vert.spv");
    const auto skyFragWords = loadSpv(shaderDir + "/material_preview_sky.spv");
    if (opaqueWords.empty() || alphaVertWords.empty() || alphaFragWords.empty() ||
        skyVertWords.empty() || skyFragWords.empty()) {
        if (!m_materialPreviewShadows)
            m_materialPreviewShadows = std::make_shared<MaterialPreviewShadowResources>();
        static bool warnedMissingShaders = false;
        if (!warnedMissingShaders) {
            SCENE_LOG_WARN(
                "[MaterialPreview] Shadow/sky shaders are missing; Scene lighting "
                "continues without the shadow atlas or world background until "
                "shader outputs are rebuilt.");
            warnedMissingShaders = true;
        }
        return false;
    }

    destroyMaterialPreviewShadowResources();
    auto state = std::make_shared<MaterialPreviewShadowResources>();
    uint32_t resolvedAtlasSize = 4096u;
#ifdef __ANDROID__
    // 2048x2048 D32_SFLOAT = 16 MB (vs 64 MB at 4096): fits 64x 256px or 16x 512px
    // tiles while slashing unified RAM and improving Mali L2 cache hit rate.
    resolvedAtlasSize = 2048u;
#else
    VkPhysicalDeviceProperties gpuProps{};
    vkGetPhysicalDeviceProperties(m_device->getPhysicalDevice(), &gpuProps);
    if (gpuProps.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
        AppRuntime::currentQualityTier() == AppRuntime::RuntimeQualityTier::MobileLowPower) {
        resolvedAtlasSize = 2048u;
    }
#endif
    state->atlasSize = resolvedAtlasSize;
    VkDevice device = m_device->getDevice();
    bool splitDepth = shadowCacheEnabled() &&
        RasterShadowDepthCache::supported(m_device->getPhysicalDevice(), state->atlasSize);
    constexpr VkImageUsageFlags atlasUsage =
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (splitDepth) {
        state->atlas = m_device->createImage2D(
            state->atlasSize, state->atlasSize, VK_FORMAT_D32_SFLOAT,
            atlasUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT);
    }
    if (!state->atlas.image) {
        splitDepth = false;
        state->atlas = m_device->createImage2D(
            state->atlasSize, state->atlasSize, VK_FORMAT_D32_SFLOAT, atlasUsage,
            VK_IMAGE_ASPECT_DEPTH_BIT);
    }
    if (!state->atlas.image) return false;

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    sci.compareEnable = VK_TRUE;
    sci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    sci.maxLod = 0.0f;
    if (vkCreateSampler(device, &sci, nullptr, &state->sampler) != VK_SUCCESS) {
        m_device->destroyImage(state->atlas);
        return false;
    }

    VulkanRT::BufferCreateInfo bci{};
    bci.size = sizeof(state->cpuRecords) + 16u;
    bci.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST;
    bci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    state->records = m_device->createBuffer(bci);
    state->recordsCapacity = bci.size;
    state->shaderDir = shaderDir;
    if (!state->records.buffer) {
        vkDestroySampler(device, state->sampler, nullptr);
        m_device->destroyImage(state->atlas);
        return false;
    }

    VkAttachmentDescription attachment{};
    attachment.format = VK_FORMAT_D32_SFLOAT;
    attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    // CLEAR with initialLayout = DEPTH_STENCIL_ATTACHMENT_OPTIMAL and a tight
    // per-tile renderArea: clears only the dirty tile while preserving all
    // untouched tiles outside renderArea without a full-atlas LOAD/STORE.
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachment.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    attachment.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference depthRef{0u, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.pDepthStencilAttachment = &depthRef;
    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &attachment;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    if (vkCreateRenderPass(device, &rpci, nullptr, &state->renderPass) != VK_SUCCESS) {
        m_materialPreviewShadows = state;
        destroyMaterialPreviewShadowResources();
        return false;
    }
    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = state->renderPass;
    fbci.attachmentCount = 1;
    fbci.pAttachments = &state->atlas.view;
    fbci.width = state->atlasSize;
    fbci.height = state->atlasSize;
    fbci.layers = 1;
    if (vkCreateFramebuffer(device, &fbci, nullptr, &state->framebuffer) != VK_SUCCESS) {
        m_materialPreviewShadows = state;
        destroyMaterialPreviewShadowResources();
        return false;
    }

    VkShaderModule opaqueVert = makeModule(device, opaqueWords);
    VkShaderModule alphaVert = makeModule(device, alphaVertWords);
    VkShaderModule alphaFrag = makeModule(device, alphaFragWords);
    VkShaderModule skyVert = makeModule(device, skyVertWords);
    VkShaderModule skyFrag = makeModule(device, skyFragWords);

    auto createPipeline = [&](bool alpha, VkPipeline& output) -> bool {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = alpha ? alphaVert : opaqueVert;
        stages[0].pName = "main";
        uint32_t stageCount = 1;
        if (alpha) {
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = alphaFrag;
            stages[1].pName = "main";
            stageCount = 2;
        }
        if (!stages[0].module || (alpha && !stages[1].module)) return false;

        VkVertexInputBindingDescription bindings[4]{};
        bindings[0] = {0u, sizeof(float) * 3u, VK_VERTEX_INPUT_RATE_VERTEX};
        bindings[1] = {2u, sizeof(uint32_t), VK_VERTEX_INPUT_RATE_VERTEX};
        bindings[2] = {3u, sizeof(float) * 16u, VK_VERTEX_INPUT_RATE_INSTANCE};
        bindings[3] = {4u, sizeof(float) * 2u, VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription attrs[7]{};
        attrs[0] = {0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, 0u};
        attrs[1] = {2u, 2u, VK_FORMAT_R32_UINT, 0u};
        attrs[2] = {3u, 3u, VK_FORMAT_R32G32B32A32_SFLOAT, sizeof(float) * 0u};
        attrs[3] = {4u, 3u, VK_FORMAT_R32G32B32A32_SFLOAT, sizeof(float) * 4u};
        attrs[4] = {5u, 3u, VK_FORMAT_R32G32B32A32_SFLOAT, sizeof(float) * 8u};
        attrs[5] = {6u, 3u, VK_FORMAT_R32G32B32A32_SFLOAT, sizeof(float) * 12u};
        attrs[6] = {7u, 4u, VK_FORMAT_R32G32_SFLOAT, 0u};
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = alpha ? 4u : 2u;
        vi.pVertexBindingDescriptions = bindings;
        if (!alpha) {
            // Opaque uses sparse bindings 0 and 3; build a compact description.
            bindings[1] = bindings[2];
            attrs[1] = attrs[2]; attrs[2] = attrs[3]; attrs[3] = attrs[4]; attrs[4] = attrs[5];
            vi.vertexAttributeDescriptionCount = 5u;
        } else {
            vi.vertexAttributeDescriptionCount = 7u;
        }
        vi.pVertexAttributeDescriptions = attrs;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1; vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.depthBiasEnable = VK_TRUE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_TRUE; ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        VkDynamicState dynStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                      VK_DYNAMIC_STATE_DEPTH_BIAS};
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 3; dyn.pDynamicStates = dynStates;
        VkGraphicsPipelineCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pci.stageCount = stageCount; pci.pStages = stages;
        pci.pVertexInputState = &vi; pci.pInputAssemblyState = &ia;
        pci.pViewportState = &vp; pci.pRasterizationState = &rs;
        pci.pMultisampleState = &ms; pci.pDepthStencilState = &ds;
        pci.pColorBlendState = &cb; pci.pDynamicState = &dyn;
        pci.layout = m_interactiveViewport.materialPreviewPipelineLayout;
        pci.renderPass = state->renderPass;
        const bool ok = vkCreateGraphicsPipelines(
            device, Backend::currentViewportPipelineCache(device), 1, &pci, nullptr, &output) == VK_SUCCESS;
        if (ok) Backend::markViewportPipelineCacheDirty(device);
        return ok;
    };

    const bool pipelinesOk = createPipeline(false, state->opaquePipeline) &&
                             createPipeline(true, state->alphaPipeline);

    auto createSkyPipeline = [&]() -> bool {
        if (!skyVert || !skyFrag || m_interactiveViewport.renderPass == VK_NULL_HANDLE)
            return false;
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = skyVert;
        stages[0].pName = "main";
        stages[1] = stages[0];
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = skyFrag;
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
        // Draw sky after opaque geometry at far depth (z = 1.0 in material_preview_sky_vert.vert)
        // so hardware Early-Z skips pixels already covered by opaque surfaces.
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        VkPipelineColorBlendAttachmentState attachmentBlend{};
        attachmentBlend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
            VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        // ★★★ HDR gecisi artik UC renk eklentisi tasiyor (1-2 = RayFusion
        //   reflection G-buffer) ve blend eklenti SAYISI gecisle uyusmak
        //   zorunda. Gokyuzu G-buffer'a YAZMAZ: yansiyacak bir yuzey degil,
        //   yansimanin kendisinin fallback'i.
        const bool rfHdrPass = m_interactiveViewport.hdrRenderPass != VK_NULL_HANDLE;
        VkPipelineColorBlendAttachmentState skyAttachments[4]{};
        skyAttachments[0] = attachmentBlend;
        skyAttachments[1].colorWriteMask = 0;
        skyAttachments[1].blendEnable = VK_FALSE;
        skyAttachments[2].colorWriteMask = 0;
        skyAttachments[2].blendEnable = VK_FALSE;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = rfHdrPass ? 4u : 1u;
        cb.pAttachments = skyAttachments;
        VkDynamicState dynStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 2;
        dyn.pDynamicStates = dynStates;
        VkGraphicsPipelineCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pci.stageCount = 2;
        pci.pStages = stages;
        pci.pVertexInputState = &vi;
        pci.pInputAssemblyState = &ia;
        pci.pViewportState = &vp;
        pci.pRasterizationState = &rs;
        pci.pMultisampleState = &ms;
        pci.pDepthStencilState = &ds;
        pci.pColorBlendState = &cb;
        pci.pDynamicState = &dyn;
        pci.layout = m_interactiveViewport.materialPreviewPipelineLayout;
        // ★ Gokyuzu scene-referred: HDR gecisi.
        // ★★ HDR gecisi yoksa LDR'ye baglanir (bkz. SdfSurface/Volume).
        pci.renderPass = m_interactiveViewport.hdrRenderPass != VK_NULL_HANDLE
                       ? m_interactiveViewport.hdrRenderPass
                       : m_interactiveViewport.renderPass;
        const bool ok = vkCreateGraphicsPipelines(
            device, Backend::currentViewportPipelineCache(device), 1, &pci, nullptr,
            &state->skyPipeline) == VK_SUCCESS;
        if (ok) Backend::markViewportPipelineCacheDirty(device);
        return ok;
    };
    const bool skyPipelineOk = pipelinesOk && createSkyPipeline();
    if (opaqueVert) vkDestroyShaderModule(device, opaqueVert, nullptr);
    if (alphaVert) vkDestroyShaderModule(device, alphaVert, nullptr);
    if (alphaFrag) vkDestroyShaderModule(device, alphaFrag, nullptr);
    if (skyVert) vkDestroyShaderModule(device, skyVert, nullptr);
    if (skyFrag) vkDestroyShaderModule(device, skyFrag, nullptr);
    if (!skyPipelineOk) {
        m_materialPreviewShadows = state;
        destroyMaterialPreviewShadowResources();
        return false;
    }

    if (splitDepth) {
        state->staticDepth.create(*m_device, rpci, state->atlasSize);
    }
    state->ready = true;
    m_materialPreviewShadows = std::move(state);
    return true;
}

void VulkanBackendAdapter::destroyMaterialPreviewShadowResources() {
    if (!m_materialPreviewShadows || !m_device) {
        m_materialPreviewShadows.reset();
        return;
    }
    VkDevice device = m_device->getDevice();
    auto& s = *m_materialPreviewShadows;
    s.fauna.release(device);
    if (s.opaquePipeline) vkDestroyPipeline(device, s.opaquePipeline, nullptr);
    if (s.alphaPipeline) vkDestroyPipeline(device, s.alphaPipeline, nullptr);
    if (s.skyPipeline) vkDestroyPipeline(device, s.skyPipeline, nullptr);
    if (s.framebuffer) vkDestroyFramebuffer(device, s.framebuffer, nullptr);
    s.staticDepth.destroy(*m_device);
    if (s.renderPass) vkDestroyRenderPass(device, s.renderPass, nullptr);
    if (s.records.buffer) m_device->destroyBuffer(s.records);
    if (s.fallbackSampler) vkDestroySampler(device, s.fallbackSampler, nullptr);
    if (s.fallbackAtlas.image) m_device->destroyImage(s.fallbackAtlas);
    if (s.sampler) vkDestroySampler(device, s.sampler, nullptr);
    if (s.atlas.image) m_device->destroyImage(s.atlas);
    m_materialPreviewShadows.reset();
}

void VulkanBackendAdapter::materialPreviewShadowAtlasState(
        bool& active, uint32_t& shadowedLights) const {
    auto state = m_materialPreviewShadows;
    // "No views" is the state the RT shadow handoff produces, and it is NOT the
    // same as "no atlas resources". Both report active=false here because for a
    // timing question they mean the same thing -- the atlas pass drew nothing.
    active = state && state->ready && !state->views.empty();
    shadowedLights = state ? state->shadowedLights : 0u;
}

bool VulkanBackendAdapter::waterSunCascades(uint32_t gpuLightIndex,
                                            Water::WaterSkyLighting& out) const {
    const auto state = m_materialPreviewShadows;
    if (!state || !state->ready || !state->atlas.view || !state->sampler ||
        gpuLightIndex >= kMaxLights ||
        state->atlasLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        out.sunShadowSource = "no_atlas";
        return false;
    }
    const ShadowRecordGPU& record = state->cpuRecords[gpuLightIndex];
    if (record.meta[0] == 0u || record.meta[1] != 1u || record.meta[2] == 0u) {
        out.sunShadowSource = "no_cascades"; // casts none, or over the tile budget
        return false;
    }
    out.sunShadowAtlas = state->atlas.view;
    out.sunShadowSampler = state->sampler;
    out.sunCascadeCount = (std::min)(record.meta[2], Water::WaterSkyLighting::kMaxSunCascades);
    for (uint32_t k = 0; k < out.sunCascadeCount; ++k) {
        std::memcpy(out.sunCascadeViewProj[k], record.viewProj[k], sizeof(out.sunCascadeViewProj[k]));
        std::memcpy(out.sunCascadeRect[k], record.atlasRect[k], sizeof(out.sunCascadeRect[k]));
    }
    out.sunShadowBias = record.params[0];
    out.sunShadowNormalOffset = record.params[1];
    out.sunShadowTexel = record.params[2];
    out.sunShadowSource = "atlas";
    return true;
}

const RasterShadowFrameStats& VulkanBackendAdapter::materialPreviewShadowStats() const {
    static const RasterShadowFrameStats kEmptyStats{};
    return m_materialPreviewShadows ? m_materialPreviewShadows->lastFrameStats : kEmptyStats;
}

void VulkanBackendAdapter::prepareMaterialPreviewShadowFrame(bool currentFrustum) {
    // BEFORE every early return. This counter is read by viewport.rt_shadow as
    // "cascade views the ray pass took over THIS frame"; a stale value left
    // behind by a frame that never reached the light loop would report a
    // handoff that did not happen -- the instrument lying about the very thing
    // it was added to prove.
    m_rtShadowCascadesReplaced = 0;
    auto state = m_materialPreviewShadows;
    if (!state || !state->ready) return;
    state->views.clear();
    state->shadowedLights = 0;
    state->cpuRecords = {};
    state->deepEnabled = false;
    state->lastFrameStats = {};
    if (m_viewportMode != ViewportMode::MaterialPreview ||
        ::render_settings.material_preview_lighting_preset != MaterialPreviewLightingPreset::Scene) {
        return;
    }

    // The CPU snapshot is copied with vkCmdUpdateBuffer in the same command
    // buffer that renders the atlas. This preserves frame-ring concurrency:
    // camera motion never overwrites storage read by an older in-flight frame.
    const float cameraDistance = (m_camera.origin - m_camera.lookAt).length();
    const float cascadeRadius = std::clamp(cameraDistance * 2.0f, 10.0f, 250.0f);
    const Vec3 cascadeCenter = m_camera.lookAt;
    uint32_t nextTile = 0;
    uint32_t gpuLightIndex = 0;
    state->frameTileSize = static_cast<uint32_t>(rasterShadowTileSize(
        ::render_settings.raster_viewport_quality_preset));
    state->frameTilesPerRow = state->atlasSize / state->frameTileSize;
    state->frameTileCapacity = state->frameTilesPerRow * state->frameTilesPerRow;
    state->frameLightBudget = static_cast<uint32_t>(rasterShadowLightBudget(
        ::render_settings.raster_viewport_quality_preset));
    const uint32_t requestedDirectionalCascades = static_cast<uint32_t>(
        rasterDirectionalShadowCascades(
            ::render_settings.raster_viewport_quality_preset));

    // ★★★★★ CASCADE HANDOFF. The ray pass shadows exactly one directional light
    //   (or the world sun) at full screen resolution, so drawing that light's
    //   cascades as well is the whole scene rasterised again for a result
    //   nothing reads. In a foliage scene those draws ARE the shadow cost: every
    //   leaf card runs the alpha pipeline -- an opacity texture fetch and a
    //   discard -- once per cascade.
    //
    //   ★★★ Two things make standing down safe, and both are conditions, not
    //   hopes:
    //
    //   1. WHO ELSE READS THE ATLAS. rtScreenShadow() lives only in the raster
    //      MESH consumer. material_preview_sdf_surface.frag and
    //      material_preview_volume.frag call rtPreviewShadow() with no screen
    //      mask at all, and the deep (volume transmittance) atlas is written per
    //      shadow VIEW. All three exist only when there are volumes, so a single
    //      volumeCount test covers them. With volumes present the cascades stay
    //      and nothing is saved -- that is the honest answer, not a workaround.
    //
    //   2. WHETHER THE RAY PASS ACTUALLY RAN. Not whether it is expected to:
    //      m_rtShadowCoveredLastFrame is last frame's MEASURED outcome. The
    //      scene AS is built one call after this one (see the boundSet reseat
    //      below, which forces this order), so this frame's readiness is not
    //      knowable here. Standing down on a measured success makes the miss
    //      self-correcting and one frame long.
    //
    //   ★★ What is GIVEN UP, deliberately: fragments rtScreenShadow declines --
    //   impostors, transparent replay, and any fragment whose depth does not
    //   match the prepass -- lose this light's shadow instead of falling back to
    //   the atlas. That is the trade this switch IS; if it shows, the answer is
    //   to move those fragments onto rays, not to bring the cascades back.
    // ★★★★ Bir isik degil bir KUME. Dunya gunesi ile ona SENKRONLANMIS bir
    //   directional sahne isigi ayni fiziksel gunestir; raster ikisi icin de
    //   ayri cascade cizerdi, oysa tek ekran maskesi ikisini de karsiliyor.
    //   Kapsam kararini burada TEKRAR URETMIYORUZ: ray pass'in kullandigi ayni
    //   yordam, ayni kare. Iki yerde ayri yazilmis bir kural, bu dosyada zaten
    //   bir kez "bir isik iki kez golgelendi / hic golgelenmedi" olarak geri
    //   dondu.
    //
    // Water V4 (W2b) is one more atlas reader: its surface is not in the ray
    // pass's prepass depth, so the screen mask holds the bed's shadow, not the
    // surface's. With water in the scene the cascades stay.
    bool waterReadsSunCascades = false;
    for (const Water::WaterBody& body : Water::WaterWorld::global().bodies()) {
        waterReadsSunCascades |= body.enabled && body.kind != Water::WaterBodyKind::Volume;
    }
    // The light volume samples the sun between the camera and the surface, where
    // the screen mask knows nothing. Without the cascades its dust and fog are lit
    // straight through the trees and the shafts disappear.
    const auto& lightVolume = atmosphere::volumetricLight();
    const bool lightVolumeReadsSunCascades =
        lightVolume.enabled &&
        m_cachedWorld.mode == WORLD_MODE_NISHITA &&
        !LowPowerGpuPolicy::instance().isCompatActive();
    RtShadowCoverage rayCoverage{};
    bool rayOwnsLight = false;
    {
        std::string reason;
        rayOwnsLight = m_rtShadowCoveredLastFrame && m_device &&
                       m_device->m_volumeCount == 0u && !waterReadsSunCascades &&
                       !lightVolumeReadsSunCascades &&
                       rtShadowCoveredLight(rayCoverage, reason);
    }

    // The deep atlas follows the existing quality/light/cascade budget. A
    // compute texel spans 4-8 opaque-shadow texels, with depth layers storing
    // transmittance through the occupied interval instead of a binary blocker.
    const auto quality = ::render_settings.raster_viewport_quality_preset;
    const auto volumeBudget = volumeShadowBudget(quality);
    state->deepSide = volumeBudget.atlasSize;
    state->deepLayers = volumeBudget.layers;
    state->deepSteps = volumeBudget.steps;
    if (m_device->m_volumeCount > 0u && m_device->m_volumeBuffer.buffer && !state->volumeShadowFailed) {
        if (!state->volumeShadow) {
            auto compute = std::make_unique<MaterialPreviewVolumeShadow>(m_device->getDevice());
            if (compute->initialize(state->shaderDir)) state->volumeShadow = std::move(compute);
            else {
                state->volumeShadowFailed = true;
                SCENE_LOG_WARN("[MaterialPreview] Volume shadow compute unavailable; rebuild material_preview_volume_shadow.spv.");
            }
        }
        if (state->volumeShadow) {
            const VkDeviceSize bytes = sizeof(state->cpuRecords) + 16u +
                VkDeviceSize(state->deepSide) * state->deepSide * (state->deepLayers + 2u) * sizeof(float);
            if (state->recordsCapacity < bytes) {
                drainInteractiveViewportInFlight("shadow_volume_records");
                VulkanRT::BufferCreateInfo info{};
                info.size = bytes;
                info.usage = VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST;
                info.location = VulkanRT::MemoryLocation::GPU_ONLY;
                auto replacement = m_device->createBuffer(info);
                if (replacement.buffer) {
                    m_device->destroyBuffer(state->records);
                    state->records = replacement;
                    state->recordsCapacity = bytes;
                    state->boundSet = VK_NULL_HANDLE;
                } else {
                    state->volumeShadowFailed = true;
                    SCENE_LOG_WARN("[MaterialPreview] Volume shadow buffer allocation failed; volume shadows disabled until viewport resources are recreated.");
                }
            }
            if (state->recordsCapacity >= bytes) {
                if (state->volumeShadow->bindingsChanged(m_device->m_volumeBuffer.buffer, state->records.buffer)) {
                    drainInteractiveViewportInFlight("shadow_volume_bind");
                    state->volumeShadow->bind(m_device->m_volumeBuffer.buffer, state->records.buffer);
                }
                state->deepEnabled = true;
            }
        }
    }

    // Influence of the light whose views are being added (set per light in the
    // loop below; directional lights leave it unbounded).
    bool currentHasInfluence = false;
    AABB currentInfluence;
    bool currentSkipIfCurrent = false;
    unsigned currentPeriod = 1;
    auto addView = [&](ShadowRecordGPU& record, uint32_t face, const Matrix4x4& matrix,
                       uint32_t lightStatsIndex, bool skipRedraw) {
        const uint32_t tile = nextTile++;
        matrixToGL(matrix, record.viewProj[face]);
        const float scale = static_cast<float>(state->frameTileSize) /
                            static_cast<float>(state->atlasSize);
        record.atlasRect[face][0] =
            static_cast<float>(tile % state->frameTilesPerRow) * scale;
        record.atlasRect[face][1] =
            static_cast<float>(tile / state->frameTilesPerRow) * scale;
        record.atlasRect[face][2] = scale;
        record.atlasRect[face][3] = scale;
        ShadowView view{matrix, tile, record.meta[1] != 1u, lightStatsIndex, skipRedraw};
        view.hasInfluence = currentHasInfluence;
        view.influence = currentInfluence;
        view.skipIfCurrent = currentSkipIfCurrent;
        if (view.perspective) view.period = currentPeriod;
        if (view.perspective) {
            uint64_t faceKey = shadowHashMix(0x51ed270b27a1f3c5ull, &matrix, sizeof(matrix));
            faceKey = shadowHashMix(faceKey, uint64_t(view.hasInfluence));
            if (view.hasInfluence) {
                const float box[6] = {view.influence.min.x, view.influence.min.y, view.influence.min.z,
                                      view.influence.max.x, view.influence.max.y, view.influence.max.z};
                faceKey = shadowHashMix(faceKey, box, sizeof(box));
            }
            view.scatterFaceKey = faceKey;
        }
        state->views.push_back(view);
    };

    auto addDirectionalViews = [&](ShadowRecordGPU& record, Vec3 toLight,
                                   uint32_t cascadeCount, uint32_t lightStatsIndex) {
        const Vec3 sunDirection = safeDirection(toLight, Vec3(0.0f, 1.0f, 0.0f));
        const Vec3 camForward = safeDirection(
            m_camera.lookAt - m_camera.origin, Vec3(0.0f, 0.0f, -1.0f));
        static constexpr float radiusFactors[3] = {0.20f, 0.48f, 1.35f};
        static constexpr float minimumRadii[3] = {5.0f, 12.0f, 30.0f};
        static constexpr float centerPullFactors[3] = {0.90f, 0.85f, 0.70f};
        // Share of sun_shadow_distance_m each cascade's radius must reach
        // (perspective only). Near stays tight (texel density at the player).
        static constexpr float distanceRadiusFactors[3] = {0.0f, 0.20f, 0.60f};
        const float shadowDistance = g_shadowCascadeTuning.sun_shadow_distance_m;
        for (uint32_t cascade = 0; cascade < cascadeCount; ++cascade) {
            // If atlas pressure leaves fewer cascades, preserve the far
            // coverage first: 1 -> far, 2 -> middle+far, 3 -> near+middle+far.
            const uint32_t profile = cascade + (3u - cascadeCount);
            float radius = std::max(
                cascadeRadius * radiusFactors[profile], minimumRadii[profile]);
            if (!m_camera.orthographic)
                radius = std::max(radius, shadowDistance * distanceRadiusFactors[profile]);
            if (profile == 0u) {
                // Keep the near cascade tight so foreground objects always get
                // high texel density even when the camera looks far ahead.
                radius = std::min(radius, 12.0f);
            }
            // Anchor near/mid cascades forward from the camera origin (clamped to
            // lookAt on small orbit scenes) so foreground geometry stays inside
            // cascade 0 while distant hills/trees fall into the wider far cascade.
            Vec3 viewCenter = cascadeCenter;
            if (!m_camera.orthographic) {
                // ★ Push the tiles ahead of the camera by the shadow distance,
                //   not only by the orbit distance (~1 m in first person, which
                //   left half of every tile behind the player). The far tile's
                //   front edge lands on sun_shadow_distance_m.
                const float orbitForward = (profile == 2u)
                    ? (cameraDistance * 1.5f)
                    : cameraDistance;
                const float distanceForward = (profile == 2u)
                    ? std::max(0.0f, shadowDistance - radius)
                    : radius * 0.5f;
                const float maxForward = std::max(orbitForward, distanceForward);
                const float forwardDist = std::min(
                    maxForward, radius * centerPullFactors[profile]);
                viewCenter = m_camera.origin + camForward * forwardDist;
            }
            const float worldTexel = (radius * 2.0f) /
                                     static_cast<float>(state->frameTileSize);
            // Stable center (middle/far cascades). The desired center follows
            // the camera's position AND its forward vector, so turning alone
            // moved it, and its along-light coordinate (not texel-snapped) went
            // into the eye position: the matrix changed on every camera move.
            // A kept center keeps the matrix bit-identical until the desired
            // center drifts past recenter_fraction of the radius. The nearest
            // cascade re-centers every frame as before (it holds the player).
            const uint32_t gpuLightIndex =
                lightStatsIndex < state->lastFrameStats.lights.size()
                    ? state->lastFrameStats.lights[lightStatsIndex].gpuLightIndex
                    : lightStatsIndex;
            const uint32_t anchorKey = gpuLightIndex * 4u + profile;
            auto& anchor = state->cascadeAnchors[anchorKey];
            const float recenter = cascade > 0u ? g_shadowCascadeTuning.recenter_fraction : 0.0f;
            toLight = ForestShadow::stableLight(sunDirection, anchor.toLight,
                state->frameTileSize, recenter > 0.0f && anchor.radius == radius &&
                anchor.tileSize == state->frameTileSize);
            Vec3 up(0.0f, 1.0f, 0.0f);
            const Vec3 forward = toLight * -1.0f;
            if (std::abs(Vec3::dot(forward, up)) > 0.98f) {
                up = Vec3(0.0f, 0.0f, 1.0f);
            }
            const Vec3 side = Vec3::cross(forward, up).normalize();
            const Vec3 cameraUp = Vec3::cross(side, forward).normalize();
            const bool anchorComparable = anchor.radius == radius &&
                anchor.tileSize == state->frameTileSize &&
                anchor.toLight.x == toLight.x && anchor.toLight.y == toLight.y &&
                anchor.toLight.z == toLight.z;
            bool keep = false;
            if (anchorComparable && recenter > 0.0f) {
                const float desired[3] = {Vec3::dot(side, viewCenter), Vec3::dot(cameraUp, viewCenter),
                                          Vec3::dot(toLight, viewCenter)};
                const float kept[3] = {Vec3::dot(side, anchor.center), Vec3::dot(cameraUp, anchor.center),
                                       Vec3::dot(toLight, anchor.center)};
                const float cameraLs[2] = {Vec3::dot(side, m_camera.origin),
                                           Vec3::dot(cameraUp, m_camera.origin)};
                keep = ShadowCascadePolicy::keepCenter(desired, kept, cameraLs, radius, recenter);
            }
            Vec3 snappedCenter = anchor.center;
            if (!keep) {
                const float centerX = Vec3::dot(side, viewCenter);
                const float centerY = Vec3::dot(cameraUp, viewCenter);
                const float snappedX = std::floor(centerX / worldTexel) * worldTexel;
                const float snappedY = std::floor(centerY / worldTexel) * worldTexel;
                snappedCenter = viewCenter +
                    side * (snappedX - centerX) + cameraUp * (snappedY - centerY);
                if (recenter > 0.0f) {
                    // Snap the along-light coordinate as well: with a kept XY a
                    // continuous depth would still move the eye every frame.
                    const float depth = Vec3::dot(toLight, snappedCenter);
                    snappedCenter = snappedCenter +
                        toLight * (std::floor(depth / worldTexel) * worldTexel - depth);
                }
                const bool moved = !anchorComparable ||
                    snappedCenter.x != anchor.center.x || snappedCenter.y != anchor.center.y ||
                    snappedCenter.z != anchor.center.z;
                if (moved) ++g_shadowDirtyStats.cascades[profile].recentered;
                anchor.center = snappedCenter;
                anchor.toLight = toLight;
                anchor.radius = radius;
                anchor.tileSize = state->frameTileSize;
            }
            // ★ Every sun cascade reaches the scene bounds toward the sun, not
            //   only the far one. The near tile reached 2 x radius (~10 m in
            //   an FPS view): with a low sun a ridge further up the light ray
            //   was clipped by its near plane, so a shaded slope turned sunlit
            //   as the player walked into the near tile and shaded again when
            //   they backed off (RoadValley 2026-12-15). D32F keeps the
            //   precision; the shader scales the bias per tile (sunDepthScale).
            const float reach = SunCasterRange::reach(
                radius, m_rasterSceneBoundsValid, snappedCenter,
                toLight, m_rasterSceneBoundsMin, m_rasterSceneBoundsMax);
            const Vec3 eye = snappedCenter + toLight * reach;
            const Matrix4x4 view = makeView(eye, snappedCenter, up);
            addView(record, cascade,
                    makeOrtho(radius, radius, 0.05f, reach + 2.0f * radius) * view,
                    lightStatsIndex, false);
            auto& added = state->views.back();
            added.cascade = &g_shadowDirtyStats.cascades[profile];
            added.period = ShadowCascadePolicy::interval(
                profile, cascade, g_shadowCascadeTuning.far_update_interval);
            added.ordinal = cascade;
            added.texelWorld = worldTexel;
        }
    };


    // Far plane of point/spot/area shadow views. It used to follow the camera
    // (distance to the look-at point plus the cascade radius), which changed
    // every local light's matrix on any camera move and forced the whole atlas
    // to be redrawn although nothing a local light sees depends on the camera.
    // It now reaches the far corner of the scene bounds instead, so a local
    // view only changes when the light or the scene does.
    auto& targetedDirty = RayFusion::shadowCasterDirty(&m_rasterShadowCacheDirty);
    if (!m_rasterShadowCacheDirty) {
        // Targeted marks (moved / re-skinned meshes): grow the bounds by their
        // instances instead of walking every instance in the scene. Grow-only:
        // a caster that moved away leaves the bounds a little large until the
        // next full rebuild, which only lengthens the light's depth range.
        const auto moved = targetedDirty.takeBoundsMeshes();
        if (!moved.empty()) {
            Vec3 lo = m_rasterSceneBoundsMin;
            Vec3 hi = m_rasterSceneBoundsMax;
            bool valid = m_rasterSceneBoundsValid;
            if (!valid) {
                lo = Vec3(1e18f, 1e18f, 1e18f);
                hi = Vec3(-1e18f, -1e18f, -1e18f);
            }
            for (const auto& [meshKey, mesh] : m_rasterMeshes) {
                if (!moved.count(&mesh)) continue;
                for (uint32_t instanceIndex : mesh.instanceIndices) {
                    if (instanceIndex >= m_rasterInstances.size()) continue;
                    const auto& instance = m_rasterInstances[instanceIndex];
                    if (instance.mask == 0u || !instance.worldBBox.is_valid()) continue;
                    const AABB& box = instance.worldBBox;
                    lo.x = std::min(lo.x, box.min.x); hi.x = std::max(hi.x, box.max.x);
                    lo.y = std::min(lo.y, box.min.y); hi.y = std::max(hi.y, box.max.y);
                    lo.z = std::min(lo.z, box.min.z); hi.z = std::max(hi.z, box.max.z);
                    valid = true;
                }
            }
            m_rasterSceneBoundsMin = lo;
            m_rasterSceneBoundsMax = hi;
            m_rasterSceneBoundsValid = valid;
        }
    }
    if (m_rasterShadowCacheDirty) {
        targetedDirty.takeBoundsMeshes();
        Vec3 lo(1e18f, 1e18f, 1e18f), hi(-1e18f, -1e18f, -1e18f);
        bool valid = false;
        for (const auto& instance : m_rasterInstances) {
            if (instance.mask == 0u) {
                continue;
            }
            if (!instance.worldBBox.is_valid()) continue;
            const AABB& box = instance.worldBBox;
            lo.x = std::min(lo.x, box.min.x); hi.x = std::max(hi.x, box.max.x);
            lo.y = std::min(lo.y, box.min.y); hi.y = std::max(hi.y, box.max.y);
            lo.z = std::min(lo.z, box.min.z); hi.z = std::max(hi.z, box.max.z);
            valid = true;
        }
        m_rasterSceneBoundsMin = lo;
        m_rasterSceneBoundsMax = hi;
        m_rasterSceneBoundsValid = valid;
        m_rasterShadowCacheDirty = false;
        state->cachedMaterialsHashValid = false;
        state->meshShadowCacheValid = false;
    }
    Vec3 sceneLo = m_rasterSceneBoundsMin;
    Vec3 sceneHi = m_rasterSceneBoundsMax;
    bool sceneBoundsValid = m_rasterSceneBoundsValid;
    if (m_rayFusionSpheres && m_rayFusionSpheres->hasSpheres()) {
        Vec3 sLo, sHi;
        if (m_rayFusionSpheres->bounds(sLo, sHi)) {
            if (!sceneBoundsValid) {
                sceneLo = sLo;
                sceneHi = sHi;
                sceneBoundsValid = true;
            } else {
                sceneLo.x = std::min(sceneLo.x, sLo.x); sceneHi.x = std::max(sceneHi.x, sHi.x);
                sceneLo.y = std::min(sceneLo.y, sLo.y); sceneHi.y = std::max(sceneHi.y, sHi.y);
                sceneLo.z = std::min(sceneLo.z, sLo.z); sceneHi.z = std::max(sceneHi.z, sHi.z);
            }
        }
    }
    auto localLightFarZ = [&](const Vec3& position) {
        if (!sceneBoundsValid) {
            return std::clamp((position - cascadeCenter).length() + cascadeRadius,
                              10.0f, 2000.0f);
        }
        const float dx = std::max(std::abs(position.x - sceneLo.x), std::abs(position.x - sceneHi.x));
        const float dy = std::max(std::abs(position.y - sceneLo.y), std::abs(position.y - sceneHi.y));
        const float dz = std::max(std::abs(position.z - sceneLo.z), std::abs(position.z - sceneHi.z));
        const float distance = std::sqrt(dx * dx + dy * dy + dz * dz) * 1.05f;
        // Wind can move the outermost scene corner by centimetres each frame.
        // Round outward so small excursions keep a stable light projection.
        const float farZ = shadowCacheEnabled() ? std::ceil(distance / 8.0f) * 8.0f : distance;
        return std::clamp(farZ, 10.0f, 2000.0f);
    };

    // A point face covers a square pyramid. Its support along a camera plane
    // is the larger of the apex and the four far corners. Reject only when
    // the entire pyramid lies outside one plane. Keep the full scene range.
    auto outsideCamera = [&](const Vec3& pos, const Vec3& dir, const Vec3& up, float farZ) {
        if (!currentFrustum || !m_rasterFrustumRevision ||
            state->atlasLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            return false;
        }
        const Vec3 right = Vec3::cross(dir, up);
        for (const auto& plane : m_frustumPlanes) {
            const float extent = Vec3::dot(plane.normal, dir) +
                                 std::abs(Vec3::dot(plane.normal, up)) +
                                 std::abs(Vec3::dot(plane.normal, right));
            if (plane.distanceTo(pos) + farZ * (std::max)(0.0f, extent) < -0.05f) {
                return true;
            }
        }
        return false;
    };

    // Shadow candidates keep their GPU light index (position among visible
    // lights, the order setLights uploads). The tile budget goes to lights a
    // visible pixel needed first (LightInfluence.h relevance mask), then the
    // rest in list order -- it used to be list order alone, so an interior
    // light behind a wall could take the slot of the one in front.
    struct ShadowCandidate {
        const std::shared_ptr<Light>* light;
        uint32_t gpuIndex;
        bool relevant;
    };
    std::vector<ShadowCandidate> candidates;
    {
        uint32_t visibleIndex = 0;
        for (const auto& light : m_cachedLights) {
            if (!light || !light->visible) continue;
            if (visibleIndex >= kMaxLights) break;
            if (light->cast_shadows) {
                const bool relevant = light->type() == LightType::Directional ||
                                      RayFusion::previewLightRelevant(visibleIndex);
                candidates.push_back({&light, visibleIndex, relevant});
            }
            ++visibleIndex;
        }
        std::stable_partition(candidates.begin(), candidates.end(),
                              [](const ShadowCandidate& c) { return c.relevant; });
    }

    for (const ShadowCandidate& candidate : candidates) {
        const std::shared_ptr<Light>& light = *candidate.light;
        gpuLightIndex = candidate.gpuIndex;
        ShadowRecordGPU& record = state->cpuRecords[gpuLightIndex];
        const LightType type = light->type();
        const uint32_t faces = type == LightType::Point ? 6u :
            (type == LightType::Directional
                ? requestedDirectionalCascades : 1u);
        // The ray pass owns this light this frame. meta[0] stays 0, so
        // rtPreviewShadow() returns the screen visibility alone. Note the light
        // budget is NOT spent here either: another light gets the tiles.
        if (rayOwnsLight && type == LightType::Directional && gpuLightIndex < kMaxLights &&
            (rayCoverage.sceneLightMask & (1u << gpuLightIndex)) != 0u) {
            m_rtShadowCascadesReplaced += faces;
            continue;
        }
        if (state->shadowedLights >= state->frameLightBudget ||
            faces == 0u ||
            nextTile + faces > state->frameTileCapacity) {
            continue;
        }

        // Influence bound: far plane, caster rejection, relevance skip.
        const LightInfluence::Bound influence = LightInfluence::bound(*light);
        const float influenceFar = LightInfluence::farDistance(influence);
        currentHasInfluence = influence.bounded;
        currentInfluence = influence.bounded ? LightInfluence::worldBox(influence) : AABB{};
        currentSkipIfCurrent = !candidate.relevant && shadowCacheEnabled();
        currentPeriod = ShadowCascadePolicy::localInterval(
            (light->position - m_camera.origin).length(),
            g_shadowCascadeTuning.far_update_interval);
        // Far plane: the scene corner as before, but never past the influence.
        // Rounded outward like localLightFarZ so the projection stays stable.
        auto boundedFarZ = [&](const Vec3& position) {
            float farZ = localLightFarZ(position);
            if (influenceFar > 0.0f) {
                const float rounded = shadowCacheEnabled()
                    ? std::ceil(influenceFar / 0.5f) * 0.5f : influenceFar;
                farZ = std::clamp((std::min)(farZ, rounded), 0.5f, 2000.0f);
            }
            return farZ;
        };

        record.meta[0] = 1u;
        record.meta[1] = type == LightType::Point ? 0u :
                         type == LightType::Directional ? 1u :
                         type == LightType::Area ? 2u : 3u;
        record.meta[2] = faces;
        record.meta[3] = gpuLightIndex;
        record.params[0] = 0.0015f;
        record.params[1] = 0.01f;
        record.params[2] = 1.0f / static_cast<float>(state->atlasSize);
        record.params[3] = type == LightType::Area ? 1.75f : 1.0f;

        const uint32_t lightStatsIdx = static_cast<uint32_t>(state->lastFrameStats.lights.size());
        RasterShadowLightStats lightStats{};
        lightStats.gpuLightIndex = gpuLightIndex;
        lightStats.lightType = record.meta[1];
        lightStats.faces = faces;
        lightStats.influenceRange = influence.range;
        lightStats.influenceBox = influence.hasBox;
        lightStats.relevant = candidate.relevant;
        lightStats.skippedIrrelevant = currentSkipIfCurrent;
        if (currentSkipIfCurrent) ++state->lastFrameStats.irrelevantLights;

        if (type == LightType::Directional) {
            currentHasInfluence = false;
            currentSkipIfCurrent = false;
            state->lastFrameStats.lights.push_back(lightStats);
            addDirectionalViews(record, light->direction * -1.0f, faces, lightStatsIdx);
        } else if (type == LightType::Point) {
            static const Vec3 dirs[6] = {
                Vec3(1,0,0), Vec3(-1,0,0), Vec3(0,1,0),
                Vec3(0,-1,0), Vec3(0,0,1), Vec3(0,0,-1)};
            static const Vec3 ups[6] = {
                Vec3(0,-1,0), Vec3(0,-1,0), Vec3(0,0,1),
                Vec3(0,0,-1), Vec3(0,-1,0), Vec3(0,-1,0)};
            const float farZ = boundedFarZ(light->position);
            lightStats.farZ = farZ;
            lightStats.culledByCamera = true;
            const Matrix4x4 proj = makePerspective(90.0f, 1.0f, 0.05f, farZ);
            for (uint32_t face = 0; face < 6u; ++face) {
                const bool skip = shadowCacheEnabled() &&
                    outsideCamera(light->position, dirs[face], ups[face], farZ);
                lightStats.culledByCamera &= skip;
                addView(record, face, proj * makeView(light->position,
                        light->position + dirs[face], ups[face]), lightStatsIdx, skip);
            }
            if (lightStats.culledByCamera) {
                ++state->lastFrameStats.culledLights;
            }
            state->lastFrameStats.lights.push_back(lightStats);
        } else {
            Vec3 direction = safeDirection(light->direction, Vec3(0.0f, -1.0f, 0.0f));
            float fov = 120.0f;
            if (type == LightType::Spot) {
                if (auto spot = std::dynamic_pointer_cast<SpotLight>(light))
                    fov = std::clamp(spot->getAngleDegrees() * 2.0f, 2.0f, 175.0f);
            } else if (type == LightType::Area) {
                if (auto area = std::dynamic_pointer_cast<AreaLight>(light))
                    direction = safeDirection(Vec3::cross(area->getU(), area->getV()),
                                              Vec3(0.0f, -1.0f, 0.0f));
            }
            const float farZ = boundedFarZ(light->position);
            lightStats.farZ = farZ;
            state->lastFrameStats.lights.push_back(lightStats);
            addView(record, 0u,
                    makePerspective(fov, 1.0f, 0.05f, farZ) *
                    makeView(light->position, light->position + direction, Vec3(0,1,0)),
                    lightStatsIdx, false);
        }
        ++state->shadowedLights;
    }
    currentHasInfluence = false;
    currentSkipIfCurrent = false;
}

void VulkanBackendAdapter::updateMaterialPreviewShadowWorldBindings() {
    auto state = m_materialPreviewShadows;
    const VkDescriptorSet set = m_interactiveViewport.materialPreviewDescSet;
    if (!m_device || set == VK_NULL_HANDLE) return;

    VulkanRT::ImageHandle fallback{};
    auto fallbackIt = m_uploadedImages.find(m_interactiveViewport.envMapStudioID);
    if (fallbackIt != m_uploadedImages.end()) fallback = fallbackIt->second;
    VulkanRT::ImageHandle world = fallback;
    auto worldIt = m_uploadedImages.find(m_envTexID);
    const bool hasWorldEnv = m_envTexID > 0 && worldIt != m_uploadedImages.end();
    if (hasWorldEnv) world = worldIt->second;
    if (!world.view || !world.sampler) return;

    std::array<VulkanRT::ImageHandle, 3> atmosphereLuts{};
    bool hasAtmosphereLuts = true;
    for (uint32_t i = 0; i < 3; ++i) {
        atmosphereLuts[i] = m_device->m_lutImages[i];
        if (!atmosphereLuts[i].view || !atmosphereLuts[i].sampler)
            hasAtmosphereLuts = false;
    }

    const bool descriptorChanged = !state || state->boundSet != set ||
        state->boundWorldView != world.view ||
        (state && (state->boundLutViews[0] != atmosphereLuts[0].view ||
                   state->boundLutViews[1] != atmosphereLuts[1].view ||
                   state->boundLutViews[2] != atmosphereLuts[2].view));
    if (descriptorChanged) {
        drainInteractiveViewportInFlight("shadow_world_bindings");
        VkDescriptorBufferInfo shadowBuffer{};
        shadowBuffer.buffer = state && state->records.buffer
            ? state->records.buffer : m_interactiveViewport.materialPreviewSceneGlobals.buffer;
        shadowBuffer.range = VK_WHOLE_SIZE;
        VkDescriptorImageInfo shadowImage{};
        if (state && state->sampler && state->atlas.view) {
            shadowImage.sampler = state->sampler;
            shadowImage.imageView = state->atlas.view;
            shadowImage.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        } else {
            if (!state) {
                m_materialPreviewShadows = std::make_shared<MaterialPreviewShadowResources>();
                state = m_materialPreviewShadows;
            }
            if (!state->fallbackAtlas.image) {
                state->fallbackAtlas = m_device->createImage2D(
                    1u, 1u, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_IMAGE_ASPECT_DEPTH_BIT);
                if (state->fallbackAtlas.image) {
                    VkCommandBuffer initCmd = m_device->beginSingleTimeCommands();
                    if (initCmd) {
                        VkImageMemoryBarrier b{};
                        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        b.image = state->fallbackAtlas.image;
                        b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
                        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                        vkCmdPipelineBarrier(initCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                                             0, nullptr, 0, nullptr, 1, &b);
                        m_device->endSingleTimeCommands(initCmd);
                    }
                }
            }
            if (!state->fallbackSampler) {
                VkSamplerCreateInfo fsci{};
                fsci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
                fsci.magFilter = VK_FILTER_LINEAR;
                fsci.minFilter = VK_FILTER_LINEAR;
                fsci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                fsci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
                fsci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
                fsci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
                fsci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
                fsci.compareEnable = VK_TRUE;
                fsci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
                fsci.maxLod = 0.0f;
                vkCreateSampler(m_device->getDevice(), &fsci, nullptr, &state->fallbackSampler);
            }
            shadowImage.sampler = state->fallbackSampler ? state->fallbackSampler : world.sampler;
            shadowImage.imageView = state->fallbackAtlas.view ? state->fallbackAtlas.view : world.view;
            shadowImage.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        VkDescriptorImageInfo worldImage{};
        worldImage.sampler = world.sampler;
        worldImage.imageView = world.view;
        worldImage.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkDescriptorImageInfo lutImages[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            const auto& image = hasAtmosphereLuts ? atmosphereLuts[i] : world;
            lutImages[i].sampler = image.sampler;
            lutImages[i].imageView = image.view;
            lutImages[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        VkWriteDescriptorSet writes[6]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = set; writes[0].dstBinding = 7;
        writes[0].descriptorCount = 1; writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = &shadowBuffer;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = set; writes[1].dstBinding = 8;
        writes[1].descriptorCount = 1; writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[1].pImageInfo = &shadowImage;
        writes[2] = writes[1]; writes[2].dstBinding = 9; writes[2].pImageInfo = &worldImage;
        for (uint32_t i = 0; i < 3; ++i) {
            writes[3 + i] = writes[1];
            writes[3 + i].dstBinding = 10 + i;
            writes[3 + i].pImageInfo = &lutImages[i];
        }
        vkUpdateDescriptorSets(m_device->getDevice(), 6, writes, 0, nullptr);
        if (state) {
            state->boundSet = set;
            state->boundWorldView = world.view;
            for (uint32_t i = 0; i < 3; ++i)
                state->boundLutViews[i] = atmosphereLuts[i].view;
        }
    }
    // Signature-gated: an unchanged world costs a hash comparison, a changed
    // sun costs one 256x128 bake plus the prefilter chain. The mode/producer
    // agreement now lives inside the bind call, which is where the producer is
    // actually known.
    refreshMaterialPreviewIbl();
    const bool hasPrefilteredIbl = bindMaterialPreviewIblDescriptors(set, world);
    // RayFusion step 1a. The service call is budget-limited, so the field fills
    // over a few frames and the counters actually move -- which is the only way
    // to see that this pipe is alive, since the image is meant to look the same.
    // Step 2: keep an acceleration structure resident only when at least one
    // RayFusion RT consumer (RT shadows, Screen GI, RT reflections, traced
    // probe field, or GPU acoustics) is actually enabled. When all are off
    // (the default Player raster path), skip BLAS refit and TLAS refresh
    // completely; turning any feature on later lazily rebuilds on that frame.
    RtShadowCoverage requestedCoverage{};
    std::string shadowReason;
    const bool needsRayFusionAS = allowsPresentationRayFusionAS() &&
        (rtShadowCoveredLight(requestedCoverage, shadowReason) ||
         m_screenGiSettings.enabled ||
         m_reflectionSettings.enabled ||
         RayFusion::playerProbeFieldEnabled() ||
         (m_device && m_device->acousticPass != nullptr));
    if (needsRayFusionAS) {
        ensureRayFusionSceneAS();
    }
    serviceMaterialPreviewProbeField();
    bindMaterialPreviewProbeDescriptors(set);

    if (m_interactiveViewport.materialPreviewSceneGlobalsMapped) {
        struct alignas(16) SceneGlobals {
            uint32_t lightCount, flags, shadowedCount, worldMode;
            float worldColor[4];
            float worldParams[4];
            float worldSun[4];
            float atmosphereA[4]; // multi enabled, factor, mie g, mie density
            float atmosphereB[4]; // planet radius, atmosphere height, 0, 0
            // ★★★ post.* aynasi. AYNI buffer'i material_preview_frag.frag ve
            //   material_preview_sky.frag okuyor; duzen o iki dosyada da yazili.
            //   ABI 112 -> 144: buffer boyutu, memset ve lastGlobals dizisi ayni
            //   partide buyutuldu. Birini atlarsan belirti "renk biraz farkli"
            //   olur, ve o belirti kimse tarafindan bug diye raporlanmaz.
            float postA[4];   // exposure, gamma, saturation, colorTemperature
            float postB[4];   // vignetteStrength, toneMapping, vignetteEnabled, cameraExposure
            float postC[4];   // viewportWidth, viewportHeight, 0, 0
        } globals{};
        static_assert(sizeof(SceneGlobals) == 144u, "Preview scene globals GLSL ABI changed");
        globals.lightCount = m_device->m_lightCount > kMaxLights ? kMaxLights : m_device->m_lightCount;
        // The world half of these globals is packed by the shared packer, so
        // the drawn background and the baked ambient cannot disagree.
        const bool nishitaOverlay = packPreviewWorldUniforms(
            globals.worldColor, globals.worldParams, globals.worldSun,
            globals.atmosphereA, globals.atmosphereB);
        globals.flags = (state && state->ready ? 1u : 0u) |
                        (hasWorldEnv ? 2u : 0u) |
                        (nishitaOverlay ? 4u : 0u) |
                        (hasAtmosphereLuts ? 8u : 0u) |
                        (hasPrefilteredIbl ? 32u : 0u) |
                        // Cloud shadow map bound (26/27) and clouds rendering.
                        ((m_cloudShadowBound && m_cloudRtRendering &&
                          m_cloudBoundPreviewSet == m_interactiveViewport.materialPreviewDescSet) ? 64u : 0u) |
                        // The buffer carries the body capsule shadow block (BodyCapsuleShadows.h).
                        128u |
                        // The buffer carries the light influence block after the
                        // capsules (BodyCapsuleShadows.h). Shaders must not read
                        // or atomically write it without this bit: an older exe
                        // sizes the buffer without it.
                        512u |
                        // Clustered light mask after the influence block.
                        1024u;
        globals.shadowedCount = state ? state->shadowedLights : 0u;
        globals.worldMode = static_cast<uint32_t>(m_cachedWorld.mode);

        // ★★ Onizleme artik projenin post zincirinden geciyor (post_chain.glsl).
        //   Kaynak g_display_post, onun kaynagi da ColorProcessor -- yani
        //   Rendered ile Realtime AYNI sayilari okuyor. Ayri bir onizleme
        //   pozlamasi tutmak, tam olarak kapatmaya calistigimiz ayrisma olurdu.
        globals.postA[0] = g_display_post.exposure;
        globals.postA[1] = g_display_post.gamma;
        globals.postA[2] = g_display_post.saturation;
        globals.postA[3] = g_display_post.color_temperature;
        globals.postB[0] = g_display_post.vignette_strength;
        globals.postB[1] = static_cast<float>(g_display_post.tone_mapping);
        globals.postB[2] = static_cast<float>(g_display_post.vignette_enabled);
        // ★ Eskiden bos olan slot: kamera pozlama ucgeni. ABI (112) degismedi.
        globals.postB[3] = g_display_post.camera_exposure;
        // Vignette CPU formulunu tutturmak icin piksel boyutu gerekiyor.
        // postC.xy is the SCENE extent, not the display extent. Consumers
        // (glass blur texel, local-UV refraction fallback, SDF dielectric)
        // divide gl_FragCoord of the scene pass and sample the transmission
        // snapshot. Under reduced-scale raster FSR the scene pass draws into
        // the render-size corner and the snapshot is resized to the render
        // extent (RasterFsr.cpp), so both must use the render extent.
        uint32_t sceneExtentW = m_interactiveViewport.width;
        uint32_t sceneExtentH = m_interactiveViewport.height;
        if (const auto* viewport = dynamic_cast<const VulkanViewportBackend*>(this)) {
            const auto fsr = viewport->rasterFsrStatus();
            if (fsr.active && fsr.render_w > 0u && fsr.render_h > 0u) {
                sceneExtentW = fsr.render_w;
                sceneExtentH = fsr.render_h;
            }
        }
        globals.postC[0] = static_cast<float>(sceneExtentW);
        globals.postC[1] = static_cast<float>(sceneExtentH);
        globals.postC[2] = 0.0f;
        globals.postC[3] = 0.0f;

        const bool changed = !state || !state->globalsValid ||
            std::memcmp(state->lastGlobals.data(), &globals, sizeof(globals)) != 0;
        if (changed) {
            drainInteractiveViewportInFlight("shadow_scene_globals");
            std::memcpy(m_interactiveViewport.materialPreviewSceneGlobalsMapped,
                        &globals, sizeof(globals));
            if (state) {
                std::memcpy(state->lastGlobals.data(), &globals, sizeof(globals));
                state->globalsValid = true;
            }
        }
    }
}

void VulkanBackendAdapter::recordMaterialPreviewSkyPass(
    VkCommandBuffer cmd, const Matrix4x4& view, uint32_t width, uint32_t height) {
    auto state = m_materialPreviewShadows;
    if (!state || !state->ready || !state->skyPipeline || cmd == VK_NULL_HANDLE ||
        width == 0u || height == 0u ||
        m_viewportMode != ViewportMode::MaterialPreview ||
        ::render_settings.material_preview_lighting_preset !=
            MaterialPreviewLightingPreset::Scene)
        return;

    VkViewport viewport{};
    viewport.width = static_cast<float>(width);
    viewport.height = static_cast<float>(height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    VkRect2D scissor{{0, 0}, {width, height}};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, state->skyPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            m_interactiveViewport.materialPreviewPipelineLayout,
                            0, 1, &m_interactiveViewport.materialPreviewDescSet,
                            0, nullptr);

    RayFusionDrawPush push{};
    push.cameraPos[0] = m_camera.origin.x;
    push.cameraPos[1] = m_camera.origin.y;
    push.cameraPos[2] = m_camera.origin.z;
    push.cameraPos[3] = static_cast<float>(width) / static_cast<float>(height);
    const float fov = std::clamp(m_camera.fov, 1.0f, 179.0f);
    push.lightDir0[3] = std::tan(fov * 0.5f * 3.14159265358979f / 180.0f);
    // Cloud layer (binding 25) written this frame by recordCloudRasterPass.
    push.materialMeta[0] = (m_cloudRasterWritten &&
        m_cloudBoundPreviewSet == m_interactiveViewport.materialPreviewDescSet) ? 1u : 0u;
    // This pass uses neither viewProj nor lightDir1: they carry the night block
    // (material_preview_sky.frag nightBlock()), so the push size is unchanged.
    const NightSkyGPU night = makeNightSkyGPU(m_cachedWorld, m_night, m_nightInputs);
    std::memcpy(push.viewProj, night.moon, sizeof(push.viewProj));
    std::memcpy(push.lightDir1, night.pole, sizeof(push.lightDir1));
    vkCmdPushConstants(cmd, m_interactiveViewport.materialPreviewPipelineLayout,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                       0, sizeof(push), &push);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}

void VulkanBackendAdapter::recordMaterialPreviewShadowPass(VkCommandBuffer cmd) {
    auto state = m_materialPreviewShadows;
    g_shadowAtlasDrawnLastRecord = false;
    if (!state || !state->ready || cmd == VK_NULL_HANDLE) return;

    if (state->records.buffer != VK_NULL_HANDLE) {
        VkBufferMemoryBarrier recordsBarrier{};
        recordsBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        recordsBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        recordsBarrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        recordsBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        recordsBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        recordsBarrier.buffer = state->records.buffer;
        recordsBarrier.offset = 0;
        recordsBarrier.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             0, nullptr, 1, &recordsBarrier, 0, nullptr);
        vkCmdUpdateBuffer(cmd, state->records.buffer, 0,
                          sizeof(state->cpuRecords), state->cpuRecords.data());
        const uint32_t deepMeta[4] = {state->deepSide, state->deepLayers, state->deepEnabled ? 1u : 0u, 0u};
        vkCmdUpdateBuffer(cmd, state->records.buffer, sizeof(state->cpuRecords), sizeof(deepMeta), deepMeta);
        recordsBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        recordsBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             0, nullptr, 1, &recordsBarrier, 0, nullptr);
    }

    if (state->views.empty()) return;

    VkBufferMemoryBarrier recordsBarrier{};
    recordsBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    recordsBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    recordsBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    recordsBarrier.buffer = state->records.buffer;
    recordsBarrier.offset = 0;
    recordsBarrier.size = VK_WHOLE_SIZE;
    if (state->deepEnabled) {
        const uint32_t tileSize = state->deepSide / state->frameTilesPerRow;
        for (const auto& shadowView : state->views) {
            float inverse[16];
            matrixToGL(shadowView.viewProj.inverse(), inverse);
            state->volumeShadow->record(cmd, inverse, shadowView.tile,
                state->frameTilesPerRow, tileSize, state->deepLayers,
                m_device->m_volumeCount, state->deepSteps, shadowView.perspective);
        }
        recordsBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        recordsBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                             0, nullptr, 1, &recordsBarrier, 0, nullptr);
    }

    // Static atlas cache. The atlas is a pure function of the shadow views and
    // of what the casters draw; when neither changed since the atlas was last
    // rendered, the depth already in it is the depth this frame would produce.
    // The signature is recomputed every frame from the CPU-side state the draw
    // loop below actually reads -- a gate that can miss a change is worth
    // nothing. Known blind spots, all shared with the RayFusion scene AS gate:
    // a non-skinned vertex buffer rewritten in place without a geometry
    // generation bump, and opacity driven by a time-animated material program
    // or by texture CONTENT (handles and material records are hashed, texels
    // are not). RT_SHADOW_ATLAS_CACHE=0 disables the cache to rule it out.
    //
    // The cache is PER TILE: a view is redrawn only when its own matrix or the
    // caster content changed. Local-light views do not depend on the camera
    // (see localLightFarZ), and non-scatter meshes are drawn from the full
    // global instance buffer rather than the camera-culled compaction, so a
    // camera move redraws nothing but the directional cascades that follow it.
    // Scatter groups draw per-instance subsets from the global buffer on local
    // faces (ScatterEnvelope); only the directional cascades (and scatter
    // meshes without a usable envelope) still read the camera-culled lists and
    // follow the camera.
    const bool gpuCull = m_rasterGpuCullActive && m_rasterGpuCull;
    const bool globalInstances = m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf;
    // True when this mesh's shadow draw reads the camera-culled instance list.
    auto usesCameraCull = [&](const RasterMeshBuffer& mesh) {
        if (!gpuCull || mesh.cullDrawSlot == UINT32_MAX) return false;
        return !(globalInstances && !mesh.isScatterGroup && !mesh.isScatterProxy &&
                 mesh.instanceCount > 0u);
    };
    const uint32_t boundMatCount = m_interactiveViewport.materialPreviewBoundMaterialCount;
    const bool externalMat = m_interactiveViewport.materialPreviewUsesExternalMaterials;
    static constexpr size_t kMaxInstancesForBounds = 4096u;

    const bool wasShadowCacheDirty = m_rasterShadowCacheDirty;
    // Local (perspective) faces are the only readers of the per-instance local
    // hashes and of the scatter envelopes. Outdoors under the sun alone there
    // are none, and that work (a second transform hash, an anchor transform
    // and an envelope test per instance) cost more than the rest of the cache
    // rebuild for ~30k wind-driven plants, every frame the wind moved them.
    const bool needLocal = std::any_of(state->views.begin(), state->views.end(),
                                       [](const ShadowView& view) { return view.perspective; });
    if (needLocal && state->meshShadowCacheLocalStale) {
        state->meshShadowCacheValid = false;
    }
    // Scatter groups whose local-face draws can come straight from the global
    // instance buffer (see ScatterEnvelope). Proxies are never drawn there:
    // the owner draws every in-reach instance at full detail.
    const bool scatterEnvelopeBuffer = globalInstances && m_rasterGlobalInstBuf->isReady();
    auto scatterEnvelopeCandidate = [&](const RasterMeshBuffer& mesh) {
        return scatterEnvelopeBuffer && mesh.isScatterGroup && !mesh.isScatterProxy &&
               !mesh.hasSkinning && !mesh.instanceIndices.empty() &&
               mesh.allocatedInstanceSlots == mesh.instanceIndices.size() &&
               mesh.firstInstance <= m_rasterGlobalInstBuf->capacity() &&
               mesh.allocatedInstanceSlots <= m_rasterGlobalInstBuf->capacity() - mesh.firstInstance;
    };
    auto boxDrawable = [](const AABB& box) {
        return box.min.x <= box.max.x && box.min.y <= box.max.y && box.min.z <= box.max.z;
    };
    auto boxContains = [](const AABB& outer, const AABB& inner) {
        return inner.min.x >= outer.min.x && inner.min.y >= outer.min.y && inner.min.z >= outer.min.z &&
               inner.max.x <= outer.max.x && inner.max.y <= outer.max.y && inner.max.z <= outer.max.z;
    };
    // Targeted marks since the last refresh (see Viewport/ShadowCasterDirty.h).
    // A full rebuild is still taken on any untargeted mark, an invalid cache,
    // a changed mesh count (added/removed meshes) or stale local hashes.
    const auto casterDirty = RayFusion::shadowCasterDirty(&m_rasterShadowCacheDirty).takeCasterMeshes();
    const bool fullCasterCache = m_rasterShadowCacheDirty || !state->meshShadowCacheValid ||
                                 state->meshShadowCache.size() != m_rasterMeshes.size();
    if (fullCasterCache || !casterDirty.empty()) {
        RTPERF_SCOPE("shadow.atlas.caster_cache");
        rtperf::recordFast(fullCasterCache ? "shadow.atlas.caster_cache_full"
                                           : "shadow.atlas.caster_cache_partial", 0.0);
        // A late edit after prepare must also refresh scene bounds on the next frame.
        // Entries are overwritten in place (no clear): the map keeps its nodes
        // and the per-frame rebuild allocates nothing for a stable mesh set.
        if (needLocal && fullCasterCache) {
            for (auto& [envKey, env] : state->scatterEnvelopes) env.seen = false;
        }
        size_t liveEntries = 0;
        for (const auto& [meshKey, mesh] : m_rasterMeshes) {
            if (!fullCasterCache && !casterDirty.count(&mesh)) {
                continue;
            }
            // Envelope bookkeeping for local-face per-instance culling. Without
            // local faces the envelopes are left as they are: they hold the
            // last state they saw, so the next local frame diffs against it
            // and bumps generations / local versions for whatever moved since.
            MaterialPreviewShadowResources::ScatterEnvelope* env = nullptr;
            bool envStructural = false;
            bool envMoved = false;
            bool envLocalChanged = false;
            AABB envChanged; // union of old + new envelopes of moved instances
            if (needLocal && scatterEnvelopeCandidate(mesh)) {
                env = &state->scatterEnvelopes[meshKey];
                env->seen = true;
                if (env->keyHash == 0) {
                    env->keyHash = shadowHashMix(0x2545f4914f6cdd1dull, meshKey.data(), meshKey.size());
                    if (env->keyHash == 0) env->keyHash = 1;
                }
                const size_t n = mesh.instanceIndices.size();
                envStructural = !env->usable || env->firstInstance != mesh.firstInstance ||
                                env->indices != mesh.instanceIndices;
                if (envStructural) {
                    env->indices = mesh.instanceIndices;
                    env->firstInstance = mesh.firstInstance;
                    env->boxes.assign(n, AABB());
                    env->localHashes.assign(n, 0ull);
                }
                env->usable = true;
            }
            size_t envPosition = 0;
            MaterialPreviewShadowResources::MeshShadowCacheEntry entry{};
            // Rigid wind anchor: (transform * sourceTransform^-1).translation.
            // Only the translation column of the inverse is needed, and all
            // instances of a scatter group normally share one source
            // transform: invert once per distinct source, not per instance.
            // The sum below is the operator* expression for column 3 in the
            // same order, so the anchor (and its hash) is bit-identical.
            const Matrix4x4* anchorSource = nullptr;
            float anchorColumn[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            uint64_t instHash = 1469598103934665603ull;
            uint64_t localHash = 1469598103934665603ull;
            uint64_t visibleCount = 0;
            uint64_t localVisible = 0;
            Vec3 lo(1e18f, 1e18f, 1e18f), hi(-1e18f, -1e18f, -1e18f);
            bool hasBox = false;
            // Scatter groups used to be excluded from bounds, so they were
            // never rejected by a face frustum or a light's influence box and
            // every local-light face drew the whole (camera-culled) meadow.
            // Their instance boxes are exact (worldBBox follows the animated
            // transform), so any size is trusted; non-scatter meshes keep the
            // instance-count limit.
            const bool scatterLike = mesh.isScatterGroup || mesh.isScatterProxy;
            bool trustedBounds = !mesh.instanceIndices.empty() &&
                                 (scatterLike ||
                                  mesh.instanceIndices.size() <= kMaxInstancesForBounds);
            float maxInstanceDiagonal = 0.0f;
            for (uint32_t instanceIndex : mesh.instanceIndices) {
                if (instanceIndex >= m_rasterInstances.size()) {
                    trustedBounds = false;
                    if (env) env->usable = false;
                    break;
                }
                const auto& ri = m_rasterInstances[instanceIndex];
                uint64_t instanceLocal = 0ull; // 0 = hidden or Static: never invalidates
                if (ri.mask != 0u) {
                    ++visibleCount;
                    instHash = shadowHashMix(instHash, &ri.transform, sizeof(ri.transform));
                    instHash = shadowHashMix(instHash, uint64_t(ri.mask));

                    // Local-light view of the same instance. Static: contributes
                    // nothing. Rigid: wind foliage is identified by its anchor
                    // and slot only (its transform carries the sway); anything
                    // else keeps the full transform, so a moved object still
                    // invalidates. Auto (and an unresolved 0): full transform.
                    const auto policy =
                        static_cast<LocalShadowInvalidation::Mode>(ri.localShadowPolicy);
                    if (needLocal && policy != LocalShadowInvalidation::Mode::Static) {
                        ++localVisible;
                        instanceLocal = 1469598103934665603ull;
                        if (policy == LocalShadowInvalidation::Mode::Rigid &&
                            ri.shadowWind && !ri.simPoolSlot && ri.scatterGroupId >= 0) {
                            // The anchor must be the scatter instance's own
                            // position. ri.transform = visual x sourceToScatter, and
                            // sourceToScatter usually carries the source mesh's
                            // pivot offset, so its translation (T + R*S*t_src)
                            // swings with every wind rotation and made "rigid"
                            // behave exactly like "auto". Strip the source part:
                            // wind writes rotation only, so visual T is stable.
                            if (!anchorSource ||
                                std::memcmp(anchorSource->m, ri.scatterSourceTransform.m,
                                            sizeof(anchorSource->m)) != 0) {
                                const Matrix4x4 inverse = ri.scatterSourceTransform.inverse();
                                for (int row = 0; row < 4; ++row) anchorColumn[row] = inverse.m[row][3];
                                anchorSource = &ri.scatterSourceTransform;
                            }
                            float xyz[3];
                            for (int row = 0; row < 3; ++row) {
                                float sum = 0;
                                for (int k = 0; k < 4; ++k) sum += ri.transform.m[row][k] * anchorColumn[k];
                                xyz[row] = sum;
                            }
                            instanceLocal = shadowHashMix(instanceLocal, xyz, sizeof(xyz));
                            instanceLocal = shadowHashMix(instanceLocal, uint64_t(ri.scatterInstanceIndex));
                        } else {
                            instanceLocal = shadowHashMix(instanceLocal, &ri.transform, sizeof(ri.transform));
                        }
                        instanceLocal = shadowHashMix(instanceLocal, uint64_t(ri.mask));
                        if (instanceLocal == 0ull) instanceLocal = 1ull;
                        localHash = shadowHashMix(localHash, instanceLocal);
                    }
                }
                if (env && env->usable) {
                    const size_t i = envPosition++;
                    if (env->localHashes[i] != instanceLocal) {
                        env->localHashes[i] = instanceLocal;
                        envLocalChanged = true;
                    }
                    AABB& envelope = env->boxes[i];
                    auto addChanged = [&](const AABB& box) {
                        if (!boxDrawable(box)) return;
                        if (!boxDrawable(envChanged)) {
                            envChanged = box;
                            return;
                        }
                        envChanged.min.x = (std::min)(envChanged.min.x, box.min.x);
                        envChanged.min.y = (std::min)(envChanged.min.y, box.min.y);
                        envChanged.min.z = (std::min)(envChanged.min.z, box.min.z);
                        envChanged.max.x = (std::max)(envChanged.max.x, box.max.x);
                        envChanged.max.y = (std::max)(envChanged.max.y, box.max.y);
                        envChanged.max.z = (std::max)(envChanged.max.z, box.max.z);
                    };
                    if (ri.mask == 0u) {
                        if (boxDrawable(envelope)) {
                            addChanged(envelope);
                            envelope = AABB();
                            envMoved = true;
                        }
                    } else if (ri.simPoolSlot || !ri.worldBBox.is_valid() ||
                               !boxDrawable(ri.worldBBox)) {
                        // No trustworthy per-instance box: keep the old path.
                        env->usable = false;
                    } else if (!boxDrawable(envelope) || !boxContains(envelope, ri.worldBBox)) {
                        // (Re)placed or swayed past its pad: new envelope around
                        // the current box, padded by half its own diagonal.
                        const AABB& box = ri.worldBBox;
                        const float dx = box.max.x - box.min.x;
                        const float dy = box.max.y - box.min.y;
                        const float dz = box.max.z - box.min.z;
                        const float pad = 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz);
                        addChanged(envelope);
                        envelope = AABB(box.min - Vec3(pad, pad, pad), box.max + Vec3(pad, pad, pad));
                        addChanged(envelope);
                        envMoved = true;
                    }
                }
                if (trustedBounds && !mesh.hasSkinning) {
                    const AABB& box = ri.worldBBox;
                    if (!box.is_valid() || ri.simPoolSlot) {
                        trustedBounds = false;
                        continue;
                    }
                    lo.x = std::min(lo.x, box.min.x);
                    lo.y = std::min(lo.y, box.min.y);
                    lo.z = std::min(lo.z, box.min.z);
                    hi.x = std::max(hi.x, box.max.x);
                    hi.y = std::max(hi.y, box.max.y);
                    hi.z = std::max(hi.z, box.max.z);
                    hasBox = true;
                    {
                        // Squared here, one sqrt per mesh below.
                        const float dx = box.max.x - box.min.x;
                        const float dy = box.max.y - box.min.y;
                        const float dz = box.max.z - box.min.z;
                        maxInstanceDiagonal = (std::max)(maxInstanceDiagonal,
                                                         dx * dx + dy * dy + dz * dz);
                    }
                }
            }
            if (env && env->usable) {
                if (envStructural || envMoved) {
                    env->prevGeneration = envStructural ? 0ull : env->generation;
                    env->changedRegion = envChanged;
                    env->changedRegionValid = !envStructural && boxDrawable(envChanged);
                    env->generation = ++state->scatterEnvelopeSerial;
                    Vec3 ulo(1e18f, 1e18f, 1e18f), uhi(-1e18f, -1e18f, -1e18f);
                    bool any = false;
                    for (const AABB& box : env->boxes) {
                        if (!boxDrawable(box)) continue;
                        ulo.x = (std::min)(ulo.x, box.min.x); uhi.x = (std::max)(uhi.x, box.max.x);
                        ulo.y = (std::min)(ulo.y, box.min.y); uhi.y = (std::max)(uhi.y, box.max.y);
                        ulo.z = (std::min)(ulo.z, box.min.z); uhi.z = (std::max)(uhi.z, box.max.z);
                        any = true;
                    }
                    env->unionBox = any ? AABB(ulo, uhi) : AABB();
                    env->unionValid = any;
                }
                if (envStructural || envLocalChanged) ++env->localVersion;
            }
            entry.instanceHash = shadowHashMix(instHash, visibleCount);
            entry.localHash = shadowHashMix(localHash, localVisible);
            maxInstanceDiagonal = std::sqrt(maxInstanceDiagonal);
            if (trustedBounds && hasBox) {
                entry.maxInstanceDiagonal = maxInstanceDiagonal;
                if (scatterLike) {
                    // Sway margin: a plant may bend past its current box
                    // before the next transform sync.
                    const float pad = 0.5f * maxInstanceDiagonal;
                    lo = lo - Vec3(pad, pad, pad);
                    hi = hi + Vec3(pad, pad, pad);
                }
                entry.bounds = AABB(lo, hi);
                entry.boundsValid = true;
            }
            state->meshShadowCache[meshKey] = entry;
            ++liveEntries;
        }
        if (fullCasterCache && state->meshShadowCache.size() != liveEntries) {
            // Meshes were removed: drop their entries (rare, O(entries)).
            for (auto it = state->meshShadowCache.begin(); it != state->meshShadowCache.end();) {
                it = m_rasterMeshes.count(it->first) ? std::next(it) : state->meshShadowCache.erase(it);
            }
        }
        if (needLocal && fullCasterCache) {
            for (auto it = state->scatterEnvelopes.begin(); it != state->scatterEnvelopes.end();) {
                it = it->second.seen ? std::next(it) : state->scatterEnvelopes.erase(it);
            }
        }
        state->meshShadowCacheValid = true;
        // A partial refresh without local faces skipped the local hashes of
        // the meshes it touched: they stay stale until a full rebuild.
        state->meshShadowCacheLocalStale =
            fullCasterCache ? !needLocal : (state->meshShadowCacheLocalStale || !needLocal);
    }

    // Per-view caster culling + per-caster content hash for static face caching.
    struct ShadowCaster {
        const RasterMeshBuffer* mesh = nullptr;
        const std::string* key = nullptr;
        bool contentChanged = false; // since the previous frame (instrumentation)
        // GPU-wind scatter (raster_cull.comp / foliage_wind.glsl): its shadow
        // moves every frame with no CPU-side content change, so the wind
        // clock joins the tile signature and the draw goes through the
        // wind-aware (alpha) pipeline.
        bool windSway = false;
        AABB bounds;
        bool cullable = false;
        bool alpha = false;
        bool cameraCulled = false;
        bool dynamic = false;
        // Scatter bounds are trusted for local-light faces only; directional
        // cascades keep their own per-instance range culling untouched.
        bool localOnlyBounds = false;
        bool localChanged = false;   // local-face content changed since the previous frame
        uint64_t contentHash = 0;
        uint64_t localHash = 0;      // content as LOCAL-light faces see it (policy-aware)
        // Largest instance diagonal (MeshShadowCacheEntry), 0 = unknown.
        float maxInstanceDiagonal = 0.0f;
        uint64_t trianglesPerInstance = 0;
        // Local faces: per-instance subset of a scatter group drawn from the
        // global instance buffer (no camera-culled list, see ScatterEnvelope).
        const MaterialPreviewShadowResources::ScatterEnvelope* envelope = nullptr;
        uint64_t localBase = 0;      // buffers/material part of localHash, without instances
        bool localSkip = false;      // proxy of an envelope owner: never in a local face
        // Derived scatter LOD level (LOD1/LOD2/proxy card): its owner. The
        // level draws the owner's instances that the camera cull put on it.
        const RasterMeshBuffer* lodOwner = nullptr;
        ScatterShadowPolicy::Resolved shadowPolicy;
        bool hasShadowPolicy = false;
    };
    std::vector<ShadowCaster> casters;
    casters.reserve(m_rasterMeshes.size());
    if (state->motion.size() > 2 * m_rasterMeshes.size()) {
        state->motion.clear();
    }
    const auto terrainOptions = TerrainRaster::settings();
    RTPERF_SCOPE("shadow.atlas.record");
    const auto recordStart = std::chrono::steady_clock::now();
    for (const auto& [meshKey, mesh] : m_rasterMeshes) {
        if (!mesh.vertexBuffer.buffer || mesh.vertexCount == 0u) continue;
        if (!mesh.matIdsHashValid) {
            mesh.matIdsHash = shadowHashMix(1469598103934665603ull, mesh.cpuMatIds.data(),
                                            mesh.cpuMatIds.size() * sizeof(uint32_t));
            mesh.matIdsHashValid = true;
        }
        ShadowCaster caster;
        caster.mesh = &mesh;
        caster.key = &meshKey;
        caster.cameraCulled = usesCameraCull(mesh);
        caster.trianglesPerInstance =
            (mesh.indexBuffer.buffer && mesh.indexCount > 0u)
                ? static_cast<uint64_t>(mesh.indexCount) / 3ull
                : static_cast<uint64_t>(mesh.vertexCount) / 3ull;
        caster.alpha = shadowMeshNeedsAlphaTest(
            mesh.matIdBuffer.buffer != VK_NULL_HANDLE,
            mesh.materialUsage, mesh.cpuMatIds, mesh.vertexCount,
            m_cachedGpuMaterials, boundMatCount,
            m_rasterMaterialPrograms, externalMat);

        uint64_t meshHash = 1469598103934665603ull;
        meshHash = shadowHashMix(meshHash, meshKey.data(), meshKey.size());
        meshHash = shadowHashMix(meshHash, reinterpret_cast<uint64_t>(mesh.vertexBuffer.buffer));
        meshHash = shadowHashMix(meshHash, reinterpret_cast<uint64_t>(mesh.indexBuffer.buffer));
        meshHash = shadowHashMix(meshHash, reinterpret_cast<uint64_t>(mesh.instanceBuffer.buffer));
        meshHash = shadowHashMix(meshHash, reinterpret_cast<uint64_t>(mesh.matIdBuffer.buffer));
        meshHash = shadowHashMix(meshHash, reinterpret_cast<uint64_t>(mesh.uvBuffer.buffer));
        meshHash = shadowHashMix(meshHash, mesh.vertexCount);
        meshHash = shadowHashMix(meshHash, mesh.indexCount);
        meshHash = shadowHashMix(meshHash, mesh.instanceCount);
        meshHash = shadowHashMix(meshHash, mesh.firstInstance);
        meshHash = shadowHashMix(meshHash, mesh.matIdsHash);
        meshHash = shadowHashMix(meshHash, mesh.shadowGeometryRevision);
        if (mesh.terrainGrid) {
            meshHash = shadowHashMix(meshHash, terrainOptions.revision);
        }
        if (mesh.hasSkinning) {
            const uint64_t generation = mesh.rasterSkinPaletteGeneration
                ? mesh.rasterSkinPaletteGeneration : m_rasterSkinGeneration;
            meshHash = shadowHashMix(meshHash, generation);
            // Never reject a pose from its bind box. Multiple instances and
            // unavailable bone data fall back to drawing without a bounds test.
            if (mesh.instanceIndices.size() == 1 && !mesh.isScatterGroup &&
                !mesh.isScatterProxy && mesh.instanceIndices.front() < m_rasterInstances.size()) {
                const auto& instance = m_rasterInstances[mesh.instanceIndices.front()];
                caster.cullable = mesh.shadowSkinWorldBounds(instance.transform, caster.bounds);
            }
        }
        uint64_t localMeshHash = meshHash;
        caster.localBase = meshHash;
        if (scatterEnvelopeCandidate(mesh)) {
            auto envIt = state->scatterEnvelopes.find(meshKey);
            if (envIt != state->scatterEnvelopes.end() && envIt->second.usable &&
                envIt->second.firstInstance == mesh.firstInstance &&
                envIt->second.indices.size() == mesh.instanceIndices.size()) {
                caster.envelope = &envIt->second;
            }
        }
        auto cacheIt = state->meshShadowCache.find(meshKey);
        if (cacheIt != state->meshShadowCache.end()) {
            meshHash = shadowHashMix(meshHash, cacheIt->second.instanceHash);
            localMeshHash = shadowHashMix(localMeshHash, cacheIt->second.localHash);
            caster.maxInstanceDiagonal = cacheIt->second.maxInstanceDiagonal;
            if (cacheIt->second.boundsValid) {
                caster.bounds = cacheIt->second.bounds;
                if (mesh.isScatterGroup || mesh.isScatterProxy) {
                    caster.localOnlyBounds = true;
                } else {
                    caster.cullable = true;
                }
            }
        }
        if (mesh.isScatterGroup && !mesh.isScatterProxy && mesh.scatterGroupId >= 0) {
            if (const InstanceGroup* group =
                    InstanceManager::getInstance().getGroup(mesh.scatterGroupId);
                group && !group->transient) {
                const float radius =
                    caster.maxInstanceDiagonal > 0.0f ? (0.5f * caster.maxInstanceDiagonal) : 0.0f;
                caster.shadowPolicy =
                    ScatterShadowPolicy::resolve(group->shadow, group->wind_settings.enabled, radius);
                caster.hasShadowPolicy = true;
                caster.windSway = group->wind_settings.enabled &&
                                  FoliageWindSystem::isRasterGpuWindEnabled();
                const uint64_t polSig = ScatterShadowPolicy::signature(0ull, caster.shadowPolicy);
                meshHash = shadowHashMix(meshHash, polSig);
                localMeshHash = shadowHashMix(localMeshHash, polSig);
                caster.localBase = shadowHashMix(caster.localBase, polSig);
            }
        }
        caster.contentHash = shadowHashMix(meshHash, uint64_t(caster.alpha));
        caster.localHash = shadowHashMix(localMeshHash, uint64_t(caster.alpha));
        caster.localBase = shadowHashMix(caster.localBase, uint64_t(caster.alpha));
        {
            auto [it, inserted] = g_shadowLastCasterContent.try_emplace(&mesh, caster.contentHash);
            if (!inserted && it->second != caster.contentHash) {
                caster.contentChanged = true;
                it->second = caster.contentHash;
            }
            auto [lit, linserted] = g_shadowLastCasterLocal.try_emplace(&mesh, caster.localHash);
            if (!linserted && lit->second != caster.localHash) {
                caster.localChanged = true;
                lit->second = caster.localHash;
            }
        }
        caster.dynamic = mesh.hasSkinning || mesh.isScatterGroup || mesh.isScatterProxy ||
                         caster.cameraCulled || caster.alpha || !globalInstances;
        if (!caster.dynamic && state->staticDepth.depth.buffer) {
            // A rigid mesh can start moving at any time. Exclude it immediately
            // from the static signature, including the tile it just left.
            auto& motion = state->motion[meshKey];
            if (motion.lastHash && motion.lastHash != caster.contentHash) {
                motion.movingFrames = 60;
            }
            motion.lastHash = caster.contentHash;
            if (motion.movingFrames > 0) {
                --motion.movingFrames;
                caster.dynamic = true;
            }
        }
        casters.push_back(caster);
    }
    {
        // ★★ Derived LOD levels (LOD1, LOD2, proxy card) own no instances, so
        //   they have no bounds and no instance diagonal of their own: they
        //   used to escape the small-caster cull that their owner gets. They
        //   inherit both from the owner here.
        std::unordered_map<const RasterMeshBuffer*, const ShadowCaster*> ownerCaster;
        for (const ShadowCaster& caster : casters) {
            if (!caster.mesh->isScatterProxy) ownerCaster[caster.mesh] = &caster;
        }
        for (ShadowCaster& caster : casters) {
            const RasterMeshBuffer& m = *caster.mesh;
            if (!m.isScatterProxy || m.scatterLodOwnerKey.empty()) continue;
            auto ownerIt = m_rasterMeshes.find(m.scatterLodOwnerKey);
            if (ownerIt == m_rasterMeshes.end()) continue;
            caster.lodOwner = &ownerIt->second;
            auto oc = ownerCaster.find(caster.lodOwner);
            if (oc == ownerCaster.end()) continue;
            caster.maxInstanceDiagonal = oc->second->maxInstanceDiagonal;
            caster.bounds = oc->second->bounds;
            caster.cullable = oc->second->cullable;
            caster.localOnlyBounds = oc->second->localOnlyBounds;
            caster.shadowPolicy = oc->second->shadowPolicy;
            caster.hasShadowPolicy = oc->second->hasShadowPolicy;
            caster.windSway = oc->second->windSway;
        }
        // Owners first: a cascade decides per owner whether it draws its
        // instances directly (Ranges), and its levels look that decision up.
        std::stable_partition(casters.begin(), casters.end(),
                              [](const ShadowCaster& c) { return c.lodOwner == nullptr; });
    }
    {
        // A level's draw list is written by its owner's camera cull. Where the
        // owner draws its own in-reach instances at full detail, the level
        // would only add the camera-dependent far instances again.
        std::unordered_set<const RasterMeshBuffer*> skippedProxies;
        for (const ShadowCaster& caster : casters) {
            if (!caster.envelope) continue;
            const std::string* levelKeys[3] = {&caster.mesh->lodMeshKeys[0],
                                               &caster.mesh->lodMeshKeys[1],
                                               &caster.mesh->proxyMeshKey};
            for (const std::string* levelKey : levelKeys) {
                if (levelKey->empty()) continue;
                auto levelIt = m_rasterMeshes.find(*levelKey);
                if (levelIt != m_rasterMeshes.end()) skippedProxies.insert(&levelIt->second);
            }
        }
        if (!skippedProxies.empty()) {
            for (ShadowCaster& caster : casters) {
                caster.localSkip = skippedProxies.count(caster.mesh) != 0;
            }
        }
    }

    const uint64_t shadowFrame = g_shadowDirtyStats.frames + 1; // incremented below, before any use
    // The scatter subset one local face draws for one envelope caster. Built
    // only when the face (matrix/influence) or the envelope generation changes;
    // its content hash is refreshed only when an instance's local hash moved.
    static constexpr size_t kMaxScatterRuns = 256;
    auto scatterSubset = [&](const ShadowCaster& caster, const ShadowFrustum& frustum,
                             const ShadowView& view)
        -> const MaterialPreviewShadowResources::ScatterFaceSubset* {
        const auto& env = *caster.envelope;
        if (!env.unionValid) return nullptr;
        // Whole group out of reach: no map entry needed.
        if (frustum.rejects(env.unionBox) ||
            (view.hasInfluence && !LightInfluence::overlaps(view.influence, env.unionBox))) {
            return nullptr;
        }
        const uint64_t key = shadowHashMix(view.scatterFaceKey, env.keyHash);
        auto& subset = state->scatterFaces[key];
        subset.lastUsedFrame = shadowFrame;
        bool rebuilt = false;
        if (subset.envelopeGeneration != env.generation) {
            // Only the previous generation can be carried over: if every
            // instance that moved (old and new envelope) stays out of this
            // face's reach, the subset is still exact.
            bool rebuild = true;
            if (subset.envelopeGeneration != 0 &&
                subset.envelopeGeneration == env.prevGeneration && env.changedRegionValid) {
                const bool touches = !frustum.rejects(env.changedRegion) &&
                    (!view.hasInfluence || LightInfluence::overlaps(view.influence, env.changedRegion));
                rebuild = touches;
            }
            subset.envelopeGeneration = env.generation;
            if (rebuild) {
                rebuilt = true;
                subset.positions.clear();
                subset.runs.clear();
                const uint32_t n = static_cast<uint32_t>(env.boxes.size());
                for (uint32_t i = 0; i < n; ++i) {
                    const AABB& box = env.boxes[i];
                    if (!boxDrawable(box)) continue;
                    if (view.hasInfluence && !LightInfluence::overlaps(view.influence, box)) continue;
                    if (frustum.rejects(box)) continue;
                    subset.positions.push_back(i);
                    const uint32_t slot = env.firstInstance + i;
                    if (!subset.runs.empty() &&
                        subset.runs.back().first + subset.runs.back().count == slot) {
                        ++subset.runs.back().count;
                    } else {
                        subset.runs.push_back({slot, 1u});
                    }
                }
                // Too fragmented for direct draws: one run over the kept span. Extra
                // instances in it are outside this face's reach (clipped, or outside
                // the influence box, where they cannot shadow a lit receiver), so the
                // drawn depth that matters is the same and still camera-independent.
                if (subset.runs.size() > kMaxScatterRuns) {
                    const uint32_t first = subset.runs.front().first;
                    const uint32_t last = subset.runs.back().first + subset.runs.back().count;
                    subset.runs.assign(1, {first, last - first});
                }
            }
        }
        if (subset.positions.empty()) {
            subset.hashValid = false; // not a caster of this face at all
            return nullptr;
        }
        if (rebuilt || !subset.hashValid || subset.hashLocalVersion != env.localVersion) {
            uint64_t hash = 1469598103934665603ull;
            for (uint32_t i : subset.positions) {
                hash = shadowHashMix(hash, uint64_t(i));
                hash = shadowHashMix(hash, env.localHashes[i]);
            }
            hash = shadowHashMix(hash, uint64_t(subset.positions.size()));
            if (subset.hashValid && hash != subset.hash) subset.changedFrame = shadowFrame;
            subset.hash = hash;
            subset.hashValid = true;
            subset.hashLocalVersion = env.localVersion;
        }
        return &subset;
    };
    // Per-instance scatter path: local faces only, envelope casters only.
    auto perInstance = [](const ShadowCaster& caster, const ShadowView& view) {
        return view.perspective && caster.envelope != nullptr;
    };
    // Static/dynamic split membership PER VIEW. A scatter subset on a local
    // face is identified by subset->hash, which already follows the group's
    // local-shadow policy (Rigid ignores wind sway), so an unchanged subset is
    // exactly as cacheable as opaque static depth. It used to stay dynamic
    // (isScatterGroup), so one animated character inside a spot light redrew
    // the light's whole meadow every frame: RoadValley, 5 spots dirtied by
    // NPCs, 24k scatter instances / 13.6M triangles per frame.
    // Signature pass and draw pass must call this with the same arguments.
    auto dynamicIn = [&perInstance](const ShadowCaster& caster, const ShadowView& view) {
        if (!caster.dynamic) return false;
        return !(perInstance(caster, view) && !caster.mesh->hasSkinning);
    };

    // Single caster-set test shared by the signature pass and the draw pass, so
    // what is hashed is exactly what is drawn. Scatter bounds apply to local
    // (perspective) faces only; directional cascades are left as they were.
    // Sun cascades after the nearest one: casters too small to resolve
    // (ShadowCascadeTuning::small_caster_texels). Part of casterRejected, so
    // the tile signature and the draw agree on the caster set.
    const float smallCasterTexels = g_shadowCascadeTuning.small_caster_texels;
    auto smallInCascade = [smallCasterTexels](const ShadowCaster& caster, const ShadowView& view) {
        return !view.perspective && view.ordinal > 0 &&
               ShadowCascadePolicy::smallCaster(caster.maxInstanceDiagonal, view.texelWorld,
                                                smallCasterTexels);
    };
    auto casterRejected = [&](const ShadowCaster& caster, const ShadowFrustum& frustum,
                              const ShadowView& view) {
        if (caster.hasShadowPolicy &&
            ScatterShadowPolicy::rejectsView(caster.shadowPolicy, view.perspective, view.ordinal)) {
            return true;
        }
        if (view.perspective && caster.localSkip) return true;
        if (smallInCascade(caster, view)) return true;
        if (perInstance(caster, view)) return scatterSubset(caster, frustum, view) == nullptr;
        if (!(caster.cullable || (caster.localOnlyBounds && view.perspective))) return false;
        if (frustum.rejects(caster.bounds)) return true;
        return view.hasInfluence && !LightInfluence::overlaps(view.influence, caster.bounds);
    };

    struct DirtyShadowView {
        const ShadowView* view = nullptr;
        ShadowFrustum frustum;
        bool split;
        bool restore;
    };
    rtperf::recordFast("shadow.atlas.casters", std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - recordStart).count());
    const auto wildlife = state->fauna.prepare(m_camera.origin, m_device->getDevice(),
        state->renderPass, m_interactiveViewport.materialPreviewPipelineLayout, state->shaderDir,
        m_device->getPhysicalDevice(), 0.5f * m_interactiveViewport.height /
        std::tan(std::clamp(m_camera.fov, 1.f, 179.f) * 0.00872664626f));
    state->cascadeRanges.frame = shadowFrame;
    ForestShadow::Plan<ShadowCascadePolicy::Ranges> forest(state->cascadeRanges);
    std::vector<DirtyShadowView> dirtyViews;
    std::vector<VkBufferImageCopy> stores;
    std::vector<VkBufferImageCopy> restores;
    {
        const bool cacheEnabled = shadowCacheEnabled();
        // Opacity (scalar and textured) decides what the alpha pipeline discards.
        if (!state->cachedMaterialsHashValid ||
            wasShadowCacheDirty ||
            m_interactiveViewport.dirty ||
            state->cachedAccumulationEpoch != m_accumulationEpoch ||
            state->cachedMaterialsCount != m_cachedGpuMaterials.size() ||
            state->cachedBoundMatCount != m_interactiveViewport.materialPreviewBoundMaterialCount ||
            state->cachedTexArrayLen != m_interactiveViewport.materialPreviewTextureArrayLen ||
            state->cachedDescSet != m_interactiveViewport.materialPreviewDescSet) {
            state->cachedMaterialsHash = shadowHashMix(
                1469598103934665603ull,
                m_cachedGpuMaterials.data(),
                m_cachedGpuMaterials.size() * sizeof(m_cachedGpuMaterials[0]));
            state->cachedMaterialsHashValid = true;
            state->cachedAccumulationEpoch = m_accumulationEpoch;
            state->cachedMaterialsCount = m_cachedGpuMaterials.size();
            state->cachedBoundMatCount = m_interactiveViewport.materialPreviewBoundMaterialCount;
            state->cachedTexArrayLen = m_interactiveViewport.materialPreviewTextureArrayLen;
            state->cachedDescSet = m_interactiveViewport.materialPreviewDescSet;
        }

        uint64_t baseSignature = 1469598103934665603ull;
        baseSignature = shadowHashMix(baseSignature, state->frameTileSize);
        baseSignature = shadowHashMix(baseSignature, state->frameTilesPerRow);
        baseSignature = shadowHashMix(baseSignature, rasterHistoryGeneration());
        baseSignature = shadowHashMix(baseSignature, gpuCull ? 1u : 0u);
        baseSignature = shadowHashMix(baseSignature, globalInstances ? 1u : 0u);
        // Only opaque, direct, global-instance draws enter the depth snapshot.
        // Their shader reads no material descriptors, camera or compacted lists.
        const uint64_t staticBase = baseSignature;
        baseSignature = shadowHashMix(baseSignature, state->cachedMaterialsHash);
        baseSignature = shadowHashMix(baseSignature, m_interactiveViewport.materialPreviewBoundMaterialCount);
        baseSignature = shadowHashMix(baseSignature, m_interactiveViewport.materialPreviewTextureArrayLen);
        baseSignature = shadowHashMix(baseSignature,
            reinterpret_cast<uint64_t>(m_interactiveViewport.materialPreviewDescSet));

        // Instrumentation: which base input moved this frame.
        {
            const uint64_t descSet = reinterpret_cast<uint64_t>(m_interactiveViewport.materialPreviewDescSet);
            if (g_shadowLastBaseValid) {
                if (g_shadowLastMaterialsHash != state->cachedMaterialsHash) ++g_shadowDirtyStats.materialsHashChanges;
                if (g_shadowLastGeometryGeneration != rasterHistoryGeneration()) ++g_shadowDirtyStats.geometryGenerationChanges;
                if (g_shadowLastDescSet != descSet) ++g_shadowDirtyStats.descSetChanges;
            }
            g_shadowLastMaterialsHash = state->cachedMaterialsHash;
            g_shadowLastGeometryGeneration = rasterHistoryGeneration();
            g_shadowLastDescSet = descSet;
            g_shadowLastBaseValid = true;
            ++g_shadowDirtyStats.frames;
        }
        std::unordered_set<const std::string*> changedCastersThisFrame;
        // (gpu light index, caster key) pairs, de-duplicated across the light's faces.
        std::set<std::pair<uint32_t, const std::string*>> invalidatedByThisFrame;
        // Scatter instances in each evaluated local light's face subsets.
        std::unordered_map<uint32_t, uint64_t> scatterInstancesByLight;

        // A fresh atlas image holds nothing: forget every tile.
        if (state->atlasLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
            state->tileSignatures.size() != state->frameTileCapacity) {
            g_shadowTileParts.assign(state->frameTileCapacity, ShadowTileParts{});
            state->tileSignatures.assign(state->frameTileCapacity, 0ull);
            state->tileViewKeys.assign(state->frameTileCapacity, 0ull);
            state->staticDepth.reset(state->frameTileCapacity, state->frameTileSize);
            state->cascadePolicy.tiles.assign(state->frameTileCapacity, {});
        }

        const bool hasSpheres = m_rayFusionSpheres && m_rayFusionSpheres->hasSpheres();
        Vec3 sphereMin, sphereMax;
        const bool hasSphereBounds = hasSpheres && m_rayFusionSpheres->bounds(sphereMin, sphereMax);
        const AABB sphereBox = hasSphereBounds ? AABB(sphereMin, sphereMax) : AABB{};

        for (const ShadowView& view : state->views) {
            ++state->lastFrameStats.totalViews;
            RasterShadowLightStats* lightStats =
                (view.lightStatsIndex < state->lastFrameStats.lights.size())
                    ? &state->lastFrameStats.lights[view.lightStatsIndex]
                    : nullptr;
            if (view.skipRedraw) {
                continue;
            }
            if (view.tile >= state->tileSignatures.size()) continue;
            // Irrelevant light (no visible pixel inside its influence): leave
            // the tile alone if it already holds this view. A move of its
            // casters is caught by the signature once the light matters again.
            if (view.skipIfCurrent && cacheEnabled &&
                view.tile < state->tileViewKeys.size() &&
                state->tileViewKeys[view.tile] == shadowViewKey(view.viewProj, view.tile)) {
                if (lightStats) ++lightStats->cachedFaces;
                ++state->lastFrameStats.cachedViews;
                continue;
            }

            ShadowFrustum frustum(view.viewProj);
            uint64_t tileSignature = shadowHashMix(baseSignature, &view.viewProj, sizeof(view.viewProj));
            tileSignature = shadowHashMix(tileSignature, view.tile);
            bool viewCameraDependent = !globalInstances;
            uint64_t staticKey = shadowHashMix(staticBase, &view.viewProj, sizeof(view.viewProj));
            staticKey = shadowHashMix(staticKey, view.tile);
            bool hasStatic = false;
            ShadowCascadePolicy::Work staticWork;
            bool hasDynamic = false;
            auto& history = state->cascadePolicy.tiles[view.tile];
            const unsigned period = cacheEnabled ? view.period : 1u;
            ShadowTileParts parts;
            parts.valid = true;
            parts.view = shadowHashMix(1469598103934665603ull, &view.viewProj, sizeof(view.viewProj));
            parts.base = baseSignature;
            parts.casterSet = 1469598103934665603ull;
            parts.casterContent = 1469598103934665603ull;
            parts.scatter = 1469598103934665603ull;
            parts.spheres = 1469598103934665603ull;
            parts.camera = 1469598103934665603ull;

            uint64_t viewScatterInstances = 0;
            const float windClock = FoliageWindSystem::currentWindTime();
            for (const ShadowCaster& caster : casters) {
                // A caster joins a face's set only if it can touch that face's
                // frustum (which ends at far_z) AND the light's influence volume.
                // Scatter groups on local faces: only the instances that can.
                const bool instanced = perInstance(caster, view);
                const MaterialPreviewShadowResources::ScatterFaceSubset* subset = nullptr;
                if (instanced) {
                    subset = scatterSubset(caster, frustum, view);
                    if (!subset) continue;
                    viewScatterInstances += subset->positions.size();
                } else if (casterRejected(caster, frustum, view)) {
                    continue;
                }
                // Local faces hash the policy-aware content (of the subset for
                // scatter); sun cascades keep the full content hash.
                const uint64_t casterHash = instanced
                    ? shadowHashMix(caster.localBase, subset->hash)
                    : (view.perspective ? caster.localHash : caster.contentHash);
                parts.casterSet = shadowHashMix(parts.casterSet, reinterpret_cast<uint64_t>(caster.mesh));
                parts.casterContent = shadowHashMix(parts.casterContent, casterHash);
                ShadowCascadePolicy::changed(view.cascade, *caster.mesh, caster.contentChanged);
                tileSignature = shadowHashMix(tileSignature, casterHash);
                const bool planned = forest.prepare(caster, view, m_rasterInstances, frustum,
                    globalInstances && m_rasterGlobalInstBuf->isReady()
                        ? m_rasterGlobalInstBuf->capacity() : 0u, m_rasterMeshes, parts.view);
                tileSignature = shadowHashMix(tileSignature, planned ? 1u : 0u);
                if (caster.windSway && !forest.restPose(planned, view)) {
                    // The sway is evaluated on the GPU from the wind clock: a
                    // tile holding swaying foliage is stale once it advances.
                    // Middle/far cascades still keep it for their period
                    // (ShadowCascadePolicy::reuse), so they sway at a lower rate.
                    tileSignature = shadowHashMix(tileSignature, &windClock, sizeof(windClock));
                    parts.casterContent = shadowHashMix(parts.casterContent, &windClock, sizeof(windClock));
                }
                if (dynamicIn(caster, view)) {
                    hasDynamic = true;
                } else {
                    hasStatic = true;
                    staticWork.add(caster.trianglesPerInstance, caster.mesh->instanceCount);
                    staticKey = shadowHashMix(staticKey, casterHash);
                }
                // The per-instance subset is drawn from the global buffer: no
                // camera-culled list, so the face does not follow the camera.
                if (caster.cameraCulled && !instanced && !planned) {
                    viewCameraDependent = true;
                    tileSignature = shadowHashMix(tileSignature, caster.mesh->cullDrawSlot);
                    tileSignature = shadowHashMix(tileSignature, caster.mesh->cullOutBase);
                    tileSignature = shadowHashMix(tileSignature, caster.mesh->lastScatterTriangleTarget);
                    parts.scatter = shadowHashMix(parts.scatter, caster.mesh->cullDrawSlot);
                    parts.scatter = shadowHashMix(parts.scatter, caster.mesh->cullOutBase);
                    parts.scatter = shadowHashMix(parts.scatter, caster.mesh->lastScatterTriangleTarget);
                }
            }
            if (view.perspective && lightStats) {
                scatterInstancesByLight[lightStats->gpuLightIndex] += viewScatterInstances;
            }
            if (wildlife && view.cascade && view.ordinal == 0) {
                hasDynamic = true;
                tileSignature = shadowHashMix(tileSignature, wildlife);
            }
            if (hasSpheres && (!hasSphereBounds ||
                               (!frustum.rejects(sphereBox) &&
                                (!view.hasInfluence ||
                                 LightInfluence::overlaps(view.influence, sphereBox))))) {
                hasDynamic = true;
                tileSignature = shadowHashMix(tileSignature, m_rayFusionSpheres->version());
                tileSignature = shadowHashMix(tileSignature,
                    static_cast<uint64_t>(m_rayFusionSpheres->sphereCount()));
                parts.spheres = shadowHashMix(parts.spheres, m_rayFusionSpheres->version());
                parts.spheres = shadowHashMix(parts.spheres,
                    static_cast<uint64_t>(m_rayFusionSpheres->sphereCount()));
            }
            if (viewCameraDependent) {
                tileSignature = shadowHashMix(tileSignature, m_rasterFrustumRevision);
                tileSignature = shadowHashMix(tileSignature, &m_camera.origin, sizeof(m_camera.origin));
                tileSignature = shadowHashMix(tileSignature, &m_camera.lookAt, sizeof(m_camera.lookAt));
                parts.camera = shadowHashMix(parts.camera, m_rasterFrustumRevision);
                parts.camera = shadowHashMix(parts.camera, &m_camera.origin, sizeof(m_camera.origin));
                parts.camera = shadowHashMix(parts.camera, &m_camera.lookAt, sizeof(m_camera.lookAt));
            }
            if (tileSignature == 0ull) tileSignature = 1ull; // 0 means "nothing drawn"
            const bool exact = cacheEnabled && state->tileSignatures[view.tile] == tileSignature;
            if (ShadowCascadePolicy::reuse(history, view.cascade, period, g_shadowDirtyStats.frames,
                                           exact, parts, view.tile)) {
                ++state->lastFrameStats.cachedViews;
                if (lightStats) ++lightStats->cachedFaces;
                continue;
            }
            state->tileSignatures[view.tile] = tileSignature;
            if (view.tile < g_shadowTileParts.size()) {
                countShadowDirtyReasons(g_shadowDirtyStats.all, g_shadowTileParts[view.tile], parts);
                if (!view.perspective)
                    countShadowDirtyReasons(g_shadowDirtyStats.directional, g_shadowTileParts[view.tile], parts);
                g_shadowTileParts[view.tile] = parts;
                for (const ShadowCaster& caster : casters) {
                    if (!caster.key) continue;
                    if (perInstance(caster, view)) {
                        // Changed = this face's own subset changed this frame.
                        const auto* subset = scatterSubset(caster, frustum, view);
                        if (!subset || subset->changedFrame != shadowFrame) continue;
                    } else {
                        const bool changed = view.perspective ? caster.localChanged : caster.contentChanged;
                        if (!changed) continue;
                        if (casterRejected(caster, frustum, view)) continue;
                    }
                    changedCastersThisFrame.insert(caster.key);
                    if (view.perspective && lightStats) {
                        invalidatedByThisFrame.emplace(lightStats->gpuLightIndex, caster.key);
                    }
                }
            }
            if (view.tile < state->tileViewKeys.size())
                state->tileViewKeys[view.tile] = shadowViewKey(view.viewProj, view.tile);
            ++state->lastFrameStats.dirtyViews;
            if (lightStats) ++lightStats->dirtyFaces;
            const bool split = cacheEnabled && hasStatic && hasDynamic &&
                view.tile < state->staticDepth.signatures.size() &&
                (view.perspective || (staticWork.enabled(state->frameTileSize) &&
                    ShadowCascadePolicy::admit(history, staticKey,
                                               state->staticDepth.signatures[view.tile])));
            bool restore = false;
            if (split) {
                auto& saved = state->staticDepth.signatures[view.tile];
                restore = saved != 0 && saved == staticKey;
                saved = staticKey;
                auto& copies = restore ? restores : stores;
                copies.push_back(RasterShadowDepthCache::region(
                    view.tile, state->frameTileSize, state->frameTilesPerRow));
            }
            ShadowCascadePolicy::record(view.cascade, split, restore, state->frameTileSize);
            dirtyViews.push_back({&view, frustum, split, restore});
        }
        for (const std::string* key : changedCastersThisFrame) ++g_shadowChangedCasterCounts[*key];
        for (const auto& [lightIndex, key] : invalidatedByThisFrame)
            ++g_shadowLightInvalidatedBy[lightIndex][*key];
        for (const auto& [lightIndex, count] : scatterInstancesByLight)
            g_shadowLightScatterInstances[lightIndex] = count;
        // Forget face subsets of views that no longer exist (moving lights,
        // removed meshes). An irrelevant light's faces are not evaluated, so
        // its subsets may be rebuilt once when it matters again.
        if ((shadowFrame % 64u) == 0u) state->cascadeRanges.trim();
        if ((shadowFrame % 64u) == 0u || state->scatterFaces.size() > 8192u) {
            for (auto it = state->scatterFaces.begin(); it != state->scatterFaces.end();) {
                it = (it->second.lastUsedFrame + 120u < shadowFrame)
                    ? state->scatterFaces.erase(it) : std::next(it);
            }
        }
        if (dirtyViews.empty()) {
            g_shadowAtlasDrawnLastRecord = false;
            return;
        }
        g_shadowAtlasDrawnLastRecord = true;
    }

    RTPERF_SCOPE("shadow.atlas.draw");
    VkImageMemoryBarrier toDepth{};
    toDepth.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toDepth.oldLayout = state->atlasLayout;
    toDepth.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toDepth.srcAccessMask = state->atlasLayout == VK_IMAGE_LAYOUT_GENERAL ? 0u : VK_ACCESS_SHADER_READ_BIT;
    toDepth.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toDepth.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDepth.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toDepth.image = state->atlas.image;
    toDepth.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    toDepth.subresourceRange.levelCount = 1;
    toDepth.subresourceRange.layerCount = 1;
    const VkPipelineStageFlags atlasSourceStage =
        state->atlasLayout == VK_IMAGE_LAYOUT_GENERAL
            ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
            : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    constexpr VkPipelineStageFlags depthStages =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    vkCmdPipelineBarrier(cmd, atlasSourceStage, depthStages, 0,
                         0, nullptr, 0, nullptr, 1, &toDepth);

    VkClearValue clearValue{};
    clearValue.depthStencil = {1.0f, 0u};

    RayFusionDrawPush push{};
    push.materialMeta[0] = boundMatCount;
    push.materialMeta[3] = m_interactiveViewport.materialPreviewTextureArrayLen;
    auto drawTile = [&](const DirtyShadowView& dirtyEntry, bool overlay) {
        const ShadowView& shadowView = *dirtyEntry.view;
        const ShadowFrustum& frustum = dirtyEntry.frustum;
        RasterShadowLightStats* lightStats =
            (shadowView.lightStatsIndex < state->lastFrameStats.lights.size())
                ? &state->lastFrameStats.lights[shadowView.lightStatsIndex]
                : nullptr;
        const uint32_t tileX = shadowView.tile % state->frameTilesPerRow;
        const uint32_t tileY = shadowView.tile / state->frameTilesPerRow;
        const uint32_t areaX = (std::min)(tileX * state->frameTileSize, state->atlasSize);
        const uint32_t areaY = (std::min)(tileY * state->frameTileSize, state->atlasSize);
        const uint32_t areaW = (std::min)(state->frameTileSize, state->atlasSize - areaX);
        const uint32_t areaH = (std::min)(state->frameTileSize, state->atlasSize - areaY);
        if (areaW == 0u || areaH == 0u) {
            return;
        }

        VkRenderPassBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        begin.renderPass = overlay ? state->staticDepth.loadPass : state->renderPass;
        begin.framebuffer = state->framebuffer;
        begin.renderArea = {{static_cast<int32_t>(areaX), static_cast<int32_t>(areaY)},
                            {areaW, areaH}};
        begin.clearValueCount = 1;
        begin.pClearValues = &clearValue;
        vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdSetDepthBias(cmd, 1.25f, 0.0f, 1.75f);

        VkViewport viewport{};
        viewport.x = static_cast<float>(areaX);
        viewport.y = static_cast<float>(areaY);
        viewport.width = static_cast<float>(areaW);
        viewport.height = static_cast<float>(areaH);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        const VkRect2D scissor = begin.renderArea;
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        matrixToGL(shadowView.viewProj, push.viewProj);
        vkCmdPushConstants(cmd, m_interactiveViewport.materialPreviewPipelineLayout,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(push), &push);

        VkPipeline boundPipeline = VK_NULL_HANDLE;
        bool descBound = false;
        auto resolveShadowDrawMesh = [&](const RasterMeshBuffer& owner,
                                         const ShadowCaster& caster,
                                         const ShadowView& view) -> const RasterMeshBuffer& {
            if (!caster.hasShadowPolicy || owner.isScatterProxy) {
                return owner;
            }
            const int targetLevel = ScatterShadowPolicy::targetShadowLodLevel(
                caster.shadowPolicy, view.perspective, view.ordinal);
            for (int lv = targetLevel; lv >= 1; --lv) {
                const std::string& key = owner.lodMeshKeys[static_cast<size_t>(lv - 1)];
                if (key.empty()) {
                    continue;
                }
                auto it = m_rasterMeshes.find(key);
                if (it != m_rasterMeshes.end() && it->second.vertexBuffer.buffer &&
                    it->second.vertexCount > 0u) {
                    return it->second;
                }
            }
            return owner;
        };
        // Owners that drew their instances directly (Ranges) in this cascade.
        // Their LOD levels must not draw the camera-culled share again.
        std::unordered_set<const RasterMeshBuffer*> directOwners;
        for (const ShadowCaster& caster : casters) {
            const bool casterDynamic = dynamicIn(caster, shadowView);
            if (dirtyEntry.split && casterDynamic != overlay) {
                continue;
            }
            if (shadowView.cascade && caster.lodOwner &&
                directOwners.count(caster.lodOwner) != 0) {
                continue;
            }
            if (shadowView.cascade && smallInCascade(caster, shadowView)) {
                ++shadowView.cascade->skipped_small_casters;
                shadowView.cascade->skipped_small_instances += caster.mesh->instanceCount;
                continue;
            }
            if (casterRejected(caster, frustum, shadowView)) continue;
            const RasterMeshBuffer& mesh = *caster.mesh;
            if (perInstance(caster, shadowView)) {
                // Local face, scatter group: draw the face's instance subset as
                // runs of global instance slots (camera-independent).
                const auto* subset = scatterSubset(caster, frustum, shadowView);
                if (!subset || subset->runs.empty() || !mesh.vertexBuffer.buffer) continue;
                const RasterMeshBuffer& drawMesh = resolveShadowDrawMesh(mesh, caster, shadowView);
                const VkBuffer globalBuffer = static_cast<VkBuffer>(m_rasterGlobalInstBuf->vkBuffer());
                if (!globalBuffer) continue;
                const VkDeviceSize zeroOffset = 0;
                const VkPipeline targetPipeline = caster.alpha ? state->alphaPipeline : state->opaquePipeline;
                if (targetPipeline != boundPipeline) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, targetPipeline);
                    boundPipeline = targetPipeline;
                }
                if (caster.alpha) {
                    if (!descBound) {
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                m_interactiveViewport.materialPreviewPipelineLayout,
                                                0, 1, &m_interactiveViewport.materialPreviewDescSet,
                                                0, nullptr);
                        descBound = true;
                    }
                    const VkBuffer buffers[5] = {
                        drawMesh.vertexBuffer.buffer,
                        drawMesh.normalBuffer.buffer ? drawMesh.normalBuffer.buffer : drawMesh.vertexBuffer.buffer,
                        drawMesh.matIdBuffer.buffer ? drawMesh.matIdBuffer.buffer : drawMesh.vertexBuffer.buffer,
                        globalBuffer,
                        drawMesh.uvBuffer.buffer ? drawMesh.uvBuffer.buffer : drawMesh.vertexBuffer.buffer};
                    const VkDeviceSize offsets[5] = {0, 0, 0, 0, 0};
                    vkCmdBindVertexBuffers(cmd, 0, 5, buffers, offsets);
                } else {
                    vkCmdBindVertexBuffers(cmd, 0, 1, &drawMesh.vertexBuffer.buffer, &zeroOffset);
                    vkCmdBindVertexBuffers(cmd, 3, 1, &globalBuffer, &zeroOffset);
                }
                const bool indexed = drawMesh.indexBuffer.buffer && drawMesh.indexCount > 0u;
                if (indexed) {
                    vkCmdBindIndexBuffer(cmd, drawMesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
                }
                const uint64_t drawTrisPerInstance = indexed
                    ? static_cast<uint64_t>(drawMesh.indexCount) / 3ull
                    : static_cast<uint64_t>(drawMesh.vertexCount) / 3ull;
                uint64_t drawnInstances = 0;
                for (const auto& run : subset->runs) {
                    if (indexed) {
                        vkCmdDrawIndexed(cmd, drawMesh.indexCount, run.count, 0, 0, run.first);
                    } else {
                        vkCmdDraw(cmd, drawMesh.vertexCount, run.count, 0, run.first);
                    }
                    drawnInstances += run.count;
                    ShadowCascadePolicy::draw(shadowView.cascade, casterDynamic,
                                              drawTrisPerInstance * run.count);
                }
                const uint32_t draws = static_cast<uint32_t>(subset->runs.size());
                const uint64_t casterTris = drawTrisPerInstance * drawnInstances;
                state->lastFrameStats.totalDrawCalls += draws;
                state->lastFrameStats.totalTriangles += casterTris;
                if (lightStats) {
                    lightStats->drawCalls += draws;
                    lightStats->triangles += casterTris;
                }
                continue;
            }
            ShadowCascadePolicy::Ranges ranges;
            // ★★★ No longer gated on the quality preset. Under any non-Full
            //   preset every cascade used to fall back to the camera-culled
            //   compaction -- all camera-visible instances in EVERY cascade,
            //   no light-frustum rejection -- measured as a 3x shadow atlas
            //   (1.59 -> 4.70 ms, RoadValley 2026-12-14). The owner's direct
            //   runs are exact; its LOD levels are skipped in this cascade
            //   (directOwners) while Ranges binds the policy's shadow LOD.
            const bool planned = forest.select(caster, shadowView, ranges);
            const bool direct = planned || (shadowView.cascade && caster.cameraCulled && globalInstances &&
                m_rasterGlobalInstBuf->isReady() &&
                state->cascadeRanges.get(shadowView.tile, &mesh, 1u,
                    shadowHashMix(1469598103934665603ull, &shadowView.viewProj,
                                  sizeof(shadowView.viewProj)) ^ m_rasterGlobalInstBuf->capacity(),
                    caster.contentHash, ranges, [&](ShadowCascadePolicy::Ranges& built) {
                        return built.select(mesh, m_rasterInstances, frustum,
                                            m_rasterGlobalInstBuf->capacity(),
                                            caster.trianglesPerInstance);
                    }));
            if (direct) directOwners.insert(caster.mesh);
            if (direct && !ranges.size) {
                continue;
            }
            const bool cullDriven = caster.cameraCulled && !direct;
            const RasterMeshBuffer& drawMesh =
                planned ? *ForestShadow::distantMesh(mesh, shadowView.ordinal, m_rasterMeshes) :
                direct ? resolveShadowDrawMesh(mesh, caster, shadowView) : mesh;
            VkBuffer instanceBuffer = cullDriven
                ? static_cast<VkBuffer>(m_rasterGpuCull->compactedInstanceBuffer())
                : ((m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf)
                    ? static_cast<VkBuffer>(m_rasterGlobalInstBuf->vkBuffer())
                    : drawMesh.instanceBuffer.buffer);
            if (!drawMesh.vertexBuffer.buffer || !instanceBuffer || drawMesh.vertexCount == 0u) continue;
            if (!direct && !cullDriven && drawMesh.instanceCount == 0u) continue;
            const VkDeviceSize instanceOffset = cullDriven
                ? static_cast<VkDeviceSize>(mesh.cullOutBase) * 64ull : 0ull;

            // Wind foliage always takes the alpha pipeline: only its vertex
            // shader (material_preview_shadow.vert) applies foliage wind and
            // has the wind tables bound; the opaque one draws the rest pose.
            const bool alpha = caster.alpha || caster.windSway || planned;
            // materialMeta.z = hierarchical wind LOD level + 1 for a direct
            // draw from the global instance buffer, whose matrices carry no
            // wind payload (raster_cull.comp packs it into the compacted copy
            // only). The shader then builds the payload from gl_InstanceIndex,
            // the same global slot index the cull uses. 0 = leave as is.
            uint32_t windLevel = 0u;
            if (direct && caster.windSway) {
                uint32_t level = 0u;
                if (&drawMesh != &mesh) {
                    level = 3u;  // proxy card unless it is LOD1/LOD2
                    for (uint32_t lv = 1u; lv <= 2u; ++lv) {
                        const std::string& key = mesh.lodMeshKeys[lv - 1u];
                        if (key.empty()) continue;
                        const auto it = m_rasterMeshes.find(key);
                        if (it != m_rasterMeshes.end() && &it->second == &drawMesh) level = lv;
                    }
                }
                windLevel = forest.restPose(planned, shadowView) ? 5u : level + 1u;
            }
            if (push.materialMeta[2] != windLevel) {
                push.materialMeta[2] = windLevel;
                vkCmdPushConstants(cmd, m_interactiveViewport.materialPreviewPipelineLayout,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   static_cast<uint32_t>(offsetof(RayFusionDrawPush, materialMeta) +
                                                         2u * sizeof(uint32_t)),
                                   sizeof(uint32_t), &push.materialMeta[2]);
            }
            const VkPipeline targetPipeline = alpha ? state->alphaPipeline : state->opaquePipeline;
            if (targetPipeline != boundPipeline) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, targetPipeline);
                boundPipeline = targetPipeline;
            }
            if (alpha && !descBound) {
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        m_interactiveViewport.materialPreviewPipelineLayout,
                                        0, 1, &m_interactiveViewport.materialPreviewDescSet,
                                        0, nullptr);
                descBound = true;
            }
            if (alpha) {
                const VkBuffer buffers[5] = {
                    drawMesh.vertexBuffer.buffer,
                    drawMesh.normalBuffer.buffer ? drawMesh.normalBuffer.buffer : drawMesh.vertexBuffer.buffer,
                    drawMesh.matIdBuffer.buffer ? drawMesh.matIdBuffer.buffer : drawMesh.vertexBuffer.buffer,
                    instanceBuffer,
                    drawMesh.uvBuffer.buffer ? drawMesh.uvBuffer.buffer : drawMesh.vertexBuffer.buffer};
                const VkDeviceSize offsets[5] = {0, 0, 0, instanceOffset, 0};
                vkCmdBindVertexBuffers(cmd, 0, 5, buffers, offsets);
            } else {
                // opaquePipeline only declares vertex input bindings 0 (position)
                // and 3 (instance transform).
                const VkDeviceSize zeroOffset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &drawMesh.vertexBuffer.buffer, &zeroOffset);
                vkCmdBindVertexBuffers(cmd, 3, 1, &instanceBuffer, &instanceOffset);
            }
            if (!direct && !cullDriven &&
                TerrainRaster::active(mesh, m_rasterInstances, terrainOptions)) {
                TerrainRaster::shadowDraw(cmd, mesh, m_rasterInstances, shadowView.viewProj,
                    state->frameTileSize, terrainOptions, m_rasterUseGlobalInstBuffer ?
                    mesh.firstInstance : 0u, state->lastFrameStats, lightStats,
                    [&](uint32_t tris) {
                        ShadowCascadePolicy::draw(shadowView.cascade, casterDynamic, tris);
                    });
                continue;
            }
            if (direct) {
                const uint64_t drawTrisPerInstance =
                    (drawMesh.indexBuffer.buffer && drawMesh.indexCount > 0u)
                        ? static_cast<uint64_t>(drawMesh.indexCount) / 3ull
                        : static_cast<uint64_t>(drawMesh.vertexCount) / 3ull;
                ranges.submit(cmd, drawMesh, state->lastFrameStats, lightStats, *shadowView.cascade,
                              drawTrisPerInstance);
                continue;
            }
            if (cullDriven) {
                VkBuffer indirect = static_cast<VkBuffer>(m_rasterGpuCull->commandBuffer());
                VkDeviceSize commandOffset = RasterGpuCull::commandOffset(mesh.cullDrawSlot);
                if (mesh.indexBuffer.buffer && mesh.indexCount > 0u) {
                    vkCmdBindIndexBuffer(cmd, mesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
                    vkCmdDrawIndexedIndirect(cmd, indirect, commandOffset, 1, RasterGpuCull::kCommandStride);
                } else {
                    vkCmdDrawIndirect(cmd, indirect, commandOffset, 1, RasterGpuCull::kCommandStride);
                }
            } else {
                const uint32_t first = m_rasterUseGlobalInstBuffer ? mesh.firstInstance : 0u;
                if (mesh.indexBuffer.buffer && mesh.indexCount > 0u) {
                    vkCmdBindIndexBuffer(cmd, mesh.indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
                    vkCmdDrawIndexed(cmd, mesh.indexCount, mesh.instanceCount, 0, 0, first);
                } else {
                    vkCmdDraw(cmd, mesh.vertexCount, mesh.instanceCount, 0, first);
                }
            }
            ++state->lastFrameStats.totalDrawCalls;
            const uint64_t casterTris = caster.trianglesPerInstance *
                (cullDriven ? 1ull : static_cast<uint64_t>(mesh.instanceCount));
            ShadowCascadePolicy::draw(shadowView.cascade, casterDynamic, casterTris);
            state->lastFrameStats.totalTriangles += casterTris;
            if (lightStats) {
                ++lightStats->drawCalls;
                lightStats->triangles += casterTris;
            }
        }
        if (push.materialMeta[2] != 0u) {
            // Back to "no wind override" for the sphere draw and the next tile.
            push.materialMeta[2] = 0u;
            vkCmdPushConstants(cmd, m_interactiveViewport.materialPreviewPipelineLayout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               static_cast<uint32_t>(offsetof(RayFusionDrawPush, materialMeta) +
                                                     2u * sizeof(uint32_t)),
                               sizeof(uint32_t), &push.materialMeta[2]);
        }
        if (wildlife && shadowView.cascade && shadowView.ordinal == 0 &&
            (!dirtyEntry.split || overlay)) {
            const auto draws = state->fauna.draw(cmd, m_interactiveViewport.materialPreviewPipelineLayout);
            state->lastFrameStats.totalDrawCalls += draws;
            if (lightStats) lightStats->drawCalls += draws;
            vkCmdPushConstants(cmd, m_interactiveViewport.materialPreviewPipelineLayout,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(push), &push);
        }
        if ((!dirtyEntry.split || overlay) && m_rayFusionSpheres &&
            m_rayFusionSpheres->hasSpheres()) {
            Vec3 sMin, sMax;
            const bool cullReject = m_rayFusionSpheres->bounds(sMin, sMax) &&
                                    (frustum.rejects(AABB(sMin, sMax)) ||
                                     (shadowView.hasInfluence &&
                                      !LightInfluence::overlaps(shadowView.influence,
                                                                AABB(sMin, sMax))));
            if (!cullReject &&
                m_rayFusionSpheres->ensureShadowAtlasPipeline(
                    *m_device,
                    state->renderPass,
                    m_interactiveViewport.materialPreviewPipelineLayout,
                    state->shaderDir)) {
                m_rayFusionSpheres->recordShadowDraw(
                    cmd,
                    m_interactiveViewport.materialPreviewPipelineLayout,
                    push);
                ++state->lastFrameStats.totalDrawCalls;
                ShadowCascadePolicy::draw(shadowView.cascade, true, 0);
                if (lightStats) ++lightStats->drawCalls;
            }
        }
        vkCmdEndRenderPass(cmd);
    };

    // Clear and draw either the full tile or its static base. Restored tiles
    // must not be cleared: their complete base comes from the buffer below.
    for (const auto& entry : dirtyViews) {
        if (!entry.restore) {
            drawTile(entry, false);
        }
    }
    state->staticDepth.transfer(cmd, state->atlas.image, stores, false);
    state->staticDepth.transfer(cmd, state->atlas.image, restores, true);
    for (const auto& entry : dirtyViews) {
        if (entry.split) {
            drawTile(entry, true);
        }
    }

    VkImageMemoryBarrier toSample = toDepth;
    toSample.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toSample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toSample.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                             VK_ACCESS_TRANSFER_WRITE_BIT;
    toSample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, depthStages | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &toSample);
    state->atlasLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

} // namespace Backend

namespace RayFusion {

ShadowCascadeTuning shadowCascadeTuning() {
    return Backend::g_shadowCascadeTuning;
}

ShadowCascadeTuning setShadowCascadeTuning(const ShadowCascadeTuning& tuning) {
    ShadowCascadeTuning t = tuning;
    auto finiteOr = [](float v, float fallback) { return std::isfinite(v) ? v : fallback; };
    t.small_caster_texels = std::clamp(finiteOr(t.small_caster_texels, 2.0f), 0.0f, 64.0f);
    t.far_update_interval = std::clamp(t.far_update_interval, 1, 8);
    t.recenter_fraction = std::clamp(finiteOr(t.recenter_fraction, 0.1f), 0.0f, 0.25f);
    t.sun_shadow_distance_m = std::clamp(finiteOr(t.sun_shadow_distance_m, 80.0f), 20.0f, 500.0f);
    Backend::g_shadowCascadeTuning = t;
    return t;
}

ShadowDirtyReasonStats shadowDirtyReasons() {
    ShadowDirtyReasonStats out = Backend::g_shadowDirtyStats;
    out.changedCasters.assign(Backend::g_shadowChangedCasterCounts.begin(),
                              Backend::g_shadowChangedCasterCounts.end());
    std::sort(out.changedCasters.begin(), out.changedCasters.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    if (out.changedCasters.size() > 16) out.changedCasters.resize(16);
    for (const auto& [lightIndex, casters] : Backend::g_shadowLightInvalidatedBy) {
        ShadowDirtyReasonStats::LightInvalidation entry;
        entry.lightIndex = lightIndex;
        entry.casters.assign(casters.begin(), casters.end());
        std::sort(entry.casters.begin(), entry.casters.end(),
                  [](const auto& a, const auto& b) { return a.second > b.second; });
        if (entry.casters.size() > 8) entry.casters.resize(8);
        out.invalidatedBy.push_back(std::move(entry));
    }
    std::sort(out.invalidatedBy.begin(), out.invalidatedBy.end(),
              [](const auto& a, const auto& b) { return a.lightIndex < b.lightIndex; });
    out.scatterInstancesByLight.assign(Backend::g_shadowLightScatterInstances.begin(),
                                       Backend::g_shadowLightScatterInstances.end());
    return out;
}

} // namespace RayFusion

namespace RayFusion {
ShadowCasterDirty& shadowCasterDirty(const void* backendKey) {
    // One entry per backend for the process lifetime (a handful at most).
    static std::mutex mutex;
    static std::unordered_map<const void*, std::unique_ptr<ShadowCasterDirty>> stores;
    std::lock_guard<std::mutex> lock(mutex);
    auto& store = stores[backendKey];
    if (!store) store = std::make_unique<ShadowCasterDirty>();
    return *store;
}
} // namespace RayFusion
