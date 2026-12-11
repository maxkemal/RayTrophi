#include "Viewport/RayFusionViewportPasses.h"
#include "Backend/VulkanBackend.h"
#include "Backend/VulkanViewportBackend.h"
#include "Viewport/ViewportPipelineCache.h"
#include "Viewport/RasterGpuCull.h"
#include "Viewport/RasterInstanceUpload.h"
#include "Viewport/RasterMaterialVisibility.h"
#include "Viewport/MaterialPreviewVolumeShadow.h"
#include "Viewport/RayFusionSphereImpostor.h"
#include "Core/RuntimeFrameStep.h"
#include "AreaLight.h"
#include "SpotLight.h"
#include "globals.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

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

struct ShadowView {
    Matrix4x4 viewProj;
    uint32_t tile = 0;
    bool perspective = false;
};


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
    std::unique_ptr<MaterialPreviewVolumeShadow> volumeShadow;
    bool volumeShadowFailed = false;
    VkDeviceSize recordsCapacity = 0;
    uint32_t deepSide = 0, deepLayers = 0, deepSteps = 0;
    bool deepEnabled = false;
    // What each atlas tile currently holds (0 = nothing drawn); see the cache
    // gate in recordMaterialPreviewShadowPass.
    std::vector<uint64_t> tileSignatures;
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
    const auto alphaFragWords = loadSpv(shaderDir + "/material_preview_shadow_frag.spv");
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
    state->atlas = m_device->createImage2D(
        state->atlasSize, state->atlasSize, VK_FORMAT_D32_SFLOAT,
        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_DEPTH_BIT);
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
    if (s.opaquePipeline) vkDestroyPipeline(device, s.opaquePipeline, nullptr);
    if (s.alphaPipeline) vkDestroyPipeline(device, s.alphaPipeline, nullptr);
    if (s.skyPipeline) vkDestroyPipeline(device, s.skyPipeline, nullptr);
    if (s.framebuffer) vkDestroyFramebuffer(device, s.framebuffer, nullptr);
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

void VulkanBackendAdapter::prepareMaterialPreviewShadowFrame() {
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
    RtShadowCoverage rayCoverage{};
    bool rayOwnsLight = false;
    {
        std::string reason;
        rayOwnsLight = m_rtShadowCoveredLastFrame && m_device &&
                       m_device->m_volumeCount == 0u &&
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
                drainInteractiveViewportInFlight();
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
                    drainInteractiveViewportInFlight();
                    state->volumeShadow->bind(m_device->m_volumeBuffer.buffer, state->records.buffer);
                }
                state->deepEnabled = true;
            }
        }
    }

    auto addView = [&](ShadowRecordGPU& record, uint32_t face, const Matrix4x4& matrix) {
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
        state->views.push_back({matrix, tile, record.meta[1] != 1u});
    };

    auto addDirectionalViews = [&](ShadowRecordGPU& record, Vec3 toLight,
                                   uint32_t cascadeCount) {
        toLight = safeDirection(toLight, Vec3(0.0f, 1.0f, 0.0f));
        Vec3 up(0.0f, 1.0f, 0.0f);
        const Vec3 forward = toLight * -1.0f;
        if (std::abs(Vec3::dot(forward, up)) > 0.98f)
            up = Vec3(0.0f, 0.0f, 1.0f);
        const Vec3 side = Vec3::cross(forward, up).normalize();
        const Vec3 cameraUp = Vec3::cross(side, forward).normalize();
        const Vec3 camForward = safeDirection(
            m_camera.lookAt - m_camera.origin, Vec3(0.0f, 0.0f, -1.0f));
        static constexpr float radiusFactors[3] = {0.20f, 0.48f, 1.35f};
        static constexpr float minimumRadii[3] = {5.0f, 12.0f, 30.0f};
        static constexpr float centerPullFactors[3] = {0.90f, 0.85f, 0.70f};
        for (uint32_t cascade = 0; cascade < cascadeCount; ++cascade) {
            // If atlas pressure leaves fewer cascades, preserve the far
            // coverage first: 1 -> far, 2 -> middle+far, 3 -> near+middle+far.
            const uint32_t profile = cascade + (3u - cascadeCount);
            float radius = std::max(
                cascadeRadius * radiusFactors[profile], minimumRadii[profile]);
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
                const float maxForward = (profile == 2u)
                    ? (cameraDistance * 1.5f)
                    : cameraDistance;
                const float forwardDist = std::min(
                    maxForward, radius * centerPullFactors[profile]);
                viewCenter = m_camera.origin + camForward * forwardDist;
            }
            const float worldTexel = (radius * 2.0f) /
                                     static_cast<float>(state->frameTileSize);
            const float centerX = Vec3::dot(side, viewCenter);
            const float centerY = Vec3::dot(cameraUp, viewCenter);
            const float snappedX = std::floor(centerX / worldTexel) * worldTexel;
            const float snappedY = std::floor(centerY / worldTexel) * worldTexel;
            const Vec3 snappedCenter = viewCenter +
                side * (snappedX - centerX) + cameraUp * (snappedY - centerY);
            const Vec3 eye = snappedCenter + toLight * radius * 2.0f;
            const Matrix4x4 view = makeView(eye, snappedCenter, up);
            addView(record, cascade,
                    makeOrtho(radius, radius, 0.05f, radius * 4.0f) * view);
        }
    };


    // Far plane of point/spot/area shadow views. It used to follow the camera
    // (distance to the look-at point plus the cascade radius), which changed
    // every local light's matrix on any camera move and forced the whole atlas
    // to be redrawn although nothing a local light sees depends on the camera.
    // It now reaches the far corner of the scene bounds instead, so a local
    // view only changes when the light or the scene does.
    if (m_rasterShadowCacheDirty) {
        Vec3 lo(1e18f, 1e18f, 1e18f), hi(-1e18f, -1e18f, -1e18f);
        bool valid = false;
        uint64_t instHash = 1469598103934665603ull;
        uint64_t visibleCount = 0;
        for (const auto& instance : m_rasterInstances) {
            if (instance.mask == 0u) continue;
            ++visibleCount;
            instHash = shadowHashMix(instHash, instance.meshKey.data(), instance.meshKey.size());
            instHash = shadowHashMix(instHash, &instance.transform, sizeof(instance.transform));
            instHash = shadowHashMix(instHash, uint64_t(instance.mask));
            if (!instance.worldBBox.is_valid()) continue;
            const AABB& box = instance.worldBBox;
            lo.x = std::min(lo.x, box.min.x); hi.x = std::max(hi.x, box.max.x);
            lo.y = std::min(lo.y, box.min.y); hi.y = std::max(hi.y, box.max.y);
            lo.z = std::min(lo.z, box.min.z); hi.z = std::max(hi.z, box.max.z);
            valid = true;
        }
        instHash = shadowHashMix(instHash, visibleCount);
        m_rasterSceneBoundsMin = lo;
        m_rasterSceneBoundsMax = hi;
        m_rasterSceneBoundsValid = valid;
        m_rasterInstancesShadowHash = instHash;
        m_rasterShadowCacheDirty = false;
        state->cachedMaterialsHashValid = false;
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
        return std::clamp(std::sqrt(dx * dx + dy * dy + dz * dz) * 1.05f, 10.0f, 2000.0f);
    };

    for (const auto& light : m_cachedLights) {
        if (!light || !light->visible) continue;
        if (gpuLightIndex >= kMaxLights) break;
        if (!light->cast_shadows) {
            ++gpuLightIndex;
            continue;
        }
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
            ++gpuLightIndex;
            continue;
        }
        if (state->shadowedLights >= state->frameLightBudget ||
            faces == 0u ||
            nextTile + faces > state->frameTileCapacity) {
            ++gpuLightIndex;
            continue;
        }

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

        if (type == LightType::Directional) {
            addDirectionalViews(record, light->direction * -1.0f, faces);
        } else if (type == LightType::Point) {
            static const Vec3 dirs[6] = {
                Vec3(1,0,0), Vec3(-1,0,0), Vec3(0,1,0),
                Vec3(0,-1,0), Vec3(0,0,1), Vec3(0,0,-1)};
            static const Vec3 ups[6] = {
                Vec3(0,-1,0), Vec3(0,-1,0), Vec3(0,0,1),
                Vec3(0,0,-1), Vec3(0,-1,0), Vec3(0,-1,0)};
            const float farZ = localLightFarZ(light->position);
            Matrix4x4 proj = makePerspective(90.0f, 1.0f, 0.05f, farZ);
            for (uint32_t face = 0; face < 6u; ++face)
                addView(record, face, proj * makeView(light->position,
                                                      light->position + dirs[face], ups[face]));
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
            const float farZ = localLightFarZ(light->position);
            addView(record, 0u,
                    makePerspective(fov, 1.0f, 0.05f, farZ) *
                    makeView(light->position, light->position + direction, Vec3(0,1,0)));
        }
        ++state->shadowedLights;
        ++gpuLightIndex;
    }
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
        drainInteractiveViewportInFlight();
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
    const bool needsRayFusionAS = allowsPresentationRayFusionAS() &&
        (m_rtShadowAllowed ||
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
                        // Existing scenes retain the diffuse 2D sky fallback.
                        (m_cachedClouds.raster_dome_enabled ? 0u : 256u);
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
            drainInteractiveViewportInFlight();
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
    // Elapsed seconds for lightweight stylized sky-dome cloud drift (lightDir1.x).
    static const auto kSkyClockStart = std::chrono::steady_clock::now();
    const float skyElapsed = std::chrono::duration<float>(
        std::chrono::steady_clock::now() - kSkyClockStart).count();
    push.lightDir1[0] = std::fmod(skyElapsed, 86400.0f);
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
    // Scatter pools still draw the camera-culled lists; while any exists the
    // camera is part of the content and every tile follows it, as before.
    const bool gpuCull = m_rasterGpuCullActive && m_rasterGpuCull;
    const bool globalInstances = m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf;
    // True when this mesh's shadow draw reads the camera-culled instance list.
    auto usesCameraCull = [&](const RasterMeshBuffer& mesh) {
        if (!gpuCull || mesh.cullDrawSlot == UINT32_MAX) return false;
        return !(globalInstances && !mesh.isScatterGroup && !mesh.isScatterProxy &&
                 mesh.instanceCount > 0u);
    };
    std::vector<const ShadowView*> dirtyViews;
    {
        static const bool cacheEnabled = [] {
            const char* value = std::getenv("RT_SHADOW_ATLAS_CACHE");
            return !(value && value[0] == '0');
        }();
        uint64_t signature = 1469598103934665603ull;
        signature = shadowHashMix(signature, state->frameTileSize);
        signature = shadowHashMix(signature, state->frameTilesPerRow);
        signature = shadowHashMix(signature, m_rasterBuiltGeometryGeneration);
        signature = shadowHashMix(signature, m_rasterSkinGeneration);
        signature = shadowHashMix(signature, gpuCull ? 1u : 0u);
        signature = shadowHashMix(signature, globalInstances ? 1u : 0u);
        bool cameraDependent = !globalInstances; // CPU visible sets follow the frustum
        for (const auto& [meshKey, mesh] : m_rasterMeshes) {
            if (usesCameraCull(mesh)) {
                cameraDependent = true;
                signature = shadowHashMix(signature, mesh.cullDrawSlot);
                signature = shadowHashMix(signature, mesh.cullOutBase);
                signature = shadowHashMix(signature, mesh.lastScatterTriangleTarget);
            }
            signature = shadowHashMix(signature, meshKey.data(), meshKey.size());
            signature = shadowHashMix(signature, reinterpret_cast<uint64_t>(mesh.vertexBuffer.buffer));
            signature = shadowHashMix(signature, reinterpret_cast<uint64_t>(mesh.indexBuffer.buffer));
            signature = shadowHashMix(signature, reinterpret_cast<uint64_t>(mesh.instanceBuffer.buffer));
            signature = shadowHashMix(signature, reinterpret_cast<uint64_t>(mesh.matIdBuffer.buffer));
            signature = shadowHashMix(signature, reinterpret_cast<uint64_t>(mesh.uvBuffer.buffer));
            signature = shadowHashMix(signature, mesh.vertexCount);
            signature = shadowHashMix(signature, mesh.indexCount);
            signature = shadowHashMix(signature, mesh.instanceCount);
            signature = shadowHashMix(signature, mesh.firstInstance);
            if (!mesh.matIdsHashValid) {
                mesh.matIdsHash = shadowHashMix(1469598103934665603ull, mesh.cpuMatIds.data(),
                                                mesh.cpuMatIds.size() * sizeof(uint32_t));
                mesh.matIdsHashValid = true;
            }
            signature = shadowHashMix(signature, mesh.matIdsHash);
        }
        const bool wasShadowCacheDirty = m_rasterShadowCacheDirty;
        if (m_rasterShadowCacheDirty) {
            uint64_t instHash = 1469598103934665603ull;
            uint64_t visibleCount = 0;
            for (const auto& instance : m_rasterInstances) {
                if (instance.mask == 0u) continue;
                ++visibleCount;
                instHash = shadowHashMix(instHash, instance.meshKey.data(), instance.meshKey.size());
                instHash = shadowHashMix(instHash, &instance.transform, sizeof(instance.transform));
                instHash = shadowHashMix(instHash, uint64_t(instance.mask));
            }
            instHash = shadowHashMix(instHash, visibleCount);
            m_rasterInstancesShadowHash = instHash;
            m_rasterShadowCacheDirty = false;
        }
        signature = shadowHashMix(signature, m_rasterInstancesShadowHash);
        signature = shadowHashMix(signature, static_cast<uint64_t>(m_rasterInstances.size()));
        if (m_rayFusionSpheres && m_rayFusionSpheres->hasSpheres()) {
            signature = shadowHashMix(signature, m_rayFusionSpheres->version());
            signature = shadowHashMix(signature, static_cast<uint64_t>(m_rayFusionSpheres->sphereCount()));
        }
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
        signature = shadowHashMix(signature, state->cachedMaterialsHash);
        signature = shadowHashMix(signature, m_interactiveViewport.materialPreviewBoundMaterialCount);
        signature = shadowHashMix(signature, m_interactiveViewport.materialPreviewTextureArrayLen);
        signature = shadowHashMix(signature,
            reinterpret_cast<uint64_t>(m_interactiveViewport.materialPreviewDescSet));

        if (cameraDependent) {
            signature = shadowHashMix(signature, m_rasterFrustumRevision);
            signature = shadowHashMix(signature, &m_camera.origin, sizeof(m_camera.origin));
            signature = shadowHashMix(signature, &m_camera.lookAt, sizeof(m_camera.lookAt));
        }

        // A fresh atlas image holds nothing: forget every tile.
        if (state->atlasLayout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
            state->tileSignatures.size() != state->frameTileCapacity) {
            state->tileSignatures.assign(state->frameTileCapacity, 0ull);
        }
        for (const ShadowView& view : state->views) {
            if (view.tile >= state->tileSignatures.size()) continue;
            uint64_t tileSignature = shadowHashMix(signature, &view.viewProj, sizeof(view.viewProj));
            tileSignature = shadowHashMix(tileSignature, view.tile);
            if (tileSignature == 0ull) tileSignature = 1ull; // 0 means "nothing drawn"
            if (cacheEnabled && state->tileSignatures[view.tile] == tileSignature) continue;
            state->tileSignatures[view.tile] = tileSignature;
            dirtyViews.push_back(&view);
        }
        if (dirtyViews.empty()) {
            g_shadowAtlasDrawnLastRecord = false;
            return;
        }
        g_shadowAtlasDrawnLastRecord = true;
    }

    VkImageMemoryBarrier toDepth{};
    toDepth.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toDepth.oldLayout = state->atlasLayout;
    toDepth.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toDepth.srcAccessMask = state->atlasLayout == VK_IMAGE_LAYOUT_GENERAL ? 0u : VK_ACCESS_SHADER_READ_BIT;
    toDepth.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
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
    vkCmdPipelineBarrier(cmd, atlasSourceStage,
                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &toDepth);

    // Per-view caster culling. Every mesh used to be drawn into every shadow
    // view, so a point light cost six full scene passes although each face
    // sees roughly a sixth of it. The union of the instances' world boxes is
    // built once per frame and tested against each view's clip planes.
    // Meshes whose box cannot be trusted are always drawn: skinned meshes
    // (the box is the bind pose), scatter pools/proxies (instances are owned
    // elsewhere) and anything with a missing or invalid box.
    struct ShadowCaster {
        const RasterMeshBuffer* mesh = nullptr;
        AABB bounds;
        bool cullable = false;
        bool alpha = false;
    };
    const uint32_t boundMatCount = m_interactiveViewport.materialPreviewBoundMaterialCount;
    const bool externalMat = m_interactiveViewport.materialPreviewUsesExternalMaterials;
    static constexpr size_t kMaxInstancesForBounds = 4096u;
    std::vector<ShadowCaster> casters;
    casters.reserve(m_rasterMeshes.size());
    for (const auto& [meshKey, mesh] : m_rasterMeshes) {
        if (!mesh.vertexBuffer.buffer || mesh.vertexCount == 0u) continue;
        ShadowCaster caster;
        caster.mesh = &mesh;
        caster.alpha = shadowMeshNeedsAlphaTest(
            mesh.matIdBuffer.buffer != VK_NULL_HANDLE,
            mesh.materialUsage, mesh.cpuMatIds, mesh.vertexCount,
            m_cachedGpuMaterials, boundMatCount,
            m_rasterMaterialPrograms, externalMat);
        if (!mesh.hasSkinning && !mesh.isScatterGroup && !mesh.isScatterProxy &&
            !mesh.instanceIndices.empty() &&
            mesh.instanceIndices.size() <= kMaxInstancesForBounds) {
            Vec3 lo(1e18f, 1e18f, 1e18f), hi(-1e18f, -1e18f, -1e18f);
            bool trusted = true;
            for (uint32_t instanceIndex : mesh.instanceIndices) {
                if (instanceIndex >= m_rasterInstances.size()) { trusted = false; break; }
                const AABB& box = m_rasterInstances[instanceIndex].worldBBox;
                if (!box.is_valid()) { trusted = false; break; }
                lo.x = std::min(lo.x, box.min.x); hi.x = std::max(hi.x, box.max.x);
                lo.y = std::min(lo.y, box.min.y); hi.y = std::max(hi.y, box.max.y);
                lo.z = std::min(lo.z, box.min.z); hi.z = std::max(hi.z, box.max.z);
            }
            if (trusted) {
                caster.bounds = AABB(lo, hi);
                caster.cullable = true;
            }
        }
        casters.push_back(caster);
    }

    VkClearValue clearValue{};
    clearValue.depthStencil = {1.0f, 0u};

    RayFusionDrawPush push{};
    push.materialMeta[0] = boundMatCount;
    push.materialMeta[3] = m_interactiveViewport.materialPreviewTextureArrayLen;
    for (const ShadowView* dirtyView : dirtyViews) {
        const ShadowView& shadowView = *dirtyView;
        const uint32_t tileX = shadowView.tile % state->frameTilesPerRow;
        const uint32_t tileY = shadowView.tile / state->frameTilesPerRow;
        const uint32_t areaX = (std::min)(tileX * state->frameTileSize, state->atlasSize);
        const uint32_t areaY = (std::min)(tileY * state->frameTileSize, state->atlasSize);
        const uint32_t areaW = (std::min)(state->frameTileSize, state->atlasSize - areaX);
        const uint32_t areaH = (std::min)(state->frameTileSize, state->atlasSize - areaY);
        if (areaW == 0u || areaH == 0u) continue;

        VkRenderPassBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        begin.renderPass = state->renderPass;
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
        const ShadowFrustum frustum(shadowView.viewProj);
        for (const ShadowCaster& caster : casters) {
            if (caster.cullable && frustum.rejects(caster.bounds)) continue;
            const RasterMeshBuffer& mesh = *caster.mesh;
            const bool cullDriven = usesCameraCull(mesh);
            VkBuffer instanceBuffer = cullDriven
                ? static_cast<VkBuffer>(m_rasterGpuCull->compactedInstanceBuffer())
                : ((m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf)
                    ? static_cast<VkBuffer>(m_rasterGlobalInstBuf->vkBuffer())
                    : mesh.instanceBuffer.buffer);
            if (!mesh.vertexBuffer.buffer || !instanceBuffer || mesh.vertexCount == 0u) continue;
            if (!cullDriven && mesh.instanceCount == 0u) continue;
            const VkDeviceSize instanceOffset = cullDriven
                ? static_cast<VkDeviceSize>(mesh.cullOutBase) * 64ull : 0ull;

            const bool alpha = caster.alpha;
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
                    mesh.vertexBuffer.buffer,
                    mesh.normalBuffer.buffer ? mesh.normalBuffer.buffer : mesh.vertexBuffer.buffer,
                    mesh.matIdBuffer.buffer ? mesh.matIdBuffer.buffer : mesh.vertexBuffer.buffer,
                    instanceBuffer,
                    mesh.uvBuffer.buffer ? mesh.uvBuffer.buffer : mesh.vertexBuffer.buffer};
                const VkDeviceSize offsets[5] = {0, 0, 0, instanceOffset, 0};
                vkCmdBindVertexBuffers(cmd, 0, 5, buffers, offsets);
            } else {
                // opaquePipeline only declares vertex input bindings 0 (position)
                // and 3 (instance transform).
                const VkDeviceSize zeroOffset = 0;
                vkCmdBindVertexBuffers(cmd, 0, 1, &mesh.vertexBuffer.buffer, &zeroOffset);
                vkCmdBindVertexBuffers(cmd, 3, 1, &instanceBuffer, &instanceOffset);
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
        }
        if (m_rayFusionSpheres && m_rayFusionSpheres->hasSpheres()) {
            Vec3 sMin, sMax;
            const bool cullReject = m_rayFusionSpheres->bounds(sMin, sMax) &&
                                    frustum.rejects(AABB(sMin, sMax));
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
            }
        }
        vkCmdEndRenderPass(cmd);
    }

    VkImageMemoryBarrier toSample = toDepth;
    toSample.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    toSample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toSample.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    toSample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &toSample);
    state->atlasLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

} // namespace Backend
