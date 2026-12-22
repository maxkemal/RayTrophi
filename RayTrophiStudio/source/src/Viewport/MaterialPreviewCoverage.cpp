#include "Backend/VulkanBackend.h"
#include "Backend/VulkanMaterialTextureBinding.h"
#include "Backend/VulkanMaterialTextureStorage.h"
#include "Viewport/RayFusionSphereImpostor.h"
#include "Viewport/ViewportPipelineCache.h"
#include "Backend/VulkanViewportBackend.h"
#include "PerfProfile.h"
#include "Viewport/MaterialPreviewProfile.h"
#include "globals.h"
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace RayFusion {
bool playerProbeFieldEnabled();
} // namespace RayFusion

namespace MaterialPreviewProfile {
namespace {
std::atomic<uint32_t> g_shaderOff{0u};
std::atomic<uint32_t> g_specOff{0u};
std::atomic<uint64_t> g_applied{0u};
} // namespace
void set(uint32_t shaderOff, uint32_t specOff) {
    g_shaderOff.store(shaderOff & kShaderAll);
    g_specOff.store(specOff);
}
uint32_t shaderOff() { return g_shaderOff.load(); }
uint32_t specOff() { return g_specOff.load(); }
uint64_t appliedKey() { return g_applied.load(); }
void markApplied(uint64_t key) { g_applied.store(key); }
} // namespace MaterialPreviewProfile

static_assert(MaterialPreviewProfile::kSpecTerrain == Backend::VulkanViewportBackend::kMpSpecTerrain &&
              MaterialPreviewProfile::kSpecGraph == Backend::VulkanViewportBackend::kMpSpecGraph &&
              MaterialPreviewProfile::kSpecWeather == Backend::VulkanViewportBackend::kMpSpecWeather &&
              MaterialPreviewProfile::kSpecExtLobes == Backend::VulkanViewportBackend::kMpSpecExtLobes &&
              MaterialPreviewProfile::kSpecRayFusionGi == Backend::VulkanViewportBackend::kMpSpecRayFusionGi &&
              MaterialPreviewProfile::kSpecOptTex == Backend::VulkanViewportBackend::kMpSpecOptTex &&
              MaterialPreviewProfile::kSpecClearcoat == Backend::VulkanViewportBackend::kMpSpecClearcoat,
              "MaterialPreviewProfile spec mirrors drifted from kMpSpec*");

namespace Backend {
VkRenderPass getMaterialPreviewTransmissionLoadRenderPass(
    const std::shared_ptr<MaterialPreviewTransmissionResources>& r);
void setMaterialPreviewTransmissionPipeline(
    const std::shared_ptr<MaterialPreviewTransmissionResources>& r,
    VkPipeline pipeline);

void VulkanBackendAdapter::createMaterialPreviewCoveredPipeline(
    const VkGraphicsPipelineCreateInfo& base, const std::string& shaderDir) {
    if (!m_device || base.stageCount != 2 || !base.pDepthStencilState) return;
    const auto path = std::filesystem::path(shaderDir) / Backend::MaterialTextureBinding::shaderName(*m_device, "material_preview_covered.spv");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) { SCENE_LOG_WARN("[Coverage] material_preview_covered.spv missing; using regular material shading."); return; }
    const auto length = file.tellg();
    if (length <= 0 || static_cast<std::size_t>(length) % sizeof(uint32_t)) return;
    std::vector<uint32_t> words(static_cast<std::size_t>(length) / sizeof(uint32_t));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(length))) return;
    VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    shader.codeSize = words.size() * sizeof(uint32_t);
    shader.pCode = words.data();
    VkDevice device = m_device->getDevice();
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &shader, nullptr, &module) != VK_SUCCESS) return;
    std::array<VkPipelineShaderStageCreateInfo, 2> stages{base.pStages[0], base.pStages[1]};
    for (auto& stage : stages) if (stage.stage == VK_SHADER_STAGE_FRAGMENT_BIT) stage.module = module;
    auto depth = *base.pDepthStencilState;
    depth.depthWriteEnable = VK_FALSE;
    depth.depthCompareOp = VK_COMPARE_OP_EQUAL;
    auto info = base;
    info.pStages = stages.data();
    info.pDepthStencilState = &depth;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device, Backend::currentViewportPipelineCache(device),
                                  1, &info, nullptr, &pipeline) == VK_SUCCESS) {
        Backend::markViewportPipelineCacheDirty(device);
        m_interactiveViewport.materialPreviewCoveredPipeline = pipeline;
        SCENE_LOG_INFO("[Coverage] EQUAL / early-tests material pipeline ready.");
    } else {
        if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
        SCENE_LOG_WARN("[Coverage] Covered pipeline creation failed; using regular material shading.");
    }
    vkDestroyShaderModule(device, module, nullptr);
}

void VulkanBackendAdapter::destroyMaterialPreviewCoveredPipeline() {
    if (!m_device) return;
    auto& pipeline = m_interactiveViewport.materialPreviewCoveredPipeline;
    if (pipeline) vkDestroyPipeline(m_device->getDevice(), pipeline, nullptr);
    pipeline = VK_NULL_HANDLE;
}

// ── Scene-feature specialization (PLAYER_ANDROID_PERF_PLAN O3) ──────────────
// Mirror of material_preview_frag.frag: constant_id 0 = RT_SPEC_TERRAIN,
// 1 = RT_SPEC_GRAPH, 2 = RT_SPEC_WEATHER, 3 = RT_SPEC_GLASS. A bit that is OFF removes a branch
// the driver would otherwise allocate registers/stack for on every fragment
// (malioc, Mali-G52: 1664 B -> 704 B stack, LS 988 -> 332 cycles, all off).
// ★★★ Correctness rule: a bit may be off ONLY when no fragment can take that
//   branch. Each test below is the shader's own gate, evaluated over every
//   bound material; when the CPU copy cannot prove it (external material
//   buffer, short cache) the bit stays on.
void VulkanViewportBackend::fillMaterialPreviewSpec(uint32_t mask, MaterialPreviewSpecStorage& out,
                                                    uint32_t texPages) {
    const uint32_t clampedPages = (std::max)(1u, (std::min)(texPages, Backend::MaterialTextureBinding::kWidePages));
    const uint32_t boolBits[10] = {
        kMpSpecTerrain, kMpSpecGraph, kMpSpecWeather, kMpSpecGlass,
        kMpSpecExtLobes, kMpSpecAltLighting, kMpSpecFallbackSky, kMpSpecRayFusionGi,
        kMpSpecOptTex, kMpSpecClearcoat
    };
    // Measurement profile: forced-off features compile out exactly as if the
    // scene could not reach them (MaterialPreviewProfile.h). Applied here so
    // every pipeline built from this spec (main, covered, glass, spheres)
    // agrees; m_mpSpecMask keeps the scene's real mask.
    mask &= ~MaterialPreviewProfile::specOff();
    for (uint32_t i = 0; i < 10u; ++i) {
        out.values[i] = (mask & boolBits[i]) ? VK_TRUE : VK_FALSE;
        out.entries[i].constantID = i;
        out.entries[i].offset = static_cast<uint32_t>(i * sizeof(uint32_t));
        out.entries[i].size = sizeof(uint32_t);
    }
    // constant_id = 10: RT_SPEC_TEX_PAGES (uint, 1..device page budget)
    out.values[10] = clampedPages;
    out.entries[10].constantID = 10u;
    out.entries[10].offset = static_cast<uint32_t>(10u * sizeof(uint32_t));
    out.entries[10].size = sizeof(uint32_t);
    // constant_id = 11: RT_SPEC_PAINT_CANVAS (bool)
    out.values[11] = (mask & kMpSpecPaintCanvas) ? VK_TRUE : VK_FALSE;
    out.entries[11].constantID = 11u;
    out.entries[11].offset = static_cast<uint32_t>(11u * sizeof(uint32_t));
    out.entries[11].size = sizeof(uint32_t);
    // constant_id = 12: RT_SPEC_CLEARCOAT_IRID (bool)
    out.values[12] = (mask & kMpSpecClearcoatIrid) ? VK_TRUE : VK_FALSE;
    out.entries[12].constantID = 12u;
    out.entries[12].offset = static_cast<uint32_t>(12u * sizeof(uint32_t));
    out.entries[12].size = sizeof(uint32_t);
    // constant_id = 13: RT_SPEC_PROFILE_OFF (uint bit mask, 0 = production)
    out.values[13] = MaterialPreviewProfile::shaderOff();
    out.entries[13].constantID = 13u;
    out.entries[13].offset = static_cast<uint32_t>(13u * sizeof(uint32_t));
    out.entries[13].size = sizeof(uint32_t);

    out.values[14] = (mask & kMpSpecThinDiffuse) ? VK_TRUE : VK_FALSE;
    out.entries[14].constantID = 14u;
    out.entries[14].offset = static_cast<uint32_t>(14u * sizeof(uint32_t));
    out.entries[14].size = sizeof(uint32_t);
    out.info.mapEntryCount = kMpSpecCount;
    out.info.pMapEntries = out.entries;
    out.info.dataSize = sizeof(out.values);
    out.info.pData = out.values;
}

uint32_t VulkanViewportBackend::materialPreviewActiveTexPages() const {
    // Runtime paint and impacts can append pages during play. The wide PC layout
    // already binds every slot, so compile its full range once at startup.
    if (m_interactiveViewport.materialPreviewTextureArrayLen ==
        Backend::MaterialTextureBinding::kWidePages) {
        return Backend::MaterialTextureBinding::kWidePages;
    }
    if (m_externalMaterialBuffer != VK_NULL_HANDLE) {
        return m_interactiveViewport.materialPreviewTextureArrayLen;
    }
    if (!m_textureStorage) {
        return 1u;
    }
    const uint32_t pages = static_cast<uint32_t>(m_textureStorage->pages().size());
    return (std::max)(1u, (std::min)(pages, m_interactiveViewport.materialPreviewTextureArrayLen));
}

uint32_t VulkanViewportBackend::materialPreviewSceneFeatureMask() const {
    uint32_t mask = 0;
    const bool external = m_externalMaterialBuffer != VK_NULL_HANDLE;
    const uint32_t count = external ? m_externalMaterialCount
                                    : (m_device ? m_device->m_materialCount : 0u);
    // Shader: (mat.flags & FLAG_TERRAIN) for the fragment's material.
    if (external || m_cachedGpuMaterials.size() < count) {
        mask |= kMpSpecTerrain;
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            if (m_cachedGpuMaterials[i].flags & (1u << 16)) { mask |= kMpSpecTerrain; break; }
        }
    }
    // Shader: matProgramOffset(materialIndex) != MATPROG_NONE. Same table the
    // covered-pipeline proof reads; an unparsable stream answers "has program".
    if (external) {
        mask |= kMpSpecGraph;
    } else {
        for (uint32_t i = 0; i < count; ++i) {
            if (m_rasterMaterialPrograms.hasProgram(i)) { mask |= kMpSpecGraph; break; }
        }
    }
    // Shader: sceneFlags bit 64 (weather surface, cloud shadow, lightning).
    // The globals writer sets it from these two plus a descriptor-set match,
    // so this is a superset of the bit.
    if (m_cloudShadowBound && m_cloudRtRendering) mask |= kMpSpecWeather;
    // Shader: glassPath / transmissiveFragment / bubbleSurface / interiorDepth.
    // With the bit off the shader FORCES transmission = 0, bubble = false and
    // Interior Depth = 0, so the proof must show each is already exactly that
    // for every bound material:
    //   transmission scalar <= 0 (the glass gate is `> 0.0`, NOT the 0.001
    //     replay threshold), no transmission map, no graph (it may write
    //     transmission or opacity), no bubble flag, no legacy partial opacity
    //     (opacity map or scalar < 0.99 on a non-cutout material becomes
    //     transmission), and transmission_density <= 0.
    // Negated comparisons keep NaN on the "glass" side.
    if (external || m_cachedGpuMaterials.size() < count) {
        mask |= kMpSpecGlass | kMpSpecExtLobes | kMpSpecOptTex | kMpSpecClearcoat |
                kMpSpecPaintCanvas | kMpSpecClearcoatIrid | kMpSpecThinDiffuse;
    } else if (count > 0u) {
        auto materialNeedsGlass = [&](uint32_t i) -> bool {
            const auto& m = m_cachedGpuMaterials[i];
            const bool cutout = (m.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) != 0u;
            return !(m.transmission <= 0.0f) || m.transmission_tex != 0u ||
                   m_rasterMaterialPrograms.hasProgram(i) ||
                   (m.flags & (1u << 19u)) != 0u ||
                   (!cutout && (m.opacity_tex != 0u || !(m.opacity >= 0.99f))) ||
                   !(m.transmission_density <= 0.0f);
        };
        auto materialNeedsThinDiffuse = [&](uint32_t i) -> bool {
            return !(m_cachedGpuMaterials[i].translucent <= 0.0f) ||
                   m_rasterMaterialPrograms.hasProgram(i);
        };
        auto materialNeedsExtLobes = [&](uint32_t i) -> bool {
            const auto& m = m_cachedGpuMaterials[i];
            return !(m.sheen <= 0.0f) ||
                   !(m.subsurface_amount <= 0.0f) ||
                   // Thin diffuse transmission is handled in the base shader.
                   // Other materials keep their previous specialization.
                   (!(m.translucent <= 0.0f) && (m.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) == 0u) ||
                   !(m.micro_detail_strength <= 0.0f) ||
                   !(m.tile_break_strength <= 0.0f) ||
                   m_rasterMaterialPrograms.hasProgram(i);
        };
        auto materialNeedsClearcoat = [&](uint32_t i) -> bool {
            const auto& m = m_cachedGpuMaterials[i];
            return !(m.clearcoat <= 0.001f) || m_rasterMaterialPrograms.hasProgram(i);
        };
        auto materialNeedsClearcoatIrid = [&](uint32_t i) -> bool {
            const auto& m = m_cachedGpuMaterials[i];
            return !(m.clearcoat <= 0.001f) && !(m.clearcoat_iridescence <= 0.001f);
        };
        auto materialNeedsPaintCanvas = [&](uint32_t i) -> bool {
            return m_cachedGpuMaterials[i].paint_base_tex != 0u;
        };
        auto materialNeedsOptTex = [&](uint32_t i) -> bool {
            const auto& m = m_cachedGpuMaterials[i];
            return m.metallic_tex != 0u || m.specular_tex != 0u ||
                   m.emission_tex != 0u || m_rasterMaterialPrograms.hasProgram(i);
        };
        constexpr uint32_t kAllMatBits =
            kMpSpecGlass | kMpSpecExtLobes | kMpSpecOptTex | kMpSpecClearcoat |
            kMpSpecPaintCanvas | kMpSpecClearcoatIrid | kMpSpecThinDiffuse;
        if (m_rasterMeshes.empty()) {
            for (uint32_t i = 0; i < count; ++i) {
                if (materialNeedsGlass(i)) mask |= kMpSpecGlass;
                if (materialNeedsThinDiffuse(i)) mask |= kMpSpecThinDiffuse;
                if (materialNeedsExtLobes(i)) mask |= kMpSpecExtLobes;
                if (materialNeedsClearcoat(i)) mask |= kMpSpecClearcoat;
                if (materialNeedsClearcoatIrid(i)) mask |= kMpSpecClearcoatIrid;
                if (materialNeedsPaintCanvas(i)) mask |= kMpSpecPaintCanvas;
                if (materialNeedsOptTex(i)) mask |= kMpSpecOptTex;
                if ((mask & kAllMatBits) == kAllMatBits) {
                    break;
                }
            }
        } else {
            // Check only materials referenced by raster meshes so orphan/unused
            // materials in the table do not force optional branches on Mali-G52.
            for (const auto& [key, mesh] : m_rasterMeshes) {
                (void)key;
                if (mesh.vertexCount == 0u) continue;
                // Unshaded scatter proxies render with the solid/matcap fallback,
                // never through the material-preview shader.
                if (mesh.isScatterProxy && mesh.matIdBuffer.buffer == VK_NULL_HANDLE) continue;
                if (mesh.cpuMatIds.size() < mesh.vertexCount) {
                    mask |= kAllMatBits;
                    break;
                }
                for (uint32_t encoded : mesh.materialUsage.ids(mesh.cpuMatIds)) {
                    if ((encoded & 0x80000000u) != 0u) continue;
                    const uint32_t id = (std::min)(encoded & 0x7fffffffu, count - 1u);
                    if (materialNeedsGlass(id)) mask |= kMpSpecGlass;
                    if (materialNeedsThinDiffuse(id)) mask |= kMpSpecThinDiffuse;
                    if (materialNeedsExtLobes(id)) mask |= kMpSpecExtLobes;
                    if (materialNeedsClearcoat(id)) mask |= kMpSpecClearcoat;
                    if (materialNeedsClearcoatIrid(id)) mask |= kMpSpecClearcoatIrid;
                    if (materialNeedsPaintCanvas(id)) mask |= kMpSpecPaintCanvas;
                    if (materialNeedsOptTex(id)) mask |= kMpSpecOptTex;
                    if ((mask & kAllMatBits) == kAllMatBits) {
                        break;
                    }
                }
                if ((mask & kAllMatBits) == kAllMatBits) {
                    break;
                }
            }
        }
    }
    // Alt lighting rigs (three-point, studio, outdoor): off when in Scene lighting (3).
    if (static_cast<uint32_t>(::render_settings.material_preview_lighting_preset) != 3u) {
        mask |= kMpSpecAltLighting;
    }
    // Unfiltered sky fallback: off once prefiltered IBL is ready for the active world.
    MaterialPreviewIblStatus iblStatus{};
    if (!getMaterialPreviewIblStatus(iblStatus) || !iblStatus.ready) {
        mask |= kMpSpecFallbackSky;
    }
    // RayFusion GI / probe visibility / RT screen shadow / volume deep shadow:
    // off only when the device has no ray query AND the scene has no volumes.
    const bool hasRayQuery = m_device && m_device->getCapabilities().supportsRayQuery;
    const bool hasVolumes = m_device && m_device->m_volumeCount > 0u;
#ifdef RT_PLAYER
    const bool needRfGi =
        (hasRayQuery && (m_rtShadowAllowed || m_screenGiSettings.enabled ||
                         RayFusion::playerProbeFieldEnabled())) ||
        hasVolumes;
#else
    const bool needRfGi = hasRayQuery || hasVolumes;
#endif
    if (needRfGi) {
        mask |= kMpSpecRayFusionGi;
    }
    return mask;
}

struct VulkanViewportBackend::MaterialPreviewSpecRecipe {
    // One inactive pair covers dry / wet toggles. Its lifetime is scoped to
    // this device, shader recipe, pipeline layout and render pass.
    struct Variant {
        uint32_t mask = 0;
        uint32_t pages = 0;
        uint64_t profile = 0;
        VkPipeline opaque = VK_NULL_HANDLE;
        VkPipeline covered = VK_NULL_HANDLE;
    };
    VkDevice device = VK_NULL_HANDLE;
    uint64_t activeProfile = 0;
    Variant parked;

    void discardParked() {
        if (parked.covered) {
            vkDestroyPipeline(device, parked.covered, nullptr);
        }
        if (parked.opaque) {
            vkDestroyPipeline(device, parked.opaque, nullptr);
        }
        parked = {};
    }

    ~MaterialPreviewSpecRecipe() {
        discardParked();
    }

    std::string shaderDir;
    VkPipeline pipeline = VK_NULL_HANDLE;   // the main pipeline this recipe built/captured
    VkPipelineVertexInputStateCreateInfo vertexInput{};
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<VkVertexInputAttributeDescription> attributes;
    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    VkPipelineViewportStateCreateInfo viewport{};
    VkPipelineRasterizationStateCreateInfo rasterization{};
    VkPipelineMultisampleStateCreateInfo multisample{};
    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    VkPipelineColorBlendStateCreateInfo colorBlend{};
    std::vector<VkPipelineColorBlendAttachmentState> blendAttachments;
    VkPipelineDynamicStateCreateInfo dynamic{};
    std::vector<VkDynamicState> dynamicStates;
    VkGraphicsPipelineCreateInfo info{};

    void link() {
        vertexInput.pVertexBindingDescriptions = bindings.data();
        vertexInput.pVertexAttributeDescriptions = attributes.data();
        colorBlend.pAttachments = blendAttachments.data();
        dynamic.pDynamicStates = dynamicStates.data();
        info.pVertexInputState = &vertexInput;
        info.pInputAssemblyState = &inputAssembly;
        info.pViewportState = &viewport;
        info.pRasterizationState = &rasterization;
        info.pMultisampleState = &multisample;
        info.pDepthStencilState = &depthStencil;
        info.pColorBlendState = &colorBlend;
        info.pDynamicState = &dynamic;
        info.pTessellationState = nullptr;
        info.pStages = nullptr;
        info.stageCount = 0;
    }
};

void VulkanViewportBackend::captureMaterialPreviewSpecRecipe(
    const VkGraphicsPipelineCreateInfo& base, const std::string& shaderDir, uint32_t mask,
    uint32_t texPages) {
    m_mpSpecRecipe.reset();
    m_mpSpecMask = mask;
    m_mpSpecTexPages = (std::max)(1u, (std::min)(texPages, m_interactiveViewport.materialPreviewTextureArrayLen));
    m_mpSpecShrinkFrames = 0;
    // Deep copy of the state blocks the material pipeline is built from. Any
    // extension chain or pointer this copy does not own disables the rebuild
    // path (the pipeline then keeps the mask it was born with, which is
    // correct only until a new feature appears -- so it falls back to ALL).
    const bool plain = base.stageCount == 2 && base.pNext == nullptr &&
        base.pVertexInputState && !base.pVertexInputState->pNext &&
        base.pInputAssemblyState && !base.pInputAssemblyState->pNext &&
        base.pViewportState && !base.pViewportState->pNext &&
        !base.pViewportState->pViewports && !base.pViewportState->pScissors &&
        base.pRasterizationState && !base.pRasterizationState->pNext &&
        base.pMultisampleState && !base.pMultisampleState->pNext &&
        !base.pMultisampleState->pSampleMask &&
        base.pDepthStencilState && !base.pDepthStencilState->pNext &&
        base.pColorBlendState && !base.pColorBlendState->pNext &&
        base.pDynamicState && !base.pDynamicState->pNext &&
        !base.pTessellationState;
    if (!plain) {
        m_mpSpecFailed = true;
        SCENE_LOG_WARN("[MaterialSpec] Pipeline state not capturable; feature specialization off.");
        return;
    }
    auto recipe = std::make_shared<MaterialPreviewSpecRecipe>();
    recipe->device = m_device->getDevice();
    recipe->activeProfile = MaterialPreviewProfile::currentKey();
    recipe->shaderDir = shaderDir;
    recipe->pipeline = m_interactiveViewport.materialPreviewPipeline;
    recipe->vertexInput = *base.pVertexInputState;
    recipe->bindings.assign(base.pVertexInputState->pVertexBindingDescriptions,
        base.pVertexInputState->pVertexBindingDescriptions +
            base.pVertexInputState->vertexBindingDescriptionCount);
    recipe->attributes.assign(base.pVertexInputState->pVertexAttributeDescriptions,
        base.pVertexInputState->pVertexAttributeDescriptions +
            base.pVertexInputState->vertexAttributeDescriptionCount);
    recipe->inputAssembly = *base.pInputAssemblyState;
    recipe->viewport = *base.pViewportState;
    recipe->rasterization = *base.pRasterizationState;
    recipe->multisample = *base.pMultisampleState;
    recipe->depthStencil = *base.pDepthStencilState;
    recipe->colorBlend = *base.pColorBlendState;
    recipe->blendAttachments.assign(base.pColorBlendState->pAttachments,
        base.pColorBlendState->pAttachments + base.pColorBlendState->attachmentCount);
    recipe->dynamic = *base.pDynamicState;
    recipe->dynamicStates.assign(base.pDynamicState->pDynamicStates,
        base.pDynamicState->pDynamicStates + base.pDynamicState->dynamicStateCount);
    recipe->info = base;
    recipe->link();
    MaterialPreviewProfile::markApplied(recipe->activeProfile);
    m_mpSpecRecipe = std::move(recipe);
    m_mpSpecFailed = false;
    SCENE_LOG_INFO("[MaterialSpec] material pipeline built with terrain=" +
                   std::to_string((mask & kMpSpecTerrain) != 0) +
                   " graph=" + std::to_string((mask & kMpSpecGraph) != 0) +
                   " weather=" + std::to_string((mask & kMpSpecWeather) != 0) +
                   " glass=" + std::to_string((mask & kMpSpecGlass) != 0) +
                   " ext=" + std::to_string((mask & kMpSpecExtLobes) != 0) +
                   " alt_light=" + std::to_string((mask & kMpSpecAltLighting) != 0) +
                   " fb_sky=" + std::to_string((mask & kMpSpecFallbackSky) != 0) +
                   " rf_gi=" + std::to_string((mask & kMpSpecRayFusionGi) != 0) +
                   " opt_tex=" + std::to_string((mask & kMpSpecOptTex) != 0) +
                   " cc=" + std::to_string((mask & kMpSpecClearcoat) != 0) +
                   " paint_cv=" + std::to_string((mask & kMpSpecPaintCanvas) != 0) +
                   " cc_irid=" + std::to_string((mask & kMpSpecClearcoatIrid) != 0) +
                   " tex_pages=" + std::to_string(m_mpSpecTexPages));
}

namespace {
bool readSpirv(const std::filesystem::path& path, std::vector<uint32_t>& words) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return false;
    const auto length = file.tellg();
    if (length <= 0 || static_cast<std::size_t>(length) % sizeof(uint32_t)) return false;
    words.resize(static_cast<std::size_t>(length) / sizeof(uint32_t));
    file.seekg(0);
    return static_cast<bool>(
        file.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(length)));
}

std::string specMaskName(uint32_t mask) {
    std::string name;
    if (mask & Backend::VulkanViewportBackend::kMpSpecTerrain) name += "terrain+";
    if (mask & Backend::VulkanViewportBackend::kMpSpecGraph) name += "graph+";
    if (mask & Backend::VulkanViewportBackend::kMpSpecWeather) name += "weather+";
    if (mask & Backend::VulkanViewportBackend::kMpSpecGlass) name += "glass+";
    if (mask & Backend::VulkanViewportBackend::kMpSpecExtLobes) name += "ext+";
    if (mask & Backend::VulkanViewportBackend::kMpSpecAltLighting) name += "alt_light+";
    if (mask & Backend::VulkanViewportBackend::kMpSpecFallbackSky) name += "fb_sky+";
    if (mask & Backend::VulkanViewportBackend::kMpSpecRayFusionGi) name += "rf_gi+";
    if (mask & Backend::VulkanViewportBackend::kMpSpecOptTex) name += "opt_tex+";
    if (mask & Backend::VulkanViewportBackend::kMpSpecClearcoat) name += "cc+";
    if (mask & Backend::VulkanViewportBackend::kMpSpecPaintCanvas) name += "paint_cv+";
    if (mask & Backend::VulkanViewportBackend::kMpSpecThinDiffuse) name += "thin+";
    if (mask & Backend::VulkanViewportBackend::kMpSpecClearcoatIrid) name += "cc_irid+";
    if (name.empty()) return "none";
    name.pop_back();
    return name;
}
} // namespace

void VulkanViewportBackend::serviceMaterialPreviewFeatureSpec() {
    auto& iv = m_interactiveViewport;
    if (!m_mpSpecRecipe || m_mpSpecFailed || !m_device) return;
    // A teardown/recreate (resize with !keepPipeline, device rebuild) replaced
    // the pipeline: the captured layout/render pass are no longer ours. The
    // next init captures a fresh recipe.
    if (iv.materialPreviewPipeline == VK_NULL_HANDLE ||
        iv.materialPreviewPipeline != m_mpSpecRecipe->pipeline) {
        m_mpSpecRecipe.reset();
        return;
    }
    const uint32_t want = materialPreviewSceneFeatureMask();
    const uint32_t wantPages = materialPreviewActiveTexPages();
    uint32_t next = m_mpSpecMask;
    uint32_t nextPages = m_mpSpecTexPages;
    const uint64_t profileKey = MaterialPreviewProfile::currentKey();
    if ((want & ~m_mpSpecMask) != 0u || wantPages > m_mpSpecTexPages) {
        // A branch or texture page the live pipeline lacks is reachable NOW:
        // rebuild before this frame records, never draw with the old pipeline.
        next = m_mpSpecMask | want;
        nextPages = (std::max)(m_mpSpecTexPages, wantPages);
        m_mpSpecShrinkFrames = 0;
    } else if (profileKey != m_mpSpecRecipe->activeProfile) {
        // Measurement profile changed (viewport.set_shading_profile): rebuild
        // now with the scene mask unchanged, no settle delay.
        m_mpSpecShrinkFrames = 0;
    } else if (want != m_mpSpecMask || wantPages != m_mpSpecTexPages) {
        // Dropping a feature or page count only saves time; wait until the scene
        // settles so a slider crossing zero does not recompile every frame.
        // Exception: initial IBL readiness (kMpSpecFallbackSky) is a one-time
        // startup transition and takes effect immediately.
        const uint32_t dropped = m_mpSpecMask & ~want;
        const uint32_t shrinkDelay =
            (m_mpSpecRebuilds == 0u && dropped == kMpSpecFallbackSky && wantPages == m_mpSpecTexPages)
                ? 0u : 240u;
        if (++m_mpSpecShrinkFrames < shrinkDelay) return;
        next = want;
        nextPages = wantPages;
        m_mpSpecShrinkFrames = 0;
    } else {
        m_mpSpecShrinkFrames = 0;
        ensureMaterialPreviewGlassPipelines();
        return;
    }

    const auto started = std::chrono::steady_clock::now();
    MaterialPreviewSpecRecipe& recipe = *m_mpSpecRecipe;
    auto activate = [&](VkPipeline opaque, VkPipeline covered) {
        drainInteractiveViewportInFlight("material_variant");
        destroyMaterialPreviewGlassPipelines();
        if (m_rayFusionSpheres) {
            m_rayFusionSpheres->invalidateHdrPipeline(recipe.device);
        }
        recipe.parked = {m_mpSpecMask, m_mpSpecTexPages, recipe.activeProfile,
                         iv.materialPreviewPipeline, iv.materialPreviewCoveredPipeline};
        iv.materialPreviewPipeline = opaque;
        iv.materialPreviewCoveredPipeline = covered;
        recipe.pipeline = opaque;
        recipe.activeProfile = profileKey;
    };
    const auto& parked = recipe.parked;
    if (parked.opaque && parked.mask == next && parked.pages == nextPages &&
        parked.profile == profileKey) {
        activate(parked.opaque, parked.covered);
        m_mpSpecMask = next;
        m_mpSpecTexPages = nextPages;
        MaterialPreviewProfile::markApplied(profileKey);
        ensureMaterialPreviewGlassPipelines();
        iv.dirty = true;
        m_currentSamples = 0;
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        rtperf::recordFast("viewport.material_spec.cache_hit", ms);
        rtperf::recordFast("viewport.material_spec.mask." + specMaskName(next), 0.0);
        SCENE_LOG_INFO("[MaterialSpec] cache hit " + specMaskName(next) +
                       " in " + std::to_string(ms) + " ms");
        return;
    }
    const std::filesystem::path dir(recipe.shaderDir);
    std::vector<uint32_t> vertWords, fragWords;
    VkDevice device = m_device->getDevice();
    const char* vertexShader = recipe.bindings.size() == 7
        ? "material_preview_skinned_motion.spv" : "material_preview.spv";
    if (!readSpirv(dir / vertexShader, vertWords) ||
        !readSpirv(dir / Backend::MaterialTextureBinding::shaderName(*m_device, "material_preview_frag.spv"), fragWords)) {
        m_mpSpecFailed = true;
        SCENE_LOG_ERROR("[MaterialSpec] material_preview SPIR-V unreadable; cannot rebuild for " +
                        specMaskName(next) + ". Material shading may miss a feature.");
        return;
    }
    auto makeModule = [&](const std::vector<uint32_t>& words) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = words.size() * sizeof(uint32_t);
        ci.pCode = words.data();
        VkShaderModule module = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device, &ci, nullptr, &module) != VK_SUCCESS) return VkShaderModule(VK_NULL_HANDLE);
        return module;
    };
    VkShaderModule vert = makeModule(vertWords);
    VkShaderModule frag = makeModule(fragWords);

    auto build = [&](uint32_t mask, uint32_t pages, VkPipeline& out) -> VkResult {
        // Purely opaque meshes never execute the glass/transmission branch:
        // keep RT_SPEC_GLASS=false on the primary opaque pipeline so a single
        // transmissive accessory does not blow up register pressure for every
        // opaque floor/character pixel on Mali-G52. Transmissive meshes bind
        // m_mpGlassOpaquePipeline / m_mpGlassTransmissionPipeline instead.
        MaterialPreviewSpecStorage spec{};
        fillMaterialPreviewSpec(mask & ~kMpSpecGlass, spec, pages);
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vert;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = frag;
        stages[1].pName = "main";
        stages[1].pSpecializationInfo = &spec.info;
        VkGraphicsPipelineCreateInfo info = recipe.info;
        info.stageCount = 2;
        info.pStages = stages;
        const VkResult result = vkCreateGraphicsPipelines(
            device, Backend::currentViewportPipelineCache(device), 1, &info, nullptr, &out);
        if (result == VK_SUCCESS) {
            Backend::markViewportPipelineCacheDirty(device);
            // Inactive handles were drained on the preceding switch.
            recipe.discardParked();
            activate(out, VK_NULL_HANDLE);
            // Copies stages[1] (and with it the specialization) into the
            // EQUAL / early-tests variant.
            createMaterialPreviewCoveredPipeline(info, recipe.shaderDir);
            Backend::saveViewportPipelineCache(device);
        }
        return result;
    };

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult result = (vert && frag) ? build(next, nextPages, pipeline) : VK_ERROR_INITIALIZATION_FAILED;
    if (result != VK_SUCCESS && (next != kMpSpecAll || nextPages != m_interactiveViewport.materialPreviewTextureArrayLen) &&
        vert && frag) {
        // The full shader is what the session ran before O3; prefer it over a
        // pipeline that lacks a reachable branch.
        next = kMpSpecAll;
        nextPages = m_interactiveViewport.materialPreviewTextureArrayLen;
        result = build(next, nextPages, pipeline);
    }
    if (vert) vkDestroyShaderModule(device, vert, nullptr);
    if (frag) vkDestroyShaderModule(device, frag, nullptr);
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    if (result != VK_SUCCESS) {
        m_mpSpecFailed = true;
        SCENE_LOG_ERROR("[MaterialSpec] Rebuild failed (VkResult " +
                        std::to_string(static_cast<int>(result)) +
                        "); material shading keeps " + specMaskName(m_mpSpecMask) +
                        " and may miss " + specMaskName(want & ~m_mpSpecMask) + ".");
        return;
    }
    m_mpSpecMask = next;
    m_mpSpecTexPages = nextPages;
    MaterialPreviewProfile::markApplied(profileKey);
    ++m_mpSpecRebuilds;
    ensureMaterialPreviewGlassPipelines();
    iv.dirty = true;
    m_currentSamples = 0;
    // IPC surface until the frame-timing `applied` block carries it (that is a
    // shared-header change, held for the next full rebuild): perf.list shows
    // each rebuild's cost, and the entry with the highest `seq` among
    // "viewport.material_spec.mask.*" is the live mask.
    rtperf::recordFast("viewport.material_spec.rebuild", ms);
    rtperf::recordFast("viewport.material_spec.mask." + specMaskName(next), 0.0);
    SCENE_LOG_INFO("[MaterialSpec] material pipeline rebuilt for " + specMaskName(next) +
                   " (tex_pages=" + std::to_string(m_mpSpecTexPages) + ")" +
                   " in " + std::to_string(static_cast<int>(ms)) + " ms (rebuild #" +
                   std::to_string(m_mpSpecRebuilds) + ")");
}

void VulkanViewportBackend::destroyMaterialPreviewGlassPipelines() {
    setMaterialPreviewTransmissionPipeline(m_materialPreviewTransmission, VK_NULL_HANDLE);
    if (m_device && m_device->getDevice()) {
        VkDevice device = m_device->getDevice();
        if (m_mpGlassOpaquePipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, m_mpGlassOpaquePipeline, nullptr);
        }
        if (m_mpGlassTransmissionPipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(device, m_mpGlassTransmissionPipeline, nullptr);
        }
    }
    m_mpGlassOpaquePipeline = VK_NULL_HANDLE;
    m_mpGlassTransmissionPipeline = VK_NULL_HANDLE;
    m_mpGlassTransmissionRenderPass = VK_NULL_HANDLE;
    m_mpGlassMask = 0u;
    m_mpGlassTexPages = 0u;
}

void VulkanViewportBackend::ensureMaterialPreviewGlassPipelines() {
    if (!m_mpSpecRecipe || m_mpSpecFailed || !m_device || !m_device->getDevice()) {
        return;
    }
    if ((m_mpSpecMask & kMpSpecGlass) == 0u) {
        if (m_mpGlassOpaquePipeline != VK_NULL_HANDLE ||
            m_mpGlassTransmissionPipeline != VK_NULL_HANDLE) {
            drainInteractiveViewportInFlight();
            destroyMaterialPreviewGlassPipelines();
        }
        return;
    }
    const VkRenderPass transRp =
        getMaterialPreviewTransmissionLoadRenderPass(m_materialPreviewTransmission);
    const bool opaqueReady =
        m_mpGlassOpaquePipeline != VK_NULL_HANDLE &&
        m_mpGlassMask == m_mpSpecMask &&
        m_mpGlassTexPages == m_mpSpecTexPages;
    const bool transReady =
        transRp == VK_NULL_HANDLE ||
        (m_mpGlassTransmissionPipeline != VK_NULL_HANDLE &&
         m_mpGlassTransmissionRenderPass == transRp &&
         m_mpGlassMask == m_mpSpecMask &&
         m_mpGlassTexPages == m_mpSpecTexPages);
    if (opaqueReady && transReady) {
        setMaterialPreviewTransmissionPipeline(
            m_materialPreviewTransmission, m_mpGlassTransmissionPipeline);
        return;
    }

    MaterialPreviewSpecRecipe& recipe = *m_mpSpecRecipe;
    const std::filesystem::path dir(recipe.shaderDir);
    std::vector<uint32_t> vertWords, fragWords;
    VkDevice device = m_device->getDevice();
    const char* vertexShader = recipe.bindings.size() == 7
        ? "material_preview_skinned_motion.spv" : "material_preview.spv";
    if (!readSpirv(dir / vertexShader, vertWords) ||
        !readSpirv(dir / Backend::MaterialTextureBinding::shaderName(*m_device, "material_preview_frag.spv"), fragWords)) {
        return;
    }
    auto makeModule = [&](const std::vector<uint32_t>& words) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = words.size() * sizeof(uint32_t);
        ci.pCode = words.data();
        VkShaderModule module = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device, &ci, nullptr, &module) != VK_SUCCESS) {
            return VkShaderModule(VK_NULL_HANDLE);
        }
        return module;
    };
    VkShaderModule vert = makeModule(vertWords);
    VkShaderModule frag = makeModule(fragWords);
    if (!vert || !frag) {
        if (vert) vkDestroyShaderModule(device, vert, nullptr);
        if (frag) vkDestroyShaderModule(device, frag, nullptr);
        return;
    }

    MaterialPreviewSpecStorage spec{};
    fillMaterialPreviewSpec(m_mpSpecMask | kMpSpecGlass, spec, m_mpSpecTexPages);
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName = "main";
    stages[1].pSpecializationInfo = &spec.info;

    VkPipeline newOpaque = VK_NULL_HANDLE;
    VkGraphicsPipelineCreateInfo opaqueInfo = recipe.info;
    opaqueInfo.stageCount = 2;
    opaqueInfo.pStages = stages;
    const VkResult opaqueRes = vkCreateGraphicsPipelines(
        device, Backend::currentViewportPipelineCache(device), 1, &opaqueInfo, nullptr, &newOpaque);

    VkPipeline newTrans = VK_NULL_HANDLE;
    if (opaqueRes == VK_SUCCESS && transRp != VK_NULL_HANDLE && !recipe.blendAttachments.empty()) {
        VkPipelineColorBlendStateCreateInfo transBlend = recipe.colorBlend;
        transBlend.attachmentCount = 1u;
        transBlend.pAttachments = recipe.blendAttachments.data();
        VkGraphicsPipelineCreateInfo transInfo = opaqueInfo;
        transInfo.renderPass = transRp;
        transInfo.pColorBlendState = &transBlend;
        if (vkCreateGraphicsPipelines(
                device, Backend::currentViewportPipelineCache(device), 1,
                &transInfo, nullptr, &newTrans) != VK_SUCCESS) {
            newTrans = VK_NULL_HANDLE;
        }
    }

    vkDestroyShaderModule(device, vert, nullptr);
    vkDestroyShaderModule(device, frag, nullptr);

    if (opaqueRes == VK_SUCCESS && newOpaque != VK_NULL_HANDLE) {
        Backend::markViewportPipelineCacheDirty(device);
        drainInteractiveViewportInFlight();
        destroyMaterialPreviewGlassPipelines();
        m_mpGlassOpaquePipeline = newOpaque;
        m_mpGlassTransmissionPipeline = newTrans;
        m_mpGlassTransmissionRenderPass = (newTrans != VK_NULL_HANDLE) ? transRp : VK_NULL_HANDLE;
        m_mpGlassMask = m_mpSpecMask;
        m_mpGlassTexPages = m_mpSpecTexPages;
        setMaterialPreviewTransmissionPipeline(
            m_materialPreviewTransmission, m_mpGlassTransmissionPipeline);
        Backend::saveViewportPipelineCache(device);
    } else if (newTrans != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, newTrans, nullptr);
    }
}

RasterAppliedState VulkanViewportBackend::sampleRasterAppliedState() const {
    RasterAppliedState out = VulkanBackendAdapter::sampleRasterAppliedState();
    const bool active = m_mpSpecRecipe != nullptr && !m_mpSpecFailed;
    out.material_spec_active = active;
    const uint32_t mask = active ? m_mpSpecMask : kMpSpecAll;
    out.material_spec_terrain = (mask & kMpSpecTerrain) != 0;
    out.material_spec_graph = (mask & kMpSpecGraph) != 0;
    out.material_spec_weather = (mask & kMpSpecWeather) != 0;
    out.material_spec_glass = (mask & kMpSpecGlass) != 0;
    out.material_spec_rebuilds = m_mpSpecRebuilds;
    return out;
}

VkPipeline VulkanBackendAdapter::materialPreviewShadingPipeline(
    const RasterMeshBuffer& mesh, bool depthPrepassActive) const {
    if (depthPrepassActive && m_interactiveViewport.materialPreviewCoveredPipeline &&
        rasterMeshHasExactCoverage(mesh.materialUsage, mesh.cpuMatIds, mesh.vertexCount,
            m_cachedGpuMaterials, m_interactiveViewport.materialPreviewBoundMaterialCount,
            m_rasterMaterialPrograms, m_interactiveViewport.materialPreviewUsesExternalMaterials))
        return m_interactiveViewport.materialPreviewCoveredPipeline;
    return m_interactiveViewport.materialPreviewPipeline;
}
} // namespace Backend
