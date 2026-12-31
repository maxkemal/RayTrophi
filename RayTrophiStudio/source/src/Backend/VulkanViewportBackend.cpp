#include "Backend/VulkanStartupDiagnostics.h"
#include "../Hair/HairRasterGpuVulkan.h"
#include "../Hair/HairRasterShadingVulkan.h"
#include "../UI/CharacterStudioView.h"
#include "Viewport/TreeCardBake.h"
#include "Backend/TerrainRasterVulkan.h"
#include "../Viewport/RayFusionScatterRevision.h"
#include "../Viewport/PlantCardMesh.h"
#include "../Viewport/PlantVertexTint.h"
#include "../Viewport/RasterMeshKeep.h"
#include "LiveWorld/SceneSpawns.h"
#include "../Viewport/RayFusionShadowGroups.h"
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
#include "Viewport/PlayerSwapchainPresenter.h"
#endif
#include "Backend/VulkanFailureReporting.h"
#include "Backend/VulkanMaterialTextureBinding.h"
#include "Backend/VulkanViewportBackend.h"
#include "Backend/VulkanShapePass.h"
#include "../Fauna/Render/InsectRender.h"
#include "../Fauna/Render/CreatureModelSweep.h"
#include "Backend/MeshTopologyEdits.h"
#include "Backend/TransientVfxRaster.h"
#include "Input/BodyProxy.h"
#include "RayFusion/RasterQualityState.h"
#include "Viewport/BodyCapsuleShadows.h"
#include "Viewport/RayFusionSphereImpostor.h"
#include "Viewport/ScatterLod.h"
#include "Viewport/ScatterLodSource.h"
#include "Core/ResidencyManager.h"
#include "FoliageWindSystem.h"
#include "Vegetation/PlantWind.h"
#include "Atmosphere/AtmosphereClimate.h"
#include "Viewport/LowPowerGpuPolicy.h"
#include "Viewport/RayFusionViewportPasses.h"
#include "Viewport/RayFusionScatterCap.h"
#include "SnowPatch.h"
#include "ViewportStartupJobs.h"
#include "CloudSceneBuild.h"
#include "Viewport/ViewportPipelineCache.h"
#include "Viewport/VolumetricLight.h"

#include <stdexcept>
#ifdef RT_PLAYER
#include "Backend/AerialFroxelParams.h"
#include "Backend/CloudParams.h"
#include "Core/RuntimeProjectHost.h"
#endif
#include "Fluid/FluidRenderProxy.h"
#include "HittableInstance.h"
#include "HittableList.h"
#include "InstanceManager.h"
#include "ParallelBVHNode.h"
#include "PerfProfile.h"
#include "TerrainSemanticMap.h"
#include "Texture.h"
#include "Triangle.h"
#include "Viewport/RasterBackground.h"
#include "Viewport/RasterImageBarrier.h"
#include "Viewport/RasterInstanceUpload.h"
#include "Viewport/RasterPostDof.h"
#include "Viewport/RasterRefitUploads.h"
#include "Viewport/RasterSkinningBatch.h"
#include "Water/WaterVulkanRenderer.h"
#include "Water/WaterWorld.h"
#include "Viewport/RasterViewportFrameRing.h"
#include "../Viewport/RasterStartupTrace.h"
#include "Viewport/SphereImpostorAvailability.h"
#include <algorithm>
#include <tuple>
#include <utility>
#include <chrono>
#include <cmath>

#if defined(_WIN32)
#include <excpt.h>
#include <windows.h>

#endif
#include "Backend/ObjectRayVisibility.h"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include "Api/RtApiViewport.h"
#include "Viewport/ShadowCasterDirty.h"
#include "RasterUploadBatch.h"

extern RenderSettings render_settings;
extern bool g_vulkan_device_lost;
extern std::string g_vulkan_device_lost_msg;

namespace Backend {
#include "../Viewport/ScatterLibraryAudit.inl"
#include "../Viewport/ScatterPageViewport.inl"
// Defined in Viewport/MaterialPreviewShadow.cpp. Declared here instead of in
// VulkanBackend.h so one instrumentation bit does not rebuild everything.
bool materialPreviewShadowAtlasDrawnLastRecord();
namespace {

// ===========================================================================
// RayFusion reflection G-buffer
// ===========================================================================
// *** Bu iki format UC yerde yasiyor: burada, `material_preview_frag.frag`'in
//   location=1/2 cikislarinda, ve `reflection_trace.comp`'un okumasinda.
//
// ★★★ NEDEN IKI EKLENTI, tek RGBA16F degil: speküler agirlik
//   (F0*brdf.x + brdf.y) bir RENKTIR, skaler degil -- altinin yansimasi altin
//   rengindedir. Uc kanal tint + bir kanal roughness zaten dordu doldurur, ve
//   normal icin yer kalmaz. Agirligi luminansa indirip tek eklentiye sigdirmak
//   tam olarak kullanicinin sordugu durumu (metalik tint) bozardi.
//
// ★ Normal 16F: oct kodlamada ~0,06 derece hata. Roughness 0,05'te lob ~3
//   derece genis oldugu icin bu hata lobun ALTINDA kalir. 8-bit'e dusurmek o
//   siralamayi TERSINE cevirir ve belirtisi "aynada basamaklanma" olur.

// ===========================================================================
// Realtime post (raster_post.comp) yardimcilari
// ===========================================================================
// *** Push-constant blogu IKI yerde yasiyor: burada ve raster_post.comp icinde.
//   Alan SIRASI ve TIPLERI birebir ayni olmali; bir alani birinde buyutup
//   otekinde birakmak, kalan alanlarin SESSIZCE kaymasi demektir ve belirti
//   "DoF yanlis yerde bulanistiriyor" olur, "ABI kaydi" degil.
//   (Ayni tuzak icin bkz. tonemap push-constant, VulkanBackend.cpp.)
struct RasterPostPush {
  uint32_t width;
  uint32_t height;

  float postExposure;
  float postGamma;
  float postSaturation;
  float postColorTemperature;
  float postVignetteStrength;
  uint32_t postToneMapping;
  uint32_t postVignetteEnabled;
  float postCameraExposure;

  float focusDist;
  float lensRadius;
  float tanHalfFovY;
  float depthA;
  float depthB;
  float depthC;
  float maxCoC;
  uint32_t maxTaps;

  uint32_t
      aerialEnabled; // bit 0: binding 3 holds a froxel built for this frame's
                     // camera, bit 1: binding 4 holds this frame's light volume
  float fogDistance; // m, sky pixels read the fog-only blocks out to here
};
static_assert(sizeof(RasterPostPush) == 80u, "raster_post push ABI changed");

// ★ rasterImageBarrier ARTIK Viewport/RasterImageBarrier.h icinde (Backend
//   namespace'inde, inline). Buradaki anonim-namespace kopyasi ikinci bir
//   ceviri biriminden erisilemiyordu; RT golge gecisi ayni bariyeri
//   kullanacagi icin gövde paylasildi. Cagri yerleri degismedi.

#if defined(_WIN32)
static VkResult
safeCreateMaterialPreviewPipeline(VkDevice device,
                                  const VkGraphicsPipelineCreateInfo *info,
                                  VkPipeline *outPipeline) {
  VkResult result = VK_ERROR_INITIALIZATION_FAILED;
  VkPipelineCache cache = Backend::currentViewportPipelineCache(device);
  __try {
    result =
        vkCreateGraphicsPipelines(device, cache, 1, info, nullptr, outPipeline);
  } __except (EXCEPTION_EXECUTE_HANDLER) {
    if (outPipeline)
      *outPipeline = VK_NULL_HANDLE;
    result = VK_ERROR_INITIALIZATION_FAILED;
  }
  if (result == VK_SUCCESS) {
    Backend::markViewportPipelineCacheDirty(device);
  }
  return result;
}
#else
static VkResult
safeCreateMaterialPreviewPipeline(VkDevice device,
                                  const VkGraphicsPipelineCreateInfo *info,
                                  VkPipeline *outPipeline) {
  const VkResult result = vkCreateGraphicsPipelines(
      device, Backend::currentViewportPipelineCache(device), 1, info, nullptr,
      outPipeline);
  if (result == VK_SUCCESS) {
    Backend::markViewportPipelineCacheDirty(device);
  }
  return result;
}
#endif

inline bool
viewportMatchesNodeNameForInstance(const std::string &instanceNodeName,
                                   const std::string &queryNodeName) {
  if (queryNodeName.empty() || instanceNodeName.empty())
    return false;
  if (instanceNodeName == queryNodeName)
    return true;
  const std::string matPrefix = queryNodeName + "_mat_";
  return instanceNodeName.rfind(matPrefix, 0) == 0;
}

inline std::vector<uint32_t> loadViewportSPV(const std::string &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file.is_open())
    return {};

  const std::streamsize size = file.tellg();
  if (size <= 0 || (size % static_cast<std::streamsize>(sizeof(uint32_t))) != 0)
    return {};

  std::vector<uint32_t> buffer(static_cast<size_t>(size) / sizeof(uint32_t));
  file.seekg(0, std::ios::beg);
  if (!file.read(reinterpret_cast<char *>(buffer.data()), size)) {
    return {};
  }
  return buffer;
}

static uint64_t estimateViewportTextureBytes(const Texture *tex,
                                             uint32_t uploadChannels) {
  if (!tex || tex->width <= 0 || tex->height <= 0)
    return 0;
  const uint64_t pixelCount =
      static_cast<uint64_t>(tex->width) * static_cast<uint64_t>(tex->height);
  if (tex->is_hdr) {
    return pixelCount * (uploadChannels <= 1 ? 4ull : 16ull);
  }
  return pixelCount * static_cast<uint64_t>((std::max)(1u, uploadChannels));
}

static std::string buildViewportSceneTextureKey(const Texture *tex,
                                                TextureType textureType,
                                                bool forceLinear,
                                                bool preferSingleChannel) {
  if (!tex)
    return {};

  std::ostringstream oss;
  if (!tex->name.empty()) {
    oss << "tex:" << tex->name;
  } else {
    oss << "tex_ptr:" << reinterpret_cast<uintptr_t>(tex);
  }
  oss << "|type=" << static_cast<uint32_t>(textureType)
      << "|forceLinear=" << (forceLinear ? 1 : 0)
      << "|preferSingle=" << (preferSingleChannel ? 1 : 0)
      << "|hdr=" << (tex->is_hdr ? 1 : 0);
  return oss.str();
}

static TextureHandle
registerViewportTerrainSplatTexture(SceneTextureManager *manager,
                                    const Texture *tex) {
  if (!manager || !tex || !tex->is_loaded()) {
    return {};
  }

  return manager->registerTextureKey(
      buildViewportSceneTextureKey(tex, TextureType::Unknown, true, false),
      TextureConsumer::RasterPreview,
      static_cast<uint32_t>((std::max)(0, tex->width)),
      static_cast<uint32_t>((std::max)(0, tex->height)),
      estimateViewportTextureBytes(tex, 4u));
}

// ── Preview environment map bake (CPU replication of
// material_preview_frag.frag GLSL) ── Generates a 128×64 RGBA32F
// equirectangular map from the procedural studio/outdoor functions so the
// fragment shader can do a single texture lookup for specular reflections
// instead of the former analytical approximation.

struct BakeVec3 {
  float x, y, z;
};

static inline float bkDot(BakeVec3 a, BakeVec3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
static inline BakeVec3 bkNorm(BakeVec3 v) {
  float l = std::sqrtf(v.x * v.x + v.y * v.y + v.z * v.z);
  return (l > 1e-7f) ? BakeVec3{v.x / l, v.y / l, v.z / l} : BakeVec3{0, 1, 0};
}
static inline float bkSmooth(float e0, float e1, float x) {
  float t = std::fmaxf(0.f, std::fminf(1.f, (x - e0) / (e1 - e0)));
  return t * t * (3.f - 2.f * t);
}
static inline float bkMix(float a, float b, float t) {
  return a * (1.f - t) + b * t;
}
static inline float bkClamp(float v, float lo, float hi) {
  return std::fmaxf(lo, std::fminf(hi, v));
}

static BakeVec3 bakeStudioEnv(BakeVec3 dir) {
  float up = bkClamp(dir.y * 0.5f + 0.5f, 0.f, 1.f);
  float t = bkSmooth(0.05f, 1.f, up);
  BakeVec3 base{bkMix(0.07f, 0.42f, t), bkMix(0.07f, 0.44f, t),
                bkMix(0.08f, 0.46f, t)};

  auto lobe = [&](BakeVec3 d, float exp_) {
    return std::powf(std::fmaxf(bkDot(dir, bkNorm(d)), 0.f), exp_);
  };
  float key = lobe({0.62f, 0.54f, 0.56f}, 28.f);
  float fill = lobe({-0.52f, 0.38f, 0.76f}, 20.f);
  float rim = lobe({-0.18f, 0.26f, -0.95f}, 56.f);

  return {
      base.x + 1.00f * 1.8f * key + 0.72f * 0.9f * fill + 0.95f * 0.7f * rim,
      base.y + 0.98f * 1.8f * key + 0.80f * 0.9f * fill + 0.96f * 0.7f * rim,
      base.z + 0.95f * 1.8f * key + 0.96f * 0.9f * fill + 1.00f * 0.7f * rim};
}

static BakeVec3 bakeOutdoorEnv(BakeVec3 dir) {
  float up = bkClamp(dir.y * 0.5f + 0.5f, 0.f, 1.f);
  BakeVec3 sky{bkMix(0.22f, 0.55f, bkSmooth(0.1f, 1.f, up)),
               bkMix(0.26f, 0.70f, bkSmooth(0.1f, 1.f, up)),
               bkMix(0.32f, 0.96f, bkSmooth(0.1f, 1.f, up))};
  BakeVec3 gnd{0.12f, 0.10f, 0.08f};
  float sun = std::powf(
      std::fmaxf(bkDot(dir, bkNorm({0.32f, 0.82f, 0.46f})), 0.f), 220.f);
  float sunScale = 2.2f;
  return {bkMix(gnd.x, sky.x, up) + 1.0f * sunScale * sun,
          bkMix(gnd.y, sky.y, up) + 0.96f * sunScale * sun,
          bkMix(gnd.z, sky.z, up) + 0.82f * sunScale * sun};
}

// Returns a 128×64 RGBA32F buffer (4 floats/pixel, alpha = 1).
static std::vector<float> bakeEnvMap(bool outdoor) {
  constexpr int W = 128, H = 64;
  std::vector<float> pixels(W * H * 4);
  constexpr float PI = 3.14159265359f;
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      float u = (x + 0.5f) / float(W);
      float v = (y + 0.5f) / float(H);
      float phi = (2.f * u - 1.f) * PI; // -π … π
      float theta = v * PI;             // 0 … π (top→bottom)
      BakeVec3 dir{std::sinf(theta) * std::cosf(phi), std::cosf(theta),
                   std::sinf(theta) * std::sinf(phi)};
      BakeVec3 c = outdoor ? bakeOutdoorEnv(dir) : bakeStudioEnv(dir);
      float *p = &pixels[(y * W + x) * 4];
      p[0] = c.x;
      p[1] = c.y;
      p[2] = c.z;
      p[3] = 1.f;
    }
  }
  return pixels;
}

} // namespace

VulkanViewportBackend::~VulkanViewportBackend() {
  collectRetiredSpawns(true);
#if defined(RT_PLAYER) && defined(_WIN32)
  if (m_device && m_device->isInitialized()) {
    drainInFlightTraces();
    destroyDirectRtBillboards();
  }
#endif
  if (m_device) {
    destroyRasterFsr();
    m_syncBillboardVertices.release(*m_device);
    if (m_rasterSkinningBatch) {
      m_rasterSkinningBatch->reset(m_device.get());
    }
  }
#ifdef RT_PLAYER
  drainInteractiveViewportInFlight();
  m_playerDepthCard.reset();
#endif
}

void VulkanViewportBackend::drainInteractiveViewportInFlight(const char* reason) {
  // A resource drain, not a presentation stall: the two are counted apart so
  // telemetry can say WHY the host blocked. If resource_drains climbs with
  // frame count, some edit path is mutating a buffer every frame and the
  // frame ring is producing no parallelism at all.
  if (m_rasterFrameRing)
    m_rasterFrameRing->waitAll(true, reason);
  // ★ Async one-shots too (2026-11-24): the RayFusion TLAS refresh is now
  //   recorded and submitted without a host wait (createTLAS recorded mode),
  //   like the wet-paint texture copies. Every caller of this drain means
  //   "nothing queued still touches what I am about to destroy/rewrite" -
  //   BLAS teardown and refit read by an in-flight TLAS build included.
  if (m_device)
    m_device->reclaimAsyncCommands(true);
}

void VulkanViewportBackend::setInteractiveViewportSynchronousPresent(
    bool enabled) {
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
  if (enabled && !m_rasterSynchronousPresent &&
      AppRuntime::PlayerSwapchainPresenter::instance().active()) {
    m_interactiveViewport.dirty = true;
  }
#endif
  if (enabled && !m_rasterSynchronousPresent && wantsDirectRtPresentation()) {
    requestPresentRefresh();
  }
  m_rasterSynchronousPresent = enabled;
}

bool VulkanViewportBackend::getInteractiveViewportFrameTelemetry(
    RasterFrameTelemetry &out) const {
  if (!m_rasterTelemetry.available)
    return false;
  out = m_rasterTelemetry;
  return true;
}

void VulkanViewportBackend::renderProgressive(void *outSurface, void *outWindow,
                                              void *outRenderer, int width,
                                              int height, void *outFramebuffer,
                                              void *outTexture) {
  renderProgressiveImpl(outSurface, outWindow, outRenderer, width, height,
                        outFramebuffer, outTexture);
}

void VulkanViewportBackend::uploadTerrainLayerMaterials(
    const std::vector<TerrainLayerData> &layers) {
  // Viewport-only implementation: does NOT call the RT base class path.
  // No RT descriptor sets are touched — this backend has no RT pipeline.
  if (!m_device || !m_device->isInitialized())
    return;
  drainInteractiveViewportInFlight();
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  m_device->waitIdle();

  // Convert IBackend::TerrainLayerData → VkTerrainLayerData.
  // Terrain masks are uploaded separately from the material texture batch.
  const int64_t nextTextureIdBeforeTerrain = m_nextTextureID;
  std::vector<VulkanRT::VkTerrainLayerData> gpuLayers;
  gpuLayers.reserve(layers.size());

  for (const auto &ld : layers) {
    VulkanRT::VkTerrainLayerData gld{};
    // Eight slots: 0-3 splat-weighted, 4-7 semantic overlays.
    for (int k = 0; k < 8; ++k) {
      gld.layer_mat_id[k] = ld.layer_mat_id[k];
      gld.layer_uv_scale[k] = ld.layer_uv_scale[k];
    }
    for (int k = 0; k < 4; ++k)
      gld.overlay_strength[k] = ld.overlayStrength[k];
    gld.overlay_mask = ld.overlayMask;
    gld.layer_count = ld.layer_count;

    // Resolve splat map: check viewport texture cache first, upload if missing.
    if (ld.splatMapTexture) {
      Texture *splatTex = reinterpret_cast<Texture *>(ld.splatMapTexture);
      if (splatTex && splatTex->is_loaded()) {
        uint64_t cacheKey = static_cast<uint64_t>(ld.splatMapTexture) << 1;
        TextureHandle sceneHandle{};
        if (m_sceneTextureManager) {
          sceneHandle = registerViewportTerrainSplatTexture(
              m_sceneTextureManager.get(), splatTex);
        }
        if (splatTex->vulkan_dirty) {
          if (sceneHandle.isValid() && m_sceneTextureManager) {
            int64_t pooledId = 0;
            if (m_sceneTextureManager->tryGetVulkanTextureId(
                    sceneHandle, sceneTextureOwnerScope(), pooledId) &&
                pooledId != 0) {
              m_sceneTextureManager->clearVulkanBacking(
                  sceneTextureOwnerScope(), pooledId);
              this->destroyTexture(pooledId);
            }
          }
          auto oldIt = m_uploadedImageIDs.find(cacheKey);
          if (oldIt != m_uploadedImageIDs.end()) {
            int64_t oldId = oldIt->second;
            if (oldId)
              this->destroyTexture(oldId);
          }
          splatTex->clearVulkanDirty();
        }
        if (sceneHandle.isValid() && m_sceneTextureManager) {
          int64_t existingSceneTextureId = 0;
          VulkanRT::ImageHandle existingSceneImage{};
          if (m_sceneTextureManager->tryGetVulkanTextureId(
                  sceneHandle, sceneTextureOwnerScope(),
                  existingSceneTextureId) &&
              existingSceneTextureId != 0 &&
              tryGetUploadedImageHandle(existingSceneTextureId,
                                        existingSceneImage)) {
            m_uploadedImageIDs[cacheKey] = existingSceneTextureId;
            m_textureIdToCacheKey[existingSceneTextureId] = cacheKey;
          }
        }
        auto it = m_uploadedImageIDs.find(cacheKey);
        if (it != m_uploadedImageIDs.end()) {
          gld.splat_map_tex = static_cast<uint32_t>(it->second);
        } else {
          const auto &px = splatTex->pixels;
          if (!px.empty()) {
            std::vector<uint8_t> tmp(splatTex->width * splatTex->height * 4);
            for (size_t i = 0; i < px.size(); ++i) {
              tmp[i * 4 + 0] = px[i].r;
              tmp[i * 4 + 1] = px[i].g;
              tmp[i * 4 + 2] = px[i].b;
              tmp[i * 4 + 3] = px[i].a;
            }
            int64_t id = this->uploadTexture2D(
                tmp.data(), splatTex->width, splatTex->height, 4, false, false);
            if (id > 0) {
              m_uploadedImageIDs[cacheKey] = id;
              m_textureIdToCacheKey[id] = cacheKey;
              registerSceneTextureUpload(sceneHandle, id);
              gld.splat_map_tex = static_cast<uint32_t>(id);
            }
          }
        }
      }
    }

    // Bare uids collide with the (uid << 2) | flags keys of material textures.
    constexpr uint64_t kTerrainMapKey = 1ull << 63;
    gld.macro_color_tex = 0;
    if (ld.macroColorTexture) {
      Texture *macroTex = reinterpret_cast<Texture *>(ld.macroColorTexture);
      const uint64_t cacheKey = kTerrainMapKey | (uint64_t)macroTex->m_uid;

      TextureHandle sceneHandle{};
      if (m_sceneTextureManager) {
        sceneHandle = registerViewportTerrainSplatTexture(
            m_sceneTextureManager.get(), macroTex);
      }

      auto it = m_uploadedImageIDs.find(cacheKey);
      if (it != m_uploadedImageIDs.end()) {
        gld.macro_color_tex = static_cast<uint32_t>(it->second);
      } else {
        const auto &px = macroTex->pixels;
        if (!px.empty()) {
          std::vector<uint8_t> tmp(macroTex->width * macroTex->height * 4);
          for (size_t i = 0; i < px.size(); ++i) {
            tmp[i * 4 + 0] = px[i].r;
            tmp[i * 4 + 1] = px[i].g;
            tmp[i * 4 + 2] = px[i].b;
            tmp[i * 4 + 3] = px[i].a;
          }
          int64_t id = this->uploadTexture2D(tmp.data(), macroTex->width,
                                             macroTex->height, 4, false, false);
          if (id > 0) {
            m_uploadedImageIDs[cacheKey] = id;
            m_textureIdToCacheKey[id] = cacheKey;
            registerSceneTextureUpload(sceneHandle, id);
            gld.macro_color_tex = static_cast<uint32_t>(id);
          }
        }
      }
    }
    gld.macro_color_strength = ld.macroColorStrength;
    gld.semantic_map_tex = 0;
    if (ld.semanticMapTexture) {
      const auto *semanticTexture =
          reinterpret_cast<const Texture *>(ld.semanticMapTexture);
      const uint64_t semanticKey =
          kTerrainMapKey | static_cast<uint64_t>(semanticTexture->m_uid);
      auto semanticIt = m_uploadedImageIDs.find(semanticKey);
      if (semanticIt != m_uploadedImageIDs.end()) {
        gld.semantic_map_tex = static_cast<uint32_t>(semanticIt->second);
      } else {
        const std::vector<uint8_t> rgba =
            TerrainSemanticMap::rgbaBytes(*semanticTexture);
        if (!rgba.empty()) {
          const int64_t id =
              this->uploadTexture2D(rgba.data(), semanticTexture->width,
                                    semanticTexture->height, 4, false, false);
          if (id > 0) {
            m_uploadedImageIDs[semanticKey] = id;
            m_textureIdToCacheKey[id] = semanticKey;
            gld.semantic_map_tex = static_cast<uint32_t>(id);
          }
        }
      }
    }
    gld.semantic_wet_darkening = ld.semanticWetDarkening;
    gld.semantic_wet_roughness = ld.semanticWetRoughness;
    // The trailing pad became overlay_mask, written above from
    // ld.overlayMask. Zeroing it here would clear every overlay binding.

    gpuLayers.push_back(gld);
  }

  // Upload terrain layer SSBO to this backend's device (no RT descriptor
  // touched).
  m_device->updateTerrainLayerBuffer(
      gpuLayers.data(), gpuLayers.size() * sizeof(VulkanRT::VkTerrainLayerData),
      static_cast<uint32_t>(gpuLayers.size()));
  publishTerrainMapsLocked(gpuLayers, m_nextTextureID != nextTextureIdBeforeTerrain);

  // Update material preview descriptor binding 3.
  const VkDescriptorSet ds = m_interactiveViewport.materialPreviewDescSet;
  if (ds == VK_NULL_HANDLE || !m_device->m_terrainLayerBuffer.buffer)
    return;
  VkDevice vkDev = m_device->getDevice();
  if (!vkDev)
    return;

  VkDescriptorBufferInfo tbi{};
  tbi.buffer = m_device->m_terrainLayerBuffer.buffer;
  tbi.offset = 0;
  tbi.range = m_device->m_terrainLayerBuffer.size > 0
                  ? m_device->m_terrainLayerBuffer.size
                  : VK_WHOLE_SIZE;
  VkWriteDescriptorSet wds{};
  wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
  wds.dstSet = ds;
  wds.dstBinding = 3;
  wds.descriptorCount = 1;
  wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  wds.pBufferInfo = &tbi;
  vkUpdateDescriptorSets(vkDev, 1, &wds, 0, nullptr);
  m_interactiveViewport.dirty = true;
}

void VulkanViewportBackend::setInteractiveViewportMatcap(int64_t textureID) {
  this->setInteractiveViewportMatcapImpl(textureID);
}

void VulkanViewportBackend::setInteractiveViewportMatcapPreset(int preset) {
  this->setInteractiveViewportMatcapPresetImpl(preset);
}

void VulkanViewportBackend::setInteractiveViewportMatcapImpl(
    int64_t textureID) {
  drainInteractiveViewportInFlight();
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  if (!m_device)
    return;

  if (textureID <= 0) {
    m_interactiveViewport.matcapUserLoaded = false;
    m_interactiveViewport.dirty = true;
    SCENE_LOG_INFO("[Matcap] Cleared — reverting to procedural matcap");
    return;
  }

  auto it = m_uploadedImages.find(textureID);
  if (it == m_uploadedImages.end()) {
    SCENE_LOG_INFO("[Matcap] textureID not found in uploaded images");
    return;
  }

  VkDevice vkDevice = m_device->getDevice();
  m_interactiveViewport.matcapImage = it->second;
  m_interactiveViewport.matcapUserLoaded = true;

  if (m_interactiveViewport.matcapDescSet == VK_NULL_HANDLE &&
      m_interactiveViewport.matcapDescPool != VK_NULL_HANDLE &&
      m_interactiveViewport.matcapDescLayout != VK_NULL_HANDLE) {
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = m_interactiveViewport.matcapDescPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &m_interactiveViewport.matcapDescLayout;
    vkAllocateDescriptorSets(vkDevice, &dsai,
                             &m_interactiveViewport.matcapDescSet);
  }

  if (m_interactiveViewport.matcapDescSet != VK_NULL_HANDLE &&
      m_interactiveViewport.matcapImage.image) {
    VkDescriptorImageInfo di{};
    di.sampler = m_interactiveViewport.matcapImage.sampler;
    di.imageView = m_interactiveViewport.matcapImage.view;
    di.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet wds{};
    wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds.dstSet = m_interactiveViewport.matcapDescSet;
    wds.dstBinding = 0;
    wds.dstArrayElement = 0;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wds.pImageInfo = &di;

    vkUpdateDescriptorSets(vkDevice, 1, &wds, 0, nullptr);
    SCENE_LOG_INFO(
        "[Matcap] Texture bound: " + std::to_string(it->second.width) + "x" +
        std::to_string(it->second.height));
  } else {
    SCENE_LOG_INFO(
        "[Matcap] WARNING: Could not bind texture — descSet=" +
        std::to_string((uintptr_t)m_interactiveViewport.matcapDescSet) +
        " pool=" +
        std::to_string((uintptr_t)m_interactiveViewport.matcapDescPool) +
        " layout=" +
        std::to_string((uintptr_t)m_interactiveViewport.matcapDescLayout));
  }

  m_interactiveViewport.dirty = true;
}

void VulkanViewportBackend::setInteractiveViewportMatcapPresetImpl(int preset) {
  drainInteractiveViewportInFlight();
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  if (!m_device)
    return;

  if (preset < 0)
    preset = 0;
  if (preset > 9)
    preset = 9;
  m_interactiveViewport.matcapUserLoaded = false;
  m_interactiveViewport.matcapPreset = preset;
  m_interactiveViewport.dirty = true;
  SCENE_LOG_INFO("[Matcap] Preset selected: " + std::to_string(preset));
}

void VulkanViewportBackend::setExternalMaterialBuffer(VkBuffer buffer,
                                                      VkDeviceSize size) {
  drainInteractiveViewportInFlight();
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  m_externalMaterialBuffer = buffer;
  m_externalMaterialBufferSize = size;
  m_externalMaterialCount = static_cast<uint32_t>(
      (size > 0) ? (size / sizeof(VulkanRT::VkGpuMaterialCore)) : 0);
  m_interactiveViewport.dirty = true;
  if (!m_device)
    return;

  VkDevice vkDevice = m_device->getDevice();
  if (vkDevice == VK_NULL_HANDLE)
    return;

  if (m_interactiveViewport.materialPreviewDescSet != VK_NULL_HANDLE) {
    VkDescriptorBufferInfo matBufInfo{};
    matBufInfo.buffer = m_externalMaterialBuffer;
    matBufInfo.offset = 0;
    matBufInfo.range = (m_externalMaterialBufferSize > 0)
                           ? m_externalMaterialBufferSize
                           : VK_WHOLE_SIZE;

    // binding 4 (cold MaterialExt): external callers hand over only the core
    // buffer — fall back to it so the binding is never left unwritten.
    VkDescriptorBufferInfo matExtBufInfo{};
    matExtBufInfo.buffer = m_device->m_materialExtBuffer.buffer
                               ? m_device->m_materialExtBuffer.buffer
                               : m_externalMaterialBuffer;
    matExtBufInfo.offset = 0;
    matExtBufInfo.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet mpWds[2]{};
    mpWds[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    mpWds[0].dstSet = m_interactiveViewport.materialPreviewDescSet;
    mpWds[0].dstBinding = 0;
    mpWds[0].dstArrayElement = 0;
    mpWds[0].descriptorCount = 1;
    mpWds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    mpWds[0].pBufferInfo = &matBufInfo;
    mpWds[1] = mpWds[0];
    mpWds[1].dstBinding = 4;
    mpWds[1].pBufferInfo = &matExtBufInfo;

    vkUpdateDescriptorSets(vkDevice, 2, mpWds, 0, nullptr);
    SCENE_LOG_INFO("[VulkanViewportBackend] External material buffer bound to "
                   "viewport descriptor set.");
  }
}

void VulkanBackendAdapter::updateMaterialPreviewSceneLightBindings() {
  if (!m_device)
    return;
  const VkDescriptorSet ds = m_interactiveViewport.materialPreviewDescSet;
  if (ds == VK_NULL_HANDLE)
    return;
  VkDevice vkDevice = m_device->getDevice();
  if (vkDevice == VK_NULL_HANDLE)
    return;

  // Scene globals: light counts plus canonical world/HDRI parameters.
  if (!m_interactiveViewport.materialPreviewSceneGlobals.buffer) {
    VulkanRT::BufferCreateInfo ci{};
    // ★★ 144 = SceneGlobals (MaterialPreviewShadow.cpp) ile ayni; arkasinda
    //   beden vekili kapsul golgeleri (Viewport/BodyCapsuleShadows.h) durur ve
    //   komut tamponunda vkCmdUpdateBuffer ile yazilir (TRANSFER_DST). Kucuk
    //   kalirsa post alanlari ya da kapsuller buffer'in DISINA duser.
    ci.size = RayFusion::kPreviewSceneGlobalsBufferBytes;
    // TRANSFER_SRC: the light relevance mask is copied to its per-slot
    // readback word inside this same buffer (BodyCapsuleShadows.cpp).
    ci.usage = VulkanRT::BufferUsage::STORAGE |
               VulkanRT::BufferUsage::TRANSFER_DST |
               VulkanRT::BufferUsage::TRANSFER_SRC;
    ci.location = VulkanRT::MemoryLocation::CPU_TO_GPU;
    m_interactiveViewport.materialPreviewSceneGlobals =
        m_device->createBuffer(ci);
    if (m_interactiveViewport.materialPreviewSceneGlobals.buffer) {
      m_interactiveViewport.materialPreviewSceneGlobalsMapped =
          m_device->mapBuffer(
              m_interactiveViewport.materialPreviewSceneGlobals);
      // Ilk kare Scene modunda acilirsa sifirlanmamis bellek isik sayisi
      // olarak okunurdu; sahne rastgele sayida hayalet isikla aydinlanir.
      if (m_interactiveViewport.materialPreviewSceneGlobalsMapped) {
        std::memset(m_interactiveViewport.materialPreviewSceneGlobalsMapped, 0,
                    RayFusion::kPreviewSceneGlobalsBufferBytes);
      }
    }
  }
  if (!m_interactiveViewport.materialPreviewSceneGlobals.buffer)
    return;

  // ★ Binding hicbir zaman bos birakilamaz: shader ikisini de STATIK olarak
  //   kullaniyor (Scene preset'i secili olmasa bile SPIR-V'de referans var),
  //   yani cizim aninda ikisinin de gecerli olmasi gerekir. Isik buffer'i
  //   yoksa materyal buffer'ina dusuyoruz -- gecerli, non-null bir SSBO;
  //   sayiyi 0 yazdigimiz icin icerigi hicbir zaman okunmaz.
  VkBuffer lightBuf = m_device->m_lightBuffer.buffer;
  uint32_t lightCount = m_device->m_lightCount;
  if (lightBuf == VK_NULL_HANDLE) {
    lightBuf = m_device->m_materialBuffer.buffer;
    lightCount = 0;
  }
  if (lightBuf == VK_NULL_HANDLE)
    return;

  // ★ Sabit globals.h'de; burada yerel bir kopya TUTULMUYOR. Iki kopya
  //   olsaydi panel "32 isik kullaniliyor" derken shader baskasini
  //   kullanabilirdi.
  const uint32_t kPreviewMaxSceneLights =
      static_cast<uint32_t>(::kMaterialPreviewMaxSceneLights);
  if (lightCount > kPreviewMaxSceneLights) {
    // ★ Kirpma SESSIZ DEGIL. Onizleme piksel basina donuyor ve golge
    //   yok, ama sinirsiz bir dongunun belirtisi "yavas" olurdu -- teshis
    //   edilmesi en zor belirti.
    static bool loggedLightClamp = false;
    if (!loggedLightClamp) {
      loggedLightClamp = true;
      SCENE_LOG_WARN("[MaterialPreview] Sahnede " + std::to_string(lightCount) +
                     " isik var; onizleme ilk " +
                     std::to_string(kPreviewMaxSceneLights) +
                     " tanesini kullanir. Rendered hepsini kullanir.");
    }
    lightCount = kPreviewMaxSceneLights;
  }

  const bool bufferChanged =
      (m_interactiveViewport.boundPreviewLightBuffer != lightBuf);
  const bool countChanged =
      (m_interactiveViewport.lastPreviewSceneLightCount != lightCount);
  if (!bufferChanged && !countChanged) {
    updateMaterialPreviewShadowWorldBindings();
    return;
  }

  // Descriptor yazmak da, mapped globals'a yazmak da ucustaki bir karenin
  // okudugu veriyi degistirir. Degisim nadir (isik duzenlemesi), o yuzden
  // drenaj kare basina degil DEGISIM basina odenir.
  drainInteractiveViewportInFlight("scene_lights");

  if (bufferChanged) {
    VkDescriptorBufferInfo lightInfo{};
    lightInfo.buffer = lightBuf;
    lightInfo.offset = 0;
    lightInfo.range = VK_WHOLE_SIZE;

    VkDescriptorBufferInfo globalsInfo{};
    globalsInfo.buffer =
        m_interactiveViewport.materialPreviewSceneGlobals.buffer;
    globalsInfo.offset = 0;
    globalsInfo.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet wds[2]{};
    wds[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds[0].dstSet = ds;
    wds[0].dstBinding = 5;
    wds[0].descriptorCount = 1;
    wds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    wds[0].pBufferInfo = &lightInfo;
    wds[1] = wds[0];
    wds[1].dstBinding = 6;
    wds[1].pBufferInfo = &globalsInfo;
    vkUpdateDescriptorSets(vkDevice, 2, wds, 0, nullptr);
    m_interactiveViewport.boundPreviewLightBuffer = lightBuf;
  }

  // The shadow/world updater owns the complete 64-byte globals ABI. A
  // partial four-uint write here would erase its flags and world mode when
  // only the light descriptor changed while the values stayed cached.
  m_interactiveViewport.lastPreviewSceneLightCount = lightCount;
  updateMaterialPreviewShadowWorldBindings();
}

void VulkanViewportBackend::destroyInteractiveViewportResourcesImpl(
    bool keepPipeline) {
  releaseRasterTargets(keepPipeline, false);
}

void VulkanViewportBackend::releaseRasterTargets(bool keepPipeline, bool preserveScene) {
  collectRetiredSpawns(true);
  if (!m_device)
    return;
  if (!keepPipeline) {
    Water::WaterVulkanRenderer::global().shutdown();
    VolumetricLight::global().shutdown(*m_device);
  }
#if defined(RT_PLAYER) && defined(_WIN32)
  if (!keepPipeline && m_device->isInitialized()) {
    if (m_rtBillboards.framebuffer)
      drainInFlightTraces();
    destroyDirectRtBillboards();
  }
#endif
  destroyRasterFsr();
  m_device->invalidateCloudSceneDescriptors();
  destroyMaterialPreviewTransmissionResources();
  if (!keepPipeline) {
    destroyMaterialPreviewFrameUniform();
    destroyMaterialPreviewSdfSurfaceResources();
    destroyMaterialPreviewVolumeResources();
    destroyMaterialPreviewShadowResources();
    destroyMaterialPreviewIblResources();
    destroyMaterialPreviewProbeResources();
    if (!preserveScene) {
      destroyRayFusionSceneAS();
      destroyRayFusionSpheres();
    } else if (m_rayFusionSpheres) {
      m_rayFusionSpheres->invalidateRenderPasses(m_device->getDevice());
    }
    if (!preserveScene && m_rasterSkinningBatch) {
      m_rasterSkinningBatch->reset(m_device.get());
    }
  }
  if (m_rasterFrameRing) {
    m_rasterFrameRing->reset();
  }
  m_hasRasterPresentedFrame = false;
  VkDevice vkDevice = m_device->getDevice();
  m_probeOverlay.reset();
#ifdef RT_PLAYER
  m_playerDepthCard.reset();
#endif

  if (m_interactiveViewport.framebuffer != VK_NULL_HANDLE) {
    vkDestroyFramebuffer(vkDevice, m_interactiveViewport.framebuffer, nullptr);
    m_interactiveViewport.framebuffer = VK_NULL_HANDLE;
  }
  // ** HDR framebuffer'i her BOYUT degisiminde yeniden yaratilir (keepPipeline
  //   ile korunan sey pipeline'lar ve render pass'ler; framebuffer boyuta
  //   baglidir). Burada birakmak, eski boyutta bir framebuffer'a cizmek
  //   demekti -- surucude tanimsiz, ekranda "yeniden boyutlandirinca
  //   bozuluyor".
  destroyVisibilityRaster(keepPipeline);
  if (m_interactiveViewport.hdrFramebuffer != VK_NULL_HANDLE) {
    vkDestroyFramebuffer(vkDevice, m_interactiveViewport.hdrFramebuffer,
                         nullptr);
    m_interactiveViewport.hdrFramebuffer = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.renderPass != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroyRenderPass(vkDevice, m_interactiveViewport.renderPass, nullptr);
    m_interactiveViewport.renderPass = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.renderPassLoad != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroyRenderPass(vkDevice, m_interactiveViewport.renderPassLoad,
                        nullptr);
    m_interactiveViewport.renderPassLoad = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.hdrRenderPassLoad != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyRenderPass(vkDevice, m_interactiveViewport.hdrRenderPassLoad,
                        nullptr);
    m_interactiveViewport.hdrRenderPassLoad = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.hdrRenderPass != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroyRenderPass(vkDevice, m_interactiveViewport.hdrRenderPass, nullptr);
    m_interactiveViewport.hdrRenderPass = VK_NULL_HANDLE;
  }
  if (m_hdrRenderPassNoMotion != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroyRenderPass(vkDevice, m_hdrRenderPassNoMotion, nullptr);
    m_hdrRenderPassNoMotion = VK_NULL_HANDLE;
  }
  if (!keepPipeline) {
    Backend::closeViewportPipelineCache(vkDevice);
  }
  if (m_interactiveViewport.solidPipelineHdr != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyPipeline(vkDevice, m_interactiveViewport.solidPipelineHdr,
                      nullptr);
    m_interactiveViewport.solidPipelineHdr = VK_NULL_HANDLE;
  }
  // Realtime post (DoF + goruntuleme donusumu). Descriptor SET'i havuzla
  // birlikte gider; ayrica free edilmez.
  if (m_interactiveViewport.postPipeline != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroyPipeline(vkDevice, m_interactiveViewport.postPipeline, nullptr);
    m_interactiveViewport.postPipeline = VK_NULL_HANDLE;
  }
  if (m_postPipelineFast != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroyPipeline(vkDevice, m_postPipelineFast, nullptr);
    m_postPipelineFast = VK_NULL_HANDLE;
  }
  if (!keepPipeline) {
    destroyRasterPostFastResources(vkDevice, m_postFast);
  }
  if (m_interactiveViewport.postPipelineLayout != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyPipelineLayout(vkDevice, m_interactiveViewport.postPipelineLayout,
                            nullptr);
    m_interactiveViewport.postPipelineLayout = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.postDescPool != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroyDescriptorPool(vkDevice, m_interactiveViewport.postDescPool,
                            nullptr);
    m_interactiveViewport.postDescPool = VK_NULL_HANDLE;
    m_interactiveViewport.postDescSet = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.postDescLayout != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroyDescriptorSetLayout(vkDevice, m_interactiveViewport.postDescLayout,
                                 nullptr);
    m_interactiveViewport.postDescLayout = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.postSampler != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroySampler(vkDevice, m_interactiveViewport.postSampler, nullptr);
    m_interactiveViewport.postSampler = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.solidPipeline != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroyPipeline(vkDevice, m_interactiveViewport.solidPipeline, nullptr);
    m_interactiveViewport.solidPipeline = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.hairLinePipeline != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyPipeline(vkDevice, m_interactiveViewport.hairLinePipeline,
                      nullptr);
    m_interactiveViewport.hairLinePipeline = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.hairLinePipelineLayout != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyPipelineLayout(
        vkDevice, m_interactiveViewport.hairLinePipelineLayout, nullptr);
    m_interactiveViewport.hairLinePipelineLayout = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.hairDescPool != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroyDescriptorPool(vkDevice, m_interactiveViewport.hairDescPool,
                            nullptr);
    m_interactiveViewport.hairDescPool = VK_NULL_HANDLE;
    m_interactiveViewport.hairDescSet = VK_NULL_HANDLE;
    Hair::RasterShading::invalidateSet(this);
  }
  if (m_interactiveViewport.hairDescLayout != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroyDescriptorSetLayout(vkDevice, m_interactiveViewport.hairDescLayout,
                                 nullptr);
    m_interactiveViewport.hairDescLayout = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.editLinePipeline != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyPipeline(vkDevice, m_interactiveViewport.editLinePipeline,
                      nullptr);
    m_interactiveViewport.editLinePipeline = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.editFacePipeline != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyPipeline(vkDevice, m_interactiveViewport.editFacePipeline,
                      nullptr);
    m_interactiveViewport.editFacePipeline = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.editPointPipeline != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyPipeline(vkDevice, m_interactiveViewport.editPointPipeline,
                      nullptr);
    m_interactiveViewport.editPointPipeline = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.editOverlayPipelineLayout != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyPipelineLayout(
        vkDevice, m_interactiveViewport.editOverlayPipelineLayout, nullptr);
    m_interactiveViewport.editOverlayPipelineLayout = VK_NULL_HANDLE;
  }
  // ★ RT golge kaynaklari pipeline korunsa bile maske goruntusu boyuta bagli;
  //   destroy tarafi kendi icinde ayirt ediyor.
  if (!keepPipeline)
    destroyRtShadowResources();
  if (!keepPipeline) {
    m_mpSpecRecipe.reset();
    snowPatch::destroy(vkDevice, m_snowColor, m_snowDepth);
    destroyMaterialPreviewCoveredPipeline();
    destroyMaterialPreviewGlassPipelines();
  }
  if (m_interactiveViewport.materialPreviewDepthPrepassPipeline !=
          VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyPipeline(vkDevice,
                      m_interactiveViewport.materialPreviewDepthPrepassPipeline,
                      nullptr);
    m_interactiveViewport.materialPreviewDepthPrepassPipeline = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.materialPreviewPipeline != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyPipeline(vkDevice, m_interactiveViewport.materialPreviewPipeline,
                      nullptr);
    m_interactiveViewport.materialPreviewPipeline = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.materialPreviewPipelineLayout != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyPipelineLayout(
        vkDevice, m_interactiveViewport.materialPreviewPipelineLayout, nullptr);
    m_interactiveViewport.materialPreviewPipelineLayout = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.materialPreviewDescPool != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyDescriptorPool(
        vkDevice, m_interactiveViewport.materialPreviewDescPool, nullptr);
    m_interactiveViewport.materialPreviewDescPool = VK_NULL_HANDLE;
    m_interactiveViewport.materialPreviewDescSet = VK_NULL_HANDLE;
    m_cloudBoundPreviewSet = VK_NULL_HANDLE;
    m_cloudShadowBound = false;
  }
  if (m_interactiveViewport.materialPreviewSceneGlobals.buffer &&
      !keepPipeline) {
    if (m_interactiveViewport.materialPreviewSceneGlobalsMapped) {
      m_device->unmapBuffer(m_interactiveViewport.materialPreviewSceneGlobals);
      m_interactiveViewport.materialPreviewSceneGlobalsMapped = nullptr;
    }
    m_device->destroyBuffer(m_interactiveViewport.materialPreviewSceneGlobals);
    m_interactiveViewport.materialPreviewSceneGlobals = {};
    // ★ Yeniden kurulumda descriptor'lar YENIDEN yazilmali. Bu iki satir
    //   olmazsa updateMaterialPreviewSceneLightBindings "degisiklik yok"
    //   deyip erken doner ve set, yok edilmis bir buffer'a bakar.
    m_interactiveViewport.boundPreviewLightBuffer = VK_NULL_HANDLE;
    m_interactiveViewport.lastPreviewSceneLightCount = UINT32_MAX;
  }
  if (m_interactiveViewport.materialPreviewDescLayout != VK_NULL_HANDLE &&
      !keepPipeline) {
    vkDestroyDescriptorSetLayout(
        vkDevice, m_interactiveViewport.materialPreviewDescLayout, nullptr);
    m_interactiveViewport.materialPreviewDescLayout = VK_NULL_HANDLE;
  }
  if (!preserveScene) {
    m_device->destroyBuffer(m_interactiveViewport.hairLineVertexBuffer);
    m_interactiveViewport.hairLineVertexCount = 0;
    Hair::RasterGpu::release(static_cast<VulkanBackendAdapter*>(this), *m_device);
    Hair::RasterShading::release(this,*m_device);
  }
  destroyParticleBillboardResources(keepPipeline);
  TransientVfxRaster::release(this, keepPipeline);
  Fauna::Render::release(this, keepPipeline);
  // Edit overlay buffers are framebuffer-size independent: keep them alive
  // across viewport resizes (keepPipeline=true), otherwise the UI-side sync
  // state still believes they are uploaded and the overlay silently
  // disappears until the next topology/selection change.
  if (!keepPipeline) {
    if (m_interactiveViewport.editPositionBuffer.buffer) {
      m_device->destroyBuffer(m_interactiveViewport.editPositionBuffer);
      m_interactiveViewport.editVertexCount = 0;
    }
    if (m_interactiveViewport.editFlagBuffer.buffer) {
      m_device->destroyBuffer(m_interactiveViewport.editFlagBuffer);
    }
    if (m_interactiveViewport.editEdgeIndexBuffer.buffer) {
      m_device->destroyBuffer(m_interactiveViewport.editEdgeIndexBuffer);
      m_interactiveViewport.editEdgeIndexCount = 0;
    }
    if (m_interactiveViewport.editFaceIndexBuffer.buffer) {
      m_device->destroyBuffer(m_interactiveViewport.editFaceIndexBuffer);
      m_interactiveViewport.editFaceIndexCount = 0;
    }
    if (m_interactiveViewport.editSelEdgeIndexBuffer.buffer) {
      m_device->destroyBuffer(m_interactiveViewport.editSelEdgeIndexBuffer);
      m_interactiveViewport.editSelEdgeIndexCount = 0;
    }
    if (m_interactiveViewport.editSelFaceIndexBuffer.buffer) {
      m_device->destroyBuffer(m_interactiveViewport.editSelFaceIndexBuffer);
      m_interactiveViewport.editSelFaceIndexCount = 0;
    }
    m_interactiveViewport.editOverlayParams = Backend::EditMeshOverlayParams{};
  }
  if (m_interactiveViewport.pipelineLayout != VK_NULL_HANDLE && !keepPipeline) {
    vkDestroyPipelineLayout(vkDevice, m_interactiveViewport.pipelineLayout,
                            nullptr);
    m_interactiveViewport.pipelineLayout = VK_NULL_HANDLE;
  }
  // ★ TAA gecmisi HDR hedefiyle ayni omurde: ikisi de viewport boyutuna
  //   bagli ve gecmis, yok edilen hedefin icerigine gore anlamli.
  destroyRasterTaaResources(keepPipeline);
  if (m_interactiveViewport.hdrColorImage.image) {
    m_device->destroyImage(m_interactiveViewport.hdrColorImage);
    m_interactiveViewport.hdrColorImage = {};
  }
  destroyRasterObjectMotionImage();
  if (m_interactiveViewport.reflectionNormalImage.image) {
    m_device->destroyImage(m_interactiveViewport.reflectionNormalImage);
    m_interactiveViewport.reflectionNormalImage = {};
  }
  if (m_interactiveViewport.reflectionSpecularImage.image) {
    m_device->destroyImage(m_interactiveViewport.reflectionSpecularImage);
    m_interactiveViewport.reflectionSpecularImage = {};
  }
  if (m_interactiveViewport.colorImage.image) {
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
    AppRuntime::PlayerSwapchainPresenter::instance().discard(
        m_interactiveViewport.colorImage.image);
#endif
    m_device->destroyImage(m_interactiveViewport.colorImage);
  }
  if (m_interactiveViewport.depthImage.image) {
    m_device->destroyImage(m_interactiveViewport.depthImage);
  }
  if (m_rasterHiZ) {
    if (keepPipeline) {
      m_rasterHiZ->invalidate();
    } else {
      m_rasterHiZ->destroy();
    }
  }
  if (!keepPipeline && m_meshletMegaBuffer) {
    m_meshletMegaBuffer->destroy();
  }
  m_rasterHiZHasPrev = false;
  m_rasterHiZActive = false;
  // Selection outline: mask image + framebuffers track the viewport size
  // (destroyed on resize); render passes/pipelines/descriptors follow the
  // other pipelines' keepPipeline lifecycle.
  if (m_interactiveViewport.selectionMaskFramebuffer != VK_NULL_HANDLE) {
    vkDestroyFramebuffer(
        vkDevice, m_interactiveViewport.selectionMaskFramebuffer, nullptr);
    m_interactiveViewport.selectionMaskFramebuffer = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.selectionCompositeFramebuffer != VK_NULL_HANDLE) {
    vkDestroyFramebuffer(
        vkDevice, m_interactiveViewport.selectionCompositeFramebuffer, nullptr);
    m_interactiveViewport.selectionCompositeFramebuffer = VK_NULL_HANDLE;
  }
  if (m_interactiveViewport.selectionMaskImage.image) {
    m_device->destroyImage(m_interactiveViewport.selectionMaskImage);
    m_interactiveViewport.selectionMaskImage = {};
  }
  if (!keepPipeline) {
    if (m_interactiveViewport.selectionMaskFullPipeline != VK_NULL_HANDLE) {
      vkDestroyPipeline(
          vkDevice, m_interactiveViewport.selectionMaskFullPipeline, nullptr);
      m_interactiveViewport.selectionMaskFullPipeline = VK_NULL_HANDLE;
    }
    if (m_interactiveViewport.selectionMaskVisiblePipeline != VK_NULL_HANDLE) {
      vkDestroyPipeline(vkDevice,
                        m_interactiveViewport.selectionMaskVisiblePipeline,
                        nullptr);
      m_interactiveViewport.selectionMaskVisiblePipeline = VK_NULL_HANDLE;
    }
    if (m_interactiveViewport.selectionCompositePipeline != VK_NULL_HANDLE) {
      vkDestroyPipeline(
          vkDevice, m_interactiveViewport.selectionCompositePipeline, nullptr);
      m_interactiveViewport.selectionCompositePipeline = VK_NULL_HANDLE;
    }
    if (m_interactiveViewport.selectionMaskPipelineLayout != VK_NULL_HANDLE) {
      vkDestroyPipelineLayout(
          vkDevice, m_interactiveViewport.selectionMaskPipelineLayout, nullptr);
      m_interactiveViewport.selectionMaskPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_interactiveViewport.selectionCompositePipelineLayout !=
        VK_NULL_HANDLE) {
      vkDestroyPipelineLayout(
          vkDevice, m_interactiveViewport.selectionCompositePipelineLayout,
          nullptr);
      m_interactiveViewport.selectionCompositePipelineLayout = VK_NULL_HANDLE;
    }
    if (m_interactiveViewport.selectionMaskRenderPass != VK_NULL_HANDLE) {
      vkDestroyRenderPass(
          vkDevice, m_interactiveViewport.selectionMaskRenderPass, nullptr);
      m_interactiveViewport.selectionMaskRenderPass = VK_NULL_HANDLE;
    }
    if (m_interactiveViewport.selectionCompositeRenderPass != VK_NULL_HANDLE) {
      vkDestroyRenderPass(vkDevice,
                          m_interactiveViewport.selectionCompositeRenderPass,
                          nullptr);
      m_interactiveViewport.selectionCompositeRenderPass = VK_NULL_HANDLE;
    }
    if (m_interactiveViewport.selectionCompositeDescPool != VK_NULL_HANDLE) {
      vkDestroyDescriptorPool(
          vkDevice, m_interactiveViewport.selectionCompositeDescPool, nullptr);
      m_interactiveViewport.selectionCompositeDescPool = VK_NULL_HANDLE;
      m_interactiveViewport.selectionCompositeDescSet = VK_NULL_HANDLE;
    }
    if (m_interactiveViewport.selectionCompositeDescLayout != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(
          vkDevice, m_interactiveViewport.selectionCompositeDescLayout,
          nullptr);
      m_interactiveViewport.selectionCompositeDescLayout = VK_NULL_HANDLE;
    }
    if (m_interactiveViewport.selectionMaskSampler != VK_NULL_HANDLE) {
      vkDestroySampler(vkDevice, m_interactiveViewport.selectionMaskSampler,
                       nullptr);
      m_interactiveViewport.selectionMaskSampler = VK_NULL_HANDLE;
    }
    if (m_interactiveViewport.selectionInstanceBuffer.buffer) {
      m_device->destroyBuffer(m_interactiveViewport.selectionInstanceBuffer);
      m_interactiveViewport.selectionInstanceBuffer = {};
    }
    m_interactiveViewport.selectionOutlineParams =
        Backend::SelectionOutlineParams{};
  }
  if (m_interactiveViewport.stagingBuffer.buffer) {
    m_device->destroyBuffer(m_interactiveViewport.stagingBuffer);
  }
  // ★★★★ Matcap descriptor layout/pool/set live as long as the PIPELINE
  //   LAYOUT built from them, so they follow keepPipeline like it does.
  //   Tearing them down on every resize (keepPipeline) left matcapDescSet
  //   NULL for good: only the from-scratch pipeline path recreates it.
  //   Solid geometry binds it behind a != NULL guard and kept drawing, so
  //   nothing looked wrong -- but the sphere impostor requires it and
  //   silently stopped drawing every splat after the first panel resize.
  if (!keepPipeline) {
    m_interactiveViewport.matcapDescSet = VK_NULL_HANDLE; // freed with the pool
    if (m_interactiveViewport.matcapDescPool != VK_NULL_HANDLE) {
      vkDestroyDescriptorPool(vkDevice, m_interactiveViewport.matcapDescPool,
                              nullptr);
      m_interactiveViewport.matcapDescPool = VK_NULL_HANDLE;
    }
    if (m_interactiveViewport.matcapDescLayout != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(
          vkDevice, m_interactiveViewport.matcapDescLayout, nullptr);
      m_interactiveViewport.matcapDescLayout = VK_NULL_HANDLE;
    }
  }
  if (m_interactiveViewport.gridVertexBuffer.buffer) {
    m_device->destroyBuffer(m_interactiveViewport.gridVertexBuffer);
    m_interactiveViewport.gridVertexCount = 0;
  }
  if (m_interactiveViewport.gridNormalBuffer.buffer) {
    m_device->destroyBuffer(m_interactiveViewport.gridNormalBuffer);
  }
  if (m_interactiveViewport.identityInstanceBuffer.buffer) {
    m_device->destroyBuffer(m_interactiveViewport.identityInstanceBuffer);
  }
  m_interactiveViewport.width = 0;
  m_interactiveViewport.height = 0;
  if (!keepPipeline) {
    m_interactiveViewport.initialized = false;
  }
}

bool VulkanViewportBackend::ensureInteractiveViewportResourcesImpl(
    const std::string &shaderDir, int width, int height) {
  if (!m_device || !m_device->isInitialized() || width <= 0 || height <= 0)
    return false;
  if (!m_device->supportsGraphicsQueue())
    return false;
  m_rayFusionShaderDir = shaderDir;

  // ★★★ Atmosfer LUT compute hatti. Bu backend'in KENDI VulkanDevice'i var ve
  //   RT tembel init'i (hattin tek kurulum yeri idi) etkilesimli modda hic
  //   calismiyor -- yani burada kurulmazsa Nishita gokyuzu her duzenlemede
  //   CPU LUT'una duser: sahne basina ~168M exp ARTI ucustaki kareler o
  //   goruntuleri ornekliyorken destroy/create. "Slider'i tutunca TDR"nin
  //   kaynagi buydu. TABAN SINIFTAKI ayni cagri burada TEKRARLANMALI cunku
  //   bu fonksiyon onu OVERRIDE ediyor, cagirmiyor.
  VkDevice vkDevice = m_device->getDevice();
  Backend::acquireViewportPipelineCache(vkDevice, m_device->getPhysicalDevice(),
                                        shaderDir);
#ifdef RT_PLAYER
  m_device->loadLensWeatherPipelines(shaderDir);
  if (aerialFroxelWanted(m_cachedWorld)) {
    ensureAerialFroxelPipeline(shaderDir);
  }
  if (m_cloudStateSet &&
      sharedWeatherCloudRendering(m_cachedWorld, m_cachedClouds)) {
    RTPERF_FRAME_SCOPE("viewport.cloud.setup");
    ensureCloudPipelines(shaderDir);
  }
#else
  ensureAtmosphereLUTPipeline(shaderDir);
#endif

  if (!m_device->hasSkinningPipeline() &&
#ifdef RT_PLAYER
      std::any_of(m_rasterMeshes.begin(), m_rasterMeshes.end(),
                  [](const auto &entry) { return entry.second.hasSkinning; }) &&
#endif
      std::filesystem::exists(shaderDir + "/skinning.spv")) {
    std::vector<uint32_t> skinningSPV =
        loadViewportSPV(shaderDir + "/skinning.spv");
    if (!skinningSPV.empty()) {
      m_device->shapeShaderPath = shaderDir + "/mesh_shapes.spv";
      if (m_device->createSkinningPipeline(skinningSPV)) {
        for (auto &[meshKey, mesh] : m_rasterMeshes) {
          mesh.skinningDescSet = VK_NULL_HANDLE;
        }
      }
    }
  }


  const bool storeReflectionGbuffer =
      m_device && m_device->getCapabilities().supportsRayQuery;
  const bool storePreviousClip = m_taaEnabled;
  if (m_interactiveViewport.hdrRenderPass == VK_NULL_HANDLE) {
    m_rasterPreviousClipStored = storePreviousClip;
  }
  if (!ensureRayFusionViewportPasses(vkDevice, m_interactiveViewport.renderPass,
                                     m_interactiveViewport.renderPassLoad,
                                     m_interactiveViewport.hdrRenderPass,
                                     m_interactiveViewport.hdrRenderPassLoad,
                                     storeReflectionGbuffer,
                                     storePreviousClip)) {
    return false;
  }
  // This variant retains color reference 4, even when its storeOp is DONT_CARE.
  // A framebuffer created with an unused reference must use its original pass.
  if (m_rasterPreviousClipStored && m_hdrRenderPassNoMotion == VK_NULL_HANDLE) {
    m_hdrRenderPassNoMotion =
        createHdrNoMotionRenderPass(vkDevice, storeReflectionGbuffer, false);
  }

#ifndef RT_PLAYER
  if (m_interactiveViewport.solidPipeline == VK_NULL_HANDLE) {
    const std::string vertPath = shaderDir + "/solid.spv";
    const std::string fragPath = shaderDir + "/solid_frag.spv";
    if (!std::filesystem::exists(vertPath) ||
        !std::filesystem::exists(fragPath)) {
      return false;
    }

    std::vector<uint32_t> vertSPV = loadViewportSPV(vertPath);
    std::vector<uint32_t> fragSPV = loadViewportSPV(fragPath);
    if (vertSPV.empty() || fragSPV.empty()) {
      return false;
    }

    VkShaderModuleCreateInfo shaderInfo{};
    shaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shaderInfo.codeSize = vertSPV.size() * sizeof(uint32_t);
    shaderInfo.pCode = vertSPV.data();
    VkShaderModule vertModule = VK_NULL_HANDLE;
    if (vkCreateShaderModule(vkDevice, &shaderInfo, nullptr, &vertModule) !=
        VK_SUCCESS) {
      return false;
    }

    shaderInfo.codeSize = fragSPV.size() * sizeof(uint32_t);
    shaderInfo.pCode = fragSPV.data();
    VkShaderModule fragModule = VK_NULL_HANDLE;
    if (vkCreateShaderModule(vkDevice, &shaderInfo, nullptr, &fragModule) !=
        VK_SUCCESS) {
      vkDestroyShaderModule(vkDevice, vertModule, nullptr);
      return false;
    }

    VkPushConstantRange pushRange{};
    pushRange.stageFlags =
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pushRange.offset = 0;
    pushRange.size =
        sizeof(float) * 32 + sizeof(int) + sizeof(float) * (3 + 3 + 3 + 2);

    VkDescriptorSetLayoutBinding matcapBinding{};
    matcapBinding.binding = 0;
    matcapBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    matcapBinding.descriptorCount = 1;
    matcapBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    matcapBinding.pImmutableSamplers = nullptr;

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 1;
    dslci.pBindings = &matcapBinding;
    if (vkCreateDescriptorSetLayout(vkDevice, &dslci, nullptr,
                                    &m_interactiveViewport.matcapDescLayout) !=
        VK_SUCCESS) {
      vkDestroyShaderModule(vkDevice, fragModule, nullptr);
      vkDestroyShaderModule(vkDevice, vertModule, nullptr);
      return false;
    }

    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSize.descriptorCount = 1;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &poolSize;
    dpci.maxSets = 1;
    if (vkCreateDescriptorPool(vkDevice, &dpci, nullptr,
                               &m_interactiveViewport.matcapDescPool) !=
        VK_SUCCESS) {
      vkDestroyDescriptorSetLayout(
          vkDevice, m_interactiveViewport.matcapDescLayout, nullptr);
      m_interactiveViewport.matcapDescLayout = VK_NULL_HANDLE;
      vkDestroyShaderModule(vkDevice, fragModule, nullptr);
      vkDestroyShaderModule(vkDevice, vertModule, nullptr);
      return false;
    }

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &m_interactiveViewport.matcapDescLayout;
    if (vkCreatePipelineLayout(vkDevice, &pipelineLayoutInfo, nullptr,
                               &m_interactiveViewport.pipelineLayout) !=
        VK_SUCCESS) {
      vkDestroyRenderPass(vkDevice, m_interactiveViewport.renderPass, nullptr);
      m_interactiveViewport.renderPass = VK_NULL_HANDLE;
      vkDestroyShaderModule(vkDevice, fragModule, nullptr);
      vkDestroyShaderModule(vkDevice, vertModule, nullptr);
      return false;
    }

    VkPipelineShaderStageCreateInfo shaderStages[2]{};
    shaderStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    shaderStages[0].module = vertModule;
    shaderStages[0].pName = "main";
    shaderStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    shaderStages[1].module = fragModule;
    shaderStages[1].pName = "main";

    VkVertexInputBindingDescription bindings[3]{};
    bindings[0].binding = 0;
    bindings[0].stride = sizeof(float) * 3;
    bindings[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    bindings[1].binding = 1;
    bindings[1].stride = sizeof(float) * 3;
    bindings[1].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    bindings[2].binding = 2;
    bindings[2].stride = sizeof(float) * 16;
    bindings[2].inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;

    VkVertexInputAttributeDescription attributes[6]{};
    attributes[0].location = 0;
    attributes[0].binding = 0;
    attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[0].offset = 0;
    attributes[1].location = 1;
    attributes[1].binding = 1;
    attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[1].offset = 0;
    attributes[2].location = 2;
    attributes[2].binding = 2;
    attributes[2].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attributes[2].offset = sizeof(float) * 0;
    attributes[3].location = 3;
    attributes[3].binding = 2;
    attributes[3].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attributes[3].offset = sizeof(float) * 4;
    attributes[4].location = 4;
    attributes[4].binding = 2;
    attributes[4].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attributes[4].offset = sizeof(float) * 8;
    attributes[5].location = 5;
    attributes[5].binding = 2;
    attributes[5].format = VK_FORMAT_R32G32B32A32_SFLOAT;
    attributes[5].offset = sizeof(float) * 12;

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 3;
    vertexInput.pVertexBindingDescriptions = bindings;
    vertexInput.vertexAttributeDescriptionCount = 6;
    vertexInput.pVertexAttributeDescriptions = attributes;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;
    // Edit workflows can open meshes (delete face/extrude), so Solid viewport
    // should remain readable even when the camera sees backfaces through holes.
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState colorBlendAttachment{};
    colorBlendAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    // Alpha blend so the grid distance fade can dissolve lines; mesh draws
    // output alpha 1.0 so their result is unchanged.
    colorBlendAttachment.blendEnable = VK_TRUE;
    colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    colorBlendAttachment.dstColorBlendFactor =
        VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
    colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    colorBlendAttachment.dstAlphaBlendFactor =
        VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType =
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = &colorBlendAttachment;

    VkDynamicState dynamicStates[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                                       VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = 2;
    dynamicState.pDynamicStates = dynamicStates;

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = shaderStages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = m_interactiveViewport.pipelineLayout;
    pipelineInfo.renderPass = m_interactiveViewport.renderPass;
    pipelineInfo.subpass = 0;

    if (vkCreateGraphicsPipelines(
            vkDevice, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr,
            &m_interactiveViewport.solidPipeline) != VK_SUCCESS) {
      vkDestroyPipelineLayout(vkDevice, m_interactiveViewport.pipelineLayout,
                              nullptr);
      m_interactiveViewport.pipelineLayout = VK_NULL_HANDLE;
      vkDestroyRenderPass(vkDevice, m_interactiveViewport.renderPass, nullptr);
      m_interactiveViewport.renderPass = VK_NULL_HANDLE;
      vkDestroyShaderModule(vkDevice, fragModule, nullptr);
      vkDestroyShaderModule(vkDevice, vertModule, nullptr);
      return false;
    }

    // ★★ Ayni pipeline'in HDR gecisi icin ikinci ornegi. Material modunda
    //   materyal verisi OLMAYAN mesh'ler bu shader'a geri duser ve o cizim
    //   HDR hedefe gider; bir pipeline yalnizca UYUMLU bir render pass'te
    //   baglanabilir ve format uyumlulugun parcasidir. Basarisizligi
    //   olumcul degil: o durumda material modunda geri dusen mesh cizilmez,
    //   viewport'un geri kalani calisir.
    pipelineInfo.renderPass = m_interactiveViewport.hdrRenderPass;
    // ★★ HDR gecisinin IKI renk eklentisi var. Solid fallback shader'i
    //   G-buffer yazmaz (yansima icin bir yuzey beyan etmiyor), ama blend
    //   eklenti SAYISI gecisle uyusmak zorunda -- LDR ornegi tek eklentiyle
    //   kalir, o yuzden dizi burada, ortak `colorBlending`'te degil.
    VkPipelineColorBlendAttachmentState solidHdrAttachments[4]{};
    solidHdrAttachments[0] = colorBlendAttachment;
    solidHdrAttachments[1].colorWriteMask = 0;
    solidHdrAttachments[1].blendEnable = VK_FALSE;
    solidHdrAttachments[2].colorWriteMask = 0;
    solidHdrAttachments[2].blendEnable = VK_FALSE;
    VkPipelineColorBlendStateCreateInfo solidHdrBlend = colorBlending;
    solidHdrBlend.attachmentCount = 4;
    solidHdrBlend.pAttachments = solidHdrAttachments;
    pipelineInfo.pColorBlendState = &solidHdrBlend;
    if (vkCreateGraphicsPipelines(
            vkDevice, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr,
            &m_interactiveViewport.solidPipelineHdr) != VK_SUCCESS) {
      m_interactiveViewport.solidPipelineHdr = VK_NULL_HANDLE;
      SCENE_LOG_WARN("[Viewport] HDR solid pipeline creation failed; "
                     "material-mode fallback meshes will not be drawn.");
    }

    vkDestroyShaderModule(vkDevice, fragModule, nullptr);
    vkDestroyShaderModule(vkDevice, vertModule, nullptr);

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = m_interactiveViewport.matcapDescPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &m_interactiveViewport.matcapDescLayout;
    VkDescriptorSet descSet = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(vkDevice, &dsai, &descSet) == VK_SUCCESS) {
      m_interactiveViewport.matcapDescSet = descSet;

      if (!m_interactiveViewport.matcapImage.image) {
        std::vector<uint8_t> white(4 * 2 * 2, 255);
        int64_t id = this->uploadTexture2D(white.data(), 2, 2, 4, false, false);
        if (id && m_uploadedImages.find(id) != m_uploadedImages.end()) {
          m_interactiveViewport.matcapImage = m_uploadedImages[id];
        }
      }

      if (m_interactiveViewport.matcapImage.image) {
        VkDescriptorImageInfo di{};
        di.sampler = m_interactiveViewport.matcapImage.sampler;
        di.imageView = m_interactiveViewport.matcapImage.view;
        di.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkWriteDescriptorSet wds{};
        wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds.dstSet = descSet;
        wds.dstBinding = 0;
        wds.dstArrayElement = 0;
        wds.descriptorCount = 1;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wds.pImageInfo = &di;

        vkUpdateDescriptorSets(vkDevice, 1, &wds, 0, nullptr);
      }
    }
    m_interactiveViewport.initialized = true;
  }

#endif

  // ═══════════════════════════════════════════════════════════════════════
  // REALTIME POST (raster_post.comp): DoF + goruntuleme donusumu
  // ★★★ Basarisizligi OLUMCUL DEGILDIR ve bu bilincli: shader eksikse
  //   (derlenmemis .spv) viewport calismaya devam etmeli. Ama sessiz de
  //   olmamali -- post kosmazsa Material modunda ekran HAM scene-linear
  //   goruntu gosterir ve belirti "viewport asiri parlak/yikanmis" olur,
  //   "post gecisi yok" degil. Bu yuzden bir kez uyarilir.
  // ═══════════════════════════════════════════════════════════════════════
  if (m_interactiveViewport.postPipeline == VK_NULL_HANDLE) {
    RTPERF_FRAME_SCOPE("startup.viewport.post");
    const std::string postPath = shaderDir + "/raster_post.spv";
    std::vector<uint32_t> postSPV;
    if (std::filesystem::exists(postPath))
      postSPV = loadViewportSPV(postPath);
    if (postSPV.empty()) {
      recordVulkanStartupFailure("loadViewportSPV returned no code", postPath);
      SCENE_LOG_WARN(
          "[Viewport] raster_post.spv missing or unreadable; the realtime "
          "viewport will show the raw scene-linear image (no tone mapping, "
          "no depth of field). Run compile_shaders.bat.");
    } else {
      VkShaderModuleCreateInfo smci{};
      smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
      smci.codeSize = postSPV.size() * sizeof(uint32_t);
      smci.pCode = postSPV.data();
      VkShaderModule postModule = VK_NULL_HANDLE;
      bool ok = Backend::vulkanStartupResult(
                    "raster_post.spv / vkCreateShaderModule",
                    vkCreateShaderModule(vkDevice, &smci, nullptr,
                                         &postModule)) == VK_SUCCESS;

      if (ok) {
        VkDescriptorSetLayoutBinding binds[5]{};
        binds[0].binding = 0; // HDR scene colour (sampled)
        binds[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binds[0].descriptorCount = 1;
        binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        binds[1] = binds[0];
        binds[1].binding = 1; // depth (sampled) -> circle of confusion
        binds[2] = binds[0];
        binds[2].binding = 2; // 8-bit output (storage)
        binds[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        binds[3] = binds[0];
        binds[3].binding = 3; // aerial froxel atlas (sampled, own sampler)
        binds[4] = binds[0];
        binds[4].binding = 4; // light volume (sampler3D)

        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 5;
        dslci.pBindings = binds;
        ok = Backend::vulkanStartupResult(
                 "raster_post.spv / vkCreateDescriptorSetLayout",
                 vkCreateDescriptorSetLayout(
                     vkDevice, &dslci, nullptr,
                     &m_interactiveViewport.postDescLayout)) == VK_SUCCESS;
      }
      if (ok) {
        VkDescriptorPoolSize sizes[2]{};
        sizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        sizes[0].descriptorCount = 4;
        sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        sizes[1].descriptorCount = 1;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = sizes;
        ok = Backend::vulkanStartupResult(
                 "raster_post.spv / vkCreateDescriptorPool",
                 vkCreateDescriptorPool(vkDevice, &dpci, nullptr,
                                        &m_interactiveViewport.postDescPool)) ==
             VK_SUCCESS;
      }
      if (ok) {
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = m_interactiveViewport.postDescPool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &m_interactiveViewport.postDescLayout;
        ok = Backend::vulkanStartupResult(
                 "raster_post.spv / vkAllocateDescriptorSets",
                 vkAllocateDescriptorSets(
                     vkDevice, &dsai, &m_interactiveViewport.postDescSet)) ==
             VK_SUCCESS;
      }
      if (ok) {
        // ★ D32'nin LINEAR filtrelenmesi opsiyoneldir (bkz. transmission
        //   ornekleyicisi). Renk icin LINEAR istiyoruz, derinlik icin
        //   NEAREST sart -- ama tek ornekleyici paylasmak derinligi de
        //   LINEAR yapardi. Iki ayri ornekleyici yerine NEAREST secildi:
        //   DoF toplama zaten dairenin icinde COK sayida ornek aliyor,
        //   bilineer kazanci marjinal, uyumluluk kazanci degil.
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW =
            VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = 0.0f;
        ok = Backend::vulkanStartupResult(
                 "raster_post.spv / vkCreateSampler",
                 vkCreateSampler(vkDevice, &sci, nullptr,
                                 &m_interactiveViewport.postSampler)) ==
             VK_SUCCESS;
      }
      if (ok) {
        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(RasterPostPush);
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        const VkDescriptorSetLayout postLayouts[] = {
            m_interactiveViewport.postDescLayout,
            m_device->lensWeatherLayout()};
        plci.setLayoutCount = 2;
        plci.pSetLayouts = postLayouts;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (postLayouts[1] == VK_NULL_HANDLE) {
          recordVulkanStartupFailure(
              "VulkanDevice::lensWeatherLayout returned null");
        }
        ok = postLayouts[1] != VK_NULL_HANDLE &&
             Backend::vulkanStartupResult(
                 "raster_post.spv / vkCreatePipelineLayout",
                 vkCreatePipelineLayout(
                     vkDevice, &plci, nullptr,
                     &m_interactiveViewport.postPipelineLayout)) == VK_SUCCESS;
      }
      if (ok) {
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = postModule;
        stage.pName = "main";
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage = stage;
        cpci.layout = m_interactiveViewport.postPipelineLayout;
        ok = Backend::vulkanStartupResult(
                 "raster_post.spv / vkCreateComputePipelines",
                 vkCreateComputePipelines(
                     vkDevice, Backend::currentViewportPipelineCache(vkDevice),
                     1, &cpci, nullptr, &m_interactiveViewport.postPipeline)) ==
             VK_SUCCESS;
        if (ok && m_postPipelineFast == VK_NULL_HANDLE) {
          const VkBool32 fastVals[3] = {VK_FALSE, VK_FALSE, VK_FALSE};
          const VkSpecializationMapEntry fastEntries[3] = {
              {0u, 0u, sizeof(VkBool32)},
              {1u, sizeof(VkBool32), sizeof(VkBool32)},
              {2u, 2u * sizeof(VkBool32), sizeof(VkBool32)}};
          VkSpecializationInfo fastSpec{};
          fastSpec.mapEntryCount = 3u;
          fastSpec.pMapEntries = fastEntries;
          fastSpec.dataSize = sizeof(fastVals);
          fastSpec.pData = fastVals;
          cpci.stage.pSpecializationInfo = &fastSpec;
          if (vkCreateComputePipelines(
                  vkDevice, Backend::currentViewportPipelineCache(vkDevice), 1,
                  &cpci, nullptr, &m_postPipelineFast) != VK_SUCCESS) {
            m_postPipelineFast = VK_NULL_HANDLE;
          }
        }
        if (ok && m_postFast.pipeline == VK_NULL_HANDLE) {
          ensureRasterPostFastResources(
              vkDevice, shaderDir,
              static_cast<uint32_t>(sizeof(RasterPostPush)), m_postFast);
        }
      }
      if (postModule != VK_NULL_HANDLE)
        vkDestroyShaderModule(vkDevice, postModule, nullptr);
      if (!ok) {
        SCENE_LOG_WARN("[Viewport] Realtime post pipeline creation failed; the "
                       "viewport falls back to the untonemapped HDR image.");
        m_interactiveViewport.postPipeline = VK_NULL_HANDLE;
      }
    }
  }

#if defined(__ANDROID__) && defined(RT_PLAYER)
  if (m_interactiveViewport.postPipeline == VK_NULL_HANDLE) {
    recordVulkanStartupFailure(
        "Raster post pipeline setup returned no pipeline");
    return false;
  }
#endif

  if (m_interactiveViewport.materialPreviewPipeline == VK_NULL_HANDLE &&
      !m_materialPreviewPipelineGaveUp) {
    RTPERF_FRAME_SCOPE("startup.viewport.material");
    const std::string skinnedMotionPath =
        shaderDir + "/material_preview_skinned_motion.spv";
    m_rasterSkinnedMotionVariant = std::filesystem::exists(skinnedMotionPath);
    const std::string mpVertPath = m_rasterSkinnedMotionVariant
                                       ? skinnedMotionPath
                                       : shaderDir + "/material_preview.spv";
    const std::string mpFragPath = shaderDir + Backend::MaterialTextureBinding::shaderName(*m_device, "/material_preview_frag.spv");
    const auto &capabilities = m_device->getCapabilities();
    constexpr uint32_t kMpPushBytes = sizeof(RayFusionDrawPush);
    VkPhysicalDeviceProperties mpDevProps{};
    if (m_device && m_device->getPhysicalDevice() != VK_NULL_HANDLE) {
      vkGetPhysicalDeviceProperties(m_device->getPhysicalDevice(), &mpDevProps);
    }
    const uint32_t mpMaxPushBytes = mpDevProps.limits.maxPushConstantsSize;
    LowPowerGpuPolicy::instance().noteDeviceLimits(mpMaxPushBytes);
    if (LowPowerGpuPolicy::instance().isCompatActive()) {
      SCENE_LOG_WARN(
          "[LowPowerCompat] Legacy/low-power GPU detected (" +
          std::string(mpDevProps.deviceName) + ", maxPushConstantsSize=" +
          std::to_string(mpMaxPushBytes) +
          "): volumetric clouds, aerial froxel, lens weather and Hi-Z are "
          "bypassed for stability.");
    }
#ifdef RT_PLAYER
    SCENE_LOG_INFO(
        std::string("[RayFusion] Adapter ") + mpDevProps.deviceName +
        ", Vulkan " +
        std::to_string(VK_API_VERSION_MAJOR(mpDevProps.apiVersion)) + "." +
        std::to_string(VK_API_VERSION_MINOR(mpDevProps.apiVersion)) + "." +
        std::to_string(VK_API_VERSION_PATCH(mpDevProps.apiVersion)) +
        ", driver " + std::to_string(mpDevProps.driverVersion) +
        ", maxPushConstantsSize " + std::to_string(mpMaxPushBytes) +
        ", descriptorIndexing=" +
        std::to_string(capabilities.supportsDescriptorIndexing) +
        ", independentBlend=" +
        std::to_string(capabilities.independentBlendEnabled) +
        ", fragmentStoresAndAtomics=" +
        std::to_string(capabilities.fragmentStoresAndAtomicsEnabled));
#endif
    std::string unsupportedReason;
    if (!capabilities.independentBlendEnabled) {
      unsupportedReason = "independentBlend is disabled";
    } else if (!capabilities.fragmentStoresAndAtomicsEnabled) {
      unsupportedReason = "fragmentStoresAndAtomics is disabled";
    } else if (mpMaxPushBytes < kMpPushBytes) {
      unsupportedReason =
          "maxPushConstantsSize=" + std::to_string(mpMaxPushBytes) + " < " +
          std::to_string(kMpPushBytes);
    }

    if (!unsupportedReason.empty()) {
      m_materialPreviewPipelineGaveUp = true;
#ifdef RT_PLAYER
      const std::string message =
          "[Player] RayFusion unavailable: " + unsupportedReason;
      SCENE_LOG_ERROR(message);
#if defined(__ANDROID__)
      recordVulkanStartupFailure("RayFusion material preview feature check",
                                 unsupportedReason);
      return false;
#else
      throw std::runtime_error(message);
#endif
#else
      if (!m_materialPreviewUnsupportedNotified) {
        m_materialPreviewUnsupportedNotified = true;
        SCENE_LOG_WARN("[RayFusion] Material preview disabled: " +
                       unsupportedReason + ". Falling back to solid shading.");
        if (m_statusCallback) {
          m_statusCallback("Material Preview not supported on this GPU (" +
                               unsupportedReason +
                               "). Falling back to solid shading.",
                           1 /* warning */);
        }
      }
#endif
    } else if (std::filesystem::exists(mpVertPath) &&
               std::filesystem::exists(mpFragPath)) {
      std::vector<uint32_t> mpVertSPV = loadViewportSPV(mpVertPath);
      std::vector<uint32_t> mpFragSPV = loadViewportSPV(mpFragPath);
      if (!mpVertSPV.empty() && !mpFragSPV.empty()) {
        VkShaderModuleCreateInfo mpSmci{};
        mpSmci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;

        mpSmci.codeSize = mpVertSPV.size() * sizeof(uint32_t);
        mpSmci.pCode = mpVertSPV.data();
        VkShaderModule mpVertModule = VK_NULL_HANDLE;
        Backend::vulkanStartupResult(
            "RayFusion material preview / vkCreateShaderModule",
            vkCreateShaderModule(vkDevice, &mpSmci, nullptr, &mpVertModule));

        mpSmci.codeSize = mpFragSPV.size() * sizeof(uint32_t);
        mpSmci.pCode = mpFragSPV.data();
        VkShaderModule mpFragModule = VK_NULL_HANDLE;
        Backend::vulkanStartupResult(
            "RayFusion material preview / vkCreateShaderModule",
            vkCreateShaderModule(vkDevice, &mpSmci, nullptr, &mpFragModule));

        if (mpVertModule && mpFragModule) {
          // Binding 0: material SSBO
          // Binding 1: texture sampler2D array — requires
          // VK_EXT_descriptor_indexing
          //   (Vulkan 1.2 core, no RT hardware needed).
          //   No PARTIALLY_BOUND/UPDATE_AFTER_BIND flags: the shader only
          //   accesses slots that were actually written (albedo_tex > 0 guard),
          //   so unwritten slots are never reached. Updating the set between
          //   frames (not during command-buffer recording) is always valid
          //   without those flags.
          // Binding 2: baked env maps [0]=studio, [1]=outdoor (specular
          // reflection lookup) Binding 3: terrain layer SSBO (same data as RT
          // binding 12) Partially-bound is only an optional robustness flag for
          // 25-27 (temporal/cloud inputs written later); the material texture
          // pages need no descriptor-indexing feature.
          const bool hasDescIdx =
              m_device &&
              m_device->getCapabilities().supportsDescriptorIndexing;

          VkDescriptorSetLayoutBinding mpDslBindings[33]{};
          mpDslBindings[0].binding = 0;
          mpDslBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          mpDslBindings[0].descriptorCount = 1;
          mpDslBindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          // Binding 1: material texture pages (sampler2DArray);
          // binding 29: their slot->ref table (VulkanMaterialTextureBinding.h).
          mpDslBindings[1] = Backend::MaterialTextureBinding::pagesBinding(
              *m_device, 1, VK_SHADER_STAGE_FRAGMENT_BIT);
          mpDslBindings[2].binding = 2;
          mpDslBindings[2].descriptorType =
              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          mpDslBindings[2].descriptorCount = 2; // [0]=studio, [1]=outdoor
          mpDslBindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          mpDslBindings[3].binding = 3;
          mpDslBindings[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          mpDslBindings[3].descriptorCount = 1;
          mpDslBindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          // binding 4: cold MaterialExt half of the split material record —
          // material_preview_frag.spv statically uses it
          // (micro-detail/sheen/SSS).
          mpDslBindings[4].binding = 4;
          mpDslBindings[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          mpDslBindings[4].descriptorCount = 1;
          mpDslBindings[4].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          // binding 5: sahne isiklari -- RT hattinin okudugu AYNI
          // buffer (m_lightBuffer). Ayri bir onizleme isik listesi
          // cikarilmadi: iki liste iki dogruluk kaynagi demektir.
          mpDslBindings[5].binding = 5;
          mpDslBindings[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          mpDslBindings[5].descriptorCount = 1;
          mpDslBindings[5].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          // binding 6: onizleme sahne globalleri (isik sayisi).
          mpDslBindings[6].binding = 6;
          mpDslBindings[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          mpDslBindings[6].descriptorCount = 1;
          mpDslBindings[6].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          mpDslBindings[7].binding = 7;
          mpDslBindings[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          mpDslBindings[7].descriptorCount = 1;
          mpDslBindings[7].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          mpDslBindings[8].binding = 8;
          mpDslBindings[8].descriptorType =
              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          mpDslBindings[8].descriptorCount = 1;
          mpDslBindings[8].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          mpDslBindings[9].binding = 9;
          mpDslBindings[9].descriptorType =
              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          mpDslBindings[9].descriptorCount = 1;
          mpDslBindings[9].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          for (uint32_t binding = 10; binding <= 12; ++binding) {
            mpDslBindings[binding].binding = binding;
            mpDslBindings[binding].descriptorType =
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            mpDslBindings[binding].descriptorCount = 1;
            mpDslBindings[binding].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          }
          for (uint32_t binding = 13; binding <= 15; ++binding) {
            mpDslBindings[binding].binding = binding;
            mpDslBindings[binding].descriptorType =
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            mpDslBindings[binding].descriptorCount = 1;
            mpDslBindings[binding].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          }
          mpDslBindings[16].binding = 16;
          mpDslBindings[16].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          mpDslBindings[16].descriptorCount = 1;
          mpDslBindings[16].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          for (uint32_t binding = 17; binding <= 18; ++binding) {
            mpDslBindings[binding].binding = binding;
            mpDslBindings[binding].descriptorType =
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            mpDslBindings[binding].descriptorCount = 1;
            mpDslBindings[binding].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          }
          mpDslBindings[19].binding = 19;
          mpDslBindings[19].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
          mpDslBindings[19].descriptorCount = 1;
          mpDslBindings[19].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          // binding 20: the RT-owned 624-byte volume table, consumed
          // read-only by the focused realtime SurfaceSDF pass.
          mpDslBindings[20].binding = 20;
          mpDslBindings[20].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          mpDslBindings[20].descriptorCount = 1;
          mpDslBindings[20].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          // bindings 21/22: RayFusion probe alani (texel paketleri) ve
          // izgara parametreleri. Ikisi de STORAGE_BUFFER -- ayri bir
          // UNIFORM_BUFFER havuz turu eklemek, ayni listeyi tutan IKI
          // dosyada da guncellenmesi gereken bir sey daha olurdu.
          for (uint32_t binding = 21; binding <= 24; ++binding) {
            mpDslBindings[binding].binding = binding;
            mpDslBindings[binding].descriptorType =
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            mpDslBindings[binding].descriptorCount = 1;
            mpDslBindings[binding].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          }
          // binding 25: RayFusion cloud layer (cloud_raster.comp output: rgb
          // in-scatter, a transmittance). Partially bound -- the sky pass reads
          // it only when the push flag says it was written this session.
          mpDslBindings[25].binding = 25;
          mpDslBindings[25].descriptorType =
              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          mpDslBindings[25].descriptorCount = 1;
          mpDslBindings[25].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          // 26/27: RayFusion cloud shadow map + its frame block (sun, centre).
          mpDslBindings[26].binding = 26;
          mpDslBindings[26].descriptorType =
              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          mpDslBindings[26].descriptorCount = 1;
          mpDslBindings[26].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          mpDslBindings[27].binding = 27;
          mpDslBindings[27].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          mpDslBindings[27].descriptorCount = 1;
          mpDslBindings[27].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_VERTEX_BIT;
          mpDslBindings[28] = {
              kRayFusionFrameUniformBinding, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
              nullptr};

          mpDslBindings[29] = Backend::MaterialTextureBinding::refTableBinding(
              29, VK_SHADER_STAGE_FRAGMENT_BIT);
          // 30/31: hierarchical foliage wind, read by the VERTEX stage
          // (foliage_wind.glsl): plant spring state + baked pivot tables,
          // both owned by RasterGpuCull (ensureFoliageWindDescriptors).
          for (uint32_t binding = 30; binding <= 31; ++binding) {
              mpDslBindings[binding].binding = binding;
              mpDslBindings[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
              mpDslBindings[binding].descriptorCount = 1;
              // FRAGMENT: visibility shading re-evaluates the wind per pixel.
              mpDslBindings[binding].stageFlags =
                  VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
          }
          // 32: W4a-3 wet sand -- the water shore field (WaterVulkanRenderer),
          // read by the FRAGMENT stage (water/water_shore_field.glsl).
          mpDslBindings[32].binding = 32;
          mpDslBindings[32].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          mpDslBindings[32].descriptorCount = 1;
          mpDslBindings[32].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
          // Check that the selected page layout fits
          // the device limits (0 = it does not).
          const uint32_t mpFit = rayFusionMaterialTextureCapacity(
              mpDevProps.limits, mpDslBindings, 33,
              mpDslBindings[1].descriptorCount);
          const uint32_t mpTextureArrayLen =
              (mpFit >= mpDslBindings[1].descriptorCount)
                  ? mpDslBindings[1].descriptorCount
                  : 0u;
          m_interactiveViewport.materialPreviewTextureArrayLen =
              mpTextureArrayLen;

          VkDescriptorSetLayoutCreateInfo mpDslci{};
          mpDslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
          mpDslci.bindingCount = 33;
          mpDslci.pBindings = mpDslBindings;

          // Binding 1 (pages) is always fully written: dummy page for unused
          // slots, so it needs no flag.
          VkDescriptorBindingFlags mpBindingFlags[33] = {};
          mpBindingFlags[25] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
          mpBindingFlags[26] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
          mpBindingFlags[27] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
          // 32: W4a-3 shore field, written once the water renderer has one.
          mpBindingFlags[32] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
          VkDescriptorSetLayoutBindingFlagsCreateInfo mpBindingFlagsCI{};
          mpBindingFlagsCI.sType =
              VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
          mpBindingFlagsCI.bindingCount = 33;
          mpBindingFlagsCI.pBindingFlags = mpBindingFlags;
          if (hasDescIdx) {
            mpDslci.pNext = &mpBindingFlagsCI;
          }
          if (mpTextureArrayLen == 0) {
            recordVulkanStartupFailure(
                "RayFusion material descriptor capacity",
                "Device descriptor limits cannot fit the material layout");
            m_materialPreviewPipelineGaveUp = true;
            SCENE_LOG_WARN("[RayFusion] Device descriptor limits cannot fit "
                           "the material layout.");
          } else {
            SCENE_LOG_INFO(
                "[RayFusion] Material texture descriptor capacity: " +
                std::to_string(mpTextureArrayLen));
            const VkResult layoutResult = Backend::vulkanStartupResult(
                "RayFusion material preview / vkCreateDescriptorSetLayout",
                vkCreateDescriptorSetLayout(
                    vkDevice, &mpDslci, nullptr,
                    &m_interactiveViewport.materialPreviewDescLayout));
            if (layoutResult != VK_SUCCESS) {
              SCENE_LOG_WARN(
                  "[RayFusion] Descriptor layout creation failed, VkResult " +
                  std::to_string(static_cast<int>(layoutResult)));
            }
          }

          if (m_interactiveViewport.materialPreviewDescLayout !=
              VK_NULL_HANDLE) {
            VkDescriptorPoolSize mpPoolSizes[4]{};
            mpPoolSizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            // binding 0 (materials) + 3 (terrain) + 4 (material ext)
            // + 5 (sahne isiklari) + 6 (onizleme sahne globalleri)
            // + 7 (shadow records) + 16 (material graph program)
            // + 20 (volume table) + 21/22 (RayFusion probe alani + izgara)
            // + 29 (material texture slot->ref table)
            // + 30/31 (foliage wind state + static tables)
            mpPoolSizes[0].descriptorCount = 16;
            // +2 for the 2 env map slots at binding 2
            mpPoolSizes[1] =
                Backend::MaterialTextureBinding::pagesPoolSize(*m_device, 15u);
            mpPoolSizes[2].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            mpPoolSizes[2].descriptorCount = 1;
            mpPoolSizes[3] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
            VkDescriptorPoolCreateInfo mpDpci{};
            mpDpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            mpDpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
            mpDpci.poolSizeCount = 4;
            mpDpci.pPoolSizes = mpPoolSizes;
            mpDpci.maxSets = 1;
            Backend::vulkanStartupResult(
                "RayFusion material preview / vkCreateDescriptorPool",
                vkCreateDescriptorPool(
                    vkDevice, &mpDpci, nullptr,
                    &m_interactiveViewport.materialPreviewDescPool));

            VkPushConstantRange mpPushRange{};
            mpPushRange.stageFlags =
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
            mpPushRange.offset = 0;
            mpPushRange.size = sizeof(RayFusionDrawPush);

            VkPipelineLayoutCreateInfo mpPlci{};
            mpPlci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            mpPlci.pushConstantRangeCount = 1;
            mpPlci.pPushConstantRanges = &mpPushRange;
            mpPlci.setLayoutCount = 1;
            mpPlci.pSetLayouts =
                &m_interactiveViewport.materialPreviewDescLayout;
            // Only create layout if desc layout and pool succeeded —
            // passing null desc layout to vkCreatePipelineLayout crashes old
            // drivers.
            if (m_interactiveViewport.materialPreviewDescPool !=
                VK_NULL_HANDLE) {
              Backend::vulkanStartupResult(
                  "RayFusion material preview / vkCreatePipelineLayout",
                  vkCreatePipelineLayout(
                      vkDevice, &mpPlci, nullptr,
                      &m_interactiveViewport.materialPreviewPipelineLayout));
            }
          } // end if materialPreviewDescLayout valid

          VkPipelineShaderStageCreateInfo mpStages[2]{};
          mpStages[0].sType =
              VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
          mpStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
          mpStages[0].module = mpVertModule;
          mpStages[0].pName = "main";
          mpStages[1].sType =
              VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
          mpStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
          mpStages[1].module = mpFragModule;
          mpStages[1].pName = "main";
          // Build prefiltered IBL before sampling scene features so the first
          // pipeline sees fb_sky=0 instead of rebuilding once IBL comes ready.
          ensureMaterialPreviewIblResources(shaderDir);
          // Scene-feature specialization (O3): only the branches this
          // scene can reach are compiled in. The covered variant copies
          // this stage, so it inherits the same constants; a feature that
          // appears later rebuilds both (serviceMaterialPreviewFeatureSpec).
          MaterialPreviewSpecStorage mpSpec{};
          const uint32_t mpSpecMask = materialPreviewSceneFeatureMask();
          const uint32_t mpSpecTexPages = materialPreviewActiveTexPages();
          fillMaterialPreviewSpec(mpSpecMask & ~kMpSpecGlass, mpSpec,
                                  mpSpecTexPages);
          mpStages[1].pSpecializationInfo = &mpSpec.info;

          VkVertexInputBindingDescription mpBindings[7]{};
          mpBindings[0].binding = 0;
          mpBindings[0].stride = sizeof(float) * 3;
          mpBindings[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
          mpBindings[1].binding = 1;
          mpBindings[1].stride = sizeof(float) * 3;
          mpBindings[1].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
          mpBindings[2].binding = 2;
          mpBindings[2].stride = sizeof(uint32_t);
          mpBindings[2].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
          mpBindings[3].binding = 3;
          mpBindings[3].stride = sizeof(float) * 16;
          mpBindings[3].inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;
          mpBindings[4].binding = 4;
          mpBindings[4].stride = sizeof(float) * 2;
          mpBindings[4].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

          mpBindings[5] = {5, sizeof(float) * 16,
                           VK_VERTEX_INPUT_RATE_INSTANCE};
          mpBindings[6] = {6, sizeof(float) * 3, VK_VERTEX_INPUT_RATE_VERTEX};
          VkVertexInputAttributeDescription mpAttribs[13]{};
          mpAttribs[0].location = 0;
          mpAttribs[0].binding = 0;
          mpAttribs[0].format = VK_FORMAT_R32G32B32_SFLOAT;
          mpAttribs[0].offset = 0;
          mpAttribs[1].location = 1;
          mpAttribs[1].binding = 1;
          mpAttribs[1].format = VK_FORMAT_R32G32B32_SFLOAT;
          mpAttribs[1].offset = 0;
          mpAttribs[2].location = 2;
          mpAttribs[2].binding = 2;
          mpAttribs[2].format = VK_FORMAT_R32_UINT;
          mpAttribs[2].offset = 0;
          mpAttribs[3].location = 3;
          mpAttribs[3].binding = 3;
          mpAttribs[3].format = VK_FORMAT_R32G32B32A32_SFLOAT;
          mpAttribs[3].offset = sizeof(float) * 0;
          mpAttribs[4].location = 4;
          mpAttribs[4].binding = 3;
          mpAttribs[4].format = VK_FORMAT_R32G32B32A32_SFLOAT;
          mpAttribs[4].offset = sizeof(float) * 4;
          mpAttribs[5].location = 5;
          mpAttribs[5].binding = 3;
          mpAttribs[5].format = VK_FORMAT_R32G32B32A32_SFLOAT;
          mpAttribs[5].offset = sizeof(float) * 8;
          mpAttribs[6].location = 6;
          mpAttribs[6].binding = 3;
          mpAttribs[6].format = VK_FORMAT_R32G32B32A32_SFLOAT;
          mpAttribs[6].offset = sizeof(float) * 12;
          mpAttribs[7].location = 7;
          mpAttribs[7].binding = 4;
          mpAttribs[7].format = VK_FORMAT_R32G32_SFLOAT;
          mpAttribs[7].offset = 0;

          for (uint32_t i = 0; i < 4; ++i) {
            mpAttribs[8 + i] = {8 + i, 5, VK_FORMAT_R32G32B32A32_SFLOAT,
                                static_cast<uint32_t>(i * sizeof(float) * 4)};
          }
          mpAttribs[12] = {12, 6, VK_FORMAT_R32G32B32_SFLOAT, 0};
          VkPipelineVertexInputStateCreateInfo mpVertInput{};
          mpVertInput.sType =
              VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
          mpVertInput.vertexBindingDescriptionCount =
              m_rasterSkinnedMotionVariant ? 7 : 6;
          mpVertInput.pVertexBindingDescriptions = mpBindings;
          mpVertInput.vertexAttributeDescriptionCount =
              m_rasterSkinnedMotionVariant ? 13 : 12;
          mpVertInput.pVertexAttributeDescriptions = mpAttribs;

          VkPipelineInputAssemblyStateCreateInfo mpIA{};
          mpIA.sType =
              VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
          mpIA.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

          VkPipelineViewportStateCreateInfo mpVpState{};
          mpVpState.sType =
              VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
          mpVpState.viewportCount = 1;
          mpVpState.scissorCount = 1;

          VkPipelineRasterizationStateCreateInfo mpRast{};
          mpRast.sType =
              VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
          mpRast.polygonMode = VK_POLYGON_MODE_FILL;
          mpRast.lineWidth = 1.0f;
          mpRast.cullMode = VK_CULL_MODE_NONE;
          mpRast.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

          VkPipelineMultisampleStateCreateInfo mpMS{};
          mpMS.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
          mpMS.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

          VkPipelineDepthStencilStateCreateInfo mpDS{};
          mpDS.sType =
              VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
          mpDS.depthTestEnable = VK_TRUE;
          mpDS.depthWriteEnable = VK_TRUE;
          mpDS.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

          VkPipelineColorBlendAttachmentState mpCBA{};
          mpCBA.colorWriteMask =
              VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
          // Enable alpha blending for opacity texture and material alpha
          // support. Cutout materials (opacity <= 0.02) are handled via discard
          // in the shader; partial transparency (e.g. glass, foliage edges)
          // uses standard src-over.
          mpCBA.blendEnable = VK_TRUE;
          mpCBA.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
          mpCBA.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
          mpCBA.colorBlendOp = VK_BLEND_OP_ADD;
          mpCBA.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
          mpCBA.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
          mpCBA.alphaBlendOp = VK_BLEND_OP_ADD;

          // ★★★ Eklenti 1-2 = reflection G-buffer, ve blend KAPALI.
          //   Renk eklentisi src-over harmanliyor; ayni harmani bir
          //   NORMALE uygulamak, yarisaydam bir yuzeyin arkasindaki
          //   normalle ORTALAMASINI alir ve ortaya iki yuzeyin de
          //   olmadigi bir yon cikar. Yansima o yonu izler.
          //   `_sim` yok: yalnizca en ondeki opak yazim gecerli
          //   olsun diye depth testi bu isi zaten yapiyor.
          VkPipelineColorBlendAttachmentState mpAttachments[4]{};
          mpAttachments[0] = mpCBA;
          for (uint32_t g = 1; g < 4; ++g) {
            mpAttachments[g].colorWriteMask =
                (g == 3)
                    ? (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT)
                    : (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                       VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT);
            mpAttachments[g].blendEnable = VK_FALSE;
          }

          VkPipelineColorBlendStateCreateInfo mpCB{};
          mpCB.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
          mpCB.attachmentCount = 4;
          mpCB.pAttachments = mpAttachments;

          VkDynamicState mpDynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                                           VK_DYNAMIC_STATE_SCISSOR};
          VkPipelineDynamicStateCreateInfo mpDyn{};
          mpDyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
          mpDyn.dynamicStateCount = 2;
          mpDyn.pDynamicStates = mpDynStates;

          VkGraphicsPipelineCreateInfo mpPCI{};
          mpPCI.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
          mpPCI.stageCount = 2;
          mpPCI.pStages = mpStages;
          mpPCI.pVertexInputState = &mpVertInput;
          mpPCI.pInputAssemblyState = &mpIA;
          mpPCI.pViewportState = &mpVpState;
          mpPCI.pRasterizationState = &mpRast;
          mpPCI.pMultisampleState = &mpMS;
          mpPCI.pDepthStencilState = &mpDS;
          mpPCI.pColorBlendState = &mpCB;
          mpPCI.pDynamicState = &mpDyn;
          mpPCI.layout = m_interactiveViewport.materialPreviewPipelineLayout;
          // ★ Material preview = SCENE-REFERRED -> HDR gecisi.
          mpPCI.renderPass = m_interactiveViewport.hdrRenderPass;
          mpPCI.subpass = 0;

          // Guard: if layout or pool creation failed (e.g. device limits on
          // older GPU), skip pipeline creation entirely to avoid passing null
          // layout to the driver.
          VkResult mpResult = VK_ERROR_INITIALIZATION_FAILED;
          if (m_interactiveViewport.materialPreviewPipelineLayout !=
                  VK_NULL_HANDLE &&
              m_interactiveViewport.materialPreviewDescPool != VK_NULL_HANDLE) {
            /* SCENE_LOG_INFO(std::string("[MP-init] step=preCreatePipeline
               layout=") +
                 std::to_string((uintptr_t)m_interactiveViewport.materialPreviewPipelineLayout)
               + " renderPass=" +
               std::to_string((uintptr_t)m_interactiveViewport.renderPass) + "
               descLayout=" +
               std::to_string((uintptr_t)m_interactiveViewport.materialPreviewDescLayout)
               + " pool=" +
               std::to_string((uintptr_t)m_interactiveViewport.materialPreviewDescPool));*/
            mpResult = ViewportStartup::buildMaterials(
                [&] {
                    return safeCreateMaterialPreviewPipeline(
                        vkDevice, &mpPCI, &m_interactiveViewport.materialPreviewPipeline);
                },
                [&] { createMaterialPreviewCoveredPipeline(mpPCI, shaderDir); },
                [&] {
                    if (!snowPatch::create(vkDevice, mpPCI, mpTextureArrayLen,
                                           loadViewportSPV(shaderDir + "/snow_patch.spv"),
                                           safeCreateMaterialPreviewPipeline,
                                           m_snowColor, m_snowDepth)) {
                        SCENE_LOG_WARN("[RayFusion] Snow mesh unavailable, using surface shading.");
                    }
                },
                [&] {
                    destroyMaterialPreviewCoveredPipeline();
                    snowPatch::destroy(vkDevice, m_snowColor, m_snowDepth);
                });
            if (mpResult == VK_SUCCESS) {
              captureMaterialPreviewSpecRecipe(mpPCI, shaderDir, mpSpecMask,
                                               mpSpecTexPages);
            }
            if (mpResult != VK_SUCCESS) {
              SCENE_LOG_WARN(
                  "[RayFusion] Material pipeline creation failed, VkResult " +
                  std::to_string(static_cast<int>(mpResult)));
            }
            /* SCENE_LOG_INFO(std::string("[MP-init] step=postCreatePipeline
               result=") + std::to_string((int)mpResult) + " pipeline=" +
               std::to_string((uintptr_t)m_interactiveViewport.materialPreviewPipeline));*/
          } else {
            SCENE_LOG_WARN("[VulkanViewportBackend] Material preview pipeline "
                           "skipped: layout or pool null (device limit "
                           "exceeded or extension unsupported).");
          }
          // ★★★ DERINLIK ON GECISI pipeline'i. Ana pipeline BASARILI
          //   olduysa kurulur ve TAM AYNI durum yapilarini yeniden
          //   kullanir (mpVertInput, mpIA, mpVpState, mpRast, mpMS,
          //   mpDyn) -- yani vertex girdi duzeni ikisi arasinda
          //   YAPISAL OLARAK kayamaz. Bu dosyada ayni sinifin
          //   kuyrugu bir kez KOPYALANMIS ve bir cagri dusurulmustu
          //   (bkz. RASTER_GPU_CULLING_NEVER_ENABLED.md); ayni tuzagi
          //   tekrarlamamak icin burada kopya yok, paylasim var.
          //
          //   Shader'lar golge atlasindan devralinir: o vertex shader
          //   AYNI attribute konumlarini kullaniyor (0=pos, 2=matId,
          //   3-6=model, 7=uv; normal'i okumuyor, ki bu gecerlidir) ve
          //   pc.viewProj okuyor -- gecise gore dogru matris zaten
          //   push constant'tan geliyor. Fragment shader'i da yalnizca
          //   alfa testi yapip discard ediyor.
          if (mpResult == VK_SUCCESS) {
            // Same source as the shadow atlas, compiled with RT_DEPTH_PREPASS:
            // it drops camera-hidden instances (RayVisibility) instead of
            // non-casters.
            const std::string dpVertPath =
                shaderDir + "/material_preview_depth_prepass.spv";
            const std::string dpFragPath =
                shaderDir + Backend::MaterialTextureBinding::shaderName(*m_device, "/material_preview_shadow_frag.spv");
            if (std::filesystem::exists(dpVertPath) &&
                std::filesystem::exists(dpFragPath)) {
              std::vector<uint32_t> dpVertSPV = loadViewportSPV(dpVertPath);
              std::vector<uint32_t> dpFragSPV = loadViewportSPV(dpFragPath);
              if (!dpVertSPV.empty() && !dpFragSPV.empty()) {
                VkShaderModuleCreateInfo dpSmci{};
                dpSmci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
                dpSmci.codeSize = dpVertSPV.size() * sizeof(uint32_t);
                dpSmci.pCode = dpVertSPV.data();
                VkShaderModule dpVertModule = VK_NULL_HANDLE;
                vkCreateShaderModule(vkDevice, &dpSmci, nullptr, &dpVertModule);

                dpSmci.codeSize = dpFragSPV.size() * sizeof(uint32_t);
                dpSmci.pCode = dpFragSPV.data();
                VkShaderModule dpFragModule = VK_NULL_HANDLE;
                vkCreateShaderModule(vkDevice, &dpSmci, nullptr, &dpFragModule);

                if (dpVertModule && dpFragModule) {
                  VkPipelineShaderStageCreateInfo dpStages[2]{};
                  dpStages[0].sType =
                      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                  dpStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
                  dpStages[0].module = dpVertModule;
                  dpStages[0].pName = "main";
                  dpStages[1].sType =
                      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                  dpStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
                  dpStages[1].module = dpFragModule;
                  dpStages[1].pName = "main";

                  // ★★ Derinlik YAZILIR, renk YAZILMAZ.
                  VkPipelineDepthStencilStateCreateInfo dpDS{};
                  dpDS.sType =
                      VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
                  dpDS.depthTestEnable = VK_TRUE;
                  dpDS.depthWriteEnable = VK_TRUE;
                  dpDS.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

                  // ★★★ colorWriteMask = 0 ve blend KAPALI.
                  //   Ek: HDR gecisinin bir renk eklentisi var,
                  //   yani attachmentCount 1 KALMALI -- 0 vermek
                  //   gecisle uyumsuz olurdu.
                  // ★ Prepass HICBIR eklentiye yazmaz, ama
                  //   sayisi gecisle UYUSMAK ZORUNDA: HDR
                  //   gecisi artik 2 renk eklentisi tasiyor.
                  VkPipelineColorBlendAttachmentState dpCBA[4]{};
                  for (uint32_t g = 0; g < 4; ++g) {
                    dpCBA[g].colorWriteMask = 0;
                    dpCBA[g].blendEnable = VK_FALSE;
                  }

                  VkPipelineColorBlendStateCreateInfo dpCB{};
                  dpCB.sType =
                      VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
                  dpCB.attachmentCount = 4;
                  dpCB.pAttachments = dpCBA;

                  VkGraphicsPipelineCreateInfo dpPCI = mpPCI;
                  dpPCI.pStages = dpStages;
                  dpPCI.pDepthStencilState = &dpDS;
                  dpPCI.pColorBlendState = &dpCB;

                  VkResult dpRes = safeCreateMaterialPreviewPipeline(
                      vkDevice, &dpPCI,
                      &m_interactiveViewport
                           .materialPreviewDepthPrepassPipeline);
                  if (dpRes != VK_SUCCESS) {
                    // ★ Sessizce eski yola dusulur; telemetride
                    //   depth_prepass=false gorunur. Kol acik ama
                    //   gecis kosmuyorsa sebebi budur.
                    m_interactiveViewport.materialPreviewDepthPrepassPipeline =
                        VK_NULL_HANDLE;
                    SCENE_LOG_WARN(
                        "[VulkanViewportBackend] Derinlik on gecisi pipeline'i "
                        "kurulamadi; "
                        "viewport eski (prepass'siz) yolda kalacak.");
                  }
                }
                if (dpVertModule)
                  vkDestroyShaderModule(vkDevice, dpVertModule, nullptr);
                if (dpFragModule)
                  vkDestroyShaderModule(vkDevice, dpFragModule, nullptr);
              }
            } else {
              SCENE_LOG_WARN("[VulkanViewportBackend] Derinlik on gecisi "
                             "shader'lari bulunamadi: " +
                             dpVertPath + " / " + dpFragPath);
            }
          }

          if (mpResult != VK_SUCCESS) {
            vulkanStartupResult(
                "RayFusion material preview / graphics pipeline", mpResult,
                "material_preview.spv / material_preview_frag.spv");
            SCENE_LOG_WARN(
                "[VulkanViewportBackend] Material preview pipeline creation "
                "failed — falling back to solid/matcap permanently for this "
                "session (likely NVIDIA Maxwell driver bug).");
            m_interactiveViewport.materialPreviewPipeline = VK_NULL_HANDLE;
            m_materialPreviewPipelineGaveUp = true;
            if (m_statusCallback && !m_materialPreviewUnsupportedNotified) {
              m_materialPreviewUnsupportedNotified = true;
              m_statusCallback("Material Preview unavailable on this GPU — "
                               "falling back to Matcap mode.",
                               1);
            }
          } else {
            VkDescriptorSetAllocateInfo mpDsai{};
            mpDsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            mpDsai.descriptorPool =
                m_interactiveViewport.materialPreviewDescPool;
            mpDsai.descriptorSetCount = 1;
            mpDsai.pSetLayouts =
                &m_interactiveViewport.materialPreviewDescLayout;
            VkResult mpAllocRes = Backend::vulkanStartupResult(
                "RayFusion material preview / vkAllocateDescriptorSets",
                vkAllocateDescriptorSets(
                    vkDevice, &mpDsai,
                    &m_interactiveViewport.materialPreviewDescSet));
            updateMaterialPreviewProgramBinding();
            // Bindings 30/31 are read by every material preview vertex
            // shader: a fresh set must never draw with them unwritten.
            ensureFoliageWindDescriptors(true, true);
            /* SCENE_LOG_INFO(std::string("[MP-init] step=allocDescSet result=")
               + std::to_string((int)mpAllocRes) + " descSet=" +
               std::to_string((uintptr_t)m_interactiveViewport.materialPreviewDescSet));*/

            const VkBuffer materialBuffer =
                m_externalMaterialBuffer ? m_externalMaterialBuffer
                                         : m_device->m_materialBuffer.buffer;
            const VkDeviceSize materialRange =
                m_externalMaterialBuffer ? ((m_externalMaterialBufferSize > 0)
                                                ? m_externalMaterialBufferSize
                                                : VK_WHOLE_SIZE)
                                         : VK_WHOLE_SIZE;
            if (materialBuffer != VK_NULL_HANDLE &&
                m_interactiveViewport.materialPreviewDescSet !=
                    VK_NULL_HANDLE) {
              VkDescriptorBufferInfo matBufInfo{};
              matBufInfo.buffer = materialBuffer;
              matBufInfo.offset = 0;
              matBufInfo.range = materialRange;

              VkDescriptorBufferInfo matExtBufInfo{};
              matExtBufInfo.buffer = m_device->m_materialExtBuffer.buffer
                                         ? m_device->m_materialExtBuffer.buffer
                                         : materialBuffer;
              matExtBufInfo.offset = 0;
              matExtBufInfo.range = VK_WHOLE_SIZE;

              VkWriteDescriptorSet mpWds[2]{};
              mpWds[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
              mpWds[0].dstSet = m_interactiveViewport.materialPreviewDescSet;
              mpWds[0].dstBinding = 0;
              mpWds[0].descriptorCount = 1;
              mpWds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
              mpWds[0].pBufferInfo = &matBufInfo;
              mpWds[1] = mpWds[0];
              mpWds[1].dstBinding = 4;
              mpWds[1].pBufferInfo = &matExtBufInfo;
              vkUpdateDescriptorSets(vkDevice, 2, mpWds, 0, nullptr);

              if (!m_interactiveViewport.matcapImage.image) {
                std::vector<uint8_t> white(4 * 2 * 2, 255);
                const int64_t id =
                    this->uploadTexture2D(white.data(), 2, 2, 4, false, false);
                auto it = m_uploadedImages.find(id);
                if (it != m_uploadedImages.end()) {
                  m_interactiveViewport.matcapImage = it->second;
                }
              }
              // Binding 1 (pages) + 29 (slot->ref table) from the
              // shared texture storage. Textures uploaded after the last
              // compaction are not paged yet and read as missing until the
              // next one bumps m_textureCacheGeneration.
              if (!Backend::MaterialTextureBinding::writeAll(
                      *m_device, m_textureStorage,
                      m_interactiveViewport.materialPreviewDescSet, 1, 29)) {
                SCENE_LOG_WARN(
                    "[RayFusion] Material texture pages unavailable; "
                    "material preview set left without textures");
              }

              // ★★★ Damga: binding 1 bu kusagin goruntuleriyle
              //   dolduruldu. Sozlesme VulkanBackend.h'de.
              m_interactiveViewport.materialPreviewDescSetTextureGeneration =
                  m_textureCacheGeneration;

              // ── Binding 2: baked env maps for specular reflection ──
              // Upload studio + outdoor 128×64 RGBA32F maps (one-time, ~256 KB
              // total).
              if (m_interactiveViewport.envMapStudioID == 0) {
                auto studioPixels = bakeEnvMap(false);
                auto outdoorPixels = bakeEnvMap(true);
                m_interactiveViewport.envMapStudioID = this->uploadTexture2D(
                    studioPixels.data(), 128, 64, 4, false, true);
                m_interactiveViewport.envMapOutdoorID = this->uploadTexture2D(
                    outdoorPixels.data(), 128, 64, 4, false, true);
              }
              // Write them into binding 2 array slots 0 and 1.
              auto writeEnvSlot = [&](int64_t id, uint32_t slot) {
                auto it = m_uploadedImages.find(id);
                if (id <= 0 || it == m_uploadedImages.end())
                  return;
                const auto &img = it->second;
                if (!img.view || !img.sampler)
                  return;
                VkDescriptorImageInfo eii{};
                eii.sampler = img.sampler;
                eii.imageView = img.view;
                eii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                VkWriteDescriptorSet ewds{};
                ewds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                ewds.dstSet = m_interactiveViewport.materialPreviewDescSet;
                ewds.dstBinding = 2;
                ewds.dstArrayElement = slot;
                ewds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                ewds.descriptorCount = 1;
                ewds.pImageInfo = &eii;
                vkUpdateDescriptorSets(vkDevice, 1, &ewds, 0, nullptr);
              };
              writeEnvSlot(m_interactiveViewport.envMapStudioID, 0);
              writeEnvSlot(m_interactiveViewport.envMapOutdoorID, 1);

              // ── Binding 3: terrain layer SSBO ──
              // Falls back to material buffer (a valid non-null SSBO) when no
              // terrain data has been uploaded yet — the shader guards on
              // FLAG_TERRAIN so it will never dereference stale data.
              const VkBuffer terrainBuf =
                  (m_device && m_device->m_terrainLayerBuffer.buffer)
                      ? m_device->m_terrainLayerBuffer.buffer
                      : (m_externalMaterialBuffer
                             ? m_externalMaterialBuffer
                             : m_device->m_materialBuffer.buffer);
              if (terrainBuf != VK_NULL_HANDLE) {
                VkDescriptorBufferInfo tLayerBufInfo{};
                tLayerBufInfo.buffer = terrainBuf;
                tLayerBufInfo.offset = 0;
                tLayerBufInfo.range =
                    (m_device && m_device->m_terrainLayerBuffer.buffer)
                        ? (m_device->m_terrainLayerBuffer.size > 0
                               ? m_device->m_terrainLayerBuffer.size
                               : VK_WHOLE_SIZE)
                        : VK_WHOLE_SIZE;
                VkWriteDescriptorSet twds3{};
                twds3.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                twds3.dstSet = m_interactiveViewport.materialPreviewDescSet;
                twds3.dstBinding = 3;
                twds3.descriptorCount = 1;
                twds3.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                twds3.pBufferInfo = &tLayerBufInfo;
                vkUpdateDescriptorSets(vkDevice, 1, &twds3, 0, nullptr);
              }
            }
            SCENE_LOG_INFO(
                "[VulkanViewportBackend] Material preview pipeline created "
                "successfully (texture + env map + terrain support enabled).");
          }
        }
        if (mpVertModule)
          vkDestroyShaderModule(vkDevice, mpVertModule, nullptr);
        if (mpFragModule)
          vkDestroyShaderModule(vkDevice, mpFragModule, nullptr);
      }
    }
  }

#if defined(__ANDROID__) && defined(RT_PLAYER)
  if (!m_interactiveViewport.materialPreviewPipeline ||
      !m_interactiveViewport.materialPreviewDescSet) {
    recordVulkanStartupFailure(
        "RayFusion material pipeline setup returned incomplete resources",
        shaderDir + "/material_preview.spv, material_preview_frag.spv");
    return false;
  }
  clearVulkanStartupFailure();
#endif

#ifndef RT_PLAYER
  //  SCENE_LOG_INFO("[MP-init] step=enterHairPipeline");
  // --- Hair Line Pipeline ---
  if (m_interactiveViewport.hairLinePipeline == VK_NULL_HANDLE) {
    const std::string hairVertPath = shaderDir + "/hair_viewport.spv";
    const std::string hairGeomPath = shaderDir + "/hair_viewport_geom.spv";
    const std::string hairFragPath = shaderDir + "/hair_viewport_frag.spv";
    if (std::filesystem::exists(hairVertPath) &&
        std::filesystem::exists(hairFragPath)) {
      std::vector<uint32_t> hvSPV = loadViewportSPV(hairVertPath);
      std::vector<uint32_t> hgSPV;
      if (std::filesystem::exists(hairGeomPath)) {
        hgSPV = loadViewportSPV(hairGeomPath);
      }
      std::vector<uint32_t> hfSPV = loadViewportSPV(hairFragPath);
      if (!hvSPV.empty() && !hfSPV.empty()) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;

        smci.codeSize = hvSPV.size() * sizeof(uint32_t);
        smci.pCode = hvSPV.data();
        VkShaderModule hVert = VK_NULL_HANDLE;
        vkCreateShaderModule(vkDevice, &smci, nullptr, &hVert);

        VkShaderModule hGeom = VK_NULL_HANDLE;
        if (!hgSPV.empty()) {
          smci.codeSize = hgSPV.size() * sizeof(uint32_t);
          smci.pCode = hgSPV.data();
          vkCreateShaderModule(vkDevice, &smci, nullptr, &hGeom);
        }

        smci.codeSize = hfSPV.size() * sizeof(uint32_t);
        smci.pCode = hfSPV.data();
        VkShaderModule hFrag = VK_NULL_HANDLE;
        vkCreateShaderModule(vkDevice, &smci, nullptr, &hFrag);

        if (hVert && hGeom && hFrag && Hair::RasterShading::createDescriptors(vkDevice,
              m_interactiveViewport.hairDescLayout,m_interactiveViewport.hairDescPool,
              m_interactiveViewport.hairDescSet,m_interactiveViewport.hairLinePipelineLayout,
              sizeof(Hair::RasterShading::Push))) {
          VkPipelineShaderStageCreateInfo hStages[3]{};
          uint32_t stageCount = 0;
          hStages[stageCount].sType =
              VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
          hStages[stageCount].stage = VK_SHADER_STAGE_VERTEX_BIT;
          hStages[stageCount].module = hVert;
          hStages[stageCount].pName = "main";
          stageCount++;

          if (hGeom) {
            hStages[stageCount].sType =
                VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            hStages[stageCount].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
            hStages[stageCount].module = hGeom;
            hStages[stageCount].pName = "main";
            stageCount++;
          }

          hStages[stageCount].sType =
              VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
          hStages[stageCount].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
          hStages[stageCount].module = hFrag;
          hStages[stageCount].pName = "main";
          stageCount++;

          // Vertex: {vec3 position, float v_coord, float thickness, vec3 color}
          // = 32 bytes
          VkVertexInputBindingDescription hBinding{};
          hBinding.binding = 0;
          hBinding.stride = sizeof(float) * 8;
          hBinding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

          VkVertexInputAttributeDescription hAttribs[4]{};
          hAttribs[0].location = 0;
          hAttribs[0].binding = 0;
          hAttribs[0].format = VK_FORMAT_R32G32B32_SFLOAT;
          hAttribs[0].offset = 0;
          hAttribs[1].location = 1;
          hAttribs[1].binding = 0;
          hAttribs[1].format = VK_FORMAT_R32_SFLOAT;
          hAttribs[1].offset = sizeof(float) * 3;
          hAttribs[2].location = 2;
          hAttribs[2].binding = 0;
          hAttribs[2].format = VK_FORMAT_R32_SFLOAT;
          hAttribs[2].offset = sizeof(float) * 4;
          hAttribs[3].location = 3;
          hAttribs[3].binding = 0;
          hAttribs[3].format = VK_FORMAT_R32G32B32_SFLOAT;
          hAttribs[3].offset = sizeof(float) * 5;

          VkPipelineVertexInputStateCreateInfo hVI{};
          hVI.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
          hVI.vertexBindingDescriptionCount = 1;
          hVI.pVertexBindingDescriptions = &hBinding;
          hVI.vertexAttributeDescriptionCount = 4;
          hVI.pVertexAttributeDescriptions = hAttribs;

          VkPipelineInputAssemblyStateCreateInfo hIA{};
          hIA.sType =
              VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
          hIA.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;

          VkPipelineViewportStateCreateInfo hVP{};
          hVP.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
          hVP.viewportCount = 1;
          hVP.scissorCount = 1;

          VkPipelineRasterizationStateCreateInfo hRas{};
          hRas.sType =
              VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
          hRas.polygonMode = VK_POLYGON_MODE_FILL;
          hRas.lineWidth = 1.0f;
          hRas.cullMode = VK_CULL_MODE_NONE;
          hRas.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

          VkPipelineMultisampleStateCreateInfo hMS{};
          hMS.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
          hMS.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

          VkPipelineDepthStencilStateCreateInfo hDS{};
          hDS.sType =
              VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
          hDS.depthTestEnable = VK_TRUE;
          hDS.depthWriteEnable = VK_TRUE; // nearest fiber wins; early depth rejects overdraw
          hDS.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

          VkPipelineColorBlendAttachmentState hCBA{};
          hCBA.colorWriteMask =
              VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
              VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

          VkPipelineColorBlendStateCreateInfo hCB{};
          hCB.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
          hCB.attachmentCount = 1;
          hCB.pAttachments = &hCBA;

          VkDynamicState hDyn[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                                    VK_DYNAMIC_STATE_SCISSOR};
          VkPipelineDynamicStateCreateInfo hDynState{};
          hDynState.sType =
              VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
          hDynState.dynamicStateCount = 2;
          hDynState.pDynamicStates = hDyn;

          // Private groom records + the same scene light buffer used by RT.
          // Existing 32-byte line stream, no duplicated per-strand material data.

          VkGraphicsPipelineCreateInfo hPI{};
          hPI.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
          hPI.stageCount = stageCount;
          hPI.pStages = hStages;
          hPI.pVertexInputState = &hVI;
          hPI.pInputAssemblyState = &hIA;
          hPI.pViewportState = &hVP;
          hPI.pRasterizationState = &hRas;
          hPI.pMultisampleState = &hMS;
          hPI.pDepthStencilState = &hDS;
          hPI.pColorBlendState = &hCB;
          hPI.pDynamicState = &hDynState;
          hPI.layout = m_interactiveViewport.hairLinePipelineLayout;
          hPI.renderPass = m_interactiveViewport.renderPass;
          hPI.subpass = 0;

          vkCreateGraphicsPipelines(vkDevice, VK_NULL_HANDLE, 1, &hPI, nullptr,
                                    &m_interactiveViewport.hairLinePipeline);
        }
        if(hVert)vkDestroyShaderModule(vkDevice, hVert, nullptr);
        if(hGeom)vkDestroyShaderModule(vkDevice, hGeom, nullptr);
        if(hFrag)vkDestroyShaderModule(vkDevice, hFrag, nullptr);
      }
    }
  }
#endif

  // --- Particle Billboard Pipelines (VulkanViewportParticles.cpp) ---
  ensureParticleBillboardPipelines(shaderDir);

#ifndef RT_PLAYER
  // --- Edit-Mesh Overlay Pipelines (wireframe / face fill / vertex markers)
  // ---
  if (m_interactiveViewport.editOverlayPipelineLayout == VK_NULL_HANDLE) {
    // Push-constant-only layout: mat4 mvp + 4x vec4 = 128 bytes, vertex stage.
    VkPushConstantRange ePCR{};
    ePCR.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    ePCR.offset = 0;
    ePCR.size = sizeof(float) * 32;
    VkPipelineLayoutCreateInfo ePLCI{};
    ePLCI.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ePLCI.pushConstantRangeCount = 1;
    ePLCI.pPushConstantRanges = &ePCR;
    vkCreatePipelineLayout(vkDevice, &ePLCI, nullptr,
                           &m_interactiveViewport.editOverlayPipelineLayout);
  }
  if (m_interactiveViewport.editOverlayPipelineLayout != VK_NULL_HANDLE &&
      (m_interactiveViewport.editLinePipeline == VK_NULL_HANDLE ||
       m_interactiveViewport.editFacePipeline == VK_NULL_HANDLE ||
       m_interactiveViewport.editPointPipeline == VK_NULL_HANDLE)) {

    auto loadModule = [&](const std::string &path) -> VkShaderModule {
      if (!std::filesystem::exists(path))
        return VK_NULL_HANDLE;
      std::vector<uint32_t> spv = loadViewportSPV(path);
      if (spv.empty())
        return VK_NULL_HANDLE;
      VkShaderModuleCreateInfo smci{};
      smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
      smci.codeSize = spv.size() * sizeof(uint32_t);
      smci.pCode = spv.data();
      VkShaderModule mod = VK_NULL_HANDLE;
      vkCreateShaderModule(vkDevice, &smci, nullptr, &mod);
      return mod;
    };
    VkShaderModule eVert = loadModule(shaderDir + "/edit_overlay.spv");
    VkShaderModule eFrag = loadModule(shaderDir + "/edit_overlay_frag.spv");
    VkShaderModule epVert = loadModule(shaderDir + "/edit_overlay_point.spv");
    VkShaderModule epFrag =
        loadModule(shaderDir + "/edit_overlay_point_frag.spv");

    // Shared fixed state. Two vertex streams: 0 = vec3 position, 1 = uint
    // flags. Line/face pipelines consume them per-vertex (indexed); the point
    // pipeline re-binds the same buffers per-instance and expands a quad
    // from gl_VertexIndex.
    auto buildPipeline = [&](VkShaderModule vert, VkShaderModule frag,
                             VkPrimitiveTopology topology,
                             VkVertexInputRate inputRate,
                             VkPipeline *outPipeline) {
      if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE)
        return;

      VkPipelineShaderStageCreateInfo eStages[2]{};
      eStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      eStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
      eStages[0].module = vert;
      eStages[0].pName = "main";
      eStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      eStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
      eStages[1].module = frag;
      eStages[1].pName = "main";

      VkVertexInputBindingDescription eBindings[2]{};
      eBindings[0].binding = 0;
      eBindings[0].stride = sizeof(float) * 3;
      eBindings[0].inputRate = inputRate;
      eBindings[1].binding = 1;
      eBindings[1].stride = sizeof(uint32_t);
      eBindings[1].inputRate = inputRate;

      VkVertexInputAttributeDescription eAttribs[2]{};
      eAttribs[0].location = 0;
      eAttribs[0].binding = 0;
      eAttribs[0].format = VK_FORMAT_R32G32B32_SFLOAT;
      eAttribs[0].offset = 0;
      eAttribs[1].location = 1;
      eAttribs[1].binding = 1;
      eAttribs[1].format = VK_FORMAT_R32_UINT;
      eAttribs[1].offset = 0;

      VkPipelineVertexInputStateCreateInfo eVI{};
      eVI.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
      eVI.vertexBindingDescriptionCount = 2;
      eVI.pVertexBindingDescriptions = eBindings;
      eVI.vertexAttributeDescriptionCount = 2;
      eVI.pVertexAttributeDescriptions = eAttribs;

      VkPipelineInputAssemblyStateCreateInfo eIA{};
      eIA.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
      eIA.topology = topology;

      VkPipelineViewportStateCreateInfo eVP{};
      eVP.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
      eVP.viewportCount = 1;
      eVP.scissorCount = 1;

      VkPipelineRasterizationStateCreateInfo eRas{};
      eRas.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
      eRas.polygonMode = VK_POLYGON_MODE_FILL;
      eRas.lineWidth = 1.0f;
      eRas.cullMode = VK_CULL_MODE_NONE;
      eRas.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

      VkPipelineMultisampleStateCreateInfo eMS{};
      eMS.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
      eMS.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

      VkPipelineDepthStencilStateCreateInfo eDS{};
      eDS.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
      eDS.depthTestEnable = VK_TRUE;
      eDS.depthWriteEnable =
          VK_FALSE; // overlay: test against scene, never occlude it
      eDS.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

      VkPipelineColorBlendAttachmentState eCBA{};
      eCBA.blendEnable = VK_TRUE;
      eCBA.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
      eCBA.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      eCBA.colorBlendOp = VK_BLEND_OP_ADD;
      eCBA.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
      eCBA.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      eCBA.alphaBlendOp = VK_BLEND_OP_ADD;
      eCBA.colorWriteMask = VK_COLOR_COMPONENT_R_BIT |
                            VK_COLOR_COMPONENT_G_BIT |
                            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

      VkPipelineColorBlendStateCreateInfo eCB{};
      eCB.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
      eCB.attachmentCount = 1;
      eCB.pAttachments = &eCBA;

      VkDynamicState eDyn[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                                VK_DYNAMIC_STATE_SCISSOR};
      VkPipelineDynamicStateCreateInfo eDynState{};
      eDynState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
      eDynState.dynamicStateCount = 2;
      eDynState.pDynamicStates = eDyn;

      VkGraphicsPipelineCreateInfo ePI{};
      ePI.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
      ePI.stageCount = 2;
      ePI.pStages = eStages;
      ePI.pVertexInputState = &eVI;
      ePI.pInputAssemblyState = &eIA;
      ePI.pViewportState = &eVP;
      ePI.pRasterizationState = &eRas;
      ePI.pMultisampleState = &eMS;
      ePI.pDepthStencilState = &eDS;
      ePI.pColorBlendState = &eCB;
      ePI.pDynamicState = &eDynState;
      ePI.layout = m_interactiveViewport.editOverlayPipelineLayout;
      ePI.renderPass = m_interactiveViewport.renderPass;
      ePI.subpass = 0;

      vkCreateGraphicsPipelines(vkDevice, VK_NULL_HANDLE, 1, &ePI, nullptr,
                                outPipeline);
    };

    if (m_interactiveViewport.editLinePipeline == VK_NULL_HANDLE) {
      buildPipeline(eVert, eFrag, VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
                    VK_VERTEX_INPUT_RATE_VERTEX,
                    &m_interactiveViewport.editLinePipeline);
    }
    if (m_interactiveViewport.editFacePipeline == VK_NULL_HANDLE) {
      buildPipeline(eVert, eFrag, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                    VK_VERTEX_INPUT_RATE_VERTEX,
                    &m_interactiveViewport.editFacePipeline);
    }
    if (m_interactiveViewport.editPointPipeline == VK_NULL_HANDLE) {
      buildPipeline(epVert, epFrag, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                    VK_VERTEX_INPUT_RATE_INSTANCE,
                    &m_interactiveViewport.editPointPipeline);
    }

    if (eVert)
      vkDestroyShaderModule(vkDevice, eVert, nullptr);
    if (eFrag)
      vkDestroyShaderModule(vkDevice, eFrag, nullptr);
    if (epVert)
      vkDestroyShaderModule(vkDevice, epVert, nullptr);
    if (epFrag)
      vkDestroyShaderModule(vkDevice, epFrag, nullptr);
  }

#endif

#ifndef RT_PLAYER
  // ── Selection outline: render passes + pipelines (created once) ─────────
  // Mask pass re-draws the selected instances into an R8G8 target
  // (G = full silhouette via depth-test-off, R = visible via depth-test
  // against the scene depth left by the main pass), then the composite pass
  // edge-detects the mask over the finished color image. Everything here is
  // optional: when the SPIR-V is missing the pipelines stay null and the
  // draw path simply skips, leaving the UI on its ImGui fallback.
  if (m_interactiveViewport.selectionMaskRenderPass == VK_NULL_HANDLE) {
    VkAttachmentDescription mAtt[2]{};
    mAtt[0].format = VK_FORMAT_R8G8_UNORM;
    mAtt[0].samples = VK_SAMPLE_COUNT_1_BIT;
    mAtt[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    mAtt[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    mAtt[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    mAtt[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    mAtt[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    mAtt[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    // Scene depth: loaded read-only (depthWriteEnable=false in both
    // pipelines); contents are not needed after this pass.
    mAtt[1].format = VK_FORMAT_D32_SFLOAT;
    mAtt[1].samples = VK_SAMPLE_COUNT_1_BIT;
    mAtt[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    mAtt[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    mAtt[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    mAtt[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    mAtt[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    mAtt[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference mColorRef{};
    mColorRef.attachment = 0;
    mColorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference mDepthRef{};
    mDepthRef.attachment = 1;
    mDepthRef.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkSubpassDescription mSub{};
    mSub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    mSub.colorAttachmentCount = 1;
    mSub.pColorAttachments = &mColorRef;
    mSub.pDepthStencilAttachment = &mDepthRef;

    VkSubpassDependency mDeps[2]{};
    // Main pass depth writes -> our depth test reads.
    mDeps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    mDeps[0].dstSubpass = 0;
    mDeps[0].srcStageMask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    mDeps[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    mDeps[0].dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    mDeps[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                             VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    // Mask writes -> composite fragment shader sampling.
    mDeps[1].srcSubpass = 0;
    mDeps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    mDeps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    mDeps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    mDeps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    mDeps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    VkRenderPassCreateInfo mRPCI{};
    mRPCI.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    mRPCI.attachmentCount = 2;
    mRPCI.pAttachments = mAtt;
    mRPCI.subpassCount = 1;
    mRPCI.pSubpasses = &mSub;
    mRPCI.dependencyCount = 2;
    mRPCI.pDependencies = mDeps;
    vkCreateRenderPass(vkDevice, &mRPCI, nullptr,
                       &m_interactiveViewport.selectionMaskRenderPass);
  }
  if (m_interactiveViewport.selectionCompositeRenderPass == VK_NULL_HANDLE) {
    // Composite over the finished color image. The main pass leaves the
    // color image in GENERAL; keep it there so the staging copy that
    // follows sees the layout it expects.
    VkAttachmentDescription cAtt{};
    cAtt.format = VK_FORMAT_R8G8B8A8_UNORM;
    cAtt.samples = VK_SAMPLE_COUNT_1_BIT;
    cAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    cAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    cAtt.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    cAtt.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    cAtt.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
    cAtt.finalLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkAttachmentReference cColorRef{};
    cColorRef.attachment = 0;
    cColorRef.layout = VK_IMAGE_LAYOUT_GENERAL;

    VkSubpassDescription cSub{};
    cSub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    cSub.colorAttachmentCount = 1;
    cSub.pColorAttachments = &cColorRef;

    VkSubpassDependency cDep{};
    cDep.srcSubpass = VK_SUBPASS_EXTERNAL;
    cDep.dstSubpass = 0;
    cDep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    cDep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    cDep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    cDep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo cRPCI{};
    cRPCI.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    cRPCI.attachmentCount = 1;
    cRPCI.pAttachments = &cAtt;
    cRPCI.subpassCount = 1;
    cRPCI.pSubpasses = &cSub;
    cRPCI.dependencyCount = 1;
    cRPCI.pDependencies = &cDep;
    vkCreateRenderPass(vkDevice, &cRPCI, nullptr,
                       &m_interactiveViewport.selectionCompositeRenderPass);
  }
  if (m_interactiveViewport.selectionMaskSampler == VK_NULL_HANDLE) {
    // Bilinear so the composite's fractional kernel offsets give cheap AA.
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    vkCreateSampler(vkDevice, &sci, nullptr,
                    &m_interactiveViewport.selectionMaskSampler);
  }
  if (m_interactiveViewport.selectionMaskPipelineLayout == VK_NULL_HANDLE) {
    // mat4 viewProj + vec4 maskValue = 80 bytes, vertex stage.
    VkPushConstantRange sPCR{};
    sPCR.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    sPCR.offset = 0;
    sPCR.size = sizeof(float) * 20;
    VkPipelineLayoutCreateInfo sPLCI{};
    sPLCI.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    sPLCI.pushConstantRangeCount = 1;
    sPLCI.pPushConstantRanges = &sPCR;
    vkCreatePipelineLayout(vkDevice, &sPLCI, nullptr,
                           &m_interactiveViewport.selectionMaskPipelineLayout);
  }
  if (m_interactiveViewport.selectionCompositeDescLayout == VK_NULL_HANDLE) {
    VkDescriptorSetLayoutBinding maskBinding{};
    maskBinding.binding = 0;
    maskBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    maskBinding.descriptorCount = 1;
    maskBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 1;
    dslci.pBindings = &maskBinding;
    vkCreateDescriptorSetLayout(
        vkDevice, &dslci, nullptr,
        &m_interactiveViewport.selectionCompositeDescLayout);

    if (m_interactiveViewport.selectionCompositeDescLayout != VK_NULL_HANDLE) {
      VkDescriptorPoolSize poolSize{};
      poolSize.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      poolSize.descriptorCount = 1;
      VkDescriptorPoolCreateInfo dpci{};
      dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      dpci.poolSizeCount = 1;
      dpci.pPoolSizes = &poolSize;
      dpci.maxSets = 1;
      if (vkCreateDescriptorPool(
              vkDevice, &dpci, nullptr,
              &m_interactiveViewport.selectionCompositeDescPool) ==
          VK_SUCCESS) {
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = m_interactiveViewport.selectionCompositeDescPool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &m_interactiveViewport.selectionCompositeDescLayout;
        vkAllocateDescriptorSets(
            vkDevice, &dsai, &m_interactiveViewport.selectionCompositeDescSet);
      }
    }
  }
  if (m_interactiveViewport.selectionCompositePipelineLayout ==
          VK_NULL_HANDLE &&
      m_interactiveViewport.selectionCompositeDescLayout != VK_NULL_HANDLE) {
    // 4x vec4 (primary/secondary/occluded colors + params) fragment stage.
    VkPushConstantRange cPCR{};
    cPCR.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    cPCR.offset = 0;
    cPCR.size = sizeof(float) * 16;
    VkPipelineLayoutCreateInfo cPLCI{};
    cPLCI.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    cPLCI.pushConstantRangeCount = 1;
    cPLCI.pPushConstantRanges = &cPCR;
    cPLCI.setLayoutCount = 1;
    cPLCI.pSetLayouts = &m_interactiveViewport.selectionCompositeDescLayout;
    vkCreatePipelineLayout(
        vkDevice, &cPLCI, nullptr,
        &m_interactiveViewport.selectionCompositePipelineLayout);
  }
  if (m_interactiveViewport.selectionMaskRenderPass != VK_NULL_HANDLE &&
      m_interactiveViewport.selectionMaskPipelineLayout != VK_NULL_HANDLE &&
      (m_interactiveViewport.selectionMaskFullPipeline == VK_NULL_HANDLE ||
       m_interactiveViewport.selectionMaskVisiblePipeline == VK_NULL_HANDLE)) {

    auto loadSelModule = [&](const std::string &path) -> VkShaderModule {
      if (!std::filesystem::exists(path))
        return VK_NULL_HANDLE;
      std::vector<uint32_t> spv = loadViewportSPV(path);
      if (spv.empty())
        return VK_NULL_HANDLE;
      VkShaderModuleCreateInfo smci{};
      smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
      smci.codeSize = spv.size() * sizeof(uint32_t);
      smci.pCode = spv.data();
      VkShaderModule mod = VK_NULL_HANDLE;
      vkCreateShaderModule(vkDevice, &smci, nullptr, &mod);
      return mod;
    };
    VkShaderModule smVert = loadSelModule(shaderDir + "/selection_mask.spv");
    VkShaderModule smFrag =
        loadSelModule(shaderDir + "/selection_mask_frag.spv");

    auto buildMaskPipeline = [&](bool depthTest,
                                 VkColorComponentFlags writeMask,
                                 VkPipeline *outPipeline) {
      if (smVert == VK_NULL_HANDLE || smFrag == VK_NULL_HANDLE)
        return;

      VkPipelineShaderStageCreateInfo stages[2]{};
      stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
      stages[0].module = smVert;
      stages[0].pName = "main";
      stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
      stages[1].module = smFrag;
      stages[1].pName = "main";

      // Stream 0: raster mesh position buffer (vec3). Stream 1: one
      // mat4 per selected instance (per-instance rate).
      VkVertexInputBindingDescription bind[2]{};
      bind[0].binding = 0;
      bind[0].stride = sizeof(float) * 3;
      bind[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
      bind[1].binding = 1;
      bind[1].stride = sizeof(float) * 16;
      bind[1].inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;

      VkVertexInputAttributeDescription attr[5]{};
      attr[0].location = 0;
      attr[0].binding = 0;
      attr[0].format = VK_FORMAT_R32G32B32_SFLOAT;
      attr[0].offset = 0;
      for (int i = 0; i < 4; ++i) {
        attr[1 + i].location = 1 + i;
        attr[1 + i].binding = 1;
        attr[1 + i].format = VK_FORMAT_R32G32B32A32_SFLOAT;
        attr[1 + i].offset = sizeof(float) * 4 * i;
      }

      VkPipelineVertexInputStateCreateInfo vi{};
      vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
      vi.vertexBindingDescriptionCount = 2;
      vi.pVertexBindingDescriptions = bind;
      vi.vertexAttributeDescriptionCount = 5;
      vi.pVertexAttributeDescriptions = attr;

      VkPipelineInputAssemblyStateCreateInfo ia{};
      ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
      ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

      VkPipelineViewportStateCreateInfo vp{};
      vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
      vp.viewportCount = 1;
      vp.scissorCount = 1;

      VkPipelineRasterizationStateCreateInfo ras{};
      ras.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
      ras.polygonMode = VK_POLYGON_MODE_FILL;
      ras.lineWidth = 1.0f;
      ras.cullMode =
          VK_CULL_MODE_NONE; // silhouette must include backfaces (open meshes)
      ras.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

      VkPipelineMultisampleStateCreateInfo ms{};
      ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
      ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

      VkPipelineDepthStencilStateCreateInfo ds{};
      ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
      ds.depthTestEnable = depthTest ? VK_TRUE : VK_FALSE;
      ds.depthWriteEnable = VK_FALSE; // scene depth is read-only here
      ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

      // MAX blend so overlapping primary (1.0) and secondary (0.5)
      // silhouettes keep the stronger tier per channel.
      VkPipelineColorBlendAttachmentState cba{};
      cba.blendEnable = VK_TRUE;
      cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
      cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
      cba.colorBlendOp = VK_BLEND_OP_MAX;
      cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
      cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
      cba.alphaBlendOp = VK_BLEND_OP_MAX;
      cba.colorWriteMask = writeMask;

      VkPipelineColorBlendStateCreateInfo cb{};
      cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
      cb.attachmentCount = 1;
      cb.pAttachments = &cba;

      VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                               VK_DYNAMIC_STATE_SCISSOR};
      VkPipelineDynamicStateCreateInfo dynState{};
      dynState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
      dynState.dynamicStateCount = 2;
      dynState.pDynamicStates = dyn;

      VkGraphicsPipelineCreateInfo pi{};
      pi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
      pi.stageCount = 2;
      pi.pStages = stages;
      pi.pVertexInputState = &vi;
      pi.pInputAssemblyState = &ia;
      pi.pViewportState = &vp;
      pi.pRasterizationState = &ras;
      pi.pMultisampleState = &ms;
      pi.pDepthStencilState = &ds;
      pi.pColorBlendState = &cb;
      pi.pDynamicState = &dynState;
      pi.layout = m_interactiveViewport.selectionMaskPipelineLayout;
      pi.renderPass = m_interactiveViewport.selectionMaskRenderPass;
      pi.subpass = 0;
      vkCreateGraphicsPipelines(vkDevice, VK_NULL_HANDLE, 1, &pi, nullptr,
                                outPipeline);
    };

    if (m_interactiveViewport.selectionMaskFullPipeline == VK_NULL_HANDLE) {
      buildMaskPipeline(false, VK_COLOR_COMPONENT_G_BIT,
                        &m_interactiveViewport.selectionMaskFullPipeline);
    }
    if (m_interactiveViewport.selectionMaskVisiblePipeline == VK_NULL_HANDLE) {
      buildMaskPipeline(true, VK_COLOR_COMPONENT_R_BIT,
                        &m_interactiveViewport.selectionMaskVisiblePipeline);
    }

    if (smVert)
      vkDestroyShaderModule(vkDevice, smVert, nullptr);
    if (smFrag)
      vkDestroyShaderModule(vkDevice, smFrag, nullptr);
  }
  if (m_interactiveViewport.selectionCompositePipeline == VK_NULL_HANDLE &&
      m_interactiveViewport.selectionCompositeRenderPass != VK_NULL_HANDLE &&
      m_interactiveViewport.selectionCompositePipelineLayout !=
          VK_NULL_HANDLE) {

    auto loadSelModule = [&](const std::string &path) -> VkShaderModule {
      if (!std::filesystem::exists(path))
        return VK_NULL_HANDLE;
      std::vector<uint32_t> spv = loadViewportSPV(path);
      if (spv.empty())
        return VK_NULL_HANDLE;
      VkShaderModuleCreateInfo smci{};
      smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
      smci.codeSize = spv.size() * sizeof(uint32_t);
      smci.pCode = spv.data();
      VkShaderModule mod = VK_NULL_HANDLE;
      vkCreateShaderModule(vkDevice, &smci, nullptr, &mod);
      return mod;
    };
    VkShaderModule soVert = loadSelModule(shaderDir + "/selection_outline.spv");
    VkShaderModule soFrag =
        loadSelModule(shaderDir + "/selection_outline_frag.spv");

    if (soVert != VK_NULL_HANDLE && soFrag != VK_NULL_HANDLE) {
      VkPipelineShaderStageCreateInfo stages[2]{};
      stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
      stages[0].module = soVert;
      stages[0].pName = "main";
      stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
      stages[1].module = soFrag;
      stages[1].pName = "main";

      VkPipelineVertexInputStateCreateInfo vi{};
      vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

      VkPipelineInputAssemblyStateCreateInfo ia{};
      ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
      ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

      VkPipelineViewportStateCreateInfo vp{};
      vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
      vp.viewportCount = 1;
      vp.scissorCount = 1;

      VkPipelineRasterizationStateCreateInfo ras{};
      ras.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
      ras.polygonMode = VK_POLYGON_MODE_FILL;
      ras.lineWidth = 1.0f;
      ras.cullMode = VK_CULL_MODE_NONE;
      ras.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

      VkPipelineMultisampleStateCreateInfo ms{};
      ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
      ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

      VkPipelineDepthStencilStateCreateInfo ds{};
      ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

      VkPipelineColorBlendAttachmentState cba{};
      cba.blendEnable = VK_TRUE;
      cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
      cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      cba.colorBlendOp = VK_BLEND_OP_ADD;
      cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
      cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      cba.alphaBlendOp = VK_BLEND_OP_ADD;
      cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                           VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

      VkPipelineColorBlendStateCreateInfo cb{};
      cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
      cb.attachmentCount = 1;
      cb.pAttachments = &cba;

      VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                               VK_DYNAMIC_STATE_SCISSOR};
      VkPipelineDynamicStateCreateInfo dynState{};
      dynState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
      dynState.dynamicStateCount = 2;
      dynState.pDynamicStates = dyn;

      VkGraphicsPipelineCreateInfo pi{};
      pi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
      pi.stageCount = 2;
      pi.pStages = stages;
      pi.pVertexInputState = &vi;
      pi.pInputAssemblyState = &ia;
      pi.pViewportState = &vp;
      pi.pRasterizationState = &ras;
      pi.pMultisampleState = &ms;
      pi.pDepthStencilState = &ds;
      pi.pColorBlendState = &cb;
      pi.pDynamicState = &dynState;
      pi.layout = m_interactiveViewport.selectionCompositePipelineLayout;
      pi.renderPass = m_interactiveViewport.selectionCompositeRenderPass;
      pi.subpass = 0;
      vkCreateGraphicsPipelines(
          vkDevice, VK_NULL_HANDLE, 1, &pi, nullptr,
          &m_interactiveViewport.selectionCompositePipeline);
    }
    if (soVert)
      vkDestroyShaderModule(vkDevice, soVert, nullptr);
    if (soFrag)
      vkDestroyShaderModule(vkDevice, soFrag, nullptr);
  }

#endif

  // SCENE_LOG_INFO("[MP-init] step=postAllPipelines");
  if (m_interactiveViewport.materialPreviewDescSet != VK_NULL_HANDLE) {
    ensureMaterialPreviewFrameUniform();
    ensureFoliageWindDescriptors(false);
    ensureMaterialPreviewIblResources(shaderDir);
    ensureMaterialPreviewShadowResources(shaderDir);
#ifdef RT_PLAYER
    if (m_device->m_volumeCount > 0) {
      ensureMaterialPreviewVolumeResources(shaderDir);
      ensureMaterialPreviewSdfSurfaceResources(shaderDir);
    }
#endif
  }
  Backend::saveViewportPipelineCache(vkDevice);
  // NOTE: selection-outline mask resources are intentionally NOT part of
  // this early-return: they are created in the same resize pass as the
  // main framebuffer below, and if their creation ever failed (memory
  // pressure) re-trying every frame would thrash the whole viewport.
  if (m_interactiveViewport.width == width &&
      m_interactiveViewport.height == height &&
      m_interactiveViewport.framebuffer != VK_NULL_HANDLE &&
      m_interactiveViewport.hdrFramebuffer != VK_NULL_HANDLE &&
      m_interactiveViewport.hdrColorImage.image != VK_NULL_HANDLE &&
      m_interactiveViewport.colorImage.image != VK_NULL_HANDLE &&
      m_interactiveViewport.depthImage.image != VK_NULL_HANDLE &&
      m_interactiveViewport.stagingBuffer.buffer != VK_NULL_HANDLE &&
      (m_interactiveViewport.materialPreviewDescSet == VK_NULL_HANDLE ||
       m_materialPreviewTransmission != nullptr)) {
    return true;
  }

  // ★★★★ Resize/recreate destroys the transmission image + sampler, which a
  //   frame still in the ring may be sampling. Validation (VUID-vkDestroyImage
  //   -01000 / vkDestroySampler-01082) caught exactly this just before the
  //   RayFusion -> Rendered device loss; every other destroy site drains first.
  drainInteractiveViewportInFlight("target_recreate");
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
  auto &presenter = AppRuntime::PlayerSwapchainPresenter::instance();
  presenter.discard(m_interactiveViewport.colorImage.image);
  if (presenter.failed())
    return false;
#endif
  if (g_vulkan_device_lost)
    return false;
  destroyInteractiveViewportResourcesImpl(true);
  // SCENE_LOG_INFO("[MP-init] step=createImages");

  m_interactiveViewport.colorImage = m_device->createImage2D(
      (uint32_t)width, (uint32_t)height, VK_FORMAT_R8G8B8A8_UNORM,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
          VK_IMAGE_USAGE_TRANSFER_DST_BIT |
          // ★ STORAGE: post compute'un yazdigi hedef burasi. R8G8B8A8_UNORM'un
          //   storage-image destegi Vulkan'in zorunlu format listesindedir.
          VK_IMAGE_USAGE_STORAGE_BIT,
      VK_IMAGE_ASPECT_COLOR_BIT);
  // ★★★★ Scene-linear ara hedef. DoF bunun uzerinde kosar: bokeh, parlak
  //   noktanin daire olarak acilmasidir ve tonemap sonrasi 8-bit goruntude o
  //   nokta ZATEN kirpilmistir -- orada bulanistirmak gri leke uretir.
  // ★ STORAGE eklendi: yansima gecisi bu goruntuye DOGRUDAN yazar
  //   (`agirlik * (izlenen - env)`). Ayri bir hedefe yazip sonra toplamak bir
  //   kopya daha ve ikinci bir "kim ne zaman okudu" sorusu demek olurdu.
  //   R16G16B16A16_SFLOAT'in storage-image destegi Vulkan'in zorunlu format
  //   listesindedir.
  // TBDR (Mali-G52): STORAGE_BIT disables AFBC on the 64 bpp HDR target.
  // Only request it when ray-query reflections or volumetric clouds need
  // compute imageStore writes to hdrColorImage.
#ifndef __ANDROID__
  const VkImageUsageFlags hdrStorageUsage = VK_IMAGE_USAGE_STORAGE_BIT; // HDR VFX bloom
#else
  const VkImageUsageFlags hdrStorageUsage =
      (m_device->getCapabilities().supportsRayQuery || m_cloudRtRendering)
          ? VK_IMAGE_USAGE_STORAGE_BIT
          : 0u;
#endif
  m_interactiveViewport.hdrColorImage = m_device->createImage2D(
      (uint32_t)width, (uint32_t)height, VK_FORMAT_R16G16B16A16_SFLOAT,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
          VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | hdrStorageUsage,
      VK_IMAGE_ASPECT_COLOR_BIT);
  // ★★★ Reflection G-buffer. STORAGE degil SAMPLED: yansima compute'u bunu
  //   texelFetch ile okur, uzerine yazmaz. Basarisizligi olumcul DEGIL --
  //   asagidaki zorunlu-kaynak kontrolune girmiyor; yoksa yansima gecisi
  //   kendini kapatir ve viewport env lookup'iyla calismaya devam eder.
  if (!ensureRasterObjectMotionImage(width, height)) {
    recordVulkanStartupFailure("ensureRasterObjectMotionImage returned false");
    destroyInteractiveViewportResourcesImpl(true);
    return false;
  }
  m_interactiveViewport.reflectionNormalImage = m_device->createImage2D(
      (uint32_t)width, (uint32_t)height, kRfGbufferNormalFormat,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_ASPECT_COLOR_BIT);
  m_interactiveViewport.reflectionSpecularImage = m_device->createImage2D(
      (uint32_t)width, (uint32_t)height, kRfGbufferSpecularFormat,
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      VK_IMAGE_ASPECT_COLOR_BIT);
#ifdef _WIN32
  // FSR writes display depth. Raster GTAO snapshots the scene-size prepass
  // before opaque shading. Keep transfer usage off tiled mobile targets.
  constexpr VkImageUsageFlags rasterDepthTransferUsage =
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
#else
  constexpr VkImageUsageFlags rasterDepthTransferUsage = 0u;
#endif
  m_interactiveViewport.depthImage = m_device->createImage2D(
      (uint32_t)width, (uint32_t)height, VK_FORMAT_D32_SFLOAT,
      // ★ SAMPLED: CoC yaricapi derinlikten hesaplanir. Bu bayrak olmadan
      //   post compute'un derinlik descriptor'i gecersizdir ve belirti
      //   "DoF hicbir sey yapmiyor" olur.
      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
          rasterDepthTransferUsage,
      VK_IMAGE_ASPECT_DEPTH_BIT);

  VulkanRT::BufferCreateInfo stagingInfo{};
  stagingInfo.size = (uint64_t)width * (uint64_t)height * 4ull;
  stagingInfo.usage = VulkanRT::BufferUsage::TRANSFER_DST;
  stagingInfo.location = VulkanRT::MemoryLocation::GPU_TO_CPU;
  m_interactiveViewport.stagingBuffer = m_device->createBuffer(stagingInfo);

  if (!m_interactiveViewport.colorImage.image ||
      !m_interactiveViewport.hdrColorImage.image ||
      !m_interactiveViewport.depthImage.image ||
      !m_interactiveViewport.stagingBuffer.buffer) {
    recordVulkanStartupFailure(
        "RayFusion viewport target creation returned an empty image or buffer");
    destroyInteractiveViewportResourcesImpl(true);
    return false;
  }

  VkImageView attachments[2] = {m_interactiveViewport.colorImage.view,
                                m_interactiveViewport.depthImage.view};
  VkFramebufferCreateInfo framebufferInfo{};
  framebufferInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
  framebufferInfo.renderPass = m_interactiveViewport.renderPass;
  framebufferInfo.attachmentCount = 2;
  framebufferInfo.pAttachments = attachments;
  framebufferInfo.width = (uint32_t)width;
  framebufferInfo.height = (uint32_t)height;
  framebufferInfo.layers = 1;
  if (Backend::vulkanStartupResult(
          "RayFusion framebuffer / vkCreateFramebuffer",
          vkCreateFramebuffer(vkDevice, &framebufferInfo, nullptr,
                              &m_interactiveViewport.framebuffer)) !=
      VK_SUCCESS) {
    destroyInteractiveViewportResourcesImpl(true);
    return false;
  }

  // ★ LDR framebuffer'i her iki LDR render pass varyantiyla da kullanilir:
  //   framebuffer/render-pass eslesmesi UYUMLULUK ister, esitlik degil, ve
  //   load/store op'lari uyumlulugun disindadir.
  {
    // ★ SIRA render pass'in attachment DIZISIYLE ayni olmali: 0 renk,
    //   1 derinlik, 2 G-buffer. Subpass referanslari renk olarak 0 ve 2'yi
    //   gosteriyor; buradaki sirayi degistirmek derinligi renk eklentisi
    //   yapar ve belirtisi bir sizinti degil, dogrudan validation hatasidir.
    VkImageView hdrAttachments[5] = {
        m_interactiveViewport.hdrColorImage.view,
        m_interactiveViewport.depthImage.view,
        m_interactiveViewport.reflectionNormalImage.view,
        m_interactiveViewport.reflectionSpecularImage.view,
        m_interactiveViewport.objectPreviousClipImage.view};
    VkFramebufferCreateInfo hdrFBI = framebufferInfo;
    hdrFBI.renderPass = m_interactiveViewport.hdrRenderPass;
    hdrFBI.attachmentCount = 5;
    hdrFBI.pAttachments = hdrAttachments;
    if (Backend::vulkanStartupResult(
            "RayFusion framebuffer / vkCreateFramebuffer",
            vkCreateFramebuffer(vkDevice, &hdrFBI, nullptr,
                                &m_interactiveViewport.hdrFramebuffer)) !=
        VK_SUCCESS) {
      destroyInteractiveViewportResourcesImpl(true);
      return false;
    }
  }
  if (!updateRasterPostDescriptors()) {
    recordVulkanStartupFailure("updateRasterPostDescriptors returned false");
    destroyInteractiveViewportResourcesImpl(true);
    return false;
  }

#ifndef RT_PLAYER
  // Selection outline targets share the viewport size; failure here only
  // disables the outline (the main viewport stays functional).
  if (m_interactiveViewport.selectionMaskRenderPass != VK_NULL_HANDLE &&
      m_interactiveViewport.selectionCompositeRenderPass != VK_NULL_HANDLE) {
    m_interactiveViewport.selectionMaskImage = m_device->createImage2D(
        (uint32_t)width, (uint32_t)height, VK_FORMAT_R8G8_UNORM,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT);
    if (m_interactiveViewport.selectionMaskImage.image) {
      VkImageView maskAttachments[2] = {
          m_interactiveViewport.selectionMaskImage.view,
          m_interactiveViewport.depthImage.view};
      VkFramebufferCreateInfo maskFBI{};
      maskFBI.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
      maskFBI.renderPass = m_interactiveViewport.selectionMaskRenderPass;
      maskFBI.attachmentCount = 2;
      maskFBI.pAttachments = maskAttachments;
      maskFBI.width = (uint32_t)width;
      maskFBI.height = (uint32_t)height;
      maskFBI.layers = 1;
      vkCreateFramebuffer(vkDevice, &maskFBI, nullptr,
                          &m_interactiveViewport.selectionMaskFramebuffer);

      VkFramebufferCreateInfo compFBI{};
      compFBI.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
      compFBI.renderPass = m_interactiveViewport.selectionCompositeRenderPass;
      compFBI.attachmentCount = 1;
      compFBI.pAttachments = &m_interactiveViewport.colorImage.view;
      compFBI.width = (uint32_t)width;
      compFBI.height = (uint32_t)height;
      compFBI.layers = 1;
      vkCreateFramebuffer(vkDevice, &compFBI, nullptr,
                          &m_interactiveViewport.selectionCompositeFramebuffer);

      // (Re)point the composite descriptor at the fresh mask image.
      if (m_interactiveViewport.selectionCompositeDescSet != VK_NULL_HANDLE &&
          m_interactiveViewport.selectionMaskSampler != VK_NULL_HANDLE) {
        VkDescriptorImageInfo di{};
        di.sampler = m_interactiveViewport.selectionMaskSampler;
        di.imageView = m_interactiveViewport.selectionMaskImage.view;
        di.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet wds{};
        wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds.dstSet = m_interactiveViewport.selectionCompositeDescSet;
        wds.dstBinding = 0;
        wds.descriptorCount = 1;
        wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        wds.pImageInfo = &di;
        vkUpdateDescriptorSets(vkDevice, 1, &wds, 0, nullptr);
      }
    }
  }

#endif

  // Optional quality path. Failure leaves the combined single-pass preview
  // intact; never bind an incomplete snapshot descriptor set.
  ensureMaterialPreviewTransmissionResources((uint32_t)width, (uint32_t)height);
#ifndef RT_PLAYER
  ensureMaterialPreviewSdfSurfaceResources(shaderDir);
  ensureMaterialPreviewVolumeResources(shaderDir);
#endif

  m_interactiveViewport.width = width;
  m_interactiveViewport.height = height;
  //  SCENE_LOG_INFO("[MP-init] step=done");
  return true;
}

bool VulkanViewportBackend::needsViewportRender() const {
    return VulkanBackendAdapter::needsViewportRender() ||
           (m_viewportMode != ViewportMode::Rendered && m_rasterGpuCullActive &&
            !m_foliageWindGroupIds.empty() &&
            FoliageWindSystem::isRasterGpuWindEnabled() &&
            FoliageWindSystem::currentWindTime() != m_rasterPrevWindTime) ||
           CloudSceneBuild::ready(m_device.get());
}

void VulkanViewportBackend::renderInteractiveViewportImpl(void *s, int width,
                                                          int height, void *fb,
                                                          void *tex) {
  if (CloudSceneBuild::publish(m_device.get())) {
      m_interactiveViewport.dirty = true;
  }
  if (serviceAcousticGpuRasterIdle())
    return;
  // Project raster quality (load, project.new, new backend): applied here, on
  // the render thread, through the same setters the API uses.
  const uint64_t qualityRevision =
      RayFusion::rasterQualityStore().revision.load();
  if (qualityRevision != m_rasterQualityRevision) {
    m_rasterQualityRevision = qualityRevision;
    const auto quality = RayFusion::effectiveRasterQuality();
    std::string error; // unsupported features stay off; the store keeps them
    setRtShadow(quality.rtShadow);
    setReflection(quality.reflection, error);
    setScreenGi(quality.screenGi, error);
    setRayFusionProbeBounce(quality.probeBounce);
    // Probe grid / follow-camera are applied by the probe service, which owns
    // that state (MaterialPreviewProbeField.cpp).
  }
  const auto frameStart = std::chrono::steady_clock::now();
  m_interactiveViewport.initialized = true;
  const ViewportMode requestedMode = m_viewportMode;

  if (!m_loggedInteractiveViewportFallback) {
    const char *mode_name = "Interactive";
    switch (requestedMode) {
    case ViewportMode::Solid:
      mode_name = "Solid";
      break;
    case ViewportMode::MaterialPreview:
      mode_name = "MaterialPreview";
      break;
    case ViewportMode::Matcap:
      mode_name = "Matcap";
      break;
    case ViewportMode::Rendered:
      mode_name = "Rendered";
      break;
    }
    SCENE_LOG_INFO(
        std::string("[Vulkan] Interactive viewport mode selected: '") +
        mode_name + "'.");
    m_loggedInteractiveViewportFallback = true;
  }

#ifdef RT_PLAYER
  const std::string shaderDir = resolveRayFusionShaderDirectory();
#else
  auto resolveShaderDir = [&]() -> std::string {
    constexpr const char *shaderMarker = "/solid.spv";
    std::string shaderDir = "shaders";
    if (!std::filesystem::exists(shaderDir + shaderMarker))
      shaderDir = "source/shaders";
    if (!std::filesystem::exists(shaderDir + shaderMarker))
      shaderDir = "../shaders";
    if (!std::filesystem::exists(shaderDir + shaderMarker)) {
      shaderDir = std::filesystem::current_path().string() + "/shaders";
    }
    return shaderDir;
  };
  const std::string shaderDir = resolveShaderDir();
#endif

#ifndef RT_PLAYER
  const bool rasterModeRequested =
      (requestedMode == ViewportMode::Solid ||
       requestedMode == ViewportMode::Matcap ||
       requestedMode == ViewportMode::MaterialPreview);
#else
  if (requestedMode != ViewportMode::MaterialPreview) {
    throw std::runtime_error("[Player] RayFusion MaterialPreview is required");
  }
#endif
#if defined(__ANDROID__) && defined(RT_PLAYER)
  VulkanStartupDiagnostics startup(m_device ? m_device->getPhysicalDevice()
                                            : VK_NULL_HANDLE);
#endif
  syncRasterTemporalSettings();
  if (g_vulkan_device_lost) return;
  const bool resourcesEnsured = [&] {
      RTPERF_FRAME_SCOPE("viewport.resource_setup");
      return ensureInteractiveViewportResourcesImpl(shaderDir, width, height);
  }();

#ifdef RT_PLAYER
  if (!resourcesEnsured) {
    if (g_vulkan_device_lost)
      return;
#ifdef __ANDROID__
    throw std::runtime_error(startup.message(
        "VulkanViewportBackend::ensureInteractiveViewportResourcesImpl "
        "returned false"));
#else
    throw std::runtime_error("[Player] RayFusion viewport target setup failed");
#endif
  }
  if (m_interactiveViewport.materialPreviewPipeline == VK_NULL_HANDLE ||
      m_interactiveViewport.materialPreviewDescSet == VK_NULL_HANDLE) {
#ifdef __ANDROID__
    throw std::runtime_error(startup.message(
        "RayFusion material pipeline or descriptor set is unavailable"));
#else
    throw std::runtime_error("[Player] RayFusion material pipeline or "
                             "descriptor set is unavailable");
#endif
  }
  if (m_interactiveViewport.postPipeline == VK_NULL_HANDLE ||
      m_interactiveViewport.hdrFramebuffer == VK_NULL_HANDLE) {
#ifdef __ANDROID__
    throw std::runtime_error(startup.message(
        "RayFusion post pipeline or HDR target is unavailable"));
#else
    throw std::runtime_error(
        "[Player] RayFusion post pipeline or HDR target is unavailable");
#endif
  }
  if (!m_interactiveViewport.materialPreviewFrameUniform.buffer) {
#ifdef __ANDROID__
    throw std::runtime_error(
        startup.message("RayFusion frame uniform buffer is unavailable"));
#else
    throw std::runtime_error(
        "[Player] RayFusion frame uniform buffer is unavailable");
#endif
  }
  if (!m_externalMaterialBuffer && !m_device->m_materialBuffer.buffer) {
#ifdef __ANDROID__
    throw std::runtime_error(
        startup.message("RayFusion material buffer is unavailable"));
#else
    throw std::runtime_error(
        "[Player] RayFusion material buffer is unavailable");
#endif
  }
#else
  if (!rasterModeRequested || !m_device || !m_device->supportsGraphicsQueue() ||
      !resourcesEnsured) {
    m_viewportMode = ViewportMode::Rendered;
    renderProgressive(s, nullptr, nullptr, width, height, fb, tex);
    m_viewportMode = requestedMode;
    return;
  }
#endif

  // ★★★★ TRIPWIRE + ONARIM: material preview descriptor set'i, kendisinden
  //   SONRA kosmus bir doku purge'unu hayatta gecirmis olabilir. O purge
  //   (`purgeUploadedTextureCacheLocked`) m_uploadedImages'teki butun
  //   VkImage'lari yok ediyor ama binding 1'i yeniden yazmiyor; boyle bir
  //   set'e karsi cizilen ilk material karesi olu VkImageView ornekler ve
  //   gonderimde VK_ERROR_DEVICE_LOST uretir.
  //
  //   Bu blok tam olarak o durumu ADIYLA raporlar. Sessiz kalirsa, proje
  //   acilisindaki device-lost'un sebebi bu DEGILDIR ve o sinif elenmistir.
  //   Bkz. docs/dev/BUG_VIEWPORT_DEVICE_LOST_ON_PROJECT_OPEN.md
  if (requestedMode == ViewportMode::MaterialPreview &&
      m_interactiveViewport.materialPreviewDescSet != VK_NULL_HANDLE &&
      m_interactiveViewport.materialPreviewDescSetTextureGeneration != 0 &&
      m_interactiveViewport.materialPreviewDescSetTextureGeneration !=
          m_textureCacheGeneration) {
    ++m_staleMaterialPreviewDescSetEvents;
    if (!m_loggedStaleMaterialPreviewDescSet) {
      m_loggedStaleMaterialPreviewDescSet = true;
      SCENE_LOG_ERROR(
          "[Viewport] STALE material-preview descriptor set: binding 1 was "
          "written at "
          "texture generation " +
          std::to_string(
              m_interactiveViewport.materialPreviewDescSetTextureGeneration) +
          " but the texture cache is now at generation " +
          std::to_string(m_textureCacheGeneration) +
          ". A texture purge destroyed those images without tearing the set "
          "down; "
          "rebuilding it before drawing. This is the device-lost root cause if "
          "it "
          "appears just before a project-open crash.");
    }
    drainInteractiveViewportInFlight("stale_descset");
    m_device->waitIdle();
    destroyInteractiveViewportResourcesImpl(false);
    m_interactiveViewport = {};
    m_interactiveViewport.dirty = true;
    // Kare atlanir; sonraki ensure set'i GUNCEL kusakla yeniden kurar.
    return;
  }

  std::vector<uint32_t> *framebuffer = static_cast<std::vector<uint32_t> *>(fb);
  if (!framebuffer) {
    m_interactiveViewport.dirty = true;
    return;
  }
  const size_t pixelCount =
      static_cast<size_t>(width) * static_cast<size_t>(height);
  if (framebuffer->size() != pixelCount) {
    framebuffer->resize(pixelCount);
    m_hasRasterPresentedFrame = false;
  }

  ++m_rasterFrameSequence;
  collectRetiredSpawns(false);
  Fauna::Render::collectModels(m_device->getDevice(), m_device->getComputeQueue(),
                               m_device->getComputeQueueFamily(), false);
  if (m_rasterFrameRingUnavailable &&
      m_rasterFrameSequence >= m_rasterFrameRingRetryFrame) {
    m_rasterFrameRingUnavailable = false;
  }
  auto scheduleFrameRingRetry = [&](std::uint64_t baseDelayFrames) {
    ++m_rasterFrameRingFailureCount;
    const std::uint32_t shift =
        (std::min)(m_rasterFrameRingFailureCount - 1u, 5u);
    const std::uint64_t delay =
        (std::min)(baseDelayFrames << shift, std::uint64_t(240));
    m_rasterFrameRingRetryFrame = m_rasterFrameSequence + delay;
    m_rasterFrameRingUnavailable = true;
  };

  if (!m_rasterFrameRing && !m_rasterFrameRingUnavailable) {
    m_rasterFrameRing = std::make_unique<RasterViewportFrameRing>();
  }
  bool frameRingReady =
      m_rasterFrameRing &&
      m_rasterFrameRing->ensure(*m_device, static_cast<uint32_t>(width),
                                static_cast<uint32_t>(height));
  if (m_rasterFrameRing && !frameRingReady && !m_rasterFrameRingUnavailable) {
    m_rasterFrameRing.reset();
    scheduleFrameRingRetry(30);
    SCENE_LOG_WARN(
        "[Viewport] Persistent raster frame slots unavailable; falling back "
        "temporarily to synchronous readback; async recovery is scheduled. "
        "viewport.frame_telemetry will report async_present=false meanwhile.");
  }

  // ★★★ "Bu KAREDE hic yeni piksel tuketebildik mi" — stale sayacinin olcmesi
  //   gereken sey budur. Bkz. asagidaki noteStalePresent cagrisi.
  bool consumedAnyFrameThisPass = false;
  const bool captureReadback =
#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
      !AppRuntime::PlayerSwapchainPresenter::instance().active() ||
      m_rasterSynchronousPresent;
#else
      true;
#endif

  auto consumeReadyRasterFrame = [&]() -> bool {
    if (!captureReadback || !frameRingReady || framebuffer->empty())
      return false;
    if (!m_rasterFrameRing->consumeNewestReady(framebuffer->data(),
                                               pixelCount * sizeof(uint32_t))) {
      return false;
    }
    m_hasRasterPresentedFrame = true;
    consumedAnyFrameThisPass = true;
    m_interactiveViewport.presentationPending = false;
    return true;
  };

  // ★ The one number that says whether this bridge is healthy: raster work ran
  // but no completed slot was ready, so the viewer saw pixels older than the
  // frame that was just recorded. A small constant count is normal; a count
  // that tracks frame count means the ring is permanently behind.
  auto publishRasterTelemetry = [&](bool asyncPath, double frameMs,
                                    double cpuRecordMs, double slotWaitMs,
                                    double submitMs, double imageReadbackMs,
                                    double hostReadMs, double presentMs) {
    RasterFrameTelemetry t;
    t.available = true;
    t.async_present = asyncPath;
    t.synchronous_present = m_rasterSynchronousPresent;
    t.width = static_cast<uint32_t>(width);
    t.height = static_cast<uint32_t>(height);
    t.frame_ms = frameMs;
    t.cpu_record_ms = cpuRecordMs;
    t.slot_wait_ms = slotWaitMs;
    t.submit_ms = submitMs;
    t.image_readback_ms = imageReadbackMs;
    t.host_read_ms = hostReadMs;
    t.present_ms = presentMs;
    if (m_rasterFrameRing && m_rasterFrameRing->isReady()) {
      const auto &rs = m_rasterFrameRing->stats();
      t.slot_count = RasterViewportFrameRing::kSlotCount;
      t.frames_submitted = rs.framesSubmitted;
      t.frames_consumed = rs.framesConsumed;
      t.stale_presents = rs.stalePresents;
      t.slot_waits = rs.slotWaits;
      t.blocking_seeds = rs.blockingWaits;
      t.resource_drains = rs.resourceDrains;
      t.resource_drain_wait_ms = rs.totalResourceDrainWaitMs;
      t.last_frame_drain_wait_ms = rs.lastFrameResourceDrainWaitMs;
      t.last_drain_reason = rs.lastResourceDrainReason;
      t.present_latency_frames = rs.lastPresentLatencyFrames;
      m_rasterFrameRing->clearFrameDrainStats();
    }
    t.last_frame_instance_uploads = m_lastFrameInstanceUploadCount;
    t.last_frame_instance_upload_bytes =
        (m_rasterGlobalInstBuf ? m_rasterGlobalInstBuf->takeUploadBytes() : 0) +
        (m_rasterGpuCull ? m_rasterGpuCull->takeUploadBytes() : 0);
    m_lastFrameInstanceUploadCount = 0;
    {
      const RasterShadowFrameStats &ss = materialPreviewShadowStats();
      t.shadow_views_total = ss.totalViews;
      t.shadow_views_dirty = ss.dirtyViews;
      t.shadow_views_cached = ss.cachedViews;
      t.shadow_draw_calls = ss.totalDrawCalls;
      t.shadow_triangles = ss.totalTriangles;
      t.shadow_culled_lights = ss.culledLights;
      t.shadow_irrelevant_lights = ss.irrelevantLights;
    }
    // Ring kurulmamis olsa bile yayinlanir: teshis sayaci ring'e degil
    // descriptor set'e ait, ve ring cokmeden once de bayat olabilir.
    t.stale_descset_rebuilds = m_staleMaterialPreviewDescSetEvents;
    t.sphere_impostor_ready = g_sphere_impostor_ready.load();
    t.sphere_impostors_uploaded =
        m_interactiveViewport.sphereImpostorsUploaded.size();
    t.sphere_impostors_drawn = m_sphereImpostorsDrawn;
    t.device_lost = g_vulkan_device_lost;
    // Geometri olcumu ayri bir uyeden gelir: bu lambda cizim dongusunden
    // ONCE tanimlaniyor, yani oradaki yerel sayaclari yakalayamaz. Ayrica
    // temiz-sahne erken cikisinda son OLCULEN degerlerin korunmasi gerekir.
    const auto &gs = m_rasterGeometryStats;
    t.global_instance_buffer = gs.global_instance_buffer;
    t.gpu_culling = gs.gpu_culling;
    t.depth_prepass = gs.depth_prepass;
    t.total_instances = gs.total_instances;
    t.cull_mesh_count = gs.cull_mesh_count;
    t.draw_calls = gs.draw_calls;
    t.visible_triangles = gs.visible_triangles;
    t.full_triangles = gs.full_triangles;
    t.proxy_triangles = gs.proxy_triangles;
    t.full_instances = gs.full_instances;
    t.proxy_instances = gs.proxy_instances;
    t.lod_triangles = gs.lod_triangles;
    t.lod_instances = gs.lod_instances;
    t.lod_culled_instances = gs.lod_culled_instances;
    t.hiz_occlusion = gs.hiz_occlusion;
    t.occluded_instances = gs.occluded_instances;
    t.scatter_triangle_target = gs.scatter_triangle_target;
    m_rasterTelemetry = t;
  };

  // ★ Bu backend TEXTURE'A YAZMAZ, yalnizca s (original_surface) doldurur.
  //
  // Sahiplik siniri: raster viewport'un urunu original_surface'tir; ekrana
  // giden SDL_Texture'in tek sahibi Main'dir. Burada bir SDL_UpdateTexture
  // cagrisi vardi ve AYNI KARE ICINDE her zaman uzerine yaziliyordu:
  // renderProgressive donunce cagiran kosulsuz did_render_this_frame=true
  // yapiyor (Main.cpp), bu da needs_texture_update'i true yapiyor ve
  // Main.cpp asil yuklemeyi surface'ten yapiyor. Yani o yazma olu bir
  // yazmaydi -- 1080p'de kare basina 8.3 MB bedava maliyet.
  //
  // Geri eklemek isteyen icin: once Main'deki yuklemenin kaldirildigini
  // dogrula. Iki yer birden yazarsa hangisinin kazandigi kare sirasina
  // kalir ve bu ekran goruntusunde DOGRU gorunur.
  auto presentCachedRasterFrame = [&]() {
    if (!captureReadback || !m_hasRasterPresentedFrame || framebuffer->empty())
      return;
    if (s) {
      SDL_Surface *outSurf = static_cast<SDL_Surface *>(s);
      if (outSurf->pixels && outSurf->w == width && outSurf->h == height) {
        std::memcpy(outSurf->pixels, framebuffer->data(),
                    pixelCount * sizeof(uint32_t));
      }
    }
  };

  // Pump a completed prior slot before deciding whether this frame needs new
  // raster work. A static scene may have one last GPU submission pending even
  // though its dirty flag is already clear.
  //
  // ★★★★ BU cagri gercek okumayi yapiyor (invalidate + 1680x945x4 = 6.35 MB
  //   memcpy), ve OLCULMUYORDU. `host_read_ms` yalnizca gonderimden SONRAKI
  //   firsatci tuketimi sarmaliyordu -- o da esasen hicbir zaman basarmadigi
  //   icin sayi surekli 0.00 okunuyordu. Yani "readback bedava" izlenimi bir
  //   olcum degil, olcu aletinin YANLIS YERE bakmasiydi. Bu, ayni oturumda
  //   bulunan dorduncu ayni aile arizasi (stale_presents / slot_waits /
  //   resource_drains). Sunum mimarisi hakkinda karar bu sayiya dayanacagi
  //   icin once sayinin dogru yeri olcmesi gerekiyor.
  double topOfPassConsumeMs = 0.0;
  {
    const auto consumeStart = std::chrono::steady_clock::now();
    consumeReadyRasterFrame();
    const auto consumeEnd = std::chrono::steady_clock::now();
    topOfPassConsumeMs =
        std::chrono::duration<double, std::milli>(consumeEnd - consumeStart)
            .count();
  }

  auto hashCamera = [](const CameraParams &c) -> uint64_t {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](float v) {
      uint32_t bits;
      std::memcpy(&bits, &v, 4);
      h ^= bits;
      h *= 1099511628211ull;
    };
    mix(c.origin.x);
    mix(c.origin.y);
    mix(c.origin.z);
    mix(c.lookAt.x);
    mix(c.lookAt.y);
    mix(c.lookAt.z);
    mix(c.up.x);
    mix(c.up.y);
    mix(c.up.z);
    mix(c.fov);
    mix(c.orthographic ? 1.0f : 0.0f);
    mix(c.orthoHeight);
    mix((float)c.gridPlane);
    return h;
  };
  uint64_t camHash = hashCamera(m_camera);
  {
    // Viewport-only render settings join the change hash so UI/API edits
    // invalidate the cached frame even when the camera stays still.
    auto mixGrid = [&](float v) {
      uint32_t bits;
      std::memcpy(&bits, &v, 4);
      camHash ^= bits;
      camHash *= 1099511628211ull;
    };
    mixGrid(::render_settings.grid_fade_distance);
    mixGrid(::render_settings.grid_opacity);
    mixGrid(
        static_cast<float>(CharacterStudio::lighting(::render_settings.material_preview_lighting_preset)));

    // ★★★★ Goruntuleme donusumu de bu hash'e GIRMEK ZORUNDA. Girmedigi
    //   surece `post.set_exposure`, tone_mapping, ISO/enstantane/diyafram
    //   -- hicbiri onbelleklenmis kareyi gecersiz kilmiyordu: sahne temiz
    //   sayilip ESKI pikseller yeniden sunuluyordu.
    //
    //   ★★★ Panelde fark edilmiyordu cunku kullanici kadrani surerken
    //   fare hareketi zaten her kare yeniden ciziyor. YALNIZCA script
    //   yolunda goruluyor, ve orada da "ayar ise yaramiyor" gibi degil
    //   "ayar bazen isliyor" gibi gorunuyor -- teshis edilmesi en zor
    //   belirti. 2026-09-03'te bir pozlama olcumu bunun uzerine dustu:
    //   ISO 100->1600 yapildi ve olculen ortalama BIREBIR ayni kaldi.
    //
    //   Bu alanlar shader'lara zaten g_display_post uzerinden gidiyor;
    //   burada da okunmalari, "urettigin degeri TUKETICI gorecek mi"
    //   sorusunun cevabidir.
    mixGrid(g_display_post.exposure);
    mixGrid(g_display_post.gamma);
    mixGrid(g_display_post.saturation);
    mixGrid(g_display_post.color_temperature);
    mixGrid(g_display_post.vignette_strength);
    mixGrid(static_cast<float>(g_display_post.tone_mapping));
    mixGrid(static_cast<float>(g_display_post.vignette_enabled));
    mixGrid(g_display_post.camera_exposure);
  }
  // ★★★★★ TAA yakinsamasi ayri bir KAPI, `dirty` DEGIL. Yakinsamak icin kare
  //   isterken `dirty`yi kurmak, "sahnede bir sey degisti" ile "daha ornek
  //   lazim"i ayni bayraga katlardi -- ve birikimi sifirlama kurali
  //   (dirty => sifirla) kendi istedigi kareyi sifirlayarak sonsuza kadar
  //   yakinsamayan bir dongu kurardi.
  float fsrJitter[2]{};
  const bool useRasterFsr = prepareRasterFsr(shaderDir, fsrJitter);
  // Scene extent: the render-size region the HDR scene, G-buffer, depth and
  // motion are drawn into. Equal to the display extent unless reduced-scale
  // raster FSR is active (RasterFsr.cpp documents the contract). Everything
  // after FSR (post, LDR overlays, composite, readback) stays at display size.
  const uint32_t sceneWidth =
      useRasterFsr ? m_rasterFsr.renderWidth(static_cast<uint32_t>(width))
                   : static_cast<uint32_t>(width);
  const uint32_t sceneHeight =
      useRasterFsr ? m_rasterFsr.renderHeight(static_cast<uint32_t>(height))
                   : static_cast<uint32_t>(height);
  auto vfxFrame = TransientVfxRaster::prepare(
      this, rasterHdrPassAvailable() ? m_interactiveViewport.hdrColorImage.view
                                    : m_interactiveViewport.colorImage.view,
      {sceneWidth, sceneHeight}, [this]() { drainInteractiveViewportInFlight("vfx_prepare"); },
      m_interactiveViewport.dirty);
  // The water clock is advanced by the app loop; the viewport only redraws
  // when the wave buffer is stale (or a wave probe waits for retired frames).
  const bool waterWantsMoreFrames = Water::WaterVulkanRenderer::global().wantsFrame();
  const bool taaWantsMoreFrames =
      rasterTaaPending() || !vfxFrame.empty() || waterWantsMoreFrames ||
      Fauna::Render::wantsFrame();
  // A new wind pose needs a draw, not a camera cut or a TAA history reset.
  if (!m_interactiveViewport.dirty && !taaWantsMoreFrames &&
      (m_foliageWindGroupIds.empty() || !FoliageWindSystem::isRasterGpuWindEnabled() ||
       FoliageWindSystem::currentWindTime() == m_rasterPrevWindTime) &&
      !rayFusionProbeUpdatesPending() && camHash == m_lastCameraHash &&
      m_interactiveViewport.width == width &&
      m_interactiveViewport.height == height && m_hasRasterPresentedFrame) {
    // ★ m_hasRasterPresentedFrame is part of the condition on purpose. The
    // clean-scene path re-publishes CACHED pixels; taking it before any
    // frame has ever landed would leave the viewport showing whatever the
    // framebuffer vector happened to contain, with no dirty flag left to
    // ever correct it.
    const auto presentStart = std::chrono::steady_clock::now();
    presentCachedRasterFrame();
    const auto presentEnd = std::chrono::steady_clock::now();
    publishRasterTelemetry(
        frameRingReady,
        std::chrono::duration<double, std::milli>(presentEnd - frameStart)
            .count(),
        0.0, 0.0, 0.0, 0.0, 0.0,
        std::chrono::duration<double, std::milli>(presentEnd - presentStart)
            .count());
    return;
  }
  // ★★★ Birikim, GORUNTUYU DEGISTIREN her seyde sifirlanir. Kamera hash'i
  //   ve `dirty` birlikte "onceki kare artik gecerli bir tahmin degil"i
  //   tanimlar; biri atlanirsa belirti hayalettir (eski goruntu yeni sahnenin
  //   uzerinde erir) ve kimse bunu "birikim sifirlanmadi" diye okumaz.
  if (m_interactiveViewport.dirty || camHash != m_lastCameraHash) {
    m_taaFrameIndex = 0;
    m_rasterFsrSamples = 0;
  }
  m_lastCameraHash = camHash;
  m_interactiveViewport.dirty = false;
  // Bu noktadan sonra kare KESIN ciziliyor (erken cikislar yukarida). Sayac
  // burada artiyor ki "cizilen kare" ile birebir ayni sayiyi saysin.
  ++m_rasterFrameCounter;

#ifndef RT_PLAYER
  struct SolidPushConstants {
    float viewProj[16];
    float view[16];
    int useMatcap;
    float overrideR, overrideG, overrideB;
    // Grid distance fade (world units, around fadeCenter). fadeEnd <= fadeStart
    // disables.
    float fadeCenterX, fadeCenterY, fadeCenterZ;
    float fadeStart, fadeEnd;
    float overrideA; // base opacity for flat-color draws (grid)
  };
#endif

  auto matrixToGL = [](const Matrix4x4 &mat, float out[16]) {
    Matrix4x4 t = mat.transpose();
    int k = 0;
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        out[k++] = t.m[r][c];
      }
    }
  };

  auto makeViewMatrix = [](const Vec3 &eye, const Vec3 &center,
                           const Vec3 &up) {
    Vec3 f = (center - eye).normalize();
    Vec3 sAxis = Vec3::cross(f, up).normalize();
    if (sAxis.length() < 0.0001f)
      sAxis = Vec3(1.0f, 0.0f, 0.0f);
    Vec3 uAxis = Vec3::cross(sAxis, f);
    return Matrix4x4(sAxis.x, sAxis.y, sAxis.z, -Vec3::dot(sAxis, eye), uAxis.x,
                     uAxis.y, uAxis.z, -Vec3::dot(uAxis, eye), -f.x, -f.y, -f.z,
                     Vec3::dot(f, eye), 0.0f, 0.0f, 0.0f, 1.0f);
  };

  auto makePerspectiveMatrix = [&](float fovDeg, float aspect, float zNear,
                                   float zFar) {
    const float f = 1.0f / std::tan(fovDeg * 0.5f * 3.14159265358979f / 180.0f);
    Matrix4x4 proj = Matrix4x4::zero();
    proj.m[0][0] = f / aspect;
    proj.m[1][1] = -f;
    proj.m[2][2] = zFar / (zNear - zFar);
    proj.m[2][3] = (zFar * zNear) / (zNear - zFar);
    proj.m[3][2] = -1.0f;
    return proj;
  };

  auto makeOrthoMatrix = [&](float orthoHeight, float aspect, float zNear,
                             float zFar) {
    const float h = (orthoHeight > 1e-4f) ? orthoHeight : 10.0f;
    const float w = h * aspect;
    Matrix4x4 proj = Matrix4x4::zero();
    proj.m[0][0] = 2.0f / w;
    proj.m[1][1] = -2.0f / h; // Y-flip, matching the perspective convention
    proj.m[2][2] =
        1.0f / (zNear - zFar); // maps z_eye[-near,-far] -> NDC z[0,1]
    proj.m[2][3] = zNear / (zNear - zFar);
    proj.m[3][3] = 1.0f;
    return proj;
  };

  Matrix4x4 view =
      makeViewMatrix(m_camera.origin, m_camera.lookAt, m_camera.up);
  const float aspect = (height > 0) ? ((float)width / (float)height) : 1.0f;
  Matrix4x4 proj =
      m_camera.orthographic
          ? makeOrthoMatrix(m_camera.orthoHeight, aspect, 0.01f, 1000000.0f)
          : makePerspectiveMatrix(m_camera.fov > 1.0f ? m_camera.fov : 60.0f,
                                  aspect, 0.01f, 1000000.0f);
  // ── TAA çift-hassasiyet kamera yakalama (jitter öncesi) ─────────────────
  // ★ Jitter'dan ONCE kaydedilmeli: jitter proj'u degistirir ve analitik
  //   invers hesaplamasini bozar. Bu algilama sadece 2 matris kopyasi;
  //   TAA kapali olsa bile maliyet ihmal edilebilir.
  for (int _r = 0; _r < 4; ++_r)
    for (int _c = 0; _c < 4; ++_c) {
      m_taaCurViewD[_r][_c] = static_cast<double>(view.m[_r][_c]);
      m_taaCurProjD[_r][_c] = static_cast<double>(proj.m[_r][_c]);
    }
  // ── TAA jitter'i ────────────────────────────────────────────────────────
  // ★★★★★ Jitter PROJEKSIYONA girer, kameraya DEGIL. Kamerayi oynatmak
  //   goruntuyu ayni miktarda kaydirirdi ama sahnedeki her sey de kayardi;
  //   istedigimiz, AYNI sahnenin piksel icinde farkli bir NOKTADAN
  //   orneklenmesi. Alt-piksel ofset clip uzayinda w ile orantili eklenir
  //   (m[0][2], m[1][2]) -- boylece perspektif bolmesinden sonra mesafeden
  //   BAGIMSIZ, sabit bir NDC kaymasi olur.
  // ★★★ Yeniden izdusum JITTERSIZ matrisle yapilir. Jitterli matrisle
  //   yapmak gecmis kareyi kendi jitter'i kadar yanlis hizalar ve sonuc
  //   "TAA bulaniklastiriyor" diye okunur -- yani yumusakligin sebebi yanlis
  //   anlasilir.
  const Matrix4x4 viewProjUnjittered = proj * view;
  // ★★★★ GPU SECIMI bu matrisi kullanir, cizimin JITTERLI olanini degil.
  //   Jitter alt-piksellik ve her karede degisir; secim isini ona baglamak
  //   ayni tiki farkli karelerde farkli piksele dusururdu. Kullanici zaten
  //   TAA ile cozulmus -- yani jitter'i ortalanmis -- goruntuye tikliyor.
  // ★★★ Yeniden hesaplamak yerine KARENIN kendi matrisi saklaniyor: ikinci
  //   bir hesap, kameranin bir sonraki karede kimildamasi hâlinde secimi
  //   cizilenden ayirirdi ve belirti "bazen kayiyor" olurdu.
  m_rasterPickViewProj = viewProjUnjittered;
  m_rasterPickHasViewProj = true;
  const Matrix4x4 projUnjittered = proj;
  if (useRasterFsr) {
    // FSR jitter is in RENDER pixels: the scene viewport is sceneWidth x
    // sceneHeight, so one render pixel spans 2/sceneWidth in NDC.
    proj.m[0][2] += fsrJitter[0] * 2.0f / static_cast<float>(sceneWidth);
    proj.m[1][2] += fsrJitter[1] * 2.0f / static_cast<float>(sceneHeight);
  } else if (m_taaEnabled &&
             m_interactiveViewport.taaPipeline != VK_NULL_HANDLE && width > 0 &&
             height > 0) {
    // Halton(2,3): dusuk tutarsizlikli, piksel icinde duzgun yayilir ve
    // TEKRARLANABILIR -- ayni kare indeksi ayni ofseti verir, yani bir
    // olcum iki kez yapilabilir. Rastgele bir ofset bunu goturuyordu.
    auto halton = [](uint32_t i, uint32_t base) {
      float f = 1.0f, r = 0.0f;
      while (i > 0u) {
        f /= float(base);
        r += f * float(i % base);
        i /= base;
      }
      return r;
    };
    // Advance Halton(2,3) phase on every rendered frame so continuous TAA
    // keeps visiting all 16 sub-pixel offsets during camera/scene motion
    // and Player gameplay (not only when idle accumulation increments).
    const uint32_t idx =
        (static_cast<uint32_t>(m_rasterFrameCounter) % 16u) + 1u;
    proj.m[0][2] += (halton(idx, 2u) - 0.5f) * 2.0f / static_cast<float>(width);
    proj.m[1][2] +=
        (halton(idx, 3u) - 0.5f) * 2.0f / static_cast<float>(height);
  }
  Matrix4x4 viewProj = proj * view;

  const float fovDeg = m_camera.fov > 1.0f ? m_camera.fov : 60.0f;
  const float tanHalfFov = std::tan(fovDeg * 0.5f * 3.14159265358979f / 180.0f);
  m_rasterCullCameraPosition = m_camera.origin;
  m_rasterCullFocalLengthPixels =
      (height > 0 && tanHalfFov > 1e-4f)
          ? ((0.5f * static_cast<float>(height)) / tanHalfFov)
          : 0.0f;
  m_rasterMinChunkScreenRadiusPixels = 3.0f;
  {
    double rasterQualityScale = 1.0;
    double baseBudgetMillions = 72.0;
    uint64_t minBudget = 24ull * 1000ull * 1000ull;
    uint64_t maxBudget = 96ull * 1000ull * 1000ull;
    bool allowAdaptiveRasterBudget = false;
    if (m_viewportMode == ViewportMode::Solid ||
        m_viewportMode == ViewportMode::Matcap) {
      switch (::render_settings.raster_viewport_quality_preset) {
      case ::RasterViewportQualityPreset::Performance:
        rasterQualityScale = 0.58;
        break;
      case ::RasterViewportQualityPreset::Balanced:
        rasterQualityScale = 0.78;
        break;
      case ::RasterViewportQualityPreset::Quality:
        rasterQualityScale = 1.0;
        break;
      case ::RasterViewportQualityPreset::Full:
        // ★ Hedef burada zaten ANLAMSIZ: Full modda LOD ayrimi hic
        //   kurulmaz (bkz. rebuildRasterCullBindings), yani hicbir
        //   instance proxy'ye dusmez. Yine de tavana cekiyoruz ki
        //   telemetride okunan hedef, uygulanan davranisla
        //   celismesin -- "hedef 20M ama 4 milyar ucgen cizildi"
        //   diye bir satir okuyan ajan hata arar.
        rasterQualityScale = 1.0;
        minBudget = maxBudget;
        break;
      case ::RasterViewportQualityPreset::Auto:
      default:
        allowAdaptiveRasterBudget = true;
        break;
      }
    } else if (m_viewportMode == ViewportMode::MaterialPreview) {
      baseBudgetMillions = 36.0;
      minBudget = 8ull * 1000ull * 1000ull;
      maxBudget = 48ull * 1000ull * 1000ull;
      switch (::render_settings.raster_viewport_quality_preset) {
      case ::RasterViewportQualityPreset::Performance:
        rasterQualityScale = 0.45;
        break;
      case ::RasterViewportQualityPreset::Balanced:
        rasterQualityScale = 0.65;
        break;
      case ::RasterViewportQualityPreset::Quality:
        rasterQualityScale = 1.0;
        break;
      case ::RasterViewportQualityPreset::Full:
        rasterQualityScale = 1.0;
        minBudget = maxBudget;
        break;
      case ::RasterViewportQualityPreset::Auto:
      default:
        rasterQualityScale = 0.72;
        allowAdaptiveRasterBudget = true;
        break;
      }
    }
    const double pixelCount = (std::max)(1.0, static_cast<double>(width) *
                                                  static_cast<double>(height));
    const double referencePixels = 1920.0 * 1080.0;
    const double resolutionScale = std::sqrt(referencePixels / pixelCount);
    const double feedbackScale =
        allowAdaptiveRasterBudget
            ? (std::clamp)(static_cast<double>(m_rasterScatterTargetScale),
                           0.35, 1.0)
            : 1.0;
    const uint64_t adaptiveBudget = static_cast<uint64_t>(
        baseBudgetMillions * 1000.0 * 1000.0 * resolutionScale *
        rasterQualityScale * feedbackScale);
    if (!m_rasterScatterPaintActive) {
      m_rasterScatterTriangleTarget =
          std::clamp<uint64_t>(adaptiveBudget, minBudget, maxBudget);
      if (!allowAdaptiveRasterBudget) {
        m_rasterScatterTargetScale = 1.0f;
      }
    }
  }

  // ── Frustum culling ─────────────────────────────────────────────────────
  // ★★★ UNJITTERED: the TAA/FSR jitter changes viewProj every frame, and the
  //   frustum hash feeds m_rasterFrustumRevision, which camera-culled scatter
  //   casters put into every shadow tile signature -- so with TAA on, a still
  //   camera redrew every such tile every frame. Culling is conservative by
  //   far more than the sub-pixel jitter.
  extractFrustumPlanes(viewProjUnjittered);

  // ★★★ Global instance buffer yolunda CPU culling'i ve scatter proxy'sini
  //     uploadVisibleRasterInstances ERKEN DONEREK atliyor. Yani o yol acikken
  //     GPU culling kurulmazsa sahne culling'siz ve proxy'siz cizilir: her
  //     mesh'in BUTUN instance'lari, kamera nereye bakarsa baksin. Bu yuzden
  //     asagidaki kurulum basarisiz olursa DURUM RAPORLANIR, sessizce
  //     devam edilmez.
  m_rasterGpuCullActive = false;
  if (m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf &&
      m_rasterGlobalInstBuf->isReady() && !m_rasterInstances.empty() &&
      m_rasterCullMeshCount > 0 && m_rasterCullDrawSlotCount > 0) {

    if (!m_rasterGpuCull)
      m_rasterGpuCull = std::make_unique<RasterGpuCull>();

    // ★ Kapasite YALNIZCA layout yeniden kuruldugunda degisir, ve o an
    //   ensure() eski buffer'lari yok edip yenisini kurar. Ucustaki bir kare
    //   hala eskilere bakiyor olabilir, o yuzden once bosalt. Bu kosul
    //   sayesinde drenaj kare basina degil, YALNIZCA degisim basina odenir.
    // ★★★ Preset and per-group LOD settings are baked into the bindings.
    //   The geometry-generation gate does not see either, so check what the
    //   bindings were built from (VulkanBackend_ScatterLod.cpp).
    if (!m_rasterCullBindingsDirty &&
        rasterCullBindingsSignature() != m_rasterCullBindingsSignature) {
      m_rasterCullBindingsDirty = true;
    }
    if (m_rasterCullBindingsDirty) {
      drainInteractiveViewportInFlight("cull_bindings_dirty");
    }

    const uint32_t instanceCapacity =
        static_cast<uint32_t>(m_rasterInstanceBounds.size() / 4u);
    if (m_rasterGpuCull->ensure(*m_device, shaderDir, instanceCapacity,
                                m_rasterCullOutCapacity, m_rasterCullMeshCount,
                                m_rasterCullDrawSlotCount)) {
      if (m_rasterCullBindingsDirty)
        rebuildRasterCullBindings();
      // Rebinds 30/31 only when the wind buffers changed (drains then).
      ensureFoliageWindDescriptors(false);

      float planes[24];
      for (int i = 0; i < 6; ++i) {
        planes[i * 4 + 0] = m_frustumPlanes[i].normal.x;
        planes[i * 4 + 1] = m_frustumPlanes[i].normal.y;
        planes[i * 4 + 2] = m_frustumPlanes[i].normal.z;
        planes[i * 4 + 3] = m_frustumPlanes[i].d;
      }
      const float camPos[3] = {m_camera.origin.x, m_camera.origin.y,
                               m_camera.origin.z};
      // Hedefi 32-bit'e sikistir: shader ucgen sayisini uint tutuyor ve
      // pratik tavan (48M) fazlasiyla siginiyor.
      const uint32_t target = static_cast<uint32_t>(
          (std::min)(m_rasterScatterTriangleTarget, uint64_t(0xFFFFFFFFull)));
      // Screen-size LOD metric: pixels per unit size at unit distance.
      // Orthographic views have no perspective shrink; the chain is off there.
      float lodPixelScale = 0.0f;
      if (!m_camera.orthographic && m_interactiveViewport.height > 0) {
        const float fovDeg = m_camera.fov > 1.0f ? m_camera.fov : 60.0f;
        const float tanHalf = std::tan(0.5f * fovDeg * 3.14159265f / 180.0f);
        if (tanHalf > 1e-4f)
          lodPixelScale = static_cast<float>(m_interactiveViewport.height) /
                          (2.0f * tanHalf);
      }
      m_rasterHiZActive = false;
      float prevVpGL[16]{};
      float hiZMip0W = 0.0f;
      float hiZMip0H = 0.0f;
      float hiZMaxMip = 0.0f;
      if (static_cast<const IBackend*>(this)->rasterHiZOcclusionAllowed() && !m_camera.orthographic &&
          m_rasterHiZ && m_rasterHiZ->isValid() && m_rasterHiZHasPrev &&
          m_rasterHiZPrevW == static_cast<uint32_t>(sceneWidth) &&
          m_rasterHiZPrevH == static_cast<uint32_t>(sceneHeight)) {
        matrixToGL(m_rasterHiZPrevViewProj, prevVpGL);
        hiZMip0W = static_cast<float>(m_rasterHiZ->mip0Width());
        hiZMip0H = static_cast<float>(m_rasterHiZ->mip0Height());
        hiZMaxMip = static_cast<float>(
            m_rasterHiZ->mipLevels() > 0u ? (m_rasterHiZ->mipLevels() - 1u) : 0u);
        m_rasterHiZActive = true;
      }
      float windParams[4] = {0.0f, 0.0f, 1.0f, 0.0f};
      if (FoliageWindSystem::isRasterGpuWindEnabled()) {
        const float wt = FoliageWindSystem::currentWindTime();
        const Vec3 aw = atmosphere::ambientWindMps();
        const float alen = std::sqrt(aw.x * aw.x + aw.z * aw.z);
        windParams[0] = wt;
        windParams[1] = m_rasterPrevWindTime;
        windParams[2] = alen > 1e-4f ? (aw.x / alen) : 1.0f;
        windParams[3] = alen > 1e-4f ? (aw.z / alen) : 0.0f;
        m_rasterPrevWindTime = wt;
      }
      // Effective wind of each wind group, every frame (no rebind on edits).
      updateFoliageWindGroups();
      m_rasterGpuCull->setGlobals(
          planes, camPos, target, kRasterLodMinDistanceSq,
          kRasterLodMaxDistanceSq, m_rasterCullMeshCount, kRasterLodBandWidth,
          lodPixelScale, ScatterLod::kBandWidth,
          m_rasterHiZActive, m_rasterHiZActive ? prevVpGL : nullptr,
          hiZMip0W, hiZMip0H, hiZMaxMip, windParams, rasterHdrPassAvailable());
      m_rasterGpuCullActive = true;
    } else if (!m_loggedRasterGpuCullFailure) {
      m_loggedRasterGpuCullFailure = true;
      SCENE_LOG_WARN(
          "[RasterCull] GPU culling kurulamadi; global instance buffer yolu "
          "CULLING'SIZ ve PROXY'SIZ cizecek. viewport.frame_telemetry "
          "gpu_culling=false raporlayacak.");
    }
  }

  if (!m_rasterGpuCullActive && !m_rasterInstances.empty()) {
    // Eski yol: CPU tarama (global buffer kapaliyken proxy/culling burada).
    for (auto &[key, mesh] : m_rasterMeshes) {
      uploadVisibleRasterInstances(mesh);
    }
  }

#ifndef RT_PLAYER
  if (!m_interactiveViewport.identityInstanceBuffer.buffer) {
    struct RasterInstanceGPU {
      float model[16];
    } identityGpu{};
    matrixToGL(Matrix4x4::identity(), identityGpu.model);
    identityGpu.model[3] = -1.0f;
    VulkanRT::BufferCreateInfo ici{};
    ici.size = sizeof(identityGpu);
    ici.usage =
        VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
    ici.location = VulkanRT::MemoryLocation::GPU_ONLY;
    ici.initialData = nullptr;
    m_interactiveViewport.identityInstanceBuffer = m_device->createBuffer(ici);
    if (m_interactiveViewport.identityInstanceBuffer.buffer) {
      m_device->uploadBuffer(m_interactiveViewport.identityInstanceBuffer,
                             &identityGpu, sizeof(identityGpu), 0);
    }
  }

  if (!m_interactiveViewport.identityInstanceBuffer.buffer) {
    // Buffer allocation failed (e.g. old driver / memory pressure) — skip
    // raster frame
    m_interactiveViewport.dirty = true;
    return;
  }
#endif

#ifndef RT_PLAYER
  // ── Selection outline: resolve node names → raster instances and upload
  // changed matrices BEFORE command recording starts (the shared uploader
  // drains in-flight readers only when a host write is actually needed).
  std::vector<SelectionOutlineDrawItem> selectionOutlineDraws;
  {
    const Backend::SelectionOutlineParams &sop =
        m_interactiveViewport.selectionOutlineParams;
    const bool selectionOutlineReady =
        sop.enabled && !sop.nodeNames.empty() &&
        m_interactiveViewport.selectionMaskFullPipeline != VK_NULL_HANDLE &&
        m_interactiveViewport.selectionMaskVisiblePipeline != VK_NULL_HANDLE &&
        m_interactiveViewport.selectionCompositePipeline != VK_NULL_HANDLE &&
        m_interactiveViewport.selectionMaskFramebuffer != VK_NULL_HANDLE &&
        m_interactiveViewport.selectionCompositeFramebuffer != VK_NULL_HANDLE &&
        m_interactiveViewport.selectionCompositeDescSet != VK_NULL_HANDLE;
    if (selectionOutlineReady) {
      resolveSelectionOutlineDraws(sop.nodeNames, selectionOutlineDraws);
    }
  }
#endif

  // ★★★ beginFrame'den ONCE: bu fonksiyon descriptor set'i guncelleyebilir
  //   ve mapped bir buffer'a yazabilir. Ikisi de, ucustaki bir komut tamponu
  //   onlari kullaniyorken yapilamaz; fonksiyon degisim varsa kendisi drain
  //   ediyor. Kayit basladiktan sonra cagirmak, dogrulama katmani kapaliyken
  //   sessizce bozuk kare uretirdi.
  m_interactiveViewport.materialPreviewUsesExternalMaterials =
      m_externalMaterialBuffer != VK_NULL_HANDLE;
  m_interactiveViewport.materialPreviewBoundMaterialCount =
      m_externalMaterialBuffer ? m_externalMaterialCount
                               : (m_device ? m_device->m_materialCount : 0u);
  prepareMaterialPreviewShadowFrame(true);
  updateMaterialPreviewSceneLightBindings();
#ifndef RT_PLAYER
  // Bind before beginFrame; descriptor changes drain only when handles change.
  const bool hairShadingReady=m_interactiveViewport.hairLinePipeline &&
      m_interactiveViewport.hairLineVertexCount>0 &&
      Hair::RasterShading::bind(this,*m_device,m_interactiveViewport.hairDescSet,
          m_device->m_lightBuffer.buffer,[&]{drainInteractiveViewportInFlight("hair_material");});
#endif
  updateMaterialPreviewSdfSurfaceBinding();
  updateMaterialPreviewVolumeBinding();
  // Run after light/IBL binding so RT_SPEC_FALLBACK_SKY sees whether
  // prefiltered IBL is ready on frame 0 without a follow-up rebuild.
  serviceMaterialPreviewFeatureSpec();
#include "CloudRasterBindings.inl"
  const bool lowPowerCompat = LowPowerGpuPolicy::instance().isCompatActive();
  const bool cloudsPrepared = prepareCloudRasterBindings(
      lowPowerCompat ? 0u : sceneWidth, sceneHeight);

  prefetchRtShadowTables();
  double frameRingSlotWaitMs = 0.0;
  bool usingFrameRing = frameRingReady;

  VkCommandBuffer cmd =
      usingFrameRing ? m_rasterFrameRing->beginFrame(&frameRingSlotWaitMs)
                     : VK_NULL_HANDLE;
  if (cmd == VK_NULL_HANDLE && usingFrameRing) {
    const VkResult ringFailure = m_rasterFrameRing->lastResult();
    if (ringFailure == VK_ERROR_DEVICE_LOST) {
      // Never submit a compatibility command to a lost queue. The old
      // fallback did exactly that after this warning and turned a
      // recoverable device-lost signal into a Windows TDR/driver reset.
      g_vulkan_device_lost = true;
      g_vulkan_device_lost_msg =
          "Raster frame acquisition returned VK_ERROR_DEVICE_LOST";
      VulkanRT::logVulkanDeviceFaultInfo();
      render_settings.backend_changed = true;
      // ★★ dirty YENIDEN KURULMAZ ve log BIR KEZ basilir. Eskisi ikisini de
      //   her karede yapiyordu: kaybedilmis bir cihaza kare istemek
      //   basarisiz olur, dirty'yi tekrar kurar ve ayni satiri tekrar
      //   basar -- yani ekranda gorulen "her frame de bu hata" seli
      //   arizanin kendisi degil, arizanin YENIDEN DENEME dongusuydu.
      //   Kurtarma g_vulkan_device_lost uzerinden Main'de yapiliyor.
      if (!m_loggedRasterDeviceLost) {
        m_loggedRasterDeviceLost = true;
        SCENE_LOG_ERROR(
            "[Viewport] Vulkan device lost while acquiring a raster frame; "
            "no synchronous fallback submit will be attempted. The viewport "
            "backend will be rebuilt; this message is logged once.");
      }
      presentCachedRasterFrame();
      publishRasterTelemetry(false, 0.0, 0.0, frameRingSlotWaitMs, 0.0, 0.0,
                             0.0, 0.0);
      return;
    }
    // Keep the last completed image and recreate the ring after a short
    // backoff. Starting a second, synchronous submit on a queue that just
    // rejected frame acquisition is unsafe and was the step preceding TDR.
    m_rasterFrameRing->reset();
    m_rasterFrameRing.reset();
#ifdef RT_PLAYER
    m_playerDepthCard.reset();
#endif
    scheduleFrameRingRetry(2);
    frameRingReady = false;
    SCENE_LOG_WARN(
        "[Viewport] Raster frame slot acquisition failed; the viewport is "
        "keeping the last completed frame; async recovery is scheduled.");
    m_interactiveViewport.dirty = true;
    presentCachedRasterFrame();
    publishRasterTelemetry(false, 0.0, 0.0, frameRingSlotWaitMs, 0.0, 0.0, 0.0,
                           0.0);
    return;
  } else if (cmd == VK_NULL_HANDLE) {
    cmd = m_device->beginSingleTimeCommands();
  }
  if (cmd == VK_NULL_HANDLE) {
    m_interactiveViewport.dirty = true;
    return;
  }
  // Per-slot instance matrices / cull bounds: the acquired slot's fence has
  // completed, so its copies can be refreshed from the CPU shadow without
  // waiting on the other in-flight frame.
  const uint32_t acquiredFrameSlot = usingFrameRing ? m_rasterFrameRing->activeSlot() : 0u;
  {
    if (!usingFrameRing)
      drainInteractiveViewportInFlight("sync_fallback_flush");
    if (m_rasterGlobalInstBuf && m_rasterGlobalInstBuf->isReady())
      m_rasterGlobalInstBuf->flushSlot(acquiredFrameSlot);
    if (m_rasterGpuCullActive && m_rasterGpuCull)
      m_rasterGpuCull->flushSlot(acquiredFrameSlot);
  }
  const auto cpuRecordStart = std::chrono::steady_clock::now();
#ifdef RT_PLAYER
  m_playerDepthCard.prepare(*m_device, m_interactiveViewport.renderPass,
                            shaderDir, usingFrameRing ? cmd : VK_NULL_HANDLE,
                            AppRuntime::playerVideoCardEnabled() &&
                                !rtapi::viewportCaptureEnabled());
#endif
  // ★★ Opened on the SAME instant the host record clock starts, so the stage
  //   host times sum to cpuRecordMs exactly. Started later, the stages would
  //   quietly add up to less than the frame and the gap would look like
  //   measurement error instead of unmeasured work.
  beginRasterStageTimings(cmd);

  // ── GPU culling + LOD ayrimi ────────────────────────────────────────────
  // Render pass'ten ONCE kaydedilir: compute, cizimin okuyacagi sikistirilmis
  // instance buffer'ini ve indirect komutlari uretir. record() sonundaki
  // bariyer COMPUTE -> (DRAW_INDIRECT | VERTEX_INPUT) gecisini kurar.
  if (m_rasterGpuCullActive && m_rasterGpuCull) {
    applyVisibilityFeedback();
    m_rasterGpuCull->record(
        cmd, m_rasterGlobalInstBuf->vkBuffer(), m_rasterCullMeshCount,
        m_rasterGlobalInstBuf->previousBuffer(),
        (m_rasterHiZActive && m_rasterHiZ) ? m_rasterHiZ->imageView() : nullptr,
        (m_rasterHiZActive && m_rasterHiZ) ? m_rasterHiZ->sampler() : nullptr);
  }
  if (m_meshletMegaBuffer && m_meshletMegaBuffer->stats().resident_meshlets > 0u) {
    MegaBufferCullParams mp{};
    for (int i = 0; i < 6; ++i) {
      mp.planes[i * 4 + 0] = m_frustumPlanes[i].normal.x;
      mp.planes[i * 4 + 1] = m_frustumPlanes[i].normal.y;
      mp.planes[i * 4 + 2] = m_frustumPlanes[i].normal.z;
      mp.planes[i * 4 + 3] = m_frustumPlanes[i].d;
    }
    mp.cameraPos[0] = m_camera.origin.x;
    mp.cameraPos[1] = m_camera.origin.y;
    mp.cameraPos[2] = m_camera.origin.z;
    mp.errorThresholdPx = 1.5f;
    if (!m_camera.orthographic && m_interactiveViewport.height > 0) {
      const float fovDeg = m_camera.fov > 1.0f ? m_camera.fov : 60.0f;
      const float tanHalf = std::tan(0.5f * fovDeg * 3.14159265f / 180.0f);
      if (tanHalf > 1e-4f)
        mp.lodPixelScale = static_cast<float>(m_interactiveViewport.height) / (2.0f * tanHalf);
    }
    mp.hiZEnabled = m_rasterHiZActive;
    if (m_rasterHiZActive && m_rasterHiZ) {
      matrixToGL(m_rasterHiZPrevViewProj, mp.hiZPrevViewProj);
      mp.hiZMip0Width = static_cast<float>(m_rasterHiZ->mip0Width());
      mp.hiZMip0Height = static_cast<float>(m_rasterHiZ->mip0Height());
      mp.hiZMaxMip = static_cast<float>(
          m_rasterHiZ->mipLevels() > 0u ? (m_rasterHiZ->mipLevels() - 1u) : 0u);
    }
    m_meshletMegaBuffer->recordCull(
        cmd, mp,
        (m_rasterHiZActive && m_rasterHiZ) ? m_rasterHiZ->imageView() : nullptr,
        (m_rasterHiZActive && m_rasterHiZ) ? m_rasterHiZ->sampler() : nullptr);
  }
  markRasterStage(cmd, RasterStage::GpuCull,
                  m_rasterGpuCullActive && m_rasterGpuCull != nullptr);
  const bool particlesCompacted = recordParticleBillboardCompaction(cmd);
  markRasterStage(cmd, RasterStage::ParticleCompaction, particlesCompacted);

  // ★★★★ Bu bayrak render pass'in BASLAMASINDAN once biliniyor olmali:
  //   hangi hedefe (HDR mi 8-bit mi) cizilecegine o karar veriyor. Eskiden
  //   gecis acildiktan SONRA hesaplaniyordu; oradaydi cunku yalnizca hangi
  //   pipeline'in baglanacagini seciyordu.
  const VkBuffer materialBuffer = m_externalMaterialBuffer
                                      ? m_externalMaterialBuffer
                                      : m_device->m_materialBuffer.buffer;
  // ★ Do NOT require raster mesh instances here. This flag also gates the
  // realtime volume/gas and SDF-surface overlay passes (see
  // recordMaterialPreviewVolumePass / recordMaterialPreviewTransmissionPass
  // below), and those draw from the volume SSBO, not m_rasterMeshes. A scene
  // with only a gas/smoke domain and no other mesh has an empty
  // m_rasterInstances, so the old `!m_rasterInstances.empty()` term silently
  // skipped the entire material-preview pass — including the volume — even
  // though the pipeline/descriptor/buffer plumbing was otherwise correct.
  // The base-class copy of this same flag (VulkanBackend.cpp) never had this
  // term; the two had drifted. Both the opaque-mesh loop and the transmission
  // replay's mesh loop already iterate empty containers safely, so relaxing
  // this costs nothing when the scene truly has neither mesh nor volume.
  // ★★★★ IKI AYRI SORU, ve 2026-09-06'da ayrildilar cunku tek bayrak
  //   sanilmalari uyumsuz bir pipeline bagi uretiyordu:
  //     `hdrPassActive`     -> HANGI HEDEFE ciziyoruz (HDR mi 8-bit mi)
  //     `useMaterialPreview`-> sahnede material preview ile cizilecek SEY var
  //     mi
  //   Bos bir sahnede material modunda ikincisi false'tur ama gokyuzu yine
  //   cizilir; hedefi ikinci soruya baglamak, gokyuzu pipeline'ini (HDR'ye
  //   bagli) 8-bit gecise baglamak demekti.
  // ★★★ POST, HDR gecisinin ON SARTIDIR: material preview pipeline'lari HDR
  //   render pass'ine baglidir ve bir pipeline yalnizca UYUMLU bir gecise
  //   baglanabilir. Post shader'i yoksa HDR gecisi acilmaz ve viewport
  //   Solid'e duser. Alternatifi (HDR'yi acip post'u atlamak) ekranda ham
  //   scene-linear goruntu birakirdi: "viewport asiri parlak" diye
  //   raporlanan, sebebi goruntude yazmayan bir ariza.
  const bool hdrPassActive = rasterHdrPassAvailable();

  const bool hasRfSpheres =
      m_rayFusionSpheres && m_rayFusionSpheres->hasSpheres();
  const bool useMaterialPreview =
      hdrPassActive && (!m_rasterInstances.empty() || hasRfSpheres ||
                        m_device->m_volumeCount > 0u);

  VkClearValue clearValues[5]{};
  clearValues[0].color = rasterBackgroundColor(
      m_cachedWorld.mode == WORLD_MODE_COLOR, m_cachedWorld.color.x,
      m_cachedWorld.color.y, m_cachedWorld.color.z);
  clearValues[1].depthStencil = {1.0f, 0};
  // ★★ G-buffer temizligi SIFIR roughness degil, SIFIR AGIRLIK demek: .w
  //   (split-sum agirligi) 0 ise o piksel yansima kapisindan gecmez. Kapiyi
  //   roughness'a kurup burayi sifirlamak, dokunulmamis her pikseli "mukemmel
  //   ayna" ilan etmek olurdu -- gokyuzunun kendisi dahil.
  clearValues[2].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
  clearValues[3].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
  // Finite FP16 sentinel (>1000): untouched/sky pixels use camera-only TAA
  // reprojection.
  clearValues[4].color = {{65504.0f, 0.0f, 0.0f, 0.0f}};

  VkRenderPassBeginInfo renderPassInfo{};
  renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;

  // *** IKI GECISLI RASTER. Material modunda sahne once SCENE-LINEAR HDR
  //   hedefe cizilir; post (DoF + goruntuleme donusumu) ondan sonra kosar ve
  //   8-bit hedefi doldurur; arayuz cizimleri (izgara, gizmo, sac, partikul,
  //   edit overlay) post'tan SONRA, LDR gecisinde eklenir.
  //   Solid/Matcap modunda HDR gecisi HIC kosmaz: o modun icerigi zaten
  //   display-referred'dir, tonemap'ten gecirmek yazili renklerini bozardi.
  // ** `hdrPassActive` post'un kosup kosmadigini da belirler: shader eksikse
  //   (postPipeline null) HDR gecisi ACILMAZ, yoksa ekranda ham scene-linear
  //   goruntu kalirdi -- "viewport asiri parlak" diye raporlanan, sebebi
  //   goruntude yazmayan bir ariza.
  const bool drawFauna = hdrPassActive && Fauna::Render::hasLife();
  m_faunaMotionActive = drawFauna && m_taaEnabled && m_rasterPreviousClipStored;
  if (!m_faunaMotionActive) {
    Fauna::Render::resetMotion(this);
  }
  const bool hdrNeedObjectMotion = m_faunaMotionActive ||
      useRasterFsr || (m_taaEnabled && (!m_rasterGlobalInstBuf ||
                                        m_rasterGlobalInstBuf->hasMotion()));
  const VkRenderPass activeHdrPass =
      (m_rasterPreviousClipStored && !hdrNeedObjectMotion &&
       m_hdrRenderPassNoMotion != VK_NULL_HANDLE)
          ? m_hdrRenderPassNoMotion
          : m_interactiveViewport.hdrRenderPass;
  renderPassInfo.renderPass =
      hdrPassActive ? activeHdrPass : m_interactiveViewport.renderPass;
  renderPassInfo.framebuffer = hdrPassActive
                                   ? m_interactiveViewport.hdrFramebuffer
                                   : m_interactiveViewport.framebuffer;
  // ★ LDR gecisinin 2, HDR gecisinin 4 eklentisi var; fazla clear value
  //   vermek gecerli degil, eksik vermek CLEAR op'lu bir eklentiyi
  //   tanimsiz birakir.
  renderPassInfo.clearValueCount = hdrPassActive ? 5u : 2u;

  renderPassInfo.renderArea.offset = {0, 0};
  // Scene extent: RT shadow resume re-begins this pass with the same area.
  renderPassInfo.renderArea.extent = {sceneWidth, sceneHeight};
  renderPassInfo.pClearValues = clearValues;

  // ★★★ `useMaterialPreview` folded INTO eligibility instead of
  // short-circuiting
  //   the call. Two reasons, both load-bearing: this function always publishes
  //   an inert mask header (a stale header would be read as a live mask), and
  //   it always clears m_rtShadowCoveredLastFrame -- which the cascade builder
  //   reads NEXT frame to decide whether to stand down. Skipping the call left
  //   that flag true after a frame the ray pass never ran, and the cascade
  //   would stand down for a light nothing was shadowing.
  const bool rtShadowFrame = prepareRtShadowFrame(
      cmd, sceneWidth, sceneHeight, acquiredFrameSlot,
      useMaterialPreview && hdrPassActive &&
          CharacterStudio::lighting(::render_settings.material_preview_lighting_preset) ==
              MaterialPreviewLightingPreset::Scene &&
          m_interactiveViewport.hdrRenderPassLoad != VK_NULL_HANDLE &&
          m_interactiveViewport.materialPreviewDepthPrepassPipeline !=
              VK_NULL_HANDLE &&
          (!m_rasterInstances.empty() || hasRfSpheres));

  // ★★★★ Yansima RT GOLGEYE BAGLI DEGIL. Screen GI kasitli olarak golgenin
  //   hazirligina baglandi (ayni depth prepass'i istiyor), ama yansimanin
  //   ihtiyaci baska: G-buffer'i ana gecis yaziyor ve derinligi bu gecis
  //   zaten uretiyor. Ikisini ayni kapiya baglamak, golgeler kapaliyken
  //   yansimayi sessizce kapatmak olurdu -- ve `reason` "RT shadow
  //   preparation unavailable" derdi, yani yanlis yere bakilirdi.
  // ★ `reset` KOSULSUZ: bayat bir `ready`, kapatilmis bir gecisi acik
  //   gosterir. `prepare` kendi kapilarini kendi kuruyor.
  resetReflectionFrame(sceneWidth, sceneHeight);
  if (useMaterialPreview && hdrPassActive &&
      (!m_rasterInstances.empty() || hasRfSpheres))
    prepareReflectionFrame();

  bool shadowAtlasRan = false;
  uint32_t shadowAtlasLights = 0;
  materialPreviewShadowAtlasState(shadowAtlasRan, shadowAtlasLights);
  if (hdrPassActive) {
    const Matrix4x4 viewT = view.transpose();
    const Matrix4x4 curVpT = viewProjUnjittered.transpose();
    const Matrix4x4 prevVpT = m_taaPrevViewProj.transpose();
    float viewCol[16]{}, curVpCol[16]{}, prevVpCol[16]{};
    std::memcpy(viewCol, viewT.m, sizeof(viewCol));
    std::memcpy(curVpCol, curVpT.m, sizeof(curVpCol));
    std::memcpy(prevVpCol, prevVpT.m, sizeof(prevVpCol));
    recordRayFusionFrameUniform(
        cmd, m_interactiveViewport.materialPreviewFrameUniform.buffer, viewCol,
        curVpCol, prevVpCol, m_taaHasPrevViewProj);
    // Tracked people cast shadows through their body proxy capsules.
    RayFusion::recordBodyCapsuleShadows(
        cmd, m_interactiveViewport.materialPreviewSceneGlobals.buffer);
    // Light influence bounds + visible-relevance mask (LightInfluence.h). Must
    // run before the shadow pass records: the atlas skips faces of lights no
    // visible pixel needed (prepareMaterialPreviewShadowFrame read the mask).
    RayFusion::recordPreviewLightInfluence(
        cmd, m_interactiveViewport.materialPreviewSceneGlobals.buffer,
        m_interactiveViewport.materialPreviewSceneGlobalsMapped,
        usingFrameRing ? m_rasterFrameRing->activeSlot() : 0u, m_cachedLights,
        &viewProjUnjittered.m[0][0]);
  }
  recordMaterialPreviewShadowPass(cmd);
  // A cached atlas was not rasterised this frame; report it as not run so
  // frames_ran counts real atlas draws (defined in MaterialPreviewShadow.cpp).
  shadowAtlasRan =
      shadowAtlasRan && materialPreviewShadowAtlasDrawnLastRecord();
  markRasterStage(cmd, RasterStage::ShadowAtlas, shadowAtlasRan);
  // Clouds (Faz 3c): compute, so before the render pass; the sky pass
  // composites the result. Bypassed when low-power compatibility gate is active.
  if (cloudsPrepared) {
    recordCloudRasterPass(cmd, sceneWidth, sceneHeight);
  }
  markRasterStage(cmd, RasterStage::CloudRaster, cloudRasterWritten());
  const bool drawSnow = useMaterialPreview && m_snowColor && cloudRasterWritten() &&
                        m_cloudShadowBound && m_cloudBoundPreviewSet ==
                            m_interactiveViewport.materialPreviewDescSet && snowPatch::active();
  const bool hasTransmissionWork =
      m_materialPreviewTransmission && ((m_mpSpecMask & kMpSpecGlass) != 0u);
  if (hasTransmissionWork) {
    prepareMaterialPreviewTransmissionThickness(cmd);
  }
  markRasterStage(cmd, RasterStage::TransmissionPrep, hasTransmissionWork);

  if (!hdrPassActive && particlesCompacted) {
    makeParticleBillboardCompactionVisible(cmd);
  }
  // ★ W0: no clock here. This used to advance water time by wall-clock dt
  //   inside command recording, so Timeline mode ran like Realtime and a
  //   sequence render got whatever time the viewport happened to reach.
  //   WaterWorld time is set by Main.cpp / PlayerMain.cpp; this only reads it.
  bool waterWavesRecorded = false;
  if (!Water::WaterWorld::global().bodies().empty() && m_device) {
    if (Water::WaterVulkanRenderer::global().ensureInitialized(
            m_device->getDevice(), m_device->getPhysicalDevice(), shaderDir)) {
      Water::WaterVulkanRenderer::global().recordWaveComputePass(cmd, m_camera.origin);
      waterWavesRecorded = true;
    }
  }
  markRasterStage(cmd, RasterStage::WaterWaves, waterWavesRecorded);
  vkCmdBeginRenderPass(cmd, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);
  // Sky is drawn after the opaque main pass (before volumes/translucency) with
  // depth test enabled (z = 1.0, LESS_OR_EQUAL) so Early-Z skips occluded
  // pixels.

  if (useMaterialPreview) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      m_interactiveViewport.materialPreviewPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            m_interactiveViewport.materialPreviewPipelineLayout,
                            0, 1, &m_interactiveViewport.materialPreviewDescSet,
                            0, nullptr);
#ifndef RT_PLAYER
  } else {
    // ★ Aktif gecise UYAN varyant. Material modunda bos bir sahnede burasi
    //   HDR gecisindedir (gokyuzu cizilsin diye acildi) ve LDR varyantini
    //   baglamak uyumsuz bir bagdir.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      hdrPassActive ? m_interactiveViewport.solidPipelineHdr
                                    : m_interactiveViewport.solidPipeline);
    if (m_interactiveViewport.matcapDescSet != VK_NULL_HANDLE) {
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              m_interactiveViewport.pipelineLayout, 0, 1,
                              &m_interactiveViewport.matcapDescSet, 0, nullptr);
    }
#endif
  }

  // `viewport`/`scissor` are the DISPLAY extent (post, LDR overlays,
  // composite). The scene pass below draws into the scene extent.
  VkViewport viewport{};
  viewport.x = 0.0f;
  viewport.y = 0.0f;
  viewport.width = (float)width;
  viewport.height = (float)height;
  viewport.minDepth = 0.0f;
  viewport.maxDepth = 1.0f;
  VkViewport sceneViewport = viewport;
  sceneViewport.width = static_cast<float>(sceneWidth);
  sceneViewport.height = static_cast<float>(sceneHeight);
  vkCmdSetViewport(cmd, 0, 1, &sceneViewport);

  VkRect2D scissor{};
  scissor.extent = {(uint32_t)width, (uint32_t)height};
  VkRect2D sceneScissor{};
  sceneScissor.extent = {sceneWidth, sceneHeight};
  vkCmdSetScissor(cmd, 0, 1, &sceneScissor);

  uint64_t visibleTriangleTotal = 0;
  uint64_t visibleFullTriangleTotal = 0;
  uint64_t visibleProxyTriangleTotal = 0;
  uint64_t visibleLodTriangleTotal = 0;
  uint32_t visibleLodInstanceTotal = 0;
  uint32_t visibleLodCulledInstanceTotal = 0;
  uint32_t visibleOccludedInstanceTotal = 0;
  uint64_t maxDrawTriangles = 0;
  uint32_t maxDrawInstances = 0;
  uint32_t visibleFullInstanceTotal = 0;
  uint32_t visibleProxyInstanceTotal = 0;
  uint32_t rasterDrawCalls = 0;
  std::string maxDrawMeshKey;

  // ★★★ DERINLIK ON GECISI. Kol acik olsa bile pipeline kurulmamis olabilir;
  //   telemetriye ISTENEN degil UYGULANAN yazilir.
  // On TBDR GPUs (Mali/Adreno/PowerVR) in Performance quality without RT
  // shadows, skipping the depth prepass avoids doubling tiler binning work.
  // Desktop integrated GPUs (AMD/Intel iGPUs) are IMR rather than TBDR and
  // measured much faster WITH the depth prepass enabled (avoids PBR fragment
  // overdraw).
  const VulkanRT::GPUVendor gpuVendor = m_device->getCapabilities().vendor;
  const bool isTiledGpu = gpuVendor == VulkanRT::GPUVendor::ARM_MALI ||
                          gpuVendor == VulkanRT::GPUVendor::QUALCOMM ||
                          gpuVendor == VulkanRT::GPUVendor::APPLE;
  const bool skipPrepassOnLowPower =
      isTiledGpu && ::render_settings.raster_viewport_quality_preset ==
                        RasterViewportQualityPreset::Performance;
  const bool depthPrepassActive =
      useMaterialPreview &&
      ((m_rasterDepthPrepassAllowed && !skipPrepassOnLowPower) ||
       rtShadowFrame) &&
      m_interactiveViewport.materialPreviewDepthPrepassPipeline !=
          VK_NULL_HANDLE;

  // ★★★★★ Closed HERE when the prepass does not run, not left to be filled by
  //   the MainPass mark at the end of the loop. Measured 2026-09-09: with the
  //   prepass off, depth_prepass reported 191 ms -- the whole main pass --
  //   while its own frames_ran said SKIPPED. The table looked plausible and
  //   was wrong, which is the one failure this instrument may not have.
  m_rasterDepthPrepassRan = depthPrepassActive;
  if (!depthPrepassActive) {
    markRasterStage(cmd, RasterStage::DepthPrepass, false);
    markRasterStage(cmd, RasterStage::RtShadow, false);
    markRasterStage(cmd, RasterStage::ScreenGiTrace, false);
    markRasterStage(cmd, RasterStage::ScreenGiTemporal, false);
    markRasterStage(cmd, RasterStage::ScreenGiFilter, false);
  }

  RayFusionDrawPush visibilityPush{};
  uint64_t visibilityTerrainTriangles = 0;
  prepareVisibilityRaster(
      shaderDir, viewProjUnjittered, sceneWidth, sceneHeight,
      acquiredFrameSlot, usingFrameRing,
      depthPrepassActive && hdrPassActive && !isTiledGpu &&
          !m_rasterInstances.empty() &&
          !(m_meshletMegaBuffer && m_meshletMegaBuffer->isLiveDrawEnabled() &&
            m_meshletMegaBuffer->stats().resident_meshlets > 0u),
      visibilityTerrainTriangles);
  if (!m_rasterInstances.empty() || hasRfSpheres) {
    // ★★★ pass 0 = derinlik on gecisi, pass 1 = asil cizim. AYNI GOVDE iki
    //   kez kosar -- kapilar, buffer cozumlemesi ve instance ofsetleri tek
    //   yerde yasar. Bu dongunun bir KOPYASINI cikarmak, bu dosyada bugun
    //   duzeltilen hatanin ta kendisiydi (kopyalanan kuyruk bir cagriyi
    //   dusurmustu, bkz. RASTER_GPU_CULLING_NEVER_ENABLED.md).
    const auto terrainOptions = TerrainRaster::settings();
    for (int rasterPass = (depthPrepassActive ? 0 : 1); rasterPass <= 1;
         ++rasterPass) {
      const bool depthOnlyPass = (rasterPass == 0);
      const bool megaBufferLive =
          useMaterialPreview && m_meshletMegaBuffer &&
          m_meshletMegaBuffer->isLiveDrawEnabled() &&
          m_meshletMegaBuffer->stats().resident_meshlets > 0u;
      uint32_t megaBufferSkippedLegacy = 0u;
      for (const auto &[meshKey, rmb] : m_rasterMeshes) {
        if (megaBufferLive && !rmb.isScatterGroup && !rmb.isScatterProxy &&
            !rmb.hasSkinning && !materialPreviewMeshNeedsTransmission(rmb) &&
            rmb.instanceCount <= 1u) {
          static constexpr const char kSoloPrefix[] = "[Raster-Solo]-";
          std::string candidateKey = meshKey;
          if (candidateKey.rfind(kSoloPrefix, 0) == 0) {
            candidateKey = candidateKey.substr(sizeof(kSoloPrefix) - 1u);
          }
          std::string bareKey = candidateKey;
          const size_t hashPos = bareKey.find("#mesh=");
          if (hashPos != std::string::npos) {
            bareKey.resize(hashPos);
          }
          if (m_meshletMegaBuffer->hasMesh(meshKey) ||
              m_meshletMegaBuffer->hasMesh(candidateKey) ||
              (!bareKey.empty() && m_meshletMegaBuffer->hasMesh(bareKey))) {
            if (!depthOnlyPass) {
              ++megaBufferSkippedLegacy;
            }
            continue;
          }
        }
        // GPU culling acikken cizim, compute'un URETTIGI sikistirilmis
        // matris buffer'indan ve indirect komuttan surulur.
        const bool tiled = TerrainRaster::active(rmb, m_rasterInstances, terrainOptions);
        const bool cullDriven = !tiled && m_rasterGpuCullActive && m_rasterGpuCull &&
                                rmb.cullDrawSlot != UINT32_MAX;
        const bool useGlobalInstances =
            m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf;
        VkBuffer instanceBuffer =
            cullDriven ? static_cast<VkBuffer>(
                             m_rasterGpuCull->compactedInstanceBuffer())
                       : ((m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf)
                              ? static_cast<VkBuffer>(
                                    m_rasterGlobalInstBuf->vkBuffer())
                              : rmb.instanceBuffer.buffer);

        // Sikistirilmis buffer'da bu mesh'in bolgesi cullOutBase'te basliyor.
        // Tam ve proxy AYRI bolgelerdir; proxy mesh'in kendi cullOutBase'i
        // sahibi tarafindan atanir.
        const VkDeviceSize instanceBindOffset =
            cullDriven ? static_cast<VkDeviceSize>(rmb.cullOutBase) * 64ull
                       : 0ull;

        if (!rmb.vertexBuffer.buffer || !instanceBuffer || rmb.vertexCount == 0)
          continue;
        // ★ GPU culling acikken instanceCount CPU'da BILINMEZ -- onu compute
        //   yaziyor. Bu yuzden burada sifir kontrolu YAPILAMAZ; sifir
        //   instance'li bir indirect cizim zaten gecerli bir no-op'tur.
        //   Eski kontrolu burada birakmak proxy mesh'leri (kendi instance'i
        //   olmayan, komutunu sahibi yazan) tamamen gizlerdi.
        if (!cullDriven && rmb.instanceCount == 0)
          continue;

        const uint64_t trianglesPerInstance =
            (rmb.indexBuffer.buffer && rmb.indexCount > 0)
                ? (static_cast<uint64_t>(rmb.indexCount) / 3ull)
                : (static_cast<uint64_t>(rmb.vertexCount) / 3ull);

        // ★ Sayimlar YALNIZCA asil geciste. On gecis ayni mesh'lerden
        //   gectigi icin burasi korumasiz kalsa her sey CIFT sayilirdi --
        //   ve sonuc "makul ama yanlis" olurdu: kimse bug diye raporlamaz.
        if (depthOnlyPass) {
          // sayim yok
        } else if (tiled) {
            ++visibleFullInstanceTotal;
        } else if (cullDriven) {
          // Previous completed use of this slot. Proxy counts belong to the owner.
          if (rmb.cullMeshIndex != UINT32_MAX) {
            RasterGpuCull::MeshResult mr{};
            if (m_rasterGpuCull->readMeshResult(rmb.cullMeshIndex, mr)) {
              const uint64_t sourceTris = trianglesPerInstance * mr.fullInstances;
              const uint64_t fullTris = sourceTris - (std::min)(sourceTris,uint64_t(mr.regionTrianglesSkipped));
              visibleFullTriangleTotal += fullTris;
              visibleTriangleTotal += fullTris;
              visibleFullInstanceTotal += mr.fullInstances;
              visibleProxyInstanceTotal += mr.proxyInstances;
              visibleLodCulledInstanceTotal += mr.culledInstances;
              visibleOccludedInstanceTotal += mr.occludedInstances;
              if (fullTris > maxDrawTriangles) {
                maxDrawTriangles = fullTris;
                maxDrawInstances = mr.fullInstances;
                maxDrawMeshKey = meshKey;
              }
              // Thinned LOD levels (ScatterLod.h): counted by the owner, like
              // the proxy, from the level mesh's own triangle count.
              const uint32_t lodInstances[2] = {mr.lod1Instances,
                                                mr.lod2Instances};
              for (int lv = 0; lv < 2; ++lv) {
                if (lodInstances[lv] == 0 || rmb.lodMeshKeys[lv].empty())
                  continue;
                auto lvIt = m_rasterMeshes.find(rmb.lodMeshKeys[lv]);
                if (lvIt == m_rasterMeshes.end())
                  continue;
                const auto &lm = lvIt->second;
                const uint64_t lmTri =
                    (lm.indexBuffer.buffer && lm.indexCount > 0)
                        ? (static_cast<uint64_t>(lm.indexCount) / 3ull)
                        : (static_cast<uint64_t>(lm.vertexCount) / 3ull);
                visibleLodTriangleTotal += lmTri * lodInstances[lv];
                visibleTriangleTotal += lmTri * lodInstances[lv];
                visibleLodInstanceTotal += lodInstances[lv];
              }
              if (useMaterialPreview && mr.bandTrianglesSkipped <= visibleLodTriangleTotal) {
                visibleLodTriangleTotal -= mr.bandTrianglesSkipped;
                visibleTriangleTotal -= mr.bandTrianglesSkipped;
              }
              if (mr.proxyInstances > 0 && !rmb.proxyMeshKey.empty()) {
                auto pxIt = m_rasterMeshes.find(rmb.proxyMeshKey);
                if (pxIt != m_rasterMeshes.end()) {
                  const auto &px = pxIt->second;
                  const uint64_t pxTri =
                      (px.indexBuffer.buffer && px.indexCount > 0)
                          ? (static_cast<uint64_t>(px.indexCount) / 3ull)
                          : (static_cast<uint64_t>(px.vertexCount) / 3ull);
                  const uint64_t proxyTris = pxTri * mr.proxyInstances;
                  visibleProxyTriangleTotal += proxyTris;
                  visibleTriangleTotal += proxyTris;
                }
              }
            }
          }
        } else {
          const uint64_t drawTriangles =
              trianglesPerInstance * static_cast<uint64_t>(rmb.instanceCount);
          visibleTriangleTotal += drawTriangles;
          if (rmb.isScatterProxy) {
            visibleProxyTriangleTotal += drawTriangles;
            visibleProxyInstanceTotal += rmb.instanceCount;
          } else {
            visibleFullTriangleTotal += drawTriangles;
            visibleFullInstanceTotal += rmb.instanceCount;
          }
          if (drawTriangles > maxDrawTriangles) {
            maxDrawTriangles = drawTriangles;
            maxDrawInstances = rmb.instanceCount;
            maxDrawMeshKey = meshKey;
          }
        }

        // ★★★ Buradaki `!rmb.isScatterProxy` 2026-09-01'de kaldirildi.
        //   Proxy mesh'lerin UV'si ve materyal ID'si YOKTU, o yuzden bu
        //   kosul zaten hicbir zaman gecmiyordu -- ama ayrica ACIKCA
        //   disliyordu. Sonuc: Material Preview modunda sahnenin uzak yarisi
        //   dokulu PBR bitkilerden DOKUSUZ MATCAP MUKAVVAYA donuyordu.
        //   "Proxy cok kaba" sikayetinin baskin sebebi poligon sayisi degil,
        //   proxy'nin materyal hattini hic gormemesiydi.
        //   Artik proxy de UV + matId tasiyor (bkz. ensureScatterProxyMesh);
        //   tasimayanlar iki buffer kontrolunde zaten eleniyor.
        const bool drawWithGBuffer =
            useMaterialPreview && rmb.matIdBuffer.buffer && rmb.uvBuffer.buffer;

        // Drawn once through ids; both forward passes leave it alone.
        if (drawWithGBuffer && visibilityOwns(rmb)) {
          if (!depthOnlyPass)
            ++rasterDrawCalls;
          continue;
        }

        const RasterGpuCull::RegionDraw* region = nullptr;
        if (drawWithGBuffer && cullDriven && rmb.scatterCut.drawable() &&
            rmb.isScatterGroup && !rmb.isScatterProxy && !rmb.hasSkinning &&
            !m_rasterScatterPaintActive && !rmb.previousSkinPositionReady) {
          const auto* candidate = m_rasterGpuCull->regionDraw(rmb.cullMeshIndex,rmb.cullDrawSlot);
          if (candidate && !materialPreviewMeshNeedsTransmission(rmb) &&
              allowScatterRegion(*candidate,rmb,m_cachedGpuMaterials,m_rasterMaterialPrograms,
                                 m_interactiveViewport)) region = candidate;
        }

        if (drawWithGBuffer) {
          vkCmdBindPipeline(
              cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
              depthOnlyPass
                  ? m_interactiveViewport.materialPreviewDepthPrepassPipeline
                  : ((materialPreviewMeshNeedsTransmission(rmb) &&
                      m_mpGlassOpaquePipeline != VK_NULL_HANDLE)
                         ? m_mpGlassOpaquePipeline
                         : materialPreviewShadingPipeline(rmb,
                                                          depthPrepassActive)));
          vkCmdBindDescriptorSets(
              cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
              m_interactiveViewport.materialPreviewPipelineLayout, 0, 1,
              &m_interactiveViewport.materialPreviewDescSet, 0, nullptr);
          RayFusionDrawPush mpPush{};
          matrixToGL(viewProj, mpPush.viewProj);
          mpPush.cameraPos[0] = m_camera.origin.x;
          mpPush.cameraPos[1] = m_camera.origin.y;
          mpPush.cameraPos[2] = m_camera.origin.z;
          mpPush.cameraPos[3] =
              useGlobalInstances && m_rasterGlobalInstBuf->previousValid()
                  ? 1.0f
                  : 0.0f;
          mpPush.lightDir0[0] = 0.45f;
          mpPush.lightDir0[1] = 0.8f;
          mpPush.lightDir0[2] = 0.35f;
          mpPush.lightDir0[3] = 2.5f;
          mpPush.lightDir1[0] = -0.6f;
          mpPush.lightDir1[1] = 0.3f;
          mpPush.lightDir1[2] = 0.4f;
          mpPush.lightDir1[3] = 0.8f;
          uint32_t previewQuality = 2u;
          switch (::render_settings.raster_viewport_quality_preset) {
          case ::RasterViewportQualityPreset::Performance:
            previewQuality = 1u;
            break;
          case ::RasterViewportQualityPreset::Balanced:
            previewQuality = 2u;
            break;
          case ::RasterViewportQualityPreset::Quality:
            previewQuality = 3u;
            break;
          // ★ Shader'in en yuksek BRDF kademesi 3. Full'un ayirt
          //   edici yani BRDF degil, proxy'siz geometridir; buraya
          //   4 yazmak shader'da tanimsiz bir dala girerdi.
          case ::RasterViewportQualityPreset::Full:
            previewQuality = 3u;
            break;
          case ::RasterViewportQualityPreset::Auto:
          default:
            previewQuality = 2u;
            break;
          }
          const uint32_t materialCount =
              m_externalMaterialBuffer
                  ? m_externalMaterialCount
                  : (m_device ? m_device->m_materialCount : 0u);
          mpPush.materialMeta[0] = materialCount;
          mpPush.materialMeta[1] =
              previewQuality |
              (m_materialPreviewTransmission ? (1u << 8u) : 0u) |
              (depthOnlyPass ? (1u << 30u) : 0u);
          mpPush.materialMeta[2] = static_cast<uint32_t>(
              CharacterStudio::lighting(::render_settings.material_preview_lighting_preset));
          mpPush.materialMeta[3] =
              m_interactiveViewport.materialPreviewTextureArrayLen;

          vkCmdPushConstants(
              cmd, m_interactiveViewport.materialPreviewPipelineLayout,
              VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
              sizeof(mpPush), &mpPush);

          const VkBuffer previousInstances =
              cullDriven ? static_cast<VkBuffer>(
                               m_rasterGpuCull->compactedPreviousBuffer())
                         : (useGlobalInstances
                                ? static_cast<VkBuffer>(
                                      m_rasterGlobalInstBuf->previousBuffer())
                                : instanceBuffer);
          VkBuffer mpVertexBuffers[7] = {
              rmb.vertexBuffer.buffer,
              rmb.normalBuffer.buffer ? rmb.normalBuffer.buffer
                                      : rmb.vertexBuffer.buffer,
              rmb.matIdBuffer.buffer ? rmb.matIdBuffer.buffer
                                     : rmb.vertexBuffer.buffer,
              instanceBuffer,
              rmb.uvBuffer.buffer ? rmb.uvBuffer.buffer
                                  : rmb.vertexBuffer.buffer,
              previousInstances,
              usingFrameRing && rmb.previousSkinPositionReady
                  ? rmb.previousSkinPositionBuffer.buffer
                  : rmb.vertexBuffer.buffer,
          };
          // ★ Instance binding'i mesh'in SIKISTIRILMIS cikti bolgesinin
          //   tabanindan baglanir; indirect komuttaki firstInstance 0
          //   kalir. Boylece drawIndirectFirstInstance cihaz ozelligine
          //   bagimlilik yok (bkz. RasterGpuCull.h).
          VkDeviceSize mpOffsets[7] = {
              0, 0, 0, instanceBindOffset, 0, instanceBindOffset, 0};
          if (region && region->fallbackCount) {
            vkCmdBindVertexBuffers(cmd,0,m_rasterSkinnedMotionVariant ? 7 : 6,
                                   mpVertexBuffers,mpOffsets);
            drawPageFallback(cmd,static_cast<VkBuffer>(m_rasterGpuCull->commandBuffer()),*region,rmb);
          }
          if (region && !region->exact) {
            const auto buffer = static_cast<VkBuffer>(region->buffer);
            const VkDeviceSize plane = VkDeviceSize(region->vertices)*4;
            mpVertexBuffers[0] = mpVertexBuffers[1] = mpVertexBuffers[2] =
                mpVertexBuffers[4] = mpVertexBuffers[6] = buffer;
            mpOffsets[1] = 3*plane;
            mpOffsets[2] = 6*plane;
            mpOffsets[4] = 7*plane;
          }
          vkCmdBindVertexBuffers(cmd, 0, m_rasterSkinnedMotionVariant ? 7 : 6,
                                 mpVertexBuffers, mpOffsets);
#ifdef RT_PLAYER
        } else {
          continue;
#else
        } else {
          // ★★ On gecis YALNIZCA materyal yolunu kapsar. Solid/matcap
          //   dali derinligi zaten kendi geciste yaziyor, ve on gecis
          //   pipeline'i materyal descriptor set'ine bagli.
          if (depthOnlyPass)
            continue;
          // * Material modunda bu cizim HDR gecisindedir; bir pipeline
          //   yalnizca UYUMLU bir render pass'te baglanabilir ve format
          //   uyumlulugun parcasidir. Yanlis varyanti baglamak dogrulama
          //   katmaninda hata, onsuz surucude tanimsiz davranistir.
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            hdrPassActive
                                ? m_interactiveViewport.solidPipelineHdr
                                : m_interactiveViewport.solidPipeline);
          if (m_interactiveViewport.matcapDescSet != VK_NULL_HANDLE) {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    m_interactiveViewport.pipelineLayout, 0, 1,
                                    &m_interactiveViewport.matcapDescSet, 0,
                                    nullptr);
          }
          SolidPushConstants push{};
          matrixToGL(viewProj, push.viewProj);
          matrixToGL(view, push.view);
          const bool isMatcap = (m_viewportMode == ViewportMode::Matcap);
          push.useMatcap = isMatcap ? (m_interactiveViewport.matcapUserLoaded
                                           ? 1
                                           : m_interactiveViewport.matcapPreset)
                                    : 0;
          vkCmdPushConstants(cmd, m_interactiveViewport.pipelineLayout,
                             VK_SHADER_STAGE_VERTEX_BIT |
                                 VK_SHADER_STAGE_FRAGMENT_BIT,
                             0, sizeof(SolidPushConstants), &push);

          VkBuffer vertexBuffers[3] = {rmb.vertexBuffer.buffer,
                                       rmb.normalBuffer.buffer
                                           ? rmb.normalBuffer.buffer
                                           : rmb.vertexBuffer.buffer,
                                       instanceBuffer};
          VkDeviceSize offsets[3] = {0, 0, instanceBindOffset};
          vkCmdBindVertexBuffers(cmd, 0, 3, vertexBuffers, offsets);
#endif
        }

        if (!depthOnlyPass)
          ++rasterDrawCalls;
        if (cullDriven) {
          // instanceCount ve firstInstance komutun ICINDE; ikisini de
          // raster_cull.comp yazdi. drawCount=1 oldugu icin stride
          // onemsizdir ama dogru degeri gecmek ileride coklu cizime
          // gecerken tuzagi kapatir.
          VkBuffer cmdBuf =
              static_cast<VkBuffer>(m_rasterGpuCull->commandBuffer());
          const VkDeviceSize cmdOff = static_cast<VkDeviceSize>(
              RasterGpuCull::commandOffset(rmb.cullDrawSlot));
          if (region) {
            vkCmdBindIndexBuffer(cmd, static_cast<VkBuffer>(region->buffer),
                                 region->exact ? 0 : VkDeviceSize(region->vertices)*36, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexedIndirect(cmd, cmdBuf, region->commandOffset, region->count,
                                     RasterGpuCull::kCommandStride);
            m_rasterGpuCull->noteRegionPass(rmb.cullMeshIndex, depthOnlyPass);
          } else if (rmb.indexBuffer.buffer && rmb.indexCount > 0) {
            vkCmdBindIndexBuffer(cmd, rmb.indexBuffer.buffer, 0,
                                 VK_INDEX_TYPE_UINT32);
            uint64_t drawOffset = cmdOff;
            uint32_t drawCount = 1;
            if (useMaterialPreview && rmb.isScatterProxy) {
              m_rasterGpuCull->bandDraw(rmb.cullDrawSlot, drawOffset, drawCount);
            }
            vkCmdDrawIndexedIndirect(cmd, cmdBuf, drawOffset, drawCount,
                                     RasterGpuCull::kCommandStride);
          } else {
            vkCmdDrawIndirect(cmd, cmdBuf, cmdOff, 1,
                              RasterGpuCull::kCommandStride);
          }
        } else {
          const uint32_t firstInst =
              m_rasterUseGlobalInstBuffer ? rmb.firstInstance : 0;
          if (rmb.indexBuffer.buffer && rmb.indexCount > 0) {
            vkCmdBindIndexBuffer(cmd, rmb.indexBuffer.buffer, 0,
                                 VK_INDEX_TYPE_UINT32);
            if (tiled) {
                const auto tris = TerrainRaster::cameraDraw(cmd, rmb, m_rasterInstances,
                    viewProjUnjittered, sceneWidth, sceneHeight, depthOnlyPass,
                    terrainOptions, firstInst);
                if (!depthOnlyPass) {
                    visibleTriangleTotal += tris;
                    visibleFullTriangleTotal += tris;
                }
            } else {
                vkCmdDrawIndexed(cmd, rmb.indexCount, rmb.instanceCount, 0, 0, firstInst);
            }
          } else {
            vkCmdDraw(cmd, rmb.vertexCount, rmb.instanceCount, 0, firstInst);
          }
        }
      }
      if (megaBufferLive) {
        static const RasterMeshBuffer kStaticOpaqueMegaMesh{};
        VkPipeline megaPipe =
            depthOnlyPass
                ? m_interactiveViewport.materialPreviewDepthPrepassPipeline
                : materialPreviewShadingPipeline(kStaticOpaqueMegaMesh,
                                                 depthPrepassActive);
        if (megaPipe != VK_NULL_HANDLE) {
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, megaPipe);
          vkCmdBindDescriptorSets(
              cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
              m_interactiveViewport.materialPreviewPipelineLayout, 0, 1,
              &m_interactiveViewport.materialPreviewDescSet, 0, nullptr);
          RayFusionDrawPush mpPush{};
          matrixToGL(viewProj, mpPush.viewProj);
          mpPush.cameraPos[0] = m_camera.origin.x;
          mpPush.cameraPos[1] = m_camera.origin.y;
          mpPush.cameraPos[2] = m_camera.origin.z;
          mpPush.cameraPos[3] = 1.0f;
          mpPush.lightDir0[0] = 0.45f;
          mpPush.lightDir0[1] = 0.8f;
          mpPush.lightDir0[2] = 0.35f;
          mpPush.lightDir0[3] = 2.5f;
          mpPush.lightDir1[0] = -0.6f;
          mpPush.lightDir1[1] = 0.3f;
          mpPush.lightDir1[2] = 0.4f;
          mpPush.lightDir1[3] = 0.8f;
          const uint32_t materialCount =
              m_externalMaterialBuffer
                  ? m_externalMaterialCount
                  : (m_device ? m_device->m_materialCount : 0u);
          mpPush.materialMeta[0] = materialCount;
          mpPush.materialMeta[1] =
              2u | (m_materialPreviewTransmission ? (1u << 8u) : 0u) |
              (depthOnlyPass ? (1u << 30u) : 0u);
          mpPush.materialMeta[2] = static_cast<uint32_t>(
              CharacterStudio::lighting(::render_settings.material_preview_lighting_preset));
          mpPush.materialMeta[3] =
              m_interactiveViewport.materialPreviewTextureArrayLen;
          vkCmdPushConstants(
              cmd, m_interactiveViewport.materialPreviewPipelineLayout,
              VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
              sizeof(RayFusionDrawPush), &mpPush);
          m_meshletMegaBuffer->recordDraw(cmd);
          if (!depthOnlyPass) {
            ++rasterDrawCalls;
            m_meshletMegaBuffer->noteLiveFrameStats(megaBufferSkippedLegacy,
                                                    true);
          }
        }
      } else if (!depthOnlyPass && m_meshletMegaBuffer) {
        m_meshletMegaBuffer->noteLiveFrameStats(0u, false);
      }
      if (drawSnow) {
        float snowView[16];
        matrixToGL(viewProj, snowView);
        snowPatch::draw(cmd, depthOnlyPass ? m_snowDepth : m_snowColor,
                        m_interactiveViewport, snowView, m_camera.origin);
        if (!depthOnlyPass) {
          ++rasterDrawCalls;
        }
      }
      if (useMaterialPreview && hasRfSpheres && !m_rayFusionShaderDir.empty()) {
        RayFusionDrawPush spherePush{};
        matrixToGL(viewProj, spherePush.viewProj);
        spherePush.cameraPos[0] = m_camera.origin.x;
        spherePush.cameraPos[1] = m_camera.origin.y;
        spherePush.cameraPos[2] = m_camera.origin.z;
        spherePush.cameraPos[3] = 1.0f;
        spherePush.lightDir0[0] = 0.45f;
        spherePush.lightDir0[1] = 0.8f;
        spherePush.lightDir0[2] = 0.35f;
        spherePush.lightDir0[3] = 2.5f;
        spherePush.lightDir1[0] = -0.6f;
        spherePush.lightDir1[1] = 0.3f;
        spherePush.lightDir1[2] = 0.4f;
        spherePush.lightDir1[3] = 0.8f;
        uint32_t previewQuality = 2u;
        switch (::render_settings.raster_viewport_quality_preset) {
        case ::RasterViewportQualityPreset::Performance:
          previewQuality = 1u;
          break;
        case ::RasterViewportQualityPreset::Balanced:
          previewQuality = 2u;
          break;
        case ::RasterViewportQualityPreset::Quality:
        case ::RasterViewportQualityPreset::Full:
          previewQuality = 3u;
          break;
        case ::RasterViewportQualityPreset::Auto:
        default:
          previewQuality = 2u;
          break;
        }
        const uint32_t materialCount =
            m_externalMaterialBuffer
                ? m_externalMaterialCount
                : (m_device ? m_device->m_materialCount : 0u);
        spherePush.materialMeta[0] = materialCount;
        spherePush.materialMeta[1] =
            previewQuality | (m_materialPreviewTransmission ? (1u << 8u) : 0u) |
            (depthOnlyPass ? (1u << 30u) : 0u);
        spherePush.materialMeta[2] = static_cast<uint32_t>(
            CharacterStudio::lighting(::render_settings.material_preview_lighting_preset));
        spherePush.materialMeta[3] =
            m_interactiveViewport.materialPreviewTextureArrayLen;
        if (depthOnlyPass) {
          if (m_rayFusionSpheres->ensureDepthPrepassPipeline(
                  *m_device, m_interactiveViewport.hdrRenderPass,
                  m_interactiveViewport.materialPreviewPipelineLayout,
                  VK_SAMPLE_COUNT_1_BIT, m_rayFusionShaderDir)) {
            m_rayFusionSpheres->recordDepthPrepassDraw(
                cmd, m_interactiveViewport.materialPreviewPipelineLayout,
                spherePush);
          }
        } else {
          MaterialPreviewSpecStorage sphereSpec{};
          const uint32_t sphereSpecMask =
              materialPreviewSceneFeatureMask() &
              ~(kMpSpecTerrain | kMpSpecPaintCanvas);
          fillMaterialPreviewSpec(sphereSpecMask, sphereSpec,
                                  materialPreviewActiveTexPages());
          if (m_rayFusionSpheres->ensureHdrPipeline(
                  *m_device, m_interactiveViewport.hdrRenderPass,
                  m_interactiveViewport.materialPreviewPipelineLayout,
                  VK_SAMPLE_COUNT_1_BIT, &sphereSpec.info,
                  m_rayFusionShaderDir)) {
            m_rayFusionSpheres->recordHdrDraw(
                cmd, m_interactiveViewport.materialPreviewPipelineLayout,
                m_interactiveViewport.materialPreviewDescSet, spherePush);
            ++rasterDrawCalls;
          }
        }
      }
      if (depthOnlyPass) {
        if (visibilityActive()) {
          matrixToGL(viewProj, visibilityPush.viewProj);
          visibilityPush.cameraPos[0] = m_camera.origin.x;
          visibilityPush.cameraPos[1] = m_camera.origin.y;
          visibilityPush.cameraPos[2] = m_camera.origin.z;
          visibilityPush.cameraPos[3] = 1.0f;
          const float key[4] = {0.45f, 0.8f, 0.35f, 2.5f};
          const float fill[4] = {-0.6f, 0.3f, 0.4f, 0.8f};
          std::copy(key, key + 4, visibilityPush.lightDir0);
          std::copy(fill, fill + 4, visibilityPush.lightDir1);
          const auto preset = ::render_settings.raster_viewport_quality_preset;
          visibilityPush.materialMeta[0] =
              m_externalMaterialBuffer ? m_externalMaterialCount
                                       : m_device->m_materialCount;
          visibilityPush.materialMeta[1] =
              (preset == ::RasterViewportQualityPreset::Performance ? 1u
               : preset == ::RasterViewportQualityPreset::Quality ||
                       preset == ::RasterViewportQualityPreset::Full
                   ? 3u
                   : 2u) |
              (m_materialPreviewTransmission ? (1u << 8u) : 0u);
          visibilityPush.materialMeta[2] = static_cast<uint32_t>(
              CharacterStudio::lighting(::render_settings.material_preview_lighting_preset));
          visibilityPush.materialMeta[3] =
              m_interactiveViewport.materialPreviewTextureArrayLen;
          vkCmdEndRenderPass(cmd);
          recordVisibilityIds(cmd, visibilityPush);
          // Reopened with LOAD, exactly as the RT shadow resume does it.
          VkRenderPassBeginInfo resume = renderPassInfo;
          resume.renderPass = m_interactiveViewport.hdrRenderPassLoad;
          resume.clearValueCount = 0;
          resume.pClearValues = nullptr;
          vkCmdBeginRenderPass(cmd, &resume, VK_SUBPASS_CONTENTS_INLINE);
        }
        // The prepass is closed BEFORE the ray dispatch that consumes its
        // depth buffer, so the two never share a boundary. Both marks are
        // written even when the prepass did not run, otherwise a frame
        // without it would attribute its cost to the main pass.
        markRasterStage(cmd, RasterStage::DepthPrepass, true);
        if (rtShadowFrame)
          resumeRtShadowShading(cmd, viewProj, renderPassInfo);
        if (!rtShadowFrame) {
          // Screen GI is recorded only from the RT shadow resume. Without
          // these marks the MainPass mark closed the GI stages AFTER the main
          // draws, so main_pass read 0 ms and screen_gi_trace (frames_ran=0)
          // carried the whole main pass (measured 2026-12-11, Son Sinyal).
          markRasterStage(cmd, RasterStage::RtShadow, false);
          markRasterStage(cmd, RasterStage::ScreenGiTrace, false);
          markRasterStage(cmd, RasterStage::ScreenGiTemporal, false);
          markRasterStage(cmd, RasterStage::ScreenGiFilter, false);
        }
        if (visibilityActive()) {
          recordVisibilityShading(cmd, visibilityPush);
          visibleTriangleTotal += visibilityTerrainTriangles;
          visibleFullTriangleTotal += visibilityTerrainTriangles;
        }
      }
    } // rasterPass
    markRasterStage(cmd, RasterStage::MainPass, true);
#ifndef RT_PLAYER
  } else if (m_rasterGeometryDirty) {
    for (const auto &instance : m_vkInstances) {
      if (instance.mask == 0)
        continue;
      if (instance.blasIndex >= m_device->m_blasList.size())
        continue;

      const auto &blas = m_device->m_blasList[instance.blasIndex];
      if (!blas.vertexBuffer.buffer || blas.vertexCount == 0)
        continue;
      if (!m_interactiveViewport.identityInstanceBuffer.buffer)
        continue;

      SolidPushConstants push{};
      matrixToGL(viewProj, push.viewProj);
      matrixToGL(view, push.view);
      const bool isMatcap = (m_viewportMode == ViewportMode::Matcap);
      push.useMatcap = isMatcap ? (m_interactiveViewport.matcapUserLoaded
                                       ? 1
                                       : m_interactiveViewport.matcapPreset)
                                : 0;
      vkCmdPushConstants(cmd, m_interactiveViewport.pipelineLayout,
                         VK_SHADER_STAGE_VERTEX_BIT |
                             VK_SHADER_STAGE_FRAGMENT_BIT,
                         0, sizeof(SolidPushConstants), &push);

      VkBuffer vertexBuffers[3] = {
          blas.vertexBuffer.buffer,
          blas.normalBuffer.buffer ? blas.normalBuffer.buffer
                                   : blas.vertexBuffer.buffer,
          m_interactiveViewport.identityInstanceBuffer.buffer};
      VkDeviceSize offsets[3] = {0, 0, 0};
      vkCmdBindVertexBuffers(cmd, 0, 3, vertexBuffers, offsets);

      if (blas.indexBuffer.buffer && blas.indexCount > 0) {
        vkCmdBindIndexBuffer(cmd, blas.indexBuffer.buffer, 0,
                             VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, blas.indexCount, 1, 0, 0, 0);
      } else {
        vkCmdDraw(cmd, blas.vertexCount, 1, 0, 0);
      }
    }
#endif
  }

  // ★★★ Gokyuzu pipeline'i HDR gecisine baglidir (bkz. hdrPassActive kapisi).
  //   Opak ana gecisten hemen sonra (hacim/saydam/yansima/TAA/post'tan ONCE)
  //   z = 1.0 + depth test ile cizilir: opak pikseller Early-Z ile atlanir,
  //   bos pikseller (ve henuz cizilmemis saydam/cam arkasi) tam cizilir.
  if (hdrPassActive) {
    recordMaterialPreviewSkyPass(cmd, view, sceneWidth, sceneHeight);
  }
  markRasterStage(cmd, RasterStage::Sky, hdrPassActive);

  // Rebuild the reference grid when it doesn't exist yet, when the active plane
  // changed (standard view switched), or when the adaptive spacing bucket
  // changed (zoom). The grid lays out on the plane the camera faces so it stays
  // a usable alignment reference, and the spacing follows the zoom so it never
  // collapses to a few lines or fuses into a mass. SurfaceSDF is submitted by
  // the dedicated transmission replay after the opaque snapshot is captured.
  // That ordering lets its dielectric lobe read scene colour/depth without
  // attachment aliasing.
  if (useMaterialPreview && !m_materialPreviewTransmission) {
    // Optional transmission resources can fail independently (allocation,
    // resize). Preserve the original environment-only SDF fallback.
    recordMaterialPreviewVolumePass(cmd, viewProj, view, sceneWidth,
                                    sceneHeight, false);
    recordMaterialPreviewSdfSurfacePass(cmd, viewProj, view, sceneWidth,
                                        sceneHeight, false);
  } else if (!hdrPassActive && (m_viewportMode == ViewportMode::Solid ||
                                m_viewportMode == ViewportMode::Matcap)) {
    // Solid and Matcap shade the same volume SSBO used by Material Preview
    // and RayFusion. Their lightweight gas path skips scene lighting and
    // shadow queries; no second grid or particle proxy is needed.
    // Surface FIRST: it writes depth, and the volume pass depth-tests its
    // first-contribution depth (gl_FragDepth) against it. Drawn the other
    // way round the volume writes no depth, so the SDF/proxy surface
    // painted over gas standing in front of it.
    recordMaterialPreviewSdfSurfacePass(cmd, viewProj, view, sceneWidth,
                                        sceneHeight, false);
    recordMaterialPreviewVolumePass(cmd, viewProj, view, sceneWidth,
                                    sceneHeight, false);
  }
  markRasterStage(
      cmd, RasterStage::VolumeSdf,
      (useMaterialPreview && !m_materialPreviewTransmission) ||
          (!hdrPassActive && (m_viewportMode == ViewportMode::Solid ||
                              m_viewportMode == ViewportMode::Matcap)));

  // ======================================================================
  // HDR -> POST -> LDR gecisi
  // ======================================================================
  // *** Buradan asagisi DISPLAY-REFERRED: izgara, sac, partikul ve edit
  //   overlay yazili son renklerini yazar. Onlari HDR hedefte birakip
  //   tonemap'ten gecirmek renklerini kaydirirdi (izgara yikanir, secim
  //   turuncusu solar). Bu yuzden post TAM BURADA kosar.
  // ** Transmission replay post'tan ONCE: kirilma sahnenin HDR anlik
  //   goruntusunu ORNEKLIYOR. Post'tan sonra kosarsa kirpilmis, tonemap
  //   edilmis bir goruntuden kirilma hesaplar ve cam icindeki parlak arka
  //   plan duz beyaza yapisir.
  if (hdrPassActive) {
    vkCmdEndRenderPass(cmd);

    // ★★★★★ Yansima TAM BURADA: ana gecis kapandi (G-buffer yazildi) ve
    //   transmission replay henuz kosmadi. Ikisinin arasi zorunlu:
    //   - ONCESI olamaz, cunku G-buffer'i yazan gecis henuz bitmemistir.
    //     Screen GI'in yerinde kosmak tam olarak bu yuzden imkansiz.
    //   - SONRASI olmamali, cunku cam sahnenin HDR anlik goruntusunu
    //     ORNEKLIYOR; yansima replay'den sonra eklenirse camin icindeki
    //     metal yansimasiz gorunur ve sebebi camda aranir.
    // ★ Iki yarisini gecisin KENDISI isaretler (trace + filter), cunku
    //   yalnizca o hangisinin gercekten kaydedildigini bilir.
    recordReflectionPass(cmd, viewProj, view, sceneWidth, sceneHeight);
    if (!m_reflectionRecordedLastFrame) {
      markRasterStage(cmd, RasterStage::Reflection, false);
      markRasterStage(cmd, RasterStage::ReflectionFilter, false);
    }

    // ★★★★★ Kapi artik "kaynak kuruldu mu" degil "ISI VAR MI". Eskisi
    //   butun sahneyi HER material karesinde ikinci kez cizdiriyordu;
    //   olculdu 2026-09-09: 160,9 ms, karenin %40'i, camsiz bir bitki
    //   sahnesinde ekranda sifir fark. Atlandiginda anlik goruntu bir kez
    //   temizlenir -- tuketici 17/18'i kosulsuz ornekliyor.
    const bool transmissionWork = materialPreviewTransmissionHasWork();
    if (transmissionWork) {
      recordMaterialPreviewTransmissionPass(cmd, viewProj, view, sceneWidth,
                                            sceneHeight);
    } else {
      initMaterialPreviewTransmissionSnapshot(cmd);
    }
    markRasterStage(cmd, RasterStage::Transmission, transmissionWork);
    TransientVfxRaster::record(
        this, m_device->getDevice(), m_device->getPhysicalDevice(), cmd, shaderDir,
        m_interactiveViewport.hdrColorImage.image,
        m_interactiveViewport.hdrColorImage.view, m_interactiveViewport.depthImage.image,
        m_interactiveViewport.depthImage.view, {sceneWidth, sceneHeight},
        VK_FORMAT_R16G16B16A16_SFLOAT, viewProj, m_camera.origin, vfxFrame, m_cachedLights,
        useRasterFsr || (m_taaEnabled && m_interactiveViewport.taaPipeline != VK_NULL_HANDLE));
    markRasterStage(cmd, RasterStage::TransientVfx, !vfxFrame.empty());

    // W2a: the water is lit by what RayFusion's surfaces are lit by - the
    // directional light as colour x intensity (no floor: a set sun is dark)
    // and the prefiltered environment (HDRI or the baked Physical Sky), so a
    // sunset reddens the sea and the terrain together.
    auto resolveWaterSky = [&]() {
      Water::WaterSkyLighting sky;
      uint32_t gpuLightIndex = 0; // position among visible lights, as setLights uploads them
      for (const auto& l : m_cachedLights) {
        if (!l || !l->visible) continue;
        const uint32_t lightIndex = gpuLightIndex++;
        if (l->type() == LightType::Directional && l->intensity > 0.0f) {
          Vec3 d = -l->direction;
          const float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
          if (len > 1e-4f) {
            sky.sunDir = Vec3(d.x / len, d.y / len, d.z / len);
            const float i = std::isfinite(l->intensity) ? (std::min)(l->intensity, 1e6f) : 0.0f;
            sky.sunRadiance = Vec3((std::max)(l->color.x, 0.0f) * i,
                                   (std::max)(l->color.y, 0.0f) * i,
                                   (std::max)(l->color.z, 0.0f) * i);
            waterSunCascades(lightIndex, sky);
            break;
          }
        }
      }
      // Cloud shadow map of this frame, under the material shader's conditions.
      if (cloudRasterWritten() && m_cloudRtRendering && m_cloudShadowBound &&
          m_cloudBoundPreviewSet == m_interactiveViewport.materialPreviewDescSet &&
          m_device->m_cloudShadowMap.view) {
        sky.cloudShadowMap = m_device->m_cloudShadowMap.view;
        sky.cloudShadowSampler = m_device->m_cloudShadowMap.sampler;
        sky.cloudShadowCenter[0] = m_cloudRasterPrev.shadowCenter[0];
        sky.cloudShadowCenter[1] = m_cloudRasterPrev.shadowCenter[1];
        sky.cloudShadowExtent = kCloudShadowExtentM;
      }
      float worldColor[4], worldParams[4], worldSun[4], atmA[4], atmB[4];
      packPreviewWorldUniforms(worldColor, worldParams, worldSun, atmA, atmB);
      MaterialPreviewIblStatus ibl;
      VkImageView envView = VK_NULL_HANDLE;
      VkSampler envSampler = VK_NULL_HANDLE;
      if (getMaterialPreviewIblStatus(ibl) && ibl.ready &&
          getMaterialPreviewEnvRadiance(envView, envSampler)) {
        // Same scale and UV the material shader applies to worldPrefiltered.
        sky.envView = envView;
        sky.envSampler = envSampler;
        sky.envIntensity = m_cachedWorld.mode == WORLD_MODE_HDRI
            ? (std::max)(worldParams[1], 0.0f) : 1.0f;
        sky.envRotation = worldParams[0];
        sky.envMaxLod = 8.0f; // kPrefilterMipCount - 1, roughness * 8 in the material shader
        sky.source = "ibl";
      } else if (m_cachedWorld.mode == WORLD_MODE_COLOR) {
        const float w = (std::max)(worldColor[3], 0.0f);
        sky.fallbackSky = Vec3(worldColor[0] * w, worldColor[1] * w, worldColor[2] * w);
        sky.source = "color";
      } else {
        // HDRI / Physical Sky whose prefilter is not ready yet (first frames,
        // missing IBL shader): a dim neutral sky that follows the sun, not a
        // daylight gradient that ignores it.
        const float day = (std::clamp)(sky.sunDir.y * 4.0f + 0.05f, 0.02f, 1.0f);
        sky.fallbackSky = Vec3(0.30f * day, 0.42f * day, 0.60f * day);
        sky.source = "fallback";
      }
      return sky;
    };

    // Living World R1: before the water, so that water covers and refracts insects.
    if (drawFauna) {
      Fauna::Render::Target insects;
      insects.color = m_interactiveViewport.hdrColorImage.view;
      insects.motion = m_interactiveViewport.objectPreviousClipImage.view;
      if (m_faunaMotionActive) {
        insects.current = &viewProjUnjittered;
        if (m_taaHasPrevViewProj && m_taaPrevDValid) {
          insects.previous = &m_taaPrevViewProj;
        }
      }
      insects.coverageFrame = m_taaEnabled ? m_taaFrameIndex : 0;
      insects.depth = m_interactiveViewport.depthImage.view;
      insects.image = {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
      insects.scene = {sceneWidth, sceneHeight};
      Fauna::Render::record(this, m_device->getDevice(), m_device->getPhysicalDevice(), cmd,
                            shaderDir, insects, viewProj, m_camera.origin, resolveWaterSky());
    }

    // One draw for every path (W2b): with the frame's jittered matrix, before
    // TAA / FSR, so water edges are anti-aliased and its motion is known.
    m_waterTemporalWritten = false;
    if (!Water::WaterWorld::global().bodies().empty() &&
        Water::WaterVulkanRenderer::global().isReady()) {
      const Water::WaterSkyLighting waterSky = resolveWaterSky();
      float waterViewProj[16], motionViewProj[16], prevViewProj[16];
      for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
          waterViewProj[c * 4 + r] = viewProj.m[r][c];
          motionViewProj[c * 4 + r] = viewProjUnjittered.m[r][c];
          prevViewProj[c * 4 + r] = m_taaPrevViewProj.m[r][c];
        }
      }
      Water::WaterTemporalTargets temporal;
      temporal.motionView = m_interactiveViewport.objectPreviousClipImage.view;
      temporal.reactiveView = m_interactiveViewport.waterReactiveImage.view;
      // The condition under which TAA and FSR trust the scene's motion vectors.
      temporal.motionHoldsScene = m_faunaMotionActive ||
          (m_rasterPreviousClipStored && hdrNeedObjectMotion &&
           m_rasterUseGlobalInstBuffer &&
           (!m_rasterGlobalInstBuf || m_rasterGlobalInstBuf->hasMotion()));
      temporal.viewProjUnjittered = motionViewProj;
      temporal.prevViewProjUnjittered =
          (m_taaHasPrevViewProj && m_taaPrevDValid) ? prevViewProj : nullptr;
      m_waterTemporalWritten = Water::WaterVulkanRenderer::global().recordSurfaceDrawPass(
          cmd, m_interactiveViewport.hdrColorImage.image,
          m_interactiveViewport.hdrColorImage.view,
          m_interactiveViewport.depthImage.image,
          m_interactiveViewport.depthImage.view,
          (uint32_t)sceneWidth, (uint32_t)sceneHeight,
          m_camera.origin, waterViewProj, waterSky, temporal, 0.01f, 1000000.0f);
    }
    markRasterStage(cmd, RasterStage::WaterSurface, m_waterTemporalWritten);

    // Build conservative Hi-Z max-depth pyramid for NEXT frame's GPU occlusion culling.
    const uint32_t megaMeshlets =
        m_meshletMegaBuffer ? m_meshletMegaBuffer->stats().resident_meshlets : 0u;
    const bool hizPolicyAllows =
        LowPowerGpuPolicy::instance().shouldBuildHiZ(m_rasterInstances.size(), megaMeshlets);
    LowPowerGpuPolicy::instance().noteHiZSkipped(!hizPolicyAllows);
    if (hizPolicyAllows &&
        static_cast<const IBackend*>(this)->rasterHiZOcclusionAllowed() && !m_camera.orthographic &&
        m_interactiveViewport.depthImage.image && m_interactiveViewport.depthImage.view) {
      if (!m_rasterHiZ) {
        m_rasterHiZ = std::make_unique<RasterHiZPyramid>();
      }
      if (m_rasterHiZ->ensure(*m_device, shaderDir,
                              static_cast<uint32_t>(sceneWidth),
                              static_cast<uint32_t>(sceneHeight))) {
        m_rasterHiZ->recordBuild(cmd, m_interactiveViewport.depthImage.image,
                                 m_interactiveViewport.depthImage.view,
                                 static_cast<uint32_t>(sceneWidth),
                                 static_cast<uint32_t>(sceneHeight));
        m_rasterHiZPrevViewProj = viewProjUnjittered;
        m_rasterHiZPrevW = static_cast<uint32_t>(sceneWidth);
        m_rasterHiZPrevH = static_cast<uint32_t>(sceneHeight);
        m_rasterHiZHasPrev = true;
      }
    } else if (m_rasterHiZ) {
      // Policy change only. The depth view is still alive and may be in flight.
      m_rasterHiZHasPrev = false;
    }

    // The Hi-Z pyramid above must not see the water (it would cull what is
    // submerged); everything below must: TAA, FSR, fog, clouds and DoF.
    if (m_waterTemporalWritten) {
      Water::WaterVulkanRenderer::global().recordDepthMerge(
          cmd, m_interactiveViewport.depthImage.view,
          (uint32_t)sceneWidth, (uint32_t)sceneHeight, m_camera.origin, 0.01f,
          useRasterFsr ? "fsr" : (m_taaEnabled ? "taa" : "none"));
    }

    // Update two-tier spatial residency manager with current camera pose.
    {
      static uint64_t s_residencyFrame = 0;
      const Vec3 fwd = m_camera.lookAt - m_camera.origin;
      Streaming::ResidencyManager::instance().updateCamera(
          m_camera.origin.x, m_camera.origin.y, m_camera.origin.z,
          fwd.x, fwd.y, fwd.z, ++s_residencyFrame);
    }

    // ★★★★★ TAA post'tan ONCE. Sira zorunlu: DoF ve tonemap goruntuyu
    //   bulanistirip sikistirir; gecmis kareyi ondan SONRA hizalamak,
    //   hizalanacak keskin ozelligi silmis olmakla ayni sey. Cozulmus kare
    //   post'un okudugu HDR hedefine geri kopyalanir, yani post'un
    //   descriptor'i TAA'nin acik/kapali olmasindan etkilenmez.
    bool taaRan = false;
    if (useRasterFsr && recordRasterFsr(cmd, usingFrameRing, fsrJitter)) {
      advanceRasterTemporalCamera(viewProjUnjittered);
      // FSR output is unjittered and display-sized. LDR overlays (grid,
      // hair, particles, gizmos, selection) drawn after it must not carry
      // the render-pixel jitter: at reduced scale it spans several
      // display pixels and the overlays would shimmer.
      proj = projUnjittered;
      viewProj = viewProjUnjittered;
    } else if (m_taaEnabled &&
               ensureRasterTaaResources((uint32_t)width, (uint32_t)height)) {
      taaRan = true;
      recordRasterTaaPass(cmd, (uint32_t)width, (uint32_t)height,
                          viewProjUnjittered.inverse());
      advanceRasterTemporalCamera(viewProjUnjittered);
    } else {
      // TAA yoksa gecmis de yok: bir sonraki acilista eski bir matrisle
      // hizalamaya calismak sessiz bir hayalet uretirdi.
      m_taaHasPrevViewProj = false;
      m_taaFrameIndex = 0;
    }
    markRasterStage(cmd, RasterStage::Taa, taaRan);
    // Aerial perspective + height fog froxel: same shader and parameter
    // block as the Vulkan RT backend, built from the same image-plane
    // formula (AerialFroxelParams.h), recorded here so the post pass below
    // reads this frame's atlas and the previous frame's reads are fenced.
    m_aerialFroxelActive = false;
    bool lightVolume = false;
    if (!m_camera.orthographic && !LowPowerGpuPolicy::instance().isCompatActive()) {
      const CameraImagePlane plane =
          makeCameraImagePlane(m_camera, (float)width / (float)height, 1.0f);
      if (syncAerialFroxel(plane, /*world_buffer_reads_flag=*/false))
        m_device->recordAerialFroxelPass(cmd);
      // Sun-shadowed near part of the same medium (docs/dev/VOLUMETRIC_LIGHT.md).
      // Same light, cascades and cloud shadow as the water: one resolver.
      if (m_aerialFroxelActive) {
        const bool lutLit = m_cachedWorld.mode == WORLD_MODE_NISHITA && m_atmosphereLutReady;
        VolumetricLight::global().record(
            cmd, *m_device, shaderDir, makeAerialFroxelParamsGPU(m_cachedWorld, plane, lutLit),
            resolveWaterSky(), m_cloudDrift);
        lightVolume = true;
      }
    }
    if (!lightVolume) VolumetricLight::global().skip("no_aerial_froxel");
    markRasterStage(cmd, RasterStage::AerialFroxel, m_aerialFroxelActive);
    if (particlesCompacted) {
      makeParticleBillboardCompactionVisible(cmd);
    }
    bool waterUnderwaterRan = false;
    if (!Water::WaterWorld::global().bodies().empty() &&
        Water::WaterVulkanRenderer::global().isReady()) {
      // After the upscale the HDR and depth images hold the display extent.
      waterUnderwaterRan = Water::WaterVulkanRenderer::global().recordUnderwaterPass(
          cmd, m_interactiveViewport.hdrColorImage.image,
          m_interactiveViewport.hdrColorImage.view,
          m_interactiveViewport.depthImage.image,
          m_interactiveViewport.depthImage.view,
          (uint32_t)width, (uint32_t)height,
          m_camera.origin, 0.01f, 1000000.0f);
    }
    markRasterStage(cmd, RasterStage::WaterUnderwater, waterUnderwaterRan);
    const bool postOpenedLdrPass = recordRasterPostPass(
        cmd, (uint32_t)width, (uint32_t)height, viewport, scissor);
    markRasterStage(cmd, RasterStage::Post, true);

    if (!postOpenedLdrPass) {
      VkRenderPassBeginInfo ldrRPBI{};
      ldrRPBI.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
      ldrRPBI.renderPass = m_interactiveViewport.renderPassLoad;
      ldrRPBI.framebuffer = m_interactiveViewport.framebuffer;
      ldrRPBI.renderArea.offset = {0, 0};
      ldrRPBI.renderArea.extent = {(uint32_t)width, (uint32_t)height};
      // LOAD varyanti: temizleme YOK, post'un yazdigi kare korunur.
      ldrRPBI.clearValueCount = 0;
      vkCmdBeginRenderPass(cmd, &ldrRPBI, VK_SUBPASS_CONTENTS_INLINE);
      vkCmdSetViewport(cmd, 0, 1, &viewport);
      vkCmdSetScissor(cmd, 0, 1, &scissor);
    }
  }

#ifndef RT_PLAYER
  const int activeGridPlane = m_camera.gridPlane;
  float viewScale;
  if (m_camera.orthographic) {
    viewScale = (m_camera.orthoHeight > 1e-4f) ? m_camera.orthoHeight : 10.0f;
  } else {
    // Use the camera's perpendicular distance to the active grid plane.
    // This is much more stable than orbit distance (origin-lookAt) because:
    //  - It doesn't change during pan (camera slides parallel to the grid)
    //  - It changes smoothly during orbit/zoom
    //  - It reflects the actual visible grid extent
    float planeDist;
    switch (activeGridPlane) {
    case 1:
      planeDist = std::abs(m_camera.origin.z);
      break; // XY plane
    case 2:
      planeDist = std::abs(m_camera.origin.x);
      break; // YZ plane
    default:
      planeDist = std::abs(m_camera.origin.y);
      break; // XZ floor
    }
    // Scale by FOV so wider lenses get coarser grid (more visible area)
    const float fovRad =
        (m_camera.fov > 1.0f ? m_camera.fov : 60.0f) * 3.14159265f / 180.0f;
    const float fovScale =
        2.0f * std::tan(fovRad * 0.5f); // visible height at unit distance
    viewScale = planeDist * fovScale;
    // Fallback: when camera is ON the grid plane (planeDist ≈ 0), use orbit
    // distance
    if (viewScale < 0.5f) {
      const float orbitDist = (m_camera.origin - m_camera.lookAt).length();
      viewScale = (std::max)(orbitDist * fovScale, 1.0f);
    }
  }
  // Finer 1-2-5 sub-steps to reduce visible grid "pop" (max ratio ≈ 1.5×).
  auto niceStep = [](float x) -> float {
    if (x <= 1e-6f)
      return 1.0f;
    const float p = std::pow(10.0f, std::floor(std::log10(x)));
    const float n = x / p; // 1..10
    float m;
    if (n < 1.25f)
      m = 1.0f;
    else if (n < 1.75f)
      m = 1.5f;
    else if (n < 2.5f)
      m = 2.0f;
    else if (n < 4.0f)
      m = 3.0f;
    else if (n < 6.0f)
      m = 5.0f;
    else if (n < 8.5f)
      m = 7.0f;
    else
      m = 10.0f;
    return m * p;
  };
  // Hysteresis: only switch spacing when the new value differs by >15%
  // from the currently built spacing. This prevents rapid flip-flopping
  // at the boundary of two nice-step buckets during camera pan.
  float candidateSpacing = niceStep(viewScale * 0.1f);
  const float builtSpacing = m_interactiveViewport.gridBuiltSpacing;
  if (builtSpacing > 0.0f) {
    const float ratio = candidateSpacing / builtSpacing;
    if (ratio > 0.87f && ratio < 1.15f) {
      candidateSpacing = builtSpacing; // keep current
    }
  }
  const float gridSpacing = candidateSpacing;

  // The grid stays ORIGIN-centred (the world axes are the visual anchor), but
  // its extent must not be cropped to the zoom alone: gridHalf ~ viewScale
  // meant a floor close-up far from the origin shrank the patch away from under
  // the camera and the grid seemed to vanish. The camera's planar distance from
  // the origin now sets a lower bound on the extent instead.
  float camU, camV;
  switch (activeGridPlane) {
  case 1:
    camU = m_camera.origin.x;
    camV = m_camera.origin.y;
    break; // XY (Front/Back)
  case 2:
    camU = m_camera.origin.z;
    camV = m_camera.origin.y;
    break; // YZ (Left/Right)
  default:
    camU = m_camera.origin.x;
    camV = m_camera.origin.z;
    break; // XZ floor
  }
  const float camPlanarDist = (std::max)(std::abs(camU), std::abs(camV));
  // User knob: scales the fog horizon (and with it the built extents below).
  // Growth re-triggers a rebuild via extentStale; shrink may keep oversized
  // geometry, which the draw-side fade bands simply dissolve earlier.
  const float gridFadeScale =
      std::clamp(::render_settings.grid_fade_distance, 0.25f, 4.0f);
  // 16x viewScale: the major lattice must reach past the fade horizon (~19x
  // viewScale, see drawSeg fade bands below) so lines dissolve into the fog
  // instead of ending at a visible geometric edge. With the 1.25x build margin
  // the edge sits at >=20x viewScale.
  const float requiredHalf = viewScale * 16.0f * gridFadeScale + camPlanarDist;
  // Minor (fine) lattice is camera-centred (see rebuild below); snap its centre
  // to the major (10x) lattice so minor lines always land on the global grid as
  // the patch follows the camera.
  const float coarseSpacing = gridSpacing * 10.0f;
  const float fineCenterU = std::round(camU / coarseSpacing) * coarseSpacing;
  const float fineCenterV = std::round(camV / coarseSpacing) * coarseSpacing;
  // Hysteresis: rebuild when the camera outgrows the built extent, or when the
  // built extent is so oversized (>2.5x) that the grid should shrink back.
  // The 1.25x build margin below keeps small camera moves from re-triggering
  // this every frame.
  const bool extentStale =
      requiredHalf > m_interactiveViewport.gridBuiltHalf ||
      requiredHalf < m_interactiveViewport.gridBuiltHalf * 0.4f;

  // A grid nobody can see is not rebuilt. The rebuild drains every in-flight
  // frame and recreates two buffers, and it re-triggers each time the camera
  // crosses a coarse lattice cell -- cells that shrink as the camera nears
  // the floor. In the Player (grid_opacity is 0 there) that was a full-frame
  // stall every few frames of close-up camera motion, for invisible lines.
  const bool gridVisible = ::render_settings.grid_opacity > 0.0f;
  if (gridVisible &&
      (!m_interactiveViewport.gridVertexBuffer.buffer ||
       m_interactiveViewport.gridBuiltPlane != activeGridPlane ||
       m_interactiveViewport.gridBuiltSpacing != gridSpacing ||
       m_interactiveViewport.gridBuiltCenterU != fineCenterU ||
       m_interactiveViewport.gridBuiltCenterV != fineCenterV || extentStale)) {
    drainInteractiveViewportInFlight("grid_rebuild");
    if (m_interactiveViewport.gridVertexBuffer.buffer) {
      m_device->destroyBuffer(m_interactiveViewport.gridVertexBuffer);
      m_interactiveViewport.gridVertexBuffer = {};
    }
    if (m_interactiveViewport.gridNormalBuffer.buffer) {
      m_device->destroyBuffer(m_interactiveViewport.gridNormalBuffer);
      m_interactiveViewport.gridNormalBuffer = {};
    }

    // Two-tier lattice. MINOR lines (current spacing) only span the visible
    // area around the camera footprint — building them across the whole
    // extended extent made distant lines collapse below a pixel and moiré badly
    // in perspective (especially at 720p, no MSAA). MAJOR lines (10x spacing,
    // 10x thickness = every 10th minor) span the full extent from the origin
    // out past the camera, so the far field stays referenced with far fewer,
    // fatter lines. Axes are unchanged (origin-anchored, full extent). 25%
    // growth margin so small camera moves don't immediately re-trigger a
    // rebuild.
    const float desiredHalf = requiredHalf * 1.25f;
    const int coarseEachSide =
        std::clamp((int)std::ceil(desiredHalf / coarseSpacing), 4, 2048);
    const float gridHalf = coarseSpacing * (float)coarseEachSide;
    // 18x viewScale: minor lines reach well past the working area (10x still
    // read as an early cutoff); the distance fade below dissolves them before
    // the geometric edge and before they collapse sub-pixel and moiré (~40x
    // viewScale at 720p).
    const int fineEachSide = std::clamp(
        (int)std::ceil((viewScale * 18.0f * gridFadeScale) / gridSpacing), 10,
        1024);
    const float fineHalf = gridSpacing * (float)fineEachSide;
    const float step = gridSpacing;
    const float thin =
        gridSpacing *
        0.008f; // thicker so 720p (no MSAA) doesn't break lines up
    const float coarseThin = coarseSpacing * 0.008f;
    const float axisThin = gridSpacing * 0.022f;

    // Plane basis: ax = horizontal axis, ay = vertical axis, nrm = plane
    // normal.
    Vec3 ax, ay, nrm;
    switch (activeGridPlane) {
    case 1:
      ax = Vec3(1, 0, 0);
      ay = Vec3(0, 1, 0);
      nrm = Vec3(0, 0, 1);
      break; // XY (Front/Back)
    case 2:
      ax = Vec3(0, 0, 1);
      ay = Vec3(0, 1, 0);
      nrm = Vec3(1, 0, 0);
      break; // YZ (Left/Right)
    default:
      ax = Vec3(1, 0, 0);
      ay = Vec3(0, 0, 1);
      nrm = Vec3(0, 1, 0);
      break; // XZ (Top/Persp floor)
    }
    const Vec3 nOff =
        nrm *
        (gridSpacing * 0.0002f); // lift axis lines so they win the depth test

    std::vector<float> positions, normals;
    auto addLineQuad = [&](Vec3 a, Vec3 b, Vec3 widthDir) {
      Vec3 w = widthDir;
      Vec3 p0 = a - w, p1 = a + w, p2 = b + w, p3 = b - w;
      Vec3 n = nrm;
      // Emit triangles (front-facing) and their reversed winding (back-facing)
      for (const Vec3 &p : {p0, p1, p2, p0, p2, p3, p2, p1, p0, p3, p2, p0}) {
        positions.push_back(p.x);
        positions.push_back(p.y);
        positions.push_back(p.z);
        normals.push_back(n.x);
        normals.push_back(n.y);
        normals.push_back(n.z);
      }
    };

    // Major lattice (full extent, origin-centred; i==0 is covered by the axis
    // quads). Kept in its own segment so it can fade at the far horizon while
    // the minor lattice fades earlier (separate fade bands per drawSeg call).
    uint32_t segMajorStart = 0;
    for (int i = -coarseEachSide; i <= coarseEachSide; ++i) {
      if (i == 0)
        continue;
      const float u = coarseSpacing * (float)i;
      addLineQuad(ax * u - ay * gridHalf, ax * u + ay * gridHalf,
                  ax * coarseThin);
    }
    for (int i = -coarseEachSide; i <= coarseEachSide; ++i) {
      if (i == 0)
        continue;
      const float v = coarseSpacing * (float)i;
      addLineQuad(ay * v - ax * gridHalf, ay * v + ax * gridHalf,
                  ay * coarseThin);
    }
    uint32_t segMajorCount = (uint32_t)(positions.size() / 3) - segMajorStart;

    // Minor lattice (visible area, centred on the camera footprint snapped to
    // the major lattice — every 10th index lands on a major line / the axes and
    // is skipped).
    uint32_t segMinorStart = (uint32_t)(positions.size() / 3);
    for (int i = -fineEachSide; i <= fineEachSide; ++i) {
      if (((int)std::lround(fineCenterU / step) + i) % 10 == 0)
        continue;
      const float u = fineCenterU + step * (float)i;
      addLineQuad(ax * u + ay * (fineCenterV - fineHalf),
                  ax * u + ay * (fineCenterV + fineHalf), ax * thin);
    }
    for (int i = -fineEachSide; i <= fineEachSide; ++i) {
      if (((int)std::lround(fineCenterV / step) + i) % 10 == 0)
        continue;
      const float v = fineCenterV + step * (float)i;
      addLineQuad(ay * v + ax * (fineCenterU - fineHalf),
                  ay * v + ax * (fineCenterU + fineHalf), ay * thin);
    }
    uint32_t segMinorCount = (uint32_t)(positions.size() / 3) - segMinorStart;

    uint32_t segAxisUStart = (uint32_t)(positions.size() / 3);
    addLineQuad(nOff, ax * gridHalf + nOff, ay * axisThin);
    uint32_t segAxisUCount = (uint32_t)(positions.size() / 3) - segAxisUStart;

    uint32_t segAxisVStart = (uint32_t)(positions.size() / 3);
    addLineQuad(nOff, ay * gridHalf + nOff, ax * axisThin);
    uint32_t segAxisVCount = (uint32_t)(positions.size() / 3) - segAxisVStart;

    uint32_t segNegStart = (uint32_t)(positions.size() / 3);
    addLineQuad(ax * -gridHalf + nOff, nOff, ay * thin);
    addLineQuad(ay * -gridHalf + nOff, nOff, ax * thin);
    uint32_t segNegCount = (uint32_t)(positions.size() / 3) - segNegStart;

    m_interactiveViewport.gridBuiltPlane = activeGridPlane;
    m_interactiveViewport.gridBuiltSpacing = gridSpacing;
    // Store the UNCLAMPED target so a hit line-cap doesn't re-trigger a rebuild
    // every frame.
    m_interactiveViewport.gridBuiltHalf = (std::max)(gridHalf, desiredHalf);
    m_interactiveViewport.gridBuiltCenterU = fineCenterU;
    m_interactiveViewport.gridBuiltCenterV = fineCenterV;
    m_interactiveViewport.gridBuiltFineHalf = fineHalf;

    m_interactiveViewport.gridVertexCount = (uint32_t)(positions.size() / 3);
    m_interactiveViewport.gridSegments[0] = segMajorStart;
    m_interactiveViewport.gridSegments[1] = segMajorCount;
    m_interactiveViewport.gridSegments[2] = segMinorStart;
    m_interactiveViewport.gridSegments[3] = segMinorCount;
    m_interactiveViewport.gridSegments[4] = segAxisUStart;
    m_interactiveViewport.gridSegments[5] = segAxisUCount;
    m_interactiveViewport.gridSegments[6] = segAxisVStart;
    m_interactiveViewport.gridSegments[7] = segAxisVCount;
    m_interactiveViewport.gridSegments[8] = segNegStart;
    m_interactiveViewport.gridSegments[9] = segNegCount;

    // if (segAxisVCount > 0) {
    //     std::string sample = "[Grid] +Z sample:";
    //     uint32_t vstart = segAxisVStart * 3;
    //     uint32_t vend = (std::min)((uint32_t)positions.size(), vstart +
    //     (std::min)(segAxisVCount, (uint32_t)6) * 3u); for (uint32_t vi =
    //     vstart; vi + 2 < vend; vi += 3) {
    //         sample += " (" + std::to_string(positions[vi]) + "," +
    //         std::to_string(positions[vi+1]) + "," +
    //         std::to_string(positions[vi+2]) + ")";
    //     }
    //     SCENE_LOG_INFO(sample);
    // }

    VulkanRT::BufferCreateInfo vci{};
    vci.size = positions.size() * sizeof(float);
    vci.usage = VulkanRT::BufferUsage::VERTEX |
                VulkanRT::BufferUsage::TRANSFER_DST |
                VulkanRT::BufferUsage::STORAGE;
    vci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    vci.category = VulkanRT::VramCategory::Geometry;
    m_interactiveViewport.gridVertexBuffer = m_device->createBuffer(vci);
    if (m_interactiveViewport.gridVertexBuffer.buffer) {
      m_device->uploadBuffer(m_interactiveViewport.gridVertexBuffer,
                             positions.data(), vci.size, 0);
    }

    VulkanRT::BufferCreateInfo nci{};
    nci.size = normals.size() * sizeof(float);
    nci.usage = VulkanRT::BufferUsage::VERTEX |
                VulkanRT::BufferUsage::TRANSFER_DST |
                VulkanRT::BufferUsage::STORAGE;
    nci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    nci.category = VulkanRT::VramCategory::Geometry;
    m_interactiveViewport.gridNormalBuffer = m_device->createBuffer(nci);
    if (m_interactiveViewport.gridNormalBuffer.buffer) {
      m_device->uploadBuffer(m_interactiveViewport.gridNormalBuffer,
                             normals.data(), nci.size, 0);
    }
  }

  if (m_interactiveViewport.gridVertexBuffer.buffer &&
      m_interactiveViewport.gridNormalBuffer.buffer &&
      m_interactiveViewport.identityInstanceBuffer.buffer &&
      m_interactiveViewport.gridVertexCount > 0) {
    // SurfaceSDF also records in the Solid/Matcap render pass and leaves its
    // own fullscreen pipeline bound. Grid drawing must restore the solid
    // pipeline explicitly in every shading mode.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      m_interactiveViewport.solidPipeline);
    if (m_interactiveViewport.matcapDescSet != VK_NULL_HANDLE) {
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              m_interactiveViewport.pipelineLayout, 0, 1,
                              &m_interactiveViewport.matcapDescSet, 0, nullptr);
    }
    Matrix4x4 identity = Matrix4x4::identity();
    Matrix4x4 gridMvp = proj * view;

    VkBuffer gridBufs[3] = {
        m_interactiveViewport.gridVertexBuffer.buffer,
        m_interactiveViewport.gridNormalBuffer.buffer,
        m_interactiveViewport.identityInstanceBuffer.buffer};
    VkDeviceSize gridOff[3] = {0, 0, 0};
    vkCmdBindVertexBuffers(cmd, 0, 3, gridBufs, gridOff);

    // Distance fade is measured IN-PLANE from the built minor-patch centre (not
    // 3D camera distance — that would wipe the whole grid in ortho, where the
    // camera sits far away).
    Vec3 fadeAx, fadeAy;
    switch (m_interactiveViewport.gridBuiltPlane) {
    case 1:
      fadeAx = Vec3(1, 0, 0);
      fadeAy = Vec3(0, 1, 0);
      break; // XY
    case 2:
      fadeAx = Vec3(0, 0, 1);
      fadeAy = Vec3(0, 1, 0);
      break; // YZ
    default:
      fadeAx = Vec3(1, 0, 0);
      fadeAy = Vec3(0, 0, 1);
      break; // XZ
    }
    const Vec3 fadeCenter = fadeAx * m_interactiveViewport.gridBuiltCenterU +
                            fadeAy * m_interactiveViewport.gridBuiltCenterV;
    // Minor lines dissolve just inside their built extent so the geometric edge
    // is never visible; majors/axes fog out at the far horizon (kept below the
    // >=20x viewScale major-lattice edge guaranteed by requiredHalf above). The
    // built extent caps the minor band because shrinking grid_fade_distance
    // doesn't shrink already-built geometry.
    const float gridOpacity =
        std::clamp(::render_settings.grid_opacity, 0.0f, 1.0f);
    const float builtCoarse = m_interactiveViewport.gridBuiltSpacing * 10.0f;
    const float minorGeomLimit =
        (std::max)(m_interactiveViewport.gridBuiltFineHalf - 2.0f * builtCoarse,
                   builtCoarse);
    const float minorFadeEnd =
        (std::min)(minorGeomLimit, viewScale * 16.0f * gridFadeScale);
    const float minorFadeStart = minorFadeEnd * 0.45f;
    const float majorFadeStart = viewScale * 12.0f * gridFadeScale;
    const float majorFadeEnd = viewScale * 19.0f * gridFadeScale;

    auto drawSeg = [&](uint32_t first, uint32_t count, float r, float g,
                       float b, float fadeStart, float fadeEnd) {
      if (!count)
        return;
      SolidPushConstants gp{};
      matrixToGL(gridMvp, gp.viewProj);
      matrixToGL(identity, gp.view);
      gp.useMatcap = -1;
      gp.overrideR = r;
      gp.overrideG = g;
      gp.overrideB = b;
      gp.fadeCenterX = fadeCenter.x;
      gp.fadeCenterY = fadeCenter.y;
      gp.fadeCenterZ = fadeCenter.z;
      gp.fadeStart = fadeStart;
      gp.fadeEnd = fadeEnd;
      gp.overrideA = gridOpacity;
      vkCmdPushConstants(cmd, m_interactiveViewport.pipelineLayout,
                         VK_SHADER_STAGE_VERTEX_BIT |
                             VK_SHADER_STAGE_FRAGMENT_BIT,
                         0, sizeof(SolidPushConstants), &gp);
      vkCmdDraw(cmd, count, 1, first, 0);
    };

    if (gridOpacity > 0.01f) {
      const auto *segments = m_interactiveViewport.gridSegments;
      drawSeg(segments[2], segments[3], 0.38f, 0.38f, 0.38f, minorFadeStart,
              minorFadeEnd); // minor lattice
      drawSeg(segments[0], segments[1], 0.38f, 0.38f, 0.38f, majorFadeStart,
              majorFadeEnd); // major lattice
      drawSeg(segments[4], segments[5], 0.75f, 0.15f, 0.15f, majorFadeStart,
              majorFadeEnd); // +X axis
      // TEMP: brighten +Z axis for debugging
      drawSeg(segments[6], segments[7], 0.20f, 0.45f, 0.95f, majorFadeStart,
              majorFadeEnd); // +Z axis
      drawSeg(segments[8], segments[9], 0.30f, 0.30f, 0.30f, majorFadeStart,
              majorFadeEnd); // negative axes
    }
  }

  // --- Hair fiber material (display pass, shared post color transform) ---
  if (hairShadingReady && m_interactiveViewport.hairLineVertexBuffer.buffer &&
      m_interactiveViewport.hairLineVertexCount > 0) {
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,m_interactiveViewport.hairLinePipeline);
    Hair::RasterShading::Push hp{};
    matrixToGL(viewProj,hp.viewProj);
    const Vec3 eye=m_camera.orthographic?(m_camera.origin-m_camera.lookAt).normalize():m_camera.origin;
    hp.camera[0]=eye.x;hp.camera[1]=eye.y;hp.camera[2]=eye.z;hp.camera[3]=m_camera.orthographic?1.f:0.f;
    hp.lightingMode=useMaterialPreview?1u+static_cast<uint32_t>(CharacterStudio::lighting(::render_settings.material_preview_lighting_preset)):0u;
    if(hp.lightingMode==4u){
      float wc[4],wp[4],ws[4],aa[4],ab[4];
      packPreviewWorldUniforms(wc,wp,ws,aa,ab);
      if(m_cachedWorld.mode==WORLD_MODE_COLOR){
        for(int i=0;i<3;++i)hp.ambient[i]=(std::max)(0.f,wc[i]*wc[3])*.32f;
      }else{
        const float scale=m_cachedWorld.mode==WORLD_MODE_HDRI?(std::max)(0.f,wp[1]):(std::max)(0.f,wp[2]);
        hp.ambient[0]=.20f*scale;hp.ambient[1]=.22f*scale;hp.ambient[2]=.25f*scale;
      }
      hp.lightCount=m_device->m_lightBuffer.buffer?(std::min)(m_device->m_lightCount,8u):0u;
    }else{hp.ambient[0]=.30f;hp.ambient[1]=.30f;hp.ambient[2]=.32f;}
    hp.postA[0]=g_display_post.exposure*g_display_post.camera_exposure;
    hp.postA[1]=g_display_post.gamma;hp.postA[2]=g_display_post.saturation;hp.postA[3]=g_display_post.color_temperature;
    hp.postB[0]=g_display_post.vignette_enabled?g_display_post.vignette_strength:0.f;
    hp.postB[1]=float(width);hp.postB[2]=float(height);hp.postB[3]=float(g_display_post.tone_mapping);
    hp.materialCount=Hair::RasterShading::materialCount(this);
    VkPipelineLayout layout=m_interactiveViewport.hairLinePipelineLayout;
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,layout,0,1,&m_interactiveViewport.hairDescSet,0,nullptr);
    vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT|VK_SHADER_STAGE_GEOMETRY_BIT,0,sizeof(hp),&hp);
    VkBuffer hb=m_interactiveViewport.hairLineVertexBuffer.buffer;VkDeviceSize off=0;
    vkCmdBindVertexBuffers(cmd,0,1,&hb,&off);
    vkCmdDraw(cmd,m_interactiveViewport.hairLineVertexCount,1,0,0);
  }
#endif

  // --- Particle billboard overlay (VulkanViewportParticles.cpp) ---
  {
    float particleViewProj[16];
    float particleView[16];
    matrixToGL(viewProj, particleViewProj);
    matrixToGL(view, particleView);
#ifdef RT_PLAYER
    float depthCardViewProj[16];
    matrixToGL(viewProjUnjittered, depthCardViewProj);
    m_playerDepthCard.updateAmbientTint(
        Input::bodyProxies().config().card_ambient_tint);
    m_playerDepthCard.draw(cmd, depthCardViewProj, particleView);
#endif
    recordParticleBillboards(cmd, particleViewProj, particleView,
                             usingFrameRing);
  }

#ifndef RT_PLAYER
  // --- Edit-mesh overlay (face fills -> edges -> vertex markers) ---
  {
    const Backend::EditMeshOverlayParams &eop =
        m_interactiveViewport.editOverlayParams;
    if (eop.enabled &&
        m_interactiveViewport.editOverlayPipelineLayout != VK_NULL_HANDLE &&
        m_interactiveViewport.editPositionBuffer.buffer &&
        m_interactiveViewport.editFlagBuffer.buffer &&
        m_interactiveViewport.editVertexCount > 0) {

      struct EditOverlayPushConstants {
        float mvp[16];
        float baseColor[4];
        float selectColor[4];
        float params[4];  // x=pointRadiusPx, y=viewportW, z=viewportH, w=mode
        float params2[4]; // x=depthBiasNDC, y=softHighlight, z/w reserved
      } epc{};

      const Matrix4x4 mvp = viewProj * eop.model;
      matrixToGL(mvp, epc.mvp);
      epc.params[0] = eop.pointRadiusPx;
      epc.params[1] = (float)width;
      epc.params[2] = (float)height;
      epc.params2[0] = eop.depthBias;
      epc.params2[2] = eop.xray ? 1.0f : 0.0f;

      VkBuffer eVbs[2] = {m_interactiveViewport.editPositionBuffer.buffer,
                          m_interactiveViewport.editFlagBuffer.buffer};
      VkDeviceSize eOffs[2] = {0, 0};
      vkCmdBindVertexBuffers(cmd, 0, 2, eVbs, eOffs);

      // softAlphaBase mirrors the ImGui weightToColor alpha bases per
      // element type (faces 110/255, edges 230/255, points 235/255).
      auto pushEPC = [&](const float base[4], const float select[4], float mode,
                         float softAlphaBase) {
        std::memcpy(epc.baseColor, base, sizeof(float) * 4);
        std::memcpy(epc.selectColor, select, sizeof(float) * 4);
        epc.params[3] = mode;
        epc.params2[1] = eop.softHighlight ? softAlphaBase : 0.0f;
        vkCmdPushConstants(cmd, m_interactiveViewport.editOverlayPipelineLayout,
                           VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(epc), &epc);
      };
      auto drawIndexed = [&](VkPipeline pipeline,
                             const VulkanRT::BufferHandle &indexBuffer,
                             uint32_t indexCount) {
        if (pipeline == VK_NULL_HANDLE || !indexBuffer.buffer ||
            indexCount == 0)
          return;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        vkCmdBindIndexBuffer(cmd, indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, indexCount, 1, 0, 0, 0);
      };

      // Dim fill of every face (Face select mode), then selected faces on top.
      if (eop.drawFaces) {
        pushEPC(eop.faceColor, eop.selectColor, 0.0f, 0.43f);
        drawIndexed(m_interactiveViewport.editFacePipeline,
                    m_interactiveViewport.editFaceIndexBuffer,
                    m_interactiveViewport.editFaceIndexCount);
      }
      pushEPC(eop.selectFaceColor, eop.selectFaceColor, 1.0f, 0.0f);
      drawIndexed(m_interactiveViewport.editFacePipeline,
                  m_interactiveViewport.editSelFaceIndexBuffer,
                  m_interactiveViewport.editSelFaceIndexCount);

      // Wireframe, then selected edges on top.
      if (eop.drawEdges) {
        pushEPC(eop.edgeColor, eop.selectColor, 0.0f, 0.90f);
        drawIndexed(m_interactiveViewport.editLinePipeline,
                    m_interactiveViewport.editEdgeIndexBuffer,
                    m_interactiveViewport.editEdgeIndexCount);
      }
      pushEPC(eop.edgeColor, eop.selectColor, 1.0f, 0.0f);
      drawIndexed(m_interactiveViewport.editLinePipeline,
                  m_interactiveViewport.editSelEdgeIndexBuffer,
                  m_interactiveViewport.editSelEdgeIndexCount);

      // Vertex markers: one billboard disc instance per editable vertex.
      if (eop.drawPoints &&
          m_interactiveViewport.editPointPipeline != VK_NULL_HANDLE) {
        pushEPC(eop.pointColor, eop.selectColor, 0.0f, 0.92f);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          m_interactiveViewport.editPointPipeline);
        vkCmdDraw(cmd, 6, m_interactiveViewport.editVertexCount, 0, 0);
      }
    }
  }
#endif

  recordRayFusionProbeOverlay(cmd, viewProj);
  vkCmdEndRenderPass(cmd);
  if (!hdrPassActive) {
    TransientVfxRaster::record(
        this, m_device->getDevice(), m_device->getPhysicalDevice(), cmd, shaderDir,
        m_interactiveViewport.colorImage.image,
        m_interactiveViewport.colorImage.view, m_interactiveViewport.depthImage.image,
        m_interactiveViewport.depthImage.view, {sceneWidth, sceneHeight},
        VK_FORMAT_R8G8B8A8_UNORM, viewProj, m_camera.origin, vfxFrame, m_cachedLights);
    if (Fauna::Render::hasLife()) {
      Fauna::Render::Target insects;
      insects.color = m_interactiveViewport.colorImage.view;
      insects.depth = m_interactiveViewport.depthImage.view;
      insects.format = VK_FORMAT_R8G8B8A8_UNORM;
      insects.image = {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
      insects.scene = {sceneWidth, sceneHeight};
      insects.encoded = true;
      Water::WaterSkyLighting studio; // the plain modes have no scene light
      studio.sunRadiance = Vec3(2.0f);
      studio.fallbackSky = Vec3(0.45f);
      Fauna::Render::record(this, m_device->getDevice(), m_device->getPhysicalDevice(), cmd,
                            shaderDir, insects, viewProj, m_camera.origin, studio);
    }
  }

#ifndef RT_PLAYER
  // ── Selection outline: mask pass (selected instances only) + fullscreen
  // edge composite over the finished color image. Render-pass dependencies
  // order main-pass depth → mask test → composite sampling.
  // The copied depth is private to refraction; selection continues to use
  // the authoritative main depth attachment below.
  // * Transmission replay yukari tasindi (post'tan ONCE kosmak zorunda).
  //   HDR gecisi kosmadiginda -- Solid/Matcap modu veya post shader'i eksik --
  //   replay de kosmaz: cizecegi HDR hedef o karede doldurulmamistir.

  if (!selectionOutlineDraws.empty()) {
    const Backend::SelectionOutlineParams &sop =
        m_interactiveViewport.selectionOutlineParams;

    recordSelectionOutlineMaskPass(cmd, selectionOutlineDraws, viewProj, width,
                                   height);

    VkRenderPassBeginInfo compRPBI{};
    compRPBI.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    compRPBI.renderPass = m_interactiveViewport.selectionCompositeRenderPass;
    compRPBI.framebuffer = m_interactiveViewport.selectionCompositeFramebuffer;
    compRPBI.renderArea.offset = {0, 0};
    compRPBI.renderArea.extent = {(uint32_t)width, (uint32_t)height};
    vkCmdBeginRenderPass(cmd, &compRPBI, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      m_interactiveViewport.selectionCompositePipeline);
    vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
        m_interactiveViewport.selectionCompositePipelineLayout, 0, 1,
        &m_interactiveViewport.selectionCompositeDescSet, 0, nullptr);

    struct SelectionOutlinePush {
      float primary[4];
      float secondary[4];
      float occluded[4];
      float params[4];
    };
    SelectionOutlinePush compPush{};
    std::memcpy(compPush.primary, sop.primaryColor, sizeof(compPush.primary));
    std::memcpy(compPush.secondary, sop.secondaryColor,
                sizeof(compPush.secondary));
    std::memcpy(compPush.occluded, sop.occludedColor,
                sizeof(compPush.occluded));
    compPush.params[0] = sop.thicknessPx;
    compPush.params[1] = (width > 0) ? (1.0f / (float)width) : 0.0f;
    compPush.params[2] = (height > 0) ? (1.0f / (float)height) : 0.0f;
    compPush.params[3] = 0.0f;
    vkCmdPushConstants(cmd,
                       m_interactiveViewport.selectionCompositePipelineLayout,
                       VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                       sizeof(SelectionOutlinePush), &compPush);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
  }
#endif

  // Everything after the main render pass ended -- selection outline, grid,
  // gizmos, hair, particles, edit overlay -- is the overlay stage.
  markRasterStage(cmd, RasterStage::Overlay, true);

  const auto cpuRecordEnd = std::chrono::steady_clock::now();
  const double cpuRecordMs =
      std::chrono::duration<double, std::milli>(cpuRecordEnd - cpuRecordStart)
          .count();

  // BEFORE the submit: endFrame writes the closing timestamps into THIS
  // command buffer, so publishing after submission would put them in the next
  // frame's buffer and every stage would be attributed one frame late.
  if (m_rasterGlobalInstBuf)
    m_rasterGlobalInstBuf->recordPrevious(cmd);
  if (usingFrameRing && m_rasterSkinnedMotionVariant) {
    prepareRasterSkinnedMotionHistory();
    recordRasterSkinnedMotionHistory(cmd);
  }
  RasterStartupTrace startupTrace(m_rasterGpuTimers);
  publishRasterStageTimings(cmd, cpuRecordMs, visibleTriangleTotal,
                            rasterDrawCalls);

  double submitMs = 0.0;
  double slotWaitMs = frameRingSlotWaitMs;
  double captureWaitMs = 0.0;
  double imageReadbackMs = 0.0;
  // Gecisin BASINDAKI tuketim burada baslangic degeri olarak iceride: bir
  // karede yapilan TOPLAM host okuma maliyeti tek alanda toplanir, yoksa
  // sayinin hangi yarisi oldugu okunamaz.
  double hostReadMs = topOfPassConsumeMs;
  double presentMs = 0.0;

  if (usingFrameRing) {
    // The render and image-to-buffer copy share one submission. submitFrame
    // only queues work; it never waits for the current frame.
    const bool submitted = m_rasterFrameRing->submitFrame(
        m_interactiveViewport.colorImage, &submitMs, captureReadback);
    startupTrace.finish(m_rasterGpuTimers, *m_device, m_rasterFrameRing.get(), submitted);
    if (!submitted) {
      Fauna::Render::resetMotion(this);
      if (useRasterFsr) {
        invalidateRasterFsrHistory();
      }
      const VkResult ringFailure = m_rasterFrameRing->lastResult();
      if (ringFailure == VK_ERROR_DEVICE_LOST) {
        g_vulkan_device_lost = true;
        g_vulkan_device_lost_msg =
            "Raster frame submission returned VK_ERROR_DEVICE_LOST";
        VulkanRT::logVulkanDeviceFaultInfo();
        render_settings.backend_changed = true;
        if (!m_loggedRasterDeviceLost) {
          m_loggedRasterDeviceLost = true;
          SCENE_LOG_ERROR(
              "[Viewport] Vulkan device lost while submitting a raster "
              "frame; the backend will be rebuilt and this message is "
              "logged once.");
        }
        presentCachedRasterFrame();
        publishRasterTelemetry(false, 0.0, cpuRecordMs, slotWaitMs, submitMs,
                               0.0, 0.0, 0.0);
        return;
      }
      m_interactiveViewport.dirty = true;
      m_rasterFrameRing->reset();
      m_rasterFrameRing.reset();
      scheduleFrameRingRetry(2);
      frameRingReady = false;
      SCENE_LOG_WARN(
          "[Viewport] Raster frame submission failed; falling back to the "
          "synchronous readback path temporarily; async recovery is "
          "scheduled.");
      presentCachedRasterFrame();
      publishRasterTelemetry(false, 0.0, cpuRecordMs, slotWaitMs, submitMs, 0.0,
                             0.0, 0.0);
      return;
    }
    commitRasterSkinnedMotionHistory(m_rasterSkinnedMotionVariant);
    m_rasterFrameRingFailureCount = 0;
    if (!captureReadback) {
      m_hasRasterPresentedFrame = true;
      m_interactiveViewport.presentationPending = false;
    }
    if (captureReadback) {
      // submitFrame is intentionally non-blocking. Keep the main-loop pump
      // awake until consumeNewestReady publishes this exact scene revision;
      // otherwise a one-shot selection/add/delete frame can remain hidden
      // behind the cached image until camera motion requests another call.
      m_interactiveViewport.presentationPending = true;

      // Two reasons to block on purpose, and they are NOT the same reason:
      //  * no frame has ever been published (mode switch / resize), and
      //    Main.cpp treats a successful renderProgressive as having produced
      //    valid surface pixels;
      //  * viewport capture is on, so a probe must read the frame that was
      //    just recorded rather than an older completed one.
      // Steady-state interactive frames block for neither.
      if (!m_hasRasterPresentedFrame || m_rasterSynchronousPresent) {
        const auto waitStart = std::chrono::steady_clock::now();
        m_rasterFrameRing->waitAll(false);
        captureWaitMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - waitStart).count();
      }

      const auto hostReadStart = std::chrono::steady_clock::now();
      // ★★★ Bu ikinci tuketim FIRSATCIDIR: mikrosaniyeler once gonderilmis
      //   karenin bitmis olmasi beklenmez. Basarisizligini "stale" saymak,
      //   asenkron modda HER KARE artan ve "halka kalici olarak geride" diye
      //   okunan bir sayac uretiyordu -- oysa karenin pikselleri bu gecisin
      //   BASINDAKI tuketimde (yukarida) zaten alinmisti; bir karelik gecikme
      //   halkanin ARIZASI degil, satin aldigi seyin ta kendisidir.
      //   Gercek stale olayi: bu gecis boyunca HIC yeni kare tuketilemedi.
      consumeReadyRasterFrame();
      if (!consumedAnyFrameThisPass)
        m_rasterFrameRing->noteStalePresent();
      const auto hostReadEnd = std::chrono::steady_clock::now();
      // += : gecisin basindaki GERCEK okuma zaten iceride. Atama yapmak onu
      // silerdi -- alanin surekli 0.00 okunmasinin sebebi tam olarak buydu.
      hostReadMs +=
          std::chrono::duration<double, std::milli>(hostReadEnd - hostReadStart)
              .count();

      const auto presentStart = std::chrono::steady_clock::now();
      presentCachedRasterFrame();
      const auto presentEnd = std::chrono::steady_clock::now();
      presentMs =
          std::chrono::duration<double, std::milli>(presentEnd - presentStart)
              .count();
    }
  } else {
    // Deterministic compatibility path for devices that reject persistent
    // frame resources. This retains the old synchronous behaviour.
    commitRasterSkinnedMotionHistory(false);
    const auto submitStart = std::chrono::steady_clock::now();
    m_device->endSingleTimeCommands(cmd);
    startupTrace.finish(m_rasterGpuTimers, *m_device, nullptr, true);
    const auto submitEnd = std::chrono::steady_clock::now();
    submitMs =
        std::chrono::duration<double, std::milli>(submitEnd - submitStart)
            .count();

    if (captureReadback) {
      const auto imageReadbackStart = std::chrono::steady_clock::now();
      m_device->copyImageToBuffer(m_interactiveViewport.colorImage,
                                  m_interactiveViewport.stagingBuffer);
      const auto imageReadbackEnd = std::chrono::steady_clock::now();
      imageReadbackMs = std::chrono::duration<double, std::milli>(
                            imageReadbackEnd - imageReadbackStart)
                            .count();

      const auto hostReadStart = std::chrono::steady_clock::now();
      m_device->downloadBuffer(m_interactiveViewport.stagingBuffer,
                               framebuffer->data(),
                               pixelCount * sizeof(uint32_t));
      const auto hostReadEnd = std::chrono::steady_clock::now();
      // += : halka kurulu olmasa da gecisin basindaki tuketim denenmis olur.
      hostReadMs +=
          std::chrono::duration<double, std::milli>(hostReadEnd - hostReadStart)
              .count();
      m_hasRasterPresentedFrame = true;

      const auto presentStart = std::chrono::steady_clock::now();
      presentCachedRasterFrame();
      const auto presentEnd = std::chrono::steady_clock::now();
      presentMs =
          std::chrono::duration<double, std::milli>(presentEnd - presentStart)
              .count();
    }
  }

#if defined(RT_PLAYER) && (defined(_WIN32) || defined(__ANDROID__))
  if (AppRuntime::PlayerSwapchainPresenter::instance().active() &&
      !g_vulkan_device_lost) {
    AppRuntime::PlayerSwapchainPresenter::instance().publish(
        m_interactiveViewport.colorImage);
    m_hasRasterPresentedFrame = true;
  }

#endif
  // ── Geometri olcumunu yayinla ───────────────────────────────────────────
  // Bu kare gercekten cizdi, yani olcum GECERLI. Temiz-sahne erken cikisinda
  // buraya hic gelinmez ve son gecerli olcum korunur.
  m_rasterGeometryStats.global_instance_buffer = m_rasterUseGlobalInstBuffer;
  m_rasterGeometryStats.gpu_culling = m_rasterGpuCullActive;
  // ★ ISTENEN degil UYGULANAN: kol acik olsa da pipeline kurulamamis olabilir
  //   ve o zaman sessizce eski tek gecisli yola dusulur.
  m_rasterGeometryStats.depth_prepass = depthPrepassActive;
  m_rasterGeometryStats.total_instances =
      static_cast<uint32_t>(m_rasterInstances.size());
  m_rasterGeometryStats.cull_mesh_count = m_rasterCullMeshCount;
  m_rasterGeometryStats.draw_calls = rasterDrawCalls;
  m_rasterGeometryStats.visible_triangles = visibleTriangleTotal;
  m_rasterGeometryStats.full_triangles = visibleFullTriangleTotal;
  m_rasterGeometryStats.proxy_triangles = visibleProxyTriangleTotal;
  m_rasterGeometryStats.lod_triangles = visibleLodTriangleTotal;
  m_rasterGeometryStats.lod_instances = visibleLodInstanceTotal;
  m_rasterGeometryStats.lod_culled_instances = visibleLodCulledInstanceTotal;
  m_rasterGeometryStats.hiz_occlusion = m_rasterHiZActive;
  m_rasterGeometryStats.occluded_instances = visibleOccludedInstanceTotal;
  m_rasterGeometryStats.full_instances = visibleFullInstanceTotal;
  m_rasterGeometryStats.proxy_instances = visibleProxyInstanceTotal;
  m_rasterGeometryStats.scatter_triangle_target = m_rasterScatterTriangleTarget;

  static uint64_t s_prevVisibleTriangleTotal = 0;
  static auto s_lastDiagLog = std::chrono::steady_clock::time_point{};
  const auto frameEnd = std::chrono::steady_clock::now();
  const double frameMs =
      std::chrono::duration<double, std::milli>(frameEnd - frameStart).count();
  // Actual drawn frames only. GPU stage timings are nested in these waits;
  // do not add GPU stage sums to this wall-clock partition.
  rtperf::recordFast("viewport.draw.record_cpu", cpuRecordMs);
  rtperf::recordFast("viewport.draw.slot_wait", slotWaitMs);
  rtperf::recordFast("viewport.draw.submit", submitMs);
  rtperf::recordFast("viewport.draw.capture_wait", captureWaitMs);
  rtperf::recordFast("viewport.draw.image_readback", imageReadbackMs);
  rtperf::recordFast("viewport.draw.host_read", hostReadMs);
  rtperf::recordFast("viewport.draw.present", presentMs);
  rtperf::recordFast("viewport.draw.other", (std::max)(0.0, frameMs -
      (cpuRecordMs + slotWaitMs + submitMs + imageReadbackMs + hostReadMs +
       presentMs + captureWaitMs)));
  publishRasterTelemetry(usingFrameRing, frameMs, cpuRecordMs, slotWaitMs,
                         submitMs, imageReadbackMs, hostReadMs, presentMs);
  if (!m_rasterScatterPaintActive &&
      ::render_settings.raster_viewport_quality_preset ==
          ::RasterViewportQualityPreset::Auto) {
    if (frameMs > 120.0) {
      m_rasterScatterTargetScale =
          (std::max)(0.35f, m_rasterScatterTargetScale * 0.55f);
    } else if (frameMs > 60.0) {
      m_rasterScatterTargetScale =
          (std::max)(0.35f, m_rasterScatterTargetScale * 0.75f);
    } else if (frameMs > 40.0) {
      m_rasterScatterTargetScale =
          (std::max)(0.35f, m_rasterScatterTargetScale * 0.88f);
    } else if (frameMs < 20.0) {
      m_rasterScatterTargetScale =
          (std::min)(1.0f, m_rasterScatterTargetScale * 1.04f);
    }
  } else if (!m_rasterScatterPaintActive) {
    m_rasterScatterTargetScale = 1.0f;
  }
  const bool visibleTriangleCliff =
      s_prevVisibleTriangleTotal > 0 &&
      visibleTriangleTotal > (s_prevVisibleTriangleTotal * 3ull) / 2ull;
  const bool slowFrame = frameMs >= 40.0;
  const bool canLog = s_lastDiagLog.time_since_epoch().count() == 0 ||
                      std::chrono::duration_cast<std::chrono::milliseconds>(
                          frameEnd - s_lastDiagLog)
                              .count() >= 750;
  if (canLog && (slowFrame || visibleTriangleCliff)) {
    /* SCENE_LOG_INFO(
         std::string("[Perf] [") + (useMaterialPreview ? "ViewportMaterial" :
       "ViewportSolid") +
         "] frame_ms=" + std::to_string(frameMs) +
         " async=" + std::string(usingFrameRing ? "1" : "0") +
         " cpu_record_ms=" + std::to_string(cpuRecordMs) +
         " slot_wait_ms=" + std::to_string(slotWaitMs) +
         " submit_ms=" + std::to_string(submitMs) +
         " image_readback_ms=" + std::to_string(imageReadbackMs) +
         " host_read_ms=" + std::to_string(hostReadMs) +
         " present_ms=" + std::to_string(presentMs) +
         " stale_presents=" + std::to_string(m_rasterTelemetry.stale_presents) +
         " visible_tris=" + std::to_string(visibleTriangleTotal) +
         " full_tris=" + std::to_string(visibleFullTriangleTotal) +
         " proxy_tris=" + std::to_string(visibleProxyTriangleTotal) +
         " gpu_cull=" + std::string(m_rasterGpuCullActive ? "1" : "0") +
         " draw_calls=" + std::to_string(rasterDrawCalls) +
         " total_instances=" + std::to_string(m_rasterInstances.size()) +
         " scatter_target=" + std::to_string(m_rasterScatterTriangleTarget) +
         " max_draw_tris=" + std::to_string(maxDrawTriangles) +
         " max_draw_instances=" + std::to_string(maxDrawInstances) +
         " max_draw_mesh='" + maxDrawMeshKey + "'");*/
    s_lastDiagLog = frameEnd;
  }
  s_prevVisibleTriangleTotal = visibleTriangleTotal;
}

bool VulkanViewportBackend::updateRasterMeshFromTriangles(
    const std::string &nodeName,
    const std::vector<std::shared_ptr<Triangle>> &triangles) {
  if (!m_device || !m_device->isInitialized() || triangles.empty())
    return false;
  drainInteractiveViewportInFlight();
  std::lock_guard<std::recursive_mutex> lock(m_mutex);

  auto findTargetKey = [&]() -> std::string {
    if (nodeName.empty())
      return {};
    for (const auto &ri : m_rasterInstances) {
      if (ri.nodeName == nodeName)
        return ri.meshKey;
    }
    for (const auto &ri : m_rasterInstances) {
      if (viewportMatchesNodeNameForInstance(ri.nodeName, nodeName))
        return ri.meshKey;
    }
    for (const auto &ri : m_rasterInstances) {
      if (viewportMatchesNodeNameForInstance(nodeName, ri.nodeName))
        return ri.meshKey;
    }
    return {};
  };
  const std::string targetKey = findTargetKey();
  if (targetKey.empty())
    return false;

  auto meshIt = m_rasterMeshes.find(targetKey);
  if (meshIt == m_rasterMeshes.end())
    return false;

  auto &rmb = meshIt->second;
  if (rasterMeshHasOtherNodes(rmb, nodeName)) {
    // A copy shows this mesh too: the full build gives each its own. A birth does not raise the
    // scene generation far enough for that build to start by itself.
    invalidateRasterGeometryCache("edit_of_shared_mesh");
    return false;
  }
  if (rmb.scatterCut.drawable()) rmb.scatterCut = {};
  const size_t vertCount = triangles.size() * 3;
  const size_t floatCount = vertCount * 3;
  const size_t uvFloatCount = vertCount * 2;

  auto ensurePreviewAttributeBuffers = [&]() {
    if (!rmb.uvBuffer.buffer) {
      VulkanRT::BufferCreateInfo uci{};
      uci.size = uvFloatCount * sizeof(float);
      uci.usage =
          VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
      uci.location = VulkanRT::MemoryLocation::GPU_ONLY;
      uci.initialData = nullptr;
      uci.category = VulkanRT::VramCategory::Geometry;
      rmb.uvBuffer = m_device->createBuffer(uci);
    }
    if (!rmb.matIdBuffer.buffer) {
      VulkanRT::BufferCreateInfo mci{};
      mci.size = vertCount * sizeof(uint32_t);
      mci.usage =
          VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
      mci.location = VulkanRT::MemoryLocation::GPU_ONLY;
      mci.initialData = nullptr;
      mci.category = VulkanRT::VramCategory::Geometry;
      rmb.matIdBuffer = m_device->createBuffer(mci);
    }
  };

  std::vector<float> newPositions(floatCount);
  std::vector<float> newNormals(floatCount);
  std::vector<float> newUVs(uvFloatCount);
  std::vector<uint32_t> newMatIds(vertCount);

  const size_t numTriangles = triangles.size();
#pragma omp parallel for num_threads(get_omp_threads_limit()) schedule(static)
  for (int t = 0; t < (int)numTriangles; ++t) {
    const auto &tri = triangles[t];
    if (!tri)
      continue;

    const size_t local_idx = t * 9;
    const size_t local_uvIdx = t * 6;
    const size_t local_matIdx = t * 3;

    const bool hasSharedTransform = (tri->getTransformPtr() != nullptr);

    Vec2 triUvs[3] = {Vec2(0, 0), Vec2(0, 0), Vec2(0, 0)};
    uint32_t triMatId = 0;
    Vec3 verts[3];
    Vec3 norms[3];
    bool resolved = false;

    if (tri->parentMesh && tri->parentMesh->geometry) {
      TriangleMesh *parentMesh = tri->parentMesh.get();
      const Vec3 *cachedPositions =
          parentMesh->geometry->get_attribute_data<Vec3>("P");
      const Vec3 *cachedNormals =
          parentMesh->geometry->get_attribute_data<Vec3>("N");
      const Vec3 *cachedOrigPositions =
          parentMesh->geometry->get_attribute_data<Vec3>("P_orig");
      const Vec3 *cachedOrigNormals =
          parentMesh->geometry->get_attribute_data<Vec3>("N_orig");
      const Vec2 *cachedUvs =
          parentMesh->geometry->get_attribute_data<Vec2>("uv");
      const uint16_t *cachedMatIDs =
          parentMesh->geometry->get_attribute_data<uint16_t>("materialID");
      const std::vector<uint32_t, DNA::AlignedAllocator<uint32_t, 32>>
          *cachedIndices = &parentMesh->geometry->indices;

      if (cachedPositions && cachedIndices && !cachedIndices->empty()) {
        uint32_t faceIdx = tri->faceIndex;
        uint32_t baseIdx = faceIdx * 3;
        if (baseIdx + 2 < cachedIndices->size()) {
          uint32_t i0 = (*cachedIndices)[baseIdx + 0];
          uint32_t i1 = (*cachedIndices)[baseIdx + 1];
          uint32_t i2 = (*cachedIndices)[baseIdx + 2];

          triUvs[0] = cachedUvs ? cachedUvs[i0] : Vec2(0, 0);
          triUvs[1] = cachedUvs ? cachedUvs[i1] : Vec2(0, 0);
          triUvs[2] = cachedUvs ? cachedUvs[i2] : Vec2(0, 0);

          triMatId = cachedMatIDs ? cachedMatIDs[i0]
                                  : static_cast<uint32_t>(tri->getMaterialID());

          if (hasSharedTransform) {
            if (tri->hasSkinData()) {
              verts[0] = tri->getOriginalVertexPosition(0);
              verts[1] = tri->getOriginalVertexPosition(1);
              verts[2] = tri->getOriginalVertexPosition(2);
            } else {
              verts[0] = cachedOrigPositions ? cachedOrigPositions[i0]
                                             : cachedPositions[i0];
              verts[1] = cachedOrigPositions ? cachedOrigPositions[i1]
                                             : cachedPositions[i1];
              verts[2] = cachedOrigPositions ? cachedOrigPositions[i2]
                                             : cachedPositions[i2];
            }
            norms[0] = cachedOrigNormals ? cachedOrigNormals[i0]
                                         : (cachedNormals ? cachedNormals[i0]
                                                          : Vec3(0, 1, 0));
            norms[1] = cachedOrigNormals ? cachedOrigNormals[i1]
                                         : (cachedNormals ? cachedNormals[i1]
                                                          : Vec3(0, 1, 0));
            norms[2] = cachedOrigNormals ? cachedOrigNormals[i2]
                                         : (cachedNormals ? cachedNormals[i2]
                                                          : Vec3(0, 1, 0));
          } else {
            verts[0] = cachedPositions[i0];
            verts[1] = cachedPositions[i1];
            verts[2] = cachedPositions[i2];
            norms[0] = cachedOrigNormals ? cachedOrigNormals[i0]
                                         : (cachedNormals ? cachedNormals[i0]
                                                          : Vec3(0, 1, 0));
            norms[1] = cachedOrigNormals ? cachedOrigNormals[i1]
                                         : (cachedNormals ? cachedNormals[i1]
                                                          : Vec3(0, 1, 0));
            norms[2] = cachedOrigNormals ? cachedOrigNormals[i2]
                                         : (cachedNormals ? cachedNormals[i2]
                                                          : Vec3(0, 1, 0));
          }
          resolved = true;
        }
      }
    }

    if (!resolved) {
      auto [uv0, uv1, uv2] = tri->getUVCoordinates();
      triUvs[0] = uv0;
      triUvs[1] = uv1;
      triUvs[2] = uv2;
      triMatId = static_cast<uint32_t>(tri->getMaterialID());
      for (int v = 0; v < 3; ++v) {
        verts[v] = hasSharedTransform ? tri->getOriginalVertexPosition(v)
                                      : tri->getVertexPosition(v);
        norms[v] = tri->getOriginalVertexNormal(v);
      }
    }

    for (int v = 0; v < 3; ++v) {
      newPositions[local_idx + v * 3 + 0] = verts[v].x;
      newPositions[local_idx + v * 3 + 1] = verts[v].y;
      newPositions[local_idx + v * 3 + 2] = verts[v].z;

      newNormals[local_idx + v * 3 + 0] = norms[v].x;
      newNormals[local_idx + v * 3 + 1] = norms[v].y;
      newNormals[local_idx + v * 3 + 2] = norms[v].z;

      newUVs[local_uvIdx + v * 2 + 0] = triUvs[v].x;
      newUVs[local_uvIdx + v * 2 + 1] = triUvs[v].y;

      newMatIds[local_matIdx + v] = triMatId;
    }
  }

  auto logMaterialPreviewMatIds = [&](const char *stage, const std::string &key,
                                      const std::vector<uint32_t> &matIds) {
    static std::unordered_set<std::string> loggedKeys;
    const std::string logKey = std::string(stage) + ":" + key;
    if (!loggedKeys.insert(logKey).second) {
      return;
    }
    uint32_t minMat = 0;
    uint32_t maxMat = 0;
    std::unordered_set<uint32_t> uniqueMatIds;
    std::string sampleList;
    if (!matIds.empty()) {
      minMat = matIds[0];
      maxMat = matIds[0];
      const size_t previewCount = std::min<size_t>(matIds.size(), 8);
      for (size_t i = 0; i < matIds.size(); ++i) {
        const uint32_t matId = matIds[i];
        minMat = (std::min)(minMat, matId);
        maxMat = (std::max)(maxMat, matId);
        uniqueMatIds.insert(matId);
        if (i < previewCount) {
          if (!sampleList.empty())
            sampleList += ",";
          sampleList += std::to_string(matId);
        }
      }
    }
    SCENE_LOG_INFO(
        "[MaterialPreview] matIds " + std::string(stage) + " mesh='" + key +
        "' verts=" + std::to_string(matIds.size()) + " unique=" +
        std::to_string(uniqueMatIds.size()) + " min=" + std::to_string(minMat) +
        " max=" + std::to_string(maxMat) + " sample=[" + sampleList + "]");
  };
  logMaterialPreviewMatIds("update", targetKey, newMatIds);

  const uint32_t newVertCount = static_cast<uint32_t>(vertCount);
  if (newVertCount != rmb.vertexCount) {
    const std::vector<uint32_t> preservedInstanceIndices = rmb.instanceIndices;
    m_device->waitIdle();
    destroyRasterMesh(rmb);
    rmb.instanceIndices = preservedInstanceIndices;

    rmb.vertexCount = newVertCount;
    VulkanRT::BufferCreateInfo vci{};
    vci.size = floatCount * sizeof(float);
    vci.usage = VulkanRT::BufferUsage::VERTEX |
                VulkanRT::BufferUsage::TRANSFER_DST |
                VulkanRT::BufferUsage::STORAGE;
    vci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    vci.initialData = nullptr;
    vci.category = VulkanRT::VramCategory::Geometry;
    rmb.vertexBuffer = m_device->createBuffer(vci);

    VulkanRT::BufferCreateInfo nci{};
    nci.size = floatCount * sizeof(float);
    nci.usage = VulkanRT::BufferUsage::VERTEX |
                VulkanRT::BufferUsage::TRANSFER_DST |
                VulkanRT::BufferUsage::STORAGE;
    nci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    nci.initialData = nullptr;
    nci.category = VulkanRT::VramCategory::Geometry;
    rmb.normalBuffer = m_device->createBuffer(nci);

    VulkanRT::BufferCreateInfo uci{};
    uci.size = uvFloatCount * sizeof(float);
    uci.usage =
        VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
    uci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    uci.initialData = nullptr;
    uci.category = VulkanRT::VramCategory::Geometry;
    rmb.uvBuffer = m_device->createBuffer(uci);

    VulkanRT::BufferCreateInfo mci{};
    mci.size = newMatIds.size() * sizeof(uint32_t);
    mci.usage =
        VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
    mci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    mci.initialData = nullptr;
    mci.category = VulkanRT::VramCategory::Geometry;
    rmb.matIdBuffer = m_device->createBuffer(mci);

    if (rmb.vertexBuffer.buffer) {
      m_device->uploadBuffer(rmb.vertexBuffer, newPositions.data(),
                             floatCount * sizeof(float), 0);
    }
    if (rmb.normalBuffer.buffer) {
      m_device->uploadBuffer(rmb.normalBuffer, newNormals.data(),
                             floatCount * sizeof(float), 0);
    }
    if (rmb.uvBuffer.buffer) {
      m_device->uploadBuffer(rmb.uvBuffer, newUVs.data(),
                             uvFloatCount * sizeof(float), 0);
    }
    if (rmb.matIdBuffer.buffer) {
      m_device->uploadBuffer(rmb.matIdBuffer, newMatIds.data(),
                             newMatIds.size() * sizeof(uint32_t), 0);
    }

    rmb.cpuPositions = std::move(newPositions);
    rmb.cpuNormals = std::move(newNormals);
    rmb.cpuMatIds = std::move(newMatIds);
    rmb.materialUsage.invalidate();
    rmb.matIdsHashValid = false; // RayFusion bounce signature cache
    if (!rmb.instanceIndices.empty()) {
      uploadRasterInstanceBuffer(rmb);
    }
  } else if (rmb.cpuPositions.size() == floatCount) {
    ensurePreviewAttributeBuffers();
    size_t dirtyMin = floatCount;
    size_t dirtyMax = 0;
    for (size_t i = 0; i < floatCount; ++i) {
      if (newPositions[i] != rmb.cpuPositions[i] ||
          newNormals[i] != rmb.cpuNormals[i]) {
        if (i < dirtyMin)
          dirtyMin = i;
        if (i > dirtyMax)
          dirtyMax = i;
      }
    }

    if (dirtyMin <= dirtyMax) {
      dirtyMin = (dirtyMin / 3) * 3;
      dirtyMax = ((dirtyMax / 3) + 1) * 3;
      if (dirtyMax > floatCount)
        dirtyMax = floatCount;

      const uint64_t byteOffset = dirtyMin * sizeof(float);
      const uint64_t byteSize = (dirtyMax - dirtyMin) * sizeof(float);

      m_device->uploadBuffer(rmb.vertexBuffer, &newPositions[dirtyMin],
                             byteSize, byteOffset);
      m_device->uploadBuffer(rmb.normalBuffer, &newNormals[dirtyMin], byteSize,
                             byteOffset);

      std::memcpy(&rmb.cpuPositions[dirtyMin], &newPositions[dirtyMin],
                  byteSize);
      std::memcpy(&rmb.cpuNormals[dirtyMin], &newNormals[dirtyMin], byteSize);
    }

    // *** Same reason as updateRasterMeshFromMeshSoA: an attribute that did
    //   not change must not be re-uploaded. Each uploadBuffer on a GPU_ONLY
    //   buffer allocates a staging buffer and BLOCKS on a fence, and a
    //   sculpt dab changes neither UVs nor material IDs -- so these two
    //   were a GPU round trip per dab, sized by the whole object.
    if (rmb.uvBuffer.buffer &&
        (rmb.cpuUVs.size() != uvFloatCount ||
         std::memcmp(rmb.cpuUVs.data(), newUVs.data(),
                     uvFloatCount * sizeof(float)) != 0)) {
      m_device->uploadBuffer(rmb.uvBuffer, newUVs.data(),
                             uvFloatCount * sizeof(float), 0);
      rmb.cpuUVs = newUVs;
    }
    const bool matIdsChanged =
        (rmb.cpuMatIds.size() != newMatIds.size() ||
         std::memcmp(rmb.cpuMatIds.data(), newMatIds.data(),
                     newMatIds.size() * sizeof(uint32_t)) != 0);
    if (matIdsChanged) {
      if (rmb.matIdBuffer.buffer) {
        m_device->uploadBuffer(rmb.matIdBuffer, newMatIds.data(),
                               newMatIds.size() * sizeof(uint32_t), 0);
      }
      rmb.cpuMatIds = std::move(newMatIds);
      // Dropped ONLY on a real materialID change: unconditional
      // invalidation made RayFusion re-hash every TLAS instance per dab.
      rmb.materialUsage.invalidate();
      rmb.matIdsHashValid = false; // RayFusion bounce signature cache
    }
  } else {
    ensurePreviewAttributeBuffers();
    m_device->uploadBuffer(rmb.vertexBuffer, newPositions.data(),
                           floatCount * sizeof(float));
    m_device->uploadBuffer(rmb.normalBuffer, newNormals.data(),
                           floatCount * sizeof(float));
    if (rmb.uvBuffer.buffer) {
      m_device->uploadBuffer(rmb.uvBuffer, newUVs.data(),
                             uvFloatCount * sizeof(float), 0);
    }
    if (rmb.matIdBuffer.buffer) {
      m_device->uploadBuffer(rmb.matIdBuffer, newMatIds.data(),
                             newMatIds.size() * sizeof(uint32_t), 0);
    }
    rmb.cpuPositions = std::move(newPositions);
    rmb.cpuNormals = std::move(newNormals);
    rmb.cpuMatIds = std::move(newMatIds);
    rmb.materialUsage.invalidate();
    rmb.matIdsHashValid = false; // RayFusion bounce signature cache
  }

  // Same stale-bounds hazard as refitRasterMeshSoA (see the comment there): a
  // rigid/soft body rewrites vertex positions but the GPU cull sphere is built
  // from the build-time mesh AABB. Refresh it from the mirror just written.
  if (!rmb.hasSkinning && rmb.cpuPositions.size() >= 3) {
    Vec3 lo(1e18f, 1e18f, 1e18f), hi(-1e18f, -1e18f, -1e18f);
    const float *cp = rmb.cpuPositions.data();
    for (size_t i = 0; i + 2 < rmb.cpuPositions.size(); i += 3) {
      lo.x = (std::min)(lo.x, cp[i]);
      hi.x = (std::max)(hi.x, cp[i]);
      lo.y = (std::min)(lo.y, cp[i + 1]);
      hi.y = (std::max)(hi.y, cp[i + 1]);
      lo.z = (std::min)(lo.z, cp[i + 2]);
      hi.z = (std::max)(hi.z, cp[i + 2]);
    }
    const AABB box(lo, hi);
    if (box.is_valid()) {
      m_rasterMeshBBoxes[targetKey] = box;
      for (const uint32_t instIdx : rmb.instanceIndices) {
        if (instIdx >= m_rasterInstances.size())
          continue;
        auto &ri = m_rasterInstances[instIdx];
        ri.localBBox = box;
        updateRasterInstanceWorldBBox(ri);
      }
      if (m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf &&
          m_rasterGlobalInstBuf->isReady()) {
        uploadRasterInstanceBuffer(
            rmb); // this mesh's bound + matrix slots only
      } else {
        rmb.visibleInstancesDirty = true;
      }
    }
  }

  ++rmb.shadowGeometryRevision;
  rmb.shadowSkinBoundsValid = false;
  RayFusion::shadowCasterDirty(&m_rasterShadowCacheDirty).markMesh(&rmb);
  m_interactiveViewport.dirty = true;
  return true;
}

bool VulkanViewportBackend::updateRasterMeshFromMeshSoA(
    const std::string &nodeName, const TriangleMesh *mesh,
    const std::vector<uint32_t> *dirtyVertices) {
  return refitRasterMeshSoA(nodeName, mesh, dirtyVertices, nullptr);
}

// Buffers and CPU copies of one flat mesh, in the welded layout buildRasterGeometry uses. Replaces
// what `rmb` holds: the caller drained the frames that may still read it.
bool VulkanViewportBackend::uploadFlatRasterMesh(
    RasterMeshBuffer &rmb, const DNA::GeometryDetail &geometry,
    const Matrix4x4 &transform, AABB &box) {
  const Vec3 *P = geometry.get_attribute_data<Vec3>("P_orig");
  if (!P)
    P = geometry.get_attribute_data<Vec3>("P");
  const Vec3 *N = geometry.get_attribute_data<Vec3>("N_orig");
  if (!N)
    N = geometry.get_attribute_data<Vec3>("N");
  const Vec2 *UV = geometry.get_attribute_data<Vec2>("uv");
  const uint16_t *M = geometry.get_attribute_data<uint16_t>("materialID");
  const size_t count = geometry.get_vertex_count();
  if (!P || count < 3 || geometry.indices.size() < 3)
    return false;

  std::vector<float> positions(count * 3), normals(count * 3), uvs(count * 2);
  std::vector<uint32_t> materials(count);
  const std::vector<uint32_t> corners(geometry.indices.begin(),
                                      geometry.indices.end());
  Vec3 lo(1e18f, 1e18f, 1e18f), hi(-1e18f, -1e18f, -1e18f);
  for (size_t v = 0; v < count; ++v) {
    const Vec3 p = P[v];
    const Vec3 n = N ? N[v] : Vec3(0.0f, 1.0f, 0.0f);
    const Vec2 uv = UV ? UV[v] : Vec2(0.0f, 0.0f);
    positions[v * 3] = p.x;
    positions[v * 3 + 1] = p.y;
    positions[v * 3 + 2] = p.z;
    normals[v * 3] = n.x;
    normals[v * 3 + 1] = n.y;
    normals[v * 3 + 2] = n.z;
    uvs[v * 2] = uv.x;
    uvs[v * 2 + 1] = uv.y;
    materials[v] = M ? static_cast<uint32_t>(M[v]) : 0u;
    lo = Vec3((std::min)(lo.x, p.x), (std::min)(lo.y, p.y), (std::min)(lo.z, p.z));
    hi = Vec3((std::max)(hi.x, p.x), (std::max)(hi.y, p.y), (std::max)(hi.z, p.z));
  }

  // Same usage flags as buildRasterGeometry: the RayFusion BLAS and the shadow
  // shaders read these buffers by address.
  using Usage = VulkanRT::BufferUsage;
  const auto create = [&](size_t bytes, Usage usage) {
    VulkanRT::BufferCreateInfo info{};
    info.size = bytes;
    info.usage = usage | Usage::TRANSFER_DST;
    info.location = VulkanRT::MemoryLocation::GPU_ONLY;
    info.category = VulkanRT::VramCategory::Geometry;
    return m_device->createBuffer(info);
  };
  std::array<VulkanRT::BufferHandle, 5> fresh{
      create(positions.size() * sizeof(float),
             Usage::VERTEX | Usage::STORAGE | Usage::TRANSFER_SRC),
      create(normals.size() * sizeof(float), Usage::VERTEX | Usage::STORAGE),
      create(uvs.size() * sizeof(float), Usage::VERTEX),
      create(materials.size() * sizeof(uint32_t), Usage::VERTEX),
      create(corners.size() * sizeof(uint32_t),
             Usage::INDEX | Usage::ACCELERATION)};
  for (const auto &buffer : fresh) {
    if (buffer.buffer)
      continue;
    for (auto &made : fresh)
      if (made.buffer)
        m_device->destroyBuffer(made);
    return false;
  }
  VulkanRT::RasterUploadBatch batch(*m_device);
  batch.upload(fresh[0], positions.data(), positions.size() * sizeof(float));
  batch.upload(fresh[1], normals.data(), normals.size() * sizeof(float));
  batch.upload(fresh[2], uvs.data(), uvs.size() * sizeof(float));
  batch.upload(fresh[3], materials.data(), materials.size() * sizeof(uint32_t));
  batch.upload(fresh[4], corners.data(), corners.size() * sizeof(uint32_t));
  batch.flush();

  // In-flight frames were drained above.
  VulkanRT::BufferHandle *const old[] = {&rmb.vertexBuffer, &rmb.normalBuffer,
                                         &rmb.uvBuffer, &rmb.matIdBuffer,
                                         &rmb.indexBuffer};
  for (size_t i = 0; i < fresh.size(); ++i) {
    if (old[i]->buffer)
      m_device->destroyBuffer(*old[i]);
    *old[i] = fresh[i];
  }
  rmb.vertexCount = static_cast<uint32_t>(count);
  rmb.terrainGrid.reset();
  rmb.indexCount = static_cast<uint32_t>(corners.size());
  rmb.cpuPositions = std::move(positions);
  rmb.cpuNormals = std::move(normals);
  rmb.cpuUVs = std::move(uvs);
  rmb.cpuMatIds = std::move(materials);
  rmb.materialUsage.invalidate();
  rmb.matIdsHashValid = false; // RayFusion bounce signature cache
  rmb.scatterCut = {};
  rmb.shadowSkinBoundsValid = false;
  // Shadow groups exist only for a mesh that was never refit (revision 0).
  const uint64_t revision = rmb.shadowGeometryRevision + 1;
  rmb.shadowGeometryRevision = 0;
  rmb.shadowGroups = Backend::ShadowGroupPlan::make(rmb, corners, transform);
  if (!rmb.shadowGroups)
    rmb.shadowGeometryRevision = revision;
  box = AABB(lo, hi);
  return true;
}

bool VulkanViewportBackend::refitRasterMeshSoA(
    const std::string &nodeName, const TriangleMesh *mesh,
    const std::vector<uint32_t> *dirtyVertices, RasterRefitUploads *uploads) {
  // * Measured so the incremental path can be told apart from a full rebuild.
  // Without it, "sculpting is slow" cannot be attributed: a dab that silently
  // falls back to buildRasterGeometry looks exactly like a dab that is simply
  // expensive. If this section is ABSENT while
  // accel.vulkan_solid.raster_geometry climbs per dab, the refit is being
  // skipped -- not merely slow.
  RTPERF_SCOPE("raster.solid.soa_refit");
  if (!m_device || !m_device->isInitialized() || !mesh || !mesh->geometry)
    return false;
  const bool newTopology = MeshTopologyEdits::raster.count(nodeName) != 0;
  if (newTopology && uploads)
    return false; // recorded copies may still name the buffers a swap destroys
  if (!uploads) {
    // Standalone refits without RasterRefitUploads drain readers on CPU;
    // batched refits order writes on the single GPU queue with barriers.
    RTPERF_SCOPE("raster.solid.soa_refit.drain");
    drainInteractiveViewportInFlight();
  }
  std::lock_guard<std::recursive_mutex> lock(m_mutex);

  // The mesh has other triangles now. New buffers for this one mesh, every other
  // field (instances, cull slots) stays. False = the caller builds the scene.
  const auto swapTopology = [&]() -> bool {
    RTPERF_SCOPE("raster.mesh_swap");
    const std::string key =
        "[Raster-Solo]-" + nodeName +
        "#mesh=" + std::to_string(reinterpret_cast<uintptr_t>(mesh));
    const auto found = m_rasterMeshes.find(key);
    if (found == m_rasterMeshes.end())
      return false;
    auto &rmb = found->second;
    if (rmb.hasSkinning || rmb.isScatterGroup || rmb.isScatterProxy ||
        rmb.packedPlantIds || rmb.scatterGroupId >= 0 ||
        !rmb.proxyMeshKey.empty() || !rmb.lodMeshKeys[0].empty() ||
        !rmb.indexBuffer.buffer || rmb.instanceIndices.empty() ||
        rasterMeshHasOtherNodes(rmb, nodeName) ||
        (m_meshletMegaBuffer && m_meshletMegaBuffer->hasMesh(key)))
      return false;

    const uint32_t first = rmb.instanceIndices.front();
    AABB box;
    if (!uploadFlatRasterMesh(rmb, *mesh->geometry,
                              first < m_rasterInstances.size()
                                  ? m_rasterInstances[first].transform
                                  : (mesh->transform ? mesh->transform->getFinal()
                                                     : Matrix4x4::identity()),
                              box))
      return false;
    m_rasterMeshBBoxes[key] = box;
    for (const uint32_t index : rmb.instanceIndices) {
      if (index >= m_rasterInstances.size())
        continue;
      m_rasterInstances[index].localBBox = box;
      updateRasterInstanceWorldBBox(m_rasterInstances[index]);
    }
    if (m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf &&
        m_rasterGlobalInstBuf->isReady())
      uploadRasterInstanceBuffer(rmb);
    else
      rmb.visibleInstancesDirty = true;
    m_rasterCullBindingsDirty = true; // the cull bindings hold the triangle count
    RayFusion::shadowCasterDirty(&m_rasterShadowCacheDirty).markMesh(&rmb);
    m_interactiveViewport.dirty = true;
    MeshTopologyEdits::sceneAs.insert(key);
    MeshTopologyEdits::raster.erase(nodeName);
    if (m_rasterKeep)
      m_rasterKeep->stamps.erase(key); // other corners now
    return true;
  };
  if (newTopology)
    return swapTopology();

  auto findTargetKey = [&]() -> std::string {
    if (nodeName.empty())
      return {};
    for (const auto &ri : m_rasterInstances) {
      if (ri.nodeName == nodeName)
        return ri.meshKey;
    }
    for (const auto &ri : m_rasterInstances) {
      if (viewportMatchesNodeNameForInstance(ri.nodeName, nodeName))
        return ri.meshKey;
    }
    for (const auto &ri : m_rasterInstances) {
      if (viewportMatchesNodeNameForInstance(nodeName, ri.nodeName))
        return ri.meshKey;
    }
    return {};
  };
  const std::string targetKey = findTargetKey();
  if (targetKey.empty())
    return false;

  auto meshIt = m_rasterMeshes.find(targetKey);
  if (meshIt == m_rasterMeshes.end())
    return false;
  auto &rmb = meshIt->second;

  const DNA::GeometryDetail *g = mesh->geometry.get();
  const auto &indices = g->indices;
  const size_t numFaces = indices.size() / 3;
  // *** The raster buffer for a static flat mesh is now WELDED (one slot per
  // SoA vertex, plus an index buffer); only skinned meshes still get the 3N
  // de-indexed layout. indexCount is the authority on which one this is --
  // deriving it from a size comparison would guess wrong on a mesh whose
  // vertices happen to be used once each.
  //
  // Getting this wrong is not a crash: the slot-count test below would simply
  // fail, this refit would return false, and every sculpt dab would fall back
  // to a full buildRasterGeometry. On a large terrain that reads as "sculpting
  // got slow", which nobody connects to an indexing change.
  const bool indexedRaster = (rmb.indexBuffer.buffer && rmb.indexCount > 0);
  const size_t vertCount = indexedRaster ? g->get_vertex_count() : numFaces * 3;
  const size_t floatCount = vertCount * 3;
  const size_t uvFloatCount = vertCount * 2;
  // The slot count must match for an in-place refit; a structural change goes
  // through a full buildRasterGeometry.
  if (vertCount != rmb.vertexCount)
    return false;
  // Spawned copies show this mesh too. A body that only moved has the same local
  // vertices; one that changed its shape needs its own mesh from the full build.
  if (rasterMeshHasOtherNodes(rmb, nodeName) && !flatRasterMeshMatches(rmb, *g)) {
    invalidateRasterGeometryCache("edit_of_shared_mesh"); // the caller's full build must not be skipped
    return false;
  }

  const Vec3 *Porig = g->get_attribute_data<Vec3>("P_orig");
  if (!Porig)
    Porig = g->get_attribute_data<Vec3>("P");
  const Vec3 *Norig = g->get_attribute_data<Vec3>("N_orig");
  if (!Norig)
    Norig = g->get_attribute_data<Vec3>("N");
  const Vec2 *UV = g->get_attribute_data<Vec2>("uv");
  const uint16_t *matIDs = g->get_attribute_data<uint16_t>("materialID");
  DNA::ShapeBase shaped;
  shaped.evaluate(*g, Porig, Norig);
  if (!Porig)
    return false;

  auto ensurePreviewAttributeBuffers = [&]() {
    if (!rmb.uvBuffer.buffer) {
      VulkanRT::BufferCreateInfo uci{};
      uci.size = uvFloatCount * sizeof(float);
      uci.usage =
          VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
      uci.location = VulkanRT::MemoryLocation::GPU_ONLY;
      uci.initialData = nullptr;
      uci.category = VulkanRT::VramCategory::Geometry;
      rmb.uvBuffer = m_device->createBuffer(uci);
    }
    if (!rmb.matIdBuffer.buffer) {
      VulkanRT::BufferCreateInfo mci{};
      mci.size = vertCount * sizeof(uint32_t);
      mci.usage =
          VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
      mci.location = VulkanRT::MemoryLocation::GPU_ONLY;
      mci.initialData = nullptr;
      mci.category = VulkanRT::VramCategory::Geometry;
      rmb.matIdBuffer = m_device->createBuffer(mci);
    }
  };

  // *** Measured: 158,8 ms per refit on a 2,0M-vertex sculpted object, 126
  //   refits in one 15 s clay session = 20 s of the 80 s the session spent.
  //   The brush solver was 0,33 ms/dab and candidate gathering 0,16 ms/dab,
  //   so the cost was never in the sculpt -- it was here, and every part of
  //   it scaled with the OBJECT'S vertex count rather than the edited region:
  //     - four full-size temporaries (72 MB on a 2M mesh) built and thrown
  //       away each refit, only to be diffed against the CPU mirror;
  //     - a serial 6M-float diff scan;
  //     - the UV and materialID buffers re-uploaded IN FULL (24 MB) although
  //       a sculpt dab changes neither -- and each uploadBuffer on a GPU_ONLY
  //       buffer allocates a staging buffer, submits a single-time command
  //       buffer and BLOCKS on its fence (VulkanDevice::uploadBuffer), so an
  //       unnecessary upload costs a GPU round trip, not just bandwidth;
  //     - cpuMatIds replaced wholesale, which dropped the RayFusion matIds
  //       hash and made it recompute over every TLAS instance (see the
  //       RasterMeshBuffers comment) after every dab.
  //   The pass below fuses build + diff + mirror write: each attribute is
  //   compared against the mirror that already describes the GPU contents,
  //   written only where it differs, and uploaded STRAIGHT FROM THE MIRROR.
  //   An attribute that did not change costs zero uploads and zero cache
  //   invalidation.
  //
  //   * Sinsi failure to watch for: if a mirror ever stops describing the GPU
  //   buffer, this refit uploads NOTHING and the viewport silently shows
  //   stale geometry. Every write to a mirror therefore happens here, in the
  //   same statement as the upload that carries it to the GPU.
  ensurePreviewAttributeBuffers();

  // A mirror that has to be (re)sized cannot be diffed -- it does not
  // describe the GPU yet -- so its whole range counts as dirty.
  const bool pnFullDirty = (rmb.cpuPositions.size() != floatCount ||
                            rmb.cpuNormals.size() != floatCount);
  const bool uvFullDirty = (rmb.cpuUVs.size() != uvFloatCount);
  const bool matFullDirty = (rmb.cpuMatIds.size() != vertCount);
  if (pnFullDirty) {
    rmb.cpuPositions.assign(floatCount, 0.0f);
    rmb.cpuNormals.assign(floatCount, 0.0f);
  }
  if (uvFullDirty)
    rmb.cpuUVs.assign(uvFloatCount, 0.0f);
  if (matFullDirty)
    rmb.cpuMatIds.assign(vertCount, 0u);

  // ***** The diff below reads the WHOLE mesh (positions + normals + the
  //   mirror = ~96 MB on 2M vertices) and measured 19 ms of the 27 ms refit.
  //   When the caller hands us the exact vertices it wrote, that scan is pure
  //   overhead -- but trusting the list blindly would make a missed vertex
  //   show as stale geometry with no error at all. So: use the hint, and
  //   periodically run the full diff anyway as a self-healing audit. The
  //   audit both REPAIRS any drift (it uploads whatever it finds) and makes a
  //   systematic miss visible as audit_full_verts running above
  //   audit_hint_verts, instead of silently.
  const bool haveHint = (dirtyVertices != nullptr) && indexedRaster &&
                        !pnFullDirty && !uvFullDirty && !matFullDirty;
  constexpr uint64_t kAuditEveryNthHintedRefit = 8;
  bool auditThisCall = false;
  if (haveHint) {
    auditThisCall = (++m_soaRefitHintedCalls % kAuditEveryNthHintedRefit) == 0;
  }
  const bool useHintOnly = haveHint && !auditThisCall;

  // Dirty tracking is per chunk, and the chunk boundaries double as upload
  // run boundaries: a spatially local edit collapses into a few contiguous
  // uploads instead of one min..max span that covers the whole buffer
  // whenever the brush happens to touch two vertices far apart in SoA order.
  constexpr int kChunks = 256;
  std::vector<uint32_t> pnLo(kChunks, UINT32_MAX), pnHi(kChunks, 0);
  std::vector<uint32_t> uvLo(kChunks, UINT32_MAX), uvHi(kChunks, 0);
  std::vector<uint32_t> miLo(kChunks, UINT32_MAX), miHi(kChunks, 0);

  // Flat raster verts are LOCAL (P_orig) -- the raster instance carries the
  // mesh transform -- so this mirrors updateRasterMeshFromTriangles' shared
  // transform branch. For a welded (indexed) raster the slot index IS the SoA
  // vertex index, so the GPU index buffer stays valid and is never re-uploaded.
  if (useHintOnly || auditThisCall) {
    // Write the hinted slots into the mirror and mark their chunks. For a
    // welded (indexed) raster the slot index IS the SoA vertex index.
    RTPERF_SCOPE("raster.solid.soa_refit.hint_apply");
    for (const uint32_t v : *dirtyVertices) {
      const size_t slot = static_cast<size_t>(v);
      if (slot >= vertCount)
        continue;
      const Vec3 p = Porig[v];
      const Vec3 n = Norig ? Norig[v] : Vec3(0.0f, 1.0f, 0.0f);
      float *dp = &rmb.cpuPositions[slot * 3];
      float *dn = &rmb.cpuNormals[slot * 3];
      dp[0] = p.x;
      dp[1] = p.y;
      dp[2] = p.z;
      dn[0] = n.x;
      dn[1] = n.y;
      dn[2] = n.z;
      const int c =
          static_cast<int>(slot * kChunks / (vertCount ? vertCount : 1));
      const int ci = (c < 0) ? 0 : (c >= kChunks ? kChunks - 1 : c);
      const uint32_t s = static_cast<uint32_t>(slot);
      if (s < pnLo[ci])
        pnLo[ci] = s;
      if (s > pnHi[ci])
        pnHi[ci] = s;
    }
    if (auditThisCall) {
      size_t hintVerts = 0;
      for (int c = 0; c < kChunks; ++c) {
        if (pnLo[c] != UINT32_MAX)
          hintVerts += (size_t)pnHi[c] - pnLo[c] + 1;
      }
      rtperf::recordFast("raster.solid.soa_refit.audit_hint_verts",
                         (double)hintVerts);
    }
  }
  if (!useHintOnly) {
    RTPERF_SCOPE("raster.solid.soa_refit.diff");
#pragma omp parallel for if (vertCount >= 8192)                                \
    num_threads(get_omp_threads_limit()) schedule(static)
    for (int c = 0; c < kChunks; ++c) {
      const size_t begin = vertCount * static_cast<size_t>(c) / kChunks;
      const size_t end = vertCount * static_cast<size_t>(c + 1) / kChunks;
      uint32_t pLo = UINT32_MAX, pHi = 0, uLo = UINT32_MAX, uHi = 0,
               mLo = UINT32_MAX, mHi = 0;
      for (size_t slot = begin; slot < end; ++slot) {
        const uint32_t soaV =
            indexedRaster ? static_cast<uint32_t>(slot) : indices[slot];
        const uint32_t s = static_cast<uint32_t>(slot);

        const Vec3 p = Porig[soaV];
        const Vec3 n = Norig ? Norig[soaV] : Vec3(0.0f, 1.0f, 0.0f);
        float *dp = &rmb.cpuPositions[slot * 3];
        float *dn = &rmb.cpuNormals[slot * 3];
        if (dp[0] != p.x || dp[1] != p.y || dp[2] != p.z || dn[0] != n.x ||
            dn[1] != n.y || dn[2] != n.z) {
          dp[0] = p.x;
          dp[1] = p.y;
          dp[2] = p.z;
          dn[0] = n.x;
          dn[1] = n.y;
          dn[2] = n.z;
          if (s < pLo)
            pLo = s;
          if (s > pHi)
            pHi = s;
        }

        if (UV) {
          const Vec2 uv = UV[soaV];
          float *du = &rmb.cpuUVs[slot * 2];
          if (du[0] != uv.x || du[1] != uv.y) {
            du[0] = uv.x;
            du[1] = uv.y;
            if (s < uLo)
              uLo = s;
            if (s > uHi)
              uHi = s;
          }
        }

        uint32_t mid = matIDs ? static_cast<uint32_t>(matIDs[soaV]) : 0u;
        if (rmb.cpuMatIds[slot] != mid) {
          rmb.cpuMatIds[slot] = mid;
          if (s < mLo)
            mLo = s;
          if (s > mHi)
            mHi = s;
        }
      }
      // The hint pass above may already have marked this chunk; keep the
      // union so an audit call never narrows what the hint claimed.
      if (pLo < pnLo[c])
        pnLo[c] = pLo;
      if (pHi > pnHi[c])
        pnHi[c] = pHi;
      uvLo[c] = uLo;
      uvHi[c] = uHi;
      miLo[c] = mLo;
      miHi[c] = mHi;
    }
    if (auditThisCall) {
      size_t fullVerts = 0;
      for (int c = 0; c < kChunks; ++c) {
        if (pnLo[c] != UINT32_MAX)
          fullVerts += (size_t)pnHi[c] - pnLo[c] + 1;
      }
      // Should track audit_hint_verts. Persistently higher = the hint is
      // missing writes, and the geometry between audits was stale.
      rtperf::recordFast("raster.solid.soa_refit.audit_full_verts",
                         (double)fullVerts);
    }
  }

  struct SlotRun {
    size_t begin;
    size_t end;
  }; // [begin, end) in vertex slots
  // Merging tolerates a small clean gap on purpose: re-uploading a few extra
  // KB is a memcpy, while splitting into another upload costs a staging
  // allocation plus a fence wait.
  auto buildRuns = [&](const std::vector<uint32_t> &lo,
                       const std::vector<uint32_t> &hi, bool fullDirty) {
    std::vector<SlotRun> runs;
    if (fullDirty) {
      if (vertCount > 0)
        runs.push_back(SlotRun{0, vertCount});
      return runs;
    }
    constexpr size_t kGapSlots = 4096;
    constexpr size_t kMaxRuns = 4;
    for (int c = 0; c < kChunks; ++c) {
      if (lo[c] == UINT32_MAX)
        continue;
      const size_t b = lo[c];
      const size_t e = static_cast<size_t>(hi[c]) + 1;
      if (!runs.empty() && b <= runs.back().end + kGapSlots)
        runs.back().end = e;
      else
        runs.push_back(SlotRun{b, e});
    }
    if (runs.size() > kMaxRuns) {
      const SlotRun span{runs.front().begin, runs.back().end};
      runs.assign(1, span);
    }
    return runs;
  };

  const auto upload = [&](const VulkanRT::BufferHandle &buf, const void *data,
                          uint64_t size, uint64_t offset) {
    if (uploads) {
      uploads->upload(buf, data, size, offset);
    } else {
      m_device->uploadBuffer(buf, data, size, offset);
    }
  };
  auto uploadFloatRuns = [&](const VulkanRT::BufferHandle &buf,
                             const std::vector<float> &mirror, size_t comps,
                             const std::vector<SlotRun> &runs) {
    if (!buf.buffer)
      return;
    for (const SlotRun &r : runs) {
      upload(buf, mirror.data() + r.begin * comps,
             static_cast<uint64_t>(r.end - r.begin) * comps * sizeof(float),
             static_cast<uint64_t>(r.begin) * comps * sizeof(float));
    }
  };

  const std::vector<SlotRun> pnRuns = buildRuns(pnLo, pnHi, pnFullDirty);
  const std::vector<SlotRun> uvRuns = buildRuns(uvLo, uvHi, uvFullDirty);
  const std::vector<SlotRun> matRuns = buildRuns(miLo, miHi, matFullDirty);
  if ((!pnRuns.empty() || !uvRuns.empty() || !matRuns.empty()) && rmb.scatterCut.drawable())
    rmb.scatterCut = {};

  if (!pnRuns.empty()) {
    RTPERF_SCOPE("raster.solid.soa_refit.upload_pos_nrm");
    uploadFloatRuns(rmb.vertexBuffer, rmb.cpuPositions, 3, pnRuns);
    uploadFloatRuns(rmb.normalBuffer, rmb.cpuNormals, 3, pnRuns);
  }
  if (!uvRuns.empty()) {
    RTPERF_SCOPE("raster.solid.soa_refit.upload_uv");
    uploadFloatRuns(rmb.uvBuffer, rmb.cpuUVs, 2, uvRuns);
  }
  if (!matRuns.empty()) {
    RTPERF_SCOPE("raster.solid.soa_refit.upload_matid");
    if (rmb.matIdBuffer.buffer) {
      for (const SlotRun &r : matRuns) {
        upload(rmb.matIdBuffer, rmb.cpuMatIds.data() + r.begin,
               static_cast<uint64_t>(r.end - r.begin) * sizeof(uint32_t),
               static_cast<uint64_t>(r.begin) * sizeof(uint32_t));
      }
    }
    // Dropped ONLY on a real materialID change: doing it unconditionally is
    // what made RayFusion re-hash every TLAS instance after each dab.
    rmb.materialUsage.invalidate();
    rmb.matIdsHashValid = false; // RayFusion bounce signature cache
  }

  // ★★★ Positions moved => the cached LOCAL bounds moved with them. The GPU
  //   cull (raster_cull.comp) tests a sphere built from ri.worldBBox, which
  //   comes from m_rasterMeshBBoxes[meshKey] captured at build time. A rigid
  //   body bakes its pose into P_orig (transform handle untouched), so without
  //   this refresh the cull sphere stays at the authored spot while the mesh
  //   is drawn elsewhere: the object pops out whenever the stale sphere leaves
  //   the frustum (close camera, sideways look). Static meshes never refit.
  if (!pnRuns.empty() && !rmb.hasSkinning) {
    AABB box;
    bool boxOk = false;
    if (useHintOnly) {
      // Sparse edit (sculpt): growth-only from the hinted vertices keeps
      // this O(hint); the periodic audit pass below does the exact scan.
      const auto known = m_rasterMeshBBoxes.find(targetKey);
      if (known != m_rasterMeshBBoxes.end() && known->second.is_valid()) {
        Vec3 lo = known->second.min, hi = known->second.max;
        for (const uint32_t v : *dirtyVertices) {
          if (v >= vertCount)
            continue;
          const Vec3 p = Porig[v];
          lo.x = (std::min)(lo.x, p.x);
          lo.y = (std::min)(lo.y, p.y);
          lo.z = (std::min)(lo.z, p.z);
          hi.x = (std::max)(hi.x, p.x);
          hi.y = (std::max)(hi.y, p.y);
          hi.z = (std::max)(hi.z, p.z);
        }
        box = AABB(lo, hi);
        boxOk = true;
      }
    }
    if (!boxOk && rmb.cpuPositions.size() >= 3) {
      Vec3 lo(1e18f, 1e18f, 1e18f), hi(-1e18f, -1e18f, -1e18f);
      const float *cp = rmb.cpuPositions.data();
      for (size_t i = 0; i + 2 < rmb.cpuPositions.size(); i += 3) {
        lo.x = (std::min)(lo.x, cp[i]);
        hi.x = (std::max)(hi.x, cp[i]);
        lo.y = (std::min)(lo.y, cp[i + 1]);
        hi.y = (std::max)(hi.y, cp[i + 1]);
        lo.z = (std::min)(lo.z, cp[i + 2]);
        hi.z = (std::max)(hi.z, cp[i + 2]);
      }
      box = AABB(lo, hi);
      boxOk = true;
    }
    if (boxOk && box.is_valid()) {
      m_rasterMeshBBoxes[targetKey] = box;
      for (const uint32_t instIdx : rmb.instanceIndices) {
        if (instIdx >= m_rasterInstances.size())
          continue;
        auto &ri = m_rasterInstances[instIdx];
        ri.localBBox = box;
        updateRasterInstanceWorldBBox(ri);
      }
      if (m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf &&
          m_rasterGlobalInstBuf->isReady()) {
        // Cost is proportional to this mesh's instances: rewrites the
        // bound + matrix slots for this mesh only (mapped write, no drain).
        uploadRasterInstanceBuffer(rmb);
      } else {
        rmb.visibleInstancesDirty = true; // CPU cull path re-reads worldBBox
      }
    }
  }

  if (!pnRuns.empty() || !uvRuns.empty() || !matRuns.empty()) {
    ++rmb.shadowGeometryRevision;
    rmb.shadowSkinBoundsValid = false;
    RayFusion::shadowCasterDirty(&m_rasterShadowCacheDirty).markMesh(&rmb);
    m_interactiveViewport.dirty = true;
  }
  return true;
}

bool VulkanViewportBackend::patchRasterMeshTriangles(
    const std::string &nodeName, const std::vector<size_t> &dirtyIndices,
    const std::vector<std::pair<int, std::shared_ptr<Triangle>>> &meshEntries) {
  if (!m_device || !m_device->isInitialized() || dirtyIndices.empty() ||
      meshEntries.empty()) {
    return false;
  }
  drainInteractiveViewportInFlight();
  std::lock_guard<std::recursive_mutex> lock(m_mutex);

  auto findTargetKey = [&]() -> std::string {
    if (nodeName.empty())
      return {};
    for (const auto &ri : m_rasterInstances) {
      if (ri.nodeName == nodeName)
        return ri.meshKey;
    }
    for (const auto &ri : m_rasterInstances) {
      if (viewportMatchesNodeNameForInstance(ri.nodeName, nodeName))
        return ri.meshKey;
    }
    for (const auto &ri : m_rasterInstances) {
      if (viewportMatchesNodeNameForInstance(nodeName, ri.nodeName))
        return ri.meshKey;
    }
    return {};
  };
  const std::string targetKey = findTargetKey();
  if (targetKey.empty())
    return false;

  auto meshIt = m_rasterMeshes.find(targetKey);
  if (meshIt == m_rasterMeshes.end())
    return false;

  auto &rmb = meshIt->second;
  if (rasterMeshHasOtherNodes(rmb, nodeName)) {
    // A copy shows this mesh too: the full build gives each its own. A birth does not raise the
    // scene generation far enough for that build to start by itself.
    invalidateRasterGeometryCache("edit_of_shared_mesh");
    return false;
  }
  if (rmb.scatterCut.drawable()) rmb.scatterCut = {};
  const size_t expectedVertCount = meshEntries.size() * 3;
  const size_t expectedFloatCount = expectedVertCount * 3;

  if (rmb.vertexCount != static_cast<uint32_t>(expectedVertCount) ||
      rmb.cpuPositions.size() != expectedFloatCount) {
    return false;
  }

  std::vector<size_t> sortedDirty = dirtyIndices;
  std::sort(sortedDirty.begin(), sortedDirty.end());
  sortedDirty.erase(std::unique(sortedDirty.begin(), sortedDirty.end()),
                    sortedDirty.end());

  size_t dirtyMinFloat = expectedFloatCount;
  size_t dirtyMaxFloat = 0;

  TriangleMesh *lastParentMesh = nullptr;
  const Vec3 *cachedPositions = nullptr;
  const Vec3 *cachedNormals = nullptr;
  const Vec3 *cachedOrigPositions = nullptr;
  const Vec3 *cachedOrigNormals = nullptr;
  const std::vector<uint32_t, DNA::AlignedAllocator<uint32_t, 32>>
      *cachedIndices = nullptr;
  bool hasGeometry = false;

  for (const size_t triIdx : sortedDirty) {
    if (triIdx >= meshEntries.size())
      continue;
    const auto &tri = meshEntries[triIdx].second;
    if (!tri)
      continue;

    const size_t baseFloat = triIdx * 9;
    if (baseFloat + 8 >= expectedFloatCount)
      continue;

    const bool hasSharedTransform = (tri->getTransformPtr() != nullptr);

    Vec3 verts[3];
    Vec3 norms[3];
    bool resolved = false;

    if (tri->parentMesh) {
      if (tri->parentMesh.get() != lastParentMesh) {
        lastParentMesh = tri->parentMesh.get();
        if (lastParentMesh->geometry) {
          cachedPositions =
              lastParentMesh->geometry->get_attribute_data<Vec3>("P");
          cachedNormals =
              lastParentMesh->geometry->get_attribute_data<Vec3>("N");
          cachedOrigPositions =
              lastParentMesh->geometry->get_attribute_data<Vec3>("P_orig");
          cachedOrigNormals =
              lastParentMesh->geometry->get_attribute_data<Vec3>("N_orig");
          cachedIndices = &lastParentMesh->geometry->indices;
          hasGeometry = (cachedPositions != nullptr) &&
                        (cachedIndices != nullptr) && (!cachedIndices->empty());
        } else {
          hasGeometry = false;
        }
      }

      if (hasGeometry) {
        uint32_t faceIdx = tri->faceIndex;
        uint32_t baseIdx = faceIdx * 3;
        uint32_t i0 = (*cachedIndices)[baseIdx + 0];
        uint32_t i1 = (*cachedIndices)[baseIdx + 1];
        uint32_t i2 = (*cachedIndices)[baseIdx + 2];

        if (hasSharedTransform) {
          if (tri->hasSkinData()) {
            verts[0] = tri->getOriginalVertexPosition(0);
            verts[1] = tri->getOriginalVertexPosition(1);
            verts[2] = tri->getOriginalVertexPosition(2);
          } else {
            verts[0] = cachedOrigPositions ? cachedOrigPositions[i0]
                                           : cachedPositions[i0];
            verts[1] = cachedOrigPositions ? cachedOrigPositions[i1]
                                           : cachedPositions[i1];
            verts[2] = cachedOrigPositions ? cachedOrigPositions[i2]
                                           : cachedPositions[i2];
          }
          norms[0] = cachedOrigNormals
                         ? cachedOrigNormals[i0]
                         : (cachedNormals ? cachedNormals[i0] : Vec3(0, 1, 0));
          norms[1] = cachedOrigNormals
                         ? cachedOrigNormals[i1]
                         : (cachedNormals ? cachedNormals[i1] : Vec3(0, 1, 0));
          norms[2] = cachedOrigNormals
                         ? cachedOrigNormals[i2]
                         : (cachedNormals ? cachedNormals[i2] : Vec3(0, 1, 0));
        } else {
          verts[0] = cachedPositions[i0];
          verts[1] = cachedPositions[i1];
          verts[2] = cachedPositions[i2];
          norms[0] = cachedOrigNormals
                         ? cachedOrigNormals[i0]
                         : (cachedNormals ? cachedNormals[i0] : Vec3(0, 1, 0));
          norms[1] = cachedOrigNormals
                         ? cachedOrigNormals[i1]
                         : (cachedNormals ? cachedNormals[i1] : Vec3(0, 1, 0));
          norms[2] = cachedOrigNormals
                         ? cachedOrigNormals[i2]
                         : (cachedNormals ? cachedNormals[i2] : Vec3(0, 1, 0));
        }
        resolved = true;
      }
    }

    if (!resolved) {
      for (int v = 0; v < 3; ++v) {
        verts[v] = hasSharedTransform ? tri->getOriginalVertexPosition(v)
                                      : tri->getVertexPosition(v);
        norms[v] = tri->getOriginalVertexNormal(v);
      }
    }

    for (int v = 0; v < 3; ++v) {
      const size_t idx = baseFloat + static_cast<size_t>(v) * 3;
      rmb.cpuPositions[idx] = verts[v].x;
      rmb.cpuPositions[idx + 1] = verts[v].y;
      rmb.cpuPositions[idx + 2] = verts[v].z;
      rmb.cpuNormals[idx] = norms[v].x;
      rmb.cpuNormals[idx + 1] = norms[v].y;
      rmb.cpuNormals[idx + 2] = norms[v].z;
    }

    if (baseFloat < dirtyMinFloat)
      dirtyMinFloat = baseFloat;
    if (baseFloat + 8 > dirtyMaxFloat)
      dirtyMaxFloat = baseFloat + 8;
  }

  std::vector<std::pair<size_t, size_t>> dirtyRuns;
  dirtyRuns.reserve((std::min)(sortedDirty.size(), size_t(64)));
  if (!sortedDirty.empty()) {
    size_t runStart = sortedDirty.front();
    size_t prev = sortedDirty.front();
    for (size_t i = 1; i < sortedDirty.size(); ++i) {
      const size_t triIdx = sortedDirty[i];
      if (triIdx == prev + 1) {
        prev = triIdx;
        continue;
      }
      dirtyRuns.emplace_back(runStart, prev);
      runStart = prev = triIdx;
    }
    dirtyRuns.emplace_back(runStart, prev);
  }

  const size_t dirtyTriCount = sortedDirty.size();
  const size_t spanTriCount = (dirtyMinFloat <= dirtyMaxFloat)
                                  ? ((dirtyMaxFloat - dirtyMinFloat + 1) / 9)
                                  : 0;
  const bool smallBrushLikeUpdate = dirtyTriCount > 0 && dirtyTriCount <= 96;
  const bool spanIsReasonable = dirtyTriCount > 0 && spanTriCount > 0 &&
                                spanTriCount <= dirtyTriCount * 6;
  const bool shouldUploadAsSingleSpan =
      dirtyRuns.empty() || dirtyRuns.size() > 64 ||
      (smallBrushLikeUpdate && spanIsReasonable);

  if (shouldUploadAsSingleSpan && dirtyMinFloat <= dirtyMaxFloat) {
    dirtyMinFloat = (dirtyMinFloat / 3) * 3;
    dirtyMaxFloat = ((dirtyMaxFloat / 3) + 1) * 3;
    if (dirtyMaxFloat > expectedFloatCount)
      dirtyMaxFloat = expectedFloatCount;

    const uint64_t byteOffset = dirtyMinFloat * sizeof(float);
    const uint64_t byteSize = (dirtyMaxFloat - dirtyMinFloat) * sizeof(float);

    m_device->uploadBuffer(rmb.vertexBuffer, &rmb.cpuPositions[dirtyMinFloat],
                           byteSize, byteOffset);
    m_device->uploadBuffer(rmb.normalBuffer, &rmb.cpuNormals[dirtyMinFloat],
                           byteSize, byteOffset);
  } else {
    for (const auto &[runStart, runEnd] : dirtyRuns) {
      const size_t runStartFloat = runStart * 9;
      size_t runEndFloat = runEnd * 9 + 9;
      if (runStartFloat >= expectedFloatCount) {
        continue;
      }
      if (runEndFloat > expectedFloatCount) {
        runEndFloat = expectedFloatCount;
      }

      const uint64_t byteOffset = runStartFloat * sizeof(float);
      const uint64_t byteSize = (runEndFloat - runStartFloat) * sizeof(float);
      if (byteSize == 0) {
        continue;
      }

      m_device->uploadBuffer(rmb.vertexBuffer, &rmb.cpuPositions[runStartFloat],
                             byteSize, byteOffset);
      m_device->uploadBuffer(rmb.normalBuffer, &rmb.cpuNormals[runStartFloat],
                             byteSize, byteOffset);
    }
  }

  ++rmb.shadowGeometryRevision;
  rmb.shadowSkinBoundsValid = false;
  RayFusion::shadowCasterDirty(&m_rasterShadowCacheDirty).markMesh(&rmb);
  m_interactiveViewport.dirty = true;
  return true;
}

void VulkanViewportBackend::buildRasterGeometry(
    const std::vector<std::shared_ptr<Hittable>> &sourceObjects) {
#ifdef RT_PLAYER
  const auto& objects = sourceObjects;
#else
  CharacterStudio::Objects subset;
  const auto& objects = CharacterStudio::filter(sourceObjects, subset) ? subset : sourceObjects;
#endif
  RTPERF_SCOPE("accel.vulkan_solid.raster_geometry");
  if (!m_device || !m_device->isInitialized()) {
    SCENE_LOG_WARN("[ViewportRaster] buildRasterGeometry skipped: device not "
                   "initialized. objects=" +
                   std::to_string(objects.size()));
    return;
  }
  drainInteractiveViewportInFlight();
  const auto rasterBuildStart = std::chrono::steady_clock::now();

  // Skip rebuild if raster cache is still valid for the current scene
  // generation.
  {
    using ::g_scene_geometry_generation; // block-scope extern would name the
                                         // enclosing namespace on conforming
                                         // compilers
    const uint64_t curGen =
        g_scene_geometry_generation.load(std::memory_order_acquire);
    const uint64_t prevGen = m_rasterBuiltGeometryGeneration;
    if (!m_rasterMeshes.empty() && m_rasterBuiltGeometryGeneration == curGen) {
      // Naming the stamper is what made this cache's one real failure findable:
      // a PARTIAL refresh had written the token, so this early-out silently
      // dropped a full rebuild. Keep the attribution in the log.
      SCENE_LOG_INFO(
          std::string("[ViewportRaster] buildRasterGeometry early-out: gen=") +
          std::to_string(curGen) + " stampedBy=" + m_rasterBuiltGenSource +
          " meshes=" + std::to_string(m_rasterMeshes.size()) +
          " objects=" + std::to_string(objects.size()));
      m_rasterGeometryDirty = false;
      return;
    }
    (void)prevGen;
    /* SCENE_LOG_INFO("[ViewportRaster] buildRasterGeometry starting: gen " +
                    std::to_string(prevGen) + " -> " + std::to_string(curGen) +
                    " objects=" + std::to_string(objects.size()) +
                    " prevMeshes=" + std::to_string(m_rasterMeshes.size()));*/
  }

  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  m_device->waitIdle();

  // Unchanged meshes of the build before this one stay (RasterMeshKeep.h).
  RTPERF_FRAME_SCOPE("raster.build");
  if (!m_rasterKeep)
    m_rasterKeep = std::make_shared<RasterKeep::State>();
  RasterKeep::State &keep = *m_rasterKeep;
  const RasterKeep::State keptBefore = std::exchange(keep, {});
  const bool keepMeshes = RasterKeep::enabled() && !m_rasterMeshes.empty();
  decltype(m_rasterMeshes) meshesBefore;
  decltype(m_foliageWindRecords) windBefore;
  decltype(m_foliageWindSourceStats) windStatsBefore;
  if (keepMeshes) {
    meshesBefore.swap(m_rasterMeshes);
    windBefore.swap(m_foliageWindRecords);
    windStatsBefore.swap(m_foliageWindSourceStats);
  }
  RasterKeep::Previous previous(std::move(meshesBefore));
  for (auto &entry : previous.left()) {
    if (entry.second.instanceBuffer.buffer)
      m_device->destroyBuffer(entry.second.instanceBuffer);
    entry.second.instanceBuffer = {};
    RasterKeep::detach(entry.second);
  }
  destroyAllRasterMeshes();

  auto hasInstancePrefix = [](const std::string &nodeName) -> bool {
    return nodeName.rfind("_inst_gid", 0) == 0;
  };

  size_t baseObjectCount = objects.size();
  while (baseObjectCount > 0) {
    const auto &obj = objects[baseObjectCount - 1];
    auto inst = std::dynamic_pointer_cast<HittableInstance>(obj);
    if (!inst || !hasInstancePrefix(inst->node_name)) {
      break;
    }
    --baseObjectCount;
  }

  auto buildSkinBuffersForTrianglePtrs =
      [](const std::vector<const Triangle *> &triangles, uint32_t vertexCount,
         std::vector<int32_t> &boneIndices, std::vector<float> &boneWeights) {
        boneIndices.assign(static_cast<size_t>(vertexCount) * 4, -1);
        boneWeights.assign(static_cast<size_t>(vertexCount) * 4, 0.0f);

        auto fillRange = [&triangles, &boneIndices, &boneWeights](size_t start,
                                                                  size_t end) {
          for (size_t i = start; i < end; ++i) {
            const Triangle *tri = triangles[i];
            if (!tri)
              continue;
            for (int v = 0; v < 3; ++v) {
              const auto &weights = tri->getSkinBoneWeights(v);
              const size_t base = (i * 3 + static_cast<size_t>(v)) * 4;
              for (int w = 0; w < 4; ++w) {
                if (w < static_cast<int>(weights.size())) {
                  boneIndices[base + static_cast<size_t>(w)] = weights[w].first;
                  boneWeights[base + static_cast<size_t>(w)] =
                      weights[w].second;
                }
              }
            }
          }
        };

        constexpr size_t kSkinParallelThreshold = 4096;
        unsigned skinThreads = std::thread::hardware_concurrency();
        if (skinThreads == 0)
          skinThreads = 4;

        const size_t count = triangles.size();
        if (count < kSkinParallelThreshold || skinThreads < 2) {
          fillRange(0, count);
        } else {
          const size_t chunk = (count + skinThreads - 1) / skinThreads;
          std::vector<std::future<void>> futures;
          futures.reserve(skinThreads);
          for (unsigned t = 0; t < skinThreads; ++t) {
            const size_t s = t * chunk;
            const size_t e = (std::min)(s + chunk, count);
            if (s >= e)
              break;
            futures.push_back(std::async(std::launch::async, fillRange, s, e));
          }
          for (auto &f : futures)
            f.get();
        }
      };

  // Triangle-list sources of old scenes: the same content stays.
  const auto keepTriangleMesh =
      [&](const std::string &key, const std::vector<const Triangle *> &valid,
          const std::vector<float> &positions, const std::vector<float> &normals,
          const std::vector<float> &uvs, const std::vector<uint32_t> &matIds) {
        const auto *old = previous.candidate(key);
        return old && !old->hasSkinning && !old->indexCount &&
               RasterKeep::same(old->cpuPositions, positions) &&
               RasterKeep::same(old->cpuNormals, normals) &&
               RasterKeep::same(old->cpuUVs, uvs) &&
               RasterKeep::same(old->cpuMatIds, matIds) &&
               std::none_of(valid.begin(), valid.end(),
                            [](const Triangle *t) { return t->hasSkinData(); }) &&
               previous.take(key, m_rasterMeshes);
      };

  auto ensureRasterMeshForTriangles =
      [&](const std::string &meshKey,
          const std::vector<std::shared_ptr<Triangle>> &triangles) {
        if (triangles.empty())
          return;
        if (m_rasterMeshes.find(meshKey) != m_rasterMeshes.end())
          return;

        // Filter nulls into a compact raw-pointer list so the parallel
        // extraction can index output slots directly (9 floats pos + 9 normals
        // + 6 uvs + 3 matIds per triangle). High-poly foliage sources (50-100K
        // tri) used to burn a single core here during raster prep.
        std::vector<const Triangle *> valid;
        valid.reserve(triangles.size());
        for (const auto &t : triangles) {
          if (t)
            valid.push_back(t.get());
        }
        if (valid.empty())
          return;

        const size_t validCount = valid.size();
        std::vector<float> positions(validCount * 9);
        std::vector<float> normals(validCount * 9);
        std::vector<float> uvs(validCount * 6);
        std::vector<uint32_t> matIds(validCount * 3);

        struct LocalBBox {
          Vec3 bMin;
          Vec3 bMax;
        };

        auto extractRange = [&valid, &positions, &normals, &uvs,
                             &matIds](size_t start, size_t end) -> LocalBBox {
          Vec3 bMin(1e18f, 1e18f, 1e18f), bMax(-1e18f, -1e18f, -1e18f);
          for (size_t i = start; i < end; ++i) {
            const Triangle *t = valid[i];
            auto [uv0, uv1, uv2] = t->getUVCoordinates();
            const Vec2 triUvs[3] = {uv0, uv1, uv2};
            const uint32_t triMatId = static_cast<uint32_t>(t->getMaterialID());
            const size_t posBase = i * 9;
            const size_t uvBase = i * 6;
            const size_t matBase = i * 3;
            for (int v = 0; v < 3; ++v) {
              Vec3 p = t->getOriginalVertexPosition(v);
              Vec3 n = t->getOriginalVertexNormal(v);
              positions[posBase + v * 3 + 0] = p.x;
              positions[posBase + v * 3 + 1] = p.y;
              positions[posBase + v * 3 + 2] = p.z;
              normals[posBase + v * 3 + 0] = n.x;
              normals[posBase + v * 3 + 1] = n.y;
              normals[posBase + v * 3 + 2] = n.z;
              uvs[uvBase + v * 2 + 0] = triUvs[v].x;
              uvs[uvBase + v * 2 + 1] = triUvs[v].y;
              matIds[matBase + v] = triMatId;
              bMin.x = (std::min)(bMin.x, p.x);
              bMin.y = (std::min)(bMin.y, p.y);
              bMin.z = (std::min)(bMin.z, p.z);
              bMax.x = (std::max)(bMax.x, p.x);
              bMax.y = (std::max)(bMax.y, p.y);
              bMax.z = (std::max)(bMax.z, p.z);
            }
          }
          return {bMin, bMax};
        };

        Vec3 bMin(1e18f, 1e18f, 1e18f), bMax(-1e18f, -1e18f, -1e18f);
        constexpr size_t kExtractParallelThreshold = 4096;
        unsigned extract_threads = std::thread::hardware_concurrency();
        if (extract_threads == 0)
          extract_threads = 4;

        if (validCount < kExtractParallelThreshold || extract_threads < 2) {
          LocalBBox lbb = extractRange(0, validCount);
          bMin = lbb.bMin;
          bMax = lbb.bMax;
        } else {
          const size_t chunk =
              (validCount + extract_threads - 1) / extract_threads;
          std::vector<std::future<LocalBBox>> futures;
          futures.reserve(extract_threads);
          for (unsigned t = 0; t < extract_threads; ++t) {
            const size_t s = t * chunk;
            const size_t e = (std::min)(s + chunk, validCount);
            if (s >= e)
              break;
            futures.push_back(
                std::async(std::launch::async, extractRange, s, e));
          }
          for (auto &f : futures) {
            LocalBBox lbb = f.get();
            bMin.x = (std::min)(bMin.x, lbb.bMin.x);
            bMin.y = (std::min)(bMin.y, lbb.bMin.y);
            bMin.z = (std::min)(bMin.z, lbb.bMin.z);
            bMax.x = (std::max)(bMax.x, lbb.bMax.x);
            bMax.y = (std::max)(bMax.y, lbb.bMax.y);
            bMax.z = (std::max)(bMax.z, lbb.bMax.z);
          }
        }

        static std::unordered_set<std::string> loggedBuildKeys;
        if (loggedBuildKeys.insert(meshKey).second) {
          uint32_t minMat = 0;
          uint32_t maxMat = 0;
          std::unordered_set<uint32_t> uniqueMatIds;
          std::string sampleList;
          if (!matIds.empty()) {
            minMat = matIds[0];
            maxMat = matIds[0];
            const size_t previewCount = std::min<size_t>(matIds.size(), 8);
            for (size_t i = 0; i < matIds.size(); ++i) {
              const uint32_t matId = matIds[i];
              minMat = (std::min)(minMat, matId);
              maxMat = (std::max)(maxMat, matId);
              uniqueMatIds.insert(matId);
              if (i < previewCount) {
                if (!sampleList.empty())
                  sampleList += ",";
                sampleList += std::to_string(matId);
              }
            }
          }
          SCENE_LOG_INFO("[MaterialPreview] matIds build mesh='" + meshKey +
                         "' verts=" + std::to_string(matIds.size()) +
                         " unique=" + std::to_string(uniqueMatIds.size()) +
                         " min=" + std::to_string(minMat) +
                         " max=" + std::to_string(maxMat) + " sample=[" +
                         sampleList + "]");
        }

        // Cache the local bounding box for this mesh key
        m_rasterMeshBBoxes[meshKey] = AABB(bMin, bMax);
        if (keepTriangleMesh(meshKey, valid, positions, normals, uvs, matIds))
          return;

        RasterMeshBuffer rmb;
        rmb.vertexCount = static_cast<uint32_t>(positions.size() / 3);
        VulkanRT::BufferCreateInfo vci{};
        vci.size = positions.size() * sizeof(float);
        vci.usage = VulkanRT::BufferUsage::VERTEX |
                    VulkanRT::BufferUsage::TRANSFER_DST |
                    VulkanRT::BufferUsage::STORAGE |
                    VulkanRT::BufferUsage::TRANSFER_SRC;
        vci.location = VulkanRT::MemoryLocation::GPU_ONLY;
        vci.initialData = nullptr;
        vci.category = VulkanRT::VramCategory::Geometry;
        rmb.vertexBuffer = m_device->createBuffer(vci);

        VulkanRT::BufferCreateInfo nci{};
        nci.size = normals.size() * sizeof(float);
        nci.usage = VulkanRT::BufferUsage::VERTEX |
                    VulkanRT::BufferUsage::TRANSFER_DST |
                    VulkanRT::BufferUsage::STORAGE;
        nci.location = VulkanRT::MemoryLocation::GPU_ONLY;
        nci.initialData = nullptr;
        nci.category = VulkanRT::VramCategory::Geometry;
        rmb.normalBuffer = m_device->createBuffer(nci);

        // UV buffer — required for material-preview texture sampling
        VulkanRT::BufferCreateInfo uci{};
        uci.size = uvs.size() * sizeof(float);
        uci.usage =
            VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
        uci.location = VulkanRT::MemoryLocation::GPU_ONLY;
        uci.initialData = nullptr;
        uci.category = VulkanRT::VramCategory::Geometry;
        rmb.uvBuffer = m_device->createBuffer(uci);

        // Material-ID buffer — per-vertex uint32
        VulkanRT::BufferCreateInfo mci{};
        mci.size = matIds.size() * sizeof(uint32_t);
        mci.usage =
            VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
        mci.location = VulkanRT::MemoryLocation::GPU_ONLY;
        mci.initialData = nullptr;
        mci.category = VulkanRT::VramCategory::Geometry;
        rmb.matIdBuffer = m_device->createBuffer(mci);

        if (rmb.vertexBuffer.buffer) {
          m_device->uploadBuffer(rmb.vertexBuffer, positions.data(),
                                 positions.size() * sizeof(float), 0);
        }
        if (rmb.normalBuffer.buffer) {
          m_device->uploadBuffer(rmb.normalBuffer, normals.data(),
                                 normals.size() * sizeof(float), 0);
        }
        if (rmb.uvBuffer.buffer && !uvs.empty()) {
          m_device->uploadBuffer(rmb.uvBuffer, uvs.data(),
                                 uvs.size() * sizeof(float), 0);
        }
        if (rmb.matIdBuffer.buffer && !matIds.empty()) {
          m_device->uploadBuffer(rmb.matIdBuffer, matIds.data(),
                                 matIds.size() * sizeof(uint32_t), 0);
        }

        bool hasSkinning = false;
        for (const Triangle *tri : valid) {
          if (tri && tri->hasSkinData()) {
            hasSkinning = true;
            break;
          }
        }
        if (hasSkinning) {
          std::vector<int32_t> boneIndices;
          std::vector<float> boneWeights;
          buildSkinBuffersForTrianglePtrs(valid, rmb.vertexCount, boneIndices,
                                          boneWeights);

          VulkanRT::BufferCreateInfo sci{};
          sci.usage = VulkanRT::BufferUsage::STORAGE |
                      VulkanRT::BufferUsage::TRANSFER_DST;
          sci.location = VulkanRT::MemoryLocation::GPU_ONLY;

          sci.size = positions.size() * sizeof(float);
          sci.category = VulkanRT::VramCategory::Geometry;
          rmb.baseVertexBuffer = m_device->createBuffer(sci);
          if (rmb.baseVertexBuffer.buffer) {
            m_device->uploadBuffer(rmb.baseVertexBuffer, positions.data(),
                                   sci.size, 0);
          }

          sci.size = normals.size() * sizeof(float);
          sci.category = VulkanRT::VramCategory::Geometry;
          rmb.baseNormalBuffer = m_device->createBuffer(sci);
          if (rmb.baseNormalBuffer.buffer) {
            m_device->uploadBuffer(rmb.baseNormalBuffer, normals.data(),
                                   sci.size, 0);
          }

          sci.size = boneIndices.size() * sizeof(int32_t);
          sci.category = VulkanRT::VramCategory::Geometry;
          rmb.boneIndexBuffer = m_device->createBuffer(sci);
          if (rmb.boneIndexBuffer.buffer) {
            m_device->uploadBuffer(rmb.boneIndexBuffer, boneIndices.data(),
                                   sci.size, 0);
          }

          sci.size = boneWeights.size() * sizeof(float);
          sci.category = VulkanRT::VramCategory::Geometry;
          rmb.boneWeightBuffer = m_device->createBuffer(sci);
          if (rmb.boneWeightBuffer.buffer) {
            m_device->uploadBuffer(rmb.boneWeightBuffer, boneWeights.data(),
                                   sci.size, 0);
          }

          rmb.hasSkinning =
              rmb.baseVertexBuffer.buffer && rmb.baseNormalBuffer.buffer &&
              rmb.boneIndexBuffer.buffer && rmb.boneWeightBuffer.buffer;
          rmb.rasterSkinPositionCopySource = rmb.hasSkinning;
          if (rmb.hasSkinning)
            collectRasterSkinPalette(rmb, boneIndices, boneWeights);
        }

        // Move vertex-attribute buffers into CPU shadow copies —
        // updateRasterMeshFromTriangles uses these to detect dirty ranges and
        // re-upload matIds. Moving (instead of copying) avoids a deep
        // duplication of large per-source vectors for high-poly foliage.
        rmb.cpuPositions = std::move(positions);
        rmb.cpuNormals = std::move(normals);
        rmb.cpuMatIds = std::move(matIds);
        rmb.materialUsage.invalidate();
        rmb.matIdsHashValid = false; // RayFusion bounce signature cache
        rmb.cpuUVs = std::move(uvs);

        m_rasterMeshes[meshKey] = std::move(rmb);
      };

  // Pointer-based overload: accept a list of raw Triangle pointers to avoid
  // copying/shared_ptr refcount increments when grouping instance source
  // meshes.
  auto ensureRasterMeshForTrianglePtrs =
      [&](const std::string &meshKey,
          const std::vector<const Triangle *> &triangles) {
        if (triangles.empty())
          return;
        if (m_rasterMeshes.find(meshKey) != m_rasterMeshes.end())
          return;

        std::vector<const Triangle *> valid;
        valid.reserve(triangles.size());
        for (const Triangle *t : triangles)
          if (t)
            valid.push_back(t);
        if (valid.empty())
          return;

        const size_t validCount = valid.size();
        std::vector<float> positions(validCount * 9);
        std::vector<float> normals(validCount * 9);
        std::vector<float> uvs(validCount * 6);
        std::vector<uint32_t> matIds(validCount * 3);

        struct LocalBBox {
          Vec3 bMin;
          Vec3 bMax;
        };

        auto extractRange = [&valid, &positions, &normals, &uvs,
                             &matIds](size_t start, size_t end) -> LocalBBox {
          Vec3 bMin(1e18f, 1e18f, 1e18f), bMax(-1e18f, -1e18f, -1e18f);
          for (size_t i = start; i < end; ++i) {
            const Triangle *t = valid[i];
            auto [uv0, uv1, uv2] = t->getUVCoordinates();
            const Vec2 triUvs[3] = {uv0, uv1, uv2};
            const uint32_t triMatId = static_cast<uint32_t>(t->getMaterialID());
            const size_t posBase = i * 9;
            const size_t uvBase = i * 6;
            const size_t matBase = i * 3;
            for (int v = 0; v < 3; ++v) {
              Vec3 p = t->getOriginalVertexPosition(v);
              Vec3 n = t->getOriginalVertexNormal(v);
              positions[posBase + v * 3 + 0] = p.x;
              positions[posBase + v * 3 + 1] = p.y;
              positions[posBase + v * 3 + 2] = p.z;
              normals[posBase + v * 3 + 0] = n.x;
              normals[posBase + v * 3 + 1] = n.y;
              normals[posBase + v * 3 + 2] = n.z;
              uvs[uvBase + v * 2 + 0] = triUvs[v].x;
              uvs[uvBase + v * 2 + 1] = triUvs[v].y;
              matIds[matBase + v] = triMatId;
              bMin.x = (std::min)(bMin.x, p.x);
              bMin.y = (std::min)(bMin.y, p.y);
              bMin.z = (std::min)(bMin.z, p.z);
              bMax.x = (std::max)(bMax.x, p.x);
              bMax.y = (std::max)(bMax.y, p.y);
              bMax.z = (std::max)(bMax.z, p.z);
            }
          }
          return {bMin, bMax};
        };

        Vec3 bMin(1e18f, 1e18f, 1e18f), bMax(-1e18f, -1e18f, -1e18f);
        constexpr size_t kExtractParallelThreshold = 4096;
        unsigned extract_threads = std::thread::hardware_concurrency();
        if (extract_threads == 0)
          extract_threads = 4;

        if (validCount < kExtractParallelThreshold || extract_threads < 2) {
          LocalBBox lbb = extractRange(0, validCount);
          bMin = lbb.bMin;
          bMax = lbb.bMax;
        } else {
          const size_t chunk =
              (validCount + extract_threads - 1) / extract_threads;
          std::vector<std::future<LocalBBox>> futures;
          futures.reserve(extract_threads);
          for (unsigned t = 0; t < extract_threads; ++t) {
            const size_t s = t * chunk;
            const size_t e = (std::min)(s + chunk, validCount);
            if (s >= e)
              break;
            futures.push_back(
                std::async(std::launch::async, extractRange, s, e));
          }
          for (auto &f : futures) {
            LocalBBox lbb = f.get();
            bMin.x = (std::min)(bMin.x, lbb.bMin.x);
            bMin.y = (std::min)(bMin.y, lbb.bMin.y);
            bMin.z = (std::min)(bMin.z, lbb.bMin.z);
            bMax.x = (std::max)(bMax.x, lbb.bMax.x);
            bMax.y = (std::max)(bMax.y, lbb.bMax.y);
            bMax.z = (std::max)(bMax.z, lbb.bMax.z);
          }
        }

        // Cache bbox and upload buffers (same as shared_ptr variant)
        m_rasterMeshBBoxes[meshKey] = AABB(bMin, bMax);
        if (keepTriangleMesh(meshKey, valid, positions, normals, uvs, matIds))
          return;

        RasterMeshBuffer rmb;
        rmb.vertexCount = static_cast<uint32_t>(positions.size() / 3);
        VulkanRT::BufferCreateInfo vci{};
        vci.size = positions.size() * sizeof(float);
        vci.usage = VulkanRT::BufferUsage::VERTEX |
                    VulkanRT::BufferUsage::TRANSFER_DST |
                    VulkanRT::BufferUsage::STORAGE |
                    VulkanRT::BufferUsage::TRANSFER_SRC;
        vci.location = VulkanRT::MemoryLocation::GPU_ONLY;
        vci.initialData = nullptr;
        vci.category = VulkanRT::VramCategory::Geometry;
        rmb.vertexBuffer = m_device->createBuffer(vci);

        VulkanRT::BufferCreateInfo nci{};
        nci.size = normals.size() * sizeof(float);
        nci.usage = VulkanRT::BufferUsage::VERTEX |
                    VulkanRT::BufferUsage::TRANSFER_DST |
                    VulkanRT::BufferUsage::STORAGE;
        nci.location = VulkanRT::MemoryLocation::GPU_ONLY;
        nci.initialData = nullptr;
        nci.category = VulkanRT::VramCategory::Geometry;
        rmb.normalBuffer = m_device->createBuffer(nci);

        VulkanRT::BufferCreateInfo uci{};
        uci.size = uvs.size() * sizeof(float);
        uci.usage =
            VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
        uci.location = VulkanRT::MemoryLocation::GPU_ONLY;
        uci.initialData = nullptr;
        uci.category = VulkanRT::VramCategory::Geometry;
        rmb.uvBuffer = m_device->createBuffer(uci);

        VulkanRT::BufferCreateInfo mci{};
        mci.size = matIds.size() * sizeof(uint32_t);
        mci.usage =
            VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
        mci.location = VulkanRT::MemoryLocation::GPU_ONLY;
        mci.initialData = nullptr;
        mci.category = VulkanRT::VramCategory::Geometry;
        rmb.matIdBuffer = m_device->createBuffer(mci);

        if (rmb.vertexBuffer.buffer) {
          m_device->uploadBuffer(rmb.vertexBuffer, positions.data(),
                                 positions.size() * sizeof(float), 0);
        }
        if (rmb.normalBuffer.buffer) {
          m_device->uploadBuffer(rmb.normalBuffer, normals.data(),
                                 normals.size() * sizeof(float), 0);
        }
        if (rmb.uvBuffer.buffer && !uvs.empty()) {
          m_device->uploadBuffer(rmb.uvBuffer, uvs.data(),
                                 uvs.size() * sizeof(float), 0);
        }
        if (rmb.matIdBuffer.buffer && !matIds.empty()) {
          m_device->uploadBuffer(rmb.matIdBuffer, matIds.data(),
                                 matIds.size() * sizeof(uint32_t), 0);
        }

        bool hasSkinning = false;
        for (const Triangle *tri : valid) {
          if (tri && tri->hasSkinData()) {
            hasSkinning = true;
            break;
          }
        }
        if (hasSkinning) {
          std::vector<int32_t> boneIndices;
          std::vector<float> boneWeights;
          buildSkinBuffersForTrianglePtrs(valid, rmb.vertexCount, boneIndices,
                                          boneWeights);

          VulkanRT::BufferCreateInfo sci{};
          sci.usage = VulkanRT::BufferUsage::STORAGE |
                      VulkanRT::BufferUsage::TRANSFER_DST;
          sci.location = VulkanRT::MemoryLocation::GPU_ONLY;

          sci.size = positions.size() * sizeof(float);
          sci.category = VulkanRT::VramCategory::Geometry;
          rmb.baseVertexBuffer = m_device->createBuffer(sci);
          if (rmb.baseVertexBuffer.buffer) {
            m_device->uploadBuffer(rmb.baseVertexBuffer, positions.data(),
                                   sci.size, 0);
          }

          sci.size = normals.size() * sizeof(float);
          sci.category = VulkanRT::VramCategory::Geometry;
          rmb.baseNormalBuffer = m_device->createBuffer(sci);
          if (rmb.baseNormalBuffer.buffer) {
            m_device->uploadBuffer(rmb.baseNormalBuffer, normals.data(),
                                   sci.size, 0);
          }

          sci.size = boneIndices.size() * sizeof(int32_t);
          sci.category = VulkanRT::VramCategory::Geometry;
          rmb.boneIndexBuffer = m_device->createBuffer(sci);
          if (rmb.boneIndexBuffer.buffer) {
            m_device->uploadBuffer(rmb.boneIndexBuffer, boneIndices.data(),
                                   sci.size, 0);
          }

          sci.size = boneWeights.size() * sizeof(float);
          sci.category = VulkanRT::VramCategory::Geometry;
          rmb.boneWeightBuffer = m_device->createBuffer(sci);
          if (rmb.boneWeightBuffer.buffer) {
            m_device->uploadBuffer(rmb.boneWeightBuffer, boneWeights.data(),
                                   sci.size, 0);
          }

          rmb.hasSkinning =
              rmb.baseVertexBuffer.buffer && rmb.baseNormalBuffer.buffer &&
              rmb.boneIndexBuffer.buffer && rmb.boneWeightBuffer.buffer;
          rmb.rasterSkinPositionCopySource = rmb.hasSkinning;
          if (rmb.hasSkinning)
            collectRasterSkinPalette(rmb, boneIndices, boneWeights);
        }

        rmb.cpuPositions = std::move(positions);
        rmb.cpuNormals = std::move(normals);
        rmb.cpuMatIds = std::move(matIds);
        rmb.materialUsage.invalidate();
        rmb.matIdsHashValid = false; // RayFusion bounce signature cache
        rmb.cpuUVs = std::move(uvs);

        m_rasterMeshes[meshKey] = std::move(rmb);
      };

  // ★★★ Kaynak konumlari raster mesh'in KENDI cpuPositions'indan okunur,
  //   Triangle facade'indan degil. Eskiden imza yalnizca Triangle facade
  //   isaretcisi aliyordu ve bu yuzden yalnizca
  //   facade dalindan cagrilabiliyordu: FLAT SoA scatter kaynaklari
  //   isScatterGroup = true aliyor ama PROXY MESH'I HIC URETILMIYORDU.
  //   Proje sidecar'indan gelen her sey flat oldugu icin, yogun modern
  //   scatter'in proxy'si yapisal olarak yoktu (CLAUDE.md'nin "facade tarayan
  //   kod flat mesh'leri yok sayar" tuzagi).
  //   cpuPositions ayni veriyi tasir: ensureRasterMeshForTriangles onu da
  //   getOriginalVertexPosition'dan dolduruyor, yani facade yolu icin sonuc
  //   BIREBIR ayni.
  VulkanRT::RasterUploadBatch cardUploads(*m_device);
  auto ensureScatterProxyMesh = [&](const std::string &sourceMeshKey,
                                    const PlantCard::Mesh &plant = {}) {
    const std::string proxyMeshKey = sourceMeshKey + "::proxy";
    if (m_rasterMeshes.find(proxyMeshKey) != m_rasterMeshes.end()) {
      auto sourceIt = m_rasterMeshes.find(sourceMeshKey);
      if (sourceIt != m_rasterMeshes.end()) {
        sourceIt->second.proxyMeshKey = proxyMeshKey;
      }
      return;
    }

    auto bboxIt = m_rasterMeshBBoxes.find(sourceMeshKey);
    if (bboxIt == m_rasterMeshBBoxes.end() || !bboxIt->second.is_valid())
      return;
    const AABB &bbox = bboxIt->second;

    const float minX = bbox.min.x;
    const float maxX = bbox.max.x;
    const float minY = bbox.min.y;
    const float maxY = bbox.max.y;
    const float minZ = bbox.min.z;
    const float maxZ = bbox.max.z;
    const float centerX = (minX + maxX) * 0.5f;
    const float centerZ = (minZ + maxZ) * 0.5f;
    const float height = (std::max)(maxY - minY, 1e-4f);
    std::vector<float> positions, normals, uvs;
    std::vector<uint32_t> matIds;
    auto source = m_rasterMeshes.find(sourceMeshKey);
    if (source == m_rasterMeshes.end() ||
        !PlantCard::build(plant, &source->second.cpuPositions, centerX, (minY+maxY)*0.5f,
                          centerZ, height, positions, normals, uvs, matIds)) {
        return;
    }

    Vec3 proxyMin(1e18f, 1e18f, 1e18f);
    Vec3 proxyMax(-1e18f, -1e18f, -1e18f);
    for (size_t i = 0; i + 2 < positions.size(); i += 3) {
      proxyMin.x = (std::min)(proxyMin.x, positions[i + 0]);
      proxyMin.y = (std::min)(proxyMin.y, positions[i + 1]);
      proxyMin.z = (std::min)(proxyMin.z, positions[i + 2]);
      proxyMax.x = (std::max)(proxyMax.x, positions[i + 0]);
      proxyMax.y = (std::max)(proxyMax.y, positions[i + 1]);
      proxyMax.z = (std::max)(proxyMax.z, positions[i + 2]);
    }

    RasterMeshBuffer proxyMesh;
    proxyMesh.vertexCount = static_cast<uint32_t>(positions.size() / 3);
    proxyMesh.isScatterProxy = true;
    // Last level of the LOD chain; shadows find the owner through this.
    proxyMesh.scatterLodLevel = 3;
    proxyMesh.scatterLodOwnerKey = sourceMeshKey;

    VulkanRT::BufferCreateInfo vci{};
    vci.size = positions.size() * sizeof(float);
    vci.usage = VulkanRT::BufferUsage::VERTEX |
                VulkanRT::BufferUsage::TRANSFER_DST |
                VulkanRT::BufferUsage::STORAGE;
    vci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    proxyMesh.vertexBuffer = m_device->createBuffer(vci);

    VulkanRT::BufferCreateInfo nci{};
    nci.size = normals.size() * sizeof(float);
    nci.usage = VulkanRT::BufferUsage::VERTEX |
                VulkanRT::BufferUsage::TRANSFER_DST |
                VulkanRT::BufferUsage::STORAGE;
    nci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    proxyMesh.normalBuffer = m_device->createBuffer(nci);

    if (proxyMesh.vertexBuffer.buffer) {
      cardUploads.upload(proxyMesh.vertexBuffer, positions.data(), vci.size);
    }
    if (proxyMesh.normalBuffer.buffer) {
      cardUploads.upload(proxyMesh.normalBuffer, normals.data(), nci.size);
    }

    {
      VulkanRT::BufferCreateInfo uci{};
      uci.size = uvs.size() * sizeof(float);
      uci.usage =
          VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
      uci.location = VulkanRT::MemoryLocation::GPU_ONLY;
      proxyMesh.uvBuffer = m_device->createBuffer(uci);

      VulkanRT::BufferCreateInfo mci{};
      mci.size = matIds.size() * sizeof(uint32_t);
      mci.usage =
          VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
      mci.location = VulkanRT::MemoryLocation::GPU_ONLY;
      proxyMesh.matIdBuffer = m_device->createBuffer(mci);

      if (proxyMesh.uvBuffer.buffer)
        cardUploads.upload(proxyMesh.uvBuffer, uvs.data(), uci.size);
      if (proxyMesh.matIdBuffer.buffer)
        cardUploads.upload(proxyMesh.matIdBuffer, matIds.data(), mci.size);
      // Keep CPU material IDs in sync with the GPU buffer so feature-spec
      // coverage and transmission gating inspect the proxy's real materials
      // instead of conservatively enabling kAllMatBits / transmission replay.
      proxyMesh.packedPlantIds = PlantCard::restoreMaterialIds(matIds);
      proxyMesh.cpuMatIds = std::move(matIds);
      proxyMesh.materialUsage.invalidate();
    }

    m_rasterMeshBBoxes[proxyMeshKey] = AABB(proxyMin, proxyMax);
    m_rasterMeshes[proxyMeshKey] = std::move(proxyMesh);

    auto sourceIt = m_rasterMeshes.find(sourceMeshKey);
    if (sourceIt != m_rasterMeshes.end()) {
      sourceIt->second.proxyMeshKey = proxyMeshKey;
    }
  };

  struct RasterTriGroup {
    bool terrain = false;
    PlantWind::Profile wind;
    std::string meshKey;
    std::string nodeName;
    std::vector<float> positions;
    std::vector<float> normals;
    std::vector<float> uvs;
    std::vector<uint32_t> matIds;
    std::vector<uint32_t> plantTintIds;
    // * Non-empty only for WELDED (indexed) groups. A flat TriangleMesh
    // already owns welded vertices plus an index buffer; expanding it to one
    // vertex per triangle corner cost 6x the memory for identical pixels.
    std::vector<uint32_t> indices;
    std::vector<std::shared_ptr<Triangle>> triangles;
    std::vector<int32_t> boneIndices;
    std::vector<float> boneWeights;
    Matrix4x4 transform;
    uint8_t mask = 0xFF;
    bool visible = true;
    bool spawned = false;
    RasterKeep::Stamp stamp;
    bool kept = false; // nothing staged: the mesh of the last build stays
    std::shared_ptr<VulkanRT::ShapeBinding> shapeBinding;
    const DNA::GeometryDetail *source = nullptr; // its corners outlive a kept group
  };

  const auto keepWindStats = [&](int group, int source) {
    const auto stats = std::find_if(
        windStatsBefore.begin(), windStatsBefore.end(),
        [&](const auto &s) { return s.group_id == group && s.source == source; });
    if (stats == windStatsBefore.end())
      return;
    m_foliageWindSourceStats.push_back(*stats);
    m_foliageWindSourceStats.back().cached = true;
  };

  std::vector<RasterTriGroup> groups;
  std::unordered_map<std::string, size_t> groupByKey;

  std::function<void(const std::shared_ptr<Hittable> &)> processObj;
  processObj = [&](const std::shared_ptr<Hittable> &obj) {
    if (!obj)
      return;

    if (auto inst = std::dynamic_pointer_cast<HittableInstance>(obj)) {
      if (!inst->visible || !inst->source_triangles ||
          inst->source_triangles->empty())
        return;
      if (hasInstancePrefix(inst->node_name))
        return;

      const auto srcPtr =
          reinterpret_cast<uintptr_t>(inst->source_triangles.get());
      const std::string instanceNodeName =
          inst->node_name.empty()
              ? ("[ViewportInst-" + std::to_string(m_rasterInstances.size()) +
                 "]")
              : inst->node_name;

      // Group by node name using raw Triangle* to avoid incrementing shared_ptr
      // refcounts
      std::unordered_map<std::string, std::vector<const Triangle *>>
          trianglesByNode;
      trianglesByNode.reserve(inst->source_triangles->size());
      for (const auto &tri_sp : *inst->source_triangles) {
        if (!tri_sp)
          continue;
        const Triangle *tri = tri_sp.get();
        const std::string triNodeName =
            tri->getNodeName().empty() ? instanceNodeName : tri->getNodeName();
        trianglesByNode[triNodeName].push_back(tri);
      }

      for (const auto &[triNodeName, groupedTriangles] : trianglesByNode) {
        if (groupedTriangles.empty())
          continue;
        // Keep viewport raster meshes instance-local and node-local so material
        // preview matches the same object grouping used by UI
        // selection/material slots.
        std::string meshKey = "[Viewport-Raster]-" + triNodeName + "-src-" +
                              std::to_string(srcPtr) + "-tris-" +
                              std::to_string(groupedTriangles.size());

        // Call pointer-based mesh builder to avoid refcount churn
        ensureRasterMeshForTrianglePtrs(meshKey, groupedTriangles);

        RasterInstance ri;
        ri.meshKey = meshKey;
        ri.nodeName = triNodeName;
        ri.transform = inst->transform;
        ri.mask = RayVisibility::maskForNode(ri.nodeName);
        m_rasterInstances.push_back(ri);
      }

    } else if (auto list = std::dynamic_pointer_cast<HittableList>(obj)) {
      for (auto &child : list->objects)
        processObj(child);
    } else if (auto bvh = std::dynamic_pointer_cast<ParallelBVHNode>(obj)) {
      processObj(bvh->left);
      processObj(bvh->right);
    } else if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
      if (!tri->visible)
        return;

      Transform *triTransformPtr = tri->getTransformPtr();
      const bool hasSharedTransform = (triTransformPtr != nullptr);
      std::string nodeName = tri->getNodeName();
      if (nodeName.empty())
        nodeName = "[Solo-" + std::to_string(groups.size()) + "]";
      const uintptr_t transformKey =
          triTransformPtr ? reinterpret_cast<uintptr_t>(triTransformPtr)
                          : reinterpret_cast<uintptr_t>(tri.get());
      const std::string groupKey =
          nodeName + "#th=" + std::to_string(transformKey);

      auto found = groupByKey.find(groupKey);
      if (found == groupByKey.end()) {
        RasterTriGroup g;
        // Keyed by groupKey (nodeName + transform), not just nodeName:
        // multi-material imports create several sibling objects sharing one
        // nodeName (one per material), and a plain nodeName key would collide
        // in m_rasterMeshes, silently overwriting all but the last material's
        // raster buffer (Solid view showed only one material while Vulkan RT,
        // which keys BLAS per-object-pointer, rendered fine).
        g.meshKey = "[Raster-Solo]-" + groupKey;
        g.nodeName = nodeName;
        g.transform = hasSharedTransform ? tri->getTransformMatrix()
                                         : Matrix4x4::identity();
        groups.push_back(std::move(g));
        found = groupByKey.emplace(groupKey, groups.size() - 1).first;
      }

      auto &grp = groups[found->second];
      grp.triangles.push_back(tri);
      auto [uv0, uv1, uv2] = tri->getUVCoordinates();
      const Vec2 triUvs[3] = {uv0, uv1, uv2};
      const uint32_t triMatId = static_cast<uint32_t>(tri->getMaterialID());
      for (int v = 0; v < 3; ++v) {
        Vec3 p = hasSharedTransform ? tri->getOriginalVertexPosition(v)
                                    : tri->getVertexPosition(v);
        Vec3 n = hasSharedTransform ? tri->getOriginalVertexNormal(v)
                                    : tri->getOriginalVertexNormal(v);
        grp.positions.push_back(p.x);
        grp.positions.push_back(p.y);
        grp.positions.push_back(p.z);
        grp.normals.push_back(n.x);
        grp.normals.push_back(n.y);
        grp.normals.push_back(n.z);
        grp.uvs.push_back(triUvs[v].x);
        grp.uvs.push_back(triUvs[v].y);
        grp.matIds.push_back(triMatId);
      }
    }
    // Flat/proxy flip: a dense mesh placed directly in world.objects as a
    // TriangleMesh (no facades). Expand its SoA faces into a raster group
    // (local P_orig + getFinal() transform, matching the facade path above) so
    // Solid/Matcap viewport shows it.
    else if (auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
      if (!mesh->geometry || mesh->geometry->indices.empty())
        return;
      const auto *geom = mesh->geometry.get();
      const Vec3 *Po = geom->get_positions_orig();
      const Vec3 *No = geom->get_normals_orig();
      const Vec2 *UV = geom->get_uvs();
      const uint16_t *M = geom->get_material_ids();
      if (!Po)
        Po = geom->get_positions();
      if (!No)
        No = geom->get_normals();
      if (!Po)
        return;

      DNA::ShapeBase shaped;
      shaped.evaluate(*geom, Po, No);
      if (!Po) return;
      std::string nodeName =
          mesh->nodeName.empty()
              ? ("[Solo-" + std::to_string(groups.size()) + "]")
              : mesh->nodeName;
      const std::string groupKey =
          nodeName +
          "#mesh=" + std::to_string(reinterpret_cast<uintptr_t>(mesh.get()));
      auto found = groupByKey.find(groupKey);
      if (found == groupByKey.end()) {
        RasterTriGroup g;
        // See the facade-Triangle branch above: key by groupKey (includes the
        // mesh pointer), not bare nodeName, so sibling per-material
        // TriangleMesh objects with the same nodeName don't collide and
        // overwrite each other in m_rasterMeshes.
        g.meshKey = "[Raster-Solo]-" + groupKey;
        g.terrain = mesh->terrain_id >= 0;
        g.wind = PlantWind::lookup(mesh);
        g.nodeName = nodeName;
        g.transform = mesh->transform ? mesh->transform->getFinal()
                                      : Matrix4x4::identity();
        g.visible = mesh->visible;
        g.spawned = LiveWorld::sceneSpawns().owns(nodeName);
        g.source = geom;
        g.shapeBinding = VulkanRT::bindShapes(mesh->geometry, true);
        g.stamp.terrain = g.terrain;
        if (!g.shapeBinding && !mesh->hasSkinWeights()) {
          g.stamp.indices = RasterKeep::hash(geom->indices);
          g.stamp.tint = PlantVertexTint::stamp(mesh, *geom);
          // Spawned copies are staged: they may share the mesh of another object.
          const auto *old = g.spawned ? nullptr : previous.candidate(g.meshKey);
          const auto stamp = keptBefore.stamps.find(g.meshKey);
          g.kept = old && stamp != keptBefore.stamps.end() &&
                   stamp->second == g.stamp && flatRasterMeshMatches(*old, *geom);
        }
        groups.push_back(std::move(g));
        found = groupByKey.emplace(groupKey, groups.size() - 1).first;
      }
      auto &grp = groups[found->second];
      if (grp.kept)
        return;
      const auto &idx = geom->indices;
      const size_t triCount = idx.size() / 3;
      const bool meshHasSkinning = mesh->hasSkinWeights();

      // *** WELDED (indexed) upload for the non-skinned case.
      //
      // This branch used to push one vertex per TRIANGLE CORNER, throwing
      // away an index buffer the mesh already had. Measured on a 4096^2
      // terrain (33.5 M triangles): 36 B/corner x 100.6 M corners = 3.6 GB
      // of CPU staging, and +7.4 GB of process working set once the GPU
      // copy is counted -- the largest single allocation in the whole
      // build, 5.6x the mesh itself. The welded form is 16.8 M vertices
      // plus a 100.6 M entry index buffer, and the draw path already
      // prefers vkCmdDrawIndexed whenever indexCount > 0.
      //
      // Measured after the change: +7405 MB -> +3847 MB and 5587 ms ->
      // 2305 ms. That is 1.9x, NOT the 6x the vertex-count ratio suggests
      // -- welding removes 6x the vertex data but adds 4 bytes of index
      // per corner, so the real ratio is 108 B/triangle -> ~54 B. The
      // vertex-count ratio is the wrong number to quote here; anyone
      // re-deriving the win from it will think the change regressed.
      //
      // Skinned meshes keep the de-indexed layout on purpose:
      // syncRasterSkinnedVertices and patchRasterMeshTriangles both gate on
      // rmb.vertexCount == indices.size(), so welding them would silently
      // disable per-frame skinning updates rather than fail loudly. Terrain
      // and every other static flat mesh -- the ones that are actually
      // large -- take the indexed path.
      // A group must not MIX layouts. If something already pushed
      // de-indexed vertices into this group, an index buffer would
      // cover only part of it and vkCmdDrawIndexed would silently drop
      // the rest -- geometry that simply stops being drawn, with no
      // error. Only weld into a group that is empty or already welded.
      const bool groupCanWeld = grp.positions.empty() || !grp.indices.empty();
      if (!meshHasSkinning && groupCanWeld) {
        const size_t vertexCount = geom->get_vertex_count();
        const uint32_t baseVertex =
            static_cast<uint32_t>(grp.positions.size() / 3);
        grp.positions.reserve(grp.positions.size() + vertexCount * 3);
        grp.normals.reserve(grp.normals.size() + vertexCount * 3);
        grp.uvs.reserve(grp.uvs.size() + vertexCount * 2);
        grp.matIds.reserve(grp.matIds.size() + vertexCount);
        grp.indices.reserve(grp.indices.size() + idx.size() + (grp.terrain ? 400000 : 0));
        for (size_t v = 0; v < vertexCount; ++v) {
          const Vec3 &p = Po[v];
          const Vec3 n = No ? No[v] : Vec3(0.0f, 1.0f, 0.0f);
          const Vec2 uv = UV ? UV[v] : Vec2(0.0f, 0.0f);
          grp.positions.push_back(p.x);
          grp.positions.push_back(p.y);
          grp.positions.push_back(p.z);
          grp.normals.push_back(n.x);
          grp.normals.push_back(n.y);
          grp.normals.push_back(n.z);
          grp.uvs.push_back(uv.x);
          grp.uvs.push_back(uv.y);
          grp.matIds.push_back(M ? static_cast<uint32_t>(M[v]) : 0u);
        }
        PlantVertexTint::stage(mesh, *geom, baseVertex, grp.matIds, grp.plantTintIds);
        // baseVertex offset: one group can accumulate several meshes.
        for (const uint32_t vi : idx)
          grp.indices.push_back(baseVertex + vi);
        return;
      }

      grp.positions.reserve(grp.positions.size() + triCount * 9);
      grp.normals.reserve(grp.normals.size() + triCount * 9);
      grp.uvs.reserve(grp.uvs.size() + triCount * 6);
      grp.matIds.reserve(grp.matIds.size() + triCount * 3);
      grp.boneIndices.reserve(grp.boneIndices.size() + triCount * 12);
      grp.boneWeights.reserve(grp.boneWeights.size() + triCount * 12);
      for (size_t f = 0; f < triCount; ++f) {
        for (int c = 0; c < 3; ++c) {
          const uint32_t vi = idx[f * 3 + c];
          const Vec3 &p = Po[vi];
          const Vec3 n = No ? No[vi] : Vec3(0.0f, 1.0f, 0.0f);
          const Vec2 uv = UV ? UV[vi] : Vec2(0.0f, 0.0f);
          grp.positions.push_back(p.x);
          grp.positions.push_back(p.y);
          grp.positions.push_back(p.z);
          grp.normals.push_back(n.x);
          grp.normals.push_back(n.y);
          grp.normals.push_back(n.z);
          grp.uvs.push_back(uv.x);
          grp.uvs.push_back(uv.y);
          grp.matIds.push_back(M ? static_cast<uint32_t>(M[vi]) : 0u);
          const auto *influences = vi < geom->skin_weights.size()
                                       ? &geom->skin_weights[vi]
                                       : nullptr;
          for (size_t influence = 0; influence < 4; ++influence) {
            grp.boneIndices.push_back(influences &&
                                              influence < influences->size()
                                          ? (*influences)[influence].first
                                          : -1);
            grp.boneWeights.push_back(influences &&
                                              influence < influences->size()
                                          ? (*influences)[influence].second
                                          : 0.0f);
          }
        }
      }
    }
  };

  {
    RTPERF_FRAME_SCOPE("raster.build.collect");
    for (size_t i = 0; i < baseObjectCount; ++i) {
      processObj(objects[i]);
    }
  }

  TreeCard::prepareGroups();
#include "../Viewport/ScatterLibraryRaster.inl"
  VulkanRT::RasterUploadBatch rasterUploads(*m_device);
  std::unordered_map<uint64_t, std::vector<size_t>> groupsBySize;
  {
  RTPERF_FRAME_SCOPE("raster.build.upload");
  for (auto &grp : groups) {
    if (grp.positions.empty() && !grp.kept)
      continue;

    // 500 spawned rocks own 500 equal geometries on the CPU; draw and trace one.
    const size_t groupIndex = static_cast<size_t>(&grp - groups.data());
    if (grp.kept) {
      const auto *old = previous.candidate(grp.meshKey);
      if (groupIndex < worldGroupCount && old->indexCount)
        groupsBySize[(uint64_t(old->cpuPositions.size()) << 32) ^ old->indexCount]
            .push_back(groupIndex);
      previous.take(grp.meshKey, m_rasterMeshes);
    } else if (groupIndex < worldGroupCount && !grp.indices.empty() &&
        grp.boneIndices.empty() && grp.triangles.empty()) {
      auto &alike = groupsBySize[(uint64_t(grp.positions.size()) << 32) ^
                                 grp.indices.size()];
      const auto same = std::find_if(
          alike.begin(), alike.end(), [&](size_t other) {
            if (!grp.spawned) return false;
            const auto &mesh = m_rasterMeshes.at(groups[other].meshKey);
            return groups[other].stamp == grp.stamp &&
                   mesh.cpuPositions == grp.positions &&
                   mesh.cpuNormals == grp.normals && mesh.cpuUVs == grp.uvs &&
                   mesh.cpuMatIds == grp.matIds;
          });
      if (same != alike.end()) {
        auto &mesh = m_rasterMeshes.at(groups[*same].meshKey);
        mesh.spawnShared = true;
        RasterInstance copy;
        copy.meshKey = groups[*same].meshKey;
        copy.nodeName = grp.nodeName;
        copy.transform = grp.transform;
        copy.mask = grp.visible ? RayVisibility::maskForNode(copy.nodeName) : 0;
        copy.shadowWind = mesh.scatterGroupId < -1; // the plant's own wind
        m_rasterInstances.push_back(std::move(copy));
        continue;
      }
      alike.push_back(groupIndex);
    }

    // The same content under the same key: skinned meshes, facades, spawned objects.
    const bool triangleSkin =
        std::any_of(grp.triangles.begin(), grp.triangles.end(),
                    [](const auto &tri) { return tri && tri->hasSkinData(); });
    if (!grp.boneIndices.empty())
      grp.stamp.skin = RasterKeep::mix(RasterKeep::hash(grp.boneIndices),
                                       RasterKeep::hash(grp.boneWeights));
    if (!grp.kept && !triangleSkin && !grp.shapeBinding) {
      const auto *old = previous.candidate(grp.meshKey);
      const auto stamp = keptBefore.stamps.find(grp.meshKey);
      grp.kept = old && stamp != keptBefore.stamps.end() && stamp->second == grp.stamp &&
                 old->hasSkinning == !grp.boneIndices.empty() &&
                 old->indexCount == grp.indices.size() &&
                 RasterKeep::same(old->cpuPositions, grp.positions) &&
                 RasterKeep::same(old->cpuNormals, grp.normals) &&
                 RasterKeep::same(old->cpuUVs, grp.uvs) &&
                 RasterKeep::same(old->cpuMatIds, grp.matIds) &&
                 previous.take(grp.meshKey, m_rasterMeshes);
    }
    if (!triangleSkin)
      keep.stamps[grp.meshKey] = grp.stamp;

    if (!grp.kept) {
      // Compute local-space AABB from collected positions
      Vec3 bMin(1e18f, 1e18f, 1e18f), bMax(-1e18f, -1e18f, -1e18f);
      for (size_t pi = 0; pi + 2 < grp.positions.size(); pi += 3) {
        float px = grp.positions[pi], py = grp.positions[pi + 1],
              pz = grp.positions[pi + 2];
        bMin.x = (std::min)(bMin.x, px);
        bMin.y = (std::min)(bMin.y, py);
        bMin.z = (std::min)(bMin.z, pz);
        bMax.x = (std::max)(bMax.x, px);
        bMax.y = (std::max)(bMax.y, py);
        bMax.z = (std::max)(bMax.z, pz);
      }
      m_rasterMeshBBoxes[grp.meshKey] = AABB(bMin, bMax);

      RasterMeshBuffer rmb;
      rmb.vertexCount = static_cast<uint32_t>(grp.positions.size() / 3);

      VulkanRT::BufferCreateInfo vci{};
      vci.size = grp.positions.size() * sizeof(float);
      vci.usage =
          VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST |
          VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_SRC;
      vci.location = VulkanRT::MemoryLocation::GPU_ONLY;
      vci.initialData = nullptr;
      vci.category = VulkanRT::VramCategory::Geometry;
      rmb.vertexBuffer = m_device->createBuffer(vci);

      VulkanRT::BufferCreateInfo nci{};
      nci.size = grp.normals.size() * sizeof(float);
      nci.usage = VulkanRT::BufferUsage::VERTEX |
                  VulkanRT::BufferUsage::TRANSFER_DST |
                  VulkanRT::BufferUsage::STORAGE;
      nci.location = VulkanRT::MemoryLocation::GPU_ONLY;
      nci.initialData = nullptr;
      nci.category = VulkanRT::VramCategory::Geometry;
      rmb.normalBuffer = m_device->createBuffer(nci);

      if (!grp.uvs.empty()) {
        VulkanRT::BufferCreateInfo uci{};
        uci.size = grp.uvs.size() * sizeof(float);
        uci.usage =
            VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
        uci.location = VulkanRT::MemoryLocation::GPU_ONLY;
        uci.initialData = nullptr;
        uci.category = VulkanRT::VramCategory::Geometry;
        rmb.uvBuffer = m_device->createBuffer(uci);
      }

      if (!grp.matIds.empty()) {
        VulkanRT::BufferCreateInfo mci{};
        mci.size = grp.matIds.size() * sizeof(uint32_t);
        mci.usage =
            VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
        mci.location = VulkanRT::MemoryLocation::GPU_ONLY;
        mci.initialData = nullptr;
        mci.category = VulkanRT::VramCategory::Geometry;
        rmb.matIdBuffer = m_device->createBuffer(mci);
      }

      // Welded groups carry an index buffer; the draw path picks vkCmdDrawIndexed
      // automatically whenever indexCount > 0 (see the raster passes).
      if (!grp.indices.empty()) {
        VulkanRT::BufferCreateInfo ici{};
        const auto originalCount = grp.indices.size();
        if (grp.terrain) {
            rmb.terrainGrid = TerrainRaster::build(grp.positions, grp.indices);
        }
        ici.size = grp.indices.size() * sizeof(uint32_t);
        // ACCELERATION: the RayFusion BLAS builds from THIS allocation, and
        // the shadow/probe shaders read it back by device address. Without
        // the flag the same buffer is a valid draw source and an invalid
        // AS input -- which is the shape of failure that only shows up as a
        // wrong image on some drivers and a validation error on others.
        ici.usage = VulkanRT::BufferUsage::INDEX |
                    VulkanRT::BufferUsage::TRANSFER_DST |
                    VulkanRT::BufferUsage::ACCELERATION;
        ici.location = VulkanRT::MemoryLocation::GPU_ONLY;
        ici.initialData = nullptr;
        ici.category = VulkanRT::VramCategory::Geometry;
        rmb.indexBuffer = m_device->createBuffer(ici);
        if (rmb.indexBuffer.buffer) {
          rasterUploads.upload(rmb.indexBuffer, grp.indices.data(), ici.size);
          rmb.indexCount = static_cast<uint32_t>(originalCount);
        }
        grp.indices.resize(originalCount);
      }

      if (rmb.vertexBuffer.buffer) {
        rasterUploads.upload(rmb.vertexBuffer, grp.positions.data(),
                             grp.positions.size() * sizeof(float));
      }
      if (rmb.normalBuffer.buffer) {
        rasterUploads.upload(rmb.normalBuffer, grp.normals.data(),
                             grp.normals.size() * sizeof(float));
      }
      if (rmb.uvBuffer.buffer && !grp.uvs.empty()) {
        rasterUploads.upload(rmb.uvBuffer, grp.uvs.data(), grp.uvs.size() * sizeof(float));
      }
      if (rmb.matIdBuffer.buffer && !grp.matIds.empty()) {
        rmb.packedPlantIds = grp.plantTintIds.size() == grp.matIds.size();
        const auto& gpuIds = rmb.packedPlantIds ? grp.plantTintIds : grp.matIds;
        rasterUploads.upload(rmb.matIdBuffer, gpuIds.data(), gpuIds.size() * sizeof(uint32_t));
      }

      bool hasSkinning = !grp.boneIndices.empty();
      for (const auto &tri : grp.triangles) {
        if (tri && tri->hasSkinData()) {
          hasSkinning = true;
          break;
        }
      }
      if (hasSkinning) {
        std::vector<int32_t> boneIndices = std::move(grp.boneIndices);
        std::vector<float> boneWeights = std::move(grp.boneWeights);
        if (boneIndices.empty()) {
          std::vector<const Triangle *> validSkinTriangles;
          validSkinTriangles.reserve(grp.triangles.size());
          for (const auto &tri : grp.triangles) {
            if (tri)
              validSkinTriangles.push_back(tri.get());
          }
          buildSkinBuffersForTrianglePtrs(validSkinTriangles, rmb.vertexCount,
                                          boneIndices, boneWeights);
        }

        VulkanRT::BufferCreateInfo sci{};
        sci.usage =
            VulkanRT::BufferUsage::STORAGE | VulkanRT::BufferUsage::TRANSFER_DST;
        sci.location = VulkanRT::MemoryLocation::GPU_ONLY;

        sci.size = grp.positions.size() * sizeof(float);
        sci.category = VulkanRT::VramCategory::Geometry;
        rmb.baseVertexBuffer = m_device->createBuffer(sci);
        if (rmb.baseVertexBuffer.buffer) {
          m_device->uploadBuffer(rmb.baseVertexBuffer, grp.positions.data(),
                                 sci.size, 0);
        }

        sci.size = grp.normals.size() * sizeof(float);
        sci.category = VulkanRT::VramCategory::Geometry;
        rmb.baseNormalBuffer = m_device->createBuffer(sci);
        if (rmb.baseNormalBuffer.buffer) {
          m_device->uploadBuffer(rmb.baseNormalBuffer, grp.normals.data(),
                                 sci.size, 0);
        }

        sci.size = boneIndices.size() * sizeof(int32_t);
        sci.category = VulkanRT::VramCategory::Geometry;
        rmb.boneIndexBuffer = m_device->createBuffer(sci);
        if (rmb.boneIndexBuffer.buffer) {
          m_device->uploadBuffer(rmb.boneIndexBuffer, boneIndices.data(),
                                 sci.size, 0);
        }

        sci.size = boneWeights.size() * sizeof(float);
        sci.category = VulkanRT::VramCategory::Geometry;
        rmb.boneWeightBuffer = m_device->createBuffer(sci);
        if (rmb.boneWeightBuffer.buffer) {
          m_device->uploadBuffer(rmb.boneWeightBuffer, boneWeights.data(),
                                 sci.size, 0);
        }

        rmb.hasSkinning =
            rmb.baseVertexBuffer.buffer && rmb.baseNormalBuffer.buffer &&
            rmb.boneIndexBuffer.buffer && rmb.boneWeightBuffer.buffer;
        rmb.rasterSkinPositionCopySource = rmb.hasSkinning;
        if (rmb.hasSkinning)
          collectRasterSkinPalette(rmb, boneIndices, boneWeights);
      }

      rmb.cpuPositions = std::move(grp.positions);
      rmb.cpuNormals = std::move(grp.normals);
      rmb.cpuMatIds = std::move(grp.matIds);
      rmb.materialUsage.invalidate();
      rmb.matIdsHashValid = false; // RayFusion bounce signature cache
      rmb.cpuUVs = std::move(grp.uvs);
      rmb.shadowGroups = Backend::ShadowGroupPlan::make(rmb, grp.indices, grp.transform);
      rmb.shapeBinding = grp.shapeBinding;
      m_rasterMeshes[grp.meshKey] = std::move(rmb);
    }
    m_rasterMeshes.at(grp.meshKey).spawnOwned = grp.spawned;
    if (static_cast<size_t>(&grp - groups.data()) >= worldGroupCount) continue;

    RasterInstance ri;
    if (grp.wind && grp.wind->wind_settings.enabled) {
      m_rasterMeshes.at(grp.meshKey).scatterGroupId = grp.wind->id;
      ri.shadowWind = true;
      const auto record = windBefore.find(grp.meshKey);
      if (grp.kept && record != windBefore.end()) {
        m_foliageWindRecords[grp.meshKey] = record->second;
        keepWindStats(grp.wind->id, 0);
      } else {
        const bool fromSource = grp.kept && grp.indices.empty() && grp.source;
        bakeFoliageWindSource(
            *grp.wind, 0,
            {{grp.meshKey, Matrix4x4::identity(),
              fromSource ? grp.source->indices.data() : grp.indices.data(),
              fromSource ? grp.source->indices.size() : grp.indices.size()}});
      }
    }
    ri.meshKey = grp.meshKey;
    ri.nodeName = grp.nodeName;
    ri.transform = grp.transform;
    ri.mask = grp.visible ? RayVisibility::maskForNode(ri.nodeName) : 0;
    m_rasterInstances.push_back(ri);
  }
  rasterUploads.flush();
  }

  const auto &instanceGroups = InstanceManager::getInstance().getGroups();

  // ============================================================================
  // Scatter-instance expansion — parallelized per-group inner loop.
  //
  // Serial pre-pass: per (group, srcIdx) we resolve the meshKey once and call
  // ensureRasterMeshForTriangles / ensureScatterProxyMesh (these mutate
  // m_rasterMeshes / m_rasterMeshBBoxes so they must stay single-threaded).
  //
  // Parallel pass: for each group fan out matrix composition + per-instance
  // RasterInstance construction across threads using std::async chunks.
  // Large foliage groups burned a single core here with inst.toMatrix() +
  // nodeName concatenation + vector reallocation.
  // ============================================================================
  struct GroupSrcMeta {
    struct Entry {
      std::string meshKey;
      Matrix4x4 sourceToScatter = Matrix4x4::identity();
    };
    std::vector<std::vector<Entry>> entriesBySrc;
  };
  std::vector<GroupSrcMeta> groupMeta(instanceGroups.size());

  // The thinned levels of a source that stayed, unless something they are made
  // from changed. Another group may have built or kept them in this very build.
  const char *lodProbe = std::getenv("RAYTROPHI_SCATTER_DAG_PROBE");
  const bool keepLodMeshes = RasterKeep::enabled() && !(lodProbe && *lodProbe);
  const auto lodInputs = [&](const RasterMeshBuffer &src, const InstanceGroup &group,
                             const std::shared_ptr<TriangleMesh> &mesh) {
    RasterKeep::LodInputs in;
    in.materials = RasterKeep::hash(src.cpuMatIds);
    in.uvs = RasterKeep::hash(src.cpuUVs);
    if (mesh->geometry)
      in.tint = PlantVertexTint::stamp(mesh, *mesh->geometry);
    in.foliage = ScatterLod::foliageSource(group);
    const auto lod = ScatterLod::resolve(group.lod, in.foliage);
    in.keep1 = lod.lod1_keep;
    in.keep2 = lod.lod2_keep;
    if (!in.foliage && !src.cpuMatIds.empty() &&
        src.cpuMatIds.front() < m_cachedGpuMaterials.size()) {
      const auto &mat = m_cachedGpuMaterials[src.cpuMatIds.front()];
      in.solidMaterial = !(mat.flags & MATERIAL_FLAGS_PREVIEW_CUTOUT) &&
                         !mat.opacity_tex && mat.opacity >= 1.f &&
                         !mat.transmission_tex && mat.transmission == 0.f;
    }
    return in;
  };
  const auto keptLods = [&](const std::string &key,
                            const RasterKeep::LodInputs &in) -> const RasterKeep::Lods * {
    if (!keepLodMeshes)
      return nullptr;
    const RasterKeep::Lods *lods = nullptr;
    if (const auto now = keep.lods.find(key); now != keep.lods.end())
      lods = &now->second;
    else if (const auto old = keptBefore.lods.find(key);
             old != keptBefore.lods.end() && previous.taken(key))
      lods = &old->second;
    if (!lods || !(lods->inputs == in))
      return nullptr;
    for (const auto &level : lods->keys)
      if (!level.empty() && !m_rasterMeshes.count(level) && !previous.has(level))
        return nullptr;
    return lods;
  };

  size_t totalValidScatterInstances = 0;
  {
  RTPERF_FRAME_SCOPE("raster.build.scatter_lod");
  for (size_t gi = 0; gi < instanceGroups.size(); ++gi) {
    const auto &group = instanceGroups[gi];
    if (group.raster_sphere_active ||
        (group.point_sphere_mode && !group.rendered_rt_excluded))
      continue;
    if (group.instances.empty() || group.sources.empty())
      continue;
    auto &meta = groupMeta[gi];
    meta.entriesBySrc.resize(group.sources.size());

    for (size_t si = 0; si < group.sources.size(); ++si) {
      const auto &source = group.sources[si];
      if (!source.flat_meshes.empty()) {
        std::vector<FoliageWindSourceMesh> windMeshes;
        const auto parts = TreeCard::rasterParts(source, group);
        const auto partKey = [](const TriangleMesh &mesh) {
          return "[Raster-Solo]-" +
                 (mesh.nodeName.empty() ? "flat_scatter_source" : mesh.nodeName) +
                 "#mesh=" + std::to_string(reinterpret_cast<uintptr_t>(&mesh));
        };
        const auto partToPlant = [&](const TriangleMesh &mesh) {
          return Matrix4x4::translation(-source.mesh_center) *
                 (mesh.transform ? mesh.transform->getFinal() : Matrix4x4::identity());
        };
        // The wind bake reads all parts and all their levels at once: they stay
        // together or are made anew together.
        const bool windy = !group.transient && group.wind_settings.enabled;
        bool windKept = windy;
        std::string windKey = std::to_string(group.id) + "/" + std::to_string(si) +
                              (source.asset_origin ? "|origin" : "");
        std::vector<RasterKeep::LodInputs> partInputs(parts.size());
        for (size_t part = 0; part < parts.size() && !group.transient; ++part) {
          if (!parts[part])
            continue;
          const std::string key = partKey(*parts[part]);
          const auto shown = m_rasterMeshes.find(key);
          if (shown == m_rasterMeshes.end())
            continue;
          partInputs[part] = lodInputs(shown->second, group, parts[part]);
          if (!windy)
            continue;
          const Matrix4x4 toPlant = partToPlant(*parts[part]);
          windKey += "|" + key + "|";
          windKey.append(reinterpret_cast<const char *>(&toPlant.m), sizeof(toPlant.m));
          windKept = windKept && previous.taken(key) && windBefore.count(key) &&
                     keptLods(key, partInputs[part]);
        }
        windKept = windKept && keptBefore.winds.count(windKey);
        if (windy)
          keep.winds.insert(windKey);

        for (size_t part = 0; part < parts.size(); ++part) {
          const auto &mesh = parts[part];
          if (!mesh)
            continue;
          const std::string meshKey = partKey(*mesh);
          auto rasterMeshIt = m_rasterMeshes.find(meshKey);
          if (rasterMeshIt == m_rasterMeshes.end())
            continue;
          rasterMeshIt->second.isScatterGroup = true;
          if (!source.asset_relative_path.empty() && mesh->geometry) {
            const auto& ids = rasterMeshIt->second.cpuMatIds;
            const auto& idx = mesh->geometry->indices;
            const auto at = [&](size_t i) {
              return i < idx.size()/3 && idx[i*3] < ids.size() ? ids[idx[i*3]] : UINT32_MAX;
            };
            auditLibraryPrimitive("raster",group,si,mesh.get(),
                rasterMeshIt->second.indexCount/3,at,at(0),-1);
          }
          // ★ Flat SoA kaynagi da proxy alir. Bu satirin yoklugu,
          //   yogun flat scatter'da ucgen butcesinin uygulanacagi ama
          //   demote edilenlerin CIZILMEYECEGI (yani kaybolacagi)
          //   anlamina geliyordu.
          if (group.transient) {
            rasterMeshIt->second.scatterLodExempt = true;
          } else {
            const float scale = group.brush_settings.use_global_settings ?
                group.brush_settings.scale_min : source.settings.scale_min;
            const auto box = m_rasterMeshBBoxes.find(meshKey);
            if (box != m_rasterMeshBBoxes.end() &&
                (box->second.max.y - box->second.min.y)*scale >= 3.f) {
                ensureScatterProxyMesh(meshKey, mesh);
            }
            // The flat raster mesh is welded in geometry order (one mesh per
            // group key), so its CPU index list IS geometry->indices.
            // rasterMeshIt may be stale after the inserts above: not used.
            const auto *geomIdx = mesh->geometry ? &mesh->geometry->indices : nullptr;
            const auto *stay = !windy || windKept ? keptLods(meshKey, partInputs[part])
                                                  : nullptr;
            if (stay) {
              const RasterKeep::Lods lods = *stay;
              for (const auto &level : lods.keys)
                if (!level.empty() && !m_rasterMeshes.count(level))
                  previous.take(level, m_rasterMeshes);
              auto &owner = m_rasterMeshes.at(meshKey);
              owner.scatterGroupId = group.id;
              owner.lodMeshKeys = lods.keys;
              keep.lods[meshKey] = lods;
            } else {
              ensureScatterLodMeshes(meshKey, group,
                                     geomIdx ? geomIdx->data() : nullptr,
                                     geomIdx ? geomIdx->size() : 0u);
              keep.lods[meshKey] = {partInputs[part],
                                    m_rasterMeshes.at(meshKey).lodMeshKeys};
            }
          }
          const Matrix4x4 toPlant = partToPlant(*mesh);
          if (!group.transient) {
            FoliageWindSourceMesh wm;
            wm.meshKey = meshKey;
            wm.toPlant = toPlant;
            if (mesh->geometry) {
              wm.indices = mesh->geometry->indices.data();
              wm.indexCount = mesh->geometry->indices.size();
            }
            windMeshes.push_back(std::move(wm));
          }
          meta.entriesBySrc[si].push_back({meshKey, toPlant});
        }
        // Hierarchical wind skeleton of the whole source (bark + leaf meshes
        // together), after its LOD meshes exist. No-op unless wind foliage.
        if (windKept) {
          for (const auto &wm : windMeshes) {
            const auto &owner = m_rasterMeshes.at(wm.meshKey);
            for (const std::string *key : {&wm.meshKey, &owner.lodMeshKeys[0],
                                           &owner.lodMeshKeys[1], &owner.proxyMeshKey}) {
              const auto record = windBefore.find(*key);
              if (record != windBefore.end())
                m_foliageWindRecords[*key] = record->second;
            }
          }
          keepWindStats(group.id, static_cast<int>(si));
        } else {
          bakeFoliageWindSource(group, si, windMeshes);
        }
        continue;
      }
      const auto *triSource = source.centered_triangles_ptr
                                  ? source.centered_triangles_ptr.get()
                                  : nullptr;
      if ((!triSource || triSource->empty()) && source.triangles.empty())
        continue;

      std::string meshKey;
      if (triSource) {
        const auto srcPtr = reinterpret_cast<uintptr_t>(triSource);
        meshKey = "[Raster-Group]-" + std::to_string(group.id) + "-" +
                  std::to_string(si) + "-" + std::to_string(srcPtr) + "-" +
                  std::to_string(triSource->size());
        ensureRasterMeshForTriangles(meshKey, *triSource);
      } else {
        const auto srcPtr = reinterpret_cast<uintptr_t>(&source.triangles);
        meshKey = "[Raster-Group]-" + std::to_string(group.id) + "-" +
                  std::to_string(si) + "-" + std::to_string(srcPtr) + "-" +
                  std::to_string(source.triangles.size());
        ensureRasterMeshForTriangles(meshKey, source.triangles);
      }

      auto rasterMeshIt = m_rasterMeshes.find(meshKey);
      if (rasterMeshIt != m_rasterMeshes.end()) {
        rasterMeshIt->second.isScatterGroup = true;
        // Simulation splat pools (transient) are never demoted to the
        // foliage card proxy -- see RasterMeshBuffer::scatterLodExempt.
        if (group.transient)
          rasterMeshIt->second.scatterLodExempt = true;
        // Legacy triangle lists have no flat source for an atlas.
      }
      meta.entriesBySrc[si].push_back(
          {std::move(meshKey), Matrix4x4::identity()});
    }

    // Transient (simulation) pools keep EVERY slot, zero-scale ones masked
    // off: slots fill and empty every frame, and syncRasterInstanceTransforms
    // can only update instances that exist. Compacting them out meant a
    // particle born into an existing slot never reached raster until a
    // structural rebuild -- which the generation gate then skipped.
    const bool keepAllSlots = group.transient;
    const size_t visualChildren =
        group.point_sphere_mode
            ? std::max<size_t>(1u, group.point_sphere_visual_children)
            : 1u;
    for (const auto &inst : group.instances) {
      if (!keepAllSlots && inst.scale.x == 0.0f && inst.scale.y == 0.0f &&
          inst.scale.z == 0.0f) {
        continue;
      }
      int srcIdx = inst.source_index;
      if (srcIdx < 0 || srcIdx >= static_cast<int>(group.sources.size()))
        srcIdx = 0;
      if (srcIdx < static_cast<int>(meta.entriesBySrc.size()))
        totalValidScatterInstances +=
            meta.entriesBySrc[srcIdx].size() * visualChildren;
    }
  }

  cardUploads.flush();
  }

  // What nobody took left the scene or has other content now. RayFusion follows by name: a
  // recycled buffer handle must not pass for the old mesh.
  const size_t keptMeshes = previous.takenCount();
  for (auto &[key, mesh] : previous.left()) {
    if (!mesh.isScatterProxy)
      MeshTopologyEdits::sceneAs.insert(key);
    destroyRasterMesh(mesh);
  }
  previous.left().clear();
  if (keepMeshes) {
    for (const auto &[key, mesh] : m_rasterMeshes)
      if (!mesh.isScatterProxy && !previous.taken(key))
        MeshTopologyEdits::sceneAs.insert(key);
  } else {
    MeshTopologyEdits::sceneAs = {MeshTopologyEdits::kEveryMesh};
  }
  std::erase_if(m_rasterMeshBBoxes, [this](const auto &entry) {
    return !m_rasterMeshes.count(entry.first);
  });

  const auto rfCap = Backend::computeRayFusionExcludedScatterGroups(
      instanceGroups, m_rasterInstances.size());
  Backend::setLastRayFusionScatterCap(rfCap);

  m_rasterInstances.reserve(m_rasterInstances.size() +
                            totalValidScatterInstances);

  unsigned num_threads = std::thread::hardware_concurrency();
  if (num_threads == 0)
    num_threads = 4;
  const size_t kParallelThreshold = 1024;

  {
  RTPERF_FRAME_SCOPE("raster.build.rows");
  for (size_t gi = 0; gi < instanceGroups.size(); ++gi) {
    const auto &group = instanceGroups[gi];
    if (group.raster_sphere_active ||
        (group.point_sphere_mode && !group.rendered_rt_excluded))
      continue;
    if (group.instances.empty() || group.sources.empty())
      continue;
    const auto &entriesBySrc = groupMeta[gi].entriesBySrc;
    if (entriesBySrc.empty())
      continue;

    const size_t count = group.instances.size();
    const bool keepAllSlots = group.transient;
    const uint32_t visualChildren =
        group.point_sphere_mode
            ? std::max<uint32_t>(1u, group.point_sphere_visual_children)
            : 1u;
    std::vector<size_t> offsets(count + 1, 0);
    for (size_t i = 0; i < count; ++i) {
      if (!keepAllSlots && group.instances[i].scale.x == 0.0f &&
          group.instances[i].scale.y == 0.0f &&
          group.instances[i].scale.z == 0.0f) {
        offsets[i + 1] = offsets[i];
        continue;
      }
      int srcIdx = group.instances[i].source_index;
      if (srcIdx < 0 || srcIdx >= static_cast<int>(group.sources.size()))
        srcIdx = 0;
      offsets[i + 1] =
          offsets[i] + (srcIdx < static_cast<int>(entriesBySrc.size())
                            ? entriesBySrc[srcIdx].size() * visualChildren
                            : 0);
    }
    std::vector<RasterInstance> localInstances(offsets.back());

    std::vector<uint8_t> sourceMasks(group.sources.size(), RayVisibility::kMaskBoth);
    {
      const bool groupFoliage = !group.transient && group.wind_settings.enabled;
      const auto shadowPol = ScatterShadowPolicy::resolve(group.shadow, groupFoliage);
      const bool groupNoShadow = shadowPol.effective_mode == ScatterShadowPolicy::Mode::None;
      for (size_t s = 0; s < group.sources.size(); ++s) {
        const RayVisibility::Flags rf = RayVisibility::get(group.sources[s].name);
        RayVisibility::Flags effective = rf;
        if (groupNoShadow) {
          effective.shadow = false;
        }
        sourceMasks[s] = RayVisibility::maskFor(effective);
      }
    }
    const bool rfGroupExcluded = group.rendered_rt_excluded ||
        rfCap.excludedGroupIds.contains(group.id);
    auto fillRange = [&group, &entriesBySrc, &offsets, &localInstances,
                      &sourceMasks, keepAllSlots, visualChildren,
                      rfGroupExcluded](size_t start, size_t end) {
      const std::string nodePrefix =
          "_inst_gid" + std::to_string(group.id) + "_";
      for (size_t i = start; i < end; ++i) {
        const auto &inst = group.instances[i];
        const bool zeroScale = inst.scale.x == 0.0f && inst.scale.y == 0.0f &&
                               inst.scale.z == 0.0f;
        if (zeroScale && !keepAllSlots) {
          continue;
        }
        int srcIdx = inst.source_index;
        if (srcIdx < 0 || srcIdx >= static_cast<int>(group.sources.size()))
          srcIdx = 0;
        if (srcIdx >= static_cast<int>(entriesBySrc.size())) {
          continue; // invalid src — leave default-constructed (meshKey stays
                    // empty)
        }
        for (uint32_t child = 0; child < visualChildren; ++child) {
          InstanceTransform visualTransform;
          if (!RayTrophiSim::Fluid::resolveFluidRenderProxyTransform(
                  group, static_cast<uint32_t>(i), child, visualTransform)) {
            continue;
          }
          for (size_t part = 0; part < entriesBySrc[srcIdx].size(); ++part) {
            const auto &entry = entriesBySrc[srcIdx][part];
            const size_t localIndex =
                offsets[i] + child * entriesBySrc[srcIdx].size() + part;
            auto &ri = localInstances[localIndex];
            ri.meshKey = entry.meshKey;
            ri.nodeName =
                nodePrefix + std::to_string(i) + "_c" + std::to_string(child);
            ri.transform = visualTransform.toMatrix() * entry.sourceToScatter;
            ri.shownMask = sourceMasks[srcIdx];
            ri.mask = zeroScale || !InstanceManager::getInstance().isScatterVisible(group, i) ? 0 : ri.shownMask;
            ri.simPoolSlot = keepAllSlots;
            ri.shadowWind = !group.transient && group.wind_settings.enabled;
            ri.localShadowPolicy =
                static_cast<std::uint8_t>(group.localShadowInvalidation());
            ri.scatterGroupId = group.id;
            if (group.point_sphere_mode || !group.point_sphere_ids.empty()) {
              ri.objectRandom =
                  RayTrophiSim::Fluid::fluidRenderProxyObjectRandom(
                      group, static_cast<uint32_t>(i), child);
            }
            ri.rayFusionExcluded = rfGroupExcluded;
            ri.scatterInstanceIndex = static_cast<uint32_t>(i);
            ri.fluidProxyChildIndex = static_cast<uint8_t>(child);
            ri.scatterSourceTransform = entry.sourceToScatter;
          }
        }
      }
    };

    if (count < kParallelThreshold || num_threads < 2) {
      fillRange(0, count);
    } else {
      const size_t chunk = (count + num_threads - 1) / num_threads;
      std::vector<std::future<void>> futures;
      futures.reserve(num_threads);
      for (unsigned t = 0; t < num_threads; ++t) {
        const size_t s = t * chunk;
        const size_t e = (std::min)(s + chunk, count);
        if (s >= e)
          break;
        futures.push_back(std::async(std::launch::async, fillRange, s, e));
      }
      for (auto &f : futures)
        f.get();
    }

    // Spatially cluster large non-transient scatter groups (16 m cells) so every
    // 256-instance GPU workgroup in raster_cull.comp has a tight chunk sphere.
    if (!group.transient && localInstances.size() >= 512u) {
      // Small keys are sorted, not the rows: a row is large and its name is a string.
      struct Cell {
        uint32_t mesh;
        int32_t x, z;
        uint32_t row;
      };
      std::vector<std::string> names;
      for (const auto &entries : entriesBySrc)
        for (const auto &entry : entries)
          names.push_back(entry.meshKey);
      std::sort(names.begin(), names.end());
      std::unordered_map<std::string, uint32_t> rank;
      for (const auto &name : names)
        rank.emplace(name, static_cast<uint32_t>(rank.size()));
      std::vector<Cell> cells;
      cells.reserve(localInstances.size());
      for (size_t i = 0; i < localInstances.size(); ++i) {
        const auto &row = localInstances[i];
        const auto mesh = rank.find(row.meshKey);
        if (mesh == rank.end())
          continue; // an invalid slot, dropped below as well
        cells.push_back({mesh->second,
                         static_cast<int32_t>(std::floor(row.transform.m[0][3] * 0.0625f)),
                         static_cast<int32_t>(std::floor(row.transform.m[2][3] * 0.0625f)),
                         static_cast<uint32_t>(i)});
      }
      std::sort(cells.begin(), cells.end(), [](const Cell &a, const Cell &b) {
        return std::tie(a.mesh, a.x, a.z, a.row) < std::tie(b.mesh, b.x, b.z, b.row);
      });
      std::vector<RasterInstance> sorted;
      sorted.reserve(cells.size());
      for (const Cell &cell : cells)
        sorted.push_back(std::move(localInstances[cell.row]));
      localInstances = std::move(sorted);
    }

    // Serial compact — skip invalid slots.
    for (auto &ri : localInstances) {
      if (ri.meshKey.empty())
        continue;
      m_rasterInstances.push_back(std::move(ri));
    }
  }
  }

  syncRayFusionSpheresFromGroups(instanceGroups);
  markRasterShadowCacheDirty();

  // Assign localBBox from cached mesh AABB and compute worldBBox per instance.
  // Parallelized — m_rasterMeshBBoxes is read-only from here on; per-instance
  // writes touch disjoint RasterInstance objects.
  {
    const size_t total = m_rasterInstances.size();
    auto bboxRange = [this](size_t start, size_t end) {
      for (size_t i = start; i < end; ++i) {
        auto &ri = m_rasterInstances[i];
        auto bboxIt = m_rasterMeshBBoxes.find(ri.meshKey);
        if (bboxIt != m_rasterMeshBBoxes.end()) {
          ri.localBBox = bboxIt->second;
          updateRasterInstanceWorldBBox(ri);
        }
      }
    };

    if (total < kParallelThreshold || num_threads < 2) {
      bboxRange(0, total);
    } else {
      const size_t chunk = (total + num_threads - 1) / num_threads;
      std::vector<std::future<void>> futures;
      futures.reserve(num_threads);
      for (unsigned t = 0; t < num_threads; ++t) {
        const size_t s = t * chunk;
        const size_t e = (std::min)(s + chunk, total);
        if (s >= e)
          break;
        futures.push_back(std::async(std::launch::async, bboxRange, s, e));
      }
      for (auto &f : futures)
        f.get();
    }
  }

  for (uint32_t i = 0; i < static_cast<uint32_t>(m_rasterInstances.size());
       ++i) {
    auto meshIt = m_rasterMeshes.find(m_rasterInstances[i].meshKey);
    if (meshIt == m_rasterMeshes.end())
      continue;
    meshIt->second.instanceIndices.push_back(i);
  }
  // ★★★★ THE call this override used to be missing. Without it
  //   m_rasterUseGlobalInstBuffer stayed false forever in the realtime
  //   viewport, which cost TWO things at once, both measured 2026-09-08 on a
  //   1000-instance foliage scene:
  //     1. GPU culling and the scatter LOD proxies never engaged, so 45.9M
  //        triangles were submitted every frame (proxies carried 30k of them)
  //        against a 29.6M target -- and the screen looks CORRECT, just slow.
  //     2. setRasterVisibleInstances fell to the per-mesh upload path, whose
  //        first statement is drainInteractiveViewportInFlight(). Measured
  //        0.98 full frame-ring drains PER FRAME: no CPU/GPU overlap at all.
  //   Shared with the base class rather than copied, because copying this
  //   tail is exactly how the call went missing in the first place.
  {
    RTPERF_FRAME_SCOPE("raster.build.layout");
    refreshRasterInstanceLayout();
  }

  m_rasterGeometryDirty = false;
  m_interactiveViewport.dirty = true;
  m_lastCameraHash = 0;

  // Stamp current scene generation so we can skip redundant rebuilds later.
  {
    using ::g_scene_geometry_generation; // block-scope extern would name the
                                         // enclosing namespace on conforming
                                         // compilers
    MeshTopologyEdits::rasterRebuilt();
    m_rasterBuiltGeometryGeneration =
        g_scene_geometry_generation.load(std::memory_order_acquire);
    m_rasterBuiltGenSource = "VulkanViewportBackend::buildRasterGeometry";
    const auto rasterBuildMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - rasterBuildStart)
            .count();
    SCENE_LOG_INFO("[ViewportRaster] buildRasterGeometry done: gen=" +
                   std::to_string(m_rasterBuiltGeometryGeneration) +
                   " meshes=" + std::to_string(m_rasterMeshes.size()) +
                   " (kept " + std::to_string(keptMeshes) + ")" +
                   " instances=" + std::to_string(m_rasterInstances.size()) +
                   " (" + std::to_string(rasterBuildMs) + " ms)");
  }
}

void VulkanViewportBackend::syncRasterInstanceTransforms(
    const std::vector<std::shared_ptr<Hittable>> &objects) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  syncRayFusionSpheresFromGroups(InstanceManager::getInstance().getGroups());
  if (m_rasterInstances.empty())
    return;

  std::unordered_map<std::string, Matrix4x4> transformMap;
  transformMap.reserve(objects.size());
  std::unordered_map<std::string, bool> visibilityMap;
  visibilityMap.reserve(objects.size());

  std::function<void(const std::shared_ptr<Hittable> &)> collectTransforms;
  collectTransforms = [&](const std::shared_ptr<Hittable> &obj) {
    if (!obj)
      return;
    if (auto inst = std::dynamic_pointer_cast<HittableInstance>(obj)) {
      if (!inst->node_name.empty()) {
        transformMap[inst->node_name] = inst->transform;
      }
    } else if (auto list = std::dynamic_pointer_cast<HittableList>(obj)) {
      for (auto &child : list->objects)
        collectTransforms(child);
    } else if (auto bvh = std::dynamic_pointer_cast<ParallelBVHNode>(obj)) {
      collectTransforms(bvh->left);
      collectTransforms(bvh->right);
    } else if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
      auto th = tri->getTransformPtr();
      std::string name = tri->getNodeName();
      if (!name.empty() && th) {
        transformMap[name] = tri->getTransformMatrix();
      }
    } else if (auto tm = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
      // Flat (direct SoA) mesh: drives its world transform through its own
      // handle. Without this the Solid/Matcap viewport never refreshed a
      // keyframed/physics-driven flat mesh per frame — it froze during playback
      // (RT updated correctly, raster did not).
      if (!tm->nodeName.empty() && tm->transform) {
        transformMap[tm->nodeName] = tm->transform->getFinal();
        visibilityMap[tm->nodeName] = tm->visible;
      }
    }
  };

  auto hasInstancePrefix = [](const std::string &nodeName) -> bool {
    return nodeName.rfind("_inst_gid", 0) == 0;
  };
  size_t baseObjectCount = objects.size();
  while (baseObjectCount > 0) {
    const auto &obj = objects[baseObjectCount - 1];
    auto inst = std::dynamic_pointer_cast<HittableInstance>(obj);
    if (!inst || !hasInstancePrefix(inst->node_name)) {
      break;
    }
    --baseObjectCount;
  }

  for (size_t i = 0; i < baseObjectCount; ++i) {
    collectTransforms(objects[i]);
  }

  const auto &instanceGroups = InstanceManager::getInstance().getGroups();
  std::unordered_map<int, const InstanceGroup *> scatterGroupsById;
  scatterGroupsById.reserve(instanceGroups.size());
  // Rows of a group that did not move on since the last sync are already right.
  // Simulation bridges (transient) rewrite their pools without a revision.
  std::unordered_map<int, ScatterSyncState> scatterNow;
  std::unordered_set<int> cleanScatterGroups;
  const bool sameRows = m_rasterScatterSyncedRows == m_rasterInstances.data() &&
                        m_rasterScatterSyncedRowCount == m_rasterInstances.size();
  for (const auto &group : instanceGroups) {
    if (!group.instances.empty()) {
      scatterGroupsById.emplace(group.id, &group);
      if (!group.transient) {
        const ScatterSyncState now{
            group.transform_revision, group.instances.size(),
            static_cast<uint8_t>(group.localShadowInvalidation()),
            group.wind_settings.enabled};
        const auto seen = m_rasterScatterSynced.find(group.id);
        if (sameRows && seen != m_rasterScatterSynced.end() && seen->second == now)
          cleanScatterGroups.insert(group.id);
        scatterNow.emplace(group.id, now);
      }
    }
  }
  m_rasterScatterSynced = std::move(scatterNow);
  m_rasterScatterSyncedRows = m_rasterInstances.data();
  m_rasterScatterSyncedRowCount = m_rasterInstances.size();

  RTPERF_SCOPE("raster.sync.rows");
  // Valley: one walking NPC made this pass read 1M+ rows (9 ms of CPU) only to
  // find that every plant group was clean. The run list skips them unread.
  auto rowGroup = [](const RasterInstance &row) {
    return row.scatterGroupId >= 0 && row.scatterInstanceIndex != UINT32_MAX
               ? row.scatterGroupId
               : -1;
  };
  bool runsCurrent = sameRows && !m_rasterRowRuns.empty() &&
                     m_rasterRowRuns.back().end == m_rasterInstances.size();
  for (size_t r = 0; runsCurrent && r < m_rasterRowRuns.size(); ++r) {
    const RasterRowRun &run = m_rasterRowRuns[r];
    const auto &first = m_rasterInstances[run.begin];
    const auto &last = m_rasterInstances[run.end - 1];
    runsCurrent = rowGroup(first) == run.group && rowGroup(last) == run.group &&
                  first.scatterInstanceIndex == run.firstSlot &&
                  last.scatterInstanceIndex == run.lastSlot;
  }
  if (!runsCurrent) {
    m_rasterRowRuns.clear();
    for (size_t i = 0; i < m_rasterInstances.size(); ++i) {
      const auto &row = m_rasterInstances[i];
      const int group = rowGroup(row);
      if (m_rasterRowRuns.empty() || m_rasterRowRuns.back().group != group)
        m_rasterRowRuns.push_back({i, i, group, row.scatterInstanceIndex, 0u});
      m_rasterRowRuns.back().end = i + 1;
      m_rasterRowRuns.back().lastSlot = row.scatterInstanceIndex;
    }
  }
  std::vector<std::pair<size_t, size_t>> work;
  size_t workRows = 0;
  for (const RasterRowRun &run : m_rasterRowRuns) {
    if (run.group >= 0 && cleanScatterGroups.count(run.group) != 0)
      continue;
    work.emplace_back(run.begin, run.end);
    workRows += run.end - run.begin;
  }

  bool changed = false;
  std::unordered_set<std::string> dirtyMeshKeys;
  const size_t kParallelThreshold = 2048;
  unsigned numThreads = std::thread::hardware_concurrency();
  if (numThreads == 0)
    numThreads = 4;

  auto syncRange = [this, &transformMap, &visibilityMap, &scatterGroupsById
                    ](size_t start, size_t end) {
    std::unordered_set<std::string> localDirty;
    for (size_t i = start; i < end; ++i) {
      auto &ri = m_rasterInstances[i];
      Matrix4x4 newTransform;
      bool hasTransform = false;

      if (ri.scatterGroupId >= 0 && ri.scatterInstanceIndex != UINT32_MAX) {
        auto groupIt = scatterGroupsById.find(ri.scatterGroupId);
        if (groupIt != scatterGroupsById.end()) {
          const auto *group = groupIt->second;
          if (ri.scatterInstanceIndex < group->instances.size()) {
            const auto &inst = group->instances[ri.scatterInstanceIndex];
            const bool windNow = !group->transient && group->wind_settings.enabled;
            const std::uint8_t policyNow =
                static_cast<std::uint8_t>(group->localShadowInvalidation());
            if (ri.shadowWind != windNow || ri.localShadowPolicy != policyNow) {
              RayFusionScatter::changed(ri);
              // The shadow caster hashes read both: rebuild them.
              localDirty.insert(ri.meshKey);
            }
            ri.shadowWind = windNow;
            ri.localShadowPolicy = policyNow;
            if (ri.simPoolSlot) {
              const uint8_t mask =
                  (inst.scale.x == 0.0f && inst.scale.y == 0.0f &&
                   inst.scale.z == 0.0f)
                      ? 0
                      : 0xFF;
              if (mask != ri.mask) {
                ri.mask = mask;
                localDirty.insert(ri.meshKey);
              }
              // An empty slot that stays empty has nothing to
              // update. A 1M pool is mostly such slots, and the
              // matrix build + compare below measured ~40 ms per
              // sim frame in Material mode (pool 524k -> 1M at
              // the same live count: 49 -> 91 ms).
              if (mask == 0)
                continue;
            }
            InstanceTransform visualTransform;
            if (!RayTrophiSim::Fluid::resolveFluidRenderProxyTransform(
                    *group, ri.scatterInstanceIndex, ri.fluidProxyChildIndex,
                    visualTransform)) {
              continue;
            }
            // Same composition as buildRasterGeometry. Dropping the
            // source factor moved flat-source scatter by its
            // recentering offset on the first transform sync.
            newTransform =
                visualTransform.toMatrix() * ri.scatterSourceTransform;
            hasTransform = true;
          }
        }
      } else {
        auto it = transformMap.find(ri.nodeName);
        if (it != transformMap.end()) {
          newTransform = it->second;
          hasTransform = true;
        }
        auto visIt = visibilityMap.find(ri.nodeName);
        if (visIt != visibilityMap.end()) {
          const uint8_t desiredMask =
              visIt->second ? RayVisibility::maskForNode(ri.nodeName) : 0;
          if (desiredMask != ri.mask) {
            RayFusionScatter::changed(ri);
            ri.mask = desiredMask;
            localDirty.insert(ri.meshKey);
          }
        }
      }

      if (hasTransform && !(ri.transform == newTransform)) {
        ri.transform = newTransform;
        updateRasterInstanceWorldBBox(ri);
        localDirty.insert(ri.meshKey);
      }
    }
    return localDirty;
  };

  if (workRows < kParallelThreshold || numThreads < 2) {
    for (const auto &[begin, end] : work) {
      auto localDirty = syncRange(begin, end);
      dirtyMeshKeys.insert(localDirty.begin(), localDirty.end());
    }
  } else {
    // Equal shares of rows; a share may span several runs.
    const size_t chunk = (workRows + numThreads - 1) / numThreads;
    std::vector<std::vector<std::pair<size_t, size_t>>> shares(1);
    size_t filled = 0;
    for (auto [begin, end] : work) {
      while (begin < end) {
        if (filled == chunk) {
          shares.emplace_back();
          filled = 0;
        }
        const size_t take = (std::min)(end - begin, chunk - filled);
        shares.back().emplace_back(begin, begin + take);
        begin += take;
        filled += take;
      }
    }
    std::vector<std::future<std::unordered_set<std::string>>> futures;
    futures.reserve(shares.size());
    for (const auto &share : shares) {
      futures.push_back(std::async(std::launch::async, [&syncRange, &share] {
        std::unordered_set<std::string> dirty;
        for (const auto &[begin, end] : share) {
          auto localDirty = syncRange(begin, end);
          dirty.insert(localDirty.begin(), localDirty.end());
        }
        return dirty;
      }));
    }
    for (auto &f : futures) {
      auto localDirty = f.get();
      dirtyMeshKeys.insert(localDirty.begin(), localDirty.end());
    }
  }
  changed = !dirtyMeshKeys.empty();

  if (changed) {
    if (!(m_rasterUseGlobalInstBuffer && m_rasterGlobalInstBuf &&
          m_rasterGlobalInstBuf->isReady())) {
      drainInteractiveViewportInFlight("transform_fallback");
    }
    for (const auto &meshKey : dirtyMeshKeys) {
      auto meshIt = m_rasterMeshes.find(meshKey);
      if (meshIt != m_rasterMeshes.end()) {
        uploadRasterInstanceBuffer(meshIt->second);
      }
    }
    // uploadRasterInstanceBuffer marked each dirty mesh for the shadow cache.
    m_interactiveViewport.dirty = true;
  }
}

void VulkanViewportBackend::syncRasterSkinnedVertices(
    const std::vector<std::shared_ptr<Hittable>> &objects,
    const std::vector<Matrix4x4> &boneMatrices) {
  if (m_rasterInstances.empty() || m_rasterMeshes.empty() ||
      boneMatrices.empty())
    return;
  if (m_viewportMode != ViewportMode::Solid &&
      m_viewportMode != ViewportMode::Matcap &&
      m_viewportMode != ViewportMode::MaterialPreview)
    return;

  static bool loggedGpuViewportSkinning = false;
  static bool loggedCpuViewportSkinningFallback = false;
  static bool loggedMixedViewportSkinningPath = false;

  uint32_t skinnedMeshCount = 0;
  if (m_device) {
    if (!m_rasterSkinningBatch) {
      m_rasterSkinningBatch = std::make_shared<RasterSkinningBatchState>();
    }
    const bool batchOk = dispatchRasterSkinningBatchAsync(
        *m_device, *m_rasterSkinningBatch, m_rasterMeshes, boneMatrices,
        [this]() { drainInteractiveViewportInFlight("skinning_async"); }, skinnedMeshCount);
    if (batchOk && skinnedMeshCount > 0) {
      if (!loggedGpuViewportSkinning) {
        VK_INFO() << "[ViewportSkinning] Using batched async GPU compute "
                     "skinning for "
                  << skinnedMeshCount << " raster mesh(es)" << std::endl;
        loggedGpuViewportSkinning = true;
      }
      noteSkinnedPose(boneMatrices);
      Hair::RasterPoseHandoff::publish(static_cast<VulkanBackendAdapter*>(this),m_device->getDevice(),m_rasterMeshes,m_rasterSkinningBatch->sharedBoneMatsBuffer,boneMatrices.size());
      m_interactiveViewport.dirty = true;
      return;
    }
    if (batchOk && skinnedMeshCount == 0) {
      return;
    }
  }

  drainInteractiveViewportInFlight("skinning_fallback");

  skinnedMeshCount = 0;
  uint32_t gpuDispatchCount = 0;
  for (auto &[meshKey, mesh] : m_rasterMeshes) {
    if (!mesh.hasSkinning)
      continue;
    ++skinnedMeshCount;
    if(mesh.shapeBinding && !VulkanRT::updateShapeBaseFallback(*m_device,*mesh.shapeBinding,
        mesh.baseVertexBuffer,mesh.baseNormalBuffer,mesh.vertexCount))continue;
    const bool dispatched = m_device->dispatchSkinningToBuffers(
        mesh.baseVertexBuffer, mesh.baseNormalBuffer, mesh.boneIndexBuffer,
        mesh.boneWeightBuffer, mesh.persistentBoneMatsBuffer,
        mesh.persistentBoneMatsBufSize, mesh.skinningDescSet, mesh.vertexBuffer,
        mesh.normalBuffer, mesh.vertexCount, boneMatrices);
    if (dispatched) {
      ++gpuDispatchCount;
    }
  }

  if (skinnedMeshCount > 0 && gpuDispatchCount == skinnedMeshCount) {
    if (!loggedGpuViewportSkinning) {
      VK_INFO() << "[ViewportSkinning] Using GPU compute skinning for "
                << gpuDispatchCount << " raster mesh(es)" << std::endl;
      loggedGpuViewportSkinning = true;
    }
    // ★★★★ The skinned vertex buffers were just rewritten IN PLACE: same
    //   allocation, same device address, same vertex count. Every gate that
    //   watches handles and counts -- including the RayFusion scene-AS
    //   signature -- is structurally blind to that, so the deformation has to
    //   announce itself, or the BLAS built over these very buffers keeps
    //   describing the pose it was built in and the character animates in the
    //   raster image while casting a frozen shadow.
    //   noteSkinnedPose decides whether anything actually MOVED: this dispatch
    //   runs every frame regardless, and a parked timeline must not pay for it.
    noteSkinnedPose(boneMatrices);
    m_interactiveViewport.dirty = true;
    return;
  }

  if (skinnedMeshCount > 0 && gpuDispatchCount == 0 &&
      !loggedCpuViewportSkinningFallback) {
    VK_INFO() << "[ViewportSkinning] GPU skinning unavailable, falling back to "
                 "CPU skinning for "
              << skinnedMeshCount << " raster mesh(es)" << std::endl;
    loggedCpuViewportSkinningFallback = true;
  } else if (skinnedMeshCount > 0 && gpuDispatchCount != skinnedMeshCount &&
             !loggedMixedViewportSkinningPath) {
    VK_INFO() << "[ViewportSkinning] Partial GPU skinning failure ("
              << gpuDispatchCount << "/" << skinnedMeshCount
              << "), using CPU fallback for viewport update" << std::endl;
    loggedMixedViewportSkinningPath = true;
  }

  struct SkinnedGroup {
    std::string meshKey;
    std::vector<std::shared_ptr<Triangle>> triangles;
    std::shared_ptr<TriangleMesh> mesh;
  };
  std::unordered_map<void *, SkinnedGroup> skinnedGroups;

  std::unordered_map<std::string, std::string> nodeToMeshKey;
  for (const auto &ri : m_rasterInstances) {
    nodeToMeshKey[ri.nodeName] = ri.meshKey;
  }

  std::function<void(const std::shared_ptr<Hittable> &)> collectSkinned;
  collectSkinned = [&](const std::shared_ptr<Hittable> &obj) {
    if (!obj)
      return;
    if (auto list = std::dynamic_pointer_cast<HittableList>(obj)) {
      for (auto &child : list->objects)
        collectSkinned(child);
    } else if (auto bvh = std::dynamic_pointer_cast<ParallelBVHNode>(obj)) {
      collectSkinned(bvh->left);
      collectSkinned(bvh->right);
    } else if (auto tri = std::dynamic_pointer_cast<Triangle>(obj)) {
      if (!tri->visible || !tri->hasSkinData())
        return;
      auto th = tri->getTransformPtr();
      void *groupKey = th ? (void *)th : (void *)tri.get();
      auto &grp = skinnedGroups[groupKey];
      if (grp.meshKey.empty()) {
        std::string nodeName = tri->getNodeName();
        auto it = nodeToMeshKey.find(nodeName);
        if (it != nodeToMeshKey.end()) {
          grp.meshKey = it->second;
        }
      }
      grp.triangles.push_back(tri);
    } else if (auto mesh = std::dynamic_pointer_cast<TriangleMesh>(obj)) {
      if (!mesh->visible || !mesh->hasSkinWeights())
        return;
      void *groupKey = mesh->transform
                           ? static_cast<void *>(mesh->transform.get())
                           : static_cast<void *>(mesh.get());
      auto &grp = skinnedGroups[groupKey];
      auto it = nodeToMeshKey.find(mesh->nodeName);
      if (it != nodeToMeshKey.end())
        grp.meshKey = it->second;
      grp.mesh = mesh;
    }
  };
  for (const auto &obj : objects)
    collectSkinned(obj);

  if (skinnedGroups.empty())
    return;

  for (auto &[key, grp] : skinnedGroups) {
    if (grp.meshKey.empty() || (grp.triangles.empty() && !grp.mesh))
      continue;
    auto meshIt = m_rasterMeshes.find(grp.meshKey);
    if (meshIt == m_rasterMeshes.end())
      continue;

    auto &rmb = meshIt->second;
    if (rmb.scatterCut.drawable()) rmb.scatterCut = {};
    const size_t vertCount = grp.mesh && grp.mesh->geometry
                                 ? grp.mesh->geometry->indices.size()
                                 : grp.triangles.size() * 3;
    const size_t floatCount = vertCount * 3;
    if (rmb.vertexCount != static_cast<uint32_t>(vertCount))
      continue;

    std::vector<float> newPositions(floatCount);
    std::vector<float> newNormals(floatCount);
    size_t idx = 0;

    if (grp.mesh && grp.mesh->geometry) {
      grp.mesh->applySkinning(boneMatrices);
      const Vec3 *positions = grp.mesh->geometry->get_positions();
      const Vec3 *normals = grp.mesh->geometry->get_normals();
      for (uint32_t vertexIndex : grp.mesh->geometry->indices) {
        const Vec3 position = positions ? positions[vertexIndex] : Vec3(0.0f);
        const Vec3 normal =
            normals ? normals[vertexIndex] : Vec3(0.0f, 1.0f, 0.0f);
        newPositions[idx] = position.x;
        newPositions[idx + 1] = position.y;
        newPositions[idx + 2] = position.z;
        newNormals[idx] = normal.x;
        newNormals[idx + 1] = normal.y;
        newNormals[idx + 2] = normal.z;
        idx += 3;
      }
    } else {
      for (const auto &tri : grp.triangles) {
        for (int v = 0; v < 3; ++v) {
          Vec3 p = tri->apply_bone_to_vertex(v, boneMatrices);
          Vec3 n = tri->apply_bone_to_normal(tri->getOriginalVertexNormal(v),
                                             tri->getSkinBoneWeights(v),
                                             boneMatrices);
          newPositions[idx] = p.x;
          newPositions[idx + 1] = p.y;
          newPositions[idx + 2] = p.z;
          newNormals[idx] = n.x;
          newNormals[idx + 1] = n.y;
          newNormals[idx + 2] = n.z;
          idx += 3;
        }
      }
    }

    if (rmb.cpuPositions.size() == floatCount) {
      size_t dirtyMin = floatCount, dirtyMax = 0;
      for (size_t i = 0; i < floatCount; ++i) {
        if (newPositions[i] != rmb.cpuPositions[i] ||
            newNormals[i] != rmb.cpuNormals[i]) {
          if (i < dirtyMin)
            dirtyMin = i;
          if (i > dirtyMax)
            dirtyMax = i;
        }
      }
      if (dirtyMin <= dirtyMax) {
        dirtyMin = (dirtyMin / 3) * 3;
        dirtyMax = ((dirtyMax / 3) + 1) * 3;
        if (dirtyMax > floatCount)
          dirtyMax = floatCount;
        const uint64_t byteOff = dirtyMin * sizeof(float);
        const uint64_t byteLen = (dirtyMax - dirtyMin) * sizeof(float);
        m_device->uploadBuffer(rmb.vertexBuffer, &newPositions[dirtyMin],
                               byteLen, byteOff);
        m_device->uploadBuffer(rmb.normalBuffer, &newNormals[dirtyMin], byteLen,
                               byteOff);
        std::memcpy(&rmb.cpuPositions[dirtyMin], &newPositions[dirtyMin],
                    byteLen);
        std::memcpy(&rmb.cpuNormals[dirtyMin], &newNormals[dirtyMin], byteLen);
      }
    } else {
      m_device->uploadBuffer(rmb.vertexBuffer, newPositions.data(),
                             floatCount * sizeof(float));
      m_device->uploadBuffer(rmb.normalBuffer, newNormals.data(),
                             floatCount * sizeof(float));
      rmb.cpuPositions = std::move(newPositions);
      rmb.cpuNormals = std::move(newNormals);
    }
  }
  // ★★★★ The skinned vertex buffers were just rewritten IN PLACE: same
  //   allocation, same device address, same vertex count. Every gate that
  //   watches handles and counts -- including the RayFusion scene-AS
  //   signature -- is structurally blind to that, so the deformation has to
  //   announce itself, or the BLAS built over these very buffers keeps
  //   describing the pose it was built in and the character animates in the
  //   raster image while casting a frozen shadow.
  //   noteSkinnedPose decides whether anything actually MOVED: this dispatch
  //   runs every frame regardless, and a parked timeline must not pay for it.
  noteSkinnedPose(boneMatrices);

  m_interactiveViewport.dirty = true;
}

void VulkanBackendAdapter::uploadHairViewportLines(
    const std::vector<float> &vertexData, uint32_t vertexCount) {
  drainInteractiveViewportInFlight();
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  if (!m_device)
    return;

  // A shading-only edit never regenerates child vertices or modifies a BLAS.
  if(auto* request=Hair::RasterMaterial::pending;request&&request->only){
    request->published=Hair::RasterShading::publish(this,*m_device,request);
    if(request->published){m_interactiveViewport.dirty=true;m_currentSamples=0;}
    return;
  }

  if (Hair::RasterGpu::handle(this,*m_device,m_interactiveViewport.hairLineVertexBuffer,m_interactiveViewport.hairLineVertexCount)) {
    if(Hair::RasterGpu::pending->uploaded && m_interactiveViewport.hairLineVertexCount &&
       !Hair::RasterShading::publish(this,*m_device,Hair::RasterMaterial::pending)){
      Hair::RasterGpu::pending->uploaded=false;m_interactiveViewport.hairLineVertexCount=0;
    }
    m_interactiveViewport.dirty = true; m_currentSamples = 0; return;
  }

  if (vertexData.empty() || vertexCount == 0) {
    if (m_interactiveViewport.hairLineVertexBuffer.buffer) {
      m_device->destroyBuffer(m_interactiveViewport.hairLineVertexBuffer);
    }
    m_interactiveViewport.hairLineVertexCount = 0;
    Hair::RasterShading::release(this,*m_device);
    m_interactiveViewport.dirty = true;
    return;
  }

  const uint64_t byteSize = vertexData.size() * sizeof(float);

  // Reallocate only when current buffer is too small
  if (!m_interactiveViewport.hairLineVertexBuffer.buffer ||
      m_interactiveViewport.hairLineVertexBuffer.size < byteSize) {
    if (m_interactiveViewport.hairLineVertexBuffer.buffer) {
      m_device->destroyBuffer(m_interactiveViewport.hairLineVertexBuffer);
    }
    VulkanRT::BufferCreateInfo bci{};
    bci.size = byteSize;
    bci.usage =
        VulkanRT::BufferUsage::VERTEX | VulkanRT::BufferUsage::TRANSFER_DST;
    bci.location = VulkanRT::MemoryLocation::GPU_ONLY;
    m_interactiveViewport.hairLineVertexBuffer = m_device->createBuffer(bci);
  }

  if (m_interactiveViewport.hairLineVertexBuffer.buffer) {
    m_device->uploadBuffer(m_interactiveViewport.hairLineVertexBuffer,
                           vertexData.data(), byteSize, 0);
    m_interactiveViewport.hairLineVertexCount = Hair::RasterShading::publish(this,*m_device,Hair::RasterMaterial::pending)?vertexCount:0;
    m_interactiveViewport.dirty = true;
    m_currentSamples = 0; // Allow render loop to re-render the viewport
  }
}

// ============================================================================
// Edit-Mesh Overlay (raster viewport GPU wireframe / vertex / face passes)
// ============================================================================

namespace {
// Grow-only upload shared by every edit-overlay buffer: reallocates only when
// the existing buffer is too small, otherwise writes in place.
template <typename T>
void uploadEditOverlayBuffer(VulkanRT::VulkanDevice *device,
                             VulkanRT::BufferHandle &buffer,
                             const std::vector<T> &data,
                             VulkanRT::BufferUsage usage) {
  if (data.empty()) {
    return;
  }
  const uint64_t byteSize = data.size() * sizeof(T);
  if (!buffer.buffer || buffer.size < byteSize) {
    if (buffer.buffer) {
      device->destroyBuffer(buffer);
    }
    VulkanRT::BufferCreateInfo bci{};
    bci.size = byteSize;
    bci.usage = usage | VulkanRT::BufferUsage::TRANSFER_DST;
    // Use CPU_TO_GPU memory for frequently-updated overlay buffers to map and
    // copy directly. This avoids staging buffer allocation, command recording,
    // queue submission, and fence waits on the main thread, completely
    // preventing OpenMP / Vulkan queue deadlocks.
    bci.location = VulkanRT::MemoryLocation::CPU_TO_GPU;
    buffer = device->createBuffer(bci);
  }
  if (buffer.buffer) {
    device->uploadBuffer(buffer, data.data(), byteSize, 0);
  }
}
} // namespace

void VulkanBackendAdapter::uploadEditMeshOverlayGeometry(
    const std::vector<float> &positions, uint32_t vertexCount) {
  drainInteractiveViewportInFlight();
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  if (!m_device)
    return;

  if (positions.empty() || vertexCount == 0) {
    m_interactiveViewport.editVertexCount = 0;
    m_interactiveViewport.dirty = true;
    return;
  }
  uploadEditOverlayBuffer(m_device.get(),
                          m_interactiveViewport.editPositionBuffer, positions,
                          VulkanRT::BufferUsage::VERTEX);
  m_interactiveViewport.editVertexCount =
      m_interactiveViewport.editPositionBuffer.buffer ? vertexCount : 0;
  m_interactiveViewport.dirty = true;
  m_currentSamples = 0;
}

void VulkanBackendAdapter::uploadEditMeshOverlayFlags(
    const std::vector<uint32_t> &flags) {
  drainInteractiveViewportInFlight();
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  if (!m_device)
    return;

  uploadEditOverlayBuffer(m_device.get(), m_interactiveViewport.editFlagBuffer,
                          flags, VulkanRT::BufferUsage::VERTEX);
  m_interactiveViewport.dirty = true;
  m_currentSamples = 0;
}

void VulkanBackendAdapter::uploadEditMeshOverlayTopology(
    const std::vector<uint32_t> &edgeIndices,
    const std::vector<uint32_t> &faceIndices) {
  drainInteractiveViewportInFlight();
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  if (!m_device)
    return;

  uploadEditOverlayBuffer(m_device.get(),
                          m_interactiveViewport.editEdgeIndexBuffer,
                          edgeIndices, VulkanRT::BufferUsage::INDEX);
  m_interactiveViewport.editEdgeIndexCount =
      m_interactiveViewport.editEdgeIndexBuffer.buffer
          ? (uint32_t)edgeIndices.size()
          : 0;

  uploadEditOverlayBuffer(m_device.get(),
                          m_interactiveViewport.editFaceIndexBuffer,
                          faceIndices, VulkanRT::BufferUsage::INDEX);
  m_interactiveViewport.editFaceIndexCount =
      m_interactiveViewport.editFaceIndexBuffer.buffer
          ? (uint32_t)faceIndices.size()
          : 0;

  m_interactiveViewport.dirty = true;
  m_currentSamples = 0;
}

void VulkanBackendAdapter::uploadEditMeshOverlaySelectionIndices(
    const std::vector<uint32_t> &selEdgeIndices,
    const std::vector<uint32_t> &selFaceIndices) {
  drainInteractiveViewportInFlight();
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  if (!m_device)
    return;

  uploadEditOverlayBuffer(m_device.get(),
                          m_interactiveViewport.editSelEdgeIndexBuffer,
                          selEdgeIndices, VulkanRT::BufferUsage::INDEX);
  m_interactiveViewport.editSelEdgeIndexCount =
      m_interactiveViewport.editSelEdgeIndexBuffer.buffer
          ? (uint32_t)selEdgeIndices.size()
          : 0;

  uploadEditOverlayBuffer(m_device.get(),
                          m_interactiveViewport.editSelFaceIndexBuffer,
                          selFaceIndices, VulkanRT::BufferUsage::INDEX);
  m_interactiveViewport.editSelFaceIndexCount =
      m_interactiveViewport.editSelFaceIndexBuffer.buffer
          ? (uint32_t)selFaceIndices.size()
          : 0;

  m_interactiveViewport.dirty = true;
  m_currentSamples = 0;
}

void VulkanBackendAdapter::setEditMeshOverlayParams(
    const EditMeshOverlayParams &params) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  // Called every frame the overlay is active — only force a re-render when
  // something actually changed, otherwise the viewport would never settle.
  // Field-wise compare (NOT memcmp: struct padding is indeterminate).
  const EditMeshOverlayParams &cur = m_interactiveViewport.editOverlayParams;
  auto sameColor = [](const float a[4], const float b[4]) {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3];
  };
  const bool unchanged =
      cur.enabled == params.enabled && cur.drawEdges == params.drawEdges &&
      cur.drawPoints == params.drawPoints &&
      cur.drawFaces == params.drawFaces &&
      cur.softHighlight == params.softHighlight && cur.xray == params.xray &&
      cur.model == params.model && cur.pointRadiusPx == params.pointRadiusPx &&
      cur.depthBias == params.depthBias &&
      sameColor(cur.edgeColor, params.edgeColor) &&
      sameColor(cur.pointColor, params.pointColor) &&
      sameColor(cur.faceColor, params.faceColor) &&
      sameColor(cur.selectColor, params.selectColor) &&
      sameColor(cur.selectFaceColor, params.selectFaceColor);
  if (unchanged) {
    return;
  }
  m_interactiveViewport.editOverlayParams = params;
  m_interactiveViewport.dirty = true;
  m_currentSamples = 0;
}

void VulkanBackendAdapter::clearEditMeshOverlay() {
  drainInteractiveViewportInFlight();
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  if (!m_device)
    return;

  const bool hadContent = m_interactiveViewport.editOverlayParams.enabled ||
                          m_interactiveViewport.editVertexCount > 0;

  if (m_interactiveViewport.editPositionBuffer.buffer) {
    m_device->destroyBuffer(m_interactiveViewport.editPositionBuffer);
  }
  if (m_interactiveViewport.editFlagBuffer.buffer) {
    m_device->destroyBuffer(m_interactiveViewport.editFlagBuffer);
  }
  if (m_interactiveViewport.editEdgeIndexBuffer.buffer) {
    m_device->destroyBuffer(m_interactiveViewport.editEdgeIndexBuffer);
  }
  if (m_interactiveViewport.editFaceIndexBuffer.buffer) {
    m_device->destroyBuffer(m_interactiveViewport.editFaceIndexBuffer);
  }
  if (m_interactiveViewport.editSelEdgeIndexBuffer.buffer) {
    m_device->destroyBuffer(m_interactiveViewport.editSelEdgeIndexBuffer);
  }
  if (m_interactiveViewport.editSelFaceIndexBuffer.buffer) {
    m_device->destroyBuffer(m_interactiveViewport.editSelFaceIndexBuffer);
  }
  m_interactiveViewport.editVertexCount = 0;
  m_interactiveViewport.editEdgeIndexCount = 0;
  m_interactiveViewport.editFaceIndexCount = 0;
  m_interactiveViewport.editSelEdgeIndexCount = 0;
  m_interactiveViewport.editSelFaceIndexCount = 0;
  m_interactiveViewport.editOverlayParams = EditMeshOverlayParams{};

  if (hadContent) {
    m_interactiveViewport.dirty = true;
    m_currentSamples = 0;
  }
}

void VulkanBackendAdapter::setSelectionOutlineParams(
    const SelectionOutlineParams &params) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  // Called every frame while a selection exists — only force a re-render
  // when something actually changed. Instance transforms are re-resolved
  // from m_rasterInstances at draw time, so a gizmo drag doesn't need to
  // flow through here (the transform sync already dirties the viewport).
  const SelectionOutlineParams &cur =
      m_interactiveViewport.selectionOutlineParams;
  auto sameColor = [](const float a[4], const float b[4]) {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3];
  };
  const bool unchanged = cur.enabled == params.enabled &&
                         cur.nodeNames == params.nodeNames &&
                         cur.thicknessPx == params.thicknessPx &&
                         sameColor(cur.primaryColor, params.primaryColor) &&
                         sameColor(cur.secondaryColor, params.secondaryColor) &&
                         sameColor(cur.occludedColor, params.occludedColor);
  if (unchanged) {
    return;
  }
  m_interactiveViewport.selectionOutlineParams = params;
  m_interactiveViewport.dirty = true;
  m_currentSamples = 0;
}

namespace {
inline void selectionMatrixToGL(const Matrix4x4 &mat, float out[16]) {
  Matrix4x4 t = mat.transpose();
  int k = 0;
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      out[k++] = t.m[r][c];
    }
  }
}
} // namespace

void VulkanBackendAdapter::resolveSelectionOutlineDraws(
    const std::vector<std::string> &nodeNames,
    std::vector<SelectionOutlineDrawItem> &outDraws) {
  outDraws.clear();
  if (!m_device || nodeNames.empty())
    return;

  // One mat4 per matched (mesh, instance) pair; the per-draw byte offset
  // into selectionInstanceBuffer selects the matrix. The LAST name is the
  // primary selection (mask value 1.0), the rest are secondary (0.5).
  constexpr size_t kMaxSelectionOutlineInstances = 256;
  std::vector<float> selMats;
  for (size_t ni = 0; ni < nodeNames.size(); ++ni) {
    const std::string &selName = nodeNames[ni];
    if (selName.empty())
      continue;
    const float maskValue = (ni + 1 == nodeNames.size()) ? 1.0f : 0.5f;
    for (const auto &ri : m_rasterInstances) {
      if (ri.mask == 0)
        continue;
      const bool match =
          ri.nodeName == selName ||
          viewportMatchesNodeNameForInstance(ri.nodeName, selName) ||
          viewportMatchesNodeNameForInstance(selName, ri.nodeName);
      if (!match)
        continue;
      auto meshIt = m_rasterMeshes.find(ri.meshKey);
      if (meshIt == m_rasterMeshes.end())
        continue;
      const RasterMeshBuffer &srmb = meshIt->second;
      // Scatter pools are huge and have their own proxy logic — out of
      // scope for the outline (matches the CPU path's semantics).
      if (srmb.isScatterGroup || srmb.isScatterProxy)
        continue;
      if (!srmb.vertexBuffer.buffer || srmb.vertexCount == 0)
        continue;

      SelectionOutlineDrawItem d;
      d.mesh = &srmb;
      d.instanceByteOffset = selMats.size() * sizeof(float);
      d.maskValue = maskValue;
      outDraws.push_back(d);

      float gl[16];
      selectionMatrixToGL(ri.transform, gl);
      selMats.insert(selMats.end(), gl, gl + 16);
      if (outDraws.size() >= kMaxSelectionOutlineInstances)
        break;
    }
    if (outDraws.size() >= kMaxSelectionOutlineInstances)
      break;
  }

  if (selMats.empty()) {
    outDraws.clear();
    return;
  }
  if (!uploadSelectionOutlineMatrices(selMats)) {
    outDraws.clear();
  }
}

void VulkanBackendAdapter::recordSelectionOutlineMaskPass(
    VkCommandBuffer cmd, const std::vector<SelectionOutlineDrawItem> &draws,
    const Matrix4x4 &viewProj, int width, int height) {
  VkClearValue maskClear[2]{};
  maskClear[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
  maskClear[1].depthStencil = {1.0f, 0}; // ignored (loadOp = LOAD)

  VkRenderPassBeginInfo maskRPBI{};
  maskRPBI.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  maskRPBI.renderPass = m_interactiveViewport.selectionMaskRenderPass;
  maskRPBI.framebuffer = m_interactiveViewport.selectionMaskFramebuffer;
  maskRPBI.renderArea.offset = {0, 0};
  maskRPBI.renderArea.extent = {(uint32_t)width, (uint32_t)height};
  maskRPBI.clearValueCount = 2;
  maskRPBI.pClearValues = maskClear;
  vkCmdBeginRenderPass(cmd, &maskRPBI, VK_SUBPASS_CONTENTS_INLINE);

  VkViewport vp{};
  vp.width = (float)width;
  vp.height = (float)height;
  vp.minDepth = 0.0f;
  vp.maxDepth = 1.0f;
  vkCmdSetViewport(cmd, 0, 1, &vp);
  VkRect2D sc{};
  sc.extent = {(uint32_t)width, (uint32_t)height};
  vkCmdSetScissor(cmd, 0, 1, &sc);

  struct SelectionMaskPush {
    float viewProj[16];
    float maskValue[4];
  };
  SelectionMaskPush maskPush{};
  selectionMatrixToGL(viewProj, maskPush.viewProj);

  const VkPipeline maskPipelines[2] = {
      m_interactiveViewport.selectionMaskFullPipeline, // G: full silhouette
      m_interactiveViewport
          .selectionMaskVisiblePipeline // R: depth-tested visible
  };
  for (VkPipeline maskPipeline : maskPipelines) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, maskPipeline);
    for (const SelectionOutlineDrawItem &d : draws) {
      maskPush.maskValue[0] = d.maskValue;
      vkCmdPushConstants(cmd, m_interactiveViewport.selectionMaskPipelineLayout,
                         VK_SHADER_STAGE_VERTEX_BIT, 0,
                         sizeof(SelectionMaskPush), &maskPush);
      VkBuffer vbs[2] = {d.mesh->vertexBuffer.buffer,
                         m_interactiveViewport.selectionInstanceBuffer.buffer};
      VkDeviceSize vbOffsets[2] = {0, d.instanceByteOffset};
      vkCmdBindVertexBuffers(cmd, 0, 2, vbs, vbOffsets);
      if (d.mesh->indexBuffer.buffer && d.mesh->indexCount > 0) {
        vkCmdBindIndexBuffer(cmd, d.mesh->indexBuffer.buffer, 0,
                             VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, d.mesh->indexCount, 1, 0, 0, 0);
      } else {
        vkCmdDraw(cmd, d.mesh->vertexCount, 1, 0, 0);
      }
    }
  }
  vkCmdEndRenderPass(cmd);
}

void VulkanBackendAdapter::setRasterInstanceTransformsForNodes(
    const std::vector<std::pair<std::string, Matrix4x4>> &nodes) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  if (nodes.empty() || m_rasterInstances.empty())
    return;
  rebuildTargetedTransformIndex();

  auto applyToInstance = [&](RasterInstance &ri, const Matrix4x4 &mtx) {
    if (ri.transform == mtx)
      return;
    ri.transform = mtx;
    updateRasterInstanceWorldBBox(ri);
    auto meshIt = m_rasterMeshes.find(ri.meshKey);
    if (meshIt != m_rasterMeshes.end()) {
      // Next uploadVisibleRasterInstances re-uploads just this mesh's
      // instance buffer — the depth prepass then sees the fresh pose.
      meshIt->second.visibleInstancesDirty = true;
      RayFusion::shadowCasterDirty(&m_rasterShadowCacheDirty).markMesh(&meshIt->second);
    } else {
      markRasterShadowCacheDirty();
    }
  };

  for (const auto &node : nodes) {
    if (node.first.empty())
      continue;
    auto idxIt = m_rasterNodeIndex.find(node.first);
    if (idxIt != m_rasterNodeIndex.end()) {
      for (uint32_t i : idxIt->second) {
        if (i < m_rasterInstances.size()) {
          applyToInstance(m_rasterInstances[i], node.second);
        }
      }
      continue;
    }
    // Exact name missing from the index — fall back to the same prefix
    // matching the outline draw resolution uses.
    for (auto &ri : m_rasterInstances) {
      if (ri.nodeName == node.first ||
          viewportMatchesNodeNameForInstance(ri.nodeName, node.first) ||
          viewportMatchesNodeNameForInstance(node.first, ri.nodeName)) {
        applyToInstance(ri, node.second);
      }
    }
  }
}

bool VulkanBackendAdapter::renderSelectionOutlineMaskReadback(
    const std::vector<std::string> &nodeNames, const Vec3 &camEye,
    const Vec3 &camLookAt, const Vec3 &camUp, float camFovDeg, float camAspect,
    int fullWidth, int fullHeight, int maskWidth, int maskHeight,
    std::vector<uint8_t> &outMaskRG) {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  if (!m_device || !m_device->isInitialized() ||
      !m_device->supportsGraphicsQueue())
    return false;
  if (nodeNames.empty() || fullWidth <= 0 || fullHeight <= 0)
    return false;
  if (maskWidth <= 0 || maskHeight <= 0 || maskWidth > fullWidth ||
      maskHeight > fullHeight)
    return false;
  if (m_rasterMeshes.empty() || m_rasterInstances.empty())
    return false;

  // Same shader-dir fallback chain as the interactive render path.
  std::string shaderDir = "shaders";
  if (!std::filesystem::exists(shaderDir + "/solid.spv"))
    shaderDir = "source/shaders";
  if (!std::filesystem::exists(shaderDir + "/solid.spv"))
    shaderDir = "../shaders";
  if (!std::filesystem::exists(shaderDir + "/solid.spv")) {
    shaderDir = std::filesystem::current_path().string() + "/shaders";
  }
  // Targets stay at full size; the mask renders into the top-left
  // maskWidth x maskHeight sub-region. This keeps resource sizes stable
  // when the caller alternates between coarse (interactive) and full
  // (settled refine) masks — a resize here would destroy and recreate the
  // whole interactive viewport every transition.
  if (!ensureInteractiveViewportResources(shaderDir, fullWidth, fullHeight))
    return false;
  if (m_interactiveViewport.solidPipeline == VK_NULL_HANDLE ||
      m_interactiveViewport.pipelineLayout == VK_NULL_HANDLE ||
      m_interactiveViewport.framebuffer == VK_NULL_HANDLE ||
      m_interactiveViewport.selectionMaskFullPipeline == VK_NULL_HANDLE ||
      m_interactiveViewport.selectionMaskVisiblePipeline == VK_NULL_HANDLE ||
      m_interactiveViewport.selectionMaskFramebuffer == VK_NULL_HANDLE ||
      m_interactiveViewport.selectionMaskImage.image == VK_NULL_HANDLE ||
      !m_interactiveViewport.stagingBuffer.buffer) {
    return false;
  }

  // Camera matrices — PERSPECTIVE always: the Rendered viewport path-traces
  // in perspective even when the viewport camera is orthographic, and this
  // overlay must align with that image.
  auto makeViewMatrix = [](const Vec3 &eye, const Vec3 &center,
                           const Vec3 &up) {
    Vec3 f = (center - eye).normalize();
    Vec3 sAxis = Vec3::cross(f, up).normalize();
    if (sAxis.length() < 0.0001f)
      sAxis = Vec3(1.0f, 0.0f, 0.0f);
    Vec3 uAxis = Vec3::cross(sAxis, f);
    return Matrix4x4(sAxis.x, sAxis.y, sAxis.z, -Vec3::dot(sAxis, eye), uAxis.x,
                     uAxis.y, uAxis.z, -Vec3::dot(uAxis, eye), -f.x, -f.y, -f.z,
                     Vec3::dot(f, eye), 0.0f, 0.0f, 0.0f, 1.0f);
  };
  // Aspect comes from the caller (render-image aspect, the same convention
  // the gizmo overlay projection uses) — NOT the readback target's aspect:
  // the path-traced image is produced at render resolution and stretched
  // onto the screen, and the overlay must line up with that.
  const float aspect =
      (camAspect > 1e-4f)
          ? camAspect
          : ((fullHeight > 0) ? ((float)fullWidth / (float)fullHeight) : 1.0f);
  const float fovDeg = camFovDeg > 1.0f ? camFovDeg : 60.0f;
  const float zNear = 0.01f, zFar = 1000000.0f;
  const float f = 1.0f / std::tan(fovDeg * 0.5f * 3.14159265358979f / 180.0f);
  Matrix4x4 proj = Matrix4x4::zero();
  proj.m[0][0] = f / aspect;
  proj.m[1][1] = -f;
  proj.m[2][2] = zFar / (zNear - zFar);
  proj.m[2][3] = (zFar * zNear) / (zNear - zFar);
  proj.m[3][2] = -1.0f;
  Matrix4x4 view = makeViewMatrix(camEye, camLookAt, camUp);
  Matrix4x4 viewProj = proj * view;

  // Refresh per-mesh visible-instance buffers for THIS camera — in Rendered
  // mode the per-frame raster culling upload doesn't run. Scatter pools are
  // excluded outright: re-culling + re-uploading hundreds of thousands of
  // foliage instances per recompute caused visible stalls, scatter objects
  // are not selectable anyway, and their only contribution here would be
  // the occluded-gray tint behind foliage.
  extractFrustumPlanes(viewProj);
  for (auto &[meshKey, mesh] : m_rasterMeshes) {
    (void)meshKey;
    if (mesh.isScatterGroup || mesh.isScatterProxy)
      continue;
    uploadVisibleRasterInstances(mesh);
  }

  std::vector<SelectionOutlineDrawItem> draws;
  resolveSelectionOutlineDraws(nodeNames, draws);
  if (draws.empty())
    return false;

  VkCommandBuffer cmd = m_device->beginSingleTimeCommands();
  if (cmd == VK_NULL_HANDLE)
    return false;

  // ── Depth prepass: rasterize the whole scene into depthImage via the
  // main render pass + solid pipeline. The color result is irrelevant here
  // (Rendered mode displays the path-traced image); the raster viewport
  // fully re-renders on its next dirty frame anyway.
  {
    VkClearValue clearValues[2]{};
    clearValues[0].color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    clearValues[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = m_interactiveViewport.renderPass;
    rpbi.framebuffer = m_interactiveViewport.framebuffer;
    rpbi.renderArea.offset = {0, 0};
    rpbi.renderArea.extent = {(uint32_t)maskWidth, (uint32_t)maskHeight};
    rpbi.clearValueCount = 2;
    rpbi.pClearValues = clearValues;
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport vp{};
    vp.width = (float)maskWidth;
    vp.height = (float)maskHeight;
    vp.minDepth = 0.0f;
    vp.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &vp);
    VkRect2D sc{};
    sc.extent = {(uint32_t)maskWidth, (uint32_t)maskHeight};
    vkCmdSetScissor(cmd, 0, 1, &sc);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      m_interactiveViewport.solidPipeline);
    if (m_interactiveViewport.matcapDescSet != VK_NULL_HANDLE) {
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              m_interactiveViewport.pipelineLayout, 0, 1,
                              &m_interactiveViewport.matcapDescSet, 0, nullptr);
    }
    // Must match the layout pushed by the interactive render path.
    struct SolidPushConstants {
      float viewProj[16];
      float view[16];
      int useMatcap;
      float overrideR, overrideG, overrideB;
      float fadeCenterX, fadeCenterY, fadeCenterZ;
      float fadeStart, fadeEnd;
      float overrideA;
    };
    SolidPushConstants push{};
    selectionMatrixToGL(viewProj, push.viewProj);
    selectionMatrixToGL(view, push.view);
    vkCmdPushConstants(cmd, m_interactiveViewport.pipelineLayout,
                       VK_SHADER_STAGE_VERTEX_BIT |
                           VK_SHADER_STAGE_FRAGMENT_BIT,
                       0, sizeof(SolidPushConstants), &push);

    for (const auto &[meshKey, rmb] : m_rasterMeshes) {
      (void)meshKey;
      // Scatter pools skipped (see the culling loop above) — they don't
      // occlude the outline, but they also don't stall the recompute.
      if (rmb.isScatterGroup || rmb.isScatterProxy)
        continue;

      // ★★ Global instance buffer yolunda per-mesh instanceBuffer HIC
      //    doldurulmaz ve instanceCount 0 kalir. Bu iki kosul burada
      //    "continue" demekti, yani maske bos cikiyordu ve secim anahatti
      //    SESSIZCE kayboluyordu. Bu gecis pass'i culling istemez (kendi
      //    kamerasi var), o yuzden SIKISTIRILMAMIS global buffer'i
      //    firstInstance ile okur.
      const bool useGlobal = m_rasterUseGlobalInstBuffer &&
                             m_rasterGlobalInstBuf &&
                             m_rasterGlobalInstBuf->isReady();
      VkBuffer instBuf =
          useGlobal ? static_cast<VkBuffer>(m_rasterGlobalInstBuf->vkBuffer())
                    : rmb.instanceBuffer.buffer;
      const uint32_t instCount =
          useGlobal ? rmb.allocatedInstanceSlots : rmb.instanceCount;
      const uint32_t firstInst = useGlobal ? rmb.firstInstance : 0u;

      if (!rmb.vertexBuffer.buffer || !instBuf || rmb.vertexCount == 0 ||
          instCount == 0) {
        continue;
      }
      VkBuffer vertexBuffers[3] = {rmb.vertexBuffer.buffer,
                                   rmb.normalBuffer.buffer
                                       ? rmb.normalBuffer.buffer
                                       : rmb.vertexBuffer.buffer,
                                   instBuf};
      VkDeviceSize offsets[3] = {0, 0, 0};
      vkCmdBindVertexBuffers(cmd, 0, 3, vertexBuffers, offsets);
      if (rmb.indexBuffer.buffer && rmb.indexCount > 0) {
        vkCmdBindIndexBuffer(cmd, rmb.indexBuffer.buffer, 0,
                             VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(cmd, rmb.indexCount, instCount, 0, 0, firstInst);
      } else {
        vkCmdDraw(cmd, rmb.vertexCount, instCount, 0, firstInst);
      }
    }
    vkCmdEndRenderPass(cmd);
  }

  recordSelectionOutlineMaskPass(cmd, draws, viewProj, maskWidth, maskHeight);

  // ── Mask sub-region → staging buffer (R8G8, rows tightly packed at
  // maskWidth; the full-size RGBA8 staging buffer is always large enough).
  // The mask pass left the image in SHADER_READ_ONLY_OPTIMAL.
  {
    VkImageMemoryBarrier toSrc{};
    toSrc.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toSrc.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    toSrc.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    toSrc.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toSrc.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    toSrc.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toSrc.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toSrc.image = m_interactiveViewport.selectionMaskImage.image;
    toSrc.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    toSrc.subresourceRange.levelCount = 1;
    toSrc.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &toSrc);

    VkBufferImageCopy region{};
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = {(uint32_t)maskWidth, (uint32_t)maskHeight, 1};
    vkCmdCopyImageToBuffer(cmd, m_interactiveViewport.selectionMaskImage.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           m_interactiveViewport.stagingBuffer.buffer, 1,
                           &region);
    // No restore barrier: the next mask pass enters with initialLayout
    // UNDEFINED and the composite only samples after a fresh mask pass.
  }
  m_device->endSingleTimeCommands(cmd);

  const size_t maskBytes = (size_t)maskWidth * (size_t)maskHeight * 2;
  outMaskRG.resize(maskBytes);
  m_device->downloadBuffer(m_interactiveViewport.stagingBuffer,
                           outMaskRG.data(), maskBytes);

  // We trashed colorImage/depthImage; make sure the raster viewport fully
  // re-renders instead of trusting any cached-frame state on mode switch.
  m_interactiveViewport.dirty = true;
  return true;
}

bool VulkanBackendAdapter::hasGpuSelectionOutline() const {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  return m_interactiveViewport.selectionMaskFullPipeline != VK_NULL_HANDLE &&
         m_interactiveViewport.selectionMaskVisiblePipeline != VK_NULL_HANDLE &&
         m_interactiveViewport.selectionCompositePipeline != VK_NULL_HANDLE &&
         m_interactiveViewport.selectionMaskFramebuffer != VK_NULL_HANDLE &&
         m_interactiveViewport.selectionCompositeFramebuffer !=
             VK_NULL_HANDLE &&
         m_interactiveViewport.selectionCompositeDescSet != VK_NULL_HANDLE;
}

void VulkanBackendAdapter::clearSelectionOutline() {
  std::lock_guard<std::recursive_mutex> lock(m_mutex);
  if (!m_interactiveViewport.selectionOutlineParams.enabled &&
      m_interactiveViewport.selectionOutlineParams.nodeNames.empty()) {
    return;
  }
  m_interactiveViewport.selectionOutlineParams = SelectionOutlineParams{};
  m_interactiveViewport.dirty = true;
  m_currentSamples = 0;
}

// ===========================================================================
// REALTIME POST - alan derinligi (DoF) + goruntuleme donusumu
// ===========================================================================
// * Raster viewport iki hedefe calisir: sahne SCENE-LINEAR RGBA16F'e, arayuz
//   (izgara, gizmo, edit overlay, partikul, solid/matcap) post'tan SONRA 8-bit
//   hedefe. Bu gecis ikisinin arasindadir: HDR'yi bulanistirir, post zincirini
//   uygular ve 8-bit hedefi DOLDURUR.
//
// *** Neden ayni geciste: DoF ile tonemap AYRILAMAZ. Bokeh, parlak noktanin
//   daire olarak acilmasidir; once tonemap edip sonra bulanistirmak parlak
//   noktayi kirpar ve geriye gri leke birakir. Sirasi yanlis olan bir DoF
//   "calisir ama ucuz durur" -- kimsenin bug diye raporlamadigi turden bir
//   ariza.
bool VulkanViewportBackend::updateRasterPostDescriptors() {
  if (m_interactiveViewport.postPipeline == VK_NULL_HANDLE ||
      m_interactiveViewport.postDescSet == VK_NULL_HANDLE) {
    // Post kurulamadi (shader yok / cihaz reddetti). Bu bir HATA DEGIL:
    // cagiran taraf kaynaklarin geri kalanini kurmaya devam etmeli.
    return true;
  }
  if (!m_device)
    return false;
  VkDevice vkDevice = m_device->getDevice();

  // ** Layout'lar: HDR hedefi GENERAL'de kalir (transmission replay gecisi
  //   ayni goruntuye tekrar CIZIYOR, bkz. hdrRenderPass finalLayout).
  //   Derinlik render pass'ten DEPTH_STENCIL_ATTACHMENT_OPTIMAL cikar ve
  //   dispatch oncesi READ_ONLY'ye alinir; descriptor'daki layout OKUMA
  //   anindaki layout ile eslesmek zorundadir.
  VkDescriptorImageInfo hdrInfo{};
  hdrInfo.sampler = m_interactiveViewport.postSampler;
  hdrInfo.imageView = m_interactiveViewport.hdrColorImage.view;
  hdrInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

  VkDescriptorImageInfo depthInfo{};
  depthInfo.sampler = m_interactiveViewport.postSampler;
  depthInfo.imageView = m_interactiveViewport.depthImage.view;
  depthInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

  VkDescriptorImageInfo outInfo{};
  outInfo.imageView = m_interactiveViewport.colorImage.view;
  outInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

  // Aerial froxel atlas (GENERAL, linear sampler of its own). Without one
  // (shader missing) the HDR target stands in -- any valid sampled image
  // does, the push flag keeps the shader from reading it.
  const bool haveFroxel = m_device->hasAerialFroxel();
  VkDescriptorImageInfo froxelInfo{};
  froxelInfo.sampler = haveFroxel ? m_device->m_aerialFroxel.sampler
                                  : m_interactiveViewport.postSampler;
  froxelInfo.imageView = haveFroxel ? m_device->m_aerialFroxel.view
                                    : m_interactiveViewport.hdrColorImage.view;
  froxelInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

  VkWriteDescriptorSet writes[4]{};
  for (uint32_t i = 0; i < 4; ++i) {
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = m_interactiveViewport.postDescSet;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
  }
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[0].pImageInfo = &hdrInfo;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[1].pImageInfo = &depthInfo;
  writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  writes[2].pImageInfo = &outInfo;
  writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[3].pImageInfo = &froxelInfo;

  vkUpdateDescriptorSets(vkDevice, 4, writes, 0, nullptr);
  updateRasterPostFastDescriptor(vkDevice, m_postFast,
                                 m_interactiveViewport.postSampler,
                                 m_interactiveViewport.hdrColorImage.view);
  // Light volume. Left unwritten only if its memory could not be had: the push
  // bit then stays clear and the shader never reads the binding.
  if (VolumetricLight::global().ensureImages(*m_device)) {
    VkDescriptorImageInfo volumeInfo{VolumetricLight::global().sampler(),
                                     VolumetricLight::global().integratedView(),
                                     VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet volumeWrite = writes[3];
    volumeWrite.dstBinding = 4;
    volumeWrite.pImageInfo = &volumeInfo;
    vkUpdateDescriptorSets(vkDevice, 1, &volumeWrite, 0, nullptr);
  }
  m_interactiveViewport.postFroxelBound = haveFroxel;
  return true;
}

bool VulkanViewportBackend::recordRasterPostPass(VkCommandBuffer cmd,
                                                 uint32_t width,
                                                 uint32_t height,
                                                 const VkViewport &viewport,
                                                 const VkRect2D &scissor) {
  if (!cmd || m_interactiveViewport.postPipeline == VK_NULL_HANDLE ||
      width == 0 || height == 0) {
    return false;
  }

  RasterPostPush pc{};
  pc.width = width;
  pc.height = height;
  pc.postExposure = g_display_post.exposure;
  pc.postGamma = g_display_post.gamma;
  pc.postSaturation = g_display_post.saturation;
  pc.postColorTemperature = g_display_post.color_temperature;
  pc.postVignetteStrength = g_display_post.vignette_strength;
  pc.postToneMapping = static_cast<uint32_t>(g_display_post.tone_mapping);
  pc.postVignetteEnabled =
      static_cast<uint32_t>(g_display_post.vignette_enabled);
  pc.postCameraExposure = g_display_post.camera_exposure;

  const float fovDeg = m_camera.fov > 1.0f ? m_camera.fov : 60.0f;
  const bool dofUsable = !m_camera.orthographic && m_rasterDepthOfField &&
                         m_camera.aperture > 1e-5f &&
                         m_camera.focusDistance > 1e-4f;
  pc.focusDist = m_camera.focusDistance;
  pc.lensRadius = dofUsable ? (m_camera.aperture * 0.5f) : 0.0f;
  pc.tanHalfFovY = std::tan(fovDeg * 0.5f * 3.14159265358979f / 180.0f);
  constexpr float kNear = 0.01f, kFar = 1000000.0f;
  pc.depthA = kFar * kNear;
  pc.depthB = kNear - kFar;
  pc.depthC = kFar;
  pc.maxCoC = m_rasterDofMaxCoCPixels;
  pc.maxTaps = packRasterPostDofLimits(m_rasterDofMaxTaps, m_camera.dofNearSharpM);
  pc.aerialEnabled =
      (m_aerialFroxelActive && m_interactiveViewport.postFroxelBound &&
       !m_camera.orthographic)
          ? (VolumetricLight::global().status().drawn ? 3u : 1u)
          : 0u;
  pc.fogDistance = m_cachedWorld.nishita.fog_distance;

  const bool lensWeatherActive =
      !LowPowerGpuPolicy::instance().isCompatActive() &&
      m_device && m_device->m_lensWeatherCamera.settings.enabled;
  const bool canUseFastFrag =
      !dofUsable && pc.aerialEnabled == 0u && !lensWeatherActive &&
      !m_cloudRtRendering && m_postFast.pipeline != VK_NULL_HANDLE &&
      m_postFast.renderPass != VK_NULL_HANDLE &&
      m_interactiveViewport.framebuffer != VK_NULL_HANDLE;

  if (canUseFastFrag) {
    // Fast tonemap-only fragment path merged directly into the LDR render pass:
    // avoids compute context switch, depth layout transitions, and 4.6 MB of
    // colorImage compute-write + renderPassLoad DRAM round-trip on TBDR GPUs.
    rasterImageBarrier(cmd, m_interactiveViewport.hdrColorImage.image,
                       VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                       VK_IMAGE_LAYOUT_GENERAL,
                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT,
                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpbi.renderPass = m_postFast.renderPass;
    rpbi.framebuffer = m_interactiveViewport.framebuffer;
    rpbi.renderArea.offset = {0, 0};
    rpbi.renderArea.extent = {width, height};
    rpbi.clearValueCount = 0;
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      m_postFast.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            m_postFast.pipelineLayout, 0u, 1u,
                            &m_postFast.descSet, 0u, nullptr);
    vkCmdPushConstants(cmd, m_postFast.pipelineLayout,
                       VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(pc), &pc);
    vkCmdDraw(cmd, 3u, 1u, 0u, 0u);
    return true;
  }

  const bool needDepthRead = dofUsable || pc.aerialEnabled != 0u ||
                             lensWeatherActive || m_cloudRtRendering;
  if (needDepthRead) {
    rasterImageBarrier(
        cmd, m_interactiveViewport.depthImage.image, VK_IMAGE_ASPECT_DEPTH_BIT,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  }
  rasterImageBarrier(
      cmd, m_interactiveViewport.hdrColorImage.image, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT,
      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
          VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  rasterImageBarrier(
      cmd, m_interactiveViewport.colorImage.image, VK_IMAGE_ASPECT_COLOR_BIT,
      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
      VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
          VK_ACCESS_TRANSFER_READ_BIT,
      VK_ACCESS_SHADER_WRITE_BIT,
      VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

  recordCloudScenePass(cmd, width, height, pc.depthA, pc.depthB, pc.depthC);
  markRasterStage(cmd, RasterStage::CloudScene, m_cloudRtRendering && cloudSceneDepthAvailable());

  m_device->recordLensWeather(cmd, m_interactiveViewport.postPipelineLayout,
                              width, height);
  const VkPipeline activePostPipeline =
      (m_postPipelineFast != VK_NULL_HANDLE && !dofUsable &&
       pc.aerialEnabled == 0u && !lensWeatherActive)
          ? m_postPipelineFast
          : m_interactiveViewport.postPipeline;
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, activePostPipeline);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                          m_interactiveViewport.postPipelineLayout, 0, 1,
                          &m_interactiveViewport.postDescSet, 0, nullptr);
  vkCmdPushConstants(cmd, m_interactiveViewport.postPipelineLayout,
                     VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
  vkCmdDispatch(cmd, (width + 7u) / 8u, (height + 7u) / 8u, 1u);

  rasterImageBarrier(cmd, m_interactiveViewport.colorImage.image,
                     VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_TRANSFER_BIT);
  if (needDepthRead) {
    rasterImageBarrier(cmd, m_interactiveViewport.depthImage.image,
                       VK_IMAGE_ASPECT_DEPTH_BIT,
                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                       VK_ACCESS_SHADER_READ_BIT,
                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
  }
  return false;
}

} // namespace Backend
