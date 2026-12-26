#pragma once

#include "Backend/VulkanBackend.h"
#include "LiveWorld/SpawnChanges.h"
#include "Viewport/RasterViewportFrameRing.h"
#include "Viewport/ParticleBillboardFrameBuffer.h"
#include "Viewport/RayFusionViewportPasses.h"
#ifdef RT_PLAYER
#include "Viewport/PlayerDepthCard.h"
#endif

namespace DNA {
class GeometryDetail;
}

namespace Backend::RasterKeep { struct State; }
namespace Backend {

class RasterRefitUploads;

// Dedicated viewport-facing backend identity for Solid/Matcap/Preview paths.
// It intentionally reuses the proven Vulkan raster implementation today so we
// can keep existing capabilities while separating viewport concerns from the
// rendered-path backend lifecycle.
class VulkanViewportBackend final : public VulkanBackendAdapter {
public:
    VulkanViewportBackend() = default;
    ~VulkanViewportBackend() override;
    bool needsViewportRender() const override;
    const char* sceneTextureOwnerScope() const override { return "VulkanViewportBackend"; }

    // Set external material buffer from the render backend for MaterialPreview mode.
    // This avoids duplicating material uploads — viewport backend borrows the buffer.
    void setExternalMaterialBuffer(VkBuffer buffer, VkDeviceSize size);

    void setInteractiveViewportSynchronousPresent(bool enabled) override;
    bool getInteractiveViewportFrameTelemetry(RasterFrameTelemetry& out) const override;
    VulkanRT::UpscaleStats rasterFsrStatus() const;

private:
#ifdef RT_PLAYER
    PlayerDepthCard m_playerDepthCard;
#endif
    bool serviceAcousticGpuRasterIdle();
    std::shared_ptr<RayFusion::ProbeOverlay> m_probeOverlay;
    void recordRayFusionProbeOverlay(VkCommandBuffer cmd, const Matrix4x4& viewProj);
    // Particle billboards (VulkanViewportParticles.cpp).
    void ensureParticleBillboardPipelines(const std::string& shaderDir);
    bool recordParticleBillboardCompaction(VkCommandBuffer cmd);
    void makeParticleBillboardCompactionVisible(VkCommandBuffer cmd);
    uint32_t recordParticleBillboards(VkCommandBuffer cmd, const float viewProjGL[16],
                                      const float viewGL[16], bool usingFrameRing,
                                      ParticleBillboardFrameBuffer* rtVertices = nullptr);
    void destroyParticleBillboardResources(bool keepPipeline);
#if defined(RT_PLAYER) && defined(_WIN32)
    std::function<void(VkCommandBuffer)> prepareDirectRtBillboards(
        uint32_t slot, uint32_t renderWidth, uint32_t renderHeight) override;
    void releaseDirectRtBillboardTargets() override;
    bool ensureDirectRtBillboardDepthPipeline(const std::string& shaderDir);
    void destroyDirectRtBillboards();
    struct DirectRtBillboards {
        VkRenderPass pass = VK_NULL_HANDLE;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        VkDescriptorSetLayout layout = VK_NULL_HANDLE;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        VkDescriptorSet firstHit = VK_NULL_HANDLE;
        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
        VkPipeline depthPipeline = VK_NULL_HANDLE;
        VulkanRT::ImageHandle depth;
        ParticleBillboardFrameBuffer vertices[VulkanRT::VulkanDevice::kFrameSlotCount];
        uint32_t renderWidth = 0, renderHeight = 0;
        std::chrono::steady_clock::time_point retryAfter{};
    } m_rtBillboards;
#endif
    struct RetiredSpawns {
        VkFence fence = VK_NULL_HANDLE;
        std::vector<RasterMeshBuffer> meshes;
    };
    std::vector<RetiredSpawns> m_retiredSpawns;
    void collectRetiredSpawns(bool finish);
    void retireSpawnMeshes(const std::vector<std::string>& keys);
    ParticleBillboardFrameBuffer m_syncBillboardVertices;
    std::unique_ptr<RasterViewportFrameRing> m_rasterFrameRing;
    // A failed ring uses synchronous presentation only for a bounded recovery
    // window. A transient queue/fence collision must not penalize the session
    // forever; repeated failures back off to avoid create/destroy every frame.
    bool m_rasterFrameRingUnavailable = false;
    std::uint64_t m_rasterFrameSequence = 0;
    std::uint64_t m_rasterFrameRingRetryFrame = 0;
    std::uint32_t m_rasterFrameRingFailureCount = 0;
    bool m_hasRasterPresentedFrame = false;
    // Device-lost tek satir raporlanir; kurtarma Main'in backend_changed
    // yolunda. Bkz. renderInteractiveViewportImpl'deki VK_ERROR_DEVICE_LOST dali.
    bool m_loggedRasterDeviceLost = false;
    // ★ Doku kusagi tripwire'i oturumda BIR KEZ raporlanir; her karede basmak
    //   arizayi degil yeniden deneme dongusunu gosterirdi (ayni hatayi
    //   device-lost yolunda bir kez yedik).
    bool m_loggedStaleMaterialPreviewDescSet = false;
    // Log bir kez yazilir ama SAYAC her olayda artar: tekrar eden bir purge ile
    // tek seferlik bir yarisi ancak bu sayi ayirt eder.
    std::uint64_t m_staleMaterialPreviewDescSetEvents = 0;
    // Instances in the last recorded sphere-impostor draw (0 = not drawn).
    std::uint64_t m_sphereImpostorsDrawn = 0;
    bool m_rasterSynchronousPresent = false;
    RasterFrameTelemetry m_rasterTelemetry;
    VkBuffer m_externalMaterialBuffer = VK_NULL_HANDLE;
    VkDeviceSize m_externalMaterialBufferSize = 0;
    uint32_t m_externalMaterialCount = 0;

    // ── Material preview scene-feature specialization (O3 / O3c) ────────────
    // material_preview_frag carries spec constants (ids 0..7, default true).
    // The main + covered pipelines are created with only the features the scene
    // can reach, and rebuilt when a new one appears.
    // Implementation: Viewport/MaterialPreviewCoverage.cpp.
public:
    static constexpr uint32_t kMpSpecTerrain       = 1u << 0;
    static constexpr uint32_t kMpSpecGraph         = 1u << 1;
    static constexpr uint32_t kMpSpecWeather       = 1u << 2;
    static constexpr uint32_t kMpSpecGlass         = 1u << 3;
    static constexpr uint32_t kMpSpecExtLobes      = 1u << 4;
    static constexpr uint32_t kMpSpecAltLighting   = 1u << 5;
    static constexpr uint32_t kMpSpecFallbackSky   = 1u << 6;
    static constexpr uint32_t kMpSpecRayFusionGi   = 1u << 7;
    static constexpr uint32_t kMpSpecOptTex        = 1u << 8;
    static constexpr uint32_t kMpSpecClearcoat     = 1u << 9;
    static constexpr uint32_t kMpSpecPaintCanvas   = 1u << 10;
    static constexpr uint32_t kMpSpecClearcoatIrid = 1u << 11;
    static constexpr uint32_t kMpSpecThinDiffuse   = 1u << 12;
    static constexpr uint32_t kMpSpecAll           = kMpSpecTerrain | kMpSpecGraph | kMpSpecWeather |
                                                     kMpSpecGlass | kMpSpecExtLobes |
                                                     kMpSpecAltLighting | kMpSpecFallbackSky |
                                                     kMpSpecRayFusionGi | kMpSpecOptTex |
                                                     kMpSpecClearcoat | kMpSpecPaintCanvas |
                                                     kMpSpecClearcoatIrid | kMpSpecThinDiffuse;
    static constexpr uint32_t kMpSpecCount         = 15; // 0..9 bool, 10 uint texPages, 11..12 bool, 13 uint profile, 14 thin diffuse
    struct MaterialPreviewSpecStorage {
        VkSpecializationMapEntry entries[kMpSpecCount]{};
        uint32_t values[kMpSpecCount]{};
        VkSpecializationInfo info{};
    };
    static void fillMaterialPreviewSpec(uint32_t mask, MaterialPreviewSpecStorage& out,
                                        uint32_t texPages = 32u);
private:
    struct MaterialPreviewSpecRecipe;
    std::shared_ptr<MaterialPreviewSpecRecipe> m_mpSpecRecipe;
    // Single-pass drawing of covered meshes (Viewport/VisibilityRaster.cpp).
    struct VisibilityRasterResources;
    std::shared_ptr<VisibilityRasterResources> m_visibility;
    bool ensureVisibilityRaster(const std::string& shaderDir, uint32_t width, uint32_t height,
                                std::string& reason);
    void destroyVisibilityRaster(bool targetsOnly);
    void prepareVisibilityRaster(const std::string& shaderDir, const Matrix4x4& viewProjUnjittered,
                                 uint32_t width, uint32_t height, uint32_t slot, bool usingFrameRing,
                                 bool eligible, uint64_t& terrainTriangles);
    bool visibilityOwns(const RasterMeshBuffer& mesh) const;
    bool visibilityActive() const;
    void applyVisibilityFeedback();
    void recordVisibilityIds(VkCommandBuffer cmd, const RayFusionDrawPush& base);
    void recordVisibilityShading(VkCommandBuffer cmd, const RayFusionDrawPush& base);
    VkPipeline m_mpGlassOpaquePipeline = VK_NULL_HANDLE;
    VkPipeline m_snowColor = VK_NULL_HANDLE;
    VkPipeline m_snowDepth = VK_NULL_HANDLE;
    VkPipeline m_mpGlassTransmissionPipeline = VK_NULL_HANDLE;
    VkRenderPass m_mpGlassTransmissionRenderPass = VK_NULL_HANDLE;
    uint32_t m_mpGlassMask = 0;
    uint32_t m_mpGlassTexPages = 0;
    uint32_t m_mpSpecMask = kMpSpecAll;      // what the live pipelines were built with
    uint32_t m_mpSpecTexPages = 32u;         // active material texture array pages (1..32)
    uint32_t m_mpSpecShrinkFrames = 0;       // debounce before dropping a feature
    uint32_t m_mpSpecRebuilds = 0;
    bool m_mpSpecFailed = false;
    VkPipeline m_postPipelineFast = VK_NULL_HANDLE;
    VkRenderPass m_hdrRenderPassNoMotion = VK_NULL_HANDLE;
    RasterPostFastResources m_postFast{};
    uint32_t materialPreviewSceneFeatureMask() const;
    uint32_t materialPreviewActiveTexPages() const;
    void captureMaterialPreviewSpecRecipe(const VkGraphicsPipelineCreateInfo& info,
                                          const std::string& shaderDir, uint32_t mask,
                                          uint32_t texPages = 32u);
    void ensureMaterialPreviewGlassPipelines();
    void destroyMaterialPreviewGlassPipelines();
    void serviceMaterialPreviewFeatureSpec();
protected:
    RasterAppliedState sampleRasterAppliedState() const override;
public:

    void renderProgressive(void* outSurface, void* outWindow, void* outRenderer,
                           int width, int height, void* outFramebuffer, void* outTexture) override;

    void setInteractiveViewportMatcap(int64_t textureID) override;
    void setInteractiveViewportMatcapPreset(int preset) override;
    void setInteractiveViewportMatcapImpl(int64_t textureID) override;
    void setInteractiveViewportMatcapPresetImpl(int preset) override;

    void uploadTerrainLayerMaterials(const std::vector<TerrainLayerData>& layers) override;

    bool updateRasterMeshFromTriangles(
        const std::string& nodeName,
        const std::vector<std::shared_ptr<Triangle>>& triangles) override;

    bool patchRasterMeshTriangles(
        const std::string& nodeName,
        const std::vector<size_t>& dirtyIndices,
        const std::vector<std::pair<int, std::shared_ptr<Triangle>>>& meshEntries) override;

    void buildRasterGeometry(const std::vector<std::shared_ptr<Hittable>>& objects) override;
    // Shows born objects and hides removed ones without building the raster scene again.
    // False: the raster copy is unusable now and must be built in full.
    bool applyRasterSpawns(const LiveWorld::SpawnChanges::Batch& batch);
    void syncRasterInstanceTransforms(const std::vector<std::shared_ptr<Hittable>>& objects) override;
    void syncRasterSkinnedVertices(const std::vector<std::shared_ptr<Hittable>>& objects,
                                   const std::vector<Matrix4x4>& boneMatrices) override;
    bool updateRasterMeshFromMeshSoA(const std::string& nodeName, const TriangleMesh* mesh,
                                     const std::vector<uint32_t>* dirtyVertices = nullptr) override;
    bool refitRasterMeshSoA(const std::string &nodeName, const TriangleMesh *mesh,
                            const std::vector<uint32_t> *dirtyVertices, RasterRefitUploads *uploads);
    bool uploadFlatRasterMesh(RasterMeshBuffer &rmb, const DNA::GeometryDetail &geometry,
                              const Matrix4x4 &transform, AABB &box);
    bool flatRasterMeshMatches(const RasterMeshBuffer &rmb, const DNA::GeometryDetail &geometry) const;
    // Counts hinted refits so every Nth one re-runs the full diff as an audit.
    uint64_t m_soaRefitHintedCalls = 0;
protected:
    bool ensureInteractiveViewportResourcesImpl(const std::string& shaderDir, int width, int height) override;
    void destroyInteractiveViewportResourcesImpl(bool keepPipeline = false) override;
    void renderInteractiveViewportImpl(void* outSurface, int width, int height,
                                       void* outFramebuffer, void* outTexture) override;
    void drainInteractiveViewportInFlight(const char* reason = "unspecified") override;

    // ── Realtime post (alan derinligi + goruntuleme donusumu) ───────────────
    // ★★★ Bu iki fonksiyon TEK bir seyin iki yarisidir: kaynak (descriptor) ve
    //   kayit (dispatch). Ayri tutuluyorlar cunku descriptor'lar YENIDEN
    //   BOYUTLANDIRMADA, dispatch ise HER KAREDE kosar.
    bool updateRasterPostDescriptors();
    bool recordRasterPostPass(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                              const VkViewport& viewport, const VkRect2D& scissor);

    // ── TAA (raster_taa.comp) ───────────────────────────────────────────────
    // Ayni ikilik: kaynak kurulumu yeniden boyutlandirmada, kayit her karede.
    // `ensure` pipeline'i bir kez kurar; basarisizlik OLUMCUL DEGIL -- TAA
    // kapanir ve viewport eskisi gibi (jittersiz, gecmissiz) cizer.
    bool ensureRasterTaaResources(uint32_t width, uint32_t height);
    void destroyRasterTaaResources(bool keepPipeline);
    // `blend` ve gecerlilik cagiranda hesaplanir; bu fonksiyon yalnizca kaydeder.
    void recordRasterTaaPass(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                             const Matrix4x4& invViewProjUnjittered);
    void rasterHistoryReprojection(float out[16]) const;
    bool rasterHdrPassAvailable() const;
    const char* rasterFsrEligibilityReason() const;
    void syncRasterTemporalSettings();
    void releaseRasterTargets(bool keepPipeline, bool preserveScene);
    bool prepareRasterFsr(const std::string& shaderDir, float jitter[2]);
    bool recordRasterFsr(VkCommandBuffer cmd, bool frameRing, const float jitter[2]);
    void destroyRasterFsr();
    bool rasterTaaPending() const override;
    void advanceRasterTemporalCamera(const Matrix4x4& viewProjection);
    void invalidateRasterFsrHistory();
    VulkanRT::VulkanFsrUpscaler m_rasterFsr;
    struct RasterFsrInputs;
    std::shared_ptr<RasterFsrInputs> m_rasterFsrInputs;
    std::string m_rasterFsrInputFailure;
    uint32_t m_rasterFsrSamples = 0;
    uint64_t m_rasterFsrGeometryGeneration = 0;
    bool m_rasterPreviousClipStored = false;
    // Water wrote the motion and reactive targets this frame (W2b).
    bool m_waterTemporalWritten = false;
    bool m_faunaMotionActive = false;

    std::shared_ptr<struct RasterSkinningBatchState> m_rasterSkinningBatch;
    // What the next full raster build needs to keep unchanged meshes (RasterMeshKeep.h).
    std::shared_ptr<RasterKeep::State> m_rasterKeep;

    // Scatter group state the raster rows were last compared against, so an actor
    // moving every frame does not re-derive the matrix of every plant.
    struct ScatterSyncState {
        uint64_t transformRevision = 0;
        size_t instanceCount = 0;
        uint8_t shadowPolicy = 0;
        bool wind = false;
        bool operator==(const ScatterSyncState&) const = default;
    };
    std::unordered_map<int, ScatterSyncState> m_rasterScatterSynced;
    const void* m_rasterScatterSyncedRows = nullptr; // a rebuild moves the rows
    size_t m_rasterScatterSyncedRowCount = 0;
    // Neighbouring raster rows of one scatter group (group -1: every other row).
    // A sync visits whole runs, so the rows of a still forest are never touched.
    struct RasterRowRun {
        size_t begin = 0;
        size_t end = 0;
        int group = -1;
        uint32_t firstSlot = 0; // scatterInstanceIndex of the first and last row:
        uint32_t lastSlot = 0;  // a rewritten row list does not match them
    };
    std::vector<RasterRowRun> m_rasterRowRuns;
};

} // namespace Backend
