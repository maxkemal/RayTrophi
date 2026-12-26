#pragma once

// ===========================================================================
// Raster viewport GPU culling + LOD split.
//
// NEDEN VAR: production instancing (global instance buffer) devreye girdiginde
// CPU frustum culling'i ve scatter proxy ayrimi TAMAMEN devre disi kaliyordu.
// `uploadVisibleRasterInstances` global yolda proxy/butce mantigina varmadan
// erken donuyor, ve `writeRasterInstanceTransformsToGlobal` mesh.instanceCount
// = TUM instance sayisi yaziyordu. Yani kamera nereye bakarsa baksin her
// instance her kare gonderiliyordu; gizli olanlar bile sifir matrisle dejenere
// ucgen olarak vertex shader'dan geciyordu.
//
// Bu modul o iki karari GPU'ya tasir ve CPU'daki kare-basi taramayi
// (worldBBox merkezleri, mesafe kareleri, nth_element + sort) tamamen kaldirir.
//
// VERI AKISI (kare basina):
//   1. counters vkCmdFillBuffer ile sifirlanir
//   2. pass 0: her mesh icin bir dispatch -- frustum testi + LOD ayrimi,
//      hayatta kalanlarin matrisi SIKISTIRILMIS cikti bolgesine kopyalanir
//   3. bariyer
//   4. pass 1: tek dispatch -- indirect draw komutlari yazilir, LOD mesafe
//      esigi guncellenir
//   5. bariyer (INDIRECT_COMMAND_READ + VERTEX_ATTRIBUTE_READ)
//   6. cizim: vkCmdDraw[Indexed]Indirect, vertex binding'i SIKISTIRILMIS
//      buffer'a bakar
//
// ★ Raster vertex shader'larinda HICBIR degisiklik gerekmez: instance matrisi
//   zaten per-instance vertex attribute olarak geliyor, biz yalnizca hangi
//   buffer'in baglandigini ve kac instance cizildigini degistiriyoruz.
//
// ★★ ANLAM DEGISIKLIGI: ucgen butcesi artik "en yakin N instance" siralamasiyla
//   degil, kareler arasi yakinsayan bir MESAFE ESIGI ile uygulanir. Ayrintili
//   gerekce `shaders/raster_cull.comp` basindaki yorumda. Bu yuzden cagiran
//   taraftaki alanin adi da `...TriangleTarget`tir, `...TriangleBudget` degil:
//   sert tavan degil, hedeftir.
// ===========================================================================

#include <cstdint>
#include "Viewport/ScatterCutData.h"
#include <memory>
#include <string>
#include <vector>

namespace VulkanRT { class VulkanDevice; }

namespace Backend {

class RasterGpuCull final {
public:
    // `raster_cull.comp` icindeki MeshParam ile BIREBIR ayni duzen (std430,
    // hepsi 4 baytlik skaler => dizi adimi 112 bayt). Buradaki bir alani degistirirsen
    // shader'daki karsiligini da degistir; static_assert yalnizca boyutu
    // korur, SIRAYI koruyamaz.
    struct MeshBinding {
        uint32_t firstInstance        = 0;  // kaynak matris/bounds tabani
        uint32_t instanceCount        = 0;  // bu mesh'in instance sayisi
        uint32_t outBase              = 0;  // sikistirilmis ciktidaki taban
        uint32_t outCapacity          = 0;  // == instanceCount
        uint32_t drawSlot             = kNoSlot;
        uint32_t proxyDrawSlot        = kNoSlot;
        uint32_t flags                = 0;  // FLAG_LOD_SPLIT | FLAG_INDEXED
        uint32_t trianglesPerInstance = 0;
        uint32_t elementCount         = 0;  // indexli ise indexCount, degilse vertexCount
        uint32_t proxyElementCount    = 0;
        uint32_t proxyFlags           = 0;  // FLAG_INDEXED
        // Proxy'nin KENDI cikti bolgesinin tabani. Tam ve proxy ayri
        // bolgelere, ikisi de onden doldurulur; iki taban da CPU'da bilinir.
        uint32_t proxyOutBase         = 0;
        // ★★★★ Bu mesh'in sahne ucgen hedefinden aldigi PAY, Q16 kesir
        //   (65536 = hedefin tamami). 0 = pay yok.
        //
        //   Neden var: shader eskiden her mesh icin `allowed` degerini
        //   g.scatterTriangleTarget'in TAMAMINA karsi cozuyordu. finalize()
        //   mesh basina kostugu icin 35 cull mesh'in her biri butun butceyi
        //   kendisinin saniyordu -- efektif tavan 35 KATI. Olculen sonuc: geri
        //   besleme orani her kare 1,5'e yapisir, mesafe esigi clamp'e kacar,
        //   1033 instance'in yalnizca 28'i proxy'ye duser. Yani butce hic
        //   uygulanmadi ve bugune kadarki her raster olcumu LOD'suz raster.
        //   bkz. docs/dev/RASTER_MICROTRIANGLE_WALL.md
        //
        //   Pay TALEBE orantili: demand = instanceCount * trianglesPerInstance.
        //   Mutlak ucgen sayisi degil KESIR tutuluyor, cunku hedefin kendisi
        //   (m_rasterScatterTriangleTarget) her kare adapte oluyor ama bu
        //   binding yalnizca layout degisince yeniden kuruluyor.
        uint32_t targetShare          = 0;

        // ★★ LOD chain (ScatterLod.h), active when kFlagScreenLod is set.
        //   Thinned LOD1/LOD2 draw slots + output regions; kNoSlot = level not
        //   built for this source (the shader then falls back to the next
        //   FINER level, never drops the instance). The proxy card is the
        //   existing proxy* fields above.
        uint32_t lod1DrawSlot         = kNoSlot;
        uint32_t lod1ElementCount     = 0;
        uint32_t lod1Flags            = 0;  // FLAG_INDEXED
        uint32_t lod1OutBase          = 0;
        uint32_t lod2DrawSlot         = kNoSlot;
        uint32_t lod2ElementCount     = 0;
        uint32_t lod2Flags            = 0;
        uint32_t lod2OutBase          = 0;
        // Thresholds: projected bounding-sphere DIAMETER in pixels of the
        // viewport height; below it the instance draws that level. 0 = off.
        float    lod1Px               = 0.0f;
        float    lod2Px               = 0.0f;
        float    proxyPx              = 0.0f;
        // Level 4: projected diameter below cullPx drops the instance from
        // main view + depth prepass (shadows unaffected). 0 = off.
        float    cullPx               = 0.0f;
        // Base index in ChunkBounds[] for 256-instance workgroup chunk culling.
        uint32_t chunkBase            = 0;
        // GPU wind group (index into setWindGroups' table); kNoSlot = no wind.
        // Grass reads its strength/speed/direction from the group EVERY frame,
        // so a wind edit no longer rebuilds (and drains) the bindings.
        uint32_t windGroup            = kNoSlot;
        uint32_t bandBase = 0;
        float bands[80]{};
        float autoHalfExtent[4]{};
    };

    // ---- hierarchical foliage wind (foliage_wind.glsl) ---------------------
    // Per-frame wind group, 3 vec4 (raster_cull.comp windGroups[]).
    struct WindGroupGPU {
        float dirX = 1.0f, dirZ = 0.0f;   // horizontal unit direction (world)
        float strength = 0.0f;            // effective bend strength (load at u = 1)
        float speed = 0.0f;               // effective sway speed
        float turbulence = 0.0f;          // gust amount (clamped to 1 on GPU)
        float waveSize = 50.0f;           // gust field scale, m
        float pad0 = 0.0f, pad1 = 0.0f;
        float trunkScale = 1.0f;          // InstanceGroup::WindSettings response scales
        float branchScale = 1.0f;
        float leafScale = 1.0f;
        float frequencyScale = 1.0f;
    };
    // Static table header word offsets (foliage_wind.glsl).
    static constexpr uint32_t kWindStaticHeaderWords = 8;
    static constexpr uint32_t kWindPlantDescWords = 8;
    static constexpr uint32_t kPlantStateVec4 = 6;
    static constexpr uint32_t kMaxWindProbe = 64;
    struct WindProbeSample {
        uint32_t plant = 0;
        float theta[2]{}, omega[2]{};
        float load = 0, phase = 0;
        float forceDir[2]{};
        float lastTime = 0;
        bool initialized = false;
        float branchScale = 0, leafScale = 0;
        float gust = 0, crossGust = 0;
    };

    static constexpr uint32_t kNoSlot       = 0xFFFFFFFFu;
    static constexpr uint32_t kSlotCount    = 2u;
    // ★★★ Ikisi AYRI olmak zorunda: butcenin uygulanmasi, proxy mesh'in var
    //   olmasina bagli DEGILDIR. Proxy yoksa butce disi instance CIZILMEZ --
    //   eski CPU davranisinin aynisi. Ikisini birlestirmek, proxy'si olmayan
    //   (ornegin flat SoA kaynakli) her scatter grubunda butceyi tamamen
    //   etkisiz birakir.
    static constexpr uint32_t kFlagLodSplit = 1u;  // butce/mesafe esigi uygulanir
    static constexpr uint32_t kFlagIndexed  = 2u;
    static constexpr uint32_t kFlagHasProxy = 4u;  // demote edilenler cizilir
    static constexpr uint32_t kFlagScreenLod = 8u; // ekran boyu LOD zinciri
    // cmds[] tek bir 5-uint kayit dizisidir; hem VkDrawIndirectCommand hem
    // VkDrawIndexedIndirectCommand bu kaydin BASINDAN itibaren okunur.
    static constexpr uint32_t kCommandStride = 20;

    // Snapshot from the previous completed use of this frame slot.
    struct MeshResult {
        float    lodDistanceSq = 0.0f;
        uint32_t fullInstances = 0;
        uint32_t proxyInstances = 0;
        uint32_t lod1Instances = 0;
        uint32_t lod2Instances = 0;
        uint32_t culledInstances = 0;
        uint32_t occludedInstances = 0;
        uint32_t regionTrianglesSkipped = 0;
        uint32_t bandTrianglesSkipped = 0;
        uint32_t bandsSkipped = 0;
    };

    RasterGpuCull();
    ~RasterGpuCull();
    RasterGpuCull(const RasterGpuCull&) = delete;
    RasterGpuCull& operator=(const RasterGpuCull&) = delete;

    // Pipeline + tum buffer'lari hazirlar. Kapasite yetiyorsa no-op.
    // false donerse cagiran ESKI CPU yoluna dusmeli ve bunu RAPORLAMALI --
    // sessizce culling'siz cizmek bu modulun duzeltmeye calistigi arizanin ta
    // kendisidir.
    // instanceCapacity: KAYNAK instance sayisi (bounds + src matris indeksleme)
    // outCapacity:      SIKISTIRILMIS cikti yuvasi sayisi. Bu ikisi ayni DEGIL:
    //                   LOD ayrimi olan her mesh icin bir de proxy bolgesi
    //                   ayrilir, yani cikti kaynaktan buyuktur.
    bool ensure(VulkanRT::VulkanDevice& device,
                const std::string& shaderDir,
                uint32_t instanceCapacity,
                uint32_t outCapacity,
                uint32_t meshCount,
                uint32_t drawSlotCount);

    bool isReady() const;

    // --- kare basina girdiler (hepsi mapped yazma, Vulkan cagrisi yok) -----

    // planes: 6 x (nx, ny, nz, d), CPU'daki m_frustumPlanes ile ayni
    // normalize edilmis konvansiyon. Near plane (indeks 4) shader'da BILEREK
    // atlanir; CPU tarafi da atliyordu.
    void setGlobals(const float planes[24],
                    const float cameraPos[3],
                    uint32_t scatterTriangleTarget,
                    float lodMinDistanceSq,
                    float lodMaxDistanceSq,
                    uint32_t meshCount,
                    // Gecis bandinin yari genisligi, esigin carpani olarak.
                    // 0 => sert anahtar. Bkz. raster_cull.comp classify().
                    float lodBandWidth,
                    // viewportHeight / (2 tan(vfov/2)): pixels per unit of
                    // size at unit distance. 0 disables the screen-size chain.
                    float lodPixelScale,
                    // Screen-size threshold jitter half-width (ScatterLod::kBandWidth).
                    float screenLodBandWidth,
                    // Optional previous-frame Hi-Z occlusion culling params.
                    bool hiZEnabled = false,
                    const float* hiZPrevViewProj16 = nullptr,
                    float hiZMip0Width = 0.0f,
                    float hiZMip0Height = 0.0f,
                    float hiZMaxMip = 0.0f,
                    const float* windParams4 = nullptr,
                    bool materialCards = true);

    void setMeshBindings(const std::vector<MeshBinding>& bindings,
                         const std::vector<const ScatterCutData*>& cuts = {});

    // Visibility feedback (raster_cull.comp hiddenLastDraws): meshes[i] != 0 when
    // every level of cull mesh i was drawn through the id buffer last frame.
    // period: redraw interval of instances that own no pixel, 0 = draw all.
    void setFeedback(const std::vector<uint8_t>& meshes, uint32_t generation, uint32_t period);
    uint32_t layoutGeneration() const;
    uint32_t feedbackFrame() const;          // stamp of the last recorded cull
    void* seenBuffer() const;                // VkBuffer, uvec2 per source instance

    // Hierarchical wind static tables (plant descriptors, src -> plant,
    // mesh -> baked records). GPU_ONLY upload; the CALLER must have drained
    // in-flight frames (the vertex stage reads this buffer through the
    // material preview set, binding 31). Plant springs restart at equilibrium.
    bool setWindStatic(const std::vector<uint32_t>& words, uint32_t plantCount);
    // Per-frame group table (host write into the active slot at flushSlot).
    void setWindGroups(const std::vector<WindGroupGPU>& groups);
    // Readback window into the plant state (IPC scatter.wind_probe); the copy
    // lands in the slot and is read when that slot comes round again.
    void setWindProbe(uint32_t firstPlant, uint32_t count);
    bool readWindProbe(std::vector<WindProbeSample>& out) const;
    uint32_t windPlantCount() const;
    // For the material preview set (bindings 30/31). They change only inside
    // setWindStatic / the first ensure(); generation counts those changes.
    void* windPlantStateBuffer() const;
    void* windStaticBuffer() const;
    uint64_t windBufferGeneration() const;

    // Instance basina dunya uzayi sinirlayici kure: (cx, cy, cz, radius).
    // ★ radius < 0 => GIZLI instance; shader onu hic gondermez. Eskiden gizli
    //   instance sifir matrisle dejenere ucgen olarak yine cizilirdi.
    // Writes into CPU shadow; call flushSlot(slot) after acquiring an idle frame slot.
    void setBounds(uint32_t firstInstance, const float* centerRadius4, uint32_t count);

    // Flushes dirty CPU shadow bounds + globals into the selected frame slot.
    void flushSlot(uint32_t slot);
    // Matrix or bounds bytes copied to mapped slots since the last sample.
    uint64_t takeUploadBytes();
    void flushAllSlots();

    // --- kayit -------------------------------------------------------------

    // srcInstanceBuffer: global instance matris buffer'i (VkBuffer). Her kare
    // ayni olmayabilir (buyume ile yeniden olusur), degistiginde descriptor
    // kendiliginden guncellenir.
    void record(void* commandBuffer, void* srcInstanceBuffer, uint32_t meshCount,
                void* previousInstanceBuffer = nullptr,
                void* hiZImageView = nullptr, void* hiZSampler = nullptr);

    // --- cizim tarafinin ihtiyaci -----------------------------------------

    void* compactedInstanceBuffer() const;   // VkBuffer
    void* compactedPreviousBuffer() const;
    struct RegionDraw {
        void* buffer = nullptr;
        uint64_t commandOffset = 0;
        uint32_t count = 0, vertices = 0, material = UINT32_MAX;
        uint32_t fallbackCount = 0;
        bool exact = false;
    };
    void requestShadowPages(uint32_t mesh);
    void noteRegionPass(uint32_t mesh, bool depthOnly);
    const RegionDraw* regionDraw(uint32_t mesh, uint32_t drawSlot) const;
    bool bandDraw(uint32_t slot, uint64_t& offset, uint32_t& count) const;
    void* commandBuffer() const;             // VkBuffer (indirect)
    static uint64_t commandOffset(uint32_t drawSlot) {
        return static_cast<uint64_t>(drawSlot) * kCommandStride;
    }

    // Only during recording, after slot acquisition and before submission.
    // False means this slot has no result for the current mesh layout yet.
    bool readMeshResult(uint32_t meshIndex, MeshResult& out) const;

    void destroy();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace Backend
