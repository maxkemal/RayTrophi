# Meshlet / Küme DAG + Dinamik Streaming Mimarisi (PC/Konsol Birincil)

> **Durum:** AKTİF — 2026-12-14 · **Faz 1 (Hi-Z), Faz 2A (SpatialChunkIndex + ResidencyManager), Faz 2B (GPU 256-inst Chunk Culling), Faz 2C (GPU Compute Bitki Rüzgârı), Faz 3A (MeshletBuilder 64v/124t DAG + `.rtmlt`), Faz 3B (128 MB Sabit VRAM Mega-Buffer + `meshlet_cull.comp` + canlı `vkCmdDrawIndexedIndirectCount` MDI) ve Faz 4A (Doku Mip Streaming + Impact Paint LRU Havuzu + asenkron `updateTexture2DRegion` + `paint_wet.8` pre-warm) TAMAMI CANLI PASS.**
> **Son doğrulama (`meshlet_n3b_live_n4a`, Player RoadValley 720p):** 13/13 statik opak mesh (16.461 meshlet, 35,18 MB VRAM) eski döngüden atlanıp (`legacy_meshes_skipped=13`, `draw_calls: 375 → 363`) tek `vkCmdDrawIndexedIndirectCount` ile çizildi (`visible=4832`, `lod0=4750`, `lod1=82`, `frustum=5776`, `cone=30`, `hiz=60`, `lod_skipped=5763`); görsel A/B sıfır geometri/konum hatası (`MAE=6,00/255`, yağmur/rüzgâr gürültü tabanı). Doku Mip Streaming (`3190,75 → 253,83 MB`, `316` doku 64×64 taban mip) ve Impact Paint LRU Havuzu (`37/40`, `device_copy`, 0 rebuild/stall) PASS.
> **Sıradaki (isteğe bağlı ileri aşamalar):** Faz 4A tam GPU mip yükleme/tahliye hattı veya Faz 4B (Visibility Buffer — 64-bit `(clusterId, triId)`).
> **Hedef:** Milyonlarca/milyarlarca instance ve dev statik mesh'leri sabit RAM/VRAM ve sabit GPU üçgen bütçesinde çizmek; açılan GPU bütçesini RayFusion (Lumen kalitesi) aydınlatma ve yansımalarına yatırmak.
> **Platform politikası:** PC/Konsol tam mimari birincildir. Android paketlemede (`Build-PlayerApk.ps1`) bütçe/özellik profili (`vram_budget_mb`, `streaming_tier`, klasik LOD yedeği) seçilebilir.

---

## 0. Temel Tasarım İlkeleri

1. **İki Katmanlı Yerleşiklik (Residency) + Akış (Streaming):**
   - **Kaba yerleşiklik (360° halka + hareket yönü):** Frustum veya duvar arkasına BAĞLI DEĞİLDİR. Kamera etrafındaki yakın halka her zaman kaba LOD/HLOD + fizik collider + 64×64 taban doku mip'i ile bellekte hazırdır (180° hızlı dönüşte sıfır pop-in, doğru gölge/RayFusion yansıma/fizik).
   - **İnce detay akışı (LOD0 meshlet sayfaları + 2K/4K doku mip'leri):** Frustum + Hi-Z görünürlüğü + ekran hatasına göre önceliklendirilir. Kamera veya duvar arkasındaki nesnelerin yüksek detay sayfaları yüklenmez; VRAM bütçesi dolduğunda LRU ile ilk bunlar tahliye edilir.
2. **Sıfır-Parse İkili Akış:** Geometri, meshlet DAG, scatter chunk ve doku mip verileri hizalanmış ikili sidecar paketlerde (`.rtlod`, `.rtchunk`, `.rtmlt`) tutulur; proje açılışı yalnız hafif manifest + uzaysal indeks okur (hedef: 1–2 sn).
3. **Derleme Disiplini:** Ortak başlık değişiklikleri tek bir tam/artımlı derleme partisinde toplanır; yeni sistemler odaklanmış `.h/.cpp` modüllerinde yaşar (`>2000` satırlık dosyalara yalnız minimal kanca).
4. **Tam Yüzey Kuralı:** Her faz kendi IPC, Python, Player politikası (gerekliyse), UI ve telemetri sayaçlarıyla birlikte teslim edilir.
5. **Baskı-Odaklı Tahliye (Headroom / Watermark Politikası):** RAM ve VRAM bütçesi müsaitken (kullanım `< %100` üst eşik) kamera uzaklaştı diye hücre/meshlet/doku sayfaları **ASLA** silinmez; sıcak önbellek olarak bellekte tutulur (sıfır gereksiz disk okuması / PCIe yeniden yüklemesi). Yalnız bütçe üst eşiği aşıldığında histerezisli LRU (`%100 → %80` alt eşik) önce halka dışı uzak hücreleri boşaltır (`ResidencyManager.cpp` güncellendi).
6. **İlk Ateş / Yüzey Boyama Takılmasızlığı (Impact Paint Pool):**
   - *Kod doğrulaması (2026-12-14):* Player'da aynı-cihaz `impact_paint` yüzeyleri sahne yüklemesinde (`design_apply` → `WetPaintGpu::addSurface`) önceden açılır ve ilk atışta yalnız kirli `32×32` karo bloğu asenkron `copyDeviceBufferToTexture` ile kopyalanır (ilk atışta `vkDeviceWaitIdle` yok). Ancak üç gerçek dar boğaz doğrulandı:
     1. **Yükleme anında hevesli tahsis + `kMaxSurfaces = 40` sınırı:** Her hedef yüzey açılışta 4 sıkıştırılmamış `RGBA8` doku + compute atlas ayırıyor (`uploadMaterials` + `compactMaterialTexturesLocked` → çoklu `vkDeviceWaitIdle`). Büyük dünyada yüzlerce vurulabilir yüzeyde ne hevesli tahsis ne de ilk vuruşta `uploadMaterials()` sürdürülebilir.
     2. **Çapraz-cihaz / Host geri dönüş yolu (`VulkanBackend.cpp:15324` `updateTexture2DRegion`):** Her kirli kanal dokusu için ana iş parçacığında senkron `m_device->waitIdle()` çağırıyor (4 kanallı malzemede atış başına 4 GPU duraksaması).
     3. **Hazırlıksız `MeshPaintAdapter` ilk fırça/darbe:** `uploadMaterials()` + `compactMaterialTexturesLocked()` ile `2× vkDeviceWaitIdle` + tam doku paketleme + descriptor yeniden yazımı tetikliyor; ayrıca `paint_wet.8` (`kModeSeedHeight`) ön-ısıtma listesinde (`kPrewarmKernels`) eksik.
   - *Plan hedefi (Faz 4A ile birlikte):* Önceden bağlı sabit VRAM **Impact Paint Sayfa Havuzu** (ilk vuruşta O(1) sayfa alımı veya LRU geri dönüşümü — 0 `vkDeviceWaitIdle`, 0 descriptor rebuild, 0 `compactMaterialTexturesLocked`) + `updateTexture2DRegion` asenkron staging geçişi + `paint_wet.8` pre-warm.

---

## 1. Faz Planı

### Faz 1 — Hi-Z Occlusion Culling (`N1`) — **ŞU AN AKTİF (Antigravity)**
- **Amaç:** `raster_cull.comp`'un yalnız 6 frustum düzlemine değil, önceki karenin derinlik tamponundan üretilen Hi-Z piramidine bakarak tepe, bina, duvar ve ön ağaçların arkasındaki görünmez instance/nesneleri GPU'da elemesi.
- **Bileşenler:**
  - `Viewport/RasterHiZPyramid.{h,cpp}` + `shaders/hiz_build.comp`: `depthImage`'dan compute ile mip zinciri (standard-Z için `max` indirgeme, pot-2 üst/alt yuvarlama, güvenli konservatif örneklem).
  - `raster_cull.comp` + `RasterGpuCull.{h,cpp}`: `prevViewProj` ile dünya küresinin ekran-uzayı AABB izdüşümü, konservatif mip seviyesi seçimi, `sphereNearZ > hiZMaxZ` ise `C_OCCLUDED` sayacı + eleme.
  - `viewport.frame_telemetry`: `occluded_instances`, `hiz_occlusion_enabled`.
  - IPC/Python/Player: `viewport.hiz_occlusion` / `viewport.set_hiz_occlusion` (anında A/B testi için).
- **Kabul:** RoadValley + kapalı/bina arkası açıda `occluded_instances > 0`, `depth_prepass` + `main_pass` düşüşü, kamera dönüşünde yanlış eleme/titreme yok (konservatif küre + 1-kare reprojection + yakın-düzlem koruması).

### Faz 2 — Uzaysal Chunk + Dinamik Residency/Streaming + GPU Vertex Rüzgârı (`N2`) — **PARALEL İŞE UYGUN**
- **2A — `Core/ResidencyManager.{h,cpp}` + Uzaysal Chunk İndeksi (`.rtchunk`):**
  - Dünya 64×64 m uzaysal hücrelere bölünür; proje açılışında yalnız hücre manifest'i + kaba HLOD okunur.
  - Sabit RAM/VRAM bütçesi (`vram_budget_mb`, `ram_budget_mb`), arka plan async I/O + Vulkan transfer yüklemesi, 360° yakın halka residency + LRU eviction.
  - IPC/Python: `streaming.status`, `streaming.configure` (bütçe, yarıçap, öncelik).
- **2B — GPU Hiyerarşik Chunk Culling:**
  - Scatter grupları 64–256 instance'lık uzaysal chunk'lara bölünür. `raster_cull.comp` önce chunk AABB'lerini frustum+Hi-Z ile eler, yalnız geçen chunk'ların instance'larını genişletir (milyonlarca instance'ta O(görünür)).
- **2C — GPU Vertex-Shader Bitki Rüzgârı:**
  - `FoliageWindSystem`'in her kare 17k+ matris CPU yazımı kaldırılır; rüzgâr fazı + genlik vertex shader'da dünya konumundan hesaplanır (`advance_ms` CPU darboğazı kapanır).

### Faz 3 — Meshlet (64–128 üçgen) DAG + Sayfalı Mega-Buffer + MDI (`N3`) — **PARALEL ÖN-HAZIRLIĞA UYGUN**
- **3A — Offline/Cached Meshlet & Küme DAG Üretici (`Viewport/MeshletBuilder.{h,cpp}`, `.rtmlt`):**
  - Mevcut `ScatterLodSimplifier` (QEM) çekirdeği üstüne: her mesh'i 64–128 üçgenlik kümelere bölme, komşu kümeleri 2–4'lü gruplayıp QEM ile yarıya indirme ve üst seviye küme DAG'ı kurma (kilitli küme sınırları → sıfır çatlak).
- **3B — Sabit VRAM Mega-Buffer Sayfa Havuzu + GPU Feedback + MDI:**
  - Tüm statik/scatter kümeleri tek global vertex/index havuzunda; 64–128 KB sayfa streaming + `vkCmdDrawIndexedIndirectCount` ile tüm sahne 2–4 draw call'da.

### Faz 4 — Doku Mip Streaming (`N2b`), Impact Paint Havuzu & Visibility Buffer (`N4`)
- **4A — Doku Mip Streaming + Sabit VRAM Impact Paint Havuzu:**
  - `TexturePages` açılışta yalnız 64×64 taban mip'i yükler (1.528 MB → ~10 MB açılış VRAM'i); görünen yüzeylerin yüksek mip'leri sabit VRAM havuzunda baskı-odaklı (watermark) LRU ile dinamik akıtılır.
  - `WetPaintGpu` / `impact_paint` için önceden bağlı sabit VRAM sayfa havuzu (ilk atışta 0 `vkDeviceWaitIdle` / 0 `compactMaterialTexturesLocked`), `updateTexture2DRegion` senkron `waitIdle` kaldırımı ve `paint_wet.8` pre-warm.
- **4B — Visibility Buffer (İsteğe Bağlı):** 64-bit `(clusterId, triId)` yazımı + ekran-uzayı tek materyal gölgelendirme geçişi (overdraw = 0).

---

## 2. Ajan İş Bölümü (Çakışmasız Paralel Hatlar)

| Hat | Sorumlu Dosya Alanı | Faz 1 ile Çakışma |
|---|---|---|
| **Hat 1 — Hi-Z Occlusion (`N1`)** | `RasterHiZPyramid.*`, `hiz_build.comp`, `raster_cull.comp`, `RasterGpuCull.*`, `VulkanViewportBackend.cpp` | **Antigravity aktif** |
| **Hat 2 — Meshlet & Küme DAG Üretici (`N3a`)** | Yeni `Viewport/MeshletBuilder.{h,cpp}`, `Viewport/MeshletCache.{h,cpp}`, çevrimdışı testler | **SIFIR çakışma** (saf CPU + `.rtmlt`, Vulkan/UI dokunmaz) |
| **Hat 3 — Residency & Uzaysal Chunk İndeksi (`N2a`)** | Yeni `Core/ResidencyManager.{h,cpp}`, `Scene/SpatialChunkIndex.{h,cpp}` | **SIFIR çakışma** (yeni çekirdek modüller) |
| **Hat 4 — Doku Mip Streaming Analizi/Tasarımı (`N4a`)** | `SceneTextureManager` / `TexturePages` | **SIFIR çakışma** |
