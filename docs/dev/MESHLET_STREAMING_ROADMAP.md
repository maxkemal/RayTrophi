# Meshlet / Küme DAG + Dinamik Streaming Mimarisi (PC/Konsol Birincil)

> **Durum:** TAMAMLANDI (Faz 1 → Faz 4B) — 2026-12-14 · **Faz 1 (Hi-Z), Faz 2A (SpatialChunkIndex + ResidencyManager), Faz 2B (GPU 256-inst Chunk Culling), Faz 2C (GPU Compute Bitki Rüzgârı), Faz 3A (MeshletBuilder 64v/124t DAG + `.rtmlt`), Faz 3B (128 MB Sabit VRAM Mega-Buffer + `meshlet_cull.comp` + canlı `vkCmdDrawIndexedIndirectCount` MDI), Faz 4A (Doku Mip Streaming + Impact Paint LRU Havuzu + asenkron `updateTexture2DRegion` + `paint_wet.8` pre-warm) ve Faz 4B (64-bit `(meshletId, triId)` Visibility Buffer + sıfır-overdraw ekran-uzayı resolve) TAMAMI CANLI PASS.**
> **Faz 4B canlı doğrulama (`meshlet_n4b_visbuf`, Player RoadValley 720p):** 13/13 statik opak mesh (**16.461 meshlet**, 35,18 MB VRAM) üzerinde `off`, `shaded`, `meshlets`, `triangles`, `lod` modları görsel ve sayısal PASS (`pixels_shaded = 373.723–375.450`, ekran kapsama `%40,6–40,7`, `main_pass: 6,287 → 4,134 ms` −%34, `sum_gpu_ms: 18,938 → 16,737 ms`, geçersiz mod reddi PASS, ağaç/çim/silah önünde kusursuz derinlik oklüzyonu).
> **Durum (19 Aralık 2026)** — [Faz 5–10 uygulama planı ve RoadValley sonuçları](#rt-plan). Faz 5–6 ilk Player ölçümü tamamlandı. Sırada görünür yerel ışıklar, TLAS yenileme maliyeti ve yoğun stres sahnesi var. Faz 7–10 plan aşamasında.
> **Hedef** — Büyük statik mesh ve yoğun instance sahnelerinde RAM, VRAM ve kare süresini bütçe içinde tutarak RayFusion gölge, dolaylı aydınlatma, yansıma ve tam RT için ortak geometri sağlamak.
> **Platform politikası:** PC/Konsol tam mimari birincildir. Android paketlemede (`Build-PlayerApk.ps1`) bütçe/özellik profili (`vram_budget_mb`, `streaming_tier`, klasik LOD yedeği) seçilebilir.

---

## 0. Temel Tasarım İlkeleri

1. **İki Katmanlı Yerleşiklik (Residency) + Akış (Streaming):**
   - **Kaba yerleşiklik (360° halka + hareket yönü):** Frustum veya duvar arkasına BAĞLI DEĞİLDİR. Kamera etrafındaki yakın halka her zaman kaba LOD/HLOD + fizik collider + 64×64 taban doku mip'i ile bellekte hazırdır (180° hızlı dönüşte sıfır pop-in, doğru gölge/RayFusion yansıma/fizik).
   - **İnce detay akışı** — Raster için frustum, Hi-Z ve ekran hatası öncelik verir. RT için ekran dışındaki gölge ve yansıma kaynakları da ayrıntı isteyebilir. Tahliyede tüm tüketicilerin kullanım süresi hesaba katılır.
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

### Faz 1 — Hi-Z Occlusion Culling (`N1`)
- **Amaç:** `raster_cull.comp`'un yalnız 6 frustum düzlemine değil, önceki karenin derinlik tamponundan üretilen Hi-Z piramidine bakarak tepe, bina, duvar ve ön ağaçların arkasındaki görünmez instance/nesneleri GPU'da elemesi.
- **Bileşenler:**
  - `Viewport/RasterHiZPyramid.{h,cpp}` + `shaders/hiz_build.comp`: `depthImage`'dan compute ile mip zinciri (standard-Z için `max` indirgeme, pot-2 üst/alt yuvarlama, güvenli konservatif örneklem).
  - `raster_cull.comp` + `RasterGpuCull.{h,cpp}`: `prevViewProj` ile dünya küresinin ekran-uzayı AABB izdüşümü, konservatif mip seviyesi seçimi, `sphereNearZ > hiZMaxZ` ise `C_OCCLUDED` sayacı + eleme.
  - `viewport.frame_telemetry`: `occluded_instances`, `hiz_occlusion_enabled`.
  - IPC/Python/Player: `viewport.hiz_occlusion` / `viewport.set_hiz_occlusion` (anında A/B testi için).
- **Kabul:** RoadValley + kapalı/bina arkası açıda `occluded_instances > 0`, `depth_prepass` + `main_pass` düşüşü, kamera dönüşünde yanlış eleme/titreme yok (konservatif küre + 1-kare reprojection + yakın-düzlem koruması).

### Faz 2 — Uzaysal Chunk + Dinamik Residency/Streaming + GPU Vertex Rüzgârı (`N2`)
- **2A — `Core/ResidencyManager.{h,cpp}` + Uzaysal Chunk İndeksi (`.rtchunk`):**
  - Dünya 64×64 m uzaysal hücrelere bölünür; proje açılışında yalnız hücre manifest'i + kaba HLOD okunur.
  - Sabit RAM/VRAM bütçesi (`vram_budget_mb`, `ram_budget_mb`), arka plan async I/O + Vulkan transfer yüklemesi, 360° yakın halka residency + LRU eviction.
  - IPC/Python: `streaming.status`, `streaming.configure` (bütçe, yarıçap, öncelik).
- **2B — GPU Hiyerarşik Chunk Culling:**
  - Scatter grupları 64–256 instance'lık uzaysal chunk'lara bölünür. `raster_cull.comp` önce chunk AABB'lerini frustum+Hi-Z ile eler, yalnız geçen chunk'ların instance'larını genişletir (milyonlarca instance'ta O(görünür)).
- **2C — GPU Vertex-Shader Bitki Rüzgârı:**
  - `FoliageWindSystem`'in her kare 17k+ matris CPU yazımı kaldırılır; rüzgâr fazı + genlik vertex shader'da dünya konumundan hesaplanır (`advance_ms` CPU darboğazı kapanır).

### Faz 3 — Meshlet (64–128 üçgen) DAG + Mega-Buffer + MDI (`N3`)
> Aşağıdaki grup ve sayfa hedeflerinin mevcut kodla farkı Faz 5'te kayıtlıdır.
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

## 2. İlk sürümün iş bölümü (tarihsel)

| Hat | Sorumlu Dosya Alanı | Faz 1 ile Çakışma |
|---|---|---|
| **Hat 1 — Hi-Z Occlusion (`N1`)** | `RasterHiZPyramid.*`, `hiz_build.comp`, `raster_cull.comp`, `RasterGpuCull.*`, `VulkanViewportBackend.cpp` | **Antigravity aktif** |
| **Hat 2 — Meshlet & Küme DAG Üretici (`N3a`)** | Yeni `Viewport/MeshletBuilder.{h,cpp}`, `Viewport/MeshletCache.{h,cpp}`, çevrimdışı testler | **SIFIR çakışma** (saf CPU + `.rtmlt`, Vulkan/UI dokunmaz) |
| **Hat 3 — Residency & Uzaysal Chunk İndeksi (`N2a`)** | Yeni `Core/ResidencyManager.{h,cpp}`, `Scene/SpatialChunkIndex.{h,cpp}` | **SIFIR çakışma** (yeni çekirdek modüller) |
| **Hat 4 — Doku Mip Streaming Analizi/Tasarımı (`N4a`)** | `SceneTextureManager` / `TexturePages` | **SIFIR çakışma** |

<a id="rt-plan"></a>

## 3. Çok seviyeli Küme DAG, RayFusion RT Shadow ve tam RT

**Karar** — Her benzersiz statik geometri için bir çok seviyeli DAG üret. Aynı modeli kullanan instance'lar geometri sayfalarını paylaşsın. Raster ve RT, kendi hata ölçütleriyle aynı DAG'dan farklı ayrıntı kümeleri seçebilsin. Bu seçime *kesit* diyoruz. Her kesit yüzeyi tam bir kez kapsamalı. Dünya hücreleri hangi varlıkların gerekli olduğunu, DAG ise bu varlıkların hangi bölgelerinin ne kadar ayrıntılı olacağını belirler.

İlk teslim statik opak geometriyle sınırlı. Mevcut mesh BLAS yolu her aşamada referans ve geri dönüş yolu olarak kalır. Aşağıdaki modüller, sayaçlar ve API ekleri öneridir.

### Faz 5 — Mevcut hattı ölç ve düşük riskli gölge deneyi yap

#### 19 Aralık 2026 · İlk uygulama ve test sırası

**19 Aralık · Player x64 Release, RoadValley, 1920×1080, Hybrid RayFusion RT** — İlk sürüm çalıştırıldı. Aynı başlangıç kamerasında hiyerarşik GPU rüzgârı 12 grupta 35.698 bitkiyle etkin. Hiyerarşi alt sınırı 0 m. Gölge isteği açıkken örnek köknarın eğimi 0,613° → 0,634° → 0,617° değişti. Dört atlas görünümünün 3–4 tanesi kirliydi. Bunlar deformasyon ve atlas yenileme sayaçlarıdır. Piksel düzeyinde gölge eşleşmesi ayrıca doğrulanmalı.

| GPU rüzgârı açık | RT isteği açık, ortalama GPU ms | RT isteği kapalı, ortalama GPU ms | RT gölge geçişi ms |
|---|---:|---:|---:|
| Başlangıç, yönlü ışık raster yedeği | 11,88 | 11,30 | çalışmadı |
| Geçici spot, ölçüm 1 | 18,25 | 11,08 | 0,16 |
| Geçici spot, ölçüm 2 | 18,57 | 11,18 | 0,16 |

Spot deneyi için mevcut `ss_view_spot` yoğunluğu geçici olarak 0'dan 10'a çıkarıldı ve geri alındı. Kamera spotun 18 m menzilinin dışında kaldı. Bu test RT hazırlama maliyetini gösterir. Ekranı dolduran spot veya çoklu ışık performansını göstermez. Son ölçümde RT açık 100 kare, kapalı 256 karelik GPU penceresi. Sahne AS 396 BLAS ve yaklaşık 36 bin instance içerdi. Son skinned TLAS yenilemesi ana işlemci tarafında 22,90 ms, imza hesabı 4,40 ms sürdü. Bunları GPU süresine ekleme. Sıradaki deneyde görünür alıcıları olmayan ışıkların AS talebini ve skinned TLAS yenileme sıklığını ayrı ölç. Güncelleme gerektiren deformasyonları atlama.

**DAG sonucu** — 14 yeni v2 dosyasının tamamı aralık ve geçiş kontrolünden geçti. Dokuzunda yalnız yapraklar, birinde dört seviye var. `ss_hl_boulder` için 294/185/120 meshlet, 13 sadeleşen bölge ve ikinci okumada önbellek isabeti görüldü. Canlı çizimde 22 mesh, 19.686 meshlet, 43,05 MiB. Shaded örneğinde LOD0/1/2+ dağılımı 3.689/948/36 çizim ve 1.211.915/230/417 piksel. Daha fazla nesnede sadeleştirme için sınır kilitleri ve parça bağlantısını incele.

**Sonraki toplu derleme** — Raster için `viewport.set_gpu_wind(enabled=false)` artık CPU matris animasyonuna geçmeden bitkileri sabit bırakacak. Ayrı CUDA yolunun profil yedeği korunuyor. Ölçüm betiği hibrit sunum ve GPU rüzgârı denetler. Bu C++ değişikliği yukarıdaki çalıştırmadan sonra yapıldı.

- **Bölgesel DAG** — 64v/124t yapraklar ortak kenar ve malzemeye göre en fazla 24'lü gruplara ayrılır. Tam eşleşen konum, normal, UV ve malzeme birlikte değerlendirilir. En az dört yapraklı gruplarda QEM her turda %50 hedefler. Açık ve çoklu kenarlar kilitlidir. Yetersiz kazançta durulur. Üst sınır LOD0–5'tir. Her bölge bağımsız bir zincirdir. Seviyeler arası yeniden gruplama, histerezis ve sayfa kuyruğu sonraki iştir.
- **Seçim** — Ortak grup küresi ve biriken QEM kalıntısı kullanılır. Bu yaklaşık ölçüdür. Dar eşik geçişlerini ve özellikle düz yüzeylerdeki ayrıntıyı test et. Meshlet GPU kaydı 64 bayt kalır. `flags` bit 0 aktifliği, üst bitler bir artırılmış global grup indeksini taşır. Sıfır üst bit eski tekil küreyi seçer. `.rtmlt` v2 CPU kaydı 68 bayttır. v1 anahtarı artık kullanılmaz. Faz 7 sayfalı biçim için yeni sürüm ayır.
- **Hibrit gölge** — Gölge atan GPU rüzgârlı bir instance varsa tüm yönlü ışıklar raster kaskatlara döner. Bu sahne çapında muhafazakâr bir karardır. Nokta, spot ve alan ışıkları RT'ye uygun kalır. Bu ışıklarda hareketli yaprakların RT silüeti hâlâ sabit olabilir. Doğrudan ışık maskesi yalnız etkin bitleri dolaşır. Menzil ve kutuya ek olarak spot dış konisi ve tek taraflı alan ışığının arkası elenir. Tümü opak malzemelerde donanımın opak üçgen yolu kullanılır. Doku kesikli malzemede aday testi sürer.
- **GI ve yansıma** — Uygun derinlik ve geçerli TLAS varsa Screen GI, RT gölge kapalıyken de çalışabilir. Yansıma kendi geçişini kullanır. Yalnız gölge tüketicisi varsa ve kapsam boşsa AS hazırlama atlanır. GI, yansıma, probe veya akustik etkinse paylaşılan AS korunur. Bu sürüm BLAS geometrisini sadeleştirmez.
- **Sonraki deney** — Opak statik geometri için gölgeye özel LOD1 BLAS ve eşleşen hit tablosunu referans AS ile karşılaştır. Kaba geometriyi paylaşılan TLAS'a doğrudan bağlama. Uzak GI için probe, yakın dolaylı aydınlatma için sınırlı ışın mesafesi, keskin yansıma için ekran dışı geometriyi koruyan ayrı kalite isteği dene. Yerel ışık başına atlas + RT toplamını, özellikle örtüşen nokta ışıklarında ve dar spotlarda karşılaştır. Atlas yedeği saydam, impostor ve derinlik uyuşmazlığı durumlarında gereklidir.

**x64 Release kontrolü**

1. Player ve Studio'yu derle. RoadValley'de `viewport.meshlet_stats` IPC çağrısını `object=ss_hl_boulder` ile iki kez çalıştır. Python karşılığı `viewport.meshlet_stats("ss_hl_boulder")`. `meshlets_per_level` toplamı `total_meshlets` olsun. `triangles_per_level[0]` kaynak üçgen sayısıyla eşleşsin. `lod_regions` sadeleşen bölge sayısıdır. Farklı derinlikte sonlanan bölgeler nedeniyle her seviyenin sayısı yalnız o seviyeye ulaşan grupları içerir. İkinci çağrıda etkin disk önbelleği isabet vermeli.
2. Dönen `cache_dir` içindeki yeni dosya için `python -B scripts/test/check_meshlet_regions.py <v2.rtmlt>` çalıştır. Büyük bir modelde üç veya daha fazla seviye ara. Görünürlük tamponunda `lod` ile yaklaş ve uzaklaş. Boşluk, çift yüzey ve eşik titreşimini kontrol et. `lod2_plus_drawn` ve `lod2_plus_pixels` sayaçlarını LOD0/1 ile topla.
3. Player açıkken dış terminalde `python -B scripts/test/bench_rayfusion_shadow.py --seconds 20 --warmup 3` çalıştır. Aynı kamerada rüzgâr açık/kapalı, yalnız güneş, tek spot, tek nokta, alan ve karma ışık koşullarını ayrı kaydet. Betik yalnız RT gölge isteğini değiştirip geri yükler. Ölçüm penceresi sayaçlarını sıfırlar. JSON içindeki `gpu_window`, `stage_summary`, `render.status.reason`, `rays` ve `cascades_replaced` alanlarını karşılaştır. `rays` üst sınırdır. `ready=false` olan raster yedeğini RT hızlanması olarak raporlama.
4. Güneşle ağaç silüetini, RT gölge kapalıyken Screen GI ve yansıma durumunu, spot sınırını, alan ışığının arkasını ve saydam yaprakları kontrol et. Hiçbir tüketici yokken AS işinin sürmediğini doğrula.

#### İlk paket öncesindeki referans durum

| Başlangıçta doğrulanan durum | Etkisi ve yapılacak iş |
|---|---|
| [MeshletBuilder.cpp](../../RayTrophiStudio/source/src/Viewport/MeshletBuilder.cpp) en az dört yaprakta tüm mesh'e bir kez %50 hedefli QEM uyguluyor. Başarılıysa LOD1 üretiyor. | En fazla iki seviye var. Aynı mesh içinde bağımsız sadeleşen komşuluk grupları henüz yok. Küçük mesh'i tek seviyede bırak. |
| Tüm yapraklara aynı `max(diagonal × 0.01, 1e-4)` üst hata değeri atanıyor. [meshlet_cull.comp](../../RayTrophiStudio/source/shaders/meshlet_cull.comp) her kümenin kendi küresiyle uzaklık hesaplıyor. | Farklı merkezler eşik geçişinde boşluk veya çift kapsama riski doğurur. Ortak karar alanı ve ölçülmüş grup hatası kullan. Önce eşik boyunca kamera taramasıyla riski sınayıp kaydet. |
| [MeshletMegaBuffer.cpp](../../RayTrophiStudio/source/src/Viewport/MeshletMegaBuffer.cpp#L416) kapasite aşımında bütün girişleri temizliyor. | Mevcut tahliye sayacı sayfa bazlı LRU kanıtı değildir. Yeniden yüklenen baytları ve havuz sıfırlamalarını ayrı ölç. |
| [RayFusionSceneAS.cpp](../../RayTrophiStudio/source/src/Viewport/RayFusionSceneAS.cpp#L733) GPU tamponlarından mesh başına üçgen BLAS kuruyor, scatter impostor'larını atlıyor. | Raster üçgen sayısındaki düşüş RT maliyetini doğrudan göstermez. BLAS yapımı, TLAS güncellemesi ve ışın sorgularını ayrı zamanla. |

1. RoadValley'de sabit kamerayla başlayıp aynı rotayı kaydet. Yoğun scatter, tek büyük yüzey ve havuz kapasitesini aşan çok sayıda farklı mesh için ayrı stres koşuları oluştur. Kaynak RTP'yi değiştirme.
2. Mevcut LOD0 ile hazır LOD1'i **mesh bütününde** seçen, yalnız opak gölge deneyi yap. Tekrarlanan modeller için aynı LOD BLAS'ını paylaş. Yalnız gölge ölçümünde diğer RT tüketicilerini kapat veya ayrı test TLAS'ı kullan. İkinci TLAS maliyetini dahil et.
3. Deney, büyük tekil mesh ile tekrarlanan küçük nesnelerin kazancını ayırsın. Basit instance LOD yeterliyse o sınıfta koru. Grup BLAS yoluna yalnız ölçülen darboğaz için geç. Gölge deneyi Faz 6 ile paralel yürüyebilir.

**Çıkış** — Her koşulda ham zamanlar, bellek, görüntü referansı ve sahne bileşimi kayıtlı. Önceki 720p raster ölçümü RT için başlangıç değeri sayılmayacak.

### Faz 6 — Bölgesel ve çok seviyeli DAG üretimi

1. **Girdi ve kimlik.** Düz `TriangleMesh` / DNA SoA üzerinden konum, indeks, normal, UV, malzeme ve sınır bilgisini oku. Instance dönüşümünü varlık anahtarından ayır. Kaynak içerik, üretici sürümü, sınır kuralları ve kalite ayarlarını önbellek anahtarına kat.
2. **Grupla, sadeleştir, yeniden böl.** 64 köşe / 124 üçgen yapraklarla başla. Ortak kenar komşuluğuna göre önce 4–8 meshlet'lik grupları dene. Grup dış sınırlarını kilitle, UV dikişlerini, sert normalleri ve malzeme ayrımlarını koru. Grup içinde QEM uygula, çıkan yüzeyi tekrar meshlet'lere böl. Sonraki turda yeniden grupla. Kopuk parçaları birbirine kaynaklama.
3. **Uyarlanabilir derinlik.** Üçgen sayısı düşmediğinde, hata bütçesi aşıldığında veya kök yeterince küçüldüğünde ilgili dalı durdur. İlk deneyde 2/4/6 seviye üst sınırlarını karşılaştır. Her mesh'i aynı derinliğe zorlama. Çevrim, erişilemeyen düğüm ve geçersiz aralıkları üretimde reddet.
4. **Hata ve kesit.** Ortak grup küresi tüm giriş ve çıkışları kapsasın. Yerel sadeleştirme sapmasını alt seviyeden taşınan hatayla biriktir. Üst hata çocuk maksimumundan küçük olmasın. Örneklemle ölçülen sapmayı kesin üst sınır sayma. Dünya ölçeğinde en büyük uzamayı hesaba kat. Perspektifte yaklaşık piksel hatası `dünya_hatası × odak_piksel / en_yakın_pozitif_derinlik`. Ortografik görünümde sabit piksel/dünya oranı kullan.
5. **Atomik geçiş.** Bir grubun giriş ve çıkış kümelerini açık aralıklarla sakla. Paylaşılan bağımlılıklar tamamlanmadan grup değiştirme. Önce CPU referans kesiti, ardından GPU iş kuyruğu ve dolaylı çizim üret. İncelme ve kabalaşma eşiklerini ayır. Seçimden sonra raster görünürlük elemesi yap. Kuyruk taşarsa son geçerli kesiti koru.

**Kabul** — Düzlem, uzun duvar, keskin kenar, çok malzemeli yüzey, kopuk adalar ve ölçekli instance testlerinde her geçiş tam kapsama sağlıyor. CPU/GPU seçimleri aynı kararı veriyor. Büyük örnekte en az üç seviye ve eşzamanlı yakın/uzak ayrıntı gösteriliyor. Sabit kamerada kesit değişmiyor.

**Faz 6a | Scatter CPU deneyi (2026-12-19)**

Player başlamadan önce `RAYTROPHI_SCATTER_DAG_PROBE=1` ayarlanırsa kaynak LOD kurulurken `[ScatterLod]` kaydına DAG sonucu eklenir. Varsayılan kapalı. Deney 128-250000 üçgen ve en fazla 750000 kaynak köşesiyle sınırlı. 4-8 yapraklı bölgeler ayrı anahtarla v2 diske yazılır. Dönüşüm anahtara girmez. Grup içindeki en büyük mutlak ölçek ile yerel +Z yönünde sentetik 1080p, 60 derece dikey FOV, 1 piksel eşik uygulanır. 5/50/200 m mesafeleri en yakın bölge küresinden başlar. Her satırda 2/4/6 seviye sırasıyla seçilen üçgenler ve paketlenmiş havuz bayt tahmini bulunur. Tahmin ortak tamponları ve instance verisini kapsamaz.

CPU deneyi GPU belleği ayırmaz. Mevcut rüzgâr, kart inceltme ve raster yolları korunur. Sabit bölge zincirleri kullanılır. Sonraki adımlar seviyeler arası yeniden gruplama, gerçek kamera ve instance bazında CPU/GPU kesit karşılaştırması ve ortak ön geçiş/ana geçiş çizim listesidir.

**Faz 6b | Scatter yeniden gruplama ve GPU seçimi (2026-12-19)**

- `RAYTROPHI_SCATTER_DAG_PROBE=2` ile Player başlatılır. Varsayılan kapalı. 1 eski CPU deneyidir. 2 modunda geçici hiyerarşi yükleme sırasında kurulur. v2 disk kaydı korunur. Ek çizim seçeneği kapalıyken canlı MDI havuzu değişmez.
- `ScatterHierarchy.inl` ilk turda 4-8 yaprak, sonraki turlarda 2-4 komşu alt ağacı tam olarak birleştirir. En fazla 6 seviye. Her turda ortak kenarlar yeniden bulunur. QEM sonrası yönlü açık kenarlar birebir eşleşmezse eski kesit korunur. Bu tek ebeveynli bir ormandır. Birden fazla ebeveynin aynı çocuğu paylaştığı geçişler yoktur. QEM kalıntısı kesin hata garantisi vermez.
- `raster_cull.comp` pass 3 kamera ve kaynak matrisi ile perspektif seçim yapar. Ortografikte yapraklar kalır. Binding 7 sonunda düğüm başına 32 bayt ve instance başına 32 düğümde bir sözcük. Toplam ek tampon 2 MiB, iş sınırı 8 milyon düğüm-instance çifti. Sığmayan prototip atlanır.
- `[ScatterCut]` ilk hazır sonuçta ve her 240 okumada frustum içindeki instance sayısı, seçilen ve tam detay üçgenlerini verir. Hi-Z, rüzgâr deformasyonu ve çizim komutları bu sayaca dahil değil. Sonuçlar FPS veya gerçek çizilen üçgen sayısı olarak yorumlanmamalı.
- Sonraki kontrol RoadValley 1080p sabit kamera ve hareket, CPU/GPU maske eşleşmesi, ardından rüzgâr ve alfa kartlarını koruyan ortak dolaylı çizim listesi.

**Faz 6b | CPU/GPU maske denetimi — x64 Release Player ile doğrulandı**

- `RAYTROPHI_SCATTER_DAG_PROBE=2` yanında `RAYTROPHI_SCATTER_CUT_CHECK=1` verilirse tek ek okuma tamponu (2.294.912 bayt) ayrılır. Ayırma başarısızsa denetim devre dışı kalır. Normal çizim, shader, rüzgâr, alfa kartları ve LOD eşikleri değişmedi.
- Her 12 uygun kayıtta sıradaki prototipten en çok 4.096 instance alınır. Aynı dispatch öncesi maske ve kaynak matrisleri ile sonrasındaki maske kopyalanır. Yuva tamamlandığında eski kamera ve sınırlar güncellenmeden CPU alt ağaçları özyinelemeli gezer. Frustum dışında geçmiş korunmalı. İlk farkta kaynak indeksi, sözcük, eski maske ve iki sonuç yazılır. Örnekler farklı karelere aittir. Bu koşuyu FPS ölçümünde kullanma.
- Depo kökünden PowerShell ile başlat. Pencere boyutu iç çözünürlüğü garanti etmez. IPC üzerinden `player.set_display(render_width=1920, render_height=1080, render_scale=1.0)` uygula. `viewport.frame_telemetry` ile boyutu doğrula. Sabit ve hareketli bölümleri ayrı ölç.

```powershell
$env:RAYTROPHI_SCATTER_DAG_PROBE = '2'
$env:RAYTROPHI_SCATTER_CUT_CHECK = '1'
$scene = (Resolve-Path 'RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley.rtp').Path
& .\x64\Release\RayTrophiPlayer.exe --project $scene --width 1920 --height 1080 --continuous --pacing 0 --no-hud
```

- `python -B scripts/test/check_scatter_cut.py x64/Release/SceneLog.txt` son yerleşimde her kabul edilen prototipin tüm aralıklarını, toplamda en az bir görünür örneği ve günlük boyunca sıfır farklı sözcüğü arar. Bütçeden atlanan prototipler ayrıca sayılır ve kapsam dışıdır. `--self-test` yalnız sentetik günlükleri sınar. Normal koşuya dönmek için iki ortam değişkenini kaldır.
- Maske eşleşmesi çizim kalitesini kanıtlamaz. Ortak dolaylı çizim listesi denemesinde dal silüeti, alfa kartı, rüzgâr ve derinlik ön geçişi ile ana geçiş tutarlılığını ayrıca karşılaştır.

**19 Aralık 2026 — RoadValley, Player 7400, Fast Raster**

Aynı oturumda iki ayrı 16 sn günlük aralığı. İç çözünürlük 1920×1080, GPU rüzgârı ve GPU culling açık, derinlik ön geçişi etkin. İlk 1280×720 açılış örnekleri dışarıda. Pencere gizli, sunum ölçülmedi. Her iki aralıkta 12/12 prototip denetlendi. Bütçeden atlanan prototip ve cihaz kaybı yok.

| Kamera | Gönderilen kare | Denetim paketi | Görünür instance örneği | Maske sözcüğü | Fark |
|---|---:|---:|---:|---:|---:|
| Sabit yön, yaw 0° | 985 | 75 | 19.228 | 195.898 | 0 |
| Yatay dönüş, yaklaşık 348° | 1.528 | 118 | 7.386 | 275.004 | 0 |

Sabit bölümün son tam sayaç grubunda 3.130 instance için 30.588.727 kaynak üçgeninden 24.012.543 seçildi (%21,5 azalma). Bunun 18.373.714'ü tek başına `ss_highland_tree_0` prototipinde. Bu oran tam ayrıntıya göredir. Mevcut LOD çizimiyle performans veya görüntü kıyası yapılmadı. Yeni çizim yolu kapalı kaldı.

**Faz 6b | Ortak dolaylı çizim listesi — deneysel, 20 Aralık Player kontrolü**

- Yukarıdaki iki ortam değişkenine `$env:RAYTROPHI_SCATTER_CUT_DRAW = '1'` ekle. `PROBE=2` ve `CUT_DRAW=1` birlikte yeni çizim yolunu açar. `CUT_CHECK=1` yalnız denetim içindir. Varsayılan kapalıdır. Yalnız maskeleri ölçmek için `Remove-Item Env:RAYTROPHI_SCATTER_CUT_DRAW -ErrorAction SilentlyContinue` ile sonraki Player açılışında standart çizime dön.
- Windows Vulkan Material Preview'da tam detay alanına gelen tek malzemeli opak ve sabit modeller azaltılabilir. Rüzgâr, alfa kesimi ve çoklu malzemede uygun modeller yalnız orijinal yaprak indeksleri ve kaynak vertex akışlarıyla çizilir. Rüzgârda bölgesel eleme yapılmaz. Canlı malzeme kontrolü geçmezse klasik çizim kalır. Android standart yoldadır.
- `ScatterCutData` bellekteki geometriyi veya v3 dizinini taşır. Sayfalama kapalıyken düzen şöyledir. Konum, normal, malzeme ID ve UV akışlarından sonra indeksler gelir. Önce tüm yapraklar, sonra ebeveynler yazılır. Düğümün 7 numaralı sözcüğü çizim verisi varsa ilk indekstir. Geometri tamponları için 64 MiB GPU erişimli alan sınırı vardır. CPU kopyaları ayrıdır.
- `raster_cull_regions.spv` aynı descriptor ve push constant düzenini kullanır. Pass 3 sonrası compute bariyeri maskeyi yayımlar. `pass >= 4` sınıflandırmasında tablo adresi `pass - 4` olur. Yalnız normal frustum, Hi-Z, LOD ve bütçe kararlarını geçip tam detay alanına girenler komut üretir. Birbirini izleyen indeks aralıkları birleşir. Kaynak instance komut bloğunu belirler. `firstInstance` sıkıştırılmış güncel ve önceki matrislerin göreli sırasıdır. İki kamera geçişi aynı buffer, ofset ve sayıyı kullanır.
- Prototip başına en fazla 4.096 instance ve min(8.192, maxDrawIndirectCount) komut, instance başına en fazla 32 komut. Taşmada kısmi aralıklar silinir. Sayfalı çizim tam kaynak modele, diğerleri tüm yapraklara döner. Özellik, shader dosyası veya ek tampon yoksa standart liste korunur. Deney ek 65.536 komutluk alan ister. Denetim açıksa normal okuma tamponuna en fazla 163.840 bayt eklenir.
- `python -B scripts/test/check_scatter_draw.py` Python Vulkan ile gerçek SPIR-V üzerinde sentetik testi çalıştırır. RTX 3060 üzerinde 3, 12 ve 16 komutluk bloklar, 32 bit sınırını geçen ağaçlar, taşma, yakın/karma/uzak detay, gizli örnek, farklı kaynak ve hedef ofsetleri, güncel ve önceki matrisler geçti. Standart ve deneysel shader Vulkan 1.2 ve 1.1 doğrulamasından geçti. Standart 1.2 çıktısının özeti değişmedi.
- Toplu x64 Release sonrası 1080p iç çözünürlük, derinlik ön geçişi ve GPU rüzgârı açıkken sabit bakış ve dönüşü tekrarla. `python -B scripts/test/check_scatter_draw.py x64/Release/SceneLog.txt` maske ve komut hatalarını kontrol eder. `[ScatterDrawCheck]` içinde `passes=3` iki geçişin kaydedildiğini, 0 malzeme veya başka bir koruma nedeniyle asıl yolun kullanıldığını gösterir. Denetim en az bir dolu çift geçiş ister. `overflow` tam yapraklara dönüş sayısıdır. Kare telemetrisi tamamlanan slotun üçgen farkını hesaba katar. Gerçek listeyi örneklenen `triangles` ve `original` ile kıyasla.
- Görsel kabul henüz yapılmadı. Aynı pozlarda standart ve deneysel çizimi karşılaştır. Kaya silüeti, UV ve normal dikişleri, yakın plan ayrıntısı, rüzgârlı dallar, alfa kartları, gölge kenarları ve hareket vektörlerini denetle. QEM kalıntısı kesin piksel garantisi vermez. FPS kıyasında denetimi kapat ve aynı kamera rotasını kullan.

**20 Aralık · RoadValley yakın ağaç geçişi**

`ss_hl_fir` otomatik eşikleri 360 / 140 / 24 px. Son eşik temsili modele aittir. Normal kartlar opaklık dokusunu örnekler. Eski `.rtlod` v1 önbelleğinde 68.514 üçgenli ağacın LOD1 ve LOD2 X genişlikleri 15,21 ve 17,98, yükseklikleri 29,46. Kalan parçaların 1,68× ve 2,50× yatay telafisi silüeti büyütebiliyordu. Yeni v2 üretici kaynak geometrisini 16 yükseklik diliminde 16 yönde ölçer, her parçaya tek bir sınırlı ölçek uygular. Bu değişiklik seyreltilen diğer bitkileri de etkiler. Üçgen seçimi, UV, alfa ve rüzgâr kodu aynı. Yeni derleme sonrası aynı pozda geçişi ve çim yoğunluğunu doğrula. `python -B scripts/test/check_scatter_silhouette.py --cache "$env:LOCALAPPDATA/RayTrophiStudio/cache/scatter_lod"` ile v2 boyutlarını raporla.

### Faz 7 — Gerçek geometri sayfalama ve ortak bellek bütçesi

**20 Aralık · Deneysel masaüstü uygulaması**

- Yukarıdaki PROBE ve DRAW ayarlarına `RAYTROPHI_SCATTER_PAGES=1` ekle. `RAYTROPHI_SCATTER_PAGE_KIB` 64 veya 128. Aynı PAGE_ önekiyle VRAM_MIB, RAM_MIB, READS, UPLOADS varsayılanları 64, 32, 4, 4. IPC `streaming.geometry.status` ve `streaming.geometry.configure`, Python `rt.streaming.geometry`. Sayfa boyutu ve etkinlik değişince sahneyi yeniden yükle.
- Bağımsız v3 grup dizini ve bütünlük kontrolü, sabit kökler, nesil kontrollü asenkron okuma, hücre önceliği, GPU talepleri, gölge ipuçları ve LRU mevcut. CPU görünür tutarlı Vulkan tamponuna kopyalama sonrası tablo yayımlanır. Slot fence tamamlanınca okuyucu bırakılır. Binding 6 sonundaki 4 MiB alan sayaç, sayfa tablosu ve geçmişi tutar. Binding 7 seçim verisini taşır. C++ ile bölgesel shader birlikte güncellenmelidir.
- RTX 3060, Player 1080p, 64 KiB, 180° dönüş dahil 432.276 maske sözcüğünde sıfır fark. Normal başlangıç konumunda üç modelin yalnız kökleri gerekti. Ayrı testte `python -B scripts/test/rt_scatter_pages_ipc.py` ile kaya, taş ve yosun eşiklerini geçici olarak değiştirip geri yükledik. 64 KiB için 6.266 istek / 6.247 isabet / 69 tam modele dönüş, 128 KiB için 5.100 / 5.082 / 73. İki koşuda da okuma hatası ve komut taşması sıfır. Örnek sayıları farklı, hız kıyası yapılmadı. Denetim, 12 sentetik GPU senaryosu ve canlı IPC ayar geri yükleme testi geçti.
- Klasik kaynak mesh korunuyor. Net VRAM kazancı kanıtlanmadı. AS kaynakları ölçülüyor, sayfalı BLAS yapımı ve AS okuyucu yaşam döngüsü Faz 8 kapsamında. Küçük havuz, gecikmeli I/O, ışınlanma ve görsel kabul canlıda açık. Son C++ önbellek kapsam kontrolü ve silüet değişikliği bu Player testinden sonra eklendi.

#### 20 Aralık · RoadValley 10:30 Player, LOD ve Faz 7 ölçümü

RTX 3060, Fast Raster, 1920×1080 iç çözünürlük, GPU rüzgârı, Hi-Z ve bantlar açık. Gizli Player'da sunum yok. FPS, gönderilen kare sayısı / geçen süre. Doğal rota 0°, 45°, 180°, −45°, 0° ve bakış başına 4 saniye. Zorlanmış testte üç taş grubu 1 px eşiğe çekildi, sabit kamerada 3 × 3 saniye ölçüldü ve ayarlar geri yüklendi. Denetim kapalı. Windows GPU Process Memory sayaçları rota sonunda tek örnek.

| Çalışma | Doğal rota ort. FPS | Zorlanmış FPS | Ayrılmış MiB | Paylaşımlı MiB |
|---|---:|---:|---:|---:|
| Standart, ilk | 97,5 | — | 1736,4 | 88,5 |
| Ortak çizim, sayfasız | 62,6 | 59,0 | 1737,7 | 103,5 |
| Ortak çizim, 64 KiB | 66,7 | 70,7 | 1737,7 | 106,0 |
| Standart, tekrar | 108,2 | 88,9 | 1736,4 | 89,0 |

Doğal rotada köklerin ötesinde talep sıfır. Zorlanmış sayfalı çalışmada deneye giren çizimlerde 1.832.587.567 yerine 1.450.925.186 üçgen gönderildi (%20,8 azalma). Tam karede standart yola göre FPS veya VRAM kazancı çıkmadı. Tekrarlardaki fark nedeniyle sayfalı ve sayfasız arasındaki hız farkı kesin kazanç sayılmamalı. Varsayılan kapalı.

- LOD v2 önbelleğinde büyük çamın X genişliği 14,2186 / 14,2186 ve Z genişliği 13,8241 / 13,3368. Küçük ağaçta X 2,2416 / 2,2416. Sabit kamera zorlanmış LOD1/2 görüntülerinde büyük çamın alt gövdesi kayboldu. İki seviyede de minimum Y 0,2397. V3 `.rtlod` üretiminde en az 8.000 üçgenli kaynaklarda tabana değen ve yüksekliğin en az dörtte birini kaplayan parçalar ayrı ayrı korunur. Alfa, UV ve rüzgâr kodu değişmedi. Yeni derlemede kökü ve yaprak yoğunluğunu görsel olarak tekrar kontrol et.
- Küçük havuz denetimi 1 MiB, 16 yuva, 12 sabit kök yuvası ve karede bir okuma/aktarım ile tam model dönüşünü doğruladı. 2 MiB, 32 yuva, 37,83 m yürüyüş, 180° dönüş ve başlangıca ışınlanmada nesil 19 sabit, 10 tahliye ve 5 tekrar yükleme, sıfır I/O hatası. 257.542 sözcükte sıfır fark. Kaynak boşaltma sayacı artmadı. Yuva baskısında tam modele dönüş devam etti.
- Ölçüm sonrası C++ değişiklikleri normal çalışmada tam kaynak gerektiren bitkileri klasik çizimde bırakıyor. Yalnız bölgesel sınıflandırma için ayrı pipeline kullanılıyor. Denetimsiz harita slot başına 4 MiB yerine 512 KiB, durum eki 2 MiB yerine 512 KiB. Havuz boyutu benzersiz kaynakların kökleri ve ayrıntı çalışma kümesine göre sınırlandı. Bunlar ölçülen Player'da yok.
- Tekrar için izole Player'da `python -B scripts/test/bench_scatter_pages.py` çalıştır. Gerilim testi için yalnız yeni test sürecinde `--stress` ekle. Bellekteki girdi kaydını değiştirir. Sonraki derlemede `RAYTROPHI_SCATTER_PAGE_DELAY_MS=50` ile işçi okumasını geciktirip 2 MiB ve 64 KiB sayfalarda tekrarla. Denetimde CUT_CHECK=1, zamanlamada 0. Görsel kabul, yapay gecikmeli canlı test ve yeni performans kıyası açık.

#### 20 Aralık · RoadValley 10:44 Player doğrulaması

- V3 önbellek testi geçti. Büyük çamda LOD1 / LOD2 40.234 / 21.444 üçgen, X 14,2186 / 14,2186, Z 13,8241 / 13,3368. Her iki model ve iki seviyede en düşük Y sıfır. Sabit bakışta iki ağaç grubunun eşikleri geçici değiştirilerek alınan üç görüntüde büyük çamın alt gövdesi kesilmedi. LOD2 yakın plana zorlandığında dal yoğunluğu farkı görünür. Otomatik ayarda 9,6–49 m geri yürüyüşten beş karede önceki ani genişleme gözlenmedi. Her geçiş karesi ve uzak temsilci eşiği doğrulanmadı.
- 1080p Fast Raster, GPU rüzgârı ve bantlar açık, gizli Player, denetim ve yapay gecikme kapalı. Önceki koşudaki beş bakış ve üç taş grubunun ayrıntıya zorlandığı sabit açı. FPS gönderilen karelerden, bellek Windows GPU Process Memory sayaçlarından koşu sonu örneği. Sayfalı ilk ölçümde ikinci bakışın ilk yaw değeri 0° ve ilk bölümde bir kaynak boşaltma görüldü. Bu yüzden sayfalı koşu tekrarlandı.

| Mod | Beş bakış FPS | Zorlanmış FPS | Ayrılmış MiB | Paylaşımlı MiB |
|---|---:|---:|---:|---:|
| Standart | 111,7 | 87,1 | 1737,5 | 88,5 |
| 64 KiB ilk | 103,7 | 84,0 | 1738,8 | 94,0 |
| 64 KiB tekrar | 104,5 | 88,1 | 1727,6 | 94,0 |
| Standart tekrar | 102,9 | 84,0 | 1737,5 | 89,0 |

- Normal rotada ayrıntı isteği sıfır. Zorlanmış ikinci koşuda 12.649 istek ve 12.630 isabet. Yalnız sayfalı üç modelde 579.483.973 yerine 109.048.966 üçgen gönderildi. Sayfalama alanı 56 × 64 KiB = 3,5 MiB. Eski sayaç tam kaynak bitkileri de içeriyordu. Uygulama genelinde net FPS veya VRAM kazancı doğrulanmadı.
- I/O testi ayrı süreçte, 50 ms/okuma, 2 MiB havuz, kare başına bir okuma ve bir yükleme, CUT_CHECK açık. İlk giriş kaydı boş olduğu için hareketi tekrar başlatmadan önce 53 kayıt karesi doğrulandı. 37,70 m yürüyüş, 180° dönüş ve başlangıca ışınlanma sonucu konum farkı sıfır. Nesil 19 ve kaynak boşaltma sayacı 95 sabit. 55 tahliye, 25 yeniden yükleme, 5.825 havuz kapasite reddi, 8.160 tam modele dönüş, sıfır I/O hatası ve sıfır komut taşması. 229.536 maske sözcüğünde sıfır fark. 265 örnek çift geçişte doğrulandı. Kuyruk ve bekleyen tahliyeler boşaldı. Bu koşu performans kıyasına dahil edilmedi.

**Kabul planı**

- [MeshletCache.h](../../RayTrophiStudio/source/include/Viewport/MeshletCache.h) içindeki bölgesel `.rtmlt` v2 için sayfalı bir ardıl tasarla. Başlık, grup bağımlılıkları, kökler, sayfa dizini, sınırlar, veri boyları ve bütünlük bilgisi ayrı okunabilsin. v1'i eski yolda aç veya kaynaktan yeniden üret. Bozuk pakette geçerli klasik mesh'e dön ve nedeni raporla.
- 64 ve 128 KiB sayfaları karşılaştır. Kökleri aktif varlıklar için sabitle. Kökler sığmazsa yeni varlığı klasik yola yönlendir. Bütçeyi gizlice aşma. RAM, geometri VRAM'i, AS, geçici yapım tamponu ve aktarım için ayrı sayaçlarla toplam tepe belleği izle.
- `ResidencyManager` hücre taleplerini raster ve RT istekleriyle birleştir. GPU geri bildirimini tekilleştir. Eksik bağımlılıkları önce yükle. Kare başına okuma, aktarım ve AS yapım kotası uygula. Kamera dönüşü ve ışık hareketinde öncelikleri güncelle. Gecikmiş isteği varlık nesliyle doğrula.
- Yaşam döngüsü **disk → RAM → GPU aktarımı → hazır → kullanımda → emekli → boş**. Yeni sayfa tablosunu aktarım tamamlandığında yayınla. Eski kesitin çizim, AS yapım ve hit verisi okuyucuları tamamlanana kadar slotu yeniden kullanma. Zaman çizelgesi veya fence ile doğrula. Baskıda yalnız serbest ince sayfaları LRU ile çıkar.
- Sayaçlara seviye dağılımı, istek/isabet, tekrar yükleme, gecikme, bekleyen tahliye, köke dönüş ve taşmayı ekle. Mevcut LOD0/1 alanlarının anlamını koru.

**Kabul** — Küçük havuz, gecikmeli I/O, eksik sayfa, ışınlanma ve 180° dönüşte kayıp yüzey, eski slot okuması, tüm havuzun sıfırlanması ve normal akışta cihaz genelinde bekleme yok. Aynı modelin yeni instance'ı geometriyi tekrar yüklemiyor.

#### Faz 7 → 8 · Kaynak seçimi ve scatter teması, x64 derlemesi bekliyor

- Render kararı isimden bağımsızdır. Mevcut kalıcı grup rüzgâr ayarı bitki işareti olarak kullanılır. Parça seyreltme, bitki bütçesi ve yatay proxy yalnız bu gruplarda kullanılır. Rüzgârı kapalı bitki de katı kaynak gibi korunur. Tek malzemeli, bağlantılı opak yüzeyde QEM ve uygun olduğunda bölgesel çizim kullanılabilir. Çok malzemeli veya ayrık katı modeller tam kaynakta kalır. Yoğun çakıl, bina ve rüzgârı kapalı bitkilerde bu koruma maliyet artırabilir. Tek parça, tek malzemeli mimari yüzeyler için kritik silüetlerde LOD ayarını ve gerçek görüntüyü ayrıca kontrol et. Önbellek anahtarı bitki kararını içerir.
- Kalıcı ve sabit yerleşimler için karakter denetleyicisi hazırlanırken fizik verisi instance dönüşümünden üretilir. CPU veya GPU LOD, sayfa yuvası, kamera ve rüzgâr bunu değiştirmez. Yerleşim veya grup düzenlenirse denetleyiciyi yeniden hazırla. Animasyonlu dal çarpışması, dinamik scatter taşınması ve çimen eğilmesi bu aşamanın dışında. Mevcut sahnelere otomatik şekil eklenmedi.
- IPC `game.session` veya Python `rt.game.session("controller.status")` üzerinden `character_controller` profilini al. Mevcut collider listesi dizi ise `{"mode":"list","include":[...]}` biçimine geçir. Mevcut include ve exclude kayıtlarını koruyarak aşağıdaki örnekteki `scatter` alanını ekle. Güncel tam profili `controller.configure` ile uygula. Çalışan Player yeniden hazırlanıp başlangıca döner. Studio'da profil proje ayarı olarak saklanır.

```json
{
  "scatter": [
    {"group":"ss_hl_fir","kind":"solid","radius":0.32,"height":3.5},
    {"group":"ss_station_grass_lush","kind":"touch","radius":0.25,"height":0.5}
  ]
}
```

- Ölçüler kaynak taban pivotundan itibaren yerel birimdedir. İsteğe bağlı `source` aynı gruptaki tek kaynak adını seçer. Çakışan atamalar, geçersiz boyutlar, eksik veya belirsiz isimler yapılandırmada reddedilir. Grup adı exclude içindeyse atlanır. Sahne açılışında artık bulunmayan bağlar `scatter_unresolved` sayacına gider. Mevcut zemin/karakter collider gereksinimi devam eder.
- `solid` kural başına tek sabit Jolt mesh içinde 12 kenarlı kapalı gövde üretir. Bina içi veya kaya yüzeyi için mevcut gerçek mesh collider'larını kullan. `touch` 4 metrelik hücrelerde oyuncu kapsülünü sınar. Grup başına `character.scatter_enter` / `character.scatter_exit` olaylarında target oyuncu, other grup, değer 1 veya 0. `game.input_inject(status_only=true)` yanıtında `scatter_solids`, `scatter_touch_zones`, `scatter_unresolved` bulunur.
- `python -B scripts/test/check_scatter_contact.py` çevrimdışı matematik ve kaynak ayrımı denetimi. Yeni derlemede yalıtılmış RoadValley Player ile `--player` ekle. Betik önceki profili geri yükler. Gerçek gövde engelleme ve çim giriş/çıkış olayları, karışık grup, negatif ölçek ve yoğun kaya/bina performansı canlı kabul bekliyor. Faz 8 için sayfalı RT geometrisi bu pakette açılmadı.

#### VEG0 §3.1 · Kütüphane kaynakları ve RV8 ortak kabulü

[VEG0 kaynak denetimi](VEG0_SOURCE_AUDIT.md) sonrasında kütüphane yükleyicisi her primitive için indeksli TriangleMesh geometrisini tutuyor. Her yüklemede grup ayarlarını birbirinden ayırmak için ayrı raster anahtarları kullanılıyor. Aynı kaynağın yerleşimleri prototipi paylaşıyor. Dünya nesnesi eklenmiyor. CPU tarafındaki mevcut Embree uyumluluk yolu geçici yüzler üretmeye devam ediyor.

- Üretici metre ve +Y kullanır. `<stem>.asset.json` içinde `{"placementPivot":{"mode":"asset-origin"}}` varsa GLB sahne orijini dikim noktasıdır. Düğüm dönüşümleri pivot çıkarılmadan önce uygulanır. Alt kökler negatif Y olabilir. Hedef boy ve rüzgâr yüksekliği toprak üstünden alınır. Eksik veya tanınmayan modda alt merkez korunur. Değişiklik yeniden yüklemede okunur.
- İlk kabul modeli tek grupta iki kaynak parçası içersin. Örneğin asimetrik taç, negatif kök, kabuk OPAQUE, ayrı yaprak MASK, farklı materyal ID’leri ve UV. Birkaç kopya yerleştir, ardından aynı dosyayı farklı rüzgâr/LOD ayarında ikinci gruba ekle. Sahne orijininde fazladan ağaç olmamalı. Rüzgâr açıksa `scatter.wind_hierarchy` raporunda grup ve kaynak başına mesh sayısı, gövde ve yaprak kayıtları, yüksek modelde hiyerarşi ve uygun geometride LOD kayıtları doğrulanmalı. Kısa bitkilerde analitik yol beklenir.
- Tek çalıştırma günlüğüyle `RAYTROPHI_SCATTER_LIBRARY_CHECK=1` aç. Material Preview ve Vulkan Rendered geçişlerini çalıştır. Örnek kontrol `python -B scripts/test/check_scatter_library.py --log x64/Release/SceneLog.txt --group 3 --source 0 --bark-part 0 --leaf-part 1 --asset-origin`. Gerçek grup ve parça sırasını kullan. Eski alt merkez için son seçeneği kaldır. Test parça sayısını, kaynak yüz ID dizilerini, raster ve RT malzeme eşleşmesini, yaprak BLAS opaklık bayrağını ve iki ID’nin farklılığını denetler. Non-opaque işareti tek başına alfa görsel kabulü sağlamaz. Yaprak deliklerini, gölgeyi, iki görünümde pivotu, kaydet/aç ve yeniden dikimi ayrıca kontrol et.
- Çevrimdışı sentetik günlük testi geçti. Yerel 14 GLB çok malzemeli, açık MASK bildiren yok. RoadValley kütüphane kaynağı içermiyor. Yeni Windows derlemesiyle gerçek VEG modeli üzerinde kabul açık. Studio UI birimi Android kontrolünde OptiX başlığı gerektiriyor.

### Faz 8 — RayFusion RT Shadow ve taşınabilir BLAS önbelleği

**8A · Gölge için seçim**

- Görünen alıcıların dünya sınırlarını çıkar. Güneş için alıcı hacmini ışığa doğru sahne sınırına kadar genişlet. Yerel ışıkta alıcı ile ışık arasındaki hacmi menzil ve varsa spot konisiyle sınırla. Alan ışığında kaynak boyutunu hesaba kat. Belirsiz durumda daha geniş aday kümesini koru.
- 360° yakın halka dışındaki uzak gölge üreticilerini de sorgula. Kamera Hi-Z, frustum ve normal konisi RT için kesin eleme ölçütü olamaz. İlk sürümde tüm etkin ışıkların istediği en ince ayrıntıyı birleştir.
- Alıcı üzerindeki gölge kenarı sapmasını piksel cinsinden sınırla. Yakın temas, eğik ışık ve ince silüetlerde daha ayrıntılı kesit seç. Güvenilir hata sınırı bulunmayan nesneyi referans BLAS'ta tut. Sabit metre eşiklerini yalnız A/B deneyi için kullan.

**8A uygulama kaydı · 20 Aralık**

- Yerel ışıkta alıcı küresi ile kaynak küresinin ortak teğeti, genel ve bölgesel kapsül testini sıkılaştırır. İç içe kürelerde ve izdüşüm uçların dışındayken kapsül korunur. Alan ışığının uzun yarı köşegeni düzlem, menzil, koni ve bölge testlerine katılır. Boyut değişimi seçim önbelleğini yeniler. Geçersiz yarıçapta tüm adaylar korunur. Işın örneklemesi hâlâ merkezden yapılır.
- Varsayılan RT gölge LOD1 seçimi her etkin ışık için iki geometrinin etkileyebileceği alıcıların tamamını izdüşümde 0,5 piksel çapa sınırlar. Kaynak ve LOD aynı yerel kutuda kalmalı. Dünya küresini güneşte ışığın tersine, yerel ışıkta kaynağın boyutunu ve uzaklıkla büyümeyi içeren koni boyunca uzatır. Pozitif klip W ile iki uçtaki izdüşüm sınırları aradaki hacmi de kapsar. Alıcı yarıçapı yoksa, ışık geometriye çok yakınsa, W sıfırı geçiyorsa veya tek bir ışık sınırı aşarsa tam geometri korunur. Bu tutucu test büyük modellerin küçük kenar farklarını ölçmez. Uygun nesne sayısı sıfır olabilir.
- Yalnız tek opak malzemeli, sabit, doğrulanmış indeksli scatter LOD1 uygundur. Canlı malzeme, hareket, rüzgâr ve kaynak sürümü yeniden denetlenir. MASK, geçirgen yüzey, skinned geometri ve kartlar tam ayrıntıda kalır. Raster LOD ve ana sahne geometrisi değişmez.
- Süreç başlangıcında `RT_SHADOW_LOD_AB=0` tam ayrıntı, değişken yoksa piksel testi, `RT_SHADOW_LOD_AB=1` aynı malzeme güvenlik koşullarıyla 12 m / 96 px deneyi. Eski deneydeki bitki sadeleştirmesi artık yok.
- Çevrimdışı kontrol dört köşeyi, 12.000 yerel ışın ve 8.000 izdüşüm örneğini kapsar. Faz 8 sonunda aynı kamera ve rüzgârla üç modu ayrı süreçlerde ölç. Temas gölgesi, eğik ışık, yaprak delikleri ve kadraj dışı gölgeyi karşılaştır. FPS, GPU süresi ve AS belleğini birlikte kaydet.

**8B · AS oluşturma ve yayınlama**

**20 Aralık, ilk uygulama.** Tekrarlı sabit modellerde istek önce tam geometriyle karşılanır. Sonraki sahne güncellemesinde en çok bir eşzamanlı BLAS yapılır. Gölge önbelleği için ilk yerleşik bellek sınırı 64 MiB. Geçici yapım ve sıkıştırma belleği buna dahil değil. Tahsis hatasında aynı nesil tekrar denenmez. Ana BLAS listesine eklenen geçici son kayıt sıkıştırma tamamlandıktan sonra gölge önbelleğine devredilir. Özel TLAS adresi ve hit tablosu aynı seçimden gelir. Kaynak ve LOD sürümü, adresler, topoloji, malzeme ve sabit yapım biçimi eşleşmeli. Geçersiz kayıtlar bekleyen kareler tamamlanınca bırakılır. Özel LOD değişikliği ortak geometri imzasına girmez.

**20 Aralık, büyük yüzey deneyi.** Player başlamadan `RT_SHADOW_MESHLETS` değerini 8, 32 veya 128 seç. Değişken yoksa gruplama kapalı. `RT_SHADOW_LOD_AB=0` tam ayrıntı referansı için iki seçimi de kapatır. Karşılaştırmada LOD ayarını sabit tut. En az 4096 üçgenli tek malzemeli yüzeylerin gerçek indeksleri veya düz köşeleri yükleme sırasında Morton sırasına girer. Her yaprak en çok 64 köşe ve 124 üçgen içerir. Gruplar tam çözünürlüktedir. Dünya nesnesinde ilk dönüşüm, scatter için açık Static ilkesi aranır. Rüzgâr, simülasyon, skinning, değişmiş geometri, MASK ve geçirgen malzemeler gruplamaya girmez.

CPU planları sıralama payıyla süreç başına 32 MiB ile sınırlı. Özel BLAS'lar 64 MiB sınırını paylaşır. Yeni yapım öncesi geçici indeks, scratch ve olası sıkıştırma kopyası için de yer ayrılır. Hesap tampon boyutlarına dayanır. Sürücü tahsis yuvarlaması ve ayrı TLAS bu sınıra dahil değildir. Yüzey başına en çok 1024 grup, kare başına en çok 4096 ek TLAS girişi kullanılır. 120 güncelleme istenmeyen grup serbest bırakılır. Bir parça başarısız olursa tüm yarım kesit bırakılır. TLAS büyümesi başarısız olursa adresler ve opaklık kayıtları geri alınır. 240 seçim boyunca genişletme denenmez.

**Bağımsız sayfa yayını.** Mega-buffer içindeki her mesh kaydının kendi nesli vardır. Sıfır, yalnız raster kaynağını belirtir. Aynı içerik ve dönüşüm tekrar yüklendiğinde kayıt korunur. Yalnız dönüşüm değişirse sayfa nesli sabit kalır. Değişen geometri aktarımı tamamlanmadan yeni nesil görünmez. Eski okuyucular bitmeden alan tekrar kullanılmaz. Boyutu değişen kayıt boş alana taşınır. Önceki tanımlayıcıları pasif kalır ve alanı havuz sıfırlandığında geri kazanılır.

Gölge isteği raster planını ve sayfa neslini birlikte taşır. BLAS kaynağı tam çözünürlüklü raster geometrisidir. Sayfa değişimi, silme veya yeniden yükleme eski isteği geçersiz kılar. Bütün parçalar tamamlanınca yüzeye yayın numarası verilir. Özel TLAS ve hit tablosunun seçiminde bu numara ve sayfa nesli birlikte doğrulanır. Kare gönderimi boyunca havuz değişiklikleri kilitlenir. Her parça kaynak customIndex değerini kullanır. Opak hit kaydındaki sıfır malzeme adresi yerel üçgen numarasının kaynak indekslerine uygulanmasını engeller. Ortak TLAS ve taşma tablosu tam geometriyi korur.

**Kuyruklar.** Gruplama etkinse geçici grup indeksleri öncelikle ayrı aktarım ailesinde yazılır. Aynı aralık için bırakma ve edinme bariyerleri ile ikili semafor kullanılır. Aynı ailede ikinci kuyruk varsa yalnız semafor gerekir. Tek kuyrukta ve ek kuyruk oluşturulamadığında CPU tarafından yazılan tutarlı tampon kullanılır. BLAS, TLAS ve ışın sorguları ana kuyrukta kalır. Aktarım ve yapım senkron beklenir. Bu aşamada paralel hızlanma varsayılmaz. Başarısız BLAS yayımlanmaz, sıkıştırma gönderimi reddedilirse özgün BLAS korunur.

**Faz 8 sonu doğrulama.** RoadValley üzerinde kapalı, 8, 32 ve 128 seçenekleri için aynı kamera rotasında `rayfusion.shadow.blas_cache`, `rayfusion.shadow.blas_build`, `rayfusion.shadow.page_transfer`, `rayfusion.shadow.group_build`, TLAS girişleri, kutu örtüşmesi, izleme süresi, FPS, VRAM ve kare gecikmesini ölç. Seçili giriş sayısı ek grupları içerir, dışlanan sayı özgün yerleşimleri sayar. Yapım bittikten sonra kamerayı oynatıp gereksiz yeniden yapım olmadığını kontrol et. Bir LOD'u değiştir, diğerinin adresini koru. Alfa düzenlemesi, silme, kısmi yapım ve tahsis hatasını dene. Rüzgâr ve kart kenarlarını referansla karşılaştır. Vulkan senkronizasyon doğrulamasıyla tek kuyruk, aynı ailede iki kuyruk ve ayrı aileleri destekleyen donanımlarda dene. İki mesh yükle, birini yapım ortasında değiştir, havuzu sıfırla ve aynı anahtarı yeniden yükle. Karışık nesil, eski adres, sahiplik ve kullanım ömrü hatası olmamalı.

1. Yeni bir RT seçim modülü ve grup BLAS önbelleği kur. Küçük tekrarlı modellerde mesh/LOD başına BLAS paylaş. Büyük statik yüzeylerde uzamsal olarak yakın, birlikte değişen kümeleri paketle. 8/32/128 meshlet paketlerini yapım süresi, TLAS giriş sayısı, kutu örtüşmesi ve izleme maliyetiyle karşılaştır.
2. Anahtara geometri sürümü, grup kesiti, indeks düzeni ve opaklık/yapım bayraklarını kat. Instance dönüşümünü TLAS'ta tut. Yalnız dönüşüm değişirse BLAS'ı koru. Sabit topolojide izin verilen refit yolunu kullan. İndeks, sayı veya topoloji değişirse ilgili BLAS'ı yeniden kur. TLAS güncelleme koşulları sağlanmıyorsa yeniden oluştur.
3. Aktarım yazımı → AS yapım okuması → BLAS yazımı → TLAS yapımı → ışın okuması bağımlılıklarını açıkça kur. Farklı kuyruklarda sahiplik ve semafor geçişlerini doğrula. TLAS, hit tablosu ve sayfa neslini birlikte yayınla. Bütçe yetmezse hazır kaba kesiti veya önceki geçerli nesli koru. Silinen nesneyi eski nesilden geri getirme.
4. [RayFusionSceneAS.cpp](../../RayTrophiStudio/source/src/Viewport/RayFusionSceneAS.cpp) içindeki mesh ve instance imzalarını grup değişikliklerinden ayır. Gölge için daha kaba seçim ortak TLAS'taki probe ve yansımayı bozmasın. Önce ortak kesitte en yüksek kalite talebini karşıla. Ayrı gölge TLAS'ını ancak toplam süre ve bellek ölçümü desteklerse etkinleştir.
5. İkinci adımda alpha-cutout yaprakları UV, alfa eşiği, mip ve çift taraflılıkla doğrula. Rüzgâr deformasyonu, skinned mesh, saç ve prosedürel geometriler kendi mevcut yollarında kalsın. Raster impostor'ını gölge geometrisi olarak kullanma.

**8C · Referans görüntü ve kabul ölçümü, 20 Aralık**

**RoadValley, Player x64 Release 13:09:21.** RTX 3060 12 GiB, 1920×1080, Full önayarı, Hybrid RayFusion RT, başlangıç kamerası 73°, GPU rüzgârı ve bantlar açık. HUD ve kare sınırlaması kapalı. Önce kapalı/8/32/128, ardından ters sırada, her koşulda 20 adet bir saniyelik örnek alındı. Gizli pencerede sunum sayacı sıfır olduğu için FPS sütunları tanılama kapalıyken üretilen kareleri (`rendered_fps`) gösterir. VRAM iki tur sonu okumasıdır, tepe ölçülmedi. RT gölge süresi ilk turda ayrı 256 karelik GPU ölçümünden gelir.

| Grup | FPS 1 | FPS 2 | Ort. FPS | VRAM (MiB) | Özel BLAS (MiB) | RT gölge (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Kapalı | 73,19 | 68,09 | 70,64 | 1840,89–1842,28 | 0 | 1,70 |
| 8 | 64,46 | 64,11 | 64,29 | 1913,71–1915,47 | 14,48 | 3,24 |
| 32 | 66,02 | 66,84 | 66,43 | 1861,59–1863,35 | 15,49 | 2,99 |
| 128 | 61,70 | 62,23 | 61,97 | 1858,27–1860,22 | 15,22 | 2,45 |

**Karar.** Gruplama varsayılan kapalı kalsın. 32, gruplu seçeneklerin en hızlısı olsa da kapalıya göre ortalama %6 daha yavaş ve yaklaşık 21 MiB fazla kullanıyor. 128'in gölge aşaması gruplar arasında en ucuzuydu, toplam FPS en düşüktü. İlk turunda erken düşüşler görüldü. Saat hızları sabitlenmedi. Hiçbir koşul 90 FPS'ye ulaşmadı.

Yedi yüzeyde 8/32/128 sırasıyla 1170/295/77 özel BLAS ve 1163/288/70 ek TLAS girdisi üretti. Ayrı aktarım ailesi kullanıldı (`transfer_mode=2`). Kararlı pencerelerde ve ikinci turdaki koşul başına dört 90° dönüşte BLAS yapım sayısı artmadı, gölgeler etkin kaldı. Bekleyen veya başarısız yapım görülmedi. Vulkan doğrulama katmanları, zorlanmış hata ve bellek baskısı, sayfa değişimi, havuzun yeniden kullanımı, hareketli ışıklar ve uygun LOD1 örneği bu ölçümde sınanmadı.

**Görüntü.** Tam ayrıntı (`RT_SHADOW_LOD_AB=0`) ve her koşul için yarım saniye arayla iki kare incelendi. İğne yaprakların aralıkları, dallar ve kardaki temas gölgeleri korundu. Belirgin kart opaklaşması veya kayıp gölge görülmedi. Karda beneklenme sürüyor. Kapalı/8/32/128 için referansa ortalama mutlak RGB farkı 255 üzerinden 6,76/8,68/6,24/7,65, aynı koşulun iki karesi arasında 7,90/7,40/7,81/7,02, referansın kendi içinde 6,54 oldu. Rüzgâr zamanı kilitlenmedi ve kamera hafifçe oturdu. Bu ölçüm piksel eşitliğini kanıtlamaz.

**20 Aralık, Player açılışı düzeldi.** 12:46:41 sürümünde `Game::loadPlayerController` içinde 0xc0000409, 13:05:48 sürümünde ilk simülasyon karesinde `Paint::resolveSurface` içinde eski ScatterSource düzeniyle uyumlu okuma hatası görüldü. Player GameRuntime.obj ve SurfaceImpactPaint.obj değişen başlıklardan eskiydi. İki turda 9 ve 12 ilgili .cpp dosyasının yalnız zaman damgaları değiştirildi. SHA-256 aynı kaldı. Kullanıcının 13:09:21 artımlı x64 Release Player derlemesiyle her iki hata da kayboldu. Eski bağımlılık kayıtlarının neden eksildiği belirlenmedi.

**RoadValley canlı kontrolleri.** Full RT → Hybrid ve Full RT → Fast Raster → Hybrid geçişleri gerçek karelerle geçti. Tam ayrıntı referansında 36.224 kaynağın tamamı seçildi, 35.662 rüzgâr dönüşümü uygulandı. `rt_foliage_hier_wind_live.py --player` 35.698 bitki, 12 grup, 144 kayıt ve geçerli bake bildirdi. ss_hl_fir#0 gövde eğimi ortalaması iki pencerede 0,501° ve 0,559° oldu. Yay saati ilerledi, sıfırlanma görülmedi. `check_scatter_contact.py --player` 179 katı, 3.724 temas bölgesi ve 114 sahipli collider sayısının LOD kapatıldığında değişmediğini doğruladı. Deneme ayarları geri alındı.

Fast Raster 13 koşulunda her biri 1 saniye ısınma ve 2 saniye ölçümle tamamlandı. Başlangıç 72,43 gönderilen kare/sn, tekrarda süre farkı +0,37 ms. Rüzgâr açıkken bantların farkı −1,37 ms, bantlar açıkken rüzgârın farkı +1,30 ms. Bu kısa pencereler eğilim gösterir. RT karşılaştırmalarında rüzgâr ve bantlar açık kaldı.

- `RT_SHADOW_LOD_AB=0` artık gölge üreticisi elemesini ve alıcı derinliğine göre uzak ışınları ortak TLAS'a yönlendirmeyi de kapatır. Böylece referans, uzakta da rüzgâr dönüşümünü taşır. Normal modun uzak taşma yolu ortak sabit pozu kullanmaya devam eder. Geçiş bölgesindeki yaprakları özellikle karşılaştır.
- `check_rayfusion_shadow_alpha.py` indeksli UV, ters sarım, V dönüşümü, A/R kanalı, MASK için 0,5 ve kesirli dokulu opaklık için 0,1 eşiklerini denetler. RT mip 0 kullanır. Raster türevli mip ve kapsama düzeltmesi kullanır. Canlı kontrolde yaprak deliklerine, ince kenarlara ve gölge titreşimine bak.
- IPC `rayfusion.scene_as` ve Python `scene_as` aynı anlık veriyi döndürür. `shadow_group_width` süreç ayarıdır. `shadow_transfer_mode` 0 tek kuyruk, 1 aynı ailede iki kuyruk, 2 ayrı aileler anlamına gelir. `shadow_grouped_instances` gruplanmış özgün yerleşimleri, `shadow_extra_instances` ek TLAS girişlerini ve `shadow_group_pending` hazır grup bulamayan uygun yerleşimleri sayar. Son sayı başarısız nesilleri de içerebilir.
- `shadow_group_box_overlaps / shadow_group_box_pairs` etkin yerleşimlerde aynı yüzeyin nesne uzayındaki kutu çiftlerinin kesişme oranıdır. Sınır teması dahildir. Çift yoksa oran tanımsızdır. Bu oran doğrudan ışın süresini göstermez.
- `shadow_blas_bytes` özel BLAS tamponlarının toplamıdır ve `as_bytes` içinde zaten sayılır. `shadow_private_bytes` özel TLAS ve çalışma tamponlarını kapsar. `shadow_plan_reserved_bytes` süreçteki korumalı CPU rezervasyonudur. `shadow_blas_builds`, `shadow_blas_failures` ve `shadow_group_publications` sahne AS ömründe biriken başarılı özel yapım, başarısız deneme ve tamamlanan yüzey yayını sayılarıdır.

**Tek derleme sonrası kontrol**

1. Studio ile Player'ı x64 Release olarak derle. RoadValley üzerinde Hybrid RayFusion RT ve GPU rüzgârını aç. Harici terminalde `python -B scripts/test/rt_render_presentation_tiers_ipc.py --player --handoff` ile Full RT dönüşünü denetle.
2. Tam ayrıntı referansını ayrı süreçte al. Sonra `RT_SHADOW_LOD_AB` tanımsızken gruplama kapalı, 8, 32 ve 128 için aynı kamera, ışık ve rüzgâr koşullarında ayrı Player süreçleri kullan. Her süreçte `python -B scripts/test/bench_rayfusion_shadow.py --phase8 --warmup 5 --seconds 20` çalıştır. Araç açık Player'a bağlanır, ilk RT ve tanılama ayarlarını geri yükler. Son 20 saniyede tanılama ve GPU zamanlama kapalıyken sunulan FPS örneklerinin ortalamasını ve medyanını kaydeder.
3. JSON içindeki `samples[0].phase8` durumunu incele. `stable` yalnız sayaçların tutarlı ve yapım farkının sıfır olduğunu gösterir. `building` veya `incomplete` sürüyorsa yapım ve hata sayılarını kontrol et. `no_groups_exercised` durumunda yeterli büyüklükte uygun statik yüzeyle yeniden ölç. Eksik sayaç, geçersiz seçim ve RT kullanılamaması ayrı raporlanır. Görsel karşılaştırma yapılmadan varsayılan grup genişliğini değiştirme.

**Kabul** — Kamera arkasındaki ağaç, tepe ardındaki bina, hareketli güneş, spot, yakın temas ve yaprak testlerinde kayıp gölge yok. Yalnız kamera dönerken değişmeyen kesitlerde BLAS yapımı sıfır. Tek grup değişiminde ilgisiz BLAS'lar korunuyor. AS tahsisi başarısız olduğunda sahne eksilmeden referans yola dönüyor.

#### 19 Aralık 2026 · İlk gölge BLAS ve GPU rüzgâr paketi

- RoadValley'deki 36.224 giriş önceki 4.096 kayıt sınırını aşıyordu. Aynı sayıda yerleşim değiştiğinde üst sınır artık 65.536 giriş (4 MiB, komut başına 64 KiB). Yalnız iskelet pozu değiştiğinde aynı GPU instance dizisi ve scratch ile BLAS refit komutunun arkasına TLAS BUILD kaydedilir. Poz ve yerleşim birlikte değiştiğinde yalnız yerleşim yolu TLAS'ı yeniler. İlk kurulum, sayı değişimi veya kayıt reddi senkron yola döner.
- İlk A/B uygulamasında gölge açıkken uygun scatter kaynağı başına bir ek indeksli LOD1 BLAS paylaşılır. Yakın kutu kenarı 12 m ötesinde ve tahmini çap 96 pikselden küçükse gölge adresi ile indeks, konum, UV ve malzeme tablosu aynı karede değiştirilir. Bu ilk A/B eşiği alıcı üzerindeki hatayı henüz sınırlamıyor. Uygun seviye yoksa tam geometri korunur. Kart kullanılmaz. Ana TLAS, GI, yansıma ve akustik tam ayrıntıda kalır.
- Rüzgâr veya LOD değişimi gereken gölgelerde ayrı bir TLAS kurulur. Her kare değişmemiş temel matristen başlayan compute geçişi raster hiyerarşisinin güncel bitki açısını kök çevresinde uygular. Güneş ve yerel ışıklar aynı yapıyı sorgular. Gövde tek dönüşle yaklaşılır. Dal, yaprak ve kısa ot hareketi raster ayrıntısıdır. Eksik GPU tablosu veya gölge TLAS hatasında raster gölge yolu kullanılır. Ray query olmayan cihazlarda raster korunur.
- Bu işlem tam BLAS'ların yerine geçmediği için ek VRAM ve etkin kare başına gölge TLAS yapım maliyeti getirir. Gölge kapatıldığında önbellekler tekrar kullanıma hazır kalabilir. Eşik geçişlerinde kararlılık, bölgesel meshlet paketleri ve ortak bellek bütçesi henüz açıktır.

#### 19 Aralık 2026 · Işığa göre gölge TLAS seçimi

- Güncel perspektif kameranın iki piksel genişletilmiş görünüm hacmi, derinlik ön geçişinde gölge alabilecek noktaların üst sınırıdır. Derinlik okunmaz. Uzak düzlemle kesilmediği için boş pikseller ve örtülü alıcılar fazladan aday bırakabilir. Ortografik kamerada eleme yapılmaz.
- İç tarafı pozitif her P düzlemi için kutunun en büyük P değeri hesaplanır. Güneşte bu değer en az `t · n·D`, yerel kaynakta en az `t · P(kaynak)` olmalıdır. Tüm düzlemlerin izin verdiği ortak t aralığı güneşte ışın boyunca, yerel ışıkta [0,1] içinde aranır. Bir ışığın kabulü yeterlidir. Eğik güneşte yükseklik bölmesi yapılmaz. Yerel ışık menzili ve spot konisi ek sınır sağlar. Alan ışığında mevcut shader merkez ışını ve tek taraflı yayım esas alınır. Alan örneklemesi eklenirse hacim de genişletilmeli.
- Yalnız güvenilir scatter yerleşimleri elenir. GPU rüzgârında yerel kutunun kök çevresindeki tüm dönüşleri ve matrisin ayrı eksen ölçekleri kapsanır. İskelet, simülasyon havuzu, prosedürel kuyruk, diğer nesneler ve belirsiz sınırlar korunur. Her kare seçim yenilenir. Tüm kayıtlar elenirse bir kayıt tutulur.
- Özel TLAS BUILD ve compute gerçek sıkıştırılmış sayıyı kullanır. Edit.y özgün giriş sırası + 1, Edit.x bağımsız rüzgâr kaynağıdır. Hit tablosu özgün customIndex düzeninde kalır. Kapasite tepe değerini koruduğundan giriş azalması aynı oranda VRAM düşüşü anlamına gelmez.
- IPC `rayfusion.scene_as` ve Python `scene_as` için etkin karede `shadow_source_instances + shadow_extra_instances = shadow_selected_instances + shadow_excluded_instances` olmalı. `shadow_fallback_instances` seçilenler içinde test dışı korunan sayıdır. Benchmark her pencerenin başı, sonu ve farkını `shadow_selection` altında verir. Aynı karedeki kaynak ve seçilen değerlerini karşılaştır.
#### 19 Aralık 2026 · Önceki Release ölçümü ve sonraki paket

RoadValley, 1920×1080, Hybrid RayFusion RT. Önceki ışık hacmi seçimi başlangıçta 36.224 girişten 36.129'unu tuttu. 90°, 180° ve 270° yönlerinde sırasıyla 1.018, 439 ve 1.139 kaldı. İkinci ışıkla 90° yönünde 1.235 giriş seçildi. 20 saniyelik açık/kapalı pencerelerinde 21,82 / 85,17 FPS ve 13,92 / 10,96 ms GPU ortalaması ölçüldü. RT açıkken 412 kayıtlı ve 30 senkron TLAS yenilemesi oldu. 45 örnekte dört senkron geçişin tamamı 36.224 ↔ 36.225 değişimine denk geldi. Bu ölçüm tek başına FPS farkının nedenini belirlemez.

Ayrı bir başlangıç kontrolünde Full kalitede Hi-Z açıkken 10.487.072 üçgenin 2.500.346'sı tam geometri, 7.985.574'ü LOD, 1.152'si karttı. 11.603 yerleşim LOD kullandı, 14.791 örnek örtülmeyle elendi. Hi-Z kapalı anlık örnek 12.100.972, yeniden açık örnek 10.528.045 üçgendi. Full profil ek bütçe sınırlamasını kapatır. Ekran boyutuna göre LOD zinciri çalışır. Bu sayaçlar gönderilen üçgenlerdir, görünen piksel sayısı değildir.

**Toplu derleme bekleyen değişiklikler**

- Son senkron kurulum kapasitesine sığan ana TLAS yenilemesi aynı nesne üzerinde BUILD kaydeder. İlk büyüme, farklı sahip, yetersiz alan veya kayıt reddi senkron yola döner. GPU güncellemeleri CPU kopyasıyla karşılaştırılıp değişen aralıklara ayrılır. 32. aralıktan itibaren kalan kuyruk en çok 64 KiB komutlarla yazılır. Mesh öneki ve isim dizileri saklanır, saç ve prosedürel kuyruk yeniden kurulur. Havuz bulunmadığında akustik imzalar LOD ve prosedürel eklerden önceki sonuçları kullanır.
- Gölge shader'ı 4×2 ekran bölgesinin her birinde 8×8 grubun ilk pikselinden geçerli derinlik örneği alır. Bölge başına 128 adet 4 m kova kullanılır. Son kova 508 m ve ötesidir. Kare yuvasının mevcut fence beklemesi sonrası 8 KiB histogram okunur. En az 64 örnekte yüzde 97'nin düştüğü kovanın sonuna 12 m eklenir. En az bir bölge geçerliyse yetersiz veya doymuş bölgeler ana sahneye gider. Hiçbiri geçerli değilse veya kamera ortografikse derinlik sınırı kapalıdır. `shadow_receiver_radius` geçerli bölgelerin en büyük yarıçapını metre olarak verir.
- Kamera merkezli alıcı küresi her ışığa doğru süpürülür. Geçmiş histogram bir iş dağılımı tahminidir. Güncel piksel sınır dışındaysa binding 10 üzerinden aynı karede ana TLAS ve özgün tam çözünürlüklü hit tablosu kullanılır. Bu uzak yolda bitkiler ana sahnenin sabit pozundadır. Özel TLAS sayısı tüm ışınların maliyetini göstermez. Geçişte rüzgâr farkını kontrol et.
- Raster tarafta sabit göz noktasında ekran LOD kullanan örnekler için kaba Hi-Z kararsız kalırsa iki hücre paylı daha ince bölgede en çok 4×4 hücrenin tamamı sınanır. Boşluklar korunur. Uzakta derinlik payı standart Z hassasiyetine göre azalır. Bu karar gölge listesine aktarılmaz. Kullanıcının kalite profili değişmedi.
- Shader set 0 binding 10 ve 128 baytlık push içeriği değişti. Eski çalıştırılabilir dosyayı yeni RT gölge shader'larıyla kullanma. Windows derlemesinden sonra aynı kamerada ve 180° dönüşte yarıçapı, geçişteki gölgeleri, `perf.list` içindeki `rayfusion.tlas.placements` kapsamını (alt aşamalar dahil), yenileme farklarını ve Hi-Z açık/kapalı üçgenlerini karşılaştır. Kapasite 36.225'e ulaştıktan sonra yalnız 36.224 ↔ 36.225 geçişi senkron sayacı artırmamalı.

#### 19 Aralık 2026 · Beş adımlı optimizasyon paketi

1. Ana TLAS tek nesne kalır. Sabit scatter sınırları ve giriş sırası korunur. Yerleşim imzası değiştiğinde aynı sayıda, aynı maskeli ve aynı sıradaki en çok 256 hareketli kaydın yalnızca 48 baytlık dönüşümleri yazılır. Önceki dönüşümler GPU kuyruğunda kopyalanır. Vulkan UPDATE 60 kez uygulandıktan sonra bir BUILD ile ağaç yenilenir. Scatter hareketi, eksik eşleşme, saç, prosedürel kuyruk veya değişen görünürlük normal kurulum yoluna döner. Küçük hareket yolunda da doğrulama taraması ve GPU geçmiş kopyası sahne boyutuyla ölçeklenir.
2. Meshlet Hi-Z ikinci testi sabit gözde en fazla 4×4 hücreyi denetler. Scatter için ayrı yolda 2.048–1.000.000 üçgenli indeksli LOD1/2 ağları yükseklik sırasıyla sekiz bölüme ayrılır. Köşe kimlikleri korunur. İlk ve son görünür bölüm arasındaki tüm üçgenler kalır. Hiyerarşik rüzgârda gövde, dal ve yaprak hareketi sınıra eklenir. Bilinmeyen hareket veya kamera ötelemesi kısmi kesmeyi kapatır. Material Preview çizimlerinde çoklu dolaylı çizim ve sıfırdan farklı firstInstance gerekir. Android, eksik özellik, yetersiz tampon veya grup başına min(8.192, maxDrawIndirectCount) üzeri standart çizime döner.
3. Auto LOD için kaynak kutusunun dönüşüm sonrası dört karşıt köşe çifti kullanılır. Mesafe dört yarıçapı geçince en yakın nokta payıyla hesaplanan çap en çok %15 azalabilir. Custom, Off, kart ve tamamen eleme eşikleri korunur.
4. Bölge yan düzlemleri her etkin ışığın süpürme aralığıyla kesiştirilir. Kamera arkasındaki gölge kaynağı da bu aralığa girebilir. Her güncel piksel kendi bölgesinin sınırını denetler. Histogramın arkasındaki sekiz float için maskede 32 bayt ayrılır.
5. IPC ve Python `rayfusion.scene_as` üzerinden `tlas_patched_instances` ve `tlas_reused_instances` birikimli giriş sayılarını verir. `scatter_lod1_instances`, `scatter_lod2_instances`, `scatter_bands_skipped` ve `scatter_band_triangles_skipped` tamamlanan GPU yuvasındandır. `shadow_receiver_regions` etkin sınır sayısıdır. `shadow_receiver_samples` ve `shadow_overflow_samples` aynı geçmiş yuvada örneklenen alıcı ve ana sahneye yönlenen örnek sayısıdır. Bunlar ışın sayısı değildir. Benchmark `cpu_scope_delta` alanında iç içe CPU sürelerini verir. Tarama süresi yama süresini içerir. GPU zamanları kare ve aşama düzeyindedir.

**Toplu x64 Release sonrası kabul**

1. RoadValley Player, 1920×1080, Hybrid RayFusion RT, sahne ışıkları ve hiyerarşik GPU rüzgârı açıkken sabit kamera ile `python -B scripts/test/bench_rayfusion_shadow.py --seconds 20 --warmup 3` çalıştır. Betik açık/kapalı pencerelerini kaydeder ve ilk gölge ayarını geri yükler. Her pencerenin toplam GPU ortalama/p95, RT shadow, raster atlas ve CPU submit sürelerini birlikte karşılaştır.
2. IPC `rayfusion.scene_as` ve Python `scene_as` üzerinden `tlas_recorded_refreshes` ve `tlas_sync_rebuilds` farklarını izle. Sabit sayıda hareketli iskeletle ısınma sonrası senkron artış beklenmez. Kamera hareketi tek başına BLAS kurmamalı. `last_skin_tlas_ms` host kayıt süresidir. Yerleşim yoluna ertelenen işi ve GPU süresini kapsamaz.
3. RT hazırken rüzgârlı kadrajda `shadow_wind_instances` sıfırdan büyük olmalı. Referans koşuda `shadow_lod1_instances` ve `shadow_triangles_saved` sıfır kalmalı. Piksel modunda küçük opak modeli kamerayla aynı eksende aydınlat, sonra ikinci bir eğik ışık aç. İki durumda da MASK ve rüzgârlı modellerin LOD1 katkısı sıfır olmalı. Üçgen farkı yerleşim ağırlıklıdır, gerçek ışın testi sayısı değildir. `shadow_private_bytes` özel TLAS ve çalışma tamponlarını, `as_bytes` ek BLAS belleğini de kapsar.
4. Güneş ve spot altında gövde tabanının sabit, tepe gölgesinin salınımla aynı yönde olduğunu görsel kontrol et. Rüzgârı durdurup yeniden aç. Kamera arkasında kalan ağacı, eğik güneşi, alfa kesikli yaprakları ve yakın/uzak geçişi kontrol et. Vulkan doğrulamasında senkronizasyon, tampon ömrü veya descriptor hatası kabul edilmez.

#### 19 Aralık 2026 · Beş adım sonrası canlı Player kontrolü

RoadValley, RTX 3060, Full, Hybrid RayFusion RT, doğal 1920×1080, TAA ve FSR kapalı, 35.698 bitki, 12 rüzgâr grubu. Başlangıçta FSR Balanced 1129×635 kullanan ilk koşu karşılaştırma dışı. Yerel ham raporlar `docs/dev/.captures/shadow_release_28784.json` ve `shadow_native_29364.json`. Her gölge durumu için 3 s ısınma ve 20 s örnekleme. GPU süreleri son 256 kareden, üçgenler iki sürümde de Player frame.visible_triangles ortalamasından.

| Ölçüm | Önce | Sonra |
|---|---:|---:|
| RT açık FPS | 21,82 | 40,00 |
| RT kapalı FPS | 85,17 | 52,26 |
| RT açık GPU ortalama / p95 ms | 13,92 / 14,66 | 18,67 / 19,02 |
| RT kapalı GPU ortalama / p95 ms | 10,96 / 12,18 | 18,03 / 19,79 |
| RT açık ana çizim / RT gölge ms | 6,77 / 2,44 | 12,21 / 1,63 |
| RT açık backend CPU ms | 34,85 | 14,55 |
| RT kapalı kare yuvası bekleme ms | 2,16 | 7,04 |
| RT açık kayıtlı / senkron yenileme | 412 / 30 | 803 / 0 |
| RT açık gönderilen üçgen | 10.568.321 | 8.344.396 |
| Pencere sonunda gölge girişleri | 36.130 / 36.225 | 3.636 / 36.225 |

773 küçük yamada 8.489 dönüşüm yazıldı. Tarama yama dahil 3,00 ms, yama 0,064 ms, gölge tablolarını hazırlama 5,10 ms. Sekiz bölge, 84 m azami sınır, 29.824 örnekten 318 ana sahneye taşma. Son karede 939.523 üçgen kısmi örtülmeyle elendi. Özel TLAS kapasitesi 12.208.511 baytta kaldı.

90°, 180°, 270° tek ışıkta 765, 430, 640 giriş kaldı. 90° ayrı kontrolde 180 m menzilli geçici nokta ışığıyla 760 → 26.267, ışınlar 2.073.600 → 4.147.200. Işık geri yüklendi. Rüzgâr dururken Hi-Z açık/kapalı RGB karşılaştırmasında hareketli silah dikdörtgeni (x 1000–1619, y 700–1079) dışarıda bırakıldı. Dört ana yönde fark sıfır, 20° yönünde 95 pikselde en fazla 4/255 kanal farkı. Bu aynı sürümde örtülme testi. Önceki sürümle piksel eşitliği ve hareketli gölge geçişleri doğrulanmadı.

RT kapalı kısa tekrar testinde Hi-Z kapatılınca 53,1 → 41,1 FPS düzeyine geriledi. Hi-Z açıkken GPU rüzgârı açık/kapalı/açık ana çizim 12,84 / 7,09 / 11,91 ms. Rüzgârı kapatmak geometri sayısını da değiştiriyor. Öncelik aynı rüzgâr ve kamera ile parçalı dolaylı çizimi bağımsız açıp kapatarak ana çizim gerilemesini ayırmak. Bu testler tek başına kök nedeni kanıtlamıyor.

#### 19 Aralık 2026 · Fast Raster maliyetlerini ayırma

Önceki 85,17 FPS referansı Hybrid modunda RT gölgeler kapalıyken alınmıştı. Aynı son derlemede Fast Raster sorgusuz 51,00 ve 51,28, IPC sorgularıyla 51,05 kare/s gönderdi. Hybrid gölgeler kapalı tekrarları sırasıyla 51,63, 51,98 ve 51,81. Bu deney IPC okuma yükünü sınar. Raster zaman damgaları tüm koşullarda açıktı. Pencere sunum sayacı bu tekrarda sıfır döndüğü için gönderilen kare hızı kullanıldı.

Yeni paket için IPC `rayfusion.raster_controls` ve `rayfusion.set_raster_controls`, Python `rt.rayfusion.raster_controls()` ve `rt.rayfusion.set_raster_controls(gpu_timing=True, diagnostics=False, bands=False)` aynı süreç ayarlarını kullanır. Üç boolean zorunludur. Ayar değiştiğinde zaman penceresi sıfırlanır. Projeye kaydedilmez.

- `gpu_timing` başlangıçta açık. Kapatıldığında raster query reset, GPU zaman damgaları ve sorgu okuması atlanır. CPU süreleri ve cihaz kaybı işaretleri korunur. Kamera RT ölçümü ve simülasyon sayaçları bağımsızdır.
- `diagnostics` başlangıçta kapalı. Ek bölüm sayısı, gölge taşma örnekleri ve scatter toplamlarının CPU taraması isteğe bağlıdır. Kapalıyken scene_as içindeki scatter sayaçları ve taşma için sıfır ölçüm olarak yorumlanmamalı. LOD seçimi, görünür üçgen muhasebesi ve gölge doğruluğu için gereken veriler çalışır. RT gölge kıyaslaması tanılamayı geçici olarak açar.
- `bands` başlangıçta kapalı. Standart çizim özgün indeks sırasını ve LOD başına tek dolaylı komutu kullanır. Hi-Z, Auto LOD ve rüzgâr sürer. Uygun masaüstü ağlarında anında geçiş için ikinci sıralı indeks aralığı eklenir. Ek bellek uygun üçgen başına 12 bayttır. Bu aralıkta bölüm içindeki kaynak sırası korunur. Yetersiz bellek, Android veya desteklenmeyen cihazlarda tek aralık geçerlidir. Aynı karede komutları temizleme, GPU üretimi ve tüketimi aynı ayarı okur.

**Toplu x64 Release sonrası ölçüm**

RoadValley başlangıcında 1920×1080, Full, sürekli, pacing 0, görüntü yakalama kapalı ve pencere önde olmalı. `python -B scripts/test/bench_raster_costs.py --seconds 5 --warmup 2` komutu Fast Raster, TAA kapalı ve Hi-Z açıkken 13 pencere kaydeder. Her rüzgâr × parçalı çizim birleşimi için ölçümsüz, zaman damgalı ve tanılama eklenmiş koşullar vardır. Son tekrar başlangıç hızındaki kaymayı gösterir. Ölçüm içinde IPC sorgusu yapılmaz. Gönderim hızı, varsa sunum hızı, kaynak beklemeleri ve zaman damgalı koşullarda GPU aşamaları ayrı kaydedilir. GPU özeti en fazla son 256 karedir. Pozitif ms farkı ek maliyettir. Rüzgâr sınırları ve bölüm seçimi üçgen sayısını da değiştirir. Farklar o yolun toplam etkisidir. Görüntü karşılaştırmasını ölçüm dışında, rüzgâr dururken aynı beş açıda tekrarla. 85 FPS hedefi için rüzgâr açık yeni varsayılanı ve eski Hybrid RT gölge kapalı koşulunu ayrı ölç.

#### 19 Aralık 2026 · Player 20876 canlı sonuçlar

RTX 3060, RoadValley başlangıç kamerası, doğal 1920×1080, Full, TAA ve FSR kapalı, Hi-Z açık. Fast Raster matrisinde koşul başına 2 saniye ısınma ve 5 saniye ölçüm yapıldı. Gönderim sütunu tam pencereyi kapsar. Son sunum sütunu pencere sonundaki kısa Player örneğidir.

| Koşul | Rüzgâr | Parçalı | GPU süresi ölçümü | Tanılama | Gönderim FPS | Son sunum FPS |
|---|---|---|---|---|---:|---:|
| 1 | açık | kapalı | kapalı | kapalı | 83,53 | 83,16 |
| 2 | açık | kapalı | açık | kapalı | 82,95 | 83,20 |
| 3 | açık | kapalı | açık | açık | 80,60 | 82,96 |
| 4 | açık | açık | kapalı | kapalı | 60,42 | 45,68 |
| 5 | açık | açık | açık | kapalı | 66,40 | 79,15 |
| 6 | açık | açık | açık | açık | 85,73 | 85,53 |
| 7 | kapalı | açık | kapalı | kapalı | 97,40 | 94,85 |
| 8 | kapalı | açık | açık | kapalı | 97,49 | 97,89 |
| 9 | kapalı | açık | açık | açık | 97,69 | 98,26 |
| 10 | kapalı | kapalı | kapalı | kapalı | 90,31 | 90,24 |
| 11 | kapalı | kapalı | açık | kapalı | 90,40 | 90,12 |
| 12 | kapalı | kapalı | açık | açık | 90,31 | 93,15 |
| 13 | açık | kapalı | kapalı | kapalı | 82,55 | 82,58 |

4 ve 5 numaralı koşullarda dalgalanma görüldü. Rüzgâr ve parçalı çizim açık ayrı tekrarda zaman damgaları kapalı 6 saniyede 86,99 FPS, açık 20 saniyede 86,92 FPS sunuldu. 20 saniyede 70 sunum örneği 86,75–87,06 aralığındaydı. Fast Raster varsayılanı 20 saniyede 82,39 FPS. Gönderilen üçgen ortalaması parçalı çizimle 9,48 milyondan 8,52 milyona indi. Kısa matrisin ilk ve son ölçümsüz normal çizim ortalamasına göre zaman damgası farkı +0,013 ms. İlk iki dalgalı pencere ek sayaç maliyetini tek başına açıklamıyor.

Hybrid modunda RT gölge kapalı 20 saniyelik sunum ortalamaları eski referansta 85,17, gerileyen sürümde 52,26, bu derlemede normal çizimde 82,18 ve parçalı çizimde 86,78 FPS. Son 256 karede ana çizim 11,92 → 5,87 → 5,58 ms. RT gölgeler açık normal çizimde 39,90 FPS, GPU ortalaması 12,04 ms, 812 kayıtlı ve 0 senkron yenileme. 36.224 girişten 3.635 gölge girişi kaldı.

Fast Raster kalite kontrolünde rüzgâr durduruldu ve hareketli silah dikdörtgeni dışarıda bırakıldı. Parçalı ile normal çizim arasında 0°, 20°, 90°, 180° ve 270° için değişen RGB piksel sayıları 310, 690, 64, 0, 0. En yüksek kanal farkı 20° açıda 70/255. Bu açıda 16 seviyeyi aşan 25 piksel vardı. Yakın incelemede belirgin silüet kaybı görülmedi. Hareketli geçişler için eşdeğerlik kanıtı değildir. Kamera ve ayarlar geri yüklendi. Parçalı çizim hâlâ varsayılan olarak kapalı.

Yerel ham veriler `docs/dev/.captures/` altında `raster_costs_20876.json`, `fast_default_20876.json`, `repeat20876.json`, `shadow_native_20876.json` ve `quality_20876.json` dosyalarında.

#### 19 Aralık — PC varsayılanı ve RT hazırlığı, toplu derleme bekliyor

- PC açılışında parçalı LOD isteniyor. Android ve web varsayılanı değişmedi. Hi-Z, çoklu dolaylı çizim, ilk instance desteği ve tampon sınırı denetimleri korunuyor. Uygun olmayan çizimler tek komutla çalışıyor. LOD mesafe ve ekran boyutu eşikleri aynı.
- TLAS için ağ anahtarları, sıralı yerleşim imzası ve değişen satırlar tek geçişte toplanıyor. Akustik ortam imzası ilk simülasyon yuvasına kadar ortak öneki kullanıyor. Tam kurulumda ters raster eşlemesi ve ardışık ağ bilgisi saklanıyor. Her karede güncel dönüşüm, maske ve ağ adresleri okunuyor.
- Gölge seçiminde önce ışığın süpürdüğü hacim sınanıyor. Geçen adaylar için düzlem desteği bir kez, bölge eğimleri ışık başına bir kez hesaplanıyor. Rüzgâr zarfı aynı taramada yalnızca aynı pivot kaydı ve yerel sınırlar için paylaşılıyor. Her yerleşimin dünya dönüşümü ayrı uygulanıyor. Kamera arkasındaki etkili gölge kaynakları için ışın aralığı ve derinlik taşmasında tam sahne sorgusu korunuyor.
- Gölge hit tablosunun LOD ve tam geometri bölümleri ayrı karşılaştırılıyor. Giriş sayısı değişince ikinci bölüm yeni konumuna tam yazılıyor. GPU tampon düzeni, shader ve push sabitleri aynı.
- Önceki RoadValley RT açık normal çizim örneği 39,90 FPS. 812 çağrıda ortalama hazırlık 4,953 ms ve dinamik tarama 2,999 ms. Yeni ölçümde `rayfusion.shadow.select` hazırlığın, `rayfusion.tlas.placement_scan` ise `signature_ms` değerinin içinde. Bunları iki kez toplamayın. Eski imza ve dinamik tarama toplamını yeni imza ve ayrı yama maliyetiyle aynı kare sayısında karşılaştırın. Tam kurulum sayısını ve `rayfusion.tlas.resolve_hits` süresini ayrıca izleyin.
- Toplu x64 Release sonrası RoadValley 1920×1080 için 13 koşulu, 20 saniyelik RT açık normal ve parçalı çizimi, beş sabit açıyı ve hareketli kamera geçişini tekrarlayın. Gölge sayısı, alfa kesimli yapraklar, rüzgâr, kamera arkası ve derinlik taşması ayrıca kontrol edilmeli. Yeni FPS ve görsel sonuç henüz yok.
- Güncel çoklu ışık ve gölge sözleşmeleri geçti. Eski `audit_rt_shadow_pass.py` 12 uyuşmazlık bildiriyor. Örneğin tek ışık tüketimi ve 112 bayt bekliyor. Güncel yol ışık maskesi ve 128 bayt kullanıyor. Bu turdaki tablo aktarımını çıkarmak aynı denetim sonucunu verdi.

#### 19 Aralık — Player 3652 canlı kontrolü

RoadValley, Full 1920×1080, sürekli çizim, pacing 0, Hi-Z açık, TAA kapalı. İlk hareketli kamera denemesi dışarıda bırakıldı. 2 sn ısınma ve 5 sn örnekleme ile gönderilen FPS aşağıda. Açık 1, kapalı 0. Kısa pencerelerde dalgalanma var.

| Koşul | Rüzgâr | Parçalı | GPU zamanı | Tanılama | Önce | Yeni |
|---|---|---|---|---|---:|---:|
| 1 | 1 | 0 | 0 | 0 | 83,53 | 87,00 |
| 2 | 1 | 0 | 1 | 0 | 82,95 | 86,60 |
| 3 | 1 | 0 | 1 | 1 | 80,60 | 83,40 |
| 4 | 1 | 1 | 0 | 0 | 60,42 | 90,71 |
| 5 | 1 | 1 | 1 | 0 | 66,40 | 88,65 |
| 6 | 1 | 1 | 1 | 1 | 85,73 | 87,72 |
| 7 | 0 | 1 | 0 | 0 | 97,40 | 80,70 |
| 8 | 0 | 1 | 1 | 0 | 97,49 | 94,40 |
| 9 | 0 | 1 | 1 | 1 | 97,69 | 80,34 |
| 10 | 0 | 0 | 0 | 0 | 90,31 | 85,40 |
| 11 | 0 | 0 | 1 | 0 | 90,40 | 91,23 |
| 12 | 0 | 0 | 1 | 1 | 90,31 | 88,72 |
| 13 | 1 | 0 | 0 | 0 | 82,55 | 86,12 |

20 sn sunum ortalamalarında Fast Raster parçalı 86,92 → 90,79 FPS, 8,47 milyon üçgen. Hybrid RT kapalı normal 82,18 → 84,42 ve parçalı 86,78 → 90,49 FPS. RT açık normal 39,90 → 41,20 FPS, GPU 12,04 → 11,27 ms. Yeni parçalı RT 43,07 FPS, GPU 10,78 ms. Bu üç RT örneğinde son sayaç 36.224 kaynaktan 3.635 seçili, 84 m, 8 bölge. Yeni normal/parçalı kayıtlı yenilemeler 832/880, senkron yenileme yok.

Normal RT hazırlığı 4,953 → 3,508 ms (−%29,2), parçalı 3,485 ms ve bunun 2,917 ms kısmı seçim. Yama çağrısı 0,112 → 0,053 ms. Önceki 2,999 ms dynamic_scan yamayı içeriyor, imzayı içermiyor. Eski son imza örneği 2,614 ms. Yeni placement_scan ortalamaları 5,570 ve 5,523 ms imza içinde, yama ayrı. Toplam TLAS kazancı doğrulanmadı. Normal çizimde 30 tam yerleşim yenilemesinin çağrı ortalaması 7,67 → 9,26 ms.

İlk parçalı RT penceresinde sunum yaklaşık 41'den 48 FPS'ye çıktı. Kamera turu sonrası tanılama kapalı 49,38 FPS, birleşik tarama 5,506 ms, 61 imza örneği ortalaması 5,729 ms. Tanılama açık tekrarda 53,04 FPS, 36.225 kaynaktan 3.888 seçili. Fark tek bir ayara yüklenemez.

Kalite için aynı derlemede 0°, 20°, 90°, 180°, 270° açılarında rüzgâr kapalı normal/parçalı/normal çekildi. Hareketli silah için x≥670 ve y≥590 bölgesi hariç ilk iki çekim arasında değişen piksel sayıları Fast 769/628/62/0/0 ve RT 473/563/235/0/0. Kanal farkı 16'yı aşan en fazla 39 ve 31 piksel. Örneklerde belirgin silüet kaybı görülmedi. RT gölgelerde kar üzerinde ince benekler var. Rüzgârlı dönüşte 18/18 örnekte RT hazır. Her karede eşdeğerlik veya eski derlemeyle piksel eşitliği sınanmadı. Kamera ve seçenekler geri yüklendi.

Yerel ölçümler `docs/dev/.captures/` altında `raster_costs_3652.json`, `shadow_native_3652.json`, `shadow_bands_3652.json`, `fast_bands_3652.json`, `default_rt_3652.json`, `rt_repeat_3652.json` ve `quality_3652.json`.

#### 19 Aralık — Statik bitki aralıkları, gölge hücreleri ve RT görünürlük filtresi

- Yerleşim taraması değişmeyen ardışık statik scatter satırlarının imzasını, ağ anahtarlarını ve görünür satır sayısını saklıyor. Dönüşüm, kutu, görünürlük, rüzgâr politikası ve liste yenileme yolları önbelleği geçersiz kılıyor. Dinamik nesneler ve simülasyon yuvaları her taramada okunuyor. Akustik doğrulaması güncel satırları ayrıca okuyor. Yeni statik yerleşim yazıcıları da RayFusionScatterRevision.h içindeki geçersiz kılma çağrısını yapmalı.
- Gölge seçimi ağ başına 16 m XZ hücreleri kullanıyor. Hücre sınırı bitkilerin tüm dönme zarfını içeriyor. Tek bir etkin ışıkla dahi kesişme olasılığında tekil testler korunuyor. Kaynak sırası mesh.firstInstance + j, hit sırası özgün customIndex. Belirsiz sınır ve iskeletli geometri toplu eleme dışında. Rüzgâr tablosu, modu veya kaynak sırası değişirse ilgili seçim verisi yenileniyor.
- RT görünürlüğü her ışık için ayrı filtreleniyor. Sekiz komşunun karşılıklı çiftlerinde derinlik sürekliliği aranıyor. Tekil benekler daha güçlü, bağlantılı gölge kenarları daha zayıf yumuşatılıyor. Yeni ışın, geçmiş kare veya descriptor gerekmiyor. Altı fragment SPV Vulkan 1.2 için derlendi, spirv-val ve iki dağıtım dizininde dosya özeti karşılaştırması geçti.
- Çevrimdışı sentetik kapsül deneyi 35.698 giriş, 1.600 hücre, 8.572 tekil sınama ve referansla aynı 7.446 aday verdi. Bu sayılar RoadValley ölçümü değildir. Gizli ve hariç satırlar, havuzlar, eğimli yüzey, ince dal, tekil benek, gökyüzü ve derinlik sıçraması ayrıca sınandı.
- Toplu x64 Release sonrası önceki 5,52 ms placement_scan ve 2,92 ms shadow.select ile aynı kamerada kıyaslayın. scatter_refresh ve build_cells alt süreleri ana kapsama dahil. Statik sahnede sürekli yeniden kurulum olmamalı. 13 koşul, RT açık normal ve parçalı 20 sn, beş açı, rüzgârlı dönüş, arka ışık, gölge kenarları ve kar üstünde benekler kontrol edilmeli. Filtrenin ana çizim GPU maliyeti ve hareketli görüntü sonucu henüz ölçülmedi.

#### 19 Aralık — Player 23440 canlı kontrolü

RoadValley Full 1920×1080, Hi-Z açık, TAA kapalı, sürekli, pacing 0. Her koşul 2 sn ısınma ve 5 sn ölçüm. 1 açık, 0 kapalı. Aşağıda gönderilen FPS, uzun koşulda sunum ortalaması kullanıldı.

| Koşul | Rüzgâr | Parçalı | GPU zamanı | Tanılama | 3652 | 23440 |
|---|---|---|---|---|---:|---:|
| 1 | 1 | 0 | 0 | 0 | 87,00 | 89,60 |
| 2 | 1 | 0 | 1 | 0 | 86,60 | 88,45 |
| 3 | 1 | 0 | 1 | 1 | 83,40 | 88,53 |
| 4 | 1 | 1 | 0 | 0 | 90,71 | 84,73 |
| 5 | 1 | 1 | 1 | 0 | 88,65 | 96,49 |
| 6 | 1 | 1 | 1 | 1 | 87,72 | 94,90 |
| 7 | 0 | 1 | 0 | 0 | 80,70 | 103,07 |
| 8 | 0 | 1 | 1 | 0 | 94,40 | 103,00 |
| 9 | 0 | 1 | 1 | 1 | 80,34 | 103,87 |
| 10 | 0 | 0 | 0 | 0 | 85,40 | 93,60 |
| 11 | 0 | 0 | 1 | 0 | 91,23 | 94,00 |
| 12 | 0 | 0 | 1 | 1 | 88,72 | 97,49 |
| 13 | 1 | 0 | 0 | 0 | 86,12 | 92,70 |

20 sn sunum ortalamaları, önceki → yeni FPS

- Fast Raster parçalı 90,79 → 97,08. Hybrid RT kapalı normal 84,42 → 84,50 ve parçalı 90,49 → 97,19.
- RT açık tanılama etkin normal 41,20 → 65,42 ve parçalı 43,07 → 73,35. Önceki son sayaçlar 36.224/3.635, yeni normal 36.225/3.973 ve parçalı 36.224/3.759 kaynak/seçilen. İki yeni pencerede 1.370 ve 1.468 kayıtlı yenileme, sıfır senkron kurulum. Sahne hareketli, yük birebir eşit değil.
- RT açık parçalı, tanılama kapalı 49,38 → 80,35 FPS (+%62,7). 67 sunum örneği 79,41–81,36 FPS. GPU 10,74 → 10,56 ms. Görünür üçgen 8,46 → 8,32 milyon. placement_scan 5,506 → 0,109 ms, imza ortalaması 5,729 → 0,200 ms. prepare_tables 3,518 → 1,778 ms, bunun içindeki select 2,936 → 1,103 ms. Dinamik yama 0,053 → 0,040 ms. Daha seyrek tam yerleşim çağrısı 9,49 → 10,50 ms. Birbirini içeren süreler toplanmamalı.
- Beş açıda (0°, 20°, 90°, 180°, 270°) rüzgâr kapalı normal/parçalı/normal kıyası, hareketli silah alanı dışarıda. Fast Raster ilk iki karede değişen piksel 615/656/64/0/0, RT 638/1002/61/0/0. RT açık en fazla 41 pikselde kanal farkı 16'yı geçti. Belirgin dal kaybı gözlenmedi. Rüzgârlı dönüşte 18/18 RT hazır. Bu test her karede titreşimsizlik garantisi vermez.
- Aynı EXE'nin geçici kopyasında filtresiz ve filtreli fragment varyantlarıyla 0° A/B. Ana kurulumla geçici kopyanın genel parlaklığı farklı olduğu için ikisi de aynı geçici ortamda çekildi. Kaya kontrol alanı ortalaması 140,02 → 140,03. Sekiz komşunun en az yedisinden aynı yönde 32/255 üzeri parlaklık farkı bulunan tekil pikseller iki kar alanında 61 → 0 ve 24 → 0, toprakta 12 → 0, kontrol alanında 2 → 2. Gölge kenarları biraz yumuşadı, dallar ayırt ediliyor. Tekil benek sonucu bu bölgeler ve eşik için geçerli.
- Yerel JSON ölçümleri `docs/dev/.captures/*23440.json` içinde. Geçici görüntüler ve test kopyası kaldırıldı. Release Player başlangıç ayarlarıyla yeniden açıldı.

#### 19 Aralık — Full RT dönüşü ve Hybrid 90 FPS hedefi, x64 Release bekliyor

- RoadValley açık oturumda 608 doğrudan RT karesinden sonra istenen ve etkin katman Hybrid, hardware_rt ve ray_query doğru, gölge isteği açık bulundu. scene_as hazır değildi. BLAS listesi hâlâ render yoluna aitti. Gölge sayacı sıfır ve üç raster kaskadı açıktı. Windows Player artık Rendered modundan çıkıp RayFusion kaynaklarını geri alırken GPU işlerini bitirip Full RT TLAS ve BLAS listesini serbest bırakıyor. Ödünç geometri, dokular ve ayrı Studio render aygıtı korunuyor. Bu bekleme yalnızca mod geçişinde.
- Tekrarlayan iki yerleşim için bir önceki yoğun sıra saklanıyor. Ek CPU belleği karşılığında dinamik satırlar yeniden doğrulanıyor ve güncel dönüşümler okunuyor. Değişen giriş sayısı Vulkan BUILD kullanmaya devam ediyor. Önbellek uymazsa tam yol çalışıyor. Saç, prosedürel ekler ve atlanmış ağlar için bu kestirme kapalı. Akustik ortam ağ anahtarları statik aralıklardan alınıyor.
- Gölge hücrelerinde tam kamera matrisi, göz konumu, çözünürlük, odak, alıcı yarıçapı, sekiz sınır ve etkin ışıklar karşılaştırılıyor. Değişmeyen seçimlerde güncel raster yuvasından customIndex ve BLAS adresleri tekrar çözülüyor. Kamera hareketinde önceden hesaplanan LOD merkez ve çapları kullanılıyor.
- Fragment aşaması etkin ışık bitlerini sıra koruyarak geziyor. Tam gölgeli doğrudan ışıkta lobe hesapları atlanıyor. Sekiz komşu ile merkez aynı gölge bitine sahipse filtre sonucu doğrudan kullanılıyor. Alfa dokusu gerekmeyen adaylarda barycentrik okuma ertelendi. Altı fragment ve iki compute varyantı Vulkan 1.2 için doğrulandı ve kaynak ile x64 Release dizinlerine dağıtıldı.
- Yeni Player ile RoadValley üzerinde `python -B scripts/test/rt_render_presentation_tiers_ipc.py --player --handoff` doğrudan Full RT karelerini, Hybrid dönüşünü ve Fast Raster üzerinden dönüşü doğrular. Çevrimdışı test aynı akışta takılı BLAS sahipliğini taklit eder. Canlı geçiş, 13 koşul, tanılama kapalı 20 sn RT ortalaması, karlı zeminde benekler, dal silüetleri ve hareketli kamera henüz doğrulanmadı. Önceki referans 80,35 FPS, tam yerleşim 10,50 ms/çağrı, gölge seçimi 1,103 ms. perf.list içindeki roster_hit ve selection_miss sayıları önbellek davranışını gösterir.

### Faz 9 — RayFusion GI, yansıma ve tam RT

**9A · Işın isabeti ve materyal doğruluğu**

- Önce LOD0 ile eşdeğerliği kanıtla. TLAS instance kimliği, BLAS geometri indeksi ve yerel primitive indeksinden sürümlü grup kaydına git. Oradan gerçek indeks aralığına, konum, UV, normal, teğet ve materyale eriş. Sadeleştirilmiş üçgenin kendi özniteliklerini sakla. Kaynak üçgen numarasını doğrudan kullanma.
- [Probe izleme](../../RayTrophiStudio/source/shaders/rayfusion_probe_trace_beta.comp), [bounce](../../RayTrophiStudio/source/shaders/rayfusion_probe_bounce.glsl), gölge aday testi ve [tam RT hit](../../RayTrophiStudio/source/shaders/closesthit.rchit#L963) aynı eşlemeyi kullansın. Yerel ve global indeks karışmasını renkli üçgen/UV/malzeme testleriyle yakala. Kesit değişince etkilenen probe ve geçmiş örneklerini geçersiz kıl.
- Keskin yansıma ve kırılmada ekran dışı ayrıntıyı koru. Kaba GI için daha yüksek hata toleransını ayrı deneyle ölç. İlk sürümde kamera, gölge ve ikincil ışın taleplerini tek tutarlı RT kesitinde birleştir. Aynı TLAS'ta ışın başına otomatik LOD değişimi varsayma.

**9B · Tam RT ve birikimli render**

1. [RuntimeSceneViewer::rebuildDirectRtGeometry](../../RayTrophiStudio/source/src/Core/RuntimeSceneViewer.cpp#L1181) girişinden [VulkanBackendAdapter::updateGeometry](../../RayTrophiStudio/source/src/Backend/VulkanBackend.cpp#L11437) ve `uploadTriangleMeshIndexed` yoluna kadar uygun statik varlıkları ayır. Yeni seçim ve AS mantığını odaklı modüllerde tut. Büyük dosyalara yalnız çağrı ekle. Saç ve diğer mevcut TLAS kayıtlarını koru.
2. Önce [raygen](../../RayTrophiStudio/source/shaders/raygen.rgen) birincil görünürlüğünü, ardından gölge, yansıma, kırılma ve çoklu sıçramayı sabit tohumla ayrı doğrula. İnce cam, iç içe yüzey, emissive üçgen ve malzeme sınırlarını test et. Işık örnekleme tablosu değişen üçgen alanı ve kimliğiyle eşleşene kadar emissive mesh'i özgün geometride tut.
3. Etkileşimli önizlemede sayfa akışına izin ver. Kesit değişirse güvenli ilk sürümde birikimi sıfırla. Nihai render için varsayılan özgün geometriyi koru. İsteğe bağlı sınırlı bellek modunda seçilen kaliteyi önceden yükle, kare boyunca kesiti sabitle. Sığmıyorsa gereken belleği bildir. Sessiz kalite düşüşü yapma.
4. Vulkan dışındaki tam RT yolları mevcut geometriyi kullanmaya devam etsin. Ortak varlık biçiminde cihaz adresi veya sürücüye özgü AS saklama.

**Kabul** — LOD0 referansında hit/miss, nesne, malzeme ve UV eşleşiyor. Ekran dışı ayna nesnesi kaybolmuyor. Sabit render boyunca kesit nesli değişmiyor. Değişen sahnede eski örnekler yeni görüntüye karışmıyor.

### Faz 10 — İsteğe bağlı küme hızlandırma yapıları (CLAS)

- Standart Vulkan üçgen BLAS sonucunu referans al. `VK_NV_cluster_acceleration_structure` uzantısı, özellik biti, işlevler ve cihaz sınırlarını yürütme anında doğrula. Destek yoksa standart RT, RT yoksa mevcut raster gölge ve klasik LOD yolunu seç. Android profilinde aynı kaynak varlığı ve küçük bütçeyi kullan.
- Hazır sayfalar için küme hızlandırma yapılarını önbelleğe al. Seçilen küme referanslarından instance BLAS'ı üret, TLAS'a bağla. Küme taşınırsa bağımlı adresleri ve yapıları yenile. Eski yapıları son okuyucu tamamlandıktan sonra bırak.
- Aynı kesit ve kamera rotasında standart yol ile görüntü, yapım, izleme, geçici bellek ve tepe VRAM karşılaştırması yap. Kazanç göstermeyen profilde kapalı tut. Faz 8–9 bu uzantıya bağımlı değildir.

## 4. Ölçüm, otomasyon ve teslim koşulları

**Ortak servis** — Mevcut `viewport.meshlet_stats` ve kare telemetrisini genişlet. Önerilen `streaming.geometry.status` ve `streaming.geometry.configure` işlemlerini aynı çekirdekten Python ve harici IPC'ye aç. Etkin/istenen yol, geri dönüş nedeni, bütçeler, hata eşiği, seviye dağılımı ve nesil numarası okunabilsin. Bilinmeyen mod, negatif bütçe, geçersiz eşik ve zorlanan desteksiz özellik hatasında önceki yapılandırma korunsun. Otomatik seçimde geri dönüş açıkça raporlansın. İki arayüz için aynı başarı ve hata testlerini çalıştır.

**PC ölçüm protokolü** — Varsayılan proje `RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley.rtp`. x64 Release Player, sabit 1080p, aynı GPU/sürücü, ışık, örnek sayısı, kamera rotası ve çözünürlük ölçeği. Soğuk açılışı ayrı ölç. Isınmış durumda her varyant için en az üç kez 1.000 kare kaydet. Tam RT nihai kalite karşılaştırmasında aynı tohum ve örnek sayısını kullan. Doğrulama görüntülerini yalnız geçici klasörde tut.

| Deney | Sabit tutulanlar | Karar ölçütü |
|---|---|---|
| Mevcut raster / çok seviyeli / sayfalı | RT kapalı, aynı rota | CPU seçim süresi, GPU cull ve çizim, yüklenen bayt, tepe RAM/VRAM |
| Mesh BLAS / mesh LOD / grup BLAS | Aynı raster, yalnız RT gölge | BLAS ve TLAS ms, gölge ms, toplam kare p50/p95/p99, gölge maskesi farkı |
| GI / yansıma / tam RT | Efektleri sırayla aç, eşit ışın bütçesi | İsabet hatası, zamansal titreşim, toplam süre, birikim sıfırlama sayısı |
| Bellek baskısı / destek kaybı | Aynı içerik, farklı bütçe ve özellik profili | Geçersiz erişim, eksik yüzey, bekleme, geri dönüş ve toparlanma süresi |

**Önerilen ilk yayın eşikleri** — Ölçüm sonucu değildir. Doğruluk testlerinde sıfır kayıp grup, geçersiz indeks ve senkronizasyon hatası zorunlu. Opak gölge için sabit örneklerle referansa göre kenar sapması p95 ≤ 1 piksel ve kayıp gölge üreticisi sıfır olsun. Yoğun sahnede toplam GPU p95 en az %10 düşsün veya tepe VRAM en az %20 azalırken GPU p95 en fazla %3 artsın. RoadValley p99 gerilemesi %5'i aşarsa yeni yolu varsayılan açma. Eşikleri değiştirmeden önce ham veriyi ve görsel farkı kaydet.

**Teslim sırası** — İlk paket Faz 5 ölçümü ve deneyidir. İkinci paket Faz 6 CPU referansı ile bölgesel önbellek testlerini, üçüncü paket GPU kesiti ve Faz 7'yi içerir. Ardından Faz 8, 9A ve 9B ayrı ayrı açılır. Her pakette eski yolu zorlayarak geri dönüşü sınayıp script/IPC sözleşmesini belgele. Değişen shader varyantlarını derle, doğrula ve iki shader dizinine dağıt. Windows C++ derlemesini kullanıcı alır. Faz 10 ayrı bir donanım deneyi olarak kalır.
