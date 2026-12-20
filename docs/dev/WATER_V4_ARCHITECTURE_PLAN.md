# RayTrophi Water V4 — Birleşik Su Sistemi Mimari Planı

> **Durum:** AKTİF (2026-12-21). W0 derlendi ve sayısal kabulü CANLI geçti; görsel kontroller (yön, tepe biçimi, su altı, sığ su, eski sahne) kullanıcıda. Sıradaki: W1.

> **★ DEVİR NOTU (2026-12-20, W0 partisi)**
> - **Kodda:** dış saat (`advanceRealtime`/`syncTimeline`; Studio saati `Main.cpp` "WATER V4 CLOCK", Player saati oyunla donar), fiziksel spektrum (`WaterSpectrum.{h,cpp}`, `heightScale`, preset Hm0 tablosu §3), dosya sürümü 5 + eski dosya dönüşümü, tek soğurma, dinlenik konumda normal, kamera tabanlı su altı, σ'ya göreli köpük/SSS, kare çitli kaynak emekliliği + dalga ölçümü (`WaterGpuResources.{h,cpp}`, `water.wave_probe`), 5 yeni GPU aşaması, panelde Fetch/Height Scale/Hm0.
> - **Doğrulandı:** `tests/water_v4_core_test.cpp` (cl ile bağımsız) ALL PASSED; dokunulan .cpp'ler `/Zs` temiz (PlayerMain'deki tek hata scatter sayfalamanın `refreshSceneIndex`'i, bu partinin değil); IPC denetimi OK.
> - **Canlı doğrulandı (2026-12-21):** Canlı (Studio 21.12 00:01 derlemesi): `test_water_w0_acceptance.py` 6/6 ve `test_water_v4_ipc.py` 2/2 geçti. Ölçülen/beklenen Hm0 oranı sakin denizde ort. 1,003 (0,981–1,022), fırtınada 1,011 (0,930–1,080). Hash t=10 = geri sarma = +3600 s döngü, t=20 farklı; donuk zamanda FFT yeniden koşmadı. Köpük örtüsü sakin %0,01, fırtına %3,4. GPU: `water_waves` 0,20 ms, `water_surface` 0,61 ms (FSR kapalı; `water_surface_fsr` koşmadı, doğru).
> - **Doğrulanmadı:** görsel. RT/path tracer dalgaları hâlâ yalnız raster viewport'un FFT'sini okur (W4).
> - **Bulunan gerçek hatalar:** dalgalar rüzgâra KARŞI gidiyordu (`e^{+iωt}`); choppy işareti ters (tepe düzleşiyor, köpük çukurda); `timeScale` GPU'ya hiç ulaşmıyordu; Player manifestinde `src/Water/*` yoktu (Player linklenemezdi).
> - **Açık:** V4 dosyaları hâlâ git'te izlenmiyor (commit kullanıcı onayıyla). Tek gövde FFT'yi sürer (W1).
> **Hedef platformlar:** PC önce (Vulkan Path Tracer + Vulkan Raster / RayFusion), ardından Android Player.
> **Referans:** Kademeli LOD su simülasyonu, JONSWAP+TMA IFFT, çift fazlı akış haritası, kıyı SDF'i, Beer-Lambert + Henyey-Greenstein. Kaynak kod kopyalanmaz.

**Bu belgede "tamam" ne demek:** üretici, tüketici ve ekranda ya da oyunda görülen sonuç birlikte varsa. Yazılmış ama çağrılmayan fonksiyon **ÖLÜ** sayılır. Önceki sürüm bu ayrımı yapmadığı için iz, kıyı alanı ve su altı sesi gibi parçalar "hazır" görünüyordu.

---

## 1. Hedefler ve ilkeler

1. **Tek çekirdek:** Studio, Windows Player ve Android Player aynı `Water::WaterWorld`'ü çalıştırır.
2. **Tek dalga gerçeği:** Ekrandaki yüzey, fizik sorgusu, kamera su altı testi ve path tracer aynı spektrumdan gelir.
3. **Zaman dışarıdan gelir:** Su kendi saatini ilerletmez. Aynı zaman değeri aynı yüzeyi verir.
4. **Dört su tipi:** `Ocean`, `Lake`, `River`, `Volume` (Portal / FlyThrough / Tunnel / Clip).
5. **Fiziksel birimler:** Dalga yüksekliği metre (`Hm0`), akıntı m/s, soğurma 1/m. Eşikler dalga boyuna ya da yüksekliğe göre olur, mutlak metreyle yazılmaz.
6. **Her parametrenin tüketicisi olur:** UI ve API'deki alan bir shader'ı ya da fiziği etkiler; etkilemiyorsa bağlanır veya silinir.
7. **Her yetenek IPC, Python ve panelden erişilir** (`CLAUDE.md` §1).
8. **İki yol yaşamaz:** V3, V4 eşdeğerini doğruladıktan sonra sökülür (W8). Önceki "V3 stub'ı korunur" maddesi iptal edildi.
9. **Motor oyunu tanımaz:** Su çekirdeği genel olay üretir, oyun kuralları modüllerde kalır (`CLAUDE.md` §9).
10. **Modülerlik:** Yeni kod `include/Water/`, `src/Water/` ve `shaders/water/` altında. `WaterVulkanRenderer.cpp` 2179 satır; W1 sırasında dalga, yüzey ve su altı dosyalarına bölünür.

---

## 2. Doğrulanmış durum (2026-12-20)

Yalnız kod okundu. Uygulama çalıştırılmadı, GPU süresi ölçülmedi. Yollar `RayTrophiStudio/source` altındadır; satır numaraları denetim anına aittir.

### 2.1 Çalışanlar

| Parça | Durum |
|---|---|
| 3 kaskad FFT (16 / 64 / 256 m; PC 128², Android 64²), Stockham IFFT | ÇALIŞIYOR; spektrum enerjisi yanlış (B4) |
| Okyanus/göl raster yüzeyi (9 halka, ±1536 m) | ÇALIŞIYOR; sahne ışığına bağlı değil |
| Nehir şeridi (Catmull-Rom, hazır vertex akışı) | ÇALIŞIYOR; araziye oturmuyor |
| Raster su altı geçişi | ÇALIŞIYOR; kamera testi CPU dalgasını kullanıyor |
| Jolt kaldırma kuvveti (`RigidBodySystem::applyFluidCoupling`, en çok 8 nokta) | ÇALIŞIYOR; nesnede `fluid_coupling_enabled` gerekir, varsayılan kapalı |
| `WaterWorld` CRUD, JSON, V3 içe aktarma, API / IPC / Python | ÇALIŞIYOR |
| Arazi grafiğinden göl ve nehir (`TerrainNodesV2.cpp`) | KISMİ; V3 yüzeyini de üretiyor |
| `SurfaceQuery` su etiketi ve ayak sesi seçimi | ÇALIŞIYOR |

### 2.2 Engelleyici hatalar

| # | Bulgu | Kanıt | Faz |
|---|---|---|---|
| B1 | V4 gövdelerinin TLAS/BLAS geometrisi yok. Mesh'siz okyanus final renderda görünmez. Eski su mesh'i vurulursa yalnız normal değişir | `buildRiverRibbonMesh` tek çağrı: raster; `closesthit.rchit` su dalı mesh isabeti ister | W3 |
| B2 | Zamanı yalnız raster viewport, duvar saatiyle ilerletiyor. `Timeline` modu `Realtime` gibi davranıyor. FFT de yalnız oradan güncelleniyor | `VulkanViewportBackend.cpp:5071-5082`, `WaterWorld.cpp:548` | W0 |
| B3 | Fizik 4 sabit sinüs, ekran FFT kullanıyor. İki yüzey ilişkisiz | `WaterQuery.cpp` `evaluateWaveBaseline` | W1 |
| B4 | `S(ω)` doğrudan `P(k)` gibi kullanılıyor, `(dω/dk)/k` çarpanı yok; yönsel dağılım da 1'e integrallenmiyor. Kısa dalgalar aşırı baskın | `water_common.glsl` `waterJonswapTmaSpectrum` | W0 |
| B5 | Bütün gövdelerin dalgası `bodies().front()`'tan geliyor, o gövdenin `enabled` değerine bakılmıyor | `WaterVulkanRenderer.cpp:1492` | W1 |
| B6 | SWE ve yerel köpük her kare çalışıyor, çıktıları hiçbir çizime bağlı değil. Alan kamerayla taşınırken durum kaydırılmıyor, `sweFlow` hep sıfır | `sweState` / `localFoam` yalnız compute setlerinde | W4 |
| B7 | `setShoreField` ve `buildShoreFieldFromHeightmap` hiç çağrılmıyor. Kıyı köpüğü ekran kalınlığından türetiliyor, `heightOffset` uygulanmıyor, arazi ıslaklığı bağlı değil | repo geneli arama | W4 |
| B8 | Soğurma iki kez: `mix(scatter, bed*T, T)`. Raster, RT köprüsünün su altı fonksiyonu | `water_raster_slw.frag`, `water_rt_bridge.glsl` | W0 |
| B9 | Nehir tamponları, uçuştaki kareler beklenmeden yok ediliyor. Cihaz kaybı riski | `WaterVulkanRenderer.cpp:1849-1877` | W0 |
| B10 | Yansıma sabit kodlu gökyüzü; SSR yansıma ışınını değil normalden türetilmiş bir ekran yönünü izliyor. Gölge, yerel ışık, atmosfer yok | `water_raster_slw.frag` | W2 |
| B11 | Su derinlik ve hareket vektörü yazmıyor. FSR kapalıyken TAA'dan sonra, açıkken hareket bilgisi olmadan FSR'den önce çiziliyor | `VulkanViewportBackend.cpp:5903, 6003` | W2 |

### 2.3 Kalite hataları

| # | Bulgu | Faz |
|---|---|---|
| K1 | Normal, yer değiştirmiş `inWorldPos.xz` ile örnekleniyor; yatay kaymada tepe ile normal ayrışır. Eğim 1.65 (raster) ve 1.75 (RT) ile elle büyütülüyor | W0 |
| K2 | Su altı dalı `dot(normal, viewDir) < 0` ile seçiliyor; sıyıran açıda su üstü pikseli su altı gibi boyanabilir | W0 |
| K3 | Köpük kapıları mutlak metre (`0.06–0.26`, `0.16–0.42`). Fırtınada yüzeyin çoğu köpürür, göl hiç köpürmez | W0 |
| K4 | Bütün halkalar aynı 0.5 m adıma oturuyor; kaba halkaların köşeleri kamera hareketinde yüzer. `inMorphFactor` kullanılmıyor | W2 |
| K5 | Uzakta eğim `exp(-d)` ile siliniyor, pürüzlülüğe aktarılmıyor; uzak deniz aynalaşır. Okyanus 1536 m'de bitiyor | W2 |
| K6 | Kaskadlar 256 m ile sınırlı; uzun ölü dalga sığmaz ve 256 m'de tekrar görünür | W1 |
| K7 | `fmod(t, 3600)` saat başı faz sıçratır | W0 |
| K8 | Spektrum tohumu doku koordinatından geliyor; 128² ve 64² farklı deniz üretir | W1 |
| K9 | Göl eksene hizalı kutu; kıyı çizgisi yalnız derinlik kesişimi | W4 |
| K10 | Nehir sorgusu doğrusal parça, mesh Catmull-Rom; virajda fizik ile görüntü ayrışır | W6 |
| K11 | FFT kare başına 126 dispatch. Görünmeyen ya da donuk suda da çalışıyor. Su için ayrı GPU zamanlayıcısı yok | W0 / W1 |
| K12 | 16 gövde ve 4 clip hacminden fazlası sessizce düşüyor | W1 |
| K13 | RT köpüğü `payload.radiance`'a sabit ışıma ekliyor; gece de parlar | W3 |

### 2.4 Etkisiz parametreler

| Grup | Alanlar | Karar |
|---|---|---|
| Dalga | `inheritAtmosphere`, `shoalingStrength`, `swashStrength`, `microRippleStrength`, `microRippleScale` | W1 / W4'te bağlanır |
| Dalga, yalnız CPU'da | `frequencyScale`, `timeScale` | W1'de iki tarafta aynı ya da silinir |
| Materyal | `depthMax`, `ior`, `clarity`, `causticIntensity`, `causticScale`, `causticSpeed` | W2 / W3'te bağlanır; `clarity` soğurmanın kopyasıysa silinir |
| Köpük | `threshold`, `noiseScale` | W0 köpük düzeltmesinde bağlanır ya da silinir |
| Su altı | `audioLowPassHz` | W5 |

### 2.5 Yazılmış ama çağrılmayan kod

`evaluateBodyBuoyancy`, `publishBuoyancyEvents`, `drainSplashEvents`, `buildShoreFieldFromHeightmap`, `setShoreField`, `plungePools`, `justExitedWater`, `justEnteredWater`. Her biri aşağıdaki fazında gerçek tüketicisine bağlanır ya da silinir. Kaldırma kuvvetinin tek sahibi `RigidBodySystem` olarak kalır; ikinci hesap (`evaluateBodyBuoyancy`) sökülür, iz ve sıçrama olaylarını Jolt yolu üretir.

---

## 3. Teknik kararlar

Ölçüm ya da kullanıcı onayı bekleyenler **[ÖNERİ]** ile işaretli.

### 3.1 Zaman
- Kaynak: Studio'da `Timeline` modunda kare/fps; Player'da simülasyon saati; `Realtime` yalnız önizleme. Saati backend değil, ana döngü ya da render işi bir kez ayarlar.
- Açısal frekans `2π/T`'nin tam katına yuvarlanır (`T` = döngü süresi). Böylece sarma noktasında sıçrama olmaz, sinematik döngü de kusursuz kapanır.
- SWE ve yerel köpük geçmişe bağlıdır. Geri sarmada sıfırlanır ve belirlenmiş sayıda ön adımla yeniden kurulur; çevrimdışı render sabit adım kullanır.

### 3.2 Spektrum ve tek dalga gerçeği
- `P(k,θ) = S(ω)·D(θ)·(dω/dk)/k`, `dω/dk = g·(tanh(kh) + kh·sech²(kh)) / (2ω)`, `∫D dθ = 1`. İki yönlü toplam normalizasyonu sayısal testle doğrulanır.
- Rüzgâr dalgası ve ölü dalga ayrı tanımlanır; her birinin yönü, `Hm0`'ı ve tepe periyodu vardır.
- `amplitude`'un anlamı değişeceği için adı da değişir: `heightScale` (1.0 = fiziksel). Eski dosyalar açıkça dönüştürülür.
- `h0(k)` **CPU'da** üretilir ve yalnız parametre değişince GPU'ya yüklenir. Rastgele sayı `(seed, kaskad, kx, ky)` tam sayılarından gelir; çözünürlükten ve sürücüden bağımsızdır.
- Fizik aynı `h0`'ın uzun ve orta bandını CPU'da çözer. Bu bantlar mevcut sınırlarda yaklaşık 17 mod indeksini aşmadığı için 64² ızgara yeterlidir. Yatay kayma 3–4 yinelemeyle tersine çevrilir. GPU geri okuması kullanılmaz: gecikme getirir ve determinizmi bozar.
- Dışarıda kalan ince bandın RMS yüksekliği sorgu sonucunda raporlanır.

### 3.3 FFT düzeni **[ÖNERİ]**
- Sekiz gerçek alan (`h, Dx, Dz, ∂h/∂x, ∂h/∂z, ∂Dx/∂x, ∂Dz/∂z, ∂Dx/∂z`) iki `RGBA32F` dokuya paketlenir; bütün kaskadlar tek dispatch'in katmanlarıdır. Dispatch sayısı 126'dan 14'e iner, üstüne normal ve Jacobian analitik olur.
- Doğru normal yatay sıkışmayı da içerir; elle eğim çarpanı kalkar.
- Köşe shader'ı yer değiştirmemiş XZ'yi fragment'a verir.
- Çıktılara mip üretilir. Kaybolan eğim varyansı GGX pürüzlülüğüne eklenir.

### 3.4 Dalga setleri
Gövde, kendi spektrumuna sahip bir `WaveSet`'e başvurur. Aynı parametreli gövdeler aynı seti paylaşır. Sınır PC'de 4, Android'de 2 **[ÖNERİ]**. Aşıldığında sessiz düşme yok: durum alanı ve log uyarısı verilir.

### 3.5 Path tracer geometrisi **[ÖNERİ, W3 başında ölçülür]**
- **A (önerilen):** Compute ile yer değiştirmiş, sabit topolojili kamera merkezli ızgara ve GPU'da BLAS kurulumu. Photon, gölge ve mevcut `closesthit` yolu doğal çalışır.
- **B:** Prosedürel AABB ve yükseklik alanı intersection shader'ı. Bellek az, dalga detayı sınırsız; hit grubu ve pipeline maliyeti yüksek.
- Uzak okyanus, yansıma ve gölge ışınları için kaba dış halka gerekir.
- AS ömrü mevcut kurala uyar: tutamaç ve adres yeniden kullanımı bayat descriptor üretmiş ve cihaz kaybına yol açmıştı. Binding 41–43 zaten bağlı.

### 3.6 Su veri kanalları

| Kanal | Bugün | Hedef |
|---|---|---|
| `AnimatedWaves` | GPU, çiziliyor | Analitik türevlerle, `WaveSet` başına |
| `Foam` (FFT) | GPU, çiziliyor | Dalga boyuna göre eşik |
| `DynamicWaves` (SWE), yerel köpük | Hesaplanıyor, çizilmiyor | Dünyaya kilitli kayan pencere, yüzey shader'ında örneklenir (W4) |
| `Depth` + kıyı SDF | Üreticisi yok | Arazi ve statik engellerden (W4) |
| `Flow` | Hep sıfır | Nehir ve akış girdilerinden (W6) |
| `Level` | Gövde başına sabit | Nehir ağzı ve kot geçişleri için doku (W6) |
| `Clip` | En çok 4 AABB | Mesh / hacim maskesi (W5) |
| `Absorption`, `Scattering` | Gövde başına sabit | Yerel karışım gerektiğinde doku (W6) |
| `Albedo`, `Shadow` | Yok | `Shadow` W2'de sahne gölgesinden; `Albedo` ihtiyaç çıkmadan açılmaz |

---

### 3.x W0 spektrum sözleşmesi (kodda, `WaterSpectrum.{h,cpp}` + `water_common.glsl`)

- `P(k) = S(ω) · TMA · D(θ) · (dω/dk) / k · exp(-0.0004 k²)`; `D = (0.15 + 0.85 cos²₊θ) / (0.725 π)` (1'e integrallenir); `dω/dk = g (tanh kh + kh sech² kh) / (2ω)`.
- Mod genliği `|h0| = sqrt(P/2) · dk · sqrt(maske) · heightScale`, rastgele faz, sabit modül; Nyquist satırları ve DC sıfır. Zaman çarpanı `e^{-iωt}`, yatay kayma `+i k̂ h`. ω, 3600 s döngüsüne tam tur kuantalanır.
- CPU ile GPU aynı formülü çift/tek hassasiyette taşır; `computeWaterSpectrumStats` ızgaranın beklenen σ'sını verir (dalga ölçümünün referansı ve köpük/SSS kapılarının σ'sı).
- Preset'ler 15 m derinlikte (hepsi `heightScale 1`, `timeScale 1`):

| Preset | Rüzgâr | Fetch | Choppy | Hm0 | Tp |
|---|---|---|---|---|---|
| calm | 4,5 m/s | 60 km | 0,9 | 0,79 m | 4,0 s |
| storm | 22 m/s | 120 km | 1,4 | 3,45 m | 8,6 s |
| tropical | 5 m/s | 25 km | 0,8 | 0,54 m | |
| lake | 4 m/s | 2 km | 0,7 | 0,11 m | |
| pond | 2 m/s | 0,2 km | 0,5 | ~16 mm | |
| river | 3 m/s | 0,3 km | 0,5 | ~26 mm (nehir şeridi analitik: 0,10 m × heightScale) | |
| pool | 1 m/s | 0,03 km | 0,3 | ~0 | |

- Dosya sürümü 5: `waves.amplitude` → `waves.height_scale`, `foam.threshold`/`noise_scale` silindi. Yamada eski alan **reddedilir**; dosyada okyanus/göl eski Hm0'ını koruyacak `height_scale`'e çevrilir (stderr'e yazar), nehir `amplitude/0,10`, `time_scale` 1'e döner (eskiden GPU'ya hiç ulaşmıyordu).

## 4. Yol haritası

Her faz sonunda: ilgili API / IPC / Python / panel açılır, `.spv` iki yere konur, descriptor üreticisi çalıştırılır, `scripts/test/rt_matter_smoke.py` benzeri **tek** su smoke testi güncellenir. C++ derlemesini kullanıcı alır.

### W0 — Temel ve ölçüm
- [ ] V4 kaynaklarını ve shader'larını git'e ekle (denetim anında tamamı izlenmiyordu).
- [x] B2 ve K7: dış zaman kaynağı, çalışan `Timeline`, kusursuz döngü. *(kodda, derlenmedi)* ω döngü periyoduna (3600 s) tam tur kuantalandı; `timeScale` uygulanıp sarılır.
- [x] B4: spektrum dönüşümü, normalizasyon, `heightScale`. *(kodda)* Ayrıca yön (`e^{-iωt}`) ve choppy işareti (`+i k̂ h`) düzeltildi.
- [x] B8, K1, K2, K3: tek soğurma, doğru normal konumu, kamera tabanlı su altı seçimi, göreli köpük eşiği. *(shader derlendi)* Eğim ×1.65/×1.75 sökülerek fiziksel eğim.
- [x] B9: nehir ve boyut değişimi kaynaklarını kare çitiyle yok et. *(kodda)* `WaterGpuRetireQueue`, 3 kare gecikme.
- [x] K11: GPU zamanlayıcısına `WaterWaves`, `WaterSurface`, `WaterSurfaceFsr`, `WaterUnderwater` (+ `TransientVfx`) aşamaları; `viewport.frame_timings`. Donuk/aynı zamanda FFT atlanır.
- [x] Kabul (§5) sayısal kısmı: `scripts/test/test_water_w0_acceptance.py` 6/6 CANLI geçti (2026-12-21). Görsel sahne kontrolleri açık.
- [ ] V4 dosyalarını git'e ekle (kullanıcı onayıyla).

**Kabul:** Ölçülen `4σ(h)`, ızgaranın beklenen `Hm0`'ına 8 farklı zamanın ortalamasında ±%5, her tek zamanda ±%10 içinde (numpy kopyasıyla ölçüldü: tek anlık görüntü sakin denizde ≤%3,8, fırtınada %7,5'e kadar sapar; bu istatistik, hata değil). Aynı zaman iki kez istendiğinde dalga tamponu bit düzeyinde aynı. Zaman ileri-geri sarılınca aynı kare. Su süreleri `rt.perf`'te görünür.
**Sinsi arıza:** Eski `amplitude` değeri yeni fiziksel ölçekle çarpılırsa deniz "biraz sakin" görünür ve kimse bildirmez; `Hm0` sayısına bakılır.

### W1 — Tek dalga gerçeği
- [ ] §3.2 `h0` üretimi ve CPU sorgusu (B3, K8), toplu sorgu API'si.
- [ ] §3.4 `WaveSet`'ler (B5), sınır uyarıları (K12).
- [ ] §3.3 paketli FFT, donuk ve görünmeyen suda atlama.
- [ ] K6: 1024 m kaskad ve ayrı ölü dalga.
- [ ] Global rüzgâr bağlantısı (`inheritAtmosphere`); `frequencyScale` ve `timeScale` kararı.
- [ ] `WaterWorld` okuma/yazma iş parçacığı sözleşmesi: simülasyon ve çizim aynı değişmez anlık görüntüyü okur.

**Kabul:** Rastgele 256 noktada CPU yüksekliği, aynı bantların GPU yüksekliğinden `Hm0`'ın %3'ünden az sapar. Göl ve okyanus aynı sahnede farklı dalga gösterir. 64² ve 128² aynı uzun dalgayı verir.
**Sinsi arıza:** Tekne doğru genlikle ama yanlış fazda sallanır; gözle fark edilmez, sayısal karşılaştırma şart.

### W2 — Raster sahne entegrasyonu
- [ ] Canlı gökyüzü / IBL, RayFusion yansıması, gerçek yansıma ışınıyla SSR (B10).
- [ ] Sahne gölgesi, kümelenmiş yerel ışıklar, atmosfer ve sis.
- [ ] Su derinliği ve hareket vektörleri; FSR, TAA ve DoF ile doğru sıra (B11).
- [ ] K4 ve K5: halka başına oturtma, geomorph, eğim varyansı, ufka kadar yüzey.
- [ ] Batık geometriye kostik izdüşümü, `ior` bağlantısı.
- [ ] Köpük için gerçek doku seti ve ışıklandırma.

**Kabul:** Gün batımında yansıma gökyüzüyle aynı renkte. Bulut ve ağaç gölgesi su üstünde görünür. Kamera kaydırmada köşe yüzmesi ve hayalet izi yok. Süre bütçesi §6 içinde.

### W3 — Path tracer ve sinematik çıktı
- [ ] §3.5 geometrisi (B1), gerçek kırılma, gölge ışını ve su altı ortamı.
- [ ] Çevrimdışı render ve animasyon dışa aktarımı FFT'yi kare zamanında günceller; viewport açık olmak zorunda değil.
- [ ] Köpük yansıtıcı malzeme olarak (K13); V4 materyali yüzey isabetinde kullanılır; photon kostikleri.
- [ ] Hareket bulanıklığı: alt kare dalga örneği. Denoiser AOV'leri.
- [ ] Çevrimdışı kalite seviyesi (512² ve üstü FFT, ek ince kaskad).
- [ ] Su parametreleri için keyframe ve undo/redo.

**Kabul:** Kullanıcı mesh'i olmayan okyanus `render.start` çıktısında görünür. Aynı kare temiz başlangıçtan iki kez aynı görüntüyü verir. Aynı zamanda raster ve RT siluetleri çakışır.
**Sinsi arıza:** Viewport daha önce çalışmışsa RT bayat ama makul bir dalga gösterir; test **arayüzsüz / ilk kare** ile yapılır.

### W4 — Kıyı, derinlik ve etkileşim
- [ ] Arazi yüksekliği ve statik engellerden derinlik + işaretli mesafe alanı; arazi düzenlenince kısmi yenileme (B7).
- [ ] Göl şekli: arazi taşma dolgusundan kapalı kıyı (K9), gölde fetch'e bağlı dalga.
- [ ] Sığlaşma ve kırınım; `heightOffset`'in köşeye uygulanması; tırmanma ve çekilme.
- [ ] SWE ve yerel köpüğün yüzeye bağlanması; dünyaya kilitli kaydırma, sabit alt adım (B6).
- [ ] İz kaynakları: rijit cisim, karakter, tekne, yağmur halkaları.
- [ ] Arazi, kaya ve bitki tabanında ıslaklık bandı; raster ve RT'de aynı.

**Kabul:** `water.shore_status` gerçek arazi alanını raporlar. Yürüyen karakterin izi ekranda görünür ve kamera hareketinde dünyada sabit kalır. 30 ve 120 FPS'te iz hızı aynı.

### W5 — Oynanış, fizik ve ses
- [ ] Karakter: sığda yürüme, yüzme, dalma, sudan çıkma; akıntı sürüklemesi; nefes süresi oyun modülünde.
- [ ] Genel olaylar: `water.entered`, `water.exited`, `water.submerged`, `water.surfaced`, `water.splash`.
- [ ] Sıçrama → `TransientVfx`; çıkış → `VulkanLensWeather`; su altı alçak geçiren filtre ve su gövdesine bağlı ortam sesleri.
- [ ] Tekne: gövde örnekleme noktaları, itki ve dümen, yüzey dikey hızı, yönlü sürükleme.
- [ ] NPC navigasyonunda derinlik ve geçiş maliyeti. Dalga yüksekliği navmesh'i etkilemez, yalnız durgun kot kullanılır.
- [ ] Clip mesh'i / hacmi; tekne içi, tünel ve mağara. Portal türlerinden kullanılmayan silinir.

**Kabul:** IPC ile sürülen senaryo: karakter yürüyerek girer, yüzer, dalar, çıkar; olaylar sırayla ve birer kez gelir. Tekne 10 dakika boyunca devrilmeden ve görünen yüzeyden ayrılmadan durur.

### W6 — Akarsu sistemi
- [ ] Araziye oturma ve yatak oyma; kıyı eğimi; sorgu ile mesh'in aynı eğriyi kullanması (K10).
- [ ] Çatal, birleşim, göl ve deniz ağzı; kot, akış ve renk geçişi.
- [ ] `Flow` dokusu, engel etrafında sapma, çift fazlı akış.
- [ ] Çağlayan ve şelale: ayrı perde geometrisi, dip havuzu köpüğü (`plungePools`), serpinti ve ses.

**Kabul:** Arazi grafiğinden üretilen nehir havada kalmadan göle bağlanır. Şelalenin perdesi, köpüğü ve sesi aynı gövdeden sürülür.

### W7 — Yüksek kalite sinematik ekler
- [ ] Kırılan tepeden sprey ve köpük parçacığı (mevcut GPU parçacık / whitewater sistemi).
- [ ] Yakın plan etkileşim için FFT yüzeyi ile parçacık sıvı domain'inin sınır eşleşmesi.
- [ ] Devrilen dalga: yükseklik alanı bunu gösteremez; yerel sıvı domain'i ya da özel mesh ile. Yöntem ölçümle seçilir.
- [ ] Menisküs, hacimsel su altı ışık huzmeleri, gemi dümen suyu.

### W8 — V3'ün sökülmesi ve ürünleştirme
- [ ] V3 proje içe aktarma testi geçtikten sonra `WaterManager`, `RiverManager`, `WaterSystemHost`, eski UI ve CUDA kancaları sökülür. `scene_ui_water.hpp` şimdiden ölü.
- [ ] `TerrainNodesV2` yalnız V4 gövdesi üretir.
- [ ] Android: depolama dokusu biçim denetimi, çalışma zamanı kalite seçimi, 64² profil.
- [ ] Büyük dünyada gövde ve kıyı alanı akışı; oyun kaydında su durumu.

**Bağımlılık:** W0 → W1 → (W2, W3) → W4 → (W5, W6) → W7. Kullanılmayan V3 dosyaları daha erken silinebilir; kalan V3 sökümü W3 ve W6'dan sonra.

---

## 5. Kabul sahnesi ve testler

`RoadValley.rtp` varsayılan proje olmaya devam eder, ama **içinde su yok** (`water_surfaces` ve `rivers` boş, `water_v4` kaydı yok). W0'da ayrı bir yerel su sahnesi IPC betiğiyle kurulur:
açık okyanus + farklı spektrumlu göl, eğimli kumsal, kayalık kıyı, nehir → göl bağlantısı, bir düşü, yüzen kutu ve küre, clip hacmi, gündüz / gün batımı / fırtına ayarı. Kullanıcının RoadValley dosyasına izinsiz su eklenmez.

| Test | Yakaladığı hata |
|---|---|
| `Hm0` ve tepe periyodu | B4 |
| CPU–GPU yükseklik ve normal farkı | B3, K1 |
| Zaman sarma, döngü kapanışı, ilk kare render | B2, K7 |
| Mesh'siz okyanus render'ında su pikseli sayısı | B1 |
| İki gövde, iki spektrum | B5 |
| Her parametreyi uçlara çekip çıktının değiştiğini doğrulama | §2.4'teki etkisiz alanlar |
| JSON gidiş-dönüşünde bütün alanlar | Sessiz kayıp |
| 17 gövde, 5 clip hacmi | K12 |
| Nehir noktalarını sürekli düzenleme | B9 |

Şu an `tests/water_v4_core_test.cpp` ve `scripts/test/test_water_v4_ipc.py` CRUD, sorgu ve mesh topolojisini denetliyor; yukarıdakilerin hiçbirini denetlemiyor. `water.query` ve `water.cascade_info` salt okunur olduğu hâlde `SceneWrite` yetkisi istiyor, W0'da düzeltilir.

---

## 6. Süre bütçesi **[ÖNERİ, ölçülmedi]**

W0 zamanlayıcıları geldikten sonra gerçek değerlerle değiştirilir.

| Aşama | PC 1080p | Android |
|---|---|---|
| Dalga FFT | 0.4 ms | 0.8 ms |
| Yüzey çizimi | 1.0 ms | 2.0 ms |
| SWE + yerel köpük | 0.3 ms | kapalı ya da 64² |
| Su altı | 0.5 ms | 1.0 ms |

---

## 7. Dosya yerleşimi

- **Çekirdek:** `WaterTypes.h`, `WaterWorld`, `WaterQuery`, `WaterCascadeManager`, `WaterInteractionQueue`, `WaterShoreField`, `WaterShoreline`, `WaterRiverMesh`, `WaterUnderwater`, `WaterPhysicsBridge`.
- **GPU:** `WaterVulkanRenderer`, `WaterGpuAbi.h`; W1'de `WaterSpectrum` (CPU `h0` ve sorgu) eklenir.
- **API:** `Api/RtApiWater.h`, `RtApiWater.cpp`, `RtIpcWater.cpp`, `RtPythonWater.cpp`.
- **Shader:** `water_common`, `water_fft_{spectrum,ifft,combine}`, `water_swe_step`, `water_foam_update`, `water_clipmap.vert`, `water_raster_slw.frag`, `water_river.{vert,frag}`, `water_underwater.comp`, `water_shore_{flow,break}`, `water_rt_{shade,bridge}`.
- **Ortak, dikkat isteyen dosyalar:** `VulkanBackend.cpp`, `VulkanViewportBackend.cpp`, `TerrainNodesV2.cpp`, `RtIpcMethodDescriptors.cpp` (üretilmiş). Dokunmadan önce `AJAN_KOORDINASYON.md` okunur.

---

## 8. Geçmiş

- **2026-12-20, Faz 1–7 ve Paket 1–7:** Prototip yazıldı. Ayrıntılar `AJAN_KOORDINASYON.md` §2'de. Stockham FFT, sarmalı Hermitian indeks, 3 kaskad `REPEAT` örnekleme, sızdırmaz halka dikişi ve RT binding 41–43 bu partilerden kaldı.
- **2026-12-20, denetim:** Panoda "Kapanış özeti §6" olarak anılan bölüm bu dosyada bulunamadı; içeriği burada temsil edilmiyor. Eski P0–P5 listesi W0–W8 ile değiştirildi.
