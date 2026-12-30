# HIZ-2/3 — GPU raster çocuk telleri

> **Durum:** AKTİF — kaynak + odaklı Vulkan testi tamamlandı; tam 30 FPS / ≤6 GB canlı kabulü AÇIK. 20:58 ölçümündeki ~430 ms CPU raster çizgisi üretimi ve ~91 ms tam aktarım yerine ekran kartında çocuklar üretilir. Bu test Studio'nun yeni ikilisinde canlı oynatma değildir.

**DÜZELTME (Claude, 30 Aralık):** 101 ms kılavuz/deri/renk tamponlarının `CPU_TO_GPU` (sistem belleği) olmasıymış; her çocuk PCIe üzerinden rastgele okuyordu. Kare başına bir kopyayla aygıt belleğine alındı (`HairRasterGpuVulkan.h` + test düzeneği): aynı RTX 3060 testinde sıcak 7,3–7,5 ms, soğuk 40 ms, kopya dahil; RT/raster farkı 0, sıcak/soğuk 0 farklı float. Aşağıdaki "9,9 FPS tavanı" GEÇERSİZ.

## Uygulama

* `HairRasterGpu.h`: dar Batch taşıyıcısı. Renderer her görünür groom için aynı pozlanmış ChildSurface + güncel kılavuz ve renkleri paketler; P=2..16. Eski RT HairExpandPush'un 120 B düzeni sadece taşıma şekli olarak yeniden kullanılır; RT descriptor/push ABI, segment/AABB yazımı değişmedi. Boş groom boş çizgi; bir uyumsuz groom varsa bütün raster çağrısı eski güvenli CPU yoluna döner (tel kestirme, sayı düşürme, LOD yok). Düzensiz P ve bağsız özel clump/v_coord içeren eski importlar dahil.
* `hair_expand_shared.glsl`: tek RNG, CDF/32 ret, nearest3, kök ve tel kontrol noktası çözümü. RT ve `hair_raster_expand.comp` / `hair_raster_expand_cached.comp` bu çekirdeği kullanır. RT mevcut B-spline + adaptif segment/AABB; raster eski polyline geometrisini ve vertex düzenini kartta yazar (aynı tel kontrol noktası, farklı mevcut çizim yöntemi). Renk RT'nin RGBA8 coat kanalıyla ortak; tint materyal davranışı korunur. Çıplak kökler GPU'da sıfır uzunluklu çizgidir; eski geometry shader bunları çıkarır.
* `HairRasterGpuVulkan.h`: rasterın KENDİ VkDevice'ı ve mevcut çizgi vertex buffer'ı; farklı RT cihazı veya tamponu bağlanmaz. Bind-space seçim kaydı 64 B/çocuk (face vertex ids, u/v/len, RNG devamı, nearest3/weights, geçerli bayrağı). Key exact CDF/rest/length/tree/count/seed arasında tam karşılaştırma, adres/hash tahmini yok. Poz, normal, renk, kılavuzlar her kare taze. Cold shader bind'i oluşturur; warm shader KD araması/yerel yığını hiç derlemez, aynı kayıttan tel üretir. RT nearest3 mevcut haliyle yeniden yapılır (RT saklı bind ABI genişletilmedi); madde 1 RT yolunu yalnız gerçekten talep edildiğinde çağırır. RT statik GPU bind önbelleği bu değişiklik kapsamında yapılmadı.
* Guide/renk CPU_TO_GPU tamponları + device-local VBO ve bind cache büyüme gerektikçe ayrılır. MaxStorageBufferRange / minStorageBufferOffsetAlignment / maxComputeWorkGroupCount dikkate alınarak çizgi SSBO aralıkları bölünür; tüm köşeler tek doğrusal vertex-buffer akışında. Her karenin sadece girdi lane'leri map/copy/flush; compute -> vertex input bariyeri. Bir mevcut per-submit fence, normal yolda deviceWaitIdle yok. Raster draw eskisi gibi. GPU backend başlığında yeni public method/struct yok; mevcut uploadHairViewportLines girişine sahipliği belli scope request, lifecycle'a release. Yalnız editor raster overlay; Player bu overlay'i çizmez.
* Profil: render.hair.raster_gpu, raster_gpu_guide_transfer, raster_gpu_dispatch, raster_gpu_cold/warm, raster_gpu_fallback. Dispatch duvar süresi GPU fence dahil, timestamp-only sayı değildir.

## RTX 3060 bağımsız gerçek Vulkan testi

`scripts/test/test_hair_raster_gpu.cpp`, eski K1A gerçek at bind ve roll yüzey verisi. Üretim SPV, ayrı VkDevice; 4.096 çocuk/poz:

| Ölçüm | Rest | Roll |
|---|---:|---:|
| Eski/yeni RT değişen 80 B segment kayıt sayısı | 0 | 0 |
| RT AABB bayt farkı | 0 | 0 |
| Raster/RT kontrol noktası farkı (mm) | 0 | 0 |
| Raster/CPU kontrol noktası max (mm) | 0,001413 | 0,000478 |
| Raster/CPU kök max (mm) | 0,000267 | 0,000269 |
| RGB max farkı | 2,98e−8 | 2,98e−8 |

Warm roll ile aynı roll'u cold hesaplatma **bayt eşitliği**, tüm kökleri çıplak yapan harita değişimi invalidation ve sıfır çizgi testleri PASS. Bu fixture gerçek deforme yüzeyden kontrollü kılavuzlar üretir; native sahnenin bütün dinamik guide simülasyonu değildir.

Tam nominal yük: 975.000 kısa ×3 çizgi segment + 109.440 uzun ×15 = 4.566.600 segment, 9.133.200 vertex. Kılavuzlar at fixture yüzeyinden üretilir; uzunlar tek groom olarak gruplandı, gerçek sahnenin dört ayrı groom'u değildir. Native çıktı buffer'ı GPU-local. Bu testin iki girdi yığını: 24.057.048 B CPU'dan (guide + surface + renk; statik lane'ler de dahil), önceki 292.262.400 B çizgi akışı CPU'dan artık gönderilmez. Testte toplam buffer yükü 385.723.608 B (367,86 MiB; cihaz tahsis hizaları ve motor VRAM'ı hariç): 292.262.400 B VBO + 69.404.160 B GPU bind + 24.057.048 B girdi; iki descriptor dispatch bölümü.

| GPU varyantı | Full cold fence | Full warm fence |
|---|---:|---:|
| İlk tek shader (dinamik warm seçimi) | 231,7 ms | 112–115 ms |
| KD-siz sıcak varyant (seçildi) | 231,5 ms | 100,66–101,02 ms |
| P=4 ek kısa varyant (RED) | 231,6 ms | 101,76–106,51 ms |

P=4 ayrı shader hız kazandırmadı ve 134 float lane'inde en çok 2,38419e−7 m (0,000238 mm) yuvarlama farkı verdi. Final kaynakta yok; strict warm/cold bayt eşitliği korundu. Ham reddedilen varyant logu .captures/hiz2_gpu/p4_rejected.log.

**30 FPS hedefi için yalnız GPU genişletmesi bile ~101 ms => ~9,9 FPS tavanı (çizim/sim/diğer maliyetler hariç).** Bu bir FPS tahmini değil, ölçülen compute fence zamanından çıkan üst sınır. Henüz actual viewport draw ölçülmedi; mevcut geometry shader, milyonlarca çizgiyi billboard'lara genişletmeye devam ediyor. Tam yoğunluğu azaltmadan sonraki dar yol: tekrarlı line-list yerine kompakt tek nokta/guide cache okuyarak çizmenin, doğrudan vertex/instanced ribbon + muhafazakâr görünmez çizgi çıkarımının ölçülmesi; eski geometry shader aşamasının ayrı GPU zamanlaması. Çizgi/renk/kök ve ayni sahne kıyası gerekir. Mevcut kaynak FPS kabulü ilan etmez.

## Derleme

Studio/Player VulkanViewportBackend /Zs, yeni Shader SPIR-V Vulkan 1.2 ve 1.3 doğrulama. `compile_shaders.bat` çağırdığı PS1 tüm .comp'ları alır; bu üç shader için portable optimize target listesi güncellendi. Tam motor derleme veya commit yok. Kaynak ve Release SPV hash eşliği; final test kaydı .captures/hiz2_gpu/native_unit.log ve checks.json. Root'un derleme listesine canlı tam yoğunluk + Rendered tazelik ve VRAM testi eklenmeli.

### Son tekrar (kaynakla aynı SPV)

RTX 3060: cold 237,517 ms; warm 101,578 / 101,332 / 101,155 ms. Warm/cold 0 farklı float. Eski/yeni RT AABB ve kayıt bayt eşit, raster/RT CP farkı sıfır. Source + Release SHA256 çiftleri:

- hair_expand.spv: 55D5D7E3DCD57E697CC198B2D222AD756EDFBBB4384C4632509B2A5D203FD939
- hair_raster_expand.spv: 8DAE74738CFDA21684BD2C87D5714FF6AB7F582D7DF674877591D24BF050E123
- hair_raster_expand_cached.spv: 4E378C7781FAE706CBB14C8BE4EDEC108539B4260BD08CBBC8A859B436B005D9

Son Studio/Player VulkanViewportBackend /Zs 9,58/9,68 s PASS. Dosya büyüme bekçisi PASS. Full native benchmark'ta çıktı ve bind tamponu DEVICE_LOCAL memory; girdi HOST_VISIBLE|COHERENT memory. GPU çizim pipeline'ı ve derlenmiş Studio dörtnal performansı bu bağımsız benchmark kapsamında ölçülmedi.
