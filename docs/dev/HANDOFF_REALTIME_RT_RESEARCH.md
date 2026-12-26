# Görev: hibrit ve tam RT'yi oyun motoruna taşıma — araştırma + yol haritası (Antigravity)

> **Durum:** AKTİF — 2026-12-25, Claude'dan Antigravity'ye (kullanıcı istedi). Önce [HANDOFF_HYBRID_ANTIGRAVITY.md](HANDOFF_HYBRID_ANTIGRAVITY.md) İş 1.

## Kısa hedef

Genel oyun motorumuzda üç çizim yolu olsun, hepsi aynı sahneyi çizsin:

1. **Raster:** her donanımda tek başına iyi görünen taban (AMD A10 iGPU dahil). Bozulmayacak.
2. **Hibrit:** raster + sınırlı ışın (gölge, dolaylı ışık, seçili yansıma). RTX 3060, 1080p, RoadValley'de
   raster üstüne en çok 3–4 ms; bugün raster 8,8 ms.
3. **Tam RT:** bugün Studio'nun render yolu, oyunda kullanılamıyor. Soru: hangi parça değişirse 1080p çıkışta
   (iç çözünürlük düşük olabilir) 30, sonra 60 FPS'e iner? İnemiyorsa bunu sayıyla söyle.

Hepsinde: Vulkan birincil, AMD/NVIDIA/Intel'de çalışmalı, kamera ve nesne hareketinde kararlı görüntü.
OptiX donuk: yeni özellik almaz, silinmez.

## Bugün elde olan (önce bunları oku, sonra koddan doğrula)

- Hibrit ölçüm ve prob hatası: `HYBRID_RASTER_COST_ROADVALLEY.md`. Mimari: `RAYFUSION_RENDERER.md`, `RAYFUSION_*`.
- Denoise/upscale geçmişi: `RT_REALTIME_DENOISE_UPSCALE_PLAN.md`, `SVGF_SDF_FOG_HISTORY_AND_PERSISTENCE.md`.
  SVGF (`realtime_svgf.comp`, `VulkanRealtimeDenoiser.h`) ve FSR 3.1 var.
- Tam RT maliyeti: `RT_SHADER_COMPILE_LOAD.md`, `RT_FRAME_TIMING_AND_GUIDING_ROLLBACK_2026_10_11.md`,
  `REALTIME_RENDERER_ROADMAP.md`, `MESHLET_STREAMING_ROADMAP.md` (RT kısmı). Shader: `raygen.rgen`, `closesthit.rchit`.
- OIDN: depodaki sürüm **2.3.0**, CPU/CUDA/HIP/SYCL DLL'leri yanında. Kod: `RendererOidn.cpp`,
  `oidn_blend_cuda.h`, `RtApiDenoiser.h`; önceki rapor `oidn_optimization_report.md`.

Notlar eskiyebilir: "yapıldı" yazan her şeyi kaynakta gör, `dosya:satır` ver.

## Araştırma soruları

**A. Endüstri yaklaşımı.** Unreal (Lumen, MegaLights), id Tech, Northlight, REDengine, Frostbite, Unity HDRP; NVIDIA
(ReSTIR DI/GI/PT, NRD, RTXGI/SHaRC, DLSS Ray Reconstruction), AMD (FSR Redstone, FidelityFX denoiser), Intel (XeSS).
Her teknik için: ne çözüyor, ms maliyeti ve hangi kartta, Vulkan'da var mı, lisans, bizde ne eksik.
Birincil kaynak kullan (GDC/SIGGRAPH sunumu, resmî doküman, kaynak kod) ve bağlantı ver.

**B. OIDN oyunda kullanılabilir mi?** En yeni sürümü ve sürüm notlarını resmî siteden/GitHub'dan doğrula, bellekten yazma.
1. Yeni sürümde zamansal (kareler arası) ya da gerçek zamanlı mod var mı; çıktı mı, yalnız duyuru mu?
2. Vulkan ile kopyasız bellek paylaşımı (external memory/semaphore) her üreticide çalışıyor mu? DLL ve sürücü şartı?
3. 720p ve 1080p süresi, `fast`/`balanced`, RTX 3060'ta; bellek ihtiyacı; raster ile aynı GPU'yu paylaşınca ne oluyor?
4. Zamansal kararlılık: 1 örnekle, kamera hareketinde titriyor mu? SVGF ile aynı karede karşılaştır.
5. Karar cümlesi: oyunda gerçek zamanlı / yalnız duran kare ve foto modu / yalnız Studio çevrimdışı. Sürüm yükseltmesi ayrı karar.

**C. Hibrit.** Hangi ışın bütçesi nereye? Dolaylı ışıkta aday yollar: düzeltilmiş prob, yarım/çeyrek çözünürlük ekran GI'si
(bugün tam çözünürlükte ~29 ms), dünya uzayı radyans önbelleği. En fazla iki aday öner, nedenini yaz.

**D. Tam RT.** Kareyi parçalara ayır: birincil ışın, gölge, sıçramalar, yaprak alfa testi, hacim/sis, shader boyutu,
TLAS/BLAS yenileme, denoise, upscale, CPU. Birincil görünürlüğü rasterdan almak (ışınlar yalnız ikincil) neyi kazandırır?
Az örnek + ReSTIR + denoiser'a giden en kısa yol nedir, hangi parçayı bugünkü koddan kullanabiliriz?

## Testler (Antigravity yapar)

- Player, RoadValley'in geçici kopyası; yöntem ve komutlar diğer devir notunun "Ölçüm yöntemi" bölümünde.
- Üç yol × (duran, dönen, yürüyen kamera): GPU/CPU ms, geçiş süreleri, VRAM. Her durum en az iki kez, ters sırayla.
- Kapalı mekân için ikinci sahne: `workshop.rtp` kopyası. Görüntü farkı: çok örnekli tam RT referans; sayıyla yaz, ekran görüntüsü repoya girmez.
- OIDN denemesi motorun DIŞINDA küçük programla yapılsın; mevcut 2.3.0 DLL'lerinin üstüne yazma. İndirme ve kurulum
  için önce kullanıcıya sor (ad, kaynak, boyut).
- Ölçemediğini "ölçülmedi" diye yaz; yayımlanmış başka kart sonucunu bizim ölçümümüz gibi gösterme.

## Teslim: `docs/dev/REALTIME_RT_ROADMAP.md`

1. En üste bir sayfa özet: karar, neden, kullanıcının seçmesi gereken en çok üç şey.
2. Bugünkü kare bütçesi (ölçülen) ve hedef bütçe tablosu, üç yol için.
3. Teknik karşılaştırma tablosu (A) ve OIDN kararı (B).
4. Fazlar, en çok 6. Her fazda: dosyalar, beklenen kazanç, risk, kabul ölçütü, IPC/panel karşılığı, kaç TAM derleme.
   İlk faz bir haftadan kısa ve gözle görülür olsun.
5. Yapılmayacaklar ve nedeni.

Bu görevde motor kodu değişmez (ölçüm için gereken küçük IPC eklemesi hariç, o da diğer notun İş 4'ü).
Yol haritası kullanıcı onayından geçmeden uygulamaya başlanmaz. Commit yok; derlemeyi kullanıcı alır.
