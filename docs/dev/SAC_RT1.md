# SAÇ-RT-1 — Sinematik Vulkan RT, aynı yoğunlukta ölçüm

Kullanıcı 31 Aralık 00:17: raster kabulünden sonra öncelik gerçek sinematik RT. Raster SAÇ-GPU-3 (`a25dac89`) aynen korunur. Bu paket saç fizik/veri aktarımı ve pose-only AS yolunu ölçer; BSDF, ışık, yoğunluk, kamera, spp/bounce veya çözünürlük düşürmez.

## Gerçek referans ve ilk aday

Sahne `docs/dev/.captures/sac1/horse_sac1_c_gallop.rtp`, 1680×945, Vulkan RT, 8 spp, denoiser kapalı; 25.000 coat guide + 975.000 child, 1.312+59.040 yele, 224+10.080 alın, 896+40.320 kuyruk; toplam 1.111.872 guide/child kaydı. Aynı framede (15) render ve ardından gerçek timeline, pause ve ikinci 8 spp render. Ham JSON ve PNG'ler `.captures/sac_rt1/{baseline,candidate,candidate_b}/render/`.

| Ölçü | GPU3 referans | RT1 A |
|---|---:|---:|
| Frame 15 8 spp, saniye | 5.859 | 348.593 (ilk pipeline derlemesi dahil; karşılaştırılamaz) |
| Rt timeline authored pose/s | 2.072 | 1.737 |
| CPU süreç/toplam 16 logical, % | 5.598 | 5.596 |
| loop.frame ms/frame | 527.140 | 618.593 |
| Tam updateGeometry ms/frame | 400.742 | 0 |
| RT guide pack ms/frame | 42.176 | 68.250 |
| RT guide transfer ms/frame | 5.289 | 8.419 |
| CPU sabit fizik adımı | 23 | 0 |
| GPU fizik frame/tick | 0/0 | 7/18 |
| GPU fizik doğrudan RT kopya | 0 | 8 |
| pause sonrası root 3/3, still/held digest | PASS | PASS |
| warm held 8 spp (farklı timeline frame), s | 6.921 | 6.031 |

400 ms eski `updateGeometry` kapsamı önceden gönderilmiş RT işinin fence beklemesini de kapsıyordu; bu değeri saf AS maliyeti veya net kazanım saymıyoruz. A adayı pose-only mevcut skin/refit yoluna geçince kapsam kalktı; toplam süre **iyileşmedi**. Ana CPU solver ve GPU→CPU→GPU dönüşü RT'de kaldırıldı, ama CPU yüzey/pack ve GPU prepass/trace ayrı sorunlar. Frame 15 gerçek görüntüler piksel MAE 0.54068/255, P95 2/255; ortalama RGB 96.02661→96.02709. Stokastik 8 spp görüntü bit-eş değil, ışık değişmedi. İlk RT pipeline derlemesi yaklaşık 5.7 dakika sürdü; warm held süresi ayrı. Held kare referans 12 ve aday 10, bu nedenle warm sonuç katı aynı-kare speedup değildir.

## Veri yolu düzeltmesi B

RT scope GPU3'ün sabit 60Hz guide history/presentation buffer'ını aynı Vulkan RT device üzerinde işler; guide poz/radius GPU→GPU transfer. İki slotlu RT guide buffer mevcut. Yeni split taşıma, canonical transient anatomy skin ve tam guide uzunluğu koşullarında statik bind/palet bağımsız veriyi slot başına version/layout key ile tutar; frame-varying vertex/normal/direction yalnız bir ortak yüzey bloğuna paketlenir, long-guide GPU hole'ları staging'e yazılmaz. Legacy düzen ve explicit CPU/tool/unsupported fallback korunur. RT push 120 B aynı, B-spline low bit; split high bit ve header-relative offsets (ping-pong dahil), segment/AABB ve hit shader ABI aynı. Yeni public API yok. Scope dışında CPU materialize explicit; aynı device ve aralık kontrolü var. Statik cache registry mutex ile güvenli, shutdown'da erase.

Native RTX3060 testi `test_hair_rt_split.cpp`: gerçek rest ve roll referansları, base=0 ve 31; her kombinasyonda 20.480 segment ve tüm AABB bit eşit, toplam 81.920 segment, mismatch 0. Vulkan1.1/1.2 ve 1.3 validator; iki raster expand SPV hash aynı (1.2). Studio A hedefli 7 TU + link, B etkilenmiş 3 TU yeniden compile 19.54/29.73/15.27 s, link 7.34s. 6 Player /Zs PASS, IPC audit 1115/49, file-growth PASS. Standard Studio exe değiştirilmedi. RT1B.exe ayrı aday. Gerçek B sonucu aşağıda.

## Sonraki GPU odak

Bu incelemede somut kaynak bulgusu: `uploadHairGuidesGPU` bütün grooms için tek AABB BLAS kuruyor. `m_hairAnyDynamic` herhangi bir groom dinamikse bütün BLAS'ı **her kare MODE_BUILD** ile kurduruyor. `recordHairBlasRefit` yorumunda önceki büyük groom cadence denemesi traversal BVH bozulması yüzünden geri alınmış; tümü için refit/hızlı build'i körlemesine açmak doğru değil. 1M kısa coat ve ~112k uzun dinamik hair için farklı hareket karakteri var. Sonraki kontrollü çalışma: GPU timestamp ile expand, BLAS build/refit, TLAS ve ray dispatch'i ayır; kısa/uzun grooms BLAS ve segment ofset tasarımını doğrula (üç hit shader şu an primitive ID ile doğrudan birleşik SSBO indeksliyor; çoklu BLAS için deterministik mapping gerekir); current-quality referans + pose/segment/AABB + görüntü + traversal testi. TLAS yeniden-build/refit ordering tek kopya AS fence güvenliği korunarak doğrulanmalı; mevcut prepass yorumları ile gerçek TLAS update yolu uyuşmuyor, kapsam açık. RT gather (GPU skin output → short goal + surface) ayrıca GPU3'teki canonical GPU skin gather path ile yapılabilir, burada henüz CPU tam poz yüzeyi var. HDR RayFusion/RT parite ayrı aydınlatma paketi; RT sinematik kaliteyi raster LDR sabit ışığa uydurmak yok.

## B gerçek ölçüm (linked, optimizasyon işçisi açık)

- 18 loop, 17 GPU physics frame / 43 fixed tick, CPU fixed step 0, 18 RT doğrudan physics copy; ray trace ve shadow taşıma değişmedi. 2.0684 authored pose/s; CPU %9.28 (arka planda pipeline optimizer açık), 507.275 ms/loop. RT pack **42.176 → 7.661 ms/frame** (%81.8 azalma), transfer **5.289 → 2.282 ms/frame** (%56.9 azalma), toplam hair RT upload **48.999 → 10.964 ms/frame** (%77.6 azalma). B karşı A pack 68.250 → 7.661. B frame15 PNG SHA A ile **tam eşit**. B before/after + held/after guide digest eşit, 3/3 root; max mm 0.000328, 0.000283, 0.000225. B VRAM 4.385 GB (referans yaklaşık 4.581GB; farklı runtime/pose, saf cache kazancı değil).
- GPU timestamp `camera_rt_dispatch`: 22 sample, 1680×945, ortalama **361.956 ms**, max 761.018 ms, 0 failed; mean frame ~507ms. Tam eşleşmiş GPU prepass zamanları henüz ayrı ölçülmedi. Bu nedenle toplam FPS artışı yok (baseline 2.072 → 2.068), **RT performans paketi KISMİ**. Held frame21 8 spp 7.75s; referans frame12 ile birebir hız kıyası değil. Test exit0, uygulama exit0, forced=false, dump/log değişmedi; exe SHA 8F31F4BB737DF1C9576AE58F554CD156F3778005F27AAA96A4868FC7E05532B2.
- İlk `render.start` 354.312s; actual pipeline status linked, compile_seconds 348.902 (cache_hit=false; cache_loaded 36.34MB), `library.volume` **348.155s**, `library.surface` 85.401s, `library.hair` .811s, son `link` .00934s (kütüphaneler paralel, toplamları wall değil). Önceki hızlı linked yöntem var; bu olay saç shader derlemesi değil, volume library cold/driver cache miss. `RT_VK_PIPELINE_LIBRARIES=1` sonraki doğrulama için optimizer'ı kapatır ve linked yolunu zorlar. Kullanıcıya açıklandı.

## Son güvenlik adayı: forced linked + gerçek GPU shadow

Kullanıcı 00:51 hızlı shader yolunu hatırlattı. Güncel `VulkanRTPipelineBuild.obj` zaten doğru; B auto modu linked idi ama cold volume library pahalıydı. Son koşu `RT_VK_PIPELINE_LIBRARIES=1` ile **0.48468 s** pipeline ready, variant linked, optimizer=false, cache=true; kullanıcı önerisi doğrulandı. Yeni işlem, 8 spp frame15 4.563s, held 4.265s (farklı pose ve shadow capture; baseline ile katı speedup iddia yok). Final kaynakta pose-only yalnız gerçek RT saç playback, eski non-hair/edit/seek yolu korundu; guide buffer yok edilince slot version cache temizleniyor. Main 31.54s, VulkanBackend 18.00s, link 6.21s; final aday `RayTrophiStudio_RT1Final.exe` SHA DB43B6D85AD66E91E2CF2CAC8CE3FC9CC52F147F75AF4B295B8903240A665263.

Gerçek RT GPU shadow doğrulaması: 19 solver batch, 45 sabit tick, 2.957.312 sample, **0 mismatch**, max 0mm (bit eş p/prev), CPU normal fixed step 0, roots 3/3 max .000349/.000286/.000220 mm, still/held digest eşit. Frame15 GPU3 PNG ile MAE .53309/255, P95 2/255. Shadow doğrulaması performance benchmark değildir (ek CPU hesap/readback), uygulama/test exit0, forced=false, crash değişmedi. Ham `.captures/sac_rt1/final_linked/`.

## Gerçek RT trace izolasyonu (aynı 1680×945, frame15, 8 spp, linked)

İlk deneme `.captures/sac_rt1/isolation` görünürlük/material ayarlarını geri getirdi, fakat yele guide SHA değişti; full A/B GPU süreleri de ~346/829ms. Bu sebeple o A/B katı speedup değil. Bir kez daha her koşulu temiz kayıtlı sahneden açtım, `sample_index=0..7` gerçek ardışık ray dispatch timestamp dizisini seçtim (viewport örneği dışarıda). `.captures/sac_rt1/isolation_clean/render/report.json` ve yedi gerçek PNG. Koşullar yalnız tanı, kaynak/ayar kalıcı değiştirilmedi.

| Koşul | 8 spp wall s | gerçek RT dispatch mean ms |
|---|---:|---:|
| Full A | 6.344 | 645.466 |
| 975k coat child | .922 | 40.542 |
| 109.440 uzun child | 5.750 | 591.529 |
| Hair gizli | .781 | 24.760 |
| Tanı: selfShadow=0 (3 cinematic bounce korunur) | 4.735 | 452.718 |
| Tanı: cinematic_bounces=0 (selfShadow korunur) | 2.000 | 168.516 |
| Full B, temiz kayıt | 6.140 | 615.293 |

Tüm yedi koşulda görünür guide'lar edit öncesi/sonrası eşit, render sırasında tüm guide SHA eşit; **farklı fresh open koşullarında uzun guide SHA full A ile aynı değil** (full B de farklı; görüntü A/B MAE .540/255). Bu, mevcut dinamik guide pose/seek lifecycle karşılaştırmasının ayrı araştırılması gerektiğini gösterir; bu sayılardan matematiksel kesin hız oranı veya kalite eşitliği çıkarmıyoruz. Actual coat-only görünür digest full A ile eşit. İki ayrı koşu da aynı güçlü yönü gösterdi: uzun yele/kuyruk trace maliyeti kısa coat'tan çok yüksek ve cinematic devam + deep shadow maliyetli. İlk koşuda gerçek 0..7 trace yaklaşık 346/36/333/22 ms; ikinci koşuda 645/41/592/25 ms. Kaynak scene nominal 1.111.872 kayıt; AABB worst slots **6.735.480** = 4.875.000 kısa coat (%72.38, P4×5 span) + 1.860.480 uzun (P16×17 span); hepsini dinamik diye MODE_BUILD etmek bir sonraki AS ölçümünde ayrıştırılacak.

Bu aşamadan sonra RT-2 önceliği iki bağımsız taraf: (1) gerçek GPU prepass timestamp, kısa/uzun BLAS ayrımı ve TLAS güvenli ordering; (2) uzun kıl `hair_closesthit`/`hair_transport` üzerinde aynı 3 cinematic bounce, aynı deep shadow, aynı ışık ve yoğunluğu koruyan matematiksel eşdeğer hesap hoist/cache, intersection ve traversal. Kesin shader A/B için **aynı donmuş guide buffer/digest** (sahne yeniden açma dinamikleri değiştiriyor) ve aynı seed/görüntü referansı. Quality toggle yalnız tanı, varsayılan olarak kapatılmadı. Linked pipeline cache ile son iki test 0.142/0.126s hazır, optimizer=false. Her iki app exit0, test exit0, no dump. Final performans **KISMİ**: veri aktarımı ve GPU solver düzeltildi, toplam RT animasyon FPS artışı ve HDR parity halen açık.
