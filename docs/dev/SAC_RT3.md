# SAÇ-RT-3 — GPU bind-root önbelleği

31 Aralık 2026, kullanıcı devam ve bu oturum için derleme/commit onayı verdi. Hedef SAÇ-RT-2’de ölçülen coat genişletmesinin tekrar eden bind-space yüzey seçimi, barycentric koordinat, RNG ve nearest-three KD hesabını poz başına yeniden yapmamak. Yoğunluk, eğri, fizik, BSDF, 3 sinematik sekme ve deep-shadow aynen kalır. Uzun saçın trace maliyeti ayrı pakettir.

## Uygulama

- Private HairRtBindCache.h: bir VkDevice başına tek device-local, 64 byte/child RootBinding. 1.084.440 köklü child ×64 = 69.404.160 byte (~66.19 MiB). Anahtar mevcut split batch layoutKey'deki gerçek mesh/groom sürümleri, seed, çocuk/guide sayıları, bind blokları ve offset'ler; poz verisinin kendisi anahtara girmez. Görünürlük veya layout değişiminde güvenli epoch yenileme. 128 MiB tavanı ve maxStorageBufferRange sınırı; tahsis başarısızsa sınırlı dummy ve eski hesap yolu.
- GPU kayda kendi tamamlanan sample'ının epoch'unu guides.w içinde yazar; geçersiz/bare root da epoch alır. Host submit edildi diye root geçerli sayılmaz. İlk tahsiste sıfırla, 32-bit wrap'te sıfırla; compute-write→compute-read/write buffer barrier. Header h+1.w epoch, push bit31 split, bit30 cache-enable, bit1..29 kayıt ofseti, bit0 spline. 120 B push / 128 B layout; segment, AABB, hit/SBT ABI aynı. Project.new temizler, pipeline/device teardown serbest bırakır. CPU/legacy fallback aynı.
- Opsiyonel hair_expand_cached.spv (5 descriptor): standart compile_shaders.ps1 planında aynı hair_expand.comp + HAIR_RT_BIND_CACHE=1; yeni host bunu seçer, yoksa veya pipeline kurulamazsa hair_expand.spv. Eski binary'ler 4 binding eski SPV'yi okumaya devam eder. Önceki .spv bit eş: F7C1D3CC03054665764F6AC31E99819DF1503B26554607CDF472859B81C17649. Yeni kaynak/Release iki SPV SHA 63E345D025B33833084662C83BF6F0F40EF338D36C23E7A40026314684CA223F; Vulkan 1.1/1.2/1.3 spirv-val PASS. RayFusion iki raster SPV yeniden derlendi, SHA bit eş (FE046B50… ve 9ABDD381…). RAYTROPHI_HAIR_RT_BIND_CACHE_OFF=1 tanısal eski hesap yolu.

## Doğrulama

Native gerçek RTX 3060, horse_rest.bin ve horse_roll.bin. scripts/test/test_hair_rt_bind_cache.cpp: iki ayrı cache offset/groom, salt legacy, cache disabled, cold, warm, 31-vec4 ping-pong rebase, aynı epoch'ta guide ve poz vertex lane'lerine +20 mm hareket, sonraki epoch/seed ile invalidation. Her ölçümde 20.480 segment; 4 senaryo × 5 karşılaştırma = 409.600 segment ve 2.457.600 AABB float karşılaştırması bit eş. Warm/moved kayıt baytları değişmedi; yeni epoch tamamı GPU tarafından yazıldı; ayrık prefix korunuyor. İlk aday farklı math yolundan bit eş değildi; ortak evalRootedChild tekleştirildi, sonraki aday geçti. Native log .captures/sac_rt3/rt_bind_cache_native.log.

Studio 3 etkilenmiş TU hedefli compile başarılı; debug PDB link'i beklediği için kendi iki denemesi durduruldu, aynı object set ile /DEBUG:NONE /INCREMENTAL:NO link 5.64s / exit0. Ayrı x64/Release/RayTrophiStudio_RT3NoPdb.exe SHA D47371338E384CDFDE4C3EDE1D2BF3E61EBE076B07DBFAAFE395D12FE81FEE28. Ana EXE korunuyor. Player üç etkilenmiş TU /Zs PASS; check_file_growth ve IPC audit 1115/49 PASS. Standard Studio/Player build ayrı kontrol listesinde. Yeni Vulkan shader varyantı eski binary'yi bozmaz.

## Canlı aynı EXE A/B

RTX3060, gerçek named disposable Studio, horse_sac1_c_gallop.rtp, 1680×945, 8 spp; RT_VK_PIPELINE_LIBRARIES=1, cache hot .159/.391 s. Aynı EXE/hash; OFF: RAYTROPHI_HAIR_RT_BIND_CACHE_OFF=1; ON normal. GPU timestamp prepass (trace/TLAS hariç). 134/134 OFF ve 147/147 ON valid, ikisi de test/app exit0, crash/dump yok.

| Durum | AABB | OFF n / expand med ms | ON n / expand med ms | OFF / ON BLAS med ms |
|---|---:|---:|---:|---:|
| Coat-only refit | 4.875.000 | 70 / 25.132 | 79 / 10.834 | 4.862 / 4.858 |
| Full dynamic | 6.735.480 | 33 / 27.698 | 39 / 13.437 | 37.275 / 37.241 |
| Long-only dynamic | 1.860.480 | 21 / 3.279 | 21 / 3.084 | 10.333 / 10.331 |
| Coat periodic build | 4.875.000 | 2 / 24.753 | 2 / 10.729 | 27.205 / 27.279 |

**Aynı EXE OFF→ON: coat 57% (-14.30ms), full 51% (-14.26ms).** Önceki RT2 29.262→10.834ms (-63%), full 28.999→13.437 (-54%). Trace ve BLAS kalite değişikliği yok. VRAM render tracked farkı 69.404.096 B (tam kayıt tamponu eksi 64B dummy), viewport aynı 935.726.720 B. Coat playback 10.666→12.161 pose/s (~14%); full ilk 2.133→2.220, tekrar 1.171→2.133, long 2.537→2.324. Full/long toplam FPS varyansı büyük: bu paket için yalnız prepass kazancı kesin, tüm cinematic FPS çözüldü denmez.

Coat guide SHA dfcb1a8…41d tüm A/B still ve iki run arasında aynı (1.000 sampled guide of 25.000), 3 bounce ve selfShadow=1 restore exact. ON coat trace 38.547/38.565ms, OFF 42.451/39.243ms. İki 8spp görüntü A vs B stokastik MAE: within ON .39260, within OFF .39309; OFF/ON .39211 (A), .39365 (B), P95 1/255. Görsel fark normal referans tekrar gürültüsü içinde, bit eş PNG iddiası yok. Density ve shader BSDF aynı. Tanısal bounce0 yalnız ölçümde, restore edildi.

Lifecycle: scripts/test/rt_hair_rt_bind_lifecycle_ipc.py aynı cihaz iki project.open/new, 30→15 seek, coat görünür, 2spp gerçek still. 4/4 aynı guide hash, 2/2 project.new boş groom, test/app exit0, crash yok. .captures/sac_rt3/lifecycle. A/B rapor ve CSV .captures/sac_rt3/profile ve profile_off. Bu disposable testler proje kaydetmedi.

## Sonraki bağımsız iş

Birleşik dinamik BLAS hâlâ ~37.24 ms. Mevcut bağımsız coat refit 4.86 + uzun build 10.33 = 15.19ms, teorik ~22ms fırsat. RT-4: ayrı short/static ve long/dynamic BLAS, tek segment/AABB SSBO taşımadan alt aralıklar ve global segment kimliği; shader RNG/primitive ID, TLAS güncelleme sırası, fence, görünürlük, seek, topology, fallback ve native/live A/B kanıtlanmalı. Uzun hair trace yüzlerce ms baskın, ayrı shader matematiği optimizasyonu; kalite düşürülmeyecek.


## Kullanıcı kabulü ve ana EXE — 31 Aralık 10:17–10:23

Kullanıcı RT-3 kabul kriterlerini onayladı, bu shader/EXE'nin ana yapı olarak ilerlemesini istedi. Standart Studio Release artırımlı MSBuild denendi; proje ilgisiz çok sayıda TU'yu da yeniden derlemeye başlayınca kendi derlemesi durduruldu (link başlamadı, önceki EXE hash'i değişmedi). Bu bir tam build PASS değildir. Kabul edilmiş RT3NoPdb adayının **aynı byte'ları** ana x64/Release/RayTrophiStudio.exe'ye atomik alındı; SHA D47371338E384CDFDE4C3EDE1D2BF3E61EBE076B07DBFAAFE395D12FE81FEE28. Önceki EXE SHA 2DAC676E…0329 yedeği .captures/sac_rt3/main_deploy/RayTrophiStudio_before_RT3.exe; kaynak/Release cache shader SHA 63E345D0…223F. RayTrophiPlayer.exe değiştirilmedi; eski PDB yeni sembol dosyası değildir. Standart build sonraki uygun derleme penceresinde tamamlanacak.

Ana EXE adıyla gerçek named disposable Studio lifecycle tekrar 26.24s: 2× open/new, 4/4 seek ve guide SHA dfcb1a8…41d, gerçek 2spp still; test/app exit0, no crash/dump. Log .captures/sac_rt3/main_deploy/lifecycle. Kullanılabilir ana referans: bu test edilen binary + cache shader, 6ba8e20d kaynak. RT-4 bunun üzerine ilerler. Bulut kaynakları ve SPV'leri değiştirilmedi.
