# SAÇ-RT-4 — short/static ve long/dynamic BLAS ayrımı

31 Aralık 2026, kullanıcı kabul edilmiş RT-3 ana EXE üzerinden devam istedi. Amaç bütün 6.735.480 AABB'yi her pozda MODE_BUILD'e sokmak yerine statik coat'u refit (32 refit'te bir build), dinamik uzun kılları her pozda taze MODE_BUILD ile tutmak. Yoğunluk, fizik, kök cache, optik, BSDF, 3 cinematic bounce ve selfShadow=1 korunur. Ana RT-3 EXE değiştirilmedi.

## Kaynak tasarımı

- HairRtBlasSplit.h/inl, RendererHairUpload.inl: per-groom useDynamics bilgisi private scoped; dispatch ve segment sırası hiç yeniden düzenlenmez. Ardışık aynı dinamizmli aralıklar mevcut AABB buffer'ın device-address alt aralıklarını ödünç alır; tek segment SSBO, tek AABB buffer, mevcut material/strand ID ve aynı push korunur. Her BLAS kendi scratch'ı (build/update max) ve AS'ı. Kendi allocation/build veya TLAS preflight başarısızlığında birleşik fallback, başka sahipli handle yok.
- Split yalnız doğrulanmış split-payload anatomy, mixed static/dynamic, geçerli shader trio kurulmuş, tonemap path ve sınırlı instance sayısı; segment base 23 bit içinde, en çok 8 contiguous run, tutarsız count/offset/limit → birleşik. TLAS gl_InstanceCustomIndex bit23 marker ve kalan 23 bit segmentBase; three hair hit stages globalSegment=localPrimitive+base; shadow RNG dahil eski global ID. CPU/legacy untagged aynı. Hit group, descriptor, push, SBT/IPC ABI değişmedi.
- Legacy hair_intersection/hair_closesthit/hair_shadow_anyhit SPV yeniden derleme SHA bit eş. Optional üç _split.spv varyantı compile_shaders.ps1 planında -DHAIR_RT_SPLIT_BLAS=1, ancak bütün üçü varsa yeni host yükler; eski EXE isimleri görmez. Gerçek pipeline install onayı olmadan split yok. Üçü vulkan1.3 scalar-block-layout spirv-val PASS, kaynak/Release SHA eş; base shader'lar hiç dağıtılmadı/değişmedi. RAYTROPHI_HAIR_RT_SPLIT_BLAS_OFF=1 birleşik kontrol; *_SWITCH dosyası opt-in aynı cihaz A/B için, normal yolda dosya okuma yok.
- GPU prepass expand→BLAS read barrier, bağımsız build/refit, AS write→AS read/write barrier ve mevcut recordTLASRebuildInPlace AFTER hair BLAS. Aynı TLAS handle, address, instance array ve scratch, descriptor/alloc/destroy yok. Gerekirse kayıt öncesinde drained updateTLAS; split TLAS create başarısızsa birleşik fallback. Hareketli instance array CPU yenilemesi yalnız gerçek transform, mask, custom ID, SBT, flags veya adres değişirse (veya GPU instance source/uyumsuz durum). Son compute/AS write→RT read barrier segment shader read dahil. Önceki in-flight trace fence korunur. Clear/rebuild/device teardown private state temizler. VulkanBackend genişlemesi yerine hair-specific .inl, file-growth guard PASS.
- Native plan scripts/test/test_hair_rt_blas_plan.cpp: gerçek at 2 run ve reorder 3 run, 13.470.960 global segment indices exact; disabled/missing flags, gap, 24-bit overflow fallback; untagged legacy exact. Bu CPU plan testi, GPU hit görsel kanıtı ayrı.

## İlk gerçek aynı-device A/B

RTX3060 1680×945, 8 spp, disposable horse_sac1_c_gallop.rtp; linked pipeline cold 312.997s (başlangıç, render maliyetine katılmaz). 173/173 GPU timestamps. 36 combined ve 36 split full örnek: combined BLAS37.416ms, split15.124ms + TLAS.041ms =15.165ms (~22.25ms/59.5% kazanç). Expand13.809→13.826ms. Same fixed pose15 tüm dört groom guide SHA birebir; 8spp A/B/tekrar trace667.589/431.216/458.010ms (ilk A varyanslı), görüntü MAE AA .533, AB .590. Test/app exit0, yeni dump yok. .captures/sac_rt4/ab.

## Son nihai A/B (güvenlik düzeni + gerçek 24 spp)

RayTrophiStudio_RT4Final.exe SHA BCD1B21A810A9971D74FA7144E860BD50F46F5E6998748535289FD5AD2B36F8F. Studio Renderer ve VulkanBackend hedefli /0 hata, son VulkanBackend .inl compile 16.28s, /DEBUG:NONE link3.60s. Önceki iptal edilen standart MSBuild'in iki sıfır-byte geçici RtApi/RtApiDemBonds object'i aynı Release bayrakları ile onarıldı; unrelated kaynak değişikliği yok. Player /Zs2/2 PASS, guard+IPC audit1115/49 PASS. Standard tam Studio/Player derleme iddiası yok.

Same device, aynı EXE, aynı 1.11M density 4 groom (975k coat +109.44k long children), aynı frame15 guide hashes, 3 cinematic bounce/deep shadow. 158/158 valid timestamp. .captures/sac_rt4/final_ab:

| Durum | AABB | n | Expand ms med | BLAS ms med | TLAS ms med | AS toplam med |
|---|---:|---:|---:|---:|---:|---:|
| Tam birleşik | 6.735.480 | 36 | 13.786 | 37.277 | 0 (eski yol) | 37.277 |
| Tam ayrık | 6.735.480 | 31 | 14.159 | 15.175 | 0.041 | 15.216 |
| Coat yalnız refit | 4.875.000 | 68 | 10.794 | 4.848 | 0 | 4.848 |
| Uzun yalnız build | 1.860.480 | 17 | 2.854 | 10.611 | 0 | 10.611 |

**AS net -22.061 ms / %59.2**, expand+AS yaklaşık51.063→29.375ms (-21.688ms). İlk ve nihai ölçüm birbirini doğruluyor. Render tracked device local farkı yalnız ~3.4 KB aynı fixture full; ilave segment/AABB buffer yok. TLAS in-place ~41 mikrosaniye. Linked sıcak derleme .373s; shader varyantları hot cache ile hızlı.

24 spp sabit poz matched all guide digests (4 grooming SHA aynı; her render önce/sonra stabil). Trace A/B/A2 467.213/452.092/455.144ms; split sabit-pose trace regression göstermedi. Pixel A/A2 MAE .16861/255; A/B .22982, A2/B .22915, P95 her üçü 1/255. Blur radius4 MAE .04815→.05412/.05424; kanal ortalama imzalı fark mutlak max .0022/255. Görsel gözlemede coat/yele/kuyruk/kök/siluet/gölge aynı, ekstra fark küçük, referans gürültüsünden biraz yüksek; **bit eş PNG veya gürültü kesin eş iddiası yok**. BSDF/density aynı, sahne save yok.

Tam playback ilk run combined2.213→split2.393 pose/s, repeat combined1.238 vs split1.179. Nihai combined2.175 vs split1.182, repeat combined1.252 vs split1.365; kontrollü aynı guide poz serisi değil. GPU trace median nihai combined 331.9/721.3ms, split795.2/626.4ms. Uzun groom dinamiği/traversal varyansı baskın, bütün render FPS iyileşti denmez. Coat-only 11.10pose/s / trace37.11ms, long-only1.39 / trace719.70ms. **AS paket hedefi geçti, genel RT playback hedefi KISMİ.** Ayrık TLAS gerçek değişen sınırları yeniden hesaplar; legacy birleşik eski prepass TLAS davranışı korunuyor, bu nedenle hareketli frame hızını tek başına kalite kıyası sayma.

## Lifecycle final

scripts/test/rt_hair_rt_blas_lifecycle_ipc.py: split aktif 2×project.new/reopen, 15→30→15 seek, 6/6 gerçek 2spp still guide önce/sonra eş; coat frame15 SHA dfcb1a8…41d her reopen/seek, frame30 6308f7ac…644c. 18/18 timestamp, 15 gerçek full split kaydı, iki long-only geçiş, bir combined ısınma; test/app exit0 / dump yok. .captures/sac_rt4/lifecycle. Üç koşu toplam 349/349 geçerli GPU timestamps (173+158+18), üretim eski EXE SHA D4737133…EE28 halen yerinde.

## Devir

Hedeflenen BLAS bölümü kabul adayı, standard main EXE **RT3** aynen durur. Final RT4 ayrı aday x64/Release/RayTrophiStudio_RT4Final.exe. Yeni trio kaynak/Release aynı, legacy/raster unaffected. User görsel/ana EXE kabulünden sonra bu aday ana yol olabilir. Sonraki RT-5, uzun hair trace maliyetini aynı sabit guide SHA ile bounce/shadow/intersection ayırmalı ve motion seek/dinamik geçmişinin provizyonunu izole etmeli; 300–800ms trace baskın. Kalite azaltmaya, rastgele refit cadence'e veya tek ölçümden tüm FPS kazancı iddiasına gidilmemeli.
