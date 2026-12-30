# HIZ-2 · Tam kürk ve saç düzenleme

> **Durum:** ARŞİV — 21:33 derlemesinde canlı: 0,63 → 3,1 kare/s; hız dışındaki kapılar geçti, devamı HIZ-3. Kaynak, üç SPV, bağımsız denetimler ve eski motorla gerçek yeni görünüş adayları hazır. Yeni Studio/Player artımlı derlemesi ve canlı kabul bekler. **30 kare/s hedefi geçmedi.**

**DÜZELTME (Claude, 30 Aralık):** 101 ms kılavuz/deri/renk tamponlarının `CPU_TO_GPU` (sistem belleği) olmasıymış; her çocuk PCIe üzerinden rastgele okuyordu. Kare başına bir kopyayla aygıt belleğine alındı (`HairRasterGpuVulkan.h` + test düzeneği): aynı RTX 3060 testinde sıcak 7,3–7,5 ms, soğuk 40 ms, kopya dahil; RT/raster farkı 0, sıcak/soğuk 0 farklı float. Aşağıdaki "9,9 FPS tavanı" GEÇERSİZ.

## Altı maddenin durumu

| Madde | Kaynak ve kanıt | Açık kabul |
|---|---|---|
| 1 RT geciktirme | RendererHairUpload.inl / HairUploadPolicy.h: Material/Solid/Matcap gerçek editor raster yolu RT upload etmez; ayrı rt_pack, rt_transfer, rt_cpu_fallback, rt_deferred sayaçları. Main Rendered geçişinde güncel paletle, render.start zaten Rendered ise açık çağrı. Aynı kare geçerli BLAS varsa ikinci çağrı birleşir; defer/BLAS kaybı birleşmez. | Yeni Studio'da oynat→dur→render ve taze açılış aynı poz/görüntü, Material rt_upload=0. |
| 2 Tek pozlu yüzey | HairSurfaceFrame.h: tek flat skinned mesh için aynı frame/palet/aktör transform/shape ağırlıkları/scene generation ile bir vertex skin değerlendirmesi, groom başına CDF/kd bind yapısı yalnız bind değişiminde. Gerçek pose/renk/yön taze; epoch aynı kare editte cache'i atlatır. Scene clear/remove/rename/regenerate/rebind/markDirty invalidation. 16 groom/262.144 vertex/524.288 face sınırı; eski legacy/multi/atıl fallback. | Yeni canlı sim.hair / surface sayaçları; RT GPU nearest3 talep edilen render dispatch'lerinde hâlâ hesaplanır (rasterda GPU kayıt saklanır). |
| 3 GPU raster | HairRasterGpu: aynı cihaz, ortak GLSL, 64 B root bind; device-local çizgiler; CPU üretimi/292 MB line transferi yok. RT/raster kontrol noktası farkı 0; eski/yeni RT segment ve AABB bayt eşit; GPU-local tam yük fence 101–102 ms. | 30 FPS **FAIL**; raster çizim/driver/sim süreleri canlı ayrıca. |
| 4 hair.update tarama | HairGroomEdit / RtApiHair / HairSystem: visibility/child-only kılavuzları yeniden üretmez, stil mevcut yol üzerinde; topology gerçek değişince generate, preset aynı politika; undo/redo; 32×8 yerel test. | Yeni Studio canlı bit-eşit gizle/göster, clump ve undo/redo. |
| 5 görünüş | BodyMane/HorseLongGroom: koyu, dar yansıma, dağıtılmış ince uçlar; uzun tel adedi 111.872 aynı; 2.400.960 yele temas örneğinde 0 içeri giriş. 4 gerçek yeni aday PNG. | Kullanıcı görsel kabulü, yeni motor canlı temas. |
| 6 kayıt açılış shape fallback | Soğuk 20:58 RT aygıtında skinningPipeline yok: 5 kare 10 fallback 84,63 ms. Bir RT warmup sonrası aynı sahnede 9 kare 0 fallback. RtSkinningWarmup.h ilk gerçek batch öncesi lazy init. | Yeni taze süreçte önce hiç RT render etmeden kayıt aç→Material dörtnal, fallback=0. |

## Ölçüm ve kalan maliyet

20:58 canlı taban 0,63 FPS (panodaki tam kürk). Ayrı eski 20:58 soğuk tanı: 5 gerçek profilli kare, hair.upload 7.242,5 ms/5, raster_lines 1.875,7 ms/4 (transfer dahil), raster_transfer 391,2 ms/4, sim.hair.step 1.127,0 ms/16. Kaynakta Material saçının ikinci kez RT compute yoluna taşındığı belirlendi; sayaçların kapsamları iç içe, üst kapsamdan altları iki kez çıkarmıyoruz. Yeni kaynakla 780 ms tasarrufu canlı ölçmeden ilan etmiyoruz.

Raster çizim seti nominal 975.000 kısa×3 + 109.440 uzun×15 = 4.566.600 segment, 9.133.200 vertex. **LOD/görünürlük/tel sayısı azaltılmadı.** RTX3060 gerçek bağımsız Vulkan fixture (gerçek at rest/roll yüzeyi, sentetik kılavuzlar, uzunlar tek groom grubu): aygıtta 292.262.400 B VBO + 69.404.160 B sabit kök kayıtları, 24.057.048 B host-visible giriş (kılavuz/skin/renk, statik lane dahil). Toplam 385.723.608 B tahsis yükü, motor/driver VRAM toplamı değil. Soğuk 237,517 ms, sıcak 101,578/101,332/101,155 ms fence dahil. KD-siz sıcak varyant seçildi; P4 uzmanlaştırması 102–106 ms ve 134 float yuvarlama farkıyla reddedildi. **Yalnız genişletme 101 ms ≈ 9,9 FPS teorik üst sınır (bu ölçümde çizim/sim/diğer masraf yok).** Bu gerçek Studio FPS'i değildir. 30 FPS başarısı yazılmadı. Yeni gerçek çizim sayacı ayrıca gerekli; sonraki yetkili optimizasyon kompakt nokta akışı/instanced ribbon ve geometry shader masrafını ölçmeli; bu paketin dışına iş açılmadı.

Render.hair.raster_pack_submit (pack + submit), raster_gpu_pack, raster_gpu_guide_transfer, raster_gpu_dispatch, rt_upload/pack/transfer/cpu_fallback/deferred; hair.surface.mesh_pose/groom_pose/bind_build/uncached; sim.hair.guide_pose/restyle/constraints ayrı. Player editor line overlay çizmediğinden RT yolu korunur. Rendered'a geçişte raster VBO/bind tamponu boşaltılır; raster geri dönüşü mesh cache sağlamsa bile güncel hair çağrısı alır. Proje kapanışında GPU/CPU cache temizlenir. CDF/nearest3 için bind anahtarının exact veri karşılaştırması raster GPU'da yapılır; RT nearest3 cache ileride ayrı ABI/ölçüm gerektirir.

## Gerçek görünüş adayı — eski 20:58 exe

SAÇ-1 C sahnelerinin ayrı kopyalarına yalnız üreticinin yeni üç groom JSON+bin blokları aktarıldı; aynı kamera, güneş35°, az130/40, 32 spp, 1680×945, denoiser kapalı. `docs/dev/.captures/hiz2/look/`:
- hiz2_head_sun130.png / hiz2_head_sun40.png: 9,95 / 9,05 s.
- hiz2_tail_sun130.png / hiz2_tail_sun40.png: 13,05 / 13,83 s.
- Dört render tepe **4,276 GB** process VRAM (4.275.888.128 B). EXE CA6170DD…D43D69, mevcut eski shader ile alındı; yeni kaynak GPU performans kabulü değildir.
- Önceki C (20:09) aynı açıdaki mane içi üç sabit RGB yaması: az130 P95 luma 106,4/113,8/112,4 → 78,6/86,8/87,0; az40 115,0/125,5/122,4 → 85,3/96,1/95,9. Bu yamalarda Y>65 ve RGB range<20 olan nötr parlak piksel payı %20,27–51,78 → %0. Yalnız seçili yamalar, bütün saç segmentasyonu değil; farklı exe ve geometri değişimi dikkate alınmalı. Görsel olarak daha koyu sıcak yansıma ve daha ince farklı uçlar; gri gümüş bant azalıyor. Küt uçların iyileşmesi gözleniyor; beyaz tek-piksel/firefly ve siyah gölgeler G-3'e ait, filtre/ışık hilesi yok.
- Üretici kök hatası max 0,000211 mm, dörtnal kılavuz kök 0,000084 mm, 2.400.960 örnekte yele deri içi 0 (offline gerçek 61 poz). Canlı tüm çocuk eğrilerinin temas kabulü değildir.

## Denetim

- Native `test_hiz2_surface_frame.cpp`: gerçek 95.074/190.144 at rest+roll yüzeyi, iki groom bind cache, 4.096 çocuk karşılaştırması tam eşit; pose-only CDF ve kd yeniden kurulmadı. Cold 16,06 ms, pose-only 3,20 ms, aynı kare iki cache hit 1,82 ms (verilen posed vertex sahte değil arşivden; skin evaluation ve canlı frame dahil değil). Aynı-frame epoch, map, guide bind, geometri replacement ve RT route koşulları PASS.
- Native RTX3060: gerçek rest/roll 4.096/poz, RT AABB/record 0 fark, raster/RT CP 0 fark, raster/CPU CP max 0,001413 mm (roll 0,000478), kök 0,000269 mm. Warm/cold byte equal; bare ret testi PASS. Shader 3 SPV Vulkan1.2/1.3 val, Source/Release SHA eşit. `HIZ2_GPU.md`.
- Native hair style 32 curves/256 points, bit eşit child/visibility route; `HIZ2_UPDATE.md`. Shape native warmup contract, eski motor gerçek causal control ve 4/4 syntax, `HIZ2_SHAPE.md`. Üretici 2/2 syntax ve hareket, `HIZ2_LOOK.md`.
- Release MSVC 19 benzersiz Studio/Player TU /Y- /Zs (tam derleme/link değil); ana 11 `.captures/hiz2/root/checks.json`, diğer maddeler kendi raporunda. `check_file_growth.py --lower` yalnız VulkanBackend -23 ve Renderer -622 satır sınırı (645); guard + IPC audit PASS (1115 dispatch, 49 prefix, 1101 descriptor, 1036 documented, 791 params). No commit.
- Canlı yeni kabul: `scripts/test/rt_hiz2_hair_deferred_ipc.py` (tam görünür dörtnal iki pencere, RT upload sayısı, shape fallback, root, peak VRAM, oynat-dur ve fresh saved snapshot aynı kare/guide/pixel eşliği; eşitlik yoksa açık FAIL), `rt_hiz2_saved_shape_ipc.py` (cold), `rt_hair_style_update_ipc.py` (gizle/göster/preset). Yeni EXE olmadan bu kapılar çalıştırılmadı. `NEXT_BUILD_CHECKS.md` sıralı.
