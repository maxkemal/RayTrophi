# Next Build Checks — Kuşlar, Character Studio ve mekanik araç (15. derleme sonrası)

> **Durum:** CANLI — 2026-12-28 gün sonu. Aşağıdaki her madde kendi başına, boş sahnede koşar.




## SAÇ-GPU-3 (31 Aralık 00:27; raster 10/10 PASS)

- Uzun 2432 guide x16, 60 fixed tick CPU/GPU p/prev bit eşit; native GPU .722ms, CPU4.490ms. Live 130 ticks/8.249.344 samples bit eşit. GPU tick input interpolation + solve + presentation async, same raster GPU, no CPU history readback steady. 7184/116529 shape sparse exact (8 frames).
- VCOMP140 passive wait CPU %90–93 -> %8.94–10.76 (normal), %6.56–7.70 capture. Native default app early env + delay-load, no external env. 65.74–71.69 normal /32.99 capture submitted FPS, authored 24fps, 392/392 poses, 980 ticks, CPU solver/materialize/unconsumed wait 0. Hidden163.84/%6.71, roots .000345mm, VRAM2.269GB. 10/10 PASS, app exit0.
- Separate RayTrophiStudio_GPU3.exe, main Studio preserved; seven targeted Studio objects and link, Player /Zs; standard Studio build pending. CPU long pose/contact prep still ~3.7–4ms/pose. User asks cinematic RT next; own RT device GPU resident data + AS build/refit + lighting parity. docs/dev/SAC_GPU3.md.

## SAÇ-GPU-2 (23:57; statik GPU guide kabul, uzun fizik KISMİ)

- 25k kısa guide GPU gather→goal→child aynı GPU; native rest/roll 100k point max .000534mm; 192 gerçek GPU point max .000429mm, held same guide SHA ve mask merkez .903px. 283/283 goal/defer, CPU materialize0, 566 duplicate skips; 1.60MB/pose guide upload yok. Full17.30–18.35 FPS/capture16.13–16.18; fixed5.36–6.27ms/2 FAIL ve 30FPS FAIL, 7/9 inherited gates; GPU1 doğru baseline16.37–17.61/13.24–14.14.
- 2 uzun fizik GPU native adayından B mean .838ms (CPU4.306), 60 tick max23.024mm/prev26.398mm FAIL; CPU solver değişmedi. Test-only shader üretim dışında. Actual roots .000361mm, VRAM2.262GB, exit0.
- Yedi Studio TU hedefli link ve altı Player /Zs, standart full build PCH geniş derlemesinde durdu; ana exe korunuyor. Aday `x64/Release/RayTrophiStudio_GPU2.exe` gerçek testte kullanıldı, normal Studio/Player derleme henüz gerekir. docs/dev/SAC_GPU2.md. GPU solver trajectory drift ve surface CPU demand, ardından GPU-3/HDR; BÖL-1 bekliyor.

## SAÇ-GPU-1 (23:07 Studio; gerçek konum kabul, genel hedef KISMİ)

- Hazır raster skinning GPU pos/baseN/weights/palette aynı VkDevice → resident child surface gather; 6 SSBO/24B push, eski raster/RT unchanged. Kullanıcı 22:58 konum hatası bildirdi; GPU readback OOB corner bitcast ortaya çıkardı, numeric exact index+bound fix. 23:07 kullanıcı doğru konumu gördü. Native 116.529 vertex×3, max .000566mm; gerçek GPU 48 sample max ~.001mm, held frame/guide SHA same, 5/5 visual mask gates, 0.71px center. Test scripts/test/rt_hair_skin_gather_visual_ipc.py, optional RAYTROPHI_HAIR_GATHER_VERIFY explicit log; normal no readback.
- Önceki A/B FPS yanlış konum nedeniyle kabul DEĞİL. Diagnostic kapalı final full correct 16.37–17.61 normal, 13.24–14.14 capture FPS, 256/256 direct gather; pack1.60–1.96ms ve 5.59MB/poz upload yok, CPU mesh10.82–11.56ms, fixed5.38–5.75ms. 30fps/2ms FAIL; 7/9 HIZ3 ve 5/5 direct gate PASS; root≤.000361mm, VRAM≤2.263GB, test iki hedef FAIL ama Studio app exit0/no crash. Final build45.43s/0 hata. Player yeni exe yok.
- RT B (corner düzeltmesinden önce CPU fallback) first upload1 ve first-before/after guide equal PASS; snapshot reopen/pixel exact FAIL (history), peak4.564GB. Final fixed visual switch guide equal; nihai tam RT 32spp tekrar edilmedi. LDR/HDR renk paritesi ayrı. docs/dev/SAC_GPU1.md.
- Next SAÇ-GPU-2 GPU guide pose + fixed dynamics, sonra GPU-3 no host fence, SAÇ-PARİTE HDR. BÖL-1 beklemede.

## SAÇ-DENETİM (22:32 Studio; denetim+dar aday, HIZ-3 hedefleri KISMİ)

- Kaynak ve gerçek parite kök nedeni: Material/RayFusion hair LDR sabit ışık ve kalınlık, 1→.25 gain yele Y241.61→241.30; RT29.83→9.84, guide hash bind eş. RayFusion HDR fiber yolunun dönüşümü gerekli; tonemap hilesi yok. docs/dev/SAC_DENETIM.md.
- Gen4×16 40 cihaz PCIe örneği, Rx max462 MB/s, Tx max821; doygunluk kanıtı yok. CPU skin/guide/fizik + per-frame expand fence; GPU resident skin→guide→fixed physics→child→HDR/RT ve iki VkDevice switch durum tasarımı önerildi.
- Frizz RNG hoist native 9.667.200 float bit eş, Studio/Player /Zs2/2, guard/audit PASS. Studio 30.87s/0 hata. Tam 16.49–16.93 normal, 13.49–13.73 capture, restyle .967–1.148ms, pack≤3.086, fixed5.353–5.508ms; 30 FPS ve 2ms FAIL, diğer 7/9 kapı PASS, kök≤.000353mm, ≤2.178GB viewport, clean Studio exit0. HIZ3 snapshot reopen/final RT testleri ayrı açık. Player yeni exe yok.
- Sıradaki öneri: SAÇ-GPU-1 resident pose/guide, SAÇ-GPU-2 fixed physics, SAÇ-GPU-3 direct queue, SAÇ-PARİTE-1 gerçek HDR, SAÇ-PARİTE-2 global strand u/history. BÖL-1 beklemede. Tam kabul için mevcut HIZ-3 9 kapı + gerçek ışık/coverage ve cihaz lifecycle.

## HIZ-3 (22:00 Studio derlendi; KISMİ canlı kabul)
- Studio Release 48,72s, 0 hata/uyarı; Studio/Player /Zs 18/18, shader SPV üçü iki yerde hash-eş, bekçi/audit PASS. Rapor HIZ3.md.
- Tam C gallop 13,54–14,63 normal, 11,21–11,28 capture FPS (≥30 FAIL); pack 2,96–3,02ms PASS, GPU dispatch6,24–8,19ms; fixed_step5,49–5,54ms (≤2 FAIL); gizli 60,77FPS, hiç fixed_step/mesh_pose/dispatch yok. Kök max0,000353mm, Material RT defer, GPU raster, 0 cold bind, 0 shape fallback PASS.
- Studio clean hairy close exit0 ve 3 diğer test app exit0; eski crash log temizleniyor, dump değişmedi. Dirty edit testinin settings/undo PASS; kapatma bekledi, clean hairy test ayrı PASS. Player yeni exe kapanış hâlâ bekliyor.
- Yeni ilk RT ve aynı frame fresh sky MAE0,02709/255 PASS. İlk RT tek upload ve önce/sonra guide digest eşit; snapshot reopen sonrası guide ve pixel exact FAIL (history/repose). RT sahne max4,564GB PASS. Yeni doğrudan coat rengi sıcak kahverengi; farklı varsayılan kısa tüy ayarıyla üretim görseli ve 7,714GB FAIL, tam C sahnesiyle karıştırma.
- Gerçek kabul betiği scripts/test/rt_hiz3_full_fur_ipc.py, ayrı named Studio; .captures/hiz3/live/fur.json, sky ve rt altındaki gerçek resimler. Tam-density hedefi ve strict snapshot parity açık. BÖL-1 HIZ-3 kabul/commit şartında.

## Kapanış çökmesi + yele rengi (derleme bekliyor, HIZ-3 ile aynı derlemeye girer)

1. Studio'yu ve Player'ı saçlı sahneyle aç, kapat: çıkış kodu 0, `StartupCrash.log` ve `StartupCrashSignal.dmp` oluşmamalı. 21:33 derlemesi kapanışta çöküyordu (`~HairSystem` → yıkılmış `thread_local` önbellek).
2. Yeni at + kürk: yele parlaması loş ve hafif kahve; zeytin yeşiliyse eski `BodyMane` varsayılanı derlenmiştir.

## HIZ-2 (30 Aralık, tek artımlı derleme — KISMİ)

HIZ-2: `docs/dev/HIZ2.md`; 19 benzersiz /Zs, native, dosya büyüme + IPC audit geçti; ≥30 FPS bağımsız GPU testinde geçmedi (101–102 ms GPU genişletmesi, çizim hariç). **Yeni Studio/Player tek artımlı derleme**, kod değişikliği olan Renderer (dar inl), HairSystem/Skinning/BodyMane/RtApiHair/RtApi/Main, VulkanSkinningBatch/VulkanBackend/VulkanViewportBackend. `hair_expand.spv`, `hair_raster_expand.spv`, `hair_raster_expand_cached.spv` iki shader dizininde hash-eş. Geniş başlık yok. Sıradaki BÖL-1 yalnız HIZ-2 kabul+commit ve yeni yetki.

1. **Soğuk açılış, önce RT render ETME:** yeni boş/disposable Studio ve benzersiz RAYTROPHI_IPC_INSTANCE; `python -B scripts/test/rt_hiz2_saved_shape_ipc.py docs/dev/.captures/sac1/horse_sac1_c_gallop.rtp --fresh-disposable-instance`. Shape prepare/record>0, fallback/static_upload=0. Bozuksa RT lazy skinning hâlâ ilk render bekliyor. Eski ölçüm 10→0 yalnız warmup kontrolüydü.
2. **Taranmış yele:** ayrı atıl sahnede duraklat, `python -B scripts/test/rt_hair_style_update_ipc.py --groom Sin1Mane --disposable-scene --also-topology`. Gizle/göster, clumpiness, child count/radius sonrası sampled guide point hash aynı; undo/redo, preset root eşit, guide_count topoloji gerçek değişir ve undo döner. Bozuksa eski regenerate yolu hâlâ çağrılıyor.
3. **Tam yoğunluk + taze RT ilk görüntü:** yeni ayrı named disposable Studio (aktör `Sin1Horse`, C gallop); `python -B scripts/test/rt_hiz2_hair_deferred_ipc.py docs/dev/.captures/sac1/horse_sac1_c_gallop.rtp --output docs/dev/.captures/hiz2/live --fresh-disposable-instance`. 1M kısa +111.872 uzun hepsi görünür; iki gerçek gönderilmiş kare/s ölçümü (≥30); `render.hair.rt_upload=0` Material, deferred>0, GPU dispatch>0, raster_transfer=0, shape fallback=0. Oynat→dur→render.start: RT upload 1, aynı authored frame, yeni snapshot'tan fresh açılış guide/pixel eşit; fark/VRAM>6GB veya kök>.3mm FAIL. **Sinsi:** hızlı görünürken ilk RT görüntüsünde eski saç, animasyon durur veya görünürlük/LOD düşer. Yeni test JSON verisi açık; image diff/noise/fizik history varsa PASS otomatik değil. Dörtnalda yele deriye girmeyecek.
4. **Görsel:** eski 20:58 exe ile 4 gerçek aday `docs/dev/.captures/hiz2/look/hiz2_{head,tail}_sun{130,40}.png`, 4,276 GB peak; aynı C eski gri parlama ve küt uçlara karşı. Yeni üreticiden taze at + Add fur/hair.create, aynı kalınlık/kök ayrımı ve dalga; yeni gerçek render ve palet. Geçmezse sebep yaz, G-3 kusurlarını burada düzeltme.
5. `rt_cinematic_character_ipc.py --live --confirm-empty-scene`, `rt_sin1c_project_lifecycle.py --live --confirm-empty-scene`; scene.new/open sonrası GPU raster cache ve RT verileri bırakılmalı. İki full viewport zaman penceresi ve tutulan FPS; gizle/LOD ile geçiş yok. Çizim ayrı maliyet; GPU-only 101 ms, canlı sonuç olmadan 30 FPS PASS yok.


## (✔ derlendi 20:58, canlı; hız FAIL → HIZ-2) SAÇ-1 · C hafif dalga, malzeme API, kaynak performans (tek artımlı Studio/Player)

- Kaynak: BodyMane.{h,cpp} (3 TU), HairSystem.cpp, HairSystem_Skinning.cpp, private HorseLongGroom/HorseNeckContacts/HorseNeckSupportRuntime/HairChildSurface/HairGuideDynamicsMath/HairGuideDynamicsRuntime/HairRasterLines; RtApiHair/RtApiGameFur (Studio-only), RtIpc/RtPython/RtIpcMethodDescriptors + overlay, Renderer.cpp. /Zs 16 eşsiz config/TU exit=0, shader/SPV/kanonik asset yok. VulkanShapePass sayaç düzeltmesini aynı tek build'e dahil et.
- Native material API: boş/atıl sinematik at ve var olan yele. python -B scripts/test/rt_hair_material_ipc.py --groom <yele> --horse-mesh <at>__Anatomy_skin --disposable-scene; 23 material_params, kısmi/invalid, no guide/child/BLAS regeneration, undo/redo/kardeş materyal ve yeni 3 uzun grubun cinematic_bounces=3. Python+IPC aynı. Saçı yeni oluştur (Add fur/hair.create use_mesh_map), yele/perçem/kuyruk gerçek C üreticisi; 111.872 uzun, 1M kısa sahne ayarı, 109.440 ayrı child root; save/reopen.
- C yerel sahneler docs/dev/.captures/sac1/horse_sac1_c_{head,top,tail,gallop}.rtp (bin/shared ve dokularla). Sekiz c01-04_sun130/40 PNG 20:09 gerçek 1680×945/32 spp; max süreç 4,294GB, 6GB gate geçti. C dalga ve uç hafif toplanma görünüşü kullanıcı/Claude. Dörtnal Scene→Pose→Sin1Gallop→Scene→Animated→frame15; yele/kuyruk kök ≤.3mm (eski exe .000312mm), yeni canlı mesh temas/hareket; offline 2.400.960 kılavuz nokta/orta örnekte 0 giriş, RMS 17,45 mm. Fizik/çocuk GPU readback ayrı.
- **Tam saç performansı, gizlemeden**: Material+fast_raster+capture, 4s iki pencere, gerçek viewport.frame_telemetry.frames_submitted farkı / duvar süre, clip 24 FPS hedefi değil. 20:09 C 0,311/0,314; source cache and parallel, new render.hair.raster_lines/raster_transfer sayaçları. Hedef >=30 gerçek FPS; 292 MB/kare tam raster line transferinin maliyeti hâlâ olası. C test betiği docs/dev/.captures/sac1/sac1_native_checks.py measure; diagnostics B short-only/long-only kabul sayılmaz. Yeni build ölçmeden PASS yok. Gerekirse sonraki yetkili GPU raster yolu, LOD ile gizli geçiş yok.
- Genel rt_cinematic_character_ipc.py ve rt_sin1c_project_lifecycle.py --live --confirm-empty-scene. Rapor SAC1.md, SAC1_API.md, SAC1_GEOMETRY.md, SAC1_PERF.md. Yeni guard check_file_growth.py + audit_ipc_capabilities.py gerçek PASS. Commit ve BÖL-1/G-3 yok.

## (✔ derlendi 20:58, CANLI KABUL) Sayaç düzeltmesi

1. `rt_cinematic_character_ipc.py --live --confirm-empty-scene` çıkış kodu 0 olmalı. Bozuksa `optimization_evidence` içindeki `shape_fallback_calls` artık GERÇEK yavaş yolu gösterir.
2. `rt_sin1c_project_lifecycle.py --live --confirm-empty-scene`: taban artık atsız render sonrası; attan sonra fark ≤500 MB.

## (✔ derlendi 20:09, CANLI KABUL) SİN-1C + HIZ-1 ek / SİN-1B rest

- SİN-1C: ProjectManager.cpp, VulkanBackend.cpp, RigPoseAuthoring.cpp + dar DeferredCpuSkinning.h; HairSystem_Skinning.cpp + private HairGuideFramePolar.h; RtIpcMethodDescriptors.cpp (descriptor overlay) + scene_ui_hierarchy.cpp. VulkanDenoiserCuda.cpp (Studio CUDA external memory), VulkanBackend.cpp proje sınırında extent/AOV retirement; /Zs nihai 12/12, gerçek exit=0. SIN1C_LIFECYCLE.md kesin denetim matrisi. SPV/kanonik asset/arayüz değişmedi; HIZ-1 ve SİN-1B ek düzeltmeleri de aynı build.
- Eski 18:13 motor gerçek poz/bellek FAIL: boş 691 MB, gallop→head 9.129 MB, project.new 4.774 MB; aynı adlı deri eski poz, kürk yeni. Kürksüz OIDN render→new 2.268 MB kalıntı. Yeni exe için ayrı boş oturumda test: python -B scripts/test/rt_sin1c_project_lifecycle.py --live --confirm-empty-scene. Taze head referansı↔gallop Animated frame15 sonrası head↔project.new sonrası head, ilk gerçek render CPU örneklemesinden önce; renk/köşe, her new sonrası üç okuma tek tek boş+500 MB içinde.
- HIZ-1 ek ve SİN-1B rest kabulü aşağıdaki aynı build içindir: canlı rt_cinematic_character_ipc.py, 0 static_upload, dönüş fallback=0 ve update_geometry <9 ms, hiz1_hair_roots.rest <=0.3mm, gerçek et/efor hareketi.
- EV kontratı: agent.describe camera.set_ev_compensation yalnız physical, manual/auto saklar ama uygulanmaz; physical EV +1 kamera çarpanı 2, post.set_exposure lineer kazanç her kipte çalışır. Doymamış gerçek PNG kontrolü.
- Görünüm: docs/dev/.captures/sin1c/horse_sin1c_{rest,gallop,head}.rtp; 1M + 50.624 uzun tel, final peak 4.003 GB (18:13), <=6 GB görsel adayda geçti. Gallop UI'de Scene→Pose→Sin1Gallop→Scene→Animated→frame15. Aynı ışıkla tüy açık/kapalı; kısa tüy karın bantlarının azalması ve kök/yeleyi kontrol et. Yeni 256 spp head no denoise, küçük fireflies kalıyor; görsel karar kullanıcı/Claude. Rapor SIN1C.md, SIN1C_BELLY.md, SIN1C_EXPOSURE.md, SIN1C_LIFECYCLE.md.

## HIZ-1 ek düzeltme + SİN-1B madde 6 (tek derleme, Codex tesliminden sonra)

`VulkanBackend.cpp`, `VulkanShapePass.cpp` (+ Codex'in palet düzeltmesi). Başlık düzeni ve shader değişmedi, artımlı.

1. `rt_cinematic_character_ipc.py --live --confirm-empty-scene` (boş sahne; açılış küpünü sil) baştan sona PASS. `static_upload` oynarken 0 olmalı; >0 ise bağ hâlâ her karede kuruluyor.
2. Sinematik → oyun → oynat: `accel.vulkan_shape.fallback` 0, `update_geometry` 9 ms'den düşük. Yüksekse toplu yol yine düşüyor.
3. **Sinsi:** kas/et kabarması donar ama at yürür. Et salınımı `rig.anatomy.get` ile VE gözle hareket etmeli; bağ artık korunduğu için eski ağın verisi kalmış olabilir (kaliteyi iki kez değiştirip bak).
4. SİN-1B rest skin snapshot: Player/Studio 4/4 /Zs, native test_cinematic_rest_palette.cpp 5/5 PASS. Dar header (3 TU) ve private helper. Aynı canlı testte hiz1_hair_roots.rest maksimum <=0.3 mm (eski 199 mm FAIL), gerçek rest palette, CPU fresh ancak tam palet varsa. Eşikleri gevşetme. SİN-1B üç 128 spp PNG ve kanonik RTP açılışları 18:13 PASS, yeni rest kaynak düzeltmesi bu exe'de değildir. docs/dev/SIN1B.md.

## (✔ derlendi 18:13, CANLI KABUL) HIZ-1

HIZ-1 18:13 canlı KABUL: 5,7 → 28fps. SİN-1B yeni kanonik UV asset ve üç ayrı RTP 18:13 ana Studio ile doğrulandı. Eski runtime_1608 kaldırıldı.

18:03 Player düzeltmesi: RtApi ortak deferred include ve ShapeBinding başarılı uygulama revizyonu; iki hedefte üçer TU /Zs 0 hata. Tam build/link tekrar alınmalı; docs/dev/HIZ1_BUILD_FIX.md.

1. Studio/Player x64 Release **tek artımlı derleme** (16:08 tabanına HIZ-1); yeni `mesh_shapes.spv` hem source hem Release HIZ ile beraber (binding1 weights, eski exe ile kullanma). Geniş ortak header yok. `HIZ1_SHAPE.md`, `HIZ1_AUTHORING_CPU.md`, `HIZ1_CPU.md`, `HIZ1_VERIFICATION.md`.
2. Ayrı **boş ve atıl Studio Vulkan oturumu**: `python -B scripts/test/rt_cinematic_character_ipc.py --live --confirm-empty-scene --report docs/dev/.captures/hiz1_review/live_verification.json`. Eski M-1/M-1B kabul maskeleri, xray, pose, effor, game/face ve RTP korunur; kuyruk >.05° dörtnalda (yürüyüşte eski .01°). Material, 24fps timeline, capture açık; game/cine/cine effects off gerçek presented `display_frames` FPS, hedef cine **≥20**. 19,5/5,7/12 eski karşılaştırmadır, yeni FPS henüz ölçülmedi. Warm `shape.record>0`, static upload/CPU demand/CPU clear yok, visible CPU deferred, gizli skip. Ardından pause/pick/samples `cpu_samples_fresh` ve actual visible CPU positions Python ≤.5mm; GPU readback değildir.
3. Aynı test roll 128 guide root gerçek held pose skin triangle ≤.3mm ve hareket; GPU child direct readback yok. Elle de HIZ yeni SPV ile Material/RayFusion/Vulkan RT, CPU render'e geçişte ilk tampon temizliği, kısa/uzun kürk kökleri ve pose-edit/selection; stale CPU AOV yok. Ölçüm `perf.list` scoped kayıtlarıyla, GPU/device failure fallback ayrıca kontrol.
4. SİN-1 yerel aday `docs/dev/.captures/sin1/` 3x48spp PNG ve `sin1_gallop_3s.mp4` (72 gerçek frame; 1680x945 raw). `horse_sin1_gallop.rtp` **yalnız eşlik eden runtime_1608 ve yerel UV-split horse.rtanat** ile mevcut aday; HIZ yeni derlemeyle eşlik eden UV asset'in yerel kopyası uyumlu tutulmadan ana asset ile açma. FHD hedefi/old viewport sınırı ve 8spp firefly, yele/göz görünümünü kullanıcı değerlendirir. docs/dev/SIN1.md. Depoya atma; G-3/Y-1/Y-2 başlatma.

## (✔ derlendi 16:08, CANLI 30 Aralık) M-1B + K-1A

Sonuç: salınım, saydam görünüm, kürk kökü, yoğunluk (1M) ve ışık geçti. `rt_cinematic_character_ipc.py` yalnız kuyruk denetiminde FAIL (ölçüm yürüyüşte, HIZ-1). Oynatma yavaş: HIZ-1. Yuvarlanma ve 2M/4M tel denenmedi.

Kaynak ve bağımsız denetimler hazır; canlı Studio/GPU sahnesi kullanıcı derlemesinden sonra. 14:44 M-1 kabul edilmiş derlemeyi geri alma. SİN-1 başlanmadı.

1. Studio/Player x64 Release **tek artımlı derleme** (PANEL-1 + M-1B + K-1A). Değişen SPV'lerin kaynak/Release kopyalarını beraber al: M-1B 12 raster variant, `hair_expand` (vk1.1/1.2), RT `hair_closesthit` ve `raygen`/DI/R5 variantları. Shader/push/descriptor boyutu sabit; yeni GuideBuf ek veri ve opt-in material flag aynı paket. Yeni at `hair_collision_capsules` body JSON. Başlık maliyet kuralına uyuldu; HairBSDF.h/IBackend.h/HairUI.h değişmedi. /Zs tam derleme/link değildir.
2. PANEL-1 mevcut 1–6 manuel denetim ve M-1B: boş, atıl Studio sahnesi → oluştur/Play (seçili klip; `pose_source=authored_clip`), Cinematic ve Game. M-1B tek doğrulama: `python -B scripts/test/rt_cinematic_character_ipc.py --live --confirm-empty-scene --report docs/dev/.captures/m1b_review/live_verification.json`. 12 stride ve gerçek frame, effort/swing/abd >0, pause/pose edit state bit eşit, Game FleshSwing/Face/secondary, gerçek rig rest mismatch; görünür CPU sample ≤.5mm (GPU readback değil), 14:44 mask/counters korunur. RT kas/deri opacity .40/.12, transmission0; Material/RayFusion screen-door coverage ile kemik ve kas okunmalı, cam/lekeler olmamalı, görünümden çıkış ve RTP reopen özgün malzemeler. Gerçek canlı görsel kabulü elle de kontrol et.
3. Yeni, ayrı atıl sahnede sinematik at, mevcut `hair.*` (mesh map) ile küçük kısa gövde groom (4 CP, bölmesiz, 2–6mm, scalp bağlı) ve mevcut BodyMane uzun yele/kuyruk. Rest, yürüyüş ve `roll`; kökler deriden ayrılmamalı (bağımsız gerçek RTX3060 fixture 0.000205mm, CP eşliği0.001413mm; canlı sahne ayrı). Kısa gövde tüyünde fizik yok, uzun groom dinamik. Pause/ayar değişikliğinde simulated time ilerlemez, dönen ve hızlı gövdede ataleti gözle. 24 tahmini kapsül ile yele boyuna/kuyruk bacağa girmemeli; proxy fixture başarısı gerçek bütün mesh teması garantisi değil. Roll'de uzun tel gerilme/komşu hacim itmesini gözle (12-root proxy fixture 20,242mm max segment uzaması); tel-tel tam çarpışma değil.
4. Aynı disposable groom, Vulkan RT: `python -B scripts/test/rt_hair_cinematic_lighting_ipc.py --groom <groom-adı> --disposable-scene`. `hair.update` sadece `cinematic_bounces=0/1/4/16`, sıçrama sayısı render max_bounces içinde. Kapalı legacy; açıldığında R/TT/TRT/MS yön örneklemesi, emissive tek kez, sabit ambient/glow yok. Beyaz fırın (enerji ≤1), kapkaranlık ortam (emission=0) siyah, gök/başka tel görünürlük; gerçek RT render ile kontrol et. Kayıt-aç ve Undo'da değer korunmalı; saçın kök/segment sayısı değişmemeli.
5. Yoğunluk **yeni boş disposable scene**: önce güvenli 1M cap `python -B scripts/test/rt_hair_density_ipc.py --live --confirm-empty-scene --max-strands 1000000 --report docs/dev/.captures/k1a_density/live_1m.json`; sonra VRAM yeterliyse aynı komut capsiz 0.5/1/2/4M. Betik VRAM guard, gerçek GPU bellek ve host setup/refit süresi; doğrudan GPU BLAS/refit timestamp yoksa PARTIAL (rt time ile karıştırma). Known segment+AABB alt sınırı260/520/1040/2080MB, guide region+BVH/scratch ek; 8mm kıvrımlıda K=1 her zaman yeterli değil. Kaydet-aç/Player smoke ayrı boş sahnede; eski hair.bake_game_fur yolu değişmez.
6. **Sinsi:** Kök başlangıcı doğru olup roll'de kopması, GPU nearest3/child shape koşturulurken hidden groom materyal slotlarının şaşması, uzun tel kapsül sınırı yüzünden gerilme, ya da beyaz fırında 1'den büyük enerji. Bu gerçek render/animasyon kapılarını atlama. Sonuç `M1B_CLOCK.md`, `M1B_XRAY.md`, `M1B_VERIFICATION.md`, `K1A_ROOT.md`, `K1A_DENSITY.md` `K1A_DYNAMICS.md`, `K1A_LIGHT.md`.

## PANEL-1 · Character Studio sadeleştirme (✔ derlendi 16:08, panele kullanıcı bakacak)

`CharacterStudioPanel.cpp` ve `RigEditingUI.cpp`; başlık değişmedi, artımlı. `/Zs` PASS, canlı görülmedi.

1. Build → Skeleton → `Advanced rig editing` aç: ImGui kimlik uyarısı YOK. Varsa ortak bir bölüm yine iki kez çiziliyor.
2. `+` → Horse → `Create character`: panel Animate'e geçer, at yürümeye başlar. Durağan kalırsa solda hata metnine bak.
3. Başka harekete tek tık: hemen o hareket oynar, zaman çizelgesinin sonuna dek sürer. Bir adımda donuyorsa `cycles` hesabı bozuk.
4. Solda `Quality` = Cinematic, `View` = Muscles: at oynarken değişir.
5. `Pause`, `Stop`, kare sürgüsü ve `Save clip` çalışır; `Save clip` tek döngü yazar.
6. **Sinsi:** at yürür ama et ve karın donuktur. M-1B aynı derlemede olmalı; `rig.anatomy.get` içinde `swing_bind_weights` sıfırdan farklı olmalı.

## (✔ derlendi 14:44, CANLI 30 Aralık) M-1 + ÖNB-1B

Sonuç: yükleme, üç çizim kipi, maske 12/12, yürüyüş konumu, Python, kaydet-aç ve oyuna dönüş geçti. Kalan: Character Studio'da seçili klip oynarken et/karın salınmıyor; Saydam görünüm bozuk; rig uyuşmazlığı reddi beklenen metinle gelmiyor (hepsi M-1B). Canlı test bu yüzden sonunda FAIL verir.

Kaynakta sinematik at, derleme/link ve CANLI GPU deneyi bekliyor. /Zs C++20 denetimi ayrı raporlar `M1_CORE.md`, `M1_API.md`; veri `M1_DATA.md`. **K-1A/SİN-1 başlanmadı.**

1. Studio ve Player x64 Release **bir kez artımlı** derle (eski KAVAL-1/ÖNB-1/ÖNB-1B ile birlikte). `horse.rtanat` hem kaynakta hem çalışma dizinindeki `assets/characters/cinematic/` altında 80.583.629 bayt olmalı; Player masaüstü `bodies/*.json` da gelir. CMake desktop zaten bütün assets'i kopyalar; Android sürümüne ağır veri zorunlu değil. Shader/descriptor ABI/SPV değişimi yok. Derleme sonrası eski exe ile karıştırma.
2. Boş, atıl Studio sahnesi: `Character Studio` → at oluştur → `Anatomy / Quality`. Varsayılan `Game (current body)` önceki gövdeyle aynı. `Cinematic` seç; Deri, Kaslar, İskelet ve Saydam karşılaştır (Material, RayFusion, Vulkan RT). İskelet kontrol çizgisi değil gerçek kemik ağı; kas+zar/deri/göz ayrı mesh. Tek at; aynı eklem/ayak konumu, yürüyüş/dörtnal/otlama. ÖNB-1B ön-alt kırışığı dinlenmede kalktı; graze omuz/karın küçük katı ve mandibula eski kusuru biliniyor, görsel kabul ayrı.
3. Aynı **boş ve kaydedilmemiş atıl sahne** ile tek test: `python -B scripts/test/rt_cinematic_character_ipc.py --live --confirm-empty-scene --report docs/dev/.captures/m1_review/live_verification.json`. Önce tüm sahne temiz olmalı; betik kendi geçici sahnesini kurar/kaydeder/açar ve sonunda temizler. Kendi çalışma sahnenizi bu doğrulama için kullanmayın. Game eski/geri dönüş, dört görünüm, kaydet-aç, efor/salınım ve hata yolları, gerçek RT zaman damgası/VRAM. CPU sample Python ≤0,5mm; GPU şekli doğrudan GPU readback ile doğrulanmazsa NOT_DIRECTLY_MEASURED, sahte PASS değil. Vulkan RT/RayFusion/Material görsel eşliği ayrıca elle.
4. `python -B scripts/test/rt_cinematic_character_ipc.py --offline` kaynak verisi: 55 eklem, 5 ağ ve 4 pose × e0/.25/1; max float32 taşıma 0,000419mm (canlı poz farkı değildir). Kayıtlı `quality/view/effort_multiplier/swing` geri gelir; dosya yok/rig yanlışsa açık hata, eski game gövdesi korunur. IPC `rig.anatomy.get/set`; Python `rig.anatomy_get/anatomy_set`.
5. **Sinsi:** Saydam görünümde deri/kas saydam malzeme üzerinden kemik görünür olmalı. Dinamik salınım ve karın/nefes, gerçek backend çizdiği ağda hareket etmeli, rig/IK yeri değişmemeli. Sadece `rig.anatomy.get` loaded=true görmek yeterli değil. RT GPU süre/bellek farkını canlı JSON'dan kaydet; CPU diagnostic GPU readback değildir.

## (✔ derlendi 12:14, CANLI 30 Aralık) yuvarlanma, sıçrama ve göz

11 tür, 360/362 PASS (sınır 0,1 mm). Kalan iki fark: ayı `hit` tek kare 5,97 mm, tavşan `death` 1,08 mm (H-5). At gözü Studio görüntüsünde temiz. `roll`/`leap` hareketine gözle bakılmadı, yalnız sayısal.

`RigMotionSolver.cpp`, `RigBodyMotion.cpp`, `BodyCage.cpp`; başlık değişmedi, artımlı. Yeni/değişen `motions/`, `rigs/dog.json`, `bodies/{horse,red_deer}.json` derlemeyle kopyalanır.

1. At oluştur, başına yandan bak: göz altında yırtık gibi iz yok. Varsa eski `BodyCage.cpp` ya da eski `bodies/horse.json`.
2. At ve köpek `roll`: bacak bir karede yer değiştirmiyor, dönüş akıyor. Zıplıyorsa C++ Python ile ayrıştı.
3. Kedi ve vaşak açılıyor, `leap` ve `pounce` oynuyor. "motion bulunamadı" çıkarsa iç içe `base` okuması çalışmıyor.
4. Claude: `rt_rig_motion_ipc.py` ile Python = C++ (sınır 0,1 mm), `check_body_port.py` ile at ve geyik gövdesi.
5. **Sinsi:** kedi, tavşan, tilki, çakal gözünde hâlâ küçük katlanma var (GÖZ-1B); bu derlemenin hatası değildir.

## (✔ derlendi, CANLI 30 Aralık) hayvan yürüyüşü

10 türde yürüyüş ve eylemler Studio ile Python arasında aynı: en büyük fark 0,0004 mm (155 hareket), sınır 0,1 mm. Görünüşe Studio içinde gözle bakılmadı.

`RigMotionSolver.cpp` + yeni `MusclePose.cpp` (hiçbir yerden çağrılmıyor); yeni `motions/{bear,cat,small_canid,wild_feline}.json` derlemeyle kopyalanır.

1. At, yürüyüş ve dörtnal: arka bacak öne gelirken kalça katlanıp dizi karna çekmiyor. Eskisi gibiyse derleme ya da `ungulate.json` kopyası eski.
2. Köpek ve kurt: hiçbir fark olmamalı. Fark varsa varsayılan 22 / -24 değeri bozulmuş.
3. Kedi, puma, vaşak, ayı, tilki, çakal açılıyor ve yürüyor. "motion bulunamadı" çıkarsa yeni JSON kopyalanmamış.
4. **Sinsi:** at yürüyüşü "biraz farklı" görünür ama Python ile aynı değildir. Aynı karede kalça açısı karşılaştırılmadan C++ tarafı doğrulanmış sayılmaz.

## Shader: sis mesafesi halkaları (derleme gerekmez, Studio/Player yeniden açılır)

1. (✔ Player, kullanıcı 29 Aralık) Karlı/yağışlı sahnede göğe bak, kamerayı çevir: ekran ortasında kamerayla gezen iç içe halka YOK. Varsa eski `atmosphere_aerial_froxel.spv` okunuyor.
2. Ufukta ve arazide sis öncekiyle aynı; gökte sis biraz (~%10) daha yoğun olabilir (artık tam `fog_distance` kadar).
3. RT görünümünde aynı bakış aynı sonucu verir (`raygen.spv` değişti).

## Derleme 44 — bulut şekli bölümü

1. World > Clouds > **Cloud shape**: Puffiness 0 → 1 kümülüste kubbe açar; `world.get_clouds` aynı değeri döner.
2. Fırtına hücresi varken Anvil spread / Updraft turrets / Cell volumes bu bölümden değişir ve sonraki karede **geri sıçramaz** (sıçrarsa alan kayıt yamasında eksik).
3. Hava bölümündeki fırtına ayarları (hücre sayısı, yarıçap, ömür) çalışmaya devam eder; nesne özelliklerindeki World clouds panelinde de aynı bölüm görünür.

## Derleme 43 — önce bunlar (29 Aralık gün sonu)

1. **Hızlı shader derlemesi:** `raygen.spv` değiştir, Studio aç, Rendered'a geç → `render.rt_pipeline_status` `variant=linked`, ~5 sn; bir süre sonra `optimizing=false`. Çökerse `RT_VK_PIPELINE_LIBRARIES=0` ile aç. Kapanış derlemeyi beklememeli.
2. **Tam hız geri geldi mi:** RoadValley FSR performance, 2 sekme: tek parça hatta RT ~22 ms, parçalıda ~25 ms.
3. **Oyun kipi:** `render.set_settings` `max_bounces=1, diffuse_bounces=1, indirect_source=probe` → ekran parlaklığı RoadValley'de 2 sekmenin ±%3'ü, Trail'de çamur 30,6 / orman 68,0'ın ±%5'i; `path`e göre en çok +1 ms.
4. **Trail'de hareket karanlığı:** kamera yürürken zemin durağan hâlinin en az %90'ı parlaklıkta kalır (SVGF 1,5σ eşiği).
5. **★ En sinsisi:** prob modu makul görünür ama duvar arkasından ışık sızar ya da kamera ışınlanınca ilk saniye karanlık kalır.

## Önceki parti

1. **Araba yere oturur ve yürür:** `python -B scripts/test/rt_mech_drive_ipc.py` → `SUMMARY PASS`. `rests_on_wheels` FAIL ise teker bağlantı noktası ya da kasa sınırı yine dünya koordinatından geliyor. En sinsisi: sürüş maddeleri geçer, araba zeminin altında gider.
2. **Mekanik temel:** `python -B scripts/test/rt_mech_ipc.py` → 10 m yolda teker 3,4387 rad (mod 2π).
3. **Kuşlar Yaşayan Dünya'da:** `python -B scripts/test/rt_birds_ipc.py` → 7/7. Sonra Valley sahnesinde konan bir kargayı yakından izle: ayak yerde, bacak zamanında iner. Studio donup kapanırsa `SceneLog.txt` içinde `model table:` ve `Device lost` ara.
4. **Character Studio:** `python -B scripts/test/rt_character_studio_ipc.py` → PASS. Elle: şahin seç; kemikler kapalı gelir, kemik ağacı öneksiz, hareketler listelenir, sağ panel tam boy.
5. **Oyun kolu:** şimdilik gaz, direksiyon ve el freni bırakılınca takılı kalır (M2c bekliyor); bunu yeni hata sanma.
6. **Player:** Valley açılır, karga ve şahin uçar. Player bu partide canlı denenmedi.

## Ekran GI: yarım çözünürlük + zamansal birikim + kısa ışın → prob (Claude, canlı denenmedi)

Önce shader'lar derlenmeli (`compile_shaders.ps1`); eski `.spv` ile yeni exe ekran GI'yi sessizce kapatır. Sıra:

1. **Kapalıyken fark yok:** `rayfusion.set_screen_gi {enabled:false}` görüntüsü eski exe ile aynı. Farklıysa `material_preview_frag.frag` AO satırı ya da binding 24 başlığı.
2. **Açılıyor:** `set_screen_gi {enabled:true}` → `rayfusion.screen_gi`: `ready`, `trace_width` = genişlik/2, `mean_history_length` 1 → ~32, `rejected_fraction` duran kamerada < 0,05. Hep 1 kalıyorsa geçmiş her kare sıfırlanıyor.
3. **Süre:** `viewport.frame_timings` ScreenGiTrace (eski tam çözünürlük 32–36 ms). `probe_ray_fraction` 0 ise izlenen prob alanı yok ve ışınlar `max_distance`e gidiyor.
4. **İnce ot ve yaprak kenarı:** arkasındaki zeminin ışığını almıyor, parlak/koyu saçak yok.
5. **Güneşi çevir:** değişim aynı karede görünür, 1 sn içinde oturur, iz bırakmaz.
6. **Yürü, dön, ışınlan:** iz yok; rüzgârlı yaprak ve karakter daha gürültülü olabilir, sürüklenmemeli.
7. **Kayıt:** kaydet, aç → ayarlar geri; `project.new` → kapalı, `near_distance` 8, `resolution_scale` 2.
8. **★ En sinsisi:** gölgeli zemin makul ama hâlâ kahverengi, ya da kapalı mekân prob sınırında açık gök rengi alıyor. `render.start` referansıyla aynı kareyi sayıyla karşılaştır.


## 31 Aralık — SAÇ-RT-1 / GPU3
- Standard Studio Release derlemesinden sonra aynı `horse_sac1_c_gallop.rtp`, gerçek rendered/Vulkan RT: `scripts/test/rt_hair_cinematic_perf_ipc.py` (named disposable instance, 8 spp). RT1Final ayrı exe testi PASS: GPU guide shadow 45 tick / 2.957.312 sample bit eş, root max .000349mm, CPU fixed 0; RT pack 7.661ms (B normal), render image A/B aynı. Raster GPU3 10/10 kabulü tekrar korunmalı.
- Shader iterasyonunda `RT_VK_PIPELINE_LIBRARIES=1` forced linked; 0.125–0.485s sıcak, optimizer=false. Cache cold volume library 348s görüldü; render ölçümüne compile ekleme. Üretim varsayılanı değiştirilmedi.
- Paused seek ve hair görünürlüğü/material edit, project.new/reopen tekrar test: RT split staging statik key yaşam döngüsü ve focus; fresh open uzun guide SHA varyasyonunu ayrıca incele. RT hız hedefi KISMİ, 3 bounce/deep shadow/density korunur; sadece tanısal izolasyon `rt_hair_rt_isolation_ipc.py`. Raporda `SAC_RT1.md`.


## 31 Aralık — SAÇ-RT-2 profil
- `RayTrophiStudio_RT2Profile.exe` ayrı tanı EXE; standart Studio build ile aynı source. `RAYTROPHI_HAIR_RT_PREPASS_TIMING=<CSV path>` sadece opt-in, kapanışta GPU query sonuçları; `scripts/test/rt_hair_rt_prepass_ipc.py` disposable 8 spp. 134/134 timestamp, coat expand 29.3ms / refit4.9ms, full expand29ms / build37.3ms, long expand3.3ms / build10.4ms. Coat sabit guide: 3 bounce 38.79ms, tanı bounce0 27.49ms, shadow0 38.60ms, restore38.50ms.
- Shadow tangent shader adayı sabit guide + aynı kalite A/B'de anlamlı kazanç göstermedi, RED; üretim shader değiştirilmedi. `SAC_RT2.md`. Sıradaki root binding cache ve kısa/uzun BLAS ayrımı ayrı kabul.


## 31 Aralık — SAÇ-RT-3
- Optional hair_expand_cached.spv (5 SSBO) standard plan; legacy hair_expand.spv 4 SSBO bit eş. Studio ayrı RT3NoPdb.exe hedefli compile/link, Player /Zs3/3, VK1.1/1.2/1.3, raster SPV eş; ana EXE korunuyor.
- Gerçek aynı exe OFF/ON coat 25.132→10.834ms, full 27.698→13.437ms prepass; BLAS yaklaşık 37.24ms full. Native 409.600 segment/AABB bit eş, lifecycle 2×reopen/seek guide SHA eş. scripts/test/rt_hair_rt_bind_lifecycle_ipc.py; RAYTROPHI_HAIR_RT_BIND_CACHE_OFF=1 ile A/B, default açık; 3 bounce/deep shadow/density korunur. Report SAC_RT3.md. Standard Studio/Player tam derleme ve RayFusion canlı regresyon ayrı; sonraki RT-4 BLAS split.


- RT-3 kabul sonrası: ana x64/Release/RayTrophiStudio.exe artık test edilmiş RT3NoPdb binary'siyle SHA eş D4737133…EE28; 2× reopen/seek ana EXE üzerinden PASS. Eski EXE yedekte. Standart MSBuild ilgisiz TU'lara yayıldığı için link öncesi durduruldu, tam build hâlâ ayrı; Player değiştirilmedi. RT-4 ana referansı bu.


## 31 Aralık — SAÇ-RT-4
- Ayrı RT4Final.exe (BCD1B21A…6F8F) aynı cihaz combined/split 24spp + lifecycle PASS. Full AS 37.277→15.216ms (-22.06, -59.2%), TLAS .041ms; tüm guide SHA aynı, 24 spp MAE ref-repeat .169, split .230/255, görünüş korunuyor. Genel playback KISMİ (long trace dalgalı). Native 13.47M global kimlik, 349/349 timestamps, 2×reopen/6 seek still, Player /Zs2/2, guard/audit, exit0.
- Opsiyonel trio _split.spv beraber yüklenmeli; eski SPV SHA eş, eski ana RT3 EXE duruyor. RAYTROPHI_HAIR_RT_SPLIT_BLAS_OFF=1 kontrol. Standart tam Studio/Player derleme ayrı. SAC_RT4.md; sonraki uzun hair trace ve seek/dynamics geçmişi teşhisi.


## 31 Aralık — SAÇ-RT-4B edit güvenliği
- RT4Final'da 17. adım canonical new groom TDR, material SSBO eski→yeni tahsis yarışı; güvenli update/rebind + tek aile publication ve parent delete/undo orphan suppression. Yeni RT4BSafe.exe SHA DC4CC108…3C7B (ana RT3 ayrı). Studio hedefli 6 TU/link, Player /Zs5/5, guard/audit PASS.
- scripts/test/rt_hair_rt_edit_stress_ipc.py named disposable/ayrı config-autosave; object/groom add/edit/delete + undo/redo, skinned guard, joint preview/mutable rig topology/undo, running timeline edits, reopen. 75 başarılı gerçek RT render, 151/151 GPU timings, üç exit0/no TDR. İlk 2 harness durdu (unsupported rig.delete / pending timing), geçerli tail PASS. Silinen bağlı objenin kılı render yok, undo geri. Gelecekte optimizasyon kapısı olarak yeniden çalıştır. SAC_RT4B.md.


## 31 Aralik - SAC-RT-5
- Fixed guide/3bounce/deep shadow actual hot 24spp long441.220->353.286ms (-19.9%), full467.169->272.444ms (-41.7%); RGB MAE full .178 vs repeat .169/255, long repeat .140 candidate .140. Cold ref excluded; no quality settings cut. 6x1M NEE synthetic PASS, Vulkan 1.3 scalar validation PASS. Split closesthit source/Release only, SHA684EA36C...66DB; combined unchanged; RT4BSafe EXE, main RT3 unchanged.
- Full isolated edit safety 37/37, 81 timing rows, exit0/no TDR, prior groom add repro / object+groom+joint undo / playback / reload. SAC_RT5.md. Remaining long trace 353ms: micro-AABB partition candidate with exact segment/opacity parity, build/VRAM and full safety gates.


## 31 Aralik - SAC-RT-6
- Common mesh shadow PASS: 32 actual mixed transparent/cutout/glass objects, 48spp 3 A/B pairs, shadow-only8.779->8.652ms (-1.45%), camera50.668->49.386 (-2.53%), MAE repeat noise. New shadow_anyhit_lazy.spv default RT6 only; old SPVs unchanged.
- Micro bounds opt-in KISMI visual: V2 96spp long268.250->100.625ms (-62.5%), full275.431->108.744 (-60.5%), guide/3bounce/deep shadow; +89.3MB AABB, +225MB full peak. A/B local highlight MAE .1456 global vs .0675 repeat, not default. V1 playback3.88->5.30 poses/s. 1.2M containment + 600k ray diagnosis, valid synthetic misses0; old numerical cap false hit1. Final combined safety37/37,83/83 timing, exit0/no TDR. RT6Micro.exe SHA3430FA55...87A2; Run_RT6Micro_Test.cmd opt-in. Player/Zs2/2, native/guard/audit. Main RT3 & RT4BSafe unchanged. SAC_RT6.md.


## 31 Aralik - SAC-RT-7 tek ana EXE
- Ana x64/Release/RayTrophiStudio.exe SHA C722E739...2059, micro long-groom ve shared lazy shadow varsayilan; RAYTROPHI_HAIR_RT_MICRO_OFF=1 kontrollu fallback. Son default 37/37,83/83 timestamp, exit0/no TDR; eski RT6 lokal parlaklik farki biliniyor, exact image parity iddiasi yok. Player EXE ayni. Numarali EXE/launcher yok.
- 16spp bare24.2ms, mane124.25->67.81, tail164.75->91.68, full249.38->132.21, coat neutral. Mane no-light-shadow tanisi42.03ms, 1bounce55.38. Pair guides exact; ilk harness hidden guide cross-case karsilastirmasinda durdu, pair report valid. Zero light early-out parite PASS/kazanc kucuk, inverse CDF 1M exact fakat GPU kazanc yok RED. 3060 native LSS uzantisi yok, eski RTX icin DOTS ara. SAC_RT7.md.
- Kullanici istegiyle 26 deney/backup EXE,391 render resmi,1005 test SPV kopyasi silindi; 1.815GB, arsiv yok. Fixture/texture, rapor, source test korundu. Son testlerde ana EXE ve guncel shaderlardan gecici izole runtime, numarali Release EXE yok.
