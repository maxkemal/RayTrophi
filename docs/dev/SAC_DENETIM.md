# SAÇ-DENETİM — HIZ-3 sonrası performans ve RT/RayFusion paritesi (30 Aralık)

Kullanıcı BÖL-1 öncesi ölçüm+kök neden, ardından optimizasyon istedi. Referans: 07440d85 (22:00 Studio Release SHA BCF7A99127DB47BB66C09DBA648351A050F5BB0A06DAEC83399D9315C3DFA08A). RTX3060 12GB, 1680×945, C gallop/head fixture (farklı kamera/pose ve materyal ayarı; aynı test içindeki ayarlar sabit). Var olan sahneyi KAYDETMEZ; 25.000 kısa guide +975.000 child, 2.432 uzun guide+109.440 child = 1.111.872 toplam, 1.084.440 child; görünürlük ve dinamik kapama yalnız maliyet izolasyonu. Başarı için tam yoğunluk ve fizik açık.
Betik: scripts/test/rt_hair_parity_audit_ipc.py (private RAYTROPHI_IPC_INSTANCE ve --fresh-disposable-instance zorunlu). Ham kanıt docs/dev/.captures/hair_audit{,_parity,_pcie_old}/; test/app exit ve crash kayıtları ayrı process.json. İlk koşu performansı tamamladı; head bind sahnesinde Sin1Gallop seçimi yanlış olduğundan RIG_NOT_EDITABLE verdi, app clean exit0; düzeltildi ve ayrı parite koşusu test/app exit0, 64.08s, forced=false, yeni log/dump yok. Bu fixture düzeltmesi solver/geometri denemesi değil.

## 1. Canlı performans — mevcut HIZ-3 motoru, Material, async

| koşul (diagnostic) | FPS | loop ms | scene_update ms | mesh pose ms | restyle ms | fixed ms/kare (ms/tick) | upload ms (pack/dispatch) |
|---|---:|---:|---:|---:|---:|---:|---:|
| tam A |13.79|72.28|50.93|10.05|7.80|14.31 (5.73)|10.95 (3.33/6.16)|
| yalnız kısa |22.08|44.40|22.92|10.20|0.63|0|8.51 (2.57/4.56)|
| yalnız uzun |15.44|64.54|40.38|9.98|6.74|13.80 (5.52)|4.90 (1.74/1.98)|
| gizli |60.76|16.35|0.25|0|0|0|0|
| tam B |14.38|69.59|47.89|9.54|6.69|13.72 (5.49)|10.68 (2.97/6.21)|
| hybrid tam (aktif hybrid_rayfusion_rt) |14.88|67.00|45.83|9.29|6.00|13.53 (5.41)|10.06 (2.88/6.00)|
| tam, tüm dinamikler KAPALI |20.67|48.68|30.92|9.57|5.97|0|9.87 (2.85/5.57)|

Kaynak gerçek zaman: HIZ3.md önceki iki normal 68.03/73.47ms, capture 88.03/88.50ms, gizli 16.34ms. 30 FPS=33.33ms, ≥34.7–40.1ms tasarruf gerekli (capture ≥54.7ms). Hedef 2ms/fixed tick, 60Hz korunacak. Bir kalem optimizasyonu PASS yapmaz. Yukarıdaki alt sayaçlar iç içe: anim.renderer.state ve loop.scene_update aynı ağaç; hair step içinde mesh/guide/groom/restyle; upload içinde pack/transfer/dispatch; constraints içinde 60 Hz fixed. Toplama yapılmaz. Tamda 58/60 çizilen kare ile 58/60 poz artışı; gizlide 246 çizim ama yalnız 96 poz artışı. 24fps timeline/60hz physics nedeniyle tam yaklaşık 2.5 tick/poz. Hem çizim başına hem benzersiz poz/tick başına raporla, gizli/kapalı yalnız tanı. GPU capture beklemeleri ayrı, gerçek GPU-exclusive süreyle CPU fence süresini karıştırma.

### Kaynak kök nedenleri ve tasarruf fırsatları
- CPU **tam yüzey** skin/shape: src/Hair/HairChildSurface.h:93–109 her vertex için shape base + LBS matris + inverse-transpose normal; src/Hair/HairSurfaceFrame.h:75–89 bir mapless groom için kopya+mask clear, :122–165 groom_pose/mesh_pose. Canlı gerçek horse.rtanat 116.529 UV-split v/190.144 tri/55 joint; HIZ3 native 95.074 v farklı fixture. Ağırlık 1/2/3/4 bağlantıları 29.648/32.187/14.290/40.404; sadece 48.373 tam sıralı ağırlık/joint bit tuple, 68.156 tekrarlı matris/inverse. Tam 4 groom guide bağlı 25.722 yüz, 43.044 ayrı vertex (%36.94), yalnız uzun 2.770; neck contact support/explicit CPU readback dahil değil. İlk düşük risk tuple cache + CPU mapless görünümü kopyasız maske (generic fallback koru), daha iyi aktif aygıtta zaten skinlenen yüzey SSBO'yu paylaş.
- CPU uzun guide stil: HairSystem.cpp restyleGroomImpl eski 1590–1593, her noktada aynı strandID+12345 seed ile MT19937 yeniden başlatır. 2.432×16=38.912 setup/poz, guide başına bir kere=2.432, frizz için birebir üç çekim, point t ile aynı çarpım sırası; roughness sin ayrı. İlk küçük aday bu, solver değişmiyor. Wave/curl normal ve bitangent gibi invariant hesap ayrı sonraki aday.
- CPU fizik: HairGuideDynamicsMath.h:190–207 beş iterasyon repulseLane/collision, çok barrier; HairGuideDynamicsRuntime.h:104–121,145–149 seri interpolasyon + neck support + fixed solver. Dinamik kapalı 20.67 FPS, tam 14; uzun-only 15.44, kısa-only 22.08. Kısa coat dynamics off, uzunlar gerçek 16 control aktif. GPU adayında aynı 60Hz fixed clock, aynı capsule/neck/neighbor kapsama, root tam bağ, history, pause/seek korunacak; FPS uğruna iterasyon, temas/yoğunluk azaltma yok. CPU referans ile order/tolerans ve karşılaştırmalı fizik testleri, P99/geçiş/histories.
- PCIe/bekleme: HairRasterGpuVulkan.h:150–185 host→device copy + compute dispatch, barrier zaten vertex read; ancak dev.endSingleTimeCommands ile fence (VulkanBackend.cpp:2981–3005). HIZ3 warm fixture 7.335.088 B / aktif pose (statik 6.732.208 B resident), 30 FPS ≈220 MB/s; canlı 2.98–3.33ms pack, ~6.16ms synchronous dispatch host wait. Bu _GPU timestamp değildir_; GPU raster gerçek 13.77–15.12ms, hidden 5.09; hair overlay GPU draw 6.05–6.16ms. Host wait ve GPU draw farklı; frame critical path'ın ölçümü. Raw PCIe deneyi ayrı aşağıda. Çocuklar zaten GPU compute'da genişletiliyor, CPU 1M child üretmiyor; ancak skin/guide/fizik verisini CPU'da tekrar hesaplayıp her pozda transfer ediyor.
- GPU çıktı: expand_body line-list her segmentin iki ucu (P−1)*2; 9.133.200×32 B =292,2624 MB yazı (GPU içi değil PCIe). Çocukların eşsiz CP sayısı 5.651.040×32=180,8333 MB; aynı fiziksel segmentler korunursa 111,4291 MB/kare (%38.13) daha az üretilen uç verisi, statik 36.53 MB index veya vertex pulling eklenecek. FPS kazanımı henüz ölçülmedi. Aynı saç/coverage/taper; hiç kıl azaltma yok.

## 2. RT – RayFusion paritesi: gerçek 12 görüntü, 3 backend × gain × hair on/off

Head bind 0, aynı camera/world, scene lighting, manual EV0, post gain 1.0/.25; denoiser off; iki raster tier aktif durumdan doğrulandı, screenshot JPEG; RT gerçek 32 spp PNG (render.start). Tüm görüntüler 1680×945. Her exposure pair görünürlük/poz sabit; ilk, RT öncesi ve sonraki dört IPC okunabilen guide hash birebir. Native tam segment eşitlik HIZ3 ayrı. JPEG/Monte Carlo farkından dolayı tam görüntü eşitliği hedef değil. Görsel gerçek dosyalar .captures/hair_audit_parity/; yele beyaz düz maske, RT koyu saç, gerçek highlight ve gölge. Gökyüzü ve çıplak deri her iki yolda gain'e tepki veriyor, görünüm farkının tamamı world değildir.

ROI (x0,y0,x1,y1) sabit: yele(970,215,1015,270), yanak(750,400,800,440), gök(200,40,400,100). Y=0.2126R+.7152G+.0722B **display RGB8**, lineer radiance değildir.

| koşul | yele Y gain1→.25 | yanak Y gain1→.25 | gök Y gain1→.25 | yele RGB MAE |
|---|---:|---:|---:|---:|
| Fast Raster hair |241.72→241.39|72.96→33.85|78.88→29.07|1.60|
| Hybrid RayFusion hair |241.61→241.30|72.75→33.66|78.87→29.07|1.42|
| Vulkan RT hair |29.83→9.84|61.72→18.01|78.78→28.82|20.09|
| Fast Raster bare |85.33→32.89|63.87→19.04|78.87→29.07|52.60 (yele ROI artık deri)|
| RT bare |86.18→33.36|66.03→20.43|78.78→28.82|52.82 (yele ROI artık deri)|

RT hair 32spp gain1 22.58s (ilk RT), gain.25 13.91s, peak 4.588GB; bare 1.422s, peak 3.773GB. Raster gerçek preview reports world_background_source='sky', world_ibl_source='sky' her 8 case. Head saved materyal MELANIN .31/redness .12, roughness .16, radial .22, specTint .10, randomHue .018/value .035; head mane/forelock root/tip .079/.007mm, tail .088/.007mm; gallop fixture farklı değerler (.077/.007, .087/.0075), bunu karıştırma. RT direct final render presentation status kendi viewport tier'ini raporlayabilir; render.start tamamlanan sample sayısı, gerçek PNG, not tier label, RT referansıdır.

### Kesin kaynak farklılıkları
1. **LDR overlay yerine HDR gerçek yüzey şart.** RendererHairUpload.inl:13–24 rasterActive tüm non-rendered (Material dahil), :25–49 displayColor melanin farklı katsayı ölçeği; ROOT_UV_MAP, per child renk, roughness/radial/spec tint, emission, gradient/coat/absorption gerçek taşınması eksik. RT hair_closesthit.rchit:302–307/515–531 physical melanin→sigma_a, renk variasyonu; hair_transport.glsl:104 ve rchit:430–433 tint BSDF çarpanı, raster tint sabit renge karışım. Örn basit .39/.35 (yeni-coat parametresi, bu C head değil) intrinsic raster [.916,.855,.711], RT [.527,.328,.097]; bunlar final pixel tahmini değil. VulkanViewportBackend.cpp:5943–49/6161–76/6666–89 post-display OVERLAY. hair_viewport_frag.frag:24–38 sabit lamp/normal (0,0,1), gamma 1/2.2 ve alpha=1; no actual light, sky, shadow, exposure. Shader disassembly source+Release aynı SHA; frag A7E3510C0F48... no descriptors/image sample; geometry 6A4A5530E7EF..., vert 0C17B4A8F863... . Bu yüzden beyaz yele ve açık benekli coat. Tonemap/renk hilesiyle düzeltme yok.
2. **Yarıçap ve coverage:** HairRasterGpu.h:64, hair_raster_expand_body.glsl:40–44 sabit rootRadius×2, hair_viewport_geom.geom:37–38 width*0.7 ve .1mm floor, tüm C grooms her iki uç .100mm. RT per-point (child scale .7..1, floor .01mm) gerçek taper, konik segment. Uzun tipte ~10× daha kalın raster. P4/P16 root/tip true radius + subpixel coverage, depth, view-parallel robust; GS quad gereksiz olabilir indexed/instanced vertex, doğrudan GPU üretim. Opaque .1mm floor bir kalite hilesi olan geometrik fark.
3. **Vulkan geçerli push range değil:** VulkanViewportBackend.cpp:1440–45 common push range vertex|fragment, hair pipeline :2976 geom stage, geometry shader matrices okuyor; :6674–83 push GEOMETRY bit ekliyor. :2979–80 VkResult kontrolü yok. Bu açık kaynak/validation sorunu; görüntü kayboldu diye iddia edilmez. Dar private hair pipeline layout/range ve fallback stage mask; Vulkan validation gate.
4. **RT ayrı kusur:** hair_intersection.rint:146,204 local segment axial bestU, hair_closesthit.rchit:470 global root→tip sanıyor; gradient (bu head kapalı), hair_shadow_anyhit.rahit:107/120/145 local fraction'i tüm strand opacity 1→.7 yapıyor, tekrar segmentlere reset. Global u interpolasyonu metadata ile, P4/P16, subdivisions0/2, gradient ve shadow ramp; canonical shadow etkisi ölçülmedi. hair_closesthit legacy exposure çarpanı görünüşte double; VulkanBackend.cpp:20175 exposureFactor=1 sabit scene-linear o yüzden şu an aktif hata değil, düzeltme diye elleme.
5. Player strand vs kart ayrı; raster hair editor overlay RT_PLAYER'da yok, Player kart yolu ayrı tasarım. RT/raster HDR paritesi Studio ve gelecekte gerçek zamanlı strand yolunda; kart görüntüsüne birebir vaat değil. HIZ3 ayrı saved animated snapshot reopen hash farkı hâlâ açık; bind head zero-frame bu geçmişi çözmez.

## 3. Kullanıcının GPU-odaklı önerisi — uygulanabilir sıra

Hedef CPU→PCIe→GPU→CPU bekleme zincirini kesmek; **aktif VkDevice içinde kalıcı veri, GPU skin + guide goal + fixed physics + child expand + çizim/AS**. Cihaz ayrı ise VkBuffer handle'ı diğer mantıksal VkDevice'ye verilemez: RendererHairUpload.inl:13–24 iki adapter, :85 raster upload, :354–355 RT upload; Material RT defer korunacak. Tek otorite fizik durumu, backend switch'te küçük p/prev/clock + pose generation checkpoint, gerekirse aktarım yalnız geçişte (aynı fiziksel GPU olsa da device-local buffer doğrudan diğer aygıta ait değil). Orta vadede aygıt ortaklaştırma ayrı proje; external memory/sync/hardware capability ölçmeden zorlamayız. CPU fallback ve explicit edit/IPC readback durur. Her frame 1M kıl CPU readback yok.

- **SAÇ-GPU-1: resident skin/guide goal.** Mevcut skinning + mesh_shapes compute çıktısını aktif device'da indeksli yüzey olarak bağla; shape weights/palette küçük değişken paket, bind/CDF/KD, bone/weights/UV ve scalp haritası GPU resident. Guide barycentric root ve normal, style random/curves/length/force; CPU gerekirse 43.044 guide yüzeyi + neck destek demand set, generic CPU fallback. Exact CPU oracle, actual 116.529 vertex ve seam, guide/root ≤.3mm, map/no map, body/neck/roll/gallop. Kopyasız warm dynamic bytes, cold invalidation on edits.
- **SAÇ-GPU-2: fixed-step physics.** Ayrı SoA position/previous/goals/lengths/normals + capsule/repulsion/neckPlane/force snapshots, 2.432×16=38.912 aktif uzun CP; kısa 25k×4 dinamik yok. GPU kernel integrate→constraint iterations (ordering conflict-free/batched same model)→repulse/capsule/neck, 60Hz fixed timestep/tick count, no CPU roundtrip, pingpong; don't relax iterations, contacts or guide count. CPU reference 30/120FPS, walk+roll, 61 poses all 3 groups, edge/point capsule, inter-guide distance, root, stretch, inertia/pause/resume/switch/save history; explicitly validate drift with tolerances before setting accepted default. 2ms actual GPU per step not host wall; no third geometry/solver tweak if two genuine candidates fail.
- **SAÇ-GPU-3: same queue as raster.** GPU guide output directly consumed by current child expansion, compute→vertex/geometry/HDR shading (or compute→AS refit RT when actual RT selected), GPU barriers + frame slots semaphore/timeline dependency, NO endSingleTimeCommands per-frame host fence; wait only when owning frame slot reused, shader layout resources lifecycle tests. Output reuse controls or indexed/vertex-pulling with same segment/radius. Actual timestamps split copy, compute, barriers, frame slot, draw, presentation; no growth from redundant full-size buffers, ≤6GB actual.
- **SAÇ-PARİTE-1: HDR fiber render.** Solid/Matcap flat overlay can remain. Material/RayFusion HDR hair pass before shared post, fog & tone/color management, real geometry depth, true taper and coverage, tangent anisotropic physically parameterized direct lighting/IBL and bounded shadow approximation; GPU material packet from same source, melanin/root UV/absorption/tint/roughness/random/coat/emission, no fake light. Do not implement full multi-bounce RT in raster or expect identical noise. Compile only touched shaders, record ABI in board, two dirs same SHA; dedicated private layout avoids broad header cost. Vulkan validation, actual ROI gain (all positive-luminance non-emissive fibers monotonic like RT; no white plateau), key direction/sun EV −1/0/+1, neutral and warm, backlight, direct roughness .15/.6, black scene + true emission, gradient, no hair control, opacity and silhouette, separate test RT noise floor. Same pose/state/guide count/hash; strict lifecycle.
- **SAÇ-PARİTE-2: global strand coordinate and history.** RT segment global-u and self-shadow/gradient validation separated from raster; preserve shared curve arithmetic and RT AABB/AS buffer semantics. Paused snapshot history save/reopen p/prev/clock when requested; no per-frame CPU readback; distinguish image after first render/no changes from fresh scene reload and simulation history.
- **Kapılar:** tam 1.111.872, gerçek viewport Material normal AND capture ≥30 FPS each in two 4-second windows, authored timeline advances (per pose count), fixed physics ≤2ms GPU timestamp, roots ≤.3mm, VRAM ≤6GB canonical same scene, no static rebuild warm/no CPU expanded lines/RT upload in Material; density/LOD unchanged. Hair-off baseline distinct. Real color response across backends, not pixel-exact different render algorithms. Per-package source /Zs Studio+Player, native+guard+audit, targeted Studio Release build+actual live exit0 no new log/dmp; Player new build separately when authorized. Workflow source owners and §1/§2 checked before writes. BÖL-1 stays parked until user confirms next sequence.


## 4. Gerçek PCIe tanısı — eski exe; Gen4 ×16
nvidia-smi dmon -s t (GPU cihaz-geneli Rx/Tx MB/s), 1s poll ve link/gen/utilization ayrı, 6s playback window + warmup; her koşul 8 sample. Tam dinamik/aynı kıl sayısı ile 5 koşul. Cihaz-geneli olduğu için compositor/diğer trafik de dahil; tek örnek anlık tepe/burst ölçmez, medyanlar küçük örneklem ve phase geçişinden etkilenir. Her 40 örnek yük altında **Gen4×16**; idle daha önce Gen1×16.
| koşul | FPS | Rx med/max MB/s | Tx med/max MB/s |
|---|---:|---:|---:|
| tam |14.09|254/462|197.5/351|
| gizli |63.50|29/31|695.5/821|
| uzun-only |15.34|176.5/351|346/389|
| kısa-only |23.94|22/428|396.5/694|
| tam tekrar |14.63|24/453|29.5/350|

Gen4×16 teorik tek-yön ~31.5 GB/s (encoding üst sınırı, gerçek efektif daha düşük), burada ölçülen Rx <.47 GB/s, Tx <.83 GB/s. **Bant genişliği doygunluğunu desteklemiyor;** bu düşük frekanslı sayaçlar mikro-burst ve fence latency'yi dışlayamaz. Gizlide Rx düşüyor, Tx FPS fazla iken artıyor, toplam trafik tek başına FPS düşüşünü açıklamaz. Asıl kanıt: tam vs uzun-only/fizik-off, CPU skin+guide+restyle ardışık maliyeti ve HairRasterGpuVulkan sync fence. Kullanıcının GPU resident/direct render çözüm yönü doğru, PCIe kapasitesi iddiası değil. Cihaza özgü Rx/Tx ayırımı ile gerçek per-buffer bytes, vkCmdCopyBuffer/fence, GPU timestamp ve frame slots birlikte izlenecek. .captures/hair_audit_pcie_old/report.json; test/app exit0, forced=false, 47.48s, new crash log/dump false; exe 22:00 doğrulandı.

## 5. İlk düşük riskli kaynak adayı (frizz RNG hoist)

HairSystem::restyleGroomImpl: her point aynen seed edilen MT19937'nin ilk 3 çekimini tekrar etmek yerine aynı strand için bir kez üretir. Float çarpım sırası, roughness, gravity, wave/curl, collision, fixed tick ve GPU buffer/ABI değişmedi. Sıcak cache epoch yok, yalnız local per-strand. scripts/test/check_hair_restyle_hoist.py eski 07440d85 ve mevcut kaynak içinden TAM RNG ve frizz bloklarını çıkarıp C++ actual Vec3.cpp ile MSVC /O2 /arch:AVX2 /fp:precise /openmp /std:c++20 derledi; sentetik çok çeşitli seed ve pozlarla P1/4/16/32, sıfır/frizz açık, 9.667.200 float bit eşit. İzole P16 frizz açık toplam eski 89.8568ms/yeni 6.1265ms (16 thread, bu **sadece izole blok**, canlı kare kazancı değil). Growth PASS, Studio/Player /Zs 2/2 exit0 (C4530 eski /Zs flag uyarısı). Tam Studio canlı 30fps/2ms ve gerçek aynı-density ölçümü ayrı.


### 5b. Gerçek yeni Studio (22:32) — ilk aday kabulü, genel hedef açık
Studio Release tek HairSystem.cpp TU artımlı Build 30.87s, exit0, 0 warning/error; exe SHA 7DDD60EC558C3270008B421F05B5361451EA2947B685D26AD07F9239CB11B0F6. Studio + Player /Zs (2/2), IPC 1115 dispatch/49 prefixes/1101 descriptors/1036 doc/791 parameters, büyüme guard PASS; no shader/ABI change. Player full build yapılmadı.
| aynı 7 izolasyon koşulu | eski FPS | yeni FPS | eski restyle ms/frame | yeni restyle |
|---|---:|---:|---:|---:|
| tam A |13.79|16.87|7.80|1.10|
| tam B |14.38|16.94|6.69|.94|
| uzun only |15.44|17.86|6.74|.53|
| kısa only |22.08|38.95|.63|.25|
| gizli |60.76|130.76|0|0|
| hybrid tam |14.88|17.12|6.00|.90|
| dinamik off |20.67|23.75|5.97|.95|

Gizli/kısa frizz kapalı; bu FPS artışı frizz hoist'e atfedilemez. 24FPS timeline update/submit oranı ve dış pacing değişebilir; özellikle gizli yeni 130.76 izole koşulu vs ayrı yeni gerçek kabul testi 60.01; raporda saklanıyor, tüm FPS farkını hoist diye satmıyoruz. Ölçülebilir dar değişiklik restyle 6.69–7.80 → .94–1.10ms (yaklaşık 5.75–6.70ms/kare); native blok bit eşit. Tam-density ciddi fizik ve mesh maliyeti kaldı.

Ayrı orijinal HIZ3 acceptance betiği aynı yeni çalıştırmada yeniden koştu:
| yeni kabul | FPS | loop ms | style ms | pack ms | dispatch host ms | mesh ms | fixed ms/tick |
|---|---:|---:|---:|---:|---:|---:|---:|
| normal A |16.490|60.495|1.148|3.086|5.856|9.793|5.467|
| normal B |16.932|59.023|.967|2.934|5.752|9.427|5.353|
| capture A |13.732|72.399|1.090|3.075|6.692|10.103|5.508|
| capture B |13.487|74.025|1.018|2.961|7.229|9.769|5.474|
| gizli |60.01|16.563|0|0|0|0|0|
| yeniden görünür |15.506|64.044|1.122|3.081|4.562|9.466|5.521|

7/9 acceptance PASS: pack ≤5, hidden fixed zero, Material RT defer, GPU dispatch no CPU expanded lines, saved shape no fallback, root max .000353/.000300/.000225mm (1,000/224/896 sampled), full/reappear peak ≤2.178GB. 30FPS ve 2ms fixed FAIL. Kaynak aday dar kabul: 9.667.200 float bit exact + gerçek restyle maliyet düşüşü/roots/no density loss. Genel HIZ3 KISMİ, render parity FAIL (bu tur sadece tanı, raster renderer değiştirilmedi). Son test exit1 yalnız bu iki hedef; app exit0, forced=false, yeni crash log/dump yok, 90.929s. Ham .captures/hair_audit_hoist_live/{report,hiz3_acceptance,process}.json. Gerçek post-HIZ3 aynı head parite kanıtları hâlâ eski 22:00 exe ile; yeni source renderer aynı olsa da yeni RT görsel tam tekrar edilmedi, anne görüntü PASS iddiası yok.
