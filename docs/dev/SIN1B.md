# SİN-1B (18:13 motoru) — ölçüm notları

Paket: docs/dev/.captures/sin1b; üç yerel PNG ve native RTP, sin1'in eski render'ları ve videosu korunur. Ana 18:13 exe SHA B19CFC12889A31B7D10234E9EC229968B4EC00564A201DB16C994367738A93F9. Engine/shader kodu görünüş için değişmedi. C++ madde 6 yeni derleme bekler. Tek izole IPC Studio (sin1b); kullanıcı sahnesi kapalı; kaynak ve Release kanonik asset eş.

## Madde 1–3: deri, kürk, yele ve göz
- Üç gerçek 4K prosedürel doku ve 1K koyu yatay-pupilli iris; albedo/roughness/normal, mikrogözenek, kas/damar/AO/parıltı boyanmadı. 8.403.806 atlas texelinde roughness .839/.898/.922 min/median/max, <.8 = 0; specular .09, wet mask yok, normal eğim max .0333. İlk irisin lineer RGB pigment katkısı .40/.37/.34 ile azaltıldı; yansıma gerçek RT ışığı.
- Native v3 25.000 kısa guide, strict 137.009 yüz, 5.050897 m2, 2.583–8 mm, 86→24µm; root maks .000121mm (offline). 80k nearest3 proxy, 236 içe dönük ve 2 tel <2mm, GPU child readback değil. 1/2/4M child slotları gerçek hair.list; kısa statik; native coat_color aynı doru ton. 26.784 yele, 3.680 perçem, 20.160 kuyruk =50.624 uzun nominal; ayrı 20/5/11 clump, tepe |x|≤16.47mm, 30–40% boy değişkenliği, 7–7.5µm uç; perçem göz/yanaktan ayrı. Native long dynamic; son malzemede absorption [1.75,2.5,3.5], roughness .39, specTint .57. Görsel kapatıcılık/köşe ayrımı kullanıcı kararı; tüm GPU child kökleri okunmadı.
- 1M 32spp 16.406s / 4.629GB; 2M 32spp 23.078s / 5.938GB; 4M 24spp 22.547s / 8.571GB (VRAM bütçe12.109GB). 4M seçildi, 3.975M child+25k guide; 4.050624M total nominal. Yüksek yoğunluk nihai hareketsiz render amacı, HIZ 28fps testi ile karıştırma.
- Işık: Nishita 14° güneş/75° azimuth, intensity4.2, size2.1, scattering2.35; 20-unit zayıf sıcak karşı nokta (-3,3.3,1.3), radius.75; cool neutral mat zemin, EV+.45; ray max7/diffuse3/tx2, gerçek 3 bounce tel. OIDN high; 128spp, görüntü boyanmadı. 24spp rest preview→128spp selected ground ROI 6→0 isolated luminance >.10; trunk 0; tüm piksellerde kusursuzluk garantisi değil.

## Madde 5: kanonik veri
- Native UV seam remap 95.074→116.529, 190.144 yüz; tüm 570.432 köşe ve 9 veri alanı p0/p1/n0/n1/joint indices/weights/effort/flesh/abd bit eşit. Eklem başlığı/fascia/muscle/bone/eye bayt eşit. source+Release 84.445.529B SHA5caf201267a2e086fc38c5475af011af47d84c065afbfe0e82b1ce269bd4bbd3. Orijinal geri dönüş dosyası sin1b/rollback/horse_pre_uv.rtanat SHA446fe79e… . Kanonik offline 1.391s; M1 offline PASS14.06s, native MSVC reader (5 parts, 6 negatives) PASS.171s, fresh bake6.27s SHA aynı, atlas girdisi eksik negatif test4.488s eski çıktıyı korudu. bake_cinematic_anatomy.py atlas/coat girdi kontrolü ve offline testler seam-aware. Kanıt sin1b_asset_verification.json.
- 18:13 motoru önceki rest'i kanonik 116529v/190144f ile açtı. Nihai üç RTP save/reopen PASS: rest 4.125s, head 3.985s, gallop 11.297s; kanonik 116529v/190144f, 4.050624M nominal ve dört harita aynı. Gallop reopened rest_view (UI clip seçimi kalıcı değil); Sin1Gallop klibi kayıtlı, Scene→Pose→clip seç→Scene→Animated→frame15 ile gerçek authored_clip tekrar doğrulandı.

## Madde 6: rest palette
- RigPoseView.cpp gerçek global rest skin slotları yazdıktan ve rest_view yayımladıktan sonra CinematicAnatomy::publishRestSkinPalette; CinematicAnatomyRuntime.h, dar CinematicAnatomy.h (header_cost 3), private CinematicSkinSnapshot.h. Gerçek global slotlardan compact kopya, invalid slot fresh=false, secondary/shape değişmedi.
- scripts/test/test_cinematic_rest_palette.cpp native C++ 5/5 PASS (compile1.843s, run.032s): sparse slot, anim→nonidentity rest, held rest, resume, invalid slot. /Zs Player PhysicalAnimation13.20s+RigPoseView12.69s; Studio14.30s+13.25s, 4/4 0 hata (C4530 warning); toplam27.88s paralel. Antigravity/Claude VulkanBackend.cpp/VulkanShapePass.cpp korunuyor.
- CANLI yeni derleme bekler: eski 199 mm rest root hatası <=.3mm, rt_cinematic_character_ipc.py --live --confirm-empty-scene; test/eşik gevşemedi. 18:13 render'ları bu yeni kodu içermiyor.

## Madde 4: nihai gerçek görüntüler
- 01_rest_side.png, 02_gallop_side.png, 03_head_close.png: 1680×945, 128 spp; üçü decode ve ayrı SHA doğrulandı. Native Vulkan RT, RTX3060. Dörtnal frame15 gerçek authored_clip, ilk rest_view çıktısı reddedildi; art arda 10/15/22 gerçek poz adayları arasından frame15 seçildi. Kayıtlı yan kameralar aynen; eski yakın kamera kaydedilmediğinden 25° fov ile kompozisyon eşlendi (pos 2.47,1.94,1.66; target 0,1.60,1.09).
- 01_rest_side.png: 81.203s, 8.571 GB VRAM; bind frame 0.
- 02_gallop_side.png: 111.766s, 8.600 GB VRAM; authored_clip frame 15.
- 03_head_close.png: 122.235s, 8.600 GB VRAM; bind frame 0.
- Yakın planda parlak göz/burun/lip halkası yok, koyu yatay pupilde gerçek tek baskın catchlight, yele koyu tutamlı ve sivrilen; görüntü eskisine göre mat, ancak kısa kürk örtücülüğü/ince benek, koşuda karın-bacak kıvrımı ve uzun tel doğal hareketi görsel kabul gerektirir. Seyrek küçük sıcak noktalar kalabilir; hiçbir render rötuşlanmadı. Kullanıcının ve Claude'un görsel kararı, nihai fotoğraf gerçekçiliği garantisi yok. Video YOK.

## Teslim ve temizleme
- Ana x64/Release/RayTrophiStudio.exe ile aç: horse_sin1b_rest.rtp, horse_sin1b_head.rtp, horse_sin1b_gallop.rtp; .bin/.shared ve textures beraber. Dörtnal açıldığında Sin1Gallop'u seç, Animated, frame15. Başka asset/runtime gerekmiyor.
- Eski özel runtime_1608 silindi: 25 junction tek tek ayrıldı, 25 hedef dizin hâlâ var, source/Release horse.rtanat, mesh_shapes.spv ve 18:13 EXE SHA değişmedi. Önceki manifest archived_runtime1608_manifest.json; cleanup report runtime1608_cleanup.json. Kullanıcı sahnesine dokunulmadı; tek test PID29976 normal kapandı. Eski görüntüler ve video korundu. 
- Gerçek nihai PNG/kanıt sin1b_final_stills_report.json, sin1b_reopen_report.json, sin1b_asset_verification.json, sin1b_groom_report.json, textures/SIN1B_TEXTURES.md, sin1b_texture_report.json. Tek panoya teslim; G-3/Y-1/Y-2 ve kurt YOK.
