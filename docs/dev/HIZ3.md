# HIZ-3 — tam kürk, kalan CPU yükü

**KISMİ; performans kabulü FAIL.** DEVİR kullanıcı onayı ile kaynak, test, shader dağıtımı ve Studio Release x64 artımlı derleme yapıldı. 30 FPS ve 2 ms fizik kapıları tutulmadı; sayılar aşağıda. Yoğunluk, görünür tel/LOD sayısı azaltılmadı. BÖL-1 kabul kapısı ayrı. Player yeni exe derlenmedi, /Zs var.

## Kaynak ve bağımsız kanıt
- HIZ3_PHYSICS.md: konservatif kapsül filtreleme, ortak OpenMP adım, gizli grup sim/poz atlama ve reveal rebase. İki aday, B 2.432 gerçek kılavuz ×61 poz ×16 kontrol: 14.241.792 float konum/prev bit-eşit. 16 thread 3,851 ms/tick (≤2 FAIL), 8 thread 4,85. Üçüncü deneme yok.
- HIZ3_PACK.md: dört groom bir posed array, mapli/mapless salt okunur; gerçek transient anatomy role + edit generation/stamp sürümü. Canlı tam kürkte bind validate/cold upload 0. Statik lane resident, yalnız pose/guide transfer, aygıt belleğinde. Native gerçek 95.074v: pack median2,485/P95 2,943ms, 1 shared pose, warm7.335.088B, static6.732.208B. MeshVertices 1T21,14→16T5,91ms bit-eşit (kontrollü gerçek mesh fixture). RTX3060 tam nominal 1.084.440 çocuk/9.133.200 vertex: warm fence6,175–6,187ms, cold37,554. RT segment/AABB bit-eşit; raster–RT CP mapli max0,000240mm, mapless P16 0; root≤0,000269mm. HIZ2 native child/byte parity, CDF/KD ve edit/rebind PASS. Üç SPV Vulkan1.2/1.3 valide ve iki dizin hash-eş.
- HIZ3_VIEWPORT.md: capture wait GPU tamamlanması vs CPU kayıt ayrı. Düzeltme görsel kalite/LOD değiştirmez.
- HIZ3_SKY.md: ilk RT aygıtı Nishita compute LUT lazy prepare ve güncel CPU fallback; eski görsel kusur kontrollü ölçümde tekrar etmedi, kaynak açık kapatıldı. Native spy compile3,219s/run0,083s PASS, SPV byte parity.
- 18/18 benzersiz Studio/Player /Y- /Zs C++20 PASS (pack 12, sky 4, RtApiHair 2; root viewport tekrarı sayılmadı). docs/dev/.captures/hiz3_pack/checks.json, hiz3/{sky_checks,api_checks,checks}.json. Growth ve IPC audit PASS, 1115 dispatched/49 prefixes/1101 descriptors/1036 documented/791 params. Tam Studio build: exit0, 48,72s, 0 warning/error. Exe 22:00 SHA BCF7A99127DB47BB66C09DBA648351A050F5BB0A06DAEC83399D9315C3DFA08A. İlk solution hedef denemesi MSB4057 yalnız hedef adı, exe değişmedi; tek gerçek artımlı Studio vcxproj Build başarılı. Player ayrı full build yapılmadı. Build log .captures/hiz3/studio_build_direct.log.

## Gerçek Studio yeni motor ölçümü — C gallop tam kürk
25.000+975.000 kısa tel; uzun toplam111.872, 4 groom görünür, Material fast_raster, 1680x945. Dörtnal hareketi ve gerçek frame telemetry submissions; 4s iki normal + iki capture, gizli/yeniden görünür tanı.

| durum | FPS | kare ms | pack ms | dispatch ms | mesh_pose ms | constraints ms/kare | fixed step ms/adım | viewport ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 21:33 eski tam async | 3,15 | 330,92 | 79,08 | 14,48 | 11,84 | 165,13 | — | 2,16 |
| yeni tam async A | 14,63 | 68,03 | 3,02 | 6,24 | 9,59 | 15,30 | 5,52 | 1,88 |
| yeni tam async B | 13,54 | 73,47 | 2,98 | 6,68 | 9,58 | 15,29 | 5,53 | 1,84 |
| yeni tam capture A | 11,21 | 88,50 | 2,96 | 7,80 | 9,76 | 15,37 | 5,54 | 17,98 |
| yeni tam capture B | 11,28 | 88,03 | 2,98 | 8,19 | 9,37 | 15,23 | 5,49 | 18,64 |
| yeni gizli async | 60,77 | 16,34 | 0 | 0 | 0 | 0 | 0 | 1,34 |
| yeniden görünür async | 14,22 | 69,76 | 3,02 | 6,16 | 9,49 | 15,18 | 5,48 | 1,87 |

Tam yoğunluk 4,3–4,6x normal FPS, capture 3,7x; gizli 4,20→60,77. 30 FPS FAIL, step ortalama5,49–5,54ms FAIL. Pakette ≤5ms PASS (tümü). Bind/cold dispatch, RT upload Material, CPU line fallback, shape fallback/static upload 0; gizli fixed_step/mesh_pose/dispatch 0. Yeniden açınca poz kökleri 1000/224/896, max 0,000353/0,000295/0,000240mm; hepsi≤0,3mm PASS. Tam viewport VRAM2,303GB, reappear2,308GB; RT max4,564GB≤6. GPU görüntü/capture wait16,24–16,90ms; normal CPU viewport kayıt/teslim toplam1,84–1,88ms. 30fps hedefi için 68–73ms normal toplamı 33ms altına indirmek hâlâ gerekiyor. Ana kalanlar anim.renderer.state/scene_update 47ms (nested; toplama yok), gerçek fixed step13,8ms/kare, mesh9,6, restyle6,48, guide pose1,98, groom pose2,43, render.hair.upload10,75, update_geometry5,46. Ham fur.json test exit1 (iki FAIL), 46,20s. App exit0, log eski dosya temizlendi; dump mtime değişmedi.

## RT ve görsel/kapanış
- Gerçek aynı frame15 gök testi: Material→ilk RT vs project.new→reopen→RT. 32spp; 22,53/13,26s; üst200px MAE0,02709/255, kanal ortalamaları farkı<0,0005 (iki mavi gök). Görsel olarak eş görünüm, yele yatık. Test exit0, APP_EXIT0, yeni crash log/dump yok. live/sky/{sky_after_material,sky_warm_reopen}.png, sky_report.json.
- HIZ2 strict deferred live test: test exit1; ilk RT tek upload, Material defer, gerçek GPU raster, no fallback, kök, aynı tutulmuş frame60, VRAM PASS. Guide digest önce=sonra (ilk RT saç pozunu değiştirmedi) ama project.new+snapshot reopen/pose sonrası dört groom digest farklı; pixel exact FAIL, mean abs1,506/255 P99=42. Gözle iki render aynı at/gök, kuyruk ve yele küçük farklı poz: history/repose farkı görünür, bit-eşit olduğu iddia edilmez. Native aynı state bit-eşit. Tam snapshot reopen poz/fizik geçmişi kabulü açık, kaynak tarihinin tek nedeni kanıtlanmadı. 32spp14,58/13,06s; 54,73s total test, app exit0 ve yeni crash yok. live/rt/{first_after_material,fresh_same_frame}.png, report.json. 46,95MB kendi ara RTP/bin/shared kopyası temizlendi, iki PNG ve rapor kaldı.
- Style native IPC: hide/show/clump/children/radius + undo/redo ve gerçek topology/preset rollback guide SHA PASS eb2426a... (test exit0). Bu betik scene.new yapmadığı için dirty scene kapatma talebi 45s bekledi (forced, app exit-1; log yalnız startup ve thread-name 0x406d1388, yeni crash dump yok; modal varsayım, crash PASS sayılmaz). Ayrı test hiçbir edit olmayan 4 groom saçlı sahneyi doğrudan kapattı: 8,04s, test/app exit0, forced=false, log/dump değişmedi. Böylece açık saçlı temiz scene destructor kabulü Studio için PASS. Player yeni exe kapanış bekliyor.
- Belge/kanıt klasörü .captures/hiz3/live/; kaynak RT görünüşü değiştirilmedi. Yeni kıllar aynı sinematik at üzerinde yeniden üretildi (yeni aktör değil), 25000+975000 kısa ve 111872 uzun, 32spp frame15 7,875s, APP_EXIT0 ve yeni log/dump yok. Uzun üç grupta melanin .39, melaninRedness .35, roughness .20, radial .26, specTint .70, gerçek yele sıcak koyu kahverengi, zeytin değil. live/new_coat_side.png, new_coat_report.json. Bu tanı eski coat ile aynı fiziksel yarıçap/uzunluk ayarlarını kullanmadı; kısa kürk aşırı benekli ve peak7,714GB (6GB FAIL). Dolayısıyla yeni-coat üretimini tam görüntü/VRAM kabulü olarak saymıyorum; eski tam C sahnesinin ölçülü 4,564GB kapısı ayrı PASS.

## Karar
Kullanıcı bu oturuma mahsus shader/test/Studio derleme+commit izni verdi. Tam performans ve reopen pixel/guide kapısı geçmedi; KISMİ olarak teslim, PASS değil. BÖL-1, HIZ-3 kabul kararı sonrası.
