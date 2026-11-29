# Sıradaki derleme kontrolleri — Faz 3 kalan kaynak işleri (2026-11-29 akşam)

> **Durum:** CANLI — 2026-11-29: Faz 3 kabulü sonrası parti. Kapsam: blueprint abort düzeltmesi, akıllı FSR/SVGF (Player), raster FSR düşük render ölçeği, skinned AS frustum/ekran önceliği, WorldBlueprint YAML, basınç plakası çökme görseli ve yeni prefablar. Kod yazıldı, `/Zs` Studio ve Player bayraklarıyla PASS. **Derlenmedi, canlı çalıştırılmadı.** Önceki sürüm `NEXT_BUILD_CHECKS_2026_11_29_GAME_V2.md` (ARŞİV).

## ⚠ ÖNCE OKU — derleme kapsamı

- **Yaygın struct değişti:** `include/Game/GameComponents.h` → `TriggerVolumeComponent` yeni alanlar aldı (`press_offset`, `press_time_s`, `press_amount`, `press_base`, `press_base_valid`). Artımlı derleme bu başlığı include eden bir `.obj`'yi eski bırakırsa oyun bileşenlerinde **erişim ihlali** görürsün. Bu kod hatası değil: o projeyi temiz yeniden derle.
- Değişen diğer başlıklar (az includer): `Viewport/SkinnedAsScheduler.h`, `Api/RtApiPresentationTier.h`, `Api/RtApiBlueprint.h`, `src/Api/RtPlayerIpcPolicy.h`, yeni `Blueprint/BlueprintYaml.h`.
- **Yeni `.cpp`:** `src/Blueprint/BlueprintYaml.cpp`. Yalnız Studio vcxproj'una eklendi; Blueprint Player'da yok.
- **Shader değişmedi.** Binding, push constant ve `VulkanBackend.h`/`IBackend.h`/`RtApi.h` düzeni aynı.
- Studio **ve** Player derlenmeli. Android `player_sources.cmake` dokunulmadı (yeni Player `.cpp` yok).

## Kontroller (sırayla)

Studio testleri boş geçici sahnede çalıştırılır. Önce başlangıç küpünü sil (`scene.delete name=Default_Cube`).

1. **Studio: `python scripts/test/rt_blueprint_prefab_ipc.py` → PASS, Studio ayakta.**
   - Görmen gereken: geçersiz patch'ler reddediliyor (`WorldBlueprint patch: path does not exist` / `test failed at`). `prefab.list` içinde `moving_platform`, `interactive_door`, `pressure_plate` var; her biri instantiate oluyor ve tek undo ile siliniyor.
   - Bozuksa: Studio kapandıysa abort sürüyor demektir (`StartupCrash.log` içinde `signal 22`, yığın için `cdb -z StartupCrashSignal.dmp`).
   - ★ Sinsi: ret maddeleri başarıyla dönüyorsa bozuk belge sessizce sahneye taşınıyor demektir.
2. **Studio: `python scripts/test/rt_blueprint_yaml_ipc.py` → PASS.** `prefab.list` içinde `mesh_quad_yaml` olmalı (vcxproj kopya glob'u `*.rtprefab.yaml`).
   - Bozuksa: `mesh_quad_yaml` yoksa `x64/Release/assets/prefabs/` altına kopyalanmamıştır. Hatalı YAML `YAML line L:C` mesajıyla reddedilmeli; Studio kapanırsa parser yolunda bir nlohmann fırlatması kalmıştır.
3. **Regresyon:** `rt_atomic_batch_v2_ipc.py`, `rt_scene_authoring_ipc.py`, `rt_phase3b_graph_domain_ipc.py` → üçü PASS (bu partiden önce PASS'ti).
4. **Studio raster FSR düşük ölçek: `python scripts/test/rt_phase3_rt_fsr_motion_ipc.py`** (MaterialPreview, hibrit katman).
   - Görmen gereken: `raster_fsr_scale` değeri quality ≈0,667, balanced ≈0,588, performance 0,500, ultra_performance ≈0,333 (±0,01); `raster_fsr_dispatches` artıyor. Logda bir kez `[RasterFSR] scene extent WxH -> display WxH` satırı.
   - Gözle (ultra_performance): görüntü ekranı dolduruyor; ızgara/gizmo titremiyor; DoF ve gizmo örtmesi geometriye oturuyor; cam kırılması arkadaki geometriyle hizalı.
   - Bozuksa: sahne sol üst köşede kalıyorsa kompozisyon ekran boyutuna çekilmemiştir. Sis/gaz yanlış yerde örtüyorsa bir pas hâlâ ekran boyutunda örnekliyordur.
   - ★ Sinsi: `raster_fsr_scale` hatasız 1,0'da kalıyor. Bu, D32 derinlik blit'i desteklenmediği için devreye giren yerel ölçek yedeği demektir; raporla.
   - **Native AA:** kalite `native_aa` iken ölçek 1,0 ve FSR gönderim sayacı artmalı.
     Ardından düşük ölçekli bir kaliteye geçince oran tekrar düşmeli. Full RT Player'da
     hareketli karelerde Native AA için FSR etkin ve render/display boyutları eşit olmalı.
5. **Studio skinned AS önceliği: `python scripts/test/rt_skinned_as_budget_ipc.py`.** Sahne `tools/perception_bridge/out/wiezzorek-two-clips.rtp`, `viewport.set_shading mode=material`, iki karakter için `rig.set_pose_view mode=animated`.
   - Görmen gereken: `min_screen_px=4096` iken `skin_refits_deferred_small` artıyor ve refit düşüyor. Kamera 180° çevrilince `skin_refits_deferred_offscreen` artıyor ve `skin_refit_peak_staleness_frames` ≤ 45. Test sonunda kamera, politika ve katman geri yükleniyor.
   - Bozuksa: refit hiç düşmüyorsa frustum/ekran boyutu kapısı çalışmıyordur. Görünür karakter takılıyorsa sınırlar çok küçük hesaplanıyordur (normalize edilmemiş ağırlıklar).
   - ★ Sinsi: ekran dışındaki karakterin görünen gölgesi ya da yansıması saniyede ~4 kez güncellenir (`max_defer_frames=15`). Kimse bunu bug diye bildirmez.
6. **Player (`--project local_assets/minik_dunya/adventure/native/Minik_Dunya.rtp`): `python scripts/test/rt_phase3_rt_fsr_motion_ipc.py --player` ve `python scripts/test/rt_render_presentation_tiers_ipc.py --player`.**
   - Görmen gereken: `[PASS] direct RT ran SVGF on a published frame` ve hibritte raster FSR ölçeği <1.
   - Bozuksa: `unsupported_in_player` dönüyorsa eski Player exe çalışıyordur (politika derlenmemiş).
   - Not: Önbellek soğukken ilk Full RT geçişi RT pipeline derlemesi yüzünden 1–2 dk donabilir.
   - RT iskelet hareketi için donanım RT destekli Player'da döngüde klip oynatan bir
     iskeletli karakter sahnesi aç. Yerel Minik Dünya örneğinde karakter `3` ve
     klip `3_Walk` kullanılabilir. Full RT'yi ısıt, sonra ayrı süreçte
     `python scripts/test/rt_phase3_rt_fsr_motion_ipc.py --player --require-skinned-motion --character 3`
     çalıştır. Bu ölçüm sırasında kamerayı elle hareket ettirme.
     `[PASS] Player skinned motion` için klip zamanı ilerlemeli, doğrudan RT kare
     sayısı ve aynı cihaz rolünde `skinned_motion_dispatches` artmalı.
7. **Player akıllı FSR/SVGF: `python scripts/test/rt_player_smart_render_ipc.py`.**
   - Görmen gereken: hibritte auto → 720/1080p desktop_balanced'da FSR kapalı, SVGF kapalı. Açık `upscale=fsr` seçimi auto'yu eziyor ve `fsr_active=true`. Full RT'de auto → FSR + SVGF çalışıyor (`direct_rt_svgf`, `direct_rt_fsr`). Panel: "Ölçekleme (FSR)", "FSR kalitesi", "RT gürültü giderici (SVGF)" seçimleri ve altında "Kullanılan: FSR …, SVGF … - gerekçe" satırı. Sunum katmanı seçimi artık `player_operator.json` dosyasına kaydediliyor.
   - Bozuksa: `smart.error` dolu geliyorsa motion AOV ya da FSR DLL reddediyordur (mesajı oku).
   - ★ Sinsi: `smart.upscale=fsr` ama `fsr_active=false`. Panelde "(inactive)" ekiyle görünür; DLL yüklenmemiştir.
8. **Basınç plakası çökmesi: `python scripts/test/rt_blueprint_prefab_ipc.py --press`.** Hazır üçüncü şahıs oyuncusu olan bir Studio sahnesi gerekiyor.
   - Görmen gereken: oyuncu içerideyken plakanın dünya Y'si 0,04 düşüyor; çıkınca 1e-5 içinde geri dönüyor.
   - Bilinen riskler: aynı nesnede `mover` ile basınç birbiriyle çakışır. Basma sırasında `set`/undo/redo yapılırsa taban kaybolur ve plaka çökük kalır. Hareketli bir ebeveynin altındaki plaka tabanı yerel uzayda yakalar.

### Player render paneli

Player'da **F2 → Ekran → Görüntüleme ve ışıklandırma** bölümünü aç. Derlemeden sonra
bunu önce elle kontrol et. IPC testleri panelin yerleşimini ölçmez.

- **Hızlı Raster:** Raster kalite, ışık modu, TAA ve DoF görünür. FSR, SVGF,
  RT gölgesi, izlemeli probe ve iskeletli RT önceliği görünmez.
- **Hibrit RT:** Raster kontrolleri ve uygun olduğunda FSR görünür.
  Native AA seçildikten sonra TAA'yı kapatıp aç. FSR'nin ön koşulu ve kayıtlı
  kalite tercihi doğru yansıtılmalı. Gelişmiş bölümdeki Hybrid RT kontrollerini doğrula.
- **Tam RT:** Başarılı sunumda FSR ve SVGF görünür. Raster seçenekleri
  gizlenir. Donanım geri dönüşünde seçilen ve etkin yollar ayrılır ve
  kontroller etkin yola uyar.
- **Otomatik ve geri dönüş:** Önceki modda seçilen kalite tercihleri modlar
  arasında gidip gelince korunmalı. Sahne ışıkları ve render sıfırlama
  erişilebilir olmalı. Türkçe ve İngilizce etiketlerini kontrol et.

**Canlı sonuç (2026-11-29, Player Release x64):** Minik Dünya'da Hızlı Raster,
Hibrit RT ve Tam RT ekranları görüldü. Hibrit'te TAA kapatıldığında FSR
kontrolleri ön koşul mesajıyla değişti. Üç Player IPC betiği geçti. Raster ve
Full RT Native AA 1,000, Balanced raster 0,587. Karakter `3` klibi ilerlerken
9 yeni iskelet hareketi gönderimi ve 9 doğrudan Full RT sunumu kaydedildi.

## Açık kalanlar (bu parti kapatmıyor)

- Durağan Player Full RT birikimi ve SVGF son kare düzeltmeleri kullanıcı
  kabulü aldı. Studio'da durağan SVGF son kare regresyonu toplu teste dahil.
- Faz 4 Studio: Üst çubuktan Playtest başlat ve `game.playtest`
  (`operation="status"`) ile `active=true` doğrula. IPC ile durdur ve üst
  çubuk etiketinin dönmesini kontrol et. Sonra Python `rt.game.playtest("start")`
  ile başlatıp üst çubuktan durdur. Hazır oyuncu profili olan sahnede editör
  kamerası geri gelmeli. Mevcut IPC regresyonu `rt_game_modules_ipc.py`.
  Faz 4 servis duman testi `python scripts/test/rt_ui_engine_v2_smoke_ipc.py`.
  Geçici sahnede `--exercise-disposable` ile bileşen ekleme, değiştirme,
  geçersiz yamanın atomik reddi ve Playtest taşıyıcısı doğrulanır. Karakterli
  sahnede Pause → Step → Eject → Possess → Resume → Stop dene. Eject'te
  kamera editöre geçmeli ve oturum açık kalmalı. Studio'da Render Tier, Ctrl+K
  ve **View → Game Tools** panellerini ayrıca elle aç. HUD sürüklemesinin
  yalnız Apply ile kayda geçtiğini ve Outliner'da kapatılan alt dalın
  kökte tekrar çıkmadığını kontrol et. Entity Components içinden beş modun
  doğru Properties sekmesini açtığını doğrula. Gameplay Rules'ta iki eylemi
  yeniden sırala, Apply et ve yeniden açınca sıralamanın korunduğunu kontrol et.
  Viewport Debug'da rigid-body sınırı, trigger ve grid domain katmanlarını
  ayrı ayrı açıp kamera hareketinde hizalamayı kontrol et.
  Geçici sahnede `python scripts/test/rt_atomic_batch_v2_ipc.py` ile işlem
  kimliği, daha yeni düzenleme varken ret ve redo sonrası kimliği doğrula.
  AI Action Card için geçici sahnede `ai_title` verilmiş bir batch v2
  düzenlemesi uygula ve **View → Game Tools → AI Action Card** panelini aç.
  Başlığı, çağrı sayılarını ve **Test & Verify** sonucunu kontrol et. Daha
  yeni bir düzenleme kartı gizlemeli. O düzenlemeyi geri alıp **Undo AI Turn**
  ile yalnızca etiketli batch grubunun geri alındığını doğrula.
  Viewport istatistikleri açıkken kartı önce merkez dock'ta, sonra yüzen
  pencere olarak istatistiklerin üstünde aç. İstatistikler kartın arkasında
  kalmalı ve kart kapandığında viewport'ta geri görünmeli.

- `crate_breakable`, `torch_ignitable`, `patrol_npc` prefabları yazılmadı. Eksik bileşen ve kancalar `WORLD_BLUEPRINT.md` içinde.
- `interactive_door` kayan kapı olarak yazıldı (mover yalnız öteleme yapıyor). Açılması için olayına bir rules_v2 `entity.move` kuralı bağlanmalı.
- Skinned AS yeni sayaçları `rayfusion.scene_as` içinde değil, yalnız `viewport.get_presentation_status` içinde (`IBackend.h`'ye dokunmamak için).


---

## Ek parti — Player beden takibi: oda ↔ sahne eşlemesi v2 (2026-11-29 gece, Claude)

> Plan: `PLAYER_BODY_ROOM_MAPPING.md`. Codex'in yukarıdaki partisinden **bağımsız**; Player
> artımlı derleme + Studio'da `BalloonPaintDemo.cpp` / `BodyPoseRuntime.cpp` yeniden derlenir.
> `/Zs` Player (PlayerOperator, PlayerOperatorCameraUI, PlayerOperatorGameUI, BalloonPaintDemo,
> PaintPlayerSettings, BodyPoseRuntime) ve Studio (BalloonPaintDemo, BodyPoseRuntime) PASS.
> **Struct değişti:** `PlayerOperatorWidgets.h` `Console` (yalnız `PlayerOperator*UI.cpp`
> include eder). Operatör panelinde erişim ihlali = eski `.obj`, o dosyaları temiz derle.
> Yeni başlık bildirimi: `Input/BodyPoseRuntime.h` `BodyPlayArea` (8 includer). Shader yok.
>
> **Python kısmı zaten canlı** (46 test PASS): uzuv yönü homografiden, alan sınırı
> (+0,5 m dışı `outside`), ayna, adım ölçeği, durumda `outside`. ⚠ Eski (v1) kalibrasyonla
> canlı çalışırken 1 × 1 m karenin 0,5 m dışına çıkan oyuncu artık **yerleştirilmez** — bu
> doğru davranış; derlemeden sonra büyük bir dikdörtgenle yeniden kalibre et.

Kurulum: Player'da balon demosu, kamera seçili. Yerde oyun alanını kaplayan ölçülü bir
dikdörtgen (ör. 2,5 × 2 m) işaretli.

1. **Eski kalibrasyon hazır sayılmıyor.** Kamera ve oda sayfası.
   - Görmen gereken: "Kayıtlı kalibrasyon: Hazır değil", *Takibi başlat* kapalı, üstüne gelince
     "Önce ... adlı köşelerle kaydedin". Hızlı kontrolde "Zemin ayarlanmadı".
   - Bozuksa: hazır görünüyorsa `calibrationReady` v1 belgeyi kabul ediyor.
2. **Adlı köşeler + sıra kontrolü.** Kamera testi → *Zemin köşelerini işaretle*.
   - Görmen gereken: "Köşe 1 / 4'e tıklayın: Ön sol" … "Arka sol". 4 köşeden sonra 0,5 m'lik
     ızgara; **ön kenar kalın** çizilir. Ön köşeleri bilerek arkaya koy → turuncu "Ön köşeler
     görüntüde arka köşelerden aşağıda olmalı", *Kalibrasyonu kaydet* kapalı.
   - Bozuksa: ızgara zemine değil havaya/yana düşüyorsa köşe adı → oda koordinatı eşlemesi
     ters (`roomToPixel`).
3. **Sürükleme.** Bir köşeye tıkla-sürükle.
   - Görmen gereken: nokta beyazlaşır, fareyi izler, ızgara canlı güncellenir; bırakınca kalır.
     Köşeden uzağa tıklama (4 köşe varken) yeni nokta eklemez.
   - ★ Sinsi: ayna açıkken sürüklenen nokta ters yöne gidiyorsa piksel↔ekran dönüşümü aynayı
     iki kez uyguluyor.
4. **Kapsama uyarısı.** Görüntü yüksekliğinin %25'inden az kaplayan bir kare işaretle → turuncu
   uyarı; büyük dikdörtgende uyarı yok. Kaydet → "Hazır". *Kayıtlı köşeleri düzenle* aynı
   noktaları geri getirir.
5. **Otomatik hizalama + oyun alanı.** Yerleşim "Oyun kamerasını izle" seçili; *Takibi başlat*.
   - Görmen gereken: panelde merkez/dönüş değerleri ve "Şu anki oyun alanı: G × D m".
     `player.operator status` → `play_area` dolu, `room_placement.auto_source = scene_camera`.
     Kameraya doğru yürü → oyunda kameraya yaklaşırsın; ayna kapalıyken sağa (kameranın
     gördüğü) adım → ekranda sağa.
   - Bozuksa: kameraya yürüyünce yana kayma → `roomPlacement` yaw formülü (atan2(−fx, −fz)).
6. **Ayna modu.** Takibi durdur, *Ayna modu* aç, yeniden başlat.
   - Görmen gereken: önizleme aynalı, kendi sağına adım → ekranda sağa, kamera kesiti de aynalı.
     Kalibrasyon "Hazır" kalır.
   - ★ Sinsi: konum aynalı ama kesit değilse (ya da tersi) çocuk kendi görüntüsüyle elini
     ters yönde görür; ikisini birlikte kontrol et.
7. **Balonlar oyun alanında.** Oyun ayarları → Beden kontrolü açık, "En yüksek balon" 1,7 (ya da
   çocuk için 1,3) → Uygula. Takip açıkken patlat.
   - Görmen gereken: `paint.wet_demo status` → `spawn_now.source = play_area`, min/max oyun
     alanının içinde, y üst sınırı = en yüksek balon. Yeni doğan balonlar senin alanında ve
     elinin yetiştiği yükseklikte. Takibi durdur → `source` `room_auto`/`config`'e döner.
   - Bozuksa: balonlar hâlâ odanın her yerindeyse `body_controls` kapalı ya da `play_area` null.
8. **Adım ölçeği.** Elle 1,5 yap → Uygula → takip: 1 m yürüyünce oyunda ~1,5 m; kollar uzamaz
   (uzanma hissi aynı). Oyun alanı boyutu 1,5 katı görünür.
9. **IPC/Python:** `rt.player.operator("calibration.save", {...corners...})` aynı reddleri verir;
   `calibration.placement {"mode": "manual", "center": [1, 0]}` → status aynı.

10. **Oranı korunan önizleme (Python canlı, panel derleme ister).** 640×480 kamera: önizlemede
    görüntü 4:3 kalır, iki yanda siyah şerit. Köşe tıklaması ve ızgara görüntüyle örtüşür.
    - ⚠ **Bu derlemeden ÖNCE kalibrasyon yapma:** worker zaten şeritli önizleme yolluyor, eski
      panel tıklamayı tüm genişliğe eşliyor → köşeler yatayda kayık kaydedilir (takip etkilenmez).
    - ★ Sinsi: ayna açıkken şeritli önizlemede sürüklenen nokta imlecin altından kayıyorsa
      `previewRect` (C++) ile `preview_rect` (Python) farklı yuvarlıyor.
11. **Kamera döndürme.** Kamera ve oda → "Kamera döndürme (derece)" 90.
    - Görmen gereken: önizleme dik (insanlar ayakta), kalibrasyon "Hazır değil" (döndürme
      kalibrasyonu düşürür). Yeniden kalibre et, takip et: konumlar doğru.
    - Bozuksa: "different resolution" hatası → `upright_size` ile panel `uprightSize` uyuşmuyor.
12. **Çözünürlük değişimi aynı oranda.** 640×480 kalibre et, 1280×960 (varsa, aynı 4:3) seç.
    - Görmen gereken: kalibrasyon "Hazır" kalır, köşeler (Kayıtlı köşeleri düzenle) aynı yerde.
      16:9 bir moda geçince "Hazır değil".

Açık kalanlar: oyun alanını `game_design`'da Studio'dan yazmak; eğimin otomatik hesabı; sahne
içinde alan çerçevesi/ayak işareti; takip açıkken kamera kilidi (`force_home`). Arkadaşın
paketine Python + C++ için `scripts/package_player.ps1` ile yeni paket.
