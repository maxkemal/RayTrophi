# Sıradaki derleme kontrolleri

## Jolt 5.7.0 balon kabulü — Windows Player, 2026-12-11

**Windows Player x64 Release 09:36:49 — Oval oyuncaklı Gizli Resimler ve Workshop PASS.**

- `rt_body_proxy_ipc.py --player --run` iki sahnede de 6/6 geçti. Yürüyüşte ovalde 2,48 m, Workshop'ta 2,30 m hareket ve 1/2 fiziksel itme kaydedildi. Hızlı kol iki sahnede de bir fizik patlatması üretti. Yavaş kol 2/3 fizik teması üretti ve balonlar şişik kaldı. Yeniden belirmede yer değiştirme iki sahnede de 0,00 m. Kabul eşikleri değişmedi.
- `rt_balloon_body_ipc.py --run --exercise-disposable` ve `rt_balloon_motion_ipc.py` iki sahnede geçti. İki elle taşıma/bırakma, tek elle dokunma, takip kaybı ve oda sınırları doğrulandı. Önceki oval oynanış koşusunda patlatılan balon 3,47 saniyede geri geldi. Park'ta sekiz Jolt gövdesiyle hareket ve oda teması doğrulandı.
- `rt_balloon_jolt_motion_ipc.py --exercise-disposable` iki sahnede geçti. Ovalde 25 oda teması ve 0,556 ms tepe fizik adımı, Workshop'ta 13 oda teması ve 0,382 ms ölçüldü. Workshop'un yedi boya yüzeyiyle açılan düzeni ön düzlem üretmiyor. `--expect-front-barrier` özgün zemin ve üç duvar boya yüzeyi bırakılarak, sahne kaydedilmeden çalıştırıldı ve geçti. Ardından Workshop diskten geri açıldı.

> **Durum:** DERLEME BEKLİYOR — 2026-12-10: **Görünürlük senkronu (`ri.mask`) + Yumuşak kapı + HUD sağlık gradyanı/kan sıçraması + `camera.lens_weather` + Genel Aim DoF + Medkit** TAM derlemede (`audit_ipc`, `gen_ipc_descriptors --check`, `audit_player_includes` 786/786 PASS).

## ★ Genel motor özellikleri ve Son Sinyal takip düzeltmeleri (2026-12-10)

⚠ **TAM derleme** (Studio + Player x64 Release): `HudCanvas.h` ve `PlayerCharacterController.h` değişti. Shader YOK.
Yeni dosyalar: `Core/AimDof.{h,cpp}` (`RayTrophiStudio` + `RayTrophiPlayer` vcxproj + Android `player_sources.cmake` güncel).

Kontrol sırası:
1. **Derleme hatası yok mu** (Studio + Player x64 Release).
2. **Son Sinyal canlı kabul (Studio + Player):**
   - Studio'da `RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal.rtp` aç (Playtest kapalı) → `python RayTrophiStudio/assets/scenes/son_sinyal/check_live.py`
   - Playerda `Son_Sinyal.rtp` aç → `python RayTrophiStudio/assets/scenes/son_sinyal/check_live.py --player`
   - Doğrulananlar:
     - `ss_chip_*` parçaları 3 s sonra, `ss_keycard` ve `ss_medkit` alındığı anda görünürlükten tamamen kalkmalı (`TriangleMesh::visible` -> `RasterInstance::mask`).
     - `ss_medkit` yeşil haçlı sağlık çantası olarak ayrışmalı; alınınca `+35` can verip kaybolmalı.
     - `ss_door` kilit açılınca/tetiklenince `0.45 s` smoothstep ile yumuşak dönerek açılıp kapanmalı (`open_progress`).
     - Can azaldıkça `ss_health_bar` yeşilden sarıya ve kırmızıya dönmeli; her `entity.damaged` olayında tam ekran kırmızı vignette + kan sıçraması (`assets/ui/damage_splatter.png`) kısa flash yapmalı.
     - Sağ tık nişan (ADS) alındığında `character_controller.aim.dof` raycast odakla kamera DoF'unu açmalı, bırakılınca temiz kapanmalı (`aim.dof_active`).
     - `camera.lens_weather` kural aksiyonu (`game.core`) ve Player `camera.*_lens_weather` IPC izinleri çalışmalı.

> **Durum:** DERLEME BEKLİYOR — 2026-12-10: **R ucuz yol + O8 (çatışma, kural/anahtarlı kapı, tehlike bölgesi) + `GamePools` Player düzeltmesi** tek TAM derlemede birleştirildi (`audit_ipc`, `gen_ipc_descriptors --check`, `audit_player_includes` 785/785 PASS).

## ★ R (ucuz yol) + O8 (NPC silahı, ölüm/yeniden doğma, anahtarlı kapı, tehlike bölgesi) + Havuz düzeltmesi (2026-12-10)

⚠ **TAM derleme** (Studio + Player x64 Release): `RigidBodySystem.h`, `RuntimeSceneViewer.h`, `PlayerCharacterController.h`, `RtApi.h`, `scene_data.h` değişti. Shader YOK.
Yeni dosyalar: `Game/GameCombat.cpp`, `Api/RtApiGameCombat.{h,cpp}`, `Game/GameHazards.{h,cpp}`, `Api/RtApiGameHazards.{h,cpp}` (`RayTrophiStudio` + `RayTrophiPlayer` + Android cmake güncel).

Kontrol sırası:
1. **Derleme hatası yok mu** (Studio + Player x64 Release).
2. **Son Sinyal canlı kabul (Studio + Player):**
   - Studio'da `RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal.rtp` aç (Playtest kapalı) → `python RayTrophiStudio/assets/scenes/son_sinyal/check_live.py`
   - Player'da `Son_Sinyal.rtp` aç → `python RayTrophiStudio/assets/scenes/son_sinyal/check_live.py --player`
   - Doğrulananlar:
     - Oyuncu dururken `viewport.status.mesh_updates.raster_refit_nodes` artmamalı (`0` delta; uyuyan gövdeler atlanır).
     - `ss_crate` ve `ss_chip_0..5` `render_writeback: "transform"` kullanır (`rigid_writeback_transform_calls > 0`, `rigid_writeback_bake_calls == 0`).
     - `ss_chip_*` parçaları vurulan yüzeyden fırlayıp yerde durmalı, gölgesiyle birlikte 3 s sonra kaybolmalı (`GamePools` `liveSession` + `rebakeWorldMirror`).
     - `ss_sentry` (`game.combat`) nişan alıp ateş etmeli; ölüm (`entity.died`) → `1.5 s` sonra `entity.respawn` oyuncuyu tam canla `(0, 0, 2.4)` başlangıcına döndürmeli.
     - `ss_door` anahtarsız kilitli kalmalı; `ss_keycard` alınınca (`keycard == 1`) kapı açılmalı (`locked: false, open: true`).
     - `ss_hazard_arc` (`arc_leak`) üzerine basınca `game.hazards` periyodik hasar uygulamalı.

> **Durum:** CANLI — 2026-12-10 gece geç: **büyük oyun katmanı partisi YAZILDI, /Zs PASS, derlenmedi — TAM derleme.** O3 kural ile kırma, O4 varlık havuzu, collider `all_static`, HUD ikon/sayaç/animasyon, O7 sim bütçesi uygulama. Önceki parti (culling + backstop) kullanıcı CANLI doğruladı.

## ★ Oyun katmanı partisi: kırma, havuz, collider modu, HUD ikon/animasyon, sim bütçesi (Claude + 4 alt ajan, 2026-12-10)

⚠ **TAM derleme** (yaygın başlıklar): `ParticleSimulation.h` (`SimulationGridDomainDesc` 3 alan),
`Core/PlayerCharacterController.h`, `Game/HudCanvas.h`. Artımlı derlemede eski .obj erişim ihlali verir —
kod hatası sanma, tam derle. Shader YOK. Yeni .cpp: `Game/GamePools.cpp`, `Api/RtApiGamePools.cpp`,
`Game/HudImages.cpp`, `Game/HudAnimation.cpp` (Studio+Player+Android), `UI/HudCanvasEditorIconAnim.cpp`
(yalnız Studio). Descriptor üretildi, audit OK.

**`look_delta` "hatası" çözüldü — Player hatası DEĞİLDİ:** ölçüm betiğim değeri piksel sanıp ±300 yolluyordu;
kuyruk ±4π'ye kırpıyor = tam iki tur → yaw yerinde. Artık |değer| > 4π açık hatayla reddediliyor
("look_delta is in radians"). Teşhis sayaçları status'ta: `ticks`, `virtual_looks_applied`, `virtual_look_total_dx`.

**Canlı sonuç 1 (kullanıcı, Player derlendi 2026-12-10):** mermi ikonları ve azalma ✔, kıvılcım ✔; isabet parçaları YOK. Ölçüldü: `game.pools status` → `initialized:false, session_active:false, activations:0`, collider kapsamı ✔ (`visible_without_collider:1`). Kök: havuz `Game::playtestActive()`a bakıyordu, Player bu bayrağı hiç açmaz (bütçe zamanlayıcısı `#ifdef RT_PLAYER` ile doğru yapıyordu). `GamePools.cpp` `liveSession()` ile düzeltildi, /Zs PASS — **artımlı, tek .cpp**. Kırılan şey görmemen DOĞRU: Son Sinyal'de kırılabilir grup yok (madde 7 boş sahnede).

**Canlı sonuç 2 (kullanıcı + ölçüm, Player):** parçalar çıkıyor ama bazen yerinde kalıyor, bazen zeminde kayboluyor ve gölgesi kalıyor, bazen gölge duvarda kalıp parça hemen kayboluyor. Ölçüldü: etkinleştirilen parça hiçbir şeye çarpmadan düşüyor (3 m'den bırakıldı → 3,75 s'de y=-34,7). Sandık aynı zemine düzgün düşüyor (statik dünya sağlam). Kök: düz mesh'in iki köşe kopyası var — yerel `P_orig` (raster, dönüşümle çizilir) ve dünya aynası `P`. Havuz dönüşümü değiştirip `P`'yi yenilemiyordu → yüzey önbelleği ve Jolt gövdesi ESKİ yerde (park yeri ya da önceki düşüşün sonu) kuruluyor, gölge de oradan. Düzeltme: `setTransform` sonrası kimlik bake ile `P` = T_yeni × yerel dinlenme (`GamePools.cpp` `rebakeWorldMirror`, etkinleştirme + geri yükleme). /Zs PASS — **artımlı, tek .cpp**. Beklenen: parça vurulan yüzeyden fırlar, yere düşüp DURUR, gölgesi kendisiyle birlikte; 3 s sonra parça ve gölge birlikte kaybolur.

Sıra (bağımsız ve hızlı önce):
1. **Derleme hatası yok mu** (Studio + Player). Yeni .cpp'ler projede (Player vcxproj + Android cmake üretildi).
2. **Son Sinyal açılıyor mu (Player):** sahne yeniden üretildi (`all_static` collider, 6 parça `ss_chip_*`
   `pool:chip` etiketli, `assets/ui/round.png`). Oyun başında 6 küçük çelik parça GÖRÜNMEMELİ (havuz gizler).
   ★ Sinsi: parçalar spawn önünde (x≈1,1–1,6, z=-3,2) yerde duruyorsa havuz başlamamıştır.
3. **HUD ikon sayacı:** sağ altta ince çubuk yerine 8 mermi ikonu (mavi), ateşte biri sönük olmalı ve sayaç
   kısa bir nabız atmalı; 3 ve altında kırmızı yanıp sönme; şarjör boşalınca bir flaş (`hud.animate` kuralı).
   İkon yoksa `hud.status.missing_images` dolu olur — yol/paketleme sorunudur. ★ Player Windows Vulkan ImGui
   doku yolu (`PlayerSwapchainPresenter::createUiTexture`) canlı denenmedi: Studio'da görünüp Player'da
   görünmüyorsa oradadır.
4. **İsabet parçaları:** her isabette yüzeyden 2 küçük parça normal yönünde fırlamalı, ~3 s sonra kaybolmalı;
   7. isabetten sonra en eskiler geri dönüştürülür (`game.pools status` → `recycled`). Parça yüzeyin içinde
   doğup fırlarsa/titrerse not et (konum tam yüzeyde; normal ofseti yok).
5. **Collider kapsamı:** `game.input_inject status_only` → `colliders {mode:"all_static", visible_without_collider:1,
   sample:["ss_duct_trim"]}`. Sandık backstop/hedef ayağında durmalı (artık liste değil mod sayesinde).
   Game Design kartında mod seçici + istisna listesi + "N visible meshes without collider" satırı.
6. **`check_live.py`** (Son Sinyal) → PASS (yeni: collider kapsamı, parça havuzu, HUD ikon kontrolü;
   `aim_at` işareti düzeltildi).
7. **O3 kırma (Studio, BOŞ sahne):** küp → fracture → kırılabilir grup; kural `character.hit →
   physics.break {entity:"$target", position:"$position", require_group:false}`; vur → parçalar dağılmalı,
   `fracture.broken` olayı; Playtest Stop → küp bütün. Sonra projeyi kaydet, Player'da aç: ARTIK REDDEDİLMEMELİ;
   `game.pools status` → `fracture_groups` listesi, `physics.break_fracture_group` çalışmalı.
   ★ Sinsi: Player'da parça yoksa (geometri kaydedilmemiş proje) obje bütün kalır, yalnız logda uyarı.
8. **O7 sim bütçesi (BOŞ sahne, Playtest):** 3 gaz domain'i farklı uzaklıkta; `sim.runtime_config
   {sim_budget_ms:0.05}` → `sim.runtime_status.global.enforced:true`, `slept_by_budget`'ta EN UZAK,
   `sleep_reason:"budget"`; asla hepsi uyumaz. `budget_exempt` → uyanır ve bir daha uyumaz. `sim_budget_ms:1000`
   → ~120 adım sonra uyanma. `max_lifetime_s:2` → `expired`, `sim.domain_wake` geri getirir.
   `max_active_gas_domains:1, sim_budget_ms:0` → yalnız en yakın gaz aktif. RTP kaydet/aç → domain alanları kalır.
   ★ Sinsi: `release_on_expire` donmuş gazı görüntüden silebilir (GPU tamponu bırakılır) — gözle bak.
   Sim panelinde "Live Sim Budget (Game)" başlığı.
9. **Kapı kuralı:** `all_static` modunda yazılmış kapı `exclude`'da değilse tasarım kaydı hata verir
   ("door must be in colliders.exclude…") — kasıtlı.

## ✔ Dinamik nesne kayboluyor (culling) + sandık backstop'a giriyor — CANLI (kullanıcı 2026-12-10: "kutu doğru görünüyor duvardan içeri girmiyor")


Artımlı derleme: yalnız `Backend/VulkanViewportBackend.cpp`. Başlık/shader YOK.

**Kaybolma — kök neden:** tek görünürlük testi GPU `raster_cull.comp` (örnek başına dünya küresi). Küre
`ri.worldBBox`'tan, o da yapım anındaki `m_rasterMeshBBoxes`'tan gelir. Katı cisim pozu dönüşüme DEĞİL
köşelere pişirir (`applyRigidBakedTransform`; `RtApi.cpp:946` notu) → refit yolu (`refitRasterMeshSoA` /
`updateRasterMeshFromTriangles`) yalnız köşe yüklüyordu, küre yazılan yerde kalıyordu. Kamera yakın ve yana
bakınca eski küre kesik piramidin dışına düşer → çizim atlanır. Statikler hiç refit olmaz; dönüşümle taşınanlar
`syncRasterInstanceTransformsImpl` ile zaten tazelenir. Düzeltme: refit sonrası yerel AABB yeniden hesaplanır,
yalnız o meshin örneklerinin sınır/matris yuvaları güncellenir (maliyet = taşınan meshin köşe sayısı).
Yan kazanç: RayFusion TLAS dünya ızgarası sınırı da aynı bayat kutuyu okuyordu.

**Backstop'a girme — sahne hatası:** `ss_station_trim` (backstop, hedef ayağı, yan paneller) collider
listesinde yoktu → fizikte yoktu; sandık backstop'un 8 cm içindeydi (ölçüldü). Listeye eklendi, `.rtp`
yeniden üretildi. `ss_duct_trim` bilerek dışarıda (göz hizasındaki amber plaka ilk test atışının yolunda).

Sıra:
1. **Derleme hatası yok mu** (Studio + Player).
2. **★ Kaybolma gözle:** Player'da Son Sinyal'i yeniden aç, sandığı it/devir, kamerayı dibine sok ve yana
   süpür. Her açıda görünmeli. Hâlâ kayboluyorsa: düzeltme bu yoldan geçmiyor (sandık başka yoldan taşınıyor) —
   log'la birlikte söyle. ★ Sinsi: Studio'da sorun hiç görülmeyebilir (farklı senkron yolu); test Player'da.
3. **Backstop:** sandığı arka duvara it → backstop panelinin önünde durmalı, içine girmemeli.
   Hedef ayağına ve yan panellere de çarpmalı. Karakter de artık bunlara çarpar (önceden içinden geçiyordu).
4. **Son Sinyal canlı:** `check_live.py` → PASS (collider listesi değişti; yan panel/ayak test yoluna
   girerse "timed out moving" çıkar — o zaman yol değil liste sorunudur).
5. **Sculpt regresyonu (kısa):** Studio'da bir mesh'e sculpt fırçası → görüntü/performans eskisi gibi
   (ipuçlu refit sınırı yalnız büyütür; tam tarama yok).

## ★ Oyuncunun sandığı itmesi — karakter kütlesi + itme gücü (Claude, 2026-12-10 gece geç)

⚠ **TAM derleme:** `Core/PlayerCharacterController.h` (`ControllerConfig` iki yeni alan). Shader YOK.

Ölçüm (Player, canlı, 2026-12-10): oyuncu 3 s sandığa yürüdü → sandık yalnız **0,14 m** kaydı ve oyuncunun
ayakları **0,33 m'ye çıktı** (sandığa TIRMANDI). Sebep iki: Jolt itme gücü (100 N) ve karakter kütlesi (70 kg)
kodda sabitti; `step_height` varsayılanı 0,4 m = sandığın boyu, yani sandık "basamak" sayılıyordu.
Yeni: `character_controller.mass_kg` (70), `push_strength_n` (100; 0 = itemez). Panel: Game Design →
"Character mass", "Push strength". Son Sinyal: step_height 0,3, push 400 N, mass 80.

Sıra:
1. **Derleme hatası yok mu** (Studio + Player).
2. **★ Son Sinyal canlı:** `check_live.py` → `PASS … crate shot and player push`. Yeni adım: oyuncu sandığa
   yürür (hareket girdisi dünya yönüne çevrilir), sandık ≥0,15 m kaymalı, ayak yüksekliği ≤0,15 m kalmalı.
   Bozuksa: "climbed the crate" = step_height okunmadı (eski .rtp); "moved only" = push_strength_n Jolt'a
   gitmedi (bayat .obj) ya da 400 N az; "never reached" = yön eşlemesi yanlış.
3. ★ **Bilinen risk — testteki `aim_at`:** canlı deneyde Player'da `game.input_inject look_delta` **yaw'ı hiç
   değiştirmedi** (0,1677 → 0,1677). Ölçülen ileri yön (sin yaw, 0, −cos yaw) yani yaw>0 → +x; `aim_at`
   yorumu "yaw>0 → −x" diyor (alt ajan tahmini). Sandık atışı adımı `aim_at` hatasıyla düşerse motor
   değil test; önce `look_delta`'nın Player'da neden yaw değiştirmediğine bak (Studio'da da dene).
   ★ Sinsi: Studio'da çalışıp Player'da çalışmıyorsa sanal bakış girdisi Player girdi yolunda tüketilmiyor.
4. **Gözle:** sandığa yürü → önünde kaymalı, üstüne çıkılmamalı; 0,3 m'lik basamaklar hâlâ çıkılabilmeli.

## ★ O2 — isabet noktasında itme (Claude, 2026-12-10 gece)

Artımlı derleme yeter: tek başlık `Game/GameSimBridge.h` (yalnız fonksiyon imzası, varsayılan argümanlı). Shader YOK.
`physics.impulse` kural aksiyonu: `impulse [x,y,z]` YA DA `magnitude` + `direction` ([x,y,z] | `"$normal"` |
`"-$normal"` = yüzeyin içine), `at: "$position"|[x,y,z]` (o noktada uygular → dönme), `require_body:false`
(gövdesiz hedef sessizce atlanır — tek isabet kuralı duvar + sandık). IPC `physics.apply_impulse` +`at`.
Düğüm editöründe alanları var. Son Sinyal: `ss_crate` (0,4 m, 8 kg, x=-1,5 z=-8,4, şeridin solunda), preset
`surface_impact`'a `physics.impulse {magnitude 6, -$normal, at $position, require_body false}` eklendi.

Sıra:
1. **Derleme hatası yok mu** (Studio + Player).
2. **★ Son Sinyal canlı:** yeniden üretilen `.rtp`'yi aç → `check_live.py` → `PASS … and crate push`.
   Yeni adım sandığa nişan alıp vurur, sandık ≥2 cm kaymalı ya da devrilmeli.
   Bozuksa, test mesajına göre:
   - "not simulated" = katı cisim Playtest'te yüklenmedi (`rigid_bodies` okunmuyor / Playtest başlangıcı
     gövde kurmuyor) — itme kodu değil;
   - `aim_at` hata (yaw/pitch/hedef yazar) = testin nişan işaret varsayımı yanlış (alt ajan tahmini),
     motor değil — gözle sandığa ateş edip bak;
   - vuruldu ama hareket yok + `actions_failed` artmadı = itme atlandı: `$target` sandığın adı değil
     (isabet olayı mesh parça adını veriyor olabilir) → `require_body:false` sessizce yuttu.
     ★ **Sinsi durum bu:** her şey PASS gibi görünür ama hiçbir şey itilmez. `physics.apply_impulse
     {object:"ss_crate", impulse:[0,0,-6]}` elle → sandık hareket ediyorsa sorun ad eşlemesinde.
3. **Duvar isabetleri:** mevcut `check_impact` `actions_failed` değişmedi der → `require_body:false` çalışıyor.
4. **Gözle:** sandığa üstten vur → devrilmeli; yana vur → dönerek kaymalı; karakter sandığın içinden geçmemeli
   (sandık controller collider listesinde DEĞİL, paylaşılan dünyadan engellemesi bekleniyor — okunarak, test edilmedi).
5. **P2 (önceki parti, gözle bekliyor):** duvara yaklaşınca silah geri çekilip namlu kalkıyor mu.

## ★ HUD oyun stili + P2 elde tutulan aletin engele çarpması (Claude, 2026-12-10 akşam)

⚠ **YAYGIN STRUCT DÜZENİ DEĞİŞTİ — TAM/temiz derleme:** `Game/HudCanvas.h` (`HudWidget`: fill, fill_end,
accent_*, text_effect_*), `Core/PlayerCharacterController.h` (`ViewModelConfig::clearance` + çalışma üyeleri).
Artımlı derlemede tuhaf erişim ihlali = bayat .obj. Shader YOK.

Ne değişti:
- **HUD:** siyah zeminin kökü motor değil sahneydi (mesajlara elle %88 koyu `bg_color` verilmişti), ama yazar
  buna mecburdu: kutusuz metni okunur kılacak araç yoktu. Yeni `style.fill` (fade_right/left/up/down, sona doğru
  saydamlaşan zemin), `style.accent` (kenar şeridi), `style.text_effect` (shadow/outline). `text` widget'ı
  varsayılan **gölgeli** saydam. Studio HUD editörü yeni alanları düzenler (ve artık padding değişince diğer
  stil alanlarını silmez — eski editör bütün `style`'ı üzerine yazıyordu).
- **Son Sinyal HUD'u:** mesajlar (`[R] DOLDUR`, `DOLDURULUYOR`, `CEPHANE YOK`) kutusuz + konturlu; İSABET kutusuz +
  alt şerit; CAN/CEPHANE plakaları çerçevesiz, ekran ortasına doğru saydamlaşan koyu ton + renkli kenar şeridi.
- **P2:** `first_person.view_model.clearance {length_m, radius_m, raise_deg, retract_m, response_s, fire_block}`.
  Sabit gözden bakış yönünde küre süpürme → `obstruction` 0..1 → alet tutamak etrafında geri çekilir + namlu kalkar.
  `obstruction ≥ fire_block` → atış reddedilir, `character.fire_blocked {other:"clearance"}`. Durum:
  `view_model.clearance {obstruction, target, hit_distance_m, fire_refused}`. Panel: Game Design → View-model
  altında "Clearance" satırları. Son Sinyal'de açık: 0,7 m, fire_block 0,9.

Sıra:
1. **Derleme hatası yok mu** (Studio + Player).
2. **★ HUD gözle (asıl istek):** Son Sinyal'i aç (yeniden üretildi), Playtest. Mesajlarda siyah kutu OLMAMALI;
   metin aydınlık zeminde de okunmalı (kontur). Plakalar köşede koyu başlayıp ortaya doğru kaybolmalı, kenarda
   renkli şerit. Bozuksa: kutular hâlâ siyah = eski .rtp açık (yeniden aç) ya da bayat HudCanvas.obj;
   metin okunmuyor = text_effect çizilmiyor (`hud.status` widget'ında `style.text_effect` var mı bak).
   ★ Sinsi: degrade köşeleri köşeli (ImGui yuvarlak çok renkli dikdörtgen çizmiyor) — beklenen, bug değil.
3. **HUD editörü:** bir widget'ta padding değiştir → Fill/Accent/Text effect değerleri KALMALI.
4. **★ P2 gözle:** Playtest'te duvara yürü. ~0,7 m kala silah geri çekilip namlu kalkmalı, uzaklaşınca yumuşak
   dönmeli; tam dayanınca ateş etmemeli (flaş yok). `Invoke-RtIpc game.input_inject @{ status_only = $true }`
   → `view_model.clearance.obstruction` duvarda ~1, açıkta 0.
   ★ **Sinsi:** açık alanda da obstruction sürekli ~1 ise süpürme oyuncunun KENDİ kapsülüne ya da silah
   collider'ına çarpıyor (başlangıç içeride → mesafe 0). Belirtisi: hiç ateş edilemez ve test "held tool must
   be clear in the open lane" der. Çözüm süpürmeden kendi gövdesini dışlamak.
   Titreme (köşede ileri-geri) = histerezis 0,02 yetmiyor.
5. **Son Sinyal canlı:** `check_live.py` → PASS (yeni: açık alanda tıkanma ~0, hiçbir test atışı reddedilmedi);
   sonra `--player`.

## ★ O1 — efekt hazır ayarı + ışık darbesi (Claude, 2026-12-10)

Yalnız .cpp + yeni dosyalar; **struct düzeni değişmedi**, artımlı derleme yeter. Shader YOK.
Yeni: `Game/GameEffects.{h,cpp}` (modül `game.effects`, zorunlu/her projede açık), `Api/RtApiGameEffects.{h,cpp}`
(IPC/Python `game.effects`: status / configure / play / stop). Kural aksiyonları `effect.play {preset}` ve
`light.pulse {lights, intensity, duration_s, falloff, …}`. `GameModule.cpp`: modül kaydı + olay listesine
`character.fire_blocked` ve `resource.*` olayları (önceki partide eksikti → bu olaylara bağlanan kurallar
"rules_v2_unknown_event_type" ile reddediliyordu). Studio/Player vcxproj + Android listesi üreticilerle güncellendi.

Sıra:
1. **Derleme hatası yok mu** (Studio + Player). `registerEffectsGameModule` bağlama hatası = `GameEffects.cpp` projede yok.
2. **Modül görünüyor mu:** `Invoke-RtIpc game.modules` → listede `game.effects` (optional=false, enabled).
   Yoksa: `registry()` içindeki kayıt satırı derlenmemiş (bayat GameModule.obj).
3. **★ Son Sinyal canlı:** `son_sinyal/Son_Sinyal.rtp` yeniden üretildi (preset `surface_impact` = kıvılcım + `light.pulse`
   + ses; "ışığı söndür" zamanlayıcı kuralı SİLİNDİ). Studio'da aç, Playtest başlatmadan `check_live.py` → PASS.
   Yeni denetim: her isabette `game.effects status.played` +1, darbe bitince `active_pulses` boş ve ışık 0'a dönmüş.
   Bozuksa: "surface_impact effect preset missing" = tasarım uygulanırken preset reddedildi → Studio log'unda
   `effects: invalid_effect_action…` notu (hangi aksiyonun doğrulayıcısı reddetti yazar);
   "impact effects reset" zaman aşımı + `active_pulses` dolu = `live_tick` çağrılmıyor (Playtest'te modül tick'i).
   ★ **Sinsi durum:** ışık yanıyor ama hiç sönmüyor ve test zaman aşımına düşmüyorsa — darbenin "dinlenme"
   parlaklığı yanlış okunmuş (ör. önceki darbe sürerken yeniden kullanılan ışık). `active_pulses[].rest` 0 olmalı.
4. **Panel:** Game Design → Effects bölümü (alt ajan yazdı): preset listesi, aksiyon JSON düzenleme, Apply hata
   satırı; Logic Node Graph'ta `effect.play` / `light.pulse` editörleri. Apply'da yanlış bir aksiyon = kırmızı değil,
   satır içi hata metni, taslak kaybolmamalı.
5. **Player:** `check_live.py --player` → PASS (Player'da `configure` reddedilir, `play/status/stop` açık).

## ★ FPS genelleştirme — kaynaklar + HUD zemin yapısı (Claude, 2026-12-10)

⚠ **YAYGIN STRUCT DÜZENİ DEĞİŞTİ — TAM/temiz derleme önerilir:** `Game/GameComponents.h` (`EntityRecord::resources`),
`Game/HudCanvas.h` (`HudWidget` yeni alanlar), `Core/PlayerCharacterController.h` (`FireConfig::cost`, `FireMagazine.h`
SİLİNDİ). Artımlı derlemede tuhaf erişim ihlali = bayat .obj, kod hatası değil. Shader YOK.

Ne değişti: motor "cephane" bilmiyor. Ammo/reserve = `components.player.resources`, atış bedeli = `fire.cost`,
doldurma = kural `character.reload → resource.transfer`. HUD'da `player:*` bağları kalktı → `entity:<id>.<kaynak>`.
`text` widget'ı varsayılan SAYDAM; zemin = `panel` widget'ı, etiketler `parent` ile bağlı. Ayrıntı
`FIRST_PERSON_CONTROLLER.md` §11.

Sıra:
1. **Derleme hatası yok mu** (Studio + Player). `FireMagazine` / `ammunition()` diye bir hata = eski referans kaldı.
2. **IPC denetimi:** `python scripts/audit_ipc_capabilities.py` → OK (ajan çalıştırdı: OK, descriptors current).
3. **★ Son Sinyal canlı (asıl test):** Studio'da `son_sinyal/Son_Sinyal.rtp` aç (yeniden üretildi), Playtest BAŞLATMADAN
   `python RayTrophiStudio/assets/scenes/son_sinyal/check_live.py` → `PASS Son Sinyal: ...`. Sonra Player'da `--player`.
   Yeni denetimler: ateş bedeli `player/ammo`; kaynak sayıları `game.components status`'tan; boş şarjörde
   `fire.blocked` artmalı; doldurma `ammo.transfer` varken başlar, bitince 8/24; etiketler panelinin içinde kalmalı
   (640×360 ve 1920×1080).
   Bozuksa: "unexpected starting ammunition" = kaynaklar yüklenmedi (components parse) ya da Playtest başlangıcı
   sıfırlamadı; "reload starts" zaman aşımı = `character.reload` kuralı tetiklenmedi (kural `when` olayı) ya da
   `resource.transfer` reddedildi (`resource.transfer_refused` olayına bak); "left its panel" = parent rect çözümü.
4. **★ Gözle — HUD zemini (kullanıcının istediği):** Son Sinyal'de alt köşelerde YALNIZ iki plaka zemini görünmeli;
   CAN / CEPHANE / YEDEK etiketlerinin ve değerlerin arkasında AYRI koyu kutu OLMAMALI. Metinler kutularında dikey
   ortalı. "[R] DOLDUR" / "DOLDURULUYOR" / "CEPHANE YOK" çipleri kendi bg_color'larıyla kutulu (bilerek).
   ★ Sinsi olan: etiket arkasında hâlâ kutu varsa ama plaka da görünüyorsa göze "biraz koyu" gelir ve fark edilmez —
   yakından bak. Kutu var = proje eski `.rtp`'den yüklendi (serileştirilmiş bg_color açıkça yazılı) → sahneyi yeniden üret.
5. **Studio HUD Canvas editörü:** önizleme runtime ile AYNI görünmeli (artık aynı `drawHudWidget`). Yeni alanlar: tip
   `panel`, Parent, Style (padding/radius/border), dikey hizalama. Bir paneli sürükle → çocukları birlikte gitmeli.
   Panel silinirse çocuklar onun üst öğesine bağlanır (kaybolmaz).
6. **Entity Components → Resources** kartı: kaynak ekle/sil, current/max/regen düzenle, Apply → `game.components
   authored.status`'ta görünmeli. Gameplay Rules'ta `resource.add/set/transfer` aksiyonları düzenlenebilmeli.
7. **Eski projeler:** `fire.ammunition` içeren profil artık "fire.ammunition was removed" hatası verir (bilerek, geriye
   uyum yok). Başka projelerde HUD `text` widget'ları kaydedilmiş `bg_color` taşıdığı için kutularını KORUR; yalnız
   bg_color yazmadan elle JSON yazılmış etiketler saydamlaşır.
8. **Bilinen açık (Sonra):** Player'da oturum yeniden başlarken (finale→reset) varlık kaynakları ve can başlangıca
   dönmüyor — Studio Playtest Stop anlık görüntüyle geri yüklüyor, Player'da bu yok. Girdi aksiyonları hâlâ sabit enum
   (adlı aksiyon tablosu sonraki parti); namlu flaşı view-model alanı olarak kaldı.

## ★ Canlı sonuç F6 (Claude, 2026-12-09, boş sahne)

- Regresyon: `rt_character_controller_fp_ipc.py`, `rt_character_camera_feel_ipc.py`, `rt_character_fire_aim_ipc.py`
  **ALL PASS** (view-model kapalıyken yollar değişmedi).
- `rt_character_view_model_ipc.py` **13 PASS / 2 FAIL**. Ölçülen: collider reddi; active/1 parça/kamera-yalnız; near_m
  0.0125; konum göz+0.05×ofset (0.0100, 1.6400, −0.0225) ve 90° bakışta aynı karede (0.0225, 1.6400, 0.0100); FOV oranı
  2.1082; nişan 75→40'ta oran 1.0000; Stop ışın bayraklarını geri yükledi.
  **FAIL = Stop dönüşümü geri yüklemedi** (2. turda ölçek 0.0005 = iki kez küçültme). ★ Kök: Studio Playtest Start
  `prepareStudioPlayer` → kontrolcü `prepare()` → SONRA `playtestSnapshot().capture()`. `prepare()` view-model'i
  hemen yerleştiriyordu → anlık görüntü ELDE pozunu yakaladı; Stop önce `reset()` ile geri koydu, sonra snapshot
  elde pozuna geri yazdı. Sonraki prepare o pozu "yazılmış" sandı. Düzeltme: yerleştirme `prepare()`'den çıkarıldı,
  ilk tick yerleştirir (/Zs PASS). ★ Ders: Playtest snapshot'ı prepare SONRASI alınır — prepare'de sahneye yazılan
  her şey Stop'ta "yazılmış değer" olur.
- **✔ 2026-12-09 öğlen derlemesi:** `rt_character_view_model_ipc.py` **ALL PASS 15/15** — Stop artık yazılmış pozu (5, 0.5, 5) ölçek (0.1, 0.1, 0.4) geri yüklüyor. Kalan: sonra F6 listesinin 3.
  maddesi (gözle). Bozuksa: Stop sonrası `scene.get_world_transform vm_gun` hâlâ göz yakınında → snapshot sırası.

## ★ Birinci şahıs F6 — view-model (Claude, 2026-12-09)

⚠ **Başlık değişikliği:** `Core/PlayerCharacterController.h` (`ViewModelConfig`, `FirstPersonViewConfig::view_model`,
özel üyeler) → onu include eden her TU yeniden derlenir. Tuhaf erişim ihlali = bayat .obj → temiz derleme.
Shader YOK, backend YOK. Ayrıntı ve tasarım gerekçesi `FIRST_PERSON_CONTROLLER.md` §8f.

Sıra (hepsi BOŞ sahnede, uygulama açık):
1. **★ Regresyon önce:** `rt_character_controller_fp_ipc.py`, `rt_character_camera_feel_ipc.py`,
   `rt_character_fire_aim_ipc.py` → ALL PASS. View-model kapalıyken (`object` "") hiçbir yol değişmemeli; bozuksa
   `prepareViewModel` boş nesnede erken dönmüyor ya da `tick` dönüşünde `actor` her kare true.
2. **Yeni** `rt_character_view_model_ipc.py` → ALL PASS: collider olan view-model reddi; durum active/1 parça/
   kamera-yalnız, `near_m` 0.0125; dünya konumu göz + 0.05×ofset, ölçek ×0.05; 90° bakışta AYNI KAREDE takip;
   `fov_deg 40` → oran 2.108, x/y ölçeği oranla, z değil; nişan zoom'unda oran kamera FOV'unu izler (→1.0);
   Stop dönüşümü ve ışın bayraklarını geri yükler.
   ★ **En sinsi:** silah bir kare GERİDE — dönerken "yüzer", hiçbir hata yok. Test 3. madde pozun tik sonrası okunan
   değerini karşılaştırır ama EKRAN gecikmesini göremez (refit kontrolcü tikinden önce servis edilirse) → madde 4.
   ★ İkinci sinsi: Stop sonrası bayrak kalıcı → editörde silah gölge düşürmüyor; kimse fark etmez (6. madde yakalar).
3. **Gözle (Studio Playtest, Solid/Material + RayFusion):** sahneye bir kutu "silah" koy, Game Design → first-person →
   View-model'de seç (ofset 0.2/−0.22/−0.45, depth 0.05). Görmen gereken: sağ altta sabit duran kutu; hızlı fareyle
   dönerken TİTREMEZ/geri kalmaz; duvara burnunu dayayınca duvarın İÇİNE girmez; zeminde gölgesi YOK ama güneş
   gölgesine girince kararır. FOV 40 yapınca daha az perspektif bozulması (daha "teleobjektif") görünür.
   Bozuksa: titreme = refit bir kare geç (Main.cpp `g_gpu_refit_pending` servisinin tik ile sırası); duvara giriyor =
   `depth_scale` 1 kalmış ya da panel yazmıyor; kutu ekranda yok = `near_m` < 0.01 (near düzlemi kırpıyor).
4. **Rendered (Vulkan RT) kısa bakış:** silah görünür ve aynı yerde; maliyet kamera hareketinde tam TLAS güncellemesi
   (bilinçli). OptiX'te gölge düşürür (bayrakları yok sayar — donduruldu, bilinçli).

## ★ Canlı sonuç F5 (Claude, 2026-12-09, boş sahne, RT shader derlemesi sürerken)

- `rt_character_controller_fp_ipc.py` **ALL PASS** — nesne başına çarpıştırıcı bölünmesi regresyon yapmadı.
- `rt_character_camera_feel_ipc.py` **ALL PASS** — "landing fired the rule" (triggered 1→2) dahil; `character.*`
  kayıt düzeltmesi tuttu. Dip −0.242 m.
- `rt_object_ray_visibility_ipc.py` **ALL PASS** (12/12).
- `rt_character_fire_aim_ipc.py` **ALL PASS** (ikinci koşu): isabet ADIYLA, mesafe 5.500 m, köken y 1.650, normal +Z;
  bekleme ikinci atış 0.27 s sonra (cooldown 0.3, IPC yoklama payı); ıska `hit=false object=""`; otomatik 10 atış/1 s
  @0.1; nişan FOV 75→40→75, bakış oranı 0.50; bob+sarsıntıda köken 1.650; kural hasarı 100→75; reload kuralı ateşlendi.
  ★ İlk koşu 14 FAIL — **test hatası, motor değil**: (1) `keep_stepping(4.0)` sanal kuyruğa 4 s komut koyuyor,
  `fire duration_s=0` onun ARKASINA giriyordu (FIFO) → atış ~3.9 s gecikti, test 2 s bekledi; (2) Studio penceresi
  arka plandayken Playtest kontrolcüsü yalnız sanal kuyruk doluyken tikler (`GameRuntime.cpp` `blocked &&
  !hasVirtualInput()` → askıya), kuyruk boşalınca bekleme süresi / bekleyen atış / nişan FOV geçişi DONAR (FOV 53'te
  kaldı). Düzeltme: test eylemleri `replace=True` + ardından nötr tutma (`act()` yardımcısı); nişandaki bakış
  aim-tutan komutun içinde. ★ Gelecek testler için ders: arka planda her eylemin ardından tutma koy.

## ★ Birinci şahıs F5 — ateş / nişan / şarjör olayı (Claude, 2026-12-08 gece)

⚠ **Başlık değişikliği, geniş artımlı derleme:** `PlayerInputBindings.h` (`PlayerInputAction::Count` 8→11),
`VirtualInputQueue.h`, `PlayerCharacterController.h`, `Game/InputMap.h` (`GamepadSnapshot` yeni alanlar). Derleme
sonrası tuhaf erişim ihlali = bayat .obj, kod hatası değil → temiz derleme.

Ne yazıldı: girdi eylemleri `fire/aim/reload` (fare `fire_mouse`/`aim_mouse` varsayılan none, reload R, pad RT/LT/X);
ayar `fire{range (0=kapalı), cooldown_s, automatic}`, `aim{fov_deg (0=yakınlaştırma yok), transition_s, look_scale}`;
atış ışını sabit gözden (bob/sarsıntı nişanı oynatmaz) Jolt çarpıştırıcılarına; olaylar `character.fire` (target=atıcı,
other=isabet), `character.hit` (target=isabet nesnesi, value=mesafe), `character.aim` 1/0, `character.reload`. Hasar
kuralla: `character.hit → entity.damage {entity:"$target"}`. ★ Kontrolcü çarpıştırıcıları nesne başına ayrı gövde.
Durum `game.input_inject` → `fire{enabled,held,pending,cooldown_remaining,shots,last{hit,object,origin,direction,point,
normal,distance}}`, `aim{held,blend,fov_deg,base_fov_deg}`. IPC `game.input_inject` `fire/aim/reload` alanları ve
`action` adları. Panel: Input Bindings'te 3 eylem + 2 fare satırı, first-person altında fire/aim satırları.

Sıra (hepsi BOŞ sahnede, uygulama açık):
1. **★ Regresyon önce:** `rt_character_controller_fp_ipc.py` ALL PASS. Çarpıştırıcılar nesne başına bölündü; düşüş,
   basamak, tünel aynı kalmalı. Bozuksa (ör. tünelde kalkış reddi gelmiyor / zeminden düşüyor): `prepare()`'deki
   `collider_descs` döngüsü — bir nesnenin mesh'i boş gövde vermiş ya da `owned_collider_bodies_` boş kalmış.
2. `rt_character_camera_feel_ipc.py` → **ALL PASS** (geçen tur FAIL olan kural maddesi dahil: "landing fired the rule").
   Bozuksa: olay kaydı geçti ama tetik yok → oturum `start` sonrası `playing`'de değil.
3. `rt_object_ray_visibility_ipc.py` → ALL PASS (F5 dokunmadı; hızlı güven kontrolü, isteğe bağlı).
4. **Yeni** `rt_character_fire_aim_ipc.py` → ALL PASS: tek atış hedefi ADIYLA vurur (~5.5 m), bekleme süresi,
   ıska (`object` ""), otomatik atış sayısı, nişan FOV 75→40→75, nişanda bakış yarı hız, bob+sarsıntı varken
   atış kökeni göz yüksekliğinde, kural ile hasar (sağlık 100→75), reload kabul.
   ★ **En sinsi:** `hit=true` ama `object=""` — ışın çarpıyor ama gövdenin adı yok (birleşik gövde geri gelmiş ya da
   hedef rigid body olup `sourceNameForHandle` boş). Hiçbir kural tetiklenmez, hata da yok.
   ★ İkinci sinsi: atış kökeni sallanıyor (`last.origin.y` 1.65'ten oynuyor) — nişan bob/sarsıntıyla titrer.
5. Elle (isteğe bağlı): Game Design → Input Bindings'te Fire/Aim/Reload satırları görünür; `fire_mouse=left` yapınca
   `interact_mouse=left` ile çakışma hatası verir (interact'ı none yap).

## ★ Canlı sonuç F3 + F4 (Claude, 2026-12-08 gece, boş sahne)

- `rt_object_ray_visibility_ipc.py` **ALL PASS** (material + rendered). Ölçülen merkez bölge (küp ekran ortasında):
  material both 0.850 / hidden 0.927 / shadow-only 0.683 / camera-only 0.908; rendered 0.892 / 0.937 / 0.670 / 0.942.
  Test düzeltmeleri: probe alanı `mean_luminance`; "küp çiziliyor" kontrolü tüm kare yerine **merkez 1/5 bölgede**
  (küp zeminle aynı gri, tüm kare ortalaması 0.0015 kıpırdıyordu); RT pipeline derlenirken kare **siyah** gelir —
  test artık bekler (ilk koşuda ~1 dk), siyahı ölçüm saymaz.
- `rt_character_camera_feel_ipc.py` 13 PASS / 2 FAIL: bob ±0.050 m, sway 0.030, steady eye sapma 0.000, dip −0.242 m
  (beklenen ~−0.25) ve geri döndü, sarsıntı tepe 0.079 m ve söndü. **FAIL = kural maddesi:** `invalid_rule_id_or_event`.
  ★ Kök: kontrolcü `character.jumped/landed/crouched/footstep` YAYIYOR ve belgelenmiş, ama `game.core`
  `registerAll` listesinde yoktu → F2'den beri hiçbir kural bu olaylara bağlanamıyordu, hatasız. Düzeltme
  `src/Game/GameModule.cpp` kayıt listesine 4 ad (/Zs PASS Studio+Player). **Sonraki derlemede:** F4 testi
  ALL PASS olmalı (son madde "landing fired the rule"). Bozuksa: kural reddi geçti ama tetik yok → oturum
  `start` ile `playing`'e geçmiyor ya da olay kuyruğunun tüketicisi playtest'te dönmüyor.
  Test düzeltmesi: `grounded()` yerde doğan karakter için iniş kaydı beklemiyor.
- `rt_character_controller_fp_ipc.py` **ALL PASS** (F4 sonrası regresyon yok).

## ★ Tek derleme sırası: F3 + F4 (Claude, 2026-12-08)

Önce F3 bölümünün 0–1. maddeleri (derleme + "bayraksız sahnede hiçbir şey değişmedi") — onlar bozuksa F4'ü
ölçmek anlamsız. Sonra iki boş sahne testi, sıra önemsiz: `rt_object_ray_visibility_ipc.py` (F3) ve
`rt_character_camera_feel_ipc.py` (F4). En sona F1+F2 regresyonu `rt_character_controller_fp_ipc.py` —
F4 kamera yazma yolunu değiştirdi, efektler kapalıyken bit-aynı olmalı.

## ★ Birinci şahıs F4 — kamera hissi (Claude, 2026-12-08)

`first_person.head_bob {amplitude, sway, cycle_length}` (faz yerde yürünen MESAFEYLE ilerler, hızla ağırlıklanır,
durunca söner), `first_person.land_dip {per_speed, max, recover_s}` (iniş hızıyla orantılı göz çöküşü), çekirdek
kamera sarsıntısı `include/Game/CameraShake.h` (yalnız başlık; en çok 8 sarsıntı toplanır, `(1-t/d)^2` söner).
Sarsıntıyı üretenler: kural aksiyonu `camera.shake` (game.core, `value_scale` olay değeriyle ölçekler) ve IPC
`game.camera_shake {operation status|trigger|clear}` (+ Python `rt.game.camera_shake`, Player izinli). Uygulayan
TEK yer kontrolcünün `writeCameraWithEffects`'i (iki görünüm). Etkileşim ışını efekt varken "sabit" pozdan atılır.
Durum: `game.input_inject` → `camera_effects {active, offset, steady_eye, bob_weight, land_dip_running, shake}`.
Panel: Game Design → First-person camera altında 6 satır. /Zs PASS (Studio+Player): PlayerCharacterController,
GameModule, RtApiGame, RtIpcGame, RtIpc; Studio: RtPythonGame, GameDesignUI. Descriptor 863/831, audit OK.

1. **★ Efektler kapalı = F1 aynısı.** Varsayılanlar 0 (`amplitude`, `sway`, `per_speed`); sarsıntı yokken
   `writeCamera` aynen çağrılır. `rt_character_controller_fp_ipc.py` ALL PASS olmalı. Bozuksa: kamera bir kare
   geride / titriyor → `steady_eye_` yolu efekt kapalıyken de devreye giriyor.
2. **Boş sahne testi** `python scripts/test/rt_character_camera_feel_ipc.py` → `ALL PASS`. Maddeler: kapalıyken
   kamera == steady_eye; bob yukarı+aşağı+yana; steady_eye göz yüksekliğinde kalır; düşüşte dip < −0.1 m ve geri
   döner; sarsıntı tetiklenir ve söner; `character.landed → camera.shake` kuralı inişte ateşlenir.
   ★ Sessiz: bob "çalışıyor" ama `steady_eye` de sallanıyorsa etkileşim hedefi yürürken titrer — testin
   "steady eye stays at eye height" maddesi tam bunu yakalar. Kural maddesi FAIL ve "rule accepted" PASS ise:
   oturum başlamadan kurallar koşmuyordur (test `game.session start` çağırıyor) — önce o.
3. **Gözle (Minik Dünya, Playtest first_person):** panelden Head bob 0.04 / sway 0.02 → yürürken hafif sallanma,
   durunca söner; Landing dip 0.04 → zıplayıp inişte kısa çöküş. Etkileşim hedefi işareti yürürken TİTREMEMELİ.
4. **Sınır:** sarsıntıyı yalnız karakter kontrolcüsü uygular; kontrolcü yokken tetik saklanır ve kontrolcünün ilk
   karesinde başlar (`controller_running` alanı bunu söyler). Serbest editör kamerası sallanmaz — bilinçli.

## ★ Birinci şahıs F3 — nesne başına kamera / gölge görünürlüğü (Claude, 2026-12-08)

Plan: `docs/dev/FIRST_PERSON_CONTROLLER.md` F3. Bayraklar instance MASK baytında (`Backend/ObjectRayVisibility.h`):
ikisi 0xFF, yalnız gölge 0x01, yalnız kamera 0xF0, gizli 0. Vulkan RT: kamera/sekme ışını `RT_MASK_CAMERA=0xFE`, gölge 0x05.
Raster: maske → örnek matrisinin `col1.w` (kameradan gizli) / `col2.w` (gölgesiz); ana geçiş, derinlik ön geçişi
(yeni `material_preview_depth_prepass.spv`), seçim/pick/solid kamera bayrağını, gölge atlası gölge bayrağını okur.
RayFusion kendi TLAS'ını raster maskesinden kurar → gölge ışını 0x05, probe/yansıma/GI 0xFE. OptiX/CPU bayrakları
YOK SAYAR (donduruldu). IPC `scene.set_ray_visibility {name,camera,shadow}` / `scene.get_ray_visibility`, Python
`rt.scene.set_ray_visibility`, outliner sağ tık "Visible to Camera" / "Casts Shadow", proje anahtarı
`object_ray_visibility`. Kontrolcü `first_person.body: hidden|visible|shadow_only` (alan `body_visible` → `body` enum).
Shader'lar ajan tarafından derlendi, iki yere kondu: material_preview(+_skinned_motion), material_preview_shadow,
material_preview_depth_prepass (YENİ), _shadow_opaque, object_pick, selection_mask, solid, rayfusion_rt_shadow,
rayfusion_probe_trace(+_beta), reflection_trace, screen_gi_trace, raygen (+iki hacim aşaması, -SplitVolumeOnly).
/Zs PASS (Studio+Player): VulkanBackend_Raster, VulkanViewportBackend, ProjectManager, RtApiObjectVisibility, RtIpc,
RtIpcSecurity, PlayerCharacterController, SceneObjectRename; Studio: RtPython, scene_ui_hierarchy, GameDesignUI.
`VulkanBackend.cpp` düz betikte HEP FAIL (betik FSR `ffx_api` include yolunu çözemiyor — ortam); FidelityFX include'u
eklenmiş yanıt dosyasıyla elle PASS (bu yolla bir namespace hatası yakalandı ve düzeltildi). `audit_ipc_capabilities` OK,
descriptor 862/830.

0. **★ Derleme (Studio + Player).** Yeni başlıklar `Backend/ObjectRayVisibility.h`, `Api/RtApiRayVisibility.h` (yeni
   .cpp yok); `PlayerCharacterController.h` alanı `body_visible` → `body` (enum) — artımlı derleme yeterli olmalı ama
   eski .obj şüphesinde temiz derle. Player paketine yeni `material_preview_depth_prepass.spv` girmeli
   (`player_shader_manifest.json` güncel); Android vk11 seti APK derlemesinde yeniden üretilir.
1. **★ Hiçbir şey değişmemeli (bayraksız sahne).** Herhangi bir sahne material + rendered + RayFusion gölgesi açık:
   görüntü öncekiyle aynı, gölgeler duruyor, seçim çerçevesi/tıklama çalışıyor. Bozuksa ve nesneler YOK/kayık:
   bir shader col1.w/col2.w'yi sıfırlamadan matris kuruyor (yeni shader listede yok). Derinlik ön geçişi açıkken
   nesneler titriyor/kayboluyorsa: `material_preview_depth_prepass.spv` eksik ya da eski (ön geçiş ile ana geçiş
   `invariant` eşleşmesi bozulmuş). ★ Sessiz: RT'de **hiçbir şey** görünmüyorsa raygen maskesi yanlış derlenmiştir.
2. **Boş sahne kabul testi:** `python scripts/test/rt_object_ray_visibility_ipc.py` → material + rendered için
   both/hidden/shadow/camera parlaklıkları ve `ALL PASS`. Eşikler (0.002) ilk koşuda kalibre edilecek — FAIL'de
   dört sayıya bak: `shadow ≈ both` = arka uç bayrağı yok sayıyor (★ en sinsi: get_ray_visibility "yalnız gölge"
   der, görüntü değişmez); `shadow ≈ hidden` = gölge de gitmiş (maske 0 yazılmış).
3. **Panel:** outliner'da nesneye sağ tık → "Visible to Camera" kapat: nesne kaybolur, gölgesi kalır (material ve
   rendered). "Casts Shadow" kapat: nesne durur, gölge gider. Proje kaydet → aç: bayraklar kalır. Bozuksa ve
   açılışta bayrak kayboluyorsa: yükleme bayrakları ilk yeniden kurmadan SONRA yazıyor (ProjectManager sırası).
4. **Birinci şahıs gövde:** Minik Dünya'da kontrolcü `view first_person`, karakter "3", Body = `shadow_only` →
   Playtest: kamera gövdeyi görmez, zeminde gövde gölgesi var; Stop → gövde normal görünür (bayraklar geri yüklenir,
   `scene.get_ray_visibility` 255). Durumda `body_shadow_only_meshes` > 0.
5. **Bilinen sınırlar:** OptiX/CPU render'da yalnız-gölge nesne GÖRÜNÜR (bayraklar yok sayılır). Yalnız-gölge nesne
   AO/SSS probelarına (maske 0x01) hâlâ görünür — temas gölgesi verir, bilinçli. Kayıt ada bağlı: yeniden adlandırma bayrağı
   taşır (geri al dahil); silme kaydı TUTAR (geri almada bayrak dönsün diye) — aynı adla yeni nesne bayrağı devralır.

## ★ Birinci şahıs F1+F2 — FP görünüm + hareket hissi (Claude, 2026-12-08)

Plan + sapmalar: `docs/dev/FIRST_PERSON_CONTROLLER.md` §9. /Zs PASS (Studio+Player: controller, JoltWorld, InputMap,
RtApiGame, GameRuntime, GameDesign, PlayerGameSettings, PlayerMain; Studio: GameDesignUI, RtPythonGame).
`audit_ipc_capabilities` OK, descriptor 860/828. **Bütün yeni hareket varsayılanları eski davranış** (ivme 0 = anlık,
coyote/tampon 0, `crouch_height` 0 = kapalı) — 3. madde bunun kabulü.

0. **★ TAM derleme + yapı uyarısı.** Yaygın header/struct düzeni değişti: `PlayerInputBindings.h` (enum'a `Jump`, `Crouch`
   — dizi boyu değişti), `VirtualInputQueue.h` (`crouch`), `JoltWorld.h` (`JoltCharacterStep::allow_air_jump`,
   `JoltCharacterState::jumped`, `setCharacterCapsule`), `PlayerCharacterController.h`, `InputMap.h`. Artımlı derleme eski
   .obj bırakırsa **erişim ihlali / bağlama tuşları kayık** görünür — kod hatası sanma, önce temiz derle.
1. **✔ CANLI PASS 11/11 (2026-12-08, boş sahne).** Ölçülen: iniş 6.05 m/s (√2gh = 6.26; %3 düşük, yere yapışma/ayrık adım),
   göz 1.650, fov 75.00, eğim 17.19° (0.3 rad) kamera ile birebir, zıplama tepe +1.23 m (v=5 → 1.27), tünelde a=6.5 m'de kalkış
   reddi, 17.8 m'de kalktı. Aynı derlemede `rt_player_character_movement_ipc.py` FP ayarıyla (karaktersiz) 6/6 PASS.
   Test dersleri: yerdeki karakterin bildirdiği düşey hız −g·dt ≈ −0.16 m/s (sıfır değil); kuyrukta bekleyen uzun komutun
   arkasına eklenen `look_delta` geç uygulanır → `replace=True`. Tekrar koşmak için:
   `python scripts/test/rt_character_controller_fp_ipc.py` → `ALL PASS` (iniş hızı ≈ 6.26 m/s,
   göz = ayak + 1.65, fov 75, kamera eğimi status ile 0.1° içinde, zıplama, tünelde kalkış reddi). Görmen gereken: her satır PASS.
   Bozuksa: `fov` FAIL → `camera.vfov` değil `fov` okunuyor (panel/çekirdek ayrışması); `crouch_blocked` FAIL içeride
   → `SetShape` must-fit sızma payı geniş; iniş hızı ~0 → `character.landed` hızı yere değdikten sonra okunuyor.
2. **Panel:** Game Design → Player Character & Camera → *View* (Third person / First person). FP'de *First-person camera*
   bölümü (eye height, crouch eye, FOV, pitch min/max, body visible), 3. şahıs bölümü gizli; *Movement feel*, *Crouch*,
   *Gamepad* bölümleri. Bağlamalarda **Jump** (Space) ve **Crouch** (C) satırları. Değiştir → Apply → `controller.status` aynı.
3. **✔ CANLI PASS (2026-12-08, `adventure/input_acceptance/Minik_Dunya.rtp`, kaydedilmedi):** `rt_player_character_movement_ipc.py`
   3. şahıs 6/6 (yürü 1.35 m, zıpla +0.99 m, duvar kayması, 0.3 m basamak, kenar düşüşü), `rt_game_virtual_input_ipc.py
   --exercise-disposable` 5/5. `rt_game_input_bindings_ipc.py --exercise-disposable` (elle, gerçek tuş) **ARALIKLI FAIL — AÇIK:**
   4 koşudan 2'si "old W binding moved the character" ile kaldı. Uzanma-animasyonu yarışı tahmini YANLIŞ çıktı (kamera durma
   beklemesi eklendikten sonra da kaldı). Editör WASD uçuşu değil (`studioPlayerOwnsCamera()` Playtest boyunca true). Test
   artık FAIL'de karakter ayağı / kamera göz / hedef hareketini ayrı yazıyor: ayak hareket ettiyse W karakteri sürüyor (bağlama
   hatası), yalnız kamera hareket ettiyse rig/çarpışma. Teşhisli sürümle 3/3 PASS, hata yakalanamadı (toplam 7 koşu, 2 FAIL). ★ Bu partiden önce de aralıklı mıydı bilinmiyor; kalırsa çıktıdaki "W diagnostics" satırlarına bak.
   **★ Davranış aynı (asıl regresyon).** Minik Dünya / atölye 3. şahıs: yürü-koş-zıpla F0'daki gibi; `rt_player_character_movement_ipc.py`,
   `rt_game_input_bindings_ipc.py`, `rt_game_virtual_input_ipc.py` PASS. ★ Sessiz makul sonuç: zıplama artık **Jump eylemi**
   (eskiden kodda sabit Space). Space'i başka eyleme bağlamış eski profilde varsayılan Space düşer → zıplama "çalışmıyor"
   gibi görünür ama hata yok; o profilde Jump'a tuş ata.
4. **FP elle (Studio Playtest + Player):** View=First person, karakter boş bırakılabilir. Fare tuşsuz bakar (göreli fare),
   yukarı/aşağı ±89°. Karakter seçiliyse gövde gizli (★ gölgesi de gider — F3'e kadar bilinen). C ile çömel, alçak tavan
   altında bırakınca kalkmamalı. `ground_accel` 40 / `air_control` .3 / `coyote_time_s` .1 ver: kenardan düşerken kısa
   süre zıplanabilmeli. Gamepad: sol çubuk yürü, sağ çubuk bak, A zıpla, B çömel, L3 koş.
5. **Playtest Stop:** kamera FOV'u Playtest öncesine dönmeli (`StudioPlayerState` vfov/fov). Dönmüyorsa ★ sessiz: sahne 75°'de kalır.
6. **Olaylar:** kural/ses tarafında `character.jumped`, `character.landed` (value = düşüş hızı), `character.crouched`
   (1/0), `character.footstep` (`footstep_stride` > 0 iken). Hiç gelmiyorsa `Game::postEvent` tüketicisi kare döngüsünde değil.

## ★ Birinci şahıs F0 — `PlayerCharacterController` + RTP `character_controller` (Claude, 2026-12-08)

Plan: `docs/dev/FIRST_PERSON_CONTROLLER.md`. **Davranış değişmemeli** — bu parti yalnız ad, şema ve panel.
`PlayerThirdPersonController.*` → `Core/PlayerCharacterController.*` (git mv); kamera durumu `ThirdPersonRigState`'e ayrıldı;
config `third_person{distance,height,shoulder,smoothing}` alt nesnesi; JSON okuyucuları tip denetimli (yanlış tip artık abort değil,
okunur hata). IPC alanları: `controller.status.third_person_controller` → `character_controller`, `game.playtest.third_person_ready`
→ `character_ready`, `game.player_camera.third_person_enabled` → `character_controller_enabled`, Player viewer status
`third_person` → `character_controller`, `observe.checks` `from_source third_person_spawn` → `character_spawn`.
`audit_ipc_capabilities.py` OK, `audit_player_includes.py` 772/772, **/Zs PASS** (Studio+Player, 13 dosya). Yerel Minik Dünya
projeleri (7 RTP + 1 `.controller.json`, `local_assets/minik_dunya/adventure/*`) göçürüldü, yanlarında `.bak`.

0. **★ TAM derleme, Studio + Player.** Dosya adı değişti (vcxproj×2, Player filters, `player_sources.cmake` güncel). Header
   `Core/PlayerCharacterController.h` yeni ad; eski `PlayerThirdPersonController.obj` artığı linkte çift tanım verirse
   `x64/Release/**/PlayerThirdPersonController.obj` silinmeli. Link hatası "unresolved thirdPersonController" = bir TU eski
   header'ı kullanıyor (grep sıfır dönmeli).
1. **Göç önce.** `python scripts/dev/migrate_character_controller.py <proje klasörü>` (kuru koşu) → listeyi gör, sonra `--write`
   (yanına `.bak`). Göçmemiş proje açılınca SceneLog: `game_design.third_person_controller was renamed to character_controller`
   ve karakter **yok** — ★ sessiz makul sonuç: sahne açılır, kamera serbest kalır, hata yalnız logda. Karakter yoksa önce logu oku.
2. **Studio paneli** (Game Design → Player Character & Camera): "Enable player character"; yeni katlanır bölümler
   *Third-person camera* (Distance/Height/Shoulder/Smoothing), *Look* (Invert Y, sensitivity), *Movement & collision*
   (kapsül, zıplama, çekim, eğim, basamak, yere yapışma), *Reach animation* (reach > 0 iken). Değiştir → Apply →
   `controller.status` aynı değeri döner, proje kaydedip açınca kalır. Bozuksa: alan JSON'a yazılmıyor ya da aralık farklı.
3. **Davranış aynı (asıl kabul).** Minik Dünya ve atölye (göçten sonra): Studio Playtest + Player'da yürü/koş/zıpla, kamera
   omuzdan aynı mesafede, duvara yaklaşınca kamera içeri girer. `rt_minik_dunya_player_ipc.py`,
   `rt_player_character_movement_ipc.py`, `rt_game_input_bindings_ipc.py`, `rt_game_virtual_input_ipc.py` PASS.
   Kamera farklıysa: `third_person` alt nesnesi okunmuyor (varsayılan 4 m / 1.6 m'ye düştü) — ★ sessiz, sahne yine "çalışır".
4. **Eski düz alan reddi.** `game.session controller.configure {"camera_distance": 3, ...}` → hata
   `camera_distance moved to third_person...`; `{"enabled": "yes"}` → `enabled must be a boolean` (uygulama ÇÖKMEMELİ).
5. Playtest eject/possess, `game.playtest status.character_ready`, `observe.checks reachable_from_spawn` (`from_source: character_spawn`).

## ★ Motor borç partisi — adım 5: Core'daki balon/gizli-nesne sızıntıları modül kancalarına (Claude, 2026-12-06)

**Sonuç (2026-12-07, kullanıcı TAM derlemesi, Studio 00:10 / Player 00:03 exe):**
- ✔ 1 `game.modules` Studio + Player: `paint` 5 yeni kanca, `operator_prefix hidden`, `goal.reached` kayıtlı, `coverage.threshold` yok.
- ✔ 2 `rt_hidden_game_objects_ipc.py --player` PASS; `status.hidden_objects.count == game.hidden.status.count`; bilinmeyen `game.nope.x` → "Unknown operator operation".
- ✔ 3 `rt_player_operator_ipc.py` PASS. (a) balon fikstürü (autostart true): `game.start/reset` demo yanıtı; (b) balonsuz `E:
t_kssets_test.rtp`:
  `{"mode":"scene_viewer","ok":true}`. Not: Minik Dünya da hazır balon demosu taşıyor → orada da demo sahiplenir (eskisiyle aynı).
  autostart=false yolu (`--check-manual-demo`) koşulmadı: o ayarlı bir sahne yok.
- ✔ 5 `agent.get_state_summary` → `runtime.simulation.module_publishes = 489`, `wet_paint_publishes` yok.
- ✔ 6 `hidden_pictures_oval_toys.rtp` (dist): `13_Park_Playhouse` geçici `blocks_player` yapıldı; modülün doğrudan yolu
  `[2.74,0,-0.35] → z −1.613`; motor kancası üzerinden `input.set_body_poses` ile içerideki beden AYNI değere itildi (tüm iskelet),
  dışarıdaki beden `[-3,0.65,3]` hiç oynamadı. (Sahnenin kendi tasarımında gizli nesne 0 — engel testte eklendi, proje değişimiyle silindi.)
- ✔ 7 `tools/perception_bridge/ipc_contract_probe.py` Player balon fikstürü: **29/29 PASS** (`timer_cycle`, `metric_goal_triggers_early_final` dahil).
  Ön koşul: fikstür oturum taşımıyor → önce `game.session configure {"duration_seconds":180}`. Studio'da: `coverage_goal` →
  `unknown_session_config_field`, kötü/fazla `goal` alanı reddedildi, varsayılan `goal: null`, raporlanmayan metrik oyunu bitirmedi.
  Studio'da oturum saati yalnız canlı/Play'de ilerler (zamanlayıcı orada `playing`'de kalır — beklenen).
- ☐ Elle: 4 (fare ile balon tut/bırak, F8/F9), video/derinlik kartının engelden kaçması (görsel), Studio Game Design
  "End on metric goal" alanları, 9 (modülsüz paket).

Not: `docs/dev/GAME_MODULE_BOUNDARY.md` §"Adım 5". IPC adları ve yanıt alanları aynı; tek ad değişikliği
`wet_paint_publishes` → `module_publishes`. Shader yok. **/Zs PASS** (Studio+Player): GameModule, BodyPoseRuntime,
PlayerOperator, RtApiGame, RuntimeSceneViewer, AppFrame (kartlar), PaintGameModule, PaintPlayerInput, BalloonPlayerInput,
HiddenPlayerCollision. `audit_ipc_capabilities.py` OK. Derlenmedi, canlı koşulmadı.

0. **★ TAM derleme, Studio + Player.** `include/Game/GameSession.h` (üyeler) ve `include/Game/GameModule.h` içindeki `ModuleHooks` struct'ı büyüdü
   (5 kanca + 2 string) ve neredeyse her oyun TU'su onu içeriyor. Artımlı derleme eski `.obj` bırakırsa
   kanca çağrısı yanlış ofsete gider: **erişim ihlali / rastgele çökme kod hatası değil, bayat obj'dir** →
   Temizle + Yeniden derle. Yeni başlık `Game/PlayerPresence.h` (cpp yok). Taşınan dosya:
   `Core/PlayerBalloonInput.*` → `Paint/BalloonPlayerInput.*` (vcxproj/filters/cmake güncel).
   - Bozuksa: `PlayerBalloonInput.cpp bulunamadı` → vcxproj eski; `queuePlayerBalloonInput` tanımsız → namespace (`Paint::`).
1. **`game.modules` (Studio ve Player, balon projesiyle):** `paint` kaydının `phases` listesinde
   `session_command`, `operator_command`, `operator_status`, `constrain_player_anchor`, `reset_player_anchors`;
   `operator_prefix = "hidden"`, `operator_status_key = "hidden_objects"`.
   - Bozuksa: `installOperatorHooks` çağrılmıyor (`PaintGameModule.cpp` kayıt sonu).
2. **`scripts/test/rt_hidden_game_objects_ipc.py`** (yerel betik): `player.operator game.hidden.status` sayısı ve
   operatör `status.hidden_objects.count` eşit.
   - Bozuksa: `game.hidden.*` "Unknown operator operation" → önek yönlendirmesi; `hidden_objects` alanı yok → `operator_status`.
3. **`scripts/test/rt_player_operator_ipc.py`** — iki projede: (a) balon odası: `game.start` demo yanıtı döner,
   autostart kapalı projede rastgele patlatma BAŞLAMAZ; (b) balonsuz proje (Minik Dünya / boş): `game.start`
   `mode: scene_viewer` ya da oturum yanıtı döner, hata DEĞİL.
   - Bozuksa (a): `session_command` `handled` vermiyor; (b) hata dönüyorsa modül hazırlanmamış demoyu sahiplenmiş.
4. **Player'da balon girdisi (elle, 1 dk):** fareyle balon tut/taşı/bırak, F8 boyayı temizler, F9 odayı sıfırlar.
   - Bozuksa: `route_input/flush_input` hâlâ bağlı mı (`PaintPlayerInput.cpp`); taşıma sonrası yalnız namespace değişti.
5. **`scripts/test/rt_player_wet_paint_room_ipc.py`** (iki kopya güncel): rapordaki `runtime_publishes` > 0.
   - Bozuksa `None`: viewer status'ta `module_publishes` yok → eski exe.
6. **★ SİNSİ — beden/kart çapası gizli engellerde.** Gizli-nesne sahnesinde `blocks_player` açık bir nesnenin
   içine düşen bir beden pozu gönder (`body.set` / algı köprüsü) ve `body` status'unda pelvis'in kutunun DIŞINA
   kaydığını gör; video kart / derinlik kartı da engelin içine girmemeli.
   - Bozuksa: hiçbir hata olmaz, çocuk/kart engelin içinden geçer — **makul görünür, kimse bug diye raporlamaz.**
     `Game::constrainPlayerAnchor` hiçbir modülü çağırmıyorsa `paint` modülü bu projede etkin değil
     (`game.modules` → `enabled`) ya da kanca kayıtlı değil. Not: bu kanca, operatör kancalarından farklı olarak
     **yalnız etkin modüllerde** çalışır (gizli nesne tasarımı `paint`'i otomatik etkinleştirir).
7. **Oturum metrik hedefi (adım 6), Studio boş sahne:** `game.session` `configure {"duration_seconds": 30,
   "goal": {"metric": "coverage", "at_least": 0.001}}` → `start` → `paint.wet_dab` → durum `finale`'ye 5 s içinde geçer,
   `events["goal.reached"] == 1`, `metrics.coverage > 0`, `goal_reached: true`. Tek komut:
   `tools/perception_bridge/ipc_contract_probe.py` (güncellendi). `coverage_goal` gönderilirse
   `unknown_session_config_field` hatası BEKLENİR.
   - Bozuksa: `goal.reached` sayılmıyor ama finale geliyor → olay kayıt listesinde değil (`GameModule.cpp` core olayları);
     hiç finale yok → `metrics` boş (paint modülü etkin değil ya da `sample_metrics` 0,5 s'de bir).
8. **★ SİNSİ — hedefsiz oturum artık erken BİTMEZ.** Eskiden her oturum varsayılan `coverage_goal 0,65` taşıyordu:
   `paint` modülü `coverage` raporladığı her projede oyun %65 boyamada süre dolmadan finale'ye geçerdi. Artık `goal`
   verilmezse yalnız süre. (Taranan kayıtlı projelerin hiçbirinde boyama + `game_session` birlikte yoktu; kiosk oturumu
   IPC ile kuruluyorsa `goal`'u oraya ekleyin.)
   Boyama odası kiosk oturumu erken bitişe dayanıyorsa projede `goal` açıkça yazılmalı (Studio Game Design →
   Game session → "End on metric goal").
   - Bozuksa: hata yok, oyun sadece daha uzun sürer — kimse bug diye raporlamaz.
9. **(İsteğe bağlı) modülsüz derleme:** `scripts/package_player.ps1` açık paket ya da
   `RT_HAS_BALLOON_GAME_MODULE=0` ile Player: `PlayerOperator`, `BodyPoseRuntime`, kartlar artık hiç `Paint/`
   balon başlığı içermiyor; derlenmeli ve `game.start` çekirdek oturuma düşmeli.

### Derleme/kabul bekleyen oyun motoru + Player partileri (2026-12-06 dökümü)

Kaynak: `AJAN_KOORDINASYON.md` §3 ve notların durum satırları. "Sonraki not PASS diyor" olanlar kapalı sayıldı.
**Açık (sonraki kayıt yok):**
- 4 sütun canlı oyun paketi (sparse MAC push const, `density_relaxation_s`, `liquid_stride<=4`) — AJAN:916.
- Play SIGABRT düzeltmesi (`BalloonBodyProxy.h`, `state.config` null) — AJAN:964.
- 3B hediye paketi `BalloonGiftBox` + Studio playtest taşıma — AJAN:958; Studio playtest girdi yönlendirmesi — AJAN:960.
- `enabled_modules` addon sistemi + Rules v1/v2 UI temizliği — AJAN:962 (kapsamı belirsiz bir 6/6 PASS var).
- Beden vekili tur 2 + kamera eşleme — bu dosyada aşağıda; `PLAYER_BODY_PROXY.md:3` "C++ derlenmedi".
- Park yaşamı/kuş/kapı, çiçek BLAS refit, ambiyans, kelebek sınırı (2026-12-05/06, Antigravity/Codex) — AJAN:835–887.
- Android yayın/cihaz kabulü, `hud_insets` köprüsü — AJAN:947–956.
- Faz 3 son kaynak partisi (blueprint abort düzeltmesi artımlı Studio bekliyor) — NEXT eski bölüm, ROADMAP:55.
**Durum metni çelişkili (doğrula, sonra notu düzelt):** OYUNDA G0–G2 gövde başlıkları "derlenmedi" (AJAN:919 toplu
PASS, madde kanıtı yok); `GAME_RUNTIME_ROADMAP.md:56` "Faz 4 başladı" ama AJAN:1000 "Faz 4 kapandı";
Tech Plan Faz 1.1 "canlı PASS" ama 2026-11-30 denetimi çürüttü (kapanış partileri sonra PASS).


## ★ Player / playtest sıvı splat görünümü (Claude, 2026-12-02)

**Sonuç:** madde 1–2 ✔ CANLI (kullanıcı: RayFusion + tam RT akış doğrulandı). 3+5 ✔ kullanıcı: balon sahnesi,
parçacıklar iki kez çizilmedi. Bütçe sınırı ✔ canlı (500k → %1 pay → 495k'da durur, 60 s sabit).
Skin regresyonu ✔ canlı (`E:\rt_k\skin_animation.rtp`, 2 mixamo karakter, 68 kemik, Player continuous, 6 sn pencere):
raster 56 Hz / advance 0,76 ms; tam RT 58 Hz / advance 1,24 ms / render 0,07 ms, ~58 RT karesi/sn, animasyon
~58 güncelleme/sn — vsync'e (≈17,2 ms) bağlı, RT'de takılma yok.
**A/B ✔ (pacing_hz=0, continuous, aynı sahne, 2×8 sn RT):** ESKİ `dist` exe RT 85,8/85,9 Hz, advance 11,21/11,18 ms;
YENİ `x64/Release` exe RT 84,4/84,5 Hz, advance 11,08/11,16 ms → advance aynı. Hz farkı (~%1,7) sunum maliyeti:
eski pencere sunmuyordu (present 0,0 ms), yeni öndeydi (present ~0,4 ms). Raster 887 vs 812 Hz, aynı sebep.
Not (önceden var, bu partiyle ilgisiz): skinned sahnede tam RT'de advance ~11 ms/kare — `updateSceneGeometry`
hızlı yolundaki `drainInFlightTraces` + skinning; büyük kısmı GPU izini beklemek olabilir, ölçülmedi.
Açık: 4 (splat sahnesinde maliyet ölçümü).

**Ne değişti:** Player `syncDomainFluidParticleInstances` + `syncFluidFoamRenderInstances`'ı hiç çağırmıyordu
(Studio bunları UI döngüsünde `syncParticleRenderInstances` içinden çalıştırıyor). Splat (Particles) modundaki
sıvı/Matter domain'i tam maliyetle simüle ediliyor ama instance grubu hiç oluşmuyordu → raster'da da RT'de de görüntü
yok; GPU küre vekili de grup kimliğine bağlı olduğu için onu da atlıyordu. Studio playtest'i aynı yere düşüyordu
(`syncParticleRenderInstances(false)` sıvı köprülerine ulaşmadan dönüyor). Dosyalar: `Core/RuntimeSceneViewer.cpp`
(`advance` içinde sim adımından hemen sonra), `UI/scene_ui.cpp` (playtest dalı). Derleme: Studio + Player artımlı, shader yok.

Canlı bulgu (eski Player, `E:\rt_k\cikolata.rtp`): Matter domain 188 000 parçacık, `render_mode=particles`,
`particle_draws=0`, `vdb_volumes=0`, ilerletme ~200 ms/kare (≈5 FPS) — maliyet var, görüntü yok.

1. **Player'da çikolata görünüyor (Material/RayFusion).** `cikolata.rtp`'yi aç: akış küre/splat olarak görünür ve akar.
   *Görünmüyorsa:* Player logunda `Created group '[FluidDomParticles] … D0'` var mı bak. Yoksa köprü erken dönüyor
   (`g_viewport_rebuild_in_progress` takılı olabilir); varsa sorun raster yeniden kurulumunda.
2. **Rendered (RT) katmanında da görünüyor VE AKIYOR.** `viewport.set_presentation_tier` ile RT'ye geç. *Görünmüyorsa:*
   grup `rendered_rt_excluded=true` (görünüm planı splat demiyor) ya da RT geometri yeniden kurulumu tetiklenmedi.
   ★ **Tur 2 (2026-12-02):** ilk düzeltmeden sonra RayFusion akışı çizdi, ama tam RT'de görüntü ilk kurulumda DONDU
   (canlı: saat 594→603 tik ilerliyor, `raster_rebuilds` sabit). Sebep: Player RT hareketinde yalnız
   `updateSceneGeometry` çağırıyordu; onun hızlı yolu TLAS'ı önbellekteki listeden yeniler, prosedürel küre bulutunu ve
   InstanceManager gruplarını okumaz. `updateInstanceTransforms` çağırmak ÇÖZÜM DEĞİL (waitIdle + eşleme yeniden kurulumu;
   skin animasyonlarında bu yüzden kaçınılmıştı). Bunun yerine `VulkanBackend.cpp::updateSceneGeometry` hızlı yoluna,
   iz zaten boşaltıldıktan sonra yalnız `updateProceduralSphereCloud` eklendi (bulut yoksa maliyet sıfır; kapasite
   taşarsa `m_topology_dirty` → bir sonraki çağrıda tam kurulum). Player artık yalnız `updateSceneGeometry` çağırıyor.
   *Hâlâ donuyorsa:* küre bulutu hiç kurulmamış olabilir (`m_foamSphereBlasIndex` yok — splat ilk RT kurulumunda boştu;
   bu yol bulutu SIFIRDAN kurmaz, ancak tam kurulum kurar) ya da `shouldUseProceduralSpherePath` kapalı ve splat üçgen
   mesh örneği olarak çiziliyor (mesh splat/köpük örnekleri bu hızlı yolda HÂLÂ tazelenmiyor — bilinen sınır).
   ★ Sinsi: Studio Rendered + skin animasyonu + splat sıvı birlikteyse bulut karede iki kez güncellenir
   (`updateSceneGeometry` + `updateInstanceTransforms`); doğru ama gereksiz maliyet.
   Kullanıcı belirtisi (eski binary): RT görüntüsü donuk; pencereden çıkıp geri gelince birikmiş çikolata görünüyor.
   Açıklama: odak dışında Player render ETMEZ ama sim ilerler; havuz büyüyünce yapısal değişiklik → bir sonraki
   render'da tam RT kurulumu → güncel konumlar bir kez görünür. Düzeltme sonrası odakta da sürekli akmalı.
   **Skin regresyonu:** splat'sız skinned sahnede Studio Rendered ve Player RT kare süresi değişmemeli.
3. **Studio'da playtest başlat/durdur:** splat domain'i playtest sırasında kaybolmamalı. Boya damlaları (parçacık sistemi)
   **ikinci kez** çizilmemeli — 4×62k havuz meselesi yalnız parçacık sistemlerindeydi ve o çöküş korunuyor.
4. **Maliyet:** `player.display` → `advance_ms_avg` önceki ~200 ms'den belirgin artmamalı; `perf.list` içinde
   `player.advance.fluid_splat_instances`'a bak. 188k parçacıkta CPU köprüsü birkaç ms ise normal (Studio da aynısını ödüyor).
   ★ **Sinsi durum:** akış görünür ama her karede donup takılır → yapısal değişiklik her karede tam raster yeniden kurulum
   yapıyordur (`raster_rebuilds` sayacı kare sayısıyla birlikte artıyorsa bu). Normalde yalnız `raster_refits`/transform yolu artmalı.
5. **Boyama Odası regresyonu:** balon sahnesi eskisi gibi açılır, damlalar ve ıslak boya değişmez, FPS düşmez.

SurfaceSDF ve sis görünümleri ayrı yoldan (saatteki `syncSimulationRenderVolumes` → hacim tablosu) yayınlanıyor;
bu partide değişmedi, ayrıca canlı doğrulanmadı.

## ★ Gerçek kurulum testi — kamera eşleme + beden vekili (Claude, 2026-12-01 gece)

**Kim için:** sahada (AVM / hedef salon) kurulumu yapan ve test eden kişi. Sırayla yapın; her madde bir öncekinin
sonucuna güvenir. Derleme: Studio + Player artımlı (shader değişikliği yok). Notlar:
`docs/dev/PLAYER_CAMERA_MATCH.md`, `docs/dev/PLAYER_BODY_PROXY.md`.

**A. Kurulum (derlemeden önce de yapılabilir)**
1. Kamera 1,2–2,0 m yükseklikte, aşağı eğik, düz (yana yatık değil), sabit. Oyun alanının tamamı ve **ayaklar ön kenarda
   bile** görüntüde. *Yanlışsa:* ayaklar kesilince takip kalçadan tahmin eder, derinlik zıplar.
2. Zeminde metreyle ölçülmüş, köşeleri bantlı bir dikdörtgen; panelde **gerçek ölçüsü** girilir. Dikdörtgen görüntü
   yüksekliğinin **en az %30'unu** (tercihen üçte birinden fazlasını) kaplamalı.
3. Panel → Kamera → "Kamera kurulum rehberi"ni açıp okuyun; köşeleri işaretleyin, ızgara zemine oturana kadar sürükleyin, kaydedin.

**B. Kalibrasyon kontrolü (panel, kaydettikten hemen sonra — derlenmiş yeni Player)**
4. "KALİBRASYON KONTROLÜ" bölümü görünür: tahmini kamera yüksekliği, aşağı bakış açısı, görüş açısı, derinlik hassasiyeti.
   - **Kamera yüksekliği gerçeğine ±15 cm yakın olmalı** (metreyle ölçün). *Uzaksa:* girilen ölçü ya da köşeler yanlış —
     kamera eşleme de yanlış olur. ★ En sinsi durum: uyarı çıkmaz ama yükseklik 20–40 cm yanlıştır (ör. dikdörtgen
     tam dik açılı değil); her şey "biraz kaymış" görünür ve kimse bunu kalibrasyona bağlamaz.
   - Derinlik hassasiyeti arkada **≤ 2–3 cm/piksel** olmalı. Değilse arka kenarı görüntüde yukarı taşıyın.
   - Uyarı satırı varsa önce onu düzeltin. Görüş açısı uyarısında lens açısını girin (telefon ~45–55°, web kamerası 40–50°).
5. Geliştirici notu: aynı hesap çevrimdışı `python scripts/test/check_floor_camera_pose.py <kalibrasyon.json>`.

**C. Kamera eşleme**
6. "Sahne kamerası = gerçek kamera" açık, takibi başlatın: oyun görüntüsü gerçek kameranın açısından görünür; kartın ayakları
   zemine oturur, kart boyu balonlara göre doğru. Takibi durdurun → oyunun kendi kamerası geri gelir.
   *Bozuksa:* görüntü hiç değişmiyorsa panelde kırmızı "uygulanmadı" satırını okuyun (`player.operator status →
   camera_match.error`); kamera ters/yanlış yöne bakıyorsa köşe adları (ön = kameraya yakın kenar) yanlış.
7. Ayna modu açıkken de 6 tekrar: sağa adım ekranda sağa, kart zemine oturuyor.
8. Oyun değiştirip geri dönün, takip durdurup başlatın: kamera her seferinde doğru yere gelir, oyunlar birbirinin
   kamerasını almaz.

**D. Oyun (beden vekili)**
9. Kimlik sabit: 10 s durun → `input.body_poses` kişi id'si değişmez.
10. Kart balonların arasında: önündeki balon kartı örter, arkadakini kart örter.
11. Açık el hareketsiz balonun içinde 20 s: patlamaz. Hızlı vuruş (Dokun ve patlat modu): patlar. Yavaş itme: balon kayar,
    yerine yavaşça döner. Ayarlar panelde "Patlatma hızı" (1,8 m/s).
12. Tut ve taşı modunda iki elle tutup sürükleme çalışır; elleri açınca bırakır.
13. Zeminde kişinin gölgesi; kart ortamın ışığını alır (karanlık köşede koyu, kırmızı balonların yanında hafif kırmızı).
    Güç: "Kamera kartına sahne ışığı" (0 = ham görüntü). Prob alanı kapalıysa kart değişmez (hata değil).
14. Panel Türkçe seçiliyken bütün yeni alanlar Türkçe.

**Rapor için:** `player.operator status` (`camera_match`, `calibration_summary`, `camera.outside/rejected`),
`paint.wet_demo status` (`body_proxy`: `pops`, `unsteady_skips`, `reach_skips`, `physics.restarts`; `body_interaction.grabs`),
`input.body_proxies` (`steady`, `jumps`).

## ★ Beden vekili TUR 2 (Claude, 2026-12-01 akşam) — ilk canlı denemeden sonra, DERLENMEDİ

İlk canlı deneme (iVCam telefon kamerası, Player 19:52 derlemesi): gölge VAR, gövde balonları itiyor, aşırı sıçrama yok.
Ama: (a) açık, hareketsiz el balonu patlattı, (b) iki elle tutuş HİÇ olmadı, (c) kart hiç balon arkasına girmedi,
(d) yeni panel alanları Türkçe seçiliyken İngilizce. Canlı IPC ölçümü kökleri gösterdi:
- **Kişi kimliği ~0,3 s'de bir yenileniyordu** (5 s'de 307→315): takipçi pelvisin 0,9 m'lik tek kare sıçramasını 9 m/s hız sanıp
  tahmini kapıdan dışarı atıyordu. Her yeni kimlikte tutuş zamanlayıcısı ve vekil sıfırlandı → `grabs 0`.
- Hareketsiz bilek: yanal σ 30 cm, derinlik σ 58 cm, 0,1 s'de ~8,5 cm; vekil ön kol hızı medyan 0,8, tepe 4 m/s; `capped_steps` 12 s'de 774.
  14 patlamanın hepsi vekil ön koldan (`taps 0`).
- Operatör kamerası köprüyü `synthetic_depth`'siz başlatıyordu → Player 2D EKRAN kartını her şeyin üstüne çiziyordu
  (derinlikli kart yalnız komut satırındaydı). Derinlik verisi doğruydu (pelvis z −2,0…−2,6, balonlar −1,0…−3,5).

Düzeltmeler: `tracking.py` (hız yumuşatma + 2,5 m/s tavan, tek iz/tek kişi 2 m kapı; yeni birim testi), `operator_camera.py`
(`synthetic_depth=0.0` → derinlik testli düz kart). **Bu ikisi Python: derleme gerekmez, `dist/RayTrophiPlayer/perception/bridge`'e de kondu;
panelden kamerayı kapat-aç yeter.** C++: pelvis tek örnekte > `jump_reset_m` (0,5 m) sıçrarsa vekil yeni yerde yeniden doğar
(sensör kemikler de "sakinleşir" — önceden sensör ön kol balonun içinde doğup 4 m/s'lik sahte vuruşla patlatıyordu);
patlatma = temas hızı ≥ eşik **ve** elin kendi süzülmüş uç hızı ≥ eşik **ve** kişi oturmuş **ve** o balon bu kişinin tutmaya
uzandığı balon değil; varsayılan `body_pop_speed` 1,2 → **1,8**; süzgeç varsayılanları 0,04/0,12 → 0,06/0,20.
Çeviri: 13 anahtar `assets/i18n/{en,tr}.json` (repo + dist) — Player yeniden açılınca görünür.

Kontroller (sırayla):
1. **Kimlik sürekliliği (derlemesiz, şimdi):** kamerayı yeniden başlat, 10 s dur → `input.body_poses` kişi kimliği SABİT.
   *Bozuksa:* köprü eski kopyadan çalışıyor (Player `dist/.../perception/bridge` okuyor).
2. **Kart derinliği (derlemesiz):** önündeki balon kartı örter, arkadaki balonu kart örter. *Bozuksa:* 2D kart hâlâ çiziliyor
   (`player.display video_card` true ama köprü depth haritasına yazmıyor → köprü yeniden başlamadı).
3. **Türkçe panel:** Beden kontrolü altında "Patlatma hızı / Neyle patlar / Eller balonu iter", Balon fiziği altında
   "Balonlar ara sıra düşsün".
4. (derleme sonrası) Hareketsiz açık el 20 s balonun içinde: patlamaz; `paint.wet_demo status → body_proxy.unsteady_skips`
   / `reach_skips` sayaçları gürültünün yutulduğunu gösterir. ★ Sinsi olan: hiç patlamıyorsa (hızlı vuruş da) eşik
   çok yüksek ya da `steady` hiç true olmuyor — `input.body_proxies` → `steady`, `jumps`.
5. (derleme sonrası) Tut ve taşı modunda iki elle tutuş: `body_interaction.grabs` artar, balon sürüklenir.
6. Ardından aşağıdaki ilk turun 1–9. maddeleri (kabul betiği dahil).

## ★ Beden vekili V1–V3 (Claude, 2026-12-01) — yazıldı, `/Zs` 16 dosya Studio+Player PASS, audit OK, DERLENMEDİ

Not: `docs/dev/PLAYER_BODY_PROXY.md`. **Studio + Player ARTIMLI** derleme (3 yeni `.cpp`, vcxproj'lar ve
`player_sources.cmake` üretildi). Shader'lar (`material_preview_frag`, `material_preview_covered`,
`player_depth_card`) **zaten derlendi**, `source/shaders` + `x64/Release/shaders` + `shaders_vk11`.
Eski exe + yeni shader güvenli (gölge `sceneFlags` bit7'ye bağlı, kart tonu 0 = tonsuz) — ama kabul yeni exe ister.
Testler BOŞ/atılabilir sahnede (balon demosu hazır, mesh balonlu): betik demo config'ini değiştirip geri yükler.

1. **IPC yüzeyi (saniyeler).** `input.body_proxy_config {}` → 7 alanlı config; `input.body_proxies` → `persons: []`;
   `paint.wet_demo body_proxy {}` → `physics`, `pops`, `pushes`… alanları.
   *Bozuksa:* "unknown method" = eski exe ya da dispatch kaydı eksik; "capability" hatası = `RtIpcSecurity`/Player politikası.
2. **Beden kontrolü açılınca Jolt kuruluyor.** `jolt_motion:false` hazırlanmış demoda `paint.wet_demo body {enabled:true}` →
   status `jolt_motion.enabled = true`, `body_proxy.physics.enabled = true`; kapatınca ikisi de false (jolt_motion istenmediyse).
   *Bozuksa:* `syncBodyControlMotion` çağrılmıyor; balonlar betik animasyonunda kalır, vekil hiçbir şeye değmez.
3. **Süzülme görünümü (gözle, 30 s).** Kimse yokken Jolt balonları yerinde asılı, `float_amplitude` kadar yavaşça iner-kalkar;
   periyodik "bırakıp düşme" YOK. `jolt_drop_cycle:true` → eski düşüş geri gelir.
   *Bozuksa:* bob yok = `setMotionStyle` uygulanmıyor (configure/prepare yolu); balonlar tavana kaçıyorsa bob hızı işareti.
4. **Kabul betiği:** `python scripts/test/rt_body_proxy_ipc.py --run` (Player: `--player`). 6 madde PASS.
   - #1 şekil: 10 kemik, kafa ucu ≤1 cm, boy ≈1,24 m.
   - ★ **#2 en sinsi:** duran (gürültülü) çocuğun yanındaki balon **< 2 cm** oynar. Geçmezse balonlar çocuğun yanında
     hafifçe kayar/titrer — "rüzgâr" sanılır, kimse bug diye raporlamaz. Bakılacak: derinlik süzgeci, `max_speed_m_s`,
     sensör→katı geçişi (`settled`).
   - #3 yürüyerek itme > 0,3 m, patlamaz. *Bozuksa* temas yok: kapsül yaratılmıyor (`physics.bodies` 0) ya da sensör kalmış.
   - #4 hızlı (2,5 m/s) ön kol patlatır, yavaş (0,6) patlatmaz. *Bozuksa:* `closing_speed` işareti/birimi; `last_pop_bone`
     ön kol değilse kemik maskesi yanlış.
   - #5 1 m bilek sıçraması `capped_steps` artırır, patlatmaz. *Bozuksa:* ışınlanma yolu (setBodyTransform) hâlâ kullanılıyor.
   - #6 balonun içinde yeniden beliren kişi balonu fırlatmaz/patlatmaz (`settled` artar).
5. **Taşıma regresyonu:** `python scripts/test/rt_balloon_body_ipc.py --run --exercise-disposable` hâlâ PASS
   (carry modunda eller sensör → iki elli tutuş oluşur). *Bozuksa:* `hand_contact` auto taşıma modunda katı kalmış;
   eller balonu 0,12 s dolmadan itip kaçırıyor.
6. **Gölge (gözle, Player RayFusion).** Sahte kişi (betiğin #2 pozu, `hold`) sahnede dururken zeminde kapsül gölgesi görünür,
   kişi yürüyünce gölge onu izler; poz temizlenince gölge kalkar. RT Shadow açık ve kapalı (atlas) ikisinde de.
   Android/vk11'de de görünmeli. *Bozuksa:* hiç gölge yok = `sceneFlags` bit7 yazılmıyor ya da `recordBodyCapsuleShadows`
   HDR geçişi dışında; kare kare titreşen/çizgili gölge = SSBO yazımı ile okuma arası bariyer.
   ★ Sessiz başarısızlık: gölge **yalnız doğrudan ışığı** keser — güneşsiz, yalnız ortam ışıklı sahnede gölge görmemek beklenen.
7. **Kare maliyeti.** Gölgeli ve gölgesiz (poz yok) `perf` farkı küçük olmalı (64 kapsül sınırı, ışık başına).
   Android tablette ayrıca ölç. *Bozuksa:* kapsül döngüsü her ışıkta tam koşuyor — kişi başı sınırlayıcı küre eklenmeli.
8. **Kart tonu (gözle, prob alanı açık).** Kırmızı balonların yanında kart hafifçe kırmızıya döner, 0,5 s'de yumuşak;
   `input.body_proxy_config {card_ambient_tint:0}` → tonsuz. Prob alanı kapalıyken kart değişmez (hata değil).
   *Bozuksa:* kart kararıyor/siyah = itme şeridi okunuşu (ton − 1 kodlaması) ters.
9. **Panel.** Player operatör paneli → Body controls altında Pop speed / What pops / Hands push balloons; Balloon physics
   altında "Balloons sometimes drop". Değiştirince demo yeniden hazırlanmaz (balonlar yerinde kalır).
   Studio Game Design'da aynı dört alan; tasarım kaydet/aç sonrası korunur.
   *Bozuksa:* kaydetme sonrası alanlar varsayılana dönüyorsa `draftConfig` onları taşımıyor.

## ★ Parti 3 canlı tur (Claude, 2026-11-30 gece — Studio 20:14 / Player 20:10 TAM derleme)

Regresyon (Studio): physics_runtime, playtest_restore, rules_v2_hud, design_undo, game_flow, observe, systems_bridge **hepsi PASS**.
Player (audio_acceptance/Macera projeleriyle): observe, flow (+ projesiz kütüphane ekranından gerçek `scene.load`), bridge, rules_v2_hud **PASS**.
`msf.ignite` **PASS** (MSF'siz sahnede açık hata; Oak küp 293 → 1158 K; süresi dolan field silinir). Şimşek: argüman/kapalı hataları PASS,
tetikleme OK dönüyor ama **flaş görünmüyordu** → aşağıda B.

**✔ Player 20:55 derlemesi:** A CANLI PASS — `rt_player_character_planet_ipc.py` (audio_acceptance/Minik_Dunya.rtp, radyal):
configure canlıya ulaştı, gezegende 2,04 m yürüdü, yarıçap 7,009 → 6,975 m (yüzeyde), zıplama tepe 0,98 m, iniş on_ground.
Player regresyonları (observe, flow — yürüyüş dahil —, bridge, rules_v2_hud, virtual_input) PASS.
**Studio henüz yeniden derlenmedi (exe 20:14):** B (şimşek) ve C (`timeline.set_range`) Studio tarafında bekliyor →
`python scripts/test/rt_world_oneshot_ipc.py`.
**✔ Yapıldı (2026-11-30 gece, derlenmedi, `/Zs` PASS):** `kinematic_snap` yolu ve `movement` alanı SİLİNDİ — kontrolcü her zaman
Jolt karakteri. JSON'da `movement` gelirse açık hata ("movement was removed…"); `local_assets` altında bu anahtarı taşıyan proje yok.
`ground_snap` kaldı (= stick_to_floor). Status'ta `movement` yok, `on_ground`/`velocity` hep dolu.
**✔ 2026-11-30 21:2x canlı (Studio 21:13):** `rt_world_oneshot_ipc.py` **9/9 PASS** (şimşek bulut saati donukken görünür, `timeline.set_range`).
Düz sahne karakter testi **6/6 PASS** — yerleşme, yürüme 1,37 m/s, zıplama +0,99 m, duvar boyu kayma kayıpsız (1,16 m), 0,3 m basamak, kenardan düşme —
audio_acceptance karakteriyle (radyal ayar test süresince kaldırılıyor). ⚠ Studio 21:13 ikilisi `PlayerThirdPersonController.obj`'yi 21:00:57'de,
yani silme bitmeden (21:02) derlemiş: çalışan Studio hâlâ iki modlu; test `movement:"character"` ile karakter yolunu koştu (silmeden sonra kalan yol).
**✔ Eski hareket yolu kaldırıldıktan sonra canlı kabul (2026-11-30).** İki test de `movement` anahtarı verilmeden
`audio_acceptance/Minik_Dunya.rtp` ile çalıştırıldı.

- **Studio Release x64 21:46 — 6/6 PASS** (`rt_player_character_movement_ipc.py`). İki ilgili `.obj` 21:43'te yeniden derlendi.
  Başlangıçta yere yerleşme, ileri yürüyüş (1,37 m), zıplama (+0,99 m) ve iniş, duvar boyunca kayma,
  0,30 m basamağa çıkma ve kenardan düşme geçti. Test geçici düz zemin kurdu. Sonunda Studio boş sahneye döndü.
- **Player Release x64 21:32 — 5/5 PASS** (`rt_player_character_planet_ipc.py`). Kontrolcü ayarı canlıya uygulandı.
  Karakter 2,04 m yürüdü, yüzeyde kaldı (yarıçap 7,009 → 6,975 m), 0,994 m sıçradı ve yere indi.
  Kabul sahnesi Player'da açık kaldı.

Kabul projesi kaydedilmedi.

Test düzeltmeleri: Studio odak dışındayken sanal girdi yoksa kontrolcüyü askıya alıyor → bekleme sırasında sıfır hareket enjekte; çapraz girdi normalize
(duvar eşiği 0,6 m); kenar yürüyüşü ölçülen hızdan.
Regresyon: `rt_player_character_planet_ipc.py`, `rt_game_virtual_input_ipc.py --player`, `rt_game_flow_ipc.py --player`.

**Artımlı derleme bekleyen (yalnız .cpp + `RtApi.h`'ye bir satır):**
- **A. `controller.configure` Player'da canlıya hiç ulaşmıyordu** — yalnız authored belgeye yazıyor, canlı kontrolcü proje açılışında
  hazırlanıyor; proje yeniden açılınca da dosyadan sıfırlanıyor. Artık Player'da kontrolcü hazırsa hemen yeniden uygulanır
  (oyuncu spawn'a döner), yanıt `applied` alanıyla nerede uygulandığını söyler (Studio: Playtest başlangıcında).
  Doğrula: Player'da `audio_acceptance/Minik_Dunya.rtp` açıkken `python scripts/test/rt_player_character_planet_ipc.py`
  → Canlı uygulama, yürüyüş, yüzeyde kalma (yarıçap sapması < 0,15 m), zıplama ve iniş yukarıdaki 21:32 derlemesinde doğrulandı.
- **B. Zorlanan şimşek bulut saati dururken görünmüyordu** (`CloudLightningParams.h`: pozlama penceresi `[age-shutter, age]`, age=0 → pulse 0).
  Zorlanan vuruşta örnek yaşları 0'a kırpılıyor. Saat donukken yalnız öncü (leader) fazı görünür; tam flaş için timeline oynamalı.
- **C. `timeline.set_frame` aralık dışını sessizce uca kırpıyordu** (yeni projede 250 kare = 10,4 s bulut saati). Artık açık hata;
  yeni IPC/Python **`timeline.set_range {start_frame, end_frame}`** (authored aralık). Doğrula: `python scripts/test/rt_world_oneshot_ipc.py` ALL PASS.

Ayrıca bulundu (önceden var, dokunulmadı): `world.set_clouds storms.enabled=true`, `storms.derive_from_climate=true` iken **sessizce yok sayılıyor**
(çağrı OK, alan false kalıyor) — iklim sahipliği belirtilmeli ya da çağrı hata vermeli. `render.set_settings` bilinmeyen anahtarları sessizce yok sayıyor.
Not: `adventure/Minik_Dunya_Macera.rtp` (28 Kasım) hiç `game_design` taşımıyor — kontrolcülü kopyalar `adventure/*_acceptance/Minik_Dunya.rtp`.

## Parti 3 (Claude, 2026-11-30 gece) — yazıldı, `/Zs` Studio+Player PASS, audit OK, DERLENMEDİ

**⚠ TAM derleme.** Header/struct değişti: `RtApi.h` (`msfIgnite`), `JoltWorld.h` (karakter API), `PlayerThirdPersonController.h`
(config alanları: `movement`, `jump_speed`, `gravity`, `max_slope_deg`, `step_height` — yaygın struct), `LightningStrike.h`,
`CloudLightningParams.h` (yalnız satır içi mantık; GPU struct düzeni aynı).

Kapsam: (a) `entity.move` `position` ve **Mover** artık DÜNYA konumu (final = current × base; eskiden base ötelemesi olan nesne
kayık giderdi); (b) Studio Playtest 60 Hz tempo (Player varsayılanı; eskiden odakta sınırsız ~1,8 kHz); (c) `JPH::CharacterVirtual`
hareket yolu — **geçici bayrak** `controller.movement: "character"` (varsayılan `kinematic_snap` değişmedi): yerçekimi, zıplama,
duvarda kayma, basamak (0,4 m), eğim sınırı, kenardan düşme, hareketli zemin hızı; `game.input_inject action:"jump"`;
(d) `msf.ignite` (geçici Thermal field, yarıçap içinde) + IPC/Python/kural aksiyonu; (e) `world.trigger_lightning` (tek vuruş,
`rate_per_minute=0` iken de) + kural aksiyonu `weather.trigger_lightning`.

15. **Mover/entity.move dünya konumu.** `python scripts/test/rt_playtest_restore_ipc.py` PASS kalmalı (delta kipi). Ek elle:
    ötelemesi olan içe aktarılmış bir nesneye `entity.move position:[0,1,0]` → `scene.get_world_transform` tam (0,1,0).
    ★ Sinsi: Mover'lı bir platform artık Paths overlay'indeki çizgiyle ÇAKIŞMALI; eskiden kayıksa bu düzeltmedir, regresyon değil.
16. **Studio Playtest temposu.** `game.trace` start → 2 s → read: kare sayısı ≈120 (60 Hz), `dt` ≈ 0,0167. Bozuksa: sayılar
    binlerdeyse tempo dalına girilmiyor (tier1/tier2 değil mi?).
17. **`python scripts/test/rt_player_character_movement_ipc.py`** — karakterli bir sahne gerekir (rigli karakter + klipler), yoksa SKIP.
    Yerleşme, ileri yürüme, zıplama (y artar sonra iner), duvar boyu kayma, 0,3 m basamağa çıkış, kenardan düşme.
    ★ Sinsi: karakter 2–5 cm havada ya da gömülü (CharacterVirtual padding 0,02 vs eski kSkin 0,025) — testler yakalamaz, gözle bak.
    **Minik Dünya (radyal/gezegen) bu yolda HİÇ denenmedi** — önce düz sahnede kabul, sonra gezegende `movement:"character"`.
18. **`python scripts/test/rt_world_oneshot_ipc.py`** — boş sahnede `msf.ignite` açık hata; matter domain + Oak küp ısınır (>100 K),
    süresi dolan field silinir; storm preset + rate 0 → `world.trigger_lightning` sonrası `world.cloud_stats` aktif şerit.
    Bilinen: zorlanan vuruş gök gürültüsü sesini sürmüyor; duraklatılmış timeline'da şimşek görünmez.

Kabul sonrası iş: `movement` varsayılanını `character` yap ve `kinematic_snap` yolunu SİL (kodda 2026-11-30 TODO).

## ★ Canlı tur sonucu (Claude, 2026-11-30 akşam — TAM derleme 14:49 Studio / 14:55 Player)

Studio (boş proje) ve Player (Minik_Dunya_Macera) üzerinde koşuldu:

| Test | Studio | Player |
|---|---|---|
| `game.modules` 12 aksiyon + 2 olay | PASS | — |
| `rt_physics_runtime_ipc.py` | 1 FAIL → düzeltildi (aşağıda), diğerleri PASS | — |
| `rt_observe_invariants_ipc.py` | PASS | PASS |
| `rt_playtest_restore_ipc.py` | **PASS 9/9** (test okuyucusu düzeltildi) | — |
| `rt_game_design_undo_ipc.py` | PASS | — |
| `rt_game_flow_ipc.py` | PASS (test düzeltildi) | PASS + **gerçek `scene.load`, persistent korundu** |
| `rt_game_studio_systems_bridge_ipc.py` | PASS | PASS |
| `rt_game_rules_v2_hud_ipc.py` | **FAIL** delayed_done → düzeltildi | PASS |

**✔ 2026-11-30 19:23 artımlı derleme sonrası (Studio): A ve B CANLI PASS** — `rt_physics_runtime_ipc` ALL PASSED (motor menteşeyi
döndürüyor), `rt_game_rules_v2_hud_ipc` ALL PASSED; restore/undo/flow/observe/bridge yeniden PASS. Rules/HUD testi yeni Stop anlamına
göre güncellendi: runtime toast'ları Stop'tan ÖNCE okunuyor, Stop sonrası Blackboard Play öncesi değere (10) dönüyor (Player'da 35).
Player bu derlemeyle yeniden denenmedi (önceki derlemede 4/4 + gerçek scene.load PASS; A/B Player'a da girer).

**Artımlı derleme bekleyen iki düzeltme (yalnız .cpp) — yukarıda kapandı:**
- **A. `GameRuntime.cpp` — iki saat karışıyordu.** Dış olaylar (`game.post_event`) ve beden temas olayları `Input::bodyPoses().seconds()`
  ile damgalanıyordu, Rules v2 `delay_ms` kuyruğu ise kare başına 0,25 s'ye kırpılan `runtime_clock_s` ile boşaltılıyor. Herhangi
  bir uzun karede (proje açma, Playtest başlangıcı) beden saati öne kaçıyor → gecikmeli aksiyon **sonsuza dek bekliyor**
  (`rules_v2 status` → `pending_delayed: 1`, kural tetiklenmiş). Artık olaylar oyun saatiyle damgalanıyor.
  Doğrula: `python scripts/test/rt_game_rules_v2_hud_ipc.py` (Studio) PASS.
- **B. `JoltWorld.cpp` — eklemle bağlı gövdeler birbiriyle çarpışmıyor** (Unity `enableCollision=false` varsayılanı; `OnContactValidate`).
  Ölçüm: tabana değen menteşe motorla 0,5 s'de 0,04 rad, dünyaya bağlı temassız menteşe 1,2 rad (sınır). Doğrula:
  `python scripts/test/rt_physics_runtime_ipc.py` PASS.

Test düzeltmeleri (ürün değil): physics testi motor açısını adımlarla **aynı batch'te** okuyor (kare döngüsü IPC `physics.step`'i geri
alıyor); restore testi `scene.get_world_transform` okuyor (`get_transform` yalnız authored `base`); trace testi tampon taşmasını
hata değil hesap tutarlılığı (`count + dropped == cursor`) olarak denetliyor.

Yeni gözlemler (açık): (1) `entity.move` `position` kipi `Transform::current` ötelemesini yazıyor; `base`'in ötelemesi varsa mutlak konum
VERMEZ (final = current × base) — `delta` doğru. (2) Studio Playtest boş sahnede bir koşuda ~1,8 kHz döndü (0,5 ms kare), sonraki koşuda
~23 Hz — kare sınırı yok mu, ölçülmeli (CPU yakar). (3) Görsel/panel maddeleri (5, 9, 14) ve yürüyen karakterli trace bu turda
denenmedi (karakter yok).

## Faz 1 kapanış partisi (Claude, 2026-11-30) — denetim: `GAME_ENGINE_V2_AUDIT_2026_11_30.md`

**⚠ TAM derleme (Studio + Player).** Yaygın struct düzeni değişti: `Game::Event` (+`other`), `RigidBodySystem`
(+`constraints_`, `eventSerial`), `ModuleHooks` (+`draw_runtime_overlay`), `TriggerVolumeComponent` (+`detect_bodies`).
Artımlı derleme eski `.obj` bırakır; ilk karede erişim ihlali görürsen kod hatası değil, budur.

Kapsam: Jolt eklemleri (fixed/hinge/slider/distance + motor), sensör giriş/çıkış, `overlapSphere`, gerçek `addImpulse`;
`physics.*` 8 IPC/Python metodu; `physics.impact` + sensör `zone.*` olayları; `TriggerVolume.detect_bodies`; 10 yeni kural
aksiyonu (`entity.spawn/despawn`, `anim.*`, `audio.signal`, `sim.*`, `weather.set_climate`, `physics.set_constraint_motor`);
`observe` 3 invariant + `observe.snapshot` + `agent.get_diagnostics`; eklemlerin `.rtp` kaydı + Rigid Body → **Joints** sekmesi;
Paint HUD çağrısı çekirdekten modül kancasına; Studio Playtest'te rüzgâr oyun saatiyle.

1. **Statik (derlemeden önce de geçer).** `python scripts/audit_ipc_capabilities.py` → `OK`.
   Bozuksa: dispatch ile descriptor/yetki aynası ayrışmış; `python scripts/gen_ipc_descriptors.py` sonra tekrar.
2. **Açılış + modül kaydı.** Boş sahne, `game.modules`: `game.core` aksiyonlarında `entity.spawn`, `entity.despawn`,
   `anim.set_param`, `anim.trigger`, `audio.signal`, `sim.emit_burst`, `sim.set_force_field`, `weather.set_climate`,
   `physics.set_constraint_motor`; olaylarda `physics.impact`; `paint` kancalarında Player'da `draw_runtime_overlay`.
   Bozuksa: `GameCoreActionsWorld.cpp` derlemeye girmemiş (vcxproj) — aksiyonlar kural doğrulamasında reddedilir.
3. **`python scripts/test/rt_physics_runtime_ipc.py`** (Studio, boş sahne). Hinge ekle/listele/motor/sil, impulse J ve 2J
   oranı, `set_velocity`, `raycast`, `overlap_sphere`, 12 hatalı girdi **hata döner, abort etmez**.
   Bozuksa: motor açısı değişmiyorsa eklem canlı kurulmamış (`list_constraints[].live=false` → gövde adı eşleşmiyor).
4. **`python scripts/test/rt_observe_invariants_ipc.py`** ve `--player`. `reachable_from_spawn` sonucunda
   `method: straight_line_ground_probe`; `light_luminance_ok` kare yoksa `not_measured` (ihlal değil).
   ★ Sinsi: `ok=true` ama `not_measured` içinde her şey var → hiçbir şey ölçülmemiş; `results`'a bak.
5. **Eklem kaydı (panel).** Bir kutu seç → Rigid Body → **Joints** → Add Joint → Hinge, diğer gövde World, limit ±45°.
   Kaydet, projeyi kapat-aç, `physics.list_constraints`. Eklem yerinde olmalı, limit derece/radyan çevrimi doğru (±0.785 rad).
   ★ Sinsi: açılışta eklem **sessizce yok** → log'da `[ProjectManager]` uyarısına bak (gövde adı yeniden adlandırılmış olabilir).
6. **★ Impulse anlamı değişti.** `physics.impulse` aksiyonu ve `physics.apply_impulse` artık gerçek impuls (Δv = J/m).
   Eskiden değer doğrudan hıza ekleniyordu. Minik Dünya / mevcut `game_design` kurallarında impulse kullanan varsa
   ağır cisimler artık **çok az** itilir. ★ Sinsi: "itme zayıf" bir ayar sorunu gibi görünür, bug olarak raporlanmaz;
   eski davranış için değeri kütleyle çarp.
7. **Playtest spawn/despawn geri yüklemesi.** Kural: bir olayda `entity.despawn` bir kutu; Playtest'te tetikle (kutu kaybolur,
   içinden geçilir), Stop → kutu geri görünür **ve çarpışır**. `entity.spawn` (Studio; prefab kütüphanesi) → Stop → yaratılan silinir.
   ★ Sinsi: Stop sonrası kutu görünür ama **collider yok** (rb.enabled geri dönmemiş) — oyuncu içinden geçer, hata yok.
   Not: `entity.move` / `entity.set_visible` / Mover hâlâ yazılan sahneyi kalıcı değiştiriyor (genel Playtest sahne geri
   yüklemesi YOK — ayrı iş, denetim notu §4).
8. **Fizik olayları → kurallar.** Kural `physics.impact` → `hud.toast`; bir kutuyu yere düşür → toast + `game.rules_v2` tetik
   sayacı artar. `TriggerVolume` (`detect_bodies: true`) olan bir plakaya kutu it → `on_enter_event` olayının `other`'ı kutunun adı.
   Bozuksa: olay her karede tekrar ediyorsa `eventSerial` kontrolü çalışmıyor; hiç gelmiyorsa contact capture açılmamış.
9. **Studio Playtest rüzgârı.** Foliage'lı bir sahnede timeline durdurulmuşken Playtest başlat → otlar sallanmalı (Player gibi).
   Bozuksa: sallanma yalnız timeline oynarken → `Main.cpp` rüzgâr koşulu render bloğuna girmiyor.
10. **Davranış değişikliği: dinamik sensörler artık kinematik gövdeleri görür** (`mCollideKinematicVsNonDynamic`). Hareketli
    platform taşıyan bir sahnede gereksiz `zone.enter` görürsen buradandır.

### Parti 2 (Claude, 2026-11-30 gece) — aynı TAM derlemeye dahil, yukarıdaki 1–10'dan SONRA

Kapsam: Playtest Stop = Play anındaki sahne (`Game/PlaytestSnapshot`), HUD/kural/bileşen/değişken düzenlemelerinde undo
(`GameDesignEditCommand`), `game.trace` (kare döngüsünde toplanan AI playtest izi), `scene.load` kuyruğu (Player gerçek yükleme,
Studio'da `deferred_in_studio`), oyun ilerleme kaydı `game.save_progress/load_progress/list_progress/delete_progress`
(+ kural aksiyonları `scene.load`, `game.save`, `game.load`), Rules v2 olay koşulunda `other`/`other_tag` + `$other`,
Joints paneli `physics.*` rtapi'sinden geçiyor, kural editöründe `target/other/other_tag` alanları.

11. **`python scripts/test/rt_playtest_restore_ipc.py --new-project`** (Studio). Kural `entity.move` + `set_visible` + `light.set` +
    `entity.despawn` → Playtest → olay → değişti → Stop → hepsi Play anındaki değerlerine döndü; status `snapshot.last_restore` sayıları.
    ★ Sinsi: Stop sonrası görünüm doğru ama **kaydet-aç** sonrası nesne kaymış → restore yalnız GPU tarafını yenilemiş, transform değil;
    `scene.object_info` ile transformu oku. Fizik gövdeleri `resetRuntime(true)` ile oluşturuldukları poza döner.
12. **`python scripts/test/rt_game_design_undo_ipc.py`** (Studio). HUD set_widget / rules_v2 configure / components authored.patch →
    undo → redo. `undo_description` "HUD: …" gibi etiket göstermeli. Playtest sırasında bileşen undo'su bilerek reddedilir (WARN).
13. **`python scripts/test/rt_game_flow_ipc.py`** ve `--player`. trace start → input_inject → read: kayıt > 0, oyuncu konumu değişti;
    save/list/load/delete progress roundtrip; geçersiz slot hata; Studio `scene.load` → `deferred_in_studio`. Player'da gerçek seviye
    geçişi: `--player --scene <ikinci.rtp>` → persistent değişken yükleme sonrası korunmuş olmalı.
    ★ Sinsi: yeni sahnenin `game_design.variables.persistent` varsayılanı canlı değeri ezerse ilerleme "sıfırlanır" ve oyun hatasız
    görünür — testteki persistent sayaç kontrolü bunu yakalar. Kayıtlar `SDL_GetPrefPath("RayTrophi", <proje>)/saves/`.
14. **Kural editörü:** Game Tools → Gameplay Rules → bir `zone.enter` koşulunda Target/Other/Other tag alanları görünür, Apply sonrası
    `game.rules_v2 status` JSON'unda yazılı. Joints panelinde DragFloat sürüklerken eklem her karede yeniden kurulmamalı (bırakınca uygulanır).

Yazılmadı (bilerek): `msf.ignite`, `weather.trigger_lightning` (tek vuruş servisi yok), `scene.load` (ortak "sonraki karede yükle"
kuyruğu yok), `JoltCharacterVirtual`, `game.bot_step`, Rules v2'de `other` koşulu, `TriggerVolume.detect_bodies` panelde JSON bileşen editöründen. Çok alt adımlı karede yalnız son fizik adımının olayları görülür.

---

## Codex — önceki parti başlığı

> **Durum:** CANLI — 2026-11-29: Faz 3 kabulü sonrası parti. Kapsam: blueprint abort düzeltmesi, akıllı FSR/SVGF (Player), raster FSR düşük render ölçeği, skinned AS frustum/ekran önceliği, WorldBlueprint YAML, basınç plakası çökme görseli ve yeni prefablar. Kod yazıldı, `/Zs` Studio ve Player bayraklarıyla PASS. **Derlenmedi, canlı çalıştırılmadı.** Önceki sürüm `NEXT_BUILD_CHECKS_2026_11_29_GAME_V2.md` (ARŞİV).

## Faz 5 — Game Design ve HUD Canvas kabulü

**İlk canlı tur (2026-11-30):** Studio ve Player HUD/Rules IPC testi geçti.
Canlı Blackboard bağlama, taslak ölçü değişikliği ve mesaj zamanlaması
doğrulandı. Geniş pencerede Game Editors alt dock'un üstünde yüzüyordu
ve sağ Inspector kesiliyordu. Dar pencerede Inspector sekmesi göründü
ancak alt panel taşmaya devam etti.

Test edilen Release x64 ikililerinin SHA-256 değerleri:

- Studio `19A43871F64B21D9E69B062F191E4B49FE9A49358723093A031FA470F5A99CB4`
- Player `C58C68842C06A46D9CEA24BCB18762E6C5B216DA924AEFDB5C6D9BA7A212BFE6`

Alt dock hedefi kaydedilmiş bölünmüş düzenlerde yaprak düğümden seçilecek
ve yüzen paneller ana pencerenin çalışma alanında tutulacak şekilde
düzeltildi. Studio Release x64 artımlı derlemesinden sonra mevcut
oturumda `View → Game Tools → Reset Game Layout` ile yeni yerleşimi uygula.
%100/%150 dock matrisi, HUD tuval etkileşimleri ve mesajların görsel
Playtest karşılaştırması kapanış için bekliyor.

**Artımlı Studio canlı turu (2026-11-30):** Studio SHA-256
`0EB006CA17ADD00E4B7E7E5ECC2931559083BB1E48B70D4CBF13F2D24BB29EAE`.
Reset sonrası geniş ve yarım ekran pencerede Game Editors, Timeline ile
aynı alt dock'a oturdu. Genişte sağ Inspector, darda Inspector sekmesi
göründü. Fit kapatıldığında Zoom girdisi açıldı. Farklı zoom değerinin
uygulanması, kaydırma ve %150 dar/geniş turu henüz doğrulanmadı.

Playtest'te 10 saniyelik geçici mesaj ile saydamlık, dikey hareket ve
giriş ölçeği gözlendi. Tam pencere ankrajı mesajı dar düzende sol
panelin üzerine taşıdı. Studio Playtest HUD'u artık merkezi viewport
dikdörtgenine göre yerleştiriliyor ve orada kırpılıyor. Yeni Studio
Release x64 derlemesinde dar Playtest viewport'unda mesajın panel
üzerine taşmadığını, ardından kalan Fit/Zoom ve DPI matrisini doğrula.

1. **İkili doğrulaması.** `x64/Release/RayTrophiStudio.exe` ve
   `x64/Release/RayTrophiPlayer.exe` dosyalarının zamanını ve SHA-256
   değerini kaydet. Açık süreçlerin bu çıktılardan çalıştığını doğrula.
2. **Studio ve Player IPC.** Depo kökünden, uygulamaların dışında çalıştır.
   Bu test HUD, kurallar ve sahne Blackboard verisini değiştirir.

   ```powershell
   python scripts/test/rt_game_rules_v2_hud_ipc.py
   python scripts/test/rt_game_rules_v2_hud_ipc.py --player
   ```

3. **Game Design dock matrisi.** Her satırda Game Design'a gir, HUD/Rules/
   Debugger sekmelerine geç, çık ve geri dön. Başlangıçta ve Reset Game
   Layout sonrasında ana viewport görünür olmalı.

   | Windows ölçeği | Geniş | Dar |
   |---|---|---|
   | %100 | Alt editör ve sağ Inspector | Alt editör ve Inspector sekmesi |
   | %150 | Alt editör ve sağ Inspector | Alt editör ve Inspector sekmesi |

   İlk kullanım ile kaydedilmiş bir düzeni ayrıca dene. Elle taşınmış
   panelleri ve seçili sekmeyi yeniden girişte kontrol et. Reset Game Layout
   komutundan sonra Timeline ve diğer çalışma alanlarını da kontrol et.
4. **HUD ve mesajlar.** Aşağıdaki kontrolleri aynı geçici sahnede tamamla.
   Gerçek mesajı Playtest sırasında `hud.toast` ile gönder ve canlı HUD'daki
   süreyi aynı süreli editör örneğiyle karşılaştır. Üç saniyelik referans
   örneğinde giriş, tam görünür bölüm ve çıkış ayrı gözlenmeli.
5. **Kapanış.** IPC, yerleşim ve HUD etkileşimleri için ayrı sonuç kaydet.
   Düzeltme yapılırsa etkilenen ikiliyi kullanıcı yeniden derler ve
   ilgili kontroller tekrarlanır.

Sağ Inspector varsayılan olarak sağa yerleştirilen bir bağlam penceresidir.
Game Editors mevcut alt dock'a yerleşir. Görsel kabulde Inspector'ın
viewport ve alt editör kontrollerini örtmediğini ayrıca doğrula.

HUD'u 16:9, 4:3 ve dikey hedeflerle dene. Hedef boyutunu ve önizleme
yüksekliğini ayrı değiştir. Fit'ten zoom'a geçip kaydır; öğenin kayıtlı
koordinatları değişmemeli. Dar inspector'da bağlama etiketini, sayısal
alanları ve Apply/Revert'i sınayıp metin hizasını ve kaydırmayı Playtest
ile karşılaştır. Bir mesaj ekle. Fade, dikey slide ve giriş ölçeğini
ayarla; oynat, duraklat, zaman çizgisinde ilerle ve süreli bir Playtest
toast'ıyla karşılaştır. Eski bir HUD belgesini aç.

Python'da `rt.hud.status(canvas_size=[960,540], message_time_s=0.5)` çıktısını
IPC ile karşılaştır. Hatalı zaman/efekt alanları kayıtlı HUD'u değiştirmeden
reddedilmeli.

## Faz 4 kapanış paketi — Windows Studio ve Player

**Durum (2026-11-30):** İlk temiz Release x64 kabulü çalıştırıldı.
Studio batch v2, YAML, boş sahnede prefab RTP roundtrip, HUD/rules ve
karakterli Playtest taşıyıcısı geçti. Temiz ZIP açılımı Release hash'iyle
eşleşti. Player kendi kütüphanesini açtı, paket içi sahne yüklemesi ve
Player HUD/rules IPC geçti. Paket ses bütünlüğü (7 dosya), algı runtime ve
model hash'i doğrulandı.

**İkinci Studio turu (2026-11-30):** Release x64 Studio 11:49:46 ikilisiyle
Minik Dünya'nın harcanabilir oturumunda tüm Faz 4 IPC duman testi geçti.
Particle proxy bulunan sahnede küre, kapsül, kutu, mesh, convex hull ve
bileşik Jolt şekilleri ile çözüm süresi doğrulandı. Outliner prefab
rozetini gösterdi ve silinen kontrol nesnesini listelemedi. AI Action Card
`Test & Verify` 0 bulgu döndürdü, `Undo AI Turn` test prefabını kaldırdı.
HUD Canvas IPC değişken güncellemesini 42 → 73 olarak gösterdi. Panelde
genişlik 220 → 300 değiştirilip Apply ile kaydedildi, IPC aynı ölçüyü okudu.
%100 DPI'da geniş dock listeyi, dar dock öğe seçicisini gösterdi.
Merkez ankrajlı HUD test öğesi sağ alt köşeden sürüklendi. Apply öncesi
kayıtlı dikdörtgen `[370, 240, 220, 60]` kaldı. Dar dock'tan Apply
sonrasında IPC sonucu `[370, 240, 330.365, 123.066]` oldu. Karşı köşe sabit.

**Güncel Player kabulü (2026-11-30):** Proxy düzeltmesini içeren Release x64
Player 12:01:52 ikilisiyle kanonik klasör ve ZIP yeniden üretildi. Release,
aktif paket ve temiz ZIP açılımı exe SHA-256 değeri
`815C6EC67D30255C9AFCC4F843909D7D6348BE0E0EC89B0C9025149A046886D6`
ile eşleşti. Temiz açılımda Gizli Resimler sahnesi 39 nesneyle yüklendi.
Modül kaydı ve Player HUD/Rules IPC geçti. Yedi ses dosyası, algı runtime'ı
ve model hash'i doğrulandı.

**Faz 4 kapandı (2026-11-30):** Windows monitör ölçeği %150 olarak doğrulandı.
Geniş HUD dock öğe listesini ve tuvali, dar dock ise öğe seçicisini gösterdi.
Dar dock'ta kaydırarak ölçülere ve Apply/Revert düğmelerine erişildi.
Dar dock'ta metin bağlama etiketi kısmen kırpılıyor. Açılır denetim görünür.

Faz 3'e ait kalan render kabulü bu belgenin sonraki bölümündedir.

1. **Derleme.** Kullanıcı, Visual Studio'da **Release | x64** ile
   **RayTrophiStudio** ve **RayTrophiPlayer** hedeflerini temiz yeniden derler.
   Paylaşılan `TriangleMesh.h`, `RtApi.h` ve oyun/simülasyon başlıklarının
   bağımlıları güncellenmeli. Çıktılar `x64/Release/RayTrophiStudio.exe`
   ve `x64/Release/RayTrophiPlayer.exe`. Dosya zamanı ve hash ile test
   edilen ikilileri kaydet. Bu Faz 4 paketi shader değişikliği içermez.
2. **Studio IPC.** Kullanıcı yeni Studio ikilisini açar. Aşağıdaki
   betikleri depo kökünden ayrı süreçte ve harcanabilir sahnede çalıştır.
   HUD testi mevcut HUD, kurallar ve Blackboard sahne kapsamını değiştirir.
   Roundtrip için yeni bir `.rtp` yolu seç. Betik yeniden açtığı sahneyi
   etkin bırakır. Başarısız bir grubun ardından önce fixture'ı yeniden yükle.

   ```powershell
   python scripts/test/rt_ui_engine_v2_smoke_ipc.py --exercise-disposable
   python scripts/test/rt_atomic_batch_v2_ipc.py
   python scripts/test/rt_blueprint_yaml_ipc.py
   python scripts/test/rt_blueprint_prefab_ipc.py --roundtrip "$env:TEMP/raytrophi-phase4-prefabs.rtp"
   python scripts/test/rt_game_rules_v2_hud_ipc.py
   ```

3. **Studio panel kabulü.** Hazır karakterli bir sahnenin kopyasında
   Play/Pause/Step/Eject/Possess/Resume/Stop, kamera devri, Render Tier,
   Ctrl+K ve Inspector'ın beş çalışma alanını doğrula. Aynı turda HUD
   taslak/bağlama/boyutlandırma, Gameplay Rules parametre düzenleme,
   AI Action Card doğrulama/geri alma, Outliner prefab kimliği, Jolt,
   Nav / Paths, trigger/grid katmanları ve Live Sim Debugger grafiklerini
   aşağıdaki ayrıntılı adımlarla kontrol et. Dar ve geniş dock'ta %100
   ve %150 UI ölçeğinde klavye/fareyle kullan. VFX şablon kartları
   ve rehberleri açılmalı. Doğrulama ekran görüntüleri geçicidir.
4. **Taşınabilir Player.** Release Player hash'i doğrulandıktan sonra tek
   kanonik paketi üret. Zip'i boş ve yazılabilir bir geçici klasöre çıkar.
   Oradaki exe'nin hash'ini Release çıktısıyla karşılaştır. Repo dışındaki
   bu çalışma dizininden Player'ı parametresiz başlat. Kütüphaneden
   Gizli Resimler sahnesini aç. Shader'lar, sesler ve algı yükü paket içinden
   erişilebilir olmalı. Canlı
   IPC'de `project.path` paket içindeki RTP'yi göstermeli. Release Player'ı
   önce kapat, böylece test tek Player pipe'ına bağlanır.

   ```powershell
   .\scripts\package_player.ps1 -Zip
   python scripts/test/check_player_package.py dist/RayTrophiPlayer
   $phase4PackageCheck = Join-Path $env:TEMP ("raytrophi-phase4-" + [guid]::NewGuid())
   Expand-Archive -LiteralPath dist/RayTrophiPlayer.zip -DestinationPath $phase4PackageCheck
   python scripts/test/check_player_package.py $phase4PackageCheck
   Get-FileHash x64/Release/RayTrophiPlayer.exe, (Join-Path $phase4PackageCheck RayTrophiPlayer.exe)
   ```

   Player açıldıktan sonra ayrı terminalde, depo kökünden çalıştır.

   ```powershell
   python scripts/test/rt_game_modules_ipc.py --player
   python scripts/test/rt_game_rules_v2_hud_ipc.py --player
   ```

   Son HUD/rules testi için harcanabilir sahne kullan. Açılış kabulünü
   sahne durumunu değiştiren testlerden önce kaydet. Normal paket ses ve
   algı yüküyle üretilir. [Player paketleme](PLAYER_PACKAGING.md)
5. **Kapanış.** IPC, panel ve taşınabilir Player sonuçlarını ayrı kaydet.
   Canlı hatayı yeniden üret, düzelt ve etkilenen kontrolleri yeniden çalıştır.
   C++ düzeltmesi gerekiyorsa kullanıcı değişen hedefi yeniden derler. Faz 4
   ancak bu üç grubun kabulünden sonra kapatılır.

## ⚠ ÖNCE OKU — Faz 3 derleme kapsamı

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
  Bir eylemde **Edit parameters** ile geçerli bir parametreyi değiştir ve
  Apply sonrasında yeniden açıp değeri doğrula. Geçersiz bir değer gönder,
  hata mesajı görünürken kaydedilmiş değerin korunduğunu doğrula. Taslak açıkken
  IPC üzerinden kuralları değiştir. Apply devre dışı kalmalı.
  Viewport Debug'da Jolt collision shapes, trigger ve grid domain katmanlarını
  ayrı ayrı açıp kamera hareketinde hizalamayı kontrol et.
  `rt_ui_engine_v2_smoke_ipc.py --exercise-disposable` döndürülmüş kutu, küre,
  kapsül, statik mesh, dinamik convex hull ve bileşik şeklin üçgenlerini kontrol
  eder. Python'da `rt.game.debug_overlay({"collider_object": "<nesne>"})`
  yanıtını IPC ile karşılaştır. Hareket ve dönüş sırasında tel kafesin gövdeyi
  izlediğini, yakın düzlemi kesen kenarların kısmen çizildiğini ve gövde
  hazırlanırken soluk sınırın göründüğünü doğrula. Yoğun bir mesh ile
  `truncated` alanını kontrol et. Dar ve geniş viewport'ta menünün
  klavye ve fareyle erişilebilirliğini doğrula.
  **Nav / Paths** için üç hedefli bir Mover oluştur. Katmanı menüden ve
  `game.debug_overlay` üzerinden aç/kapat. Python'da
  `rt.game.debug_overlay({"path_object": "<nesne>"})` çıktısını IPC ile
  karşılaştır. Playtest'te parlak etap ve ok ilerlemeyi izlemeli. Ping-pong
  dönüşünde ok tersine dönmeli. Loop davranışı için son hedef ile ilk hedef
  arasına yapay bağlantı çizilmemeli. Başka debug katmanlarıyla birlikte çalışmalı.
- Faz 4 Live Sim Debugger için Studio ve Player'ı artımlı derle. Geçici
  sahnede `python scripts/test/rt_ui_engine_v2_smoke_ipc.py --exercise-disposable`
  ile Jolt sayacının bir fizik adımından sonra arttığını doğrula. IPC
  `perf.list` ve Python `rt.perf.list()` aynı ölçümleri göstermeli.
  Ölçüm anahtarları `sim.jolt.solve`, `sim.fluid.grid`, `sim.mpm.cpu`,
  `sim.gas.grid`, `sim.gas.legacy`, `sim.hair.step`,
  `rayfusion.tlas.recorded_refresh` ve `rayfusion.tlas.sync_rebuild`.
  Gaz, MPM CPU ve hareketli groom içeren sahnelerde ilgili grafiklerin
  güncellendiğini kontrol et. Devre dışı yollar ölçüm üretmemeli.
  Paneli dar ve geniş dock'ta %100 ve %150 UI ölçeğinde aç.
  Fareyle örnek değerine bak, klavyeyle referansı değiştir, otomatik
  yenilemeyi durdur ve grafik geçmişini temizle. Geçmişi temizlemek
  motor sayaçlarını değiştirmemeli. GPU sürelerini mevcut ayrı bölümde doğrula.
  Geçici sahnede `python scripts/test/rt_atomic_batch_v2_ipc.py` ile işlem
  kimliği, daha yeni düzenleme varken ret ve redo sonrası kimliği doğrula.
  AI Action Card için geçici sahnede `ai_title` verilmiş bir batch v2
  düzenlemesi uygula ve **View → Game Tools → AI Action Card** panelini aç.
  Başlığı, çağrı sayılarını ve **Test & Verify** sonucunu kontrol et. Daha
  yeni bir düzenleme kartı gizlemeli. O düzenlemeyi geri alıp **Undo AI Turn**
  ile yalnızca etiketli batch grubunun geri alındığını doğrula.
- Faz 4 prefab kimliği için `TriangleMesh.h` ve `RtApi.h` paylaşan Studio/Player
  Windows hedeflerini temiz derle. Studio'da geçici sahnede
  `python scripts/test/rt_blueprint_prefab_ipc.py --roundtrip <yeni-test.rtp>`
  ve `python scripts/test/rt_blueprint_yaml_ipc.py` çalıştır. Roundtrip komutu
  yeni RTP'yi açık bırakır. **View → Game Tools → Outliner** içinde bir kitaplık
  prefabında `[Prefab] <id>` etiketini kontrol et. Yeniden adlandırıp çoğalt,
  kaydet ve yeniden aç. Her iki nesnede etiketi ve Python `rt.scene.objects()`
  çıktısındaki `prefab_source_id` değerini doğrula. Kimliksiz prefab ve doğrudan
  Blueprint mesh satırları rozet göstermemeli.
- Faz 4 HUD Canvas için Studio ve Player'da `HudCanvas.h` bağımlılarını yeniden
  derle. Harcanabilir sahnede `python scripts/test/rt_game_rules_v2_hud_ipc.py`
  çalıştır ve Player için `--player` ile tekrarla. Studio'da
  `rt.hud.status(canvas_size=[960, 540])["preview"]` sonucunu IPC ile karşılaştır.
  `widget` taslağı verilince `preview` değişmeli, kayıtlı `widgets` ve
  `revision` aynı kalmalı.
- HUD Canvas'ı dar ve geniş dock'ta, %100 ve %150 UI ölçeğinde aç. Fare ve
  klavyeyle öğe seç, metne Blackboard değişkeni ekle ve sayısal ölçü gir.
  Oyun çalışırken değişkenin değerini, üst sınırını ve görünürlük koşulunu
  değiştir. Metin ve ilerleme dolgusunu 16:9, 4:3 ve dikey önizlemelerde kontrol
  et. Alt sağ ve merkez ankrajlı öğeleri dört köşeden boyutlandır. Karşı köşe
  yerinde kalmalı. Esc, Revert ve Apply davranışını sınayıp kaydettikten sonra
  RTP'yi yeniden aç. Tuval editöründe düğmeye tıklamak oyun olayı üretmemeli.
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
