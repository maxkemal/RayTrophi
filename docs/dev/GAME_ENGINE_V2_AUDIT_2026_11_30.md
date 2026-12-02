# Oyun Motoru v2 — Plan ↔ Kod Denetimi ve Modern Motor Boşlukları

> **Durum:** AKTİF — 2026-11-30: `GAME_ENGINE_V2_TECH_PLAN.md` "bitti" denildikten sonra yapılan salt okunur denetim. Plan maddelerinin yaklaşık üçte biri kodda yok veya farklı yapılmış. Bu not kapanış listesi ve sıradaki yol haritası girdisidir.

## DEVİR (2026-11-30 akşam, Claude) — önce bunu oku

Kapanış partisi **yazıldı, derlenmedi** (`/Zs` Studio+Player PASS, audit OK). Kontrol sırası: `NEXT_BUILD_CHECKS.md` başı (10 madde, TAM derleme).
Kapanan: §1 Faz 1 eklem/sensör/overlap/`physics.*`, 10/12 aksiyon, 3 invariant + snapshot + diagnostics; §2.3 modül sınırı (Paint HUD → `draw_runtime_overlay` kancası);
§2.1 kısmen (Studio Playtest rüzgârı oyun saatiyle). Ek bulgu ve düzeltme: **`physics.impulse` impuls değil hız itmesiydi** → gerçek `JoltWorld::addImpulse`.
**Yeni bulgu:** Playtest Stop sahneyi geri yüklemiyor — `entity.move`/`set_visible`/Mover yazılan sahneyi kalıcı değiştiriyor (spawn/despawn için oturum defteri yazıldı, genel çözüm yok).

**Parti 2 (aynı gece, yazıldı, derlenmedi, `/Zs` PASS):** aşağıdaki 1, 2 ve 4 kapandı (Playtest snapshot/restore, undo kapsamı,
`scene.load` kuyruğu + ilerleme kaydı) + `game.trace` (bot_step'in kare-döngüsü-dürüst karşılığı), Rules v2 `other`. Kalan: 3 (CharacterVirtual),
5'in kalanı (msf.ignite/şimşek servisleri, v1→v2 kural göçü), anim param/parçacık/ses geri yüklemesi (okuma API'si yok),
Studio'da gerçek `scene.load` (kullanıcı sahnesini korumak için bilerek yok).

**Parti 3 (yazıldı, derlenmedi):** CharacterVirtual yolu (geçici bayrak, düz sahnede kabul → varsayılan → eski yol silinir),
`msf.ignite`, `world.trigger_lightning`, Mover/`entity.move` dünya konumu, Studio Playtest 60 Hz. Kalan büyükler: navmesh + AI, genel
girdi eşlemesi/yeniden atama, Studio içi "Build Game", gerçek prefab (iç içe/override), oyuncu UI şablonları, v1→v2 kural göçü.

Sıradaki parti (öneri sırası):
1. **Playtest sahne anlık görüntüsü + Stop'ta geri yükleme** (Unity davranışı) — transform/görünürlük/bileşen çalışma durumu; spawn/despawn defteri bunun içine erir.
2. **Undo kapsamı:** HUD/kural/bileşen düzenlemeleri `SceneHistory`'ye.
3. `JoltCharacterVirtual` (oyuncu kontrolcüsü) + `game.bot_step`/`PlaytestTrace`.
4. `scene.load` için çekirdek "sonraki karede yükle" kuyruğu (Studio+Player) → seviye geçişi; ardından oyun kaydet/yükle.
5. Rules v2 `other` koşulu; `detect_bodies` panel onay kutusu; `msf.ignite`/şimşek tek vuruş servisleri; v1→v2 kural göçü.

Yöntem: 5 alt ajan (Faz 1, 2, 3, 4–5 ve modern motor envanteri) grep düzeyinde tarama yaptı. Kritik iddialar ana ajan tarafından elle doğrulandı (★ = elle doğrulandı). Derleme ve canlı test yapılmadı. `audit_ipc_capabilities.py` PASS verdi (823 metot, tarifler geçerli, descriptor güncel). Bu sonuç yalnız **var olan** metotların tutarlı olduğunu kanıtlar, planlanıp hiç yazılmamış metotları göremez.

Bir alt ajanın "Player'da HUD çizilmiyor" iddiası **yanlış çıktı**. HUD `AppFrame.cpp:125` içinde `#ifdef RT_PLAYER` altında çiziliyor. Grep raporlarına bu yüzden körü körüne güvenme.

---

## 1. Plan "bitti" diyor, kodda YOK (en önemli)

| Faz | Eksik | Sonuç |
|---|---|---|
| 1 ★ | `JoltCharacterVirtual`, `JoltConstraints` (hinge/slider/…), `JoltSensorBridge`, `overlapSphere`, SENSOR katmanı | Plan başlığındaki "`Layers::SENSOR` + `IgnoreSensorObjectLayerFilter` CANLI" ifadesi kodla örtüşmüyor. `JoltWorld.h` içinde yalnızca statik `HeightField` var. |
| 1 ★ | IPC `physics.add_constraint/remove_constraint/set_constraint_motor/apply_impulse/set_velocity/raycast/overlap_sphere/create_trigger_zone` | Dört katmanın hiçbirinde yok. Fizik yetenekleri script'ten test edilemiyor (§1 kuralı). |
| 1 ★ | `game.bot_step`, `GameBotDriver`, `PlaytestTrace`, `observe.snapshot`, `agent.get_diagnostics` | Yok. AI playtest döngüsü yalnızca `input_inject` ve `observe.spatial` ile sınırlı. |
| 1 | `check_invariants`: `reachable_from_spawn`, `light_luminance_ok`, `zero_raster_as_invariant` | 5 invariant'tan yalnızca 2'si var (artı plan dışı `bounds_finite`). |
| 1 ★ | Jolt temas/sensör → `physics.impact` / `zone.enter` | `zone.*` olayları `GameSession.cpp:221,259`'daki kendi geometri testinden geliyor, Jolt'tan değil. `physics.impact` hiç üretilmiyor. |
| 2 ★ | 23 kural aksiyonundan 12'si kayıtsız: `entity.spawn/despawn`, `physics.set_constraint_motor`, `anim.set_param/trigger`, `audio.signal`, `sim.emit_burst/set_force_field`, `msf.ignite`, `weather.*`, `scene.load` | Kural yazan kullanıcı veya ajan bu aksiyonları çağıramaz. |
| 2 | `structure.melted` (yalnızca olay adı listesinde, `GameModule.cpp:831`), `KinematicColliderSource`, su kaldırma/akıntı, AnimGraph parametre sürücüsü, RigIK ayak uyumu, `anim.footstep` üretimi | Köprülerin oyuncu tarafı yok. `SurfaceQuery` yalnızca IPC'den sorgulanıyor, sürtünmeye bağlı değil. |
| 3 | Prefab: `crate_breakable`, `torch_ignitable`, `patrol_npc` | Plan da açık diyor. |
| 4 | Inspector `[+ Add Component]`, 44 px fırça şeridi, Outliner `World/GameMode` kökü, AI Intent Bar + uzamsal pin chip'leri | Ctrl+K yalnızca 4 komutluk bir palet. |
| 5 | HUD güvenli alan (safe area) | Yok. Geri kalanı yazıldı, Windows kabulü bekliyor. |

## 2. Kural ihlalleri / sessiz arıza adayları

1. ★ **Studio Playtest ≠ Player döngüsü.** `stepRuntimeFrame` yalnızca `RuntimeSceneViewer.cpp:551`'den çağrılıyor. Studio ise `Game::beginStudioPlaytestFrame` (Main.cpp:4138) ile ayrı bir yol izliyor. "Studio'da geçti = Player'da geçer" garantisi yok. Bu **üretici ≠ tüketici** sınıfı bir sorun. Ayrıca src+include altında 220 `RT_PLAYER` dalı duruyor.
2. ★ **Undo kapsamı boş.** Kural, HUD ve bileşen düzenlemeleri `SceneHistory`'ye girmiyor. Bunu yapan yalnızca `RtApi.cpp:1453` (nesne ekleme), Blueprint ve batch v2. Kullanıcı bir HUD widget'ını silerse geri alamaz.
3. ★ **Modül sınırı (§9) ihlali.** `AppFrame.cpp:124` `Paint::drawBalloonMilestoneHud()` çağırıyor. Ayrıca `RtApiGame.cpp:21` → `Core/StudioPlayPaint.h`, `RuntimeSceneViewer.cpp` `wet_paint_publishes_`. Bunlar bir modül kancasına (sunum/HUD kancası) taşınmalı.
4. **v1 → v2 kural göçü yok.** `GameRules.cpp` (attract/playing/finale/resetting, `coverage_goal`) ve `rules_v2` iki ayrı yol olarak yaşıyor. Bu §5'e aykırı ve plandaki "otomatik dönüştürülür" ifadesi doğru değil.
5. **`dock_preset` = compact/wide etkisiz.** `TemplateUiStateAdapter.cpp:51` "mevcut düzeni korur" uyarısı verip devam ediyor. Bu hatasız başarı sınıfına giriyor.
6. **Host drain sıcak yolda duruyor.** `RayFusionSceneAS.cpp:702,1249` ve `VulkanSkinningBatch.cpp:283` (`endSingleTimeCommands`). Topoloji değişimindeki fallback bilinçli olabilir, ama plan "kaldırılır" diyor. Ölçülmeli.
7. Taslak durumu panelde: `HudCanvasEditorUI.cpp:80` ve `LogicNodeGraphUI.cpp:227` static taslaklar. Yazma işlemi rtapi'den geçiyor, ancak IPC çekirdeği değiştirirse taslak bayatlar. `game.rules_v2` için Apply kilidi var, HUD için doğrulanmadı.

## 3. Gerçekten yapılmış ve sağlam olanlar

Tek paylaşılan JoltWorld (fallback ile), `game.input_inject` (4 katman), `observe.spatial`, Blackboard (3 kapsam, 5 tip, zamanlayıcılar), bileşenler (Interactable/Trigger/Mover/Health/Tags tick ediliyor), Rules v2 koşul ağacı ve `delay_ms`, HUDCanvas (Studio + Player), GameSimBridge `hazard.fire` / `fluid.submerged`, render katmanları + FSR/SVGF + skinned motion (yazıldı, kısmen canlı), Blueprint/Patch/Export/YAML, batch v2 + rollback, Faz 4 panelleri (transport, AI kartı, canlı debugger). Yeni UI dosyalarının hepsi 2000 satırın altında.

## 4. Kullanıcı dostu modern motor için eksikler (öncelik sırasıyla)

| # | Boşluk | Bugün | Neden önce |
|---|---|---|---|
| 1 | **Faz 1'in fizik/oyun çekirdeğini tamamla.** CharacterVirtual, eklemler, sensör → olay, `physics.*` IPC, 12 eksik aksiyon | Yok | Her şeyin altındaki katman. Kural editörü bugün hiçbir şey spawn edemiyor, seviye değiştiremiyor. |
| 2 | **Studio = Player tek kare döngüsü** + undo kapsamı | Ayrı yollar | Editörde test edilen şeye güvenmenin önkoşulu. |
| 3 | **Seviye geçişi + oyun kaydet/yükle** (`scene.load`, yükleme ekranı, kalıcı Blackboard'un diske yazılması, checkpoint) | Yok | Çok seviyeli herhangi bir oyunun temeli. Ana menü / devam et / bölüm sonu buna dayanıyor. |
| 4 | **Navmesh + yol bulma + basit AI** (Recast/Detour, `patrol_npc`, durum makinesi/BT) | Yok | NPC olmadan oyun türleri çok daralıyor. Paths katmanı yalnızca Mover rotası çiziyor. |
| 5 | **Genel girdi eşlemesi** (aksiyon tanımı → klavye/gamepad/dokunmatik, oyuncuya yeniden atama ekranı) | Player/balon odaklı | Kullanıcı kendi "zıpla/ateş" aksiyonunu tanımlayamıyor. |
| 6 | **Tek tık "Build Game"** (Windows/Android, ikon, imza, ASTC/BCn cooking) Studio içinden | Betik tabanlı | Oyunu başkasına vermenin yolu yok. |
| 7 | **Gerçek prefab** (iç içe, override, prefab düzenleme modu) + **varlık tarayıcı** (thumbnail, bağımlılık) | Parametreli JSON üretici | Tekrar kullanım ve büyük proje düzeni. |
| 8 | **Oyuncu UI şablonları** (ana menü, duraklat, ayarlar, yerelleştirme), HUD safe area | Yok/kısmi | Her projenin sıfırdan başlamasını önler. |
| 9 | **Onboarding:** oyun şablonları (platformer/TPS/bulmaca), etkileşimli öğretici, Add Component menüsü, tooltip'ler | Sahne şablonları var, oyun şablonu yok | "İlk 10 dakika" deneyimi. |
| 10 | Script hot reload + hata ayıklayıcı, profiler zaman çizelgesi, VFX önayarları, sinematik kamera blend | Kısmi | Üretkenlik katmanı. |
| — | Ağ/çok oyunculu | Yok | Bilinçli olarak en sona. AVM/tek cihaz hedefinde gerekmiyor. |

Güçlü taraf (rakiplerde olmayan): madde/sıvı/gaz/MPM simülasyonu, RT + RayFusion, gömülü Python + tam IPC/AI yüzeyi. Eksikler büyük ölçüde **"oyun yapma iskeleti"** katmanında.
