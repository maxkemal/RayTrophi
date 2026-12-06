# Oyun modülü sınırı — motor çekirdeği tek bir oyunu tanımaz

> **Durum:** AKTİF — 2026-12-06: **Adım 5 (Core sızıntıları) + Adım 6 (oturum metrik hedefi) DERLENDİ, canlı IPC PASS 2026-12-07** (Studio+Player; elle görsel maddeler `NEXT_BUILD_CHECKS.md`); adım 1–4 + GameDesign bölünmesi 2026-11-29 DERLENDİ, IPC kabulü Studio+Player PASS. Kalan: operatör/Studio panelleri şemadan, modül HUD'u HudCanvas'a (ikisi de ikinci oyunla birlikte, §Adım 6 sonu).

## Neden

Asıl hedef **genel, yeni yaklaşımlı bir oyun motoru** (Oyun Motoru v2). Boyama Odası
(balon + ıslak boya) ve Minik Dünya **demo**dur. 2026-11-29 denetimi, motor çekirdeğinin
bugün tek bir oyuna kilitli olduğunu gösterdi: bağımlılık yönü TERS, çekirdek `Paint/`'i
include ediyor ve balon kavramlarına göre dallanıyor.

Kural: **Çekirdek hiçbir oyunun olay, aksiyon, nesne, ayar ya da durum adını bilmez.**
Oyuna özgü olan şey ya RTP `game_design` verisidir ya da kendini kaydeden bir oyun
modülüdür. Yeni bir oyun motoru değiştirmeden eklenebilmelidir.

## Denetim envanteri (2026-11-29, `.cpp` satırları o günkü haliyle)

| Yer | Sızıntı | Adım |
|---|---|---|
| `GameRules.cpp:30-33` + `GameRuntime.cpp:733-736` | Olay türü beyaz listesi İKİ kopya, içinde `balloon.pop` | 1 |
| `GameRules.cpp:94-170` | Aksiyon doğrulaması `paint.dab`/`balloon.burst` hata kodlarıyla | 1 |
| `GameRuntime.cpp:177-258` `execute()` | `paint.*`, `room.reset`, `balloon.burst` if zinciri | 1 |
| `RuntimeSimulationClock.cpp`, `RuntimeSceneViewer.cpp` | Sim saati ıslak boya + balon demosunu doğrudan tick ediyor; proje yükü `.balloons.json` | 2 |
| `Paint/GameDesign.h` | RTP `game_design` okuyucusu (genel kavram) `Paint` ad alanında | 2 |
| `GameRuntime.h:26` | `InteractionTarget::Kind { None, Balloon, Door }` — kapalı enum | 3 (TAM derleme) |
| `GameSession.cpp` | attract/playing/resetting, `coverage_goal`, beden takibi, otomatik `room.reset` çekirdekte | 3 (TAM derleme) |
| `PlayerGameSettings.cpp`, `PlayerMain.cpp` | Ayarlar tümüyle balon; hediye kutusu / tutulan balon girdisi | 4 (Android kabulü var, en son) |

Temiz bulunanlar: `GameEvents.h` olay veriyolu, `InteractionTargetScorer`, `VirtualInputQueue`,
üçüncü şahıs kontrolcü, ortak Jolt dünyası, ses çekirdeği, `observe.*`.

## Karar: tek kavram — GameModule

Beş ayrı kayıt tablosu yerine tek kavram: bir oyun bir **modüldür** ve motora kendini kaydeder.
Adım adım büyür:

| Modülün kaydettiği | Adım |
|---|---|
| Kural aksiyonları (doğrula + çalıştır) ve kabul edilen olay türleri | 1 |
| Tick kancaları, proje yükleme/sıfırlama kancaları | 2 |
| Etkileşim sağlayıcıları (string `kind`), metrikler (coverage → blackboard) | 3 |
| Ayar şeması, girdi yönlendirme | 4 |

**Bağlama kökü (composition root):** `src/Core/AppGameModules.cpp`. Somut modülleri adıyla
bilen TEK dosya. Çekirdek (`src/Game/`, `RuntimeSimulationClock`, `RuntimeSceneViewer`) bir
modül header'ı include ederse sınır bozulmuş demektir.

**Çakışma gürültülüdür:** iki modül aynı tür adını kaydederse kayıt başarısız olur ve loglanır;
"son yazan kazanır" yok.

**Gözlem:** `game.modules` (IPC, Read) kayıtlı modülleri, aksiyonları ve olayları sahip
modülleriyle döndürür. Ajan bir modülün gerçekten kaydolduğunu buradan doğrular.
Tripwire dersi: "kural reddedilmedi" bir modülün kayıtlı olduğunu kanıtlamaz.

## Faz 2 ile ilişki (GAME_ENGINE_V2_TECH_PLAN.md §3.1)

Rules v2'nin aksiyon listesi (`var.set`, `entity.*`, `audio.*`, `sim.*`, `hud.toast`…) planda
kapalı bir liste olarak yazılı. Bu kayıt onun **dağıtım katmanıdır**: Rules v2 aksiyonları da
`registry()` üzerinden bulunur; genel aksiyonlar `game.core` modülünde, oyuna özgüler
kendi modülünde. Rules v2 yazılırken ikinci bir aksiyon tablosu açılmamalı.

★ Plan §47 "geriye dönük `.rtp` uyumluluğu" diyor. CLAUDE.md §5 (geriye uyum yükü yok) ile
çelişiyor: eski alanlar bir kez yükseltilip **yeni adla** yazılmalı, iki okuma yolu
yaşatılmamalı. `.balloons.json` yan dosyası da aynı gerekçeyle adım 2'de ölü doğrulanıp sökülür.

## Adım 1 — YAZILDI, derlenmedi (2026-11-29)

- `include/Game/GameModule.h` + `src/Game/GameModule.cpp`: `ModuleRegistry`, `registry()`,
  `registerCoreGameModule` (gesture/contact/zone/coverage/timer/session/interaction.door
  olayları; `audio.play`, `audio.cue` aksiyonları).
- `include/Paint/PaintGameModule.h` + `src/Paint/PaintGameModule.cpp`: `balloon.pop` olayı;
  `paint.dab`, `paint.reset`, `room.reset`, `balloon.burst` aksiyonları (davranış ve hata
  kodları birebir taşındı). Coverage sıfırlaması artık `context.set_metric("coverage", 0)`.
- `src/Core/AppGameModules.cpp`: bağlama kökü.
- `GameRules.cpp` / `GameRuntime.cpp`: beyaz listeler ve if zinciri kalktı, `registry()` sorgusu.
- IPC `game.modules` (4 katman + descriptor). Test: `scripts/test/rt_game_modules_ipc.py`.

Kalan `Paint/` include'ları (adım 2–3'ün işi): `GameRuntime.cpp` (etkileşim hedefleri,
coverage örneklemesi, playtest), `RuntimeSimulationClock.cpp`, `RuntimeSceneViewer.cpp`.

## Adım 2 — YAZILDI, derlenmedi (2026-11-29)

`ModuleHooks` (GameModule.h): proje yaşam döngüsü (`before_project_open`, `after_project_open`,
`setup_pending/status`), sim saati (`reconcile` → `apply_setup` → [Game::tickRuntime] →
`live_tick` → (adım) → `surface_tick` → `frame_end`) ve sunum (`publish`). Modüller kayıt
sırasıyla çağrılır.

- `RuntimeSimulationClock.cpp` ve `RuntimeSceneViewer.cpp`: SIFIR `Paint/` include; kanca döngüsü.
  Koşullar, sıra ve perf kapsam adları (`simulation.balloon_demo`, `simulation.wet_paint`) aynı.
- `ProjectManager.cpp`: açılıştaki `resetBalloonPaintDemo` → `before_project_open` döngüsü.
  `resetGameDesign` / `saveGameDesign` / `queueGameDesign` kayıt-okuma olduğu için yerinde.
- Paint modülü bütün kancaları mevcut fonksiyonları sararak kaydeder. `.balloons.json` yan
  dosyası artık `after_project_open` içinde — ölü doğrulanınca sökülecek yer tek.
- `game.modules` çıktısı `hooks: [{module, phases}]` ekler.

Bilinçli ertelenenler:
- **GameDesign hâlâ Paint'te** ve kancaları "paint" modülü adına kayıtlı. RTP `game_design`
  okuyucusu genel bir kavram; `Game/` altına taşınması ayrı bir adım (GameDesign.cpp +
  GameDesignUI.cpp büyük, yeniden adlandırma geniş).
- Studio kare sonu (`Main.cpp` `publishStudioPaint`, iki aygıtlı) kanca değil; Studio uygulama
  katmanında kalıyor.
- `GameRuntime.cpp` Paint include'ları (etkileşim hedefleri, coverage örneklemesi, playtest) →
  adım 3. Player girdi/ayar dosyaları → adım 4.

## Adım 3 — YAZILDI, derlenmedi (2026-11-29, TAM derleme: GameRuntime.h)

- **Etkileşim sağlayıcıları:** `InteractionTarget::Kind` enum kaldırıldı → `std::string kind` +
  `reach_animation`. Kapı = `game.core` sağlayıcısı (`src/Game/GameDoors.h` iç arayüzü),
  balon = `paint` sağlayıcısı (`reach_animation` true; aktör uzanma klibini bu bayrakla oynar).
  `pickInteractionTarget` sağlayıcıları kayıt sırasıyla gezer. Fark: birebir eşit skorda artık
  kapı önce gelir (eskiden balon).
- **Metrikler:** `last_coverage` → dosya içi `metrics` haritası; modüller `sample_metrics` ile
  yazar (Paint: `coverage`, 0,5 s'de bir, aynı semantik). Oturum `coverage`'ı haritadan okur.
- **Olay tepkisi:** oturum sonu `room.reset` çekirdekte sabit değil; Paint `on_event` kancası.
- **Playtest:** ıslak boya aygıt kontrolü, demo otomatik başlatma/durdurma ve durum bloğu Paint
  kancalarında. ★ IPC alanı değişti: `game.playtest` status `demo` → `modules.paint`
  (`rt_studio_playtest_ipc.py` güncellendi). `PlaytestState::started_demo` kaldırıldı.

Çekirdekte kalan tek Paint bağı: `Paint/GameDesign.h` (`GameRuntime.cpp`, `RtApiGame.cpp`) —
yazılı kapı hedefleri, kontrolcü, ses ipuçları. Bunlar GameDesign'ın genel kısmı; GameDesign
`Game/` altına taşınınca çekirdek Paint'i hiç tanımayacak.

Bilinçli bırakılan (Faz 2 / Rules v2'ye): oturum durum şablonu (attract/playing/finale/resetting,
`coverage_goal`, `GameRules.cpp` durum kümesi) ve `coverage.threshold` olayı hâlâ çekirdekte —
bunlar Boyama Odası'nın oturum şablonu; Rules v2 durum grafını veriye taşıyınca kalkar.

## GameDesign bölünmesi — YAZILDI, derlenmedi (2026-11-29, aynı TAM derleme)

`Paint/GameDesign.{h,cpp}` silindi; iki parçaya bölündü:
- `Game/GameDesign.{h,cpp}` (namespace Game) — **belge** ve genel bölümler:
  `third_person_controller`, `interaction_targets`, `audio_cues`, `game_session`; save/queue/reset/
  pending/status. "game.core" modülünün setup/reconcile kancası olarak çalışır (önce uygulanır).
- `Paint/PaintDesign.{h,cpp}` (namespace Paint) — yalnız `wet_paint`, `balloon_demo`,
  `hidden_objects`; balon demosunun SDF bekleme döngüsü; boya uygulama raporu.
- Bağ: `ModuleHooks::design_save / design_saved / design_apply / design_reset`. Kayıt, her
  modülün parçasını belgeye ekler; anahtar çakışması loglanır ve atlanır (üzerine yazmaz).

Sonuç: `src/Game`, `include/Game`, `RuntimeSimulationClock`, `RuntimeSceneViewer`,
`RtApiGame.cpp` içinde **sıfır `Paint/` include** (grep, 2026-11-29). Paint'i adıyla bilen
tek çekirdek-yakını dosya bağlama kökü `Core/AppGameModules.cpp`.

Davranış farkları:
- Boya/demo yoksa `wet_paint` ve `hidden_objects` artık kaydedilmez (eskiden genel bölüm varsa
  boş haliyle yazılırdı).
- Boya bölümü olmayan belgede (ör. Minik Dünya) boya raporu ("applied: 0 paint surface(s)")
  yazılmaz; genel rapor boş ya da "problems: …". Kullanıcıya giden durum
  `Game::modulesSetupStatus()` = çekirdek + modüller, "; " ile.
- "pending" (IPC `paint.wet_design`, kilit kontrolleri) = çekirdek VEYA herhangi bir modül
  bekliyor (`modulesSetupPending`) — eskisiyle aynı anlam.
- Yükleme karesinde balon demosu SDF beklemesi bir tick fazla sayabilir (60×60 tick sınırında
  önemsiz).

## Adım 4 — YAZILDI, derlenmedi (2026-11-29, aynı TAM derleme)

**Girdi zinciri** (`PlayerMain.cpp`: sıfır `Paint/` ve `PlayerBalloonInput` include):
üçüncü şahıs aktör ve sınırlı kamera çekirdekte; reddettikleri olay `route_input` ile modüllere
sunulur (biri tüketene kadar). Döngü sonunda `flush_input`, kapanışta `cancel_input`, F9'da
`attendant_reset`; kamera `input_captured` kancasına bakar (`PlayerBoundedCamera::handleEvent`
parametresi `balloon_held` → `input_captured`). Paint: `src/Paint/PaintPlayerInput.cpp` —
hediye kutusu dokunuşu (yalnız bu "tüketir"), balon işaretçi kuyruğu, birleştirilmiş bırakma.
Kapı koşulları birebir taşındı (`PlayerInputContext` alanları).

**Ayarlar** (`PlayerGameSettings.cpp`: genel kabuk, alan adı yok): profil deposu,
status/apply/save/restore/preset, kamera ayarları ("player" bölümü). Anahtar, `settings_values`
içinde onu taşıyan modüle yönlenir; önce hepsi doğrulanır, sonra uygulanır. Paint:
`src/Paint/PaintPlayerSettings.cpp` (balon/boya alanları, sınırlar, `clear_paint`,
`renew_balloons`). Operatör ekranının okuduğu her alan JSON'da aynı yerde — UI dosyaları değişmedi.

★ Kullanıcıya görünen: profil dosyası **v2** `{"games":{proje:{"player":…,"paint":…}}}`;
v1 dosyası bir uyarıyla YOK SAYILIR → cihazlardaki kayıtlı oyun ayarları bir kez sıfırlanır
(§5: uyum yolu yok). Küçük metin farkları: "unknown game setting: x"; hazır değilken
"Wait for the game to finish loading"; `renew_balloons` hazır değilken demo komutunun kendi
hatasını verebilir.

**Kalan (bilinçli):** operatör "Oyun" sekmesi (`PlayerOperatorGameUI.cpp`) ve Studio Game
Design paneli (`GameDesignUI.cpp`) hâlâ balon alanlarını adıyla çiziyor — bunlar Paint
modülünün panelleri. Genel çözüm: modül `settings_limits` içinde alan şeması (etiket, tür,
aralık) verir, panel şemadan çizer. Android'de canlı kabul edilmiş ekran olduğu için ayrı adım.

## Adım 5 — Core sızıntıları — DERLENDİ, canlı PASS (2026-12-06 / 07)

Motor-önce kararıyla (ikinci oyun = DEM top havuzu) açılan borç partisinin ilk işi. `Game/*`
zaten temizdi; sızıntı **Core/Input/Viewport** katmanındaydı. Hepsi modül kancasına geçti,
IPC adları ve yanıt alanları değişmedi (tek istisna aşağıda ★).

| Önce | Şimdi |
|---|---|
| `PlayerOperator.cpp` `game.hidden.*` → `Paint::hiddenGameObjectsCommand` (`#if RT_HAS_BALLOON…`) | `ModuleHooks::operator_prefix` + `operator_command`; çekirdek `game.<prefix>.` önekini soyup modüle verir |
| `PlayerOperator.cpp` status `hidden_objects` bloğu | `operator_status_key` + `operator_status` (null = alan yok) |
| `PlayerOperator.cpp` `game.start/stop/reset` → `rtapi::wetPaintDemoCommand` | `session_command(…, handled)`; hazır balon demosu `handled=true`, yoksa çekirdek oturum yolu (aynı autostart kuralı modülde) |
| `PlayerVideoCard.h`, `PlayerDepthCard.h` → `Paint::constrainHiddenPlayerAnchor` | `Game::constrainPlayerAnchor` (`Game/PlayerPresence.h`, hafif başlık) → `constrain_player_anchor` |
| `BodyPoseRuntime.cpp` → `Paint::constrainHiddenBodyPerson` / `clearHiddenPlayerHistory` | Beden→zemin çapası mantığı motora taşındı (`constrainBodyPerson`, pelvis/ayak bileği/baş); engel kararı kancada; `resetPlayerAnchors` → `reset_player_anchors`. `Paint::constrainHiddenBodyPerson` SÖKÜLDÜ |
| `Core/PlayerBalloonInput.{h,cpp}` (yalnız Paint çağırıyordu) | `Paint/BalloonPlayerInput.{h,cpp}`, `namespace Paint`; iki vcxproj + filters + `player_sources.cmake` + `.gitignore` (glob kapsıyor) |
| `RtApiGame.cpp` → `Core/StudioPlayPaint.h` (kullanılmıyordu; yalnız `g_viewport_backend` extern'ü için) | Doğrudan `extern` bildirimi |
| `RuntimeSceneViewer` `wet_paint_publishes` | ★ `module_publishes` (sayaç her modülün `publish`'ini sayıyordu; §5: ad değişti ki eski okuma sessizce yanlış olmasın). Yerel `rt_player_wet_paint_room_ipc.py` iki kopyada güncellendi |

`game.modules` artık yeni kancaları `phases` içinde ve `operator_prefix` / `operator_status_key`
alanlarında gösterir.

★ Bilinçli davranış: operatör kancaları modül projede **etkin değilken de** çağrılır — eski kod
gizli-nesne komutlarını modül derlendiği sürece her projede kabul ediyordu; aynı kaldı.

**Bilinçli olarak dokunulmayanlar** (genel motor araçları, oyuna özgü değil): `Main.cpp` +
`Core/StudioPlayPaint.h` (Studio'nun ıslak boya yayını/cihaz bağlama), `ProjectManager.cpp`
(boya katmanları + ıslak boya taban dokusu kaydı), `RtApiPaintWet.cpp` (boya/balon IPC yüzeyi,
kasıtlı ayrı). Kalan gerçek borç: `GameSession` oturum şablonu (attract/finale/`coverage`),
`PlayerOperatorGameUI.cpp` / `PlayerOperatorHiddenUI.cpp` / `GameDesignUI.cpp` balon alanlarını
adıyla çiziyor (şemadan çizim), `BalloonMilestoneHud.h` kendi ImGui'si (HudCanvas'a).

## Adım 6 — oturum metrik hedefi — DERLENDİ, canlı PASS (2026-12-06 / 07)

`Game::Session` tek bir sabit metriğe bağlıydı: `coverage_goal` (varsayılan 0,65), `coverage.threshold`
olayı, `tick(…, double coverage, …)`. Bu boyama oyununun kavramıydı ve her oturuma varsayılan olarak
yazılıyordu. Şimdi:

- Yapılandırma alanı `goal`: `null` (yok, varsayılan → oyun yalnız süreyle biter) ya da
  `{"metric": "<modül metriği>", "at_least": sayı}`. `coverage_goal` alanı **SÖKÜLDÜ** — §5: eski alan
  artık "unknown_session_config_field" ile reddedilir. Taranan kayıtlı projelerde (`E:t_k\*.rtp`,
  `local_assets/minik_dunya/**`, fikstürler) hiçbiri `coverage_goal` taşımıyordu.
- Olay `coverage.threshold` → **`goal.reached`** (`target` = metrik adı, `value` = değer).
- `Session::tick` modül metriklerinin TAMAMINI alır (`GameRuntime`'daki `metrics` haritası, blackboard
  "scene" kapsamıyla aynı kaynak). Eksik/sonlu olmayan örnek önceki değeri korur (ölçülmemiş ≠ sıfır).
- Anlık görüntü: `coverage` → `metrics` (harita) + `goal_reached` (bool).
- Studio Game Design oturum bölümü: "End on metric goal" kutusu + metrik adı + eşik.
- `attract/playing/finale/resetting` durumları kaldı: bu genel bir kiosk/arcade oturum döngüsü, boyamaya özgü değil.
- Güncellenen tüketiciler: IPC tarifi (overlay + üretilmiş `RtIpcMethodDescriptors.cpp`),
  `tools/perception_bridge/{schema,ipc_contract_probe,balloon_input_probe}.py` (birim testleri PASS).

**Bilerek ertelenen iki borç (ikinci oyunla birlikte yapılacak):**
- `BalloonMilestoneHud.h` (610 satır, daire/çizgi/metin animasyonlu ImGui) → HudCanvas'ta yalnız
  text/progress_bar/prompt/crosshair/toast/button var. Taşımak için HudCanvas'a GENEL widget'lar
  (simge/görsel, işaretli adım çubuğu, animasyonlu afiş) gerekir; hangilerinin gerektiğini top havuzunun
  skor/ilerleme HUD'u söyleyecek. Şimdi yazmak spekülatif olur.
- Operatör "Oyun" + "Gizli nesneler" sekmeleri ve Game Design balon bölümü alanları adıyla çiziyor →
  `settings_limits` bir alan şeması (anahtar, etiket, tür, aralık, grup) döndürmeli, panel şemadan çizmeli.
  Android'de canlı kabul edilmiş ekran; ayrıca `PlayerOperatorSettingsUI.cpp`'de 2026-12-06 itibarıyla başka
  birinin commit'lenmemiş değişikliği var — o bitince.

## Canlı kabul — 2026-11-29 (Studio 11:43, Player 12:03)

PASS: `rt_game_modules_ipc` (Studio + Player: 6 aksiyon, 11 olay, kancalar, sağlayıcılar
door/game.core, balloon/paint), `rt_studio_playtest_ipc` 5/5 (`modules.paint`), sanal girdi,
girdi bağları (input_acceptance), silinen yüzey, `observe.spatial` 4/4; Player Minik Dünya
projesiyle yanıt veriyor, operatör `game.settings.status` alanları eskisiyle aynı yerde.

Yakalanan ve düzeltilen iki hata (ikisi de adım 4, `PlayerGameSettings.cpp`):
- `for (… : moduleValues(…).items())` geçici json'u sarkıttı → projeli Player'da operatör
  konsolu ana iş parçacığını %100 döndürdü (cdb -pv yığını ile bulundu). Yerel değişkene bağlandı.
- json alan yerel `apply()` ADL ile `std::apply`'a gitti (C2027 `tuple_size<json>`, hata STL
  başlığında görünür). `applySettingsPatch` olarak yeniden adlandırıldı.

Kod hatası OLMAYAN başarısızlıklar (test/fikstür bayat):
- `rt_game_design_roundtrip_ipc`: workshop.rtp'de `PaintFloor` nesnesi yok (Back/Left/Right var).
- `rt_game_paint_resolution_ipc`: tek fark `reveal_picture` yolu (`workshop_pictures/` →
  `paint_pictures/`) — kayıt resimleri yeni projenin yanına kopyalıyor; tasarım gereği.
- `rt_game_authored_session_ipc` / `rt_game_input_bindings_ipc` `--exercise-disposable`:
  interaction_acceptance fikstüründe `game_session` / `input_bindings` yok — doğru fikstürler
  rules_acceptance / input_acceptance.
- Kapı/bölge/ses testleri: "kapı görüşte" / elle yürüme ön koşulu.
