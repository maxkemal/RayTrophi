# Oyun döngüsü + QA partisi (G1–G4) — hedefler, oyun durumu, girdi kaydı, oyun hata ayıklama

> **Durum:** AKTİF — 2026-12-11: G1–G5 YAZILDI (/Zs PASS), TAM derleme + canlı test bekliyor. İlk tüketici Son Sinyal.

**Devir notu (2026-12-11, yazım sonu):** G1 `game.objectives` (+ `configure`, kontrol noktası yönü `setYawPitch`),
G2 `game.state` (`gameplayFrozen()`; Studio'da Esc hâlâ Playtest'ten çıkarır, duraklatma IPC/panel/kural ile),
G3 `game.input_record` (yakalama `PlayerCharacterController::tick` içinde, kayıtlı dt ile oynatma),
G4 iz `rejected` + Game Debug penceresi + katman (mevcut `game.debug_overlay` genişletildi) + Hazards kartı,
G5 animasyonlu view-model (`ViewModelAnimator`, §14 `FIRST_PERSON_CONTROLLER.md`). Son Sinyal (yerel) hedef zinciri +
duraklat/kazan ekranları + `check_live.py --loop`. Arşiv kataloğu `son_sinyal/ASSET_CATALOG.md` (FPS kolu:
`m4a1-with-hands-and-animations`, CC-BY). Kontrol sırası `NEXT_BUILD_CHECKS.md` en üst. Sonraki: string
`visible_expr`, genel etkileşim olayı, varlık değişimi (Kenney kiti + konsol + M4A1), nöbetçiye iskelet.

**Devir notu (2026-12-11, yazım başı):** Parti, Son Sinyal'i test parkurundan oyuna taşıyan **genel** motor
parçalarıdır. Hepsi `Game::registry()` modülü (CLAUDE.md §9), hepsi IPC + Python + panel (§1). Mevcut
parçalar tekrar yazılmaz: `game.trace` (GameFlow.h, kare başı olay+tetiklenen kural), Studio
`playtest().paused`, kiosk `GameSession` (attract/playing/finale/resetting), `entity.respawn`
(GameCombat), `game.save_progress`, sahne yükleme kuyruğu (`requestSceneLoad`), Blackboard.

## Ortak ilkeler

- **Örnek modül `GameHazards.*`**: `registerXGameModule(ModuleRegistry&)` + `ModuleHooks`
  (`design_apply/design_save/design_reset/before_project_open/live_tick`), `auto_enable_design_keys`,
  `RtApiGameX.{h,cpp}` tek `xCommand(operation, config, output)`, IPC dispatch `RtIpcGame.cpp`,
  Python `RtPythonGame.cpp`, Player izni `RtPlayerIpcPolicy.h`, kayıt `GameModule.cpp registry()`,
  tarif `scripts/ipc_descriptor_overlay.json` (+ üretici), proje dosyaları `RayTrophiStudio.vcxproj`,
  `RayTrophiPlayer.vcxproj` (+ `.filters` varsa), `android/app/src/main/cpp/player_sources.cmake`.
- **HUD'a yeni önek EKLENMEZ.** Modüller durumlarını Blackboard'a yansıtır; HUD zaten `scope:name`
  okuyor (`HudCanvas.cpp lookupVar`). Böylece HudCanvas'a dokunulmaz.
- JSON doğrulaması `json.get<T>()` çağırmadan önce tip kontrolü yapar (JSON_THROW = abort).
- Dosya ≤ 2000 satır; `GameDesignUI.cpp` zaten 2650 → yeni panel bölümleri **yeni UI dosyasında**,
  `GameDesignUI.cpp`'de yalnız tek çağrı satırı.
- Kod yorumu/log İngilizce.

## G1 — `game.objectives`: hedefler + kontrol noktaları

`game_design.objectives`:
```json
{"items":[{"id":"find_key","text":"Anahtar kartı bul","count":1,"auto_start":true,
           "after":[],"hidden":false,"optional":false}],
 "checkpoints":[{"id":"cp_tunnel","position":[0,0,-4],"yaw_deg":180,"object":null}],
 "complete_when":"all_required"}
```
- Durumlar `inactive → active → completed | failed`. `after` listesindeki hepsi bitince otomatik
  `active`. `count>1` ise `progress` toplanır.
- Aksiyonlar: `objective.activate|complete|fail|progress {id, amount?}|reset {id?}`,
  `checkpoint.set {id}`, `checkpoint.respawn`.
- Olaylar: `objective.activated|progressed|completed|failed` (target = id, value = progress),
  `objectives.completed` (gerekli olanların hepsi), `checkpoint.reached` (target = id).
- Kontrol noktası: aktif kontrol noktası oyuncunun yeniden doğma konumu olur (`entity.respawn`
  oyuncu için `controller.config().spawn` yerine bunu kullanır — GameCombat'ta tek kanca). Kontrol
  noktasına tetik bölgesiyle de girilebilir (`radius_m`, ops.).
- Blackboard yansıması (scope `scene`): `objective.<id>.state` (string), `.progress`, `.count`,
  `.text`; `objective.current.text` / `.progress` / `.count` (ilk aktif, gizli olmayan, gerekli);
  `objective.completed_count`, `objective.required_count`, `checkpoint.current`.
- IPC `game.objectives` op: `status | activate | complete | fail | progress | reset | set_checkpoint | respawn`.

## G2 — `game.state`: oyun durum makinesi (menü / oyun / duraklat / kazandı / kaybetti)

Kiosk `GameSession`'ın yerine değil yanında; FPS ve genel oyunlar için.
`game_design.game_state`:
```json
{"initial":"playing","states":["title","playing","paused","won","lost"],
 "pause_freezes_simulation":true,"restart":"reload_scene",
 "allow_pause_in":["playing"]}
```
- Aksiyonlar: `game_state.set {state}`, `game_state.pause`, `game_state.resume`,
  `game_state.toggle_pause`, `game_state.restart`, `game_state.win`, `game_state.lose {reason?}`.
- Olaylar: `game_state.entered` (target = durum), `game_state.exited`.
- Duraklatma simülasyonu, NPC'leri, kural zamanlayıcılarını, kontrolcüyü durdurur; HUD çizilmeye
  devam eder. Studio'da mevcut `playtest().paused` yolu, Player'da eşdeğer saat kapısı.
- Girdi: `pause` eylemi (varsayılan Esc) — Player'da Esc bugün ne yapıyorsa korunur ya da
  `game_state` yapılandırılmışsa ona devredilir (oyun yapılandırmadıysa davranış DEĞİŞMEZ).
- `restart`: `reload_scene` → mevcut sahne yükleme kuyruğu; `reset_modules` → modül sıfırlama.
- Blackboard: `game_state.current`, `game_state.previous`, `game_state.time_in_state`,
  `game_state.lose_reason`. Menü/ekranlar = HUD widget'ları + `visible_expr`.
- IPC `game.state` op: `status | set | pause | resume | restart | win | lose`.

## G3 — `game.input_record`: girdi kaydı ve tekrar oynatma (QA)

- Kayıt noktası: kontrolcünün o tick'te **çözümlenmiş** girdisi (move, look_delta radyan, buton
  maskesi, lean) + sim zamanı + tick indeksi. Gerçek ya da sanal girdi fark etmez.
- Oynatma: aynı sanal girdi kanalından (`game.input_inject` ile aynı yol), tick başına `replace`.
- Dosya: JSON (`format:"rt_input_recording", version:1, scene, controller_profile_hash, ticks:[...]`).
- Doğrulama: kayıtta ara noktalarda "kontrol" anlık görüntüsü (oyuncu konumu, can, kaynaklar,
  hedef durumları, game_state); oynatma sonunda sapma raporu `{max_position_error_m, first_divergent_tick,
  mismatched:[...]}`. Bu, `check_live.py` senaryolarını kaydedilmiş oynayışa çevirir.
- IPC `game.input_record` op: `start | stop | status | save {path} | load {path} | replay {path?} |
  replay_stop | replay_status`. `save/load` dosya yetkisi ister (FilesWrite/FilesRead).

## G4 — Oyun hata ayıklama: kural izi "neden tetiklenmedi" + Studio paneli + görüntü alanı katmanı

- `game.trace` genişler: bir olay bir kuralın olay koşulunu tuttu ama kural çalışmadıysa
  sebebi (`cooldown`, `condition_failed:<yol>`, `disabled`, `once_used`) kare kaydına `rejected`
  olarak eklenir; aksiyon hatası `action_failed:<type>:<error>`.
- Studio "Game Debug" penceresi: canlı olay akışı, tetiklenen/reddedilen kurallar, hedefler,
  oyun durumu, tehlike bölgeleri, NPC durumları, Blackboard izleme.
- Görüntü alanı katmanı (yalnız çizim; değerler çekirdekten): tehlike kutuları, etkileşim
  bölgeleri, kontrol noktaları, NPC görüş konisi + durum etiketi, kapı durumu. Açma/kapama değeri
  çekirdekte: IPC `game.debug_overlay {enabled, layers:[...]}`.
- Tehlike bölgeleri için panel düzenleyicisi (bugün yalnız JSON/IPC'den yazılabiliyor — §1 ters kuralı).

## Dosya sahipliği (paralel yazım)

| İş | Yeni dosyalar | Dokunduğu ortak dosyalar |
|---|---|---|
| G1 | `Game/GameObjectives.{h,cpp}`, `Api/RtApiGameObjectives.{h,cpp}`, `UI/GameObjectivesUI.cpp` | GameCombat.cpp (respawn kancası) |
| G2 | `Game/GameStateMachine.{h,cpp}`, `Api/RtApiGameState.{h,cpp}`, `UI/GameStateUI.cpp` | GameRuntime.cpp, Player döngüsü, girdi bağları |
| G3 | `Game/InputRecorder.{h,cpp}`, `Api/RtApiGameInputRecord.{h,cpp}` | PlayerCharacterController.cpp (yakalama noktası), RtIpcSecurity.cpp |
| G4 | `UI/GameDebugUI.cpp`, `UI/GameDebugOverlay.cpp`, `UI/GameHazardsUI.cpp`, `Game/GameDebugState.{h,cpp}` | GameRulesV2.cpp, GameFlow.{h,cpp} |

Herkesin eklediği tek satırlar (çakışmasın diye **yalnız ekleme**, taze okuyarak): `GameModule.cpp`
`registry()`, `RtIpcGame.cpp`, `RtPythonGame.cpp`, `RtPlayerIpcPolicy.h`, `ipc_descriptor_overlay.json`,
iki `.vcxproj`, `player_sources.cmake`, `GameDesignUI.cpp` çağrı satırı. Üretici + denetimler en sonda
bir kez koşulur.
