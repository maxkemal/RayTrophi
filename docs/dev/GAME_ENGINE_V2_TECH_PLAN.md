# RayTrophi Oyun Motoru v2 — Teknik Uygulama Planı

> **Durum:** AKTİF — 2026-11-29: Faz 1–2 Windows Studio ve Player canlı temel kabulden geçti. Faz 3A/3B toplu kabulü 8/9 PASS; 2026-11-29 akşamı yazılan son kaynak partisi yalnız `/Zs` ile kontrol edildi ve tam derleme/canlı kabul bekliyor.

Güncelleme: 2026-11-29. Bu belge, RayTrophi Oyun Motoru v2 mimarisinin faz bazlı mühendislik yol haritası ve teknik sözleşmesidir.

> ★ **2026-11-30 denetim düzeltmesi (Claude) — aşağıdaki özetten ÖNCE oku:** [GAME_ENGINE_V2_AUDIT_2026_11_30.md](GAME_ENGINE_V2_AUDIT_2026_11_30.md).
> Faz 1.1 satırındaki "`Layers::SENSOR` + `IgnoreSensorObjectLayerFilter`" kodda yoktu (yalnız `is_sensor` bayrağı ve statik `HeightField` vardı);
> `JoltCharacterVirtual`, eklemler, `physics.*` IPC, `game.bot_step`, `observe.snapshot`, `agent.get_diagnostics` ve 12 kural aksiyonu yazılmamıştı;
> `zone.enter/exit` Jolt'tan değil `GameSession`/`TriggerVolume` geometri testinden geliyor. Studio Playtest `stepRuntimeFrame` kullanmıyor (§3.4 karşılanmadı).
> 2026-11-30 kapanış partisi bunları yazıyor (derleme bekliyor) — durum: `NEXT_BUILD_CHECKS.md`.

> **Canlı Durum ve Devir Özeti (2026-11-29 — Antigravity):**
> - **Faz 1A (Kırık IPC Tarifleri + CI):** **✔ TAMAMLANDI** (`RtIpcWorkflowRecipes.cpp` 10 kırık metot düzeltildi, `scripts/audit_ipc_capabilities.py` içine `audit_workflow_recipes` CI kontrolü eklendi; 796 dispatched method, 0 kırık tarif).
> - **Faz 1B (`VirtualInputQueue` + `game.input_inject`):** **✔ WINDOWS STUDIO & PLAYER CANLI PASS** (`include/Core/VirtualInputQueue.h`, `PlayerThirdPersonController`, `GameRuntime`, `RtApiGame`, `RtIpcGame`, `RtPythonGame`, `RtPlayerIpcPolicy`, `RtIpcMethodDescriptors`; odak olmadan `move=0.5624m`, `yaw=0.2500rad`, `clear=true` doğrulandı; test: `scripts/test/rt_game_virtual_input_ipc.py --exercise-disposable [--player]`).
> - **Faz 1C (`observe.spatial` + `observe.check_invariants`):** **✔ WINDOWS STUDIO & PLAYER CANLI PASS** (`include/Api/RtApiObserve.h`, `Capability::Read`, Studio + Player + `rt.observe.*`; `count=29/29`, `ok=True`, `violations=0`; test: `scripts/test/rt_observe_spatial_ipc.py [--player]`). *Küçük takip notu:* `in_frustum_only` bazı sahnelerde `Camera::updateFrustumPlanes()` tembel kaldığı için `0` dönebiliyor — bir sonraki artımlı pakette ekran izdüşümüyle güçlendirilecek.
> - **Faz 1.1 (Tek `JoltWorld` Birleşimi + `HeightFieldShape` + `Sensor`):** **✔ WINDOWS STUDIO & PLAYER CANLI PASS** (`JoltWorld.h/.cpp` `HeightFieldShape` + `Layers::SENSOR` + `IgnoreSensorObjectLayerFilter`, `RigidBodySystem::ensureSharedWorld()` + güvenli `resetRuntime()`, `PlayerThirdPersonController` `weak_ptr<RigidBodySystem>` ortak dünya + kopyasız arazi `HeightFieldShape`; canlı doğrulama: `shared_physics_world=True`, `owned_colliders=1`).
> - **Faz 2.1 (`GameBlackboard` + `EntityComponentRegistry` + `GameRulesV2` + `game.core` Aksiyonları):** **✔ WINDOWS STUDIO & PLAYER CANLI PASS** (`GameBlackboard.{h,cpp}`, `GameComponents.{h,cpp}`, `GameRulesV2.{h,cpp}`, `GameModule.cpp` 18 yeni çekirdek aksiyon + `"interactable"` sağlayıcı + `hooks.on_event`, `GameDesign.{h,cpp}` `variables`/`components`/`rules_v2`, `GameRuntime.cpp` bağımsız V2 döngüsü, `game.{blackboard,components,rules_v2}` IPC/Player/Python).
> - **Faz 2.2 (`HUDCanvas` + `RtApiHud` / `hud.*`):** **✔ WINDOWS STUDIO & PLAYER CANLI PASS** (`HudCanvas.{h,cpp}`, `RtApiHud.{h,cpp}`, `AppFrame.cpp` Studio Playtest + Player ortak çizim, `game_design.hud`, `hud.{status,configure,set_widget,remove_widget,clear,toast}` IPC/Player/Python; ortak kabul: `scripts/test/rt_game_rules_v2_hud_ipc.py [--player]` PASS).
> - **Faz 2.3 + 2.4 (Studio Sistem Köprüleri + `stylize_post.comp` + `RuntimeFrameStep`):** **✔ WINDOWS STUDIO & PLAYER CANLI PASS** (`SurfaceQuery.{h,cpp}`, `GameSimBridge.{h,cpp}`, `RuntimeFrameStep.{h,cpp}` + `RuntimeQualityTier`, `RuntimeSceneViewer.cpp` `water`/`hair` açılımı + `FoliageWindSystem::update`, `physics.impulse`/`light.set` + tehlike olayları, `game.surface_query`/`game.runtime_tier`, `stylize_post.spv` vk1.2+vk1.1 `spirv-val` PASS; kabul: `scripts/test/rt_game_studio_systems_bridge_ipc.py [--player]` PASS, `rt_game_modules_ipc.py [--player]` 24 aksiyon / 23 olay PASS).
> - **Kaldığımız Yer / Sıradaki İşler:** Faz 2.1–2.4 Windows Studio ve Player üzerinde kapandı. Faz 3A/3B'nin mevcut altyapısı toplu kabulde 8/9 PASS; kalan kaynak partisi (YAML, düşük ölçek FSR, skinned AS önceliği, akıllı Player FSR/SVGF ve basınç plakası) tam Windows derlemesi ve canlı kabul bekliyor. Ayrıntı: `NEXT_BUILD_CHECKS.md`.

---

## 1. Belge Kapsamı ve Çalışma Kuralları

### 1.1 Referans Hiyerarşisi

| Belge | Rolü |
|---|---|
| [GAME_ENGINE_V2_ARCHITECTURE.md](GAME_ENGINE_V2_ARCHITECTURE.md) | **Hedef mimari otoritesi:** Sistem ilkeleri, çekirdek bileşenler, 3 render sunum katmanı, AI-first tasarım ve 5 Motor Modu UX hedefi. |
| [GAME_RUNTIME_ROADMAP.md](GAME_RUNTIME_ROADMAP.md) | **Canlı durum ve kabul otoritesi:** Aktif fazlar, Windows/Android canlı doğrulama kayıtları, kabul sahneleri ve kalan engeller. |
| [AJAN_KOORDINASYON.md](AJAN_KOORDINASYON.md) | **Paralel ajan eşgüdüm panosu:** §1 aktif dosya sahipliği, §2 kırıcı ABI/shader/IPC değişiklikleri, §3 derleme bekleyen işler, §4 iş bölümü. |
| [TEMPLATE_HUB_UX_ROADMAP.md](TEMPLATE_HUB_UX_ROADMAP.md) | **UI/UX koruma rayları:** Viewport-first açılış, kalıcı büyük raf yasağı, sol bağlam rayı / sağ bağlamsal dock / alt çekmece yapısı. |
| [PLAYER_PACKAGING.md](PLAYER_PACKAGING.md) | **Tek dağıtım hattı:** `scripts/package_player.ps1` → `dist/RayTrophiPlayer` + `scripts/player_shader_manifest.json`. |

### 1.2 Zorunlu Mühendislik Kuralları

1. **2000-Satır Kuralı (Modüler Ayrıştırma):** Mevcut büyük dosyalara (`> 2000` satır) özellik mantığı yazılmaz; odaklanmış yeni `.h/.cpp` modülleri oluşturulur ve büyük dosyalara yalnızca `#include`, kayıt satırı, delege çağrısı veya ince bağlantı eklenir:
   - `RayTrophiStudio/source/src/Backend/VulkanBackend.cpp` (~19.257 satır)
   - `RayTrophiStudio/source/src/UI/scene_ui.cpp` (~9.269 satır)
   - `RayTrophiStudio/source/src/Backend/VulkanViewportBackend.cpp` (~8.472 satır)
   - `RayTrophiStudio/source/src/Api/RtIpc.cpp` (~8.375 satır)
   - `RayTrophiStudio/source/src/Core/ProjectManager.cpp` (~7.873 satır)
   - `RayTrophiStudio/source/src/Render/Renderer.cpp` (~7.503 satır)
   - `RayTrophiStudio/source/src/Core/Main.cpp` (~7.161 satır)
   - `RayTrophiStudio/source/src/Device/SimulationComputeVulkan.cpp` (~2.417 satır)
   - `RayTrophiStudio/source/src/Physics/GasSimulator.cpp` (~2.277 satır)
   - `RayTrophiStudio/source/src/Physics/MaterialStateField.cpp` (~2.223 satır)
2. **Kanonik Geometri Otoritesi:** Tüm yeni fizik, etkileşim, prosedürel mesh, kırılma ve sahne mutasyonları düz `TriangleMesh` / DNA SoA tamponlarını doğrudan okur/yazar; `Triangle` facade koleksiyonları kaynak veya yetkili durum olarak kullanılamaz.
3. **Tam Yüzey Paritesi (`rtapi = rtipc = rt.*`):** Her kullanıcı özelliği önce `RayTrophiStudio/source/include/Api/` + `src/Api/` altında `rtapi` servisi olarak yazılır; UI, `RtIpc*.cpp` ve `RtPy*.cpp` aynı servisi çağırır. Yeni eklenen tüm `.h/.cpp` dosyaları hem `RayTrophiStudio.vcxproj` hem `RayTrophiPlayer.vcxproj` (`scripts/gen_player_vcxproj.py`) hem de Android `CMakeLists.txt` (`scripts/gen_player_android_cmake.py`) içine işlenir.
4. **ABI ve Derleme Toplama Stratejisi:**
   - Windows C++ derlemesini kullanıcı yapar; ajanlar statik denetim, Python/C++ sözleşme testleri, SPIR-V derleme/doğrulama ve canlı `scripts/test/rt_ipc.py` kabulü yürütür.
   - Çoklu dosyayı tetikleyen header değişiklikleri (`scene_data.h`, `VulkanBackend.h`, `RtApi.h`, `RigidBodySystem.h`) faz başında tek **TAM derleme** penceresinde toplanır; uygulama detayları pimpl veya ayrık `.cpp` modüllerinde tutularak ara turların **ARTIMLI** kalması sağlanır.
   - Her shared header/struct/shader binding/IPC değişikliği öncesinde `docs/dev/AJAN_KOORDINASYON.md` §1 ve §2 güncellenir.
5. **Geriye Dönük `.rtp` Uyumluluğu:** Mevcut kabul sahneleri (`Minik_Dunya.rtp`, `workshop.rtp`, `skin_animation.rtp`, `hidden_pictures*.rtp`) şema sürümü olmadan da açılmaya devam eder. Eksik `game_design.variables`, `components`, `rules_v2`, `hud` veya `render_presentation` alanları yüklemede varsayılanlara düşer; eski `interaction_targets` ve `game_session.rules` kayıtları bellek içinde `Rules v2` / `Interactable` bileşenlerine yükseltilir (save sırasında eski uyumluluk korunur veya açık sürüm alanıyla yazılır).

---

## 2. Faz 1 — Tek Fizik Otoritesi, AI Playtest Girdi Enjeksiyonu & Gözlem/Keşif Temeli

### 2.1 Tek `JoltWorld` Birleşimi

**Hedef:** `PlayerThirdPersonController` içindeki sınırlı `collision_world_` (`max_bodies = 16` civarı ayrı örnek) kaldırılır; oyuncu, arazi, rijit cisimler, eklemli kapılar/kaldıraçlar ve sensör hacimleri `SceneData::rigid_body_system` tarafından yönetilen **tek `JoltWorld`** içine alınır.

- **Yeni Modüller:**
  - `RayTrophiStudio/source/include/Physics/Jolt/JoltCharacterVirtual.h` + `RayTrophiStudio/source/src/Physics/Jolt/JoltCharacterVirtual.cpp` (`JPH::CharacterVirtual` sarmalayıcısı; eğim sınırı, merdiven çıkma `EnhancedInternalEdgeRemoval`, itme kütlesi ve hareket eden platform/kapı hız aktarımı).
  - `RayTrophiStudio/source/include/Physics/Jolt/JoltHeightFieldAdapter.h` (sadece `TerrainObject::heightmap` vektörünü referanslayan `JPH::HeightFieldShapeSettings` + kısmi `SetHeights` kirli dikdörtgen güncelleyici — sıfır arazi üçgen kopyası).
  - `RayTrophiStudio/source/include/Physics/Jolt/JoltConstraints.h` + `RayTrophiStudio/source/src/Physics/Jolt/JoltConstraints.cpp` (`Hinge`, `Slider`, `Fixed`, `Distance`, `SixDOF` eklemleri, motor hedef hız/açı ve kırılma eşiği).
  - `RayTrophiStudio/source/include/Physics/Jolt/JoltSensorBridge.h` + `RayTrophiStudio/source/src/Physics/Jolt/JoltSensorBridge.cpp` (Jolt `ContactListener` sensör giriş/çıkış takibi; `zone.enter` / `zone.exit` olaylarını kare sonunda ana iş parçacığında üretir).
- **Minimal Mevcut Bağlantı:**
  - `RayTrophiStudio/source/src/Physics/Jolt/JoltWorld.h` + `JoltWorld.cpp`: `JoltObjectLayer` genişlemesi (`Static`, `Dynamic`, `Kinematic`, `Player`, `TriggerSensor`), `BroadPhaseLayer` matrisi (`TriggerSensor` yalnızca `Player` ve `Dynamic` ile çakışır, fiziksel itme üretmez), `overlapSphere(...)`, `registerHeightField(...)` ve sensör/contact kuyruğu bağlantısı.
  - `RayTrophiStudio/source/include/Core/PlayerThirdPersonController.h` + `src/Core/PlayerThirdPersonController.cpp`: `collision_world_` üyesi kaldırılır; `prepare()` ve `tick()` doğrudan `SceneData::rigid_body_system->world()` üzerinden `JoltCharacterVirtual` sürer.
  - `RayTrophiStudio/source/src/Game/GameRuntime.cpp`: Fizik adımı sonrası `JoltWorld::drainContactEvents()` ve `JoltSensorBridge::drainSensorEvents()` çağrılarak `Game::postEvent()` içine `physics.impact` (gövde çifti, darbe büyüklüğü, temas noktası), `zone.enter` ve `zone.exit` düşürülür.
- **API / IPC / Python Yüzeyi:**
  - `physics.add_constraint`, `physics.remove_constraint`, `physics.set_constraint_motor`
  - `physics.apply_impulse`, `physics.set_velocity`
  - `physics.raycast`, `physics.overlap_sphere`
  - `physics.create_trigger_zone`
  - Karşılık gelen `rtapi::physics*` fonksiyonları ve `rt.physics.*` Python bağları.

### 2.2 `VirtualInputQueue` & Otonom Playtest Botu

**Hedef:** Harici ajanların ve otomasyon testlerinin Win32 `keybd_event` veya pencere odağı hilesi olmadan, hem Studio Playtest hem PC/Android Player içinde oyuncuyu deterministik sürmesi.

- **Yeni Modüller:**
  - `RayTrophiStudio/source/include/Core/VirtualInputQueue.h` + `RayTrophiStudio/source/src/Core/VirtualInputQueue.cpp`:
    - `InputFrameState` yapısı: aktif aksiyon maskesi (`move_forward/back/left/right`, `sprint`, `jump`, `interact`, `primary_action`), analog hareket vektörü `(move_x, move_y)`, bakış deltası `(look_dx, look_dy)` ve zamanlı enjeksiyon kuyruğu (`duration_ms`, `hold`, `pulse`).
    - `VirtualInputQueue` ana thread'de gerçek `SDL_Event` / `SDL_GetKeyboardState` girdisi ile enjekte edilen sanal girdiyi birleştirerek tek `InputFrameState` üretir.
  - `RayTrophiStudio/source/include/Game/GameBotDriver.h` + `RayTrophiStudio/source/src/Game/GameBotDriver.cpp`:
    - `game.bot_step` altında N fizik/kare adımı (`steps`, `dt_s`, hedef konum/bakış veya girdi programı) koşar; her adımda `RuntimeSimulationClock`, `Game::tickRuntime` ve `PlayerThirdPersonController::tick` yürütülüp yapısal `PlaytestTrace` döndürülür.
- **Minimal Mevcut Bağlantı:**
  - `RayTrophiStudio/source/src/Core/PlayerThirdPersonController.cpp`: `actionDown()` ve `look()` ham SDL dizi sorgusu yerine `VirtualInputQueue::mergedState()` okur.
- **API / IPC / Python Yüzeyi:**
  - `game.input_inject` (parametreler: `actions`, `move_vec`, `look_delta`, `duration_ms`, `clear`)
  - `game.bot_step` (parametreler: `steps`, `dt`, `inputs[]`, `goal_target`, `stop_on_event`) → Dönüş `PlaytestTrace`: `{ events_fired, rules_triggered, player_pos, player_vel, grounded, collisions, hud_state, fps, step_ms, errors }`.

### 2.3 AI Gözlem & Kırık Tarif Düzeltmesi

**Hedef:** AI ajanının piksel tahmini yerine tek çağrıda sahne durumunu, fiziksel tutarlılığı ve görsel çıktıyı doğrulaması; `RtIpcWorkflowRecipes.cpp` içindeki tüm ölü metot referanslarının temizlenmesi.

- **Yeni Modüller:**
  - `RayTrophiStudio/source/include/Api/RtApiObserve.h` + `RayTrophiStudio/source/src/Api/RtApiObserve.cpp`
  - `RayTrophiStudio/source/src/Api/RtIpcObserve.cpp` + `RayTrophiStudio/source/src/Api/RtPythonObserve.cpp`
- **Gözlem Uçları:**
  - `observe.spatial`: Filtrelenebilir (`radius`, `frustum_only`, `tags`, `include_physics`) tek-çağrı sahne özeti: nesne/entity AABB'leri, hız vektörleri, etkileşim yarıçapındaki adaylar, aktif trigger bölgeleri, oyuncu görüş hattı (`raycast` sonucu).
  - `observe.check_invariants`: Deterministik doğruluk denetimi:
    - `no_interpenetration`: Oyuncu ve dinamik gövdelerde aşırı penetrasyon (`penetration > threshold`) yok.
    - `grounded_on_terrain`: Oyuncu terrain/zemin üzerinde (`altitude_delta` ve destek gövdesi raporu) ve dünyanın altına düşmemiş.
    - `reachable_from_spawn`: Başlangıç noktasından hedefe basit nav/raycast veya fiziksel eğim/yükseklik erişilebilirliği.
    - `light_luminance_ok`: Aktif sahne görüntüsünün ortalama/medyan parlaklığının tamamen siyah/yanmış (`[min_luma, max_luma]`) olmaması (`render.probe` örneklemesi üzerinden).
    - `zero_raster_as_invariant`: Katman 0'da `rayfusion.tlas.recorded_refresh == 0`.
  - `observe.snapshot`: Kontrollü kamera açılarından (`front`, `top`, `player_pov`, `custom_poses`) düşük gecikmeli JPEG/PNG anlık görüntü + `render.probe` yüzey/parlaklık okuması.
  - `agent.get_diagnostics`: Fizik adım süresi, `Game::Rules` tetiklenme günlüğü, aktif ses kanalları, `SimulationWorld` uyarıları, AS bütçesi ve VRAM/bellek durumu.
- **Kırık Tarif Düzeltmesi (`RayTrophiStudio/source/src/Api/RtIpcWorkflowRecipes.cpp`):**
  Aşağıdaki 10 kayıtlı-olmayan metot adı gerçek kayıtlı IPC metotlarıyla değiştirilir:
  1. `volume.create_domain` → `gas.create_domain` *(bulut katmanı tarifinde `world.set_clouds`)*
  2. `volume.set_noise_preset` → `world.apply_cloud_preset` *(gaz tarifinde `gas.set_settings`)*
  3. `render.request` → `request_render`
  4. `node.graph_create` → `nodes.create_graph`
  5. `node.add_node` → `nodes.add`
  6. `node.connect` → `nodes.link`
  7. `hair.create_groom` → `hair.create`
  8. `hair.set_physics` → `hair.update`
  9. `force_field.add` → `forcefield.create`
  10. `render.set_passes` → `render.set_settings`
  *(Not: `batch_scripting` tarifindeki `write_to_file` aracı açıklama alanında ajan-tarafı ön-koşul olarak açıkça işaretlenir veya `required_methods` listesinden ayrılır.)*
- **CI Denetimi (`scripts/audit_ipc_capabilities.py`):**
  - `RtIpcWorkflowRecipes.cpp` içindeki her `step.method` ve `required_methods` dizisi ayrıştırılarak `dispatched_methods` + `EXEMPT` kümesine karşı doğrulanır; kayıtlı olmayan herhangi bir metot `exit(1)` hatası verir.

### 2.4 Faz 1 Kabul Testleri

- `scripts/test/rt_game_jolt_unified_ipc.py` (`--player` destekli): Tek `JoltWorld` içinde oyuncunun dinamik kutuyu itmesi, hareketli kapı çarpışması, `HeightFieldShape` arazi yürüyüşü ve `zone.enter`/`physics.impact` olayları.
- `scripts/test/rt_game_bot_playtest_ipc.py` (`--player` destekli): Odak olmadan `game.input_inject` + `game.bot_step` ile oyuncunun hedefe yürüyüp etkileşim başlatması ve `PlaytestTrace` doğrulaması.
- `scripts/test/rt_observe_invariants_ipc.py` (`--player` destekli): `observe.spatial`, `observe.check_invariants`, `observe.snapshot`, `agent.get_diagnostics` doğrulaması.
- `python scripts/audit_ipc_capabilities.py`: Kırık tarif yok (`0` hata) + descriptor güncelliği.

---

## 3. Faz 2 — Genelleştirilmiş Oyun Mantığı (`Rules v2`), `HUDCanvas` & Studio Sistem Köprüleri

### 3.1 Entity/Component & `Game::Rules v2` + Blackboard

**Hedef:** Kapalı `InteractionTarget::Kind {Balloon, Door}` ve 4-durum/11-olay sınırından çıkıp, Python yorumlayıcısı gerektirmeden C++ içinde çalışan genel oyun mantığı katmanına geçmek.

> **★ 2026-11-29 güncel durum (Claude, derlendi + IPC kabul PASS) — Faz 2'ye başlamadan oku:**
> `docs/dev/GAME_MODULE_BOUNDARY.md`. Bu fazın zemini atıldı:
> - `InteractionTarget::Kind` enum'ı **kaldırıldı** → `std::string kind` + `reach_animation`;
>   türler `Game::registry().registerInteractionProvider` ile kaydedilir (kapı: `game.core`,
>   balon: `paint`). Aşağıdaki `Interactable` bileşeni bir **sağlayıcı** olarak yazılmalı.
> - Aksiyon ve olay türleri kayıt tablosunda (`include/Game/GameModule.h`): `GameRules.cpp` /
>   `GameRuntime.cpp`'de sabit liste YOK. **Rules v2 ikinci bir aksiyon tablosu açmamalı**:
>   `var.*`, `entity.*`, `audio.*`, `hud.toast`… `registerAction` ile `game.core`'a, oyuna özgüler
>   kendi modülüne kaydedilir; Rules v2 yalnız koşul ağacı + sıralı çalıştırıcıdır.
> - Metrikler: `ModuleHooks::sample_metrics` → bugün `GameRuntime.cpp` içindeki `metrics`
>   haritası. **Blackboard bunun yerini alır** (aynı kanal, kapsamlı ve tipli).
> - Oturum sonu `room.reset` artık Paint'in `on_event` kancası; çekirdekte kalan oyuna özgü tek
>   şey **oturum şablonu** (attract/playing/finale/resetting, `coverage_goal`,
>   `coverage.threshold`, `GameRules.cpp` durum kümesi) — bu fazın taşıması gereken iş tam bu.
> - `game_design` belgesi `Game/GameDesign.{h,cpp}`'de (aşağıda geçen `Paint/GameDesign.cpp`
>   artık YOK); `variables`/`components`/`rules_v2` genel bölümler olarak oraya eklenir.
> - ★ "Geriye dönük uyumlu" maddeleri CLAUDE.md §5 ile çelişir: eski alanlar bir kez yükseltilip
>   yeni adla yazılmalı, iki okuma yolu yaşatılmamalı.

- **Yeni Modüller:**
  - `RayTrophiStudio/source/include/Game/GameBlackboard.h` + `RayTrophiStudio/source/src/Game/GameBlackboard.cpp`:
    - Kapsamlar: `persistent` (sahne geçişlerinde korunur), `scene` (sahne açılışında sıfırlanır), `entity:<id>` (örnek başına).
    - Tipler: `int64`, `double`, `bool`, `string`, `vec3` + built-in zamanlayıcılar (`timers`).
  - `RayTrophiStudio/source/include/Game/GameComponents.h` + `RayTrophiStudio/source/src/Game/GameComponents.cpp`:
    - Kararlı `EntityId` / `nodeName` eşlemesi üzerinden bileşen deposu (`EntityComponentRegistry`):
      - `Interactable`: `radius`, `cone_deg`, `prompt`, `cooldown_s`, `event_name`, `payload`.
      - `TriggerVolume`: şekil (`box`/`sphere`/`capsule`), `filter_tags`, `on_enter_event`, `on_exit_event`.
      - `Mover`: `constraint_type` veya kinematik eğri (`targets`, `duration_s`, `loop`, `ping_pong`).
      - `Health`: `current`, `max`, `invulnerable_s`, `on_damage_event`, `on_death_event`.
      - `Tags`: `std::vector<std::string>` (`player`, `enemy`, `flammable`, `breakable`, `key`).
  - `RayTrophiStudio/source/include/Game/GameRulesV2.h` + `RayTrophiStudio/source/src/Game/GameRulesV2.cpp`:
    - Koşul ağaçları (`All`, `Any`, `Not`, `EventMatch`, `VarCompare`, `HasTag`, `InZone`) ve gecikmeli (`delay_ms`) sıralı aksiyon çalıştırıcısı:
      - `var.set`, `var.add`
      - `entity.move`, `entity.set_visible`, `entity.spawn`, `entity.despawn`
      - `physics.impulse`, `physics.set_constraint_motor`
      - `anim.set_param`, `anim.trigger`
      - `audio.cue`, `audio.signal`
      - `sim.emit_burst`, `sim.set_force_field`
      - `msf.ignite`
      - `weather.set_climate`, `weather.trigger_lightning`
      - `light.set`
      - `hud.toast`
      - `game.win`, `game.lose`, `game.restart`, `scene.load`
- **RTP Şema Genişletmesi (`game_design` — Geriye Dönük Uyumlu):**
  - `game_design.variables`: başlangıç Blackboard değerleri.
  - `game_design.components`: nesne/entity adına bağlı bileşen dizileri.
  - `game_design.rules_v2`: v2 kural listesi (eski `game_session.rules` otomatik v2 AST'ye dönüştürülür).
- **Minimal Mevcut Bağlantı:**
  - `RayTrophiStudio/source/src/Game/GameDesign.cpp` (2026-11-29'a kadar `Paint/GameDesign.cpp`) + `src/Game/GameRuntime.cpp`: Yüklemede v1/v2 birleşik çözümleme; mevcut `GameRules` çağrıları `GameRulesV2` çekirdeğine yönlendirilir.

### 3.2 `HUDCanvas` (Studio Playtest + PC/Android Player Ortak)

- **Yeni Modüller:**
  - `RayTrophiStudio/source/include/Game/HudCanvas.h` + `RayTrophiStudio/source/src/Game/HudCanvas.cpp`
  - `RayTrophiStudio/source/include/Api/RtApiHud.h` + `RayTrophiStudio/source/src/Api/RtApiHud.cpp` (+ `RtIpcHud.cpp` / `RtPyHud.cpp`)
- **Özellikler:**
  - RTP `game_design.hud` bloğundan yüklenir; `anchor` (9-nokta normalize yerleşim), `offset`, `size`, `visible_expr` destekler.
  - Bileşenler: `Text`, `ProgressBar`, `InteractionPrompt`, `Crosshair`, `Toast`, `Button` (dokunmatik hit-test ile sanal tuş/etkileşim desteği).
  - `{var}` veri bağlama: `GameBlackboard` değerleri string şablonlarına (`"Skor: {score} | Can: {health}/{max_health}"`) sıfır-tahsisli önbelleklerle bağlanır.
  - Ortak `ImDrawList` renderer'ı (`HudCanvas::draw`) `AppFrame::beginUiFrame()` / Studio Playtest overlay geçişinden çağrılır; değişken font boyutunda dinamik atlas yeniden rasterizasyonunu tetiklememek için `scaleDrawListVertices` deseni kullanılır.

### 3.3 Studio Sistem Köprüleri (Sıfır-Tekrarlı)

1. **Terrain / Foliage / Water:**
   - `RayTrophiStudio/source/src/Core/RuntimeSceneViewer.cpp` (`advanceRuntime()`): `FoliageWindSystem::update(context_.scene, sim_time, backend_)` çağrısı etkinleştirilir ve oyuncu/dinamik Jolt kapsül pozisyonları bükülme iticisi (`push_origin`, `push_radius`) olarak geçirilir.
   - `RayTrophiStudio/source/include/Game/SurfaceQuery.h` + `src/Game/SurfaceQuery.cpp`: `TerrainManager::sampleSplatChannel()` ve `sampleAnalysisField()` (`Wetness`, `Ice`, `SnowDepth`, `Flow`) çıktısını karakter sürtünme çarpanı ve zemin materyali etiketine (`grass`, `rock`, `mud`, `ice`, `water`) çevirir.
   - Player'da `WaterSystemHost` bağımlılığı yerine `RuntimeSceneViewer::validateProjectSlice()` içindeki `water.water_surfaces` engeli kaldırılır; düz `WaterSurface` / `RiverSpline::sampleHydraulics()` örneklemesi üzerinden hem `RigidBodySystem` hem oyuncu karakteri kaldırma kuvveti ve akıntı sürüklemesi alır.
2. **Birleşik Simülasyon Domaini (Matter / Fluid / Gas / MSF):**
   - `RayTrophiStudio/source/include/Game/GameSimBridge.h` + `src/Game/GameSimBridge.cpp`:
     - Oyuncu kapsülü ve etkileşimli rijit cisimler `KinematicColliderSource` olarak otomatik domaine bağlanır.
     - `FluidDomain` / `GasVolume` sıcaklık, yanma ve doluluk probe'larından `hazard.fire`, `fluid.submerged`, `structure.melted` olayları üretilir.
     - `SimulationNodeGraph` çalışma zamanında `GameBlackboard` / `Rules v2` aksiyonlarından parametre güncellemesi alır (`sim.emit_burst`, `sim.set_force_field`, `msf.ignite`).
3. **Fracture, Hair & AnimGraph / IK:**
   - `RayTrophiStudio/source/src/Core/RuntimeSceneViewer.cpp` (`validateProjectSlice()`): `fracture_recipes`, `hair.grooms` ve `water.water_surfaces` engelleri kademeli kaldırılır (her alt sistem doğrulandıktan sonra kaldırılır; önce `water` + `hair`, ardından `fracture_recipes`).
   - `VulkanViewportBackend` içindeki mevcut `hairLinePipeline` + `hairSystem.beginDynamicsFrame()` / `updateAllTransforms()` akışı Player sahne açılışında da çalıştırılır.
   - `PlayerThirdPersonController`: Sabit `play(clip)` slotları yanında `AnimationNodeGraph` parametre sürücüsü (`speed`, `grounded`, `aim_pitch`, `interact`), `RigIK` (ayak arazi uyumu & el hedef erişimi) ve `AnimationController::setEventCallback` → `anim.footstep` (`SurfaceQuery` zemin materyali + `AudioSynthesis` / toz parçacığı) bağlanır.
4. **Atmosfer / Hava / Stylize:**
   - `weather.set_climate`, `weather.trigger_lightning`, `light.set`, `camera.set_lens_weather`, `audio.emit_signal` eylemleri doğrudan mevcut çekirdek servislere bağlanır.
   - **Stylize GPU Compute Portu:** `RayTrophiStudio/source/include/Stylize/StylizeCore.h` içindeki tek-kaynak matematik `RayTrophiStudio/source/shaders/stylize_post.comp` Vulkan compute shader'ına taşınır (`compile_shaders.ps1` + `scripts/player_shader_manifest.json` `conditional` altına eklenir); Vulkan viewport ve Player son-işleminde CPU geri okuması olmadan çalışır.

### 3.4 Studio Playtest = Player Tek Döngü

- **Yeni Modül:** `RayTrophiStudio/source/include/Core/RuntimeFrameStep.h` + `RayTrophiStudio/source/src/Core/RuntimeFrameStep.cpp`.
- Studio `Main.cpp` (Playtest aktifken) ve `PlayerMain.cpp` / `RuntimeSceneViewer::advanceRuntime()` aynı `RuntimeFrameStep::step(SceneData&, FrameStepInput&)` fonksiyonunu çağırır (sıra: `VirtualInputQueue` → `SimulationClock` / `JoltWorld` → `PlayerThirdPersonController` → `Game::tickRuntime` → `AudioRuntime` → `FoliageWindSystem` → `VulkanSceneSync`).
- `#ifdef RT_PLAYER` altındaki davranış değiştiren sessiz kısıtlamalar kaldırılarak açık `RuntimeQualityTier` (`MobileLowPower`, `DesktopBalanced`, `DesktopHigh`) profillerine dönüştürülür.

---

## 4. Faz 3 — Donanım Kapılı Render Sunum Katmanları & `WorldBlueprint` + Prefab Derleyici

> **DEVİR 2026-11-29 akşam (Claude):** Faz 3 toplu derlemesinin canlı kabulü 8/9 PASS
> (tek FAIL blueprint.patch abort, düzeltildi). Ardından kalan kaynak işleri YAZILDI,
> **derlenmedi** (`/Zs` Studio+Player PASS): raster FSR düşük render ölçeği, skinned AS
> frustum/ekran önceliği (`viewport.set_skinned_as_policy`), WorldBlueprint YAML alt kümesi
> (`blueprint.from_yaml`, `document_yaml`), basınç plakası çökmesi + `moving_platform` /
> `interactive_door` prefabları, Player'da cihaza göre akıllı FSR (RT+raster) / SVGF (RT)
> (`player.operator render.configure upscale|upscale_quality|denoiser = auto`). Sıradaki:
> derleme + `NEXT_BUILD_CHECKS.md` 8 madde. Açık: crate/torch/patrol prefabları (eksik
> bileşenler WORLD_BLUEPRINT.md'de) ve RT iskelet hareketinin animasyonlu
> Player sahnesinde doğrulanması.
>
> **Native AA:** FSR kalite seçeneği `native_aa` kaynakta eklendi. Hybrid raster ve
> uygun hareketli Full RT kareleri tam çözünürlükte FSR kullanır. Derleme ve canlı GPU
> doğrulaması bir sonraki toplu kabulde alınacak.
>
> **Animasyonlu Player kabulü:** Harici IPC betiğinde
> `--player --require-skinned-motion --character NAME` seçeneği hazır. Aynı klibin
> zamanı, doğrudan Full RT kare sayısı ve RT iskelet hareketi sayacı ilerlemeli.
> Canlı sonuç bekliyor. Senaryo ve yerel örnek `NEXT_BUILD_CHECKS.md` içinde.
> Ayrıntı [Render](PHASE_3_RENDER_STATUS.md) ve [WorldBlueprint](WORLD_BLUEPRINT.md).


### 4.1 Render Sunum Katmanları (`RenderPresentationTier`)

- **Yeni Modüller:**
  - `RayTrophiStudio/source/include/Viewport/RenderPresentationTier.h` (enum + donanım kapısı çözümleyici + JSON telemetri)
  - `RayTrophiStudio/source/include/Viewport/SkinnedAsScheduler.h` + `RayTrophiStudio/source/src/Viewport/SkinnedAsScheduler.cpp`
  - `RayTrophiStudio/source/include/Viewport/SkinnedMotionHistory.h` + `RayTrophiStudio/source/src/Viewport/SkinnedMotionHistory.cpp`

#### Katman Tanımları
| Katman | Donanım Kapısı | Çizim & Yükseltme Hattı | Zorunlu Değişmez / Fallback |
|---|---|---|---|
| **Tier 0 (`FastRaster`)** | Her GPU (varsayılan PC, iGPU, Android) | `RayFusion + TAA` (`raster_post_fast` / `raster_post`) | **`needsRayFusionAS == false`**: Sıfır BLAS/TLAS ayırma, sıfır skinning AS refit, sıfır RT shader yükü. |
| **Tier 1 (`HybridRayFusionRT`)** | `hasHardwareRT() && supportsRayQuery` | `RayFusion` + `RayQuery` gölge / yansıma / GI + `VulkanFsrUpscaler` (`hdrColorImage` + `depthImage` + `taaMotionImage` → FSR 3.1) | `amd_fidelityfx_vk.dll` yoksa veya Linux/Android'de TAA fallback; `supportsRayQuery == false` ise Tier 0'a düşer. |
| **Tier 2 (`FullVulkanRT`)** | `hasHardwareRT()` (`HARDWARE_KHR`) | `VulkanBackendAdapter` + `VulkanRealtimeDenoiser` (SVGF) + `VulkanFsrUpscaler` (FSR 3.1) → doğrudan `PlayerSwapchainPresenter` | CPU `m_tonemappedStagings` readback atlanır (yalnızca `observe.snapshot` / capture isterse okunur). `player_shader_manifest.json` içine `conditional.HardwareRT` grubu (`raygen.spv`, `closesthit.spv`, `miss.spv`, `anyhit.spv`, `tonemap.spv`, `realtime_svgf*.spv`, `upscale_inputs*.spv`) ve opsiyonel `amd_fidelityfx_vk.dll` dağıtımı eklenir. |

#### Bütçeli, Host-Drain'siz Skinned AS Zamanlayıcı (`SkinnedAsScheduler`)
- **Per-BLAS / Per-Rig Kirli Kontrolü:** `VulkanBackend.h` içindeki tek global `m_rasterSkinGeneration` yerine her skinned BLAS/rig dilimi için kemik matrislerinin 64-bit FNV-1a özeti saklanır; yalnızca pozu değişen karakterler işaretlemeye girer.
- **Frustum & Ekran-Boyutu Kapısı:** Kamera frustum'u dışındaki veya projeksiyon ekran yüksekliği eşiğin (`min_screen_px`) altındaki karakterlerin BLAS refit'i atlanır.
- **Kare Bütçesi (`max_refits_per_frame`, `as_budget_ms`):** Aktif karakterler mesafe/öncelik sırasına göre refit edilir; bütçeyi aşan arka plan karakterleri round-robin kuyruğunda bir sonraki kareye devredilir.
- **Host Drain'siz Asenkron Güncelleme:** Sıcak yoldaki `drainInteractiveViewportInFlight()`, `drainInFlightTraces()` ve senkron `endSingleTimeCommands()` çağrıları kaldırılır; frame-ring komut tamponu + `VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR` GPU bariyeri kullanılır.
- **Periyodik Tam Build & İndeksli Buffer:** `RayTrophiStudio/source/src/Backend/VulkanSkinningBatch.cpp` içine her 32 refit'te bir `VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR` (ağaç kalitesi bozulmasını önlemek için) ve `VulkanViewportBackend::buildRasterGeometry` içinde indekslenmiş skinned vertex tamponu desteği eklenir.

#### Gerçek Skinned Hareket Vektörleri (`SkinnedMotionHistory`)
- `RayTrophiStudio/source/shaders/skinning.comp` çift-tamponlu (ping-pong) önceki-kare pozisyon çıktısı üretir.
- Hem `material_preview.vert` (`RG16F` obje motion eki) hem `raygen.rgen` (primary-hit vertex velocity) artık rijit matris yanında per-vertex iskelet hareketini yazar; SVGF ve FSR 3.1 animasyonlu karakterlerde hayaletlenmesiz çalışır.
- **Yeni Shader Dağıtımı:** Değişen `skinning.comp`, `material_preview.vert`, `raygen.rgen` (ve Tier 1/2 adaptasyon shader'ları) `compile_shaders.ps1` üzerinden derlenir, `spirv-val` ile doğrulanır ve `source/shaders`, `x64/Release/shaders`, `dist/RayTrophiPlayer/shaders`, `x64/Release/shaders_vk11` hedeflerine kopyalanır.
- **API / IPC / UI:** `viewport.set_presentation_tier`, `viewport.get_presentation_status` (aktif tier, donanım yetenekleri, AS refit/rebuild sayacı, harcanan AS ms, SVGF ve FSR 3.1 durumu).

### 4.2 `WorldBlueprint` Derleyici & Prefab Kütüphanesi

- **Yeni Modüller:**
  - `RayTrophiStudio/source/include/Blueprint/WorldBlueprint.h`
  - `RayTrophiStudio/source/src/Blueprint/BlueprintCompiler.cpp` (bildirimsel JSON/YAML → tek `CompositeSceneCommand` → tek seferlik Jolt + BVH/AS kurulumu)
  - `RayTrophiStudio/source/src/Blueprint/BlueprintPatch.cpp` (RFC 6902 JSON Patch diff uygulama)
  - `RayTrophiStudio/source/src/Blueprint/BlueprintExporter.cpp` (mevcut sahneyi `WorldBlueprint` belgesine serileştirme)
  - `RayTrophiStudio/source/include/Prefab/PrefabRegistry.h` + `RayTrophiStudio/source/src/Prefab/PrefabRegistry.cpp`
  - `RayTrophiStudio/source/include/Api/RtApiBlueprint.h` + `RayTrophiStudio/source/src/Api/RtApiBlueprint.cpp` (+ `RtIpcBlueprint.cpp` / `RtPyBlueprint.cpp`)
- **Yeni IPC / Python / `rtapi` Uçları:**
  - `blueprint.apply`, `blueprint.patch`, `blueprint.export`
  - `scene.create_mesh` (doğrudan düz `TriangleMesh` SoA vertex/index/normal/UV yükleme)
  - `scene.place_on_surface` (raycast/heightmap hizalı yerleştirme)
  - `nodes.apply_graph_json` (tek çağrıda komple `SimulationNodeGraph` / `MaterialNodesV2` kurulumu)
  - `sim.create_unified_domain` (Fluid/Gas/MSF/MPM birleşik domain kurulumu)
  - `prefab.instantiate`
  - **`batch` v2** (`RtIpc.cpp` ince delege ile `RtIpcBatchV2.cpp`): 512 çağrı limiti, `$1.name` şeklinde önceki adım sonucundan değişken bağlama ve herhangi bir adım başarısız olursa `SceneHistory` üzerinden **atomik rollback**.
- **Çekirdek Prefab Kütüphanesi (`RayTrophiStudio/assets/prefabs/`):**
  - Studio kütüphanesine eklenenler: `interactive_door.rtprefab.json`,
    `moving_platform.rtprefab.json`, `pressure_plate.rtprefab.json`.
  - YAML/JSON örnekleri: `mesh_quad_yaml.rtprefab.yaml`, `mesh_quad.rtprefab.json`,
    `mesh_triangle.rtprefab.json`.
  - Planlanan ancak henüz yazılmayanlar: `crate_breakable`, `torch_ignitable`,
    `patrol_npc` (eksik bileşen ve kancalar `WORLD_BLUEPRINT.md` içinde).
- **Tek Şema Paritesi (`scripts/gen_ipc_descriptors.py`):**
  - Generator genişletilerek `rtapi` başlıklarından/JSON overlay'den yalnızca `RtIpcMethodDescriptors.cpp` değil, Python `rt.*` stub/doküman doğrulaması da üretilir (`--check` CI kapısı).

---

## 5. Faz 4 — Yeni Nesil Oyun Motoru UI/UX Modülleri

İlk paket kaynakta hazır. Üst çubuk mevcut Playtest ve Render Tier servislerini
kullanır. Ctrl+K yerel komut paletini açar. **View → Game Tools** menüsü HUD
özellik editörü, canlı oyun telemetrisi, kural tablosu, düz mesh listesi ve
seçili varlığın RTP bileşen editörünü açar. Bileşen yazarlığı
`game.components` / `rt.game.components` üzerinden `authored.status` ve
`authored.patch` işlemlerini kullanır.

Üst çubukta Pause/Resume, sabit 1/60 saniyelik Step ve Eject/Possess
işlemleri kaynakta hazır. Kamera devri Playtest oturumunu ve duraklatma
durumunu korur. HUD tuvali ortak ankraj hesabıyla seçip sürükleyebilen
bir önizleme sağlar. Kurallar kayıtlı olayları seçebilir ve tetik sayılarını
gösterir. Outliner, kaynak modelin düz mesh ebeveyn bağlantılarını gösterir.
Canlı hata ayıklayıcı ölçülen viewport/AS/CPU/GPU maliyetlerini okuyabilir.
Şablon manifestleri eski bağlam alanları yanında semantik workspace/dock
ipuçlarını da kabul eder ve mevcut dock'lu kullanıcı yerleşimini korur.

Inspector beş çalışma alanını mevcut Properties sekmelerine yönlendirir.
Gameplay Rules olaydan sıralı eylemlere bağlantı çizer. Her eylemin parametreleri
JSON nesnesi olarak düzenlenebilir. Apply, IPC `game.rules_v2` ve Python
`rt.game.rules_v2` ile aynı `configure` doğrulamasını kullanır. Açık taslak
sırasında kayıtlı kurallar değişirse Apply devre dışı kalır. Viewport Debug
canlı Jolt rigid-body şekillerini, trigger hacimlerini ve sim grid sınırlarını
gösterir. Jolt gövdesi oluşana kadar düz mesh sınırı soluk çizilir. Tel kafes
gövdenin anlık pozunu ve bileşik şekillerin alt parçalarını izler.
`game.debug_overlay` ve `rt.game.debug_overlay` için yalnız
`{"collider_object": "<nesne>"}` gönderilirse aynı Jolt geometrisi salt okunur
olarak döner. Yoğun şekillerde sınıra ulaşan sorgu `truncated: true` döndürür.
**Nav / Paths** etkin Mover bileşenlerinin rota noktalarını ve hareket
yönünü çiziyor. IPC ve Python'da `paths` katmanı açar, `path_object` bir
nesnenin rotasını ve hareket durumunu salt okunur döndürür. Navmesh ve genel
yol bulma henüz motor verisi üretmiyor.
Atomik batch v2 isteğe bağlı işlem kimliği döndürür.
Kimlikli geri alma yalnız eşleşen son geçmiş kaydını kabul eder.
Studio batch v2 ve Python `rt.batch` için `ai_title` verildiğinde, başarılı
bir düzenleme `ai_summary` altında başlık ve yöntem başına çağrı sayısı
döndürür. **View → Game Tools → AI Action Card** son geçmiş girdisiyle
eşleşen özeti gösterir. **Test & Verify** sahne genelinde
`observe.check_invariants` çalıştırır ve o andaki bulguları gösterir.

Outliner, kimliği bulunan prefab örneklerinde kaynak kimliğini gösterir.
RTP bu kimliği düz mesh kaydıyla saklar. Studio IPC `scene.object_info`
ve Python `rt.scene.objects()` aynı `prefab_source_id` alanını döndürür.

HUD Canvas, Playtest ile ortak ankraj ve Blackboard çözümlemesiyle metin,
ilerleme ve koşullu görünürlüğü canlı gösterir. Boyut önayarları, kapsamlı
değişken araması, dört köşe tutamacı ve sayısal ölçüler desteklenir.
Taslak Apply ile kaydedilir. Esc sürüklemeyi, Revert tüm taslağı geri alır.
`hud.status(canvas_size, widget)` ve `rt.hud.status(canvas_size, widget)`
isteğe bağlı taslağı sahneyi değiştirmeden çözümler.

Live Sim Debugger, Jolt, Fluid/Matter, MPM CPU, Gas, Hair ve AS için
çağrı başına host duvar süresi grafikleri gösterir. Sayaçlar `perf.list` /
`rt.perf.list()` ile okunur. GPU çekirdek süreleri ayrı ölçülür.
Referans çizgisi panelde değiştirilebilir. Yeni ölçüm gelmeyen aralıklar boş kalır.

Faz 4 Windows Studio ve taşınabilir Player kabulü 2026-11-30'da tamamlandı.
HUD Canvas dar/geniş dock kabulü %100 ve %150 ölçeklerde tamamlandı.
Faz 4 IPC duman testi, işlem kimliği, Minik Dünya'da Eject/Possess, AI kartı,
prefab rozetleri ve HUD etkileşimleri doğrulandı. Ayrıntılı kabul kaydı
`NEXT_BUILD_CHECKS.md` başında.

Tüm UI panelleri `TEMPLATE_HUB_UX_ROADMAP.md` ilkelerine uygun (viewport-first, büyük kalıcı raf yok) ve `< 2000` satır bağımsız modüller olarak yazılır; `RayTrophiStudio/source/src/UI/scene_ui.cpp` yalnız ince render/kablolama çağrısı alır:

| Yeni Modül (`include/UI/` + `src/UI/`) | Sorumluluk |
|---|---|
| `PlayTransportBar.h/.cpp` | Üst taşıyıcı: `Play / Pause / Step / Eject` (canlı sahne inceleme), `RenderPresentationTier` hızlı seçici (`FastRaster` / `HybridRT` / `FullRT`), Debug Overlay anahtarları (Jolt Colliders, Triggers, Nav/Paths, Sim Domains). |
| `IntentPaletteUI.h/.cpp` | `Ctrl+K` Command Palette + AI Intent Bar; seçili nesneler ve 3D sahne üzerine bırakılan uzamsal pinler otomatik bağlam chip'i olarak eklenir. |
| `OutlinerPanel.h/.cpp` | Sol kalıcı Outliner: ebeveyn-çocuk sahne hiyerarşisi, prefab örnek rozetleri ve en üstte `World / GameMode` kök düğümü. |
| `EntityInspectorPanel.h/.cpp` | Sağ bağlamsal Inspector: 5 Workspace Mode geçişi (`Scene/World`, `Terrain & Env`, `Lookdev & Hair/Paint`, `Sim & Physics`, `Gameplay & UI`), `EntityComponentRegistry` kartları, `[+ Add Component]` menüsü ve boyama/arazi için ince 44px dikey fırça şeridi. |
| `LogicNodeGraphUI.h/.cpp` | `NodeEditorUIV2` üzerinde `Gameplay/Logic` domain'i: olay → koşul ağacı → aksiyon zinciri görsel grafiği ve Playtest sırasında tetiklenen kuralların canlı parlaması. |
| `HudCanvasEditorUI.h/.cpp` | Alt çekmece sekmesi: 2D `HUDCanvas` yerleşim önizleme, ankraj kılavuzu, taşıma, boyutlandırma ve canlı Blackboard veri bağlama. |
| `LiveSimDebuggerUI.h/.cpp` | Alt çekmece sekmesi: Jolt/MPM/Gas/Hair/AS bütçe grafikleri, canlı `GameBlackboard` değer izleyici, olay/kural akış günlüğü ve 3D gizmo toggle'ları. |
| `AiActionCardUI.h/.cpp` | AI ajan dönüş özeti kartı: `CompositeSceneCommand` ile tek-tık `[Undo AI Turn]` (`Ctrl+Z` eşdeğeri) ve `observe.check_invariants` sonucunu gösteren "Test & Verify" rozeti. |

- **Şablon Durum Göçü (`RayTrophiStudio/source/include/Template/TemplateUiStateAdapter.h` + `src/Template/TemplateUiStateAdapter.cpp`):**
  - Eski `active_properties_tab` alanının yerine semantik `workspace_mode` ve `dock_preset` alanları getirilir; eski `.template.json` dosyalarındaki sekme adları yüklemede yeni 5 Workspace Mode değerine geriye dönük eşlenir.

---

## 6. Faz 5 — Game Design Çalışma Alanı ve HUD Düzenleme

**Kaynak paketi hazır, Windows kabulü bekliyor.** Game Design açıldığında
Game Editors mevcut alt dock'a yerleşir. Genişte sağ bağlam penceresi,
darda Inspector sekmesi kullanılır. `View → Game Tools → Reset Game Layout`
varsayılan yerleşimi yeniden uygular.

Game bağlamı sol raydan seçildiğinde viewport açık kalır. İlk kullanımda sağ
bağlamsal dock seçim ve özellikleri, alt editör ise HUD Canvas, Gameplay Rules
ve Live Debugger sekmelerini taşır. AI Action Card sağdaki araç grubundan
açılır. Game bağlamına dönüş kullanıcının son sekmesini ve panel boyutlarını
hatırlar. Bağlamdan çıkış önceki çalışma alanına döner.

1. **Varsayılan yerleşim ve ölçekleme.** İlk açılışta ve Game yerleşimi
   sıfırlandığında paneller mevcut dock alanlarına yerleşir. Geniş pencerede
   sağ panel özellikleri açık gösterir. Dar pencerede sağ panel daraltılır
   veya tek araç görünümüne geçer. Ölçüler kullanılabilir alana ve UI
   ölçeğine göre hesaplanır. Kullanıcının taşıdığı veya yeniden boyutlandırdığı
   paneller korunur.
2. **HUD yazımı.** Tuvalde hedef ekran oranı, güvenli alan, hizalama ve
   ankraj görünür. Önizleme ekrana sığar, sürükleme ve boyutlandırma hedef HUD
   koordinatlarında kaydedilir. Yazı boyutu, hizası, metin kaydırma ve
   Blackboard bağlamaları seçili öğenin özelliklerinde düzenlenir.
   Canlı önizleme ile Playtest aynı yerleşim hesabını kullanır.
3. **Ortak işlemler.** Düzenleme ve doğrulama mevcut HUD servisinde
   birleştirilir. Yeni işlemler Studio UI, Python ve IPC tarafından aynı
   doğrulama ve hata davranışıyla kullanılır. Eski HUD belgeleri açılır.
4. **Mesajlar.** Toast öğesinin `message` alanı `fade_in_s`, `fade_out_s`,
   `slide_y` ve `entry_scale` destekler. Yayın süresi `hud.toast` veya
   kural eyleminin `duration_s` alanından gelir. Üç saniyelik editör
   oynatma/sürükleme örneği aynı çalışma zamanı hesabını kullanır.
   IPC `hud.status` ve Python `rt.hud.status` üzerinden `canvas_size` ile
   birlikte `message_time_s` (0–3) gönderildiğinde `preview[].message_pose`
   döner. `text_align` ve `text_wrap` `hud.set_widget` ile kaydedilir.

**Kabul** için dar ve geniş Studio pencerelerinde, %100 ve %150 UI
ölçeğinde Game bağlamına giriş, çıkış ve geri dönüş sınanır. Eski kaydedilmiş
bir dock düzeni ve ilk açılış ayrı ayrı denenir. HUD metni yazma, sürükleme,
boyutlandırma ve canlı bağlama 16:9 ile 4:3 önizlemelerinde Playtest ile
karşılaştırılır. Viewport istatistikleri dock içindeki ve yüzen panellerin
arkasında kalır. Yeni HUD işlemleri IPC ve Python üzerinden doğrulanır.

---

## 7. Özet ABI / Derleme / Doğrulama Matrisi

### 7.1 Derleme ve Shader Dağıtım Matrisi

| Faz | C++ Derleme Türü | Etkilenen Paylaşılan Header / ABI | Shader Değişiklikleri ve Dağıtım Hedefleri |
|---|---|---|---|
| **Faz 1** | **1× TAM** (başlangıç header'ları), sonra **ARTIMLI** | `JoltWorld.h`, `PlayerThirdPersonController.h`, `GameRuntime.h`, `RtApi.h` (`AJAN_KOORDINASYON.md` §2'ye yazılır) | Yok (mevcut shader seti korunur). |
| **Faz 2** | **1× TAM** (`RuntimeSceneViewer.h` / `GameRules` / `Stylize`), sonra **ARTIMLI** | `GameRules.h`, `GameDesign.h`, `IBackend.h` (Stylize compute arayüzü) | Yeni `stylize_post.comp` → `compile_shaders.ps1` + `player_shader_manifest.json` → `source/shaders/`, `x64/Release/shaders/`, `dist/RayTrophiPlayer/shaders/`, `x64/Release/shaders_vk11/` (+ Android `stage_player_android_assets.py`). |
| **Faz 3** | **1× TAM** (`VulkanBackend.h`, `SkinnedAsScheduler`, `RtApi.h`), sonra **ARTIMLI** | `VulkanBackend.h` (per-BLAS dirty + motion history buffer), `RtApi.h`, `player_shader_manifest.json` (`HardwareRT` koşullu grubu) | `skinning.comp`, `material_preview.vert`, `raygen.rgen` (+ Tier 1/2 adaptasyon shader'ları) → `spirv-val` + 4 hedef klasör; `amd_fidelityfx_vk.dll` opsiyonel kopyalama. |
| **Faz 4** | **TAM Windows Studio + Player** (toplu kapanış) | `TriangleMesh.h`, `RtApi.h`, `RtApiGame.h`, HUD ve oyun/simülasyon başlıkları. Kabul sırası `NEXT_BUILD_CHECKS.md` içinde. | Yok. |

### 7.2 Faz Bazlı Canlı Kabul ve CI Doğrulama Matrisi

| Faz | Otomatik Statik / Şema Kontrolü | Canlı IPC & Player Kabul Testleri | Geçiş Kriteri |
|---|---|---|---|
| **Faz 1** | `python scripts/audit_ipc_capabilities.py`, `python scripts/gen_ipc_descriptors.py --check`, `python scripts/audit_player_includes.py` | **Windows Studio + Player temel PASS:** `rt_game_virtual_input_ipc.py` (`--player`), `rt_observe_spatial_ipc.py` (`--player`); ayrıca canlı baseline'da `shared_physics_world=True`, `owned_colliders=1`, `observe.check_invariants ok=True`, `0` ihlal ve `0` kırık tarif kaydedildi. **Planlanan fakat bu ağaçta bulunmayan ayrı testler:** `rt_game_jolt_unified_ipc.py`, `rt_game_bot_playtest_ipc.py`, `rt_observe_invariants_ipc.py` (eksiklik PASS sonucu değildir; test eklenmesi ayrı iştir). | Tek `JoltWorld` çarpışma/trigger, odaksız bot playtest, tüm `observe.*` uçları PASS, `0` kırık tarif. |
| **Faz 2** | `test_player_include_audit.py`, `test_localization_catalogs.py`, `stylize_post.comp` `spirv-val` + `malioc` | `scripts/test/rt_game_rules_v2_hud_ipc.py` (`--player`), `scripts/test/rt_game_studio_systems_bridge_ipc.py` (`--player`), mevcut Minik Dünya regresyonları (`rt_game_input_bindings_ipc.py`, `rt_game_synthetic_audio_ipc.py`) | Python olmadan `Rules v2` + Blackboard + `HUDCanvas`, su/foliage/MSF/IK köprüleri ve `Stylize` GPU compute PASS; eski `.rtp` sahneler bozulmaz. |
| **Faz 3** | `compile_shaders.ps1 -ValidateOnly`, `audit_vulkan_feature_tiers.py`, `gen_ipc_descriptors.py --check` | Render/AS testleri Studio veya Player kapsamına göre çalıştırılır; **`rt_blueprint_prefab_ipc.py` ve `rt_blueprint_yaml_ipc.py` yalnız Windows Studio'dur** (Player seçeneği yok). `rt_render_presentation_tiers_ipc.py` ve `rt_phase3_rt_fsr_motion_ipc.py` Player varyantıyla; `rt_skinned_as_budget_ipc.py` Studio'da. | Tier 0'da `rayfusion.tlas.recorded_refresh == 0`; Tier 1/2'de bütçeli AS + hayaletlenmesiz SVGF/FSR 3.1; Studio `WorldBlueprint` + `batch` v2 atomik rollback PASS. |
| **Faz 4** | `test_template_manifest_contract.py`, `audit_ipc_capabilities.py` | `scripts/test/rt_ui_engine_v2_smoke_ipc.py`, taşınabilir paket testi (`scripts/package_player.ps1` → `dist/RayTrophiPlayer`) | 5 Motor Modu, `Play/Pause/Step/Eject`, `Ctrl+K` Intent Bar, AI Undo kartı ve temiz klasör Player paketi PASS. |
