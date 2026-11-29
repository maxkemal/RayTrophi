# RayTrophi Oyun Motoru v2 — Ana Mimari Tasarımı

> **Durum:** AKTİF — 2026-11-28: oyun motoru v2 hedef mimari otoritesi (tek JoltWorld, Studio sistemlerinin sıfır-tekrarlı entegrasyonu, Player ayrımı, AI-first üretim); faz uygulaması ve kabul durumu GAME_RUNTIME_ROADMAP.md ile TECH_PLAN'dadır.

Güncelleme: 2026-11-28. Bu belge, RayTrophi'nin mevcut Studio sahne/simülasyon/render altyapısını sıfır kod tekrarıyla tam bir **oyun motoruna**, bağımsız **Player** çalışma zamanına ve **AI-öncelikli (AI-first)** üretim platformuna dönüştüren hedef mimari otoritesidir.

---

## 1. Belge Rolü ve Yol Haritası İlişkisi (Diğer Ajanlar İçin Net Kılavuz)

Paralel çalışan ajanların (Codex, Claude Code, Antigravity) birbirinin otorite alanını ezmemesi ve canlı durum ile hedef tasarımı karıştırmaması için belge hiyerarşisi aşağıdaki gibi ayrılmıştır:

| Belge | Rolü ve Otorite Alanı |
|---|---|
| [GAME_RUNTIME_ROADMAP.md](GAME_RUNTIME_ROADMAP.md) | **Canlı durum otoritesi:** Aktif fazlar, Windows/Android canlı kabul kayıtları, kabul sahneleri ve ajanlar arası devir (handoff) panosu. |
| [GAME_ENGINE_V2_ARCHITECTURE.md](GAME_ENGINE_V2_ARCHITECTURE.md) *(bu belge)* | **Hedef mimari otoritesi:** Oyun Motoru v2'nin çekirdek çalışma zamanı, sistem entegrasyonu, render katmanları, UI/UX ve AI-first üretim tasarımı. |
| [GAME_ENGINE_V2_TECH_PLAN.md](GAME_ENGINE_V2_TECH_PLAN.md) | **Teknik uygulama planı:** Faz 1–4 düzeyinde somut C++/header modül sınırları, `rtapi`/IPC şemaları, shader hedefleri, RTP veri şeması ve doğrulama ölçütleri. |
| [RAYTROPHI_PLAYER_PLAN.md](RAYTROPHI_PLAYER_PLAN.md) & [PLAYER_PACKAGING.md](PLAYER_PACKAGING.md) | **Bağımsız Player sınırları ve dağıtım:** Player çalışma zamanı kısıtları, taşınabilir paket yapısı ve platform derleme/paketleme kuralları. |
| [TEMPLATE_HUB_UX_ROADMAP.md](TEMPLATE_HUB_UX_ROADMAP.md) | **Başlangıç ve şablon UX ilkeleri:** Viewport-first yerleşim, büyük kalıcı raf yasağı, sol bağlam rayı / sağ bağlamsal dock / alt editör yapısı ve UI/Script/IPC paritesi. |
| [AJAN_KOORDINASYON.md](AJAN_KOORDINASYON.md) | **Paralel ajan koordinasyon kanalı:** Paylaşılan dosyalarda §1 sahiplik kaydı, §2 derleme/arayüz kırılma notları, §3 bekleyen derlemeler, §4 iş bölümü. |

**Kural:** Canlı test sonucu ve mevcut teslim durumu için her zaman [GAME_RUNTIME_ROADMAP.md](GAME_RUNTIME_ROADMAP.md) esas alınır; yeni mimari kararlar ve modül sınırları için bu belgeye, satır/dosya bazlı görev kırılımı için [GAME_ENGINE_V2_TECH_PLAN.md](GAME_ENGINE_V2_TECH_PLAN.md) belgesine başvurulur.

---

## 2. Temel Mimari İlkeler

1. **Tek Geometri Otoritesi:** Kanonik sahne geometrisi her zaman düz (flat) `TriangleMesh` / DNA SoA temsilidir. Yeni oyun, fizik, kırılma veya AI üretim özellikleri bu düz veri yolunu doğrudan okur ve mutasyona uğratır; per-face `Triangle` facade koleksiyonları sahne kaynağı veya yetkili durum olarak kullanılamaz.
2. **Tek Fizik, Tek Oturum, Tek Çalışma Zamanı:** İkinci bir fizik dünyası, ikinci bir varlık (entity) sistemi veya ikinci bir oyun döngüsü açılmaz. Studio Playtest ve bağımsız Player, aynı `AppRuntime` kare döngüsünü çalıştırır. Davranış farkı oluşturan gizli `#ifdef RT_PLAYER` kırpmaları yerine, açıkça tanımlanmış donanım/kalite katmanları ve özellik yetenek bayrakları kullanılır.
3. **Tam Yüzey Paritesi (`rtapi = rtipc = rt.*`):** Kullanıcı arayüzü, Python betik API'si (`rt.*`) ve harici IPC kanalı (`rtipc`) istisnasız aynı `rtapi` çekirdek servislerini çağırır. UI'a özel iş mantığı veya bağlayıcı (binding) içinde çoğaltılmış mantık yazılmaz; bir özellik ancak Script, IPC, doğrulama/hata semantiği ve testleriyle birlikte tamamlanmış sayılır.
4. **AI-Öncelikli Üretim (AI-First):** Yapay zekâ ajanları tek tek 100+ mikro RPC çağrısı yapmak yerine bildirimsel `WorldBlueprint` şeması, parametrik prefab kütüphanesi ve deterministik otonom playtest botuyla dakikalar içinde baştan sona doğrulanmış oynanabilir sahne üretebilmelidir.
5. **Sıfır-Tekrarlı Sistem Yeniden Kullanımı:** Studio içinde halihazırda çalışan Jolt fizik, birleşik Vulkan simülasyon domainleri, terrain/su/rüzgar sistemleri, `SimulationNodeGraph`, `MaterialNodesV2`, `FractureGenerator`, `Hair/Groom`, `RigIK`, `Atmosphere/Weather` ve `AudioSynthesis` çekirdekleri doğrudan oyun çalışma zamanına bağlanır.

---

## 3. Çekirdek Oyun Çalışma Zamanı Mimarisi

Mevcut prototip aşamasında kazanılan `GameRuntime`, `GameSession`, `GameRules` ve RTP `game_design` taşıma hattı korunarak aşağıdaki dört yapısal yükseltme ile tam oyun motoru çekirdeğine dönüştürülür:

### 3.1 Tek `JoltWorld` Otoritesi

- `PlayerThirdPersonController::collision_world_` (sınırlı 16-body dünyası) ile `SceneData::rigid_body_system`'in ayrı fizik dünyaları tek bir paylaşılan `JoltWorld` örneğinde birleştirilir.
- Oyuncu kontrolcüsü (`JPH::CharacterVirtual`), dinamik rijit cisimler, araçlar, eklemli yapılar (kapı, kaldıraç, köprü) ve arazi aynı çarpışma katmanları (`ObjectLayer` / `BroadPhaseLayer`) içinde birbirini görür; böylece hareketli kapı çarpışması, dinamik kutu itme ve terrain üzerinde yürüme tek fizik adımında çözülür.
- Mevcut `sampleContacts` tabanlı AABB yaklaşımı kaldırılarak Jolt `Sensor` (Trigger hacimleri) ve Jolt `ContactListener` / `ContactEvent` köprüsüne taşınır; giriş (`zone.enter`), çıkış (`zone.exit`) ve fiziksel çarpışma (`physics.impact`) olayları deterministik fizik adımından tek kez üretilir.

### 3.2 Hafif Entity / Component Modeli

- (2026-11-29: kapalı enum kaldırıldı; etkileşim türleri artık `Game::registry()` sağlayıcıları, oyunlar modül — `docs/dev/GAME_MODULE_BOUNDARY.md`.) `nodeName` string eşleştirmesine ve `InteractionTarget::Kind {Balloon, Door}` kapalı enum'ına dayalı yapı yerine, düz `TriangleMesh` / sahne düğümlerine kararlı `EntityId` üzerinden bağlanan hafif, veri-odaklı bileşen modeli getirilir:
  - `Interactable`: Etkileşim yarıçapı, bakış konisi, istem metni, bekleme süresi, eylem tipi (veri-odaklı; yeni etkileşim türü için C++ enum genişletmesi gerekmez).
  - `TriggerVolume`: Jolt `Sensor` tabanlı küre/kutu/kapsül tetikleyici (oyuncu, fiziksel cisim veya etiket filtresi).
  - `Mover / Constraint`: Jolt `Hinge` / `Slider` / `SixDOF` / `Fixed` veya kinematik eğri sürücüsü (kapı, asansör, köprü, sarkaç).
  - `PhysicsBody`: Statik, dinamik veya kinematik rijit cisim, kütle, sürtünme, sekme ve çarpışma katmanı.
  - `AudioEmitter`: Konumsal sentetik tarif (`AudioSynthesis`), tek-seferlik efekt veya sürekli döngü kanalı.
  - `AnimDriver`: `AnimationNodeGraph` parametre bağları ve `AnimationController::setEventCallback` olay köprüsü.
  - `SimCoupling`: Birleşik simülasyon domainleriyle çift yönlü kinematik/itme/tehlike eşleşmesi.
- Geriye dönük uyumluluk için mevcut RTP `interaction_targets` ve `game_design` kayıtları yükleme sırasında otomatik olarak bu bileşenlere yükseltilir.

### 3.3 Genelleştirilmiş `Game::Rules v2` & Blackboard

- Mevcut 4 sabit kiosk durumu ve 11 olay / 6 aksiyon sınırından çıkılır.
- **Blackboard (Değişken Deposu):** Global, sahne ve varlık (entity) kapsamlı tip-güvenli değişkenler (`int`, `float`, `bool`, `string`, `vec3` — ör. `score`, `health`, `keys_collected`, bayraklar ve zamanlayıcılar `timers`).
- **Bileşik Koşullar:** Olay filtreleri ve Blackboard ifadeleri üzerinde `AND` / `OR` / `NOT` ağaçları, sayısal karşılaştırmalar ve durum makineleri.
- **Aksiyon Zincirleme ve Gecikme:** Sıralı ve gecikmeli (`delay_ms`) aksiyon zincirleri, döngü/tekrar koruması (cooldown), prefab spawn/despawn, animasyon tetikleme, fizik dürtüsü, ses ve simülasyon komutları.
- **Python Gerektirmeyen Yürütme:** Tüm kural ve durum grafiği C++ içinde deterministik olarak değerlendirilir; böylece bağımsız PC ve Android Player'da Python yorumlayıcısı olmadan birebir aynı oyun mantığı çalışır.

### 3.4 Prefab, Spawn, Sahne Geçişi ve Oyun İçi `HUDCanvas`

- **Prefab & Runtime Spawn:** Parametrik `.rtprefab.json` varlıkları sahne çalışırken örneklenebilir (`entity.spawn`) ve yok edilebilir (`entity.despawn`); pooling ile kare süresi sıçramaları önlenir.
- **Sahne Geçişi:** Kural aksiyonu üzerinden başka bir `.rtp` sahnesine geçiş (`scene.load`) sırasında Blackboard kalıcı değişkenleri (ör. envanter, skor, kontrol noktası) korunur.
- **Oyun İçi `HUDCanvas`:** RTP içine gömülen veri-bağlı JSON HUD katmanı (`Text`, `ProgressBar`, `InteractionPrompt`, `Crosshair`, `Button`). Blackboard değişkenlerine tek yönlü veri bağlama (`{health}`, `{score}/10`) ve dokunmatik/fare tıklama olaylarıyla Studio Playtest ile PC/Android Player'da birebir aynı şekilde çizilir.

---

## 4. Mevcut Studio Sistemlerinin Oyun Motoruna Sıfır-Tekrarlı Entegrasyonu

Studio'da halihazırda geliştirilmiş olan fizik, çevre, simülasyon, karakter ve atmosfer sistemleri ayrık editör araçları olarak kalmaz; ortak çalışma zamanı köprüleriyle doğrudan oynanışa katılır:

| Sistem Alanı | Mevcut Studio Altyapısı | Oyun Motoru v2 Entegrasyonu |
|---|---|---|
| **Jolt Fizik** | Studio ve Player'da zaten derli Jolt çekirdeği | `HeightFieldShape` (Terrain), `CharacterVirtual`, `Constraints` (`Hinge`/`Slider`/`6DOF`/`Fixed` — fiziksel kapı, kaldıraç, köprü), `Ragdoll` (`SkeletonMapper`), `Vehicle` (`WheeledVehicleController`), `Sensor` (Trigger), `SoftBody/Cloth`. |
| **Terrain, Su & Foliage** | `TerrainObject::heightmap`, `sampleSplatChannel`, `sampleAnalysisField`, `FoliageWindSystem::update`, `RiverSpline::sampleHydraulics`, `WaterSurface` | Heightmap doğrudan Jolt `HeightFieldShape` üretir. `Ice`/`Wetness`/`Flow`/`SnowDepth` analiz kanalları karakter sürtünmesi, hareket hızı ve ayak sesi materyalini belirler. `FoliageWindSystem::update` Player'da etkinleştirilir ve oyuncu/cisim çimen eğme alanı beslenir. Player'daki `WaterSystemHost` engeli kaldırılarak `RiverSpline::sampleHydraulics` + `WaterSurface` üzerinden gerçek yüzme/kaldırma kuvveti (buoyancy) sağlanır. Runtime krater ve kazı işlemleri hem terrain'i hem `HeightFieldShape` dilimini günceller. |
| **Birleşik Domain & Simülasyon** | Matter / Fluid / Gas / MPM / DEM / MSF çekirdekleri ve `SimulationComputeVulkan` (CUDA gerektirmeyen 100+ SPIR-V Vulkan çekirdeği) | Oyuncu kapsülü ve dinamik Jolt cisimleri otomatik `KinematicColliderSource` olarak domaine aktarılır; akışkan/gaz sürüklemesi ve kaldırma itmesi Jolt gövdelerine geri uygulanır. `Game::Rules` aksiyonları (`sim.emit_burst`, `sim.set_force_field`, `msf.ignite`) ve tehlike/temas olayları (`hazard.fire`, `fluid.submerged`, `structure.melted`) ile ateş/su/buz doğrudan oyun mekaniği olur. |
| **Node Generatorlar & Fracture** | `SimulationNodeGraph`, `MaterialNodesV2`, `FractureGenerator` | `SimulationNodeGraph` çalışma zamanında `SimCommand` üretir. `MaterialNodesV2` (`MaterialProgram`) Blackboard/kural üzerinden runtime uniform güncellemeleri (ıslanma, yanma, enerji nabzı) alır. Player'daki `fracture_recipes` engeli kaldırılarak ön-kırılmış shard ve cluster yapıları fiziksel darbeyle parçalanır. |
| **Hair / Groom & Karakter / IK** | `VulkanViewportBackend` `hairLinePipeline` + `hair_expand.spv` + Verlet dinamiği, `AnimationNodeGraph`, `RigIK`, `AnimationController::setEventCallback` | Player'daki `hair.grooms` engeli kaldırılarak tüy/saç Verlet dinamiği aktif edilir. `AnimationNodeGraph` hız/durum/nişan parametreleri doğrudan karakter kontrolcüsünden beslenir; `RigIK` (Foot/Aim/Reach IK) arazi ve etkileşim hedeflerine uyum sağlar; `AnimationController::setEventCallback` (`anim.footstep`) zemin analiz kanalına göre ayak sesi ve toz parçacığı tetikler. |
| **Atmosfer, Akustik & Stylize** | Atmosfer/iklim/yıldırım, lens yağmuru, konumsal akustik, `StylizeCore` | `weather.set_climate`, `weather.trigger_lightning`, `light.set`, `camera.set_lens_weather`, `audio.emit_signal` aksiyonları ve `weather.lightning_strike` olayı kural sistemine açılır. `StylizeCore` CPU dar boğazından çıkarılıp Vulkan compute aşamasına taşınır ve tüm render katmanlarında son-işlem olarak çalışabilir. |

---

## 5. Donanım Kapılı Render Sunum Katmanları

Studio Playtest ve bağımsız Player aynı sahne ve materyal verisini kullanır; fark yalnızca GPU yeteneğine ve kullanıcı/proje profiline bağlı **açık render sunum katmanlarından** gelir.

### 5.1 Üç Sunum Katmanı

| Katman | Hedef Donanım & Varsayılan | Çizim, Aydınlatma & Yükseltme Hattı |
|---|---|---|
| **Katman 0 — Fast Raster** | **Varsayılan** (PC, iGPU, Android) | `RayFusion + TAA`. **Katı Raster-Sıfır-AS Değişmezi (`needsRayFusionAS == false`)**: sıfır BLAS/TLAS VRAM ayrımı, sıfır skinning AS refit işlemi, sıfır RT pipeline kurulum ve dağıtım maliyeti. |
| **Katman 1 — Hybrid RayFusion RT** | Masaüstü donanım kapılı (`hasHardwareRT() && supportsRayQuery`) | `VulkanViewportBackend` + `PlayerSwapchainPresenter` üzerinde seçici `RayQuery` gölge, yansıma ve GI geçişleri + `RayFusion + FSR 3.1` (veya TAA fallback). |
| **Katman 2 — Full Vulkan RT** | Masaüstü yüksek/sinematik donanım kapılı (`HARDWARE_KHR`) | Tam Path-Traced Vulkan RT + `VulkanRealtimeDenoiser` (**SVGF**) + `VulkanFsrUpscaler` (**FSR 3.1**; `amd_fidelityfx_vk.dll` yoksa veya Windows dışı platformdaysa doğal çözünürlük SVGF/TAA fallback). CPU `m_tonemappedStagings` geri okuması yerine doğrudan `PlayerSwapchainPresenter` ile swapchain sunumu. |

### 5.2 Zorunlu AS ve Hareket Vektörü Koşulları

Katman 1 ve Katman 2'de her kare tüm iskeletli (skinned) karakterler için ağır BLAS/TLAS refit ve yeniden kurulum yapmak kare süresini patlatır; ayrıca eksik hareket vektörleri SVGF ve FSR 3.1'de şiddetli hayaletlenmeye (ghosting) yol açar. Bu nedenle aşağıdaki beş koşul zorunludur:

1. **Rig/Mesh Başına Kirli İzleme:** Global `m_rasterSkinGeneration` sayacı yerine her rig/mesh örneği için kemik matris dilimi hash'i tutulur; yalnızca poz değiştiren karakterlerin skinning ve AS güncellemesi tetiklenir.
2. **Mesafe / Frustum / Ekran-Boyutu Kapısı ve LOD:** Kamera görüş konisi (frustum) dışındaki, eşik piksel boyutunun altındaki veya uzak LOD seviyesindeki karakterlerde BLAS refit yapılmaz.
3. **Kare-Bütçeli (Time-Sliced) Zamanlayıcı:** Kare başına azami refit sayısı veya milisaniye bütçesi tanımlanır; bütçe dolduğunda arka plan karakterleri round-robin sırayla sonraki karelere dağıtılır.
4. **Host Drain'siz Asenkron Güncelleme:** `drainInteractiveViewportInFlight`, `drainInFlightTraces` ve senkron `endSingleTimeCommands` engelleri kaldırılır; çift tamponlu GPU bariyerli kuyruk kullanılır. `dispatchSkinningBatch` akışına periyodik `MODE_BUILD_KHR` (her 32 refit'te bir tam yeniden kurulum) eklenir ve indeksli/kaynaklı skinned vertex tamponu korunur.
5. **Ping-Pong Önceki Kare Skinned Vertex Tamponu:** Hem `raygen.rgen` hem de `material_preview.vert` mevcut durumda yalnızca rijit nesne dönüşümünden hareket vektörü üretir. SVGF zamansal birikimi ve FSR 3.1 hareket telafisinin animasyonlu karakterlerde hayaletlenme üretmemesi için `skinning.comp` çıktısından çift tamponlu (current/previous) per-vertex hız vektörleri üretilir.

---

## 6. Yeni Nesil Oyun Motoru UI/UX Mimarisi

[TEMPLATE_HUB_UX_ROADMAP.md](TEMPLATE_HUB_UX_ROADMAP.md) belgesindeki viewport-first, düşük görsel gürültü ve büyük kalıcı raf yasağı ilkeleri korunarak, Studio arayüzü 17 araç-odaklı (tool-modal) DCC sekmesinden (`PropSidebar`) **5 odaklanmış Motor Moduna** dönüştürülür.

### 6.1 Beş Odaklanmış Motor Modu

1. **`Scene / World`**: Sahne hiyerarşisi, `World / GameMode` ayarları, prefab yerleşimi ve kamera/ışık kurulumu.
2. **`Terrain & Env`**: Arazi şekillendirme, splat/analiz kanalları, nehir/su, bitki örtüsü/rüzgar ve atmosfer/hava durumu.
3. **`Lookdev & Hair/Paint`**: `MaterialNodesV2`, boya/decal katmanları, `Hair/Groom` düzenleme ve render katmanı önizlemesi.
4. **`Sim & Physics`**: Jolt rijit cisimler/eklemler/tetikleyiciler, kırılma ve birleşik Matter/Fluid/Gas/MPM/DEM/MSF domainleri.
5. **`Gameplay & UI`**: `Interactable`, `TriggerVolume`, `Game::Rules v2`, Blackboard değişkenleri, sentetik ses tarifleri ve `HUDCanvas`.

### 6.2 Beş Sabit Arayüz Bölgesi

- **Üst Play-First Transport & AI Intent Bar:** Tek tıkla `Play / Pause / Step / Eject` (canlı oynarken sahne durumunu inceleyip düzenleyebilme) kontrolleri, aktif render katmanı rozeti ve `Ctrl+K` ile açılan AI niyet çubuğu.
- **Kalıcı Sol Outliner:** Sahne varlıkları, prefab örnekleri ve `World / GameMode` kök düğümü tek hiyerarşide.
- **Viewport-First Sahne:** Baskın 3D görünüm alanı; seçime/moda bağlı 3D `Collider`, `TriggerVolume`, `Nav/Path` ve `Sim Domain` katmanları (gizmo/overlay).
- **Birleşik Sağ Entity/Component Inspector:** Sabit tip-özel büyük raflar yerine bileşen kartları, `[+ Add Component]` açılır menüsü ve boyama/arazi araçları için ince 44px fırça şeridi.
- **Alt Birleşik Çekmece (Bottom Dock):** Sekmeli olarak `Unified Graph` (`SimulationNodeGraph` / `MaterialNodesV2` / `AnimationNodeGraph` + `Gameplay/Logic` kural grafiği), `2D HUD Canvas Editörü` ve `Canlı Sim & Kural Debugger` (Blackboard izleme ve olay akışı).

### 6.3 AI-Yerel (AI-Native) Düzenleme Deneyimi

- **Bağlam Chip'leri:** Seçili nesneler ve 3D viewport üzerine bırakılan uzamsal pinler otomatik olarak AI istem çubuğuna bağlam chip'i olarak eklenir.
- **Tek Tıkla Geri Alınabilir AI Aksiyon Kartları:** AI ajanının ürettiği tüm sahne/kural/blueprint değişiklikleri tek `CompositeSceneCommand` işleminde gruplanır; kullanıcı kart üzerinden değişiklik özetini görüp tek tıkla geri alabilir (`Ctrl+Z`).
- **"Test & Verify" Rozeti:** Ajan otonom playtest'i tamamladığında kart üzerinde gözlenen hedef/invariyant geçiş durumu rozet olarak gösterilir.

### 6.4 `TEMPLATE_HUB_UX_ROADMAP.md` ile Uyumlu Evrim

| Durum | Kapsam |
|---|---|
| **Korunanlar** | Viewport-first açılış, sol bağlam rayı / sağ bağlamsal dock / alt çekmece iskeleti, şablon kartlarından doğrudan çalışabilir başlangıç ve tüm işlemlerin `rtapi` paritesi. |
| **Evrilenler** | 17 parçalı `PropSidebar` sekmesi 5 Motor Moduna sadeleşir; tekil Game Design formu bileşen tabanlı Inspector + Alt `Gameplay/Logic` & `HUDCanvas` editörüne evrilir. |
| **Yenilenenler** | `Play / Pause / Step / Eject` üst taşıyıcı, `Ctrl+K` AI Intent Bar, `World / GameMode` Outliner kökü ve canlı Blackboard/Kural debugger'ı. |

---

## 7. AI-First Oyun Üretim Mimarisi (150 Çağrıdan 5–15 Çağrıya)

Bir AI ajanının sıfırdan oynanabilir bir bölümü kurması, düzenlemesi ve doğrulaması için yüzlerce düşük seviyeli IPC çağrısı yerine yüksek seviyeli bildirimsel derleme ve otonom gözlem döngüsü kurulur:

### 7.1 `WorldBlueprint` v1 Bildirimsel Derleyici

- `blueprint.apply`, `blueprint.patch` ve `blueprint.export` işlemleriyle sahne yerleşimi, terrain/iklim profili, varlık bileşenleri, `Game::Rules v2` kuralları, Blackboard başlangıç değerleri, `HUDCanvas` ve prefab örnekleri tek bir JSON/YAML `WorldBlueprint` belgesinde tanımlanır.
- Derleyici tüm değişikliği tek bir `SceneCommand` işlemi altında uygular; geometriler, Jolt cisimleri ve GPU hızlandırma yapıları (BVH/AS) işlem sonunda **tek seferde** yeniden kurulur.

### 7.2 Tek Şemadan Üretilen API Paritesi ve `batch` v2

- `rtapi` işlem tanımları tek kanonik şema kaynağından beslenerek `rtipc` (C++/named-pipe) ve Python `rt.*` sarmalayıcılarında tam imza ve doğrulama paritesi sağlar.
- `RtIpcWorkflowRecipes.cpp` içindeki kırık veya eski metot eşlemeleri CI aşamasında otomatik şema doğrulamasıyla yakalanır.
- **`batch` v2:** Tek istek içinde sıralı adımlar, önceki adım çıktısından değişken yakalama (`$var` bağlama) ve herhangi bir adım başarısız olduğunda **atomik rollback** desteği sunar.

### 7.3 Otonom Playtest ve Gözlem Döngüsü

- **`VirtualInputQueue`:** `game.input_inject` (tuş bas/bırak, fare/bakış yönü, etkileşim) ve deterministik `game.bot_step` adımlarıyla harici betikler veya AI ajanları canlı oyuncuyu sürebilir; çıktı olarak zaman damgalı `Playtest Trace` üretilir.
- **Gözlem ve Doğrulama Primitifleri:**
  - `observe.spatial`: Oyuncu çevresi, görüş hattı, tetikleyici bölgeleri, çarpışma engelleri ve yakın varlık durumlarının yapısal özeti.
  - `observe.check_invariants`: "Oyuncu zeminin altına düşmedi", "Kural X tetiklendi", "Skor arttı", "Raster sıfır-AS değişmezi korundu" gibi deterministik doğruluk kontrolleri.
  - `observe.snapshot`: Kontrollü kamera açılarından hafif görsel/durum anlık görüntüsü.
  - `agent.get_diagnostics`: Fizik/simülasyon adım süreleri, kural tetiklenme günlüğü, ses/render uyarıları ve aktif bellek/AS durumu.

### 7.4 Parametrik Prefab Kütüphanesi ve Oynanabilir Şablonlar

- `assets/prefabs/` altında standartlaştırılmış `.rtprefab.json` kütüphanesi (fiziksel kapı, basınç plakası, toplanabilir nesne, kırılabilir engel, tehlike bölgesi, araç/platform vb.) tutulur.
- Başlangıç şablonları (`TEMPLATE_HUB_UX_ROADMAP.md` ile uyumlu) boş sahne yerine doğrudan oynanabilir `WorldBlueprint` çekirdekleri olarak sunulur; AI ajanları bunları `blueprint.patch` ile özelleştirip `game.bot_step` + `observe.check_invariants` ile doğrulayarak teslim eder.

---

## 8. 4 Fazlı Uygulama Özeti

Modül düzeyindeki API imzaları, RTP şema alanları, shader hedefleri ve faz bazlı kabul testleri için [GAME_ENGINE_V2_TECH_PLAN.md](GAME_ENGINE_V2_TECH_PLAN.md) esas alınır; üst düzey mimari ilerleyiş dört fazda özetlenir:

| Faz | Odak Alanı | Temel Çıktılar |
|---|---|---|
| **Faz 1** | **Birleşik Çekirdek & Render Katmanı Temeli** | Tek `JoltWorld` + `CharacterVirtual` + `Sensor`/`ContactEvent`; hafif Entity/Component modeli; `Game::Rules v2` & Blackboard; Katman 0 sıfır-AS değişmezinin korunması ve Katman 1/2 donanım kapılı sunum + ping-pong skinned hareket vektörü altyapısı. |
| **Faz 2** | **Studio Sistemlerinin Oyun Bağlantısı & `HUDCanvas`** | Terrain `HeightFieldShape` + analiz kanalı sürtünme/sesi; `WaterSurface`/`RiverSpline` yüzme; `FoliageWindSystem`, `FractureGenerator`, `Hair/Groom` Player açılışı; Birleşik Domain (`KinematicColliderSource`, kural aksiyon/olayları); `AnimationNodeGraph` + `RigIK` + `HUDCanvas` v1. |
| **Faz 3** | **AI-First Üretim Hattı & Otonom Doğrulama** | `WorldBlueprint` v1 derleyicisi (`apply`/`patch`/`export`); tek şemadan `rtapi = rtipc = rt.*` paritesi ve `RtIpcWorkflowRecipes.cpp` CI doğrulaması; `batch` v2; `VirtualInputQueue` (`game.input_inject`, `game.bot_step`), `observe.*` primitifleri ve `assets/prefabs/*.rtprefab.json`. |
| **Faz 4** | **Yeni Nesil Motor UI/UX & Paketli Kabul** | 5 Motor Modlu birleşik Inspector ve 44px fırça şeridi; `Play/Pause/Step/Eject` + `Ctrl+K` AI Intent Bar + geri alınabilir AI Aksiyon Kartları; `Gameplay/Logic` & `2D HUD Canvas` alt editörleri; `StylizeCore` Vulkan compute geçişi; Studio Playtest + PC/Android Player çapraz kabulü. |
