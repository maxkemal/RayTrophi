# Birinci şahıs karakter kontrolcüsü — çekirdek yetenek planı

> **Durum:** AKTİF — 2026-12-09: F0–F2 commit 795053db; F3–F6 DERLENDİ + CANLI PASS (commit yok). F6 view-model 15/15; gözle kontrol (titreme/duvar/gölge) ERTELENDİ — sonraki fazda kaliteli asetli (üretilecek ya da Mixamo vb.) test sahnesiyle; liste `NEXT_BUILD_CHECKS.md` F6 madde 3–4.

**Devir notu (2026-12-09, F6 sonu):** View-model = `first_person.view_model{object,offset,rotation_deg,fov_deg,
depth_scale}` (`ViewModelConfig`). Shader/backend DEĞİŞMEDİ: nesne her kare kamera uzayında yerleşir, iki doğrusal
dönüşümle — ayrı FOV = kamera uzayında x/y ölçeği `tan(kam/2)/tan(vm/2)`, duvara gömülmeme = göze doğru düzgün
küçültme `depth_scale` (aynı görüntü, birkaç cm uzakta). Dünya konumu tek ve tutarlı → raster, RayFusion, Vulkan RT,
TAA hareket vektörü, RT gölge/yansıma derinlik geri kurulumu hepsi aynı geometriyi görür. `prepareViewModel()` parçaları
(tam ad ya da `<object>_` önekli mesh'ler) ilk parçanın kökü etrafında düzenini koruyarak toplar, `camera_relative =
T(offset) R local base⁻¹` önceden hesaplanır; `updateViewModel()` kamera yazıldıktan SONRA (aynı tick; ★ `prepare()`'de DEĞİL — Playtest Stop anlık görüntüsü prepare sonrası alınır) `current = C K
camera_relative` yazar → `actor` → `g_gpu_refit_pending` (balon/karakter gövdesiyle AYNI hafif yol: raster değişen
örnek yüklemesi + RayFusion yalnız-TLAS asenkron yeniden kurma; tam TLAS yalnız Rendered modda). Işın görünürlüğü
kamera-yalnız (gölge düşürmez, alır); `reset()` dönüşümü ve bayrakları geri yükler. Durum `view_model{object,active,
pieces,camera_only,near_m,fov_ratio,depth_scale}`. Doğrulama: nesne aynı zamanda collider ya da karakter parçası olamaz.

**Devir notu (2026-12-08, F5 sonu):** Girdi eylemleri `fire/aim/reload` (`PlayerInputBindings.h`, fare `fire_mouse`/
`aim_mouse` varsayılan none, reload varsayılan R; pad RT/LT/X → `GamepadSnapshot` tetik + X). Ayar `fire{range,cooldown_s,
automatic}` (range 0 = kapalı), `aim{fov_deg,transition_s,look_scale}` (fov 0 = yakınlaştırma yok). Atış `tick()` sonunda,
kamera yazıldıktan SONRA `updateFire()` → `fireShot()`: ışın `steady_eye_`→`steady_target_` (bob/sarsıntı nişanı oynatmaz),
`JoltWorld::raycast`, ad `bodyName()` (önce `owned_collider_names_`, sonra `RigidBodySystem::sourceNameForHandle`).
★ Kontrolcü çarpıştırıcıları artık NESNE BAŞINA ayrı statik gövde (önceden tek birleşik gövdeydi → isabetin adı
yoktu). Olaylar `postAt()`: `character.fire` (target=atıcı, other=isabet), `character.hit` (target=isabet nesnesi,
value=mesafe), `character.aim` 1/0, `character.reload`. Hasar çekirdekte DEĞİL: kural `character.hit → entity.damage
{entity:"$target"}`. Nişan `updateAim()` karışımı → `applyAimFov()` (taban `base_fov_` = hazırlıktaki FOV) ve `look()` ölçeği.
Durum `fire{...,last{...}}`, `aim{...}`. IPC `game.input_inject` fire/aim/reload.

**Devir notu (2026-12-08, F4 sonu):** Kamera efektleri `writeCameraWithEffects` içinde, sabit pozun ÜSTÜNE:
bob (faz `stepCharacter`'da yer mesafesiyle, çizimde `accumulator_` ile lerp; ağırlık yatay hız / move_speed),
iniş çöküşü (`land_dip_time_`, inişte başlar), sarsıntı (`Game::CameraShake::sample`, kare başına bir kez). Hiçbiri
yoksa düz `writeCamera` — F1 pozu bit-aynı. `steady_eye_/steady_target_` etkileşim ışınını besler (efekt aktifken).
`reset()` sarsıntıyı da temizler. Sarsıntı çekirdekte, oyun adı yok; kural aksiyonu `camera.shake`, IPC
`game.camera_shake`.

**Devir notu (2026-12-08, F3 sonu):** Bayraklar YENİ bir alan değil, instance mask baytı: kayıt
`include/Backend/ObjectRayVisibility.h` (ada bağlı tablo, `maskForNode`, `packRasterFlags`; yalnız başlık, .cpp yok).
Vulkan RT: yeniden kurmada `VulkanRT::applyRayVisibilityMasks` (updateGeometry + ekleme), anlık değişimde
`setVisibilityByNodeName` maskeyi tablodan okur. Raster: 4 örnek oluşturma noktası `maskForNode`, 4 yükleme noktası
`packRasterFlags` → vertex shader'larda col1.w/col2.w. Derinlik ön geçişi ayrı varyant `material_preview_depth_prepass`.
API `Api/RtApiRayVisibility.h` (`setObjectRayVisibility`/`getObjectRayVisibility`, RtApiObjectVisibility.cpp), IPC
`scene.set_ray_visibility`/`get_ray_visibility`, Python `rt.scene.*`, outliner sağ tık, proje `object_ray_visibility`,
yeniden adlandırma taşır. Kontrolcü `FirstPersonBody {Hidden, Visible, ShadowOnly}`; ShadowOnly önceki bayrakları
`shadow_only_meshes_`'te saklar, `reset()` geri yükler.

**Devir notu (2026-12-08, F1+F2 sonu):** Görünüm `CharacterView {ThirdPerson, FirstPerson}` (`view`), FP ayarları
`FirstPersonViewConfig` (`first_person{eye_height, crouch_eye_height, fov_deg, pitch_min_deg, pitch_max_deg, body}`), gamepad
`GamepadLookConfig` (`gamepad{...}`). FP kamera `updateFirstPersonCamera()`; göz yüksekliği `eye_height_` çömelmede
`crouch_transition_s` ile karışır. Çömelme `stepCrouch()` → `JoltWorld::setCharacterCapsule(r, h, must_fit)` (kalkış must-fit,
başarısızsa `crouch_blocked_`). Coyote: `JoltCharacterStep::allow_air_jump`; tampon: `jump_timer_`. Olaylar `post()` →
`Game::postEvent` (`character.jumped/landed/crouched/footstep`). Gamepad `Game::primaryGamepad()` (InputMap) ile okunur,
`pollGamepad()`. Göreli fare tek kapı: `wantsRelativeMouse()` (Player + Studio). Studio Playtest FOV'u saklayıp geri yükler.
Ayar birleştirme (`PlayerGameSettings`) artık `merge_patch` (iç içe nesneler).

**Devir notu (2026-12-08, F0 sonu):** `Core/PlayerCharacterController.{h,cpp}` (git mv). Motor + bakış + girdi sınıfta; kamera
`updateCamera()` → `updateThirdPersonCamera()` dağıtımı, durum `ThirdPersonRigState third_person_rig_`, ortak `writeCamera()` ve
`interpolatedFeet()`. F1 burada `FirstPersonRigState` + `updateFirstPersonCamera()` ekler. Config okuyucuları (`scalar/flag/text/names/vector`)
tip denetimli. Panelde artık her `controller.configure` alanı var. Göç betiği `scripts/dev/migrate_character_controller.py`.
Bilinen ön-var sorun: `gen_player_android_cmake.py --check` "expected Studio setting not found (python include)" diyor — bu partiden değil.

## 0. Hedef ve sınır

Birinci şahıs hareket ve bakış **motorun çekirdek yeteneği** olacak; FPS'e, silaha ya da tek bir oyuna ait değil.
Bir yürüme simülatörü, bulmaca oyunu, korku oyunu ya da FPS aynı kontrolcüyü kullanır.

**Kapsamda:** kapsül hareketi, göz kamerası, fare/gamepad bakışı, eğilme, hızlanma/sürtünme/hava kontrolü,
gövdenin görünürlüğü, iniş/zıplama olayları, kamera hissi (sallanma, iniş çökmesi).

**Kapsam dışı (CLAUDE.md §9 — modül ya da sonraki plan):** silah, ateş, nişan, şarjör, cephane, view-model
geçişi, geri tepme. Ateş/nişan gibi eylemler kontrolcünün değil **Input Map**'in eylemleridir; kontrolcü
yalnızca hareket ve bakışı bilir. View-model ayrı bir render planıdır (§9).

## 1. Bugünkü durum (2026-12-08 kod okuması)

- `AppRuntime::PlayerThirdPersonController` (`include/Core/PlayerThirdPersonController.h`) zaten çekirdekte ve
  oyun bilmiyor. Süreç çapında tekil (`thirdPersonController()`); Player (`RuntimeFrameStep` →
  `Game::tickPlayerController`) ve Studio Playtest (`GameRuntime.cpp` `prepareStudioPlayer` /
  `tickStudioPlayer`) aynı nesneyi sürer.
- Hareket: Jolt `CharacterVirtual` (`JoltWorld::createCharacter/stepCharacter`), 60 Hz sabit adım + konum
  interpolasyonu (`kStep`, `accumulator_`). İstenen hız **anında** uygulanıyor (hızlanma/sürtünme yok).
  Kapsül boyunu değiştiren API yok (`SetShape` kullanılmıyor) → eğilme için JoltWorld'e ekleme gerekir.
- Kamera: yalnız omuz/yörünge (`updateCamera`), yumuşatma + kamera kolu küre taraması. Pitch `[-0.5, 0.65]`
  rad — birinci şahıs için dar. FOV'a dokunulmuyor.
- Bakış: SDL göreli fare `xrel * mouse_sensitivity`; gamepad sağ çubuk bakışı **yok** (InputMap çubukları
  yalnız modül eylemi üretiyor).
- Karakter **zorunlu** (`enabled` için `character`, `spawn`, `colliders` şart; Idle/Walk/Run klipleri şart).
- Ayarlar RTP `game_design.third_person_controller`; panel `GameDesignUI.cpp` `drawPlayerController`.
- IPC: ayrı metot yok; `game.session` `controller.status/configure`, `game.input_inject`
  (`move`, `look_delta`, `action` …), durum `virtualInputStatus()` (konum, yaw, pitch, on_ground, hız).
- ★ **Mevcut kural ihlali:** `jump_speed`, `gravity`, `capsule_*`, `max_slope_deg`, `step_height`,
  `ground_snap` IPC'den yazılabiliyor ama panelde yok (CLAUDE.md §1 "tersi de geçerli"). F0'da kapanır.
- Gövdeyi "kameradan gizle ama gölge düşür" diyen nesne bayrağı **yok**; `Hittable::visible` gölgeyi de siler.

## 2. Mimari kararı: tek kontrolcü, iki görünüm

Ayrı bir `FirstPersonController` sınıfı **yazılmaz**; hareket motoru, girdi, sabit adım, collider kurulumu,
etkileşim hedefi ve sanal girdi ortak olduğu için ikinci kopya hemen ayrışır (bu deponun bilinen arıza sınıfı).

```
PlayerCharacterController          (eski PlayerThirdPersonController)
 ├─ CharacterMotor                 Jolt kapsülü, sabit adım, hızlanma/sürtünme, eğilme, zıplama, olaylar
 ├─ LookState                      yaw/pitch, fare + gamepad + dokunma + sanal girdi, sınırlar
 ├─ ViewRig  ── ThirdPersonRig     mevcut yörünge kamera (davranış değişmez)
 │           └─ FirstPersonRig     göz kamerası, FOV, sallanma, iniş çökmesi
 └─ BodyPresenter                  karakter mesh'i (isteğe bağlı), klip seçimi, görünürlük modu
```

Config'e `view: "third_person" | "first_person"` alanı eklenir; birinci şahsa özgü alanlar `first_person {}`
altında, üçüncü şahsa özgü alanlar `third_person {}` altında toplanır, ortak alanlar kökte kalır.

**Ad değişikliği (CLAUDE.md §5, sessiz anlam değişikliği yok):** RTP anahtarı
`game_design.third_person_controller` → `game_design.character_controller`. Eski anahtar okununca açık
hata verilir (bugünkü `movement` reddi gibi), bir kerelik `scripts/dev/migrate_character_controller.py`
yerel RTP'leri çevirir. Sınıf/dosya adı `PlayerCharacterController`'a döner; `thirdPersonClipSlots`,
`RtApiObserveChecks` `third_person_spawn`, hata mesajları ve "Enable third-person" etiketi birlikte değişir.

## 3. Birinci şahıs davranışı (sözleşme)

| Konu | Davranış |
|---|---|
| Göz | `eye = interp(feet) + up * eye_height(t)`; `eye_height` ayakta `stand_eye_height` (1.65), eğilince `crouch_eye_height` (0.95) arasında `crouch_transition_s` ile yumuşar. |
| Yön | Kamera yönü doğrudan `yaw/pitch`'ten; **yumuşatma yok**, kamera kolu taraması yok. `facing = yaw` (karakter hep bakış yönüne döner). |
| Gecikme | Konum sabit adımla interpolasyonlu, **dönüş interpolasyonsuz**: render anında en son fare toplamı kullanılır. Fare olayı geldiği karede kameraya yansır. |
| Pitch | `pitch_min/max_deg` varsayılan −89/+89. Radyal dünyada (`radial`) `up` yerel çekimden. |
| FOV | `fov_deg` (varsayılan 75, dikey). Hazırlıkta sahne kamerasına yazılır, Playtest Stop'ta mevcut kamera geri yüklemesiyle eski değer döner. |
| Hareket | `ground_accel`, `ground_friction`, `air_accel`, `air_control` (0–1); `move_speed`, `run_speed`, `crouch_speed`. `ground_accel=0` → bugünkü anlık davranış (üçüncü şahıs varsayılanı değişmez). |
| Eğilme | Kapsül `crouch_height`'e iner (Jolt `CharacterVirtual::SetShape`). Kalkarken tavan testi: ayakta kapsül sığmıyorsa eğik kalır. `crouch_toggle` (bas-bırak ya da basılı tut). |
| Zıplama | Mevcut `jump_speed`; `coyote_time_s` (0.1) ve `jump_buffer_s` (0.1) ile kenar toleransı. |
| Gövde | `body: none | hidden | visible | shadow_only`. `none` = karakter mesh'i gerekmez (yalnız kapsül + kamera); klipler de gerekmez. |
| Olaylar | Genel olaylar oyun veriyolu üzerinden: `character.jumped`, `character.landed {fall_speed}`, `character.crouched {on}`, `character.footstep {foot, speed}` (adım mesafesine göre). Kurallar ses/efekt bağlar; çekirdek ses çalmaz. |
| Kamera hissi | `head_bob {amplitude, frequency}` ve `land_dip {scale, recover_s}`, varsayılan **kapalı**. Yalnız görünüme uygulanır, ateş/etkileşim ışını sallanmamış gözden çıkar. |

Etkileşim (`reach_distance`, `Game::pickInteractionTarget`) zaten ekran merkezinden ışın atıyor → birinci
şahısta nişangâhla doğrudan çalışır; `Reach` klibi birinci şahısta oynatılmaz, etkileşim anında tetiklenir.

## 4. Girdi

- `PlayerInputAction`'a **Jump** ve **Crouch** eklenir (bugün Space sabit kodlu); bağlanabilir, varsayılan
  Space / LCtrl (+ C). Ateş/nişan EKLENMEZ — Input Map eylemi olarak kalır.
- Fare: `mouse_sensitivity` (rad/count) + ayrı `invert_mouse_y`; birinci şahısta fare kilidi her zaman açık
  (menü/operatör paneli/odak kaybında bugünkü gibi bırakılır). SDL2 göreli mod Windows'ta ham girdi kullanır;
  `SDL_HINT_MOUSE_RELATIVE_MODE_WARP=0` açıkça ayarlanır ve durum raporuna yazılır.
- Gamepad: sol çubuk hareket, sağ çubuk bakış — yeni yol. `stick_deadzone`, `stick_look_speed_deg`,
  `stick_response_exponent`. Mevcut InputMap gamepad açılışı yeniden kullanılır, ikinci açılış yapılmaz.
- Dokunma: mevcut sol/sağ üçte bir çubuklar aynen.
- Sanal girdi: `game.input_inject` `action` listesine `crouch` eklenir; `jump` zaten var.

## 5. Script/IPC yüzeyi (CLAUDE.md §1 — dört dokunuş + tarif)

Yeni metot açılmaz; mevcut `game.session` ve `game.input_inject` genişler (capability zaten tanımlı).

| Katman | İş |
|---|---|
| Çekirdek API | `RtApiGame.cpp`: `controller.configure` yeni alanları doğrular (aralık + tip; yanlış tip abort etmez — json `is_number()` kontrolü), `controller.status` tam config'i döner. |
| Durum | `virtualInputStatus()` → `view`, `eye` (dünya), `eye_height`, `crouched`, `crouch_blocked`, `fov_deg`, `yaw/pitch` (derece de), `ground_normal`, `last_landing_speed`, `mouse.relative_mode`, `mouse.raw`. |
| IPC dispatch | `RtIpcGame.cpp`: değişiklik yok ya da yalnız alan geçişi. |
| Python | `RtPythonGame.cpp` docstring'leri; `rt.game.session('controller.status')` aynı. |
| Yetki | `RtIpcSecurity.cpp` değişmez (`game.session` / `game.input_inject` zaten yetkili); `audit_ipc_capabilities.py` yine koşulur. |
| Tarif | `scripts/ipc_descriptor_overlay.json` `game.input_inject` ve `game.session` notları güncellenir (`crouch`, yeni durum alanları; `game.trace` "grounded yok" bayat notu düzeltilir), `gen_ipc_descriptors.py` koşulur. |
| Panel | `GameDesignUI.cpp` `drawPlayerController`: Görünüm seçici (Üçüncü/Birinci şahıs), birinci şahıs bölümü, ve bugün panelde olmayan hareket alanları (zıplama, çekim, kapsül, eğim, basamak, yere yapışma). Her alan IPC ile aynı `controller.configure` yolundan yazar. |
| Gövde bayrağı (F3) | `scene.set_visible` genişler: `{name, camera: bool, shadow: bool}` ya da yeni `scene.set_visibility` — F3'te karar; nesne panelinde iki onay kutusu. |

## 6. Fazlar (sıralı; her faz bir derleme partisi)

**F0 — Ayırma ve ad değişikliği (davranış aynı).** `PlayerCharacterController` + `CharacterMotor` /
`LookState` / `ThirdPersonRig` ayrımı, RTP anahtarı ve göç betiği, panelde eksik hareket alanları.
Kabul: Minik_Dunya ve atölye sahnesi göçten sonra Studio Playtest + Player'da bugünkü gibi yürür;
`game.input_inject` ile aynı yol, aynı `position` sonucu (±1 cm). *Header değişir → TAM derleme.*

**F1 — Birinci şahıs görünümü.** `view`, `FirstPersonRig`, FOV, pitch ±89, `facing=yaw`, `body: none|hidden|visible`,
karakter opsiyonel, Jump/Crouch eylemleri (crouch bu fazda yalnız girdi), durum alanları, panel, overlay.
Kabul (boş sahne IPC testi): zemin + 0.3 m basamak + rampa; `look_delta` → `camera.get` yönü yaw/pitch ile
<0.1° uyuşur; göz yüksekliği `feet + 1.65`; basamak çıkılır; `body:none` sahnede karakter yokken hazırlanır.

**F2 — Hareket hissi.** Hızlanma/sürtünme/hava kontrolü, eğilme (JoltWorld `setCharacterShape` +
tavan testi), coyote/jump buffer, gamepad bakışı, `character.*` olayları. *JoltWorld.h değişir → TAM derleme;
F1 ile aynı derlemede toplanabilir.* Kabul: 1.2 m tavanlı tünelde eğik girilir, tünelde kalkma reddedilir
(`crouch_blocked=true`), çıkınca kalkılır; 2 m düşüşte `character.landed.fall_speed ≈ 6.26 m/s`;
`ground_accel=0` ile üçüncü şahıs F0 sonucuyla aynı.

**F3 — Gövde gölgesi.** Nesne başına `camera_visible` / `shadow_visible` render bayrağı: raster ana geçişte
atla / gölge geçişinde çiz; RayFusion ve Vulkan RT'de birincil ışın maskesi. `body: shadow_only` bunu kullanır.
Genel bayrak (her nesnede, panel + IPC). Kabul: birinci şahısta gövde görünmez, gölgesi zeminde; RT ve raster aynı.

**F4 — Kamera hissi.** `head_bob`, `land_dip`; genel `camera.shake` kural aksiyonu (çekirdek kamera efekti,
oyun adı yok). Kabul: kapalıyken göz pozu F1 ile bit-aynı; açıkken etkileşim ışını sallanmaz.

## 7. Test ve ölçüm

- Test betiği `scripts/test/rt_character_controller_fp_ipc.py` (+ `x64/Release/scripts/...` kopyası),
  **boş sahnede** kurar (zemin, basamak, rampa, tünel, düşüş platformu); kullanıcı sahnesi açıkken koşmaz.
- Gecikme: fare olayının kameraya yansıdığı kare sayısı `game.trace` ile ölçülür (hedef: aynı kare).
- Kare maliyeti capture KAPALI ölçülür; kontrolcü tick'i `rt.perf` bölümüne eklenir (hedef < 0.1 ms).

## 8. Kullanıcı kararları

1. **RTP anahtarı ve sınıf adı değişsin mi** (`third_person_controller` → `character_controller`,
   göç betiğiyle)? Öneri: evet — ad artık yalan söyler.
2. F1 ile F2 aynı tam derlemede mi gelsin? Öneri: evet (iki header değişikliği tek tam derlemede). → **Evet, öyle yazıldı.**

## 8b. Uygulamada plandan sapmalar (F1+F2, 2026-12-08)

- `ground_friction` yerine **`ground_decel`** (girdi yokken yavaşlama, m/s²); ayrı `air_accel` yok → havada `ground_accel × air_control`.
- `first_person.body` yalnız **`hidden` | `visible`**; "karakter yok" seçeneği `"none"` değil, **`character` boş** (FP'de karakter opsiyonel).
  Gizleme `setObjectVisible` → gölge de gider; yalnız-gölge bayrağı F3.
- Çömelme varsayılan tuşu **C** (LCtrl bağlanamıyor: `isPlayerInputScancode` değiştirici tuşları dışlar).
- **Bütün yeni hareket alanlarının varsayılanı 0 / eski davranış** (`ground_accel 0` = anlık, coyote/tampon 0, `crouch_height 0` = kapalı) —
  mevcut projeler değişmeden açılır.
- Zıplama artık eylem (`Jump`, varsayılan Space); profilde açıkça bağlanmış tuşlar varsayılanı ezer (varsayılan, başka eyleme
  bağlı tuşu düşürür).
- `character.footstep` yalnız `value = yatay hız` taşır (yüzey/malzeme yok — F4 ses ipuçlarında).

## 8c. F3 sapmaları (2026-12-08)

- Plan "`scene.set_visible` genişler ya da yeni metot" diyordu → **yeni metot** `scene.set_ray_visibility {name,camera,shadow}`;
  görünür/gizli anahtarından bağımsız (gizli kazanır).
- Bayrak ayrı `camera_visible`/`shadow_visible` alanı değil, **mask baytı** (yaygın struct düzeni değişmedi).
- Kamera ışını maskesi tüm ikincil "görüş" ışınlarını da kapsar (sekme, yansıma, GI, RayFusion probe): yalnız-gölge nesne
  yansımada da görünmez. AO/SSS/foton probeları (0x01) onu görür — temas gölgesi bilinçli.
- OptiX ve CPU bayrakları yok sayar (OptiX donduruldu; yalnız-gölge gövde OptiX render'da görünür).
- `body` varsayılanı `hidden` kaldı (davranış değişmesin); `shadow_only` isteğe bağlı.

## 8d. F4 sapmaları (2026-12-08)

- Bob fazı zamanla değil yürünen MESAFEYLE ilerler (yokuşta/yavaşta adımla eşleşir); `cycle_length` bir sol-sağ çevrimi.
- `land_dip` varsayılanı kapalı (`per_speed` 0); kabul ölçütü "kapalıyken F1 bit-aynı" bunu gerektiriyor.
- Sarsıntı iki görünümde de uygulanır (yalnız birinci şahıs değil) ama yalnız kontrolcü kamerasına; editör kamerası
  sallanmaz. Ayrıca IPC'den doğrudan tetiklenebilir (test edilebilirlik).
- Kabul "etkileşim ışını sallanmaz" → efekt aktifken ışın `steady_eye_`'den; testte `steady_eye` göz yüksekliğinde.

## 8e. F5 — ateş / nişan / şarjör olayı (2026-12-08, YAZILDI)

Plan dışından §9'dan alındı (kullanıcı kararı 2026-12-08: "isabet API'si + Fire/Aim/Reload", view-model sonra).
- Mermi, şarjör sayısı, silah durumu çekirdekte YOK — yalnız olay; oyun modülü/kural sayar (CLAUDE.md §9).
- Işın görsel mesh'e değil **Jolt çarpıştırıcısına** çarpar: hedef ya kontrolcünün `colliders` listesinde ya sahnede
  rigid body olmalı. Çarpıştırıcısı olmayan görsel nesne vurulamaz (bilinçli: duvar arkası atış yok, tek yol).
- Bunun için kontrolcü çarpıştırıcıları nesne başına gövdeye bölündü (F0 kabulü "aynı konum ±1 cm" yeniden koşulmalı:
  F1/F2 regresyonu bunu kapsar).
- Atış kare başına (sabit adımda değil), kamera yazıldıktan sonra — oyuncunun gördüğü pozdan.
- Fare: `fire_mouse`/`aim_mouse` `look_mouse` ile aynı tuşu paylaşabilir (üçüncü şahısta bakış sürüklemesi kazanır);
  interact/fire/aim birbirinden farklı olmalı.

## 8f. F6 — view-model (2026-12-09, YAZILDI)

Kullanıcı kararı 2026-12-09: F6 = view-model (§9'daki tek kalan madde).
- **Neden shader değil dönüşüm:** derinlik sıkıştırma (vertex'te z ölçeği) önce düşünüldü; raster derinliğini tüketen
  TAA (tek matrisle yeniden izdüşüm + derinlik geçerlilik testi), RayFusion RT gölgesi ve yansıma (derinlikten dünya
  konumu), ön derinlik geçişinin bit-aynılığı (LEQUAL) hepsi bozulurdu, ve Vulkan RT'de karşılığı yok. Küçültme hilesi
  perspektifte görüntüyü DEĞİŞTİRMEZ ama derinliği gerçekten küçültür — tüketicilerin hepsi doğru kalır.
- **Sınır (bilinçli):** gölgeyi göze ~cm yakın bir noktadan alır → silah bütün olarak gölgede ya da ışıkta (kendi
  üstüne gölge yok, nokta ışık düşümü göz konumunda). FOV oranı ≠1 iken normaller doğrusal ölçekle hafif eğilir
  (normalTransform ters-devrik kullanır; oran 1–2 arası görünmez). OptiX/CPU bayrakları yok sayar (gölge düşürür).
- **Maliyet:** her bakış değişiminde bir yeniden yerleşim (karakter gövdesiyle aynı sınıf): raster sahne yürüyüşü O(N),
  RayFusion yalnız-TLAS. Rendered modda tam TLAS güncellemesi — o modda kamera hareketi birikimi zaten sıfırlar.
- `depth_scale × en yakın nokta` raster near (0.01 m) altına düşerse silah kırpılır: durumdaki `near_m` bunu söyler.
- Panel: Game Design → first-person altında View-model satırları; IPC aynı `controller.configure` yolu.

## 9. Sonraki planlar (bu notun dışında)

~~View-model geçişi~~ → F6. ~~isabet API'si~~ ve ~~Fire/Aim/Reload~~ → F5.

## 10. Yana eğilme, alet parlaması ve yüzey isabeti

- Birinci şahıs profili `first_person.lean` altında `distance_m`, `transition_s`,
  `roll_deg` ve `clearance_m` alır. `distance_m:0` özelliği kapatır. Klavye
  `input_bindings.lean_left` ve `lean_right` ile tanımlanır. Son Sinyal'de Q ve E
  basılı tutulur. Jolt, sabit kapsülün gözünden yana küre tarar. İzin verilen ofset
  steady eye'a uygulanır. Kamera, etkileşim ve atış aynı yana kaymayı kullanır.
- Studio paneli ve `game.session controller.configure` aynı RTP profilini
  doğrular. Python `rt.game.input_inject(lean=-1.0, duration_s=0.3)` ve IPC
  `game.input_inject` aynı tutulan ekseni kullanır. Aralık −1…1. Durumda
  `lean.{requested,offset_m,blocked}` ve `camera_effects.steady_eye` bulunur.
- `first_person.view_model.flash_object`, view-model öneki taşıyan ayrı bir
  görünür flat mesh belirtir. Gerçekleşen her atış `flash_duration_s` penceresini
  açar. Mesh, view-model ile aynı kamera dönüşümünü kullanır. Çalışma zamanı
  görünürlüğü değiştiğinde raster aralığı güncellenir. RT maskesi o karenin
  normal TLAS güncellemesine katılır. `view_model.flash` hazır, etkin, kalan
  süre ve tetik sayısını bildirir.
- Son Sinyal, `character.hit` noktasını `sim.emit_burst`, `light.set` ve konumsal
  ses için kullanır. `position:"$position"` olayın temas noktasıdır.
  `direction:"$normal"` kıvılcımı yüzeyden dışarı yayar. `normal_offset` başlangıcı
  yüzeyden metre cinsinden ayırır. Sayısal konum/yön sözleşmesi geçerlidir.
  Kalibrasyon sayacı yalnız `ss_target` isabetinde artar.

Windows Player ve Studio kabulü için Son Sinyal'i yeniden aç. Tüneli geç, sağdaki siperin
arkasına geç ve önce düz, sonra Q basılıyken ateş et. Düz atış sipere, eğik atış hedefe
ulaşmalı. Yan duvarda eğim sınırlanmalı. İki farklı yüzey noktasına ateş ederek ışık ve
kıvılcım merkezlerini karşılaştır. Fast Raster ve Vulkan RT'de parlamanın aletin ucunda
kalmasını ve sol tıkta imlecin görünmemesini kontrol et. Studio'da Stop sonrası alet ve
parlama mesh'i kendi sahne pozuna dönmeli. Ekran genişliği ve UI ölçeğini değiştirip
First-person camera ve Input Bindings alanlarını da kontrol et.

## 11. Cephane ve Son Sinyal HUD'u

★ 2026-12-10 genelleştirme: motor "cephane" bilmez. Şarjör, kontrolcüden söküldü
(`FireMagazine.h` silindi, `fire.ammunition` artık hata verir) ve üç genel yapıya dağıldı:

- **Varlık kaynakları** (`components.<varlık>.resources.<ad> {current, max, regen_per_s}`):
  adı tasarımcı koyar (ammo, yakıt, anahtar…). Kural aksiyonları `resource.add`,
  `resource.set`, `resource.transfer {from, to, amount?, duration_s?}`; IPC
  `game.components` `resource_add/resource_set/resource_transfer`. Olaylar:
  `resource.depleted`, `resource.filled`, `resource.transfer_started/done/refused`
  (target = varlık, other = kaynak). Süren aktarım hedef kaynağı kilitler.
- **Atış bedeli** `character_controller.fire.cost {entity, resource, amount}`: ödenemeyen
  atış ateşlenmez, `character.fire_blocked` olayı gelir ve durumdaki `fire.blocked` sayacı artar.
- **Doldurma bir kuraldır:** R → `character.reload` → `resource.transfer` (Son Sinyal:
  reserve → ammo, 0.75 s).
- **HUD bağı genel:** `entity:<id>.<kaynak>`, `_max`, `.transferring`, `.full`, `.empty`,
  ayrıca `health`, `health_max`, `dead`. `player:*` bağları kaldırıldı. `visible_expr`
  artık `&&`, `||`, `!` ve sayı karşılaştırması (`== != < <= > >=`) alır.
- **HUD zemin yapısı:** zemin artık `panel` widget'ıdır. Etiketler `parent` ile panele
  bağlanır, konumları panele görelidir ve panel gizlenince onlar da gizlenir. `text`
  widget'ı varsayılan olarak saydamdır; eskiden her etiket kendi koyu kutusunu çiziyordu
  ve plakalar boş metin widget'ıyla taklit ediliyordu. Kutu stili `style {padding, radius,
  border_width}` ve `text_valign` ile ayarlanır. Runtime, Studio editör önizlemesi ve
  varsayılan toast aynı `drawHudWidget` yolundan çizilir.

- Son Sinyal'de Gameplay Rules hedef isabetinde 150 ms'lik tek işaretçiyi
  yeniler. Entity Components → Gameplay entity → `player` → Health başlangıç
  canını tanımlar. Seçici, sahne mesh'i bulunmayan kayıtları da açar.
  Sahnede oyuncuya hasar veren kaynak yoktur. Testte `game.components` ile
  geçici hasar uygulanıp geri alınarak can bağı sınanır.

Yeni Studio ve Player derlemesinde sahneyi aç ve `check_live.py` çalıştır.
Studio Playtest başlamadan çalıştır. Player için `--player` ekle ve testi
yeni sahne başlangıcında çalıştır. Studio'da panel geçişlerini klavye ve
fareyle, dar ve geniş dock ile farklı UI ölçeklerinde kontrol et. HUD Canvas
önizlemesinde bir rengi değiştir, Undo ile geri al, ardından Playtest'te
peş peşe iki hedef isabeti, boş şarjör ve R ile doldurmayı görsel olarak dene.

## 12. Held-tool clearance (P2)

The held view-model reacts to walls. Each frame a sphere cast runs from the STEADY eye (the pose
the fire ray uses; bob/shake excluded) along the steady view direction. The obstruction
`clamp((length_m - hit.distance)/length_m, 0, 1)` is filtered (changes < 0.02 ignored, ends
always reached) and smoothed exponentially (`response_s`). In `updateViewModel` a true-scale
camera-space map `T(offset + (0,0,retract*o)) * Rx(raise_deg*o) * T(-offset)` is applied before the
FOV/depth map; camera -z is forward, so a positive X rotation raises the muzzle. Zero cost at o = 0.

JSON: `first_person.view_model.clearance` `{length_m 0..2 (0 = off), radius_m 0.005..0.3,
raise_deg 0..80, retract_m 0..2 (0 = 0.6*length_m), response_s 0..1, fire_block 0..1.01 (>1 = never)}`.
Fire: obstruction >= `fire_block` refuses the shot (no ray, flash, cost or cooldown) and posts
`character.fire_blocked` with target = player, other = `"clearance"` (cost refusals carry the
resource name there) on the press edge.

Status `view_model.clearance`: `{obstruction, target, hit_distance_m (-1 = no hit), fire_refused}`.
Panel: Game Design > first person > View-model "Clearance ..." rows.

Limitation: first person only; third-person hand-bone attachment is future work.

## 13. Pushing props (2026-12-10)

`character_controller.mass_kg` (default 70) and `push_strength_n` (default 100, 0 = cannot shove) feed Jolt
CharacterVirtual `mMass` / `mMaxStrength`. A prop whose height is <= `step_height` is climbed rather than
pushed — keep `step_height` below the shortest pushable prop. Measured in the Player before the change:
walking into an 8 kg, 0.4 m crate for 3 s moved it 0.14 m and lifted the feet to 0.33 m (climbed).

## 14. Animated view-model (G5, 2026-12-11)

The held item can be a SKINNED imported character (arms + weapon) that plays its own clips.
Generic engine feature: the core knows only the state names, never a game.

JSON `first_person.view_model`:
- `character` (string): imported character (import name) whose `AnimationController` plays the
  clips; empty = `view_model.object`. Clip names are exact (the importer prefixes glTF clips
  with `<importName>_`, names may contain `|`; list them with IPC `anim.clips`).
- `animations`: object keyed by state `idle|walk|draw|fire|reload|aim_in|aim_out`, each
  `{clip, speed 0.05..4 (1), blend_s 0..2 (0.1)}`. Unknown state keys are errors.
- `aim_idle`: optional `{clip, speed, blend_s}` for the held-aim idle loop. It uses the
  same settings and clip validation as `idle`. A controller with an authored walk
  clip keeps using it while moving. Aim transitions and action clips return to
  the base loop for the current aim state.
- `reticle`: optional `{bone, depth_m}`, with a named view-model bone and a
  calibration depth of 0.1–2 m. The runtime projects the idle bone's displacement
  from rest into the HUD reticle. The shot uses the same offset from the steady
  camera ray. An empty bone disables the effect. IPC `game.input_inject` reports
  `view_model.reticle_offset` in units of half the viewport height, positive right
  and up.

Behaviour (`src/Core/ViewModelAnimator.cpp`, ticked from the controller):
- Playtest start: `draw` once (if authored), then `idle` loop.
- Every accepted shot restarts `fire` from t=0 (blend 0 when it is already current). Reload input
  starts `reload` (the animation follows the `character.reload` event, not the rule's outcome:
  a refused transfer still animates). Aim edge starts `aim_in` / `aim_out`.
- One-shots clear the clip's `loop` flag, then return to `walk` (grounded, speed > 0.5 m/s,
  hysteresis 0.2) or `idle` when the clip reaches its end (a timer guard covers clips that never
  report an end). Priority reload > fire > draw > aim > walk/idle; a lower one-shot never
  interrupts a higher one. `speed` uses the animator's per-character speed (set at each start).
- Clip existence is checked at prepare; a missing clip is reported in
  `status.view_model.animation.error`, the other states still play. Stop restores the loop flags.

Status `view_model.animation {active, character, state, clip, time_s, duration_s, one_shot,
plays, blending, error}` (clip/time follow the crossfade target). Panel: Game Design > first
person > View-model > "Animation character" and one clip/speed/blend row per state (combo of
the character's clips). Round-trips through the RTP (`characterControllerConfigJson`).

Yaw setter: `PlayerCharacterController::setYawPitch(yaw_rad, pitch_rad)` (yaw relative to the
spawn heading = status `yaw`). Respawn at an objectives checkpoint now applies its `yaw_deg`.
`checkpointRespawnPlayer` (GameObjectives.cpp) and `game.input_record` replay `align_start`
could use it too (not changed here).

Tuning by eye (demo asset: Sketchfab export, root rotated +90 deg about X, armature in cm):
start with `rotation_deg` [-90, 0, 0] or [0, 180, 0] variants, then `offset`, `depth_scale`
(0.05 default). Skinned vertices stay mesh-local and the object transform is applied once, so
pivot = the first part's origin: adjust `offset` rather than expecting the grip at the eye.
`view_model.near_m` is computed from the bind pose, not the animated pose.

Attribution: the demo asset "M4A1 with hands and animations" is CC-BY; keep the author credit
wherever the demo is shown. It stays a local demo asset, never committed to the repo.
Test: `scripts/test/rt_view_model_anim_ipc.py` (empty scene, imports the GLB).

## 15. Aimed placement and shot effects

Set `first_person.view_model.presentation.aim_offset` to the absolute camera-space
position at full aim. It blends from the regular offset using the aim transition
and works with or without authored `aim_in` and `aim_out` clips. The offset is
optional, and each component accepts −2 to 2 metres.

`presentation.shot_sockets` holds up to eight named offsets and directions, relative
to the held model pivot before its display scale. Each accepted shot posts one
`character.shot_fx` per socket. `target` is the actor, `other` is the socket name,
and `position` and `normal` are its world-space origin and direction. A socket
name uses up to 32 lowercase ASCII letters, digits or underscores. Names must
be unique, offsets use the same ±2 m range, and direction components are within
±1 and must form a nonzero vector. Directions are normalized. The existing
`character.fire` and `character.hit` payloads continue to drive gameplay rules.

Match the socket by `other` in Game Design rules, then use `entity.activate` to
launch a member of an authored pool or `effect.play` for reusable effect presets.
The view-model's existing flash mesh follows its aim placement. In Studio, edit
the aim placement and sockets in the first-person view-model controls and apply
the draft. Scripts use `rt.game.session("controller.configure", config)` and IPC
uses `game.session` with `operation: "controller.configure"` and `config`.

`aim.dof.near_sharp_m` (0–0.5 m, default 0) keeps the near foreground in focus in
the Vulkan raster viewport. The far scene continues to use the chosen aim focus
mode. The foreground interval also excludes its samples from background blur
gathering.

After rebuilding Studio and Player, open Son Sinyal in Studio with Playtest stopped
and run `python -B RayTrophiStudio/assets/scenes/son_sinyal/enable_optic_effects.py`
externally. Run `open_optic_asset.py` from the same directory to open the
magnifier's baked opaque caps while preserving its skin and clips.
Reload the resulting RTP in Player. Check the hip/aim transition from
center and at narrow and wide aspect ratios, and compare the optic view against a
nearby wall and a distant target. Run `check_optic_effects_live.py` from a fresh
Player load. Check that an accepted tap or held shot increments
the flash count and the `spent_cases` pool activation count once per shot, and that
an empty or blocked attempt increments neither count. The probe checks that a
case moves under physics, approaches the floor, produces its ejection and impact
cues, and expires. Verify the original lane and east annex remain traversable.

## Player-selectable fire mode

In Game Design → Player Controller → Fire and aim, set **Automatic by default**
and optionally enter a **Fire mode variable**. A boolean in scene scope overrides
the default. `false` fires once per press and `true` repeats while held at
`fire.cooldown_s`. An unset variable or a value of another type uses the default.
Names follow the Blackboard name rules. An empty name keeps the fixed mode.

Author a boolean under `game_design.variables.scene`, bind a physical control in
the Input Map and connect its `input.pressed` event to `var.toggle`. For HUD
labels, use `scene:<variable>` in `visible_expr`. Studio Apply and Reset Draft
use the existing controller workflow. Python `rt.game.session` and IPC
`game.session` use `controller.configure` and `controller.status` with
`fire {automatic, mode_var, cooldown_s, ...}`. The live `game.input_inject`
status reports `fire.mode` as `single` or `automatic`.

In Son Sinyal the initial mode is single, `V` or D-pad Up toggles it, and the
HUD shows the selection above the ammunition panel. Run `check_fire_modes_live.py`
with the rebuilt Player for the held-trigger behavior and the narrow and wide HUD
checks. In Studio verify the field and Apply/Reset Draft at narrow and wide
widths and both UI scales used on the target machine.
