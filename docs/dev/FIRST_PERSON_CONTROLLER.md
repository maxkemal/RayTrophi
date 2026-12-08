# Birinci şahıs karakter kontrolcüsü — çekirdek yetenek planı

> **Durum:** AKTİF — 2026-12-08: F0 + F1 + F2 DERLENDİ; boş sahne kabulü `scripts/test/rt_character_controller_fp_ipc.py` CANLI PASS 11/11. 3. şahıs regresyonu (Minik Dünya input_acceptance: hareket 6/6, sanal girdi 5/5) CANLI PASS. Bekleyen elle: gerçek tuş bağlama testi, panel, gamepad (`NEXT_BUILD_CHECKS.md`). Sıradaki: F3.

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

## 9. Sonraki planlar (bu notun dışında)

View-model geçişi (ayrı FOV/derinlik aralığı, gölge alır ama düşürmez), oyun katmanına raycast/isabet API'si
(`entity.damage`'a bağlanır), Input Map'te Fire/Aim/Reload hazır eylem şablonları.
