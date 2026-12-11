# Beden vekili (body proxy) — görünmez fiziksel gövde + gölge + kart ışığı

> **Durum:** AKTİF — 2026-12-01: V1–V3 derlendi, ilk canlı deneme yapıldı (gölge ve itme çalışıyor); tur 2 düzeltmeleri yazıldı — Python kısmı etkin, C++ DERLENMEDİ. Kontrol listesi `NEXT_BUILD_CHECKS.md` başında.

## Patlatma modu ve katı temas sayacı (2026-12-11)

- Mevcut `interaction_mode` beden etkileşimini de seçer. `carry` modunda tek elle
  bekleyerek dokunma ve iki elle taşıma kullanılabilir. `pop` modunda hareket
  algılayıcı devre dışıdır ve ön kol patlatması fizik temas hızına bağlıdır.
- Ortak `BodyProxyJoltMirror`, bir beden kapsülü ve karşı gövde için hız filtresini
  geçen ilk katı teması `push_started` olarak işaretler. Ham Jolt temas başlangıcı
  `is_new` alanında kalır. `body_proxy.pushes`, ardışık uygun temasları bir kez sayar.
- Örtüşmenin içinde yeniden beliren kapsül, dinamik cisimle örtüşmesi sona erene
  kadar sensör olarak kalır. Diğer kapsüller örtüşmeden çıkar çıkmaz katılaşabilir.

## Devir notu (2026-12-01)

- **Kararlar (kullanıcı, 2026-12-01):** beden kontrolü açıkken Jolt **zorunlu**; Jolt varsayılanı
  **süzülme** (asılı + float_amplitude kadar bob; eski periyodik düşüş `jolt_drop_cycle` ile isteğe
  bağlı); balonu **yalnız ön kollar** patlatır (varsayılan), gövde/kafa iter; "kafa da" ve "bütün
  beden" ayar olarak var. Genel özellikler motora, balona özel kural demo modülüne.
- **Yazılanlar:** aşağıdaki "Kodda nerede" tablosu. Bilek süpürme patlatması **söküldü** (yerine
  vekil temas hızı); tek elle 0,24 s dokunma ve iki elle taşıma jest olarak kaldı.
- **Doğrulanmadı:** hiçbir şey canlı koşmadı. Kabul betiği `scripts/test/rt_body_proxy_ipc.py`
  (`--plan` çevrimdışı PASS). Gölge ve kart tonu yalnız gözle/ekran görüntüsüyle doğrulanır.
- **Sıradaki:** derleme → kontrol listesi → kabul betiği → `rt_balloon_body_ipc.py` (taşıma
  regresyonu, sensör eller) → saha.

## Tur 2 (2026-12-01 akşam, ilk canlı deneme sonrası)

- **Canlı (iVCam, Player 19:52):** gölge VAR, gövde iter, aşırı sıçrama yok. Hareketsiz açık el patlattı, iki elle
  tutuş olmadı, kart balon arkasına girmedi.
- **Kökler (canlı IPC ölçümü):** algı köprüsü takipçisi kimliği ~0,3 s'de bir yeniliyordu (tek kare pelvis sıçraması →
  9 m/s sabit hız tahmini → kapı dışı); hareketsiz bilek σ 30 cm yanal / 58 cm derinlik; yeni doğan SENSÖR ön kol
  "sakinleşme"den muaftı ve ilk adımında 4 m/s'lik sahte vuruş üretti; operatör kamerası derinliksiz 2D kartı açıyordu.
- **Düzeltmeler:** `tools/perception_bridge/tracking.py` (hız yumuşatma + tavan, tek iz sürekliliği),
  `operator_camera.py` (`synthetic_depth=0.0`: derinlik testli kart) — Python, derlemesiz, `dist`'e de kondu.
  C++: `jump_reset_m` sıçrama algılama (yeniden doğuş, `epoch`, `steady`), `tip_velocity`, patlatmaya üç ek koşul
  (oturmuş takip, elin kendi hızı, uzanılan balon değil), sensörler de sakinleşir, `body_pop_speed` varsayılanı 1,8,
  süzgeç 0,06/0,20. Panel çevirileri `assets/i18n`.
- **Ders:** üreticinin gürültüsünü tüketicide temas hızıyla ölçmek, gürültüyü oyun olayına çevirir; olay kararı
  oyuncunun KENDİ süzülmüş hareketine ve takip kalitesine bağlanmalı. Ve: "kart balon arkasına girmiyor" bir derinlik
  hatası değil, hangi kartın açıldığıydı — önce modu oku.

## Neden

Kamera görüntüsü sahnede bir kart (2D kesik); derinlik kartı balonların arasına doğru giriyor.
Eksik olan: (1) fiziksel etki — yalnız eller jestle etkileşiyordu, gövde/kafa/kol balona değmiyordu;
(2) gölge/ışık — kart tonlamadan sonra çizilen ışıksız bir katman, gölge düşürmüyor, sahne ışığını
almıyor. Çok kameralı nokta bulutu **reddedildi** (AVM'de kalibrasyon kayar, Android tek kamera,
canlı füzyon titrek); oyun kamerası yakalama yönünün ±25° konisinde kaldıkça kart görünüm için yeter.

## Model

**Kart görünür, vekil görünmez.** Aynı pozdan türer: kişi başı **10 kapsül** — kafa (küre),
gövde (boyun→pelvis, omuz/kalça açıklığından yarıçap), üst kol ×2, ön kol ×2 (bileğin 0,08 m
ötesine uzar: pozda el ucu yok), uyluk ×2, baldır ×2. Yarıçaplar baş–ayak boyuyla ölçeklenir.

| | Kart | Vekil |
|---|---|---|
| Ekranda | evet (raster katmanı) | hayır |
| Gölge | hayır | **evet** — analitik kapsül gölgesi (RT maskesi ve gölge atlası ile çarpılır) |
| Balonla çarpışma | hayır | **evet** — kinematik Jolt kapsülleri |
| Sahne ışığı | **ortam tonu** (göğüsteki prob rengi) | — |

**Sürme kuralları:** eklemler paket başına süzülür, oda kamera-derinlik ekseni (oyun alanı yaw'ı)
yanal eksenlerden sert; kapsül uçları her fizik adımında **tavanlı** (`max_speed_m_s`, 4 m/s) hızla
hedefe yürür ve `MoveKinematic` ile taşınır — ışınlanma yok. Güveni düşen kemik silinir (donmaz).
(Yeniden) beliren kemik **sensör** olarak doğar ve dinamik cisimle örtüşmesi bittiğinde
katılaşır. Kinematik–kinematik çarpışmaz: çocuklar birbirini, tutulan balon eli itmez.

**İtme mi patlatma mı:** temas `closing_speed ≥ body_pop_speed` (1,2 m/s) **ve** kemik
`body_pop_bones` içindeyse patlar; değilse fizik iter (balon kütle 1, yuvaya dönüş kuvveti onu geri
toplar). Tutulan balonu beden patlatmaz.

**Eller:** `hand_contact` auto|solid|sensor — auto: taşıma modunda sensör (katı eller 0,12 s'lik
tutuş oluşmadan balonu iter), patlatma modunda katı. Sensör el iter mi? Hayır; ama hızlı geçişte
yine patlatır (sensör temasının hızı da raporlanır).

## Kodda nerede

**Genel motor (oyun bilmez):**

| Parça | Dosya | Not |
|---|---|---|
| `BodyProxyRig` | `include/Input/BodyProxy.h`, `src/Input/BodyProxy.cpp` | Poz → 10 kapsül; `refresh()` idempotent (paket sayacı), tick sahibi yok — üretici≠tüketici dersi. |
| `JoltWorld::moveKinematic`, `getBodyMotionType` | `src/Physics/Jolt/JoltWorld.{h,cpp}` | Üye fonksiyon; struct düzeni değişmedi (pimpl). |
| `BodyProxyJoltMirror` | `src/Physics/Jolt/BodyProxyJoltMirror.{h,cpp}` | HERHANGİ bir `JoltWorld&`; sensör kemik maskesi; temasları (kişi, kemik, kapanma hızı) ayırır. v2 tek dünyaya geçişte değişmez. |
| Kapsül gölgeleri | `include/Viewport/BodyCapsuleShadows.h`, `src/Viewport/BodyCapsuleShadows.cpp`, `shaders/material_preview_frag.frag` (`bodyCapsuleShadow`, `evaluatePreviewShadow`) | Veri sahne-globals SSBO'sunda (binding 6) 144. bayttan sonra; **`vkCmdUpdateBuffer`** ile — eşlenmiş başlık yalnız tam bekletmeyle yazılıyor, kapsüller her kare değişir. `sceneFlags` bit7 = blok var (eski exe + yeni shader taşmaz). En çok 64 kapsül. |
| Prob ortam okuması | `include/Viewport/ProbeAmbientSample.h`, `src/Viewport/MaterialPreviewProbeField.cpp` | Hücrenin 64 texel ortalaması; `VulkanBackend.h`'a dokunmadı. |
| Kart tonu | `include/Viewport/PlayerDepthCard.h`, `shaders/player_depth_card.vert` | Push'taki boş şeritler (`right.w`, `up.w`, `image.z`) = ton − 1; eski exe sıfır yazar = tonsuz. |
| IPC/Python | `input.body_proxies` (Read), `input.body_proxy_config` (SceneWrite); `rt.input.body_proxies()`, `rt.input.body_proxy_config({...})` | Ayarlar: min_confidence, lateral/depth_smoothing_s, max_speed_m_s, radius_scale, hand_extension_m, card_ambient_tint (0,35). Player politikasında açık. |

**Balon modülü (demo):** `include/Paint/BalloonBodyProxy.h` (alanlar, sensör/patlatma maskeleri,
`balloonProxyPops`), `include/Paint/BalloonJoltMotion.h` (mirror bağı, süzülme/bob, tutulan balon
`moveKinematic`), `src/Paint/BalloonPaintDemo.cpp` (`syncBodyControlMotion`, `body_proxy` işlemi,
patlatma kancası `tickMotion` sonrası), `src/Paint/BalloonBodyInteraction.cpp` (süpürme söküldü).
Panel: Player operatör paneli (Body controls altında hız, ne patlatır, eller; Balloon physics altında
"Balloons sometimes drop"), Studio Game Design (aynı dört alan; `draftConfig` bunları artık taşır —
yoksa tasarım kaydı onları silerdi). Ayar yolu: `PaintPlayerSettings` → `paint.wet_demo body_proxy`
(demo yeniden hazırlanmaz).

## Bilinen sınırlar

- Kapsül gölgesi yalnız **doğrudan ışığı** keser (sahne ışıkları, güneş dahil); ortam/prob terimini
  karartmaz — çocuğun altında yumuşak ortam gölgesi yok (sonraki adım adayı).
- Kart, balonun ve diğer çocukların gölgesini **almaz** (ışıksız katman); ton yalnız renk tonu,
  parlaklık değil.
- Gölge Rendered (RT yol izleme) modunda yok — yalnız RayFusion raster.
- Prob alanı kapalıysa ton 1'e döner (hata değil).
- Kişi başı 10 kapsül × 64 sınır = aynı anda ~6 kişi gölgelenir.

## Kabul

Sıra ve beklenenler `NEXT_BUILD_CHECKS.md` başında. Otomatik: `rt_body_proxy_ipc.py --run`
(6 madde; ★ en sinsisi #2: duran çocuğun yanındaki balon < 2 cm oynamalı).

## Kullanıcı kararı bekleyen

- Uzun vade: balon dünyasının özel `JoltWorld`'den v2'nin tek dünyasına taşınması
  (`GAME_ENGINE_V2_ARCHITECTURE.md`); mirror bundan bağımsız.
- Kapsül ortam gölgesi (AO) eklensin mi (Android maliyeti ölçülmeli).
