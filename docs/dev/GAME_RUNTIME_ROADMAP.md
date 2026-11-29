# RayTrophi oyun çalışma zamanı yol haritası

> **Durum:** AKTİF — 2026-11-29: oyun çalışma zamanının aktif fazlarının canlı kabul durumu, test komutları ve devir otoritesi (Studio Playtest, Player, ortak kural yürütmesi).

Güncelleme 2026-11-29. Yeni sohbetlerde ve ajan devirlerinde bu dosyayı
[ajan koordinasyon panosuyla](AJAN_KOORDINASYON.md) birlikte okuyun.

> **Belge hiyerarşisi (ajanlar için net sınır):**
> - **Bu dosya (`GAME_RUNTIME_ROADMAP.md`)**: Aktif fazların **canlı kabul durumu**, test komutları ve devir (handoff) otoritesidir.
> - [Oyun Motoru v2 Ana Tasarım Planı](GAME_ENGINE_V2_ARCHITECTURE.md): Hedef mimari otoritesidir (tek `JoltWorld`, Studio sistemlerinin sıfır-tekrarlı entegrasyonu, donanım kapılı Vulkan RT + SVGF + FSR sunum katmanları, yeni nesil oyun motoru UI'ı ve AI-first üretim mimarisi).
> - [Oyun Motoru v2 Teknik Uygulama Planı](GAME_ENGINE_V2_TECH_PLAN.md): Faz 1–4 modül, API/IPC/Python, shader, `.rtp` şema ve kabul test matrisidir.
> - [Player ana planı](RAYTROPHI_PLAYER_PLAN.md) bağımsız uygulamanın altyapı sınırlarını, [paketleme kılavuzu](PLAYER_PACKAGING.md) dağıtımı, [Template Hub UX yol haritası](TEMPLATE_HUB_UX_ROADMAP.md) başlangıç/şablon UX ilkelerini anlatır.

## Hedef ve mimari

Oyun tasarımcısı Studio'da sahneyi ve davranışları oluşturur, RTP'ye kaydeder ve aynı
proje dosyasını Studio Playtest veya bağımsız Player ile çalıştırır. Player, RTP'de
tanımlanan ve motorun desteklediği yeni kural birleşimleri için yeniden derlenmez.
Minik Dünya bu akışın kabul sahnesidir.

- Studio Game Design paneli, RTIPC ve Python aynı `rtapi` işlemlerini çağırır.
  `game.session` oturum yazarlığı, üçüncü şahıs profili ve etkileşim hedefleri için
  mevcut giriş noktasıdır. `game.playtest` Studio'da oturumu başlatır ve durdurur.
- `Game/GameDesign.cpp` RTP'nin `game_design` bloğunu mevcut açma ve kaydetme
  yolunda işler. Genel bölümler (`third_person_controller`, `interaction_targets`,
  `audio_cues`, `game_session`) orada; boya/balon bölümleri Paint modülünün
  `Paint/PaintDesign.cpp`'sinde, `design_*` kancalarıyla (2026-11-29 bölünmesi —
  `GAME_MODULE_BOUNDARY.md`). Çekirdek hiçbir oyunu adıyla bilmez; oyunlar
  `Game::registry()`'ye kaydolan modüllerdir.
- `GameRuntime`, `GameSession`, `GameRules` ve paylaşılan simülasyon saati iki
  uygulamada çalışır. Sahne, olay ile eylem arasındaki ilişkiyi kurar. Örneğin kapı
  `interaction.door` olayını nesne adıyla, açılışta 1 ve kapanışta 0 değeriyle yollar.
  Kural `balloon.burst` eylemini seçerse mevcut balon servisi patlamayı ve boyayı yürütür.
- Geometri için flat `TriangleMesh` / DNA SoA, görünürlük için mevcut Jolt ve raster
  işlerinde mevcut renderer yolları kullanılır. İsteğe bağlı oyun davranışları için
  ikinci bir oturum, fizik veya varlık sistemi açılmaz.
- Windows C++ derlemesini kullanıcı yapar. Ajanlar paylaşılan panoda dosya sahipliğini
  ve bekleyen derlemeyi kaydeder. Studio ancak kullanıcı o turda açıkça isterse
  doğrulama için başlatılır. Açık uygulama kontrolü ayrı süreçte
  `scripts/test/rt_ipc.py` üzerinden yapılır.

## Durum ve sonraki fazlar

| Faz | Durum | Kabul ölçütü |
|---|---|---|
| RTP kontrol profili ve ortak çalışma zamanı | **Windows canlı geçti** | Studio hareket ve kamera ayarı, Playtest durdurulduğunda editör kamerasının dönüşü, `.controller.json` içermeyen taşınmış RTP'nin Player'da çalışması. |
| Ortak Etkileş aksiyonu | **Windows ortak akış geçti** | Yakın ve görüşü açık hedefte balon ve kapı aynı aksiyonu alır. Studio ve Player kapıya ortak aksiyonla etkileşti ve balon kuralı çalıştı. Kapıyı tekrar kapatma ve doğrudan balon seçimi bu turda ölçülmedi. Önceki Player'da kapılı RTP açıldı, balon araziyi boyadı, gizli resim açıldı ve raster BLAS/TLAS etkinliği sıfır kaldı. Kapının hareketli çarpışması bu faza dahil değildir. |
| RTP oturum ve kural yazarlığı | **Windows ortak akış geçti** | Game Design'da tanımlanan oturum RTP'den yüklenir. Kapı açıldığında bir olay bir kuralı çalıştırır ve başarılı eylem bir balon patlatır. ARM64 sözdizimi kontrolleri geçti. İki uygulamada kapı olayı bir kez işlendi ve balon eylemi başarılı oldu. |
| Yerel oyuncu bölge olayları | **Windows ortak akış geçti** | `source: "player"` tanımlı bölge, üçüncü şahıs oyuncunun giriş ve çıkışını mevcut `GameSession` olay kuyruğuna birer kez bildirir. `source` alanı eksikse izlenen kişi davranışı uygulanır. `Door approach` giriş kuralı mevcut balon patlatma eylemini çağırır. İki Windows uygulamasında sıfır izlenen kişiyle bir giriş ve bir çıkış doğrulandı. |
| RTP girdi bağları | **Windows canlı geçti** | Studio Playtest ve Player'da J hareket etti, L ve orta tık ayrı denemelerde kapıyı açtı, W/E/sol tık etkisiz kaldı. Player balon boyası ve sıfır raster AS regresyonu geçti. Açılmış kapı başlangıç noktasından seçilemedi, fare kabulü kapalı kapıyla yapıldı. Dokunmatik canlı kabul kapsamı dışında. |
| Taşınabilir paket | **Windows temiz klasör kabulü geçti** | Standart Minik Dünya paketi ve ZIP üretildi. ZIP'ten çıkarılan Player'da RTP profili, J/L/orta tık, kapı kuralı ve balon boyası doğrulandı. Ayrı makine kabulü bekliyor. [Paketleme kılavuzu](PLAYER_PACKAGING.md) |
| Oyun olaylarından sentetik ses | **Windows canlı geçti** | Studio ve Player'da balon, kapı, bölge, varyant ve çift ses kontrolü geçti. Player'da gerçek bölge geçişi de sesi tetikledi. Üçlü patlamada yapılan kısa ölçüm ek CPU yükünü ayırt edemedi. |
| Oyun Motoru v2 — Faz 1 (AI Sanal Girdi, Gözlem, Tek `JoltWorld`) | **Windows canlı geçti** | Studio ve Player'da `Minik_Dunya.rtp` üzerinde pencere odağı olmadan `game.input_inject` (`move=0.5624 m`, `yaw=0.2500 rad`, `clear`), `observe.spatial` (`29/29`), `observe.check_invariants` (`ok=True`, `0` ihlal), ortak tek `JoltWorld` (`shared_physics_world=True`, `owned_colliders=1`) + `HeightFieldShape`/`Sensor` ve `RtIpcWorkflowRecipes` 10 kırık metot düzeltmesi geçti. |
| Oyun Motoru v2 — Faz 2 (Rules v2, HUD, Studio köprüleri, ortak döngü) | **Windows canlı geçti** | Studio ve Player Minik Dünya kabulü 6/6. Android ARM64 APK doğrulaması açık. |
| Oyun Motoru v2 — Faz 3 (render katmanları ve WorldBlueprint) | **İlk Windows kabulü 8/9, son Player render kabulü geçti** | Native AA, render katmanları ve RT iskelet hareketi canlı ölçüldü. Durağan Tam RT birikimi ve SVGF son kare düzeltmeleri kullanıcı kabulü aldı. Blueprint patch düzeltmesi ve son Studio değişiklikleri toplu kabul bekliyor. [Kontrol listesi](NEXT_BUILD_CHECKS.md) |
| Oyun Motoru v2 — Faz 4 (Studio oyun araçları) | **Başladı** | Üst çubuk Playtest başlat/durdur kaynakta hazır. Studio derlemesi ve canlı kabul bekliyor. |

### Sentetik oyun sesi kapsamı

- **Sentez.** Mevcut AudioSynthesis çekirdeği kısa balon patlaması, kapı mandalı ve
  bölge bildirimi tarifleriyle genişletilir. Aynı tarif ve seed tekrar üretilebilir.
  İlk teslimde Studio ön dinlemesi ve mevcut WAV varlığı üretimi kullanılır.
- **Olay bağı.** GameRules ve AudioService üzerinden RTP'de saklanan olay-ses
  bağları, dünya konumu ve kontrollü perde değişimiyle var olan one-shot
  oynatıcıya ulaşır. Mevcut balon sesi ve kural sesi aynı patlamada üst üste
  binmez. Sonraki sesler için aynı yol kullanılır.
- **Çalışma zamanı ve kabul.** PCM hazırlığı sahne yükleme ya da yazarlık
  aşamasında yapılır. Oyun olayı hazır örneği tetikler. Disk erişimi ve sentez
  ses Callback'ine taşınmaz. Mevcut ses kanalı sınırları ve kümeli patlama
  sayacıyla Studio, Player ve taşınabilir pakette kısa kabul yapılır. Ayak
  sesleri için daha sonra animasyon temas işaretleri ve zemin türü bağlanır.

Uygulanan ilk sahne `local_assets/minik_dunya/adventure/audio_acceptance/Minik_Dunya.rtp`.
Üç tarifte dörder varyant vardır. `game_design.audio_cues` tarifleri,
`game_session.rules` içindeki `audio.cue` eylemleri olay bağlarını taşır.
Kümeli patlama tek olay ve tek konumsal ses olarak ele alınır. Hazır, uygun
bir kural bulunmazsa mevcut balon sesi yolu kullanılır.
`scripts/test/rt_game_synthetic_audio_ipc.py --exercise-disposable` hazırlanmış
varyantları, eski balon sesiyle çakışmayı ve olay bağlarını sınar. Player için
`--player` eklenir.

2026-11-29 Windows kabulünde her iki uygulamada 12 varyant için 568.320
bayt PCM hazırlandı. Art arda ön dinleme farklı varyant seçti. Kapı ve
bölge kuralları birer sentetik efekt ve birer balon sesi üretti. Eski
balon sesi Studio'da kural devre dışıyken çaldı. Kural etkinleştiğinde
eski oynatma sayacı artmadı. Player'da gerçek bölge geçişi bir bildirim ve
bir balon sesi üretti.

Player'da sesli ve sessiz üçlü patlama için üçer adet 1,1 saniyelik
örnek alındı. Tüm süreç CPU medyanı sesli 1.078,1 ms, sessiz 1.093,8 ms
çıktı. Bu kısa örnekte fark süreç zamanlayıcısının ölçüm adımı düzeyinde,
dolayısıyla bağımsız ses maliyeti veya hız kazancı çıkarılamaz.
Testte açılan Studio ve Player süreçleri kapatıldı.

`game_session.start_on_play` RTP oturumunun Playtest veya Player açılışında
başlamasını denetler. `auto_start` izlenen kişiyle başlangıç seçeneğidir.
`authored.status/configure/clear` kaydedilen tanımı, mevcut
`status/start/stop/reset` çalışan oturumu yönetir. RTP oturumu tanımlamayan eski
sahneler için mevcut çalışma biçimi korunur.

## Canlı kabul ve devir kaydı

Aşağıdaki yollar repo köküne göredir. Yerel sahneleri kopyalarken RTP ile yanındaki
ikili/veri dosyalarını birlikte taşıyın. `.controller.json` dosyası olmadan açılışı
doğrulamak için eski yan dosyayı kopyalamayın. İkili dosyalara ve varlıklara ait
eksikleri yeni makineye taşımadan önce kaydedin.

| Sahne | Yol |
|---|---|
| Taşınan RTP ve kontrol profili | `local_assets/minik_dunya/adventure/player_acceptance_xbhielu5/Minik_Dunya.rtp` |
| Kapı ve balon | `local_assets/minik_dunya/adventure/interaction_acceptance/Minik_Dunya.rtp` |
| Kapı açılışı → balon kuralı | `local_assets/minik_dunya/adventure/rules_acceptance/Minik_Dunya.rtp` |
| Oyuncu bölge girişi → balon kuralı | `local_assets/minik_dunya/adventure/zone_acceptance/Minik_Dunya.rtp` |
| RTP girdi bağı | `local_assets/minik_dunya/adventure/input_acceptance/Minik_Dunya.rtp` |

Bu kabul sahneleri git tarafından göz ardı edilen yerel varlıklardır. Yeni makinede
klasörleri varlıklarıyla birlikte taşıyın. Yerel kopya kayıpsa
`local_assets/minik_dunya/adventure/native` RTP klasörünün kopyasına
`author_interaction_door.py` betiğini RTP yoluyla uygulayarak kapıyı yeniden ekleyin.
Kural sahnesinde `game_design.game_session` altında `start_on_play: true`,
`duration_seconds: 1800` ve `minik-door-burst` kimlikli kuralı kaydedin.
Kural `interaction.door` olayını `Macera_Interaction_Door` hedefi, `playing`
durumu ve `min_value: 0.5` ile eşler. Eylem `balloon.burst`, `count: 1`.
Bölge sahnesinde `Door approach` adlı `source: "player"` bölgesi vardır.
Sınırları `min: [-1.65, 5.85, -1.05]` ve `max: [0.65, 7.4, 0.25]`.
`minik-zone-burst` kuralı `playing` durumunda bu bölgenin `zone.enter`
olayını `balloon.burst` eylemine bağlar ve bir balon patlatır.
Canlı kabulde bölge dışında başlayıp test betiğinin komutlarıyla giriş ve çıkış yapın.

Girdi sahnesi, bölge sahnesinin kopyasıdır. Studio'da Game Design → Player character
and camera → Input bindings altında ayarlar yapılır. Apply player settings ile
uygulanıp RTP'ye kaydedilir. Şeması `game_design.third_person_controller.input_bindings`.
Kabul sahnesi `forward: ["J"]`, `interact: ["L"]`, `interact_mouse: "middle"`
ve `look_mouse: "right"` ayarlarını kullanır. Diğer anahtarlar varsayılanı alır.

Kullanıcı yeni Windows Studio ve Player derlemelerini hazırladıktan sonra repo
kökünden çalıştırın. Etkileşim ve kural testleri için ilgili sahneyi uygulamada açın
ve oyuncuyu kapının etkileşim mesafesinde kapıya baktırın. Testleri geçici oyun
durumunu değiştirebilecek kopyalarda kullanın.

```powershell
python scripts/test/rt_studio_play_paint_publish_ipc.py --exercise-disposable --third-person
python scripts/test/rt_minik_dunya_player_ipc.py --authored-controller --open local_assets/minik_dunya/adventure/player_acceptance_xbhielu5/Minik_Dunya.rtp
python scripts/test/rt_game_interaction_ipc.py
python scripts/test/rt_game_interaction_ipc.py --player
python scripts/test/rt_game_authored_session_ipc.py --exercise-disposable
python scripts/test/rt_game_authored_session_ipc.py --exercise-disposable --player
python scripts/test/rt_game_player_zone_ipc.py --zone 'Door approach' --exercise-disposable
python scripts/test/rt_game_player_zone_ipc.py --zone 'Door approach' --exercise-disposable --player
python scripts/test/rt_game_input_bindings_ipc.py --exercise-disposable
python scripts/test/rt_game_input_bindings_ipc.py --exercise-disposable --player
python scripts/test/rt_game_input_bindings_ipc.py --exercise-disposable --pointer
python scripts/test/rt_game_input_bindings_ipc.py --exercise-disposable --player --pointer
python scripts/test/rt_game_virtual_input_ipc.py --exercise-disposable
python scripts/test/rt_game_virtual_input_ipc.py --exercise-disposable --player
python scripts/test/rt_observe_spatial_ipc.py
python scripts/test/rt_observe_spatial_ipc.py --player
```

Canlı kabulden sonra faz satırına doğrulanan derlemeyi, uygulamayı ve sonucu yazın.
Kaynak denetimini, önceki derlemeyle geriye dönük açılışı ve yeni davranışın canlı
kabulünü ayrı kaydedin. Yeni oyun özelliğinin bir sonraki ajan tarafından devam
ettirilmesi için RTP alanını, ortak API adını, kabul sahnesini ve kalan engeli belirtin.

### Minik Dünya paket kabulü (2026-11-28)

- Standart çıktı `dist/RayTrophiPlayer/`, arşiv `dist/RayTrophiPlayer.zip`
  (193,6 MiB). Tek sahne `scenes/input_acceptance/Minik_Dunya.rtp`.
  Paketleyicinin taşınabilir algı bileşeni içe aktarım kontrolü geçti.
- ZIP bu bilgisayarda boş bir klasöre açıldı. Paket içindeki exe, `--project`
  ile paketin kendi RTP dosyasını `.controller.json` olmadan yükledi.
  Parametresiz ilk açılışta otomatik sahne yüklenmesi gözlenmedi.
- J ile hareket, L ve orta tıkla kapı açma geçti. W/E/sol tık etkisizdi.
  Kapı kuralı bir balon patlattı. Gizli resimde 11.793 ve arazide 20 yeni
  piksel boyandı. Raster BLAS/TLAS etkinliği sıfırdı.
- Test Player'ı kapatıldı. Başka bir bilgisayarda kabul henüz yapılmadı.
