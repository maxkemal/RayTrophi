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
  yolunda işler. Genel bölümler (`character_controller` (2026-12-08 öncesi adı `third_person_controller`), `interaction_targets`,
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

## Proje Input Map

Studio'da Game Editors → Input Map veya View → Game Tools → Input Map üzerinden
aksiyon ekleyin. Aksiyon kimliği küçük harfle başlar ve 64 karaktere kadar
küçük ASCII harf, rakam, `_`, `-` veya `.` içerir. Proje en çok 64 aksiyon,
her aksiyon en çok sekiz bağ içerir. Aynı fiziksel kontrol veya kesişen
dokunma bölgeleri için panel doğrulama hatası gösterir. Apply Input Map
taslağı undo geçmişine alır, Revert Draft son uygulanan içeriği geri getirir.
Projeyi kaydettiğinizde eşlemeler RTP'deki `game_design.input_map` alanına yazılır.

Klavye fiziksel SDL tuşlarına, gamepad standart SDL düğmelerine veya eksenin
eşik aşan yönüne bağlanır. Dokunma bölgesi pencereye göre normalleştirilmiş
`[sol, üst, genişlik, yükseklik]` değerleridir. Alanı önizlemede sürükleyebilir
veya sayı girebilirsiniz. Bölgenin içinde başlayan parmak kaldırılana kadar
aksiyonu tutar. Bölgeler runtime'a görünür bir düğme çizmez. Görsel işaretler
için HUD Canvas kullanılabilir.

Studio Playtest ve Player, ilk bağ basıldığında `input.pressed`, tutulan son
bağ bırakıldığında `input.released` gönderir. Olayın `target` alanı aksiyon
kimliğidir. Örneğin `{"type":"event","event":"input.pressed","target":"interact_alt"}`
bir Rules v2 koşuludur. Mevcut üçüncü şahıs hareket bağları ayrı durur.
Klavye ve gamepad eşlemeleri mevcut hareket girdilerine ek olay üretir.
Sahiplenilmiş dokunma hareketleri kameraya tekrar iletilmez.

Python `rt.game.input_map(operation, config)` ve IPC `game.input_map` için
`status` uygulanan aksiyonları, tutulan aksiyonları, gamepad sayısını ve
son eşlenmiş SDL tuş basışını (`last_mapped_key_down`) döndürür.
Bu alan tuşu, aksiyon kimliğini ve basışın engellenip engellenmediğini gösterir.
Player'da menü, metin girişi ve açılır pencere klavye eşlemelerini engeller.
`validate` ile `configure`, `config.actions` dizisini alır.
`configure` Studio'da çalışır. Player'da kullanılacak ayar RTP'den gelir.

```json
{
  "actions": [
    {
      "id": "interact_alt",
      "bindings": [
        {"device":"keyboard","key":"Space"},
        {"device":"gamepad","button":"a"},
        {"device":"gamepad_axis","axis":"righttrigger","direction":1,"threshold":0.55},
        {"device":"touch","rect":[0.75,0.75,0.20,0.20]}
      ]
    }
  ]
}
```

`scripts/test/rt_input_map_ipc.py` ortak şema doğrulamasını ve isteğe bağlı
yalıtılmış Studio RTP/undo kabulünü çalıştırır. Manuel kabulde dar ve geniş
dock, klavye ile form, fareyle dokunma bölgesi, gerçek gamepad tak/çıkar ve
çoklu dokunma sınanır.

Player klavye kabulünde Space eşlemesi bulunan test RTP'si açılır ve
`game.trace` başlatılır. Operatör menüsünde Space basışı `blocked:true`
olarak görünür. Menü kapatıldıktan sonraki basış `blocked:false` olmalı
ve oyun izinde eşlenen aksiyon için bir basma ve bir bırakma oluşmalıdır.
Sonucu `python -B scripts/test/rt_input_map_ipc.py --player --expect-key Space`
ile harici terminalden kontrol edin.

Otomatik IPC kabulü için Player'a aktif bir kural veya script içeren geçici
RTP yükleyin. `--player --exercise-key-tap Space` eşlenmiş Space'i Player
olay kuyruğunda sentetik olarak çalıştırır. Açık menüde engellemenin ve
kapanınca oyun izine basma/bırakma çiftinin ulaşmasının kontrolünü yapar.

## Projeye bağlı prefablar

Game Editors → Linked Prefabs altında bir veya daha fazla statik flat mesh
seçerek projeye bir kaynak ekleyin. Kaynak, mesh'in yerel pozisyon ve normal
verisini ve düzenleme transformunu RTP içinde saklar. Bir kaynaktan birden
fazla isimli örnek oluşturulabilir. Spawn sırasında verilen konum ötelemesi,
örneğin yerleşimi olarak kaynak değerlerine eklenir.

Örnek üyelerini sahnenin normal transform araçlarıyla düzenleyin. Panel
kaynağın transformundan ayrılan üyeleri override olarak gösterir. Apply to
Source, seçili örneğin override'ını kaynak pozuna işler. Aynı kaynakta
devralınan üyeler güncellenir ve diğer örneklerin yerel override'ları korunur.
Revert Overrides üyeleri kaynak pozuna döndürür. Unlink Instance sahne
üyelerini koruyarak bağlantıyı kaldırır. Bu işlemler undo/redo'da ve RTP
kaydında yer alır. Üye adı değişiklikleri bağlantıyı korur.

Panelde bir örnek ve ardından üyenin **materials** satırını açın. Her slot
geçerli örnek materyalini, kaynak materyalini ve override durumunu gösterir.
Listeden bir proje materyali seçmek o slotu örneğe sabitler. Aynı materyal
birden fazla slota atanabilir ve slotların kimliği korunur. **Materials**
kapsamı seçiliyken Apply to Source sadece materyalleri kaynağa aktarır ve
devralan örnekleri günceller. Revert Overrides materyalleri kaynağa döndürür
ve yerel sabitlemeyi kaldırır. İkisi de undo/redo kapsamındadır.

Kaynaklar proje materyallerine adla başvurur. RTP, kaynak slot düzenini ve
yerel sabitlemeleri saklar. Örneğin güncel materyal kimlikleri, render için
zaten kullanılan flat mesh verisinden yüklenir. Eski kaynaklar tek varsayılan
slotla açılır. Geometri ve UV kopyaları WorldBlueprint üzerinden
oluşturulur. Animasyon, geometri override'ı ve iç içe kaynaklar sonraki
kapsamda.

Studio, Python `rt.prefab.linked(operation, config)` ve IPC `prefab.linked`
aynı işlemleri kullanır. `source_create {id,names}`,
`instantiate {source,instance,offset}`, `set_material {instance,member,slot,material}`,
`apply|revert {instance,kind?}`, `unlink {instance}` ve `status` desteklenir.
`kind` değeri `all`, `transform` veya `material` olabilir ve varsayılanı
`all` değeridir. Slot numarası sıfırdan başlar. Üye düzeyinde `overridden`
transform durumunu, `material_slots` ise her materyal slotunun durumunu
gösterir. Player, RTP'den yüklenen kaynak ve örnek durumunu `status` ile
okuyabilir.

`python -B scripts/test/rt_linked_prefab_ipc.py` yalıtılmış bir Studio'da
kaynak, iki örnek, materyal ve transform override yayılımı, geri alma, RTP
yeniden açma ve kaynağa eşit sabitlenmiş materyalin korunmasını sınar.
`--player`, aynı RTP'yi açık olan yalıtılmış Player'da yükleyerek slot
durumunu ve sahne materyal bağını sınar.

Sonraki artımlı Windows Studio + Player derlemesinde bu IPC kabulü çalışacak.
Studio panelinde çok slotlu bir statik mesh ile iki slotu aynı materyale
atayıp birini geri alın. Diğer slotun kimliğini koruduğunu kontrol edin.
Panelin dar ve geniş dock'ta, desteklenen UI ölçeklerinde, klavye ve fareyle
kullanımını doğrulayın.

Player tarafında aynı balon RTP'sini ve grafik ayarlarını kullanarak
`game.modules` içinde `paint` modülünü, balon tutma/patlatma ve boya
üretimini doğrulayın. Eski ve yeni Player'ın IPC kare süresi
telemetrisini boşta ve patlatma sırasında karşılaştırın. Materyal override
Player'da kare başına çalışmaz. Yeni Input Map, eşleşen dokunma bölgesini
oyun modülünden önce tüketir. İncelenen atölye RTP'sinde ve paketlenmiş
gizli resim sahnesinde Input Map bulunmuyor.

## Modül tanımlı Game Design Inspector

Game Design içinde açık modüller kendi ayar kartlarını kaydeder. İlk kart
Paint modülünün **Living Park** seçeneklerini sunar. Demo hazır olduğunda
**Park flowers** ve **Animated park objects** alanlarını değiştirip **Apply**
ile tek undo adımı olarak uygulayın. **Discard** taslağı bırakır. Başka bir
istemci değerleri değiştirirse panel eski taslağın uygulanmasını engeller.
Gelişmiş boya aracı Game Design içindeki mevcut kartında kalır.

Studio ve Python `rt.game.session(operation, config)` ile IPC `game.session`
aynı girişleri kullanır. `module_inspector.status {}` açık modüllerin alan
tanımlarını, kullanılabilirliğini ve güncel değerlerini döndürür.
`module_inspector.configure {module,values}` Studio'da kısmi bir mantıksal
alan yaması uygular. Bilinmeyen alan veya yanlış tür tüm yamayı reddeder.
Player aynı sorguyla okur. Paint bu iki değeri mevcut
`game_design.balloon_demo.park_life` bölümünden yükler ve buraya kaydeder.

Sonraki tek Windows Release x64 Studio + Player artımlı derlemesinden sonra
yalıtılmış süreçlerle aynı IPC kabul grubunu çalıştırın.

1. Boş Studio ve Player açıkken `python -B scripts/test/rt_linked_prefab_ipc.py --player`.
2. Studio'da atölye sahnesinin bir test kopyasını açın. Ayrı terminalde
   `python -B scripts/test/rt_module_inspector_ipc.py --exercise-disposable --scene <test RTP> --roundtrip <yeni RTP>`.
   Bu test geçersiz yamayı, undo/redo'yu ve değiştirilmiş değerlerin RTP'den geri yüklenmesini sınar.
3. `python -B scripts/test/rt_module_inspector_ipc.py --player --exercise-disposable --scene <yeni RTP>`
   aynı kayıtta Player okumasını ve yazma reddini sınar.
4. Studio kartını dar ve geniş panelde, desteklenen UI ölçeklerinde ve
   klavye/fare ile kontrol edin. Bu panel kabulü ekran otomasyonu gerektirmez.

**2026-12-03 canlı IPC sonucu.** Kullanıcının Release x64 artımlı grubunda
prefab materyal testi geçti. Geçici iki slotlu mesh ayrıca aynı materyalin
iki slota atanmasını, bir slotun bağımsız değiştirilmesini, Apply ve Revert
sonucunu ve Player RTP açılışını doğruladı. Living Park'ta hatalı yamalar
değişiklik yapmadan reddedildi. Geçici RTP'ye yerleştirilen iki değer Studio
ve Player'da hem Inspector'dan hem çalışma zamanı durumundan okundu.
Player yazmayı reddetti. Studio'da geçerli yazmayı engelleyen eski boş ayar
kontrolü `park_life` için düzeltildi. `/Zs` iki hedefte geçti. Yeni ikilide
Studio geçerli yazma, undo/redo ve RTP kaydet/aç kabulü açık. Düzeltme
sıradaki plan fazının uygulaması tamamlandığında ortak artımlı Windows
derlemesine ve IPC kabulüne alınacak.

## Oyuncu menüsü şablonu ve güvenli alan

HUD Canvas içindeki **Add Player Menu**, mevcut HUD'a ana menü, duraklatma,
ayarlar ve oyun içi duraklatma düğmesini ekler. Öğeleri düzenleyin ve RTP'yi
kaydedin. Şablon tek undo adımıdır. Aynı kimlikte bir öğe varsa herhangi
bir öğe eklenmeden işlem reddedilir.

Şablonlu proje ana menüyü açar. **Play** oyun girişini açar. **Pause** oyun
saatini durdurur ve **Resume** devam eder. **Settings** oyun HUD'unu
gösterip gizleyebilir. Menü fare ve dokunmayla seçilebilir. Klavyede
Tab/yön tuşları ve Enter, gamepad'de D-pad ve A kullanılır. Escape/B
duraklatma veya geri dönme eylemlerini çalıştırır. Android'in yerel
başlatıcı menüsü kendi giriş önceliğini korur.

**Preview page** ile sayfa, **Preview safe area** ile standart kenar
payı ya da sol/üst ekran kesiği simülasyonu seçilir. **Keep inside safe area**
işaretli öğeler yeniden boyutlandırılır ve güvenli dikdörtgen içinde tutulur.
Windows önizlemesi en az %5 pay kullanır. Android Player aynı hesabın
kenarlarına fiziksel ekran kesikleri ve görünür sistem çubuklarını ekler.
Önceden kaydedilmiş HUD öğeleri kendi yerleşimlerini korur.

Studio, Python `rt.hud.apply_template(template="player_menu")` ve IPC
`hud.apply_template {template}` aynı işlemi kullanır. `hud.menu {action}`
çalışan sayfayı yönetir. `hud.status {canvas_size,safe_insets?,menu_page?}`
önizleme dikdörtgeni ve her öğenin güvenli alana sığıp sığmadığını döndürür.

Living Park düzeltmesiyle aynı Windows Release x64 Studio + Player
artımlı derlemesinin ardından, açık ve yalıtılmış uygulamalarla ayrı
terminalden çalıştırın.

1. Boş Studio projesinde `python -B scripts/test/rt_hud_menu_ipc.py --exercise-disposable --roundtrip <yeni RTP>`.
2. `python -B scripts/test/rt_hud_menu_ipc.py --player --scene <yeni RTP>`.
   İki komut sayfa geçişlerini, bozuk girdileri ve yatay, dikey ve 4:3
   güvenli alan örneklerini sınar.
3. Yukarıdaki `rt_module_inspector_ipc.py` Studio ve Player kabulünü
   atölye sahnesinin geçici kopyasında çalıştırın.
4. Paneli dar ve geniş görünümde farklı UI ölçekleriyle kontrol edin.
   Android kesik ve dokunma kabulü, fiziksel bir cihazda ayrı çalıştırılır.

**2026-12-03 Windows canlı IPC kabulü geçti.** Studio şablon ekleme,
çakışma reddi, undo/redo ve RTP kaydet–aç geçti. Studio ve Player'da
yatay, dikey ve 4:3 güvenli alan dikdörtgenleri, sayfa görünürlüğü ve
menü geçişleri doğrulandı. Gameplay script sayacı iki uygulamada ana
menü, duraklatma ve ayarlar açıkken sabit kaldı, Resume ile ilerledi.
Living Park geçerli yazma, hatalı yamanın geri çevrilmesi, undo/redo,
Studio RTP kaydet–aç ve Player salt okunur yükleme geçti. Fiziksel
giriş ve Android ekran kesiği kabulü açık.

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
uygulanıp RTP'ye kaydedilir. Şeması `game_design.character_controller.input_bindings`.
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
