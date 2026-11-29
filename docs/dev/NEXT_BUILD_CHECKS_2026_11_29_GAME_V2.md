# Sıradaki derleme kontrolleri — Oyun Motoru v2 partisi (2026-11-29)

> **Durum:** ARŞİV — 2026-11-29: commit'siz parti (Game Engine v2: üçüncü şahıs kontrolcü, etkileşim hedefi, yazılı oturum, `game.input_inject`, `observe.*`, hazırlanmış ses ipuçları, Jolt/RigidBody, balon HUD/Game Design UI, Player paketi). Her partide üzerine yazılır; önceki sürüm `NEXT_BUILD_CHECKS_2026_11_25_ANDROID.md` (ARŞİV).

## ⚠ ÖNCE OKU — TAM DERLEME GEREKİR

`JoltWorld.h`, `RigidBodySystem.h` ve `GameRuntime.h` içinde **yaygın struct düzeni değişti** (`JoltBodyDesc` +`is_sensor`/`heightfield_*`, `ContactEvent` +`is_sensor`, `Layers::SENSOR`, `RigidBodySystem` ortak dünya erişimi, `Game::Event` +`legacy_audio_played`). Kaynak: `AJAN_KOORDINASYON.md` §2 (2026-11-29 Faz 1.1: "~158 dosya derlenir"; 2026-11-29 Codex ses notu).

- Artımlı derleme eski `.obj` bırakırsa **erişim ihlali kod hatası gibi görünür** (rastgele çökme, `null+4i` benzeri adresler). Bunu hata diye raporlamadan önce Studio **ve** Player'ı TAM derle (Clean + Build).
- Kontrol: Studio ve Player exe zaman damgası, en yeni `RigidBodySystem.h` / `JoltWorld.h` değişiklik saatinden SONRA olmalı (CLAUDE.md "Eski binary").
- Bu liste yalnız notların **yazıldı ama doğrulanmadı** dediği maddeleri içerir. Notların "Windows canlı geçti" dediği maddeler en alttaki kısa "Referans" kısmındadır; yeni tam derlemeden sonra yalnız duman için bir kez koşulur.

Tüm IPC testleri **boş/atılabilir sahnede** koşar (`--exercise-disposable`); kullanıcının açık sahnesi varken koşturma, uygulamayı öldürme.

---

## Sıra: bağımsız ve hızlı → diğerlerini maskeleyenler sonra

### 1. Statik denetimler (uygulama gerekmez, saniyeler)
Kaynak: `GAME_ENGINE_V2_TECH_PLAN.md` Faz 1 satırı; `AJAN_KOORDINASYON.md` §2 Faz 1A/1C.
```powershell
python scripts/audit_ipc_capabilities.py
python scripts/gen_ipc_descriptors.py --check
python scripts/audit_player_includes.py
```
- **Ne görmen gerek:** üçü de temiz; notta kayıtlı sayı 796 dispatch edilen metot, 0 kırık tarif. `observe.spatial`, `observe.check_invariants`, `game.input_inject` capability tablosunda ve descriptor'da var.
- **Bozuksa ne demek:** dispatch değişti ama üretici koşmadı (bayat tablo) ya da capability unutuldu. `authorize()` fail-closed olduğu için metot **hatasız, sessizce reddedilir** — ajan o yeteneği hiç göremez.

### 2. Exe zaman damgası + temiz açılış (Studio, sonra Player)
Kaynak: CLAUDE.md "Eski binary"; yukarıdaki uyarı.
- **Ne görmen gerek:** iki exe de uyarıdaki header'lardan yeni; açılışta çökme yok; Studio'da bir rigid body'li sahne Play → Stop → Play yapılabiliyor.
- **Bozuksa ne demek:** açılışta/ilk Play'de erişim ihlali = neredeyse kesin bayat `.obj` (tam derle). Tam derlemeden sonra da sürüyorsa gerçek hata: `RigidBodySystem::resetRuntime()` artık `clearBodies()` yerine yalnız `*bodies_` gövdelerini kaldırıyor (§2 Faz 1.1) — sonraki madde 3'e bak.

### 3. Jolt ortak dünya — rigid body REGRESYONU (Studio)
Kaynak: `AJAN_KOORDINASYON.md` §2 Faz 1.1 (`resetRuntime` davranışı değişti). Faz 1.1'in kendi kabulü PASS; **eski rigid body davranışının bozulmadığı notlarda ölçülmemiş.**
- **Ne görmen gerek:** Studio'da düşen/çarpışan rigid body'li sahne (Playtest dışında) Play → Reset sonrası başlangıç konumuna dönüyor; Reset ikinci kez de aynı sonucu veriyor; gövde sayısı Reset sonrası artmıyor.
- **Bozuksa ne demek:** Reset ortak dünyada gövde bırakıyor (sızıntı: her Reset'te fazladan gövde, fizik giderek ağırlaşır) ya da dünyadaki harici gövdeyi siliyor (karakter kapsülü/collider kaybolur).
- ★ **SİNSİ (sessizce makul görünür):** kalıntı gövde görünmez; sahne "çalışıyor" gibi durur, yalnız birkaç Reset sonra kare süresi yavaş yavaş artar veya karakter hayalet bir collider'a çarpar. Gövde sayısını Reset öncesi/sonrası IPC ile karşılaştır, gözle yetinme.

### 4. Studio Game Design — ıslak boya yüzey satırı seçimi
Kaynak: `AJAN_KOORDINASYON.md` §3 (2026-11-27 Codex, Game Design wet paint row selection).
- **Ne görmen gerek:** SDF Workshop kopyasında "Wet paint surfaces" altındaki iki `14_Park_Floor` satırı seçilince her biri **kendi** roughness ve height/normal kontrollerini açıyor; viewport seçimi gerekmiyor.
- **Bozuksa ne demek:** iki satır aynı kontrolü paylaşıyorsa seçim anahtarı yüzey adı (çakışıyor), yüzey indeksi değil — bir yüzeyi düzenlemek ötekini de değiştirir.

### 5. Roughness tuval başlangıcı (boş Studio sahnesi)
Kaynak: `AJAN_KOORDINASYON.md` §3 (2026-11-27 Codex, roughness canvas initialization); mevcut test `scripts/test/rt_wet_paint_channels_ipc.py`.
- **Ne görmen gerek:** roughness 0.9'luk mat nesnede boya roughness kanalı açılır, ilk damladan ÖNCE temiz malzeme mat kalıyor; yalnız ıslak damla parlıyor, kuruyunca mata dönüyor; temiz reload/reset taban değeri koruyor. Aynısı yazılı roughness dokusuyla da tekrarlanır.
- **Bozuksa ne demek:** kanal açılınca tüm yüzey birden parlıyorsa tuval taban roughness yerine sıfır/varsayılanla başlıyor.
- ★ **SİNSİ:** sonuç "boya yüzeyi biraz parlak" gibi makul görünür; yalnız temiz yüzeyi damlasız bir kareyle **önce/sonra** kıyaslarsan fark çıkar.

### 6. Gizli resimlerin göreli proje yolları
Kaynak: `AJAN_KOORDINASYON.md` §3 (2026-11-27 Codex).
- **Ne görmen gerek:** Workshop SDF kopyasını aynı klasöre ve farklı klasöre yeni adla kaydet: yeni `<ad>_pictures` dizini oluşuyor, kayıttaki yollar göreli, yeniden açmadan ikinci kayıt da çalışıyor; Player'da kayıt yeniden açılınca gri yüzeyler boyayla açılıyor.
- **Bozuksa ne demek:** mutlak yol kalmış → proje başka klasöre/makineye taşınınca resimler sessizce boş (gri) kalır; kopya sahnede çalışıp taşınmış pakette bozulur.

### 7. Balon HUD ve %20 kademe ödülleri (Player; PC)
Kaynak: `AJAN_KOORDINASYON.md` §2 (2026-11-27 "%20 Kademe Ödül", "Elastik Blob", 2026-11-28 "HUD İlerleme Çubuğu"). Notlarda canlı PASS kaydı **yok**.
- **Ne görmen gerek:** 5 kademe (%20/%40/%60/%80/%100); çubukta %20/%40/%60/%80 bölme çizgileri; her kademede elastik sıçrama (~1,5 sn) ve çubuk+yüzde+başlık birlikte büyüyüp dönüyor; %40 ve %80'de hediye kutusu **yalnız tıklama/dokunma** (veya `claim_gift`) ile açılıyor, patlatma otomatik açmıyor; hediye açılınca halka + yıldız/konfeti patlaması; yazılar gökkuşağı, Türkçe karakterler bozulmuyor; F2 konsolu açıkken HUD gizli. IPC: `paint.wet_demo` `trigger_milestone {level:1..5}` ve `claim_gift`, `status.milestones_ui` yanıt veriyor.
- **Bozuksa ne demek:** hediye kendiliğinden açılıyorsa `popBalloons()` içindeki eski otomatik açma geri gelmiş; `trigger_milestone` sonucu `milestones_ui`'a yansımıyorsa HUD ile çekirdek ayrışmış (panel yalan söylüyor).
- ★ **SİNSİ — kare süresi sıçraması:** animasyonlu yazı artık sabit `font_size` ile çizilip `scaleDrawListVertices` ile ölçekleniyor (ImGui dinamik atlas yeniden rasterizasyonu → `vkQueueWaitIdle` kaldırıldı). Görüntü doğru görünür ama kutlama animasyonu sırasında `viewport.frame_timings` (capture KAPALI) tek karelik sıçrama gösteriyorsa bekleme geri gelmiştir; gözle fark edilmez.

### 8. Sınırlı kamera gezintisi + F2 Boya miktarı + TR/EN anahtarları
Kaynak: `AJAN_KOORDINASYON.md` §2 (2026-11-27 Sınırlı Kamera; Duvara Yönlü Ezme Boyası + F2 Boya Miktarı). Canlı PASS notu yok.
- **Ne görmen gerek:** sağ tık sürükle ±30° yaw / ±12° pitch ile sınırlı (2026-11-28 notu `PlayerBoundedCamera.h` sınırlarını ev konumunda yaw 28°, derinde 45° olarak genişletti); tekerlek/pinch yakınlaşma; `R`/`F9` yumuşak merkeze dönüş; balon tutulurken yakınlaşma yok; `debug_camera` veya kamera takibi açıkken kilitli. F2 → Oyun Ayarları'nda "Sınırlı kamera gezintisi" ve "Boya miktarı" (300..min(2400, üst sınır)) var, `player_game_settings.json` yazılıp geri okunuyor. Duvara ezerek patlatma boyayı duvara yönlendiriyor (jetlerin ~%75–80'i). TR/EN'de ham anahtar adı görünmüyor (notta 362/362).
- **Bozuksa ne demek:** ham anahtar metni = eksik/yanlış katalog; sınırlar uygulanmıyorsa ayar dosyası okunuyor ama kamera yoluna bağlanmamış (UI kendine ait durum tutuyor).

### 9. iGPU/Android kuruma tavanı — HARİCİ GPU'da 600 olmalı
Kaynak: `AJAN_KOORDINASYON.md` §2 (2026-11-27 akşam, `effectiveMaxPaintLifetimeSeconds()`).
- **Ne görmen gerek:** harici (ayrık) GPU'lu Windows'ta etkin kuruma tavanı 600 sn; yalnız `isLowPowerGpu()` iken 3,5 sn. `hidden_pictures.rtp` 17 yüzeyin hepsinde `lifetime_seconds = 3.5`.
- **Bozuksa ne demek:** ayrık GPU'da 3,5 çıkıyorsa güç sınıflaması yanlış; boya normalden çok erken kurur.
- ★ **SİNSİ:** kare süresi **iyileşir** (kuruma birikimi yok), yani hata "performans kazancı" gibi görünür; boyanın kuruma süresini bilinen bir yüzeyde saatle ölç.

### 10. Minik Dünya yerel Player — Ozz skin, Jolt kapsülü, takip kamerası, erişme animasyonu, konuma bağlı balon boyası
Kaynak: `AJAN_KOORDINASYON.md` §3 (2026-11-28 Codex: Ozz inverse bind düzeltmesi; kamera profili + erişme animasyonu; konuma bağlı balon listesi 5 → 11).
- **Ne görmen gerek:** karakter yürürken iskelet bozulmuyor (inverse bind düzeltmesi), kapsül zeminde duruyor, kamera karakteri önden/arkadan takip ediyor, fare bakışı çalışıyor; yakındaki balona uzanma animasyonu oynuyor; balon boyası konuma bağlı; konuma bağlı balon listesi **11** (eski Player varsayılanı beşe düşürüyordu); `viewport` raster BLAS/TLAS etkinliği sıfır.
- **Bozuksa ne demek:** burulmuş/şişmiş gövde = inverse bind hâlâ yanlış; listede beş balon = eski varsayılan geri gelmiş.

### 11. Yazılı kontrolcü profili — yan dosya KAZANMAMALI
Kaynak: `AJAN_KOORDINASYON.md` §2 (2026-11-28 `third_person_controller`: "alan varsa Player eski controller sidecar yerine RTP ayarını okur"). `GAME_RUNTIME_ROADMAP.md` canlı geçti diyor; **yine de sessiz hata sınıfı, taşınmış pakette ayrıca bak** (madde 13 ile birlikte).
```powershell
python scripts/test/rt_minik_dunya_player_ipc.py --authored-controller --open local_assets/minik_dunya/adventure/player_acceptance_xbhielu5/Minik_Dunya.rtp
```
- **Ne görmen gerek:** `.controller.json` olmayan kopyada da RTP'deki hız/kamera/bağlar geçerli (J ile hareket, W değil).
- **Bozuksa ne demek:** karakter varsayılan W/hızla gidiyorsa RTP alanı okunmuyor, yan dosya ya da yerleşik varsayılan kazanıyor.
- ★ **SİNSİ (en sinsi madde):** karakter hareket eder, kamera çalışır, hiçbir hata yok — yalnız **yanlış ayarla**. Kabul sahnesi `forward: ["J"]` kullandığı için W'nin etkisiz kalması bunun tek ayırt edicisidir; ayarın varsayılanla çakıştığı bir sahnede yanlışlık görünmez.

### 12. Etkileşim ve kural boşlukları (notlarda "ölçülmedi" denenler)
Kaynak: `GAME_RUNTIME_ROADMAP.md` faz tablosu (Ortak Etkileş, RTP girdi bağları, Yerel oyuncu bölge olayları).
- **12a. Kapıyı tekrar kapatma:** `interaction.door` kapanışta değer 0 yollar; kural `min_value: 0.5` ile eşlendiği için kapanış balon patlatmamalı. **Ne görmen gerek:** aç → 1 patlama; kapat → ek patlama yok, olay değeri 0. **Bozuksa:** kapanış da kuralı tetikliyor (eşik yok sayılıyor).
- **12b. Doğrudan balon seçimi** (kapı değil): aynı `interact` aksiyonu yakın, görüşü açık balona uygulanıyor. **Bozuksa:** yalnız kapı hedefi çalışıyor, genel hedef türü kapalı kalmış.
- **12c. Açılmış kapı başlangıç noktasından seçilemedi** (notta bilinen kısıt). **Ne görmen gerek:** davranışı netleştir: açık kapıdan tekrar etkileşim gerekiyorsa hedef nokta kapı geometrisiyle birlikte dönmeli. **Bozuksa:** kapı kapatılamaz.
- **12d. Bölge `source` yok → `tracked` sessizce:** `source` eksik bir bölge yerel karakter için **hiç tetiklenmez**. **Ne görmen gerek:** `Door approach` `source: "player"` olarak kayıtlı; `rt_game_player_zone_ipc.py --zone 'Door approach' --exercise-disposable` (+ `--player`) bir giriş ve bir çıkış sayıyor, izlenen kişi sayısı 0.
  ★ **SİNSİ:** bölge yazıldı, hata yok, kural yok; olay hiç gelmediği için "çalışmıyor" değil "sessiz" görünür. `zone.enter` sayısı 0 kalıyorsa önce `source` alanına bak.
- Komutlar: `rt_game_interaction_ipc.py`, `rt_game_authored_session_ipc.py`, `rt_game_input_bindings_ipc.py` (`--pointer` dahil), hepsi `--exercise-disposable` ve `--player` ile.

### 13. Taşınabilir Player paketi — AYRI MAKİNE ve parametresiz açılış
Kaynak: `GAME_RUNTIME_ROADMAP.md` ("Taşınabilir paket", "Minik Dünya paket kabulü 2026-11-28"); `PLAYER_PACKAGING.md`; `AJAN_KOORDINASYON.md` kural 7.
```powershell
./scripts/package_player.ps1   # tek ortak çıktı: dist/RayTrophiPlayer
```
- **Ne görmen gerek:** ZIP başka bir bilgisayarda boş klasöre açılınca `--project` ile paketteki RTP yükleniyor, `.controller.json` olmadan J/L/orta tık ve kapı kuralı çalışıyor; sesler ve algı runtime/model pakette (`-NoSceneAudio`/`-NoPerception` KULLANILMADI). **Parametresiz ilk açılışta** tek sahnenin otomatik yüklenip yüklenmediği notta "gözlenmedi" — şimdi gözle.
- **Bozuksa ne demek:** parametresiz açılış boş/menü ekranı veriyorsa paket "çalışıyor ama kullanıcı sahneyi göremiyor"; ayrı makinede kayıp DLL/yol = pakette yerel `local_assets` bağımlılığı sızmış.
- ★ **SİNSİ:** geliştirme makinesinde her şey geçer, çünkü `local_assets/` ve git-ignore'lu yan dosyalar orada vardır; yalnızca temiz makine eksikliği gösterir.

### 14. Hazırlanmış ses ipuçları (sentetik ses) — maliyet ve Android
Kaynak: `GAME_RUNTIME_ROADMAP.md` ("Oyun olaylarından sentetik ses"); `AJAN_KOORDINASYON.md` §2 (2026-11-28 `audio_cues`, `renderSyntheticAudio`). Windows işlevsel kabul geçti; kalan:
- **Ne görmen gerek:** (a) üçlü patlamada bağımsız ses CPU maliyeti için ölçüm adımı yetmedi (sesli 1.078,1 ms / sessiz 1.093,8 ms tüm süreç medyanı) — daha uzun/yoğun ölçümde fark ya da "fark yok" net çıkıyor; (b) PCM hazırlığı sahne yüklemede yapılıyor, oyun olayı anında hazır örneği tetikliyor (ses callback'inde disk/sentez yok); (c) Android'de aynı ses tetikleniyor — **ARM64 yalnız sözdizimi kontrolünden geçti, çalıştırılmadı.**
- **Bozuksa ne demek:** ilk tetiklemede takılma = PCM hazırlığı olay anına kaymış; Android'de sessizlik = ses yolu hiç doğrulanmamış demektir (kod yolu Windows'a özgü varsayım taşıyor olabilir).
- ★ **SİNSİ:** eski balon sesi ile yeni sentetik ses aynı patlamada ÜST ÜSTE binmemeli; çift ses "daha dolgun" duyulur, hata gibi gelmez. `legacy_audio_played` sayacı artmamalı (kural etkinken).

### 15. Dokunmatik girdi ve Android çalıştırması (kapsam dışı olarak notlanmış)
Kaynak: `GAME_RUNTIME_ROADMAP.md` ("Dokunmatik canlı kabul kapsamı dışında"; "ARM64 sözdizimi kontrolleri geçti").
- **Ne görmen gerek:** yalnız bu partinin APK'sı üretilirse: dokunma ile etkileşim, hediye kutusu dokunma ile açılıyor, pinch yakınlaşma sınırlı. Aksi hâlde bu madde **atlanır ve "doğrulanmadı" kalır** — geçti diye işaretleme.
- **Bozuksa ne demek:** dokunmatik yolu fare varsayımıyla yazıldıysa Android'de etkileşim tamamen ölü olur, Windows testi bunu göstermez.

### 16. Gözle (açık, sebep bilinmiyor): Omix X700 device lost
Kaynak: `AJAN_KOORDINASYON.md` §3 (2026-11-25 Codex, Omix `RayTrophiStartup` logcat); `PLAYER_ANDROID_PERF_PLAN.md` "Açık teşhis: Omix device lost".
- **Durum:** son APK derlemesinde **tekrar etmedi; sebep bilinmiyor. Çözüldü sayılmaz.**
- **Tekrar ederse:** `adb logcat -d -v threadtime -s RayTrophiStartup:W` çıktısını ve Player'ın `[GpuBreadcrumb]` kırıntı izini kaydet (breadcrumb Player'da varsayılan kapalı: `RAYTROPHI_GPU_BREADCRUMBS=1` ile aç). İzi almadan APK'yı yeniden kurma.
- **Neden sinsi:** tekrarlanmaması "düzeldi" gibi okunur; aynı sürücüde zamanlama değişimi sorunu gizlemiş olabilir.

---

## Referans — notlarda "Windows canlı geçti" (yalnız tam derleme sonrası duman)

Yeniden doğrulama listesi değil; tam derlemeden sonra tek seferde, hızlı. Kaynak: `GAME_RUNTIME_ROADMAP.md` faz tablosu, `GAME_ENGINE_V2_TECH_PLAN.md` başlık notu.
```powershell
python scripts/test/rt_game_virtual_input_ipc.py --exercise-disposable           # +  --player
python scripts/test/rt_observe_spatial_ipc.py                                    # +  --player
python scripts/test/rt_game_jolt_unified_ipc.py --exercise-disposable            # +  --player
python scripts/test/rt_game_synthetic_audio_ipc.py --exercise-disposable         # +  --player
```
- `game.input_inject`: pencere odağı olmadan `move` ≈ 0,5624 m, `yaw` ≈ 0,2500 rad; `clear` sıfırlıyor.
- `observe.spatial` 29/29; `observe.check_invariants` `ok=True`, 0 ihlal.
- Ortak Jolt: `shared_physics_world=True`, `owned_colliders=1`.
- Studio Playtest durdurulunca editör kamerası geri yükleniyor.

## Önceki partilerden devralınanlar

Android/Mali partisinin ve 2026-11-25..27 Windows Player/Studio kalemlerinin ayrıntısı: `NEXT_BUILD_CHECKS_2026_11_25_ANDROID.md` (ARŞİV, geçti/kaldı işaretlenmedi) ve `AJAN_KOORDINASYON.md` §3'te hâlâ açık duran satırlar.

## Ek (2026-11-29 Claude) — GameModule kaydı adım 1 (ARTIMLI, bağımsız; diğer maddelerden önce koşulabilir)

Kaynak: `GAME_MODULE_BOUNDARY.md`. Yeni .cpp: `Game/GameModule.cpp`, `Paint/PaintGameModule.cpp`, `Core/AppGameModules.cpp` (Studio + Player üretilmiş vcxproj + Android cmake).

G1. **Bağlama (link):** Studio ve Player derlenir; `registerAppGameModules` / `Paint::registerGameModule` için LNK2019 yok.
   - Bozuksa: yeni .cpp projelerden birine girmemiş (Player için `scripts/gen_player_vcxproj.py`, Android için `gen_player_android_cmake.py`).
G2. **`python scripts/test/rt_game_modules_ipc.py`** (Studio, sonra `--player`): `game.modules` → modüller `game.core` + `paint`; `paint.dab`→paint, `audio.cue`→game.core, `balloon.pop`→paint; bilinmeyen aksiyonlu kural `unsupported_rule_action`, bilinmeyen olay `invalid_game_event_type` ile reddedilir.
   - Bozuksa: `paint` modülü listede yoksa bağlama kökü çağrılmıyor; log'da `[GameModule]` satırı varsa çift kayıt.
G3. **Davranış aynı mı:** Boyama Odası / Gizli Resimler sahnesinde balon patlat → boya düşer, `room.reset` (oturum sonu otomatik sıfırlama dahil) boyayı siler VE balonları geri getirir, kapsama yüzdesi sıfırlamadan hemen sonra 0'a iner.
   - ★ Sinsi olan: kurallar sessizce hiç tetiklenmez — oyun "sakin" görünür, hata yok. `game.rules` / oturum anlık görüntüsünde `fires` sayacı artmıyorsa kural doğrulaması bir alanı reddetmiştir (`configure` hatası log'da). Eskiden bilinmeyen alan `unknown_action_field` verirdi; şimdi bilinmeyen TÜR önce `unsupported_rule_action` verir.
G4. **Adım 2 kancaları (ARTIMLI; GameModule.h değişti → onu include eden ~9 .cpp yeniden derlenir):** `rt_game_modules_ipc.py` → `hooks` içinde `paint` ve 10 fazın hepsi.
   - Bozuksa: faz eksikse kanca kaydı atlanmış; `[GameModule]` log satırına bak.
G5. **Player'da proje aç (Gizli Resimler):** yükleme `game_design` aşamasından `first_frame`'e geçer, durum metni ("applied: N paint surface(s)") görünür, yazılı oturum başlar; balon patlat → boya düşer ve görünür (publish), perf listesinde `simulation.balloon_demo` ve `simulation.wet_paint` satırları var.
   - ★ Sinsi olan: boya GPU'da işleniyor ama ekrana hiç gelmiyor (publish kancası çağrılmıyor) ya da yükleme `game_design`'da asılı kalıyor (setup_pending hiç false olmuyor). İkisi de hatasız görünür.
   - Bozuksa: `wet_paint_publishes` sayacı artmıyorsa publish döngüsü; aşama takılıyorsa `apply_setup`.
G6. **Adım 3 (TAM derleme — GameRuntime.h; Jolt/RigidBody tam derlemesiyle aynı tur):** `rt_game_modules_ipc.py` → `interaction_providers`: door/game.core/false, balloon/paint/true.
G7. **Minik Dünya (üçüncü şahıs):** kapıya bak → ipucu çıkar, etkileş → kapı açılır/kapanır ve `interaction.door` olayı gelir. Gizli Resimler'de karaktere balon seçtir → uzanma klibi oynar, balon patlar. `game.session` operation `interaction.status` → `selection.type` "door"/"balloon".
   - Bozuksa: seçim hiç gelmiyorsa sağlayıcı kaydı; balonda uzanma klibi yoksa `reach_animation` kopyalanmıyor.
G8. **Studio Play (`rt_studio_playtest_ipc.py`):** Play → autostart'lı demo başlar, `game.playtest status` → `modules.paint.started_by_playtest == true`; Stop → demo durur.
   - ★ Sinsi olan: oturum sonunda oda temizlenmiyor (boya kalıyor, balonlar dönmüyor) — `on_event` kancası çağrılmıyorsa hata yok, yalnız sonraki çocuk kirli odayla başlar. Oturumu `game.session reset` ile bitirip boyanın silindiğine bak.
G9. **GameDesign bölünmesi:** `python scripts/test/rt_game_design_roundtrip_ipc.py` (Studio) → kaydet/aç sonrası belge aynı, durum "applied:" ile başlar. Minik Dünya'yı aç → kontrolcü profili, kapı hedefleri ve ses ipuçları yüklenir (`game.session` `controller.status` / `interaction.status` / `audio_cues.status`), log'da `[GameDesign] design section key collision` YOK.
   - ★ Sinsi olan: belge kaydediliyor ama bir modül bölümü eksik çıkıyor (ör. `balloon_demo` kayboluyor) — açılışta demo hazırlanmaz, hata yok. Gizli Resimler'i Studio'da kaydet → `.rtp` içindeki `game_design` anahtarlarını say (version, wet_paint, balloon_demo, hidden_objects, game_session…).
   - Bozuksa: anahtar eksikse `design_save` kancası; yüklenmiyorsa `design_apply` ya da game.core kanca kaydı.
G10. **Player girdi (Windows Player + Android APK):** fareyle/dokunarak balon tut-taşı-bırak → patlar; taşırken kamera DÖNMEZ; %40 hediye kutusuna dokun → açılır; F9 → oda temizlenir, kamera eve döner; uygulama kapanışında asılı işaretçi yok.
   - ★ Sinsi olan: balon taşınırken kamera da dönüyor (`input_captured` bağlanmamış) — oynanır ama "kaygan" hissedilir, kimse hata demez.
   - Bozuksa: hiç tepki yoksa `route_input`/`flush_input` kaydı (`game.modules` → paint phases).
G11. **Player ayarları (operatör konsolu "Oyun" sekmesi):** bütün alanlar dolu görünür; balon sayısını değiştir → uygula → sahneye yansır; Kaydet → Player'ı yeniden aç → ayar geri gelir (yeni v2 dosya). İlk açılışta eski v1 profili için log'da "player game settings v1 profile ignored" uyarısı beklenir — bu doğru davranış.
   - Bozuksa: alan boşsa `settings_values`/`settings_limits` birleştirmesi; "unknown game setting" alıyorsan anahtar yönlendirme.

**Sonuç (2026-11-29, Studio 11:43 / Player 12:03):** G1, G2, G4, G6, G8 (playtest) IPC ile PASS; projeli Player donması (ayar kabuğu `items()` sarkması) bulundu, düzeltildi, doğrulandı. G3/G5/G7 kapı-bölge-ses testleri "kapı görüşte"/elle yürüme ön koşulu ister; G9'un otomatik testi bayat (workshop'ta `PaintFloor` yok). **AÇIK:** G10–G11 elle (Player + Android), Studio'yu donma düzeltmesiyle yeniden derle. Ayrıntı `GAME_MODULE_BOUNDARY.md` "Canlı kabul".
