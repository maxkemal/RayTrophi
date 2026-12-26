# Yaşayan Dünya: iş paketleri, sınırlar ve kurallar

> **Durum:** AKTİF — 2026-12-22. **Sözleşme DONDU (kapı 0 geçildi):** S1–S3 bitti, itirazlar §3.1'de karara bağlandı. W1–W4, P1, P2, B1 ve B2 yazıldı ve bağlandı, motorla derlenmedi. Sıra §4.0 kuyruklarında. Kararlar [LIVING_WORLD_PLAN.md](LIVING_WORLD_PLAN.md) §2'de, böcek davranışı [LIVING_WORLD_INSECTS.md](LIVING_WORLD_INSECTS.md) içinde.

Bir ajan işe başlarken yalnız üç yer okur: bu dosyanın §1–§3'ü, kendi paketinin satırı ve panonun §1'i.

## 1. Çakışmayı önleyen kurallar

1. **Her dosyanın tek yazarı var** (§2). Başkasının dosyasında hata gören düzeltmez, panoda §4'e yazar.
2. **Bağlama dosyalarına yalnız Claude yazar.** Son 12 commit'te en çok değişen dosyalar bunlar. Diğer ajanlar paketin sonunda bir **bağlama notu** bırakır (§5).
   - Kayıt: `RtIpc.cpp`, `RtPython.cpp`, `RtIpcSecurity.cpp`, `RtPlayerIpcPolicy.h`, `StudioOnlyIpcHost.cpp`
   - Üretilen ve listeler: `ipc_descriptor_overlay.json`, `RtIpcMethodDescriptors.cpp`, `audit_ipc_capabilities.py`, dört `.vcxproj`/`.filters`, `player_include_manifest.json`, `player_sources.cmake`
   - Çekirdek: `VulkanBackend*`, `VulkanViewportBackend*`, `RayFusionSceneAS.cpp`, `RuntimeSceneViewer.cpp`, `Main.cpp`, `ProjectManager.cpp`, ortak shader'lar
   - Bu kural yalnız Yaşayan Dünya paketleri içindir. Codex'in süren bitki işi eskisi gibi §1'e yazarak ilerler.
3. **Sözleşme önce donar.** Paylaşılan başlıkları Claude yazar (dalga 0). Donduktan sonra değişiklik isteği panoya yazılır; kabul edilen değişiklik panonun §2'sine girer.
4. **Bağımlılık yönü:** `LiveWorld/` hiçbir üst katmanı bilmez. `Fauna/` yalnız `LiveWorld/` başlıklarını bilir. `Vegetation/`, `Game/`, `Paint/` onları kullanabilir, tersi olmaz.
5. **Eksik parça beklenmez.** Başka paketi bekleyen ajan, sözleşmedeki arayüzün sahte uygulamasını kendi testinde yazar ve ilerler.
6. **Paket biter, ajan sıradakine geçer** (kullanıcı kararı, 2026-12-22). Sıra §4.0'dadır; Claude'un incelemesi ya da bağlaması **beklenmez**. Kuyruk bitince ya da sözleşme değişikliği gerekince durulur.
   Güven kod incelemesine değil, teste dayanır. Bir paket ancak şunlarla biter:
   - §4.0.1'deki kabul maddelerinin **her biri** testte ayrı bir denetimdir ve çıktısı panoya yapıştırılmıştır. "Çalıştırılamadı" bitmiş sayılmaz.
   - **Bozma denemesi:** en az iki kural kodda bilerek bozulur, testin kaldığı görülür, kod geri alınır. Panoya hangi satırın bozulduğu ve hangi denetimin kaldığı yazılır.
   - Değişen `.cpp` dosyaları `Invoke-ZsCheck.ps1` ile Studio ve Player'da geçer. Yalnız kendi dosyaları değişmiştir.
   - Kabul maddesi yanlış ya da ölçülemez görünüyorsa gevşetilmez; panoya yazılır, o madde açık bırakılır, kalan iş sürer.
   Claude yalnız test çıktısına, bağlama noktasına ve §2 dışına çıkan değişikliğe bakar; satır satır inceleme yapmaz. Kapı derlemesinde çıkan hata, sahibinin kuyruğunun başına geçer.
7. **Derleme topludur.** C++ derlemesini kullanıcı alır ve yalnız §4'teki kapılarda alır. Paket kendi başına `/Zs` ya da uygulamasız testle doğrulanır.
8. **Commit yalnız kullanıcı isteyince.** `git add -A` yok. Başka ajanın yarım dosyası commit'e girmez.
9. **Veri okuyan kod JSON'da tür denetler.** Bu depoda yanlış tipte alan uygulamayı kapatır; her alan okunmadan önce türüne bakılır, hata alan adıyla döner.
10. **Karar anlaşmazlığında** iki ajan tartışmaz: seçenekler panoya yazılır, Claude karar verir. Kapsam ve ürün kararı kullanıcınındır.

## 2. Dosya sahipliği

| Alan | Yazar |
|---|---|
| `include/LiveWorld/`, `src/LiveWorld/`, `Api/RtApiWorldEntities.h`, `RtIpcWorldEntities.cpp`, `RtPythonWorldEntities.cpp` | Claude; ayrıca Codex: W4 için `SceneSpawns.*`, `SceneSpawnHost.cpp`, yeni `SpawnBodies.*`; D1 için yeni `EngineEnvironment.*`; D2 için yeni `LedgerIO.*` |
| `include/Fauna/` (sözleşme), `src/Fauna/Render/`, `RtApiFauna*`, `RtIpcFauna*`, `RtPythonFauna*`, yeni fauna shader'ları | Claude |
| `src/Fauna/Insects/`, `assets/fauna/`, `tests/fauna_*`, `scripts/test/build_fauna_test.bat`, `scripts/test/rt_world_*`, `scripts/test/rt_fauna_*` | Antigravity |
| `Vegetation/`, `InstanceGroup.*`, `InstanceManager.*`, `GpuFoliageScatter.*`, `UI/FaunaUI.cpp`, `UI/WorldEcosystemUI.cpp` | Codex |
| `src/Fauna/Animals/`, `assets/fauna/animals/`, `tests/animal_*` | Antigravity |
| `src/Vegetation/PastureMap.*`, `BiomeRules.*` | Codex |
| `src/Fauna/FaunaSceneFeed.*` | Claude |
| `tests/live_world_*`, `scripts/test/build_live_world_test.bat` | Claude |
| `LIVING_WORLD_*.md` | Claude. Diğerleri sonuçlarını panoya yazar |

`InstanceGroup.h` çok yerden içerilir. Orada düzen değişikliği **bir kez** yapılır ve panonun §2'sine yazılır.

## 3. Sözleşmeler

Tek kaynak başlıklardır (`RayTrophiStudio/source/include/` altında). Burada yalnız gerekçe durur.

| Başlık | İçerik | Uyulmazsa |
|---|---|---|
| `LiveWorld/EntityKey.h` | Anahtar, 8 m hücre, kaynak kimliği, tohumlu rastgelelik | `candidate` elemeden **önceki** numaradır. Sonrakini yazan, yoğunluk değişince defteri başka ağaca bağlar |
| `LiveWorld/Environment.h` | Saat, çevre sorgusu, `Reading.known`, test için `FixedEnvironment` | Bilinmeyeni sıfır sayan tür sessizce kaybolur |
| `LiveWorld/ChangeLedger.h` | Çalışan defter: yaz, sorgula, sıralı liste, sonraki değişim anı | Süre biriktiren kod zaman atlayınca yanlış olur |
| `LiveWorld/Spawn.h` | Tutamak ve istek; hizmet `LiveWorld/SceneSpawns.h` | Eski tutamak yeni nesneye ulaşır |
| `Fauna/FaunaTypes.h` | Çekim noktası, tehdit, izleyici, poz, olay, elenme nedeni | |
| `Fauna/InsectWorld.h` | Böcek çekirdeğinin arayüzü, uygulaması `src/Fauna/Insects/` | Adımı kare süresinden toplayan kod 30 ve 120 kare/sn'de ayrışır |

- Ad alanı `LiveWorld`'dür, `World` değil: motorda gökyüzü için `class World` var.
- `EntityKey.h` içindeki karıştırma işlevleri **değiştirilemez**: değişirse kayıtlı her dünyada bütün bitkiler yer değiştirir. Test üç sabit değerle korur.
- Rastgele sayı yalnız `random01` ile alınır (tek istisna scatter: shader ile aynı olan `candidateRandom01`); `rand`, `std::mt19937` dağılımları ve saat kullanılmaz (derleyiciye göre değişir).
- Bitki kaynağı kendi yerleşimini 8 m'den farklı ızgarayla yapabilir, ama anahtardaki hücre her zaman `cellAt` ile bulunur.
- Test: `scripts\test\build_live_world_test.bat` (~10 sn). Başlıklara dokunan her değişiklikten sonra koşulur.

### 3.2 Donmuş IPC biçimi (betik ve panel şimdiden yazılabilsin diye)

Başlıklar `Api/RtApiWorldEntities.h` ve `Api/RtApiFauna.h`. Python adları aynıdır (`rt.world.spawn`, `rt.fauna.get`). Yanlış tip hata verir ve alanı adıyla söyler; bilinmeyen alan da hatadır.

| Metot | Girdi | Çıktı |
|---|---|---|
| `world.spawn` | `items: [{source, at:[3], rotation_deg?:[3], scale?:[3], collision?, rigid_body?, key?:{source, cell:[2], candidate}}]`; ya hepsi ya hiçbiri | `items: [{handle, name}]`, `count` |
| `world.despawn` | `handles: [metin]` ya da `all: true` | `removed`, `skipped` (eski tutamak hata değildir) |
| `world.spawned` | yok | `count`, `items: [{handle, name, source, at}]` |
| `world.plants` | `at: [3], radius, limit?, group?` | `total`, `items: [{key, group, source, at, distance, shown}]`, en yakın önce |
| `world.record_change` | `key`, `kind: "removed"\|"depleted"`, `restore_seconds?` (yoksa kalıcı); zaman dünya saatidir | `revision` |
| `world.changes` | `source?` | `seconds`, `revision`, `items: [{key, kind, at_seconds, restore_seconds, holds}]` |
| `fauna.species` | yok | `species: [{index, id, name, enabled}]` |
| `fauna.get` | yok | `enabled, seed, density, ring_m, max_individuals, species: {id: açık mı}` |
| `fauna.set` | `fauna.get` alanlarının herhangi biri | `fauna.get` ile aynı |
| `fauna.status` | yok | `individuals, flying, perched, hidden, decisions, rebuilds, step_us_last, step_us_max, known_attractors: [ad]` |
| `fauna.sample` | `at: [3]` | `species: [{id, total, reason, hour, season, temperature, rain, wind, attractor, water, unknown_channels: [ad], unknown_attractors: [ad]}]` |
| `fauna.disturb` | `at: [3], radius` | yok |

- `handle` metindir, içi okunmaz. `key.source` 16 haneli onaltılık metindir (`"00ab…"`): JSON sayısı 64 biti taşıyamaz.
- Adlar küçük harfli İngilizcedir: `reason` için `present, disabled, hour, season, temperature, rain, wind, attractor, water, density, budget`; çekim için `flower, light, shore, shrub, canopy, carrion`.
- Kapalıyken `fauna.status` sıfır döner, hata vermez.

### 3.1 Kapı 0 kararları (2026-12-22)

**Bitki (S2, Codex).** Onay kabul edildi, ama kod okununca P1'in kapsamı büyüdü:

| Yol | Bugün | P1'de olacak |
|---|---|---|
| Arazi doldurma, GPU | Konum yalnız `(tohum, aday no)`'dan çıkıyor. Kimliğe **hazır** | `candidate` = o aday numarası |
| Arazi doldurma, CPU yedeği | Tek `mt19937` dizisi; elenen aday farklı sayıda zar atıyor, maske değişince sonraki **bütün** adaylar kayıyor. GPU'dan da farklı orman üretiyor | GPU ile aynı `candidateRandom01(tohum, aday no, akış)` |
| Mesh doldurma | Aynı kayma | Aynı çözüm, üçgen seçimi dahil |
| Boy, dönüş, kaynak tür | Kabul edilen sıraya göre zar atılıyor: konum aynı kalsa da maske değişince **meşe çama dönebilir** | Zar aday numarasından atılır |

1. **Aday numarası kaynak genelindedir**, hücre içi sıra tutulmaz. Codex'in önerdiği hücre sırası da doğruydu, ama milyonlarca elenen adayın hücresini hesaplatırdı. Hücre yine `cellAt(ilk konum)`.
2. **Kaynak kimliği:** grup oluşturulunca verilen, RTP'de saklanan benzersiz metnin `sourceId` değeri. Kopya grup yeni kimlik alır; açılışta aynı kimlik iki grupta varsa ikincisi yenilenir.
   Kimliksiz **eski proje** rastgele kimlik almaz: `legacy:<grup id>` kullanılır. Rastgele olsaydı Player her açılışta farklı kimlik üretir, oyun kaydı sessizce boşa düşerdi.
3. **Fırça** ayrı kaynaktır (`<kimlik>#brush`) ve grup başına **tek** artan sayaç kullanır. Silinen numara geri verilmez. Anahtarsız eski bitkiler açılışta kayıt sırasıyla bu kaynaktan numara alır.
4. **Yeniden doldurunca görünüm bir kez değişir** (boy, dönüş; CPU ve mesh yolunda konum da). Kayıtlı bitkiler olduğu gibi açılır. Eski sonucu koruyan ikinci yol yazılmaz.
5. **Defter:** `nextTransition` yeterli; Codex'in saydığı yeniden bakma anları başlığa yazıldı.

**Böcek (S3, Antigravity).** Beş itirazın beşi de haklı:

1. **Defter girdiye eklendi:** `InsectInput::ledger`, salt okunur. `Removed` olan aday doğmaz, yaşıyorsa sonraki adımda kalkar.
2. **`attractor_revision`** sayı değil, herhangi bir alan değişince artar.
3. **Bilinmeyen çekim noktası:** önerilen tek `bool` yerine **tür başına bit** (`known_attractors`). Bitkiler çiçeği yayımlarken ışığı yayımlayan henüz yok; tek bayrak bunu "ışık yok" sanırdı. Yanıt `unknown_attractors`.
   Bilinip de çevrede olmayan türün çarpanı tür dosyasındadır (`attraction.absent_factor`): kelebek 0,3, yusufçuk 0.
4. **Tür değişince** bütün halka tohumdan kurulur, türün sırası değişmez. **Görünüm** `SpeciesInfo::look` ile gelir; çizim JSON okumaz. İkinci okuyucu, birincisiyle ayrışırdı.
5. **Yeniden kurulumda** olay listesi boş, bekleyen `disturb` silinir, bireyler tam boy belirir. Durum kopyası son iki adımı, zamanlayıcıları, ayrılmış yerleri ve bekleyen `disturb`'ü taşır; girdiyi taşımaz.

## 4. Paketler

> **26 Aralık 2026:** §4.0 kuyrukları kapandı. Açık paketler ve ek sahiplik [CREATURE_STUDIO_PLAN.md](CREATURE_STUDIO_PLAN.md) §3–§4'te.

Yük: **H** hafif, **O** orta, **A** ağır. "Bekler" boşsa dalgası gelince başlar.

### 4.0 Kuyruklar (2026-12-22)

Her ajan kendi sırasını yukarıdan aşağı, durmadan yapar. Çekirdek hızını Claude'un paketleri belirlediği için orta ağırlıktakiler (W4, D1, D2) Codex'e geçti.

| Sıra | Claude | Codex | Antigravity |
|---|---|---|---|
| 1 | P2, B2, W4 bağlantısı ✔ | **W4** ✔ çarpışma ve fizik gövdesi | **B3** davranış ve uçuş |
| 2 | **W3** ✔ Vulkan RT | **P3** çiçek ve kıyı çekim noktaları | **B4** iz görüntüleyici |
| 3 | **W5** ✔ `world.*` | **D2** defterin kaydı | **T1** `rt_world_spawn.py` |
| 3b | | **W6** ✔ kesilen bitkinin çarpışması | |
| 4 | Kapı 1 derlemesi (kullanıcı) | **D1** ✔ gerçek `Environment` | **B5** yusufçuk ve sinek sürüsü |
| 5 | **R1** çizim | **P4** ✔ `FaunaUI.cpp` | **T2** `rt_fauna_ipc.py`, `rt_world_memory.py` |

Kimse kimseyi beklemez: betikler ve panel §3.2'ye göre yazılır, canlı koşu kapıdadır. Kuyruklar arasında ortak dosya yoktur.

**Antigravity, ikinci kuyruk (2026-12-23), sırayla:** **T3** → **U1** → **B6** → **T4** → **K1**. Hiçbiri derleme ya da başka ajan beklemez.

**Codex, ikinci kuyruk (2026-12-23), sırayla:** **R2** → **L1** → **V1**. R1 (böcek çizimi) Claude'da; R2 onu beklemez.

#### 4.0.1 Kabul maddeleri

**R2 (Codex).** Böcek dünyasını çalıştıran katman ve `fauna.*`. Yeni `src/Fauna/FaunaHost.{h,cpp}`, `src/Api/RtApiFauna.cpp`, `RtIpcFauna.{h,cpp}`, `RtPythonFauna.{h,cpp}`. Örnek: `RtApiWorldEntities.cpp` ve yanındaki dosyalar (hatayı alan adıyla söyleme, tek dağıtıcı). Biçim §3.2, donmuş.
1. Kapalıyken adım, bellek ve sorgu maliyeti yoktur; `fauna.status` sıfır döner. Varsayılan kapalıdır.
2. `tickWorld` sonrası bir kez ilerler; `dt=0` iken ilerlemez, `jumped` halkayı kurar. Çevre D1, çekim P3, saat ve defter `worldState()`. Takvim (`calendarAt`) başlangıç kesirleriyle burada bağlanır.
3. Aynı tohum, saat ve izleyici aynı bireyleri verir; uygulamayı kapatıp açınca da.
4. `fauna.set` ya hepsi ya hiçbiri: bir alan hatalıysa hiçbiri değişmez. Ayarlar projeye yazılır ve okunur; alan yoksa eski proje kapalı açılır.
5. Çizim için salt okunur bir çıktı verir (birey konumu, yönü, boyu, evresi, türün `look` bilgisi). R1 yalnız bunu okur. Bu başlığı **ilk iş** yaz ve panoya haber ver.
6. `Main.cpp`, `RtIpc.cpp`, `RtPython.cpp`, `RtIpcSecurity.cpp`, `ProjectManager.cpp` ve proje listelerine girecek satırlar notta verilir; dosyalara Claude yazar.

**L1 (Codex).** Işık çekim noktaları: sahnedeki açık ışıklar `Fauna::Attractor` listesine girer.
1. Sönen, silinen ya da gücü sıfırlanan ışık `active=false` olur, revizyon artar. Değişiklik yoksa liste kurulmaz, bellek ayrılmaz.
2. Işık yoksa bit açık, liste boştur. Gündüz güneşi çekim noktası değildir.
3. Anahtar ışığın yeniden adlandırılınca değişmeyen kimliğinden gelir; motorda böyle bir kimlik yoksa notta söyle, addan üretme.

**V1 (Codex).** Bir bitki değişince ekran kartı bugün **bütün** bitki satırlarını tarıyor. `InstanceManager` hangi grubun hangi bitkilerinin değiştiğini de söylesin.
1. Tek ağaç kesilince liste tek kayıttır; ilk kurulum ve saat sıçraması "hepsi" diye işaretlenir.
2. Raster ve Vulkan RT ayrı zamanlarda okur: biri okuyunca öteki kaydını kaybetmez. Uzun süre okunmayan liste sınırsız büyümez, "hepsi"ne döner.
3. `VulkanBackend*` dosyalarını Claude bağlar. ★ `InstanceManager.h` yaygın başlıktır: kullanıcı derlerken değiştirme, panonun §3'üne bak.

**T3 (Antigravity).** `rt_world_spawn.py` düzeltmesi. Bugünkü hâli yanlış yere PASS verebilir.
1. Görüntü alınamazsa madde **FAIL** olur, "atlandı" diye geçmez.
2. Betik kaynağını, zemini ve güneşi kendi kurar; "Cube" var sayılmaz. Bitince kurduklarını siler.
3. Preview (RayFusion açık ve kapalı) ve Vulkan RT'de ayrı ayrı: boş → doğur → sil. Doğunca görüntü **değişmeli**, silinince gölge bölgesi dahil boş hâline dönmeli. PNG baytı değil piksel farkı ölçülür; eşik, aynı sahnenin iki karesi arasındaki farktan alınır.
4. 500 nesne bir de tek istekte doğurulur. Hatalı istekler: bilinmeyen alan, eksik `at`, metin olan `scale`, 15 haneli `key.source`, listenin sonunda bozuk nesne. Her biri alanı adıyla söylemeli ve `world.spawned` sayısını değiştirmemeli.
5. Karşılaştırma işlevinin uygulamasız testi vardır: küçük bir gölge lekesi eklenen görüntü FAIL verir.

**U1 (Antigravity).** Yeni `UI/WorldMemoryUI.{h,cpp}`, yalnız `Api/RtApiWorldEntities.h`: doğan nesneler ve defter listesi, "Sil", "Hepsini sil", değişiklik ekleme.
1. Panelde dünyaya ait durum tutan üye yoktur; yalnız henüz gönderilmemiş yazı kutuları tutulabilir. Kapalıyken çağrı yok, açıkken saniyede en çok 4 sorgu.
2. 10 000 satırda yalnız görünen satırlar çizilir. API hatası panelde aynen yazılır. Renkli düğme yok. Kayıt satırını notta ver, `Main.cpp`'ye dokunma.

**B6 (Antigravity).** Uygulamasız uzun koşu: bütün türler, dünya saatiyle 3 gün, yürüyen izleyici, yağmur ve gece/gündüz geçişi.
1. Her adımda: nüfus tavanı aşılmaz, NaN yok, birey zeminin altına inmez, iki birey aynı konma yerini tutmaz, boy bir adımda sıçramaz.
2. Aynı tohum iki koşuda aynı özet değeri verir. Koşu bir dakikayı geçmez; geçiyorsa süre parçalara bölünüp paralel koşulur.

**T4 (Antigravity).** Yeni `scripts/test/rt_world_rules.py`: `entity.spawn` (`source` biçimi) ve `entity.despawn` kural aksiyonları.
1. Kuralla doğan nesne oynatma durunca gider, sahnedeki nesneler ve geri alma geçmişi değişmez.
2. Kuralla silinen **elle konmuş** nesne durunca geri gelir; silinen doğmuş nesne gelmez.
3. `world.record_change` kaydı `progress` kaydet/yükle turunda döner.

**K1 (Antigravity).** `docs/` altındaki kullanıcı kılavuzuna Yaşayan Dünya sayfası (oradaki dil ve biçimle): doğurma, defter, böcek türü dosyası yazma. Örnekler §3.2 ile birebir. Canlı denenmemiş hiçbir şey "çalışıyor" diye yazılmaz.

**W4 (Codex).** Yeni `src/LiveWorld/SpawnBodies.{h,cpp}`. `SpawnRequest::collision` ve `rigid_body` bugün hatayla reddediliyor.
1. `collision` isteyen kopya ışına ve karakter temasına yanıt verir; istemeyen vermez. Doğduğu tikten sonraki ilk sorguda.
2. Silinen nesnenin gövdesi, çarpıştırıcısı ve önbelleği aynı tikte gider. 500 ekle/sil sonrası gövde sayısı başlangıca eşittir.
3. Dinamik kaynak düşmüşken alınan kopya dik doğar: köşeler dinlenik mesh'ten gelir, istenen dönüş uygulanır.
4. Bir gövde kurulamazsa toplu istekten hiçbir şey sahnede kalmaz; hata nesneyi adıyla söyler.
5. Oynatma durunca (`despawnSince`) gövde de gider. Mevcut `live_world_spawn_test` geçmeye devam eder.

**P3 (Codex).** Yeni `Vegetation/ScatterAttractors.{h,cpp}`; çıktı `Fauna::Attractor` listesi, `known_attractors` ve `attractor_revision`.
1. Anahtar bitkinin P1 anahtarıdır; yeniden doldurunca ortak kalan çiçek aynı anahtarı taşır.
2. Defterde `Removed` ya da `Depleted` olan ve mevsimi kapanan çiçek `active=false` olur; revizyon artar. Değişiklik yoksa artmaz, liste yeniden kurulmaz, bellek ayrılmaz.
3. Yalnız izleyici halkası ve 8 m pay listelenir. 1 milyon bitkide değişikliksiz tik bitkileri gezmez (gezme sayacıyla denetlenir).
4. Çiçek yayımlanıyor ama yakında yoksa bit açık, liste boştur. Kimse yayımlamıyorsa bit kapalıdır.

**W6 (Codex).** `src/Core/ScatterContact.inl` ve onu kuran çağrı. Defterde `Removed` olan bitki bugün görünmez olur ama karakter ona çarpmaya devam eder.
1. Kesilen ağacın çarpışması bir saniye içinde gider, geri gelince döner. Karakterin yeri ve hızı değişmez.
2. Değişiklik yoksa hiçbir gövde yeniden kurulmaz (kurma sayacıyla denetlenir). Yalnız etkilenen grubun gövdesi yenilenir.
3. Görünürlük `InstanceManager::isScatterVisible` ile sorulur; ikinci bir liste tutulmaz.

**D2 (Codex).** Yeni `src/LiveWorld/LedgerIO.{h,cpp}`: `encodeLedger` ve `decodeLedger`. Kaynak `LiveWorld::worldState()`.
1. Kaydet/aç sonrası `list()` ve saat aynıdır; açılıştan sonraki ilk tik `jumped` olur.
2. Bozuk 15 kayıt alan adıyla reddedilir ve defter olduğu gibi kalır. Alan yoksa eski proje boş defterle açılır.
3. Aynı defter her zaman aynı baytları üretir.
4. Projedeki defter başlangıç durumudur, oyun kaydı onun yerine geçer. `ProjectManager.cpp` ve oyun kaydına eklenecek satırlar bağlama notunda verilir.

**D1 (Codex).** Yeni `src/LiveWorld/EngineEnvironment.{h,cpp}`: iklim, zemin, su, eğim, toprak nemi ve gün/yıl kesri.
1. Okunamayan kanal `known=false` döner, sıfır dönmez. İstenmeyen kanal hesaplanmaz.
2. Aynı yer, saat ve sahne aynı yanıtı verir. Sahneyi değiştirmez.
3. `kGround` için arazide yükseklik alanı okunur; ışın atılmaz. Böcek bunu saniyede yüzlerce kez sorar.
4. Test, iklim ve arazi okumalarını dışarıdan verilen işlevlerle taklit eder.

**P4 (Codex).** `UI/FaunaUI.cpp`, yalnız `Api/RtApiFauna.h`.
1. Panelde durum tutan üye yoktur; her sürgü `faunaSet` çağırır. "Neden yok?" satırı `faunaSample` yanıtını yazar, bilinmeyen kanalı "bilinmiyor" diye gösterir.
2. Panel kapalıyken hiçbir çağrı yapılmaz; açıkken saniyede en çok 4 kez sorulur. Renkli düğme yok, genel tema kullanılır.

**B3 (Antigravity).** INSECTS §5–§6, ölçüt §9 madde 3–6 ve 8. Önce B2'den kalan dört iş:
1. **Halka payı uygulanmıyor:** `stepOnce` sınırın dışına çıkanı hemen soldurmaya başlıyor, 2 m içinde yalnız daha yavaş. Doğrusu: uygunsa `ring_m + 2` içinde tam boy kalır. Denetim: izleyici sınırda 1 m ileri geri 100 tik yürür, kimsenin boyu değişmez.
2. **Zemin sorgusu:** her adımda her aday için `kGround` soruluyor. Yalnız yeni doğan ve hedef seçen birey sormalı. Denetim: sayan bir `Environment`; durağan halkada adım başına zemin sorgusu 0.
3. **Hücre uygunluğu** her adımda bütün çekim noktalarını tarıyor. Noktalar hücreye göre dizilsin. Denetim: 200 birey ve 10 000 nokta ile 100 noktanın adım süresi en çok 2 kat ayrışır.
4. **Adımın saati:** yakalama adımlarında çevre ve saat eğrisi karenin saatini okuyor. Gün ve yıl kesri dahil adımın kendi saati kullanılır; saniyede 5 ve 60 çağrı aynı sonucu verir.
5. Ölçülen süre **en uzun adımdır**, ortalama ayrıca yazılır. Dolu halkada `advance` bellek ayırmaz (sayan ayırıcıyla).

**B4 (Antigravity).** `scripts/dev/` altında, uygulama açmadan: tohum, tür, süre alır; yolları, konma yerlerini ve tehdidi kuşbakışı SVG'ye çizer. Aynı girdi aynı dosyayı üretir. Çıktı repoya girmez.

**B5 (Antigravity).** `dragonfly.json`, `gnat_swarm.json`. Kodda tür adı geçmez (betik arar). Sürü tehditte yarılır ve 5 sn içinde toplanır; yusufçuk kıyı yayımlanıp yakında yoksa hiç çıkmaz.

**T1, T2 (Antigravity).** §3.2'ye göre. Her betik kendi yaptığını temizler, boş sahne ister, tek tablo ve `N/N PASS` yazar; sonuç 0 değilse çıkış kodu 1. T1 ayrıca silinen nesnenin raster, RayFusion ve Vulkan RT görüntüsünü boş sahneninkiyle karşılaştırır (gölge dahil). Betikler `x64/Release/scripts/` altına da kopyalanır.

#### 4.0.2 Üçüncü kuyruk (2026-12-23), büyük adım

Kimse kimseyi beklemez. Ortak dosya yoktur. Sözleşmeler: `include/LiveWorld/Habitat.h`, `include/Fauna/AnimalWorld.h` (ikisi de Claude'un; değişiklik isteği panoya).

| Sıra | Claude (bağlama ve canlı test Sonnet'te) | Codex | Antigravity |
|---|---|---|---|
| 1 | R2, L1, P3, D1, P4, U1 bağlantısı | **W4 hatası** (fırlayan sandık) | **T5** üç betiğin denetimi |
| 2 | **R1** böcek çizimi | **V1** değişen bitki listesi | **H2** hayvan çekirdeği |
| 3 | Kapı 2 derlemesi, canlı test | **H1** otlak ve su haritası | **H3** iki tür dosyası, uzun koşu |
| 4 | **R3** hafif hayvan çizimi | **E1** biyom kuralları ve önizleme | **H4** iz görüntüleyiciye hayvan |

**T5 · Antigravity.** `rt_fauna_ipc.py`, `rt_world_memory.py`, `rt_world_rules.py`: her metot ve alan `RtIpcMethodDescriptors.cpp`'de ya da dispatch kodunda bulunur.
1. Notta metot → satır tablosu; bulunamayan sıfır.
2. Metot adlarını tabloyla karşılaştıran uygulamasız bir denetleyici (`scripts/test/check_ipc_script_names.py`) uydurma bir adı yakalar.

**H1 · Codex.** Yeni `src/Vegetation/PastureMap.{h,cpp}`: `LiveWorld::Habitat`'ı uygular, ayrıca `applyIntake(at, kg, clock)` ve otun geri büyümesi.
1. Ot kütlesi scatter gruplarından ve arazi türünden gelir. Veri yoksa `known=false`, sıfır değil.
2. Yenen ot zamana bağlı formülle geri gelir; adım sayısına bağlı değildir. 1×30 gün ve 30×1 gün aynı sonucu verir. Toplam kütle toprağın taşıdığını aşmaz.
3. `find` 2 km × 2 km alanda, 1000 sorguda sorgu başına < 20 µs ve ilk kurulumdan sonra sıfır bellek ayırma.
4. Derin su, 40°'den dik yamaç `walkable=0`. Deftere göre kesilen bitki otlaktan düşer.
5. Yalnız değişen yer yeniden hesaplanır: V1'in listesi kullanılır.

**H2 · Antigravity.** Yeni `src/Fauna/Animals/`: `Fauna::makeAnimalWorld()`. Başlıktaki kuralların hepsi kabul maddesidir. Motoru, sahneyi, çizimi içermez. Testte kendi küçük `Habitat`'ını yazar.
1. **Kimlik:** hayvan 200 m'den 5 m'ye ve geriye gider. Anahtar, sürü ve ihtiyaç değerleri korunur; biçim değişiminde yer farkı < 1 cm.
2. **Ucuzluk:** aynı 10 yakın hayvanla 100 ve 10 000 kayıt; 10 000'de `advance()` ortalaması < 0,2 ms, en yavaş çağrı < 0,5 ms (Release).
3. **Uyanma:** 6 saat uzakta kalan sürü geri gelince tek çağrıda < 1 ms; aç, susuz ya da su kıyısında makul bir yerdedir, araziye gömülü değildir.
4. **Sürü:** 12'lik sürü 1 saat boyunca 40 m içinde kalır, gövdeler birbirine girmez, tehditte aynı yöne kaçar ve sonra toplanır.
5. **İhtiyaç:** aç otlar, susuz suya gider, gece dinlenir. Susuz bölgede `known=true, found=false` ile bölgeyi bırakır; `known=false` ile bırakmaz.
6. **Yürüyüş:** `stride` yalnız gidilen yolla artar, dururken artmaz. Dönüş hızı sınırlıdır, yan kayma yoktur.
7. 30 ve 120 çağrı/sn aynı sonuç; `snapshot`/`restore` sonrası kesintisiz koşuyla bit düzeyinde aynı.
8. Her kural için en az bir bozma testi.

**H3 · Antigravity.** `assets/fauna/animals/`: bir küçük (yaban tavşanı), bir büyük (kızıl geyik) otçul. Sayılar kaynaklı, kaynak dosyada. Üç günlük koşu: ölen, kaybolan, NaN ya da takılıp kalan hayvan yok; bellek büyümez.

**H4 · Antigravity.** `scripts/dev/fauna_trace_svg.py`'ye sürü izi: 24 saatlik yol, su ve otlak noktaları, eylem renkleri.

**E1 · Codex.** Yeni `src/Vegetation/BiomeRules.{h,cpp}` + `UI/WorldEcosystemUI.cpp`: iklim, nem, eğim ve yükseklikten bitki türü başına uygunluk; mevcut scatter grubuna **yoğunluk çarpanı önerir**.
1. Önizleme sahneyi değiştirmez; uygulama tek geri alma adımıdır.
2. "Burada neden yok?" en küçük çarpanın adını verir (böcekteki `Reason` gibi).
3. Kullanıcının boyadığı maske ve elle koyduğu bitki asla ezilmez.
4. Değer panelde ve IPC'de aynıdır: `ecosystem.preview`, `ecosystem.apply`, `ecosystem.why`. Dört IPC katmanını yaz; `RtIpc.cpp`, `RtPython.cpp`, `RtIpcSecurity.cpp`, `RtPlayerIpcPolicy.h` satırlarını nota koy.

#### 4.0.3 Dördüncü kuyruk (2026-12-23)

| Sıra | Claude | Codex | Antigravity |
|---|---|---|---|
| 1 | Üçüncü kuyruğu bağlama, V1 ✔ | **Z1** dünya saati ve takvimi | **H5** çekirdek düzeltmesi, görünüş alanları |
| 2 | **R3** hayvan çizimi (modelsiz gövde) | **C1** yakın hayvanın çarpışma gövdesi | **N1** nüfus çekirdeği |
| 3 | Derleme, canlı test (Sonnet) | **S1** mevsim: çiçek ve yaprak | **S2** canlı sesleri üreteci |
| 4 | N1'i bağlama | **E2** "neden yok?" tek panelde | **T6** canlı test betikleri |

Yeni `.cpp`'leri listelere Claude ekler; ortak dosya satırlarını nota yazın. `AnimalWorld.h` iki alan aldı: `AnimalSpeciesInfo::look`, `AnimalPose::stride_m`.

**Z1 · Codex.** Bugün böcek saati güneşin yerinden tahmin ediliyor (`FaunaSceneFeed.cpp::dayFromSky`), tarih yok. Önce projede var olan saat/güneş alanlarını ara; varsa onu kullan, ikincisini kurma. Yeni `src/LiveWorld/Calendar.{h,cpp}`: günün saati, yılın günü, hız, enlem, "güneşi sürsün mü".
1. "Güneşi sürsün" açıkken fiziksel gökyüzünün güneşi takvimden gelir; kapalıyken kullanıcının güneşine dokunulmaz ve saat bugünkü gibi güneşten okunur.
2. Bilinen dört günde (gün dönümleri, ekinokslar) 39° enlemde doğuş/batış saati ±5 dk.
3. IPC `world.time.get/set`, proje kaydı, dört katman satırları nota. Saat atlayınca `clock.jumped` bir kez doğar.

**C1 · Codex.** Yeni `src/LiveWorld/AnimalBodies.{h,cpp}`: `Fauna::AnimalPose` listesinden `Full` olanlara kinematik kapsül.
1. Oyuncu hayvanın içinden geçemez; hayvan oyuncuyu fırlatmaz (itme ≤ yürüyüş hızı).
2. En çok `max_full` gövde, havuzdan; 1000 biçim değişiminden sonra gövde sayısı sabit.
3. Uygulamasız Jolt testi, bozma testiyle.

**S1 · Codex.** Bitki türünün mevsim eğrisi (`flower`, `leaf`: yılın kesrine göre 0..1). Çiçek mevsim dışında görünmez ve `Attractor.active=false` olur; yaprak oranı renge ya da yoğunluğa gider. Mevcut `Vegetation/FloweringState.h`'yi kullan. Panel kendi durumunu tutmaz. Yıl içinde saniyede bir değerlendirme; değişen bitki yoksa GPU'ya iş yok.

**E2 · Codex.** World panelinde bir noktaya tıklayınca bitki, böcek ve hayvan için tek tablo: tür, uygunluk, en küçük çarpanın adı. IPC karşılığı `ecosystem.why` cevabına `insects` ve `animals` bölümleri.

**H5 · Antigravity.**
1. §4.0.2 H2 madde **4, 5, 6 ve 8**'in test satırı notta yok. Yaz, koş, sonucu nota koy. Testi olmayan madde bitmiş sayılmaz.
2. `stride_m` hızla uzar: yürüyüşte türün `stride_length_m`'i, koşuda en çok 3,5 katı. Saniyedeki adım yürüyüşte ≤ 1,5, kaçışta ≤ 3,5 (geyik), ≤ 5 (tavşan). `stride`, `gidilen yol / stride_m` ile artar.
3. Tür dosyasına `look` bloğu (`AnimalLook`); tavşan `bounds=true`, geyik `antler_m` > 0. Yanlış tip alanın adıyla reddedilir. Blok yoksa varsayılan.

**N1 · Antigravity.** Yeni `src/Fauna/Population/`: motor içermeyen nüfus çekirdeği. Kendi başlığını yaz (`include/Fauna/Population.h`), bölge hücreleri 250 m.
1. Girdi: bölge başına yenebilir ot, su, tür sayısı. Çıktı: tür ve bölge başına hedef sayı ve değişim. Gün adımıyla, saatten hesaplanır; 1×30 gün = 30×1 gün.
2. Av/avcı ve otçul/ot birlikte 20 yıl: sönmez, patlamaz, taşıma kapasitesinin %30–130'unda kalır. Başka tohumlarda da.
3. Kuraklıkta (ot ×0,2, bir yıl) sayı düşer, sonra geri gelir. Oyuncu avlanması defterden okunur.
4. 1000 bölge × 10 tür, bir gün < 1 ms.

**S2 · Antigravity.** Yeni `src/Fauna/Sound/`: dosya kullanmadan ses üreten, motor içermeyen örnekleyici: cırcır böceği, sinek vızıltısı, kelebek yok, geyik böğürmesi, tavşan kaçış hışırtısı.
1. Girdi canlı listesi, dinleyici, saat; çıktı en çok 8 ses (yer, tür, yükseklik, perde) ve mono tampon üretici.
2. NaN yok, tepe ≤ −3 dBFS, tıklama yok (ardışık örnek farkı sınırlı), aynı tohum aynı ses.
3. 48 kHz'de 8 ses, gerçek zamanın < %1'i.

**T6 · Antigravity.** `scripts/test/rt_fauna_live.py`, `rt_animals_ipc.py`: `NEXT_BUILD_CHECKS.md` "Kapı 2" 1, 3, 4, 7, 9 maddeleri. `check_ipc_script_names.py`'den geçer. Koşu ~1 dk, sonunda ayarları geri koyar.

#### 4.0.4 Beşinci kuyruk (2026-12-23)

| Sıra | Claude | Codex | Antigravity |
|---|---|---|---|
| 1 | Dördüncü kuyruğu bağlama, derleme | **U2** hayvan, nüfus ve takvim paneli | **B1** kuş sürüsü çekirdeği |
| 2 | Canlı test (Sonnet) | **G1** otlanan ve kesilen bitki yeniden büyür | **P5** avcı davranışı, üç yeni tür |
| 3 | Kuş çizimi (B1 bitince) | **Y1** hayvan otu eğer | **I1** iz çekirdeği |
| 4 | RT görünümlerinde canlılar | **O1** oyun kuralı olayları | **D2** kullanıcı kılavuzu sayfası |

**Kural:** bu kuyruk sürerken kullanıcı derliyor olabilir. Proje listelerinde kayıtlı dosyayı değiştirmek yerine yeni dosya aç. Kayıtlı bir dosya şartsa işi yap ama önce panonun §3'ünde "derleniyor" satırı var mı bak; varsa o adımı sona bırak. Her madde test ve bozma testiyle biter, test satırı nota yazılır.

**U2 · Codex.** `fauna.animals.*`, nüfus (N1) ve `world.time.*` ile yazılabilen her alan panelden de düzenlenir. Yeni `UI/AnimalsUI.{h,cpp}` ve `UI/WorldTimeUI.{h,cpp}`; ikisi World > Living World altında. Panel durum tutmaz, değeri çekirdekten okur. Varsa var olan paneli genişlet, ikincisini kurma. Genel tema, renkli düğme yok, yazılar İngilizce (Ecosystem panelindeki Türkçe yazılar da).

**G1 · Codex.** Otlanan ot ve kesilen bitki takvimle geri büyür. Yeni `src/LiveWorld/Regrowth.{h,cpp}`.
1. Süre türe göre gün cinsinden (ot, çalı, ağaç); büyüme mevsimi dışında durur. Kayıt defterden, sonuç saatten hesaplanır: 1×60 gün = 60×1 gün.
2. Büyüyen bitki V1 günlüğüyle görünür olur; değişen bitki yoksa iş yok. 100 bin kayıtta bir gün < 1 ms.
3. Kullanıcının elle sildiği bitki asla geri gelmez. Varsayılan kapalı.

**Y1 · Codex.** Yakındaki hayvan otu ve çalıyı karakter gibi eğer. `ScatterContact.inl`'deki var olan temas yolunu kullan, ikinci yol kurma. En çok 16 hayvan, en yakınlar; hayvan yokken maliyet sıfır. Oyuncunun teması listeden düşmez.

**O1 · Codex.** Oyun türünden bağımsız olaylar: hayvan görüldü, kaçtı, öldü, sürü yaklaştı, gün/gece başladı, mevsim değişti. `CLAUDE.md` madde 9'a uy: olay türü kayıtla eklenir, çekirdek hiçbir oyunu tanımaz. Olay bir kez doğar, playtest'te okunur. Bağlantı satırları nota.

**B1 · Antigravity.** Motor içermeyen kuş çekirdeği: `include/Fauna/BirdWorld.h`, `src/Fauna/Birds/`. `AnimalWorld.h`'deki kayıt/hafif biçim ayrımını örnek al; `Habitat` yalnız okunur.
1. Durumlar: tünemiş, kalkış, sürü uçuşu, süzülme, iniş, yerde yem. Konma yeri dışarıdan verilen nokta listesinden (ağaç tepesi); aynı noktaya iki kuş konmaz.
2. Poz: yer, yön, yatış, tırmanma, kanat evresi, kanat açıklığı oranı (0 kapalı, 1 açık), hız, tür, anahtar. Kanat evresi çırpma sayısıyla artar, süzülürken durur.
3. Oyuncu yaklaşınca sürü birlikte kalkar, kaçış yönü tehditten uzağa. Araziye ya da birbirine girmez (en az kanat açıklığının yarısı).
4. Gece tünekte. 2000 kuş < 0,3 ms/adım; kapalıyken sıfır. Aynı tohum aynı sonuç, kare süresinden bağımsız (30 ve 120 FPS'te sürü merkezi 60 sn sonra 5 m içinde).
5. Türler: serçe, karga, şahin (süzülen, tek). Dosyada `look` bloğu (gövde boyu, kanat açıklığı ve eni, kuyruk, gaga, üç renk).

**P5 · Antigravity.** Avcı davranışı: iz sürme, yaklaşma, kısa kovalama, vazgeçme, av, doyunca dinlenme. Yeni türler: kurt, tilki, yaban domuzu (`assets/fauna/animals`, `look` ile).
1. Av sürüsü avcıdan kaçar; kovalamaların %10–35'i başarılı (1000 kovalama, 5 tohum).
2. Avlanan hayvan defterde ölür ve N1 sayısından bir kez düşer.
3. Oyuncuya saldırı varsayılan kapalı ve ayrı alan. 10 bin kayıt ortalaması 60 µs'yi geçmez.

**I1 · Antigravity.** Motor içermeyen iz çekirdeği, `src/Fauna/Tracks/`: yürüyen hayvanın ayak izi noktaları (yer, yön, tür, sol/sağ, ön/arka, yaş). `stride`'dan doğar, zamanla ve yağmurla silinir, sabit tavanlı halka tampon. Aynı ayağa çift iz yok; 1000 hayvanda < 0,1 ms.

**D2 · Antigravity.** `docs/living_world.html`: panelin kullanımı, tür dosyası yazımı, IPC örnekleri. Öteki kılavuz sayfalarının düzeni. Yalnız koda bakarak yaz; olmayan özelliği anlatma. `docs/index.html` satırını nota yaz.

#### 4.0.5 Kapanış kuyruğu (2026-12-23): plan bugün yazılmış olmalı

**Sahiplik değişti.** Bu kuyruk boyunca Claude'un bütün dosyaları **Codex'indir**: proje listeleri ve üreticileri, `RtIpc.cpp`, `RtPython.cpp`, `RtIpcSecurity.cpp`, `ProjectManager.cpp`, `RuntimeSimulationClock.cpp`, `PlayerCharacterController.cpp`, `AppGameModules.cpp`, `src/Fauna/Render/`, `*SceneFeed.*`, `*Host.*`, `LiveWorld/`, fauna shader'ları, `VulkanViewportBackend.cpp`. Codex kendi yazdığını **kendi bağlar**, Claude'u beklemez. Antigravity yalnız kendi klasörlerinde kalır. Claude yalnız canlı testi yürütür; hata çıkarsa panoya yazar.

**Kurallar**
- C++ derlemesi kullanıcının, commit yok, açık uygulama kapatılmaz. Değişen shader'ı derle, iki yere koy.
- `.cpp` denetimi yetmez: değişen **başlığı içeren** dosyalardan en az beşini de `/Zs` ile denetle; biri `windows.h` içersin. Başlıkta `(std::min)(...)`, `(std::max)(...)`, `(std::numeric_limits<T>::max)()` yaz. Bugünkü derleme bu yüzden kırıldı.
- `/Zs` bağlama hatasını görmez: Player'daki bir dosya yeni bir `.cpp`'yi çağırıyorsa o `.cpp` `player_include_manifest.json` kapsamında mı bak.
- Her yeni yetenek: IPC, Python, yetki, tarif, panel ve proje kaydı. Varsayılan kapalı, kapalıyken maliyet sıfır, eski proje değişmeden açılır.
- Her paketin sonunda `NEXT_BUILD_CHECKS.md`'ye canlı kontrol maddesi (ne görmeli, bozuksa ne demek) ve panoya beş satırlık not.
- Bir pakette takılırsan notunu yaz, sonrakine geç. Yarım kod bağlı kalmaz.

**Codex, sırayla:**

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **X1 Yeniden büyüme** (G1): hasat çağrısı (hayvan otlaması, `world` kesme yolu) ve ayar | Kesilen ot takvim ilerleyince döner; elle silinen dönmez; kaydet/aç sonrası süre korunur |
| 2 | **X2 Nüfus** (N1): bölge girdileri `PastureMap`'ten, sonuç `AnimalWorld` sayısına; kayıt | Ot azalınca sayı düşer; aynı ölüm iki kez düşmez; panel `drawPopulationUI` bağlı |
| 3 | **X3 Avcılar** (P5): `AnimalWorld` davranışına bağlı av (çekirdeği Antigravity P5b hazırlar) | Kurt geyiği kovalar, av kaçar, sonuç defterde; `attack_player` kapalı |
| 4 | **X4 Kuşlar** (B1): `BirdSceneFeed.*`, tünek noktaları gerçek ağaç tepelerinden, `fauna.birds.get/set/status/around` | Ağaç kesilince tüneyen kuş kalkar; kuşlar araziye girmez |
| 5 | **R4 Kuş çizimi**: `fauna_animal.*` ile aynı yol (köşe numarasından gövde, ortak UBO `fauna_common.glsl`) | Kanat çırpma ve süzülme ayırt edilir, kapalı kanatla tünek, üç ayrıntı kademesi, güneş gölgesine girer |
| 6 | **X5 + R5 Ayak izleri** (I1): kar, çamur, kumda iz; zemine yapışan çizim | İz zemine gömülmez, titremez; tavan 4096; yağmurda silinir |
| 7 | **X6 Sesler** (S2): `AudioService`'e üretilmiş tampon çalma girişi, `FaunaSoundHost`, tür başına ne zaman ses | En çok 8 ses, uzaklıkla azalır, oynatma durunca susar; tıklama yok |
| 8 | **R6 Canlılar ışın izlemede**: Vulkan RT ve Player RT görünümlerinde böcek, hayvan, kuş | Önce en basit doğru yol: RT görüntüsünün üstüne, ışının ilk çarpma derinliğiyle örtülerek raster geçişi. Cisim arkasındaki hayvan görünmez, birikim sırasında iz bırakmaz. Yansıma/gölge yoksa nota yazılır |
| 9 | **A4 kalanı**: uyuyan ya da görünmeyen iskeletli karakterin animasyon maliyeti kalkar; görünce doğru pozdan sürer | 50 karakterin 45'i uyurken süre 5 karakterinkine yakın; oyuncu ve fizik gövdesi etkilenmez |
| 10 | **E3 Envanter**: çekirdek + `inventory.*` (eşya tanımı dosyadan, yığın, kapasite, ekle/çıkar/aktar, dünyadan alma ve bırakma `world.spawn/despawn` ile, kayıt) | Oyun türü bilmez (`CLAUDE.md` 9); alınan bitki/nesne kaydet/aç sonrası dönmez; kural eylemi olarak da çağrılır |
| 11 | **V2 Örnek vadi**: `scripts/examples/living_valley.py`; boş sahneden arazi, su, orman, çayır, canlılar, takvim | Tek komut, yalnız IPC; ikinci koşuda çift nesne yok. Sahne dosyası repoya girmez |
| 12 | **M1 Bütçe**: `perf.*` altında canlı bölümleri; plan §5 tablosuyla karşılaştıran `scripts/test/rt_living_budget.py` | Bütçe aşılınca §5 sırasıyla azalma kodda; önündeki hayvan silinmez |
| 13 | **K1 Kapanış denetimi**: `ipc_capabilities`, tarif, include map, üretici `--check`'leri, bütün `tests/lw_*.bat`, tam `/Zs`; `HANDOFF_LIVING_WORLD.md` ve `LIVING_WORLD_PLAN.md` güncel | Her aşama (A1–A5) için: koddaki karşılığı, testi, canlı kalan |

Hâlâ zaman varsa: **F1** balık sürüsü (su hacminde, B1 deseni, kıyıdan ürkme), sonra **Q1** takvim güneşi sürerken elle güneş ayarının sessizce ezilmesi: panelde ve IPC cevabında bildir.

**Antigravity, sırayla:** P5b (avcı davranışı `AnimalWorld` içinde), N1b (nüfus kaydet/yükle), B1c (kuş kaydet/yükle ve ayar JSON'u), I1b (iz güncellemesi 1000 hayvanda < 0,1 ms; bugün 0,234), D2b (kılavuzu var olan `docs/living-world.html`'ye birleştir), sonra test betikleri `rt_birds_ipc.py`, `rt_inventory_ipc.py`, `rt_regrowth_ipc.py`, örnek eşya dosyaları `assets/items/`. Codex 2, 3 ve 4. maddelerde P5b, N1b ve B1c'yi bekler; hazır değilse sıradakine geçip döner.

#### 4.0.6 Antigravity büyük kuyruğu (2026-12-23)

Hepsi motor içermeyen çekirdek, veri ya da betik. Yazma alanı: `src/Fauna/{Animals,Birds,Tracks,Population,Sound,Insects}/`, yeni `src/Fauna/Fish/`, yeni `src/Inventory/` + `include/Inventory/`, `assets/fauna/`, `assets/items/`, `tests/`, `scripts/test/`, `scripts/examples/`. Ortak dosyaya, proje listesine ve `*Host`/`*Feed`'e dokunma; bağlantı satırlarını nota yaz, Codex bağlar. Var olan başlıkta alan **ekle**, var olanı yeniden adlandırma: Codex aynı anda bağlıyor.

**Her paket için:** kendi `.bat` testi `/W4` 0 uyarı; maddelerin her biri için bir test satırı; en az bir bozma testi; ölçülen süre. Sınırı tutmayan ölçüm "BİTTİ" değil "SINIR TUTMADI" yazılır. Başlıklarda `(std::min)(...)`, `(std::max)(...)`. Testi geçirmek için sınırı ya da testi gevşetme.

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **H6 Sakin hayvan** (canlı hata) | Player'da tavşan, tilki, geyik saat 13,8'de hep `rest`, 5 sn'de 0 m, `steps=0`. Bir günü 10 dk'lık örneklerle tara: her tür günün ≥ %35'inde otlar ya da dolaşır, hafif biçimde de yer değiştirir. Örnek tabloyu nota koy. `steps`/`record_steps` gerçek adımı sayar |
| 2 | **H7 Yamaç** (canlı hata) | 56° eğimde tavşan 0,50 m havadaydı. Türde `max_slope_deg` (tavşan 45, geyik 38, tilki 45); doğma, hedef ve kaçış yolu buna uyar. Rastgele 1000 arazi noktasında ayak yüksekliği hatası ≤ 3 cm |
| 3 | **H8 Sürü** | Geyik sürüsü birlikte dolaşır (yarıçap ≤ 25 m), biri ürkünce ötekiler 0,2–1,0 sn gecikmeyle kaçar, sonra toplanır. Bireyler arası en az bir gövde boyu |
| 4 | **H9 Günlük yol** | Otlak, su ve dinlenme yeri arasında gidiş; suya günde en az bir kez. Kayıt biçiminde de saatten hesaplanır: 1×10 gün = 10×1 gün |
| 5 | **E3a Envanter çekirdeği** (Codex E3'ün ilk yarısı) | `Inventory::Container`: eşya tanımı dosyadan, yığın, ağırlık ve yuva kapasitesi, ekle/çıkar/aktar/böl, hata nedeni metni, kaydet/yükle. Aktarma ya tümüyle olur ya hiç; 100 bin rastgele işlemde eşya sayısı korunur. Oyun adı ya da türü bilmez |
| 6 | **F1 Balık** | `include/Fauna/FishWorld.h`, `src/Fauna/Fish/`: su hacmi, akıntı ve kıyı girdisi; sürü, ürkme, dinlenme. Sudan çıkmaz, dibe girmez; 2000 balık < 0,3 ms; 30/120 FPS aynı. Türler: alabalık, sazan, küçük sürü balığı, `look` ile |
| 7 | **T7 Yeni türler** | Hayvan: karaca, dağ keçisi (eğim 55), sincap, ayı. Böcek: arı, uğur böceği, çekirge. Kuş: ördek, baykuş (gece). Her türün boyu ve hızı için kaynak notu; tür dosyası şema testinden geçer |
| 8 | **N2 Nüfus dengesi** | Yeni türlerle 4 bölge tipi (orman, çayır, dağ, sulak) × 5 tohum × 20 yıl: hiçbir yerli tür sönmez, hiçbiri kapasitenin %130'unu geçmez. Grafik verisi CSV, scratch klasörüne |
| 9 | **S3 Sesler** | Kuş ötüşü (serçe, karga, şahin, baykuş), kurt uluması, arı vızıltısı, ayak sesi (kar, ot, taş). §4.0.3 S2 sınırları aynen |
| 10 | **B2 Kuş davranışı** | Yemlenen kuş, sürüye katılma/ayrılma, şahinden kaçma, ördeğin suya konması. B1 sınırları bozulmaz |
| 11 | **V2a Örnek vadi tarifi** | `scripts/examples/living_valley.json`: arazi, su, bitki, tür ve takvim ayarları; IPC tariflerindeki gerçek alan adlarıyla. Doğrulayıcı betik bilinmeyen metot ya da alan adında hata verir |
| 12 | **T8 Canlı test paketi** | `scripts/test/rt_living_all.py`: bütün canlı betiklerini sırayla koşar, tek satırlık özetler, ayarları geri koyar, ≤ 3 dk. `rt_fauna_live.py` playtest'i kendi açar (`game.playtest` → `operation`); `rt_world_rules.py` olay adı ve `entity` alanı düzeltilir. Kaydet/aç testi geçici dosyayla, kullanıcının projesine yazmadan |
| 13 | **Q2 Dayanıklılık** | Bütün tür/eşya dosyası okuyucularına bozuk girdi: yanlış tip, null, eksik alan, dev sayı, boş dosya. 10 bin rastgele bozma; çökme yok, hata alan adını söyler |
| 14 | **D3 Kılavuz** | `docs/living-world.html`: hayvan, kuş, balık, takvim, nüfus, envanter; tür dosyası yazma örneği TR ve EN. Yalnız kodda olan anlatılır |

Bitirirsen dur ve yaz; Codex'in paketlerine geçme.

#### 4.0.7 Derleme öncesi son kuyruk (2026-12-23)

Tam derleme bu kuyruk bitince bir kez alınır. O zamana kadar kod çalıştırılmadan birikir, bu yüzden denetim sıkı: her pakette değişen `.cpp` ve başlığı içeren en az beş dosya `/Zs` (Studio ve Player), `.bat` testi, üretici `--check`'leri. Sahiplik ve öteki kurallar §4.0.5 ve §4.0.6'daki gibi. Yeni yetenek varsayılan kapalı, kapalıyken maliyeti sıfır.

**İki kuyruk için mantık kuralları.** Bugünkü incelemede sekiz hata bunlardan çıktı; notunda her biri için tek satır cevap ver.
- Her karede çalışan yol örnek, köşe ya da bitki sayısıyla büyümez. Defter değişimi yalnız değişeni günceller; bütün listeyi taramak yalnız yerleşim değişince, fırça sürerken en çok saniyede bir.
- Birimi izle: gramlık olay bütün nesneyi silmez, saniyelik pencere yedi saniyelik sesi kesmez.
- Ayar ya da nüfus değişimi yaşayanı baştan doğurmaz.
- Hız sınırı koyduğun şey hedefinden sonsuza kadar geri kalamaz.
- Duran sahne yeniden çizilmez, GPU'yu boşuna bekletmez.
- Dosyadan okunan her veri hem `x64/Release` kopyasında hem Player paketinde var mı.

**Codex, sırayla:**

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **E4 Bırakılan eşya kalıcı** | Bugün yere bırakılan eşya kaydet/aç sonrası yok, `drops_` hiç yazılmıyor. Projeye ve oyun kaydına yazılır, açılışta aynı yerde ve aynı yığınla bir kez doğar. Oynatma durunca envanter ve bırakılanlar Play anına döner; bugün `playtest_start/stop` kancası yok, envanter değişmiş kalıyor |
| 2 | **S4 Ses olayları** | Uluma 7 sn'lik eğri, ama `FaunaSoundHost` pencereyi 1 sn açıyor: çoğu zaman kesik ya da sessiz. Antigravity S5'in olay arayüzünü bağla: her ses başından sonuna çalar. Adım sesleri gerçek adımdan, zemine göre |
| 3 | **X7 İz zemini kendiliğinden** | `tracks` için `auto`: kar, ıslak kum ve çamur sahnenin kendi verisinden (kar örtüsü, kıyı ıslaklığı, arazi katmanı). Bilinmiyorsa iz yok. Eski 0–3 değerleri aynı kalır |
| 4 | **T9 Beklemeden silme** | `RasterSpawns.cpp` kendi geometrisi olan nesneyi silerken GPU'yu bekletiyor (`free_spawned_meshes`). Tampon, onu kullanan son kare bitince serbest kalır. Her karede bir silmede bekleme 0, çizim sayısı yine başa döner |
| 5 | **X8 Balık sahnede** (F2'yi bekler) | `FishSceneFeed.*`, `BirdSceneFeed` deseni: göl, nehir ve denizden su hacmi, dip derinliği ve akıntı; yalnız izleyicinin yakınındaki sular. `fauna.fish.get/set/status/around`, Python, yetki, panel, proje kaydı. Su silinince balık da gider |
| 6 | **R7 Balık çizimi** | `fauna_animal.*` yolu, üç ayrıntı kademesi, kuyruk dalgası. Su yüzeyinden önce çizilir: yukarıdan bakınca suyun rengi ve kırılması üstüne gelir, su altında görünür, kıyıda karaya taşmaz. RT katmanında su yüzeyinin altındaki balık ya doğru örtülür ya da çizilmez |
| 7 | **R8 Yakın canlı gölgesi** | Tam biçimdeki hayvan (en çok 8) ve yakın kuş güneş gölgesinin yalnız yakın kademesine girer. Hayvan yokken gölge maliyeti değişmez, gölge önbelleği her karede bozulmaz |
| 8 | **K2 Denetim** | Bütün `tests/*.bat`, IPC ve üretici denetimleri, iki hedefte değişen her `.cpp` için `/Zs`; `NEXT_BUILD_CHECKS.md` ve `HANDOFF_LIVING_WORLD.md` güncel |

**Antigravity, sırayla:** (ilk iki paketi Codex bekliyor)

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **F2 Balık çekirdeği, gerçek su** | Bugün tek kutu ve düz dip var, gerçek gölde balık kıyıya girer. Birden çok su hacmi; yüzey, dip ve akıntı noktadan sorulur (sanal arayüz, `Environment` gibi). `settingsJson/applySettingsJson`, `saveState/loadState` (B1c deseni). Eğimli dipli, girintili gölde 2000 balık 10 dk: kıyıya giren 0, dibe giren 0, < 0,3 ms |
| 2 | **S5 Ses olayları çekirdeği** | Her ses türünün süresi var; olay başlangıç anından çalar, sonunda sıfıra iner. Parça parça (0,25 sn) üretilen ses tek seferde üretilenle örnek örnek aynı. Uluma tam duyulur, aynı kurt üst üste binmez |
| 3 | **H10 Uzak kayıt zamanı** | Uzaktaki hayvan 5 sn'de en çok 32 tane işleniyor ve bir turda en çok 60 sn telafi ediliyor: 400'den çok kayıtta zaman kaybolur. 5000 kayıtla bir gün: açlık ve susuzluk 100 kayıtlı dünyayla ±%5 aynı; adım süresi karelere yayılır, en uzun kare < 0,3 ms |
| 4 | **M2 Ot dengesi** | `PastureMap` ile 30 gün, 50 otçul: yenen kütle = giden otların kütlesi + kalan borç (±%1). Hayvan sayısı ve kare hızı sonucu değiştirmez |
| 5 | **N3 Nüfus ve kalıcılık** | Yoğunluk her gün değişirken 30 gün: yakındaki hayvan hiç sıçramaz, sayı hedefe ±%10 yaklaşır (uzakta). Kaydet/yükle sonrası aynı |
| 6 | **T10 Betikler** | `rt_fish_ipc.py`, `rt_drop_items.py` (bırak, kaydet, aç, al; geçici dosyayla), `rt_sound_events.py`; üçü `rt_living_all.py` içine. `living_valley.json`'a göl balığı |
| 7 | **D4 Kılavuz** | `docs/living-world.html`: balık, kalıcı eşya, ses, iz zemini; yalnız kodda olan |

Bitirirsen dur ve yaz; öteki ajanın paketine geçme.

#### 4.0.8 Gerçek modeller ve gece kuyruğu (2026-12-23)

Şimdiki boru hayvanlar yalnız davranış testi içindi. Bu kuyruk gerçek modellerin yolunu açar. Claude aynı anda canlıların RT geometrisini (`VulkanBackend_FaunaRt.cpp`, yazıldı, derlenmedi) ve gece göğünü birleştiriyor.

**İkisi de dokunmaz:** `VulkanBackend*`, `VulkanViewportBackend*`, bütün shader'lar, `Fauna/Render/CreatureInstances.*`, `InsectRender.*`, `NightSky*`, `NightSkySync*`, `World.h`, `RtApi*Night*`, proje listeleri, `NEXT_BUILD_CHECKS.md`. Bağlantı satırlarını nota yaz, Claude bağlar. C++ derlemesi yok; `.bat` testi ve `/Zs`. §4.0.7'deki mantık kuralları geçerli. Paralel başlanır, kimse kimseyi beklemez.

**Codex, sırayla:**

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **I1 RT canlı kodunu ikinci göz** (yalnız okuma) | `VulkanBackend_FaunaRt.cpp`, `fauna_rt_shape.comp`, `fauna_rt_surface.glsl`, `CreatureInstances.cpp` ve `VulkanBackend.cpp` içindeki `recordMovingSurfaces`, `faunaRtMoved` çağrıları. Aranan: eksik bariyer, TLAS/BLAS handle ya da adres yeniden kullanımı, uçuştaki kare tamponuna yazma, satır indeksinin kayması, hiç bitmeyen yeniden çizim, tampon taşması. Pano §4'e yalnız gerçek hata, dosya:satır ve nasıl oluştuğu. Düzeltme yapma. Kısa tut |
| 2 | **G1 Canlı modeli çekirdeği** | Yeni `include/Fauna/CreatureModel.h`, `src/Fauna/Models/`. Rig'li glTF + klipler → GPU'ya hazır poz tablosu. Klip başına eşit aralıklı kareler, köşe başına konum ve normal; ayrıca indeks, renk/UV, malzeme dilimi, sınır kutusu, klip süresi ve adım uzunluğu (m). Üç ayrıntı kademesi (ör. tam, 1/3, 1/10 üçgen). Klip adları sabit: `idle, walk, run, graze, rest, alert, fly, glide, swim`; eksik klip açık hata ya da belirtilmiş yedek, sessizce T pozu yok. Motorun kendi glTF okuyucusunu ve iskelet hesabını kullan, ikincisini yazma. Vulkan ve UI tanımaz |
| 3 | **G2 Poz seçimi** | `CreatureKind`, hareket durumu, hız ve faz → iki kare + karışım oranı. Ayak kaymaz: yürüyüş fazı katedilen yoldan gelir. Klip değişimi 0,2–0,4 sn karışır, faz sıçramaz. 3000 canlı < 0,3 ms |

**G1 kabulü:** iki küçük üretilmiş test modeli (4 ayaklı ve kanatlı) testte kodla kurulur, repoya model girmez. Tablodan okunan köşe, doğrudan iskelet hesabıyla en çok 2 mm farklı. 5 bin köşe × 6 klip bellek boyutu ve pişirme süresi notta. Bozuk dosyada çökme yok.

**Antigravity, sırayla:**

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **T13 RT canlı ve gece betiği** | Yeni `scripts/test/rt_creature_scene.py`. `fauna.status.rt_scene` {creatures, triangles, dropped, frames, tlas_rebuilds, gpu_us, issue}: RT'de Play açıkken `creatures` > 0, `issue` boş, `dropped` 0, `frames` artıyor; saat durunca `frames` 5 sn içinde sabit kalıyor (artıyorsa boşuna çiziliyor); RT → raster → RT geçişinden sonra yine çalışıyor. Ayarları geri koyar, ≤ 60 sn, canlı yoksa PASS değil SKIP. Sahte IPC ile sınanır, canlı koşu derlemeden sonra |
| 2 | **V1 Tür dosyasına model bölümü** | `assets/fauna/{animals,birds,fish}` için isteğe bağlı `model`: dosya yolu, ölçek, ileri ekseni, klip eşlemesi (G1'deki dokuz ad), kademe uzaklıkları. Yokken şimdiki geçici şekil aynen kalır. Okuyucu bilinmeyen alanı ve yanlış tipi alan adıyla reddeder; `fuzz_fauna_schemas.py` bu bölümü de bozar |
| 3 | **A1 Model kaynak listesi** | `docs/dev/FAUNA_MODEL_SOURCES.md` (durum satırı + README indeksi): türlerimizin her biri için rig'li ve animasyonlu aday, bağlantı, lisansın kendi sayfasından okunmuş hali, üçgen sayısı, hangi klipler var. Yalnız CC0 ya da CC-BY; satışı yasak olan ayrı işaretlenir. **Hiçbir şey indirme**, seçim kullanıcının. Bulunamayan türü "yok" yaz |
| 4 | **N4 Ay ışığı davranışa** | `AnimalInput`, `BirdInput`, `InsectInput`'a sona `float moon_light = 0` (0 yeni ay ya da ay batık, 1 tepedeki dolunay). Karanlık gecede hayvanın görme uzaklığı kısalır, dolunayda gece otlayanlar açık alanda daha temkinli, ateş böceği aydınlıkta azalır. 0 iken bugünkü sonuç bit bit aynı. Kaynağı notta. Claude gece durumundan besler |

Bitirirsen dur ve yaz; öteki ajanın paketine geçme.

#### 4.0.9 Model çizimi kuyruğu (2026-12-23, ikinci)

§4.0.8 bitti. **Tam derleme sürüyor: §4'te Claude'un "DERLEME BİTTİ" satırı görünene kadar var olan `.cpp`, `.h`, shader ve proje listesine yazılmaz.** O zamana kadar yalnız yeni dosya, belge ve betik. Kurallar §4.0.7 ve §4.0.8'deki gibi. Kimse model indirmez, seçim kullanıcının.

**Codex, sırayla.** Bu iş için sahipliği alır: `Fauna/Render/*`, `VulkanBackend_FaunaRt.cpp`, `fauna_{shape,common,rt_surface}.glsl`, `fauna_animal.*`, `fauna_shadow.vert`, `fauna_rt_shape.comp`. `VulkanBackend.{h,cpp}` ve `closesthit.rchit` Claude'da; gereken satırı nota yaz.

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **G3 Model çizimi** (yeni dosyalarla başlar: `Fauna/Render/CreatureModelGpu.*`, `fauna_model.glsl`) | Türün `model` bölümü varsa `CreatureModel` bir kez, işçi iplikte pişer; bitene kadar geçici şekil çizilir. Poz ve yüzey tabloları tek yerde, raster, gölge ve RT aynı köşe fonksiyonunu okur. Önceki kare pozu da aynı seçimden gelir (hareket vektörü, gürültü azaltıcı). `model` yoksa bugünkü görüntü ve maliyet aynı. Kullanıcı gerçek doku ve tüy istiyor (23 Aralık): renk, normal ve pürüzlülük dokusu UV ile okunur, tür başına tek doku takımı; dokusuz modelde malzeme rengi. Bunun için `closesthit` ya da bağlama değişikliği gerekirse önce nota yaz. Tüy bu paketin dışında, ama köşe tablosu sonradan kabuk katmanına izin versin |
| 2 | **G4 Bütçe ve taşma** | Bugünkü RT tamponu 98.304 üçgen. Gerçek modelle sığmayan kademe düşürülür, en yakın canlı hiç kaybolmaz, `dropped` doğru sayılır. Hedef: 60 görünen canlı rasterda < 0,5 ms, RT geometri < 1,5 ms. Kare başına CPU işi köşe sayısıyla büyümez |
| 3 | **G5 Yetenek yüzeyi** | `fauna.status` türe göre `model`: `none/baking/ready/error`, hata metni, üçgen, bellek. Python, tarif ve panelde görünür. Bozuk model dosyasında tür geçici şekle döner, uygulama sürer |

**Antigravity, sırayla:**

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **A2 Kaynak listesini tamamla** | A1'de yaban domuzu bağlantısı arama sayfası, bir model değil. Her aday tek modelin kendi sayfası olsun: üretici, sayfadaki lisans, üçgen, klip adları. "yok" yazan türlerde (tavşan, ayı, keçi, sincap, beş kuş, üç balık) en az iki kaynak daha aransın. Üsluba sütun: gerçekçi mi, düşük poligon mu. Görmediğini yazma |
| 2 | **P1 Gece parlak tanecikler, teşhis** | CPU ışıklı yağmur, kar ve duman levhaları gece yazarın güneş ışığını okuyor. Hangi satır, hangi ışık listesi; `m_cachedLights` ile değişmesi yeter mi; Studio ve Player yolları. Yalnız not, kod yok |
| 3 | **T14 Betikler tek yerde** | `rt_night_sky.py` ve `rt_creature_scene.py`, `rt_living_all.py` içine; toplam ≤ 4 dk, ayarlar geri. Her betik exe tarihini yazar; tek betik çökünce kalanlar sürer |
| 4 | **N5 Gece ritmi testi** | `moon_light` anlamı değişti: `< 0` bilinmiyor (eski sonuç), `0` aysız, `1` tepede dolunay. Eski `0 = etkisiz` seçimi zifiri gecede 25 m, az ayda 16 m veriyordu. `fauna_animal_test`e: −1 eskiyle aynı; 0→1 görme uzaklığı kesintisiz artar; 4 ay evresi × 24 saat tablosunda ay doğarken sıçrama yok |
| 5 | **S6 Süre sınırları** | Son koşuda üç sınır tutmadı (`B1#4` 0,353/0,3 ms, `F2` 0,329/0,3 ms, `B3#3` 109,9/28,3 µs). Derleme bitince boş makinede üç kez ölç. Yine tutmuyorsa hangi değişikliğin yavaşlattığını bul ve düzelt; sınırı gevşetme |

#### 4.0.10 Derleme sürerken kuyruğu (2026-12-23, üçüncü)

§4.0.9'dan yalnız S6 ve Codex'in yamayı uygulaması kaldı, ikisi de "DERLEME BİTTİ" satırını bekler. Kilit aynen geçerli: **var olan `.cpp`, `.h`, shader ve proje listesine yazılmaz**, gereken değişiklik `docs/dev/` altında ayrı yama olarak hazırlanır. Derleme makineyi kullanıyor: ağır test ve Blender aynı anda tek süreç, GPU ölçümü yok. Modeller yalnız test içindir ve git dışındadır.

**Codex, sırayla** (girdi: `assets/fauna/models/{red_deer,wolf,fox}.glb`):

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **G3b Doku piksel başına** | G3 dokuları köşelere pişiriyor; 9 bin köşede 2K kürk dokusu kaybolur, kabul edilmedi. Raster ve RT, renk ve normal dokusunu UV ile **piksel başına**, mip'li okur; tür başına tek takım. Köşe rengi yalnız dokusuz modelde ve uzak kademede kalır. `VulkanBackend`, `closesthit` ve doku tablosunda gereken satırlar yamanın ayrı bölümünde, Claude inceler. Model olmayan sahnede maliyet aynı. Doku belleği `fauna.status`te |
| 2 | **G4b Poz tablosu küçültme** | Bugün 159 / 131 / 122 MB. 16 bit konum (klip sınır kutusuna göre), oktahedral normal, klip başına kare hızı (yavaş klipler 10, walk ve run 30), kareler arası ara değer. Tür başına ≤ 35 MB, köşe hatası ≤ 2 mm, ayak yerinde titremez. Üç model için önce/sonra tablosu |
| 3 | **G6 Kabuk tüy, raster** | Yeni `fauna_fur.vert/.frag`. Tüy boyu `TEXCOORD_1.x` (metre), Blender tarifi `scripts/fauna/fur_shells.py`. Yalnız en yakın N hayvan (ayar, varsayılan 4), 16 kabuk, uzaklıkla azalıp sıfıra iner, geçişte sıçrama yok. Rüzgâr sınıfı ve hareket vektörü gövdeyle aynı. Gölgeye girmez. RT'de tüy yok: orada gövde dokusu yeter, not düş. Süre hedefi 4 hayvan ≤ 1 ms, ölçüm derlemeden sonra |

Üçü de ayrı yama; sıra G3–G5 yaması → G3b → G4b → G6, her biri öncekinin üstüne `git apply --check` geçer.

**Antigravity, sırayla:**

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **P2 Gece parlak tanecikler, düzeltme yaması** | P1 teşhisi kabul. Üç bulgu tek yamada: `build`/`litLightsFor` çizilen ışık listesini parametre alır, aysız gecede boş liste yedeği karanlık kalır, `skyDirection` aynı kaynaktan okur. Studio ve Player aynı yol. Geçici kopyada `/Zs`; gündüz sonucu birebir aynı (çevrimdışı test) |
| 2 | **M3 Model denetçisi** | `scripts/fauna/check_model.py`, yalnız Python, Blender yok. GLB'yi okur: zeminin altına inen köşe (klip ve kare), ayak kayması (`strideM` ile), döngü başı/sonu farkı, köşe başına ağırlık toplamı ve > 4 kemik, eksik klip, tüy boyu aralığı, açık kenar. Üç modelde koşar, bulduğunu sayıyla yazar. Modeli düzeltme, yalnız raporla |
| 3 | **M4 Dişi geyik** | Sürüde yalnız erkek var. `scripts/fauna/deer_variant.py`: `red_deer` Blender dosyasından boynuzsuz, boyun yelesi kısa, %85 boyda dişi; aynı klipler. Kaynak `E:\3d model_arsiv\RayTrophi_hayvanlar\red_deer\red_deer.blend`, **üzerine yazma**; çıktı `assets/fauna/models/red_deer_female.glb`. M3 geçer, üç poz görüntüsü bakılıp silinir. Boynuz sökülünce kafada delik kalmaz |
| 4 | **M5 Kabul listesi** | `docs/dev/FAUNA_MODEL_ACCEPTANCE.md`: gerçek modeller ilk kez oyunda görününce bakılacak en çok 12 madde, ucuzdan pahalıya; her birinde ne görülmeli, bozuksa ne demek, hangi komut. Sessizce makul görünen hatalar işaretli (ör. ay ışığında tüy parlaması, donuk poz, ters yüz) |

#### 4.0.11 Antigravity kuyruğu (2026-12-23, dördüncü)

M3, M4, M5 kabul. P2 kabul edilmedi, ilk iş onun düzeltmesi. Kilit aynı: var olan kaynak dosyaya yazılmaz. Önizleme görüntüleri `%TEMP%/rt_fauna_preview/` içine, **silme**: Claude bakacak.

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **P2b Gece tanecikleri** | `litLightsFor` ışığı `reference_e`'ye böler, bu da sahnedeki ışıkların kendi toplamıdır (`ParticleBillboardBuilder.cpp:126-162`, `:209`). Yalnız ay kalınca oran yine 1 olur ve tane gündüz gibi parlar. Referans, yazarın gündüz ışığından gelmeli; ay onun küçük bir kesri kalır. Ayrıca: (a) gündüz bütün ışıklar görünmezken eski yumuşak yedek ışık korunur, yedek yalnız gece modu etkin ve ay yokken kapanır; (b) `skyDirection()` otomatik olmayan iki çağrıda (`TransientVfx.cpp:398`, `:784`) artık `{0,0,0}` dönebilir, tüketicisi sıfır vektörü normalize ediyor mu kanıtla. Test: aynı tane, öğle / dolunay / aysız; sonuç oranı ekrandaki bir kayanınkiyle aynı büyüklükte, sayılarla |
| 2 | **M6 Yatış pozu zemine oturur** | `rest`: geyik −0,152, dişi −0,141, kurt −0,082, tilki −0,044 m. Hedef hiçbir klipte −0,02 m altı. Gövdeyi yukarı kaldırıp havada bırakma: batan bacak ve ayak, zemine yatırılarak düzelir. `deer_retarget.py`, `canid.py` içindeki yatış kısmı; `.blend` ve GLB yeniden üretilir, diğer klipler bayt düzeyinde olmasa da köşe farkı < 0,1 mm. Her tür için yan ve önden görüntü |
| 3 | **M7 Karaca** | `roe_deer.json` için model yok. `deer_variant.py` ile dişi geyikten: omuz boyu tür dosyasından, kızıl-kahve tek renk, beyaz ayna, ince boyun, tüy boyu orantılı. Dokusu ayrı PNG'den gelir, geyiğinki değişmez. M3 denetimi ve görüntü |
| 4 | **M8 Önizleme aracı** | `scripts/fauna/preview_sheet.py`: herhangi bir model GLB'si için bütün klipler × 3 kare, tüylü, tek PNG, ≤ 60 sn. `fur_shells.py` ve `shot.py` yeniden kullanılır. Beş modelde koşar |
| 5 | **M9 Birey farkı, tasarım notu** | `docs/dev/FAUNA_INDIVIDUAL_VARIATION.md`, en çok bir sayfa, kod yok: tohumdan boy (±), renk tonu ve cinsiyet; tür dosyasındaki alanlar, sürüde erkek/dişi oranı, tek doku takımıyla nasıl olur, Codex'in G3b tablosunda gereken yer |

#### 4.0.12 Codex: yamaları kaynağa al (2026-12-23, beşinci)

G3b (sRGB düzeltmesiyle), G4b, G6 kabul. **Derleme bitti, kaynak kilidi kalktı.** Tek kısıt: Claude canlı test yapıyor, "TEST BİTTİ" satırına kadar **`x64/Release` altına hiçbir şey yazılmaz** (shader, asset, betik) ve Studio/Player açılıp kapatılmaz. Kullanıcıya yeni derleme, bütün parti hazır olunca bir kez söylenir.

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **C1 Yamaları uygula** | G3–G5 → G3b → G4b → G6 kaynağa. `source/shaders/*.spv` güncel. Studio + Player + Android listeleri, IPC tarifi ve üç denetim OK, `/Zs` iki uygulama. `red_deer`, `wolf`, `fox` tür dosyasına `model` bölümü (yalnız `RayTrophiStudio/assets`). `NEXT_BUILD_CHECKS.md` başına en çok 10 madde. `x64/Release`'e gidecek dosyaların listesi nota |
| 2 | **G7 Birey farkı** | Antigravity'nin M9 notuna göre: tohumdan boy, renk tonu, cinsiyet. Dişi model `red_deer_female.glb`; sürüde oran tür dosyasından. Aynı canlı her zaman aynı görünür (kayıt/aç, uzaklaş/yaklaş). M9 yoksa beklemeden sen karar ver, nota yaz. Tür dosyasında alan yoksa bugünkü sonuç |
| 3 | **G8 Pişirme önbelleği ve bellek ömrü** | Tür başına 1–1,7 sn pişirme her açılışta yineleniyor. Sonuç diske, anahtar: GLB içeriği + biçim sürümü; bozuk ya da eski dosya sessizce yeniden pişer, yazma yarım kalırsa zarar vermez. Yalnız sahnede yaşayan türler GPU'da durur; 60 sn görünmeyen tür, uçuştaki kare bitince bırakılır (ışın yapısı adresleri dahil: `waitFenceBounded` dersi). `fauna.status.models` bunu gösterir |

#### 4.0.13 Codex: böcek modelleri (2026-12-23, G8'den sonra)

Model hazır: `assets/fauna/models/butterfly.glb` (8.004 üçgen), `butterfly_lod1.glb` (604), `butterfly_lod2.glb` (28). Aynı iskelet, aynı 7 klip, aynı ölçü; dokuları 2048 / 512 / 128. Üretim: `scripts/fauna/README.md`.

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **G9 Hazır LOD dosyaları** | `model.lods` (dosya listesi) verilirse otomatik sadeleştirme koşmaz; otomatik yöntem ince kanadı bozar. Verilmezse bugünkü yol aynen. Poz seçimi kademeler arasında ortak, geçişte kanat sıçramaz |
| 2 | **G10 Böcekte `model`** | `insects/*.json` `model` alır, `butterfly.json` bağlanır. Kademe metreyle değil **ekrandaki boyla** seçilir: ≥ 90 px LOD0 (kare başına en çok 4), ≥ 20 px LOD1, ≥ 5 px LOD2, altı bugünkü damga, ≤ 1,5 px çizilmez. Sınırda titremesin (%15 pay). 500 kelebek, 4'ü yakında: raster ek GPU ≤ 0,3 ms |
| 3 | **G11 Davranış → klip** | Uçuş `fly` (**klip tam bir kanat çırpışı**, hızı `wing_hz`), konma `idle` / `rest`, çiçekte `graze`, ürkünce `alert`. Bugün konan böcek hangi yüzeye oturuyorsa ayaklar oraya değer (GLB'de ayak y = 0) |
| 4 | **G12 Işık geçiren kanat** | `TEXCOORD_1.y` = 1 kanat, 0 gövde (`x` hâlâ kıl boyu, metre). Güneş arkadayken kanat ışır; raster ve RT aynı terim, gece gündüzden parlak değil |
| 5 | **G13 Bellek** | LOD0 pozları: 8.260 köşe × ~550 kare, sıkıştırılmamış 109 MB. Hedef tür başına ≤ 8 MB: yavaş klipler (`idle`, `rest`, `graze`) düşük kare hızında ya da LOD0 kemikle bükülür. Seçimi sen yap, ölçüyü yaz |

RT'de aynı üç kademe gerçek geometri olur; damga yalnız LOD2 altında kalır.

**Dört böcek daha hazır (aynı ad düzeni, aynı 7 klip):** `bee`, `ladybug`, `dragonfly`, `grasshopper` (LOD0 5.800–8.300, LOD1 438–628, LOD2 56–80 üçgen). `insects/*.json` dosyalarına bağla. Ateş böceği ve sinek sürüsü bugünkü çiziminde kalır.

| # | Paket | Bitti ölçütü |
|---|---|---|
| 6 | **G14 Saydam kanat** | Bu dördünde iki malzeme var: `body` (opak) ve `wing_clear` (glTF `alphaMode` BLEND ya da MASK; saydamlık dokunun alfası: zar ≈ 0,07–0,34, damar 1). Sıralama gerektirmeyen noktalı saydamlık (dither + TAA); RT'de ışın aynı olasılıkla geçer. LOD2'de zar yok sayılıp yalnız damar rengi çizilebilir. Kanadın gölgesi hafif olmalı. Kelebekte zar yok, opak kalır |

`TEXCOORD_1.x` = 0 olan yerde kürk kabuğu çizilmez. Uğur böceğinde kapalı kanat kemiği küçültülür (ölçek animasyonu), pişirici kemik ölçeğini korumalı.

#### 4.0.15 Codex: kuşlar ve büyük modeller (2026-12-23)

G9–G14 kaynağa uygulandı. Kullanıcı tam derlemeyi alırken bu paketler `docs/dev/FAUNA_G15_G17.patch` olarak hazırlanır.

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **G15 Kemik poz tablosu** | Bugün her kare köşe köşe saklanıyor. `sparrow.glb` 11.719 köşe ve 15 saniyelik kliplerle bu yolda 100 MB'ı aşar. Köşe × kare tablosu bütçeyi (model başına 8 MB) aşan modelde kemik matrisleri saklanır: 56 kemik × kare × 48 bayt. Köşede 4 kemik indeksi ve ağırlığı durur, karıştırma `faunaModel()` içinde yapılır; raster, gölge ve RT aynı yolu kullanır. Küçük modeller eski yolda kalır. Serçe tablosu ≤ 3 MB, iki yolun köşe farkı ≤ 0,05 mm, geyik LOD0 raster süresi ölçülür |
| 2 | **G16 Kuş kademeleri** | Kuşta da hazır `lods`: 90 / 20 / 5 px, yüzde 15 geçiş payı, en çok 4 LOD0. Sürüdeki uzak kuşlar LOD2 ya da damga. 300 kuşta raster ≤ 0,3 ms |
| 3 | **G17 Serçe bağlantısı** | `sparrow.json` `model` alanı. Uçuş → `fly` (`flap_hz` ile, tek çırpış), süzülme → `glide`, yerde gezme → `walk` (sekme başına 6,2 cm), ürküp kaçma → `run` (10,5 cm), yem → `graze`, tetikte → `alert`, tünek → `idle`/`rest`. Kalkış ve konuşta klipler karışır; ayak dal ya da yer noktasında durur. `plumage` malzemesi kürk kabuğu alır (`TEXCOORD_1.x`), `eye` almaz |

#### 4.0.14 Antigravity: kuş modelleri (2026-12-23)

Kaynak: `E:/3d model_arsiv/animals/` (**yalnız okunur**, kopyada çalış). Örnek düzen: `scripts/fauna/butterfly.py` (kademeler, klip adları, ölçü denetimi). Ortak ölçüt: GLB metre, yüz +z, tüneyen kuşun ayağı y = 0, en çok 4 ağırlık, 3 kademe (≈ 8.000 / 700 / ≤ 40 üçgen; doku 2048 / 512 / 128), klipler döngüsel, `fly` **tam bir kanat çırpışı**, `TEXCOORD_1.x` = 0 (kuşta kürk kabuğu yok). Çıktı `assets/fauna/models/`, git dışı.

| # | Paket | Bitti ölçütü |
|---|---|---|
| 1 | **K1 Arı kuşu** | `hummingbird.blend`: 12 kemik, 3.498 üçgen, 4K doku, parçacık tüyü. Boy 9 cm. Klipler: `fly` (havada asılı, yatay sekiz çizen çırpma), `glide` (ileri uçuş, gövde yatay), `graze` (çiçekte gaga ileri-geri), `idle` (tünemiş, kanat kapalı, baş kesik kesik döner). Kapalı kanat gövdeye oturur, içinden geçmez; oturtulamıyorsa söyle. Parçacık tüyü dışarı verilmez, yerine doku. Işığa göre renk değiştiren boğaz için maske `COLOR_0.a`: boğaz 1, gerisi 0 |
| 2 | **K2 Çiğdeci iskeleti** | `Myna Bird.fbx`: 19.418 üçgen, 4K doku, iskelet yok, uçuş pozunda. Boy 25 cm. Omuz, dirsek, bilek, el ve en az 4 telek kemiği; kuyruk yelpazesi, boyun, baş, alt gaga, bacak ve parmaklar. **Önce yalnız kapalı kanat pozunu yap ve üç açıdan görüntüle; iyi durmuyorsa klip yazmadan dur, panoya yaz.** Sonra: `fly`, `glide`, `idle`, `walk` (seker), `graze` (gagalar), `alert` |
| 3 | **K3 Karga** | `Raven.glb` (kullanıcı buldu): 2.652 üçgen, 48 kemik (kanatta 3 + telek, gaga, parmaklar), 2K doku. **Ağ kemiklere bağlı değil ve klip yok:** ağırlıkları sen ver, sonra K2'deki klipler. `Icosphere` nesnesi atılır. Mor-mavi doku doğal kargaya çevrilir: koyu siyah, tüyde hafif mavi-mor parlama, göz koyu kahve. Boy 47 cm. Yine önce kapalı kanat görüntüsü, iyi değilse dur |

**Sıra: K1 → K3 → K2.** Çiğdeciden karga türetilmeyecek. Serçeyi (`BirdRender_fbx.fbx`, `scripts/fauna/fbx6_ascii.py` ile açılır) Claude yapıyor, dokunma.

Her paket için `preview_sheet` sayfası `%TEMP%/rt_fauna_preview/` içine. C++ ve shader'a dokunma, uygulama açma.

### Dalga 0 · Sözleşme

| Paket | Kim | Yük | İş | Bitti ölçütü |
|---|---|---|---|---|
| S1 ✔ | Claude | O | `LiveWorld/` ve `Fauna/` başlıkları, sahte `Environment` | Altı başlık tek başına derlenir, 15 denetim geçti |
| S2 ✔ | Codex | H | Sözleşmeyi bitki gözüyle incele: scatter eleme öncesi `candidate` değerini üretebilir mi, fırçayla konan bitki ne alır? | Panoda onay ya da en çok beş itiraz |
| S3 ✔ | Antigravity | H | Sözleşmeyi böcek gözüyle incele: eksik girdi ya da çıktı var mı? | Aynı |

**Kapı 0 ✔ (2026-12-22):** kararlar §3.1'de, sözleşme dondu.

### Dalga 1 · Birbirine dokunmayan üç iş

| Paket | Kim | Yük | İş | Bitti ölçütü |
|---|---|---|---|---|
| W1 ✔ | Claude | A | Çalışırken ekle/sil: kayıt, tutamak, CPU sahnesi, Studio'da oynatma durunca geri dönüş | Uygulamasız 18 denetim ve iki proje için `/Zs` geçti; ayrıntı §4.1 |
| W2 ✔ | Claude | A | Raster ve RayFusion'da tek nesne ekle/sil, geç silme | Uygulamasız kuyruk testi ve iki proje için `/Zs` geçti; ayrıntı §4.2 |
| P1 ✔ | Codex | O | Scatter kimliği (§3.1). `point_sphere_ids` gibi `instances` ile hizalı ayrı dizi, `InstanceTransform` değişmez; silme, geri alma ve kayıt diziyi birlikte taşır. `vegetation` yeniden doldurması geçici grupla çalışıyor: kaynak kimliği ona da geçmeli. Bu paket `src/Scene/InstanceGroup.cpp` ve `GpuFoliageScatter.*` dosyalarını da kapsar | Uygulamasız test: yoğunluk ve maske değişince ortak kalan her bitkinin anahtarı, konumu, boyu ve türü aynıdır; anahtar tekrarı yoktur; CPU ve GPU aynı adayları üretir |
| B1 ✔ | Antigravity | H | Tür dosyaları ve okuyucusu: kelebek, ateş böceği | Bozuk 20 dosyanın hepsi alan adıyla reddedilir |
| B2 ✔ | Antigravity | O | Halka, hücre, nüfus, elenme nedeni | INSECTS §9 madde 1, 2, 7 |

### Dalga 2

| Paket | Kim | Yük | İş | Bekler | Bitti ölçütü |
|---|---|---|---|---|---|
| W3 ✔ | Claude | O | Vulkan RT'de ekle/sil | W2 | `/Zs` |
| W4 ✔ | Codex | O | Çarpışma, fizik gövdesi, seçim ışını | W1 | `/Zs` |
| W5 ✔ | Claude | O | `world.spawn`, `world.despawn`, `world.spawned`; Python; Player izni | W1 | Denetim betikleri geçer |
| P2 ✔ | Codex | O | Deftere göre bitki gizleme ve yenileme | P1 | Gizlenen bitki komşusunu kaydırmaz |
| B3 | Antigravity | O | Davranış ve uçuş (INSECTS §5–§6) | B2 | INSECTS §9 madde 3–6 |
| B4 | Antigravity | H | İz görüntüleyici: yolları kuşbakışı SVG'ye çizer | B3 | Uygulama açmadan davranış görülür |
| T1 | Antigravity | H | `rt_world_spawn.py`: 500 ekle/sil, ad yeniden kullanma, sahne değiştirme | §3.2 | Betik hazır, koşu kapıda |

**Kapı 1, derleme:** T1 Studio ve Player'da geçer; silinen nesnenin görüntüsü, gölgesi, çarpışması ve RT kopyası ayrı ayrı yoktur.

### Dalga 3

| Paket | Kim | Yük | İş | Bekler | Bitti ölçütü |
|---|---|---|---|---|---|
| D1 | Codex | O | Gerçek `Environment`: iklim, zemin, toprak nemi |  | Eksik girdi `known=false` döner |
| D2 | Codex | O | Defterin proje ve oyun kaydına girmesi | P2 | Kaydet/aç sonrası toplanan bitki dönmez |
| R1 | Claude | A | Örnekli canlı çizimi ve shader | B3 | `/Zs`, SPV iki yerde |
| R2 | Codex | O | `fauna.*`, Python, yetki, Studio ve Player bağlantısı | D1, P3 ✔ | Denetim betikleri geçer |
| P3 | Codex | O | Çiçek ve su kıyısı `Attractor` listesi | P1 | Mevsim kapanınca `active=false` |
| P4 | Codex | H | `FaunaUI.cpp`: aç/kapat, yoğunluk, türler, "neden yok?" | §3.2 | Panel kendine ait durum tutmaz |
| T2 | Antigravity | H | `rt_fauna_ipc.py`, `rt_world_memory.py` | §3.2 | Betikler hazır |

**Kapı 2, derleme:** canlı çayır ve hatırlayan dünya; üç kullanım (simülasyon, sinematik, oyun) aynı sahnede denenir.

### Dalga 4 ve sonrası

| Konu | Claude | Codex | Antigravity |
|---|---|---|---|
| Böcek ek | Yağış ve ses bağlantısı | Işık çekim noktaları | Yusufçuk, sinek sürüsü, tepki ayarı |
| Hayvan | Üç biçim, animasyon pişirme, uyku maliyeti, karar çekirdeği | Otlak ve su haritası | Tür dosyaları, sürü testleri, sesler |
| Ekosistem | Nüfus, besin, mevsim | Biyom kuralları, önizleme, Dünya paneli | Örnek bölgeler, panel testleri |

Bu üçü **kapı 2'den sonra** paketlere bölünür. Şimdi ayrıntılandırmak, böcekten öğreneceğimizi tahmin etmek olur.

### 4.1 W1 sonucu ve sonraki paketlere kalanlar

Hizmet `LiveWorld/SceneSpawns.h`: `spawnInScene`, `spawnGeometryInScene`, `despawnFromScene`, `despawnSince`. Henüz onu çağıran komut yok (W5).

- **Oynatma durunca geri dönüş:** `PlaytestSnapshot` başlangıç işaretini tutar, `restore` sonradan doğanları siler. Studio'da durdurma, yeniden başlatma, kontrol noktası ve Player'da aynı yol.
- **Kopya geometriyi CPU'da paylaşamaz:** düz mesh dünya konumunu (`P`) da taşır. Paylaşım GPU'dadır (W2).
- **Silinen mesh hemen serbest bırakılmaz:** Embree ve Vulkan ham işaretçi tutar. `releaseRetired(generation)` çağrılana kadar bekler.
- **İsim yeniden kullanılmaz:** yuva ve nesil adın parçasıdır.
- `cast_shadow` istekten çıkarıldı: motorda mesh başına gölge anahtarı yok, alan sessizce yok sayılırdı.

| Paket | Yapması gereken |
|---|---|
| W3 | `cloneRtObjectByNodeName` var, silme karşılığı yok. `m_soloBlasIndexedMesh` ham işaretçisi silinen nesnede temizlenmeli |
| W4 | `collision` ve `rigid_body` bugün açık hatayla reddediliyor. ★ Düşmüş bir gövdenin mesh'i pozu köşelerinde taşır; ondan alınan kopya yatık doğar, dinlenik mesh'ten kopyalanmalı |
| W5 | Kural aksiyonu `entity.spawn` (prefab) zaten var ama Player'da kapalı ve geri alma geçmişine yazıyor; bu hizmete geçirilir. Paketteki mesh yolu `spawnGeometryInScene` ile bağlanır |

### 4.2 W2 sonucu ve bilinen sınırlar

Doğan ve silinenler `LiveWorld/SpawnChanges.h` kuyruğunda birikir; Studio ve Player karede bir kez `AppRuntime::applySpawnChanges` ile uygular (`src/Viewport/RasterSpawns.cpp`).

- **Kopya tek satırdır:** kaynağın GPU mesh'i ve ışın yapısı paylaşılır. Çalışırken üretilen geometri kendi mesh'ini alır, silinince toplu serbest bırakılır.
- **Silinen satır gizlenir ve yeniden kullanılır.** Aynı karede değil: yer değişimi hareket gibi görünürdü.
- **Tam kuruluma dönüş:** aynı karede başka bir geometri değişikliği, kaynağı değişmiş paylaşılan mesh ya da bayat raster kopyası. Sebep loga yazılır: `spawns need a full build`.
- **Bedeli olan anlar:** tablo büyüyünce bir yeniden dizilim, nesne sayısı yeni bir tepe yapınca bir ışın yapısı kurulumu. İkisi de kareyi bekletir; büyüme payı bu yüzden var. Süreler ölçülmedi.
- **CPU ışın yapısı (seçim, ışın sorgusu) en çok saniyede bir** arka planda yenilenir; yeni nesne o kadar geç seçilir.
- Sulu sahnede kıyı alanı yeniden pişebilir.

### 4.3 W3 ve bitki gizleme sonucu

Kod `src/Backend/VulkanBackend_LiveWorld.cpp`. Çağıran `AppRuntime::applyRtSpawnChanges`; ekranda hangi kopya varsa kuyruğu o alır, öteki gösterilirken tam kurulur.

- **Vulkan RT:** kopya kaynağın ışın yapısını kullanır, silinen satır maskelenir ve yeniden kullanılır. Çalışırken üretilen geometrinin yuvası sonraki yeni mesh'e verilir; bellek en yüksek anlık sayıda kalır.
- **Paylaşılan ışın yapısı yerinde değiştirilmez.** Kaynak ya da kopya biçim değiştirirse bir kez tam kurulum olur, sonra herkesin kendi yapısı vardır.
- **Her partide GPU beklenir** ve ışın tablosu bir kez kurulur. Süresi ölçülmedi.
- **Bitki gizleme:** `LiveWorld/WorldState.h` içindeki defter ve saat. `tickWorld` ortak simülasyon saatinden çağrılır; oyun dururken zaman durur ama yazılan değişiklik görünür. Yalnız maske değişir, sıra değişmez.
- Bir bitki değişince bütün bitki satırları bir kez taranır. Çok büyük alanda bu bir kare duraksatabilir; ölçülmedi.
- Oynatma durunca defter ve saat Play anına döner; yeni sahnede sıfırlanır.

### 4.4 W5 sonucu

- `world.spawn`, `despawn`, `spawned`, `record_change`, `changes`: Studio ve Player'da aynı kod (`src/Api/RtApiWorldEntities.cpp`), Python `rt.world.*`.
- `world.spawned` içindeki `at` **doğum yeridir**; düşen cisim başka yerde olabilir.
- Kural aksiyonu `entity.spawn` artık `source` alır ve Player'da çalışır. `prefab` biçimi Studio'da kalır. `entity.despawn` doğmuş nesneyi gerçekten siler, elle konmuş olanı gizler.
- **Defter projeye ve oyun kaydına yazılır** (D2 bağlandı). Eski oyun kaydında defter yoksa projedeki korunur. Projede bozuk defter açılışı durdurmaz: hata yazılır, defter boş açılır.
- Paketteki mesh dosyasından doğurma açılmadı: `source` bugün yalnız sahnedeki nesnedir.

## 5. Bağlama notu biçimi

Paket bitince panoda §4'e yazılır:

```
<Ajan> → Claude · <Paket> BİTTİ · <tarih>
Yeni dosyalar: ...            (hangisi Studio, hangisi Player)
Çağrı noktası: hangi işlev, hangi thread, hangi sırada
IPC isteği: metot adı, yetki, tek satır özet      (yoksa "yok")
Test: komut ve son satırı
Açık: bilinen sınır, denenmeyen
```

## 6. Kapıda birleştirme sırası (Claude)

1. Notları ve değişen dosyaları oku; sahiplik dışı dosya değiştiyse geri sor.
2. Uygulamasız testleri yeniden koş. Notta yazan sonuca güvenme.
3. Bağlama dosyalarını yaz, denetim betiklerini koş, `NEXT_BUILD_CHECKS.md`'yi güncelle.
4. Kullanıcıya tek derleme listesi ver. Kapı geçmeden sonraki dalganın birleştirmesi yapılmaz.

## 7. Kullanıcının ajanlara vereceği başlangıç metinleri

Kuyruklar açık (§4.0). Ajan durduysa ya da yeni oturum açıldıysa:

> **Codex** ya da **Antigravity:** `docs/dev/LIVING_WORLD_WORK_PACKAGES.md` §1–§3.2, §4.0, §4.0.1 ve panonun §1'ini oku. §4.0'daki kendi sıranda bitmemiş ilk paketten başla; bitince §5 biçiminde notunu yaz ve sıradakine geç. Claude'u bekleme.

Aynı anda tek paket yapılır; paketler sırayla biter.
