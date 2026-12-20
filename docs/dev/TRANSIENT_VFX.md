# Geçici hacim efektleri • 12 Aralık 2026

## VFX Library

Sıradaki çalışma [viewport hızlı paneli ve VFX Composer planında](VIEWPORT_VFX_UX_PLAN.md) izleniyor.

Game Design açıkken alt **Game Editors → VFX Library** sekmesine geç.
**Effects → Browse VFX Library** aynı sekmeyi seçer. Diğer çalışma alanlarında
**Game Tools → VFX Library** alt doka yerleşen ayrı pencereyi açar.

Katalogda 60 hazır efekt ve 15 alt kategori bulunur. Geniş panelde soldaki
ağacı, dar panelde açılır menüyü kullan. **Favorite** seçimi projeyle saklanır.
**Recently used** o oturumun son 16 önizleme ve düzenleme seçimini gösterir.

| Kategori | Alt kategoriler |
|---|---|
| Energy (9) | Rifts, Signature, Anomalies |
| Fire (15) | Flames, Ignition, Heat, Embers |
| Atmosphere (21) | Dust, Steam, Smoke |
| Impact (15) | Ground, Sparks, Structures, Road, Pressure |

Arama ad, açıklama, kategori ve katman türlerini tarar. **Project** filtresi
projeye uygulanmış, tek bir `vfx.spawn` eyleminden oluşan presetleri listeler.
Çoklu katman grubu tek eylem sayılır. Karışık oyun eylemleri Effects'te kalır.
Kart çizimi ilk katmanın türünü simgeler. Çizgi ilk katmanın boyut anahtarlarını,
renk şeridi RGB anahtarlarını veya türün temsilî renklerini gösterir.
Çizimler statiktir. Karttaki süre gecikmeler dahil tanımlı en uzun süredir.
Önbellekli kliplerde süre belirtilmemişse türün varsayılanı gösterilir.

- Tek tıklama veya klavyeyle kartı etkinleştirme sahnede önizleme başlatır.
  Hazır efektler kameranın üç birim önünde başlar. **Stop preview** mevcut
  geçici efekt önizlemelerini durdurur.
- Çift tık veya **Edit copy** sağda **Game Inspector → VFX** sekmesine bir
  taslak ekler. Dar düzende **Inspector → VFX** alt sekmesi açılır.
  Çakışan adlara sırayla `_2`, `_3` eklenir. **Project → Edit preset**
  mevcut taslağı seçer. Playtest sırasında önizleme ve düzenleme kilitlidir.
- **Apply edits** ve **Discard all** Effects ile paylaşılan taslağın tamamını
  etkiler. Kalıcı kayıt için Apply sonrasında projeyi kaydet.

### VFX Actor

Kartı viewport'a sürükle. Turkuaz kutu katmanların tahmini en büyük hacmini
gösterir. İlk yüzeye, yüzey yoksa Y=0 düzlemine bırak. Turuncu uyarıda yerleşim
yapılmaz. **Place** seçili kartı kameranın üç birim önüne koyar. **Assign to actor**
seçili aktörün preset bağlantısını değiştirir. Proje presetini silmeden veya adını
değiştirmeden önce onu kullanan aktörleri başka presete bağla.

Viewport'taki **FX** işaretinden veya **Game Outliner → VFX Actors** listesinden
seç. Geniş düzende **Game Inspector → FX Actor**, dar düzende **Inspector → FX Actor**
açılır. G, R ve S taşıma, döndürme ve eş ölçekleme aracını seçer. Ctrl+tık
sayısal giriş, Escape sürüklemeyi iptal, F odak, Ctrl+D aynı noktada kopya,
Delete silme, Ctrl+Z ve Ctrl+Y sahne geçmişidir. **Grid snap** bırakırken XZ
eksenlerinde, taşırken üç eksende çalışır. **Align up to surface** bırakırken
yerel Y yönünü yüzey normaline çevirir. İşaretler ve kutular yalnız Studio'dadır.

`game_design.vfx_actors` içinde `actors` ve `favorites` saklanır. Kaynak
`builtin` veya `project` olur. Prosedürel tekil VFX ve katman grupları desteklenir.
Aktörün konumu eylem konumunu geçersiz kılar. Katman offsetleri yereldir.
Önbellekli klip ve plazma mermisi yalnız önizlenebilir. Etkin aktörler en uzun
katmanın bitişinde başa sarar. Studio düzenlemede geçen süreyi, Playtest ve
Player simülasyon zamanını kullanır. Sahne başına 256 aktör ve geçici efektlerden
ayrı 12 etkin aktör katmanı sınırı vardır. Limit aşılırsa değişiklik reddedilir.
Vulkan raster yolunda dönüşüm kamera ışınlarına uygulanır. Android aynı veriyle
mevcut atlas yolunu kullanır. Atlas hacim detayını ve HDR bloom'u azaltır.

### Betik ve IPC

`rt.game.effects("library", {})` ve `game.effects` işlemi `library` aynı
`items` dizisini döndürür. Her kayıt `id`, `title`, `category`, `subcategory`, `preset`
alanlarını taşır. Tek kayıt için `{"id":"aurora_portal"}` gönder.
Geçersiz alan veya tür `vfx_library_invalid_config`, bilinmeyen kimlik
`vfx_library_unknown_id` döndürür. Katalog sorgusu projeyi değiştirmez.

```python
item = rt.game.effects("library", {"id": "solar_rift"})
action = item["preset"]["actions"][0]
rt.game.effects("preview", {"action": action, "origin": [0, 1, 0]})
```

Studio'da projeye kopyalamak için `status.authored` belgesini al,
boş bir ad altında `item["preset"]` değerini ekle ve tüm belgeyi
`configure` işlemine `effects` olarak gönder. Mevcut taslakları önce uygula.
Player aynı katmanları RTP'den okur. Player'da proje düzenleme kapalıdır.

```python
fx = rt.game.effects
state = fx("actor.create", {"source": "builtin", "preset": "frost_gate",
                            "position": [1, 2, 3], "rotation": [0, 0, 90], "scale": 1.25})
actor = state["selected"]
fx("actor.update", {"id": actor, "enabled": True, "scale": 1.5})
fx("library.favorite", {"source": "builtin", "preset": "frost_gate", "value": True})
```

`actor.list` boş config ile actors, selected ve favorites döndürür.
`actor.samples` o andaki görünür katmanların dünya konumunu, yönelimini,
yarıçapını ve renk/ışık değerlerini bildirir. Studio'da `actor.select`,
`actor.focus`, `actor.duplicate` ve `actor.delete` bir id alır. Seçimi temizlemek
için boş id gönder. XYZ açıları derece, ölçek 0,01–100 aralığındadır.
Geçersiz değerler `vfx_actor_invalid_transform`, eksik referanslar
`vfx_actor_missing_preset`, etkin katman sınırı `vfx_actor_layer_limit` üretir.

### Kabul kontrolü

`python -B scripts/test/test_vfx_actors.py --live` yalnız Studio'daki RoadValley
kopyasında çalışır. Geçici aktörleri kaldırır, dosyaya yazmaz. Sahne geçmişi ve
değişiklik işareti kalabilir. Frost Gate'i sürükle, Z ekseninde 90 derece döndür,
ölçeği değiştir, geri al ve yinele. Kopyayı kaydedip yeniden açınca aktör ve
favoriyi doğrula. Player'da aynı kopyada `actor.list` ve `actor.samples` çağır.

`python -B scripts/test/test_vfx_library.py` veri sınırlarını denetler.
Yeni Studio derlemesinde yalnızca `docs/dev/.captures/f12-copy/RoadValley.rtp`
açıkken `python -B scripts/test/test_vfx_library.py --live` ile IPC kataloğunu
oku. Dar ve geniş yerleşimde, desteklenen UI ölçeklerinde fare ve klavyeyle
ara, kartı oynat, kopyala, boyut eğrisini değiştir ve iptal et.
Ardından aynı adı iki kez kopyala, uygula, kaydet ve projeyi yeniden aç.
Project filtresinde iki kopya ve özgün preset ayrı kalmalı.

## Katmanlı efektler · 18 Aralık 2026

Effects içindeki **Add layered VFX** ateş ve gecikmeli dumanla başlar.
**Convert to layers** var olan tek eylemi ilk katman yapar. Şeridi sürükleyerek
başlangıcı kaydır veya katmanın sayısal gecikme ve süresini düzenle.
Kutucuk oynatmayı açar. Solo yalnız önizlemeye uygulanır. Play baştan oynatır,
Freeze seçili saniyeyi gösterir. Zaman sürgüsüne Ctrl+tıklayarak kesin değer gir.
Stop bütün VFX önizlemelerini durdurur. Undo edit son düzenlemeyi geri alır.
Reset draft panel açılışındaki metne döner. Apply proje taslağını uygular.

### Lifetime curves

Katmanı ve kanalı seçip **Create curve** ile mevcut başlangıç ve bitiş
ayarlarını anahtarlara dönüştür. Özel renk yoksa renk eğrisi maviyle başlar.
Grafiğin boş alanında sürüklemek zamanı değiştirir. Çift tıklama veya
**Add key** o noktadaki değeri ekler. İmleç katman dışındaysa veya mevcut
bir anahtardaysa düğme komşu aralığın ortasını kullanır. Noktayı sürükle
veya **Previous / Next** ile seçip Ctrl+tıklayarak zamanı ve değeri gir.
RGB için renk seçiciyi kullan. İlk ve son anahtarın zamanı sabittir.
**Delete key** ara noktayı siler. **Remove curve** kanalın eski ayarını geri getirir.
**Undo edit** son işlemi geri alır. **Apply** ardından projeyi kaydet.

Betik, IPC ve RTP aynı isteğe bağlı `layers[i].curves` nesnesini kullanır.
Örneğin aşağıdaki nesne portal katmanının `curves` değeridir.

```json
{
  "scale": {"mode":"linear","keys":[[0,0.75],[0.5,2],[1,3]]},
  "emission": {"mode":"smooth","keys":[[0,1],[0.5,4],[1,8]]},
  "bloom": {"mode":"step","keys":[[0,0],[0.5,1],[1,2]]},
  "color": {"mode":"linear","keys":[[0,[1,0,0]],[0.5,[0,1,0]],[1,[0,0,1]]]}
}
```

Her kanalda 2–32 adet `[zaman, değer]` çifti bulunur. Zaman gecikmeden
sonraki ömrün 0–1 arası oranıdır ve kesin artar. İlk zaman 0, son zaman 1
olmalıdır. `linear` doğrusal, `smooth` aralık başına smoothstep geçişi yapar.
`step` sonraki ana kadar soldaki değeri tutar. Tam bitişte efekt kalktığı için
son basamağı görünür kılmak için 1'den önce bir anahtar ekle.
Boş nesne, bilinmeyen kanal veya geçersiz anahtar `vfx_invalid_layer_curve` döndürür.

Boyut temel yarıçapı çarpar. Diğer kanallar mutlak değerlerdir. Bloom 0–2
arasındadır ve HDR geçişinde uygun görünür efektlerin en yüksek değeri kullanılır.
Atlas yolunda bloom uygulanmaz. RGB ve emisyon yalnız portal ve plazmada
desteklenir. Durumda `draw_bloom` ile özel renk varsa 7 bitlik kanal
paketlemesinden önceki `draw_color` okunabilir. Eğrisiz kanallar önceki
ayarlarını korur. Android aynı örnekleyiciyi kullanır.

### Önizleme

Betikte `rt.game.effects` ve IPC'de `game.effects` aynı `preview` işlemini kullanır.
Örnek config aşağıdadır. Presete yalnız `action` nesnesini ekle.

```json
{
  "time_s": 1.5,
  "origin": [0, 1, 0],
  "action": {
    "type": "vfx.spawn",
    "kind": "layers",
    "layers": [
      {"color": [0.3, 0.8, 1], "end_scale": 2, "end_emission": 3,
       "action": {"type": "vfx.spawn", "kind": "portal", "position": "$position",
                  "delay_s": 0.5, "duration_s": 2, "radius": 1, "emission": 1}},
      {"enabled": true, "action": {"type": "vfx.spawn", "kind": "smoke",
                                   "position": "$position", "delay_s": 2}}
    ]
  }
}
```

- 1–12 tekil katman kabul edilir. İç içe grup geçersizdir. Kapalı katmanlar da
  doğrulanır. Hatalı düzenleme veya kapasite aşımı önceki önizlemeyi korur.
  Hata örnekleri `vfx_invalid_layers`, `vfx_invalid_layer_style`,
  `vfx_invalid_layer_preview` ve `vfx_instance_limit`.
- `solo` sıfır tabanlıdır ve kapalı bir katmanı da tek başına gösterir.
  `time_s` verilmezse saat ilerler. Verilirse yalnız o anda görünür katmanlar
  oluşturulur. `status.vfx.active` satırlarında `layer_index`, `frozen`,
  `visible`, `draw_radius`, `draw_emission` bulunur.
- Görsel boyut çarpanı 0,05–4 aralığındadır. Portal ve plazmada RGB kanalları
  0–1, son emisyon 0–8 aralığındadır. Boyut ve emisyon ömür boyunca smoothstep
  ile geçiş yapar. Fizik yarıçapı değişmez. Plazma çarpması kendi görünümüne döner.
  Tekil efektler eski paleti korur. Vulkan 1.1 ve 1.2 aynı yerleşimi kullanır.
  Android cihaz doğrulaması bekliyor.

### Doğrulama ve ölçek hatası

Eski Player'da 18 Aralık GPU hatası geçersiz okuma bildirdi. Adresin eski bir
staging kaydıyla çakışması tek başına kaynağı belirlemiyor. Breadcrumb açıkken
doğrulama katmanlarıyla plazmalı ölçek döngülerinde ve doğrulama katmanları
kapalıyken sakin %75 → %85 → %75 geçişinde hata tekrarlanmadı.

Yeni kodda sunum kopyasının kaynak görüntüsü her karede fence ile izlenir.
Hedef yenilenirken görüntü serbest bırakılmadan ilgili kopyalar beklenir.
Hi-Z aynı piramit boyutunda kalsa bile derinlik bağlantısı yenilenir.
Çevrimdışı `python -B scripts/test/probe_scale_vulkan.py --offline` yalnız
kaynak sıralamasını denetler.

Tek x64 Release artımlı derlemeden sonra yalnız
`docs/dev/.captures/f12-copy/RoadValley.rtp` ile Player'da
`RAYTROPHI_GPU_BREADCRUMBS=1` ve `RT_VK_VALIDATION=1` kullan.
Önce normal ölçek geçişinde gerçek boyut, sunum ve yeni hata kayıtlarını kontrol et.
Ardından dış süreçten `python -B scripts/test/test_vfx_layers.py --live` çalıştır.
Studio kabulünde dar ve geniş panelde, farklı UI ölçeklerinde klavye ve fareyle
seçim, sürükleme, kesin giriş, çoğaltma, sıralama, silme, geri alma, Solo,
Apply ve yeniden yüklemeyi doğrula. Yeni ikililerde bu kontroller bekliyor.

## Plazma çarpması ve canlı salvo · 18 Aralık

Çarpma aynı yuvada 0,92 s sürer. Proje dizinindeki `fx/plasma/gas.rtvfx`
tek bir patlama hacminde ateşten dumana geçer. `fx/plasma/dem.rtvfx`
aynı saatte ayrı nokta çizimiyle 56 tane oynatır. İkisi de 32 karelik,
döngüsüz RTVFX004 kaydıdır. Isı kırılması 0,85, genişleyen halka 0,22 s.
Isı geçişindeki parlak kenar diğer ısı kırılmalı patlamalarda da görünür.
Düşük kalitede halka kapalıdır. Isı geçişi cache pipeline gerektirir.

Test kopyasında `python -B scripts/test/bake_plasma_gas.py` ve
`python -B scripts/test/bake_plasma_dem.py` ile yeniden üretilebilir.
Çevrimdışı CPU gaz çözümü adveksiyon, kaldırma kuvveti, basınç izdüşümü
ve soğuma içerir. DEM çözümü tane temaslarını ve yatay zemini kullanır.
Bu klipler Studio GPU çözücüsünden alınmadı. Kayıtlı taneler duvar normaline
dönmez ve sahneyle tekrar çarpışmaz. Mermi Jolt dünyasını her adımda tarar.
Eksik veya uyumsuz kayıtta gaz için prosedürel patlama, DEM için mevcut
kıvılcımlar kalır. Android proje klibi açmadığında da bu yol kullanılır.

Oyun sırasında aynı adımda 1–12 atış için her eylem açık bir dünya konumu
ve hız içermelidir. İki arayüz aynı doğrulamadan geçer.

```python
shot = dict(type="vfx.spawn", kind="plasma", position=[0., 2., 0.],
            velocity=[0., -3., -4.], quality="high")
rt.game.effects("launch", {"actions": [shot]})
client.call("game.effects", operation="launch", config={"actions": [shot]})
```

Geçersiz liste veya tür `vfx_invalid_volley`, kapalı Studio Playtest
`vfx_live_session_required`, dolu havuz `vfx_instance_limit` döndürür.
Eylem ve çarpışma dünyası hataları korunur. Hata halinde salvo eklenmez.
`status.vfx.active` satırlarında `gas_issue`, `dem_issue`, `dem_crc32`
ve çarpmada `asset_crc32` bulunur. GPU çizimini ayrıca `assets.draws`
ve `heat_draws` üzerinden kontrol edin.

### Yeni Player derlemesinin kabulü

1. x64 Release Player'ı `--project docs/dev/.captures/f12-copy/RoadValley.rtp --width 1920 --height 1080 --continuous --pacing 0 --no-hud` ile açın.
2. `python -B scripts/test/test_vfx_plasma.py --live` ile isabet ve ıskayı sınayın.
3. `python -B scripts/test/stress_plasma.py --live` ile yağmur, kar ve çözülme
   boyunca her aşamada dört eşleştirilmiş çift alın. Kamera sabit kalmalı.
   Sıfır ve sekiz atışın sırası değişir. 0,52 s pencere sekiz isabetin
   çiziminden sonra başlar. İlk yükleme ve ilk çarpma karesi bu süreye dahil
   değildir. CPU/GPU ortalama ve p95 değerleri ile ham sayaçlar test kopyasının
   `stress_plasma_*.json` dosyasına gider. NPC hareketi, klip değişimi, tam
   simülasyon, rüzgâr ve sahne örnek sayısı ayrıca sınanır. Ses uyarısı
   hareketi teşvik eder. Tüm NPC'lerin hareket etmesi garanti edilmez.
   Yağış türü otomatik form, sıcaklık ve zemin çıktısından izlenir.
   Ayrı bir yağış parçacığı sayacı ölçülmez.

## Önceki plazma Player ölçümü · DEM ve gaz eklenmeden önce

RoadValley test kopyası, RTX 3060, 1920×1080, ölçek 1, sahne auto, efekt high.
`python -B scripts/test/test_vfx_plasma.py --live` isabet, ıska, temizleme ve
girdi kontrollerini geçti. `python -B scripts/test/bench_plasma.py` sabit kamerada
sekiz turda sırayı değiştirir. Ek GPU süresi aynı turdaki efektsiz pencereye
göre ortalama kare sürelerinin farkının medyanıdır. Uçuş 0,78 s, patlama
0,55 s örneklenir. `--onset` ile dört ayrı turda ilk teması kapsayan 0,65 s
örneklenir. Bu sütun tek bir karenin azami süresini vermez.

| Atış | Uçuş ek GPU ms | Temas ek GPU ms | Patlama ek GPU ms | Patlama toplam GPU ms | Patlama GPU p95 ms | Player döngü Hz |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | — | — | 10,31 | 11,34 | 89,9 |
| 1 | 0,08 | 0,36 | 0,36 | 10,55 | 11,42 | 88,6 |
| 4 | 0,36 | 0,82 | 0,84 | 11,03 | 11,82 | 87,0 |
| 8 | 0,45 | 1,30 | 1,54 | 11,89 | 12,65 | 82,7 |

Sekiz patlamada 6 ışık, 320 parçacık, 144 kor ve 4 Bloom seviyesi görüldü.
CPU kayıt farkı tutarlı artmadı. Önizleme ilk küre taramasını ölçümden önce
yapar. Canlı kuralın her adımda sorgu maliyeti ve hareketli hedefler kapsam dışı.
Yerel kayıtlar `.captures/f12-copy/plasma_1797594178773152200.json` ve
`.captures/f12-copy/plasma_1797594268903434100.json`.

## RoadValley ışık ölçümü ve plazma prototipi · 18 Aralık

RTX 3060, 1920×1080, ölçek 1, otomatik sahne kalitesi, oyun açık.
`scripts/test/bench_portal_light.py` altı çiftte sırayı değiştirir. Kamera,
yüksek portal profili, 1,4 m yarıçap ve Bloom 0,45 sabit. Her pencerede
1,65 s bekleme ve 1,35 s ölçüm var. Sadece yüzey ışığı 0 ile 0,55 arasında
değişir. Eşleştirilmiş ortalama GPU farkının medyanı +0,063 ms
(−0,543…+0,637 ms), p95 farkının medyanı +0,072 ms. CPU kayıt farkı
+0,118 ms (−1,61…+1,58 ms). Bu dağılım kesin bir sabit maliyet vermez.
Işık açık pencerelerde toplam GPU ortalamalarının medyanı 11,44 ms,
Player döngü hızı medyanı 81,2 Hz. Ham kayıt yerel
`.captures/f12-copy/light_ab_1797593055155890700.json` dosyasında.
Örnek karede 36.247 örnek, 10.521.433 görünür üçgen, 513 çizim ve GPU
rüzgârı vardı. 13 NPC bekleme klibindeydi. Eşzamanlı yağış ve çatışma
yükü doğrulanmadı.

Studio VFX eyleminde `plasma` seç. Hız dünya koordinatlarında m/s,
her bileşen ±100, hız büyüklüğü en az 0,001 m/s. İlk temas yarıçapı
`radius`, patlama yarıçapı `impact_radius` (0,1–8 m).

```python
action = dict(type="vfx.spawn", kind="plasma", position=[0., 1.5, 0.],
              velocity=[2., -2.5, -5.], radius=.24, impact_radius=1.25,
              duration_s=2., emission=1., bloom=.4, light_gain=.85)
rt.game.effects("preview", {"action": action})
# Aynı çağrı harici IPC istemcisinde
client.call("game.effects", operation="preview", config={"action": action})
```

Oyun kuralında Jolt her adımda küre tarar. Önizleme başlangıçta tek
tarama yapar. Studio fizik dünyası yoksa merkez ışınıyla yaklaşık temas
hesaplar. Geçersiz girdiler `vfx_invalid_velocity`, `vfx_invalid_impact_radius`,
kullanılabilir sorgu olmaması `vfx_collision_world_unavailable` döndürür.
`status.active` içinde `collision_query`, `phase` (flight/impact), isabette
`flight_s` ve `impact_normal` yer alır. Aynı yuva 0,92 s patlamaya dönüşür.
Iska süresi dolunca temizlenir. Hasar, itki ve canlı gaz bağlantısı yok.

`python -B scripts/test/test_vfx_plasma.py` bağımsız GPU kontrolüdür.
Derleme sonrası Player test kopyasında açık araziye bakarken aynı komuta
`--live` ekle. Önizleme isabeti, ıska, temizleme ve hata dönüşlerini sınar.
Hareketli hedef için ayrıca canlı oyun kuralını çalıştır.

## Portal ve HDR Bloom · 18 Aralık 2026

VFX eyleminde `portal` seçip Preview ile izle. Stop preview ile durdur.
Merkez iki halka arasındadır. Zemin halkası merkezden 0,68 yarıçap aşağıdadır.
Yüksek profilde beş katman ve 18 iz, düşükte iki katman ve altı iz çizilir.
Üst girdap prosedürel bir gaz görünümüdür. Gerçek gaz çözücüsü çalışmaz.
[Azure Helix](https://github.com/HarukiExplorer/tsubunova/blob/main/examples/AzureHelix.tsubunova.json)
örneğindeki gecikmeli ters akış, izler ve parıltıların zamanlaması tasarıma
esin verdi. Kod ve varlık aktarılmadı.

Betik ve IPC aynı `game.effects` servisini kullanır.

Portalın `Surface light` değeri `light_gain` alanıdır. Varsayılan 0,55,
aralık 0–4, geçersiz değer `vfx_invalid_range`. Sıfır kazanç veya sıfır
yayım ışık çizimini atlar. Halka, çekirdek ve girdap aynı geçişte görünür
yüzeylere mavi ışık ekler. Derinlikten hesaplanan yüzey yönü kullanılır.
Işık kaynağına gölge ışını atılmadığından ince duvarlarda sızma olabilir.
Bloom ayrı ayarlanır. Işık bütçesi PC'de altı, Android'de iki efektle paylaşılır.

Bağımsız GPU kontrolü için `python -B scripts/test/test_vfx_portal.py check-light`.
Artımlı derleme sonrası sabit kameralı Player test kopyasında iki komutu çalıştır.
Her raporda aynı Bloom değerine sahip pencereleri karşılaştır.

```powershell
python -B scripts/test/test_vfx_portal.py measure --radius 1.28 --bloom .45 --light-gain 0
python -B scripts/test/test_vfx_portal.py measure --radius 1.28 --bloom .45 --light-gain .55
```

```python
action = dict(type="vfx.spawn", kind="portal", position=[0, 1.4, 0],
              radius=2, duration_s=4, seed=17, emission=1, bloom=.35, quality="high")
rt.game.effects("preview", {"action": action})
# Harici süreçte eşdeğer işlem
client.call("game.effects", operation="preview", config={"action": action})
```

Yalnız portal için `emission` 0–8, varsayılan 1. Geçersiz materyal
`vfx_invalid_material` döndürür. Tüm türler için `bloom` 0–2, portalda 0,35,
diğerlerinde 0. Aralık dışı değer `vfx_invalid_bloom` döndürür.
Ekrana izdüşen efektlerin en yüksek Bloom değeri tüm HDR sahneye uygulanır.
Ton eşleme ve arayüzden önce doğrusal parlaklık eşiği 1, yumuşama genişliği
0,5 kullanılır. Düşük profilde iki, yüksek profilde dört seviye çalışır.
Otomatik seçim çizim yüküne bağlıdır. `status.vfx.bloom_levels` son çizimi
gösterir. Sıfırda hesaplama yapılmaz. İlk kullanımdan sonra ara bellek hedef
yenilenene kadar kalır. Android ve LDR yalnız yerel parıltı kullanır.
PC kaynak oluşturma hatası `vfx_bloom_unavailable` ile bildirilir.

### Tek x64 Release artımlı derleme sonrası

Studio ve Player için yalnız `docs/dev/.captures/f12-copy/RoadValley.rtp`
kopyasını kullan. Açık Player'da `python -B scripts/test/test_vfx_portal.py show`
kameranın 3 m önünde 12 saniye gösterir. Studio için `--studio` ekle.
Malzeme görünümünde karanlık bir alana bak. Preview, Stop preview, Reset,
tür geçişi, dar ve geniş panel, UI ölçekleri, klavye ve fareyi kontrol et.
Efekt sırasında pencere boyutunu değiştir, birden fazla GPU karesiyle
doğrulama katmanlarını, kenarlarda titreşimi ve derinlik geçişini kontrol et.
Player'da sabit pozlama ve kamerayla her profil için ayrı ölç.

```powershell
python -B scripts/test/test_vfx_portal.py measure --quality high
python -B scripts/test/test_vfx_portal.py measure --quality low
```

### Ayrı çözücü kayıtları

`matter_arm` artık `lane="mpm"` ile yalnız `format="points"` kabul eder.
Son GPU adveksiyon adımında bütün parçacıkların sahibi Mpm olmalıdır.
Karışık ya da yanlış sahip `vfx_matter_requires_single_matching_gpu_lane`,
tamamlanmamış GPU adımı `vfx_matter_no_completed_gpu_step` döndürür.
CPU adımına düşen kayıt geçerli sayılmaz. MPM ve Fluid aynı nokta
çizicisini ve RTVFX005 tür 8 (`liquid`) biçimini paylaşır. Kaynak sahipliği
`recipe.lane` içinde sırasıyla `mpm` ve `liquid` olarak saklanır.
DEM tür 9 olarak kalır. Her kayıtta 600 × 100.000 nokta ve CRC doğrulanır.

Duraklatılmış Studio kopyasında boş simülasyonla her yolu ayrı kaydet.
Var olan dosyalar yeniden yazılmaz. Player ölçümünde her yol için temiz oturum
kullan. Aşağıdaki örnekte `fluid` yerine sırayla `dem`, `fluid`, `mpm` kullan.

```powershell
python -B scripts/test/bench_vfx_solver_paths.py capture --lane fluid
python -B scripts/test/bench_vfx_solver_paths.py verify --lane fluid
python -B scripts/test/bench_vfx_solver_paths.py player --lane fluid
```

Player her yol için 10 örnek, 12 kare aralık, altı çift ve 111 sıcak örnek
hedefler. En son `test_vfx_portal.py measure --kind fire` ve
`test_vfx_portal.py measure --kind smoke` ile gaz ve Bloom katkılarını ayır.

### RoadValley Player ölçümü · 18 Aralık 2026

RTX 3060, 1920×1080, sürekli çizim, pacing 0, HUD kapalı, oyun duraklatılmış.
Portal 3 m uzakta, yarıçap 1,28 m, high, Bloom 0,45. İki simetrik pencere
ortalamasında GPU sahne 10,122 ms, portal 10,665 ms, Bloom dahil 10,739 ms.
Ek CPU Record 0,069 ms. Bloom farkı 0,073 ms pencere dalgalanmasından küçük.
Gösterim 45 s, ölçüm 12 s ömürlü önizlemenin orta bölümüdür.
Yerel rapor `portal_high_1797590298444505300.json`.

Gaz çizimini `python -B scripts/test/test_vfx_portal.py gas-batch --radius 1.28`
ile ölç. Aynı kamera, ayrı temiz Player oturumları, dörder örtüşen prosedürel
hacim, Bloom, ışık ve parçacıklar kapalı. Her sürüm için iki oturumda 12 tur.
Her turda efektli pencerenin ortalama GPU süresinden boş sahneyi çıkar.
Tabloda farkların medyanı, son sütunda pencere p95 farklarının medyanı var.

| Dört hacim | Önce | Sonra | Azalma | p95 farkı önce → sonra |
|---|---:|---:|---:|---:|
| Ateş | 2,307 ms | 1,829 ms | %20,7 | 2,356 → 1,854 ms |
| Duman | 2,261 ms | 1,798 ms | %20,5 | 2,307 → 1,817 ms |

Önceki shader 7b204d15b30a, yeni shader 245be86ea71d. Kısa ışınlarda
24 ve üzeri örnek bütçesi yol uzunluğuna göre en fazla yarıya düşer.
`peak_steps` üst sınırı bildirir. Kenarlarda küçük görüntü farkları olabilir.
Düşük profil, BC7 oynatma ve fizik çözücüsü değişmedi. Yerel `gas_batch_*.json`
raporlarında 7439030c6086 denenen ve geri alınan ikili okuma sürümüdür.

10 × 100K kayıt oynatımında aynı sabit kamerayla altı çift CPU/GPU ek süreleri
DEM 1,892/2,933 ms, Fluid 1,786/2,342 ms ve MPM 1,712/2,382 ms.
Üç kayıtta da 111 sıcak örnekte bekleme sıfır. Oynanış açık ayrı DEM
koşusunda 7/111 bekleme, p95 8,169 ms ölçüldü. Önceki günün farklı
koşullarıyla doğrudan hızlanma sonucu çıkarılmamalı.

## RTVFX005

18 Aralık 2026 · Studio ve Player x64 Release ile DEM kayıt ve oynatma doğrulandı.
Eski RTVFX004 klipler ve RTVFX003 gaz kütüphanesi korunur. Yeni yazıcı
DEM ve sıvı noktalarını destekler. RTP yalnız `fx/…rtvfx` yolunu tutar.
Paketleme betiği `game_design` içindeki `cache_asset` yollarını toplar.
Android'de dosya önizlemesi `vfx_asset_mobile_fallback` döndürür.
Oyun mevcut basitleştirilmiş toz efektini kullanır.

### Kayıt

Studio'da `rt.game.effects(operation, config)` ve harici IPC
`game.effects` aynı C++ servisini kullanır. Tek kayıt açık olabilir.
Python testleri komutları sıralar. Kare verisi IPC'ye dönmez.
GPU geri okuması, sıkıştırma ve disk yazımı hâlâ eşzamanlıdır.

1. Her kare için aşağıdaki F14 `matter_arm` çağrısını `format="points"`
   ile yap ve bir kez aynı dt ile `fluid.step` çalıştır.
2. İlk tamamlanmış bileti `stream_begin` ile ver.
   Örnek ayarlar `{"ticket":1,"frames":240,"loop":true,"cache_asset":"fx/dem/sand.rtvfx"}`.
   Gerçek bilet numarasını kullan. İlk kare de yazılır. Sonraki karelerde
   `stream_append` için yeni `ticket` ve ilk yanıttaki `recording` gerekir.
   Alan, simülasyon nesnesi ve kayıt ayarları sabit kalır.
3. Yanıtta `count`, `dispatch_readback_ms`, `written`, `frames`, `recording`,
   `cache_asset` ve `file_bytes` bulunur. `stream_status` boş nesneyle
   etkin kaydı bulur. Boşta `recording=0` döner.
4. `stream_finish` veya `stream_cancel` için yalnız `recording` gönder.
   Eksik kayıt `vfx_stream_incomplete` döndürür ve tamamlanabilir.
   İptal geçici dosyayı kaldırır. Tüketilmemiş bilet için ayrıca
   `matter_cancel` çağır. Proje değişimi kaydı düşürür. Başarılı bitiş
   aynı diskte hard link desteği gerektirir (ör. NTFS). Var olan hedef
   değiştirilmez. Yayın hatasında `vfx_stream_publish` veya
   `vfx_stream_exists` alınır. Proje otomatik kaydedilmez.

### Projeye özgü dosyalar

Kayıtları RTP'nin yanındaki `fx/dem/` ve `fx/liquid/` dizinlerine koy.
Yeni Studio derlemesinde `stream_begin` için açık yol yerine
`{"ticket":1,"frames":240,"loop":true,"clip_name":"sand_100k"}` kullanılabilir.
Servis alan türünden dizini seçip `.rtvfx` ekler. Dönen `cache_asset`
yolunu aksiyona yaz. İsim 1–96 ASCII harf, rakam, alt çizgi veya tire içerir.
Aygıt isimleri ve yol bileşenleri `vfx_stream_clip_name` hatası verir.
Eski açık yollar çalışır. İki alanı birlikte gönderme.

PC paketinin `assets/vfx/` klasörüne yalnız ortak `transient_vfx.rtvfx` (002) ve
`transient_vfx_library.rtvfx` (003) Player paketine alınır. Projenin
004/005 klipleri `game_design` içindeki göreli bağlantılarla taşınır.
Geliştirmede ortak kaynak `RayTrophiStudio/assets/vfx/`, Player çalışma
dizini `x64/Release/assets/vfx/`. İki dosya da yoksa eski `shaders/` dizini
denenir. Yeni Player'ı yeni shader'larla birlikte dağıtın. Android bu iki
PC dosyasını paketlemez. RoadValley için projeye özel klip dizinleri
`fx/gas/`, `fx/dem/`, `fx/liquid/` ve `fx/explosion/`. Eski göreli yollar
geçerlidir. Test kopyasındaki kayıtlar üretim projesine eklenmez.
Harici [proje arşivi](RTP_ARCHIVE.md) aynı bağlantıları izler.
Boş ve duraklatılmış test kopyasında yeni Studio ile isim ve yol
kontrolü için `python -B scripts/test/bench_vfx_instances.py test-name 240`
iki karelik geçici kayıt yapar. İstenen ad ve yolun döndüğünü,
geçersiz adların reddedildiğini ve dosya içeriğini kontrol eder.

### Dosya ve oynatma

Little-endian 32 bayt başlık `<8sIIIIHHI>` sırasıyla RTVFX005, kenar,
kare sayısı, CRC32, tür (8 sıvı, 9 DEM), biçim 2, döngü ve JSON uzunluğu.
JSON en fazla 16 KiB, `kind`, `duration_s`, `recipe` ve `codec="blosc-lz4"`
içerir. 2–36.000 kare ve en çok 600 saniye desteklenir. Ardından her
kare için 24 bayt `<QIIII>` mutlak ofset, paket boyutu, ham CRC32, etkin
nokta sayısı ve paket CRC32 gelir. Başlık CRC alanı sıfırlanarak başlık,
JSON ve dizin birlikte doğrulanır. Bloklar bitişiktir. Blosc LZ4 seviye 1
ve 16 bayt shuffle, F14 RGBA16F verisini bit düzeyinde korur.

`asset_info` yalnız başlık ve dizini denetler. Bloklar okunurken iki CRC,
sonlu sayılar, pozitif yarıçaplar ve sıfır dolgu denetlenir. Hatalı kare
çizilmez. Görünür örnekler klip ve mantıksal kareye göre gruplanır.
Her örneğin yaşı, kesirli ilerlemesi ve uzaklığa göre çizim sırası korunur.
Aynı kareyi isteyenler katmanı paylaşır. Dört katman yetmezse havuz
izin verdiğinde 16 katmana geçilir. Mevcut bir görüntüyü büyütmeden önce
bekleyen gönderimler tamamlanır. Geçiş karesinde bekleme olabilir.

Klip başına bir veya dört iş parçacığı kullanılır. Dosya konumlandırma ve
okuma aynı kilidi paylaşır. Blosc açma, iki CRC32 ve nokta doğrulaması
paralel yürür. Öncelik istenen karelerdedir. Boş kapasite sonraki kareleri
döngü sınırını gözeterek hazırlar. Atlama eski tahminleri geçersiz kılar.
Aktarımda ilk hazır olan gerekli kare seçilir. Büyük havuzda önce her
örneğin bir sonraki karesi, ardından ikinci karesi planlanır. Boşalan her
CPU tamponu yeni iş alabilir. En fazla 20 açılmış kare saklanır. Gerekli
kare beklenir. Zaman yavaşlatılmaz ve önceki kare gösterilmez.

192 MiB sınırı dizi görüntüsünü, aktarım belleklerini, CPU karelerini,
işçi tamponlarını ve dizini kapsar. 448 kenar, 16 katman ve iki eşlenmiş
aktarım bölgesi için hizalama ve dizin öncesi yaklaşık 113,31 MiB gerekir.
Sürücü ve komut kopyaları ek bellek kullanabilir. Her bölge yalnız kendi
komut tamponu tamamlanıp yeniden alınınca yazılabilir. Boş bölge veya uygun
bellek yoksa 64 KiB komut güncellemelerine dönülür. Havuz sıkıştığında
küçük diziyle aktarım ve çizim sırayla yapılabilir. Android geri dönüşü korunur.

### DEM temas gölgesi

PC'deki RTVFX004 ve RTVFX005 DEM klipleri mevcut nokta çiziminden hemen
önce görünür sahne derinliği üzerinde kısa bir gölge çizer. Yeni derinlik
öngeçişi veya gölge haritası gerekmez. Bu yaklaşım uzun gölgeleri, ekran
dışı yüzeyleri veya tanelerin birbirini gölgelemesini kapsamaz. Noktaların
tamamı çizilir. Yalnız gölge için düşük, otomatik ve yüksek kalitede klip
başına en çok 2048, 4096 ve 8192 örnek seçilir. Etki sekiz tane yarıçapında biter.

`vfx.spawn` için betik ve IPC aynı doğrulamayı kullanır. DEM'de
`light_direction` verilmezse `status.vfx.active[].automatic_light` doğru olur.
Bu durumda çizici her küme için görünür nokta, spot ve alan ışıklarını renk,
şiddet, uzaklık, menzil ve etki kutusuna göre sıralar. Düşük ve otomatik
kalitede bir, yüksek kalitede iki yerel ışık seçilir. Gölge örnek bütçesi
ışıklar arasında paylaşılır. `cast_shadows=false` aydınlatmayı korur.
Yerel kaynak bulunamazsa yönlü ışık, ardından ufkun üstündeki Nishita
güneşi denenir. Kaynak yoksa yalnız hafif temas kararması uygulanır.

Tane aydınlatması ve gölge aynı ışık yönünü ve spot konisini kullanır.
Alan ışığının boyutu gölgeyi yumuşatır. Enerji, menzil ve kutu testi
küme merkezinde hesaplanır. Duvar geçirgenliği sınanmaz. Komşu odalara
ışık sızmasını sınırlamak için ışığın etki kutusunu odaya göre ayarlayın.
Durumdaki `light_direction` otomatik modda seçilen lambayı bildirmez.
Yönü sabitlemek için `"sun"` veya sıfır olmayan üç bileşenli bir vektör
verilebilir. Geçersiz giriş `vfx_invalid_light_direction` döndürür.

RTX 3060 üzerinde 1024² çevrimdışı Vulkan denemesinde 100 bin tanelik
tek klipte yerel ışıklı tane çizimi 0,263 ms, 3125 gölge örneği ayrı olarak
0,085 ms medyan GPU süresi aldı. Sabit derinlik düzleminde elle paketlenen
ışıklarla RGB, iki ışık, spot konisi, alan yumuşaklığı, yön, kapalı gölge ve
24 piksel karşılaştırması geçti. Yeni Player'da otomatik seçim, hareketli
lamba, etki kutusu sınırı ve bir milyon tanenin toplam süresi doğrulanmalı.

### Sabit aralıklı oynatma

RoadValley test kopyasında RTX 3060, 1920×1080, sürekli çizim, pacing 0,
HUD kapalı. Kamera sabitlendikten sonra harici süreçte çalıştır.

```powershell
python -B scripts/test/bench_vfx_instances.py player 600 --counts 10 --pairs 6 --stagger-frames 12
```

18 Aralık, optimizasyon öncesi Player, 10 × 100.000 DEM. Altı çiftte
medyan ek süre CPU +110,685 ms, GPU +20,620 ms. Hedef 200 ms, ölçülen
komşu yaş farkları 193,25–214,81 ms. Altı pencere sonunda da 10 ayrı
mantıksal kare doğrulandı. Yerel rapor `instances_600_1797584760851546500.json`.
Yeni x64 Release Player ile aynı kamera, klip ve ayarlarda altı çift
tekrarlandı. Yaş farkları 192,01–215,84 ms. Her açık pencerenin sonunda
10 farklı kare, 10 çizim ve tek klip doğrulandı. `--align` kullanılmadı.
Yerel rapor `instances_600_1797585407683341100.json`.

| Ölçüt | Önce | Sonra |
|---|---:|---:|
| CPU Record ek süre, çift farklarının medyanı | 110,685 ms | 7,046 ms |
| GPU ek süre, çift farklarının medyanı | 20,620 ms | 2,705 ms |
| Efekt açık CPU Record, pencere ortalamalarının ortalaması | 113,585 ms | 9,249 ms |
| Efekt açık GPU, pencere ortalamalarının ortalaması | 31,350 ms | 12,726 ms |
| Klip havuzu | 13,14 MiB | 110,70 MiB |

Altı son örnekte dört işçi ve 16 katmanla 7–9 kare tüketim anında hazırdı.
Ayrı bir sıcak tekrarın 10 çizimli ilk 10 IPC örneğinde CPU Record medyanı
8,35 ms, kalan 111 örnekte 8,68 ms oldu. Son grubun medyan işçi beklemesi
2,97 ms. Bu deneme ilk cihaz açılışını kapsamaz. Yerel kayıt
`record_probe_1797585487964729600.json`.

Yeni test, sabit aralıklı uzun turdan sonra 111 ayrı IPC örneğini
`warm_probe` alanına yazar. Kesintisiz ölçüm pencerelerinin dışında CPU Record,
bekleme, hazır kare ve aktarım sayısının medyanını ve p95 değerini verir.
18 Aralık, iki kare ön okumalı x64 Release Player, RTX 3060, 1920 × 1080.
Aynı kamera, klip ve ayarlarda altı çiftin açık pencere sonlarında 10 ayrı
kare vardı. Komşu yaş farkı 194,24–213,43 ms. Yerel rapor
`instances_600_1797587085594435100.json`.

| Ölçüt | Önceki derleme | İki kare ön okuma |
|---|---:|---:|
| Sıcak işçi beklemesi, medyan / p95 | 2,973 / 4,172 ms | 0 / 0 ms |
| Sıcak CPU Record medyanı | 8,681 ms | 5,379 ms |
| Ek CPU Record, altı çift farkının medyanı | 7,046 ms | 2,235 ms |
| Ek GPU, altı çift farkının medyanı | 2,705 ms | 2,566 ms |
| Efekt açık toplam GPU, pencere ortalamalarının ortalaması | 12,726 ms | 13,843 ms |
| Klip havuzu | 110,70 MiB | 116,83 MiB |

111 sıcak örneğin hepsinde 10 kare hazırdı, 10 aktarım yapıldı ve çizim
işçileri beklemedi. Okuma ve açma arka planda sürüyor. Efekt kapalı GPU
ortalaması da 9,925 ms'den 11,297 ms'ye çıktı. Ek GPU farkı tek başına
kare hızında artış göstermiyor.

Ayrı RoadValley kopyasında 81 sabit taneyle otomatik nokta, spot ve alan
ışıkları tane rengini değiştirdi. Gölge kapalı ve açık görüntülerden
parçacıksız kontrol farkı çıkarıldı. Aynı zemin şeridinde iki tekrarda
ortalama kanal kararması sırasıyla 7,99, 5,15 ve 7,26 oldu (0–255).
Nokta ışığında gölge anahtarı tane rengini değiştirmedi. Yüksek kalitede
ikinci ışığın katkısı ve kısa menzilde ilk ışığın elenmesi gözlendi.
`assets/vfx` kütüphanesi üç BC7 varyantıyla açıldı. Ateş ve duman
ayrı ayrı birer önbellek çizimi verdi.

Betik ve IPC'de `game.effects` durumunun `vfx.assets.stream` alanı son
çizimin anlık değerlerini verir. `requests` örnek, `unique` farklı klip/kare,
`hits` başlangıçta yerleşik kare, `uploads` yeni aktarım ve `ready` tüketim
anında hazır iş sayısıdır. `layers` ve `workers` kullanılan kapasiteyi,
`upload_bytes` tüm aktarımı, `mapped_bytes` eşlenmiş kısmını verir.
`wait_ms` çizimin işçileri beklediği süreyi gösterir. `read_ms` dosya
kilidi dahil okumayı, `decode_ms` açma ve doğrulamayı kapsar. Son ikisi
tüketilen işlerin toplamıdır ve ön okumayla önceki çizimde başlayabilir.
Süreler paralel olduğundan bunları kare süresine eklemeyin.

### Kabul testleri

`python -B scripts/test/test_rtvfx005.py` rastgele erişimi ve bozuk dosyaları
sınar. `--check DOSYA` tüm blokları doğrular. `--gpu` yerel F14 kayıtları
ve Vulkan Python bağlayıcısıyla dört fazı karşılaştırır.
Sekiz gerçek kareden üretilen referans dosyaların sonuçları aşağıdadır.

| DEM | Ham bayt | RTVFX005 bayt | Vulkan piksel eşleşmesi |
|---:|---:|---:|---:|
| 10.000 | 1.327.104 | 442.141 | 4/4 |
| 50.000 | 6.553.600 | 2.064.079 | 4/4 |
| 100.000 | 12.845.056 | 4.093.859 | 4/4 |

Yeni Release sonrasında boş ve duraklatılmış RoadValley test kopyasında
ilk iki komutu, aynı kopyayı açmış Player'da son iki komutu çalıştır.
8 yerine 40 ve 240 ile tekrarla. Mevcut dosyalar yeniden kullanılır.

```powershell
python -B scripts/test/bench_vfx_player.py capture-gpu --stream-frames 8
python -B scripts/test/bench_vfx_player.py verify --stream-frames 8
python -B scripts/test/bench_vfx_player.py player --stream-frames 8
python -B scripts/test/bench_vfx_player.py player --stream-frames 8 --paired
```

### RoadValley · RTVFX005 native DEM sonuçları

Studio 10.000, 50.000 ve 100.000 parçacıkla 8 ve 40 karelik altı klip
kaydetti. 144 karenin her birinde sayı, etkin yarıçaplar, sonlu değerler,
sıfır dolgu ve iki CRC doğrulandı. Eksik kayıt reddedildi, iptal sonrası
geçici dosya, alan ve kaynak kalmadı. Studio normal kapandı. Proje kaydedilmedi.

Player RTX 3060 üzerinde 1920×1080 sürekli raster, ölçek 1, material,
auto kalite, sahne ışığı, HUD ve kare sınırı kapalı çalıştı. Kamera konumu
(2,690, 4,841, 121,999), FOV 73°. Tek klip 5 m önde, yarı boyut 2 m.
Canlı çözücü kullanılmadı. Kamera hareketi saptanan denemeler dışlandı.
40 karelik döngüler için 12 çiftin yarısında önce açık, yarısında önce kapalı
ölçüldü. Her pencerede 0,2 s ısınma ve 0,7 s sorgusuz ölçüm yapıldı.
Toplam 4.625 GPU zaman damgalı kare alındı. Süreler ms/kare.
Oklar pencere ortalamalarının ortalamasını, farklar eşleştirilmiş pencere
farklarının medyanını gösterir. CPU render çağrısını, GPU Vulkan zaman
damgaları arasını ölçer. Arka plan çözücü iş parçacığının toplam CPU
tüketimi ve sunum süresi bu ölçüme dahil değildir.

| Nokta | CPU kapalı → açık | GPU kapalı → açık | CPU farkı | GPU farkı |
|---:|---:|---:|---:|---:|
| 10.000 | 1,920 → 1,995 | 10,182 → 10,201 | +0,056 | +0,040 |
| 50.000 | 1,932 → 2,117 | 10,221 → 10,337 | +0,152 | +0,171 |
| 100.000 | 1,923 → 2,165 | 10,179 → 10,495 | +0,243 | +0,313 |

100K'da her iki fark da 12/12 çiftte pozitifti. 10K'da CPU için 8/12,
GPU için 9/12 pozitif çift görüldü. Küçük farklarda sahne dalgalanması etkili.

| Nokta | 40 kare ham / dosya MiB | CPU bütçesi MiB | Ek GPU tahsisi MiB | Havuz MiB | İlk çizim ms |
|---:|---:|---:|---:|---:|---:|
| 10.000 | 6,33 / 2,41 | 0,48 | 1,28 | 1,76 | 21,71 |
| 50.000 | 31,25 / 11,58 | 2,34 | 4,53 | 6,88 | 44,57 |
| 100.000 | 61,25 / 23,72 | 4,59 | 8,53 | 13,13 | 40,70 |

GPU farkı klipsiz VFX tahsisine (41.730.048 bayt) göredir. CPU bütçesi
havuzdan GPU tahsisi çıkarılarak hesaplandı. İşlem RAM ölçümü değildir.
Sıcak önbellekte kapalı ve açık VFX GPU medyanları sırasıyla aynı
41,08 / 44,33 / 48,33 MiB değerlerinde kaldı. Çizim sayısı 0 → 1 oldu.
8 kareden 40'a çıkınca GPU tahsisi değişmedi, havuza yalnız 768 bayt
dizin eklendi. İlk çizim gözlemi önceki doğrulama sonrası IPC ve durum
sorgusunu da kapsar. Soğuk disk gecikmesini göstermez.

Aynı kamera hedefinde (2,9380, 4,8662, 121,0310) ayrı bir 40 karelik
klip turunda koşul başına 120 tek kare örneğinden medyan ve üç saniyelik
ayrı ölçümden p95 alındı. Aşağıdaki değerler ms, kapalı → açık.

| Nokta | CPU medyan | CPU p95 | GPU medyan | GPU p95 |
|---:|---:|---:|---:|---:|
| 10.000 | 1,980 → 2,031 | 2,080 → 2,301 | 9,954 → 9,984 | 10,954 → 10,988 |
| 50.000 | 2,003 → 2,131 | 2,121 → 2,251 | 9,949 → 10,135 | 10,948 → 11,171 |
| 100.000 | 2,001 → 2,315 | 2,094 → 2,993 | 9,955 → 10,305 | 10,962 → 11,352 |

### RoadValley · 100 bin parçacıklı uzun klipler

18 Aralık 2026 · Studio ve Player x64 Release, RTX 3060. DEM alanı
4 × 4 × 4 m, 2 cm taneler, 448 kenar, 60 Hz. Kopyanın `fx/dem/`
dizininde iki kayıt oluşturuldu. 840 karenin tamamında 100.000 pozitif
yarıçap, sonlu değerler, boş kuyruk, paket ve ham CRC doğrulandı.
Geçici nesneler kaldırıldı. Studio kapatıldıktan sonra Player çalıştırıldı.

| Kare | Süre | Ham MiB | Dosya MiB | Kazanç | CRC32 | VFX havuzu, bayt |
|---:|---:|---:|---:|---:|---:|---:|
| 240 | 4 s | 367,50 | 210,73 | %42,66 | 2838394661 | 13.768.336 |
| 600 | 10 s | 918,75 | 482,98 | %47,43 | 3201669234 | 13.776.976 |

Player 1920×1080, ölçek 1, sürekli material raster, auto kalite, sahne
ışığı, HUD ve kare sınırı kapalı. Göz (2,690, 4,841, 121,999), hedef
(2,909, 4,841, 121,024). Aynı klip 7 metre önde, yatayda 2,2 metre
aralıklı beş sütunda, 10 örnekte iki sırada gösterildi. Her örnek 2 m
yarı boyutta. Aynı anda etkin örnekler ayrı IPC çağrılarıyla başlatıldı.
Tüm koşullarda CRC, etkin örnek ve çizim sayısı kontrol edildi.
500 bin ve 1 milyon gönderilen nokta sayılarıdır. Derinlik testi
sonrasında her noktanın görünür olduğu varsayılmadı.

| Kare | Örnek | CPU medyan kapalı → açık | GPU medyan kapalı → açık | Açık p95 CPU / GPU | Başlangıç farkı |
|---:|---:|---:|---:|---:|---:|
| 240 | 5 | 2,061 → 30,949 | 10,415 → 12,126 | 42,419 / 13,249 | 54 ms |
| 240 | 10 | 2,341 → 82,913 | 10,815 → 28,731 | 91,833 / 34,717 | 216 ms |
| 600 | 5 | 2,029 → 30,384 | 10,410 → 14,023 | 37,756 / 13,375 | 97 ms |
| 600 | 10 | 2,302 → 90,631 | 10,487 → 32,714 | 96,059 / 43,856 | 273 ms |

Süreler ms/kare. Medyan tek kare örneklerinden, p95 ayrı bir kesintisiz
pencereden gelir. CPU süresi render çağrısının beklemelerini içerir.
Her iki uzunlukta 5 ve 10 çizim için havuz tek klip tuttu. Sadece
dizin 8.640 bayt büyüdü. Klipsiz GPU tahsisi 41.730.048 bayt,
klip açıkken 50.675.712 bayt. Önizlemeyi durdurmak çizimi keser,
son klibi önbellekte bırakır. Havuz sürücünün komut kopyalarını ve
işlemin tüm RAM kullanımını kapsamaz.

### Oynatma zamanlarının etkisi

600 karelik kliple ilk koşulda altı, ortak başlangıç hedefli kontrolde
dört kapalı/açık çift ölçüldü. Sıra her çiftte ters çevrildi. Her pencere
1,6 s sürdü. 30 kareye ulaşamayan pencere 5 s ile tekrarlandı.
`--align` her isteğin `delay_s` değerini aynı başlangıca göre ayarlar.
Örneklerin zamanları tamamen eşitlenmedi. Uzun kontrol turunda 5 ve
10 çizimde ilk ve son örnek yaşı farkı sırasıyla 11,5 ve 13,3 ms idi.

| Başlangıç | Çizim | CPU kapalı → açık | GPU kapalı → açık | CPU / GPU çift farkı |
|---|---:|---:|---:|---:|
| Ayrı | 5 | 2,108 → 26,222 | 10,801 → 12,640 | +32,608 / +0,927 |
| Ayrı | 10 | 1,971 → 93,587 | 10,786 → 31,784 | +89,311 / +21,175 |
| Yakın | 5 | 2,187 → 2,422 | 10,718 → 11,487 | +0,166 / +0,763 |
| Yakın | 10 | 2,160 → 2,398 | 10,785 → 12,259 | +0,314 / +1,477 |

Oklar pencere ortalamalarının ortalaması, son sütun çift farklarının
medyanıdır (ms/kare). Ayrı başlayan 5 örnekte açık CPU pencere ortalaması
2,12–42,69 ms arasında değişti. Dört katman ve tek kare ön okuması
farklı zamanlarda aynı anda istenen kareleri karşılayamayınca render
iş parçacığı bekleyebilir. Kod yolu ve kontrol deneyi bu açıklamayı
destekliyor. Katman isabetleri ve bekleme süreleri ayrı ölçülmedi.

Windows sayaçları ölçüm pencereleri dışında toplandı. İlk 240 karelik
klipte 5 çizimle Player çalışma kümesi 3983,50 → 4005,11 MiB,
ayrılmış GPU belleği 1742,89 → 1751,51 MiB, paylaşılan GPU belleği
83,18 → 99,18 MiB oldu. Ardından 10 çizimde paylaşılan GPU belleği
115,18 MiB'ye ulaştı. Bunlar işlem toplamlarıdır. 600 karelik sıcak
çiftlerde 5 ve 10 için kapalı/açık havuz aynı 13,14 MiB kaldı.

```powershell
python -B scripts/test/bench_vfx_instances.py capture 240
python -B scripts/test/bench_vfx_instances.py capture 600
# Studio kapandıktan ve Player aynı kopyayı açtıktan sonra
python -B scripts/test/bench_vfx_instances.py player 240 --pairs 0
python -B scripts/test/bench_vfx_instances.py player 600 --pairs 6
python -B scripts/test/bench_vfx_instances.py player 600 --pairs 4 --align
```

## F14

18 Aralık 2026 · Bağımsız klipler RTVFX004 biçim 2 kullanır. RTVFX003 gaz
kütüphanesi değişmedi. Liquid ve DEM için kenar sekizin katı, en fazla 512.
64 MiB yük bütçesiyle 448 kenarda en fazla 41, 512 kenarda 32 kare sığar.
Örneğin 100 bin için `--edge 448 --frames 24` kullanılabilir. Kenar küçükse
kayıt hata verir. Otomatik örnek azaltma yoktur. GPU havuzu 192 MiB içinde
CPU verisi, yükleme tamponu ve doku tahsisini sayar. Gerçek hizalama ek
alan gerektirebilir. Cihaz biçimi veya boyutları desteklemiyorsa çizim
durumundaki assets.issue alanını kontrol edin. Android bağımsız klibi
yüklemez ve taşınabilir toz efektine döner.

### Doğrudan GPU kaydı · 18 Aralık

Studio x64 Release, RoadValley kopyası, Vulkan DEM, 2 cm yarıçap ve 1/60 s
adımla üç adet sekiz karelik döngü kaydetti. Her karede GPU sayacı ve
pozitif yarıçaplı kayıt sayısı hedefle aynıydı. Hareket ve konum alanları
sonlu, boş kuyruk sıfırdı. Her dosyanın CRC ve SHA-256 doğrulaması geçti.
Alan ve kaynak listeleri testten sonra boştu. Proje kaydedilmedi.

| Nokta | Kenar | Yük (bayt) | CRC32 | Gönderim ve geri okuma medyanı |
|---:|---:|---:|---:|---:|
| 10.000 | 144 | 1.327.104 | 192953631 | 1,632 ms |
| 50.000 | 320 | 6.553.600 | 907432673 | 1,823 ms |
| 100.000 | 448 | 12.845.056 | 4081539377 | 2,353 ms |

Süreler recipe.dispatch_readback_ms alanının sekiz örneğini özetler.
Çözücü adımı, IPC aktarımı ve diske yazma bu sürelere dahil değildir.

### Ekran dışı Vulkan doğrulaması

RoadValley test kopyasında Vulkan DEM çözücüsünden sekizer gerçek kare
solver_capture ile okundu. Her karede yarıçapı pozitif kayıtlar sayıldı.
Klipler 1024² hedefte aynı ortografik kamerayla, beyaz derinlik dokusu,
alfa karışımı ve sabit 0,28125 fazında çizildi. İlk 10 çift atıldı.
RTX 3060 zaman damgalarıyla 50 boş ve dolu geçiş çifti ölçüldü.
Farklar her çift için hesaplandı. Yükleme, CPU, oyun sahnesi ve canlı
çözücü bu ölçüme dahil değildir.

| Nokta | Kenar | 8 kare yükü | GPU kapalı medyan | Açık medyan | Fark medyan / p95 |
|---:|---:|---:|---:|---:|---:|
| 10.000 | 144 | 1.327.104 B | 0,002 ms | 0,048 ms | 0,046 / 0,048 ms |
| 50.000 | 320 | 6.553.600 B | 0,002 ms | 0,194 ms | 0,191 / 0,197 ms |
| 100.000 | 448 | 12.845.056 B | 0,002 ms | 0,303 ms | 0,301 / 0,301 ms |

Eski ve yeni push verileriyle üç zamanda aynı pikseller elde edildi.
Sentetik Vulkan bake testi 131.072 dahil konum, yarıçap, hareket ve boş
kuyruğu denetler.

### RoadValley Player · 18 Aralık

RayTrophiPlayer x64 Release, RTX 3060, 1920×1080, ölçek 1, material,
auto kalite ve sahne ışığı. Sürekli raster çizim, kare sınırı ve HUD kapalı.
Sabit kamera (2,69, 4,841, 121,999), görüş açısı 73°. Kamera önünde 5 m
uzakta, yarı boyut 2 m, tek döngülü DEM klibi. Canlı DEM alanı yok.
Her dosyanın CRC değeri ve tek çizim doğrulandı. CPU süresi render
çağrısını, GPU süresi ilk ve son Vulkan damgası arasını kapsar. Oyun
mantığı ve sunum dahil uçtan uca FPS bu sayaçlardan hesaplanamaz.

Üç uzun turda her koşul için 120 tek kare örneğinden medyan, bağımsız
üç saniyelik pencereden p95 alındı. Aşağıda tur istatistiklerinin
medyanları bulunuyor. Tüm süreler ms, sıra kapalı → açık.

| Nokta | CPU medyan | CPU p95 | GPU medyan | GPU p95 | İlk çizim gözlemi | Havuz MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 10.000 | 2,116 → 2,430 | 3,042 → 3,041 | 10,455 → 10,991 | 11,816 → 11,926 | 34,60 | 4,78 |
| 50.000 | 2,171 → 2,343 | 2,944 → 2,879 | 10,121 → 10,831 | 11,651 → 12,024 | 45,73 | 20,00 |
| 100.000 | 2,317 → 2,039 | 2,508 → 2,315 | 10,297 → 10,257 | 11,585 → 11,266 | 61,12 | 38,50 |

İlk çizim süresi IPC, dosya açılışı ve bir sonraki durum sorgusunu
içerir. Dosyalar önceden doğrulandığı için soğuk disk testi değildir.
Havuz tek yerleşik klibin CPU, yükleme ve görüntü toplamıdır.

### Sırası dengelenmiş Player karşılaştırması

Uzun turlarda sahne dalgalanması bazı farkların işaretini değiştirdi.
Her boyutta altı kapalı–açık ve altı açık–kapalı çift dönüşümlü ölçüldü.
Her geçişte 0,2 s beklendi ve 0,7 s boyunca IPC sorgusu yapılmadı.
Toplam 4.395 kare kaydedildi. Kapalı ve açık sütunları 12 pencere
ortalamasının ortalamasıdır. Son iki sütun her çiftin açık eksi kapalı
farklarının medyanıdır. Birim ms/kare.

| Nokta | CPU kapalı → açık | GPU kapalı → açık | CPU çift farkı | GPU çift farkı |
|---:|---:|---:|---:|---:|
| 10.000 | 2,421 → 2,328 | 10,598 → 10,623 | −0,005 | +0,083 |
| 50.000 | 2,439 → 2,460 | 10,529 → 10,587 | +0,069 | +0,099 |
| 100.000 | 2,341 → 2,372 | 10,691 → 10,935 | −0,013 | +0,262 |

100 bin noktada GPU farkı 12 çiftin 10'unda pozitif, orta %50 aralığı
+0,079 ile +0,373 ms. CPU farkının orta %50 aralığı üç yükte de sıfırı
kapsıyor. Negatif farklar hızlanma kanıtı sayılmamalı. Zamanlayıcı her
pencerede duvar süresinin CPU render süresinden uzun olduğunu bildirdi.
Bu yüzden sonuçlar yalnızca raster kare maliyeti olarak yorumlanmalı.

İlk Player derlemesinde eski TransientVfx.obj 50 bin klibini reddetti.
Artımlı derleme sonrası yukarıdaki tüm ölçümler tekrarlandı. Studio,
temizliğin ardından kapanırken 01.14.05'te 0xc0000005 verdi
(StartupCrashSignal.dmp, PID 16564). Player ayrı süreçte çalıştı ve
ölçüm sonrasında aktif efekt kalmadı.

### Uzun klip belleği ve Studio kapanışı

Yerel PDB ile çözülen dökümde statik SceneData yıkımı, RigidBodySystem
ve JoltWorld kapanışını tetikliyor. UnregisterTypes sırasında varsayılan
fizik malzemesinin referans sayacı yazılırken hata oluşuyor. Studio artık
normal çıkışta oyun denetleyicisini sıfırlıyor ve fizik sisteminin iki
sahne referansını API ayrılmadan bırakıyor. Yeni ikiliyle doğrulama açık.

Vulkan yükleme tamponu, kopyayı kaydeden komut tamponu tamamlanıp tekrar
kayıt için alındığında serbest bırakılır. Başka bir kare yuvasının
tamamlanması yeterli değildir. Tekrar kullanılmayan komut tamponlarında
eski güvenli kaynak temizleme yolu geçerlidir. Doku ve yeniden yüklemeye
yarayan CPU verisi korunur. 192 MiB sınırı ilk yüklemede hâlâ geçerlidir.
Yukarıdaki havuz ölçümleri bu değişiklikten öncedir.

100 binlik sekiz gerçek GPU karesi beş kez tekrarlanarak 40 karelik
61,25 MiB deneme dosyası oluşturuldu. Python yazıcı ve dosya kontrolünde
hazır yük hariç tracemalloc tepe ek tahsis 61,27 MiB'den 0,52 MiB'ye
indi. Bu karşılaştırmada ilk ölçüm tam dosya okuyan ara sürümdür.
CRC32 582195598, SHA-256 ve üç farklı zamandaki Vulkan piksel
karşılaştırmaları geçti. Kısaltılmış, uzatılmış ve bozuk dosyalar reddedildi.

Artımlı x64 Release sonrası Studio'da temiz kopyada
`python -B scripts/test/bench_vfx_player.py capture-gpu --folder f14_memory`
ile yeni kayıt alın. Betik mevcut dosyayı yeniden kullanır, bu nedenle
ilk koşuda dizin boş olmalı. Normal kapanışta yeni çökme kaydı
oluşmadığını doğrulayın. Player'da aynı kopyayla
`python -B scripts/test/bench_vfx_player.py player --folder f14_gpu --long`
çalıştırın. Sabit durumdaki tek klip havuzu hizalama dahil 122,5 MiB ile
183,75 MiB arasında ve üst sınırın altında olmalı. Beklenen düşüş
yaklaşık 61,25 MiB. Bu değer henüz Player'da ölçülmedi.

### Tekrar çalıştırma

Studio ve Player'ı artımlı derleyin. Güncel transient_vfx_points.spv
gereklidir. Geçici proje docs/dev/.captures/f12-copy/RoadValley.rtp.
Studio'da bu kopya duraklatılmış, alan ve kaynak listeleri boş olmalı.
Harici terminalde ilk komut mevcut klipleri denetler. İkinci komut yeni
Studio GPU yolunu ayrı fx/f14_gpu dizinine kaydeder. Proje kaydedilmez.

```powershell
python -B scripts/test/bench_vfx_player.py verify
python -B scripts/test/bench_vfx_player.py capture-gpu
python -B scripts/test/bench_vfx_player.py offscreen --folder f14_gpu
.\x64\Release\RayTrophiPlayer.exe --project docs/dev/.captures/f12-copy/RoadValley.rtp --width 1920 --height 1080 --continuous --pacing 0 --no-hud
```

Player raster görünümü ısındığında kamerayı sabit tutun. Başka efekt veya
çözücü çalışmamalı. Harici terminalde
`python -B scripts/test/bench_vfx_player.py player --folder f14_gpu`
çalıştırın. Dengelenmiş karşılaştırma için aynı komuta `--paired`
ekleyin. Sonuç kopyanın yanındaki pairs_*.json dosyasına yazılır.
Hazır anlık görüntü klipleri için klasör seçeneğini kaldırın.
Her boyutta önce kapalı, sonra tek klip açık ölçülür. İlk çizim süresi
IPC ve sorgu gecikmesini içerir. Havuz baytları tüm yerleşik kliplerindir.
Medyan art arda gelen sayaçlarda tek karelik artışlardan hesaplanır.
20 örneğin altında boş kalır. p95 ayrı üç saniyelik kesintisiz pencereden
gelir. Player farkları açık ve kapalı istatistiklerin farkıdır. Sonuçlar
kopyanın yanında player_*.json dosyasına yazılır. Ayar uyarısı, eksik
örnek veya kamera hareketi varsa ölçümü kabul etmeyin.

## F13

Studio'da duraklatılmış bir proje kopyasında, tek taşıyıcı içeren Vulkan
alanı kullanın. Harici ajan için aşağıdaki komutlar örnektir. Alan adları
ve sabit kayıt kutusu sahnedeki kaynakla eşleşmelidir.

```powershell
python -B scripts/vfx/fx_gpu_matter.py Water liquid out/fx/water.rtvfx --center 0 .5 0 --half-extent-m .5 --radius-m .025 --foam-gain 1.5 --frames 24
python -B scripts/vfx/fx_gpu_matter.py Sand dem out/fx/sand.rtvfx --center 0 .5 0 --half-extent-m .5 --edge 128 --isolated
```

Studio Python'da scripts/vfx modül yolundayken aynı kayıt yordamı çalışır.

```python
from fx_gpu_matter import record
record(rt.fluid.step, rt.game.effects, "Water", "out/fx/water.rtvfx",
       lane="liquid", center=[0,.5,0], half_extent_m=.5, radius_m=.025,
       frames=24, foam_gain=1.5)
```

1. `rt.game.effects("matter_arm", cfg)` veya dışarıdan
   `ipc.call("game.effects", operation="matter_arm", config=cfg)` ile tek
   adımlık kayıt isteyin. Örnek ayar
   `{"domain":"Water","lane":"liquid","format":"surface","edge":128,"center":[0,0.5,0],"half_extent_m":0.5,"radius_m":0.025,"dt":0.016666667,"foam_gain":1}`.
2. Aynı dt ile bir `fluid.step` çağırın. Bu işlem sahnenin tamamını ilerletir.
   `matter_finish` için `{"ticket":id}` gönderin. Başarıda istek tüketilir.
   Hata veya iptalde `matter_cancel` aynı kimliği alır. Tek istek, 120 s süre.
   Kutu dışı merkez, geçersiz sayı, CPU adımı veya karışık taşıyıcı hata verir.
   Başarılı yanıt lane, format, edge, count, payload_hex, bytes, crc32 ve
   dispatch_readback_ms içerir. Bu süre bake ile aktarımı içerir.
3. Bağımsız dosyayı proje yanındaki fx/ altına yazın. F12 asset_info,
   preview, asset_reload ve configure akışlarını kullanın. Fiziksel ölçek
   için konum recipe.center, radius recipe.half_extent_m ve süre frames × dt.
   Kayıt kutusu alanının yarı boyutu ile tanenin yarıçapı farklıdır.

**Veri ve maliyet.** Vulkan çekirdeği son GPU konum ve hız tamponlarını
okur. Bake için yalnız çıktı ve hata sözcüğü geri alınır. Çözücünün kendi
host yayını sürer. Sıvı ve DEM için points biçimi 2 desteklenir. Kapasite
edge²/2 ve kenar 8–512, sekizin katıdır. Sıvıda varsayılan surface biçimi 3
her karede iki 128² RGBA8 katmana 32³ hücreyi döşer. R yoğunluk, G harekete
dayalı köpük maskesidir. Köpük ayrı bir whitewater simülasyonu değildir.
foam_gain 0–100 arasındadır. Yüzey yarıçapı kutu yarı boyutunun en çok
dörtte biridir. Derinlik kesimi, yoğunluk gradyanından normal, kalınlığa
göre soğurma ve Fresnel yansıması PC cache shader'ındadır. Atlas yolunda
toz yedeği kullanılır. Eski Player biçim 3 dosyasını açamaz.

**DEM.** Varsayılan sahne çarpışmalarını korur. Sadece bağımsız kuru kum
çekimi için isolated=true sahne ve kinematik çarpıştırıcıları o adımda
dışarıda bırakır. Alan duvarları ve taneler arası temaslar çalışır. Sahneye
çarpan enkaz için bu seçeneği kullanmayın. Çarpışma koşulları değiştiğinden
ölçümleri ayrı raporlayın.

**Kabul.** `python -B scripts/test/test_fx_matter_vulkan.py` sentetik
parçacıklardan paketleme, köpük açık/kapalı ve ekran dışı çizimi sınar.
Studio ve Player x64 Release derlemesinden sonra kopya RoadValley açıkken
harici terminalde boş bir çıktı klasörüyle çalıştırın.

```powershell
python -B scripts/test/test_fx_asset_live.py --gpu-matter --compare-dem --output-folder docs/dev/.captures/f12-copy/fx/f13
python -B scripts/test/test_fx_asset_playback.py docs/dev/.captures/f12-copy/RoadValley.rtp --folder fx/f13
```

İlk örnekten sonraki medyan adım süresi, transferler ve dispatch sayısı
ile bake süresini karşılaştırın. Player'da ayrıca dosyaları aynı konum ve
sürede oynatın. Karışık alan, kalıcı kimlik ve yönelim ayrı kabul bekliyor.

## F12

Her `vfx.spawn` eylemi tek bir RTVFX004 dosyası seçebilir. Proje RTP'sinin
yanında `fx/` klasörü oluşturun. Dosya adlarında ASCII harf, sayı, nokta,
alt çizgi ve tire, alt dizinler için / kullanın. Mutlak yol ve üst dizine
çıkış reddedilir. Dosyasız eski eylemler ortak kütüphaneyi kullanmayı sürdürür.

### Üretim

Depo kökünden, Studio'da hazırlanmış ve zaman akışı durmuş bir test sahnesiyle
ayrı terminal kullanın. Örneklerde `out/fx` yerine test RTP'sinin fx klasörünü
verin. Sonuç dosyaları mevcutsa önce yeni bir isim seçin.

```powershell
python -B scripts/vfx/fx_asset.py extract RayTrophiStudio/assets/vfx/transient_vfx_library.rtvfx out/fx/blast.rtvfx --kind explosion --column 1
python -B scripts/vfx/fx_asset.py record-gas Burner out/fx/fire.rtvfx --kind fire --frames 32 --heat-scale 0.001 --loop
python -B scripts/vfx/fx_asset_points.py Water liquid - out/fx/splash.rtvfx --edge 128 --frames 24 --radius-m 0.015
python -B scripts/vfx/fx_asset_points.py Sand dem - out/fx/sand.rtvfx --edge 128 --frames 24
python -B scripts/vfx/fx_asset.py inspect out/fx/blast.rtvfx
```

`extract` adım atmaz. Patlama için 0–47 arasındaki karelerden seçilen
varyasyonu, diğerlerinde 48–79 arasından türe ait sütunu alır. Nokta üretiminde
`-` yerine önceden alınmış NPZ klasörü de verilebilir. Ortak sütun şablonu canlı
üretimde gerekmez. Ajanlar aynı Python işlevlerini Studio'dan doğrudan çağırabilir.
NumPy parçacık dışa aktarımı için gereklidir. Gömülü ortamda IPC kullanmayın.

```python
from fx_asset import record_gas
from fx_asset_points import record
record_gas(rt.fluid.step, rt.game.effects, "Burner", "out/fx/flame.rtvfx",
           kind="fire", frames=32, loop=True, heat_scale=0.001)
record(rt.fluid.step, rt.game.effects, "Water", "out/fx/spray.rtvfx",
       lane="liquid", frames=24, edge=128, radius_m=.015)
```

İki işlev de progress(done, total) ve cancelled() geri çağrılarını kabul eder.
Manuel adım tüm simülasyon dünyasını ilerletir. Kaynak sürümü artmazsa,
gaz alanı yer değiştirirse veya kanallar kullanılamazsa yeni paket yazılmaz.

### Bağlama, önizleme ve hata davranışı

Game Design → Effects → Add VFX action içinde **Project effect file** alanına
`fx/blast.rtvfx` yazıp Enter veya **Use file** ile bağlayın. Tür dosyadan gelir.
**Override file duration** ile süreyi değiştirin. Döngülü klipte bu değer toplam
ömrü belirler, tekrar aralığı dosyadan gelir. **Reload file** aynı dosyayı tekrar
okur. **Detach file** bağı kaldırır. Nokta türü ayrılırsa dust seçilir.
**Stop preview**, **Discard preset edits** ve **Apply** mevcut iş akışını kullanır.
Dar ve geniş panelde desteklenen UI ölçeklerinde Tab, Enter, fare, geçersiz
dosyada taslağın korunması ve iptal yolunu sınayın.

```python
def effects(op, cfg):
    return ipc.call("game.effects", operation=op, config=cfg)

cfg = {"cache_asset": "fx/blast.rtvfx"}
meta = effects("asset_info", cfg)
action = dict(type="vfx.spawn", kind=meta["kind"], playback="cache",
              position=[0, 1, 0], radius=1.5, **cfg)
effects("preview", {"action": action})
effects("asset_reload", cfg)
effects("stop_preview", {})
```

Studio Python karşılığı `rt.game.effects(op, cfg)`. Kalıcı bir preset için
`status.authored` içindeki mevcut listeyi koruyup ilgili actions dizisine
eylemi ekleyin, `configure` ile uygulayıp projeyi kaydedin. `cache_asset` varsa
varsayılan cache her mesafede dosyayı oynatır. Gaz için hybrid yakında
prosedürel alana geçer. Sıvı ve DEM dosya gerektirir. Player proje dışa
aktarımında referans verilen dosyaları proje göreli yollarıyla kopyalar.

Önizleme geçersiz yol, eksik dosya, bozuk CRC veya tür uyuşmazlığında hata verir.
Oyunda dosya açılamazsa gaz prosedürel alana, noktalar toza döner. Android'de
aynı geri dönüş uygulanır. `status.vfx.active` içindeki asset_issue ve
asset_crc32 ile `status.vfx.assets` içindeki resident, bytes, draws, issue
alanlarını inceleyin. Desteklenmeyen doku, GPU bütçesi veya pipeline sorunu
çizim sırasında raporlanır. Her viewport en fazla sekiz ayrı klip ve 192 MiB
dosya verisi, yükleme tamponu ve GPU görüntüsü toplamını tutar. Yeni klip
gerektiğinde kullanımda olmayan kayıtlar önceki işler tamamlanınca bırakılır.

### RTVFX004 sözleşmesi

Küçük uçlu `<8sIIIIHHI` başlığı 32 bayttır. Sırayla sihirli değer, kenar,
kare sayısı (2–80), üstveri ve yükün CRC32'si, tür, biçim, döngü bayrağı ve
UTF-8 JSON uzunluğu gelir. JSON en çok 16 KiB, veri en çok 64 MiB. Üstveride
kind, duration_s, recipe ve yükün SHA-256 değeri bulunur. Çalışma zamanı CRC'yi,
Python inspect ayrıca SHA-256'yı denetler.

- Fire 0, smoke 1, explosion 2 ve steam 3 her karede iki katman ve sekiz dilim
  kullanır. Kenar 128–256, biçim 0 RGBA8 veya 1 doğrusal BC7.
- Liquid 8 ve DEM 9 kare başına tek RGBA16F katman kullanır. Kenar 8–512,
  biçim 2. İki ardışık texel normalize konum ve yarıçap ile hız × dt ve sıfır
  taşır. Kapasite kenar² / 2, en çok 131.072 parçacık. NPZ yolunda fazlası için açık
  `--subsample` gerekir. Yarıçap yoksa varsayılan 2 cm'dir. Özgün boyutu
  korumak için eylemin radius değerine recipe.radius_m verin. Bu sürüm ilk
  konumu kare içi hızla ilerletir. Yüzey ve köpük için F13 kaydını kullanın.
  Kalıcı kimlik, karışık taşıyıcılar ve kırılan katı gövde ağı bu izde yoktur.

### F12 doğrulama

17 Aralık 2026 tarihinde RTX 3060 üzerinde bağımsız Vulkan çiziminde altı
RTVFX003 kaynaklı gaz klibi ve iki sentetik nokta klibi üçer zamanda görünür
sonuç verdi. Bu deney gerçek Studio çözücüsü veya oyun oturumu kullanmadı.
Çevrimdışı testler `scripts/test/test_fx_asset.py`, `test_transient_vfx_gpu.py`
ve `test_fx_asset_draw.py <dosyalar>` ile tekrarlanabilir. Sonuncusu Python
vulkan ve NumPy gerektirir.

Studio ve Player x64 Release yenilendikten sonra ayrı test sahnesinde
`python -B scripts/test/test_fx_asset_live.py --output-folder <kopya>/fx`
ile fiziksel kaynak üretimini sınayın. Kopya RoadValley açıldığında
`python -B scripts/test/test_fx_asset_playback.py <kopya>/RoadValley.rtp`
ile iki eşzamanlı örnek, yeniden yükleme ve taslak korunmasını kontrol edin.
Ardından Playtest'te zincir patlamasını izleyin. Asıl sahneyi değiştirmeyin.

## F11b

17 Aralık 2026 · RTX 3060 üzerinde Studio'dan bağımsız Vulkan testi geçti.
32³ giriş → 96 karo ve 17×25×40 giriş → 68 karo için RGBA8 kanal farkı
en fazla 1/255. Aynı GPU piksellerinden CPU kodlayıcının ürettiği BC7 verisi
iki durumda da birebir eşleşti (73.728 ve 36.992 bayt). Girişler sentetikti.
Gerçek Studio adımından paket ve RoadValley oynatımı ayrıca doğrulanmalı.

Studio x64 Release, Vulkan Compute ve cihaz adresi destekli, yayınlanmış yoğun
gaz alanı gerekir. Test sahnesinde etkin parçacık sistemini seçin, zaman akışını
durdurun. Her manuel adım bütün simülasyon dünyasını ilerletir. Var olan
RTVFX003 dosyasının biçimi ve boyutu korunur. Varsayılan şablon
`RayTrophiStudio/assets/vfx/transient_vfx_library.rtvfx` dosyasıdır.

```powershell
python -B scripts/vfx/gpu_solver_bake.py Burst out/burst_gpu.rtvfx --column 0 --dt 0.033333 --heat-scale 0.001 --emission-scale 1
```

Burst ve ölçekler örnektir. Adı etkin alana göre, pozitif ölçekleri kanalların
gerçek aralıklarına göre ayarlayın. Komut 48 kez `fluid.step` ve `game.effects`
çağırır. İlerleme stderr, sonuç JSON'u stdout üzerinden gelir. Ctrl+C ile
durdurabilirsiniz. Başka bir varyasyonu doldurmak için ilk çıktıyı `--template`
olarak seçip yeni bir dosya ve farklı `--column` verin. Otomatik kurulum yoktur.

Python ortamında scripts/vfx arama yolundayken aynı denetleyici kullanılabilir.
Gömülü Python'da IPC açmayın. Uzun işlerde harici istemciyi tercih edin.

```python
from gpu_solver_bake import record
result = record(rt.fluid.step, rt.game.effects, "Burst", "out/another.rtvfx",
                template="RayTrophiStudio/assets/vfx/transient_vfx_library.rtvfx",
                column=0, dt=1/30, heat_scale=0.001, progress=print)
```

`cancelled` sıfır argümanlı bir işlev alır. Adımlar arasında doğru dönerse
InterruptedError oluşur. Zaman geri sarılmaz. Alan değişirse, sürüm artmazsa,
CRC bozuksa veya çıktı varsa işlem durur. Kayıt için yeni bir dosya kullanılır.

Tek kare için adım atmadan `rt.game.effects("solver_bake", cfg)` veya
`ipc.call("game.effects", operation="solver_bake", config=cfg)` kullanın.

```python
cfg = dict(domain="Burst", tile=96, format="bc7",
           density_scale=1.0, heat_scale=0.001, emission_scale=1.0)
```

Altı alan zorunludur. tile 64–128 arasında dördün katı, format bc7 veya
rgba8 olmalıdır. İki katmanın her biri 2×2 dilim içerir. Sırasıyla yoğunluk,
yoğunlukla çarpılmış sıcaklık, yoğunlukla çarpılmış tepkime ve yukarı
geçirgenlikle çarpılmış yoğunluk saklanır. Tepkime kanalı F11a'daki sıcaklık
tahmininden farklıdır. Hız kanalı bu biçimde yoktur. BC7 doğrusal UNORM mod 6.
96 için tek sütun 73.728 bayt BC7 veya 294.912 bayt RGBA8 tutar. GPU'dan ayrıca
4 bayt hata bayrağı okunur. IPC hex gösterimi veri boyutunu ikiye katlar.

Yanıtta domain, tile, format, shape [z,y,x], origin, voxel_m, source, version,
bytes, crc32, payload_hex ve dispatch_readback_ms vardır. Son değer geçici
tamponlar ve senkronizasyon dahil duvar süresidir. Saf GPU zamanını göstermez.
Kaynak gpu_gas_partial olursa önceki fizik adımı karma çalışmıştır.
GPU adresleri servisten çıkmaz. Yayınlanmamış alan, eksik shader, aktarım
hatası ve sonlu olmayan örnek hata döndürür. Otomatik CPU dönüşü yoktur.
Vulkan yoksa CPU gas_frame kullanılabilir. Android ve Player üretim yapmaz.

Kabul için `python -B scripts/test/test_gpu_solver_bake.py` ile paketlemeyi,
`python -B scripts/test/test_gpu_solver_vulkan.py` ile cihazda shader'ları
sınayın. İkinci test Python vulkan, NumPy, SciPy ve Pillow gerektirir.
Studio'da aynı adımda Python ve IPC ile tek kare CRC eşitliğini karşılaştırın.
Ardından 48 adımlık paketi aşağıdaki canlı kabulde ayrı RoadValley kopyasında
deneyin. Patlama sütunu seed % 3 ile seçilir. Kaynak kitaplığı değiştirmeyin.

## Solver FX

17 Aralık 2026 · [F11a planı](TRANSIENT_VFX_DOMAIN_BAKE_BC7_PLAN.md).
Studio x64 Release için ilk aktarım yolu. Bir test projesinde etkin parçacık
sistemine tam adı bilinen bir Matter alanı ve kaynak hazırlayın. Otomatik zaman
akışını durdurun. `fluid.step` sahnedeki simülasyon dünyasını ilerletir.
Yalnız seçilen alan dışa aktarılır. Araç proje kaydetmez veya zamanı geri sarmaz.

### Ajan iş akışı

Studio açıkken depo kökünden ayrı terminalde çalıştırın. Örnek alan adlarını
kendi sahnenize göre değiştirin. Her dizi yeni bir klasöre yazılır. NumPy gerekir.
Gaz paketi için SciPy, BC7 kontrolü için Pillow gerekir.

```powershell
python -B scripts/vfx/solver_sequence.py Burst gas out/burst01 --frames 24 --dt 0.033333 --bake-gas --bc7 --heat-scale 0.001
python -B scripts/vfx/solver_sequence.py Water liquid out/water01 --frames 8
python -B scripts/vfx/solver_sequence.py Sand dem out/sand01 --frames 8
python -B scripts/vfx/capture_solver_frame.py Burst gas out/single.npz
```

Son komut adım atmadan mevcut kareyi okur. Çıktının üst klasörü mevcut olmalıdır.
Sıcaklık ölçeği örnektir. Önce tek karedeki yoğunluk ve sıcaklık aralığını ölçün.
Tüm dizi boyunca aynı pozitif sonlu ölçekleri kullanın. Çıktı [0,1] aralığına
kırpılır. Emisyon sıcaklıktan türetilir. Tepkime alanı ve hız henüz taşınmaz.

Studio Python ortamında `scripts/vfx` modül arama yolundaysa aynı işi doğrudan
yapabilirsiniz. Gömülü ortamdan IPC açmayın. Uzun işlerde harici istemciyi kullanın.

```python
from solver_sequence import record
report = record(rt.fluid.step, rt.game.effects, "Burst", "gas", "out/burst02",
                frames=24, dt=1/30, bake_gas=True, bc7=True, heat_scale=0.001)
```

2–48 sabit adım, her biri 0 < dt ≤ 0,1 saniye. Her adımın ardından bir NPZ
yazılır. Sürüm artmazsa işlem durur. Başarı işareti en son yazılan
`manifest.json` dosyasıdır. Hata halinde eldeki kareler korunur. Gaz dizisini
yeniden simüle etmeden farklı ölçeklerle paketlemek için
`python -B scripts/vfx/bake_volume_library.py --gas-dir out/burst01/frames --bc7 --heat-scale 0.001 -o out/other.rtvfx`
kullanın. Aynı alan, ızgara boyutu, başlangıç ve hücre aralığı gerekir. Dosyalar
ada göre okunur. 48 zamana doğrusal örnekleme yapılır. Küp içinde oran korunur.
Patlama sütunu 0 değişir. Diğer iki varyasyon ve döngüler prosedürel üretilir.

### Ortak servis ve hatalar

| İşlem | Python ve harici IPC |
|---|---|
| Adım | `rt.fluid.step(dt)` veya `ipc.call("fluid.step", dt=dt)` |
| Efekt | `rt.game.effects(op, cfg)` veya `ipc.call("game.effects", operation=op, config=cfg)` |
| `solver_capture` | `{"domain":"Burst","lane":"gas"}` → snapshot, domain, lane, source, version, count, channels |
| `solver_read` | `{"snapshot":1,"offset":0}` → snapshot, offset, next, f32le_hex |
| `solver_release` | `{"snapshot":1}` → released. Her zaman gerçek kimliği kullanın ve finally içinde çağırın. |

Tek sabit kare tutulur. En fazla 16.384 satırı kanal sırasıyla little-endian
float32 olarak okuyun. Sonraki offset için next kullanın. next == count ile bitirin.
İkinci istek `vfx_solver_snapshot_busy` döner. İki dakika hareketsizlikten sonra
ilk çağrı eski kareyi serbest bırakır. Geçersiz kimlik, aralık veya sonlu olmayan
değer sırasıyla `vfx_solver_invalid_snapshot`, `vfx_solver_invalid_offset` veya
`vfx_solver_nonfinite_channel` döndürür. Player `vfx_solver_requires_studio` döner.

- Gaz için en fazla 16.777.216 hücre, her eksende en fazla 4096. shape [z,y,x],
  origin [x,y,z], voxel_m, density ve temperature. Kaynak gpu_gas veya
  gpu_gas_partial. Vulkan alanı yayınlanmamışsa veya sıcaklık eksikse
  `vfx_solver_gpu_gas_fields_unavailable` döner. CPU için eski gas_frame korunur.
- liquid ve dem için 1–2.000.000 parçacık, dünya uzayında x,y,z ve vx,vy,vz.
  Karışık veya yanlış taşıyıcı `vfx_solver_requires_single_matching_particle_owner`
  döndürür. device_particles okuması sahipliği CPU'ya taşır ve sonraki adımda
  yeniden yükleme maliyeti doğurabilir. host_particles sonucun okunduğu yeri
  belirtir. GPU kullanımını adım istatistiklerinden doğrulayın. Parçacık sırası
  kalıcı kimlik değildir. Bu iki tür henüz oyunda paket olarak oynatılamaz.

### Canlı kabul

1. Studio x64 Release artımlı derlemesinden sonra ayrı bir deneme sahnesinde
   tek kareyi hem Python hem IPC ile aynı sürümde alın. Alanları ve değerleri
   karşılaştırın. İkinci capture, yanlış kimlik ve release sonrası read hatalarını sınayın.
2. Üç dizi komutunu yürütün. NPZ verilerinde hareketi, manifestte artan sürümü,
   BC7 paketinde 17.694.748 baytı ve RTVFX003 başlığını doğrulayın.
3. Dağıtım dosyalarını koruyun. Ayrı bir PC Player test kopyasında üretilen
   paketi assets/vfx/transient_vfx_library.rtvfx olarak yükleyin. RoadValley'de
   explosion, playback=cache, seed=1632 ve en az 3 yarıçap uzaklık kullanın.
   seed % 3 == 0 ilk sütunu seçer. volume ayarı paketi kullanmaz. game.effects
   status içinde volume8_bc7 ve cache çizimlerini kontrol edin.

## Kullanım ve kabul ölçütleri

Game Design → Effects içinde bir preset seçin veya ad verip **Add preset** ile oluşturun.
**Add VFX action** ile efekt ekleyin. Tür, yarıçap, süre, gecikme, rüzgâr ve seed değerlerini
ayarlayın. Sayısal alanları sürükleyin veya Ctrl+tıklayarak kesin değer girin.
**Place 3 m ahead** ile kameranın önüne yerleştirin. **At event position** seçiliyse
çağıran olayın dünya konumu kullanılır. Bu durumda paneldeki önizleme kamera önündedir.

**Preview** taslağı geçici olarak RayFusion'da gösterir. **Stop preview** yalnız önizlemeleri
sonlandırır. **Discard preset edits** uygulanmamış Effects değişikliklerinin tamamını geri
alır. **Apply** doğrulanmış listeyi oyun tasarımına işler. Kalıcı olması için projeyi kaydedin.
Oyun kuralında `effect.play` ile preset adını çağırın. Aynı preset içine mevcut
`light.pulse`, ses ve parçacık eylemleri eklenebilir.

Kabul için dar ve geniş dock'ta desteklenen arayüz ölçeklerinde etiketler, hassas giriş,
Tab ile erişim, kamera önüne yerleştirme, hatalı JSON uyarısı, önizlemeyi iptal, taslağı
geri al ve kaydet/aç adımları sınanmalı. Playtest düzenleme kilidi korunmalı.
Bu kontroller henüz canlı yapılmadı.

## Tek ortak servis

RTP alanı `game_design.effects`. Aynı eylem oyun kuralında doğrudan da kullanılabilir.
Python örneği şu şekilde çalışır.

```python
action = dict(type="vfx.spawn", kind="smoke", radius=1.2, duration_s=3.5,
              position=[14.5, 1.4, -3.8], offset=[0, 0, 0], wind=[0.12, 0, 0], seed=71)
rt.game.effects("preview", {"action": action})
print(rt.game.effects("status")["vfx"])
rt.game.effects("stop_preview")
```

Harici ajan için `scripts/test/rt_ipc.py` ile ayrı süreçten kullanın.
`configure` tüm listeyi değiştirir. Mevcut listeyi önce okuyun, diğer presetleri koruyun.
Aşağıdaki kayıt adımı yalnız Studio'da Playtest kapalıyken çalışır.

```python
from rt_ipc import RtIpc
ipc = RtIpc()
try:
    effects = ipc.call("game.effects", operation="status")["authored"]
    effects["service.vent"] = {"actions": [
        {"type": "vfx.spawn", "kind": "steam", "position": "$position",
         "duration_s": 2.5, "radius": 0.9, "wind": [0.15, 0, 0], "seed": 42}
    ]}
    ipc.call("game.effects", operation="configure", config={"effects": effects})
    ipc.call("game.effects", operation="play",
             config={"preset": "service.vent", "position": [14.5, 1.2, -3.8]})
finally:
    ipc.close()
```

| Alan | Sınır ve varsayılan |
|---|---|
| kind | fire, smoke, explosion, steam veya dust, zorunlu |
| position | Dünya koordinatı ±1.000.000 m veya varsayılan $position. Olay taşımayan doğrudan API önizlemesinde olay konumu sıfır |
| offset, wind | Üç bileşen, ±1000 m ve ±100 m/s, başlangıçta sıfır |
| radius | 0,05–50 m, varsayılan 1. Yerel küpün yarı kenarı |
| duration_s, delay_s | 0,05–60 s ve 0–30 s, varsayılan 2 ve 0 |
| seed | 0–16777215 tamsayı, varsayılan 1 |
| light_gain | 0–4. Alev 0,65, patlama 1, diğerleri 0 |
| particles | 0–96 tamsayı. Alev 24, patlama 64, toz 28, diğerleri 0 |
| quality | auto (varsayılan), low veya high |
| playback | `volume` (varsayılan), `cache` veya `hybrid`. Önbellek türleri explosion, fire, smoke ve steam |
| light_direction | Aynı dört tür için `"sun"` veya sıfır olmayan sonlu `[x,y,z]` |
| physics_response | Varsayılan false. Darbe ya da kırılma olayına göre boyut, yön ve sayı |
| min_impact | 0–100000, varsayılan 0. Darbe için N·s, kırılma için m/s |

Geçersiz istekler `vfx_invalid_fields`, `vfx_invalid_kind`, `vfx_invalid_vector`,
`vfx_invalid_options`, `vfx_invalid_range`, `vfx_invalid_preview_event` veya
`vfx_invalid_position` döndürür. Gecikenler dahil 12 ortak yuva vardır.
PC canlı oyununda `fracture.broken` olayları için ayrıca 4 yuva ayrılır.
Android ve editör önizlemesi yalnız ortak kapasiteyi kullanır. Canlı temas ve
kırılma efektleri gerekirse bağlı olmayan kısa düşük kaliteli bir efekti
değiştirebilir. Uygun yuva yoksa `vfx_instance_limit` döner.
`game.effects status` ve `rt.game.effects("status")` içindeki `vfx.capacity`
toplamı, `shared_capacity` ortak sınırı, `fracture_reserve` ek sınırı verir.
`replaced_total` ve `rejected_total` süreç boyunca birikir. Birden çok eylem
içeren presetin daha önce çalıştırılmış eylemleri hata halinde geri sarılmaz.
`status.vfx.active` içinde negatif yaş bekleyen örnektir. `gpu_bytes` alanı, cache görüntüsünü ve yükleme
tamponunu birlikte ölçer. Sürücü ve pipeline maliyetini kapsamaz.
`stop` tüm geçici efektleri ve ışık darbelerini keser.

### Oynatma ve ışık yönü

`vfx.spawn` için `playback` belirtilmezse mevcut hacim yolu (`volume`) korunur.
Game Design → Effects → Playback seçeneği kullanılabilir. `hybrid` kamera
merkeze üç yarıçaptan yakınken hacmi çizer. Üç ile beş yarıçap arasında iki görüntüyü
yumuşak geçişle karıştırır. `cache` bu geçişi bir ile üç yarıçap arasında yapar.
Böylece kamera alanın içindeyken düz bir yüzey görünmez. `playback` istenen modu
gösterir. `cache_ready` paket ve pipeline kurulumunu, `cache_issue` geri dönüş nedenini,
`cache_draws` son çizime cache katkısı olan örnek sayısını bildirir. Konum değişince
sayaç değişebilir. Paket bulunamadığında, CRC veya kaynak kurulumu hatasında
PC hacim yolunu kullanır. Android kendi atlasını kullanır.

`light_direction` için **Follow sky sun** seçildiğinde servis `"sun"` kaydeder.
Başlangıçta ve simülasyon adımlarında fiziksel gökyüzünün güneş yönünü alır.
Güneş kapalıysa veya gökyüzü farklıysa [0,0.8,0.6] kullanır. Durum yanıtındaki
`follow_sun` seçim, `light_direction` çözümlenmiş yöndür. Elle verilen vektör sabittir.
Her bileşen ±1e6 içinde ve uzunluk en az 1e-6 olmalıdır. Servis etkin örnekte
normalize eder. Örneğin [0,3,4] değeri [0,0.6,0.8] olur. Bu yön paket içindeki
geçirgenliği aydınlatır. Hatalı değerlerde
`vfx_invalid_playback` veya `vfx_invalid_light_direction` döner.

```python
action = dict(type="vfx.spawn", kind="explosion", position=[32, .12, 16.5],
              playback="hybrid", light_direction=[-.42, .84, .34], duration_s=.64)
rt.game.effects("preview", {"action": action})
rt.game.effects("status")["vfx"]
rt.game.effects("stop_preview")
```

Aynı operation ve config alanları IPC game.effects ile çalışır. Dar ve geniş
dock'ta fare ve klavyeyle seçim, Ctrl+tıklama ile yön girişi, önizleme,
Reset VFX options, Discard ve Apply sonrası yeniden açma test edilmelidir.

### Studio gaz alanından RTVFX001 üretme

Studio'da CPU gaz adımını tamamlayıp simülasyonu duraklatın. Script ile
`rt.game.effects("gas_frame", {"domain":"Cloud", "offset":0})` veya IPC ile
`ipc.call("game.effects", operation="gas_frame", config={"domain":"Cloud","offset":0})`
aynı servisi çağırır. Ad birebir eşleşir. Çıktı shape [z,y,x], version, origin, voxel_m,
offset, next ve f32le_hex alanları taşır. Hücre başına yoğunluk, sıcaklık, tepkime,
X ve Y hızları sırasıyla beş little-endian float32 olarak gelir. X en hızlı artar.
İstek en çok 32768 hücre okur. next toplam hücreye varana kadar offset olarak kullanılır.
Geçersiz, boş veya 16.777.216 hücreden büyük alanlar, eksik kanallar, GPU'da çalışan
alanlar ve Player istekleri hata döner. CPU'ya geçince yeni adım gerekir.

Aşağıdaki ilk komutu her ayrı duraklatılmış kare için farklı bir dosya adıyla dış
terminalden çalıştırın. FPS, dışarı alınan karelerin saniyedeki sayısıdır.
Ölçekleri bütün dizi için aynı tutun. Araç görüntüleri normalleştirilmiş [0,1]
aralığında bekler. Gerekirse --density-scale, --heat-scale ve --emission-scale verin.

```powershell
python -B scripts/vfx/capture_gas_frame.py Cloud frames/0000.npz --fps 60
python -B scripts/vfx/bake_vfx_cache.py --input-dir frames --side 160 --frames 40 -o burst.rtvfx
```

NumPy ve SciPy gerekir. Klasör kareleri ad sırasına göre okunur. Alternatif
`--input sequence.npz` tek dosyada [kare,z,y,x] alanları alır. İsteğe bağlı flow
[kare,3,z,y,x] ileri UV/kare cinsindendir. +V aşağıdır. Kare sayısı 2–80,
kenar 4–512 ve veri en çok 128 MiB. --frames girdi için üst sınırdır. Patlama
tek geçişte duration_s boyunca oynar. Tekrarlayan yangın F9 kapsamında.

RTVFX001 başlığı 8 ASCII bayt ardından little-endian uint32 kenar, kare sayısı,
veri CRC32 değerlerini taşır. Her karede üç RGBA8 katmanı bulunur. İlkinde
opaklık, sıcaklık, emisyon ve iç saçılma, ikincide +X, −X, +Y, −Y geçirgenlikleri,
üçüncüde +Z, −Z ve 128 + 1024 × UV hareketi bulunur. Önden arkaya optik
ağırlık kullanılır. Işık, seed yansıtması ve dönüşü ile aynı uzayda hesaplanır.
Ton eşleme öncesi HDR ışık shader'da üretilir. Paket tek ortak patlama dizisidir.
Özel paketi uygulama kapalıyken kaynak ve Release `assets/vfx` klasörlerinde
`transient_vfx.rtvfx` adıyla kullanın. Önceki paketi yedekleyin.

## PC hacim kütüphanesi · 17 Aralık 2026

Öncelikli dosya `transient_vfx_library.rtvfx`. Yoksa eski dosyadaki patlama
projeksiyonu ve diğer türler için prosedürel hacim kullanılır. Bozuk kütüphane
veya yetersiz cihaz desteğinde PC prosedürel hacme döner. Android paketi bu
iki dosyayı taşımaz, `mobile_atlas` bildirir. `status.vfx.cache_format` değeri
`volume8_bc7`, `volume8_rgba8`, `projection_rgba8` veya paket yoksa boş metindir.

RTVFX003 küçük uçlu `<8sIIIIHH` başlığı sihirli değer, çift karo kenarı,
80 kare, veri CRC32, 3 sütun, biçim (0 RGBA8, 1 doğrusal BC7), bayraklar
(7, döngü + varyasyon + hacim) içerir. İki dizi katmanı bir kareyi taşır.
Her sütunda katman başına 2×2 karo, alt sıradan başlayan koordinatlarda
Z sırasıyla 0–3 ve 4–7. Kanal sırası yoğunluk, yoğunlukla çarpılmış sıcaklık,
emisyon ve yukarı geçirgenlik. 0–47 arası sütunlar üç patlama varyasyonu,
48–79 arası yangın, duman ve soğuk buhar. Döngüler 1,6 / 3,2 / 2,4 saniye.
Son kare ilkine bağlanır. Analitik hareket düzeltmesi kullanılır. Efektin
tamamı `duration_s` sonunda biter. Nefesin ayrı çizim yolu korunur.

PC patlamasında `heat_distortion` sıfırdan büyükse high ve auto kalitede
ilk 0,22 saniye derinlik kontrollü kırılma halkası da görünür. Low ayarında
halka kapalıdır. Isı geçişi için cache pipeline kurulmuş olmalıdır.

Çevrimdışı üretim NumPy, SciPy ve bağımsız BC7 çözümü için Pillow kullanır.
RGBA8 karşılaştırmasında `--bc7` seçeneğini kaldırın. Aynı adı taşıyan
özel bir kütüphanenin üzerine yazmadan önce yedek alın.

```powershell
python -B scripts/vfx/bake_volume_library.py --tile 96 --bc7 -o RayTrophiStudio/assets/vfx/transient_vfx_library.rtvfx
Copy-Item RayTrophiStudio/assets/vfx/transient_vfx_library.rtvfx x64/Release/assets/vfx/
python -B scripts/test/test_volume_library.py
```

## VFX F8 · 16 Aralık 2026

PC paketi RTVFX002, 256×256, 48 kare, üç farklı prosedürel patlama.
Little-endian başlık `<8sIIIIHH` içinde sırasıyla magic, kenar, kare sayısı,
veri CRC32, varyasyon sayısı, pixel_format ve flags var. Son iki alan 24 ve
26. baytta başlar. RGBA8 değeri 0, flags değeri 2 (bit 1 yatay varyasyonlar,
bit 0 döngü için ayrıldı). Başka biçim ve bayraklar reddedilir. RTVFX001 ve
24 baytlık ilk RTVFX002 taslağı okunabilir. Her düzlem 768×256, dizi 144
katmanlıdır. seed % 3 şeridi seçer. UV sınırı yarım tekselde tutulur.

Game Design → Effects, rt.game.effects ve IPC game.effects aynı vfx.spawn
doğrulamasını kullanır. Yeni değerler varsayılan olarak sıfırdır.

| Alan | Tür | Aralık | Hata |
|---|---|---|---|
| embers | fire, explosion | tam sayı 0–64 | vfx_invalid_embers |
| heat_distortion | fire, explosion | 0–1 | vfx_invalid_heat_distortion |
| flame_spread | fire | 0–1 | vfx_invalid_flame_spread |
| soot | smoke | 0–1 | vfx_invalid_soot |

status içindeki vfx.cache_variants, heat_draws ve draw_embers gerçek çizim
yolunu izlemeye yarar. draw_embers çizime verilen parçacık sayısıdır.
Görünür sıcak efekt varsa PC bir kez sahne rengini kopyalar. Kırılma ön plan
derinliğini sınar. Geçersiz pakette PC hacim yoluna döner ve kırılma kapanır.
Android atlası, koyu duman tonu ve iki ayrı ateş konumu korunur. Hareketli yan
alevler ile kırılma PC'ye özeldir. Köz sınırı PC 192, Android 32. Android 12
efekt kapasitesi nedeniyle 14 katmanın tümünü aynı anda göstermeyebilir.

Paket verisi 108 MiB. Hedef başına yükleme tamponuyla 216 MiB, ayrıca
1080p HDR renk kopyası yaklaşık 15,8 MiB tutar. Hizalama ve alan belleği
eklenir. gpu_bytes yükleme tamponunu içerir. Kaynaklar hedef değişimi veya
kapanışa kadar tutulur. İlk yüklemenin gecikmesini ayrıca ölçün.
[Doğrudan GPU üretimi, BC7 ve efekt kütüphanesi](TRANSIENT_VFX_DOMAIN_BAKE_BC7_PLAN.md)
sonraki aşamalardır. Üretim ve sahne testi [zincir planında](ROADVALLEY_CHAIN.md).

## Fizik ve önizleme

Game Design → Effects içinde **Physics response** seçin. **Minimum impact** değerini
ayarlayın. **Preview fracture** test hızını, kapalıyken test darbesini kullanır.
Test değerleri taslağa yazılmaz. **Reset VFX options** yeni alanları türün
varsayılanına döndürür. **Discard preset edits** ile taslağı geri alabilirsiniz.
Dar ve geniş dock'ta klavye ve fare ile eşik altı uyarısını, eşik üstü önizlemeyi,
ayarların kayıt sonrası geri yüklenmesini ve durum sayaçlarının sıfırlanmasını sınayın.

Oyun için Rules bölümünde hedefe göre filtrelenmiş `physics.impact` veya
`fracture.broken` olayını `effect.play` ile presete bağlayın. Aynı olay için
iki kural varsa üst üste toz oluşabilir. İlk olay yeni temaslarda 0,5 N·s ve
üstünde üretilir. İkinci olay önceden parçalanmış gruplarda `physics.break`
ve başarılı otomatik kırılma darbelerinden gelir. Gerçek parçaları mevcut katı
cisim sistemi yönetir. Görsel kırıntılar derinlikte kesilir, çarpışma üretmez.
Efekt kendi başına bina kırmaz. Eşik altı geçerli istekte örnek oluşturulmaz.
Boyut ve parçacık sayısı darbenin 12 N·s veya hızın 4 m/s referansına oranının
kareköküyle, 0,45–2 kat arasında değişir. Normal rüzgâra eklenir. Olay konumundaki
toz tabanı temas noktasına taşınır.

Python ve IPC aynı önizleme isteğini kabul eder. Bu örnek sahneye olay göndermez.

```python
cfg = {"action": {"type": "vfx.spawn", "kind": "dust", "position": "$position",
                  "physics_response": True, "min_impact": 3, "particles": 32,
                  "quality": "auto", "light_gain": 0},
       "event": {"type": "fracture.broken", "value": 6, "normal": [0, 1, 0],
                 "position": [1, 0, 2]}}
rt.game.effects("preview", cfg)
# Harici süreçte eşdeğer çağrı
# ipc.call("game.effects", operation="preview", config=cfg)
```

Olay türü ve 0–100000 arası değer zorunludur. Konum varsayılanı orijin, normal
varsayılanı +Y, normal bileşenleri −1 ile 1 arasındadır. Olay verilmezse temel
ayarlar kullanılır. Oyun efektleri duraklatmayla donar, önizleme çalışmaya devam eder.

## GPU ömrü ve platformlar

- İlk raster karede Vulkan kaynakları hazırlanır. Kapalı veya gecikmede alan için
  dispatch yoktur. Oyun zamanı duraklatmaya uyar, editör önizlemesi monoton saat kullanır.
  Kare atlandığında önceki adımlar tekrar çözülmez. Bu görsel sistem fiziksel gaz, sıcaklık
  aktarımı veya geometriden etkilenerek yayılan akış simülasyonu yapmaz.
- PC RayFusion raster yolu aynı 44³ RGBA8 görüntüyü görüş alanındaki efektler için
  sırayla işler. Compute yazımı ile fragment okuması iki yönde bariyerle sıralanır.
  Yerel kutu içinde low 12, auto 24, high 36 adım kullanır. 96 pikselden küçük
  kutularda high dışındaki adımlar yarıya iner. Auto toplam izdüşüm alanı ekranın
  1,6 katını geçince veya filtreli kare aralığı 23 ms üstüne çıkınca low kullanır.
  Süreye bağlı kısıtlama 19 ms altında kalkar. Kare aralığı GPU süresi değildir.
  HDR'da TAA veya FSR açıkken sekiz fazlı örnek kaydırma kullanılır. TAA
  ve ton eşlemeden önce, diğer raster modlarında renk geçişinden sonra sahne derinliği
  kullanılır. Birbirine geçen hacimler merkez uzaklığına göre sıralanır.
- Android raster yolu ilk görünür karede beş tür için 16'şar karelik 64×64 RGBA8
  dizi üretir. İki komşu kare karıştırılır, seed yatay yansımayı seçer. GPU alanı
  bütün etkin efektlerce paylaşılır. Atlas hacim içindeki kamera için sınırlıdır.
- PC Vulkan yolu, `assets/vfx` altındaki hacim kütüphanesini veya eski
  `transient_vfx.rtvfx` paketini kullanır. Paket yoksa `cache_issue` ile hacim yoluna geri
  dönülür; her yeni önbellek isteğinde dosya yeniden aranmaz. Android, taşınabilirlik ve
  küçük paket boyutu için cihazda oluşturulan atlası kullanır.
- Işık derinlikten türetilen görünür yüzeylere eklenir. Gölge, sahne ışığı,
  yansıma veya perde arkasındaki engeller için görünürlük testi üretmez.
  PC kare başına 6 ışık ve 320 parçacık, Android 2 ışık ve 96 parçacıkla sınırlıdır.
  Low parçacık sayısını yarıya indirir. Android'de hacim adımı yerine atlas kullanılır.
  `status.vfx` içindeki `draw_lights`, `draw_particles` ve `peak_steps` son kaydedilen
  çizimin ışık, parçacık ve en yüksek hacim adımı sayaçlarıdır. Atlas adımı sıfırdır.
  Bunlar GPU zaman ölçümü veya görünür piksel sayısı değildir.
- Kaynaklar oturum boyunca tutulur. Boştayken gpu_cached true olur ve çizim
  sayaçları sıfırlanır. Hedef değişiminde veya viewport kapatılırken serbest
  bırakılır. İlk yüklemede ayrılan yükleme tamponu aynı yaşam süresine sahiptir.
- Ayrı Direct RT ve çevrimdışı render bu geçişi kullanmaz. Raster kaynak kurulumu
  başarısızsa efekt atlanır ve `vfx_raster_unavailable` raporlanır. Diğer oyun eylemleri
  bağımsız kalır. Derinliksiz SPV varyantları derlenir, otomatik olarak seçilmez.

## Son Sinyal ve doğrulama

12 Aralık 2026, Player 17.55, 1280×720. IPC testi beş tür, eşik, örnek darbe ve
kırılma, low/high sayaçları, tekrar başlatma ve kapanış için geçti. Oyun sırasında
başka bir efekt tetiklenirse boş alan kontrolünü etkiler. Test sırasında oyun içi
tetiklerden kaçının. Alev ve patlama shader ayarından sonraki kısa canlı ölçümde
üç efekt 56,8–57,1 FPS, öncesinde 56,6–56,7 FPS görüldü. İki ışık, 88 → 44
parçacık ve 24 → 12 adım kaydedildi. Alan 432 KiB → 0. Bu örnek GPU süresini
ölçmez. Studio arayüzü, gerçek kırılma ve duraklatma ayrıca sınanmalı.
Ana harita ve Son_Sinyal_VFX.rtp 232 kural içeriyor. Yerel yedek
`.pre_vfx_20261212` klasöründe. `install_station_fx.py` bu yedekten bir
`Son_Sinyal_Stage.rtp` üçlüsü üretir. Canlı sahnenin üzerine yazmaz.

- 32 aydınlatma devresinin mercekleri hedef alınabilir. Bir devrenin tüpleri
  birlikte söner. İşaret şeritleri, ekran pikselleri ve geçici efekt ışıkları ayrı
  lambalar değildir. Kırılma ışık görünürlüğünü de kapatır.
- 01 tahliye vanası ve boru isabeti buhar üretir. 02 raf fanı soğuk hava,
  03 taşıyıcı kesintisi alev ve duman, 04 aktifken ilk yaklaşma toz üretir.
  Transfer ve depodaki açık uçlar arızalı devreyle kıvılcım verir.
- İki devriyenin isabetleri kısa alev çıkarır. Hücre parlaması mevcut 50 can ve
  17 hasardan hesaplanan üçüncü isabette, en fazla bir kez çalışır. Can ve
  hasar dengesi değişirse eşik de yeniden üretilmeli. Otomatik testte
  `game.post_event` ve Python `rt.game.post_event` için `other` alanı gerekir.
  Hedef ve diğer taraf için ayrı ayrı 128 bayt üst sınırı vardır.
- Yeni 10 oda kaplaması özgün UV0 ve özel materyal kullanır. İlk 24 boya
  yüzeyi `impact_paint.surfaces` içinde, geri kalanı `additional_surfaces`
  içinde saklanır. Birleşik üst sınır 40. Eski sürüm ilk 24 yüzeyi okur.
  **Eski Studio ile projeyi kaydetmek ek yüzey tanımlarını düşürür.**
  Testte 10 yeni yüzey ayrı yüklenerek her birinde GPU boya izi doğrulandı.
  Birleşik 34 yüzey için güncel C++ derlemesi gerekir.
- Yeni Player ile temiz bir deneme oturumunda
  `python -B scripts/test/test_station_impacts_ipc.py --run` canlı oyun
  durumunu değiştirir. Sonrasında sahneyi yeniden açın. Bu test isabet
  olaylarını doğrudan gönderir. Merceklerin fiziksel erişimi ayrıca sınanmalı.

```powershell
python -B scripts/test/test_transient_vfx_gpu.py
python -B scripts/test/test_transient_vfx_scene.py
python -B scripts/test/test_son_sinyal_sector.py RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_VFX.rtp
python -B scripts/gen_player_vcxproj.py --check
python -B scripts/gen_player_android_cmake.py --check
python -B scripts/audit_player_includes.py --check
```

Windows C++ derlemesi kullanıcıda. Yeni Studio veya Player açıkken, başka efekt çalışmayan
RayFusion görünümünde ayrı terminalden aşağıdaki komutu çalıştırın. Studio için
`--player` seçeneğini kaldırın. Önizleme, süre sonu, durdurma ve tekrar tetiklemede
GPU alanının yeniden kullanımını sınar. Tetik öncesi, ilk kare, kararlı
kare ve kapanış GPU/CPU süreleri ile VRAM değişimi ayrıca ölçülmeli.

```powershell
python -B scripts/test/test_transient_vfx_ipc.py --run --player
```
