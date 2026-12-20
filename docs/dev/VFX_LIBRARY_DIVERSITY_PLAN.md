# VFX kütüphanesi · Kartlar ve efekt çeşitliliği

18 Aralık 2026 · [Viewport UX1–5](VIEWPORT_VFX_UX_PLAN.md) Studio kabulüyle kapandı.
L1 ve L2 Studio derlemesi ve kullanıcı görsel kabulü tamamlandı. RoadValley
kopyasında 66 kayıt, 78 örnek zamanı, 132 katman ve altı V2 oynatma testi geçti.

## L7 · Tüm dahili kartların render kareleri

60 görünür efektin tamamı ve eski projeler için saklanan altı kimlik aynı
atlasta. İlk 78 kare piksel düzeyinde korundu. Kalan 40 efekt için 120 kare
eklendi. 66 eylem açık RoadValley kopyasındaki IPC kataloğuyla eşleşti.
Proje kliplerinde önce L4 üç kareli önizleme, ardından varsa aynı eylemin
atlası kullanılır. Görsel yoksa kartta “No preview” yazar.

Tek artımlı x64 Release Studio derlemesinden sonra All ve Rendered altında
60 dahili kartı, dar ve geniş panelde fare ve klavye odağıyla üç kareyi,
Project altında karma klibin hareketini kontrol et. Player değişmedi.

## L3–L6 · Domain'den proje kütüphanesine

Browser eski altı dahili kartı gizler. Eski kimlikler, favori verisi ve
aynı adlı proje kartları korunur.

1. **L3 — Tek tıkla kayıt.** Seçili domain Inspector'ından Create VFX ile
   uygun kaynakları algıla, önerilen ad ve kayıt aralığıyla üretimi başlat.
   Ayarları isteğe bağlı aç. İlerleme, iptal, hatanın çözümü ve yeniden deneme
   sun. Studio UI, script ve dış IPC aynı işi başlatıp durumunu okuyabilsin.
   Manuel adım tüm dünyayı ilerlettiği için kaynak sahneyi ve saati koru.
2. **L4 — Proje kartı.** Başarılı kayıtta benzersiz proje göreli fx/ yolları,
   tek katman grubu ve üç gerçek kare üret. Project altında seçili göster.
   Eylem, klip özeti ve render sürümü değiştiğinde kareleri yenile. Yarım
   dosya veya preset bırakma. Mevcut dosyaların üzerine yazma. Geri almayı koru.
3. **L5 — Birleşik domain.** Gaz hacmi, sıvı yüzeyi ve DEM noktalarını aynı
   zaman adımından, ortak uzayda kaydet. Her faz için dünyayı ayrı ilerletme.
   F12/F13 tek taşıyıcı kısıtını gerçek karma kaynak üzerinde çöz ve doğrula.
   Desteklenmeyen fazları sessizce atlama. Kaydedilmiş görsel ve canlı fizik
   ayrımını göster. Süre, döngü, bellek bütçesi ve platform desteğini doğrula.
4. **L6 — Yerleştirme.** Klipli presetleri sürükle-bırak, konum, yön, ölçek,
   oynatım ve zaman çubuğuna bağla. Bağımlılıkları RTP kayıt/açma ve Player
   dışa aktarımında kontrol et. Proje dışı yolları, eksik/bozuk klipleri reddet.

Kabul için gaz patlaması, sıvı akışı, DEM ve eşzamanlı karma domain dene.
İptal, ad çakışması, bozuk dosya, dar/geniş panel, UI ölçeği, klavye/fare,
eski aktörlerin çözülmesi ve üç kareli önizlemeyi denetle. Çevrimdışı testler
ve etkilenen shader kontrolleri derlemeden önce yapılır. Canlı kontroller
kullanıcı istediğinde yalnız RoadValley kopyası ve dış IPC üzerinden yapılır.

### L3–L6 uygulaması ve tek derleme kabulü

L3–L6 derlendi. RoadValley kopyasında dış IPC karma kayıt testi geçti.
Studio'da Simulation → Domains altında seçili alanın **Create VFX** düğmesi
kaydı başlatır. **Capture settings** ile ad, kare sayısı, FPS ve döngü seçilir.
Varsayılan 32 kare, 30 FPS, tek oynatım. Aralık 3–80 kare ve 10–60 FPS.
Sahne ve domain için Vulkan gerekir. Kayıt, aktif sistemdeki seçili domain'in
ayrı bir örneğinde başlangıç dolgusu, tohumlar ve kaynaklarla sıfırdan başlar.
Mevcut canlı parçacık anlık görüntüsünü, diğer domain'leri ve diğer fizik
sistemlerini kopyalamaz. Sahneye bağlı nesneler kayıt boyunca sabit tutulmalı.
F12/F13 tek taşıyıcılı komutlarının sözleşmesi korunur.

Studio Python ve dış IPC aynı işlemi çağırır. Python'da başlangıç çağrısından
sonra denetimi Studio'ya bırakın. Durumu sonraki çağrıda okuyun.

```python
rt.game.effects("capture.start", {"domain": "Matter", "frames": 32, "fps": 30})
rt.game.effects("capture.status", {})
# Gerekirse rt.game.effects("capture.cancel", {})
```

Dış istemcide eşdeğeri
`ipc.call("game.effects", operation="capture.start", config={"domain":"Matter"})`.
Durumlar `idle`, `recording`, `cancelled`, `failed`, `complete`. Hatalı başlangıç
isteği doğrudan hata verir. Kayıt hatası `error`, başarı `id` ve `clips` döndürür.
Studio kare başına bir kez `capture.tick` çağırır. Kayıt işlemini beklerken
Studio'nun ana iş parçacığını kilitlemeyin. Yeniden denemek için yeni kayıt başlatın.

- Her adımın gaz alanı RGBA8, sıvısı surface, DEM parçacıkları points olarak
  aynı kutuya yazılır. Sıvı ve DEM ayrımı çözücünün taşıyıcı sınıflandırmasından
  gelir. Karma parçacıklar ana belleğe okunup ayrılır ve Vulkan'a geri yüklenir.
  Büyük sahnelerde maliyet canlı testte ölçülmeli. DEM sınırı karede 32.768,
  sıvı sınırı 2 milyon parçacıktır. MPM, sabit parçacık, tutulan karma adım,
  hareketli kayıt kutusu ve boş etkin faz hata verir. Klip verisi en çok
  60 MiB tutar. Bu sınır çözücünün ayrı çalışma belleğini kapsamaz.
- Başarıda `fx/capture_<id>/` içinde RTVFX004 dosyaları ve tek bir proje
  katman grubu oluşur. İsim çakışırsa sayısal son ek gelir. Geri alma preseti
  kaldırır, yineleme için dosyaları korur. RTP'yi kullanıcı kaydeder.
  **Project** kartı üç gerçek örnek zamanını klip verisinden ortografik
  olarak çizer. Bunlar sahne render'ı değildir. Eski BC7 ve akışlı RTVFX005
  kliplerinde dinamik önizleme yoktur. Android bağımsız klipli aktör katmanlarını atlar.
- RTP açma, kaydetme, farklı kaydetme ve Player dışa aktarımı klipleri
  doğrular. Akışlı kliplerde her kareyi doğrulamak büyük projeleri yavaşlatabilir.
  Farklı kaydederken aynı yolda farklı içerik varsa hedefi değiştirmeden durur.

Tek turda **x64 Release Studio + Player** derleyin. Shader kaynakları değişmedi.
Çevrimdışı kontrol `python -B scripts/test/test_vfx_domain_capture.py`.
Canlı kabul yalnız kullanıcı istediğinde duraklatılmış RoadValley kopyasında,
aktif Vulkan domain adıyla dış terminalden yapılır. Aşağıdaki test kopyada
görsel kontrol için preset ve klip bırakır, projeyi kaydetmez.

```powershell
python -B scripts/test/test_vfx_domain_capture.py --live "Matter" --expect rgba8,surface,points
```

Tek fazlarda sırasıyla `--expect rgba8`, `--expect surface`, `--expect points`
kullanın. Aynı adla ikinci kayıt, iptal ve saat korunumu, kart seçimi, dar/geniş
panel, klavye/fare, sürükle-bırak, döndürme, ölçek, seek, döngü, undo/redo,
farklı kaydetme, yeniden açma ve Player paketi görsel kabulde kontrol edilmeli.
Eksik veya bozuk klibi ayrı bir test kopyasında deneyin.

## L1 ve L2 · İlk teslim

İlk 20 aile için 20 eski kart ve 6 yeni sürüm [tek atlasta](../../RayTrophiStudio/assets/ui/vfx/cards.png)
toplandı. Browser önce altı V2, sonra diğer 14 aile ve altı eski karşılığı gösterir.
`Rendered` filtresi gerçek kareleri olan kartları ayırır. Fare veya klavye odağı
üç kareyi 450 ms arayla gösterir. Bu süre inceleme içindir. Gerçek hız için
karta tıklanır. Çift tıklama Composer'ı açar, sürükleme aktör yerleştirir.
Eylemi birebir eşleşen proje kartları aynı kareleri paylaşır.

Eski 60 kimlik korundu. Aşağıdaki sürümler ayrı dahili presetlerdir.
Studio, `rt.game.effects` ve IPC `game.effects` mevcut `library` işlemiyle
aynı 66 tanımı kullanır. RTP dosyaları değiştirilmedi.

| Yeni kimlik | Kart | Hareket | Siluet farkı |
|---|---|---|---:|
| candle_wick_v2 | Still Flame | Kıvılcımsız uzun fitil, küçük boy salınımları | %28,5 |
| kiln_pulse_v2 | Double Draft | İki ayrı alev nabzı ve isli duman | %52,9 |
| wheel_hit_v2 | Gravel Wake | Geriye doğru iki alçak toz ve çakıl çıkışı | %82,3 |
| vault_drop_v2 | Ground Slam | Merkezde darbe, iki yana açılan zemin tozu | %93,7 |
| pipe_burst_v2 | Pressure Jet | Yönlü parlama, art arda yükselen buhar | %80,8 |
| glass_snap_v2 | Split Glint | Çapraz ışıklar ve gecikmeli küçük parlama, cam geometrisi yok | %66,6 |

Üç kare boyunca ön plan maskelerinin kesişimi birleşime bölünüp birden
çıkarıldı. Her satırda en parlak RGB kanalı satır medyanını 24'ten fazla
aşan pikseller sayıldı. Kadraj ve örnekleme zamanı sonucu etkiler. Bu
ölçüm görsel kabul yerine geçmez. Özellikle Still Flame ve buharın yönünü
viewport içinde kontrol et.

### Yeniden üretim ve kabul

- `python -B scripts/vfx/render_library_cards.py` için ModernGL, NumPy,
  Pillow ve OpenGL 4.5 gerekir. Betik motorun hacim, detay ve bloom GLSL
  kaynaklarını nötr zeminde çalıştırır. Bu bir Studio ekran kaydı değildir.
  Sahne ışıkları, ısı kırılması ve ortam etkileşimi değişebilir.
- 66 × 3 adet 192×108 kare bir RGBA8 dokuda yaklaşık 15,66 MiB tutar.
  RTX 3060 üzerinde iki üretimin PNG ve JSON özetleri eşleşti.
  `python -B scripts/test/test_vfx_card_atlas.py` ile eşleşmeleri denetle.
  Paket için iki dosyayı birlikte `assets/ui/vfx/` altına kopyala.
- Studio ve Player x64 Release sonrası RoadValley kopyasında dış IPC ile
  `python -B scripts/test/test_vfx_library.py --live` çalıştır. Altı yeni
  kimliği önizle, eski aktörleri ve favorileri kaydetme turunda denetle.
  Kullanıcı dar ve geniş panelde, farklı ölçeklerde fare, klavye ve
  sürüklemeyi kontrol eder. Kart gezintisinde aktör saati, performans ve
  başlıklar gizliyken en az 5/6 tanıma hedefi henüz ölçülmedi.

**İlk hedef** Kullanıcı başlığı okumadan tekerlekten fırlayan çakılı, ağır bir
kapağın yere düşmesini ve borudan çıkan basıncı ayırt edebilsin. Önce mevcut
efektlerin ne kadar farklı olduğunu gösterelim. Aynı davranışın renk, yarıçap
ve hız seçeneklerini tek aile altında sunalım.

## 1 · L1 öncesi durum

[60 dahili tanım](../../RayTrophiStudio/source/src/Game/VfxLibrary.inl) ve
[kart çizimi](../../RayTrophiStudio/source/src/UI/VfxLibraryCards.inl) birlikte
incelendi. Bunlar kaynak verisi ölçümleridir. Henüz render kareleri arasında
görsel benzerlik ölçülmedi.

| Ölçüm | Sonuç | Yorumu |
|---|---:|---|
| Dahili preset / katman | 60 / 88 | Atmosphere 21, Fire 15, Impact 15, Energy 9 |
| Tek / iki / üç katmanlı | 33 / 26 / 1 | Yalnız Heavy Blast üç aşamalı |
| Sıralı katman türü dizisi | 17 | 10 kart yalnız ateş, 7 kart yalnız portal kullanıyor |
| Gecikme / konum farkı kullanan preset | 24 / 6 | Başlangıç konumu çoğunda aynı |
| Ölçek eğrisi | 85 | Hepsi smooth. İlk katmanda 40 benzersiz eğri var |
| Renk / emisyon / bloom eğrisi | 9 / 9 / 9 | Bu kanalların tamamı portal katmanlarında |
| Birebir aynı eylem listeleri | 0 | Sayıların farklı olması görünüşü garanti etmiyor |
| Kartın ana çizim şablonu | 4 | Bulut 23, alev 15, ışın 13, halka 9 |
| Aynı kart görseli girdisine sahip gruplar | 3 grupta 16 kart | 60 kartta 47 farklı çizim girdisi |

**Kart sorunu.** `makeCard` süre ve katman sayısı için katmanları dolaşıyor.
`artwork` yalnız ilk katmanın türüne, paletine ve tepe değerine göre çizilen
ölçek grafiğine bakıyor. Başlık, süre, favori ve katman sayısı hariç aynı
şekil, aynı palet ve aynı ölçek anahtarlarına sahip gruplar aşağıda.
Gerçek önizleme kart tıklanınca başlıyor.

| Grup | Aynı çizimi paylaşan kartlar |
|---|---|
| Alev | Candle Wick, Kiln Pulse, Ember Ladder, Redoubt Flare, Sunset Curl, Charcoal Breath |
| Darbe A | Stone Kick, Rubble Bloom, Metal Shock, Falling Beam, Roadside Thump |
| Darbe B | Bridge Strike, Glass Snap, Wheel Hit, Vault Drop, Pipe Burst |

**İçerik sorunu.** Candle Wick tek alevken Kiln Pulse 0,29 s sonra yukarıda
duman çıkarıyor. Burada kart farkı gizliyor. Bridge Strike, Wheel Hit ve
Vault Drop ise hem aynı ilk ölçek eğrisini hem de 0,10 s gecikmeli, 1,40 s
süren 24 parçacıklı aynı toz katmanını kullanıyor. Burada hareketin de
değişmesi gerekiyor. Aynı toz katmanı Glass Snap ve Gravel Pop'ta da var.
Toplam 12 kart, ateş ve darbe gibi ayrı kategorilerde bile aynı beş ölçek
anahtarını paylaşıyor.

**Proje görünürlüğü.** Ana RoadValley'de 31 kayıt var. `Browser` filtresi
yalnız tek `vfx.spawn` içeren 13 tanesini gösteriyor. Diğer 10 kayıt birden
çok VFX eylemi, 8 kayıt ise ışık, simülasyon veya fizik gibi eylemler içeriyor.
Test kopyasındaki 8 ek önbellek klibini ana katalog sayısına katmadık.

## 2 · İlk teslim · Gerçek önizleme ve altı örnek

1. Önce yukarıdaki 16 kartı ve karşılaştırma için Aurora Portal, Frost Gate,
   Steam Vent, Heavy Blast örneklerini sabit kamera, nötr zemin, sabit pozlama
   ve tekrar edilebilir tohumla kaydet. İlk turda mevcut presetleri değiştirme.
2. Kartta gerçek efektin okunaklı bir anını göster. Başlangıç, tepe ve sönüş
   anlarını katman başlangıçlarına göre seç. Çok kısa parlamalarda ilk görünür
   kareyi, gecikmeli efektlerde ikinci olayı özellikle kontrol et. Fareyle
   bekleyince veya klavye odağında üç kareyi sırayla göster. Tıklama mevcut
   viewport önizlemesini, çift tıklama Composer'ı, sürükleme yerleştirmeyi korur.
3. Dahili kart karelerini toplu üret. Proje kartlarını boş zamanda, görünür
   olanlara öncelik vererek üret. Anahtar, eylem içeriği, bağımlı klip özeti,
   shader ve önizleme sürümünü kapsasın. Aynı kareyi kopyalayan varyantlar
   belleği paylaşsın. Eksik karede tür simgesi ve açık durum etiketi göster.
   Kart gezintisi canlı sahneye aktör eklememeli, önizlemeyi durdurmamalı.
4. Aşağıdaki altı adayı mevcut sürümün yanında, ayrı proje taslaklarında dene.
   Bunlar sanat hedefleri. Sahneye bağlı kimlikleri sessizce yeniden tanımlama.

| Örnek | İlk bakışta hedef | Hareket ve ilk teknik deneme |
|---|---|---|
| Candle Wick | İnce ve sakin alev | Dar yayılım, az kıvılcım, uzun sabit bölüm, küçük düzensiz boy salınımı |
| Kiln Pulse | Kazandan üfleyen sıcak hava | Kısa geniş alev, geriden gelen isli duman, ayrı yükseklikte ikinci nabız |
| Wheel Hit | Yere yakın, arkaya savrulan iz | Patlama yerine alçak iki toz çıkışı, yönlü rüzgâr, aralıklı çakıl izi |
| Vault Drop | Ağır ve geniş temas | Ortada kısa darbe, iki yanda gecikmeli zemin tozu, yavaş çöküş |
| Pipe Burst | Tek yöne fırlayan basınç | Kısa başlangıç, art arda konumlandırılmış buhar, rüzgârla dağılan son bölüm |
| Glass Snap | Keskin ve kısa kırılma | Çok kısa flash ve ikinci küçük parlama. Gerçek cam parçaları için ayrı parçacık desteği gerekir |

**Kabul** İsim ve renk gizlendiğinde altı örneğin en az beşini hareketten
tanımayı hedefle. Gerçek kareler farklıysa yalnız kartı düzelt. Hareket
ayırt edilemiyorsa önce yön, zamanlama veya katman düzenini değiştir.
Yalnız sayı farkı kalanları varyant olarak grupla. İlk teslimden sonra aynı
yöntemi kalan 40 kartta uygula.

## 3 · Katalog düzeni

- Ana kart bir kullanım amacını temsil eder. Aile içindeki farklı renk,
  yoğunluk ve hızları açılır seçeneklerde göster. Örneğin Moonlit Aperture,
  Tidal Breach ve Quiet Singularity aynı ölçek eğrisini kullanıyor. Renk ve
  ışık ritmini izledikten sonra birleştirme kararı ver.
- Yeni bağımsız kart için siluet, hareket yönü, olay sırası, malzeme davranışı
  ölçütlerinden en az ikisinde fark ara. Benzerlik raporu aday üretir.
  Otomatik silme veya aktör bağlantısı değiştirme yapılmaz.
- Eski 60 kimlik, arama, favoriler, son kullanılanlar ve RTP bağlantıları
  korunur. Arama varyantı doğrudan açabilir. Yeni görünüm önce proje kopyasında
  denenir. Mevcut sahneye geçiş açık kullanıcı kararı ve geri alma gerektirir.
- Projedeki 10 çoklu görsel kayıt için önce salt okunur bileşik önizleme
  uyumluluğunu denetle. Olay konumu, gecikme ve katman bütçesi uymazsa açıkla.
  Kalan 8 kaydı eylem özeti ve Effects'e geçişle göster. Kart üzerine gelmek
  ışıkları, simülasyonu, fiziği veya oyun kurallarını çalıştırmasın.

## 4 · Eksik efekt aileleri

| Öncelik | Öneri | Mevcut destek ve sınır |
|---|---|---|
| 1 | Soğutucu kaçışı, egzoz teklemesi, röle arızası | Önce mevcut katman, offset, delay, rüzgâr ve eğriler. RoadValley'deki mevcut eylem dizileri referans |
| 2 | Su sıçraması ve çakıl dökülmesi | `liquid` ve `dem` kayıtlı nokta klibi gerektirir. Önce kopyadaki kliplerle oynatım ve maliyet testi, sonra özgün klip üretimi |
| 3 | Hedefe giden enerji atışı | `plasma` için kontrollü atış ve çarpma önizlemesi. Sabit elektrik arkı ayrı davranıştır |
| 4 | Kıvrılan elektrik arkı, hareket izi, yüzeye yayılan halka | Mevcut katmanlarla okunaklı sonuç alınamazsa çizgi/şerit ve yüzey etkisi için ayrı teknik tasarım |

Bugünkü [aktör doğrulaması](../../RayTrophiStudio/source/src/Game/VfxActors.inl)
plazmayı ve `cache_asset` taşıyan katmanları yerleştirmiyor. Bunlara açık
**Yalnız oynatma** etiketi koy. Dosya eksikse pasif kartta hangi dosyanın
gerektiğini göster. Dahili klipler için dağıtım, lisans, Android format desteği
ve [katalog testinin](../../scripts/test/test_vfx_library.py) tür listesi
birlikte ele alınmalı. Oyuna özgü kayıtlar proje katmanında kalır.

## 5 · Doğrulama ve teslim sırası

- **İlk tur** 20 görsel örnek, altı alternatif taslak ve karşılaştırma.
  Kart başına ayrı canlı simülasyon açma. Önerilen başlangıç bütçesi 192×108,
  üç RGBA8 kare, 60 kart için yaklaşık 14,24 MiB ham piksel. Atlas dolgusu ve
  mip seviyeleri ayrıca ölçülür. Tüm kartlar görünürken ve kaydırırken CPU,
  GPU kare süresi ve VRAM farkını PC'de önce/sonra raporla.
- **İkinci tur** Kalan kartlar, varyantlar ve Project görünümü. Dar/geniş
  panel, ölçekler, klavye, fare, seçili aktörün saatinin korunması ve eksik
  önizleme durumunu doğrula. Eski bir RTP'de 60 kimliğin çözülmesini, favori
  ve kayıt turunu test et. 12 etkin aktör katmanı sınırını koru.
- **Üçüncü tur** Özel klipler ve gerekiyorsa yeni çizim yetenekleri.
  Android'de düşük çözünürlüklü sabit kare veya tür simgesi kullan. Yeni
  katalog ve üretim işlemlerini aynı servis üzerinden UI, `rt.game.effects`
  ve IPC `game.effects` ile sun. Mevcut `library` yanıtını koru.
- Her turda çevrimdışı şema ve benzerlik kontrolü, gerekirse yalnız etkilenen
  shader varyantları, ardından tek x64 Release turu. Canlı Studio testleri
  yalnız RoadValley kopyasında dış IPC ile yapılır. Geçici karşılaştırma
  görüntüleri ürün varlığı olarak depoya eklenmez.
