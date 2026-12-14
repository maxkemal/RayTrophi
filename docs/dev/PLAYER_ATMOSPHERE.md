# Player atmosferi

F2 ile operatör panelini açıp **Atmosfer** sayfasını seçin. Android operatör
konsolunda aynı sayfa bulunur. Çocuk başlatıcısının menüsü değişmez.

- Güneş ve saat sekmesinde gökyüzünü sürükleyin veya saat alanını düzenleyin.
  Klavyede odaktaki gökyüzünde sağ ve sol ok 5 dakika ilerler veya geri gider.
  Kaydırıcılarda Ctrl + tıklama hassas sayı girişi açar. Düzenleme bırakınca
  yayımlanır. Elle yön veya yükseklik vermek otomatik saati durdurur.
- Güneş yolunun altındaki altı ayar bulut örtüsünü, kalınlığı, rüzgârı,
  yağışı, vadi sisini ve şimşek sıklığını değiştirir. Çizim şematiktir.
  Kaydırırken önizleme, bırakınca sahne güncellenir.
- **Bulutlar ve sis** sekmesinde iki katmanın tabanını ve kalınlığını metre
  olarak düzenleyin. Katmanlar çakışırsa işlem reddedilir. İkinci katmanı
  kapatıp tabanı ve kalınlığı ayarlayın. Vadi sisini düzenlemek bu sisi
  elle denetime geçirir. Genel zemin sisi ayrı bir ayardır.
- **Fırtına → Öne fırtına yerleştir** kameranın yatay bakış yönünde 1,8 km
  ileride, 1,6 km yarıçaplı olgun bir hücre kurar. Mevcut ilk elle yazılmış
  hücreyi kullanır, diğerlerini korur. Ana örtü en az %72 olur, kule ve
  dakikada 12 şimşek açılır. Yağmur, gök gürültüsü ve ses düzeyi korunur.
  Haritanın merkezi kameradır. Sağa +X, aşağı +Z yönünde sürükleyin.
  Ok tuşları 50 m hareket ettirir. Süreli hücrelerde merkez doğum konumudur.
- **Şimşekten sonra gök gürültüsü** mevcut yakın ve uzak sesleri kullanır.
  Bağlantı yoksa Player varlık kökündeki CC0 gök gürültüsü paketini arar.
  Dosyalar bulunamazsa ses açma komutu hata verir. Böyle bir cihazda
  ses kapalıyken görsel fırtınayı kullanabilirsiniz. Ses, şimşeğe olan
  uzaklık ve sahnenin ses hızına göre gecikir. Ses düzeyi değiştiğinde
  önceki olayların bekleyen sesleri sıfırlanır.
- Hava sekmesi genel sis, sıcaklık, rüzgâr, yağış ve yüzeyi yönetir.
  Şimşek için önce Nishita gökyüzü, etkin bir bulut katmanı ve olgun
  fırtına hücresi gerekir. Sıklık ayarı tek başına hücre oluşturmaz.
  90 saniyelik deneme 30 saniyede yağmura, 60 saniyede fırtınaya geçip
  90 saniyede başlangıçtaki dört sayısal değere döner. Otomatik iklim
  türetmesini de geri getirmek için Geri al kullanın. Elle hava düzenlemesi
  mevcut hava senaryosunu durdurur. Saat ve kalite değişiklikleri durdurmaz.
- Geri al son komut öncesindeki atmosfer ve saat durumuna döner. Sahneye dön
  proje açılışındaki değerleri ve varsa senaryonun başlangıcını yükler.
  İkisi de diskteki dosyalara dokunmaz. Cihaz kalitesini kaydet yalnızca
  kaliteyi player_operator.json içinde tüm projeler için saklar.
- Hava verisi mevcut iklim, bulut, yüzey ve ilk yönlü ışık üzerinden yayımlanır.
  Ses ve bitki tepkileri projenin bu kaynaklara bağladığı öğelere bağlıdır.
  Rüzgâr hızı fizik ve ses için değişmez, kalite yalnızca bitkilerin
  görsel güncelleme sıklığını sınırlar. Birim m/s, yön derece (+Z'den +X'e).
  Gece yarısı saat 0, öğle 12, ufuk geçişleri 6 ve 18. Güneş yolu sanatsal
  ve kosinüs tabanlıdır. Güneş denetimleri yalnızca Nishita için açıktır.
  Yönlü ışık yoksa ışık eklenmez. Elle ayarlanmış sahnelerde ilk saat
  göstergesi güneşin yüksekliğinden öğleden sonraya göre tahmin edilir.

## Kayıt ve profiller

**F2 → Atmosfer → Kayıt ve profiller** sayfasında iki kayıt hedefi vardır.

- **Projeye kaydet** açık RTP'nin başlangıç atmosferini değiştirir. Önce
  ekrandaki proje yolunu doğrulayın. Mevcut hava senaryosu varsa onay,
  zaman çizelgesini o anki koşullarla değiştirir. Saat döngüsü ve otomatik
  yüzey seçimi korunur. **Sahneye dön** bundan sonra yeni başlangıcı yükler.
  Geri al diske yazılan değişikliği geri çevirmez.
- **Profili kaydet** adı verilen atmosferi cihazın `player_operator.json`
  dosyasında saklar. Diğer projelerde listeden seçip **Profili yükle** ile
  uygulayın. Geri al önceki havayı geri getirir. Profili silme ve aynı adın
  üzerine yazma panelde ayrıca onaylanır. Ad 1–96 UTF-8 baytı olabilir.
  Dış boşluklar, kontrol karakterleri, yol ayraçları ve `##` kullanılamaz.

Kaydedilen bulut ve iklim değerleri, fırtına hücrelerinin dünya koordinatları,
sis, yüzey durumu ve gök gürültüsü ayarları birlikte taşınır. Profil yüklerken
hedefin çatı malzemesi, yakın yağış kalite tercihi ve kalite ayarları korunur.
Nishita dışındaki hedeflerde güneş kontrolleri uygulanmaz. Ses dosyaları
profile kopyalanmaz. Eksik ses paketi proje açılırken uyarı verir.

RTP kaydı yalnızca yazılabilir yerel dosya ve dizinde çalışır. Android'de
pakete gömülü veya salt okunur projeler için cihaz profilini kullanın.
Açılıştan sonra diskte değişen projenin üzerine yazılmaz. Önce profil
kaydedip projeyi yeniden açın. Sadece ana RTP belgesi yenilenir. Önceki
ana dosyanın tek yedeği `<dosya>.rtp.atmosphere.bak` olur. BIN ve shared
dosyaları aynı kalır. Yedeği geri yüklemek için Player ve Studio'da
projeyi kapatıp aynı yan dosyalarla eşleştiğini kontrol edin.

Python ve IPC için örnek işlemler aşağıdadır. IPC'de `player.operator`
metoduna aynı işlem adı ve `config` nesnesi verilir.

```python
op = rt.player.operator
op("atmosphere.profile_save", {"name": "Sisli sabah"})
print(op("atmosphere.profile_list")["profiles"])
op("atmosphere.profile_load", {"name": "Sisli sabah"})
op("atmosphere.undo")
```

`atmosphere.profile_save` aynı ad için `overwrite=true` ister.
`atmosphere.profile_delete` yalnızca `name` alır. `atmosphere.project_save`
için `confirm=true` ve `atmosphere.status` yanıtındaki tam `project` değeri
gerekir. `has_playback` doğruysa ayrıca `replace_playback=true` gerekir.
Bu işlemler kalite kaydı olan `atmosphere.save` komutundan bağımsızdır.

## Kalite ve maliyet

| Profil | Raster adımı | Boyut böleni | Interleave | RT adımı / sıçrama | Rüzgâr Hz | Saat güncellemesi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| low | 16 | 8 | 4 | 16 / 1 | 10 | 2 Hz |
| medium | 24 | 6 | 3 | 32 / 1 | 20 | 4 Hz |
| high | 32 | 4 | 2 | 48 / 2 | 30 | 4 Hz |
| ultra | 64 | 2 | 1 | 96 / 3 | her kare | 10 Hz |

İlk açılışta sahne profili korunur. Auto düşük güçte low, masaüstü dengeli
cihazda medium, üst sınıfta high seçer. Low yakın damlaları kapatır ve
hacimsel bulutu düşük çözünürlükte korur. Diğer profiller yakın yağış için
projenin tercihini kullanır. Gökyüzünü tamamen 2B çizme seçeneği eklenmedi.
Auto cihaz sınıfını kullanır, FPS hedefli dinamik ölçekleme yapmaz.
Custom profilinde Hz 0 her kare demektir. Çerçeve hızı üst sınırdır.

## Ortak komut yüzeyi

Player operatör servisi UI, IPC ve Player hostuna bağlı Python için ortaktır.
IPC yöntemi `player.operator`, parametreler `operation` ve `config`.
Python örneği aşağıdadır.

```python
rt.player.operator("console.open", {"page": "atmosphere"})
state = rt.player.operator("atmosphere.status")
rt.player.operator("atmosphere.apply", {"quality": "auto"})
rt.player.operator("atmosphere.save")
rt.player.operator("atmosphere.apply", {"hour": 17, "cycle": True, "day_minutes": 240})
rt.player.operator("atmosphere.undo")
rt.player.operator("atmosphere.reset")
```

Yalnızca apply dolu config alır. Geçersiz veya bilinmeyen alan komutu reddeder.
Status, düz ayarlarla birlikte nishita, resolved, can_undo, warning, saved_quality,
elapsed_s ve shelter_material_id döndürür. Geçersiz kayıtlar açılışta atlanır,
warning alanı kontrol edilmelidir. Oyuncu kayıtları yazılırken hata olursa
eski tercih korunur. Oyunun hava değerleri başka projelere taşınmaz.

- quality alanı scene, auto, low, medium, high, ultra veya custom. Özel bir
  bütçe alanı verildiğinde profil custom olur. Tamsayı steps 16–128,
  divisor 1–8, interleave 1–4, rt_steps 16–1024, rt_bounces 1–1024,
  wind_hz 0–120 ve boolean near_rain.
- hour 0–24, cycle boolean, day_minutes 1–1440, noon_azimuth 0–360, peak 1–90,
  sun_intensity 0–1000. Elle sun_elevation −90…90 ve sun_azimuth 0–360
  ile aynı komutta saat veya döngü başlatma verilmez.
- coverage 0–1 ve rain_mm_h 0–200 birinci bulut katmanında elle kontrole
  geçer. form mevcut atmosfer adlarını kabul eder, örneğin auto, rain, snow,
  hail. temperature_c −60…60 deniz seviyesi, wind_mps 0–60, wind_angle 0–360,
  lightning_per_minute 0–60 ve fog_density 0–0,1.
- surface none, wet, snow veya dust, amount 0–1. auto_surface açıksa
  yere erişen genel yağış su veya kar biriktirir. Yağış kesilince sıcaklıkla
  kuruma ve çözülme uygulanır. Bu görsel yaklaşım yerel su kütlesi simülasyonu
  yapmaz. Çatı koruması sahnede shelter_material_id tanımlı olmasını gerektirir.

## Lens ve kar örtüsü

F2 → Atmosfer → Lens sekmesinde **Yağışı takip et** seçeneği etkin perspektif
kameranın yağmur, kar ve buz efektini açar. Kaplama, çap (10–200 mm) ve
parasoley açısı (0–89°) bu oturumda kamera üzerinde tutulur. Ctrl+tıklama
ile değer girilebilir. Lens ayarları atmosfer profiline yazılmaz. Kalıcı kamera
varsayılanını Studio'da proje ile kaydedin. Lens kapalı başlarsa Vulkan
pipeline'ları ilk etkin karede yüklenir. Ortografik kamerada efekt çizilmez.

Python ve IPC aynı Player işlemlerini kullanır. IPC'de yöntem `player.operator`,
alanlar `operation` ve `config` olur.

```python
rt.player.operator("atmosphere.lens_set", {
    "enabled": True, "coating": "hydrophobic", "diameter_mm": 50, "hood_deg": 0
})
rt.player.operator("atmosphere.lens_clear")
rt.player.operator("atmosphere.lens_undo")
```

Boş ayar, bilinmeyen alan, geçersiz tür veya aralık reddedilir. Kaplama
`bare` veya `hydrophobic` olabilir. Temizleme mevcut suyu siler. Geri alma
aynı kameranın son panel ayarını geri getirir, damla geçmişini geri getirmez.
Diğer kamera düzenlemeleri bekleyen geri almayı geçersiz kılar. Etkin kamera
yoksa işlem hata verir. Durum yanıtında kamera varsa `lens_weather`,
`lens_camera`, `can_undo_lens` ve `lens_orthographic` bulunur.

`camera.sample_lens_weather` içindeki `sheltered` etkin lensin son çatı
örneğidir. 512×512 doğrusal yükseklik haritasının CPU kopyası bulunmuyorsa
veya kamera sınırların dışındaysa açık hava varsayılır. Çatı altında yeni
damla girişi kesilir, mevcut damlalar simüle edilir.

Yakın kar ve yağmur, her görünür tanenin dünya konumunda aynı çatı yüksekliğini
kontrol eder. Böylece kapıdan bakarken dışarıdaki yağış görünür kalır. İnce
yağış perdesinde her mesafe diliminin orta noktası kullanılır. Haritanın dışında
ve çatıdan yukarıda yağış serbesttir. Harita statiktir. Hareketli örtüler ve
üst üste katlar için ayrı hacim testi yapılmaz. Harita dokusu değiştirilince
veya UV dönüşümü değişince GPU kopyası yenilenir. Aynı doku yerinde yeniden
boyanırsa sahneyi yeniden yükleyin. Çevrimdışı kontrol
`python -B scripts/test/test_precip_shelter.py` ile yapılır.

Kar denemesi için Hava sekmesinde −8 °C, kar, 12 mm/h ve %80 bulut
örtüsü seçin. Birikme ve kuruma kapalıyken yüzeyi kar yaparak miktarı
0, 0,25, 0,5 ve 1 değerlerinde karşılaştırın. Otomatik birikimde yağış
kesilince örtü yavaş azalır. Yerel sıcaklık 0–2 °C arasında örtü eriyerek
ıslaklığa geçer. `ground_temperature_c` sahne sıfır kotundaki hava
sıcaklığıdır. Yüksek arazide yerel değer farklı olabilir. Miktar görsel
örtüdür. Yakın kar tanelerinin rüzgâr izi bir tane yarıçapından kısadır.
Yumuşak parlamaları sahne ışığına bağlıdır. Işıksız ortamda ışık üretmezler.

Çevrimdışı kontrol için `python -B scripts/test/test_player_weather_surface.py`
çalıştırın. Açık ve simülasyonu ilerleyen Player'da perspektif kameralı bir
test sahnesiyle `--live` ekleyin. Betik lens ayarlarını ve atmosferi geri
yükler. Önceki geri alma adımları ve damla geçmişi korunmaz.

## Yerel yüzey ve yağmur

F2 → Atmosfer → Hava → Yerel yüzey altında etkin alanın merkezi ve güncelleme
hedefi görünür. **Yüzeyi kaydet** bu oturuma bir kopya alır. Yürüdükten sonra
**Yüzeyi yükle** yalnızca dünya koordinatları hâlâ örtüşen açık hücreleri geri
getirir. **Yüklemeyi geri al** aynı kuralla son yüklemeden önceki alanı getirir.
Bu düğmeler RTP dosyasını değiştirmez. Yüzey kapatılırsa simülasyon temizlenir.

| Alan genişliği | Hücre | Hücre sayısı |
|---|---|---|
| 6,4 m | 10 cm | 64 × 64 |
| 20 m | 50 cm | 40 × 40 |
| 64 m | 2 m | 32 × 32 |

Alan CPU'da 10 Hz, düşük kalitede 4 Hz hedefiyle güncellenir. Kamera hareketinde
kesişen hücreler korunur. Yeni alanlar daha geniş haritadan veya genel hava
değerinden başlar. Katmanlar bağımsızdır. Yakın ayak izi ince alandan çıkınca
kaybolabilir. Su derinliği 0–12 mm aralığındadır. Yağmur girişi oyun zamanı için
hızlandırılmıştır. Düz zeminde yerel su cepleri için dünya konumuna bağlı
milimetrik yükseklik farkı yalnızca drenaja eklenir. Temas yüksekliği korunur.
Akış dört komşuya arazi yüksekliği ve su seviyesine göre
dağıtılır. Arazi yoksa referans yükseklik 0 m olur. Mesh üzerinde su akıntısı
görseldir. Araziye yakın yürüme adımları yerel kar örtüsünü ezer.

Yağmur denemesinde +8 °C, 12 mm/h, %80 bulut, yakın yağış ve ıslak yüzey
seçin. Yaklaşık 32 cm çapa ulaşan halkalar 5–9 m arasında söner.
Her temsili çarpmada üç damlacığın en yükseği şiddete göre yaklaşık
1,9–3,6 cm yükselir. Damlacıklar 0,18 saniye içinde yere döner. Sıçramalar
3–5,5 m arasında söner. Yağmur hızını 5 ve 40 mm/h arasında değiştirip
aynı rüzgârda yakın damlaların ve sıçramaların daha fazla savrulduğunu
izleyin. Raster yolda açıkta duran opak bir masanın üstünde de deneyin.
Komşu derinliklerden yüzey düzlemi kestirilir. Dik yüzeylerde ve silüet
kenarlarında sıçrama atlanabilir. RT sıçramaları araziyle sınırlıdır.
Sıçrama ve halka aynı temsili olayı kullanır. Çatı altında ikisi de kesilmelidir.
Yağış sıfırlanınca yeni halkalar durur. Birikintinin kuruması zaman alır.

RayFusion raster yolunda yakın kar, arazi üzerinde 5 cm aralıkla üretilen
üçgenlerden oluşur. Tam örtüde düz zemindeki kalınlık 8 cm'dir. Kamera
merkezinden 2,10–2,60 m arasında geometri araziye gömülür. Dışarıda mevcut
malzeme örtüsü sürer. Ana çizim ve etkinse derinlik ön geçişi aynı vertex
programını kullanır. Yeni geometri çarpışma, gölge haritası veya RT yapısını
değiştirmez. Low, RT, ortografik kamera, bulut geçişi kapalı veya eksik
shader durumlarında yalnız desteklenen yüzey gölgelendirmesi kullanılır.

Son 96 adım dünya konumuyla saklanır. RayFusion raster arazi üzerinde
2–2,6 m arasında ezilmiş geometriden normal ve renk izine geçilir.
Bu iz 6,8–8 m arasında söner. Yarım metrelik her bölgede son iki temas
gösterilir. Geri gelince saklanan temaslardan yakın geometri tekrar kurulur.
Otomatik birikimde −10 °C ve yere ulaşan 48,6 mm/h karla en derin
ezilmenin dolması yaklaşık 40 simülasyon saniyesi sürer. Erime bunu
kısaltabilir. Testte düz kar üzerinde 12 adım yürüyün, arkanıza dönün,
başlangıca geri yürüyün ve topuk profilinin geri geldiğini kontrol edin.

**Objelerde birikim.** Player, yakındaki görünür TriangleMesh nesnelerinin
yukarı bakan üst yüzeylerini 2,5 cm aralıkla örnekler. Her 10 cm hücrede
16 örnekten en az ikisi aynı üst katmanı desteklemelidir. İki komşuyu
bağlayan tek örnek dar çapraz kenarlarda da korunur. Komşu yüzeyler
temas ettiğinde farklı mesh veya malzeme sınırlarında birleşebilir.
Örtü 5,2–7 m arasında malzeme görünümüne geçer.
Tam örtüde rüzgâr ve konuma göre ortalama 5,5 cm kalınlık oluşur. Sıcaklık
ve kar miktarı shader içinde uygulanır. Kamera yaklaşık bir metre ilerleyince
alan yenilenir. Hareket kontrolü 0,4 saniyede, genel yenileme 5 saniyede
yapılır. Bu yöntem hareketli parçalarda gecikebilir. Çatı altı, araziye
10 cm'den yakın yüzeyler, cam, alfa maskeleri, ışık yayan
malzemeler, iskeletli ve geçici mesh'ler kapsam dışıdır. Bir mesh için
100 bin, alan taraması için 150 bin kaynak üçgen ve çizim için 4095 dörtgen
sınırı vardır. Sınırın dışında mevcut malzeme görünümü kalır. Dörtgenler
seçildikten sonra ortak köşelere aynı eğim atanır. Açık kenarlara üç
şeritlik bir dönüş eklenir. Tam örtüde kenar yaklaşık 2–3 cm dışarı taşar,
hafifçe sarkar ve desteğin içine döner. Çok ince kenarlar ve üst üste
gelen yüzeylerde alt katman kaybolabilir. En çok 512 hücrelik bağlı
gruplar çizim bütçesi dolarken bir bütün olarak değerlendirilir.
Kar, alttaki malzemenin UV ve normal haritasından bağımsızdır. Yakında
prosedürel normal ve pürüzlülük, doğrudan ışıkta yaklaşık difüz saçılma kullanır.

**Rüzgâr ve erime.** Düşey destek sabittir. Rüzgâr karın açıkta kalan
kısmını yana kaydırır ve eğime göre kalınlığı değiştirir. Arazi üzerindeki
yakın geometride 2,5 m altındaki engellerin rüzgâr altına 90 cm'ye kadar
ek kabarıklık yansıtılır. Etki çizim kopyasına uygulanır. İz kayıtları ve
erimeyle azalan kar miktarı korunur. Bu, zamana bağlı bir kütle taşıma
simülasyonu değildir. Obje karı kapatıldığında engel etkisi de kapanır.
Kontrol için aynı sandıkta 0 ve 16 m/s hızları deneyin, yönü 180 derece
çevirin. Kabarıklık karşı tarafa geçmeli, ayak izleri yerinde kalmalı.
0 ile +2 °C arasında yerel sıcaklık arttıkça geometrik örtü incelmelidir.

**Ölçüm.** Kararlı karda açıkta duran sandıklara veya araç kaputuna bakın.
Python ve IPC için aynı `player.operator` servisi üzerinden
`atmosphere.field_object_snow` işlemi yalnızca `{"enabled": true}` veya
`{"enabled": false}` alır. Alan etkin olmalıdır. Ayar yalnız o alanın ömrü
boyunca geçerlidir. `atmosphere.status` içindeki `surface_field` sonucunda
`object_snow_enabled` ve `object_snow_quads` bulunur. Sayı GPU'ya sunulacak
adayları bildirir. Kamera dışındaki örnekler de bu sayıya dahildir.
`python -B scripts/test/rt_object_snow_perf.py --live` açık Player'da aynı
kamerayla kapalı/açık/açık/kapalı ölçer. Her örnek zamanlama sayaçlarını
sıfırlar. Başlangıç ayarını geri yükler. `--baseline` ayarı değiştirmeden
tek pencere ölçer. Hareket sırasındaki alan üretimi için ayrıca
`atmosphere.object_snow.build` CPU süresini inceleyin.

Kontrol için arazi üzerinde −10 °C ve %100 örtü seçin. Otomatik birikim
kapalıyken birkaç adım yürüyüp alçak açıdan topuk, ön taban ve kenarları
inceleyin. Yüzeyi kaydedip yeni bir iz açın, geri yükleyince son iz silinmeli.
Otomatik birikimi açıp yağışı artırınca izler dolmalı. Çatı altında ve
araziden 32 cm'den fazla uzaktaki ayaklar zemine iz bırakmamalı.

Lens açıkken eski kar ve damlaların
6–12 saniye sonra daha hızlı azalmasını izleyin. Rüzgâr kaybı artırır.
Buz çözülene veya lens temizlenene kadar kalır.

Player raster yolunda yakın kar için kamera çevresindeki 32 m içinde
görüş yönü ve parlaklığa göre en fazla dört nokta veya spot ışığı seçilir.
Etki 18 m ve lambanın kendi menziliyle sınırlıdır. Işık kutusu, renk,
mesafe düşüşü ve spot açısı uygulanır. Ek gölge testi yoktur. Kapalı oda
ışıklarının dışarı taşmasını sınırlamak için etki kutusu kullanın.
Şimşeksiz gecede aynı kamerada bir renkli spotu açıp kapatın. Koninin
içindeki taneler renklenmeli. RT ve bu geçişi kullanmayan platformlar
güneş, ortam ve şimşek aydınlatmasını korur.

Python ve IPC aynı `player.operator` işlemlerini kullanır.

```python
status = rt.player.operator("atmosphere.status")
x, z = status["surface_field"]["center"]
cell = rt.player.operator("atmosphere.field_sample", {"x": x, "z": z})
saved = rt.player.operator("atmosphere.field_capture")
rt.player.operator("atmosphere.field_restore", saved)
```

Örnek sonucu `wetness`, `water_mm`, `snow`, `dust`, `height_m`, `covered`
ve `spacing_m` içerir. `snow_depth_m` yerel hücre kalınlığıdır. Eğim, sıcaklık
ve mesafe sönümü çizimde uygulanır. `track_relief` alt hücredeki bağıl ezilme
veya kabarmadır. `surface_field.snow_patch_ready` CPU paketinin hazır olduğunu
gösterir. Kayıt sürüm 1, merkez XZ ve 6720 adet uint32 hücreyi içerir.
Karda isteğe bağlı `tracks` dizisinde 4096 uint16 bulunur. Her sözcükte
X yönü önce artan dört adet 4 bit iz örneği vardır. Eski kayıtlarda bu
örnekler nötr kabul edilir. Boyut ve değer aralığı yazma öncesi denetlenir.
`surface_field.snow_trail_contacts` saklanan temas sayısıdır.
`tracks` ile birlikte isteğe bağlı `trail` en fazla 96 satır taşır.
Her satır dünya X/Y/Z konumu, birim yön X/Z ve (0, 0,8] aralığında kalan
bağıl derinliktir. Geçmişi olmayan kayıt geri yüklenirse geçmiş temizlenir.
Her hücrenin düşük bayttan başlayarak dört kanalı ıslaklık, su, kar
ve tozdur. Yükleme aynı sahnede kullanılmalıdır. Etkin olmayan alan, dışarıdaki
örnek, hatalı boyut, geçersiz kanal sözcüğü ve örtüşmeyen kayıt reddedilir.

Çalışan yeni Player'da salt okunur kontrol için
`python -B scripts/test/test_weather_field.py --live` çalıştırın.
`python -B scripts/test/rt_weather_benchmark.py --live --seconds 6` sabit
kamerayla kuru, yağmurlu ve karlı ayarları geçici uygular. Geri alma geçmişini
ve lens damlalarını etkileyebilir. Döngü ve zaman çizelgesi kapalı olmalıdır.
FPS ve CPU kapsamlarının yanında submit süresi alınır. GPU geçişlerinin ayrı
maliyeti için ayrıca GPU ölçümü gerekir.

## Katman ve fırtına komutları

Python ve IPC aynı `atmosphere.apply` işlemini kullanır. Örneğin tek geri
alma adımında fırtına ve ses açılabilir.

```python
rt.player.operator("atmosphere.apply", {
    "storm_preset": True, "lightning_per_minute": 8,
    "thunder_enabled": True, "thunder_gain": 0.75
})
```

| Alanlar | Aralık ve davranış |
|---|---|
| `cloud_base_m`, `low_base_m` | −500…20000 m |
| `cloud_thickness_m`, `low_thickness_m` | 10…15000 m |
| `cloud_type`, `low_coverage` | 0…1 |
| `low_enabled`, `valley_enabled` | Açık veya kapalı |
| `valley_fog`, `valley_lift`, `valley_strength` | Miktar ve yükselme 0…1, şiddet 0…10 |
| `storm_enabled`, `storm_column` | Fırtına sistemi ve kule için bağımsız anahtarlar |
| `storm_x`, `storm_z`, `storm_radius_m` | İlk hücre merkezi ±1000000 m, yarıçap 200…30000 m |
| `storm_intensity`, `ground_fraction` | Hücre şiddeti ve yere düşen yıldırım oranı 0…1 |
| `lightning_intensity` | 0…10000 |
| `thunder_enabled`, `thunder_gain` | Ses anahtarı ve 0…4 kazanç |

`storm_preset` yalnız komut olarak kullanılır. Aynı istekte açıkça verilen
değerler önceliklidir. Durum yanıtındaki `thunder_available` ses servisinin
varlığını, `lightning_layer` kullanılabilir katmanı gösterir. Kamera varsa
`observer_xz` ve `forward_xz` haritanın konumunu ve yönünü verir.

## RTP senaryosu

Aşağıdaki nesneyi `world.atmosphere.playback` bölümüne yerleştirin veya
atmosphere.apply komutunun config nesnesi olarak kullanın. Oynatma sırasında
RTP değiştirilmez. 128 anahtara kadar artan at_s değerleri 0 ile 86400 saniye
arasındadır ve ilk değer sıfırdan büyük olmalıdır. Alanlar önceki değerden
hedefe doğrusal ilerler. coverage, wind_mps, rain_mm_h, lightning_per_minute,
fog_density ve temperature_c anahtarlanabilir. Boş timeline durdurur.

```json
{
  "hour": 17,
  "cycle": true,
  "day_minutes": 360,
  "auto_surface": true,
  "timeline": [
    {"at_s": 300, "coverage": 0.66, "wind_mps": 5},
    {"at_s": 600, "coverage": 0.81, "rain_mm_h": 5},
    {"at_s": 1200, "wind_mps": 11, "rain_mm_h": 16, "lightning_per_minute": 4},
    {"at_s": 1500, "rain_mm_h": 8, "wind_mps": 7}
  ]
}
```

## Kabul

`python -B scripts/test/test_player_atmosphere_profiles.py --live` boşta
olan Player'da geçici bir profil ile yükleme, geri alma, ad çakışması ve
silme işlemlerini sınar. Projeye yazmaz. Test kopyasında panelden kayıt
yaptıktan sonra aynı betiği `--check-backup proje.rtp` ile çalıştırın.
Projeyi yeniden açıp saat, sis, fırtına ve ses düzeyini kontrol edin.

`python -B scripts/test/test_player_atmosphere.py` kayıt ve metinleri kontrol eder.
Yeni x64 Release Player'da sabit Nishita sahnesi açıkken dış terminalden
`python -B scripts/test/test_player_atmosphere.py --live --check-cycle` komutu
geçersiz yama, bulut katmanları, hücre, ses ayarları, düşük kalite, saat,
geri alma ve menü açılışını sınar. Sesin duyulduğunu ayrıca kontrol edin.
Hareketli senaryoda canlı test yalnızca durum şemasını denetler.

Dar ve geniş görünümde, %100 ve %150 ölçekte sekme ve düğme erişimini,
Tab ve okları, Ctrl ile sayı girişini, fare ve dokunmayla saat sürüklemeyi
kontrol edin. Aynı kamerada scene/low/high GPU süreleri ve
runtime.step.foliage_wind CPU sürelerini karşılaştırın. Yeniden açılışta
yalnız kalite tercihi kalmalıdır. Sabah ve akşam gölge yönünü, ufukta
ışığın sönmesini ve başka projeye geçince senaryo sıfırlanmasını doğrulayın.
