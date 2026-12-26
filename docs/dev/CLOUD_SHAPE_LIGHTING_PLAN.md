# Katmanlı ve fırtınalı gökyüzü için uygulama planı

## 1. Ortak yoğunluk ve görünüm

24 Aralık 2026 — İlk shader değişiklikleri uygulandı. 19 çevrimdışı kontrol
geçti. 13 masaüstü ve 5 Vulkan 1.1 varyantı derlendi ve spirv-val ile
doğrulandı. Kaynak ve çalışma dizinlerindeki 31 dosya derleme çıktılarıyla
eşleşiyor. Görsel kabul ve GPU ölçümü bekliyor.

- Kümülüs profilini API'deki 0,5 değerine taşı. 1/3 stratokümülüs,
  2/3 eski saf kümülüs ve 1 fırtına uçlarını koru. Hava haritası
  yerel türü değiştirmeye devam etsin.
- Normal konvektif çekirdekte ince aşınmayı yumuşakça azalt. Taban,
  taç ve silueti koru. Fırtına kolonunda örs ve kule ayrıntısını ayır.
- Hacim üretiminde kulelerin üst kabarcıklarını yuvarla ve yan lobları
  çevreye dağıt. Aynı tohum ve yaş aynı şekli vermeli. Mevcut mesafe
  sınırları, atlas, gölge ve sorgu yolları korunmalı.
- Üretim modunda üst ve alt optik kalınlığı kullanarak bulut tepeleriyle
  tabanlarını ayır. SDF normalini, sis ışığını ve referans taşınımını koru.
- Çevrimdışı profilleri, doku okuma bütçesini ve ilgili SPIR-V dosyalarını
  doğrula. Bu aşamada C++ derlemesi, yeni ayar veya RTP dönüşümü yok.

## 2. Görüntü ve süre karşılaştırması

PC x64 Release, RoadValley, geçici ayarlar. Kayıtlı sahnede normal katmanlar
kapalı. Başlangıç durumunu al, sahneyi kaydetmeden sonunda geri yükle.
Önceki ve yeni shader setlerinde kamera, tohum, saat ve pozlamayı sabitle.
Hacim üretecini karşılaştırırken atlası temiz başlangıçtan yeniden kur.

1. Açık gökyüzü, stratus, fair_weather_cumulus, scattered, katmanlı fırtına,
   tek hücreli kolon ve aynı hücrenin SDF sürümünü ayrı ölç.
2. Yerden, taban hizasından ve üstten bak. Güneş yükseklikleri 10° ve 45°.
   Düz taban, ayrık kubbeler, kule yanları, örs, açık gölge ayrıntısı ve
   arkadan aydınlatmada yanmayan kenarları kontrol et. Sis ve yağışı ilk
   ölçümde kapat, sonra açarak ufuk ve yağmur geçişlerini kontrol et.
3. 1080p, aynı çözünürlük bölücüsü, aynı interleave ve 64 adım. 120 kare
   ısınma ve 300 kare ölçüm, üç tekrar. Sabit kamera ve yatay dönüşte
   toplam GPU, cloud_raster, cloud_scene, resolve, gölge ve hacim üretimini
   mevcut sayaçların izin verdiği ayrımda p50/p95 olarak kaydet.
   Üst üste binen sayaçları toplama. Oluşturma sıçramasını ayrıca raporla.
4. Kabul için katman bandı, kesik kule, tekrarlanan lob dizisi, titreşim,
   gölge kopması veya belirgin iz olmamalı. Medyan ya da p95 %5'ten fazla
   kötüleşirse profil, şekil ve ışığı ayrı ayrı ölç. Bu eşik proje hedefidir.

## 3. Ölçüme bağlı sonraki adımlar

1. Güneş sorguları baskınsa iki yakın örnek ve uzak optik kalınlık için
   düşük çözünürlüklü 3B önbellek dene. Üretim, bellek ve geçersiz kılma
   maliyetini toplam süreye kat. Hızlı güneş, rüzgâr ve zaman atlamasını sına.
2. Normal kümülüsler için ortak SDF uygulandı. Uzak mesafe LOD kararını
   ölçümden sonra ver. Kamera, gölge ve yoğunluk sorguları tutarlı kalmalı.
3. Android ve yetersiz bellek için prosedürel katman yolunu koru. Yeni
   kontroller gerekirse ortak servis, script ve IPC testleri birlikte gelsin.
   C++ ve bağlama değişikliklerini önce panoda ayır, tek derleme turunda topla.

### 24 Aralık · Uzak güneş örneklerini paylaşma deneyi

3B önbelleğe geçmeden önce aynı ışın üzerinde paylaşım için küçük bir
deney hazırlandı. Yalnızca `cloud_raster.comp` için
`-DRT_TEST_CLOUD_FAR_SUN=1` ile etkinleşir. Varsayılan kapalı.
İlk 280 m'deki üç sorgu her adımda yenilenir. Sonraki dört sorgunun
optik kalınlığı aynı aralıktaki en fazla 64 m uzaktaki bir sonraki dolu
adıma aktarılır. Yalnızca birincil, sis dışı, güneşli ve T > 0,35 olan
altı örnekli düzende geçerlidir. Boş adım veya katman geçişi kaydı siler.

- İdeal çiftte 14 yerine 10 güneş yoğunluğu sorgusu var. Bu sayı GPU
  kazancını göstermez. Keskin uzak gölge sınırında sentetik testte gerçek
  optik kalınlık 5,24 iken önceki değer 0 kalabiliyor.
- Vulkan 1.2 ve 1.1 açık/kapalı derlemeleri spirv-val doğrulamasından
  geçti. Kapalı çıktılar dağıtılmış shader'larla aynı. Toplam 24 test geçti.
- RoadValley Player'da kümülüs ayarı ve mevcut raster shader yeniden
  yüklemesi doğrulandı. Görüntü yanıtında image_base64 yoktu. Studio tekrar
  kullanıma girdiği için A/B süreleri alınmadı. Deney dağıtıma açılmadı.
- Sonraki boş GPU penceresinde A/B/B/A sırasıyla sabit kamera ve hareketli
  ufuk karşılaştırması yap. Güneşin önünden geçen ince kulelerde hatalı
  aydınlık bant oluşursa paylaşımı açma. Her koşulda varsayılanı geri yükle.

### 24 Aralık · Normal kümülüs SDF hacimleri

PC Vulkan'da etkin, pozitif kapsama ve sönüme sahip, gruba ve fırtına rolüne
bağlanmamış katmanlar için otomatik. Tür 0,38–0,50 aralığında SDF'ye
geçer, 0,50–0,67 aralığında tam etkilidir, 0,80'de eski profile döner.
Fırtınaya yaklaştıkça hücre ve etek ağırlıkları özgün biçimi geri getirir.
`volumes.enabled` fırtına kutularını yönetmeye devam eder. Normal kümülüs
için yeni proje ayarı yoktur.

Tek 128³ RGBA16F yuvanın RGB kanalları üç ayrı hacim taşır. Alfa −1
üretimi işaretler. Yatay yön, boy, rüzgâr, gelişim ve aşınma örnekleme
sırasında uygulanır. Aynı hava alanı kamera, gölge, yağış ve yoğunluk
sorgularında kullanılır. Kaplama sınırı korunur. Bükülmüş uzaklık, boşluk
atlamak için metre cinsinden güvenli bir adım sağlamaz.

Mevcut fırtına atlasında boş son yuva varsa yeniden kullanılır. Atlas
istenmemişse 16 MiB ayrılır. Dolu atlas, yetersiz bellek, eksik üretici
ve Android için katman yolu korunur. Fırtına sayısı bütçeyi doldurduğunda
oluşabilecek ani biçim değişimini canlı testte kontrol et.

**Kontrol** — 29 çevrimdışı test ve rtapi başlık kontrolü geçti. Üretici
ifadelerinin 128³ CPU örneklemesinde üç tepe 0,590 / 0,785 / 0,973 oldu.
Yan yüzler ve üst yüz boş kaldı. 18 SPIR-V varyantı doğrulandı, 31 dosya
derleme çıktılarıyla eşleşti. C++ ve canlı görüntü doğrulaması bekliyor.

**x64 Release sonrası** — Studio ve Player üzerinde RoadValley ayarlarını
kaydetmeden `world.apply_cloud_preset` ile `fair_weather_cumulus` seç.
`world.cloud_stats` (Python ve IPC) içindeki `backends[].volumes` için
`cumulus_slot=0`, `cumulus_ready=true`, `live_slots=0` beklenir.
Ready üretici ve atlas kapasitesini bildirir. Texel içeriğini doğrulamaz.
İlk üretimden sonra yalnız rüzgârla `repaints_total` artmamalı. Stratus
ile `cumulus_slot=-1` beklenir. Fırtına ve normal katmanın birlikte olduğu
durumda `boxes` yalnız fırtınaları içermeli. Tüm yuvalar dolduğunda
kümülüs katmanı görünür kalmalı ve `cumulus_slot=-1` olmalı.

### 24 Aralık · 3B güneş önbelleği ve uzak mesafe

İlk uygulama PC RayFusion gökyüzü geçişinde. Fırtına kolonu varsa onu,
yoksa ilk etkin sıvı katmanını kapsar. Diğer katmanlarda, sis, geometri
önündeki atmosfer ve referans RT yolunda doğrudan örnekleme korunur.
Önceki iki adımlık paylaşım deneyiyle birlikte çalışmaz.

- 48 × 12 × 48 adet float, cihaz başına 108 KiB. Yatay aralık 256 m,
  merkez dünya ızgarasına sabitlenir. Düşey aralık seçili katmanın
  kalınlığına göre değişir. Kamera yönü değişince yeniden üretim gerekmez.
- İlk 280 m için üç yakın sorgu korunur. Altı adımlı güneş yürüyüşünde
  sonraki üç sorgu ve uzak sorgu için ızgaradaki optik kalınlık kullanılır.
  Sekiz komşuda fark 0,35 + 0,25 × en düşük değeri aşarsa veya konum
  ızgara dışındaysa dört sorgu yerinde hesaplanır. Bu kontrol hücre
  köşeleri arasındaki çok ince gölgeleri garanti etmez.
- Alan, ızgara merkezi, güneş yönü, yeterli rüzgâr sürüklenmesi (8 m),
  evrim, fırtına zamanı, atlas üretimi ve shader yenilemeleri kaydı
  geçersiz kılar. Bir tam dolum 110.592 temel yoğunluk sorgusuna kadar
  çıkar. Sık yenilenen fırtınada ve seyrek gökyüzünde kazanç ölçülmeli.
- Ayrı shader girişi yok. Aynı cloud_raster pipeline'ında n=0 dolum,
  n=1..4 yürüyüş. Compute bariyerleri önceki okumaları ve yeni yazıları
  sıralar. Binding 7, raster için kar ve lambalardan sonra genişletildi.
  Sahne geçişi yalnız lamba sonuna kadar görür. Android, eski C++ ve
  ek bellek ayrılamayan cihazlarda 384 baytlık raster görünümü önbelleği
  devre dışı bırakır.
- Normal katmanda pikselin dünyadaki genişliği ayrıntı boyutunun 0,6–1,4
  katına çıkarken ince erozyon azalır. Bu eşiğin üzerinde ayrıntı okumaları
  atlanır. Ana SDF kalır. Fırtına kolonu açıkken bu sadeleştirme kapalı.

**Toplu x64 Release kontrolü** — Kümülüs SDF ile aynı derlemede Studio
ve Player. Önce sabit gündüz, sonra 256 m sınırında kamera geçişi,
gün doğumu, rüzgâr ve fırtına dene. Yakın ve uzak ufukta çizgi, gölge
sızıntısı, aydınlık sıçraması ve siluet büyümesini kontrol et. Kar yağışında
yerel lambalar korunmalı. Dolum ve tekrar kullanım karelerini ayrı ölç.
Vulkan 1.1 ve 1.2 SPIR-V doğrulandı. C++ derlemesi ve GPU ölçümü bekliyor.

**Son denetim tamamlandı (24 Aralık, Antigravity)** — Kar ve yerel lamba
sınırları (`m_cloudRasterFrameBuf`: 384 B başlık → `surface::Packet` →
`ObjectSnow` → 320 B `SnowLocalLights` = `sceneBytes` → 108 KiB ışık
ızgarası; `cloud_scene` yalnız `sceneBytes`, `material_preview_frag` ve
`snow_patch.vert` alt sınır denetimli, sıfır çakışma), önbellek yenileme
ve uzak mesafe `farLod` (0,6–1,4 pürüzsüz geçiş) doğrulandı. `CloudLightGrid.h`
ve `VulkanDeviceClouds.cpp` sıkılaştırıldı: güneş ufuk altındayken
(`sunDir[1] <= -0.1f`) veya etkin 0..3 bulut katmanı yokken boş bariyer/dispatch
atlanır, `destroyCloudRaster()` `lightGrid.valid` sıfırlar, boyut kontrolü
`sceneBytes + gridBytes` alt sınırını doğrular ve ABI `static_assert`'leri
eklendi. Shader değişmedi; tüm çevrimdışı kontroller geçti.

## Canlı sınama (Claude, 24 Aralık, Studio 21:12 / Player 21:13, RoadValley)

Test: `scripts/test/rt_test_cumulus_sdf_ipc.py`; Studio ve Player PASS. Çevrimdışı beş denetim PASS.

| Gök | Studio 1680×945 `cloud_raster` ort/p95 ms | Player 1920×1080 |
|---|---|---|
| fair_weather_cumulus | 1,11 / 1,21 | 1,19 / 1,36 |
| overcast_stratus | 1,57 / 1,76 | 1,69 / 1,77 |
| storm | 19,4 / 26,2 | **24,8 / 29,5** |

- Rüzgâr hacmi yeniden boyamıyor. Işık önbelleği açık/kapalı: kümülüste 1,15 / 1,10 ms, fırtınada 19,3 / 16,8–21,3 ms. Ölçüm oynaması içinde, yani KAZANÇ GÖRÜLMEDİ.
- 256 m ızgara adımını geçerken (250 → 261 m, 1 m adım) gökte sıçrama yok. Güneş 45°, 10°, 3°: kümülüs temiz.
- **AÇIK 1:** fırtına 16 ms bütçesini tek başına aşıyor.
- **AÇIK 2:** uzak fırtına kulesinde ince yatay ve dikey şeritler; önbellek kapalıyken de aynı, yani önbellekten gelmiyor.
- BAKILMADI: `volumes.enabled` fırtına ile kümülüs birlikte, karda yerel lambalar, hareketli titreme (yalnız duran kareler ve 1 m adımlar).
- Kapalı gökteki dik çizgi bu plandan değildi: `cloud_noise.comp` karo eki, düzeltildi.

### 25 Aralık · B1–B3, etkin kaynaktan ayrı yamalar
- [B1](WEATHER_POST_COST.patch) Kar 8 mm/sa, 1080p ölçümünde 4,7 ms'nin 3,0–3,4 ms'si cloud_scene. Zamansal çözme ayrı geçişte. Sis, tane ve perde için ayrı sayaç yok. 518.400 yarım çözünürlüklü aday var, derinlik kenarları tam çözünürlükte kalır. Yakın taneler gökte de görünür, boş karoyu yalnız derinlikle elemek hatalı.
- Perde tek başınaysa 5 gök + 1 yer LUT okuması, tam yağışta tabandan ≥450 m aşağıda örnek başına 1 adet 3B okuma, etkisiz pikselde 1 HDR yazımı kalkar. İç 2×2 grupta komşu adayları 10→8. Yakın menzil içinde perde zaten sıfır adım. Dal ayrışması ve derleyici optimizasyonu kazancı sınırlayabilir.
- [B2](CLOUD_STORM_COST.patch) Bağlı fırtınada görünür adım en çok 1 kamera + 7 güneş + 2 ortam sorgusu. Tek cloudDensity çağrısında 3×3 bölge incelemesi → en çok 1×3. Zarfın 9×4 lobunda hücre başına tek karekök. 200.000 sentetik hücrede 126.871 erken eleme, en büyük fark 0. Gerçek GPU oranı bilinmiyor. Kazancı gösterilemeyen ışık ızgarasının üretim yolundan çıkarılmasını öneriyorum.
- [B3](CLOUD_STORM_STRIPES.patch) N=2, hareketsiz kamera, sıfır sürüklenme. Yenilenmeyen satır ve sütunlarda komşu fazın 1,25σ sınırı ince tepeleri bastırıyor. 96² alanda exp(−((x−48)/1,1)²) ve y karşılığı, 640 kare, sıfır geçmiş, iç 76² bölgede en büyük hata 0,41829→0,000051 altında. Sabit dalda 9+5 yerine 1 geçmiş okuması. Duruş sonrası iz riski ve gerçek kuleyle bağlantısı canlı kontrol bekliyor.
- Üçü birlikte git apply --check geçti. Kaynak ve SPV değişmedi. Uygulama sonrası ilgili shader'ları doğrula, RoadValley'de B1 ≤2 ms ve B2 <16 ms hedeflerini ayrı ölç. B3 için N=1/2, sabit, rüzgârlı ve dönüşten duruş karşılaştır. N=1'de kalan şeritler için ışın adımlarını incele.

### 25 Aralık · B4, 3B ışık önbelleğinin kaldırılması
- [Yama](REMOVE_CLOUD_LIGHT_GRID.patch) masaüstünde cihaz başına 108 KiB alanı, dolum geçişini ve ızgara okumalarını kaldırır. Güneşin uzak örnekleri doğrudan hesaplanır. SDF, uzak LOD ve kar lambaları korunur. Net hız farkı ölçülmedi.
- Tek başına ve B1–B3 ile uygulanabilirlik ve çevrimdışı kontroller geçti. Etkin kaynak değişmedi. Uygulamadan sonra toplu x64 Release ile eşleşen shader setini doğrula ve RoadValley'de fırtına, kar lambaları ve uzak silueti karşılaştır.
