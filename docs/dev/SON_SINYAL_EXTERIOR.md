# Son Sinyal | Röle 07 dış dünya planı

## 13 Aralık 2026 — çalışma sahnesi

[RoadValley](../../RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_Highlands_RoadValley.rtp) 07 kapısı sabit açık, geçit 2,5 × 2,7 m. Rampadan girip sola dönerek eski başlangıç koridoruna ulaşılır. İlk Exterior kopyasındaki kapı kapalı kalır. Giriş öncesi üçlü yerel `local_assets/StationBeforeEntry_20261213` altında. `scripts/son_sinyal/station_route.py` bu özgün sürüme geçit ve görevleri uygular. Yeni RoadValley oturumunda `python -B scripts/test/probe_station_inside.py` dışarıdan eşiğe yürür ve görevleri kontrol eder.

### Gökyüzünde beneklenme — RoadValley

Kamera (31,36 / 1,43 / 17,65), yön (-0,0484 / 0,4969 / 0,8665), 1280×720. Alçak bulut zaten kapalı. Manuel vadi sisi açık (0,85, lift 0,05, güç 2). Yalnızca vadi sisini kapatmak açık gökyüzündeki noktaları giderdi. Raster gökyüzü artık yüzey geçişindeki gibi sis aralıklarının ortasını örnekliyor. İlk aralığın rastgele bir kısmı atlanmıyor. Üst bulut örneklemesi değişmedi.

14 yakalamada x=500..1049, y=10..274 alanında ardışık mutlak gri fark ortalaması (0..255) önce 0,729, sis kapalı 0,0004, düzeltmeden sonra sis açık 0,00002. Player yeniden açıldığı için bulut zamanı farklı. Kamera konum farkı yaklaşık 4 cm. Bu ölçüm yalnızca sabit açıdaki açık gökyüzünü kapsar.

### Üst bulutlar — ikinci geçiş

Raster gökyüzünde görüş ışını piksel merkezine, yürüyüş başlangıcı ve ışık örnekleri sabit yarım adıma alındı. Görünür üst bulut varsa geçmiş konumunu hesaplarken yakındaki sisin derinlik etkisi azaltılıyor. Rüzgâr ve bulut evrimi açık. Vulkan 1.1 ve 1.2 doğrulandı.

RoadValley 1280×720, konum (31,36 / 1,43 / 17,69), yaw 2,97347 ve pitch 0,44 radyan. Kapsama 0,34, çözünürlük böleni 4, interleave 2, adım 32. Bulut saati test başlangıcında 37,73 ve 38,00 s. 24 yakalama, x=600..989, y=10..379, ortalama görüntüde Sobel büyüklüğü / 8 > 0,85. Kenarlardaki ardışık mutlak gri fark ortalaması sis açıkken 0,469 → 0,361 ve kapalıyken 0,253 → 0,193. Bu fark doğal hareketi de içerir. Hareketli kamera ve diğer hava koşulları ayrıca sınanmalı.

### İç maliyet — Release Player, 1280×720

Batıya bakan kamera yaklaşık (24,35 / 1,65 / 3,10). Süreler yakalama kapalıyken ölçülen GPU ortalamaları. Geçici A ve B kopyaları kapı açılmadan, C kapı açıldıktan sonra hazırlandı. Orijinal iç mekân ve bina dış kabuğu her kontrolde yerinde kaldı.

| Sahne | Kare ms | Gölge atlası ms |
|---|---:|---:|
| A, tam peyzaj | 25,27 | 18,61 |
| B, arazi ve dağıtılmış nesneler kapalı | 4,20 | 0,29 |
| C, arazi açık, dağıtılmış nesneler kapalı | 4,45 | 0,27 |
| Yoldan yürüyerek giriş, tam peyzaj | 25,60 | 18,70 |
| Aynı kamera, vadi sisi kapalı | 24,13 | 18,69 |
| Vadi sisi ve bulut katmanları kapalı | 23,38 | 18,73 |

Güneş gölgesini tek başına kapatınca A'da atlas 16,89 ms kaldı. İç nokta ışıklarının gölgeleri de sırayla kapatıldığında atlas işi sona erdi. MaterialPreviewShadow.cpp içinde scatter grupları güvenilir sınır testine alınmıyor. Öncelik rüzgâr payı içeren örnek sınırlarıyla ışık etki alanı dışında kalan grupları hem önbellek imzasından hem çizimden çıkarmak. İkinci hedef kapalı hacimlerde vadi sisinin yüzeylere karışmasını önlemek. Aerial perspective bağımsız olarak kapatılmadı.

### 07 geçidi ve hareketli robot — TAA 16

`raster_taa.comp` ham derinlik için RGBA16F adımını kapsayan 0,00050 tolerans kullanıyor. Logaritmik derinlikte göreli fark değerlendirilir. Önceki model verisi yoksa kamera ile geri izdüşüm yapılır. Rengi değişen kenarlarda komşu hareket farkı geçmişin ağırlığını azaltır. Yeni açılan yüzeyler mevcut 3×3 renk örnekleriyle yumuşatılır. Vulkan 1.1 ve 1.2 için glslc ve spirv-val geçti.

RoadValley, batıya bakış, 1280×720, 30 yakalama. Ardışık yakalamalarda gri değeri 10/255 üzerinde değişen piksel oranı. İlk ve son kamera konumları yaklaşık 5 cm farklı.

| Bölge | Önce | Son |
|---|---:|---:|
| 07 tabelası | %21,394 | %0,245 |
| Kapı üst çerçevesi | %28,667 | %0,028 |
| Sol duvar | %0,124 | %0,000 |
| Yakın kasalar | %0,003 | %0,002 |

160 yakalamalık devriyede sola dönüşte palet hizasında kısa bir iz hâlâ seçiliyor. Devriye fazları eşlenmedi. Robot için sayısal iyileşme oranı yok. Sonraki kontrolde hareketli gölge ile yüzey geçmişini ayrı karşılaştır. Bu son değişiklik dış mekânda uzak bitki ve sis sınırlarında yeniden sınanmadı.

Temizlik öncesi `scripts/test/test_son_sinyal_exterior.py` birebir bayt karşılaştırmasında ss_cell_17 kaydında durdu. Exterior ve RoadValley'de ana iç grupların tamamı mevcut. RoadValley'nin ilk 140 dönüşümü aynı. Üç farklı kayıtta ölçülen en büyük mutlak fark ss_cell_17 için 1,19 × 10⁻⁷, ss_sentry ve ss_sentry_east için 5,96 × 10⁻⁸. Test değiştirilmedi ve geçmiş sayılmadı. Dört projenin dokularının BIN sınırları ve ilk 239 kuralın eşleşmesi ayrıca doğrulandı.

12 Aralık 2026. İlk hedef, servis yolundan bakınca ana vericinin, yük girişinin
ve kuzeydeki soğutma bloğunun tek bakışta ayırt edilebildiği bir dağ istasyonu.
Oyuncu yük avlusundan yaklaşık 40 metre ötede başlar. Anten kuleleri uzak yön
işareti, turuncu servis kapısı yakın yön işaretidir.

![Arazi ve avlu planı](SON_SINYAL_SITE.png)

## İlk inceleme sahnesi

[Son_Sinyal_Exterior.rtp](../../RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_Exterior.rtp)
yerel bir çalışma kopyasıdır. Aynı klasördeki BIN, SHARED, `exterior/` ve
istasyonun mevcut ses dosyalarıyla kullanılır. Karakter (32, −0,18, 43)
noktasında yük kapısına bakar. Yük kapısı şu anda kapalı bir cephe parçasıdır.
Bu kopyada dışarıdan iç görevlere geçiş henüz yoktur. Ana oyun sahnesi ve
VFX kopyası değişmedi.

- Kaynak `E:/height_maps/gaea/Height_map_2k.png`, 2048² tek kanallı 16 bit.
  Ana sırt kuzeye döndürüldü. 512² örnek hem görsel yüzey hem Jolt yükseklik
  alanında kullanılabilecek şekilde seçildi. Yükseklik farkı 115,69 m.
  Yol eksenindeki en yüksek örnek eğimi %4,93. Ufuk halkası görseldir,
  oynanabilir sınırın dışında fizik zemini yoktur.
- Splat dosyası sırasıyla yosun, kaya, turba ve çakıl taşır.
  `boreal_moss_channels` paleti ve yerel taş dokusu katmanlara işlendi.
  `relay_sat.png` gömülü temel renk haritasıdır. Canlı SatMap düğüm grafiği
  kurulmadı. `relay_grass.png` yerleşim maskesini saklar. Çim konumları RTP
  içindeki `ss_ext_verge` grubuna sabitlendi. Araziyi değiştirince yeniden
  dağıtım gerekir.
- 31 çim, 399 Rumex ve 12 göknar sabit konumlarda. Üretici dört GLB'yi
  `x64/Release/assets/vegetation` altından okur. Geometri ve dokular RTP
  yan dosyalarında saklanır. Yerel model kayıtlarında **SALE FORBIDDEN**
  yazıyor. Ticari sürüm öncesi hakları doğrulayın veya modelleri değiştirin.
- 11 yeni grup 114.748 üçgen içerir. 512² arazi ayrıca 522.242 üçgen üretir.
  Bu sayılara çoğaltılmış örnekler ve iç mekân dahil değildir.
- Nishita güneş yüksekliği 13,5°. Arazi ve cephe normal haritalı.
  PC incelemesi Full modunda. Rüzgâr iklime bağlı, iğnelerin iki yüzü
  dengelendi. Yakında gövdeyi sabit bir referansla karşılaştırarak yana
  yürüyün. Dal silüetinin dönüp dönmediğini raster ve RT'de kontrol edin.
- Yağmur 3,6 mm/saat, kuzeyde bir sabit fırtına hücresi var. CC0 rüzgâr
  ve yağmur döngüleri atmosferden beslenir. İç ortam döngüleri ve tekrarlı kanal
  ve ark sesleri bu kopyada sessiz. Gök gürültüsü atmosfer saatini izler.
  Yeni Player ile 60 saniye çalıştırın. `world.cloud_stats` içinde saatin
  ilerlediğini ve `audio.status` içinde `thunder_runtime.seen_count` artışını
  kontrol edin. Çakmadan sonra mesafeye göre gecikmiş tek ses beklenir.

## Yüzey koruması ve rüzgâr

`exterior_shelter.bake_roofs` dünya koordinatlarındaki düz konum ve indeks
dizilerinden en üst yüzeyi çıkarır. Bu kopyada yalnızca çatı ve yük girişi
grupları kullanılır. Bina değişince haritayı yeniden üretin. Hareketli nesneler
bulundukları noktada örnek alır. Hareketli çatılar haritayı güncellemez.

512² doğrusal PNG, 64 × 64 m alanı 12,5 cm aralıkla kaplar. Ayrı veri
malzemesinin roughness dokusunda R düşük, G yüksek bayttır. B işareti 73.
Kod 0 açık, diğerleri için yükseklik metre cinsinden kod / 128 − 128.
UV ölçeği alanın tersi, ofset eksi başlangıç × ölçektir. Harita dışı açık.
6,5 cm tolerans çatı yüzeyinin kendisini koruma dışında tutar. PNG iki
bayt yükseklik taşır ama RGBA8 açılırsa ilk mip 1 MiB tutar.

Studio Python ile `rt.world.set_clouds(shelter_material_id=slot)`, IPC ile
`world.set_clouds` ve aynı adlı tamsayı parametre kullanılır. `world.get_clouds`
değeri döndürür. −1 kapatır. 0…65534 aralığında mevcut bir malzeme gerekir.
Kesir ve geçersiz numara hata döndürür. Malzeme ID değişirse yeniden bağlayın.
Sahnedeki `Weather / Overhead heights` malzemesi bu amaçla ayrılmıştır.
Doku erişilemezse Vulkan harita içinde yüzey kaplamasını atlar. Geçersiz
GPU slotunda tüm yüzey tepkisi kapanır.

Koruma Vulkan raster ve Vulkan RT yüzeylerindeki ıslaklık, kar ve toz içindir.
Android Vulkan 1.1 raster aynı shader yolunu kullanır. CPU ve OptiX klasik
genel kaplamayı sürdürür. Havadaki damlalar ve sesin bina içinde sönümlenmesi
bu haritayı kullanmaz. Yüzey ıslaklığı elle 0,38 değerindedir.

Rüzgâr 1,2–16 m/s arasında 1,4 s tepkiyle yükselir. 4,2 m/s için beklenen
kazanç 0,061, önceki sabit değer 0,27 idi. Yağmur genel yere erişen yağış
oranını 0,7 s tepkiyle izler. 3,6 mm/saat için 0,104 beklenir. Bu değerler
mikser öncesidir. Çam eğilmesi 1°, otsu örtü 10° ile sınırlıdır.

Güncel Player'da sahne açıkken `python -B scripts/test/test_son_sinyal_exterior.py --live`
harita bağlantısını ve iki kazancı okur. Yük kapısı önündeki sundurmanın
altı kuru, ilerideki avlu ıslak görünmeli. Raster ve RT modlarını karşılaştırın.
Studio'da rüzgârı 0 ve 12 m/s yapıp sesi ve eğilmeyi birlikte kontrol edin.

## Üretim ve kontrol

Depo kökünden `python -B scripts/son_sinyal/exterior.py` ile üretilebilir.
Yerel sahne yardımcıları, NumPy, OpenCV ve Pillow gerekir. `--procedural`
yükselti PNG'sine ihtiyaç duymaz. `--replace-study` mevcut inceleme kopyasını
yeniden yazar. Elde düzenlediğiniz sahnede kullanmadan önce kopya alın.
Matplotlib ile `python -B scripts/son_sinyal/exterior_map.py` planı yeniler.

```powershell
python -B scripts/test/test_son_sinyal_exterior.py
python -B scripts/test/test_son_sinyal_sector.py RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_Exterior.rtp
```

İki test geçti. Kaynakla aynı 179 iç geometri kaydı, gömülü doku verileri,
239 kural ve 38.509 erişilebilir iç hücre doğrulandı. Toplam 277 gömülü doku var.
Çatı haritası ve rüzgâr animasyonu öncesindeki raster ölçümünde 256 karede GPU ortalaması 10,98 ms, p95 11,58 ms.
Yeniden açılış 10,12 s sürdü. İlk kare 3,70 s, oyun kurulumu 2,39 s,
malzeme yükleme (GPU) 1,13 s. Ayrı ölçümde hazır RTHM verisinden arazi ağı
bir kez 6–8 ms içinde doldu. 34 boya yüzeyinin hazırlığı önceki denemelerde
1,66–2,96 s tuttu. Ölçümler farklı koşullarda alındığı için toplanmamalı.

## Uygulama sırası

1. **Ölçü ve koruma.** RTP8 düz geometri ve dünya matrislerinden dış sınırları
   çıkar. Ana sahne ve VFX kopyasını koru. Aynı klasörde ayrı bir
   `Son_Sinyal_Exterior.rtp` üret. İç görevler, animasyonlar, atlaslar ve sesler
   korunacak. İlk sürüm dış mekân incelemesi için ayrı bir başlangıç kullanır.
2. **Arazi.** Yerel PNG'lerden vadisi okunaklı, kırpılmamış bir yükselti alanı
   seç. 512 × 512 m alanda alçak servis platosu ve güneyden kıvrılan bir yol
   oluştur. Ölçek ve yol eğimi metre cinsinden denetlensin. Kaynak yoksa
   sabit tohumlu prosedürel sırtlar kullanılabilsin. Uzak ufuk ayrı maliyetle ölçülsün.
3. **Dış kabuk.** Zemini sıfır kabul et. Batı servis koridoru, doğu yük
   salonu, kuzey yönetim halkası ve aralarındaki alçak bağlantıların farklı
   yüksekliklerini koru. Çatı üstüne halka yönlü röle çanağı, kafes direk,
   bakım korkulukları ve soğutucular ekle. Kapı açmadan önce iç çarpışma,
   görev sırası ve dışarıdan geri dönüş ayrı ayrı sınanacak.
4. **Yüzey ve bitki.** Yükseklik, eğim ve yola uzaklıktan kaya, toprak,
   ot ve servis zemini ağırlıkları çıkar. SatMap ve splat aynı koordinatları
   paylaşsın. Çim dağılımı duvar, yol, kayalık ve dik yamaçları dışlasın.
   Ağır ağaçları ölçümden sonra yakın örnekler ve uzak LOD olarak dene.
5. **Atmosfer ve maliyet.** Önce PC'de dış cephe, avlu ve sırt bakışlarında
   aynı kamera ve çözünürlükte boş arazi, mimari, çim ve sis maliyetlerini
   ayrı kaydet. Kare zamanı, düşük yüzde birlik FPS, VRAM ve üçgen sayısını
   karşılaştır. Ardından hacimsel kaliteyi seç. Android için daha seyrek
   bitki, düşük arazi çözünürlüğü ve uzak silüet seçeneklerini koru.

## Kabul

- Kaynak dosyalar değişmemeli. Yeni sahne kendi RTP, BIN ve SHARED dosyaları
  ile açılmalı. Çalışma anında E sürücüsüne bağımlılık olmamalı.
- İç döşemelerden arazi çıkmamalı. Avlu ve güzergâh kesintisiz yürünebilmeli.
  Yol ekseninde hedef eğim en çok %8. Ağırlıkların toplamı piksel başına 255.
- İki robotun devriyesi, 239 kural, 34 boya yüzeyi ve iç mekân rotası korunmalı.
  Canlı kabulde girişe yürüyüş, zemin teması, kapı ve duvarların arkası,
  uzak ufuk, gölgeler ve gece okunurluğu ayrı kontrol edilmeli.
