# Son Sinyal yoğun peyzaj ölçümü — 13 Aralık 2026

## Yerel projeler ve geri yükleme

[RoadValley](../../RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_Highlands_RoadValley.rtp) çalışma sahnesi olarak kaldı. Aşağıdaki eski ölçümlerde geçen 5M, 10M, 25M, 50M, NearWindM, NoTreesM, Road, RoadBare, RoadMist ile MediaProbeCamera ve MediaProbeVideo artık yerel arşivde. 33 dosya SHA-256 ile kontrol edildi. Ortak kaynaklar, sesler, medya, eski yedekler ve üreticiler korundu.

Depo kökünde `python -B local_assets/SonSinyal_20261213.py` arşiv listesini verir. Örneğin `python -B local_assets/SonSinyal_20261213.py Son_Sinyal_Highlands_Road Son_Sinyal_Highlands_RoadBare` iki projenin RTP, BIN ve SHARED dosyalarını geri yükler. Farklı içeriğin üzerine yazmaz. ZIP tekrarlanan veriyi tek kopya saklar. Geri yükleyici ve ZIP yereldir, Git'e dahil değildir.

Üretim sırası Exterior → 10M → Road → RoadValley. highland_road.py çalıştırmadan önce 10M, highland_cloud.py veya highland_valley.py öncesinde Road gerekir. RoadValley'yi yeniden üretmek mevcut sahne düzenlemelerini silebilir. Highlands testlerinin beşi arşiv öncesi geçti. Tekrarı için dokuz Highlands denemesini birlikte geri yükleyin. Yerel projeler eksikken testler atlanabilir.

## Ekran dışındaki güneş ve ladin sınırı

RoadValley 720p, TAA 16, (39,0808 / 1,43 / 15,0352), yaw 1,8788383, pitch 0,21, rüzgâr 4 m/s, genel sis 0,01, yağış 30,3 mm/saat. Güneş x=1378, sağ kenarın 98 piksel dışında. Kamera ışını skyline geometrisini 340 m sonra kesiyor. Önceki ekran kenarı geçişi görünürlüğü tekrar 1'e yaklaştırıyordu. cloud_scene artık görünürlüğü kanıtlanamayan diskin ileri saçılım tepesini söndürüyor. Ortam ve dağınık dolgu ışığı korunuyor. Bu yaklaşım engellenmemiş ekran dışı güneşi de zayıflatabilir. Gerçek mesh görünürlüğü için sis geçişine son güneş kaskatı erişimi gerekir.

raster_taa sabit kamerada karışık siluetlerin renk geçmişini ve farklı derinlikteki iki yüzeyin log mesafesini filtreliyor. raster_post aynı kodlanmış yüzey derinliğini kullanıyor. 18 görüntülük dizilerde [1190,1279) × [203,330) bölgesinde 10/255 üzeri parlaklık farkı oranı %5,12 → %0,79–1,45. Aynı bölgede ortalama gri 173 → 106–112. Kamera çevrilip geri getirildiğinde de iyileşme sürdü. Bulut fazları bağımsız, hareket boyunca hayaletlenme ölçülmedi. Vulkan 1.1 ve 1.2 doğrulandı.

## Vadi sisinde ekran kenarı (önceki deneme)

RoadValley 720p, konum (34,0925 / 1,43 / 13,7194), yaw 1,983849, pitch 0,06. Güneş (1259,201) pikselinde ve ışın 341 m sonra dağa çarpıyor. cloud_scene.comp içindeki geçiş 0,88 NDC'de başlıyor ve örtülü diske burada %81,5 görünürlük veriyordu. D32 kontrolü artık ekran içinde tam ağırlıkta. Ekran dışında örnekler diskin çapını koruyarak kenara taşınıyor ve arazi ufkuna geçiliyor. Ekran dışı mesh görünürlüğü hâlâ yaklaşık.

Güneş merkezindeki 20×21 gri ortalaması 255 → 113. Önceki shader ile vadi sisi kapalıyken 107. Yeni shader, yaw 2,12 → 1,97 aralığında güneş merkezi x 1112 → 1277 iken 119 → 108. Merkez ekranın 24 ve 52 piksel dışındayken kenardaki ortalama 166 ve 164. Vulkan 1.1/1.2 doğrulandı.

## Islak yol, gölge sınırı ve uzak dağ

RoadValley, 1280×720, TAA 16, kamera (30,1164 / 1,43 / 32,098), yaw 2,90454, pitch 0,03. Güneş 26° azimut, 13,5° yükseklik, şiddet 17. Genel sis 0,01, manuel vadi sisi 2, bulut örtüsü 0,82. Karşılaştırma sırasında rüzgâr, yağış, şimşek ve otomatik ıslanma kapalı. Islaklık 1 ile kuru durum karşılaştırılır. Normal kullanıcı ayarı 4 m/s, 30,3 mm/saat, 3,6 şimşek/dk, otomatik ıslanma açık.

Mevcut Player ve yeni shader, sabit kamera, 18 gri yakalama. Ardışık görüntülerde 10/255 üzeri fark oranı yakın yolda [565,714) × [488,641) %0,196 → %0,033–0,073. Yol kenarında [618,688) × [410,451) %1,17 → %1,05–1,26. Uzak bitki sınırında [587,653) × [349,386) %6,28 → %6,73–8,51. Bulut fazı ve ortalama parlaklık değişti. Uzak sınırda iyileşme doğrulanmadı. Kuru referansta üç bölgede de oran %0,01 altında.

exterior.py içindeki ss_ext_skyline üçgenleriyle çevrimdışı kesişim kontrolünde (32 / −0,22 / 36), (33 / −0,22 / 39), (35 / −0,22 / 42) yol noktalarından güneşe ilk isabet 313,45 / 310,44 / 303,10 m. Eski son kaskatın ışık tarafı 60 m. Yeni son kaskat sahne sınırına göre en çok 1024 m'ye uzar. XY ve yakın kaskatlar aynı. Önceki ışık tarafı düzleminin ötesindeki engeller son kaskattan yakın alıcılara da uygulanır.

### 13 Aralık x64 Release Player doğrulaması

RT_SHADOW_DISTANT_CASTERS=0 ve varsayılan ile ayrı oturumlar. Kamera farkı yaklaşık 3 cm. Sabit ıslak sahnede 13,5° → 42° → 13,5° güneş sırası, her açıda 18 görüntü. Alçak güneşte yakın yolun ortalama gri seviyesi 206–211 → 54, yol kenarında 10/255 üstü fark oranı %1,41–1,60 → %0, uzak bitki sınırında %6,58–7,38 → %0. Yüksek güneşte yakın yol 57 → 57. Normal yağış ve rüzgâra dönünce uzak sınır %0, yol kenarı %0,018. Hareket halinde kaskat geçişleri ayrıca sınanmalı.

Yakalama kapalı, sınırsız hızda 2 saniyelik GPU ölçümleri. Yağışlı kare 16,75 → 16,83 ms, shadow_atlas 3,75 → 3,74 ms. Yağışsız ıslak kare 11,99 → 11,97 ms, shadow_atlas 3,78 → 3,72 ms. Bu örneklerde belirgin bir maliyet artışı yok.

## Dağın arkasındaki güneş ve vadi sisi

RoadValley, güneş yüksekliği 13,5°, azimut 26°, genel sis 0,01, yağış 30,3 mm/saat, rüzgâr 4 m/s. Kamera yaklaşık (30,116 / 1,43 / 32,094), yaw 2,943855 ve pitch 0,1475. Sadece genel sis kapanınca dağ üzerindeki parlaklık 255/255 kaldı. Vadi sisi de kapanınca 57/255 oldu.

Raster gökyüzü ve yüzey sisinde güneş yönünde yerel yükseklik haritası taranıyor. Yüzey geçişinde ayrıca D32 üzerinden güneş diskinin görünürlüğü ölçülüyor. Güneş kapanınca ileri saçılım tepesi sınırlanıyor. Bu ekran tabanlı yaklaşım görüş dışında yalnız arazi haritasına dayanır. Gölge atlasından her sis noktasına ayrı görünürlük hesaplamaz. Islak yolun malzeme yansıması ve genel sis ayrı kalır.

cloud_scene 8×8 grupta 4×4 öncü örnek kullanır. Derinlik farkı %2,5 veya 5 cm toleransını aşarsa bağımsız hesap yapılır. Yakın yağış, yağış hacmi ve şimşek sırasında tam çözünürlük korunur. Vulkan 1.1 ve 1.2 için cloud_scene ve cloud_raster birlikte güncellendi.

720p aynı bakışta 8 bit gri ortalaması güneş konumunda 253,5 → 132,1, uzaktaki ladinde 187,8 → 84,3. Hareketli bulut fazları eşlenmedi. Islak yoldaki parlama devam ediyor. Yağışsız istasyon yönünde 1080p açık/kapalı/açık 18,36 / 15,32 / 18,38 ms. Önceki +3,12 ms ile yeni +3,06 ms arasında güvenilir kazanç yok. 720p post aşaması açık 1,62 ve kapalı 0,22 ms. Toplam 720p sürelerinde diğer aşamalar değişti. Örnek paylaşımının tek başına etkisi ayrıştırılmadı.

## Yağışsız manuel vadi sisi ve bulut titremesi

RoadValley yeniden açıldığında manuel sis doğrulandı. Rüzgâr 4,2 m/s, yağış ve genel sis sıfır. Yalnız fog_enabled açık, kapalı, açık olarak değiştirildi. 720p'de 12,70 → 14,19 ms (+1,49 ms), 1080p'de 15,36 → 18,48 ms (+3,12 ms). Her pencere 1,5 saniye.

`python -B scripts/son_sinyal/highland_valley.py` yerel Road sahnesinden RoadValley üretir. Yenilemek için `--replace` kullanılır. Yağış, fırtına, şimşek ve genel sis kapalı. Üst bulut korunur. `local_weather` içinde fog_manual açık, fog_strength 2, valley_fog 0,85, valley_fog_lift 0,05, post_rain_mist 0 ve arazi uygunluğu açık.

Shader sonrası kontrollü karşılaştırma RoadMist üzerinde yapıldı. İstasyon yönü, TAA 16, bulut çözünürlük böleni 4, interleave 2, genel sis, yağış hızı, şimşek hızı ve rüzgâr sıfır. Üst bulut her ölçümde açık. Sıra kapalı, vadi, alçak bulut ve tersi. Değerler iki adet 1,4 saniyelik pencerenin ortalama GPU kare süreleri. İki sisin optik yoğunluğu eşitlenmedi.

| Çözünürlük | Sis kapalı | Vadi | Alçak bulut |
|---|---:|---:|---:|
| 720p | 12,93 ms | 14,29 ms | 17,59 ms |
| 1080p | 16,32 ms | 19,55 ms | 26,30 ms |

1080p post aşaması sırasıyla 0,43 / 3,35 / 8,18 ms. Vadi sisinde ana ek yük, geometriye kadar tam çözünürlükte hacim hesabı. TAA sonrası bu geçişte ilk adımı rastgele atlamak yerine vadi sisi aralığının ortası örnekleniyor. Ağaç kenarlarında katı yüzey katkısı TAA gökyüzü payıyla ağırlıklandırılıyor. Bu örnekleme değişikliği yalnız cloud_scene için etkin.

720p sabit kamera, her ayar için 12 gri görüntü, ardışık yakalamalar arasında mutlak fark. Sol ladinde (x 220–313, y 55–209) rüzgârsızken 15/255 üzeri fark oranı vadi sisinde %3,914 → %0,260, alçak bulutta %5,458 → %1,641. Sis kapalı son referans %0,178. Bulutta (x 650–999, y 15–117) 4,2 m/s rüzgârla düşük ekran hareketinde geçmiş ağırlığı artırılınca ortalama fark 0,446 → 0,126. Bölen 2 ile 0,092, cloud_raster 1,12 → 1,50 ms. Animasyon fazı ve yakalama aralığı birebir aynı değil. Hareketli kamerada iz kalması ayrıca kontrol edilmeli.

## Alçak stratus ile hacimsel sis

Yerel `Son_Sinyal_Highlands_RoadMist.rtp` için `python -B scripts/son_sinyal/highland_cloud.py` kullanılır. Mevcut RoadMist kopyasını yenilemek için `--replace`, yüksek pus seçeneği için ayrıca `--ridge` gerekir. Road ile aynı dizinde .bin ve .shared yan dosyaları, ortak arazi dosyaları ve highland_road_splat.png gerekir. İlk katman 1050 m'de kaldı. İkinci katman açılıp 1500 m'den aşağı indirildi. Genel sis 0,0016, rüzgâr 4,2 m/s, diğer sahne ayarları sabit.

Full, sabit giriş kamerası, sınırsız kare hızı, görüntü yakalama kapalı. Her çözünürlükte sıralama Road → yol sisi → yüksek pus → yüksek pus → yol sisi → Road. Değişim sonrası yaklaşık 1,1 saniye bekleme ve 2,1 saniyelik ölçüm. İki turun ortalama GPU süreleri.

| Ayar | 720p ms | 1080p ms | 1080p cloud_raster ms | 1080p post ms |
|---|---:|---:|---:|---:|
| Road | 14,03 | 17,61 | 1,47 | 1,59 |
| Yol sisi | 19,35 | 28,58 | 4,33 | 9,89 |
| Yüksek pus | 17,42 | 25,54 | 4,16 | 7,01 |

Yol sisi tabanı −1 m, kalınlık 38 m, örtü 0,93, sönüm 0,014/m. Yüksek pus tabanı 4 m, kalınlık 54 m, örtü 0,96, sönüm 0,023/m. İki görünüm karşılaştırılıyor, yalnız yüksekliğin etkisi ölçülmedi. İnce katmanlarda taban düzensizliği sıfır. Yoğunluk hava alanına ve bakış yönüne göre değişebilir.

Vulkan rasterda cloud_scene.comp opak yüzeylere kadar tam çözünürlükte hacim örnekler. Maliyeti post süresine dahildir. 1080p yol sisinde 10,97 ms farkın yaklaşık 8,30 ms'si bu aşamada görüldü. Özellikle koyu ağaç siluetlerinde kumlanma var. Özel hava koşullarında kullanılması, normal oynanışta düşük maliyetli genel sisin korunması önerilir.

## Genel sisin ek GPU maliyeti

Road, Release Player, Full, başlangıç kamerası sabit, atmosferik perspektif açık, rüzgâr 4,2 m/s, görüntü yakalama ve kare sınırı kapalı. Her çözünürlükte yalnız fog_density değiştirildi. Sıra 0 → 0,01 → 0,03 → 0,03 → 0,01 → 0. Her değişimden 450 ms sonra sayaçlar sıfırlandı, 1,55 saniye sonra GPU ortalamaları okundu. Her hücre iki pencerenin ortalamasıdır.

| Sis | 720p toplam ms | 720p post ms | 1080p toplam ms | 1080p post ms |
|---|---:|---:|---:|---:|
| Kapalı | 14,534 | 1,390 | 19,619 | 3,198 |
| 0,01 | 14,773 | 1,415 | 19,530 | 3,263 |
| 0,03 | 14,495 | 1,413 | 19,743 | 3,285 |

1080p yoğun sis farkı +0,124 ms. Kapalı iki turun toplam GPU süreleri 19,514 ve 19,723 ms. 720p toplam süre yoğunlukla düzenli artmadı. Post aşaması sis dışında başka işlemleri de içerir. Bu sahnede genel sisin ek maliyeti küçük. Atmosferik perspektif zaten açık olduğu için bu ölçüm tüm atmosferi devre dışı bırakmanın kazancını veya yerel hacim sisinin maliyetini göstermez.

## Yoğun sis ve hareketli kamera

Road, 1280×720 Full, TAA 16, rüzgâr 0, ilk konumdan hedef (31,39848 / 1,72553 / 42,25781). 15 IPC yakalaması, gölgeli siluet x=[291,413), y=[80,335). Ardışık gri seviye farkı 15/255 üstü olan piksellerin oranı ölçüldü.

| Sis yoğunluğu | Önce | Sonra |
|---|---:|---:|
| 0,01 | %1,18 | %0,33 |
| 0,03 | %0,75 | %0,075 |
| 0,10 | %0,73 | <%0,001 |

Yoğunluk arttıkça kontrast da azalır. Yeni sis hesabı daha yakın mesafeleri etkilediği için fark yalnız TAA kazanımı olarak yorumlanamaz. Ortak atmosfer örnekleyicisi ilk 62,5 metrelik aralık dahil, ışık geçirgenliğini optik derinliğe göre hesaplar. Hem Vulkan RT hem raster çıktıları derlendi. Canlı test yalnız PC raster Player'da yapıldı.

TAA gökyüzünü önceki kamera açısına geri yansıtır ve dalın göreli hareketini kontrol eder. Hareketli katman geçişinde yeni renk ağırlığı yükselir. 10 metreden uzak yüzeylerde dal ve arkasındaki yamaç arasında da sis geçmişi tutulur. Kamera dönüşü denendi ancak iki koşunun başlangıç açıları farklıydı. Hareket izi tamamen giderildi denemez.

Player sis kaydırıcısı 0–0,10 aralığında logaritmik ayara geçti. Sıfır sisi kapatır. Çalışan eski sürümde aynı değerler player.operator üzerinden atmosphere.apply ile kullanılabilir. Kaydırıcı için PlayerAtmosphereUI.cpp artımlı derlemesi gerekir.

## Sis ve gökyüzü sınırı — önceki Full HD ölçümü

Road, Full, gerçek 1920×1080, TAA 16, bulut ayarları sabit. Kamera (32 / 1,43 / 43), hedef (31,39848 / 1,72553 / 42,25781). Gölgeli siluet x=[437,620), y=[120,503). Her koşulda 13 IPC ekran örneğinde ardışık gri seviye farkı 15/255 üstü olan piksel oranı. Hareketli ölçüm gerçek dal hareketini de içerir.

| Sis yoğunluğu | Rüzgâr m/s | Önce | Sonra |
|---|---:|---:|---:|
| 0 | 0 | %0,21 | %0,20 |
| 0,0016 | 0 | %9,78 | %1,01 |
| 0,0016 | 4,2 | %9,55 | %0,78 |

TAA rengi biriktirirken son işlem yalnız o karenin derinliğini kullanıyordu. Dal ile gökyüzü aynı pikseli sırayla kapladığında sis aniden değişiyordu. Yeni raster TAA, gökyüzü oranını ve son yüzey derinliğini RGBA16F geçmişindeki alfa kanalında kodlar. Son işlem iki sis sonucunu bu orana göre karıştırır. Normal derinlik tamponu ve gölge atlası değişmez. Üç shader birlikte dağıtılmalıdır. Vulkan 1.1 ve 1.2 SPIR-V doğrulandı. Çevrimdışı kontrol için `python -B scripts/test/test_raster_sky_history.py` çalıştırılır.

Yavaş dönüşte aynı bölgenin değişimi %10,70 → %8,80. Hareket arttıkça karışım güncel örneğe döner. Bu yöntem yaklaşık bir düzeltmedir. Hızlı açılan yüzeylerde iz riski, çok yakın geometri (derinlik < 0,99), FSR, RT ve mobil cihazlar için aynı iyileşme doğrulanmadı.

Ekran yakalama kapalı, sis 0,0016, rüzgâr 4,2 m/s, başlangıçta istasyona bakan sabit kamerada 1080p → 720p → 1080p GPU süreleri 18,14 → 12,39 → 16,38 ms. Atlas 3,52 → 3,32 → 3,52 ms. 1080p ana geçiş iki turda 6,77 ms, son işlem 3,40 ve 1,64 ms. Bu ölçüm toplam sahne maliyetidir.

## Yeni Player ve yol peyzajı — 13 Aralık

Kullanıcının yeni Release Player derlemesiyle Full 720p, otomatik derinlik, cadence 0 ve aynı başlangıç noktasında 50M ölçüldü. Kaskat elemesi açıkken GPU 33,303 ms, atlas 6,481 ms, yaklaşık 482 gölge çizimi. RT_SHADOW_SCATTER_RANGES=0 iken GPU 52,426 ms, atlas 23,745 ms, 211 çizim. Daha fazla küçük komutla çok daha az gölge işi yapıldı. Bunlar tek bakış noktasında kısa pencereler. Rüzgâr mesafesinin tek başına kazancı bu karşılaştırmadan çıkarılamaz.

Road ve RoadBare aynı 10M ağaç yerleşimini (81 köknar, 71 çam), 21 taşı, ilk iki çim grubunu, zemini, .shared ve .bin verilerini kullanır. Dağlara kaya eklenmez. Taşlar başlangıcın 20 m çevresinde yedi bitki cebindedir. Road sürümü 4.565 ek bitki ve 2.736.041 nominal üçgen içerir. Yeni türler yabani ot, kuzukulağı, mor çiçek ve ikinci eğrelti otudur. Şimşir LOD4 oldu. Zemin için aynı klasörde highland_road_splat.png gerekir. Bu dosya Player raster görünümündeki dikey örnekleme yönüne göre üretildi. Diğer görüntüleme yolları doğrulanmadı.

10M çıktıktan sonra depo kökünde çalıştırılacak komutlar

```powershell
python -B scripts/son_sinyal/highland_road.py --manifest
& 'C:/Program Files/Blender Foundation/Blender 5.3/blender.exe' --background --factory-startup --disable-autoexec --python-exit-code 1 --python scripts/son_sinyal/highland_fbx.py -- docs/dev/.captures/highland_road/manifest.json docs/dev/.captures/highland_road
python -B scripts/son_sinyal/highland_road.py
```

720p Full sabit başlangıç kamerası, 4 saniyelik pencereler. Road 12,660 ms, RoadBare 11,992 ve 11,133 ms. Atlas 3,257 ve yaklaşık 2,62 ms. CPU rüzgâr adımı 0,717 ve 0,261 ms. Bitkilerin yaklaşık 0,7–1,5 ms GPU farkı bir aralıktır. Yol kenarında 29 pikselde katman ağırlığı taşması ölçümden sonra düzeltildi ve toplamların 255 olduğu doğrulandı.

### Full HD ince dallar

Road, 1920×1080 gerçek render, Full, hedef (31,39848 / 1,72553 / 42,25781). Her koşulda 18 IPC yakalaması. Gölgeli siluet x=[437,620), y=[120,503), güneş alan dal x=[687,758), y=[263,636). Yakalamalar arasında mutlak gri seviye farkı 15/255 üstü olan piksel oranı. Kamera dönüşünde her örnekten önce 0,00036 radyan yatay adım uygulandı. Bu değerler gerçek hareketi ve değişen örnekleme zamanını da içerir. Saf titreme metriği değildir.

| Koşul | Gölge TAA kapalı | Gölge ilk TAA | Gölge son TAA | Güneş kapalı | Güneş son TAA |
|---|---:|---:|---:|---:|---:|
| Sabit, rüzgârsız | <%0,01 | %10,20 | %9,62 | <%0,01 | %2,00 |
| Sabit, 4,2 m/s | %20,46 | %10,22 | %9,52 | %41,03 | %1,59 |
| Yavaş dönüş, rüzgârsız | %27,83 | %11,26 | %10,70 | %56,63 | %2,43 |

surface_coverage.h sabit 0,5 eşiği, sunCascadePcf sabit filtre kullanıyor. Bu yollarda rastgele eşik bulunmadı. Son raster_taa.comp durağan, karanlık bölgelerde önceki parlaklığın bir kısmını sınırlı süre koruyor. Renk sınırları korunuyor. Gölge atlası değişmedi. En belirgin kalan sorun gökyüzü önündeki koyu siluetler. Genel TAA değişikliği nedeniyle başka sahnelerde karanlık geçişlerde iz riski kontrol edilmeli. Vulkan 1.1 ve 1.2 doğrulandı ve kuruldu.

## İlk ölçüm sahnesi

Yerel `RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_Highlands_50M.rtp` yanında .rtp.bin ve .rtp.shared gerekir. Exterior değişmedi. Bridge'den 17 FBX varyantı, Release bitki kütüphanesinden White_Fir ve Pinus ponderosa kullanıldı. Kaynak vegetation klasöründe GLB yoktu. 50M sürümü yola ve tesis girişine boşluk bırakarak 406 köknar, 360 çam, 4.366 yer örtücü, çalı ve çiçek ile 229 kaya ve taş ekler. Yerel üretilen dosyalar Git dışında tutulur.

Depo kökünden yeniden üretim için yerel Bridge kütüphanesi, Exterior yan dosyaları, Release ağaçları, Python, NumPy, OpenCV ve Blender gerekir. Komutlar mevcut Highlands çıktılarını yeniler.

```powershell
python -B scripts/son_sinyal/highland_assets.py
& 'C:/Program Files/Blender Foundation/Blender 5.3/blender.exe' --background --factory-startup --disable-autoexec --python-exit-code 1 --python scripts/son_sinyal/highland_fbx.py -- docs/dev/.captures/highland_bake/manifest.json docs/dev/.captures/highland_bake
python -B scripts/son_sinyal/highlands.py
python -B scripts/son_sinyal/highland_controls.py
python -B -m unittest discover -s scripts/test -p test_highland.py
```

## Player, 1280 × 720, Full

Başlangıç kamerası (32, 1.43, 43), hedef (31.79047, 1.43, 42.0222). TAA açık, RT_SHADOW_CASCADE_DEPTH=1, RT_SHADOW_CASCADE_CADENCE=0. İlk ölçüler köknar ve TAA düzeltmelerinden önce, sabit kamerada yaklaşık dört saniyelik pencerelerde alındı. Bütçe, eklenen mesh üçgen sayısı ile örnek sayısı çarpımlarının toplamıdır. Görünür üçgenler, yalnızca statik yük veya doğrudan GPU sayacı olarak yorumlanamaz.

| Ek yük | Toplam örnek | GPU ms | p95 ms | Gölge atlası | Ön derinlik | Ana geçiş |
|---|---:|---:|---:|---:|---:|---:|
| 5M | 2913 | 10,705 | 11,444 | 3,268 | 1,288 | 3,400 |
| 10M | 3440 | 15,645 | 17,085 | 6,008 | 2,245 | 4,878 |
| 25M | 5057 | 32,059 | 32,730 | 14,089 | 5,396 | 9,619 |
| 50M | 7717 | 48,563 | 48,946 | 22,616 | 8,792 | 14,360 |
| 50M ağaçsız | 6951 | 12,629 | — | 4,038 | 1,769 | 4,083 |
| 50M son malzeme ve TAA | 7717 | 49,194 | 50,320 | 22,578 | 8,769 | 14,542 |

- 766 ağacı çıkarmak kare başına yaklaşık 36 ms, yalnız atlas tarafında 18,6 ms kazandırdı. Geometri ve alfa maliyetlerinin ayrı payları henüz ölçülmedi.
- 50M için derinlik kopyasını kapatmak gölge çizim sayısını 203'ten 363'e çıkardı, atlas 22,525 ms kaldı. Balanced atlası 22,051 ms, Performance 14,854 ms. Toplamları 47,817 ve 40,150 ms.
- Rüzgâr sıfırlandığında son karede yüklenen örnek sayısı 7323'ten 26'ya indi, atlas 22,607 ms kaldı. Normal rüzgâr CPU adımı ortalama 0,803 ms. NearWindM sabit başlangıç konumuna göre 640 ağacın hareketini keser, atlas 22,526 ms ve yükleme 7323 kaldı. Aynı mesh grubundaki yakın örneklerin güncellenmesi tüm grubu etkileyebiliyor.
- İlk hedef kaskat başına gereksiz ağaç çizimlerini elemek. Sonrasında uzak ağaçlar için silueti koruyan sade gölge meshleri denenebilir.

## İnce yüzeyler

White Fir GLB'deki sıfır normal ölçeği ve sıfır specular rengi korunuyor. İğne yapraklarında saydam kenarlara yakın renk aktarıldı, parlak uçlar ve mip kenarları koyulaştırıldı. Alfa maskesi değişmedi. Güneş gören uzak tepelerde açıklık kalabiliyor.

Raster cutout eşiği surface_coverage.h içinde sabit 0,5. Jitter ile örnek noktası değişir. TAA yakınsama sayacı 1 olsa bile RasterTaa.cpp önceki rengi kullanabilir. Yeni raster_taa.comp sabit, yüksek kontrastlı ve yönlü gradyanı zayıf ayrıntılarda mevcut 3×3 örnekleri ve daha uzun renk geçmişini kullanır. Tüm raster görüntüyü etkiler. İnce desenlerde yumuşama ve hareket sonrası iz kontrolü gerekir.

25M, aynı son malzeme, hedef (31,39848 / 1,72553 / 42,25781), 22 IPC ekran örneği, gri düzey farkı 15/255 üstünde olan pikseller, x=[180,450), y=[60,330). Rüzgâr 4,2 m/s iken oran %8,44 → %6,13, durgun havada %9,08 → %6,51. Bunlar ardışık ekran yakalamaları, her GPU karesi ölçülmedi. İlk malzeme düzeltmesinde TAA ve rüzgâr kapalı kontrol %0 verdi. Vulkan 1.2 ve 1.1 SPIR-V doğrulandı ve Release'e kopyalandı.

## İlk derleme öncesindeki karşılaştırma planı

Mevcut Player yukarıdaki ölçümlerde yeni C++ kodunu içermiyordu. Studio ve Player /Zs ikişer dosyada geçti. x64 Release Player ile aynı sahne ve kamerada her seçenek için ayrı süreç açıp aşağıdaki komutları çalıştır. Kamera oynarsa ölçümü tekrarla.

```powershell
python -B scripts/test/probe_highland.py
python -B scripts/test/probe_highland.py --calm
python -B scripts/test/probe_shadow_dirty_reasons.py --player
```

- Full kalitede RT_SHADOW_SCATTER_RANGES=0 ile varsayılanı karşılaştır. Pahalı gruplarda kaskat kutu testi sonrasında en fazla %25 örnek ve 64 kesintisiz aralık kalırsa yalnız bunlar çizilir. Sınırları aşan gruplar eski yola döner. Kamera yürüyüşünde eksik gölge ve geçişleri izle.
- RT_FOLIAGE_DISTANCE_WIND=0 ile varsayılanı karşılaştır. Kamera yatay mesafesi 22 m'ye kadar tam, 45 m'de sıfır. Atmosferi izleyen, kaynak profilli, kalıcı CPU gruplarında geçerli. GPU deformasyon yolu korunur.
- RT_SHADOW_CASCADE_DEPTH tanımsızken 128 statik çizim veya kaskat kenarının karesi kadar opak üçgen eşiği kullanılır. 0 kapalı, 1 zorla açık. Eşik bir tahmindir. Yeni maliyeti hem Exterior hem Highlands üzerinde doğrula.
