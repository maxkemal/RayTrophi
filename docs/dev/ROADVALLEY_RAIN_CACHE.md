# RoadValley bulut, sis ve yağmur performansı · 15 Aralık 2026

## Son durum

PC x64 Release Player, Vulkan, RoadValley.rtp, 1280×720, tek fırtına hücresi.
**8 m güneş geçirgenliği paylaşımı ve seçici temporal filtre (C) kalıcı.**
Bulut geçmişi 320×180, kare başına 160×90 yeni örnek, 64 adım korundu.

| Kalıcı değişiklik ve test koşulu | GPU sayacı | Önce → sonra (ms) | Toplam GPU süresi (ms/kare) |
|---|---|---:|---:|
| 8 m paylaşım, sabit kamera, rüzgâr ve şimşek kapalı | `cloud_scene` | 5,655 → 5,303 (−%6,2) | 23,518 → 23,397 |
| 8 m paylaşım, sabit kamera, 7,9 m/sn rüzgâr ve 4 şimşek/dk | `cloud_scene` | 6,341 → 5,963 (−%6,0) | 24,965 → 24,611 |
| Seçici filtre, hareketli kamera, 3,22° güneş, 8 m paylaşım iki sürümde de açık | `cloud_raster` | 3,038 → 3,029 | 19,487 → 19,208 |

Son satır iki değişikliğin birlikte çalıştığı kamera turunu gösterir.
Farklı kamera ve hava koşullarındaki satırlar toplanamaz. Sayaçlar ilgili
geçişin tamamını ölçer. Sis, yağmur bantları, damla çizimi ve filtrenin
ayrı ayrı maliyetleri bu tablodan çıkarılamaz. Filtre için ölçülebilir
ek maliyet görülmedi. 0,009 ms farktan hız kazancı sonucu çıkarmıyoruz.

**Görüntü kalitesi.** Hareket sırasında ufuktaki ardışık parlaklık farkı
%19,5, en sert değişimleri izleyen P95 değeri %14,1 azaldı. Küçük bulutlar
biraz yumuşadı ve bazı sıçramalar sürdü. Durunca belirgin kalıcı iz görülmedi.
8 m paylaşım kapalıyken de ufukta sıçramalar görüldü. Paylaşımın kendisi
bazı güneş yönlerinde yağmur perdesinde yerel farklar oluşturabiliyor.

**Geri alınan denemeler.** Yağmur yoğunluğu önbelleği ve adaptif adımlama
tekrarlanabilir hız kazancı sağlamadı. Dünya koordinatlarına sabitlenmiş
örnekleme ufuk farkını yaklaşık %6,5 azalttı fakat `cloud_raster` süresine
0,325 ms ekledi. Güçlü filtre (B), C ile benzer ortalama kararlılıkta
daha fazla yumuşamaya yol açtı.

## Yağmur yoğunluğu önbelleği

İki deneme de geri alındı. Tek hücreli bu sahnede iki yöntem de tekrarlanabilir
bir GPU kazancı sağlamadı. Test yalnızca yağmurun bulut tabanındaki kaynak
yoğunluğunu kapsıyor. Tüm kare için ayrı bir hesaplama geçişinde üretilen
ve gruplar arasında paylaşılan doku denenmedi.

### Koşullar

Açık x64 Release Player, RoadValley.rtp, 1280×720, sabit kamera (32, 1,43, 43).
Yağmur 4,7 mm/sa, vadi sisi 0,54, hücre şiddeti 0,84. Önceki 48,6 mm/sa
deneyleriyle doğrudan karşılaştırmayın. Her seride player.operator üzerinden
atmosphere.apply ile rüzgâr ve şimşek sıfırlandı, sonunda atmosphere.undo
çağrıldı. Kamera ve sıfır rüzgâr ofseti her pencerede kontrol edildi.

Yalnız cloud_scene, glslc -O Vulkan 1.2 ve spirv-val. Kaynaktan yeniden
derlenen referansın SHA-256 değeri kurulu modülle aynıydı. Her pencereden önce
viewport.reload_shaders, 1,4–1,6 sn ısınma, viewport.reset_frame_timings,
3,1 sn continuous çizim ve viewport.frame_timings. Görüntüler ölçüm dışında
belleğe alındı. A orijinal, B deney. Pencere ortalamaları eşit ağırlıklı.

| Deney | Sıra | GPU kare sayıları | cloud_scene ortalamaları (ms) | A → B (ms) |
|---|---|---|---|---|
| Son doygun örnek | ABBA | 130, 127, 131, 119 | 5,3986 / 5,6139 / 5,3951 / 5,6207 | 5,510 → 5,505 |
| Grup tablosu | ABBAAB | 128, 111, 122, 111, 129, 130 | 5,5766 / 5,8965 / 5,7356 / 5,5683 / 5,5288 / 5,5026 | 5,558 → 5,712 |

1. İş parçacığı başına son kaynak konumu tutuldu. Normalize taban yoğunluğu
   ≥0,65 ise 16 m içindeki yeni örnekte yağış katsayısı 1 kabul edildi.
2. Her çalışma grubu kamera çevresinde 24 m aralıklı 8×8 kaynak yoğunluğu
   tablosu oluşturdu. Dört köşede aralık <0,03 veya tamamı doygun (≥0,50)
   ya da düşük (≤0,025) ise çift doğrusal ara değer kullanıldı. Diğer
   örneklerde orijinal hesap korundu. Gruplar aynı tabloyu tekrar üretiyor.

Oyun saati ilerledi. JPEG görüntülerde ortalama mutlak kanal farkı
orijinal/orijinal 4,13 ve 3,25, orijinal/deney 2,77–4,85 (255 üzerinden).
Aynı ana ait piksel eşdeğerliği doğrulanamadı. İkinci deneyde değişmeyen
cloud_raster da 2,54–3,01 ms arasında oynadı. Tablodaki +0,154 ms farkın
tamamını önbelleğe bağlamak mümkün değil. Üretim shader'ı değiştirilmedi.

## Adaptif adımlama · 15 Aralık 2026

Aynı Player, çözünürlük, kamera ve hava ayarlarıyla her deney için ABBAABBA
sırası kullanıldı. Her pencereden önce 1,6 sn beklendi. Kamera ve rüzgâr
ofseti kontrol edildi. A orijinal, B deneme. Süreler eşit ağırlıklı pencere
ortalamalarıdır. Yalnızca cloud_scene değişti.

Tanı shader'ı süre ölçümü dışında aynı karede doğrudan hesaplanan ışınları
iki kez işledi. Sis ve yağmur perdesi uygulandıktan sonra, yakın damlalar ve
ton eşlemeden önce her RGB kanalında |B−A| / max(|A|, 0,01) karşılaştırıldı.
16×16 bölgede bir ışının eşiği geçmesi o bölgeyi işaretler. Sonucu 8×8
karelerle kodlayan test deseninin 3.600 kontrol karesi okundu. Bu yöntem
yeniden ölçeklenmiş komşu pikselleri ve hareket sırasındaki titreşimi sınamaz.

### İki örnekten sonra yoğunluğa göre adım büyütme

Sis yoğunluğu farkı %4'ten azsa yataya yakın ışınlarda sonraki uygun adım
1,5 katına çıkarıldı. Yağmurda fark %2,5'in altındaysa 240 m içinde veya
zaten uzak ve detaysız aralıklarda iki uygun adım birleştirildi.

- 1.054 GPU karesi. cloud_scene sırasıyla 5,5232 / 5,7273 / 5,7367 / 5,3310 /
  5,3908 / 5,3930 / 5,4563 / 5,4983 ms. Ortalama 5,436 → 5,578 ms (+%2,6).
  Toplam GPU 23,082 → 23,313 ms.
- Tanı karesinde 3.600 bölgenin 7'sinde adım değişti. 6 bölgede en az
  bir kanalda %0,5 aşıldı. %2'yi aşan bölge görülmedi. Kısa ışınlarda
  zaten yalnızca iki örnek varsa üçüncü bir adımı büyütmek mümkün değil.

### Kısa yağmur ışınlarında kalan optik derinliğe göre karar

Sis aynı kaldı. Alttan bakışta, şimşeksiz, yere ulaşan yağmurda iki örnekli
40 m altı aralıklar denendi. İlk pozitif yoğunluk ile kalan uzunluğun çarpımı
0,003'ten küçükse ilk yoğunluk tüm aralığa uygulandı. Bu bir hata üst sınırı
değil, yerel tahmindir.

- 1.036 GPU karesi. cloud_scene sırasıyla 5,4503 / 5,6457 / 5,4712 / 5,6882 /
  5,4832 / 5,7185 / 5,5286 / 5,6495 ms. Ortalama 5,568 → 5,591 ms (+%0,4).
  Toplam GPU 23,503 → 23,542 ms.
- Tanı karesinde 766/3.600 bölgede en az bir adım değişti. Doğrudan
  hesaplanan ışınlarda %0,5 eşiğini aşan bölge yoktu. Bu oran atlanan
  örnek yüzdesini vermez. Tek kareden hareketli görüntü kalitesi çıkarılamaz.

İki yöntem de bu kamerada ölçülebilir hız kazancı sağlamadı. Orijinal
shader yeniden yüklendi, rüzgâr ve şimşek geri alındı, continuous kapatıldı.

## Yağmur perdesinde güneş geçirgenliği paylaşımı · 15 Aralık 2026

`CLOUD_SHARE_SHAFT_SUN` yalnız cloud_scene için varsayılan olarak etkin.
[Deney yaması](roadvalley_rain_sun.patch) kaynağa uygulandı. Tekrar uygulamayın.
Aynı 2×2 pikseli işleyen tek iş parçacığı, güneş optik derinliğinden türetilen
exp(−τ) değerini saklar. Bulut tabanının altındaki ilk uygun örnek kameradan
en çok 80 m, paylaşılan konumdan en çok 8 m uzaktaysa bu değer kullanılır.
İsabet durumunda referans konumu taşınmaz. Şimşekte ve uzak örneklerde
orijinal hesap korunur. Yağış yoğunluğu, yakın damlalar ve sis değişmez.

Sabit kamera (32 / 1,43 / 43), 720p, 4,7 mm/sa, tek hücre, 1,6 sn bekleme
ve 3,1 sn ölçüm. Her pencere eşit ağırlıklı. A orijinal, B paylaşım.

| Koşul | Sıra | GPU karesi | cloud_scene A → B | Toplam GPU A → B |
|---|---|---:|---:|---:|
| Rüzgâr ve şimşek sıfır | ABBAABBA | 1.041 | 5,655 → 5,303 ms | 23,518 → 23,397 ms |
| 7,9 m/sn ve 4 şimşek/dk | BAABBAAB | 988 | 6,341 → 5,963 ms | 24,965 → 24,611 ms |

- İlk seri, ms — 5,6250 / 5,1853 / 5,2223 / 5,5674 / 5,6321 / 5,2744 / 5,5280 / 5,7935.
- İkinci seri, ms — 7,2249 / 5,8894 / 5,8241 / 5,5358 / 5,5888 / 6,0782 / 7,5730 / 5,5042.
  İki sürümde de birer yüksek maliyetli pencere var. Hiçbiri elenmedi.
  Hava ilerlediği için toplam GPU kazancını sabit FPS artışı olarak kullanmayın.
- Aynı karede yukarıdaki tanı yöntemiyle 3.600 bölgenin ilk seride 883'ünde,
  ikinci seride 996 / 952 / 989 / 972 / 987'sinde paylaşım görüldü.
  İlk altı karede doğrudan hesaplanan ışınlarda %0,5 eşiği aşılmadı.
  Daha uzun testte aşağıdaki farklar görüldü.
- Kalıcı sürümün Vulkan 1.2 çıktısı ölçülen B ile birebir aynı. Vulkan 1.1
  ve 1.2 çıktıları spirv-val kontrolünden geçti. Kaynak ve x64 Release
  shader klasörleri ile shaders_vk11 güncellendi. C++ derlemesi gerekmiyor.
- Açık RoadValley Player'da yalnız cloud_scene yeniden yüklendi. 113/113
  GPU karesinde çalıştı ve cihaz hatası görülmedi. Continuous tekrar kapatıldı.
  Android cihazda canlı performans ölçülmedi.

### Hareketli kamera ve alçak güneş · 15 Aralık 2026

RoadValley, 1280×720, FOV 73°, rüzgâr 7,9 m/sn, yağış 4,7 mm/sa.
Karakterin ayakları sabit kaldı. Kamera yaklaşık 50° yatay tarandı, yukarı
ve aşağı döndü, yana eğilmeyle x ekseninde yaklaşık 0,6 m hareket etti.
2°, 5° ve 10° için normal görüntü serilerinden incelenen örneklerde belirgin
hale veya 2×2 blok izi görülmedi. Kesintisiz video üzerinden titreşim ölçülmedi.

Aynı karede paylaşımlı ve bağımsız güneş hesabı, 323 hareketli ve 5 sabit
tanı karesinde karşılaştırıldı. Her 16×16 bölgede tek bir doğrudan hesaplanan
ışının tek RGB kanalında eşik aşılması bölgeyi işaretler. Son sütun 3.600
bölge üzerinden kare başına ortalamadır. Bu, etkilenen piksel oranı değildir.

| Güneş yüksekliği | Azimut | Kamera | Kare | %2 üzeri bölge/kare |
|---|---|---|---:|---:|
| 2° | 183,3° | Hareketli, üç tur | 59 | 107,4 |
| 2° | 165° | Hareketli | 17 | 55 |
| 2° | 207° | Hareketli | 17 | 0 |
| 2° | 23,39° | Hareketli | 17 | 244 |
| 16,38° | 23,39° | Hareketli, iki tur | 34 | 37,6 |
| 16,38° | 23,39° | Sabit, güneş ayarına dokunulmadı | 5 | 110,8 |
| 1 / 1,5 / 2,5 / 3 / 4 / 5 / 10 / 16,38° | 165 / 183,3 / 207° arasından seçilen yönler | Hareketli | 179 | 0 |

Son satırda %0,5 de aşılmadı. Hava ve saat ilerledi. Farkların tek nedeni
olarak açı veya hareket gösterilemez. Yalnız güneş yüksekliğiyle paylaşımı
kapatmak tüm durumları kapsamaz. Sonraki denemede örnek konumları arasındaki
8 m sınırını küçültüp aynı kare testini ve GPU ölçümünü birlikte tekrarlayın.
Üretim shader'ı değiştirilmedi. Kamera, güneş, capture ve continuous geri yüklendi.

### Ufukta küçük bulutların hareket sırasında parlaması · 15 Aralık 2026

RoadValley 1280×720, güneş 3,218° / 35,149°, kamera (32 / 1,43 / 43),
yaw 3,08815 ve pitch 0,46 radyan. Şimşek geçici olarak kapalı, rüzgâr
7,9 m/sn. Aynı yöne dönüşte ve 1,1 sn bekledikten sonra ağaçların arasındaki
küçük parlak bulut parçaları incelendi. Hava ilerlediği için farklı turların
görüntüleri birebir piksel karşılaştırmasına uygun değil.

- cloud_scene paylaşımı açık ve önceki SPIR-V ile kapalıyken hareketle
  değişen parlak parçalar görüldü. Saf gökyüzü marchScenePixel dışında.
  CLOUD_SHARE_SHAFT_SUN, cloud_raster içinde tanımlı değil.
- 4 bölücü ve 2 interleave ile gökyüzü geçmişi 320×180, kare başına yeni
  örnekler 160×90. Interleave 1 tek başına sorunu gidermedi. Bölücü 2
  ayrıntıyı artırdı. 64 yerine 192 adımda küçük parçaların şekli değişti.
- Geçici cloud_raster tanısında sis dışındaki örnekler için birikmiş ağırlık,
  ağırlıklı ortalama güneş geçirgenliği ve saçılan kırmızı ışık ayrı kanallara
  yazıldı. İlk yatay taramada aydınlık parçaların kapsaması da değişti.
  İkinci tarama açı sarması nedeniyle değerlendirme dışı. Ton eşleme ve
  geçmiş filtresi sonrasındaki bu gözlem ham GPU ölçümü değil.
- Öncelikli inceleme alanları uzak bulut adımlaması, küçük yapıların ekran
  örneklemesi ve cloud_resolve hareket filtresi. Tek bir kök neden doğrulanmadı.
  Kalıcı değişiklik yok. Shader'lar ve Player ayarları geri yüklendi.

### Dünya koordinatlarında gökyüzü örnekleme deneyi · 15 Aralık 2026

RoadValley, 3,218° güneş, 35,149° azimut. 1280×720 görüntü, 320×180
bulut geçmişi, 160×90 yeni örnek, 64 adım. Rüzgâr 7,9 m/sn, yalnız şimşek
geçici olarak kapalı. A mevcut cloud_raster, B geçici Vulkan 1.2 sürümü.
İlk üç bulut katmanında ışının baskın dünya eksenine dik, araları uzaklıkla
artan sabit düzlemler kullanıldı. Pozitif eksen mesafesinde her kesişim
aralığının ortası örneklendi. Diğer yönde eski yöntem korundu. Bu sürüm
adım uzunluğunu da değiştirdi. Sonuç yalnız bu uygulama için geçerli.

Hareketli kamerada ekran yakalama kapalıyken her tur 3,25 sn GPU ölçümü,
toplam 1.293 GPU karesi. Sekiz pencere eşit ağırlıklı.

| Sıra | cloud_raster (ms) | Toplam GPU (ms) |
|---|---|---|
| ABBA | 3,162 / 3,462 / 3,401 / 3,121 | 19,213 / 19,306 / 19,378 / 19,175 |
| BAAB | 3,784 / 3,357 / 3,426 / 3,717 | 20,782 / 20,285 / 20,208 / 20,440 |
| A → B | 3,266 → 3,591 (+%9,9) | 19,720 → 19,976 (+%1,3) |

Ayrı görüntü taramalarında tur başına 23 hareketli kare ve bir duruş
referansı kullanıldı. Ağaçlara göre hizalanan karelerde 75×95 piksellik
ufuk aralığında hafif yumuşatılmış 8 bit gri değerlerin ardışık mutlak
farkı ölçüldü. Ortalama 2,078 → 1,943, tur başına p95 ortalaması
7,709 → 7,404. İlk seride ortalama fark %11, ikinci seride %2,6 azaldı.
Üst bulut bölgesinde 0,980 → 0,973. Hareket sırasında belirgin parlaklık
sıçramaları sürdü. Rüzgâr, JPEG ve yaklaşık bir piksellik hizalama hatası
küçük farkları etkileyebilir. Deneme kalıcılaştırılmadı. Sonraki bağımsız
deney için adım düzenini koruyup yalnız hareketli geçmiş filtresini değiştirin.

## 2026-12-15 — Hareketli kamerada cloud_resolve.comp

RoadValley açık Player, 1280×720, 320×180 bulut geçmişi, kare başına
160×90 yeni örnek (N=2), 64 adım, güneş yüksekliği 3,22°. Tek hücre,
7,9 m/s rüzgâr açık, ölçümde şimşek kapalı. Aynı yaklaşık 10° yatay
kamera dönüşü tekrarlandı. 8 m güneş optik derinliği paylaşımı korundu.

A mevcut sürüm. B hareket sırasında komşulukla tutarlı geçmişi daha fazla
koruyor (yeni örnek ağırlığı tam güvende en çok 0,22). C bunu yalnız
belirgin sıçramalarda uyguluyor (üst sınır 0,28). Komşulukla uyuşmayan
geçmişte koruma azalıyor. İlk A B B A B A A B serisinde (1336 GPU karesi,
184 hareket görüntüsü) B ufuk farkını 3,502'den 2,867'ye indirdi, ancak
yerel kontrast 4,010'dan 3,147'ye düştü. Bulut süresi 3,038 → 3,064 ms.

İkinci seri A C B B C A, 992 GPU karesi ve ayrı 138 hareket görüntüsü.
Her GPU penceresi 3,25 s, sürekli çizim açık ve görüntü kaydı kapalı.

| Sürüm | Ufuk farkı | P95 | Hareketli yerel kontrast | Bulut GPU ms | Toplam GPU ms |
|---|---:|---:|---:|---:|---:|
| A | 3,026 | 13,153 | 4,034 | 3,038 | 19,487 |
| B | 2,436 | 11,725 | 3,372 | 2,982 | 19,368 |
| C | 2,437 | 11,294 | 3,464 | 3,029 | 19,208 |

Ağaç silüetlerini referans alarak hizalanmış, hafifçe yumuşatılmış 8 bit
gri görüntülerde 75×95 piksellik ufuk bölgesinin ardışık mutlak farkı
ve koşu başına P95 ortalaması kullanıldı. Yerel kontrast, 4 piksel bulanık
görüntü çıkarıldıktan sonraki standart sapma. Titremeyi de içerir.
Rüzgâr, JPEG ve yaklaşık bir piksel hizalama hatası ölçüme yansır.

C ile ufuk farkı %19,5, P95 %14,1 azaldı. Üst gökyüzü farkı 0,312 → 0,311.
Ufuk biraz yumuşadı, sıçramalar tamamen kaybolmadı. Durunca belirgin
kalıcı çift görüntü görülmedi. cloud_raster tüm bulut geçişini kapsıyor.
Sürüm başına iki pencerede 0,009 ms fark hız kazancı sayılmamalı.
Deney sonunda özgün shader ve ayarlar geri yüklendi. C sürümü
[deney yaması](roadvalley_cloud_resolve_temporal.patch) olarak saklandı.

2026-12-15 tarihinde kullanıcı onayıyla C sürümü kalıcı olarak uygulandı.
Yama artık yalnızca deney kaydıdır. Vulkan 1.2 için derlenen ve spirv-val
ile doğrulanan kaynak ve Release çıktıları deneydeki C ile birebir eşleşti.
Açık Player, cloud_resolve dahil tüm bulut shader'larını yeniden yükledi.
