# RoadValley · On kasalık zincir ve hibrit efekt planı

16 Aralık 2026 · PC öncelikli · [Tek kasa F0–F3](ROADVALLEY_CRATE.md)

## 17 Aralık 2026 · Güncel çevre görevi, 13.36.08 Player

`dist/SonSinyal_RoadValley_Demo.zip` güncellendi. 633858156 bayt, 522 dosya.
SHA-256 `5E12ADB9BC81CFC84456E818B0F553E9DD43503B6858E3582C30F12898ACC235`.
B ve kapıya yaklaşma aynı sağ üst brifingi açar. Her hat için kasa, okuyucu
ve alınan rakam gösterilir. Açık kapıdan sonra B iç görev metnini de getirir.
27 durum çevrimdışı geçti. %TEMP%/rv-journal.json canlı testinde üç patlama,
iki okuma durumunda hem B hem kapı ss_journal_221 kuralını tetikledi.
Önceki paket docs/dev/.captures/perimeter/before_journal.zip içinde.
Son Player testi geçti. 1920×1080 ve 1280×720 HUD satırları güvenli alanda,
ışık çubukları 742, iki kilitli yürüyüş z=7,6565 ve açık geçiş z=4,521.
Kayıtlar %TEMP%/rv3-sectors.json ve rv2-fall.json.
Tamamını çıkarıp SonSinyal.cmd ile başlat. Performans katmanı kapalıdır.
Türkçe ve İngilizce Player katalogları, 10 SPV ve RTVFX003 doğrulandı.
Görev metni Türkçe. Dış paylaşım öncesi mevcut ses lisansları incelenmeli.

Kaynak `RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley.rtp`
ve DDS paketinde 644 kural var. World, render_settings, postfx ve audio aynı.
Oyun tasarımında yalnız başlangıç konumu ve yönü farklı. Demo [30, 0.55, 58].
G/H test kısayolları yok. Kaynak yedeği sahnelerin yanındaki
`.before_son_sinyal_roadwalley_sectors`, önceki ZIP `docs/dev/.captures/perimeter/v1.zip`.

Batı, arka servis, doğu duvarlarında 3/4/3 kasa var. Her gruba en az 7 m
uzaktan ateş et, mavi okuyucuya yaklaş. Sıra serbest. Kapı 07 için 742 ve F,
Backspace siler. Üç hat bitmeden erişim yok. Görevler hud.briefing kullanır.
Konsol tuş ipucu yalnız etkileşim sırasında görünür. Özel test oturumunda
`scripts/test/roadvalley_sectors_live.py --scene <rtp> --live --out <json>`
karşılaşmalar arasında oyuncuyu taşır, atış ve kapı yürüyüşünü oyun girdisiyle yapar.
İlk turda 10 devriyeye en yakın mesafeler 1,8–10,4 m. Görüş garantisi yok.
Ardından roadvalley_blast_live.py --rooms ile pompa 50, uzak verici 0 hasar.

Giysi alevleri üç yüzey noktasına gecikmeli bağlanır. GPU paletinden yalnız
bağlı üçgenler hesaplanır. Ayrı taze oturumda roadvalley_blast_live.py --fall
ile eski Player düşüş farkı 0 m, yeni Player 1,108 m. Klipler Dying ve Stumble.
IPC ölçümü yapıldı, son görünüm için görsel onay bekliyor. Capture kapalı.

## 17 Aralık 2026 · Önceki 13.00 demosu, tarihsel kayıt

Yerel PC paketi `dist/SonSinyal_RoadValley_Demo.zip` (631243588 bayt, 521 dosya).
SHA-256 `F5CE08A2E4628D06B99B23F4DEC7F2A4728A70031AFD859FFE0A1B1881E00996`.
Tamamını çıkarıp RayTrophiPlayer.exe aç. Başlangıç [32, 0.05, 44].
G veya ateş ile avluyu patlat, H ile yeniden yükle. Mevcut çok oyunlu
dist/RayTrophiPlayer dizini eski sürüm olarak korundu. Kaynak sahne
`RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley.rtp`
yolda [2.69, 3.25, 122] başlar. Kaynak 532, demo iki kısayolla 534 kural.
Kaynak ve DDS paketinin world, render_settings ve postfx değerleri eşit.
Paket x64/Release/player_operator.json içinden yalnız görüntü, atmosfer ve
çizim profili aldı. Full, 1920×1080, TAA kapalı, EV +0,30, gama 0,75,
doygunluk 1,11. Yerel test paketi. Dış dağıtımdan önce mevcut seslerin
lisanslarını kontrol et. Yeni darbe sesi 48 kHz mono, 2,25 sn özgün sentez.

ZIP üzerinde `verify_runtime_assets` geçti. 10 transient_vfx SPV ve
`shaders/transient_vfx_library.rtvfx` (RTVFX003, 17.694.748 bayt)
Release ile bayt düzeyinde eşit. Eski `transient_vfx.rtvfx` yalnız kitaplık
açılamadığında kullanılan yedek, bu ZIP'e alınmadı. Player dil listesi
`assets/i18n/locales.json`, tr.json ve en.json kaynakla eşit. Varsayılan
Türkçe. Sahneye yazılan görev ve HUD metinleri Türkçe sabit.

**Sonraki görev taslağı, henüz uygulanmadı.** İstasyon çevresinde üç ayrı
sabotaj noktası öneriliyor. Avlu mühimmatı, servis jeneratörü ve anten
beslemesi farklı devriye hatlarını kapsasın. Oyuncu istediği sırayla
ilerlesin. Her noktada patlamadan etkilenmeyen panelde numaralı bir
şifre parçası bulunsun. Okunan parçalar görev günlüğüne kaydedilsin.
Üç ayrı hedef tamamlanıp kod doğru girilince yük kapısının fiziksel
engeli açılsın. Tüm dış girişleri, erken patlatmayı, yanlış kodu,
ölüm ve kontrol noktasından dönüşü test et. İçerideki kart ve röle
bulmacaları ayrı kalsın. Mevcut demoda G yalnız avluyu tetikler.

| Olay | Tetikleme | Oyuncu dış / iç hasarı | Etki yarıçapı |
|---|---|---:|---:|
| Yol kasası | ss_crate kırılır | 20 / 50 | 2,8 m |
| Avlu mühimmatı | İsteğe bağlı ss_yard_cache, 10 kasa, tek basınç darbesi | 32 / 80 | 6 m |
| Soğutma pompası | ss_ops_pump tamamlanır | 20 / 50 | 3,8 m |
| Ana verici | ss_ops_dispatch tamamlanır | 20 / 50 | 3,8 m |

İç bölge yarıçapın %55’i. İki bölge 160 ms açık kalır, her biri tek
sefer hasar verir. Oyuncunun mevcut hasar tepkisi çalışır. İki konsolda
2,6 sn ön duman ve uyarı var. Geri çekilmek için en az 4 m bırak.
Kasa ve konsol yangınlarında gecikmeli ikinci alev, tek ışık ve yüksek
kaliteli hibrit duman var. Alev giyside 4,6 sn izlenir, ek yanma hasarı yok.

**Motor ve test.** 12.40.27 x64 Release Player. Script ve IPC üzerinden
`game.rules_v2` configure ile kaydedilen `npc.blast` aksiyonu position
([x,y,z] veya $position), radius (0,05–250), damage (0–1000000),
speed (0–20) ve isteğe bağlı ignite_radius (0–radius) alır.
Geçersiz sayılar invalid_npc_blast döndürür. Mesafe gövdeden ölçülür.
Hasar ve hız doğrusal azalır. npc.ignited, karakter yüzeyine bağlı
alevi tetikler. Yatay kapsül hareketi ve balistik yükseklik uygulanır.
Duvar arkasına basınç testi ve eklem bazlı fizik yok.

Canlı testte yakın nöbetçi 100→0, 1,20 m yer değiştirme, 0,32 m yükselme.
Diğer turda 100→11,53 ve devriyeye dönüş. İki turda da 32 bağlı alev
örneği, 60/60 kırık parça, efekt kaybı yok. Avluda 4,5 m uzakta oyuncu
38→6 ve yan görev tamamlandı. Konsol görevleri harici IPC ile ilerletildi.
Sürekli çizimde pompa 1,2 m mesafede 100→50, verici 4,55 m mesafede
50→50. İkisinde de iki yüksek kalite alev. Patlamayı kapsayan toplam GPU
süreleri 129 karede 8,32 ms ve 135 karede 6,99 ms. Bunlar ek maliyet değil.
Son ZIP yakın turunda 33 bağlı alev örneği, 2,82 m toplam yer değiştirme,
0,33 m yükselme ve ölüm doğrulandı. Kaynak RTP normal başlangıcında
yol kasasına 2,1 m mesafede oyuncu 100→80, iki yüksek kalite alev ve
konumsal ses doğrulandı. Görsel kabul için kullanıcı incelemesi bekliyor.

**Son ZIP ölçümü.** Varsayılan 60 Hz hedefi, sabit avlu kamerası, capture
kapalı, G ve H ile üç tur, her satır 284 GPU karesi. Ortalama ms.

| Pencere | GPU | Ana çizim | Derinlik | CPU simülasyon | Animasyon | Timeline | Slot bekleme |
|---|---:|---:|---:|---:|---:|---:|---:|
| Önce | 14,337 | 7,309 | 4,763 | 7,621 | 2,977 | 3,499 | 0,001 |
| Zincir | 14,807 | 7,336 | 4,777 | 7,993 | 2,941 | 3,860 | 0,001 |
| Yangın | 14,448 | 7,334 | 4,786 | 7,543 | 2,905 | 3,524 | 0,001 |

Ana çizim başlangıçları 7,212 / 7,367 / 7,347 ms. Önceki 4,44 ms
yeniden yükleme kaybı tekrarlanmadı. Kaynak boşaltma sayısı sıfır.
CPU ve GPU süreleri örtüşür. Animasyon ve timeline simülasyonun içinde.
Üç kısa pencerenin farkı bütün olayın etkisini içerir. Açılıştaki farklı
kamera için [NPC notlarına](ROADVALLEY_NPC_PLANI.md) bak.

Tekrar test için `python -B scripts/test/check_roadvalley_blast.py`.
Taze demo oturumunda `python -B scripts/test/roadvalley_blast_live.py --scene RTP --live --out rapor.json`.
Her tur öncesi H ile sıfırla. Dış tutuşma halkası için `--survive`,
konsol görevlerini ilerletmek için `--rooms` ekle. GPU ölçümünde
`--continuous --pacing 0` kullan. Sıfır GPU kareli pencereyi sayma.

## 17 Aralık · Üçüncü kalite turu ve kırılma sonrası zemin

11.33.34 x64 Release Player, DDS RoadValley, 1920×1080 pencere, aynı BC7
paketi. 24/24 koşu, 5.969 efekt ve 2.095 referans GPU karesi, 48 renk örneği.
Hibrit ortalama ek GPU süresi patlama 0,426 ms, yangın 0,381 ms, duman
0,386 ms, buhar 0,241 ms. İki tekrar sınırlı, özellikle hacim yangınında
1,183 ve 0,322 ms ölçüldü. Tek başına performans eğilimi çıkarılamaz.

İki çizim yolu alev emisyonunu ve ise bağlı gökyüzü saçılmasını paylaşıyor.
Geçici efektler tam hacim materyalinin tüm parametrelerini almıyor.
31 m hibrit örnekte 432×432 kesitte değişen 43.680 pikselden 2'sinde
üç kanal da 235 üstündeydi. Açık sarı merkez kaldı. 4r'de tek kanal
doygunluğu bazı karelerde arttı. Dumanda önceden ortalama tonu 65 altı
olan 14.201 piksel 15 tondan fazla açıldı. Hareket ve pozlama da bu
ölçüyü etkiler. Dumanın cache–hacim kapsama farkı 1,54 → 3,29 puan.
Patlamada soğurken yayılım ve sönüm ayarlandı. 2,28 ve 3,42 saniyede
kapsama farkı sırasıyla 4,13 → 1,19 ve 5,03 → 1,44 puan.

Kırılabilir grup parçalarında her eksenin dinlenim yarı boyutu en çok
22,5 cm ise kalıcı navigasyon bu parçaları atlar. Sağlam parçalar anlık
çarpışmayı korur. Kırıldıktan sonra yalnızca karakter hareket ve zemin
sorgularından çıkarlar. Fizik ve genel ışın sorguları parçaları görür.
Üst üste parçalar için navigasyon sütunu önceki tüm atlanan gövdeleri tutar.

Zincir z=44 m, GPU ortalama/p95 13,858/15,802 → 14,216/16,250 ms.
10 kasa, 60 parça, 180 kor, ret ve değiştirme yok. 12 s sonra efekt yok.
(32,16,19) konumunda fizik ışını önce kasa +0,193 m, sonra zemin −0,220 m.
Kırılma sonrası `python -B scripts/test/roadvalley_footing.py --live` iki
sırada 37/37 yer teması ve 10/10 yürünebilir zemin ölçtü. En büyük oyuncu
sapması 0,3 mm altında. swat_guard_outdoor_01 gövde dönüşümü alan içindeki
38 uzak ve 62 yakın örnekte −0,219 m. Başlangıca dönüşte 60 parça sağlam.
Ham kayıtlar %TEMP% altında rv-vfx-footing.json, rv3-chain.json,
rv3-walk.json ve rv3-npc.json (uzak iz).

## 17 Aralık · İkinci RTVFX003 kalite turu

BC7 CRC32 `2d69f8d9`, 10.56.47 Player ve aynı DDS sahnesi, 1080p pencere.
24/24 koşu, 6.009 efekt ve 2.045 referans GPU karesi. Koşu başı ve sonu
kamera farkı sıfır, durum playing, ret ve değiştirme yok. VFX 56,7 MiB.
48 renk örneğinde hedef yaşa ortalama mutlak sapma 23 ms. Ham rapor
`%TEMP%/rv-vfx-quality-rolls.json`. Yöntem ve önceki ölçümler aşağıda.

| Efekt | Cache Δ ort. ms | Hybrid Δ ort. / p95 ms | Volume Δ ort. ms | Cache–volume kapsama farkı önce → sonra (yüzde puan) |
|---|---:|---:|---:|---:|
| Patlama | +0,499 | +0,453 / +0,470 | +0,293 | 3,97 → 4,34 |
| Yangın | +0,284 | +0,386 / +0,405 | +0,375 | 9,72 → 3,28 |
| Kara duman | +0,135* | +0,292 / +0,344 | +0,198 | 13,42 → 1,54 |
| Soğuk buhar | +0,143 | +0,174 / +0,203 | +0,135 | 6,58 → 3,05 |

* Duman cache ilk referansı 16,46/25,81 ms'ye sıçradı. İki ham fark
−2,940 ve +0,040 ms. Tabloda ayrı üç tekrarın (+0,103 / +0,153 / +0,148)
ortalaması var. Kapsama farkı dört yaştaki mutlak farkların ortalamasıdır.
Sabit 4r ölçüsü mesafe geçişindeki şekil uyumuna dair dolaylı göstergedir.

Yangının orta kesitinde ortalama emisyon tepesi 1,00 → 2,53. Uzakta bazı
uçlar fazla beyaz. Patlamanın yoğun iç bölgesindeki yüksek frekanslı sıcaklık
kontrastı 0,0482 → 0,0562 (BC7 çözümü, 8–19. kareler, üç varyasyon).
0,92 s hedefinde patlama kapsama farkı 10,05 → 7,21 puan, geç duman
evresinde fark büyüdü. 5r'den 3r içine yürüyüşte dört türde de hibrit katkı
yerini hacme bıraktı. Patlamada yanal paralaks var, dış hat tam örtüşmüyor.
Işık soldan sağa çevrilince dumanın sol yarısı 8,13 ton koyulaştı, sağı
8,07 ton açıldı (255 üzerinden, iki yön ikişer kez, soot 0,62). Koyu cephede
duman hâlâ zor seçilebiliyor. Tam hacim yolu varsayılan ışık yönünü kullanır.

Gerçek zincir z=44 m, referans 140 ve zincir 137 GPU karesi. Ortalama/p95
14,174/17,115 → 14,612/16,766 ms. Ortalama fark +0,438 ms. P95 düşüşü
hız kazancı olarak yorumlanmamalı. 10/10 kasa, 60 parça, tepe 9 cache,
180 köz ve 5 ısı çizimi. Ret ve değiştirme yok. 12 s sonra etkin efekt 0.

## 17 Aralık · İlk RTVFX003 toplu kabul sonuçları

10.56.47 x64 Release Player, DDS RoadValley, görünür 1920×1080 pencere,
continuous, pacing 0, HUD kapalı. 24/24 koşuda beklenen çizim yolu görüldü.
5.945 efekt ve 2.091 referans GPU karesi, hata, ret ve değiştirme yok.
volume8_bc7 üç varyasyonla yüklendi. VFX gpu_bytes 59.424.768 (56,7 MiB),
eski F8'de 244.629.504 (233,3 MiB). %75,7 azalma yükleme tamponu dahil
VFX tahsislerinde. Çözünürlük ve temsil de değişti. Bu ölçüm tek başına BC7
kazancını veya toplam kart belleğini göstermez.

Tablo 4r'de iki koşunun kendi referanslarına göre farklarının aritmetik
ortalamasını gösterir. Her hücre ortalama / p95 GPU kare farkı (ms).
Negatif küçük farklar ölçüm gürültüsü içinde. P95 değerleri birleştirilmedi.

| Efekt | Cache | Hybrid | Volume |
|---|---:|---:|---:|
| Patlama | +0,280 / −0,102 | +0,384 / +0,752 | +0,368 / +0,797 |
| Yangın | +0,424 / −0,548 | +0,441 / +0,456 | +0,787 / +3,239 |
| Kara duman | −0,031 / +0,317 | +0,235 / +0,683 | +0,147 / −0,258 |
| Soğuk buhar | +0,099 / −0,381 | +0,199 / +0,182 | +0,135 / +0,586 |

Yangın volume ilk tur p95 +6,145 ms, ters tur +0,333 ms. Yeniden yükleme
sonrası üç ek koşuda ortalama +0,371 / +0,355 / +0,308 ms, p95 +1,163 /
+0,580 / −0,181 ms. Sıçrama tekrarlanmadı. İki mod arasında kesin hız
sıralaması çıkarmak için bu örnek sayısı yeterli değil.

**Görsel kabul kısmi.** Ayrı turda 48 örnek, hedef yaşa en büyük durum
sorgusu sapması 49 ms. 0,92 s hedefinde merkezdeki 432×432 alanda boş
görüntüden RGB ortalaması 20'den fazla değişen piksel yüzdeleri aşağıda.
Bu oran sahnedeki hareketi de içerir, doğrudan alfa değildir.

| Efekt | Cache | Hybrid | Volume |
|---|---:|---:|---:|
| Patlama | 26,5 | 34,6 | 36,6 |
| Yangın | 42,0 | 43,0 | 34,8 |
| Kara duman | 23,6 | 7,1 | 5,6 |
| Soğuk buhar | 18,1 | 16,1 | 10,5 |

- Patlama 5r'den 3r içine geçerken cache katkısı kapandı. Yanal yürüyüşte
  çift loblu şekil hâlâ belirgin. 2,28 s hedefinde üç modda da parlak alev söndü.
- Cache yangını parlak, geniş bir sütun. Volume'deki ayrı alev dilleri kayboluyor.
  İlk iş tabanı yaymak, yükselen uçları ayırmak ve çekirdeğin tekdüzeliğini azaltmak.
- Cache dumanı koyu ve yoğun, volume cephede zor seçiliyor. Seed 2036 ve
  rüzgârsız 3,2 s döngüde faz 0,972→0,031 arası ortalama mutlak RGB
  farkı 3,20/255, komşu farklar 2,27–3,75. Belirgin bir dikiş görülmedi.
  Cache buharı yerde birikiyor, volume daha çok yükseliyor. Mesafe geçişinde
  yoğunluk ve yükseklik eşleşmesi açık.
- Yandan çekimde direk önde kaldı. Duvar arkasındaki z=−9 örneği görünmedi.
  Şok için yaklaşık 0,10 s'de üst yayda RGB farkı 25'i aşan piksel sayısı
  low 0/0, high 3507/3538, auto 3599. Direkte ortalama fark en çok 0,11/255.
  Ek çekimlerde oyun lost durumuna geçti, sabit kamera korunurken denetleyici
  askıya alındı. Duman döngüsü ve gerçek zincir öncesi yeniden başlatıldı.

**Gerçek hızda zincir.** z=44, yatay 2,55°, yükseliş 0,12 rad. Yakalama
kapalı 2,1 s pencerelerde 102/101 GPU karesi. Ortalama/p95 19,856/23,062 →
20,274/23,401 ms (Δ +0,418/+0,338 ms). 10/10 kasa, 60 parça, tepe 9 cache,
180 köz ve 5 ısı çizimi, sıfır ret veya değiştirme. Yaklaşık 12 s sonra etkin
efekt yok. Yeniden başlatınca 60 parça başlangıç durumunda.

### Tekrar yöntemi

Yeni x64 Release Player derlemesinden sonra DDS gömülü
`dist/RayTrophiPlayer/scenes/RoadValley_Player/RoadValley.rtp` projesini görünür
1920×1080 pencerede açın. Harici terminalde çalıştırın.

```powershell
python -B scripts/test/roadvalley_vfx_batch.py --live --out "$env:TEMP/roadvalley-vfx-batch.json"
```

Patlama, yangın, kara duman ve buhar için 4r'de cache, hybrid, volume.
Önce 12 koşu, sonra ters sırada 12 koşu. Her koşudan önce 1,25 s referans,
ardından 4 s önizlemenin 3,6 s bölümü. Görüntü yakalama kapalıyken tam GPU
kare ortalaması ve p95 farkı, GPU baytları ve çizim yolu kaydedilir. İkinci
bölümde yakalama açıkken ayrı 12 önizleme, 48 renk ve kapsama örneği.
Ekran görüntüleri bellekte işlenir. NPC ve otomatik pozlama renk ölçümünü
etkileyebilir. Geçersiz çizim yolunda raporu kabul etmeyin. Denetleyici
ayarı geri yüklendiğinde oyuncu başlangıca döner.

Ek görsel kabul aynı oturumda yanal geçiş, 3r–5r yaklaşma, düşük kalitede
halka yokluğu, direk ve duvar önünde derinlik reddi, duman döngüsünde
sıçrama ve normal hızda 10/10 zincir. Studio'da dar/geniş dock, ölçek,
klavye/fare, Preview/Stop ve Reset ile güneş ve elle yön girişini sınayın.
Studio arayüz kabulü ayrı. Aşağıdaki ölçümler önceki F8'e aittir.

## 17 Aralık · F8 derinlik kontrolü

### DDS paketli Player · shader düzeltmesi sonrası

17 Aralık, 1080p görünür pencere. Cache emisyonu ve iç saçılma %21–55
arasında söner. F8 yükselme eğrisi hacim köküne hizalanır. Geçişte alfa
farkına göre tek tarafta kalan kenarlar yumuşar. Tek projeksiyonun çift
loblu şekli hâlâ seçiliyor. Derinlik ve tam siluet uyumu açık.

3r, 4r, 5r sabit çekimleri ve z=42.95→30.08 m ileri yürüyüş denendi.
4r'de göz (33.24, 1.43, 37.51), yatay açı 0, yükseliş 0.087 radyan.
Bu konumda dış terminalden `python -B scripts/test/test_vfx_cache_transition.py --live`
ile tekrarlanabilir. 5 s önizlemenin %23 ve %57 anlarında orta bölgedeki
ortalama max(R−B−40, 0) değerinden boş sahne çıkarılır. Cache 11.67→−0.57,
hybrid 17.43→−0.79, volume 21.43→−1.07. Negatif değer dumanın arka planı
örtmesinden kaynaklanabilir. Bu ölçü parlaklık eşitliğini kanıtlamaz.

4r hibrit tam kare ortalama/p95 14.231/16.342 ms. Önce 13.959/16.006,
sonra 13.982/16.043 ms. z=44 m gerçek zincir, yakalama kapalı, 2.1 s
pencereler, 134/133 GPU karesi. 14.967/18.127 → 15.304/18.395 ms.
10/10 grup, 60 parça, ret ve değiştirme 0. Tepe 9 cache, 180 köz, 5 ısı.
12 s sonra etkin efekt 0. Ayrı oturumların hız farkı shader kazancı sayılamaz.

### DDS paketli Player · düzeltme öncesi

17 Aralık, x64 Release 02.29, 1920×1080, sürekli render, pacing 0.
`dist/RayTrophiPlayer/scenes/RoadValley_Player/RoadValley.rtp` ile kaynak
RTP'nin JSON farkı yalnız `player_texture_package=1`. DDS sahne dokuları için.
VFX ayrı RTVFX002, üç varyasyon, gpu_bytes 244629504. DDS hız farkı ölçülmedi.

Tek patlama için `ss.chain.05`, seed 2036, merkez (33.24, 3.271, 16.19),
r=5.35 m. Önizlemede rüzgâr, parçacık, köz, ışık ve kırılma kapalı.
Sabit çekimler 8 s ömrün yaklaşık %23'ünde (yaş kilidi yok). 3r önden ve
yaklaşık 30° yandan cache açık renkli, aynı çift loblu silueti koruyor.
Öndeki direk alevi örtüyor. Hacimde iç kıvrımlar ve farklı bir dış hat var.
4r'de iki siluet üst üste seçiliyor, 5r'de yalnız cache var. 10 s ömürlü
yan yürüyüşte x≈30.3→35.6 m, z≈30.3→31.4 m. Ömrün %55'inde hybrid gri
duman, cache hâlâ parlak turuncu. Önce emisyon, soğuma ve şekli eşleştir.
Duvar kesişimi ve gerçek hızda yeni görünümün kabulü açık.

Yakalama kapalı, tek geçiş, tam GPU kare ortalaması / p95 (ms).
Her mod 5 s ömür, 0.38 s ısınma, 1.68 s pencere, 85–102 GPU karesi.
Referanslar her sıranın başı ve sonu. Gürültü nedeniyle küçük farklarla
modları sıralamayın. 4r için merkezlenmiş tekrar kullanıldı.

| Mesafe | Önce | Cache | Hybrid | Volume | Sonra |
|---|---|---|---|---|---|
| 3r | 16.03/18.56 | 16.45/19.44 | 16.90/19.99 | 16.42/18.08 | 15.90/18.45 |
| 4r | 17.83/19.87 | 17.81/20.77 | 18.65/21.26 | 18.80/22.10 | 18.59/21.66 |
| 5r | 18.99/21.93 | 19.17/22.22 | 18.94/21.02 | 19.25/22.79 | 18.95/22.24 |

Gerçek zincir, göz (32, 1.43, 44), yatay açı 2.55°, yükseliş 0.12 rad.
2.1 s önce ve zincir sırasında 108'er GPU karesi. 18.936/22.055 →
19.320/22.410 ms. 10/10 grup, 60 parça, ret ve değiştirme 0, örneklenen
tepe 9 cache, 180 köz, 5 ısı çizimi. Yaklaşık 12 s sonra etkin efekt 0.

### Mesafe kademeleri

PC hacim yolunda, paket hazırken patlama merkezinden
göze uzaklık / yarıçap oranına göre beklenen cache katkısı aşağıda.
Kaynaklar `TransientVfxRaster.cpp` ve `include/vfx_cache.glsl`.

| Oynatma | 2r | 3r | 4r | 5r |
|---|---:|---:|---:|---:|
| volume | 0 | 0 | 0 | 0 |
| cache | %50 | %100 | %100 | %100 |
| hybrid | 0 | 0 | %50 | %100 |

3r'de cache ve hybrid karşılaştırması iki yolu ayırır. 4r'de hibrit
geçişte şekil kayması, 5r'de kameraya dönen düzlem kontrol edilir.
2r'de hybrid hâlâ düz görünüyorsa prosedürel hacim, ışık ve diğer katmanları
ayrı incele. Çoklu patlamada mesafeyi her merkez için ayrı hesapla.

### Çevrimdışı projeksiyon deneyi

`python -B scripts/test/roadvalley_vfx_depth.py` F8 üreticisinin üç varyasyonunu
64×64 çözünürlükte, 48 kareden 8 ve 24 numaralı karelerde örnekler (ilk kare 0).
Referans 48 derinlik örnekli kaynak hacmin perspektif ışın integrali.
Tek düzlem mevcut RGBA8 projeksiyonunu, diğer sütunlar dünya eksenlerinde
sabit, kayan noktalı yoğunluk ve yoğunlukla ağırlıklandırılmış emisyonu kullanır.
Değerler ortak görünür bölgede ortalama mutlak opaklık / ön çarpımlı emisyon
hatasıdır. Küçük değer daha iyi.

| Mesafe ve açı | Tek düzlem | 4 dilim | 8 dilim | 12 dilim |
|---|---|---|---|---|
| 3r, 0° | 0.0303/0.0358 | 0.0493/0.0547 | 0.0132/0.0182 | 0.0062/0.0095 |
| 3r, −30° | 0.0685/0.0802 | 0.1121/0.1149 | 0.0360/0.0439 | 0.0188/0.0254 |
| 3r, +30° | 0.0616/0.0718 | 0.1063/0.1102 | 0.0342/0.0410 | 0.0181/0.0242 |
| 5r, +30° | 0.0621/0.0732 | 0.1026/0.1072 | 0.0335/0.0408 | 0.0177/0.0242 |

Bu deney yalnızca temsil hatasını ölçer. Gerçek prosedürel shader, sahne
derinliği, ışık, akış, sıkıştırma ve GPU maliyeti kapsam dışı. 8 dilim ilk
karşılaştırma adayı. 12 dilim daha düşük hata veriyor, aynı XY boyutunda
8 dilime göre %50 daha çok hacim verisi gerektiriyor.

### Player çekim sırası

Kullanıcı efektlerin biraz 2D göründüğünü bildirdi. Neden henüz doğrulanmadı.
Asıl `RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley.rtp` ile
başla. Önceki 3/3 tanı ve 9/9 normal yeniden yükleme testlerini tekrarlamaya
gerek yok. Yeni cihaz kaybı görülürse ayrı incele.

1. PC 1080p'de aynı varyasyonu ve efekt yaşını sabitle. Önce z=44 m geniş planı,
   sonra yakın geçişi ve kameranın yanal hareketini karşılaştır.
2. Cache, prosedürel ve hibrit oynatmayı ayrı gözle. Alev çekirdeği ile dumanın
   birbirine göre hareketini, kameraya dönen düzlemleri, zemin ve duvar
   kesişimlerini, dumanın cephe önündeki okunurluğunu kontrol et.
3. Sorun tek projeksiyondaysa yakın planda hacimsel katkıyı veya farklı
   derinliklerde örneklemeyi küçük bir denemeyle karşılaştır. Uzak planı
   ve Android geri dönüşünü koru. Karar için aynı çekimde GPU ortalama ve
   p95 kare sürelerini kaydet. Ardından [F9a planına](TRANSIENT_VFX_DOMAIN_BAKE_BC7_PLAN.md) geç.

## 16 Aralık · Büyük hibrit patlama (VFX F8)

**Görsel kabul açık, yeniden yükleme testi geçti.** 22:02 x64 Release Player, 1920×1080, z=44 m. Yakalama kapalıyken
tamamlanan 2,1 saniyelik koşular aşağıda. Her satırın referansı kendi önceki
bir saniyesidir. Fark, tüm zincir boyunca kare maliyetindeki değişimdir.

| Koşu | GPU kare | Önce → zincir ortalama ms | Δ ort. ms | Δ p95 ms |
|---|---:|---:|---:|---:|
| İlk | 134 | 14,718 → 15,163 | +0,445 | +1,775 |
| Tekrar 3 | 94 | 19,166 → 19,686 | +0,520 | +0,667 |
| Tekrar 4 | 97 | 19,077 → 19,611 | +0,534 | +1,438 |

İki ara deneme oturum kontrolünü geçmedi. Üç geçerli koşuda 10/10 grup,
60 parça, üç varyasyon, sıfır kayıp. Örneklenen tepe 9 cache çizimi, 5 ısı
çizimi, 180 köz. İlk koşudan önce cache durumu kaydedilmedi, soğuk yükleme
süresi bilinmiyor. Tekrar 4 öncesinde cache hazırdı. VFX gpu_bytes 244629504
bayt (233,3 MiB, yükleme tamponu dahil). viewport.texture_streaming_status
466 doku ve resident_vram_mb=3306,99 bildirdi. Bu tahmin, fiziksel VRAM veya
BC7 kazancı ölçümü değildir. Player perf.get_gpu_memory desteklemiyor.

Ayrı görsel turda patlama çatı çizgisinin üstüne çıktı, iki yanda yangın
görüldü ve 11,4 saniyede etkin efekt kalmadı. Parlama açık renkli, koyu
duman cephe önünde az seçiliyor. Yakın geçiş henüz sınanmadı.

**Yeniden yüklemede cihaz kaybı.** Son rapor 22:07:12. Yaklaşık 0,5 s sonra
efektler sürerken game.state restart istendi. 22:07:13 nvlddmkm olay 153,
22:07:14 VulkanDeviceFault_0.bin (17540 bayt, raytrophiplayer.exe). Sonraki
durum sorgusu ana iş parçacığında zaman aşımına uğradı. Yeni zincir başlamadı.
vkDeviceWaitIdle hatanın gözlendiği nokta. Yerel kopyalar
docs/dev/.captures/f8live-220714-* altında.

### 16 Aralık · Cihaz kaybı incelemesi ve yeniden sınama

Windows LiveKernelEvent 141 ve NVIDIA olay 153 ile aynı anda Vulkan
write_invalid, adres 0, aralık 0..0x1000 bildirdi. Kayıtlı tampon sahibi yok.
İlk olayda GPU aşama izleri kapalıydı. CDB ana iş parçacığını hata iletişim
kutusunda buldu. Sıfır adrese yazan özgül GPU komutu belirlenemedi.

SceneLog.txt 18849–18865 satırlarında ana iş parçacığının temizliğinden sonra
JSON ve bin okundu. İkinci temizliğin beklemesinde cihaz kaybı gözlendi.
Player işçisi nullptr backend ile girse de newProject global viewport üzerinde
waitForCompletion çağırıyordu. Yükleme ekranı bu sırada aynı kuyruğa komut
gönderebilir. Kaynakta ikinci reset kaldırıldı. Ana iş parçacığı tek temizliğin
sahibidir. Renderer ve viewport aynıysa görüntü tanımlayıcılarını önce bırakan
viewport yolu kullanılır. İşçi bitmeden operatör sahne ayarlarını okumaz.

22:02 ikilisiyle ayrı tanı turu, patlama tetiklemeden bir yeniden yükleme,
960×540 pencere, 30 Hz sınırı, doğrulama ve GPU aşama izleri açık. Cihaz kaybı
ve kuyruk eşzamanlama uyarısı tekrarlanmadı. Aşağıdaki sayımlar yalnız
[VulkanValidation] satırlarından, ilk açılış ve yeniden yüklemenin toplamıdır.

| Bulgu | Eski ikili | Kaynakta yapılan düzeltme |
|---|---:|---|
| renderPass-00904 / renderPass-02684 | 37 / 35.483 | TAA kapalı ve 4. ek kullanılmıyorsa uyumlu HDR geçişini seç |
| vkMapMemory-memory-00682 | 6.586 | Gerçek bellek türündeki HOST_VISIBLE bitini denetle |
| InvalidImageLayout | 2 | Gökyüzü görüntüsü zaten GENERAL iken ikinci geçişi kaldır |
| vkDestroyDevice-device-05137 | 340 tampon, 340 bellek, 1 sorgu havuzu | Üzerine yazılan LOD kaynaklarını ve GPU zamanlayıcısını bırak |

Her yüklemede 56 LOD kaydında 17 yinelenen kaynak anahtarı var. İki seviye
ve beşer tampon ile 170 kayıp/yükleme gözlenen dağılımla eşleşiyor. Bunlar
ayrı hatalardır. Sürücü sıfırlamasına hangisinin yol açtığı henüz kanıtlanmadı.

**23:31 x64 Release Player · RTX 3060.** Tanı turunda 960×540 pencere ve
30 Hz sınırıyla üç yeniden yükleme geçti. Açılış dahil dört yüklemede
dört reset görüldü. Kapanış dahil önceki tablodaki hataların tümü sıfır.
Vulkan doğrulama katmanı yalnız 24 Shader-OutputNotConsumed performans
uyarısı üretti. Test kopyası RoadValley_F4_large.rtp idi.

Normal oturumda IPC ile 1920×1080 render doğrulandı. Boşta 3/3, ateş ve
duman varken (2,67–2,69 s) 3/3, efektler söndükten sonra (10,06–10,09 s)
3/3 geçti. Açılış dahil 10 yükleme, 10 reset. scene_load.status süreleri
10,93–11,52 s, medyan 11,22 s. İki oturumda toplam 12/12 yeniden yüklemede
attempt bir arttı, ready ve playing görüldü, 10×6 sağlam parça geri geldi.
Önce ve sonra 24 cihaz sorgusunda device_lost=false. İki normal kapanış,
Windows System günlüğünde yeni nvlddmkm veya Display olayı yok.
İlk hatayı tetikleyen GPU komutu hâlâ bilinmiyor. F9b/T0 başlayabilir.
Yerel raporlar docs/dev/.captures/reload_{diag,normal}.json altında.

**Tekrar sınama.** Her oturumu ayrı bir Player sürecinde başlatın.
Tanı Player'ı için RT_VK_VALIDATION=1 ve RAYTROPHI_GPU_BREADCRUMBS=1 ayarlarını
yalnız o sürece verin. Ayrı terminalde aşağıdaki testi çalıştırın.

```powershell
python -B scripts/test/roadvalley_reload_stress.py --live --cycles 1 --timeout 60 --settle 0.65 --out docs/dev/.captures/reload_diag.json
```

Test önce boşta, sonra zincirden yaklaşık 2,6 s sonra ateş ve duman etkinken,
son olarak tüm efektler bittikten sonra yeniden yükler. IPC player.operator ve
Python rt.player.operator için scene_load.status işlemi boş config ile yalnız
kilitli yükleme kaydını okur. Her yenilemede attempt tam bir artmalı, state
ready olmalı, on grubun altışar parçası geri gelmeli. Yeni günlük diliminde
yenileme başına tek reset, yukarıdaki hatalarda sıfır ve kapanışta sızıntısız
cihaz beklenir. Ardından doğrulamasız 1080p oturumunda --cycles 3 ile sınayın.
[F9b/T0 envanteri](ROADVALLEY_TEXTURE_T0.md) tamamlandı.

RoadValley.rtp içinde yalnız ss.chain.00–09 efektleri güncellendi. Önceki
RTP, .roadvalley_pre_large dizininde. İlk kasa, oynanış, 65 ms zincir,
duvarlar ve parçalanma aynı kaldı. Aşağıdaki yıkım planının F8 maddesi açık.

01, 05 ve 09 numaralı kasalar sırasıyla 4,30 m, 5,35 m ve 4,85 m yarıçaplı
patlama hacimlerini tetikler. Üçü de farklı bir animasyon kullanır. En büyük
hacmin üst sınırı zeminden yaklaşık 8,8 m yukarıdadır. Görünür tepe noktasının
istasyon çatısını geçmesi canlı kabul ölçütüdür. Yedi küçük patlama araları
doldurur. 02 ve 07'de iki ateş tabanı merkezden sağa ve sola 1,28 m kaydırıldı.
İlk 0,85 saniyede yan alevler açılır. Artçı ateş 6,8 ve 7,5 saniye, iki koyu
duman katmanı dokuzar saniye sürer. Toplam 14 katman, 306 kıvılcım ve 189 köz.

Studio ve Player x64 Release artımlı derlemesinden sonra aşağıdaki komutla
geniş plan kopyası oluşturun. Kopyayı Player'da açıp ikinci komutu dışarıdan
çalıştırın. Oyun başlangıcının konumu asıl projede değişmez.

```powershell
python -B scripts/son_sinyal/roadvalley_chain.py --benchmark-copy large
python -B scripts/test/roadvalley_chain_perf.py --live --scene RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley_F4_large.rtp --out docs/dev/.captures/large.json
```

1080p, göz z=44 m, pitch +0,12 radyan. İlk çalıştırmayı ayrı kaydedin.
Yeniden yükleme sorunu incelenene kadar otomatik --restart döngüsünden kaçının.
İlk 2,1 saniyede GPU ortalama/p95, üç
varyasyon, cache_draws, heat_draws, draw_embers, on kırılma ve sıfır kayıp
kontrol edilir. Ayrı görsel tekrarda çatı hattını, dumanın üst sınırını,
alevlerin iki yana açılmasını ve 11. saniyede sönmeyi inceleyin. Yaklaşırken
3–5 yarıçap geçişinde konum sıçraması ve ön planda kırılma olmamalı.
Eski full/shared/hybrid kopyaları küçük
ayarları kurar. Eski hibrit ölçümü tekrarlamak için önceki paketi de kullanmak gerekir.

## 16 Aralık · F4 ve hibrit Player karşılaştırması

Aynı x64 Release Player (21.04), 1920×1080 iç çözünürlük, 1680×945 pencere,
sürekli çizim, sınırsız hız. Göz (32, 1.43, 22.5), yaw 0°, pitch −12.605°, FOV 73°.
Geçici shared ve hybrid kopyaları dönüşümlü yüklendi. Her turda ilk kasaya
tek sentetik character.hit gönderildi. Öncesi ve sonrası birer saniye, yakalama
kapalı. F4 karşılığı 14 katmanlı shared düzenidir. İki sürüm de aynı yeni
çalıştırılabilir dosyayı ve önceden yüklenmiş kaynakları kullandı.

| Sürüm | GPU kareleri | GPU ort. ms | Ek ms | GPU p95 ms | En çok cache çizimi |
|---|---:|---:|---:|---:|---:|
| F4 1 | 71 → 68 | 12,351 → 12,953 | +0,602 | 14,391 → 15,452 | 0 |
| Hibrit 1 | 66 → 65 | 12,385 → 12,465 | +0,080 | 14,565 → 14,776 | 7 |
| F4 2 | 67 → 62 | 12,306 → 12,956 | +0,650 | 14,296 → 15,132 | 0 |
| Hibrit 2 | 66 → 66 | 12,222 → 12,509 | +0,287 | 14,162 → 14,953 | 8 |
| F4 3 | 67 → 63 | 11,798 → 12,730 | +0,932 | 13,911 → 15,211 | 0 |
| Hibrit 3 | 68 → 67 | 12,212 → 12,648 | +0,435 | 14,330 → 14,560 | 7 |

Üç koşunun ortalama farkı F4'te +0,728 ms, hibritte +0,267 ms. Bu kamerada
ek maliyet yaklaşık %63 azaldı. Zincir sırasında toplam GPU kare süresi
12,88 → 12,54 ms, render CPU süresi 2,30 → 2,25 ms. Zamanlayıcı duvar süresi
uyarısı verdi. Bu ölçümlerden FPS çıkarılmadı. Altı koşuda da 10 ayrı konum,
60/60 kırık parça, sıfır ret ve değiştirme. Her iki modda da VFX için ayrılmış
bellek 32.391.168 bayt. Soğuk yükleme ve yakın geçiş maliyeti ölçülmedi.

Yakalama ayrı tekrarlarda yapıldı. Hibrit daha geniş, sıcak ve uzun görünen
bir alev hattı veriyor. F4'te gri duman erken belirginleşiyor ve kıvılcımlar
daha kolay seçiliyor. Hibritte zemin parlaması yer yer beyaza yaklaşıyor,
alev tepeleri benzer biçimde tekrarlanıyor. Üçüncü saniyede iki görünüm benzer.
Yakalama sırasında zincirin ilerleme hızı değiştiğinden aynı duvar saatindeki
kareler birebir eşleşmiyor. Enkaz ve NPC konumları da değişebilir.
Ek tekrarda her iki sürümde beş patlama etkinken son patlamanın yaşı
F4'te 69 ms, hibritte 71 ms olarak okunup görüntü istendi.

## F5–F7 · Motor entegrasyonu

Ana RTP içindeki on patlama hybrid kullanıyor. Tek kasa ve çevresindeki diğer
efektler korundu. Yeni Player ile yapılan karşılaştırma yukarıda.
Aşağıdaki +0,56 ms, eski F4 koşusuna aittir. Eski Player yeni eylem alanlarını
reddedebilir. F4'e dönmek için yalnız .rtp dosyasının ilk F7 öncesi yedeği
`RayTrophiStudio/assets/scenes/.roadvalley_pre_hybrid/RoadValley.rtp` altında.
F7 geçişinde .bin ve .shared değişmedi. Sonraki kayıtları geri almamaya dikkat edin.

- F5 için Studio CPU gaz alanı → NPZ → RTVFX001 zinciri ve PC Vulkan yükleyicisi
  eklendi. Ayrıntılar [Transient VFX](TRANSIENT_VFX.md) belgesinde. İlk varlık
  prosedürel, asimetrik bir 3B hacimden üretildi. Studio'dan kaydedilmiş bir
  simülasyon değil. 160×160, 40 kare ve kare başına üç RGBA8 katmanı var.
  12.288.000 bayt veri, yükleme tamponuyla birlikte yaklaşık 23,44 MiB artı
  hizalama ve mevcut alan. PC kaynakları viewport başına bir kez hazırlanır.
- F6 optik geçirgenlik, hareket düzeltmeli ara kareler ve iç aydınlatma ekler.
  Ana ışığın yönü preset içinde elle verilmiştir. Kamera yönüne, seed dönüşüne ve
  yansıtmaya göre altı yönün katkısı değişir. Hareket bilgisi kare başına UV'dir.
- F7 mesafeye göre yakın hacim ve uzak cache arasında geçiş yapar. İki ateş ve
  duman katman çifti, ışıklar, fizik ve kıvılcımlar mevcut yollarını kullanır.
  Android cihaz atlasını korur. PC cache olmadan hacim yoluna döner.

### Tek derleme ve canlı kabul

1. Çözümde Studio ve RayTrophiPlayer hedeflerini birlikte x64 Release olarak
   bir kez derleyin. Shader ve cache Release dizinine dağıtıldı. Yeni C++ ikilileri
   olmadan ana sahneyi eski Studio ile kaydetmeyin.
2. Aşağıdaki komutlarla önce hybrid, sonra shared kopyasını aynı koşullarda
   ölçün. Her kopyada en az üç tekrar yapın. Tek tetiklemede 60 parça, 10 ayrı
   patlama, sıfır ret, sıfır değiştirme beklenir. Hybrid koşuda cache_draws > 0
   aranır. F4 shared kopyasında cache_draws sıfır kalmalıdır.
3. Ayrı görsel koşuda uzaktan başlayıp üç ve beş yarıçap eşiklerinden geçin.
   Siluet sıçraması, zeminde sert kesilme, parlaklık kırpılması ve tekrar eden
   biçimleri değerlendirin. Soğuk açılışı, ilk tetiklemeyi ve sıcak tekrarı ayırın.
4. Studio RayFusion'da temiz sahnede dış terminalden
   `python -B scripts/test/test_transient_vfx_ipc.py --run` çalıştırın.
   Dar ve geniş dock'ta desteklenen UI ölçeklerinde klavye ve fareyle mod, yön,
   önizleme, iptal, kayıt ve açmayı doğrulayın. Duraklatılmış CPU gaz simülasyonunda
   ardışık kareleri alın ve önbelleğe dönüştürün. Paket bulunmayan ayrı test dizininde
   cache_issue ve hacim geri dönüşünü kontrol edin.

## F4 · Uygulanan düzen

Yerel `RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley.rtp` içinde
Bay 07 girişinin güneyinde iki sıra beşer kasa var. Merkez (32, -0.013, 16.5),
zemin -0.22 m. İlk doğuş ve bağımsız ss_crate korundu. Her yanda geçiş var.
ss_chain_00–09 ilk sırada batıdan doğuya, ikinci sırada doğudan batıya dizildi.

Herhangi bir parçaya gelen character.hit kendi grubunu kırar. fracture.broken olayı
bir kez efekt oynatır ve 65 ms oyun zamanlayıcısını başlatır. timer.fired komşu
grupları kırar. Kırılmış gruba gelen yeni istek işlem yapmaz. Süre kareye ve
olay kuyruğuna bağlıdır. Bu, sahne kurallarıyla tanımlanmış bir sıra.
Zincir tetiklemesi görsel havuz dolsa da çalışır. Her kasanın kendi patlama
katmanı var. 02 ve 07 ek olarak alev ve duman üretir. Toplam 14 katman,
ayrı toz yok. Yeni kasaların dış kaplaması ortak, bağımsız is boyaması yok.

## Windows Player · GPU ölçümü

Release, 1920×1080 iç çözünürlük, 1680×945 pencere, sürekli çizim, sınırsız hız.
Aynı dizinde iki geçici proje kopyası. Ana projeden farkı test doğuşu ve tam
sürümde F3 presetinin her kasada kullanılması. Göz (32, 1.43, 22.5), yaw 0°,
pitch -12.61°, FOV 73°. Tetik öncesi 1 saniye ve sonrası ilk 1 saniye ayrı
viewport.frame_timings pencereleri. Ekran yakalama kapalı. Tek sentetik
character.hit ile 00 tetiklendi. Gerçek giriş ve isabet seçimi ölçülmedi.

| Düzen | GPU kareleri | GPU ort. ms | Ek ms | GPU p95 ms | Render CPU ort. ms | Ret |
|---|---:|---:|---:|---:|---:|---:|
| F3 × 10 | 63 → 62 | 13,26 → 13,99 | +0,74 | 15,80 → 16,03 | 2,18 → 2,20 | 6 |
| Ortak 1 | 64 → 63 | 12,94 → 13,41 | +0,47 | 14,99 → 15,48 | 2,30 → 2,32 | 0 |
| Ortak 2 | 62 → 61 | 13,40 → 13,98 | +0,58 | 15,72 → 15,98 | 2,36 → 2,37 | 0 |
| Ortak 3 | 66 → 66 | 12,78 → 13,40 | +0,62 | 14,95 → 15,58 | 2,10 → 2,20 | 0 |

Tam sürümde 40 katman talebi 16 yuvalık havuzu doldurdu. Altı ret sayacı
eksik katman sayısını vermez. Eksiksiz tam sürüm maliyeti bilinmiyor.
Her koşuda 60/60 parça kırıldı. Ortak sürümde üç koşunun her birinde 10 ayrı
patlama konumu, aynı anda örneklenen en çok 7 patlama, sıfır ret ve sıfır
değiştirme görüldü. Ortalama fark +0,56 ms. Konumlar aktif VFX listesinden
doğrulandı. Süreler tüm kareye ait, NPC ve arka plan değişimleri dahil.
Duvar süresi uyarısı nedeniyle FPS çıkarılmadı. Yakın plan, soğuk yükleme,
uzun süreli yangın ve duvar yıkımı ölçüm dışında.

Ayrı görüntü kontrolünde 04 grubunun 3 numaralı parçasından başlatıldı.
60 parça kırıldı, başlangıç kasası sağlam kaldı. Yerleşim ve alev görünür.
Parlama beyaza yaklaşıyor. Geçici görüntüler ve iki test projesi silindi.

## Yeniden kontrol

```powershell
python -B scripts/test/test_roadvalley_crate.py
python -B scripts/test/roadvalley_chain_perf.py
python -B scripts/test/test_transient_vfx_gpu.py
python -B -m unittest scripts/vfx/test_flipbook_atlas.py scripts/test/test_bake_vfx_cache.py
python -B scripts/son_sinyal/roadvalley_chain.py --verify
```

--verify ilk yazımın üç dosyasını yedekten yeniden üretip karşılaştırır.
Studio ile yeniden kayıttan sonra sahne sözleşmesi testini kullanın. Kurulum
zaten yapıldı. --write yalnız F3 projesi içindir. Geri dönüş için
`assets/scenes/.roadvalley_pre_chain/` içindeki .rtp, .rtp.bin ve .rtp.shared
bir takımdır. Daha yeni sahne çalışmalarını önce koruyun.

Canlı koşu için Player kapalıyken aşağıdaki geçici kopyayı oluşturun. Son komutu
ayrı terminalden Player hazır olduğunda çalıştırın. F4 için hybrid yerine shared,
tam preset için full kullanın. Ret durumunda rapor yazılır ve test başarısız döner.

```powershell
python -B scripts/son_sinyal/roadvalley_chain.py --benchmark-copy hybrid
$scene = 'RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley_F4_hybrid.rtp'
Start-Process x64/Release/RayTrophiPlayer.exe -ArgumentList @('--project',(Resolve-Path $scene).Path,'--width','1680','--height','945','--continuous','--pacing','0','--no-hud')
python -B scripts/test/roadvalley_chain_perf.py --live --restart --scene $scene --out "$env:TEMP/rv-hybrid.json"
```

## F5–F10 · Plan ve kabul koşulları

| Faz | İş | Kabul |
|---|---|---|
| F5 | Fluid çıktısından yoğunluk, emisyon ve sıcaklık dizileri, atlas ve çalışma zamanı oynatma | Kare düzeni, alfa, süre, döngü ve bellek doğrulanır. Eksik varlıkta prosedürel efekt çalışır. |
| F6 | Altı yönlü ışık ve hareket vektörü ile kare geçişi | Işık döndüğünde duman yönlü tepki verir. Atlasta komşu kare sızıntısı olmaz. |
| F7 | Cache ana alev/duman, canlı ışık, kıvılcım, parçacık ve mesafe kademeleri | F4 kamerasında ve yakında 10/10 patlama, sıfır ret, soğuk ve sıcak ölçüm. |
| F8 | Önceden bölünmüş duvar, büyük fizik parçaları, küçük GPU parçaları ve geometri cache | Açılan geçit görünüm ve çarpışmada tutarlı. Yeniden başlatma başlangıç durumunu geri getirir. |
| F9 | Enkazda süreli yangın, rüzgâr, is, köz ve ısı kırılması | Etki sona erince kaynaklar iade edilir. Tekrarda birikme olmaz. |
| F10 | RoadValley bütünleşik sahne, ses ve kamera tepkisi | Geniş ve yakın plan tekrarı, kare süresi ve görsel kalite karşılaştırması. |

İlk PNG atlas deneyi scripts/vfx/flipbook_atlas.py içinde bağımsız kaldı.
Motorun okuduğu paketi yeniden üretmek için aşağıdaki komutu kullanın.
Özel paketiniz varsa önce yedekleyin. Tam shader betiği dağıtımı da yapar.

```powershell
python -B scripts/vfx/bake_vfx_cache.py --side 256 --frames 48 --variants 3 -o RayTrophiStudio/source/shaders/transient_vfx.rtvfx
Copy-Item RayTrophiStudio/source/shaders/transient_vfx.rtvfx x64/Release/shaders/
```

PC toplam ek GPU bütçesi başlangıç hedefi 4,5 ms. Alev/duman 1,8, ışık 0,5,
parçacık 0,4, yıkım 0,8, toz/ısı 0,5, kalıcı yangın 0,5 ms. Bunlar ölçüm değil.
