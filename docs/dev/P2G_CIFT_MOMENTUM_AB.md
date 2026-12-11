# 9³ blok P2G çift momentum A/B

**Rafa kaldırıldı.** Deneyin shader'ı, çalışma zamanı seçimi ve
A/B betiği aktif ağaçtan çıkarıldı. [Arşiv yaması](archive/P2G_CIFT_MOMENTUM_2026-12-09.patch)
deneyin kaynaklarını ve betiğini saklıyor. Üretimde 9³ yol kullanılıyor.

7×6×6 denemesi [arşivlendi](P2G_SIKI_MAC_KARO_AB.md). 9³ referans
shader'ı bayt düzeyinde korundu. Aday, her 9³ blokta momentumu iki
paylaşımlı XYZ karosuna yazar. 32 şeritlik gruplar sırayla birinci
ve ikinci karoyu kullanır. Workgroup bariyerinden sonra aynı grid
yüzünün iki değeri toplanır ve tek bir global atomik yazım yapılır.
FLIP kapalıyken momentumla birleşen gerilme katkısı da aynı kopyayı
kullanır. Karo dışı katkılar mevcut global yoldan geçer.

Paylaşımlı bellek 25,63 KiB'den 34,17 KiB'ye çıkar. Aday için
34.992 bayt ve paylaşımlı float atomik toplama desteği aranır.
21 bağlama ve 64 bayt push constant düzeni korunur. Aday yüklenemezse
9³ referansı aynı sort çıktısıyla kullanılır.

## Akümülatör seçimi

GPU'nun sıraladığı blok listeleri CPU'da yeniden oynatıldı. Ölçüt
her 256 şeritlik mantıksal turda aynı yüz adresine yapılan tekrarlı
yazı sayısıdır. GPU warp zamanlamasını veya paylaşımlı bellek
bankalarını ölçmez. FLIP açıkken momentum ile ağırlık aynı adreslere
yazar. Ayrı gerilme alanı ağırlık eşiği nedeniyle daha az yazı alır.
FLIP kapalıyken gerilme yazıları da momentumda birikir.

| Parçacık | Momentum veya ağırlık | Ayrı gerilme | İki kopyalı momentum |
| ---: | ---: | ---: | ---: |
| 100.000 | 4.044.428 | 3.279.638 | 2.796.745 |
| 1.000.000 | 43.217.264 | 35.172.364 | 30.085.331 |

## Bağımsız Vulkan zamanlamaları

RTX 3060, NVIDIA 621.24. 100 bin ve 1 milyon girdileri sırasıyla
37×18×37 ve 107×18×107 grid'de, 8 parçacık/hücre düzenindeydi.
Her ölçekte 3 seri çalıştı. Her seride 5 ısınma çiftinden sonra
12 A/B çifti ölçüldü ve koşu sırası her çiftte ters çevrildi.
Aynı tamponlar ve aynı clear, sort ve normalize shader'ları kullanıldı.
Aşağıda P2G çağrısı başına 36 örneğin GPU medyanları var.
Sort dört dispatch'in tamamını, scatter paylaşımlı karo temizleme,
birleştirme ve grid'e yazmayı içerir.

| Parçacık | Yol | Clear (ms) | Sort (ms) | Scatter (ms) | Normalize (ms) | Toplam (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 100.000 | 9³ | 0,037 | 2,926 | 1,364 | 0,057 | **4,523** |
| 100.000 | Çift momentum | 0,037 | 2,881 | 1,497 | 0,057 | **4,555** |
| 1.000.000 | 9³ | 0,290 | 20,962 | 13,920 | 0,507 | **35,796** |
| 1.000.000 | Çift momentum | 0,290 | 21,049 | 15,071 | 0,523 | **36,871** |

Toplam sütunu her örneğin toplamından ayrı hesaplandı. Eşleştirilmiş
örneklerde medyan toplam fark 100 binde +0,168 ms, 1 milyonda
+1,448 ms. Eşleştirilmiş scatter farkları +0,090 ve +0,863 ms.
Kopyaları tek/çift şeride dağıtan ayrı deneme de scatter'ı iki
ölçekte yavaşlattı. Bu yüzden çift momentum tercihe bağlı kaldı ve
9³ üretim varsayılanı korundu.

## Kütle ve momentum

Normalize öncesi yüz ağırlıkları ile APIC momentumu okundu. Üç
seride ölçülen eksen başına en büyük mutlak toplam farklar aşağıda.

| Parçacık | Kütle XYZ (kg) | Momentum XYZ (kg·m/s) |
| ---: | --- | --- |
| 100.000 | 2,17e−7 / 2,78e−7 / 6,15e−8 | 2,62e−8 / 2,12e−8 / 1,14e−8 |
| 1.000.000 | 8,21e−7 / 7,73e−7 / 1,07e−7 | 9,05e−8 / 1,36e−7 / 8,94e−8 |

Yüz başına en büyük mutlak fark 1,31e−8 kg ve 2,45e−9 kg·m/s.
Karo sınırı, kısmi blok ve global atomik geri dönüşü içeren 96
parçacıklı ek deney FLIP açık ve kapalıyken geçti.

## Sıralama incelemesi ve kapanış

Mevcut blok P2G, parçacıkları dört GPU geçişinde bloklara ayırır.
Önce blok sayaçları sıfırlanır. Parçacıklar sayılır. Blok başına
sayılardan exclusive scan ile aralıklar çıkarılır. Son geçiş her
parçacığı kendi aralığına yazar. 9³ scatter bu aralıkları ve parçacık
indislerini kullanır. Mevcut veri düzeninde sayım, scan ve indis yazımı
birbirinin tamamlanmış çıktısına bağlıdır.

Sayaç sıfırlaması scan sonuna taşınarak bir dispatch kaldırılabilir.
Yeniden boyutlandırma ve yarıda kesilen dispatch dizisi için ayrıca
sıfırlama gerekir. İki parçacık geçişi ve global bağımlılıklar bununla
kalır. Sabit kapasiteli kutular scan'i kaldırabilir, fakat yoğun
bloklar için taşma yoluna ihtiyaç duyar. Bağlı listeler değişken
kapasiteyi karşılar, ancak 9³ scatter'ın ardışık indis düzenini
değiştirir.

Eski blok listesi, aynı parçacık ve model kümesiyle birden çok alt
adımda geçerli bir permütasyon olarak kalabilir. Karo dışındaki katkıyı
mevcut global atomik yol alır. Konumlar adveksiyon ve MPM çarpışma
düzeltmesinde değiştiği için yerellik zamanla kaybolur. Blok listesini
saklama ve yenileme, domain ve model kümesi değişikliklerini kapsamalıdır.
Karo dışı yazımların ne zaman sıralama maliyetini aştığı mevcut
kayıtlardan çıkarılamıyor.

[Canlı 1M kar kaydında](OLCEK_MILYON_PARCACIK.md) dört sıralama
geçişi toplam 57 ms/kare, kare GPU süresi 1.653 ms. Sıralamanın
tamamını kaldırmanın o kayıt için teorik üst sınırı yaklaşık %3,4.
Bağımsız probda sıralamanın payı daha yüksek çıktı. Bu sonuç tek P2G
çağrısına ait olduğu için canlı kareye genellenmedi. Mevcut üretim
kayıtlarıyla algoritma değişikliğine başlanmadı. 9³ yolu ve dört
sıralama geçişi korundu. Üretim shader'ları yeniden derlendi ve
Vulkan 1.2/1.1 çıktılarının önceki sürümle bayt düzeyinde aynı
olduğu doğrulandı.
