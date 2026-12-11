# P2G cooperative matrix prototipi

**Rafa kaldırıldı (2026-12-09).** Deneysel cihaz kapısı, shader ve IPC
ölçüm betiği aktif ağaçtan çıkarıldı. Kaynak ve betik, yeniden
uygulanabilir [yamada](archive/P2G_COOPERATIVE_MATRIX_2026-12-09.patch)
saklanıyor. Aşağıdaki GPU sonuçları bağımsız Vulkan çalıştırmasına ait.
Studio sahnelerinde uçtan uca A/B yapılmadı.

Prototip Windows Studio'da `RT_P2G_COOPERATIVE=1` ile seçiliyordu ve
M16 × N8 × K8 FP16/FP16 → FP32 subgroup biçimini kullanıyordu.

Sıralama, kanonik parçacık dizisinin bir permütasyonunu üretir. Aday kol bir
hücreyi, referans kol 4³ hücrelik bir bloğu gruplar. Matriste satırlar MAC
yüzleri, indirgeme ekseni aynı hücrenin parçacıklarıdır. Çıkış kütleyi,
hücre köşesindeki momentumu ve üç affine bileşeni taşır. FP16 yuvarlama
artıkları ayrı çarpımlarla FP32'ye eklenir. Gerilme katkısında kesim eşiği
dahil mevcut FP32 stencil kullanılır. Dörtten az parçacıklı gruplar ve
sıralamadan sonra hücresi doğrulanamayan parçacık grupları skaler yoldan
işlenir.

## RTX 3060 üzerinde bağımsız Vulkan A/B

NVIDIA 621.24, timestamp çözünürlüğü 1 ns. Studio açılmadan, kar ölçek
düzeneğinin 8 parçacık/hücre düzeninde deterministik sentetik girdilerle
gerçek SPIR-V geçişleri çalıştırıldı. İki kol da aynı giriş tamponlarını
kullandı. Toplam GPU süresi clear, dört sıralama geçişi, scatter ve
normalize toplamıdır. İki ısınma örneği sonrası altı örneğin medyanı alındı.
Dağıtım, render ve diğer MPM aşamaları bu ölçüme dahil değildir.

| Parçacık | Grid | Blok P2G toplam | Cooperative toplam | Blok / cooperative scatter |
| ---: | --- | ---: | ---: | ---: |
| 100.000 | 37 × 18 × 37 | 3,90 ms | 73,36 ms | 1,34 / 72,18 ms |
| 1.000.000 | 107 × 18 × 107 | 34,39 ms | 770,81 ms | 12,69 / 756,90 ms |

Scatter sonrası ve normalize öncesi eksen toplamları tabloda `B − A` olarak verildi.

| Parçacık | Kütle farkı XYZ (kg) | Momentum farkı XYZ (kg·m/s) |
| ---: | --- | --- |
| 100.000 | −3,13e−6 / −3,35e−6 / −3,16e−6 | +2,70e−8 / +2,62e−8 / +6,68e−9 |
| 1.000.000 | −3,21e−5 / −3,21e−5 / −3,23e−5 | +1,56e−8 / −9,97e−8 / −8,08e−8 |

Her iki ölçekte kütle farkı eksen başına yaklaşık 3,4e−8 göreli düzeyde
kaldı. En büyük yüz başına mutlak fark 9,32e−9 kg ve 2,10e−9 kg·m/s
oldu. Küçük bir ayrı test örtüşen stencil, hücre sınırı, eksik grup ve
gerilme tamponunun referans scatter ile paritesini doğruladı.

Bu sürüm 100 binde yaklaşık 19×, 1 milyonda 22× daha yavaş.
Farkın büyük bölümü cooperative scatter dispatch'inde ölçüldü.
Mevcut blok P2G üretim varsayılanı olarak kalıyor.

## Mevcut blok P2G için ölçüm sırası

- Bağımsız A/B referansında 100 bin parçacık için 3,90 ms toplamın
  1,34 ms'si scatter. 1 milyon için 34,39 ms toplamın 12,69 ms'si
  scatter. Kalan yaklaşık 2,56 / 21,70 ms, dört sıralama geçişini ve
  grid temizleme/normalizasyonunu birlikte içeriyor. Bu fark toplam ve
  scatter medyanlarından hesaplandı. Ayrı sıralama ve grid süreleri
  önceki deneyde kaydedilmedi.
- [Canlı 1M kar ölçümünde](OLCEK_MILYON_PARCACIK.md#33f-ölçüm-oynaması-çözüldü--p2g-permütasyon-denemesi--g2pstres-değerlendirmesi-2026-11-11)
  P2G kernelleri 1079 ms/kare, sıralama 57 ms/kare. Üretim önceliğini
  bu dağılıma göre belirle. 100 bin kar için önce clear, dört sort geçişi,
  scatter ve normalize timestamp'lerini ayrı topla.
- İlk shader adayı yüz bileşenine göre sıkı MAC karosu. 4³ blokta bir
  bileşenin stencil desteği, kendi ekseninde 7 ve iki enine eksende 6
  düğümdür. Mevcut 9³ karo yerine bileşen başına 7 × 6 × 6, üç alanın
  paylaşımlı depolamasını 25,6 KiB'den 8,9 KiB'ye indirebilir. Karo dışı
  katkıların global atomik yolunu koru. Önce karo değişikliğini tek başına
  ölç, ardından en çok çakışan akümülatörün iki kopyasına warp'ları bölüp
  global yazımdan önce birleştirmeyi ayrı ölç. Kütle, üç eksende momentum
  ve kar temas paritesini aynı alt adım sayısında kontrol et.
