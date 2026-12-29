# RoadValley hareketli kamera SVGF karşılaştırması

28 Aralık 2026 · Studio x64 Release · RTX 3060 · Vulkan Rendered

**Karar** — Yeni shader kalsın. SVGF medyan GPU süresi 2,34 ms azaldı.
Ölçülen Studio render hızı iki sürümde de 8,40 kare/sn. Bu testte kullanıcıya
yansıyan bir FPS artışı gösterilemedi.

## Ölçüm koşulları

- RoadValley.rtp ve bağımlılıklarının geçici kopyası. Aynı Studio exe dosyası.
  Eski kaynak Git `b438a4ad` içindeki `realtime_svgf.comp`, yeni kaynak çalışma ağacı.
  Her iki sürümün RAW16 ve RAW32 dosyaları için Vulkan 1.3 ve glslc -O kullanıldı.
- 1680×945, FSR ve viewport OIDN kapalı, SVGF 4 geçiş, history 24, firefly 3.
  Kameranın hareket profilini test için açtım. Maksimum, diffuse ve transmission
  sınırları 2, bekleme 1500 ms. Projenin kayıtlı hareket profili kapalıydı.
- Harici rt_ipc.py istemcisiyle başlangıç X konumuna 1,1 × sin(2πi/80) eklendi.
  Hedef sabit. 12 ısınma adımından sonra üçer 40 konumluk tur. Sıra eski, yeni,
  yeni, eski. İlk çiftte RT GPU zaman sorgusu açık, ikinci çiftte kapalı.
  Görüntü yakalama zamanlama sırasında kapalıydı.
- Hız hesabı, sunumu etkin SVGF dispatch sayısındaki artışın duvar süresine
  bölünmesine dayanıyor. Her turda sorgu sınırları dahil 41 işlenmiş kare sayıldı.
  Bu değer IPC ile sürülen Rendered görünümün üretim hızıdır. Monitör sunum
  sayacı veya Player FPS ölçümü değildir. Her iki sürümde tur içi history reset sayısı sıfır.

## Sonuçlar

| Ölçüm | Eski | Yeni |
|---|---:|---:|
| İlk üç tur, kare/sn | 8,526 / 8,117 / 8,481 | 8,486 / 8,229 / 8,646 |
| Ters sıra, kare/sn | 8,510 / 8,193 / 8,613 | 8,698 / 8,075 / 8,279 |
| Kare / toplam saniye | 246 / 29,276 | 246 / 29,299 |
| Toplam kare/sn | 8,403 | 8,396 |
| SVGF GPU medyanı | 10,014 ms | 7,671 ms |
| À-trous | 6,611 ms | 4,371 ms |
| Varyans | 0,632 ms | 0,587 ms |
| Temporal | 2,276 ms | 2,272 ms |
| Kamera RT dispatch medyanı, ilk çift | 65,92 ms | 65,76 ms |

SVGF süreleri ayrı hareketli geçişlerde alınan sürüm başına 44 etkin örneğin
medyanlarıdır. Kazanç SVGF genelinde %23,4 ve à-trous aşamasında %33,9.
Kamera RT süresi SVGF maliyetinden çok daha yüksek. Eşzamansız GPU işleri ile
IPC ve sunum maliyetlerini ayrı ayrı ölçmediğimiz için bu süreler toplanamaz.

## Hareketli görüntü

Sürüm başına iki ayrı 20 karelik JPEG dizisi karşılaştırıldı. Aynı kamera
konumlarında, 8 bit gri değerler üzerinden iki dizinin ortalamaları aşağıda.

| Ölçüm | Eski | Yeni |
|---|---:|---:|
| Ortalama parlaklık | 71,86 | 71,90 |
| Ardışık karelerin ortalama mutlak farkı | 19,32 | 19,43 |
| Yol bölgesindeki aynı fark | 28,68 | 28,92 |
| Ağaç bölgesindeki aynı fark | 10,78 | 10,75 |
| Anten bölgesindeki aynı fark | 11,54 | 11,62 |

Kamera hareketi ve örnekleme gürültüsü kare farkına birlikte yansır. Bu ölçü tek
başına titreşim veya ghosting ölçmez. Sağdaki direğin koyu kenarını izlemek için
y=50–494 aralığında, x≥1430 sütunlarının en düşük ortalama parlaklık konumu
karşılaştırıldı. Eşleştirilmiş karelerde ortalama sapma 0,4 piksel, en yüksek 3 piksel.
İncelenen karelerde yeni bir çift kenar, belirgin iz veya blok sınırı görülmedi.
Her iki sürümde özellikle ıslak yolda parlak benekler ve bitki örtüsünde gürültü
devam ediyor. Ayrı render oturumları ve JPEG yakalama bit eşitliği kanıtı sağlamaz.

Geçici dosyalar temizlendi. Yeni iki SPV tekrar Release klasörüne kondu ve
kaynak klasöründeki dosyalarla SHA-256 eşleşmesi doğrulandı.
