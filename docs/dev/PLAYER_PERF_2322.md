# Son Sinyal dış sahne · 12 Aralık 2026 · 23.22 Release Player

RTX 3060, Vulkan raster Auto, 1680 × 945 pencere. [Ölçüm betiği](../../scripts/test/rt_player_atmosphere_perf.py)
ile sınırsız 38 geçerli tur, tur başına 3 s ısınma ve 1,07 s arayla altı sunum
okuması. İki arka plan denemesi ve bir kamera değişimi dışarıda bırakıldı.
İlk 20 turda açılış yönü farklıydı (1.808.252 görünür üçgen). Bu grupta
sahne ayarlarıyla 720p 65,13 FPS, 1080p 48,96 FPS. Aşağıdaki karşılaştırmalar
[önceki ölçümün](PLAYER_PERF_RELEASE_1212.md) açısında, 1.649.682 üçgenle yapıldı.

## Aynı derlemede sabit derinlik tamponu

Kamera (32, 1,430005, 43), hedef (31,938972, 1,460000, 42,002316), 73°.
Her durumda 720 → 1080 → 1080 → 720 sırası. Kapalı oturumda yalnız
`RT_SHADOW_STATIC_DEPTH=0` verildi. Dört nokta ışığı gölge üretmeye devam etti.

| Çözünürlük | Tampon | FPS | GPU ms | Gölge atlası ms | Nokta ışığı çizimleri |
|---|---|---:|---:|---:|---:|
| 720p | açık | 72,59 | 12,61 | 6,47 | 340 |
| 720p | kapalı | 66,88 | 13,81 | 7,73 | 1.354 |
| 1080p | açık | 51,88 | 17,64 | 6,71 | 342 |
| 1080p | kapalı | 51,21 | 17,87 | 8,00 | 1.350 |

Varsayılanla tekrar başlatınca tek kontrol 68,26 ve 49,99 FPS. Üç açık turun
ortalaması 71,14 ve 51,25 FPS. 1080p FPS farkı testler arası değişimin içinde.
Önceki sürümde 5,17 ve 5,05 ms olan yerel hava CPU maliyeti açık ikili
turlarda 0,014 ve 0,018 ms/gönderim oldu. Harita yenileme anında hâlâ yaklaşık
5 ms harcanabiliyor. İlk 20 turda 8.991 gönderim ve 15 yenileme görüldü.

## Etkileri ayırma

Her satır ve çözünürlük için bir tur. Efektler kapalıyken yerel sis, genel sis
yoğunluğu, bulut örtüsü, yağış, yakın yağmur, şimşek ve ıslak zemin kapatıldı.

| Görünüm | 720p FPS | 1080p FPS | 720p gölge GPU ms |
|---|---:|---:|---:|
| Yalnız yerel sis kapalı | 72,77 | — | 6,45 |
| Efektler kapalı | 84,46 | 67,09 | 5,41 |
| Efektler ve dört iç ışık gölgesi kapalı | 169,54 | 111,71 | 0,01 |
| Efektler kapalı, gölgeler açık, 71,6° yukarı | 177,36 | — | 3,07 |
| Efektler kapalı, gölgeler açık, 89° yukarı | 229,67 | — | 1,99 |

38 turda 19.969 gönderimde kaynak boşaltma artışı sıfır. [HUD uyarısı](../../RayTrophiStudio/source/src/Core/PlayerMain.cpp#L936)
için kare yuvası bekleme ortalaması 1 ms’yi geçmeli. 228 okumadan 16’sında
bu oldu, en yüksek ortalama 1,86 ms. Bunlar farklı sayaçlar. Sonraki ölçümde
dinamik gölge çizimlerini nesne grubu ve ışık yüzü bazında ayırmak öncelikli.

Kamerayı çevirip geri getirince görüntünün orta bandında 32 × 32 blokların
ortalama parlaklık farkı açıkken 1,08/255, kapalıyken 0,06/255. Bu kaba kontrol
yerel gölge izlerini dışlamaz. Hareketli nesne geçişi ayrıca incelenmeli.
Test sonunda Player açık, sınır 60 Hz, 720p, HUD açık, sürekli çizim kapalı.
Başlangıç kamerası, atmosfer, dört ışığın gölgeleri ve Auto profili doğrulandı.
