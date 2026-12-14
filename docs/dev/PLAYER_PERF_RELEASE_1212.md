# Son Sinyal dış sahne • 12 Aralık 2026 Release ölçümü

22:39 derlemesi, RTX 3060, Vulkan raster Auto. [Önceki ölçüm](PLAYER_PERF_1212.md)
ile aynı RTP yolu, 1680 × 945 pencere, kamera konumu, hedefi ve 73° görüş açısı
doğrulandı. [IPC betiği](../../scripts/test/rt_player_atmosphere_perf.py) ile
20 tur tamamlandı. Her turda 3 saniye ısınma, 1,07 saniye arayla altı örnek,
sınırsız kare hızı ve kapalı ölçüm paneli kullanıldı. 120 örneğin hepsinde
sunum vardı. Sonuçlar açık oyunda alındı. Sahne dosyası kaydedilmedi.

| Sahne profili | Tur | Önce FPS | Yeni FPS | Değişim | GPU önce → sonra (ms) | CPU güncelleme önce → sonra (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 360p | 1 | 48,49 | 79,74 | +%64,4 | 10,43 → 10,05 | 19,13 → 11,07 |
| 720p | 4 | 41,30 | 63,20 | +%53,0 | 13,73 → 13,31 | 22,70 → 14,45 |
| 1080p | 3 | 32,80 | 50,37 | +%53,6 | 18,26 → 18,07 | 28,90 → 18,17 |

Ortalamalar yalnız varsayılan sahne turlarını kapsar. 720p ilk tur 59,01 FPS.
1080p’de ortalama GPU süresi tek başına 60 FPS için gereken 16,67 ms’yi aşıyor.
Değişiklikler birlikte ölçüldü. Tek tek katkıları bu karşılaştırmadan çıkarılamaz.

## Bulgular

- **Bekleme** 20 ölçüm aralığında 8.485 gönderimde kaynak bekleme sayacı
  artmadı. İlk yükleme, ayar geçişleri ve diğer çit türleri bu sonucun dışında.
  Önceki 720p ve 1080p kontrolünde sırasıyla 273/273 ve 210/210,
  yenisinde 0/434 ve 0/330. İki yeni kontrolde de altı örneğin her birinde
  472 örnek güncellemesi ve 75.520 bayt matris ve sınır kopyası görüldü.
- **Gölge** Dört ışık açıkken 108 telemetri örneğinde 2.592 yüzün tamamı
  yeniden çizildi. 720p gölge atlası ortalaması 7,55 ms. Yalnız iç ışık
  gölgelerini kapatan turda 1,03 ms. 1080p’de 8,22 ve 1,42 ms.
  [TAA örneklemesi](../../RayTrophiStudio/source/src/Backend/VulkanViewportBackend.cpp#L4347)
  projeksiyonu her kare değiştiriyor. Kamera elemesi kullanan bitki
  gruplarında [gölge imzası](../../RayTrophiStudio/source/src/Viewport/MaterialPreviewShadow.cpp#L1576)
  kamera hacmi revizyonunu da içeriyor. TAA ve gerçekten hareket eden
  nesnelerin etkilerini ayırmak için yüz başına geçersizleşme nedeni ölçülmeli.
- **Yerel hava** Sahne profilinde 720p ortalama 5,17 ms, 1080p 5,05 ms.
  [Bulut zamanı](../../RayTrophiStudio/source/src/Scene/World.cpp#L930)
  her ilerlediğinde cloud_revision artıyor. [Sis anahtarı](../../RayTrophiStudio/source/src/Atmosphere/AtmosphereLocalWeather.cpp#L581)
  kuantalanmış zamana ek olarak bu revizyonu kullandığı için aynı zaman
  diliminde de harita tekrar üretiliyor. Bir sonraki denemede sisin gerçek
  girdilerini koruyup yalnız zaman değişikliğini ayırın.
- **Çarpışma** 720p kontrolde 6.006 OBB çözümünün 5.506’sı önbellek
  isabeti. 737 yüzey yenilemesine karşılık 737 pose_or_handle_miss kaydı var.
  Hareket ve dönüş kaynağı bulunamaması aynı sayaçta. Fizik adımı sayacı
  dönmediği için fizik adımı başına oran hesaplanmadı.

## Beş ek tur ve görüntü kontrolü

Bulut örtüsü 0,34 ve yağış 3,6 mm/saat korunarak yalnız yerel sis geçici
olarak kapatıldı. Yerel hava maliyeti iki çözünürlükte de gönderim başına
0,21 ms’ye indi. 720p 66,62 FPS, 1080p 50,78 FPS. Normal kontrol turlarında
bulut aktarımı 0,079 ve 0,090 ms sürdü. Bulut yuvası çit beklemesi kaydedilmedi.
CPU’da yaklaşık 4,9 ms tasarruf potansiyeli var. CPU ve GPU örtüştüğünden
bu süreyi doğrudan kare süresinden çıkarmayın. Sis tekrar açıldı.

720p’de 0, 12 ve 4,2 m/s turlarında altışar okumada yüklenen örnek sayıları
sırasıyla 26, 472 ve 472. Üçünde de 24 yüz yeniden çizildi. Rüzgârı durdurmak
tek başına önbellek isabeti getirmedi. Sıfır rüzgâr turunda sunumlar 33–51 FPS
arasında değiştiği için buradan rüzgârın FPS etkisi çıkarılmadı.

Ayrı görüntü kontrolünde kamera sabitken 0 → 12 → 0 m/s sırasıyla her hızda
14 kare bellekte incelendi. 1280 × 720 görüntüde sağdaki çamın tepesinde
(x 1100–1183, y 38–100) RGB toplamı 220 altındaki piksellerin ortalama x
konumu 1141,45 → 1146,59 → 1141,44 oldu. Aynı eşikle sabit kulede
(x 493–529, y 132–182) tüm okumalar 510,27–510,52 arasında kaldı.
12 m/s turunda çam tepesi 2,78 piksel aralıkta salındı. Bu, o çamın
görüntüde rüzgâra yanıt verdiğini gösteriyor. Otlar ve istasyon içindeki
hareketli gölgeler ayrıca sınanmalı. Görüntü dosyası oluşturulmadı.

Son kontrolde başlangıç kamera yönü, 1280 × 720, 60 Hz sınırı, Auto,
sahne atmosferi, 4,2 m/s rüzgâr ve 0, 3, 11, 12 numaralı dört gölge
doğrulandı. Kare yakalama kapalı, cihaz kaybı yok. Player açık bırakıldı.

## Eşleştirilmiş turlar

Süreler ms. GPU p95 son en fazla 256 kareden hesaplanır. Güncelleme ve
yerel hava CPU duvar süresidir. İç içe süreler toplanmaz. Yerel hava kapsamı
çalışmayan bulutsuz turlar çizgiyle gösterildi.

| Tur | Yükseklik | Eski FPS | Yeni FPS | GPU | GPU p95 | Gölge | Güncelleme | Yerel hava | Bekleme / gönderim |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sahne | 720 | 41,18 | 59,01 | 13,37 | 14,45 | 7,57 | 15,94 | 5,48 | 0/368 |
| Sahne | 1080 | 32,38 | 50,71 | 18,00 | 19,43 | 8,23 | 18,01 | 5,04 | 0/337 |
| Atmosfer Low | 1080 | 34,97 | 52,09 | 17,66 | 19,42 | 7,55 | 17,44 | 5,07 | 0/347 |
| Atmosfer Low | 720 | 41,57 | 62,69 | 13,11 | 14,07 | 7,24 | 14,23 | 5,15 | 0/419 |
| Sahne | 1080 | 34,34 | 51,01 | 18,03 | 19,58 | 8,21 | 17,94 | 5,04 | 0/341 |
| Sahne | 720 | 41,40 | 63,21 | 13,27 | 14,29 | 7,52 | 14,22 | 5,09 | 0/424 |
| Sahne | 720 | 41,42 | 64,87 | 13,29 | 14,30 | 7,52 | 13,90 | 5,04 | 0/434 |
| Sahne | 1080 | 31,68 | 49,40 | 18,19 | 19,72 | 8,23 | 18,57 | 5,06 | 0/330 |
| Sahne | 360 | 48,49 | 79,74 | 10,05 | 11,02 | 7,43 | 11,07 | 5,06 | 0/530 |
| Bitkiler 10 Hz | 720 | 36,99 | 64,83 | 13,26 | 14,40 | 7,49 | 13,93 | 5,09 | 0/430 |
| Yakın damlalar kapalı | 720 | 41,19 | 65,29 | 13,40 | 14,62 | 7,52 | 13,84 | 5,05 | 0/435 |
| Yağış ve şimşek kapalı | 720 | 43,60 | 69,00 | 12,62 | 13,79 | 7,37 | 13,06 | 5,05 | 0/456 |
| Bulut ve yağış kapalı | 720 | 64,50 | 75,55 | 11,93 | 12,59 | 6,59 | 10,19 | — | 0/501 |
| Sahne | 720 | 41,21 | 65,70 | 13,32 | 14,42 | 7,57 | 13,74 | 5,06 | 0/431 |
| Bulut ve yağış kapalı | 720 | 63,77 | 76,53 | 11,93 | 12,61 | 6,59 | 10,40 | — | 0/507 |
| Bulut ve yağış kapalı | 1080 | 44,73 | 59,86 | 15,44 | 16,62 | 6,76 | 14,98 | — | 0/395 |
| İç gölgeler kapalı | 720 | 67,50 | 79,37 | 6,18 | 7,28 | 1,03 | 11,50 | 5,09 | 0/526 |
| İç gölgeler kapalı | 1080 | 41,93 | 76,96 | 10,56 | 11,59 | 1,42 | 11,88 | 5,08 | 0/510 |
| Raster Performance | 720 | 41,47 | 62,19 | 13,24 | 14,37 | 7,61 | 14,44 | 5,12 | 0/420 |
| Raster Performance | 1080 | 32,57 | 51,51 | 17,97 | 19,49 | 8,35 | 17,80 | 5,06 | 0/344 |
