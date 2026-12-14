# Son Sinyal · Player performans ölçümü

12 Aralık 2026 · Ryzen 7 5700X · RTX 3060 · 32.0.16.2124 · Vulkan raster · x64 Release

## Yöntem

Son_Sinyal_Exterior.rtp, sabit kamera (32, 1,43, 43), 73° görüş açısı. Pencere 1680 × 945.
Gerçek iç çözünürlük Player ve GPU telemetrisinde doğrulandı. 360p için 720p taban ve
%50 ölçek kullanıldı. 720p ve 1080p için ölçek %100. Grafik profili Auto, atmosfer
sahne ayarı, 195 çizim çağrısı ve yaklaşık 1,65 milyon görünür üçgen. Simülasyon
ve hava akmaya devam etti. Her turda 3 saniye ısınma ve ardından 1,07 saniye arayla
altı sayaç okuması yapıldı. 20 ön plan turunun her örneğinde sunum doğrulandı.
Arka plandaki ilk sekiz teşhis turu tabloya alınmadı.

FPS, saniyelik sunum pencerelerinin ortalamasıdır. Kare süresi 1000/FPS.
GPU p95 son en fazla 256 karenin 95. yüzdeliğidir. GPU süreleri, CPU güncellemesi
ve simülasyon iç içe geçebilir. Sütunlar toplanmaz. Güncelleme, advanceRuntime
duvar süresidir ve GPU beklemelerini de içerebilir. Simülasyon, ölçülen
player.advance.simulation_tick çağrılarının ortalamasıdır. Bütün süreler ms.

| Tur | İç yükseklik | FPS | Kare | GPU | GPU p95 | Gölge | Ana geçiş | Post | Güncelleme | Simülasyon | Sunum | Drain / gönderim |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sahne | 720 | 41.18 | 24.29 | 13.72 | 14.56 | 7.95 | 4.48 | 0.66 | 22.75 | 5.92 | 0.37 | — |
| Sahne | 1080 | 32.38 | 30.88 | 18.13 | 19.53 | 8.42 | 7.27 | 1.49 | 29.26 | 7.04 | 0.46 | — |
| Atmosfer Low | 1080 | 34.97 | 28.60 | 17.80 | 19.23 | 7.77 | 7.33 | 1.76 | 27.06 | 6.08 | 0.37 | — |
| Atmosfer Low | 720 | 41.57 | 24.05 | 13.56 | 14.46 | 7.64 | 4.51 | 0.78 | 22.54 | 5.69 | 0.36 | — |
| Sahne | 1080 | 34.34 | 29.12 | 18.19 | 19.60 | 8.44 | 7.30 | 1.50 | 27.56 | 5.82 | 0.38 | — |
| Sahne | 720 | 41.40 | 24.16 | 13.72 | 14.60 | 7.95 | 4.47 | 0.66 | 22.65 | 5.63 | 0.35 | — |
| Sahne | 720 | 41.42 | 24.14 | 13.73 | 14.61 | 7.95 | 4.49 | 0.66 | 22.67 | 5.42 | 0.34 | 273 / 273 |
| Sahne | 1080 | 31.68 | 31.57 | 18.47 | 21.30 | 8.46 | 7.34 | 1.71 | 29.87 | 6.57 | 0.48 | 210 / 210 |
| Sahne | 360 | 48.49 | 20.62 | 10.43 | 11.25 | 7.85 | 1.92 | 0.19 | 19.13 | 5.44 | 0.35 | 318 / 318 |
| Bitkiler 10 Hz | 720 | 36.99 | 27.03 | 13.78 | 14.62 | 8.04 | 4.45 | 0.66 | 25.30 | 6.48 | 0.50 | 247 / 247 |
| Yakın yağış kapalı | 720 | 41.19 | 24.28 | 13.85 | 14.74 | 7.96 | 4.47 | 0.78 | 22.77 | 5.63 | 0.36 | 271 / 271 |
| Yağış ve şimşek kapalı | 720 | 43.60 | 22.94 | 13.02 | 13.94 | 7.77 | 4.46 | 0.15 | 21.42 | 5.53 | 0.36 | 288 / 288 |
| Bulut ve yağış kapalı | 720 | 64.50 | 15.50 | 12.08 | 12.52 | 6.81 | 4.49 | 0.15 | 14.16 | 3.56 | 0.30 | 422 / 422 |
| Sahne | 720 | 41.21 | 24.27 | 13.74 | 14.60 | 7.96 | 4.48 | 0.66 | 22.75 | 5.61 | 0.36 | 272 / 272 |
| Bulut ve yağış kapalı | 720 | 63.77 | 15.68 | 12.05 | 12.45 | 6.78 | 4.49 | 0.15 | 14.32 | 3.80 | 0.31 | 413 / 413 |
| Bulut ve yağış kapalı | 1080 | 44.73 | 22.36 | 15.41 | 16.35 | 6.81 | 7.34 | 0.33 | 20.38 | 6.37 | 0.54 | 302 / 302 |
| İç ışık gölgeleri kapalı | 720 | 67.50 | 14.82 | 6.28 | 7.37 | 1.09 | 3.89 | 0.66 | 13.74 | 3.36 | 0.30 | 377 / 446 |
| İç ışık gölgeleri kapalı | 1080 | 41.93 | 23.85 | 11.06 | 14.23 | 1.58 | 6.71 | 1.84 | 22.50 | 6.37 | 0.47 | 262 / 281 |
| Raster Performance | 720 | 41.47 | 24.11 | 13.63 | 14.58 | 8.02 | 4.32 | 0.66 | 22.59 | 5.63 | 0.36 | 272 / 272 |
| Raster Performance | 1080 | 32.57 | 30.70 | 18.08 | 19.54 | 8.52 | 7.14 | 1.47 | 29.07 | 6.56 | 0.46 | 215 / 215 |

## Darboğazlar ve öncelik

1. Dört iç nokta ışığının gölgeleri kapalıyken GPU 720p'de 6,28 ms,
   1080p'de 11,06 ms. Işıklar yanıyor. Sadece gölge bayrakları değiştirildi.
   ss_station_entry_key, ss_station_test_key, ss_east_transfer_key ve
   ss_east_reserve_key için [ışık başına altı görünüm](../../RayTrophiStudio/source/src/Viewport/MaterialPreviewShadow.cpp#L891)
   hazırlanıyor. Dışarıdan görünmeyen odalar için gölge güncellemesini sınırlamayı
   ve sabit odaların gölgelerini önbelleğe almayı önce deneyin.
2. Kontrol turunda 273/273 ve 210/210 karede raster dönüş paketi ve kaynak
   bekleme sayacı arttı. Tam geometri kurulumu sıfır. Sunum çiti 0,002–0,003 ms.
   [Tek kopya örnek tamponu](../../RayTrophiStudio/source/src/Backend/VulkanBackend_Raster.cpp#L584)
   değişmeden önce [kare halkası bekleniyor](../../RayTrophiStudio/source/src/Backend/VulkanViewportBackend.cpp#L343).
   Sayaç bu çağrının tek neden olduğunu veya beklemenin süresini kanıtlamaz.
   Sonraki deneyde çağrı noktasına göre bekleme süresi ölçülmeli. Güvenli
   iyileştirme adayı kare başına ayrı dönüş ve sınır tamponlarıdır.
3. 720p'de yalnız yakın damlaları kapatmak FPS'yi değiştirmedi. İlk bulut
   katmanını, yağışı ve şimşeği birlikte kapatmak 63,8–64,5 FPS verdi.
   Yüzey ıslaklığı ve genel sis aynı kaldı. GPU kazancı yaklaşık 1,7 ms iken
   toplam kare kazancı 8,5 ms. Simülasyon adımları ve senkronizasyon da değişiyor.
   Bu farkın tamamı bulut shaderına atfedilemez.
4. Kontrol turunda simülasyon zaman çizelgesi 4,15 ve 4,83 ms. Bitki
   dönüş hesabı 0,037 ve 0,042 ms. 10 Hz testi tek başına kazanç göstermedi.
   Bunlar GPU tarafındaki bitki gölge ve çizim maliyetini kapsamaz.

## Tekrar

Depo kökünden açık Player ve sabit kamerada
`python -B scripts/test/rt_player_atmosphere_perf.py --full` çalıştırın ve
beş saniye içinde Player'ı öne getirin. Test geçici ayar değişiklikleri yapar.
Aktif bir atmosfer senaryosu olmamalı. Sonuçlar docs/dev/.captures altına yazılır.
Oyunu kaydetmez. Sahne testi esnasında kullanıcı ayarlarını değiştirmeyin.

Ölçüm sonrası ilk değerler doğrulandı. 1280 × 720, 60 Hz sınırı, Auto raster,
sahne atmosferi, dört iç ışık gölgesi açık. Normal gösterimde HUD açık,
sürekli ölçüm kapalı. Son kontrolde 41,65 FPS. Atmosferin düşük profili,
geri alma, güneş saati, panel açılışı, çatı bağlantısı ve ortam ses kazançları
canlı IPC testinden geçti.
