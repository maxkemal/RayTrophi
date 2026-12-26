# G6 • Raster kabuk tüyü

G3–G5, G3b ve G4b sırasından sonra uygulanır. Proje ayarı `fauna.fur_nearest`
bir tamsayıdır. 0 kapatır, varsayılan 4, üst sınır sahnenin 512 hayvanlık
raster kapasitesidir. IPC üzerinden `fauna.set` için `{"fur_nearest":4}` verilir.
Python karşılığı `fauna.set(fur_nearest=4)`, okuma işlemi `fauna.get()`.
Geçersiz değerler isteğin tamamını reddeder. Önceki değer aynı yoldan geri yüklenir.

Tüy boyu ikinci UV kanalının X bileşeninde metre olarak gelir. Negatif uzunluk
sıfıra kırpılır. Eksik UV1, 1,5 mm'yi aşmayan tüy, eksik raster pipeline veya
kapalı ayar gövdeyle devam eder. Blender referansı `scripts/fauna/fur_shells.py`.
UV0'a sabitlenmiş Voronoi hücreleri, yön ve uç daralması bu tarife dayanır.
Kabuklar 4 m'ye kadar 16 katmandır. 20 m'ye kadar kademeli azalır. Katman
yükseklikleri sabit kalır, son katman saydamlaşır. Sıra değişirken sınırdaki
hayvanın payı sonraki adayla mesafe farkının son 50 cm'sinde sıfıra iner.

Aynı gövde satırı ve ortak köşe fonksiyonu kullanılır. Bağımsız zaman ya da rüzgâr
salınımı yoktur. Mevcut raster gövde geçişi renk ve derinlik kullanır, ayrı hız
eki yazmaz. Kabuklar derinlik okumalı, renge karışımlı ve derinlik yazmasızdır.
Gölge atlası ve RT yalnız gövdeyi görür. RT önceki kare kaydı değişmez.

## Kabul

1. `tests/lw_r2.bat` ile varsayılan değer, kapatma, sınır, seçim ve 2101 mesafe
   örneğini kontrol et. `scripts/test/build_creature_model_gpu_test.bat` ile üç
   yerel GLB'nin UV1 boylarını kontrol et.
2. Kullanıcı derlemesinden sonra RoadValley'de aynı kamera ve dört yakın hayvanla
   0 ve 4 ayarlarını karşılaştır. Isınmadan sonra GPU zaman damgalarıyla kabuk
   çizimlerini ölç. Hedef dört hayvanda en fazla 1 ms. RT ve gölgede fark olmamalı.
3. Kamerayı 4–20 m arasında ve dördüncü/beşinci hayvan sınırında hareket ettir.
   Sabit UV deseni, ayakta kısa tüy, gövdeyle eşzamanlı yön değişimi, gölgede
   doğru aydınlatma ve uzaklaşırken kesintisiz geçiş beklenir.
