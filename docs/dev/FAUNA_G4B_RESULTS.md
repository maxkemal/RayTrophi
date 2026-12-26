# G4b • Poz tablosu

Aşağıdaki tablo G4b ölçümündeki model sürümlerini gösterir. C1 sonrası yeni animasyonlarla ölçülen değerler [G7 ve G8 notunda](FAUNA_RUNTIME_MODELS.md) yer alır.

G3b üstüne uygulanır. Model başına tek tablonun poz kısmı ölçülür.
Doku, yüzey, indeksler ve pişirme sırasındaki geçici bellek bu bütçenin dışındadır.
MB ondalıktır. Girdi, yerel üç GLB'nin bütün klipleridir.

| Model | Köşe | Önce (bayt) | Sonra (bayt) | En büyük hata (mm) | Ayak bölgesi (mm) | Doku (bayt) |
|---|---:|---:|---:|---:|---:|---:|
| red_deer | 9226 | 158539584 | 24762008 | 1,94998 | 0,0999864 | 68507276 |
| wolf | 12778 | 130642272 | 23253400 | 1,95000 | 0,0999990 | 44739428 |
| fox | 11868 | 121338432 | 20524480 | 1,94999 | 0,0999977 | 44739428 |

`scripts/test/build_creature_model_gpu_test.bat` bir Vulkan cihazı açmadan
GLB'leri okur. Dosyalar `RayTrophiStudio/assets/fauna/models` altında varsa
her model için sonuç yazar. Üç satır da görünmelidir. Yerel dosyalar dağıtılmaz.

Her klibin kendi sınır kutusu vardır. Konum bileşenleri 16 bit, normal iki
8 bit oktahedral bileşenle saklanır. Yürüyüş, koşu, uçuş ve yüzmede 30 Hz korunur.
Idle, rest, graze ve alert kliplerinde her üç örnekten biri ana karedir.
Döngünün son aralığı kısaysa ilk kareye kendi süresinde bağlanır.
Eksik örneklerin doğrusala göre hatası 1,95 mm'yi aştığında 32 köşelik maske
ve sıra numarası ile yalnız ilgili örnek saklanır. Klibin en alt 10 cm'sinde
eşik 0,1 mm'dir. GPU özgün faz ve geçiş ağırlıklarıyla iki komşuyu karıştırır.

Hata, aynı 30 Hz referans fazındaki Öklid uzaklığının bütün köşe ve karelerdeki
en büyük değeridir. İki doğrusal örnek arasında fark bu uç değerlerle sınırlıdır.
Bu ölçüm kaynak animasyonun kendi ayak kaymasını ya da zemin temasını değerlendirmez.
Canlı kabulde dururken sabit pati, diz geçişi, adım ve döngü birleşimi izlenmelidir.
