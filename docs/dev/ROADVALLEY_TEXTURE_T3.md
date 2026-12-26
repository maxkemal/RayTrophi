# Player için kayıt · Windows T3

## Kullanım

Standart RTP, Windows Player'da ve Studio'da önceki gibi açılır. Android için
düzenlenebilir standart kaydı kullanın. Windows'a özel kopya isteğe bağlıdır.

1. Projeyi gömülü dokularla kaydedin. Kaydedilmemiş değişiklik, Playtest,
   kurulum veya süren bir bake varsa işlem başlamaz.
2. T2 deposunda doğrulanmış DDS'ler varsa yeniden bake gerekmez.
3. Studio → File → Save for Player... ile yeni bir .rtp seçin veya mevcut
   Player paketinin üzerine yazmayı onaylayın. Düzenlenebilir proje korunur.
   Menü arka planda çalışır. Hata olursa kapatılabilen bir ileti kutusu açılır.
4. Windows Player'da kopyayı açın. Başka bir makineye aktarırken .rtp,
   .rtp.shared, .rtp.bin ve ilgili sahne dosyalarını birlikte taşıyın.
   Komut Player çalıştırılabilir dosyasını ve motorun kendi dağıtımını üretmez.

Python `rt.project.save_player(path)` ve IPC `project.save_player` aynı kayıt
servisini çağırır. İkisi de sonucu bekler. IPC isteği `{"path":"E:/Output/Game.rtp"}`
şeklindedir. Mevcut Player paketini güncellemek için Python'da
`rt.project.save_player(path, overwrite=True)`, IPC'de `"overwrite": true` kullanın.
Varsayılan olarak mevcut dosyalar korunur. Uzak erişimde FilesRead ve FilesWrite gerekir.
Kaynak proje yolu, kaynak dosyalar ve cache değiştirilmez. Kaydedilmiş proje
dışa aktarılırken kaynakta yeni kayıt görülürse işlem iptal edilir.
Çıktılar geçici klasörde hazırlanır ve RTP en son yayımlanır. Güncelleme
sırasında eski paket dosyaları geçici olarak yedeklenir. Taşıma hatasında
eski dosyalar geri alınır. Geri alma tamamlanamazsa yedek yolu bildirilir.

## Doku seçimi ve biçim

- Geometri ve diğer ikili bölümler bayt bayt korunur. Girdi, sonunda bitişik
  gömülü doku kayıtları olan bir .rtp.bin ve .rtp.shared gerektirir.
- Malzeme referansları ad ve rol bazında toplanır. PNG/JPEG, Studio'nun mevcut
  bellek çözücüsüyle açılır. Yalnızca aynı piksel, kanal, renk uzayı ve sıkıştırma
  reçetesine ait SHA-256 doğrulanmış T2 nesneleri kullanılır. Bake çalıştırılmaz.
- Bütün gerekli roller karşılandığında tek kayıt içine ilgili DDS zincirleri
  yazılır. Aynı kaydın PNG/JPEG baytları kopyalanmaz. Aynı içeriğe sahip
  kayıtlar aynı BIN aralığını paylaşır. Özel kanal, height, ıslak boya, ek tüketici,
  kalite reddi veya eksik varyant durumunda kaynak korunur. Hiç geçerli DDS
  yoksa açık hata döner. Tam mipli DDS, JPEG'den büyük olabilir.
- Kaynakla aynı klasörde sahne bağımlılıkları paylaşılır. Ayrı klasöre kayıt
  ses, arazi, HDRI, gökyüzü katmanı, HUD simgesi ve dinamik görüntü dosyalarını
  proje içi göreli yollarıyla kopyalar. Harici mutlak yolları taşınabilir hale
  getirmez. Başka projeler ve özel oyun modüllerinin ek dosyaları ayrıca incelenir.
- Kök `player_texture_package=1` işareti yalnız Windows Player içindir.
  .shared içinde `mode=embed`, `format=.rtdds` ve yeni offset/size bulunur.
  RTDDS001 sonrasında little-endian uint32 genişlik, yükseklik, bayraklar
  (bit 0 alfa, bit 1 gri) ve varyant sayısı bulunur. Her varyant rol, DXGI,
  kaynak kanalı ve DDS boyutu ile başlar. Ardından başlık dahil DDS gelir.
  Kaydın son 32 baytı önceki tüm baytların SHA-256 özetidir.
- Player, sahneyi değiştirmeden önce kayıtları doğrular. Hasarlı paket
  reddedilir. BC4/BC5/BC7 desteklendiğinde GPU özgün sıkıştırılmış mipleri alır.
  CPU örnekleme ve BC desteklemeyen Windows cihazları için temel seviye de
  bellekte çözülür. BC5 Z bileşeni XY'den hesaplanır. Bu sürüm bellek tasarrufu
  garantilemez. Paketteki kaynak dokular mevcut standart yükleyiciden geçer.

## Doğrulama

17 Aralık 2026 tarihli RoadValley çevrimdışı incelemesinde 378 kayıt ve
39 korunan kullanım görüldü. Bağımsız Python denemesinde 248 kayıt doğrudan
piksel özetiyle, 61 JPEG de önceki Studio geçiş işaretleriyle eşlendi.
309 kayıtta 347 DDS varyantı denetlendi. 38 kayıt birden fazla rol taşıdı.
Python ve Studio JPEG çözücüleri farklı olabildiğinden bu bir ön kontroldür.
Üretim kodu JPEG için de tam piksel özeti ister. Kalite reddi alan iki PNG
kaynak olarak kaldı. Bu sayılar derlenmiş Studio çıktısı değildir.

Derleme sonrası kabul için standart RoadValley ve ayrı kaydı aynı kamera
ve ayarlarla Windows Player'da karşılaştırın. Kopyayı boş ortak cache ile açın.
`python -B scripts/test/player_texture_package.py "E:/Output/Game.rtp"`
komutunda valid=true, beklenen formatlar ve eksiksiz mip zincirleri aranır.
Studio günlüğündeki PlayerPackage satırı gömülü, korunan, tekilleştirilen
kayıt sayılarını ve BIN boyutunu verir. Kaynak dosyaların özetleri değişmemelidir.

## Gün sonu · 17 Aralık 2026

- Dağıtım hedefi `dist/RayTrophiPlayer/scenes/RoadValley_Player/RoadValley.rtp`.
  Studio, 02.22'de ayrı klasöre 13,4 saniyede kaydetti. Doğrulanan paket
  hedefe taşındı. 67 dosyadan yalnız BIN ve shared içeriği değişti.
  BIN 690.234.086 bayt, 297 RTDDS kaydı. Önceki paket yerel olarak
  `docs/dev/.captures/RoadValley_Player_before_30648` altında yedeklendi. (Yedek 2026-12-25 temizliğinde silindi.)
- Materyal 205, yağışın çatı altında kalıp kalmadığını RGB ile kodlar.
  BC4 dönüşümü mavi 73 işaretini silerek istasyonun 64 × 64 m alanında
  yağışı engelliyordu. Yeni pakette 7.822 baytlık PNG korunuyor.
  Açık alan ve çatı altı kontrolleri geçti. Düzeltilmiş dağıtımda canlı
  kar ve yağmur görünümü ayrıca kontrol edilmeli. Yeniden bake gerekmiyor.
- Önceki Player'da tek NPC için iki toplu materyal güncellemesi 287 ve
  283 ms sürdü. Yeni Player oturumunda `material.slot.rebind.bc.1` 31,
  `renderer.material_update_fallback_all` kaydı yok. Kullanıcı takılma
  gözlemedi. Bu sayaçlar yeni dağıtımın yayımlanmasından önce okundu.
- Studio'da üzerine yazma ve kalıcı hata penceresi kodu derleme bekliyor.
  23 çevrimdışı test geçti. Sonraki x64 Release Studio'da geçici bir paketle
  onaylı güncelleme, kaynak koruması ve kilitli BIN durumunda geri almayı sına.

## İlk paket ölçümü · 17 Aralık 2026 · Çatı düzeltmesinden önce

Studio 01.34.55 ile dış IPC kaydı 15,251 sn sürdü. Çıktı
`dist/RayTrophiPlayer/scenes/RoadValley_Player/RoadValley.rtp`.
Kaynak RTP, shared, BIN ve aux SHA-256 özetleri değişmedi. Geometri ve diğer
verilerin ilk 84.741.905 baytı ile 64 bağımlılık kaynakla birebir eşleşti.

| Ölçüm | Standart RTP + mevcut DDS deposu | Windows kopyası + boş DDS deposu |
|---|---:|---:|
| BIN | 569,52 MiB | 658,42 MiB |
| Üç proje dosyası ve aynı bağımlılıklar, harici depo hariç | 617,81 MiB | 706,71 MiB |
| Vulkan malzeme sayfaları | 967,76 MiB | 1.016,84 MiB |
| Vulkan görüntü tahsisleri, sayfalar dahil | 1.317,42 MiB | 1.366,50 MiB |
| BC4 / BC5 / BC7 Vulkan yüklemeleri | 126 / 78 / 174 | 124 / 78 / 126 |
| Bağlı katman ve kullanılan yuva | 468, 55/64 | 468, 55/64 |

67 dosya toplam 741.036.276 bayt. Motor, çalıştırılabilir dosya ve ortak
depo hariçtir. 298 RTDDS kaydı, 38 çok rollü kayıt, 336 geçerli DDS zinciri
(124 BC4, 82 BC5, 127 BC7 sRGB, 3 BC7 lineer). 59 tekrar tekilleştirildi,
14,03 MiB kazanıldı. 58 PNG ve 22 JPEG özgün baytlarıyla korundu.
Kaynak görüntülerin 19'u height, 20'si özel roughness, 17'si ıslak boya
normali, 22'si albedo, ikisi kalite reddi alan albedo ve opaklık girdileri.

Player 01.33.56, 1920×1080, 30 Hz hedef. Her paket testine farklı boş
`RAYTROPHI_TEXTURE_CACHE` verildi. Dizinler boş kaldı. İzleme katmansız
10 saniyede gönderilen kare sayısı 17'den 307'ye çıktı. Başlangıç kamera
ayarları eşleşti. İki ayrı çalıştırmadaki birer karede ortalama mutlak RGB
farkları 4,02 / 3,97 / 4,12 (255 üzerinden). Animasyon zamanı sabitlenmedi.
Bu ölçüm görsel eşitlik kanıtı veya tüm süreç VRAM ölçümü değildir.
