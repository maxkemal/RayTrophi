# Proje arşivi · RTPACK01

18 Aralık 2026 · Çevrimdışı depolama ve geri yükleme denemesi.

`scripts/rtp_archive.py` Python 3 ile yerel Blosc kütüphanesini çağırır.
Varsayılan kütüphane `x64/Release/blosc.dll`. Başka bir kurulumda
`--blosc` seçeneğini komuttan önce ver. Studio ve Player normal RTP'yi
açmaya devam eder. Arşivi yeni bir klasöre çıkardıktan sonra aç.
Bu yöntem çalışan projedeki RTP8 ofsetlerini, Android'e aktarma düzenini
ve bellek eşlemeli doku erişimini korur.

## Kullanım

Diske kaydedilmiş ve yazımı bitmiş bir proje seç. Arşiv adı ve geri
yükleme dizini henüz mevcut olmamalı. Kaynak dosyalar değişmez.

```powershell
python -B scripts/rtp_archive.py pack ./scenes/Example.rtp ./Example.rtpz
python -B scripts/rtp_archive.py verify ./Example.rtpz
python -B scripts/rtp_archive.py unpack ./Example.rtpz ./Example-restored
python -B scripts/test/test_rtp_archive.py
```

Kapsam RTP, varsa aynı adlı `.bin`, `.shared`, `.aux.json` ekleri,
`game_design` altındaki `cache_asset` ile bağlı 004/005 klipler ve
`audio.assets` içinden `<proje>_audio/` altına bağlı WAV, OGG, MP3 ve FLAC dosyalarıdır.
Henüz kaydedilmiş bir aksiyona bağlanmamış klipleri eklemek için
`pack` komutuna her dosya için `--clip fx/dem/sand.rtvfx` ekle.
Harici sesleri, dosya yoluyla yüklenen dokuları ve diğer bağımlılıkları
ayrıca koru. Dağıtım için Player paketleyicisini kullan.

## RoadValley denemesi

Test kopyasının 4 proje dosyası, 8 bağlı efekt ve 57 ses dosyası
673.411.188 bayttan 621.055.653 bayta indi (%7,77). Arşiv oluşturma
ve doğrulama 3,94 s, yeni dizine çıkarma 1,19 s sürdü. Tek yerel koşuda
69 dosyanın kaynak ve geri açılmış SHA-256 değerleri eşleşti.
İki uzun DEM deneme klibi sahneye kaydedilmediği için arşiv dışındadır.
Ana ikili 605.602.914 bayttan 581.909.451 bayta indi. Gömülü dokular
tek başına 513.451.958 bayttır. Çalışan projenin disk biçimi değişmedi.

### UX5 ile yeniden kaydedilen kopya · 18 Aralık

Önceki arşivin 69 dosyasının SHA-256 değerleri kayıt öncesindeki kaynaklarla
eşleşti. İki aktörle kaydetme ve yeniden açma sonrası yeni kopya geçici
RTPACK01 arşivine yazılıp tekrar okunarak doğrulandı. Yeni JSON girintisizdir.
Bu farkı arşiv kazancına katmamak için aynı sürümün giriş ve çıkışı ölçüldü.

| Grup | Kaynak (bayt) | Arşiv (bayt) | Azalma |
|---|---:|---:|---:|
| 4 proje dosyası | 608.771.696 | 582.966.439 | %4,24 |
| 8 bağlı efekt | 17.807.799 | 4.018.776 | %77,43 |
| 57 ses | 44.818.954 | 33.849.056 | %24,48 |
| Toplam, arşiv başlığı ve tablo dahil | 671.398.449 | 620.838.621 | %7,53 |

Arşivde 50.559.828 bayt kazanıldı. Normal kayıt sırasında animasyonların
23.458.614 baytlık bloğu zaten zlib ile 12.913.114 bayta inmişti. Bu kazanç
arşiv kazancına ikinci kez eklenmez.

## Dosya düzeni

Tüm sayılar little-endian. Başlık `<8sI32s>` içinde RTPACK01, UTF-8
dosya tablosunun bayt uzunluğu ve tablonun SHA-256 özeti bulunur.
Tablo en fazla 1 MiB uzunluğunda bir JSON dizisidir. Her girdide
`name` ve sıkıştırılmamış bayt sayısı `size` bulunur.

Dosyalar tablo sırasıyla en çok 1 MiB bloklara bölünür. Her bloğun
`<III>` başlığı depolanan uzunluk, depolanan CRC32 ve ham CRC32 içerir.
Uzunluk beklenen ham boyuta eşitse blok doğrudan kopyalanır. Daha kısa
bloklar Blosc LZ4 seviye 1 kullanır. Sayısal ikili verilerde dört bayt
shuffle uygulanır. RTVFX005 kendi sıkıştırmasını korur. Dosya sonunda
32 bayt ham SHA-256 bulunur. Bunlar bozulma denetimleridir, imza değildir.

Yazıcı geçici arşivi yeniden okuyup doğrular ve aynı dosya sisteminde
hard link ile yayımlar. Çıkarma geçici bir dizinde tamamlanır. Hatalı
yol, yinelenen ad, bozuk veri, kesik dosya ve sonda fazlalık reddedilir.
Arşivi açarken sıkıştırılmamış toplam boyut kadar disk alanı gerekir.
