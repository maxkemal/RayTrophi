# Studio ve Player atmosferi

## 22 Aralık 2026 canlı karşılaştırma

İki uygulamada aynı RoadValley kopyası, 73° FOV ve aynı kamera kullanıldı.
Studio Material, Player 1280×720. Başlangıç ayarları geri alındıktan sonra
`--compare-player` geçti. Cihaz kalite farkı bildirilmedi.

| Ölçüm | Studio | Player |
|---|---:|---:|
| Etkin grup ve bitki | 12 / 35698 | 12 / 35698 |
| Yağmur, +8 °C, 12 mm/sa, örtü değişimi/s | 0,0497 | 0,0495 |
| Kar, −8 °C, 12 mm/sa, örtü değişimi/s | 0,0502 | 0,0500 |
| %50 sabit kar, aynı yüzey noktası | 4 cm | 4 cm |
| Nesne karı dörtgenleri | 30 | 30 |
| ss_hl_fir 0, 6 m/s rüzgâr, ortalama eğim | 1,56° | 1,50° |
| ss_station_grass_lush 708, 9 m/s, iki örnek | 4,93° / 4,18° | 4,32° / 4,40° |

Eğimler zaman ve rüzgâr fazına bağlı. Oranlar yaklaşık dört saniyelik
aralıklarda global amount üzerinden ölçüldü. Studio önizleme süresi ve
Player ağaç probu saati kullanıldı. Duvar saati yük altında farklı ilerledi.
Grup değiştirince ilk GPU okuması eski örnek olabilir. Kimliği doğrula.

Studio viewport near_precip örneği −6 °C ve 4250 m tabanda rüzgâr yönü
250° ve 160° iken yerel yağış göstermedi, 340° yönünde kar 0,81–0,83 mm/sa.
Yüzey hesabı genel yağış sinyalini kullanıyor. Player bu sorguyu desteklemiyor.
Sabit kar örtüsünde ve yağmurda Player görüntüsü gözle daha koyu. Renk
eşitliği ve kapanma nedeni ayrıca incelenmeli. Görüntüler bellekte incelendi.

## Kullanım

World → Live Atmosphere, Player'ın gökyüzü kontrolünü, dokuz hava kartını ve
ayrıntı sekmelerini kullanır. Nishita güneş saatini etkinleştirir. Material
görünümünde önce Rainy ya da Snow seç. Zaman çizelgesini duraklat ve
Live weather ile hareketi başlat. Pause weather son anı tutar. Sahne
zamanını değiştirince önizleme saati bırakılır. Oynatma ve Studio oyun
testi sahne veya oyun zamanını kullanır. Büyük zaman atlamaları ve geri
sarmada yerel yüzey alanı yeniden kurulur. Geçmiş simülasyon tekrar oynatılmaz.

Weather → Accumulate and dry sıcaklık ve yağışa göre su ve kar miktarını
ilerletir. Elle düzenlemek için kapat. Local surface bölümünde kamera
çevresindeki alanı, nesne karını ve oturum anlık görüntülerini denetle.
Kar hazır ayarı −6 °C, 8 mm/sa ve %40 başlangıç örtüsü kullanır.
Yağmur hazır ayarı %65 ıslaklık ile başlar. Yağışın kameraya ulaşması
ilk katmana, yerel kaplamaya ve çatı haritasına bağlıdır. Düşük kalite
yakın damlaları kapatabilir. Rüzgârı izleyen su ve bitki grupları iklim
yönünü kullanır. Vegetation Studio'daki ayrı 60 saniyelik rüzgâr denemesi
açıkken bitki animasyonunda o saat önceliklidir.

Vegetation → Shape → Season içinde gün seçtikten sonra Apply day to weather
ile sıcaklığı, kar örtüsünü ve otomatik yüzey tepkisini bir kez uygula.
Bu işlem mevcut hava dizisini keser. Yağış hızı ve rüzgârı korur.
Ilıman kuzey iklimi için yaklaşık −6 ile 23 °C aralığı bir sanat ayarıdır.
Bitkilerin tariflerini topluca değiştirmez. Mevsim önizlemesi dünyayı
kendiliğinden düzenlemez.

## Kayıt ve geri alma

Studio ve Player aynı PlayerAtmosphere komutlarını ve WeatherSurfaceField
hesabını kullanır. Undo son atmosfer düzenlemesine döner. Restore scene
oturum başındaki atmosfere döner. Lensin ayrı geri alma geçmişi vardır.
Hava önizlemesi gerçek dünya ayarlarını değiştirir. Duraklatmak bu
ayarları geri almaz. Yerel alanın anlık görüntüsü oturuma özeldir.

Studio proje dosyasını kendi normal kayıt akışıyla yazar. World ayarları
sahne ile saklanır. Save & profiles → Use current cycle and surface, RTP
başlangıcındaki playback bloğunu güncel döngü ve otomatik yüzey ayarlarıyla
değiştirir. Mevcut başlangıç komutları bu işlemle değişeceği için kaydetmeden
önce kontrol et. Clear startup playback eski oynatma ayarlarını kaldırır.
Ardından projeyi normal biçimde kaydet. Açık hava dizisi ve önizleme süresi
bu blokta saklanmaz. Studio profilleri oturum boyunca projeler arasında
kullanılır. Player'ın cihaz tercihlerine yazılmaz. Player'ın kalite
tercihleri aynı RTP üzerinde farklı çözünürlük veya yakın yağış üretebilir.

## IPC ve betik

Studio dış istemcisi ve Python aynı operation ve config nesnesini kabul eder.
Player tarafında karşılığı player.operator içindeki atmosphere.* komutlarıdır.

```python
from rt_ipc import RtIpc

client = RtIpc()
def atm(operation, **config):
    return client.call("world.atmosphere", operation=operation, config=config)

print(atm("status")["presets"])
atm("preset", name="snow")
atm("apply", auto_surface=True, wind_angle=45, wind_mps=6)
atm("preview", enabled=True)
# Sonraki karelerde durum ve yüzey bilgisi okunur.
print(atm("status")["surface_field"])
atm("preview", enabled=False)
client.close()
```

Studio betik örneği `rt.world.atmosphere("apply", {"rain_mm_h": 12, "form": "rain"})`.
Desteklenen işlemler status, apply, preset, preview, season, startup, undo,
reset, lens_set/clear/undo, profile_save/load/delete/list ve
field_capture/restore/sample/object_snow. preview ve startup mantıksal
enabled, season tam sayı day (1–365) alır. Eksik türler, geçersiz aralıklar,
bilinmeyen komutlar ve Player'a özel doğrudan dosya kaydı reddedilir.
Studio aktif son render sırasında düzenlemeyi reddeder.

## Kabul

- Çevrimdışı denetim için `python -B scripts/test/test_studio_atmosphere.py`.
- Açık Studio'da `python -B scripts/test/rt_studio_atmosphere.py` yalnızca okur.
  `--exercise` temiz, boş, duraklatılmış, kaydedilmemiş test sahnesi gerektirir.
  Test yeni proje açmaz. Ayarlar geri alınsa da değişiklik işareti kalabilir.
- Aynı RTP iki uygulamada açıkken `--compare-player` sabit atmosferi
  karşılaştırır. Döngü, otomatik birikim, hava dizisi ve önizlemeyi durdur.
  Cihaz kalite farkları ayrı raporlanır. Görsel eşitlik ayrıca incelenir.
- RoadValley kopyasında aynı kamera ve kaliteyle yağmur, kar, sis, rüzgâr,
  çatı altı, yüzey birikimi, erime, yakın damlalar, lens ve nesne karını
  kontrol et. Durgun ve hareketli kare maliyetlerini ölç. Dar ve geniş
  yerleşimde klavye, işaretçi, ölçek, Undo ve proje açılışını doğrula.
