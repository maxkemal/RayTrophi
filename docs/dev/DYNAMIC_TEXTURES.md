# Canlı materyal ekranları

Materyalin emission kanalında canlı bir osiloskop, animasyonlu GIF, tek
PNG içindeki kareler veya sıralı PNG dosyaları gösterilebilir. Windows'ta
kısa MP4 klipleri ve Player kamera önizlemesi de kaynak olarak seçilebilir.
Ekranı ayrı bir materyale bağla.
Aynı materyali kullanan yüzeylerin hepsi aynı görüntüyü paylaşır.

## Windows medya kaynakları

**MP4 video** kısa yerel klipleri Windows Media Foundation ile yükleme sırasında
çözer. Kareler oyun saatinde sunum zaman damgalarına göre ilerler. Ses oynatılmaz.
320 × 180, 24 FPS, 4 saniyelik bir H.264 klip 96 kare ve yaklaşık 21 MiB tutar.
Dosya boyutu ve açılmış kare sınırları aşağıdaki diğer kliplerle aynıdır.

**Camera preview** Windows Player'da **Camera & room** üzerinden açılan
önizlemeyi veya hareket takibi sırasında üretilen görüntüyü kullanır. Bu
seçim kamerayı açmaz. Aynalama dahil önizleme artık sahnedeki materyalde
de görünür. 640 × 360 RGBA kareleri saniyede en çok 15 kez güncellenir.
Studio'da bağlantı düzenlenebilir. Fiziksel akışı Player sağlar. Kamera
durunca veya bir saniye yeni kare gelmeyince sabit materyal geri gelir.
Akış geri döndüğünde bağlantı yenilenir. Kamera için yalnızca `frames`
ilerler, `frame_count` ve `frame_index` sıfırdır.

```json
[
  {"id":"recording","material":"Media probe / Video","type":"mp4",
   "path":"MediaProbe.mp4","loop":true,"intensity":1},
  {"id":"preview","material":"Media probe / Camera","type":"camera","intensity":1}
]
```

MP4 için `fps` gönderme. Kamera kaydında `path`, `fps` ve `loop` kabul edilmez.
Bu iki kaynağın Android oynatımı yoktur.

## Studio

Material Editor içinde ekran materyalini seç. **Dynamic Texture (Emission)**
bölümünde **Add screen** veya **Edit screen** seç. **Source** listesinden
içeriğe göre bir kaynak seç.

- **Oscilloscope** için sahne değişkenini seç veya adını yaz. Hedef değeri
  sinyalin en net olacağı noktaya, aralığı da bu noktadan uzaklaştıkça
  sinyalin en zayıf olduğu mesafeye ayarla.
- **GIF** için proje klasöründeki bir GIF'i seç. Oynatma hızı dosyadaki
  kare sürelerini izler. Süresi tanımlanmayan veya sıfır olan kare 100 ms gösterilir.
- **Sprite sheet** için bir PNG seç. Sütun ve satır sayısını gir. Görüntü
  eşit boyutlu hücrelere bölünebilmeli. Hücreler sol üstten başlayarak
  soldan sağa ve yukarıdan aşağı okunur. Oynatma hızını FPS alanında ayarla.
- **PNG sequence** için aynı boyuttaki PNG dosyalarını ekle. Klasör eklerken
  ad sırası için `001.png`, `002.png` gibi sabit basamaklı adlar kullan.
  Sırayı yukarı ve aşağı taşıyarak değiştir veya seçili kareyi kaldır.

Dosyalı kaynaklarda **Loop** açıkken son kareden sonra başa dönülür.
Kapalıyken son kare ekranda kalır. Apply taslağı uygular, Cancel taslağı
iptal eder. Kaldırmak için **Remove screen** ve ardından **Apply** seç.
Studio değişiklikleri geri alma geçmişine ekler. Projeye kaynağın ayarları
kaydedilir. Playtest sırasında osiloskopta girdi değerini ve kalite çubuğunu,
dosyalı kaynaklarda kare sırasını ve çözünürlüğü izle.

## Proje ve API

`game_design.dynamic_textures` en çok 16 kayıt içeren bir dizidir. Her kaynak
benzersiz bir `id`, mevcut bir Principled BSDF materyalinin adını (`material`),
kaynak türünü (`type`) ve ışık şiddetini (`intensity`, 0–16) kullanır. Bir
materyale tek kaynak bağlanabilir. Kimlik ve osiloskop giriş adı en çok 64
karakterdir. ASCII harfler, rakamlar, nokta, tire ve alt çizgi kullanılabilir.
Her türe yalnızca kendi alanlarını gönder.

### Osiloskop

Örnek Röle 07 kaydı sahnedeki kanal değerini izler.

```json
{
  "id": "relay_scope",
  "material": "Relay 07 / live scope",
  "type": "oscilloscope",
  "width": 512,
  "height": 256,
  "fps": 30,
  "input": "ss_relay_channel",
  "target": 4,
  "range": 4,
  "noise": 0.7,
  "persistence": 0.82,
  "scanlines": true,
  "intensity": 1.5
}
```

| Alan | Anlam ve sınır |
|---|---|
| `width`, `height` | Piksel cinsinden tam sayı, genişlik 64–1024 ve yükseklik 32–512 |
| `fps` | Kaynağın saniyedeki hedef yenileme sayısı, tam sayı 1–60 |
| `input` | Blackboard üzerindeki `scene` kapsamına ait değişken adı |
| `target`, `range` | Hedef −1.000.000 ile 1.000.000 arasında, aralık sıfırdan büyük ve en çok 1.000.000 |
| `noise`, `persistence` | Parazit ve önceki izin kalıcılığı, 0–1 |
| `scanlines` | Tarama çizgileri için JSON boolean |

Kalite `max(0, 1 - abs(input_value - target) / range)` olarak hesaplanır.

### Dosyalı kaynaklar

Aşağıdaki örnek dizi üç farklı materyali hedefler. Dosya ve materyal adlarını
projendekilerle eşleştir.

```json
[
  {
    "id": "alarm", "material": "Alarm panel", "type": "gif", "intensity": 1.2,
    "path": "assets/screens/alarm.gif", "loop": true
  },
  {
    "id": "radar", "material": "Radar panel", "type": "sprite_sheet", "intensity": 1.5,
    "path": "assets/screens/radar.png", "columns": 4, "rows": 2, "fps": 12, "loop": true
  },
  {
    "id": "boot", "material": "Boot panel", "type": "png_sequence", "intensity": 1,
    "paths": ["assets/screens/001.png", "assets/screens/002.png"], "fps": 8, "loop": false
  }
]
```

- Önce projeyi kaydet. Dosya yolları RTP'nin bulunduğu klasöre göre yazılır.
  Yerel Player ve Android sahne paketlemesi bu medya yollarını izler.
  Projeyi elle taşıyorsan dosyaları aynı göreli yollarla birlikte kopyala.
  Yol en çok 512 UTF-8 baytı olabilir. Mutlak yollar ve `..` dizin
  bileşenleri reddedilir. `loop` belirtilmediğinde döngü açıktır.
- GIF kaynağı `path` alanında bir `.gif` alır. Sprite sheet tek `.png` alır.
  `columns` ve `rows` 1–64 arasında tam sayıdır, çarpımları en çok 128'dir.
  PNG dizisinde `paths` 1–128 adet `.png` yolu içerir. Oynatma bu listeyi
  sırasıyla izler. İki PNG türünde `fps` 1–60 arasında tam sayıdır.
- Dosya başına en çok 16 MiB, kaynak başına en çok 128 kare ve kare başına
  en çok 1024 × 1024 piksel desteklenir. Açılmış karelerin bellek bütçesi
  kaynak başına 64 MiB, sahne başına 128 MiB'dir. Örneğin 512 × 256 RGBA8
  boyutunda 128 kare tam 64 MiB tutar.

### Komutlar

Studio Python çağrısı `rt.game.dynamic_textures` ile IPC yöntemi
`game.dynamic_textures` aynı işlemleri kullanır. IPC erişimi `FilesRead`
ve `SceneWrite` yetkilerini gerektirir.

- `get_authored` kayıtlı ayarları `items` dizisinde döndürür.
- `status`, `items` ile birlikte `runtime` dizisini de verir. `id` ile eşleştir.
  `bound` materyal bağlantısını, `frames` üretilen kare sayısını, `input_value`
  okunan girdiyi, `quality` sinyal kalitesini ve `error` çalışma hatasını gösterir.
  `width` ve `height` tek karenin boyutlarıdır. Dosyalı kaynaklarda `frame_count`
  toplam kare sayısı, `frame_index` sıfırdan başlayan geçerli kare numarasıdır.
  Studio ilk kareyi 1 olarak gösterir.
- `configure` tüm listeyi değiştirir. Playtest'i durdur, mevcut listeyi oku,
  yalnızca amaçlanan kaydı değiştir ve listeyi `config.items` olarak gönder.
  Bir kaynağı kaldırmak için o kaydı listeden çıkar. Boş liste hepsini kaldırır.

Studio Python örneği, yüklü sahnede mevcut bir kaynağın yenileme sıklığını değiştirir.

```python
items = rt.game.dynamic_textures("get_authored")["items"]
scope = next(item for item in items if item["id"] == "relay_scope")
scope["fps"] = 24
rt.game.dynamic_textures("configure", {"items": items})
```

Harici terminalde `scripts/test` dizininden canlı durumu okumak için
şu çağrıyı kullan.

```python
from rt_ipc import RtIpc, PLAYER_PIPE_NAME

client = RtIpc(PLAYER_PIPE_NAME)
try:
    print(client.call("game.dynamic_textures", operation="status")["runtime"])
finally:
    client.close()
```

Player'da `status` ve `get_authored` ile durum okunur. `configure` için Studio'da
Playtest'in durmuş olması gerekir. Geçersiz alanlarda
`dynamic_texture_invalid_<alan>`, yinelenen kayıtlarda
`dynamic_texture_duplicate_id` veya `dynamic_texture_duplicate_material`
hatası beklenir. Reddedilen bir güncellemeden sonra kayıtlı liste korunur.
Proje açılırken bir medya dosyası okunamazsa ilgili kaynağın
`status.runtime` kaydında `error` alanını kontrol et. Dosyayı düzelttikten
sonra kaynağı yeniden uygula veya projeyi yeniden aç.

| Medya hatası | Düzeltme |
|---|---|
| `dynamic_texture_camera_unavailable` | Windows Player'da önizleme veya takibi başlat ve akışın sürdüğünü kontrol et. |
| `dynamic_texture_media_unsupported` | MP4 için Windows kullan veya klibi PNG dizisine dönüştür. |
| `dynamic_texture_unknown_field` | Başka türe ait veya tanınmayan alanı kaldır. |
| `dynamic_texture_invalid_path`, `dynamic_texture_invalid_paths` | Dosya uzantısını, göreli yolu ve dizi uzunluğunu kontrol et. |
| `dynamic_texture_media_missing` | Referans verilen dosyayı projenin ilgili klasörüne koy. |
| `dynamic_texture_media_decode` | Dosyayı doğrula, gerekiyorsa yeniden dışa aktar. |
| `dynamic_texture_invalid_frames` | Kare sayısını, boyutlarını ve hücre bölünmesini kontrol et. |
| `dynamic_texture_media_budget` | Dosya boyutunu, çözünürlüğü veya kare sayısını azalt. |

## Kabul

12 Aralık Windows x64 Release canlı IPC sonuçları

- Player'da MP4 ilerledi, duraklatmada dondu ve devam etti. Studio'da geçersiz
  alanlar ve eksik dosya reddedildi, önceki liste korundu. Döngü kapalıyken
  96 karelik klip 95 numaralı son karede kaldı.
- İki uygulama da 320 × 180 klibi 320 × 192 bildirdi. Media Foundation kaynak
  sorgusu 320 × 180 döndürdü. Görünür alanı ayıran kod sonraki toplu derlemede
  doğrulanacak. IPC testi artık bu deneme dosyasında 320 × 180 ve 96 kare bekliyor.
- Player'da seçili iVCam önizlemesi 17 kare verdi. Durdurunca bağlantı kalktı.
  Kalibrasyon hazır olmadığı için fiziksel takiple eşzamanlı kullanım denenmedi.
  Ayrı balon sahnesinde sentetik kol hareketiyle ilk patlama dört yüzeyi boyadı.
  İkinci patlamada `sources_dropped=14` nedeniyle tam kabul başarısız.
  Tekrarda sürpriz balon 4921 damla üretti, eski test 1800 bekliyordu.
- Ana Son Sinyal görev döngüsü Studio ve Player'da geçti. Görsel panel kabulü,
  paketlenmiş uygulama ve Android oynatımı doğrulanmadı.

Yerel deneme dosyaları `RayTrophiStudio/assets/scenes/son_sinyal/`
altında. Ana projeyi değiştirmeden şu sırayla dene.

1. `MediaProbeVideo.rtp` içinde röleye yaklaş. Desen dört saniyede bir dönmeli.
   Duraklatıp devam et. Studio'da Loop kapalıyken 96. karede kalmalı. Oynatma
   sırasında projeyi kapatıp yeniden aç. Eksik kliple açılan kopyada sabit
   ekran ve `dynamic_texture_media_missing` beklenir. Paketlenmiş Player'da
   aynı göreli yoldaki `MediaProbe.mp4` dosyasını ve oynatmayı doğrula.
2. `MediaProbeCamera.rtp` içinde önce kamera kapalıyken, sonra önizleme ve
   takip açıkken, son olarak kamerayı durdurup tekrar kontrol et. Operatör
   görünümüyle materyalin yönünü karşılaştır. [Balon hareket testi](PLAYER_BALLOON_INPUT_ACCEPTANCE_2026_11_16.md)
   ile hareket denetimini doğrula. Aşağıdaki komutları ilgili durumda ayrı ayrı çalıştır.

```powershell
python -B scripts/test/rt_dynamic_textures_ipc.py --player
python -B scripts/test/rt_dynamic_textures_ipc.py --player --camera off
python -B scripts/test/rt_dynamic_textures_ipc.py --player --camera on
```

Projeyi ilgili uygulamada aç. Depo kökünden ayrı bir terminalde çalıştır.
Komutlar açık projenin yerel `Son_Sinyal.rtp` olduğunu denetler.

```powershell
# Studio, Playtest duruyorken hatalı girdilerin reddi
python -B scripts/test/rt_dynamic_textures_ipc.py --relay --validate
# Studio, aktif Playtest
python -B scripts/test/rt_dynamic_textures_ipc.py --relay --live
# Player, oyun açık ve duraklatma kapalı
python -B scripts/test/rt_dynamic_textures_ipc.py --relay --player
# Röle görevi etkin ve oyuncu cihazın yanındayken J veya K ile bir kademe değiştir
python -B scripts/test/rt_dynamic_textures_ipc.py --player --watch-tuning
```

Genel bir projede tüm kayıtları karşılaştırmak için betiği parametresiz
çalıştır. `--live` ve `--player`, `--relay` olmadan her kaynağın bağlantısını
ve kare ilerlemesini okur. `--validate` kapalı Playtest'te geçersiz örnekler
gönderir ve her reddin ardından kayıtlı listeyi karşılaştırır. Kare sayacı,
bağlantı ve girdi kontrollerini görüntü kabulüyle tamamla.

1. Ayrı bir test sahnesinde ekran materyaline kaynak ekle. Apply ile kaydet.
   Bir alanı değiştirip Cancel ile vazgeç. Yeniden seçince ilk değer görünmeli.
   Geçersiz bir değer dene, hatayı düzelt, uygula, kaydet ve projeyi yeniden aç.
   Kaynağı kaldırıp uygula ve önceki materyal görünümünü kontrol et.
   Geri al ve yinele ile aynı kaydın geri geldiğini ve tekrar kalktığını doğrula.
2. Dar ve geniş panelde desteklenen arayüz ölçeklerinde tüm alanlara klavye
   ve işaretçiyle erişimi, hata metinlerini ve canlı sayaçları denetle.
3. Röle 07'de 84,0–84,6 MHz arasında tara. 84,4 MHz'de dalga netleşmeli.
   Her kademede ibrenin ve sesin tepkisini karşılaştır. Görüntünün doğru
   yönde olduğunu ve aynı odadaki diğer materyallerin etkilenmediğini doğrula.
4. Duraklat, devam et, Playtest'i sonlandır ve yeniden başlat. Kaynakları
   olmayan bir proje açıldığında önceki ekranın bağlantısı kalmamalı.
5. Farklı kare sürelerine sahip bir GIF, 4 × 2 bir sprite sheet ve numaralı
   üç PNG ile kare sırasını ve hızını kontrol et. Tek kareyi, son karede
   durmayı, döngüyü, duraklatmayı ve yeniden başlatmayı ayrı ayrı dene.
6. PNG listesindeki iki karenin sırasını değiştir. Apply, geri al ve yinele
   sonrasında sıralamayı kontrol et. Projeyi kaydedip tekrar aç ve Player'da
   aynı görünümü doğrula. Eksik dosya ve uyumsuz boyut hatalarında önceki
   kaydın korunduğunu kontrol et.
