# Son Sinyal • Player performans devri • 12 Aralık 2026

**14 Aralık ek ölçümleri** · [RoadValley kar, yağmur ve obje karı sonuçları](SON_SINYAL_ROADMAP.md#roadvalley-perf-1214).
Gece denemelerinin koşulları ve yeni Player'da tekrarlanacak ölçümler bu bölümde.

[20 turluk ölçüm](PLAYER_PERF_1212.md) · [Atmosfer kontrolleri](PLAYER_ATMOSPHERE.md) · [Ölçüm betiği](../../scripts/test/rt_player_atmosphere_perf.py)

## İkinci paket · x64 Release Player derlemesi ve canlı ölçüm bekliyor

Yerel sis artık bulut saatinin her adımında değişen genel sürüm numarasını
kullanmıyor. Sis girdileri değişince harita güncellenir. Fırtına açıkken
zaman 10 saniyelik dilimlere ayrılır. Sabit ayarlarda
`atmosphere.cloud.fog_rebuild` çağrı sayısını kare sayısıyla karşılaştır.
Sis gücünü değiştirince ve kapatıp açınca görüntünün güncellendiğini doğrula.

4096 atlas kullanan destekli GPU'larda karma perspektif yüzlerinin sabit opak
derinliği için 32 MiB tampon ayrılır. Hareketli nesneler, alfa kesimli yüzeyler,
scatter ve kamera elemesinden geçen çizimler geri yüklenen tabana eklenir.
Tampona sığmayan yüzler ve 2048 atlas eski yolu kullanır. Shader ve ABI değişmedi.

1. Aynı dış sahne, kamera, ışıklar ve atmosferle 720p ve 1080p ölç.
   Player açıkken `python -B scripts/test/test_player_shadow_weather.py --live`
   üç saniyelik salt okunur örnek alır. Kapsam hiç çalışmadıysa sonuç null olabilir.
2. `raster.shadow.static_store` ve `raster.shadow.static_restore` toplu kopya
   kayıtlarını sayar. Bunlar GPU süresi veya yüz sayısı değildir. Tüm yüzler
   kirli kalsa da çizim sayısı ve GPU shadow_atlas süresi azalabilir.
   Aynı testi Player'ı `RT_SHADOW_STATIC_DEPTH=0` ile yeniden başlatarak karşılaştır.
3. Hareketli nesne ışık yüzünü terk ederken iz, ışık hareketi ve kalite
   değişiminde eski gölge, bitkilerde donma olup olmadığını kontrol et.
   Bekleme uyarısı çıkan karelerde GPU süreleri ve CPU beklemesini ayrı kaydet.

## Kesinti sonrası uygulama · 12 Aralık 2026

[22:39 Release Player ölçümü](PLAYER_PERF_RELEASE_1212.md) tamamlandı.
720p 63,20 FPS, 1080p 50,37 FPS. Öncelik sabit kamerada 24/24 gölge yüzünün
yeniden çizilmesi ve yerel sis haritası. Aşağıdaki referans önceki sürüme aittir.
Sahneye özel adlar yalnız teşhis içindir.

- **A** Nokta ışığının her yüzü için kamera düzlemlerine göre tepe ve dört uzak
  köşe sınanıyor. Şiddet eşiğiyle kesme kaldırıldı. İlk atlas dolduruluyor.
  `RT_SHADOW_ATLAS_CACHE=0` ile ayrı bir süreçte hem yüz atlama hem imza
  isabeti kapanır. `shadow_views_total - shadow_views_dirty - shadow_views_cached`
  kamera nedeniyle atlanan yüzleri verir. İskeletli tek örnekler kemik paleti
  sınırını kullanır. Güvenilir sınır yoksa çizim korunur. Örnek dönüşü, poz ve
  yerinde geometri güncellemeleri imzaya girer. Işık toplamları
  `viewport.frame_timings.shadow_lights` içindedir. Dolaylı çizimde üçgen
  sayısı hâlâ tek örnek tahminidir. Yüz başına GPU zaman damgası yoktur.
- **B** Matris, sınır ve kamera yüklemeleri kare yuvasına aittir. Ortak dolaylı
  komut ve sıkıştırılmış matrisler için önceki okumalar sıralanır. CPU görünürlük
  sayısını yuvanın önceki tamamlanmış kopyasından okur. İki yuva için ek sonuç
  belleği mesh kapasitesi başına 32 bayttır. `last_frame_instance_upload_bytes`
  gerçek matris ve sınır kopyalarını, `last_frame_instance_uploads` güncelleme
  yolundaki örnek sayısını verir. Tek karede birden fazla bekleme olabilir.
  `perf.list` içinde `raster.drain.*` çağrı yeri toplamlarını kullanın.
- **C** `atmosphere.cloud.*` altında world_packet, local_weather, revision,
  cache_hit, dispatch, resources, package, upload, fence_wait ve submit
  izlenir. Süreler CPU duvar saatidir. dispatch alt süreleri içerir, upload
  da fence_wait ve submit içerir. Toplamayın. Sabit kamerada aynı sahneyi
  ayrı Player sürecinde `RT_PERF_FREEZE_CLOUD_TIME=1` ile ölçün. Sahne bulut
  zamanı ve sürüklenme sabit kalır. Yerel hava aynı zamanı alır. Hava olayları
  için normal turu ayrıca doğrulayın. İki deneme değişkenini sonra kaldırın.
- **D** Canlı düz mesh araması yalnız liste sırasını hatırlar, her isabette
  tür ve ad yeniden doğrulanır. Silme, yeniden sıralama ve isim değişiminde
  taramaya döner. `sim.collider.*` olay sayaçlarında count değerini okuyun.
  `RT_PERF_COLLIDER_NODE` tam nesne adına ayarlanırsa eşleşen olaylar bir de
  `.selected` ile görünür. epoch_change global nesil değişimini ilk gören
  çağrıdır. epoch_or_pose_refresh iki olasılığı birlikte gösterir. Geometri
  ve dönüş geçersizleştirmeleri korunur. Betikte `collider_calls_per_step`
  aynı aralıktaki çağrı sayısını `sim.timeline.step` sayısına böler. Adım yoksa
  null döner. Eski 720p kontrolünde 273 gönderim ve 6.358 OBB çözümü var,
  adım sayısı yok. Gönderim sayısını fizik adımı yerine kullanmayın.
- **Rüzgâr** Player artık yalnız bitki hareketi olduğunda da raster dönüşlerini
  eşitler. Değişmeyen açı yeniden gönderilmez. 0 ve 12 m/s ile yakın çekimde
  ot ve çamı ayrı sınayın. Çamın 1° sınırı değişmedi.

Yeni başlıkları da taşıyın — `Viewport/RasterShadowStats.h` ve
`Physics/ColliderPerf.h`. Shader ya da GPU veri düzeni değişmedi.
Çevrimdışı kontroller depo kökünde çalışır.

```powershell
python -B -m unittest discover scripts/test -p test_player_perf_counters.py
python -B scripts/test/test_player_atmosphere.py
python -B scripts/test/check_rayfusion_multilight_shadow_contracts.py
```

## Referans

Son_Sinyal_Exterior.rtp, Ryzen 7 5700X ve RTX 3060, Vulkan raster Auto,
atmosfer sahne profili. 60 Hz sınırı ölçüm sırasında kapalı. Aynı kamerada
360p 48,5 FPS, 720p 41,3 FPS, 1080p 32,8 FPS. GPU ortalaması 720p’de
13,73 ms, 1080p’de 18,26 ms. CPU ve GPU zamanları örtüşebilir. Farklı
denemelerdeki kazançları toplamayın. iGPU henüz ölçülmedi.

## A · İç mekân gölgeleri

Dört iç nokta ışığının yalnız gölgelerini kapatmak 720p’de 67,5 FPS,
1080p’de 41,9 FPS verdi. Her ışığın altı yüzü var. İlk inceleme noktası
[MaterialPreviewShadow.cpp](../../RayTrophiStudio/source/src/Viewport/MaterialPreviewShadow.cpp#L891).

1. Işık ve yüz başına çizim, üçgen, güncelleme ve mümkünse GPU süresi kaydedin.
2. Görünür yüzeyleri etkileyemeyen ışıkları güvenli biçimde eleyin. Işık
   merkezinin kamera dışında kalması tek başına yeterli değildir.
3. Sabit gölge yüzlerini önbelleğe alın. Işık, atlas yerleşimi veya gölge
   düşüren geometri değiştiğinde ilgili yüzleri yenileyin.
4. Dış avlu, kapı eşiği ve içeride hareketli obje ile sınayın. Işık sızıntısı,
   eski gölge ve ani geçiş olmamalı. Dört gölgeyi kalıcı kapatmayın.

## B · Kareler arası GPU beklemeleri

Kontrol turlarında 273/273 ve 210/210 gönderimde kaynak bekleme sayacı arttı.
Bu sayaç beklenen milisaniyeyi göstermiyor. Sunum çiti yalnız 0,002–0,003 ms.
[Örnek tamponu yazımı](../../RayTrophiStudio/source/src/Backend/VulkanBackend_Raster.cpp#L584)
ve [kare halkası](../../RayTrophiStudio/source/src/Backend/VulkanViewportBackend.cpp#L343)
ile başlayın.

Önce çağrı yeri, gerçek bekleme süresi, değişen örnek sayısı ve yazılan baytı
ayırın. Maliyet doğrulanırsa dönüş ve culling sınırlarını kare yuvası başına
ayırmayı deneyin. Eski yuvaya geçildiğinde önceki değişikliklerin kaybolmamasını
sağlayın. Beklemeyi doğrudan silmeyin. Hızlı kamera, animasyon ve cihazda
birden fazla kare uçuşta iken titreme, uzama, hatalı görünürlük ve VRAM'i ölçün.

## C · Atmosfer güncellemesi

720p’de yalnız yakın damlalar kapalıyken 41,2 FPS, yağış ve şimşek kapalıyken
43,6 FPS, ilk bulut katmanı da kapalıyken 63,8–64,5 FPS. Son durumda GPU
yaklaşık 1,7 ms, toplam kare yaklaşık 8,5 ms kısaldı. Nedeni henüz ayrıştırılmadı.

[pushCloudState](../../RayTrophiStudio/source/src/Core/VulkanSceneSync.cpp#L254)
içinde yerel hava, paket hazırlama, GPU aktarımı ve çit beklemesini ayrı ölçün.
Bulutu görünür tutup yalnız zaman ilerlemesini dondurarak karşılaştırın.
Aynı kamera ve iklimde değişmeyen kaynakların tekrar üretilip üretilmediğine
bakın. Şimşek, gök gürültüsü, rüzgâr ve güneş saatini birlikte doğrulayın.

## D · Simülasyon ve çarpışma

Zaman çizelgesi 4,15–4,83 ms. scene_data.h içindeki
`sim.collider.surface_cache_rebuild` ve `sim.collider.obb_resolve` için
simülasyon adımı başına çağrı sayısı, nesne ve geçersizleşme nedenlerini sayın.
İç içe sayaçları toplamayın. Sabit yüzeylerde gereksiz yeniden hesap doğrulanırsa
ilgili geometri veya dönüş değiştiğinde güncelleyin. Hareketli temasları sınayın.

## Sonraki iş · Bitkilerde görünür rüzgâr

Kullanıcı çam ve otlarda sallanma görmedi. Kodun atlandığı henüz doğrulanmadı.
0,037–0,042 ms yalnız CPU hesap süresi. 10 Hz kazanç göstermedi.
İlk performans turunu bunun için bekletmeyin. Sonra aynı yakın kamerada
0 ve 12 m/s ile ot ve çamı ayrı deneyin. `stepPlayerWind` → `FoliageWindSystem`
→ değişen örnek matrisi → raster dönüş yüklemesi zincirinde aynı örneği takip
edin. Dönüş farkı GPU’ya ulaşıyor mu kontrol edin. Çam eğilmesi 1° ile sınırlı.
Rüzgâr sesinin çalışması hareketin çizildiğini kanıtlamaz.

## Teslim ve tekrar

Her ajan §1’de dosyalarını ayırsın. Windows C++ derlemesini kullanıcı yapar.
Ölçüm için açık Player’da sabit dış kamera, duran güneş saati ve boş hava
senaryosu kullanın. Depo kökünden `python -B scripts/test/rt_player_atmosphere_perf.py --full`
çalıştırıp beş saniye içinde Player’ı öne alın. Başka bir ajan aynı anda
ayar değiştirmesin. Her değişikliği ayrı, ardından birlikte ölçün. FPS,
GPU ortalama ve p95, gerçek bekleme ms, görsel sonuç ve bellek farkını kaydedin.
Sonunda 1280 × 720, 60 Hz, Auto, sahne atmosferi ve dört gölgeyi doğrulayın.
