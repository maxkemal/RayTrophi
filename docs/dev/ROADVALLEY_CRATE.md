# RoadValley · ss_crate F0–F3

16 Aralık 2026. Windows Player'da tek kasa için görsel kontrol ve ilk süre ölçümü yapıldı.

## İlk sürüm · istasyondaki IPC ölçümü

Vulkan raster, 1920×1080 iç çözünürlük, 1680×945 pencere. Oyuncu konumu
(-0,923 / 0,012 / -6,477), yatay açı −18,62°, düşey açı −21,34°, FOV 73°.
Harici IPC ile oturum sıfırlandı ve kayıtlı oyuncu konumu geri getirildi.
Sağlam kasaya `game.post_event` üzerinden `character.hit` gönderildi.
Kırılma, boya ve efekt kuralları çalıştı. Her ölçümde 6/6 parça kırıldı.
Görüntüler ayrı bir tekrarda alındı. Ölçümlerde yakalama kapalı, sürekli çizim
açık ve efekt kaynakları önceden yüklenmişti.

| Hız ayarı | Kare sayısı önce / ilk ~0,5 sn | GPU ort. ms | GPU p95 ms | Render CPU ort. ms |
|---|---:|---:|---:|---:|
| Sınırsız | 155 / 43 | 10,35 → 11,36 | 12,20 → 13,36 | 1,71 → 1,71 |
| 60 Hz A | 83 / 32 | 10,73 → 11,80 | 12,00 → 13,61 | 2,29 → 2,51 |
| 60 Hz B | 82 / 32 | 10,88 → 11,64 | 12,12 → 13,17 | 2,61 → 2,32 |

Her pencereden önce `viewport.reset_frame_timings` çağrıldı. Süreler
`viewport.frame_timings` toplam kare alanlarından alındı. Zamanlayıcı duvar süresi
uyarısı verdi. GPU süresinden FPS türetilmedi. 60 Hz ayarında `player.display`
ortalaması yaklaşık 56–57 çizilen kare/sn kaldı. Örneklenen en uzun döngü
18,88 ms idi. Arka planda NPC ve kısa temas efektleri de çalıştı. CPU sütunu
simülasyon maliyetini tek başına ölçmez.

Sınırsız koşuda GPU ortalaması ilk dağılmada 11,06 ms, alev ve dumanda
10,92 ms, efekt sonunda 10,40 ms oldu. Aynı konumda ayrı bir salt efekt
denemesi 10,38 → 11,22 ms verdi. Bu farklardan kesin fizik maliyeti çıkarılamaz.
Kırılma ve ilk dağılmada tam raster yeniden kurulum ve geometri bake artışı yoktu.
Bir refit 0,024 ms sürdü. Patlamada iki ışık, 93 görsel parçacık ve en fazla
36 hacim adımı raporlandı. Efekt reddi ve oyun eylemi hatası görülmedi.

İlk parlama duvar ve zemini aydınlattı. 0,4–1 sn arası toz alevi fazla örttü.
2,25 sn civarında yükselen dumanın üstü düzleşti. Parça içleri koyu, düz ve
blok gibi göründü. Zemindeki kalıcı is görüntüden kesin doğrulanamadı.
Soğuk ilk kullanım ve eşzamanlı çoklu kırılma ayrıca ölçülmeli.

## İkinci sürüm · başlangıç alanı

[RoadValley.rtp](../../RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley.rtp)
projesinde kasa yol üzerinde (3,62 / 3,29 / 119,00) konumuna taşındı.
Oyuncu doğduğunda hafifçe aşağı bakın. İstasyon sürümünün .rtp ve .bin
dosyaları yerel .roadvalley_crate_indoor dizininde saklanır. Ortak .shared değişmedi.

PC hacim shader'ı üç farklı boyutta yükselen ve yana açılan bölgeyi birleştirir.
Sıcak alandaki iki ek örnek, soğuk kenarlara turuncu ışık saçar. Bu yaklaşım aynı
hacim içinde çalışır. Ayrı duman hacmine ışık aktarımı yapmaz. Dumanın tepesi
alan sınırına ulaşmadan daralır ve küçük girdaplarla dağılır. Toz halkasının
merkezi seyreltildi. Değişiklikler aynı türleri kullanan diğer PC efektlerinde de
geçerlidir. Android atlas yolu eski görünümünü ve yeni preset sürelerini kullanır.

- İlk `character.hit` altı parçadan hangisine gelirse gelsin `physics.break` aynı
  `ss_crate` grubunu çözer. İlk parça orijinal adı korur. Sağlam kasa artık sabittir.
  Kapalı parçalara ayrılmış üç dış kabukta orijinal UV ve kaplama korunur.
  Kütle gövde hacmine göre paylaştırılır. Toplam 8 kg. Hareketli parçalar
  dışbükey çarpışma ve transform yazımı kullanır. Parçalar uyuyabilir.
- Tek seferlik `fracture.broken` kuralı `ss.crate_break` efektini çalıştırır.
  Patlama 0,64 sn yüksek kalite, alev 3,8 sn ve duman 5,2 sn otomatik kalite,
  toz 0,74 sn düşük kalitedir. Gecikmeler dahil son katman 5,47 sn'de biter.
  En fazla dört efekt, iki efekt ışığı, kalite azaltımı öncesi 93 görsel
  parçacık talep edilir. Diğer mevcut temas kuralları ayrıca çalışır.
- Steel Substance ve scorched_steel kaplaması metaldeki is izini sağlar.
  Dışarıda istasyon zeminine boya gönderen kural kaldırıldı. Alev dünya konumunda kalan süreli bir efekttir.
  MSF ısı aktarımı, yanma yayılımı, VDB ve çalışma anında kesim açılmadı.
  `breathing.enabled=true` ve `vapor=false` nefes sesini korur, canlı buharı kapatır.
- PC'de 12 ortak yuva ve 4 canlı kırılma yuvası vardır. Android 12 ortak yuvayla
  atlas kullanır. [Bütçe ve hata davranışı](TRANSIENT_VFX.md) geçerlidir.
  Bu sınırlar süre garantisi vermez. Kaynaklar yetersizse kırılma yine gerçekleşir.

## İkinci sürüm · canlı 1080p sonuçları

16 Aralık 2026, x64 Release Player, Vulkan raster. Harici IPC üzerinden her koşuda
sağlam kasaya aynı character.hit olayı gönderildi. Her pencere öncesi raster
zamanlamaları sıfırlandı. Efekt kaynakları önbellekteydi. İki görsel deneme
ölçümlerden ayrı yapıldı. Sürekli çizim açık, ekran yakalama kapalıydı.

| Kamera ve hız ayarı | GPU kare sayısı önce / patlama | Ortalama GPU ms önce → ilk 0,5 sn | Fark ms | GPU p95 ms önce → patlama |
|---|---:|---:|---:|---:|
| Başlangıç, sınırsız | 93 / 27 | 14,638 → 15,491 | +0,853 | 16,032 → 17,089 |
| Başlangıç, 60 Hz A | 71 / 31 | 15,082 → 15,357 | +0,275 | 16,608 → 16,404 |
| Başlangıç, 60 Hz B | 72 / 29 | 14,974 → 15,671 | +0,697 | 16,278 → 16,995 |
| 2,41 m, sınırsız | 74 / 32 | 14,619 → 15,237 | +0,618 | 15,967 → 16,455 |
| 1,89 m, sınırsız | 74 / 30 | 7,426 → 8,919 | +1,493 | 8,190 → 10,246 |

Başlangıçtaki üç farkın ortalaması 0,61 ms. En yüksek ortalama fark
1,49 ms ve en yüksek p95 farkı 2,06 ms. Tek kasa 3 ms ek GPU hedefine uydu.
Başlangıçta toplam p95 bazı koşularda 16,67 ms'yi geçti. Zamanlayıcı duvar
süresi uyarısı verdi. Bu değerlerden sürekli 60 FPS sonucu çıkarılmamalı.
İstasyonun 0,95 ms ortalaması farklı ışık, arka plan ve ekran kaplamasıyla
ölçüldü. Dışarıda yakın planda aşağı bakınca görünen arazi miktarı azalıyor.
Bu nedenle yalnızca her koşunun kendi öncesi ve sonrası doğrudan karşılaştırılabilir.

Beş zamanlama koşusunda da 6/6 kırılma, sıfır oyun eylemi hatası ve sıfır
efekt reddi gözlendi. İlk parlamanın dış hattı asimetrik, çekirdeği hâlâ
fazla beyaz. 0,42 sn'de kıvılcım ve alev seçiliyor. 0,95 sn'de toz dağılmış.
2,25 sn'de yükselen dumanın tepesi önceki keskin yatay sınırı göstermedi.
Yoğun gri bölüm hâlâ yumuşak. Soğuk yükleme ve çoklu patlama kapsam dışı.

## x64 Release kabulü

1. İkinci sürüm C++ değişikliği içermiyor. Yeni SPV dosyalarıyla Player'ı yeniden başlatın.
   Projeyi diskten yeniden açın. RayFusion raster ve sabit çözünürlük kullanın.
2. Ayrı terminalden aşağıdaki ilk ölçümü kasayı kırmadan alın. İkinci ölçümde
   ikinci saniye civarında kasada bir temas oluşturun. Player için --studio seçeneğini çıkarın.

```powershell
python -B scripts/test/roadvalley_crate_perf.py --live --studio --seconds 10 --out "$env:TEMP/rv-base.json"
python -B scripts/test/roadvalley_crate_perf.py --live --studio --seconds 10 --out "$env:TEMP/rv-break.json"
```

3. Python `rt.game.pools("status")` veya IPC `game.pools` status ile
   `fracture_groups` altında 6 sağlam → 6 kırık doğrulayın. Yeniden temasta
   aynı efekt tekrarlanmamalı. Açılan alanda eski kutu çarpışması kalmamalı.
   Playtest bitip tekrar başladığında 6 parça sağlam olmalı.
4. `rt.game.effects("status")["vfx"]` veya IPC `game.effects` status çıktısında
   PC kapasitesi 16, rezerv 4 beklenir. Gecikmeli katmanları, alevin görünürlüğünü,
   buhar yokluğunu, issue ve sayaç farklarını kontrol edin. Soğuk ve sıcak çalıştırmayı
   ayırın. Geniş ve yakın görünümde aynı testi tekrarlayın.
5. Örnekleyici zamanlamayı sıfırlamaz. Başlangıçta bulunan kare seri numaralarını eler.
   Raporun genel medyanı ve p99 değeri yalnız yeni, benzersiz raster ana geçiş GPU
   örneklerine aittir. Toplam GPU ve CPU süreleri kayan pencere ortalamalarıdır.
   GPU verisi yoksa p99 boş kalır. Ayar veya kamera değişen koşuları karşılaştırmayın.
   PC hedefi tek kasa için ek ortalama GPU süresinin 3 ms altında kalmasıdır.

## Çevrimdışı kontrol ve geri dönüş

```powershell
python -B scripts/test/test_roadvalley_crate.py
python -B scripts/test/roadvalley_crate_perf.py
python -B scripts/test/test_transient_vfx_gpu.py
```

Sahne dosyaları yereldir. İlk sürümün üç dosyası `RayTrophiStudio/assets/scenes/.roadvalley_pre_crate/`
içinde yedeklendi. Yedekteki .rtp, .rtp.bin ve .rtp.shared bir takımdır.
Geri dönüş için daha yeni sahne değişikliklerini ayrıca koruyun ve üç dosyayı birlikte
geri yükleyin. `scripts/son_sinyal/roadvalley_crate.py` orijinal RTP8 için
varsayılan olarak kuru çalışır. --write yalnız ilk kurulumda kullanılır.
Kurulu sahnede tekrar uygulama ve yedeğin üstüne yazma reddedilir.
İlk kurulumda `test_roadvalley_crate.py --verify-install` yedekten sonucu
yeniden üretir ve birebir karşılaştırır. Studio ile yeniden kayıttan sonra
bu seçeneği kullanmadan sahne denetimini çalıştırın.
