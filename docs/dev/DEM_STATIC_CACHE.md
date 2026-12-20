# Normal DEM için statik çarpışma önbelleği

## Nesne başına BLAS ve GPU güncellemesi

Bu yol Studio'daki gerçek DEM çözümünü ve kayıt üretimini hızlandırmayı hedefler.
Player'da hazır RTVFX oynatmak çözüm alanı oluşturmaz. Adım sesine bağlı kural
ayrıca su seçimi ve sıçrama kaydıyla eşleştirilmedikçe su efekti üretmez.

Nesne sınırlarını veren Vulkan adımında her çarpıştırıcı için referans konumunda
bir BLAS oluşturulur. CPU ilk kurulumda bunları dengeli TLAS altında sıralar.
GPU, köşeleri ve hızları hesaplar, ardından yapraklardan köke her seviyenin
süpürülmüş sınırlarını yeniler. Temas çekirdeği aynı dünya koordinatlarını,
17 tamponu ve 128 bayt sabit düzenini kullanır. Yeni sim_dem_object_refit
çekirdeği 3 tampon ve 24 bayt sabit kullanır. Donanımsal ışın izleme gerekmez.

CPU düz geometriyi ve tüm köşe hızlarını hâlâ kontrol eder. Rijit uyum
toleransı en fazla 10 mikrometre veya en küçük tane yarıçapının %0,05'idir,
hangisi küçükse o kullanılır. Geometri uymazsa ilgili nesne yeniden kurulur.
Hızlar uymazsa dünya verileri doğrudan yüklenir. Nesne sınırları veya
ek bellek bütçesi yoksa önceki düz ağaç yolu kullanılır. İlk kurulumda
ve geometri değiştiğinde tüm sahnenin köşeleri ortak toleransla eşleştirilir.
Kabuk yönü ve kapalılık kaynak yüz sıra numarasıyla BLAS yapraklarına
aktarılır. Rijit hareket boyunca bu referans sınıflandırması sabit kalır.
Bağımsız hareket eden parçaların ilk anda ortak kenar oluşturduğu durumlarda
sonradan açılan birleşim yerleri yeniden sınıflandırılmaz.

IPC ve betiklerde fluid.matter_models içindeki grain_diagnostics.runtime,
collider_objects, collider_blas_builds, collider_raw_objects,
collider_refit_dispatches ve collider_upload_bytes alanlarını döndürür.
Son dördü o adımın işini gösterir. Tam önbellek isabetinde sıfır olabilir.
İlk kurulumdan sonra küre, zemin, kapalı yüz sayısı ve temas kırpılmasını
da inceleyin. Önceki karma ağaç ölçümünde 2–8. adım medyanları sırasıyla
1.722,96 / 1.748,56 / 1.815,52 ms idi. 50.000 tanede ilk iki adımda
172 ve 15 temas kırpılması görüldü. İlk BLAS/TLAS sürümünde süreler
121,39 / 129,61 / 160,77 ms oldu. Hazırlık 40–42 ms sürdü.
50.000 tanede ilk adımda 85, sonraki adımlarda 35–38 kırpma görüldü.
Nesne başına kabuk hesabı 168.218 kapalı yüz buluyordu. Düz ağacın
ilk kare referansı 150.957 yüz. 17 Aralık 23.46 Release ile kopyada 50.000
tanede 8 ve 32 adım boyunca 150.957 sabit, kırpma sıfır, sertlik 1 idi.
2–8 hazırlık/toplam medyanı 29,592/144,689 ms, 2–32 için 30,511/168,029 ms.
İlk adım hazırlığı 1.555/1.521 ms, toplamı 2.526/1.662 ms oldu.

## İlk kurulum ve GPU taraması

Yeni CPU yolu kaynak sırasını ve toleranslı kaynağın z/y/x komşu sırasını
koruyarak hücreleri ve kenarları karma tablolarda arar. Kapalı kabukta her
kenarın ilk yüzüyle diğer yüzleri doğrudan birleştirir. Aynı yön, tek kullanım
veya ikiden fazla kullanım bileşeni açık bırakır. Hacim toplamı yüz sırasındadır.

GPU listeyi kurduğu alt adımda, ziyaret edilen bütün dallar yarıçap artı
yarım Verlet payı ve sayısal güvenlik payının dışındaysa tane için taramayı
sonraki alt adımlarda atlar. Kutular tüm karedeki hareketi kapsar. Liste
sayısının üst biti bu sonucu taşır. Her liste yenilemesi ve her kare başı
sayının tamamını yazar. Duvarlar, tane çiftleri ve yakın yüzler çözülür.
Tane hareket eşiği veya süpürülmüş kutu kapsamı değişirse bu koşulu da inceleyin.

Bağımsız test için `python -B scripts/test/test_dem_clearance_vulkan.py` çalıştırın.
`--bench` ve `--bench --near` seçenekleri 50.000 taneyle 32 çözüm çağrısını ölçer.
RTX 3060 üzerinde bir ısınma sonrası yedi tekrarın medyanı uzak durumda
3,196 → 1,966 ms, yakın durumda 5,155 → 4,955 ms oldu. Bu sentetik test
31 düğüm, boş tane komşulukları ve kuyruk beklemesi içerir. Liste kurulumunu
ve Studio maliyetlerini içermez. 18 Aralık 00.00 Release ile kopyada ilk
hazırlık 494/469 ms, toplam 1.607/794 ms oldu. 2–8 ve 2–32 toplam medyanları
148,013 ve 166,891 ms. Ayrı profilde 2–32 DEM çekirdekleri toplam medyanı
38,84 ms. 150.957 kapalı yüz, sıfır kırpma ve tam sertlik korundu.

## GPU parçacık durumunun yeniden kullanımı

Aynı sürümde 50.000 tane ile ilk adımdan sonraki 31 adımın tümünde
`cell_order.resorted` ve `history_remapped` doğru, `state_resident` yanlıştı.
Komşu dizinlerin Morton sırası %2,1–33,2 oranında bozulduğu için %2 eşiği
her adımda aşıldı. Birlikte düşen taneler de hücre sınırlarını geçebilir.

Kuru, başka taşıyıcı içermeyen alanda aynı sıradaki kimlikler korunur.
Düzensizlik ölçülür. GPU komşulukları her karenin başında yeniden kurulur.
Doğum, silme veya sıra değişiminde yeniden sıralama yolu çalışır.
Konum değişikliği geçmişi sıfırlar. Yalnız hız, açısal durum veya kütle
verisi değişirse ilgili tampon yüklenir. Karışık ve ıslak çözümde eski
sıralama eşiği geçerlidir. Uzun karışma hareketlerinde bellek erişiminin
yerelliği azalabileceğinden çekirdek sürelerini ayrıca izleyin.

Vulkan çözüm ve geri kopyalamayı tek beklemede tamamlar. `host_ms.download`
artık bekleyen hesaplamayı da içerir ve `host_ms.gpu_wait` içinde yer alır.
Bu iki değeri toplamayın. Aygıt zamanı için `perf.gpu_kernel_timings` kullanın.
CPU tüketicileri için konum, hız, affine ve sayaçlar hâlâ geri okunur.

50.000 tane için 8 ve 32 adımlık testte ilk adım hariç tüm adımların
`state_resident=true` olması beklenir. Önceki DEM yüklemesi 3.815.200 bayt.
Aynı çarpıştırıcı güncellemesiyle hedef 14.976 + 192 = 15.168 bayt.
Toplam alanın yüklemesi başka aşamaları da içerir. Önceki 8 adımda
`fence_waits=3`, `synchronize_calls=1` idi. 18 Aralık Release ölçümünde
`fence_waits=3` kaldı, `synchronize_calls=0` oldu. 32 adımın ilkinden sonra
31 adımda da durum GPU'da korundu ve DEM yüklemesi 15.168 bayta indi.

## DEM sonrası aktarım ve yüzey

RoadValley kopyasında sahne çarpışmaları açık, 50.000 kuru tane ve 40³
ızgarayla alınan 2–32. adım medyanları aşağıdadır. Sağ sütun yeni kodun
bayt hesabıdır. Canlı doğrulama için yeni x64 Release gerekir.

| Aşama | Önce (bayt/adım) | Hedef (bayt/adım) |
| --- | ---: | ---: |
| DEM yükleme | 15.168 | 15.168 |
| Konum, hız, affine ve kütle oranı yükleme | 3.200.000 | 200.000 |
| Etiket bayrakları ve sayaç yükleme | 200.020 | 200.020 |
| DEM geri okuma | 3.000.192 | 1.800.192 |
| Etiket geri okuma, seyrek değişim | 200.020 | 276 |
| Yoğunluk geri okuma | 256.000 | 256.000 |

Etiket ve yoğunluk geçişleri, kimlikler ve konumlar birebir eşleşirse DEM
konumlarını paylaşır. Aksi halde etiketler için güncel konumlar ve kütle
oranları yüklenir. Seyrek etiket değişiminde 32 kayıt taşınır. Taşmada tam
bayrak dizisi okunur. Yoğun değişim bekleniyorsa doğrudan tam dizi okunur.
Kuru çözüm son geçişte açısal hızı üç bileşen olarak verir. CPU bunlardan
antisimetrik matrisi kurar. Eski shader veya desteklenmeyen çözümde tam
matris okunur. CPU'daki CFL, düzenleme, kayıt ve eşleşmiş çözücü tüketicileri
için güncel parçacık verisi korunur.

Önceki medyanlar sıralama ve alt küme hazırlığı için 8,024 ms, yayın için
2,007 ms, birleştirme için 2,500 ms, GPU beklemesi için 22,842 ms ve toplam
adım için 149,345 ms idi. Sıralama süresi saf kopyalama süresini vermez.
Tek taşıyıcılı kuru ve sırası sabit alanda doğrudan parçacık dizisi kullanılır.
Karışık alanlarda ayrı alt kümeler ve birleştirme korunur.

Yüzeyin `gpu_host` yolu ayrıca 5,496 ms, 1.600.032 bayt yükleme ve 1.024.032
bayt geri okuma bildirdi. Bu baytlar `fluid.step_stats` dışında izlenir.
Konum yumuşatma sıfırken ilk komşuluk tablosu kullanılır. Diğer ayarlarda
yumuşatılmış konumlar için ikinci tablo kurulur.

Yeni derlemede `test_dem_static_cache_ipc.py` ile aynı kopyada `--count 50000`
ve ayrı ayrı `--steps 8`, `--steps 32` çalıştırın. İlk adımı ayrı tutun.
Küre ve zemin, kapalı yüz sayısı, temas kırpılması, sertlik ve aktarım
kontrollerini doğrulayın. Ayrıca birleşik DEM, sıvı, MPM ve gaz alanında
taşıyıcı geçişlerini, kütleyi ve iki yumuşatma ayarında yüzeyi karşılaştırın.

## Temas ve kapasite tanısı

Bir yüz grubunda en yakın üçgen mutlak uzaklıkla seçilir. Farklı
destekler arasında işaretli derinlik kullanılır. En fazla 12 bağımsız
destek tutulur. Sınırı geçen adaylar collider_manifold_truncated içinde
sayılmaya devam eder. Temas geçmişi ve kararlılık sınırları ayrıca uygulanır.

50.000 taneli tek atımlık ölçümde kaynak ilk adımdan sonra durur.
EMITTERS THROTTLED için fluid.list_domains içindeki emission_withheld_kg_step
alanını kontrol edin. GRAINS SOFTENED için grain_diagnostics.cfl_terms altında
stiffness_scale, requested_substeps ve max_substeps değerlerini kontrol edin.
Sertlik çarpanı 1 ise temas yayları yumuşatılmamıştır.

Bağımsız shader kontrolü için NumPy ve Python vulkan paketiyle
`python -B scripts/test/test_dem_object_refit.py` ve
`python -B scripts/test/test_dem_supports_vulkan.py` çalıştırın.

## Önceki karma ağaç ve yedek yol

RoadValley kopyasında eski normal DEM adımı 294.879 yüzle 1.000 tanede
1.749,56 ms, 10.000 tanede 1.768,37 ms ve 50.000 tanede 1.832,49 ms sürdü.
Hazırlık medyanı 1.657–1.691 ms idi. Bunlar değişiklik öncesi ölçümlerdir.

Önceki tüm sahne parmak izi, hareketli tek yüz olduğunda bile değişiyordu.
Karma sahnelerde her alan şimdi sabit yüzlerin BVH ağacını CPU'da, konumlarını,
sıfır hızlarını, düğümlerini ve temas kimliklerini GPU'da saklar. Herhangi bir
köşesi hareket eden yüzün süpürülmüş sınırları her değişimde yeniden hesaplanır.
Kök ve hareketli bölüm aynı GPU tamponlarında güncellenir. Yüz kimlikleri
özgün sıraya geri eşlenir. Ağaç dolaşım sırası değişebildiğinden aynı derinlikteki
temaslar ve kayan nokta toplama sırası farklı olabilir.

Sabit köşeler, yüz üyeliği, toplam sayı, ortak kaynak toleransı veya tamponlar
değiştiğinde bölüm yeniden kurulur. İki grubun köşeleri kaynak toleransında
yakınsa kapalı kabuk ve düzlemsel temas hesabı tüm yüzlerle yapılır. Bu durumda
önbellek kazancı beklenmez. Sıfırlama ve başarısız aktarım kısmi kullanımı
engeller. Sahne çözümleme, hareket farkı ve parmak izi taraması devam eder.
GPU bağları ve dosya biçimleri değişmedi. Yeni kullanıcı ayarı yok.

## Kabul

Studio ve Player x64 Release artımlı derlemesi gerekir. C++ birim testi
`scripts/test/matter_grain_collider_bvh_test.cpp` sabit bölüm, hız sırası,
süpürme, temas kimlikleri, geometri düzenlemesi ve ortak köşe yolunu kapsar.

Studio'da yalnızca duraklatılmış, akışkan alanı olmayan RoadValley kopyasını
açın. Dış terminalden her sayı için aynı başlangıç durumuyla çalıştırın.

```powershell
python -B scripts/test/test_dem_static_cache_ipc.py docs/dev/.captures/f12-copy/RoadValley.rtp --count 1000
python -B scripts/test/test_dem_static_cache_ipc.py docs/dev/.captures/f12-copy/RoadValley.rtp --count 10000
python -B scripts/test/test_dem_static_cache_ipc.py docs/dev/.captures/f12-copy/RoadValley.rtp --count 50000
python -B scripts/test/test_dem_static_cache_ipc.py docs/dev/.captures/f12-copy/RoadValley.rtp --count 50000 --steps 32
```

İlk adım hız geçmişini oluşturabilir, ikinci adım hareketli bölümü ayırabilir.
3–8. adımların medyan hazırlık ve toplam sürelerini eski sonuçlarla karşılaştırın.
Sahne yüz sayısı korunmalı, yükleme azalmalı, geçici küre eklenip taşınıp
kaldırılabilmeli. Test süre eşiği dayatmaz. Normal adım kullanır ve tüm sahneyi
ilerletir. Projeyi kaydetmez. Eski tane aktarım sayacı hızları eksik sayıyordu.
Sürümler arası bayt karşılaştırmasında `fluid.step_stats.upload_bytes` kullanın.

## 18 Aralık 2026 GPU zaman çizelgesi

Değişiklik öncesi açık x64 Release oturumunda test kopyasıyla üç kez
`python -B scripts/test/test_dem_timeline_ipc.py` çalıştı. Her koşu 50.000
kuru tane, 32 adım, 294.879 yüz ve 117 nesne kullandı. İlk adım yeni alanla
başlar. Süreç ve sürücü önbellekleri sıfırlanmadı. Süreler ms cinsinden.

| Koşu | İlk toplam | İlk prepare | İlk gpu_wait | İlk DEM GPU | 2–32 toplam medyan | gpu_wait medyan | DEM GPU medyan | gpu_wait tepe (2–32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 1065,21 | 678,46 | 274,19 | 264,97 | 168,56 | 42,36 | 39,92 | 382,55 |
| B | 896,52 | 526,23 | 258,06 | 251,66 | 159,70 | 46,39 | 42,47 | 141,74 |
| C | 977,38 | 596,48 | 267,70 | 260,33 | 150,52 | 31,96 | 29,82 | 156,21 |

DEM GPU sütunları grain ve refit zaman damgalarını içerir. İlk adım 162,
sonrakiler 78 alt adım. B'de 2–5. adımlarda 1882 MHz örneklenirken DEM
14,7–15,9 ms, 20. adımda 420 MHz ve 105,7 ms ölçüldü. Frekans örnekleri
100 ms aralıkla IPC çağrısına eşlendi. Tek tek dispatch frekansını vermez.
A'nın 15. adımında 382,55 ms içinde grain_step tek başına 359,7 ms aldı.
Bu koşuda frekans kaydı yok. Kesinti ve başka GPU işleri dışlanamaz.

SimulationComputeVulkan her dispatch ve onu izleyen bariyeri zamanlar.
gpu_wait CPU'da dispatch kaydından geri okuma sonuna kadar geçen süredir.
download bunun içindedir. Refit daha önce kaydedilir. Zaman damgası toplamı
ile farkın sıcak medyanı 2,30–2,56 ms. Bu fark saf fence süresi vermez.
Üç koşuda da 3 fence ve 0 açık sync kaydedildi. Zamanlama modu asenkron
gönderimleri değiştirebilir. VulkanBackend render ve simülasyon için aynı
m_computeQueue kuyruğunu kullanıyor. C'de 210 UI çizimi ve 32 yüzey üretimi
sayımı var. Render beklemesini ayrıştırmak için gönderim bazında iz gerekir.
DEM pipeline'ları ilk dispatch'te oluşturulur. Önceki süreç açılışındaki
1030,59 ms beklemenin derlemeye düşen kısmı bu koşulardan belirlenemez.

Yeni sürüm nesne verilerini tek aktarım grubunda refit öncesi kapatır.
Boş kuyrukta her yüklemenin ayrı fence oluşturmasını önler. Kabuğun kaynak
köşe eşlemesi yalnız birebir aynı temsilciyi kısa yoldan bulur. Diğer
noktalarda z/y/x sırası korunur. BVH dizileri için baştan yer ayrılır.
Çevrimdışı model `python -B scripts/test/test_dem_weld_order.py` ile sınanır.

Derleme sonrası ilk açılışta önce zamanlama kapalı normal 50k testini,
ardından timeline testini çalıştırın. İlk ve sıcak adımları ayrı karşılaştırın.
150.957 kapalı yüz, sıfır kesilme, stiffness 1 ve ikinci adımdan itibaren
resident durum korunmalı. Yükleme grubu kazancını ilk fence sayısı ve
hazırlık süresiyle değerlendirin. Henüz yeni ikiliyle ölçüm yapılmadı.
