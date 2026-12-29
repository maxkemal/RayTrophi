# Vulkan Full RT ışık etki alanı ve aday seçimi

28 Aralık 2026 · Uygulama öncesi plan · Studio ve Player

**Amaç** — Her ışın isabetinde yalnızca katkı verebilecek ışıkları örneklemek.
Başarıyı kamera RT süresi, toplam kare süresi ve görüntü hatasıyla birlikte ölçeceğiz.
İlk karar noktası, bu sahnede yerel ışık seçiminin ne kadar süre tuttuğunu ölçmek.

## Başlangıç verileri

- [RoadValley canlı ölçümü](SVGF_ROADVALLEY_AB_2026_12_28.md) sırasında RTX 3060,
  1680×945, hareketli kamera, 2 sekme ve FSR kapalıyken kamera RT yaklaşık 66 ms,
  yeni SVGF 7,67 ms ve Studio üretim hızı 8,40 kare/sn idi. 66 ms bütün kamera
  ışınlarını kapsıyor. Aydınlatmanın payı henüz ayrıştırılmadı.
- RoadValley.rtp dosyasında 49 ışık, bunların 33'ünde pozitif şiddet, bu 33'ün
  27'sinde geçerli etki kutusu var. Bunlar kayıtlı değerler. GPU'ya yüklenen,
  animasyonla değişen ve bir yüzeye gerçekten katkı veren sayıları ayrı ölç.
- [RayFusion uygulaması](LIGHT_INFLUENCE.md) menzil, dünya kutusu ve kümelenmiş
  maske kullanıyor. Dış görünümde 4608 kümeden 34'ünün dolu olması yol gösterici.
  Raster sürelerini Full RT kazancı olarak kullanma.
- [LightInfluence.h](../../RayTrophiStudio/source/include/LightInfluence.h) ve
  [GPU karşılığı](../../RayTrophiStudio/source/shaders/preview_light_influence.glsl)
  sınır tanımının kaynağı. [Full RT seçim döngüsü](../../RayTrophiStudio/source/shaders/rt_surface_lights.glsl)
  yönlü dolgu ışıklarını ayrı işler, diğerlerinden birini örnekler. Yerel seçimde
  [ağırlıklar](../../RayTrophiStudio/source/shaders/bsdf_scatter.glsl) tekrar hesaplanabiliyor.

## Görüntü sözleşmesi

| Yol | Etki alanı | Beklenen davranış |
|---|---|---|
| Mevcut sahneler ve final render | Varsayılan olarak mevcut Full RT | Kesin sıfır katkılı ışıklar elenebilir. Otomatik mesafe kesimi veya yeni oda sınırı uygulanmaz. |
| Gerçek zamanlı Full RT, isteğe bağlı RayFusion uyumu | Manuel menzil veya otomatik menzil ile etkin kutunun kesişimi | Kutu dışında doğrudan katkı sıfır. Menzil içinde mevcut yumuşak geçiş kullanılır. |
| Aynı politika, mekânsal hızlandırma açık | Tam taramayla aynı sınırlar | Hızlandırma ışık katkısını, uygun adayları ve olasılıkları değiştirmemeli. |

RayFusion sınırlarını eski Full RT'ye uygulamak aydınlatmayı değiştirebilir. Özellikle
pencere ve açık kapıdan taşan ışığı kontrol et. Kutuyu odanın kapalı olduğunun
kanıtı sayma. Final render için yeni davranış ayrı ürün kararı gerektirir.

**Eleme noktası** her yüzey ya da hacim örneğinin dünya konumudur. Kamera dışarıda
olsa bile pencere arkasındaki, aynadaki veya ikinci sekmede ulaşılan odanın ışıkları
örneklenebilmeli. Kameranın görünürlük maskesi ışıkları tüm sahneden kaldıramaz.
Geçerli gölge ışınlarının yolundaki engelleyicileri kesme. İçeride aydınlatılmış bir
yüzeyin dışarıya yansıttığı enerji taşınmaya devam etmeli.

## Aşama 0 — Maliyeti ayır

1. RoadValley kopyasında aynı kamera rotasını, ışık durumunu, örnek sayısını,
   çözünürlüğü, pozlamayı, SVGF ayarlarını ve hareket profilini sabitle.
2. Mevcut tam liste, yalnızca sıfır enerjililerin elenmesi ve teşhis amacıyla
   yerel ışıkların kapatılması durumlarını karşılaştır. Sonuncusu görsel referans
   olamaz. Gölge ve yol dağılımı da değişeceği için farkı saf seçim maliyeti sayma.
3. Mevcut GPU zamanlarını ve dış IPC istemcisini kullan. Eksikse yalnız tanı
   modunda, örneklenmiş isabetlerde aday sayısı, ağırlık hesabı sayısı, seçilen
   yerel ışıklar, gölge ışınları ve geçersiz seçimleri birincil/ikincil ayrı say.
   Sayaçlar kapalıyken performans ölç. Tam tarama ucuzsa önce daha basit yolu dene.

## Aşama 1 — Mevcut aydınlatmayı koruyan seçim

- GPU ışık yüklemesinde görünürlük ve etkin enerji kontrolünü doğrula.
  Sıfır enerjili ışığı aday listesinden çıkar. Orijinal ışık indekslerini,
  gölge referanslarını ve güneş/ay eşlemesini koru. Hareketli ışık yeniden
  etkinleştiğinde aday listesine aynı karede geri girebilmeli.
- Yönlü dolgu, gölgeli yönlü ve yerel ışık sınıflarını ışık verisi değiştiğinde
  hazırla. Her isabette aynı sınıflandırmayı tekrar yapma. Yönlü dolgu katkılarını
  ve seçimde kullanılan gerçek olasılık yoğunluğunu (PDF) koru.
- Boş liste, tek ışık, tüm ağırlıkların sıfır olması ve alternatif uniform seçim
  yollarını test et. Örnekleme dağılımı değişirse yüksek örnekli ortalama
  enerji ve gürültüyü kıyasla. Tek karede piksel eşitliği bekleme.

## Aşama 2 — Önce doğru tam tarama

- Mevcut ışık verisini ve CPU/GPU sınır hesabını ortak kullan. Kutu için 2 cm
  toleransı, menzil sıfırken otomatik hesabı ve sınırsız yönlü ışıkları koru.
  Yeni RTP ışık alanı veya sahneye özel kural ekleme.
- Yeni gerçek zamanlı politika seçildiğinde etki dışındaki ışığı ağırlık toplamı,
  seçim ve gölge gönderiminden önce ele. Menzil katsayısını fiziksel katkıya
  yalnız bir kez uygula. Seçim PDF'sini kullanılan dağılımdan hesapla.
- Standart yüzeyler, cam, hacim yüzeyleri, doğrudan hacim örneklemesi ve varsa
  aynı ışığın alternatif örnekleme yollarını birlikte denetle. Bu tam tarama
  sonraki aşamanın doğruluk referansı olacak.

## Aşama 3 — Dünya uzayında aday listesi

- Önce sınırlı ışıkların etki hacimlerini örtüşen dünya hücrelerine ekle.
  Yönlü, sınırsız ve çok geniş ışıkları ayrı global listede tut. Hücre başına
  ışık indeksleri ve başlangıç/sayı tablosu kullan. 32 ışık sınırı varsayma.
- İsabet konumundan hücreyi bul. Global ve yerel adayların birleşimini bir kere
  değerlendir. Hücre testi kaba elemedir, kesin kutu ve menzil testini koru.
  Tekrarlanan indeks ve eksik aday olmamalı. Liste sırasını kararlı tut.
- Kamera hareketi tek başına tabloyu yenilememeli. Işık ekleme, silme, taşıma,
  menzil, renk, şiddet, görünürlük, animasyon ve geri alma değişimlerinde
  ilgili veriyi yenile. GPU'da aynı kareye ait ışık ve hücre tablolarını bağla.
- Hücre taşması, kapsam dışı isabet, geçersiz tablo veya yetersiz cihaz
  kapasitesinde aynı politikayla tam taramaya dön. Işık düşürme. Az ışıklı
  sahnelerde tablo maliyeti ağır basıyorsa tam taramayı seç.

## Entegrasyon ve kabul

- Paylaşılan hesaplamayı küçük bir modülde tut. Büyük VulkanBackend.cpp yalnızca
  bağlantıyı yapsın. Yeni mod ve sayaçlar varsa Studio, Player, script ve IPC aynı
  servisi kullansın. Mevcut lights.set_influence ve lights.get sözleşmelerini
  belgele. Hatalı kutu veya mod güncellemesi kısmi değişiklik yapmamalı.
  Mod değişimi doğru birikim ve geçmiş sıfırlamasını tetiklemeli.
- Vulkan ABI değişirse önce panonun §2 bölümünde bildir. Etkilenen shader
  varyantlarını derle, doğrula ve eşleşen uygulama ile dağıt. Android Player'da
  desteklenmeyen özellikler için tam tarama yolunu koru. Windows C++ derlemesi
  kullanıcıya ait. Yeni derleme ihtiyacını panonun §3 bölümüne yaz.
- Çevrimdışı testlerde kutu sınırı, negatif koordinat, sıfır menzil, 0/1/32/33
  ve daha fazla ışık, taşma, hareketli ışık ve global/yerel çakışma bulunmalı.
  Rastgele isabetlerde tam taramaya göre eksik pozitif katkılı aday sayısı sıfır
  olmalı. Örnekleme olasılıklarının toplamını ve seçilen ışığın PDF'sini doğrula.
- Canlı testlerde dış yol, kapı eşiği, içeriden dışarı bakış, pencere, ıslak
  asfalt yansıması, ikinci sekme ve sis kullan. Kamera geçişlerinde ani parlaklık
  sıçraması, hücre izi, eksik gölge, ışık sızıntısı ve yansıma kaybını kontrol et.
- Aynı politika için tam tarama ve hızlandırılmış yolu ters sıralı tekrarlarla
  karşılaştır. Kamera RT medyanı, toplam kare süresi p50/p95, kare/sn, SVGF süresi,
  aday ve gölge sayısı, tablo güncelleme süresi ve ek VRAM'i kaydet. GPU sürelerini
  doğrudan toplama. Ölçüm dalgalanmasını aşan net kazanç ve görsel kabul olmadan
  yeni yolu varsayılan yapma.

**İlk teslim** — Aşama 0 ölçüm tablosu ve Aşama 1 doğruluk karşılaştırması.
Mekânsal tablo kararı, tam taramalı etki alanı ölçümlerinden sonra verilecek.
