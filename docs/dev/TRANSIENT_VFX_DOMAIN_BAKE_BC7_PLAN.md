# Transient VFX · Birleşik Domain GPU Bake, BC7 ve AAA Kütüphane Planı

### Genel amaçlı katman editörü · 18 Aralık 2026

[İlk sürümün sözleşmesi ve kabul adımları](TRANSIENT_VFX.md) hazır.
Mevcut hacim, parçacık kaydı ve enerji efektleri tek zaman çizelgesinde
birleşiyor. Bu aşama iki uç değer arasında boyut ve emisyon geçişi sunuyor.
Yeni derlemede ölçek geçişi, IPC ve panel kabulü bekliyor. Serbest anahtar
kare eğrileri, çarpma anına bağlı alt zaman çizelgeleri ve ortak kütüphane
önizlemeleri sonraki aşama. Domain bake ve BC7 ayrı çalışma kalemleri.

16 Aralık 2026 · PC öncelikli, Android geri dönüşlü · Varsayılan test sahnesi: `RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley.rtp`

İlişkili belgeler: [TRANSIENT_VFX.md](TRANSIENT_VFX.md) · [ROADVALLEY_CHAIN.md](ROADVALLEY_CHAIN.md)

## 18 Aralık · Katmanlı plazma ve devam noktası

TsubuNova ve Azure Helix görsel zamanlama referanslarıdır. Player ve Studio
derlemesi, shader kaynakları ve çevrimdışı kayıt üretimi bu depoyu kullanmaz.
Plazma uçuşunu yerel GLSL, çarpışmayı Jolt, hacim ve taneleri RTVFX004 oynatır.
Projeye kaydedilmiş `vfx.spawn` / `plasma` eylemleri için masaüstü paketleyici
varsa `fx/plasma/gas.rtvfx` ve `fx/plasma/dem.rtvfx` dosyalarını da alır.
Yalnız çalışma anında IPC ile oluşturulan atışlar paket taramasında görünmez.
Android'de bu iki örtük dosya eklenmez. Bağımlılık taraması için
`scripts/test/test_plasma_package.ps1` geçti. Tam dağıtım paketi sınanmadı.

### RoadValley kopyası, Player 1920×1080, efekt high

Önizleme isabet, ıska, geçersiz girdi ve temizleme sınaması geçti. Gerçek oyun
adımlarında sıfır ve sekiz atış karşılaştırıldı. Her iki koşulda da GPU rüzgârı
etkindi. İlk turda 35.698 bitki ve 36.247 sahne örneği raporlandı. Sekiz
isabette 16 klip çizimi, 8 ısı geçişi çizimi, 6 ışık, 320 parçacık ve 144 köz
görüldü. Test klipleri çevrimdışı CPU çözümünden üretildi.

| Deney | Geçerli çift | Ek GPU süresi medyanı | Aynı pencerede hareket eden NPC tepe sayısı |
|---|---:|---:|---:|
| Ses uyarısı | 11/12 | 1,34 ms | 12 |
| Ayrı hareket hedefleri | 9/9 | 1,40 ms | 13 |

İkinci deneyde kapalı ve açık pencerelerde 13 hareketli NPC görülen iki
çift vardı. Yağmurda fark +1,59 ms, açık GPU p95 20,53 ms. Karda fark
+1,50 ms, açık GPU p95 21,14 ms. Her NPC iki klip oynattı. Hareket
pencere uçlarından ölçüldü. Her çiftte 13 hareketli NPC koşulu sağlanmadı.
İlk yükleme, ilk çarpma karesi, p99 ve hareketli hedef isabeti açık.
Yerel kayıtlar `.captures/f12-copy/stress_plasma_1797605259620932000.json`
ve `stress_plasma_1797605373175630900.json`. İkinci koşu için
`python -B scripts/test/stress_plasma.py --live --directed --repeats 3`.

### Sıradaki geliştirme

1. Portal ve plazmayı aynı katman tanımıyla ifade et. Uçuş, isabet ve sönme
   zamanlarını ayır. Kayıt yolları, renk, boyut, parlaklık ve süre proje verisi
   olsun. Mevcut eylemler varsayılan değerlerle çalışmaya devam etsin.
2. Ortak servis üzerinden Studio, betik ve IPC'ye katman açma, tek katmanı
   izleme ve belirli zamana gitme ekle. İlk kabulde aynı tohum ve zamanda
   üç yol aynı katman listesini ve durumunu üretmeli.
3. İkinci kullanım olarak yüzey normaline yönelen elektrik darbesini dene.
   Sonra hareketli hedef ve duvar testini, ilk kare ve p99 ölçümünü tamamla.
   60 Hz için 16,67 ms toplam bütçeyi aşan sahnede önce temel yükü ayrıştır.

## Önceki aşama

- HDR Bloom, iki portal profili, ayrı DEM/Fluid/MPM kayıt oynatımı ve
  prosedürel ateş/duman optimizasyonu Player'da ölçüldü. Dört hacmin ek GPU
  süresi ateşte %20,7, dumanda %20,5 azaldı. [Ölçümler](TRANSIENT_VFX.md).
- RoadValley kopyasında portal ışığı altı çiftte ölçüldü. Medyan fark
  +0,063 ms GPU, dağılım geniş. [Ayrıntılar](TRANSIENT_VFX.md).
- Studio dar/geniş panel, klavye, işaretçi, Preview/Stop/Reset ve duvar
  arkasına ışık sızması kontrolleri açık. Çift yönlü canlı gaz ayrı deney.

## 18 Aralık 2026 · Uygulama sırası ve tek derleme

1. **HDR Bloom.** Vulkan Player ve Studio'da gerçek HDR renk hedefini,
   VFX çizim sırasını ve ton eşleme noktasını doğrula. Doğrusal renkte
   yumuşak eşik, düşük çözünürlükte küçültme ve genişletme, ton eşleme
   öncesi birleştirme uygula. Arayüzü dışarıda tut. Kapalıyken eski görüntü
   ve maliyet korunsun. Düşük profilde daha az seviye, destek yoksa yerel
   parıltı kullan. Boyut değişimi ve eşzamanlı GPU karelerini test et.
2. **Sanatsal materyaller.** Aşağıdaki portalın mavi beyaz çekirdeği, zemin
   halkası ve üst girdabıyla başla. TsubuNova Azure Helix'teki ters akış ve
   katman zamanlamasını incele. Özgün parametreli yayım, Fresnel, kayan
   gürültü maskesi ve yumuşak derinlik geçişini yüksek ve düşük profilde
   karşılaştır. Parlak ayrıntı ve karanlık çevre korunmalı. Kullanıcıya açık
   işlemler aynı servis üzerinden betik ve IPC'de de çalışmalı.
3. **Tek x64 Release derlemesi.** Ortak başlık ve proje değişimini en aza
   indir. Gerekli test desteğini de aynı pakete al. Önce çevrimdışı kontrolleri,
   shader derleme, doğrulama ve dağıtımını bitir. Kullanıcının derlemesinden
   sonra Player'da portalı Bloom kapalı ve açık olarak aynı pozlamada ölç.
4. **DEM, Fluid, MPM ayrı kabul.** Her biri için gerçek çözücü kaydını,
   kare sayılarını ve CRC'yi doğrula. Hedef 600 kare, 10 × 100K, 12 kare
   aralık, altı kapalı/açık çift ve 111 sıcak örnek. Benzersiz kare, etkin
   nokta, CPU Record, GPU, bekleme medyanı ve p95 ile bellek raporla.
   MPM veri yolunu önce doğrula. Eksik kayıt veya destek varsa açıkça
   belirt. Başka çözücünün klibini yeniden adlandırarak sonuç üretme.
5. **Gas en son.** Ateş ve dumanı ayrı ölç. Bloom katkısını hacim çiziminden
   ayır. Yalnız ölçümle belirlenen darboğazlar için optimizasyon planla.

## 18 Aralık 2026 · Oynatma maliyeti ve sonraki öncelik

Gas, Fluid, DEM ve MPM için mevcut maliyet düzeyini içerik üretimine geçmek
için yeterli kabul ediyoruz. Küçük optimizasyonlar ertelendi. Gerçek bir
sahnede bütçe aşılırsa ilgili yolu yeniden ölç. Bu karar çevrimdışı kayıt,
canlı fizik ve klip oynatımı için ortak bir performans garantisi vermiyor.

PC referansı [12 kare aralıklı DEM testi](TRANSIENT_VFX.md#sabit-aralıklı-oynatma).
RTX 3060, 1080p, 10 × 100K için ek CPU Record 2,235 ms, ek GPU 2,566 ms,
111 sıcak örnekte işçi beklemesi 0 ms. Gas için BC7 ateş ve duman oynatıldı.
Bir milyon tane sonucu Fluid ve MPM'ye genellenmemeli. Mevcut `vfx.spawn`
nokta kliplerinde `liquid` ve `dem` kabul ediyor. MPM çıktısının eşlemesi ve
cihaz bazında ölçümü ayrı doğrulama konusu.

### Öneri · Katmanlı bilim kurgu efektleri

İlk örnek iki halkalı bir enerji portalı. Bir efekt tanımı ortak başlangıç,
süre, tohum, konum, yön ve yarıçap taşısın. Yerdeki halka genişlerken
çekirdek şarj olsun, üst girdap açıldığında izler ve ışık darbesi tetiklensin.
Her katman için gecikme, renk, parlaklık, boyut ve saydamlık eğrileri tanımla.
Önce katmanları tek tek açıp kapatabilen bir önizleme ve zaman sürgüsüyle
görünümü doğrula. Studio, betik ve IPC aynı oynatma hizmetini kullansın.

| Katman | Yüksek kalite | Düşük kalite ve taşınabilir yol |
|---|---|---|
| Zemin ve üst halka | Dünya uzayında halkalar, zıt yönlü kayan maskeler, derinlik geçişi | Aynı iki düzlem, tek hareketli maske |
| Işık çekirdeği ve izler | HDR yayım, kontrollü parlama, eğri boyunca şeritler, kısa ışık darbesi | Parıltı kartı ve hız yönünde uzayan kıvılcımlar |
| Girdap | Gaz klibi ve kıvrılan parçacık akışı | Yalnız pus için saydam kare atlası, daha az katman |

Kamera yandan ve yukarıdan dolaşırken iki halka doğru düzlemde kalmalı.
Kalite değişiminde zaman, siluet ve darbe anı korunmalı. Yakın planda
saydam piksellerin tekrar çizimini, eşzamanlı örneklerde CPU/GPU sürelerini
ve belleği ölç. Android'de atlas biçimini cihaz desteğine göre seç.

[TsubuNova](https://github.com/HarukiExplorer/tsubunova) katman ve zamanlama
referansı. [Azure Helix](https://github.com/HarukiExplorer/tsubunova/blob/main/examples/AzureHelix.tsubunova.json)
örneğini incele. İlk aktarım deneyi sabit bakışlı yardımcı efektler için
RGBA PNG atlası ve JSON kare süreleriyle sınırlı olsun. Bütün portalı tek
kamera açısından pişirmek serbest kamerada derinliği kaybettirir. Tam proje
içe aktarımı ve motor bağımlılığı bu önerinin dışında. Henüz uygulanmadı.

## RTVFX005 · 18 Aralık 2026 · Native kayıt ve akış

[İlk uygulama ve test sözleşmesi](TRANSIENT_VFX.md#rtvfx005) hazır.
Çevrimdışı 10K/50K/100K referansları ve 12 Vulkan piksel karşılaştırması
geçti. RoadValley kopyasında x64 Release native DEM kaydı, iptal,
8 ve 40 karelik kliplerin Player oynatımı ve bellek ölçümü tamamlandı.
100K için 12 çiftte medyan fark CPU +0,243 ms ve GPU +0,313 ms.
240 ve 600 karelik iki kayıt ve gerçek Player'da 5/10 örnek doğrulandı.
600 karede ayrı başlayan 10 örneğin CPU çift farkı +89,31 ms,
yakın başlayanlarda +0,31 ms. Eski Player'da 12 kare aralıklı yeni
kontrolün altı çiftinde CPU +110,685 ms ve GPU +20,620 ms ölçüldü.
Klip ve kare planı, sınırlı paralel açma, ön okuma, katman seçimi,
eşlenmiş aktarım ve sayaçlar yeni x64 Release Player'da denendi.
[Aynı zaman çizelgesinde](TRANSIENT_VFX.md#sabit-aralıklı-oynatma)
10 farklı kare, 10 çizim ve bir milyon etkin noktayla medyan ek süre
CPU +7,046 ms ve GPU +2,705 ms. Havuz 13,14 MiB'dan 110,70 MiB'a çıktı.
İki kare ön okumalı Player'da [aynı test](TRANSIENT_VFX.md#sabit-aralıklı-oynatma)
CPU +2,235 ms, GPU +2,566 ms ve 116,83 MiB verdi. 111 sıcak örnekte
bekleme 0 ms. `assets/vfx` ateş ve duman oynatımı ile nokta, spot ve alan
ışıklarının temas gölgeleri ayrı kopyada doğrulandı. Üç yerel ışık açıkken
aynı 12 kare aralıklı milyon tane testinde altı çiftin medyan ek yükü
CPU +2,179 ms, GPU +2,960 ms oldu. 111 sıcak örnekte bekleme yine 0 ms.
Yerel rapor `local_lights_1797587350208715400.json`. Otomatik kalite
küme başına tek lamba seçer. Bu test gölge maliyetini tek başına ölçmez.
Kapalı ambarda hareketli ışık, spot yönü ve alan boyutu kontrolü açık.
Android doğrulaması açık. [Proje arşivi](RTP_ARCHIVE.md) ayrı bir
araç olarak denendi. Mevcut .rtp.bin korunuyor.

1. Studio'nun tamamlanmış GPU Matter biletini C++ içinde tüket. Her DEM
   veya sıvı nokta karesini ayrı Blosc + LZ4 bloğuna kaydet. IPC ve betik
   aynı servisi çağırır. Ham kare hex olarak süreç dışına çıkmaz.
2. Başlık, tarif ve dizini başta doğrula. İstenen karede paket ve ham veri
   CRC kontrolü yap. Kesik kayıt, hatalı sayım, yanlış proje ve iptal için
   ayrı hata üret. Var olan dosyayı ezme. RTVFX004 ve gaz kütüphanesini koru.
3. 192 MiB havuzda dört veya 16 GPU katmanını ve sınırlı CPU önbelleğini kullan.
   Döngü sonu, atlanan kareler, farklı yaşta iki örnek, tekrar yükleme,
   cihaz sınırı ve Android geri dönüşünü doğrula.
4. RoadValley kopyasında 8, 40 ve en az 240 kare 100K kayıt. Yük,
   ilk çizim, sıcak CPU/GPU p95, havuz baytları ve doğru kareyi ölç.
   Kaynak sayısını azaltmadan eski kliple piksel karşılaştırması yap.
5. RTP içinde göreli fx/ bağlantısı kalır. Ana .rtp.bin için ayrı bir
   pilotta bölüm dizini, eski okuyucu uyumu, ham blok seçimi, kaydetme ve
   seçmeli yükleme süreleri ölçülmeden proje biçimini değiştirme.

## F14 · 18 Aralık 2026 · Kayıt ve Player maliyeti

1. RTVFX004 biçim 2 sözleşmesini koru. Liquid ve DEM için 8–512 kenar,
   64 MiB yük sınırı, bütçe aşımında adım öncesi hata. Eski 256 ve yeni
   32.769, 100.000, 131.072 ile taşma ve bozuk dosya testlerini çalıştır.
2. Vulkan kayıt çıktısında konum, yarıçap, hareket ve boş kuyruğu doğrula.
   Oynatmada kare başına son dolu kaydı kullan, ara boşlukları koru.
   Sıvı yüzeyi, gaz, Android geri dönüşü ve eski klipler çalışmalı.
3. RoadValley kopyasında çözücüsüz x64 Release Player ile aynı kamera,
   çözünürlük ve ayarlarda 10/50/100 bin için kapalı ve açık pencereleri
   karşılaştır. İlk yükleme ve bellek ayrı, sıcak CPU ve varsa GPU zamanları
   medyan/p95 ve farklarıyla raporlanmalı. Çizim ve CRC doğrulanmadan
   ölçüm kabul edilmez. Canlı DEM ve çevrimdışı Vulkan bu testi karşılamaz.

[F14 sonuçları ve komutları](TRANSIENT_VFX.md#f14) · Doğrudan GPU kaydı ve
Player A/B tamamlandı. 100 bin noktada 12 çiftin medyan GPU farkı
+0,262 ms. Uzun klip için geçici aktarım tamponunu bırakma ve Studio
kapanışında fizik dünyasını erken kapatma değişiklikleri x64 Release
doğrulaması bekliyor. Python dosya kontrolü 256 KiB parçalarla çalışıyor.

## 17 Aralık 2026 · Öncelik ve kabul sırası

Üretim kaynağı Studio'nun GPU Compute destekli Matter alanıdır. Ajan aynı adımları
Python veya harici IPC ile yönetir. Oyun hazır veriyi oynatır. Fiziksel alanı her
oyun olayında yeniden çözmek ayrı bir çalışma zamanı kararıdır. Aşağıdaki sıra,
eski F9a tek projeksiyon önerisinin önüne geçer. F8–F10 ölçümleri korunur.

| Faz | Teslim ve kabul |
|---|---|
| F11a · İlk bağlantı | [Kare ve dizi araçları](TRANSIENT_VFX.md#solver-fx) eklendi. Vulkan gaz yoğunluğu ve sıcaklığı → CPU → NPZ → RTVFX003 patlama sütunu 0. Saf sıvı ve DEM için konum ve hız kaydı. Studio derlemesi, gerçek çözücü ve oynatma kabulü açık. |
| F11b · F9a doğrudan GPU | [Vulkan üretim yolu](TRANSIENT_VFX.md#f11b) eklendi. Yoğunluk, sıcaklık ve tepkimeden sekiz dilim, isteğe bağlı GPU BC7, tek patlama sütunu ve iptal desteği. RTVFX003 hız saklamaz. Hızla örnekleme düzeltmesi, gerçek Studio alanında adım süresi, tepe VRAM ve RoadValley kabulü açık. |
| F12 · Kütüphane | [RTVFX004](TRANSIENT_VFX.md#f12) ile her eyleme ayrı bir dosya bağlanabiliyor. Üretim tarifi, CRC, SHA-256, döngü, önizleme, yeniden yükleme, paylaşılan kayıt ve bütçe eklendi. Studio ve Player kopya RoadValley kabulü geçti. 150 ms zincir stresinde 12 ortak yuva doldu. |
| F13 · Sıvı ve DEM | [Tek taşıyıcı GPU bake, 32³ yüzey, köpük ve yalıtımlı DEM](TRANSIENT_VFX.md#f13) için bağımsız Vulkan sınaması geçti. Studio ve Player derlemesi, gerçek alan ve DEM karşılaştırması açık. Karışık alanlarda gerçek taşıyıcıya göre ayır. Kalıcı parçacık kimliği, yarıçap, yönelim, doğum ve ölüm, köpük ve yüzey verilerini uygun izlere kaydet. Su sıçraması ve dağılan kum için fiziksel kaynakla aynı zamanda ve ölçekte oynatmayı karşılaştır. |
| F14 · Bileşim | Yakıt, yanma gazı, sıvı damlaları, DEM enkazı, ışık, ses ve şok halkasını ortak zaman ve koordinat sisteminde birleştir. Fiziksel darbe ile görsel kırılmayı ayrı denetle. |
| F15 · Ajan kabulü | Her fazda aynı servis Python ve IPC'ye açılır. Bu fazda uçtan uca iş oluşturma, ilerleme, iptal, yeniden deneme, paket doğrulama, önizleme ve projeye bağlama otomatik sınanır. Aynı tarifte kaynak, sürüm ve sonuç raporlanır. |
| F16 · Kapasite | RoadValley'de aynı kamera ve zamanla 10 kasalık zinciri ölç. 12 ortak ve PC'de 4 kırılma yuvasının doluluğu, retler, p95, bellek, LOD geçişleri ve GPU bütçesini kaydet. Android için taşınabilir atlas ve kalite düşürme yolunu ayrıca doğrula. |

F11a bir referans yoludur. F11b gaz sütununu GPU üzerinde kodlar. F12 tek
taşıyıcılı sıvı ve DEM kayıtlarını parçacık olarak oynatır. Karışık taşıyıcılar,
yüzeyler ve kalıcı kimlikle örnekleme F13 kapsamındadır.
Kaynak üretimini ayrı bir test sahnesinde yapın. RoadValley'yi oynatma ve maliyet
ölçümü için kullanın. Hazır projeyi veya dağıtılmış kütüphaneyi test için ezmeyin.

## 17 Aralık 2026 · Önceki ölçümler ve devam noktası

[F8 çevrimdışı deneyi](ROADVALLEY_CHAIN.md) yanal bakışta 4 derinlik
diliminde hatanın arttığını, 8 ve 12 dilimde azaldığını gösterdi.
[DDS Player canlı karşılaştırmasında](ROADVALLEY_CHAIN.md) 3r'de hibrit
hacim, 4r'de iki farklı siluet, 5r'de tek projeksiyon görüldü. Yanal geçişte
cache, hacim dumana dönünce bile parlak kaldı. 17 Aralık'ta emisyon,
soğuma, yükselme ve geçiş kenarları düzeltildi. 4r canlı renk kontrolü
geçti. Hâlâ farklı görünen siluetler için sırada tek projeksiyonla 8 dilimli
hacmi aynı ışık ve zaman eğrisiyle karşılaştırmak var. Paket biçimi kararı açık.

| İş | Durum ve sonraki adım |
|---|---|
| F8 | RTVFX002, üç varyasyon, köz ve ısı çalışıyor. Yakın plan ve hareketli kamerada hacim hissi açık. |
| F9a | Yangın uçları, patlama kıvrımları, ışık yönünde gölgelenme ve mesafe geçişleri ikinci turda sınandı. Geç patlama dumanı, uzakta alev parlaklığı ve koyu cephe kontrastı açık. Birleşik domain GPU üretimi ve ortak bake servisi bekliyor. |
| F9b · VFX | RTVFX003 sekiz dilimli BC7, [ikinci 24 koşu ve 48 örnek](ROADVALLEY_CHAIN.md) ile sınandı. VFX tahsisi 56,7 MiB, gerçek zincir ortalama +0,438 ms. Aynı içeriğin RGBA8 karşılaştırması ve cihaz geri dönüşü açık. |
| F9b · genel | [T0](ROADVALLEY_TEXTURE_T0.md), [T1](ROADVALLEY_TEXTURE_T1.md), [T2](ROADVALLEY_TEXTURE_T2.md) ve [T3](ROADVALLEY_TEXTURE_T3.md) uygulandı. T3 üzerine yazma değişikliği Studio derlemesi bekliyor. T4 için paket tekilleştirmesi var, çalışma anında ortak GPU kaydı doğrulanmalı. T5 eşzamanlı kalite ve maliyet karşılaştırması, T6 Android ASTC açık. |
| F10 | Ortak kütüphane ve şok halkası PC'de doğrulandı. Halka high/auto açık, low kapalı. Preset başına cache_asset ve havuz açık. |

17 Aralık prototipi [çevrimdışı üretilen 96×96×8 hacimler](TRANSIENT_VFX.md)
kullanıyor. 80 kare, 160 dizi katmanı. BC7 veri boyutu 16,875 MiB,
eşdeğer RGBA8 67,5 MiB. Gerçek VRAM ölçümü bekliyor. Ayrı NumPy mod 6
kodlayıcı ve Pillow çözümünde kanal RMS hatası 255 üzerinden
ikinci pakette 1,93 / 1,29 / 1,53 / 1,91, en büyük sapma 76 / 42 / 63 / 73.
Seyrek yüksek hatalar için hareketli kenar kontrolü gerekli. Altı yönlü
projeksiyon eski pakette kalıyor. Bu sürümde Z dilimleri, gökyüzü
geçirgenliği ve yaklaşık yönlü ışık kullanılıyor.

RoadValley zincirindeki F9 ve F10 sahne kabulünü, bu belgedeki F9a/F9b ve F10
ise motor ve içerik üretimi işlerini izler.

---

## 1. Amaç

1. **Üretim hattını hafifletmek:** Mevcut CPU gaz alanı → 32.768 hücrelik hex IPC (`gas_frame`) → tekil `.npz` → Python/SciPy offline bake zincirini, GPU birleşik domain'den doğrudan **GPU compute projeksiyonu** ile saniyeler içinde `.rtvfx` üreten tek servis akışına indirmek.
2. **VRAM ve bant genişliğini 4× düşürmek:** Mevcut PC BC7 sıkıştırma altyapısını (`include/TextureCompression.h`) `RTVFX` paketlerine bağlayarak çoklu AAA efekt kütüphanesini düşük bellek bütçesinde (`~3–9 MiB/paket`) tutmak.
3. **AAA efekt çeşitliliğini açmak:** Tek paylaşılan patlama dizisi yerine preset başına paket (`cache_asset`), döngüsel (loopable) yangın/kara duman, otomatik güneş yönü bağlama ve şok dalgası / ısı kırılması katmanını eklemek.

---

## 2. Aşamalı Uygulama Planı

### Faz A (F9a) · GPU Birleşik Domain → Doğrudan GPU Compute Bake + Döngüsel Yangın

- **Doğrudan GPU projeksiyonu (`transient_vfx_domain_bake.comp`):**
  - GPU'da çalışan birleşik gaz/ateş domain'inin 3B alanlarını (`density`, `temperature`, `emission`, `velocity`) CPU'ya indirmeden doğrudan compute shader ile o karenin **3 RGBA8 katmanına** projekte et:
    - Katman 0: `(opacity, heat, emission, internal_scatter)`
    - Katman 1: `(+X, -X, +Y, -Y)` optik geçirgenlik (6-way lightmap)
    - Katman 2: `(+Z, -Z)` optik geçirgenlik + `(flow.x, flow.y)` ileri UV hareketi
  - Her kare sonunda yalnızca küçük 2B çıktı (`160×160` veya `256×256` × 3 katman) readback edilir; 3B hacim aktarımı ve ara `.npz` dosyaları ortadan kalkar.
- **Tek ortak servis (`vfx.bake_domain` — UI + Python + IPC):**
  - Parametreler: `domain`, `output_path`, `side` (4'ün katı, `64–512`), `frames` (`2–80`), `fps`, `variants` (`1–4`), `loop` (`bool`, döngüsel yangın/duman için flow-crossfade), `density_scale`, `heat_scale`, `emission_scale`, `compression` (`rgba8` | `bc7`).
  - Studio'da simülasyonu içeride otomatik adımlayıp CRC32 doğrulamalı `.rtvfx` yazar; Playtest açıkken veya Player'da güvenli hata kodu döner.
- **Döngüsel oynatma ve otomatik güneş yönü:**
  - `vfx.spawn` için `playback: "cache" | "hybrid"` desteğini `fire` ve `smoke` türlerine aç (döngüsel faz + akış enterpolasyonu).
  - `light_direction: "sun"` (veya `auto_sun: true`) seçeneği ile sahnenin etkin güneş vektörünü otomatik bağla; elle verilen vektör geçersiz kılmaya devam eder.

### Faz B (F9b) · BC7 Sıkıştırma ve Platform Taşınabilirliği

- **Başlık ve biçim sözleşmesi (`RTVFX003` veya geriye uyumlu sürüm bayrağı):**
  - Mevcut `RTVFX001` / `RTVFX002` dosyaları okunmaya devam eder.
  - Yeni sürüm başlığında `pixel_format` alanı (`0 = RGBA8_UNORM`, `1 = BC7_UNORM`, ileride `2 = ASTC_4x4_UNORM`) ve `flags` (`loopable`, `has_variants`) taşınır.
  - Tüm kenar uzunlukları 4'ün katı olarak doğrulanır (`side % 4 == 0`).
- **PC BC7 yolu:**
  - Pişirme aşamasında mevcut `TextureCompression` (`TextureCompressionTarget::BC7`) ile her katman bağımsız sıkıştırılır.
  - Vulkan tarafında mutlaka **`VK_FORMAT_BC7_UNORM_BLOCK`** olarak yüklenir (veriler lineer fiziksel/optik değerdir, `SRGB` kullanılmaz).
  - Beklenen VRAM tasarrufu:
    - `160×160 × 40 kare × 3 katman`: `11,7 MiB` → **`~2,9 MiB`**
    - `256×256 × 48 kare × 3 katman`: `36,0 MiB` → **`~9,0 MiB`**
- **Katman 2 (Optik Akış) kalite koruması:**
  - `(+Z, -Z, flow.x, flow.y)` kanallarının aynı 4×4 BC7 bloğunda paylaşılması sırasında blok kenarı titremesi (flow swimming) olup olmadığı görsel ve sayısal (RMS hata) olarak ölçülür.
  - Gerekirse akış kanalı için yüksek alt-küme BC7 modu zorlanır veya yalnızca Katman 2 için `RGBA8`/`BC5` karma seçeneği bırakılır.
- **Android taşınabilirliği:**
  - Android GPU'ları BC7 desteklemez; Android Player BC7 paket gördüğünde çökmeden mevcut cihaz-içi prosedürel atlas geri dönüşünü (veya ileride paketlenmiş `RGBA8`/`ASTC` varyantını) kullanır ve `status.vfx.cache_issue` içinde açıkça raporlar.

### F9b-genel · Motor-geneli doku bake ve paketleme işi (T0–T6)

F9b yalnız transient VFX paketlerinin sıkıştırılması değildir; aynı sıkıştırılmış doku
yolu, mevcut motor dokularının gerçek GPU biçimleri ve proje/Player dağıtımıyla birlikte
planlanır. F8'de tamamlanan `RTVFX002` sözleşmesi korunur: ortak VFX yüzeyleri lineer
`BC7_UNORM` RGBA'dır, başlık/`flags` alanları **28 bayt** biçimindedir ve örnek
`108 MiB RGBA8 → 27 MiB BC7` sonucu (tam mip zinciri ve hizalama ayrı raporlanarak)
referans kabul edilir. Renk/sRGB semantiği olmayan veriler kesinlikle `BC7_SRGB` olarak
etiketlenmez.

Semantik istisnalar envanterde ve paket meta verisinde açıkça tutulur: albedo ve UI
renkleri sRGB olabilir; normal/akış XY verisi BC5, tek kanallı maske/roughness/metallic
verisi BC4 olabilir; yoğunluk, ısı, hız, LUT ve diğer fiziksel/optik alanlar lineer
UNORM veri olarak kalır. Aynı byte yoğunluğu farklı semantiği birleştirmek için gerekçe
değildir.

1. **T0 — RoadValley gerçek-format VRAM envanteri:**
   - `RoadValley.rtp` başlangıç sahnesindeki tüm yüklenen dokuları kaynak tahminiyle
     değil, gerçek runtime formatı, mip seviyesi, katman sayısı ve `gpu_bytes` ile
     listele. BC4/BC5/BC7, RGBA8 ve diğer semantik istisnaları ayrı kovalar halinde
     raporla; sıkıştırılmamış staging/readback belleğini VRAM'dan ayır.
   - Kabul: envanter aynı sahne/ayarlarla iki tekrarda bit düzeyinde aynı toplamı verir,
     dosya boyutu ile ayrılmış GPU tahsisini karıştırmaz ve VFX `RTVFX002` satırını
     28B başlık bilgisiyle gösterir.
2. **T1 — BC4/5/7 ve tam mip yükleme:**
   - Bake hedefini yalnız BC7 ile sınırlama: tek kanallı maskeler BC4, iki kanallı
     normal/akış verileri BC5, lineer dört kanallı VFX RGBA BC7 kullanır. Her hedef için
     tam mip zinciri üret ve doğrula; `VulkanBackend.cpp` içindeki
     `uploadCompressedTexture2D` yolunda şu anki `maxLod=0` varsayımı kaldırılarak
     gerçek son mip seviyesi yükleme/view oluşturma sözleşmesine geçirilir.
   - Blok hizası, mip boyutları ve `VK_FORMAT_*_BLOCK` eşleşmesi doğrulanmadan paket
     başarılı sayılmaz. VFX Katman 2 için BC7/BC5/RGBA8 karma seçimi kalite ölçümüne
     bağlı kalır.
3. **T2 — Otomatik artımlı proje bake:**
   - Proje açılışında veya açıkça istenen bake işleminde kaynak içerik, bake ayarları,
     shader/format sürümü ve araç sürümünden kararlı bir imza üret. Yalnız imzası
     değişen dokuları ve miplerini yeniden pişir; değişmeyen çıktıyı atomik olarak
     yeniden kullan. Yarım çıktı, eski imza veya CRC uyuşmazlığı güvenli biçimde
     yeniden üretime düşer.
   - UI, Python ve IPC aynı çekirdeği çağırır; Playtest sırasında kilitli/okunur durum
     ve açık hata kodu gösterilir. `vfx.bake_domain` bu artımlı proje bake kuyruğunun
     VFX yüzüdür; genel doku bake işlemi de aynı durum/ilerleme sözleşmesini kullanır.
4. **T3 — RTP/Player paketleme ve fallback:**
   - RTP içine yalnız hedef platformun desteklediği varyantı zorunlu kılma; paket,
     `BC4/5/7`, `RGBA8` ve varsa `ASTC` adaylarını ve seçici meta verisini taşıyabilir.
     `scripts/package_player.ps1` tek Player dağıtım düzenini korur; eksik/uyumsuz
     sıkıştırılmış varyantta Player çökmez, prosedürel atlas veya RGBA8 fallback'e
     geçer ve `status.vfx.cache_issue`/doku durumunda neden ile seçilen varyantı
     raporlar.
5. **T4 — İçerik deduplikasyonu:**
   - İçerik imzası ham kaynak yerine kanonik piksel/format/mip/meta bileşimi üzerinden
     hesaplanır. Aynı doku ve aynı semantik bir kez paketlenir; RTP referansları ve
     runtime cache anahtarları bu ortak kayda bağlanır. Farklı renk uzayı, kanal
     anlamı, wrap/filter veya kalite ayarı aynı sanılamaz.
6. **T5 — Görsel/perf/VRAM karşılaştırması:**
   - RoadValley'de RGBA8, BC4/5/7 ve fallback varyantlarını aynı kamera/efekt
     zincirinde karşılaştır: `gpu_bytes`, upload süresi, mip geçişi, GPU kare süresi,
     3×r/5×r görünürlük ve ekran görüntüsü farkı. VFX akışında RMS/maksimum kanal
     hatası ve blok kenarı titremesi ayrıca raporlanır; kalite eşiği aşılırsa o katman
     daha güvenli formata geri döner.
7. **T6 — Android ASTC yolu:**
   - Android için ASTC 4×4 (ve cihaz yeteneğine göre daha düşük maliyetli ASTC
     varyantları) üretilebilir; yetenek sorgusu yoksa veya ASTC yükleme başarısızsa
     RGBA8/prosedürel fallback kullanılır. BC7 Android'de hiçbir zaman zorunlu
     değildir. PC ve Android aynı RTP kaynağını kullanır, yalnız seçim ve raporlama
     platform adaptöründe ayrışır.

**F9b ortak API ve kabul sözleşmesi:** `texture.bake_project` (proje artımlı bake,
`formats`, `quality`, `mips`, `platform`) ve `texture.bake_status` işlemleri UI, Python
ve harici IPC'de aynı sonuç/validation/error alanlarını döndürür. `vfx.bake_domain` ve
`cache_asset` bunun VFX'ye özgü çağrılarıdır; script veya IPC yalnız UI'ye özel bir yol
oluşturamaz. Kabul; T0 envanterinin gerçek formatları göstermesi, T1'in BC4/5/7 tam
mip zincirlerini doğrulaması, T2'nin değişmeyen içerikte bake yapmaması, T3/T6'nın
BC7/ASTC fallback'lerini çökmeden raporlaması, T4'ün yinelenen kaydı tekilleştirmesi
ve T5'in görsel/perf/VRAM raporunu aynı çekirdekten üretmesidir.

### Faz C (F10) · Çoklu Efekt Kütüphanesi ve AAA Görsel Katmanlar

- **Preset başına paket (`cache_asset`):**
  - Tek paylaşılan `transient_vfx.rtvfx` yerine preset içinde göreceli yol (`cache_asset`) tanımlanabilir; paylaşılan önbellek havuzu LRU/oturum ömrüyle paketleri tekil olarak yükler.
- **Öncelikli AAA çekirdek paketleri (birleşik domain'den pişirilecek):**
  1. **Ağır Yakıt Patlaması (3 varyant, BC7 `256×256 × 48`):** Yüksek türbülanslı alev çekirdeği + soğuyan yoğun kara duman kıvrımları.
  2. **Döngüsel Petrol/Enkaz Yangını + Duman Sütunu (`loop=true`, BC7 `192×192 × 40`):** Yanan araç, varil ve istasyon arızaları için dikişsiz döngü.
  3. **Basınçlı / Kriyojenik Gaz Sızıntısı (`loop=true`, BC7 `160×160 × 36`):** Negatif yüzdürmeli ağır soğuk buhar yayılımı (Son Sinyal iç mekân vanaları için).
- **Şok Dalgası / Isı Kırılması (Refraction Ring):**
  - Patlamanın ilk `0,15–0,25 sn`'sinde genişleyen, derinlik kontrollü (depth-aware) hafif ekran-uzayı kırılma halkası; yüksek kalite (`high`/`auto`) PC yolunda etkin, `low` ve Android'de kapalı.

---

## 3. Doğrulama ve Kabul Ölçütleri

1. **Çevrimdışı testler (`scripts/test/`):**
   - `RTVFX001` / `RTVFX002` / BC7 paket okuma, CRC32 doğrulama, 4'ün katı olmayan boyut reddi ve Android BC7 geri dönüş testi.
   - `RGBA8` vs `BC7` Katman 0/1/2 kanal başına PSNR/maksimum sapma ölçümü (özellikle `flow.xy` doğruluğu).
2. **Ortak servis ve UI kabulü:**
   - `vfx.bake_domain` ve `cache_asset` işlemlerinin Studio UI, Python (`rt.game.effects`) ve harici IPC (`rt_ipc.py`) üzerinden birebir aynı çekirdek servisi çağırması; dar/geniş dock ve Playtest kilidi doğrulaması.
3. **Canlı `RoadValley.rtp` kabulü (x64 Release):**
   - 10 kasalık patlama zincirinde `RGBA8` vs `BC7` GPU kare süresi (`viewport.frame_timings`), `gpu_bytes` (beklenen ~%75 düşüş) ve 3×r / 5×r mesafe geçişinde görsel artefakt kontrolü.
   - `python scripts/rtapi_include_map.py RayTrophiStudio/source --check`, `python -B scripts/gen_player_vcxproj.py --check`, `python -B scripts/gen_player_android_cmake.py --check`, `python -B scripts/audit_player_includes.py --check` geçişi.
