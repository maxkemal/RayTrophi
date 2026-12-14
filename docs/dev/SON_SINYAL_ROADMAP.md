# Son Sinyal — Röle 07 ve kontrol odası

Oyuncu bir bakım istasyonunda kesik bir yayını geri getirir. İlk anlaşılır mesaj,
ana vericiyi çalıştırmaması için onu uyarır. Sonraki bölümde bu uyarının kaynağını
araştırabilir. Her etkileşimde oyuncu yaptığı değişikliği hem odada hem cihazda okuyabilmeli.

## 13 Aralık 2026 — servis yolundan iç görevlere

Oyuncu [RoadValley](../../RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_Highlands_RoadValley.rtp) servis yolundan başlayıp aynı oturumda 07 yük kapısını geçerek iç görevlere devam edebiliyor. İlk 239 iç kuralı beş dış bölge ışık kuralı ve bir giriş kuralı izliyor.

| Korunan proje | Kullanım |
|---|---|
| Son_Sinyal_Highlands_RoadValley | Oynanış ve sahne bütünleştirme |
| Son_Sinyal | İç görevler ve geometri için ana referans |
| Son_Sinyal_Exterior | Dış dünya üretim kaynağı ve karşılaştırma sahnesi |
| Son_Sinyal_VFX | Ana projenin aynı içerikli test kopyası. test_transient_vfx_scene.py ikisini karşılaştırıyor. |

**Player doğrulaması.** Kapı sabit açık. Dışarıda yalnız giriş görevi aktif. Eşikten geçince giriş tamamlandı ve shift_log ile neutralize_sentry açıldı. Sırada iç ışıkların dış peyzaj gölgelerini elemesi ve içeride sis geçişinin sınırlandırılması var. Geri dönüş, kayıt yükleme, yağış, ses ve hareketli kapı ayrıca sınanmalı.

[Dış sahne kontrolü](SON_SINYAL_EXTERIOR.md) ve [yerel arşivden geri yükleme](HIGHLAND_LANDSCAPE.md) ayrı notlarda.

## Karakter ve çevre etkileşimi — 14 Aralık 2026

İlk iki fazın ortak sözleşmesi ve sahne kontrolleri
[Yüzey teması ve adım sesleri](SURFACE_CONTACTS.md) belgesinde.

| Faz | Kapsam | Kabul kontrolü |
|---|---|---|
| 1 · Oyuncu ve NPC adımları | Uygulandı, Player testi bekliyor. Zemin ve örtüye göre seçilen konumlu ses, hızla değişen seviye ve perde. | Kar, ıslak zemin ve kapalı alanda aynı yol yürünür. NPC dururken ses kesilir, hareket ederken yön ve mesafe duyulur. |
| 2 · Ortak yüzey teması | Uygulandı, Player testi bekliyor. Karakter ayağı veya tekerlek konumunda zemin, kar derinliği, iz, su ve ıslaklık örneği. | Aynı noktadaki oyun kuralı, Python ve IPC aynı ses etiketini seçer. Üst kattaki adım alttaki birikintiyi kullanmaz. |
| 3 · Dayanıklılık ve hareket | Koşu, eğim, su ve kar derinliğine göre efor, toparlanma ve hareket hızı. | Aynı parkurda dinlenme, kuru zemin ve derin kar karşılaştırılır. NPC'nin mevcut hava çarpanı ikinci kez uygulanmaz. |
| 4 · Islanma ve sıcaklık | Yağış, rüzgâr, sığınak, giysi ve kuruma üzerinden vücut sıcaklığı ve soğukta kalma süresi. | İçeri girince yeni ıslanma kesilir. Kuruma ve ısınma zaman alır. |
| 5 · Fiziksel geri bildirim | Eforla nefes sesi, soğukta soluk buharı, eller ve kamerada ayarlanabilir titreme. | Düşük hareket seçeneği korunur. Toparlanırken belirtiler yumuşakça söner. |
| 6 · Kalıcı izler | NPC ayak basışları ve tekerleklerin kesintisiz temasları ortak kar geçmişine yazılır. | Dönüşte izler yerinde kalır, yağış ve erimeyle kapanır. Kalabalık sahnede süre ve bellek ölçülür. |

## Atmosfer ve yüzey etkileri — 14 Aralık 2026 yol haritası

Son Sinyal'in dış sahnesinde yağmur, kar, toz, lens ve yüzey tepkileri aynı
motor servisleri üzerinden geliştirilecek. Öncelik PC görsel kalitesi ve
darboğaz ölçümüdür. Android profili, PC davranışı kabul edildikten sonra aynı
varlık ve veri yolunu daha düşük bütçeyle kullanır.

İlk iki fazın ilk derlemesinde kullanıcı kar örtüsünü olumlu değerlendirdi.
Çatı altında havadaki karın görünmesi için konumsal filtre eklendi. Rüzgârda
uzayan kar izleri kısaltıldı, tanelere salınım ve ışığa bağlı parlama verildi.
Bu düzeltmeler ve Faz 3–8'in ilk uygulaması yeni x64 Release derlemesinde
doğrulanacak. [Player kullanımı ve IPC testi](PLAYER_ATMOSPHERE.md#lens-ve-kar-örtüsü).

### Faz 1 — Player lens hava ayarları

Player'da lens yağmuru, karı ve buzlanmayı açıp kapatma, atmosferi takip etme,
kaplama tipi, lens çapı, siper açısı ve lensi temizleme işlemleri sunulacak.
IPC, Python, oyun kuralı ve kamera paneli aynı lens servisini çağıracak.

İleride lens üzerindeki tutunma belirli bir eşiği geçtiğinde karakterin
eliyle camı silme animasyonu eklenecek. Eşik ve hareket süresi henüz seçilmedi.
Player'ın ilk açılışta pipeline yüklememesi düzeltilecek. Proje ayarındaki
kamera değeri ile çalışma zamanındaki değer korunacak.

Kabul ölçütleri şunlardır.

- İlk açılışta kapalı lens ayarı shader yüklemez, sonradan açıldığında pipeline
  yüklenir ve camera.sample_lens_weather hazır kaynakları bildirir.
- Yağmur ve kar aktifken damlalar oyuncuya yakın görüşte görünür, iç mekân
  korumasında yeni damla oluşumu kesilir. Temizleme suyu siler, geri alma lens ayarını döndürür.
- Dar ve geniş pencere, desteklenen UI ölçekleri, klavye ve pointer ile ayarlar
  erişilebilir olur. İptal veya geri alma yolu korunur.
- 640×360, 1280×720 ve 1920×1080 görüntülerde panel ve kamera görüntüsü
  çakışmaz. Player IPC ve Python sonucu aynı durumu döndürür.

### Faz 2 — Kar birikimi ve erime

Kar örtüsü yüzey eğimi, rüzgâr, sığınak ve sıcaklığa göre görünür olacak.
İnce örtü ve yoğun kaplama aynı miktardan üretilecek. Yağış kesildiğinde
örtü kalacak, sıcaklık yükseldiğinde eriyerek ıslaklığa dönüşecek. Mevcut
Alpine Snow ve Terrain Snow ile görsel uyum sahnede kontrol edilecek.
Geometrik derinlik Faz 7 kapsamındadır.

Kabul ölçütleri şunlardır.

- Sıfırın altındaki sıcaklıkta yatay zemin, eğimli zemin, kaya ve metal için
  beklenen tutunma farkı görünür olur. Dikey yüzey gereksiz biçimde karla
  kaplanmaz.
- Birikmiş miktar anlık yağış yoğunluğundan bağımsızdır. Miktar değiştiğinde
  tutunma ve kabartı shader'a aktarılır. Kar miktarı sıfır değilken yüzey görünümü
  yalnızca renk çarpanına düşmez.
- Yağış kesilince kar hemen silinmez. Sıcaklık artınca kar azalır ve ıslak
  yüzey sinyali oluşur. Aynı durum Player yeniden başlatma ve kayıt yüklemede
  doğrulanır.
- Yakın ve uzak LOD geçişlerinde örtü süreklidir. PC'de kare süresi ve GPU
  belleği ölçülür, hedef bütçe aşılırsa kalite kademesi raporlanır.

### Faz 3 — Kalıcı yüzey durumları

İlk uygulama üç dünya koordinatlı bölgeyi (6,4 / 20 / 64 m) kamerayla taşır.
Su filmi, su derinliği, kar ve toz hücrelerde tutulur. Hava panelinde kullanıcı
oturum içi örnek kaydedebilmeli, örtüşen bölgeyi yükleyebilmeli ve son yüklemeyi
geri alabilmeli. İşlem sonucu ve geçersiz konum hatası görünmeli. Dar ve geniş
panelde, tüm UI ölçeklerinde, klavye ve fareyle aynı işlemler sınanacak.
Kalıcı dünya arşivi ve oyun kayıtlarına otomatik ekleme bekliyor.

### Faz 4 — Yakın yağmur çarpışması

Yakın yağmur 9 m içinde temsili çarpma noktaları, kısa sıçrama
normali ve halkalar üretir. Yağış kesilince halkalar durmalı, su kalmalı.
Halkalar yaklaşık 32 cm çapa kadar büyür. Aynı noktadan üç küçük damla
yükselip düşer ve 5,5 m'de görünmez olur. Yağış şiddeti yalnızca yerel damla
savrulmasını ve sıçramayı artırır. Sahne rüzgârı korunur. Her damlanın çarpışması
ayrı olarak izlenmez. Raster yolda opak obje üstlerinde çarpma yüksekliği
ekran derinliğinden kestirilir. RT sıçraması araziyle sınırlı.

### Faz 5 — Su akışı ve birikintiler

Arazi yüksekliğinden dört komşuya su aktarımı, kuruma, erime suyu ve
birikintide normal yumuşaması ilk sürümde var. Dikey yüzeylerde akıntı
görseldir. Düz arazide milimetrik sentetik drenaj farkları su cepleri oluşturur.
Mesh gerçek yüksekliği ve malzemeye göre emilim bekliyor.

### Faz 6 — Paint ortak akış çekirdeği

Paint ve yağmur filmi ortak eğim, akış hızı ve karışım hesabını kullanıyor.
Paint için önceki katsayılar korundu. UV atlasına pigmentten bağımsız su
damgası, yüzeyler arası damlama ve ortak kuruma henüz eklenmedi.

### Faz 7 — Kar kalınlığı ve oyuncu izleri

Oyuncunun ayak konumu araziye yakınsa yakın katmanda sağ ve sol adım
ezilmesi uygulanır. RayFusion yakın arazi üzerinde 5 cm aralıklı üçgenlerle
tam örtüde 8 cm kar çizer. Topuk, ön taban ve kenar profili yağışla dolar.
2,10–2,60 m aralığında uzak yüzey görünümüne dönülür. Çarpışma tabanı aynı
kalır. Yeni Player'da eğimli yol, kapı eşiği ve çatı altında kontrol bekliyor.
Son 96 adımı saklama, 8 m'ye kadar yüzey izi, geri dönüşte yakın geometriyi
kurma ve yağışla 10 kat daha yavaş iz doldurma yeni Player'da test edilecek.
Sonraki işler NPC ayak temaslarını ve araç tekerleklerinin kesintisiz
izlerini aynı alana taşımak, ardından erime oluklarını modellemek.
Yağmur halkaları korunurken sıçrama tepe yüksekliği 1,9–3,6 cm'ye indirildi.
Mevcut dolu yağış türü için ayrı sekme ve yüzeye bağlı ses sonraki fazda.

Obje karı ilk Player sürümünde görüldü. Varil ve sandık kenarlarında
basamaklanma kaldı. Son değişiklikte 10 cm hücreler 2,5 cm aralıkla
örnekleniyor. Bağımsız kar malzemesi ve zeminde rüzgâr altı yığılması
eklendi. 7 m sonrasında malzeme örtüsü sürüyor. Kullanıcı geometri ve
malzemeyi olumlu değerlendirdi. Dar yüzeylerde kopma ve zayıf rüzgâr
etkisi bildirdi. Tek örnekli bağlantı ve düz zeminde yön değişimine
duyarlı kar profili yeni derlemede kontrol edilecek.

<a id="roadvalley-perf-1214"></a>

### Faz 8 — PC ölçümü ve Android profili

PC karşılaştırma betiği `scripts/test/rt_weather_benchmark.py` hazır.
Kuru hava, yağmur ve karda aynı kamerayı korur. Low profilinde alan 4 Hz,
diğerlerinde hedef 10 Hz. 14 Aralık 2026, yeni ayrıntı değişikliklerinden
önce Player 1280×720, 48,6 mm/h kar, lens kapalı, sabit kamera ile beş örneğin
ortancası 35,6 FPS. Alan güncellemesi yaklaşık 0,10–0,18 ms CPU sürdü.
Yeni lamba sürümünde, kar geometrisi eklenmeden önce RoadValley başlangıcında
1280×720, %95 sabit örtü, −15,1 °C, 48,6 mm/h, şimşek ve lens kapalı
ölçüldü. Yakın yağış kapalı/açık/açık/kapalı GPU ortalamaları sırasıyla
30,49 / 28,27 / 28,34 / 30,50 ms. Tekrar ölçümünde açık/kapalı post
5,93 / 8,02 ms, ana çizim 11,15 / 11,16 ms, derinlik 6,10 / 6,10 ms.
Bu sonuç geçişlerin toplam farkıdır. Tek kar tanesi maliyetini ölçmez.
Yeni geometriyle aynı konum ve ayarlarda tekrar ölçüm, Android cihaz testi
ve cihaza göre bellek bütçesi bekliyor.

14 Aralık, geniş halka ve üç damlacıklı sıçrama sürümü. RoadValley
başlangıcında 1280×720, sabit kamera, tam ıslaklık, şimşek kapalı.
5 mm/h yağışta 132 GPU örneği ortalama 28,61 ms, ortanca 29,86 FPS.
48,6 mm/h yağışta 129 GPU örneği ortalama 28,76 ms, ortanca 29,67 FPS.
İki şiddet arasındaki fark +0,15 ms. Kuru sahne referansı olmadığından
bu sayıyla yağmurun toplam maliyeti hesaplanamaz.

**Obje karı, ilk geometri sürümü.** 4095 dörtgenle açık ve kapalı
durumların ortalama toplam GPU süresi farkı yaklaşık **+0,19 ms**.
Bu ölçüm yuvarlatılmış kenar, 2,5 cm tarama, yeni PBR ve rüzgâr
yığılmasından önce alındı. Karşılaştırmanın ham turları ve CPU yenileme
maliyeti kayda geçmemiş. Yukarıdaki 0,10–0,18 ms yüzey alanı güncellemesine ait.

**14 Aralık, 2,5 cm tarama ve PBR sürümü, uzun izlerden önce.**
`rt_object_snow_perf.py --baseline --seconds 5` sabit kamerada 1280×720,
%100 kar, 48,6 mm/h, −26,4 °C, 4095 obje dörtgeni. 232 GPU örneği,
ortalama 18,51 ms, p95 21,82 ms, ortanca 43,57 FPS. Ana çizim 6,63 ms,
derinlik 2,68 ms, post 5,58 ms, bulut raster 1,98 ms. Tek obje alanı
yenilemesi CPU'da 6,00 ms sürdü. Bu toplam sahne ölçümünde kapalı tur yok.
Kamera konumu (20,932 / 1,430 / 11,554), hedef (21,595 / 1,137 / 10,866),
FOV 73°. Kamera sabitlik kontrolü 1 mm toleranslı.

**Gölge ve bitki maliyetini karşılaştırırken** aynı Player ve shader
sürümünü, kamera açısını, çözünürlüğü, güneş saatini, rüzgârı ve yağışı
koruyun. GPU ısındıktan sonra gölge atlası, ana çizim, derinlik ve post
sürelerini ayrı kaydedin. Farklı sürüm ve sahnelerin farklarını toplamayın.
Yeni sürüm için sabit karda açık objelere bakarak
`python -B scripts/test/rt_object_snow_perf.py --live` çalıştırın.
Kapalı/açık/açık/kapalı sırasındaki GPU sonuçlarına ek olarak yürürken
`atmosphere.object_snow.build` CPU süresini ve yenileme sıklığını ölçün.

**14 Aralık 11:20, gölge mi geometri mi A/B (Claude).**
`scripts/test/rt_player_foliage_shadow_ab.py --live`, açık Player, preset
`full`, kar %100, 48,6 mm/h, −26,4 °C, yakın yağış açık, sabit kamera,
6 s × 2 tur ileri/geri. 1280×720 GPU ortalaması (ms):

| Vaka | Kare | Gölge atlası | Derinlik | Ana çizim | Post | Bulut |
|---|---|---|---|---|---|---|
| Temel | 21,2 | 1,59 | 3,47 | 7,77 | 6,11 | 1,92 |
| Güneş gölgesi kapalı | 19,0 | — | 3,47 | 7,33 | 6,03 | 1,79 |
| Prepass kapalı | 41,5 | 1,66 | — | 30,63 | 6,16 | 2,67 |
| `quality` preset (proxy açık) | 24,2 | **4,70** | 3,42 | 7,68 | 5,86 | 2,20 |

1920×1080 (720p→1080p→1080p→720p): kare 21,0 → **32,2**, post 6,1 → **13,1**,
ana çizim 7,7 → 10,7, derinlik 3,4 → 3,7, gölge 1,6 → 1,6.
`advance_ms` GPU süresine eşit, CPU kaydı ~2,2 ms → kare GPU'ya bağlı.
Sonuç: güneş gölgesi karenin ~%10'u (−2,2 ms). Çözünürlükten bağımsız pay
yalnız derinlik + gölge + bulut ≈ 7 ms; maliyet bu sahnede **çözünürlükle
ölçekleniyor** ve 1080p'de en büyük kalem post. Prepass kapalıyken ana çizimin
30,6 ms'ye çıkması alfa kesimli bitki overdraw'unu gösterir; prepass bunu
çözüyor. ⚠ `quality` preset'i görünür üçgeni azaltmadı (13,74 M, proxy bu
sahnede etkisiz) ama gölge atlasını 3× pahalılaştırdı, açıklanmadı. Bitkiyi
gizleme A/B'si koşmadı: `scene.set_visible` Player IPC politikasında yok.

**14 Aralık 11:50, post aşamasının bölünmesi (Claude).** Aynı betik
`--suite post`, 1280×720, aynı kar, 6 s × 2 tur (kamera önceki koşudan farklı,
görünür üçgen 14,97 M). `post` GPU aşaması = aerial froxel + `cloud_scene.comp`
(geometri üstü bulut/yerel sis/yağış perdesi march'ı + yakın yağış kompoziti)
+ post compute (aerial/tonemap). Temel post 6,2–6,9 ms:

| Vaka | Post | Fark |
|---|---|---|
| Yerel sis kapalı (`local_weather.fog_enabled`) | 4,29 | **−2,3** |
| Aerial perspective kapalı | 6,37 | −0,5 |
| Bulut adımı 32 → 16 | 6,41 | −0,5 |
| Yakın yağış kapalı | 9,96 | **+3,3** ⚠ |
| Sis + aerial + yakın yağış kapalı | 4,15 | −2,4 |

Kök: `cloud_scene.comp` yarım çözünürlük paylaşımını (4×4 lider ızgarası,
`reuse`) **yağış, yakın yağış ya da şimşek varken kapatıyor**
(`cloudParams.precip.x <= 0.0 && !hasNearPrecip`). Karda her piksel kendi
march'ını yapıyor; bu yüzden post çözünürlükle ölçekleniyor (1080p 13,1 ms).
Yakın yağışı kapatmak maliyeti ARTIRIYOR: menzil 0 olunca perde march'ı
kameradan başlıyor (`cloudNearPrecipRange`). Yani yakın yağış "kapatılarak
kazanılacak" bir efekt değil. Aday düzeltme: yakın damla kompoziti zaten
piksel başına ayrı koştuğu için `reuse` koşulundan `!hasNearPrecip` kaldırılabilir,
perde (precip) için yarım çözünürlük + derinlik farkı kapısı denenmeli.
Görsel kontrol gerektirir (ince yağış şeritleri); yazılmadı.

**14 Aralık 12:00 — yukarıdaki aday DENENDİ, YANLIŞ ÇIKTI, geri alındı (Claude).**
Spawn kamerası, bulut zamanı donuk (`RT_PERF_FREEZE_CLOUD_TIME=1`), şimşek
kapalı, 3×5 s. Yağışta paylaşımı açmak: yağmur post 6,07 → 6,13 ms, kar
5,84 → 5,79 ms (fark yok). Üst sınır (derinlik kapısı da yok, her takipçi
paylaşır, yalnız ölçüm): 6,1 → 5,9 ms. Aynı Player'da sis kapalı hâlâ
−2,4 ms; bulut adımı 32 → 8 etkisiz. Yani sisin 2,4 ms'si piksel başına
tekrarlanan march'ta DEĞİL, march adım sayısında da değil. Post aşaması üç
işi tek damgayla ölçtüğü için (aerial froxel + cloud_scene + post compute)
yeri bu araçla bulunamıyor: önce post içine ayrı GPU damgaları gerekir
(C++). Görüntü: iki oturumda oyuncu kamerası birkaç piksel kaydığından
piksel farkı kullanılamadı; gözle bloklaşma yoktu. Kaynak ve `.spv` bayt
bayt eskisi. ⚠ Bu ölçümde kurallar yüklü değildi (aşağı bak), olaylar yok.

**14 Aralık — Player kuralları reddediyor (derleme bekliyor).** RoadValley'e
11:37'de `npc.footstep` olayı kullanan `son-sinyal-player-footstep-audio`
kuralı yazıldı; 11:06 Player'ı olayı tanımıyor ve `RulesV2::configure` hepsi-
ya-da-hiçbiri olduğu için 366 kuralın tamamı düşüyor (`game.rules_v2` 0).
Hata IPC'de görünmüyor (`game.session.last_error` boş). Yeni Player derlemesi
çözer; tek kural yüzünden bütün oyunun sessizce kapanması ayrı bir iş.

## 12 Aralık 2026 — sonraki sohbet için

### R-07 robotu — yazıldı, derleme bekliyor (Claude)

İki nöbetçi kullanıcının referans görseline göre sıfırdan yapılmış R-07 oldu (Codex'in
GLB'si bırakıldı). `author_r07_model.py` (Blender 5.0, başsız) modeli, rig'i ve klipleri
üretir → `assets/R07.glb`: ~35 bin üçgen, 22 kemik, tek mesh, katı ağırlık; klipler
Idle 4 s, Patrol 1,2 s, Alert 1,5 s, Aim 2 s, Fire 0,3 s, Shutdown 1,2 s. Göz rengi klibin
parçası: camgöbeği ve kırmızı lensler ayrı kemiklerde, gizlenen takım gövdeye geri kayar.
`author_r07_scene.py` kutu nöbetçileri silip aynı adla R-07 koyar, `npc_agent.character`,
`animations` ve `weapon.muzzle_height=0.68`, `muzzle_xz=[0.424, 0.681]` yazar. Yedek
`.pre_r07_20261212_124242/`. Motor tarafı: `NEXT_BUILD_CHECKS.md` başı. Tuzak: silinen
nesnenin adı aynı oturumda yeniden kullanılırsa kaydetme yeni nesneyi siler; betik
sil→kaydet→aç→içe aktar sırasıyla çalışır.

### Robot dönüşü — canlı doğrulama bekliyor

Otomatik saldırı için yatay yön farkı en fazla 8 derece. Durma mesafesinde
robot hedefi görüyorsa dönüş sürer. Kinematik gövdenin hareketi boyunca
Jolt ile engel kontrolü eklendi. Doğu devriyesi içeri çekildi. İki efekt
`npc.fired.normal` yönünü kullanıyor. Önceki JSON `.pre_facing_20261212.rtp`.
Yeni Player x64 Release ile sahne klasöründe `python -B check_facing.py`,
ayrı taze turda `python -B check_patina.py`. Örneklenen yön ve konuma ek
olarak robotun arkasına geçerek dönüş öncesinde hasar gelmediğini, parlamayı
ve doğu odası duvarlarını kontrol et. Önceki testler bu sürümü kapsamıyor.

### Tünel devriyesi ve metal yüzeyler

Ana RTP üçlüsü güncellendi. Önceki sürüm `.pre_patina_20261212/` altında.
Yeniden üretim için üçlüyü sahne klasörüne yeni bir adla kopyala ve
`python -B author_patina.py Kaynak.rtp Yeni.rtp` çalıştır. Kapı artık
yıpranmış bir servis paneli. Lamba korumaları, kirli süpürgelikler, tünel
çerçevesi ve eşikler eklendi. Dört adet 2048² malzeme setinin her birinde
renk, normal, pürüzlülük ve metaliklik var. BIN 15.091.929 bayt büyüdü.
16 hasar yüzeyi hazır. Yeni sürümün GPU süresi henüz ölçülmedi.

Eski devriyede navigasyon ızgarası nöbetçiyi yaklaşık (-1,30 / 0 / -5,03)
konumunda sol duvara taşıyordu. Kayıt odasının arkasındaki yatay devriye,
sınırlı takip ve kısa menzil bu sahnedeki sorunu çözdü. Motorun engelli
hücrelerden yol bulması ayrıca incelenmeli. Güncel x64 Release Player ile
`check_patina.py` testinde z = -1,70 / -3,60 / -5,33 noktalarında sıfır
atış, odada etkin nöbetçi ve sıfır başarısız eylem görüldü. Taze turlarda
`check_recovery.py --colliders` ve `check_recovery.py` geçti.
İlk oturumda duraklatılmış Player'dan IPC görüntüsü istenirken Windows
0xc0000005 kaydetti. Ayrı 1280 × 720 oturumda oyun çalışırken görüntü
alınabildi. Çökmenin nedeni doğrulanmadı.

### Son Vardiya — güncel oynanış

Başlangıç doğu arşivinde (24,35 / 0 / 3,10). 07 levhası ve turuncu oklar
servise yönlendirir. Mavi vardiya kartı kayıt kodunu taşır. Alçak kanalda
C basılı tutulur. Kayıt cihazında 312 için L, J, K kullanılır. Aynı yoldan
Röle 07'ye dönülür, K ile 84,4 MHz'e çıkılır, L ile yayın alınır. Hedef
tahtası, kalibrasyon, isabet sayacı ve kapı etkileşimi kaldırıldı. İki
nöbetçi isteğe bağlı. Önceki görev zincirini ve konumları bekleyen eski
`check_live.py --loop` ve sabit nöbetçi testleri bu sürüme uygulanmaz.

Yerel `Son_Sinyal.rtp` üçlüsünün önceki hali `.pre_recovery_20261212/`
altında. Yeniden üretim için yedek üçlünün kopyasını sahne dizinine farklı
adla koyup `python -B author_recovery.py Kaynak.rtp Yeni.rtp` çalıştır.
Yeni yüzeyler tek bir 1024² renk, metalik ve pürüzlülük atlasını paylaşır.
Otomatik navigasyon çatı üstünü zemin seçiyordu. İki odada yalnız dış üst
kapakların indeksleri çıkarıldı, iç tavanlar ve 16 hasar yüzeyi duruyor.
Bu sahneye özgü çözüm açık hava ve çok katlı sahneler için genellenmemeli.

Mevcut Windows Player ile `check_recovery.py` baştan sona geçti. Hareketler
oyuncu girdisiyle, şifre ve röle tuşları IPC input.pressed olaylarıyla
denendi. Yanlış şifre, hatalı frekans ve ardından doğru bağlantı sınandı.
Başarı turunda oyuncu ateş etmedi. İki NPC'nin hareketi ayrı ölçüldü.
Bileşen hasarıyla isteğe bağlı hedef 2/2 oldu. `check_relay.py` geçti.

İki hareketli kinematik gövde için Player doğrulaması geçti. Hareketli
NPC'lerde devrilme ve Android kabulü ayrıca doğrulanmalı.

### PC kaplamaları ve ortam sesleri

Öncelik PC görsel kalitesi ve darboğaz ölçümü. Android optimizasyonu son aşamada.
Ana sahnenin bu değişiklikten hemen önceki üç dosyası `.pre_station_surfaces_20261212/`
altında. Yeniden üretmek için bu üçlüyü sahne klasörüne farklı bir adla kopyala,
`author_station_surfaces.py` betiğine bu RTP'yi ve aynı klasörde yeni bir hedef
RTP'yi ver. Betik `author_station_audio.py` kurallarını da uygular. Paketlemede
`assets/audio/ambience/ss_arc_12.wav` ve `ss_duct_12.wav` dosyalarını koru.

Panel, duvar ve zemin için 2048² renk, normal ve pürüzlülük haritaları
ekledik. BIN dosyası 21,8 MiB büyüdü. Hasar atlasları 256² kaldı. Player'da
16 yüzey hazırdı. Toplam GPU bellek farkı ölçülmedi. Pano arkı kıvılcımla
birlikte 5,8 saniyede, kanal sesi 8,9 saniyede başladı. İki ses de aktif
görüldü, başarısız eylem yoktu. Ana dosyada `check_relay.py` ve Windows
`check_live.py --player --loop` geçti.

Yeni kaplamalardan önce aynı giriş kamerasında spot ve toz hüzmesi birlikte
kapatılıp açıldı. GPU kare ortalamasının örnek medyanları sırasıyla kapalı
9,48 ms, açık 6,41 ms, açık 6,60 ms, kapalı 7,18 ms oldu. Her turda 110 raster
çizim çağrısı vardı. Dalgalanma nedeniyle hüzmeye kesin bir maliyet atamıyoruz.

### Hasarlı istasyon

Ana `Son_Sinyal.rtp` ve iki yan dosyası güncellendi. Önceki üç dosya aynı
klasördeki `.pre_station_damage_20261212/` altında. Üçü birlikte geri yüklenir.
Yerel `author_station_damage.py` yalnız önceki düzene uygulanır. Yeniden üretmek
için yedek üçlüsünü yeni bir adla sahne klasörüne kopyala ve betiğe bu RTP
ile aynı klasörde henüz bulunmayan bir hedef RTP ver. Betik mevcut hedefi reddeder.

Girişte arızalı elektrik panosu, kopmuş ızgara, asılı kablolar, bakım arabası,
alıcı, iki enerji hücresi ve 84,4 uyarısı var. Doğu odalarında çöken taşıyıcı
ile arşiv dolapları eklendi. Toz hüzmesi gölgesiz spot ve en çok yaklaşık
95 yumuşak parçacıkla oluşturuluyor. Yerel hacimsel saçılma henüz yok.

Windows Player kabulünde kanalın turuncu lambası oyun girdisiyle söndü.
Yedi devrenin tamamı isabet olayında parlak camı gizleyip kararmış iç
parçaları gösterdi. İki arızalı devre sonraki zamanlayıcılarda kapalı kaldı.
Yeniden başlatmada aydınlatma geri geldi. Aynı ışığı paylaşan tüpler birlikte
söner. Röle göstergesi ve acil yol şeritleri devrelerden bağımsızdır.
Pano kapağı yaklaşık 1,76 m'den yere düştü. Üç hareketli eşyada konum
değişimi ve sırasıyla 115, 117, 110 boyanmış texel ölçüldü. Son RTP'de
`check_relay.py` ve `check_live.py --player --loop` geçti. Android kabulü açık.

Girişte 1280 × 720 Player yakalama açıkken çizim çağrıları 96'dan 110'a çıktı.
İki kısa karşılaştırmada eski sahnede ortalama GPU süresinin örnek medyanları
15,42 ve 14,95 ms, yeni sahnede 12,53 ve 15,69 ms idi. Bu oynaklıkla sabit
FPS kazancı veya kaybı çıkarılamaz. Player'ın `advance_ms_avg` medyanı yaklaşık
3,5–3,7 ms'den 6,2–6,3 ms'ye çıktı. Parçacık çizimi ve eşzamanlamayı ayrı ölç.

### Hasar yüzeyi bütçesi

16 yuva dolu. Üç yeni eşyanın UV'lerini ayrı küçük haritalara paketlemek,
512² denemesine göre 256² ile toplam PBR tampon ve doku raporunu 77 MiB'den
52,25 MiB'ye indirdi. Bu değer tüm GPU belleğini kapsamaz. Lambalar ve
kopan kapak hasar atlasından yuva tüketmiyor.

Motor için öneri, kayıtlı yüzey sayısı ile GPU'da tutulan yüzeyleri ayırmak.
`SurfaceImpactPaint.cpp` içindeki 16 sınırını artırmadan önce platforma göre
toplam texel ve bellek bütçesi koy. `WetPaintGpu::rebuildDevice` düzen değişince
aygıt kaynaklarını yeniden kuruyor. Her mesafe değişiminde yüzey ekleyip çıkarma.
Sabit boyutlu sayfaları önceden ayır. Görünür ve yakın yüzeyleri hazırla,
uzaktaki gerçek isabete öncelik ver. Eşikte sürekli yer değiştirmeyi önle.
Boşaltılan sayfanın izlerini nesne yerel koordinatlarında sakla ve geri yükle.
Kabulde odalar arası geçiş, uzaktan isabet, hareketli nesne, önceden hasarlı
yüzeye dönüş, bellek üst sınırı ve kare süresi sıçramalarını birlikte kontrol et.

### Medya

Kullanıcı derleme sonrası Player'da Röle 07'nin canlı osiloskobunu denedi ve
sonucu beğendi. Bu sürümü çalışan referans olarak koru. Aşağıdaki ayrıntılı
kabul listesinin tamamı ve Studio arayüzü ayrıca doğrulanmalı.

[MP4 ve kamera kaynakları](DYNAMIC_TEXTURES.md) Windows'ta canlı IPC ile denendi.
Medya denemeleri ayrı kopyalarda yapıldı. Önceki görev döngüsü Studio ve Player'da geçti. Sonraki toplu
derlemede `MediaProbeVideo.rtp` için 320 × 180 görünür alanı doğrula.
`MediaProbeCamera.rtp` ile önizleme geçti. Kalibre edilmiş fiziksel takip ve
balon boya kaybı ayrıca incelenecek. [Sesli video dışa aktarma planı](VIDEO_EXPORT_ROADMAP.md)
Android Player uyumluluğunu da kapsıyor.

Canlı kabulden sonra değerlendirilecek oyun fikri şu.
84,4 MHz'de L ile bağlantı kurulunca kısa bir kayıt parazitlerin arasından
belirebilir. Kayıt bittiğinde ya da bağlantı kesildiğinde osiloskopa dön.

## 1. Frekans arama — Player'da canlı ekran denendi

Servis kapısı görevinden sonra röleye yaklaş. J ve K ile yedi kademeyi tara.
Güç yükseldikçe ses incelir, lambanın şiddeti ve HUD çubuğu büyür.
84,4 MHz'de %100 görünür. L ile onayla. Yanlış ayar kısa bir ret sesi verir.
Uzaklaşmak paneli kapatır, ayar saklanır. İlk mesaj sesli ve altyazılıdır.
Oyuncu önceki sürümde seslerin çalıştığını doğruladı.

Sahne klasörü `RayTrophiStudio/assets/scenes/son_sinyal/`. Ana RTP ve yerel
betikler Git dışında. `python -B author_relay.py` yalnız röle değişikliklerini güncel
RTP'ye uygular. Temel sahne üretimi de aynı işlevi çağırır. Tam sahne üretimini
sonradan eklenen oda ve karakterleri içeren ana dosyanın üzerine çalıştırmayın.

- Çevrimdışı kabul için `python -B check_relay.py`. İki veri kaynağı, sınırlar,
  iki yön, ret, onay, tek adım ve yeniden uygulama kontrol edilir.
- Player'da sahneyi taze açıp harici terminalde `python -B check_live.py --player --loop`
  çalıştır. Studio'da aynı sahne açık ve Playtest kapalıyken `python -B check_live.py --loop`.
  Test bölge olaylarını üretir. Player tuş haritasını, Studio eylem olaylarını kullanır.
- Elle kabul için kapı açılmadan, menzil dışında ve duraklatmada ayarın değişmediğini
  kontrol et. Röleye yürüyerek yaklaş, çık ve geri dön. 640×360, 1280×720 ve 1920×1080'de
  metin, nişangâh ve alt HUD çakışmalarını, ses farkını ve lamba görünürlüğünü kontrol et.
  Yeniden başlatmada ayar 84,0'a dönmeli.

Python örneği `rt.game.post_event({"type":"input.pressed","target":"ss_relay_up"})`.
IPC aynı olayı `game.post_event` ile alır. Diğer hedefler `ss_relay_down` ve
`ss_relay_connect`. Player'da `game.input_map` üzerinden `tap_key` ve
`{"key":"K"}` gönderilebilir. `game.blackboard` ile scene kapsamındaki
`ss_relay_channel`, `ss_relay_near`, `ss_relay_ready` okunur. Geçersiz yönde sınırda
kalınır. Görev etkin değilken veya menzil dışında eylemler yok sayılır.

## 2. Özgün konsol ve fiziksel etkileşim

İlk 3B sürüm ana sahnede ve `assets/Relay07.glb` içinde. Gövde, sürgü, güç ibresi
ve onay tuşu dört ayrı mesh. Taşınabilir GLB sabit dalga izini taşır. Ana RTP'de
`Relay 07 / live scope` materyali Studio düzenlemede sabit iz, Playtest ve Player'da
512 × 256 çözünürlükte 30 Hz hedefli canlı osiloskop gösterir. Turuncu imleç
sürgüyle hareket eder. Yön tuş takımında sol ve sağ frekansı değiştirir, aşağı onaylar.
Klavye, gamepad, Python ve IPC aynı sahne kurallarını tetikler.

Sahne klasöründe `python -B build_scene.py --relay` mevcut projeyi temel alıp
röleyi ve GLB'yi yeniler. NumPy ve OpenCV üretim sırasında gerekir. Değişiklik varsa
önceki dosyaları tarihli yedek klasöründe saklar. UV0 yüz adaları model üretiminde
paketlenir. Renk, pürüzlülük ve metalik haritaları 2048² çözünürlükte gömülüdür.
Bu UV'leri yeniden açmak için kaplamaları da yeni adalara aktarmak gerekir.

Canlı kabulde 84,0'dan 84,6'ya gidip geri dön. İmleç her adımda sürgüyle aynı
hizada kalmalı, güç ibresi 84,4'te tepeye ulaşmalı. Menzilden çıkıp geri dönünce
konumlar korunmalı. Onay tuşu doğru frekansta içeri basılmalı. Yeniden başlatmada
üç parça da başlangıç konumuna dönmeli. Servis kapağındaki RLY - 07 yazısı okunmalı.
Canlı ekranın derleme sonrası kontrolü [Dinamik ekranlar](DYNAMIC_TEXTURES.md)
belgesinde. Sonraki adımlar fare tekerleği ve açılabilir servis kapağı.

## 3. Odayı çalıştırma ve hikâye

Doğu servis odasına özgün enerji hücresi ve yuvası ekle. Hücre takılınca kablo
şeritleri sırayla aydınlansın. Dağıtım panosunda arşiv ile ana verici arasında
geri alınabilir seçim ver. Arşiv geçmiş kaydı açsın, verici yeni bir yanıt getirsin.
İlk prototipteki kazanma anını bu seçimin sonrasına taşı. İki yol da kontrol
noktasından sonra tamamlanabilmeli. Kayıt, parazit ve temiz konuşma katmanlarını
kendimiz üretelim. İşitsel ipuçlarının görsel eşdeğerini sunalım.

Genel 3B ekran, etkileşim ve ses yetenekleri için önce motorun mevcut servislerini
incele. Gereken yeni işlemler aynı çekirdek üzerinden editör, Python ve IPC ile
sunulmalı. Görev ve hikâye kuralları sahnede kalır.
