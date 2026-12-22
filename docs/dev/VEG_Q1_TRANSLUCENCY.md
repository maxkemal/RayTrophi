# Q1 · Yaprakların ters ışıkta görünümü

22 Aralık 2026 · Canlı kabul kısmi. Aktarım geçti, görüntü farkı ve maliyet açık.

## Q1.1 · 22 Aralık · Player ve eğik açıda yansıma

PttMaps::bakeNormals damar ve yüzey yükseklik farklarını kullanıyor. Studio
1680×945 tek meşe kontrolünde açık nötr piksel sayısı RF 1920, normal kapalı
2522, doğrudan ışık kapalı 53, specular sıfırken 1603. RT 1133 ve specular
sıfırken 787. F0 sıfır olsa da eğik açıda Fresnel kalır. Mikro normal tek neden
olarak doğrulanmadı. Harita üretimi, boya ve geometri değiştirilmedi.

Katmansız, metalik olmayan, geçirgen kesitlerde GGX alfa değeri a+(1−a)·0,42·(1−NoV)².
RF doğrudan ışık F90 değeri RT gibi max(1−r,F0). Ön/arka kosinüs paylaşımı
max(x,0)−xT. Ek harita veya ışın yok. Bu bir yaklaşım. Kesit işareti bitki türü
değildir, benzer ince malzemeleri de etkileyebilir. Yakın çekimde doğal mumlu
yansıma ve hareketli kamerada titreşim kontrolü açık.

Player 1920×1080 Performance single1, fast_raster ve full_vulkan_rt (SVGF/FSR).
JPEG, min RGB >185 ve kanal aralığı <35, tüm kare RF 1973 → 0, RT 622 → 0.
Dört karede arka plandan >10 ayrılan ve ortalama G−R>3, G−B>5 olan 488080
pikselde parlaklık MAE 26,96 → 24,82, RMSE 38,84 → 35,40. Ortalama RF 27,67 →
25,00, RT 44,21 → 42,36. Ortalama fark 16,54 → 17,36. RT kare geçmişi
eşit değil, tek kare karşılaştırması. Studio 128 örnek kabulü tekrarlanmalı.

| 4×256 kare, ortanca GPU ms | Q1 | Q1.1 SPV | Q1.1 SPV + profil ext_lobes kapalı |
|---|---:|---:|---:|
| single0 | 2,304 | 2,481 | 2,479 |
| single1 | 2,911 | 2,879 | 2,727 |
| grove0 | 3,038 | 3,108 | 3,121 |
| grove1 | 3,451 | 3,290 | 3,212 |

Kayıtlar docs/dev/.captures/q1-session-1943/bench11{base,new,lean}.json.
Profil yalnız test için, üretimde açık bırakılmadı. single1 tam ve sade
sürümler arasında ortalama mutlak RGB farkı 0,445/255, maksimum 76.
İlk ölçüm sırasında pencere görünür oldu. T=0 gerilemesi üzerine eklenen
SpecId 14 yeni EXE'de kullanılmayan kodu eler. Önceki EXE için varsayılan açık.
Bu son seçim ve C++ ile otomatik varyant seçimi henüz ölçülmedi.

Soğuk RT kurulumu 274,9 sn. Player doğrudan sunumda tex=nullptr ile çevrimdışı
beklemeye giriyordu. VulkanBackend artık doğrudan sunumda beklemeden döner.
RuntimeSceneViewer derlemeyi üç başarısız sunum arasına katmaz. PlayerRenderHud
HUD açıkken süreyi, kurulum ve hata durumunu gösterir. Sürücü derleme süresi
değişmedi. Derleme sonrası yeni shader anahtarıyla Full RT'ye geçişte olay döngüsü,
IPC, HUD sayacı, kurulum, rastera dönüş ve sıcak önbellek tekrarını sınayın.

## 19.43 Studio ve 19.32 Player x64 Release

Boş oturumda test_vegetation_translucency.live geçti. Ortak kabuk, farklı
yapraklar, aynı malzemenin tekrar kullanımı, Undo/Redo ve RTP turu doğrulandı.
English Oak seed 7 scatter, tarif 0 → 1,26, kayıtlı T 0 → 0,295775.
Kamera (0,7,16) → (0,7,0), FOV 32, otomatik pozlama kapalı, arka plan
solid 0,05, tek yönlü Sun (0,172 / −0,239 / 0,956), beyaz, yoğunluk 5.
1680×945, Vulkan RT 128 örnek. Sekiz JPEG’de ortak 556.105 piksel.
Her görüntüde sol üst renkten maksimum kanal farkı >10. Sekiz kare ortalamasında
G−R >3 ve G−B >5. Parlaklık 0,2126R + 0,7152G + 0,0722B, 0–255 ekran ölçeği.

| Motor | Gölgeli ortalama | Gölgeli ortanca | Gölgesiz ortalama |
|---|---:|---:|---:|
| RayFusion | 26,07 → 27,54 | 22,00 → 20,71 | 34,02 → 63,64 |
| Vulkan RT | 46,57 → 50,64 | 36,78 → 42,71 | 101,59 → 108,67 |

RayFusion gölgeli p90 37,21 → 55,07. Üst parlaklık artıyor, karanlık alanlar
kalıyor. T=0 ve gölgesiz kontrolde de RT daha açık. Sonraki iş tek yaprakta
doğrudan ve dolaylı ışığı ayırmak, ön/arka gölge alıcısı ve ortamı sınamak.

Player RayFusion Performance, RTX 3060 621.24, 1920×1080, sürekli, sınırsız.
Her yüklemede preset yeniden uygulandı. 1 sn ısınma, zamanlayıcı sıfırlama,
yakalama kapalı, ileri/ters sıralı 256 karelik pencereler. Koşul başına
gölgeli dört, gölgesiz iki pencere. Ortalama ve p95 sütunları pencere
istatistiklerinin ortancası. Aynı sürümde T kapalı → açık.

| Kadraj | GPU ms | GPU p95 ms | Ana geçiş ms | Gölgesiz GPU ms |
|---|---:|---:|---:|---:|
| Yakın, 52.022 üçgen | 2,293 → 2,988 | 2,646 → 3,457 | 1,025 → 1,696 | 2,255 → 2,710 |
| 15 meşe, 778.678 üçgen | 2,960 → 3,442 | 3,496 → 3,934 | 1,406 → 1,897 | 2,836 → 3,249 |

Kadrajlar farklı. Yük ana geçişte. Gölge kapalıyken de maliyet var.
Sahneler ve ölçümler yerel .captures/q1-session-1943 içinde. Android,
donanımlı RT Player ve uzak kart kabulü açık. Aşağıdaki ilk uygulama ve
ön inceleme bölümleri tarihsel kayıttır.

## Uygulanan değişiklikler

- VegetationScene.cpp içinde yeni sahne yaprağı için T = g / (3 + g).
  g, 0–3 aralığındaki mevcut tarif değeridir. Seçilen eğri bir başlangıç
  ayarıdır. Scots Pine yaklaşık 0,145, English Oak yaklaşık 0,296 verir.
  g = 0 kapalıdır. Kabuk ve kırılma parametresi değişmez. VegetationBuild.cpp
  yerel bitkilerin Leaf yuvaları için g = 1 kullanır. Renk atlaslı çimler
  ve önceden paketlenen sıralar da buna dahildir.
- Pozitif T ve optik model sürümü malzeme kimliğine katıldı. Aynı dokulu
  farklı optik ayarlar ayrı malzemeler kullanır. Doku belleği paylaşımı
  garantisi yok. Eski sahneler topluca dönüştürülmez. Mevcut ağacı yeniden
  üretip sahneye uygula. Kart, GLB, ayrı Vegetation JPEG önizlemesi ve
  undersideMix değişmedi. Yeni bir kalınlık dokusu yok.
- RayFusion gölge alıcısını aydınlanan yüze iter. Sade yaprak ters ışıkta
  speküler hesabı atlar. Doğrudan ışıkta iki tarafta da ortalama Fresnel
  kullanılır. Ortamın arka yönü uygun sahne yolunda worldIrradiance ile
  okunur. Mevcut gökyüzü yedek yolu korunur.
- Vulkan RT doğrudan ışığı aynı örnek ve tek görünürlük sorgusu ile çözer.
  Arka tarafta yalnız difüz katkı var. Ön tarafta speküler loptan enerji
  kesilmez. bsdf_scatter.glsl ince yüzeyde tekrar 1/T ağırlığını ve sabit
  0,8 zayıflatmayı kaldırır. Bu ortak dosya diğer ince malzemeler ile
  hacim yüzeylerini de etkiler. Kumaş ve SSS karışımını canlı kontrolde izle.

## Doğrulama durumu

- İki C++ dosyası MSVC /Zs, API include haritası, check_plant_card.py ve
  test_vegetation_translucency.py çevrimdışı denetimi geçti. Parti 63'ten
  48 analitik örnek doğrulandı. Bunlar render ölçümü değildir.
- 10 masaüstü SPV derlendi, scalar-block-layout ile doğrulandı. Kaynak
  ve x64/Release/shaders kopyalarının hash değerleri eşleşti. Android için
  üç 32 sayfalı Vulkan 1.1 varyantı x64/Release/shaders_vk11 içinde doğrulandı.
- Önceki ve yeni SPV'de closesthit için statik OpTraceRayKHR sayısı 14,
  görüntü örnekleme/okuma komutları (87–97) 80. Standart RayFusion fragmanında
  832 → 833. Bu sayılar dinamik çağrı sayısı veya süre değildir. Arkadan
  aydınlanan piksel daha önce gölge kontrolüne girmiyor olabilirdi.
- audit_material_coverage, audit_rayfusion_specular_visibility ve
  audit_rt_shadow_pass aynı kaynak ağacında HEAD shader'larıyla da aynı
  hataları verdi. audit_shader_struct_layout malzeme düzenini geçti, değişmeyen
  RasterCull.Globals için 244/240 bildirdi. Koşullu uint region[] uzantısı
  C++ tarafında ayrıca ayrılıyor. Bu dört denetim tamamen yeşil değil.

## Yeni x64 Release sonrası

Studio'yu yeni ve gözden çıkarılabilir boş oturumda aç. Dış terminalde
`python -B scripts/test/test_vegetation_translucency.py --disposable` çalıştır.
Test ayrı yaprak malzemeleri, ortak kabuk, Undo/Redo ve kaydet/aç sonrası
.shared değerlerini denetler. İki yeni proje dosyası üretir ve sonuncuyu
açık bırakır. Açık çalışma projesinde çalıştırma. Sonra aşağıdaki Player
matrisinde görsel farkı ve süreyi ölç. Eski paketleri yeni shader ve sahneyle
yeniden paketlemeden karşılaştırma.

Kapsam RayFusion sahne görünümü ve Vulkan RT. OptiX ve CPU sonuçları ayrıca ölçülmeli.

## Player kalite ve maliyet kararı · 22 Aralık

Player ve Studio aynı ince yaprak davranışını hedefler. Tüm kalite kademelerinde
ön ve arka aydınlatma, alfa silueti, normal yönü ve enerji paylaşımı korunur.
Aynı ışıkta bir yaprak LOD değiştirince arka ışığı kaybetmemeli. Uzak kartta
taç ortalamasıyla yaklaşım kullanılabilir. Kalite, örnekleme ve detay düzeyini ayarlar.

- RayFusion için mevcut arka difüz hesabını kullan. MaterialPreviewCoverage.cpp
  221–225 içinde pozitif translucent, kMpSpecExtLobes seçimini etkiliyor.
  material_preview_frag.frag 1719–1728 ve 2018–2024 arka ışıkta gölge ve
  ortam örneklemelerini artırabiliyor. Yaprak içermeyen çizimlere etkisini de ölç.
  Önce mevcut ışık yönünü ve görünürlük hesabını paylaşmayı dene.
- Vulkan RT için ışığın geldiği tarafa göre mevcut doğrudan ışık örneğini
  değerlendir. Ön ve arka için iki ayrı ışın göndermeden doğru taraftan
  görünürlük sorgula. Daha önce elenen arka örneklerin maliyetini ayrıca ölç.
  Geçişte yansıma ve iletimden birini örnekle. Ağırlık ve örnekleme olasılığı
  tutarlı olmalı. Player paketinde HardwareRT ve RayFusion yolları mevcut.
- İlk ölçümde ayrı bir kalınlık dokusu gerektirmeyen sabit malzeme payını dene.
  Yüksek detayda damar kalınlığı için mevcut doku kanallarının kullanımını
  doğrula. ORM alfa yükseklik taşıyabildiğinden körlemesine üzerine yazma.

Kabul deneyi aynı çözünürlük, kamera rotası, pozlama, ışık ve sabit seed ile
değişiklik öncesi ve sonrası yapılır. Isınma sonrası yapraksız kontrol, tek
ağaç, yoğun koru ve uzak kartı ayrı ölç. RayFusion ve RT için GPU kare süresi
ortanca ve p95 farkını ms ve yüzde olarak, mümkünse gölge sorguları ile doku
okumalarını raporla. Görsel kontrolde ön/arka oranı, gölge sızıntısı ve
LOD parlaklık sıçramasını karşılaştır. PC ve desteklenen mobil yolları ayrı
değerlendir. Henüz GPU maliyeti ölçülmedi veya sayısal bütçe belirlenmedi.

## İlk inceleme · düzeltme öncesindeki bulgular

| Aşama | Kaynakta gözlenen | Görsel etkisi ve yapılacak kontrol |
|---|---|---|
| 1. Sahne malzemesi | PttMaps.cpp 830–848, VegetationScene.cpp 106–131, PrincipledBSDF.h 69–73 ve 359–361 | Tarifin transmission değeri Material.translucent alanına geliyor. materialId alfa, albedo, ORM ve normal aktarıyor. Yeni PrincipledBSDF nesnesinde translucent sıfır kalıyor. underside ve undersideMix de bağlanmıyor. İki renderer bu noktadan önce aynı veriyi kaybediyor. |
| 2. Malzeme paylaşımı | VegetationScene.cpp 106–111 ve 460–468 | Plant_Leaf_ anahtarı yalnız üç görüntünün baytlarına bağlı. Aynı dokular ve farklı geçirgenlik için ilk malzeme dönebilir. Etkin optik değerleri ve model sürümünü kimliğe kat. Paylaşılan nesneyi yerinde değiştirme. Eski proje açma ve Undo testini ekle. |
| 3. RayFusion | material_preview_frag.frag 1521–1533, 1637, 1707–1771 ve 2018–2024 | Genişletilmiş malzeme yolu açıkken ön difüz 1−T, arka difüz T ile ağırlıklı. Ortamın arka yönü de örnekleniyor. T sıfırken katkı yok. Gölgeli ve gölgesiz denemede arka yüzün kendi gölgesini, normal yönünü ve aktif varyantı kontrol et. Yeni bir aydınlatma sistemi gerekmiyor. |
| 4. Vulkan RT doğrudan ışık | closesthit.rchit 2435–2544 ve 2609–2614 | N·L sıfırın altındaysa örnek gölge ve BRDF hesabına ulaşmıyor. Yönlü güneş için de geçerli. Arka difüz terimi, doğru taraftan gölge ışını ve ön difüz enerji payı birlikte gerekli. Mutlak kosinüsü tüm BRDF'ye uygulamak arka yüze de yansıma ekler. |
| 5. Vulkan RT dolaylı ışık | closesthit.rchit 2672, bsdf_scatter.glsl 896–904, 1465–1475, 2057–2078 | Metalik olmayan difüz alt dalda geçen örnek albedo × 0,8 ile, yansıyan örnek albedo ile çarpılıyor. Seçimden sonra ayrıca olasılığa bölünüyor. Karışım ağırlığı eksik görünüyor. SSS ve kaplama kapalıyken beyaz ortam testiyle doğrula. |

T burada ince yüzeyin difüz geçiş payıdır. PrincipledBSDF.transmission cam ve su
kırılması içindir. RayFusionBounce.cpp 196–209 ve 283, kırılmalı malzemeleri
dışarıda bırakıyor. Kesikli yapraklarda translucent değerini taşıyor.
rayfusion_probe_bounce.glsl 398–399 bu ağırlıkla yön değiştiriyor.
Mevcut kesikli alfa, saydamlık ve gölge maskesi ayrı tutulmalı.

## Sayısal kanıt

- PttRecipeFields.inl transmission aralığı 0–3. PttRecipePresets.inl içindeki
  235 atamanın 129'u 1, 79'u 1'in üzerinde. En düşük 0,51 ve en yüksek 1,26.
  English Oak 1,26, Scots Pine 0,51. Doğrudan kırpma 208 tarifi 1'e yığar.
  TreeGen [src/tree.js](https://github.com/SamG-Coder/ProcThreeTree/blob/92e229d5e1c177cd67829a6e06e11d113af7ec29/src/tree.js)
  leafTransmission ile ek doğrudan ışık üretir ve arka yüz rengini ayrıca karıştırır.
  Tarif değerini sakla. Studio'nun 0–1 difüz payına monoton dönüşümü ölçerek seç.
- RT difüz alt dalı için örnek hesap. T=0,25, SSS=0, iki yönde eşit beyaz ışık,
  birim albedo ve dal seçimi öncesi birim ağırlık varsayımıyla mevcut iki
  örneğin koşullu ortalaması 0,25 × 0,8 / 0,25 + 0,75 / 0,75 = 1,8.
  Mevcut 0,8 emilim katsayısıyla ağırlıklı karışım 0,95 olur. Bu analiz
  yalnız ilgili alt dala aittir. Bir karede ölçülen parlaklık oranı değildir.
  0,01 eşiğinin iki yanını da karşılaştır.
- Doğal çim ve çalıların ortak üretim yolunda VegetationBuild.cpp 61–93
  kendiliğinden yaprak geçirgenliği eklemiyor. Plant_Card1 uzak kartı ayrı
  bir malzeme. VegetationAsset.cpp 751–764 GLB için çift yüz ve alfa maskesi
  yazıyor. Bu yolların yakın ağaç malzemesiyle aynı görünmesi garanti değil.

## Açık Studio'da değişiklik yapmadan yapılan kontrol

Dış terminalde scripts/test/rt_ipc.py üzerinden 344 tür görüldü. material.list
20 kayıt döndürdü, Plant_Leaf_ adına rastlanmadı. Sahneye nesne eklenmedi.
Aşağıdaki dört tarif değeri yanıtta aynen okundu. Her seferinde 52.022 üçgen,
6.928 yaprak ve aynı JPEG elde edildi. SHA-256 ilk 16 hane e7b0e3e03a24368d.
Bu yalnız Vegetation önizleme yoludur. Sahne renderer'ları ölçülmedi.

```python
# scripts/test dizininden, Studio dışındaki Python ile
from hashlib import sha256
from rt_ipc import RtIpc
client = RtIpc()
try:
    for t, u in [(0, 0), (1.26, 0), (3, 0), (0, 1)]:
        result = client.call("vegetation.build", species="English Oak", save=False,
            parameters=dict(seed=7, meshQuality="scatter", transmission=t, undersideMix=u),
            preview=dict(yaw=30))
        print(result["recipe"]["transmission"], result["recipe"]["undersideMix"],
              sha256(bytes.fromhex(result["jpeg_hex"])).hexdigest()[:16])
finally:
    client.close()
```

## Kabul ve sınırlar

1. Ayrı test sahnesinde aynı seed ve doku ile iki English Oak oluştur. Sadece
   geçirgenliği değiştir. İki bağımsız yaprak malzemesi, ortak kabuk ve
   geri al/kaydet/aç sonrası korunan değerler iste. T=0 kontrolünü sabit tut.
2. Tek yaprakta sabit pozlama, sabit kamera ve yönlü ışıkla çalış. Ön/arka
   0°, 45°, 85° örneklerinde lineer difüz parlaklık ve gürültü ölç.
   Ortamı ve yansımaları ayır. Normal haritası ve gölgeyi ayrı ayrı aç.
   Arkadan katkı T ile artmalı, ön pay azalmalı, opak dal ve cam değişmemeli.
3. Aynı deneyi taç içinde ve uzak kartta tekrarla. Gölge sızıntısı, kart
   geçişi ve kare maliyetini kaydet. Çim için ayrı kontrol kullan.
4. Önce Studio malzeme aktarımı, kimlik ve RT enerji dengesini birlikte çöz.
   Sonrasında kalınlık haritasını değerlendir. Paint ve editör kapsamı sabit.
   Antigravity 61–66 yalnız bağımsız ölçüm ve prototip üretir.
