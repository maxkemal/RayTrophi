# Vegetation Studio ve TreeGen Studio editör karşılaştırması

## 22 Aralık · hacim budaması altında dal düzenleme

Elle çizilen dalın kayıtlı noktaları gövdeye göre metre cinsinden ofsetler.
Sıkıştırılmış tabana bu ofsetleri toplamak tutamakları budama hacminin dışına
taşıyordu. Şimdi her nokta önce gerçek tabana ekleniyor, ardından mesh ile
aynı Volume::point dönüşümünden geçiyor. Edit modunda sürükleme bırakılınca
ters dönüşüm uygulanıyor. Sınırın kendisi ve ötesi erişilemez. Bu noktalar
ve ±100 m üzerindeki ofsetler reddediliyor. Değişmeyen koordinatlar korunuyor.

IPC `vegetation.draft` ve Python `rt.vegetation.draft` için action=axes yanıtı
etkin hacimdeki elle çizilmiş eksenlerde iki ek alan içerir. `control_origin`
budama öncesi yerel başlangıç noktasıdır. `controls` kayıt sırasındaki
görünür XYZ tutamaklarıdır. `points` örneklenmiş eksen olarak kalır.
Yazma yine revision kontrollü set ile branchSplines üzerinden yapılır.
Bunlar tarif tutamaklarıdır. Shape deformasyonu veya fırçanın yeniden
örneklediği eğrinin her noktasıyla çakışmaları beklenmez.

Yeni x64 Release açıldığında boş test oturumunda dış terminalden
`python -B scripts/test/test_vegetation_branches.py --scene` çalıştır.
Yaş 35, üç sınır, negatif Y ve iki Undo denetlenir. Elle Edit modunda
yükseklik sınırı yakınında bir noktayı taşı, bırakınca sıçramadığını,
sınır dışı bırakmanın dalı değiştirmediğini ve Undo ile eski yerine
döndüğünü kontrol et. Draw, kökten yeniden bağlama ve Shape ayrı kabul ister.

### Antigravity 60 ek kontrolü

[TreeGen 219c834 boyama editörü](https://github.com/SamG-Coder/ProcThreeTree/blob/219c8344d908272f9e490b0a2260435666c71709/editor/paint/index.js)
projection, flatten ve renk, normal, yükseklik, roughness, AO, ORM seçenekleri
içeriyor. Bu kaynak incelemesi, aynı UV üzerindeki iki yüzeyin bağımsız
boyandığını kanıtlamıyor. [E1](VEG_EDITOR_PAINT_AUDIT.md) çift dal deneyi açık.

## 22 Aralık · aynı bitkide kabul

Yeni, kaydedilmemiş, boş ve gözden çıkarılabilir Studio oturumunda dış terminalden
`python -B scripts/test/test_vegetation_editor_chain.py --disposable` çalıştır.
Test yeni bir RTP oluşturup açar ve açık bırakır. Mevcut projede çalıştırma.
English Oak, seed 7, elle çizilmiş dal 3, yaş 35 ve 2 m yükseklik sınırı.
İki Undo ve iki Redo sırasında dal noktaları, kaynak kimliği, konum ve
revizyonu denetler. RTP açılınca reçeteden yeniden üretilen sınırları,
üçgenleri ve büyüme raporunu karşılaştırır. Canlı sonuç bekleniyor.
Ardından fareyle Edit ve Prune, yaş 1 → 10 → 30 → 130 → 0 ve taslak Undo
kontrolünü yap. Sahne geçmişi ile taslak geçmişini ayrı değerlendir.

PlantTexturePaint.h renk damgalarını atlas üzerinde birleştiriyor. Aynı UV'yi
kullanan iki yüzeyi ayırmak için vuruşun hedef yüzeyini de saklamak ve örnekleme
sırasında ayırt etmek gerekiyor. E1 için iki ayrı dalda çakışan UV seç.
İlk dalın rengini değiştir, ikinci dalı ve alfa kesimini karşılaştır. Roughness
ve normal için ayrı testler yap. Atlas boyamasını mevcut reçetelerde koru.
Bölgesel boyama ve PBR kanalları henüz uygulanmadı.

## Önceki inceleme · 2bb8c3a

22 Aralık 2026 · Kaynak incelemesi ve kabul planı

TreeGen tarafında [önceki editör](https://github.com/SamG-Coder/ProcThreeTree/blob/2bb8c3a6348533b3d3d4b739ebeff6338530f264/editor/app.js)
ve üretim çekirdeği incelendi. Tür paritesi için sabit taban v2.20.0
(`3f0e5cf`). Bu tabandaki 706 ağaçtan 235'i kaynak kataloğumuzda.
Kaynakta 14 temel bitki ve 90 yaklaşık önayarla 339 öğe var. Önceki 337
öğenin canlı önizlemesi üretildi. Ortanca ve biberiye ile güncellenmiş
gelincik, papatya ve beş başaklı çim canlı kabul bekliyor.
20 çim, 40 çiçek, 20 çalı, 8 eğrelti önayarı IPC testini geçti.
Yaklaşık adlar (Approx) ile biter. vegetation.species ayrıntıları mapping,
source_id, base_species, botanical_name, tags ve limitations alanlarını
paylaşır. Temel tür ve botanik ad aranabilir. 232 ağaçta üçer tohumun
606/696 karşılaştırması geçti. Blackwood ve Lombardy eşleşti. Kabuk
şeritleri ve dört türdeki ek farklar VEG_HANDOFF başında kayıtlı.
Kaynakta dört tür için kök ve gövde düzeltmeleri, Common Lilac (Approx)
için karşılıklı yaprak ve salkımlar, Lavender için başaklar eklendi.
Yeni üreticilerin yakın ve uzak görsel kabulü derleme sonrasında.
Katmanlı yüzey boyama IPC testi geçti. Fare ve görsel kabul açık.
Büyüme ve hacim budama IPC testleri geçti.
Bu raporda “mevcut” kodda bulunan işlevi belirtir. Yeni derlemede görsel
kabul ve kullanıcı etkileşimi ayrıca sınanacak.

## İş akışları

Kabuk testi için IPC `vegetation.build` veya Python `rt.vegetation.build`
ile bir ağaç seç, save değerini false yap ve preview gönderme.
`stats.bark_samples` içinde kare doku boyutu size ve albedo, normal, orm
haritalarının RGBA baytları bulunur. Her haritada topLeft (0,0), center
(n/2,n/2), midRight (3n/4,n/2) ve bottomMid (n/2,n−1) örneklenir.
Örnekler doku üretimini sınar. Tam görüntü karşılaştırması ayrıca gerekir.

3B boyama kabulü. Canlı B üzerinde görünen ilk opak örneğe boya, A'yı
koru. Orbit ve boya birbirini engellemesin. Doku tekrarını açıkça göster.
Eski izleri aç, katman ekle, seç, sırala, gizle, karıştır, opaklığı değiştir
ve sil. Esc iptal, tek sürükleme tek Undo. Perspektif ve ortografik kamerada
IPC ile aynı UV, boşlukta iz yok, alfa ve gizli katmanda taban renkleri aynı.
Dar/geniş panel, ölçek, klavye, fare ve kaydet/aç kontrolleri gerekli.

Yeni kabul hedefleri. Yıldız ve favori filtresi taslağa dokunmayacak.
Kart/liste, kategori, sıra ve yükseklik kullanıcıya ait olacak. Alt tutamak
fareyle sürüklenebilmeli, klavyeyle değiştirilebilmeli ve sıfırlanabilmeli.
Kesim ve yeniden sürgün tohumla tekrarlanacak, kapalıyken geometri korunacak.
Boyama tarifle taşınmalı, geri alınabilmeli ve dışa aktarılan dokuya yansımalı.
A/B sürelerinde ölçülmeyen GPU maliyeti gerçek GPU süresi gibi gösterilmemeli.
Tüm kontroller için dar/geniş panel, ölçek, klavye/fare ve canlı kabul açık.

Katalog kabulü (22 Aralık). Botanik ad, etiket ve coğrafi bölgeyi sözcük
bazında birlikte ara. Tür grubunu koruyarak ad veya varsayılan boya göre
sırala. Sonuç sayısı ve kart ayrıntıları görünür olmalı. Temizleme taslağı
değiştirmemeli. Dar/geniş görünüm, ölçekler, klavye ve fare, boş sonuç ve
yanlış sıralama değeri test edilecek. IPC ve Python aynı sonucu vermeli.

`vegetation.species(search="Ficus rainforest", category="tree", sort="name")`
Fiddle-leaf Fig, Giant Yellow Fig ve Wild Fig döndürmeli. Python modülü
`rt.vegetation`. IPC'de aynı üç alan isteğe bağlı. Varsayılan katalog
sırasını korur. `details` altında botanical_name, tags, category ve
height_m bulunur. height_asc ve height_desc ağaçların katalog boylarını
kullanır. Yerel bitkilerin height_m alanı null olur ve iki yönde de sona gelir.

| TreeGen iş akışı | RayTrophi karşılığı | Kalan kabul veya eksik |
|---|---|---|
| Katalog, arama, ayrıntılar | Botanik ad, etiket, bölge, boy, favoriler, kalıcı görünüm ve sıralama | Yeniden başlatma ve tutamak kabulü |
| Inspector ve sayısal düzenleme | VegetationUI, vegetation.parameters ve draft | Dar panel, ölçek, klavye ve fare |
| Odak ve A/B | Focus view, Pin A, Replace A, True scale | Kamera, aydınlatma, taraf değiştirme ve düzeni geri yükleme |
| Performans karşılaştırması | Yükseklik, yaprak, üçgen, üretim, önbellek ve CPU süreleri | Gerçek GPU süresi ölçülmüyor |
| Dal çizimi ve düzeltme | PlantBranchStroke, Draw, Edit, Shape, Prune, Fan out, Regrow | Yaş değişirken devre dışı kalan elle çizilmiş dallar ve hacim sınırındaki tutamaklar |
| Tarifi yeniden açma ve kurtarma | Önayarlar, scene_apply, scene_get, repair, bağlı scatter | Değiştirilmiş ağacı kaydet/aç, kopya ve bağlı kaynak davranışı |
| Üretim ve dışa aktarım | GLB, malzemeler, kalite seçenekleri, yönlü atlas, Player | Uzak kartın gerçek piksel ve ters ışık testi açık |
| Yaşa göre büyüme | Growth alanları, yıllık yükseklik grafiği, Grow, Pause, Step | Yeni kod. Tür ve tohum karşılaştırması ve oynatma kabulü bekliyor |
| Hacim budama | Üç eksen, kesim yüksekliği ve yeniden sürgün | Kesim yüzeyi ve tohum kabulü |
| Kabuk ve yaprak boyama | Canlı 3B yüzeyden UV seçimi, atlas ve Mesh Paint renk katmanları | Paylaşılan UV tekrarı, bölgeye özgü projeksiyon ve PBR kanalları açık |
| Metinden bitki tasarımı | Tür ve tarif seçimi yapılabiliyor | TreeGen'in doğal dil yorumlayıcısına eşdeğer doğrulanmadı |
| Mevsim | Mevsim geçişi, yaprak rengi ve yüzey ayarları | Canlı geçiş ve rüzgâr kabulü açık |

## Tercihler, boyama ve A/B

`vegetation.catalog_preferences` boş istekle okur, verilen alanları günceller.
Python örneği `rt.vegetation.catalog_preferences({"favorites":["Silver Birch"],"favorites_only":True,"grid":True,"height_em":18,"category":"tree","sort":"name"})`.
SDL kullanıcı dizininde RayTrophi/Studio altında vegetation-library.json kullanılır.
Arama geçicidir. Proje ve taslak değişmez. Alt tutamağı sürükleyin veya
odaktayken = ve - tuşlarını kullanın. Aralık 5–48 em, çift tık veya Home ile 15 em.

Material → Paint bark and leaves → Use Mesh Paint brush geçerli fırçayı
bir kez kopyalar. IPC `vegetation.draft` ve Python `rt.vegetation.draft`
için eylem `mesh_brush`. RGB, yarıçap (1024'e bölünüp 0.002–0.125 aralığına
çekilir), opaklık (strength × flow), aralık ve yumuşama okunur.
Paint/BrushMath.h fırça ağırlığını ve kanal karışımını iki araçta paylaşır.
Fareyi bırakınca tek taslak adımı oluşur. Esc sürmekte olan çizgiyi iptal eder.

`parameters.texturePaint` en fazla 512 iz taşır. Örnek bir iz
`{"slot":"bark","u":0.4,"v":0.6,"radius":0.03,"opacity":0.8,"rgb":[0.7,0.2,0.1],"falloff":0.65}`.
Hedef bark veya leaf. UV ve renk 0–1, ilk satır v=0. Kabukta kenarlar
tekrarlanır, alfa korunur. 14 temel bitki ve 88 türev önayar bu aracın dışında.

**3B kullanım.** Material → Paint bark and leaves → Paint on 3D mesh.
Live preview açıkken B üzerinde sürükle. Shift ile sürüklemek kamerayı
döndürür. Fırça merkezinin altındaki ilk görünür kabuk veya yaprak seçilir.
İmleç ve çizgi örnekleri anında, bileşik renk önizleme yenilendiğinde görünür.
Fırça yarıçapı UV birimindedir. Aynı atlası kullanan yüzeyler izi paylaşır.
Bark ve Leaves seçimi 2B tuvali ve katmanda temizlenecek haritayı belirler.
İsim, katman sırası, görünürlük, opaklık ve karışım düzenlenebilir.

IPC `vegetation.build` ve Python `rt.vegetation.build` için `save=false`
ve `preview={"surface":[[0.5,0.5],[0.5,0.85]]}` kullan. En fazla 512
normalize ekran noktası soldan ve yukarıdan ölçülür. `surface_hits` aynı
sırayla boşluk için null, yüzey için slot, u, v döndürür. Kart görünümü
reddedilir. A/B'de yalnızca canlı B sorgulanır. Vuruşların slot, u, v
alanlarına fırça değerlerini ekleyip katmanın dabs dizisine koy.

Eski düz iz dizisi okunur. Katmanlı `parameters.texturePaint` örneği

```json
{"layers":[{"name":"Moss","visible":true,"opacity":0.7,"blend":"multiply","dabs":[
  {"slot":"bark","u":0.4,"v":0.6,"radius":0.03,"opacity":0.8,"rgb":[0.2,0.5,0.1]}
]}]}
```

Alt katmandan üste 1–8 katman, ad 1–64 UTF-8 bayt, toplam 512 iz.
Karışımlar normal, add, multiply, screen ve overlay. Sonuçta
`stats.paint_layers` ve `stats.paint_dabs` gizli katmanları da sayar.
Kalıcı taslak için `vegetation.draft` üzerinden set eylemine geçerli
revision ve tüm parameters değerlerini ver. Undo ve redo aynı taslakta.

A/B sonuçlarında `stats.cache_hit`, `preview_format`, `preview_bytes`,
`hex_ms` ve `pair_ms` alanlarını kontrol edin. Editördeki SDL gönderimi
ve hazır sonuç bekleme süreleri CPU tarafına aittir.

## Hacim budama

[TreeGen pruning.js](https://github.com/SamG-Coder/ProcThreeTree/blob/2bb8c3a6348533b3d3d4b739ebeff6338530f264/src/pruning.js)
sınırın son beşte birini yumuşatır. Aynı dönüşümü bitkinin yerel uzayında
gövde, yaprak, dal ekseni ve seçim yüzeyine uyguluyoruz. Normaller için
dönüşümün ters transpozunu kullanıyoruz. Tabanın altında yükseklik sınırı
uygulanmaz. Dal düzenlemeleri önce hesaplanır, hacim sınırı en son gelir.
Kaydedilen kontrol noktaları budama öncesi tarif uzayında kalır.

- `heightCap` 0–100 m, `widthCap` ve `depthCap` 0–200 m. Yatay değerler
  tam genişliktir. Sıfır ilgili sınırı kapatır.
- `cutHeight` 0–8 m, sıfır kapalı. 0,6 m altındaki pozitif kesimler dipten,
  diğerleri tepeden sürgün verir. `regrowthYears` 0–20 yıl, varsayılan 3,
  sıfır yeni kesimdir. Bu işlem biçimi prosedürel olarak üretir.
- Kontrol noktasıyla sınıra yaklaşırken görünür yüzeyi, aynı dalı yeniden
  seçmeyi, Undo ve sıfırlamayla önceki biçime dönüşü sınayın.

## Yaşa ve yetişme ortamına göre büyüme

[TreeGen growth.js](https://github.com/SamG-Coder/ProcThreeTree/blob/2bb8c3a6348533b3d3d4b739ebeff6338530f264/src/growth.js)
kaynak alınmıştır. Model görsel tasarım içindir. Sabit koşullarda yılları
dört mevsimde değerlendirir. Su, toprak, ışık ve rüzgâra göre gelişimi,
stresi, gövdeyi, tacı, kabuğu ve yaprakları değiştirir. Tarifte yetişkin
ölçüleri kalır. Her yaş ilk tariften hesaplanır. Yerel çalı, çim, çiçek ve
eğrelti üreticilerine ağaç modeli uygulanmaz.

| Parametre | Aralık veya seçenek | Varsayılan |
|---|---|---|
| growthAge | 0 kapalı, 1–500 yıl | 0 |
| growthSoil | loam, sand, clay, peat, rocky | loam |
| growthTerrain | level, slope, ridge, valley | level |
| growthWater | 0–80 mm/hafta | 24 |
| growthSunlight | 0–100 | 85 |
| growthSunAngle | 0–360 derece | 30 |
| growthFertility | 0–100 | 80 |
| growthWind | 0–100 | 15 |

Yeni büyüme sayıları tamsayıdır. Geçersiz seçenek, tür ve aralık hataları
alan adıyla döner. Hacim sınırları ondalık kabul eder. İki grup da
`vegetation.parameters` ile keşfedilir. İç içe TreeGen `growth` nesnesini
içe aktarma desteklenmez. Yerel düz alanlar diğer tarif alanlarıyla aynı
yoldan kaydedilir.

```python
# Harici terminalde scripts/test dizininden, Studio açıkken
from rt_ipc import RtIpc
q = RtIpc().call
params = dict(seed=1, growthAge=35, growthSoil="loam", heightCap=6, widthCap=4)
result = q("vegetation.build", species="Silver Birch", parameters=params, save=False)
print(result["stats"]["growth"], result["stats"]["bounds_max"])
```

Python bağlamasında `vegetation.build("Silver Birch", parameters=params, save=False)`
aynı servisi çağırır. Oynatma her tamamlanan önizlemeden sonra
`vegetation.draft` üzerinde revision kontrollü `set` ile yaşı artırır.
Betik de tüm taslak parametrelerini koruyup `growthAge` değerini 1, 5 veya
10 yıl artırabilir. Aynı gesture bir geri alma adımında birleşir.
`stats.growth` içinde age, stage, height, radius, vigour, increment, stress ve
annual_height vardır. Grafikteki değer modelin budama öncesi boyudur.
Gerçek geometri için bounds_min ve bounds_max kullanılır.

## Kabul sırası

1. [Yeni derleme kontrolleri](NEXT_BUILD_CHECKS.md) içindeki katalog,
   büyüme ve kart testlerini çalıştır. Canlı kabulde aynı seed ve çevrede
   yaş 1, 10, 30, 130, ardından 0 ve Undo ile başlangıca dönüşü dene.
2. Dar ve geniş panelde, desteklenen UI ölçeklerinde, klavye ve fareyle
   alanları ayarla. Oynatma sırasında Pause, panel kapatma, tür değiştirme
   ve yeni taslak revizyonu eski işi durdurmalı. Geç gelen sonuç yeni
   taslağın yerine geçmemeli.
3. Sahne, bağlı scatter, GLB, önayar ve RTP kaydet/açta sınırları ve yaşı
   doğrula. Player ve Android tarafında üretilmiş düz ağ ve kaplamaları kontrol et.
4. Kesimi aynı tohumla tekrarla. Boyamada kabuk dikişini, yaprak alfasını,
   Undo, Esc, RTP ve GLB sonucunu denetle. Katalog tercihlerini yeniden aç.

[TreeGen katkı takibi](VEG_TREEGEN_CONTRIBUTIONS.md) bu rapordaki
yerel farkları ve upstream kaynaklarını ayrı ayrı kaydeder.
