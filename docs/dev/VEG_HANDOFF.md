# Vegetation Studio — devir notu (2026-12-20)

> **Durum:** CANLI — yeni sohbet buradan başlar.

## VEG5b devamı · Ortak derleme öncesi

Kaynak ve MSVC /Zs denetimleri geçti. Studio açılmadı. Canlı kabul ve performans
ölçümleri [NEXT_BUILD_CHECKS](NEXT_BUILD_CHECKS.md) içinde. Eski ölçümler
önceki sürüme aittir.

- Mesh ve Focus mevcut CPU raster yolunda çift eksenli orbit, perspektif ve
  ortografik kamera kullanır. View... açıları dereceyle alır. Reset view ilk kameraya
  döner. True scale iki modelin merkez düzlemindeki piksel/metre değerini eşler.
- Frame in scene uygulanmış bitkiyi seçer ve mevcut sahne kamerasıyla kadraja alır.
  Sırasıyla vegetation.scene_get, select.object (nesne seçimi), camera.frame_selected
  (lock_pivot=false) ve vegetation.draft(action=scene) servislerini kullanır.
  Düzenleme sırasında sahneye geçici geometri eklenmez. Ayrı GPU taslak görünümü açık.
  Boştaki önizleme verisi Apply ve Add için taşınır. Tam reçete değiştiyse yeniden üretilir.
- vegetation.build ve rt.vegetation.build için save=false ve preview nesnesinde
  yaw [-360,360], pitch [-90,90], zoom [0.5,3], perspective boolean kabul edilir.
  Varsayılanlar 32, 0, 1 ve false. impostor=true ile yalnız yaw kullan.
  En yakın 45 derecelik görüntü üretilir. Yanıtın impostor alanında index (0-7),
  views (8), span_m ve png_hex (160 x 160 RGBA, önceden aydınlatılmış) bulunur.
  JPEG dama zeminlidir. Sıfır yönü +Z, artan açı +X yönündedir. Pivot sınır kutusu
  merkezidir. Taslak değişince sekiz görüntü de düşer. IPC çağrıları bağımsızdır.
  Bu görüntüler henüz Player veya GPU uzak çiziminde kullanılmaz.
- Scatter LOD, rüzgâr kapalı olsa bile yalnız bağlı bitkilerden oluşan grupları
  tanır. Karma grupta mevcut davranış korunur. LOD0 aynı düz geometriyi kullanır.
  LOD1 ve LOD2 kurucusu kaynak dizilerini kopyalamadan okur. Uzakta mevcut
  çapraz kart kullanılır. RT, gölge ve rüzgâr ayarları değişmedi.
- vegetation.presets geçerli dosyaları sıralar. rejected sözlüğü yüklenemeyen
  adları ve nedenlerini verir. Dokuz örnek Release kitaplığına kopyalandı.
- GrassTuft.cpp Studio proje listesinde. Katalog, reçete yüzeyi ve Player üretimi açık.
  Halep çamı yalnız RT_VEG_CANDIDATES ile bağımsız testlerde açılır. ProcThreeTree
  v2.20.0 seed 1/7/42 sırasıyla 158056/157604/159920 üçgen ve 31090/30977/31556
  yaprak verdi. Seed 1 özetinde yalnız Node sürümü farklıydı. C++ paritesi açık.
  CrownForm, PineShootProfile ve kabuk bayrağı ortak. Spire ayrı davranış gerektirir
  ve açıkça reddedilir. Özel sürgünlü diğer türleri otomatik kaydetme.

## Okuma sırası
1. AGENTS.md ve AJAN_KOORDINASYON.md sonrasında bu not ve [son testler](NEXT_BUILD_CHECKS.md) içindeki VEG2b ve VEG1g.
2. [VEGETATION_STUDIO_ROADMAP.md](VEGETATION_STUDIO_ROADMAP.md) §1a–1b, §6a, §9–11 ve §13. Kullanıcı ana plana dönmek istiyor. Derleme beklerken bağımsız Studio düzenleme işlerini ilerlet. Önizleme, seçimden düzenleme ve GLB'siz sahne akışını koru. Spline, paint ve sculpt bağlantılarını ilgili fazda değerlendir.
3. [VEG_PORT_LEDGER.md](VEG_PORT_LEDGER.md) — oracle komutları, meşe referans sayıları, sapmalar.
4. Gerekirse [VEG0_SOURCE_AUDIT.md](VEG0_SOURCE_AUDIT.md) ve [AJAN_KOORDINASYON.md](AJAN_KOORDINASYON.md) §4 (Codex bölüşümü).

## VEG5b · Mesh ve Scene çalışma alanları

[ProcThreeTree](https://github.com/SamG-Coder/ProcThreeTree) v2.20.0 yerel
index.html ve kullanıcı ekran görüntüsündeki katalog, model ve denetçi düzeni
Studio'ya uyarlandı. Varsayılan Mesh görünümü orta alanda ortografik CPU
önizlemesi sunar. İki yan panel açık kalır. Scene görünümünde normal sahne korunur ve taslak için ayrı
görüntü üretilmez. Merkez dock bulunamadığında Focus view ile geçici büyük
görünüm açılır. Esc düzenlemeye döner.

Katalogdaki Grid ve List aynı taslağı değiştirir. Arama tür adına göre çalışır.
Kartlar model üretmez. vegetation.species içindeki growth_forms sözlüğüyle
tür adının yanında büyüme biçimi ve basit bir 2B simge gösterir. Quick edit
kalite, seed, yükseklik, taç genişliği ve yaprak yoğunluğunu aynı taslağa yazar.
Sürüklerken tek bir üretim işi çalışır. Bekleyen değişiklikler son reçetede
birleşir. Ara karelerde Pin A ve kesin sayaçlar kapalıdır. Editör RGB görüntüsü
640 × 640, dışa aktarılan veya IPC ile dönen JPEG 320 × 320 kalır.

Python örneği

```python
draft = rt.vegetation.draft(dict(action="open"))
scene = rt.vegetation.draft(dict(action="scene", revision=draft["revision"]))
mesh = rt.vegetation.draft(dict(action="mesh", revision=scene["revision"]))
```

IPC vegetation.draft aynı alanları alır. workspace değeri mesh veya scene olur.
Geçişte revision artar, aynı seçim tekrarlanırsa sabit kalır. Eski revision veya
meşgul taslak reddedilir. Geçiş undo geçmişini değiştirmez. vegetation.parameters
her alanda inspector olarak shape veya material döndürür. Arayüzde Reset section
yalnız ilgili sekmenin bölümünü sıfırlar. API'deki reset group tam reçete grubuna
uygulanmaya devam eder. Scene sekmesi dağıtım, Export sekmesi çıktı içindir.

## VEG4 · Ortak ağaç üreticisi ve çalışma alanı

Water → Vegetation Studio → Scatter. Sol panel tür, sahne ve kitaplık işlemlerini,
Plant Inspector düzenleme, dağıtım ve dışa aktarımı barındırır. VEG4b ile tür
listesinin altında katlanabilir Preview, Pin A ile yan yana karşılaştırma,
View... ile kamera ayarı ve Focus view ile geçici büyük görünüm kullanılır.
Alt editörün seçimi korunur. Dar ekranda denetçi sol sekmeye geçer. Menü ve IPC aynı taslağı açar.
Python örneği

```python
rt.vegetation.draft(dict(action="open"))
tree = rt.vegetation.build("English Oak", parameters={"seed": 1, "meshQuality": "scatter"}, save=False)
```

IPC üzerinden vegetation.draft için action=open kullan. vegetation.parameters
growth_form ve meshQuality seçeneklerini verir. vegetation.build sonucunda stats
içinde mesh_quality, wood_triangles ve leaf_triangles bulunur. Geçersiz seçim reddedilir.
reference varsayılandır ve eski reçetelerle uyum için JSON'a yazılmaz. game ve
scatter üretim sırasında kopyaya uygulanır. Yeniden düzenlemede azaltma birikmez.
Kalite elle seçilir. Kameraya göre otomatik LOD geçişi yoktur.

20 Aralık 22.54.20 Studio Release üzerinde seed 1 ile doğrulanan üçgen sayıları

| Tür | Reference | Game | Scatter |
|---|---:|---:|---:|
| English Oak | 215772 | 100640 | 51912 |
| Scots Pine | 144976 | 67324 | 36196 |
| Weeping Willow | 178860 | 84136 | 39150 |

Söğütte iri yapraklar yakından belirgin. Dokuz önizleme incelendi. Panelin görsel kabulü açık.
TreeProfiles.h doğrulanmış türleri, büyüme biçimini ve ortak üreticinin ayarlarını
tutar. Yeni aday için önce reçete ve referans verisini doğrula. Mevcut biçim
yetiyorsa profil ekle. Farklı büyüme davranışı için ortak C++ üreticisini genişlet.
Antigravity pilotu sürerken üç tür dışında katalog açılmadı.

## VEG3b · 20 Aralık 2026 canlı ölçüm ve içerik kararı

Studio x64 Release 22.28.16 üzerinde harici IPC ile katalog, A/B, taslak,
kaydet/yükle, grup sıfırlama, dağıtım, Undo/Redo, aynı seed ile 128 yerleşimin
RTP dönüşüm ve kaynak baytları ve yeniden açılış geçti. Yeniden açılan geçici
arazide biome.forest ve biome.grass ayrı ayrı, biome.rock hariç tutma ve
terrain.wetness ölçek maskesiyle 240'ar yerleşim verdi. Bu sayı maskelerin uzamsal
doğruluğunu kanıtlamaz. UI ölçekleri, RoadValley ve Player kabulü açık.
Bu oturumda kayıt kökü x64/Release/assets/vegetation/presets idi.

### Referans kataloğu

`node scripts/vegetation/group_catalog.mjs --json` türleri yerel referanstan okur.
1758 bitkinin 706'sı ağaç. Üç mevcut türün yaprak/kabuk eşleşmesinde 5 oak/furrowed,
21 pine/plate ve 3 lance/reticulate ek aday var. Kalan 674 ağacın farklı eşleşmesi
otomatik ret sebebi değildir. Ayrı yerel GLB envanterinde 17 model vardır.
[Antigravity pilotu](VEG_ANTIGRAVITY_PROMPTS.md) yalnızca analiz ve fixture işidir.

### Yakınlık deneyi

Her aday için `fixture.mjs --species "<tür>" --seed 1 --plain --out <geçici klasör>`
çıktısındaki recipe.json içinden species çıkarıldı. Geri kalan parametreler aynı
yaprak/kabuk çiftini kullanan mevcut türle vegetation.build ve save=false üzerinden
çalıştırıldı. Tümünde adjusted boştu. Bu deney yeni tür portu veya doğrulaması sayılmaz.
İlk iki sayı referans, son iki sayı mevcut C++ üreticisinden gelir.

| Tür | Ref. üçgen | Ref. yaprak | C++ üçgen | C++ yaprak |
|---|---:|---:|---:|---:|
| Aleppo Pine | 158056 | 31090 | 158056 | 31090 |
| Austrian Pine | 90592 | 8784 | 246440 | 44456 |
| Black Oak | 132884 | 20373 | 410960 | 83974 |
| Bog Pine | 92716 | 8558 | 156444 | 22723 |
| Canary Island Pine | 101080 | 10550 | 342944 | 66620 |
| Chinese Pine | 126468 | 19633 | 140834 | 22910 |
| Deodar Cedar | 232504 | 35054 | 335762 | 58695 |
| Himalayan Blue Pine | 100152 | 9286 | 295228 | 53834 |
| Humboldt Willow | 150004 | 24085 | 284796 | 50736 |
| Japanese Red Pine | 105664 | 15432 | 130236 | 21071 |
| Japanese White Pine | 154796 | 25243 | 143540 | 22429 |
| Jeffrey Pine | 104528 | 10964 | 341502 | 65838 |
| Korean Pine | 108016 | 11348 | 338896 | 64730 |
| Limber Pine | 115756 | 17435 | 104944 | 14732 |
| Loblolly Pine | 87216 | 8428 | 294010 | 56090 |
| Lodgepole Pine | 156988 | 19538 | 505944 | 101237 |
| Mexican Blue Pine | 81312 | 7479 | 117556 | 14965 |
| Mexican Weeping Pine | 105812 | 9105 | 236270 | 38160 |
| Mongolian Oak | 136004 | 21457 | 366402 | 74754 |
| Pin Oak | 114640 | 12108 | 467194 | 92047 |
| Red Pine | 80988 | 7727 | 229392 | 41763 |
| Shortleaf Pine | 101080 | 10550 | 300508 | 56551 |
| Slash Pine | 121380 | 17841 | 216696 | 39987 |
| Southern Red Oak | 126420 | 19285 | 396276 | 81245 |
| Sweet Chestnut | 151952 | 24404 | 338436 | 63041 |
| Swiss Stone Pine | 229436 | 38255 | 243972 | 41597 |
| Turkey Oak | 133012 | 20709 | 431912 | 89642 |
| Virginia Pine | 122008 | 18478 | 113988 | 16473 |
| White Willow | 112304 | 17460 | 281448 | 53112 |

Yalnız Aleppo Pine iki sayıda eşleşti. İzlemeli fixture ile 1, 7 ve 42 seed
değerlerinde üçgen, köşe, yaprak ve dal sayıları eşit çıktı. Kabuk ve yaprak
sınırlarının birleşimi ile Studio bounds_min/max arasında en büyük mutlak eksen
farkları sırasıyla 1,510650 m, 1,256669 m ve 2,018908 m. Scots Pine kontrolünde
seed 1 farkı altı ondalıkta sıfır. Referans pine.js tablosu Aleppo için 87 mm,
Scots için 52 mm kullanıyor. Sapmanın hangi kısmını açıkladığı araştırılacak.

## VEG2h · Reçete ve model üretimi

Plant Generator içindeki Recipe presets kartı yerel JSON kitaplığını yönetir.
Save new yeni bir dosya oluşturur. Refresh dışarıdan eklenen dosyaları bulur.
Load recipe yalnızca taslağı değiştirir. Edit selected hedefi korunur.
Önce Pin A ile eski görünümü sakla. Yükledikten sonra Apply changes ile sahneye aktar.
Undo taslağı geri alır. Kaydedilen dosya kalır.

**Antigravity için içerik işi** · Mevcut ağacın parametreleri yetiyorsa
`assets/vegetation/presets/plant-<ad>.json` üret. Ad 1–64 ASCII harf, rakam,
alt çizgi veya tire içerebilir. Üst sınır dosya başına 64 KiB. Örnek dosya biçimi

```json
{
  "version": 1,
  "generator": "3f0e5cf63ac037567bad71b8d886efa21f92c377",
  "species": "Scots Pine",
  "parameters": {"seed": 42, "height": 12}
}
```

`vegetation.presets` sürüm ve jeneratör kimliğini döndürür. İkisi de eşleşmeli.
`vegetation.parameters` ile türün geçerli alan, grup ve seçeneklerini oku.
Eksik alanlar tür varsayılanını kullanır. Sayılar motorun mevcut sınırlarına çekilir.
JSON dosyası yeni bir botanik tür kaydetmez. Kopyalanan taslak RTP içinde mevcut
kaynak sistemiyle yaşar. Player'ın dosyaya veya Python'a ihtiyacı yoktur.

```python
v = rt.vegetation
d = v.draft()
d = v.draft(dict(action="set", revision=d["revision"], species="Scots Pine",
                 parameters=dict(seed=42, height=12)))
v.save_preset("Pine_42", d["revision"])
d = v.draft(dict(action="reset", group="Quick edit", revision=d["revision"]))
d = v.load_preset("Pine_42", d["revision"])
```

IPC eşleri `vegetation.presets`, `vegetation.save_preset` ve `vegetation.load_preset`.
Son ikisi `preset` ve `revision` alır. Yanlış ad, biçim veya alan
`invalid_parameter`, meşgul ya da eski taslak `vegetation_failed` döndürür.
Python aynı hataları istisna olarak bildirir. Taslak açıkken düzenleme yap.
Seri denemelerde `vegetation.build` ve `save=false` kullan.

**Yeni büyüme biçimi** · Referans türlerini [port kaydı](VEG_PORT_LEDGER.md)
üzerinden doğrula. Üretilen inl dosyalarını elle değiştirme. Çim tutamı gibi farklı
topolojiler için paylaşılabilir C++ üretici ve ona ait şema gerekir. Her çeşit için
ayrı sınıf açma. Düz TriangleMesh/DNA çıktısını, sabit seed testini ve CPU yolunu koru.

## VEG3b · Dağıtım ve arayüz

VEG4 öncesinde Vegetation Studio (Plant Generator) aynı alt paneli açıyordu. Yerleşim kimliği
korundu. Geniş düzende tür, reçete ve kayıtlı bitkiler solda, önizleme ortada,
Edit / Distribute / Export sağda. Dar düzende Library reçete ve dışa aktarmayı içerir.

Distribute uygulanmış kaynağı kullanır. Grup seç veya New terrain group ile boş
grup oluştur. Mevcut scatter.create_group işlemi geçmişe kaydolmaz. Arazi grafiği
çalıştıktan sonra Refresh group ile alanları güncelle. Density olasılıksal kabul,
Exclude eşikte ret, Scale ölçek etkisidir. Boş dize maskeyi kapatır. FoliageLayerNode
bağlı grubun kurallarını okur. Grup seçmek yeni graf düğümü oluşturmaz.
Bind konumları tutar. Refill terrain elle boyananlar dahil tüm grubu yeniler.
Boş sonuç sahneyi değiştirmez. Bağlama ve doldurma ayrı Scene Undo işlemleridir.
Draft Undo reçeteyi etkiler. Geçmiş işlemlerinden sonra Refresh group kullan.

IPC yöntemi `vegetation.scatter`. Python aynı istek nesnesini kullanır.

```python
plant = rt.vegetation.scene_get()
scatter = rt.vegetation.scatter
target = dict(group="Forest", source_id=plant["source_id"])
info = scatter(dict(target, action="distribution"))
if "biome.forest" in info["fields"]:
    bound = scatter(dict(target, action="bind", expected=info["state"],
                         rules=dict(density_mask="biome.forest", slope_max=38,
                                    min_distance=2, target_count=500, seed=42)))
    # Grubun tüm yerleşimlerini değiştirmek istediğinde çalıştır.
    # filled = scatter(dict(target, action="refill", expected=bound["state"]))
```

Üç işlemde slot gönderme. Grup adı veya metin ID ve kaynak UUID gerekir.
expected son state nesnesinin tamamıdır. Eski durum, eksik kaynak, render kilidi
ve boş dolgu vegetation_failed döndürür. Geçersiz kural veya eksik alan
invalid_parameter verir. Hata sonrası tekrar oku. Bind aynı UUID'yi yeniden eklemez.
Mesh grubu için boyama ve doldurma mevcut Scatter panelindedir.

Arazide konum ve görünüm ayrı seed akışları kullanır. Aynı backend ve aynı
ayarlarla tekrar kontrol et. CPU ve GPU aday seçimlerinin eşitliği garanti edilmez.
Mevcut RTP kayıtları otomatik yeniden dağıtılmaz. Player hazırlanmış veriyi okur.

## Nerede kaldık
| İş | Durum |
|---|---|
| VEG0 denetim | Bitti |
| 1a Node oracle (`scripts/vegetation/`) | Bitti, deterministik |
| 1b PRNG/gürültü/eğri/renk/meşe tarifi | Bağımsız test **ALL PASSED** |
| 1c gövde + dal + yaka + kök + kapak + kararlı kimlik | Bağımsız test **ALL PASSED**, bit düzeyinde aynı |
| 1d yaprak, taç AO'su, kabuk ve yaprak dokusu | Bağımsız test **ALL PASSED**, dört senaryoda geometri, renk ve dokularda 0 fark |
| 1e GLB + sidecar + tarif + önizleme | Bağımsız test **ASSET PASSED** (GLB geri okundu) |
| 1f | Kullanıcı Studio IPC için **ALL PASSED** bildirdi. Smoke_Oak seed 7 dosya kontrolü **ASSET PASSED**. Python ve panelin canlı kabulü ayrı. |
| 1g | English Oak, Scots Pine ve Weeping Willow bağımsız C++ karşılaştırması VEG1g ALL PASSED. GLB testi temiz süreçte de üç türde geçti. Studio kataloğunda yalnız English Oak doğrulandı. |
| VEG2 ilk adım | Kullanıcı x64 Release derledi. Studio önizleme IPC testi ALL PASSED. Panel etkileşimi, gömülü Python ve bağımsız C++ testi henüz doğrulanmadı. |
| VEG2a | Kullanıcı derledi. Studio IPC, seçimden düzenleme, undo/redo, bağımsız kopya ve RTP yeniden açma geçti. Panel, Python ve Player kabulü açık. |
| VEG2b | Yeni Release ile gecikmesiz IPC geçti. RTP yeniden açıldıktan sonra iki grupta Fill dörder örnek üretti. Oak kopyasında ışık ayarı 3 korunarak 18 dokudan 6 etkin dokuya düşüldü. |
| VEG2c | Plant Generator ilk kartı seed, height, spread ve density alanlarını topluyor. Görünen ad veya tarif anahtarıyla arama ve tür varsayılanından farklı alanları süzme eklendi. Bunlar panel görünümü ayarlarıdır. Tarif ve sahne API'leri aynı. /Zs geçti, NEXT_BUILD_CHECKS içindeki canlı kabul açık. |
| VEG2d | ProcThreeTree 3f0e5cf editor/compare.js referansıyla Pin A, Replace A, Unpin A ve True scale eklendi. Canlı A/B IPC ve Python geçti. Panel kabulü açık. |
| VEG2e | Taslak geçmişinde 60 adım sınırı, undo, redo, reset ve revizyon denetimi canlı IPC ile geçti. Python undo geçti. Sürükleme ve panel etkileşimi açık. |
| VEG2f | Focus view ve Shuffle seed canlı IPC ve Python ile geçti. Odak Plant Generator içinde kalır. Önizleme hâlâ 320 × 320 CPU görüntüsüdür. Panelin görsel ve klavye/fare kabulü açık. |

**VEG2g** · English Oak, Scots Pine ve Weeping Willow kaynakta açık. Geniş düzende
soldaki tür listesini, dar düzende Species seçicisini kullan. Undo ve Redo hem türü
hem ayarları geri yükler. IPC `vegetation.draft` ve Python aynı alanları alır.

```python
d = rt.vegetation.draft()
d = rt.vegetation.draft(dict(action="set", revision=d["revision"],
                             species="Scots Pine", parameters=dict(seed=7)))
d = rt.vegetation.draft(dict(action="undo", revision=d["revision"]))
```

`species` yalnız `set` ile geçerlidir. Atlanırsa mevcut tür korunur. Tür varsayılanları
için `parameters={}` gönder. Tanımsız tür reddedilir ve geçmiş değişmez.

**VEG3a** · Scatter ve Foliage kaynak satırında Plant → Create variants seç.
Yalnız parametrik bağlı bitkiler desteklenir. Bir defalık işlem seçilen kaynağın
ağırlığını 2–4 kaynağa böler. Özgün kaynak bağlı kalır. Diğerleri sahneye nesne
eklemeden bağımsız düzenlenebilir RTP kaynakları olur. Her tekrar yeni kaynak
ekler. Başka bir ayar denemeden önce Undo kullan. Büyük ağaçlarda üretim sırasında
arayüz bekleyebilir. Bu sürüm örnek başına ayrı renk tamponu kullanmaz.

IPC `vegetation.scatter` ve Python aynı işlemi çağırır.

```python
slot = dict(group="Forest", slot=0)
s = rt.vegetation.scatter(slot)
r = rt.vegetation.scatter(dict(**slot, action="variants", source_id=s["source_id"],
    revision=s["revision"], count=3, amount=0.65, shape=1.0, color=1.0))
print(r["changed"], r["variants"])
```

Örnekteki sayılar varsayılanlardır. `amount`, `shape` ve `color` 0–1 aralığındadır.
Miktar sıfırken veya iki etki de kapalıyken grup değişmez. Biçim boy, gövde yarıçapı,
taç yayılımı ve eğimi değiştirir. Renk yaprak, uç ve kabuk renklerini değiştirir.
Varyant seçiminde yalnız grup seed'i ve yerleşim konumu kullanılır. Kaynak
tarifinin seed'i değişmez. `links[].instances` grup toplamıdır, `slot_instances`
ilgili kaynağın sayısıdır. Her varyantın kaynak kimliği, yuvası, ağırlığı, örnek
ve üçgen sayısı döner. Eksik kimlik, yanlış tip ve sınır dışı ayarda IPC
`invalid_parameter`, eski revizyonda `vegetation_failed` döner. Python istisna verir.

**Sıradaki adım** [üç tür ve ortak varyant canlı kontrolleri](NEXT_BUILD_CHECKS.md).
Otomatik bitkilendirme yol haritasının §9d bölümünde planlandı.

**Taslak** · Plant Generator ilk açılışta taslağı başlatır. IPC `vegetation.draft`
ile Python `rt.vegetation.draft` aynı taslağı kullanır. Sahneye uygulama ayrı kalır.

```python
d = rt.vegetation.draft()
p = dict(d["parameters"], seed=7)
d = rt.vegetation.draft(dict(action="set", revision=d["revision"], parameters=p))
if d["undo_count"]:
    d = rt.vegetation.draft(dict(action="undo", revision=d["revision"]))
```

`get` varsayılandır. `set` bütün geçersiz kılmaları değiştirir. `reset` tür varsayılanlarına
döner. `undo` ve `redo` yalnız taslak değerlerini taşır. Her yazma işlemi son taslak
revizyonunu ister. Bu revizyon sahne revizyonundan bağımsızdır. Alan hatası IPC'de
`invalid_parameter`, eski revizyon, meşgul taslak veya boş geçmiş `vegetation_failed` verir.
Python'da hata istisnadır. Yeni tarif açma ve başarılı sahne uygulaması geçmişi sıfırlar.
A referansı, kamera, filtre, ad ve konum geçmişe girmez. Panel kapanınca taslak bellekte kalır.

**Odak ve varyasyon** · `focus` kütüphane ile ayarları gizler. `restore` panelleri geri
getirir. İkisi de yalnız görünüm değişince revizyonu artırır. `focused` güncel düzeni
bildirir. `shuffle` mevcut seed dışındaki 0–999999 değerlerinden birini seçer. Sonuç tür
varsayılanıysa `parameters` içinde seed bulunmaz. Etkin varsayılanı `vegetation.parameters`
ile oku. Tek adımda geri alınır. A sabit kalır. Sahneye ve kütüphaneye yazılmaz.

```python
d = rt.vegetation.draft()
for action in ("focus", "shuffle", "undo", "restore"):
    d = rt.vegetation.draft(dict(action=action, revision=d["revision"]))
    print(d["focused"], d["parameters"])
```

**A/B önizleme** · IPC `vegetation.build` ve Python aynı parametreleri alır.

```python
oak = "English Oak"
a = dict(species=oak, parameters=dict(seed=7))
view = dict(yaw=32, zoom=1, reference=a, true_scale=True)
b = rt.vegetation.build(oak, parameters=dict(seed=42), save=False, preview=view)
print(b["reference"]["stats"], b["stats"])
```

B ana sonuçtur. A, `reference` altında aynı `recipe`, `jpeg_hex`, `stats` ve `preview_ms`
alanlarını taşır. Varsayılan kadraj her ağacı ayrı sığdırır. `true_scale` yalnız referansla
kullanılır ve iki görüntüye aynı piksel/metre oranını uygular. Her ağaç kendi merkezine
hizalanır. Hatalı başvuru IPC'de `invalid_parameter` ve `preview.reference` ile başlayan
alan yolu, Python'da istisna verir. Panelde A geçicidir. Kamera değişince ilk CPU üretim
süresi korunur, View yeni raster süresidir. GPU karşılaştırması ve aktarım ölçümü açık.

**Grup API'si.** Mevcut IPC `scatter.add_source` veya Python `rt.scatter.add_source("Forest", "Oak")` ile bağla. IPC `vegetation.scatter` veya Python `s = rt.vegetation.scatter(dict(group="Forest", slot=0))` ile oku. Slot sıfırdan başlar. Grup adı veya metin biçiminde ID ver. Dönen `object` değeri `plant:<uuid>` biçimindedir ve doğrudan scene_apply ile kullanılabilir. `links` bağlı grup ve yuvaları gösterir. `rt.vegetation.scatter(dict(group="Forest", slot=0, action="detach", source_id=s["source_id"]))` yerleşimi değiştirmeden bağımsız kopya üretir. `action="refresh"` aynı kaynağı kullanan grupları yeniler. Eski kaynak kimliği reddedilir. Kullanımdaki son sahne nesnesi silinirse düzenleme grup üzerinden sürer.

**Sahne API'si.** IPC `vegetation.scene_apply` parametrelerini Python'da `rt.vegetation.scene_apply(dict(species="English Oak", parameters=dict(seed=42), position=[2,0,-3]))` olarak ver. `vegetation.scene_get` ve `rt.vegetation.scene_get()` birincil seçimi veya `object` adıyla ağacı okur. Düzenlerken çağrıya sadece `object, source_id, revision, species, parameters` gönder. Parameters tüm geçersiz kılmaları değiştirir. Atlanan alanlar tür varsayılanına döner. Geçersiz istek invalid_parameter, kayıp nesne veya eski revizyon vegetation_failed verir. Python hatayı istisna olarak bildirir. Kayıtlı GLB içe aktarma ayrı çalışır.

## Uygulama yüzeyi
- Çekirdek: `Api/RtApiVegetation.h`. Panel (`UI/VegetationUI`), IPC ve Python aynı fonksiyonları çağırır; panel yalnız kaydedilmemiş taslağı tutar.
- Üretim çağıran iş parçacığında koşar; yalnız kütüphane yenileme ve sahneye ekleme ana iş parçacığındadır. `batch` içinde pencereyi bekletir.
- Çıktı `assets/vegetation/trees/Generated/` (git dışı): `.glb`, `.asset.json`, `.recipe.json`, `.jpg`. `.recipe.json`'u olmayan dosyanın üzerine yazılmaz.
- GLB'yi `VegetationAsset.cpp` doğrudan yazar. Sahne dışa aktarıcısından geçmediği için `export_scatter` gerekmedi.

## Testler
`scripts/vegetation/run_{primitives,wood,foliage,asset}_test.ps1` (Studio'yu derlemez).

## Bölüşüm
- Codex çekirdek, Studio, API, Scatter, Terrain ve Biome işlerini birlikte yürütür.
- [Antigravity görevleri](VEG_ANTIGRAVITY_PROMPTS.md) içerik ve izole üretici modülleriyle sınırlıdır.
- [Yol haritası §6a](VEGETATION_STUDIO_ROADMAP.md) kapsamındaki GLB'siz sahne düğümü, RTP ve bağlı scatter yenilemesi kaynakta mevcut. GLB isteğe bağlıdır. Kabul durumu yukarıdaki tabloda.

## Dikkat
- Hiçbir şey commit edilmedi.
- `RayTrophiStudio/assets/vegetation/trees/` yalnız yerel: git'e ekleme, silme.
- Köşe rengi (taç AO'su, renk çeşitliliği) dosyada var, renderer henüz çizmiyor (Codex, VEG3).
- Smoke_Oak sahneye ekleme ve materyal kontrollerinden geçti. Görsel kabul ve kaydet/aç bekliyor.
- Kök `LICENSE.txt` içindeki `[year] [fullname]` dağıtımdan önce doldurulmalı.

## Ajan-öncelikli sözleşme
Yol haritası §1b'de (2026-12-20). Kararlı dal kimliği 1c'de bitti (`LimbInfo::id`); 1f brief'ine tür/parametre keşfi, alan yollu hata ve üretim istatistikleri.
