# Fauna S1 ve S2

Studio Python ve IPC aynı üç işlemi kullanır. Dış Python istemcisinde örnek akış

```python
from rt_ipc import RtIpc
from fauna_author_test import fixtures

call = RtIpc().call
recipe = fixtures()["bear"]
item = call("fauna.author.add_editable", recipe=recipe)
print(item["object"], item["material_id"])
# Bu nesnede mevcut sculpt ve paint araçlarıyla çalış.
saved = call("fauna.author.capture_edits", object=item["object"])
new = call("fauna.author.apply_edits", recipe=recipe, edits=saved["edits"])
print(saved["max_error_mm"], new["object"], new["warnings"])
```

İlk nesne yerinde kalır. Yeni nesneyi istemiyorsan uygulama çağrısını atla.
Nesne bağı açık Studio oturumunda geçerlidir. Yeniden adlandırma, topoloji, malzeme bölme ve UV değişikliği
öncesinde yakala. Ölçüm bind konumlarında yapılır.

## F4 proje kaydı ve sürü

Yeni tür kimliğini düzenlenebilir nesneyi oluşturmadan önce seç. Kimlik
prosedürel varyasyonu etkiler. Örnekteki ilk çağrıdan önce
`recipe["id"] = "animal.bear_painted"` ayarla. Yakalamadan sonra çalıştır.

```python
result = call("fauna.author.save", base="animal.bear", recipe=saved["recipe"],
              name="Boyalı ayı", edits=saved["edits"])
print(result.get("warnings", []))
```

Projeyi normal yoldan kaydet. `fauna.catalog.animals` altında yeni türün
`definition.model` alanı recipe ve edits belgelerini birlikte taşır. save
mevcut türün üzerine yazmaz. edits atlanırsa düz tarif davranışı korunur.
Sahne nesnesindeki sonraki fırça darbeleri kataloğa otomatik geçmez.

Studio, temel renk katmanlarını birleştirip en çok 2048 × 2048 boyutunda
PNG olarak edits.albedo_png içine ekler. Tam katmanlar ayrıca saklanır.
Bu nedenle boyalı türler proje dosyasını büyütebilir. Player açılışında
tür ilk pişirildiğinde üç LOD'a sculpt farkı ve temel renk uygulanır.
Diğer boya kanalları düzenleme belgesinde kalır. Düzen değişirse uyarıları
incele. Eski dört ayaklı atlasının boş dördüncü bölümü kartlara ayrılır.

Önizleme ve pişirme, hızlı ve tam kalite için son geometriyi ayrı ayrı tutar.
Yalnız renk veya desen değişirse altı ailede de mevcut ağ, kemikler ve klipler
yeniden kullanılır. İlk üretim veya başka bir geometriye geçiş tam üretim yapar.

## F3 yele ve kuyruk

Dört ayaklılarda `params.mane` ve `params.plume` bağımsız çalışır. İkisi de
sıfırken kart üretilmez. Kuyruk gövdesinin asgari yarıçapı korunur. Kartların
bağları boyun ve kuyruk kemiklerinden gelir. GLB çift taraflı MASK kullanır.
Sürü çizimi mevcut alfa kapsamı yolunu kullanır. Yeni shader gerekmez.

## F4 ve F3 kabulü

1. x64 Release Studio ve Player derlemesinden sonra depo kökünde
   `scripts\test\build_fauna_author_layers.bat` çalıştır. Yele testi üç LOD
   bütçesini, saydamlığı, ağırlıkları, alanları ve deterministik çıktıyı ölçer.
   Pişirme testi renk değişimini tam üretimle karşılaştırır, katalog JSON'unu
   geri okur, üç LOD'u pişirir ve bozuk PNG'nin reddini denetler.
2. Geçici bir proje kopyasında örneği çalıştır. Türü sürüde etkinleştirip
   kaydet. Projeyi Studio ve Player'da yeniden aç. Üç mesafede izleri, boyayı,
   kartların gölgelerini ve boyun ile kuyruk hareketini kontrol et.

## Veri ve sınırlar

- Tek GLB primitive, tek malzeme ve kenar dolgulu renk atlası kullanılır.
  Pürüzlülük ilk malzemeden gelir. Atlas en fazla 2048 kare pikseldir.
- Sürüm 1 adresi malzeme ve kemik rolünden gelen bölge adı ile UV'dir.
  Örnek satırı u, v, üç normal bileşeni ve üç işaretli 16 bit TBN farkı taşır.
  Bölge ölçeği metre cinsindendir. Aynı UV'de yön de belirsizse ve hata
  0,5 mm'yi geçerse yakalama başarısız olur. En fazla 100.000 örnek kabul edilir.
- Düzen imzası gövde planı, atlas boyutu, sıralı malzemeler ve düzen sürümüdür.
  UV paketleme kuralı değişirse düzen sürümünü artır. Aynı düzende eksik bölge
  adıyla saklanır. Farklı düzende eski belge retained içinde korunur ve uyumlu
  düzene dönüldüğünde tekrar seçilir.
- Katmanlar PaintLayerStack metadata ve onaltılık PNG dizisi kullanır.
  En fazla 256 katman, 8192 kare kenar, toplam 128 Mi piksel ve 64 MiB PNG.
  IPC ileti boyutu ayrıca sınırlayabilir.
- fauna.author.export çağrısına recipe, edits, yeni bir .glb path ve level
  (0, 1 veya 2) ver. Her kademeye aynı harita uygulanır ve normaller yenilenir.
  GLB çıktısı birleşik temel rengi içerir. Diğer boya kanalları ve ayrı katmanlar
  düzenleme belgesinde kalır. Oyuna aktarım mevcut GLB yolunu kullanır.

## x64 Release kabulü

1. Studio ve Player artımlı derlemesini yap. Developer Command Prompt içinde
   depo kökünden bağımsız testi çalıştır.

```bat
cl /nologo /EHsc /std:c++20 /O2 /DNOMINMAX /IRayTrophiStudio\source\include tests\fauna_edit_layer_test.cpp RayTrophiStudio\source\src\Fauna\Authoring\CreatureEditLayer.cpp /Fo%TEMP%\ /Fe%TEMP%\rt_codex_fauna_edit.exe
%TEMP%\rt_codex_fauna_edit.exe
```

2. Geçici bir Studio sahnesinde örneğin ilk nesnesini oluştur. Tek mesh, UV,
   iskelet ve poz hareketini denetle. Yüzeyi şekillendir, iki katman boya.
3. Harici terminalde `python -B scripts/test/fauna_edit_layer_test.py "nesne_adı"`
   çalıştır. İki yeni nesne ekler. En büyük sapma, PNG ve katman eşitliği,
   eksik bölge uyarısı ve yeniden yakalama denetlenir.
4. Üç GLB çıktısında izi ve renk yönünü incele. Değişen tarifte uyarıları
   ve ilk nesnenin değişmediğini kontrol et.
