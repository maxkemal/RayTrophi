# Vegetation port defteri (ProcThreeTree → C++)

> **Durum:** CANLI — upstream dosya, yerel karşılık ve sapma kaydı.

### 20 Aralık 2026 · Üç türün keşfi ve taslak geçmişi

VEG1g paritesinin ardından Recipe.cpp içindeki doğrulanmış tür listesine Scots Pine
ve Weeping Willow eklendi. English Oak ilk sırada. ProcThreeTree editor/library.js
tür seçimi geniş Studio panelinde sol listeye, dar panelde açılır seçiciye uyarlandı.
vegetation_asset_test.cpp katalog, varsayılan tarifler ve türler arası undo/redo
kontrollerini geçti. Seed 1 ile üç GLB geri okundu. Üçünde de alfa eşiği farkı %0.
Yeni Studio derlemesinde panel, IPC, Python ve scatter kabulü açık.

### 20 Aralık 2026 · Studio üretimi Smoke Oak

Kullanıcı `Test-VegetationBuild.ps1` için ALL PASSED bildirdi. Codex, x64 Release kütüphanesindeki Smoke_Oak çıktısını yeniden üretmeden, aynı tür ve seed 7 için `fixture.mjs` ile üretilen referansa karşı `check_asset.py` çalıştırdı. Sonuç ASSET PASSED. 215.508 üçgen, iki malzeme, asset-origin pivot. Kabuk ve yaprak indeksleri, konumları, normalleri, UV, COLOR_0, dokular, tarif ve küçük resim kontrolleri geçti. Referans 0,43 ve GLB MASK 0,5 eşiklerinin farklı sınıflandırdığı yaprak pikseli %0. Bu kontrol ekranda COLOR_0 çizimini doğrulamaz.

Ek kontrollerde `primitives.mjs`, `recipe_table.mjs "English Oak"`, `check_vegetation_bands.py`, `check_scatter_library.py`, `check_rayfusion_shadow_alpha.py` ve güncel opaklık seçimine uyarlanan `check_rayfusion_multilight_shadow_contracts.py` geçti. Panel, sahnede yakın/uzak görünüm, scatter teması ve saydam GLB dışa aktarımı ayrı canlı kontrollerdir.

Upstream: ProcThreeTree `3f0e5cf63ac037567bad71b8d886efa21f92c377` (v2.20.0, MIT), three.js 0.187.0 (MIT).
Lisans metinleri `RayTrophiStudio/assets/licenses/`. Port edilen her dosyanın başında kaynak yol ve SHA bulunur.

## 1g · Üç türün Node referansı

**C++ durumu** · Her iki türün dengeli ayrıntı düzeyindeki üretim yolları eklendi. Üç tarif de aynı tablodan üretiliyor. Dağıtılan türler `Recipe.cpp::speciesNames` ile sınırlı. Kaynak ve test sözdizimi geçti. C++ ile Node çıktıları henüz karşılaştırılmadı.

| Upstream | C++ karşılığı | Kontrol |
|---|---|---|
| grow.js, height.js, plants/broadleaves.js | PttGrow.cpp, PttWood.cpp | Çift sürgün, sarkma, gövde incelmesi, terminal yarıçapı ve dal izi |
| bark.js, bark-patterns.js | PttBark.cpp, PttBark.h | plate ve reticulate kırık ağı ve yüzey örneklemesi |
| shoot-layout.js, grow.js, foliage.js | PttLeaves.cpp | İğne kartı yönelimi, kıvrımı, renkleri ve almaşık söğüt yaprakları |
| pine.js, conifer.js, maps.js, leaf-design.js | PttMaps.cpp | Scots Pine çift iğneleri, sürgün ve tomurcuk derinliği, söğüt kenarı ve damarları |

Çam atlası Scots Pine profiline özgüdür. Diğer kozalaklı türleri, dal kartlarını ve yakın çekim modunu kapsamaz. Üç türde GLB geri okuma, geometri ve dokular için `run_species_tests.ps1` kullanılır.

`python -B scripts/vegetation/check_species.py` yerel upstream ile çalışır. Node 24.24.0 üzerinde üç türün 97 alanı mevcut C++ alan tablosuyla eşleşti. İki izli koşunun tarifleri, dal izleri ve tampon özetleri eşleşti. İzlemesiz koşunun geometri ve doku tamponları da aynı çıktı. Mevcut meşe referansı değişmedi. Bunlar C++ çam ve söğüt sonuçları değildir.

| Seed 1 | Dal | Yaprak | Kabuk üçgeni | Yaprak üçgeni |
|---|---:|---:|---:|---:|
| English Oak | 1711 | 38131 | 63248 | 152524 |
| Scots Pine | 1435 | 20620 | 62496 | 82480 |
| Weeping Willow | 941 | 27195 | 70080 | 108780 |

Tarif ve SHA-256 özetleri `tests/vegetation_fixtures/{oak,pine,willow}_seed1.*.json` altında. Dosya bazında V8 raporları git dışındaki `local/*.coverage.json` altında yenilenir. Çamda meşeye ek olarak `src/branchlet.js`, `conifer.js`, `pine.js`, `shoot-layout.js` çalıştı. Önce gövde ve sürgünlerin RNG tüketimini ve 1200 terminal dalı karşılaştır. Söğütte ek dosya yok, ortak dosyalardaki farklı koşullar ayrıca taşınmalı. Yalnız eksik referansı kaydetmek için `--record-missing` kullanılır.

## Referans düzeneği (VEG1 · 1a)

```powershell
python scripts/vegetation/fetch_upstream.py
```

```powershell
& "C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Microsoft\VisualStudio\NodeJs\node.exe" scripts/vegetation/fixture.mjs --species "English Oak" --seed 1 --name oak_seed1
```

- Tam döküm (tamponlar `.bin`, dal izi `trace.json`) `tests/vegetation_fixtures/local/<ad>/`; git'e girmez.
- `--set alan=değer` tarif alanı ezer (yinelenebilir), `--wood` yaprak ve dokuyu atlar.
- Repoya `oak_seed1.summary.json` (sayılar, sha256, akış başına RNG çekilişi) ve `oak_seed1.recipe.json` girer.
- `--plain` enstrümansız koşudur; tamponlar birebir aynı çıkmalıdır.
- Coverage: `NODE_V8_COVERAGE=<dizin>` ile `--plain` koş, sonra `python scripts/vegetation/coverage_report.py <dizin> tests/vegetation_fixtures/local/upstream/ptt`.

## Meşe referansı (seed 1, 2026-12-20, Node 24.22.1)

Kabuk 45.577 köşe / 63.248 üçgen (indeks `Uint16`), yaprak 228.786 köşe / 152.524 üçgen, 38.131 yaprak, 1.711 dal.
RNG akışları (seed → çekiliş): 1 → 26.801 · 894 → 309.584 · 14 → 65.536 (gürültü tablosu) · 1327217884 → 54 · 572199062 → 3.

## Meşe için çalışan kod

Çağrılan fonksiyonların içinde çalışan satır / dosyanın kod satırı. İçe aktarmada değerlendirilen veri tabloları sayılmaz.
Listede 8 satırdan az çalışan 48 dosya daha var (toplam 90 satır; çoğu tür kataloğu).

| Upstream | Çalışan / toplam | Yerel karşılık | Durum |
|---|---|---|---|
| `src/grow.js` | 1265 / 2757 | `Vegetation/PttGrow.{h,cpp}` (büyüme), `PttWood.cpp` (mesh) | meşe bitti, test geçti (`PttLeaves.cpp` yaprak ve taç AO'su) |
| `src/maps.js` | 293 / 997 | `Vegetation/PttMaps.cpp` | meşe dokuları bitti, test geçti |
| `src/bark.js` | 253 / 394 | `Vegetation/PttBark.{h,cpp}` | meşe bitti, test geçti (`paintBark` → `PttMaps.cpp`) |
| `src/catalog.js` | 151 / 1149 | — | başlanmadı |
| `src/surface-roots.js` | 147 / 178 | `Vegetation/PttWood.cpp` | bitti (kök çatalları dahil) |
| `src/junction.js` | 134 / 135 | `Vegetation/PttWood.cpp` | bitti |
| `src/shader/presets.js` | 112 / 294 | — | başlanmadı |
| `src/plants/countries/recipe.js` | 94 / 96 | — | başlanmadı |
| `src/nature/collections.js` | 92 / 92 | — | başlanmadı |
| `src/rules.js` | 86 / 2475 | `Vegetation/Recipe.{h,cpp}` + üretilen `PttRecipeFields.inl`, `PttRecipePresets.inl` | `rules()` yazıldı, yalnız meşe; test geçti |
| `src/rocks/catalog.js` | 80 / 148 | — | başlanmadı |
| `src/nature/catalog.js` | 78 / 372 | — | başlanmadı |
| `src/foliage-mips.js` | 76 / 97 | — | başlanmadı |
| `src/plants/catalog.js` | 70 / 366 | — | başlanmadı |
| `src/bark-patterns.js` | 66 / 522 | `Vegetation/PttBark.cpp` | yalnız `furrowed` |
| `src/plants/countries/index.js` | 57 / 114 | — | başlanmadı |
| `src/leaf-design.js` | 42 / 244 | — | başlanmadı |
| `src/plants/arboretum.js` | 38 / 280 | — | başlanmadı |
| `src/foliage.js` | 36 / 595 | — | başlanmadı |
| `src/plants/bushes.js` | 36 / 84 | — | başlanmadı |
| `src/plants/finishes.js` | 33 / 259 | — | başlanmadı |
| `src/plants/regions.js` | 33 / 141 | — | başlanmadı |
| `src/leaf-transforms.js` | 31 / 123 | — | başlanmadı |
| `src/noise.js` | 22 / 61 | `Vegetation/PttNoise.{h,cpp}` | bitti, test geçti |
| `src/growth.js` | 21 / 172 | — | başlanmadı |
| `src/conditions.js` | 20 / 169 | — | başlanmadı |
| `src/plants/gum-bark.js` | 19 / 92 | — | başlanmadı |
| `src/shader/schema.js` | 19 / 366 | — | başlanmadı |
| `src/plants/countries.js` | 14 / 94 | — | başlanmadı |
| `src/plants/evergreen-bark.js` | 14 / 154 | — | başlanmadı |
| `src/peeling.js` | 12 / 71 | — | başlanmadı |
| `src/plants/australian-trees.js` | 12 / 532 | — | başlanmadı |
| `src/plants/broadleaves.js` | 12 / 598 | — | başlanmadı |
| `src/plants/crops.js` | 12 / 431 | — | başlanmadı |
| `src/plants/ferns.js` | 12 / 37 | — | başlanmadı |
| `src/autumn.js` | 11 / 51 | — | başlanmadı |
| `src/plants/profiles.js` | 11 / 11 | — | başlanmadı |
| `src/plants/evergreens.js` | 10 / 360 | — | başlanmadı |
| `src/designer.js` | 9 / 249 | sınır, seçenek ve varsayılanlar `recipe_table.mjs` ile üretiliyor | test geçti; geri kalanı başlanmadı |
| `src/plants/fronds.js` | 9 / 68 | — | başlanmadı |
| `src/height.js` | 8 / 14 | `Vegetation/PttGrow.cpp` | ağaç kolu bitti (palmiye ve çalı yok) |
| `src/random.js` | 8 / 8 | `Vegetation/PttRandom.h` | bitti, test geçti |

three.js 0.187.0 parçaları (test geçti): `Vector3`, `Quaternion.setFromAxisAngle`, `MathUtils` → `Vegetation/PttMath.h` ·
`Color`, `ColorManagement` (sRGB ↔ doğrusal) → `PttColor.h` · `CatmullRomCurve3.getPoints` (açık, centripetal) → `PttCurve.{h,cpp}`.
Üretici çıktı sözleşmesi: `Vegetation/VegetationBuild.h`. `build()` meşeyi yaprak ve dokularıyla üretir; port edilmemiş özellik `unportedFeature` ile alan adını veren hata döndürür.

## İlkel ve tarif referansı (VEG1 · 1b)

```powershell
& "C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Microsoft\VisualStudio\NodeJs\node.exe" scripts/vegetation/primitives.mjs
```

```powershell
node scripts/vegetation/recipe_table.mjs
```

C++ testi (yalnız testi derler, Studio'yu derlemez):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/vegetation/run_primitives_test.ps1
```

- Birebir istenenler: PRNG, gürültü (`noise`, `cells`), `normalize`, `hypot`, `Math.round` ve `Uint8*` dönüşümleri, tarif JSON metni.
- Toleranslı: Catmull-Rom 1e-12, renk ve döndürme 1e-14 (mutlak); `sin/cos/exp/atan2/asin/acos/pow` 4 epsilon (bağıl).
- V8 ile Windows C çalışma zamanı farkı (2026-12-20, 1.900 örnek, **Python üzerinden ölçüldü**, C++ ile değil): `pow` birebir, diğerleri en çok 1 ulp (`exp` %9, `atan2` %20, `sin`/`cos` %2 örnekte). `std::hypot` 2 ulp'a kadar ayrışıyor; V8 algoritmasının portu 300 örnekte birebir.
- Meşenin kullandığı en büyük gürültü ızgarası 237 × 237 (seed 1). Sınır 256.

## Meşe odunu (VEG1 · 1c)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/vegetation/run_wood_test.ps1
```

Eksik referans dökümlerini kendisi üretir (`-Refresh` hepsini yeniler). Studio'yu derlemez.

**Sonuç (2026-12-20): ALL PASSED.** Beş senaryoda indeks, konum, normal, UV, AO öncesi renk, `joint` ve `youngSkin`
**bit düzeyinde aynı**. Akış başına ve dal başına RNG çekilişi, dal yarıçapı, ebeveyn ve bağlanma yeri de tutuyor.

| Senaryo | Ek olarak çalıştırdığı kod | Köşe | Büyüme + mesh |
|---|---|---|---|
| `oak_seed1`, `oak_wood_seed99` | Varsayılan meşe | 45.577 | 1,4 + 10,6 ms |
| `oak_wood_tall` (17 m) | Boy tomurcukları, uç kapağı, kök çatalı, `trunkNoise`, yarım `trunkSmooth`, `curveRes`, `ringRes`, `barkTransition`, 32 bit indeks | 72.762 | 1,4 + 15,1 ms |
| `oak_wood_closeup` (4 m) | `closeup`, `trunkSmooth=0`, dar taç, yarasız kabuk, `grainLean`, `grooveScale` | 35.805 | 0,7 + 8,6 ms |
| `oak_wood_sparse` (60 m) | 4 dal × 1 çatal, kalın uç, en yüksek `trunkNoise` ve `scars` | 8.544 | 0,1 + 2,9 ms |

- Duyarlılık: yaka sabitini 0,57 → 0,570001 yapmak 2.957 değeri, iki çekilişin yerini değiştirmek 1.161 denetimi bozdu.
- **İki aşama.** `growTree()` bütün büyüme çekilişlerini yapar ve düz topoloji döndürür; `meshWood()` büyüme akışına dokunmaz
  (yalnız yüzey köklerinin ve gürültünün kendi akışları var).
- **Kararlı dal kimliği** üretim yoludur: `t` gövde, `r` kök, `b` dal, `f` çatal, `s` sürgün, `x` uzun ağacın ek sürgünü
  (`t/b3/f2/s5`). Yapısı gereği tekildir, seed'den bağımsızdır; dal eklenince mevcut kimlikler kalır. RNG'ye dokunmaz.
- `ShootSite` (küme merkezi, ışık, yaprak akışı seed'i) 1d içindir; yaprak testiyle (1d) dolaylı sınanır.
- Renk karşılaştırması taç AO'sundan **önceki** tampondur (`bark.tintBeforeShade.bin`). 1d'de sıra: AO, sonra kapak köşelerinin
  (`capVertices`, son köşeler) öz odun karışımı.

## Yaprak, doku ve varlık (VEG1 · 1d, 1e)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/vegetation/run_foliage_test.ps1
```

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/vegetation/run_asset_test.ps1
```

2026-12-20: dört senaryoda geometri, köşe rengi ve bütün dokularda 0 fark; tam üretim 26–461 ms. Varlık: 215.772 üçgen,
18,3 MB, yazma 99 ms; GLB geri okunduğunda upstream tamponlarıyla aynı.

## Sapmalar

| Yer | Upstream | C++ | Neden |
|---|---|---|---|
| Tarif: bilinmeyen ya da port edilmemiş tür | Sessizce English Oak | Hata | Yanlış ağaç üretimi görünmez |
| Tarif: `species` verilmemiş | English Oak | Hata | Aynı |
| Tarif: türde bulunmayan ya da yanlış yazılmış alan | Yok sayılır | Hata | Yazım hatası görünür olur |
| Tarif: `leafSource` / `barkSource` başka tür | Desteklenir | Hata | O türün ön ayarı port edilince açılacak |
| Tarif: `rootSite`, `branchSketch`, `shader`, `paint`, `epiphytes`, `deadStubs`, `growth`, `phenology` | Desteklenir | `null` (ve `false`) dışında hata | Port edilmedi |
| Odun: `habit`, `barkType`, `shape`, `organ` (`none` hariç), `branchCards` varsayılan dışı | Desteklenir | Hata (`alan: not ported yet`) | Port edilmedi |
| Gürültü: ızgara 1..256 dışı | Tablo satırları karışır | `NaN` | Kullanılmıyor, hata gürültülü olsun |
