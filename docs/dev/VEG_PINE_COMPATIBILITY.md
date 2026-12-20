# Halep Çamı (`Aleppo Pine`) ve `pine/plate` Uyumluluk Analizi

> **Durum:** Pilot analiz raporu (2026-12-20).
> **Referans SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kapsam:** Yalnız çevrimdışı analiz ve geçici fixture karşılaştırması. Katalog kaydı, yeni reçete, C++ kodu, asset veya `.inl` değişikliği yapılmadı. Windows derlemesi ve Studio çalıştırılmadı.
> **Tekrar üretme betiği:** [compare_pine_profiles.mjs](../../scripts/vegetation/compare_pine_profiles.mjs)

---

## 1. Yönetici Özeti

1. `node scripts/vegetation/group_catalog.mjs --json` çıktısındaki **21** `pine/plate` adayının tamamı üst kaynak kod yollarına göre **7 alt gruba** ayrıldı (Scots Pine kontrol/ankor türüdür).
2. **`VEG_HANDOFF.md` içindeki Halep çamı anomalisinin kök nedeni kanıtlandı:**
   - **Sayıların (dal, yaprak, üçgen, köşe) neden aynı kaldığı:** Halep çamında `spire: false`, `tiers` yok, `tuft: 2`, `pairs: 8`, `tipSpray: false` ve `scale = 2.2650` (`15 × 0.29 × 0.151 / 0.29 == 15 × 0.22 × 0.151 / 0.22`) değerleri Scots Pine ile tesadüfen aynıdır; `grow.js` içinde Halep'e özgü dal sayısı değiştiren özel bir `if` kolu yoktur.
   - **Sınırların neden farklı çıktığı (ilk farklılaşma kanıtı):**
     - **1. ve en büyük farklılaşma — Gövde / Odun (`woodlandCrowns`):** `src/plants/regions.js:94` Halep çamı için `crownForm` tanımlar (`stem: 0.77`, `forkStart: 0.74`, `arch: -0.16`, `forkLift: 0.78`, `widths: [0.86, 0.74, 1, 0.76, 0.35]`). Varsayılan `stem` değeri `0.97`'dir (`grow.js:807`). Bu fark daha **vertex 0** (`y = 0`) anında gövde teğet/eğim çerçevesini değiştirir ve gövde/dal tepe yüksekliğinde **3,00 m**'ye varan sapma üretir (`woodBoxDiff`: seed 1'de **1,540212 m**, seed 7'de **1,124623 m**, seed 42'de **2,223968 m**).
     - **2. farklılaşma — Yaprak kartı genişliği ve bükük iğne profili:** `pine.js:61` uyarınca Halep çamı `needle = 87 mm ≥ 70 mm` olduğu için `aspect = 0.94`, `width = 0.434` (`width × aspect = 0.40796`), `bent = true`, `weep = 0.192`, `rise = 0.56` kullanır. Scots Pine ise `needle = 52 mm < 70 mm` ile `aspect = 0.74`, `width = 0.38` (`width × aspect = 0.2812`), `bent = false`, `weep = 0.0`, `rise = 0.45` sabitlerini kullanır (`PttLeaves.cpp:222, 268`). Birleşik `leafBoxDiff` değerleri seed 1, 7 ve 42 için sırasıyla **1,510650 m**, **1,256669 m** ve **2,018908 m** çıkmış ve `VEG_HANDOFF.md` ölçümüyle 6 ondalıkta birebir örtüşmüştür.
     - **3. farklılaşma — Kabuk ve yaprak atlası dokuları:**
       - `bark.js:121, 351–360`: `type === 'plate' && p.species === 'Aleppo Pine'` özel dalı çatlaklı/ağarmış dış plakaları ve iç pas rengini üretir (`PttMaps.cpp` / `PttBark.cpp` içinde yok).
       - `pine.js:69–219` / `PttMaps.cpp:200–298`: Mevcut `PineTile` yalnızca `short` (`needle < 0.07`, bükülmesiz) iğneleri destekler; `bent = true` dirsek eklemi ve `fall` bükülmesi yoktur.
3. **Referans kontrolü:** `Scots Pine` (seed 1) kendisiyle karşılaştırıldığında `woodPosDiff = 0`, `leafPosDiff = 0`, `unionDiff = 0` doğrulandı.

---

## 2. `pine/plate` Grubundaki 21 Adayın Kod Yolu Sınıflandırması

Veriler `compare_pine_profiles.mjs` ile doğrudan `catalog.js`, `rules.js`, `foliage.js`, `pine.js`, `branchlet.js`, `grow.js` ve `plants/woodlands.js` üzerinden çıkarıldı.

### Kontrol (mevcut C++ ankoru)

| Tür | Yol | `needle` | `aspect` | `width` | `width×aspect` | `scale` | `length` | `weep` | `rise` | `pairs` | `tuft` | `woodlandCrowns` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Scots Pine | `pine` (`short`) | 52 mm | 0.74 | 0.380 | 0.2812 | 2.2650 | 0.4983 | 0.000 | 0.45 | 8 | 2 | yok (varsayılan `stem=0.97`) |

### Alt Grup Özeti (21 aday)

| Alt grup | Adet | Türler | Gereksinim sınıfı | Kanıt |
|---|---:|---|---|---|
| `pine_bent_native` | 9 | Aleppo Pine, Austrian Pine, Chinese Pine, Japanese Red Pine, Jeffrey Pine, Korean Pine, Mexican Blue Pine, Red Pine, Shortleaf Pine | **Ortak üretici değişikliği** (+ Aleppo için kabuk dalı) | `pine.js` `needle >= 70 mm` (`bent=true`, `aspect=0.94`), `length < 1.13`. Tümü `woodlandCrowns` taşır; 7'sinde `spire=true` ve/veya `tiers` var. |
| `pine_bent_clamped_113` | 4 | Canary Island Pine, Himalayan Blue Pine, Loblolly Pine, Slash Pine | **Ortak üretici değişikliği** | `pine.js:61` `1.13 m` tavanına çarpar (`height × leafSize × 0.151 > 1.13`). `scale = 1.13 / leafSize` olur; `PttLeaves.cpp:127` sabit `2.265` kullanır. |
| `pine_short_native` | 4 | Japanese White Pine, Limber Pine, Lodgepole Pine, Virginia Pine | **Ortak üretici değişikliği** (veri-yoğun) | `needle < 70 mm` (`short=true`, `aspect=0.74`, `bent=false`), ancak hepsinde farklı `scale`, `width`, `rise`, `pairs`, `tuft` ve `woodlandCrowns` (`tiers`) vardır. |
| `pine_short_donor_profile` | 1 | Bog Pine | **Ortak üretici değişikliği** | `pineProfile('Bog Pine')` `undefined` döner; `foliageProfile` donör üzerinden `pine` (`44 mm`, `aspect=0.74`, `scale=2.0753`, `rise=0.38`, `pairs=9`) üretir. `woodlandCrowns` içinde `lowerDrop: 0.152` vardır (`grow.js:2222`). |
| `pine_bent_swiss_grow` | 1 | Swiss Stone Pine | **Ortak üretici değişikliği + türe özel `grow.js` kolu** | `grow.js:687, 2119, 2180, 2368` içinde `swiss` özel profil/yükselme/çatal kolları var. `woodlandCrowns` yok. |
| `pine_bent_spruce_habit` | 1 | Mexican Weeping Pine | **Farklı büyüme topolojisi** (`spruce` habit) | `grow.js:230, 701, 2120, 2180, 2254, 2368, 2475` içinde `spruce` + `patula` kolları ve `branchTiers` çalışır. |
| `branchlet_spur_layered` | 1 | Deodar Cedar | **Farklı sürgün/yaprak topolojisi** (`branchlet:spur`) | `pine.js` değil `branchlet.js` (`layout='spur'`, `size=41 mm`, `aspect=0.9`, `forks=8`) kullanır. Ayrıca `grow.js:737, 779, 2151, 2201, 2477` içinde `deodar`/`layered` kolları var. |

### Ayrıntılı 21 Aday Tablosu

| Tür | Alt grup | `needle` | `aspect` | `scale` | `length` | `hls` | `weep` | `rise` | `pairs`/`tuft` | `woodlandCrowns` | `barkScale`/`ridges` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| Aleppo Pine | `pine_bent_native` | 87 | 0.94 | 2.2650 | 0.6568 | 0.6568 | 0.192 | 0.560 | 8 / 2 | `stem=0.77, forkStart=0.74, arch=-0.16, forkLift=0.78` | 1.29 / 1.54 (+özel `bark.js`) |
| Austrian Pine | `pine_bent_native` | 130 | 0.94 | 3.4730 | 0.8682 | 0.8682 | 0.168 | 0.461 | 9 / 2 | `stem=0.97, spire, tiers=8, arch=0.062, forkLift=0.58` | 1.183 / 1.31 |
| Bog Pine | `pine_short_donor_profile` | 44 | 0.74 | 2.0753 | 0.3860 | 0.3876 | 0.000 | 0.380 | 9 / 2 | `stem=0.992, spire, tiers=9, lowerDrop=0.152` | 0.89 / 1.57 |
| Canary Island Pine | `pine_bent_clamped_113` | 253 | 0.94 | 2.8974 | 1.1300 | 1.5900 | 0.000 | 0.446 | 6 / 3 | `stem=0.99, spire, tiers=11, arch=-0.049, forkLift=0.42` | 1.266 / 1.31 |
| Chinese Pine | `pine_bent_native` | 126 | 0.94 | 2.5670 | 0.6417 | 0.6417 | 0.000 | 0.461 | 8 / 2 | `stem=0.79, arch=0.074, forkLift=0.81` | 1.052 / 1.31 |
| Deodar Cedar | `branchlet_spur_layered` | 41 | 0.90 | 4.2614 | 0.7500 | 0.5847 | - | 0.330 | 5 / 6 | yok (`grow.js` `deodar`/`layered`) | 1.00 / 1.32 |
| Himalayan Blue Pine | `pine_bent_clamped_113` | 140 | 0.94 | 2.8680 | 1.1300 | 1.5052 | 1.000 | 0.720 | 6 / 5 | `stem=0.99, spire, tiers=9, arch=-0.263, forkLift=0.88` | 1.36 / 1.58 |
| Japanese Red Pine | `pine_bent_native` | 93 | 0.94 | 2.8690 | 0.6599 | 0.6599 | 0.000 | 0.468 | 9 / 2 | `stem=0.94, tiers=6, arch=0.048, forkLift=0.62` | 1.04 / 1.31 |
| Japanese White Pine | `pine_short_native` | 48 | 0.74 | 1.9630 | 0.4122 | 0.4122 | 0.000 | 0.479 | 10 / 5 | `stem=0.94, tiers=6, arch=0.048, forkLift=0.62` | 1.004 / 1.31 |
| Jeffrey Pine | `pine_bent_native` | 178 | 0.94 | 3.9260 | 1.0993 | 1.0993 | 0.000 | 0.455 | 8 / 3 | `stem=0.99, spire, tiers=11, arch=-0.049, forkLift=0.42` | 1.266 / 1.31 |
| Korean Pine | `pine_bent_native` | 94 | 0.94 | 3.7750 | 0.9815 | 0.9815 | 0.000 | 0.463 | 8 / 5 | `stem=0.99, spire, tiers=11, arch=-0.049, forkLift=0.42` | 1.219 / 1.31 |
| Limber Pine | `pine_short_native` | 57 | 0.74 | 1.8120 | 0.4168 | 0.4168 | 0.000 | 0.469 | 7 / 5 | `stem=0.84, tiers=5, arch=0.08, forkLift=0.56` | 1.028 / 1.31 |
| Loblolly Pine | `pine_bent_clamped_113` | 174 | 0.94 | 3.8966 | 1.1300 | 1.2261 | 0.168 | 0.458 | 7 / 3 | `stem=0.97, spire, tiers=8, arch=0.062, forkLift=0.58` | 1.159 / 1.31 |
| Lodgepole Pine | `pine_short_native` | 53 | 0.74 | 3.6240 | 0.9060 | 0.9060 | 0.000 | 0.483 | 10 / 2 | `stem=1.0, spire, tiers=15, arch=-0.03, forkLift=0.33` | 0.945 / 1.31 |
| Mexican Blue Pine | `pine_bent_native` | 83 | 0.94 | 1.4606 | 0.4177 | 0.4177 | 0.019 | 0.578 | 8 / 5 | `stem=0.753, spire, arch=0.086, forkLift=0.96` | 0.74 / 1.39 |
| Mexican Weeping Pine | `pine_bent_spruce_habit` | 190 | 0.94 | 3.0200 | 0.6946 | 0.6946 | 0.600 | 0.610 | 7 / 3 | yok (`grow.js` `spruce` + `patula`) | 1.00 / 1.49 |
| Red Pine | `pine_bent_native` | 135 | 0.94 | 3.6240 | 0.9422 | 0.9422 | 0.168 | 0.468 | 8 / 2 | `stem=0.97, spire, tiers=8, arch=0.062, forkLift=0.58` | 1.076 / 1.31 |
| Shortleaf Pine | `pine_bent_native` | 94 | 0.94 | 3.6240 | 0.7973 | 0.7973 | 0.000 | 0.474 | 9 / 2 | `stem=0.99, spire, tiers=11, arch=-0.049, forkLift=0.42` | 1.100 / 1.31 (`grooveScale=1.14, grooveDepth=0.88`) |
| Slash Pine | `pine_bent_clamped_113` | 228 | 0.94 | 3.5312 | 1.1300 | 1.3046 | 0.120 | 0.454 | 7 / 2 | `stem=0.99, arch=0.067, forkLift=0.65` | 1.111 / 1.31 |
| Swiss Stone Pine | `pine_bent_swiss_grow` | 72 | 0.94 | 2.4160 | 0.5170 | 0.5170 | 0.000 | 0.430 | 5 / 5 | yok (`grow.js` `swiss`) | 1.00 / 1.46 |
| Virginia Pine | `pine_short_native` | 53 | 0.74 | 1.9630 | 0.4319 | 0.4319 | 0.000 | 0.480 | 9 / 2 | `stem=0.84, tiers=5, arch=0.08, forkLift=0.56` | 0.861 / 1.31 |

**Materyal/kabuk notu:** 21 adayın tamamı mevcut iki materyal yuvasını (`plate` kabuk + 4 karolu alfa kesimli yaprak atlası) kullanır; yeni shader veya binding gerekmez. Yalnız `Aleppo Pine` için `bark.js:121, 351–360` ek çatlak/ağarma dalı vardır ve `Shortleaf Pine` `grooveScale=1.14, grooveDepth=0.88` değerlerini kullanır (ikisi de mevcut `PttBark` verisinde taşınabilir).

---

## 3. Aleppo Pine Fixture ve Karşı-Olgu Ölçümü (Seed 1, 7, 42)

Geçici fixture dizinleri (`tests/vegetation_fixtures/local/pine_compat_*`, mevcut fixture'ların üzerine yazılmadı):

| Dizin | Tür | Seed | Yaprak | Kabuk köşe / üçgen | Yaprak köşe / üçgen |
|---|---|---:|---:|---:|---:|
| `pine_compat_scots_s1` | Scots Pine (kontrol) | 1 | 20620 | 43601 / 62496 | 123720 / 82480 |
| `pine_compat_aleppo_s1` | Aleppo Pine | 1 | 31090 | 23046 / 33696 | 186540 / 124360 |
| `pine_compat_aleppo_s7` | Aleppo Pine | 7 | 30977 | 23046 / 33696 | 185862 / 123908 |
| `pine_compat_aleppo_s42` | Aleppo Pine | 42 | 31556 | 23046 / 33696 | 189336 / 126224 |

### Aleppo parametreleri `Scots Pine` üzerinden çalıştırıldığında

| Seed | `woodBoxMaxAxisDiff` (m) | `leafBoxMaxAxisDiff` (m) | `unionBoxMaxAxisDiff` (m) | `woodPosMax` (m) | `leafPosMax` (m) | İlk farklılaşma (odun) | İlk farklılaşma (yaprak) |
|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 1.540212 | **1.510650** | **1.510650** | 3.003163 | 2.815358 | vertex 0 (`y = 0`) | leaf 0, localVertex 0 |
| 7 | 1.124623 | **1.256669** | **1.256669** | 3.002263 | 2.182527 | vertex 0 (`y = 0`) | leaf 0, localVertex 0 |
| 42 | 2.223968 | **2.018908** | **2.018908** | 2.999885 | 2.789140 | vertex 0 (`y = 0`) | leaf 0, localVertex 0 |

- `VEG_HANDOFF.md` içinde Studio C++ çıktısından bildirilen `1,510650 m`, `1,256669 m` ve `2,018908 m` değerleri yukarıdaki `unionBoxMaxAxisDiff` ile **birebir aynıdır** (6 ondalıkta sıfır fark).
- Sayılar (köşe, üçgen, yaprak, dal) her üç seed'de de birebir aynıdır.
- **Seed 1 en büyük gövde sapması (vertex 4681):**
  - Aleppo: `[2.260914, 11.560573, 0.056952]`
  - Scots:  `[2.336811, 14.563736, 0.071489]`
  - `Δy = -3.003163 m` — doğrudan `stemHeight = 0.77` (Aleppo) vs `0.97` (Scots) (`0.20 × 15 m ≈ 3.00 m`)!
- **İlk farklılaşma (vertex 0, `y = 0`):**
  - Aleppo: `[0.789815, 0.0, -0.014598]`
  - Scots:  `[0.790699, 0.0, -0.011990]`
  - `stemHeight = 0.77` vs `0.97` gövde eksen eğrisinin yüksekliğini/teğetini daha `t = 0` noktasında değiştirdiği için taban halkasının koordinatı ~`2.75 mm` kayar.

### Kanıtlanmayan / hipotez olarak kalan kısım

- **Hipotez:** `PttGrow` + `PttLeaves` + `PttMaps` içine aşağıdaki en küçük profil eklendiğinde C++ üreticisinin Aleppo Pine'da üç seed'in tamamında (geometri + doku) bit düzeyinde eşitlik sağlayıp sağlamayacağı henüz derlenerek test edilmedi (bu pilotta C++ dosyası değiştirilmedi ve build çalıştırılmadı).

---

## 4. Önce Tek Türü Doğrulamak İçin En Küçük Ortak Parametre Sözleşmesi (Codex için)

`Aleppo Pine` pilotunu (ve sonraki `pine_bent_native` türlerini) doğrulamak için **her türe özel `if (species == ...)` eklemek yerine** küçük bir veri profili yeterlidir:

### A. `CrownForm` (odun / `PttGrow.cpp`)

| Alan | Varsayılan (`Scots Pine`) | `Aleppo Pine` | Kaynak konumu |
|---|---:|---:|---|
| `enabled` | `false` | `true` | `grow.js:225` |
| `stem` | `0.97` | `0.77` | `grow.js:807` (`regions.js:94`) |
| `widths[5]` | (yok) | `{0.86, 0.74, 1.0, 0.76, 0.35}` | `grow.js:2162` (`branchReach`) |
| `arch` | (yok) | `-0.16` | `grow.js:2253` |
| `forkStart` | (yok) | `0.74` | `grow.js:2325` |
| `forkLift` | (yok) | `0.78` | `grow.js:2354` |
| `spire` | `false` | `false` | `grow.js:228` |
| `tiers` | `0` | `0` | `grow.js:1093, 2097` |
| `lowerDrop` | `0.0` | `0.0` | `grow.js:2222` (sonraki faz: `Bog Pine`) |

### B. `PineShootProfile` (yaprak kartı + atlas / `PttLeaves.cpp`, `PttMaps.cpp`)

| Alan | Varsayılan (`Scots Pine`) | `Aleppo Pine` | Kaynak konumu |
|---|---:|---:|---|
| `needle` (m) | `0.052` | `0.087` | `pine.js:8–55` |
| `length` (m) | `0.4983` | `0.65685` | `pine.js:61` |
| `scale` | `2.265` | `2.265` | `pine.js:65`, `shoot-layout.js:28` |
| `aspect` | `0.74` | `0.94` | `pine.js:65`, `grow.js:1504, 1531` |
| `width` | `0.38` | `0.434` | `PttLeaves.cpp:268`, `foliage.js` |
| `weep` | `0.0` | `0.192` | `pine.js:64` |
| `rise` | `0.45` | `0.56` | `foliage.js`, `pine.js:121` |
| `pairs` | `8` | `8` | `pine.js:109` |
| `tuft` | `2` | `2` | `pine.js:80, 112` |
| `bent` | `needle >= 0.07` (`false`) | `true` | `pine.js:90, 138–146` |

### C. `BarkSpeciesFlag` (`PttMaps.cpp` / `PttBark.cpp`)

| Alan | Varsayılan (`Scots Pine`) | `Aleppo Pine` | Kaynak konumu |
|---|---:|---:|---|
| `aleppoPlates` | `false` | `true` | `bark.js:121, 351–360` |

*(Not: Mevcut `PttBark.cpp` içinde `field.cells(x, y, 11, 5)` hazır olmalıdır; ek GPU/shader değişikliği yoktur.)*

---

## 5. Kabul Testleri (Codex Entegrasyonu Sonrası)

1. `node scripts/vegetation/compare_pine_profiles.mjs` ile 21 aday sınıflandırması ve `Scots Pine` kontrolünün (`0 / 0 / 0`) korunduğunu doğrula.
2. `Scots Pine` mevcut `VEG1g` testlerinde (seed 1, geometri, renk, doku) **0 fark** regresyonsuz geçmeli.
3. `Aleppo Pine` için seed **1, 7 ve 42**:
   - `bark.position`, `bark.normal`, `bark.uv`, `bark.index` (wood) **0 fark / tolerans içi** (özellikle vertex 0 ve `barkBoxMaxAxisDiff = 0`).
   - `leaf.position`, `leaf.normal`, `leaf.uv`, `leaf.index` (yaprak) **0 fark / tolerans içi** (`leafBoxMaxAxisDiff = 0`).
   - `bark` ve `leaf` atlas dokuları (`albedo`, `orm`, `height`) `bent = true` dirsek eklemi ve `aleppoPlates` kabuk katmanı dahil eşleşmeli.
   - `wood` + `leaf` toplam üçgen/yaprak sayıları: seed 1 = `158056 / 31090`, seed 7 = `157604 / 30977`, seed 42 = `159920 / 31556`.
4. GLB geri okuma (`check_asset.py`) ile `Aleppo Pine` alfa eşiği farkı `%0` olmalı.
5. `docs/dev/VEG_PORT_LEDGER.md` güncellemesi ve katalog açılışı yalnızca yukarıdaki C++ paritesi geçtikten sonra yapılmalı.
