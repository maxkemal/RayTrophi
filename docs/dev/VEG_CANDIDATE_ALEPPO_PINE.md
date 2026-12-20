# Yeni Referans Ağaç Türü Adayı: Halep Çamı (`Aleppo Pine`)

> **Durum:** Prompt 2 teslim notu (2026-12-20).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Lisans ve atıf:** `RayTrophiStudio/assets/licenses/procthreetree` (MIT, Copyright (c) 2026 SamG-Coder and contributors).
> **Kapsam:** Yalnızca referans verisi, aday karşılaştırması, seed 1 fixture/özeti ve seed 2 tekrarlanabilirlik doğrulaması. `Recipe.cpp`, `TreeProfiles.h`, üretilmiş `.inl` dosyaları ve katalog kaydı değiştirilmedi; Windows build / Studio / Player / shader çalıştırılmadı.

---

## 1. Aday Karşılaştırması (3 Aile, 4+ Aday)

Mevcut üç doğrulanmış türle aynı yaprak/kabuk çiftini paylaşan **29 adayın tamamı** (`oak/furrowed`: 5, `lance/reticulate`: 3, `pine/plate`: 21) incelendi. **Hiçbiri** sıfır C++ değişikliğiyle doğrudan `.inl` olarak eklenemez; çünkü hepsi `PttGrow.cpp` içinde henüz olmayan `woodlandCrowns` (`CrownForm`) yapısını ve/veya türe özel yaprak/kabuk parametrelerini kullanır.

| Aday tür | Aile (`shape/barkType`) | Yaprak | Kabuk üçgeni | Yaprak üçgeni | Ankorla aynı sayılar? | `CrownForm` (`woodlandCrowns`) | Eksik davranış |
|---|---|---:|---:|---:|---|---|---|
| **Aleppo Pine** (`Pinus halepensis`) — **SEÇİLEN** | `pine/plate` | 31090 | 33696 | 124360 | **Evet** (`Scots Pine` ile) | `stem=0.77, arch=-0.16, forkStart=0.74, forkLift=0.78, spire=false` | `CrownForm` + `PineShootProfile` (`87 mm`, `bent`, `aspect=0.94`, `width=0.434`, `weep=0.192`, `rise=0.56`) + `bark.js` `aleppoPlates` |
| Turkey Oak (`Quercus cerris`) | `oak/furrowed` | 20709 | 50176 | 82836 | Hayır | `stem=0.94, arch=0.097, spire=false` | `CrownForm` + `lobes=6`, `width=0.326` |
| Black Oak (`Quercus velutina`) | `oak/furrowed` | 20373 | 51392 | 81492 | Hayır | `stem=0.75, arch=0.1, spire=false` | `CrownForm` + `lobes=3`, `width=0.408` |
| White Willow (`Salix alba`) | `lance/reticulate` | 17460 | 42464 | 69840 | Hayır | `stem=0.68, arch=0.26, spire=false` | `CrownForm` + `teeth=36`, `width=0.091` |
| Sweet Chestnut (`Castanea sativa`) | `lance/reticulate` | 24404 | 54336 | 97616 | Hayır | `stem=0.72, arch=0.076` | `CrownForm` + `teeth=17`, `width=0.164` |

*(21 `pine/plate` adayının tamamı ayrıca [VEG_PINE_COMPATIBILITY.md](VEG_PINE_COMPATIBILITY.md) içinde belgelenmiştir.)*

**Seçim gerekçesi (`Aleppo Pine`):**
- Akdeniz tipi açık, yüksek taçlı çam siluetiyle mevcut `Scots Pine`, `English Oak` ve `Weeping Willow` türlerinden görsel olarak net biçimde ayrılır.
- `spire: false`, `tiers: 0`, `tuft: 2`, `pairs: 8`, `scale: 2.265` sayesinde mevcut `Scots Pine` ile **aynı dal/yaprak/üçgen sayıları ve RNG akışını** korur — ilk `CrownForm` + `PineShootProfile` soyutlamasının parite doğrulaması için en düşük riskli referanstır.
- ASCII tür adıdır (`recipe_table.mjs` `/utf-8` kısıtına uyar).

---

## 2. Referans Verisi ve Tekrarlanabilirlik

Kaydedilen repo fixture dosyaları:
- [aleppo_pine_seed1.recipe.json](../../tests/vegetation_fixtures/aleppo_pine_seed1.recipe.json)
- [aleppo_pine_seed1.summary.json](../../tests/vegetation_fixtures/aleppo_pine_seed1.summary.json)

Ölçülen sayılar (Node `fixture.mjs`, tam izlemeli):

| Seed | Yaprak | Dal (`total` / `1` / `2` / `terminal`) | Kabuk köşe / üçgen | Yaprak köşe / üçgen | Toplam üçgen | RNG akışı |
|---:|---:|---|---:|---:|---:|---:|
| **1** | 31090 | 720 (`19` / `100` / `600`) | 23046 / 33696 | 186540 / 124360 | 158056 | 7 |
| **2** | 31346 | 720 (`19` / `100` / `600`) | 23046 / 33696 | 188076 / 125384 | 159080 | 7 |

- **Seed 2 tekrarlanabilirlik kontrolü:** İki bağımsız koşu (`aleppo_pine_seed2_a` vs `aleppo_pine_seed2_b`) arasında `summary.json` (tüm SHA-256 tampon özetleri dahil) ve `trace.json` **bayt düzeyinde birebir aynı** çıktı.

---

## 3. Eksik Davranışın Kaynak Referansları

1. **`CrownForm` (`woodlandCrowns`) — `PttGrow.cpp`:**
   - `src/plants/regions.js:94` → `stem: 0.77, widths: [0.86, 0.74, 1, 0.76, 0.35], arch: -0.16, forkLift: 0.78, spire: false, forkStart: 0.74`
   - `src/grow.js:225, 807, 2162, 2253, 2325, 2354`
2. **`PineShootProfile` — `PttLeaves.cpp`, `PttMaps.cpp`:**
   - `src/pine.js:8–65` → `needle = 0.087`, `length = 0.65685`, `scale = 2.265`, `aspect = 0.94`, `weep = 0.192`
   - `src/foliage.js` → `width = 0.434`, `rise = 0.56`, `pairs = 8`, `tuft = 2`
   - `src/pine.js:90, 138–146` → `bent = true` dirsekli uzun iğne profili
3. **`aleppoPlates` — `PttMaps.cpp` / `PttBark.cpp`:**
   - `src/bark.js:121, 351–360` → `type === 'plate' && p.species === 'Aleppo Pine'` çatlaklı/ağarmış dış plaka katmanı

---

## 4. Codex İçin Kayıt Satırları (Native Parite Sonrası)

Katalog açılışı yalnızca C++ paritesi geçtikten sonra yapılmalıdır.

1. **`scripts/vegetation/recipe_table.mjs`:**
   ```js
   if (!speciesList.length) speciesList.push('English Oak', 'Scots Pine', 'Weeping Willow', 'Aleppo Pine')
   ```
   *(Ardından `node scripts/vegetation/recipe_table.mjs` ile `.inl` dosyaları yeniden üretilir — elle düzenlenmez.)*
2. **`scripts/vegetation/check_species.py`:**
   ```python
   SPECIES = {
       "oak": "English Oak",
       "pine": "Scots Pine",
       "willow": "Weeping Willow",
       "aleppo_pine": "Aleppo Pine",
   }
   ```
3. **`RayTrophiStudio/source/src/Vegetation/TreeProfiles.h` / `Recipe.cpp`:**
   `treeProfiles` dizisine `Aleppo Pine` girdisi eklenir (`growthForm`, `CrownForm`, `PineShootProfile`, `aleppoPlates` alanları mevcut `TreeProfile` şemasına göre).
4. **`PttGrow.cpp` / `PttLeaves.cpp` / `PttMaps.cpp`:**
   `p.species == "Scots Pine"` kontrolleri veri güdümlü profil kontrolüne (`profile.isPine`, `profile.crown`, `profile.pine`, `profile.aleppoPlates`) çevrilir; böylece her tür için ayrı C++ sınıfı gerekmez.

---

## 5. Çalıştırılan Kontroller ve C++ Parite Komutları

### Bu turda çalıştırılan çevrimdışı kontroller
- `node scripts/vegetation/recipe_table.mjs --check` → `97 fields, 3 species` (mevcut 3 tür ve `.inl` dosyaları korundu)
- `python -B scripts/vegetation/check_species.py --node <vs-node>` → **PASS (exit 0)**: `English Oak`, `Scots Pine`, `Weeping Willow` determinizm, iz ve SHA-256 doğrulaması geçti
- `Aleppo Pine` seed 1 fixture kaydı ve seed 2 bayt düzeyinde tekrarlanabilirlik → **EXACT MATCH**

### Native entegrasyon sonrası çalıştırılacak C++ parite komutları
```powershell
$node = "C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Microsoft\VisualStudio\NodeJs\node.exe"
& $node scripts/vegetation/recipe_table.mjs --check
python -B scripts/vegetation/check_species.py --node $node
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/vegetation/run_species_tests.ps1
```
- Kabul ölçütü: `English Oak`, `Scots Pine`, `Weeping Willow` regresyonsuz **0 fark**; `Aleppo Pine` seed 1, 7 ve 42 için geometri (`bark` + `leaf`), renk, doku ve GLB alfa eşiği **0 fark / %0**.
