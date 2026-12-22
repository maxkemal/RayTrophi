# `Sitka Spruce` ve `White Spruce` Port Karşılaştırması (`Scots Pine`'a Göre — Parti 14)

> **Durum** · 21 Aralık 2026. Sitka ve White için seed 1, 7, 42 paritesi geçti. Yerel tamponlar yeniden üretildi ve teslimdeki altı referans özetiyle doğrulandı.
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kapsam:** `Sitka Spruce` (`Picea sitchensis`) ve `White Spruce` (`Picea glauca`) ile referans `Scots Pine` karşılaştırması. Ortak kod ve katalog dosyalarına dokunulmadı.
> **Mevcut fixture'lar:** `tests/vegetation_fixtures/remaining_candidates/{sitka_spruce,white_spruce}/`

---

## 1. İğne / Sürgün Geometrisi, Atlas ve Kabuk Karşılaştırması

| Özellik | `Scots Pine` (aktif referans) | `Sitka Spruce` | `White Spruce` |
|---|---|---|---|
| **Aile (`shape / barkType`)** | `pine / plate` | `needle / scaly` | `needle / scaly` |
| **Sürgün profili** | `pineShoot` (`needle=52 mm`, `pairs=8`, `tuft=2`, `rise=0.45`) | `spruceProfile` (`spruce.js:12`) | `spruceProfile` (`spruce.js:16`) |
| **İğne boyu (mm)** | `52` (sabit) | `15 – 25` | `15 – 20` |
| **Sürgün boyu / `leafSize` / `scale`** | `0.4983 m` / `0.22` / `2.265` | `0.74 m` / `0.182` / `4.0659` | `0.59 m` / `0.230` / `2.5652` |
| **`sweep` / `depth` / `aspect`** | `weep=0` / — / `0.74` | `0.52` / `0.81` / `0.81` | `0.58` / `1.00` / `0.81` |
| **Yaprak genişliği / `pairs`** | `0.380` / `8` | `0.380` / `13` (`foliage.js:80`) | `0.361` / `16` |
| **Dal ucu sürgün (`shootsPerFork`)** | `6` | **`4`** (`grow.js:792`) | **`4`** (`grow.js:792`) |
| **Kabuk deseni** | `plate` (plakalı) | **`scaly`** (`bark-patterns.js:401-424`) | **`scaly`** (`bark-patterns.js:401-424`) |
| **`barkScale` / `grooveScale` / `roughness`** | `1.0` / `1.0` / `0.87` | `0.94` / `1.25` / `0.83` | `1.0043` / `1.0` / `0.83` |
| **Atlas boyama** | `paintConifer()` + `pineShoot()` | `paintConifer()` + `spruceShoot()` | `paintConifer()` + `spruceShoot()` |

### Yerel portta doğrulanan kabuk yolu

`bark-patterns.js` içindeki `nativeBark` eşlemesi Sitka ve White Spruce
için türe özgü dalı seçer (401–424). İki periyodik gürültü alanı (24 × 22
ve 39 × 51) kabuk pullarını ve aşınmayı belirler. Periyotlar `grooveScale`
ile ölçeklenir. 501–508'deki genel desenle yapılan ilk karşılaştırmada
altı gövdenin de geometrisi ve PBR haritaları farklıydı. Türe özgü dal
uygulanınca altısı da geçti.

## 2. Büyüme Yolu ve Özel `grow.js` Dalları (`crownForm.spire` tetikler!)

`grow.js:227-228` içinde `spruce = crownForm?.spire || ...` olduğundan tür adına özel `if` yazmadan **tek bir `spire` bayrağı** aşağıdaki dalların tamamını açar:

| Satır | Davranış (`spruce == true`) | `Scots Pine` (`false`) |
|---|---|---|
| `grow.js:792` | `shoots = 4` | `6` |
| `grow.js:1085,1092` | `conifer = profile.spruce ?? profile.pine ?? profile.branchlet` | `profile.pine` |
| `grow.js:2113` | Taç başlangıcı `pow(1 - u, 0.82)`, ardından `crownForm.widths` uygulanır | `pow(1 - u, 0.47) * (0.84 + 0.27 * sin(u * PI))` |
| `grow.js:2247` | Dal yarıçapı çarpanı `0.44` | `1.0` |
| `grow.js:2256` | Varsayılan `arch = -0.09` (`crownForm.arch` ezer: Sitka **`-0.21`**, White **`-0.03`**) | `0.0` |
| `grow.js:2305-2325` | `forkStart = null` → genel varsayılan **`0.17`** | `0.17` |
| `grow.js:2351,2353` | Çatal uzantısı `1.0`, `forkDir.y = extension * (0.1 + r() * 0.18)` | `0.87`, `0.47 + p.lift * 0.55 + r() * 0.52` |
| `PttGrow.cpp:237-239` | **`tiers`**: Sitka `0`, **White `15`** | `0` |

## 3. Gerekli Ortak Girdi Alanları

1. **`SpruceShootProfile`** (`minMm, maxMm, length, sweep, depth, aspect, scale`) — `TreeProfiles.h` içindeki `PineShootProfile` yanında konifer sürgün verisi.
2. **`barkType = "scaly"`** için `PttBark.cpp` içindeki türe özgü kabuk alanı gövde ve PBR haritalarında paylaşılır.
3. **`GrowthForm::Conifer` / `CrownForm::spire` akışı** — `PttGrow.cpp` içine `grow.js:792, 2113, 2247, 2256, 2351-2353` karşılıkları.
4. **Reçete varsayılanları:**
   - **Sitka Spruce:** `height=29, radius=0.68, start=0.115, spread=0.226, lift=0.31, twist=0.17, branches=52, forks=7, density=1.12, leafSize=0.182, droop=0.19, stem=1, widths=[0.89, 0.96, 0.66, 0.35, 0.052], arch=-0.21, forkLift=1.14, spire=true, tiers=0`.
   - **White Spruce:** `height=22, radius=0.39, start=0.11, spread=0.19, lift=0.33, twist=0.30015, branches=43, forks=9, density=1.73, leafSize=0.23, droop=0.12, stem=1, widths=[0.9646, 1.0359, 0.71, 0.3953, 0.0557], arch=-0.03, forkLift=0.33, spire=true, tiers=15`.

*(Her iki türde de `branchlet=false`, `tipSpray=false`, `organ="native"`, `arrangement="native"`, `growCustom=false` — yani hiçbir tür-özel `grow.js` kolu gerekmez.)*

## 4. Seed `1 / 7 / 42` Kabul Ölçüleri (Mevcut Fixture'dan)

| Tür | Seed | Yaprak Sayısı | Kabuk Üçgeni | Yaprak Üçgeni | Toplam Üçgen |
|---|---:|---:|---:|---:|---:|
| **Sitka Spruce** | `1` | `14672` | `95568` | `58688` | **`154256`** |
| **Sitka Spruce** | `7` | `14722` | `95568` | `58888` | **`154456`** |
| **Sitka Spruce** | `42` | `14725` | `95568` | `58900` | **`154468`** |
| **White Spruce** | `1` | `24105` | `94100` | `96420` | **`190520`** |
| **White Spruce** | `7` | `24086` | `94100` | `96344` | **`190444`** |
| **White Spruce** | `42` | `24057` | `94260` | `96228` | **`190488`** |

## 5. Önerilen Açılış Sırası

1. Önce **`Sitka Spruce`** (`spire=true, tiers=0`) ile `SpruceShootProfile` + `scaly` kabuk + `spire` dal geometrisini doğrula.
2. Ardından **`White Spruce`** (`spire=true, tiers=15`) ile katmanlı ladin dağılımını onayla.
3. Bu iki kapı geçildiğinde `needle/scaly` içindeki diğer `branchlet=false, growCustom=false` ladinler (`West Himalayan`, `Red`, `Engelmann`, `Serbian`, `Oriental Spruce`) aynı ortak yolla açılabilir.
