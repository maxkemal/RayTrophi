# `birch_wave1` Referans Paketi ve 640 Eksik Ağaç Taraması (Parti 19)

> **Durum:** Çevrimdışı referans paketi hazır (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kapsam:** Kullanıcı önceliği **Silver Birch** (*Betula pendula*) ve `oval/paper` ailesinden 6 kardeş tür (`Paper Birch`, `Downy Birch`, `River Birch`, `Gray Birch`, `Erman’s Birch`, `Heart-leaved Paper Birch`) seed `1/7/42` olarak dışa aktarıldı. Ayrıca `speciesCatalog.isTree` (**706**) ile canlı `treeProfiles[]` (**66**, 14 yerel bitki hariç) karşılaştırılarak **640 eksik ağaç** aile ve özel büyüme gereksinimine göre tarandı.
> **Üretim betiği:** [export_birch_wave1.mjs](../../scripts/vegetation/export_birch_wave1.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/birch_wave1/manifest.json)
> **640 Eksik Ağaç Taraması:** [missing_trees_scan.json](../../tests/vegetation_fixtures/birch_wave1/missing_trees_scan.json)

---

## 1. Dışa Aktarılan 7 Tür (`oval/paper`)

Her tür dizininde (`tests/vegetation_fixtures/birch_wave1/<slug>/`):
- `<slug>.profile.json` (tür profili, `growPath`, `barkDispatch`, `crownForm`, `foliage`, `bark`, `recipeDefaults`, `nonAscii`, `deviations`)
- `<slug>_seed{1,7,42}.{recipe,summary}.json` (geometri köşe/üçgen sayıları, `bark`/`leaf` sınır kutuları, yaprak sayısı, tüm tampon ve doku SHA-256 özetleri)
- `<slug>_leaf_atlas_ref.json` (seed 1 yaprak atlas çözünürlüğü, profil, RGBA istatistikleri ve SHA-256 özetleri)
- `<slug>_bark_sample.json` (seed 1 kabuk doku çözünürlüğü, `nativeBark` eşleşmesi, RGBA istatistikleri ve SHA-256 özetleri)

| Tür | Botanik Ad | `grow.js` Yolu | `nativeBark` | `droop` | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) |
|---|---|---|---|---:|---:|---:|---:|
| **Silver Birch** | *Betula pendula* | `silverBirch` (tek gövde, 8-seg sarkık sürgün) | `paper` ✓ | `0.52` | 15175 / 153944 | 15261 / 154128 | 15213 / 153936 |
| **Paper Birch** | *Betula papyrifera* | `birch` (3 gövdeli küme) | `paper` ✓ | `0.37` | 18022 / 122560 | 17672 / 121160 | 17831 / 121796 |
| **Downy Birch** | *Betula pubescens* | Genel geniş yapraklı | `null` ⚠️ | `0.42` | 19099 / 125572 | 19163 / 125988 | 19071 / 125140 |
| **River Birch** | *Betula nigra* | `birch` + `riverBirch` (3 gövdeli küme) | `paper` ✓ | `0.44` | 22660 / 148540 | 22666 / 148724 | 22623 / 148232 |
| **Gray Birch** | *Betula populifolia* | Genel geniş yapraklı | `null` ⚠️ | `0.12` | 17658 / 114624 | 17932 / 115720 | 17795 / 114852 |
| **Erman’s Birch** | *Betula ermanii* | Genel geniş yapraklı (`U+2019`) | `null` ⚠️ | `0.42` | 10378 / 82688 | 10368 / 82488 | 10421 / 82860 |
| **Heart-leaved Paper Birch** | *Betula cordifolia* | Genel geniş yapraklı | `null` ⚠️ | `0.12` | 19694 / 127344 | 20057 / 128956 | 19842 / 127776 |

---

## 2. Kritik Bulgular (C++ Paritesi İçin)

### 2.1. `grow.js` — `silverBirch` vs Çok Gövdeli `birch` Ayrımı
- **Bayraklar (`ptt/src/grow.js:689,721-725`):**
  - `silverBirch = (species === 'Silver Birch')` → **tek gövde** (`leaders.length === 1`).
  - `birch = (himalayan || paperBirch || riverBirch)` → **3 gövdeli küme** (`grow.js:984,1013-1036`: aynı kök yakasından 2 ek lider; `riverBirch` için `branchHeight=0.04`, `side *= 0.68`, `profile *= 0.76`).
  - `mountainBirch = (species === 'Mountain Birch')` → ayrı 3 gövdeli küme (`stemHeight=0.61`, `grow.js:818,1013,2121`).
  - `Downy`, `Gray`, `Erman’s`, `Heart-leaved Paper Birch` → `grow.js`'de türe özgü kol **yok** (`forkStart` null ise `0.17` genel varsayılanına düşer, `grow.js:2305-2325`).
- **Sarkma (`droop`):**
  - `Silver Birch` (`droop=0.52`): `arch = 0.13 + 0.16 * (1 - u) * p.droop` (`grow.js:2251`), `forkDir.y *= 0.89 - 0.81 * v * p.droop` (`grow.js:2356`), sürgün adımı `0.68×` ve `step.y = len * (0.39*u + 0.47*r - p.droop*(0.46 + 2.48*v*q))` (`grow.js:2486-2489`), **8 segmentli** kıvrık sürgün (`curve=0.21`, `grow.js:2523-2526`).
  - `Paper Birch` / `Himalayan Birch`: `step.y -= len * p.droop * 0.31 * v` (`grow.js:2490`), **3 segmentli** standart sürgün.
  - `River Birch` (`droop=0.44`): `forkDir.y *= 0.69` (`grow.js:2357`), `profile *= 0.76` (`grow.js:2165`).

### 2.2. `bark-patterns.js` — `paper` Kabuk Önceliği
- `ptt/src/bark-patterns.js:180`: `const pattern = nativeBark[settings.species] === type ? settings.species : type`
- **`case 'paper':` genel kabuk kolu upstream'de YOK!** Yalnızca `nativeBark[species] === 'paper'` olan 4 tür (`Silver Birch`, `Paper Birch`, `River Birch`, `Mountain Birch`) `bark-patterns.js:328-367` kabuk desenini alır.
- `Downy Birch`, `Gray Birch`, `Erman’s Birch` ve `Heart-leaved Paper Birch` `nativeBark` tablosunda olmadığı için upstream'de `default: if (!shelled.has('paper')) return` yoluna düşüp kabuk rölyef/leke yapısını **hiç uygulamaz** (C++ portunda genel `paper` varsayılanı isteniyorsa upstream farkı olarak bilinçli karar gerekir; birebir parite için `nativeBark` önceliği korunmalıdır).
- Ayrıca `grow.js:240`: `bands = (p.barkType === 'paper' || p.barkType === 'ringed')` tüm `paper` kabuklarda yatay bant desteğini açar.
- *(Not: `Himalayan Birch` için `rules.js:1332` `barkType: 'paper'` iken `bark-patterns.js:64` `nativeBark` girdisi `'scroll'` olduğu için o da aynı düşüşü yaşar.)*

### 2.3. Unicode İşareti — `Erman’s Birch`
- Tam katalog adı: `Erman’s Birch` — index `5` karakteri ASCII kesme işareti (`'`) değil, **`U+2019` (`’` RIGHT SINGLE QUOTATION MARK)**!
- IPC/script/C++ eşleştirme ve dosya slug üretiminde (`erman_s_birch`) UTF-8 birebir korunmalıdır.

---

## 3. 640 Eksik Ağaç Taraması

`speciesCatalog.filter(s => s.isTree)` toplam **706** benzersiz ağaç; canlı `treeProfiles[]` (**66**, 14 yerel bitki hariç) ile kesişim **66**, `liveNotInIsTree = []`, eksik **640**.

### Mevcut Üreticilere Doğrudan Uygun (`clean = 0 özel bayrak`) — **35 Tür**
| Aile | Eksik Toplam | Temiz (`clean`) | Aday Türler |
|---|---:|---:|---|
| `oval/smooth` | 21 | **12** | `Breadfruit`, `Giant Yellow Fig`, `Grey Alder`, `Japanese Blue Oak`, `Japanese Hornbeam`, `Karaka`, `Oriental Hackberry`, `South American Sapote`, `White Alder`, `White Beam`, `White Stinkwood`, `Wild Fig` |
| `oval/furrowed` | 19 | **12** | `Camphor Tree`, `Cariniana legalis`, `Chinese Tallow Tree`, `Fremont Cottonwood`, `Grey Willow`, `Japanese Elm`, `Japanese Linden`, `Large-leaved Lime`, `Lombardy`, `Sal`, `Silver Lime`, `Water Tupelo` |
| `compound/furrowed` | 16 | **5** | `African Locust Bean`, `Camel Thorn`, `Pacara Earpod Tree`, `Parapiptadenia rigida`, `Velvet Mesquite` |
| `compound/plate` | 8 | **4** | `Hanging Pod Tree`, `Hymenaea stigonocarpa`, `Kentucky Coffeetree`, `Red Angelim` |
| `pine/furrowed` | 11 | **2** | `Chir Pine`, `Rocky Mountain Bristlecone Pine` |

### En Büyük Yeni Aile Adayları (`missing_trees_scan.json` içinden)
- `frond/ringed`: 25 toplam / **15 temiz** (palmiye `frond` + `ringed` gerekir)
- `bloom/furrowed`: 16 toplam / **8 temiz**
- `oval/shaggy`: 10 toplam / **8 temiz**
- `oval/block`: 13 toplam / **8 temiz**
- `oval/lenticel`: 13 toplam / **7 temiz**
- `lance/furrowed`: 10 toplam / **7 temiz**
- `oval/plate`: 14 toplam / **6 temiz**
- `oval/mottled`: 13 toplam / **6 temiz**
- `oval/fine`: 11 toplam / **6 temiz**
- `compound/fine`: 10 toplam / **6 temiz**

*(Ortak çekirdek, katalog, UI, üretilen `.inl` ve testlere dokunulmadı.)*
