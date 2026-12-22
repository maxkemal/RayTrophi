# Parti 34–45 Teslim ve Denetim Raporu (`VEG_AG34_45`)

> **Durum:** Tamamlandı — **`PASS = true`**, **`1.052` ağaç dışı + `511` ağaç = `1.563` benzersiz kaynak ID**, **`0` tekrar**, **`0` doğrulama hatası** (2026-12-22).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kilitli taban:** `195` canlı ağaç (`PttRecipePresets.inl`) + `14` yerel ağaç dışı bitki (`PlantCatalog.cpp`).
> **Betikler:** [scripts/vegetation/ag34_45/](../../scripts/vegetation/ag34_45/) (`common.mjs`, `run_non_tree.mjs`, `run_43_australian.mjs`, `run_44_trees.mjs`, `run_45_audit.mjs`).
> **Çıktılar:** [tests/vegetation_fixtures/ag34_45/](../../tests/vegetation_fixtures/ag34_45/) (`34/` … `45/`).

---

## 1. Parti Özeti (`34–45`)

| Parti | Adet | Kapsam | `exact` | `approx` | `pending` | Doğrulama Hatası |
|---|---:|---|---:|---:|---:|---:|
| **34** | **1 döküm** | Kilitli `plan34_45.mjs --json` manifest (`1.563` ID, BOM temiz) | — | — | — | 0 |
| **35** | **127** | Çim (`grass`) | 0 | **20** | 107 | 0 |
| **36** | **188** | Çiçek (`flower`, ilk yarı) | 0 | **24** | 164 | 0 |
| **37** | **188** | Çiçek (`flower`, ikinci yarı; **`Daisy` çakışması**) | 0 | **16** | 172 | 0 |
| **38** | **223** | Çalı (`shrub`) | 0 | **20** | 203 | 0 |
| **39** | **61** | Eğrelti (`19`) + tarım (`42`; **`Lady Fern` çakışması**) | 0 | **8** | 53 | 0 |
| **40** | **114** | `cactus`, `succulent`, `bamboo`, `tropical` | 0 | 0 | 114 | 0 |
| **41** | **83** | `moss`, `marine`, `aquatic`, `climber`, `epiphyte`, `liverwort`, `marsh` | 0 | 0 | 83 | 0 |
| **42** | **68** | `scrub`, `herb`, `plantation`, `ornamental`, `carnivorous`, `berry` | 0 | 0 | 68 | 0 |
| **43** | **66** | Avustralya taçları (`37` Parti 30 + `29` diğer; `19` ayrı taç modeli, **`66/66`** fixture bağlı; `Blackwood` hariç) | — | — | — | 0 |
| **44** | **445** | Diğer ağaçlar (195-ağaç canlı C++ yeteneğine göre yeniden sınıflama: **`41` hazır**, `404` engelli, **`445/445`** fixture bağlı) | — | — | — | 0 |
| **45** | **1 denetim** | Birleşim `1.052 + 511 = 1.563`, `dupes=0`, `valErr=0`, `checksPass=true` | 0 | **88** | 964 | 0 |

- **İlk teslim hedefi birebir tuttu (renk-klonu yok, `PlantCatalog.cpp` sınır doğrulayıcısı `0` hata):**
  **`20` çim + `24` çiçek (ilk yarı; +`16` ikinci yarı = `40`) + `20` çalı + `8` eğrelti = `88` geçerli `approx_presets.jsonl`.**
- Tüm `approx` önayarlar ayrı `approx_presets.jsonl` dosyalarında tutulur; birebir upstream paritesi olmadığı için `presets.jsonl` boş bırakılmıştır.

---

## 2. Ad Çakışmaları (`Daisy`, `Lady Fern`)

Mevcut RTP adları değiştirilmeden iki kayıt da korunmuştur:

| `sourceId` | Ad | Botanik Ad | `kind` | Önerilen Yeni Anahtar |
|---:|---|---|---|---|
| **`1684`** | `Daisy` | *Bellis perennis* | `flower` | `flower:1684` |
| **`420`** | `Lady Fern` | *Athyrium filix-femina* | `fern` | `fern:420` |

---

## 3. Parti 43 (`australianCrowns`, `66` + `Blackwood` Denetim)

- **`37` Parti 30 (`bark_only`) + `29` diğer = `66` ağaç** (`crown_models.json`: **`19`** ayrı taç modeli).
- **`Blackwood`** (`blackwood_audit.json`) yalnız denetim örneği olarak kaydedildi, **`66` sayısına dahil edilmedi**.
- Tüm **`66/66`** ağaç için mevcut tarihsel fixture yolları bağlandı; hiçbir eski fixture yeniden üretilmedi.

---

## 4. Parti 44 (`445` Ağaç — Güncel 195-Ağaç C++ Yeniden Sınıflaması)

`PttBark.cpp` içindeki **16 canlı kabuk tipi** (`furrowed`, `plate`, `reticulate`, `smooth`, `scaly`, `paper`, `block`, `fine`, `mottled`, `scroll`, `fibrous`, `satin`, `lenticel`, `diamond`, `cork`, `shaggy`) ile **`41` tür** doğrudan katalog bağlantısına hazır çıktı:

- `oval/block`: **8**, `oval/lenticel`: **7**, `oval/fine`: **6**, `oval/mottled`: **5**, `pine/block`: **3**, `oak/cork`: **2**, `lance/furrowed`: **2**, `oak/plate`: **2**, `oval/diamond`: **1**, `compound/shaggy`: **1**, `lance/fine`: **1**, `compound/smooth`: **1**, `lance/plate`: **1**, `compound/reticulate`: **1**.
- Tüm **`445/445`** ağaç için mevcut tarihsel fixture yolları bağlandı.

---

## 5. Parti 45 — Birbirinden Ayrık İlk 10 Motor İşi (Tekrar Sayım Yok)

Her bekleyen/engelli kayıt **tam olarak bir** birincil işe atanmıştır:

| # | Motor İşi | Kazanım (`+tür`) | Örnek Tür | Parti |
|---:|---|---:|---|---|
| 1 | `native_expand:flower` | **+336** | `Pigface` | 36 |
| 2 | `native_expand:shrub` | **+203** | `Blue Blossom` | 38 |
| 3 | `native_expand:grass` | **+107** | `Big Bluestem` | 35 |
| 4 | `australian_crown_scaffold_port` | **+66** | `Jarrah` | 43 |
| 5 | `new_generator:succulent` | **+51** | `Century Plant` | 40 |
| 6 | `tree:shape:bloom` | **+45** | `Cherry Bloom` | 44 |
| 7 | `new_generator:crop` | **+42** | `Bread Wheat` | 39 |
| 8 | `tree_ready_195_catalog_wiring` | **+41** | `Small-leaved Lime` | 44 |
| 9 | `new_generator:epiphyte` | **+38** | `White Moth Orchid` | 41 |
| 10 | `new_generator:herb` | **+37** | `Arctic Willow` | 42 |

*(Ağaç dışı ailelerde `LOD` / `rüzgâr ağırlıkları` yerel `GrassTuft`, `FlowerGenerator`, `ShrubGenerator`, `FernGenerator` için desteklenir; `seasonDay` ve `kar/yağmur` yüzey boyaması öneri olarak işaretlenmiştir. C++, shader, UI, mevcut katalog ve tarihsel fixture'lar değiştirilmedi; Studio açılmadı, Windows derlemesi ve dış yayın yapılmadı.)*
