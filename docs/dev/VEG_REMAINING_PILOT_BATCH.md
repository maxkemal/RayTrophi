# Kalan 5 Aile Pilot Paketi (Parti 7)

> **Durum:** Çevrimdışı referans paketi hazır (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kapsam:** Kalan 5 yüksek getirili aile (`pine/furrowed`, `oval/plate`, `oval/block`, `frond/ringed`, `needle/scaly` — toplam **85 ağaç**) denetlendi; her aileden ikişer pilot ayrıldı (**10 pilot × 3 seed = 30 çıktı**). Ortak katalog, UI, üretilen `.inl` ve çekirdek dosyalara dokunulmadı.
> **Üretim betiği:** [export_remaining_pilots.mjs](../../scripts/vegetation/export_remaining_pilots.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/remaining_candidates/manifest.json)

---

## 1. Seçilen Pilotlar (10 Tür)

| Tür | Aile | `margin` | `width` | `spire` / `tiers` | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) |
|---|---|---|---:|---|---:|---:|---:|
| **Gray Pine** | `pine/furrowed` | `native` | 0.460 | `false` / 0 | 9847 / 76476 | 10002 / 76936 | 9895 / 76668 |
| **Two-needle Pinyon** | `pine/furrowed` | `native` | 0.284 | `false` / 0 | 19469 / 121812 | 19622 / 122264 | 19741 / 122260 |
| **Chestnut Oak** | `oval/plate` | `native` | 0.268 | `false` / 0 | 17961 / 115780 | 18059 / 116172 | 18064 / 116192 |
| **Kermes Oak** | `oval/plate` | `spiny` | 0.272 | `false` / 0 | 14700 / 101392 | 14831 / 101756 | 14732 / 101680 |
| **Southern Live Oak** | `oval/block` | `native` | 0.239 | `false` / 0 | 19633 / 126628 | 19323 / 125388 | 19407 / 125724 |
| **Portuguese Oak** | `oval/block` | `serrate` | 0.217 | `false` / 0 | 13150 / 98968 | 13103 / 98940 | 13186 / 99272 |
| **Queen Palm** | `frond/ringed` | `native` | 0.038 | `false` / 0 | 2888 / 27900 | 2888 / 27900 | 2888 / 27900 |
| **Geonoma undata** | `frond/ringed` | `native` | 0.139 | `false` / 0 | 814 / 17140 | 814 / 17140 | 814 / 17140 |
| **Sitka Spruce** | `needle/scaly` | `native` | 0.380 | `true` / 0 | 14672 / 154256 | 14722 / 154456 | 14725 / 154468 |
| **White Spruce** | `needle/scaly` | `native` | 0.361 | `true` / 15 | 24105 / 190520 | 24086 / 190444 | 24057 / 190488 |

Her pilot dizininde (`tests/vegetation_fixtures/remaining_candidates/<slug>/`):
- `<slug>.profile.json` (`eligibility`, `crownForm`, `leafProfile`, `bark`, `recipeDefaults`)
- `<slug>_leaf_atlas_ref.json` (atlas boyutu, `margin`, `width`, `summaryMaps` referansı)
- `<slug>_seed{1,7,42}.{recipe,summary}.json`

*(Not: `frond/ringed` pilotları olan `Queen Palm` ve `Geonoma undata` her üç seed'de aynı yaprak/üçgen toplamını üretiyor; konum/özet karşılaştırmaları için `summary.json` SHA-256 alanları kullanılmalı.)*

## 2. Özel Yollar ve Engeller (85 Adayın Tamamı)

| Aile | Toplam | Doğrudan temiz | `spire` | `tiers>0` | `opposite` | `organ≠native` | `grow.js` özel kol | `branchlet` | `non-ASCII` | Not |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`pine/furrowed`** | 13 | **4** | 4 | 5 | 0 | 4 (`cone`) | 3 | 1 | 0 | Mevcut `pine` + `furrowed` ile **hemen hazır** |
| **`oval/plate`** | 16 | **8** | 2 | 3 | 3 | 3 (`flower`) | 1 | 0 | 0 | Ortak `shape="oval"` + mevcut `plate` yeterli |
| **`oval/block`** | 15 | **10** | 0 | 0 | 2 | 1 (`fruit`) | 2 | 0 | 0 | Ortak `shape="oval"` + yeni `barkType="block"` ister |
| **`frond/ringed`** | 25 | **15** | 0 | 0 | 0 | 0 | 8 | 0 | 2 | Yeni `shape="frond"` + `barkType="ringed"` ister |
| **`needle/scaly`** | 16 | **0** | 10 | 8 | 0 | 0 | 7 | 6 | 0 | Tamamı konifer: `spire`/`tiers` + `scaly` + `needle` ister |

*(Önemli ayrıntı: `r.branchCards` temiz türlerin hepsinde string `"off"` değerindedir — JS doğruluk kontrolünde `"off"` dışlanmalıdır.)*

## 3. Entegrasyon Sırası Önerisi

1. **`pine/furrowed` (4 temiz):** Yeni kabuk veya yaprak şekli gerekmez; doğrudan `Gray Pine`, `Two-needle Pinyon`, `Rocky Mountain Bristlecone Pine`, `Chir Pine` açılabilir.
2. **`oval/plate` (8 temiz):** Parti 6'daki ortak `shape="oval"` atlas boyayıcısı ile ek kabuk işi olmadan açılır.
3. **`oval/block` (10 temiz):** `barkType="block"` eklendiğinde açılır (`0 spire`, `0 tiers`).
4. **`frond/ringed` (15 temiz):** `shape="frond"` + `barkType="ringed"` ile palmiye ailesi açılır.
5. **`needle/scaly` (0 doğrudan temiz):** `Sitka Spruce` (`spire`, `tiers=0`, `branchlet=false`) ve `White Spruce` (`spire`, `tiers=15`, `branchlet=false`) ileride konifer `spire`/`tiers` + `scaly` desteği için referans fixture olarak hazır.

## 4. Upstream `createMeshLOD` Notu

Upstream `ptt/src/lod.js` içinde `createMeshLOD(tree, factor)` ve `planTreeLODs` mevcuttur (`rig.js` tarafından da kullanılıyor). İstenirse bir sonraki adımda bu pilotlar için ayrı `lod_measurements` fixture'ı altında üçgen ve siluet ölçüm girdileri üretilebilir.
