# Palmiye Taç Ölçümleri — Parti 58 / P1 (`VEG_PALM_CROWNS`)

> **Durum:** Tamamlandı — `EXIT=0`, iki bağımsız koşu **bit-aynı JSON** (`run1 === run2`) (2026-12-22).
> **Sabit Upstream:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (`v2.20.0`, `three 0.187.0`).
> **Betik:** [export_palm_crowns.mjs](../../scripts/vegetation/export_palm_crowns.mjs) (kontrol: `node scripts/vegetation/check_palm_profiles.mjs`).

## Çalıştırma Komutu

```powershell
$node = "C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Microsoft\VisualStudio\NodeJs\node.exe"
& $node scripts/vegetation/export_palm_crowns.mjs
```

*(JSON `stdout`'a verilir; geometri ve RNG akışı değiştirilmez; `leaves` sayacı sap sayısı olarak kullanılmaz.)*

---

## 1. `Canary Island Date Palm` (`featherFrond`, `src/plants/fronds.js:20,32-75` + `src/grow.js:2070-2072`)

- **Birim:** metre (`+Y`).
- **Sap sayısı (`recipe.branches`):** **`54`** (tümü yeşil; kurumuş etek `0`).
- **Yaprakçık yapısı:** **`86` çift / sap** (`172` yaprakçık / sap); `54 × 172 = 9.288` (`g.leaves = 9.288` — tam eşleşme).
- **Üçgen sayıları (3 tohumda sabit):** `woodTriangles = 48.512`, `foliageTriangles = 37.152`.

| Tohum | Gövde Taban Merkezi (m) | Gövde Tepe Merkezi (m) | Taç Çapı max (m) | Sap Başlangıç Y | Yaprak Y Zarfı (m) |
|---:|---|---|---:|---|---|
| **1** | `[-0.0031, 0.0022, 0.0639]` | `[1.0533, 10.8049, 0.2154]` | `9.8767` | `null` *(aşağıya bkz.)* | `[2.2482, 11.0416]` |
| **7** | `[0.0121, 0.0025, -0.0098]` | `[-0.8424, 10.9011, 0.7407]` | `10.2219` | `null` | `[2.3966, 11.1333]` |
| **42** | `[0.0261, 0.0025, 0.0710]` | `[-0.5820, 10.9935, 1.1433]` | `9.8268` | `null` | `[1.7432, 11.1993]` |

---

## 2. `California Fan Palm` (`fanPalm`, `curvedFans`, `fanBlade`, `src/grow.js:1156,1162,1982-2025`)

- **Birim:** metre (`+Y`).
- **Sap sayısı (`recipe.branches`):** **`55`**.
- **Kurumuş etek ayrımı (`src/grow.js:1987-1988`):** `skirt = 0.302` (`habit !== 'pruned'`), **`17` kuru etek sapı**, **`38` canlı yeşil sap**.
- **Yelpaze yapısı (`grow.js:1160`):** `ribs = 48` (balanced mod; high `96`), `fingers = 21`, `split = 0.3`.
- **Neden `leaves = 53 != stalks = 55`?** `grow.js:2012` `if (rankSample < p.density / 1.8)` koşulu 2 sapta yelpaze bıçağını atlar; bu yüzden `leaves` sap sayısı **değildir**.
- **Üçgen sayıları (3 tohumda sabit):** `woodTriangles = 16.436`, `foliageTriangles = 25.440`.

| Tohum | Gövde Taban Merkezi (m) | Gövde Tepe Merkezi (m) | Taç Çapı max (m) | Sap Başlangıç Y | Yaprak Y Zarfı (m) |
|---:|---|---|---:|---|---|
| **1** | `[0.0533, 0.0053, 0.0942]` | `[-0.2346, 12.8690, -0.2544]` | `6.4931` | `null` *(aşağıya bkz.)* | `[6.3631, 14.1355]` |
| **7** | `[0.0065, 0.0054, -0.0143]` | `[-0.1027, 12.9121, -0.0838]` | `6.5519` | `null` | `[6.4880, 14.1862]` |
| **42** | `[0.0094, 0.0055, 0.0487]` | `[0.0977, 12.8451, -0.1255]` | `6.2555` | `null` | `[6.1820, 14.1207]` |

---

## 3. Ölçülemeyen Alan ve Gerekçesi
- **`stalkStartYMinMax: null`:** Sabit checkout (`3f0e5cf`) değiştirilmeden her sapın tam `origin.y` ve `tip.y` değerleri `grow.js` içindeki yerel `limb()` kancası olmadan ayrıştırılamıyor; genel taç zarfı `stalkTipYMinMax` (`foliageBounds.y`) olarak raporlandı.
