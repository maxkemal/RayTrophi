# Parti 29–33 Toplu Teslim Raporu (`VEG_AG29_33`)

> **Durum:** Tamamlandı — **`24–33` birleşimi `609 / 609`**, **`dupes = 0`**, **`missing = 0`**, **`extra = 0`**, **`totalErrors = 0`** (2026-12-22).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kaynak döküm:** [missing_v2.json](../../tests/vegetation_fixtures/missing_v2/missing_v2.json) (Parti 23 — tarihsel olarak dokunulmadı).
> **Betikler:** [scripts/vegetation/ag29_33/](../../scripts/vegetation/ag29_33/) (`partition.mjs`, `run_batch.mjs`).

---

## 1. Parti Özeti (`29–33` = **476** tür; `24–33` = **609 / 609**)

| Parti | Dizin | Tür | Hazır (`ready`) | Bekleyen | Hata | Öne Çıkanlar |
|---|---|---:|---:|---:|---:|---|
| **29** | [ready35/](../../tests/vegetation_fixtures/ready35/manifest.json) | **35** | **35** | 0 | 0 | `43 − 8` doğrudan uyumlu aday |
| **30** | [bark_only/](../../tests/vegetation_fixtures/bark_only/manifest.json) | **100** | 0 | 100 | 0 | `96/100` genel kabuk; `4` `nativeBark` özel |
| **31** | [arrangement/](../../tests/vegetation_fixtures/arrangement/manifest.json) | **75** | 0 | 75 | 0 | `opposite`/`whorled` + `African Tulip Tree` RNG izi |
| **32** | [custom_growth/](../../tests/vegetation_fixtures/custom_growth/manifest.json) | **97** | 0 | 97 | 0 | `grow.js` özel büyüme dalları |
| **33** | [remaining_refs/](../../tests/vegetation_fixtures/remaining_refs/manifest.json) | **169** | 0 | 169 | 0 | Kalan tüm adaylar |
| **Toplam (29–33)** | — | **476** | **35** | **441** | **0** | `seed 1 → 7 → 42` (`1428/1428` çıktı) |

### Birleşim Denetimi (`24–28` ∪ `29–33` vs `missing_v2.json`)
- `target = 609`
- `union = 609` (`24–28: 133` + `29–33: 476`)
- `dupes = 0`, `missing = 0`, `extra = 0`, `totalErrors = 0`

---

## 2. Parti Bazlı Dağılımlar

### Parti 30 (`bark_only`, 100 tür)
- En büyük tek-engel kabuk kümeleri:
  `shaggy` (`18`), `fine` (`10`), `scroll` (`10`), `cork` (`10`), `box` (`7`), `block` (`7`), `ribbon` (`6`), `mottled` (`5`), `stringybark` (`5`), `spotted` (`5`), `satin` (`4`), `diamond` (`3`), `ironbark` (`3`), `lenticel` (`2`), `fibrous` (`2`), `scribbly` (`1`), `lace` (`1`), `paper_missing_generic` (`1`).
- **`nativeBark != null` özel dal (yalnız 4/100 tür):** `Eastern Cottonwood`, `Lancewood`, `Scribbly Gum`, `Tibetan Cherry`. Kalan **`96/100`** tür genel kabuk desenleriyle doğrudan açılabilir.

### Parti 31 (`arrangement`, 75 tür)
- En büyük aileler: `maple/furrowed` (5), `bloom/furrowed` (5), `oval/reticulate` (4), `maple/smooth` (4), `maple/plate` (4), `compound/diamond` (4), `oval/furrowed` (3), `palmate/plate` (3), `maple/shaggy` (3), `bloom/plate` (2).
- **RNG iz örneği:** `African Tulip Tree` (`seed1.rng_order.json`, **`streams=7, limbs=1162`**).

### Parti 32 (`custom_growth`, 97 tür)
- En büyük aileler: `needle/fibrous` (7), `needle/scaly` (7), `palmate/smooth` (4), `oval/smooth` (4), `compound/furrowed` (4), `oval/furrowed` (3), `pleated/ringed` (3), `lance/spotted` (3), `compound/scroll` (2), `lance/plate` (2).

### Parti 33 (`remaining_refs`, 169 tür)
- Başlıca ilk engeller: `shape:bloom` (30), `conifer:non_spruce_needle` (19), `shape:scale` (11), `shape:palmate` (11), `organ:flower` (9), `shape:maple` (7), `shape:raceme` (7), `shape:citrus` (6), `shape:frond` (6), `shape:apple` (5), `shape:round` (5), `shape:pleated` (4).

---

*(Büyük ham görsel/mesh/atlas ikilisi eklenmedi; geçici dosyalar temizlendi. Katalog, C++ tabloları, eski taramalar, testler, Edit Mesh ve Water değiştirilmedi.)*
