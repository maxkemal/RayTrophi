# `compound/furrowed` ve `compound/plate` Pilot Paketi (Parti 5)

> **Durum:** Çevrimdışı referans paketi hazır (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kapsam:** `AJAN_KOORDINASYON.md` §4'teki Codex **Parti 5** isteği doğrultusunda her iki aileden ikişer temiz pilot seçildi; ortak katalog, UI, üretilen `.inl` ve çekirdek dosyalara dokunulmadı.
> **Üretim betiği:** [export_compound_pilots.mjs](../../scripts/vegetation/export_compound_pilots.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/compound_candidates/manifest.json)

---

## 1. Seçilen Pilotlar (4 Tür)

| Tür | Aile | `pairs` | `terminal` | `width` | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) |
|---|---|---:|---|---:|---:|---:|---:|
| **Carob** | `compound/furrowed` | 4 | `false` | 0.465 | 18362 / 117384 | 18421 / 117620 | 18404 / 117392 |
| **Neem** | `compound/furrowed` | 6 | `true` | 0.390 | 20849 / 131492 | 20802 / 131304 | 20803 / 131308 |
| **Chinese Pistache** | `compound/plate` | 6 | `false` | 0.335 | 16204 / 108752 | 16268 / 109008 | 16087 / 108284 |
| **African Blackwood** | `compound/plate` | 5 | `true` | 0.313 | 11215 / 79900 | 11353 / 80612 | 11300 / 80400 |

Bu dört pilot tek seferde hem `furrowed` hem `plate` kabuk yolunu, hem `terminal=true` (tek tüysü) hem `terminal=false` (çift tüysü) yaprak atlaslarını kapsar.

Her pilot dizininde (`tests/vegetation_fixtures/compound_candidates/<slug>/`):
- `<slug>.profile.json` (`crownForm`, `compoundLeaf`, `bark`, `eligibility`, `recipeDefaults`)
- `<slug>_leaf_atlas_ref.json` (atlas boyutu, `pairs`/`terminal`/`width`, `summaryMaps` referansı; tam `leaf.{albedo,normal,orm}` SHA-256 özetleri `<slug>_seed1.summary.json` içinde)
- `<slug>_seed{1,7,42}.{recipe,summary}.json`

## 2. Özel Yollar ve Engeller (47 Adayın Tamamı)

| Aile | Toplam | Doğrudan temiz | `arrangement="opposite"` | `organ="flower"` | `grow.js` özel kol | `non-ASCII` |
|---|---:|---:|---:|---:|---:|---:|
| `compound/furrowed` | 30 | **19** | 2 (`Boxelder`, `Narrow-leaved Ash`) | 4 (`Black Locust`, `Golden Rain Tree`, `Japanese Pagoda Tree`, `Silky Oak`) | 4 (`Flat-top Acacia`, `Ghaf Tree`, `Guanacaste`, `Hingot`) | 1 (`Baron’s Rosewood`) |
| `compound/plate` | 17 | **13** | 2 (`Black Ash`, `Sausage Tree`) | 1 (`Indian Laburnum`) | 1 (`Marula`) | 0 |

- **`spire`, `tiers`, `pinnae` ve `habit != "natural"` engeli her iki ailede de 0 / 47.**
- Dolayısıyla tek bir ortak `shape="compound"` atlas boyayıcısı + mevcut `CrownForm` ile **`32` temiz tür** (`+4 opposite` ile **36 tür**) hiçbir tür-özel `if` olmadan açılabilir.
