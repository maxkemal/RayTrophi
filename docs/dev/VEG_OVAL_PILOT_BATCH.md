# `oval/furrowed` ve `oval/smooth` Pilot Paketi (Parti 6)

> **Durum:** Çevrimdışı referans paketi hazır (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kapsam:** `oval/furrowed` (25) ve `oval/smooth` (27) olmak üzere toplam **52 ağaç** denetlendi; her iki aileden ikişer temiz pilot ayrıldı. Ortak katalog, UI, üretilen `.inl` ve çekirdek dosyalara dokunulmadı.
> **Üretim betiği:** [export_oval_pilots.mjs](../../scripts/vegetation/export_oval_pilots.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/oval_candidates/manifest.json)

---

## 1. Seçilen Pilotlar (4 Tür)

| Tür | Aile | `margin` | `width` | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) |
|---|---|---|---:|---:|---:|---:|
| **American Basswood** | `oval/furrowed` | `native` | 0.416 | 18348 / 123568 | 18416 / 123840 | 18446 / 123800 |
| **Siberian Elm** | `oval/furrowed` | `serrate` | 0.249 | 11063 / 85116 | 11056 / 85088 | 11088 / 85216 |
| **Japanese Beech** | `oval/smooth` | `native` | 0.321 | 21518 / 137624 | 21385 / 137092 | 21385 / 137092 |
| **American Beech** | `oval/smooth` | `serrate` | 0.314 | 29954 / 182568 | 29904 / 182528 | 29878 / 182264 |

*(Özel dikkat: `Japanese Beech` seed 7 ve 42'de farklı `summary.json` / konum özetlerine rağmen aynı toplam üçgen/yaprak sayısını (`21385 / 137092`) üretiyor — tam SHA-256 doğrulaması için `<slug>_seed{1,7,42}.summary.json` kullanılmalı.)*

## 2. Özel Yollar ve Engeller (52 Adayın Tamamı)

| Aile | Toplam | Doğrudan temiz | `arrangement="opposite"` | `organ="flower"` | `grow.js` özel kol | `non-ASCII` |
|---|---:|---:|---:|---:|---:|---:|
| `oval/furrowed` | 25 | **18** | 1 (`Chilean Laurel`) | 1 (`Tree Fuchsia`, +opposite) | 4 (`Argan Tree`, `Brazil Nut Tree`, `Red Mangrove`, `Rhizophora racemosa`) | 1 (`Raulí`) |
| `oval/smooth` | 27 | **18** | 1 (`Arjun Tree`) | 3 (`Kobushi Magnolia`, `Orchid Tree`, `Star Magnolia`) | 4 (`European Beech`, `European Hornbeam`, `Indian Banyan`, `Moreton Bay Fig`) | 1 (`Winter’s Bark`) |

- **`spire`, `tiers` ve `habit != "natural"` engeli her iki ailede de 0 / 52.**
- **`oval/furrowed`** yalnız mevcut `furrowed` kabuk + yeni ortak `shape="oval"` yaprak atlası ile **18–19 ağacı** açar.
- **`oval/smooth`** ise ek olarak `barkType="smooth"` desteğiyle **18–19 ağacı** daha (toplam **36–38 ağaç**) açar.
