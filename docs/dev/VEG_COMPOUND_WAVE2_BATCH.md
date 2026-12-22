# `compound/furrowed` İkinci Dalga ve Upstream Referans (Parti 13 — `compound_wave2`)

> **Durum:** Çevrimdışı referans paketi hazır (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kapsam:** Mevcut `compound/furrowed` pilotları (`Carob`, `Neem`) **hariç** ilk 4 temiz tür (**4 tür × 3 seed = 12 çıktı + enstrümanlı RNG sırası**). `Ptt*`, UI ve ortak katalog değiştirilmedi.
> **Üretim betiği:** [export_compound_wave2.mjs](../../scripts/vegetation/export_compound_wave2.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/compound_wave2/manifest.json)

---

## 1. Upstream Dosya / Satır Haritası

| Konu | Upstream Dosya / Satır | Ayrıntı |
|---|---|---|
| Varsayılanlar | `ptt/src/foliage.js:394-397` | `profile.pairs ??= 6`, `profile.terminal ??= true` |
| Bileşik yerleşim | `ptt/src/foliage.js:428-515` | `broadleafSpray(profile, x, v, side, variant, out)` |
| Sıra / aralık | `ptt/src/foliage.js:445-447` | `start`, `end`, `pitch` (`pairs === 1` → `start=0.334, pitch=0.45`) |
| Orta eksen (rachis) | `ptt/src/foliage.js:459` | `x < 0.024 && v > 0.003 && v < end + (terminal ? 0.15 : 0.023 + pitch * stagger * 0.5)` |
| Uç yaprakçık | `ptt/src/foliage.js:460-467` | `tipBase`, `apex`, `terminalWidth`, `tip` |
| Yanal yaprakçık ve sap | `ptt/src/foliage.js:503-511` | `stalk = profile.petiolule ?? 0`, `blade`, `width` (`butterfly ? 0.62 : 0.427`), `lateral = d < width * edge \|\| (t < stalk && d < 0.026)` |
| Atlas yönlendirme | `ptt/src/maps.js:874-882` | `p.shape === 'compound'` → `leaflet(profile, x, v, side, variant, sample)` |
| Atlas şeffaf kenar | `ptt/src/maps.js:904` | `u < 2/n \|\| u > 1 - 2/n \|\| v <= 0 \|\| v >= 1` |
| Kart genişliği | `ptt/src/grow.js:1105` | `compound: 0.41` |
| Kart geometrisi & UV | `ptt/src/grow.js:1350-1402` | UV paketleme (`1388-1394`): `u = ((variant%2) + 0.5 + x*0.495)*0.5`, `v = (floor(variant/2) + 0.005 + y*0.99)*0.5` |
| **`forkStart` / `begin` düzeltmesi** | `ptt/src/grow.js:2305-2325` | `0.61` (emergent liste), `0.5` (`umbrella/willow/baobab/poinciana/blackPine`), **`0.35` (yalnız `oak/gum/olive/banyan`)**, **`0.17` (genel varsayılan — `compound` ve `oval` dahil!)** |

## 2. Seçilen 4 Temiz Tür ve Seed `1 / 7 / 42` Özetleri

| Tür | `pairs` | `terminal` | `width` | RNG Akış / Çekiş (seed 1) | Dal (seed 1) | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) | Özel Dal / Not |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| **Mopane** | 1 | `false` | 0.580 | `7` / `190269` | 751 | 13820 / 92656 | 13945 / 93476 | 13773 / 92788 | `pairs=1` + `butterfly=true` (`foliage.js:445,508`) |
| **Sweet Thorn** | 4 | `false` | 0.390 | `7` / `176407` | 808 | 11955 / 87596 | 11983 / 87708 | 12150 / 88216 | Temiz çift tüysü (`terminal=false`) |
| **Indian Rosewood** | 2 | `true` | 0.510 | `7` / `176557` | 751 | 12106 / 85800 | 11991 / 85660 | 11895 / 85276 | Açık sap `petiolule=0.14` (`foliage.js:505`) |
| **Wild Plum** | 5 | `true` | 0.374 | `7` / `275533` | 1162 | 23531 / 145676 | 23680 / 146272 | 23439 / 145308 | Temiz tek tüysü (`terminal=true`) |

*(Tüm dizinlerde `tests/vegetation_fixtures/compound_wave2/<slug>/`: `<slug>.profile.json`, `<slug>_leaf_atlas_ref.json`, `<slug>_seed1.rng_order.json`, `<slug>_seed{1,7,42}.{recipe,summary}.json`.)*
