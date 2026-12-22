# `oval/furrowed` ve `oval/smooth` İkinci Dalga (Parti 12 — `oval_wave2`)

> **Durum:** Çevrimdışı referans paketi hazır (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kapsam:** Mevcut 4 `oval` pilotu (`American Basswood`, `Siberian Elm`, `Japanese Beech`, `American Beech`) ve söğütler (`Weeping Willow`, `Grey Willow`) **hariç** her iki aileden dörder temiz tür (**8 tür × 3 seed = 24 çıktı**). Katalog, `Ptt*`, UI ve çekirdek dosyalara dokunulmadı.
> **Üretim betiği:** [export_oval_wave2.mjs](../../scripts/vegetation/export_oval_wave2.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/oval_wave2/manifest.json)

---

## 1. Seçilen Türler ve Seed `1 / 7 / 42` Özetleri

| Tür | Aile | `margin` | `width` | Boy (m) | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) | Sapma / Not |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Sawtooth Oak** | `oval/furrowed` | `serrate` | 0.182 | 18 | 20709 / 133012 | 20428 / 131888 | 20491 / 131980 | `forkStart=null`, `margin=serrate` |
| **Fiddle-leaf Fig** | `oval/furrowed` | `wavy` | 0.345 | 13 | 9343 / 71452 | 9390 / 71800 | 9252 / 71088 | `forkStart=null`, `margin=wavy`, `fold=0.17, cup=0.21` |
| **Balsam Poplar** | `oval/furrowed` | `native` | 0.314 | 30 | 18782 / 127384 | 18813 / 127508 | 18923 / 127948 | `forkStart=null` |
| **Wych Elm** | `oval/furrowed` | `native` | 0.373 | 22 | 19285 / 126420 | 19302 / 126328 | 19284 / 126416 | `forkStart=null` |
| **English Holly** | `oval/smooth` | `spiny` | 0.294 | 7.6 | 24751 / 149148 | 24916 / 149968 | 24785 / 149444 | `forkStart=null`, `margin=spiny`, `smooth` kabuk |
| **Red Alder** | `oval/smooth` | `serrate` | 0.332 | 23 | 17841 / 121380 | 17875 / 121516 | 17980 / 122096 | `forkStart=null`, `margin=serrate`, `smooth` kabuk |
| **American Hornbeam** | `oval/smooth` | `native` | 0.289 | 9 | 12969 / 90852 | 13104 / 91392 | 13028 / 90928 | `forkStart=null`, `smooth` kabuk |
| **Sacred Fig** | `oval/smooth` | `native` | 0.420 | 21 | 23075 / 143852 | 23022 / 143640 | 23398 / 145144 | `forkStart=null`, `smooth` kabuk, `twist=0.17, cup=0.076` |

## 2. Her Dizin İçeriği (`tests/vegetation_fixtures/oval_wave2/<slug>/`)

- `<slug>.profile.json` (`eligibility`, `deviations`, `crownForm`, `ovalLeaf`, `bark`, `recipeDefaults`)
- `<slug>_leaf_atlas_ref.json` (atlas çözünürlüğü, `margin`, `width`, `summaryMaps`)
- `<slug>_seed{1,7,42}.{recipe,summary}.json` (tam tampon SHA-256 özetleri)

## 3. Sapma Notları

1. **8 / 8 türde `crownForm.forkStart = null`:** Parti 11'de çamlarda yakalanan `forkStart=null` durumu burada da geçerli — geniş yapraklı varsayılan (`0.35`) kullanılmalı (`0.0` değil).
2. **`oval/smooth` kabuk yolu:** 4 `oval/smooth` türü (`English Holly`, `Red Alder`, `American Hornbeam`, `Sacred Fig`) ortak `barkType="smooth"` desteği ister.
3. **Yaprak deformasyon ve kenar çeşitliliği:** `Fiddle-leaf Fig` (`wavy`, `fold=0.17`, `cup=0.21`), `Sacred Fig` (`twist=0.17`, `cup=0.076`), `Sawtooth Oak` (`serrate`), `Red Alder` (`serrate`) ve `English Holly` (`spiny`) aynı `oval` yolunda kenar/deformasyon sınaması sağlar.
4. **Söğüt tekrarı yok:** `Weeping Willow` ve `Grey Willow` dışarıda bırakıldı; tüm seçili türler `spire=false`, `tiers=0`, `habit=natural`, `organ=native`, `arrangement!=opposite`, `branchCards="off"`, `growCustom=false` ve ASCII adlıdır.
