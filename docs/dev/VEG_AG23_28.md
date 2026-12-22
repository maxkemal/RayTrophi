# Parti 23–28 Toplu Teslim Raporu (`VEG_AG23_28`)

> **Durum:** Tamamlandı — **0 hata**, **609/609** eksik ağaç tarandı, **133/133** aday × `seed 1→7→42` (**399/399** çıktı) dışa aktarıldı (2026-12-22).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Canlı katalog:** `PttRecipePresets.inl` UTF-8 kaçışları çözülerek okundu (`Erman’s Birch` tek tür): **`706 − 97 = 609` eksik ağaç**.
> **Betikler:** [scripts/vegetation/ag23_28/](../../scripts/vegetation/ag23_28/) (`common.mjs`, `part23_missing_v2.mjs` … `part28_frond_ringed.mjs`).

---

## 1. Parti Özeti

| Parti | Dizin | Tür | Hazır (`ready`) | Bekleyen | Hata | Ek Çıktı |
|---|---|---:|---:|---:|---:|---|
| **23** | [missing_v2/](../../tests/vegetation_fixtures/missing_v2/manifest.json) | **609** | **43** | 566 | 0 | `missing_v2.json` (tam döküm) |
| **24** | [compound_ref/](../../tests/vegetation_fixtures/compound_ref/manifest.json) | **9** | 0 | 9 | 0 | `seed1.rng_order.json` (7 akış / tür) |
| **25** | [oval_plate_block/](../../tests/vegetation_fixtures/oval_plate_block/manifest.json) | **27** | **6** | 21 | 0 | `oval/plate` (14) + `oval/block` (13) |
| **26** | [pine_mix/](../../tests/vegetation_fixtures/pine_mix/manifest.json) | **35** | **2** | 33 | 0 | `pine/plate` (14) + `pine/furrowed` (11) + `pine/block` (10) |
| **27** | [oval_bark/](../../tests/vegetation_fixtures/oval_bark/manifest.json) | **37** | 0 | 37 | 0 | `oval/lenticel` (13) + `oval/mottled` (13) + `oval/fine` (11) |
| **28** | [frond_ringed/](../../tests/vegetation_fixtures/frond_ringed/manifest.json) | **25** | 0 | 25 | 0 | Tüm `frond/ringed` palmiyeleri |
| **Toplam (24–28)** | — | **133** | **8** | **125** | **0** | `399/399` (`seed 1 → 7 → 42`) |

Her dizinde `manifest.json` (`generator`, `seeds`, `exportedSpecies[].{species,slug,family,blockers,ready}`, `errors`), her tür klasöründe `<slug>.profile.json`, `<slug>_seed{1,7,42}.{recipe,summary}.json` (`fixture.mjs --plain` düzeniyle aynı SHA-256 özetleri), `<slug>_leaf_atlas_ref.json` ve `<slug>_bark_sample.json` bulunur. Ham geçici çıktılar temizlendi.

---

## 2. Parti 23 (`missing_v2`) — En Çok Tür Açan İlk 10 Ortak İş ve Doğrudan Uyumlu 43 Tür

| # | Ortak İş Kümesi | Etkilediği Tür | Tek Engel Olarak Açtığı |
|---:|---|---:|---:|
| 1 | `grow:species_custom` | 125 | **20** |
| 2 | `arrangement:opposite` | 89 | 14 |
| 3 | `crown:tiers` | 57 | 2 |
| 4 | `bark_type:fine` | 55 | 15 |
| 5 | `crown:spire` | 55 | 1 |
| 6 | `leaf_shape:bloom` | 46 | **18** |
| 7 | `conifer_non_spruce_needle` | 39 | 0 |
| 8 | `bark_type:block` | 38 | **18** |
| 9 | `bark_type:fibrous` | 34 | 2 |
| 10 | `bark_type:ringed` | 34 | 0 |

### Mevcut Üreticilerle Doğrudan Uyumlu (`ready = 43` Tür)
- **`compound/reticulate` (6):** `Andean Walnut`, `Baru Tree`, `Black Walnut`, `Brazilian Rosewood`, `Kiaat`, `Msasa`
- **`compound/smooth` (1):** `Chilean Hazelnut`
- **`lance/furrowed` (6):** `Basket Willow`, `Black Willow`, `Blackwood`, `Crack Willow`, `Real Yellowwood`, `Willow Oak`
- **`lance/plate` (3):** `Andean Podocarp`, `Imbuia`, `Mulga`
- **`lance/smooth` (6):** `Lemon-scented Gum`, `Mountain Gum`, `Rose Gum`, `Sugar Apple`, `Wandoo`, `Yellow Gum`
- **`oak/plate` (6):** `Blue Oak`, `Gambel Oak`, `Hungarian Oak`, `Overcup Oak`, `Pyrenean Oak`, `Shumard Oak`
- **`oak/reticulate` (3):** `Garry Oak`, `Scarlet Oak`, `Sessile Oak`
- **`oval/plate` (6):** `Cashew`, `Durian`, `Mexican White Oak`, `Ombu`, `Roble Beech`, `Sandpaper Tree`
- **`oval/reticulate` (3):** `American Elm`, `Konara Oak`, `Slippery Elm`
- **`pine/furrowed` (2):** `Chir Pine`, `Rocky Mountain Bristlecone Pine`
- **`pine/scaly` (1):** `Mountain Pine`

*(Not: Tarama sonucu `C++` parite testi yerine geçmez; katalog açılışı öncesi `seed 1/7/42` ve yaprak/kabuk paritesi Codex'te doğrulanır.)*

---

## 3. Parti 24 (`compound_ref`) — 9 Tür + RNG Tüketim Sırası

Tüm `9` türde `seed 1` için enstrümanlı `seed1.rng_order.json` üretildi (tümü **7 RNG akışı**):

| Tür | Aile | Engel | `limbs` | Seed 1 (yaprak / üçgen) |
|---|---|---|---:|---:|
| `African Locust Bean` | `compound/furrowed` | `pinnae=16`, `divided` | 922 | 17477 / 113844 |
| `Camel Thorn` | `compound/furrowed` | `pinnae=8`, `divided` | 714 | 10726 / 78552 |
| `Pacara Earpod Tree` | `compound/furrowed` | `pinnae=8`, `divided`, `buttress` | 1435 | 24244 / 159472 |
| `Parapiptadenia rigida` | `compound/furrowed` | `pinnae=7`, `divided` | 910 | 13443 / 98252 |
| `Velvet Mesquite` | `compound/furrowed` | `pinnae=15`, `divided`, `finePinnules` | 1036 | 16047 / 112124 |
| `Hanging Pod Tree` | `compound/plate` | `pinnae=7`, `divided`, `buttress` | 1606 | 31520 / 194816 |
| `Hymenaea stigonocarpa` | `compound/plate` | `bifoliate` | 910 | 14672 / 103328 |
| `Kentucky Coffeetree` | `compound/plate` | `pinnae=5`, `divided` | 483 | 6227 / 54060 |
| `Red Angelim` | `compound/plate` | `pinnae=8`, `divided`, `alternatePinnules`, `buttress` | 1492 | 27072 / 172704 |

---

## 4. Parti 25–28 Öne Çıkan Bulgular

- **Parti 25 (`oval_plate_block`, 27):** `oval/plate` (14) + `oval/block` (13). **6 tür doğrudan hazır** (`Cashew`, `Durian`, `Mexican White Oak`, `Ombu`, `Roble Beech`, `Sandpaper Tree`). `oval/block` kümesinin tamamı ortak `bark_type:block` desenini bekliyor.
- **Parti 26 (`pine_mix`, 35):** `pine/plate` (14) + `pine/furrowed` (11) + `pine/block` (10). **2 tür doğrudan hazır** (`Chir Pine`, `Rocky Mountain Bristlecone Pine`). **0/35** tür `branchCards` kullanıyor; **0/35** tür `nativeBark` özel kabuk dalında. Kalanların başlıca engelleri `spire`/`tiers`, `bark_type:block` ve `organ`.
- **Parti 27 (`oval_bark`, 37):** `oval/lenticel` (13) + `oval/mottled` (13) + `oval/fine` (11). **36/37** tür genel kabuk deseninde; yalnız **`Lilly Pilly`** `nativeBark` özel girdisi (`fine`) taşıyor.
- **Parti 28 (`frond_ringed`, 25):** **17/25** türde `grow.js` özel kolu **yok** (ortak palmiye gövdesi + taç + frond portunda ilk adaylar): `Attalea butyracea`, `Bactris major`, `Baron’s Palm` (non-ASCII), `Ceroxylon vogelianum`, `Chrysalidocarpus decipiens`, `Ecuador Ivory Palm`, `Geonoma undata`, `Golden Cane Palm`, `Heart of Palm`, `High Plateau Coconut`, `Madagascar Cane Palm`, `Madagascar Window Palm`, `Majesty Palm`, `Oenocarpus bataua`, `Peach Palm`, `Queen Palm`, `Solitary Açaí Palm` (non-ASCII).

*(Ortak C++, katalog, UI, testler, Edit Mesh, Water ve önceki fixture dizinlerine dokunulmadı.)*
