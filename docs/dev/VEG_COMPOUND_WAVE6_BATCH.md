# `compound/furrowed` ve `compound/plate` Engel Raporu — `compound_wave6` (Parti 22)

> **Durum:** Engel raporu tamamlandı; uygun yeni tür çıkmadı (`0 / 9` dışa aktarım, `9 / 9` ayrıldı) (2026-12-22).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kaynak liste:** [missing_trees_scan.json](../../tests/vegetation_fixtures/birch_wave1/missing_trees_scan.json) (Parti 19 taraması — **tarihsel olarak dokunulmadan bırakıldı**).
> **Karşılaştırma kaynağı:** [recipe_table.mjs](../../scripts/vegetation/recipe_table.mjs) (**97** canlı tür).
> **Üretim/denetim betiği:** [export_compound_wave6.mjs](../../scripts/vegetation/export_compound_wave6.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/compound_wave6/manifest.json)

---

## 1. Özet Sonuç

- `recipe_table.mjs` canlı tür sayısı: **97**
- Tarama listesindeki aday sayısı: **9** (`compound/furrowed`: **5**, `compound/plate`: **4**)
- `recipe_table.mjs` içinde zaten ekli olan: **0**
- Standart tek-tüysü (`leaflet` / `broadleafSpray`) yoluna uygun yeni tür: **0 / 9**
- Somut `foliageProfile` engeliyle ayrılan (`heldBackSpecies`): **9 / 9**

*(Tüm adaylarda `grow.js` özel kolu, `nativeBark` çakışması, `spire`, `tiers`, `bole`, `habit != natural`, `organ != native`, `opposite` ve `branchCards` engeli **yok**; engel yalnız çift-tüysü / iki-yaprakçıklı yaprak çizim yollarıdır.)*

---

## 2. Ayrılan 9 Tür ve Somut Engeller

| Tür | Aile | Somut Engel (`foliageProfile`) | Ek Notlar |
|---|---|---|---|
| **African Locust Bean** | `compound/furrowed` | `pinnae=16`, `divided=true` | `terminal=false`, `forkStart=null`→`0.17` |
| **Camel Thorn** | `compound/furrowed` | `pinnae=8`, `divided=true` | `terminal=false`, `forkStart=null`→`0.17` |
| **Pacara Earpod Tree** | `compound/furrowed` | `pinnae=8`, `divided=true` | `buttress=true`, `terminal=false`, `forkStart=null`→`0.17` |
| **Parapiptadenia rigida** | `compound/furrowed` | `pinnae=7`, `divided=true` | `terminal=false`, `forkStart=null`→`0.17` |
| **Velvet Mesquite** | `compound/furrowed` | `pinnae=15`, `divided=true`, `finePinnules=true` | `terminal=false`, `curve=0.38`, `rise=0.41`, `forkStart=null`→`0.17` |
| **Hanging Pod Tree** | `compound/plate` | `pinnae=7`, `divided=true` | `buttress=true`, `terminal=false`, `forkStart=null`→`0.17` |
| **Hymenaea stigonocarpa** | `compound/plate` | `bifoliate=true` | `terminal=false`, `forkStart=null`→`0.17` |
| **Kentucky Coffeetree** | `compound/plate` | `pinnae=5`, `divided=true` | `terminal=false`, `forkStart=null`→`0.17` |
| **Red Angelim** | `compound/plate` | `pinnae=8`, `divided=true`, `alternatePinnules=true` | `buttress=true`, `terminal=false`, `stagger=0.33`, `forkStart=null`→`0.17` |

---

## 3. Sonraki Adım İçin Özet
- Tek bir ortak **çift-tüysü (`divided` + `pinnae`)** yaprak çizim kolu açıldığında doğrudan **8 tür** (6'sı ek bayraksız: `African Locust Bean`, `Camel Thorn`, `Pacara Earpod Tree` [`buttress`], `Parapiptadenia rigida`, `Hanging Pod Tree` [`buttress`], `Kentucky Coffeetree`; + `finePinnules` ile `Velvet Mesquite`; + `alternatePinnules` ile `Red Angelim`) açılabilir.
- **`Hymenaea stigonocarpa`** ayrıca **`bifoliate=true`** yolunu gerektirir.

*(Mevcut tarama, C++, katalog tabloları, testler ve Edit Mesh değiştirilmedi.)*
