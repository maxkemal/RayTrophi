# `pine/plate` Uygun Aday Paketi (VEG5b devamı)

> **Durum:** Çevrimdışı referans paketi hazır (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kapsam:** `AJAN_KOORDINASYON.md` §4'teki Codex `VEG5b / Antigravity` isteği doğrultusunda aynı `pine/plate` yolunda kalan ve `spire`, `branchlet`, `tipSpray` veya özel `grow.js` dalı **gerektirmeyen** 6 yeni aday ayrıldı (`Scots Pine` ankor, `Aleppo Pine` ayrı test edildiği için hariç). C++, `.inl` ve katalog değiştirilmedi.
> **Üretim betiği:** [export_pine_candidates.mjs](../../scripts/vegetation/export_pine_candidates.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/pine_candidates/manifest.json)

## Alt Gruplama ve Seed `1 / 7 / 42` Özetleri

### 1. Katmansız (`tiers = 0` — en düşük riskli grup)

| Tür | Dizin | İğne | `bent` | `1.13` tavanı | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) |
|---|---|---:|---|---|---:|---:|---:|
| Chinese Pine | `pine_candidates/chinese_pine/` | 126 mm | evet | hayır | 19633 / 126468 | 19323 / 125388 | 19407 / 125724 |
| Slash Pine | `pine_candidates/slash_pine/` | 228 mm | evet | **evet** | 17841 / 121380 | 17875 / 121516 | 17980 / 121936 |

*(Not: `Aleppo Pine` da `tiers = 0` grubundadır ve seed `1/7/42` testleri ayrı teslim edildi.)*

### 2. Katmanlı (`tiers = 5..6`, `spire = false`)

| Tür | Dizin | `tiers` | İğne | `bent` | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) |
|---|---|---:|---:|---|---:|---:|---:|
| Japanese Red Pine | `pine_candidates/japanese_red_pine/` | 6 | 93 mm | evet | 15432 / 105664 | 15230 / 104856 | 15183 / 104668 |
| Japanese White Pine | `pine_candidates/japanese_white_pine/` | 6 | 48 mm | hayır | 25243 / 154796 | 25067 / 154092 | 25115 / 154284 |
| Limber Pine | `pine_candidates/limber_pine/` | 5 | 57 mm | hayır | 17435 / 115756 | 17378 / 115368 | 17329 / 115332 |
| Virginia Pine | `pine_candidates/virginia_pine/` | 5 | 53 mm | hayır | 18478 / 122008 | 18415 / 121756 | 18371 / 121580 |

## Her Dizin İçeriği

Her aday klasöründe (`tests/vegetation_fixtures/pine_candidates/<slug>/`):
- `<slug>.profile.json` — upstream `crownForm`, `pineShoot`, `bark`, `eligibility` ve `recipeDefaults`
- `<slug>_seed1.{recipe,summary}.json`
- `<slug>_seed7.{recipe,summary}.json`
- `<slug>_seed42.{recipe,summary}.json`

*(Tam ikili `.bin` dökümleri geçici klasörde üretilip temizlendi.)*

## Codex İçin Entegrasyon Sırası Önerisi

1. Üç mevcut tür (`English Oak`, `Scots Pine`, `Weeping Willow`) ve `Aleppo Pine` parite testleri geçtikten sonra önce **`Chinese Pine`** ve **`Slash Pine`** (`tiers = 0`) ile test et (`Slash Pine` aynı zamanda `1.13 m` uzunluk tavanını doğrular).
2. `CrownForm::tiers` desteği doğrulandığında `Japanese Red Pine`, `Japanese White Pine`, `Limber Pine` ve `Virginia Pine` (`tiers = 5..6`, `spire = false`) aynı veri hattına alınabilir.
3. Bu 6 aday dışındaki 13 `pine/plate` adayı `spire = true`, `branchlet` (`Deodar Cedar`), `spruce`/`patula` (`Mexican Weeping Pine`) veya `swiss` (`Swiss Stone Pine`) gerektirir.
