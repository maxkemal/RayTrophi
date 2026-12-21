# Geniş Yapraklı Aday Paketi (`oak/furrowed` + `lance/reticulate`)

> **Durum:** Çevrimdışı referans paketi hazır (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kapsam:** Mevcut `English Oak` (`oak/furrowed`) ve `Weeping Willow` (`lance/reticulate`) kabuk/yaprak üreticilerini paylaşan **8 aday** için upstream profil JSON ve seed `1/7/42` reçete + özet fixture'ları. `PttGrow`, `PttWood`, `PttLeaves`, `Recipe`, UI, API ve `.inl` dosyalarına dokunulmadı.
> **Üretim betiği:** [export_broadleaf_candidates.mjs](../../scripts/vegetation/export_broadleaf_candidates.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/broadleaf_candidates/manifest.json)

---

## 1. Hemen Uyumlu Adaylar (`spire = false`, `tiers = 0` — 7 tür)

| Tür | Aile | Dizin | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) |
|---|---|---|---:|---:|---:|
| Black Oak | `oak/furrowed` | `broadleaf_candidates/black_oak/` | 20373 / 132884 | 20430 / 133112 | 20413 / 133204 |
| Mongolian Oak | `oak/furrowed` | `broadleaf_candidates/mongolian_oak/` | 21457 / 136004 | 21443 / 135948 | 21396 / 135760 |
| Southern Red Oak | `oak/furrowed` | `broadleaf_candidates/southern_red_oak/` | 19285 / 126420 | 19302 / 126328 | 19284 / 126416 |
| Turkey Oak | `oak/furrowed` | `broadleaf_candidates/turkey_oak/` | 20709 / 133012 | 20428 / 131888 | 20491 / 132140 |
| Humboldt Willow | `lance/reticulate` | `broadleaf_candidates/humboldt_willow/` | 24085 / 150004 | 24143 / 150076 | 24019 / 149580 |
| Sweet Chestnut | `lance/reticulate` | `broadleaf_candidates/sweet_chestnut/` | 24404 / 151952 | 24527 / 152284 | 24341 / 151540 |
| White Willow | `lance/reticulate` | `broadleaf_candidates/white_willow/` | 17460 / 112304 | 17414 / 111640 | 17539 / 112300 |

## 2. `spire` Gerektiren Aday (1 tür)

| Tür | Aile | `spire` | `tiers` | Seed 1 (yaprak / üçgen) |
|---|---|---|---:|---:|
| Pin Oak | `oak/furrowed` | evet | 11 | 12108 / 114640 |

## 3. Codex İçin Gereken Küçük Ortak Alanlar (`TreeProfile` / `PttLeaves`)

Tür bazlı `if` eklemeden bu 7 adayı veri güdümlü açmak için:
- `CrownForm`: **zaten hazır** (`TreeProfiles.h` içinde `crown` işaretçisi).
- `LeafShapeProfile` (önerilen yeni ortak alt yapı): `width`, `depth`, `lobes`, `ribs`, `teeth`, `bend`, `petiole` — mevcut `PttLeaves.cpp::leafProfile()` içindeki sabit `willow ? ... : oak ? ...` varsayılanları bu yapıdan okunursa hem `oak/furrowed` hem `lance/reticulate` türleri sıfır tür-özel dallanmayla açılır.
- Tüm profil değerleri doğrudan `broadleaf_candidates/<slug>/<slug>.profile.json` içindeki `crownForm` ve `leafProfile` bloklarında hazırdır.
