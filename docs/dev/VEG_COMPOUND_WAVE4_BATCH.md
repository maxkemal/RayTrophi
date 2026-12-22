# Vegetation Parti 17 — `compound_wave4` Batch Raporu

**Tarih:** 2026-12-21
**Üretici:** ProcThreeTree `3f0e5cf63ac037567bad71b8d886efa21f92c377` (`three@0.187.0`)
**Betik:** `scripts/vegetation/export_compound_wave4.mjs`
**Fixture dizini:** `tests/vegetation_fixtures/compound_wave4/`
**Kapsam:** İlk 14 bileşik yapraklı dışındaki kalan **9** standart `compound/plate` + `compound/furrowed` adayından **6 tür** (`3 compound/plate + 3 compound/furrowed`), seed `1/7/42` profil (`crownForm.buttress` ve `crownForm.bole` dahil) + reçete + referans özeti.

## Dışa Aktarılan 6 Aday (Seed 1 / 7 / 42)

| Tür | Aile | `buttress` | `bole` | `pairs` | `terminal` | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) | Ek `foliageProfile` |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `Myracrodruon urundeuva` | `compound/plate` | `null` | `null` | 5 | `true` | 9887 / 78876 | 9844 / 78864 | 9813 / 78580 | `slender` |
| `Tonka Bean Tree` | `compound/plate` | **`true`** | `null` | 4 | `false` | 17041 / 118308 | 17251 / 119148 | 17047 / 118332 | `slender`, `stagger` |
| `African Mahogany` | `compound/plate` | `null` | `null` | 4 | `false` | 19253 / 127156 | 19059 / 126380 | 19265 / 127204 | `rise`, `stagger`, `blade` |
| `Bigleaf Mahogany` | `compound/furrowed` | **`true`** | `null` | 5 | `false` | 23378 / 151848 | 23517 / 152404 | 23311 / 151580 | `slender`, `curve` |
| `Andean Cedar` | `compound/furrowed` | **`true`** | `null` | 8 | `false` | 10009 / 74276 | 9935 / 74140 | 9985 / 74180 | `slender`, `curve` |
| `Longan` | `compound/furrowed` | `null` | `null` | 4 | `false` | 21505 / 139844 | 21569 / 140100 | 21512 / 139712 | `slender`, `stagger`, `curve` |

## Notlar ve Kalan 3 Tür

- **6/6 türde** `crownForm.forkStart = null` → `ptt/src/grow.js:2305-2325` `begin` tablosundan genel varsayılan **`0.17`**.
- **6/6 türde** `crownForm.bole = null`.
- **`crownForm.buttress = true`** (destek kökü etkin): `Tonka Bean Tree`, `Bigleaf Mahogany`, `Andean Cedar`.
- Bu partide dışa aktarılmayan kalan **3** standart temiz tür: `Spanish Cedar` (`compound/furrowed`, `buttress=null`), `South American Cedar` (`compound/furrowed`, `buttress=true`), `Loxopterygium huasango` (`compound/plate`, `buttress=null`, `petiolule=0.1`).
- Ortak C++, katalog, `Ptt*`, UI, shader veya `.inl` dosyalarına dokunulmadı; Windows derlemesi ve uygulama açılışı yapılmadı.
