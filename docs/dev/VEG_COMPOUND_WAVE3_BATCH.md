# Vegetation Parti 15 — `compound_wave3` Batch Raporu

**Tarih:** 2026-12-21
**Üretici:** ProcThreeTree `3f0e5cf63ac037567bad71b8d886efa21f92c377` (`three@0.187.0`)
**Betik:** `scripts/vegetation/export_compound_wave3.mjs`
**Fixture dizini:** `tests/vegetation_fixtures/compound_wave3/`
**Kapsam:** Mevcut 8 bileşik yapraklı (`Carob`, `Neem`, `Chinese Pistache`, `African Blackwood`, `Mopane`, `Sweet Thorn`, `Indian Rosewood`, `Wild Plum`) dışındaki kalan `compound/furrowed` ve `compound/plate` adaylarından standart `leaflet` + `broadleafSpray` yolunu kullanan **6 temiz tür** (`3 compound/plate + 3 compound/furrowed`), seed `1/7/42` profil + reçete + referans özeti.

## Katalog Denetim Özeti

Toplam **47** `compound/furrowed` + `compound/plate` türünden 8'i önceki paketlerde teslim edilmişti. Kalan **39** türde:

- **17 elenen** (özel yol / bayrak):
  - `growCustom` (5): `Flat-top Acacia`, `Marula`, `Guanacaste`, `Ghaf Tree`, `Hingot`
  - `organ=flower` (4): `Black Locust`, `Japanese Pagoda Tree`, `Golden Rain Tree`, `Indian Laburnum`
  - `opposite` (4): `Boxelder`, `Black Ash`, `Narrow-leaved Ash`, `Sausage Tree`
  - `organ=flower, lobedPinnae` (1): `Silky Oak`
  - `finePinnules` (1): `Velvet Mesquite`
  - `alternatePinnules` (1): `Red Angelim`
  - `nonAscii` (1): `Baron’s Rosewood`
- **22 temel uygun** içinden `foliageProfile()` içinde `pinnae`/`divided` (6) ve `bifoliate` (1: `Hymenaea stigonocarpa`) gerektirenler de elendi; `equalPairs`, `largeUpperPair`, `lobedPinnae`, `finePinnules`, `alternatePinnules` ve `butterfly` gerektirmeyen 6 standart `leaflet`/`broadleafSpray` türü seçildi.

## Dışa Aktarılan 6 Aday (Seed 1 / 7 / 42)

| Tür | Aile | `pairs` | `terminal` | `width` | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) | Sapma / Not |
|---|---|---:|---|---:|---:|---:|---:|---|
| `Honey Locust` | `compound/plate` | 12 | `false` | 0.242 | 18242 / 119976 | 18328 / 120320 | 18095 / 119388 | `forkStart=null`→`0.17`, çift-tüysü |
| `Magonia pubescens` | `compound/plate` | 5 | `false` | 0.328 | 12375 / 90524 | 12333 / 90516 | 12363 / 90636 | `forkStart=null`→`0.17`, çift-tüysü |
| `Crabwood` | `compound/plate` | 4 | `false` | 0.310 | 22771 / 148780 | 22726 / 148600 | 22518 / 147768 | `forkStart=null`→`0.17`, çift-tüysü, `slender=0.334` |
| `Tamarind` | `compound/furrowed` | 14 | `false` | 0.253 | 21457 / 136004 | 21443 / 135948 | 21396 / 135760 | `forkStart=null`→`0.17`, çift-tüysü |
| `Schinopsis brasiliensis` | `compound/furrowed` | 8 | `true` | 0.253 | 18629 / 126708 | 18612 / 126480 | 18660 / 126832 | `forkStart=null`→`0.17` |
| `Mockernut Hickory` | `compound/furrowed` | 3 | `true` | 0.439 | 18545 / 120036 | 18240 / 118976 | 18319 / 119132 | `forkStart=null`→`0.17`, `slender=0.282`, `tooth=0.094`, `terminalWidth=0.218` |

## Upstream Referansları ve Ortak Kısıtlar

- 6/6 türde `crownForm.forkStart = null` → `ptt/src/grow.js:2305-2325` `begin` tablosundan genel varsayılan **`0.17`** kullanılır.
- `Honey Locust`, `Tamarind`, `Magonia pubescens` ve `Schinopsis brasiliensis` ek `foliageProfile` anahtarı taşımaz (yalnız standart `pairs`/`terminal`/`width`).
- `Crabwood` (`slender=0.334`) ve `Mockernut Hickory` (`slender=0.282`, `tooth=0.094`, `terminalWidth=0.218`) yalnız standart `broadleafSpray` parametrelerini kullanır.
- Ortak C++, katalog, `Ptt*`, UI, shader veya `.inl` dosyalarına dokunulmadı; Windows derlemesi ve uygulama açılışı yapılmadı.
