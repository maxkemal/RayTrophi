# Vegetation Parti 18 — `compound_wave5` Batch Raporu

**Tarih:** 2026-12-21
**Üretici:** ProcThreeTree `3f0e5cf63ac037567bad71b8d886efa21f92c377` (`three@0.187.0`)
**Betik:** `scripts/vegetation/export_compound_wave5.mjs`
**Fixture dizini:** `tests/vegetation_fixtures/compound_wave5/`
**Kapsam:** Kalan son **3** standart temiz `compound/furrowed` + `compound/plate` türü (`Spanish Cedar`, `South American Cedar`, `Loxopterygium huasango`) — önceki 20 bileşik yapraklı ihracatıyla çakışma yok. Seed `1/7/42` profil (`crownForm.buttress`, `crownForm.bole`, `specialGrowth` dahil) + reçete + atlas referansı + geometri özetleri.

## Dışa Aktarılan 3 Aday (Seed 1 / 7 / 42)

| Tür | Aile | `buttress` | `bole` | `pairs` | `terminal` | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) | Ek `foliageProfile` / Not |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `Spanish Cedar` | `compound/furrowed` | `null` | `null` | 8 | `false` | 15463 / 108220 | 15315 / 107628 | 15265 / 107428 | `slender`, `curve`, `stagger`, çift-tüysü |
| `South American Cedar` | `compound/furrowed` | **`true`** | `null` | 7 | `false` | 15934 / 108216 | 16012 / 108528 | 15830 / 107960 | `slender`, `curve`, `stagger`, destek kökü etkin |
| `Loxopterygium huasango` | `compound/plate` | `null` | `null` | 4 | `true` | 10236 / 79920 | 10194 / 79592 | 10192 / 79744 | `petiolule=0.1`, `slender`, `terminalWidth`, `rise` |

## Özel Büyüme Yolu Kontrolü

- **3/3 türde** özel büyüme yolu **yok**: `spire=false`, `tiers=0`, `habit=natural`, `organ=native`, `arrangement!=opposite`, `branchCards="off"`, `growCustom=false`, `pinnae=0`, `foliagePinnae=false`, `foliageDivided=false`, `bifoliate=false`, `butterfly=false`, `equalPairs=false`, `largeUpperPair=false`, `lobedPinnae=false`, `finePinnules=false`, `alternatePinnules=false`.
- **3/3 türde** `crownForm.forkStart = null` → `ptt/src/grow.js:2305-2325` `begin` tablosundan varsayılan **`0.17`**.
- **3/3 türde** `crownForm.bole = null`.
- Yalnız `South American Cedar` için `crownForm.buttress = true` (destek kökü etkin).
- Ortak C++, katalog, `Ptt*`, UI, shader veya `.inl` dosyalarına dokunulmadı; Windows derlemesi ve uygulama açılışı yapılmadı.
