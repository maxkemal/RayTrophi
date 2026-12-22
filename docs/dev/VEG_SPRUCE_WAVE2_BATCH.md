# Vegetation Parti 16 — `spruce_wave2` Batch Raporu

**Tarih:** 2026-12-21
**Üretici:** ProcThreeTree `3f0e5cf63ac037567bad71b8d886efa21f92c377` (`three@0.187.0`)
**Betik:** `scripts/vegetation/export_spruce_wave2.mjs`
**Fixture dizini:** `tests/vegetation_fixtures/spruce_wave2/`
**Kapsam:** Önceki `Sitka Spruce` ve `White Spruce` dışında kalan **5 ladin türü** (`West Himalayan Spruce`, `Red Spruce`, `Engelmann Spruce`, `Serbian Spruce`, `Oriental Spruce`) için seed `1/7/42` profil, reçete, atlas referansı ve geometri özetleri.

## Kabuk Deseni Düzeltmesi (`bark-patterns.js:401-424`)

Tüm 7 adlandırılmış ladin türü (`Sitka`, `White`, `West Himalayan`, `Red`, `Engelmann`, `Serbian`, `Oriental`), `bark-patterns.js:501-508`'deki genel `scaly` yedeğine **düşmez**; önce **`bark-patterns.js:401-424`** türe özgü çakışan pul (`overlapping scales`, `horizontal = false`) koluna girer:

- `layer = noise(x, y, period(24), period(22))`
- `scale = noise(x, y, period(39), period(51)) - 0.5`
- `margin = layer + 0.32 * scale + 0.16 * chip + 0.06 * grit - 0.49`
- `worn = clamp(0.47 + 1.46 * grain + 1.27 * scale + 0.84 * chip)`
- `channel = 0.73 * cut(margin, 0.11) * worn + 0.21 * cut(scale, 0.1)`
- `lift = 0.23 * cut(margin - 0.14, 0.16) * worn + 0.34 * scale`
- `stain = 0.17 * grain + 0.24 * chip + 0.23 * scale + 0.16 * (face - 0.5)`

## Dışa Aktarılan 5 Ladin Türü (Seed 1 / 7 / 42)

| Tür | İğne (mm) | `length` | `sweep` | `depth` | `aspect` | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) | Özel Bayrak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `West Himalayan Spruce` | 33–55 | 0.84 | 0.73 | 1.00 | 0.96 | 16860 / 160528 | 16874 / 160584 | 16742 / 159896 | `thickNeedles`, `longNeedles` (`aspect=0.96`) |
| `Red Spruce` | 8–25 | 0.56 | 0.56 | 0.96 | 0.81 | 22064 / 178620 | 22248 / 179356 | 22124 / 178700 | `thickNeedles` (`max>=24`) |
| `Engelmann Spruce` | 16–30 | 0.71 | 0.48 | 1.00 | 0.81 | 20832 / 177728 | 20719 / 177436 | 20737 / 177668 | `thickNeedles` (`max>=24`) |
| `Serbian Spruce` | 8–20 | 0.52 | 0.63 | 0.49 | 0.81 | 28648 / 224276 | 28551 / 223568 | 28504 / 223860 | standart (`depth=0.49` yassı) |
| `Oriental Spruce` | 6–8 | 0.53 | 0.56 | 0.74 | 0.81 | 24214 / 194852 | 24427 / 195864 | 24232 / 195084 | `shortNeedles` (`max<=8`, `frequency=0.95`) |

- 5/5 türde `crownForm.forkStart = null` → `ptt/src/grow.js:2305-2325` `begin` tablosundan varsayılan **`0.17`**.
- `spruceProfile()` / `spruceShoot()` kaynakları: `ptt/src/spruce.js:8-25` ve `33-140`.
- Ortak C++, katalog, `Ptt*`, UI, shader veya `.inl` dosyalarına dokunulmadı; Windows derlemesi ve uygulama açılışı yapılmadı.
