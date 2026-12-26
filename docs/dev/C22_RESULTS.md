# C22 — conifer/poplar catalog handoff

> **Durum:** REFERANS — dört yeni ağaç türü; yama uygulandı, derleme bekliyor

Date: 2026-12-24  
Upstream: ProcThreeTree `3f0e5cf63ac037567bad71b8d886efa21f92c377` (MIT)  
Patch: [`VEG_CONIFER_POPLAR.patch`](VEG_CONIFER_POPLAR.patch)

## Scope

The patch adds four catalog entries that were present in the pinned upstream
catalog but absent from the native profile list:

| Species | Botanical name | Family | Native distinction |
|---|---|---|---|
| Blue Spruce | *Picea pungens* | `needle/scaly` | blue-gray needles (`#508678`), pale tips |
| Norway Spruce | *Picea abies* | `needle/scaly` | dark green needles and a lower-drop crown for hanging fine branches |
| White Poplar | *Populus alba* | `maple/lenticel` | pale bark and white underside (`#eff1e9`), with a low-alpha-distance warning |
| European Aspen | *Populus tremula* | `round/lenticel` | round leaf and pale lenticel bark profile |

The patch updates the generated catalog, presets, native conifer/broadleaf
profiles, growth traits, `TreeProfiles` registration, the recipe generator's
supported-family guard, and the existing asset catalog expectation. It also
adds the offline test `scripts/test/test_c22_catalog.py`; this test intentionally does not open
Studio, use IPC, or build Windows C++.

Blue and Norway Spruce do not have upstream `woodlandCrowns` entries: their
upstream geometry is selected by species-specific `grow.js` branches. The
patch therefore supplies explicit native crown bridges (spire/tier values and
Norway's `lowerDrop`) so the existing `PttSpruce` path can consume them. These
bridges are inferred from the upstream recipes and must receive visual/native
parity review after integration; they are not claimed as upstream values.

## Pinned upstream measurements

The following values are read from the existing fixture summaries. `triangles`
is bark plus leaf triangles; no C++ output is represented as an upstream result.

| Species | Seed 1 (leaves / triangles) | Seed 7 | Seed 42 |
|---|---:|---:|---:|
| Blue Spruce | 19,403 / 183,084 | 19,428 / 183,184 | 19,277 / 182,580 |
| Norway Spruce | 16,222 / 154,232 | 16,188 / 154,096 | 16,280 / 154,464 |
| White Poplar | 25,776 / 161,600 | 25,779 / 161,452 | 25,891 / 161,740 |
| European Aspen | 18,285 / 122,804 | 18,256 / 123,168 | 18,219 / 122,700 |

Fixtures used:

- `tests/vegetation_fixtures/custom_growth/{blue_spruce,norway_spruce}`
- `tests/vegetation_fixtures/remaining_refs/{white_poplar,european_aspen}`

The patch includes twelve concrete authoring recipes in
`tests/vegetation_fixtures/c22_stage_recipes.json`: young/middle/mature for
each species, using the supported integer `growthAge` field plus the supported
`growthWater`, `growthSunlight`, `growthSoil`, and `growthTerrain` fields. The
growth table adds all four species, so these recipes exercise the real growth
stage path rather than an unsupported height-only calculation. Their native
mesh counts and silhouette error remain build-time/live acceptance items
because this task did not run a Windows build or Studio.

## Verification

From a clean copy with the patch applied:

```text
python -B scripts/test/test_c22_catalog.py
PASS C22 catalog: 4 species, 12 seed references
PASS C22 stages: 12 growth-age recipes

git apply --check docs/dev/VEG_CONIFER_POPLAR.patch
PASS (verified against the current unmodified source files)
```

Limitations: no Studio/Player launch, IPC probe, Windows C++ build, GLB
generation, silhouette comparison, or live material inspection was performed.
The user should run those checks after applying the patch, with particular
attention to the inferred Blue/Norway crown bridges and White Poplar's distant
alpha coverage.
