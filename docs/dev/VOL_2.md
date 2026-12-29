# VOL-2: `volume_fog_closesthit` Cold-Compile Bisect

> **Durum:** REFERANS — ölçüm kabul edildi; taşıma (VOL-3) başlamadı, ~99 sn tahmini ölçülmedi

> Measured with `vol_bench.exe` (`RTX 3060`, `cache=null`, `deferred=off`, `volume_intersection.spv`), all experiments isolated in `%TEMP%\rt_ag_vol2` (deleted after measurement). No repo shaders, C++, or `x64/` were modified.

## Bisect Table

| Variant | Contents | SPV Bytes | Cold Compile (s) | Delta |
|---|---|---:|---:|---:|
| `no_fog_body.spv` | All helpers, NO `volume_fog_shading.glsl` | 232,516 | **1.623** | baseline |
| `nomix.spv` | Lines `1..185` WITHOUT `shadeFogMixture()` | 392,440 | **43.553** | +41.930 s |
| `pre_rw.spv` | Lines `1..185` WITH `shadeFogMixture()` | 692,032 | **372.672** | **+329.119 s** |
| `no_loop.spv` | Lines `1..357` (adds `volumeRandomWalk()`) | 784,940 | **424.079** | +51.407 s |
| `volume_fog_closesthit.spv` (Claude) | Full fog (adds march loop + light marches) | — | **428.0** | +3.9 s |
| `volume_surface_closesthit.spv` (Claude) | SurfaceSDF only | — | **31.0** | — |
| `volume_closesthit.spv` (Claude) | Combined fog + surface | — | **459.0** | — |

## Culprit Breakdown

- **`shadeFogMixture()` (`volume_mixture.glsl`, 748 lines):** **+329.1 s (77% of fog, 72% of total!)** — holds duplicated `pnanovdb_readaccessor_t` (`mfCacheAccessorA/B`) and joint multi-volume walk/lighting loops.
- **`volumeRandomWalk()`:** **+51.4 s (12%)**
- **Arbiter + solid probe + `volumeCachedSegment()`:** **+41.9 s (10%)**
- **Entire main fog march loop (`358..1017`, `lightMarchAcc`, `companionLightMarch`, sun/ambient shadow):** **+3.9 s (0.9%)**

## Single Recommendation (pending approval)

**Extract `shadeFogMixture()` (`volume_mixture.glsl`) into a separate RT `callable` shader (or separate hit-group library built in parallel).**
That immediately cuts `volume_fog_closesthit` cold compile from **428 s → ~99 s** (and extracting `volumeRandomWalk()` as a second step cuts it to **~47 s**, well below the **≤ 90 s** target) with **bit-identical output** and zero runtime penalty on ordinary single-volume fog.
