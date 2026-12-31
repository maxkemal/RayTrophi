# SAC-RF-1 — RayFusion hair material (31 December 2026)

**PASS, approximate realtime shading, not path-traced equivalence.** Published the tested single Studio EXE, SHA256 `51EAA5F362B5480666FE2B23FF610EF0B06BC5CC75500DAE0B9A8C05201BDBA7`. Player binary unchanged. RT geometry, RT shaders, strand density/guide physics untouched; native LSS/DOTS work paused per owner.

## Root cause and solution
- Previous post-tonemap hair overlay used fixed billboard lighting, a different weak melanin model and an independent gamma. The user's fixture really produced almost white mane/tail. Material-only edits updated RT but not the raster overlay.
- Existing 32-byte vertex stride and GPU child expansion retained. Coordinate contains exact 13-bit groom index, coat bit and 10-bit root/tip position; other lanes carry raw packed RGB24 coat + two deterministic RT-PCG variates. GPU readback 32,768 vertices / 8,192 coat strands: material/coordinate/coat/random parity, cached bit-equal PASS. No per-strand buffer duplication. CPU fallback packs the same raw data.
- Private 144-byte/groom material table (4 horse grooms = 576 B) contains RT pigment/absorption/melanin coefficients, tint, roughness, radial roughness, specular tint, IOR, cuticle, coat strength/tint, root-tip, emission and randomization. Actual rendering uses lightweight approximate R/TT/TRT + bulk and coat lobes; no extra tracing. Real shared scene light buffer, up to 8 scene lights (directional/point/area/spot); solid/preview rig otherwise. Existing post color chain including camera/display exposure, tone mapping, saturation, gamma, temperature and vignette is applied. Depth writes/early rejection for nearest fiber.
- Material-only edits publish the tiny table, matching existing groom slot names even if roster changes, never regenerate geometry, children, or BLAS. Shared/assigned material resolved for raster. GPU buffer descriptors update after drain only when handles change; table writes only when records change. No new wide headers or device-specific path.
- Limitations: approximation of fiber scattering/density, no true fiber-to-fiber or cast/receive shadows in RayFusion hair, no full HDRI directional IBL, first 8 visible lights (influence boxes/ranges not evaluated here), no true RT multi-bounce, coverage remains raster ribbons. Hair still post-pass so not full DoF/bloom/temporal parity. Player has no editor hair overlay; its shared source C++ syntax passed earlier candidate, Player binary untouched.

## Real RTX 3060 live acceptance
Horse fixture `docs/dev/.captures/sac1/horse_sac1_c_head.rtp` and `horse_sac1_c_gallop.rtp`, 1680x945, unchanged 25,000 guides + 975,000 coat children and 111,872 total long guide/child entries. Same sampled guide hashes for all four grooms (1000/1000/224/896), guide counts unchanged. RT reference 16 spp. A/B metric only on 91,911 long-hair pixels selected by old bright hair vs bare and RT hair vs bare, not whole-frame parity.

| Metric | Old RayFusion | Final RayFusion | RT reference |
|---|---:|---:|---:|
| Mane ROI mean luma | 0.9496 | 0.1889 | 0.1387 |
| White fraction (all RGB > .8) | 99.76% | 0.40% | 0% |
| Mean absolute RGB error to RT | 0.8013 | 0.1150 | 0 |
| Coat ROI (15,966 pixels) error | 0.0798 | 0.0431 | 0 |
| Tail side white ROI luma (24,273 pixels, V2) | 0.9514 | 0.1523 | not captured |

Mane absolute color error reduced 85.6%; coat ROI error reduced 45.9%. Bare image MAE 0.000870. Actual melanin 0 vs .9: mean luma 0.689 vs 0.175; exposure quarter 0.078; lights off/restored 0.0028/0.1879. Coat tint/roughness and emission edits visibly react; per-edit raster upload/pack counters zero, original material and guides restored. Hybrid, RT switch (8 spp actual render, then back), project.new/open pass. Final app exit 0, no forced stop, no crash files changed. Two C++ TU build/link, five SPIR-V validation PASS, raw GPU parity PASS, prior V2 Player /Zs two units PASS. Existing material-only script relevant prefix passes; unrelated pre-existing create-groom assertion at line 19 is stale (RtApiHair.cpp unchanged this package); style update scope PASS.

## Matched fresh-process animation (both without RT prepass)
Each 3s playback window, same gallop and visibility, actual GPU overlay timing, V2 with identical final shader. Full A/B first/repeat means; no claim of FPS improvement beyond measurement noise.

| Case | Old FPS | New FPS | Old overlay ms | New overlay ms |
|---|---:|---:|---:|---:|
| full_a | 61.70 | 62.67 | 4.604 | 5.315 |
| long | 98.65 | 108.46 | 2.190 | 2.732 |
| bare | 166.78 | 197.00 | 0.129 | 0.070 |
| full_b | 64.33 | 67.31 | 4.761 | 5.449 |

Full mean FPS 63.01 -> 64.99; overlay 4.682 -> 5.382 ms (+0.700 ms). Same harness whole-scene full GPU mean 9.354 -> 10.262 ms. No hair density cuts.

## Distribution
Only tested five shaders copied byte-exact to source and Release, other shader variants unchanged.
- hair_viewport.spv: `284AC663265F3E2A4BC078283832ECB3078CBF0E3AE9F54C5503711B1C7BD639`
- hair_viewport_geom.spv: `BED0264A83D9C2174C20399FAC6798B11F9386D91F7932DFB07C6052818593FD`
- hair_viewport_frag.spv: `8536FD3BA34F873B198D82B400788C7C7DAA9BCEE5D397005F91C515CA185D5F`
- hair_raster_expand.spv: `A8CF89E93E1B9D5E8BC98093EFAF88AE6F46C9F738CB6FC4FC1F5BB0A588453A`
- hair_raster_expand_cached.spv: `5D0C029730213BC74A301BE09945DA62BEEDE49D1AD8A80CEA69F402EADD06DC`

Tests: `scripts/test/rt_hair_rayfusion_material_ipc.py`, `check_hair_rayfusion_material.py`, `test_hair_raster_gpu.cpp --physical-only`. Numeric report `docs/dev/.captures/sac_rf1/metrics.json`; generated temporary screenshots/EXEs/SPV copies removed after acceptance (no archive).
