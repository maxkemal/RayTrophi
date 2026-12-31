# SAC-RT-5 - long hair path trace, one-light NEE

Status: accepted for the RT4B-safe split shader path. Main RT3 EXE remains unchanged. No C++ rebuild, no Player change, no renderer quality setting reduction.

## Measured cause
On the same disposable horse, fixed frame 15, same sampled guide hashes, 1680x945, 8 spp (long only):

| Diagnostic | GPU ms/sample |
|---|---:|
| 3 bounces, deep shadow A/B | 442.213 / 437.410 |
| 2 bounces, deep shadow | 399.760 |
| 1 bounce, deep shadow | 275.652 |
| 3 bounces, binary shadow | 293.973 |
| 1 bounce, binary shadow | 191.064 |
| 3 bounces, light shadows disabled | 119.484 |
| legacy (different transport, diagnostic only) | 139.969 |
| bare / coat 3 deep / full 3 deep | 24.104 / 39.558 / 421.884 |

About 320 ms (73%) of long trace is associated with direct-shadow rays; the disabled-shadow/binary/one-bounce variants are diagnostics, not accepted render settings. Two shadow-casting lights: Weak_Rim point and Sun directional. RT4 already reduced full AS build, not this trace work. Report: `.captures/sac_rt5/long_cost_retry/render/report.json`.

## Change
`HAIR_RT_ONE_LIGHT_NEE` is defined only for `hair_closesthit_split.spv` in the standard shader build plan. Cinematic direct-light samples evaluate their original unoccluded RGB contributions; unshadowed lights are summed directly, positive shadowed contributions participate in a max-channel weighted streaming reservoir. The selected contribution is multiplied by sum(weight)/selectedWeight and the original physical visibility, so conditional expectation equals the original sum over the lights. RNG is separate from continuation; geometry, deep transmittance, ray bounds, per-groom continuation cap and material remain unchanged. Legacy shader and non-cinematic branch remain unchanged. Stochastic noise can differ; this is not an assertion of pixel-bit equality. With one positive shadowed light the estimator is exact. Six synthetic cases x 1,048,576 samples passed, 0/1 light exact, largest absolute statistical error .002309. Shader compiled Vulkan 1.3/SPIR-V 1.4 and passed spirv-val scalar layout. Baseline split shader compiled without define matched old SHA exactly.

## Real A/B/repeat
RT4BSafe binary DC4CC108...3C7B, one isolated named process, same driver/device/fixture and guide hashes, matched settings (three bounces, deep shadow=1, densities, light state), 1680x945. Fixed pose and disabled dynamics only in the disposable measurement to remove geometry variability. All 12 actual renders succeeded, no crash, normal exit. First reference had a cold/slow pipeline (309 sec compile; long sample 947/944 ms, full 1011 ms); do not count those inflated timings as speedup. Hot linked reference-repeat is the valid conservative baseline.

| Scope | Hot reference ms/sample | Candidate ms/sample | Reduction |
|---|---:|---:|---:|
| long only, 24 spp A/B | 446.230 / 436.210 (mean 441.220) | 361.703 / 344.870 (mean 353.286) | 19.9% |
| coat + long, 24 spp | 467.169 | 272.444 | 41.7% |
| coat only, 8 spp | 38.898 | 32.639 | 16.1% |

Global RGB MAE/255: long-only stochastic hot reference A/B .140, candidate A/B .140, cross .148. P95/P99 1/2 unchanged. Mane ROI MAE .667 vs .681 (repeat) and .733 cross; tail .736 vs .730 and .860 cross; RGB signed channel means close to zero. Full cross .178 vs first/reference-repeat .169, P95/P99 1/3 unchanged. Coat .395 vs .394, P95/P99 1/6 unchanged. Accepted at measured equal-spp quality; not proof for all lighting or temporal scenes. Original 3-bounce physical transport preserved. Report/images: `.captures/sac_rt5/nee_ab/render/`.

## Required edit safety regression
One uninterrupted full 00-36 stress suite: 37/37 real render steps, 81 timestamp rows, no errors, app/test exit 0, no forced close, crash files unchanged (129 sec). Prior TDR trigger canonical family add/undo/redo removed safely, object/generic groom operations, parent attachment deletion/undo (orphan ROI baseline 2, before 2802, delete 4, undo 2815), weighted rig guard, pose preview/cancel, joint add/edit/rename/delete/undo, edits while playback frame 1 to 8, paused render frame 9, reload and stable coat guide hash. Isolated config and autosave, original scene not saved. Report: `.captures/sac_rt5/nee_safety/render/report.json`.

## Distribution and next gap
Only validated split closest-hit source/Release SPVs replaced, both SHA256 684EA36CFC6287855AF44B6D20322F60C25A4DBD298024138DE580992B9866DB. Combined SHA 9B8C949AE7C78F2070D1EBF04799388752A7BB5507E704D5254F68C622D570E0 unchanged. RT4BSafe.exe uses candidate; RT3 main executable remains D4737133...EE28 and combined shader unchanged. No full Studio/Player build necessary for this shader-only package. No push. Tests: `scripts/test/check_hair_light_nee.py`, `rt_hair_rt_long_cost_ipc.py`, `rt_hair_rt_nee_ab_ipc.py`, existing `rt_hair_rt_edit_stress_ipc.py`.

Long trace is reduced, not solved: 353 ms/sample still too high. Next exact candidate: conservative 2-way micro-AABB partition for long segments only; retain same original analytic curve intersection, unique primitive ownership/opacity, measured traversal vs extra BVH build/VRAM, same guide/optics A/B, and full edit safety gate. Do not reduce density, bounces or deep shadow to chase FPS. Separate validation for playback/cinematic output and many-light scenes remains.
