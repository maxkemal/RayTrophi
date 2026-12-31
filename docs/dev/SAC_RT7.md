# SAC-RT-7 - single main EXE; isolated groom diagnosis

Status: main Studio promoted after default-path live stability test. One Studio EXE and one Player EXE in Release, no numbered test executables, no archive. User-authorized old experiment output deletion. Default micro route enabled for eligible long, thin grooms; RAYTROPHI_HAIR_RT_MICRO_OFF=1 explicitly selects the prior split/combined fallback. Prior RT6 96-spp local highlight difference is disclosed; no geometry density/bounce/deep shadow reduction or claim of bit-parity.

## Individual grooming diagnosis
Real 1680x945, 16spp, same device/final RT6 candidate, fixed frame15. Each A/B pair matched sampled guide hashes, optical variants matched visible mane hash. First harness incorrectly required all hidden guides to match across visibility cases including both bare renders, so it reported guide mismatch AFTER every render completed. App exit0/no TDR, original fixture not saved. Corrected permanent script checks comparable pairs. Numeric report and validated_pairs.json under .captures/sac_rt7/groom_cost/render.

| Scope | Regular RT (ms/sample) | Micro (ms/sample) |
|---|---:|---:|
| Bare | 24.246 | 24.163 |
| Mane | 124.250 | 67.810 |
| Forelock | 51.488 | 36.755 |
| Tail | 164.751 | 91.677 |
| Coat | 32.570 | 32.624 |
| Full | 249.381 | 132.207 |

Same visible mane, micro repeat 67.555ms, binary-shadow diagnostic 63.514, no-light-shadow diagnostic42.025, one continuation55.377, restored69.486. Compared with bare24.2, remaining direct visibility work ~26ms, non-shadow incremental cost ~18ms; not an additive decomposition of all GPU stages. No diagnostic quality switches deployed. Main default now actually uses the measured micro route, not the obsolete RT3 EXE.

## Hair arithmetic experiments
Zero radiant energy guard: original scene has Weak_Rim intensity zero; no contribution from that light, skip before direction, BSDF and shadow work. Per-light RNG remains independent. Compiled three shaders, Vulkan 1.3 scalar validation PASS. Same-guide 24 spp A/B/A: mane67.922/68.133->67.728ms, no shadows42.490/40.975->41.481, full131.746/143.466->131.251 (repeat variability; no meaningful speedup claim). Image MAE/255 full candidate .1681 vs repeat .1686, mane .1104 vs .1093. Accepted exact removal of work, no visible penalty; do not claim a large gain.

Inverse-CDF hint + exact dyadic cell verification: 1,048,576 float32 samples all exact old 16-level grid output, 97.75% direct cell, 1.98% 32-cell subtree, .27% old fallback. Real 48 spp A/B/A image diffs within repeat noise, but mane63.695/63.708->63.533 and full119.158/117.546->118.325, no material GPU gain. REJECTED; hair_transport.glsl restored byte-equivalent source, no fast variant deployed. Records fast_ab and zero_ab; temporary verified images deleted. Remaining expensive work dominated by traversal/visibility rather than this arithmetic. Do not tune by removing bounces/opacity.

## Hardware check
Actual RTX 3060 driver 621.24, Vulkan1.4.357. vulkaninfo enumerated VK_NV_ray_tracing, invocation reorder, motion blur, not VK_NV_ray_tracing_linear_swept_spheres; reorder hint NONE. Vulkan extension exists (https://docs.vulkan.org/refpages/latest/refpages/source/VK_NV_ray_tracing_linear_swept_spheres.html), but NVIDIA says hardware Linear Swept Spheres begins on Blackwell RTX50 and OptiX uses software fallback on previous GPUs (https://developer.nvidia.com/blog/render-path-traced-hair-in-real-time-with-nvidia-geforce-rtx-50-series-gpus/). For pre-Blackwell, evaluate DOTS (hardware triangle hair representation) versus actual analytic LSS using shared GPU data, same guides, optics and measured quality. Keep capability-gated native LSS as future lane for supported hardware. DOTS is a quality/performance trade-off, not an accepted change; do not claim parity before A/B. Other targeted candidates: measure intersection invocation/any-hit counts, adjacent same-fiber overlap, and wasted continuation after path budget, without speculative global payload ABI changes.

## Single main distribution and safety
Targeted VulkanBackend compile + existing tested Renderer object, link to isolated RayTrophiStudio.exe. Final actual default with no MICRO_* environment switch, log micro AABB89303040 + lazy UV variant active; 37/37 full edit/TDR repro/playback/reload, 83/83 timings, no errors, normal exit0/no TDR (89 sec). Orphan ROI baseline3, before2822, delete3, undo2795; coat guide SHA stable. Actual process receipt matches main promoted SHA C722E7391BC43457486DE1BC6D2576589C4D080F72093058837C0A7438F22059. No full Studio/Player build, Player binary unchanged. Atomic publication exact tested binary, source/Release matching closest-hit SPVs: legacy17e7aad7...d6f9, split a53b8fcc...7265, micro2cd6ba45...85ea. Existing common shadow lazy/micro bounds and split fallback stages preserved. No push.

Only x64/Release/RayTrophiStudio.exe and RayTrophiPlayer.exe remain. Old RT6 launcher removed. User authorized direct deletion: 26 old/temporary EXEs (incl native test executables and old backups), 391 generated render images, 1005 experimental/duplicate test SPVs, obsolete launcher; 1,814,808,072 bytes removed. No archive. Did not traverse junctions, did not delete fixture scenes, coverage/checker textures, character/scene assets, reports or source tests. Historical SAC_RT1..6 reports retain metrics/hashes, but old image/EXE/SPV paths intentionally retired. Reconstruct future disposable test runtime from current main and current shader set; no numbered EXEs in Release. Keep numeric reports and delete generated test render images after verification unless user requests them.
