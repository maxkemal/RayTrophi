# SAC-RT-6 - shared RT work and long-hair micro AABBs

**Superseded by SAC_RT7.md:** main Studio and default micro route consolidated; historical test EXE/image/SPV files intentionally retired at user request. Metrics remain historical.

Status: common mesh shadow PASS (default in the new separate candidate); micro bounds PERFORMANCE + SAFETY PASS, visual gate KISMI, opt-in only. Do not promote main RT3 or claim image equality. No density/continuation/deep-shadow cuts. No separate TLAS or duplicate segment stream.

## Shared path audit
Surface NEE already selects lights in one pass and skips zero radiant energy; later hits select one light, first hit intentionally samples directional and local classes to control variance. Opaque triangles bypass any-hit, and volume shadow returns at zero volume count. Horse Weak_Rim has authored intensity zero; RT5 NEE skips its shadow contribution, but its remaining hair sample/BSDF work is a separate early-out candidate. No new global light list or duplicated scene TLAS.

Identified exact redundant work in common triangle shadow_anyhit.rahit: uniform-opacity surfaces loaded triangle indices, UVs and material transforms even with no textures; cutout coverage and later opacity fetched the same texture twice. RT_SHADOW_LAZY_UV moves MaterialExt load inside medium boundary, skips UV/indices unless needed (glass face-normal indices preserved), retains both RGBA channels in one cached opacity sample. Material thresholds, face normal, transmission/dispersion, paper erosion, probe sentinels and alpha stochastic seed unchanged.

Real 32-object scene: uniform alpha, checker cutout, untextured glass and mixed textured alpha/transmission, plus opaque ground/cubes. Shadow-only and camera-visible controls. 24 spp production-old/reference/candidate/reference-repeat followed by three independent 48 spp reference/candidate pairs, identical camera/light/object lists. Old distributed shader and recompiled reference differ in binary SHA (source drift); production-old image control matched repeated noise on this fixture. Preserve old shader as fallback.

| 48 spp common route | Three reference GPU ms/sample | Three candidate GPU ms/sample | Mean reduction |
|---|---|---|---:|
| Shadow only | 8.855, 8.774, 8.708 | 8.626, 8.675, 8.654 | 1.45% |
| Camera visible | 50.523, 50.715, 50.767 | 48.881, 49.623, 49.653 | 2.53% |

24 spp camera ref mean50.651 vs candidate49.298; shadow-only neutral. 48 spp RGB MAE/255 camera ref-repeat .6061, candidate-repeat .6007, cross .6047/.6130, p95/p99 2/12; shadow-only .5419/.5391/.5439/.5404, p95/p99 1/20. No systematic bias, normal exit. Reports .captures/sac_rt6/shared_shadow_ab/render/report.json and shared_shadow_repeat/render/report.json. New shadow_anyhit_lazy.spv default when present in RT6 host; old shader/older EXE unchanged. No generic performance claim outside measured fixture.

## Micro AABB geometry
Private compute reuses one device-local segment SSBO; no CPU child/segment generation, duplicate segment, material or opacity stream. Two conservative bounds per selected long/radius-thin groom segment, original full LSS intersection and preserved global segment ID. Half-open owning primitive chosen from actual axial coordinate, not shading u. Existing static/dynamic partition/TLAS retained; per-groom nominal world span >8 mm and >12x radius proxy, independent of dynamics. Opt-in: even base/24-bit marker guards, 96 MB added AABB cap, guarded allocation/fallback, no new public/wide header. No extra steady-frame fence.

V1 24 spp frame15, actual dynamic flags and sampled guide hashes stable:
- long230.234/232.155 ->124.979 ms (-45.9%); full239.344/236.951->127.513 (-46.5%). Coat31.878/31.930 vs31.900; bare24.195/24.136 vs24.123 (neutral).
- live animation full3.90/3.87 ->5.30 poses/s (+36.4%). Stable GPU prepass expand13.826->15.033, BLAS15.033->24.865 ms: +11.04ms total, much less than trace savings. 134/134 GPU timestamps.
- Long micro buffer89,303,040 bytes; full peak VRAM4.783->5.008 GB (+225MB incl AS/scratch). 6.735M original segments remain, 1.860M long originals use two AABBs each.
- Local 24 spp highlight differences larger than repeated noise. V1 not accepted unconditionally.

V2 adds 0.1% length margin plus rounding margin, clamps boxes to actual original GPU AABB (no extra outside-box candidates). 1.2M analytic surface samples inside original box retain ownership; median box surface-area proxy .5316. 600k synthetic rays: 303,805 old hits, V1 seven misses, V2 one erroneous original cap root (64.45 micrometers off surface), zero valid-surface misses in sample. Not proof of all rays. Original float quadratic may produce inaccurate cap hits and traversal ties/order can differ.

## 96 spp V2 quality gate
Same device/fixture/frame/optics and sampled guide hashes; A/B/B2/A2, verified 96 spp images. Timing ring retains first 63 dispatch measurements; use those not cold warmup. First two harness attempts rendered images but failed the ring-length assertion and closed normally; final retry corrected timing only.

| Scope | Reference A / A2 GPU ms/sample | Micro B / B2 | Mean reduction |
|---|---|---|---:|
| Long | 264.270 / 272.229 | 101.290 / 99.960 | 62.5% |
| Full | 274.544 / 276.318 | 107.616 / 109.871 | 60.5% |

Long repeat A/A2 .0628, B/B2 .0625 global RGB MAE/255; cross .1410, P95/P99 1/3 vs1/1 repeats. Mane ROI .177/.175 repeat vs1.580 cross; tail .202/.199 repeat vs .959 cross. Full repeat .0675/.0672, cross .1456, P95/P99 1/3. Signed mean near zero (<.011/255). Visual inspection shows similar silhouette/density but local highlight difference persists beyond stochastic repeat noise; no exact radiometric/bit parity claim. Geometry/optics not simplified, user visual acceptance required before default. Images .captures/sac_rt6/quality_v2/render/full_A.png and full_B.png, long_A.png and long_B.png. V2 28/28 timestamps. Legacy numerical hits and adjacent AABB overlap/order need further exactness audit before promotion, not blind third tuning.

## Safety and delivery
V2 micro alone37/37 full stress,83/83 timestamps, exit0/no TDR. Final integrated candidate with common lazy shader and micro enabled again37/37,83/83 timestamps, normal exit0, no crash file changes (94 sec). Prior canonical groom TDR add/undo/redo, generic-groom fallback, object delete/undo (orphan ROI baseline3, before2802, delete3, undo2815), weighted rig guard, joint add/edit/delete/undo, live playback frame11 and reload, coat hash stable. Isolated fixture/config/autosave, original scene not saved. Report delivery_safety/render/report.json.

Targeted Studio VulkanBackend + Renderer compile/link, Player /Zs2/2, native original/new segment ID partition/fallback PASS, guard/audit and SPIR-V validation PASS. All three old split SPVs recompiled bit-identical. Five NEW SPVs copied source/Release; no existing shader replaced. Shader plan complete micro trio + bounds compute + lazy common. Final separate x64/Release/RayTrophiStudio_RT6Micro.exe SHA3430FA558DD4B059FF29445AF0E0005236DD6D5D57214328E11F8B6F9F4587A2. Default only common lazy shadow; x64/Release/Run_RT6Micro_Test.cmd or RAYTROPHI_HAIR_RT_MICRO_ON=1 enables micro. Main RT3 SHA D4737133...EE28, RT4BSafe SHA DC4CC108...3C7B unchanged. No full Studio/Player build, no push.

Next: user visual comparison 96 spp before micro default. Long trace ~101ms/sample still not universal solution. Audit robust LSS quadratic/cap numerical cases and unique any-hit semantics; do not reduce density/transport quality. Common shader accepted due exact conditional reads and repeatable gain; broader scenes/many lights need independent measurement.
