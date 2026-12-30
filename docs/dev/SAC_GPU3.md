# SAÇ-GPU-3 — raster uzun fizik ve CPU beklemesi (31.12.2026)

## Kök neden / doğruluk
GPU-2 A/B 60 tick max 23–28 mm hatası aynı girişlerde bile birikiyordu. Aşama audit: integrasyon bit eşit, komşu ve temas fazlarında ilk ayrışma. GPU yaklaşık division/sqrt FMA residual düzeltmesi; sqrt(nextDown(1)) / 1/nextDown(1) yarım ULP köşesinde normalizasyon exact midpoint karşılaştırması. Hassas düzeltme yalnız tick input normalizasyonuna; hot solver önceki RN aritmetiğinde.
- Gerçek 61-pose 2432 guide x16, 60 tick, 2.334.720 p + aynı prev: **bit eşit 0 mm**. Final GPU mean .722ms, median .622, P95 .858, CPU4.490ms; önceki A/B hatalı shader test-only kalır.
- Üç gerçek canlı tick input fixture (goal/norm/caps/planes, tüm float): GPU mode5 **0 mismatch**. test_hair_gpu_tick_inputs.cpp ve optional RAYTROPHI_HAIR_TICK_INPUT_AUDIT=<path prefix>; fixture .captures/sac_gpu3/live_tick_audit/input_{0,1,2}.bin. test_hair_gpu_solve.cpp final üretim SPV ile tekrar PASS. Canlı shadow 53 frame, 130 ticks, 8.249.344 simulation p/prev + presented p/prev örneği **bit eşit 0 mm**. Dökümler live_final_verify/physics_verify.log, final_native.log, final_input_audit_*.log.
- Shader source/Release SPV hash SHA256 80FFC8BA53E583FAF7B38454718DD0ECE4B1D4B374C6B540A156726543472C6A, Vulkan1.2+1.3 spirv-val. 1 SSBO/16 B push, RT ABI değiştirilmedi.
- Uzun guide GPU history p/prev + presentation on same raster VkDevice. Clock/topology CPU küçük metadata, previous/current goal/norm/caps/planes pose upload, fixed ticks GPU interpolation, GS + collision + presentation. No per-tick CPU input or CPU solver; normal readback zero; explicit CPU edit/serialize/BVH/RT mode switch/device teardown materialize, GPU state never crosses devices. Async same queue; raster copy's fence protects stage reuse; unconsumed fallback wait only if needed. Explicit opt-in via RAYTROPHI_HAIR_GPU_PHYSICS=1; default on tested NVIDIA discrete Vulkan, 0 disables, unsupported path CPU. GPU3 raster phase only, RT authoring remains CPU fallback.
- CPU remaining long root/goal pose/skin support preparation narrowed to CSR shape demand in exact shape/delta order, 7184/116529 demand, 8 live full ShapeBase comparison 0 mismatch. Cached neck support anchors used; bind-cold region retained. Not all geometry prep GPU-resident; no claim of entirely eliminated CPU work.

## CPU % gerçek kök neden
Windows process user+kernel CPU time / elapsed / logical processors, measured inside same 4s playback intervals, not startup. Same EXE, scene 1,111,872 hairs, 24fps authored clip:
- Old active wait (GPU solver already GPU-resident): normal 51–53 submitted FPS, process CPU 89.94–93.06%; capture 24.96–25.20 FPS, CPU 92.23–93.24%; hidden 8.15%. User's observed 96% reproduced; no CPU physics ticks so worker wait suspected.
- OMP_NUM_THREADS=4 + OMP_WAIT_POLICY=PASSIVE A/B: normal31.25–32.25 FPS/11.84–12.79% CPU, capture22.42–22.91/4.64–5.28%; do NOT restrict all worker counts.
- Only OMP_WAIT_POLICY=PASSIVE, same EXE, no thread-count cap: 64.0–71.71 normal/8.27–11.20%, capture33.24–33.36/6.73–6.78%, 10/10 PASS. CPU busy-spin identified.
- Main setting alone too late (vcomp preloaded); delay-load VCOMP140 + early per-process passive default (preserve explicit env), no external env and no thread-count override: **10/10 PASS**. Studio VCXPROJ/CMake flags reflect actual candidate link. No Player startup policy change here.

## Nihai performans: default startup, no external env
| Case | submitted FPS | process CPU % | GPU poses / ticks | CPU solver / materialize / stale-wait |
|---|---:|---:|---:|---:|
| normal1 |65.74|10.76|98/245|0/0/0|
| normal2 |71.69|8.94|98/245|0/0/0|
| capture1 |32.99|7.70|98/245|0/0/0|
| capture2 |32.99|6.56|98/245|0/0/0|
| reappear |72.92|9.79|98/245|0/0/0|
| hidden |163.84|6.71|0/0|0/0/0|
Measured submitted FPS includes repeat presentation of the 24 FPS authored animation; actual authored frames advance continuously, GPU physics 60 Hz. Shape CPU ~3.7–4.0ms/unique pose, physics pose pack ~1ms, GPU async no host submit wait. Reappear roots max .000345mm, VRAM 2.269GB, no fallback. Visual 7/7 + residency, held guide SHA same, bright-mask center 1.094px; RT color parity separate.
Final candidate SHA256 2FF4E080E6B92A79DA23C2415C8ED1374FEA6E4381F26745BB3860C260D1CBF5, x64/Release/RayTrophiStudio_GPU3.exe, app exit0/no crash. Main Studio EXE unchanged, seven targeted x64 Studio objects and prior successful link inputs, standard full Studio build still required. Player /Zs only.
Reports .captures/sac_gpu3/live_delay/fur.json, live_final_verify, live_final_normal, live_omp4, live_passive, live_startup, final_native.log; actual CPU usage verified, no full-domain promises. Source test rt_hair_gpu_full_ipc.py measures CPU process time and expects resident no CPU/readback. **Raster acceptance PASS under 30 submitted FPS gate; cinematic Vulkan RT is next**: reuse own RT device GPU history, direct guide/child data, static RT skin data and AS timing + HDR hair parity. BÖL-1 not started.
