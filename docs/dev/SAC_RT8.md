# SAC-RT-8 — portable hair geometry capability and measured alternatives

**PARTIAL:** native feature/endpoint proof passed; native BLAS, pipeline and live renderer are not implemented or accepted yet. Both triangle alternatives fail the quality/cost gate. Release stays on the standard Vulkan procedural micro-AABB/analytic path from RT7; no shader, EXE or project settings changed.

## Capability contract
- Select by Vulkan extension and physical-device feature, actual enabled API/maintenance5, successfully created and installed native geometry/pipeline; never use GPU marketing model/PCI vendor as a substitute.
- If native LSS is ready and accepted, prefer it. If it is absent/disabled/fails, select the validated portable path. A triangle candidate must be explicitly accepted before `dotsReady`; current measurements leave it false. Analytic micro-AABB is the current portable production choice, plain analytic fallback remains.
- Private `HairRtGeometrySelection.h`: 64 input combinations tested; actual device query RTX 3060 reports hardware RT yes, native extension 0, native feature 0, maintenance5 1. SDK 1.3.275 does not include native LSS declarations; the feature ABI compatibility is private. Native endpoint GPU packing passed at 262,144 original segments, 8,388,608 B (32 B per pair), max absolute error 2.98e-8. The host-visible readback dispatch is a correctness test, not a device-local performance estimate. Native pipeline enabling, built-in intersection group, shader compiler validation and hardware acceptance remain required.
- [Khronos native LSS proposal](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_ray_tracing_linear_swept_spheres.html), [Khronos extension reference](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NV_ray_tracing_linear_swept_spheres.html), [GLSL extension](https://github.com/KhronosGroup/GLSL/blob/main/extensions/nv/GLSL_NV_linear_swept_spheres.txt), [Vulkan Headers](https://github.com/KhronosGroup/Vulkan-Headers). No external SDK runtime or copied RTXCR implementation.

## Real GPU geometry/trace benchmark
RTX 3060, standard Vulkan KHR acceleration structure + ray query. Fixed 16,384 wavy strands x 16 segments, 262,144 original segments, 65,536 camera-like and 65,536 shadow-like deterministic rays. Original 80 B segment records shared, derived geometry generated on GPU; no child density, radius settings or material change. Median 5 warmed trace dispatches. Standalone synthetic geometry/ray-query test, not Studio path-trace frame timings; builds are full BLAS builds, not animation refits. Result below uses a numerically recentered analytic test quadratic and projected sphere distance to avoid cancellation in micron radii. The first benchmark is superseded, not used for decisions.

| Geometry | primitives | derived bytes | BLAS bytes | expand ms | BLAS build ms | camera ms | shadow ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single AABB analytic | 262,144 | 6,291,456 | 9,809,792 | 0 | 1.616 | 0.993 | 0.981 |
| Four-triangle DOTS | 1,048,576 | 37,748,736 | 73,346,688 | .819 | 7.040 | .819 | .831 |
| Eight-triangle conservative hybrid | 2,097,152 | 75,497,472 | 146,691,584 | 1.604 | 13.522 | .963 | .931 |
| Two micro AABBs analytic | 524,288 | 12,582,912 | 19,617,664 | .187 | 3.007 | .684 | .694 |

- Micro versus DOTS: ~16.5% lower camera trace, ~16.4% lower shadow trace, ~2.3x faster full BLAS build, ~3.74x smaller BLAS. Micro matched **all 65,536 camera and 65,536 shadow hit flags, exact nearest camera t** against the standalone unsplit analytic reference.
- DOTS camera: 7 false negatives, 743 false positives, 49,462 closest-t discrepancies >1um, max 62.78 mm. Shadow: 42 misses, 691 false positives. Hybrid camera flags exact but 49,408 closest-t errors >1um, max 0.110mm; shadow 21 misses. Neither is accepted. The hardware triangle committed t cannot be changed by accepting an any-hit candidate.
- Independent 600k single-segment ray coverage: 270,245 analytic hits; radius-scaled DOTS recall 94.12%, precision 96.00%; conservative hybrid cap candidate with analytic rejection recall 99.891%. These are synthetic coverage figures, not image metrics.
- Current micro bounds implementation and stable main remain untouched. Note: hair_intersection.rint still uses classical sphere/quadratic discriminants; recentering in the test exposed sensitivity. A **separate** candidate should compare stable production intersection against a double-precision oracle and fixed-guide cinematic render and performance, not be mixed silently into this change.

## Reproduction
From repository root, VS x64 Native Tools command prompt + Vulkan SDK:
```bat
mkdir docs\dev\.captures\sac_rt8
"%VULKAN_SDK%\Bin\glslc.exe" --target-env=vulkan1.2 scripts\test\hair_rt_alt_geometry.comp -o docs\dev\.captures\sac_rt8\alt_geometry.spv
"%VULKAN_SDK%\Bin\glslc.exe" --target-env=vulkan1.2 scripts\test\hair_rt_geometry_bench.comp -o docs\dev\.captures\sac_rt8\geometry_bench.spv
"%VULKAN_SDK%\Bin\spirv-val.exe" --target-env vulkan1.2 docs\dev\.captures\sac_rt8\alt_geometry.spv
"%VULKAN_SDK%\Bin\spirv-val.exe" --target-env vulkan1.2 docs\dev\.captures\sac_rt8\geometry_bench.spv
cl /nologo /EHsc /std:c++20 /O2 /DNOMINMAX /I"%VULKAN_SDK%\Include" scripts\test\test_hair_rt_geometry_bench.cpp "%VULKAN_SDK%\Lib\vulkan-1.lib" /Fo:docs\dev\.captures\sac_rt8\rt_geometry_bench.obj /Fe:docs\dev\.captures\sac_rt8\rt_geometry_bench.exe
docs\dev\.captures\sac_rt8\rt_geometry_bench.exe docs\dev\.captures\sac_rt8\alt_geometry.spv docs\dev\.captures\sac_rt8\geometry_bench.spv
python scripts/test/check_hair_dots_coverage.py
```

Prototype shader sources are in `scripts/test`, so the production shader batch does not ship unused variants. Temporary executable/object/SPVs removed after the test. Numeric result only retained.

## Final raw result
```
Device NVIDIA GeForce RTX 3060 nativeExt 0 nativeFeature 0 maintenance5 1

64 capability combinations PASS (actual pipeline readiness mandatory)

native endpoint pack bytes 8388608 gpuMs 33.3853 maxAbs 2.98023e-08 PASS (geometry data only)

mode 0 segments 262144 primitives 262144 geometryBytes 6291456 blasBytes 9809792 scratchBytes 19964416 expandMs 0 buildMs 1.61562 tlasMs 0.029792

rays 65536 mode 0 shadow 0 gpuMs 0.992704 hits 49536 visits 1423899 accepted 56282

rays 65536 mode 0 shadow 1 gpuMs 0.98128 hits 44966 visits 1249680 accepted 44966

mode 1 segments 262144 primitives 1048576 geometryBytes 37748736 blasBytes 73346688 scratchBytes 22185088 expandMs 0.81936 buildMs 7.03971 tlasMs 0.029248

rays 65536 mode 1 shadow 0 gpuMs 0.8192 hits 50272 visits 57633 accepted 55767 matching 49529 missed 7 extra 743 tDiffAbove1um 49462 maxTErrorM 0.0627816

rays 65536 mode 1 shadow 1 gpuMs 0.830944 hits 45615 visits 54977 accepted 45615 matching 44924 missed 42 extra 691 tDiffAbove1um 0 maxTErrorM 0

mode 2 segments 262144 primitives 2097152 geometryBytes 75497472 blasBytes 146691584 scratchBytes 44369024 expandMs 1.60416 buildMs 13.5216 tlasMs 0.029696

rays 65536 mode 2 shadow 0 gpuMs 0.963424 hits 49536 visits 83272 accepted 55722 matching 49536 missed 0 extra 0 tDiffAbove1um 49408 maxTErrorM 0.000109836

rays 65536 mode 2 shadow 1 gpuMs 0.931136 hits 44945 visits 64523 accepted 44945 matching 44945 missed 21 extra 0 tDiffAbove1um 0 maxTErrorM 0

mode 3 segments 262144 primitives 524288 geometryBytes 12582912 blasBytes 19617664 scratchBytes 39928320 expandMs 0.187328 buildMs 3.00704 tlasMs 0.030336

rays 65536 mode 3 shadow 0 gpuMs 0.684352 hits 49536 visits 752571 accepted 54175 matching 49536 missed 0 extra 0 tDiffAbove1um 0 maxTErrorM 0

rays 65536 mode 3 shadow 1 gpuMs 0.694464 hits 44966 visits 675925 accepted 44966 matching 44966 missed 0 extra 0 tDiffAbove1um 0 maxTErrorM 0


```
