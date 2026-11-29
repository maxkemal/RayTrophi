# Phase 3A Vulkan presentation

Studio and Player expose `viewport.get_presentation_status` and
`viewport.set_presentation_tier` through IPC. Studio exposes the same
operations under `rt.viewport` in Python. Player's Render and lighting panel
offers the same selector.

- `automatic` preserves the previous viewport controls.
- `fast_raster` blocks RayFusion AS upkeep and RT consumers. On a transition
  from Hybrid, existing allocations may remain resident for reuse.
- `hybrid_rayfusion_rt` requires hardware RT and ray query. The raster FSR
  path uses HDR color, device depth, object and camera motion, and a reactive
  mask when the FidelityFX runtime is available on Windows and upscale is
  enabled. It renders at the FSR quality-mode ratio (quality 0.667,
  balanced 0.588, performance 0.5, ultra performance 0.333, Native AA 1.0
  per axis) and outputs at the display extent. Raster TAA handles fallback.
  - Contract (`RasterFsr.cpp`, dynamic-resolution style): all raster targets
    keep their display allocation. The scene draws into the top-left
    render-size region; its G-buffer, depth and motion use the same region.
    The viewport, scissor and render area match that region. Pixel-indexed
    passes take the render extent: RT shadow, screen GI, reflection, sky,
    clouds and the volume/SDF fallback.
  - The transmission snapshot is sampled by normalized UV. Its size is set
    to the render extent. Changing the scale drains the frame ring once,
    before recording. The snapshot and glass pipeline are then recreated,
    and both TAA and FSR history are reset.
  - After FSR, the display-size output replaces HDR. A NEAREST blit rebuilds
    a display-size depth from the render-size region. Post, DoF, cloud
    compositing, LDR overlays and the selection mask then read display
    inputs. Overlays after FSR use the unjittered camera.
  - Choose **Native AA** in FSR Quality, or pass `quality="native_aa"` to
    `render.set_upscale` over IPC or `rt.render.set_upscale` from Python.
    FSR applies temporal AA at the display extent. Player's render profile
    accepts the corresponding `upscale_quality` value. Devices without
    D32 blit support also use native scale as the fallback for reduced
    qualities. A failed SDK dispatch at reduced scale stretches the HDR
    region to the display.
  - `SceneGlobals.postC.xy` carries the scene extent, i.e. the render
    extent while reduced FSR is active (`MaterialPreviewShadow.cpp`). The
    glass blur texel, the local-UV refraction fallback and the SDF dielectric
    then match the render-size snapshot. No shader or ABI change was needed.
  - Acceptance: `rt_phase3_rt_fsr_motion_ipc.py` checks reduced qualities,
    Native AA and the return to a reduced extent through the published
    scale and a growing dispatch count.
- `full_vulkan_rt` can directly present the tonemapped GPU image in Windows
  Player on KHR Vulkan 1.3. Studio and unsupported Player configurations
  resolve to an appropriate raster tier. The tier is active after the first
  successful direct GPU publication. Capture explicitly requests the LDR
  staging copy. RT SVGF and FSR obey the render settings. Native AA uses
  matching render and display extents on eligible moving RT frames. First activation
  may wait for the RT pipeline to compile.

Skinned RayFusion BLAS refits hash the palette entries referenced by each
tracked raster mesh. Explicit Hybrid uses an eight-refit round-robin limit and
a two-millisecond host recording target per raster frame. Work is submitted
on the viewport queue with barriers and followed by the existing TLAS update.
Topology changes and TLAS resource replacement can use the drained fallback.
The scheduler still needs projected-size and frustum priorities.

The frame-ring raster path retains device-side positions from accepted frames.
The optional `material_preview_skinned_motion.spv` variant reads those
positions as vertex input 12, binding 6. The regular pipeline and frames
without valid history use current positions.

The RT path keeps GPU positions from the previous accepted trace by BLAS.
Closest-hit reconstructs the previous position using the hit triangle and
barycentric coordinates. The RT motion pass rejects unavailable history.
`render.motion_stats` reports `skinned_motion_dispatches`. The counter reports
valid skeletal history supplied to a trace. Visibility and the measured
vectors still require an animated scene during acceptance.

After the consolidated build, run the tier and budget IPC acceptance scripts
from a separate terminal while Studio or Player is open. The budget fixture
requires an animated skinned scene with available hardware RT and ray query.

```powershell
python scripts/test/rt_render_presentation_tiers_ipc.py
python scripts/test/rt_skinned_as_budget_ipc.py
python scripts/test/rt_phase3_rt_fsr_motion_ipc.py --player
```
