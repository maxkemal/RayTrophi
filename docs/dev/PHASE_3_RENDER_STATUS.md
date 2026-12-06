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

## Player Full RT sample cost

For an A/B run, open the same moving scene in Windows Player, select Full
Vulkan RT, keep the camera, resolution and bounce budget fixed, and turn
FSR off. Use `--svgf` to enable two à-trous passes for both readings.
Without this flag, turn SVGF off for the raw comparison. From a separate
terminal run:

```powershell
python -B scripts/test/rt_player_sample_cost_ipc.py --svgf --leave-at 2
```

The script compares fixed 1 and 2 spp using 64 camera RT GPU timestamps per
setting. It reports RT frames per second, median GPU milliseconds per frame,
and the median difference. Omit `--leave-at 2` to restore the previous
sample setting. The sample change also restarts accumulation, so keep the
scene animated throughout both measurements.

`render.set_rt_sampling` takes `samples_per_frame` equal to 1, 2, or null.
Both fixed counts disable adaptive skipping during the measurement. Null
restores the normal policy. The override is session-only. `render.rt_sampling`
reports the request and the sample count used by the last submitted frame.
Python exposes the same operations as `rt.render.set_rt_sampling` and
`rt.render.rt_sampling`. The two-sample frame records two ray dispatches
before one SVGF invocation, tone map and presentation. SVGF receives the
accumulated radiance and variance from both samples and the geometry,
motion and gloss guides from the first. The camera RT timestamp covers the
two dispatches and their intervening GPU barrier. The script reports SVGF
GPU time separately when available.

## SVGF shading history

SVGF keeps geometry reprojection and uses a separate test for shading that
has changed on a tracked surface. Triangle hits provide a gloss guide from
the resolved roughness, specular and clearcoat. Neighboring pixels on the
same surface must support a luminance change before the shader shortens
history. The test responds to both edges of a moving shadow, including on
stationary receivers. Confirmed changes also limit spatial feedback into
the next frame so that a blurred edge is not repeatedly accumulated.

After restarting Player to load the updated shaders, reproduce the same
camera view at 1920×1080, Bounce 2, FSR off, SVGF on with two à-trous passes
and history limit 8. Check the leading and trailing reflection and shadow
edges while the balloons move. Check a nearby stable surface at the same
time for new noise or flicker. Compare the SVGF GPU time and RT FPS to the
previous shader at the same settings. Motion-vector debug colors still
describe surface movement.

## Player Debug HUD and Native AA history

The full Debug HUD shows the active render path, effective AA mode, and the
scene input and AA result sizes. The viewport and window sizes are separate.
The HUD polls the presentation, upscale and raster TAA status without
synchronizing the GPU. When FSR pauses on a settled RT view, it shows the
native-resolution fallback.

Full RT Native AA on raw input uses a transparency and composition mask
to reduce old shading locks where a same-surface reflection or shadow has
changed coherently. Current luminance is saved before FSR, and the previous
luminance sample is reprojected using surface motion and the jitter delta.
Geometric rejections still drive the existing reactive mask. The new mask
is absent on raster, reduced-resolution FSR modes and SVGF input.

At 1920×1080, Bounce 2, 1 spp and SVGF off, compare
`render.set_upscale(shading_history=false)` and `shading_history=true`
along the same camera path. Both should report equal source and destination
extents with Native AA. Look for reflection and moving-shadow trails, noise
on stable surfaces, and compare `render.upscale_stats` GPU times. In a
separate HUD check, compare Full RT Native AA, one reduced FSR quality and
raster TAA. Verify the HUD matches IPC in a narrow and wide window, at
supported UI scales, and after toggling it with F1 and switching the render
mode with the Player controls. The shipping debug HUD uses the same status
the IPC checks exercise.

## RT surface fill lighting

Full RT surface lighting evaluates every unshadowed directional light at
each shaded surface point and samples one light from the remaining set.
The remaining-light probability excludes the fills. The fills retain their
authored angular spread and skip visibility and volume-shadow rays. This
applies to triangle surfaces, dielectric interfaces and shaded fluid
isosurfaces.

For the balloon room comparison, use 1920×1080, Bounce 2, 1 spp, FSR Native AA,
SVGF off, and the same `shading_history` setting. Confirm the light list
contains one shadowed and one unshadowed directional light. Compare the
same camera path before and after restarting Player with the new shaders.
Record the RT trace time and check noise near the shadow boundary and in
indirectly lit areas. A shadowed light can be evaluated more often now,
so measure its GPU cost alongside the image.

## Full RT billboard overlay and wet paint cost

Windows Player draws the scene's existing particle billboards after Full RT
tone mapping. The overlay uses the same host and GPU particle data, appearance
lookups, blend order and compaction as raster. The overlay seeds depth from
the RT first-hit image so walls and opaque objects occlude the particles.
Fluid sphere instances remain in their existing geometry path.

After the Player build, run the same balloon room camera in Full RT at
1080p, Bounce 2, 1 spp and the intended AA/SVGF settings. Pop balloons during
the Burst window and let the painted room run during the final window:

```powershell
pwsh -File scripts/test/Measure-PlayerGpuPasses.ps1 -FullRT -IdleSeconds 5 -BurstSeconds 8 -PaintedSeconds 5
```

The probe reports RT frames per second plus camera RT, SVGF filtering,
particle compute and wet paint GPU times separately. The camera RT capture
has up to 64 timestamps per phase. Without `-PopBalloons` the probe does not
pop balloons itself. During the burst confirm that
`viewport.get_presentation_status.direct_rt_billboard_draws` increases,
visible spray is occluded by opaque objects and the draws return to zero
when particles expire. Compare raster vs Full RT, resize at least once
with the effect active, and check capture includes the same particles as
direct presentation.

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
