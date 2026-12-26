# Studio USD import

## Reader choice and cost

OpenUSD 26.08 composes external references and nested PointInstancers in the native
reader. All four counts match the separate Blender 5.3 pxr traversal on all 40 files.
See [measurements](USD_MEASUREMENTS.md). TinyUSDZ (Apache 2.0) was considered for
its smaller footprint. Its composition parity on these packs was not established.
No size or speed numbers are assumed for it.

The x64 Release probe (reader plus test harness) took 10.65 seconds to compile and
link and was 110,592 bytes. Actual Studio executable delta and build time are pending.
18 OpenUSD DLLs total 19,126,784 bytes plus 6,735,663 bytes of plugin resources.
The SDK uses the Python 3.11, zlib and TBB runtimes already shipped with Studio.
The reader never invokes Python, Blender or a converter. The Player links no USD code.
Ship the SDK license and third-party notices, including the Tomorrow Open Source
Technology License 1.0 (modified trademark clause). See
[OpenUSD](https://github.com/PixarAnimationStudios/OpenUSD/blob/release/LICENSE.txt)
and [TinyUSDZ](https://github.com/lighttransport/tinyusdz).

## Setup

Run scripts/dev/Install-OpenUsdSdk.ps1 once before building Studio x64 Release.
The installer checks the pinned conda-forge archive and requires bsdtar with zstd.
For an offline install pass -Archive with the downloaded .conda file.
RayUsdRoot may override the installed Library directory. Studio's targets verify
the SDK and deploy the DLLs, license and usd/ resources next to Studio. Keep these
together. Use matching debug runtimes for a debug port. Rebuild both Studio and
Player after the InstanceTransform layout change. The SDK is for Studio only.

## Workflow

File > Import Model accepts .usd, .usda, .usdc and .usdz. Use trusted local stages
since composition can load referenced files. The same entry is exposed by
IPC scene.import_model (FilesRead + SceneWrite) and Python rt.scene.import_model(path).
A successful request queues one background read. On a later frame use
scene.usd_status (Read) or rt.scene.usd_status(). Do not block the main thread by
polling from a Python loop. States are idle, reading, done and error. On success
inspect prototypes, instances, triangles and expanded. On failure inspect error.
Remote workspaces with enforced path roots reject USD imports because checking the
root layer alone cannot authorize every composed asset. Recipe studio_usd_import.

For static prototypes the main thread registers one hidden local TriangleMesh per mesh path and a group
of placements referencing that mesh. Save an RTP copy to carry these into Player.
Groups with affine corrections store extended inline rows (the original ten fields
and an optional row-major 3x3 matrix). Other groups retain the original binary codec.
Old readers discard the correction. Compare before and after save, including tilted
non-uniform branches, CPU picking and Vulkan visibility with no extra origin copy.

The preflight limits are 10 million unique triangles, 10 billion conceptual triangles,
1 million placements and 4,096 meshes. Prototype geometry is never multiplied by
placement count. The default pose uses the stage unit and Y/Z up axis, polygon fans
(convex faces), indexed st, authored normals or flat fallback, face subsets and
constant UsdPreviewSurface diffuse, opacity, metallic and roughness. See the animation and
texture support below. For concave polygons
triangulate before export. The standalone scripts/test/usd_native_probe.cpp checks
decoded lengths, total counts and scripts/test/axis.usda. Pass a second argument
of 100 on a large tree to exercise the preflight failure. Studio UI, project roundtrip
and render tests require the user build.

## C14 import coverage

Use the same Studio menu, Python or IPC entry points above. The C13 Studio
target deploys usd_usdSkel. The size measurements above predate that dependency.
Status adds textures (unique compressed assets), texture_warnings (unresolved or
unsupported input connections), skeletons, skinned_meshes, animated_objects
(rigid meshes) and clips (skeletal plus rigid takes). Counts apply to this import.
A stage containing only a skeleton is valid.

* PreviewSurface inputs can resolve UsdUVTexture assets from external layers
  and USDZ packages. Studio uses the first st channel, RGB and scalar swizzles,
  color space and scale/bias for base color, emissive, opacity, normal, roughness
  and metallic. A missing asset falls back to the scalar and increments warnings.
  Decode failure aborts registration. The reader allows up to 4096 images,
  128 MiB per encoded image and 512 MiB total. Decoded maps are limited to
  16384 pixels per dimension, 64 Mi pixels each and 256 Mi pixels combined.
* UsdSkel joints are parent-first. Each skeleton gets an independent Studio
  model prefix and palette range. Geometry bind matrices transform points and
  inverse-transpose normals before face expansion. Indexed or constant skin
  weights follow the mesh joint order and are reduced to the strongest four
  normalized influences. Skins bypass static scatter. The first selected
  skeleton take is the default. Rigid tracks include ancestor world transforms.
  Clip variants are read through the stage session layer without saving changes.
  The import limit is eight million sampled matrices. Time codes are converted
  at the stage rate. A final frame hold protects the loop endpoint.
* Scope is linear blend skinning with usable bind and rest matrices, a single
  placement per animated mesh and TRS animation. PointInstancer motion, blend
  shapes, procedural shader graphs,
  UDIM, UV transform networks and HDR precision are outside this path.
  Static geometry uses the stage start for sampled points and UVs. Topology
  changes are not animated. Unsupported skin bindings can fail the import.

### Checks

Run the C13 native test and Blender motion script from USD_EXPORT.md. Then pass
--motion and the absolute path of blender-motion.usdc to the native test. It
reconstructs a deformed vertex from imported channels and requires X=5 then
X=6.5. The four-format tests verify image bytes and channels, two skeletal
takes, three rigid tracks/takes, and the expanded skin weights. The USDA test
also swaps the local joint order and rejects a bad index.

In Studio, import motion.usdz into a project copy with an existing rig. Check
one new skeleton, one skin, two moving objects, five takes, one texture and zero
texture warnings. Compare frames 0, 12 and 24, switch clips, inspect material
alpha, save and reopen RTP. Repeat through scene.import_model and poll
scene.usd_status on later frames. Confirm existing rig bindings are unchanged.

## C15 hair and cloud import

The C15 Studio target deploys usd_usdVol from the same OpenUSD SDK. The
existing menu, Python and IPC path reports hair_groups (source prims),
hair_strands, hair_points (before Studio resampling), volumes (loaded fields),
volume_cpu_only (at least one GPU upload failed) and clouds.

* Visible open BasisCurves become independent guide grooms. Nonperiodic cubic
  Bezier, B-spline and Catmull-Rom strands are sampled into polylines. Pinned
  curves use the control polygon. Constant, uniform, vertex and varying widths
  are supported. Transform scale is averaged across axes for the diameters.
  Studio groups by guide size, expands two and three points to four and five,
  and resamples longer strands to sixteen. The first display color is shared.
  Closed loops, PointInstancer strand prototypes and live bindings are excluded.
  At most two million strands and sixteen million points are accepted.
* A UsdVolVolume density relationship must resolve to an OpenVDBAsset with a
  named float grid. The composed field transform includes stage axis and units.
  If a different float grid would be chosen by Studio, the importer isolates
  the requested grid in its private copy. Files are limited to 512 MiB each,
  1 GiB total, 256 volumes. Import trusted assets only. Compressed size is
  not a limit on decoded memory. Cached .vdb files remain under UsdVolumes in
  the Studio user profile because RTP references them. Keep them with the project.
* With no active destination clouds the editable recipe is restored and its
  redundant snapshot is skipped (editable). An active sky is preserved. In that
  case the baked field loads as a volume (snapshot), or existing_sky_kept is
  returned if no field exists. To restore an editable recipe into such a scene,
  disable its existing layers before import. No recipe gives none.
* Use scripts/test/usd_density_fixture.cpp with OpenVDB, TBB and Imath in a
  clean scratch folder to produce test.vdb. Pass the new fixture directory and
  the absolute test.vdb path to the C14 native test. Run Blender in background
  with --factory-startup --disable-autoexec --python-exit-code 1 --python
  scripts/test/check_usd_natural.py -- followed by the fixture directory.
  Check the four layers and resolver paths, the USDZ archive, Blender curve and
  volume objects, the density grid and its world translation.
* Live Studio acceptance on a copy: import natural.usda and natural.usdz, inspect
  two guides and one translated density volume, then save and reopen RTP.
  Export visible and hidden child hair, a cloudy Vulkan scene and a non-Vulkan
  scene. Compare counts and cloud status through Python and IPC. Test both an
  empty sky and an already active sky. Verify previous grooms survive append.

## C16-USD cameras and lights

The Studio build links and deploys usd_usdLux from the same SDK. Use the usual
Import Model command or scene.import_model and poll scene.usd_status. In
addition to cameras, lights and camera_light_samples, unsupported_lights counts
unsupported visible UsdLux light prims in the scene. Existing cameras retain the
active shot on append. Without a previous camera, use the marked camera or the
first imported one. Names are prefixed for unique scene and timeline ownership.

The reader composes parent transforms, stage up axis and metres per unit.
It reads perspective and orthographic cameras, point and spot spheres, distant
and rectangular lights. A disk becomes an equal-area rectangle. Dome, cylinder
and mesh emission schemas, light link collections, texture projections, lens
shift and PointInstancer camera/light prototypes are outside this path.
Color temperature is baked into RGB and exposure multiplies intensity by
2 raised to the exposure. Non-normalized lights also include the emitting
area or distant solid-angle factor. Ellipsoidal sources use mean radius.
Only distant angles below 180 degrees are supported.

Camera position, target, FOV, focus and aperture keys and light position,
direction, intensity and color keys use Studio timeline channels. USD time
codes are rounded to Studio frames. Later samples landing on a shared frame
win. Animated roll, continuous aperture playback, animated light dimensions,
panel orientation and cone parameters are limited by the Studio evaluator.
RTP adds optional camera aspect, projection, orthographic height, clipping
and area axes. Old projects retain their previous defaults.

Run the native C15 test with usd_usdLux.lib and usd_usdLux.dll as in the
Studio targets. Run Blender in background with --factory-startup
--disable-autoexec --python-exit-code 1 --python scripts/test/check_usd_cameras_lights.py
-- and the generated directory. Then run the native test with --views and
the absolute path to blender-views.usda. The test matches the 3:2 render
aspect before Blender re-export. Blender 5.3 reads the 12 by 8 metre USD
orthographic gate as ortho_scale 120 and omitted the orthographic camera
on re-export in this test. Check the actual USD frustum in OpenUSD.
For this landscape test only, set Blender ortho_scale to 12 for matching framing.

Live acceptance: append views.usdz to a project copy. Expect two additional
cameras and four lights, original shot still selected. Switch cameras, inspect
frame 0 and 24, check a rolled rectangular light, shadows, focus and clipping.
Save and reopen the RTP. Repeat via Python and IPC including a camera-only
scene. Compare numeric controls before checking renderer-specific brightness.
