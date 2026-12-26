# Studio USD scene export

File > Export Scene (USD / USDZ) opens the native save dialog. Enter an explicit
.usd, .usda, .usdc or .usdz extension. The default is .usdz. Cancel leaves the
scene and filesystem untouched. The save dialog confirms replacement.

The Studio-only IPC method scene.export_usd and rt.scene.export_usd(path,
overwrite=False) use the same snapshot and writer as the menu. The request is
synchronous. Use an absolute path under an existing directory. The remote method
requires FilesWrite and checks RAYTROPHI_REMOTE_IPC_EXPORT_ROOT. Overwrite defaults
to false. The workflow recipe is studio_usd_export. For example, from an external
client with an open Studio scene and a temporary writable output directory:

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from rt_ipc import RtIpc

with TemporaryDirectory() as folder:
    client = RtIpc()
    try:
        path = Path(folder) / "sample.usdz"
        result = client.call("scene.export_usd", path=str(path))
        assert result["meshes"] and result["file_bytes"] == path.stat().st_size
        print(result)
    finally:
        client.close()
```

The result reports path, meshes, triangles (stored faces), instances (placed mesh
parts), instancers, materials, textures, file_bytes (main file) and seconds_total.
One multi-part source can contribute more than one placement per scatter point.
An empty scene, invalid topology, incomplete texture data, unsupported extension,
missing directory or disallowed replacement returns an error. The writer stages
the layer and all images before publication. A new sibling texture directory
is used per unpackaged export to preserve images referenced by older scenes.
Remove obsolete texture directories only after verifying no layers reference them.
USDZ packages the binary root layer first and stores PNG and VDB assets internally.

## Scope

Visible flat scene meshes and non-transient scatter. A hidden source can
still supply visible placements. Runtime bridges, deleted objects and hidden
placement keys are omitted. No Triangle facade collection is exported. Source
pivots, local vertices, world matrices and instance corrections are composed once.
A prototype is authored once per shared scatter mesh. Normal TRS placements use
PointInstancer arrays. A non-TRS linear map is preserved on the parent transform
of an additional batch referencing the same prototype. Blender 5.3 consumes
the quath orientation array. The float orientation array is also authored for
readers with higher precision. The reader follows Blender's explicit prototype
references beneath untyped over prims without making other over prims visible.
Procedural material graphs and terrain layer baking are
outside this snapshot. The Player has no USD dependency.

The material path emits UsdPreviewSurface, face subsets, first UV set, vertex
normals, base color, roughness, metallic, opacity and normal maps. Packed ORM
uses G and B. A non-Principled material uses a named neutral fallback. Image
encoding uses the existing RGBA8 PNG encoder. The C14 reader follows UsdUVTexture inputs,
including packaged images. See [USD import](USD_IMPORT.md) for limitations.

## Animation and skeletons

Menu, Python and IPC include motion automatically. The result also reports
skeletons, clips (skeletal clips), skinned_meshes and animated_objects
(transform tracks, counting a shared moving rig root once). The Studio build
links and deploys usd_usdSkel from the C9 SDK alongside the other USD libraries.

Skinning uses original flat vertex positions, normalized top-four influences,
parent-first joints, inverse offsets for bind matrices and local rest transforms.
A stationary joint preserves unweighted vertices. Parts with the same model,
placement and timeline share a SkelRoot. Visible standalone authoring and
animation-only rigs with a bone palette can also be exported without geometry.
The writer samples model channels at the Studio animation FPS, including the
last fractional frame. The first matching clip is selected. Select a different
clip variant on the Skeleton or on an animated rigid mesh to change takes.
Readers that ignore variants see only the selected take. Rigid clips include
parent motion. Explicit object timeline transforms take precedence and are
sampled per frame. Sampling does not change the playhead or run a simulation.
An eight-million matrix sample budget limits memory usage per export.

No runtime graph, procedural IK, morph targets, simulation bake or per-instance
motion is exported. The static scatter path remains unchanged. The C14 reader imports
skeletal clips and rigid transform tracks, including the clip variants above.

## Verification

Use the C9 OpenUSD SDK. The standalone scripts/test/usd_export_roundtrip.cpp
links OpenUsdWriter.cpp and OpenUsdReader.cpp with the same SDK libraries as
OpenUsdStudio.targets. Supply a new temporary directory. The test writes the
four formats, reads all four, checks transforms including shear, face materials,
UV and normal data, and verifies failure on collision and invalid indices.
Run Blender in background with --factory-startup --disable-autoexec
--python-exit-code 1 --python scripts/test/check_usd_export_blender.py --
followed by the fixture directory. Then run the same native test executable with
--return and the full path to blender-return.usdc. The expected result is four
placements including the static mesh and eight conceptual triangles. Use a temporary session and no user scene.

After applying the patch build Studio x64 Release. On a project copy test cancel,
overwrite rejection, and a USDZ export from both menu and IPC. Open that package
in Blender, check the two materials, texture orientation, branch positions and
hidden objects. Reimport into an empty Studio scene, compare the counts and save
an RTP copy. The pre-existing C9 SDK is sufficient.

For animated fixtures repeat the Blender background command with
scripts/test/check_usd_motion.py. It evaluates both clip variants through
UsdSkel at frames 0, 12 and 24 in all four formats, checks object tracks and
imports the USDZ in Blender. A vertex weighted 25/75 should move from world
X=5 to X=6.5. The native test also rejects an invalid joint without replacing
the prior file. For the live Studio check use a copy with a multipart rig,
two bone clips, a partially keyed prop and a standalone rig. Compare bind
pose, first/middle/last frames, variant selection and IPC counts with Studio.

## C15 hair and clouds

File > Export Scene (USD / USDZ), scene.export_usd and rt.scene.export_usd
share one implementation. Scenes can contain only hair, clouds or density fields.
Results add hair_groups, hair_strands, hair_points, volumes and clouds.

Visible grooms become linear nonperiodic UsdGeomBasisCurves in metres. Each
point stores diameter, each groom a display color. The writer uses the visible
children (generated on demand when needed) or the guides when children are
hidden or disabled. This is a current-frame bake. Scalp attachments, simulation,
hair shader graphs, child generation parameters and styling history stay local.

The writer keeps enabled Studio cloud settings on /World/Atmosphere in the
custom string raytrophi:cloudsV1. It clears the scene-local shelter material ID.
Climate, renderer, timeline and wind belong to the destination scene. With a
Vulkan cloud sampler, mode 0 requests current extinction in eight batches of
55,296 points. The camera-centred XZ region uses 96 x 48 x 96 cells, spacing
max(100 m, enabled altitude span / 46), starting half a cell below cloud base.
The result is a bounded snapshot of local density. Cirrus shading, precipitation,
sky lighting and weather evolution are not portable VDB data.

The clouds result is none, settings_and_vdb or settings_only_* (no_vulkan,
no_density_layer, sampler_unavailable or empty_region). Other readers can use
the UsdVol density field when present. They need not understand the settings.
Existing visible, non-transient file-backed VDBs include their current file,
active density name and placement. A density multiplier is Studio metadata.
VDB sequence playback and procedural simulation domains are excluded.
An unpackaged layer needs its sibling asset folder. Some tools do not resolve
embedded VDBs in USDZ. Use USDA or USDC plus its folder in those tools.

## C16-USD cameras and lights

The same Studio menu, scene.export_usd and rt.scene.export_usd include visible
cameras and lights, including stages containing only these objects. Results
add cameras, lights and camera_light_samples (individual object samples).

The metre, Y-up stage uses local -Z forward and +Y up. Perspective projection
uses the current vertical FOV and image aspect to derive the film gate at the
stored focal length. The focal length and film gate are written in tenths of a
stage unit. Orthographic aperture encodes the world extent. F-stop zero disables
depth of field. Studio extras preserve target distance independently of focus,
the stored disabled f-number, aperture blade count and active camera marker.

Point and spot sources are SphereLight, with ShapingAPI for the spot. The spot
angle is the half cone in degrees. A rectangular light uses RectLight with its
local Y reversed relative to the Studio V axis to preserve emission direction.
A sun uses DistantLight. Its full angle is twice the arctangent of Studio disk
radius divided by 1000. ShadowAPI carries the shadow switch. Studio intensity
is mapped to normalized USD intensity with zero exposure. This preserves the
numeric setting, but rendering engines can disagree on photometric brightness.

Studio timeline keys are sampled at the project frame rate including both
endpoints, with unkeyed channels inherited from the object. Camera and light
sample counts together are limited to 100000. The export does not run a game,
camera rig controller or procedural sky simulation.
