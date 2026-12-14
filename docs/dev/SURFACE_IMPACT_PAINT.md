# GPU surface impact paint

Impact marks use existing GPU paint pages. The default is dry. The
`surface_paint` module serves both Studio and Player and owns the atlas tick and
publication hooks. The optional Balloon module continues to author its own wet
surfaces. Particle splats and ordinary wet dabs skip local impact surfaces.

## Prepare and stamp

1. Assign the target a private material. Clone its source material before
   assigning it if other objects use that slot. A flat copy keeping the original
   material remains clean. A still-shared slot or a scatter prototype is refused.
2. Prepare UV0 using Smart UV (`uv.unwrap`) with padding appropriate to the page.
   Use nonoverlapping UV0 charts in 0–1 for independent marks. Registration
   rejects collapsed or overlapping charts except on skinned wet pages.
3. In Studio, send `paint.impact_prepare` with the object name, material ID and
   resolution (32–1024, default 256). Python uses `rt.paint.impact_prepare(config)`.
   The optional `profile` field selects `painted_steel`, `rubber`, `concrete`,
   `wood`, `scorched_steel`, `wet`, or `legacy` (default). The profile and resolution are fixed when a
   slot is prepared. An unknown profile returns `impact_paint_invalid_profile`.
   The prepared targets are stored under `game_design.impact_paint.surfaces`.
4. Use the `paint.impact` rule action on a hit event. Set its object to
   `"$target"` for `character.hit`. Direct IPC `paint.impact` and Python
   `rt.paint.impact(config)` take the object, world position and unit normal,
   optional material ID, radius in metres, color and amount. Omitted material
   ID requires one slot for rigid objects. On skinned objects the projection
   selects the closest eligible page. Set `projection_depth` in metres (0–2)
   to reach the posed surface from a coarse collision shell.

The atlas is baked from the flat mesh's local positions. The service converts
each contact to that space, and the shader restricts the dab to that page,
normal and a narrow band around the hit plane. Rigid movement and uniform scale
do not erase the baked color. Skinned hits use barycentric transfer to the
bind pose. Shear and nonuniform scale are unsupported. Marks last one session.

The `wet` profile activates the existing runoff solver for an irregular pool
with a 4.5 s nominal drying time. Gravity follows the baked local surface.
Skinned wet pages accept repeated UV tiles when each face fits within one tile.
Mirrored areas paint together. The first chart owns flow and collapsed faces
have no area to paint. Use unique UVs for independent marks.

## RoadValley verification

The generic `vfx.spawn` kind `flash` renders a short directional volume.
The event normal supplies its axis. In `game.effects` preview, set the action's
`wind` vector for a custom preview axis or pass a preview event normal.
IPC and Python use the same action and preview validation. Desktop and mobile
use the same procedural shape with a bounded 10–24 samples per visible pixel.

Run `python -B scripts/test/test_roadvalley_guard_fx.py` to check the scene
and RTP8 mesh groups. With the rebuilt Player, add `--live` to check the
three prepared body pages. Repeat immediately after a contact to check wet
and covered texels. Verify that the stain follows motion and remains after
drying. Check the short flash, fading light and delayed smoke from both
camera and side views. Separate head meshes have no dedicated page.

Dry profiles with a loaded base texture and an authored normal or roughness
map keep the original PBR slots. Both identity atlases and tiled bases use a
premultiplied pigment page at raw UV0. Vulkan raster and closest-hit sample
the authored maps at the base UV and use coverage to blend dry roughness and
attenuate metallic. Material flags 27 through 29 carry the dry profile index.
Bits 25 and 26 remain reserved for alpha coverage.
Zero selects the existing paint path. The new path preserves the surface normal
and adds no separate dent normal. Only pigment coverage increases in
`paint.wet_coverage` for these targets. The `wet` profile retains its wet channel.
IPC `paint.impact_prepare`, Python `rt.paint.impact_prepare` and RTP loading use
the same automatic selection. No new request fields are required.

Without an authored base and PBR pair, dry profiles write irregular pigment, roughness and tangent-space normals
from a signed depression and rim. Steel has an exposed edge, rubber has a low
torn rim, concrete has an angular chipped edge, and wood stretches along the
local tangent. The GPU resolves the modified tiles and their normal-gradient
neighbors. Profiled pages use the shared paint channel buffers in addition to
the dry color buffers. The `legacy` profile supports existing color-only scenes.

## RoadValley interior

Run `python -B scripts/test/check_interior_pbr.py` on the source scene. It
checks the embedded maps, target sizes and UV coverage of the 17 finishes.
The main surfaces share two 2048² sets. Ten room shells each have a 1536²
atlas with padded charts. Loading bay 163 was repacked after the doorway edit.
The source-scene bake uses `scripts/son_sinyal/interior_pbr.py` and then
`scripts/son_sinyal/apply_interior_pbr.py --apply` on the original trio.
Bridge scans are needed only for generation. Runtime reads embedded maps.

After rebuilding Studio and Player, open RoadValley and compare the main floor,
side walls and loading room before and after a mark. Check that the mark occurs
once, the base lighting outside it is unchanged, and reset and reload preserve
the finish. Check a regular wet surface separately with
`scripts/test/rt_wet_paint_channels_ipc.py` in a test scene.

## Son Sinyal acceptance

The playable scene is `Son_Sinyal.rtp`. Its main surface set covers the
movable crate and twelve architectural meshes. The crate uses a 512² page and
the architectural meshes use individual 256² pages. The main scene assigns 11
painted-steel and two rubber profiles. Its color-only compute baseline was
about 80 MiB before image and staging allocations. Measure the expanded PBR
buffers and runtime cost with the new Player.

To install this setup on a fresh copy of the source scene, open it in Studio
with Playtest stopped and run:

```text
python -B RayTrophiStudio/assets/scenes/son_sinyal/surface_impact_son_sinyal.py author --in-place --world-surfaces
```

The script backs up the scene and saves the private materials and Smart UV
layout. Open `Son_Sinyal.rtp` in Player and run:

```text
python -B RayTrophiStudio/assets/scenes/son_sinyal/surface_impact_son_sinyal.py check
```

The probe checks the hit rule, per-surface coverage, publication to the Player
material, the authored profile's normal and roughness coverage and the moved
crate. `Son_Sinyal_Impact.rtp` is the dedicated
isolation fixture with an adjacent registered surface and an unregistered
copy using the original material. Use the playable scene for game edits and
distribution.

## Animated NPC contacts in Player

Test the first contact while the actor is standing, then repeat on a different
part of the held final pose. Use real input via `game.input_inject`. Posting
`character.hit` directly skips contact selection. Check the recorded object,
`paint.wet_coverage` and `game.session` last error after each contact.
The visible posed mesh should win over the old upright proxy. A nearer wall
must still occlude the actor. Check that approaching the held pose produces
no new damage from that actor. NPC melee events identify the source in `other`.
