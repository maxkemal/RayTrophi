# RoadValley interior finish and camera spot

The source scene uses 17 existing PBR materials. Run
`python -B scripts/son_sinyal/interior_finish.py` after the interior PBR bake.
The script checks the input map and light order, backs up the original RTP and
shared table on first use and skips an unchanged scene. No binary rewrite is needed.

## Surface detail

The material inspector's Detail strength and scale drive a world-space finish on
profiled Vulkan PBR impact surfaces. The shader projects the analytic slope of a
3D height field onto the authored normal's tangent plane. This procedural detail
normal needs no additional texture or UV channel. Its contribution fades as a
pixel covers more of the grain. Raster uses position derivatives and RT estimates
the footprint from distance, view angle and launch height.

Grime darkens and roughens the surface. Damp patches darken it and reduce
roughness. Painted and scorched steel also get oxide patches with reduced
metallic response. These are static material variations, independent of simulated
rain. Mark coverage suppresses the finish inside an impact. Bits 27–29 carry
the impact profile. Bits 25–26 remain dedicated to alpha coverage.

Use this finish on stationary scenery. Moving objects pass through the world
field. Other materials and renderers without this shader keep their existing
detail path. Vulkan 1.1 Player uses the same raster code. The scene leaves UV
warping disabled so panel seams and padded atlas islands stay in place.

Python `rt.material.get_param` and `rt.material.set_param` and IPC
`material.get_param` and `material.set_param` accept a material name and
`micro_detail_strength` (0–1, zero disables) or `micro_detail_scale` (0.1–10).
The object-scoped get and set calls use the same validator. Nonfinite values,
RGB values and out-of-range scalars fail before mutation.

## Camera light

Press T during play to attach or release the spot. The view-space offset uses
right, up and forward in metres. The spot aims at the centre ray 5.5 m away.
Its 13.5° half-angle gives a 27° cone. The 18 m influence range is an upper
bound. The exterior beacon moves to the end of the light list so the spot and
sun stay in the first 32 visible slots. The exterior zone hides the room lights.

The same action is accepted by Python `rt.game.rules_v2("configure", {"rules": rules})`
and IPC `game.rules_v2` with operation `configure` and config `{"rules": rules}`.
Configure replaces the rule list. Include the other authored rules.

```json
{"type":"light.camera_spot","light":"ss_view_spot","mode":"toggle",
 "offset":[0.14,-0.105,0.16],"focus_m":5.5,"intensity":31}
```

One spot follows the active view. Modes are `on`, `off` and `toggle`.
Release restores the previous light, including pose, visibility and intensity.
Use a zero-intensity spot for a light that starts off. Offset components must
be within ±0.5 m, focus within 1–100 m and intensity within 0.01–1000000.
Defaults are zero offset, 5 m and 24. Invalid parameters return
`invalid_camera_spot`. Missing or non-spot targets return
`camera_spot_requires_named_spot`. Degenerate camera poses return
`camera_spot_invalid_camera`. The keyboard binding can be supplemented with
an Input Map gamepad or touch binding to the same action on other devices.

## Checks

Run `python -B scripts/test/check_interior_finish.py`,
`python -B scripts/test/check_interior_pbr.py` and
`python -B scripts/test/check_valley_street_lights.py` offline.
After an x64 Release build, use the finish check with `--studio` in a disposable
loaded scene for material round trips and with `--player` in a fresh active
Player session for synthetic T taps. Run the client externally.

Check beam tracking during turns, crouch and lean, nearby wall occlusion,
toggle during pause, and Studio Stop restoration. Compare front and grazing
light at 0.5, 2 and 8 m. Look for stationary grain, changing roughness,
no distant shimmer and one mark at each contact. Compare frame time with
the light off and on during turns. A moving shadowed spot dirties the light
upload and can increase shadow update cost.
