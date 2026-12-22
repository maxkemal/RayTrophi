"""Water V4 W2b acceptance: scene shadow on the water, motion and depth for TAA / FSR.

Run from a separate terminal with a NEW, EMPTY project open (about 40 s):

    python scripts/test/test_water_w2b_shadow_motion.py

  SM1  a slab over the sea darkens the water under it, and only while the sun
       casts shadows; the raster stages report ONE water draw.
  SM2  RT shadows on: the shadow stays (the cascades are kept for the water).
  SM3  the surface gave TAA motion vectors and its depth: raster_frame.
  SM4  the same with FSR (skipped, and said so, where FSR cannot run).
  SM5  camera under the surface: the depth is NOT merged, or the underwater
       fog would end at the surface.
Not covered: ghosting, shimmer at the shore, cloud shadow. Pan and look.
"""

from __future__ import annotations

import sys
import time

from rt_ipc import RtIpc
from test_water_w4a_shore import decode_screenshot

FAILED: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print("PASS" if ok else "FAIL", name, detail, flush=True)
    if not ok:
        FAILED.append(name)


def screenshot(ipc: RtIpc):
    return decode_screenshot(ipc.call("viewport.get_screenshot")["image_base64"])


def centre_luma(shot) -> float:
    w, h, rgb = shot
    total = count = 0
    for y in range(int(h * 0.45), int(h * 0.55), 2):
        for x in range(int(w * 0.45), int(w * 0.55), 2):
            i = (y * w + x) * 3
            total += 0.2126 * rgb[i] + 0.7152 * rgb[i + 1] + 0.0722 * rgb[i + 2]
            count += 1
    return total / max(count, 1)


def look(ipc: RtIpc, position, target) -> None:
    ipc.call("camera.set_position", position=position)
    ipc.call("camera.set_target", target=target)


def nudge(ipc: RtIpc, target, frames: int = 12) -> dict:
    """Move the camera a little so the viewport keeps drawing; returns water.status."""
    base = ipc.call("camera.get")["position"]
    for i in range(frames):
        look(ipc, [base[0] + 0.02 * (i % 2), base[1], base[2]], target)
        time.sleep(0.08)
    return ipc.call("water.status")


def main() -> None:
    ipc = RtIpc()
    if set(ipc.call("scene.list_objects")) - {"Default_Cube"} or ipc.call("water.list")["bodies"]:
        sys.exit("use a new, empty project: this test adds an ocean, a slab and a light")
    ipc.call("viewport.set_shading", mode="material")
    taa_before = ipc.call("viewport.taa")
    rt_before = ipc.call("viewport.rt_shadow")
    upscale_before = ipc.call("render.upscale_stats")
    tier_before = ipc.call("viewport.get_presentation_status")["requested_tier"]
    ocean = None
    slab = None
    sun_created = False
    try:
        ipc.call("viewport.set_taa", enabled=True, samples=16)
        ipc.call("viewport.set_rt_shadow", enabled=False)
        ipc.call("render.set_upscale", mode="off")
        sun = ipc.call("world.ensure_sun_light")
        sun_created = bool(sun["created"])
        lights = ipc.call("lights.list")
        index = next(int(l["index"]) for l in lights if str(l["type"]).lower() == "directional")
        ipc.call("lights.set_direction", index=index, direction=[0.3, -1.0, 0.0])
        ocean = int(ipc.call("water.create", name="__w2b_ocean", kind="ocean", preset="calm_ocean",
                             is_infinite=True, elevation=0.0, default_depth=20.0)["body"]["id"])
        ipc.call("water.set_time", time_mode="static", time_seconds=12.0)
        slab = ipc.call("scene.add_primitive", type="cube", name="__w2b_slab", size=1.0)
        ipc.call("scene.set_transform", name=slab, translation=[0.0, 12.0, 0.0], scale=[16.0, 0.5, 16.0])
        # Aim below the slab at the middle of its shadow, from the sun the water
        # really used: the world sun may overrule the direction set above.
        look(ipc, [0.0, 9.0, 5.0], [0.0, 0.0, 0.0])
        sun_dir = nudge(ipc, [0.0, 0.0, 0.0])["raster_sky"]["sun_dir"]
        if sun_dir[1] < 0.3:
            sys.exit("NOT TESTED: the sun is too low (%s)" % sun_dir)
        spot = [-sun_dir[0] * 12.0 / sun_dir[1], 0.0, -sun_dir[2] * 12.0 / sun_dir[1]]
        look(ipc, [spot[0], 9.0, spot[2] + 5.0], spot)
        ipc.call("viewport.capture", enabled=True)

        def measure(casts: bool) -> tuple[float, dict]:
            ipc.call("lights.set_cast_shadows", index=index, cast_shadows=casts)
            time.sleep(0.5)
            status = nudge(ipc, spot)
            time.sleep(0.4)
            return centre_luma(screenshot(ipc)), status

        lit, st_lit = measure(False)
        dark, st = measure(True)
        sky = st["raster_sky"]
        check("SM1a cascades reach the water", sky["sun_shadow"] == "atlas" and sky["sun_cascades"] > 0, sky)
        check("SM1b no cast_shadows, no water shadow",
              st_lit["raster_sky"]["sun_shadow"] == "no_cascades", st_lit["raster_sky"]["sun_shadow"])
        check("SM1c the slab darkens the water", dark < lit * 0.95, "lit %.1f, shadowed %.1f" % (lit, dark))
        names = [s["name"] for s in ipc.call("viewport.frame_timings").get("stages", [])]
        check("SM1d one water stage", "water_surface" in names and "water_surface_fsr" not in names, names)

        if rt_before.get("supported"):
            ipc.call("viewport.set_rt_shadow", enabled=True)
            rt_dark, st = measure(True)
            check("SM2 the shadow stays with RT shadows on",
                  st["raster_sky"]["sun_shadow"] == "atlas" and rt_dark < lit * 0.95,
                  "%s, %.1f" % (st["raster_sky"]["sun_shadow"], rt_dark))
            ipc.call("viewport.set_rt_shadow", enabled=False)
        else:
            print("SKIP SM2 RT shadows are not supported here")

        frame = nudge(ipc, spot)["raster_frame"]
        check("SM3 TAA gets motion and depth",
              frame["drawn"] and frame["temporal"] == "taa" and frame["motion_vectors"] and
              frame["depth_merged"], frame)

        # Raster FSR runs only in the hybrid presentation tier.
        ipc.call("viewport.set_presentation_tier", tier="hybrid_rayfusion_rt")
        ipc.call("render.set_upscale", mode="fsr", quality="quality")
        frame = nudge(ipc, spot, 20)["raster_frame"]
        if frame["temporal"] == "fsr":
            check("SM4 FSR gets motion and depth", frame["motion_vectors"] and frame["depth_merged"], frame)
        else:
            print("SKIP SM4 FSR did not run:",
                  ipc.call("viewport.get_presentation_status")["raster_fsr_reason"])
        ipc.call("render.set_upscale", mode="off")

        look(ipc, [20.0, -4.0, 0.0], [10.0, -4.0, 0.0])
        frame = nudge(ipc, [10.0, -4.0, 0.0])["raster_frame"]
        check("SM5 submerged camera keeps the scene depth", not frame["depth_merged"], frame)
    finally:
        def restore(method: str, **params) -> None:
            try:
                ipc.call(method, **params)
            except Exception as error:  # keep restoring the rest
                print("could not restore:", method, error)
        restore("viewport.capture", enabled=False)
        restore("viewport.set_taa", enabled=bool(taa_before["enabled"]),
                samples=int(taa_before["target_samples"]))
        restore("viewport.set_rt_shadow", enabled=bool(rt_before.get("enabled", False)))
        restore("viewport.set_presentation_tier", tier=tier_before)
        if upscale_before.get("mode"):
            restore("render.set_upscale", mode=upscale_before["mode"])
        if slab:
            restore("scene.delete", name=slab)
        if ocean is not None:
            restore("water.remove", id=ocean)
        restore("water.set_time", time_mode="realtime")
        if sun_created:
            restore("lights.delete", index=index)
    print("FAILED: " + ", ".join(FAILED) if FAILED else "all passed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
