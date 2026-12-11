"""Live IPC acceptance of per-object ray visibility (first-person F3).

Run on an EMPTY Studio scene. Builds a floor, a 2 m cube and a low directional
light, then measures the viewport (render.probe, whole frame mean luminance) in
four states of the cube:

  both      camera + shadow (default)       cube and its shadow
  hidden    scene.set_visible false         neither
  shadow    camera=false, shadow=true       shadow only  (the first-person body case)
  camera    camera=true,  shadow=false      cube without shadow

and checks, per shading mode (material = raster, rendered = Vulkan RT):

  shadow < hidden   the invisible cube still darkens the floor
  shadow != both    the camera no longer sees the cube
  camera > both     removing the shadow brightens the floor
  camera != hidden  the cube itself is still drawn

★ The silent failure this guards: flags stored and reported (get_ray_visibility
says shadow only) while a backend ignores them -> shadow == both. Thresholds are
in absolute mean luminance; the first run prints all four values for calibration.
"""

import argparse
import sys
import time

from rt_ipc import PIPE_NAME, RtIpc, RtIpcError

MIN_DELTA = 0.002   # mean luminance over the whole frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipe", default=None)
    parser.add_argument("--modes", default="material,rendered")
    parser.add_argument("--frames", type=int, default=24, help="frames per measurement")
    args = parser.parse_args()
    ipc = RtIpc(args.pipe or PIPE_NAME)
    created, lights = [], []
    failures = []

    def check(ok, msg):
        print(("PASS " if ok else "FAIL ") + msg)
        if not ok:
            failures.append(msg)

    def box(name, center, size):
        real = ipc.call("scene.add_primitive", type="cube", name=name, size=1.0)
        created.append(real)
        ipc.call("scene.set_transform", name=real, translation=center, scale=size)
        return real

    centre = {}

    def measure(wait_ready=False):
        # A black frame means the RT pipeline is still compiling, not a result:
        # wait (up to 10 min) instead of measuring it.
        deadline = time.time() + (600 if wait_ready else 0)
        while True:
            ipc.call("viewport.render_frames", count=args.frames)
            time.sleep(0.2)
            probe = ipc.call("render.probe")
            if not probe.get("available", True):
                raise AssertionError(f"render.probe has no frame: {probe}")
            if probe["mean_luminance"] > 0.01 or time.time() > deadline:
                break
            print("  frame is black (pipeline compiling?), waiting ...")
            time.sleep(5)
        w, h = int(probe["width"]), int(probe["height"])
        c = ipc.call("render.probe", x=w * 2 // 5, y=h * 2 // 5, width=w // 5, height=h // 5)
        return float(probe["mean_luminance"]), float(c["mean_luminance"])

    try:
        ipc.call("viewport.capture", enabled=True)
        floor = box("rv_floor", [0.0, -0.1, 0.0], [30.0, 0.2, 30.0])
        cube = box("rv_cube", [0.0, 1.0, 0.0], [2.0, 2.0, 2.0])
        sun = ipc.call("lights.add", type="directional", position=[0.0, 10.0, 0.0])
        sun_name = sun["name"] if isinstance(sun, dict) else sun
        lights.append(sun_name)
        ipc.try_call("lights.set_direction", name=sun_name, direction=[-0.6, -0.5, -0.3])
        ipc.call("camera.set_position", position=[0.0, 7.0, 11.0])
        ipc.call("camera.set_target", target=[0.0, 0.0, 0.0])

        # ---- API surface ------------------------------------------------------------
        v = ipc.call("scene.get_ray_visibility", name=cube)
        check(v["camera"] and v["shadow"] and v["mask"] == 255, f"default flags {v}")
        ipc.call("scene.set_ray_visibility", name=cube, camera=False, shadow=True)
        v = ipc.call("scene.get_ray_visibility", name=cube)
        check(not v["camera"] and v["shadow"] and v["mask"] == 1, f"shadow only -> mask 1: {v}")
        ipc.call("scene.set_ray_visibility", name=cube, camera=True, shadow=False)
        v = ipc.call("scene.get_ray_visibility", name=cube)
        check(v["camera"] and not v["shadow"] and v["mask"] == 240, f"camera only -> mask 240: {v}")
        ok, err = ipc.try_call("scene.set_ray_visibility", name="rv_no_such_object",
                               camera=False, shadow=True)
        check(not ok, f"unknown object rejected ({err})")
        ipc.call("scene.set_ray_visibility", name=cube, camera=True, shadow=True)

        # ---- Image measurements -----------------------------------------------------
        for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
            ok, err = ipc.try_call("viewport.set_shading", mode=mode)
            if not ok:
                print(f"SKIP {mode}: {err}")
                continue
            values, centre = {}, {}
            ipc.call("scene.set_ray_visibility", name=cube, camera=True, shadow=True)
            values["both"], centre["both"] = measure(wait_ready=True)
            if values["both"] <= 0.01:
                check(False, f"{mode}: frame stayed black ({values['both']:.4f})")
                continue
            ipc.call("scene.set_visible", name=cube, visible=False)
            values["hidden"], centre["hidden"] = measure()
            ipc.call("scene.set_visible", name=cube, visible=True)
            ipc.call("scene.set_ray_visibility", name=cube, camera=False, shadow=True)
            values["shadow"], centre["shadow"] = measure()
            ipc.call("scene.set_ray_visibility", name=cube, camera=True, shadow=False)
            values["camera"], centre["camera"] = measure()
            ipc.call("scene.set_ray_visibility", name=cube, camera=True, shadow=True)
            print(f"{mode}: frame " + ", ".join(f"{k}={val:.4f}" for k, val in values.items()))
            print(f"{mode}: centre " + ", ".join(f"{k}={val:.4f}" for k, val in centre.items()))
            check(values["hidden"] - values["shadow"] > MIN_DELTA,
                  f"{mode}: shadow-only cube still casts a shadow "
                  f"(hidden {values['hidden']:.4f} > shadow {values['shadow']:.4f})")
            check(abs(values["shadow"] - values["both"]) > MIN_DELTA,
                  f"{mode}: camera does not see the shadow-only cube "
                  f"(shadow {values['shadow']:.4f} != both {values['both']:.4f})")
            check(values["camera"] - values["both"] > MIN_DELTA,
                  f"{mode}: camera-only cube casts no shadow "
                  f"(camera {values['camera']:.4f} > both {values['both']:.4f})")
            # The cube fills the screen centre; the whole-frame mean barely moves
            # when it is drawn (same grey as the floor), the centre region does.
            check(abs(centre["camera"] - centre["hidden"]) > MIN_DELTA,
                  f"{mode}: camera-only cube is still drawn (centre "
                  f"camera {centre['camera']:.4f} != hidden {centre['hidden']:.4f})")

        print("ALL PASS" if not failures else f"{len(failures)} FAIL")
        return 0 if not failures else 1
    finally:
        try:
            for name in created:
                ipc.try_call("scene.set_ray_visibility", name=name, camera=True, shadow=True)
                ipc.try_call("scene.delete", name=name)
            for name in lights:
                ipc.try_call("lights.delete", name=name)
            ipc.try_call("viewport.set_shading", mode="material")
        except RtIpcError as exc:
            print(f"cleanup failed: {exc}", file=sys.stderr)
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
