#!/usr/bin/env python3
"""GPU cost of the water passes when the view holds water and when it does not.

Studio with a scene that has water; it moves the camera and switches the bodies
off and on, then restores both. Saves nothing.
  python scripts/test/probe_water_offscreen_cost.py [frames]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # type: ignore

STAGES = ("water_waves", "water_surface", "water_underwater", "aerial_froxel")


def main() -> int:
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    ipc = RtIpc()
    cam = ipc.call("camera.get")
    bodies = [b for b in ipc.call("water.list")["bodies"] if b["enabled"]]
    rivers = [b for b in bodies if b["kind"] == "river"]
    if not rivers:
        print("SKIP: no river in the scene")
        return 2
    points = rivers[0]["river_points"]
    p, q = (points[len(points) // 2 + k]["position"] for k in (0, 1))
    if isinstance(p, dict):
        p, q = ([v["x"], v["y"], v["z"]] for v in (p, q))
    eye = [p[0], p[1] + 4.0, p[2]]
    along = [q[k] - p[k] for k in range(3)]
    views = {
        "river ahead": [eye[0] + along[0], eye[1] - 3.0, eye[2] + along[2]],
        "level, away": [eye[0] - along[2], eye[1], eye[2] + along[0]],
        "sky": [eye[0] + 1.0, eye[1] + 10.0, eye[2]],
    }

    def measure(target) -> dict:
        def drive(n: int) -> None:
            for i in range(n):  # a camera write buys one raster frame
                ipc.call("camera.set_position", position=[eye[0] + 1e-3 * (i % 2), eye[1], eye[2]])
        ipc.call("camera.set_target", target=target)
        drive(15)
        ipc.call("viewport.reset_frame_timings")
        drive(frames)
        t = ipc.call("viewport.frame_timings")
        s = {x["name"]: x for x in t["stages"]}
        row = {n: (s[n]["gpu_mean_ms"] if s.get(n, {}).get("frames_ran") else 0.0) for n in STAGES}
        row["total"] = sum(x["gpu_mean_ms"] for x in t["stages"] if x["frames_ran"])
        row["status"] = ipc.call("water.status").get("raster_frame", {})
        return row

    try:
        for name, target in views.items():
            on = measure(target)
            for b in bodies:
                ipc.call("water.update", id=b["id"], patch={"enabled": False})
            off = measure(target)
            for b in bodies:
                ipc.call("water.update", id=b["id"], patch={"enabled": True})
            print(f"{name:12} total {on['total']:.2f} ms, without water {off['total']:.2f} ms;",
                  ", ".join(f"{n} {on[n]:.3f}" for n in STAGES), on["status"])
    finally:
        for b in bodies:
            ipc.call("water.update", id=b["id"], patch={"enabled": True})
        for key, method in (("position", "camera.set_position"), ("target", "camera.set_target")):
            ipc.call(method, **{key: cam[key]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
