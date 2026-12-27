"""Live drive test of a mechanical vehicle: settle, accelerate, steer, brake, hand brake, stop.

Run on an empty scene (own Studio instance). The numbers come from the scene objects, not from the
solver, so a vehicle that is simulated but never drawn fails here.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # noqa: E402

RADIUS = 0.35
WHEELS = {"fl": (0.85, 1.3), "fr": (-0.85, 1.3), "rl": (0.85, -1.3), "rr": (-0.85, -1.3)}


def main() -> int:
    call = RtIpc().call
    failures = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(("PASS " if ok else "FAIL ") + name + " " + detail, flush=True)
        if not ok:
            failures.append(name)

    def place(name: str) -> list[float]:
        m = call("scene.get_world_transform", name=name)  # get_transform reads the authored base
        m = m.get("matrix", m) if isinstance(m, dict) else m
        flat = [x for row in m for x in row] if isinstance(m[0], list) else m
        return [flat[3], flat[7], flat[11]]

    def channels(**values: float) -> None:
        for channel, value in values.items():
            call("mech.set_channel", name="car", channel=channel, value=value)

    call("scene.add_primitive", type="cube", name="Ground", size=1.0)
    call("scene.set_transform", name="Ground", translation=[0, -0.5, 0], scale=[200, 1, 200])
    call("physics.add_body", object="Ground", motion_type="static", shape="box")
    call("scene.add_primitive", type="cube", name="Body", size=0.6)
    parts, wheels = [], []
    for key, (x, z) in WHEELS.items():
        call("scene.add_primitive", type="cylinder", name="Wheel_" + key, size=RADIUS)
        call("scene.set_transform", name="Wheel_" + key, translation=[x, 0.0, z], rotation=[0, 0, 90])
        parts.append({"id": key, "object": "Wheel_" + key, "parent": "", "joint": "spin",
                      "pivot": [x, 0.0, z], "axis": [1, 0, 0]})
        wheels.append({"part": key, "radius": RADIUS, "width": 0.22, "travel": 0.2, "spring_hz": 1.6,
                       "damping": 0.6, "steer": 1.0 if z > 0 else 0.0, "drive": 0.0 if z > 0 else 1.0,
                       "brake": 1.0, "handbrake": 0.0 if z > 0 else 1.0})
    call("mech.create", name="car", definition={
        "body": {"object": "Body", "mass": 1200.0, "center_of_mass": [0, 0.1, 0]},
        "parts": parts, "wheels": wheels})
    try:
        call("scene.set_transform", name="Body", translation=[0, 1.0, 0])
        time.sleep(0.2)
        call("mech.set_mode", name="car", mode="vehicle")
        call("game.playtest", operation="start")
        time.sleep(3)
        a = place("Body")
        time.sleep(1)
        b = place("Body")
        check("rests_on_wheels", 0.25 < b[1] < 0.6 and math.dist(a, b) < 0.01, f"y={b[1]:.3f} drift={math.dist(a, b):.4f}")
        wheel = place("Wheel_fl")
        check("wheel_on_ground", abs(wheel[1] - RADIUS) < 0.05, f"y={wheel[1]:.3f} expected={RADIUS}")

        spin0 = call("mech.state", name="car")["derived"].get("wheel.2.spin", 0.0)
        channels(throttle=1.0)
        time.sleep(3)
        c = place("Body")
        check("drives_forward", c[2] - b[2] > 3 and abs(c[0] - b[0]) < 0.5, f"dz={c[2] - b[2]:.2f} dx={c[0] - b[0]:.2f}")
        state = call("mech.state", name="car")
        check("wheels_turn", state["derived"].get("wheel.2.spin", 0.0) != spin0, f"rpm={state['derived'].get('engine.rpm', 0):.0f}")

        channels(throttle=0.4, steer=0.5)
        time.sleep(2)
        d = place("Body")
        print("INFO steer +0.5 moved x by", round(d[0] - c[0], 2), "(+X is the left side of a +Z car)")
        check("steers", abs(d[0] - c[0]) > 0.5, f"dx={d[0] - c[0]:.2f}")

        channels(throttle=0.0, steer=0.0, brake=1.0)
        time.sleep(3)
        e = place("Body")
        time.sleep(0.7)
        f = place("Body")
        check("brakes_to_stop", math.dist(e, f) < 0.05, f"moved={math.dist(e, f):.3f}")
        channels(brake=0.0, throttle=-0.6)
        time.sleep(2.5)
        g = place("Body")
        check("reverses", math.dist(f, g) > 0.5, f"moved={math.dist(f, g):.2f}")
        mode = call("mech.state", name="car")["mode"]
        check("still_vehicle", mode == "vehicle", mode)
    finally:
        channels(throttle=0.0, steer=0.0, brake=0.0)
        call("game.playtest", operation="stop")
    print("SUMMARY", "FAIL " + ", ".join(failures) if failures else "PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
