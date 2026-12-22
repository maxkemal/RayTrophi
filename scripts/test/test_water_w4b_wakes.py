"""Water V4 W4b acceptance: dynamic waves (wakes) over IPC.

Needs an open scene with an ocean/lake under the camera and the water clock
running (Realtime). It adds short scripted wakes (water.add_wake) in front of
the camera; they fade out on their own (the field clears 15 s after the last
source), nothing is saved. Safe on a working scene, but you will see ripples.

    python scripts/test/test_water_w4b_wakes.py [--skip-quiet]

  WB1  the field is ready (step pipeline + images exist).
  WB2  fixed clock: steps_total grows by water time / (1/60) (+-3), whatever
       the frame rate.
  WB3  a plunging body raises a ring that travels outward; its speed is
       sqrt(g * depth) capped at 2.2 m/s (accepted 0.3 .. 2.6 m/s).
  WB4  the ring's energy (height_sq_integral) decays once the body is gone.
  WB5  15 s after the last source the field goes idle (active false).
Sneaky failure: a field that is drawn but never stepped (clock stuck, pipeline
missing) shows one frozen dent, which looks like a wake in a still frame; WB2
and WB3 catch it. The picture (foam trail, world-locked under camera moves,
rain rings) is checked by eye (docs/dev/NEXT_BUILD_CHECKS.md, Water W4b).
"""

from __future__ import annotations

import math
import sys
import time

from rt_ipc import RtIpc


def fail(msg: str) -> None:
    print("FAIL", msg)
    sys.exit(1)


def probe(ipc: RtIpc, points: list[list[float]], timeout: float = 3.0) -> dict:
    armed = ipc.call("water.dynamic_status", arm=True)["probe"]["armed"]
    t_end = time.time() + timeout
    while time.time() < t_end:
        st = ipc.call("water.dynamic_status", points=points)
        p = st["probe"]
        if p.get("valid") and p.get("request", 0) >= armed:
            return p
        time.sleep(0.05)
    fail("probe never came back (is the viewport drawing frames with water?)")
    return {}


def ring_radius(p: dict, cx: float, cz: float) -> tuple[float, float]:
    best_r, best_h = 0.0, 0.0
    for s in p["samples"]:
        h = abs(s["height"])
        if h > best_h:
            best_h = h
            best_r = math.hypot(s["x"] - cx, s["z"] - cz)
    return best_r, best_h


def main() -> None:
    skip_quiet = "--skip-quiet" in sys.argv
    ipc = RtIpc()
    st = ipc.call("water.dynamic_status")
    if not st.get("ready"):
        fail(f"WB1 dynamic field not ready: last_issue={st.get('last_issue')!r}")
    cell = st["cell_m"]
    span = st["span_m"]
    wx, wz = st["window_min"]
    cx, cz = wx + span * 0.5, wz + span * 0.5  # window centre = camera cell
    print(f"WB1 ok: window centre=({cx:.1f},{cz:.1f}) cell={cell} span={span}")

    # WB2: fixed clock.
    a = ipc.call("water.dynamic_status")
    time.sleep(2.0)
    b = ipc.call("water.dynamic_status")
    dt = b["water_time"] - a["water_time"]
    if dt <= 0.5:
        fail(f"WB2 water time did not run ({dt:.3f} s in 2 s); set the water clock to Realtime")
    steps = b["steps_total"] - a["steps_total"]
    expect = dt / b["step_seconds"]
    print(f"WB2 water dt={dt:.3f}s steps={steps} expected~{expect:.1f}")
    # Idle fields do not step: start a long, gentle source first if needed.
    if not a["active"]:
        ipc.call("water.add_wake", position=[cx + 20.0, cz + 20.0], radius_m=0.1, depth_m=0.0,
                 duration_s=5.0)
        time.sleep(0.3)
        a = ipc.call("water.dynamic_status")
        time.sleep(2.0)
        b = ipc.call("water.dynamic_status")
        dt = b["water_time"] - a["water_time"]
        steps = b["steps_total"] - a["steps_total"]
        expect = dt / b["step_seconds"]
        print(f"WB2 (active) water dt={dt:.3f}s steps={steps} expected~{expect:.1f}")
    if abs(steps - expect) > 3.0 + 0.02 * expect:
        fail(f"WB2 steps {steps} vs water time {expect:.1f} (dropped backlog? max 4 steps/frame)")

    # WB3: ring speed. Body 6 m ahead of the window centre (+x), plunge 0.3 m.
    bx, bz = cx + 6.0, cz
    ipc.call("water.add_wake", position=[bx, bz], radius_m=0.6, depth_m=0.3, duration_s=0.35,
             ramp_s=0.1)
    ray = [[bx - 0.25 * i, bz] for i in range(0, 64)]  # toward -x, 16 m
    time.sleep(0.8)
    p1 = probe(ipc, ray)
    time.sleep(1.2)
    p2 = probe(ipc, ray)
    r1, h1 = ring_radius(p1, bx, bz)
    r2, h2 = ring_radius(p2, bx, bz)
    dtw = p2["water_time"] - p1["water_time"]
    speed = (r2 - r1) / dtw if dtw > 0 else 0.0
    print(f"WB3 ring r={r1:.2f}m (|h|={h1:.4f}) -> r={r2:.2f}m (|h|={h2:.4f}) "
          f"in {dtw:.2f}s water: {speed:.2f} m/s")
    if h1 < 1e-3:
        fail("WB3 no ring (|h| < 1 mm): is there water under the window centre?")
    if not (0.3 <= speed <= 2.6):
        fail(f"WB3 ring speed {speed:.2f} m/s outside 0.3..2.6")

    # WB4: energy decays after the body left.
    e1 = p1["height_sq_integral"]
    time.sleep(2.0)
    p3 = probe(ipc, ray)
    e3 = p3["height_sq_integral"]
    print(f"WB4 height_sq_integral {e1:.3e} -> {e3:.3e}")
    if not (e3 < e1):
        fail("WB4 wave energy did not decay")

    if skip_quiet:
        print("PASS WB1-WB4 (WB5 skipped)")
        return
    # WB5: idle 15 s after the last source.
    deadline = time.time() + 22.0
    while time.time() < deadline:
        st = ipc.call("water.dynamic_status")
        if not st["active"]:
            break
        time.sleep(0.5)
    if st["active"]:
        fail(f"WB5 still active, quiet_seconds_left={st['quiet_seconds_left']}")
    print("PASS WB1-WB5")


if __name__ == "__main__":
    main()
