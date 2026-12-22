"""Water V4 W4a-3 acceptance: wet sand behind the swash (CPU mirror over IPC).

Read-only: runs on ANY open scene whose primary ocean/lake has a shore field
and surf (water.shore_status -> bake.has_field, surf.runup_m > 0). It changes
nothing in the scene, so it is safe on the user's working scene too.

    python scripts/test/test_water_w4a3_wet_sand.py

It walks a transect from the sea up the beach (along the shore normal at the
point of the field closest to the waterline) and samples water.shore_status
points over ~1.5 wave periods of water time.

  WS1  sea side (sdf < 0, below still water): moisture 1 and film 1, always.
  WS2  high ground (above run-up reach + fringe): moisture 0, always.
  WS3  every beach point under the reach is at least the damp band (0.55).
  WS4  some beach point is covered by the swash (film ~1) at some moment and
       a point the swash left is drying (0 < film < 1, seconds_dry > 0).
  WS5  the wet line moves: the highest point with moisture > 0.6 is not the
       same at every sample time.
Sneaky failure: a water clock that does not advance (paused timeline) passes
WS1-WS3 and freezes the beach in one plausible-looking state; WS4/WS5 catch it.
The shaders draw the same formula (water_shore_field.glsl); the picture is
checked by eye (docs/dev/NEXT_BUILD_CHECKS.md, Water W4a-3).
"""

from __future__ import annotations

import math
import sys
import time

from rt_ipc import RtIpc

DAMP = 0.55


def fail(msg: str) -> None:
    print("FAIL", msg)
    sys.exit(1)


def main() -> None:
    ipc = RtIpc()
    st = ipc.call("water.shore_status")
    bake = st.get("bake", {})
    surf = st.get("surf", {})
    if not bake.get("has_field"):
        fail(f"no shore field (bake.last_issue={bake.get('last_issue')!r}); open a scene with a beach")
    if not surf or surf.get("runup_m", 0.0) <= 0.0:
        fail(f"no surf on the field's body: {surf}")
    period = float(surf["period_s"])
    reach_cap = float(surf["runup_m"])
    ox, oz = bake["origin"]
    sx, sz = bake["size"]
    print(f"field origin=({ox:.1f},{oz:.1f}) size=({sx:.1f},{sz:.1f}) "
          f"Hb={surf['breaker_height_m']:.2f} T={period:.1f}s R={reach_cap:.2f}m")

    # Find a waterline point: coarse grid, smallest |sdf| with a shore normal.
    n = 48
    grid = [[ox + sx * (i + 0.5) / n, oz + sz * (j + 0.5) / n] for j in range(n) for i in range(n)]
    samples = ipc.call("water.shore_status", points=grid)["samples"]
    best = None
    for s in samples:
        if not s.get("in_field"):
            continue
        nx, nz = s["normal"]
        if nx * nx + nz * nz < 0.25:
            continue
        if best is None or abs(s["sdf"]) < abs(best["sdf"]):
            best = s
    if best is None:
        fail("no waterline with a shore normal in the field")
    nx, nz = best["normal"]
    ln = math.hypot(nx, nz)
    nx, nz = nx / ln, nz / ln  # toward deeper water
    # Transect: 8 m out to sea, 40 m up the beach, 0.5 m steps.
    transect = [[best["x"] - nx * d, best["z"] - nz * d] for d in [x * 0.5 for x in range(-16, 81)]]
    print(f"transect at ({best['x']:.1f},{best['z']:.1f}) normal=({nx:.2f},{nz:.2f})")

    covered_seen = False
    drying_seen = False
    wet_lines = set()
    t_end = time.time() + 1.5 * period
    rounds = 0
    while time.time() < t_end or rounds < 4:
        rounds += 1
        pts = ipc.call("water.shore_status", points=transect)["samples"]
        top_wet = None
        for d_idx, s in enumerate(pts):
            if not s.get("in_field"):
                continue
            h = s["height_above_water"]
            m = s["wet_moisture"]
            f = s["wet_film"]
            reach = s["swash_reach"]
            if s["sdf"] <= 0.0 and h <= 0.0:
                if m != 1.0 or f != 1.0:
                    fail(f"WS1 sea point not wet: {s}")
                continue
            if h > reach + 0.6 + 0.1 * reach_cap:
                if m != 0.0 or f != 0.0:
                    fail(f"WS2 high point wet: {s}")
                continue
            if reach > 1e-3 and h < reach and m < DAMP - 1e-3:
                fail(f"WS3 beach point under the reach drier than the damp band: {s}")
            if f > 0.99 and h > 0.0:
                covered_seen = True
            if 0.0 < f < 0.99 and s["wet_seconds_dry"] > 0.0:
                drying_seen = True
            if m > 0.6:
                top_wet = d_idx
        wet_lines.add(top_wet)
        time.sleep(max(period / 12.0, 0.4))
    print(f"rounds={rounds} wet line positions={sorted(x for x in wet_lines if x is not None)}")
    if not covered_seen:
        fail("WS4 no beach point was ever under the swash")
    if not drying_seen:
        fail("WS4 no beach point was seen drying")
    if len(wet_lines) < 2:
        fail("WS5 the wet line never moved (water clock paused?)")
    print("PASS WS1-WS5")


if __name__ == "__main__":
    main()
