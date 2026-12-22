"""Water V4 W6a acceptance: river flow around bed and rocks, over IPC.

Builds its own small scene in an EMPTY project: a sloped, bending valley, a
stream in it, three rocks standing in the water and a plank bridge. It refuses
to touch a scene that already has objects. The scene is left open so you can
look at it (nothing is saved).

    python scripts/test/test_water_w6a_river.py            numeric checks
    python scripts/test/test_water_w6a_river.py --drop     then drops a box in

  RF1  the bake ran by itself: every rock found, the bridge is not one, no
       section dammed, solver converged.
  RF2  water slows and rises in front of a rock, runs faster beside it, and
       leaves a slow foamy wake.
  RF3  the flow turns outwards on both sides, and water.query (physics) reads
       the same velocity as the ribbon.
  RF4  a river edit marks the field stale and it re-bakes on its own.
  RF5  moving a rock re-bakes too.
  RF6  the wake field knows the river: foam from a splash drifts downstream.
Sneaky failure: with no field bound the ribbon still draws moving ripples and
looks plausible; RF1 plus foam behind the rocks are the proof.
"""

from __future__ import annotations

import math
import sys
import time

from rt_ipc import RtIpc

SPEED = 1.5
WIDTH = 8.0
DEPTH = 1.0
LENGTH = 60.0
ROCKS = [(20.0, 0.0, 1.2), (34.0, 1.7, 0.8), (42.0, -1.5, 0.9)]  # x, offset from the centre, radius


def centre_z(x: float) -> float:
    return 3.0 * math.sin(x / LENGTH * 2.0 * math.pi)


def surface_y(x: float) -> float:
    return 3.0 - 0.03 * x


def fail(msg: str) -> None:
    print("FAIL", msg)
    sys.exit(1)


def valley() -> dict:
    nx, nz = 76, 65
    pos, idx = [], []
    for i in range(nx):
        x = -8.0 + i
        for j in range(nz):
            z = -16.0 + 0.5 * j
            d = abs(z - centre_z(x))
            if d < 5.0:
                y = surface_y(x) - DEPTH + 1.4 * (d / 5.0) ** 4
            else:
                y = surface_y(x) + 0.4 + 0.35 * (d - 5.0)
            pos.append([round(x, 3), round(y, 3), round(z, 3)])
    for i in range(nx - 1):
        for j in range(nz - 1):
            a, b, c, d = i * nz + j, i * nz + j + 1, (i + 1) * nz + j, (i + 1) * nz + j + 1
            idx += [a, b, c, b, d, c]
    return {"name": "W6aValley", "positions": pos, "indices": idx}


def ball(name: str, r: float) -> dict:
    """UV sphere of radius r around the origin, outward winding."""
    rings, segs = 10, 16
    pos = [[0.0, r, 0.0]]
    for i in range(1, rings):
        t = math.pi * i / rings
        for j in range(segs):
            p = 2.0 * math.pi * j / segs
            pos.append([round(r * math.sin(t) * math.cos(p), 4), round(r * math.cos(t), 4),
                        round(r * math.sin(t) * math.sin(p), 4)])
    pos.append([0.0, -r, 0.0])
    last, idx = len(pos) - 1, []
    at = lambda i, j: 1 + (i - 1) * segs + j % segs
    for j in range(segs):
        idx += [0, at(1, j + 1), at(1, j)]
        for i in range(1, rings - 1):
            idx += [at(i, j), at(i, j + 1), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)]
        idx += [last, at(rings - 1, j), at(rings - 1, j + 1)]
    return {"name": name, "positions": pos, "indices": idx}


def river_points() -> list[dict]:
    return [{"position": [x, surface_y(x), centre_z(x)], "width": WIDTH, "depth": DEPTH,
             "flow_speed": SPEED} for x in (0.0, 7.5, 15.0, 22.5, 30.0, 37.5, 45.0, 52.5, 60.0)]


def at_river(x: float, offset: float) -> list[float]:
    """World [x, z] `offset` metres across the stream from its centre at x."""
    dz = centre_z(x + 0.05) - centre_z(x - 0.05)
    n = math.hypot(0.1, dz)
    return [x - offset * dz / n, centre_z(x) + offset * 0.1 / n]


def wait_flow(ipc: RtIpc, river: int, after: int, what: str) -> dict:
    t_end = time.time() + 8.0
    while time.time() < t_end:
        out = ipc.call("water.river_flow", id=river)
        r = out["rivers"][0] if out["rivers"] else {}
        if r.get("has_field") and out["version"] > after:
            return out
        time.sleep(0.1)
    fail(f"{what}: no new flow field within 8 s: {out}")
    return {}


def main() -> None:
    ipc = RtIpc()
    objects = ipc.call("scene.list_objects")
    if objects:
        fail(f"the open scene has {len(objects)} objects; open a new empty project first")

    start = ipc.call("water.river_flow")["version"]
    ipc.call("scene.create_mesh", **valley())
    for i, (x, off, r) in enumerate(ROCKS):
        name = f"W6aRock{i}"
        ipc.call("scene.create_mesh", **ball(name, r))
        px, pz = at_river(x, off)
        ipc.call("scene.set_transform", name=name, translation=[px, surface_y(x) - 0.1, pz])
    bx = 28.0
    plank = ipc.call("scene.add_primitive", type="cube", name="W6aBridge", size=1.0)
    ipc.call("scene.set_transform", name=plank, translation=[bx, surface_y(bx) + 1.6, centre_z(bx)],
             scale=[1.5, 0.15, 14.0])
    body = ipc.call("water.create", name="W6aStream", kind="river", preset="river",
                    river_points=river_points())
    river = int(body["body"]["id"])
    ipc.call("water.set_time", time_mode="realtime")
    ipc.call("viewport.set_shading", mode="material")
    ipc.call("camera.set_position", position=[12.0, 9.0, centre_z(12.0) - 9.0])
    ipc.call("camera.set_target", target=[21.0, surface_y(21.0), centre_z(21.0)])

    # RF1
    out = wait_flow(ipc, river, start, "RF1")
    bake = out["rivers"][0]["bake"]
    print("RF1", bake)
    if bake["obstacles"] != len(ROCKS):
        fail(f"RF1 {bake['obstacles']} obstacles, expected {len(ROCKS)} (4 = the bridge counts as a rock)")
    if bake["dammed_sections"] != 0 or bake["ground_nodes"] == 0:
        fail("RF1 the valley was read as a dam, or not at all")
    if bake["residual"] > 0.02 or bake["last_issue"]:
        fail(f"RF1 solver: residual {bake['residual']}, issue {bake['last_issue']!r}")

    # RF2 / RF3 around the first rock
    x, off, r = ROCKS[0]
    pts = [at_river(x - r - 0.5, off), at_river(x, off + r + 0.6), at_river(x, off - r - 0.6),
           at_river(x + r + 1.0, off), at_river(x - r - 0.2, off + 0.8), at_river(x - r - 0.2, off - 0.8),
           at_river(10.0, 0.0)]
    s = ipc.call("water.river_flow", id=river, points=pts)["samples"]
    if not all(p["in_river"] and "flow_along" in p for p in s):
        fail(f"RF2 a point fell outside the river: {s}")
    bow, left, right, wake, up_l, up_r, calm = s
    print("RF2 bow {:.2f} m/s h {:+.3f} | beside {:.2f} / {:.2f} | wake {:.2f} foam {:.2f} | open {:.2f}".format(
        bow["flow_along"], bow["height_offset"], left["flow_along"], right["flow_along"],
        wake["flow_along"], wake["foam"], calm["flow_along"]))
    if not (bow["flow_along"] < 0.7 * calm["flow_along"] and bow["height_offset"] > 0.0):
        fail("RF2 water does not stop and rise in front of the rock")
    if not min(left["flow_along"], right["flow_along"]) > calm["flow_along"]:
        fail("RF2 water does not speed up beside the rock")
    if not (wake["flow_along"] < 0.6 * calm["flow_along"] and wake["foam"] > 0.1):
        fail("RF2 no slow, foamy wake")
    print("RF3 across {:+.2f} / {:+.2f} m/s".format(up_l["flow_across"], up_r["flow_across"]))
    if not (up_l["flow_across"] > 0.05 and up_r["flow_across"] < -0.05):
        fail("RF3 the flow does not part around the rock")
    for p in (up_l, calm):
        q = ipc.call("water.query", position=[p["x"], p["surface_y"] - 0.2, p["z"]])
        v, want = q["flow_velocity"], math.hypot(p["flow_along"], p["flow_across"])
        if not q["valid"] or abs(math.hypot(v[0], v[2]) - want) > 0.05 + 0.05 * want:
            fail(f"RF3 water.query flows {v}, the ribbon {want:.2f} m/s")

    # RF4
    version = out["version"]
    pts_edit = river_points()
    for p in pts_edit:
        p["flow_speed"] = 2.0
    ipc.call("water.update", id=river, river_points=pts_edit)
    out = wait_flow(ipc, river, version, "RF4")
    fast = ipc.call("water.river_flow", id=river, points=[pts[-1]])["samples"][0]
    print("RF4 authored 1.5 -> 2.0 m/s: open water {:.2f} -> {:.2f}".format(calm["flow_along"], fast["flow_along"]))
    if not 1.2 < fast["flow_along"] / calm["flow_along"] < 1.5:
        fail("RF4 the re-baked speed does not follow the river")

    # RF5
    version = out["version"]
    ipc.call("scene.set_transform", name="W6aRock0", translation=[x, 30.0, 40.0])
    out = wait_flow(ipc, river, version, "RF5")
    freed = ipc.call("water.river_flow", id=river, points=[pts[0]])["samples"][0]
    print("RF5 rock gone: {} obstacles, {:.2f} m/s where it stood".format(
        out["rivers"][0]["bake"]["obstacles"], freed["flow_along"]))
    if out["rivers"][0]["bake"]["obstacles"] != len(ROCKS) - 1:
        fail("RF5 the moved rock is still in the flow")
    px, pz = at_river(x, off)
    ipc.call("scene.set_transform", name="W6aRock0", translation=[px, surface_y(x) - 0.1, pz])
    wait_flow(ipc, river, out["version"], "RF5 (rock back)")

    # RF6: foam centroid of a splash, carried by the current
    st = ipc.call("water.dynamic_status")
    if not st["ready"]:
        fail(f"RF6 dynamic field not ready: {st.get('last_issue')!r}")
    sx = 8.0
    grid = [at_river(sx - 2.0 + 0.4 * i, -2.0 + 0.5 * j) for i in range(26) for j in range(9)]
    ipc.call("water.add_wake", position=at_river(sx, 0.0), radius_m=0.6, depth_m=0.3, duration_s=0.3, ramp_s=0.1)
    seen = []
    for delay in (0.6, 0.9):
        time.sleep(delay)
        armed = ipc.call("water.dynamic_status", arm=True)["probe"]["armed"]
        t_end = time.time() + 3.0
        while True:
            st = ipc.call("water.dynamic_status", points=grid)
            p = st["probe"]
            if p.get("valid") and p.get("request", 0) >= armed:
                break
            if time.time() > t_end:
                fail("RF6 probe never came back (is the viewport drawing frames?)")
            time.sleep(0.05)
        total = sum(q["foam"] for q in p["samples"])
        if total < 0.05:
            fail("RF6 the splash left no foam")
        seen.append((p["water_time"], sum(q["foam"] * q["x"] for q in p["samples"]) / total))
    if st["river_current_nodes"] == 0:
        fail("RF6 the wake field sees no river current")
    drift = (seen[1][1] - seen[0][1]) / max(seen[1][0] - seen[0][0], 1e-3)
    print(f"RF6 foam drifts {drift:.2f} m/s downstream (river ~{fast['flow_along']:.2f})")
    if not 0.4 * fast["flow_along"] < drift < 1.6 * fast["flow_along"]:
        fail("RF6 foam does not ride the current")
    print("PASS RF1-RF6")

    if "--drop" in sys.argv:
        ipc.call("physics.add_body", object="W6aValley", motion_type="static", shape="mesh")
        box = ipc.call("scene.add_primitive", type="cube", name="W6aBox", size=0.7)
        ipc.call("scene.set_transform", name=box, translation=[14.0, surface_y(14.0) + 3.0, centre_z(14.0)])
        ipc.call("physics.add_body", object=box, motion_type="dynamic", mass=120.0)
        ipc.call("physics.reset")
        ipc.call("timeline.set_range", start_frame=0, end_frame=2000)
        ipc.call("timeline.set_frame", frame=0)
        # The timeline only advances while its panel is drawn (found 2026-12-22).
        ipc.call("editor.set_bottom_editor", name="dope_sheet")
        ipc.call("timeline.play")
        print("box dropped at x = 14; watch the splash foam drift downstream. The box sinks "
              "unless its 'Use Fluid Coupling' is on (Physics > Fluid tab).")


if __name__ == "__main__":
    main()
