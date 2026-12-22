"""Water V4 W6b acceptance: waterfalls and floating bodies, over IPC.

Builds its own small scene in an EMPTY project: an upper stream, an 8 m
waterfall and a lower stream, with a crate floating down the lower one. It
refuses to touch a scene that already has objects. The scene is left open so
you can look at it (nothing is saved). About 30 s.

    python scripts/test/test_water_w6b_falls.py

  WF1  one fall found, falling freely: impact speed from energy, white pool
       that clears downstream.
  WF2  the falling water keeps the pool moving (dynamic wave field).
  WF3  spray follows the authored amount; the fall slope can turn it off.
  WF4  the fall is heard near it and not from far away.
  WF5  a coupled crate floats and is carried downstream; an uncoupled one sinks.
Not covered: how the curtain, the spray and the sound come across. Look and listen.
"""

from __future__ import annotations

import math
import sys
import time

from rt_ipc import RtIpc

DROP = 8.0
SPEED = 1.5
WIDTH = 8.0
LIP_X = 30.0
BASE_X = 33.0
LENGTH = 70.0
TOP = 10.0


def fail(msg: str) -> None:
    print("FAIL", msg)
    sys.exit(1)


def surface_y(x: float) -> float:
    if x <= LIP_X:
        return TOP
    return TOP - DROP


def ground() -> dict:
    """Bed 1 m under the water, banks rising beside it, a rock step under the lip."""
    xs = [-8.0, 0.0, 10.0, 20.0, 29.0, 29.5, 29.6, 31.0, 34.0, 40.0, 50.0, 60.0, 70.0, 78.0]
    zs = [-16.0, -10.0, -6.0, -4.6, -3.6, -2.0, 0.0, 2.0, 3.6, 4.6, 6.0, 10.0, 16.0]
    pos, idx = [], []
    for x in xs:
        top = TOP if x <= 29.5 else TOP - DROP
        for z in zs:
            d = abs(z)
            pos.append([x, top - 1.0 if d < 4.0 else top + 0.5 + 0.3 * (d - 4.6), z])
    n = len(zs)
    for i in range(len(xs) - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            idx += [a, b, c, b, d, c]
    return {"name": "W6bGround", "positions": pos, "indices": idx}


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


def look(ipc: RtIpc, position: list[float], target: list[float]) -> None:
    ipc.call("camera.set_position", position=position)
    ipc.call("camera.set_target", target=target)


def main() -> None:
    ipc = RtIpc()
    objects = ipc.call("scene.list_objects")
    if objects:
        fail(f"the open scene has {len(objects)} objects; open a new empty project first")
    start = ipc.call("water.river_flow")["version"]
    ipc.call("scene.create_mesh", **ground())
    points = [{"position": [x, y, 0.0], "width": WIDTH, "depth": 1.0, "flow_speed": SPEED}
              for x, y in ((0, TOP), (15, TOP), (LIP_X, TOP), (BASE_X, TOP - DROP), (50, TOP - DROP), (LENGTH, TOP - DROP))]
    body = ipc.call("water.create", name="W6bFalls", kind="river", preset="river", river_points=points)
    river = int(body["body"]["id"])
    ipc.call("water.set_time", time_mode="realtime")
    ipc.call("viewport.set_shading", mode="material")
    look(ipc, [47.0, 6.0, 9.0], [BASE_X, 5.0, 0.0])

    # WF1
    out = wait_flow(ipc, river, start, "WF1")
    r = out["rivers"][0]
    if "falls" not in r:
        fail("WF1 water.river_flow has no 'falls': the exe is older than W6b")
    if len(r["falls"]) != 1:
        fail(f"WF1 {len(r['falls'])} falls, expected 1")
    f = r["falls"][0]
    want = math.sqrt(SPEED * SPEED + 2.0 * 9.81 * f["drop_m"])
    print("WF1 drop {:.1f} m, lands at {:.1f} m/s after {:.2f} s, {} of {} spray cards".format(
        f["drop_m"], f["impact_speed_mps"], f["flight_s"], r["spray_cards"]["drawn"], r["spray_cards"]["built"]))
    if abs(f["drop_m"] - DROP) > 0.5 or abs(f["impact_speed_mps"] / want - 1.0) > 0.1:
        fail(f"WF1 not a free fall (energy gives {want:.1f} m/s)")
    s = ipc.call("water.river_flow", id=river, points=[[15.0, 0.0], [BASE_X + 2.0, 0.0], [LENGTH - 6.0, 0.0]])["samples"]
    print("WF1 foam above {:.2f}, in the pool {:.2f}, downstream {:.2f}".format(*(p["foam"] for p in s)))
    if not (s[0]["foam"] < 0.15 and s[1]["foam"] > 0.4 and s[2]["foam"] < 0.5 * s[1]["foam"]):
        fail("WF1 the pool is not white, or never clears")

    # WF2
    grid = [[BASE_X - 1.0 + 0.5 * i, -3.0 + 0.75 * j] for i in range(13) for j in range(9)]
    time.sleep(1.5)
    armed = ipc.call("water.dynamic_status", arm=True)["probe"]["armed"]
    t_end = time.time() + 3.0
    while True:
        st = ipc.call("water.dynamic_status", points=grid)
        p = st["probe"]
        if p.get("valid") and p.get("request", 0) >= armed:
            break
        if time.time() > t_end:
            fail("WF2 probe never came back (is the viewport drawing frames?)")
        time.sleep(0.05)
    high = max(abs(q["height"]) for q in p["samples"])
    foam = max(q["foam"] for q in p["samples"])
    print(f"WF2 pool waves up to {high:.3f} m, foam {foam:.2f}")
    if not 0.005 < high < 1.0:
        fail("WF2 the pool is still, or it blows up")

    # WF3
    ipc.call("water.update", id=river, waterfall_spray=0.0)
    none = ipc.call("water.river_flow", id=river)["rivers"][0]["spray_cards"]["drawn"]
    ipc.call("water.update", id=river, waterfall_spray=1.0, waterfall_threshold_slope=20.0)
    flat = len(ipc.call("water.river_flow", id=river)["rivers"][0]["falls"])
    ipc.call("water.update", id=river, waterfall_threshold_slope=0.65)
    back = len(ipc.call("water.river_flow", id=river)["rivers"][0]["falls"])
    print(f"WF3 spray 0 draws {none} cards; slope limit 20 leaves {flat} falls, 0.65 brings back {back}")
    if none != 0 or flat != 0 or back != 1:
        fail("WF3 the authored fall settings do not reach the fall")

    # WF4 (audio follows the timeline: a stopped one is silent, like every other source)
    ipc.call("timeline.set_range", start_frame=0, end_frame=2000)
    ipc.call("timeline.set_frame", frame=0)
    ipc.call("timeline.play")
    time.sleep(2.0)
    status = ipc.call("audio.status")
    near = status.get("water_voices", [])
    if not near:
        fail(f"WF4 silent next to the fall (audio status: {status.get('status')!r}; paused transport or no device?)")
    print("WF4 near:", [(round(v["gain"], 2), round(v["pitch"], 2), v["playing"]) for v in near])
    if max(v["gain"] for v in near) < 0.2 or not any(v["playing"] for v in near):
        fail("WF4 the fall barely sounds")
    look(ipc, [3000.0, 50.0, 3000.0], [3010.0, 50.0, 3000.0])
    time.sleep(3.0)
    far = ipc.call("audio.status").get("water_voices", [])
    if far:
        fail(f"WF4 still heard 4 km away: {far}")
    look(ipc, [47.0, 6.0, 9.0], [BASE_X, 5.0, 0.0])
    ipc.call("timeline.pause")

    # WF5
    ipc.call("physics.add_body", object="W6bGround", motion_type="static", shape="mesh")
    names = []
    for i, z in enumerate((-1.5, 1.5)):
        name = ipc.call("scene.add_primitive", type="cube", name=f"W6bCrate{i}", size=0.6)
        ipc.call("scene.set_transform", name=name, translation=[42.0, surface_y(42.0) + 0.6, z])
        ipc.call("physics.add_body", object=name, motion_type="dynamic", mass=90.0,
                 render_writeback="transform")  # "bake" moves vertices, not the transform read below
        names.append(name)
    got = ipc.call("physics.set_fluid_coupling", object=names[0], enabled=True)
    if not got["enabled"] or ipc.call("physics.get_fluid_coupling", object=names[1])["enabled"]:
        fail("WF5 coupling did not stick, or is on by default")
    ipc.call("physics.reset")
    ipc.call("timeline.set_frame", frame=0)
    ipc.call("timeline.play")
    time.sleep(5.0)
    state = [ipc.call("physics.get_fluid_coupling", object=n)["last_step"] for n in names]
    at = [ipc.call("scene.get_transform", name=n)["translation"] for n in names]
    ipc.call("timeline.pause")
    print("WF5 coupled crate at x {:.1f} y {:+.2f}, {} of {} points wet; uncoupled at y {:+.2f} (surface {:.1f})".format(
        at[0][0], at[0][1], state[0]["submerged_points"], state[0]["sample_points"], at[1][1], surface_y(42.0)))
    if not state[0]["coupled"]:
        fail("WF5 no step coupled the crate (did the timeline play?)")
    if abs(at[0][1] - surface_y(42.0)) > 0.5:
        fail("WF5 the crate does not float")
    if at[0][0] < 43.0:
        fail("WF5 the crate is not carried downstream")
    if at[1][1] > surface_y(42.0) - 0.4:
        fail("WF5 the uncoupled crate did not sink")
    print("PASS WF1-WF5")


if __name__ == "__main__":
    main()
