"""Water V4 W6d acceptance: editing a river point by point, over IPC.

water.river_edit is what the viewport handles and the water panel call, so this
tests the clicks without a mouse. Needs an EMPTY project (it refuses others),
removes its river and ground at the end. About 5 s.

    python scripts/test/test_water_w6d_river_edit.py

  RE1  selecting a point is state the editor shares.
  RE2  a point inserted on the line does not move the water.
  RE3  moving and widening a point moves and widens the water there.
  RE4  undo and redo restore the points, and nothing else.
  RE5  what is wrong is refused, and the river stays as it was.
  RE6  ground_offset puts a point above the ground.
  RE7  a steady slope is a slope: no level tread at every point.
Not covered: picking, dragging and how it is drawn. Look at it.
"""

from __future__ import annotations

import sys

from rt_ipc import RtIpc, RtIpcError


def fail(msg: str) -> None:
    print("FAIL", msg)
    sys.exit(1)


def main() -> None:
    ipc = RtIpc()
    objects = ipc.call("scene.list_objects")
    if objects:
        fail(f"the open scene has {len(objects)} objects; open a new empty project first")

    def height(x: float, z: float) -> float | None:
        q = ipc.call("water.query", position=[x, 0.0, z])
        return q["surface_elevation"] if q["valid"] else None

    # Unevenly spaced on purpose, falling 1 m in 20.
    xs = [0.0, 12.0, 40.0, 60.0, 100.0]
    body = ipc.call("water.create", name="W6dRiver", kind="river", preset="river", river_points=[
        {"position": [x, 10.0 - x / 20.0, 0.0], "width": 6.0, "depth": 1.0, "flow_speed": 1.5} for x in xs])
    river = int(body["body"]["id"])
    ground = False
    try:
        # RE7
        worst = 0.0
        for i in range(2, 49):
            y = height(2.0 * i, 0.0)
            if y is None:
                fail(f"RE7 no water at x {2.0 * i}")
            worst = max(worst, abs(y - (10.0 - 2.0 * i / 20.0)))
        print(f"RE7 steady slope: off the line by at most {worst * 100.0:.1f} cm")
        if worst > 0.05:
            fail("RE7 the water steps down at its points")

        # RE1
        ipc.call("water.river_edit", op="select", id=river, point=2)
        s = ipc.call("water.river_edit")
        if s["id"] != river or s["point"] != 2 or len(s["points"]) != 5:
            fail(f"RE1 selection not kept: {s}")
        along = [p["along_m"] for p in s["points"]]
        if along != sorted(along) or abs(along[-1] - s["length_m"]) > 0.05:
            fail(f"RE1 distances along the river are wrong: {along}, length {s['length_m']}")
        print(f"RE1 point 2 selected, river {s['length_m']:.1f} m")

        # RE3 (a bend, so that RE2 has a curve to keep)
        s = ipc.call("water.river_edit", op="set", id=river, point=2, position=[40.0, 8.0, 12.0], width=10.0)
        if height(40.0, 12.0) is None or height(40.0, 16.0) is None or height(40.0, 0.0) is not None:
            fail("RE3 the water did not follow the point")
        print("RE3 the water followed the point and its width")

        # RE2
        before = ipc.call("water.river_edit")
        mid = 0.5 * (before["points"][1]["along_m"] + before["points"][2]["along_m"])
        s = ipc.call("water.river_edit", op="insert", id=river, along=mid)
        if len(s["points"]) != 6 or s["point"] != 2:
            fail(f"RE2 inserted at {s['point']} of {len(s['points'])}")
        grow = abs(s["length_m"] - before["length_m"])
        print(f"RE2 inserted at {mid:.1f} m, the river's length changed by {grow * 100.0:.1f} cm")
        if grow > 0.5:
            fail("RE2 inserting a point bent the river")

        # RE4
        ipc.call("water.update", id=river, waterfall_spray=0.25)
        ipc.call("undo")
        back = ipc.call("water.river_edit")
        if len(back["points"]) != 5:
            fail(f"RE4 undo left {len(back['points'])} points")
        if abs(ipc.call("water.get", id=river)["body"]["waterfall_spray"] - 0.25) > 1e-4:
            fail("RE4 undo also took back an edit that was not to the points")
        ipc.call("redo")
        if len(ipc.call("water.river_edit")["points"]) != 6:
            fail("RE4 redo did not bring the point back")
        print("RE4 undo and redo restore the points only")

        # RE5
        bad = [dict(op="set", point=99, width=2.0), dict(op="set", point=0, width="wide"),
               dict(op="set", point=0, position=[1.0, None, 2.0]), dict(op="insert"), dict(op="nonsense"),
               dict(op="set", point=0, width=-1.0)]
        kept = ipc.call("water.river_edit")["points"]
        for params in bad:
            try:
                ipc.call("water.river_edit", id=river, **params)
            except RtIpcError:
                continue
            fail(f"RE5 accepted {params}")
        if ipc.call("water.river_edit")["points"] != kept:
            fail("RE5 a refused edit changed the river")
        while len(ipc.call("water.river_edit")["points"]) > 2:
            ipc.call("water.river_edit", op="remove", id=river, point=1)
        try:
            ipc.call("water.river_edit", op="remove", id=river, point=0)
            fail("RE5 a river with one point left")
        except RtIpcError:
            pass
        print("RE5 wrong input refused, never below 2 points")

        # RE6
        ipc.call("scene.create_mesh", name="W6dGround", indices=[0, 1, 2, 2, 1, 3], positions=[
            [-20.0, 2.0, -40.0], [-20.0, 2.0, 40.0], [120.0, 2.0, -40.0], [120.0, 2.0, 40.0]])
        ground = True
        s = ipc.call("water.river_edit", op="set", id=river, point=1, position=[90.0, 20.0, 5.0], ground_offset=0.75)
        y = s["points"][1]["position"][1]
        print(f"RE6 on the ground: {s['on_ground']}, at y {y:.2f} (ground 2.00)")
        if not s["on_ground"] or abs(y - 2.75) > 0.01:
            fail("RE6 the point does not stand above the ground")
        s = ipc.call("water.river_edit", op="append", id=river, position=[130.0, 3.0, 5.0])
        if len(s["points"]) != 3 or s["point"] != 2:
            fail("RE6 append did not extend the mouth")
    finally:
        ipc.call("water.remove", id=river)
        if ground:
            ipc.call("scene.delete", name="W6dGround")
    if ipc.call("water.river_edit")["id"] == river:
        fail("the removed river is still selected")
    print("PASS RE1-RE7")


if __name__ == "__main__":
    main()
