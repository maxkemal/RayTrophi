"""Live IPC acceptance test for the runtime physics surface (physics.add_constraint,
remove_constraint, set_constraint_motor, list_constraints, apply_impulse, set_velocity,
raycast, overlap_sphere).

Builds its own fixtures far from the origin (x ~ 5000), steps the shared physics world with
physics.step batches, and deletes everything it created. Run with Studio open:

    python scripts/test/rt_physics_runtime_ipc.py

Not copied anywhere the app loads from: it drives the app from outside the pipe. A copy lives
in x64/Release/scripts/test/ for parity with the other IPC tests.
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rt_ipc import RtIpc, RtIpcError  # noqa: E402

RUN = str(int(time.time()))[-6:]
FAIL: list[str] = []
SPAWNED: list[str] = []
CONSTRAINTS: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(("  OK   " if ok else "  FAIL ") + label + ("" if ok or not detail else " -- " + detail))
    if not ok:
        FAIL.append(label)


def unique(stem: str) -> str:
    return "%s_%s" % (stem, RUN)


def steps(rt: RtIpc, count: int, dt: float = 1.0 / 120.0) -> None:
    rt.call("batch", calls=[{"method": "physics.step", "params": {"dt": dt}}
                            for _ in range(count)])


def spawn(rt: RtIpc, stem: str, position, motion: str) -> str:
    name = unique(stem)
    rt.call("scene.add_primitive", type="cube", name=name)
    rt.call("scene.set_transform", name=name, translation=list(position))
    rt.call("physics.add_body", object=name, motion_type=motion, mass=1.0)
    SPAWNED.append(name)
    return name


def main() -> int:
    rt = RtIpc()
    try:
        base = spawn(rt, "PhysRt_Base", (5000.0, 0.0, 5000.0), "static")
        arm = spawn(rt, "PhysRt_Arm", (5001.0, 0.0, 5000.0), "dynamic")
        free = spawn(rt, "PhysRt_Free", (5100.0, 200.0, 5000.0), "dynamic")
        steps(rt, 4)  # creates the Jolt bodies and the shared world

        # --- hinge lifecycle -----------------------------------------------------
        cid = unique("hinge")
        CONSTRAINTS.append(cid)
        added = rt.call("physics.add_constraint", id=cid, type="hinge", body_a=base,
                        body_b=arm, anchor=[5000.5, 0.0, 5000.0], axis=[0, 0, 1],
                        limits={"min": -1.2, "max": 1.2})
        check("add_constraint returns the id", added.get("id") == cid, str(added))
        steps(rt, 6)
        listing = rt.call("physics.list_constraints")
        row = next((c for c in listing["constraints"] if c["id"] == cid), None)
        check("list_constraints reports the hinge", row is not None, str(listing))
        check("hinge is live after stepping", bool(row and row.get("live")), str(row))
        before = row.get("value", 0.0) if row else 0.0

        rt.call("physics.set_constraint_motor", id=cid, mode="velocity", target=2.0)
        # Read INSIDE the stepping batch: outside Playtest/timeline the frame loop
        # reverts IPC physics.step (bugfix_physics_step_reverted_by_frame_loop), so a
        # separate list_constraints call would measure the reverted pose.
        batch = rt.call("batch", calls=[{"method": "physics.step", "params": {"dt": 1.0 / 120.0}}
                                        for _ in range(60)] +
                        [{"method": "physics.list_constraints", "params": {}}])
        listed = batch[-1].get("result", {}) if isinstance(batch, list) and batch else {}
        row2 = next((c for c in listed.get("constraints", []) if c["id"] == cid), {})
        check("motor mode is stored", row2.get("motor_mode") == "velocity", str(row2))
        moved = abs(row2.get("value", before) - before)
        check("velocity motor moves the hinge angle", moved > 0.05,
              "angle %.4f -> %.4f" % (before, row2.get("value", before)))

        rt.call("physics.remove_constraint", id=cid)
        ids = [c["id"] for c in rt.call("physics.list_constraints")["constraints"]]
        check("remove_constraint drops the joint", cid not in ids, str(ids))
        CONSTRAINTS.clear()

        # --- impulse / velocity --------------------------------------------------
        # A real impulse is mass-scaled (dv = J / m): compare J against 2J rather
        # than assuming dv == J (the pre-2026-11-30 velocity-push behaviour).
        rt.call("physics.set_velocity", object=free, linear=[0, 0, 0], angular=[0, 0, 0])
        rt.call("physics.apply_impulse", object=free, impulse=[3.0, 0.0, 0.0])
        vel = rt.call("physics.set_velocity", object=free, angular=[0, 0, 0])["linear"]
        rt.call("physics.set_velocity", object=free, linear=[0, 0, 0], angular=[0, 0, 0])
        rt.call("physics.apply_impulse", object=free, impulse=[6.0, 0.0, 0.0])
        vel_double = rt.call("physics.set_velocity", object=free, angular=[0, 0, 0])["linear"]
        check("apply_impulse is mass-scaled and linear in J",
              vel[0] > 1e-4 and abs(vel_double[0] - 2.0 * vel[0]) < 0.02 * max(1.0, vel_double[0]),
              "J=3 -> %s, J=6 -> %s" % (vel, vel_double))
        vel2 = rt.call("physics.set_velocity", object=free, linear=[0, 7.0, 0])["linear"]
        check("set_velocity writes the linear velocity", abs(vel2[1] - 7.0) < 0.05,
              "linear=%s" % (vel2,))

        # --- queries -------------------------------------------------------------
        hit = rt.call("physics.raycast", origin=[5000.0, 5.0, 5000.0], direction=[0, -1, 0],
                      max_distance=20.0)
        check("raycast hits the static base", hit.get("hit") is True and
              hit.get("object") == base, str(hit))
        miss = rt.call("physics.raycast", origin=[9000.0, 5.0, 9000.0], direction=[0, -1, 0],
                       max_distance=20.0)
        check("raycast reports a miss", miss.get("hit") is False, str(miss))
        overlap = rt.call("physics.overlap_sphere", center=[5000.0, 0.0, 5000.0], radius=0.8)
        check("overlap_sphere finds the base", base in overlap.get("objects", []), str(overlap))

        # --- bad input must error, never abort the app -----------------------------
        bad_cases = [
            ("physics.add_constraint", {"id": "x", "type": "hinge", "body_a": base,
                                        "anchor": [0, 0, 0], "bogus": 1}),
            ("physics.add_constraint", {"id": "x", "type": "hinge", "body_a": base,
                                        "anchor": "nope"}),
            ("physics.add_constraint", {"id": "x", "type": "rope", "body_a": base,
                                        "anchor": [0, 0, 0]}),
            ("physics.add_constraint", {"id": "x", "type": "hinge", "body_a": "NoSuchBody",
                                        "anchor": [0, 0, 0]}),
            ("physics.set_constraint_motor", {"id": "NoSuchJoint", "mode": "velocity"}),
            ("physics.set_constraint_motor", {"id": "x", "mode": 5}),
            ("physics.apply_impulse", {"object": "NoSuchBody", "impulse": [1, 0, 0]}),
            ("physics.apply_impulse", {"object": free, "impulse": [1, 0]}),
            ("physics.set_velocity", {"object": free}),
            ("physics.raycast", {"origin": [0, 0, 0], "direction": [0, 0, 0]}),
            ("physics.overlap_sphere", {"center": [0, 0, 0], "radius": -1}),
            ("physics.remove_constraint", {"id": "NoSuchJoint"}),
        ]
        for method, params in bad_cases:
            ok, message = rt.try_call(method, **params)
            check("%s rejects %s" % (method, sorted(params)), not ok, str(message))
        alive = rt.call("physics.list_constraints")
        check("the app is still answering after the bad requests", "constraints" in alive)
        return 1 if FAIL else 0
    finally:
        for cid in CONSTRAINTS:
            rt.try_call("physics.remove_constraint", id=cid)
        for name in SPAWNED:
            rt.try_call("physics.remove_body", object=name)
            rt.try_call("scene.delete", name=name)
        if FAIL:
            print("FAILED: " + ", ".join(FAIL))
        else:
            print("ALL PASSED")
        rt.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RtIpcError as exc:
        print("ERROR: %s" % exc)
        raise SystemExit(2)
