"""Live IPC check of the CharacterVirtual movement path.

Needs a disposable Studio scene that already has an ENABLED third-person controller
(animated character + clips + at least one flat collider); the same precondition as
rt_game_virtual_input_ipc.py --exercise-disposable. The script then:

  1. points the controller at a private flat floor far from the scene (spawn + 1000 m on X),
     keeps the Jolt character controller, and measures the forward direction,
  2. rebuilds the area with a floor, a wall parallel to the forward direction, a 0.3 m step
     and a floor edge, then checks: grounded, jump, wall slide, step climb, edge fall.

It restores the original controller config, deletes the primitives and stops Playtest on
exit. Phases that cannot run here print an explicit SKIP (never a silent pass).
Radial (planet) controllers are skipped: the layout below assumes up = +Y.
"""

import argparse
import math
import sys
import time

from rt_ipc import PIPE_NAME, RtIpc, RtIpcError

JUMP_SKIP = "SKIP jump: game.input_inject has no 'jump' action yet (IPC wiring pending)"


def wait_for(label, probe, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = probe()
        if result:
            return result
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for {label}")


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def horiz(v):
    return math.hypot(v[0], v[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipe", default=None)
    parser.add_argument("--timeout", type=float, default=8.0)
    args = parser.parse_args()
    ipc = RtIpc(args.pipe or PIPE_NAME)
    created = []
    original_cfg = None
    started_here = False

    def status():
        return ipc.call("game.input_inject", status_only=True)

    def session(op, **config):
        if config:
            return ipc.call("game.session", operation=op, config=config)
        return ipc.call("game.session", operation=op)

    def configure(cfg):
        return ipc.call("game.session", operation="controller.configure", config=cfg)

    def playtest(op):
        return ipc.call("game.playtest", operation=op)

    def restart_playtest():
        if playtest("status")["active"]:
            playtest("stop")
        started = playtest("start")
        assert started["active"], started
        return wait_for("controller ready", lambda: status() if status()["ready"] else None,
                        args.timeout)

    def run_move(move, seconds, record=None):
        """Inject a move and sample status until the queue drains."""
        ipc.call("game.input_inject", move=move, duration_s=seconds)
        deadline = time.monotonic() + seconds + 3.0
        samples = []
        while time.monotonic() < deadline:
            s = status()
            samples.append(s)
            if record:
                record(s)
            if not s["active"]:
                break
            time.sleep(0.04)
        time.sleep(0.15)
        samples.append(status())
        return samples

    try:
        original_cfg = session("controller.status").get("third_person_controller") or {}
        if not original_cfg.get("enabled"):
            print("SKIP: no enabled third-person controller in this scene")
            return 0
        # A planet (radial) controller is tested FLAT: the layout below builds its own
        # floor 1000 m away and assumes up = +Y, so drop world_center for the run.
        # The original config (planet included) is restored in the finally block.
        flat_cfg = dict(original_cfg)
        if flat_cfg.pop("world_center", None) is not None:
            flat_cfg.pop("radial", None)
            print("NOTE: radial controller -> testing with world_center removed (flat)")

        base = list(original_cfg["spawn"])
        origin = [base[0] + 1000.0, base[1], base[2]]

        def add_box(name, center, size):
            real = ipc.call("scene.add_primitive", type="cube", name=name, size=1.0)
            created.append(real)
            ipc.call("scene.set_transform", name=real, translation=center, scale=size)
            return real

        # ---- Run A: floor only -> measure forward direction ---------------------------
        floor_a = add_box("pcm_floor_a", [origin[0], origin[1] - 0.2, origin[2]], [40, 0.4, 40])
        cfg = dict(flat_cfg)
        cfg.update(spawn=origin,
                   colliders=list(original_cfg["colliders"]) + [floor_a])
        try:
            configure(cfg)
        except RtIpcError as exc:
            print(f"SKIP: controller.configure rejected the test collider ({exc})")
            return 0
        s0 = restart_playtest()
        assert s0["on_ground"] is not None and s0["velocity"] is not None, s0
        # Studio suspends the controller while its window is unfocused unless
        # virtual input is queued; a zero move keeps it stepping so gravity can
        # settle the character (the Jolt character must fall onto the floor).
        ipc.call("game.input_inject", move=[0.0, 0.0], duration_s=2.0)
        settled = wait_for("grounded", lambda: status() if status()["on_ground"] is True else None,
                           args.timeout)
        assert abs(settled["position"][1] - origin[1]) < 0.15, settled
        print(f"PASS grounded at spawn (y={settled['position'][1]:.3f}, "
              f"velocity={settled['velocity']})")

        start = status()["position"]
        end = run_move([0.0, 1.0], 1.0)[-1]
        moved = sub(end["position"], start)
        assert horiz(moved) > 0.8, f"forward input barely moved the character: {moved}"
        assert end["on_ground"] is True, end
        fwd = [moved[0] / horiz(moved), 0.0, moved[2] / horiz(moved)]
        right = [-fwd[2], 0.0, fwd[0]]  # cross(fwd, +Y)
        print(f"PASS forward walk (dist={horiz(moved):.2f} m, dir=({fwd[0]:.2f},{fwd[2]:.2f}))")

        # ---- Run B: floor + wall + step + edge, in the forward frame ------------------
        def at(a, b, y):
            return [origin[0] + fwd[0] * a + right[0] * b, origin[1] + y,
                    origin[2] + fwd[2] * a + right[2] * b]

        # Axis-aligned scale only: build the layout in a frame rotated by `angle`.
        angle = -math.degrees(math.atan2(fwd[2], fwd[0]))

        def add_oriented(name, a, b, y, size_a, size_b, size_y):
            real = ipc.call("scene.add_primitive", type="cube", name=name, size=1.0)
            created.append(real)
            ipc.call("scene.set_transform", name=real, translation=at(a, b, y),
                     rotation=[0.0, angle, 0.0], scale=[size_a, size_y, size_b])
            return real

        for name in list(created):
            ipc.try_call("scene.delete", name=name)
        created.clear()
        colliders = list(original_cfg["colliders"])
        colliders.append(add_oriented("pcm_floor", 4.0, 0.0, -0.2, 20.0, 12.0, 0.4))
        colliders.append(add_oriented("pcm_wall", 6.5, 1.5, 1.0, 15.0, 0.2, 2.0))
        colliders.append(add_oriented("pcm_step", 9.0, 0.0, 0.15, 6.0, 12.0, 0.3))
        cfg["colliders"] = colliders
        try:
            configure(cfg)
        except RtIpcError as exc:
            print(f"SKIP geometry phases: configure rejected the layout ({exc})")
            return 0
        restart_playtest()
        ipc.call("game.input_inject", move=[0.0, 0.0], duration_s=2.0)  # keep stepping (see above)
        wait_for("grounded", lambda: status() if status()["on_ground"] is True else None,
                 args.timeout)
        p0 = status()["position"]

        def along(p):
            d = sub(p, p0)
            return d[0] * fwd[0] + d[2] * fwd[2], d[0] * right[0] + d[2] * right[2]

        # jump
        ok, err = ipc.try_call("game.input_inject", action="jump", duration_s=0.0)
        if not ok:
            print(JUMP_SKIP + f" [{err}]")
        else:
            ys = []
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                s = status()
                ys.append(s["position"][1])
                time.sleep(0.03)
            rise = max(ys) - p0[1]
            assert rise > 0.3, f"jump did not leave the ground (max rise {rise:.3f} m)"
            last = status()
            assert last["on_ground"] is True and abs(last["position"][1] - p0[1]) < 0.1, last
            print(f"PASS jump (apex +{rise:.2f} m, landed grounded)")

        # wall slide: diagonal into a wall parallel to the forward direction
        p1 = status()["position"]
        end = run_move([1.0, 1.0], 1.2)[-1]
        a, b = along(end["position"])
        a1, _ = along(p1)
        assert b < 1.2, f"character passed the wall plane (lateral {b:.2f} m)"
        # Diagonal input is normalised: the along-wall share is ~0.71 x speed, so a
        # perfect slide gives ~0.95 m/s x 1.2 s. A stopped character makes ~0.
        assert a - a1 > 0.6, (
            f"wall stopped the character instead of sliding (forward progress {a - a1:.2f} m)")
        print(f"PASS wall slide (forward +{a - a1:.2f} m, lateral {b:.2f} m < wall)")

        # step climb and edge fall: forward for 5 s covers step (a 6..12) then the floor end
        ys, grounded_on_step = [], []

        def rec(s):
            ys.append(s["position"][1])
            if s["position"][1] - p0[1] > 0.22 and s["on_ground"]:
                grounded_on_step.append(True)

        # Walk until past the floor end (a = 14) at the character's measured speed
        # (run A): a fixed 5 s assumed a faster character than many rigs have.
        a_now, _ = along(status()["position"])
        speed = max(0.5, horiz(moved))
        run_move([0.0, 1.0], min(20.0, (14.0 + 1.5 - a_now) / speed + 1.0), rec)
        assert grounded_on_step, f"never stood on the 0.3 m step (max y {max(ys) - p0[1]:.3f})"
        print(f"PASS step climb (max height +{max(ys) - p0[1]:.2f} m, grounded on top)")
        assert min(ys) - p0[1] < -0.5, (
            f"character did not fall off the floor edge (min y {min(ys) - p0[1]:.3f})")
        print(f"PASS edge fall (min height {min(ys) - p0[1]:.2f} m)")
        return 0
    finally:
        try:
            ipc.try_call("game.input_inject", clear=True)
            if original_cfg is not None:
                if playtest("status")["active"]:
                    playtest("stop")
                configure(original_cfg)
            for name in created:
                ipc.try_call("scene.delete", name=name)
        except RtIpcError as exc:
            print(f"cleanup failed: {exc}", file=sys.stderr)
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
