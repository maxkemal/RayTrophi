"""Live IPC acceptance of the first-person character controller (F1+F2).

Run on an EMPTY Studio scene (no character needed: first-person makes it optional).
The script builds its own floor + a 1.2 m crouch tunnel, configures a first-person
controller, and checks:

  1. eye camera: camera.get position == status.eye == feet + eye_height (1.65)
  2. fov: camera fov == first_person.fov_deg
  3. look: look_delta pitch/yaw -> camera forward matches pitch_deg within 0.1 deg
  4. fall: spawned 2 m up, last_landing_speed ~= sqrt(2 g h)
  5. jump action leaves the ground and lands grounded
  6. crouch: capsule shrinks, standing up inside the tunnel is refused
     (crouch_blocked) and succeeds once out of it

It deletes the primitives, stops Playtest and restores the previous controller config on
exit. Third-person regression (ground_accel 0 == legacy) is rt_player_character_movement_ipc.py.
"""

import argparse
import math
import sys
import time

from rt_ipc import PIPE_NAME, RtIpc, RtIpcError

EYE = 1.65
FOV = 75.0
DROP = 2.0
CAPSULE_H = 1.8
CROUCH_H = 1.0
TUNNEL_CEIL = 1.2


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


def norm(v):
    return math.sqrt(sum(x * x for x in v))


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
    failures = []

    def check(ok, msg):
        print(("PASS " if ok else "FAIL ") + msg)
        if not ok:
            failures.append(msg)

    def status():
        return ipc.call("game.input_inject", status_only=True)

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

    def keep_stepping(seconds):
        # Studio suspends the controller while unfocused unless virtual input is queued.
        ipc.call("game.input_inject", move=[0.0, 0.0], duration_s=seconds)

    def run_move(move, seconds, crouch=False, record=None):
        ipc.call("game.input_inject", move=move, crouch=crouch, duration_s=seconds)
        deadline = time.monotonic() + seconds + 3.0
        while time.monotonic() < deadline:
            s = status()
            if record:
                record(s)
            if not s["active"]:
                break
            time.sleep(0.04)
        time.sleep(0.15)
        return status()

    def add_box(name, center, size, rotation=None):
        real = ipc.call("scene.add_primitive", type="cube", name=name, size=1.0)
        created.append(real)
        kwargs = dict(name=real, translation=center, scale=size)
        if rotation is not None:
            kwargs["rotation"] = rotation
        ipc.call("scene.set_transform", **kwargs)
        return real

    try:
        original_cfg = ipc.call("game.session", operation="controller.status").get(
            "character_controller") or {}
        origin = [0.0, 0.0, 0.0]
        floor = add_box("fpc_floor", [0.0, -0.2, 0.0], [40.0, 0.4, 40.0])
        base_cfg = {
            "enabled": True, "view": "first_person", "character": "",
            "capsule_height": CAPSULE_H, "crouch_height": CROUCH_H,
            "first_person": {"eye_height": EYE, "crouch_eye_height": 0.95,
                             "fov_deg": FOV, "body": "hidden"},
            "jump_speed": 5.0, "gravity": 9.81,
            "coyote_time_s": 0.1, "jump_buffer_s": 0.1,
            "colliders": [floor],
        }

        # ---- 1-4: spawn 2 m up -> fall, eye, fov, look ---------------------------------
        cfg = dict(base_cfg, spawn=[origin[0], origin[1] + DROP, origin[2]])
        configure(cfg)
        restart_playtest()
        keep_stepping(3.0)
        # Grounded velocity keeps one gravity step (-g*dt ~ -0.16 m/s): wait for the landing
        # record instead of a near-zero vertical speed.
        s = wait_for("landed", lambda: (lambda t: t if t["on_ground"] is True
                                        and t["last_landing_speed"] > 0.0 else None)(status()),
                     args.timeout)
        g, h = 9.81, DROP
        expected = math.sqrt(2.0 * g * h)
        landing = s["last_landing_speed"]
        check(abs(landing - expected) < 0.1 * expected,
              f"landing speed {landing:.2f} m/s ~ sqrt(2gh)={expected:.2f}")
        check(s["view"] == "first_person" and s["has_character"] is False,
              f"view={s['view']} has_character={s['has_character']}")
        check(s["eye"] is not None and abs(s["eye"][1] - s["position"][1] - EYE) < 0.02,
              f"eye height {(s['eye'][1] - s['position'][1]) if s['eye'] else None} == {EYE}")

        cam = ipc.call("camera.get")
        check(norm(sub(cam["position"], s["eye"])) < 0.05,
              f"camera.position {cam['position']} == status.eye {s['eye']}")
        check(abs(cam["fov"] - FOV) < 0.5, f"camera fov {cam['fov']:.2f} == {FOV}")

        pitch0 = s["pitch_deg"]
        # replace=True: the 3 s settle move is still queued; a look appended behind it would
        # not have been consumed yet when the pitch is read.
        ipc.call("game.input_inject", look_delta=[0.2, -0.3], duration_s=0.0, replace=True)
        keep_stepping(0.5)
        time.sleep(0.3)
        s = status()
        cam = ipc.call("camera.get")
        fwd = sub(cam["target"], cam["position"])
        cam_pitch = math.degrees(math.asin(max(-1.0, min(1.0, fwd[1] / norm(fwd)))))
        check(abs((s["pitch_deg"] - pitch0) - math.degrees(0.3)) < 0.5,
              f"pitch moved {s['pitch_deg'] - pitch0:.2f} deg for look dy=-0.3 rad")
        check(abs(cam_pitch - s["pitch_deg"]) < 0.1,
              f"camera pitch {cam_pitch:.3f} == status pitch {s['pitch_deg']:.3f} (0.1 deg)")
        ipc.call("game.input_inject", look_delta=[0.0, s["pitch_deg"] * math.pi / 180.0],
                 duration_s=0.0, replace=True)  # level the view again for the walk phases

        # ---- 5: jump ----------------------------------------------------------------------
        keep_stepping(3.0)
        p0 = wait_for("grounded", lambda: status() if status()["on_ground"] else None)["position"]
        ipc.call("game.input_inject", action="jump", duration_s=0.0)
        ys = []
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            ys.append(status()["position"][1])
            time.sleep(0.03)
        last = status()
        rise = max(ys) - p0[1]
        check(rise > 0.5 and last["on_ground"] is True,
              f"jump apex +{rise:.2f} m (v=5 -> ~1.27), landed grounded={last['on_ground']}")

        # ---- 6: crouch tunnel ---------------------------------------------------------------
        start = status()["position"]
        end = run_move([0.0, 1.0], 0.8)
        moved = sub(end["position"], start)
        if horiz(moved) < 0.3:
            check(False, f"forward input barely moved the player: {moved}")
            return 1
        f = [moved[0] / horiz(moved), 0.0, moved[2] / horiz(moved)]
        here = end["position"]
        angle = -math.degrees(math.atan2(f[2], f[0]))
        # Ceiling slab 3..9 m ahead, bottom at TUNNEL_CEIL above the floor.
        center_a = 6.0
        tunnel = add_box("fpc_tunnel",
                         [here[0] + f[0] * center_a, TUNNEL_CEIL + 0.25, here[2] + f[2] * center_a],
                         [6.0, 0.5, 6.0], rotation=[0.0, angle, 0.0])
        configure(dict(base_cfg, spawn=here, colliders=[floor, tunnel]))
        restart_playtest()
        keep_stepping(2.0)
        wait_for("grounded", lambda: status() if status()["on_ground"] else None)
        s = run_move([0.0, 0.0], 0.4, crouch=True)
        check(s["crouched"] is True and abs(s["capsule_height"] - CROUCH_H) < 1e-3,
              f"crouch: crouched={s['crouched']} capsule={s['capsule_height']}")
        # Walk crouched to the tunnel middle (~6 m) at crouch_speed (default 1.3 m/s).
        s = run_move([0.0, 1.0], 6.0 / 1.3 + 0.5, crouch=True)
        inside = sub(s["position"], here)
        dist = inside[0] * f[0] + inside[2] * f[2]
        s = run_move([0.0, 0.0], 0.5, crouch=False)
        check(3.2 < dist < 8.8 and s["crouched"] is True and s["crouch_blocked"] is True,
              f"inside tunnel (a={dist:.2f} m): stand refused crouched={s['crouched']} "
              f"blocked={s['crouch_blocked']}")
        s = run_move([0.0, 1.0], 6.0 / 1.3 + 1.0, crouch=False)
        out = sub(s["position"], here)
        dist = out[0] * f[0] + out[2] * f[2]
        check(dist > 9.3 and s["crouched"] is False and s["crouch_blocked"] is False,
              f"out of tunnel (a={dist:.2f} m): stood up crouched={s['crouched']}")

        print("ALL PASS" if not failures else f"{len(failures)} FAIL")
        return 0 if not failures else 1
    finally:
        try:
            ipc.try_call("game.input_inject", clear=True)
            if playtest("status")["active"]:
                playtest("stop")
            if original_cfg is not None:
                ipc.try_call("game.session", operation="controller.configure",
                             config=original_cfg)
            for name in created:
                ipc.try_call("scene.delete", name=name)
        except RtIpcError as exc:
            print(f"cleanup failed: {exc}", file=sys.stderr)
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
