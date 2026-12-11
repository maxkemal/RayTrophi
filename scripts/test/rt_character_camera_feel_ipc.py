"""Live IPC acceptance of first-person camera feel (F4): head bob, landing dip, camera shake.

Run on an EMPTY Studio scene. Builds a floor, configures a first-person controller
(no character) and checks, reading game.input_inject status.camera_effects:

  1. effects off: camera_effects.active is false and the camera sits exactly on the
     steady eye (the F1 pose is untouched)
  2. head bob: walking moves the eye offset up AND down (|y| > 0.6 amplitude) and sideways;
     the steady eye (the interaction ray origin) stays at feet + eye_height; standing still
     fades the bob out
  3. landing dip: a 2 m drop dips the eye (offset y < -0.1 m) and it comes back to 0
  4. game.camera_shake: bad fields rejected, trigger runs and decays to inactive
  5. rule action camera.shake on character.landed: out-of-range rule rejected; a valid
     rule fires on landing (triggered_total increments)

Restores the previous controller and session config, stops Playtest, deletes primitives.
"""

import argparse
import math
import sys
import time

from rt_ipc import PIPE_NAME, RtIpc, RtIpcError

EYE = 1.65
BOB_AMP = 0.05
BOB_SWAY = 0.03
DROP = 2.0


def wait_for(label, probe, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = probe()
        if result:
            return result
        time.sleep(0.04)
    raise AssertionError(f"Timed out waiting for {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipe", default=None)
    parser.add_argument("--timeout", type=float, default=8.0)
    args = parser.parse_args()
    ipc = RtIpc(args.pipe or PIPE_NAME)
    created = []
    original_cfg = None
    original_session = None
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
        assert playtest("start")["active"]
        return wait_for("controller ready", lambda: status() if status()["ready"] else None,
                        args.timeout)

    def keep_stepping(seconds, replace=False):
        ipc.call("game.input_inject", move=[0.0, 0.0], duration_s=seconds, replace=replace)

    def sample(seconds, period=0.03):
        out = []
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            out.append(status())
            time.sleep(period)
        return out

    def grounded():
        # Spawned on the floor: no fall, so no landing record -- on_ground is enough.
        return wait_for("grounded", lambda: (lambda t: t if t["on_ground"] is True
                                             else None)(status()),
                        args.timeout)

    try:
        original_cfg = ipc.call("game.session", operation="controller.status").get(
            "character_controller") or {}
        ok, session_status = ipc.try_call("game.session", operation="status")
        if ok and isinstance(session_status, dict):
            original_session = session_status.get("config")
        floor = ipc.call("scene.add_primitive", type="cube", name="fel_floor", size=1.0)
        created.append(floor)
        ipc.call("scene.set_transform", name=floor, translation=[0.0, -0.2, 0.0],
                 scale=[60.0, 0.4, 60.0])
        base = {
            "enabled": True, "view": "first_person", "character": "",
            "first_person": {"eye_height": EYE, "fov_deg": 75.0, "body": "hidden"},
            "move_speed": 2.5, "colliders": [floor], "spawn": [0.0, 0.0, 0.0],
        }
        ipc.call("game.camera_shake", operation="clear")

        # ---- 1: effects off -----------------------------------------------------------
        configure(base)
        restart_playtest()
        keep_stepping(4.0)
        grounded()
        ipc.call("game.input_inject", move=[0.0, 1.0], duration_s=1.0, replace=True)
        walk = sample(0.8)
        check(all(not s["camera_effects"]["active"] for s in walk),
              "effects off: camera_effects.active stays false while walking")
        keep_stepping(2.0, replace=True)
        time.sleep(0.6)
        s, cam = status(), ipc.call("camera.get")
        d = [a - b for a, b in zip(cam["position"], s["camera_effects"]["steady_eye"])]
        check(max(abs(x) for x in d) < 1e-4,
              f"effects off: camera == steady eye (max diff {max(abs(x) for x in d):.2e})")

        # ---- 2: head bob --------------------------------------------------------------
        bob_cfg = dict(base, first_person=dict(base["first_person"], head_bob={
            "amplitude": BOB_AMP, "sway": BOB_SWAY, "cycle_length": 1.5}))
        configure(bob_cfg)
        restart_playtest()
        keep_stepping(4.0)
        grounded()
        ipc.call("game.input_inject", move=[0.0, 1.0], duration_s=3.0, replace=True)
        walk = sample(2.6)
        moving = [s for s in walk if s["camera_effects"]["active"]]
        ys = [s["camera_effects"]["offset"][1] for s in moving]
        lateral = [math.hypot(s["camera_effects"]["offset"][0], s["camera_effects"]["offset"][2])
                   for s in moving]
        check(len(moving) > 10, f"bob active in {len(moving)}/{len(walk)} walking samples")
        if ys:
            check(max(ys) > 0.6 * BOB_AMP and min(ys) < -0.6 * BOB_AMP,
                  f"bob vertical range {min(ys):+.3f}..{max(ys):+.3f} m (amp {BOB_AMP})")
            check(max(lateral) > 0.5 * BOB_SWAY, f"bob sway peak {max(lateral):.3f} m")
        steady = [abs(s["camera_effects"]["steady_eye"][1] - s["position"][1] - EYE) for s in walk]
        check(max(steady) < 0.03,
              f"steady eye (interaction ray) stays at eye height (max dev {max(steady):.3f} m)")
        keep_stepping(3.0, replace=True)
        time.sleep(1.5)
        s = status()
        check(not s["camera_effects"]["active"] and s["camera_effects"]["bob_weight"] < 1e-3,
              f"standing still fades the bob out (weight {s['camera_effects']['bob_weight']:.4f})")

        # ---- 3: landing dip -----------------------------------------------------------
        dip_cfg = dict(base, spawn=[0.0, DROP, 0.0], first_person=dict(base["first_person"],
                       land_dip={"per_speed": 0.04, "max": 0.25, "recover_s": 0.35}))
        configure(dip_cfg)
        restart_playtest()
        keep_stepping(4.0)
        fall = sample(2.0, period=0.015)
        ys = [s["camera_effects"]["offset"][1] for s in fall]
        ran = any(s["camera_effects"]["land_dip_running"] for s in fall)
        check(ran and min(ys) < -0.1,
              f"landing dip ran={ran}, deepest {min(ys):+.3f} m (expected ~-0.25)")
        time.sleep(0.5)
        s = status()
        check(not s["camera_effects"]["active"],
              f"dip recovered (offset {s['camera_effects']['offset']})")

        # ---- 4: game.camera_shake ------------------------------------------------------
        configure(base)
        restart_playtest()
        keep_stepping(6.0)
        grounded()
        ok, err = ipc.try_call("game.camera_shake", operation="trigger", config={"bogus": 1})
        check(not ok, f"unknown shake field rejected ({err})")
        ok, err = ipc.try_call("game.camera_shake", operation="trigger",
                               config={"frequency_hz": 0})
        check(not ok, f"frequency 0 rejected ({err})")
        before = ipc.call("game.camera_shake")["triggered_total"]
        ipc.call("game.camera_shake", operation="trigger",
                 config={"amplitude_m": 0.05, "angle_deg": 2.0, "duration_s": 0.6})
        shaking = sample(0.4)
        peak = max((abs(s["camera_effects"]["offset"][0]) + abs(s["camera_effects"]["offset"][1])
                    for s in shaking), default=0.0)
        check(any(s["camera_effects"]["active"] for s in shaking) and peak > 0.005,
              f"shake moves the eye (peak |offset| {peak:.3f} m)")
        time.sleep(0.6)
        st = ipc.call("game.camera_shake")
        check(st["triggered_total"] == before + 1 and not st["active"] and not st["running"],
              f"shake decayed: triggered {before}->{st['triggered_total']}, active={st['active']}")

        # ---- 5: camera.shake rule action ----------------------------------------------
        bad = {"id": "feel-bad", "event": "character.landed",
               "action": {"type": "camera.shake", "angle_deg": 99}}
        ok, err = ipc.try_call("game.session", operation="configure", config={"rules": [bad]})
        check(not ok and "camera_shake" in str(err), f"out-of-range rule rejected ({err})")
        rule = {"id": "feel-land", "event": "character.landed",
                "action": {"type": "camera.shake", "amplitude_m": 0.03, "value_scale": 0.2}}
        ok, err = ipc.try_call("game.session", operation="configure", config={"rules": [rule]})
        check(ok, f"camera.shake rule accepted ({err if not ok else 'ok'})")
        if ok:
            ipc.try_call("game.session", operation="start")
            before = ipc.call("game.camera_shake")["triggered_total"]
            configure(dict(base, spawn=[0.0, DROP, 0.0]))
            restart_playtest()
            keep_stepping(4.0)
            grounded()
            time.sleep(0.3)
            after = ipc.call("game.camera_shake")["triggered_total"]
            check(after > before, f"landing fired the rule: triggered {before}->{after}")

        print("ALL PASS" if not failures else f"{len(failures)} FAIL")
        return 0 if not failures else 1
    finally:
        try:
            ipc.try_call("game.input_inject", clear=True)
            ipc.try_call("game.camera_shake", operation="clear")
            if playtest("status")["active"]:
                playtest("stop")
            ipc.try_call("game.session", operation="stop")
            ipc.try_call("game.session", operation="configure",
                         config=original_session if isinstance(original_session, dict)
                         else {"rules": []})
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
