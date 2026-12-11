"""Live IPC acceptance of the first-person fire ray and aim-down-sights (F5).

Run on an EMPTY Studio scene. Builds a floor and a 1 m target cube 6 m straight ahead
(-Z, the camera is set explicitly before the controller prepares), configures a
first-person controller with fire {range, cooldown_s, automatic} and aim {fov_deg,
transition_s, look_scale}, and reads game.input_inject status.fire / status.aim:

  1. single shot: shots +1, last.hit, last.object == the real target name, distance ~5.5 m
     (eye to the target's near face), origin.y == eye height
  2. cooldown: two back-to-back fire injections -> the second shot comes only after
     ~cooldown_s (loose, it is timing over IPC)
  3. miss: looking 90 deg sideways then firing -> last.hit false, object ""
  4. automatic: held fire for 1 s at cooldown 0.1 -> 6..14 shots
  5. aim: fov eases to aim.fov_deg (camera.get fov agrees), returns to base_fov_deg on
     release; look_scale halves the yaw a look_delta produces while aimed
  6. steady origin: with head bob + a camera shake running, last.origin.y stays at the
     steady eye and last.direction.y matches the view pitch
  7. rule -> damage: session rule character.hit -> entity.damage $target 25 lowers the
     target's health 100 -> 75 (read back with game.components status)
  8. reload: reload=True is accepted and fires character.reload (observed through a
     rules_v2 rule that sets a blackboard variable; game.trace is a frame trace, not an
     event log, so it is not used)

The most silent failures this guards against:
  * the ray hits but object is "" (the colliders were merged into one Jolt body, so the
    hit has no name and every character.hit rule targets nothing -- no error anywhere)
  * the fire ray starts at the bobbing / shaking camera instead of the steady eye (the
    shot "works", it just lands a few cm off and drifts with the walk cycle)

Restores the previous controller and session config, stops Playtest, deletes primitives.
"""

import argparse
import math
import sys
import time

from rt_ipc import PIPE_NAME, RtIpc, RtIpcError

EYE = 1.65
BASE_FOV = 75.0
AIM_FOV = 40.0
COOLDOWN = 0.3
TARGET_Z = -6.0  # target centre; near face at -5.5, eye at z = 0
EXPECTED_DIST = 5.5


def wait_for(label, probe, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = probe()
        if result:
            return result
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {label}")


def angle_diff(a_deg, b_deg):
    return (a_deg - b_deg + 180.0) % 360.0 - 180.0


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

    def grounded():
        return wait_for("grounded", lambda: (lambda t: t if t["on_ground"] is True
                                             else None)(status()), args.timeout)

    def shots():
        return status()["fire"]["shots"]

    def wait_shots(target, timeout=2.0):
        """Return the monotonic time when shots >= target, or None on timeout."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if shots() >= target:
                return time.monotonic()
            time.sleep(0.01)
        return None

    # In a background Studio window the Playtest controller only ticks while the virtual
    # input queue holds a command (GameRuntime: blocked && !hasVirtualInput -> suspended).
    # So every action (a) replaces the queue -- otherwise it waits behind keep_stepping's
    # 4 s hold -- and (b) is followed by a neutral hold so cooldown, pending shots and the
    # aim FOV ease keep advancing after the action itself is consumed.
    def act(hold=1.0, **cmd):
        ipc.call("game.input_inject", replace=True, **cmd)
        keep_stepping(hold)

    def fire_once():
        n = shots()
        act(fire=True, duration_s=0.0)
        return wait_shots(n + 1) is not None

    def yaw_of(s):
        return s["yaw_deg"] if "yaw_deg" in s else s["yaw"]

    def pitch_of(s):
        return s["pitch_deg"] if "pitch_deg" in s else s["pitch"]

    def sweep_cooldown(seconds):
        time.sleep(seconds)

    try:
        original_cfg = ipc.call("game.session", operation="controller.status").get(
            "character_controller") or {}
        ok, session_status = ipc.try_call("game.session", operation="status")
        if ok and isinstance(session_status, dict):
            original_session = session_status.get("config")

        floor = ipc.call("scene.add_primitive", type="cube", name="fa_floor", size=1.0)
        created.append(floor)
        ipc.call("scene.set_transform", name=floor, translation=[0.0, -0.2, 0.0],
                 scale=[60.0, 0.4, 60.0])
        target = ipc.call("scene.add_primitive", type="cube", name="fa_target", size=1.0)
        created.append(target)
        ipc.call("scene.set_transform", name=target, translation=[0.0, EYE, TARGET_Z],
                 scale=[1.0, 1.0, 1.0])
        # Explicit camera: the controller derives its initial forward from lookat-lookfrom,
        # so the view direction is exactly -Z.
        ipc.call("camera.set_position", position=[0.0, EYE, 0.0])
        ipc.call("camera.set_target", target=[0.0, EYE, -10.0])

        base = {
            "enabled": True, "view": "first_person", "character": "",
            "first_person": {"eye_height": EYE, "fov_deg": BASE_FOV, "body": "hidden"},
            "move_speed": 2.5, "colliders": [floor, target], "spawn": [0.0, 0.0, 0.0],
            "fire": {"range": 50.0, "cooldown_s": COOLDOWN, "automatic": False},
            "aim": {"fov_deg": AIM_FOV, "transition_s": 0.1, "look_scale": 0.5},
        }
        ipc.call("game.camera_shake", operation="clear")

        # ---- 1: single shot -----------------------------------------------------------
        configure(base)
        restart_playtest()
        keep_stepping(4.0)
        grounded()
        s = status()
        check(s["fire"]["enabled"] is True, "fire enabled in status")
        check(s["fire"]["last"] is None or isinstance(s["fire"]["last"], dict),
              "last shot is null or an object before the first shot")
        check(fire_once(), "single shot: shots incremented")
        last = status()["fire"]["last"] or {}
        check(last.get("hit") is True, f"single shot hit the target ({last})")
        check(last.get("object") == target,
              f"hit object name {last.get('object')!r} == {target!r}")
        check(abs(last.get("distance", 0.0) - EXPECTED_DIST) < 0.15,
              f"hit distance {last.get('distance')} ~ {EXPECTED_DIST} m")
        origin = last.get("origin") or [0.0, 0.0, 0.0]
        check(abs(origin[1] - EYE) < 0.02, f"origin y {origin[1]:.3f} == eye {EYE}")

        # ---- 2: cooldown --------------------------------------------------------------
        sweep_cooldown(COOLDOWN + 0.3)
        base_n = shots()
        ipc.call("game.input_inject", fire=True, duration_s=0.0, replace=True)
        ipc.call("game.input_inject", fire=True, duration_s=0.0)
        keep_stepping(2.0)
        t2 = wait_shots(base_n + 1)
        t3 = wait_shots(base_n + 2, timeout=2.0)
        if t2 is None or t3 is None:
            check(False, f"cooldown: both shots must fire (t2={t2}, t3={t3})")
        else:
            gap = t3 - t2
            check(gap > 0.5 * COOLDOWN,
                  f"cooldown: second shot {gap:.2f} s after the first (cooldown {COOLDOWN})")

        # ---- 3: miss ------------------------------------------------------------------
        sweep_cooldown(COOLDOWN + 0.3)
        act(look_delta=[math.pi / 2.0, 0.0], duration_s=0.0)
        time.sleep(COOLDOWN + 0.1)
        check(fire_once(), "miss: shot fired")
        last = status()["fire"]["last"] or {}
        check(last.get("hit") is False and last.get("object", "") == "",
              f"looking sideways misses: hit={last.get('hit')} object={last.get('object')!r}")
        ipc.call("game.input_inject", look_delta=[-math.pi / 2.0, 0.0], duration_s=0.0,
                 replace=True)
        time.sleep(0.3)

        # ---- 4: automatic -------------------------------------------------------------
        configure(dict(base, fire={"range": 50.0, "cooldown_s": 0.1, "automatic": True}))
        restart_playtest()
        keep_stepping(4.0)
        grounded()
        n0 = shots()
        ipc.call("game.input_inject", fire=True, duration_s=1.0, replace=True)
        time.sleep(1.5)
        delta = shots() - n0
        check(6 <= delta <= 14, f"automatic fire: {delta} shots in a 1 s hold at cooldown 0.1")

        # ---- 5: aim -------------------------------------------------------------------
        configure(base)
        restart_playtest()
        keep_stepping(4.0)
        grounded()
        yaw0 = yaw_of(status())
        ipc.call("game.input_inject", look_delta=[0.2, 0.0], duration_s=0.0, replace=True)
        time.sleep(0.4)
        unaimed = angle_diff(yaw_of(status()), yaw0)
        ipc.call("game.input_inject", look_delta=[-0.2, 0.0], duration_s=0.0, replace=True)
        time.sleep(0.4)

        ipc.call("game.input_inject", aim=True, duration_s=1.2)
        time.sleep(0.5)
        s = status()
        check(s["aim"]["held"] is True, "aim held while the hold runs")
        check(abs(s["aim"]["fov_deg"] - AIM_FOV) < 1.0,
              f"aim fov {s['aim']['fov_deg']:.2f} -> {AIM_FOV}")
        cam = ipc.call("camera.get")
        if "fov" in cam:
            check(abs(cam["fov"] - AIM_FOV) < 1.0, f"camera.get fov {cam['fov']:.2f} ~ {AIM_FOV}")
        yaw1 = yaw_of(s)
        # The look rides in an aim-held command (replacing the remaining hold), then aim
        # stays held a little longer and a neutral hold lets the FOV ease back.
        ipc.call("game.input_inject", aim=True, look_delta=[0.2, 0.0], duration_s=0.2,
                 replace=True)
        ipc.call("game.input_inject", aim=True, duration_s=0.3)
        keep_stepping(1.5)
        time.sleep(0.6)
        aimed = angle_diff(yaw_of(status()), yaw1)
        ratio = aimed / unaimed if abs(unaimed) > 1e-6 else 0.0
        check(abs(ratio - 0.5) < 0.075,
              f"look_scale: aimed yaw {aimed:.2f} deg vs unaimed {unaimed:.2f} (ratio {ratio:.2f})")
        time.sleep(0.8)
        s = status()
        check(s["aim"]["held"] is False and abs(s["aim"]["fov_deg"] - BASE_FOV) < 1.0
              and abs(s["aim"]["base_fov_deg"] - BASE_FOV) < 1.0,
              f"released: fov {s['aim']['fov_deg']:.2f} back to base {s['aim']['base_fov_deg']:.2f}")
        cam = ipc.call("camera.get")
        if "fov" in cam:
            check(abs(cam["fov"] - BASE_FOV) < 1.0, f"camera.get fov {cam['fov']:.2f} ~ {BASE_FOV}")

        # ---- 6: steady origin ---------------------------------------------------------
        bob = dict(base["first_person"], head_bob={"amplitude": 0.05, "sway": 0.03,
                                                   "cycle_length": 1.5})
        configure(dict(base, first_person=bob))
        restart_playtest()
        keep_stepping(4.0)
        grounded()
        ipc.call("game.camera_shake", operation="trigger",
                 config={"amplitude_m": 0.05, "angle_deg": 2.0, "duration_s": 1.0})
        ipc.call("game.input_inject", move=[0.0, 1.0], duration_s=0.5, replace=True)
        time.sleep(0.35)
        n = shots()
        # Fire while still walking: queued behind the move would shoot after it ends.
        ipc.call("game.input_inject", move=[0.0, 1.0], fire=True, duration_s=0.3,
                 replace=True)
        wait_shots(n + 1)
        s = status()
        last = s["fire"]["last"] or {}
        origin = last.get("origin") or [0.0, 0.0, 0.0]
        d = last.get("direction") or [0.0, 0.0, 0.0]
        check(abs(origin[1] - (s["position"][1] + EYE)) < 0.02,
              f"bobbing camera, steady origin y {origin[1]:.3f} == feet {s['position'][1]:.3f} + {EYE}")
        pitch_rad = math.radians(pitch_of(s))
        check(abs(d[1] - math.sin(pitch_rad)) < 0.02,
              f"direction.y {d[1]:.3f} == sin(pitch) {math.sin(pitch_rad):.3f}")
        ipc.call("game.camera_shake", operation="clear")

        # ---- 7: rule -> damage --------------------------------------------------------
        rule = {"id": "fa-hit", "event": "character.hit",
                "action": {"type": "entity.damage", "entity": "$target", "amount": 25.0}}
        ok, err = ipc.try_call("game.session", operation="configure", config={"rules": [rule]})
        check(ok, f"character.hit -> entity.damage rule accepted ({err if not ok else 'ok'})")
        if ok:
            ipc.try_call("game.session", operation="start")
            configure(base)
            restart_playtest()
            keep_stepping(4.0)
            grounded()
            ipc.call("game.components", operation="set", config={
                "entity": target, "components": {"health": {"current": 100.0, "max": 100.0}}})
            sweep_cooldown(COOLDOWN + 0.2)
            check(fire_once(), "damage: shot fired")
            time.sleep(0.4)
            ent = ipc.call("game.components", operation="status",
                           config={"entity": target})["entities"].get(target, {})
            hp = (ent.get("health") or {}).get("current")
            check(hp is not None and abs(hp - 75.0) < 0.01,
                  f"character.hit rule damaged the target: health {hp} (expected 75)")

        # ---- 8: reload ----------------------------------------------------------------
        ipc.try_call("game.blackboard", operation="clear", config={"scope": "scene"})
        ipc.call("game.rules_v2", operation="configure", config={"rules": [{
            "id": "fa-reload", "when": {"type": "event", "event": "character.reload"},
            "actions": [{"type": "var.set", "scope": "scene", "name": "fa_reloaded",
                         "value": True}]}]})
        ok, err = ipc.try_call("game.input_inject", reload=True)
        check(ok, f"reload accepted ({err if not ok else 'ok'})")
        got = False
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not got:
            time.sleep(0.05)
            res = ipc.call("game.blackboard", operation="get",
                           config={"scope": "scene", "name": "fa_reloaded"})
            got = bool(res.get("exists")) and res.get("value") is True
        check(got, "character.reload event reached a rules_v2 rule")

        print("ALL PASS" if not failures else f"{len(failures)} FAIL")
        return 0 if not failures else 1
    finally:
        try:
            ipc.try_call("game.input_inject", clear=True)
            ipc.try_call("game.camera_shake", operation="clear")
            ipc.try_call("game.rules_v2", operation="clear", config={})
            ipc.try_call("game.blackboard", operation="clear", config={"scope": "scene"})
            if playtest("status")["active"]:
                playtest("stop")
            ipc.try_call("game.components", operation="remove", config={"entity": "fa_target"})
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
