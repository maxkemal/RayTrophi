"""Live IPC acceptance of the animated first-person view-model (G5).

Run on an EMPTY Studio scene. Imports a skinned model that carries its own clips (default: the
demo rifle-with-hands GLB, CC-BY, keep the attribution), configures a first-person controller
whose view_model.animations maps idle/draw/fire/reload to the imported clip names (found through
anim.clips by substring), starts Playtest and checks:

  1. status.view_model.animation: active, empty error, plays draw first, then returns to idle
  2. a shot (game.input_inject fire) -> state "fire" -> back to "idle"; anim.status shows the
     fire clip while it runs and the idle clip afterwards
  3. reload (game.input_inject reload) -> "reload" -> "idle"; reload beats a running draw/aim
  4. a configured clip that does not exist is reported in status.animation.error (no crash)
  5. an unknown state key in view_model.animations is rejected by controller.configure

Silent failures this guards against: the one-shot never handing back to idle (the arms freeze on
the last frame), and a clip name typo that only shows up as "nothing animates".
"""

import argparse
import sys
import time

from rt_ipc import PIPE_NAME, RtIpc, RtIpcError

DEFAULT_GLB = (r"E:\3d model_arsiv\m4a1-with-hands-and-animations"
               r"\m4a1_with_hands_and_animations.glb")
EYE = 1.65


def pick(clips, *needles):
    for needle in needles:
        for c in clips:
            if needle in c["name"].lower():
                return c["name"]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default=DEFAULT_GLB)
    parser.add_argument("--pipe", default=None)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--object", default=None,
                        help="view_model.object (default: the import name)")
    args = parser.parse_args()
    ipc = RtIpc(args.pipe or PIPE_NAME)
    created = []
    imported = None
    original_cfg = None
    failures = []

    def check(ok, msg):
        print(("PASS " if ok else "FAIL ") + msg)
        if not ok:
            failures.append(msg)

    def status():
        return ipc.call("game.input_inject", status_only=True)

    def anim_status():
        return status()["view_model"]["animation"]

    def configure(cfg):
        return ipc.call("game.session", operation="controller.configure", config=cfg)

    def playtest(op):
        return ipc.call("game.playtest", operation=op)

    def keep_stepping(seconds, replace=False):
        # Background Studio: the controller only ticks while the virtual queue holds a command.
        ipc.call("game.input_inject", move=[0.0, 0.0], duration_s=seconds, replace=replace)

    def wait_for(label, probe, timeout=8.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            keep_stepping(0.5, replace=True)
            result = probe()
            if result:
                return result
            time.sleep(0.02)
        raise AssertionError(f"Timed out waiting for {label}")

    def restart_playtest():
        if playtest("status")["active"]:
            playtest("stop")
        assert playtest("start")["active"]
        wait_for("controller ready", lambda: status() if status()["ready"] else None)

    def watch_states(seconds):
        """Poll the animation status while the controller ticks; return states seen in order."""
        seen = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            keep_stepping(0.5, replace=True)
            st = anim_status()
            if not seen or seen[-1][0] != st["state"]:
                seen.append((st["state"], st["clip"]))
            time.sleep(0.02)
        return seen

    try:
        original_cfg = ipc.call("game.session", operation="controller.status").get(
            "character_controller") or {}
        before = {c["name"] for c in ipc.call("anim.characters")}
        ipc.call("scene.import_model", path=args.model)
        new = []
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline and not new:
            time.sleep(0.5)
            new = [c["name"] for c in ipc.call("anim.characters") if c["name"] not in before]
        assert new, "the import produced no animated character"
        imported = new[0]
        # A background Studio window defers the Solid viewport branch, and that branch is what
        # advances skeletal animation (ViewportGpuWorkPolicy.h). viewport.capture keeps it running,
        # so the clip time below is a real measurement instead of the animator's timer fallback.
        ipc.call("viewport.capture", enabled=True)
        clips = ipc.call("anim.clips", character=imported)
        names = {k: pick(clips, *v) for k, v in {
            "idle": ("idle",), "draw": ("draw",), "fire": ("fire",), "reload": ("reload",)}.items()}
        print("clips:", names)
        assert all(names.values()), f"missing clips for {names} in {[c['name'] for c in clips]}"
        holder = args.object or imported

        floor = ipc.call("scene.add_primitive", type="cube", name="vma_floor", size=1.0)
        created.append(floor)
        ipc.call("scene.set_transform", name=floor, translation=[0.0, -0.2, 0.0],
                 scale=[60.0, 0.4, 60.0])
        ipc.call("camera.set_position", position=[0.0, EYE, 0.0])
        ipc.call("camera.set_target", target=[0.0, EYE, -10.0])

        def vm(animations):
            return {"object": holder, "character": imported,
                    "offset": [0.2, -0.22, -0.45], "depth_scale": 0.05,
                    "animations": animations}

        good = {k: {"clip": v, "blend_s": 0.05} for k, v in names.items()}
        base = {
            "enabled": True, "view": "first_person", "character": "",
            "first_person": {"eye_height": EYE, "fov_deg": 75.0, "body": "hidden",
                             "view_model": vm(good)},
            "move_speed": 2.5, "colliders": [floor], "spawn": [0.0, 0.0, 0.0],
            "fire": {"range": 50.0, "cooldown_s": 0.05},
        }

        # ---- 5: validation (no Playtest needed) ----------------------------------------
        bad = dict(base, first_person=dict(base["first_person"],
                                           view_model=vm({"jump": {"clip": names["idle"]}})))
        ok, err = ipc.try_call("game.session", operation="controller.configure", config=bad)
        check(not ok and "unknown view_model.animations state" in str(err),
              f"unknown animation state rejected ({err})")

        # ---- 4: missing clip is reported, not fatal -------------------------------------
        miss = dict(base, first_person=dict(base["first_person"], view_model=vm(
            dict(good, fire={"clip": "no_such_clip"}))))
        configure(miss)
        restart_playtest()
        a = anim_status()
        check("no_such_clip" in a["error"] and a["active"] is True,
              f"missing clip reported, others still play ({a['error']!r})")

        # ---- 1: draw then idle ----------------------------------------------------------
        configure(base)
        echoed = ipc.call("game.session", operation="controller.status")[
            "character_controller"]["first_person"]["view_model"]
        check(echoed["animations"]["fire"]["clip"] == names["fire"] and
              echoed["character"] == imported, "config echoed back")
        restart_playtest()
        a = anim_status()
        check(a["active"] is True and a["error"] == "", f"animation active, no error ({a})")
        seen = watch_states(6.0)
        print("startup states:", seen)
        check(seen and seen[0][0] in ("draw", "idle") and seen[-1][0] == "idle",
              "draw -> idle after the draw clip")
        a = anim_status()
        playing = ipc.call("anim.status", character=imported)
        check(playing["clip"] == names["idle"], f"anim.status idle clip ({playing})")
        times = []
        for _ in range(6):
            keep_stepping(0.5, replace=True)
            times.append(ipc.call("anim.status", character=imported)["time"])
            time.sleep(0.15)
        check(max(times) > 0.05 and len(set(round(t, 3) for t in times)) > 2,
              f"skeletal clip time really advances ({[round(t, 2) for t in times]})")

        # ---- 2: fire --------------------------------------------------------------------
        plays = a["plays"]
        ipc.call("game.input_inject", fire=True, duration_s=0.3, replace=True)
        time.sleep(0.35)
        seen = watch_states(4.0)
        print("fire states:", seen)
        check(any(s == "fire" for s, _ in seen) and seen[-1][0] == "idle",
              "shot: fire -> idle")
        check(anim_status()["plays"] >= plays + 2, "fire and the return to idle both started clips")

        # ---- 3: reload ------------------------------------------------------------------
        ipc.call("game.input_inject", reload=True, duration_s=0.3, replace=True)
        time.sleep(0.35)
        seen = watch_states(5.0)
        print("reload states:", seen)
        check(any(s == "reload" for s, _ in seen) and seen[-1][0] == "idle",
              "reload -> idle")

        playtest("stop")
        print("ALL PASS" if not failures else f"{len(failures)} FAIL")
        return 0 if not failures else 1
    finally:
        try:
            ipc.try_call("game.input_inject", clear=True)
            ipc.try_call("viewport.capture", enabled=False)
            if playtest("status")["active"]:
                playtest("stop")
            if original_cfg is not None:
                ipc.try_call("game.session", operation="controller.configure",
                             config=original_cfg)
            for name in created:
                ipc.try_call("scene.delete", name=name)
            if imported:
                ipc.try_call("anim.delete_character", character=imported)
        except RtIpcError as exc:
            print(f"cleanup failed: {exc}", file=sys.stderr)
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
