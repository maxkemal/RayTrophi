"""Live IPC acceptance of game.objectives (objectives + checkpoints).

Run on an EMPTY Studio scene. The script builds its own floor, configures a first-person
controller, authors an objectives document over IPC (the same call the Game Design panel
makes), starts Playtest and checks:

  1. configure: strict validation (cycle, bad count type) is refused and keeps the old
     document; a good document round-trips through status.
  2. runtime ops are refused outside Playtest; configure is refused during Playtest.
  3. start state: auto_start items active, `after` items inactive, Blackboard mirror.
  4. progress/complete: progress counts, clamps at count and completes; the `after` chain
     activates in the same call; optional items do not gate objectives.completed.
  5. fail: a failed dependency leaves its dependants inactive; reset returns them.
  6. checkpoints: a trigger volume sets the checkpoint when the player lands in it;
     set_checkpoint + respawn teleport the player; entity.respawn (rule) uses it too.
  7. events: objective.completed / objectives.completed / checkpoint.reached reach the rule
     engine (observed through rules_v2 rules that bump Blackboard counters).

Restores the previous controller config, clears rules and objectives, stops Playtest and
deletes the primitives.

  python scripts/test/rt_game_objectives_ipc.py
"""

import argparse
import math
import sys
import time

from rt_ipc import PIPE_NAME, RtIpc, RtIpcError

CP_MANUAL = [6.0, 0.0, 6.0]


def wait_for(label, probe, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = probe()
        if result:
            return result
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for {label}")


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
        print(("PASS " if ok else "FAIL ") + msg, flush=True)
        if not ok:
            failures.append(msg)

    def obj(op, **config):
        return ipc.call("game.objectives", operation=op, config=config)

    def items():
        return {i["id"]: i for i in obj("status")["items"]}

    def bb(name):
        r = ipc.call("game.blackboard", operation="get", config={"scope": "scene", "name": name})
        return r["value"] if r["exists"] else None

    def player_pos():
        return ipc.call("game.input_inject", status_only=True)["position"]

    def keep_stepping(seconds):
        # Studio suspends the controller while unfocused unless virtual input is queued.
        ipc.call("game.input_inject", move=[0.0, 0.0], duration_s=seconds)

    def playtest(op):
        return ipc.call("game.playtest", operation=op)

    document = {
        "items": [
            {"id": "a", "text": "Collect three", "count": 3, "auto_start": True},
            {"id": "b", "text": "Then B", "after": ["a"]},
            {"id": "c", "text": "Then C", "after": ["a"]},
            {"id": "d", "text": "Bonus", "auto_start": True, "optional": True},
        ],
        "checkpoints": [
            {"id": "cp_zone", "position": [0.0, 0.0, 0.0], "yaw_deg": 90.0, "radius_m": 3.0},
            {"id": "cp_manual", "position": CP_MANUAL, "yaw_deg": 180.0},
        ],
        "complete_when": "all_required",
    }

    try:
        original_cfg = ipc.call("game.session", operation="controller.status").get(
            "character_controller") or {}
        real = ipc.call("scene.add_primitive", type="cube", name="obj_floor", size=1.0)
        created.append(real)
        ipc.call("scene.set_transform", name=real, translation=[0.0, -0.2, 0.0],
                 scale=[40.0, 0.4, 40.0])
        ipc.call("game.session", operation="controller.configure", config={
            "enabled": True, "view": "first_person", "character": "",
            "first_person": {"eye_height": 1.65, "body": "hidden"},
            "spawn": [0.0, 1.0, 0.0], "gravity": 9.81, "colliders": [real],
        })

        # ---- 1: strict configure -----------------------------------------------------
        obj("configure")  # clear any previous document
        ok, msg = ipc.try_call("game.objectives", operation="configure", config={
            "items": [{"id": "x", "after": ["y"]}, {"id": "y", "after": ["x"]}]})
        check(not ok and "cycle" in msg, f"cycle refused ({msg})")
        ok, msg = ipc.try_call("game.objectives", operation="configure", config={
            "items": [{"id": "x", "count": "many"}]})
        check(not ok and "count" in msg, f"non-numeric count refused, no abort ({msg})")
        ok, msg = ipc.try_call("game.objectives", operation="configure", config={
            "items": [{"id": "x", "text": 5}]})
        check(not ok, f"non-string text refused ({msg})")
        check(obj("status")["count"] == 0, "refused documents left the state empty")
        st = obj("configure", **document)
        check(st["count"] == 4 and st["checkpoint_count"] == 2, "document applied")
        check(items()["b"]["after"] == ["a"] and items()["a"]["state"] == "inactive",
              "authored items start inactive outside Playtest")

        # ---- 2: live-only operations -------------------------------------------------
        ok, msg = ipc.try_call("game.objectives", operation="progress", config={"id": "a"})
        check(not ok and "live_session" in msg, f"progress refused outside Playtest ({msg})")

        # ---- rules: events -> Blackboard counters -----------------------------------
        ipc.call("game.blackboard", operation="clear", config={"scope": "scene"})
        ipc.call("game.rules_v2", operation="configure", config={"rules": [
            {"id": "ev_done", "when": {"type": "event", "event": "objective.completed"},
             "actions": [{"type": "var.add", "scope": "scene", "name": "ev_done", "delta": 1}]},
            {"id": "ev_all", "when": {"type": "event", "event": "objectives.completed"},
             "actions": [{"type": "var.add", "scope": "scene", "name": "ev_all", "delta": 1}]},
            {"id": "ev_cp", "when": {"type": "event", "event": "checkpoint.reached"},
             "actions": [{"type": "var.add", "scope": "scene", "name": "ev_cp", "delta": 1}]},
            {"id": "do_respawn", "when": {"type": "event", "event": "interaction.use",
                                          "target": "obj_respawn"},
             "actions": [{"type": "entity.respawn", "entity": "player"}]},
        ]})

        # ---- 3: start state ----------------------------------------------------------
        started = playtest("start")
        assert started["active"] and started["character_ready"], started
        keep_stepping(4.0)
        wait_for("objectives live", lambda: items()["a"]["state"] == "active", args.timeout)
        it = items()
        check(it["a"]["state"] == "active" and it["d"]["state"] == "active",
              "auto_start items are active")
        check(it["b"]["state"] == "inactive" and it["c"]["state"] == "inactive",
              "after-items wait for their dependency")
        check(bb("objective.a.state") == "active" and bb("objective.current.text") == "Collect three"
              and bb("objective.required_count") == 3 and bb("objective.completed_count") == 0,
              "Blackboard mirror at start")
        ok, msg = ipc.try_call("game.objectives", operation="configure", config={})
        check(not ok, f"configure refused during Playtest ({msg})")

        # ---- 6a: trigger checkpoint when the player lands in cp_zone ------------------
        wait_for("checkpoint trigger", lambda: obj("status")["active_checkpoint"] == "cp_zone",
                 args.timeout)
        check(bb("checkpoint.current") == "cp_zone", "trigger volume set checkpoint.current")
        wait_for("checkpoint.reached event", lambda: (bb("ev_cp") or 0) >= 1, args.timeout)
        check(True, "checkpoint.reached reached the rule engine")

        # ---- 4: progress / complete / chain ------------------------------------------
        r = obj("progress", id="a", amount=2)
        check(r["changed"] and items()["a"]["progress"] == 2 and items()["a"]["state"] == "active",
              "progress 2/3 stays active")
        r = obj("progress", id="a", amount=5)
        it = items()
        check(it["a"]["state"] == "completed" and it["a"]["progress"] == 3,
              "progress clamps at count and completes")
        check(it["b"]["state"] == "active" and it["c"]["state"] == "active",
              "completing a activates b and c in the same call")
        check(bb("objective.completed_count") == 1, "completed_count mirrored")
        r = obj("complete", id="a")
        check(r["changed"] is False, "completing a completed item is a reported no-op")
        obj("complete", id="b")
        check(not obj("status")["completed"], "goal not reached while c is open")
        obj("complete", id="c")
        check(obj("status")["completed"], "goal reached when all required items are completed")
        check(items()["d"]["state"] == "active", "optional item did not gate the goal")
        wait_for("objectives.completed event", lambda: (bb("ev_all") or 0) == 1, args.timeout)
        check((bb("ev_done") or 0) >= 3, "objective.completed events reached the rule engine")

        # ---- 5: fail / reset ---------------------------------------------------------
        obj("reset")
        it = items()
        check(it["a"]["state"] == "active" and it["b"]["state"] == "inactive"
              and not obj("status")["completed"],
              "reset restores the authored start")
        obj("fail", id="a")
        check(items()["a"]["state"] == "failed" and items()["b"]["state"] == "inactive",
              "failed dependency keeps dependants inactive")
        obj("reset", id="a")
        check(items()["a"]["state"] == "active" and items()["a"]["progress"] == 0,
              "reset one objective")
        ok, msg = ipc.try_call("game.objectives", operation="complete", config={"id": "nope"})
        check(not ok and "unknown_objective" in msg, f"unknown id is an error ({msg})")

        # ---- 6b: set_checkpoint + respawn + entity.respawn ---------------------------
        obj("set_checkpoint", id="cp_manual")
        obj("respawn")
        keep_stepping(1.5)
        time.sleep(0.5)
        p = player_pos()
        check(math.hypot(p[0] - CP_MANUAL[0], p[2] - CP_MANUAL[2]) < 0.5,
              f"respawn teleported the player to cp_manual ({p})")
        ipc.call("game.input_inject", move=[0.0, 1.0], duration_s=1.0, replace=True)
        time.sleep(1.4)
        p = player_pos()
        moved = math.hypot(p[0] - CP_MANUAL[0], p[2] - CP_MANUAL[2])
        check(moved > 1.0, f"player walked away from the checkpoint ({moved:.2f} m)")
        ipc.call("game.post_event", event={"type": "interaction.use", "target": "obj_respawn"})
        keep_stepping(1.0)

        def back():
            q = player_pos()
            return math.hypot(q[0] - CP_MANUAL[0], q[2] - CP_MANUAL[2]) < 0.6

        wait_for("entity.respawn at the checkpoint", back, args.timeout)
        check(True, "entity.respawn without `at` used the active checkpoint")
    except (RtIpcError, AssertionError) as exc:
        check(False, f"aborted: {exc}")
    finally:
        try:
            ipc.try_call("game.input_inject", clear=True)
            if playtest("status")["active"]:
                playtest("stop")
            ipc.try_call("game.rules_v2", operation="clear", config={})
            ipc.try_call("game.objectives", operation="configure", config={})
            if original_cfg is not None:
                ipc.try_call("game.session", operation="controller.configure",
                             config=original_cfg)
            for name in created:
                ipc.try_call("scene.delete", name=name)
        except RtIpcError as exc:
            print(f"cleanup failed: {exc}", file=sys.stderr)
        ipc.close()
    print("RESULT: " + ("PASS" if not failures else f"FAIL ({len(failures)})"))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
