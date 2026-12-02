"""Live IPC acceptance test: Studio Playtest Stop restores the Play-time scene.

Rules v2 actions mutate the authored scene during a playtest (entity.move,
entity.set_visible, entity.despawn, light.set, var.set). Stop must put every one of
them back (Game::PlaytestSnapshot). This test builds a tiny scene, fires the rules,
proves the scene really changed, stops, and proves the old values are back.

It needs an EMPTY scene (it adds objects and a light). Pass --new-project to let the
test call project.new itself; never run it on a scene you care about.

  python scripts/test/rt_playtest_restore_ipc.py --new-project
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt_ipc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-project", action="store_true",
                        help="call project.new first (discards the open scene)")
    args = parser.parse_args()
    client = rt_ipc.RtIpc(pipe_name=rt_ipc.PIPE_NAME)

    failures = []

    def check(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
        if not ok:
            failures.append(name)

    if client.call("game.playtest", operation="status")["active"]:
        client.call("game.playtest", operation="stop")
    if args.new_project:
        client.call("project.new")
        time.sleep(1.0)
    existing = client.call("scene.list_objects")
    if existing:
        print(f"ABORT: scene is not empty ({len(existing)} objects); use --new-project on a "
              "throwaway session")
        return 2

    # --- scene -------------------------------------------------------------
    mover = client.call("scene.add_primitive", type="cube", name="pt_mover", size=1.0)
    hider = client.call("scene.add_primitive", type="cube", name="pt_hider", size=1.0)
    gone = client.call("scene.add_primitive", type="cube", name="pt_gone", size=1.0)
    client.call("scene.set_transform", name=mover, translation=[1.0, 2.0, 3.0])
    client.call("lights.add", type="point", position=[0, 5, 0])
    lights = client.call("lights.list")
    light = lights[-1]
    light_index = light["index"]
    client.call("lights.set_intensity", index=light_index, intensity=40.0)
    light0 = client.call("lights.get", index=light_index)

    client.call("game.blackboard", operation="clear", config={"scope": "scene"})
    client.call("game.blackboard", operation="set",
                config={"scope": "scene", "name": "pt_score", "value": 1})

    def rule(rule_id, target, actions):
        return {"id": rule_id,
                "when": {"type": "event", "event": "interaction.use", "target": target},
                "actions": actions}

    client.call("game.rules_v2", operation="configure", config={"rules": [
        rule("pt_move", mover, [
            {"type": "entity.move", "entity": mover, "delta": [10.0, 0.0, 0.0]},
            {"type": "light.set", "index": light_index, "intensity": 777.0},
            {"type": "var.set", "scope": "scene", "name": "pt_score", "value": 99},
        ]),
        rule("pt_hide", hider, [
            {"type": "entity.set_visible", "entity": hider, "visible": False},
        ]),
        rule("pt_despawn", gone, [
            {"type": "entity.despawn", "entity": gone},
        ]),
    ]})

    def translation(name):
        # World pose: entity.move writes Transform::current (final = current * base);
        # scene.get_transform reports only the authored base.
        return client.call("scene.get_world_transform", name=name)["translation"]

    def visible(name):
        return client.call("scene.get_visible", name=name)["visible"]

    def score():
        res = client.call("game.blackboard", operation="get",
                          config={"scope": "scene", "name": "pt_score"})
        return res.get("value")

    def wait_for(predicate, seconds=4.0):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.05)
        return predicate()

    t0 = translation(mover)
    v0 = visible(hider)
    g0 = visible(gone)

    # --- play --------------------------------------------------------------
    started = client.call("game.playtest", operation="start")
    check("1 start reports a snapshot", started["snapshot"]["captured"] and
          started["snapshot"]["objects"] >= 3 and started["snapshot"]["lights"] >= 1,
          f"{started['snapshot']}")

    for target in (mover, hider, gone):
        client.call("game.post_event",
                    event={"type": "interaction.use", "target": target, "value": 1.0})

    changed = wait_for(lambda: abs(translation(mover)[0] - (t0[0] + 10.0)) < 1e-3 and
                       not visible(hider) and not visible(gone) and score() == 99)
    check("2 rules changed the scene during play", changed,
          f"x {translation(mover)[0]:.2f} (was {t0[0]:.2f}), hider visible {visible(hider)}, "
          f"gone visible {visible(gone)}, score {score()}")
    check("3 light.set applied during play",
          abs(client.call("lights.get", index=light_index)["intensity"] - 777.0) < 1e-3)

    # --- stop --------------------------------------------------------------
    stopped = client.call("game.playtest", operation="stop")
    time.sleep(0.3)
    t1 = translation(mover)
    check("4 moved object is back", all(abs(a - b) < 1e-4 for a, b in zip(t0, t1)),
          f"{t0} -> {t1}")
    check("5 hidden object is visible again", visible(hider) == v0)
    check("6 despawned object is visible again", visible(gone) == g0)
    check("7 light is back",
          abs(client.call("lights.get", index=light_index)["intensity"] - light0["intensity"]) < 1e-3,
          f"{client.call('lights.get', index=light_index)['intensity']} vs {light0['intensity']}")
    check("8 blackboard variable is back", score() == 1, f"{score()}")
    last = stopped["snapshot"]["last_restore"]
    check("9 status reports what was restored",
          last["objects_restored"] >= 2 and last["lights_restored"] >= 1 and
          last["game_state_restored"], f"{last}")

    # --- cleanup -----------------------------------------------------------
    client.call("game.rules_v2", operation="clear", config={})
    client.call("game.blackboard", operation="clear", config={"scope": "scene"})
    for name in (mover, hider, gone):
        client.try_call("scene.delete", name=name)
    client.try_call("lights.delete", index=light_index)

    print("ALL PLAYTEST RESTORE CHECKS PASSED" if not failures else f"FAILED: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
