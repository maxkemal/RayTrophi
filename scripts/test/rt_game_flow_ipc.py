"""Live IPC verification of the game flow surface: game.trace, scene.load, progress saves.

  game.trace            frame-loop playtest trace (start/read/stop/status)
  game.save_progress / load_progress / list_progress / delete_progress
  scene.load            Studio: deferred_in_studio; Player: real load only with --scene

Run against an open Studio (default) or Player (--player). Use an EMPTY scene in
Studio: the walk step needs a configured third-person controller and the test
starts and stops a playtest. Progress writes only the throw-away slot below.
"""

import argparse
import math
import os
import time

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc

SLOT = "rt_flow_test"


def _dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def check_trace(ipc, player):
    started_playtest = False
    if not player:
        pt = ipc.call("game.playtest", operation="start")
        started_playtest = bool(pt.get("active"))
    try:
        ok, msg = ipc.try_call("game.trace", op="start", max_frames=0)
        assert not ok, "max_frames=0 must be rejected"
        ok, msg = ipc.try_call("game.trace", op="bogus")
        assert not ok, "unknown op must be rejected"
        print("PASS game.trace rejects bad max_frames / op")

        status = ipc.call("game.trace", op="start", max_frames=600)
        assert status["active"] is True and status["buffered"] == 0, status
        feet = None
        ok, inj = ipc.try_call("game.input_inject", status_only=True)
        if ok and inj.get("ready"):
            feet = inj.get("position")
            ipc.call("game.input_inject", move=[1.0, 0.0], duration_s=1.0)
        else:
            print("SKIP walk: third-person controller not ready (%s)" % (inj,))
        time.sleep(1.4)
        first = ipc.call("game.trace", op="read", since=0)
        assert first["count"] > 0, "trace recorded no frames: %s" % first
        # The ring keeps max_frames records; an uncapped loop (Studio empty scene
        # runs ~1.8 kHz) overflows it. Overflow must be accounted, not silent.
        assert first["count"] + first["dropped"] == first["cursor"],             {k: first[k] for k in ("count", "dropped", "cursor")}
        for rec in first["records"]:
            for key in ("frame", "t", "dt", "events", "rules", "input"):
                assert key in rec, (key, rec)
        frames = [r["frame"] for r in first["records"]]
        assert frames == sorted(frames) and len(set(frames)) == len(frames), frames[:10]
        print("PASS game.trace read: %d records" % first["count"])
        players = [r["player"]["pos"] for r in first["records"] if "player" in r]
        if feet is not None:
            assert players, "controller ready but no player records"
            moved = _dist(players[0], players[-1])
            assert moved > 0.05, "player did not move (%.4f m)" % moved
            print("PASS game.trace player moved %.2f m" % moved)
        time.sleep(0.3)
        second = ipc.call("game.trace", op="read", since=first["cursor"])
        assert all(r["frame"] >= first["cursor"] for r in second["records"]), second
        print("PASS game.trace cursor continues (%d new)" % second["count"])
        ipc.call("game.trace", op="stop")
        assert ipc.call("game.trace", op="status")["active"] is False
        print("PASS game.trace stop")
    finally:
        try:
            ipc.call("game.trace", op="stop")
        except Exception:
            pass
        if started_playtest:
            ipc.call("game.playtest", operation="stop")


def check_progress(ipc):
    ok, msg = ipc.try_call("game.save_progress", slot="bad slot!")
    assert not ok, "invalid slot must be rejected"
    ok, msg = ipc.try_call("game.save_progress", slot="x" * 33)
    assert not ok, "33-char slot must be rejected"
    ok, msg = ipc.try_call("game.load_progress", slot="no_such_slot_zz")
    assert not ok, "missing slot must be an error"
    print("PASS progress rejects bad / missing slots")

    ipc.try_call("game.delete_progress", slot=SLOT)
    ipc.call("game.blackboard", operation="set",
             config={"scope": "persistent", "name": "flow_test_score", "value": 41})
    saved = ipc.call("game.save_progress", slot=SLOT)
    assert saved["slot"] == SLOT and saved["version"] == 1 and saved["variables"] >= 1, saved
    assert os.path.isfile(saved["path"]), saved
    listing = ipc.call("game.list_progress")
    assert any(s["slot"] == SLOT and s["valid"] for s in listing["slots"]), listing
    print("PASS progress save + list")

    ipc.call("game.blackboard", operation="set",
             config={"scope": "persistent", "name": "flow_test_score", "value": 7})
    loaded = ipc.call("game.load_progress", slot=SLOT)
    assert loaded["slot"] == SLOT, loaded
    value = ipc.call("game.blackboard", operation="get",
                     config={"scope": "persistent", "name": "flow_test_score"})
    assert value["exists"] and value["value"] == 41, value
    print("PASS progress load restored persistent value")

    # A corrupt file must be an error, not an abort.
    with open(saved["path"], "w", encoding="utf-8") as handle:
        handle.write("{ not json")
    ok, msg = ipc.try_call("game.load_progress", slot=SLOT)
    assert not ok and "corrupt" in msg, msg
    print("PASS progress corrupt file is an error")

    ipc.call("game.delete_progress", slot=SLOT)
    assert not any(s["slot"] == SLOT for s in ipc.call("game.list_progress")["slots"])
    ok, msg = ipc.try_call("game.delete_progress", slot=SLOT)
    assert not ok, "second delete must report a missing slot"
    ipc.call("game.blackboard", operation="remove",
             config={"scope": "persistent", "name": "flow_test_score"})
    print("PASS progress delete")


def check_scene_load(ipc, player, scene):
    ok, msg = ipc.try_call("scene.load", path="definitely_missing_scene.rtp")
    assert not ok and "not_found" in msg, msg
    print("PASS scene.load missing file is an error")
    if not player:
        project = ipc.call("project.path")
        if not project:
            print("SKIP scene.load deferred check: no project open")
            return
        result = ipc.call("scene.load", path=project)
        assert result.get("deferred_in_studio") is True, result
        print("PASS scene.load deferred_in_studio")
        return
    if not scene:
        print("SKIP Player scene.load real load: pass --scene <path.rtp>")
        return
    ipc.call("game.blackboard", operation="set",
             config={"scope": "persistent", "name": "flow_test_keep", "value": 5})
    result = ipc.call("scene.load", path=scene)
    assert result.get("queued") is True, result
    deadline = time.time() + 120
    while time.time() < deadline:
        time.sleep(0.5)
        current = ipc.call("project.path")
        if os.path.normcase(os.path.abspath(current)) == os.path.normcase(os.path.abspath(scene)):
            break
    else:
        raise AssertionError("Player did not load %s" % scene)
    kept = ipc.call("game.blackboard", operation="get",
                    config={"scope": "persistent", "name": "flow_test_keep"})
    assert kept["exists"] and kept["value"] == 5, kept
    ipc.call("game.blackboard", operation="remove",
             config={"scope": "persistent", "name": "flow_test_keep"})
    print("PASS Player scene.load loaded scene, persistent value kept")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true", help="Connect to the Player pipe.")
    parser.add_argument("--pipe", default=None, help="Explicit named-pipe path.")
    parser.add_argument("--scene", default=None,
                        help="Player only: .rtp to load with scene.load (real load).")
    args = parser.parse_args()
    ipc = RtIpc(args.pipe or (PLAYER_PIPE_NAME if args.player else PIPE_NAME))
    try:
        check_trace(ipc, args.player)
        check_progress(ipc)
        check_scene_load(ipc, args.player, args.scene)
    finally:
        ipc.close()
    print("ALL PASS")


if __name__ == "__main__":
    main()
