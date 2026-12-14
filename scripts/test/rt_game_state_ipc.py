"""Live IPC verification of the game state machine (game.state).

  authoring     configure / get_authored with strict validation
  pause         freezes rule timers while paused, rules still see game_state events
  transitions   set / win / lose{reason} / restart, Blackboard mirror, refusals
  inert         no game_state section -> operations refused, nothing changes

Run against an open Studio (default) or Player (--player). Use an EMPTY scene: the test
starts and stops a Studio playtest and replaces the authored rules. In the Player the
playtest step is skipped (a Player is always live) and restart queues a scene load, so
only run that variant with a disposable scene.
"""

import argparse
import time

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc

CONFIG = {
    "initial": "playing",
    "states": ["title", "playing", "paused", "won", "lost"],
    "pause_freezes_simulation": True,
    "restart": "reload_scene",
    "allow_pause_in": ["playing"],
}


def event_rule(rule_id, event, target, actions):
    return {
        "id": rule_id,
        "when": {"type": "all", "conditions": [
            {"type": "event", "event": event, "target": target}]},
        "actions": actions,
    }


def bb(ipc, name):
    result = ipc.call("game.blackboard", operation="get",
                      config={"scope": "scene", "name": name})
    return result.get("value") if result.get("exists") else None


def state(ipc):
    return ipc.call("game.state", operation="status")


def expect_fail(ipc, operation, fragment, **config):
    ok, message = ipc.try_call("game.state", operation=operation, config=config)
    assert not ok, "%s must fail, got %s" % (operation, message)
    assert fragment in str(message), (operation, fragment, message)


def check_authoring(ipc):
    expect_fail(ipc, "configure", "unknown_field", game_state={"bogus": 1})
    expect_fail(ipc, "configure", "initial_not_in_states",
                game_state={"initial": "nope", "states": ["a", "b"]})
    expect_fail(ipc, "configure", "must_be_boolean",
                game_state={"pause_freezes_simulation": "yes"})
    expect_fail(ipc, "configure", "restart_must_be",
                game_state={"restart": "teleport"})
    expect_fail(ipc, "configure", "duplicate",
                game_state={"states": ["a", "a"], "initial": "a"})
    print("PASS configure rejects malformed sections")

    ipc.call("game.state", operation="configure", config={"game_state": CONFIG})
    authored = ipc.call("game.state", operation="get_authored")["game_state"]
    assert authored["initial"] == "playing" and "paused" in authored["states"], authored
    assert authored["allow_pause_in"] == ["playing"], authored
    print("PASS configure + get_authored round trip")


def check_live(ipc, player):
    ipc.call("game.blackboard", operation="clear", config={"scope": "scene"})
    ipc.call("game.rules_v2", operation="configure", config={"rules": [
        event_rule("start_timer", "game_state.entered", "playing", [
            {"type": "timer.start", "id": "tick_t", "duration_s": 0.1, "repeat": True,
             "event_type": "timer.fired", "target": "tick_t"}]),
        event_rule("count_ticks", "timer.fired", "tick_t", [
            {"type": "var.add", "scope": "scene", "name": "ticks", "delta": 1}]),
        event_rule("saw_paused", "game_state.entered", "paused", [
            {"type": "var.set", "scope": "scene", "name": "saw_paused", "value": True}]),
        event_rule("saw_won", "game_state.entered", "won", [
            {"type": "var.set", "scope": "scene", "name": "saw_won", "value": True}]),
        event_rule("saw_lost", "game_state.entered", "lost", [
            {"type": "var.set", "scope": "scene", "name": "saw_lost", "value": True}]),
    ]})
    started_playtest = False
    if not player:
        expect_fail(ipc, "pause", "live_session")
        print("PASS operations refused outside a playtest")
        started_playtest = bool(ipc.call("game.playtest", operation="start").get("active"))
    try:
        time.sleep(0.8)
        st = state(ipc)
        assert st["configured"] and st["current"] == "playing", st
        assert st["frozen"] is False, st
        assert bb(ipc, "game_state.current") == "playing", bb(ipc, "game_state.current")
        ticks = bb(ipc, "ticks") or 0
        assert ticks >= 3, "rule timer did not run while playing (ticks=%s)" % ticks
        print("PASS initial state announced, rule timer runs (ticks=%s)" % ticks)

        ipc.call("game.state", operation="pause")
        time.sleep(0.2)  # the in-flight frame settles
        st = state(ipc)
        assert st["current"] == "paused" and st["frozen"] is True, st
        t1 = bb(ipc, "ticks") or 0
        in_state_1 = st["time_in_state_s"]
        time.sleep(1.2)
        t2 = bb(ipc, "ticks") or 0
        assert t2 == t1, "rule timer advanced while paused (%s -> %s)" % (t1, t2)
        assert bb(ipc, "saw_paused") is True, "rules did not see game_state.entered paused"
        in_state_2 = state(ipc)["time_in_state_s"]
        assert in_state_2 > in_state_1 + 0.8, "time_in_state must keep running while paused"
        expect_fail(ipc, "pause", "already_paused")
        print("PASS pause freezes rule timers, rules still receive events")

        ipc.call("game.state", operation="resume")
        time.sleep(0.8)
        st = state(ipc)
        assert st["current"] == "playing" and st["previous"] == "paused", st
        assert (bb(ipc, "ticks") or 0) > t2, "rule timer did not resume"
        expect_fail(ipc, "resume", "not_paused")
        print("PASS resume restarts the clock")

        ipc.call("game.state", operation="set", config={"state": "won"})
        assert bb(ipc, "saw_won") is True
        expect_fail(ipc, "pause", "pause_not_allowed_in")
        expect_fail(ipc, "set", "unknown_state", state="bogus")
        print("PASS won state, pause refused outside allow_pause_in")

        ipc.call("game.state", operation="restart")
        time.sleep(0.6)
        st = state(ipc)
        assert st["current"] == "playing", st
        assert st["last_restart_kind"] in ("soft_reset", "scene_load_queued"), st
        print("PASS restart returns to the initial state (%s)" % st["last_restart_kind"])
        if player:
            return  # a queued scene load replaces the scene

        ipc.call("game.state", operation="lose", config={"reason": "test_reason"})
        st = state(ipc)
        assert st["current"] == "lost" and st["lose_reason"] == "test_reason", st
        assert bb(ipc, "game_state.lose_reason") == "test_reason"
        assert bb(ipc, "saw_lost") is True
        ipc.call("game.state", operation="win")
        assert state(ipc)["lose_reason"] == "", "lose_reason must clear when leaving lost"
        print("PASS lose reason mirrored to the Blackboard and cleared")
    finally:
        if started_playtest:
            ipc.call("game.playtest", operation="stop")


def check_inert(ipc, player):
    ipc.call("game.state", operation="configure", config={"game_state": None})
    st = state(ipc)
    assert st["configured"] is False and st["frozen"] is False, st
    expect_fail(ipc, "pause", "not_configured")
    print("PASS no game_state section -> inert, operations refused")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true")
    parser.add_argument("--pipe")
    args = parser.parse_args()
    ipc = RtIpc(args.pipe or (PLAYER_PIPE_NAME if args.player else PIPE_NAME))
    try:
        check_authoring(ipc)
        check_live(ipc, args.player)
        check_inert(ipc, args.player)
        print("ALL PASS game.state")
    finally:
        try:
            ipc.call("game.rules_v2", operation="clear", config={})
            ipc.call("game.state", operation="configure", config={"game_state": None})
        except Exception:
            pass


if __name__ == "__main__":
    main()
