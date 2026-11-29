"""Verify the game module registry over IPC (game.modules).

Read-only except for two REJECTED requests: an unknown rule action type and an
unknown event type. Neither changes session state. Works in Studio and Player.
"""

import argparse

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def entries(listing, key):
    return {item["type"]: item["module"] for item in listing[key]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true")
    args = parser.parse_args()
    ipc = RtIpc(PLAYER_PIPE_NAME) if args.player else RtIpc()
    try:
        listing = ipc.call("game.modules")
        assert "game.core" in listing["modules"], listing["modules"]
        assert "paint" in listing["modules"], listing["modules"]
        actions = entries(listing, "actions")
        events = entries(listing, "events")
        assert actions.get("paint.dab") == "paint", actions
        assert actions.get("audio.cue") == "game.core", actions
        assert events.get("balloon.pop") == "paint", events
        assert events.get("gesture.stomp") == "game.core", events

        hooks = {item["module"]: item["phases"] for item in listing["hooks"]}
        assert "paint" in hooks, hooks
        for phase in ("before_project_open", "after_project_open", "setup_pending",
                      "reconcile", "apply_setup", "live_tick", "surface_tick",
                      "frame_end", "publish", "sample_metrics", "on_event",
                      "playtest_start", "playtest_stop", "playtest_status",
                      "route_input", "flush_input", "cancel_input", "input_captured",
                      "attendant_reset", "settings_ready", "settings_values",
                      "settings_limits", "settings_validate", "settings_apply",
                      "settings_preset"):
            assert phase in hooks["paint"], (phase, hooks["paint"])
        settings_actions = {item["module"]: item.get("settings_actions", [])
                            for item in listing["hooks"]}
        for action in ("clear_paint", "renew_balloons"):
            assert action in settings_actions["paint"], settings_actions

        providers = {item["kind"]: item for item in listing["interaction_providers"]}
        door, balloon = providers.get("door"), providers.get("balloon")
        assert door and door["module"] == "game.core" and door["reach_animation"] is False, providers
        assert balloon and balloon["module"] == "paint" and balloon["reach_animation"] is True, providers

        rule = {"id": "modules-unknown-action", "event": "gesture.stomp",
                "action": {"type": "not.a.real_action"}}
        ok, message = ipc.try_call("game.session", operation="configure",
                                   config={"rules": [rule]})
        assert not ok and "unsupported_rule_action" in message, (ok, message)

        ok, message = ipc.try_call("game.post_event",
                                   event={"type": "not.a.real_event"})
        assert not ok and "invalid_game_event_type" in message, (ok, message)
        print("PASS game modules:", len(actions), "actions,", len(events), "events")
    finally:
        ipc.close()


if __name__ == "__main__":
    main()
