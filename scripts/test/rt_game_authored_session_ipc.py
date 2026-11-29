"""Exercise the authored Minik Dünya game session in an open Studio or Player.

Use a disposable copy of the fixture. In Player, look at the closed door
within interaction reach. In Studio, the script starts Playtest if needed.
"""

import argparse
import json
from pathlib import Path
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


RULE_ID = "minik-door-burst"
DOOR_EVENT = "interaction.door"


def wait_for(label, probe, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := probe():
            return result
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for {label}")


def rule_fires(session):
    return next(rule["fires"] for rule in session["rules"] if rule["id"] == RULE_ID)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true")
    parser.add_argument("--exercise-disposable", action="store_true", required=True)
    args = parser.parse_args()
    ipc = RtIpc(PLAYER_PIPE_NAME) if args.player else RtIpc()
    started_here = False
    try:
        def game(operation="status"):
            return ipc.call("game.session", operation=operation)

        path = Path(ipc.call("project.path"))
        fixture = json.loads(path.read_text(encoding="utf-8-sig"))
        saved = fixture["game_design"]["game_session"]
        assert any(rule["id"] == RULE_ID and rule["event"] == DOOR_EVENT
                   for rule in saved["rules"]), "Open the Minik Dünya rules fixture first"
        assert saved.get("start_on_play", True), "Fixture must start its session on play"
        authored = wait_for("authored session", lambda: game("authored.status")["config"])
        for field, expected in saved.items():
            assert authored[field] == expected, (field, authored[field], expected)

        if not args.player:
            playtest = ipc.call("game.playtest", operation="status")
            if not playtest["active"]:
                started_here = ipc.call("game.playtest", operation="start")["active"]
                assert started_here, "Could not start Studio Playtest"

        def playing():
            current = game()
            return current if current["configured"] and current["state"] == "playing" else None

        before = wait_for("the running RTP session", playing)
        for field, expected in saved.items():
            if field != "start_on_play":
                assert before["config"][field] == expected, (field, before["config"], expected)
        initial_fires = rule_fires(before)
        initial_door_events = before["events"].get(DOOR_EVENT, 0)

        def selected_door():
            selection = game("interaction.status")["selection"]
            return selection if selection and selection["type"] == "door" else None

        wait_for("the closed door in view and within reach", selected_door)
        assert game("interaction.use")["queued"], "Could not queue the shared interaction"

        def rule_ran():
            current = game()
            return current if rule_fires(current) > initial_fires else None

        after = wait_for("the door rule", rule_ran)
        assert after["events"][DOOR_EVENT] == initial_door_events + 1, after
        assert after["actions_ok"] > before["actions_ok"], after
        assert after["actions_failed"] == before["actions_failed"], after
        print(f"PASS {path.name}: door interaction fired {RULE_ID} and its action succeeded")
    finally:
        try:
            if started_here:
                ipc.call("game.playtest", operation="stop")
        finally:
            ipc.close()


if __name__ == "__main__":
    main()
