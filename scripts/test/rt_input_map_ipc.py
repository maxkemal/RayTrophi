"""External IPC acceptance for Input Map. Use --exercise-disposable in a test Studio."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc


REPO = Path(__file__).resolve().parents[2]
ACTIONS = [
    {"id": "interact_alt", "bindings": [
        {"device": "keyboard", "key": "Space"},
        {"device": "gamepad", "button": "a"},
        {"device": "gamepad_axis", "axis": "righttrigger", "direction": 1, "threshold": 0.55},
        {"device": "touch", "rect": [0.75, 0.75, 0.20, 0.20]},
    ]},
    {"id": "pause_alt", "bindings": [{"device": "keyboard", "key": "P"}]},
]


def command(client, operation, actions=None):
    config = {} if actions is None else {"actions": actions}
    return client.call("game.input_map", operation=operation, config=config)


def check_validation(client):
    baseline = command(client, "status")["actions"]
    assert command(client, "validate", ACTIONS)["actions"] == ACTIONS
    for binding in (
        {"device": "keyboard", "key": "Space"},
        {"device": "keyboard", "key": "Escape"},
        {"device": "gamepad", "button": "unmapped-button"},
        {"device": "gamepad_axis", "axis": "righttrigger", "direction": -1, "threshold": 0.55},
        {"device": "touch", "rect": [0.82, 0.82, 0.10, 0.10]},
        {"device": "touch", "rect": [0.9, 0.9, 0.20, 0.20]},
    ):
        invalid = deepcopy(ACTIONS)
        invalid[1]["bindings"] = [binding]
        ok, message = client.try_call(
            "game.input_map", operation="validate", config={"actions": invalid})
        assert not ok, (binding, message)
    assert command(client, "status")["actions"] == baseline
    events = {event["type"] for event in client.call("game.modules")["events"]}
    assert {"input.pressed", "input.released"} <= events
    print("PASS Input Map schema, collisions and event registration")


def check_rtp(client):
    root = REPO / "docs/dev/.captures"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="input-map-", dir=root) as temp:
        path = Path(temp) / "input-map.rtp"
        client.call("project.new")
        try:
            assert command(client, "configure", ACTIONS)["actions"] == ACTIONS
            client.call("undo")
            assert command(client, "status")["actions"] == []
            client.call("redo")
            assert command(client, "status")["actions"] == ACTIONS
            client.call("project.save", path=str(path))
            design = json.loads(path.read_text(encoding="utf-8-sig"))["game_design"]
            assert design["input_map"] == ACTIONS
            client.call("project.new")
            assert command(client, "status")["actions"] == []
            client.call("project.open", path=str(path))
            for _ in range(80):
                if command(client, "status")["actions"] == ACTIONS:
                    break
                time.sleep(0.25)
            else:
                raise AssertionError("Input Map did not reload from the saved RTP")
        finally:
            client.call("project.new")
    print("PASS Input Map undo/redo and saved RTP round trip")


def check_key_delivery(client, key):
    detail = command(client, "status").get("last_mapped_key_down")
    assert detail is not None, f"No mapped SDL press recorded for {key}"
    assert detail["key"] == key and detail["blocked"] is False, detail
    trace = client.call("game.trace", op="status")
    records = client.call("game.trace", op="read", since=max(0, trace["next_cursor"] - 600),
                          limit=600)["records"]
    edges = [
        event["type"]
        for frame in records for event in frame["events"]
        if event["target"] == detail["action"]
        and event["type"] in ("input.pressed", "input.released")
    ]
    assert edges[-2:] == ["input.pressed", "input.released"], (detail, edges)
    print(f"PASS SDL {key} press/release reached the game trace")


def exercise_player_tap(client, key):
    def mapped_press(blocked):
        assert client.call("game.input_map", operation="tap_key", config={"key": key})["queued"]
        for _ in range(60):
            detail = command(client, "status").get("last_mapped_key_down")
            if (detail and detail["key"] == key and detail["blocked"] is blocked
                    and detail["synthetic"] is True):
                return detail
            time.sleep(0.05)
        raise AssertionError(f"Tap did not reach the expected gate: {detail}")

    client.call("game.trace", op="start", max_frames=2000)
    try:
        ok, message = client.try_call(
            "game.input_map", operation="tap_key", config={"key": "Escape"})
        assert not ok, message
        client.call("player.operator", operation="console.open", config={"page": "games"})
        blocked = mapped_press(True)
        trace = client.call("game.trace", op="read", limit=2000)
        leaked = [
            event for frame in trace["records"] for event in frame["events"]
            if event["target"] == blocked["action"] and event["type"].startswith("input.")
        ]
        assert not leaked, leaked
        client.call("player.operator", operation="console.close", config={})
        mapped_press(False)
        check_key_delivery(client, key)
        assert command(client, "status")["active"] == []
        print("PASS Player UI blocks mapped taps while open and resumes after closing")
    finally:
        client.try_call("player.operator", operation="console.close", config={})
        client.try_call("game.trace", op="stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true")
    parser.add_argument("--exercise-disposable", action="store_true")
    parser.add_argument("--expect-key",
                        help="verify the last mapped key and its edges in a prestarted trace")
    parser.add_argument("--exercise-key-tap",
                        help="test a bound SDL key in a disposable Player with a rule or script")
    args = parser.parse_args()
    if args.player and args.exercise_disposable:
        parser.error("--exercise-disposable requires a Studio test instance")
    if args.exercise_key_tap and not args.player:
        parser.error("--exercise-key-tap requires a Player test instance")
    client = RtIpc(PLAYER_PIPE_NAME if args.player else PIPE_NAME)
    try:
        check_validation(client)
        if args.exercise_disposable:
            check_rtp(client)
        if args.expect_key:
            check_key_delivery(client, args.expect_key)
        if args.exercise_key_tap:
            exercise_player_tap(client, args.exercise_key_tap)
    finally:
        client.close()


if __name__ == "__main__":
    main()
