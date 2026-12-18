"""Inspect the breathing profile through an external Studio IPC connection.

Default is read-only. For --edit use an idle test scene outside Playtest with
no pending redo and no concurrent edits. The test undoes the profile change
and leaves it in redo history. It never saves or opens a project.
"""

import argparse
import math

from rt_ipc import PIPE_NAME, RtIpc


def status(client):
    result = client.call("game.session", operation="breathing.status")
    profile = result["profile"]
    assert isinstance(result["configured"], bool)
    for key in ("enabled", "vapor"):
        assert isinstance(profile[key], bool), key
    for key, low, high in (
        ("idle_s", 1.2, 12), ("walk_s", 1.2, 12), ("run_s", 1.2, 12),
        ("gain", 0, 1), ("depth", .2, 1.5), ("recovery_s", 1, 30), ("cold_c", -30, 20),
    ):
        value = profile[key]
        assert type(value) in (int, float) and math.isfinite(value), key
        assert low <= value <= high, (key, value)
    assert profile["idle_s"] >= profile["walk_s"] >= profile["run_s"]
    return result["configured"], profile


def check_edit(client, original):
    if client.call("redo_description"):
        raise RuntimeError("Use a test scene without pending redo history")
    before = client.call("undo_description")
    for patch in (
        {"unknown": True}, {"vapor": 1}, {"enabled": "yes"}, {"gain": -.01},
        {"gain": 1.01}, {"run_s": 1.19}, {"depth": .19}, {"recovery_s": 0},
        {"cold_c": 21}, {"idle_s": 2, "walk_s": 3, "run_s": 1.5},
        {"idle_s": 4, "walk_s": 2, "run_s": 3},
    ):
        ok, reason = client.try_call("game.session", operation="breathing.configure",
                                     config=patch)
        assert not ok and reason, (patch, reason)
        assert status(client) == original, patch
        assert client.call("undo_description") == before, patch

    gain = .25 if original[1]["gain"] != .25 else .75
    expected = True, dict(original[1], gain=gain)
    client.call("game.session", operation="breathing.configure", config={"gain": gain})
    if "breath" not in client.call("undo_description").lower():
        raise RuntimeError("Expected a breathing history entry, refusing to undo another edit")
    applied = True
    try:
        assert status(client) == expected, "partial patch overwrote other settings"
        client.call("undo")
        applied = False
        assert status(client) == original, "undo failed to restore configured flag or profile"
        client.call("redo")
        applied = True
        assert status(client) == expected, "redo did not reapply profile"
    finally:
        if applied:
            client.call("undo")
    assert status(client) == original
    assert client.call("undo_description") == before
    print("PASS breathing validation, partial edit, undo, redo and restore")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipe", default=PIPE_NAME)
    parser.add_argument("--edit", action="store_true", help="exercise validation and history")
    args = parser.parse_args()
    client = RtIpc(args.pipe)
    try:
        original = status(client)
        print("PASS breathing.status", original)
        if args.edit:
            check_edit(client, original)
    finally:
        client.close()


if __name__ == "__main__":
    main()
