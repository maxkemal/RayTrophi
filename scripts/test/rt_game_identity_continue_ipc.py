"""Verify portable two-scene Continue over the separate Studio and Player pipes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
import time
import uuid

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def project_path(ipc):
    path = ipc.call("project.path")
    return Path(path).resolve() if path else None


def open_scene(ipc, path):
    ipc.call("project.open", path=str(path))
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if project_path(ipc) == path.resolve():
            return
        time.sleep(0.2)
    raise AssertionError(f"project did not open: {path}")


def wait_for_hud(player, page):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        hud = player.call("hud.status")
        if hud["menu"]["page"] == page:
            return
        time.sleep(0.2)
    raise AssertionError(f"HUD did not enter {page}")


def status(ipc):
    return ipc.call("game.identity", operation="status", config={})


def marker(player, operation, name, **extra):
    return player.call("game.blackboard", operation=operation, config={
        "scope": "persistent", "name": name, **extra})


def run(studio, player, startup, second, moved, identity):
    open_scene(studio, startup)
    previous_identity = status(studio)["identity"]
    duplicate = {"game_id": identity["game_id"], "scenes": [
        identity["scenes"][0], {**identity["scenes"][1], "id": "start"}]}
    ok, error = studio.try_call("game.identity", operation="validate",
                                config={"identity": duplicate})
    assert not ok and "duplicate_scene_id" in error, error
    studio.call("game.identity", operation="configure", config={"identity": identity})
    studio.call("undo")
    assert status(studio)["identity"] == previous_identity
    studio.call("redo")
    assert status(studio)["identity"] == identity
    studio.call("hud.apply_template", template="player_menu")
    studio.call("project.save")
    open_scene(studio, startup)
    assert status(studio)["identity"] == identity
    assert status(studio)["scene_id"] == "start"

    open_scene(player, startup)
    wait_for_hud(player, "main")
    open_scene(player, second)
    assert status(player)["identity"] == identity
    assert status(player)["scene_id"] == "second"
    name = "ipc_continue_" + uuid.uuid4().hex[:8]
    marker(player, "set", name, value="second-scene")
    try:
        saved = player.call("game.save_progress", slot="checkpoint")
        assert saved["version"] == 2 and saved["scene_id"] == "second", saved
        assert saved["game_id"] == identity["game_id"], saved
        doc = json.loads(Path(saved["path"]).read_bytes())
        assert doc["game_id"] == identity["game_id"] and doc["scene_id"] == "second", doc
        assert "scene" not in doc, doc

        # Copy the saved catalog and all scene sidecars, then Continue from
        # the new root while the recorded checkpoint still points by ID.
        shutil.copytree(startup.parent, moved)
        moved_startup = moved / startup.name
        moved_second = moved / second.relative_to(startup.parent)
        open_scene(player, moved_startup)
        wait_for_hud(player, "main")
        marker(player, "set", name, value="cleared")
        assert any(slot["slot"] == "checkpoint" and slot["valid"]
                   for slot in player.call("game.list_progress")["slots"])
        held = moved_second.with_suffix(".rtp.held")
        assert not held.exists()
        moved_second.rename(held)
        try:
            ok, error = player.try_call("hud.menu", action="continue")
            assert not ok and "progress_scene_unavailable" in error, error
            assert project_path(player) == moved_startup.resolve()
            assert marker(player, "get", name)["value"] == "cleared"
            wait_for_hud(player, "main")
        finally:
            held.rename(moved_second)
        player.call("hud.menu", action="continue")
        deadline = time.monotonic() + 45
        while project_path(player) != moved_second.resolve() and time.monotonic() < deadline:
            time.sleep(0.2)
        assert project_path(player) == moved_second.resolve(), project_path(player)
        assert status(player)["scene_id"] == "second"
        assert marker(player, "get", name)["value"] == "second-scene"
        wait_for_hud(player, "gameplay")
        print("PASS: Studio identity RTP round-trip and Player Continue in a moved tree")
    finally:
        player.try_call("game.delete_progress", slot="checkpoint")
        marker(player, "remove", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercise-disposable", action="store_true", required=True,
                        help="Use dedicated open Studio/Player sessions with saved projects")
    parser.add_argument("--fixture-root", type=Path, required=True)
    parser.add_argument("--startup-rtp", default="startup.rtp")
    parser.add_argument("--second-rtp", default="scenes/second.rtp")
    args = parser.parse_args()
    root = args.fixture_root.resolve()
    source_startup = (root / args.startup_rtp).resolve()
    source_second = (root / args.second_rtp).resolve()
    if (source_startup.parent != root or root not in source_second.parents or
            source_startup == source_second or not source_startup.is_file() or
            not source_second.is_file()):
        parser.error("provide two distinct fixture RTPs under the root, with startup at the root")

    with tempfile.TemporaryDirectory(prefix="rt-game-identity-") as temporary:
        scratch = Path(temporary)
        first = scratch / "original"
        shutil.copytree(root, first)
        startup = first / source_startup.relative_to(root)
        second = first / source_second.relative_to(root)
        identity = {"game_id": "ipc-continue-" + uuid.uuid4().hex, "scenes": [
            {"id": "start", "path": startup.name},
            {"id": "second", "path": second.relative_to(first).as_posix()},
        ]}
        studio = RtIpc()
        player = RtIpc(PLAYER_PIPE_NAME)
        previous_studio = project_path(studio)
        previous_player = project_path(player)
        try:
            assert previous_studio and previous_player, "open saved disposable projects first"
            run(studio, player, startup, second, scratch / "moved", identity)
        finally:
            try:
                if previous_player and previous_player != project_path(player):
                    open_scene(player, previous_player)
            finally:
                try:
                    if previous_studio and previous_studio != project_path(studio):
                        open_scene(studio, previous_studio)
                finally:
                    player.close()
                    studio.close()


if __name__ == "__main__":
    main()
