"""Signal Relay release acceptance.

--static checks tracked recipes. --live packages and exercises two launches of
the extracted Windows Player. Run live only from a separate terminal after the
phase build, with a disposable Studio session open and all Player sessions closed.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import tempfile
import time
import zipfile

from rt_ipc import PLAYER_PIPE_NAME, RtIpc, RtIpcError


REPO = Path(__file__).resolve().parents[2]
TEMPLATE = "raytrophi.start.first_game"
CATALOG = {"start": "start.rtp", "relay": "levels/relay.rtp"}


def read_json(path):
    return json.loads(path.read_bytes())


def check_template_source():
    root = REPO / "RayTrophiStudio/assets/templates/first_game"
    manifest = read_json(root / "manifest.json")
    assert manifest["id"] == TEMPLATE and manifest["kind"] == "start", manifest
    assert manifest["scene"]["type"] == "bundle", manifest
    bundle = read_json(root / manifest["scene"]["path"])
    assert bundle["title"] == "Signal Relay" and bundle["startup_scene"] == "start", bundle
    assert {scene["id"]: scene["path"] for scene in bundle["scenes"]} == CATALOG
    projects = {scene["id"]: read_json(root / scene["recipe"])["game_design"]
                for scene in bundle["scenes"]}
    start = projects["start"]
    options = {(widget["menu_page"], widget["event_target"]) for widget in start["hud"]
               if widget["type"] == "button"}
    assert options >= {("main", "start"), ("main", "continue")}
    rule = start["rules_v2"][0]
    assert rule["when"] == {"type": "event", "event": "hud.started", "target": "start"}
    assert any(step["type"] == "scene.load" and step["path"] == CATALOG["relay"]
               for step in rule["actions"])
    relay = projects["relay"]
    bindings = next(action["bindings"] for action in relay["input_map"]
                    if action["id"] == "signal_relay")
    assert {binding["device"] for binding in bindings} == {"keyboard", "gamepad", "touch"}
    assert {"device": "keyboard", "key": "Space"} in bindings
    assert relay["variables"]["persistent"]["signal_relay.active"] is False
    rule = relay["rules_v2"][0]
    assert rule["when"] == {"type": "event", "event": "input.pressed", "target": "signal_relay"}
    actions = rule["actions"]
    assert actions[:2] == [
        {"type": "var.set", "scope": "persistent", "name": "signal_relay.active", "value": True},
        {"type": "game.save", "slot": "checkpoint"},
    ]
    assert actions[2]["type"] == "hud.toast"
    print("PASS tracked Signal Relay template, menu, inputs and checkpoint rules")


def check_package(folder, expected_game_id=None):
    catalog = read_json(folder / "player_scenes.json")
    expected = {id_: f"scenes/{path}" for id_, path in CATALOG.items()}
    identity = catalog["game_identity"]
    assert catalog["startup_scene"] == expected["start"], catalog
    assert {scene["id"]: scene["path"] for scene in identity["scenes"]} == expected, identity
    assert {entry["path"] for entry in catalog["scenes"]} == set(expected.values()), catalog
    assert identity["game_id"].startswith("raytrophi.game-"), identity
    if expected_game_id:
        assert identity["game_id"] == expected_game_id, identity
    for path in expected.values():
        scene = folder / path
        assert scene.is_file() and scene.with_suffix(".rtp.bin").is_file(), scene
        assert scene.with_suffix(".rtp.shared").is_file(), scene
    return expected


def wait_for(probe, timeout=60):
    deadline = time.monotonic() + timeout
    last_error = None
    while time.monotonic() < deadline:
        try:
            if result := probe():
                return result
        except RtIpcError as error:
            last_error = error
        time.sleep(0.25)
    raise AssertionError(f"Timed out waiting for Player/Studio state. IPC: {last_error}")


def player_call(method, **params):
    client = RtIpc(PLAYER_PIPE_NAME)
    try:
        return client.call(method, **params)
    finally:
        client.close()


def wait_for_scene(path):
    expected = path.resolve()

    def load_ready():
        load = player_call("player.operator", operation="status")["scene_load"]
        if not load["path"] or Path(load["path"]).resolve() != expected:
            return False
        assert load["state"] != "failed", load
        return load["state"] == "ready"

    wait_for(load_ready)
    assert Path(player_call("project.path")).resolve() == expected


def wait_for_menu(page):
    wait_for(lambda: player_call("hud.status")["menu"]["page"] == page)


def saved_checkpoint():
    return next((slot for slot in player_call("game.list_progress")["slots"]
                 if slot["slot"] == "checkpoint" and slot["valid"]), None)


def marker_is_active():
    value = player_call("game.blackboard", operation="get",
                        config={"scope": "persistent", "name": "signal_relay.active"})
    return value.get("value") is True


@contextmanager
def launched_player(folder):
    process = subprocess.Popen([str(folder / "RayTrophiPlayer.exe")], cwd=folder)
    try:
        yield
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=20)


def require_player_closed():
    try:
        existing = RtIpc(PLAYER_PIPE_NAME)
    except RtIpcError as error:
        if "(error 2)" in str(error):
            return
        raise
    existing.close()
    raise RuntimeError("Close the existing Player before running this dedicated acceptance.")


def package_starter(project, output, identity):
    design = read_json(project / "start.rtp")["game_design"]
    profile = design["windows_build_profile"]
    assert profile == {"title": "Signal Relay", "version": "1.0.0",
                       "scenes": list(CATALOG.values())}, profile
    request = dict(profile, root=str(project), game_identity=identity)
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(REPO / "scripts/package_player.ps1"), "-ReadProfileRequest",
         "-Zip", "-OutDir", str(output)],
        cwd=REPO, input=json.dumps(request, ensure_ascii=True), text=True, check=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return output.with_suffix(".zip")


def run_live():
    require_player_closed()
    with tempfile.TemporaryDirectory(prefix="rt-signal-relay-") as temporary:
        root = Path(temporary)
        project = root / "recipe-output"
        studio = RtIpc()
        previous = studio.call("project.path")
        created = False
        try:
            opened = studio.call("templates.open", id=TEMPLATE, destination=str(project),
                                 conflict_policy="reject")
            created = bool(opened.get("opened"))
            assert opened["opened"], opened
            assert opened["created_scenes"] == list(CATALOG.values()), opened
            assert Path(opened["project_path"]).resolve() == project / "start.rtp", opened
            owner = read_json(project / "start.rtp")["game_design"]
            identity = owner["game_identity"]
            assert {scene["id"]: scene["path"] for scene in identity["scenes"]} == CATALOG
            assert identity["game_id"].startswith("raytrophi.game-")
            archive = package_starter(project, root / "signal-relay", identity)

            # Keep the source unavailable during both package runs.
            (project / "start.rtp").rename(project / "source-start.held")
            (project / CATALOG["relay"]).rename(project / "levels/source-relay.held")
            try:
                first = root / "extracted"
                moved = root / "relocated"
                with zipfile.ZipFile(archive) as files:
                    files.extractall(first)
                    files.extractall(moved)
                for folder in (first, moved):
                    check_package(folder, identity["game_id"])

                with launched_player(first):
                    try:
                        wait_for_scene(first / "scenes/start.rtp")
                        wait_for_menu("main")
                        player_call("hud.menu", action="start")
                        wait_for_scene(first / "scenes/levels/relay.rtp")
                        wait_for_menu("gameplay")
                        console = player_call("player.operator", operation="console.status")
                        if console["open"]:
                            player_call("player.operator", operation="console.close")
                        tap = player_call("game.input_map", operation="tap_key",
                                          config={"key": "Space"})
                        assert tap["queued"], tap
                        detail = wait_for(lambda: player_call("game.input_map", operation="status")
                                          .get("last_mapped_key_down"), timeout=10)
                        assert detail["key"] == "Space" and detail["synthetic"], detail
                        assert not detail["blocked"], (detail, console)
                        wait_for(marker_is_active)
                        slot = wait_for(saved_checkpoint)
                        assert slot["scene_id"] == "relay", slot
                        print("PASS first Player process wrote the relay checkpoint", flush=True)
                    except Exception:
                        try:
                            player_call("game.delete_progress", slot="checkpoint")
                        except RtIpcError:
                            pass
                        raise

                with launched_player(moved):
                    wait_for_scene(moved / "scenes/start.rtp")
                    wait_for_menu("main")
                    try:
                        assert not marker_is_active()
                        player_call("hud.menu", action="continue")
                        wait_for_scene(moved / "scenes/levels/relay.rtp")
                        wait_for(marker_is_active)
                        wait_for_menu("gameplay")
                    finally:
                        player_call("game.delete_progress", slot="checkpoint")
            finally:
                (project / "source-start.held").rename(project / "start.rtp")
                (project / "levels/source-relay.held").rename(project / CATALOG["relay"])
            print("PASS Windows ZIP New Game, checkpoint and fresh Player Continue after relocation")
        finally:
            try:
                if created and previous:
                    studio.call("project.open", path=previous)
                elif created:
                    studio.call("project.new")
            finally:
                studio.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static", action="store_true", help="validate starter recipe data")
    parser.add_argument("--live", action="store_true",
                        help="package and run the release acceptance after the phase build")
    parser.add_argument("--package", type=Path, help="inspect a generated extract or staged catalog")
    args = parser.parse_args()
    if args.package:
        check_package(args.package.resolve())
        print("PASS portable packaged catalog")
    if args.static or not (args.live or args.package):
        check_template_source()
    if args.live:
        run_live()


if __name__ == "__main__":
    main()
