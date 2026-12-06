"""Windows acceptance. Run externally against a dedicated open Studio test session.

Creates and reopens throwaway RTPs, and launches Player. --zip also packages to
an isolated output and tests an extracted ZIP with the source folder hidden.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time
import zipfile

from rt_ipc import PLAYER_PIPE_NAME, RtIpc, RtIpcError


REPO = Path(__file__).resolve().parents[2]
SOURCE = 'function on_tick(dt)\n  log("build_profile_probe")\nend'


def wait_for(probe, seconds=75):
    deadline = time.monotonic() + seconds
    last = None
    while time.monotonic() < deadline:
        try:
            result = probe()
            if result:
                return result
        except RtIpcError as exc:
            last = exc
        time.sleep(0.25)
    raise AssertionError(f"Timed out waiting for acceptance check. Last IPC error: {last}")


def player_call(method, **params):
    client = RtIpc(PLAYER_PIPE_NAME)
    try:
        return client.call(method, **params)
    finally:
        client.close()


def stop_preview(pid):
    subprocess.run(
        ["taskkill", "/pid", str(pid)], check=False, capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def check_player(first, second):
    wait_for(lambda: Path(player_call("project.path")).resolve() == first)
    wait_for(lambda: "build_profile_probe" in player_call("game.script").get("log", []))
    player_call("game.post_event", event={"type": "game.win"})
    wait_for(lambda: Path(player_call("project.path")).resolve() == second)
    wait_for(lambda: not player_call("game.script")["loaded"])


def check_zip(root, source, profile):
    package = root / "package"
    request = json.dumps(dict(profile, root=str(source)), ensure_ascii=True)
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(REPO / "scripts/package_player.ps1"), "-ReadProfileRequest",
         "-Zip", "-OutDir", str(package)],
        input=request, text=True, cwd=REPO, check=True, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    extracted = root / "extracted"
    with zipfile.ZipFile(package.with_suffix(".zip")) as archive:
        archive.extractall(extracted)
    assert source.resolve().parent == root and source.is_dir(), source
    hidden = source.with_name("source-offline")
    source.rename(hidden)
    try:
        process = subprocess.Popen([extracted / "RayTrophiPlayer.exe"], cwd=extracted)
        try:
            check_player(*(extracted / "scenes" / scene for scene in profile["scenes"]))
        finally:
            stop_preview(process.pid)
            process.wait(timeout=20)
    finally:
        hidden.rename(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    capture = REPO / "docs/dev/.captures"
    capture.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="windows-build-profile-", dir=capture) as temp:
        root = Path(temp).resolve()
        source = root / "source"
        (source / "levels").mkdir(parents=True)
        first = source / "start.rtp"
        second = source / "levels" / "second.rtp"
        profile = {"title": "Windows Profile's Test", "version": "1.2.3",
                   "scenes": ["start.rtp", "levels/second.rtp"]}
        studio = RtIpc()
        try:
            def build(operation, **settings):
                return studio.call("game.build_package", config={"operation": operation, **settings})

            studio.call("project.new")
            studio.call("project.save", path=str(second))
            studio.call("project.new")
            studio.call("project.save", path=str(first))
            studio.call("game.script", operation="load", config={"source": SOURCE})
            ok, _ = studio.try_call("game.script", operation="load",
                                    config={"source": "no_such_initializer()"})
            assert not ok
            assert studio.call("game.script")["source"] == SOURCE
            studio.call("game.rules_v2", operation="configure", config={"rules": [{
                "id": "advance",
                "when": {"type": "event", "event": "game.win"},
                "actions": [{"type": "scene.load", "path": "levels/second.rtp"}],
            }]})
            build("configure", profile=profile)
            studio.call("project.save")
            design = json.loads(first.read_text(encoding="utf-8-sig"))["game_design"]
            assert design["gameplay_script"] == {"source": SOURCE, "enabled": True}, design
            assert design["windows_build_profile"] == profile, design
            studio.call("project.open", path=str(second))
            wait_for(lambda: not studio.call("game.script")["loaded"])
            assert build("status")["profile"] is None
            studio.call("project.open", path=str(first))
            wait_for(lambda: studio.call("game.script")["source"] == SOURCE)
            assert build("status")["profile"] == profile
            print("PASS Studio RTP round trip and transactional script load", flush=True)
            assert build("preflight")["state"] == "running"

            def finished():
                result = build("status")
                return result if result["state"] != "running" else None

            result = wait_for(finished)
            assert result["state"] == "succeeded", result
            preview = build("test")
            try:
                check_player(first, second)
            finally:
                stop_preview(preview["pid"])
            print("PASS Studio preflight, Player launch, script and scene transition", flush=True)
            if args.zip:
                check_zip(root, source, profile)
                print("PASS extracted ZIP starts and transitions with source offline", flush=True)
        finally:
            studio.try_call("project.new")
            studio.close()


if __name__ == "__main__":
    main()
