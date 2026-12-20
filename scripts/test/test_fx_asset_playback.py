"""External IPC acceptance for an already open, disposable F12 Studio project."""
import argparse
from pathlib import Path
import sys
import time

from rt_ipc import RtIpc
from test_transient_vfx_ipc import preview_center

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vfx"))
from fx_asset import inspect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--folder", default="fx", help="project-relative clip folder under fx")
    args = parser.parse_args()
    project = args.project.resolve(strict=True)
    client = RtIpc()
    started = False
    try:
        current = client.call("project.path")
        current = current.get("path") if isinstance(current, dict) else current
        if not current or Path(current).resolve() != project:
            raise RuntimeError("open the requested disposable copy first")

        def effects(op, **cfg):
            return client.call("game.effects", operation=op, config=cfg)

        before = effects("status")
        if before["vfx"]["active"]:
            raise RuntimeError("wait for existing effects to finish first")
        folder = (project.parent / args.folder).resolve(strict=True)
        folder.relative_to((project.parent / "fx").resolve(strict=True))
        clips = sorted(folder.glob("*.rtvfx"))
        if not clips:
            raise RuntimeError("no project clips")
        for path in clips:
            name = path.relative_to(project.parent).as_posix()
            local = inspect(path)
            meta = effects("asset_info", cache_asset=name)
            assert meta["crc32"] == local["crc32"] and meta["kind"] == local["kind"]
            assert meta["format"] == local["format"]
            action = dict(type="vfx.spawn", kind=meta["kind"], cache_asset=name,
                          playback="cache", duration_s=4., radius=.65,
                          position=preview_center(client))
            started = True
            effects("preview", action=action)
            effects("preview", action=action)
            assert effects("asset_reload", cache_asset=name)["updated"] == 2
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                state = effects("status")["vfx"]
                pool = state["assets"]
                if pool.get("issue"):
                    raise RuntimeError(pool)
                if pool.get("draws") == 2 and len(state["active"]) == 2:
                    assert all(fx["asset_crc32"] == local["crc32"] for fx in state["active"])
                    print(name, pool)
                    break
                time.sleep(.05)
            else:
                raise RuntimeError(f"no simultaneous file draws for {name}")
            effects("stop_preview")
            started = False
        assert effects("status")["authored"] == before["authored"]
    finally:
        try:
            if started:
                effects("stop_preview")
        finally:
            client.close()


if __name__ == "__main__":
    main()
