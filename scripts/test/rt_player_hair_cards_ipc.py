"""Verify Player hair-cards fallback and hair-without-cards rejection via IPC."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import time
from rt_ipc import PLAYER_PIPE_NAME, RtIpc, RtIpcError  # noqa: E402
from rt_player_scene_ipc import check_image, check_player, runtime  # noqa: E402


def _wait_frames(ipc: RtIpc, revision: int, min_render_calls: int = 2, timeout: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout
    latest = None
    while time.monotonic() < deadline:
        latest = runtime(ipc)
        assert not latest["device_lost"], latest
        assert not latest["error"], latest
        if (
            latest["scene_revision"] == revision
            and latest["scene_ready"]
            and latest["frame_scene_revision"] == revision
            and latest["frame_available"]
            and latest["render_calls"] >= min_render_calls
            and latest["visible_triangles"] > 0
        ):
            return latest
        time.sleep(0.05)
    raise AssertionError(f"Player did not produce {min_render_calls} frames: {latest}")


def run(cards_project: Path, hair_only_project: Path | None = None) -> None:
    check_player()
    ipc = RtIpc(pipe_name=PLAYER_PIPE_NAME)
    capture_before = ipc.call("viewport.status")["capture_enabled"]
    try:
        ipc.call("viewport.capture", enabled=True)
        before = runtime(ipc)

        # 1. Project with baked _HairCards + hair runtime opens cleanly.
        ipc.call("project.open", path=str(cards_project))
        # Pause skeletal playback if active, then verify by frame count instead of render_pending.
        ok_chars, chars = ipc.try_call("anim.characters")
        for ch in (chars if ok_chars and isinstance(chars, list) else []):
            if isinstance(ch, dict) and "name" in ch:
                ipc.try_call("anim.pause", character=ch["name"])
        opened = _wait_frames(ipc, before["scene_revision"] + 1, min_render_calls=2)
        assert opened["flat_meshes"] > 0 and opened["triangles"] > 0, opened
        check_image(ipc)

        # 2. Project with hair runtime and no _HairCards is rejected without clearing scene.
        if hair_only_project is not None:
            try:
                ipc.call("project.open", path=str(hair_only_project))
            except RtIpcError as err:
                assert "unsupported_in_player_scene: hair runtime" in str(err), str(err)
            else:
                raise AssertionError("Player accepted hair-only project without _HairCards")
        else:
            captures = Path(__file__).resolve().parents[2] / "docs/dev/.captures"
            captures.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=captures, prefix="player_hair_reject_") as d:
                bad = Path(d) / "hair_only.rtp"
                bad.write_text(json.dumps({"hair": {"grooms": {"g": {"guides": []}}}}), encoding="utf-8")
                try:
                    ipc.call("project.open", path=str(bad))
                except RtIpcError as err:
                    assert "unsupported_in_player_scene" in str(err), str(err)
        after = runtime(ipc)
        assert after["scene_revision"] == opened["scene_revision"], after
        print(json.dumps({"result": "PASS", "opened": opened}, ensure_ascii=False, indent=2))
    finally:
        ipc.call("viewport.capture", enabled=capture_before)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cards-project", type=Path, required=True)
    ap.add_argument("--hair-only-project", type=Path, default=None)
    args = ap.parse_args()
    run(args.cards_project, args.hair_only_project)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
