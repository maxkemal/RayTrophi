"""Acceptance probe for the player-menu HUD template and safe-area contract.

Run this from a separate terminal while the target is open, preferably on a
disposable project::

    python -B scripts/test/rt_hud_menu_ipc.py --exercise-disposable --roundtrip <new RTP>
    python -B scripts/test/rt_hud_menu_ipc.py --player --scene <new RTP>

``--roundtrip`` is Studio-only and deliberately leaves the supplied RTP for a
subsequent Player invocation.  The probe never launches an application or
builds a target.
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt_ipc


PAGES = {"main", "pause", "settings", "gameplay"}


def expect_error(client: rt_ipc.RtIpc, method: str, **params) -> str:
    ok, result = client.try_call(method, **params)
    assert not ok, f"{method} unexpectedly succeeded: {result}"
    return str(result)


def authored_fingerprint(snapshot: dict) -> list:
    return copy.deepcopy(snapshot.get("widgets", []))


def assert_menu(result: dict, page: str, gameplay_hud: bool | None = None) -> None:
    menu = result.get("menu")
    assert isinstance(menu, dict), result
    assert menu.get("page") == page, result
    assert menu.get("page") in PAGES, result
    if gameplay_hud is not None:
        assert menu.get("gameplay_hud") is gameplay_hud, result


def assert_safe_preview(result: dict, canvas: tuple[float, float], insets: tuple[float, ...]) -> None:
    widgets = result.get("widgets")
    preview = result.get("preview")
    assert isinstance(widgets, list) and widgets, result
    assert isinstance(preview, list) and preview, result
    assert {w.get("id") for w in widgets} >= {row.get("id") for row in preview}, result

    left, top, right, bottom = [max(value, canvas[i % 2] * 0.05)
                                for i, value in enumerate(insets)]
    expected = (left, top, canvas[0] - left - right, canvas[1] - top - bottom)
    assert all(abs(value - want) < 0.001 for value, want in
               zip(result["safe_rect"], expected, strict=True)), result["safe_rect"]
    safe = (left, top, canvas[0] - right, canvas[1] - bottom)
    for row in preview:
        rect = row.get("rect")
        assert isinstance(rect, list) and len(rect) == 4, row
        assert all(isinstance(value, (int, float)) and math.isfinite(value)
                   for value in rect), row
        x, y, width, height = map(float, rect)
        expected_inside = (x >= safe[0] - 0.001 and y >= safe[1] - 0.001
                           and x + width <= safe[2] + 0.001
                           and y + height <= safe[3] + 0.001)
        assert row.get("inside_safe_area") is expected_inside, (row, safe)
        assert isinstance(row.get("visible"), bool), row

    opted = [w for w in widgets if w.get("safe_area")]
    assert opted, "player_menu template must contain safe-area opt-in widgets"
    assert all(w.get("menu_page") in PAGES for w in widgets if "menu_page" in w), widgets


def run(client: rt_ipc.RtIpc, *, player: bool, roundtrip: str | None) -> None:
    before = client.call("hud.status")
    before_fp = authored_fingerprint(before)

    if not player:
        client.call("hud.apply_template", template="player_menu")
    after = client.call("hud.status")
    after_fp = authored_fingerprint(after)
    if not player:
        assert after_fp != before_fp, "player_menu template did not append widgets"
    widgets = after.get("widgets", [])
    ids = [widget.get("id") for widget in widgets]
    assert len(ids) == len(set(ids)) and ids, widgets
    assert any(widget.get("menu_page") in PAGES for widget in widgets), widgets
    assert any(widget.get("safe_area") for widget in widgets), widgets
    assert_menu(after, "main", True)

    if not player:
        expect_error(client, "hud.apply_template", template="player_menu")
        expect_error(client, "hud.apply_template", template="not_a_template")
        assert authored_fingerprint(client.call("hud.status")) == after_fp
        print("[PASS] template appended; duplicate and invalid templates leave widgets unchanged")

    for canvas, insets, page, expected in (
        ((1280, 720), (126, 0, 0, 0), "main", "menu_start"),
        ((360, 780), (0, 85, 0, 0), "settings", "menu_toggle_hud"),
        ((1024, 768), (0, 0, 0, 0), "pause", "menu_resume"),
    ):
        preview = client.call("hud.status", canvas_size=canvas, safe_insets=insets, menu_page=page)
        assert_safe_preview(preview, canvas, insets)
        assert_menu(preview, "main", True)
        visible = {row["id"] for row in preview["preview"] if row["visible"]}
        assert expected in visible and len(visible) == 3, (page, visible)
    expect_error(client, "hud.status", canvas_size=[640, 360], safe_insets=[0, -1, 0, 0])
    print("[PASS] safe-area preview geometry and page metadata")

    # Runtime menu actions are deliberately exercised through the same IPC
    # endpoint used by the Player and Studio UI callbacks.
    assert_menu(client.call("hud.menu", action="start"), "gameplay")
    paused = client.call("hud.menu", action="pause")
    assert_menu(paused, "pause")
    assert_menu(client.call("hud.menu", action="settings"), "settings")
    assert_menu(client.call("hud.menu", action="toggle_hud"), "settings", False)
    assert_menu(client.call("hud.menu", action="back"), "pause", False)
    assert_menu(client.call("hud.menu", action="resume"), "gameplay", False)
    expect_error(client, "hud.menu", action="invalid")
    print("[PASS] start/pause/settings/back/resume/toggle_hud menu state")

    if not player:
        client.call("undo")
        undone = client.call("hud.status")
        assert authored_fingerprint(undone) == before_fp, undone
        assert_menu(undone, "gameplay", True)
        client.call("redo")
        redone = client.call("hud.status")
        assert authored_fingerprint(redone) == after_fp, redone
        print("[PASS] template undo/redo")

    if roundtrip:
        assert not player, "--roundtrip is Studio-only"
        if not client.call("scene.list_objects"):
            client.call("blueprint.apply", document={"version": 1, "meshes": [{
                "name": "hud_test_triangle",
                "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                "indices": [0, 1, 2],
            }]})
        client.call("project.save", path=str(Path(roundtrip).resolve()))
        client.call("project.new")
        reloaded = open_fixture(client, Path(roundtrip).resolve())
        assert authored_fingerprint(reloaded) == after_fp, reloaded
        assert_menu(reloaded, "main", True)
        print(f"[PASS] Studio RTP save/reload: {roundtrip}")


def open_fixture(client: rt_ipc.RtIpc, scene: Path) -> dict:
    client.call("project.open", path=str(scene))
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        status = client.call("hud.status")
        path = client.call("project.path")
        if path and Path(path).resolve() == scene and status["menu"]["page"] == "main":
            return status
        time.sleep(0.2)
    raise AssertionError(f"HUD template not loaded from {scene}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true", help="target RayTrophiPlayer")
    parser.add_argument("--roundtrip", help="Studio RTP output path for save/reload")
    parser.add_argument("--scene", type=Path, help="RTP written by the Studio probe")
    parser.add_argument("--exercise-disposable", action="store_true")
    args = parser.parse_args()
    if args.player and (args.roundtrip or not args.scene):
        parser.error("Player requires --scene; --roundtrip is Studio-only")
    if not args.player and (args.scene or not args.exercise_disposable):
        parser.error("Studio requires --exercise-disposable")
    if args.roundtrip and (Path(args.roundtrip).suffix != ".rtp" or Path(args.roundtrip).exists()):
        parser.error("choose a new .rtp output path")

    pipe = rt_ipc.PLAYER_PIPE_NAME if args.player else rt_ipc.PIPE_NAME
    client = rt_ipc.RtIpc(pipe_name=pipe)
    try:
        if args.player:
            open_fixture(client, args.scene.resolve())
        else:
            assert not client.call("hud.status")["widgets"], "open a disposable blank Studio project"
            client.call("hud.set_widget", widget={
                "id": "legacy_overlay", "type": "text", "text": "Existing HUD",
            })
        run(client, player=args.player, roundtrip=args.roundtrip)
        print("ALL HUD MENU IPC CHECKS PASSED")
        return 0
    except Exception as exc:  # noqa: BLE001 - acceptance probe reports one failure
        print(f"[FAIL] {exc}")
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
