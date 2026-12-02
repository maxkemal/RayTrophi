"""Live IPC acceptance test for Game Engine v2 Phase 2.1 + 2.2:
GameBlackboard + EntityComponentRegistry + GameRulesV2 + HUDCanvas (hud.*).

Usage:
  python scripts/test/rt_game_rules_v2_hud_ipc.py
  python scripts/test/rt_game_rules_v2_hud_ipc.py --player
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt_ipc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true", help="Target RayTrophiPlayer pipe")
    args = parser.parse_args()

    pipe = rt_ipc.PLAYER_PIPE_NAME if args.player else rt_ipc.PIPE_NAME
    client = rt_ipc.RtIpc(pipe_name=pipe)

    try:
        # 1. Verify game.core registered actions, events, and interactable provider.
        modules = client.call("game.modules")
        action_types = {a["type"] for a in modules.get("actions", [])}
        event_types = {e["type"] for e in modules.get("events", [])}
        provider_kinds = {p["kind"] for p in modules.get("interaction_providers", [])}

        for req in ("var.set", "var.add", "timer.start", "entity.damage", "hud.toast", "game.win"):
            assert req in action_types, f"missing action: {req}"
        for req in ("interaction.use", "entity.damaged", "entity.died", "timer.fired", "hud.toast"):
            assert req in event_types, f"missing event: {req}"
        assert "interactable" in provider_kinds, f"missing interactable provider: {provider_kinds}"
        print("[PASS] game.modules registrations")

        # 2. Blackboard + Components + Rules v2 + delayed action.
        client.call("game.blackboard", operation="clear", config={"scope": "scene"})
        client.call("game.blackboard", operation="set",
                    config={"scope": "scene", "name": "score", "value": 10})
        client.call("game.blackboard", operation="set",
                    config={"scope": "scene", "name": "show_hud", "value": True})
        client.call("game.components", operation="set", config={
            "entity": "test_crate",
            "components": {
                "health": {"current": 50.0, "max": 100.0},
                "tags": ["breakable"],
            },
        })
        client.call("game.rules_v2", operation="configure", config={
            "rules": [
                {
                    "id": "score_and_toast",
                    "when": {
                        "type": "all",
                        "conditions": [
                            {"type": "event", "event": "interaction.use", "target": "test_crate"},
                            {"type": "var", "scope": "scene", "name": "score", "op": ">=", "value": 10},
                            {"type": "has_tag", "entity": "$target", "tag": "breakable"},
                        ],
                    },
                    "actions": [
                        {"type": "var.add", "scope": "scene", "name": "score", "delta": 25},
                        {"type": "hud.toast", "text": "Skor: {score}", "duration_s": 2.5},
                        {"type": "var.set", "scope": "scene", "name": "delayed_done", "value": True, "delay_ms": 150},
                    ],
                }
            ]
        })

        # 3. HUDCanvas widgets: Text, ProgressBar, Crosshair, Toast, Button.
        hud_snap = client.call("hud.configure", widgets=[
            {
                "id": "score_label",
                "type": "text",
                "anchor": "top_left",
                "offset": [20, 20],
                "size": [220, 36],
                "text": "Skor: {score}",
                "visible_expr": "show_hud",
            },
            {
                "id": "score_bar",
                "type": "progress_bar",
                "anchor": "top_center",
                "offset": [0, 20],
                "size": [260, 24],
                "value_var": "score",
                "max_value": 100,
                "text": "{score}/100",
            },
            {
                "id": "use_btn",
                "type": "button",
                "anchor": "bottom_right",
                "offset": [-20, -20],
                "size": [140, 44],
                "text": "Use",
                "event_type": "interaction.use",
                "event_target": "test_crate",
            },
        ])
        assert hud_snap["count"] == 3, f"expected 3 widgets, got {hud_snap}"

        # Add a crosshair widget dynamically, then remove it.
        hud_snap = client.call("hud.set_widget",
                               id="aim_dot", type="crosshair", anchor="center",
                               offset=[0, 0], size=[24, 24])
        assert hud_snap["count"] == 4
        rem = client.call("hud.remove_widget", id="aim_dot")
        assert rem["removed"] is True and rem["count"] == 3
        print("[PASS] hud.configure / set_widget / remove_widget")

        # 3b. Read-only canvas preview: live Blackboard bindings, anchored geometry,
        # and a draft widget must not mutate the authored HUD.
        client.call("game.blackboard", operation="set",
                    config={"scope": "scene", "name": "__hud_probe_value", "value": 25})
        client.call("game.blackboard", operation="set",
                    config={"scope": "scene", "name": "__hud_probe_max", "value": 100})
        client.call("game.blackboard", operation="set",
                    config={"scope": "scene", "name": "__hud_probe_visible", "value": True})
        authored_before_preview = client.call("hud.status")
        draft = {
            "id": "__hud_preview_probe",
            "type": "progress_bar",
            "anchor": "bottom_right",
            "offset": [-10, -20],
            "size": [100, 40],
            "text": "Value {scene:__hud_probe_value}",
            "visible_expr": "scene:__hud_probe_visible",
            "value_var": "scene:__hud_probe_value",
            "max_var": "scene:__hud_probe_max",
        }
        preview = client.call("hud.status", canvas_size=[800, 600], widget=draft)
        row = next(item for item in preview["preview"] if item["id"] == draft["id"])
        assert row["rect"] == [690.0, 540.0, 100.0, 40.0], row
        assert row["visible"] is True and row["text"] == "Value 25", row
        assert row["fraction"] == 0.25, row
        assert client.call("hud.status")["revision"] == authored_before_preview["revision"]

        # 3c. Read-only authored toast message effects: the preview exposes a
        # deterministic pose at an explicit elapsed time without mutating HUD state.
        message_draft = {
            "id": "__hud_message_preview",
            "type": "toast",
            "anchor": "top_center",
            "offset": [0, 24],
            "size": [320, 48],
            "text_align": "center",
            "text_wrap": True,
            "message": {
                "fade_in_s": 0.5,
                "fade_out_s": 0.5,
                "slide_y": 24.0,
                "entry_scale": 1.2,
            },
        }
        message_before = client.call("hud.status")
        message_start = client.call("hud.status", canvas_size=[960, 540],
                                    widget=message_draft, message_time_s=0.0)
        message_mid = client.call("hud.status", canvas_size=[960, 540],
                                  widget=message_draft, message_time_s=1.5)
        message_exit = client.call("hud.status", canvas_size=[960, 540],
                                   widget=message_draft, message_time_s=3.0)
        start_row = next(item for item in message_start["preview"]
                         if item["id"] == message_draft["id"])
        mid_row = next(item for item in message_mid["preview"]
                       if item["id"] == message_draft["id"])
        exit_row = next(item for item in message_exit["preview"]
                        if item["id"] == message_draft["id"])
        start_pose = start_row["message_pose"]
        assert start_pose["opacity"] == 0.0 and start_pose["slide_y"] == 24.0, start_row
        assert abs(start_pose["scale"] - 1.2) < 1e-6, start_row
        assert mid_row["message_pose"] == {
            "opacity": 1.0,
            "slide_y": 0.0,
            "scale": 1.0,
        }, mid_row
        assert exit_row["message_pose"] == {
            "opacity": 0.0,
            "slide_y": -24.0,
            "scale": 1.0,
        }, exit_row
        assert client.call("hud.status")["revision"] == message_before["revision"]

        for bad_message in (
            {"message": []},
            {"message": {"fade_in_s": -0.1}},
            {"message": {"fade_out_s": "slow"}},
            {"message": {"slide_y": "24"}},
            {"message": {"entry_scale": 0.0}},
        ):
            bad_draft = {**message_draft, **bad_message}
            try:
                client.call("hud.status", canvas_size=[960, 540], widget=bad_draft,
                            message_time_s=1.5)
            except rt_ipc.RtIpcError:
                pass
            else:
                raise AssertionError(f"accepted invalid HUD message config: {bad_draft}")
        assert client.call("hud.status")["revision"] == message_before["revision"]
        saved_messages = client.call("hud.set_widget", widget=message_draft)["widgets"]
        saved_message = next(w for w in saved_messages if w["id"] == message_draft["id"])
        assert saved_message["text_align"] == "center" and saved_message["text_wrap"] is True
        assert abs(saved_message["message"]["entry_scale"] - 1.2) < 1e-6, saved_message
        assert client.call("hud.remove_widget", id=message_draft["id"])["removed"] is True
        authored_before_preview = client.call("hud.status")
        print("[PASS] HUD toast message pose preview, timing and draft isolation")

        client.call("game.blackboard", operation="set",
                    config={"scope": "scene", "name": "__hud_probe_value", "value": 75})
        client.call("game.blackboard", operation="set",
                    config={"scope": "scene", "name": "__hud_probe_visible", "value": False})
        client.call("game.blackboard", operation="set",
                    config={"scope": "scene", "name": "__hud_probe_max", "value": 150})
        updated = client.call("hud.status", canvas_size=[400, 300], widget=draft)
        row = next(item for item in updated["preview"] if item["id"] == draft["id"])
        assert row["rect"] == [290.0, 240.0, 100.0, 40.0], row
        assert row["visible"] is False and row["text"] == "Value 75", row
        assert row["fraction"] == 0.5, row

        for bad in (
            {"canvas_size": [0, 600]},
            {"canvas_size": [800, -1]},
            {"canvas_size": [800]},
            {"canvas_size": [800, 600], "message_time_s": -0.01},
            {"canvas_size": [800, 600], "message_time_s": 3.01},
            {"message_time_s": 1.0},
            {"canvas_size": [800, 600], "widget": {"id": "bad", "type": "text",
                                                       "size": [0, 20]}},
        ):
            try:
                client.call("hud.status", **bad)
            except rt_ipc.RtIpcError:
                pass
            else:
                raise AssertionError(f"accepted invalid HUD preview request: {bad}")
        assert client.call("hud.status")["revision"] == authored_before_preview["revision"]
        client.call("hud.set_widget", widget=draft)
        resized = {**draft, "size": [140, 50], "offset": [30, -20]}
        proposed = client.call("hud.status", canvas_size=[400, 300], widget=resized)
        rows = [item for item in proposed["preview"] if item["id"] == draft["id"]]
        assert len(rows) == 1 and rows[0]["rect"] == [290, 230, 140, 50], rows
        saved = next(item for item in proposed["widgets"] if item["id"] == draft["id"])
        assert saved["size"] == draft["size"] and saved["offset"] == draft["offset"], saved
        client.call("hud.set_widget", widget=resized)
        committed = client.call("hud.status", canvas_size=[400, 300])
        row = next(item for item in committed["preview"] if item["id"] == draft["id"])
        assert row["rect"] == rows[0]["rect"], row
        client.call("hud.remove_widget", id=draft["id"])
        print("[PASS] HUD live bindings, anchored resize, draft isolation and validation")

        # 4. Trigger Rules v2 -> verify Blackboard update + HUDCanvas toast push + delayed action.
        # Note: in Studio, Rules v2 ticks when live simulation mode / playtest is active.
        if not args.player:
            pt = client.call("game.playtest", operation="status")
            started_playtest = False
            if not pt.get("active", False):
                ok_pt, _ = client.try_call("game.playtest", operation="start")
                started_playtest = ok_pt
        else:
            started_playtest = False

        client.call("game.post_event",
                    event={"type": "interaction.use", "target": "test_crate", "value": 1.0})
        deadline = time.monotonic() + 3.0
        delayed_ok = False
        while time.monotonic() < deadline:
            time.sleep(0.05)
            res = client.call("game.blackboard", operation="get",
                              config={"scope": "scene", "name": "delayed_done"})
            if res.get("exists") and res.get("value") is True:
                delayed_ok = True
                break

        # Read runtime HUD state BEFORE stopping: Playtest Stop restores the scene and
        # clears runtime toasts (PlaytestSnapshot), like any engine's play mode.
        hud_now = client.call("hud.status")
        toasts = [t["text"] for t in hud_now.get("toasts", [])]

        if started_playtest:
            client.try_call("game.playtest", operation="stop")

        assert delayed_ok, "delayed_done was not set"
        assert "Skor: 35" in toasts, f"expected 'Skor: 35' in active HUD toasts, got {toasts}"

        # Direct hud.toast with {var} interpolation.
        toast_res = client.call("hud.toast", text="Final: {score}", duration_s=1.5)
        # Studio: Stop restored the Blackboard to its pre-play value (10).
        # Player: no playtest was started, the rule's +25 stays (35).
        expected_score = 10 if started_playtest else 35
        assert toast_res["formatted_text"] == f"Final: {expected_score}", toast_res
        print(f"[PASS] Rules v2 + HUDCanvas toast integration: {toasts}")

        # Cleanup
        client.call("hud.clear")
        client.call("game.rules_v2", operation="clear", config={})
        client.call("game.components", operation="clear", config={})
        client.call("game.blackboard", operation="clear", config={"scope": "scene"})
        print("ALL PHASE 2.1 + 2.2 CHECKS PASSED")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
