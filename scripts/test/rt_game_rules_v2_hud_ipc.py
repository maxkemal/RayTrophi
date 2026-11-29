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

        if started_playtest:
            client.try_call("game.playtest", operation="stop")

        assert delayed_ok, "delayed_done was not set"
        hud_now = client.call("hud.status")
        toasts = [t["text"] for t in hud_now.get("toasts", [])]
        assert "Skor: 35" in toasts, f"expected 'Skor: 35' in active HUD toasts, got {toasts}"

        # Direct hud.toast with {var} interpolation.
        toast_res = client.call("hud.toast", text="Final: {score}", duration_s=1.5)
        assert toast_res["formatted_text"] == "Final: 35"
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
