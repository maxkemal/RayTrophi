"""Live IPC acceptance test: authored game-design edits (HUD, Rules v2,
components, variables) are covered by undo/redo.

Run on an EMPTY project (it clears HUD/rules/components first).
Usage: python scripts/test/rt_game_design_undo_ipc.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt_ipc


def hud_ids(client):
    snap = client.call("hud.status")
    widgets = snap.get("widgets", [])
    return {w.get("id") for w in widgets}


def main() -> int:
    client = rt_ipc.RtIpc()
    try:
        client.call("hud.clear")
        client.call("game.rules_v2", operation="clear", config={})
        client.call("game.components", operation="clear", config={})

        # --- HUD ---
        base = hud_ids(client)
        client.call("hud.set_widget", id="undo_probe", type="crosshair", anchor="center",
                    offset=[0, 0], size=[24, 24])
        assert "undo_probe" in hud_ids(client), "set_widget did not add the widget"
        desc = client.call("undo_description")
        assert "HUD" in str(desc), f"undo description should name the HUD edit: {desc}"
        client.call("undo")
        assert hud_ids(client) == base, "undo did not remove the HUD widget"
        client.call("redo")
        assert "undo_probe" in hud_ids(client), "redo did not restore the HUD widget"
        client.call("undo")
        print("[PASS] hud.set_widget undo/redo")

        # --- Rules v2 ---
        rule_a = [{"id": "rule_a", "when": {"type": "event", "event": "interaction.use"},
                   "actions": [{"type": "var.add", "scope": "scene", "name": "n", "delta": 1}]}]
        rule_b = [{"id": "rule_b", "when": {"type": "event", "event": "interaction.use"},
                   "actions": [{"type": "var.add", "scope": "scene", "name": "n", "delta": 2}]}]

        def rule_ids():
            snap = client.call("game.rules_v2", operation="status", config={})
            return {r.get("id") for r in snap.get("rules", [])}

        client.call("game.rules_v2", operation="configure", config={"rules": rule_a})
        assert rule_ids() == {"rule_a"}
        client.call("game.rules_v2", operation="configure", config={"rules": rule_b})
        assert rule_ids() == {"rule_b"}
        client.call("undo")
        assert rule_ids() == {"rule_a"}, f"undo should restore old rules: {rule_ids()}"
        client.call("redo")
        assert rule_ids() == {"rule_b"}
        client.call("undo")
        client.call("undo")
        assert rule_ids() == set(), "second undo should return to no rules"
        print("[PASS] game.rules_v2 configure undo/redo")

        # --- Components ---
        def authored():
            return client.call("game.components", operation="authored.status", config={})["entities"]

        client.call("game.components", operation="authored.patch", config={
            "entities": {"undo_crate": {"health": {"current": 5.0, "max": 10.0}}}})
        assert "undo_crate" in authored()
        client.call("undo")
        assert "undo_crate" not in authored(), "undo did not remove authored entity"
        client.call("redo")
        assert "undo_crate" in authored(), "redo did not restore authored entity"
        client.call("undo")
        print("[PASS] game.components authored.patch undo/redo")

        # --- Runtime changes must NOT create history entries ---
        before = client.call("undo_description")
        client.call("game.blackboard", operation="set",
                    config={"scope": "scene", "name": "runtime_only", "value": 1})
        client.call("hud.toast", text="runtime toast", duration_s=0.5)
        assert client.call("undo_description") == before, "runtime change recorded in history"
        print("[PASS] runtime changes stay out of history")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
