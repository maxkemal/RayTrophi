#!/usr/bin/env python3
"""Living World T4 IPC verification: entity.spawn / entity.despawn rules and progress save/load.

Follows real IPC method/field contracts verified against RtIpcMethodDescriptors.cpp (T5).
Prints a single summary table with N/N PASS and exits 1 on failure.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # type: ignore


def main() -> int:
    rows: list[tuple[str, bool, str]] = []
    ipc: RtIpc | None = None
    created_nodes: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, ok, detail))

    try:
        ipc = RtIpc()
        source_name = ipc.call("scene.add_primitive", type="cube", name="T4_SourceBox", size=1.0)
        created_nodes.append(source_name)
        ipc.call("scene.set_transform", name=source_name, translation=[30.0, 1.0, 30.0])

        manual_name = ipc.call("scene.add_primitive", type="cube", name="T4_ManualProp", size=1.0)
        created_nodes.append(manual_name)
        ipc.call("scene.set_transform", name=manual_name, translation=[2.0, 1.0, 0.0])

        before_nodes = ipc.call("scene.list_objects")
        before_spawned = ipc.call("world.spawned")
        baseline_handles = {
            item.get("handle") for item in before_spawned.get("items", [])
            if item.get("handle")
        }

        # Configure rules with entity.spawn (source form) and entity.despawn.
        ipc.call("game.session", operation="configure", config={
            "rules": [
                {
                    "id": "t4_spawn",
                    # timer.fired is registered by game.core; arbitrary event names
                    # are rejected before rules are installed.
                    "event": "timer.fired",
                    "action": {
                        "type": "entity.spawn",
                        "source": source_name,
                        "position": [0.0, 1.0, 0.0],
                    },
                },
                {
                    "id": "t4_despawn_manual",
                    "event": "timer.fired",
                    "action": {
                        "type": "entity.despawn",
                        "entity": manual_name,
                    },
                },
            ],
        })
        # Session configuration owns the rules; playtest owns the runtime
        # lifecycle and is what restores spawned objects on stop.
        ipc.call("game.playtest", operation="start")

        ipc.call("game.post_event", event={"type": "timer.fired"})
        mid_spawned = ipc.call("world.spawned")
        check("rule_spawn_active_during_play", mid_spawned.get("count", 0) >= 1,
              f"count={mid_spawned.get('count')}")

        # Stop playtest explicitly if active; events require registered/configured session rules.
        ipc.call("game.post_event", event={"type": "timer.fired", "target": manual_name})
        ipc.call("game.playtest", operation="stop")

        after_spawned = ipc.call("world.spawned")
        after_nodes = ipc.call("scene.list_objects")
        after_handles = {
            item.get("handle") for item in after_spawned.get("items", [])
            if item.get("handle")
        }
        check("rule_spawn_cleared_on_stop", after_handles == baseline_handles,
              f"before={len(baseline_handles)} after={len(after_handles)}")
        check("manual_object_preserved_on_stop", before_nodes == after_nodes,
              "scene.list_objects unchanged")

        # world.record_change survives progress save/load round-trip (slot, not path).
        test_key = {"source": "00000000cafebabe", "cell": [2, 3], "candidate": 11}
        ipc.call("world.record_change", key=test_key, kind="removed", restore_seconds=3600.0)
        ipc.call("game.save_progress", slot="t4_lw_test")
        ipc.call("game.load_progress", slot="t4_lw_test")
        changes = ipc.call("world.changes", source=test_key["source"])
        found = any(
            it.get("key", {}).get("source") == test_key["source"]
            and it.get("key", {}).get("candidate") == test_key["candidate"]
            for it in changes.get("items", [])
        )
        check("record_change_survives_progress", found, f"count={len(changes.get('items', []))}")

    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            try:
                ipc.call("game.playtest", operation="stop")
            except Exception:
                pass
            try:
                current = ipc.call("world.spawned")
                handles = [
                    item["handle"] for item in current.get("items", [])
                    if item.get("handle") and item["handle"] not in baseline_handles
                ]
                if handles:
                    ipc.call("world.despawn", handles=handles)
            except Exception:
                pass
            for n in reversed(created_nodes):
                try:
                    ipc.call("scene.delete", name=n)
                except Exception:
                    pass
            ipc.close()

    print("\n=== T4 rt_world_rules.py ===")
    passed = 0
    for name, ok, detail in rows:
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  {status:4s}  {name:32s}  {detail}")
    print(f"SUMMARY: {passed}/{len(rows)} PASS")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
