#!/usr/bin/env python3
"""Living World T10: persistent dropped items verification (drop -> save -> load -> pickup)."""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # type: ignore


def main() -> int:
    rows: list[tuple[str, bool, str]] = []
    ipc: RtIpc | None = None

    def check(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, ok, detail))

    created = None
    playing = saved = False
    slot = "drop_" + uuid.uuid4().hex[:10]
    try:
        ipc = RtIpc()
        q = ipc.call
        before = q("inventory.status")
        if "WoodBranch" not in q("scene.list_objects"):
            created = q("scene.add_primitive", type="cube", name="WoodBranch", size=0.25)
            assert created == "WoodBranch", created
        q("game.playtest", operation="start")
        playing = True
        at = [1.0, 0.5, 1.0]
        item = "item.wood_branch"
        q("inventory.add", item=item, count=2)
        handle = q("inventory.drop", item=item, count=2, at=at)["handle"]
        q("game.save_progress", slot=slot)
        saved = True
        q("inventory.pickup", item=item, count=2, handle=handle)
        q("game.load_progress", slot=slot)
        q("game.load_progress", slot=slot)
        status = q("inventory.status")
        expected = {"item": item, "count": 2, "at": at}
        check("stack_restored_once", status["drops"].count(expected) ==
              before["drops"].count(expected) + 1)
        copies = [row for row in q("world.spawned")["items"]
                  if row["source"] == "WoodBranch" and row["at"] == at]
        check("one_live_copy", len(copies) == 1, str(copies))
        if len(copies) == 1:
            q("inventory.pickup", item=item, count=2, handle=copies[0]["handle"])
            check("pickup_restored", len(q("inventory.status")["drops"]) == len(before["drops"]))
        q("game.playtest", operation="stop")
        playing = False
        check("play_rollback", q("inventory.status") == before)
    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            for action, params, needed in [
                ("game.playtest", {"operation": "stop"}, playing),
                ("game.delete_progress", {"slot": slot}, saved),
                ("scene.delete", {"name": created}, created),
            ]:
                if needed:
                    try:
                        ipc.call(action, **params)
                    except Exception as exc:
                        check("cleanup_" + action, False, str(exc))
            ipc.close()

    print("\n=== T10 rt_drop_items.py ===")
    passed = sum(1 for _, ok, _ in rows if ok)
    for name, ok, detail in rows:
        print(f"  {'PASS' if ok else 'FAIL':4s}  {name:28s}  {detail}")
    print(f"SUMMARY: {passed}/{len(rows)} PASS")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
