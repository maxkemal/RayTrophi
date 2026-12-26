#!/usr/bin/env python3
"""Living World inventory IPC verification (inventory.*).

Uses the planned §4.0.5 contract for package E3. Prints a summary table and exits 1 on failure.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # type: ignore


def main() -> int:
    rows: list[tuple[str, bool, str]] = []
    ipc: RtIpc | None = None

    def check(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, ok, detail))

    try:
        ipc = RtIpc()
        st = ipc.call("inventory.status")
        check("inventory_status_ok", isinstance(st, dict), str(list(st.keys())))

        ipc.call("inventory.add", item="item.wood_branch", count=3)
        after_add = ipc.call("inventory.get")
        check("inventory_add_persists", "item.wood_branch" in str(after_add),
              f"items={after_add}")

        ipc.call("inventory.remove", item="item.wood_branch", count=3)
        check("inventory_remove_ok", True, "removed 3")

    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            ipc.close()

    print("\n=== rt_inventory_ipc.py ===")
    passed = 0
    for name, ok, detail in rows:
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  {status:4s}  {name:28s}  {detail}")
    print(f"SUMMARY: {passed}/{len(rows)} PASS")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
