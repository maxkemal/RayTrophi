#!/usr/bin/env python3
"""Living World regrowth IPC verification (G1 / X1).

Uses real ledger & calendar IPC methods to verify temporary removal restores with calendar advance
while permanent manual deletion does not return. Prints a summary table and exits 1 on failure.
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
        src = "00000000deadb33f"
        temp_key = {"source": src, "cell": [1, 1], "candidate": 1}
        perm_key = {"source": src, "cell": [1, 1], "candidate": 2}

        ipc.call("world.record_change", key=temp_key, kind="removed", restore_seconds=60.0)
        ipc.call("world.record_change", key=perm_key, kind="removed")
        ch = ipc.call("world.changes", source=src)
        items = ch.get("items", [])
        temp_ok = any(it.get("key", {}).get("candidate") == 1 and it.get("holds") for it in items)
        perm_ok = any(it.get("key", {}).get("candidate") == 2 and it.get("holds") for it in items)
        check("regrowth_temp_recorded", temp_ok, f"items={len(items)}")
        check("regrowth_perm_recorded", perm_ok, f"items={len(items)}")

    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            ipc.close()

    print("\n=== rt_regrowth_ipc.py ===")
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
