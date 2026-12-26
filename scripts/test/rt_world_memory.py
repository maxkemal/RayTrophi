#!/usr/bin/env python3
"""Living World T2 IPC verification: world.record_change / world.changes memory contract.

Follows frozen contract in docs/dev/LIVING_WORLD_WORK_PACKAGES.md §3.2.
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

    def check(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, ok, detail))

    try:
        ipc = RtIpc()
        test_key = {
            "source": "00000000deadbeef",
            "cell": [1, -2],
            "candidate": 7,
        }
        before = ipc.call("world.changes", source=test_key["source"])
        rev0 = int(before.get("revision", 0))
        check("changes_initial", isinstance(before.get("items"), list), f"rev={rev0}")

        rec = ipc.call("world.record_change", key=test_key, kind="removed", restore_seconds=3600.0)
        rev1 = int(rec.get("revision", 0))
        check("record_bumps_revision", rev1 > rev0, f"{rev0} -> {rev1}")

        after = ipc.call("world.changes", source=test_key["source"])
        items = after.get("items", [])
        found = any(
            it.get("key", {}).get("source") == test_key["source"]
            and it.get("key", {}).get("candidate") == test_key["candidate"]
            and it.get("kind") == "removed"
            and it.get("holds") is True
            for it in items
        )
        check("recorded_change_holds", found, f"count={len(items)}")

    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            ipc.close()

    print("\n=== T2 rt_world_memory.py ===")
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
