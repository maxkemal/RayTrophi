#!/usr/bin/env python3
"""Living World T10: fish IPC verification (planned §4.0.7 fauna.fish.* contract)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # type: ignore


def main() -> int:
    rows: list[tuple[str, bool, str]] = []
    ipc: RtIpc | None = None
    saved: dict | None = None
    lake = None
    started = False

    def check(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, ok, detail))

    try:
        ipc = RtIpc()
        saved = ipc.call("fauna.fish.get")
        ipc.call("game.playtest", operation="start")
        started = True
        if not ipc.call("water.list")["bodies"]:
            lake = ipc.call("water.create", name="LW_TestLake", kind="lake", preset="lake",
                            bounds_min=[-40, -6, -40], bounds_max=[40, 2, 40],
                            elevation=1.0, default_depth=4.0, is_infinite=False)["body"]["id"]

        ipc.call("fauna.fish.set", enabled=False)
        time.sleep(0.25)
        st_off = ipc.call("fauna.fish.status")
        check("fish_disabled_zero", st_off.get("total", -1) == 0, f"total={st_off.get('total')}")

        ipc.call("fauna.fish.set", enabled=True, density=1.0, max_fish=80)
        time.sleep(0.4)
        st_on = ipc.call("fauna.fish.status")
        check("fish_enabled_status", isinstance(st_on, dict), f"total={st_on.get('total')}")

        around = ipc.call("fauna.fish.around", at=[0.0, 0.0, 0.0], radius=100.0)
        check("fish_around_shape", len(around["items"]) == min(32, around["total"]),
              f"count={len(around['items'])}")
        if lake is not None:
            check("school_in_lake", 0 < st_on["total"] <= 80 and around["total"] > 0)
            ipc.call("water.remove", id=lake)
            lake = None
            time.sleep(0.25)
            check("no_water_no_fish", ipc.call("fauna.fish.status")["total"] == 0)

    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            if lake is not None:
                try:
                    ipc.call("water.remove", id=lake)
                except Exception as exc:
                    check("cleanup_lake", False, str(exc))
            if saved is not None:
                try:
                    ipc.call("fauna.fish.set", **saved)
                except Exception:
                    pass
            try:
                if started:
                    ipc.call("game.playtest", operation="stop")
            except Exception:
                pass
            ipc.close()

    print("\n=== T10 rt_fish_ipc.py ===")
    passed = sum(1 for _, ok, _ in rows if ok)
    for name, ok, detail in rows:
        print(f"  {'PASS' if ok else 'FAIL':4s}  {name:28s}  {detail}")
    print(f"SUMMARY: {passed}/{len(rows)} PASS")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
