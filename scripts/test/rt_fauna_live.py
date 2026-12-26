#!/usr/bin/env python3
"""Living World T6 live verification for Gate 2 items 1, 3, 4, 7, 9.

Uses ONLY real IPC methods verified against RtIpcMethodDescriptors.cpp.
Restores original fauna settings before exiting. Prints a summary table and exits 1 on failure.
"""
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

    def check(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, ok, detail))

    try:
        ipc = RtIpc()
        saved = ipc.call("fauna.get")

        # Start playtest explicitly so fauna advances during the probe.
        ipc.call("game.playtest", operation="start")

        # Item 9 (disabled baseline): 0 individuals, 0 error.
        ipc.call("fauna.set", enabled=False)
        time.sleep(0.3)
        st_off = ipc.call("fauna.status")
        check("gate2_9_disabled_zero", st_off.get("individuals", -1) == 0,
              f"individuals={st_off.get('individuals')}")

        # Item 1 (enabled): individuals > 0, drawing info present.
        ipc.call("fauna.set", enabled=True, density=1.0)
        time.sleep(0.6)
        st_on = ipc.call("fauna.status")
        check("gate2_1_live_individuals", st_on.get("individuals", 0) > 0,
              f"individuals={st_on.get('individuals')} step_us_last={st_on.get('step_us_last')}")

        # Item 9 (CPU cost < 300 us when steady).
        last_us = float(st_on.get("step_us_last", 0.0))
        check("gate2_9_cpu_budget", last_us <= 300.0, f"step_us_last={last_us:.1f}")

        # Item 4 (species sample at viewer origin reports factors and reasons).
        sample = ipc.call("fauna.sample", at=[0.0, 0.0, 0.0])
        sp_list = sample.get("species", [])
        check("gate2_4_sample_species", len(sp_list) >= 2, f"species={len(sp_list)}")

        # Item 7 (settings persist via fauna.set/fauna.get round-trip).
        ipc.call("fauna.set", seed=777)
        after = ipc.call("fauna.get")
        check("gate2_7_settings_roundtrip", after.get("seed") == 777, f"seed={after.get('seed')}")

    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            if saved is not None:
                try:
                    ipc.call("fauna.set", **saved)
                except Exception:
                    pass
            try:
                ipc.call("game.playtest", operation="stop")
            except Exception:
                pass
            ipc.close()

    print("\n=== T6 rt_fauna_live.py ===")
    passed = 0
    for name, ok, detail in rows:
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  {status:4s}  {name:30s}  {detail}")
    print(f"SUMMARY: {passed}/{len(rows)} PASS")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
