#!/usr/bin/env python3
"""Living World T10: sound events status verification."""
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
        events = ipc.call("fauna.animals.status")["sound_events"]
        check("voice_limit", 0 <= events["voices"] <= 8, str(events))
        check("event_counts", 0 <= events["steps"] + events["howls"] <= events["started"],
              str(events))
        if not events["started"]:
            print("No active playback recorded. Listen for the full howl during Play.")
    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            ipc.close()

    print("\n=== T10 rt_sound_events.py ===")
    passed = sum(1 for _, ok, _ in rows if ok)
    for name, ok, detail in rows:
        print(f"  {'PASS' if ok else 'FAIL':4s}  {name:28s}  {detail}")
    print(f"SUMMARY: {passed}/{len(rows)} PASS")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
