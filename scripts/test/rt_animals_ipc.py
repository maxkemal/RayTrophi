#!/usr/bin/env python3
"""Living World T6 animal/fauna IPC contract probe (draft until R3 animal IPC binds).

Checks existing fauna.* IPC endpoints via real RtIpc descriptors, restores settings,
prints a single summary table, and exits 1 on failure.
"""
from __future__ import annotations

import sys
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
        sp = ipc.call("fauna.species")
        check("fauna_species_list", isinstance(sp.get("species"), list),
              f"count={len(sp.get('species', []))}")
        st = ipc.call("fauna.status")
        check("fauna_status_readable", "individuals" in st and "rebuilds" in st,
              f"individuals={st.get('individuals')} rebuilds={st.get('rebuilds')}")
        sample = ipc.call("fauna.sample", at=[0.0, 0.0, 0.0])
        check("fauna_sample_readable", isinstance(sample.get("species"), list),
              f"entries={len(sample.get('species', []))}")
    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            if saved is not None:
                try:
                    ipc.call("fauna.set", **saved)
                except Exception:
                    pass
            ipc.close()

    print("\n=== T6 rt_animals_ipc.py ===")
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
