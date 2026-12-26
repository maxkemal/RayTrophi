#!/usr/bin/env python3
"""Living World T2 IPC verification: fauna.* (species/get/set/status/sample/disturb).

Follows frozen contract in docs/dev/LIVING_WORLD_WORK_PACKAGES.md §3.2.
Restores original settings at the end, prints a single table with N/N PASS, exits 1 on failure.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # type: ignore


def main() -> int:
    rows: list[tuple[str, bool, str]] = []
    saved_settings: dict | None = None
    ipc: RtIpc | None = None

    def check(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, ok, detail))

    try:
        ipc = RtIpc()
        saved_settings = ipc.call("fauna.get")
        check("fauna_get", "enabled" in saved_settings and "seed" in saved_settings,
              f"keys={len(saved_settings)}")

        sp = ipc.call("fauna.species")
        sp_list = sp.get("species", [])
        check("fauna_species", isinstance(sp_list, list) and len(sp_list) >= 2,
              f"count={len(sp_list)}")

        ipc.call("fauna.set", enabled=False)
        st_off = ipc.call("fauna.status")
        check("disabled_status_zero", st_off.get("individuals", -1) == 0,
              f"individuals={st_off.get('individuals')}")

        updated = ipc.call("fauna.set", enabled=True, seed=42, density=1.0)
        check("fauna_set_enable", updated.get("enabled") is True and updated.get("seed") == 42,
              f"density={updated.get('density')}")

        sample = ipc.call("fauna.sample", at=[0.0, 0.0, 0.0])
        s_items = sample.get("species", [])
        check("fauna_sample", isinstance(s_items, list) and len(s_items) == len(sp_list),
              f"entries={len(s_items)}")

        ipc.call("fauna.disturb", at=[0.0, 0.0, 0.0], radius=5.0)
        check("fauna_disturb", True, "ok")

        st_on = ipc.call("fauna.status")
        check("fauna_status_fields",
              "step_us_max" in st_on and "known_attractors" in st_on,
              f"individuals={st_on.get('individuals')} max_us={st_on.get('step_us_max')}")

    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            if saved_settings is not None:
                try:
                    ipc.call("fauna.set", **saved_settings)
                except Exception:
                    pass
            ipc.close()

    print("\n=== T2 rt_fauna_ipc.py ===")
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
