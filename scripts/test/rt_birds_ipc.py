#!/usr/bin/env python3
"""Living World birds IPC verification (fauna.birds.*).

Uses the planned §4.0.5 contract for package X4. Restores original settings on exit.
Prints a single summary table and exits 1 on failure.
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
        saved = ipc.call("fauna.birds.get")
        ipc.call("game.playtest", operation="start")

        ipc.call("fauna.birds.set", enabled=False)
        time.sleep(0.25)
        st_off = ipc.call("fauna.birds.status")
        check("birds_disabled_zero", st_off.get("total", -1) == 0, f"total={st_off.get('total')}")

        ipc.call("fauna.birds.set", enabled=True, density=1.0)
        time.sleep(0.5)
        st_on = ipc.call("fauna.birds.status")
        check("birds_enabled_active", st_on.get("total", 0) > 0,
              f"total={st_on.get('total')} perched={st_on.get('perched')} flying={st_on.get('flying')}")

        around = ipc.call("fauna.birds.around", at=[0.0, 10.0, 0.0], radius=250.0)
        birds = around["birds"]
        check("birds_around_shape", isinstance(birds, list)
              and len(birds) == min(32, around["total"])
              and all(len(row["at"]) == 3 and row["species"] and row["speed_mps"] >= 0
                      and row["action"] in range(12) and len(row["key"]) == 4
                      and all(key in row for key in ("yaw", "pitch", "roll", "flap_power",
                                                     "wing_fold", "tail_fan", "legs_down",
                                                     "head_yaw", "head_pitch", "flock"))
                      for row in birds),
              f"count={len(birds)}")

        if birds:
            single = ipc.call("fauna.birds.around", at=birds[0]["at"], radius=10.0, limit=1)
            check("birds_single_pose", len(single["birds"]) == 1)
        catalog = ipc.call("fauna.birds.get").get("species_catalog", {})
        check("birds_species_catalog", isinstance(catalog, dict) and bool(catalog),
              f"species={len(catalog) if isinstance(catalog, dict) else 'invalid'}")
        if catalog:
            flight = catalog.get("bird.crow", {})
            check("birds_flight_metadata_shape", isinstance(flight, dict)
                  and all(key in flight for key in ("name", "glide_ratio", "beats_min",
                                                     "beats_max", "glide_s", "thermal", "hunter",
                                                     "mob", "wind_sway", "group_size")),
                  f"fields={sorted(flight) if isinstance(flight, dict) else 'invalid'}")

        ipc.call("fauna.birds.set", seed=321)
        after = ipc.call("fauna.birds.get")
        check("birds_settings_roundtrip", after.get("seed") == 321, f"seed={after.get('seed')}")

    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            if saved is not None:
                try:
                    ipc.call("fauna.birds.set", **saved)
                except Exception:
                    pass
            try:
                ipc.call("game.playtest", operation="stop")
            except Exception:
                pass
            ipc.close()

    print("\n=== rt_birds_ipc.py ===")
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
