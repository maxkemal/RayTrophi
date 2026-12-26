#!/usr/bin/env python3
"""Living World T8/T14 suite runner: executes live IPC scripts sequentially with 1-line summaries.

- Includes `rt_night_sky.py` and `rt_creature_scene.py`.
- Prints Studio/Player executable timestamps before running.
- Enforces a total <= 240 s budget across the suite.
- Continues running remaining scripts if one crashes or times out.
- Restores key settings if a script exits abnormally.
"""
from __future__ import annotations

import datetime
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOTAL_BUDGET_S = 240.0

SCRIPTS = [
    "rt_world_spawn.py",
    "rt_world_memory.py",
    "rt_fauna_ipc.py",
    "rt_animals_ipc.py",
    "rt_fauna_live.py",
    "rt_world_rules.py",
    "rt_birds_ipc.py",
    "rt_fish_ipc.py",
    "rt_regrowth_ipc.py",
    "rt_inventory_ipc.py",
    "rt_drop_items.py",
    "rt_sound_events.py",
    "rt_night_sky.py",
    "rt_creature_scene.py",
]


def print_exe_timestamps() -> None:
    rel_dir = ROOT / "x64" / "Release"
    for exe_name in ("RayTrophiStudio.exe", "RayTrophiPlayer.exe"):
        exe_path = rel_dir / exe_name
        if exe_path.exists():
            ts = datetime.datetime.fromtimestamp(exe_path.stat().st_mtime)
            print(f"  EXE  {exe_name:22s}  {ts.strftime('%Y-%m-%d %H:%M:%S')}")
        else:
            print(f"  EXE  {exe_name:22s}  missing")


def _snapshot_settings() -> dict:
    snap: dict = {}
    try:
        sys.path.insert(0, str(HERE))
        from rt_ipc import RtIpc  # type: ignore

        ipc = RtIpc()
        try:
            for key, method in (
                ("animals", "fauna.animals.get"),
                ("birds", "fauna.birds.get"),
                ("time", "world.time.get"),
            ):
                try:
                    snap[key] = ipc.call(method)
                except Exception:
                    pass
        finally:
            ipc.close()
    except Exception:
        pass
    return snap


def _restore_settings(snap: dict) -> None:
    if not snap:
        return
    try:
        sys.path.insert(0, str(HERE))
        from rt_ipc import RtIpc  # type: ignore

        ipc = RtIpc()
        try:
            if isinstance(snap.get("animals"), dict):
                try:
                    ipc.call("fauna.animals.set", **snap["animals"])
                except Exception:
                    pass
            if isinstance(snap.get("birds"), dict):
                try:
                    ipc.call("fauna.birds.set", **snap["birds"])
                except Exception:
                    pass
            if isinstance(snap.get("time"), dict) and "rate" in snap["time"]:
                try:
                    ipc.call("world.time.set", rate=snap["time"]["rate"])
                except Exception:
                    pass
        finally:
            ipc.close()
    except Exception:
        pass


def main() -> int:
    t_start = time.monotonic()
    deadline = t_start + TOTAL_BUDGET_S
    passed = 0
    print("=== T14 rt_living_all.py ===")
    print_exe_timestamps()
    baseline = _snapshot_settings()

    for name in SCRIPTS:
        path = HERE / name
        if not path.exists():
            print(f"  SKIP  {name:24s}  missing")
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 1.0:
            print(f"  SKIP  {name:24s}  budget exhausted ({TOTAL_BUDGET_S:.0f}s)")
            continue
        t0 = time.monotonic()
        try:
            # rt_world_spawn compares pictures in four views and needs about 75 s.
            timeout_s = min(90.0, remaining)
            proc = subprocess.run(
                [sys.executable, str(path)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            dt = time.monotonic() - t0
            ok = proc.returncode == 0
            if ok:
                passed += 1
            else:
                _restore_settings(baseline)
            last = (proc.stdout.strip().splitlines() or [proc.stderr.strip() or "no output"])[-1]
            print(f"  {'PASS' if ok else 'FAIL':4s}  {name:24s}  {dt:5.1f}s  {last[:72]}")
        except subprocess.TimeoutExpired:
            _restore_settings(baseline)
            print(f"  FAIL  {name:24s}  timeout; continuing remaining scripts")
        except Exception as exc:
            _restore_settings(baseline)
            print(f"  FAIL  {name:24s}  crash: {str(exc)[:60]}")

    _restore_settings(baseline)
    total_s = time.monotonic() - t_start
    print(f"SUMMARY: {passed}/{len(SCRIPTS)} PASS ({total_s:.1f}s / {TOTAL_BUDGET_S:.0f}s budget)")
    return 0 if passed == len(SCRIPTS) and total_s <= TOTAL_BUDGET_S else 1


if __name__ == "__main__":
    raise SystemExit(main())
