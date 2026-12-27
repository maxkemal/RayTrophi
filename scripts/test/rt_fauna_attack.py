"""Live P11 predator attack probe.

The probe is intentionally a small deterministic matrix: an out-of-range
player must not lose health, an in-range player loses health once per bite,
death stops subsequent attacks, and the 32-animal batch stays within budget.
Run from a separate terminal while Studio is open with ``--live``.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METHOD = "fauna.behavior.probe"


def offline() -> None:
    api = ROOT / "RayTrophiStudio/source/src/Api"
    assert METHOD in (api / "RtIpcFauna.cpp").read_text(encoding="utf-8")
    assert METHOD in (api / "RtPlayerIpcPolicy.h").read_text(encoding="utf-8")
    print("PASS attack probe routing")


def _finite(value):
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def live() -> None:
    from rt_ipc import RtIpc

    ipc = RtIpc()

    result = ipc.call(METHOD, attack=True)
    assert _finite(result)
    assert result["prey_hit"]["hp"] == 75 and result["prey_hit"]["fleeing"]
    assert result["prey_death"]["hp"] == 0 and result["prey_death"]["dead"]
    assert result["miss"]["hp"] == 100 and result["miss"]["bites"] == 0
    assert result["hit"]["hp"] == 75 and result["hit"]["bites"] == 1
    assert result["death"]["hp"] == 0 and result["death"]["bites"] == 1
    assert not result["death"]["active"]
    assert result["pack"]["peak"] == 2
    print(result["pack"])
    assert result["pack"]["ms_per_tick"] <= 0.3
    print("PASS out-of-range, one-shot bite, death stop and 32-animal timing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    offline()
    if parser.parse_args().live:
        live()
