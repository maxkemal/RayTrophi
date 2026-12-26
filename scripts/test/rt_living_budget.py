#!/usr/bin/env python3
"""Compare live IPC timings with the Living World budget in plan §5.

This is a read-only probe.  A missing perf section is reported as unmeasured,
never as a zero-cost section.  Run it from a terminal while the target app is
open; it must not be run in the embedded script workspace.
"""
from __future__ import annotations

import argparse
import sys

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc  # type: ignore


TARGETS = {
    "pc": {"insects": 0.2, "light_animals": 0.4, "full_animals": 1.5},
    "mobile": {"insects": 0.3, "light_animals": 0.6, "full_animals": 2.0},
}

ALIASES = {
    "insects": ("fauna.insects.step",),
    "light_animals": ("viewport.fauna.animals_light", "fauna.animals.light"),
    "full_animals": ("viewport.fauna.animals_full", "fauna.animals.full"),
}


def _sections(rows: object) -> dict[str, dict]:
    if not isinstance(rows, list):
        raise RuntimeError("perf.list returned a non-array response")
    return {str(row["name"]): row for row in rows
            if isinstance(row, dict) and isinstance(row.get("name"), str)}


def _pick(section_map: dict[str, dict], aliases: tuple[str, ...]) -> dict | None:
    for name in aliases:
        if name in section_map:
            return section_map[name]
    return None


def report(ipc: RtIpc, platform: str) -> int:
    rows = _sections(ipc.call("perf.list"))
    limits = TARGETS[platform]
    print(f"=== Living World CPU timings ({platform}) ===")
    print("GPU costs are unmeasured. Light includes the shared animal decision step.")
    print("Adaptive stage", ipc.call("fauna.animals.status").get("budget_stage"))
    missing = []
    over = []
    for family, limit in limits.items():
        row = _pick(rows, ALIASES[family])
        if row is None or not bool(row.get("count", 0)):
            missing.append(family)
            print(f"  UNMEASURED {family:14s} target={limit:.3f} ms")
            continue
        value = float(row.get("last_ms", 0.0))
        status = "OVER" if value > limit else "PASS"
        if value > limit:
            over.append(family)
        print(f"  {status:11s} {family:14s} {value:.3f} / {limit:.3f} ms "
              f"(max={float(row.get('max_ms', 0.0)):.3f}, n={row.get('count')})")

    status = ipc.call("fauna.status")
    print("  fauna.status: " + repr({key: status.get(key) for key in
                                    ("individuals", "decisions", "step_us_last",
                                     "step_us_max", "hidden")}))
    print("  reduction order: decision frequency, light individuals, full -> light")
    if missing:
        print("SUMMARY: UNMEASURED (missing sections: " + ", ".join(missing) + ")")
        return 2
    if over:
        print("SUMMARY: OVER BUDGET (no individuals were removed by this probe): " +
              ", ".join(over))
        return 1
    print("SUMMARY: CPU within limits. GPU verification pending.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mobile", action="store_true", help="use mobile targets")
    parser.add_argument("--player", action="store_true", help="use Player pipe")
    args = parser.parse_args()
    ipc = RtIpc(PLAYER_PIPE_NAME if args.player else PIPE_NAME)
    try:
        return report(ipc, "mobile" if args.mobile else "pc")
    except Exception as exc:
        print(f"rt_living_budget: FAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
