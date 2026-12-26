#!/usr/bin/env python3
"""Validates scripts/examples/living_valley.json against RtIpcMethodDescriptors.cpp."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DESC = ROOT / "RayTrophiStudio" / "source" / "src" / "Api" / "RtIpcMethodDescriptors.cpp"
RECIPE = ROOT / "scripts" / "examples" / "living_valley.json"


def main() -> int:
    text = DESC.read_text(encoding="utf-8", errors="replace")
    known = set(re.findall(r'"([a-z][a-z0-9_]*\.[a-z0-9_.]+)"', text))
    data = json.loads(RECIPE.read_text(encoding="utf-8"))
    if not isinstance(data.get("steps"), list) or not data["steps"]:
        print("FAIL: steps must be a non-empty list")
        return 1
    bad = 0
    for i, step in enumerate(data["steps"]):
        m = step.get("method", "")
        if not isinstance(m, str) or m not in known:
            print(f"FAIL: step[{i}] unknown IPC method '{m}'")
            bad += 1
        elif not isinstance(step.get("params"), dict):
            print(f"FAIL: step[{i}] params must be object")
            bad += 1
    if bad:
        return 1
    print(f"PASS V2a living_valley.json ({len(data['steps'])} steps verified against {len(known)} methods)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
