#!/usr/bin/env python3
"""Offline verifier: every ipc.call("<method>") in given Python scripts must exist in
RtIpcMethodDescriptors.cpp (or an explicit dispatch file).

Exits 1 and prints every unknown method name if any check fails.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DESCRIPTORS = ROOT / "RayTrophiStudio" / "source" / "src" / "Api" / "RtIpcMethodDescriptors.cpp"


def load_known_methods(path: Path) -> dict[str, int]:
    """Map IPC method name -> first line number in RtIpcMethodDescriptors.cpp."""
    text = path.read_text(encoding="utf-8", errors="replace")
    known: dict[str, int] = {}
    # Descriptor rows start with:  "prefix.method", "prefix",
    pat = re.compile(r'^\s*"([a-z][a-z0-9_]*\.[a-z0-9_.]+)"\s*,\s*"[a-z][a-z0-9_]*"\s*,', re.MULTILINE)
    for m in pat.finditer(text):
        name = m.group(1)
        if name not in known:
            known[name] = text.count("\n", 0, m.start()) + 1
    return known


def extract_calls(script: Path) -> list[tuple[str, int]]:
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "call" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    found.append((arg0.value, node.lineno))
    return found


def main(argv: list[str]) -> int:
    known = load_known_methods(DESCRIPTORS)
    if "--selftest" in argv:
        # Prove a fabricated name is caught.
        fake = "game.totally_fabricated_method"
        assert fake not in known, "selftest expected fake name to be missing"
        print(f"PASS selftest (caught fabricated method '{fake}', known={len(known)})")
        return 0

    scripts = [Path(p) for p in argv[1:]]
    if not scripts:
        scripts = [
            ROOT / "scripts" / "test" / "rt_fauna_ipc.py",
            ROOT / "scripts" / "test" / "rt_world_memory.py",
            ROOT / "scripts" / "test" / "rt_world_rules.py",
        ]

    missing = 0
    for sc in scripts:
        calls = extract_calls(sc)
        print(f"=== {sc.name} ({len(calls)} calls) ===")
        for method, lineno in calls:
            desc_line = known.get(method)
            if desc_line is None:
                print(f"  MISSING  {method:28s}  {sc.name}:{lineno}")
                missing += 1
            else:
                print(f"  OK       {method:28s}  {sc.name}:{lineno} -> RtIpcMethodDescriptors.cpp:{desc_line}")
    if missing:
        print(f"FAIL: {missing} unknown IPC method(s)")
        return 1
    print("PASS: all IPC methods verified against RtIpcMethodDescriptors.cpp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
