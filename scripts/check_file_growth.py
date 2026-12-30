#!/usr/bin/env python3
"""Ratchet for oversized engine sources: they may shrink, never grow.

A file over LIMIT lines keeps the size recorded in file_growth_baseline.json,
plus HEADROOM lines for an include, a call or a registration. The headroom is
measured from the baseline, so it does not renew with every change. Characters
are held to the same rule, so packing code into long lines does not pass either.

  python scripts/check_file_growth.py            fail on growth or a new giant
  python scripts/check_file_growth.py --lower    record files that shrank
There is deliberately no option that raises a number: put the code in a focused
module and move the neighbouring block with it.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "RayTrophiStudio" / "source"
BASELINE = Path(__file__).with_name("file_growth_baseline.json")
LIMIT, HEADROOM = 2000, 30
CHAR_HEADROOM = HEADROOM * 100
SUFFIXES = {".cpp", ".h", ".hpp", ".c", ".cuh", ".cu", ".inl", ".glsl",
            ".comp", ".vert", ".frag", ".geom", ".rgen", ".rchit", ".rahit", ".rint", ".rmiss"}
# Vendored or generated: size says nothing about our structure.
SKIP = {"simdjson.h", "simdjson.cpp", "json.hpp", "tinyexr.h", "RtIpcMethodDescriptors.cpp",
        "PNanoVDB.h", "IconsMaterialDesignIcons.h", "ImGuizmo.cpp", "TextEditor.cpp",
        "TextureBc45Shader.h", "PttRecipePresets.inl", "PttBroadleafProfiles.inl"}


def size(data):
    return [data.count(b"\n"), len(data.replace(b"\r", b""))]


def giants():
    # Tracked or new files only; ignored local sources are not the repository's.
    listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z", "--", "."],
                            cwd=SOURCE, capture_output=True, check=True).stdout
    out = {}
    for name in listed.decode("utf-8").split("\0"):
        path = SOURCE / name
        if path.suffix not in SUFFIXES or path.name in SKIP or path.name.startswith(("stb_", "imgui")):
            continue
        if path.is_file():
            value = size(path.read_bytes())
            if value[0] > LIMIT:
                out[name] = value
    return out


def problems():
    base, now, found = json.loads(BASELINE.read_text(encoding="utf-8")), giants(), []
    for name, (count, chars) in sorted(now.items()):
        if name not in base:
            found.append(f"{name}: {count} lines, crossed {LIMIT}; split it by responsibility")
        elif count > base[name][0] + HEADROOM or chars > base[name][1] + CHAR_HEADROOM:
            found.append(f"{name}: {count - base[name][0]:+d} lines, {chars - base[name][1]:+d} characters "
                         f"over its baseline (headroom {HEADROOM} / {CHAR_HEADROOM}); "
                         "move code to a focused module")
    return found


def main():
    if "--lower" in sys.argv[1:]:
        base, now = json.loads(BASELINE.read_text(encoding="utf-8")), giants()
        new = {k: [min(a, b) for a, b in zip(v, now[k])] for k, v in base.items() if k in now}
        BASELINE.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"baseline lowered: {sum(v[0] for v in base.values()) - sum(v[0] for v in new.values())} lines, {len(new)} files left")
        return 0
    found = problems()
    for item in found:
        print("FILE GROWTH:", item)
    print("FAIL" if found else "OK", "- oversized source files")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
