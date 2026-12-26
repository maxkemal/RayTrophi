#!/usr/bin/env python3
"""Creature Studio A8: one-command family quality sheet & GLB budget auditor.

Runs all presets of a Creature Studio family through:
  1. Recipe -> GLB export (via Studio IPC `fauna.author.export` when live, or existing GLBs)
  2. `check_model.py --family <family> --lod <0|1|2>` across all three LODs
  3. Reference GLB pairing (e.g. bee, butterfly, dragonfly, grasshopper, ladybug, sparrow, wolf, red_deer)
  4. Optional `preview_sheet.py` contact sheet rendering when Blender is present

Usage:
  python scripts/fauna/quality_sheet.py --family arthropod --dry-run
  python scripts/fauna/quality_sheet.py --family bird --glb-dir path/to/glbs --out report.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import check_model  # noqa: E402

FAMILY_PRESETS: dict[str, list[str]] = {
    "arthropod": [
        "bee", "butterfly", "ladybug", "dragonfly", "grasshopper",
        "ant", "spider", "stag_beetle", "moth", "wasp",
    ],
    "fish": ["carp", "trout", "minnow", "perch", "pike", "tropical"],
    "quadruped": ["ungulate", "canid", "felid", "bear", "hare", "squirrel", "boar", "goat"],
    "bird": ["sparrow", "crow", "hawk", "owl", "duck", "gull"],
    "amphibian": ["frog", "toad", "tree_frog", "salamander"],
    "reptile": ["lizard", "gecko", "viper", "grass_snake"],
}

REFERENCE_GLBS: dict[str, str] = {
    "bee": "bee.glb",
    "butterfly": "butterfly.glb",
    "ladybug": "ladybug.glb",
    "dragonfly": "dragonfly.glb",
    "grasshopper": "grasshopper.glb",
    "sparrow": "sparrow.glb",
    "ungulate": "red_deer.glb",
    "canid": "wolf.glb",
}


def build_plan(family: str, glb_dir: Path | None, ref_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for preset in FAMILY_PRESETS[family]:
        ref_name = REFERENCE_GLBS.get(preset)
        ref_path = (ref_dir / ref_name) if ref_name else None
        if ref_path and not ref_path.is_file():
            ref_path = None
        lods: list[dict[str, Any]] = []
        for lod in (0, 1, 2):
            suffix = "" if lod == 0 else f"_lod{lod}"
            candidate = (glb_dir / f"{preset}{suffix}.glb") if glb_dir else None
            entry: dict[str, Any] = {
                "lod": lod,
                "budget": check_model.FAMILY_RULES[family]["budgets"][lod],
                "path": str(candidate) if (candidate and candidate.is_file()) else None,
            }
            if candidate and candidate.is_file():
                ok, rep = check_model.check_family_budget(candidate, family, lod)
                entry["ok"] = ok
                entry["triangles"] = rep["triangles"]
                entry["missing_required_clips"] = rep["missing_required_clips"]
            lods.append(entry)
        rows.append({
            "family": family,
            "preset": preset,
            "reference_glb": str(ref_path) if ref_path else None,
            "lods": lods,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=sorted(FAMILY_PRESETS.keys()))
    parser.add_argument("--glb-dir", type=Path, default=None,
                        help="Directory containing exported <preset>[_lod1|_lod2].glb files")
    parser.add_argument("--reference-dir", type=Path,
                        default=Path("RayTrophiStudio/assets/fauna/models"),
                        help="Directory with reference GLBs for side-by-side comparison")
    parser.add_argument("--render-sheets", action="store_true",
                        help="Invoke preview_sheet.py on found LOD0 GLBs (requires Blender)")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the family audit plan without rendering")
    args = parser.parse_args()

    rows = build_plan(args.family, args.glb_dir, args.reference_dir)
    failures = 0
    for row in rows:
        for lod_entry in row["lods"]:
            if "ok" in lod_entry and not lod_entry["ok"]:
                failures += 1
        if args.render_sheets and not args.dry_run and row["lods"][0]["path"]:
            glb0 = Path(row["lods"][0]["path"])
            sheet_out = glb0.with_name(f"sheet_{row['preset']}.png")
            subprocess.run(
                [sys.executable, str(SCRIPT_DIR / "preview_sheet.py"), str(glb0), "--out", str(sheet_out)],
                check=False,
            )

    summary = {
        "family": args.family,
        "preset_count": len(rows),
        "failures": failures,
        "presets": rows,
    }
    text = json.dumps(summary, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
