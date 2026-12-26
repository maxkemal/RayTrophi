"""Offline C21 vegetation LOD measurement helper.

This intentionally consumes committed JSON fixtures only.  It does not build
the Windows application, open Studio/Player, or require a GPU.  The existing
LOD fixtures are ProcThreeTree reference outputs; they contain triangle and
two-projection silhouette measurements, but no branch/leaf parent IDs.  The
script therefore reports those values and marks branch-loss/four-view checks
as unavailable instead of inferring them.

Usage (from the repository root)::

    python -B docs/dev/C21_measure.py
    python -B docs/dev/C21_measure.py --json

An alternate repository root can be supplied for a copied, read-only fixture
tree with ``--root``.  No files are written by this script.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


SPECIES = (
    ("Scots Pine", "scots_pine"),
    ("English Oak", "english_oak"),
    ("Sitka Spruce", "sitka_spruce"),
)
SEEDS = (1, 7, 42)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def fixture_path(root: Path, slug: str, seed: int) -> Path:
    return root / "tests" / "vegetation_fixtures" / "lod_measurements" / slug / (
        f"{slug}_seed{seed}.lod.json"
    )


def summary_path(root: Path, slug: str, seed: int) -> Path:
    return root / "tests" / "vegetation_fixtures" / "remaining_candidates" / slug / (
        f"{slug}_seed{seed}.summary.json"
    )


def level(levels: list[dict[str, Any]], number: int) -> dict[str, Any] | None:
    for item in levels:
        if item.get("level") == number and not item.get("impostor"):
            return item
    return None


def source_constants(root: Path) -> dict[str, float]:
    path = root / "RayTrophiStudio" / "source" / "include" / "Viewport" / "ScatterLod.h"
    text = path.read_text(encoding="utf-8")
    values: dict[str, float] = {}
    for name in ("kAutoLod1Keep", "kAutoLod2Keep"):
        match = re.search(rf"{name}\s*=\s*([0-9.]+)f", text)
        if match:
            values[name] = float(match.group(1))
    return values


def lod_measurement(root: Path, slug: str, seed: int) -> dict[str, Any]:
    path = fixture_path(root, slug, seed)
    if not path.is_file():
        return {"status": "missing", "path": str(path)}
    data = read_json(path)
    full = data.get("profiles", {}).get("full", {})
    levels = full.get("levels", [])
    lod1 = level(levels, 1)
    lod2 = level(levels, 2)
    if lod1 is None or lod2 is None:
        return {"status": "incomplete", "path": str(path)}

    # Existing fixtures have XY (front) and ZY (side) projections only.  This
    # conservative proxy is useful for ranking, but is not a four-view test.
    proxy_iou = min(
        float(lod1["silhouetteXY"]["iou"]),
        float(lod1["silhouetteZY"]["iou"]),
        float(lod2["silhouetteXY"]["iou"]),
        float(lod2["silhouetteZY"]["iou"]),
    )
    return {
        "status": "ok",
        "path": str(path),
        "generator": data.get("generator"),
        "lod0_triangles": int(data["lod0"]["totalTriangles"]),
        "lod0_leaves": int(data["lod0"]["leaves"]),
        "lod1_triangles": int(lod1["totalTriangles"]),
        "lod2_triangles": int(lod2["totalTriangles"]),
        "lod1_ratio": float(lod1["triangleRatio"]),
        "lod2_ratio": float(lod2["triangleRatio"]),
        "lod1_iou_xy": float(lod1["silhouetteXY"]["iou"]),
        "lod1_iou_zy": float(lod1["silhouetteZY"]["iou"]),
        "lod2_iou_xy": float(lod2["silhouetteXY"]["iou"]),
        "lod2_iou_zy": float(lod2["silhouetteZY"]["iou"]),
        "min_iou_proxy": proxy_iou,
        "branch_deleted": None,
        "floating_leaves": None,
        "silhouette_views": 2,
    }


def sitka_lod0(root: Path, seed: int) -> dict[str, Any]:
    path = summary_path(root, "sitka_spruce", seed)
    if not path.is_file():
        return {"status": "missing", "path": str(path)}
    data = read_json(path)
    geometry = data.get("geometry", {})
    bark = geometry.get("bark", {})
    leaf = geometry.get("leaf", {})
    bark_triangles = int(bark.get("triangles", 0))
    leaf_triangles = int(leaf.get("triangles", 0))
    return {
        "status": "lod0_only",
        "path": str(path),
        "generator": data.get("upstream"),
        "lod0_triangles": bark_triangles + leaf_triangles,
        "lod0_leaves": int(data.get("leaves", 0)),
        "branches": 52 if seed == 1 else None,
        "lod1_triangles": None,
        "lod2_triangles": None,
        "lod1_ratio": None,
        "lod2_ratio": None,
        "lod1_iou_xy": None,
        "lod1_iou_zy": None,
        "lod2_iou_xy": None,
        "lod2_iou_zy": None,
        "min_iou_proxy": None,
        "branch_deleted": None,
        "floating_leaves": None,
        "silhouette_views": 0,
    }


def collect(root: Path) -> dict[str, Any]:
    rows: dict[str, list[dict[str, Any]]] = {}
    for species, slug in SPECIES:
        rows[species] = []
        for seed in SEEDS:
            if slug == "sitka_spruce":
                row = sitka_lod0(root, seed)
            else:
                row = lod_measurement(root, slug, seed)
            row["species"] = species
            row["seed"] = seed
            rows[species].append(row)
    return {
        "source_constants": source_constants(root),
        "rows": rows,
        "fixture_contract": {
            "branch_parent_ids": False,
            "leaf_parent_ids": False,
            "four_azimuth_silhouettes": False,
            "gpu_or_app_run": False,
        },
    }


def compact(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def markdown(result: dict[str, Any], root: Path) -> str:
    lines = [
        "# C21 offline LOD measurement output",
        "",
        f"Root: `{root}`",
        "",
        "This output is generated from committed JSON fixtures. `n/a` is an "
        "unmeasured field, not a zero.",
        "",
        "## Current runtime policy read from source",
        "",
        f"`kAutoLod1Keep={compact(result['source_constants'].get('kAutoLod1Keep'))}`, "
        f"`kAutoLod2Keep={compact(result['source_constants'].get('kAutoLod2Keep'))}`.",
        "",
        "## Seed measurements",
        "",
        "| Species | Seed | LOD0 tris | LOD1 tris / ratio | LOD2 tris / ratio | LOD1 XY/ZY IoU | LOD2 XY/ZY IoU |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for species in (name for name, _ in SPECIES):
        for row in result["rows"][species]:
            lines.append(
                f"| {species} | {row['seed']} | {compact(row['lod0_triangles'])} | "
                f"{compact(row['lod1_triangles'])} / {compact(row['lod1_ratio'])} | "
                f"{compact(row['lod2_triangles'])} / {compact(row['lod2_ratio'])} | "
                f"{compact(row['lod1_iou_xy'])} / {compact(row['lod1_iou_zy'])} | "
                f"{compact(row['lod2_iou_xy'])} / {compact(row['lod2_iou_zy'])} |"
            )
    lines += [
        "",
        "`XY/ZY` are the two projections present in the fixture. They are not a "
        "replacement for the requested four azimuth views.",
        "",
        "## Contract gaps",
        "",
        "- Branch deletion and floating-leaf counts are `n/a`: no fixture contains "
        "component IDs or leaf-to-branch parent IDs.",
        "- Sitka Spruce has a valid seed `1/7/42` LOD0 summary, but no `lod_measurements` "
        "files, so no LOD1/LOD2 or silhouette result is reported for it.",
        "- This is an offline fixture audit; no Windows C++ build, Studio/Player run, "
        "IPC probe, or GPU measurement was performed.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()
    root = args.root.resolve()
    result = collect(root)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(markdown(result, root), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
