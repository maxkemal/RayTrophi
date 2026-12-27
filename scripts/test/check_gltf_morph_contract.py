"""Offline structural check for glTF morph targets emitted by RayTrophi.

Usage: python check_gltf_morph_contract.py path/to/file.gltf
The check intentionally accepts zero-delta targets: channel identity is data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def check(path: Path) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    accessors = doc.get("accessors", [])
    found = False
    for mesh_index, mesh in enumerate(doc.get("meshes", [])):
        primitive_targets = [p.get("targets", []) for p in mesh.get("primitives", [])]
        if not primitive_targets or not any(primitive_targets):
            continue
        found = True
        count = len(primitive_targets[0])
        if any(len(targets) != count for targets in primitive_targets):
            raise AssertionError(f"mesh {mesh_index}: inconsistent morph target counts")
        names = mesh.get("extras", {}).get("targetNames", [])
        weights = mesh.get("weights", [])
        if names and len(names) != count:
            raise AssertionError(f"mesh {mesh_index}: targetNames count mismatch")
        if weights and len(weights) != count:
            raise AssertionError(f"mesh {mesh_index}: weights count mismatch")
        for primitive in mesh["primitives"]:
            position_count = accessors[primitive["attributes"]["POSITION"]]["count"]
            for target in primitive.get("targets", []):
                accessor_index = target.get("POSITION")
                if accessor_index is None:
                    raise AssertionError(f"mesh {mesh_index}: morph target lacks POSITION")
                accessor = accessors[accessor_index]
                if not all(len(accessor.get(key, [])) == 3 for key in ("min", "max")):
                    raise AssertionError(f"mesh {mesh_index}: missing morph bounds")
                if accessor["count"] != position_count:
                    raise AssertionError(f"mesh {mesh_index}: target vertex count mismatch")


    if not found:
        raise AssertionError("file has no morph targets")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_gltf_morph_contract.py file.gltf")
    check(Path(sys.argv[1]))
    print("gltf morph contract: PASS")
