#!/usr/bin/env python3
"""Q2/V1 schema resilience check: validates all species/item JSONs + optional model section + 10,000 corruptions."""
from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSET_DIRS = [
    ROOT / "RayTrophiStudio" / "assets" / "fauna" / "animals",
    ROOT / "RayTrophiStudio" / "assets" / "fauna" / "insects",
    ROOT / "RayTrophiStudio" / "assets" / "fauna" / "birds",
    ROOT / "RayTrophiStudio" / "assets" / "fauna" / "fish",
    ROOT / "RayTrophiStudio" / "assets" / "items",
]

MODEL_KEYS = {"path", "scale", "forward", "clips", "lod_distances_m"}
CLIP_NAMES = {"idle", "walk", "run", "graze", "rest", "alert", "fly", "glide", "swim"}
FORWARD_AXES = {"+z", "-z", "+x", "-x", "+y", "-y"}


def validate_model_spec(model: object, *, allow_legacy_string: bool = False) -> str | None:
    if allow_legacy_string and isinstance(model, str):
        return None
    if not isinstance(model, dict):
        return "model: expected object"
    for k, v in model.items():
        if k == "path":
            if not isinstance(v, str) or not v:
                return "model.path: expected non-empty string"
        elif k == "scale":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not (0.0 < v <= 1000.0):
                return "model.scale: expected positive finite number"
        elif k == "forward":
            if not isinstance(v, str) or v not in FORWARD_AXES:
                return "model.forward: expected one of +z,-z,+x,-x,+y,-y"
        elif k == "clips":
            if not isinstance(v, dict):
                return "model.clips: expected object"
            for ck, cv in v.items():
                if ck not in CLIP_NAMES:
                    return f"model.clips.{ck}: unknown clip name"
                if not isinstance(cv, str) or not cv:
                    return f"model.clips.{ck}: expected non-empty string"
        elif k == "lod_distances_m":
            if not isinstance(v, list) or not (2 <= len(v) <= 3):
                return "model.lod_distances_m: expected array of 2 or 3 numbers"
            prev = 0.0
            for idx, item in enumerate(v):
                if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
                    return f"model.lod_distances_m[{idx}]: expected number"
                if item <= prev or item > 100000.0:
                    return f"model.lod_distances_m[{idx}]: must be strictly increasing positive distance"
                prev = float(item)
        else:
            return f"model.{k}: unknown field"
    if not model.get("path"):
        return "model.path: missing required field"
    return None


def validate_doc(doc: object, *, allow_legacy_model_string: bool = False) -> str | None:
    if not isinstance(doc, dict):
        return "root: expected object"
    if not isinstance(doc.get("id"), str) or not doc["id"]:
        return "id: expected non-empty string"
    if not isinstance(doc.get("name"), str) or not doc["name"]:
        return "name: expected non-empty string"
    if "model" in doc:
        err = validate_model_spec(doc["model"], allow_legacy_string=allow_legacy_model_string)
        if err:
            return err
    return None


def main() -> int:
    docs: list[tuple[Path, dict, bool]] = []
    for d in ASSET_DIRS:
        if not d.exists():
            continue
        is_animal = d.name == "animals"
        for p in sorted(d.glob("*.json")):
            obj = json.loads(p.read_text(encoding="utf-8"))
            err = validate_doc(obj, allow_legacy_model_string=is_animal)
            if err:
                print(f"FAIL {p.name}: {err}")
                return 1
            docs.append((p, obj, is_animal))

    if not docs:
        print("FAIL: no asset JSON files found")
        return 1

    # Verify a valid V1 model block is accepted.
    valid_model = {
        "path": "assets/fauna/models/red_deer.glb",
        "scale": 1.0,
        "forward": "+z",
        "clips": {"idle": "Idle", "walk": "Walk", "run": "Run"},
        "lod_distances_m": [25.0, 80.0, 200.0],
    }
    err = validate_model_spec(valid_model)
    if err:
        print(f"FAIL valid model rejected: {err}")
        return 1

    rng = random.Random(20261223)
    caught = 0
    for i in range(10000):
        _, base, is_animal = docs[i % len(docs)]
        mut = copy.deepcopy(base)
        kind = rng.randint(0, 13)
        if kind == 0:
            mut["id"] = None
        elif kind == 1:
            mut.pop("name", None)
        elif kind == 2:
            mut = "not-an-object"  # type: ignore[assignment]
        elif kind == 3:
            mut["id"] = 12345
        elif kind == 4:
            mut["name"] = ""
        elif kind == 5:
            mut["model"] = {**valid_model, "bogus_key": 1}
        elif kind == 6:
            mut["model"] = {**valid_model, "path": ""}
        elif kind == 7:
            mut["model"] = {**valid_model, "scale": -2.0}
        elif kind == 8:
            mut["model"] = {**valid_model, "scale": "big"}
        elif kind == 9:
            mut["model"] = {**valid_model, "forward": "north"}
        elif kind == 10:
            mut["model"] = {**valid_model, "clips": {"jump": "Jump"}}
        elif kind == 11:
            mut["model"] = {**valid_model, "clips": {"walk": 123}}
        elif kind == 12:
            mut["model"] = {**valid_model, "lod_distances_m": [50.0, 30.0]}
        else:
            mut["model"] = 42
        err = validate_doc(mut, allow_legacy_model_string=is_animal)
        if err is None:
            print(f"FAIL: corruption #{i} (kind={kind}) was not rejected!")
            return 1
        caught += 1

    print(f"PASS Q2/V1 schema fuzz: {len(docs)} valid files, {caught}/10000 corruptions rejected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
