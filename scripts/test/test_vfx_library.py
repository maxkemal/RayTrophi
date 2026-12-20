"""Validate the built-in layered VFX library and its optional IPC view.

The source is intentionally read as a raw JSON literal so this check does not
need a C++ build or a generated asset.  ``--live`` is read-only and is limited
to the disposable RoadValley copy.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
LIBRARY_SOURCE = ROOT / "RayTrophiStudio" / "source" / "src" / "Game" / "VfxLibrary.inl"
PROJECT = ROOT / "docs" / "dev" / ".captures" / "f12-copy" / "RoadValley.rtp"
CURVE_NAMES = {"scale", "emission", "bloom", "color"}
ENERGY_KINDS = {"portal", "plasma"}
SCALAR_LIMITS = {"scale": (0.05, 4.0), "emission": (0.0, 8.0), "bloom": (0.0, 2.0)}
MODES = {"linear", "smooth", "step"}


def fail(message: str) -> None:
    raise AssertionError(message)


def source_json() -> list[dict[str, Any]]:
    text = LIBRARY_SOURCE.read_text(encoding="utf-8")
    matches = re.findall(r'R"vfx\((.*?)\)vfx"', text, flags=re.DOTALL)
    if not matches:
        fail(f"missing VFX raw JSON literals: {LIBRARY_SOURCE}")
    if any(len(raw.encode("utf-8")) >= 12000 for raw in matches):
        fail("split large preset literals before the MSVC literal limit")
    values = [json.loads(raw) for raw in matches]
    if any(not isinstance(value, list) for value in values):
        fail("each VFX library literal must be an array")
    return [item for value in values for item in value]


def finite_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and
            math.isfinite(value))


def check_curve(curve: Any, name: str) -> None:
    if not isinstance(curve, dict) or set(curve) != {"mode", "keys"}:
        fail(f"{name}: curve must contain only mode and keys")
    if curve["mode"] not in MODES or not isinstance(curve["keys"], list):
        fail(f"{name}: invalid curve mode or keys")
    keys = curve["keys"]
    if not 2 <= len(keys) <= 32:
        fail(f"{name}: curve key count must be 2..32")
    previous = -1.0
    for index, key in enumerate(keys):
        if not isinstance(key, list) or len(key) != 2 or not finite_number(key[0]):
            fail(f"{name}: malformed key {index}")
        time = float(key[0])
        if not 0.0 <= time <= 1.0 or time <= previous:
            fail(f"{name}: key times must strictly increase in 0..1")
        previous = time
        value = key[1]
        if name.endswith("color"):
            if (not isinstance(value, list) or len(value) != 3 or
                    any(not finite_number(channel) or not 0.0 <= channel <= 1.0
                        for channel in value)):
                fail(f"{name}: RGB key must contain three values in 0..1")
        else:
            low, high = SCALAR_LIMITS[name.rsplit(".", 1)[-1]]
            if not finite_number(value) or not low <= float(value) <= high:
                fail(f"{name}: scalar key outside {low}..{high}")
    if keys[0][0] != 0 or keys[-1][0] != 1:
        fail(f"{name}: first and last key times must be 0 and 1")


def check_action(action: Any, where: str) -> None:
    if (not isinstance(action, dict) or action.get("type") != "vfx.spawn" or
            action.get("kind") != "layers"):
        fail(f"{where}: preset action must be vfx.spawn layers")
    layers = action.get("layers")
    if not isinstance(layers, list) or not 1 <= len(layers) <= 12:
        fail(f"{where}: layers must contain 1..12 entries")
    for index, layer in enumerate(layers):
        location = f"{where}.layers[{index}]"
        if not isinstance(layer, dict) or not {"action"}.issubset(layer):
            fail(f"{location}: missing action")
        if set(layer) - {"enabled", "action", "end_scale", "end_emission", "color", "curves"}:
            fail(f"{location}: unknown layer field")
        if "enabled" in layer and not isinstance(layer["enabled"], bool):
            fail(f"{location}: enabled must be boolean")
        child = layer["action"]
        if not isinstance(child, dict) or child.get("type") != "vfx.spawn":
            fail(f"{location}: child action must be vfx.spawn")
        kind = child.get("kind")
        if kind not in ENERGY_KINDS | {"fire", "smoke", "steam", "dust", "flash", "explosion"}:
            fail(f"{location}: unknown or unsupported built-in kind")
        for field, lo, hi in (("radius", .05, 50), ("duration_s", .05, 60), ("delay_s", 0, 30)):
            value = child.get(field, 0)
            if not finite_number(value) or not lo <= value <= hi:
                fail(f"{location}: invalid {field}")
        if child.get("position") != "$position":
            fail(f"{location}: library effects must use the trigger position")
        energy = kind in ENERGY_KINDS
        if "end_scale" in layer and (not finite_number(layer["end_scale"]) or
                                      not 0.05 <= float(layer["end_scale"]) <= 4.0):
            fail(f"{location}: end_scale outside 0.05..4")
        if ("end_emission" in layer and
                (not energy or not finite_number(layer["end_emission"]) or
                 not 0.0 <= float(layer["end_emission"]) <= 8.0)):
            fail(f"{location}: invalid end_emission")
        if ("color" in layer and
                (not energy or not isinstance(layer["color"], list) or
                 len(layer["color"]) != 3 or
                 any(not finite_number(c) or not 0.0 <= c <= 1.0
                     for c in layer["color"]))):
            fail(f"{location}: invalid color")
        if "curves" in layer:
            curves = layer["curves"]
            allowed = CURVE_NAMES if energy else {"scale", "bloom"}
            if not isinstance(curves, dict) or not curves or set(curves) - allowed:
                fail(f"{location}: unsupported or empty curves")
            for name, curve in curves.items():
                check_curve(curve, f"{location}.curves.{name}")


def validate(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list) or not items:
        fail("VFX library must be a non-empty array")
    ids: set[str] = set()
    for index, item in enumerate(items):
        where = f"items[{index}]"
        if (not isinstance(item, dict) or
                set(item) != {"id", "title", "category", "subcategory", "preset"}):
            fail(f"{where}: expected id, title, category, subcategory and preset")
        identifier = item["id"]
        if not isinstance(identifier, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", identifier):
            fail(f"{where}: invalid id")
        if identifier in ids:
            fail(f"duplicate VFX library id: {identifier}")
        ids.add(identifier)
        if not isinstance(item["title"], str) or not item["title"].strip():
            fail(f"{where}: title must be non-empty")
        if not isinstance(item["category"], str) or not item["category"].strip():
            fail(f"{where}: category must be non-empty")
        if (not isinstance(item["subcategory"], str) or
                not item["subcategory"].strip() or len(item["subcategory"]) > 50):
            fail(f"{where}: subcategory must be non-empty and at most 50 characters")
        preset = item["preset"]
        if not isinstance(preset, dict) or set(preset) != {"description", "actions"}:
            fail(f"{where}: preset must contain description and actions")
        if not isinstance(preset["description"], str):
            fail(f"{where}: description must be a string")
        actions = preset["actions"]
        if not isinstance(actions, list) or len(actions) != 1:
            fail(f"{where}: preset must have exactly one action")
        check_action(actions[0], f"{where}.preset.actions[0]")
    if len(items) < 60 or len({item["subcategory"] for item in items}) < 15:
        fail("built-in VFX catalog is incomplete")
    unique = {json.dumps(item["preset"]["actions"], sort_keys=True) for item in items}
    if len(unique) != len(items):
        fail("duplicate VFX action payload")
    return items


def live(items: list[dict[str, Any]]) -> None:
    if not PROJECT.is_file():
        fail(f"live test project is missing: {PROJECT}")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rt_ipc import RtIpc, RtIpcError  # type: ignore

    ipc = RtIpc()
    try:
        project = ipc.call("project.path")
        actual = Path(project["path"] if isinstance(project, dict) else project).resolve()
        if actual != PROJECT.resolve():
            fail(f"refusing live check on unexpected project: {actual}")
        result = ipc.call("game.effects", operation="library", config={})
        remote = result.get("vfx", result).get("items")
        if remote != items:
            fail("IPC VFX library differs from source JSON")
        for item in items:
            one = ipc.call("game.effects", operation="library", config={"id": item["id"]})
            if one != item:
                fail(f"IPC returned a different preset for {item['id']}")
        try:
            ipc.call("game.effects", operation="library", config={"id": "__missing_vfx_library_id__"})
        except RtIpcError as error:
            if "vfx_library_unknown_id" not in str(error):
                fail(f"unknown library id returned wrong error: {error}")
        else:
            fail("unknown library id unexpectedly succeeded")
    finally:
        ipc.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    items = validate(source_json())
    if args.live:
        live(items)
    print(f"PASS VFX library schema ({len(items)} entries)" + (" and IPC" if args.live else ""))


if __name__ == "__main__":
    main()
