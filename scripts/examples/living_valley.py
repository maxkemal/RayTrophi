#!/usr/bin/env python3
"""Build the small Living World valley through the external IPC client.

The script is deliberately idempotent: objects carrying ``LV_`` names are
reused on a second invocation.  It never writes an RTP scene file; the target
application owns the scene and the script only sends IPC requests.
"""
from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
from rt_ipc import PIPE_NAME, RtIpc  # type: ignore


PREFIX = "LV_"


def _scatter(ipc, terrain, objects):
    species = ipc.call("vegetation.species")["species"]
    groups = {row["name"] for row in ipc.call("scatter.list_groups")}
    result = {}
    for suffix, choices, count, spacing, seed in (
        ("Forest", ("English Oak", "Scots Pine"), 120, 2.0, 700),
        ("Meadow", ("Short Meadow", "Meadow Grass"), 500, 0.4, 740),
    ):
        name = PREFIX + suffix
        group = name + "Scatter"
        if name in objects:
            plant = ipc.call("vegetation.scene_get", object=name)
        else:
            selected = next((s for s in choices if s in species), None)
            if not selected:
                raise ValueError(f"{name} requires one of {choices}")
            plant = ipc.call("vegetation.scene_apply", species=selected, name=name,
                             position=[-60.0, 0.0, float(seed - 700)], parameters={"seed": seed})
        if group not in groups:
            ipc.call("scatter.create_group", name=group, target_node=terrain,
                     target_type="terrain")
        source = dict(group=group, source_id=plant["source_id"])
        state = ipc.call("vegetation.scatter", action="distribution", **source)["state"]
        if not state["linked"]:
            rules = dict(target_count=count, min_distance=spacing, slope_max=40)
            state = ipc.call("vegetation.scatter", action="bind", **source,
                             expected=state, rules=rules)["state"]
        if not state["instances"]:
            state = ipc.call("vegetation.scatter", action="refill", **source,
                             expected=state)["state"]
        if not state["instances"]:
            raise RuntimeError(f"Empty scatter group {group}")
        result[group] = state["instances"]
    return result


def build(ipc: RtIpc) -> dict[str, object]:
    objects = set(ipc.call("scene.list_objects") or [])
    terrains = ipc.call("terrain.list") or []
    terrain_rows = terrains if isinstance(terrains, list) else terrains.get("terrains", [])
    terrain_names = {str(row.get("name")) for row in terrain_rows
                     if isinstance(row, dict)}
    if PREFIX + "Terrain" not in terrain_names:
        ipc.call("terrain.create", name=PREFIX + "Terrain", resolution=256,
                 size=320.0, height_scale=24.0, mesh_resolution=128)

        terrain = PREFIX + "Terrain"
        ipc.call("terrain.apply_preset", name=terrain, preset="snowy_mountain_valley",
                 replace_graph=True)
        ipc.call("terrain.evaluate", name=terrain)
        deadline = time.monotonic() + 45
        while True:
            status = ipc.call("terrain.evaluation_status", name=terrain)
            if status["state"] in ("completed", "idle"):
                break
            if status["state"] in ("failed", "cancelled") or time.monotonic() >= deadline:
                raise RuntimeError(status)
            time.sleep(0.1)

    water = ipc.call("water.list") or {}
    water_rows = water.get("bodies", []) if isinstance(water, dict) else water
    water_names = {str(row.get("name")) for row in water_rows
                   if isinstance(row, dict)}
    if PREFIX + "Lake" not in water_names:
        ipc.call("water.create", name=PREFIX + "Lake", kind="lake",
                 preset="lake", bounds_min=[-48.0, -2.0, -28.0],
                 bounds_max=[48.0, 3.0, 28.0], elevation=1.0,
                 is_infinite=False, default_depth=4.0)

    scatter = _scatter(ipc, PREFIX + "Terrain", objects)
    config = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
    for step in config["steps"]:
        method = step["method"]
        if method not in {"world.time.set", "fauna.set", "fauna.animals.set",
                          "fauna.birds.set", "fauna.fish.set"}:
            raise ValueError(method)
        current = ipc.call(method[:-3] + "get")
        if not current.get("drive_sun" if method == "world.time.set" else "enabled"):
            ipc.call(method, **step["params"])
    return {"terrain": PREFIX + "Terrain", "water": PREFIX + "Lake", "scatter": scatter,
            "fauna": ipc.call("fauna.status"),
            "animals": ipc.call("fauna.animals.status"),
            "birds": ipc.call("fauna.birds.status"),
            "fish": ipc.call("fauna.fish.status"),
            "calendar": ipc.call("world.time.get")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    ipc = RtIpc(PIPE_NAME)
    try:
        result = build(ipc)
        print("living_valley: PASS")
        for key, value in result.items():
            print(f"  {key}: {value}")
        return 0
    except Exception as exc:
        print(f"living_valley: FAIL: {exc}", file=sys.stderr)
        return 1
    finally:
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
