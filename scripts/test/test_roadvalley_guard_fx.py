"""Offline and optional read-only checks for RoadValley guard effects.

The authored checks inspect the RTP JSON and flat mesh sidecar. ``--live`` adds
read-only probes against an already running Player; it never configures rules,
changes paint surfaces, or saves the project.
"""

from __future__ import annotations

import argparse
import json
import mmap
import numbers
import struct
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_Highlands_RoadValley.rtp"
GUARDS = ("swat_guard_outdoor", "swat_guard_indoor")
PAGES = {GUARDS[0]: {255}, GUARDS[1]: {259, 260}}
MUZZLE_PRESETS = (
    "son_sinyal.muzzle_visuals",
    "son_sinyal.sentry_east_muzzle",
    "son_sinyal.sentry_muzzle",
)


def fail(message: str) -> None:
    raise AssertionError(message)


def scene_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        fail(f"missing RoadValley scene: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        fail("RoadValley RTP root must be an object")
    return value


def vfx_spawns(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [action for action in actions
            if isinstance(action, dict) and action.get("type") == "vfx.spawn"]


def check_muzzle_presets(game: dict[str, Any]) -> None:
    effects = game.get("effects")
    if not isinstance(effects, dict):
        fail("game_design.effects is missing")
    for preset_name in MUZZLE_PRESETS:
        preset = effects.get(preset_name)
        if not isinstance(preset, dict):
            fail(f"missing muzzle effect preset: {preset_name}")
        actions = preset.get("actions")
        if not isinstance(actions, list):
            fail(f"muzzle preset has no actions list: {preset_name}")
        flashes = [action for action in vfx_spawns(actions)
                   if action.get("kind") == "flash"]
        if not flashes:
            fail(f"muzzle preset has no flash vfx.spawn: {preset_name}")
        for action in flashes:
            if action.get("position") != "$position":
                fail(f"flash in {preset_name} must use $position")


def check_guard_rules(game: dict[str, Any]) -> None:
    rules = game.get("rules_v2")
    if not isinstance(rules, list):
        fail("game_design.rules_v2 is missing")
    by_id = {rule.get("id"): rule for rule in rules if isinstance(rule, dict)}
    for guard in GUARDS:
        fire_id = f"{guard}-fire-vfx"
        fire = by_id.get(fire_id)
        if not isinstance(fire, dict):
            fail(f"missing guard fire rule: {fire_id}")
        fire_actions = fire.get("actions")
        if not isinstance(fire_actions, list):
            fail(f"guard fire rule has no actions: {fire_id}")
        flashes = [action for action in vfx_spawns(fire_actions)
                   if action.get("kind") == "flash"]
        if not flashes:
            fail(f"guard fire rule has no flash vfx.spawn: {fire_id}")
        for action in flashes:
            if action.get("position") != "$position":
                fail(f"guard fire flash must use $position: {fire_id}")

        hit_id = f"{guard}-hit"
        hit = by_id.get(hit_id)
        if not isinstance(hit, dict):
            fail(f"missing guard hit rule: {hit_id}")
        impact = [action for action in hit.get("actions", [])
                  if isinstance(action, dict) and action.get("type") == "paint.impact"]
        if len(impact) != 1:
            fail(f"{hit_id} must contain exactly one paint.impact action")
        action = impact[0]
        depth = action.get("projection_depth")
        if not isinstance(depth, numbers.Real) or isinstance(depth, bool) or not 0 < depth <= 2:
            fail(f"{hit_id} projection_depth must be a number in (0, 2]")
        if "material_id" in action or action.get("object") != "$target":
            fail(f"{hit_id} must project to the closest prepared skinned slot")

        surfaces = game.get("impact_paint", {}).get("additional_surfaces", [])
        matches = [row for row in surfaces
                   if isinstance(row, dict) and row.get("object") == guard]
        if len(matches) != len(PAGES[guard]) or any(r.get("profile") != "wet" for r in matches):
            fail(f"{guard} has missing or duplicate wet pages")
        if {r.get("material_id") for r in matches} != PAGES[guard]:
            fail(f"{guard} body slots differ from wet pages")


def check_offline(path: Path) -> None:
    root = scene_json(path)
    game = root.get("game_design")
    if not isinstance(game, dict):
        fail("RoadValley has no game_design object")
    check_muzzle_presets(game)
    check_guard_rules(game)
    check_geometry(path)
    print("PASS RoadValley guard FX: 3 muzzle presets, 2 fire rules, 2 impact rules")


def check_geometry(path: Path) -> None:
    import numpy as np
    sys.path.insert(0, str(SCENE.parent))
    from assemble_east_wing import read_groups

    with Path(str(path) + ".bin").open("rb") as file, mmap.mmap(
            file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        groups = read_groups(data)[2]
        seen = {guard: set() for guard in GUARDS}
        for guard, group in groups:
            if guard not in PAGES:
                continue
            _, _, _, vertices, indices, start, index_at = group
            materials = np.frombuffer(data, "<u2", vertices, start + 32 * vertices).copy()
            slot = int(materials[0])
            if slot in seen[guard] or not np.all(materials == slot):
                fail(f"{guard} body material differs from the impact page")
            seen[guard].add(slot)
            uv = np.frombuffer(data, "<f4", 2 * vertices, start + 24 * vertices).copy()
            faces = np.frombuffer(data, "<u4", indices, index_at).copy().reshape(-1, 3)
            charts = uv.reshape(-1, 2)[faces]
            charts -= np.floor(charts.mean(axis=1))[:, None, :]
            if not np.isfinite(charts).all() or charts.min() < -1e-5 or charts.max() > 1.00001:
                fail(f"{guard} crosses a UV tile boundary")
            extra_at = index_at + indices * 4
            extras, = struct.unpack_from("<I", data, extra_at)
            if data[extra_at + 4 + extras * (4 + 8 * vertices)] != 1:
                fail(f"{guard} lacks skin weights")
            print(guard, slot, len(faces), "triangles within wet page")
        if seen != PAGES:
            fail(f"Sidecar slots differ from wet pages: {seen}")


def check_live() -> None:
    sys.path.insert(0, str(ROOT / "scripts/test"))
    from rt_ipc import PLAYER_PIPE_NAME, RtIpc  # type: ignore

    client = RtIpc(PLAYER_PIPE_NAME)
    try:
        status = client.call("game.rules_v2", operation="status", config={})
        if not isinstance(status, dict) or not isinstance(status.get("rules"), list):
            fail("game.rules_v2 status is unavailable")
        live_rules = {rule.get("id"): rule for rule in status["rules"]
                      if isinstance(rule, dict)}
        for guard in GUARDS:
            for suffix in ("-fire-vfx", "-hit"):
                rule_id = guard + suffix
                rule = live_rules.get(rule_id)
                if not isinstance(rule, dict):
                    fail(f"Player rules_v2 status is missing {rule_id}")
                rejected = rule.get("last_rejected_reason")
                # A different actor's event can fail the condition after a valid hit.
                if rejected not in (None, "", False, "condition_failed"):
                    fail(f"Player rejected {rule_id}: {rejected}")

        session = client.call("game.session", operation="status")
        if "impact_paint" in session.get("last_error", ""):
            fail(session["last_error"])
        combat = client.call("game.combat", operation="status")
        for source in combat["weapons"]:
            if source["npc"] in GUARDS and source["npc"] in combat["dead"]:
                print("Dead guard", source["npc"], "shots", source["shots"], "hits", source["hits"])
        coverage = client.call("paint.wet_coverage")["surfaces"]
        for guard, slots in PAGES.items():
            pages = [s for s in coverage if s["object"] == guard and s["valid_texels"]]
            if {s["material_id"] for s in pages} != slots:
                fail(f"{guard} lacks a prepared paint page")
            covered = sum(s["covered_texels"] for s in pages)
            print(guard, "covered", covered, "wet", sum(s["wet_texels"] for s in pages))
            if live_rules[guard + "-hit"]["trigger_count"] and not covered:
                fail(f"{guard} hit registered but paint coverage is empty")
        print("PASS live RoadValley guard rule status: no rejections")
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", type=Path, default=SCENE)
    parser.add_argument("--live", action="store_true",
                        help="also probe an already running Player read-only")
    args = parser.parse_args()
    check_offline(args.scene.resolve())
    if args.live:
        check_live()
