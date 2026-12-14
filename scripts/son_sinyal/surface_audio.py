"""Apply the Son Sinyal contact sound palette without re-exporting scene geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

FOOTSTEP = "son_sinyal.player_footstep"
RULE = "son-sinyal-player-footstep-audio"

# Duration in seconds and normalized peak. Each material gets four seeded takes.
PALETTE = {
    "ground": (0.23, 0.52), "grass": (0.24, 0.53), "rock": (0.21, 0.51),
    "mud": (0.27, 0.56), "ice": (0.21, 0.49), "snow": (0.29, 0.60),
    "snow_packed": (0.23, 0.55), "water": (0.27, 0.56), "wood": (0.22, 0.52),
    "metal": (0.25, 0.48), "concrete": (0.21, 0.53), "wet": (0.24, 0.55),
}


def cue_id(tag):
    return FOOTSTEP if tag == "ground" else f"son_sinyal.step_{tag}"


def cues():
    return [
        dict(id=cue_id(tag), preset=f"step_{tag}", variants=4, seed=15131 + i * 137,
             duration_seconds=duration, gain=gain)
        for i, (tag, (duration, gain)) in enumerate(PALETTE.items())
    ]


def rule():
    return {
        "id": RULE,
        "when": {"type": "any", "conditions": [
            {"type": "event", "event": "character.footstep", "target": "player"},
            {"type": "event", "event": "npc.footstep"},
        ]},
        "actions": [dict(type="audio.cue", id=FOOTSTEP, gain=1.12, npc_gain=0.88,
                         surface_cues={tag: cue_id(tag) for tag in PALETTE})],
    }


def update(raw: bytes) -> bytes:
    scene = json.loads(raw)
    design = scene["game_design"]
    bank = design["audio_cues"]
    rules = design["rules_v2"]
    old, = [c for c in bank if c["id"] == FOOTSTEP]
    previous, = [r for r in rules if r["id"] == RULE]
    if old["preset"] == "step_ground" and previous == rule():
        return raw
    if old["preset"] != "wood" or previous["when"].get("event") != "character.footstep":
        raise ValueError("Unrecognized footstep configuration")
    pretty = raw.startswith(b"{\r\n")
    def encoded(obj):
        if pretty:
            return json.dumps(obj, indent=2, sort_keys=True).replace("\n", "\r\n      ").encode()
        return json.dumps(obj, separators=(",", ":")).encode()
    def substitute(data, before, after):
        if data.count(before) != 1:
            raise ValueError("Expected a unique matching JSON fragment")
        return data.replace(before, after, 1)
    separator = b",\r\n      " if pretty else b","
    result = substitute(raw, encoded(old), separator.join(map(encoded, cues())))
    result = substitute(result, encoded(previous), encoded(rule()))
    controller = design["character_controller"]
    if controller.get("footstep_stride") == 1.2:
        token = b'"footstep_stride":' + (b" " if pretty else b"")
        result = substitute(result, token + b"1.2,", token + b"0.65,")
        controller["footstep_stride"] = 0.65
    i = bank.index(old)
    bank[i:i + 1] = cues()
    rules[rules.index(previous)] = rule()
    if len({c["id"] for c in bank}) != len(bank) or len(bank) > 32:
        raise ValueError("Duplicate IDs or cue count exceeded")
    if sum(round(c["duration_seconds"] * 48000) * c.get("variants", 4) * 4
           for c in bank) > 4 * 1024 * 1024:
        raise ValueError("PCM budget exceeded")
    if json.loads(result) != scene:
        raise ValueError("Unexpected change outside contact audio")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path, nargs="+")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    plan = []
    for path in args.scenes:
        raw = path.read_bytes()
        patched = update(raw)
        if patched != raw:
            plan.append((path, raw, patched))
    for path, raw, patched in plan:
        print(path, len(raw), "->", len(patched))
        if args.write:
            tmp = path.with_suffix(".rtp.step-pending")
            with tmp.open("xb") as stream:
                stream.write(patched)
            if path.read_bytes() != raw or tmp.read_bytes() != patched:
                raise RuntimeError("Concurrent edit or failed write")
            tmp.replace(path)
    print("Updated" if args.write else "Would update", len(plan), "scenes")
