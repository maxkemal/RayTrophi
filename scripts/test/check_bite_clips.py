"""Measure P10 face attack clips with the native Python rig solver.

The marker is intentionally resolved from the solved frame rather than guessed
from a hard-coded muzzle coordinate. This keeps the check valid when the rig's
approved face joints move with the v2 definition.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "character"))
import rig_actions as ra  # noqa: E402
import rig_motion as rm  # noqa: E402

REQUIRED = ("lunge_bite", "snap", "hold_shake", "recoil", "hit", "death")
BITES = ("lunge_bite", "snap", "hold_shake")


def finite_frames(frames) -> bool:
    return all(np.isfinite(value).all() for frame in frames for value in frame["pos"].values())


def check(path: pathlib.Path) -> dict[str, dict[str, float]]:
    motion = json.loads(path.read_text(encoding="utf-8"))
    missing = [name for name in REQUIRED if name not in motion.get("actions", {})]
    if missing:
        raise AssertionError(f"missing actions: {', '.join(missing)}")
    rig_path = ROOT / "RayTrophiStudio" / "assets" / "characters" / "rigs" / "wolf.json"
    rig = rm.Rig(json.loads(rig_path.read_text(encoding="utf-8")))
    actions = ra.actions()
    result = {}
    for name in REQUIRED:
        spec = motion["actions"][name]
        frames = ra.solve(rig, actions[name])
        if not frames or not finite_frames(frames):
            raise AssertionError(f"{name}: non-finite or empty solved frames")
        jaw_track = spec.get("channels", {}).get("jaw", [])
        if not jaw_track or max(abs(float(key[1])) for key in jaw_track) <= 0.0:
            raise AssertionError(f"{name}: jaw track is missing or has no flex")
        events = spec.get("events", [])
        markers = {marker["name"]: marker for marker in spec.get("markers", [])}
        for event in events:
            if event.get("name") != "bite":
                continue
            marker = markers.get("bite_target")
            if marker is None:
                raise AssertionError(f"{name}: bite event has no bite_target marker")
            time = float(event["time"])
            if not 0.0 <= time <= float(spec["seconds"]):
                raise AssertionError(f"{name}: bite event outside clip")
            frame = frames[min(len(frames) - 1, int(round(time * ra.FPS)))]
            joint = event.get("joint", "jaw.tip")
            marker_position = marker.get("position")
            if not isinstance(marker_position, list) or len(marker_position) != 3:
                raise AssertionError(f"{name}: bite marker must be a fixed numeric position")
            if joint not in frame["pos"]:
                raise AssertionError(f"{name}: missing bite marker joint")
            distance = float(np.linalg.norm(frame["pos"][joint] - np.asarray(marker_position, dtype=float)))
            if not math.isfinite(distance) or distance > 0.03:
                raise AssertionError(f"{name}: bite target distance {distance:.6f} m")
            result[name] = {"bite_time": time, "jaw_target_mm": round(distance * 1000.0, 3)}
    if not set(BITES).issubset(result):
        raise AssertionError("bite clips must include lunge_bite, snap and hold_shake events")
    if any(motion["actions"][name].get("events") == [] for name in BITES):
        raise AssertionError("bite clips must carry explicit bite events")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--motions", default=str(ROOT / "RayTrophiStudio/assets/characters/motions/quadruped.json"))
    args = parser.parse_args()
    print(json.dumps(check(pathlib.Path(args.motions)), sort_keys=True))
