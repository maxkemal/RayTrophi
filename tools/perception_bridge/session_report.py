"""Field-test camera session report: aggregate counts only.

No frames, image crops, landmarks, positions or device identifiers are written - the
players are children in a public space. The file answers "how well did tracking hold up"
(identity churn, rejected poses, anchor fallbacks, timing) so a tester can send it back.
"""
import json
import os
from pathlib import Path
import time

PLAYER_EXE = "RayTrophiPlayer.exe"
FOLDER = "camera_sessions"


def default_session_dir(start=None):
    """<package root>/camera_sessions next to the Player, else per-user app data."""
    here = Path(start or __file__).resolve()
    for parent in here.parents:
        if (parent / PLAYER_EXE).is_file():
            return parent / FOLDER
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "RayTrophi" / FOLDER


def session_path(directory=None, now=None):
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    return Path(directory or default_session_dir()) / f"session_{stamp}.json"


def calibration_summary(path):
    """Coverage = vertical span of the marked corners / image height (the panel's measure;
    under 0.30 the far side is extrapolated and jittery)."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        width, height = doc["image_size"]
        rows = [float(p["pixel"][1]) for p in doc["points"]]
        xs = [float(p["room_xz"][0]) for p in doc["points"]]
        zs = [float(p["room_xz"][1]) for p in doc["points"]]
        return {"image_size": [width, height],
                "coverage": round((max(rows) - min(rows)) / max(1.0, float(height)), 3),
                "room_size_m": [round(max(xs) - min(xs), 3), round(max(zs) - min(zs), 3)],
                "pitch_degrees": doc.get("camera_pitch_degrees", 0),
                "roll_degrees": doc.get("camera_roll_degrees", 0),
                "version": doc.get("version")}
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return {"error": "calibration unreadable"}


def write(path, data):
    """Atomic replace; returns False instead of raising (a report must never stop tracking)."""
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(temporary, target)
        return True
    except OSError:
        return False
