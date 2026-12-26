#!/usr/bin/env python3
"""Underwater picture: change between neighbouring frames, and GPU cost.

Studio, raster view, a scene with an ocean. Steps the water clock by 1/60 s with
a still camera and compares captured frames; writes them to out_dir. Puts the
camera and the clock back and saves nothing. Needs Pillow and numpy.
  python scripts/test/probe_underwater_flicker.py out_dir x z
"""
from __future__ import annotations

import base64
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # type: ignore


def main() -> int:
    out, x, z = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    ipc = RtIpc()
    sea = next(b for b in ipc.call("water.list")["bodies"] if b["kind"] == "ocean")
    status, cam = ipc.call("water.status"), ipc.call("camera.get")
    level = sea["elevation"]
    sun = ipc.call("water.status")["raster_sky"]["sun_dir"]
    views = {
        "up": (4, (30, 10, 30)),
        "down": (4, (20, -8, 20)),
        "level_deep": (12, (30, 0, 0)),
        "to_sun": (8, (30 * sun[0], 30 * max(sun[1], 0.3), 30 * sun[2])),
    }

    def frame(eye, k: int) -> np.ndarray:
        ipc.call("water.set_time", time_mode="static", time_seconds=100.0 + k / 60.0)
        for i in range(3):
            ipc.call("camera.set_position", position=[eye[0] + 1e-4 * (i % 2), eye[1], eye[2]])
        raw = base64.b64decode(ipc.call("viewport.get_screenshot")["image_base64"].split(",")[-1])
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), np.float32)

    ipc.call("viewport.capture", enabled=True)
    try:
        for name, (depth, look) in views.items():
            eye = [x, level - depth, z]
            ipc.call("camera.set_target", target=[eye[k] + look[k] for k in range(3)])
            for k in range(6):
                frame(eye, k)
            shots = [frame(eye, 6 + k) for k in range(6)]
            change = [np.abs(b - a) for a, b in zip(shots, shots[1:])]
            block = np.abs(np.diff(shots[-1].mean(2), axis=1)).mean()
            print(f"{name:11} change/frame mean {np.mean(change):.3f} p99 {np.percentile(change, 99):.1f}, "
                  f"pixel contrast {block:.3f}", flush=True)
            Image.fromarray(shots[-1].astype(np.uint8)).save(out / f"{name}.jpg", quality=92)
        ipc.call("viewport.capture", enabled=False)
        ipc.call("viewport.reset_frame_timings")
        for i in range(60):
            ipc.call("camera.set_position", position=[eye[0] + 1e-3 * (i % 2), eye[1], eye[2]])
        for s in ipc.call("viewport.frame_timings")["stages"]:
            if s["name"] == "water_underwater":
                print(f"water_underwater {s['gpu_mean_ms']:.3f} ms, {s['frames_ran']} frames")
    finally:
        ipc.call("viewport.capture", enabled=False)
        ipc.call("water.set_time", time_mode=status["time_mode"], time_seconds=status["time_seconds"])
        ipc.call("camera.set_position", position=cam["position"])
        ipc.call("camera.set_target", target=cam["target"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
