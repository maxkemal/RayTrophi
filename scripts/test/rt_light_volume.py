#!/usr/bin/env python3
"""Realtime light volume (docs/dev/VOLUMETRIC_LIGHT.md): input, state and GPU cost.

Open a scene with a physical sky and a shadow-casting sun in the raster view, or
the Player. Restores the settings it found and saves nothing.
  python scripts/test/rt_light_volume.py [dust_density]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # type: ignore

FIELDS = ("enabled", "dust_density", "dust_height_m", "dust_falloff", "dust_anisotropy",
          "dust_gain", "patchiness", "patch_size_m")


def cost(ipc: RtIpc) -> tuple[float, int]:
    """Mean GPU ms of the haze stage over about 3 s, and the frames it ran."""
    time.sleep(1.0)
    ipc.call("viewport.reset_frame_timings")
    time.sleep(3.0)
    for stage in ipc.call("viewport.frame_timings")["stages"]:
        if stage["name"] == "aerial_froxel":
            return stage["gpu_mean_ms"], stage["frames_ran"]
    return 0.0, 0


def main() -> int:
    dust = float(sys.argv[1]) if len(sys.argv) > 1 else 0.003
    ipc = RtIpc()
    failed = 0

    def check(name: str, ok: bool, detail: object = "") -> None:
        nonlocal failed
        failed += not ok
        print("PASS" if ok else "FAIL", name, detail)

    first = ipc.call("world.light_volume.get")
    saved = {k: first[k] for k in FIELDS}
    try:
        for bad in ({"dust_density": -1.0}, {"patchiness": "x"}, {"no_such_field": 1}):
            try:
                ipc.call("world.light_volume.set", **bad)
                check(f"refuses {bad}", False)
            except Exception as error:  # the client raises on an error reply
                check(f"refuses {bad}", True, error)
        ipc.call("world.light_volume.set", enabled=False)
        off, off_frames = cost(ipc)
        state = ipc.call("world.light_volume.get")
        check("off is off", not state["drawn"] and state["reason"] == "disabled", state["reason"])
        ipc.call("world.light_volume.set", enabled=True, dust_density=dust)
        before = ipc.call("world.light_volume.get")["dispatches"]
        on, on_frames = cost(ipc)
        state = ipc.call("world.light_volume.get")
        check("drawn", state["drawn"], state["reason"])
        check("runs every frame", state["dispatches"] > before, f"{before} -> {state['dispatches']}")
        check("sun shadow", state["sun_shadow"] == "atlas" and state["cascades"] > 0,
              f"{state['sun_shadow']}, {state['cascades']} cascades")
        print(f"cloud shadow {state['cloud_shadow']}, shafts reach {state['shadow_distance_m']} m")
        check("stage was timed", off_frames > 0 and on_frames > 0, f"{off_frames} / {on_frames} frames")
        print(f"aerial_froxel: off {off:.3f} ms, on {on:.3f} ms, volume {on - off:.3f} ms")
    finally:
        ipc.call("world.light_volume.set", **saved)
    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
