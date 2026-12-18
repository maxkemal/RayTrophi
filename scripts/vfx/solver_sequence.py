"""Advance a prepared Studio simulation, export a sequence and optionally bake gas."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np

from capture_solver_frame import capture


def record(step, effects, domain, lane, destination, *, frames, dt, bake_gas=False,
           density_scale=1., heat_scale=1., bc7=False):
    """Supply rt.fluid.step and rt.game.effects, or equivalent external IPC callbacks."""
    if not isinstance(domain, str) or not domain or lane not in ("gas", "liquid", "dem"):
        raise ValueError("expected a named gas, liquid or dem domain")
    if type(frames) is not int or not 2 <= frames <= 48 or not 0 < dt <= 0.1:
        raise ValueError("require 2..48 frames and 0 < dt <= 0.1 seconds")
    if (bake_gas and lane != "gas") or (bc7 and not bake_gas):
        raise ValueError("RTVFX003 requires --bake-gas and a gas domain")
    if not all(math.isfinite(v) and v > 0 for v in (density_scale, heat_scale)):
        raise ValueError("expected finite positive scales")
    if bake_gas:
        from bake_volume_library import bake
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=False)
    directory = root / "frames"
    directory.mkdir()
    manifest = dict(domain=domain, lane=lane, dt=dt, frames=[], density_scale=density_scale,
                    heat_scale=heat_scale, bc7=bc7)
    previous = None
    for i in range(frames):
        step(dt)
        data = capture(effects, domain, lane)
        version = int(data["version"])
        if previous is not None and version <= previous:
            raise ValueError("domain did not advance, check pause, scheduler and simulation state")
        previous = version
        name = f"{i:04d}.npz"
        with (directory / name).open("xb") as stream:
            np.savez_compressed(stream, **data)
        manifest["frames"].append(dict(file=name, version=version, source=data["source"]))
    if bake_gas:
        package = root / "transient_vfx_library.rtvfx"
        bake(package, 96, bc7, directory, density_scale, heat_scale)
        manifest["package"] = package.name
        manifest["explosion_column"] = 0
    with (root / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("lane", choices=("gas", "liquid", "dem"))
    parser.add_argument("destination", type=Path)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--dt", type=float, default=1/60)
    parser.add_argument("--bake-gas", action="store_true")
    parser.add_argument("--bc7", action="store_true")
    parser.add_argument("--density-scale", type=float, default=1.)
    parser.add_argument("--heat-scale", type=float, default=1.)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).parents[1] / "test"))
    from rt_ipc import RtIpc
    ipc = RtIpc()
    try:
        def step(dt):
            ipc.call("fluid.step", dt=dt)

        def effects(operation, config):
            return ipc.call("game.effects", operation=operation, config=config)

        print(json.dumps(record(step, effects, **vars(args)), indent=2))
    finally:
        ipc.close()
