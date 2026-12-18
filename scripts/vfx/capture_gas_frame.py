"""Collect one paused Studio gas frame through game.effects, for bake_vfx_cache.py."""
import argparse
import sys
from pathlib import Path

import numpy as np


def capture(effects, domain, fps, density_scale=1., heat_scale=1., emission_scale=1.):
    scales = np.asarray([density_scale, heat_scale, emission_scale], np.float32)
    if not np.isfinite([fps, *scales]).all() or fps <= 0 or min(scales) <= 0:
        raise ValueError("positive finite fps and scales required")
    offset = 0
    while True:
        part = effects("gas_frame", {"domain": domain, "offset": offset})
        signature = (tuple(part["shape"]), part["version"], part["voxel_m"], tuple(part["origin"]))
        if offset == 0:
            first = signature
            nz, ny, nx = first[0]
            total = nz*ny*nx
            if min(first[0]) <= 0 or total > 16777216 or first[2] <= 0:
                raise ValueError("invalid gas grid")
            buf = np.empty((total, 5), np.float32)
        if signature != first:
            raise ValueError("grid changed during capture, pause simulation and retry")
        end = part["next"]
        if part["offset"] != offset or not offset < end <= total:
            raise ValueError("invalid gas frame range")
        values = np.frombuffer(bytes.fromhex(part["f32le_hex"]), dtype="<f4")
        buf[offset:end] = values.reshape(end-offset, 5)
        offset = end
        if end == total:
            break
    buf[:, :3] *= scales
    density, temperature, emission, vx, vy = buf.T.reshape(5, nz, ny, nx)
    flow = np.stack([vx/(fps*nx*first[2]), -vy/(fps*ny*first[2]), np.zeros_like(vx)])
    return dict(density=density, temperature=temperature, emission=emission, flow=flow,
                origin=first[3], voxel_m=first[2], version=first[1], fps=fps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=float, required=True)
    for option in ("density", "heat", "emission"):
        parser.add_argument("--"+option+"-scale", type=float, default=1.)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).parents[1] / "test"))
    from rt_ipc import RtIpc
    ipc = RtIpc()
    try:
        def read(op, cfg):
            return ipc.call("game.effects", operation=op, config=cfg)
        frame = capture(read, args.domain, args.fps, args.density_scale,
                        args.heat_scale, args.emission_scale)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **frame)
    finally:
        ipc.close()
