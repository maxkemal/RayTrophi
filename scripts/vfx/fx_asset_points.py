"""Bake particle point clips into an independent RTVFX asset.

The module deliberately keeps the solver-facing part small: callers provide an
``effects`` callback and a ``step`` callback, so the same recorder can be used
from tests or from the external named-pipe client.  Frames are two RGBA16F
texels per particle: position/radius followed by velocity*dt/zero.
"""

from __future__ import annotations

import argparse
import json
import math
import numbers
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from capture_solver_frame import capture


_MAX_EDGE = 512
_MAX_PARTICLES = _MAX_EDGE * _MAX_EDGE // 2
_MAX_PAYLOAD = 64 * 1024 * 1024
_LANES = {"liquid", "dem"}


def _finite_array(value, shape_last, name):
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != shape_last or not np.isfinite(array).all():
        raise ValueError(f"invalid {name}")
    return array


def _scalar(value):
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return value.item()
    return value


def _frame(frame, domain, lane, version=None, source=None, radius_m=0.02):
    if not isinstance(frame, dict):
        raise ValueError("frame must be a dictionary")
    if _scalar(frame.get("domain", domain)) != domain:
        raise ValueError("frame domain changed")
    if _scalar(frame.get("lane", lane)) != lane:
        raise ValueError("frame lane changed")
    positions = _finite_array(frame.get("position"), 3, "positions")
    velocities = _finite_array(frame.get("velocity"), 3, "velocities")
    if positions.shape != velocities.shape or not positions.shape[0]:
        raise ValueError("positions and velocities must have the same non-zero count")
    radii = frame.get("radius", frame.get("radii"))
    if radii is None:
        radii = np.full(positions.shape[0], radius_m, dtype=np.float32)
    radii = np.asarray(radii, dtype=np.float32)
    if radii.ndim != 1 or radii.size != positions.shape[0] or not np.isfinite(radii).all():
        raise ValueError("invalid radii")
    if np.any(radii <= 0):
        raise ValueError("particle radii must be positive")
    actual_version = _scalar(frame.get("version", version))
    if not isinstance(actual_version, numbers.Integral) or int(actual_version) < 0:
        raise ValueError("invalid solver version")
    return positions, velocities, radii, int(actual_version), str(_scalar(frame.get("source", source or "")))


def _load_npz(path, domain, lane, radius_m):
    with np.load(path, allow_pickle=False) as loaded:
        frame = {key: loaded[key] for key in loaded.files}
    return _frame(frame, domain, lane, radius_m=radius_m)


def _subsample(frame, limit):
    if limit is None:
        return frame
    if type(limit) is not int or not 1 <= limit <= _MAX_PARTICLES:
        raise ValueError(f"subsample must be between 1 and {_MAX_PARTICLES}")
    if frame[0].shape[0] <= limit:
        return frame
    # Deterministic, explicit subsampling.  Never silently drop particles.
    indices = np.linspace(0, frame[0].shape[0] - 1, limit, dtype=np.int64)
    return tuple(value[indices] if isinstance(value, np.ndarray) and value.ndim else value
                 for value in frame)


def _bounds(paths, domain, lane, dt, subsample, radius_m):
    lo = np.full(3, np.inf, dtype=np.float64)
    hi = np.full(3, -np.inf, dtype=np.float64)
    max_radius = 0.0
    max_count = 0
    versions = []
    sources = []
    for path in paths:
        data = _subsample(_load_npz(path, domain, lane, radius_m), subsample)
        positions, _, radii, version, source = data
        if positions.shape[0] > _MAX_PARTICLES:
            raise ValueError(
                f"particle count exceeds {_MAX_PARTICLES}; pass an explicit subsample")
        lo = np.minimum(lo, np.min(positions - radii[:, None], axis=0))
        hi = np.maximum(hi, np.max(positions + radii[:, None], axis=0))
        max_radius = max(max_radius, float(np.max(radii)))
        max_count = max(max_count, positions.shape[0])
        versions.append(version)
        sources.append(source)
    if any(b <= a for a, b in zip(versions, versions[1:])):
        raise ValueError("solver versions must increase")
    center = (lo + hi) * 0.5
    half = max(float(np.max(hi - lo)) * 0.5, max_radius, 1e-6)
    return center, half, max_count, versions, sources


def encode(paths, domain, lane, edge, dt, *, radius_m=0.02, subsample=None,
           progress=None, cancelled=None):
    """Return ``(payload, recipe)`` for a directory or iterable of NPZ frames."""
    paths = [Path(path) for path in paths]
    if not paths:
        raise ValueError("at least two frames are required")
    payload_size = _preflight(edge, len(paths))
    center, radius, max_count, versions, sources = _bounds(
        paths, domain, lane, dt, subsample, radius_m)
    payload = bytearray(payload_size)
    frame_bytes = edge * edge * 8
    for index, path in enumerate(paths):
        if cancelled is not None and cancelled():
            raise InterruptedError("point export cancelled")
        positions, velocities, radii, version, _ = _subsample(
            _load_npz(path, domain, lane, radius_m), subsample)
        if version != versions[index]:
            raise ValueError("solver frame changed during export")
        if positions.shape[0] * 2 > edge * edge:
            raise ValueError("edge is too small for the particle count")
        image = np.zeros((edge * edge, 4), dtype="<f2")
        count = positions.shape[0]
        image[0:count * 2:2, :3] = ((positions - center) / radius).astype(np.float16)
        image[0:count * 2:2, 3] = (radii / radius).astype(np.float16)
        image[1:count * 2:2, :3] = (velocities * dt / radius).astype(np.float16)
        if np.any(image[:count * 2:2, 3] <= 0):
            raise ValueError("point radius underflows float16")
        if not np.isfinite(image).all():
            raise ValueError("point values overflow finite float16 range")
        payload[index * frame_bytes:(index + 1) * frame_bytes] = image.tobytes()
        if progress is not None:
            progress(index + 1, len(paths))
    recipe = {"max_count": max_count, "center": center.tolist(), "radius_m": radius,
              "source_versions": versions, "sources": sources, "domain": domain, "dt": dt}
    return bytes(payload), recipe


def _preflight(edge, frames):
    """Validate point dimensions and estimate the largest allocation up front.

    The writer retains the complete clip in memory before handing it to the
    RTVFX container.  Refusing an over-limit allocation here keeps failures
    deterministic and, importantly, never turns an oversized capture into a
    silently truncated asset.
    """
    if type(edge) is not int or edge < 8 or edge > _MAX_EDGE or edge % 8:
        raise ValueError(f"edge must be 8..{_MAX_EDGE} in multiples of 8")
    if type(frames) is not int or not 2 <= frames <= 80:
        raise ValueError("frames must be 2..80")
    payload_size = frames * edge * edge * 8
    if payload_size > _MAX_PAYLOAD:
        raise ValueError(
            f"point payload requires {payload_size} bytes; limit is {_MAX_PAYLOAD} bytes")
    return payload_size


def write_points(path, domain, edge, paths, *, lane, fmt=2, loop=False, duration_s=None,
                 dt=1 / 60, radius_m=0.02, recipe=None, subsample=None,
                 progress=None, cancelled=None):
    if not isinstance(domain, str) or not domain or lane not in _LANES:
        raise ValueError("expected a non-empty domain and liquid/dem lane")
    if type(paths) is not list or not 2 <= len(paths) <= 80:
        raise ValueError("frames must contain 2..80 files")
    _preflight(edge, len(paths))
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("dt and radius_m must be positive and finite")
    payload, inferred = encode(paths, domain, lane, edge, dt, radius_m=radius_m,
                               subsample=subsample,
                               progress=progress, cancelled=cancelled)
    if recipe:
        inferred.update(recipe)
    from fx_asset import write
    return write(path, lane, edge, len(paths), fmt, loop,
                 duration_s if duration_s is not None else dt * len(paths), inferred, payload)


def record(step, effects, domain, destination, *, lane, frames=8, edge=64, dt=1 / 60,
           fmt=2, loop=False, duration_s=None, radius_m=0.02, subsample=None,
           progress=None, cancelled=None):
    if not isinstance(domain, str) or not domain or lane not in _LANES:
        raise ValueError("expected a non-empty domain and liquid/dem lane")
    if type(frames) is not int or not 2 <= frames <= 80:
        raise ValueError("frames must be 2..80")
    if Path(destination).exists():
        raise FileExistsError(destination)
    if (not 0 < dt <= .1 or not math.isfinite(radius_m) or radius_m <= 0 or
            type(edge) is not int or not 8 <= edge <= _MAX_EDGE or edge % 8 or
            Path(destination).suffix.lower() != ".rtvfx" or fmt != 2):
        raise ValueError("invalid timestep, point radius, edge, output or format")
    if subsample is not None and not 1 <= subsample <= edge * edge // 2:
        raise ValueError("subsample exceeds point capacity")
    _preflight(edge, frames)
    with tempfile.TemporaryDirectory(prefix="rtvfx_points_") as temporary:
        paths = []
        previous = None
        for index in range(frames):
            if cancelled is not None and cancelled():
                raise InterruptedError("point export cancelled")
            step(dt)
            data = capture(effects, domain, lane)
            if subsample is None and len(data["position"]) > edge * edge // 2:
                raise ValueError("increase edge or choose an explicit subsample limit")
            version = int(data["version"])
            if previous is not None and version <= previous:
                raise ValueError("solver version did not increase")
            previous = version
            path = Path(temporary) / f"{index:04d}.npz"
            with path.open("wb") as stream:
                captured = dict(data)
                captured["lane"] = lane
                np.savez(stream, **captured)
            paths.append(path)
        return write_points(destination, domain, edge, paths, lane=lane, fmt=fmt,
                            loop=loop, duration_s=duration_s, dt=dt, radius_m=radius_m,
                            subsample=subsample,
                            progress=progress, cancelled=cancelled)


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("lane", choices=sorted(_LANES))
    parser.add_argument("source", type=Path, help="solver_sequence frames directory, or '-' for live IPC")
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--edge", type=int, default=64)
    parser.add_argument("--dt", type=float, default=1 / 60)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--subsample", type=int)
    parser.add_argument("--radius-m", type=float, default=.02)
    args = parser.parse_args()
    progress = lambda current, total: print(f"{current}/{total}", flush=True)
    if str(args.source) == "-":
        sys.path.insert(0, str(Path(__file__).parents[1] / "test"))
        from rt_ipc import RtIpc
        ipc = RtIpc()
        try:
            result = record(
                lambda dt: ipc.call("fluid.step", dt=dt),
                lambda operation, config: ipc.call("game.effects", operation=operation,
                                                    config=config),
                args.domain, args.output, lane=args.lane, frames=args.frames,
                edge=args.edge, dt=args.dt, radius_m=args.radius_m,
                loop=args.loop, subsample=args.subsample, progress=progress)
        finally:
            ipc.close()
    else:
        paths = sorted(args.source.glob("*.npz"))
        result = write_points(args.output, args.domain, args.edge, paths, lane=args.lane,
                              loop=args.loop, dt=args.dt, radius_m=args.radius_m,
                              subsample=args.subsample,
                              progress=progress)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    _main()
