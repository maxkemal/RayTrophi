"""Capture one solver snapshot through the ``game.effects`` IPC surface."""

import argparse
import sys
from pathlib import Path

import numpy as np


_LANES = {"gas", "liquid", "dem"}
_GAS_LIMIT = 16_777_216
_PARTICLE_LIMIT = 2_000_000
_MAX_ROWS = 16_384


def _finite_vector(value, name, length=None):
    values = np.asarray(value, dtype=np.float64)
    if values.ndim != 1 or (length is not None and values.size != length):
        raise ValueError(f"invalid {name}")
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite {name}")
    return values


def _read_snapshot(effects, snapshot, count, channels):
    """Read all rows, checking that the server cannot change the snapshot."""
    result = np.empty((count, channels), dtype=np.float32)
    offset = 0
    while offset < count:
        part = effects("solver_read", {"snapshot": snapshot, "offset": offset})
        if part.get("snapshot") != snapshot or part.get("offset") != offset:
            raise ValueError("solver snapshot read offset changed")
        end = part.get("next")
        if not isinstance(end, int) or end <= offset or end > count:
            raise ValueError("invalid solver snapshot range")
        if end - offset > _MAX_ROWS:
            raise ValueError("solver snapshot chunk is too large")
        encoded = part.get("f32le_hex")
        if not isinstance(encoded, str) or len(encoded) != (end - offset) * channels * 8:
            raise ValueError("invalid solver snapshot payload length")
        values = np.frombuffer(bytes.fromhex(encoded), dtype="<f4")
        if values.size != (end - offset) * channels or not np.isfinite(values).all():
            raise ValueError("invalid solver snapshot values")
        result[offset:end] = values.reshape(end - offset, channels)
        offset = end
    return result


def capture(effects, domain, lane):
    """Return a solver frame dictionary suitable for ``numpy.savez_compressed``.

    ``effects`` is a callable accepting ``(operation, config)``.  The snapshot is
    always released after acquisition, including when validation or readback fails.
    """
    if not isinstance(domain, str) or not domain:
        raise ValueError("domain must be a non-empty string")
    if lane not in _LANES:
        raise ValueError("lane must be gas, liquid, or dem")

    snapshot = None
    try:
        header = effects("solver_capture", {"domain": domain, "lane": lane})
        snapshot = header.get("snapshot")
        if not isinstance(snapshot, int) or snapshot <= 0:
            raise ValueError("solver capture did not return a positive snapshot")
        if header.get("domain") != domain or header.get("lane") != lane:
            raise ValueError("solver capture metadata changed")
        version = header.get("version")
        source = header.get("source")
        if (not isinstance(version, int) or version < 0 or version > 0xFFFFFFFFFFFFFFFF
                or not isinstance(source, str)):
            raise ValueError("invalid solver metadata")
        channels = header.get("channels")
        count = header.get("count")
        if lane == "gas":
            if channels != ["density", "temperature"]:
                raise ValueError("invalid gas channels")
            shape = header.get("shape")
            if (not isinstance(shape, list) or len(shape) != 3 or
                    any(type(axis) is not int for axis in shape)):
                raise ValueError("invalid gas shape")
            shape_values = _finite_vector(shape, "gas shape", 3).astype(np.int64)
            if np.any(shape_values <= 0) or np.any(shape_values > 4096):
                raise ValueError("invalid gas grid dimensions")
            if int(np.prod(shape_values)) > _GAS_LIMIT:
                raise ValueError("gas grid exceeds capture limit")
            expected_count = int(np.prod(shape_values))
            if type(count) is not int or count != expected_count:
                raise ValueError("gas count does not match shape")
            count = expected_count
            origin = _finite_vector(header.get("origin"), "gas origin", 3)
            voxel_m = float(header.get("voxel_m"))
            if not np.isfinite(voxel_m) or voxel_m <= 0:
                raise ValueError("invalid gas voxel_m")
            raw = _read_snapshot(effects, snapshot, count, 2)
            result = {
                "density": raw[:, 0].reshape(tuple(shape_values)).astype(np.float32),
                "temperature": raw[:, 1].reshape(tuple(shape_values)).astype(np.float32),
                "origin": origin.astype(np.float32),
                "voxel_m": np.float32(voxel_m),
            }
        else:
            expected = ["x", "y", "z", "vx", "vy", "vz"]
            if channels != expected or not isinstance(count, int):
                raise ValueError("invalid particle snapshot metadata")
            if count <= 0 or count > _PARTICLE_LIMIT:
                raise ValueError("particle count exceeds capture limit")
            raw = _read_snapshot(effects, snapshot, count, 6)
            result = {
                "position": raw[:, :3].copy(),
                "velocity": raw[:, 3:].copy(),
            }
        result.update({"version": np.uint64(version), "domain": domain,
                       "lane": lane, "source": source})
        return result
    finally:
        if snapshot is not None:
            effects("solver_release", {"snapshot": snapshot})


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("lane", choices=sorted(_LANES))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).parents[1] / "test"))
    from rt_ipc import RtIpc

    ipc = RtIpc()
    try:
        frame = capture(
            lambda operation, config: ipc.call("game.effects", operation=operation,
                                                config=config),
            args.domain, args.lane)
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **frame)
    finally:
        ipc.close()


if __name__ == "__main__":
    _main()
