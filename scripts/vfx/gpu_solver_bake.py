"""Replace one RTVFX003 explosion column with 48 Studio Vulkan simulation steps."""
import argparse
import json
import math
from pathlib import Path
import struct
import sys
import zlib

HEADER = struct.Struct("<8sIIIIHH")
BURST = 48


def _template(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError("missing RTVFX003 header")
        magic, edge, frames, crc, cols, fmt, flags = HEADER.unpack(raw)
        if ((magic, frames, cols, flags) != (b"RTVFX003", 80, 3, 7) or
                fmt not in (0, 1) or edge % 8 or not 128 <= edge <= 256):
            raise ValueError("unsupported RTVFX003 library")
        size = 80 * 2 * 3 * edge * edge * (1 if fmt else 4)
        data = bytearray(size)
        if stream.readinto(data) != size or stream.read(1) or zlib.crc32(data) != crc:
            raise ValueError("bad RTVFX003 template size or CRC")
    return edge, fmt, data


def _unpack(frame, config, expected_bytes):
    for key in ("domain", "tile", "format"):
        if frame.get(key) != config[key]:
            raise ValueError(f"solver_bake mismatched {key}")
    shape = frame.get("shape")
    origin = frame.get("origin")
    voxel = frame.get("voxel_m")
    version = frame.get("version")
    if (not isinstance(shape, list) or len(shape) != 3 or
            any(type(n) is not int or not 1 <= n <= 4096 for n in shape) or
            not isinstance(origin, list) or len(origin) != 3 or
            not all(type(x) in (int, float) and math.isfinite(x) for x in origin) or
            type(voxel) not in (int, float) or not math.isfinite(voxel) or voxel <= 0 or
            type(version) is not int or version < 0 or
            frame.get("source") not in ("gpu_gas", "gpu_gas_partial")):
        raise ValueError("invalid solver_bake metadata")
    encoded = frame.get("payload_hex")
    if (frame.get("bytes") != expected_bytes or not isinstance(encoded, str) or
            len(encoded) != 2 * expected_bytes):
        raise ValueError("bad solver_bake payload size")
    data = bytes.fromhex(encoded)
    if len(data) != expected_bytes or zlib.crc32(data) != frame.get("crc32"):
        raise ValueError("bad solver_bake payload CRC")
    return data, version, (tuple(shape), tuple(origin), voxel)


def record(step, effects, domain, destination, *, template, column=0, dt=1/60,
           density_scale=1., heat_scale=1., emission_scale=1., progress=None, cancelled=None):
    """Callbacks use rt.fluid.step and rt.game.effects or their external IPC equivalents."""
    path = Path(destination)
    if path.exists():
        raise FileExistsError(path)
    if (not isinstance(domain, str) or not domain or path.suffix != ".rtvfx" or
            type(column) is not int or column not in range(3) or not 0 < dt <= .1):
        raise ValueError("expected domain, new .rtvfx, column 0..2 and 0 < dt <= 0.1")
    if not all(math.isfinite(v) and v > 0 for v in (density_scale, heat_scale, emission_scale)):
        raise ValueError("positive finite scales required")
    edge, fmt, data = _template(template)
    path.parent.mkdir(parents=True, exist_ok=True)
    config = dict(domain=domain, tile=edge // 2, format="bc7" if fmt else "rgba8",
                  density_scale=density_scale, heat_scale=heat_scale, emission_scale=emission_scale)
    # Both formats have 4*edge bytes per row. Each BC7 row covers four texel rows.
    row_bytes = 4 * edge
    rows = 2 * (edge // 4 if fmt else edge)
    previous, space = -1, None
    samples = []
    for index in range(BURST):
        if cancelled and cancelled():
            raise InterruptedError("GPU bake cancelled")
        step(dt)
        result = effects("solver_bake", config)
        frame, version, grid = _unpack(result, config, rows * row_bytes)
        if version <= previous or (space is not None and grid != space):
            raise ValueError("gas version stalled or grid moved during bake")
        previous, space = version, grid
        for row in range(rows):
            offset = ((index * rows + row) * 3 + column) * row_bytes
            data[offset:offset + row_bytes] = frame[row * row_bytes:(row + 1) * row_bytes]
        samples.append(dict(version=version, source=result["source"], crc32=result["crc32"],
                            dispatch_readback_ms=result.get("dispatch_readback_ms")))
        if progress:
            progress(index + 1, BURST)
    if cancelled and cancelled():
        raise InterruptedError("GPU bake cancelled")
    crc = zlib.crc32(data)
    with path.open("xb") as stream:
        stream.write(HEADER.pack(b"RTVFX003", edge, 80, crc, 3, fmt, 7))
        stream.write(data)
    return dict(config=config, column=column, dt=dt, template=str(template), output=str(path),
                grid=space, crc32=crc, bytes=len(data) + HEADER.size,
                gpu_payload_bytes=BURST * rows * row_bytes, samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("destination", type=Path)
    default_template = Path(__file__).resolve().parents[2] / \
        "RayTrophiStudio/assets/vfx/transient_vfx_library.rtvfx"
    if not default_template.is_file():
        default_template = Path(__file__).resolve().parents[2] / \
            "RayTrophiStudio/source/shaders/transient_vfx_library.rtvfx"
    parser.add_argument("--template", type=Path, default=default_template)
    parser.add_argument("--column", type=int, choices=range(3), default=0)
    parser.add_argument("--dt", type=float, default=1/60)
    for key in ("density", "heat", "emission"):
        parser.add_argument("--" + key + "-scale", type=float, default=1.)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
    from rt_ipc import RtIpc
    client = RtIpc()
    try:
        def step(dt):
            client.call("fluid.step", dt=dt)

        def effects(op, cfg):
            return client.call("game.effects", operation=op, config=cfg)

        def progress(done, total):
            print(f"GPU bake {done}/{total}", file=sys.stderr, flush=True)

        print(json.dumps(record(step, effects, progress=progress, **vars(args)), allow_nan=False))
    finally:
        client.close()
