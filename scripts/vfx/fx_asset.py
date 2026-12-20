"""Read and write independent RTVFX004 effect assets.

The module deliberately contains no engine dependencies.  ``record_gas`` accepts
the two callbacks used by the external IPC client, while the command line
``record-gas`` command supplies those callbacks through :mod:`rt_ipc`.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import zlib

try:
    from .gpu_solver_bake import _template, _unpack
except ImportError:
    from gpu_solver_bake import _template, _unpack


HEADER = struct.Struct("<8sIIIIHHI")
MAGIC = b"RTVFX004"
MAX_METADATA = 16 * 1024
MAX_PAYLOAD = 64 * 1024 * 1024
KINDS = {"fire": 0, "smoke": 1, "explosion": 2, "steam": 3,
         "liquid": 8, "dem": 9}
KIND_NAMES = {value: key for key, value in KINDS.items()}
FORMATS = {"rgba8": 0, "bc7": 1, "points": 2, "surface": 3}
FORMAT_NAMES = {value: key for key, value in FORMATS.items()}


def _kind(value):
    if isinstance(value, str) and value in KINDS:
        return value, KINDS[value]
    raise ValueError("kind must be fire, smoke, explosion, steam, liquid or dem")


def _format(value):
    if isinstance(value, str) and value in FORMATS:
        return value, FORMATS[value]
    if type(value) is int and value in FORMAT_NAMES:
        return FORMAT_NAMES[value], value
    raise ValueError("format must be rgba8, bc7, points or surface")


def _metadata(kind, duration_s, recipe, payload):
    kind_name, _ = _kind(kind)
    if type(duration_s) not in (int, float) or not math.isfinite(duration_s) or not 0 < duration_s <= 600:
        raise ValueError("duration_s must be finite and in (0, 600]")
    if not isinstance(recipe, dict):
        raise ValueError("recipe must be an object")
    try:
        encoded_recipe = json.dumps(recipe, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("recipe must be JSON serializable") from error
    del encoded_recipe
    return {
        "kind": kind_name,
        "duration_s": duration_s,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "recipe": recipe,
    }


def _payload_bytes(kind_code, edge, frames, fmt_code):
    points_asset = kind_code in (8, 9) and fmt_code == 2
    edge_limit = 512 if points_asset else 256
    if type(edge) is not int or edge % 8 or not 8 <= edge <= edge_limit:
        raise ValueError(f"edge must be an integer multiple of 8 from 8 to {edge_limit}")
    if type(frames) is not int or not 2 <= frames <= 80:
        raise ValueError("frames must be an integer from 2 to 80")
    if kind_code in (0, 1, 2, 3):
        if not 128 <= edge <= 256:
            raise ValueError("gas edge must be from 128 to 256")
        if fmt_code >= 2:
            raise ValueError("gas effects cannot use points format")
        bytes_per_layer = edge * edge * (1 if fmt_code == 1 else 4)
        return frames * 2 * bytes_per_layer
    if kind_code == 8 and fmt_code == 3 and edge == 128:
        return frames * 32**3 * 4
    if kind_code in (8, 9):
        if fmt_code != 2:
            raise ValueError("liquid and dem effects require points format")
        return frames * edge * edge * 8
    raise ValueError("unsupported effect kind")


def write(path, kind, edge, frames, fmt, loop, duration_s, recipe, payload):
    """Write one RTVFX004 file, refusing to replace an existing file."""
    output = Path(path)
    if output.suffix.lower() != ".rtvfx":
        raise ValueError("RTVFX004 output must use the .rtvfx extension")
    kind_name, kind_code = _kind(kind)
    _, fmt_code = _format(fmt)
    if type(loop) is not bool:
        raise ValueError("loop must be bool")
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes-like")
    if isinstance(payload, memoryview):
        payload = payload.cast("B") if payload.c_contiguous else bytes(payload)
    expected = _payload_bytes(kind_code, edge, frames, fmt_code)
    if len(payload) != expected or len(payload) > MAX_PAYLOAD:
        raise ValueError(f"payload must be exactly {expected} bytes")
    document = _metadata(kind_name, duration_s, recipe, payload)
    metadata = json.dumps(document, ensure_ascii=False, allow_nan=False,
                          sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(metadata) > MAX_METADATA:
        raise ValueError("metadata exceeds 16384 bytes")
    crc = zlib.crc32(payload, zlib.crc32(metadata)) & 0xffffffff
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(HEADER.pack(MAGIC, edge, frames, crc, kind_code, fmt_code,
                                 1 if loop else 0, len(metadata)))
        stream.write(metadata)
        stream.write(payload)
    return inspect(output)


def inspect(path):
    """Validate and describe an RTVFX004 asset."""
    source = Path(path)
    with source.open("rb") as stream:
        raw = stream.read(HEADER.size)
        if len(raw) != HEADER.size:
            raise ValueError("missing RTVFX004 header")
        magic, edge, frames, crc, kind_code, fmt_code, flags, metadata_length = HEADER.unpack(raw)
        if magic != MAGIC or kind_code not in KIND_NAMES or fmt_code not in FORMAT_NAMES:
            raise ValueError("unsupported RTVFX004 header")
        if flags not in (0, 1) or not 0 <= metadata_length <= MAX_METADATA:
            raise ValueError("invalid RTVFX004 flags or metadata length")
        expected = _payload_bytes(kind_code, edge, frames, fmt_code)
        if expected > MAX_PAYLOAD:
            raise ValueError("payload exceeds 64 MiB")
        metadata = stream.read(metadata_length)
        if len(metadata) != metadata_length:
            raise ValueError("invalid RTVFX004 size")
        # Verify the file without duplicating a complete clip held by the recorder.
        digest = hashlib.sha256()
        checksum = zlib.crc32(metadata)
        remaining = expected
        while remaining:
            chunk = stream.read(min(remaining, 256 * 1024))
            if not chunk:
                raise ValueError("invalid RTVFX004 size")
            digest.update(chunk)
            checksum = zlib.crc32(chunk, checksum)
            remaining -= len(chunk)
        if stream.read(1):
            raise ValueError("invalid RTVFX004 size")
        if checksum & 0xffffffff != crc:
            raise ValueError("bad RTVFX004 CRC")
        try:
            document = json.loads(metadata.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("invalid RTVFX004 metadata JSON") from error
    if (not isinstance(document, dict) or document.get("kind") != KIND_NAMES[kind_code] or
            not isinstance(document.get("sha256"), str) or
            document["sha256"] != digest.hexdigest() or
            not isinstance(document.get("recipe"), dict)):
        raise ValueError("invalid RTVFX004 metadata")
    duration = document.get("duration_s")
    if type(duration) not in (int, float) or not math.isfinite(duration) or not 0 < duration <= 600:
        raise ValueError("invalid RTVFX004 duration")
    result = dict(document)
    result.update({"magic": MAGIC.decode("ascii"), "edge": edge, "frames": frames,
                   "crc32": crc, "kind_code": kind_code, "format": FORMAT_NAMES[fmt_code],
                   "format_code": fmt_code, "loop": bool(flags), "metadata_bytes": metadata_length,
                   "payload_bytes": expected, "path": str(source)})
    return result


def record_gas(step, effects, domain, destination, *, kind, frames=48, dt=1 / 60,
               tile=96, fmt="bc7", density_scale=1., heat_scale=1., emission_scale=1.,
               loop=False, progress=None, cancelled=None):
    """Capture solver_bake gas frames and write an independent RTVFX004 asset."""
    output = Path(destination)
    if output.exists():
        raise FileExistsError(output)
    if output.suffix.lower() != ".rtvfx" or type(loop) is not bool:
        raise ValueError("expected .rtvfx output and boolean loop")
    kind_name, kind_code = _kind(kind)
    fmt_name, fmt_code = _format(fmt)
    if kind_code not in (0, 1, 2, 3) or fmt_code >= 2:
        raise ValueError("record_gas requires a gas kind and rgba8 or bc7 format")
    if not isinstance(domain, str) or not domain or type(tile) is not int or tile < 1:
        raise ValueError("domain and positive integer tile required")
    if type(dt) not in (int, float) or not math.isfinite(dt) or not 0 < dt <= .1:
        raise ValueError("dt must be finite and in (0, 0.1]")
    scales = (density_scale, heat_scale, emission_scale)
    if not all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in scales):
        raise ValueError("positive finite scales required")
    edge = tile * 2
    _payload_bytes(kind_code, edge, frames, fmt_code)
    expected = 2 * edge * edge * (1 if fmt_code else 4)
    config = dict(domain=domain, tile=tile, format=fmt_name, density_scale=density_scale,
                  heat_scale=heat_scale, emission_scale=emission_scale)
    payload = bytearray()
    previous, space = -1, None
    samples = []
    for index in range(frames):
        if cancelled and cancelled():
            raise InterruptedError("GPU bake cancelled")
        step(dt)
        frame = effects("solver_bake", config)
        data, version, grid = _unpack(frame, config, expected)
        if version <= previous or (space is not None and grid != space):
            raise ValueError("gas version stalled or grid moved during bake")
        previous, space = version, grid
        payload.extend(data)
        samples.append(dict(version=version, source=frame["source"], crc32=frame["crc32"],
                            dispatch_readback_ms=frame.get("dispatch_readback_ms")))
        if progress:
            progress(index + 1, frames)
    if cancelled and cancelled():
        raise InterruptedError("GPU bake cancelled")
    result = write(output, kind_name, edge, frames, fmt_name, loop, frames * dt,
                   {"domain": domain, "tile": tile, "dt": dt, "scales": dict(
                       density=density_scale, heat=heat_scale, emission=emission_scale),
                    "grid": space, "samples": samples}, payload)
    result.update({"config": config, "grid": space, "output": str(output)})
    return result


def _extract(args):
    edge, fmt, data = _template(args.template)
    burst = args.kind == "explosion"
    column = args.column if burst else {"fire": 0, "smoke": 1, "steam": 2}[args.kind]
    start, frames = (0, 48) if burst else (48, 32)
    # RTVFX003 is tiled horizontally. BC7 rows cover four texel rows.
    row_size = edge * 4
    rows = 2 * (edge // 4 if fmt else edge)
    payload = bytearray()
    for row in range(start * rows, (start + frames) * rows):
        offset = (row * 3 + column) * row_size
        payload.extend(data[offset:offset + row_size])
    loop = args.loop if args.loop is not None else args.kind in ("fire", "smoke", "steam")
    duration = args.duration if args.duration is not None else {
        "fire": 1.6, "smoke": 3.2, "steam": 2.4, "explosion": 1.7}[args.kind]
    return write(args.destination, args.kind, edge, frames, fmt, loop, duration,
                 {"source": Path(args.template).name, "column": column, "first": start,
                  "template_crc32": zlib.crc32(data)}, payload)


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("inspect")
    check.add_argument("path", type=Path)
    extract = sub.add_parser("extract")
    extract.add_argument("template", type=Path)
    extract.add_argument("destination", type=Path)
    extract.add_argument("--kind", choices=("fire", "smoke", "steam", "explosion"),
                         default="explosion")
    extract.add_argument("--column", type=int, choices=range(3), default=0)
    extract.add_argument("--duration", type=float)
    extract.add_argument("--loop", action="store_true", default=None)
    gas = sub.add_parser("record-gas")
    gas.add_argument("domain")
    gas.add_argument("destination", type=Path)
    gas.add_argument("--kind", choices=KINDS, required=True)
    gas.add_argument("--frames", type=int, default=48)
    gas.add_argument("--dt", type=float, default=1 / 60)
    gas.add_argument("--tile", type=int, default=96)
    gas.add_argument("--format", choices=("rgba8", "bc7"), default="bc7")
    gas.add_argument("--loop", action="store_true")
    for key in ("density", "heat", "emission"):
        gas.add_argument("--" + key + "-scale", type=float, default=1.)
    args = parser.parse_args()
    if args.command == "inspect":
        print(json.dumps(inspect(args.path), allow_nan=False, indent=2))
    elif args.command == "extract":
        print(json.dumps(_extract(args), allow_nan=False))
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
        from rt_ipc import RtIpc
        client = RtIpc()
        try:
            cli_args = dict(domain=args.domain, destination=args.destination, kind=args.kind,
                            frames=args.frames, dt=args.dt, tile=args.tile, fmt=args.format,
                            loop=args.loop, density_scale=args.density_scale,
                            heat_scale=args.heat_scale, emission_scale=args.emission_scale)
            result = record_gas(lambda value: client.call("fluid.step", dt=value),
                                lambda operation, config: client.call("game.effects", operation=operation,
                                                                      config=config),
                                progress=lambda done, total: print(f"GPU bake {done}/{total}",
                                                                    file=sys.stderr, flush=True),
                                **cli_args)
            print(json.dumps(result, allow_nan=False))
        finally:
            client.close()


if __name__ == "__main__":
    _main()
