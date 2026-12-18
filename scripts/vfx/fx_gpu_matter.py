"""Record liquid and DEM RTVFX clips from device-resident solver buffers."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import zlib

if __package__:
    from .fx_asset import MAX_PAYLOAD, write
else:
    from fx_asset import MAX_PAYLOAD, write


_LANES = {"liquid", "dem"}
_FORMATS = {"liquid": "surface", "dem": "points"}
_POINTS_MAX_EDGE = 512


def _finite_vec(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must be [x,y,z]")
    result = [float(item) for item in value]
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} must be finite")
    return result


def _config(domain, lane, fmt, edge, center, half_extent_m, radius_m, dt, foam_gain):
    if not isinstance(domain, str) or not domain or lane not in _LANES:
        raise ValueError("domain and lane must be valid")
    if fmt not in ("surface", "points"):
        raise ValueError("format must be surface or points")
    if lane == "dem" and fmt != "points":
        raise ValueError("DEM GPU bake requires points format")
    edge_limit = _POINTS_MAX_EDGE if fmt == "points" else 256
    if type(edge) is not int or edge < 8 or edge > edge_limit or edge % 8:
        raise ValueError(f"edge must be a multiple of 8 from 8 to {edge_limit}")
    if fmt == "surface" and edge != 128:
        raise ValueError("surface edge must be 128")
    if not math.isfinite(half_extent_m) or half_extent_m <= 0:
        raise ValueError("half_extent_m must be positive and finite")
    if not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("radius_m must be positive and finite")
    if not math.isfinite(dt) or not 0 < dt <= .1:
        raise ValueError("dt must be finite and in (0, .1]")
    if not math.isfinite(foam_gain) or foam_gain < 0:
        raise ValueError("foam_gain must be finite and non-negative")
    return {"domain": domain, "lane": lane, "format": fmt, "edge": edge,
            "center": _finite_vec(center, "center"), "half_extent_m": float(half_extent_m),
            "radius_m": float(radius_m), "dt": float(dt), "foam_gain": float(foam_gain)}


def record(step, effects, domain, destination, *, lane, center, half_extent_m,
           frames=8, edge=128, dt=1 / 60, radius_m=.02, foam_gain=1., fmt=None,
           loop=False, duration_s=None, progress=None, cancelled=None, isolated=False):
    """Bake each frame through ``matter_arm`` and ``matter_finish`` IPC calls."""
    output = Path(destination)
    if output.exists():
        raise FileExistsError(output)
    if type(frames) is not int or not 2 <= frames <= 80:
        raise ValueError("frames must be between 2 and 80")
    if lane not in _LANES or type(isolated) is not bool or (isolated and lane != "dem"):
        raise ValueError("only DEM supports isolated collision baking")
    if output.suffix.lower() != ".rtvfx":
        raise ValueError("expected .rtvfx destination")
    fmt = fmt or _FORMATS[lane]
    config = _config(domain, lane, fmt, edge, center, half_extent_m, radius_m, dt, foam_gain)
    if (half_extent_m < 1e-6 or not 1e-6 <= radius_m / half_extent_m <=
            (.25 if fmt == "surface" else 1.) or foam_gain > 100):
        raise ValueError("invalid GPU matter bounds, support radius or foam gain")
    config["isolated"] = isolated
    expected = 32**3 * 4 if fmt == "surface" else edge * edge * 8
    if expected * frames > MAX_PAYLOAD:
        raise ValueError(f"matter payload exceeds 64 MiB, use at most {MAX_PAYLOAD // expected} frames")
    payload = bytearray()
    versions = []
    dispatch_ms = []
    for index in range(frames):
        if cancelled and cancelled():
            raise InterruptedError("GPU matter export cancelled")
        armed = effects("matter_arm", config)
        if not isinstance(armed, dict) or not isinstance(armed.get("ticket"), int):
            raise RuntimeError("matter_arm did not return a ticket")
        ticket = armed["ticket"]
        try:
            step(dt)
            result = effects("matter_finish", {"ticket": ticket})
            if (not isinstance(result, dict) or result.get("lane") != lane or
                    result.get("format") != fmt or result.get("edge") != edge):
                raise RuntimeError("matter_finish returned an invalid lane")
            try:
                raw = bytes.fromhex(result.get("payload_hex", ""))
            except (TypeError, ValueError) as error:
                raise RuntimeError("matter_finish returned invalid hex") from error
            if len(raw) != expected or result.get("bytes") != expected:
                raise RuntimeError("matter_finish returned an invalid payload")
            if result.get("crc32") != (zlib.crc32(raw) & 0xffffffff):
                raise RuntimeError("matter_finish returned a bad CRC")
            count = result.get("count")
            if type(count) is not int or not 0 < count <= (
                    2000000 if fmt == "surface" else edge * edge // 2):
                raise RuntimeError("matter_finish returned an invalid count")
            timing = result.get("dispatch_readback_ms", 0.0)
            if not isinstance(timing, (int, float)) or not math.isfinite(timing) or timing < 0:
                raise RuntimeError("matter_finish returned an invalid timing")
            payload.extend(raw)
            versions.append(count)
            dispatch_ms.append(float(timing))
        except BaseException:
            try:
                effects("matter_cancel", {"ticket": ticket})
            except Exception:
                # Successful finish consumes the ticket even on local CRC failure.
                pass
            raise
        if progress:
            progress(index + 1, frames)
    recipe = {"domain": domain, "lane": lane, "center": config["center"],
              "half_extent_m": float(half_extent_m), "radius_m": float(radius_m),
              "dt": float(dt), "foam_gain": float(foam_gain), "counts": versions,
              "dispatch_readback_ms": dispatch_ms, "source": "gpu_matter", "isolated": isolated}
    return write(output, lane, edge, frames, fmt, loop,
                 duration_s if duration_s is not None else dt * frames, recipe, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain")
    parser.add_argument("lane", choices=sorted(_LANES))
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--edge", type=int, default=128)
    parser.add_argument("--center", nargs=3, type=float, default=(0., 0., 0.))
    parser.add_argument("--half-extent-m", type=float, default=1.)
    parser.add_argument("--radius-m", type=float, default=.02)
    parser.add_argument("--dt", type=float, default=1 / 60)
    parser.add_argument("--foam-gain", type=float, default=1.)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--format", choices=("points", "surface"))
    parser.add_argument("--isolated", action="store_true",
                        help="DEM only: omit scene and kinematic colliders for this step")
    args = parser.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
    from rt_ipc import RtIpc
    ipc = RtIpc()
    try:
        result = record(lambda dt: ipc.call("fluid.step", dt=dt),
                        lambda operation, config: ipc.call("game.effects", operation=operation,
                                                            config=config),
                        args.domain, args.output, lane=args.lane, center=args.center,
                        half_extent_m=args.half_extent_m, frames=args.frames, edge=args.edge,
                        dt=args.dt, radius_m=args.radius_m, foam_gain=args.foam_gain,
                        loop=args.loop, isolated=args.isolated, fmt=args.format,
                        progress=lambda i, n: print(f"{i}/{n}", flush=True))
        print(result)
    finally:
        ipc.close()


if __name__ == "__main__":
    main()
