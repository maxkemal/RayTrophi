"""Bake RTVFX001 from a volume NPZ or a directory of single-frame NPZ files.

Density, temperature and emission are normalized [frame,z,y,x] (+Y up, +Z toward eye).
Optional flow is [frame,3,z,y,x] in forward UV/frame, where +V points down.
"""
import argparse
from pathlib import Path
import struct
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

MAGIC = b"RTVFX001"
MAGIC_V2 = b"RTVFX002"
HEADER = struct.Struct("<8sIII")
HEADER_V2 = struct.Struct("<8sIIIIHH")
RGBA8 = 0
HAS_VARIANTS = 2


def _demo(frames, size):
    """Seeded moving billows in an expanding coordinate system for the bundled burst."""
    rng = np.random.default_rng(1531)
    grid = np.linspace(-1, 1, size, dtype=np.float32)
    z, y, x = np.meshgrid(grid[::2], grid, grid, indexing="ij")
    noise = rng.standard_normal((64, 64, 64), dtype=np.float32)
    noise = gaussian_filter(noise, .85, mode="wrap")
    noise /= noise.std()
    lobes = [(.01, .05, 0, .54), (-.27, .29, .08, .38), (.22, .41, -.1, .32),
             (.45, .12, .05, .29), (-.51, .05, -.08, .26), (.04, -.19, .12, .32)]
    for _ in range(15):
        a = rng.uniform(-.5, 3.7)
        lobes.append((.62*np.cos(a), .53*np.sin(a), rng.uniform(-.29, .29),
                      rng.uniform(.10, .22)))

    def scale(t):
        return .22 + .66*(1-np.exp(-7*t)) + .07*t

    dt = 1/(frames-1)
    for index in range(frames):
        t = index*dt
        s = scale(t)
        rise = -.18 + .47*t
        q = np.stack([z/s, (y-rise)/s, (x-.072*t)/s])
        def turbulence(freq, offset):
            return map_coordinates(noise, q*freq + offset, mode="grid-wrap",
                                   order=1, prefilter=False)
        curl = np.stack([turbulence(4, shift + 2.8*t) for shift in (3, 17, 37)])
        q += .069*curl
        q[1] -= .04*np.sin(q[2]*8 + 4*t)
        detail = (.54*turbulence(8, 7+2*t) + .29*turbulence(17, 13-3*t)
                  + .14*turbulence(36, 27+5*t) + .07*turbulence(68, 31))
        shell = np.full_like(x, -20)
        for cx, cy, cz, radius in lobes:
            dist = np.sqrt((q[2]-cx)**2 + (q[1]-cy)**2 + (q[0]-cz)**2)
            np.maximum(shell, radius-dist, out=shell)
        edge = np.clip((1-np.maximum(np.abs(x), np.abs(y)))*12, 0, 1)
        density = np.clip((shell+.085*detail+.04)*6, 0, 1) * edge
        heat = np.clip(.87 + .29*detail + .6*shell - 1.12*t + .08*curl[1], 0, 1)
        emission = np.clip(heat**2 * (1.22-.32*t), 0, 1)
        expand = scale(t+dt)/s-1
        du = .5*((x-.072*t)*expand + .072*dt)
        dv = -.5*((y-rise)*expand + .47*dt)
        yield density, heat, emission, (du, dv)


def _demo_variant(frames, size, variant):
    """Generate one of three deterministic, tall turbulent plume silhouettes.

    Project a native-resolution XY grid with 48 depth samples.
    """
    rng = np.random.default_rng(6811 + variant * 7919)
    xy_size = max(size, 64)
    z_size = 48
    grid_xy = np.linspace(-1, 1, xy_size, dtype=np.float32)
    grid_z = np.linspace(-1, 1, z_size, dtype=np.float32)
    z, y, x = np.meshgrid(grid_z, grid_xy, grid_xy, indexing="ij")
    noise = rng.standard_normal((64, 64, 64), dtype=np.float32)
    noise = gaussian_filter(noise, .72 + .08 * variant, mode="wrap")
    noise /= max(float(noise.std()), 1.e-6)

    # Each plume gets a different lean, lobe cadence and shell breakup.
    lean = (-.19, .07, .23)[variant]
    sway = (.12, -.17, .21)[variant]
    phase = (0.0, 1.9, 3.7)[variant]
    lobe_sets = (
        [(-.18, -.16, .02, .45), (.22, .03, -.08, .39),
         (-.04, .32, .06, .33), (.38, .46, -.02, .25)],
        [(-.34, -.08, .02, .34), (.02, .08, -.03, .48),
         (.31, .28, .08, .37), (-.14, .51, -.07, .29)],
        [(-.27, -.20, -.04, .37), (.23, -.01, .07, .35),
         (-.13, .26, -.02, .43), (.38, .55, .04, .24)],
    )
    lobes = list(lobe_sets[variant])
    for _ in range(17):
        angle = rng.uniform(-.9, 4.0)
        lobes.append((.53 * np.cos(angle) + .05 * lean,
                      -.12 + .78 * (angle + .9) / 4.9,
                      rng.uniform(-.28, .28), rng.uniform(.09, .22)))

    dt = 1 / (frames - 1)
    for index in range(frames):
        t = index * dt
        scale = .16 + .80 * (1 - np.exp(-5.7 * t)) + .04 * t
        rise = -.66 + 2.06 * t - 1.08 * t * t
        center_x = lean * (t ** .82) + sway * t * (1 - t)
        q = np.stack([z / scale, (y - rise) / scale, (x - center_x) / scale])

        def turbulence(freq, offset):
            return map_coordinates(noise, q * freq + offset, mode="grid-wrap",
                                   order=1, prefilter=False)

        curl = np.stack([turbulence(3.7, shift + phase + 2.4 * t)
                         for shift in (3, 17, 37)])
        q[2] += .075 * curl[0] + .028 * np.sin(q[1] * 7.0 + phase)
        q[1] += .045 * curl[2]
        detail = (.48 * turbulence(8, 7 + phase + 2 * t)
                  + .31 * turbulence(16, 13 - 3 * t + phase)
                  + .15 * turbulence(31, 27 + 5 * t)
                  + .06 * turbulence(57, 31 - phase))

        shell = np.full_like(x, -20)
        for cx, cy, cz, radius in lobes:
            dist = np.sqrt((q[2] - cx) ** 2 + (q[1] - cy) ** 2
                           + (q[0] - cz) ** 2)
            np.maximum(shell, radius - dist, out=shell)
        # Keep the base dense while allowing ragged, high-detail outer edges.
        edge = np.clip((1 - np.maximum(np.abs(x), np.abs(y))) * 12, 0, 1)
        density = np.clip((shell + .10 * detail + .045) * 7.0, 0, 1) * edge
        core = np.clip((shell + .18 * detail + .11) * 5.0, 0, 1)
        heat = np.clip(core * (1.08 - .42 * t) + .20 * detail
                       + .08 * curl[1], 0, 1)
        emission = np.clip(core ** 2.3 * (1.38 - .74 * t), 0, 1)
        expand = ((.16 + .80 * (1 - np.exp(-5.7 * min(t + dt, 1.0)))
                   + .04 * min(t + dt, 1.0)) / scale) - 1
        nt = min(t + dt, 1.)
        next_x = lean * nt**.82 + sway * nt * (1 - nt)
        next_y = -.66 + 2.06 * nt - 1.08 * nt * nt
        du = .5 * ((x - center_x) * expand + next_x - center_x)
        dv = -.5 * ((y - rise) * expand + next_y - rise)
        yield density, heat, emission, (du, dv)


def _read(path):
    with np.load(path, allow_pickle=False) as data:
        d = np.asarray(data["density"], np.float32)
        if d.ndim == 3:
            d = d[None]
        if d.ndim != 4 or min(d.shape) < 1:
            raise ValueError("expected non-empty density [frame,z,y,x]")
        def channel(name):
            v = np.asarray(data[name], np.float32) if name in data else np.zeros_like(d)
            return v[None] if v.ndim == 3 else v
        heat = channel("temperature")
        emit = channel("emission")
        flow = np.asarray(data["flow"], np.float32) if "flow" in data else None
        if flow is not None and flow.ndim == 4:
            flow = flow[None]
        if heat.shape != d.shape or emit.shape != d.shape or (
                flow is not None and flow.shape != (len(d), 3, *d.shape[1:])):
            raise ValueError("volume channel shape mismatch")
        for i in range(len(d)):
            yield d[i], heat[i], emit[i], (flow[i, :2] if flow is not None else None)


def _project(frame, side):
    d, heat, emit, flow = frame
    if any(not np.isfinite(v).all() for v in frame if v is not None):
        raise ValueError("non-finite volume")
    d = np.clip(d, 0, 1)

    def transmission(axis, positive):
        # Optical depth from each voxel centre toward one boundary.
        step = d * (9.0 / d.shape[axis])
        if positive:
            total = np.flip(np.cumsum(np.flip(step, axis), axis=axis), axis)
        else:
            total = np.cumsum(step, axis=axis)
        return np.exp(.5*step-total)

    front = transmission(0, True)
    weight = front * (2*np.sinh(d*(4.5/d.shape[0])))
    alpha = weight.sum(axis=0)
    weight /= np.maximum(alpha, 1.e-7)
    def project(v):
        return np.sum(weight*v, axis=0)
    def light(axis, sign):
        return project(transmission(axis, sign))
    def rgba(*values):
        return np.clip(np.stack(values, -1)*255+.5, 0, 255).astype(np.uint8)

    radiant = project(emit)
    scatter = gaussian_filter(radiant*alpha, max(1, d.shape[2]*.042))
    color = rgba(alpha, project(heat), radiant, scatter)
    sides = rgba(light(2, True), light(2, False), light(1, True), light(1, False))
    uv = [project(v) for v in flow] if flow is not None else [np.zeros_like(alpha)]*2
    depth = rgba(project(front), light(0, False), *((128+v*1024)/255 for v in uv))
    layers = np.stack([color, sides, depth])[:, ::-1]
    if layers.shape[1:3] == (side, side):
        return layers
    coords = np.meshgrid(*(np.linspace(0, n-1, side) for n in d.shape[1:]), indexing="ij")
    result = np.empty((3, side, side, 4), np.uint8)
    for plane in range(3):
        for ch in range(4):
            result[plane, :, :, ch] = map_coordinates(layers[plane, :, :, ch], coords, order=1)
    return result


def bake_vfx_cache(output, *, source=None, source_dir=None, side=128, frames=32,
                   demo_size=None, variants=1):
    if source is not None and source_dir is not None:
        raise ValueError("choose one input")
    if not 4 <= side <= 512 or not 2 <= frames <= 80:
        raise ValueError("expected side 4..512 and frame limit 2..80")
    if variants not in (1, 3):
        raise ValueError("variants must be 1 or 3")
    if variants != 1 and (source is not None or source_dir is not None):
        raise ValueError("RTVFX002 variants are supported for procedural demo input only")
    if source_dir:
        paths = sorted(Path(source_dir).glob("*.npz"))
        sequence = (frame for path in paths for frame in _read(path))
    elif source:
        sequence = _read(source)
    elif variants == 3:
        streams = [_demo_variant(frames, demo_size or side, variant)
                   for variant in range(variants)]

        def variant_sequence():
            for _ in range(frames):
                yield tuple(next(stream) for stream in streams)

        sequence = variant_sequence()
    else:
        sequence = _demo(frames, demo_size or side)
    payload = bytearray()
    count = 0
    for frame in sequence:
        if count == frames or len(payload) + 12 * side * side * variants > 128 * 1024 * 1024:
            raise ValueError("input exceeds frame or byte limit")
        if variants == 1:
            projected = _project(frame, side)
        else:
            projected = np.concatenate([_project(item, side) for item in frame], axis=2)
        payload.extend(projected.tobytes())
        count += 1
    if count < 2:
        raise ValueError("at least two frames required")
    crc = zlib.crc32(payload) & 0xffffffff
    path = Path(output)
    if path.suffix.lower() != ".rtvfx":
        raise ValueError("output must end in .rtvfx")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        if variants == 1:
            stream.write(HEADER.pack(MAGIC, side, count, crc))
        else:
            stream.write(HEADER_V2.pack(MAGIC_V2, side, count, crc, variants, RGBA8, HAS_VARIANTS))
        stream.write(payload)
    return dict(path=str(path), side=side, frames=count, payload_bytes=len(payload),
                crc32=crc, variants=variants,
                shape=([count, 3, side, side, 4] if variants == 1
                       else [count, 3, side, variants, side, 4]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("-i", "--input", type=Path)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--variants", type=int, choices=(1, 3), default=1)
    args = parser.parse_args()
    print(bake_vfx_cache(args.output, source=args.input, source_dir=args.input_dir,
                         side=args.side, frames=args.frames, variants=args.variants))
