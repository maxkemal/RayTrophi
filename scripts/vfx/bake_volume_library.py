"""Offline RTVFX003 volume library. Run from repo root with -o <file.rtvfx>."""
import argparse
from pathlib import Path
import struct
import zlib

import numpy as np

from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from loop_fields import field

HEADER = struct.Struct("<8sIIIIHH")
BURST = 48
LOOP = 32
KINDS = ("fire", "smoke", "steam")


def _gas_files(gas_dir):
    files = sorted(Path(gas_dir).glob("*.npz"))
    if not 2 <= len(files) <= BURST:
        raise ValueError("--gas-dir must contain 2..48 .npz files")
    return files


def _read_gas(path, expected=None):
    with np.load(path, allow_pickle=False) as archive:
        required = ("density", "temperature", "origin", "voxel_m", "version")
        missing = [key for key in required if key not in archive]
        if missing:
            raise ValueError(f"{path.name}: missing {', '.join(missing)}")
        density = np.asarray(archive["density"], dtype=np.float32)
        temperature = np.asarray(archive["temperature"], dtype=np.float32)
        origin = np.asarray(archive["origin"], dtype=np.float32)
        voxel_m = np.asarray(archive["voxel_m"])
        version = np.asarray(archive["version"])
        domain = archive["domain"].item() if "domain" in archive else None
        if "lane" in archive and archive["lane"].item() != "gas":
            raise ValueError(f"{path.name}: expected gas lane")
    if version.dtype.kind not in "iu" or version.size != 1 or version.item() < 0:
        raise ValueError(f"{path.name}: expected nonnegative integer version")
    if not density.size or density.size > 16777216:
        raise ValueError(f"{path.name}: invalid gas cell count")
    if density.ndim != 3 or temperature.shape != density.shape:
        raise ValueError(f"{path.name}: density and temperature must be matching [z,y,x]")
    if origin.shape != (3,) or voxel_m.size != 1 or version.size != 1:
        raise ValueError(f"{path.name}: origin, voxel_m, or version has invalid shape")
    if not (np.isfinite(density).all() and np.isfinite(temperature).all() and
            np.isfinite(origin).all() and np.isfinite(voxel_m).all() and
            np.isfinite(version).all()):
        raise ValueError(f"{path.name}: gas arrays and metadata must be finite")
    if np.any(np.asarray(voxel_m) <= 0):
        raise ValueError(f"{path.name}: voxel_m must be positive")
    if np.any(np.asarray(density) < 0):
        raise ValueError(f"{path.name}: density must be non-negative")
    item = (density, temperature, origin, float(voxel_m.reshape(-1)[0]),
            int(version.item()), domain)
    if expected is not None:
        shape, ref_origin, ref_voxel, ref_domain = expected
        if (domain != ref_domain or density.shape != shape or not np.array_equal(origin, ref_origin) or
                float(voxel_m.reshape(-1)[0]) != ref_voxel):
            raise ValueError(f"{path.name}: gas frames do not share shape/space")
    return item


def _resample_gas(frame, side, density_scale, heat_scale):
    """Fit one [z,y,x] gas volume into a centered 32 x side x side volume."""
    density, temperature = frame[:2]
    target = np.array((32, side, side), dtype=np.int32)
    # Each texture axis spans the same world distance, at different sample counts.
    scale = target.astype(np.float64) / max(density.shape)
    fitted = np.maximum(1, np.rint(np.array(density.shape) * scale).astype(np.int32))
    # zoom is used one frame at a time, keeping peak memory bounded by two fields.
    factors = fitted / np.array(density.shape, dtype=np.float64)
    d_small = zoom(density, factors, order=1, mode="constant", cval=0, prefilter=False)
    t_small = zoom(temperature, factors, order=1, mode="constant", cval=0, prefilter=False)
    d = np.zeros(tuple(target), dtype=np.float32)
    heat = np.zeros_like(d)
    offset = (target - fitted) // 2
    end = offset + fitted
    slices = tuple(slice(int(a), int(b)) for a, b in zip(offset, end))
    d[slices] = d_small.astype(np.float32, copy=False) * density_scale
    heat[slices] = t_small.astype(np.float32, copy=False) * heat_scale
    d = np.clip(d, 0, 1)
    heat = np.clip(heat, 0, 1)
    return d, heat, heat, None


def gas_frames(gas_dir, side, density_scale=1.0, heat_scale=1.0):
    """Yield 48 packed gas frames, temporally interpolated from ordered NPZ files."""
    if (not np.isfinite(density_scale) or not np.isfinite(heat_scale) or
            density_scale <= 0 or heat_scale <= 0):
        raise ValueError("density_scale and heat_scale must be positive")
    files = _gas_files(gas_dir)
    expected = None
    previous = -1
    lower = -1
    right = None
    for index in range(BURST):
        base, fraction = divmod(index * (len(files) - 1), BURST - 1)
        while lower < base:
            lower += 1
            if lower == 0:
                first = _read_gas(files[0])
                expected = (first[0].shape, first[2], first[3], first[5])
                previous = first[4]
                right = _resample_gas(first, side, density_scale, heat_scale)
                del first
            left = right
            if lower + 1 < len(files):
                frame = _read_gas(files[lower + 1], expected)
                if frame[4] <= previous:
                    raise ValueError("gas frame version values must increase")
                previous = frame[4]
                right = _resample_gas(frame, side, density_scale, heat_scale)
                del frame
        amount = fraction / (BURST - 1)
        density = left[0] * (1 - amount) + right[0] * amount
        heat = left[1] * (1 - amount) + right[1] * amount
        yield density, heat, heat, None


def pack(frame):
    """Two 2x2 tiles of four z slices each. No projection or camera-facing UVs."""
    density, heat, emit, _ = frame
    nz, h, w = density.shape
    if nz % 8 or h != w or not all(np.isfinite(a).all() for a in frame[:3]):
        raise ValueError("invalid volume")
    density = np.clip(density, 0, 1)

    def reduce(a):
        return a.reshape(8, nz // 8, h, w).mean(axis=1)

    d = reduce(density)
    # Filter premultiplied values spatially and temporally; unassociate in shader.
    optical = np.cumsum(d[:, ::-1], axis=1)[:, ::-1] * (8 / h)
    sky = np.exp(-optical)
    voxels = np.stack([d, reduce(density * heat), reduce(density * emit), d * sky], -1)
    pixels = np.clip(voxels * 255 + .5, 0, 255).astype(np.uint8)
    return pixels.reshape(2, 2, 2, h, w, 4).transpose(0, 1, 3, 2, 4, 5).reshape(
        2, 2*h, 2*w, 4)


def rolling_burst(side, variant):
    """An expanding core with smaller, cooler rolls curling over its surface."""
    axis = np.linspace(-1, 1, side, dtype=np.float32)
    z, y, x = np.meshgrid(np.linspace(-1, 1, 32, dtype=np.float32), axis, axis,
                          indexing="ij")
    rng = np.random.default_rng(9137 + 127 * variant)
    noise = gaussian_filter(rng.standard_normal((48,)*3, dtype=np.float32), 1.1, mode="wrap")
    noise /= noise.std()
    rolls = []
    for i in range(11):
        angle = i * 2.4 + variant * 1.9
        rolls.append((.54*np.cos(angle), rng.uniform(-.26, .55),
                      .48*np.sin(angle), rng.uniform(.24, .42)))
    for index in range(BURST):
        age = index / (BURST-1)
        expansion = 1 - np.exp(-10*age)
        scale = .15 + .66*expansion
        root = -.66 + 2.06*age - 1.08*age**2
        u, v, w = x/scale, (y-root)/scale, z/scale
        radial = np.sqrt(u*u + w*w)
        q = np.stack((w, v - age*1.5, u))

        def eddy(freq, shift):
            return map_coordinates(noise, q*freq + shift, order=1,
                                   mode="grid-wrap", prefilter=False)

        curl = eddy(5, 11)
        q[1] += .10*curl + .16*np.sin(6*radial - age*8)
        q[2] += .08*eddy(6, 27)
        fold = eddy(10, 23)
        grit = eddy(21, 7)
        shell = .67 - np.sqrt(radial**2 + (v-.08)**2)
        for cx, cy, cz, r in rolls:
            dist = np.sqrt((u-cx)**2 + (v-cy)**2 + (w-cz)**2)
            shell = np.maximum(shell, r - dist)
        skin = shell + .083*curl + .041*fold + .019*grit
        # Cold channels separate lobes even when the viewing ray crosses the core.
        # Coherent sheets survive averaging over each of the eight depth bins.
        sheet = np.stack((w*2.4, (v-.85*age)*8 + .73*curl, u*8 + .6*fold))
        ridge = map_coordinates(noise, sheet+15, order=1, mode="grid-wrap", prefilter=False)
        seam = np.exp(-((ridge + .18*grit) / .48)**2)
        density = np.clip((skin+.055)*6, 0, 1) * np.clip(.82+.13*curl, .36, 1)
        heat = np.clip(.88 + .49*skin + .15*curl + .08*grit - .61*seam, 0, 1)
        emit = np.clip(1.32*heat - .18*seam, 0, 1)
        yield density, heat, emit, None


def frames(side, gas_dir=None, density_scale=1.0, heat_scale=1.0):
    sources = [rolling_burst(side, i) for i in range(3)]
    gas = gas_frames(gas_dir, side, density_scale, heat_scale) if gas_dir else None
    for _ in range(BURST):
        first = next(gas) if gas is not None else next(sources[0])
        yield np.concatenate([pack(first), pack(next(sources[1])), pack(next(sources[2]))], axis=2)
    for i in range(LOOP):
        yield np.concatenate([pack(field(k, i / LOOP, side)) for k in KINDS], axis=2)


def header(side, payload, compressed):
    if side % 4 or not 64 <= side <= 128:
        raise ValueError("tile must be 64..128 in steps of four")
    if len(payload) != (BURST + LOOP) * 2 * 12 * side**2 * (1 if compressed else 4):
        raise ValueError("invalid payload length")
    return HEADER.pack(b"RTVFX003", side*2, BURST + LOOP, zlib.crc32(payload),
                       3, int(compressed), 7)


def bake(path, side, compressed, gas_dir=None, density_scale=1.0, heat_scale=1.0):
    if path.suffix != ".rtvfx" or side % 4 or not 64 <= side <= 128:
        raise ValueError("expected .rtvfx and tile 64..128 in steps of four")
    if compressed:
        from bc7_volume import encode, decode
    data = bytearray()
    squared = np.zeros(4)
    worst = np.zeros(4)
    for index, planes in enumerate(frames(side, gas_dir, density_scale, heat_scale)):
        for plane in planes:
            if compressed:
                payload = encode(plane)
                diff = decode(payload, 6*side, 2*side).astype(np.float32) - plane
                squared += np.mean(diff**2, axis=(0, 1))
                worst = np.maximum(worst, np.max(np.abs(diff), axis=(0, 1)))
                data.extend(payload)
            else:
                data.extend(plane.tobytes())
        if index % 10 == 9:
            print(index + 1, "frames", flush=True)
    if compressed:
        print("RMSE / max in bytes", np.sqrt(squared / 160), worst)
    blob = header(side, data, compressed) + data
    with path.open("xb" if gas_dir is not None else "wb") as stream:
        stream.write(blob)
    print(path, len(blob), hex(zlib.crc32(data)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, required=True)
    parser.add_argument("--tile", type=int, default=96)
    parser.add_argument("--bc7", action="store_true")
    parser.add_argument("--gas-dir", type=Path,
                        help="2..48 ordered NPZ gas frames replacing explosion variant 0")
    parser.add_argument("--density-scale", type=float, default=1.0)
    parser.add_argument("--heat-scale", type=float, default=1.0)
    args = parser.parse_args()
    bake(args.o, args.tile, args.bc7, args.gas_dir, args.density_scale, args.heat_scale)
