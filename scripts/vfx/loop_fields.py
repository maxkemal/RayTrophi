"""Small deterministic, seamless procedural fields for looping VFX caches.

The public :func:`field` function returns channels in ``[depth, y, x]`` order,
matching ``bake_vfx_cache._project``.  ``phase`` is a normalized cycle position;
the temporal motion is made from periodic sine/cosine offsets, so the endpoints
of a loop are exactly the same (including the returned flow).
"""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


_KINDS = {"fire", "smoke", "steam"}
_NOISE_SIZE = 48


@lru_cache(maxsize=3)
def _noise(kind: str) -> np.ndarray:
    """Build one stable, tileable noise volume per field kind."""
    seeds = {"fire": 19031, "smoke": 29041, "steam": 39071}
    rng = np.random.default_rng(seeds[kind])
    value = rng.standard_normal((_NOISE_SIZE,) * 3).astype(np.float32)
    # Periodic boundary conditions are important when the advected sample wraps.
    value = gaussian_filter(value, sigma=(1.0, 1.3, 1.3), mode="wrap")
    value -= value.mean()
    value /= max(float(value.std()), 1.0e-6)
    return value.astype(np.float32)


def _smooth_edge(value: np.ndarray, inner: float = 0.82) -> np.ndarray:
    """Smoothly fade a normalized coordinate mask to zero at the boundary."""
    return np.clip((1.0 - value) / max(1.0 - inner, 1.0e-5), 0.0, 1.0) ** 2


def field(kind: str, phase: float, side: int, depth: int = 32):
    """Return ``(density, heat, emission, flow)`` for one looping VFX frame.

    ``kind`` is ``"fire"`` (hot turbulent debris plume), ``"smoke"`` (a dark
    rising column), or ``"steam"`` (cold, heavy pressurized vapor).  Channels
    are float32 arrays shaped ``(depth, side, side)`` and clipped to ``[0, 1]``.
    Flow is a ``(u, v)`` tuple in UV units per frame, suitable for the baker.
    """
    if kind not in _KINDS:
        raise ValueError(f"unknown field kind {kind!r}; expected fire, smoke, or steam")
    if not isinstance(side, (int, np.integer)) or not 4 <= side <= 512:
        raise ValueError("side must be an integer in 4..512")
    if not isinstance(depth, (int, np.integer)) or not 2 <= depth <= 256:
        raise ValueError("depth must be an integer in 2..256")
    phase = float(phase) % 1.0
    grid_x = np.linspace(-1.0, 1.0, int(side), dtype=np.float32)
    grid_y = np.linspace(-1.0, 1.0, int(side), dtype=np.float32)
    grid_z = np.linspace(-1.0, 1.0, int(depth), dtype=np.float32)
    z, y, x = np.meshgrid(grid_z, grid_y, grid_x, indexing="ij")
    noise = _noise(kind)

    height = .5 * (y + 1)
    boundary = _smooth_edge(np.maximum.reduce([np.abs(x), np.abs(y), np.abs(z)]))
    angle = np.float32(2 * np.pi * phase)

    # Moving once through the periodic lattice transports structure upward.
    # Keep large eddies and fine folds on different trajectories.
    def roll(scale, offset):
        coords = np.stack((z * scale + offset, height * 1.45 - phase,
                           x * scale + .045 * np.sin(angle + y * 4)))
        return map_coordinates(noise, coords * _NOISE_SIZE, order=1,
                               mode="grid-wrap", prefilter=False)

    curl = roll(.23, .17)
    fold = roll(.52, .63)
    if kind == "fire":
        # Unequal, tapering jets lean independently as they rise off the bed.
        jets = np.zeros_like(x)
        for i, (cx, cz, reach, width) in enumerate((
                (-.53, .08, .48, .18), (-.28, -.19, .68, .17),
                (.01, .04, .91, .23), (.28, .19, .58, .16), (.51, -.08, .43, .18))):
            wave = i * 2.39 + angle
            tip = reach + .09 * np.sin(wave) + .055 * np.sin(2*wave + i)
            u = height / tip
            dx = x - cx + (.025 + .13*height) * curl + .13 * u * np.sin(wave - 8*height)
            dz = z - cz + .09 * u * np.cos(wave - 6*height) + .04 * fold
            r = np.sqrt(dx*dx + .68*dz*dz) / width
            fuel = 1.28 - r - .84*u + .19*fold + .12*curl
            jets = np.maximum(jets, np.clip(fuel * 1.95, 0, 1)
                              * np.clip((1.1 - u + .07*curl) * 7, 0, 1))
        bed = np.exp(-((x/.61)**4 + (z/.28)**2 + ((height-.11)/.12)**2))
        plume = np.maximum(jets, bed * np.clip(.86 + .22*fold, 0, 1))
        density = np.clip(plume * (.87 + .14*curl), 0, 1) * boundary
        heat = np.clip(.17 + .92*plume - .18*height + .16*fold, 0, 1)
        emission = np.clip(heat * 1.18, 0, 1)
        flow = (np.full_like(density, .003 + .001 * np.cos(angle)),
                np.full_like(density, -.010 - .004 * height))
    elif kind == "smoke":
        # Broaden in billows above a narrow throat, then break the crown up.
        center = .08 * np.sin(angle - 6*height) + .11 * height * curl
        radius = (.14 + .39*height) * (1 - .38 * height**4)
        radial = np.sqrt((x-center)**2 + (z + .09*height*fold)**2) / radius
        shell = np.clip(1.15 - radial + .26*curl + .14*fold, 0, 1)
        cap = np.clip((.94 - height + .06*curl)*7, 0, 1)
        density = shell * cap * boundary * (.65 - .19*height)
        heat = np.zeros_like(density)
        emission = np.zeros_like(density)
        flow = (np.full_like(density, .004), np.full_like(density, -.006))
    else:
        center = .04 * np.sin(angle) + .11 * height * curl
        jet = np.exp(-((x-center)**2 + (z+.045*fold)**2) / (.12+.16*height)**2)
        fog = np.exp(-height*7 - (x/.49)**2 - (z/.45)**2)
        heavy = .85 * jet * np.clip(1.12 - height*1.55 + .16*curl, 0, 1) + fog
        density = np.clip(heavy * (.72+.16*fold), 0, 1) * boundary
        heat = .018 * density
        emission = np.zeros_like(density)
        flow = (np.full_like(density, .002), np.full_like(density, .0015))

    channels = tuple(np.asarray(channel, dtype=np.float32)
                     for channel in (density, heat, emission))
    return channels + (tuple(np.asarray(component, dtype=np.float32)
                             for component in flow),)

