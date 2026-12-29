"""Generate circular bird iris textures (512x512 RGB PNG, 0.96 radius on pure black).
Matches iris_hawk.png / iris_crow.png format for OWL, DUCK, and GULL.

Usage:
    python scripts/character/paint_bird_iris.py OUT_DIR [owl duck gull]
"""
import os
import sys
import numpy as np
import cv2

SPECIES = {
    "owl": {
        "outer_rgb": (110, 52, 8),
        "mid_rgb": (196, 118, 22),
        "inner_rgb": (228, 162, 42),
        "mottle_rgb": (78, 36, 6),
        "pupil_frac": 0.50,
        "fiber_amp": 0.24,
        "seed": 31,
    },
    "duck": {
        "outer_rgb": (34, 20, 12),
        "mid_rgb": (76, 46, 26),
        "inner_rgb": (106, 66, 36),
        "mottle_rgb": (26, 16, 10),
        "pupil_frac": 0.46,
        "fiber_amp": 0.16,
        "seed": 47,
    },
    "gull": {
        "outer_rgb": (176, 158, 52),
        "mid_rgb": (228, 214, 96),
        "inner_rgb": (244, 234, 146),
        "mottle_rgb": (132, 116, 38),
        "pupil_frac": 0.36,
        "fiber_amp": 0.18,
        "seed": 59,
    },
}


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def angular_noise(theta, freq, seed):
    rng = np.random.default_rng(seed)
    n = int(freq)
    vals = rng.normal(0.0, 1.0, n).astype(np.float32)
    idx = (theta / (2.0 * np.pi) % 1.0) * n
    i0 = np.floor(idx).astype(int) % n
    i1 = (i0 + 1) % n
    f = idx - np.floor(idx)
    f = f * f * (3.0 - 2.0 * f)
    return vals[i0] * (1.0 - f) + vals[i1] * f


def make_iris(spec, size=512):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5
    radius = size * 0.5 * 0.96
    dx = (xx - cx) / radius
    dy = (yy - cy) / radius
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx) + np.pi

    seed = spec["seed"]
    outer = np.array(spec["outer_rgb"], dtype=np.float32)
    mid = np.array(spec["mid_rgb"], dtype=np.float32)
    inner = np.array(spec["inner_rgb"], dtype=np.float32)
    mottle_col = np.array(spec["mottle_rgb"], dtype=np.float32)
    pf = spec["pupil_frac"]

    t_rad = np.clip((r - pf) / max(1.0 - pf, 1e-4), 0.0, 1.0)
    base = inner * (1.0 - smoothstep(t_rad, 0.0, 0.45))[..., None] + mid * smoothstep(t_rad, 0.0, 0.45)[..., None]
    out_mix = smoothstep(t_rad, 0.45, 0.95)[..., None]
    base = base * (1.0 - out_mix) + outer * out_mix

    # Fine radial iris fibers
    f1 = angular_noise(theta, 180, seed + 1)
    f2 = angular_noise(theta + 0.08 * np.sin(r * 14.0), 320, seed + 2)
    f3 = angular_noise(theta, 72, seed + 3)
    fibers = (0.45 * f1 + 0.35 * f2 + 0.20 * f3)
    amp = spec["fiber_amp"] * (0.4 + 0.6 * np.sin(np.pi * np.clip(t_rad, 0.0, 1.0)))
    base = base * (1.0 + amp * fibers)[..., None]

    # Subtle concentric stromal rings & mottling
    rng = np.random.default_rng(seed + 10)
    m_small = rng.normal(0.0, 1.0, (24, 24)).astype(np.float32)
    mottle = cv2.resize(m_small, (size, size), interpolation=cv2.INTER_CUBIC)
    mottle_w = np.clip((mottle + 0.3) * 0.28, 0.0, 0.45) * smoothstep(t_rad, 0.15, 0.85)
    base = base * (1.0 - mottle_w[..., None]) + mottle_col * mottle_w[..., None]

    ring = np.exp(-((t_rad - 0.68) / 0.14) ** 2) * 0.18
    base = base * (1.0 - ring[..., None])

    # Dark outer limbal ring
    limbal = smoothstep(r, 0.84, 0.98)
    base = base * (1.0 - 0.82 * limbal[..., None])

    # Crisp slightly feathered round black pupil
    pupil_mask = 1.0 - smoothstep(r, pf - 0.015, pf + 0.018)
    base = base * (1.0 - pupil_mask[..., None])

    # Outer iris alpha edge onto pure black background
    edge = 1.0 - smoothstep(r, 0.985, 1.015)
    img = np.clip(base * edge[..., None], 0.0, 255.0).astype(np.uint8)
    return img


def main():
    if len(sys.argv) < 2:
        print("usage: paint_bird_iris.py OUT_DIR [owl duck gull]")
        sys.exit(2)
    out_dir = sys.argv[1]
    names = [a.lower() for a in sys.argv[2:]] if len(sys.argv) > 2 else list(SPECIES.keys())
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        spec = SPECIES[name]
        rgb = make_iris(spec, 512)
        path = os.path.join(out_dir, f"iris_{name}.png")
        cv2.imwrite(path, rgb[..., ::-1])
        print(f"wrote {path} ({rgb.shape[1]}x{rgb.shape[0]})")


if __name__ == "__main__":
    main()
