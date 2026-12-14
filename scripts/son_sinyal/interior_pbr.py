"""Build standalone RoadValley material samples. Leaves RTP and paint pages intact.

Run python scripts/son_sinyal/interior_pbr.py with the local Bridge scans used by
overhaul_pbr_textures. Albedo is sRGB, the other maps are linear, normal is +Y.
"""
from pathlib import Path

import cv2
import numpy as np

from overhaul_pbr_textures import _get_scan

OUT = Path(__file__).resolve().parents[2] / "local_assets" / "RoadValleyInteriorPBR"
N = 2048


def sat(a):
    return np.clip(a, 0, 1)


def noise(rng, w, h):
    grid = rng.standard_normal((h, w), dtype=np.float32)
    line = np.arange(N, dtype=np.float32) / N
    x, y = np.meshgrid(line * w, line * h)
    return cv2.remap(grid, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)


def panels(rng, wall):
    y, x = np.indices((N, N), dtype=np.float32)
    # Stagger service plates across the wrap. The wall has two unequal courses.
    if wall:
        col = np.searchsorted([384, 1024, 1536], x, side="right")
        u = x - np.array([0, 384, 1024, 1536], np.float32)[col]
        w = np.array([384, 640, 512, 512], np.float32)[col]
        row = (y >= 1344).astype(int)
        v, h = y - row.astype('f') * 1344, 1344 - row.astype('f') * 640
    else:
        row = (y // 512).astype(int)
        shifted = (x + (row % 2).astype('f') * 512) % N
        col = (shifted // 1024).astype(int)
        u, v, w, h = shifted % 1024, y % 512, 1024, 512

    a, b = np.minimum(u, w-u), np.minimum(v, h-v)
    edge = np.minimum(a, b)
    panel = rng.uniform(-9, 9, (4, 4)).astype('f')[row, col]
    seam = sat((7-edge)/5)
    rim = np.hypot(np.maximum(0, 57-a), np.maximum(0, 57-b))
    inset = sat((15-rim)/4)
    lip = sat(1-abs(rim-15)/3)
    screw = np.hypot(a-24, b-24)
    ring = sat(1-abs(screw-9)/2) + sat((4-screw)/2)
    metal = sat((9-screw)/2)
    height = -4*seam - 1.3*inset - 1.2*lip - 1.6*ring + .65*metal
    shade = panel*(1-seam) - 39*seam - 22*lip - 43*ring + 17*metal
    if wall:
        vent = ((row == 1) & ((col == 0) | (col == 3)) & (a > 84)
                & (v > 122) & (v < 282))
        slots = sat((5-abs((v-122) % 20-10))/3)*vent
        bead = sat((9-abs(a-86))/5)*sat((b-96)/24)*(row == 0)
        height += 1.8*bead - 3*slots
        shade += 4*bead - 60*slots
        accent = (v > 1150) & (v < 1182) & (row == 0) & (a > 46)
    else:
        # Alternating short raised bars, interrupted at each inspection frame.
        dx, dy = u % 48 - 24, v % 48 - 24
        sign = 1 - 2*((u//48 + v//48) % 2)
        grip = sat((4-abs(dx + sign*dy)*.707)/3)*sat((21-abs(dx-sign*dy))/4)
        height += .94*grip*inset
        shade += 8*grip*inset
        accent = (a > 71) & (a < 83) & (b > 72) & (b < 155)
    return height, shade, metal, accent, edge, lip


def build(wall):
    name = "wall" if wall else "deck"
    rng = np.random.default_rng(712 if wall else 934)
    height, shade, metal, accent, edge, lip = panels(rng, wall)
    scan = _get_scan("metal_sheet" if wall else "metal_rusty")
    grain = cv2.cvtColor(scan["albedo"], cv2.COLOR_BGR2GRAY).astype('f')
    grain -= grain.mean()
    grain = 43*np.tanh(grain/43)
    cloud = noise(rng, 9, 8) + .55*noise(rng, 32, 38)
    streak = noise(rng, 330, 7 if wall else 85)
    pits = noise(rng, 550, 550)
    wear = .56*cloud + .42*streak + .65*pits + .020*grain
    contact = sat(1-abs(edge-9)/6) + .5*lip
    chip = sat((wear + 1.55*contact - 2.15)*2)
    rust = sat((wear + contact - 1.36)*1.4)*(1-chip)
    shade += 5*cloud + 3*streak + .52*grain + 2*pits
    base = [121, 111, 95] if wall else [76, 72, 65]  # OpenCV BGR
    color = shade[..., None] + np.array(base, 'f')
    for weight, pigment in [(accent*.8, [34, 128, 192]), (rust, [39, 60, 94]),
                            (chip, [159, 166, 171])]:
        color += weight[..., None]*(np.array(pigment, 'f') + .45*shade[..., None] - color)
    height -= .33*chip + .14*rust
    rough = scan["roughness"].astype('f')
    rough = 156 + .62*(rough-rough.mean()) + 12*cloud + 35*rust - 57*chip - 39*metal
    # Add scan slopes to the relief using periodic central differences.
    normal = scan["normal"].astype('f') / 127.5 - 1
    normal *= .47 / np.maximum(.25, normal[:, :, :1])
    normal[:, :, 0] = 1
    for axis, channel, sign in [(0, 1, 1), (1, 2, -1)]:
        normal[:, :, channel] += sign*.5*(np.roll(height, -1, axis)-np.roll(height, 1, axis))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    maps = dict(albedo=color, normal=(normal+1)*127.5, roughness=np.clip(rough, 50, 245),
                metallic=255*sat(metal + chip)*(1-rust), height=128 + height*22)
    for channel, values in maps.items():
        path = OUT / f"{name}_{channel}.png"
        pixels = np.rint(np.clip(values, 0, 255)).astype('uint8')
        if not cv2.imwrite(str(path), pixels):
            raise OSError(path)
        assert np.array_equal(pixels, cv2.imread(str(path), -1))
    return color, normal, rough


def sample(color, normal, rough):
    # Oblique preview light for checking the relief. No lighting baked into albedo.
    lambert = sat(normal @ np.array([.65, .58, -.49], 'f'))
    spec = sat(normal @ np.array([.94, .26, -.22], 'f'))**32
    lit = color*(.47+lambert[..., None]) + (spec*(1-sat(rough/255))*91)[..., None]
    return np.clip(lit, 0, 255).astype('uint8')


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    views = []
    for wall in (True, False):
        lit = sample(*build(wall))
        views.append(np.vstack([cv2.resize(lit, (768, 768), interpolation=cv2.INTER_AREA),
                                lit[1120:1504, 96:864]]))
    if not cv2.imwrite(str(OUT / 'preview.jpg'), np.hstack(views)):
        raise OSError(OUT)
