"""Turn the painted feather atlases into the ones the birds use.

feathers_<species>_painted.png -> feathers_<species>.png. Only the flight and tail cells change: their
broad colour is pulled to one tone per cell, so the exposed half of a folded wing has no pale band.
Barbs, bars and the shaft are kept.
"""
from pathlib import Path

import cv2
import numpy as np

TEXTURES = Path(__file__).resolve().parents[2] / "RayTrophiStudio/assets/characters/textures"
# cell index -> (target sRGB 0..255, strength)
TONES = {
    "hawk": {0: ((104, 92, 80), 0.85)},
    "crow": {0: ((44, 46, 56), 0.9), 2: ((44, 46, 56), 0.9), 4: ((46, 49, 60), 0.6), 1: ((66, 66, 72), 0.8),
             3: ((66, 66, 72), 0.8), 7: ((66, 66, 72), 0.8)},
    "owl": {0: ((110, 90, 72), 0.75), 2: ((122, 100, 78), 0.70)},
    "gull": {0: ((52, 54, 58), 0.85), 2: ((242, 242, 244), 0.85), 4: ((190, 194, 202), 0.75)},
    "duck": {0: ((122, 114, 106), 0.70), 2: ((192, 188, 184), 0.70)},
}


def main() -> None:
    for species, cells in TONES.items():
        atlas = cv2.imread(str(TEXTURES / f"feathers_{species}_painted.png")).astype(np.float32)
        size = atlas.shape[0] // 4
        for cell, (rgb, strength) in cells.items():
            y, x = cell // 4 * size, cell % 4 * size
            tile = atlas[y:y + size, x:x + size]
            broad = cv2.GaussianBlur(tile, (0, 0), size / 14, borderType=cv2.BORDER_REPLICATE)
            target = broad * (1 - strength) + np.float32(rgb[::-1]) * strength
            detail = np.clip(tile / np.maximum(broad, 4), 0.45, 1.7)
            atlas[y:y + size, x:x + size] = detail * target
        cv2.imwrite(str(TEXTURES / f"feathers_{species}.png"), np.clip(atlas, 0, 255).astype(np.uint8))


if __name__ == "__main__":
    main()
