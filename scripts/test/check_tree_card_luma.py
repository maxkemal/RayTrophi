"""Compare matched, tightly cropped LOD2/card sRGB captures with tree-only alpha masks.
Usage: python check_tree_card_luma.py lod2.png card.png [lod2b.png cardb.png ...]
Lock exposure, camera and noon sun. Use a separate alpha mask for each silhouette.
"""
import sys
import numpy as np
from PIL import Image


def mean_luma(path):
    with Image.open(path) as image:
        if "A" not in image.getbands():
            raise ValueError(f"{path}: missing tree mask")
        rgba = np.asarray(image.convert("RGBA"), dtype=float) / 255
    weight = rgba[..., 3]
    if not weight.any() or weight.min() > 0:
        raise ValueError(f"{path}: expected isolated tree on transparent background")
    rgb = rgba[..., :3]
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
    return np.average(linear @ [.2126, .7152, .0722], weights=weight)


if __name__ == "__main__":
    if len(sys.argv) < 3 or len(sys.argv) % 2 != 1:
        raise SystemExit(__doc__)
    failed = False
    for reference, card in zip(sys.argv[1::2], sys.argv[2::2]):
        a, b = mean_luma(reference), mean_luma(card)
        if a <= 0:
            raise ValueError("Black reference")
        error = abs(b / a - 1)
        print(f"{card}: LOD2={a:.5f} card={b:.5f} error={error:.2%}")
        failed |= error > .10 + 1e-8
    sys.exit(int(failed))
