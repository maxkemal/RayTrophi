"""Generate 4x4 2048x2048 feather atlases (feathers_hawk.png, feathers_crow.png) from bird_body.py colors."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bird_body import CROW, HAWK, OWL, GULL, DUCK  # noqa: E402
from bird_rig import CELL  # noqa: E402


def linear_to_srgb(col: tuple[float, float, float]) -> np.ndarray:
    c = np.clip(np.array(col, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-6), 1.0 / 2.4) - 0.055)


def paint_atlas(species_name: str, spec: dict) -> Image.Image:
    size = 2048
    cell = size // 4  # 512
    C = spec["color"]
    is_hawk = species_name == "hawk"
    is_barred = species_name in ("hawk", "owl")
    seed_map = {"hawk": 101, "crow": 202, "owl": 303, "gull": 404, "duck": 505}
    rng = np.random.default_rng(seed_map.get(species_name, 101))

    cell_colors = {
        "flight": C["flight"],
        "flight_under": C["under"],
        "tail": C["tail"],
        "tail_under": C["under"],
        "greater": tuple(0.45 * np.array(C["covert"]) + 0.55 * np.array(C["flight"])),
        "covert": C["covert"],
        "margin": tuple(0.30 * np.array(C["edge"]) + 0.70 * np.array(C["covert"])),
        "wing_under": C["under"],
        "back": C["back"],
        "nape": C["head"],
        "flank": C["belly"],
        "breast": C["belly"],
        "thigh": C["thigh"],
        "scapular": C["covert"],
        "belly": C["belly"],
        "boot": C["thigh"],
    }

    canvas = np.zeros((size, size, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:cell, 0:cell].astype(np.float32)
    u = xx / float(cell - 1)  # 0..1 across vane
    # V in UV goes bottom (root=0) to top (tip=1), so row 0 at top of image is tip (v=1), bottom is root (v=0)
    v = 1.0 - (yy / float(cell - 1))

    for cname, cidx in CELL.items():
        gx = cidx % 4
        gy = cidx // 4
        x0 = gx * cell
        y0 = gy * cell

        base_col = linear_to_srgb(cell_colors[cname])
        dark_col = linear_to_srgb(C["dark"])
        fringe_col = linear_to_srgb(C["fringe"])
        mark_col = linear_to_srgb(C["mark"])

        patch = np.broadcast_to(base_col[None, None, :], (cell, cell, 3)).copy()

        # Subtle barb striations angled outward from central shaft (u=0.5) toward tip (v=1)
        dist_shaft = np.abs(u - 0.5) * 2.0
        barb_phase = (v - 0.35 * dist_shaft) * 190.0
        barb = 0.5 + 0.5 * np.sin(barb_phase + rng.normal(0.0, 0.25, (cell, cell)))
        patch *= (0.93 + 0.12 * barb[..., None])

        # Faint transverse bars on barred species (hawk, owl) flight / tail / thigh / covert cells
        if is_barred:
            if cname in ("flight", "flight_under"):
                bar_str = float(C["bar"]) * 0.45
                bars = np.clip(np.sin(v * math.pi * 11.0), 0.0, 1.0) ** 2.0
                patch = patch * (1.0 - bar_str * bars[..., None]) + dark_col * (bar_str * bars[..., None])
            elif cname in ("tail", "tail_under"):
                bar_str = float(C["tail_bar"])
                bars = np.clip(np.sin(v * math.pi * 9.0), 0.0, 1.0) ** 2.0
                patch = patch * (1.0 - bar_str * bars[..., None]) + dark_col * (bar_str * bars[..., None])
            elif cname in ("thigh", "boot"):
                bar_str = float(C["thigh_bar"]) * 0.5
                bars = np.clip(np.sin(v * math.pi * 7.0), 0.0, 1.0) ** 2.0
                patch = patch * (1.0 - bar_str * bars[..., None]) + mark_col * (bar_str * bars[..., None])
            elif cname in ("breast", "belly", "flank"):
                # Subtle shaft streak
                drop = np.exp(-((dist_shaft / 0.18) ** 2.0)) * np.clip(v / 0.3, 0.0, 1.0) * 0.35
                patch = patch * (1.0 - drop[..., None]) + mark_col * drop[..., None]

        # Dark tip on flight / tail feathers
        if cname in ("flight", "tail"):
            tip_t = np.clip((v - 0.72) / 0.28, 0.0, 1.0) ** 1.5
            patch = patch * (1.0 - 0.65 * tip_t[..., None]) + dark_col * (0.65 * tip_t[..., None])

        # Soft fringe along outer edge
        edge_t = np.clip((dist_shaft - 0.80) / 0.20, 0.0, 1.0) * float(C["fringe_w"]) * 0.5
        patch = patch * (1.0 - edge_t[..., None]) + fringe_col * edge_t[..., None]

        # Central shaft line (rachis)
        shaft_w = 0.018 * (1.0 - 0.65 * v) + 0.004
        shaft_t = np.exp(-((dist_shaft / shaft_w) ** 2.0))
        shaft_col = dark_col * 0.85 if not is_hawk else (dark_col * 0.6 + base_col * 0.4)
        patch = patch * (1.0 - 0.85 * shaft_t[..., None]) + shaft_col * (0.85 * shaft_t[..., None])

        canvas[y0 : y0 + cell, x0 : x0 + cell] = np.clip(patch, 0.0, 1.0)

    img = Image.fromarray((canvas * 255.0).astype(np.uint8), mode="RGB")
    return img.filter(ImageFilter.GaussianBlur(radius=0.35))


def main() -> None:
    out_dirs = [
        Path("RayTrophiStudio/assets/characters/textures"),
        Path("RayTrophiStudio/x64/Release/assets/characters/textures"),
    ]
    for name, spec in (("owl", OWL), ("gull", GULL), ("duck", DUCK)):
        img = paint_atlas(name, spec)
        for d in out_dirs:
            d.mkdir(parents=True, exist_ok=True)
            img.save(d / f"feathers_{name}_painted.png")
        print(f"Generated feathers_{name}_painted.png (2048x2048)")


if __name__ == "__main__":
    main()
