"""Studio Material Preview, one stationary linked tree framed against a static sky.

Use a disposable group with wind off. Compare real pixels at a fixed camera,
including after a material refresh. No scene save or screenshot files.
"""
import argparse
import time

import numpy as np

from rt_ipc import RtIpc
from rt_player_materials_ipc import screenshot


def check(client, group, radius=None):
    q = client.call
    groups = q("scatter.list_groups")
    if (len(groups) != 1 or groups[0]["name"] != group or
            groups[0]["instance_count"] != 1 or q("scatter.get_wind", group=group)["enabled"]
            or q("viewport.shading")["mode"] != "material"
            or not q("vegetation.scatter", group=group, slot=0).get("card_material")):
        raise RuntimeError("Expected one linked card, wind off, in Material Preview")
    lod = q("scatter.get_lod", group=group)
    capture = q("viewport.status")["capture_enabled"]
    keys = ("lod1_px", "lod2_px", "proxy_px", "cull_px")

    def sample(level):
        thresholds = {name: 4096 if i < level else 0 for i, name in enumerate(keys)}
        q("scatter.set_lod", group=group, mode="custom", **thresholds)
        for _ in range(35):
            time.sleep(0.12)
            frame = q("viewport.frame_telemetry")
            if (frame["lod_culled_instances"] == int(level == 4)
                    and frame["proxy_triangles"] == (2 if level == 3 else 0)
                    and (frame["lod_triangles"] > 0) == (level == 2)):
                time.sleep(0.25)
                return np.asarray(screenshot(client), dtype=np.int16)
        raise RuntimeError(f"LOD {level} did not settle")

    try:
        q("viewport.capture", enabled=True)
        bg = sample(4)
        reference = sample(2)
        card = sample(3)
        noise = sample(4)
        stable = np.max(abs(bg - noise), axis=2) < 10
        h, w = stable.shape
        stable[:, :w // 4] = stable[:, 3 * w // 4:] = False
        stable[:h // 20] = stable[19 * h // 20:] = False
        if radius is not None:
            if radius < 1 or radius > min(w, h) // 2:
                raise ValueError("Use a positive radius within the viewport")
            y, x = np.ogrid[:h, :w]
            stable &= (abs(y - h // 2) < radius) & (abs(x - w // 2) < radius)
        masks = []
        for label, pixels in (("LOD2", reference), ("card", card)):
            mask = stable & (np.max(abs(pixels - bg), axis=2) > 18)
            masks.append(mask)
            rgb = pixels[mask].mean(axis=0).round(1) if mask.any() else None
            print(label, int(mask.sum()), "pixels, RGB", rgb)
        tree, proxy = masks
        if tree.sum() < 40:
            raise RuntimeError("Frame the tree closer against a static background")
        overlap = (tree & proxy).sum() / tree.sum()
        print("LOD2 coverage", round(overlap, 3))
        assert overlap >= 0.20, "Missing or displaced card"
        assert proxy.sum() <= 3 * tree.sum(), "Check the atlas cutout"
    finally:
        try:
            q("scatter.set_lod", group=group, mode=lod["mode"], **{k: lod[k] for k in keys})
        finally:
            q("viewport.capture", enabled=capture)
        assert q("scatter.get_lod", group=group) == lod


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group")
    parser.add_argument("--radius", type=int, help="Half-width in pixels around the target")
    args = parser.parse_args()
    check(RtIpc(), args.group, args.radius)
