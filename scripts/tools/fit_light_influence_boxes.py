"""Fit realtime influence confinement boxes to enclosed lights (authoring tool).

For each non-directional visible light, 26 rays (6 axes, 12 edge diagonals,
8 corners) are cast with scene.raycast from the light position. A light is
ENCLOSED when all 6 axis rays hit and at most 3 of the other 20 miss. The box
is the per-axis min/max of the hit points (axis rays define the faces,
diagonals may only extend them), padded by --pad, and always contains the
light position. Dry-run by default; --apply writes boxes, --clear disables
them. Lights that are not enclosed are never changed.

Run from a terminal with Studio open (or --player for the Player pipe):
    python scripts\\tools\\fit_light_influence_boxes.py [--names a,b] [--apply]
"""
import argparse
import itertools
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "test"))
from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc  # noqa: E402

UNBOUNDED_RANGE = 60.0
# scene.raycast hits meshes/terrain only (MeshEdit::raycastSurface), not light
# gizmos, but start a little out anyway so a mesh enclosing the light's own
# position cannot self-hit at distance 0.
START_OFFSET = 0.05


def directions():
    axes, edges, corners = [], [], []
    for v in itertools.product((-1, 0, 1), repeat=3):
        n = sum(1 for c in v if c)
        if n == 1:
            axes.append(v)
        elif n == 2:
            edges.append(v)
        elif n == 3:
            corners.append(v)
    return axes, edges + corners


def normalize(v):
    l = math.sqrt(sum(c * c for c in v))
    return [c / l for c in v]


def fit_light(c, light, pad):
    pos = light["position"]
    rng = light.get("influence_range_effective", 0.0) or 0.0
    max_d = rng if rng > 0 else UNBOUNDED_RANGE
    axes, others = directions()
    lo = list(pos)
    hi = list(pos)
    axis_hits = 0
    other_miss = 0
    for is_axis, dirs in ((True, axes), (False, others)):
        for d in dirs:
            n = normalize(d)
            origin = [pos[i] + n[i] * START_OFFSET for i in range(3)]
            r = c.call("scene.raycast", origin=origin, direction=n)
            hit = bool(r and r.get("hit"))
            dist = (r or {}).get("distance", 0.0) if hit else 0.0
            if hit and dist + START_OFFSET > max_d:
                hit = False  # beyond the light's own reach: counts as a miss
            if not hit:
                if not is_axis:
                    other_miss += 1
                continue
            p = r["position"]
            if is_axis:
                axis_hits += 1
                for i in range(3):
                    lo[i] = min(lo[i], p[i])
                    hi[i] = max(hi[i], p[i])
            else:
                for i in range(3):
                    lo[i] = min(lo[i], p[i])
                    hi[i] = max(hi[i], p[i])
    enclosed = axis_hits == 6 and other_miss <= 3
    lo = [v - pad for v in lo]
    hi = [v + pad for v in hi]
    return enclosed, axis_hits, other_miss, lo, hi


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--names", help="comma separated light names")
    ap.add_argument("--indices", help="comma separated light indices")
    ap.add_argument("--pad", type=float, default=0.05)
    ap.add_argument("--apply", action="store_true", help="write boxes for enclosed lights")
    ap.add_argument("--clear", action="store_true", help="disable boxes (selected lights)")
    ap.add_argument("--player", action="store_true", help="use the Player pipe")
    a = ap.parse_args()

    c = RtIpc(PLAYER_PIPE_NAME if a.player else PIPE_NAME)
    try:
        names = set(a.names.split(",")) if a.names else None
        idxs = {int(x) for x in a.indices.split(",")} if a.indices else None
        rows = c.call("lights.list")
        picked = []
        for row in rows:
            if names is not None and row["name"] not in names:
                continue
            if idxs is not None and row["index"] not in idxs:
                continue
            light = c.call("lights.get", index=row["index"])
            if light["type"].lower().startswith("dir"):
                continue
            if not light.get("visible", True):
                continue
            picked.append(light)
        print("%-28s %-9s %-5s %s" % ("light", "enclosed", "hits", "box (min -> max) / size"))
        changed = 0
        for light in picked:
            if a.clear:
                c.call("lights.set_influence", index=light["index"], box_enabled=False)
                print("%-28s cleared" % light["name"])
                changed += 1
                continue
            enclosed, hits, miss, lo, hi = fit_light(c, light, a.pad)
            size = [hi[i] - lo[i] for i in range(3)]
            tag = "yes" if enclosed else "no"
            desc = "axis=%d/6 other_miss=%d/20" % (hits, miss)
            if enclosed:
                desc += " [%.2f %.2f %.2f] -> [%.2f %.2f %.2f] size %.2f x %.2f x %.2f" % (
                    *lo, *hi, *size)
            print("%-28s %-9s %s" % (light["name"], tag, desc))
            if enclosed and a.apply:
                c.call("lights.set_influence", index=light["index"], box_enabled=True,
                       box_min=lo, box_max=hi)
                changed += 1
        mode = "applied" if (a.apply or a.clear) else "dry-run (use --apply)"
        print("%d light(s) examined, %d changed, %s" % (len(picked), changed, mode))
    finally:
        c.close()


if __name__ == "__main__":
    main()
