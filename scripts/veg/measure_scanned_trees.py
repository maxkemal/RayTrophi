"""Measure the 40 A-D variants. Python with numpy, scipy and usd-core.
Usage: python measure_scanned_trees.py TREE_PACK scanned.json
Never exports a mesh. Run fit_scanned_profiles.py on the resulting JSON.
"""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial import cKDTree
from pxr import Usd, UsdGeom, UsdSkel
from measure_crowns import leaf_measure


def median(data):
    data = [x for x in data if x is not None and np.isfinite(x)]
    return round(float(np.median(data)), 6) if data else None


def angle(a, b):
    length = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a@b/length, -1, 1)))) if length > 1e-10 else None


def skeleton(stage):
    main = [p for p in stage.Traverse() if "/Branches" not in str(p.GetPath())
            and "Prototypes" not in str(p.GetPath())]
    rig = next(UsdSkel.Skeleton(p) for p in main if p.IsA(UsdSkel.Skeleton))
    bark = next(p for p in main if p.IsA(UsdGeom.Mesh))
    names = list(map(str, rig.GetJointsAttr().Get()))
    index = {n: k for k, n in enumerate(names)}
    at = np.asarray(rig.GetBindTransformsAttr().Get())[:, 3, :3]
    parent = np.array([index.get(n.rpartition('/')[0], -1) for n in names])
    norm = np.linalg.norm(at, axis=1)
    parent[(norm < 1e-6) & (norm[parent] > .5)] = -1
    distance = np.linalg.norm(at-at[parent], axis=1)
    valid = distance[(parent >= 0) & (distance > 1.e-4)]
    # Some branches attach to the root via a long jump. Reconnect only to
    # a nearby non-stray joint. Leave uncertain links out of branch ratios.
    weight = np.ones(len(names))
    for i in range(len(names)-1, -1, -1):
        if parent[i] >= 0:
            weight[parent[i]] += weight[i]
    foot = (parent >= 0) & (norm[parent] < .4)
    jump = foot & (distance > max(.7, 6*(median(valid) or 0)))
    if foot.any():
        jump &= weight < weight[foot].max()*.5
    stray = jump.copy()
    for i, p in enumerate(parent):
        if p >= 0:
            stray[i] |= stray[p]
    real = np.flatnonzero(~stray)
    if jump.any() and len(real):
        gap, near = cKDTree(at[real]).query(at[jump])
        parent[jump] = np.where(gap < .5, real[near], -1)
    children = [[] for _ in names]
    for i, p in enumerate(parent):
        if p >= 0:
            children[p].append(i)

    points = np.asarray(UsdGeom.Mesh(bark).GetPointsAttr().Get())
    api = UsdGeom.PrimvarsAPI(bark)
    joints = api.GetPrimvar("skel:jointIndices")
    width = joints.GetElementSize()
    ids = np.asarray(joints.Get()).reshape(-1, width)
    influences = np.asarray(api.GetPrimvar("skel:jointWeights").Get()).reshape(-1, width)
    owner = ids[np.arange(len(points)), influences.argmax(axis=1)]
    used = UsdSkel.BindingAPI(bark).GetJointsAttr().Get()
    if used:
        owner = np.array([index.get(str(j), -1) for j in used])[owner]
    order = np.argsort(owner)
    cut = np.searchsorted(owner[order], np.arange(len(names)+1))
    radius = np.full(len(names), np.nan)
    for i, links in enumerate(children):
        v = points[order[cut[i]:cut[i+1]]] - at[i]
        if len(v) < 4:
            continue
        lengths = []
        for j in links + ([parent[i]] if parent[i] >= 0 else []):
            axis = at[j]-at[i]
            if axis@axis > 1e-10:
                f = np.clip((v@axis)/(axis@axis), 0, 1)
                lengths.append(np.linalg.norm(v-np.outer(f, axis), axis=1))
        if lengths:
            radius[i] = np.median(np.min(lengths, axis=0))

    # Rank continuations after reparenting, independent of joint list order.
    from functools import lru_cache
    @lru_cache(None)
    def size(i):
        return 1 + sum(size(c) for c in children[i])

    queue = [(i, 0, None, None, None) for i in np.flatnonzero(parent < 0) if children[i]]
    rows = {}
    first, trunks = [], []
    while queue:
        start, level, socket, tangent, parent_length = queue.pop()
        chain = [start]
        forks = []
        while children[chain[-1]]:
            here = chain[-1]
            continuation = max(children[here], key=size)
            for child in children[here]:
                if child != continuation:
                    forks.append((child, here, at[continuation]-at[here]))
            chain.append(continuation)
        path = at[chain if socket is None else [socket]+chain]
        segments = np.diff(path, axis=0)
        length = float(np.linalg.norm(segments, axis=1).sum())
        if length <= 1e-6:
            continue
        for child, joint, direction in forks:
            queue.append((child, level+1, joint, direction, length))
        radii = radius[chain]
        radii = radii[np.isfinite(radii) & (radii > 1e-6)]
        taper = radii[-1]/radii[0] if len(radii) >= 2 else None
        if not level:
            turns = [angle(a, b) or 0 for a, b in zip(segments, segments[1:])]
            trunks.append((length, sum(turns)/length))
            continue
        if level == 1 and at[socket, 1] >= at[0, 1]:
            first.append(float(at[socket, 1]-at[0, 1]))
        ratio = radii[0]/radius[socket] if len(radii) and radius[socket] > 1e-6 else None
        rows.setdefault(level, []).append((angle(tangent, segments[0]), length/parent_length,
                                          ratio, taper))
    orders = {}
    for level, values in sorted(rows.items()):
        names = ["angle_deg", "length_ratio", "thickness_ratio", "taper"]
        fields = dict(zip(names, map(median, zip(*values))))
        orders[str(level)] = dict(count=len(values), **fields)
    return dict(orders=orders, first_branch_height_m=min(first, default=None),
                trunk_curvature_deg_per_m=max(trunks)[1] if trunks else None)


if __name__ == "__main__":
    scans = {}
    for path in sorted(Path(sys.argv[1]).rglob('*.usd')):
        if path.stem.endswith(('_Branches', '_Foliage')):
            continue
        stage = Usd.Stage.Open(str(path))
        scans[path.stem] = {**skeleton(stage), **leaf_measure(stage)}
        print(path.stem, len(scans[path.stem]['orders']), flush=True)
    Path(sys.argv[2]).write_text(json.dumps({"scans": scans}, indent=2, allow_nan=False)+"\n")
