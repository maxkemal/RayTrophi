"""Measure leaf components in local meshes and sample their composed placements.
Requires numpy, scipy and usd-core. No source geometry is written.
"""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pxr import Usd, UsdGeom as G
from functools import lru_cache

DEFAULT = Usd.TimeCode.Default()
def plan(stage, limit=10**10):
    targets = set()
    for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if p.IsA(G.PointInstancer):
            targets.update(G.PointInstancer(p).GetPrototypesRel().GetTargets())
    meshes = {}
    active = set()

    @lru_cache(None)
    def edges(p):
        if p.IsA(G.PointInstancer):
            pi = G.PointInstancer(p)
            refs = pi.GetPrototypesRel().GetTargets()
            ids = np.asarray(pi.GetProtoIndicesAttr().Get(), dtype=int)
            mask = pi.ComputeMaskAtTime(DEFAULT)
            if mask:
                ids = ids[np.asarray(mask, dtype=bool)]
            transforms = np.asarray(pi.ComputeInstanceTransformsAtTime(
                DEFAULT, DEFAULT, G.PointInstancer.ExcludeProtoXform))
            if len(ids) != len(transforms) or np.any(ids < 0) or np.any(ids >= len(refs)):
                raise ValueError(f"Invalid point instancer {p.GetPath()}")
            return [(stage.GetPrimAtPath(refs[i]), transforms[ids == i]) for i in np.unique(ids)]
        return [(child, None) for child in p.GetFilteredChildren(Usd.TraverseInstanceProxies())
                if child.GetPath() not in targets]

    @lru_cache(None)
    def counts(p):
        if not p or p in active:
            raise ValueError("Invalid or cyclic USD prototype")
        active.add(p)
        copies = total = 0
        if p.IsA(G.Mesh):
            sizes = np.asarray(G.Mesh(p).GetFaceVertexCountsAttr().Get(), dtype=np.int64)
            if np.any(sizes < 3):
                raise ValueError("Invalid USD polygon")
            total = int((sizes-2).sum())
            if total:
                copies = 1
                meshes[p] = total
        for child, matrices in edges(p):
            n, t = counts(child)
            factor = 1 if matrices is None else len(matrices)
            copies += n*factor
            total += t*factor
        active.remove(p)
        return copies, total

    root = stage.GetPseudoRoot()
    copies, expanded = counts(root)
    stats = dict(prototypes=len(meshes), instances=copies, triangles=sum(meshes.values()),
                 expanded=expanded)
    if (not copies or copies > 10**6 or stats["triangles"] > 10**7
            or expanded > limit or len(meshes) > 4096):
        raise ValueError(f"USD budget exceeded or empty: {stats}, expanded limit {limit}")
    basis = np.eye(4)
    if G.GetStageUpAxis(stage) == G.Tokens.z:
        basis[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    basis[:3, :3] *= G.GetStageMetersPerUnit(stage)
    from collections import defaultdict
    placements = defaultdict(list)

    def visit(p, parent):
        if not counts(p)[0]:
            return
        xf = G.Xformable(p)
        if xf:
            if xf.GetResetXformStack():
                parent = basis[None]
            parent = np.asarray(xf.GetLocalTransformation()) @ parent
        if p in meshes:
            placements[p].append(parent)
        for child, mats in edges(p):
            if mats is None:
                visit(child, parent)
            elif counts(child)[0]:
                visit(child, (mats[:, None] @ parent).reshape(-1, 4, 4))

    visit(root, basis[None])
    if sum(len(m) for group in placements.values() for m in group) != copies:
        raise ValueError("Unsupported resetXformStack inside instancer")
    return stats, placements



def leaf_measure(stage):
    _, placements = plan(stage)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    top = -np.inf
    leaves = terminals = 0
    observations = []
    rng = np.random.default_rng(42)
    for p, chunks in placements.items():
        transforms = np.concatenate(chunks)
        mesh = G.Mesh(p)
        points = np.asarray(mesh.GetPointsAttr().Get())
        sizes = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        mask = np.zeros(len(sizes), bool)
        for subset in G.Subset.GetAllGeomSubsets(mesh):
            if subset.GetPrim().GetName().startswith("TwoSided"):
                mask[np.asarray(subset.GetIndicesAttr().Get(), int)] = True

        def bounds(xyz):
            # A transformed local bounding box is conservative for rotated twigs.
            center = (xyz.max(0) + xyz.min(0))*.5
            radius = (xyz.max(0) - xyz.min(0))*.5
            linear = transforms[:, :3, :3]
            at = center @ linear + transforms[:, 3, :3]
            ext = radius @ np.abs(linear)
            return (at-ext).min(0), (at+ext).max(0)

        top = max(top, bounds(points)[1][1])
        if not mask.any():
            continue
        corners = indices[np.repeat(mask, sizes)]
        active, key = np.unique(corners, return_inverse=True)
        # Rejoin vertex splits along UV and hard-normal seams.
        xyz, unique, welded = np.unique(np.round(points[active], 5), axis=0,
                                        return_index=True, return_inverse=True)
        xyz = points[active[unique]]
        key = welded.ravel()[key.ravel()]
        small, large = bounds(xyz)
        lo, hi = np.minimum(lo, small), np.maximum(hi, large)
        end = sizes[mask].cumsum()-1
        key = key.ravel()
        other = np.roll(key, -1)
        other[end] = key[end+1-sizes[mask]]
        graph = coo_matrix((np.ones(len(key), np.int8), (key, other)),
                           shape=(len(xyz), len(xyz)))
        number, group = connected_components(graph, directed=False)
        order = np.argsort(group)
        splits = np.r_[0, np.bincount(group).cumsum()]
        leaves += number*len(transforms)
        terminals += len(transforms)
        for k in rng.choice(number, min(number, 256), replace=False):
            blade = xyz[order[splits[k]:splits[k+1]]]
            if len(blade) < 3:
                continue
            linear = transforms[rng.integers(len(transforms)), :3, :3]
            q = (blade-blade.mean(0)) @ linear
            _, _, axes = np.linalg.svd(q, full_matrices=False)
            size = np.ptp(q @ axes[0])
            tilt = np.degrees(np.arccos(np.clip(abs(axes[-1, 1]), 0, 1)))
            observations.append((size, tilt, number*len(transforms)/min(number, 256)))

    def median(column):
        if not observations:
            return None
        data = np.array(observations)
        data = data[data[:, column].argsort()]
        return float(data[np.searchsorted(data[:, 2].cumsum(), data[:, 2].sum()/2), column])

    span = hi-lo
    return dict(height_m=float(top), crown_ratio=float(span[1]/max(span[0], span[2]))
                if terminals else None, leaf_length_m=median(0), leaf_tilt_deg=median(1),
                leaves_per_tip=leaves/terminals if terminals else None,
                leaf_components=leaves, leafy_placements=terminals)


if __name__ == '__main__':
    result = {}
    for path in sorted(Path(sys.argv[1]).rglob('*.usd')):
        if path.stem.endswith(('_Branches', '_Foliage')):
            continue
        result[path.stem] = leaf_measure(Usd.Stage.Open(str(path)))
        print(path.stem, result[path.stem], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2, allow_nan=False))
