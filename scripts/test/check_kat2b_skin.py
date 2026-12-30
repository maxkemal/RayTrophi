"""KAT-2B external skin gates. Emit one JSON report, return 0 PASS, 1 FAIL, 2 input error."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "docs/dev/.captures/kat2_layer_review"
REFLECT = np.array([-1., 1., 1.])
STATES = ("base", "effort025", "effort1")


def reference(base):
    sys.path.insert(0, str(ROOT / "scripts/character"))
    import body_cage as bc
    import body_viewer as bv
    import muscle_layer as ml
    import rig_motion as rm

    def asset(name):
        return json.loads((rm.ASSETS / name).read_text(encoding="utf8"))

    rig = bv.Recorder(asset("rigs/horse.json"))
    fields = ml.BoneFields(rig, asset("anatomy/horse.json"), asset("anatomy/horse_body.json"))
    frames = bv.clips(rig, ["gallop"])["gallop"]["frames"]
    identity = np.repeat(np.eye(3, 4)[None], len(rig.names), axis=0)
    matrices = {"rest": identity, "gallop": bv.matrices(rig, frames[22])}
    # Use the fixed cage only to establish vertex correspondence. All gate
    # measurements below use the actual exported skin, never muscle walls.
    with np.load(base, allow_pickle=False) as z:
        p = z["points"].astype(float)
        ref, _, quads, _ = bc.subdivide(p, np.ones((len(p), 1)), z["faces"].tolist())
    pairs = cKDTree(ref).query(ref * REFLECT)[1]
    if not np.array_equal(pairs[pairs], np.arange(len(ref))):
        raise ValueError("Fixed cage has ambiguous mirror correspondence")
    return fields, matrices, pairs, ml.triangulate(np.asarray(quads, dtype=int))


def adjacency(tri):
    # One sample per undirected edge, and exactly one angle per adjacent pair.
    edges = np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges = edges[order]
    starts = np.r_[0, np.flatnonzero(np.any(edges[1:] != edges[:-1], axis=1)) + 1]
    counts = np.diff(np.r_[starts, len(edges)])
    if np.any(counts > 2):
        raise ValueError("Non-manifold skin edge, ambiguous dihedral")
    shared = starts[counts == 2]
    return edges[starts], order[shared] // 3, order[shared + 1] // 3


def bone_samples(p, tri, edges, fields, mat):
    def samples():
        yield "vertex", p
        yield "edge_midpoint", p[edges].mean(axis=1)
        yield "centroid", p[tri].mean(axis=1)

    result = {}
    for name, pts in samples():
        distance = fields.evaluate(pts, mat)
        if not np.isfinite(distance).all():
            raise ValueError("Non-finite bone distance")
        i = int(np.argmin(distance))
        entry = dict(samples=len(pts), max_mm=max(0., -1000 * float(distance[i])),
                     over_1mm=int(np.count_nonzero(distance < -.001)))
        if entry["max_mm"] > 0:
            entry["worst_vertices"] = ([i] if name == "vertex" else
                                       (edges if name == "edge_midpoint" else tri)[i].tolist())
            entry["worst_xyz_m"] = pts[i].tolist()
        result[name] = entry
    return result


def check_pose(data, pose, fields, mat, pairs=None, expected=None):
    tri = data[f"{pose}_triangles"]
    if (tri.ndim != 2 or tri.shape[1] != 3 or not len(tri) or tri.dtype.kind not in "iu"
            or (expected is not None and not np.array_equal(tri, expected))):
        raise ValueError(f"{pose}: expected indexed skin triangles of the fixed cage")
    edges, left, right = adjacency(tri)
    rows, failed = {}, []
    for state in STATES:
        p = np.asarray(data[f"{pose}_{state}_points"], dtype=float)
        if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
                or tri.min() < 0 or tri.max() >= len(p)
                or (state == "base" and len(np.unique(tri)) != len(p))
                or (state != "base" and len(p) != vertex_count)):
            raise ValueError(f"{pose}/{state}: invalid skin vertices or indices")
        a, b, c = tri.T
        n = np.cross(p[b] - p[a], p[c] - p[a])
        length = np.linalg.norm(n, axis=1)
        if not np.isfinite(length).all() or np.any(length == 0):
            raise ValueError(f"{pose}/{state}: undefined triangle normals")
        n /= length[:, None]
        cosine = np.einsum("ij,ij->i", n[left], n[right])
        sharp = cosine < np.cos(np.deg2rad(25.))
        if state == "base":
            vertex_count, base_normals, base_sharp = len(p), n, sharp
        flips = np.einsum("ij,ij->i", n, base_normals) < 0
        new = sharp & ~base_sharp
        bone = bone_samples(p, tri, edges, fields, mat)
        row = dict(flipped=int(flips.sum()), over_25deg=int(sharp.sum()),
                   new_over_25deg=int(new.sum()), bone_samples=bone,
                   bone_mm=max(v["max_mm"] for v in bone.values()))
        if new.any():
            i = int(np.argmin(np.where(new, cosine, 2.)))
            row["worst_new_pair"] = [int(left[i]), int(right[i])]
            row["worst_new_deg"] = float(np.degrees(np.arccos(np.clip(cosine[i], -1., 1.))))
        if pose == "rest":
            delta = np.linalg.norm(p * REFLECT - p[pairs], axis=1)
            row["mirror_mm"] = float(delta.max() * 1000)
        checks = {"mirror": row.get("mirror_mm", 0) > 1., "flipped": flips.any(),
                  "dihedral": state == "effort1" and new.any(), "bone": row["bone_mm"] > 1.}
        failed.extend(f"{pose}/{state}/{key}" for key, bad in checks.items() if bad)
        rows[state] = row
    return rows, failed


def run(base, skin):
    fields, matrices, pairs, expected = reference(base)
    report = dict(skin=str(skin), base=str(base), gallop_frame=22, failed=[])
    with np.load(skin, allow_pickle=False) as data:
        for pose, mat in matrices.items():
            rows, failed = check_pose(data, pose, fields, mat, pairs, expected)
            report[pose] = rows
            report["failed"].extend(failed)
    return report


def self_test():
    class Sphere:
        center = np.array([10., 0., 0.])

        def evaluate(self, p, mat):
            return np.linalg.norm(p - self.center, axis=1) - .002

    field = Sphere()
    flat = np.array([[-1., 0, 0], [1., 0, 0], [0., 1, 0], [0., -1, 0]])
    tri = np.array([[0, 1, 2], [1, 0, 3]])

    def probe(end, base=flat, pose="rest"):
        data = {f"{pose}_triangles": tri, f"{pose}_base_points": base,
                f"{pose}_effort025_points": base, f"{pose}_effort1_points": end}
        return check_pose(data, pose, field, None, [1, 0, 2, 3])

    assert not probe(flat)[1]
    bent = flat.copy()
    bent[3, 2] = .6
    assert probe(bent)[1] == ["rest/effort1/dihedral"]
    rows, failed = probe(bent, bent)
    assert not failed and rows["base"]["over_25deg"] == 1
    assert "rest/effort1/flipped" in probe(flat[[0, 1, 3, 2]])[1]
    offset = flat + [.001, 0, 0]
    assert probe(offset)[1] == ["rest/effort1/mirror"]
    assert not probe(offset, pose="gallop")[1]
    for kind, ids in (("vertex", [0]), ("edge_midpoint", [0, 1]), ("centroid", tri[0])):
        field.center = flat[ids].mean(axis=0)
        rows, failed = probe(flat)
        assert "rest/effort1/bone" in failed
        assert rows["effort1"]["bone_samples"][kind]["over_1mm"] == 1
    return dict(self_test=True, failed=[])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=REVIEW / "base_fixed.npz")
    parser.add_argument("--skin", type=Path, default=REVIEW / "layer_compare.npz")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            report = self_test() if args.self_test else run(args.base, args.skin)
        result = int(bool(report["failed"]))
        report["status"] = "FAIL" if result else "PASS"
        print(json.dumps(report, allow_nan=False))
        return result
    except Exception as exc:
        print(json.dumps(dict(status="ERROR", error=f"{type(exc).__name__}: {exc}")))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
