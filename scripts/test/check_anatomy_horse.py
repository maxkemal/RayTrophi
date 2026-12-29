"""Offline topology, symmetry, and rigid-animation checks for horse anatomy meshes.

The anatomy builder is intentionally exercised independently of Studio.  Each
returned mesh is one rigidly attached bone, so its edge lengths must be
unchanged by every sampled horse animation frame.
"""

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "character"))

import anatomy_mesh  # noqa: E402
import body_viewer as bv  # noqa: E402
import rig_motion as rm  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402


PROFILE = ROOT / "RayTrophiStudio/assets/characters/anatomy/horse.json"
RIG = rm.ASSETS / "rigs/horse.json"


def _signed_volume(points, triangles):
    a, b, c = (points[triangles[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _edges(triangles):
    edge_rows = np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]],
                           triangles[:, [2, 0]]))
    return np.sort(edge_rows, axis=1)


def _edge_lengths(points, triangles):
    edges = _edges(triangles)
    return np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)


def _connected(points, triangles):
    edges = _edges(triangles)
    graph = coo_matrix(
        (np.ones(len(edges) * 2, dtype=np.uint8), (np.r_[edges[:, 0], edges[:, 1]],
                      np.r_[edges[:, 1], edges[:, 0]])),
        shape=(len(points), len(points)),
    )
    return connected_components(graph, directed=False, return_labels=False)


def _frames(rig):
    frames = []
    for name in ("walk", "trot", "gallop", "sprint"):
        rig.log = {}
        poses = rm.measure(rig, rig.motions["gaits"][name], 48)[0]
        frames.extend(bv.matrices(rig, rig.log[id(pose)]) for pose in poses)
    frames.extend(bv.matrices(rig, frame)
                  for frame in bv.clips(rig, ["kick"])["kick"]["frames"])
    return frames


def _check_mesh(mesh, expected_ids, rig):
    errors = []
    if not isinstance(mesh, list):
        return ["anatomy_mesh.build did not return a list"]
    expected = {(bone_id, side) for bone_id in expected_ids for side in ("left", "right")}
    actual = {(item.get("id"), item.get("side")) for item in mesh
              if isinstance(item, dict)}
    for key in sorted(expected - actual, key=str):
        errors.append(f"{key[0]}/{key[1]}: missing mesh")
    for key in sorted(actual - expected, key=str):
        errors.append(f"{key[0]}/{key[1]}: unexpected mesh")

    by_key = {}
    for item in mesh:
        name = f"{item.get('id')}/{item.get('side')}"
        try:
            points = np.asarray(item["points"], dtype=float)
            triangles = np.asarray(item["triangles"], dtype=int)
            joint = item["joint"]
            if not isinstance(joint, (int, np.integer)):
                raise ValueError("joint is not an integer rig index")
            if not 0 <= int(joint) < len(rig.names):
                raise ValueError(f"joint index {joint} is out of range")
            if points.ndim != 2 or points.shape[1] != 3:
                raise ValueError(f"points shape is {points.shape}, expected Vx3")
            if triangles.ndim != 2 or triangles.shape[1] != 3:
                raise ValueError(f"triangles shape is {triangles.shape}, expected Tx3")
            if len(points) == 0 or len(triangles) == 0:
                raise ValueError("empty geometry")
            if not np.isfinite(points).all():
                raise ValueError("non-finite points")
            if np.any(triangles < 0) or np.any(triangles >= len(points)):
                raise ValueError("triangle index out of range")
            if np.any(triangles[:, 0] == triangles[:, 1]) or \
                    np.any(triangles[:, 1] == triangles[:, 2]) or \
                    np.any(triangles[:, 2] == triangles[:, 0]):
                raise ValueError("degenerate triangle")
            edge_counts = np.unique(_edges(triangles), axis=0, return_counts=True)[1]
            if not np.all(edge_counts == 2):
                raise ValueError("not a closed 2-manifold (edge incidence is not 2)")
            components = _connected(points, triangles)
            if components != 1:
                raise ValueError(f"{components} connected components")
            volume = _signed_volume(points, triangles)
            if not np.isfinite(volume) or volume <= 1e-14:
                raise ValueError(f"invalid signed volume {volume}")
            by_key[(item["id"], item["side"])] = (item, points, triangles, volume)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            errors.append(f"{name}: {exc}")
    return errors, by_key


def main():
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    rig = bv.Recorder(json.loads(RIG.read_text(encoding="utf-8")))
    anatomy = anatomy_mesh.build(rig, profile)
    bone_ids = [bone["id"] for bone in profile["bones"]]
    checked = _check_mesh(anatomy, bone_ids, rig)
    if len(checked) == 2 and isinstance(checked[1], dict):
        errors, meshes = checked
    else:
        errors, meshes = checked, {}

    # Mirroring is checked after individual topology checks, so its failure is
    # attributed to the specific bilateral bone rather than the whole build.
    for bone_id in bone_ids:
        left = meshes.get((bone_id, "left"))
        right = meshes.get((bone_id, "right"))
        if not left or not right:
            continue
        lp, rp = left[1].copy(), right[1]
        lp[:, 0] *= -1.0
        order_l = np.lexsort((lp[:, 2], lp[:, 1], lp[:, 0]))
        order_r = np.lexsort((rp[:, 2], rp[:, 1], rp[:, 0]))
        if not np.allclose(lp[order_l], rp[order_r], atol=2e-7, rtol=2e-6):
            errors.append(f"{bone_id}/right: geometry is not mirrored from left")
        # Right-hand winding is reversed after reflection to keep normals outward.
        if not np.isclose(left[3], right[3], atol=2e-14, rtol=2e-6):
            errors.append(f"{bone_id}/right: mirrored signed volume mismatch")

    frames = _frames(rig)
    guides = anatomy_mesh.bind_guides(rig, profile, anatomy)
    for guide in guides:
        for endpoint in ("start", "end"):
            for side, link in guide[endpoint].items():
                item = meshes[link["host"], side][0]
                vertex = item["points"][link["vertex"]]
                assert item["joint"] == link["joint"]
                assert np.array_equal(vertex, link["point"])
                for matrix in frames:
                    posed = matrix[item["joint"]] @ np.r_[vertex, 1.]
                    assert np.isfinite(posed).all()
    if len(frames) != 241:
        errors.append(f"animation: expected 241 frames, got {len(frames)}")
    for key, (_, points, triangles, _) in meshes.items():
        name = f"{key[0]}/{key[1]}"
        rest_lengths = _edge_lengths(points, triangles)
        # Every frame is evaluated; sampling edges keeps this check inexpensive
        # while still covering each mesh's topology.
        edge_sample = np.arange(0, len(rest_lengths), max(1, len(rest_lengths) // 32))
        edges = _edges(triangles)[edge_sample]
        joint = meshes[key][0]["joint"]
        for frame_no, matrix in enumerate(frames):
            transform = matrix[int(joint)]
            posed = points[edges] @ transform[:, :3].T + transform[:, 3]
            lengths = np.linalg.norm(posed[:, 0] - posed[:, 1], axis=1)
            if not np.allclose(lengths, rest_lengths[edge_sample],
                               atol=2e-8, rtol=2e-7):
                errors.append(f"{name}: edge lengths changed in frame {frame_no}")
                break

    if errors:
        for error in errors:
            print(f"FAIL {error}")
        raise SystemExit(1)
    print(f"PASS horse anatomy: bones={len(anatomy)} frames={len(frames)}")


if __name__ == "__main__":
    main()
