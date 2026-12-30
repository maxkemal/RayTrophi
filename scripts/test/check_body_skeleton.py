"""Offline checks for full horse skeleton and frozen muscle attachment table (ISK-1).

Verifies (<= 60 s):
- Zero missing bone or rig joint names (bones, muscles, heads, origin/insertion/via)
- Every muscle line point lies within <= 8 mm of its named bone surface
- Rest bones stay inside rest skin (no protrusion beyond tolerance)
- Left-right mirror symmetry for bilateral bones
- In lie and gallop poses, non-adjacent bones do not penetrate > 5 mm
- --self-test verifies each check fails on intentionally corrupted inputs
"""
import argparse
import json
import pathlib
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "character"))

import anatomy_mesh  # noqa: E402
import body_cage as bc  # noqa: E402
import body_viewer as bv  # noqa: E402
import rig_actions as ra  # noqa: E402
import rig_motion as rm  # noqa: E402

BODY_ANAT_JSON = ROOT / "RayTrophiStudio/assets/characters/anatomy/horse_body.json"
RIG_JSON = rm.ASSETS / "rigs/horse.json"
BODY_JSON = rm.ASSETS / "bodies/horse.json"

MAX_LINE_TO_BONE_MM = 8.0
MAX_SKIN_OUT_MM = 2.0
MAX_BONE_OVERLAP_MM = 5.0
MAX_MIRROR_ERR_MM = 0.5
MAX_JOINT_GAP_MM = 5.0

# Named known exceptions (general threshold MAX_SKIN_OUT_MM remains 2.0 mm).
# Y-1 will shorten/reshape the horse head (~4%), removing this chin-tip protrusion.
KNOWN_SKIN_EXCEPTIONS = {
    ("mandible", "center"): 8.0,
}

REQUIRED_JOINT_CONTACTS = [
    ("thoracic_withers", "cervical_low"),
    ("cervical_low", "cervical_mid"),
    ("cervical_mid", "atlas_axis"),
    ("atlas_axis", "cranium"),
    ("mandible", "cranium"),
]


def _vertex_normals(points, triangles):
    a, b, c = points[triangles].transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    normals = np.zeros_like(points)
    for col in triangles.T:
        np.add.at(normals, col, face)
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
    return normals


def _build_body_bones(rig, profile):
    """Build bones using anatomy_mesh.mesh for each entry in horse_body.json."""
    bones = []
    roles = profile.get("roles", {})
    sides = profile.get("sides", ["left", "right"])
    for spec in profile.get("bones", []):
        p, t = anatomy_mesh.mesh(spec)
        role_tpl = roles.get(spec["role"], spec["role"])
        bilateral = spec.get("bilateral", "{side}" in role_tpl)
        use_sides = sides if bilateral else ["center"]
        for side in use_sides:
            jname = role_tpl.replace("{side}", side)
            if jname not in rig.names:
                raise KeyError(f"bone '{spec['id']}' references unknown rig joint '{jname}'")
            joint = rig.names.index(jname)
            flip = side == "right"
            pts = rig.rest[jname] + p * np.array([-0.001 if flip else 0.001, 0.001, 0.001])
            tris = t[:, ::-1] if flip else t
            bones.append(dict(
                id=spec["id"],
                name=spec.get("name", spec["id"]),
                side=side,
                joint=joint,
                joint_name=jname,
                points=pts,
                triangles=tris,
                normals=_vertex_normals(pts, tris),
                tree=cKDTree(pts),
                adjacent=set(spec.get("adjacent", [])),
            ))
    return bones


def _check_names_and_lines(rig, profile, bones):
    errors = []
    lookup = {(b["side"], b["id"]): b for b in bones}
    bone_ids = {b["id"] for b in bones}
    roles = profile.get("roles", {})
    for b in profile.get("bones", []):
        role_tpl = roles.get(b["role"], b["role"])
        for side in (profile.get("sides", ["left", "right"]) if "{side}" in role_tpl else ["left"]):
            jn = role_tpl.replace("{side}", side)
            if jn not in rig.names:
                errors.append(f"bone {b['id']}: missing rig joint '{jn}'")

    for m in profile.get("muscles", []):
        mid = m.get("id", "<missing>")
        for key in ("target_cm3", "source", "confidence", "depth", "filler", "heads"):
            if key not in m:
                errors.append(f"muscle {mid}: missing field '{key}'")
        vol = m.get("target_cm3")
        if vol is None or not isinstance(vol, (int, float)) or vol <= 0:
            errors.append(f"muscle {mid}: missing or non-positive target_cm3 ({vol})")
        for h in m.get("heads", []):
            hid = h.get("id", "<missing>")
            for end in ("origin", "insertion"):
                spec = h.get(end, {})
                bid = spec.get("bone")
                line = spec.get("line", [])
                if bid not in bone_ids:
                    errors.append(f"{mid}/{hid}.{end}: unknown bone '{bid}'")
                    continue
                if len(line) < 2:
                    errors.append(f"{mid}/{hid}.{end}: line needs >= 2 points, got {len(line)}")
                    continue
                # Check against left (or center) bone surface.
                b = lookup.get(("left", bid)) or lookup.get(("center", bid))
                if b is None:
                    errors.append(f"{mid}/{hid}.{end}: bone mesh missing for '{bid}'")
                    continue
                rest_orig = rig.rest[b["joint_name"]]
                pts = rest_orig + np.asarray(line, dtype=float) * 0.001
                dists_mm = b["tree"].query(pts)[0] * 1000.0
                if float(dists_mm.max()) > MAX_LINE_TO_BONE_MM:
                    errors.append(
                        f"{mid}/{hid}.{end}: line point {dists_mm.max():.2f}mm from "
                        f"'{bid}' surface (> {MAX_LINE_TO_BONE_MM:.1f}mm)"
                    )
            for v in h.get("via", []):
                vb = v.get("bone")
                if vb not in bone_ids:
                    errors.append(f"{mid}/{hid}.via: unknown bone '{vb}'")
    return errors


def _check_mirror(bones):
    errors = []
    by_key = {(b["id"], b["side"]): b for b in bones}
    ids = sorted({b["id"] for b in bones if b["side"] == "left"})
    for bid in ids:
        lb = by_key.get((bid, "left"))
        rb = by_key.get((bid, "right"))
        if lb is None or rb is None:
            continue
        lp = lb["points"].copy()
        lp[:, 0] *= -1.0
        rp = rb["points"]
        ol = np.lexsort((lp[:, 2], lp[:, 1], lp[:, 0]))
        or_ = np.lexsort((rp[:, 2], rp[:, 1], rp[:, 0]))
        err_mm = float(np.linalg.norm(lp[ol] - rp[or_], axis=1).max() * 1000.0)
        if err_mm > MAX_MIRROR_ERR_MM:
            errors.append(f"mirror {bid}: max error {err_mm:.2f}mm > {MAX_MIRROR_ERR_MM:.1f}mm")
    return errors


def _is_inside_closed_mesh(pts, tris, axis=0):
    """Exact odd-even ray parity test along +axis against triangulated skin mesh."""
    u, v = (axis + 1) % 3, (axis + 2) % 3
    a, b, c = tris[:, 0, :], tris[:, 1, :], tris[:, 2, :]
    e1u, e1v = b[:, u] - a[:, u], b[:, v] - a[:, v]
    e2u, e2v = c[:, u] - a[:, u], c[:, v] - a[:, v]
    det = e1u * e2v - e1v * e2u
    good = np.abs(det) > 1e-12
    a, b, c = a[good], b[good], c[good]
    e1u, e1v, e2u, e2v, det = e1u[good], e1v[good], e2u[good], e2v[good], det[good]
    inv = 1.0 / det
    u_min = np.minimum(np.minimum(a[:, u], b[:, u]), c[:, u])
    u_max = np.maximum(np.maximum(a[:, u], b[:, u]), c[:, u])
    v_min = np.minimum(np.minimum(a[:, v], b[:, v]), c[:, v])
    v_max = np.maximum(np.maximum(a[:, v], b[:, v]), c[:, v])
    inside = np.zeros(len(pts), dtype=bool)
    for k, p in enumerate(pts):
        m = (u_min <= p[u]) & (p[u] <= u_max) & (v_min <= p[v]) & (p[v] <= v_max)
        if not m.any():
            continue
        tu = p[u] - a[m, u]
        tv = p[v] - a[m, v]
        bu = (tu * e2v[m] - tv * e2u[m]) * inv[m]
        bv = (e1u[m] * tv - e1v[m] * tu) * inv[m]
        hit = (bu >= 0.0) & (bv >= 0.0) & (bu + bv <= 1.0)
        if not hit.any():
            continue
        bw = 1.0 - bu[hit] - bv[hit]
        pos = bw * a[m, axis][hit] + bu[hit] * b[m, axis][hit] + bv[hit] * c[m, axis][hit]
        inside[k] = (np.sum(pos > p[axis]) % 2) == 1
    return inside


def _check_skin_protrusion(bones, skin_pts, skin_faces, skin_tree, known_exceptions=KNOWN_SKIN_EXCEPTIONS):
    """Check bones stay inside closed rest skin (dual-axis ray parity avoids cage overlaps)."""
    errors = []
    quads = skin_pts[np.asarray(skin_faces, dtype=int)]
    tris = np.concatenate([quads[:, [0, 1, 2], :], quads[:, [0, 2, 3], :]], axis=0)
    for b in bones:
        pts = b["points"][::2]
        out_mask = ~_is_inside_closed_mesh(pts, tris, axis=0)
        if out_mask.any():
            cand = pts[out_mask]
            # Confirm with +Y ray to filter grazing hits on silhouette edges.
            out_y = ~_is_inside_closed_mesh(cand, tris, axis=1)
            real_out = cand[out_y]
            if len(real_out):
                dist, _ = skin_tree.query(real_out)
                out_mm = float(dist.max() * 1000.0)
                limit_mm = known_exceptions.get((b["id"], b["side"]), MAX_SKIN_OUT_MM)
                if out_mm > limit_mm:
                    errors.append(
                        f"skin {b['id']}/{b['side']}: protrudes {out_mm:.2f}mm > "
                        f"{limit_mm:.1f}mm ({len(real_out)} pts)"
                    )
    return errors


def _check_joint_contacts(bones):
    """Verify axial neck chain and jaw TMJ meet continuously (<= MAX_JOINT_GAP_MM)."""
    errors = []
    by_id = {(b["id"], b["side"]): b for b in bones}
    for a_id, b_id in REQUIRED_JOINT_CONTACTS:
        ba = by_id.get((a_id, "center"))
        bb = by_id.get((b_id, "center"))
        if ba is None or bb is None:
            continue
        d, _ = bb["tree"].query(ba["points"])
        gap_mm = float(d.min() * 1000.0)
        if gap_mm > MAX_JOINT_GAP_MM:
            errors.append(f"gap {a_id}<->{b_id}: {gap_mm:.2f}mm > {MAX_JOINT_GAP_MM:.1f}mm")
    return errors


def _check_pose_overlap(rig, bones, pose_name, matrices_list):
    """Check non-adjacent bone pairs for > 5 mm penetration on sampled frames."""
    errors = []
    # Sample up to 12 frames per clip to stay comfortably under 60 s.
    step = max(1, len(matrices_list) // 12)
    sample_mats = matrices_list[::step]
    # Pre-check pairs on same side (skip self, same joint, and declared adjacent bones).
    pairs = []
    for i in range(len(bones)):
        bi = bones[i]
        for j in range(i + 1, len(bones)):
            bj = bones[j]
            if bi["joint"] == bj["joint"]:
                continue
            if bj["id"] in bi["adjacent"] or bi["id"] in bj["adjacent"]:
                continue
            if bi["side"] != bj["side"] and "center" not in (bi["side"], bj["side"]):
                continue
            pairs.append((bi, bj))

    worst_by_pair = {}
    for mat in sample_mats:
        for bi, bj in pairs:
            mi, mj = mat[bi["joint"]], mat[bj["joint"]]
            pi = bi["points"] @ mi[:, :3].T + mi[:, 3]
            pj = bj["points"] @ mj[:, :3].T + mj[:, 3]
            # Fast AABB reject.
            if np.any(pi.max(0) < pj.min(0)) or np.any(pj.max(0) < pi.min(0)):
                continue
            # Transform bi sample vertices into bj rest frame and check signed normal depth.
            local_i = (pi[::4] - mj[:, 3]) @ mj[:, :3]
            d, idx = bj["tree"].query(local_i)
            signed = np.einsum("ij,ij->i", local_i - bj["points"][idx], bj["normals"][idx])
            depth_mm = float(np.max(np.where(signed < 0.0, d * 1000.0, 0.0)))
            if depth_mm > MAX_BONE_OVERLAP_MM:
                key = f"{bi['id']}/{bi['side']}<->{bj['id']}/{bj['side']}"
                worst_by_pair[key] = max(worst_by_pair.get(key, 0.0), depth_mm)

    for key, depth in sorted(worst_by_pair.items()):
        errors.append(f"overlap {pose_name} {key}: {depth:.2f}mm > {MAX_BONE_OVERLAP_MM:.1f}mm")
    return errors


def _run_self_test(rig, skin_pts, skin_faces, skin_tree):
    cube = [0, 0, 0, 20, 20, 20]
    p, t = anatomy_mesh.mesh({"step": 5, "forms": [cube]})
    pts = rig.rest["pelvis"] + p * 0.001
    fake_bone = dict(
        id="test_bone",
        name="Test bone",
        side="center",
        joint=rig.names.index("pelvis"),
        joint_name="pelvis",
        points=pts,
        triangles=t,
        normals=_vertex_normals(pts, t),
        tree=cKDTree(pts),
        adjacent=set(),
    )
    bad_profile = {
        "roles": {"bad_role": "no_such_joint"},
        "sides": ["left", "right"],
        "bones": [{"id": "test_bone", "role": "bad_role"}],
        "muscles": [{
            "id": "m1",
            "target_cm3": 100,
            "source": "",
            "confidence": "yaklaşık",
            "depth": 0,
            "filler": False,
            "heads": [{
                "id": "h1",
                "origin": {"bone": "test_bone", "line": [[50, 0, 0], [60, 0, 0]]},
                "insertion": {"bone": "missing_bone", "line": [[0, 0, 0], [10, 0, 0]]},
            }],
        }],
    }
    errs = _check_names_and_lines(rig, bad_profile, [fake_bone])
    assert any("no_such_joint" in e for e in errs), "missed bad joint"
    assert any("missing_bone" in e for e in errs), "missed missing bone"
    assert any("surface" in e for e in errs), "missed distant line point"
    print(f"SELFTEST names/lines: caught {len(errs)} errors")

    # Mirror fail test.
    b_l = dict(fake_bone, id="b", side="left", points=pts.copy())
    b_r = dict(fake_bone, id="b", side="right", points=pts.copy() + np.array([0.05, 0.0, 0.0]))
    m_errs = _check_mirror([b_l, b_r])
    assert m_errs, "missed broken mirror"
    print(f"SELFTEST mirror: caught -> {m_errs[0]}")

    # Skin protrusion fail test.
    b_out = dict(fake_bone, points=pts + np.array([0.5, 0.0, 0.0]))
    s_errs = _check_skin_protrusion([b_out], skin_pts, skin_faces, skin_tree)
    assert s_errs, "missed skin protrusion"
    print(f"SELFTEST skin: caught -> {s_errs[0]}")

    # Overlap fail test: shift second bone by 10 mm so vertices sit strictly inside it.
    pts_b2 = pts + np.array([0.010, 0.0, 0.0])
    b2 = dict(
        fake_bone,
        id="other_bone",
        joint=rig.names.index("spine.1"),
        joint_name="spine.1",
        points=pts_b2,
        normals=_vertex_normals(pts_b2, t),
        tree=cKDTree(pts_b2),
    )
    id_mats = [np.array([np.c_[np.eye(3), np.zeros(3)] for _ in rig.names])]
    o_errs = _check_pose_overlap(rig, [fake_bone, b2], "self", id_mats)
    assert o_errs, "missed overlapping bones"
    print(f"SELFTEST overlap: caught -> {o_errs[0]}")
    print("PASS self-test: all 4 corruption checks caught")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Verify checks fail on bad inputs")
    ap.add_argument("--species", default="horse")
    args = ap.parse_args()

    rig = bv.Recorder(json.loads((rm.ASSETS / f"rigs/{args.species}.json").read_text(encoding="utf-8")))
    body = json.loads((rm.ASSETS / f"bodies/{args.species}.json").read_text(encoding="utf-8"))
    profile_path = rm.ASSETS / f"anatomy/{args.species}_body.json"
    mesh = bc.make(rig, body)
    skin_pts = np.asarray(mesh["points"], dtype=float)
    skin_faces = mesh["faces"]
    skin_tree = cKDTree(skin_pts)

    if args.self_test:
        _run_self_test(rig, skin_pts, skin_faces, skin_tree)
        return

    if not profile_path.is_file():
        print(f"WAIT: {profile_path} not yet created by NEON")
        raise SystemExit(2)

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    bones = _build_body_bones(rig, profile)
    errors = []
    errors.extend(_check_names_and_lines(rig, profile, bones))
    errors.extend(_check_mirror(bones))
    errors.extend(_check_joint_contacts(bones))
    errors.extend(_check_skin_protrusion(bones, skin_pts, skin_faces, skin_tree, KNOWN_SKIN_EXCEPTIONS if args.species == "horse" else {}))

    rig.log = {}
    gallop_poses = rm.measure(rig, rig.motions["gaits"]["gallop"], 48)[0]
    gallop_mats = [bv.matrices(rig, rig.log[id(p)]) for p in gallop_poses]
    errors.extend(_check_pose_overlap(rig, bones, "gallop", gallop_mats))

    acts = ra.actions(rig)
    if "lie" in acts:
        lie_mats = [bv.matrices(rig, (f["pos"], f["world"])) for f in ra.solve(rig, acts["lie"])[::2]]
        errors.extend(_check_pose_overlap(rig, bones, "lie", lie_mats))

    if errors:
        for e in errors:
            print(f"FAIL {e}")
        raise SystemExit(1)
    print(f"PASS body skeleton: bones={len(bones)} muscles={len(profile.get('muscles', []))}")


if __name__ == "__main__":
    main()
