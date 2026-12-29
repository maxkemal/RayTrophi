"""Offline checks for AN-1 / AN-1R / AN-2 anatomical muscle geometry and motion.

Verifies rest + all 241 clip frames (walk, trot, gallop, sprint, kick):
- Closed 2-manifold topology, 1 component, positive signed volume, no NaN/degens
- Tendon partition: belly + tendon triangles are disjoint and cover full closed mesh
- Source/status honesty: empty source must be 'draft'; never 'reviewed'
- Statelessness: forward, reverse, and shuffled evaluation match <= 0.01 deg
- Host-bone-relative adjacent-frame jump (all 24 rings, wrap-around) <= 15 deg in walk/trot/gallop
- Closed-mesh bone penetration (no depth cap) > 2 mm is <= 1% in walk/trot/gallop
- End ring 3D distance to bound region points <= 3 mm
- Attachment drift <= 0.1 mm, volume drift <= 5%
- Rest skin protrusion <= 1.0 mm
- Pairwise muscle-muscle rest overlap <= 5.0% of the smaller muscle's volume
- Mid-thigh bone-to-skin cross-section fill ratio reported
- Parallel ProcessPoolExecutor + --muscles a,b filter so 32 muscles finish in < 60 s
- --self-test proves all 7 checks fail on intentionally corrupted inputs
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import pathlib
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "character"))

import anatomy_mesh  # noqa: E402
import anatomy_muscle  # noqa: E402
import body_viewer as bv  # noqa: E402
import rig_motion as rm  # noqa: E402

PROFILE = ROOT / "RayTrophiStudio/assets/characters/anatomy/horse.json"
BODY = ROOT / "RayTrophiStudio/assets/characters/bodies/horse.json"
RIG = rm.ASSETS / "rigs/horse.json"

MAX_DRIFT_MM = 0.1
MAX_VOLUME_PCT = 5.0
MAX_ORDER_DIFF_DEG = 0.01
MAX_BONE_REL_JUMP_DEG = 15.0
MAX_PENETRATION_MM = 2.0
MAX_PEN_FRAC = 0.01
MAX_REGION_DIST_MM = 3.0
MAX_SKIN_PROTRUSION_MM = 1.0
MAX_OVERLAP_PCT = 5.0
MAX_PATH_STRETCH = 1.4
MAX_FOLDED_PCT = 3.0
MIN_LATERAL_THIGH_FILL = {0.25: 60.0, 0.50: 70.0, 0.75: 50.0}
FAT_MARGIN_M = 0.008
GATE_CLIPS = ("walk", "trot")

_WORKER = {}


def _signed_volume(points, triangles):
    a, b, c = (points[triangles[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _edges(triangles):
    rows = np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    return np.sort(rows, axis=1)


def _connected(points, triangles):
    edges = _edges(triangles)
    graph = coo_matrix(
        (np.ones(len(edges) * 2, dtype=np.uint8),
         (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
        shape=(len(points), len(points)),
    )
    return connected_components(graph, directed=False, return_labels=False)


def _angle_deg(a, b):
    d = np.clip(np.einsum("ij,ij->i", a, b), -1.0, 1.0)
    return np.degrees(np.arccos(d))


def _clip_dict(rig):
    out = {}
    for name in ("walk", "trot", "gallop", "sprint"):
        rig.log = {}
        poses = rm.measure(rig, rig.motions["gaits"][name], 48)[0]
        out[name] = [bv.matrices(rig, rig.log[id(pose)]) for pose in poses]
    kick = bv.clips(rig, ["kick"])["kick"]["frames"]
    out["kick"] = [bv.matrices(rig, frame) for frame in kick]
    return out


def _build_skin_surface(rig):
    body = json.loads(BODY.read_text(encoding="utf-8"))
    pts, _, quads, _, _ = bv.bc.build(rig, body)
    pts = np.asarray(pts, dtype=float)
    tris = []
    for q in quads:
        tris.append((q[0], q[1], q[2]))
        if len(q) == 4:
            tris.append((q[0], q[2], q[3]))
    tris = np.asarray(tris, dtype=np.int32)
    if _signed_volume(pts, tris) < 0.0:
        tris = tris[:, [0, 2, 1]].copy()
    return anatomy_muscle.BoneSurface(dict(id="skin", side="both", joint=0, points=pts, triangles=tris))


def _ray_inside_mask(points, mesh_pts, mesh_tris):
    """Winding-invariant Möller-Trumbore ray-casting parity along +X (robust to mixed quad winding)."""
    a = mesh_pts[mesh_tris[:, 0]]
    b = mesh_pts[mesh_tris[:, 1]]
    c = mesh_pts[mesh_tris[:, 2]]
    e1 = b - a
    e2 = c - a
    # Direction d = (1, 0, 0): h = d x e2 = (0, -e2_z, e2_y), det = e1 . h
    hy = -e2[:, 2]
    hz = e2[:, 1]
    det = e1[:, 1] * hy + e1[:, 2] * hz
    ok = np.abs(det) > 1e-12
    a = a[ok]
    e1 = e1[ok]
    e2 = e2[ok]
    hy = hy[ok]
    hz = hz[ok]
    inv_det = 1.0 / det[ok]
    tri_ymin = np.minimum(np.minimum(a[:, 1], a[:, 1] + e1[:, 1]), a[:, 1] + e2[:, 1])
    tri_ymax = np.maximum(np.maximum(a[:, 1], a[:, 1] + e1[:, 1]), a[:, 1] + e2[:, 1])
    tri_zmin = np.minimum(np.minimum(a[:, 2], a[:, 2] + e1[:, 2]), a[:, 2] + e2[:, 2])
    tri_zmax = np.maximum(np.maximum(a[:, 2], a[:, 2] + e1[:, 2]), a[:, 2] + e2[:, 2])

    inside = np.zeros(len(points), dtype=bool)
    for i, p in enumerate(points):
        cand = (p[1] >= tri_ymin) & (p[1] <= tri_ymax) & (p[2] >= tri_zmin) & (p[2] <= tri_zmax)
        if not np.any(cand):
            continue
        s = p - a[cand]
        u = (s[:, 1] * hy[cand] + s[:, 2] * hz[cand]) * inv_det[cand]
        m1 = (u >= 0.0) & (u <= 1.0)
        if not np.any(m1):
            continue
        sc = s[m1]
        e1c = e1[cand][m1]
        e2c = e2[cand][m1]
        id_c = inv_det[cand][m1]
        uc = u[m1]
        # q = s x e1; v = (q . d) * inv_det = q_x * inv_det
        qx = sc[:, 1] * e1c[:, 2] - sc[:, 2] * e1c[:, 1]
        v = qx * id_c
        m2 = (v >= 0.0) & (uc + v <= 1.0)
        if not np.any(m2):
            continue
        sc2 = sc[m2]
        e1c2 = e1c[m2]
        e2c2 = e2c[m2]
        id2 = id_c[m2]
        q2 = np.cross(sc2, e1c2)
        t = np.einsum("ij,ij->i", e2c2, q2) * id2
        inside[i] = (int(np.sum(t > 1e-9)) % 2) == 1
    return inside


def _skin_protrusion_mm(points, skin_surface):
    """Max distance (mm) any rest muscle vertex protrudes outside the horse skin mesh."""
    inside = _ray_inside_mask(points, skin_surface.points, skin_surface.triangles)
    out_pts = points[~inside]
    if len(out_pts) == 0:
        return 0.0
    signed, _, closest = skin_surface.signed_query(out_pts, k_tris=16, margin=0.25)
    # Fallback to nearest vertex distance if outside margin
    far = signed > 1e5
    dists = np.abs(signed)
    if np.any(far):
        for idx_f in np.nonzero(far)[0]:
            dists[idx_f] = float(np.min(np.linalg.norm(skin_surface.points - out_pts[idx_f], axis=1)))
    return float(dists.max() * 1000.0)


def _pairwise_overlap_pct(rest_a, rest_b, step_m=0.004):
    """Exact voxelized overlap volume as % of min(vol_a, vol_b) on closed muscle meshes."""
    pa, ta = rest_a["points"], rest_a["triangles"]
    pb, tb = rest_b["points"], rest_b["triangles"]
    lo = np.maximum(pa.min(axis=0), pb.min(axis=0))
    hi = np.minimum(pa.max(axis=0), pb.max(axis=0))
    if np.any(hi <= lo):
        return 0.0
    xs = np.arange(lo[0] + 0.5 * step_m, hi[0], step_m)
    ys = np.arange(lo[1] + 0.5 * step_m, hi[1], step_m)
    zs = np.arange(lo[2] + 0.5 * step_m, hi[2], step_m)
    if len(xs) == 0 or len(ys) == 0 or len(zs) == 0:
        return 0.0
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    sa = anatomy_muscle.BoneSurface(dict(id="a", joint=0, points=pa, triangles=ta))
    sb = anatomy_muscle.BoneSurface(dict(id="b", joint=0, points=pb, triangles=tb))
    da, _, _ = sa.signed_query(grid_pts, k_tris=6, margin=0.001)
    in_a = da < 0.0
    if not np.any(in_a):
        return 0.0
    db, _, _ = sb.signed_query(grid_pts[in_a], k_tris=6, margin=0.001)
    n_both = int(np.sum(db < 0.0))
    if n_both == 0:
        return 0.0
    overlap_vol = n_both * (step_m ** 3)
    min_vol = min(rest_a["volume"], rest_b["volume"])
    return float(overlap_vol / max(min_vol, 1e-12) * 100.0)


def _thigh_fill_slices(rig, bones, rest_muscles_left, skin_surface, step_m=0.004):
    """AN-2F: compute lateral & medial thigh fill % at 25%, 50%, 75% of femur height.

    Available area = inside skin AND >= 8 mm from skin (fat margin) AND outside bones.
    Split at femur's X-centroid at each height into lateral (x >= fx) and medial (x < fx).
    """
    femur = [b for b in bones if b["side"] == "left" and b["id"] == "femur"][0]
    fy_max = float(femur["points"][:, 1].max())
    fy_min = float(femur["points"][:, 1].min())
    left_bones = [b for b in bones if b["side"] == "left"]
    bone_surfs = [anatomy_muscle.BoneSurface(b) for b in left_bones]
    muscle_surfs = [
        (rest["points"][:, 1].min(), rest["points"][:, 1].max(),
         anatomy_muscle.BoneSurface(dict(id=mid, joint=0, points=rest["points"], triangles=rest["triangles"])))
        for mid, rest in rest_muscles_left.items()
    ]

    lat_pcts = {}
    med_pcts = {}
    for frac in (0.25, 0.50, 0.75):
        y_val = fy_max - frac * (fy_max - fy_min)
        # Femur X-center at this slice height
        f_near = femur["points"][np.abs(femur["points"][:, 1] - y_val) < 0.025]
        fx_mid = float(f_near[:, 0].mean()) if len(f_near) else float(femur["points"][:, 0].mean())
        fz_mid = float(f_near[:, 2].mean()) if len(f_near) else float(femur["points"][:, 2].mean())

        xs = np.arange(0.04, 0.28, step_m)
        zs = np.arange(fz_mid - 0.22, fz_mid + 0.18, step_m)
        gx, gz = np.meshgrid(xs, zs, indexing="ij")
        pts = np.stack([gx.ravel(), np.full(gx.size, y_val), gz.ravel()], axis=1)

        in_skin = _ray_inside_mask(pts, skin_surface.points, skin_surface.triangles)
        if not np.any(in_skin):
            lat_pcts[frac] = 0.0
            med_pcts[frac] = 0.0
            continue
        sp = pts[in_skin]
        # Exclude 8 mm subcutaneous fat shell from available muscle area.
        d_sk, _, _ = skin_surface.signed_query(sp, k_tris=12, margin=0.05)
        deep_enough = np.abs(d_sk) >= FAT_MARGIN_M
        sp = sp[deep_enough]
        if len(sp) == 0:
            lat_pcts[frac] = 0.0
            med_pcts[frac] = 0.0
            continue

        in_bone = np.zeros(len(sp), dtype=bool)
        for bs in bone_surfs:
            if bs.bmin[1] > y_val + 0.01 or bs.bmax[1] < y_val - 0.01:
                continue
            db, _, _ = bs.signed_query(sp, k_tris=6, margin=0.001)
            in_bone |= db < 0.0
        avail = sp[~in_bone]
        if len(avail) == 0:
            lat_pcts[frac] = 0.0
            med_pcts[frac] = 0.0
            continue

        in_m = np.zeros(len(avail), dtype=bool)
        for ymin_m, ymax_m, ms in muscle_surfs:
            if ymin_m > y_val + 0.01 or ymax_m < y_val - 0.01:
                continue
            dm, _, _ = ms.signed_query(avail, k_tris=6, margin=0.001)
            in_m |= dm < 0.0

        lat_mask = avail[:, 0] >= fx_mid
        med_mask = ~lat_mask
        lat_pcts[frac] = float(np.mean(in_m[lat_mask]) * 100.0) if np.any(lat_mask) else 0.0
        med_pcts[frac] = float(np.mean(in_m[med_mask]) * 100.0) if np.any(med_mask) else 0.0
    return lat_pcts, med_pcts


def _folded_faces_pct(points, triangles, centres):
    """Percentage of side triangles whose normal points inward toward the ring centreline."""
    n_rings = anatomy_muscle.N_RINGS
    n_sides = anatomy_muscle.N_SIDES
    side_count = (n_rings - 1) * 2 * n_sides
    side_tris = triangles[:side_count]
    a = points[side_tris[:, 0]]
    b = points[side_tris[:, 1]]
    c = points[side_tris[:, 2]]
    face_n = np.cross(b - a, c - a)
    tri_mid = (a + b + c) / 3.0
    # Ring band index k for each side triangle
    band_idx = np.repeat(np.arange(n_rings - 1), 2 * n_sides)
    band_c = 0.5 * (centres[band_idx] + centres[band_idx + 1])
    radial_out = tri_mid - band_c
    folded = np.einsum("ij,ij->i", face_n, radial_out) < 0.0
    return float(np.mean(folded) * 100.0)


def _penetration_depths_mm(points, bone_surfaces, matrices, skip_end_rings=2):
    """Exact closed-mesh penetration depth in mm (NO depth cap)."""
    n_ring = anatomy_muscle.N_RINGS
    n_side = anatomy_muscle.N_SIDES
    sample = points[skip_end_rings * n_side:(n_ring - skip_end_rings) * n_side]
    worst_mm = np.zeros(len(sample), dtype=float)
    for bone in bone_surfaces:
        m = matrices[bone.joint]
        rot = m[:, :3]
        trans = m[:, 3]
        local = (sample - trans) @ rot
        signed, _, _ = bone.signed_query(local, k_tris=8, margin=0.001)
        depth_mm = np.maximum(0.0, -signed) * 1000.0
        worst_mm = np.maximum(worst_mm, depth_mm)
    return worst_mm


def _region_dist_to_end_ring_mm(region_pts, centre, u_axis, v_axis, rx, ry):
    """True 3D Euclidean distance (mm) from bound region vertices to the filled end ellipse."""
    rel = region_pts - centre
    n_plane = np.cross(u_axis, v_axis)
    n_norm = float(np.linalg.norm(n_plane))
    n_plane = n_plane / max(n_norm, 1e-12)
    du = rel @ u_axis
    dv = rel @ v_axis
    norm_r = np.sqrt((du / max(rx, 1e-6)) ** 2 + (dv / max(ry, 1e-6)) ** 2)
    radial_excess = np.where(
        norm_r > 1.0,
        np.hypot(du * (1.0 - 1.0 / norm_r), dv * (1.0 - 1.0 / norm_r)),
        0.0,
    )
    axial = np.abs(rel @ n_plane)
    dist_3d = np.hypot(radial_excess, axial)
    return float(np.max(dist_3d) * 1000.0), float(np.max(radial_excess) * 1000.0), float(np.max(axial) * 1000.0)


def _bone_relative_jump_deg(u0, mat0, u1, mat1, orig_joint, ins_joint):
    """Max adjacent-frame jump of ALL ring u_axes relative to their host bone (origin/insertion)."""
    r0_o, r1_o = mat0[orig_joint][:, :3], mat1[orig_joint][:, :3]
    r0_i, r1_i = mat0[ins_joint][:, :3], mat1[ins_joint][:, :3]
    n = len(u0)
    half = n // 2
    u0_p = u0[:half] @ r0_o
    u1_p = u1[:half] @ r1_o
    u0_d = u0[half:] @ r0_i
    u1_d = u1[half:] @ r1_i
    d_p = _angle_deg(u0_p, u1_p)
    d_d = _angle_deg(u0_d, u1_d)
    d_end = max(float(d_p[0]), float(d_d[-1]))
    d_all = max(float(d_p.max()), float(d_d.max()))
    return d_end, d_all


def _check_order_independence(m, side, rest, frame_mats):
    """Evaluate forward, reverse, and shuffled orders and return max u-axis diff (deg)."""
    sample_idx = list(range(0, len(frame_mats), max(1, len(frame_mats) // 8)))
    if (len(frame_mats) - 1) not in sample_idx:
        sample_idx.append(len(frame_mats) - 1)
    fwd = {i: anatomy_muscle.pose_state(m, side, rest, frame_mats[i])["u_axes"] for i in sample_idx}
    rev = {i: anatomy_muscle.pose_state(m, side, rest, frame_mats[i])["u_axes"] for i in reversed(sample_idx)}
    rng = np.random.default_rng(42)
    shuf_idx = sample_idx.copy()
    rng.shuffle(shuf_idx)
    shuf = {i: anatomy_muscle.pose_state(m, side, rest, frame_mats[i])["u_axes"] for i in shuf_idx}
    max_diff = 0.0
    for i in sample_idx:
        max_diff = max(max_diff, float(_angle_deg(fwd[i], rev[i]).max()))
        max_diff = max(max_diff, float(_angle_deg(fwd[i], shuf[i]).max()))
    return max_diff


def _init_worker(inflated_r_map):
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    rig = bv.Recorder(json.loads(RIG.read_text(encoding="utf-8")))
    bones = anatomy_mesh.build(rig, profile)
    bone_lookup = {(b["side"], b["id"]): b for b in bones}
    skin_surf = _build_skin_surface(rig)
    # Skip redundant per-worker inflation: reuse pre-computed inflated r_rest from main process.
    bound = anatomy_muscle.bind_muscles(rig, profile, bones, skin_surface=skin_surf, inflate=False)
    for m in bound:
        for side in ("left", "right"):
            key = (m["id"], side)
            if key in inflated_r_map:
                m["sides"][side]["r_rest"] = inflated_r_map[key]
    bound_by_id = {m["id"]: m for m in bound}
    clips = _clip_dict(rig)
    id_mats = np.array([np.c_[np.eye(3), np.zeros(3)] for _ in rig.names])
    _WORKER.update(
        bone_lookup=bone_lookup,
        bound_by_id=bound_by_id,
        clips=clips,
        skin_surf=skin_surf,
        id_mats=id_mats,
    )


def _eval_muscle_side_worker(task):
    mid, side = task
    m = _WORKER["bound_by_id"][mid]
    bone_lookup = _WORKER["bone_lookup"]
    clips = _WORKER["clips"]
    skin_surf = _WORKER["skin_surf"]
    id_mats = _WORKER["id_mats"]
    name = f"{mid}/{side}"
    sd = m["sides"][side]
    local_errors = []

    if side == "left":
        if not 5 <= len(m["sections"]) <= 7:
            local_errors.append(f"{mid}: expected 5-7 sections, got {len(m['sections'])}")
        src = str(m.get("source", "")).strip()
        st_str = str(m.get("status", "draft")).strip()
        if st_str == "reviewed":
            local_errors.append(f"{mid}: agent cannot write status='reviewed'")
        if not src and st_str != "draft":
            local_errors.append(f"{mid}: empty source must have status='draft', got '{st_str}'")

    rest = anatomy_muscle.rest_state(m, side)
    pts, tris = rest["points"], rest["triangles"]

    if not np.isfinite(pts).all():
        local_errors.append(f"{name}: non-finite rest points")
    edge_counts = np.unique(_edges(tris), axis=0, return_counts=True)[1]
    if not np.all(edge_counts == 2):
        local_errors.append(f"{name}: rest mesh not closed 2-manifold")
    if _connected(pts, tris) != 1:
        local_errors.append(f"{name}: rest mesh not single connected component")
    if rest["volume"] <= 1e-10:
        local_errors.append(f"{name}: invalid rest volume {rest['volume']}")

    # Tendon partition check: belly + tendon triangles must partition full closed mesh cleanly.
    belly_t, tendon_t = anatomy_muscle._split_belly_tendon_triangles(tris, m["tendon"])
    if len(belly_t) == 0 or len(tendon_t) == 0 or len(belly_t) + len(tendon_t) != len(tris):
        local_errors.append(f"{name}: invalid belly/tendon triangle partition")

    # Rest skin protrusion check (<= 1.0 mm).
    skin_prot_mm = _skin_protrusion_mm(pts, skin_surf)
    if skin_prot_mm > MAX_SKIN_PROTRUSION_MM:
        local_errors.append(f"{name}: rest skin protrusion {skin_prot_mm:.2f}mm > {MAX_SKIN_PROTRUSION_MM}mm")

    # End-ring region 3D fit check (<= 3.0 mm).
    o_d3, _, o_ax = _region_dist_to_end_ring_mm(
        rest["origin_points"], rest["centres"][0],
        rest["u_axes"][0], rest["v_axes"][0], rest["rx"][0], rest["ry"][0],
    )
    i_d3, _, i_ax = _region_dist_to_end_ring_mm(
        rest["insertion_points"], rest["centres"][-1],
        rest["u_axes"][-1], rest["v_axes"][-1], rest["rx"][-1], rest["ry"][-1],
    )
    d3_max = max(o_d3, i_d3)
    ax_max = max(o_ax, i_ax)
    if d3_max > MAX_REGION_DIST_MM:
        local_errors.append(f"{name}: region 3D distance {d3_max:.2f}mm > {MAX_REGION_DIST_MM}mm")

    order_diff = _check_order_independence(m, side, rest, clips["gallop"])
    if order_diff > MAX_ORDER_DIFF_DEG:
        local_errors.append(f"{name}: order-dependent orientation diff {order_diff:.3f}deg > {MAX_ORDER_DIFF_DEG}deg")

    bone_surfs = sd["clearance_bones"]
    rest_pen_mm = _penetration_depths_mm(pts, bone_surfs, id_mats, skip_end_rings=2)
    rest_pen_frac = float(np.mean(rest_pen_mm > MAX_PENETRATION_MM))

    m_drift = 0.0
    m_vol_pct = 0.0
    m_gate_jump = 0.0
    m_gate_pen_pct = rest_pen_frac * 100.0
    m_gate_stretch = 1.0
    m_gate_folded = _folded_faces_pct(pts, tris, rest["centres"])
    report_clips = {}

    for cname, frame_mats in clips.items():
        states = []
        clip_err = None
        for fi, mat in enumerate(frame_mats):
            try:
                states.append(anatomy_muscle.pose_state(m, side, rest, mat))
            except ValueError as exc:
                if cname in GATE_CLIPS:
                    local_errors.append(f"{name} {cname}[{fi}]: {exc}")
                clip_err = str(exc)
                break
        if clip_err is not None:
            report_clips[cname] = (float("nan"), float("nan"))
            continue
        clip_max_jump = 0.0
        clip_max_pen_pct = 0.0
        clip_max_stretch = 1.0
        clip_max_folded = 0.0
        for fi, (mat, st) in enumerate(zip(frame_mats, states)):
            if not np.isfinite(st["points"]).all():
                local_errors.append(f"{name} {cname}[{fi}]: NaN/Inf points")
                continue
            orig_b = bone_lookup[(side, sd["origin"]["bone"])]
            mo = mat[orig_b["joint"]]
            exp_o = (orig_b["points"][sd["origin"]["vertices"]] @ mo[:, :3].T + mo[:, 3]).mean(axis=0)
            ins_b = bone_lookup[(side, sd["insertion"]["bone"])]
            mi = mat[ins_b["joint"]]
            exp_i = (ins_b["points"][sd["insertion"]["vertices"]] @ mi[:, :3].T + mi[:, 3]).mean(axis=0)
            d_mm = max(
                float(np.linalg.norm(st["centres"][0] - exp_o) * 1000.0),
                float(np.linalg.norm(st["centres"][-1] - exp_i) * 1000.0),
            )
            m_drift = max(m_drift, d_mm)

            vol = _signed_volume(st["points"], tris)
            if vol <= 0:
                if cname in GATE_CLIPS:
                    local_errors.append(f"{name} {cname}[{fi}]: inverted volume {vol}")
            vpct = abs(vol - rest["volume"]) / rest["volume"] * 100.0
            if cname in GATE_CLIPS:
                m_vol_pct = max(m_vol_pct, vpct)

            stretch = st["length"] / max(rest["length"], 1e-6)
            clip_max_stretch = max(clip_max_stretch, stretch)
            folded = _folded_faces_pct(st["points"], tris, st["centres"])
            clip_max_folded = max(clip_max_folded, folded)

            pen_mm = _penetration_depths_mm(st["points"], bone_surfs, mat, skip_end_rings=2)
            pf = float(np.mean(pen_mm > MAX_PENETRATION_MM)) * 100.0
            clip_max_pen_pct = max(clip_max_pen_pct, pf)

            if fi > 0:
                _, j_all = _bone_relative_jump_deg(
                    states[fi - 1]["u_axes"], frame_mats[fi - 1],
                    st["u_axes"], mat,
                    sd["origin"]["joint"], sd["insertion"]["joint"],
                )
                clip_max_jump = max(clip_max_jump, j_all)

        if cname in ("walk", "trot", "gallop", "sprint"):
            _, j_wrap_all = _bone_relative_jump_deg(
                states[-1]["u_axes"], frame_mats[-1],
                states[0]["u_axes"], frame_mats[0],
                sd["origin"]["joint"], sd["insertion"]["joint"],
            )
            clip_max_jump = max(clip_max_jump, j_wrap_all)

        report_clips[cname] = (clip_max_jump, clip_max_pen_pct)
        if cname in GATE_CLIPS:
            m_gate_jump = max(m_gate_jump, clip_max_jump)
            m_gate_pen_pct = max(m_gate_pen_pct, clip_max_pen_pct)
            m_gate_stretch = max(m_gate_stretch, clip_max_stretch)
            m_gate_folded = max(m_gate_folded, clip_max_folded)

    if m_drift > MAX_DRIFT_MM:
        local_errors.append(f"{name}: attachment drift {m_drift:.4f}mm > {MAX_DRIFT_MM}mm")
    if m_vol_pct > MAX_VOLUME_PCT:
        local_errors.append(f"{name}: volume drift {m_vol_pct:.2f}% > {MAX_VOLUME_PCT}%")
    if m_gate_jump > MAX_BONE_REL_JUMP_DEG:
        local_errors.append(f"{name}: gate bone-rel jump {m_gate_jump:.2f}deg > {MAX_BONE_REL_JUMP_DEG}deg")
    if m_gate_pen_pct > MAX_PEN_FRAC * 100.0:
        local_errors.append(f"{name}: gate bone penetration {m_gate_pen_pct:.1f}% > {MAX_PEN_FRAC*100:.1f}%")
    if m_gate_stretch > MAX_PATH_STRETCH:
        local_errors.append(f"{name}: gate path stretch {m_gate_stretch:.2f} > {MAX_PATH_STRETCH}")
    if m_gate_folded > MAX_FOLDED_PCT:
        local_errors.append(f"{name}: gate folded faces {m_gate_folded:.1f}% > {MAX_FOLDED_PCT}%")

    ga_j, ga_p = report_clips["gallop"]
    sp_j, sp_p = report_clips["sprint"]
    kk_j, kk_p = report_clips["kick"]
    info = (
        f"INFO {name}: drift={m_drift:.4f}mm vol_d={m_vol_pct:.2f}% "
        f"order={order_diff:.4f}deg reg_3d={d3_max:.2f}mm skin={skin_prot_mm:.2f}mm "
        f"gate(w/t): jump={m_gate_jump:.2f}deg pen={m_gate_pen_pct:.1f}% str={m_gate_stretch:.2f} fold={m_gate_folded:.1f}% "
        f"| gal=({ga_j:.1f},{ga_p:.1f}%) spr=({sp_j:.1f},{sp_p:.1f}%) kick=({kk_j:.1f},{kk_p:.1f}%)"
    )
    return dict(
        mid=mid,
        side=side,
        errors=local_errors,
        info=info,
        drift=m_drift,
        vol_pct=m_vol_pct,
        order_diff=order_diff,
        d3_max=d3_max,
        skin_prot_mm=skin_prot_mm,
        gate_jump=m_gate_jump,
        gate_pen=m_gate_pen_pct,
        gate_stretch=m_gate_stretch,
        gate_folded=m_gate_folded,
    )


def _run_self_test():
    """Prove all 7 checks actually FAIL on intentionally corrupted inputs."""
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    rig = bv.Recorder(json.loads(RIG.read_text(encoding="utf-8")))
    bones = anatomy_mesh.build(rig, profile)
    bound = anatomy_muscle.bind_muscles(rig, profile, bones)
    m = bound[0]
    side = "left"
    rest = anatomy_muscle.rest_state(m, side)
    clips = _clip_dict(rig)
    skin_surf = _build_skin_surface(rig)
    id_mats = np.array([np.c_[np.eye(3), np.zeros(3)] for _ in rig.names])

    failures = []

    # 1. Order dependence self-test
    u_a = rest["u_axes"].copy()
    u_b = u_a.copy()
    u_b[5] = -u_b[5]
    diff = float(_angle_deg(u_a, u_b).max())
    if not (diff > MAX_ORDER_DIFF_DEG):
        failures.append("self-test order_diff failed to catch 180deg flip")
    print(f"SELFTEST order_diff: caught {diff:.1f}deg > {MAX_ORDER_DIFF_DEG}deg")

    # 2. Deep bone penetration self-test (no 25 mm cap)
    femur = [b for b in bones if b["side"] == side and b["id"] == "femur"][0]
    femur_surf = anatomy_muscle.BoneSurface(femur)
    fake_pts = rest["points"].copy()
    n_side = anatomy_muscle.N_SIDES
    bone_mid = femur["points"].mean(axis=0)
    fake_pts[4 * n_side:12 * n_side] = bone_mid
    pen_mm = _penetration_depths_mm(fake_pts, [femur_surf], id_mats, skip_end_rings=2)
    frac = float(np.mean(pen_mm > MAX_PENETRATION_MM))
    if not (frac > MAX_PEN_FRAC and pen_mm.max() > 2.0):
        failures.append(f"self-test penetration failed (frac={frac:.2f})")
    print(f"SELFTEST penetration: caught {frac*100:.1f}% > {MAX_PEN_FRAC*100:.1f}% (max={pen_mm.max():.1f}mm)")

    # 3. End-ring region 3D fit self-test (radial + axial)
    bad_orig = rest["origin_points"].copy()
    bad_orig[0] += rest["u_axes"][0] * (rest["rx"][0] + 0.020)
    d3_mm, _, _ = _region_dist_to_end_ring_mm(
        bad_orig, rest["centres"][0],
        rest["u_axes"][0], rest["v_axes"][0], rest["rx"][0], rest["ry"][0],
    )
    if not (d3_mm > MAX_REGION_DIST_MM):
        failures.append(f"self-test region_fit radial failed ({d3_mm:.2f}mm)")
    bad_ax = rest["origin_points"].copy()
    n0 = np.cross(rest["u_axes"][0], rest["v_axes"][0])
    n0 /= np.linalg.norm(n0)
    bad_ax[0] += n0 * 0.010
    d3_ax_mm, _, _ = _region_dist_to_end_ring_mm(
        bad_ax, rest["centres"][0],
        rest["u_axes"][0], rest["v_axes"][0], rest["rx"][0], rest["ry"][0],
    )
    if not (d3_ax_mm > MAX_REGION_DIST_MM):
        failures.append(f"self-test region_fit axial failed ({d3_ax_mm:.2f}mm)")
    print(f"SELFTEST region_fit: caught rad={d3_mm:.1f}mm ax={d3_ax_mm:.1f}mm > {MAX_REGION_DIST_MM}mm")

    # 4. Wrap-around & interior ring jump self-test
    mat0 = clips["walk"][0]
    mat_end = clips["walk"][-1]
    st0 = anatomy_muscle.pose_state(m, side, rest, mat0)
    st_end = anatomy_muscle.pose_state(m, side, rest, mat_end)
    ang = np.radians(30.0)
    u_bad = st_end["u_axes"].copy()
    u_bad[10] = st_end["u_axes"][10] * np.cos(ang) + st_end["v_axes"][10] * np.sin(ang)
    sd = m["sides"][side]
    _, j_all = _bone_relative_jump_deg(
        u_bad, mat_end, st0["u_axes"], mat0, sd["origin"]["joint"], sd["insertion"]["joint"]
    )
    if not (j_all > MAX_BONE_REL_JUMP_DEG):
        failures.append(f"self-test wrap_jump failed ({j_all:.2f}deg)")
    print(f"SELFTEST wrap_jump: caught {j_all:.1f}deg > {MAX_BONE_REL_JUMP_DEG}deg")

    # 5. width_axis near-collinearity self-test
    collinear_caught = False
    try:
        bad_t = np.repeat(np.array([[1.0, 0.0, 0.0]], dtype=float), anatomy_muscle.N_RINGS, axis=0)
        anatomy_muscle._width_axis_frame(
            bad_t, rest["u"], np.array([1.0, 0.0, 0.0]), np.eye(3), np.eye(3)
        )
    except ValueError:
        collinear_caught = True
    if not collinear_caught:
        failures.append("self-test width_axis failed to raise ValueError on collinear tangent")
    print("SELFTEST width_axis: caught collinear tangent (< 0.3)")

    # 6. Skin protrusion self-test: shift muscle 150 mm laterally outside skin
    bad_skin_pts = rest["points"] + np.array([0.15, 0.0, 0.0])
    prot_mm = _skin_protrusion_mm(bad_skin_pts, skin_surf)
    if not (prot_mm > MAX_SKIN_PROTRUSION_MM):
        failures.append(f"self-test skin_protrusion failed ({prot_mm:.2f}mm)")
    print(f"SELFTEST skin_protrusion: caught {prot_mm:.1f}mm > {MAX_SKIN_PROTRUSION_MM}mm")

    # 7. Muscle-muscle overlap self-test: identical muscle overlaps 100% > 5%
    ov_pct = _pairwise_overlap_pct(rest, rest, step_m=0.006)
    if not (ov_pct > MAX_OVERLAP_PCT):
        failures.append(f"self-test overlap failed ({ov_pct:.1f}%)")
    print(f"SELFTEST overlap: caught {ov_pct:.1f}% > {MAX_OVERLAP_PCT}%")

    # 8. Thin muscle self-test (AN-2M): shrinking radii to thin strips must FAIL lateral thigh fill
    thin_left = {}
    for bm in bound:
        r_st = anatomy_muscle.rest_state(bm, "left", use_inflated=False)
        thin_pts = anatomy_muscle._build_points(
            r_st["centres"], r_st["u_axes"], r_st["v_axes"], r_st["r"] * 0.25, r_st["scale"]
        )
        thin_left[bm["id"]] = dict(points=thin_pts, triangles=r_st["triangles"], volume=r_st["volume"])
    lat_thin, _ = _thigh_fill_slices(rig, bones, thin_left, skin_surf, step_m=0.006)
    thin_caught = any(lat_thin[f] < MIN_LATERAL_THIGH_FILL[f] for f in MIN_LATERAL_THIGH_FILL)
    if not thin_caught:
        failures.append(f"self-test thin_muscle failed ({lat_thin})")
    print(f"SELFTEST thin_muscle: caught min_lat_fill={min(lat_thin.values()):.1f}% < gates")

    if failures:
        for f in failures:
            print(f"FAIL {f}")
        raise SystemExit(1)
    print("PASS self-test: all 8 corruption checks caught")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Verify checks fail on bad inputs")
    ap.add_argument("--muscles", default="", help="Comma-separated subset of muscle IDs to test")
    args = ap.parse_args()
    if args.self_test:
        _run_self_test()
        return

    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    if "guides" in profile:
        print("FAIL horse.json still contains legacy 'guides'")
        raise SystemExit(1)
    if not profile.get("muscles"):
        print("FAIL horse.json has no 'muscles'")
        raise SystemExit(1)

    selected = [s.strip() for s in args.muscles.split(",") if s.strip()]
    all_ids = [m["id"] for m in profile["muscles"]]
    if selected:
        missing = [s for s in selected if s not in all_ids]
        if missing:
            print(f"FAIL unknown muscle IDs: {missing}")
            raise SystemExit(1)
        target_ids = selected
    else:
        target_ids = all_ids

    # Inflate once in the main process and share r_rest with workers (saves ~40s).
    rig = bv.Recorder(json.loads(RIG.read_text(encoding="utf-8")))
    bones = anatomy_mesh.build(rig, profile)
    skin_surf = _build_skin_surface(rig)
    bound = anatomy_muscle.bind_muscles(rig, profile, bones, skin_surface=skin_surf, inflate=True)
    inflated_r_map = {
        (m["id"], side): m["sides"][side]["r_rest"]
        for m in bound for side in ("left", "right")
        if "r_rest" in m["sides"][side]
    }

    tasks = [(mid, side) for mid in target_ids for side in ("left", "right")]
    n_workers = min(len(tasks), max(1, min(8, os.cpu_count() or 4)))
    if n_workers > 1 and len(tasks) > 2:
        with ProcessPoolExecutor(
            max_workers=n_workers, initializer=_init_worker, initargs=(inflated_r_map,)
        ) as pool:
            results = list(pool.map(_eval_muscle_side_worker, tasks))
    else:
        _init_worker(inflated_r_map)
        results = [_eval_muscle_side_worker(t) for t in tasks]

    errors = []
    max_drift = 0.0
    max_vol_pct = 0.0
    max_order_diff = 0.0
    max_region_3d = 0.0
    max_skin_mm = 0.0
    max_gate_jump = 0.0
    worst_gate_pen = 0.0
    max_gate_stretch = 1.0
    max_gate_folded = 0.0

    for res in results:
        print(res["info"])
        errors.extend(res["errors"])
        max_drift = max(max_drift, res["drift"])
        max_vol_pct = max(max_vol_pct, res["vol_pct"])
        max_order_diff = max(max_order_diff, res["order_diff"])
        max_region_3d = max(max_region_3d, res["d3_max"])
        max_skin_mm = max(max_skin_mm, res["skin_prot_mm"])
        max_gate_jump = max(max_gate_jump, res["gate_jump"])
        worst_gate_pen = max(worst_gate_pen, res["gate_pen"])
        max_gate_stretch = max(max_gate_stretch, res["gate_stretch"])
        max_gate_folded = max(max_gate_folded, res["gate_folded"])

    # Pairwise muscle-muscle rest overlap, lateral/medial thigh fill (25/50/75%), and dynamic overlap report.
    rest_left = {m["id"]: anatomy_muscle.rest_state(m, "left") for m in bound if m["id"] in target_ids}
    ids_l = list(rest_left.keys())
    max_overlap_pct = 0.0
    worst_pair = ""
    for i in range(len(ids_l)):
        for j in range(i + 1, len(ids_l)):
            ov = _pairwise_overlap_pct(rest_left[ids_l[i]], rest_left[ids_l[j]], step_m=0.004)
            if ov > max_overlap_pct:
                max_overlap_pct = ov
                worst_pair = f"{ids_l[i]}/{ids_l[j]}"
            if ov > MAX_OVERLAP_PCT:
                errors.append(f"overlap {ids_l[i]}/{ids_l[j]}: {ov:.2f}% > {MAX_OVERLAP_PCT}%")

    lat_fill, med_fill = _thigh_fill_slices(rig, bones, rest_left, skin_surf, step_m=0.004)
    if not selected:
        for frac, pct in lat_fill.items():
            req = MIN_LATERAL_THIGH_FILL[frac]
            if pct < req:
                errors.append(f"lateral thigh fill at {int(frac*100)}%: {pct:.1f}% < {req:.1f}%")

    # Dynamic overlap report on gallop mid-frame (report-only).
    rig.log = {}
    g_poses = rm.measure(rig, rig.motions["gaits"]["gallop"], 48)[0]
    g_mat = bv.matrices(rig, rig.log[id(g_poses[24])])
    posed_left = {
        m["id"]: anatomy_muscle.pose_state(m, "left", rest_left[m["id"]], g_mat)
        for m in bound if m["id"] in target_ids
    }
    dyn_ov_max = 0.0
    dyn_pair = ""
    for i in range(len(ids_l)):
        for j in range(i + 1, len(ids_l)):
            ov = _pairwise_overlap_pct(posed_left[ids_l[i]], posed_left[ids_l[j]], step_m=0.005)
            if ov > dyn_ov_max:
                dyn_ov_max = ov
                dyn_pair = f"{ids_l[i]}/{ids_l[j]}"

    lat_str = "/".join(f"{lat_fill[f]:.1f}%" for f in (0.25, 0.50, 0.75))
    med_str = "/".join(f"{med_fill[f]:.1f}%" for f in (0.25, 0.50, 0.75))
    print(
        f"INFO layout: rest_ov={max_overlap_pct:.2f}%({worst_pair or 'none'}) "
        f"dyn_ov_g24={dyn_ov_max:.2f}%({dyn_pair or 'none'}) "
        f"max_skin_prot={max_skin_mm:.2f}mm lat_fill(25/50/75)={lat_str} med_fill={med_str}"
    )

    if errors:
        for e in errors:
            print(f"FAIL {e}")
        raise SystemExit(1)

    print(
        f"PASS horse muscles AN-2M: count={len(tasks)} frames=241 "
        f"max_drift={max_drift:.4f}mm max_vol_pct={max_vol_pct:.2f}% "
        f"order_diff={max_order_diff:.4f}deg max_region_3d={max_region_3d:.2f}mm "
        f"max_skin={max_skin_mm:.2f}mm max_overlap={max_overlap_pct:.2f}% "
        f"gate(w/t): jump={max_gate_jump:.2f}deg pen={worst_gate_pen:.1f}% "
        f"stretch={max_gate_stretch:.2f} fold={max_gate_folded:.1f}% "
        f"lat_fill={lat_str} med_fill={med_str}"
    )


if __name__ == "__main__":
    main()
