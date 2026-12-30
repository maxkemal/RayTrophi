"""Anatomical muscle geometry, binding, width-axis ring motion, and 3D-SDF bone clearance.

All geometry math lives here in Python. Viewers only draw the packaged rings,
triangles, and rest cross-sections without re-implementing curve, tendon, or volume formulas.
"""
import base64
from copy import deepcopy

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

import anatomy_mesh


N_RINGS = 24
N_SIDES = 16
MIN_WIDTH_PERP = 0.3

_CLEAR_ANGLES_8 = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
_CLEAR_CA_8 = np.cos(_CLEAR_ANGLES_8)[None, :, None]
_CLEAR_SA_8 = np.sin(_CLEAR_ANGLES_8)[None, :, None]
_CLEAR_ANGLES_16 = np.linspace(0.0, 2.0 * np.pi, N_SIDES, endpoint=False)
_CLEAR_CA_16 = np.cos(_CLEAR_ANGLES_16)[None, :, None]
_CLEAR_SA_16 = np.sin(_CLEAR_ANGLES_16)[None, :, None]


def _unit(v):
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    return v / norm


def _side_sign(side):
    return -1.0 if side == "right" else 1.0


def _to_metres(point_mm, side):
    arr = np.asarray(point_mm, dtype=float)
    return np.array([arr[0] * _side_sign(side), arr[1], arr[2]], dtype=float) * 0.001


def _signed_volume(points, triangles):
    a = points[triangles[:, 0]]
    b = points[triangles[:, 1]]
    c = points[triangles[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _angle_weighted_normals(points, triangles):
    """Angle-weighted vertex and face normals for exact closed-mesh inside tests."""
    p0 = points[triangles[:, 0]]
    p1 = points[triangles[:, 1]]
    p2 = points[triangles[:, 2]]
    face_raw = np.cross(p1 - p0, p2 - p0)
    face_norm = np.linalg.norm(face_raw, axis=1, keepdims=True)
    face_n = face_raw / np.maximum(1e-12, face_norm)

    v_norm = np.zeros_like(points)
    edges = ((p1 - p0, p2 - p0), (p2 - p1, p0 - p1), (p0 - p2, p1 - p2))
    for i, (e1, e2) in enumerate(edges):
        n1 = e1 / np.maximum(1e-12, np.linalg.norm(e1, axis=1, keepdims=True))
        n2 = e2 / np.maximum(1e-12, np.linalg.norm(e2, axis=1, keepdims=True))
        ang = np.arccos(np.clip(np.einsum("ij,ij->i", n1, n2), -1.0, 1.0))
        np.add.at(v_norm, triangles[:, i], face_n * ang[:, None])
    v_norm /= np.maximum(1e-12, np.linalg.norm(v_norm, axis=1, keepdims=True))
    return v_norm, face_n


def _build_edge_normals_array(triangles, face_normals):
    """Fully vectorized (N_tris, 3, 3) edge pseudonormals (no Python triangle loops)."""
    n_tris = len(triangles)
    e0 = triangles[:, [0, 1]]
    e1 = triangles[:, [1, 2]]
    e2 = triangles[:, [2, 0]]
    all_edges = np.vstack([e0, e1, e2])
    sorted_edges = np.sort(all_edges, axis=1)
    max_v = int(triangles.max()) + 1
    keys = sorted_edges[:, 0].astype(np.int64) * max_v + sorted_edges[:, 1].astype(np.int64)
    uniq, inv = np.unique(keys, return_inverse=True)
    fn_rep = np.vstack([face_normals, face_normals, face_normals])
    accum = np.zeros((len(uniq), 3), dtype=float)
    np.add.at(accum, inv, fn_rep)
    accum /= np.maximum(1e-12, np.linalg.norm(accum, axis=1, keepdims=True))
    edge_n = accum[inv]
    return np.stack([edge_n[:n_tris], edge_n[n_tris:2 * n_tris], edge_n[2 * n_tris:]], axis=1)


def _build_bone_sdf_grid(spec, side, rest_origin):
    """Build a 3D signed distance grid in bone rest space (metres) directly from implicit forms."""
    step_mm = max(float(spec["step"]), 5.0)
    bounds = np.array([anatomy_mesh.primitive(row) for row in spec["forms"]])
    pad_mm = 3.0 * step_mm + 16.0
    low = bounds[:, 0].min(0) - pad_mm
    high = bounds[:, 1].max(0) + pad_mm
    xs = np.arange(low[0], high[0] + step_mm * 0.5, step_mm)
    ys = np.arange(low[1], high[1] + step_mm * 0.5, step_mm)
    zs = np.arange(low[2], high[2] + step_mm * 0.5, step_mm)
    grid = (xs[:, None, None], ys[None, :, None], zs[None, None, :])
    field = anatomy_mesh.primitive(spec["forms"][0], grid)
    for row in spec["forms"][1:]:
        other = anatomy_mesh.primitive(row, grid)
        width = 2.6 * float(spec["step"])
        blend = np.maximum(width - np.abs(field - other), 0.0)
        field = np.minimum(field, other) - 0.25 * blend * blend / width
    for row in spec.get("cut", []):
        field = np.maximum(field, -anatomy_mesh.primitive(row, grid))
    if spec.get("smooth"):
        sigma = float(spec["smooth"]) * (float(spec["step"]) / step_mm)
        if sigma > 0.05:
            field = gaussian_filter(field, sigma)
    sdf_m = (field * 0.001).astype(np.float32)
    step_m = step_mm * 0.001
    if side == "right":
        sdf_m = np.ascontiguousarray(sdf_m[::-1, :, :])
        origin_m = rest_origin + np.array([-xs[-1], ys[0], zs[0]], dtype=float) * 0.001
    else:
        origin_m = rest_origin + np.array([xs[0], ys[0], zs[0]], dtype=float) * 0.001
    gx, gy, gz = np.gradient(sdf_m, step_m)
    grad = np.stack([gx, gy, gz], axis=-1).astype(np.float32)
    gnorm = np.linalg.norm(grad, axis=-1, keepdims=True)
    # Normalize SDF magnitude by local gradient norm so smoothed/blended bones report true Euclidean depth.
    sdf_m = (sdf_m / np.maximum(gnorm[..., 0], 0.45)).astype(np.float32)
    grad = np.where(gnorm > 1e-6, grad / np.maximum(gnorm, 1e-6), 0.0).astype(np.float32)
    return sdf_m, grad, origin_m, step_m


class BoneSurface:
    """Bone acceleration structure: fast 3D SDF grid for clearance + lazy exact closed-mesh query."""

    def __init__(self, bone_dict, spec=None, rest_origin=None):
        self.id = bone_dict["id"]
        self.side = bone_dict.get("side", "left")
        self.joint = int(bone_dict["joint"])
        self.points = np.asarray(bone_dict["points"], dtype=float)
        self.triangles = np.asarray(bone_dict["triangles"], dtype=np.int32)
        self.bmin = self.points.min(axis=0)
        self.bmax = self.points.max(axis=0)
        self.centroid = self.points.mean(axis=0)

        # Precomputed 3D SDF grid in rest space for fast clearance pushing.
        if spec is not None and rest_origin is not None:
            self.sdf, self.sdf_grad, self.sdf_origin, self.sdf_step = _build_bone_sdf_grid(
                spec, self.side, np.asarray(rest_origin, dtype=float)
            )
            self.sdf_shape = np.array(self.sdf.shape, dtype=float)
            self.sdf_hi = self.sdf_origin + (self.sdf_shape - 1.0) * self.sdf_step
        else:
            self.sdf = None
            self.sdf_grad = None
            self.sdf_origin = None
            self.sdf_step = 0.0
            self.sdf_shape = None
            self.sdf_hi = None

        # Lazy exact closed-mesh structures (only built if signed_query is called, e.g. in tests).
        self._mesh_ready = False
        self.v_normals = None
        self.f_normals = None
        self.edge_normals_arr = None
        self.tri_tree = None

    def _ensure_mesh_accel(self):
        if self._mesh_ready:
            return
        self.v_normals, self.f_normals = _angle_weighted_normals(self.points, self.triangles)
        self.edge_normals_arr = _build_edge_normals_array(self.triangles, self.f_normals)
        centroids = self.points[self.triangles].mean(axis=1)
        self.tri_tree = cKDTree(centroids)
        self._mesh_ready = True

    def sample_sdf(self, local_pts):
        """Trilinearly sample bone rest-space 3D SDF and unit outward gradient."""
        n = len(local_pts)
        signed = np.full(n, 1e6, dtype=float)
        normals = np.zeros((n, 3), dtype=float)
        if self.sdf is None:
            s, gn, _ = self.signed_query(local_pts, k_tris=4, margin=0.02)
            return s, gn
        mask = np.all(
            (local_pts >= self.sdf_origin) & (local_pts <= self.sdf_hi - 1e-9),
            axis=1,
        )
        idxs = np.nonzero(mask)[0]
        if len(idxs) == 0:
            return signed, normals
        coords = (local_pts[idxs] - self.sdf_origin) / self.sdf_step
        i0 = np.floor(coords).astype(np.int32)
        hi = np.array(self.sdf.shape, dtype=np.int32) - 2
        i0 = np.clip(i0, 0, hi)
        f = coords - i0
        ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]
        fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
        wx0, wx1 = 1.0 - fx, fx
        wy0, wy1 = 1.0 - fy, fy
        wz0, wz1 = 1.0 - fz, fz

        s = self.sdf
        g = self.sdf_grad
        val = (
            s[ix, iy, iz] * (wx0 * wy0 * wz0)
            + s[ix + 1, iy, iz] * (wx1 * wy0 * wz0)
            + s[ix, iy + 1, iz] * (wx0 * wy1 * wz0)
            + s[ix + 1, iy + 1, iz] * (wx1 * wy1 * wz0)
            + s[ix, iy, iz + 1] * (wx0 * wy0 * wz1)
            + s[ix + 1, iy, iz + 1] * (wx1 * wy0 * wz1)
            + s[ix, iy + 1, iz + 1] * (wx0 * wy1 * wz1)
            + s[ix + 1, iy + 1, iz + 1] * (wx1 * wy1 * wz1)
        )
        gv = (
            g[ix, iy, iz] * (wx0 * wy0 * wz0)[:, None]
            + g[ix + 1, iy, iz] * (wx1 * wy0 * wz0)[:, None]
            + g[ix, iy + 1, iz] * (wx0 * wy1 * wz0)[:, None]
            + g[ix + 1, iy + 1, iz] * (wx1 * wy1 * wz0)[:, None]
            + g[ix, iy, iz + 1] * (wx0 * wy0 * wz1)[:, None]
            + g[ix + 1, iy, iz + 1] * (wx1 * wy0 * wz1)[:, None]
            + g[ix, iy + 1, iz + 1] * (wx0 * wy1 * wz1)[:, None]
            + g[ix + 1, iy + 1, iz + 1] * (wx1 * wy1 * wz1)[:, None]
        )
        gv /= np.maximum(1e-9, np.linalg.norm(gv, axis=1, keepdims=True))
        signed[idxs] = val
        normals[idxs] = gv
        return signed, normals

    def signed_query(self, local_pts, k_tris=8, margin=0.04):
        """Exact vectorized closed-mesh signed-distance query in bone rest space (NO depth cap)."""
        n = len(local_pts)
        signed = np.full(n, 1e6, dtype=float)
        normals = np.zeros((n, 3), dtype=float)
        closest = np.zeros((n, 3), dtype=float)
        mask = np.all(
            (local_pts >= self.bmin - margin) & (local_pts <= self.bmax + margin),
            axis=1,
        )
        idxs = np.nonzero(mask)[0]
        if len(idxs) == 0:
            return signed, normals, closest
        self._ensure_mesh_accel()
        pts = local_pts[idxs]
        k = min(k_tris, len(self.triangles))
        _, cand = self.tri_tree.query(pts, k=k)
        if k == 1:
            cand = cand[:, None]

        tris = self.triangles[cand]
        a = self.points[tris[:, :, 0]]
        b = self.points[tris[:, :, 1]]
        c = self.points[tris[:, :, 2]]
        ab = b - a
        ac = c - a
        ap = pts[:, None, :] - a
        d1 = np.einsum("mkj,mkj->mk", ab, ap)
        d2 = np.einsum("mkj,mkj->mk", ac, ap)
        bp = pts[:, None, :] - b
        d3 = np.einsum("mkj,mkj->mk", ab, bp)
        d4 = np.einsum("mkj,mkj->mk", ac, bp)
        cp = pts[:, None, :] - c
        d5 = np.einsum("mkj,mkj->mk", ab, cp)
        d6 = np.einsum("mkj,mkj->mk", ac, cp)
        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4

        denom = va + vb + vc
        safe_denom = np.where(np.abs(denom) > 1e-18, denom, 1.0)
        u = np.clip(va / safe_denom, 0.0, 1.0)
        v = np.clip(vb / safe_denom, 0.0, 1.0)
        w = np.clip(vc / safe_denom, 0.0, 1.0)

        m_a = (d1 <= 0.0) & (d2 <= 0.0)
        m_b = (d3 >= 0.0) & (d4 <= d3)
        m_c = (d6 >= 0.0) & (d5 <= d6)
        m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & ~m_a & ~m_b
        m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & ~m_a & ~m_c
        m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0) & ~m_b & ~m_c

        t_ab = np.clip(d1 / np.where(np.abs(d1 - d3) > 1e-18, d1 - d3, 1.0), 0.0, 1.0)
        t_ac = np.clip(d2 / np.where(np.abs(d2 - d6) > 1e-18, d2 - d6, 1.0), 0.0, 1.0)
        denom_bc = (d4 - d3) + (d5 - d6)
        t_bc = np.clip((d4 - d3) / np.where(np.abs(denom_bc) > 1e-18, denom_bc, 1.0), 0.0, 1.0)

        u = np.where(m_a, 1.0, np.where(m_b | m_c | m_bc, 0.0, np.where(m_ab, 1.0 - t_ab, np.where(m_ac, 1.0 - t_ac, u))))
        v = np.where(m_b, 1.0, np.where(m_a | m_c | m_ac, 0.0, np.where(m_ab, t_ab, np.where(m_bc, 1.0 - t_bc, v))))
        w = np.where(m_c, 1.0, np.where(m_a | m_b | m_ab, 0.0, np.where(m_ac, t_ac, np.where(m_bc, t_bc, w))))

        q = a * u[:, :, None] + b * v[:, :, None] + c * w[:, :, None]
        diff = pts[:, None, :] - q
        d2_all = np.einsum("mkj,mkj->mk", diff, diff)
        best_j = np.argmin(d2_all, axis=1)
        rows = np.arange(len(idxs))
        best_ti = cand[rows, best_j]
        best_q = q[rows, best_j]
        best_diff = diff[rows, best_j]
        best_dist = np.sqrt(d2_all[rows, best_j])
        best_bary = np.stack([u[rows, best_j], v[rows, best_j], w[rows, best_j]], axis=1)

        fn = self.f_normals[best_ti].copy()
        tri_win = self.triangles[best_ti]
        eps = 1e-6
        va_m = best_bary[:, 0] > 1.0 - eps
        vb_m = best_bary[:, 1] > 1.0 - eps
        vc_m = best_bary[:, 2] > 1.0 - eps
        fn[va_m] = self.v_normals[tri_win[va_m, 0]]
        fn[vb_m] = self.v_normals[tri_win[vb_m, 1]]
        fn[vc_m] = self.v_normals[tri_win[vc_m, 2]]
        not_v = ~va_m & ~vb_m & ~vc_m
        e_ab = not_v & (best_bary[:, 2] < eps)
        e_bc = not_v & (best_bary[:, 0] < eps)
        e_ca = not_v & (best_bary[:, 1] < eps)
        if np.any(e_ab):
            fn[e_ab] = self.edge_normals_arr[best_ti[e_ab], 0]
        if np.any(e_bc):
            fn[e_bc] = self.edge_normals_arr[best_ti[e_bc], 1]
        if np.any(e_ca):
            fn[e_ca] = self.edge_normals_arr[best_ti[e_ca], 2]

        sign = np.where(np.einsum("ij,ij->i", best_diff, fn) < 0.0, -1.0, 1.0)
        signed[idxs] = sign * best_dist
        normals[idxs] = fn
        closest[idxs] = best_q
        return signed, normals, closest


def _bind_region(rig, bone_lookup, side, region_spec):
    host = region_spec["bone"]
    bone = bone_lookup[(side, host)]
    rest_origin = rig.rest[rig.names[bone["joint"]]]
    hints = region_spec["hints"]
    if not 3 <= len(hints) <= 8:
        raise ValueError(f"Region on {host} must have 3-8 hint points, got {len(hints)}")
    indices = []
    pts = []
    for hint in hints:
        target = rest_origin + _to_metres(hint, side)
        idx = int(np.argmin(np.linalg.norm(bone["points"] - target, axis=1)))
        indices.append(idx)
        pts.append(bone["points"][idx].tolist())
    pts_arr = np.asarray(pts, dtype=float)
    return dict(
        bone=host,
        joint=int(bone["joint"]),
        vertices=indices,
        points=pts,
        centre=pts_arr.mean(axis=0).tolist(),
    )


def _bind_via(rig, bone_lookup, side, via_list):
    bound = []
    for entry in via_list:
        host = entry["bone"]
        bone = bone_lookup[(side, host)]
        rest_origin = rig.rest[rig.names[bone["joint"]]]
        target = rest_origin + _to_metres(entry["point"], side)
        bound.append(dict(
            bone=host,
            joint=int(bone["joint"]),
            point=target.tolist(),
        ))
    return bound


def _sample_sections(sections, n_rings=N_RINGS):
    if not 5 <= len(sections) <= 7:
        raise ValueError(f"Muscle must have 5-7 sections, got {len(sections)}")
    us = np.array([float(s["u"]) for s in sections], dtype=float)
    ws = np.array([float(s["width"]) * 0.0005 for s in sections], dtype=float)
    ts = np.array([float(s["thickness"]) * 0.0005 for s in sections], dtype=float)
    tws = np.radians(np.array([float(s.get("twist", 0.0)) for s in sections], dtype=float))
    if np.any(np.diff(us) <= 0) or us[0] != 0.0 or us[-1] != 1.0:
        raise ValueError("Section u values must strictly increase from 0.0 to 1.0")
    if np.any(ws <= 0) or np.any(ts <= 0):
        raise ValueError("Section width and thickness must be positive")
    u_grid = np.linspace(0.0, 1.0, n_rings)
    rx = np.maximum(1e-4, PchipInterpolator(us, ws)(u_grid))
    ry = np.maximum(1e-4, PchipInterpolator(us, ts)(u_grid))
    twist = PchipInterpolator(us, tws)(u_grid)
    return u_grid, rx, ry, twist


def _ray_inside_mask(points, mesh_pts, mesh_tris):
    """Winding-invariant Möller-Trumbore ray-casting parity along +X."""
    a = mesh_pts[mesh_tris[:, 0]]
    b = mesh_pts[mesh_tris[:, 1]]
    c = mesh_pts[mesh_tris[:, 2]]
    e1 = b - a
    e2 = c - a
    hy = -e2[:, 2]
    hz = e2[:, 1]
    det = e1[:, 1] * hy + e1[:, 2] * hz
    ok = np.abs(det) > 1e-12
    a, e1, e2, hy, hz = a[ok], e1[ok], e2[ok], hy[ok], hz[ok]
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
        qx = sc[:, 1] * e1c[:, 2] - sc[:, 2] * e1c[:, 1]
        v = qx * id_c
        m2 = (v >= 0.0) & (uc + v <= 1.0)
        if not np.any(m2):
            continue
        q2 = np.cross(sc[m2], e1c[m2])
        t = np.einsum("ij,ij->i", e2c[m2], q2) * id_c[m2]
        inside[i] = (int(np.sum(t > 1e-9)) % 2) == 1
    return inside


def build_skin_surface(rig, profile):
    """Build closed skin mesh surface from species body JSON (no hardcoded species paths)."""
    import json
    import pathlib
    import body_cage as bc

    root = pathlib.Path(__file__).resolve().parents[2]
    body_path = root / "RayTrophiStudio/assets/characters/bodies" / f"{profile['rig']}.json"
    if not body_path.exists():
        return None
    body = json.loads(body_path.read_text(encoding="utf-8"))
    pts, _, quads, _, _ = bc.build(rig, body)
    pts = np.asarray(pts, dtype=float)
    tris = []
    for q in quads:
        tris.append((q[0], q[1], q[2]))
        if len(q) == 4:
            tris.append((q[0], q[2], q[3]))
    tris = np.asarray(tris, dtype=np.int32)
    if _signed_volume(pts, tris) < 0.0:
        tris = tris[:, [0, 2, 1]].copy()
    return BoneSurface(dict(id="skin", side="both", joint=0, points=pts, triangles=tris))


def _ellipse_polar_radii(rx, ry, n_sides=N_SIDES):
    """Convert ellipse semi-axes (rx, ry) per ring to exact polar radii r[N_RINGS, N_SIDES]."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    ca = np.cos(angles)[None, :]
    sa = np.sin(angles)[None, :]
    rx2 = rx[:, None]
    ry2 = ry[:, None]
    return (rx2 * ry2) / np.maximum(1e-9, np.sqrt((ry2 * ca) ** 2 + (rx2 * sa) ** 2))


def _point_inside_muscle_tube(pts, centres, u_axes, v_axes, r_grid, margin=0.0005):
    """Fast vectorized check: which points lie inside (or within margin of) a star-shaped muscle tube."""
    # Find closest ring centre for each query point.
    diff = pts[:, None, :] - centres[None, :, :]  # (P, R, 3)
    d2 = np.einsum("prj,prj->pr", diff, diff)
    k_best = np.argmin(d2, axis=1)
    # Check axial bounds along the curve so points beyond end caps don't falsely hit.
    n_rings = len(centres)
    k_prev = np.maximum(0, k_best - 1)
    k_next = np.minimum(n_rings - 1, k_best + 1)
    seg = centres[k_next] - centres[k_prev]
    seg_len = np.linalg.norm(seg, axis=1)
    t_ax = seg / np.maximum(1e-9, seg_len[:, None])
    rel = pts - centres[k_best]
    ax = np.einsum("ij,ij->i", rel, t_ax)
    max_ax = 0.65 * seg_len + margin
    in_ax = np.abs(ax) <= max_ax

    du = np.einsum("ij,ij->i", rel, u_axes[k_best])
    dv = np.einsum("ij,ij->i", rel, v_axes[k_best])
    rho = np.hypot(du, dv)
    theta = np.arctan2(dv, du) % (2.0 * np.pi)
    f_idx = theta * (N_SIDES / (2.0 * np.pi))
    j0 = np.floor(f_idx).astype(np.int32) % N_SIDES
    j1 = (j0 + 1) % N_SIDES
    frac = f_idx - np.floor(f_idx)
    r_lim = (1.0 - frac) * r_grid[k_best, j0] + frac * r_grid[k_best, j1]
    return in_ax & (rho < r_lim + margin)


def _inflate_side_muscles(bound_muscles, side, skin_surface, fat_margin_m=0.008, step_m=0.002):
    """AN-2F: grow all muscles on `side` simultaneously in rest pose until hitting constraints.

    Stop conditions per (muscle, ring, dir):
    - bone surface + 1 mm
    - skin surface - fat_margin (8 mm)
    - neighbor muscle + 0.5 mm
    - muscle max_mm cap (tendon regions do not grow)
    Followed by clamped smoothing (never exceeds stop limits).
    """
    if not bound_muscles:
        return
    angles = np.linspace(0.0, 2.0 * np.pi, N_SIDES, endpoint=False)
    ca = np.cos(angles)[None, :, None]
    sa = np.sin(angles)[None, :, None]

    # Build initial un-inflated rest frames & radial tables for all muscles on this side.
    states = []
    bones = bound_muscles[0]["sides"][side].get("clearance_bones", ())
    for m in bound_muscles:
        st = rest_state(m, side, use_inflated=False)
        sd = m["sides"][side]
        r0 = st["r"].copy()
        t0, t1 = float(m["tendon"][0]), float(m["tendon"][1])
        k0 = max(1, min(N_RINGS - 3, int(round(t0 * (N_RINGS - 1)))))
        k1 = min(N_RINGS - 2, max(k0 + 1, int(round((1.0 - t1) * (N_RINGS - 1)))))
        u_grid = st["u"]
        belly_w = np.zeros(N_RINGS, dtype=float)
        for k in range(k0 + 1, k1):
            d_end = min(k - k0, k1 - k)
            # Smooth Hermite taper over 2 rings at both ends avoids boxy transitions while filling 25%/75% thigh.
            t_ramp = min(1.0, d_end / 2.0)
            belly_w[k] = t_ramp * t_ramp * (3.0 - 2.0 * t_ramp)
        max_m = float(m.get("max_mm", 60.0)) * 0.001
        max_r = r0 + np.maximum(0.0, max_m - r0) * belly_w[:, None]
        dirs = st["u_axes"][:, None, :] * ca + st["v_axes"][:, None, :] * sa  # (R, S, 3)
        states.append(dict(
            m=m,
            sd=sd,
            centres=st["centres"],
            u_axes=st["u_axes"],
            v_axes=st["v_axes"],
            dirs=dirs,
            r0=r0,
            r=r0.copy(),
            max_r=max_r,
            active=(belly_w[:, None] > 0.0) & (max_r > r0 + 1e-4),
        ))

    n_m = len(states)
    # Build skin clearance query helper once.
    skin_pts = skin_surface.points if skin_surface is not None else None
    skin_tris = skin_surface.triangles if skin_surface is not None else None

    max_steps = int(np.ceil(0.10 / step_m))
    for _step in range(max_steps):
        any_active = False
        # Precompute AABBs for fast neighbor culling.
        aabbs = []
        for s in states:
            rmax = float(s["r"].max()) + 0.005
            aabbs.append((s["centres"].min(axis=0) - rmax, s["centres"].max(axis=0) + rmax))

        for i, s in enumerate(states):
            act_k, act_j = np.nonzero(s["active"])
            if len(act_k) == 0:
                continue
            any_active = True
            r_cand = s["r"][act_k, act_j] + step_m
            blocked = r_cand > s["max_r"][act_k, act_j]
            p_cand = s["centres"][act_k] + s["dirs"][act_k, act_j] * r_cand[:, None]

            # 1. Bone + 1 mm stop (3D SDF grid).
            if not np.all(blocked):
                rem = np.nonzero(~blocked)[0]
                pr = p_cand[rem]
                pmin, pmax = pr.min(axis=0) - 0.005, pr.max(axis=0) + 0.005
                for bone in bones:
                    if np.any(pmax < bone.bmin) or np.any(pmin > bone.bmax):
                        continue
                    sgn, _ = bone.sample_sdf(pr)
                    hit_b = sgn < 0.001
                    if np.any(hit_b):
                        blocked[rem[hit_b]] = True

            # 2. Skin - fat_margin (8 mm) stop.
            if skin_surface is not None and not np.all(blocked):
                rem = np.nonzero(~blocked)[0]
                pr = p_cand[rem]
                in_sk = _ray_inside_mask(pr, skin_pts, skin_tris)
                hit_sk = ~in_sk
                if np.any(in_sk):
                    in_idx = np.nonzero(in_sk)[0]
                    sd_sk, _, _ = skin_surface.signed_query(pr[in_idx], k_tris=12, margin=0.05)
                    hit_sk[in_idx] = np.abs(sd_sk) < fat_margin_m
                if np.any(hit_sk):
                    blocked[rem[hit_sk]] = True

            # 3. Neighbor muscle + 0.5 mm stop.
            if not np.all(blocked):
                rem = np.nonzero(~blocked)[0]
                pr = p_cand[rem]
                pmin, pmax = pr.min(axis=0), pr.max(axis=0)
                for j, other in enumerate(states):
                    if j == i:
                        continue
                    omin, omax = aabbs[j]
                    if np.any(pmax < omin) or np.any(pmin > omax):
                        continue
                    hit_n = _point_inside_muscle_tube(
                        pr, other["centres"], other["u_axes"], other["v_axes"], other["r"], margin=0.0005
                    )
                    if np.any(hit_n):
                        blocked[rem[hit_n]] = True

            ok = ~blocked
            if np.any(ok):
                s["r"][act_k[ok], act_j[ok]] = r_cand[ok]
            if np.any(blocked):
                s["active"][act_k[blocked], act_j[blocked]] = False

        if not any_active:
            break

    # Smooth inflated radii across neighbor rings and directions, NEVER exceeding stop limits.
    for s in states:
        r_stop = s["r"].copy()
        r_sm = r_stop.copy()
        for _ in range(2):
            nxt = r_sm.copy()
            for k in range(1, N_RINGS - 1):
                ring_avg = (
                    0.5 * r_sm[k]
                    + 0.125 * r_sm[k - 1]
                    + 0.125 * r_sm[k + 1]
                    + 0.125 * np.roll(r_sm[k], 1)
                    + 0.125 * np.roll(r_sm[k], -1)
                )
                nxt[k] = np.clip(ring_avg, s["r0"][k], r_stop[k])
            r_sm = nxt
        s["sd"]["r_rest"] = r_sm.tolist()


def bind_muscles(rig, profile, bones, skin_surface=None, inflate=True):
    """Bind muscle regions, via points, ALL same-side bone SDFs, and inflate rest radii (AN-2F)."""
    muscles = deepcopy(profile.get("muscles", []))
    lookup = {(b["side"], b["id"]): b for b in bones}
    spec_by_id = {s["id"]: s for s in profile.get("bones", [])}
    surfaces_by_side = {}
    for side in profile["sides"]:
        surfaces_by_side[side] = [
            BoneSurface(
                b,
                spec=spec_by_id.get(b["id"]),
                rest_origin=rig.rest[rig.names[b["joint"]]],
            )
            for b in bones if b["side"] == side
        ]
    bound = []
    for spec in muscles:
        tendon = spec.get("tendon", [0.05, 0.15])
        if isinstance(tendon, dict):
            tendon = [float(tendon["origin"]), float(tendon["insertion"])]
        else:
            tendon = [float(tendon[0]), float(tendon[1])]
        raw_axis = np.asarray(spec.get("width_axis", [1.0, 0.0, 0.0]), dtype=float)
        u_grid, rx, ry, twist = _sample_sections(spec["sections"], N_RINGS)
        sides_data = {}
        for side in profile["sides"]:
            origin = _bind_region(rig, lookup, side, spec["origin"])
            insertion = _bind_region(rig, lookup, side, spec["insertion"])
            via = _bind_via(rig, lookup, side, spec.get("via", []))
            side_twist = (-twist if side == "right" else twist).tolist()
            w_axis = _unit(np.array([raw_axis[0] * _side_sign(side), raw_axis[1], raw_axis[2]], dtype=float))
            sides_data[side] = dict(
                origin=origin,
                insertion=insertion,
                via=via,
                width_axis=w_axis.tolist(),
                u=u_grid.tolist(),
                rx=rx.tolist(),
                ry=ry.tolist(),
                twist=side_twist,
                clearance_bones=surfaces_by_side[side],
            )
        bound.append(dict(
            id=spec["id"],
            name=spec["name"],
            tendon=tendon,
            sections=spec["sections"],
            max_mm=float(spec.get("max_mm", 60.0)),
            source=spec.get("source", ""),
            status=spec.get("status", "draft"),
            sides=sides_data,
        ))

    if inflate and bound:
        if skin_surface is None:
            skin_surface = build_skin_surface(rig, profile)
        for side in profile["sides"]:
            _inflate_side_muscles(bound, side, skin_surface)
    return bound


def _eval_curve(control_points, n_rings=N_RINGS):
    pts = np.asarray(control_points, dtype=float)
    if len(pts) < 2:
        raise ValueError("Muscle curve requires at least 2 control points")
    u_out = np.linspace(0.0, 1.0, n_rings)
    if len(pts) == 2:
        centres = (1.0 - u_out[:, None]) * pts[0] + u_out[:, None] * pts[1]
        tangent = _unit(pts[1] - pts[0])
        tangents = np.repeat(tangent[None, :], n_rings, axis=0)
        length = float(np.linalg.norm(pts[1] - pts[0]))
        return centres, tangents, length
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total < 1e-9:
        raise ValueError("Degenerate muscle control points")
    t_ctrl = np.concatenate(([0.0], np.cumsum(seg) / total))
    cs = CubicSpline(t_ctrl, pts, axis=0, bc_type="natural")
    dense_t = np.linspace(0.0, 1.0, 129)
    dense_p = cs(dense_t)
    dense_s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(dense_p, axis=0), axis=1))))
    arc_len = float(dense_s[-1])
    u_arc = np.interp(u_out * arc_len, dense_s, dense_t)
    centres = cs(u_arc)
    tangents = cs(u_arc, 1)
    tangents /= np.maximum(1e-12, np.linalg.norm(tangents, axis=1, keepdims=True))
    return centres, tangents, arc_len


def _curve_length(centres):
    return float(np.linalg.norm(np.diff(centres, axis=0), axis=1).sum())


def _width_axis_frame(tangents, u_grid, width_axis, r_orig, r_ins):
    """Stateless ring frame from muscle width_axis carried by origin and insertion bones.

    Blends r_orig @ width_axis and r_ins @ width_axis along u, takes the component
    perpendicular to each ring tangent, and raises ValueError if its length < 0.3.
    """
    w = u_grid * u_grid * (3.0 - 2.0 * u_grid)
    a = r_orig @ width_axis
    b = r_ins @ width_axis
    ref = (1.0 - w[:, None]) * a[None, :] + w[:, None] * b[None, :]
    ref /= np.maximum(1e-12, np.linalg.norm(ref, axis=1, keepdims=True))
    proj = ref - np.einsum("ij,ij->i", ref, tangents)[:, None] * tangents
    norms = np.linalg.norm(proj, axis=1)
    min_perp = float(norms.min())
    if min_perp < MIN_WIDTH_PERP:
        raise ValueError(
            f"width_axis perpendicular component {min_perp:.3f} < {MIN_WIDTH_PERP}"
        )
    rights = proj / norms[:, None]
    ups = np.cross(tangents, rights)
    ups /= np.maximum(1e-12, np.linalg.norm(ups, axis=1, keepdims=True))
    return rights, ups


def _ring_axes(rights, ups, twist):
    c = np.cos(twist)[:, None]
    s = np.sin(twist)[:, None]
    return rights * c + ups * s, -rights * s + ups * c


def _fit_end_plane_and_ring(region_pts, centre, tangent, ref_u, base_rx, base_ry):
    """Fit end cross-section plane and ellipse directly to the bound region points.

    The end ring lies in the best-fit plane of the bound bone vertices so every region
    point is <= 3 mm in 3D, and moves rigidly with its host bone in every pose.
    """
    rel = region_pts - centre
    _, _, vt = np.linalg.svd(rel, full_matrices=False)
    n_plane = vt[2].copy()
    if float(np.dot(n_plane, tangent)) < 0.0:
        n_plane = -n_plane
    u_proj = ref_u - float(np.dot(ref_u, n_plane)) * n_plane
    if np.linalg.norm(u_proj) < 1e-6:
        u_proj = vt[0]
    u_end = _unit(u_proj)
    v_end = _unit(np.cross(n_plane, u_end))

    du = rel @ u_end
    dv = rel @ v_end
    fit_rx = max(base_rx, float(np.max(np.abs(du))) + 0.001)
    fit_ry = max(base_ry, float(np.max(np.abs(dv))) + 0.001)
    norm_r = float(np.max(np.sqrt((du / max(fit_rx, 1e-6)) ** 2 + (dv / max(fit_ry, 1e-6)) ** 2)))
    if norm_r > 0.99:
        pad = norm_r / 0.99
        fit_rx *= pad
        fit_ry *= pad
    return u_end, v_end, fit_rx, fit_ry


def _tube_triangles(n_rings=N_RINGS, n_sides=N_SIDES):
    faces = []
    for k in range(n_rings - 1):
        row0 = k * n_sides
        row1 = (k + 1) * n_sides
        for j in range(n_sides):
            jn = (j + 1) % n_sides
            a, b = row0 + j, row0 + jn
            c, d = row1 + j, row1 + jn
            faces.append((a, b, c))
            faces.append((b, d, c))
    cap0 = n_rings * n_sides
    cap1 = cap0 + 1
    for j in range(n_sides):
        jn = (j + 1) % n_sides
        faces.append((cap0, jn, j))
        last = (n_rings - 1) * n_sides
        faces.append((cap1, last + j, last + jn))
    return np.asarray(faces, dtype=np.int32)


_REST_TRIS = _tube_triangles(N_RINGS, N_SIDES)


def _ensure_outward_tris(points, triangles):
    if _signed_volume(points, triangles) < 0.0:
        return triangles[:, [0, 2, 1]].copy()
    return triangles


def _build_points(centres, u_axes, v_axes, r_grid, scale):
    angles = np.linspace(0.0, 2.0 * np.pi, N_SIDES, endpoint=False)
    ca = np.cos(angles)[None, :, None]
    sa = np.sin(angles)[None, :, None]
    dirs = u_axes[:, None, :] * ca + v_axes[:, None, :] * sa
    rad = (r_grid * scale[:, None])[:, :, None]
    rings = centres[:, None, :] + dirs * rad
    return np.vstack([rings.reshape(-1, 3), centres[0:1], centres[-1:]])


def _solve_volume_scale(centres, u_axes, v_axes, r_grid, u_grid, rest_volume, tris, l0, length):
    init_s = float(np.sqrt(l0 / max(length, 1e-6)))
    window = np.sin(np.pi * u_grid) ** 0.75
    s = float(np.clip(init_s, 0.35, 2.8))
    for _ in range(4):
        prof = 1.0 + (s - 1.0) * window
        pts = _build_points(centres, u_axes, v_axes, r_grid, prof)
        vol = abs(_signed_volume(pts, tris))
        if vol < 1e-12:
            break
        err = rest_volume - vol
        if abs(err) <= 0.002 * rest_volume:
            return prof, vol
        ds = 0.01
        prof2 = 1.0 + (s + ds - 1.0) * window
        pts2 = _build_points(centres, u_axes, v_axes, r_grid, prof2)
        dvol = (abs(_signed_volume(pts2, tris)) - vol) / ds
        if abs(dvol) < 1e-12:
            break
        s = float(np.clip(s + err / dvol, 0.35, 2.8))
    prof = 1.0 + (s - 1.0) * window
    pts = _build_points(centres, u_axes, v_axes, r_grid, prof)
    return prof, abs(_signed_volume(pts, tris))


def _transform_point(matrix, p):
    return matrix[:, :3] @ p + matrix[:, 3]


def _posed_controls(side_data, matrices):
    orig = side_data["origin"]
    mo = matrices[orig["joint"]]
    orig_pts = np.array([_transform_point(mo, np.asarray(p, float)) for p in orig["points"]])
    orig_c = orig_pts.mean(axis=0)

    vias = []
    for v in side_data["via"]:
        mv = matrices[v["joint"]]
        vias.append(_transform_point(mv, np.asarray(v["point"], float)))

    ins = side_data["insertion"]
    mi = matrices[ins["joint"]]
    ins_pts = np.array([_transform_point(mi, np.asarray(p, float)) for p in ins["points"]])
    ins_c = ins_pts.mean(axis=0)
    return [orig_c, *vias, ins_c], orig_pts, ins_pts


def _compute_bone_pref_dirs(centres, bones):
    """Rest-space outward direction per bone (in bone-local coords) using 3D SDF gradients."""
    pref = {}
    int_c = centres[1:-1]
    for bone in bones:
        signed, norms = bone.sample_sdf(int_c)
        valid = (signed < 1e5) & (np.linalg.norm(norms, axis=1) > 0.5)
        if np.any(valid):
            dist = np.maximum(0.0, signed[valid])
            weights = 1.0 / ((dist + 0.025) ** 2)
            mean_dir = (norms[valid] * weights[:, None]).sum(axis=0)
            pref[bone.id] = _unit(mean_dir)
        else:
            diff = int_c - bone.centroid[None, :]
            dist = np.linalg.norm(diff, axis=1)
            weights = 1.0 / ((dist + 0.04) ** 2)
            mean_dir = (diff / np.maximum(dist[:, None], 1e-9) * weights[:, None]).sum(axis=0)
            pref[bone.id] = _unit(mean_dir)
    return pref


def _push_rings_clear_of_bones(
    centres, u_axes, v_axes, r_grid, scale, bones, matrices,
    pref_dirs=None, margin=0.002, max_passes=6, core_max_r=0.010,
):
    """AN-2M: displace ONLY the centreline using a thin core (radius <= 10 mm).

    Prevents thick inflated bellies from launching the centreline far from the bone.
    Ring orientations (u_axes, v_axes) are never modified by this push.
    """
    if not bones:
        return centres, False
    n_rings = len(centres)
    out = centres.copy()
    moved_any = False
    pin = np.ones(n_rings, dtype=float)
    pin[0] = 0.0
    pin[-1] = 0.0
    pin[1] = 0.65
    pin[-2] = 0.65
    core_r = np.minimum(r_grid, core_max_r)
    ring_r = core_r.max(axis=1)
    ca, sa = _CLEAR_CA_8, _CLEAR_SA_8
    r_samp = core_r[1:-1, ::2]
    n_samp = 9

    # Cull distant bones via rest-space AABB box test.
    active_bones = []
    interior_c = out[1:-1]
    pad_all = float(ring_r[1:-1].max()) + margin + 0.020
    for bone in bones:
        m = matrices[bone.joint]
        rot = m[:, :3]
        trans = m[:, 3]
        loc_c = (interior_c - trans) @ rot
        if np.any(np.all((loc_c >= bone.bmin - pad_all) & (loc_c <= bone.bmax + pad_all), axis=1)):
            pdir = None if pref_dirs is None else pref_dirs.get(bone.id)
            w_pdir = None if pdir is None else (rot @ pdir)
            active_bones.append((bone, rot, trans, w_pdir))
    if not active_bones:
        return out, False

    perim_off = (u_axes[1:-1, None, :] * ca + v_axes[1:-1, None, :] * sa) * r_samp[:, :, None]

    dirty_bones = list(active_bones)
    for _pass in range(max_passes):
        if not dirty_bones:
            break
        samples = np.concatenate([out[1:-1, None, :], out[1:-1, None, :] + perim_off], axis=1)
        push = np.zeros((n_rings, 3), dtype=float)
        hit_count = np.zeros(n_rings, dtype=np.int32)
        max_single = np.zeros(n_rings, dtype=float)
        next_dirty = []
        for bone, rot, trans, w_pdir in dirty_bones:
            loc_c = (out[1:-1] - trans) @ rot
            pad_r = ring_r[1:-1, None] + margin + 0.008
            near_rings = np.nonzero(
                np.all((loc_c >= bone.bmin - pad_r) & (loc_c <= bone.bmax + pad_r), axis=1)
            )[0]
            if len(near_rings) == 0:
                continue
            flat = samples[near_rings].reshape(-1, 3)
            local = (flat - trans) @ rot
            signed, norms = bone.sample_sdf(local)
            depth = margin - signed
            hit = depth > 0.0
            if not np.any(hit):
                continue
            next_dirty.append((bone, rot, trans, w_pdir))
            n_near = len(near_rings)
            depth_grid = np.where(hit, depth, 0.0).reshape(n_near, n_samp)
            wnorms = (norms @ rot.T).reshape(n_near, n_samp, 3)
            for idx_r, k in enumerate(near_rings):
                dk = depth_grid[idx_r]
                dm = float(dk.max())
                if dm <= 0.0:
                    continue
                w_vec = (wnorms[idx_r] * (dk * dk)[:, None]).sum(axis=0)
                wn = float(np.linalg.norm(w_vec))
                dir_u = (w_vec / wn) if wn >= 1e-9 else (w_pdir if w_pdir is not None else np.array([1.0, 0.0, 0.0]))
                if w_pdir is not None:
                    align = float(np.dot(dir_u, w_pdir))
                    if align < 0.25:
                        blend = float(np.clip((0.25 - align) / 1.25, 0.0, 1.0))
                        dir_u = _unit((1.0 - blend) * dir_u + (blend + 0.5) * w_pdir)
                proj = np.maximum(0.45, wnorms[idx_r] @ dir_u)
                step = min(float(np.max(dk / proj)), 0.025)
                push[k + 1] += dir_u * step
                hit_count[k + 1] += 1
                if step > max_single[k + 1]:
                    max_single[k + 1] = step
        for k in range(1, n_rings - 1):
            if hit_count[k] >= 2:
                pn = float(np.linalg.norm(push[k]))
                if pn > 1e-6 and pn < max_single[k] * 1.15:
                    push[k] *= (max_single[k] * 1.15) / pn
        dirty_bones = next_dirty
        if float(np.max(np.linalg.norm(push, axis=1))) < 2e-4:
            break
        moved_any = True
        smooth = push.copy()
        for k in range(1, n_rings - 1):
            smooth[k] = 0.2 * push[k - 1] + 0.6 * push[k] + 0.2 * push[k + 1]
        out += smooth * pin[:, None]
    return out, moved_any


def _squeeze_radii_in_pose(centres, u_axes, v_axes, r_rest, u_grid, bones, matrices, rest_volume, tris):
    """AN-2M 'it değil, ez': clamp per-direction radii against bones & inner bend curvature,
    smooth the squeeze ratio across rings/directions, and redistribute volume to free directions (scale <= 1.6).
    """
    n_rings = len(centres)
    dirs = u_axes[:, None, :] * _CLEAR_CA_16 + v_axes[:, None, :] * _CLEAR_SA_16  # (R, 16, 3)
    r_lim = r_rest.copy()
    min_r = 0.002

    # (a) Curvature limit on the inner side of bends: r <= 0.75 / curvature_proj.
    t_seg = np.diff(centres, axis=0)
    seg_len = np.linalg.norm(t_seg, axis=1)
    t_unit = t_seg / np.maximum(1e-9, seg_len[:, None])
    for k in range(1, n_rings - 1):
        ds = 0.5 * (seg_len[k - 1] + seg_len[k])
        if ds < 1e-6:
            continue
        kappa_vec = (t_unit[k] - t_unit[k - 1]) / ds
        proj = dirs[k] @ kappa_vec
        inner = proj > 1e-4
        if np.any(inner):
            r_curv = np.where(inner, 0.70 / np.maximum(proj, 1e-4), r_lim[k])
            r_lim[k] = np.minimum(r_lim[k], np.maximum(min_r, r_curv))

    # (b) Per-direction bone clearance limit via fast 3D bone SDF grids (rings 1..R-2).
    if bones:
        active_bones = []
        rmax = float(r_lim[1:-1].max()) + 0.015
        c_int = centres[1:-1]
        for bone in bones:
            m = matrices[bone.joint]
            rot, trans = m[:, :3], m[:, 3]
            loc_c = (c_int - trans) @ rot
            if np.any(np.all((loc_c >= bone.bmin - rmax) & (loc_c <= bone.bmax + rmax), axis=1)):
                active_bones.append((bone, rot, trans))

        if active_bones:
            bone_margin = 0.0018
            for _ in range(4):
                pts_int = centres[1:-1, None, :] + dirs[1:-1] * r_lim[1:-1, :, None]
                flat = pts_int.reshape(-1, 3)
                worst_depth = np.zeros(len(flat), dtype=float)
                for bone, rot, trans in active_bones:
                    local = (flat - trans) @ rot
                    sgn, _ = bone.sample_sdf(local)
                    d = bone_margin - sgn
                    worst_depth = np.maximum(worst_depth, d)
                if float(worst_depth.max()) <= 2e-4:
                    break
                r_lim[1:-1] = np.maximum(min_r, r_lim[1:-1] - worst_depth.reshape(n_rings - 2, N_SIDES))

    # Smooth squeeze ratio across adjacent rings and directions (never exceeding r_lim).
    ratio = r_lim / np.maximum(1e-6, r_rest)
    ratio_sm = ratio.copy()
    for _ in range(2):
        nxt = ratio_sm.copy()
        for k in range(1, n_rings - 1):
            avg = (
                0.5 * ratio_sm[k]
                + 0.125 * ratio_sm[k - 1]
                + 0.125 * ratio_sm[k + 1]
                + 0.125 * np.roll(ratio_sm[k], 1)
                + 0.125 * np.roll(ratio_sm[k], -1)
            )
            nxt[k] = np.minimum(ratio[k], avg)
        ratio_sm = nxt
    r_sq = np.maximum(min_r, r_rest * ratio_sm)
    r_sq[0] = r_rest[0]
    r_sq[-1] = r_rest[-1]

    # Redistribute volume to un-clamped (free) directions with scale capped at 1.6.
    free_w = np.clip((ratio_sm - 0.80) / 0.20, 0.0, 1.0)
    window = (np.sin(np.pi * u_grid) ** 0.35)[:, None]
    eff_w = free_w * window
    eff_w[0, :] = 0.0
    eff_w[-1, :] = 0.0

    unit_sc = np.ones(n_rings, dtype=float)
    vol0 = abs(_signed_volume(_build_points(centres, u_axes, v_axes, r_sq, unit_sc), tris))
    if vol0 < 1e-12 or float(eff_w.max()) < 1e-4:
        return r_sq, vol0

    # Solve scalar s in [0.5, 1.6] for r_eff = r_sq * (1 + (s - 1) * eff_w).
    s = float(np.clip(np.sqrt(rest_volume / max(vol0, 1e-12)), 0.5, 1.6))
    for _ in range(4):
        r_try = r_sq * (1.0 + (s - 1.0) * eff_w)
        vol = abs(_signed_volume(_build_points(centres, u_axes, v_axes, r_try, unit_sc), tris))
        err = rest_volume - vol
        if abs(err) <= 0.002 * rest_volume:
            r_sq = r_try
            vol0 = vol
            break
        ds = 0.01
        r_try2 = r_sq * (1.0 + (s + ds - 1.0) * eff_w)
        vol2 = abs(_signed_volume(_build_points(centres, u_axes, v_axes, r_try2, unit_sc), tris))
        dvol = (vol2 - vol) / ds
        if abs(dvol) < 1e-12:
            r_sq = r_try
            vol0 = vol
            break
        s = float(np.clip(s + err / dvol, 0.5, 1.6))
    else:
        r_sq = r_sq * (1.0 + (s - 1.0) * eff_w)
        vol0 = abs(_signed_volume(_build_points(centres, u_axes, v_axes, r_sq, unit_sc), tris))

    # One quick bone-clamp pass after volume boost so boosted directions never enter bone.
    if bones and s > 1.01 and active_bones:
        pts_int = centres[1:-1, None, :] + dirs[1:-1] * r_sq[1:-1, :, None]
        flat = pts_int.reshape(-1, 3)
        worst_depth = np.zeros(len(flat), dtype=float)
        for bone, rot, trans in active_bones:
            local = (flat - trans) @ rot
            sgn, _ = bone.sample_sdf(local)
            worst_depth = np.maximum(worst_depth, 0.0018 - sgn)
        if float(worst_depth.max()) > 2e-4:
            r_sq[1:-1] = np.maximum(min_r, r_sq[1:-1] - worst_depth.reshape(n_rings - 2, N_SIDES))
            vol0 = abs(_signed_volume(_build_points(centres, u_axes, v_axes, r_sq, unit_sc), tris))
    return r_sq, vol0


def rest_state(muscle_bound, side, use_inflated=True):
    """Build rest rings, fitted end caps, closed mesh points, triangles, and volume."""
    sd = muscle_bound["sides"][side]
    orig_pts = np.asarray(sd["origin"]["points"], float)
    ins_pts = np.asarray(sd["insertion"]["points"], float)
    orig_c = orig_pts.mean(axis=0)
    ins_c = ins_pts.mean(axis=0)
    vias = [np.asarray(v["point"], float) for v in sd["via"]]
    controls = [orig_c, *vias, ins_c]

    centres, tangents, length = _eval_curve(controls, N_RINGS)
    u_grid = np.asarray(sd["u"], float)
    width_axis = np.asarray(sd["width_axis"], float)
    eye3 = np.eye(3, dtype=float)
    rights, ups = _width_axis_frame(tangents, u_grid, width_axis, eye3, eye3)
    rx = np.asarray(sd["rx"], float).copy()
    ry = np.asarray(sd["ry"], float).copy()
    twist = np.asarray(sd["twist"], float)
    u_axes, v_axes = _ring_axes(rights, ups, twist)

    # Fit end cross-sections to the bound region points' own plane and shape.
    o_u, o_v, o_rx, o_ry = _fit_end_plane_and_ring(
        orig_pts, orig_c, tangents[0], u_axes[0], rx[0], ry[0]
    )
    i_u, i_v, i_rx, i_ry = _fit_end_plane_and_ring(
        ins_pts, ins_c, tangents[-1], u_axes[-1], rx[-1], ry[-1]
    )
    for k in range(N_RINGS):
        w_o = max(0.0, 1.0 - u_grid[k] / 0.2) ** 2
        w_i = max(0.0, 1.0 - (1.0 - u_grid[k]) / 0.2) ** 2
        rx[k] = rx[k] + (o_rx - rx[0]) * w_o + (i_rx - rx[-1]) * w_i
        ry[k] = ry[k] + (o_ry - ry[0]) * w_o + (i_ry - ry[-1]) * w_i
    rx[0], ry[0] = o_rx, o_ry
    rx[-1], ry[-1] = i_rx, i_ry
    u_axes[0], v_axes[0] = o_u, o_v
    u_axes[-1], v_axes[-1] = i_u, i_v

    if use_inflated and "r_rest" in sd:
        r_grid = np.asarray(sd["r_rest"], dtype=float).copy()
    else:
        r_grid = _ellipse_polar_radii(rx, ry, N_SIDES)

    unit_scale = np.ones(N_RINGS, dtype=float)
    bones = sd.get("clearance_bones", ())
    pref_dirs = _compute_bone_pref_dirs(centres, bones)
    if bones:
        max_j = max(b.joint for b in bones) + 1
        id_mats = np.repeat(np.c_[np.eye(3), np.zeros(3)][None, :, :], max_j, axis=0)
        centres, moved = _push_rings_clear_of_bones(
            centres, u_axes, v_axes, _ellipse_polar_radii(rx, ry, N_SIDES), unit_scale,
            bones, id_mats, pref_dirs=pref_dirs, margin=0.002, max_passes=6, core_max_r=0.010,
        )
        if moved:
            length = _curve_length(centres)
    points = _build_points(centres, u_axes, v_axes, r_grid, unit_scale)
    tris = _ensure_outward_tris(points, _REST_TRIS)
    volume = _signed_volume(points, tris)
    return dict(
        centres=centres,
        tangents=tangents,
        rights=rights,
        ups=ups,
        u_axes=u_axes,
        v_axes=v_axes,
        width_axis=width_axis,
        origin_u=o_u.copy(),
        origin_v=o_v.copy(),
        insertion_u=i_u.copy(),
        insertion_v=i_v.copy(),
        pref_dirs=pref_dirs,
        length=length,
        u=u_grid,
        rx=rx,
        ry=ry,
        r=r_grid,
        twist=twist,
        scale=unit_scale,
        points=points,
        triangles=tris,
        volume=volume,
        origin_points=orig_pts,
        insertion_points=ins_pts,
    )


def pose_state(muscle_bound, side, rest, matrices):
    """Stateless evaluation: result depends ONLY on `matrices` for this frame."""
    sd = muscle_bound["sides"][side]
    controls, orig_pts, ins_pts = _posed_controls(sd, matrices)
    centres, tangents, length = _eval_curve(controls, N_RINGS)

    r_orig = matrices[sd["origin"]["joint"]][:, :3]
    r_ins = matrices[sd["insertion"]["joint"]][:, :3]
    rights, ups = _width_axis_frame(tangents, rest["u"], rest["width_axis"], r_orig, r_ins)
    u_axes, v_axes = _ring_axes(rights, ups, rest["twist"])
    u_axes[0], v_axes[0] = r_orig @ rest["origin_u"], r_orig @ rest["origin_v"]
    u_axes[-1], v_axes[-1] = r_ins @ rest["insertion_u"], r_ins @ rest["insertion_v"]

    # AN-2M: (1) Thin-core centreline push (core <= 10 mm) so path never launches away from bone.
    r_grid = rest["r"]
    unit_sc = np.ones(N_RINGS, dtype=float)
    bones = sd.get("clearance_bones", ())
    pref_dirs = rest.get("pref_dirs")
    centres, moved = _push_rings_clear_of_bones(
        centres, u_axes, v_axes, r_grid, unit_sc,
        bones, matrices, pref_dirs=pref_dirs, margin=0.002, max_passes=6, core_max_r=0.010,
    )
    if moved:
        length = _curve_length(centres)

    # (2) Per-direction radial squeeze against bones & bend curvature + volume redistribution (scale <= 1.6).
    r_posed, vol = _squeeze_radii_in_pose(
        centres, u_axes, v_axes, r_grid, rest["u"], bones, matrices, rest["volume"], rest["triangles"]
    )
    points = _build_points(centres, u_axes, v_axes, r_posed, unit_sc)
    return dict(
        centres=centres,
        tangents=tangents,
        rights=rights,
        ups=ups,
        u_axes=u_axes,
        v_axes=v_axes,
        r=r_posed,
        scale=unit_sc,
        length=length,
        points=points,
        triangles=rest["triangles"],
        volume=vol,
        origin_points=orig_pts,
        insertion_points=ins_pts,
    )


def _split_belly_tendon_triangles(triangles, tendon, n_rings=N_RINGS, n_sides=N_SIDES):
    """Partition the closed muscle+tendon mesh into seamless belly and tendon triangle sets.

    The belly ends at the tendon rings k0 and k1; tendons continue from there to the bones
    with identical shared ring vertices (zero step, zero overlap, union == full closed mesh).
    """
    t0, t1 = float(tendon[0]), float(tendon[1])
    k0 = max(1, min(n_rings - 3, int(round(t0 * (n_rings - 1)))))
    k1 = min(n_rings - 2, max(k0 + 1, int(round((1.0 - t1) * (n_rings - 1)))))
    quad_tris_per_band = 2 * n_sides
    side_count = (n_rings - 1) * quad_tris_per_band
    b_start = k0 * quad_tris_per_band
    b_end = k1 * quad_tris_per_band
    belly_tris = triangles[b_start:b_end]
    tendon_tris = np.vstack([
        triangles[:b_start],
        triangles[b_end:side_count],
        triangles[side_count:],
    ])
    return belly_tris, tendon_tris


def _fascia_and_fiber_radii(rx, ry, u_grid, tendon, fascia_offset_m=0.0025):
    """Python-authored fascia envelope radii and per-ring fiber placement/radius."""
    t0, t1 = float(tendon[0]), 1.0 - float(tendon[1])
    f_rx = rx + fascia_offset_m
    f_ry = ry + fascia_offset_m
    inside = (u_grid >= t0) & (u_grid <= t1)
    fiber_offset = np.where(inside, 1.015, 0.0)
    fiber_r = np.where(inside, 0.0012, 0.0001)
    return f_rx, f_ry, fiber_offset, fiber_r


def package_muscles(rig, bound_muscles, clips=None):
    """Pack exact tested muscle/tendon/fascia/fiber meshes and stateless per-frame rings."""
    def packed(arr, dtype):
        return base64.b64encode(np.asarray(arr, dtype).tobytes()).decode()

    if clips is None:
        import body_viewer as bv
        solved = bv.clips(rig)
        clips = {
            name: [bv.matrices(rig, f) for f in clip["frames"]]
            for name, clip in solved.items()
        }

    out = []
    for m in bound_muscles:
        entry = dict(
            id=m["id"],
            name=m["name"],
            tendon=m["tendon"],
            source=m["source"],
            status=m["status"],
            rings=N_RINGS,
            sides_count=N_SIDES,
            sides={},
        )
        for side in ("left", "right"):
            if side not in m["sides"]:
                continue
            rest = rest_state(m, side)
            belly_tris, tendon_tris = _split_belly_tendon_triangles(
                rest["triangles"], m["tendon"], N_RINGS, N_SIDES
            )
            f_rx, f_ry, fib_off, fib_r = _fascia_and_fiber_radii(
                rest["rx"], rest["ry"], rest["u"], m["tendon"]
            )
            fascia_r = rest["r"] + 0.0025

            def pack_rings(state):
                buf = np.concatenate([
                    state["centres"],
                    state["u_axes"],
                    state["v_axes"],
                    state["scale"][:, None],
                ], axis=1)
                return packed(buf, "<f4")

            clip_rings = {}
            clip_r_scale = {}
            r_rest_safe = np.maximum(1e-6, rest["r"])
            for cname, frame_mats in clips.items():
                frames_buf = []
                frames_rs = []
                for mat in frame_mats:
                    st = pose_state(m, side, rest, mat)
                    frames_buf.append(np.concatenate([
                        st["centres"],
                        st["u_axes"],
                        st["v_axes"],
                        st["scale"][:, None],
                    ], axis=1))
                    # Quantize per-direction squeeze/boost ratio [0..2.0] into uint8 (16 B/ring).
                    q = np.clip(np.round((st["r"] / r_rest_safe) * 127.5), 0, 255).astype(np.uint8)
                    frames_rs.append(q)
                clip_rings[cname] = packed(np.stack(frames_buf, axis=0), "<f4")
                clip_r_scale[cname] = packed(np.stack(frames_rs, axis=0), "<u1")

            entry["sides"][side] = dict(
                r=packed(rest["r"], "<f4"),
                fascia_r=packed(fascia_r, "<f4"),
                rx=packed(rest["rx"], "<f4"),
                ry=packed(rest["ry"], "<f4"),
                fascia_rx=packed(f_rx, "<f4"),
                fascia_ry=packed(f_ry, "<f4"),
                fiber_offset=packed(fib_off, "<f4"),
                fiber_r=packed(fib_r, "<f4"),
                u=packed(rest["u"], "<f4"),
                rest=pack_rings(rest),
                clips=clip_rings,
                clip_r_scale=clip_r_scale,
                triangles=packed(rest["triangles"], "<u2"),
                muscle_triangles=packed(belly_tris, "<u2"),
                tendon_triangles=packed(tendon_tris, "<u2"),
                volume_mm3=round(rest["volume"] * 1e9, 1),
                length_mm=round(rest["length"] * 1000.0, 2),
                origin_bone=m["sides"][side]["origin"]["bone"],
                insertion_bone=m["sides"][side]["insertion"]["bone"],
                origin_count=len(m["sides"][side]["origin"]["vertices"]),
                insertion_count=len(m["sides"][side]["insertion"]["vertices"]),
                via_count=len(m["sides"][side]["via"]),
            )
        out.append(entry)
    return out


# KAS-1: offline structural plates, separate from pre-approval legacy skin rings.
class MuscleStructure:
    """Multi-head, capacity-constrained plate packing around authored bony landmarks.
    The skin is never a clipping surface. All fields are evaluated in posed metres.
    """
    def __init__(self, rig, profile, muscle_detail=None):
        self.rig=rig
        self.roles=profile["roles"]
        raw=profile["muscle_structure"]
        self.detail=raw.get("muscle_detail","groups") if muscle_detail is None else muscle_detail
        if self.detail not in ("groups","full"):raise ValueError("Unknown muscle_detail")
        self.spec=dict(raw)
        if self.detail=="groups":
            muscles=[]
            for g in raw["groups"]:
                members=[m for m in raw["muscles"] if m["group"]==g["id"]]
                if not members:raise ValueError("Empty muscle group "+g["id"])
                # Never author the same volume twice.
                muscles.append({**g,"target_cm3":sum(m["target_cm3"] for m in members),
                                "members":tuple(m["id"] for m in members)})
            self.spec["muscles"]=muscles
            self.spec["neighbors"]=raw["group_neighbors"]
        self._filler_fields={}
        self.bones=anatomy_mesh.build_structure_bones(rig,profile)
        bs={x["id"]:x for x in profile["bones"]+self.spec["axial_bones"]}
        self.bmap={(b["id"],b["side"]):b for b in self.bones}
        self.surfaces={}
        for b in self.bones:
            spec=bs[b["id"]]
            org=rig.rest[rig.names[b["joint"]]]
            self.surfaces[b["id"],b["side"]]=BoneSurface(b,spec,org)
        self._left_rest=None
        self.eye=np.repeat(np.c_[np.eye(3),np.zeros(3)][None],len(rig.names),axis=0)

    def head_paths(self,side,mats):
        result=[]
        for muscle in self.spec["muscles"]:
            total=sum(h["reference_cm3"] for h in muscle["heads"])
            for h in muscle["heads"]:
                def point(link,attach=False):
                    name,*local=link
                    bone=self.bmap.get((name,side),self.bmap.get((name,"mid")))
                    j=bone["joint"]
                    v=self.rig.rest[self.rig.names[j]]+_to_metres(local,side)
                    if attach:
                        surf=self.surfaces.get((name,side),self.surfaces.get((name,"mid")))
                        _,_,foot=surf.signed_query(v[None,:],k_tris=12,margin=.25)
                        v=foot[0]
                    return mats[j,:,:3]@v+mats[j,:,3],j
                def links(kind):
                    areas=[h[kind]]+h.get(kind+"_areas",[])
                    return [[area["bone"],*xyz] for area in areas for xyz in area["line"]]
                org,ins=links("origin"),links("insertion")
                aa=np.array([point(link,True)[0] for link in org])
                bb=np.array([point(link,True)[0] for link in ins])
                a=aa.mean(0);b=bb.mean(0)
                guides=h.get("via",[])
                if guides:
                    vals=[point([guide["bone"],*guide["point"]]) for guide in guides]
                    c=np.mean([v[0] for v in vals],axis=0);j=vals[0][1]
                else:
                    c=(a+b)*.5
                    j=self.bmap.get((org[0][0],side),self.bmap.get((org[0][0],"mid")))["joint"]
                long=_unit(b-a)
                if "width_axis" in h:axis=mats[j,:,:3]@(np.asarray(h["width_axis"])*[_side_sign(side),1,1])
                else:
                    axis=aa[-1]-aa[0]+bb[-1]-bb[0]
                    if np.linalg.norm(axis-long*(axis@long))<1e-8:axis=np.eye(3)[np.argmin(abs(long))]
                wide=_unit(axis-long*(axis@long));thin=_unit(np.cross(long,wide))
                target=muscle["target_cm3"]*1e-6*h["reference_cm3"]/total
                area=target/(2.0*np.linalg.norm(b-a))
                width=np.sqrt(area*h.get("width_thickness",2.0))
                result.append(dict(id=muscle["id"],head=h["id"],spec=h,org_links=org,ins_links=ins,
                                   filler=muscle.get("filler",False),rigid_role=muscle.get("rigid_role"),
                                   origins=aa,insertions=bb,a=a,b=b,c=c,
                                   long=long,wide=wide,thin=thin,width=width,
                                   thick=area/width,target=target,depth=h.get("depth",muscle["depth"])))
        return result

    def solve(self,side="left",matrices=None,step=.005):
        """Build one posed side. One owner per continuous field point (or void);
        clipping is against posed bones and competing head scores, never skin."""
        from scipy.ndimage import map_coordinates, gaussian_filter, distance_transform_edt, label
        if side=="right" and (matrices is None or np.array_equal(matrices,self.eye)):
            # Bilateral authoring uses a single rest source and reflected winding.
            # Re-solving thresholds on two floating-point sampling origins caused
            # asymmetric slivers despite symmetric anatomical landmark data.
            left=self.solve("left",None,step)
            flip=np.array([-1.,1.,1.])
            def mirrored(b):
                return {**b,"points":b["points"]*flip,"triangles":b["triangles"][:,::-1].copy()}
            return [{**mirrored(h),"side":"right","start":h["start"]*flip,"end":h["end"]*flip,
                     "attachments":[mirrored(a) for a in h["attachments"]],
                     "contacts":{j:p*flip for j,p in h["contacts"].items()},
                     "origin_line":h["origin_line"]*flip,"insertion_line":h["insertion_line"]*flip} for h in left]
        if side=="left" and matrices is None and self._left_rest is not None and self._left_rest[0]==step:
            return self._left_rest[1]
        mat=self.eye if matrices is None else matrices
        posed=matrices is not None and not np.array_equal(mat,self.eye)
        fixed={}
        if posed and any(m.get("filler",False) for m in self.spec["muscles"]):
            rest=self.solve(side,None,step)
            for item in rest:
                if item.get("filler",False):
                    spec=next(m for m in self.spec["muscles"] if m["id"]==item["id"])
                    role=self.rig.names.index(self.roles.get(spec["rigid_role"],spec["rigid_role"]).format(side=side))
                    rot,trans=mat[role,:,:3],mat[role,:,3]
                    fixed[item["id"]]=(item,rot,trans)
        heads=self.head_paths(side,mat)
        ap=np.vstack([np.vstack([h["origins"],h["insertions"],h["c"]]) for h in heads]+
                     [item["points"]@rot.T+tr for item,rot,tr in fixed.values()])
        lo=np.floor((ap.min(0)-[.36,.30,.36])/step)*step
        hi=np.ceil((ap.max(0)+[.36,.30,.36])/step)*step
        # Midline cannot migrate into contralateral tissue; symmetric lattice.
        pelvis=self.rig.names.index("pelvis")
        if np.allclose(mat[pelvis,0,:3],[1,0,0],atol=1e-5):
            if side=="left":lo[0]=np.floor((mat[pelvis,0,3]-.015)/step)*step
            else:hi[0]=np.ceil((mat[pelvis,0,3]+.015)/step)*step
        axes=[np.arange(a,b+step*.1,step,dtype=np.float32) for a,b in zip(lo,hi)]
        grid=np.ix_(*axes); shape=tuple(map(len,axes))
        def dot(x,y):return x[0]*y[0]+x[1]*y[1]+x[2]*y[2]
        clearance=np.full(shape,.1,np.float32)
        for (name,bs),bone in self.surfaces.items():
            r,t=mat[bone.joint,:,:3],mat[bone.joint,:,3]
            corners=np.array(np.meshgrid(*zip(bone.bmin,bone.bmax))).reshape(3,-1).T@r.T+t
            sl=tuple(slice(np.searchsorted(ax,corners[:,i].min()-.012),
                           np.searchsorted(ax,corners[:,i].max()+.012))
                     for i,ax in enumerate(axes))
            if any(x.stop<=x.start for x in sl):continue
            xyz=np.stack(np.meshgrid(*(ax[k] for ax,k in zip(axes,sl)),indexing="ij"),axis=-1)
            xyz=(xyz-t)@r
            d=map_coordinates(bone.sdf,((xyz-bone.sdf_origin)/bone.sdf_step).transpose(3,0,1,2),
                              order=1,mode="constant",cval=.1,prefilter=False)
            clearance[sl]=np.minimum(clearance[sl],d)
        # Projected pelvic sagittal plane; not the old body surface.
        signed=_side_sign(side)*(dot(grid,mat[pelvis,:,:3][:,0])-mat[pelvis,:,3]@mat[pelvis,:,:3][:,0])
        clearance=np.minimum(clearance-(.0065 if self.detail=="groups" else .0045),signed-.001).astype(np.float32)
        costs=[]; slices=[];fixed_grid=np.full(shape,10.,np.float32)
        for h in heads:
            if h["id"] in fixed:
                item,rot,tr=fixed[h["id"]]
                p=item["points"]@rot.T+tr
                sl=tuple(slice(np.searchsorted(ax,p[:,i].min()-.025),
                               np.searchsorted(ax,p[:,i].max()+.025)) for i,ax in enumerate(axes))
                xyz=np.stack(np.meshgrid(*(ax[k] for ax,k in zip(axes,sl)),indexing="ij"),axis=-1)
                rest=(xyz-tr)@rot
                if side=="right":rest[...,0]*=-1
                field,origin,ds=self._filler_fields[h["id"]]
                cost=map_coordinates(field,((rest-origin)/ds).transpose(3,0,1,2),
                                     order=1,mode="constant",cval=10.,prefilter=False)
                fixed_grid[sl]=np.minimum(fixed_grid[sl],cost)
                slices.append(sl);costs.append(cost.astype(np.float32));continue
            a,b,c=h["a"],h["b"],h["c"];spec=h["spec"]
            L=np.linalg.norm(b-a);long,wide,thin=h["long"],h["wide"],h["thin"]
            disp=c-(a+b)*.5;disp-=long*(long@disp)
            # End width is anatomical line extent, not an arbitrary circular cap.
            wa=max(.008,float(np.max(np.abs((h["origins"]-a)@wide))))
            wb=max(.008,float(np.max(np.abs((h["insertions"]-b)@wide))))
            wide_max=max(h["width"]*1.35,wa,wb)
            pad=2.7*(np.abs(wide)*wide_max+np.abs(thin)*h["thick"])+.070
            controls=np.vstack([h["origins"],h["insertions"],c])
            sl=tuple(slice(np.searchsorted(ax,controls[:,i].min()-pad[i]),
                           np.searchsorted(ax,controls[:,i].max()+pad[i])) for i,ax in enumerate(axes))
            local=np.ix_(*(ax[k]-np.float32(ai) for ax,k,ai in zip(axes,sl,a)))
            axial=dot(local,long);lat=dot(local,wide)
            # Interpolate the *ordered* skeletal origin/insertion strips at the
            # same fractional lateral position across the belly. Axial and
            # normal offsets of the actual line enter the ruled sheet.
            def line_offsets(points,centre,v,radius):
                d=points-centre
                w=d@wide;ix=np.argsort(w)
                w=w[ix];dd=d[ix]
                k=np.r_[True,np.diff(w)>1e-6]
                if k.sum()<2:return np.zeros_like(v),np.zeros_like(v)
                at=np.clip(v,-1,1)*radius
                return np.interp(at,w[k],dd[k]@long).astype(np.float32),np.interp(at,w[k],dd[k]@thin).astype(np.float32)
            u0=np.clip(axial/L,0,1)
            g=4*u0*(1-u0)
            width0=(1-u0)*wa+u0*wb+g*h["width"]*spec.get("width_scale",.78)
            v0=(lat-g*(disp@wide))/np.maximum(width0,.008)
            oa,ta=line_offsets(h["origins"],a,v0,wa)
            ob,tb=line_offsets(h["insertions"],b,v0,wb)
            u=(axial-oa)/np.maximum(.06,L+ob-oa)
            w=np.clip(u,0,1);g=4*w*(1-w)
            profile=np.interp(w,[0,.25,.5,.75,1],spec.get("width_profile",[.6,1.,1.,.85,.3])).astype(np.float32)
            radius=(1-w)*wa+w*wb+g*h["width"]*spec.get("width_scale",.83)*profile
            vv=(lat-g*(disp@wide))/np.maximum(radius,.008)
            thick=np.interp(w,*np.asarray(spec["thickness"]).T).astype(np.float32)*h["thick"]
            cross=np.interp(np.clip(abs(vv),0,1),[0,.25,.5,.75,1],spec.get("edge_thickness",[1.,.98,.86,.54,spec.get("edge",.16)])).astype(np.float32)
            normal=dot(local,thin)-g*(disp@thin)-(1-w)*ta-w*tb
            # Rounded lamina: flat central thickness, taper by BOTH coordinates.
            cost=.5*np.log(np.maximum(vv**4+(normal/np.maximum(thick*cross,.0025))**2,1e-7))
            cap=np.maximum(-u,u-1)*13-.04
            cost=np.maximum(cost,cap)
            # Optional anatomy planes are DATA, not muscle-name branches.
            for plane in spec.get("planes",()):
                r0,r1=plane["roles"]
                j=self.rig.names.index(self.roles[r0].format(side=side))
                k=self.rig.names.index(self.roles[r1].format(side=side))
                f0=mat[j,:,:3]@self.rig.rest[self.rig.names[j]]+mat[j,:,3]
                f1=mat[k,:,:3]@self.rig.rest[self.rig.names[k]]+mat[k,:,3]
                d=_unit(f1-f0);axis=np.asarray(plane["axis"],float)
                if plane["mirror"]:axis*=np.array([_side_sign(side),1,1])
                normal=mat[j,:,:3]@axis;normal=_unit(normal-d*(normal@d))
                xyz=np.ix_(*(ax[k]-(np.float32(fi) if plane["grid_float"] else fi) for ax,k,fi in zip(axes,sl,f0)))
                cost=np.maximum(cost,(plane["sense"]*dot(xyz,normal)+plane["offset_m"])/plane["scale_m"])
            # Smooth scores, not extracted disconnected triangles, so shared
            # boundaries do not acquire a grid-derived saw-tooth.
            cost=gaussian_filter(np.minimum(cost,20).astype(np.float32),.92 if self.detail=="groups" else .65)
            slices.append(sl);costs.append(cost)
        # Rigid filler precomputed on rest skeleton cannot be displaced by
        # competing posed muscles. It is the same solver rest field, transformed
        # with exactly one bone; no muscle contraction or skin fitting.
        for i,(h,k) in enumerate(zip(heads,slices)):
            if h["id"] in fixed:
                costs[i]=np.where(costs[i]<0,-40.+costs[i],40.+costs[i]).astype(np.float32)
            elif fixed:
                costs[i]=np.maximum(costs[i],np.where(fixed_grid[k]<0,30.,-50.)).astype(np.float32)
        # Coarse quadrature solves the inverse volume problem. Jacobi thresholds
        # are quantiles of each head's score advantage over the best competitor.
        # The final reported volume is from the closed fine mesh, not voxel count.
        step2=2*step;small=clearance[::2,::2,::2]>0; sr=[]
        co=np.full((len(heads),)+small.shape,50.,np.float32)
        for i,(sl,cost) in enumerate(zip(slices,costs)):
            dest=tuple(slice((k.start+1)//2,(k.stop+1)//2) for k in sl)
            src=tuple(slice(k.start%2,None,2) for k in sl)
            co[(i,)+dest]=cost[src];sr.append(dest)
        # Deep head support can approach bones but cannot become the free
        # outside silhouette. The enclosing superficial layer is determined
        # from the other authored sheets, not the old skin.
        outer=np.min(co[[i for i,h in enumerate(heads) if h["depth"]<2]],axis=0)
        core_distance=distance_transform_edt(outer<.35,sampling=step2)
        deep_penalty=np.maximum(0.,.012-core_distance).astype(np.float32)*47.
        for i,h in enumerate(heads):
            if h["depth"]==2:co[i]+=deep_penalty
        # Filler is not allowed to define the external lateral/rear contour.
        # Derive a covered space from authored superficial fields in the same
        # anatomical coordinate lattice; inward medial opening stays allowed.
        cover=None
        if any(h["filler"] for h in heads) and not fixed:
            exterior=np.min(co[[i for i,h in enumerate(heads) if not h["filler"]]],axis=0)<.18
            if side=="left":
                lateral=np.maximum.accumulate(exterior[::-1],axis=0)[::-1]
                lateral=np.concatenate([lateral[2:],np.zeros_like(lateral[:2])],axis=0)
            else:
                lateral=np.maximum.accumulate(exterior,axis=0)
                lateral=np.concatenate([np.zeros_like(lateral[:2]),lateral[:-2]],axis=0)
            rear=np.maximum.accumulate(exterior,axis=2)
            rear=np.concatenate([np.zeros_like(rear[:,:,:2]),rear[:,:,:-2]],axis=2)
            cover=lateral&rear
            for i,h in enumerate(heads):
                if h["filler"]:co[i][~cover]=30.
        bias=np.zeros(len(heads),np.float32)
        n=co.shape[0]
        targets=np.asarray([max(1,round(h["target"]*1.01/step2**3)) for h in heads],int)
        for iteration in range(28):
            best=np.zeros(small.shape,np.float32);runner=best.copy()
            owner=np.full(small.shape,-1,np.int8)
            for i in range(n):
                d=co[i]-bias[i];win=d<best
                runner=np.where(win,best,np.minimum(runner,d));best=np.minimum(best,d);owner[win]=i
            count=np.bincount((owner[small]+1).ravel(),minlength=n+1)[1:]
            if np.max(np.abs(count/targets-1))<.018:break
            new=bias.copy()
            for i,k in enumerate(sr):
                if heads[i]["id"] in fixed:continue
                valid=small[k]&(co[(i,)+k]<20)
                margin=(co[(i,)+k]-np.where(owner[k]==i,runner[k],best[k]))[valid]
                nth=min(len(margin)-1,targets[i]-1)
                if nth<0:raise ValueError("Empty field for "+heads[i]["id"])
                new[i]=np.partition(margin,nth)[nth]
            bias+=.75*(new-bias)
        del co
        # Refine the core mask on the common grid, using the same support
        # definition and a trilinear transfer of its signed coarse distance.
        # Costs greater than 20 can never win even after volume balancing.
        from scipy.ndimage import zoom
        deep_fine=zoom(deep_penalty,2,order=1,prefilter=False,grid_mode=False)
        deep_fine=deep_fine[tuple(slice(0,n) for n in shape)]
        for i,(h,k) in enumerate(zip(heads,slices)):
            if h["depth"]==2:costs[i]+=deep_fine[k]
        if cover is not None:
            fine=zoom(cover.astype(np.float32),2,order=1,prefilter=False,grid_mode=False)
            fine=fine[tuple(slice(0,n) for n in shape)]>.5
            for i,(h,k) in enumerate(zip(heads,slices)):
                if h["filler"]:costs[i]=np.where(fine[k],costs[i],30.).astype(np.float32)
        best=np.zeros(shape,np.float32);runner=best.copy();owner=np.full(shape,-1,np.int8)
        second=owner.copy()
        for i,(k,cost) in enumerate(zip(slices,costs)):
            d=cost-bias[i];old=best[k];win=d<old
            second[k]=np.where(win,owner[k],np.where(d<runner[k],i,second[k]))
            runner[k]=np.where(win,old,np.minimum(runner[k],d));owner[k][win]=i;best[k]=np.minimum(old,d)
        # Actual separating grid edges: unlike nearest-node labels this cannot
        # confuse a third muscle or the outer surface with an opposed interface.
        # Record the UNGAPPED crossing. The independent audit measures from here
        # to both emitted triangle meshes; increasing the cleft cannot erase it.
        refs=[{} for _ in heads]
        def raw_at(i,idx):
            k=slices[i];loc=idx-np.array([x.start for x in k])
            ok=np.all((loc>=0)&(loc<costs[i].shape),axis=1)
            out=np.full(len(idx),50.)
            out[ok]=costs[i][tuple(loc[ok].T)]-bias[i]
            return out
        for axis in range(3):
            sa=[slice(None)]*3;sb=sa.copy();sa[axis]=slice(None,-1);sb[axis]=slice(1,None)
            sa,sb=tuple(sa),tuple(sb);a,b=owner[sa],owner[sb]
            ok=(a>=0)&(b>=0)&(a!=b)&(clearance[sa]>0)&(clearance[sb]>0)
            idx=np.argwhere(ok);la=a[ok];lb=b[ok]
            code=np.minimum(la,lb).astype(int)*len(heads)+np.maximum(la,lb)
            for v in np.unique(code):
                i,j=divmod(int(v),len(heads))
                ia=idx[code==v];ib=ia.copy();ib[:,axis]+=1
                da=raw_at(i,ia)-raw_at(j,ia);db=raw_at(i,ib)-raw_at(j,ib)
                frac=np.clip(da/(da-db+1e-16),0,1);p=lo+step*ia;p[:,axis]+=step*frac
                refs[i].setdefault(j,[]).append(p)
        # Uncapped positive exterior values are essential for a fair volume
        # comparison: the optimizer caps best at zero for its "void" owner,
        # which must NOT be used as the geometric envelope isovalue.
        raw_envelope=np.full(shape,50.,np.float32)
        for i,(k,cost) in enumerate(zip(slices,costs)):
            raw_envelope[k]=np.minimum(raw_envelope[k],fixed_grid[k] if heads[i]["id"] in fixed else cost-bias[i])
        envelope=np.maximum(raw_envelope,-clearance/.025)
        ii=np.argwhere(envelope<0);low=ii.min(0)-2;high=ii.max(0)+3
        ep,et=anatomy_mesh.tetra_surface(envelope[tuple(slice(x,y) for x,y in zip(low,high))],
                                        lo+low*step,step)
        envelope_volume=abs(_signed_volume(ep,et))
        result=[]
        for i,(h,k,cost) in enumerate(zip(heads,slices,costs)):
            if h["id"] in fixed:
                old,rot,tr=fixed[h["id"]]
                result.append({**old,"points":old["points"]@rot.T+tr,"origin_line":old["origin_line"]@rot.T+tr,
                               "insertion_line":old["insertion_line"]@rot.T+tr,"start":old["start"]@rot.T+tr,
                               "end":old["end"]@rot.T+tr,"envelope_volume":envelope_volume,
                               "contacts":{j:np.vstack(chunks) for j,chunks in refs[i].items()}})
                continue
            other=np.where(owner[k]==i,runner[k],best[k])
            # A common cost difference at both sides makes matching crossings;
            # use a small fixed interface gap, not a welded tissue overlap.
            field=np.maximum(cost-bias[i]-other+.003,-clearance[k]/.025)
            if fixed:field=np.maximum(field,.045-fixed_grid[k])
            inside=field<0
            cc,count=label(inside) # six-face adjacency; retain physical main head
            if not count:raise ValueError("Lost muscle head: "+h["id"])
            freq=np.bincount(cc.ravel());freq[0]=0;main=int(np.argmax(freq))
            discarded=int(freq.sum()-freq[main])
            field=np.where(inside&(cc!=main),np.maximum(-field,.025),field)
            inside=np.argwhere(field<0)
            low=inside.min(0)-2;high=inside.max(0)+3
            if np.any(low<0) or np.any(high>field.shape):raise ValueError("Unbounded plate: "+h["id"])
            sub=tuple(slice(x,y) for x,y in zip(low,high))
            origin=lo+(np.array([x.start for x in k])+low)*step
            p,t=anatomy_mesh.tetra_surface(field[sub],origin,step)
            if h["filler"] and not posed and side=="left":
                self._filler_fields[h["id"]]=(field[sub].copy(),origin.copy(),step)
            # Retain a single connected exterior component. A concave cavity
            # would have negative orientation; do not silently fill it.
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            edges=t[:,[0,1,2,0]].reshape(-1,4)
            graph=coo_matrix((np.ones(3*len(t)),(edges[:,:3].ravel(),edges[:,1:].ravel())),
                             shape=(len(p),len(p)))
            n,lab=connected_components(graph,directed=False)
            if n>1:
                volumes=[_signed_volume(p,t[lab[t[:,0]]==part]) for part in range(n)]
                big=int(np.argmax(volumes))
                keep=np.array([v<0 or j==big for j,v in enumerate(volumes)])[lab[t[:,0]]]
                t=t[keep];used,new=np.unique(t,return_inverse=True);p=p[used];t=new.reshape(-1,3)
            attachments=[]
            # Ordered bone surface lines span the sheet ends. Use a thin
            # ribbon band to actual nearest belly points (not a point cap).
            tree=cKDTree(p)
            line_uncovered=0;line_samples=0
            for kind,points in (() if h["filler"] else (("origin",h["origins"]),("insertion",h["insertions"]))):
                links=h["org_links"] if kind=="origin" else h["ins_links"]
                for j,(x,y) in enumerate(zip(points,points[1:])):
                    # A cross-bone strip is two segments on their own hosts,
                    # never an interpolated point through the skeletal interior.
                    if links[j][0]!=links[j+1][0]:
                        refs_line=[(links[j][0],x[None]),(links[j+1][0],y[None])]
                    else:
                        refs_line=[(links[j][0],np.linspace(x,y,max(2,int(np.linalg.norm(y-x)/.012)+2)))]
                    for name,line in refs_line:
                        bone=self.surfaces.get((name,side),self.surfaces.get((name,"mid")))
                        r,tr=mat[bone.joint,:,:3],mat[bone.joint,:,3]
                        local=(line-tr)@r
                        _,gn,foot=bone.signed_query(local,k_tris=12,margin=.12)
                        # Additional offset row creates real finite attachment area.
                        tangent=h["long"]@r
                        off=tangent[None,:]-gn*np.sum(gn*tangent,axis=1,keepdims=True)
                        off/=np.maximum(1e-12,np.linalg.norm(off,axis=1,keepdims=True))
                        _,_,foot2=bone.signed_query(foot+.004*off,k_tris=12,margin=.12)
                        if len(foot)==1:
                            _,_,foot3=bone.signed_query(foot+.008*(h["wide"]@r),k_tris=12,margin=.12)
                            foot=np.vstack([foot,foot3]);foot2=np.vstack([foot2,foot3+.002*off[0]])
                            _,_,foot2=bone.signed_query(foot2,k_tris=12,margin=.12)
                        base=np.vstack([foot,foot2])@r.T+tr
                        separation,top_ids=tree.query(base);top=p[top_ids]
                        line_samples+=len(base)
                        if self.detail=="groups":
                            # Bone-attached bands cannot teleport from a far
                            # belly to its landmark through other tissue.
                            # Rejected strips remain explicit unmet anchors.
                            if float(separation.max())>.022:
                                line_uncovered+=len(base);continue
                            probe=np.vstack([base+(top-base)*u for u in (.19,.38,.57,.76,.94)])
                            bad=False
                            for bone in self.surfaces.values():
                                br,bt=mat[bone.joint,:,:3],mat[bone.joint,:,3]
                                inside=bone.signed_query((probe-bt)@br,k_tris=8,margin=.002)[0]
                                if float(inside.min())<-.0001:bad=True;break
                            if bad:line_uncovered+=len(base);continue
                        # A narrow closed band. Top endpoints are exact on belly.
                        k2=len(foot);band=np.vstack([top,base]);bt=[]
                        loop=list(range(k2))+list(range(2*k2-1,k2-1,-1))
                        for u,v in zip(loop,loop[1:]+loop[:1]):
                            bt.extend([[u,v,v+2*k2],[u,v+2*k2,u+2*k2]])
                        for u in range(k2-1):
                            v=u+1;w=u+k2;x=v+k2
                            bt.extend([[u,w,x],[u,x,v],[u+2*k2,x+2*k2,w+2*k2],[u+2*k2,v+2*k2,x+2*k2]])
                        bt=np.asarray(bt,int)
                        if self.detail=="groups":
                            probe=np.vstack([band,band[bt].mean(axis=1)])
                            cut=False
                            for bone in self.surfaces.values():
                                br,btm=mat[bone.joint,:,:3],mat[bone.joint,:,3]
                                dist=bone.signed_query((probe-btm)@br,k_tris=12,margin=.002)[0]
                                if float(dist.min())<-.0001:cut=True;break
                            if cut:line_uncovered+=len(base);continue
                        attachments.append(dict(host=name,points=band,triangles=bt,base_start=2*k2))
            result.append(dict(id=h["id"],head=h["head"],depth=h["depth"],filler=h["filler"],side=side,
                               line_uncovered=line_uncovered,line_samples=line_samples,
                               points=p,triangles=t,contacts={j:np.vstack(chunks) for j,chunks in refs[i].items()},
                               attachments=attachments,origin_line=h["origins"],insertion_line=h["insertions"],
                               start=h["a"],end=h["b"],target_cm3=h["target"]*1e6,
                               discarded_voxels=discarded,envelope_volume=envelope_volume))
        if self.detail=="groups":
            surfaces=[BoneSurface(dict(id=h["id"],side=side,joint=0,points=h["points"],triangles=h["triangles"])) for h in result]
            for i,h in enumerate(result):
                kept=[]
                for band in h["attachments"]:
                    p=band["points"];probe=np.vstack([p,p[band["triangles"]].mean(axis=1)])
                    safe=all(float(other.signed_query(probe,k_tris=10,margin=.004)[0].min())>=-.0004
                             for j,other in enumerate(surfaces) if j!=i)
                    if safe:kept.append(band)
                    else:h["line_uncovered"]+=band["base_start"]
                h["attachments"]=kept
        if side=="left" and matrices is None:self._left_rest=(step,result)
        return result
