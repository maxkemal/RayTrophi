"""D-1: Offline muscle-driven skin correctives compressed to <=12 pose-space blendshapes per leg.

Pipeline order (no double counting with HorseCorrectives):
  1. Rest skin points + SkinEffects blendshapes (<=12/leg, driven ONLY by hip, stifle, hock angles)
  2. Standard LBS skinning
  3. HorseCorrectives edge-rotation + volume restoration ONLY (old MusclePose bulge is omitted)

Exposes the exact MusclePose interface (`targets()`, `coefficients(matrices)`, `apply(matrices)`)
so C++ MusclePose can play the same precomputed blendshapes with zero runtime muscle/SDF cost.
"""
import json
import itertools
import pathlib
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator

import anatomy_mesh
import anatomy_muscle
import body_cage as bc
import rig_motion as rm


# D-1 item 1: ONLY these superficial muscles + Achilles & long digital extensor tendons drive skin.
SURFACE_MUSCLES = (
    "gluteus_medius",
    "gluteus_superficialis",
    "tensor_fasciae_latae",
    "biceps_femoris",
    "semitendinosus",
    "vastus_lateralis",
    "gastrocnemius",            # belly + Achilles tendon
    "extensor_digitorum_longus",  # distal cranial tendon only
)
TENDON_ONLY_MUSCLES = {"extensor_digitorum_longus"}
SHAPES_PER_LEG = 12
FAT_SMOOTH_ALPHA = 0.85
MAX_SKIN_REACH_M = 0.055
FALLOFF_SIGMA_M = 0.026
DELTA_SCALE = 0.65
DELTA_CLAMP_M = 0.016
HIP_GRID_DEG = (-80.0, -45.0, 0.0, 35.0, 70.0)
RIDGE_LAMBDA = 0.05


def _leg_angles_deg(rig, matrices, side):
    """Extract (hip, stifle, hock) sagittal angle deltas from rest (deg) using ONLY `matrices`."""
    j_pelv = rig.names.index("pelvis")
    j_up = rig.names.index(f"{side}_hind.upper")
    j_lo = rig.names.index(f"{side}_hind.lower")
    j_wr = rig.names.index(f"{side}_hind.wrist")
    j_to = rig.names.index(f"{side}_hind.toe")

    r_pelv = matrices[j_pelv][:, :3]
    r_up = matrices[j_up][:, :3]
    r_hip = r_pelv.T @ r_up
    hip_deg = float(np.degrees(np.arctan2(r_hip[2, 1], r_hip[1, 1])))

    def posed_pt(j):
        m = matrices[j]
        return m[:, :3] @ rig.rest[rig.names[j]] + m[:, 3]

    p_hip, p_knee, p_hock, p_toe = posed_pt(j_up), posed_pt(j_lo), posed_pt(j_wr), posed_pt(j_to)

    def interior(a, b, c):
        u, v = a - b, c - b
        nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        if nu < 1e-12 or nv < 1e-12:
            return 0.0
        return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))))

    stifle_now = interior(p_hip, p_knee, p_hock)
    hock_now = interior(p_knee, p_hock, p_toe)
    stifle_rest = interior(
        rig.rest[f"{side}_hind.upper"], rig.rest[f"{side}_hind.lower"], rig.rest[f"{side}_hind.wrist"]
    )
    hock_rest = interior(
        rig.rest[f"{side}_hind.lower"], rig.rest[f"{side}_hind.wrist"], rig.rest[f"{side}_hind.toe"]
    )
    return hip_deg, stifle_now - stifle_rest, hock_now - hock_rest


def _angle_features(hip_deg, stifle_deg, hock_deg):
    """12 orthogonal, bounded C1-smooth basis functions of (hip, stifle, hock); strictly 0 at rest."""
    def pos(u):
        if u <= 0.0:
            return 0.0
        return float(np.tanh((u * u) / (0.20 + u)))

    hp = pos(hip_deg / 35.0)     # hip extension
    hn = pos(-hip_deg / 45.0)    # hip flexion
    sp = pos(stifle_deg / 25.0)  # stifle extension
    sn = pos(-stifle_deg / 50.0) # stifle flexion
    kp = pos(hock_deg / 25.0)    # hock extension
    kn = pos(-hock_deg / 40.0)   # hock flexion
    return np.array([
        hp,
        hn,
        sp,
        sn,
        kp,
        kn,
        hn * sn,
        hp * sn,
        hn * kn,
        hp * kp,
        sn * kn,
        hp * sp,
    ], dtype=float)


def _skin_smoother(points, faces, alpha=FAT_SMOOTH_ALPHA):
    """Implicit Laplacian smoother (I + alpha * L) modelling subcutaneous fat blurring."""
    f = np.asarray(faces, dtype=np.int32)
    edges = np.column_stack((f.ravel(), np.roll(f, 1, axis=1).ravel()))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = edges.T
    n = len(points)
    row = np.concatenate([a, b, a, b])
    col = np.concatenate([a, b, b, a])
    val = np.concatenate([np.ones(len(a)), np.ones(len(a)), -np.ones(len(a)), -np.ones(len(a))])
    lap = sparse.coo_matrix((val, (row, col)), shape=(n, n)).tocsc()
    return splu((sparse.eye(n, format="csc") + alpha * lap).tocsc())


def _active_muscle_vertex_indices(m_bound):
    """Return ring vertex indices for superficial muscles (tendon-only for long extensor)."""
    n_rings = anatomy_muscle.N_RINGS
    n_sides = anatomy_muscle.N_SIDES
    t0, t1 = float(m_bound["tendon"][0]), float(m_bound["tendon"][1])
    k0 = max(1, min(n_rings - 3, int(round(t0 * (n_rings - 1)))))
    k1 = min(n_rings - 2, max(k0 + 1, int(round((1.0 - t1) * (n_rings - 1)))))
    if m_bound["id"] in TENDON_ONLY_MUSCLES:
        ring_ids = range(k1, n_rings)
    elif m_bound["id"] == "gastrocnemius":
        # Belly + Achilles tendon
        ring_ids = range(k0, n_rings)
    else:
        ring_ids = range(k0, k1 + 1)
    return np.array([k * n_sides + j for k in ring_ids for j in range(n_sides)], dtype=np.int32)


class SkinEffects:
    """Muscle-driven rest-space skin blendshapes (<=12/leg), compatible with MusclePose."""

    def __init__(self, rig, body, mesh, anatomy_profile=None):
        self.rig = rig
        self.points = np.asarray(mesh["points"], dtype=float)
        self.faces = np.asarray(mesh["faces"], dtype=np.int32)
        self.weights = np.asarray(mesh["weights"], dtype=float)
        self.normals = bc.normals(self.points, self.faces)
        self.bones = len(rig.names)
        self.n_verts = len(self.points)
        self._smoother = _skin_smoother(self.points, self.faces, FAT_SMOOTH_ALPHA)

        if anatomy_profile is None:
            path = rm.ASSETS / "anatomy" / f"{body['rig']}.json"
            anatomy_profile = json.loads(path.read_text(encoding="utf-8"))
        self._profile = anatomy_profile

        # Build frozen offline 16-muscle reference once (for training & full-reference comparison).
        bones_mesh = anatomy_mesh.build(rig, anatomy_profile)
        skin_surf = anatomy_muscle.build_skin_surface(rig, anatomy_profile)
        all_bound = anatomy_muscle.bind_muscles(rig, anatomy_profile, bones_mesh, skin_surface=skin_surf, inflate=True)
        self._surface_bound = [m for m in all_bound if m["id"] in SURFACE_MUSCLES]
        self._rest = {}
        self._rest_posed = {}
        self._active_vidx = {m["id"]: _active_muscle_vertex_indices(m) for m in self._surface_bound}
        rest_m = np.array([np.c_[np.eye(3), np.zeros(3)] for _ in rig.names], dtype=float)
        for m in self._surface_bound:
            for side in ("left", "right"):
                r_st = anatomy_muscle.rest_state(m, side)
                self._rest[(m["id"], side)] = r_st
                # Evaluate pose_state at identity rest matrices so full_delta(rest_m) == 0.0 mm exactly.
                self._rest_posed[(m["id"], side)] = anatomy_muscle.pose_state(m, side, r_st, rest_m)["points"]

        # Bind each skin vertex on each side to nearest superficial muscle/tendon surface vertices.
        self._side_bindings = {}
        for side, sign in (("left", 1.0), ("right", -1.0)):
            self._side_bindings[side] = self._bind_side_skin(side, sign)

        # Train <=12 blendshapes per leg exclusively on synthetic joint-angle poses.
        self.labels = []
        self._shapes = []  # list of (N_verts, 3) rest-space displacement arrays
        self._shape_sides = []
        self._drivers = {}
        self._train()

    def _bind_side_skin(self, side, sign):
        """Precompute rest-pose mapping from skin vertices to nearest superficial muscle vertices."""
        # Collect all active superficial muscle vertices on this side.
        m_pts_list = []
        m_refs = []  # (muscle_id, local_vertex_idx)
        for m in self._surface_bound:
            mid = m["id"]
            vidx = self._active_vidx[mid]
            m_pts_list.append(self._rest_posed[(mid, side)][vidx])
            for vi in vidx:
                m_refs.append((mid, int(vi)))
        all_m_pts = np.vstack(m_pts_list)
        tree = cKDTree(all_m_pts)

        # Only bind skin vertices on this side within hindlimb region & fat reach.
        side_mask = (sign * self.points[:, 0] > 0.015) & (self.points[:, 2] < -0.10) & (self.points[:, 1] > 0.42)
        cand_ids = np.nonzero(side_mask)[0]
        dists, nearest = tree.query(self.points[cand_ids], k=4)
        min_d = dists[:, 0]
        keep = min_d <= MAX_SKIN_REACH_M
        skin_ids = cand_ids[keep]
        d_keep = dists[keep]
        n_keep = nearest[keep]

        # Soft inverse-distance weights across 4 nearest muscle vertices + radial falloff.
        inv_w = 1.0 / np.maximum(d_keep, 0.004) ** 2
        inv_w /= inv_w.sum(axis=1, keepdims=True)
        falloff = np.exp(-((min_d[keep] / FALLOFF_SIGMA_M) ** 2))
        mid_fade = np.clip((sign * self.points[skin_ids, 0] - 0.015) / 0.030, 0.0, 1.0)
        v_weight = falloff * mid_fade

        # Store compact per-muscle lookup for fast evaluation.
        ref_arr = np.array([[self._surface_bound_idx(m_refs[j][0]), m_refs[j][1]] for j in range(len(m_refs))], dtype=np.int32)
        return dict(
            skin_ids=skin_ids,
            m_idx=ref_arr[n_keep, 0],  # (K, 4) index into self._surface_bound
            v_idx=ref_arr[n_keep, 1],  # (K, 4) vertex index in that muscle
            k_weights=inv_w,           # (K, 4)
            v_weight=v_weight,         # (K,)
            rest_m_pts=all_m_pts[n_keep],  # (K, 4, 3)
        )

    def _surface_bound_idx(self, mid):
        for i, m in enumerate(self._surface_bound):
            if m["id"] == mid:
                return i
        raise KeyError(mid)

    def full_delta_side(self, matrices, side):
        """Exact fat-smoothed rest-space skin delta (N_verts, 3) from offline muscle model on `side`."""
        bind = self._side_bindings[side]
        skin_ids = bind["skin_ids"]
        if len(skin_ids) == 0:
            return np.zeros((self.n_verts, 3), dtype=float)

        # Evaluate superficial muscles on this side.
        posed_pts = [
            anatomy_muscle.pose_state(m, side, self._rest[(m["id"], side)], matrices)["points"]
            for m in self._surface_bound
        ]

        # Gather posed positions of the 4 bound muscle vertices per skin vertex.
        k_cnt = len(skin_ids)
        p_posed = np.zeros((k_cnt, 4, 3), dtype=float)
        m_idx = bind["m_idx"]
        v_idx = bind["v_idx"]
        for mi, pts_m in enumerate(posed_pts):
            mask = m_idx == mi
            if np.any(mask):
                p_posed[mask] = pts_m[v_idx[mask]]

        # Transform posed muscle positions back to rest skin space via each skin vertex's LBS matrix.
        m_lbs = np.einsum("vb,bij->vij", self.weights[skin_ids], matrices)  # (K, 3, 4)
        rot_lbs = m_lbs[:, :, :3]
        tr_lbs = m_lbs[:, :, 3]
        # Invert 3x3 LBS linear part (near-orthogonal) to express muscle deviation relative to bone.
        inv_rot = np.linalg.inv(rot_lbs)
        p_rel = np.einsum("vij,vkj->vki", inv_rot, p_posed - tr_lbs[:, None, :])
        raw_disp = np.einsum("vk,vki->vi", bind["k_weights"], p_rel - bind["rest_m_pts"])

        # Project primarily along skin rest normal + small tangential carry, weighted by fat falloff.
        n_v = self.normals[skin_ids]
        n_comp = np.einsum("vi,vi->v", raw_disp, n_v)[:, None] * n_v
        t_comp = raw_disp - n_comp
        disp = DELTA_SCALE * (n_comp + 0.35 * t_comp) * bind["v_weight"][:, None]
        mag = np.linalg.norm(disp, axis=1, keepdims=True)
        # Smooth knee: preserve small effects exactly, approach the same maximum
        # continuously (value AND derivative match at onset), never hard-clip.
        onset = 0.8 * DELTA_CLAMP_M
        width = DELTA_CLAMP_M - onset
        cap = onset + width * (-np.expm1(-np.maximum(mag - onset, 0.0) / width))
        smooth_mag = np.where(mag <= onset, mag, cap)
        disp *= smooth_mag / np.maximum(mag, 1e-12)

        full = np.zeros((self.n_verts, 3), dtype=float)
        full[skin_ids] = disp
        # Subcutaneous fat smoothing across skin mesh graph.
        smoothed = np.column_stack([self._smoother.solve(full[:, c]) for c in range(3)])
        # Zero out tiny bleed to opposite side.
        sign = 1.0 if side == "left" else -1.0
        opp = sign * self.points[:, 0] < 0.0
        smoothed[opp] = 0.0
        return smoothed

    def full_delta(self, matrices):
        """Exact fat-smoothed rest-space skin delta (N_verts, 3) for both hind legs."""
        return self.full_delta_side(matrices, "left") + self.full_delta_side(matrices, "right")

    def _angle_grid(self):
        """Cartesian angle grid, independent of gait/action recipe and time.

        Rig has explicit sagittal stifle/hock limits, no hip-pitch range.
        HIP_GRID_DEG is a numerical training envelope, not a sourced anatomical limit.
        Stifle decreases with positive local pitch; hock increases.
        """
        from body_viewer import matrices
        rest = rm.angles(self.rig, self.rig.rest, "left_hind")
        slo, shi = self.rig.limits["hind.stifle"]
        klo, khi = self.rig.limits["hind.hock"]
        smin, smax = rest["hind.stifle"] - shi, rest["hind.stifle"] - slo
        kmin, kmax = klo - rest["hind.hock"], khi - rest["hind.hock"]
        # Include each boundary, rest, and a mid-flexion sample.
        sk = (smin, 0.0, smax * 0.5, smax)
        hk = (kmin, kmin * 0.5, 0.0, kmax)
        mats = []
        self.grid_limit_overflow_deg = 0.0
        feature_angles = {"left": [], "right": []}
        for h, s, k in itertools.product(HIP_GRID_DEG, sk, hk):
            local = {}
            for side in ("left", "right"):
                for bone, angle in (("upper", h), ("lower", s), ("wrist", k)):
                    local[f"{side}_hind.{bone}"] = rm.pitch(angle)
            pos, world = self.rig.fk(local, np.zeros(3))
            for side in ("left", "right"):
                actual = rm.angles(self.rig, pos, side + "_hind")
                for key, value in actual.items():
                    lo, hi = self.rig.limits[key]
                    self.grid_limit_overflow_deg = max(
                        self.grid_limit_overflow_deg, lo-value, value-hi)
            mat = matrices(self.rig, (pos, world))
            mats.append(mat)
            for side in feature_angles:
                feature_angles[side].append(_leg_angles_deg(self.rig, mat, side))
        self.grid_pose_count = len(mats)
        self.grid_feature_bounds = {side: np.array([np.min(vals, axis=0), np.max(vals, axis=0)])
                                    for side, vals in feature_angles.items()}
        return mats

    def _train(self):
        """Fit angle-feature blendshapes without consuming any animated clip."""
        train_mats = self._angle_grid()
        # Compress the measured displacement field itself, rather than forcing
        # an extreme pose into the same saturated analytic basis as its midrange.
        # Thin-plate interpolation is a smooth angle-only driver over the grid.
        for side in ("left", "right"):
            coords = np.asarray([_leg_angles_deg(self.rig, m, side)
                                 for m in train_mats], dtype=float)
            y = np.asarray([self.full_delta_side(m, side).ravel()
                            for m in train_mats], dtype=float)
            gram = y @ y.T
            eigenvalues, eigenvectors = np.linalg.eigh(gram)
            order = np.argsort(eigenvalues)[::-1][:SHAPES_PER_LEG]
            singular = np.sqrt(np.maximum(eigenvalues[order], 1e-20))
            modes = (eigenvectors[:, order].T @ y) / singular[:, None]
            scores = y @ modes.T
            lo, hi = self.grid_feature_bounds[side]
            scale = np.maximum(hi-lo, 1.0)
            driver = RBFInterpolator(coords / scale, scores,
                                     kernel="thin_plate_spline", smoothing=1e-9)
            bias = driver(np.zeros((1, 3)))[0]
            self._drivers[side] = (driver, scale, lo, hi, bias)
            for si, mode in enumerate(modes):
                self.labels.append(f"{side} skin_{si:02d}")
                self._shapes.append(mode.reshape(self.n_verts, 3))
                self._shape_sides.append(side)
        self._shapes = np.asarray(self._shapes, dtype=float)  # (24, N, 3)

    def coefficients(self, matrices):
        """Evaluate 24 blendshape weights (12 left + 12 right) from hip, stifle, hock angles ONLY."""
        if matrices.shape != (self.bones, 3, 4) or not np.isfinite(matrices).all():
            raise ValueError("Expected a finite 3x4 skin matrix per bone")
        coeffs = []
        for side in ("left", "right"):
            angles = np.asarray(_leg_angles_deg(self.rig, matrices, side))
            driver, scale, lo, hi, bias = self._drivers[side]
            coord = np.clip(angles, lo, hi) / scale
            coeffs.append(driver(coord[None, :])[0] - bias)
        return np.concatenate(coeffs)

    def apply(self, matrices):
        """Return deformed rest-space skin points (N_verts, 3)."""
        w = self.coefficients(matrices)
        delta = np.einsum("k,kvi->vi", w, self._shapes)
        return self.points + delta

    def targets(self):
        """Sparse blend shapes in exact MusclePose format (label, ids, dp, dn)."""
        for label, delta in zip(self.labels, self._shapes):
            dn = bc.normals(self.points + delta, self.faces) - self.normals
            mag = np.linalg.norm(delta, axis=1)
            ids = np.flatnonzero((mag > 1e-6) | (np.abs(dn).max(axis=1) > 1e-10))
            yield dict(label=label, ids=ids.tolist(), dp=delta[ids], dn=dn[ids])
