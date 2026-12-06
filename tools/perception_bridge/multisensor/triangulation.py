"""Multi-view geometry, DLT triangulation, and hybrid 3D/RGB joint fusion.

All functions operate purely on room/camera pinhole geometry defined in
:mod:`.rig_schema` using Python stdlib and NumPy only.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .rig_schema import CameraRigEntry


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _as_vec3(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _as_unit_vec3(value: Any, name: str) -> np.ndarray:
    vec = _as_vec3(value, name)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        raise ValueError(f"{name} must have non-zero norm")
    return (vec / norm).astype(np.float64)


def projection_matrix(entry: CameraRigEntry) -> np.ndarray:
    """Return the (3, 4) float64 pinhole projection matrix P = K [R^T | -R^T t]."""
    intr = entry.intrinsics
    K = np.array(
        [
            [intr.fx, 0.0, intr.cx],
            [0.0, intr.fy, intr.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    extr_room_to_cam = entry.room_to_camera_matrix()[:3, :]
    return (K @ extr_room_to_cam).astype(np.float64)


def camera_ray_room(
    entry: CameraRigEntry,
    u: float,
    v: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (origin_room, dir_unit_room) for pixel (u, v) in room coordinates."""
    origin_room = entry.camera_center_room()
    dir_cam = entry.intrinsics.unproject_ray(u, v)
    dir_room = entry.extrinsics_room[:3, :3] @ dir_cam
    norm = float(np.linalg.norm(dir_room))
    if norm <= 1e-12:
        raise ValueError("degenerate ray direction")
    dir_unit_room = (dir_room / norm).astype(np.float64)
    return (origin_room, dir_unit_room)


def ray_to_ray_distance(
    o1: np.ndarray,
    d1: np.ndarray,
    o2: np.ndarray,
    d2: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Compute closest approach between two half-line rays (t1 >= 0, t2 >= 0).

    Returns ``(distance_m, midpoint_3d)`` at the closest points on the two rays.
    Handles parallel and clamped rays safely.
    """
    o1_vec = _as_vec3(o1, "o1")
    u1 = _as_unit_vec3(d1, "d1")
    o2_vec = _as_vec3(o2, "o2")
    u2 = _as_unit_vec3(d2, "d2")

    w0 = o1_vec - o2_vec
    b = float(np.dot(u1, u2))
    d = float(np.dot(u1, w0))
    e = float(np.dot(u2, w0))
    denom = 1.0 - b * b

    candidates: list[tuple[float, float]] = []
    if denom > 1e-12:
        t1_unc = (b * e - d) / denom
        t2_unc = (e - b * d) / denom
        if t1_unc >= 0.0 and t2_unc >= 0.0:
            candidates.append((t1_unc, t2_unc))

    if not candidates:
        candidates.append((0.0, max(0.0, e)))
        candidates.append((max(0.0, -d), 0.0))

    best_dist_sq = math.inf
    best_p1 = o1_vec
    best_p2 = o2_vec
    for t1, t2 in candidates:
        p1 = o1_vec + t1 * u1
        p2 = o2_vec + t2 * u2
        diff = p1 - p2
        dist_sq = float(np.dot(diff, diff))
        if dist_sq < best_dist_sq:
            best_dist_sq = dist_sq
            best_p1 = p1
            best_p2 = p2

    distance_m = math.sqrt(max(0.0, best_dist_sq))
    midpoint_3d = (0.5 * (best_p1 + best_p2)).astype(np.float64)
    return (distance_m, midpoint_3d)


def point_to_ray_distance(
    point_room: np.ndarray,
    origin_room: np.ndarray,
    dir_unit_room: np.ndarray,
) -> float:
    """Compute Euclidean distance from a 3D point to a half-line ray (t >= 0)."""
    pt = _as_vec3(point_room, "point_room")
    origin = _as_vec3(origin_room, "origin_room")
    d_unit = _as_unit_vec3(dir_unit_room, "dir_unit_room")
    t = max(0.0, float(np.dot(pt - origin, d_unit)))
    closest = origin + t * d_unit
    return float(np.linalg.norm(pt - closest))


def _filter_rgb_views(
    views: list[tuple[CameraRigEntry, float, float, float]],
) -> list[tuple[CameraRigEntry, float, float, float]]:
    valid: list[tuple[CameraRigEntry, float, float, float]] = []
    for entry, u, v, conf in views:
        if (
            _is_finite_real(u)
            and _is_finite_real(v)
            and _is_finite_real(conf)
            and float(conf) > 0.0
        ):
            valid.append((entry, float(u), float(v), float(conf)))
    return valid


def _solve_dlt(
    views: list[tuple[CameraRigEntry, float, float, float]],
) -> np.ndarray | None:
    rows: list[np.ndarray] = []
    for entry, u, v, conf in views:
        P = projection_matrix(entry)
        w = math.sqrt(conf)
        for raw in (u * P[2] - P[0], v * P[2] - P[1]):
            row_norm = float(np.linalg.norm(raw))
            if row_norm > 1e-12:
                rows.append(w * (raw / row_norm))
            else:
                rows.append(w * raw)

    A = np.vstack(rows)
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    X_h = Vt[-1]
    if not np.all(np.isfinite(X_h)) or abs(float(X_h[3])) < 1e-9:
        return None
    X = (X_h[:3] / X_h[3]).astype(np.float64)
    if not np.all(np.isfinite(X)):
        return None
    return X


def _evaluate_views(
    point_room: np.ndarray,
    views: list[tuple[CameraRigEntry, float, float, float]],
) -> list[tuple[float, float]]:
    metrics: list[tuple[float, float]] = []
    for entry, u, v, _ in views:
        p_cam = entry.room_to_camera(point_room)
        z = float(p_cam[2])
        if z > 1e-3:
            proj = entry.intrinsics.project(p_cam)
            if proj is None:
                metrics.append((z, math.inf))
            else:
                err = math.hypot(proj[0] - u, proj[1] - v)
                metrics.append((z, err))
        else:
            metrics.append((z, math.inf))
    return metrics


def triangulate_dlt(
    views: list[tuple[CameraRigEntry, float, float, float]],
    max_reproj_px: float = 25.0,
) -> tuple[np.ndarray, float] | None:
    """Triangulate a 3D room point from >= 2 calibrated camera views using weighted DLT."""
    valid_views = _filter_rgb_views(views)
    if len(valid_views) < 2:
        return None

    X = _solve_dlt(valid_views)
    if X is None:
        return None

    metrics = _evaluate_views(X, valid_views)
    has_bad_depth = any(z <= 1e-3 for z, _ in metrics)
    max_err = max(err for _, err in metrics)

    used_views = valid_views
    if len(valid_views) >= 3 and (has_bad_depth or max_err > max_reproj_px):
        # Corrupted outliers can pull the full fit so strongly that an inlier appears
        # to have the largest error. Evaluate all leave-one-out subsets first, then pairs.
        best_candidate: tuple[tuple[int, float], np.ndarray, list[tuple[CameraRigEntry, float, float, float]], list[tuple[float, float]]] | None = None
        for drop_idx in range(len(valid_views)):
            subset = [view for idx, view in enumerate(valid_views) if idx != drop_idx]
            X_sub = _solve_dlt(subset)
            if X_sub is None:
                continue
            sub_metrics = _evaluate_views(X_sub, subset)
            if any(z <= 1e-3 for z, _ in sub_metrics):
                continue
            sub_max = max(err for _, err in sub_metrics)
            if sub_max > max_reproj_px:
                continue
            sub_mean = sum(err for _, err in sub_metrics) / len(sub_metrics)
            score = (-len(subset), sub_mean)
            if best_candidate is None or score < best_candidate[0]:
                best_candidate = (score, X_sub, subset, sub_metrics)

        if best_candidate is None and len(valid_views) >= 4:
            for i in range(len(valid_views)):
                for j in range(i + 1, len(valid_views)):
                    subset = [valid_views[i], valid_views[j]]
                    X_sub = _solve_dlt(subset)
                    if X_sub is None:
                        continue
                    sub_metrics = _evaluate_views(X_sub, subset)
                    if any(z <= 1e-3 for z, _ in sub_metrics):
                        continue
                    sub_max = max(err for _, err in sub_metrics)
                    if sub_max > max_reproj_px:
                        continue
                    sub_mean = sum(err for _, err in sub_metrics) / len(sub_metrics)
                    score = (-len(subset), sub_mean)
                    if best_candidate is None or score < best_candidate[0]:
                        best_candidate = (score, X_sub, subset, sub_metrics)

        if best_candidate is None:
            return None
        _, X, used_views, metrics = best_candidate

    if any(z <= 1e-3 for z, _ in metrics) or max(err for _, err in metrics) > max_reproj_px:
        return None

    fused_conf = float(
        np.clip(sum(conf for *_, conf in used_views) / len(used_views), 0.0, 1.0)
    )
    return (X, fused_conf)


def _filter_3d_points(
    points: list[tuple[np.ndarray, float]],
) -> list[tuple[np.ndarray, float]]:
    valid: list[tuple[np.ndarray, float]] = []
    for pt, conf in points:
        if not _is_finite_real(conf) or float(conf) <= 0.0:
            continue
        arr = np.asarray(pt, dtype=np.float64)
        if arr.shape != (3,) or not np.all(np.isfinite(arr)):
            continue
        valid.append((arr.copy(), float(conf)))
    return valid


def fuse_3d_points(
    points: list[tuple[np.ndarray, float]],
    outlier_m: float = 0.35,
) -> tuple[np.ndarray, float] | None:
    """Fuse multiple 3D room-space detections with median-based outlier rejection."""
    valid = _filter_3d_points(points)
    if not valid:
        return None

    if len(valid) == 1:
        pt0, conf0 = valid[0]
        return (pt0, float(np.clip(conf0, 0.0, 1.0)))

    if len(valid) == 2:
        (p0, c0), (p1, c1) = valid
        if float(np.linalg.norm(p0 - p1)) > outlier_m * 1.5:
            best_p, best_c = (p0, c0) if c0 >= c1 else (p1, c1)
            return (best_p, float(np.clip(best_c, 0.0, 1.0)))
        fused_p = ((c0 * p0 + c1 * p1) / (c0 + c1)).astype(np.float64)
        fused_c = float(np.clip(0.5 * (c0 + c1), 0.0, 1.0))
        return (fused_p, fused_c)

    pts_arr = np.stack([p for p, _ in valid], axis=0)
    confs_arr = np.array([c for _, c in valid], dtype=np.float64)
    med = np.median(pts_arr, axis=0)
    dists = np.linalg.norm(pts_arr - med, axis=1)
    inlier_indices = np.flatnonzero(dists <= outlier_m)

    if len(inlier_indices) < 2:
        order = np.argsort(dists)
        i0, i1 = int(order[0]), int(order[1])
        if float(np.linalg.norm(pts_arr[i0] - pts_arr[i1])) <= outlier_m * 1.5:
            inlier_indices = np.array([i0, i1], dtype=np.intp)
        else:
            inlier_indices = np.array([i0], dtype=np.intp)

    inlier_pts = pts_arr[inlier_indices]
    inlier_confs = confs_arr[inlier_indices]
    fused_p = (
        np.sum(inlier_pts * inlier_confs[:, None], axis=0) / np.sum(inlier_confs)
    ).astype(np.float64)
    fused_c = float(np.clip(np.mean(inlier_confs), 0.0, 1.0))
    return (fused_p, fused_c)


def fuse_hybrid_joint(
    rgbd_points: list[tuple[np.ndarray, float]],
    rgb_views: list[tuple[CameraRigEntry, float, float, float]],
    max_reproj_px: float = 25.0,
    outlier_m: float = 0.35,
) -> tuple[np.ndarray, float] | None:
    """Fuse RGB-D 3D joint detections with RGB 2D multi-view observations."""
    valid_d = _filter_3d_points(rgbd_points)
    valid_r = _filter_rgb_views(rgb_views)

    if not valid_d and len(valid_r) < 2:
        return None
    if valid_d and not valid_r:
        return fuse_3d_points(valid_d, outlier_m=outlier_m)
    if not valid_d:
        return triangulate_dlt(valid_r, max_reproj_px=max_reproj_px)

    res_d = fuse_3d_points(valid_d, outlier_m=outlier_m)
    if len(valid_r) >= 2:
        res_r = triangulate_dlt(valid_r, max_reproj_px=max_reproj_px)
        if res_r is not None and res_d is not None:
            if float(np.linalg.norm(res_d[0] - res_r[0])) <= outlier_m:
                w_d = 0.7 * res_d[1]
                w_r = 0.3 * res_r[1]
                blended = ((w_d * res_d[0] + w_r * res_r[0]) / (w_d + w_r)).astype(
                    np.float64
                )
                conf = float(min(1.0, max(res_d[1], res_r[1])))
                return (blended, conf)
            if len(valid_d) == 1:
                reproj_metrics = _evaluate_views(res_d[0], valid_r)
                disagrees = any(
                    z <= 1e-3 or err > max_reproj_px for z, err in reproj_metrics
                )
                if disagrees:
                    return res_r
            return res_d
        return res_d if res_d is not None else res_r

    if res_d is not None:
        entry, u, v, _ = valid_r[0]
        origin, dir_unit = camera_ray_room(entry, u, v)
        dist = point_to_ray_distance(res_d[0], origin, dir_unit)
        if dist <= outlier_m:
            return (res_d[0], float(min(1.0, res_d[1] * 1.05)))
        return res_d

    return None
