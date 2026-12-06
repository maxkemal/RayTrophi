"""Multi-sensor camera extrinsics calibration and ChArUco detection utilities.

Coordinate conventions match :mod:`rig_schema`:
- Camera space: ``+X`` right, ``+Y`` down, ``+Z`` forward.
- Room space: ``+X`` right, ``+Y`` up, ``+Z`` forward.
- ``extrinsics_room``: ``4x4`` ``SE(3)`` matrix mapping camera -> room.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .rig_schema import CameraRigEntry, PinholeIntrinsics, RoomBounds, RoomRig


def _skew(vec: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric matrix [vec]_x for a 3-vector."""
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def rodrigues_to_matrix(rvec: np.ndarray) -> np.ndarray:
    """Convert an axis-angle 3-vector into a (3, 3) SO(3) rotation matrix."""
    r = np.asarray(rvec, dtype=np.float64)
    if r.shape != (3,):
        raise ValueError(f"rvec must have shape (3,), got {r.shape}")
    if not np.all(np.isfinite(r)):
        raise ValueError("rvec must contain only finite values")

    theta = float(np.linalg.norm(r))
    K = _skew(r)
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64) + K

    K_unit = K / theta
    sin_t = math.sin(theta)
    one_minus_cos = 2.0 * (math.sin(0.5 * theta) ** 2)
    return (
        np.eye(3, dtype=np.float64)
        + sin_t * K_unit
        + one_minus_cos * (K_unit @ K_unit)
    )


def matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """Convert a (3, 3) SO(3) rotation matrix into an axis-angle 3-vector."""
    mat = np.asarray(R, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError(f"R must have shape (3, 3), got {mat.shape}")
    if not np.all(np.isfinite(mat)):
        raise ValueError("R must contain only finite values")
    if not np.allclose(mat.T @ mat, np.eye(3), atol=1e-3):
        raise ValueError("R must be orthonormal")
    if not np.isclose(np.linalg.det(mat), 1.0, atol=1e-3):
        raise ValueError("R must have determinant +1")

    skew_vec = np.array(
        [
            mat[2, 1] - mat[1, 2],
            mat[0, 2] - mat[2, 0],
            mat[1, 0] - mat[0, 1],
        ],
        dtype=np.float64,
    )
    sin_theta = 0.5 * float(np.linalg.norm(skew_vec))
    cos_theta = max(-1.0, min(1.0, 0.5 * (float(np.trace(mat)) - 1.0)))
    theta = math.atan2(sin_theta, cos_theta)

    if theta < 1e-12:
        return 0.5 * skew_vec

    if theta > math.pi - 1e-4:
        sym = 0.5 * (mat + mat.T)
        _, eigvecs = np.linalg.eigh(sym)
        axis = eigvecs[:, 2].astype(np.float64)
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm > 0.0:
            axis = axis / axis_norm
        if sin_theta > 1e-12 and float(np.dot(axis, skew_vec)) < 0.0:
            axis = -axis
        return theta * axis

    return (theta / (2.0 * sin_theta)) * skew_vec


def _normalize_points_2d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Hartley-normalized 2D points (N, 2) and 3x3 similarity transform."""
    mean = np.mean(pts, axis=0)
    shifted = pts - mean
    rms = float(np.sqrt(np.mean(np.sum(shifted * shifted, axis=1))))
    scale = math.sqrt(2.0) / rms if rms > 1e-12 else 1.0
    T = np.array(
        [
            [scale, 0.0, -scale * float(mean[0])],
            [0.0, scale, -scale * float(mean[1])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    normed = shifted * scale
    return normed, T


def _normalize_points_3d(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Hartley-normalized 3D points (N, 3) and 4x4 similarity transform."""
    mean = np.mean(pts, axis=0)
    shifted = pts - mean
    rms = float(np.sqrt(np.mean(np.sum(shifted * shifted, axis=1))))
    scale = math.sqrt(3.0) / rms if rms > 1e-12 else 1.0
    T = np.array(
        [
            [scale, 0.0, 0.0, -scale * float(mean[0])],
            [0.0, scale, 0.0, -scale * float(mean[1])],
            [0.0, 0.0, scale, -scale * float(mean[2])],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    normed = shifted * scale
    return normed, T


def _project_to_so3(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project a 3x3 matrix onto SO(3) via SVD, returning (R_so3, singular_values)."""
    U, svals, Vt = np.linalg.svd(mat)
    R = U @ Vt
    if float(np.linalg.det(R)) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R.astype(np.float64), svals.astype(np.float64)


def _init_coplanar_homography(
    pts_room: np.ndarray,
    norm_cam: np.ndarray,
    origin: np.ndarray,
    Vt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize room->camera (R_rc, t_rc) via planar 2D homography."""
    e1 = Vt[0]
    e2 = Vt[1]
    n = np.cross(e1, e2)
    n_norm = float(np.linalg.norm(n))
    if n_norm <= 1e-12:
        raise ValueError("degenerate planar basis")
    n = n / n_norm
    B = np.column_stack((e1, e2, n))  # det == +1

    centered = pts_room - origin
    uv_plane = np.column_stack((centered @ e1, centered @ e2))

    uv_n, T_plane = _normalize_points_2d(uv_plane)
    cam_n, T_cam = _normalize_points_2d(norm_cam)

    N = pts_room.shape[0]
    A = np.zeros((2 * N, 9), dtype=np.float64)
    u_p = uv_n[:, 0]
    v_p = uv_n[:, 1]
    x_c = cam_n[:, 0]
    y_c = cam_n[:, 1]

    A[0::2, 0] = u_p
    A[0::2, 1] = v_p
    A[0::2, 2] = 1.0
    A[0::2, 6] = -x_c * u_p
    A[0::2, 7] = -x_c * v_p
    A[0::2, 8] = -x_c

    A[1::2, 3] = u_p
    A[1::2, 4] = v_p
    A[1::2, 5] = 1.0
    A[1::2, 6] = -y_c * u_p
    A[1::2, 7] = -y_c * v_p
    A[1::2, 8] = -y_c

    _, _, Vt_h = np.linalg.svd(A, full_matrices=True)
    H_norm = Vt_h[-1].reshape(3, 3)
    H = np.linalg.inv(T_cam) @ H_norm @ T_plane

    h1 = H[:, 0]
    h2 = H[:, 1]
    s = 0.5 * (float(np.linalg.norm(h1)) + float(np.linalg.norm(h2)))
    if s <= 1e-12:
        raise ValueError("degenerate homography scale")

    if H[2, 2] / s <= 0.0:
        H = -H
        h1 = H[:, 0]
        h2 = H[:, 1]

    r1 = h1 / s
    r2 = h2 / s
    r3 = np.cross(r1, r2)
    R_local, _ = _project_to_so3(np.column_stack((r1, r2, r3)))
    t_local = H[:, 2] / s

    R_rc = R_local @ B.T
    t_rc = t_local - R_rc @ origin
    return R_rc, t_rc


def _init_dlt_3d(
    pts_room: np.ndarray,
    norm_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize room->camera (R_rc, t_rc) via normalized 3D-to-2D DLT."""
    pts_n, T_room = _normalize_points_3d(pts_room)
    cam_n, T_cam = _normalize_points_2d(norm_cam)

    N = pts_room.shape[0]
    A = np.zeros((2 * N, 12), dtype=np.float64)
    X = pts_n[:, 0]
    Y = pts_n[:, 1]
    Z = pts_n[:, 2]
    x = cam_n[:, 0]
    y = cam_n[:, 1]

    A[0::2, 0] = X
    A[0::2, 1] = Y
    A[0::2, 2] = Z
    A[0::2, 3] = 1.0
    A[0::2, 8] = -x * X
    A[0::2, 9] = -x * Y
    A[0::2, 10] = -x * Z
    A[0::2, 11] = -x

    A[1::2, 4] = X
    A[1::2, 5] = Y
    A[1::2, 6] = Z
    A[1::2, 7] = 1.0
    A[1::2, 8] = -y * X
    A[1::2, 9] = -y * Y
    A[1::2, 10] = -y * Z
    A[1::2, 11] = -y

    _, _, Vt_m = np.linalg.svd(A, full_matrices=True)
    M_norm = Vt_m[-1].reshape(3, 4)
    M = np.linalg.inv(T_cam) @ M_norm @ T_room

    depths_raw = pts_room @ M[2, :3] + M[2, 3]
    if float(np.mean(depths_raw)) < 0.0:
        M = -M

    R_raw = M[:, :3]
    t_raw = M[:, 3]
    R_rc, svals = _project_to_so3(R_raw)
    scale = float(np.mean(svals))
    if scale <= 1e-12:
        raise ValueError("degenerate 3D DLT rotation scale")
    t_rc = t_raw / scale
    return R_rc, t_rc


def calibrate_camera_from_correspondences(
    points_room_3d: np.ndarray,
    pixels_2d: np.ndarray,
    intrinsics: PinholeIntrinsics,
    max_iters: int = 40,
) -> tuple[np.ndarray, float]:
    """Calibrate camera->room SE(3) extrinsics from 3D-2D correspondences.

    Returns ``(extrinsics_room, rmse_px)`` where ``extrinsics_room`` is the
    ``4x4`` camera-to-room transform and ``rmse_px`` is the RMS reprojection
    error in pixels.
    """
    pts = np.asarray(points_room_3d, dtype=np.float64)
    px = np.asarray(pixels_2d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points_room_3d must have shape (N, 3), got {pts.shape}")
    if px.ndim != 2 or px.shape != (pts.shape[0], 2):
        raise ValueError(
            f"pixels_2d must have shape ({pts.shape[0]}, 2), got {px.shape}"
        )
    if not np.all(np.isfinite(pts)):
        raise ValueError("points_room_3d must contain only finite values")
    if not np.all(np.isfinite(px)):
        raise ValueError("pixels_2d must contain only finite values")
    if not isinstance(intrinsics, PinholeIntrinsics):
        raise ValueError("intrinsics must be a PinholeIntrinsics instance")
    if type(max_iters) is not int or max_iters < 0:
        raise ValueError("max_iters must be a non-negative int")

    N = pts.shape[0]
    if N < 4:
        raise ValueError(f"at least 4 correspondences are required, got {N}")

    origin = np.mean(pts, axis=0)
    centered = pts - origin
    _, svals, Vt = np.linalg.svd(centered, full_matrices=False)
    if svals[0] <= 1e-9 or svals[1] <= 1e-6 * max(1.0, float(svals[0])):
        raise ValueError("points_room_3d must not be collinear")

    is_coplanar = float(svals[2]) <= 1e-3 * float(svals[0])
    if not is_coplanar and N < 6:
        raise ValueError(
            f"non-coplanar calibration requires at least 6 correspondences, got {N}"
        )

    norm_cam = np.column_stack(
        (
            (px[:, 0] - intrinsics.cx) / intrinsics.fx,
            (px[:, 1] - intrinsics.cy) / intrinsics.fy,
        )
    )

    if is_coplanar:
        R_rc, t_rc = _init_coplanar_homography(pts, norm_cam, origin, Vt)
    else:
        R_rc, t_rc = _init_dlt_3d(pts, norm_cam)

    rvec0 = matrix_to_rodrigues(R_rc)
    p = np.concatenate((rvec0, t_rc)).astype(np.float64)

    pts_T = pts.T  # (3, N)

    def _project_residuals(params: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        R_curr = rodrigues_to_matrix(params[:3])
        t_curr = params[3:6]
        cam_pts = (R_curr @ pts_T) + t_curr[:, None]
        z = cam_pts[2, :]
        if np.any(z <= 1e-6):
            return None
        u_hat = intrinsics.fx * (cam_pts[0, :] / z) + intrinsics.cx
        v_hat = intrinsics.fy * (cam_pts[1, :] / z) + intrinsics.cy
        res = np.empty(2 * N, dtype=np.float64)
        res[0::2] = u_hat - px[:, 0]
        res[1::2] = v_hat - px[:, 1]
        return res, z

    initial = _project_residuals(p)
    if initial is None:
        raise ValueError("initial camera pose places correspondences behind camera")
    r, _ = initial
    sse = float(np.dot(r, r))

    lam = 1e-3
    eps = 1e-6
    for _ in range(max_iters):
        J = np.zeros((2 * N, 6), dtype=np.float64)
        valid_jac = True
        for j in range(6):
            dp = np.zeros(6, dtype=np.float64)
            dp[j] = eps
            plus = _project_residuals(p + dp)
            minus = _project_residuals(p - dp)
            if plus is None or minus is None:
                valid_jac = False
                break
            J[:, j] = (plus[0] - minus[0]) / (2.0 * eps)

        if not valid_jac:
            break

        JTJ = J.T @ J
        g = J.T @ r
        damping = np.diag(np.diag(JTJ) + 1e-6)
        A = JTJ + lam * damping
        try:
            delta = np.linalg.solve(A, -g)
        except np.linalg.LinAlgError:
            delta, _, _, _ = np.linalg.lstsq(A, -g, rcond=None)

        if float(np.linalg.norm(delta)) < 1e-9:
            break

        trial = _project_residuals(p + delta)
        if trial is not None:
            r_new, _ = trial
            sse_new = float(np.dot(r_new, r_new))
            if sse_new < sse:
                p = p + delta
                r = r_new
                sse = sse_new
                lam = max(lam * 0.5, 1e-12)
                continue

        lam *= 4.0
        if lam > 1e12:
            break

    R_rc_final = rodrigues_to_matrix(p[:3])
    t_rc_final = p[3:6]

    cam_final = (R_rc_final @ pts_T) + t_rc_final[:, None]
    z_final = cam_final[2, :]
    if np.any(z_final <= 1e-6):
        raise ValueError("final calibrated camera pose places points behind camera")

    u_final = intrinsics.fx * (cam_final[0, :] / z_final) + intrinsics.cx
    v_final = intrinsics.fy * (cam_final[1, :] / z_final) + intrinsics.cy
    rmse_px = math.sqrt(
        float(np.mean((u_final - px[:, 0]) ** 2 + (v_final - px[:, 1]) ** 2))
    )

    R_cr = R_rc_final.T
    t_cr = -(R_cr @ t_rc_final)
    extrinsics_room = np.eye(4, dtype=np.float64)
    extrinsics_room[:3, :3] = R_cr
    extrinsics_room[:3, 3] = t_cr
    return extrinsics_room, rmse_px


def calibrate_rig_from_observations(
    camera_specs: list[dict[str, Any]],
    correspondences_by_cam: dict[str, tuple[np.ndarray, np.ndarray]],
    hero_camera_id: str,
    room_bounds: RoomBounds,
) -> tuple[RoomRig, dict[str, float]]:
    """Calibrate every camera in a room rig from 3D-2D correspondences."""
    if not camera_specs:
        raise ValueError("camera_specs must not be empty")

    entries: list[CameraRigEntry] = []
    rmse_by_cam: dict[str, float] = {}

    for spec in camera_specs:
        camera_id = spec["camera_id"]
        if camera_id not in correspondences_by_cam:
            raise KeyError(f"missing correspondences for camera {camera_id!r}")
        pts_3d, pixels_2d = correspondences_by_cam[camera_id]
        intrinsics = spec["intrinsics"]
        if isinstance(intrinsics, dict):
            intrinsics = PinholeIntrinsics.from_dict(intrinsics)

        extrinsics_room, rmse_px = calibrate_camera_from_correspondences(
            pts_3d,
            pixels_2d,
            intrinsics,
        )
        entries.append(
            CameraRigEntry(
                camera_id=camera_id,
                kind=spec["kind"],
                intrinsics=intrinsics,
                extrinsics_room=extrinsics_room,
                rotation_deg=spec.get("rotation_deg", 0),
                enabled=spec.get("enabled", True),
            )
        )
        rmse_by_cam[camera_id] = rmse_px

    rig = RoomRig(
        cameras=entries,
        hero_camera_id=hero_camera_id,
        room_bounds=room_bounds,
    )
    return rig, rmse_by_cam


def detect_charuco_corners(
    image_rgb: np.ndarray,
    squares_x: int = 5,
    squares_y: int = 7,
    square_length_m: float = 0.04,
    marker_length_m: float = 0.03,
    dictionary_name: str = "DICT_4X4_50",
) -> tuple[np.ndarray, np.ndarray]:
    """Detect ChArUco board corners in an RGB image, returning (board_pts_3d, pixels_2d)."""
    import cv2

    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco is required for ChArUco detection")

    img = np.asarray(image_rgb)
    if img.ndim == 2:
        gray = img
    elif img.ndim == 3 and img.shape[2] >= 3:
        gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError(f"image_rgb must be 2D or 3D RGB image, got shape {img.shape}")

    dict_id = getattr(cv2.aruco, dictionary_name, None)
    if dict_id is None:
        raise ValueError(f"unknown ArUco dictionary {dictionary_name!r}")
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)

    if hasattr(cv2.aruco, "CharucoDetector") and hasattr(cv2.aruco, "CharucoBoard"):
        board = cv2.aruco.CharucoBoard(
            (int(squares_x), int(squares_y)),
            float(square_length_m),
            float(marker_length_m),
            aruco_dict,
        )
        detector = cv2.aruco.CharucoDetector(board)
        charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)
    else:
        board = cv2.aruco.CharucoBoard_create(
            int(squares_x),
            int(squares_y),
            float(square_length_m),
            float(marker_length_m),
            aruco_dict,
        )
        params = (
            cv2.aruco.DetectorParameters_create()
            if hasattr(cv2.aruco, "DetectorParameters_create")
            else cv2.aruco.DetectorParameters()
        )
        marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(
            gray, aruco_dict, parameters=params
        )
        if marker_ids is None or len(marker_ids) == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 2), dtype=np.float64),
            )
        _, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            marker_corners, marker_ids, gray, board
        )

    if charuco_corners is None or charuco_ids is None or len(charuco_ids) == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 2), dtype=np.float64),
        )

    all_corners = (
        board.getChessboardCorners()
        if hasattr(board, "getChessboardCorners")
        else board.chessboardCorners
    )
    ids = np.asarray(charuco_ids, dtype=np.int64).ravel()
    board_points_3d = np.asarray(all_corners, dtype=np.float64)[ids].reshape(-1, 3)
    pixels_2d = np.asarray(charuco_corners, dtype=np.float64).reshape(-1, 2)
    return board_points_3d, pixels_2d
