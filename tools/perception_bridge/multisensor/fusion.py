"""Multi-camera time sync, person association, and 3D skeleton fusion pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np

try:
    from ..schema import JOINTS, validate_pose
    from ..tracking import PersonTracker
except ImportError:
    from schema import JOINTS, validate_pose
    from tracking import PersonTracker

from .rig_schema import CameraRigEntry, RoomRig
from .sensor_adapter import CameraObservation, PersonObservation
from .triangulation import (
    camera_ray_room,
    fuse_hybrid_joint,
    point_to_ray_distance,
    ray_to_ray_distance,
)

_CORE_JOINTS: tuple[str, ...] = (
    "pelvis",
    "neck",
    "head",
    "l_shoulder",
    "r_shoulder",
    "l_hip",
    "r_hip",
    "l_ankle",
    "r_ankle",
)

_NEUTRAL_OFFSETS: dict[str, tuple[float, float, float]] = {
    "pelvis": (0.0, 0.0, 0.0),
    "neck": (0.0, 0.40, 0.0),
    "head": (0.0, 0.57, 0.0),
    "l_shoulder": (-0.16, 0.35, 0.0),
    "r_shoulder": (0.16, 0.35, 0.0),
    "l_elbow": (-0.23, 0.15, 0.0),
    "r_elbow": (0.23, 0.15, 0.0),
    "l_wrist": (-0.25, 0.0, 0.0),
    "r_wrist": (0.25, 0.0, 0.0),
    "l_hip": (-0.10, 0.0, 0.0),
    "r_hip": (0.10, 0.0, 0.0),
    "l_knee": (-0.10, -0.30, 0.0),
    "r_knee": (0.10, -0.30, 0.0),
    "l_ankle": (-0.10, -0.65, 0.0),
    "r_ankle": (0.10, -0.65, 0.0),
}


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


@dataclass
class FusionConfig:
    """Configuration parameters for multi-camera time sync and pose fusion."""

    sync_window_ms: float = 40.0
    min_joint_confidence: float = 0.25
    max_reproj_px: float = 25.0
    association_gate_m: float = 0.65
    outlier_m: float = 0.35
    enable_smoothing: bool = True
    min_cutoff: float = 1.5
    beta: float = 1.0
    d_cutoff: float = 1.0
    max_persons: int = 10
    bounds_margin_m: float = 0.8

    def __post_init__(self) -> None:
        if not _is_finite_real(self.sync_window_ms) or float(self.sync_window_ms) < 0.0:
            raise ValueError("sync_window_ms must be finite and >= 0")
        self.sync_window_ms = float(self.sync_window_ms)

        if (
            not _is_finite_real(self.min_joint_confidence)
            or not (0.0 <= float(self.min_joint_confidence) <= 1.0)
        ):
            raise ValueError("min_joint_confidence must be in [0, 1]")
        self.min_joint_confidence = float(self.min_joint_confidence)

        for name in ("max_reproj_px", "association_gate_m", "outlier_m", "min_cutoff", "d_cutoff"):
            val = getattr(self, name)
            if not _is_finite_real(val) or float(val) <= 0.0:
                raise ValueError(f"{name} must be finite and > 0")
            setattr(self, name, float(val))

        if not _is_finite_real(self.beta) or float(self.beta) < 0.0:
            raise ValueError("beta must be finite and >= 0")
        self.beta = float(self.beta)

        if type(self.enable_smoothing) is not bool:
            raise ValueError("enable_smoothing must be a bool")

        if type(self.max_persons) is not int or not (1 <= self.max_persons <= 10):
            raise ValueError("max_persons must be an int in 1..10")

        if not _is_finite_real(self.bounds_margin_m):
            raise ValueError("bounds_margin_m must be finite")
        self.bounds_margin_m = float(self.bounds_margin_m)


class TimeSyncBuffer:
    """Keeps the latest CameraObservation per camera and collects synced frames."""

    def __init__(self, sync_window_ms: float = 40.0) -> None:
        if not _is_finite_real(sync_window_ms) or float(sync_window_ms) < 0.0:
            raise ValueError("sync_window_ms must be finite and >= 0")
        self.sync_window_ms = float(sync_window_ms)
        self._latest: dict[str, CameraObservation] = {}

    def push(self, obs: CameraObservation) -> None:
        """Store obs if it is the newest observation seen for its camera_id."""
        prev = self._latest.get(obs.camera_id)
        if prev is None or obs.timestamp_ns >= prev.timestamp_ns:
            self._latest[obs.camera_id] = obs

    def collect(self, ref_timestamp_ns: int | None = None) -> list[CameraObservation]:
        """Return observations within sync_window_ms of ref_timestamp_ns (or max ts)."""
        if not self._latest:
            return []
        if ref_timestamp_ns is None:
            ref_ns = max(obs.timestamp_ns for obs in self._latest.values())
        else:
            ref_ns = int(ref_timestamp_ns)
        window_ns = int(round(self.sync_window_ms * 1_000_000.0))
        return [
            self._latest[cam_id]
            for cam_id in sorted(self._latest)
            if abs(ref_ns - self._latest[cam_id].timestamp_ns) <= window_ns
        ]

    def clear(self) -> None:
        """Discard all buffered observations."""
        self._latest.clear()


@dataclass
class _PersonCluster:
    members: list[tuple[CameraRigEntry, PersonObservation]] = field(default_factory=list)
    anchors_3d: dict[str, np.ndarray] = field(default_factory=dict)
    rays: dict[str, list[tuple[np.ndarray, np.ndarray]]] = field(default_factory=dict)
    _rgbd_samples: dict[str, list[np.ndarray]] = field(default_factory=dict)

    def add_member(
        self,
        entry: CameraRigEntry,
        person: PersonObservation,
        pts_3d: dict[str, np.ndarray],
        rays_2d: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> None:
        self.members.append((entry, person))
        for joint_name, pt in pts_3d.items():
            samples = self._rgbd_samples.setdefault(joint_name, [])
            samples.append(pt)
            self.anchors_3d[joint_name] = np.mean(samples, axis=0)
        for joint_name, ray in rays_2d.items():
            ray_list = self.rays.setdefault(joint_name, [])
            ray_list.append(ray)
            if joint_name not in self.anchors_3d and len(ray_list) >= 2:
                _, midpoint = ray_to_ray_distance(
                    ray_list[0][0],
                    ray_list[0][1],
                    ray_list[1][0],
                    ray_list[1][1],
                )
                self.anchors_3d[joint_name] = midpoint


def _extract_core_features(
    entry: CameraRigEntry,
    person: PersonObservation,
    min_conf: float,
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
    pts_3d: dict[str, np.ndarray] = {}
    rays_2d: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    if entry.kind == "rgbd" and person.joints_3d_room is not None:
        for joint_name in _CORE_JOINTS:
            raw = person.joints_3d_room.get(joint_name)
            if raw is None or len(raw) != 4:
                continue
            x, y, z, conf = raw
            if (
                _is_finite_real(conf)
                and float(conf) >= min_conf
                and _is_finite_real(x)
                and _is_finite_real(y)
                and _is_finite_real(z)
            ):
                pts_3d[joint_name] = np.array([float(x), float(y), float(z)], dtype=np.float64)
        return pts_3d, rays_2d

    for joint_name in _CORE_JOINTS:
        raw2d = person.joints_2d.get(joint_name)
        if raw2d is None or len(raw2d) != 3:
            continue
        u, v, conf = raw2d
        if (
            _is_finite_real(conf)
            and float(conf) >= min_conf
            and _is_finite_real(u)
            and _is_finite_real(v)
            and entry.intrinsics.in_frame(float(u), float(v))
        ):
            rays_2d[joint_name] = camera_ray_room(entry, float(u), float(v))
    return pts_3d, rays_2d


def _count_valid_core_joints(
    entry: CameraRigEntry,
    obs: CameraObservation,
    min_conf: float,
) -> int:
    total = 0
    for person in obs.persons:
        pts_3d, rays_2d = _extract_core_features(entry, person, min_conf)
        total += len(pts_3d) if entry.kind == "rgbd" and person.joints_3d_room is not None else len(rays_2d)
    return total


def _cluster_candidate_cost(
    cluster: _PersonCluster,
    pts_3d: dict[str, np.ndarray],
    rays_2d: dict[str, tuple[np.ndarray, np.ndarray]],
    room_bounds: Any = None,
) -> float:
    if cluster.anchors_3d and pts_3d:
        shared = [j for j in _CORE_JOINTS if j in cluster.anchors_3d and j in pts_3d]
        if not shared:
            return math.inf
        return sum(float(np.linalg.norm(cluster.anchors_3d[j] - pts_3d[j])) for j in shared) / len(shared)

    if cluster.anchors_3d and rays_2d:
        shared = [j for j in _CORE_JOINTS if j in cluster.anchors_3d and j in rays_2d]
        if shared:
            return sum(
                point_to_ray_distance(cluster.anchors_3d[j], rays_2d[j][0], rays_2d[j][1])
                for j in shared
            ) / len(shared)
        if not cluster.rays:
            return math.inf

    if cluster.rays and rays_2d:
        shared = [j for j in _CORE_JOINTS if j in cluster.rays and j in rays_2d]
        if not shared:
            return math.inf
        total = 0.0
        for j in shared:
            o2, d2 = rays_2d[j]
            dists: list[float] = []
            for o1, d1 in cluster.rays[j]:
                dist, mid = ray_to_ray_distance(o1, d1, o2, d2)
                # Reject epipolar ghost intersections underground, above ceiling, or outside room.
                if float(mid[1]) < -0.15 or float(mid[1]) > 2.5:
                    return math.inf
                if room_bounds is not None and not room_bounds.contains(
                    float(mid[0]), float(mid[2]), margin=1.0
                ):
                    return math.inf
                dists.append(dist)
            total += sum(dists) / len(dists)
        return total / len(shared)

    if cluster.rays and pts_3d:
        shared = [j for j in _CORE_JOINTS if j in cluster.rays and j in pts_3d]
        if not shared:
            return math.inf
        total = 0.0
        for j in shared:
            dists = [point_to_ray_distance(pts_3d[j], o1, d1) for o1, d1 in cluster.rays[j]]
            total += sum(dists) / len(dists)
        return total / len(shared)

    return math.inf


def _solve_assignment(costs: list[list[float]], gate_m: float) -> list[int]:
    """Match rows (clusters) to cols (persons) maximizing count then minimizing cost."""
    n_rows = len(costs)
    n_cols = len(costs[0]) if n_rows > 0 else 0
    if n_rows == 0 or n_cols == 0:
        return [-1] * n_rows

    if n_rows <= 10 and n_cols <= 10:
        memo: dict[tuple[int, int], tuple[int, float, tuple[int, ...]]] = {}

        def dp(row: int, used: int) -> tuple[int, float, tuple[int, ...]]:
            state = (row, used)
            if state in memo:
                return memo[state]
            if row == n_rows:
                return (0, 0.0, ())
            cnt, total, tail = dp(row + 1, used)
            best = (cnt, total, (-1,) + tail)
            row_costs = costs[row]
            for col, dist in enumerate(row_costs):
                if (used & (1 << col)) or not math.isfinite(dist) or dist > gate_m:
                    continue
                sub_cnt, sub_total, sub_tail = dp(row + 1, used | (1 << col))
                cand = (sub_cnt + 1, sub_total + dist, (col,) + sub_tail)
                if (-cand[0], cand[1]) < (-best[0], best[1]):
                    best = cand
            memo[state] = best
            return best

        return list(dp(0, 0)[2])

    pairs: list[tuple[float, int, int]] = []
    for row in range(n_rows):
        for col in range(n_cols):
            dist = costs[row][col]
            if math.isfinite(dist) and dist <= gate_m:
                pairs.append((dist, row, col))
    pairs.sort(key=lambda item: item[0])

    assignment = [-1] * n_rows
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    for _, row, col in pairs:
        if row in used_rows or col in used_cols:
            continue
        assignment[row] = col
        used_rows.add(row)
        used_cols.add(col)
    return assignment


def associate_persons(
    rig: RoomRig,
    observations: list[CameraObservation],
    gate_m: float = 0.65,
    min_conf: float = 0.25,
) -> list[list[tuple[CameraRigEntry, PersonObservation]]]:
    """Associate per-camera person detections across cameras into physical person clusters."""
    if not _is_finite_real(gate_m) or float(gate_m) <= 0.0:
        raise ValueError("gate_m must be finite and > 0")
    if not _is_finite_real(min_conf) or not (0.0 <= float(min_conf) <= 1.0):
        raise ValueError("min_conf must be finite and in [0, 1]")

    gate = float(gate_m)
    conf_thresh = float(min_conf)
    enabled_map = {entry.camera_id: entry for entry in rig.enabled_cameras()}

    latest_by_cam: dict[str, CameraObservation] = {}
    for obs in observations:
        if obs.camera_id not in enabled_map:
            continue
        prev = latest_by_cam.get(obs.camera_id)
        if prev is None or obs.timestamp_ns >= prev.timestamp_ns:
            latest_by_cam[obs.camera_id] = obs

    ordered_cameras: list[tuple[int, int, str, CameraRigEntry, CameraObservation]] = []
    for cam_id, obs in latest_by_cam.items():
        if not obs.persons:
            continue
        entry = enabled_map[cam_id]
        valid_count = _count_valid_core_joints(entry, obs, conf_thresh)
        kind_rank = 0 if entry.kind == "rgbd" else 1
        ordered_cameras.append((kind_rank, -valid_count, cam_id, entry, obs))

    ordered_cameras.sort(key=lambda item: (item[0], item[1], item[2]))

    clusters: list[_PersonCluster] = []
    for _, _, _, entry, obs in ordered_cameras:
        features = [_extract_core_features(entry, person, conf_thresh) for person in obs.persons]

        if not clusters:
            for person, (pts_3d, rays_2d) in zip(obs.persons, features):
                cluster = _PersonCluster()
                cluster.add_member(entry, person, pts_3d, rays_2d)
                clusters.append(cluster)
            continue

        costs = [
            [
                _cluster_candidate_cost(cluster, pts_3d, rays_2d, room_bounds=rig.room_bounds)
                for pts_3d, rays_2d in features
            ]
            for cluster in clusters
        ]
        assignment = _solve_assignment(costs, gate)

        matched_cols: set[int] = set()
        for row_idx, col_idx in enumerate(assignment):
            if col_idx >= 0:
                matched_cols.add(col_idx)
                pts_3d, rays_2d = features[col_idx]
                clusters[row_idx].add_member(entry, obs.persons[col_idx], pts_3d, rays_2d)

        for col_idx, person in enumerate(obs.persons):
            if col_idx not in matched_cols:
                pts_3d, rays_2d = features[col_idx]
                cluster = _PersonCluster()
                cluster.add_member(entry, person, pts_3d, rays_2d)
                clusters.append(cluster)

    return [cluster.members for cluster in clusters]


class FusionPipeline:
    """Multi-camera time-sync, association, 3D fusion, and tracking pipeline."""

    def __init__(self, rig: RoomRig, config: FusionConfig | None = None) -> None:
        self.rig = rig
        self.config = config if config is not None else FusionConfig()
        self.tracker = PersonTracker(
            min_cutoff=self.config.min_cutoff,
            beta=self.config.beta,
            d_cutoff=self.config.d_cutoff,
        )
        self._frames_fused = 0
        self._last_camera_count = 0
        self._last_t: float | None = None
        self._source_tracks: dict[tuple[str, int, int, int], int] = {}

    def source_track(self, observation: CameraObservation, local_id: int) -> int | None:
        """Return the fused ID for this exact camera observation in the last pose."""
        key = observation.camera_id, observation.frame_index, observation.timestamp_ns, local_id
        return self._source_tracks.get(key)

    def _resolve_timestamp(self, max_ts_ns: int | None, timestamp_s: float | None) -> float:
        if timestamp_s is not None:
            if not _is_finite_real(timestamp_s) or float(timestamp_s) < 0.0:
                raise ValueError("timestamp_s must be finite and >= 0")
            t = float(timestamp_s)
        elif max_ts_ns is not None:
            t = max(0.0, float(max_ts_ns) * 1e-9)
        else:
            t = 0.0 if self._last_t is None else self._last_t + (1.0 / 30.0)

        if self._last_t is not None and t <= self._last_t:
            t = self._last_t + 1e-6
        self._last_t = t
        return t

    def fuse(
        self,
        observations: list[CameraObservation],
        timestamp_s: float | None = None,
    ) -> dict:
        """Fuse synchronised multi-camera observations into a validated pose packet."""
        enabled_ids = {entry.camera_id for entry in self.rig.enabled_cameras()}
        latest_enabled: dict[str, CameraObservation] = {}
        for obs in observations:
            if obs.camera_id not in enabled_ids:
                continue
            prev = latest_enabled.get(obs.camera_id)
            if prev is None or obs.timestamp_ns >= prev.timestamp_ns:
                latest_enabled[obs.camera_id] = obs

        enabled_obs = list(latest_enabled.values())
        if enabled_obs:
            max_ts_ns: int | None = max(obs.timestamp_ns for obs in enabled_obs)
            window_ns = int(round(self.config.sync_window_ms * 1_000_000.0))
            synced_obs = [
                obs for obs in enabled_obs if (max_ts_ns - obs.timestamp_ns) <= window_ns
            ]
        else:
            max_ts_ns = max((obs.timestamp_ns for obs in observations), default=None)
            synced_obs = []

        t = self._resolve_timestamp(max_ts_ns, timestamp_s)
        self._frames_fused += 1
        self._last_camera_count = len(synced_obs)

        clusters = (
            associate_persons(
                self.rig,
                synced_obs,
                gate_m=self.config.association_gate_m,
                min_conf=self.config.min_joint_confidence,
            )
            if synced_obs
            else []
        )

        candidates: list[tuple[dict[str, Any], list[tuple[CameraRigEntry, PersonObservation]]]] = []
        min_conf = self.config.min_joint_confidence
        for cluster in clusters:
            fused_joints: dict[str, tuple[np.ndarray, float]] = {}
            for joint_name in JOINTS:
                rgbd_points: list[tuple[np.ndarray, float]] = []
                rgb_views: list[tuple[CameraRigEntry, float, float, float]] = []
                for entry, person_obs in cluster:
                    if entry.kind == "rgbd" and person_obs.joints_3d_room is not None:
                        raw3d = person_obs.joints_3d_room.get(joint_name)
                        if raw3d is not None and len(raw3d) == 4:
                            x, y, z, c3 = raw3d
                            if (
                                _is_finite_real(c3)
                                and float(c3) >= min_conf
                                and _is_finite_real(x)
                                and _is_finite_real(y)
                                and _is_finite_real(z)
                            ):
                                rgbd_points.append(
                                    (
                                        np.array([float(x), float(y), float(z)], dtype=np.float64),
                                        float(c3),
                                    )
                                )
                    else:
                        raw2d = person_obs.joints_2d.get(joint_name)
                        if raw2d is not None and len(raw2d) == 3:
                            u, v, c2 = raw2d
                            if (
                                _is_finite_real(c2)
                                and float(c2) >= min_conf
                                and _is_finite_real(u)
                                and _is_finite_real(v)
                                and entry.intrinsics.in_frame(float(u), float(v))
                            ):
                                rgb_views.append((entry, float(u), float(v), float(c2)))

                res = fuse_hybrid_joint(
                    rgbd_points,
                    rgb_views,
                    max_reproj_px=self.config.max_reproj_px,
                    outlier_m=self.config.outlier_m,
                )
                if res is None:
                    continue
                xyz_arr = np.asarray(res[0], dtype=np.float64)
                jconf = float(res[1])
                if (
                    xyz_arr.shape != (3,)
                    or not np.all(np.isfinite(xyz_arr))
                    or np.any(np.abs(xyz_arr) > 10000.0)
                    or not math.isfinite(jconf)
                ):
                    continue
                fused_joints[joint_name] = (xyz_arr, max(0.0, min(1.0, jconf)))

            if len(fused_joints) < 3:
                continue

            if "pelvis" in fused_joints:
                pelvis_xyz, pelvis_conf = fused_joints["pelvis"]
            else:
                if "l_hip" in fused_joints and "r_hip" in fused_joints:
                    pelvis_xyz = 0.5 * (fused_joints["l_hip"][0] + fused_joints["r_hip"][0])
                else:
                    pelvis_xyz = np.mean([pt for pt, _ in fused_joints.values()], axis=0)
                pelvis_conf = 0.25

            if not self.rig.room_bounds.contains(
                float(pelvis_xyz[0]),
                float(pelvis_xyz[2]),
                margin=self.config.bounds_margin_m,
            ):
                continue

            joints_dict: dict[str, list[float]] = {}
            for joint_name in JOINTS:
                if joint_name in fused_joints:
                    pt, jconf = fused_joints[joint_name]
                    joints_dict[joint_name] = [
                        float(pt[0]),
                        float(pt[1]),
                        float(pt[2]),
                        float(jconf),
                    ]
                elif joint_name == "pelvis":
                    joints_dict["pelvis"] = [
                        float(pelvis_xyz[0]),
                        float(pelvis_xyz[1]),
                        float(pelvis_xyz[2]),
                        float(pelvis_conf),
                    ]
                else:
                    dx, dy, dz = _NEUTRAL_OFFSETS[joint_name]
                    joints_dict[joint_name] = [
                        float(pelvis_xyz[0] + dx),
                        float(pelvis_xyz[1] + dy),
                        float(pelvis_xyz[2] + dz),
                        0.0,
                    ]

            person_conf = sum(jconf for _, jconf in fused_joints.values()) / len(fused_joints)
            person_conf = max(0.0, min(1.0, float(person_conf)))
            candidates.append((
                {"id": 0, "confidence": person_conf, "joints": joints_dict}, cluster,
            ))

        candidates.sort(key=lambda candidate: candidate[0]["confidence"], reverse=True)
        selected = candidates[: self.config.max_persons]
        persons = [person for person, _ in selected]

        if persons:
            if self.config.enable_smoothing:
                self.tracker.update_poses(persons, t)
            else:
                ids = self.tracker.update(
                    [(p["joints"]["pelvis"][0], p["joints"]["pelvis"][2]) for p in persons],
                    t,
                )
                for person, pid in zip(persons, ids):
                    person["id"] = int(pid)
        else:
            self.tracker.update([], t)

        by_camera = {obs.camera_id: obs for obs in synced_obs}
        self._source_tracks = {}
        for person, members in selected:
            for entry, detection in members:
                source = by_camera[entry.camera_id]
                key = source.camera_id, source.frame_index, source.timestamp_ns, detection.local_id
                self._source_tracks[key] = person["id"]
        return validate_pose({"t": float(t), "persons": persons})

    def stats(self) -> dict[str, Any]:
        """Return pipeline fusion counters and tracker diagnostics."""
        return {
            "frames_fused": self._frames_fused,
            "last_camera_count": self._last_camera_count,
            "tracker": self.tracker.stats(),
        }
