"""Synthetic multi-camera rig, observations, and sensor adapter for tests."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

try:
    from ..fake_children import Children, HZ
    from ..schema import JOINTS, validate_pose
except ImportError:
    from fake_children import Children, HZ
    from schema import JOINTS, validate_pose

from .rig_schema import (
    CameraRigEntry,
    PinholeIntrinsics,
    RoomBounds,
    RoomRig,
    look_at_extrinsics,
)
from .sensor_adapter import (
    CameraObservation,
    PersonObservation,
    SensorAdapter,
    SensorFrame,
)

_DEFAULT_CAMERA_SPECS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("cam_front", (0.0, 2.0, 4.2)),
    ("cam_left", (-2.8, 2.0, 3.6)),
    ("cam_right", (2.8, 2.0, 3.6)),
    ("cam_high", (0.0, 2.9, 3.4)),
)


def default_kiosk_rig(
    camera_count: int = 2,
    kinds: list[str] | None = None,
) -> RoomRig:
    """Create a default 1..4 camera kiosk RoomRig looking into the play area."""
    if type(camera_count) is not int or not (1 <= camera_count <= 4):
        raise ValueError(f"camera_count must be an int in 1..4, got {camera_count!r}")
    if kinds is None:
        resolved_kinds = ["rgbd"] * camera_count
    else:
        if len(kinds) != camera_count:
            raise ValueError(
                f"kinds length ({len(kinds)}) must match camera_count ({camera_count})"
            )
        resolved_kinds = list(kinds)

    room_bounds = RoomBounds(-2.0, 2.0, 0.0, 3.0)
    target = (0.0, 0.9, 1.5)
    intrinsics = PinholeIntrinsics(
        width=1280,
        height=720,
        fx=700.0,
        fy=700.0,
        cx=640.0,
        cy=360.0,
    )
    cameras: list[CameraRigEntry] = []
    for idx in range(camera_count):
        cam_id, position = _DEFAULT_CAMERA_SPECS[idx]
        extrinsics = look_at_extrinsics(position, target)
        cameras.append(
            CameraRigEntry(
                camera_id=cam_id,
                kind=resolved_kinds[idx],
                intrinsics=intrinsics,
                extrinsics_room=extrinsics,
            )
        )
    return RoomRig(
        cameras=cameras,
        hero_camera_id="cam_front",
        room_bounds=room_bounds,
    )


@dataclass
class SyntheticNoiseConfig:
    """Noise and dropout model for SyntheticRigProducer."""

    pixel_sigma: float = 0.0
    depth_sigma_m: float = 0.0
    occlusion_prob: float = 0.0
    camera_drop_prob: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if not math.isfinite(self.pixel_sigma) or self.pixel_sigma < 0.0:
            raise ValueError("pixel_sigma must be finite and >= 0")
        if not math.isfinite(self.depth_sigma_m) or self.depth_sigma_m < 0.0:
            raise ValueError("depth_sigma_m must be finite and >= 0")
        if not math.isfinite(self.occlusion_prob) or not (0.0 <= self.occlusion_prob <= 1.0):
            raise ValueError("occlusion_prob must be in [0, 1]")
        if not math.isfinite(self.camera_drop_prob) or not (0.0 <= self.camera_drop_prob <= 1.0):
            raise ValueError("camera_drop_prob must be in [0, 1]")
        if type(self.seed) is not int:
            raise ValueError("seed must be an int")


class SyntheticRigProducer:
    """Projects synthetic Children ground-truth poses into a multi-camera RoomRig."""

    def __init__(
        self,
        rig: RoomRig,
        child_count: int = 4,
        noise: SyntheticNoiseConfig | None = None,
        child_seed: int = 417,
    ) -> None:
        self.rig = rig
        self.noise = noise if noise is not None else SyntheticNoiseConfig()
        self.children = Children(count=child_count, seed=child_seed)

    def step(self, frame_index: int) -> tuple[dict, list[CameraObservation]]:
        """Generate ground truth and per-camera observations for frame_index."""
        if type(frame_index) is not int or frame_index < 0:
            raise ValueError("frame_index must be a nonnegative int")

        gt = validate_pose(self.children.frame(frame_index))
        timestamp_ns = int(round(gt["t"] * 1_000_000_000))
        rng = np.random.default_rng(abs(self.noise.seed + frame_index * 1009))

        observations: list[CameraObservation] = []
        for entry in self.rig.enabled_cameras():
            if self.noise.camera_drop_prob > 0.0 and rng.random() < self.noise.camera_drop_prob:
                continue

            obs_persons: list[PersonObservation] = []
            for person in gt["persons"]:
                joints_2d: dict[str, tuple[float, float, float]] = {}
                joints_3d_room: dict[str, tuple[float, float, float, float]] | None = (
                    {} if entry.kind == "rgbd" else None
                )
                visible_uv: list[tuple[float, float]] = []
                confs: list[float] = []

                for joint_name in JOINTS:
                    jx, jy, jz, jconf = person["joints"][joint_name]
                    pt_room = np.array([jx, jy, jz], dtype=np.float64)
                    pt_cam = entry.room_to_camera(pt_room)
                    proj = entry.intrinsics.project(pt_cam)

                    occluded = (
                        self.noise.occlusion_prob > 0.0
                        and rng.random() < self.noise.occlusion_prob
                    )
                    if occluded or proj is None or not entry.intrinsics.in_frame(proj[0], proj[1]):
                        joints_2d[joint_name] = (0.0, 0.0, 0.0)
                        if joints_3d_room is not None:
                            joints_3d_room[joint_name] = (0.0, 0.0, 0.0, 0.0)
                        confs.append(0.0)
                        continue

                    u, v = proj
                    if self.noise.pixel_sigma > 0.0:
                        u = float(u + rng.normal(0.0, self.noise.pixel_sigma))
                        v = float(v + rng.normal(0.0, self.noise.pixel_sigma))
                    conf = float(jconf)
                    joints_2d[joint_name] = (float(u), float(v), conf)
                    visible_uv.append((float(u), float(v)))
                    confs.append(conf)

                    if joints_3d_room is not None:
                        depth_m = float(pt_cam[2])
                        if self.noise.depth_sigma_m > 0.0:
                            depth_m = max(
                                0.05,
                                depth_m + float(rng.normal(0.0, self.noise.depth_sigma_m)),
                            )
                        pt_cam_noisy = entry.intrinsics.unproject_depth(u, v, depth_m)
                        pt_room_noisy = entry.camera_to_room(pt_cam_noisy)
                        joints_3d_room[joint_name] = (
                            float(pt_room_noisy[0]),
                            float(pt_room_noisy[1]),
                            float(pt_room_noisy[2]),
                            conf,
                        )

                if visible_uv:
                    us = [p[0] for p in visible_uv]
                    vs = [p[1] for p in visible_uv]
                    bbox: tuple[float, float, float, float] | None = (
                        min(us),
                        min(vs),
                        max(us),
                        max(vs),
                    )
                else:
                    bbox = None

                person_conf = (
                    float(person["confidence"]) * (sum(confs) / len(confs))
                    if confs
                    else 0.0
                )
                obs_persons.append(
                    PersonObservation(
                        local_id=int(person["id"]),
                        confidence=person_conf,
                        joints_2d=joints_2d,
                        joints_3d_room=joints_3d_room,
                        bbox=bbox,
                    )
                )

            observations.append(
                CameraObservation(
                    camera_id=entry.camera_id,
                    timestamp_ns=timestamp_ns,
                    frame_index=frame_index,
                    kind=entry.kind,
                    persons=obs_persons,
                )
            )

        return (gt, observations)


class SyntheticSensorAdapter(SensorAdapter):
    """Deterministic synthetic SensorAdapter for unit and integration tests."""

    def __init__(
        self,
        entry: CameraRigEntry,
        fps: int = 30,
        max_frames: int | None = None,
        allocate_arrays: bool = False,
    ) -> None:
        if type(fps) is not int or fps <= 0:
            raise ValueError("fps must be a positive int")
        if max_frames is not None and (type(max_frames) is not int or max_frames < 0):
            raise ValueError("max_frames must be None or a nonnegative int")
        self._entry = entry
        self._fps = fps
        self._max_frames = max_frames
        self._allocate_arrays = allocate_arrays
        self._opened = False
        self._frame_index = 0

    @property
    def camera_id(self) -> str:
        return self._entry.camera_id

    @property
    def kind(self) -> str:
        return self._entry.kind

    def open(self) -> None:
        self._opened = True
        self._frame_index = 0

    def read(self) -> SensorFrame | None:
        if not self._opened:
            raise RuntimeError("SyntheticSensorAdapter must be opened before read()")
        if self._max_frames is not None and self._frame_index >= self._max_frames:
            return None

        idx = self._frame_index
        self._frame_index += 1
        timestamp_ns = int(round((idx / self._fps) * 1_000_000_000))

        rgb: np.ndarray | None = None
        depth_m: np.ndarray | None = None
        if self._allocate_arrays:
            h = self._entry.intrinsics.height
            w = self._entry.intrinsics.width
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            if self._entry.kind == "rgbd":
                depth_m = np.full((h, w), 2.0, dtype=np.float32)

        return SensorFrame(
            camera_id=self._entry.camera_id,
            timestamp_ns=timestamp_ns,
            frame_index=idx,
            intrinsics=self._entry.intrinsics,
            extrinsics_room=self._entry.extrinsics_room,
            rgb=rgb,
            depth_m=depth_m,
        )

    def close(self) -> None:
        self._opened = False
