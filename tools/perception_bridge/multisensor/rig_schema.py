"""Multi-sensor room rig schema and pinhole geometry utilities.

Coordinate conventions
----------------------
- Camera space: standard OpenCV / pinhole coordinates in metres:
  ``+X`` right, ``+Y`` down, ``+Z`` forward (optical axis away from camera).
- Room space: right-handed world coordinates in metres:
  ``+X`` right, ``+Y`` up, ``+Z`` forward / toward the front camera.
- Extrinsics (``extrinsics_room``): rigid ``SE(3)`` transform ``4x4`` mapping
  points from camera space to room space (``p_room = R @ p_cam + t``).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

SCHEMA_VERSION = "room_rig.v1"
VALID_KINDS = ("rgb", "rgbd")
VALID_ROTATIONS_DEG = (0, 90, 180, 270)


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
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


@dataclass
class PinholeIntrinsics:
    """Pinhole camera intrinsics with optional radial/tangential distortion."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if type(self.width) is not int or self.width <= 0:
            raise ValueError("width must be a positive int")
        if type(self.height) is not int or self.height <= 0:
            raise ValueError("height must be a positive int")
        for name in ("fx", "fy", "cx", "cy"):
            val = getattr(self, name)
            if not _is_finite_real(val):
                raise ValueError(f"{name} must be a finite float")
            setattr(self, name, float(val))
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("fx and fy must be > 0")
        coeffs = []
        for coeff in self.dist_coeffs:
            if not _is_finite_real(coeff):
                raise ValueError("dist_coeffs must contain only finite floats")
            coeffs.append(float(coeff))
        self.dist_coeffs = tuple(coeffs)

    def project(self, point_cam: Any) -> tuple[float, float] | None:
        """Project a 3D camera-space point to pixel (u, v), or None if behind camera."""
        pt = _as_vec3(point_cam, "point_cam")
        z = float(pt[2])
        if z <= 1e-6:
            return None
        u = self.fx * (float(pt[0]) / z) + self.cx
        v = self.fy * (float(pt[1]) / z) + self.cy
        return (u, v)

    def unproject_ray(self, u: float, v: float) -> np.ndarray:
        """Return unit direction vector (3,) in camera space for pixel (u, v)."""
        if not (_is_finite_real(u) and _is_finite_real(v)):
            raise ValueError("u and v must be finite")
        ray = np.array(
            [(float(u) - self.cx) / self.fx, (float(v) - self.cy) / self.fy, 1.0],
            dtype=np.float64,
        )
        return ray / np.linalg.norm(ray)

    def unproject_depth(self, u: float, v: float, depth_m: float) -> np.ndarray:
        """Unproject pixel (u, v) and metric depth (Z > 0) to 3D camera-space point."""
        if not (_is_finite_real(u) and _is_finite_real(v)):
            raise ValueError("u and v must be finite")
        if not _is_finite_real(depth_m) or float(depth_m) <= 0.0:
            raise ValueError("depth_m must be finite and > 0")
        d = float(depth_m)
        return np.array(
            [
                (float(u) - self.cx) / self.fx * d,
                (float(v) - self.cy) / self.fy * d,
                d,
            ],
            dtype=np.float64,
        )

    def in_frame(self, u: float, v: float) -> bool:
        """Return True when (u, v) falls within [0, width) x [0, height)."""
        if not (_is_finite_real(u) and _is_finite_real(v)):
            return False
        uf = float(u)
        vf = float(v)
        return 0.0 <= uf < self.width and 0.0 <= vf < self.height

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "dist_coeffs": list(self.dist_coeffs),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PinholeIntrinsics:
        return cls(
            width=data["width"],
            height=data["height"],
            fx=data["fx"],
            fy=data["fy"],
            cx=data["cx"],
            cy=data["cy"],
            dist_coeffs=tuple(data.get("dist_coeffs", ())),
        )


@dataclass
class CameraRigEntry:
    """Single camera configuration in a room rig."""

    camera_id: str
    kind: str
    intrinsics: PinholeIntrinsics
    extrinsics_room: np.ndarray
    rotation_deg: int = 0
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not self.camera_id.strip():
            raise ValueError("camera_id must be a non-empty string")
        if self.kind not in VALID_KINDS:
            raise ValueError(f"kind must be one of {VALID_KINDS}, got {self.kind!r}")
        if not isinstance(self.intrinsics, PinholeIntrinsics):
            raise ValueError("intrinsics must be a PinholeIntrinsics instance")
        if type(self.rotation_deg) is not int or self.rotation_deg not in VALID_ROTATIONS_DEG:
            raise ValueError(f"rotation_deg must be one of {VALID_ROTATIONS_DEG}")
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a bool")

        T = np.array(self.extrinsics_room, dtype=np.float64, copy=True)
        if T.shape != (4, 4):
            raise ValueError(f"extrinsics_room must have shape (4, 4), got {T.shape}")
        if not np.all(np.isfinite(T)):
            raise ValueError("extrinsics_room must contain only finite values")
        R = T[:3, :3]
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-4):
            raise ValueError("extrinsics_room rotation block must be orthonormal")
        if not np.isclose(np.linalg.det(R), 1.0, atol=1e-4):
            raise ValueError("extrinsics_room rotation block must have determinant +1")
        if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
            raise ValueError("extrinsics_room bottom row must be [0, 0, 0, 1]")
        self.extrinsics_room = T

    def room_to_camera_matrix(self) -> np.ndarray:
        """Return exact rigid SE(3) inverse mapping room space -> camera space."""
        R = self.extrinsics_room[:3, :3]
        t = self.extrinsics_room[:3, 3]
        inv = np.eye(4, dtype=np.float64)
        inv[:3, :3] = R.T
        inv[:3, 3] = -(R.T @ t)
        return inv

    def camera_to_room(self, pt_cam: Any) -> np.ndarray:
        """Transform a 3D point from camera space to room space."""
        pt = _as_vec3(pt_cam, "pt_cam")
        R = self.extrinsics_room[:3, :3]
        t = self.extrinsics_room[:3, 3]
        return (R @ pt + t).astype(np.float64)

    def room_to_camera(self, pt_room: Any) -> np.ndarray:
        """Transform a 3D point from room space to camera space."""
        pt = _as_vec3(pt_room, "pt_room")
        R = self.extrinsics_room[:3, :3]
        t = self.extrinsics_room[:3, 3]
        return (R.T @ (pt - t)).astype(np.float64)

    def camera_center_room(self) -> np.ndarray:
        """Return the camera optical centre in room coordinates, shape (3,)."""
        return self.extrinsics_room[:3, 3].copy()

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "kind": self.kind,
            "intrinsics": self.intrinsics.to_dict(),
            "extrinsics_room": self.extrinsics_room.tolist(),
            "rotation_deg": self.rotation_deg,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraRigEntry:
        return cls(
            camera_id=data["camera_id"],
            kind=data["kind"],
            intrinsics=PinholeIntrinsics.from_dict(data["intrinsics"]),
            extrinsics_room=np.asarray(data["extrinsics_room"], dtype=np.float64),
            rotation_deg=data.get("rotation_deg", 0),
            enabled=data.get("enabled", True),
        )


@dataclass
class RoomBounds:
    """Axis-aligned play-area bounds in room XZ metres."""

    min_x: float
    max_x: float
    min_z: float
    max_z: float

    def __post_init__(self) -> None:
        for name in ("min_x", "max_x", "min_z", "max_z"):
            val = getattr(self, name)
            if not _is_finite_real(val):
                raise ValueError(f"{name} must be a finite float")
            setattr(self, name, float(val))
        if self.min_x >= self.max_x:
            raise ValueError("min_x must be < max_x")
        if self.min_z >= self.max_z:
            raise ValueError("min_z must be < max_z")

    def contains(self, x: float, z: float, margin: float = 0.5) -> bool:
        """Return True if (x, z) lies inside room bounds expanded by margin."""
        if not (_is_finite_real(x) and _is_finite_real(z) and _is_finite_real(margin)):
            return False
        xf = float(x)
        zf = float(z)
        mf = float(margin)
        return (
            self.min_x - mf <= xf <= self.max_x + mf
            and self.min_z - mf <= zf <= self.max_z + mf
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "min_x": self.min_x,
            "max_x": self.max_x,
            "min_z": self.min_z,
            "max_z": self.max_z,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoomBounds:
        return cls(
            min_x=data["min_x"],
            max_x=data["max_x"],
            min_z=data["min_z"],
            max_z=data["max_z"],
        )


@dataclass
class RoomRig:
    """Complete multi-camera room calibration rig (1..4 cameras)."""

    cameras: list[CameraRigEntry]
    hero_camera_id: str
    room_bounds: RoomBounds
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version!r}")
        if not isinstance(self.cameras, list):
            self.cameras = list(self.cameras)
        if not (1 <= len(self.cameras) <= 4):
            raise ValueError(f"RoomRig requires 1..4 cameras, got {len(self.cameras)}")
        seen_ids: set[str] = set()
        for entry in self.cameras:
            if not isinstance(entry, CameraRigEntry):
                raise ValueError("cameras must contain CameraRigEntry instances")
            if entry.camera_id in seen_ids:
                raise ValueError(f"duplicate camera_id {entry.camera_id!r}")
            seen_ids.add(entry.camera_id)
        if self.hero_camera_id not in seen_ids:
            raise ValueError(f"hero_camera_id {self.hero_camera_id!r} not found in cameras")
        if not isinstance(self.room_bounds, RoomBounds):
            raise ValueError("room_bounds must be a RoomBounds instance")

    def camera(self, camera_id: str) -> CameraRigEntry:
        """Look up a camera entry by ID, raising KeyError if absent."""
        for entry in self.cameras:
            if entry.camera_id == camera_id:
                return entry
        raise KeyError(camera_id)

    def hero_camera(self) -> CameraRigEntry:
        """Return the designated hero camera entry."""
        return self.camera(self.hero_camera_id)

    def enabled_cameras(self) -> list[CameraRigEntry]:
        """Return enabled camera entries in rig order."""
        return [entry for entry in self.cameras if entry.enabled]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "hero_camera_id": self.hero_camera_id,
            "room_bounds": self.room_bounds.to_dict(),
            "cameras": [entry.to_dict() for entry in self.cameras],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoomRig:
        return cls(
            cameras=[CameraRigEntry.from_dict(item) for item in data["cameras"]],
            hero_camera_id=data["hero_camera_id"],
            room_bounds=RoomBounds.from_dict(data["room_bounds"]),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
        )

    def save_json(self, path: str | Path) -> None:
        """Write rig configuration as formatted JSON."""
        destination = Path(path)
        contents = json.dumps(self.to_dict(), indent=2, allow_nan=False)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=destination.parent, delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(contents)
            temporary_path.replace(destination)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @classmethod
    def load_json(cls, path: str | Path) -> RoomRig:
        """Load rig configuration from a JSON file."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def look_at_extrinsics(
    position_room: Any,
    target_room: Any,
    up_room: Any = (0.0, 1.0, 0.0),
) -> np.ndarray:
    """Build a 4x4 camera->room SE(3) matrix looking from position_room to target_room.

    Camera axes follow OpenCV convention (+X right, +Y down, +Z forward):
    - ``forward`` (+Z) points from ``position_room`` toward ``target_room``.
    - ``right`` (+X) = ``normalize(forward x up_room)``.
    - ``down`` (+Y) = ``normalize(forward x right)``, ensuring ``right x down == forward``
      and ``det([right, down, forward]) == +1``.
    """
    pos = _as_vec3(position_room, "position_room")
    tgt = _as_vec3(target_room, "target_room")
    up = _as_vec3(up_room, "up_room")

    forward_raw = tgt - pos
    forward_norm = float(np.linalg.norm(forward_raw))
    if forward_norm <= 1e-8:
        raise ValueError("position_room and target_room must be distinct")
    forward = forward_raw / forward_norm

    right_raw = np.cross(forward, up)
    right_norm = float(np.linalg.norm(right_raw))
    if right_norm <= 1e-8:
        raise ValueError("forward and up_room vectors must not be collinear")
    right = right_raw / right_norm

    down_raw = np.cross(forward, right)
    down_norm = float(np.linalg.norm(down_raw))
    if down_norm <= 1e-8:
        raise ValueError("degenerate camera basis")
    down = down_raw / down_norm

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.column_stack((right, down, forward))
    T[:3, 3] = pos
    return T
